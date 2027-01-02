// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
//
// cpu_ref: the float64 reference backend.
//
// Implements the full backend contract (prefill, rounds, accept, commit,
// rewind, checkpoints) for the blocks of backend_abi.h with the ops in
// ops/ops.h and the same state layout ideas as the device backends: a ring
// of FLYX_ROUND_SLOTS recurrent states with the replay inputs of each
// round, so rollback inside the window is a fold.  Slow by design; used for
// tests and as the ground truth for kernels.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <string>
#include <utility>

#include "backends/cpu_ref/api.h"
#include "backends/cpu_ref/head.h"
#include "backends/cpu_ref/model.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/run.h"
#include "backends/cpu_ref/sequence.h"
#include "core/interfaces/read_number.h"
#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
namespace {
thread_local std::string g_error;
}  // namespace

int fail(const std::string& msg) {
  g_error = msg;
  return -1;
}

}  // namespace flyx::backends::cpu_ref

namespace {

using namespace flyx::backends::cpu_ref;
using namespace flyx::ops;

int probe(flyx_device_info* out) {
  *out = {};
  std::snprintf(out->name, sizeof(out->name), "cpu (float64 reference)");
  out->fp4_inputs = 1;  // round_nvfp4, in float64
  out->max_prefill_rows = 0;  // unlimited
  out->display = -1;    // no card
  return 0;
}

// Backend options, "K=V,K=V": profile=0|1, vision_room=N, i8_block=0|1
bool read_options(const char* options, RefModel* m) {
  const std::string all = options ? options : "";
  for (size_t at = 0; at < all.size();) {
    size_t end = all.find(',', at);
    if (end == std::string::npos) end = all.size();
    const std::string kv = all.substr(at, end - at);
    at = end + 1;
    if (kv == "profile=1" || kv == "profile=0") {
      m->profile = kv.back() == '1';
    } else if (kv == "i8_block=1" || kv == "i8_block=0") {
      m->i8_block_passes = kv.back() == '1';
    } else if (kv.rfind("vision_room=", 0) == 0) {
      const std::string n = kv.substr(12);
      if (!flyx::interfaces::read_number(n, &m->vision_room) || m->vision_room < 0) {
        fail("cpu_ref: vision_room takes a count of patches, not \"" + n + "\"");
        return false;
      }
    } else if (!kv.empty()) {
      fail("cpu_ref: unknown option \"" + kv + "\" (it takes profile=0|1, vision_room=N, i8_block=0|1)");
      return false;
    }
  }
  return true;
}

int open_model(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out) {
  auto m = std::make_unique<RefModel>();
  if (!read_options(opts ? opts->options : nullptr, m.get())) return -1;
  if (opts && (opts->kv_format < 0 || opts->kv_format > int32_t(flyx::kv_storage::KvFormat::nvfp4)))
    return fail("cpu_ref: unknown kv_format " + std::to_string(opts->kv_format));
  m->kv_format = static_cast<flyx::kv_storage::KvFormat>(opts ? opts->kv_format : 0);
  m->hidden = desc->hidden;
  m->vocab = desc->vocab;
  m->blocks.assign(desc->blocks, desc->blocks + desc->n_blocks);
  m->capture = flyx::backends::CaptureRules(*desc);
  m->states.assign(desc->states, desc->states + desc->n_states);
  try {
    read_description(*desc, opts ? *opts : flyx_open_options{}, m.get());
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  if (opts && opts->verbose)
    std::fprintf(stderr, "cpu_ref: prefill passes of more than 16 rows keep the residual in %s\n",
                 m->res16 ? "bf16" : "float32");
  *out = reinterpret_cast<flyx_bmodel*>(m.release());
  return 0;
}

void close_model(flyx_bmodel* m) { delete as_m(m); }

int lower(flyx_bmodel* bm, const flyx_program* prog, flyx_plan** out) {
  if (prog->order == FLYX_PROGRAM_ORDER_LAYER_BY_LAYER || prog->sub_rows != 0)
    return fail("lower: CPU reference runs whole prefill passes");
  if (prog->n_checkpoints > 0) return fail("adaptive rounds: not in this backend");
  // ABI 90 (PR 4): the program names the exact path; cpu_ref computes the same bits on every path, so it
  // accepts any in-range value and never auto-chooses (zero decisions). Out-of-range values are refused.
  if (prog->cold_path < FLYX_PROGRAM_COLD_AUTO || prog->cold_path > FLYX_PROGRAM_COLD_CPU)
    return fail("lower: no such cold_path");
  if (prog->order < FLYX_PROGRAM_ORDER_AUTO || prog->order > FLYX_PROGRAM_ORDER_LAYER_BY_LAYER)
    return fail("lower: no such order");
  RefModel* m = as_m(bm);
  if (prog->phase == FLYX_PHASE_VISION) return lower_vision(m, *prog, out);
  bool given_tree = false;
  int accepts = 0;
  int most = 0;  // drafts the round may verify: up to a full round of given ones, else what its drafter proposes
  for (int i = 0; i < prog->n_nodes; ++i) {
    const flyx_node& n = prog->nodes[i];
    const bool none = n.kind == FLYX_NODE_ACCEPT || n.kind == FLYX_NODE_COMMIT || n.kind == FLYX_NODE_GIVEN ||
                      n.kind == FLYX_NODE_RES_RESET || n.kind == FLYX_NODE_LOOP_PRELUDE ||
                      n.kind == FLYX_NODE_LOOP_NEXT || n.kind == FLYX_NODE_RES_MIX;
    if (!none && (n.block < 0 || n.block >= int(m->blocks.size()))) return fail("node names block " + std::to_string(n.block));
    if (n.kind == FLYX_NODE_ACCEPT) ++accepts;
    if (n.kind == FLYX_NODE_GIVEN) most = FLYX_MAX_ROWS - 1;
    if (n.kind == FLYX_NODE_GIVEN && n.arg1 == FLYX_GIVEN_TREE) given_tree = true;
    if (n.kind == FLYX_NODE_DRAFT && n.arg1 != 0)
      return fail("tree rounds: not in this backend");
    if (n.kind == FLYX_NODE_DRAFT) {
      const flyx_block& b = m->block(n.block);
      most = b.kind == FLYX_BLOCK_DFLASH2  ? std::max(b.dflash2.block, FLYX_MAX_ROWS) - 1
             : b.kind == FLYX_BLOCK_DSPARK ? b.dspark.block - 1
             : b.kind == FLYX_BLOCK_DSPINE ? b.dspine.block - 1  // the rows it was made for: no wider block
             : b.kind == FLYX_BLOCK_MTP || b.kind == FLYX_BLOCK_EAGLE4 || b.kind == FLYX_BLOCK_KV_SHARED_MTP
                 ? FLYX_MAX_ROWS - 1
                                           : 0;
    }
  }
  if (prog->phase == FLYX_PHASE_ROUND && accepts != 1) return fail("a round needs exactly one accept node");
  if (prog->width > most) return fail("round width exceeds what the drafter can propose");
  auto p = std::make_unique<RefPlan>();
  if (given_tree) {
    // The serial path oracle is currently validated for the hyper-connected trunk only.
    if (std::none_of(m->blocks.begin(), m->blocks.end(), [](const auto& b) { return b.kind == FLYX_BLOCK_HC; }))
      return fail("tree rounds: not in this backend");
    for (int i = 0; i < prog->n_nodes; ++i) {
      const int k = prog->nodes[i].kind;
      if (k != FLYX_NODE_RUN && k != FLYX_NODE_ACCEPT && k != FLYX_NODE_COMMIT && k != FLYX_NODE_GIVEN)
        return fail("cpu_ref: given-tree verification with persistent drafter context is unsupported");
    }
  }
  p->given_tree = given_tree;
  p->m = m;
  p->phase = prog->phase;
  p->width = prog->width;
  p->max_rows = prog->max_rows;
  p->nodes.assign(prog->nodes, prog->nodes + prog->n_nodes);
  *out = reinterpret_cast<flyx_plan*>(p.release());
  return 0;
}

void plan_free(flyx_plan* p) { delete as_p(p); }

int seq_new(flyx_bmodel* bm, int32_t max_ctx, flyx_seq** out) {
  RefModel* m = as_m(bm);
  try {
    auto s = std::make_unique<RefSeq>();
    s->m = m;
    s->max_ctx = max_ctx;
    s->K.assign(m->states.size(), {});
    s->V.assign(m->states.size(), {});
    for (size_t i = 0; i < m->states.size(); ++i) {
      const auto& st = m->states[i];
      if (st.kind == FLYX_STATE_INDEXER) s->K[i].assign(1, Vec(size_t(max_ctx) * (st.head_dim + 3)));
      if (st.kind == FLYX_STATE_KV) {
        s->K[i].assign(size_t(st.layers), Vec(size_t(max_ctx) * st.n_kv * st.head_dim, 0.0));
        s->V[i].assign(size_t(st.layers), Vec(size_t(max_ctx) * st.n_kv * st.head_dim, 0.0));
      }
    }
    if (m->ring_width) s->hidden_at.assign((size_t(max_ctx) + FLYX_MAX_ROWS) * m->ring_width, 0.0);
    reset_state(s.get());
    ensure_slot_buffers(s.get());
    *out = reinterpret_cast<flyx_seq*>(s.release());
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

void seq_free(flyx_seq* s) { delete as_s(s); }

int prefill_ex(flyx_plan* bp, flyx_seq* bs, const flyx_prefill_input* in, const flyx_gen_params* sample) {
  RefPlan* p = as_p(bp);
  RefSeq* s = as_s(bs);
  if (p->phase != FLYX_PHASE_PREFILL) return fail("not a prefill plan");
  if (!in || !in->tokens) return fail("prefill_ex: null input");
  const int32_t n = in->n;
  if (n <= 0 || n > p->max_rows) return fail("prefill chunk size out of range");
  if (!flyx_room(s->position + n, s->max_ctx)) return fail("context is full");
  if (in->n_embeds < 0 || (in->n_embeds > 0 && (!in->embeds || !in->embed_rows)))
    return fail("prefill_ex: invalid external embeddings");
  if (const std::string why = s->m->capture.refusal(in->capture); !why.empty()) return fail("prefill_ex: " + why);
  if (in->score) {
    if (!in->score->targets || !in->score->out) return fail("prefill_ex: score requires non-null targets and out");
    if (in->score->top_logprobs < 0 || in->score->top_logprobs > FLYX_MAX_TOP_LOGPROBS)
      return fail("prefill_ex: score top_logprobs out of range");
    int head_vocab = s->m->vocab;
    for (const flyx_node& nd : p->nodes) {
      if (nd.kind == FLYX_NODE_RUN && nd.arg0 && s->m->block(nd.block).kind == FLYX_BLOCK_HEAD) {
        const auto& hb = s->m->block(nd.block).head;
        head_vocab = hb.vocab_out > 0 ? hb.vocab_out : hb.vocab;
        break;
      }
    }
    for (int32_t r = 0; r < n; ++r) {
      const int32_t tid = in->score->targets[r];
      if (tid < -1 || tid >= head_vocab) return fail("prefill_ex: score target token out of range");
    }
  }
  try {
    s->tok.assign(in->tokens, in->tokens + n);
    s->embed_override.clear();
    for (int32_t i = 0; i < in->n_embeds; ++i) {
      const int32_t r = in->embed_rows[i];
      if (r < 0 || r >= n) return fail("prefill_ex: embed_rows index out of range");
      s->embed_override[r] = in->embeds + size_t(i) * size_t(s->m->hidden);
    }
    s->pos_3d = in->pos_3d;
    s->capture = (in->capture && in->capture->n_hooks > 0 && in->capture->n_positions > 0) ? in->capture : nullptr;
    s->score = in->score;
    s->rows = n;
    s->start = s->position;
    s->sample_last = sample != nullptr;
    if (sample) s->gen = *sample;
    s->noop = false;
    // A prefill changes the current state in place: older rounds stay foldable,
    // but the current slot no longer starts a recorded round.
    s->slot[cur_slot(s)].replay_valid = false;
    s->head_pos = -1;
    run_nodes(p, s);
    s->capture = nullptr;
    s->score = nullptr;
    if (in->pos_3d) {
      s->prev_pos3d[0] = in->pos_3d[size_t(n - 1) * 3 + 0];
      s->prev_pos3d[1] = in->pos_3d[size_t(n - 1) * 3 + 1];
      s->prev_pos3d[2] = in->pos_3d[size_t(n - 1) * 3 + 2];
      s->prev_pos3d_at = s->position + n - 1;
    } else {
      s->prev_pos3d_at = -1;
    }
    s->embed_override.clear();
    s->pos_3d = nullptr;
    if (in->set_rope_delta) s->rope_delta = in->rope_delta;
    s->position += n;
    s->stopped = false;
    if (sample) {
      s->anchor = s->choice[n - 1];
      count_token(s, s->anchor);
      flyx_round_result r{};
      r.seq_no = ++s->seq_no;
      r.n_tokens = 1;
      r.tokens[0] = s->anchor;
      r.position = s->position;
      s->ring.push_back(r);
      if (sample->want_logprobs && int(s->row_logprobs.size()) >= n)
        record_ring_logprobs(s, r.seq_no, {s->row_logprobs[size_t(n - 1)]});
      s->published();
    }
  } catch (const std::exception& e) {
    s->head_pos = -1;
    s->embed_override.clear();
    s->pos_3d = nullptr;
    s->capture = nullptr;
    s->score = nullptr;
    return fail(e.what());
  }
  return 0;
}

int prefill(flyx_plan* bp, flyx_seq* bs, const int32_t* tokens, int32_t n, const flyx_gen_params* sample) {
  flyx_prefill_input in{};
  in.tokens = tokens;
  in.n = n;
  return prefill_ex(bp, bs, &in, sample);
}

int launch(flyx_plan* bp, flyx_seq* bs, const flyx_gen_params* g) {
  RefPlan* p = as_p(bp);
  RefSeq* s = as_s(bs);
  if (p->phase != FLYX_PHASE_ROUND) return fail("not a round plan");
  if (p->width > 0 && (g->accept_min_p > 0.f || g->accept_typical > 0.f))
    return fail("relaxed acceptance: not in this backend");
  s->gen = *g;
  s->noop = false;
  try {
    if (s->stopped) {
      accept(s, p->width);
    } else {
      s->drafts.assign(p->width, 0);
      if (p->given_tree) verify_given_tree(p, s);
      else run_nodes(p, s);
    }
    s->published();
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  return 0;
}

int read_result(flyx_seq* bs, flyx_round_result* out) {
  RefSeq* s = as_s(bs);
  if (!s->failed_launch.empty() && (s->ring.empty() || s->ring.front().seq_no > s->failed_launch_after))
    return fail(std::exchange(s->failed_launch, std::string()));
  if (s->ring.empty()) return fail("no round in flight");
  *out = s->ring.front();
  s->ring.pop_front();
  return 0;
}

// Whether the state after any token is all K and V, by position: no gated delta net, ShortConv, PLE or index state a
// later row replaces, and no hidden ring, of which a snapshot holds the row before its position alone.
bool positional(const RefSeq* s) {
  return std::all_of(s->m->states.begin(), s->m->states.end(),
                     [](const flyx_state& st) { return st.kind == FLYX_STATE_KV; });
}

int rewind(flyx_seq* bs, int32_t pos, int32_t anchor) {
  RefSeq* s = as_s(bs);
  if (pos > s->position) return fail("cannot rewind forward");
  s->ring.clear();
  s->ring_logprobs.clear();
  s->failed_launch.clear();
  if (pos == 0) {
    reset_state(s);  // a failed snapshot load may have written state before advancing the position
    s->anchor = anchor;
    return 1;
  }
  if (pos == s->position) {
    s->prev_pos3d_at = -1;
    s->anchor = anchor;
    s->stopped = false;
    return 1;
  }
  for (int back = 1; back < FLYX_ROUND_SLOTS && s->round - back >= 0; ++back) {
    const int r = s->round - back, sl = flyx_round_slot(r), to = flyx_round_slot(r + 1);
    Slot& a = s->slot[sl];
    if (!a.replay_valid || pos < a.start_pos || pos > a.start_pos + a.rows) continue;
    fold_into(s, sl, to, pos - a.start_pos);
    a.rows = pos - a.start_pos;  // tokens past pos are discarded; later rewinds must not replay stale rows
    for (int k = 1; k <= back; ++k) s->slot[flyx_round_slot(r + k)].replay_valid = false;
    s->rope_delta = a.rope_delta;
    s->prev_pos3d_at = -1;
    if (pos < s->head_pos) s->head_pos = -1;
    s->round = r + 1;
    s->position = pos;
    s->anchor = anchor;
    s->stopped = false;
    return 1;
  }
  if (positional(s) && s->rope_delta == 0) {  // before the last rounds
    for (auto& sl : s->slot) sl.replay_valid = false;
    s->prev_pos3d_at = -1;
    if (pos < s->head_pos) s->head_pos = -1;
    s->position = pos;
    s->anchor = anchor;
    s->stopped = false;
    return 1;
  }
  reset_state(s);
  s->anchor = anchor;
  return 0;
}

int checkpoint(flyx_seq* bs, int32_t c) {
  RefSeq* s = as_s(bs);
  if (c < 0 || c >= FLYX_CHECKPOINTS) return fail("bad checkpoint slot");
  const Slot& sl = s->slot[cur_slot(s)];
  const bool has_head = s->head_pos == s->position && s->position > 0 && int(s->head_h.size()) == s->m->hidden;
  s->ck[c] = {true, s->position, s->rope_delta, sl.S, sl.conv, sl.sc, {}, has_head, has_head ? s->head_h : Vec{}};
  if (!s->hidden_at.empty() && s->position > 0) {
    const size_t W = size_t(s->m->ring_width);
    s->ck[c].ring_h.assign(s->hidden_at.begin() + (s->position - 1) * W, s->hidden_at.begin() + s->position * W);
  }
  return s->position;
}

int restore(flyx_seq* bs, int32_t c, int32_t anchor) {
  RefSeq* s = as_s(bs);
  if (c < 0 || c >= FLYX_CHECKPOINTS || !s->ck[c].valid) return -1;
  for (auto& sl : s->slot) sl.replay_valid = false;
  Slot& sl = s->slot[cur_slot(s)];
  sl.S = s->ck[c].S;
  sl.conv = s->ck[c].conv;
  sl.sc = s->ck[c].sc;
  s->position = s->ck[c].pos;
  s->rope_delta = s->ck[c].rope_delta;
  s->prev_pos3d_at = -1;
  if (s->ck[c].has_head && s->ck[c].pos > 0 && int(s->ck[c].head_h.size()) == s->m->hidden) {
    s->head_h = s->ck[c].head_h;
    s->head_pos = s->ck[c].pos;
  } else {
    s->head_pos = -1;
  }
  if (!s->ck[c].ring_h.empty())
    std::copy(s->ck[c].ring_h.begin(), s->ck[c].ring_h.end(),
              s->hidden_at.begin() + size_t(s->position - 1) * s->m->ring_width);
  s->anchor = anchor;
  s->stopped = false;
  s->ring.clear();
  s->ring_logprobs.clear();
  s->failed_launch.clear();
  return s->position;
}

int logits(flyx_seq* bs, int32_t row, float* out) {
  RefSeq* s = as_s(bs);
  const size_t V = size_t(s->m->vocab);
  if (row < 0 || s->head_logits.size() < (size_t(row) + 1) * V) return fail("logits: no such row in the last pass");
  for (size_t i = 0; i < V; ++i) out[i] = float(s->head_logits[size_t(row) * V + i]);
  return 0;
}

int set_oracle(flyx_seq* bs, const int32_t* t, int32_t n) {
  RefSeq* s = as_s(bs);
  s->oracle.assign(t, t + n);
  return 0;
}

const char* last_error() { return g_error.c_str(); }

int memory(flyx_bmodel*, flyx_memory_info* out) {
  *out = {};  // host memory: no device budget to check
  return 0;
}

// Host memory only: a layout places nothing; every position exact, with FLYX_KV_AUTO too (0066).
// A layout this backend reads: every position exact, so FLYX_KV_AUTO's switch is never reached, whatever the layout's
// strata_from asks (ABI 60), though one it does not define is refused as the CUDA backend refuses it.
// ABI 90 per-cache residency: cpu_ref keeps every position the same way, so per-cache arrays are accepted only
// where every entry equals the scalar (the old planner's single boundary); differing per-cache boundaries are
// refused rather than guessed.
bool per_cache_matches_scalar(const int32_t* arr, int32_t n, int32_t scalar) {
  if (n <= 0 || !arr) return true;  // 0/NULL: scalar broadcast (old path)
  for (int32_t i = 0; i < n; ++i)
    if (arr[i] != scalar) return false;
  return true;
}
// ABI 113: a FLYX_PAGED_KV_* it defines.  It keeps no paged slots, so each is the sequence's own memory here, as on a
// CUDA model without a resource plan's slots.
bool paged_kv_known(const flyx_seq_layout* layout) {
  return !layout || layout->paged_kv == FLYX_PAGED_KV_LIVE || layout->paged_kv == FLYX_PAGED_KV_OFF ||
         layout->paged_kv == FLYX_PAGED_KV_OWNER;
}
bool readable(const flyx_seq_layout* layout) {
  if (!layout || !((layout->method == FLYX_KV_READ_ALL || layout->method == FLYX_KV_AUTO) &&
                   layout->strata_from >= FLYX_STRATA_ADVISE))
    return false;
  if (!paged_kv_known(layout)) return false;
  if (!per_cache_matches_scalar(layout->device_positions_per_cache, layout->n_device_positions,
                                layout->device_positions))
    return false;
  if (!per_cache_matches_scalar(layout->copy_host_per_cache, layout->n_copy_host, layout->copy_host)) return false;
  return true;
}

int seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
  if (!readable(layout)) return fail("seq_new: a K/V layout this backend does not read");
  return seq_new(m, layout->max_ctx, out);
}

// The target's K/V caches (the ABI 90 per-cache order): its KV states but a drafter's.
int32_t target_kv_caches(const RefModel* m) {
  int32_t n = 0;
  if (m)
    for (const flyx_state& st : m->states) n += st.kind == FLYX_STATE_KV && !st.draft;
  return n;
}

int seq_size(flyx_bmodel* bm, const flyx_seq_layout* layout, flyx_seq_size* out) {
  *out = {};
  if (layout && layout->strata_from < FLYX_STRATA_ADVISE) return fail("seq_size: no such FLYX_KV_AUTO switch");
  if (layout &&
      (!per_cache_matches_scalar(layout->device_positions_per_cache, layout->n_device_positions,
                                 layout->device_positions) ||
       !per_cache_matches_scalar(layout->copy_host_per_cache, layout->n_copy_host, layout->copy_host)))
    return fail("seq_size: per-cache boundaries this backend does not place");
  if (!paged_kv_known(layout)) return fail("seq_size: no such FLYX_PAGED_KV_* mode");
  // Match the double arrays in seq_new and reset_state. No device or pinned storage is used.
  if (const auto* m = as_m(bm); m && layout && layout->max_ctx > 0) {
    const uint64_t ctx = layout->max_ctx;
    uint64_t elements = (ctx + FLYX_MAX_ROWS) * m->ring_width;
    for (const auto& st : m->states) {
      if (st.kind == FLYX_STATE_KV) elements += 2 * ctx * st.layers * st.n_kv * st.head_dim;
      if (st.kind == FLYX_STATE_INDEXER) elements += ctx * (st.head_dim + 3);
      if (st.kind == FLYX_STATE_GDN)
        elements += uint64_t(FLYX_ROUND_SLOTS) *
                    (uint64_t(st.nv) * st.dv * st.dk + uint64_t(st.conv - 1) * cdim_of(st));
      if (st.kind == FLYX_STATE_PLE || st.kind == FLYX_STATE_SHORTCONV)
        elements += uint64_t(FLYX_ROUND_SLOTS) *
                    (uint64_t(st.conv - 1) * st.channels + (st.kind == FLYX_STATE_PLE ? st.width : 0));
    }
    out->host = elements * sizeof(double);
  }
  out->device_positions = layout ? layout->max_ctx : 0;
  out->strata_from = out->device_positions;
  out->unpaged_device = out->device;
  // ABI 113, its own: every cache holds max_ctx positions (seq_new), no ring bounds a pass, a round takes at most
  // FLYX_MAX_ROWS rows (lower), and nothing is ever bound to paged slots, whatever paged_kv asks.
  out->kv_cap = layout ? layout->max_ctx : 0;
  out->rows_cap = INT32_MAX;
  out->wide_rows = FLYX_MAX_ROWS;
  out->draft_ring_slots = 0;
  out->paged = 0;
  out->n_kv_home = target_kv_caches(as_m(bm));
  out->n_draft_kv_home = 0;  // a drafter's caches are the sequence's own, priced with it: no home of their own
  return 0;
}

// ABI 113: seq_size's answer, and every target cache in the sequence's own memory (FLYX_KV_HOME_ARENA).
int seq_kv_geometry(flyx_bmodel* bm, const flyx_seq_layout* layout, flyx_seq_size* out, int32_t* homes, int32_t n) {
  if (!bm || !layout || !out) return fail("seq_kv_geometry: null argument");
  if (n < 0 || (n > 0 && !homes)) return fail("seq_kv_geometry: homes holds no " + std::to_string(n) + " entries");
  if (const int r = seq_size(bm, layout, out); r != 0) return r;
  for (int32_t i = 0; i < std::min(n, out->n_kv_home); ++i) homes[i] = FLYX_KV_HOME_ARENA;
  return 0;
}

int32_t prefill_align(flyx_bmodel*) { return 1; }  // row by row: any pass start gives the same bits

int device_stats(flyx_device_stats*) { return -1; }  // a CPU: nothing to report

int ready(flyx_seq*) { return 1; }  // every call runs to its end: nothing is ever in flight

int set_reply(flyx_seq* bs, const int32_t* tokens, int32_t n) {
  RefSeq* s = as_s(bs);
  s->counts.assign(size_t(s->m->vocab), 0);
  for (int32_t i = 0; i < n; ++i) {
    if (tokens[i] < 0 || tokens[i] >= s->m->vocab) return fail("set_reply: a token outside the vocabulary");
    ++s->counts[size_t(tokens[i])];
  }
  return 0;
}

int replay_head(flyx_plan* bp, flyx_seq* bs, const flyx_gen_params* sample) {
  RefPlan* p = as_p(bp);
  RefSeq* s = as_s(bs);
  if (!p || !s) return fail("replay_head: null plan or sequence");
  if (!sample) return s->head_pos > 0 ? s->head_pos : 0;
  if (p->phase != FLYX_PHASE_PREFILL) return fail("replay_head: not a prefill plan");
  if (s->head_pos <= 0 || s->head_pos != s->position || int(s->head_h.size()) != s->m->hidden) return 1;
  if (!flyx_room(s->position, s->max_ctx)) return fail("context is full");
  const flyx_head_block* hb = nullptr;
  for (const flyx_node& n : p->nodes) {
    if (n.kind == FLYX_NODE_RUN && n.arg0 && s->m->block(n.block).kind == FLYX_BLOCK_HEAD) {
      hb = &s->m->block(n.block).head;
      break;
    }
  }
  if (!hb) return 1;
  try {
    s->gen = *sample;
    s->anchor = head_sample_one(s, *hb, s->head_h.data(), 0, int64_t(s->position));
    s->stopped = false;
    count_token(s, s->anchor);
    flyx_round_result r{};
    r.seq_no = ++s->seq_no;
    r.n_tokens = 1;
    r.tokens[0] = s->anchor;
    r.position = s->position;
    s->ring.push_back(r);
    if (sample->want_logprobs && !s->row_logprobs.empty())
      record_ring_logprobs(s, r.seq_no, {s->row_logprobs[0]});
    s->published();
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  return 0;
}

int read_logprobs(flyx_seq* bs, uint64_t seq_no, flyx_token_logprob* out, int32_t cap) {
  if (!bs || cap < 0 || (cap > 0 && !out)) return fail("read_logprobs: invalid arguments");
  RefSeq* s = as_s(bs);
  auto it = s->ring_logprobs.find(seq_no);
  if (it == s->ring_logprobs.end()) return 0;
  const int32_t n = std::min<int32_t>(int32_t(it->second.size()), cap);
  if (n > 0) std::copy_n(it->second.data(), size_t(n), out);
  return n;
}

int score_head(flyx_plan* bp, flyx_seq* bs, int32_t target_id, int32_t top_logprobs, flyx_token_logprob* out) {
  if (!bp || !bs || !out) return fail("score_head: null argument");
  RefPlan* p = as_p(bp);
  RefSeq* s = as_s(bs);
  if (p->phase != FLYX_PHASE_PREFILL) return fail("score_head: not a prefill plan");
  if (top_logprobs < 0 || top_logprobs > FLYX_MAX_TOP_LOGPROBS) return fail("score_head: top_logprobs out of range");
  if (s->head_pos <= 0 || s->head_pos != s->position || int(s->head_h.size()) != s->m->hidden) return 1;
  const flyx_head_block* hb = nullptr;
  for (const flyx_node& n : p->nodes) {
    if (n.kind == FLYX_NODE_RUN && n.arg0 && s->m->block(n.block).kind == FLYX_BLOCK_HEAD) {
      hb = &s->m->block(n.block).head;
      break;
    }
  }
  if (!hb) return 1;
  const int H = hb->hidden, V = hb->vocab_out > 0 ? hb->vocab_out : hb->vocab;
  if (target_id < 0 || target_id >= V) return fail("score_head: target_id out of range");
  try {
    Vec logits(static_cast<size_t>(V));
    lin(s->m, hb->w, s->head_h.data(), 1, H, V, logits.data(), 1);
    lora(s->m, hb->lora, s->head_h.data(), 1, H, V, logits.data());
    scale_and_cap(*hb, logits.data(), V);
    logprobs_ref(logits.data(), V, target_id, top_logprobs, out);
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  return 0;
}

// The float64 reference runs each sequence's round in turn: what each gets alone, by definition.
int launch_batch(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens,
                 int32_t n) {
  int rows = 0;
  for (int32_t i = 0; i < n; ++i) {
    for (int32_t j = 0; j < i; ++j)
      if (seqs[j] == seqs[i]) return fail("launch_batch: a sequence twice");
    rows += as_p(plans[i])->width + 1;
  }
  if (n < 1 || rows > FLYX_MAX_ROWS) return fail("launch_batch: 1 to FLYX_MAX_ROWS rows");
  // A refused batch is launched again member by member (core/exec/scheduler.cpp): it fails only before any member
  // ran.  A member that fails after one ran fails alone, its error read from it in its round's place.
  for (int32_t i = 0; i < n; ++i)
    if (launch(plans[i], seqs[i], gens[i]) != 0) {
      if (i == 0) return -1;
      RefSeq* s = as_s(seqs[i]);
      s->failed_launch = g_error;
      s->failed_launch_after = s->seq_no;
    }
  return 0;
}

// The host is the device: no memory of its own to give (the snapshot store uses its own).
void* host_alloc(uint64_t) { return nullptr; }
void host_free(void*) {}

// ABI 90 (PR 4) read-only observation hook: cpu_ref tracks no router hits, so router_hits reports unknown (never
// guessed).
int router_hits(flyx_bmodel*, int32_t, uint64_t*, uint64_t*, uint64_t*, int32_t) { return -1; }

int check_cpu_ref_objects(const flyx_res_object* objects, uint32_t n_objects, const char* op) {
  if (n_objects > 0 && !objects) return fail(std::string(op) + ": null objects array");
  // cold_layer_caps reports no layer whose experts split between devices, so no plan may hand experts to the CPU.
  for (uint32_t i = 0; i < n_objects; ++i) {
    if (objects[i].compute_target == FLYX_RES_COMPUTE_CPU) {
      const char* name = objects[i].name ? objects[i].name : "?";
      return fail(std::string(op) + ": object " + name +
                  " asks for CPU cold experts, which the CPU reference reports for no layer");
    }
  }
  return 0;
}

void fill_cpu_ref_outputs(flyx_res_vmm_cost* out_vmm_cost, uint32_t* out_active_classes_mask) {
  if (out_vmm_cost) {
    out_vmm_cost->granule_bytes = 2ull << 20;
    out_vmm_cost->map_ms_per_granule = 0.0;
    out_vmm_cost->unmap_ms_per_granule = 0.0;
    out_vmm_cost->access_ms_per_granule = 0.0;
  }
  if (out_active_classes_mask) {
    *out_active_classes_mask = 0xFFFu;
  }
}

int apply_layout(flyx_bmodel* bm, const flyx_res_layout* layout, uint32_t phase, const char* op) {
  auto* m = reinterpret_cast<RefModel*>(bm);
  if (!m) return fail(std::string(op) + ": null model");
  if (!layout) return fail(std::string(op) + ": null layout");
  if (layout->struct_size < sizeof(flyx_res_layout)) return fail(std::string(op) + ": struct_size mismatch");
  if (check_cpu_ref_objects(layout->objects, layout->n_objects, op) != 0) return -1;
  m->resource_plan_active = true;
  m->resource_plan_phase = phase;
  m->resource_plan_objects = layout->n_objects;
  m->resource_plan_steps = 0;
  fill_cpu_ref_outputs(layout->out_vmm_cost, layout->out_active_classes_mask);
  return 0;
}

int reserve_resources(flyx_bmodel* bm, const flyx_res_layout* layout) {
  return apply_layout(bm, layout, 3u, "reserve_resources");
}

int place_weights(flyx_bmodel* bm, const flyx_res_layout* layout) {
  return apply_layout(bm, layout, 2u, "place_weights");
}

int apply_pass(flyx_bmodel* bm, const flyx_res_pass_plan* plan, uint32_t phase, const char* op) {
  auto* m = reinterpret_cast<RefModel*>(bm);
  if (!m) return fail(std::string(op) + ": null model");
  if (!plan) return fail(std::string(op) + ": null pass plan");
  if (plan->struct_size < sizeof(flyx_res_pass_plan)) return fail(std::string(op) + ": struct_size mismatch");
  if (check_cpu_ref_objects(plan->objects, plan->n_objects, op) != 0) return -1;
  if (plan->n_steps > 0 && !plan->steps) return fail(std::string(op) + ": null steps array");
  if (plan->n_pieces > 0 && !plan->pieces) return fail(std::string(op) + ": null pieces array");
  auto check_piece = [&](const flyx_res_piece& pc, const char* where) -> bool {
    if (pc.object < 0 || uint32_t(pc.object) >= plan->n_objects) {
      fail(std::string(op) + ": " + where + " references out-of-range object " + std::to_string(pc.object));
      return false;
    }
    const flyx_res_object& obj = plan->objects[pc.object];
    if (pc.bytes > 0 && (pc.offset > obj.bytes || pc.bytes > obj.bytes - pc.offset)) {
      fail(std::string(op) + ": " + where + " piece exceeds object bytes");
      return false;
    }
    return true;
  };
  for (uint32_t i = 0; i < plan->n_pull_before_first; ++i) {
    if (!plan->pull_before_first) return fail(std::string(op) + ": null pull_before_first");
    if (!check_piece(plan->pull_before_first[i], "pull_before_first")) return -1;
  }
  for (uint32_t i = 0; i < plan->n_stage_before_first; ++i) {
    if (!plan->stage_before_first) return fail(std::string(op) + ": null stage_before_first");
    if (!check_piece(plan->stage_before_first[i], "stage_before_first")) return -1;
  }
  for (uint32_t i = 0; i < plan->n_steps; ++i) {
    const flyx_res_step& st = plan->steps[i];
    if (st.workspace_bytes > plan->max_workspace_bytes) {
      return fail(std::string(op) + ": step workspace_bytes exceeds max_workspace_bytes");
    }
    auto check_range = [&](uint32_t off, uint32_t cnt, const char* label) -> bool {
      if (cnt == 0) return true;
      if (off > plan->n_pieces || cnt > plan->n_pieces - off) {
        fail(std::string(op) + ": " + label + " slice out of range");
        return false;
      }
      for (uint32_t k = 0; k < cnt; ++k) {
        if (!check_piece(plan->pieces[off + k], label)) return false;
      }
      return true;
    };
    if (!check_range(st.pull_offset, st.pull_count, "pull") ||
        !check_range(st.alloc_offset, st.alloc_count, "alloc") ||
        !check_range(st.write_back_offset, st.write_back_count, "write_back") ||
        !check_range(st.release_offset, st.release_count, "release") ||
        !check_range(st.host_release_offset, st.host_release_count, "host_release") ||
        !check_range(st.stage_offset, st.stage_count, "stage")) {
      return -1;
    }
  }
  m->resource_plan_active = true;
  m->resource_plan_phase = phase;
  m->resource_plan_objects = plan->n_objects;
  m->resource_plan_steps = plan->n_steps;
  fill_cpu_ref_outputs(plan->out_vmm_cost, plan->out_active_classes_mask);
  return 0;
}

int enter_prefill(flyx_bmodel* bm, const flyx_res_pass_plan* plan) {
  return apply_pass(bm, plan, 0u, "enter_prefill");
}

int enter_decode(flyx_bmodel* bm, const flyx_res_pass_plan* plan) {
  return apply_pass(bm, plan, 1u, "enter_decode");
}

// It lowers no adaptive plan (lower refuses n_checkpoints), so nothing it runs stops on a device.
int seq_stops_on_device(const flyx_seq*, const flyx_plan*) { return 0; }

// Every layer computes on the one CPU device: none splits its routed experts between devices, so none has cold
// experts another path could take.
int cold_layer_caps(flyx_bmodel* bm, uint32_t* out_caps, uint32_t capacity, uint32_t* out_n_layers) {
  if (!bm || !out_n_layers || (capacity > 0 && !out_caps)) return fail("cold_layer_caps: null argument");
  for (uint32_t i = 0; i < capacity; ++i) out_caps[i] = 0;
  *out_n_layers = 0;
  return 0;
}

const flyx_backend_api kApi = {
    FLYX_BACKEND_ABI_VERSION, sizeof(flyx_backend_api), "cpu_ref",
    probe, open_model, close_model, lower, plan_free, seq_new, seq_free,
    prefill, launch, read_result, rewind, checkpoint, restore, set_oracle, last_error, memory,
    prefill_align, device_stats, ready, set_reply, snapshot_bytes, snapshot_save, snapshot_load, launch_batch,
    host_alloc, host_free, logits, seq_new_in, seq_size,
    nullptr,  // graph_stats: no graphs
    nullptr,  // prefill_snapshot: prefill_align 1, a pass crosses no boundary it keeps
    encode_vision,
    prefill_ex,
    nullptr,  // qsa_host_bytes_per_position: no host store
    nullptr,  // draft_weights: CPU reference keeps exact float64 weights
    replay_head,
    nullptr,  // request_boundary
    nullptr,  // link_rate: CPU reference has no host-to-device bus
    nullptr,  // plan_facts: no offloaded experts
    nullptr,  // seq_limits: a pass is bounded by its plan's rows only
    vision_room,
    nullptr,  // host_pinned: it pins no memory for a device
    router_hits,
    nullptr,  // startup_measure_event_overhead
    nullptr,  // startup_measure_pcie
    nullptr,  // backend_abilities
    reserve_resources,
    place_weights,
    enter_prefill,
    enter_decode,
    nullptr,  // prefill_carried_workspace
    nullptr,  // last_pass_telemetry
    cold_layer_caps,
    seq_kv_geometry,
    nullptr,  // prefill_step_workspaces: the reference carves no device workspace
    nullptr,  // expert_prior_scores: the reference keeps no decode expert profile
    nullptr,  // kv_pool_usage: no paged K/V pool
    seq_stops_on_device,
    nullptr,  // prefetch_inputs: cpu_ref keeps every table and weight in host memory it reads in place
    nullptr,  // seq_commit: a sequence's memory is its own from seq_new on
    nullptr,  // checkpoint_drop: a checkpoint is a copy made at once
    nullptr,  // expert_cache_moves: no expert leaves its place
    nullptr,  // expert_cache_stats
    nullptr,  // expert_cache_layers
    read_logprobs,
    score_head,
    nullptr,  // graph_capture_attempts: no graphs
};

}  // namespace

#ifdef FLYX_STATIC_BACKEND
extern "C" const flyx_backend_api* flyx_backend_get_api_cpu_ref(void) {
  return &kApi;
}
#else
extern "C" FLYX_BACKEND_EXPORT const flyx_backend_api* flyx_backend_get_api(void) {
  return &kApi;
}
#endif
