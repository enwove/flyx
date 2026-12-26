// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Sequence state and row buffers, sized from the blocks and the state table.
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/device_budget.h"
#include "backends/cuda/runtime/prefill_width.h"
#include "backends/cuda/runtime/state_parts.h"
#include "backends/cuda/runtime/window_ring.h"
#include "backends/cuda/backend.h"
#include "backends/cuda/kernels/attention_prefill.h"
#include "backends/cuda/kernels/moe_blocks_ops.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/regions/paged_pass_gather.h"
#include "backends/cuda/runtime/paged/bind_rows.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/class_bindings.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/kv_slot_policy.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "backends/cuda/variants/attention_rows.h"
#include "core/interfaces/drafter_kv.h"
#include "core/interfaces/op_sizing.h"
#include "flyx/gemm_tables.inc"
#include "flyx/kv_storage.h"
#include "ops/sampling/sampling.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <algorithm>
#include <cmath>
#include <exception>

void flyx_seq::DemandBufDeleter::operator()(flyx::cuda::VmmDemandBuf* p) const noexcept { delete p; }

namespace flyx::cuda::paged {
void PoolVmmBufDeleter::operator()(PoolVmmBuf* p) const noexcept { delete p; }
}  // namespace flyx::cuda::paged

namespace flyx::cuda {

namespace {
// Linear KV takes one slot per token. Grouped indexers also keep a trailing slot.
// Dry admission, live projections and actual growth must round each buffer separately.
size_t demand_bytes(int64_t end, size_t stride, int64_t max_slots, int group, int pad) {
  if (end <= 0 || !stride || max_slots <= 0) return 0;
  const int64_t slots = std::min(max_slots, (end - 1) / group + 1 + pad);
  return size_t(slots) * stride;
}

size_t demand_bytes(const flyx_seq::DemandBufEntry& d, int64_t end) {
  return demand_bytes(end, d.elem_stride, d.max_slots, d.group, d.pad_slots);
}
}  // namespace

int kv_pool_usage(flyx_bmodel* m, uint64_t session_id, int64_t end, flyx_kv_pool_usage* out) {
  if (!m || !out || end < 0) return -1;
  *out = {};
  std::lock_guard lock(m->prefill_mu);
  if (m->paged)
    m->paged->other_session_bytes(session_id, out->other_device, out->other_pinned, out->other_pageable);
  std::lock_guard<std::mutex> sequences(m->active_seqs_mu);
  for (const auto* seq : m->active_seqs) {
    const size_t live = seq->demand_live.load(std::memory_order_relaxed);
    if (!session_id || seq->session_id != session_id) {
      out->other_device += live;
      continue;
    }
    out->demand_live = live;
    if (end > 0)
      for (const auto& d : seq->demand_bufs)
        out->demand_target += vmm::round_up(demand_bytes(d, end), d.buf->granule());
  }
  return 0;
}

void ensure_seq_demand_buffers(flyx_seq* s, int64_t active_end, cudaStream_t stream) {
  if (!s || s->dry) return;
  for (auto& d : s->demand_bufs)
    d.buf->ensure(demand_bytes(d, std::max<int64_t>(active_end, 1)), d.zero_on_grow ? stream : nullptr);
}

bool would_shrink_seq_demand_buffers(const flyx_seq* s, int64_t active_pos) {
  if (!s || s->dry) return false;
  for (const auto& d : s->demand_bufs)
    if (d.buf->would_shrink(demand_bytes(d, active_pos))) return true;
  return false;
}

bool shrink_seq_demand_buffers(flyx_seq* s, int64_t active_pos) {
  if (!s || s->dry) return false;
  bool any = false;
  for (auto& d : s->demand_bufs)
    if (d.buf->shrink(demand_bytes(d, active_pos))) any = true;
  return any;
}

namespace {
// A bound MoE block of MXFP4 pass experts (mxfp4_pass_moe as bind leaves it): gpt-oss's clamped SwiGLU, gate|up (one
// matrix: stacked at load, or fused in the file) and down packed MXFP4 blocks.
// Before the first group bind, a missing address is not a format. Use the same projection
// descriptions the loader will pack. The usual path (including shape-only estimates) is unchanged.
const PagedExpertLayer* described_layer(const MoeBlock& f) {
  return f.described_experts.get();
}

bool mxfp4_pass_block(const MoeBlock& f) {
  if (const auto* l = described_layer(f))
    return f.act.kind == FLYX_MOE_SWIGLU_OAI && !l->separate &&
           l->gate_up.dtype == FLYX_DT_GGML_MXFP4 && l->down.dtype == FLYX_DT_GGML_MXFP4;
  auto mxfp4 = [](const ExpertMat& w) { return w.packed() && w.blk.dtype == FLYX_DT_GGML_MXFP4; };
  return f.act.kind == FLYX_MOE_SWIGLU_OAI && !f.separate_gate_up && mxfp4(f.gate_up) && mxfp4(f.down);
}
// A MoE block one of whose kernels takes stage_elems values of a whole chunk (moe.cu): MXFP4 pass experts (their 8-bit,
// MXFP8 and bf16 rows) and experts in bf16 (moe_bf16_pass, from bf16_a).  GGML blocks of other types stage a chunk in
// the 8-bit views alone (MoeScratch::q8_capacity) and NVFP4 experts keep chunks of 256.  By the experts' format, on
// the device or cold, not by where they are: the estimate's shapes (shape_experts: no bytes, every expert) and the
// bound model then size one stage.
bool stage_pass_block(const MoeBlock& f) {
  if (described_layer(f)) return mxfp4_pass_block(f);  // group packing excludes bf16 rows
  auto bf16 = [](const ExpertMat& w) { return w.n_experts > 0 && !w.packed() && !w.q; };
  return mxfp4_pass_block(f) || bf16(f.gate_up) || bf16(f.down) || bf16(f.up);
}

// Calls fn(matrix, K) for every GGML block matrix of the model that takes its inputs in 8 bits, where decode-once's
// staging could be asked for: the one place that lists them, so the workspace of a width and the widths the
// quote must bound (decode_once_critical_widths) are of the same matrices.
template <class Fn>
void for_each_decode_once_candidate(const flyx_bmodel* m, Fn&& fn) {
  auto consider_mat = [&](const BlockMat& w, int K) {
    if (w.q8 && w.rows > 0 && K > 0) fn(w, K);
  };
  auto consider_lin = [&](const Lin& l, int K) {
    for (const BlockMat& w : l.blk) consider_mat(w, K);
  };
  for (const Block& blk : m->blocks) {
    if (const auto* f = std::get_if<MlpBlock>(&blk)) {
      consider_lin(f->w_gu, f->hidden);
      consider_lin(f->w_down, f->inter);
    } else if (const auto* g = std::get_if<GdnBlock>(&blk)) {
      consider_lin(g->w_in, g->hidden);
      consider_lin(g->w_out, g->v_width());
    } else if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      consider_lin(a->w_in, a->hidden);
      consider_lin(a->w_out, a->nh * a->hd);
    } else if (const auto* e = std::get_if<MoeBlock>(&blk)) {
      if (e->shared_inter > 0) {
        consider_lin(e->shared_gu, e->hidden);
        consider_lin(e->shared_down, e->shared_inter);
      }
      if (e->latent > 0) {  // latent experts' projections in and out (MoeRun's route and latent_tail)
        consider_lin(e->latent_down, e->hidden);
        consider_lin(e->latent_up, e->latent);
      }
    } else if (const auto* h = std::get_if<HeadBlock>(&blk)) {
      consider_mat(h->wb, h->hidden);
    }
  }
}

// Conditional prefill workspace required by decode-once weight staging at width `rows`.
// Allocates 0 bytes for decode passes, passes below every configured crossover, or GPUs without table rules.
void decode_once_stage_need(const flyx_bmodel* m, int rows, size_t* codes_bytes, size_t* scales_bytes) {
  *codes_bytes = 0;
  *scales_bytes = 0;
  if (!m || rows <= FLYX_MAX_ROWS) return;
  const int tuning = m->opt.kernels.tuning;
  for_each_decode_once_candidate(m, [&](const BlockMat& w, int K) {
    if (rows < gemm_blocks_decode_once_min_rows(tuning, w.dtype, w.rows, K)) return;
    *codes_bytes = std::max(*codes_bytes, gemm_blocks_decode_once_codes_bytes(w.dtype, w.rows, K));
    *scales_bytes = std::max(*scales_bytes, gemm_blocks_decode_once_scales_bytes(w.dtype, w.rows, K));
  });
}

// The widths where decode-once's staging steps in (a matrix's min_rows, the width before it), up to w_max: the
// workspace is a step there, which a line through 256 and 1,024 rows (or any two widths) does not follow.
void decode_once_critical_widths(const flyx_bmodel* m, int w_max, std::vector<int>& out) {
  const int tuning = m->opt.kernels.tuning;
  for_each_decode_once_candidate(m, [&](const BlockMat& w, int K) {
    const int at = gemm_blocks_decode_once_min_rows(tuning, w.dtype, w.rows, K);
    if (at <= FLYX_MAX_ROWS || at > w_max) return;
    out.push_back(at - 1);
    out.push_back(at);
  });
}

// The fewest rows at which decode_once_stage_need names staging (RowNeeds::decode_once_from): a candidate's
// min_rows is INT_MAX exactly where its scales would be 0, so past FLYX_MAX_ROWS the staging is nonzero from the
// least min_rows on.
int decode_once_first_width(const flyx_bmodel* m) {
  const int tuning = m->opt.kernels.tuning;
  int from = INT_MAX;
  for_each_decode_once_candidate(m, [&](const BlockMat& w, int K) {
    from = std::min(from, gemm_blocks_decode_once_min_rows(tuning, w.dtype, w.rows, K));
  });
  return from == INT_MAX ? INT_MAX : std::max(from, FLYX_MAX_ROWS + 1);
}

// The MLP beside the experts of an MTP layer's MoE (MoeBlock::mlp), which that MoE runs on the same rows in the
// MTP's draft step: a block of the layer (loader/bind.cpp mtp_beside_mlp).  -1 where the layer's FFN is an MLP, or an
// MoE without one.
int mtp_beside_mlp(const flyx_bmodel* m, const MtpBlock& t) {
  const auto* e = t.mlp >= 0 && size_t(t.mlp) < m->blocks.size() ? std::get_if<MoeBlock>(&m->blocks[size_t(t.mlp)])
                                                                  : nullptr;
  return e ? e->mlp : -1;
}

// The blocks a drafter binds (loader/bind.cpp drafter_blocks' Pass 2, read from the bound blocks): an MTP layer's
// own block, attention, MLP or MoE (and the MLP beside its experts) and hyper-connection mixes; a kv-shared MTP block
// and its layers; DFlash2's, DSpine's and DSpark's blocks and layers; EAGLE-4's block.  Their embeddings and heads
// are the target's.
std::vector<char> drafter_owned_blocks(const flyx_bmodel* m) {
  std::vector<char> out(m->blocks.size(), 0);
  auto mark = [&](int j) {
    if (j >= 0 && size_t(j) < out.size()) out[size_t(j)] = 1;
  };
  for (size_t i = 0; i < m->blocks.size(); ++i) {
    const Block& blk = m->blocks[i];
    if (const auto* t = std::get_if<MtpBlock>(&blk)) {
      for (int j : {int(i), t->attn, t->mlp, mtp_beside_mlp(m, *t)}) mark(j);
      if (t->has_hc)
        for (int j : {t->hc_attn, t->hc_ffn, t->hc_head}) mark(j);
    } else if (const auto* g = std::get_if<KvSharedMtpBlock>(&blk)) {
      mark(int(i));
      for (int j = 0; j < 2 * g->layers; ++j) mark(g->first_layer + j);
    } else if (std::holds_alternative<DFlashBlock>(blk) || std::holds_alternative<DFlashLayer>(blk) ||
               std::holds_alternative<DSparkBlock>(blk) || std::holds_alternative<DSparkLayer>(blk) ||
               std::holds_alternative<Eagle4Block>(blk)) {
      mark(int(i));
    }
  }
  return out;
}

// Hyper-connection projections the load made Q8_0 (BackendOptions::hc_quant: 1, or auto on a quantized model;
// loader/bind.cpp resolve_hc_quant). Their 8-bit inputs set RowNeeds::q8 for the whole model, so every op's carve
// stages 8-bit rows (scratch_bytes' q8 parts: past 16 rows the prefill GEMMs' 24 MiB of partial sums). A model's
// generic sizing takes q8 from its file's weight activations (FLYX_ACT_Q8), which say nothing of a conversion the
// backend chose. The test is the effective quantization, not the option: auto keeping a float file's projections,
// or a model without hyper-connections, made none.
bool hc_made_q8(const flyx_bmodel* m, const RowNeeds& n) {
  if (m->opt.hc_quant == 0 || !n.q8 || n.hc_streams == 0) return false;
  for (const Block& blk : m->blocks)
    if (const auto* h = std::get_if<HcBlock>(&blk);
        h && (h->down.q8_inputs() || h->up.q8_inputs() || h->inject.q8_inputs() || h->down_inject.q8_inputs()))
      return true;
  return false;
}

// A MoE block's expert banks with 8-bit inputs, on the device or cold: RowNeeds::q8 takes them from the file's
// activations (settle_rows), and so does a model's generic sizing.
bool experts_take_q8(const Block& blk) {
  const auto* e = std::get_if<MoeBlock>(&blk);
  if (!e) return false;
  return e->gate_up.blk.q8 || e->up.blk.q8 || e->down.blk.q8;
}
}  // namespace

std::vector<PassRingCache> window_pass_ring_caches(const flyx_bmodel* m) {
  const std::vector<char> drafter = drafter_owned_blocks(m);
  std::vector<PassRingCache> out;
  for (size_t i = 0; i < m->states.kv.size(); ++i) {
    const KvSpec& k = m->states.kv[i];
    if (k.window <= 0 || k.draft || k.layers != 1 || k.sparse) continue;
    const int kv = int(i);
    PassRingCache c{kv, k.window, k.nkv, k.hd, k.fp8(), false};
    bool read = false, other = false;
    for (size_t bi = 0; bi < m->blocks.size(); ++bi) {
      const Block& blk = m->blocks[bi];
      if (const auto* a = std::get_if<AttnBlock>(&blk); a && a->kv == kv) {
        // A drafter's step (Gemma 4's assistant) reads the session's ring after the pass, as it would have been.
        if (drafter[bi]) continue;
        other = other || a->window <= 0 || a->index_state >= 0;
        read = true;
        c.window = std::max<int64_t>(c.window, a->window);
        c.read_later = c.read_later || a->kv_shared;
      } else if (const auto* r = std::get_if<RelAttnBlock>(&blk); r && r->kv == kv) {
        other = true;  // rel_attn_layer writes its wide passes in pieces of its ring
      } else if (const auto* d = std::get_if<DSparkLayer>(&blk); d && d->kv == kv) {
        other = true;
      } else if (const auto* f = std::get_if<DFlashBlock>(&blk); f && f->kv == kv) {
        other = true;
      } else if (const auto* e = std::get_if<Eagle4Block>(&blk); e && e->attn.kv == kv) {
        other = true;
      }
    }
    if (read && !other) out.push_back(c);
  }
  return out;
}

RowNeeds row_needs(const flyx_bmodel* m) {
  RowNeeds n;
  int k = 0;         // largest GEMM K
  int target_k = 0;  // largest GEMM K among target blocks only (Gate 4: drafters never alter target dispatch)
  int pass0_pushes = 0;
  bool has_rel_attn = false;
  bool mxfp4_moe = false, other_moe = false;  // sparse MoEs of MXFP4 pass experts, and the others
  bool nvfp4_moe = false;                     // ... with NVFP4 experts (not GGML blocks), on the device or cold
  bool cur_drafter = false;
  auto ks = [&](std::initializer_list<int> l) {
    const int mx = std::max(l);
    k = std::max(k, mx);
    if (!cur_drafter) target_k = std::max(target_k, mx);
  };
  // lora_down_rows' slice sums a row: the stacked input-side a's (`r_in` floats over K `in`) and the output-side a
  // (`r_out` floats over K `last_in`)
  auto lora_part = [&](int r_in, int r_out, int in, int last_in) {
    if (r_in > 0 && in > 0) n.lora_part = std::max(n.lora_part, lora_down_part_floats(r_in, in, 1));
    if (r_out > 0 && last_in > 0) n.lora_part = std::max(n.lora_part, lora_down_part_floats(r_out, last_in, 1));
  };
  // Each block's 8-bit inputs are told apart by owner (RowNeeds::q8_target, q8_drafter): q8 is cleared before a
  // block's branch and folded back after it, so the branches below set it as they always have.
  const std::vector<char> drafter = drafter_owned_blocks(m);
  for (size_t bi = 0; bi < m->blocks.size(); ++bi) {
    const Block& blk = m->blocks[bi];
    cur_drafter = drafter[bi] != 0;
    const bool q8_before = n.q8;
    n.q8 = false;
    if (const auto* p = std::get_if<PleBlock>(&blk)) {
      const int W = p->dims.streams * p->dims.hidden, Z = p->heads() * p->dims.row_width;
      n.ple_embed = std::max(n.ple_embed, Z);
      n.ple_input = std::max(n.ple_input, W + 1);
      n.ple_heads = std::max(n.ple_heads, p->heads());
      n.proj = std::max(n.proj, W);
      n.act = std::max(n.act, W);
      n.q8 |= p->key.q8_inputs() || p->value.q8_inputs();
      ks({Z});
    } else if (const auto* hc = std::get_if<HcBlock>(&blk)) {
      n.hc_streams = std::max(n.hc_streams, hc->streams);
      // The static READ and WRITE (and the EXPAND before them) read the streams and x alone, and a READ with has_side
      // writes the side rows: no projection, activation or GEMM of theirs.
      const bool vectors = m->hc_static && (hc->phase == FLYX_HC_READ || hc->phase == FLYX_HC_WRITE ||
                                            hc->phase == FLYX_HC_EXPAND);
      n.side |= hc->phase == FLYX_HC_READ && hc->has_side;
      if (!vectors) {
        n.proj = std::max({n.proj, hc->streams * hc->hidden, hc->rank + hc->streams});
        n.act = std::max(n.act, hc->rank + hc->streams);
        ks({hc->streams * hc->hidden, hc->rank});
        n.q8 |= hc->down.q8_inputs() || hc->up.q8_inputs() || hc->inject.q8_inputs() || hc->down_inject.q8_inputs();
      }
    } else if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      if (a->index_state >= 0) {
        n.index_proj = std::max(n.index_proj, (1 + a->index_heads) * a->index_dim);
        n.index_group = n.index_group ? std::min(n.index_group, a->group) : a->group;
        n.index_keep = std::max(n.index_keep, a->budget / a->group);
        n.q8 |= a->index_in.q8_inputs() || a->index_w.q8_inputs();
        // DSA: its query input's LayerNorm rows in act (attn_layer's dsa_inputs)
        if (a->index_mode == FLYX_INDEX_DSA) n.act = std::max(n.act, a->hidden);
      }
      n.proj = std::max(n.proj, a->n_in());
      n.act = std::max(n.act, a->nh * a->hd);
      n.q = std::max(n.q, a->nh * a->hd);
      n.attn_state = std::max(n.attn_state, a->nh * kFlashStateFloats(a->hd));
      n.split_state = std::max(n.split_state, a->nh * kSplitStateFloats(a->hd));
      n.lora = std::max({n.lora, a->lora.in_rank, a->lora.out_rank});
      lora_part(a->lora.in_rank, a->lora.out_rank, a->hidden, a->nh * a->hd);
      if (a->w_in.q8_inputs() || a->w_out.q8_inputs()) n.q8 = true;
      if (a->w_in.packed()) n.mixer_in_blocks = true;
      ks({a->hidden, a->nh * a->hd, a->lora.max_rank});
    } else if (const auto* g = std::get_if<GdnBlock>(&blk)) {
      n.proj = std::max(n.proj, g->n_in());
      n.act = std::max(n.act, g->v_width());
      n.gdn_o = std::max(n.gdn_o, g->v_width());
      if (g->gd.updates > 1) n.gdp = true;
      n.lora = std::max({n.lora, g->lora.in_rank, g->lora.out_rank});  // qkv|z|b|a's; out's after
      lora_part(g->lora.in_rank, g->lora.out_rank, g->hidden, g->v_width());
      if (g->w_in.q8_inputs() || g->w_out.q8_inputs()) n.q8 = true;
      if (g->w_out.packed()) n.gdn_out_blocks = true;
      if (g->w_in.packed()) n.mixer_in_blocks = true;
      ks({g->hidden, g->v_width(), g->lora.max_rank});
    } else if (const auto* q = std::get_if<PerLayerInputBlock>(&blk)) {
      n.per_layer = std::max(n.per_layer, q->width());
      n.proj = std::max(n.proj, q->width());  // the embedded rows' projection
      if (q->w_proj.q8_inputs()) n.q8 = true;
      ks({q->table.hidden});
    } else if (const auto* f = std::get_if<MlpBlock>(&blk)) {
      n.proj = std::max(n.proj, f->gateless() ? f->inter : 2 * f->inter);  // a squared-ReLU MLP's up alone
      n.act = std::max(n.act, f->inter);
      if (f->per_layer >= 0) {
        if (f->w_pl_gate.q8_inputs() || f->w_pl_proj.q8_inputs()) n.q8 = true;
        ks({f->per_layer_dim});
      }
      if (!f->w_gu.packed() && !f->w_down.packed()) {
        n.glu = true;
        if (!cur_drafter) n.target_glu = true;
      }
      if (f->w_gu.q8_inputs() || f->w_down.q8_inputs()) n.q8 = true;
      n.lora = std::max({n.lora, f->lora.in_rank, f->lora.out_rank});
      lora_part(f->lora.in_rank, f->lora.out_rank, f->hidden, f->inter);
      ks({f->hidden, f->inter, f->lora.max_rank});
    } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      has_rel_attn = true;
      if (r->post_conv)
        n.pending_post_conv_weights = std::max(n.pending_post_conv_weights, size_t(r->hidden) * r->conv);
      const int q_dim = r->nh * r->hd, kv_dim = r->nkv * r->hd;
      n.proj = std::max({n.proj, 2 * q_dim + r->nh * r->d_rel, kv_dim, r->nh});
      n.act = std::max({n.act, q_dim, kv_dim});
      n.q = std::max(n.q, q_dim);
      n.attn_state = std::max(n.attn_state, r->nh * kFlashStateFloats(r->hd));
      n.rel_q = std::max(n.rel_q, r->nh * r->d_rel);
      n.max_rel_nh = std::max(n.max_rel_nh, r->nh);
      n.max_rel_extent = std::max(n.max_rel_extent, r->rel_extent);
      n.sink = std::max(n.sink, r->nh);
      n.kv_dim = std::max(n.kv_dim, kv_dim);
      if (r->window == 0) n.kv_dyn = std::max(n.kv_dyn, r->nkv * r->conv);
      n.max_loop_rank = std::max(n.max_loop_rank, r->loop_rank);
      if (r->res_push && r->loop_rank == 0) ++pass0_pushes;
      // (a skeleton's shaped block has no projections bound to tell by, and the group's room and the ahead stream
      // are settled here, once, before materialize_from_disk binds them: asked for every such block)
      n.round_q8 = std::max(n.round_q8, size_t(kRoundGroupInputs) * FLYX_MAX_ROWS * size_t(r->hidden));
      const int r_in =
          std::max({r->lora.rank[0] + r->lora.rank[1] + r->lora.rank[2], r->lora.rank[3], r->lora.rank[4]});
      n.lora = std::max({n.lora, r_in, r->lora.out_rank});  // q|gate|rel's; k's, v's and o's one at a time after
      lora_part(r_in, r->lora.out_rank, r->hidden, q_dim);
      ks({r->hidden, q_dim, 2 * r->hidden, r->loop_rank, r->lora.max_rank});
    } else if (const auto* e = std::get_if<MoeBlock>(&blk)) {
      if (e->post_conv)
        n.pending_post_conv_weights = std::max(n.pending_post_conv_weights, size_t(e->hidden) * e->conv);
      n.proj = std::max({n.proj, e->n_experts, 2 * e->shared_inter});
      n.act = std::max(n.act, e->shared_inter);
      if (e->shared_inter) {
        if (m->opt.side_ahead) n.shared_proj = std::max(n.shared_proj, 2 * e->shared_inter);
        ks({e->shared_inter});
        n.q8 |= e->shared_gu.q8_inputs() || e->shared_down.q8_inputs();
      }
      n.moe_experts = std::max(n.moe_experts, e->n_experts);
      n.moe_topk = std::max(n.moe_topk, e->top_k);
      n.moe_inter = std::max(n.moe_inter, e->inter);
      const auto* described = described_layer(*e);
      const bool has_nvfp4 = described ? described->gate_up.layout.format == ExpertLayout::nvfp4 ||
                                             described->down.layout.format == ExpertLayout::nvfp4 ||
                                             (described->separate && described->up.layout.format == ExpertLayout::nvfp4)
                                       : e->gate_up.q || e->down.q || e->up.q;
      n.moe_nvfp4 |= has_nvfp4;
      n.moe_bf16 |= e->gate_up.blk.bf16 || e->up.blk.bf16 || e->down.blk.bf16;
      if (m->opt.kernels.moe_mmq) {
        auto mmq = [described](const ExpertMat& w) {
          return (described || w.packed()) && w.blk.q8 && moe_mmq_type(w.blk.dtype);
        };
        if (mmq(e->gate_up) || mmq(e->up))
          n.moe_mmq_inputs = std::max(n.moe_mmq_inputs, size_t(e->expert_in()));
        if (mmq(e->down))
          n.moe_mmq_inputs = std::max(n.moe_mmq_inputs, size_mul(size_t(e->top_k), size_t(e->inter)));
      }
      (mxfp4_pass_block(*e) ? mxfp4_moe : other_moe) = true;
      if (has_nvfp4) nvfp4_moe = true;
      if (e->router_in) n.act = std::max(n.act, e->hidden);  // the router's own input rows (moe_layer)
      n.max_loop_rank = std::max(n.max_loop_rank, e->loop_rank);
      n.lora = std::max({n.lora, e->lora.in_rank, e->lora.out_rank});  // gate|up's; down's weighted first product after
      lora_part(e->lora.in_rank, 0, e->hidden, 0);
      n.lora_moe |= bool(e->lora);
      if (e->latent > 0) {  // latent_down's rows and the routed sum (RowBufs::latent_in, latent_out); latent_up's K
        n.latent = std::max(n.latent, e->latent);
        n.q8 |= e->latent_down.q8_inputs() || e->latent_up.q8_inputs();
      }
      ks({e->hidden, e->inter, 2 * e->hidden, e->loop_rank, e->lora.max_rank, e->latent});
    } else if (const auto* h = std::get_if<HeadBlock>(&blk)) {
      if (h->wb.data && h->wb.q8) n.q8 = true;
      n.lora = std::max(n.lora, h->lora.out_rank);
      ks({h->hidden});
    } else if (const auto* t = std::get_if<MtpBlock>(&blk)) {
      n.mtp = true;
      n.side |= t->has_side;  // its draft steps' side rows, in the session's own (RowBufs::side)
      if (t->fc.q8_inputs()) n.q8 = true;
      ks({2 * m->hidden});
    } else if (const auto* g = std::get_if<KvSharedMtpBlock>(&blk)) {
      n.mtp = true;  // MTP's row buffers: its step's input (mcat, 2 target_hidden), its residual (mx), the ring's (mhn)
      for (const Lin* l : {&g->pre_proj, &g->post_proj})
        if (l->q8_inputs()) n.q8 = true;
      ks({2 * g->target_hidden, g->hidden});
    } else if (const auto* e = std::get_if<Eagle4Block>(&blk)) {
      // MTP's row buffers (mcat, mx, mhn), its taps; its context's q|k|v of a prefill pass go to act (mcat and mhn
      // are in proj's slot there: eagle4_context)
      const AttnBlock& a = e->attn;
      n.mtp = true;
      n.feats += e->n_taps * e->target_hidden;
      n.proj = std::max({n.proj, a.n_in(), 2 * e->mlp.inter});
      n.act = std::max({n.act, a.n_in(), a.nh * a.hd, e->mlp.inter});
      n.q = std::max(n.q, a.nh * a.hd);
      n.attn_state = std::max(n.attn_state, a.nh * kFlashStateFloats(a.hd));
      n.split_state = std::max(n.split_state, a.nh * kSplitStateFloats(a.hd));
      for (const Lin* l : {&e->fc, &a.w_in, &a.w_out, &e->mlp.w_gu, &e->mlp.w_down})
        if (l->q8_inputs()) n.q8 = true;
      ks({2 * e->hidden, a.nh * a.hd, e->mlp.inter, e->n_taps * e->target_hidden, e->cand_rank});
    } else if (const auto* d = std::get_if<DFlashBlock>(&blk)) {
      const int df_feats = d->n_taps * d->target_hidden;
      n.feats += df_feats;
      n.cx = std::max(n.cx, d->hidden);
      n.ckv = std::max(n.ckv, d->ctx_width());
      if (d->fc.q8_inputs() || d->ctx.q8_inputs() || d->sel_hid.q8_inputs()) n.q8 = true;
      n.select_q8 = std::max(n.select_q8, size_t(FLYX_MAX_ROWS) * kSelectPoolRowBytes);
      ks({d->hidden, d->inter, d->nh * d->hd, df_feats, d->dspine.code, d->dspine.rank});  // the bridge's GEMMs too
    } else if (const auto* dl = std::get_if<DFlashLayer>(&blk)) {
      if (dl->w_qkv.q8_inputs() || dl->w_o.q8_inputs() || dl->w_gu.q8_inputs() || dl->w_down.q8_inputs() ||
          dl->attn_proj.q8_inputs() || dl->mlp_proj.q8_inputs())
        n.q8 = true;
    } else if (const auto* ds = std::get_if<DSparkBlock>(&blk)) {
      n.dspark = true;
      n.feats += ds->n_taps * m->hidden;
      n.cx = std::max(n.cx, ds->hidden);
      n.ckv = std::max(n.ckv, 2 * ds->nkv * ds->hd);
      if (ds->markov_w2.q8_inputs() || ds->joint_proj.q8_inputs()) n.q8 = true;
      ks({ds->hidden, ds->inter, ds->nh * ds->hd, 2 * ds->hidden + 2 * ds->markov_rank, ds->markov_rank});
    } else if (const auto* dsl = std::get_if<DSparkLayer>(&blk)) {
      // Its linears made Q8_0 at load (draft_weights q8, or auto beside GGML block weights) declare no 8-bit inputs
      // in the file: the staging for them is asked here.
      for (const Lin* l : {&dsl->w_qkv, &dsl->w_q, &dsl->w_k, &dsl->w_v, &dsl->w_o, &dsl->w_ctx_kv, &dsl->w_k_ctx,
                           &dsl->w_v_ctx, &dsl->w_gu, &dsl->w_gate, &dsl->w_up, &dsl->w_down})
        if (l->q8_inputs()) n.q8 = true;
    }
    (drafter[bi] ? n.q8_drafter : n.q8_target) |= n.q8 || experts_take_q8(blk);
    n.q8 = q8_before || n.q8;
  }
  if (n.lora > 0) n.lora = (n.lora + 3) / 4 * 4;
  if (has_rel_attn) n.max_bank = std::max(pass0_pushes + 2, 4);
  n.k_max = (k + 63) / 64 * 64;
  n.target_k_max = target_k ? (target_k + 63) / 64 * 64 : n.k_max;
  n.moe_mxfp4 = mxfp4_moe && !other_moe;
  n.moe_pass = (mxfp4_moe || other_moe) && !nvfp4_moe;
  std::vector<bool> mtp_parts(m->blocks.size(), false);  // the MTP layer's blocks
  for (const Block& b : m->blocks)
    if (const auto* t = std::get_if<MtpBlock>(&b)) {
      for (int j : {t->attn, t->mlp, mtp_beside_mlp(m, *t)})
        if (j >= 0) mtp_parts[size_t(j)] = true;
    }
  auto lin_fp4 = [](const Lin& l) { return l.q != nullptr; };
  auto loop_fp4 = [&](const LoopWeights& lw) {
    return lin_fp4(lw.down) || lin_fp4(lw.gain) || lin_fp4(lw.forget) || lin_fp4(lw.gain_forget);
  };
  n.fp4 = true;
  for (size_t i = 0; i < m->blocks.size(); ++i) {
    const Block& b = m->blocks[i];
    if (const auto* g = std::get_if<GdnBlock>(&b)) {
      if (!mtp_parts[i]) n.fp4 = n.fp4 && g->w_in.q && g->w_out.q;
      n.fp4_lin = n.fp4_lin || lin_fp4(g->w_in) || lin_fp4(g->w_out);
    } else if (const auto* a = std::get_if<AttnBlock>(&b)) {
      if (!mtp_parts[i]) n.fp4 = n.fp4 && a->w_in.q && a->w_out.q;
      n.fp4_lin = n.fp4_lin || lin_fp4(a->w_in) || lin_fp4(a->w_out) || lin_fp4(a->index_in) || lin_fp4(a->index_w);
    } else if (const auto* f = std::get_if<MlpBlock>(&b)) {
      if (!mtp_parts[i]) n.fp4 = n.fp4 && f->w_gu.q && f->w_down.q;
      n.fp4_lin = n.fp4_lin || lin_fp4(f->w_gu) || lin_fp4(f->w_down) || lin_fp4(f->w_pl_gate) || lin_fp4(f->w_pl_proj);
    } else if (const auto* r = std::get_if<RelAttnBlock>(&b)) {
      if (!mtp_parts[i]) n.fp4 = false;
      n.fp4_lin = n.fp4_lin || lin_fp4(r->w_qgr) || lin_fp4(r->w_q) || lin_fp4(r->w_gate) || lin_fp4(r->w_rel) ||
                  lin_fp4(r->w_k) || lin_fp4(r->w_v) || lin_fp4(r->w_o) || lin_fp4(r->w_sink) ||
                  lin_fp4(r->w_k_conv_proj) || lin_fp4(r->w_v_conv_proj) || loop_fp4(r->loop_ctrl[0]) ||
                  loop_fp4(r->loop_ctrl[1]) || loop_fp4(r->loop_ctrl[2]);
    } else if (const auto* e = std::get_if<MoeBlock>(&b)) {
      if (!mtp_parts[i]) n.fp4 = false;
      const bool sh_fp4 = lin_fp4(e->shared_gu) || lin_fp4(e->shared_down);
      n.moe_shared_fp4 = n.moe_shared_fp4 || sh_fp4;
      n.fp4_lin = n.fp4_lin || lin_fp4(e->router) || lin_fp4(e->latent_down) || lin_fp4(e->latent_up) || sh_fp4 ||
                  loop_fp4(e->loop_ctrl);
    } else if (const auto* q = std::get_if<PerLayerInputBlock>(&b)) {
      n.fp4_lin = n.fp4_lin || lin_fp4(q->w_proj);
    } else if (const auto* p = std::get_if<PleBlock>(&b)) {
      n.fp4_lin = n.fp4_lin || lin_fp4(p->key) || lin_fp4(p->value);
    } else if (const auto* hc = std::get_if<HcBlock>(&b)) {
      n.fp4_lin = n.fp4_lin || lin_fp4(hc->down) || lin_fp4(hc->up) || lin_fp4(hc->inject) || lin_fp4(hc->down_inject);
    } else if (const auto* h = std::get_if<HeadBlock>(&b)) {
      n.fp4_lin = n.fp4_lin || lin_fp4(h->wn) || lin_fp4(h->draft);
    } else if (const auto* t = std::get_if<MtpBlock>(&b)) {
      n.fp4_lin = n.fp4_lin || lin_fp4(t->fc);
    } else if (const auto* g = std::get_if<KvSharedMtpBlock>(&b)) {
      n.fp4_lin = n.fp4_lin || lin_fp4(g->pre_proj) || lin_fp4(g->post_proj) || lin_fp4(g->centroids);
    } else if (const auto* e = std::get_if<Eagle4Block>(&b)) {
      n.fp4_lin = n.fp4_lin || lin_fp4(e->fc) || lin_fp4(e->cand_down) || lin_fp4(e->cand_up) ||
                  lin_fp4(e->attn.w_in) || lin_fp4(e->attn.w_out) || lin_fp4(e->mlp.w_gu) || lin_fp4(e->mlp.w_down);
    } else if (const auto* d = std::get_if<DFlashBlock>(&b)) {
      n.fp4_lin = n.fp4_lin || lin_fp4(d->fc) || lin_fp4(d->ctx) || lin_fp4(d->sel_hid);
    } else if (const auto* dl = std::get_if<DFlashLayer>(&b)) {
      n.fp4_lin = n.fp4_lin || lin_fp4(dl->w_qkv) || lin_fp4(dl->w_o) || lin_fp4(dl->w_gu) || lin_fp4(dl->w_down) ||
                  lin_fp4(dl->attn_proj) || lin_fp4(dl->mlp_proj) || lin_fp4(dl->read) || lin_fp4(dl->write);
    } else if (const auto* ds = std::get_if<DSparkBlock>(&b)) {
      n.fp4_lin = n.fp4_lin || lin_fp4(ds->markov_w2) || lin_fp4(ds->joint_proj);
    } else if (const auto* dsl = std::get_if<DSparkLayer>(&b)) {
      n.fp4_lin = n.fp4_lin || lin_fp4(dsl->w_qkv) || lin_fp4(dsl->w_q) || lin_fp4(dsl->w_k) || lin_fp4(dsl->w_v) ||
                  lin_fp4(dsl->w_o) || lin_fp4(dsl->w_ctx_kv) || lin_fp4(dsl->w_k_ctx) || lin_fp4(dsl->w_v_ctx) ||
                  lin_fp4(dsl->w_gu) || lin_fp4(dsl->w_gate) || lin_fp4(dsl->w_up) || lin_fp4(dsl->w_down);
    }
  }
  // Settled here once, so a prefill workspace quote reads them without a look over the blocks.
  n.load_q8 = hc_made_q8(m, n) || (n.q8_drafter && !n.q8_target);
  n.decode_once_from = decode_once_first_width(m);
  n.pass_rings = window_pass_ring_caches(m);
  return n;
}

int max_drafts(const Block& drafter) {
  // DFlash2: its block, or a round's rows drafted at once (draft_block's wide block); DSpine: the block it was made for
  if (const auto* d = std::get_if<DFlashBlock>(&drafter))
    return d->dspine ? d->block - 1 : std::max(d->block, FLYX_MAX_ROWS) - 1;
  if (const auto* ds = std::get_if<DSparkBlock>(&drafter)) return ds->block - 1;
  return drafter_paradigm(drafter) == DrafterParadigm::kStep ? FLYX_MAX_ROWS - 1 : 0;  // a step a draft
}

// The MoE stage buffer of a set of R rows: one buffer whose views alias (q8_a with q8_d and q8_s, bf16_a, a4), as big
// as the most any expert kernel stages at once (exact layout in prefill_workspace_layout.h::compute_moe_stage_layout).
void bind_moe_stage(MoeScratch& sc, const MoeStageLayout& stage, uint8_t* base, const flyx_bmodel* m, int R) {
  sc.q8_a = reinterpret_cast<int8_t*>(base);
  sc.q8_d = reinterpret_cast<float*>(base + stage.q8_d_at);
  sc.q8_s = reinterpret_cast<float*>(base + stage.q8_s_at);
  sc.bf16_a = stage.bf16 ? reinterpret_cast<bf16*>(base) : nullptr;
  sc.stage_elems = stage.elems;
  sc.prompt_q8_elems = stage.q8_elems;
  sc.chunk_rows = stage.chunk_rows;
  sc.mxfp4_passes = m->need.moe_mxfp4;
  sc.group_rows = R;
  if (stage.a4) {
    sc.a4 = base;
    sc.a4_bytes = stage.bytes;
  }
  sc.max_experts = m->need.moe_experts;
  sc.max_top_k = m->need.moe_topk;
}
namespace {
// Whether a prompt pass of R rows stages its NVFP4 experts' inputs as bf16 rows of the whole pass: moe_nvfp4=1, or 2
// where moe_w4a4 does not run (any GPU but sm_120a, or a build without its FP4 tensor cores).  On sm_120a mode 2 stages
// FP4 planes beside 256-row chunks instead, and mode 0 the chunks alone.
bool nvfp4_pass_stage_bf16(const flyx_bmodel* m, int R) {
  const int mode = m->opt.kernels.moe_nvfp4;
  return m->need.moe_nvfp4 && R > FLYX_MAX_ROWS && mode >= 1 && !(mode == 2 && moe_w4a4_supported());
}
MoeStageSpec moe_stage_spec(const flyx_bmodel* m, int R, bool prefill) {
  const RowNeeds& n = m->need;
  MoeStageSpec s;
  s.hidden = m->hidden;
  s.moe_inter = n.moe_inter;
  s.moe_topk = n.moe_topk;
  s.moe_mxfp4 = n.moe_mxfp4;
  s.moe_pass = n.moe_pass;
  s.moe_nvfp4 = n.moe_nvfp4;
  s.moe_bf16 = n.moe_bf16;
  for (const Block& blk : m->blocks)
    if (const auto* e = std::get_if<MoeBlock>(&blk)) s.stage_whole_pass = s.stage_whole_pass || stage_pass_block(*e);
  s.nvfp4_pass_bf16 = nvfp4_pass_stage_bf16(m, R);
  const int mode = m->opt.kernels.moe_nvfp4;
  s.nvfp4_pass_a4 = prefill && n.moe_nvfp4 && R > FLYX_MAX_ROWS && mode >= 1 && !s.nvfp4_pass_bf16;
  s.moe_mmq_inputs = n.moe_mmq_inputs;
  return s;
}
}  // namespace
MoeStageLayout moe_stage_size(const flyx_bmodel* m, int R, bool prefill) {
  return compute_moe_stage_layout(moe_stage_spec(m, R, prefill), R, prefill);
}

// Row buffers for R rows; `prefill`: ONLY the carried buffers that survive across layers (Class 5). All per-step
// temporary buffers for prefill live in the fixed-VA paged workspace (carve_prefill_workspace / PagedRuntime).
// When !prefill (decode rounds), lays out the full round buffer set in the session arena.
template <class Alloc>
void alloc_rows(const flyx_bmodel* m, int R, bool prefill, RowBufs* b, Alloc&& alloc, const LayerMajor* lm = nullptr,
                uint64_t* carried_bytes = nullptr, int enclosing_rows = 0) {
  const RowNeeds& n = m->need;
  const int H = m->hidden;
  auto f = [&](size_t count) { return static_cast<float*>(alloc(count * sizeof(float))); };
  const size_t slots = lm ? size_t(lm->slots) : 1;
  // Count the carried fields at the same place they are allocated. Padding and DevParams are separate.
  // Layer-major sub-passes partition [0, enclosing_rows) into contiguous slices indexed by first_row, so carried
  // prefill buffers only need enclosing_rows rows (never slots * R, which adds a full phantom sub-pass on alignment).
  auto across_layers = [&](size_t bytes_per_row) {
    if (carried_bytes) *carried_bytes += bytes_per_row;
    const size_t carried_rows = prefill && lm && enclosing_rows > 0 ? size_t(enclosing_rows) : slots * size_t(R);
    return carried_rows * bytes_per_row;
  };
  auto carry_floats = [&](size_t floats_per_row) {
    return static_cast<float*>(alloc(across_layers(floats_per_row * sizeof(float))));
  };
  const size_t res_depth = lm ? size_t(std::max(lm->res_depth, 1)) : size_t(n.max_bank);
  const size_t prelude_depth = lm ? size_t(std::max(lm->prelude_depth, 1)) : size_t(n.max_bank);
  const size_t loop_depth = lm ? size_t(std::max(lm->loop_depth, 1)) : size_t(n.max_bank);

  if (prefill) {
    // Carried prefill buffers only; all per-step temporaries (including loop_msg) live in the paged workspace
    // (carve_prefill_workspace). Class 5 (row_result) owns prefill x and every AttnRes/loop bank entry via the
    // streaming arena / ObjectTable (bind_rows.h / paged_row_banks.h), so carried row-bank slabs (res_bank,
    // prelude_*, loop_bank*) are deleted from prefill with no fallback; b->x is skipped iff Class 5 is active (S1).
    const bool paged_rows = paged::has_paged_row_results(m);
    const bool paged_taps = paged::has_paged_feature_taps(m);
    b->tokens = static_cast<int*>(alloc(across_layers(sizeof(int))));
    b->choice = static_cast<int*>(alloc(size_t(R) * sizeof(int)));
    if (!paged_rows) b->x = carry_floats(H);
    if (n.ple_heads) {
      b->ple_ids = static_cast<int*>(alloc(across_layers(size_t(n.ple_heads) * sizeof(int))));
    }
    // hc_norm is no carry: each HC block (and PLE gate, MTP context) writes and reads it within its own node, so it
    // lives in the generic carve (carve_prefill_workspace).
    if (n.hc_streams) {
      b->hc_wide = carry_floats(size_t(n.hc_streams) * H);
      b->hc_inject = carry_floats(size_t(n.hc_streams));
    }
    // An HC READ's side rows, which an MoE of its layer reads after other nodes (never the op workspace, which
    // bind_op carves again for every node)
    if (n.side) b->side = carry_floats(H);
    if (n.feats && !paged_taps) b->feats = carry_floats(n.feats);  // DFlash2/DSpark taps live in feature_tap when paged
    if (n.per_layer) b->pli = carry_floats(n.per_layer);  // every layer reads its slice
    return;
  }

  // Decode round buffers (in session arena).
  const int scratch_rows = n.mtp && n.hc_streams ? std::max(R, n.hc_streams) : R;
  const size_t planes = n.fp4 ? gemm_tuning_nvfp4_planes_at(m->opt.kernels.tuning) : 0;
  ScratchRoom room;
  room.round_q8 = n.round_q8;  // a round's group launches (rel_attn_layer)
  // Split TMA GEMM partial sums (Scratch::fp4_parts) are bound in build_seq alongside the session's disjoint
  // transient pool (aliasing cz+ci at 0 extra VRAM on real-vocab models, or dedicated when MoE shared NVFP4 overlaps
  // gather_side), so alloc_rows keeps room.fp4_parts = 0 here.
  if (R > FLYX_MAX_ROWS && n.q8) {
    // A wide round's rows in 8 bits, staged at once (regions/linear.cpp: gemm), a group launch's inputs of them,
    // and the split kernel's partial sums of the rows one of its launches takes.
    room.round_q8 = std::max(n.round_q8 / FLYX_MAX_ROWS * size_t(R), size_t(R) * size_t(n.k_max));
    room.wide_rows = std::min(R, kRoundWideRows);
  }
  room.round_q8 = std::max(room.round_q8, n.select_q8);  // a block drafter's candidate pools
  {
    const size_t bytes = scratch_bytes(scratch_rows, n.k_max, n.q8, false, false, false, planes, room);
    b->scratch = scratch_carve(alloc(bytes), bytes, scratch_rows, n.k_max, n.q8, false, false, false, planes, room);
  }
  b->tokens = static_cast<int*>(alloc(across_layers(sizeof(int))));
  b->choice = static_cast<int*>(alloc(size_t(R) * sizeof(int)));
  if (n.mtp) {  // a batched MTP step's candidates (mtp_choose)
    b->mcand = static_cast<int*>(alloc(size_t(R) * ops::kMtpCands * sizeof(int)));
    b->mval = f(size_t(R) * ops::kMtpCands);
  }
  b->x = carry_floats(H);
  if (n.ple_heads) {
    b->ple_ids = static_cast<int*>(alloc(size_t(R) * n.ple_heads * sizeof(int)));
    b->ple_embed = f(size_t(R) * n.ple_embed);
    b->ple_input = f(size_t(R) * n.ple_input);
  }
  if (n.index_proj) b->index_proj = f(size_t(R) * n.index_proj);
  if (n.hc_streams) {
    b->hc_wide = f(size_t(R) * n.hc_streams * H);
    if (!m->hc_static) b->hc_norm = f(size_t(R) * n.hc_streams * H);  // READ and WRITE norm no stream
    b->hc_inject = f(size_t(R) * n.hc_streams);
  }
  if (n.side) b->side = carry_floats(H);  // an HC READ's side rows
  if (n.lora) b->lora = f(size_t(R) * n.lora);
  if (n.lora_part) b->lora_part = f(size_t(std::min(R, kLoraEarlyRows)) * n.lora_part);
  size_t part = 0;
  for (const Block& blk : m->blocks) {
    if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      static_assert(kQsaDecodeSplits <= kRoundSplits, "a round's partials hold the QSA layers' splits");
      // up to head dim 256 strata's rounds and EAGLE-4's steps write kRoundSplits partials a row and head into these,
      // whatever count the tables name for the round (gen_gemm_tables.py refuses fewer there)
      static_assert(round_splits_rules_at_least(256, kRoundSplits),
                    "a round's partials hold strata's and EAGLE-4's kRoundSplits slots");
      const int splits =
          std::max(round_splits(m->opt.kernels, a->nh, a->nkv, a->hd), a->index_state >= 0 ? kQsaDecodeSplits : 1);
      part = std::max(part, attention_partial_floats(R, a->nh, a->hd, splits));
    } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      part = std::max(part, attention_partial_floats(R, r->nh, r->hd, kRoundSplits));
    } else if (const auto* d = std::get_if<DFlashBlock>(&blk)) {
      part = std::max(part, attention_partial_floats(std::max(d->block, FLYX_MAX_ROWS), d->nh, d->hd, kRoundSplits));
    } else if (const auto* ds = std::get_if<DSparkBlock>(&blk)) {
      part = std::max(part, attention_partial_floats(ds->block, ds->nh, ds->hd, kRoundSplits));
    } else if (const auto* t = std::get_if<MtpBlock>(&blk)) {  // a draft step's row over its copy
      const auto& a = block<AttnBlock>(m, t->attn);
      part = std::max(part, attention_partial_floats(1, a.nh, a.hd, kMtpStrataSplits));
    }
  }
  if (n.feats) b->feats = carry_floats(n.feats);
  if (n.per_layer) b->pli = carry_floats(n.per_layer);
  if (n.max_bank > 0) {
    b->res_bank = carry_floats(res_depth * H);
    b->attn_in = f(size_t(3) * R * H);
    if (n.max_loop_rank > 0) {
      b->prelude_cur = carry_floats(H);
      b->prelude_blocks = carry_floats(prelude_depth * H);
      b->loop_bank = carry_floats(loop_depth * H);
      b->loop_bank_out = carry_floats(H);
      b->loop_msg = carry_floats(size_t(4) * H);
      b->ctrl_cat = f(size_t(R) * 2 * H);
      b->ctrl_gate = f(size_t(R) * n.max_loop_rank);
      b->ctrl_gf = f(size_t(R) * 2 * H);
      b->ctrl_scratch = f(size_t(kLoopGates) * R * loop_row_floats(n.max_loop_rank));
    }
  }
  if (n.rel_q > 0) {
    b->rel_q = f(size_t(R) * n.rel_q);
    b->sink = f(size_t(R) * n.sink);
    b->kv_conv = f(size_t(R) * 2 * n.kv_dim);
    if (n.kv_dyn > 0) b->kv_dyn = f(size_t(R) * 2 * n.kv_dyn);
  }
  if (n.rel_q > 0 || n.moe_experts > 0) {
    b->post_raw = f(size_t(R) * H);
    b->post_out = f(size_t(R) * H);
  }
  if (n.pending_post_conv_weights) b->pending_post_conv_weights = f(n.pending_post_conv_weights);
  if (n.moe_experts > 0) {
    b->moe_idx = static_cast<int*>(alloc(size_t(R) * n.moe_topk * sizeof(int)));
    if (n.lora_moe) b->lora_ids = static_cast<int*>(alloc(size_t(R) * n.moe_topk * sizeof(int)));
    b->moe_w = f(size_t(R) * n.moe_topk);
    if (b->gather_rows > 0) {
      const int pairs = b->gather_rows * n.moe_topk;
      const int id_rows = std::max(b->gather_rows, std::min(R, FLYX_MAX_ROWS));
      const int id_pairs = id_rows * n.moe_topk;
      b->gather_id_rows = id_rows;
      b->gather_buf_bytes = paged_gather_bytes(m, pairs);
      b->gather_ids = static_cast<int*>(alloc(size_t(id_pairs) * sizeof(int)));
      b->gather_slot = static_cast<int*>(alloc(size_t(id_pairs) * sizeof(int)));
    }
    // The experts' scores moe_prefetch guesses from, then the mixed rows moe_guess_scores reads the first of.
    b->moe_guess = f(size_t(n.moe_experts) + size_t(std::min(R, FLYX_MAX_ROWS)) * size_t(H));
    const size_t gu_or_down = std::max(size_t(2) * size_t(n.moe_inter), size_t(H));
    const size_t gu_floats = size_t(R) * size_t(n.moe_topk) * gu_or_down;
    b->moe_gu = f(gu_floats);
    b->moe_act = f(size_t(R) * size_t(n.moe_topk) * size_t(n.moe_inter));
    b->moe_sc.pairs = static_cast<int*>(alloc(size_t(R) * size_t(n.moe_topk) * sizeof(int)));
    b->moe_sc.tasks = static_cast<MoeTask*>(
        alloc(size_t(moe_task_room(m->opt.kernels.tuning, R * n.moe_topk, n.moe_experts, R)) * sizeof(MoeTask)));
    b->moe_sc.n_tasks = static_cast<int*>(alloc(kMoeTaskClasses * sizeof(int)));
    b->moe_sc.down_buf = b->moe_gu;
    const MoeStageLayout stage = moe_stage_size(m, R, false);
    auto* stage_base = static_cast<uint8_t*>(alloc(stage.bytes));
    bind_moe_stage(b->moe_sc, stage, stage_base, m, R);
  }
  if (n.latent > 0) {  // a latent MoE's latent_down rows and routed sum (moe_layer)
    b->latent_in = f(size_t(R) * n.latent);
    b->latent_out = f(size_t(R) * n.latent);
  }
  b->h = f(size_t(R) * H);
  b->proj = f(size_t(R) * n.proj);
  b->act = f(size_t(R) * n.act);
  float* oq = f(std::max(size_t(R) * n.gdn_o, size_t(R) * n.q));
  b->gdn_o = oq;
  b->qbuf = oq;
  b->part_floats = part;
  if (n.max_rel_nh > 0 && n.max_rel_extent > 0)
    b->rel_btab = f(size_t(std::min(R, FLYX_MAX_ROWS)) * n.max_rel_nh * n.max_rel_extent);
  if (n.feats) {
    b->cx = f(size_t(R) * n.cx);
    b->ckv = f(size_t(R) * n.ckv);
  }
  if (n.mtp) {
    const int mcat_rows = n.hc_streams ? std::max(R, n.hc_streams) : R;
    b->mcat = f(size_t(mcat_rows) * 2 * H);
    b->mx = f(size_t(R) * H);
    b->mhn = f(size_t(R) * H);
  }
  if (n.shared_proj) b->shared_proj = f(size_t(std::min(R, FLYX_MAX_ROWS)) * n.shared_proj);
}

RowView rows_of(flyx_seq* s, RowBufs* bufs) {
  RowBufs& b = bufs ? *bufs : s->own;
  RowView v;
  v.b = b;
  v.logits = s->logits;
  v.ld_proj = s->ld_proj;
  v.ld_act = s->ld_act;
  v.ld_feats = s->ld_feats;
  v.ld_ckv = s->ld_ckv;
  v.L = Launch{s->st, &b.scratch, &s->m->opt.kernels, nullptr, &s->side};
  v.L.round_rows = bufs == nullptr;  // the sequence's own buffers hold rounds; prefill passes borrow the shared ones
  return v;
}

bool residual16_model(flyx_bmodel* m);  // regions/layers.cpp

const char* layer_major_refusal(const flyx_model_desc& d) {
  auto adapted = [](const auto& linears) {
    return std::any_of(std::begin(linears), std::end(linears), [](const flyx_lora& lora) { return lora.rank > 0; });
  };
  for (int i = 0; i < d.n_blocks; ++i) {
    const auto& b = d.blocks[i];
    // An MTP layer's context runs on every sub-pass in turn, as on consecutive passes: its ring takes the row before a
    // sub-pass from the one before it.
    if (b.kind == FLYX_BLOCK_KV_SHARED_MTP || b.kind == FLYX_BLOCK_EAGLE4) return "a kv-shared MTP or EAGLE-4 drafter";
    // A pass's per-layer inputs are written once and read by every later layer's MLP: no pass has run them a sub-pass
    // at a time.
    if (b.kind == FLYX_BLOCK_PER_LAYER_INPUT) return "per-layer inputs";
    if ((b.kind == FLYX_BLOCK_ATTN && (adapted(b.attn.lora) || b.attn.gate_lora.rank > 0)) ||
        (b.kind == FLYX_BLOCK_MLP && adapted(b.mlp.lora)) ||
        (b.kind == FLYX_BLOCK_REL_ATTN && adapted(b.rel_attn.lora)) || (b.kind == FLYX_BLOCK_MOE && adapted(b.moe.lora)))
      return "adapters";
  }
  return nullptr;
}

bool layer_major_model_takes(flyx_bmodel* m, std::string* why) {
  auto no = [&](const char* reason) {
    if (why) *why = reason;
    return false;
  };
  if (m->layer_major_model_refusal) return no(m->layer_major_model_refusal);
  return true;
}

RowBufs layer_major_slot(const flyx_bmodel* m, const LayerMajor& lm, const RowBufs& b, int slot, int first_row) {
  (void)lm;
  (void)slot;
  const RowNeeds& n = m->need;
  const size_t off = size_t(first_row), H = size_t(m->hidden);
  RowBufs v = b;
  if (b.tokens) v.tokens = b.tokens + off;
  if (b.x) v.x = b.x + off * H;
  if (b.feats) v.feats = b.feats + off * size_t(n.feats);
  if (b.pli) v.pli = b.pli + off * size_t(n.per_layer);
  if (b.ple_ids) v.ple_ids = b.ple_ids + off * size_t(n.ple_heads);
  if (b.hc_wide) v.hc_wide = b.hc_wide + off * size_t(n.hc_streams) * H;
  if (b.hc_inject) v.hc_inject = b.hc_inject + off * size_t(n.hc_streams);
  if (b.side) v.side = b.side + off * H;
  if (b.loop_msg) v.loop_msg = b.loop_msg + off * size_t(4) * H;
  return v;
}

namespace {
constexpr size_t kPosition3dInts = 6;  // a row's 3-D positions: two sets of three

bool has_vision_stem(const flyx_bmodel* m) {
  for (const Block& b : m->blocks)
    if (std::holds_alternative<VisionStemBlock>(b)) return true;
  return false;
}

}  // namespace

// The model's buffers for a multimodal pass's inputs where the plan's row buffers carve none (RowBufs::in_embeds: a
// model without a vision encoder given embeds), grown to hold embed_rows embedding rows with their row indices and
// position_rows rows of 3-D positions (two sets of three); 0 leaves a buffer as it is.  Under prefill_mu.
void reserve_prefill_inputs(flyx_bmodel* m, size_t embed_rows, size_t position_rows) {
  const size_t need_e = embed_rows * size_t(m->hidden);
  if (need_e > m->prefill_embeds_cap) {
    if (m->prefill_embeds) CK(cudaFree(m->prefill_embeds));
    m->prefill_embeds = nullptr;
    m->prefill_embeds_cap = 0;
    m->prefill_embeds = static_cast<float*>(device_malloc(need_e * sizeof(float)));
    m->prefill_embeds_cap = need_e;
  }
  if (embed_rows > m->prefill_embed_rows_cap) {
    if (m->prefill_embed_rows) CK(cudaFree(m->prefill_embed_rows));
    m->prefill_embed_rows = nullptr;
    m->prefill_embed_rows_cap = 0;
    m->prefill_embed_rows = static_cast<int32_t*>(device_malloc(embed_rows * sizeof(int32_t)));
    m->prefill_embed_rows_cap = embed_rows;
  }
  const size_t need_p = position_rows * kPosition3dInts;
  if (need_p > m->prefill_pos3d_cap) {
    if (m->prefill_pos3d) CK(cudaFree(m->prefill_pos3d));
    m->prefill_pos3d = nullptr;
    m->prefill_pos3d_cap = 0;
    m->prefill_pos3d = static_cast<int32_t*>(device_malloc(need_p * sizeof(int32_t)));
    m->prefill_pos3d_cap = need_p;
  }
}

LayerMajor prefill_layout(const flyx_bmodel* m, int rows, int sub_rows, LayerMajor lm) {
  lm.sub_rows = sub_rows > 0 && rows > sub_rows ? sub_rows : 0;
  lm.alignment = m->prefill_align;
  lm.slots = 0;
  lm.params = nullptr;
  // An unaligned start can shorten the first sub-pass by up to alignment - 1 rows.
  if (lm.sub_rows) lm.slots = layer_major_subs(int64_t(rows) + lm.alignment - 1, lm.sub_rows);
  return lm;
}

std::vector<int> layer_major_boundaries(int rows, const LayerMajor& lm, int position) {
  std::vector<int> ends{0};
  // Use the requested width unless a cut would split a GDN chunk or leave a tail using round kernels.
  for (int at = 0; rows - at > lm.sub_rows;) {
    const int offset = int((int64_t(position) + at + lm.sub_rows) % lm.alignment);
    int end = at + lm.sub_rows - offset;
    const int missing = FLYX_MAX_ROWS + 1 - (rows - end);
    if (missing > 0) end -= layer_major_subs(missing, lm.alignment) * lm.alignment;
    ends.push_back(end);
    at = end;
  }
  ends.push_back(rows);
  return ends;
}

namespace {
size_t pass_input_bytes(const flyx_bmodel* m, int rows) {
  return size_t(rows) * (size_t(m->hidden) * sizeof(float) + (1 + kPosition3dInts) * sizeof(int32_t));
}

template<class Alloc>
void carve_prefill(const flyx_bmodel* m, int rows, LayerMajor* lm, RowBufs* buffers, Alloc&& take,
                   uint64_t* carried_bytes = nullptr) {
  alloc_rows(m, lm->sub_rows ? lm->sub_rows : rows, true, buffers, take, lm->sub_rows ? lm : nullptr,
             carried_bytes, lm->sub_rows ? rows : 0);
  if (lm->sub_rows) lm->params = static_cast<DevParams*>(take(size_t(lm->slots) * sizeof(DevParams)));
  // A vision encoder's pass inputs (RowBufs::in_embeds) for every row of the pass, sub-passes or not: in the set, so
  // every quote of it (prefill_carried_bytes: the shared buffers' and a temporary plan's own, prefill_workspace, the
  // load estimate's rows) holds them and a pass with an image's rows allocates nothing.  None without an encoder.
  if (has_vision_stem(m)) {
    // One trailing allocation. The two index arrays only require int32 alignment.
    auto* inputs = static_cast<uint8_t*>(take(pass_input_bytes(m, rows)));
    buffers->in_embeds = reinterpret_cast<float*>(inputs);
    buffers->in_embed_rows = reinterpret_cast<int32_t*>(inputs + size_t(rows) * m->hidden * sizeof(float));
    buffers->in_pos3d = buffers->in_embed_rows + rows;
  }
  // A plan's own buffers: the pass rings of its passes' rows at once (a sub-pass's in layer-major order), which its
  // passes past a session's sliding-window ring room write and read those caches through (window_pass_ring); in the
  // set, so every quote of a plan's own buffers holds them.  None in the shared buffers, nor without such a cache.
  if (lm->pass_rings) {
    const int at_once = lm->sub_rows ? lm->sub_rows : rows;
    const PassRingLayout rings = pass_ring_layout(m->need.pass_rings, int(m->states.kv.size()), at_once);
    if (rings.bytes) {
      buffers->pass_rings = static_cast<uint8_t*>(take(size_t(rings.bytes)));
      buffers->pass_ring_rows = at_once;
    }
  }
}
}  // namespace

size_t prefill_carried_bytes(const flyx_bmodel* m, int rows, const LayerMajor& layout, uint64_t* carried_bytes) {
  LayerMajor lm = layout;
  size_t total = 0;
  RowBufs probe{};
  auto count = [&](size_t bytes) {
    const size_t off = total;
    total += (bytes + 255) / 256 * 256;
    return reinterpret_cast<void*>(uintptr_t(256) + off);
  };
  if (carried_bytes) *carried_bytes = 0;
  carve_prefill(m, rows, &lm, &probe, count, carried_bytes);
  return total;
}

namespace {

size_t prefill_part_floats(const flyx_bmodel* m, int R, int enclosing_rows) {
  size_t part = 0;
  for (const Block& blk : m->blocks) {
    if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      const bool flash = m->opt.kernels.attention != kAttnSplit;
      part = std::max(part, attention_partial_floats(flash ? std::min(R, FLYX_MAX_ROWS) : R, a->nh, a->hd,
                                                     kPrefillSplits));
      if (flash && !a->window && !a->sinks && a->index_state < 0 && a->kv >= 0 &&
          size_t(a->kv) < m->states.kv.size() && m->states.kv[a->kv].fp8()) {
        part = std::max(part,
                        flash_gqa_split_partial_floats(m->opt.kernels.tuning, a->nh, a->nkv, a->hd,
                                                       enclosing_rows ? enclosing_rows : R, m->max_ctx,
                                                       enclosing_rows ? R : 0));
      }
      if (a->index_state >= 0)
        part = std::max(part, attention_partial_floats(std::min(R, FLYX_MAX_ROWS), a->nh, a->hd, kQsaDecodeSplits));
    } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      const bool flash = m->opt.kernels.attention != kAttnSplit && r->d_rel <= 64;
      part = std::max(part, attention_partial_floats(flash ? std::min(R, FLYX_MAX_ROWS) : R, r->nh, r->hd,
                                                     kPrefillSplits));
    }
  }
  return part;
}

// Whether a gated delta product's prefill passes spread a token set into gdn_chunk's pseudo-rows (gdn_layer):
// fusion=0, where gdn_chunk takes them.  The fused pass writes the pseudo-rows from the in-projection's rows, and
// without the chunked prefill the recurrence reads the token set at slot a's start.
bool gdp_spreads(const flyx_bmodel* m) {
  if (!m->need.gdp || m->opt.fusion) return false;
  for (const GdnDims& gd : m->states.gdn)
    if (gd.updates > 1 && gdn_chunk_takes(gd.one_update())) return true;
  return false;
}

static_assert(sizeof(MoeTask) == ws_sizing::kMoeTaskBytes, "MoeTask size must match op_sizing::kMoeTaskBytes");
static_assert(kMoeTaskClasses == ws_sizing::kMoeTaskClasses, "kMoeTaskClasses must match op_sizing");
static_assert(kLoopGates == ws_sizing::kLoopControlGates, "kLoopGates must match op_sizing");
static_assert(kLoraEarlyRows == ws_sizing::kLoraEarlyRows, "kLoraEarlyRows must match op_sizing");
static_assert(kQ8Tiles == ws_sizing::detail::kQ8PrefillTiles, "kQ8Tiles must match op_sizing");
static_assert(kSideColumns == ws_sizing::detail::kSideStreamColumns, "kSideColumns must match op_sizing");
static_assert(kPrefillSplits == ws_sizing::detail::kPrefillAttentionSplits, "kPrefillSplits must match op_sizing");
static_assert(kRoundSplits == ws_sizing::detail::kRoundAttentionSplits, "kRoundSplits must match op_sizing");
static_assert(kQsaDecodeSplits == ws_sizing::detail::kQsaDecodeSplits, "kQsaDecodeSplits must match op_sizing");

PrefillWorkspaceSpec make_prefill_workspace_spec(const flyx_bmodel* m, int R, int enclosing_rows, WorkspaceOpKind kind,
                                                 bool is_global, bool has_loop, int moe_experts) {
  const RowNeeds& n = m->need;
  PrefillWorkspaceSpec spec;
  spec.hidden = m->hidden;
  spec.k_max = n.k_max;
  spec.target_k_max = n.target_k_max;
  spec.proj = n.proj;
  spec.act = n.act;
  spec.gdn_o = n.gdn_o;
  spec.q = n.q;
  spec.attn_state = n.attn_state;
  spec.split_state = n.split_state;
  spec.lora = n.lora;
  spec.lora_part = n.lora_part;
  spec.lora_moe = n.lora_moe;
  spec.cx = n.cx;
  spec.ckv = n.ckv;
  spec.mtp = n.mtp;
  spec.glu = n.glu;
  spec.target_glu = n.target_glu;
  spec.q8 = n.q8;
  spec.f32_rows = m->opt.kernels.prefill_fp4;
  spec.has_feats = n.feats > 0;
  spec.ple_embed = n.ple_embed;
  spec.ple_input = n.ple_input;
  spec.ple_heads = n.ple_heads;
  spec.hc_streams = m->hc_static ? 0 : n.hc_streams;  // hc_norm: READ and WRITE norm no stream
  spec.index_proj = n.index_proj;
  spec.index_keep = n.index_keep;
  spec.max_bank = n.max_bank;
  spec.max_loop_rank = n.max_loop_rank;
  spec.rel_q = n.rel_q;
  spec.max_rel_extent = n.max_rel_extent;
  spec.sink = n.sink;
  spec.kv_dim = n.kv_dim;
  spec.kv_dyn = n.kv_dyn;
  spec.moe_experts = n.moe_experts;
  spec.moe_topk = n.moe_topk;
  spec.moe_inter = n.moe_inter;
  spec.moe_latent = n.latent;
  spec.rows = R;
  spec.kind = kind;
  spec.is_global = is_global;
  spec.has_loop = has_loop;
  spec.op_moe_experts = moe_experts;

  const int s_rows = prefill_scratch_rows(kind, R, n.mtp, n.hc_streams);
  decode_once_stage_need(m, s_rows, &spec.decode_once_codes_bytes, &spec.decode_once_scales_bytes);

  if (kind == WorkspaceOpKind::moe || (kind == WorkspaceOpKind::generic && n.moe_experts > 0)) {
    const int mr = prefill_moe_rows(kind, R, n.moe_mxfp4);
    spec.moe_stage = moe_stage_spec(m, mr, /*prefill=*/true);
    spec.moe_task_room = size_t(moe_task_room(m->opt.kernels.tuning, mr * n.moe_topk, n.moe_experts, mr));
  }
  if (kind == WorkspaceOpKind::rel_attn || kind == WorkspaceOpKind::generic) {
    spec.part_floats = prefill_part_floats(m, R, enclosing_rows);
  }
  if (kind == WorkspaceOpKind::generic && !m->states.gdn.empty()) {
    const int Rg = std::max(R, gdn_chunk_rows());
    const bool spread = gdp_spreads(m);
    for (const GdnDims& gd : m->states.gdn) {
      const size_t set = GdnBufs::prefill(Rg, gd).floats();
      spec.gdn_pre_floats = std::max(spec.gdn_pre_floats, set);
      if (spread) spec.gdp_token_floats = std::max(spec.gdp_token_floats, set);
      if (gd.updates > 1) {
        // a gated delta product's pseudo set and outputs; their sum is core's term (op_sizing::gdn_prefill_floats)
        const GdnBufs pseudo = GdnBufs::pseudo(Rg, gd);
        spec.gdp_pseudo_floats = std::max(spec.gdp_pseudo_floats, pseudo.floats());
        spec.gdp_out_floats = std::max(spec.gdp_out_floats, size_t(pseudo.rows_cap) * size_t(gd.nv) * size_t(gd.dv));
        spec.gdn_pre_floats = std::max(
            spec.gdn_pre_floats, size_t(ws_sizing::gdn_prefill_floats(R, gd.nk, gd.nv, gd.dk, gd.dv, gd.updates)));
      }
    }
  }
  if (kind == WorkspaceOpKind::drafter_context) {
    if (const int at = m->drafters.dflash_block(); at >= 0) {
      const auto& df = block<DFlashBlock>(m, at);
      spec.dflash_stage_taps = df.n_taps;
      spec.dflash_target_hidden = df.target_hidden;
    }
  }
  return spec;
}

void bind_prefill_workspace_layout(const flyx_bmodel* m, const PrefillWorkspaceSpec& spec,
                                   const PrefillWorkspaceLayout& lay, void* base, RowBufs* b) {
  if (!lay.scratch.empty()) {
    void* mem = lay.scratch.ptr<void>(base);
    b->scratch = scratch_carve(mem, lay.scratch.bytes, lay.scratch_rows, lay.scratch_k_max, spec.q8, spec.f32_rows,
                               spec.glu, spec.f32_rows, kPlanesStaged);
    // Gate 4: bound target prefill dispatch predicates (per-row INT8 scratch carving, staging gates) by the target's
    // own scratch layout, so attaching a drafter with a wider k_max (e.g. DFlash2 taps) or non-packed MLP never
    // inflates which kernels target blocks pick.
    if (spec.kind != WorkspaceOpKind::drafter_context && lay.scratch_rows > FLYX_MAX_ROWS && spec.target_k_max > 0) {
      const int target_km =
          std::min(lay.scratch_k_max, std::max(64, int(ws_sizing::round_up_64(spec.target_k_max))));
      const size_t t_bytes = scratch_bytes(lay.scratch_rows, target_km, spec.q8, spec.f32_rows, spec.target_glu,
                                           spec.f32_rows, kPlanesStaged);
      const Scratch ts = scratch_carve(reinterpret_cast<void*>(256), t_bytes, lay.scratch_rows, target_km, spec.q8,
                                       spec.f32_rows, spec.target_glu, spec.f32_rows, kPlanesStaged);
      auto up256 = [](uintptr_t v) { return (v + 255) & ~uintptr_t(255); };
      const uintptr_t t_reg_b_lo =
          up256(reinterpret_cast<uintptr_t>(ts.q8_scale) + (ts.abuf_cap / 32) * sizeof(float));
      const uintptr_t t_f32_lo = up256(reinterpret_cast<uintptr_t>(ts.q8_scale));
      uintptr_t t_hi = reinterpret_cast<uintptr_t>(ts.run_sums) + (ts.abuf_cap / 16) * sizeof(float);
      if (ts.glu) t_hi = std::max(t_hi, reinterpret_cast<uintptr_t>(ts.glu) + ts.glu_cap * sizeof(bf16));
      b->scratch.pass_abuf_cap = ts.abuf_cap;
      b->scratch.pass_reg_b_bytes = t_hi > t_reg_b_lo ? size_t(t_hi - t_reg_b_lo) : 0;
      b->scratch.pass_f32_tail_bytes = t_hi > t_f32_lo ? size_t(t_hi - t_f32_lo) : 0;
    }
    if (!lay.w_stage_scale.empty()) {
      b->scratch.w_stage_q8 = lay.w_stage_q8.ptr<int8_t>(base);
      b->scratch.w_stage_scale = lay.w_stage_scale.ptr<float>(base);
      b->scratch.w_stage_q8_cap = lay.w_stage_q8.bytes;
      b->scratch.w_stage_scale_cap = lay.w_stage_scale.bytes;
    }
  }
  if (lay.loop_msg.valid()) b->loop_msg = lay.loop_msg.ptr<float>(base);
  if (lay.index_proj.valid()) b->index_proj = lay.index_proj.ptr<float>(base);
  if (lay.index_selected.valid()) b->index_selected = lay.index_selected.ptr<int>(base);
  if (lay.lora.valid()) b->lora = lay.lora.ptr<float>(base);
  if (lay.lora_part.valid()) b->lora_part = lay.lora_part.ptr<float>(base);
  if (lay.h.valid()) b->h = lay.h.ptr<float>(base);
  if (lay.bind_cx_ckv_clear || lay.proj.valid() || spec.kind == WorkspaceOpKind::generic ||
      spec.kind == WorkspaceOpKind::moe)
    b->proj = lay.proj.ptr<float>(base);
  if (lay.bind_cx_ckv_clear || lay.act.valid() || spec.kind == WorkspaceOpKind::generic)
    b->act = lay.act.ptr<float>(base);
  if (lay.post_raw.valid()) b->post_raw = lay.post_raw.ptr<float>(base);
  if (lay.attn_in.valid()) b->attn_in = lay.attn_in.ptr<float>(base);
  if (lay.ctrl_cat.valid()) b->ctrl_cat = lay.ctrl_cat.ptr<float>(base);
  if (lay.ctrl_gf.valid()) b->ctrl_gf = lay.ctrl_gf.ptr<float>(base);
  if (lay.ctrl_gate.valid()) b->ctrl_gate = lay.ctrl_gate.ptr<float>(base);
  if (lay.ctrl_scratch.valid()) b->ctrl_scratch = lay.ctrl_scratch.ptr<float>(base);
  if (lay.rel_q.valid()) b->rel_q = lay.rel_q.ptr<float>(base);
  if (lay.sink.valid()) b->sink = lay.sink.ptr<float>(base);
  if (lay.kv_conv.valid()) b->kv_conv = lay.kv_conv.ptr<float>(base);
  if (lay.bind_kv_dyn_clear || lay.kv_dyn.valid()) b->kv_dyn = lay.kv_dyn.ptr<float>(base);
  if (lay.bind_cx_ckv_clear || lay.cx.valid()) b->cx = lay.cx.ptr<float>(base);
  if (lay.bind_cx_ckv_clear || lay.ckv.valid()) b->ckv = lay.ckv.ptr<float>(base);
  if (lay.bind_tap_stage_clear || lay.tap_stage.valid()) b->tap_stage = lay.tap_stage.ptr<float>(base);
  if (lay.mcat.valid()) b->mcat = lay.mcat.ptr<float>(base);
  if (lay.mhn.valid()) b->mhn = lay.mhn.ptr<float>(base);
  if (lay.mx.valid()) b->mx = lay.mx.ptr<float>(base);
  if (lay.ple_embed.valid()) b->ple_embed = lay.ple_embed.ptr<float>(base);
  if (lay.ple_input.valid()) b->ple_input = lay.ple_input.ptr<float>(base);
  if (lay.hc_norm.valid()) b->hc_norm = lay.hc_norm.ptr<float>(base);
  if (lay.gdn_qbuf_fallback_h) {
    b->gdn_o = b->h;
    b->qbuf = b->h;
    b->part = nullptr;
  } else {
    if (lay.gdn_o.valid()) b->gdn_o = lay.gdn_o.ptr<float>(base);
    if (lay.qbuf.valid()) b->qbuf = lay.qbuf.ptr<float>(base);
    if (lay.part.valid()) b->part = lay.part.ptr<float>(base);
  }
  if (lay.bind_part_cap) b->part_cap_floats = lay.part_cap_floats;
  if (lay.attn_state.valid()) b->attn_state = lay.attn_state.ptr<float>(base);
  if (lay.split_state.valid()) b->split_state = lay.split_state.ptr<float>(base);
  if (lay.bind_gdn_pre && !m->states.gdn.empty()) {
    const int Rg = std::max(spec.rows, gdn_chunk_rows());
    b->pre = GdnBufs::prefill(Rg, m->states.gdn[0]);
    b->pre.base = lay.act.ptr<float>(base);
    b->gdp_pseudo = {};
    b->gdp_out = nullptr;
    for (const GdnDims& gd : m->states.gdn) {
      if (gd.updates > 1 && lay.gdp_pseudo.valid()) {  // a gated delta product's pseudo set and outputs (gdn_layer)
        b->gdp_pseudo = GdnBufs::pseudo(Rg, gd);
        b->gdp_pseudo.base = lay.gdp_pseudo.ptr<float>(base);
        b->gdp_out = lay.gdp_out.ptr<float>(base);
        break;
      }
    }
  }
  if (lay.moe_idx.valid()) b->moe_idx = lay.moe_idx.ptr<int>(base);
  if (lay.bind_lora_ids_clear || lay.lora_ids.valid()) b->lora_ids = lay.lora_ids.ptr<int>(base);
  if (lay.moe_w.valid()) b->moe_w = lay.moe_w.ptr<float>(base);
  if (lay.latent_in.valid()) b->latent_in = lay.latent_in.ptr<float>(base);
  if (lay.latent_out.valid()) b->latent_out = lay.latent_out.ptr<float>(base);
  if (lay.bind_moe_stage) {
    b->moe_gu = lay.moe_gu.ptr<float>(base);
    b->moe_act = lay.moe_act.ptr<float>(base);
    b->moe_sc.pairs = lay.moe_pairs.ptr<int>(base);
    b->moe_sc.tasks = lay.moe_tasks.ptr<MoeTask>(base);
    b->moe_sc.n_tasks = lay.moe_n_tasks.ptr<int>(base);
    b->moe_sc.down_buf = b->moe_gu;
    bind_moe_stage(b->moe_sc, lay.moe_stage, lay.moe_stage_buf.ptr<uint8_t>(base), m, lay.moe_group_rows);
  }
}

}  // namespace

size_t carve_prefill_workspace(const flyx_bmodel* m, int R, int enclosing_rows, WorkspaceOpKind kind, bool is_global,
                               bool has_loop, int moe_experts, void* base, RowBufs* b, bool* carved_scratch) {
  if (carved_scratch) *carved_scratch = false;
  if (R <= 0) return 0;
  const PrefillWorkspaceSpec spec =
      make_prefill_workspace_spec(m, R, enclosing_rows, kind, is_global, has_loop, moe_experts);
  const PrefillWorkspaceLayout lay = layout_prefill_workspace(spec);
  if (b) bind_prefill_workspace_layout(m, spec, lay, base, b);
  if (carved_scratch) *carved_scratch = b && !lay.scratch.empty();
  return lay.total_bytes;
}

size_t prefill_max_workspace_bytes(const flyx_bmodel* m, int R, int enclosing_rows) {
  if (R <= 0) return 0;
  bool only_rel_moe = !m->blocks.empty();
  bool any_rel_moe = false;
  size_t peak = 0;
  for (const Block& blk : m->blocks) {
    if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      any_rel_moe = true;
      peak = std::max(peak, carve_prefill_workspace(m, R, enclosing_rows, WorkspaceOpKind::rel_attn, r->window == 0,
                                                    r->loop_rank > 0, 0, nullptr, nullptr));
    } else if (const auto* f = std::get_if<MoeBlock>(&blk); f && m->need.rel_q > 0 && f->mlp < 0 &&
                                                              f->shared_inter == 0 && !f->router_in && f->latent == 0) {
      any_rel_moe = true;
      peak = std::max(peak, carve_prefill_workspace(m, R, enclosing_rows, WorkspaceOpKind::moe, false,
                                                    f->loop_rank > 0, f->n_experts, nullptr, nullptr));
    } else if (std::holds_alternative<EmbedBlock>(blk) || std::holds_alternative<HeadBlock>(blk)) {
      peak = std::max(peak, carve_prefill_workspace(m, R, enclosing_rows, WorkspaceOpKind::res_mix, false, false, 0,
                                                    nullptr, nullptr));
    } else if (std::holds_alternative<DSparkBlock>(blk)) {
      peak = std::max(peak, carve_prefill_workspace(m, R, enclosing_rows, WorkspaceOpKind::drafter_context, false,
                                                    false, 0, nullptr, nullptr));
    } else if (std::holds_alternative<DSparkLayer>(blk)) {
      // DSpark layers run only in decode rounds, never in prefill workspace.
    } else {
      only_rel_moe = false;
    }
  }
  if (!any_rel_moe || !only_rel_moe) {
    peak = std::max(peak, carve_prefill_workspace(m, R, enclosing_rows, WorkspaceOpKind::generic, true,
                                                  m->need.max_loop_rank > 0, m->need.moe_experts, nullptr, nullptr));
  }
  return peak;
}

namespace {

// Whether the target's HC block of `phase` runs in a prefill step of its own (regions/step_spans.h): the embedding's
// step runs the HC EXPAND, the head's output_hc's COLLAPSE (an MTP drafter's COLLAPSE runs in its draft, not in a
// step).
bool hc_phase_in_step(const flyx_bmodel* m, int phase) {
  std::vector<char> drafter(m->blocks.size(), 0);
  for (const Block& blk : m->blocks)
    if (const auto* t = std::get_if<MtpBlock>(&blk);
        t && t->has_hc && t->hc_head >= 0 && size_t(t->hc_head) < drafter.size())
      drafter[size_t(t->hc_head)] = 1;
  for (size_t i = 0; i < m->blocks.size(); ++i)
    if (const auto* h = std::get_if<HcBlock>(&m->blocks[i]); h && h->phase == phase && !drafter[i]) return true;
  return false;
}

// A drafter whose context runs as a paged prefill step (regions/plan.cpp is_paged_drafter_context).
bool has_paged_drafter_context(const flyx_bmodel* m) {
  for (const Block& blk : m->blocks) {
    if (std::holds_alternative<DSparkBlock>(blk) || std::holds_alternative<DFlashBlock>(blk)) return true;
  }
  return false;
}

}  // namespace

size_t prefill_pass_workspace_bytes(const flyx_bmodel* m, int R) {
  if (R <= 0) return 0;
  size_t peak = prefill_max_workspace_bytes(m, R, 0);
  if (has_paged_drafter_context(m))
    peak = std::max(peak, carve_prefill_workspace(m, R, 0, WorkspaceOpKind::drafter_context, false, false, 0, nullptr,
                                                  nullptr));
  return std::max(peak, carve_prefill_workspace(m, 1, 0, WorkspaceOpKind::head, true, m->need.max_loop_rank > 0,
                                                m->need.moe_experts, nullptr, nullptr));
}

int bound_pass_rows(const flyx_bmodel* m, int asked, int max_pass_rows) {
  if (!m->paged || asked <= 0 || max_pass_rows <= 0) return 0;
  return std::min(asked, max_pass_rows);
}

int prefill_workspace_minimum(flyx_bmodel* m, int32_t rows, int32_t enclosing_rows, int32_t step_kind,
                              uint64_t* out_bytes) try {
  if (!m || !out_bytes) return fail("prefill_workspace_minimum: null argument");
  if (rows <= 0) return fail("prefill_workspace_minimum: rows must be positive");
  if (enclosing_rows < 0) return fail("prefill_workspace_minimum: enclosing rows must not be negative");
  if (step_kind < -1 || step_kind > FLYX_RES_STEP_DRAFTER_ROUND)
    return fail("prefill_workspace_minimum: unknown step kind");
  // Five of the backend's own choices outgrow the models' generic sizing of an op; only they name a floor, and every
  // other mode, model and width names 0 (the manifest stands).  Whether one applies is read from what the load
  // settled (RowNeeds::load_q8, decode_once_from) in O(1); how much is the real carve of the step's ops at its rows
  // (carve_prefill_workspace, the function the pass carves by), never an estimate.
  // * The forced split attention: its partials span every row, where flash caps them at a round's rows plus its
  //   split-KV bound (prefill_part_floats). A layer step names the widest carve at these rows over every op kind
  //   (prefill_max_workspace_bytes): a manifest step does not say which of its ops is the attention's, so the
  //   maximum is the one floor that covers the step holding it, at the price of also raising a layer step whose
  //   widest op is another's. The embedding's and the head's steps name the generic carve of the HC EXPAND /
  //   COLLAPSE they run (none without hyper-connections); a drafter's context carves the same under either
  //   attention and names none.
  // * 8-bit staging the load made (load_q8: hyper-connection projections made Q8_0, or a drafter's linears with
  //   8-bit inputs beside a target without any: draft_weights=q8, auto beside GGML blocks, packed blocks kept as
  //   stored): RowNeeds::q8 lands in every op's carve, so each step kind names the real carve of the ops it runs: a
  //   layer step's widest as above, the embedding's and the head's their HC generic carve, the head's also its own
  //   GEMM on the pass's last row (classify_node_workspace: a prefill head is arg0's one row), a drafter's paged
  //   context its context carve.  A target with 8-bit inputs of its own names none for a drafter's: the generic
  //   sizing has q8 from the target's activations already.
  // * Decode-once weight staging (decode_once_stage_need), from the width the GPU's tuning table first takes it
  //   for one of the model's matrices: every op's scratch at these rows holds it, so the same kinds as load_q8 name
  //   their carve, the head's own one-row GEMM aside (decode-once never takes a round's rows).  Below that width,
  //   on a GPU without such a rule, or under tuning=defaults, nothing.
  // * NVFP4 experts' inputs staged as bf16 rows of the whole pass (nvfp4_pass_stage_bf16: moe_nvfp4=1, or 2 on a GPU
  //   without sm_120a's FP4 tensor cores), where the models' sizing, which cannot see the GPU, quotes the FP4
  //   planes and 256-row chunks of sm_120a (op_sizing::moe_stage_bytes): the stage lands in the carve of every op
  //   that takes the MoE's scratch, so the same kinds as decode-once name their carve.
  // * A gated delta product's fusion=0 passes (gdp_spreads): gdn_conv and gdn_prep's token set beside the pseudo set
  //   it is spread into, where the models' sizing quotes the fused pass's (the pseudo set and its outputs).  It lands
  //   in the generic carve, so a layer step names its widest carve, and the embedding's and the head's steps their HC
  //   generic carve.
  // -1 (any step) names the largest of its kinds' floors.
  PrefillStepFloorPolicy policy;
  policy.split_attention = m->opt.kernels.attention == kAttnSplit;
  policy.load_q8 = m->need.load_q8;
  policy.decode_once_from = m->need.decode_once_from;
  policy.nvfp4_pass_bf16 = nvfp4_pass_stage_bf16(m, rows);
  policy.has_hc_expand_step = !m->hc_static && hc_phase_in_step(m, FLYX_HC_EXPAND);  // a static one carves nothing
  policy.has_hc_collapse_step = hc_phase_in_step(m, FLYX_HC_COLLAPSE);
  policy.has_paged_drafter_context = has_paged_drafter_context(m);
  policy.has_generic_drafter_context =
      paged::paged_mtp_part_block(m) >= 0 || m->drafters.has(DrafterKind::kEagle4);
  policy.gdp_token_set = gdp_spreads(m);
  *out_bytes = compute_prefill_workspace_minimum(
      rows, step_kind, policy, [&] { return uint64_t(prefill_max_workspace_bytes(m, rows, enclosing_rows)); },
      [&] {
        return uint64_t(carve_prefill_workspace(m, rows, enclosing_rows, WorkspaceOpKind::generic, true,
                                                m->need.max_loop_rank > 0, m->need.moe_experts, nullptr, nullptr));
      },
      [&] {
        return uint64_t(carve_prefill_workspace(m, 1, enclosing_rows, WorkspaceOpKind::head, true,
                                                m->need.max_loop_rank > 0, m->need.moe_experts, nullptr, nullptr));
      },
      [&] {
        return uint64_t(carve_prefill_workspace(m, rows, enclosing_rows, WorkspaceOpKind::drafter_context, false,
                                                false, 0, nullptr, nullptr));
      });
  return 0;
} catch (const std::exception& e) {
  return fail_exception(e, "prefill_workspace_minimum: ");
}

void zero_workspace_counters(const Scratch& sc, cudaStream_t st) {
  if (sc.q8_count) CK(cudaMemsetAsync(sc.q8_count, 0, kQ8Tiles * sizeof(int), st));
  if (sc.round_count && sc.round_count_cap > 0)
    CK(cudaMemsetAsync(sc.round_count, 0, size_t(sc.round_count_cap) * sizeof(int), st));
  if (sc.side_count && sc.side_count_cap > 0)
    CK(cudaMemsetAsync(sc.side_count, 0, size_t(sc.side_count_cap) * sizeof(int), st));
}

void paged::ensure_runtime(flyx_bmodel* m) {
  if (m->paged) return;
  auto on_dev = [m](int64_t delta) {
    if (delta >= 0) m->paged_dev_bytes.fetch_add(size_t(delta), std::memory_order_relaxed);
    else m->paged_dev_bytes.fetch_sub(size_t(-delta), std::memory_order_relaxed);
  };
  auto on_host = [m](int64_t delta) {
    if (delta >= 0) m->pinned_bytes.fetch_add(size_t(delta), std::memory_order_relaxed);
    else m->pinned_bytes.fetch_sub(size_t(-delta), std::memory_order_relaxed);
  };
  auto on_pageable = [m](int64_t delta) {
    if (delta >= 0) m->pageable_weight_bytes.fetch_add(size_t(delta), std::memory_order_relaxed);
    else m->pageable_weight_bytes.fetch_sub(size_t(-delta), std::memory_order_relaxed);
  };
  uint32_t classes = paged::kActivePagedClasses;
  if (m->need.max_bank == 0) {
    // Linear-residual models update one carried hidden buffer in place (no AttnRes/loop residual banks),
    // so row_result objects do not need streaming-arena VRAM or host write-backs.
    classes &= ~paged::object_class_bit(paged::ObjectClass::row_result);
  }
  if (m->need.feats == 0) {
    classes &= ~paged::object_class_bit(paged::ObjectClass::feature_tap);
  }
  m->paged.reset(new paged::PagedRuntime(/*device=*/-1, classes, std::move(on_dev),
                                         std::move(on_host), /*register_audit=*/true, std::move(on_pageable)));
  m->paged->set_pinned_ceiling([m] { return compute_live_pinned_ceiling(m); });
}

uint8_t* map_prefill_workspace(flyx_bmodel* m, size_t bytes, cudaStream_t wait_stream_on_shrink) {
  paged::ensure_runtime(m);
  int ws_id = m->paged->workspace_object();
  if (ws_id < 0) {
    // Reserve VA for the largest shape the model can run (rows up to max_ctx, as the load grid publishes):
    // VA is address space only and pages map on demand, while a later grow would move the base under every
    // pointer (session arenas, captured graphs) already carved from it.
    const int max_r = std::max(m->max_ctx, 1);
    const size_t max_ws = std::max(bytes, prefill_max_workspace_bytes(m, max_r, max_r));
    ws_id = m->paged->ensure_workspace_va(max_ws);
  }
  auto& objs = m->paged->objects();
  const size_t target = vmm::round_up(bytes, objs.granule());
  if (target > objs.get(ws_id).va_bytes) {
    if (objs.get(ws_id).mapped_bytes > 0) {
      if (wait_stream_on_shrink) CK(cudaStreamSynchronize(wait_stream_on_shrink));
      objs.unmap_device(ws_id);
    }
    m->paged->ensure_workspace_va(target);
  }
  const auto& rec = objs.get(ws_id);
  if (target < rec.mapped_bytes && wait_stream_on_shrink) {
    CK(cudaStreamSynchronize(wait_stream_on_shrink));
  }
  objs.map_device(ws_id, target);
  return objs.get(ws_id).device_ptr();
}

void unmap_prefill_workspace(flyx_bmodel* m, cudaStream_t wait_stream, bool release_to_driver) {
  if (!m || !m->paged) return;
  const int ws_id = m->paged->workspace_object();
  if (ws_id >= 0) {
    auto& objs = m->paged->objects();
    if (objs.get(ws_id).mapped_bytes > 0) {
      if (wait_stream) CK(cudaStreamSynchronize(wait_stream));
      objs.unmap_device(ws_id);
    }
  }
  // PagePool::trim(0) destroys only idle unlent granules; never gate it on lent_bytes() == 0,
  // or freed workspace granules stay stranded in the pool whenever resident objects are mapped.
  if (release_to_driver) {
    m->paged->device_pool().trim(0);
  }
}

size_t prefill_layout_bytes(const flyx_bmodel* m, int rows, const LayerMajor& layout, uint64_t* carried_bytes) {
  const size_t carried = prefill_carried_bytes(m, rows, layout, carried_bytes);
  const int step_r = layout.sub_rows ? layout.sub_rows : rows;
  const int enc_r = layout.sub_rows ? rows : 0;
  const size_t ws = prefill_max_workspace_bytes(m, step_r, enc_r);
  const size_t gran = vmm_granularity();
  const size_t ws_rounded = gran ? vmm::round_up(ws, gran) : ws;
  return size_add(carried, ws_rounded);
}

namespace {
size_t prefill_set_bytes(const flyx_bmodel* m, int rows, int sub) {
  return prefill_layout_bytes(m, rows, prefill_layout(m, rows, sub, m->layer_major), nullptr);
}

// The QSA staging's parts from the model's shape: the dry count (qsa_stage_layout_bytes) and the allocation
// (ensure_qsa_stage) lay it out by this one layout (sparse_kv_plan.h).
paged::QsaStageLayout qsa_stage_parts(const flyx_bmodel* m) {
  const size_t kv_bytes = size_mul(size_t(m->qsa_stage_positions), size_t(m->qsa_stage_row));
  const size_t sc_bytes =
      m->qsa_stage_fmt != kv_storage::KvFormat::binary16
          ? size_mul(size_mul(size_t(m->qsa_stage_positions), size_t(m->qsa_stage_nkv)), sizeof(float))
          : 0;
  const size_t enc_k_bytes = m->qsa_stage_chunk > 0 && m->qsa_stage_enc_k_row > 0
                                 ? size_mul(size_t(m->qsa_stage_chunk), size_t(m->qsa_stage_enc_k_row))
                                 : 0;
  const size_t enc_v_bytes = m->qsa_stage_chunk > 0 && m->qsa_stage_enc_v_row > 0
                                 ? size_mul(size_t(m->qsa_stage_chunk), size_t(m->qsa_stage_enc_v_row))
                                 : 0;
  return paged::qsa_stage_layout(m->qsa_stage_slots, kv_bytes, sc_bytes, enc_k_bytes, enc_v_bytes,
                                 size_mul(size_t(m->qsa_stage_groups), sizeof(int)));
}

size_t qsa_stage_layout_bytes(const flyx_bmodel* m) {
  if (!m || m->qsa_stage_positions <= 0 || m->qsa_stage_slots <= 0 || m->qsa_stage_row <= 0) return 0;
  return qsa_stage_parts(m).bytes;
}

// The shared prefill buffers run passes as one: no layer-major sub-passes.
LayerMajor layer_major_for_rows(flyx_bmodel* m, int rows) { return prefill_layout(m, rows, 0, m->layer_major); }

// The buffers of `rows` rows carved from `base` (a vision model's multimodal inputs among them), the scratch header a
// strata session's use dirties noted.
void carve_prefill_rows(flyx_bmodel* m, int rows, void* base, LayerMajor lm) {
  size_t off = 0;
  auto carve = [&](size_t bytes) {
    void* q = bytes ? static_cast<unsigned char*>(base) + off : nullptr;
    off += (bytes + 255) / 256 * 256;
    return q;
  };
  carve_prefill(m, rows, &lm, &m->prefill_bufs, carve);
  audit::row_extents(m->prefill_bufs, base, off);
  if (lm.sub_rows) {
    // The kernel a layer-major pass starts with, run once now: its module's lazy load took 1.5 s of the first
    // pass's host time on an RTX 5070 Ti (Linux, CUDA 13.0), the GPU idle.
    params_at(lm.params, lm.params, 0, nullptr);
  }
  m->layer_major = lm;
  m->prefill_lm_active = lm.sub_rows > 0;
  m->prefill_zero_ptr = nullptr;
  m->prefill_zero_bytes = 0;
  if (m->prefill_bufs.scratch.row_scale && m->prefill_bufs.scratch.q8) {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(m->prefill_bufs.scratch.row_scale);
    const uintptr_t hi = reinterpret_cast<uintptr_t>(m->prefill_bufs.scratch.q8);
    if (hi > lo) {
      m->prefill_zero_ptr = m->prefill_bufs.scratch.row_scale;
      m->prefill_zero_bytes = size_t(hi - lo);
    }
  }
}

// The addresses a slab reserves: room for passes of 4,096 rows (the widest a request's plan takes on its own), or of
// `rows` where wider, so a request's plan resizes it in place.
constexpr int kSlabRows = 4096;

// The shared prefill buffers for `rows` rows.  Over VMM they are backed by a PoolVmmBuf borrowing granules from
// PagedRuntime's DevicePool: shrinking returns excess granules to DevicePool immediately; growing reuses idle pool
// granules before asking the driver for more, and reserves VA for kSlabRows so request plans resize in place.
// Without VMM, falls back to cudaMalloc.
void make_prefill_rows(flyx_bmodel* m, int rows) {
  const audit::Scope audit_scope("workspace", "prefill rows");
  const LayerMajor lm = layer_major_for_rows(m, rows);
  const size_t total = prefill_carried_bytes(m, rows, lm, nullptr);
  const size_t need_all = prefill_layout_bytes(m, rows, lm, nullptr);
  if (vmm_supported()) {
    if (m->prefill_ev) CK(cudaEventSynchronize(m->prefill_ev));
    paged::ensure_runtime(m);
    paged::PagePool& pool = m->paged->device_pool();
    const size_t gran = pool.granule();
    const size_t cur_mapped = m->prefill_vmm ? m->prefill_vmm->mapped_bytes() : 0;
    const size_t want_mapped = (total + gran - 1) / gran * gran;
    const size_t want_all = (need_all + gran - 1) / gran * gran;
    const size_t reserve =
        rows < kSlabRows
            ? std::max(total,
                       prefill_carried_bytes(m, kSlabRows, prefill_layout(m, kSlabRows, 0, m->layer_major), nullptr))
            : total;
    if (m->prefill_vmm && !m->prefill_vmm->empty() &&
        (want_mapped < cur_mapped || want_mapped > m->prefill_vmm->va_bytes())) {
      // Wait for any in-flight work touching the old mapping before unmapping tail or relocating VA.
      CK(device_synchronize());
    }
    // Check total room (carried + peak paged workspace) beyond what is already held or idle in DevicePool.
    const size_t avail = cur_mapped + pool.free_bytes();
    if (want_all > avail) {
      device_room(want_all - avail, pieces_floor());
    }
    const void* prev_ptr = m->prefill_vmm ? m->prefill_vmm->data() : nullptr;
    if (!m->prefill_vmm) m->prefill_vmm.reset(new paged::PoolVmmBuf());
    bool recorded = false;
    try {
      m->prefill_vmm->allocate(&pool, total, /*check_wddm_room=*/true, reserve);
      void* base = m->prefill_vmm->data();
      const size_t now_mapped = m->prefill_vmm->mapped_bytes();
      if (base != prev_ptr) {
        CK(cudaMemset(base, 0, total));
      } else if (now_mapped > cur_mapped) {
        CK(cudaMemset(static_cast<uint8_t*>(base) + cur_mapped, 0, now_mapped - cur_mapped));
      }
      CK(device_synchronize());
      // Every step the driver can refuse is made: the mapping's record, the carve and the rows change together.
      recorded = true;
      m->prefill_vmm_ptr = base;
      m->prefill_vmm_bytes.store(now_mapped, std::memory_order_relaxed);
      m->prefill_bytes = now_mapped;
      m->prefill_bufs = {};
      carve_prefill_rows(m, rows, base, lm);
      m->prefill_dirty = (prev_ptr != nullptr && base == prev_ptr);
      m->prefill_rows = rows;
      return;
    } catch (...) {
      // The buffers stay as they were, carved for the rows recorded, where no record changed and their mapping is the
      // one they had: allocate left it alone, or a resize in place is put back here.  Otherwise (no buffers before, a
      // moved mapping, a resize the driver does not put back, a throw among the records) none stay.
      const void* cur_ptr = m->prefill_vmm ? m->prefill_vmm->data() : nullptr;
      const size_t now_mapped = m->prefill_vmm ? m->prefill_vmm->mapped_bytes() : 0;
      bool kept = !recorded && prev_ptr != nullptr && cur_ptr == prev_ptr;
      if (kept && now_mapped != cur_mapped) {
        try {
          m->prefill_vmm->allocate(&pool, cur_mapped, /*check_wddm_room=*/false);
        } catch (...) {
          kept = false;
        }
      }
      if (!kept) {
        if (m->prefill_vmm) m->prefill_vmm->release();
        m->prefill_vmm_ptr = nullptr;
        m->prefill_vmm_bytes.store(0, std::memory_order_relaxed);
        m->prefill_bytes = 0;
        m->prefill_bufs = {};
        m->prefill_rows = 0;
        m->prefill_zero_ptr = nullptr;
        m->prefill_zero_bytes = 0;
        m->prefill_dirty = false;
        m->layer_major.sub_rows = m->layer_major.slots = 0;
        m->layer_major.params = nullptr;
      }
      throw;
    }
  }
  try {
    if (m->prefill_ev) CK(cudaEventSynchronize(m->prefill_ev));
    m->prefill_rows = 0;
    m->prefill_bufs = {};
    m->layer_major.sub_rows = m->layer_major.slots = 0;
    m->layer_major.params = nullptr;
    if (m->prefill_vmm) m->prefill_vmm->release();
    m->prefill_vmm_ptr = nullptr;
    m->prefill_vmm_bytes.store(0, std::memory_order_relaxed);
    for (void* q : m->prefill_allocs) cudaFree(q);
    m->prefill_allocs.clear();
    m->prefill_bytes = 0;
    const size_t gran = vmm_granularity();
    device_room((need_all + gran - 1) / gran * gran, pieces_floor());
    void* base = device_malloc(total);
    m->prefill_allocs.push_back(base);  // before its zeroing: what fails from here on frees it with the rest
    CK(cudaMemset(base, 0, total));     // as a session's buffers (flyx_seq::alloc)
    m->prefill_bytes = total;
    carve_prefill_rows(m, rows, base, lm);
    m->prefill_dirty = false;
    CK(cudaDeviceSynchronize());  // zero before any session's stream uses them: those do not wait for this one
  } catch (...) {
    for (void* q : m->prefill_allocs) cudaFree(q);
    m->prefill_allocs.clear();
    m->prefill_bytes = 0;
    m->prefill_bufs = {};
    m->prefill_rows = 0;
    m->prefill_zero_ptr = nullptr;
    m->prefill_zero_bytes = 0;
    m->prefill_dirty = false;
    m->layer_major.sub_rows = m->layer_major.slots = 0;
    m->layer_major.params = nullptr;
    throw;
  }
  m->prefill_rows = rows;
}
}  // namespace

namespace {

uint64_t workspace_bytes(const flyx_bmodel* m, int rows, int sub) {
  const size_t gran = vmm_granularity();
  const size_t buffers = (prefill_set_bytes(m, rows, sub) + gran - 1) / gran * gran;
  // QSA staging has its own ledger. The row slab (a vision model's pass inputs in it) grows with the plan's width.
  return buffers;
}

}  // namespace

void init_qsa_stage_shape(flyx_bmodel* m) {
  m->qsa_stage_positions = m->qsa_stage_groups = m->qsa_stage_row = m->qsa_stage_nkv = m->qsa_stage_slots = 0;
  m->qsa_stage_enc_k_row = m->qsa_stage_enc_v_row = m->qsa_stage_chunk = 0;
  m->qsa_stage_fmt = kv_storage::KvFormat::binary16;
  m->qsa_stage_cap_bytes = 0;
  if (!m || m->opt.qsa_stage != 1 || m->opt.qsa_host == 0 || m->max_ctx <= 0) return;
  int layers = 0, min_sink = INT_MAX, min_group = INT_MAX, max_row = 0, max_nkv = 0;
  int max_enc_k_row = 0, max_enc_v_row = 0;
  kv_storage::KvFormat stage_fmt = kv_storage::KvFormat::binary16;
  bool any_packed = false;
  for (const Block& blk : m->blocks) {
    const auto* a = std::get_if<AttnBlock>(&blk);
    if (!a || a->index_state < 0 || a->index_mode == FLYX_INDEX_DSA || a->group <= 0 || a->budget <= 0 ||
        a->kv < 0 || size_t(a->kv) >= m->states.kv.size())
      continue;
    const KvSpec& k = m->states.kv[size_t(a->kv)];
    if (!k.sparse) continue;
    const paged::QsaGroupKeep qs = paged::qsa_group_keep(a->group, a->budget);  // as qsa_shape: the planner's spec
    if (qs.keep <= 0) continue;
    const int sink = kv_storage::qsa_sink(qs.group, qs.keep);
    ++layers;
    min_sink = std::min(min_sink, sink);
    min_group = std::min(min_group, a->group);
    max_row = std::max(max_row, int(kv_storage::row_bytes(k.nkv, k.hd, k.fmt)));
    max_nkv = std::max(max_nkv, k.nkv);
    if (k.scaled()) stage_fmt = k.fmt;
    const int mode = qsa_store_resolve(m->opt.qsa_host_store, k.hd, k.fmt);
    if (qsa_store_packed(mode)) {
      any_packed = true;
      if (!(mode == kQsaStoreK8V4 && k.fp8()))
        max_enc_k_row = std::max(max_enc_k_row, qsa_host_k_row(mode, k.nkv, k.hd, k.fmt));
      max_enc_v_row = std::max(max_enc_v_row, qsa_host_v_row(mode, k.nkv, k.hd, k.fmt));
    }
  }
  if (layers == 0 || m->max_ctx <= min_sink) return;
  m->qsa_stage_positions = m->max_ctx - min_sink;
  m->qsa_stage_groups = (m->max_ctx + min_group - 1) / min_group + 1;
  m->qsa_stage_row = max_row;
  m->qsa_stage_nkv = max_nkv;
  m->qsa_stage_fmt = stage_fmt;
  m->qsa_stage_slots = layers >= 2 ? 2 : 1;
  if (any_packed) {
    m->qsa_stage_chunk = std::min(m->qsa_stage_positions, 8192);
    m->qsa_stage_enc_k_row = max_enc_k_row;
    m->qsa_stage_enc_v_row = max_enc_v_row;
  }
  const size_t raw = qsa_stage_layout_bytes(m);
  const size_t gran = vmm_granularity();
  m->qsa_stage_cap_bytes = raw ? (raw + gran - 1) / gran * gran : 0;
}

void release_qsa_stage(flyx_bmodel* m) {
  if (!m) return;
  if (m->qsa_stage_held.load(std::memory_order_acquire) == 0 && !m->qsa_stage_raw &&
      (!m->qsa_stage_vmm || m->qsa_stage_vmm->empty()))
    return;
  if (m->prefill_ev) cudaEventSynchronize(m->prefill_ev);
  if (m->qsa_stage_vmm) m->qsa_stage_vmm->release();
  m->qsa_stage_vmm_bytes.store(0, std::memory_order_relaxed);
  if (m->qsa_stage_raw) {
    cudaFree(m->qsa_stage_raw);
    m->qsa_stage_raw = nullptr;
  }
  m->qsa_stage_kv[0] = {};
  m->qsa_stage_kv[1] = {};
  m->qsa_stage_enc_k[0] = m->qsa_stage_enc_k[1] = nullptr;
  m->qsa_stage_enc_v[0] = m->qsa_stage_enc_v[1] = nullptr;
  m->qsa_stage_map = nullptr;
  m->qsa_stage_held.store(0, std::memory_order_release);
}

bool ensure_qsa_stage(flyx_bmodel* m, bool allow_oom) {
  if (!m || m->qsa_stage_cap_bytes == 0) return false;
  if (m->qsa_stage_held.load(std::memory_order_acquire) > 0 && m->qsa_stage_map) return true;
  try {
    // qsa_stage_layout_bytes' layout, the parts placed where it counted them.
    const paged::QsaStageLayout lay = qsa_stage_parts(m);
    const size_t raw = lay.bytes;
    size_t actual = 0;
    void* base = nullptr;
    if (vmm_supported()) {
      paged::ensure_runtime(m);
      if (!m->qsa_stage_vmm) m->qsa_stage_vmm.reset(new paged::PoolVmmBuf());
      m->qsa_stage_vmm->allocate(&m->paged->device_pool(), m->qsa_stage_cap_bytes);
      base = m->qsa_stage_vmm->data();
      actual = m->qsa_stage_vmm->mapped_bytes();
      m->qsa_stage_vmm_bytes.store(actual, std::memory_order_relaxed);
    } else {
      base = device_malloc(raw);
      m->qsa_stage_raw = base;
      actual = raw;
    }
    unsigned char* const at0 = static_cast<unsigned char*>(base);
    auto at = [&](size_t off) -> void* { return off == paged::QsaStageLayout::kNoPart ? nullptr : at0 + off; };
    m->qsa_stage_kv[0] = {};
    m->qsa_stage_kv[1] = {};
    m->qsa_stage_enc_k[0] = m->qsa_stage_enc_k[1] = nullptr;
    m->qsa_stage_enc_v[0] = m->qsa_stage_enc_v[1] = nullptr;
    for (int i = 0; i < std::min(m->qsa_stage_slots, paged::QsaStageLayout::kSlots); ++i) {
      m->qsa_stage_kv[i].k = at(lay.k[i]);
      m->qsa_stage_kv[i].v = at(lay.v[i]);
      m->qsa_stage_kv[i].ks = static_cast<float*>(at(lay.ks[i]));
      m->qsa_stage_kv[i].vs = static_cast<float*>(at(lay.vs[i]));
      m->qsa_stage_kv[i].fmt = m->qsa_stage_fmt;
      m->qsa_stage_enc_k[i] = at(lay.enc_k[i]);
      m->qsa_stage_enc_v[i] = at(lay.enc_v[i]);
    }
    m->qsa_stage_map = static_cast<int*>(at(lay.map));
    m->qsa_stage_held.store(actual, std::memory_order_release);
    return true;
  } catch (const OutOfDeviceMemory&) {
    release_qsa_stage(m);
    if (allow_oom) return false;
    throw;
  }
}

size_t prefill_rows_bytes(const flyx_bmodel* m, int rows) {
  return size_add(workspace_bytes(m, rows, 0), m->qsa_stage_cap_bytes);
}

void prefill_rows_quote(const flyx_bmodel* m, uint64_t* out_fixed, uint64_t* out_row) {
  const bool flash = m->opt.kernels.attention != kAttnSplit;
  const int w_max = m->max_ctx > 0 ? std::min(kMaxPrefillRows, std::max(4096, m->max_ctx)) : kMaxPrefillRows;
  std::vector<int> widths;
  if (flash) {
    for (const Block& blk : m->blocks) {
      if (const auto* a = std::get_if<AttnBlock>(&blk);
          a && !a->window && !a->sinks && a->index_state < 0 && a->kv >= 0 &&
          size_t(a->kv) < m->states.kv.size() && m->states.kv[a->kv].fp8()) {
        flash_gqa_split_append_critical_widths(m->opt.kernels.tuning, a->nh, a->nkv, a->hd, w_max, m->max_ctx,
                                               widths);
      }
    }
  }
  decode_once_critical_widths(m, w_max, widths);
  // Granule rounding of the steep per-row buffers steps at arbitrary widths; between sparse samples the aligned
  // curve can bulge above the chord (measured short at 416 and at 4095 rows after the class-1 workspace carve),
  // and a step can land between any two sampled widths. w_max is capped by kMaxPrefillRows, so sample every width:
  // the envelope then bounds each width by construction. (Dry sizing only; this runs once at load.)
  for (int w = 1; w <= w_max; ++w) widths.push_back(w);
  if (widths.empty()) {
    const uint64_t narrow = prefill_rows_bytes(m, 256), wide = prefill_rows_bytes(m, 1024);
    *out_row = wide > narrow ? (wide - narrow) / 768 : 0;
    *out_fixed = narrow - std::min<uint64_t>(narrow, 256 * *out_row);
    return;
  }
  for (int w : {FLYX_MAX_ROWS, FLYX_MAX_ROWS + 1, 256, 512, 1024, 2048, 4096}) widths.push_back(w);
  const size_t gran = vmm_granularity();
  // Prefill buffers span two independently VMM-granule-rounded slabs: persistent carried buffers
  // (`prefill_vmm`) and on-demand paged transient workspace (`PagedRuntime`), so rounding adds up to 2 granules.
  prefill_linear_upper_envelope(
      std::move(widths), w_max, uint64_t(gran) * 2u,
      [&](int w) -> uint64_t {
        const LayerMajor lm = prefill_layout(m, w, 0, m->layer_major);
        const size_t raw_set =
            size_add(prefill_carried_bytes(m, w, lm, nullptr), prefill_max_workspace_bytes(m, w, 0));
        // The inputs end the carried slab. Its granule rounding absorbs the last allocation's
        // padding, so the smooth curve uses the exact input size, as it did for standalone inputs.
        const size_t tail = has_vision_stem(m) ? pass_input_bytes(m, w) : 0;
        const size_t pad = (256 - tail % 256) % 256;
        return uint64_t(raw_set - pad + m->qsa_stage_cap_bytes);
      },
      [&](int w) -> uint64_t { return uint64_t(prefill_rows_bytes(m, w)); }, out_fixed, out_row);
}

// The prefill buffers all sessions share, for passes of up to `rows` rows: a
// wider plan replaces them; sessions only borrow them during a pass.  Allocated
// from one VMM slab when the driver supports VMM so tiered strata pools can
// share the same physical memory during decode.
int ensure_prefill_rows(flyx_bmodel* m, int rows) {
  std::lock_guard lock(m->prefill_mu);
  if (device_lost()) return fail_device_lost();
  if (!m->prefill_plans.empty()) rows = std::max(rows, *m->prefill_plans.rbegin());
  const bool want_lm = layer_major_for_rows(m, rows).sub_rows > 0;
  // Wider: always.  Narrower: only over VMM, in place via PoolVmmBuf (make_prefill_rows); without it the
  // buffers stay as wide as the widest plan lowered (one allocation). Mode changes (layer_major vs pass_by_pass)
  // always rebuild to honor explicit program order.
  if (want_lm == m->prefill_lm_active &&
      (rows == m->prefill_rows || (rows < m->prefill_rows && (!m->prefill_vmm || m->prefill_vmm->empty()))))
    return 0;
  const int had = m->prefill_rows;
  try {
    make_prefill_rows(m, rows);
    if (m->qsa_stage_cap_bytes > 0) ensure_qsa_stage(m, /*allow_oom=*/false);
  } catch (const std::exception& e) {
    release_qsa_stage(m);
    // Refused: the buffers the plans alive had, made again where they were (a request plan's width refused while
    // serving left none, and the next prefill read a null buffer); none where even those find no room now.
    if (had > 0 && had != rows) try {
        make_prefill_rows(m, had);
      } catch (const std::exception&) {
      }
    return fail_exception(e, "prefill buffers: ");
  }
  return 0;
}

// Carves a temporary plan's carried buffers from the bytes the paged runtime's prefill plan reserves for them, the
// arena's first (0 driver allocations).  The arena's place is the published plan's, so a kept plan carves again.
void carve_pool_prefill(flyx_bmodel* m, flyx_plan* p, int rows) {
  const size_t total = prefill_carried_bytes(m, rows, p->owned_layer_major, nullptr);
  const size_t at = m->paged->carried_prefill_offset();
  uint8_t* const pool = m->paged->objects().stream_arena_ptr();
  if (!pool || total > m->paged->carried_prefill_bytes() ||
      m->paged->objects().stream_arena_mapped_bytes() < at + total) {
    throw std::out_of_range("carried prefill (" + std::to_string(total) + " B) exceeds the arena's carried bytes (" +
                            std::to_string(m->paged->carried_prefill_bytes()) + " B)");
  }
  size_t off = 0;
  carve_prefill(m, rows, &p->owned_layer_major, &p->owned_prefill_bufs, [&](size_t bytes) {
    void* q = bytes ? pool + at + off : nullptr;
    off += (bytes + 255) / 256 * 256;
    return q;
  });
  audit::row_extents(p->owned_prefill_bufs, pool + at, off);
  p->owned_prefill_alloc = pool + at;
  p->owned_prefill_bytes = 0;
  p->owned_prefill_in_pool = true;
  p->owned_prefill_pool_bytes = total;
  p->owned_prefill_pieces.reset();
}

// A temporary plan's own prefill buffers (flyx_program::temporary: wider passes), leaving the shared prefill buffers
// and the sessions' mappings of them untouched.  Freed on plan_free().  In device pieces where the driver maps them,
// as the shared buffers are (ensure_prefill_rows): on Windows one allocation keeps kPagedFloor free and pieces
// kPiecesFloor.
int alloc_prefill_buffers(flyx_bmodel* m, flyx_plan* p, int rows) {
  std::lock_guard lock(m->prefill_mu);
  const audit::Scope audit_scope("workspace", "loan prefill buffers");
  void* base = nullptr;
  size_t total = 0, held = 0;
  auto pieces = std::make_unique<DevicePieces>();
  try {
    if (p->temporary && m->paged && m->paged->owns_carried_prefill_in_arena(rows, p->owned_layer_major.sub_rows)) {
      carve_pool_prefill(m, p, rows);
      return 0;
    }
    // Allocate ONLY carried buffers in owned_prefill_alloc; per-step temporaries map on demand in PagedRuntime
    // (or live in stream_arena when workspace_in_arena is active).
    const bool ws_in_arena = m->paged && m->paged->owns_prefill_workspace_in_arena(rows, p->owned_layer_major.sub_rows);
    total = prefill_carried_bytes(m, rows, p->owned_layer_major, nullptr);
    const size_t need_all = ws_in_arena ? total : prefill_layout_bytes(m, rows, p->owned_layer_major, nullptr);
    const size_t gran = vmm_granularity();
    device_room((need_all + gran - 1) / gran * gran, pieces_floor());
    base = device_pieces(total, pieces.get());
    held = pieces->bytes;
    if (!base) {
      pieces.reset();
      base = device_malloc(total);
      held = total;
    }
    CK(cudaMemset(base, 0, total));
    size_t off = 0;
    carve_prefill(m, rows, &p->owned_layer_major, &p->owned_prefill_bufs, [&](size_t bytes) {
      void* q = bytes ? static_cast<unsigned char*>(base) + off : nullptr;
      off += (bytes + 255) / 256 * 256;
      return q;
    });
    audit::row_extents(p->owned_prefill_bufs, base, off);
    CK(cudaDeviceSynchronize());
  } catch (const std::exception& e) {
    if (pieces)
      pieces.reset();  // (its release unmaps what it mapped)
    else if (base)
      cudaFree(base);
    p->owned_prefill_alloc = nullptr;
    p->owned_prefill_bytes = 0;
    p->owned_prefill_bufs = {};
    const bool oom = dynamic_cast<const OutOfDeviceMemory*>(&e) != nullptr;
    return (oom ? fail_oom : fail)(std::string("loan prefill buffers: ") + e.what());
  }
  p->owned_prefill_alloc = base;
  p->owned_prefill_bytes = held;
  p->owned_prefill_pieces = std::move(pieces);
  m->owned_prefill_bytes.fetch_add(held, std::memory_order_relaxed);
  return 0;
}

void free_prefill_buffers(flyx_bmodel* m, flyx_plan* p) {
  if (!p || !p->owned_prefill_alloc) return;
  if (p->owned_prefill_in_pool) {
    if (m) {
      std::lock_guard lock(m->prefill_mu);
      if (m->prefill_ev) cudaEventSynchronize(m->prefill_ev);
    }
    p->owned_prefill_alloc = nullptr;
    p->owned_prefill_bytes = 0;
    p->owned_prefill_in_pool = false;
    p->owned_prefill_pool_bytes = 0;
    p->owned_prefill_bufs = {};
    return;
  }
  if (m) {
    std::lock_guard lock(m->prefill_mu);
    if (m->prefill_ev) cudaEventSynchronize(m->prefill_ev);
    if (p->owned_prefill_pieces)
      p->owned_prefill_pieces.reset();
    else
      cudaFree(p->owned_prefill_alloc);
    m->owned_prefill_bytes.fetch_sub(p->owned_prefill_bytes, std::memory_order_relaxed);
    unmap_prefill_workspace(m, nullptr, /*release_to_driver=*/true);
  } else if (p->owned_prefill_pieces) {
    p->owned_prefill_pieces.reset();
  } else {
    cudaFree(p->owned_prefill_alloc);
  }
  p->owned_prefill_alloc = nullptr;
  p->owned_prefill_bytes = 0;
  p->owned_prefill_bufs = {};
}

void build_seq(flyx_bmodel* m, int32_t max_ctx, flyx_seq* s);  // under prefill_mu

namespace {

size_t kv_row_bytes(const KvSpec& k) {
  return size_t(kv_storage::row_bytes(k.nkv, k.hd, k.fmt));
}

// The caches a drafter reads apart from the pass (kv_storage::tier_candidate's drafter_reads), by index in
// m->states.kv: a kv-shared MTP drafter's attention layers (KvSharedMtpBlock, blocks first_layer + 2 i; the drafter
// whose traits say shares_target_kv) read the target's caches in its draft steps a row at a time, at the position
// before the round's (stage_before(kb, -1, 1)).
std::vector<bool> drafter_read_caches(const flyx_bmodel* m) {
  std::vector<bool> reads(m->states.kv.size());
  for (const Block& b : m->blocks) {
    const auto* g = std::get_if<KvSharedMtpBlock>(&b);
    if (!g || g->first_layer < 0) continue;
    for (int l = 0; l < g->layers; ++l) {
      const size_t at = size_t(g->first_layer) + 2 * size_t(l);
      if (at >= m->blocks.size()) break;
      if (const auto* a = std::get_if<AttnBlock>(&m->blocks[at]); a && a->kv >= 0 && size_t(a->kv) < reads.size())
        reads[size_t(a->kv)] = true;
    }
  }
  return reads;
}

// Caches in tiers: the target's, one layer's each, of a size two or more share, since the caches of a size share
// stagings on the device (as large as one's host part): a cache alone of its size would save no device memory.  A
// drafter's stays on the device, and so does every cache a drafter's steps read (drafter_read_caches): Gemma 4's
// global caches (head dim 512) beside its assistant, which stage-ahead's copies of a pass's own rows do not serve.
// Without the assistant they are in tiers as any other: the attentions read the staged view (KvBuf::staged) at every
// head dim they take, 512 on the per-head kernel, attention_rows_mma and k_flash_prefill512 (whose windows of keys,
// FlashWindow, op_test checks), and strata attention, which has no kernels of 512 (strata_supported), keeps no copy
// of such a model's caches: auto reads its every position exactly, an explicit strata is refused (check_strata).
bool tiered_cache(const flyx_bmodel* m, const KvSpec& k) {
  const std::vector<KvSpec>& kv = m->states.kv;
  const auto own = std::find_if(kv.begin(), kv.end(), [&](const KvSpec& c) { return &c == &k; });
  if (own == kv.end()) throw std::logic_error("cuda: tiered_cache of a cache not in the model's state table");
  const std::vector<bool> reads = drafter_read_caches(m);
  auto candidate = [&](size_t i) {
    return kv_storage::tier_candidate(kv[i].layers, kv[i].draft, kv[i].window, kv[i].sparse, reads[i]);
  };
  if (!candidate(size_t(own - kv.begin()))) return false;
  int n = 0;
  for (size_t i = 0; i < kv.size(); ++i) n += candidate(i) && kv_row_bytes(kv[i]) == kv_row_bytes(k);
  return n >= 2;
}

// A QSA layer's cache (KvSpec::sparse): its group and the groups its rows keep, from the attention block that reads it,
// as the planner's spec gives them (paged::qsa_group_keep: grouped_indexer_of_budget).
using QsaShape = paged::QsaGroupKeep;
QsaShape qsa_shape(const flyx_bmodel* m, int kv) {
  for (const Block& blk : m->blocks)
    if (const auto* a = std::get_if<AttnBlock>(&blk); a && a->kv == kv && a->index_state >= 0 && a->group > 0)
      // a DSA layer's K/V stays on the device: no QsaCache (its selection reads a position anywhere)
      return a->index_mode == FLYX_INDEX_DSA ? QsaShape{} : paged::qsa_group_keep(a->group, a->budget);
  return {};
}

// Whether an attention block reads cache kv through a sliding window (AttnBlock::window: gpt-oss's).  attn_layer
// writes a pass's rows into the window's ring before it attends, in one piece (rel_attn_layer and the drafters'
// contexts write a wide pass's rows in sub-chunks), so a pass takes no more rows than the ring holds past the window,
// or, where a pass ring takes the cache (window_pass_ring_caches), a wider one writes and attends through that.
bool attn_window_ring(const flyx_bmodel* m, int kv) {
  for (const Block& blk : m->blocks)
    if (const auto* a = std::get_if<AttnBlock>(&blk); a && a->kv == kv && a->window > 0) return true;
  return false;
}

}  // namespace

namespace {
const PassRingCache* pass_ring_cache(const flyx_bmodel* m, int kv) {
  for (const PassRingCache& c : m->need.pass_rings)
    if (c.kv == kv) return &c;
  return nullptr;
}

// The copies take the pass's position from the host: a capture would replay them at the position it saw.
void refuse_pass_ring_capture(cudaStream_t st) {
  cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(st, &capturing));
  if (capturing != cudaStreamCaptureStatusNone)
    throw std::logic_error("cuda: a pass ring's copies in a graph capture");
}

// Positions [first, first + count) from a ring of `from_slots` slots to one of `to_slots`, `row` bytes a slot: one
// copy a run of slots both hold in order (pass_ring_runs).
void copy_ring_positions(const void* from, int64_t from_slots, void* to, int64_t to_slots, size_t row, int64_t first,
                         int64_t count, cudaStream_t st) {
  for (const PassRingRun& r : pass_ring_runs(first, count, from_slots, to_slots))
    CK(cudaMemcpyAsync(static_cast<uint8_t*>(to) + size_t(r.first % to_slots) * row,
                       static_cast<const uint8_t*>(from) + size_t(r.first % from_slots) * row, size_t(r.count) * row,
                       cudaMemcpyDefault, st));
}

void clear_ring_positions(void* ring, int64_t slots, size_t row, int64_t first, int64_t count, cudaStream_t st) {
  for (const PassRingRun& r : pass_ring_runs(first, count, slots, 0))
    CK(cudaMemsetAsync(static_cast<uint8_t*>(ring) + size_t(r.first % slots) * row, 0, size_t(r.count) * row, st));
}

// The copies of a pass of `rows` rows from s->position through `ring` (window_pass_copies), and the bytes a slot of
// the cache's K (and V) and of its scales.
struct PassRingCopies {
  WindowPassCopies at;
  size_t row = 0, scale_row = 0;
};
PassRingCopies pass_ring_copies(const flyx_seq* s, int kv, const KvRef& ring, int rows) {
  const PassRingCache* c = pass_ring_cache(s->m, kv);
  if (!c || !ring.k || ring.ring <= 0) throw std::logic_error("cuda: no pass ring for cache " + std::to_string(kv));
  PassRingCopies p;
  p.at = window_pass_copies(s->position, rows, c->window, s->kv[size_t(kv)].ring, ring.ring);
  p.row = size_t(c->nkv) * size_t(c->hd) * (c->fp8 ? 1 : sizeof(kv16));
  p.scale_row = c->fp8 ? size_t(c->nkv) * sizeof(float) : 0;
  return p;
}
}  // namespace

KvRef window_pass_ring(const flyx_seq* s, const RowBufs& b, int kv, int rows) {
  const KvBuf& kb = s->kv[size_t(kv)];
  const PassRingCache* c = pass_ring_cache(s->m, kv);
  if (!c || !kb.swa_ring || kb.ring <= 0) return {};
  const int64_t room = window_ring_room(kb.ring, kb.sink, c->window);
  if (rows <= room) return {};
  if (!b.pass_rings || rows > b.pass_ring_rows || kb.sink != 0 || kb.vk || kb.pageable || kb.qsa_host() || kb.kq)
    throw std::logic_error("cuda: a pass of " + std::to_string(rows) + " rows, more than the " + std::to_string(room) +
                           " cache " + std::to_string(kv) + "'s ring holds past its window, without a pass ring for it");
  const PassRingLayout layout = pass_ring_layout(s->m->need.pass_rings, int(s->m->states.kv.size()), b.pass_ring_rows);
  const PassRingPlace& p = layout.place[size_t(kv)];
  uint8_t* base = b.pass_rings + p.at;
  KvRef r;
  r.k = base + p.planes.k;
  r.v = base + p.planes.v;
  if (c->fp8) {
    r.ks = reinterpret_cast<float*>(base + p.planes.ks);
    r.vs = reinterpret_cast<float*>(base + p.planes.vs);
  }
  r.ring = int(p.slots);
  return r;
}

void window_pass_ring_begin(const flyx_seq* s, int kv, const KvRef& ring, int rows, cudaStream_t st) {
  refuse_pass_ring_capture(st);
  const PassRingCopies p = pass_ring_copies(s, kv, ring, rows);
  const KvRef cache = s->kv[size_t(kv)].ref();
  const int64_t slots = s->kv[size_t(kv)].ring;
  const WindowPassCopies& at = p.at;
  clear_ring_positions(ring.k, ring.ring, p.row, at.clear_first, at.clear_count, st);
  clear_ring_positions(ring.v, ring.ring, p.row, at.clear_first, at.clear_count, st);
  copy_ring_positions(cache.k, slots, ring.k, ring.ring, p.row, at.in_first, at.in_count, st);
  copy_ring_positions(cache.v, slots, ring.v, ring.ring, p.row, at.in_first, at.in_count, st);
  if (p.scale_row) {
    clear_ring_positions(ring.ks, ring.ring, p.scale_row, at.clear_first, at.clear_count, st);
    clear_ring_positions(ring.vs, ring.ring, p.scale_row, at.clear_first, at.clear_count, st);
    copy_ring_positions(cache.ks, slots, ring.ks, ring.ring, p.scale_row, at.in_first, at.in_count, st);
    copy_ring_positions(cache.vs, slots, ring.vs, ring.ring, p.scale_row, at.in_first, at.in_count, st);
  }
}

void window_pass_ring_end(const flyx_seq* s, int kv, const KvRef& ring, int rows, cudaStream_t st) {
  refuse_pass_ring_capture(st);
  const PassRingCopies p = pass_ring_copies(s, kv, ring, rows);
  const KvRef cache = s->kv[size_t(kv)].ref();
  const int64_t slots = s->kv[size_t(kv)].ring;
  const WindowPassCopies& at = p.at;
  copy_ring_positions(ring.k, ring.ring, cache.k, slots, p.row, at.back_first, at.back_count, st);
  copy_ring_positions(ring.v, ring.ring, cache.v, slots, p.row, at.back_first, at.back_count, st);
  if (p.scale_row) {
    copy_ring_positions(ring.ks, ring.ring, cache.ks, slots, p.scale_row, at.back_first, at.back_count, st);
    copy_ring_positions(ring.vs, ring.ring, cache.vs, slots, p.scale_row, at.back_first, at.back_count, st);
  }
}

namespace {

// Whether that cache goes to host memory (BackendOptions::qsa_host): asked for, or (auto) where the layout puts
// positions in host memory, for a context past the positions below sink.  The layout's device part sets nothing
// else: a QSA layer's device cells are as many at any split (KvBuf::qsa).
bool qsa_hosted(const flyx_bmodel* m, const flyx_seq* s, const QsaShape& q, int dev_pos_override = -1) {
  if (q.group <= 0 || q.keep <= 0 || m->opt.qsa_host == 0) return false;
  if (s->max_ctx <= kv_storage::qsa_sink(q.group, q.keep)) return false;  // speculative padding cannot extend the context
  const int dp = dev_pos_override >= 0 ? dev_pos_override : s->device_positions;
  return m->opt.qsa_host == 1 || (dp >= 0 && dp < s->max_ctx);
}

// In auto mode (qsa_host != 1), a single-layer target QSA cache covered by paged ObjectTable kv_exact objects
// stays on paged KV slots so UnifiedPlanner places it in Keep::resident or pinned Keep::host_read with demand paging,
// avoiding the legacy upfront full-cap QsaCache host allocation. Explicit qsa_host=1 keeps the legacy QsaCache path.
bool qsa_uses_paged(const flyx_bmodel* m, const flyx_seq* s, int kv_idx, int paged_v) {
  if (!m || !s || !s->allow_paged_kv || m->opt.qsa_host == 1 || !m->paged) return false;
  if (kv_idx < 0 || size_t(kv_idx) >= m->states.kv.size() || paged_v < 0) return false;
  const KvSpec& k = m->states.kv[size_t(kv_idx)];
  if (k.draft || k.layers != 1) return false;
  return paged::has_paged_kv_visit(m, paged_v);
}

// Whether strata attention's kernels take every attention block that reads a cache in tiers, at `bits` bits (none
// with sinks, which the low-bit copy's kernels do not take, nor with rotary factors of its own, AttnBlock::rope:
// proportional rotary, behind which no low-bit copy has been read).
bool strata_takes(const flyx_bmodel* m, int bits) {
  for (const Block& blk : m->blocks) {
    if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      const KvSpec& k = m->states.kv[size_t(a->kv)];
      if (tiered_cache(m, k) && (a->sinks || a->rope || !strata_supported(a->nh, a->nkv, a->hd, bits)))
        return false;
    } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      const KvSpec& k = m->states.kv[size_t(r->kv)];
      if (tiered_cache(m, k) && (k.nvfp4() || !strata_supported(r->nh, r->nkv, r->hd, bits))) return false;
    }
  }
  return true;
}

// FLYX_KV_AUTO's advice (FLYX_STRATA_ADVISE), its two bounds: the earlier one is the switch.
//
// Resident: the latest switch a layout's every position on the device takes.  Exact attention over many positions
// is slower than the copy's scan even with all of them on the device (RTX 5090, Inkling-2-Mini at 1M: plain rounds
// 14% slower at 150k than through the copy, 29% at 300k; DSpark's rounds of up to 8 rows 50% and 71%), and where
// it starts to lose is a measurement of the GPU, the shapes and the rounds, none of which is here yet.  Until it is,
// the switch the open locked (flyx_bmodel::auto_from: the engine's compatibility estimate, as before ABI 60), and
// none without one.  Measured per-SKU cost profiles are what replace this function.
int resident_switch(const flyx_bmodel* m, const flyx_seq_layout*) {
  return m->auto_from >= 0 ? m->auto_from : INT32_MAX;
}

// The host: a row before the switch reads every position, those past the device's part over the bus every round
// (Qwen3.8-27B: 33 MB for every 1,000 positions, ~1.3 ms on PCIe 5.0 x8), so no later than the device's part.  A
// device part shorter than kAutoExactFloor still keeps the first kAutoExactFloor positions exact (the context, if
// shorter): a short conversation reads them over the bus for as long as it is short (136 MB a round at 4,096 on the
// 27B, ~5 ms) and keeps exact attention's output.  The device holding every position: no bound.
constexpr int kAutoExactFloor = 4096;
int host_switch(const flyx_seq_layout* l) {
  const int ctx = std::max(0, l->max_ctx);
  const int dev = std::clamp(l->device_positions, 0, ctx);  // INT32_MAX: every position on the device
  if (dev >= ctx) return ctx;
  return dev >= kAutoExactFloor ? dev : std::min(ctx, kAutoExactFloor);
}

// Helper: count the target's KV caches (non-draft KvSpecs in layer order).
int target_kv_count(const flyx_bmodel* m) {
  int n = 0;
  for (const KvSpec& k : m->states.kv)
    if (!k.draft) ++n;
  return n;
}

int effective_device_positions(const flyx_seq_layout* l, const flyx_seq* s) {
  if (s && !s->device_positions_per_cache.empty()) {
    return *std::min_element(s->device_positions_per_cache.begin(), s->device_positions_per_cache.end());
  }
  if (l && l->n_device_positions > 0 && l->device_positions_per_cache) {
    int mn = INT32_MAX;
    for (int32_t i = 0; i < l->n_device_positions; ++i) mn = std::min(mn, std::max(0, l->device_positions_per_cache[i]));
    return mn;
  }
  return l ? std::max(0, l->device_positions) : 0;
}

int effective_copy_host(const flyx_seq_layout* l) {
  if (l && l->n_copy_host > 0 && l->copy_host_per_cache) {
    int count = 0;
    for (int32_t i = 0; i < l->n_copy_host; ++i) count += (l->copy_host_per_cache[i] != 0) ? 1 : 0;
    return count;
  }
  return l ? std::max(0, l->copy_host) : 0;
}

void apply_layout_boundaries(const flyx_seq_layout* l, flyx_seq* s) {
  s->device_positions = effective_device_positions(l, s);
  s->copy_host = effective_copy_host(l);
}

// The earlier of the two bounds: the switch the open locked (resident_switch) and the host's (host_switch).
int advise_switch(const flyx_bmodel* m, const flyx_seq_layout* l) {
  return std::min(resident_switch(m, l), host_switch(l));
}

}  // namespace

// The layout's method for the sequence: exact, strata with a low-bit copy of 2 to 4 bits, or exact below a switch
// and strata past it.  FLYX_KV_AUTO's switch, the first match of: a backend option's strata_from (the user's); the
// layout's strata_from (ABI 60: a position, -1 for 0, FLYX_STRATA_ADVISE for advise_switch's); the switch the open
// locked; the device's part plus kStrataHostExact.  seq_size and seq_new_in both take it from here, so a session
// built from the layout a size was asked for has the same switch, stagings and bytes.  A session whose every position
// is exact keeps no copy, and so does one of a model whose attention strata's kernels do not take (MiniCPM5-1B's 8
// query heads a KV head): exact is the method auto has left.
bool take_method(const flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq* s) {
  if (!layout || !m) return false;
  if (layout->n_device_positions < 0 || layout->n_copy_host < 0) return false;
  if (!paged::paged_kv_mode_known(layout->paged_kv)) return false;  // ABI 113: no such FLYX_PAGED_KV_*
  if (layout->bound_pass_rows < 0) return false;
  s->paged_kv_mode = layout->paged_kv;
  s->own.bound_pass_rows = layout->bound_pass_rows;  // build_seq clamps it to the passes the sequence takes
  const int t_kv = target_kv_count(m);
  s->device_positions_per_cache.clear();
  if (layout->n_device_positions > 0) {
    if (!layout->device_positions_per_cache || layout->n_device_positions != t_kv) return false;
    s->device_positions_per_cache.reserve(size_t(t_kv));
    for (int32_t i = 0; i < layout->n_device_positions; ++i) {
      if (layout->device_positions_per_cache[i] < 0) return false;
      s->device_positions_per_cache.push_back(layout->device_positions_per_cache[i]);
    }
  }
  s->copy_host_per_cache.clear();
  if (layout->n_copy_host > 0) {
    if (!layout->copy_host_per_cache || layout->n_copy_host != t_kv) return false;
    s->copy_host_per_cache.reserve(size_t(t_kv));
    for (int32_t i = 0; i < layout->n_copy_host; ++i) {
      if (layout->copy_host_per_cache[i] < 0) return false;
      s->copy_host_per_cache.push_back(layout->copy_host_per_cache[i]);
    }
  }
  if (layout->strata_from < FLYX_STRATA_ADVISE) return false;  // no such switch
  if (layout->method == FLYX_KV_READ_ALL) return true;
  const int bits = layout->method_arg ? layout->method_arg : 2;
  if (bits < 2 || bits > 4) return false;  // the copy's bits, asked for whether auto then keeps a copy or not
  if (layout->method == FLYX_KV_AUTO) {
    int from = 0;
    if (const int user = m->opt.kernels.strata_from; user >= 0) {
      from = user;
    } else if (layout->strata_from > 0) {
      from = layout->strata_from;
    } else if (layout->strata_from == FLYX_STRATA_AT_ZERO) {
      from = 0;
    } else if (layout->strata_from == FLYX_STRATA_ADVISE) {
      from = advise_switch(m, layout);
    } else if (m->auto_from >= 0) {
      from = m->auto_from;
    } else {
      const long long past = (long long)effective_device_positions(layout, s) + kStrataHostExact;
      from = int(std::min<long long>(INT32_MAX, past));
    }
    if (from >= layout->max_ctx || !strata_takes(m, bits)) return true;
    s->strata_from = from;
  } else if (layout->method != FLYX_KV_STRATA) {
    return false;
  }
  s->kv_method = FLYX_KV_STRATA;
  s->kv_bits = bits;
  return true;
}

uint64_t query_pinned_budget(const BackendOptions& options) {
  if (options.pinned_host_mb >= 0) return uint64_t(options.pinned_host_mb) << 20;
  return host_pinned_budget();
}

namespace {
size_t quote_paged_draft(const flyx_bmodel* m, flyx_seq* s);

// build_sequence holds prefill_mu through the quote, optional trim and arena allocation.
// The already-priced draft scratch is a future loan, not more bytes in the external arena.
void admit_session_arena(flyx_bmodel* m, flyx_seq& probe, uint64_t session) {
  auto& pool = m->paged->device_pool();
  const size_t gran = vmm_supported() ? vmm_granularity() : 0;
  const size_t need = gran ? vmm::round_up(probe.arena_dev_bytes, gran) : probe.arena_dev_bytes;
  const size_t pooled = gran ? quote_paged_draft(m, &probe) : 0;
  const size_t returned = reclaim_idle_for(pool, need, [] { return device_spare(pieces_floor()); }, pooled);
  if (m->verbose) {
    const auto usage = pool.usage();
    std::fprintf(stderr, "flyx-cuda: session bytes device=%d epoch=%llu session=%llu arena=%zu deferred=%zu "
                         "returned=%zu lent=%zu idle=%zu\n", pool.device(), (unsigned long long)m->paged->backing_epoch(),
                 (unsigned long long)session, need, pooled, returned, usage.lent, usage.idle);
  }
}

// The pinned host memory a session's K/V may take: none, unlimited or the pinned budget, by pageable_kv.
uint64_t kv_pinned_budget(const BackendOptions& options) {
  if (options.pageable_kv == PageableKvMode::off) return UINT64_MAX;
  if (options.pageable_kv == PageableKvMode::on) return 0;
  return query_pinned_budget(options);
}

int new_seq(flyx_bmodel* m, const flyx_seq_layout* layout, bool capture_only, flyx_seq** out) {
  if (out) *out = nullptr;
  if (device_lost()) return fail_device_lost();
  // Every sequence, a capture-only one (count_round_graphs) too: its rounds would visit MoE layers that hold no planes
  // yet.  seq_size prices the plans no session counted at their ceiling until the pack (graphs.cpp), never asking.
  if (m->skeleton != nullptr)
    return fail("seq_new: publish the load resource plan to pack expert weights before opening a sequence");
  // Sample the WDDM pinned budget once so dry-run sizing and real allocation choose the identical hybrid split.
  const uint64_t pinned_budget = kv_pinned_budget(m->opt);
  // Dry-run first to measure the exact arena sizes so the real build performs one device and one host allocation
  // instead of hundreds of per-layer cudaMalloc/cudaHostAlloc calls.
  flyx_seq probe;
  if (!take_method(m, layout, &probe)) return fail("seq_new: a K/V layout this backend does not read");
  probe.dry = true;
  probe.pinned_budget = pinned_budget;
  apply_layout_boundaries(layout, &probe);
  const bool allow_paged_kv = paged::build_takes_slots(layout->paged_kv, capture_only, m->paged != nullptr);
  if (allow_paged_kv && !layout->session_id)
    return fail("seq_new: a FLYX_PAGED_KV_OWNER sequence needs a session id to bind paged K/V of its own");
  probe.allow_paged_kv = allow_paged_kv;
  auto s = std::make_unique<flyx_seq>();
  if (!take_method(m, layout, s.get())) return fail("seq_new: a K/V layout this backend does not read");
  s->capture_only = capture_only;
  s->allow_paged_kv = allow_paged_kv;
  s->pinned_budget = pinned_budget;
  apply_layout_boundaries(layout, s.get());
  try {
    build_sequence(m->prefill_mu, probe, *s, [&](flyx_seq& seq) {
      if (&seq == s.get() && !capture_only && m->paged) admit_session_arena(m, probe, layout->session_id);
      // The dry run sizes against the load template. Only a real sequence reserves private VAs.
      if (&seq == s.get() && allow_paged_kv) {
        m->paged->attach_session(layout->session_id);
        seq.session_id = layout->session_id;
      }
      build_seq(m, layout->max_ctx, &seq);
    });
    if (m->cpu_execution && !capture_only) {
      if (auto* pool = m->cpu_workers(); pool && s->own.hybrid_box) pool->add(s->own.hybrid_box);
    }
  } catch (const std::exception& e) {
    if (s->session_id) {
      std::lock_guard lock(m->prefill_mu);
      m->paged->detach_session(s->session_id);
    }
    s.reset();
    // The session's page-locked memory refused (OutOfHostMemory: its arena, its pinned buffers) is FLYX_ERR_HOST_OOM:
    // a server releases a session at rest for it, or answers a request it cannot serve now (503).  Not FLYX_ERR_OOM,
    // which the load (its elastic fit) reads as the device's room, keeping fewer experts on it, which asks more of the
    // host; nor anywhere but here (fail_exception's -1 elsewhere).
    const int rc = fail_exception(e, "seq_new: ");
    return rc == -1 && dynamic_cast<const OutOfHostMemory*>(&e) ? FLYX_ERR_HOST_OOM : rc;
  }
  // Capture-only scratch sequences (count_round_graphs) never execute kernels and are destroyed
  // directly via delete without calling seq_free; registering them in active_seqs leaves a dangling
  // flyx_seq* whose destroyed cudaStream_t crashes drain_model_weight_streams in nvcuda64.dll.
  if (!capture_only) {
    std::lock_guard<std::mutex> slock(m->active_seqs_mu);
    m->active_seqs.push_back(s.get());
  }
  *out = s.release();
  return 0;
}

}  // namespace

int seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out) {
  return new_seq(m, layout, false, out);
}

int seq_new(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out) {
  const flyx_seq_layout all{max_ctx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  return seq_new_in(m, &all, out);
}

int seq_new_capture(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out) {
  const flyx_seq_layout all{max_ctx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  return new_seq(m, &all, true, out);
}

namespace {

// The groups a row (a round's, or a prompt pass's) fetches into a QSA layer's cache of `slots` groups, from the
// reuse distances measured on the model's tiles of that kind: the cache holds about the groups selected in the last
// T tiles, T where their count (n x the sum over t < T of P(distance > t), Denning's working set) reaches the slots,
// and a tile of n groups misses n x P(distance > T), shared by its rows.  Before any tile of the kind was measured, as
// if each row's `keep` groups were drawn at random from the context's `groups`.
double qsa_fetched(const flyx_bmodel::QsaReuse& r, int slots, int keep, int groups) {
  if (r.n == 0 || r.tiles == 0 || r.rows == 0)
    return keep * std::max(0.0, 1.0 - double(slots) / double(std::max(1, groups)));
  const double per_row = double(r.tiles) / double(r.rows);  // a tile's misses, a row's share
  const double n = double(r.n) / double(r.tiles), total = double(r.n);
  auto survival = [&](double t) {  // P(distance > t): integer distances uniform within a bucket [2^b, 2^(b+1))
    double above = double(r.cold);
    for (int b = 0; b < kQsaReuseBuckets; ++b) {
      const double lo = std::ldexp(1.0, b), hi = std::ldexp(1.0, b + 1);
      if (t < lo) above += double(r.hist[b]);
      else if (t < hi - 1) above += double(r.hist[b]) * (hi - 1 - t) / (hi - lo);
    }
    return above / total;
  };
  const double end = std::ldexp(1.0, kQsaReuseBuckets);
  double w = 0, t = 0, s = survival(0);
  while (t < end) {
    const double next = t < 16 ? t + 1 : t * 1.0905077326652577;  // 2^(1/8)
    const double s_next = survival(next), add = n * (s + s_next) / 2 * (next - t);
    if (w + add >= slots) return per_row * n * (s + (s_next - s) * (slots - w) / add);
    w += add, t = next, s = s_next;
  }
  return per_row * n * s;  // the cache outlasts every distance measured: the cold groups alone
}


// What a row of a decode round, and of a prompt pass, reads into the caches of the QSA layers in host memory
// (flyx_seq_size::qsa_round_bytes, qsa_prompt_bytes).
void qsa_row_bytes(flyx_bmodel* m, const flyx_seq& s, uint64_t* round, uint64_t* prompt) {
  flyx_bmodel::QsaReuse r, p;
  {
    std::lock_guard<std::mutex> lock(m->qsa_mu);
    r = m->qsa_reuse, p = m->qsa_prompt_reuse;
  }
  double a = 0, b = 0;
  for (const KvBuf& kb : s.kv) {
    if (!kb.qsa_host()) continue;
    const QsaCache& c = kb.qsa;
    const double group =
        double(c.group) * (double(c.host_k_row) + double(c.host_v_row) + (kb.ks ? 2.0 * c.nkv * sizeof(float) : 0.0));
    const int groups = std::max(1, s.max_ctx / c.group);
    a += qsa_fetched(r, c.slots, c.keep, groups) * group;
    b += qsa_fetched(p, c.slots, c.keep, groups) * group;
  }
  *round = uint64_t(a + 0.5), *prompt = uint64_t(b + 0.5);
}

}  // namespace

int seq_size_with_reuse(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out, size_t* gather_pool,
                        size_t* gather_lse, std::vector<int8_t>* homes) {
  flyx_seq s;
  if (!take_method(m, layout, &s)) return fail("a K/V layout this backend does not read");
  s.dry = true;
  s.dry_demand_end = layout->demand_end;
  s.allow_paged_kv = paged::dry_takes_slots(layout->paged_kv, m->paged != nullptr, vmm_supported());
  s.pinned_budget = kv_pinned_budget(m->opt);
  apply_layout_boundaries(layout, &s);
  size_t lazy_device = 0;
  GraphRoom room;  // for its round graphs: the device memory the driver takes for them
  try {
    {
      std::lock_guard lock(m->prefill_mu);
      build_seq(m, layout->max_ctx, &s);
      lazy_device = quote_paged_draft(m, &s);
    }
    // Plans no session captured yet sized first (graphs.cpp); before the experts open deferred are packed, estimated
    // from their programs (no round of them may be captured then), and counted on the packed layers at the next.
    room = graph_room(s, true);
  } catch (const std::exception& e) {
    return fail_exception(e);
  }
  *out = {};
  // Include the VMM granularity rounding of the device arena so --vram-reserve 0 does not undercount the last piece.
  size_t arena_pad = 0;
  if (vmm_supported() && (s.arena_dev_bytes || s.page_spill_vram))
    arena_pad = arena_padding(s.arena_dev_bytes, s.page_spill_vram, vmm_granularity());
  out->device = s.dry_bytes + arena_pad + s.page_spill_vram + room.total() + lazy_device;
  out->host = s.dry_host_bytes + s.page_spill_host;
  out->host_mapped = s.dry_mapped_bytes;
  // What the session pins past the room the process may still pin: its host bytes but the K/V's pageable layers (the
  // split above already put as many K/V layers there as it takes to fit, so the rest is what no spill gives back: the
  // low-bit copies its rounds stream, the checkpoints and the staging).  seq_new's cudaHostAlloc of them fails there:
  // Qwen4-35B UD-Q5_K_XL under `flyx serve` defaults on an RTX 5070 Ti with 32 GB of RAM left 0 to 665 MB of Windows'
  // budget after the expert pages and published 391K to 1M tokens, whose session no request could make.  The room is
  // the live budget (Windows' lend less the process's usage, the weights' pins among it; unlimited elsewhere), never
  // an explicit pinned_host_mb: that caps the K/V's page-locked layers (kv_pinned_budget, the split above), not the
  // checkpoints and staging every session pins, so pinned_host_mb=0 off Windows refused every context.
  const uint64_t pinned_room = host_pinned_budget();
  const uint64_t locked = s.dry_host_bytes - std::min(s.dry_host_bytes, s.dry_pageable_bytes);
  out->pinned_short = pinned_room != UINT64_MAX && locked > pinned_room ? locked - pinned_room : 0;
  out->pinned = locked;
  out->demand_device = s.dry_demand_bytes;
  out->unpaged_device = s.arena_dev_bytes + arena_pad + s.page_spill_vram + room.total() + lazy_device;
  out->graph_device = room.own;
  out->graph_batch_device = room.batch;
  out->device_positions = std::min(s.device_positions, layout->max_ctx);
  out->strata_from = s.kv_method == FLYX_KV_STRATA ? s.strata_from : layout->max_ctx;
  out->copies = s.copies;
  // ABI 113: the capacity the build gave it, whether it bound the slots' objects, and its caches' homes: the target's,
  // then the drafters' (ABI 147), each list in state order, which for the drafters' is their drafter ordinal.
  out->kv_cap = s.cap;
  out->rows_cap = s.rows_cap;
  out->wide_rows = m->wide_rows;
  out->draft_ring_slots = s.dring.slots();
  out->paged = s.binds_paged_slots() ? 1 : 0;
  out->n_kv_home = target_kv_count(m);
  out->n_draft_kv_home = int32_t(m->states.kv.size()) - out->n_kv_home;
  if (homes) {
    homes->clear();
    if (s.kv_home.size() != m->states.kv.size()) return fail("seq_kv_geometry: a cache the build placed nowhere");
    for (bool draft : {false, true})
      for (size_t i = 0; i < s.kv_home.size(); ++i)
        if (m->states.kv[i].draft == draft) homes->push_back(s.kv_home[i]);
  }
  qsa_row_bytes(m, s, &out->qsa_round_bytes, &out->qsa_prompt_bytes);
  if (gather_pool) *gather_pool = s.transient_pool_bytes;
  if (gather_lse) *gather_lse = s.strata.lse ? s.strata_lse_bytes : 0;
  return 0;
}

int seq_size(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out) {
  return seq_size_with_reuse(m, layout, out, nullptr, nullptr);
}

int seq_kv_geometry(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out, int32_t* homes,
                    int32_t n) try {
  if (!m || !layout || !out) return fail("seq_kv_geometry: null argument");
  if (n < 0 || (n > 0 && !homes)) return fail("seq_kv_geometry: homes holds no " + std::to_string(n) + " entries");
  std::vector<int8_t> placed;
  if (const int r = seq_size_with_reuse(m, layout, out, nullptr, nullptr, &placed); r != 0) return r;
  for (size_t i = 0; i < placed.size() && i < size_t(n); ++i) homes[i] = placed[i];
  return 0;
} catch (const std::exception& e) {
  return fail_exception(e, "seq_kv_geometry: ");
}

int memory(flyx_bmodel* m, flyx_memory_info* out) {
  *out = {};
  if (device_lost()) return fail_device_lost();  // an engine asks after a failure (FLYX_ERR_DEVICE)
  std::shared_lock residency(m->residency_mu);
  out->weights = m->bytes;
  {
    std::lock_guard lock(m->prefill_mu);
    out->workspace = m->prefill_bytes + m->owned_prefill_bytes.load(std::memory_order_relaxed) +
                     m->qsa_stage_held.load(std::memory_order_acquire) +
                     m->prefill_embeds_cap * sizeof(float) +
                     m->prefill_embed_rows_cap * sizeof(int32_t) +
                     m->prefill_pos3d_cap * sizeof(int32_t);
  }
  size_t fr = 0, tot = 0;
  if (!gpu_memory(&fr, &tot)) return fail("cudaMemGetInfo failed");
  out->free = fr;
  out->total = tot;
  out->process = gpu_process_memory();
  out->reserve_floor = device_reserve_floor();
  // Live WDDM local-segment headroom (every load's paged residency) so temporary prefill allocations and the solver
  // share the exact same live DXGI limit.
  out->reserve_floor = wddm_budget_reserve(fr, out->reserve_floor);
  out->granularity = vmm_piece_bytes();
  // Exclude live external PoolVmmBuf allocations (session Strata scratch / SparseKvFetcher + persistent
  // workspace prefill_vmm / qsa_stage_vmm, already accounted in session / workspace) from reclaimable paged_device.
  // Non-VMM fallback pageable_stage_bytes (0 when backed by DevicePool) is added alongside.
  const size_t paged_dev = m->paged_dev_bytes.load(std::memory_order_relaxed);
  const size_t ext_dev = m->external_pool_bytes();
  out->paged_device = (paged_dev > ext_dev ? (paged_dev - ext_dev) : 0) +
                      m->pageable_stage_bytes.load(std::memory_order_relaxed);
  out->paged_pinned = m->paged ? (uint64_t(m->paged->host_pool().created_bytes()) +
                                  uint64_t(m->paged->transfer_engine().total_accounted_pinned_bytes()))
                               : m->pinned_weight_bytes.load(std::memory_order_relaxed);
  out->paged_pageable = m->pageable_weight_bytes.load(std::memory_order_relaxed);
  out->reclaimable_device = 0;
  return 0;
}

void strata_scratch(const flyx_bmodel* m, flyx_seq* s, StrataScratch& st, int rows, int nh, int nkv, int hd,
                    int g_hd) {
  if (!g_hd) g_hd = nh / nkv * hd;
  st.lse_stride = ((s->cap + 1) / 2 + 7) / 8 * 8;
  st.sel_stride = std::max(1, st.how.groups(s->cap));
  st.sel = s->alloc<int>(size_t(rows) * nkv * st.sel_stride);
  st.sel_n = s->alloc<int>(size_t(rows) * nkv);
  // the selection's chunks: about strata_chunk pairs each (default kStrataSelDefaultChunk = 4096),
  // capped at kStrataSelChunks so contexts past 1M scale up to kStrataSelChunk (4M positions max)
  const int per = m->opt.kernels.strata_chunk;
  st.chunks = int(std::clamp<int64_t>((int64_t(st.lse_stride) + per - 1) / per, 1, kStrataSelChunks));
  if ((st.lse_stride + st.chunks - 1) / st.chunks > kStrataSelChunk)  // past 4M positions
    throw std::runtime_error("flyx-cuda: strata attention takes contexts up to " +
                             std::to_string(2 * kStrataSelChunk * kStrataSelChunks) + " positions");
  size_t lse_bytes = 0;
  st.cand = nullptr;
  st.cand_key = nullptr;
  st.cand_n = nullptr;
  if (!st.how.recent_only()) {
    const size_t lse_elems = size_t(rows) * nh * st.lse_stride;
    lse_bytes = lse_elems * sizeof(__half);
    st.lse = s->alloc<__half>(lse_elems);
    if (&st == &s->strata) s->strata_lse_bytes = lse_bytes;
    if (st.chunks > 1) {
      const size_t ncand = size_t(rows) * nkv * st.chunks * st.sel_stride;
      st.cand = s->alloc<int>(ncand);
      st.cand_key = s->alloc<uint32_t>(ncand);
      st.cand_n = s->alloc<int>(size_t(rows) * nkv * st.chunks);
    }
  }
  st.qr = s->alloc<float>(size_t(rows) * nh * hd);
  const size_t delta_floats = size_t(rows) * nkv * st.slices * (2 * size_t(g_hd) + 8);
  // k_strata_select_part is the last reader of st.lse; k_strata_delta only writes st.delta afterward.
  if (st.lse && lse_bytes >= delta_floats * sizeof(float))
    st.delta = reinterpret_cast<float*>(st.lse);
  else
    st.delta = s->alloc<float>(delta_floats);
}

namespace {
// The lazy allocation is separate from the sequence arena. Use its exact layout for both the quote and activation.
size_t paged_strata_layout(const flyx_bmodel* m, flyx_seq* s, StrataScratch& st, int rows) {
  st.how.denom =
      m->opt.kernels.strata_denom >= 0 ? m->opt.kernels.strata_denom : kv_storage::strata_default_denom(2);
  st.how.least = m->opt.kernels.strata_least;
  st.how.recent = m->opt.kernels.strata_recent;
  st.how.most = m->opt.kernels.strata_most;
  const int nh = s->paged_strata_nh;
  const int nkv = s->paged_strata_nkv;
  const int hd = s->paged_strata_hd;
  const int g_hd = s->paged_strata_g_hd > 0 ? s->paged_strata_g_hd : (nh / nkv * hd);
  st.lse_stride = ((s->cap + 1) / 2 + 7) / 8 * 8;
  st.sel_stride = std::max(1, st.how.groups(s->cap));
  const int per = m->opt.kernels.strata_chunk;
  st.chunks = int(std::clamp<int64_t>((int64_t(st.lse_stride) + per - 1) / per, 1, kStrataSelChunks));
  if ((st.lse_stride + st.chunks - 1) / st.chunks > kStrataSelChunk)
    throw std::runtime_error("flyx-cuda: strata attention takes contexts up to " +
                             std::to_string(2 * kStrataSelChunk * kStrataSelChunks) + " positions");
  size_t total = 0;
  auto reserve = [&](size_t bytes) -> size_t {
    const size_t off = total;
    total = size_add(total, checkpoint_align(bytes));
    return off;
  };
  const size_t sel_off = reserve(size_t(rows) * nkv * st.sel_stride * sizeof(int));
  const size_t sel_n_off = reserve(size_t(rows) * nkv * sizeof(int));
  size_t lse_off = 0, lse_bytes = 0, cand_off = 0, cand_key_off = 0, cand_n_off = 0;
  const bool need_cand = !st.how.recent_only() && st.chunks > 1;
  if (!st.how.recent_only()) {
    lse_bytes = size_t(rows) * nh * st.lse_stride * sizeof(__half);
    lse_off = reserve(lse_bytes);
    if (need_cand) {
      const size_t ncand = size_t(rows) * nkv * st.chunks * st.sel_stride;
      cand_off = reserve(ncand * sizeof(int));
      cand_key_off = reserve(ncand * sizeof(uint32_t));
      cand_n_off = reserve(size_t(rows) * nkv * st.chunks * sizeof(int));
    }
  }
  const size_t qr_off = reserve(size_t(rows) * nh * hd * sizeof(float));
  const size_t delta_bytes = size_t(rows) * nkv * st.slices * (2 * size_t(g_hd) + 8) * sizeof(float);
  const bool alias_delta = !st.how.recent_only() && lse_bytes >= delta_bytes;
  const size_t delta_off = alias_delta ? lse_off : reserve(delta_bytes);
  if (s->dry) return total;
  if (m->paged && vmm_supported()) {
    if (!s->paged_strata_vmm) s->paged_strata_vmm.reset(new paged::PoolVmmBuf());
    const size_t prev_mapped = s->paged_strata_vmm_bytes;
    s->paged_strata_vmm->allocate(&m->paged->device_pool(), total);
    const size_t now_mapped = s->paged_strata_vmm->mapped_bytes();
    if (now_mapped >= prev_mapped) {
      m->paged_session_ext_dev_bytes.fetch_add(now_mapped - prev_mapped, std::memory_order_relaxed);
    } else {
      m->paged_session_ext_dev_bytes.fetch_sub(prev_mapped - now_mapped, std::memory_order_relaxed);
    }
    s->paged_strata_vmm_bytes = now_mapped;
    s->paged_strata_buf = s->paged_strata_vmm->bytes_ptr();
    s->paged_strata_buf_bytes = total;
  } else {
    CK(cuda_alloc_device(&s->paged_strata_buf, total));
    s->paged_strata_buf_bytes = total;
  }
  uint8_t* base = s->paged_strata_buf;
  st.sel = reinterpret_cast<int*>(base + sel_off);
  st.sel_n = reinterpret_cast<int*>(base + sel_n_off);
  st.lse = nullptr;
  st.cand = nullptr;
  st.cand_key = nullptr;
  st.cand_n = nullptr;
  if (!st.how.recent_only()) {
    st.lse = reinterpret_cast<__half*>(base + lse_off);
    if (need_cand) {
      st.cand = reinterpret_cast<int*>(base + cand_off);
      st.cand_key = reinterpret_cast<uint32_t*>(base + cand_key_off);
      st.cand_n = reinterpret_cast<int*>(base + cand_n_off);
    }
  }
  st.qr = reinterpret_cast<float*>(base + qr_off);
  st.delta = reinterpret_cast<float*>(base + delta_off);
  s->strata_rows = rows;
  s->strata_lse_bytes = lse_bytes;
  if (m->verbose) {
    std::fprintf(stderr, "flyx-cuda: lazy paged strata scratch allocated: %.1f MiB (rows=%d, cap=%d)\n",
                 double(total) / double(1 << 20), rows, s->cap);
  }
  return total;
}

// Count separately from the arena. Adding this to the arena probe would allocate it twice.
size_t quote_paged_draft(const flyx_bmodel* m, flyx_seq* s) {
  if (s->paged_strata_nh <= 0) return 0;
  int layers = 0;
  size_t row_most = 0, head_bytes_most = 0;
  bool scaled = false;
  for (const KvBuf& kb : s->kv) {
    if (kb.paged_draft_id < 0) continue;
    ++layers;
    row_most = std::max(row_most, kb.row);
    head_bytes_most = std::max(head_bytes_most, size_t(kv_storage::row_bytes(1, kb.paged_kv_hd, kb.fmt)));
    if (kb.paged_k_scale_off > 0) scaled = true;
  }
  if (!layers) return 0;
  const int rows = std::clamp(m->round_rows, 1, FLYX_MAX_ROWS);
  StrataScratch st{};
  const size_t gran = vmm_supported() ? vmm_granularity() : size_t(1);
  auto round_vmm = [gran](size_t b) -> size_t {
    return (b > 0 && gran > 1) ? ((b + gran - 1) / gran * gran) : b;
  };
  const size_t scratch = round_vmm(paged_strata_layout(m, s, st, rows));
  const int nkv = s->paged_strata_nkv;
  // The fetcher's rings and gather, and the one staging its materializations reuse (at the session's capacity): the
  // device buffers sync_bindings and materialize_from_pageable allocate past the arena (each one PoolVmmBuf when VMM
  // is active, rounded up to a VMM granule).
  const size_t fetcher = size_add(
      round_vmm(paged::SparseKvFetcher::estimate_vram_bytes_row(layers, nkv, row_most, scaled, rows, st.sel_stride)),
      round_vmm(paged::SparseKvFetcher::estimate_materialize_bytes_row(s->cap, nkv, row_most, scaled)));
  const size_t pinned = paged::SparseKvFetcher::estimate_pinned_bytes_row(
      layers, nkv, row_most, head_bytes_most, scaled, rows, std::max(m->wide_rows, 1), st.sel_stride);
  s->dry_host_bytes = size_add(s->dry_host_bytes, pinned);
  return size_add(scratch, fetcher);
}
}  // namespace

bool ensure_paged_strata_scratch(const flyx_bmodel* m, flyx_seq* s, int want_rows) {
  if (!m || !s || s->dry || s->paged_strata_nh <= 0 || s->paged_strata_nkv <= 0 || s->paged_strata_hd <= 0) {
    return false;
  }
  const int rows = std::clamp(std::max({want_rows, m->round_rows, 1}), 1, FLYX_MAX_ROWS);
  if (s->paged_strata_buf && s->strata_rows >= rows) return false;
  if (s->paged_strata_buf) {
    CK(cudaStreamSynchronize(s->st));
    if (s->paged_strata_vmm) {
      m->paged_session_ext_dev_bytes.fetch_sub(s->paged_strata_vmm_bytes, std::memory_order_relaxed);
      s->paged_strata_vmm->release();
      s->paged_strata_vmm_bytes = 0;
    } else {
      cudaFree(s->paged_strata_buf);
    }
    s->paged_strata_buf = nullptr;
    s->paged_strata_buf_bytes = 0;
  }
  StrataScratch& st = s->strata;
  st = {};
  paged_strata_layout(m, s, st, rows);
  return true;
}

namespace {
// The MTP layer's part of the state table's cache i past 8 of option mtp_window's windows (a whole cache of fewer is
// small, and its every position read exactly anyway): its draft steps read its last `window` positions exactly and
// the others through a copy of mtp_copy bits where strata attention is compiled for its heads (`copy`), else its first
// `sink` positions only, at most what the window leaves of the context.  `on` false: no such part (another cache, a
// shorter context, or a layer with a DSA indexer, whose rows read the few positions its selection picks anywhere in the
// context: the whole cache).
struct MtpPart {
  bool on = false, copy = false;
  int window = 0, sink = 0;
};
MtpPart mtp_part(const flyx_bmodel* m, const flyx_seq* s, size_t i) {
  const auto& ko = m->opt.kernels;
  MtpPart p;
  if (!m->drafters.has(DrafterKind::kMtp) || ko.mtp_window <= 0 || (long long)s->cap <= 8ll * ko.mtp_window) return p;
  const auto& a = block<AttnBlock>(m, block<MtpBlock>(m, m->drafters.block_of(DrafterKind::kMtp)).attn);
  if (int(i) != a.kv || a.dsa()) return p;
  p.on = true;
  p.copy = ko.mtp_copy > 0 && strata_supported(a.nh, a.nkv, a.hd, ko.mtp_copy);
  p.window = ko.mtp_window;
  p.sink = p.copy ? 0 : std::min(ko.mtp_sink, s->cap - p.window);
  return p;
}
}  // namespace

// The ring of the state table's cache i (KvBuf::swa_ring: a sliding-window layer, the target's or DSpark's, and past 8
// of option mtp_window's windows a DSpark Full layer and the MTP layer, with option mtp_ring): the sink and the window
// its rows read, and its slots, which hold them and one prefill chunk or rollback span (window_ring_slots); 0 slots
// where that is not fewer than the context's positions (a slot a position).  The cache's allocation takes the slots,
// every checkpoint's copy of it (checkpoint_slot_bytes) the sink and the window.
struct SwaRing {
  int slots = 0, sink = 0;
  int64_t window = 0;
};
SwaRing swa_ring_of(const flyx_bmodel* m, const flyx_seq* s, size_t i) {
  const KvSpec& k = m->states.kv[i];
  const auto& ko = m->opt.kernels;
  const bool long_ctx = ko.mtp_window > 0 && (long long)s->cap > 8ll * ko.mtp_window;
  SwaRing r;
  if (const MtpPart mp = mtp_part(m, s, i); mp.on) {
    if (!ko.mtp_ring) return r;
    r.window = mp.window;
    r.sink = mp.sink;
  } else if (k.window > 0) {
    r.window = k.window;
  } else if (m->drafters.has(DrafterKind::kDSpark) && k.draft && k.layers == 1 && long_ctx && ko.mtp_ring) {
    const auto& ds = block<DSparkBlock>(m, m->drafters.block_of(DrafterKind::kDSpark));
    for (int j = 0; j < ds.layers(); ++j)
      if (block<DSparkLayer>(m, ds.first_layer + j).kv == int(i)) r.window = ko.mtp_window;
  }
  r.slots = window_ring_slots(r.window, r.sink, s->rows_cap, m->wide_rows, s->cap);
  return r;
}
int swa_ring_slots(const flyx_bmodel* m, const flyx_seq* s, size_t i) { return swa_ring_of(m, s, i).slots; }

// The ring a LIVE quote of the state table's cache i takes from the manifest (bind_kv.h paged_kv_slots: the slots the
// record declares, the layout the walk maps for it), or -1 where swa_ring_slots' own ring stands: an OWNER session (its
// manifests state its own ring, op_sizing::window_ring_slots of its kv_cap, rows_cap and wide_rows: kv_plane_fit.h), a
// sequence that binds no slots (every OFF one and every LIVE build, a capture's too: its ring in its own memory, sized
// by nothing another session published), the MTP layer's cache, a drafter's.  Only a target sliding-window cache of one
// layer.  alloc_state's allocation and checkpoint_slot_bytes' copy of it both read it here, so they take one count.
namespace {
int64_t live_manifest_ring(const flyx_bmodel* m, const flyx_seq* s, size_t i, int visit) {
  const KvSpec& k = m->states.kv[i];
  if (!s->allow_paged_kv || s->paged_kv_mode != FLYX_PAGED_KV_LIVE) return -1;
  if (k.draft || k.window <= 0 || k.layers != 1 || mtp_part(m, s, i).on) return -1;
  const int64_t slots = paged::paged_kv_slots(m, visit, kv_row_bytes(k), k.scaled(),
                                              k.scaled() ? size_t(k.nkv) * sizeof(float) : 0);
  return slots > 0 ? slots : -1;
}

// The execution visit of each target K/V cache across the target's mixer blocks (RelAttn, Attn, GDN; a drafter's
// are no visit): ModelTreeBuilder's {OwnerKind::visit, v}, even on hybrid GDN+Attention architectures (Qwen3.5/3.8);
// -1 for a drafter's cache or one no block writes.  A block reading another's K/V (kv_shared: Gemma 4's E2B / E4B)
// is a visit that holds none: `readers` names it under the cache it reads.
struct TargetKvVisits {
  std::vector<int> owner;                 // per cache: the visit that writes it
  std::vector<std::vector<int>> readers;  // per cache: the visits that read it and hold none
  int of(size_t kv, int otherwise) const { return owner[kv] >= 0 ? owner[kv] : otherwise; }
};
TargetKvVisits target_kv_visits(const flyx_bmodel* m) {
  TargetKvVisits out{std::vector<int>(m->states.kv.size(), -1), std::vector<std::vector<int>>(m->states.kv.size())};
  const std::vector<char> drafter = drafter_owned_blocks(m);
  int visit_ord = 0;
  auto target_cache = [&](int kv) {
    return kv >= 0 && size_t(kv) < out.owner.size() && !m->states.kv[size_t(kv)].draft;
  };
  for (size_t i = 0; i < m->blocks.size(); ++i) {
    const Block& blk = m->blocks[i];
    if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      if (target_cache(r->kv)) out.owner[size_t(r->kv)] = visit_ord++;
    } else if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      if (drafter[i] || !target_cache(a->kv)) continue;
      if (a->kv_shared) out.readers[size_t(a->kv)].push_back(visit_ord++);
      else out.owner[size_t(a->kv)] = visit_ord++;
    } else if (std::holds_alternative<GdnBlock>(blk)) {
      ++visit_ord;
    }
  }
  return out;
}
}  // namespace

// The bytes of a checkpoint's slot in host memory (ensure_checkpoint_slot lays it out): per gated delta net its
// state and convolution window, per ring of slots the K and V (and their FP8 scales) of its sink and window
// (window_ring_keep_rows), per ShortConv its window, and the hidden ring's row, each 256-byte aligned.  The pinned
// budget's split (alloc_state) and the dry sizing count FLYX_CHECKPOINTS of them, which the checkpoints take as they
// are made.
size_t checkpoint_slot_bytes(const flyx_bmodel* m, const flyx_seq* s) {
  size_t n = 0;
  auto add = [&](size_t bytes, size_t copies = 1) { n = size_add(n, size_mul(copies, checkpoint_align(bytes))); };
  const TargetKvVisits ckpt_kv_visit = target_kv_visits(m);
  int target_ord = 0;
  auto kv_part = [&](size_t i) {
    // A LIVE-bound window cache's ring is the manifest's slot count (alloc_state takes it, linear at or past the
    // cap), so its checkpoint slot is sized by the same count; any other ring is swa_ring_of's (live_manifest_ring).
    SwaRing ring = swa_ring_of(m, s, i);
    {
      const int v_idx = ckpt_kv_visit.of(i, target_ord);
      if (const int64_t slots = live_manifest_ring(m, s, i, v_idx); slots > 0)
        ring.slots = slots < s->cap ? int(slots) : 0;
    }
    const int ord_i = m->states.kv[i].draft ? -1 : target_ord;
    if (!m->states.kv[i].draft) ++target_ord;
    if (ring.slots) {
      const KvSpec& k = m->states.kv[i];
      const size_t rows = window_ring_keep_rows(ring.slots, ring.sink, ring.window);
      add(size_mul(rows, kv_row_bytes(k)), 2);
      if (k.scaled()) add(size_mul(size_mul(rows, size_t(k.nkv)), sizeof(float)), 2);
    } else if (m->states.kv[i].sparse) {
      const KvSpec& k = m->states.kv[i];
      const QsaShape qs = qsa_shape(m, int(i));
      const int mode = qsa_store_resolve(m->opt.qsa_host_store, k.hd, k.fmt);
      // Hosted as alloc_state hosts it: by the cache's own device part (cache_device_positions), never the
      // sequence's scalar (the least of the tiered caches' parts), which can leave a hosted QSA cache's window out
      // (ensure_checkpoint_slot then refuses the checkpoint) or count one kept on the device.
      const int dp = paged::cache_device_positions(s->device_positions_per_cache, ord_i, s->device_positions, s->cap);
      const int v_idx = ckpt_kv_visit.of(i, ord_i);
      if (!qsa_uses_paged(m, s, int(i), v_idx) && qsa_hosted(m, s, qs, dp) && qsa_store_packed(mode)) {
        const size_t rows = size_t(qs.keep * qs.group);
        add(size_mul(rows, kv_row_bytes(k)), 2);
        if (k.scaled()) add(size_mul(size_mul(rows, size_t(k.nkv)), sizeof(float)), 2);
      }
    }
  };
  for_each_state_part(m, kCheckpointOrder, [&](StatePart part, size_t i) {
    switch (part) {
      case StatePart::gdn: {
        const GdnDims& gd = m->states.gdn[i];
        add(size_mul(size_mul(size_mul(gd.nv, gd.dv), gd.dk), sizeof(float)));
        add(size_mul(size_mul(gd.ck - 1, gd.C()), sizeof(float)));  // the window, gd.updates steps a row wide
        break;
      }
      case StatePart::sconv: {
        const ShortConvSpec& sc = m->states.sconv[i];
        add(size_mul(size_mul(sc.conv - 1, sc.channels), sizeof(float)));
        break;
      }
      case StatePart::index: {
        const IndexSpec& ix = m->states.index[i];
        add(size_mul(size_mul(size_t(std::max(1, ix.group)), size_t(ix.dim + 3)), sizeof(float)));
        break;
      }
      case StatePart::kv: kv_part(i); break;
      case StatePart::ring:
        if (m->states.ring_width) add(size_mul(m->states.ring_width, sizeof(float)));
        break;
      case StatePart::head:
        if (m->hidden > 0) add(size_mul(size_t(m->hidden), sizeof(float)));
        break;
    }
  });
  return n;
}

// The state the table declares, for positions [0, s->cap).
void alloc_state(const flyx_bmodel* m, flyx_seq* s) {
  std::vector<int> target_ord_of(m->states.kv.size(), -1);
  const TargetKvVisits kv_visit = target_kv_visits(m);
  std::vector<int> cache_dev_pos(m->states.kv.size(), s->device_positions);
  {
    int ord = 0;
    for (size_t i = 0; i < m->states.kv.size(); ++i) {
      // checkpoint_slot_bytes reads a cache's device part by the same rule (QSA hosting).
      const int ord_i = m->states.kv[i].draft ? -1 : ord;
      cache_dev_pos[i] =
          paged::cache_device_positions(s->device_positions_per_cache, ord_i, s->device_positions, s->cap);
      if (!m->states.kv[i].draft) target_ord_of[i] = ord++;
    }
  }
  bool any_host_tiered = false;
  for (size_t i = 0; i < m->states.kv.size(); ++i) {
    if (tiered_cache(m, m->states.kv[i]) && cache_dev_pos[i] >= 0 && cache_dev_pos[i] < s->cap) {
      any_host_tiered = true;
      break;
    }
  }
  bool has_non_rel_global_attn = false;
  for (const Block& blk : m->blocks) {
    if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      if (a->kv >= 0 && size_t(a->kv) < m->states.kv.size() && tiered_cache(m, m->states.kv[size_t(a->kv)])) {
        has_non_rel_global_attn = true;
        break;
      }
    }
  }
  // Strata attention reads those caches through a low-bit copy; the query heads each one's attention
  // blocks have, for the shapes its kernels take and the scratch (and none with sinks, which the copy's kernels do not
  // have, nor with proportional rotary: strata_takes). When ObjectTable holds paged ObjectClass::kv_draft objects
  // and caches are not split into tiered host K/V, paged runtime owns both exact KV and 2-bit draft copies.
  // For non-RelAttn models (whose eager k_attn_prep quantizes pre-rounding float32 K/V), keep explicit FLYX_KV_STRATA
  // on the eager Strata path so GPU-resident and host-tiered caches produce bit-identical codes and logits.
  const bool can_page_draft =
      paged::has_paged_kv_draft(m) && !any_host_tiered &&
      !(s->kv_method == FLYX_KV_STRATA && (s->kv_bits != 2 || has_non_rel_global_attn)) &&
      m->opt.pageable_kv != PageableKvMode::on;
  const bool use_paged_draft = s->allow_paged_kv && can_page_draft;
  const bool strata = (s->kv_method == FLYX_KV_STRATA) && !use_paged_draft;
  int nh_most = 0, nkv_most = 0, hd_most = 0, g_hd_most = 0;  // the most of each, and of query heads times head dim
  int paged_nh_most = 0, paged_nkv_most = 0, paged_hd_most = 0, paged_g_hd_most = 0;
  auto check_strata = [&](int kv_idx, int nh, int nkv, int hd, bool sinks = false, bool own_rotary = false) {
    const KvSpec& k = m->states.kv[size_t(kv_idx)];
    if (use_paged_draft && !k.draft && k.layers == 1 && k.window == 0 && !sinks && !own_rotary &&
        strata_supported(nh, nkv, hd, 2)) {
      paged_nh_most = std::max(paged_nh_most, nh);
      paged_nkv_most = std::max(paged_nkv_most, nkv);
      paged_g_hd_most = std::max(paged_g_hd_most, nh / nkv * hd);
      paged_hd_most = std::max(paged_hd_most, hd);
    }
    if (!strata || !tiered_cache(m, k)) return;
    if (sinks) throw std::runtime_error("strata attention: its low-bit copy's kernels take no attention sinks");
    if (own_rotary)
      throw std::runtime_error("strata attention: its low-bit copy takes no attention block with proportional rotary");
    if (!strata_supported(nh, nkv, hd, s->kv_bits))
      throw std::runtime_error("strata attention: not compiled for " + std::to_string(nh) + " query heads of " +
                               std::to_string(hd) + " over " + std::to_string(nkv) + " KV heads at " +
                               std::to_string(s->kv_bits) + " bits");
    nh_most = std::max(nh_most, nh);
    nkv_most = std::max(nkv_most, nkv);
    g_hd_most = std::max(g_hd_most, nh / nkv * hd);
    hd_most = std::max(hd_most, hd);
  };
  for (const Block& blk : m->blocks) {
    if (const auto* a = std::get_if<AttnBlock>(&blk))
      check_strata(a->kv, a->nh, a->nkv, a->hd, a->sinks != nullptr, a->rope != nullptr);
    else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) check_strata(r->kv, r->nh, r->nkv, r->hd);
  }
  // The stagings' size: with strata attention a prefill reads keys past them a window at a time, on
  // the tensor-core kernel (the option attention=split keeps them as large as the host parts).
  if (strata && nh_most > 0 && m->opt.kernels.attention != kAttnSplit) {
    s->stage_window = m->opt.kernels.stage_window;
    s->stage_reach =
        s->strata_from > 0 ? s->strata_from + std::max(FLYX_ROUND_SLOTS * FLYX_MAX_ROWS, FLYX_MAX_ROWS + m->wide_rows)
                           : 0;
  }
  std::map<size_t, int> tiered_of_row;  // caches in tiers so far, by bytes a position: their stagings alternate
  // The copies in host memory: copy_host of them, spread evenly over the layers, so that each one's
  // staging fills while the layers since the one before run; their stagings alternate too.
  s->copies = 0;
  if (strata && nh_most > 0)
    for (const KvSpec& k : m->states.kv) s->copies += tiered_cache(m, k);
  const int in_host = std::min(s->copy_host, s->copies);
  // Two host copies can stage during the draft. With enough consecutive host layers, placing the resident
  // copies further inside the pass reduces waits for the next transfer.
  int edge = 0;
  if (m->drafters.has(DrafterKind::kMtp) && m->opt.stage_dma && m->opt.kernels.stage_ahead)
    for (const auto& rule : tables::kStrataPlacement) {
      if (rule.sku != m->opt.kernels.tuning || rule.copies != s->copies || rule.host != in_host ||
          rule.bits != s->kv_bits || s->max_ctx < rule.min_capacity) continue;
      if (!std::all_of(m->states.kv.begin(), m->states.kv.end(), [&](const KvSpec& k) {
            return !tiered_cache(m, k) || (k.fp8() && k.nkv == rule.nkv && k.hd == rule.hd);
          })) continue;
      edge = rule.edge_host;
      break;
    }
  auto hosted = [&](int i) {
    if (i < edge || i >= s->copies - edge) return true;
    const int count = s->copies - 2 * edge, hosts = in_host - 2 * edge;
    return kv_storage::hosted_copy_at(i - edge, count, hosts);
  };
  auto align256 = [](size_t bytes) { return (bytes + 255) / 256 * 256; };
  // Hybrid WDDM pinned + pageable host K/V split:
  // Priority 1 (always pinned): low-bit Strata copies (streamed every round via DMA), checkpoints, arenas, bounce/drain.
  // Priority 2 (pinned up to remaining WDDM budget): as many tiered K/V layers as fit in pinned RAM (zero overhead).
  // Priority 3 (pageable RAM overflow): remaining tiered K/V layers spill cold K/V + scales to VirtualAlloc/mmap
  // (0 bytes WDDM non-local) while keeping a rolling GPU tail ring and hot-pair cache.
  auto is_copy_hosted = [&](int copy_idx, int kv_idx) {
    if (!s->copy_host_per_cache.empty()) {
      const int ord = target_ord_of[size_t(kv_idx)];
      return ord >= 0 && s->copy_host_per_cache[size_t(ord)] != 0;
    }
    return hosted(copy_idx);
  };
  size_t head_bytes_most = 0;
  for (const KvSpec& k : m->states.kv)
    if (tiered_cache(m, k)) head_bytes_most = std::max(head_bytes_most, size_t(kv_storage::row_bytes(1, k.hd, k.fmt)));
  StrataSel page_how{};
  page_how.denom = m->opt.kernels.strata_denom >= 0 ? m->opt.kernels.strata_denom
                                                 : kv_storage::strata_default_denom(s->kv_bits);
  page_how.least = m->opt.kernels.strata_least;
  page_how.recent = m->opt.kernels.strata_recent;
  page_how.most = m->opt.kernels.strata_most;
  const int page_sel_stride = std::max(1, page_how.groups(s->cap));
  const uint64_t page_bounce_est =
      kv_storage::pageable_gather_bytes_head(FLYX_MAX_ROWS, std::max(1, nkv_most), head_bytes_most, page_sel_stride);
  const bool page_eligible = strata && nh_most > 0 && s->copies > 0 && any_host_tiered &&
                             m->opt.pageable_kv != PageableKvMode::off &&
                             page_bounce_est <= kv_storage::kPageableBounceLimit;
  // What the pinned split books for the gather's head once a layer goes pageable: the head the page buffers below lay
  // out (page_gather_layout_head at the same misses: s->strata.sel_stride is page_how's groups at s->cap), each part
  // 256-aligned and the miss count's word in it.  page_bounce_est packs the parts (up to ~1 KiB less) and stays the
  // eligibility gate above.
  const uint64_t page_bounce_pinned =
      paged::page_gather_layout_head(size_t(FLYX_MAX_ROWS) * size_t(std::max(1, nkv_most)) * size_t(page_sel_stride),
                                     head_bytes_most)
          .drains_at;
  // Every cache in tiers keeps positions on the device up to a boundary of the mapping's
  // granularity (tiered_device_positions): a layer's scales, its pageable buffers and its tail ring are split there
  // for K and V both, and the sizes below count on it.
  if (s->device_positions_per_cache.empty()) {
    if (s->device_positions >= 0 && s->device_positions < s->cap) {
      std::vector<size_t> tier_rows;
      for (const KvSpec& k : m->states.kv)
        if (tiered_cache(m, k)) tier_rows.push_back(kv_row_bytes(k));
      if (!tier_rows.empty())
        s->device_positions = tiered_device_positions(s->device_positions, tier_rows.data(), int(tier_rows.size()),
                                                      vmm_granularity(), page_eligible);
    }
    for (size_t i = 0; i < m->states.kv.size(); ++i)
      if (!m->states.kv[i].draft) cache_dev_pos[i] = s->device_positions;
  } else {
    const size_t gran = vmm_granularity();
    bool any_tiered = false;
    int min_dp = INT32_MAX;
    for (size_t i = 0; i < m->states.kv.size(); ++i) {
      if (!tiered_cache(m, m->states.kv[i])) continue;
      any_tiered = true;
      if (cache_dev_pos[i] >= 0 && cache_dev_pos[i] < s->cap) {
        const size_t row = kv_row_bytes(m->states.kv[i]);
        cache_dev_pos[i] = tiered_device_positions(cache_dev_pos[i], &row, 1, gran, page_eligible);
      }
      min_dp = std::min(min_dp, cache_dev_pos[i]);
    }
    if (any_tiered) s->device_positions = min_dp;
  }
  auto is_pageable_k = [&](int i, int k) {
    if (k <= 0) return false;
    if (k >= s->copies) return true;
    return (i + 1) * k / s->copies > i * k / s->copies;
  };
  int n_pageable = 0;
  uint64_t total_session_pinned = 0;
  if (page_eligible) {
    if (m->opt.pageable_kv == PageableKvMode::on) {
      n_pageable = s->copies;
    } else if (s->pinned_budget != UINT64_MAX) {
      const size_t gran = vmm_granularity();
      auto round_up_g = [&](size_t n) { return (n + gran - 1) / gran * gran; };
      // Priority-1 base pinned bytes (host Strata copies + checkpoints + small staging/arena overhead; bounce & drain
      // are only added if at least one layer spills to pageable RAM).  The checkpoints: what the dry sizing counts
      // and ensure_checkpoint_slot takes (rings of slots and ShortConvs included).
      uint64_t prio1_base = size_add(32u << 20, size_mul(FLYX_CHECKPOINTS, checkpoint_slot_bytes(m, s)));
      int ci = 0;
      std::vector<uint64_t> layer_kv_pinned, layer_drain;
      layer_kv_pinned.reserve(size_t(s->copies));
      layer_drain.reserve(size_t(s->copies));
      uint64_t all_kv_pinned = 0;
      int kv = 0;
      for (const KvSpec& k : m->states.kv) {
        const int kv_idx = kv;
        const QsaShape qs = k.sparse ? qsa_shape(m, kv_idx) : QsaShape{};
        ++kv;
        const int paged_v_i =
            kv_visit.of(size_t(kv_idx), target_ord_of[size_t(kv_idx)]);
        if (!qsa_uses_paged(m, s, kv_idx, paged_v_i) && qsa_hosted(m, s, qs, cache_dev_pos[size_t(kv_idx)])) {
          // The home below allocates exactly these parts (qsa_home_bytes): its own ledger, never a pageable tier.
          const int store = qsa_store_resolve(m->opt.qsa_host_store, k.hd, k.fmt);
          prio1_base += paged::qsa_home_bytes(s->cap, qsa_host_k_row(store, k.nkv, k.hd, k.fmt),
                                              qsa_host_v_row(store, k.nkv, k.hd, k.fmt), k.nkv, k.scaled())
                            .pinned();
        }
        if (!tiered_cache(m, k)) continue;
        const int idx = ci++;
        const int cdp = cache_dev_pos[size_t(kv_idx)];
        const bool cache_staged = cdp >= 0 && cdp < s->cap;
        const bool ch = is_copy_hosted(idx, kv_idx);
        const int words = kv_storage::hosted_copy_words(strata_words(k.hd, s->kv_bits), k.hd, s->kv_bits,
                                                       m->opt.strata_compact && cache_staged && ch &&
                                                           m->opt.kernels.strata_mma);
        const uint64_t q_bytes = uint64_t(strata_positions(s->cap)) * k.nkv * words * sizeof(uint32_t);
        if (cache_staged) {
          if (ch) {
            prio1_base += 2 * q_bytes + 2 * uint64_t(s->cap) * k.nkv * sizeof(__half2);
          } else {
            // A resident copy that reaches into the stagings' or the shared prefill slab's part of the pool keeps a
            // pinned home in host memory too (pool_finish), whether or not other copies live there.  Every one is
            // counted: the split then never pins more than the budget, at worst a layer more than needed is pageable.
            prio1_base += 2 * q_bytes;
          }
          const size_t row = kv_row_bytes(k);
          const size_t tot_v = round_up_g(size_t(s->cap) * row);
          const size_t dev_v = tiered_device_bytes(cdp, row, gran, true);
          const uint64_t host_kv = tot_v > dev_v ? uint64_t(tot_v - dev_v) : 0;
          const uint64_t scales_b = k.scaled() ? 2 * uint64_t(s->cap) * k.nkv * sizeof(float) : 0;
          const uint64_t kv_p = 2 * host_kv + scales_b;
          // The drain this layer takes if pageable (alloc_state's page buffers below lay it out the same).
          const uint64_t drain_b = paged::page_drain_bytes(kRing, m->wide_rows, row, k.nkv, k.scaled()).total();
          layer_kv_pinned.push_back(kv_p);
          layer_drain.push_back(drain_b);
          all_kv_pinned += kv_p;
        } else {
          layer_kv_pinned.push_back(0);
          layer_drain.push_back(0);
        }
      }
      total_session_pinned = prio1_base + all_kv_pinned;
      if (total_session_pinned <= s->pinned_budget) {
        n_pageable = 0;  // everything fits pinned without allocating bounce/drain buffers
      } else {
        // Pick the fewest pageable layers k (under the exact is_pageable_k interleaving) that fits pinned_budget.
        n_pageable = s->copies;
        for (int k = 1; k <= s->copies; ++k) {
          uint64_t need = prio1_base + page_bounce_pinned;
          for (int i = 0; i < s->copies; ++i)
            need += is_pageable_k(i, k) ? layer_drain[size_t(i)] : layer_kv_pinned[size_t(i)];
          if (need <= s->pinned_budget) {
            n_pageable = k;
            break;
          }
        }
      }
    }
  }
  auto is_pageable = [&](int i) { return is_pageable_k(i, n_pageable); };
  const int min_ring_safe = std::max(32, FLYX_MAX_IN_FLIGHT * m->wide_rows);
  const int want_recent = std::min(2048, std::max(256, m->opt.kernels.strata_recent + 64));
  const int page_ring_safe = s->cap >= 1024 ? std::max(want_recent, min_ring_safe) : min_ring_safe;
  const int page_ring_tail =
      (std::max({page_ring_safe + m->wide_rows + 64, s->rows_cap + 64, FLYX_ROUND_SLOTS * FLYX_MAX_ROWS + m->wide_rows}) +
       63) /
      64 * 64;

  // The PLE rows off the device: the session's staging (host and device, counted by the dry build like the rest).
  s->ple_prefetch.allocate(s, m, &s->ple_failed);
  s->ring_snap_cap = std::max(s->pass_cap, m->prefill_launch_rows);
  const size_t demand_gran = vmm_supported() ? vmm_granularity() : 0;
  auto alloc_demand_dev = [&](size_t elem_stride, int64_t max_slots, int group, int pad_slots,
                              bool zero_on_grow, const char* audit_name) -> void* {
    const size_t total = size_mul(size_t(max_slots), elem_stride);
    if (!vmm_supported() || s->capture_only || demand_gran == 0 || total <= demand_gran) {
      return s->alloc<uint8_t>(total);
    }
    if (s->dry) {
      const size_t mapped = vmm::round_up(total, demand_gran);
      s->dry_bytes = size_add(s->dry_bytes, mapped);
      const size_t active = s->dry_demand_end > 0
          ? demand_bytes(s->dry_demand_end, elem_stride, max_slots, std::max(1, group), pad_slots)
          : total;
      s->dry_demand_bytes = size_add(s->dry_demand_bytes, vmm::round_up(active, demand_gran));
      return reinterpret_cast<void*>(uintptr_t(256));
    }
    flyx_seq::DemandBufEntry entry;
    entry.buf.reset(new VmmDemandBuf());
    void* ptr = entry.buf->reserve(/*device=*/-1, total, &s->demand_live,
                                   audit_name, m->paged ? &m->paged->device_pool() : nullptr);
    entry.elem_stride = elem_stride;
    entry.max_slots = max_slots;
    entry.group = std::max(1, group);
    entry.pad_slots = pad_slots;
    entry.zero_on_grow = zero_on_grow;
    s->demand_bufs.push_back(std::move(entry));
    return ptr;
  };
  const int index_prec = m->opt.kernels.index_prec;
  for (const IndexSpec& ix : m->states.index) {
    IndexBuf ib;
    ib.dim = ix.dim;
    ib.group = std::max(1, ix.group);
    ib.prec = ix.prec >= 0 ? ix.prec : index_prec;  // a DSA indexer's keys at their bits
    ib.max_groups = s->cap / ib.group + 1;
    // The raw ring: the rows of the rounds a rewind reaches back across, a pass's rows, and the incomplete group
    // before them (rewind_floor: no rewind past what it holds).
    const int round_rows = std::max(m->wide_rows, FLYX_MAX_ROWS);
    const int need_raw = FLYX_ROUND_SLOTS * round_rows + std::max(s->rows_cap, round_rows) + 2 * ib.group;
    ib.raw_ring = ((need_raw + ib.group - 1) / ib.group) * ib.group;
    // A snapshot must still be able to read the start of its incomplete group after a temporary pass ends.
    if (ib.group > 1) s->ring_snap_cap = std::min(s->ring_snap_cap, ib.raw_ring - (ib.group - 1));
    if (ib.prec == kIndexFp8) {
      ib.groups = alloc_demand_dev(size_t(ib.dim), ib.max_groups, ib.group, /*pad_slots=*/1,
                                   /*zero_on_grow=*/true, "qsa index groups");
      ib.group_scales = static_cast<float*>(
          alloc_demand_dev(sizeof(float), ib.max_groups, ib.group, /*pad_slots=*/1,
                           /*zero_on_grow=*/true, "qsa index scales"));
    } else if (ib.prec == kIndexFp16) {
      ib.groups = alloc_demand_dev(size_t(ib.dim) * sizeof(kv16), ib.max_groups, ib.group, /*pad_slots=*/1,
                                   /*zero_on_grow=*/true, "qsa index groups");
    } else {
      ib.groups = alloc_demand_dev(size_t(ib.dim) * sizeof(float), ib.max_groups, ib.group, /*pad_slots=*/1,
                                   /*zero_on_grow=*/true, "qsa index groups");
    }
    ib.raw = s->alloc<float>(size_t(ib.raw_ring) * (ib.dim + 3));
    s->index_bufs.push_back(ib);
  }
  if (m->need.index_group) {
    const int stride = s->cap / m->need.index_group + 1;
    s->index_tile = qsa_static_score_tile(stride);
    s->index_scores_bytes =  // tile x stride floats (op_sizing.h)
        size_t(ws_sizing::index_score_floats(s->index_tile, s->cap, m->need.index_group)) * sizeof(float);
    // A round's selections (a prompt pass's are in its workspace: RowBufs::index_selected).
    s->index_selected_cap = m->wide_rows;
    s->index_selected = s->alloc<int>(size_t(s->index_selected_cap) * m->need.index_keep);
    if (stride > kQsaSelectSplitMin)
      s->index_select_scratch_bytes = qsa_select_scratch_bytes(FLYX_MAX_ROWS, m->need.index_keep);
  }
  int copy_i = 0, copy_streamed = 0;
  s->max_pass_rows = m->prefill_launch_rows;
  int max_qsa_enc_k_row = 0, max_qsa_enc_v_row = 0;
  const int dflash_at = m->drafters.dflash_block();
  const DFlashBlock* dflash = dflash_at >= 0 ? &block<DFlashBlock>(m, dflash_at) : nullptr;
  const int dflash_kv = dflash ? dflash->kv : -1;
  s->kv_home.clear();  // one a cache, pushed with it below
  for (const KvSpec& k : m->states.kv) {
    KvBuf b;
    int positions = s->cap;
    // The MTP layer's cache at long contexts (mtp_part): its draft steps attend to its first sink positions and its
    // last window (and to every position through a copy, mtp.copy), which a ring of slots holds as a sliding-window
    // layer's does: its sink and window copied with every checkpoint, since later positions overwrite the window a
    // restore, a snapshot or a rewind goes back to.
    const MtpPart mtp = mtp_part(m, s, s->kv.size());
    if (mtp.on) {
      b.window = mtp.window;
      b.sink = mtp.sink;
      b.lags = true;
      if (const int ring = swa_ring_slots(m, s, s->kv.size())) {  // option mtp_ring, and fewer slots than positions
        b.swa_ring = true;
        b.ring = positions = ring;
      }
    } else if (k.window > 0) {
      // SWA fixed GPU ring (target SWA and DSpark SWA layers): holds the window plus one prefill chunk or rollback span.
      if (const int ring = swa_ring_slots(m, s, s->kv.size())) {
        b.swa_ring = true;
        b.ring = positions = ring;
      }
    } else if (int(s->kv.size()) == dflash_kv && dflash && dflash->window > 0) {
      // Sliding-window DFlash2 context K/V: a draft block at position p attends to [p - window + 1, p + B),
      // while a prefill pass writes up to s->rows_cap rows in parallel and rewinds may step back across
      // FLYX_ROUND_SLOTS rounds of up to wide_rows rows. Keep at least window + extra slots so parallel
      // prefill writes, mid-pass checkpoints, rejected rows, and rewinds never clobber live window keys
      // (dflash_ring_slots); older positions s->dring says are gone.
      const int ring = dflash_ring_slots(m->opt.kernels.dflash_ring, dflash->window, dflash->block, s->rows_cap,
                                         m->wide_rows, s->cap);
      if (ring > 0) {
        b.ring = positions = ring;
        s->dring.init(ring, dflash->window);
        // Only the window, independent of the prefill width, reply length and number of checkpoints.
        // Charge it to the session's pageable host budget, with no additional pinned allocation.
        if (!s->capture_only) {
          const size_t data_plane = size_mul(size_mul(k.layers, dflash->window), kv_row_bytes(k));
          const size_t scale_plane =
              k.scaled() ? size_mul(size_mul(k.layers, dflash->window), size_mul(k.nkv, sizeof(float))) : 0;
          s->draft_replay =
              static_cast<uint8_t*>(s->pageable_alloc_raw(size_mul(2, size_add(data_plane, scale_plane))));
        }
        s->ring_snap_cap = std::min(s->ring_snap_cap, std::max(s->rows_cap, ring - dflash->window - dflash->block));
      }
    } else if (m->drafters.has(DrafterKind::kDSpark) && k.draft && k.layers == 1 && m->opt.kernels.mtp_window > 0 &&
               (long long)s->cap > 8ll * m->opt.kernels.mtp_window) {
      bool is_dspark_kv = false;
      const auto& ds = block<DSparkBlock>(m, m->drafters.block_of(DrafterKind::kDSpark));
      for (int j = 0; j < ds.layers(); ++j)
        if (block<DSparkLayer>(m, ds.first_layer + j).kv == int(s->kv.size())) is_dspark_kv = true;
      if (is_dspark_kv) {
        // DSpark Full-attention layer at long contexts (> 8 * mtp_window): bound on-device draft KV to a sliding ring,
        // matching MTP's mtp_window behavior (exact full context for shorter contexts, bounded VRAM at long contexts).
        b.window = m->opt.kernels.mtp_window;
        if (const int ring = swa_ring_slots(m, s, s->kv.size())) {  // option mtp_ring, and fewer slots than positions
          b.swa_ring = true;
          b.ring = positions = ring;
        }
      }
    }
    {
      // Class 2 (paged K/V), a LIVE quote: a bound window cache's ring is the manifest's slot count (bind_kv.h
      // paged_kv_slots), not swa_ring_slots' sequence-width formula — the width varies with the
      // widest permanent plan lowered before this sequence existed, and the walk maps the manifest's
      // ring. Slots at or past this sequence's cap stay linear (a slot a position).  An OWNER session's ring is
      // swa_ring_slots' (its manifests' own); a sequence that binds no slots keeps its own (live_manifest_ring).
      const int cur_kv = int(s->kv.size());
      const int v_idx = kv_visit.of(size_t(cur_kv), target_ord_of[size_t(cur_kv)]);
      const int64_t slots = live_manifest_ring(m, s, size_t(cur_kv), v_idx);
      if (slots > 0) {
        if (slots < s->cap) {
          b.swa_ring = true;
          b.ring = positions = int(slots);
        } else {
          b.swa_ring = false;
          b.ring = 0;
          positions = s->cap;
        }
      }
    }
    if (b.swa_ring) {
      const int win = ring_window(b, k);
      // A checkpoint copies this ring's sink and window later (flyx_seq::ckp_late), while the launches after it
      // write its other slots: window_ring_room rows.  Not the MTP layer's, whose draft steps write inside that window.
      if (!b.lags) {
        const int room = window_ring_room(b.ring, b.sink, win);
        s->ckp_room = s->ckp_room < 0 ? room : std::min(s->ckp_room, room);
      }
      s->ring_snap_cap = std::min(s->ring_snap_cap, std::max(s->rows_cap, b.ring - win - b.sink));
      // A temporary plan's passes (a prefill loan's) run as one only as far as the ring holds past the window, unless
      // the plan's pass ring takes the cache's wider passes (window_pass_ring): then as wide as the plan's buffers.
      const int kv_i = int(s->kv.size());
      if (attn_window_ring(m, kv_i)) {
        const bool pass_ring = b.sink == 0 && std::any_of(m->need.pass_rings.begin(), m->need.pass_rings.end(),
                                                          [&](const PassRingCache& c) { return c.kv == kv_i; });
        s->max_pass_rows = int(std::min<int64_t>(
            s->max_pass_rows, window_ring_pass_rows(b.ring, b.sink, win, s->rows_cap, pass_ring)));
      }
    }
    // A QSA layer's K/V in host memory: on the device the positions below sink (every position a row that keeps all
    // its groups reads, the prompt's dense rows among them), the cache's slots (at least the most groups a tile reads:
    // one is always free), and the ring: the window before a pass, its rows, and a group.
    const int kv_idx = int(s->kv.size());
    const int cache_dp = cache_dev_pos[size_t(kv_idx)];
    const QsaShape qs = k.sparse ? qsa_shape(m, kv_idx) : QsaShape{};
    const int paged_v = kv_visit.of(size_t(kv_idx), target_ord_of[size_t(kv_idx)]);
    const bool qsa = !qsa_uses_paged(m, s, kv_idx, paged_v) && qsa_hosted(m, s, qs, cache_dp);
    if (qsa) {
      QsaCache& c = b.qsa;
      c.group = qs.group;
      c.keep = qs.keep;
      c.sink = kv_storage::qsa_sink(qs.group, qs.keep);
      // The ring: the most rows a pass writes and two groups (the one before the pass's first position, and one
      // the rows of a round before it may have reached past it); in a round it holds the positions before the round
      // that a prompt pass's rows would take.  The slots: the cells the layout gives the device past sink and the
      // ring (the fits size them as positions on the device), never fewer than a row keeps (a tile's groups past
      // them come into the session's spill cells), nor more than the context's groups; qsa_slots=N instead
      // (ablation).
      c.host_store = qsa_store_resolve(m->opt.qsa_host_store, k.hd, k.fmt);
      if (k.nvfp4() && c.host_store != kQsaStoreExact)
        throw std::runtime_error("qsa_host_store other than auto/exact is not supported with --kv nvfp4 "
                                 "(NVFP4 K/V is already 4-bit packed in host memory)");
      if (c.host_store && (k.hd < 32 || k.hd > 256 || (k.hd & (k.hd - 1)) != 0))
        throw std::runtime_error("qsa_host_store: power-of-two head dims 32 to 256");
      c.exact_window = c.host_store ? qs.keep * qs.group : 0;
      const int rows = std::max({s->rows_cap, FLYX_ROUND_SLOTS * m->wide_rows, m->wide_rows, FLYX_MAX_ROWS,
                                 m->drafters.tree_slots()});
      c.tail = (rows + c.exact_window + 3 * qs.group - 1) / qs.group * qs.group;
      // A pass of more rows than rows_cap would write past the ring's tail: a temporary plan's passes (a prefill
      // loan's) run as one only up to it here.
      s->max_pass_rows = std::min(s->max_pass_rows, s->rows_cap);
      c.wide_rows = std::max(m->wide_rows, FLYX_MAX_ROWS);
      c.window = m->opt.qsa_window;
      const long long given = cache_dp >= 0 && cache_dp < s->max_ctx
                                  ? ((long long)cache_dp - c.sink - c.tail) / qs.group
                                  : 0;
      c.slots = m->opt.qsa_slots > 0 ? m->opt.qsa_slots : int(std::min<long long>(given, s->cap / qs.group + 1));
      c.slots = std::max(c.slots, qs.keep);
      c.protect = m->opt.qsa_protect;
      c.nkv = k.nkv;
      c.row = int(kv_row_bytes(k));
      c.host_k_row = qsa_host_k_row(c.host_store, k.nkv, k.hd, k.fmt);
      c.host_v_row = qsa_host_v_row(c.host_store, k.nkv, k.hd, k.fmt);
      positions = b.qsa_cells();
    }
    b.layer_slots = size_t(positions);
    b.layers = k.layers;
    if (k.draft) b.lead_rows = interfaces::drafter_kv_lead_rows(m->wide_rows);  // runner.cpp round_end
    const size_t plane_row = kv_row_bytes(k);
    // A drafter's cache takes its draft tree's nodes past the round's rows (EAGLE-4's, at P->position - 1 + node:
    // eagle4_draft_tree): its demand planes map tree_slots() slots past a round's end, as s->cap keeps them past the
    // context.
    const int tree_pad = k.draft ? m->drafters.tree_slots() : 0;
    b.fmt = k.fmt;
    b.row = plane_row;
    // Class 2 (paged K/V): a target visit's planes, and a drafter cache's, are ObjectTable objects (bind_kv.h); the
    // cache's pointers are their fixed VAs and the walk's lists map them per step. A cache the manifest does not
    // cover (an MTP layer's, a QSA cache's cells, a strata copy's host tiers) keeps its allocation.
    // OWNER (ABI 113): the planes in the session's own layout, `positions` (s->cap, or swa_ring_slots' ring) the slots
    // every manifest of its requests declares, whatever the record states now: dry and real builds bind one layout,
    // and a longer owner after a shorter one binds the VA its key reserved (bind_kv.h own_layout).
    const bool own_layout = s->paged_kv_mode == FLYX_PAGED_KV_OWNER;
    // slot_eligible: the one rule whether the cache binds the slots' planes, which seq_kv_geometry reports (kv_home).
    // A target cache binds its visit's.  A drafter cache binds its drafter's planes, the cache's layers stacked in
    // each, where the model tree declares them (KvSpec::drafter) and they hold it as its kernels lay it out: an OWNER
    // session's, matching the format the model tree declares for that drafter (m->kv_format for DFlash2 / DSpine,
    // binary16 for DSpark — so draft_kv=16 or an unsupported-shape binary16 fallback keeps it in the session arena
    // with no layout disagreement), a slot a position (no ring) and no draft tree's nodes past the positions (tree_pad).
    const bool is_dflash_kv = [&] {
      for (const Block& blk : m->blocks)
        if (const auto* df = std::get_if<DFlashBlock>(&blk); df && df->kv == kv_idx) return true;
      return false;
    }();
    const kv_storage::KvFormat drafter_manifest_fmt = is_dflash_kv ? m->kv_format : kv_storage::KvFormat::binary16;
    const bool drafter_planes = k.drafter >= 0;
    const bool slot_eligible =
        drafter_planes ? s->allow_paged_kv && own_layout && k.fmt == drafter_manifest_fmt && b.ring == 0 && tree_pad == 0
                       : s->allow_paged_kv && !qsa && !mtp.on && !k.draft && k.layers == 1 &&
                             !(tiered_cache(m, k) && (strata || (cache_dp >= 0 && cache_dp < s->cap)));
    paged::PagedKvPlanes planes;
    if (slot_eligible && drafter_planes)
      planes = paged::paged_drafter_kv_planes(m, k.drafter, int64_t(k.layers) * positions, plane_row, k.scaled(),
                                              k.scaled() ? size_t(k.nkv) * sizeof(float) : 0, s->session_id);
    else if (slot_eligible)
      planes = paged::paged_kv_planes(m, paged_v, positions, plane_row, k.scaled(),
                                      k.scaled() ? size_t(k.nkv) * sizeof(float) : 0, b.swa_ring, own_layout,
                                      s->session_id);
    if (planes.bound) {
      b.k = planes.k;
      b.v = planes.v;
      b.paged_visit = paged_v;
      b.paged_read_visits = kv_visit.readers[size_t(kv_idx)];
      if (drafter_planes) b.paged_drafter = k.drafter;
      b.paged_k_id = planes.k_id;
      b.paged_v_id = planes.v_id;
      b.paged_k_scale_off = planes.k_scale_off;
      b.paged_v_scale_off = planes.v_scale_off;
      b.paged_kv_hd = k.hd;
      b.device_positions = positions;
      b.cap = s->cap;
      if (use_paged_draft && !k.draft && k.window == 0) {
        const paged::PagedKvDraft draft =
            paged::paged_kv_draft(m, paged_v, s->cap, k.nkv, k.hd, 2, own_layout, s->session_id);
        if (draft.bound) {
          b.paged_draft_id = draft.id;
          b.paged_draft_vq_off = draft.vq_off;
          b.paged_draft_kqs_off = draft.kqs_off;
          b.paged_draft_vqs_off = draft.vqs_off;
          b.bits = 2;
          b.words = draft.words;
          b.grid = m->opt.kernels.strata_grid;
        }
      }
      if (s->dry) {  // the paged pool owns these bytes; seq_size still prices the cache whole
        const size_t plane_bytes = size_t(k.layers) * size_t(positions) * b.row;
        s->dry_bytes = size_add(s->dry_bytes, checkpoint_align(plane_bytes));
        s->dry_bytes = size_add(s->dry_bytes, checkpoint_align(plane_bytes));
      }
    } else if (tiered_cache(m, k)) {  // in tiers when the layout says
      const int parity = m->opt.kernels.stage_ahead ? tiered_of_row[b.row]++ % 2 : 0;
      const int scale_floats = k.scaled() ? k.nkv : 0;  // the scales go where the positions go
      const int layer_i = copy_i;
      const bool use_pageable =
          strata && nh_most > 0 && cache_dp >= 0 && cache_dp < s->cap && is_pageable(layer_i);
      if (use_pageable)
        s->max_pass_rows = std::min(s->max_pass_rows, std::max(s->rows_cap, page_ring_tail - 64));
      // Shadow accounting of a pageable home (reconcile_home_bytes): its planes as allocated, dry or live.
      const size_t page_bytes_before = s->dry_pageable_bytes;
      const size_t page_allocs_before = s->pageable_allocs.size();
      const flyx_seq::Tiered tk =
          s->tiered_alloc(s->cap, b.row, 0, parity, scale_floats, use_pageable, page_ring_tail, page_eligible, cache_dp);
      const flyx_seq::Tiered tv =
          s->tiered_alloc(s->cap, b.row, 1, parity, scale_floats, use_pageable, page_ring_tail, page_eligible, cache_dp);
      b.k = tk.at;
      b.vk = tk.view;
      b.v = tv.at;
      b.vv = tv.view;
      b.device_positions = std::min(tk.device_rows, tv.device_rows);
      b.stage_rows = std::min(tk.stage_rows, tv.stage_rows);
      b.vks = tk.scales;
      b.vvs = tv.scales;
      b.slot = tk.slot;
      b.cap = s->cap;
      if (use_pageable && b.vk) {
        b.pageable = true;
        b.k_page = tk.page;
        b.v_page = tv.page;
        b.page_ring_base = tk.page_ring_base;
        b.page_ring = tk.page_ring;
        b.page_safe = page_ring_safe;
        s->page_layers.push_back(int(s->kv.size()));
        size_t planes = s->dry_pageable_bytes - page_bytes_before;
        for (size_t i = page_allocs_before; !s->dry && i < s->pageable_allocs.size(); ++i)
          planes += s->pageable_allocs[i].second;
        paged::reconcile_home_bytes(paged::strata_page_home(b), paged::HomeAllocated{planes, paged::kUnknownBytes},
                                    m->verbose, "Strata pageable home");
      }
      if (strata && nh_most > 0) {  // the low-bit copy
        b.bits = s->kv_bits;
        b.words = strata_words(k.hd, b.bits);
        b.grid = m->opt.kernels.strata_grid;
        const int i = copy_i++;
        const bool ch = is_copy_hosted(i, kv_idx);
        b.words = kv_storage::hosted_copy_words(b.words, k.hd, b.bits,
                                                m->opt.strata_compact && b.vk && ch && m->opt.kernels.strata_mma);
        const size_t qn = size_t(strata_positions(s->cap)) * k.nkv * b.words;  // whole tiles (0071)
        if (b.vk) {  // with a staging: in the pool the stagings share (homes set by pool_finish)
          b.q_bytes = qn * sizeof(uint32_t);
          b.q_group = size_t(k.nkv) * 16 * b.words * sizeof(uint32_t);
          if (ch) {
            b.copy_hosted = true;
            ++copy_streamed;
          } else {
            b.copy_off = s->copy_bytes;
            s->copy_bytes += 2 * b.q_span();
          }
        } else {  // on the device
          b.kq = s->alloc<uint32_t>(qn);
          b.vq = s->alloc<uint32_t>(qn);
          // Only RelAttn derives its eager 2-bit codes from the already-rounded cache. Preserve the codes of
          // other attention kinds, which can encode values before rounding.
          b.rebuild_private_draft = can_page_draft && !s->allow_paged_kv && !k.draft && k.layers == 1 &&
                                    !k.window && !b.ring && !b.pageable && b.bits == 2 && b.paged_k_id < 0;
        }
        if (b.copy_hosted) {  // a copy in host memory keeps its grids there, staged with its codes
          b.kqs = s->host_alloc<__half2>(size_t(s->cap) * k.nkv);
          b.vqs = s->host_alloc<__half2>(size_t(s->cap) * k.nkv);
        } else {
          b.kqs = s->alloc<__half2>(size_t(s->cap) * k.nkv);
          b.vqs = s->alloc<__half2>(size_t(s->cap) * k.nkv);
        }
        const int hot = m->opt.kernels.strata_hot;
        if ((k.scaled() || b.pageable) && hot > 0 && b.device_positions < s->cap) {  // the pairs re-read lately
          while ((1 << b.hot_bits) < hot) ++b.hot_bits;
          b.hot_tags = size_t(k.nkv) << b.hot_bits;
          b.hot_tag = s->alloc<int32_t>(b.hot_tags);
          b.hot_claim = s->alloc<int32_t>(b.hot_tags);
          b.hot = s->alloc<uint8_t>(b.hot_tags * 4 * size_t(kv_storage::row_bytes(1, k.hd, k.fmt)));
          if (k.scaled()) b.hot_scale = s->alloc<float>(b.hot_tags * 4);  // their scales
        }
      }
    } else {
      const bool linear_demand =
          (k.layers == 1 && positions == s->cap && !b.swa_ring && !b.ring && !qsa);
      if (linear_demand) {
        b.k = alloc_demand_dev(plane_row, positions, /*group=*/1, /*pad_slots=*/tree_pad, /*zero_on_grow=*/false,
                               "linear kv K");
        b.v = alloc_demand_dev(plane_row, positions, /*group=*/1, /*pad_slots=*/tree_pad, /*zero_on_grow=*/false,
                               "linear kv V");
      } else {
        const size_t plane_bytes = size_mul(size_mul(size_t(k.layers), size_t(positions)), plane_row);
        b.k = s->alloc<uint8_t>(plane_bytes);
        b.v = s->alloc<uint8_t>(plane_bytes);
      }
    }
    b.nkv = k.nkv;
    if (k.scaled() && b.pageable) {  // GPU scales for [0, device_positions) + tail ring; [device_positions, cap) in pageable RAM
      b.ks = s->alloc<float>(size_t(b.page_ring) * k.nkv);
      b.vs = s->alloc<float>(size_t(b.page_ring) * k.nkv);
      const size_t host_scales = size_t(s->cap - b.device_positions) * k.nkv * sizeof(float);
      b.ks_page = static_cast<float*>(s->pageable_alloc_raw(host_scales));
      b.vs_page = static_cast<float*>(s->pageable_alloc_raw(host_scales));
    } else if (k.scaled() && b.vk) {  // in tiers: the device part's scales on the device, every position's in host memory
      const size_t dev = size_t(std::max(1, b.device_positions)) * k.nkv;
      b.ks = s->alloc<float>(dev);
      b.vs = s->alloc<float>(dev);
      b.ks_host = s->host_alloc<float>(size_t(s->cap) * k.nkv);
      b.vs_host = s->host_alloc<float>(size_t(s->cap) * k.nkv);
    } else if (planes.bound && k.scaled()) {  // the scales are paged planes of their own (bind_kv.h)
      b.ks = planes.ks;
      b.vs = planes.vs;
      if (s->dry) {
        const size_t scale_bytes = size_t(k.layers) * size_t(positions) * size_t(k.nkv) * sizeof(float);
        s->dry_bytes = size_add(s->dry_bytes, checkpoint_align(scale_bytes));
        s->dry_bytes = size_add(s->dry_bytes, checkpoint_align(scale_bytes));
      }
    } else if (k.scaled()) {
      const bool linear_demand =
          (k.layers == 1 && positions == s->cap && !b.swa_ring && !b.ring && !qsa);
      if (linear_demand) {
        b.ks = static_cast<float*>(alloc_demand_dev(size_t(k.nkv) * sizeof(float), positions, /*group=*/1,
                                                    /*pad_slots=*/tree_pad, /*zero_on_grow=*/false,
                                                    "linear kv K scales"));
        b.vs = static_cast<float*>(alloc_demand_dev(size_t(k.nkv) * sizeof(float), positions, /*group=*/1,
                                                    /*pad_slots=*/tree_pad, /*zero_on_grow=*/false,
                                                    "linear kv V scales"));
      } else {
        b.ks = s->alloc<float>(size_t(k.layers) * positions * k.nkv);
        b.vs = s->alloc<float>(size_t(k.layers) * positions * k.nkv);
      }
    }
    if (qsa) {  // every position in host memory, and the cache's bookkeeping (qsa_cache.cu)
      QsaCache& c = b.qsa;
      // The parts the pinned budget's split counted (qsa_home_bytes: one count for both).
      const paged::QsaHomeBytes home = paged::qsa_home_bytes(s->cap, c.host_k_row, c.host_v_row, k.nkv, k.scaled());
      // Shadow accounting (reconcile_home_bytes): what the parts took of the dry count or the host arena; a part the
      // arena could not hold leaves the live count unmeasured.
      const size_t taken_before = s->dry ? s->dry_host_bytes : s->host_arena_off;
      const size_t outside_before = s->host_allocs.size();
      c.host_k = s->host_alloc<uint8_t>(home.k);
      c.host_v = s->host_alloc<uint8_t>(home.v);
      if (home.scale_floats) {
        c.host_ks = s->host_alloc<float>(home.scale_floats);
        c.host_vs = s->host_alloc<float>(home.scale_floats);
      }
      const bool measured = s->dry || (s->host_arena && s->host_allocs.size() == outside_before);
      paged::reconcile_home_bytes(
          paged::qsa_exact_home(c, s->cap),
          paged::HomeAllocated{measured ? (s->dry ? s->dry_host_bytes : s->host_arena_off) - taken_before
                                        : paged::kUnknownBytes,
                               paged::kUnknownBytes},
          m->verbose, "QSA home");
      if (c.packed_host()) {
        if (!(c.host_store == kQsaStoreK8V4 && k.fp8()))
          max_qsa_enc_k_row = std::max(max_qsa_enc_k_row, c.host_k_row);
        max_qsa_enc_v_row = std::max(max_qsa_enc_v_row, c.host_v_row);
      }
      const int groups = s->cap / c.group + 1;
      c.map = s->alloc<int>(size_t(groups));
      c.owner = s->alloc<int>(size_t(c.slots));
      c.stamp = s->alloc<int>(size_t(c.slots));
      c.misses = s->alloc<int>(size_t(kQsaCacheTile) * c.keep);
      c.placed = s->alloc<int>(size_t(kQsaCacheTile) * c.keep);
      c.ctl = s->alloc<QsaCtl>(1);
      if (m->opt.qsa_reuse) c.last = s->alloc<int>(size_t(groups));
      // The session's spill cells, which every QSA layer's tiles take in turn: a tile's groups, its rows' keep.
      const size_t spill_cells = size_t(kQsaCacheTile) * m->need.index_keep * c.group;
      s->qsa_spill_kv_bytes = std::max(s->qsa_spill_kv_bytes, spill_cells * size_t(c.row));
      if (k.scaled())
        s->qsa_spill_scale_bytes = std::max(s->qsa_spill_scale_bytes, spill_cells * size_t(k.nkv) * sizeof(float));
      if (m->opt.qsa_trace > 0) {
        c.trace_cap = m->opt.qsa_trace;
        c.trace = s->alloc<int>(size_t(c.trace_cap) * (c.keep + 1));
      }
      if (!s->dry && !s->capture_only) {
        qsa_init(c, groups, s->st);
        if (!s->qsa_side.st) create_side(&s->qsa_side);
        if (!s->qsa_lane.stream()) s->qsa_lane.create(paged::QsaStageLayout::kSlots, /*high_priority=*/false);
      }
      s->qsa_layers.push_back(int(s->kv.size()));
    }
    if (mtp.copy) {  // every position's copy (strata's layout), read by strata attention
      const auto& a = block<AttnBlock>(m, block<MtpBlock>(m, m->drafters.block_of(DrafterKind::kMtp)).attn);
      b.bits = m->opt.kernels.mtp_copy;
      b.words = strata_words(k.hd, b.bits);
      b.grid = m->opt.kernels.strata_grid;
      const int64_t q_tiles = strata_positions(s->cap) / 32;
      const size_t q_tile_bytes = size_t(32) * size_t(k.nkv) * size_t(b.words) * sizeof(uint32_t);
      const size_t qs_row_bytes = size_t(k.nkv) * sizeof(__half2);
      b.kq = static_cast<uint32_t*>(
          alloc_demand_dev(q_tile_bytes, q_tiles, /*group=*/32, /*pad_slots=*/1, /*zero_on_grow=*/true,
                           "mtp strata K"));
      b.vq = static_cast<uint32_t*>(
          alloc_demand_dev(q_tile_bytes, q_tiles, /*group=*/32, /*pad_slots=*/1, /*zero_on_grow=*/true,
                           "mtp strata V"));
      b.kqs = static_cast<__half2*>(
          alloc_demand_dev(qs_row_bytes, s->cap, /*group=*/1, /*pad_slots=*/32, /*zero_on_grow=*/true,
                           "mtp strata K scales"));
      b.vqs = static_cast<__half2*>(
          alloc_demand_dev(qs_row_bytes, s->cap, /*group=*/1, /*pad_slots=*/32, /*zero_on_grow=*/true,
                           "mtp strata V scales"));
      s->drafter.step.P_window = s->alloc<DevParams>(1);
      // the last `window` positions' pairs, and none other (the ring has no others)
      StrataScratch& st = s->drafter.step.mtp_strata;
      st.how.denom = 1 << 20;
      st.how.least = 0;
      st.how.recent = b.window;
      st.how.most = b.window / 2;
      st.slices = kMtpStrataSlices;
      strata_scratch(m, s, st, 1, a.nh, a.nkv, a.hd);
    } else if (mtp.on) {  // the draft step's gathered positions
      const size_t rows = size_add(b.sink, b.window);
      const size_t w = size_mul(rows, k.nkv);
      const size_t bytes = size_mul(rows, plane_row);
      KvRef mw{s->alloc<uint8_t>(bytes), s->alloc<uint8_t>(bytes),
               k.scaled() ? s->alloc<float>(w) : nullptr, k.scaled() ? s->alloc<float>(w) : nullptr};
      mw.fmt = k.fmt;
      s->drafter.step.mtp_window = mw;
      s->drafter.step.P_window = s->alloc<DevParams>(1);
    }
    // Where it went (ABI 113): the slots' planes, a QSA layer's host store, tiers (a view past the device's part, the
    // dry build's too), else the arena.
    s->kv_home.push_back(
        int8_t(paged::kv_home(s->paged_kv_mode, planes.bound, slot_eligible, qsa, b.vk != nullptr)));
    s->kv.push_back(b);
  }
  if (max_qsa_enc_k_row > 0 || max_qsa_enc_v_row > 0) {
    s->qsa_enc_cap = std::min(std::max(s->rows_cap, 1), 2048);
    if (max_qsa_enc_k_row > 0)
      s->qsa_enc_k = s->alloc<uint8_t>(size_t(s->qsa_enc_cap) * size_t(max_qsa_enc_k_row));
    if (max_qsa_enc_v_row > 0)
      s->qsa_enc_v = s->alloc<uint8_t>(size_t(s->qsa_enc_cap) * size_t(max_qsa_enc_v_row));
  }
  if (copy_streamed > 0) copy_ring_geometry(m, s);  // the copy ring: chunks of the scan's splits
  s->pool_finish();  // the stagings and the copy's device home
  s->forget_hot();
  s->create_stage_lane();  // the copies to those caches' stagings
  if (use_paged_draft && paged_nh_most > 0) {
    s->paged_strata_nh = paged_nh_most;
    s->paged_strata_nkv = paged_nkv_most;
    s->paged_strata_hd = paged_hd_most;
    s->paged_strata_g_hd = paged_g_hd_most;
  }
  if (strata && nh_most > 0) {  // the scratch of a round's strata attention: the widest round plan's rows
    StrataScratch& st = s->strata;
    st.how.denom = m->opt.kernels.strata_denom >= 0 ? m->opt.kernels.strata_denom
                                                   : kv_storage::strata_default_denom(s->kv_bits);
    st.how.least = m->opt.kernels.strata_least;
    st.how.recent = m->opt.kernels.strata_recent;
    st.how.most = m->opt.kernels.strata_most;
    // Its log-sum-exps take rows x query heads x half the context in binary16 (403 MB at 1M positions for 16 rows of
    // 24 heads): no more rows than a lowered round has (flyx_seq::check_strata_rows refuses a wider one).
    s->strata_rows = std::clamp(m->round_rows, 1, FLYX_MAX_ROWS);
    strata_scratch(m, s, st, s->strata_rows, nh_most, nkv_most, hd_most, g_hd_most);
  }
  if (!s->page_layers.empty()) {
    const size_t max_misses = size_t(FLYX_MAX_ROWS) * size_t(nkv_most) * size_t(s->strata.sel_stride);
    int32_t* miss_map = s->alloc<int32_t>(max_misses + 1);  // the final word counts this gather's requests
    s->page_drain_dev = s->alloc<PageDrainLayer>(s->page_layers.size());
    // SparseKvFetcher's layout (sparse_kv_plan.h): the gather's head, then each pageable layer's drain; the budget's
    // split and the worst-case reservation below count the same parts.
    const paged::PageGatherLayout head = paged::page_gather_layout_head(max_misses, head_bytes_most);
    size_t off = head.drains_at;
    const size_t req_off = head.req;
    const size_t cnt_off = head.cnt;
    const size_t bkv_off = head.bounce_kv;
    const size_t bsc_off = head.bounce_scale;
    struct DrainOffs {
      size_t dk, dv, dks, dvs;
    };
    std::vector<DrainOffs> doffs(s->page_layers.size());
    for (size_t li = 0; li < s->page_layers.size(); ++li) {
      const KvBuf& b = s->kv[size_t(s->page_layers[li])];
      const paged::PageDrainBytes drain =
          paged::page_drain_bytes(kRing, m->wide_rows, b.row, b.nkv, b.ks_page != nullptr);
      doffs[li].dk = off;
      off += drain.kv;
      doffs[li].dv = off;
      off += drain.kv;
      if (drain.scale) {
        doffs[li].dks = off;
        off += drain.scale;
        doffs[li].dvs = off;
        off += drain.scale;
      } else {
        doffs[li].dks = doffs[li].dvs = 0;
      }
    }
    if (s->dry) {
      s->dry_host_bytes += off;
    } else {
      CK(cuda_alloc_pinned(&s->page_pinned_host, off, cudaHostAllocMapped));
      std::memset(s->page_pinned_host, 0, off);
      CK(cudaHostGetDevicePointer(&s->page_pinned_dev, s->page_pinned_host, 0));
      auto* hbase = static_cast<uint8_t*>(s->page_pinned_host);
      auto* dbase = static_cast<uint8_t*>(s->page_pinned_dev);
      auto* req_h = reinterpret_cast<PageGatherReq*>(hbase + req_off);
      auto* req_d = reinterpret_cast<PageGatherReq*>(dbase + req_off);
      auto* cnt_h = reinterpret_cast<int32_t*>(hbase + cnt_off);
      uint8_t* bkv_h = hbase + bkv_off;
      uint8_t* bkv_d = dbase + bkv_off;
      auto* bsc_h = reinterpret_cast<float*>(hbase + bsc_off);
      auto* bsc_d = reinterpret_cast<float*>(dbase + bsc_off);
      s->page_drain_host.resize(s->page_layers.size());
      for (size_t li = 0; li < s->page_layers.size(); ++li) {
        const int idx = s->page_layers[li];
        KvBuf& b = s->kv[size_t(idx)];
        const KvSpec& ks = m->states.kv[size_t(idx)];
        PageGatherCtx ctx{};
        ctx.k_page = b.k_page;
        ctx.v_page = b.v_page;
        ctx.ks_page = b.ks_page;
        ctx.vs_page = b.vs_page;
        ctx.req_host = req_h;
        ctx.req_dev = req_d;
        ctx.miss_count_host = cnt_h;
        ctx.miss_count_dev = miss_map + max_misses;
        ctx.miss_map = miss_map;
        ctx.bounce_kv_host = bkv_h;
        ctx.bounce_kv_dev = bkv_d;
        ctx.bounce_scale_host = bsc_h;
        ctx.bounce_scale_dev = bsc_d;
        ctx.nkv = ks.nkv;
        ctx.hd = ks.hd;
        ctx.fmt = ks.fmt;
        ctx.max_misses = int(max_misses);
        ctx.cap = s->cap;
        ctx.device_positions = b.device_positions;
        s->page_ctxs.push_back(ctx);
        b.page_ctx = &s->page_ctxs.back();

        PageDrainLayer dl{};
        dl.k = static_cast<const uint8_t*>(b.k);
        dl.v = static_cast<const uint8_t*>(b.v);
        dl.ks = b.ks;
        dl.vs = b.vs;
        dl.drain_k = dbase + doffs[li].dk;
        dl.drain_v = dbase + doffs[li].dv;
        dl.drain_k_host = hbase + doffs[li].dk;
        dl.drain_v_host = hbase + doffs[li].dv;
        if (b.ks_page) {
          dl.drain_ks = reinterpret_cast<float*>(dbase + doffs[li].dks);
          dl.drain_vs = reinterpret_cast<float*>(dbase + doffs[li].dvs);
          dl.drain_ks_host = reinterpret_cast<float*>(hbase + doffs[li].dks);
          dl.drain_vs_host = reinterpret_cast<float*>(hbase + doffs[li].dvs);
        }
        dl.row_bytes = b.row;
        dl.nkv = ks.nkv;
        dl.device_positions = b.device_positions;
        dl.ring_base = b.page_ring_base;
        dl.ring = b.page_ring;
        s->page_drain_host[li] = dl;
      }
      CK(cudaMemcpyAsync(s->page_drain_dev, s->page_drain_host.data(),
                         s->page_drain_host.size() * sizeof(PageDrainLayer), cudaMemcpyHostToDevice, s->st));
      CK(cudaStreamSynchronize(s->st));
      if (m->verbose)
        std::fprintf(stderr, "flyx-cuda: K/V in host memory: %d of %d layers pinned, %d in pageable RAM\n",
                     s->copies - int(s->page_layers.size()), s->copies, int(s->page_layers.size()));
    }
  }
  // Windows automatic mode: seq_new_in() re-queries the live WDDM non-local budget, so concurrent sessions or other
  // processes using shared GPU memory may spill more (or fewer) layers than seq_size() saw at planning time.
  // Unconditionally reserve the worst-case VRAM, host memory, and graph room across all possible spill counts
  // 0..s->copies so real allocations never exceed what seq_size() reported to core/plan/budget.cpp (AGENTS.md).
  // Set page_spill_auto on both dry and live sessions so graph_room(live) matches the room leased by seq_size().
  s->page_spill_auto = page_eligible && m->opt.pageable_kv == PageableKvMode::automatic && s->pinned_budget != UINT64_MAX;
  if (s->dry && s->page_spill_auto) {
    const size_t gran = vmm_granularity();
    auto round_up_g = [&](size_t n) { return (n + gran - 1) / gran * gran; };
    size_t extra_vram = 0;
    size_t cur_layer_host = 0, sum_pinned_host = 0, sum_max_host = 0, cur_drain_host = 0;
    const int hot = m->opt.kernels.strata_hot;
    const size_t max_misses = size_t(FLYX_MAX_ROWS) * size_t(nkv_most) * size_t(s->strata.sel_stride);
    const size_t bounce_host = paged::page_gather_layout_head(max_misses, head_bytes_most).drains_at;
    for (size_t i = 0; i < s->kv.size(); ++i) {
      const KvBuf& b = s->kv[i];
      const KvSpec& k = m->states.kv[i];
      if (!b.vk || !tiered_cache(m, k)) continue;
      const size_t tot_v = round_up_g(size_t(s->cap) * b.row);
      const size_t dev_v = round_up_g(size_t(b.device_positions) * b.row);
      const int ring_pad = (dev_v > 0 && (dev_v % b.row) != 0) ? 1 : 0;
      const size_t pinned_h = 2 * (tot_v - dev_v) +
                              (k.scaled() ? 2 * align256(size_t(s->cap) * size_t(k.nkv) * sizeof(float)) : 0);
      const size_t paged_h = 2 * size_t(s->cap - b.device_positions) * b.row +
                             (k.scaled() ? 2 * size_t(s->cap - b.device_positions) * size_t(k.nkv) * sizeof(float) : 0);
      const size_t drain_h = paged::page_drain_bytes(kRing, m->wide_rows, b.row, k.nkv, k.scaled()).total();
      cur_layer_host += b.pageable ? paged_h : pinned_h;
      if (b.pageable) cur_drain_host += drain_h;
      sum_pinned_host += pinned_h;
      sum_max_host += std::max(pinned_h, paged_h + drain_h);
      if (b.pageable) continue;
      const size_t ring_bytes = size_t(page_ring_tail) * b.row;
      const size_t ring_vmm_bytes = size_t(page_ring_tail + ring_pad) * b.row;
      extra_vram += 2 * (dev_v == 0 ? align256(ring_bytes) : round_up_g(ring_vmm_bytes));
      if (k.scaled()) {
        extra_vram += 2 * align256(size_t(page_ring_tail + ring_pad) * size_t(k.nkv) * sizeof(float));
      } else if (hot > 0) {
        int hb = 0;
        while ((1 << hb) < hot) ++hb;
        const size_t tags = size_t(k.nkv) << hb;
        extra_vram += 2 * align256(tags * sizeof(int32_t)) + align256(tags * 4 * size_t(k.hd) * sizeof(kv16));
      }
    }
    if (s->page_layers.empty()) extra_vram += align256((max_misses + 1) * sizeof(int32_t));
    const size_t cur_drain_dev =
        s->page_layers.empty() ? 0 : align256(s->page_layers.size() * sizeof(PageDrainLayer));
    const size_t all_drain_dev = align256(size_t(s->copies) * sizeof(PageDrainLayer));
    if (all_drain_dev > cur_drain_dev) extra_vram += all_drain_dev - cur_drain_dev;
    const size_t cur_host = cur_layer_host + (s->page_layers.empty() ? 0 : bounce_host + cur_drain_host);
    const size_t worst_host = std::max(sum_pinned_host, bounce_host + sum_max_host);
    s->page_spill_vram = extra_vram;
    s->page_spill_host = worst_host > cur_host ? worst_host - cur_host : 0;
  }
  // Right-size GDN and ShortConv round replay buffers to the widest lowered round plan (guarded by prefill_mu, held
  // by build_seq), falling back to m->wide_rows before any round plan is lowered.  At least 1 row is always kept
  // because k_gdn_round, unfused gdn_conv/prep/recur, and rewind() unconditionally index slot_base(replay) for 0..R-1.
  const int replay_rows =
      m->round_plan_rows.empty() ? m->wide_rows : std::clamp(*m->round_plan_rows.rbegin(), 1, m->wide_rows);
  size_t gdn_qn_floats = 0;
  for (const GdnDims& gd : m->states.gdn)
    gdn_qn_floats = std::max(gdn_qn_floats, size_t(replay_rows) * gd.nk * gd.dk);
  if (gdn_qn_floats) s->gdn_qn = s->alloc<float>(gdn_qn_floats);
  for (const GdnDims& gd : m->states.gdn) {
    GdnBuf b;
    b.s_stride = size_t(gd.nv) * gd.dv * gd.dk;
    b.w_stride = size_t(gd.ck - 1) * gd.C();
    b.S = s->alloc<float>(FLYX_ROUND_SLOTS * b.s_stride);
    b.win = s->alloc<float>(FLYX_ROUND_SLOTS * b.w_stride);
    b.replay = GdnBufs::round(replay_rows, gd);
    b.replay.base = s->alloc<float>(kGdnReplaySlots * b.replay.slot_stride);
    b.replay.qn = s->gdn_qn;
    // Checkpoint host buffers are allocated lazily per slot in checkpoint (checkpoint_slot_bytes).
    s->gdn.push_back(b);
  }
  // The commit's table of layers (layers.cpp: commit): when every gated delta net has the first's dims, strides and
  // rows, and the lanes kernels' alignment.
  bool alike = !s->gdn.empty();
  for (const GdnBuf& g : s->gdn) {
    const GdnBuf& f = s->gdn[0];
    alike = alike && g.s_stride == f.s_stride && g.w_stride == f.w_stride &&
            g.replay.slot_stride == f.replay.slot_stride && g.replay.rows_cap == f.replay.rows_cap &&
            std::memcmp(&g.replay.d, &f.replay.d, sizeof(GdnDims)) == 0 && g.s_stride % 4 == 0 &&
            (s->dry || reinterpret_cast<uintptr_t>(g.S) % 16 == 0);
  }
  if (alike) {
    s->gdn_layers = s->alloc<GdnLayer>(s->gdn.size());
    if (!s->dry) {
      // On the session's stream, after alloc's zeroing there (a non-blocking stream: a plain copy could land first).
      std::vector<GdnLayer> host;
      for (const GdnBuf& g : s->gdn) host.push_back({g.S, g.win, g.replay.base});
      CK(cudaMemcpyAsync(s->gdn_layers, host.data(), host.size() * sizeof(GdnLayer), cudaMemcpyHostToDevice, s->st));
      CK(cudaStreamSynchronize(s->st));
    }
  }
  {
    // Class 2 (paged recurrent state): a visit's ShortConv window is its recurrent_state object's VA
    // (bind_kv.h); the round replay inputs stay the sequence's own allocation (decode-only scratch).
    // Visit indices follow the target attention blocks in block order, as the manifest's visits do.
    std::vector<int> sconv_visit(m->states.sconv.size(), -1);
    int visit_ord = 0;
    for (const Block& blk : m->blocks) {
      int sc_idx = -1;
      if (const auto* r = std::get_if<RelAttnBlock>(&blk)) sc_idx = r->sconv;
      if (sc_idx >= 0 && size_t(sc_idx) < sconv_visit.size()) sconv_visit[size_t(sc_idx)] = visit_ord++;
    }
    for (size_t i = 0; i < m->states.sconv.size(); ++i) {
      const ShortConvSpec& sc = m->states.sconv[i];
      ShortConvBuf b;
      b.conv = sc.conv;
      b.channels = sc.channels;
      b.w_stride = size_t(sc.conv - 1) * size_t(sc.channels);
      b.r_stride = (size_t(replay_rows) * size_t(sc.channels) + 3) / 4 * 4;
      const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * b.w_stride * sizeof(float);
      int sc_tid = -1;
      if (uint8_t* win = s->allow_paged_kv ? paged::paged_recurrent_win(m, sconv_visit[i], win_bytes, &sc_tid, s->session_id) : nullptr) {
        b.win = reinterpret_cast<float*>(win);
        b.paged = true;
        b.paged_visit = sconv_visit[i];
        b.paged_obj_id = sc_tid;
        if (s->dry) s->dry_bytes = size_add(s->dry_bytes, checkpoint_align(win_bytes));
      } else {
        b.win = s->alloc<float>(FLYX_ROUND_SLOTS * b.w_stride);
      }
      b.replay = s->alloc<float>(kGdnReplaySlots * b.r_stride);
      s->sconv.push_back(b);
    }
  }
  if (!s->sconv.empty()) {
    bool sc_alike = true;
    const ShortConvBuf& f0 = s->sconv[0];
    for (const ShortConvBuf& b : s->sconv)
      sc_alike = sc_alike && b.conv == f0.conv && b.channels == f0.channels && b.w_stride == f0.w_stride &&
                 b.r_stride == f0.r_stride;
    s->sconv_alike = sc_alike;
    s->sconv_layers = s->alloc<ShortConvLayer>(s->sconv.size());
    if (!s->dry) {
      std::vector<ShortConvLayer> host;
      host.reserve(s->sconv.size());
      s->sconv_layers_wins.clear();
      s->sconv_layers_wins.reserve(s->sconv.size());
      for (const ShortConvBuf& b : s->sconv) {
        host.push_back({b.win, b.replay});
        s->sconv_layers_wins.push_back(b.win);
      }
      CK(cudaMemcpyAsync(s->sconv_layers, host.data(), host.size() * sizeof(ShortConvLayer), cudaMemcpyHostToDevice,
                         s->st));
      CK(cudaStreamSynchronize(s->st));
    }
  }
  if (const int w = m->states.ring_width) {
    s->ring = s->alloc<float>(size_t(kHring) * w);
    s->ring_snap = s->alloc<float>(size_t(w));
  }
  // One count of a checkpoint's bytes for the pinned budget's split above, the dry sizing and the checkpoints.
  s->ckp_slot_bytes = checkpoint_slot_bytes(m, s);
  if (s->dry) s->dry_host_bytes = size_add(s->dry_host_bytes, size_mul(FLYX_CHECKPOINTS, s->ckp_slot_bytes));
}


static HybridMailbox* allocate_hybrid_box(flyx_bmodel* m, flyx_seq* s) {
  const int k = m->cpu_execution ? m->cpu_execution->max_k() : 0;
  const int n = m->cpu_execution ? m->cpu_execution->max_n() : 0;
  HybridMailbox layout{};
  const size_t bytes = hybrid_mailbox_layout(k, n, &layout);
  auto* box = reinterpret_cast<HybridMailbox*>(s->host_alloc<uint8_t>(bytes));
  if (s->dry) return nullptr;
  void* device = nullptr;
  CK(cudaHostGetDevicePointer(&device, box, 0));
  if (device != box) throw std::runtime_error("hybrid cold experts: mapped host memory at another device address");
  box->x_at = layout.x_at;
  box->dx_at = layout.dx_at;
  box->ds_at = layout.ds_at;
  box->out_at = layout.out_at;
  box->ld_out = layout.ld_out;
  box->rows = layout.rows;
  box->K_max = layout.K_max;
  box->N_max = layout.N_max;
  box->doorbell = box->ticket = 0;
  return box;
}

// Derive a wider session rows_cap for paged models with hosted QSA caches when no explicit --prefill-chunk
// fixed the pass width (qsa_rows_cap != 0 and plan_rows is unset or the 256-row default base plan).
// Bounded by each hosted QSA cache's remaining device-position headroom past sink + exact_window + 3*group
// + min_slots*group (reserving at least half of that headroom for decode LRU slots so b.qsa_cells() never
// overflows cache_dp and c.slots is never starved), max_ctx, a 64 MiB ceiling on extra ring memory, and 2048
// rows (matching qsa_enc_cap), floored to a power of two >= 256. Runs identically in dry and live build_seq.
int hosted_qsa_prefill_rows_cap(const flyx_bmodel* m, const flyx_seq* s) {
  constexpr int kDefaultCap = 256;
  constexpr int kMaxCap = 2048;
  constexpr size_t kExtraRingBudget = size_t(64) << 20;
  if (!m || !s || s->max_ctx <= kDefaultCap) return 0;

  const TargetKvVisits kv_visit = target_kv_visits(m);
  bool any_hosted_qsa = false;
  int min_tail_budget = std::min(s->max_ctx, kMaxCap);
  size_t bytes_per_row = 0;
  size_t max_enc_k_row = 0;
  size_t max_enc_v_row = 0;
  int ord = 0;
  for (size_t i = 0; i < m->states.kv.size(); ++i) {
    const KvSpec& k = m->states.kv[i];
    const int ord_i = k.draft ? -1 : ord++;
    const int cache_dp =
        paged::cache_device_positions(s->device_positions_per_cache, ord_i, s->device_positions, s->cap);
    const QsaShape qs = k.sparse ? qsa_shape(m, int(i)) : QsaShape{};
    const int paged_v = kv_visit.of(i, ord_i);
    const bool qsa = !qsa_uses_paged(m, s, int(i), paged_v) && qsa_hosted(m, s, qs, cache_dp);
    const size_t layers = size_t(std::max(1, k.layers));
    const size_t kv_row =
        size_mul(layers, 2 * kv_row_bytes(k) + (k.scaled() ? 2 * size_t(k.nkv) * sizeof(float) : 0));
    if (qsa) {
      any_hosted_qsa = true;
      const int store = qsa_store_resolve(m->opt.qsa_host_store, k.hd, k.fmt);
      const int64_t sink = kv_storage::qsa_sink(qs.group, qs.keep);
      const int64_t exact_window = store ? int64_t(qs.keep) * qs.group : 0;
      const int64_t min_slots = std::max(qs.keep, m->opt.qsa_slots > 0 ? m->opt.qsa_slots : qs.keep);
      const int64_t fixed_overhead = sink + exact_window + 3ll * qs.group + min_slots * qs.group;
      if (cache_dp >= 0 && cache_dp < s->max_ctx) {
        const int64_t avail_tail = int64_t(cache_dp) > fixed_overhead ? (int64_t(cache_dp) - fixed_overhead) : 0;
        const int layer_tail_cap = int(std::min<int64_t>(int64_t(kMaxCap), avail_tail / 2));
        min_tail_budget = std::min(min_tail_budget, layer_tail_cap);
      }
      bytes_per_row = size_add(bytes_per_row, kv_row);
      if (store != kQsaStoreExact) {
        if (!(store == kQsaStoreK8V4 && k.fp8()))
          max_enc_k_row = std::max(max_enc_k_row, size_t(qsa_host_k_row(store, k.nkv, k.hd, k.fmt)));
        max_enc_v_row = std::max(max_enc_v_row, size_t(qsa_host_v_row(store, k.nkv, k.hd, k.fmt)));
      }
    } else if (k.window > 0 || k.draft || tiered_cache(m, k)) {
      bytes_per_row = size_add(bytes_per_row, kv_row);
    }
  }
  if (!any_hosted_qsa) return 0;

  for (const IndexSpec& ix : m->states.index) {
    bytes_per_row = size_add(bytes_per_row, size_mul(size_t(ix.dim + 3), sizeof(float)));
  }
  bytes_per_row = size_add(bytes_per_row, size_add(max_enc_k_row, max_enc_v_row));

  const int mem_extra =
      bytes_per_row > 0 ? int(std::min<size_t>(size_t(kMaxCap), kExtraRingBudget / bytes_per_row)) : kMaxCap;
  const int mem_cap = std::min(kMaxCap, kDefaultCap + mem_extra);
  const int upper = std::min({s->max_ctx, kMaxCap, min_tail_budget, mem_cap});
  if (upper <= kDefaultCap) return kDefaultCap;
  int cap = kDefaultCap;
  while (cap <= upper / 2) cap *= 2;
  return cap;
}

void build_seq(flyx_bmodel* m, int32_t max_ctx, flyx_seq* s) {
  const audit::Scope audit_scope("session", "session arena");
  const RowNeeds& n = m->need;
  // row buffers for rounds (m->wide_rows: up to FLYX_MAX_WIDE_ROWS for a wide lookup round); prefill uses the model's
  const int H = m->hidden, V = m->vocab, R = m->wide_rows;
  const int plan_rows = sequence_prefill_width(m->prefill_plans, m->prefill_rows);
  const int sub_rows = m->layer_major.sub_rows;
  int prefill_rows = std::max(plan_rows > 0 ? plan_rows : 256, FLYX_MAX_ROWS);
  const int dflash_at = m->drafters.dflash_block(), dspark_at = m->drafters.block_of(DrafterKind::kDSpark);
  const DFlashBlock* d = dflash_at >= 0 ? &block<DFlashBlock>(m, dflash_at) : nullptr;
  const DSparkBlock* ds = dspark_at >= 0 ? &block<DSparkBlock>(m, dspark_at) : nullptr;
  s->m = m;
  s->max_ctx = max_ctx;
  // past the context: a round's rows, and EAGLE-4's tree nodes (P->position - 1 + node, eagle4_draft_tree)
  s->cap = max_ctx + std::max({2 * FLYX_MAX_ROWS, m->wide_rows, m->drafters.tree_slots()});
  if (m->opt.qsa_rows_cap != 0 && (plan_rows == 0 || plan_rows == 256) && sub_rows == 0 &&
      m->owned_prefill_widths.empty()) {
    const int qsa_cap = hosted_qsa_prefill_rows_cap(m, s);
    if (qsa_cap > prefill_rows) prefill_rows = qsa_cap;
  }
  // A layer-major pass writes its rows to a ring a sub-pass at a time (LayerMajor): the rings hold a sub-pass's rows.
  s->pass_cap = prefill_rows;
  s->rows_cap = sub_rows ? std::min(prefill_rows, std::max(sub_rows, FLYX_MAX_ROWS)) : prefill_rows;
  if (!m->owned_prefill_widths.empty()) s->rows_cap = std::max(s->rows_cap, *m->owned_prefill_widths.rbegin());
  s->profile = m->opt.profile;
  s->graphs = m->opt.graphs;
  if (!s->dry) {
    CK(create_stream_flags(&s->st, cudaStreamNonBlocking));
    create_side(&s->side, m->opt.side_ahead);
    if (m->need.max_bank) prepare_sublayer_clusters(m->opt.kernels.sc_cluster);
    if (m->need.moe_experts && sm90_or_newer()) {
      create_side(&s->expert_side);
      CK(create_event_flags(&s->expert_read, cudaEventDisableTiming));
    }
    // Weights asked of L2 ahead, where the GPU's table or the options name the blocks to ask them from: an attention
    // group's input projections (ahead_blocks), a gated delta net's output projection in GGML blocks
    // (gdn_ahead_blocks), a gated delta net or attention block's input projection in GGML blocks after a MoE block
    // (mixer_ahead_blocks).
    const KernelOptions& ko = m->opt.kernels;
    if (((m->need.round_q8 && ko.ahead_blocks > 0) || (m->need.gdn_out_blocks && ko.gdn_ahead_blocks > 0) ||
         (m->need.mixer_in_blocks && m->need.moe_experts > 0 && ko.mixer_ahead_blocks > 0)) &&
        sm90_or_newer())
      create_side(&s->ahead_side);
    if (paged_gather_bytes(m, 1) > 0) {
      create_side(&s->gather_side);
      CK(create_event_flags(&s->gather_gate, cudaEventDisableTiming));
      s->pass_lane.create(kPassGatherLaneEvents, /*high_priority=*/false);
      CK(create_event_flags(&s->pass_counted, cudaEventDisableTiming));
    }
    if (!m->states.gdn.empty() && m->opt.kernels.fold_ahead) create_side(&s->fold_side);
    for (auto& e : s->ev) CK(create_event_flags(&e, cudaEventDisableTiming));
    CK(create_event_flags(&s->idle_ev, cudaEventDisableTiming));
    CK(create_event_flags(&s->ready_ev, cudaEventDisableTiming));
    if (s->arena_dev_bytes > 0) {
      // In pieces where the driver maps memory (Windows places them as allocations that small: kPiecesFloor); a
      // sequence only captured, never run, over one piece; else one allocation.
      void* p = s->capture_only ? device_alias(s->arena_dev_bytes, &s->arena_pieces)
                                : device_pieces(s->arena_dev_bytes, &s->arena_pieces);
      if (!p) {
        s->allocs.reserve(s->allocs.size() + 1);
        p = device_malloc(s->arena_dev_bytes);
        s->allocs.push_back(p);
      }
      if (!s->capture_only) CK(cudaMemsetAsync(p, 0, s->arena_dev_bytes, s->st));
      s->dev_arena = static_cast<unsigned char*>(p);
      s->dev_arena_cap = s->arena_dev_bytes;
    }
    if (s->arena_host_bytes > 0) {
      s->host_arena = static_cast<unsigned char*>(s->host_arena_alloc(s->arena_host_bytes));
      s->host_arena_cap = s->arena_host_bytes;
    }
  }
  s->params_host = s->pinned_alloc<DevParams>(1);
  s->gen_host = s->pinned_alloc<DevGen>(1);
  s->mask_host = s->pinned_alloc<uint32_t>(size_t((m->vocab + 31) / 32));
  s->drafts_host = s->pinned_alloc<int>(size_t(flyx_seq::kDraftSlots) * (FLYX_MAX_WIDE_ROWS + 1));
  s->tree_host = s->pinned_alloc<TreeRows>(size_t(flyx_seq::kDraftSlots));
  s->stop_host = s->pinned_alloc<flyx_stop_policy>(size_t(flyx_seq::kDraftSlots));
  s->tree_cal_host = s->pinned_alloc<flyx_tree_calibration>(size_t(flyx_seq::kDraftSlots));
  s->ring_host = s->pinned_alloc<flyx_round_result>(size_t(kRing));
  if (!s->dry) CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&s->ring_host_dev), s->ring_host, 0));
  s->tok_host = s->pinned_alloc<int>(size_t(prefill_rows));
  // The round buffers first in the arena, their scratch at its start (alloc_rows): their GEMMs' planes the same
  // offsets into the arena whatever the context and the prefill passes, and the same places in a 2 MiB page where the
  // arena is mapped in pieces (device_pieces: from a boundary of the granularity; device_malloc's has none).
  s->ld_proj = n.proj;
  s->ld_act = n.act;
  auto seq_bytes_alloc = [&](size_t bytes) { return static_cast<void*>(s->alloc<unsigned char>(bytes)); };
  // The mapped experts' gather rows before alloc_rows, which sizes gathered, gather_ids and gather_slot by them; none
  // where no layer gathers (avoiding hundreds of MiB of unused multi-row gather scratch that displaces resident
  // experts).  A dry sizing (seq_size) and a live build read the same reserve here, and build_sequence
  // copies the probe's rows into the live sequence, so the priced scratch is the built scratch.  The paged reserve
  // itself (max_paged_gather_rows) reads the separate class's measured rates, not the decode flags a first session
  // has not published yet; the paged_gather_bytes(m, 1) guard stays: it is the size source alloc_rows prices the
  // copies from, and the paged fits check repeats it per layer at its own pair count.
  if (s->own.gather_rows < 0) {
    int g_rows = 0;
    if (m->opt.expert_gather && paged_gather_bytes(m, 1) > 0) {
      const int planned = std::min(FLYX_MAX_ROWS, std::max(1, m->round_rows));
      g_rows = paged::max_paged_gather_rows(m, planned);
    }
    s->own.gather_rows = g_rows;
  }
  alloc_rows(m, R, false, &s->own, seq_bytes_alloc);
  s->P = s->alloc<DevParams>(1);
  s->G = s->alloc<DevGen>(1);
  s->mask_words = (m->vocab + 31) / 32;
  s->mask = s->alloc<uint32_t>(size_t(s->mask_words));
  s->reply.count = s->alloc<int>(size_t(V));
  s->reply.seen = s->alloc<int>(size_t(std::min(s->cap, V)));
  s->reply.n_seen = s->alloc<int>(1);
  s->ring_dev = s->alloc<flyx_round_result>(kRing);
  if (H > 0) s->head_h = s->alloc<float>(size_t(H));
  alloc_state(m, s);

  // Reserve the tiny (< 2 KiB) device-side hybrid records in seq_bytes whenever MoE offload is active so a later
  // prefill -> decode phase switch that lazily activates the hybrid worker pool never allocates VRAM outside seq_bytes.
  if (m->cpu_dispatch() && m->need.moe_topk > 0) {
    s->own.hybrid_visit = s->alloc<HybridVisit>(1);
    const int pairs = FLYX_MAX_ROWS * m->need.moe_topk;
    s->own.hybrid_ids = s->alloc<int>(size_t(pairs));
    s->own.hybrid_copy = s->alloc<int>(size_t(pairs));
    if (!s->dry) CK(cudaMemset(s->own.hybrid_visit, 0, sizeof(HybridVisit)));
  }
  // Charge the mapped mailbox to the host arena even if a later plan first enables CPU work.
  if (m->need.moe_topk > 0 && (m->cpu_workers() || (s->dry && m->cpu_execution && m->cpu_execution->max_k() > 0)))
    s->own.hybrid_box = allocate_hybrid_box(m, s);
  s->drafts = s->alloc<int>(size_t(m->wide_rows));
  s->P_shift = s->alloc<DevParams>(1);
  const int head_rows = std::max({FLYX_MAX_ROWS, d ? d->block : 1, ds ? ds->block : 1});
  // The rows `logits` holds of a round's head: a round's 16 (or a block drafter's rows), or a wide round's where the
  // head scores them at once (flyx_bmodel::head_once_rows).
  const int logit_rows = std::max(head_rows, m->head_once_rows);
  const int logit_cols = std::max(V, m->drafters.any() ? kDraftPickFloats : 0);
  const int chunks = (V + 4095) / 4096;
  s->argv = s->alloc<float>(size_t(head_rows) * chunks);
  s->argi = s->alloc<int>(size_t(head_rows) * chunks);
  s->top_rows = head_rows;
  s->topv = s->alloc<float>(size_t(head_rows) * kTopkParts * 16);
  s->topi = s->alloc<int>(size_t(head_rows) * kTopkParts * 16);
  // Disjoint transient session scratch carved from strata.lse (where it fits) and one shared pool:
  //   1. head / draft head: logits + cz + ci (live in *_draft, head, choose_rows, and post-round read_logits)
  //   2. QSA indexer: index_scores + index_select_scratch (live only in qsa_score_and_select)
  //   3. attention: qsa_spill + own.part (live together inside qsa_selected_attention; own.part stays outside the pool
  //      when strata.lse is present because attention_strata reads strata.lse and own.part concurrently)
  //   4. MoE gather: own.gathered (live only inside moe_layer / gathered_experts during R > 1 rounds and prompt passes:
  //      the larger of the rounds' copies and the passes' ring, paged_pass_gather_bytes)
  //   5. NVFP4 split-K TMA partial sums: own.scratch.fp4_parts (live only during a single main-stream gemm_fp4_tma
  //      launch; side_scratch clears it). Aliases cz+ci (always disjoint from logits) at 0 extra VRAM whenever
  //      cz+ci >= fp4_parts_b and MoE gather cannot overlap an NVFP4 shared expert (gather_b == 0 || !n.moe_shared_fp4);
  //      otherwise carved dedicatedly inside seq_bytes.
  auto align256 = [](size_t bytes) { return checkpoint_align(bytes); };
  const size_t fp4_parts_floats =
      (n.fp4 || n.fp4_lin) ? gemm_tuning_nvfp4_split_floats(m->opt.kernels.tuning) : 0;
  const size_t fp4_parts_b = align256(fp4_parts_floats * sizeof(float));
  const size_t logits_b = align256(size_t(logit_rows) * logit_cols * sizeof(float));
  const size_t cz_b = align256(size_t(head_rows) * V * sizeof(float));
  const size_t ci_b = align256(size_t(head_rows) * V * sizeof(int));
  // A prompt pass on the bound decode layout (seq_limits' bound_rows), as wide as the layout asks and one pass of the
  // sequence takes: its pass ring covers it too.
  s->own.bound_pass_rows = bound_pass_rows(m, s->own.bound_pass_rows, s->max_pass_rows);
  if (s->own.pass_ring_bytes < 0)
    s->own.pass_ring_bytes =
        int64_t(paged_pass_gather_bytes(m, std::max({s->pass_cap, s->rows_cap, s->own.bound_pass_rows})));
  if (!s->dry) m->pass_ring_bytes.store(uint64_t(s->own.pass_ring_bytes), std::memory_order_relaxed);
  const size_t pass_ring_b = size_t(s->own.pass_ring_bytes);
  if (pass_ring_b > 0) s->pass_count_host = s->pinned_alloc<int>(1);
  // Its workspace is carved here, beside everything a pass reads (PagedPassScope's own_ws_), and where the pass is
  // wider than the shared prefill buffers (pass_cap) its row buffers too, laid out as a temporary plan's of one pass
  // (with the pass rings max_pass_rows counts on): nothing is mapped for either, and the sequence's bytes count both.
  if (s->own.bound_pass_rows > 0) {
    s->own.bound_ws_bytes = align256(prefill_pass_workspace_bytes(m, s->own.bound_pass_rows));
    s->own.bound_ws = s->alloc<uint8_t>(s->own.bound_ws_bytes);
    if (s->own.bound_pass_rows > s->pass_cap) {
      LayerMajor one_pass;
      one_pass.pass_rings = true;
      s->bound_bufs_bytes = prefill_carried_bytes(m, s->own.bound_pass_rows, one_pass, nullptr);
      uint8_t* const base = s->alloc<uint8_t>(s->bound_bufs_bytes);
      size_t off = 0;
      carve_prefill(m, s->own.bound_pass_rows, &one_pass, &s->bound_bufs, [&](size_t bytes) {
        void* q = bytes ? base + off : nullptr;
        off += align256(bytes);
        return q;
      });
    }
  }
  if (!s->dry && s->own.bound_pass_rows > 0) {  // a session's room (not seq_size's quote, nor a scratch sequence)
    m->bound_ws_bytes.store(s->own.bound_ws_bytes, std::memory_order_relaxed);
    m->bound_bufs_bytes.store(s->bound_bufs_bytes, std::memory_order_relaxed);
    m->bound_pass_rows.store(s->own.bound_pass_rows, std::memory_order_relaxed);
  }
  const size_t gather_b = align256(std::max(s->own.gather_buf_bytes, pass_ring_b));
  const bool fp4_shares_cz = fp4_parts_floats > 0 && (gather_b == 0 || !n.moe_shared_fp4);
  const size_t head_tail_b = std::max(cz_b + ci_b, fp4_shares_cz ? fp4_parts_b : size_t(0));
  const size_t head_b = logits_b + head_tail_b;

  const size_t idx_scores_b = align256(s->index_scores_bytes);
  const size_t idx_scratch_b = align256(s->index_select_scratch_bytes);
  const size_t idx_b = idx_scores_b + idx_scratch_b;

  const size_t spill_kv_b = align256(s->qsa_spill_kv_bytes);
  const size_t spill_sc_b = align256(s->qsa_spill_scale_bytes);
  const size_t spill_b = 2 * spill_kv_b + 2 * spill_sc_b;
  const size_t part_b = align256(s->own.part_floats * sizeof(float));

  unsigned char* lse_base = reinterpret_cast<unsigned char*>(s->strata.lse);
  const size_t lse_b = lse_base ? s->strata_lse_bytes : 0;
  if (lse_base && s->own.part_floats) s->own.part = s->alloc<float>(s->own.part_floats);

  const bool head_all_lse = lse_base && lse_b >= head_b;
  const bool head_czci_lse = !head_all_lse && lse_base && lse_b >= head_tail_b;
  const bool head_logits_lse = !head_all_lse && !head_czci_lse && lse_base && lse_b >= logits_b;
  const size_t head_pool_b = head_all_lse ? 0 : head_czci_lse ? logits_b : head_logits_lse ? head_tail_b : head_b;
  const bool idx_in_lse = idx_b > 0 && lse_base && lse_b >= idx_b;
  const bool spill_in_lse = spill_b > 0 && lse_base && lse_b >= spill_b;
  const bool gather_in_lse = gather_b > 0 && lse_base && lse_b >= gather_b;

  const size_t idx_pool_b = idx_in_lse ? 0 : idx_b;
  const size_t attn_pool_b = lse_base ? (spill_in_lse ? 0 : spill_b) : (spill_b + part_b);
  const size_t gather_pool_b = gather_in_lse ? 0 : gather_b;

  const size_t pool_no_gather = std::max({head_pool_b, idx_pool_b, attn_pool_b});
  const size_t pool_b = std::max(pool_no_gather, gather_pool_b);
  s->transient_pool_bytes = pool_no_gather;
  unsigned char* pool = pool_b ? s->alloc<unsigned char>(pool_b) : nullptr;

  if (head_all_lse) {
    s->logits = reinterpret_cast<float*>(lse_base);
    s->cz = reinterpret_cast<float*>(lse_base + logits_b);
    s->ci = reinterpret_cast<int*>(lse_base + logits_b + cz_b);
  } else if (head_czci_lse) {
    s->logits = reinterpret_cast<float*>(pool);
    s->cz = reinterpret_cast<float*>(lse_base);
    s->ci = reinterpret_cast<int*>(lse_base + cz_b);
  } else if (head_logits_lse) {
    s->logits = reinterpret_cast<float*>(lse_base);
    s->cz = reinterpret_cast<float*>(pool);
    s->ci = reinterpret_cast<int*>(pool + cz_b);
  } else {
    s->logits = reinterpret_cast<float*>(pool);
    s->cz = reinterpret_cast<float*>(pool + logits_b);
    s->ci = reinterpret_cast<int*>(pool + logits_b + cz_b);
  }
  if (fp4_parts_floats > 0) {
    s->own.scratch.fp4_parts_cap = fp4_parts_floats;
    s->own.scratch.fp4_parts = fp4_shares_cz ? s->cz : s->alloc<float>(fp4_parts_floats);
  }
  if (idx_b > 0) {
    unsigned char* base = idx_in_lse ? lse_base : pool;
    if (idx_scores_b) s->index_scores = reinterpret_cast<float*>(base);
    if (idx_scratch_b) s->index_select_scratch = base + idx_scores_b;
  }
  if (spill_b > 0) {
    unsigned char* base = spill_in_lse ? lse_base : pool;
    s->qsa_spill.k = base;
    s->qsa_spill.v = base + spill_kv_b;
    if (spill_sc_b) {
      s->qsa_spill.ks = reinterpret_cast<float*>(base + 2 * spill_kv_b);
      s->qsa_spill.vs = reinterpret_cast<float*>(base + 2 * spill_kv_b + spill_sc_b);
    }
    for (int qi : s->qsa_layers) {
      s->kv[size_t(qi)].qsa.spill = s->qsa_spill;
      s->kv[size_t(qi)].qsa.spill.fmt = s->kv[size_t(qi)].fmt;
    }
  }
  if (!lse_base && part_b > 0) s->own.part = reinterpret_cast<float*>(pool + spill_b);
  if (gather_b > 0) s->own.gathered = gather_in_lse ? lse_base : pool;
  s->pass_gathered_bytes = pass_ring_b > 0 ? gather_b : 0;
  auto floats = [s](size_t count) { return s->alloc<float>(count); };
  BlockDrafterScratch& blk = s->drafter.block;
  if (d) {
    const int B = std::max(d->block, FLYX_MAX_ROWS), DH = d->hidden;  // a wide block's rows
    s->ld_feats = n.feats;
    s->dtok = s->alloc<int>(B);
    s->cand = s->alloc<int>(size_t(B) * d->sel_topk);
    s->unary = s->alloc<float>(size_t(B) * d->sel_topk);
    s->hid = s->alloc<float>(size_t(B) * d->sel_rank);
    // The selector walk's table of scores (selector_walk's pairs), where the GPU's own table names it.
    if (!d->dspine && d->selector() && m->opt.kernels.selector_pairs && walk_pair_floats(d->sel_topk) > 0)
      s->walk_pairs = floats(walk_pair_floats(d->sel_topk));
    blk.dflash.alloc(*d, size_t(B), floats);
    s->ld_ckv = n.ckv;
    if (m->kept_tap_rows > 0)
      s->kept_taps.taps = s->alloc<float>(size_t(m->kept_tap_rows) * size_t(d->n_taps) * size_t(d->target_hidden));
    if (const DSpineBridge& br = d->dspine) {
      const size_t n_rows = size_t(d->block), c = size_t(d->sel_topk), C = size_t(br.code), Rk = size_t(br.rank);
      const size_t cands = (n_rows - 1) * c, senders = 1 + (n_rows - 2) * c;
      DSpineRows& dsp = blk.dspine;
      dsp.codes = s->alloc<float>(std::max(n_rows, senders) * C);
      dsp.gates = s->alloc<float>(std::max(n_rows * 3 * Rk, senders * 2 * Rk));
      dsp.msg = s->alloc<float>(n_rows * Rk);
      dsp.rms = s->alloc<float>(n_rows);
      dsp.before = s->alloc<float>(n_rows * size_t(DH));
      dsp.g = s->alloc<float>(n_rows * Rk);
      dsp.heads = s->alloc<float>(cands * size_t(DH));
      dsp.tg = s->alloc<float>(cands * Rk);
      dsp.base = s->alloc<float>(cands);
      dsp.pick = s->alloc<int>(senders);
    }
  }
  if (ds) {
    const int B = ds->block, DH = ds->hidden, Rk = ds->markov_rank;
    s->ld_feats = n.feats;
    s->ld_ckv = n.ckv;
    if (!s->dtok) s->dtok = s->alloc<int>(B);
    DSparkRows& dk = blk.dspark;
    dk.x = s->alloc<float>(size_t(B) * DH);
    dk.h = s->alloc<float>(size_t(B) * DH);
    dk.ld_proj = std::max((ds->nh + 2 * ds->nkv) * ds->hd, 2 * ds->inter);
    dk.ld_act = std::max(ds->nh * ds->hd, ds->inter);
    dk.proj = s->alloc<float>(size_t(B) * dk.ld_proj);
    dk.act = s->alloc<float>(size_t(B) * dk.ld_act);
    dk.q = s->alloc<float>(size_t(B) * ds->nh * ds->hd);
    dk.hn = s->alloc<float>(size_t(B) * DH);
    dk.state = s->alloc<float>(size_t(Rk));
    dk.joint = s->alloc<float>(size_t(2 * Rk + 2 * DH));
    dk.jout = s->alloc<float>(size_t(3 * Rk));
    dk.markov = s->alloc<float>(size_t(Rk));
    dk.bias = s->alloc<float>(size_t(V));
    dk.prev = s->alloc<int>(1);
  }
  // Drafts by position: the test oracle's and the given drafts of a round
  // (gen.drafts), which a model with no drafter takes too. Mapped host memory:
  // only read when a round carries given drafts or the test oracle.
  s->oracle_cap = s->cap;
  int* oracle_host = s->host_alloc<int>(s->cap);
  if (!s->dry && oracle_host)
    CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&s->oracle), oracle_host, 0));
  else
    s->oracle = oracle_host;
  StepDrafterScratch& step = s->drafter.step;
  if (m->drafters.has(DrafterKind::kEagle4)) {
    s->ld_feats = n.feats;
    const auto& e = block<Eagle4Block>(m, m->drafters.block_of(DrafterKind::kEagle4));
    step.ez = s->alloc<float>(size_t(kEagleBeamMax) * e.cand_rank);
    step.etree = s->alloc<EagleTree>(1);
    step.egnode = s->alloc<float>(size_t(kEagleSlots) * H);
    step.ehbuf = s->alloc<float>(size_t(kEagleBeamMax) * H);
    const size_t cands = size_t(kEagleBeamMax) * std::max(kEagleBeamMax, ops::kMtpCands);  // eagle4_tree_cands
    step.ecand = s->alloc<int>(cands);
    step.eval = s->alloc<float>(cands);
    step.eprob = s->alloc<float>(size_t(kEagleBeamMax));
  }
  if (m->drafters.has_paradigm(DrafterParadigm::kStep)) {  // MTP's step loop, which every step drafter runs
    step.mg = s->alloc<float>(std::max(H, m->states.ring_width));
    step.mtok = s->alloc<int>(FLYX_MAX_ROWS + 1);
    step.mcand = s->alloc<int>(ops::kMtpCands);
    step.mval = s->alloc<float>(ops::kMtpCands);
  }
  // Tree rounds and relaxed acceptance (runner.cpp), last: the buffers above keep the addresses they have without them.
  s->tree = s->alloc<TreeRows>(1);
  s->tree_kv = s->alloc<KvRows>(std::max<size_t>(m->states.kv.size(), 1));
  s->accept_stats = s->alloc<float>(3 * size_t(R));  // a wide round's every row (its choice 16 rows at a time)
  if (R > FLYX_MAX_ROWS) s->child_z = s->alloc<float>(FLYX_MAX_WIDE_ROWS);
  s->draft_prob = s->alloc<float>(FLYX_MAX_ROWS);
  s->draft_margin = s->alloc<float>(FLYX_MAX_ROWS);
  s->stop_dev = s->alloc<flyx_stop_policy>(1);
  s->stop_state = s->alloc<DevStopState>(1);
  s->tree_cal_dev = s->alloc<flyx_tree_calibration>(1);
  if (!s->dry) set_params(s, 0, 0, 0);  // the device arena is already zeroed on s->st
}

void seq_free(flyx_seq* s) {
  // qsa_stats=1: each QSA layer's cache, what it found, fetched and copied to host memory over the session.
  // qsa_trace=N: its last N tiles' selections, qsa-trace-kvK.bin in the working directory (int32: keep, group, tiles,
  // the first tile's index; then a tile's position and its first row's keep groups, in the order they ran).
  // The QSA caches' reuse counts are collected with a copy the device can refuse, and the error is let go as every
  // other here is: seq_free is called from destructors (Session's), where an exception ends the process.  WDDM refused
  // that copy for memory as Qwen4-35B's first request freed the 1M-context session held at load for it, while another
  // process had held most of the machine's free memory pinned, and the server exited (0xC0000409).
  if (s && s->m && !s->dry && s->st && !s->qsa_layers.empty()) {
    try {
      s->qsa_collect();
    } catch (const std::exception& e) {
      // A non-sticky error CK left as the runtime's last error (it clears out of memory itself); the session's last
      // reuse counts are not added.
      (void)cudaGetLastError();
      if (s->m->verbose)
        std::fprintf(stderr, "flyx-cuda: a session freed without its QSA caches' last reuse counts (%s)\n", e.what());
    }
  }
  if (s && s->m && (s->m->opt.qsa_stats || s->m->opt.qsa_trace > 0) && !s->dry && s->st && !s->qsa_layers.empty()) {
    cudaStreamSynchronize(s->st);
    for (int idx : s->qsa_layers) {
      const QsaCache& c = s->kv[size_t(idx)].qsa;
      QsaCtl ctl{};
      if (cudaMemcpy(&ctl, c.ctl, sizeof ctl, cudaMemcpyDeviceToHost) != cudaSuccess) break;
      const double group_mib = double(c.group) * c.row * 2 / 1048576.0;  // a group's K and V
      if (s->m->opt.qsa_stats)
        std::fprintf(stderr, "flyx-cuda: qsa cache kv %d: %d slots of %d, window %d (a round), tail %d; %d tiles: %llu "
                             "groups found, %llu missed (%llu of them into spill; %.1f MiB), %llu positions to host "
                             "memory (%.1f MiB); rounds: %llu tiles, %llu missed (%llu into spill), %.3f MiB a round\n",
                     idx, c.slots, c.group, c.host_store ? c.exact_window : c.ring_window(1), c.tail, ctl.now, ctl.hits,
                     ctl.missed, ctl.overflow,
                     double(ctl.missed) * group_mib, ctl.flushed, double(ctl.flushed) * c.row * 2 / 1048576.0,
                     ctl.round_tiles, ctl.round_missed, ctl.round_overflow,
                     ctl.round_tiles ? double(ctl.round_missed) * group_mib / double(ctl.round_tiles) : 0.0);
      if (!c.trace) continue;
      const int tiles = ctl.now, kept = std::min(tiles, c.trace_cap), first = tiles - kept;
      std::vector<int> rows(size_t(c.trace_cap) * (c.keep + 1));
      if (cudaMemcpy(rows.data(), c.trace, rows.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) break;
      const std::string name = "qsa-trace-kv" + std::to_string(idx) + ".bin";
      if (FILE* f = std::fopen(name.c_str(), "wb")) {
        const int head[4] = {c.keep, c.group, kept, first};
        std::fwrite(head, sizeof head, 1, f);
        for (int i = first; i < tiles; ++i)
          std::fwrite(rows.data() + size_t(i % c.trace_cap) * (c.keep + 1), sizeof(int), size_t(c.keep + 1), f);
        std::fclose(f);
      }
    }
    if (s->m->opt.qsa_stats && s->qsa_staged_passes)
      std::fprintf(stderr, "flyx-cuda: qsa stage: %llu layer passes, %.1f MiB staged (%d slots, %.1f MiB cap)\n",
                   s->qsa_staged_passes, double(s->qsa_staged_bytes) / 1048576.0, s->m->qsa_stage_slots,
                   double(s->m->qsa_stage_cap_bytes) / 1048576.0);
  }
  // -v: what its rounds ran from (a run's rounds without a graph: the sum of these lines).
  if (s && s->m && s->m->verbose && s->m->allows_graphs() &&
      (s->graph_stats.from_graph || s->graph_stats.without_graph))
    std::fprintf(stderr, "flyx-cuda: a session's rounds: %llu from a graph, %llu without; %llu graphs made, %.2f MiB "
                         "held of its room's %.2f\n", (unsigned long long)s->graph_stats.from_graph,
                 (unsigned long long)s->graph_stats.without_graph, (unsigned long long)s->graph_stats.captured,
                 double(s->graph_held) / 1048576.0, graph_room(*s).total() / 1048576.0);
  // The graphs of batch rounds it ran in hold its buffers: they go first, once the batch's stream is done.  The wait
  // for the batch's seq_sides is here too, under the batch's mutex (drain_seq_sides) and not under prefill_mu: a
  // round takes graph_mu under the batch's mutex (target_class, make_batch_room), and seq_size's count of the round
  // graphs takes prefill_mu under graph_mu.  What the wait throws is rethrown where the session's pages are retired
  // below, and let go where the session has none to retire.
  std::exception_ptr sides_failed;
  if (s && s->m && s->m->batch) {
    BatchRounds& B = *s->m->batch;
    std::lock_guard<std::mutex> lock(B.mu);
    if (B.last_lead == s) B.last_lead = nullptr;  // (its logits held the last batch round's rows)
    bool synced = false;
    for (auto it = B.graphs.begin(); it != B.graphs.end();) {
      bool uses = false;
      for (int i = 0; i < it->first.n; ++i)
        if (it->first.seqs[i].seq == uintptr_t(s)) {
          uses = true;
          break;
        }
      it = uses ? drop_batch_graph(B, it, &synced, true) : std::next(it);  // the others' shares back
    }
    for (auto it = B.hits.begin(); it != B.hits.end();) {
      bool uses = false;
      for (int i = 0; i < it->first.n; ++i)
        if (it->first.seqs[i].seq == uintptr_t(s)) {
          uses = true;
          break;
        }
      it = uses ? B.hits.erase(it) : std::next(it);
    }
    try {
      B.drain_seq_sides();
    } catch (const std::exception&) {
      (void)cudaGetLastError();  // what CK left as the runtime's last error, as for the QSA caches above
      sides_failed = std::current_exception();
    }
  }
  if (s && s->m && !s->capture_only) {
    flyx_bmodel* const bm = s->m;
    std::lock_guard plock(bm->prefill_mu);
    {
      std::lock_guard<std::mutex> slock(bm->active_seqs_mu);
      auto& v = bm->active_seqs;
      v.erase(std::remove(v.begin(), v.end(), s), v.end());
    }
    if (bm->paged && (s->session_id || !s->demand_bufs.empty())) {
      try {
        if (sides_failed) std::rethrow_exception(sides_failed);
        for (cudaStream_t st : {s->st, s->stage_lane.stream(), s->side.st, s->expert_side.st, s->ahead_side.st,
                                s->gather_side.st, s->qsa_side.st, s->qsa_lane.stream(), s->pass_lane.stream(),
                                s->ple_prefetch.side()})
          if (st) CK(cudaStreamSynchronize(st));
        if (bm->paged->direct_seq() == s) bm->paged->release_direct_kv_holds();
        if (s->session_id) bm->paged->detach_session(s->session_id);
      } catch (const std::exception& e) {
        if (bm->verbose) std::fprintf(stderr, "flyx-cuda: retiring session pages: %s\n", e.what());
      }
    }
  }
  auto* m = s && !s->capture_only ? s->m : nullptr;
  if (m && m->cpu_execution) detach_cpu_session(m, s);
  if (m) paged::leave_expert_cache(m, s->st);
  delete s;
}

void ensure_seq_hybrid_box(flyx_bmodel* m, flyx_seq* s) {
  if (!m || !s || s->dry || s->own.hybrid_box || !m->cpu_workers() || m->need.moe_topk <= 0) return;
  // build_seq charged the device records even if the first CPU work arrived on a later plan.
  if (!s->own.hybrid_visit || !s->own.hybrid_ids || !s->own.hybrid_copy)
    throw std::logic_error("missing per-session CPU work buffers");
  auto* box = allocate_hybrid_box(m, s);
  m->cpu_workers()->add(box);
  s->own.hybrid_box = box;
}

void* ensure_capture_scratch(flyx_seq* s, size_t bytes) {
  if (!s || bytes == 0) return nullptr;
  if (s->capture_buf && s->capture_buf_bytes >= bytes) return s->capture_buf;
  if (s->capture_buf) {
    CK(cudaStreamSynchronize(s->st));
    cudaFree(s->capture_buf);
    s->capture_buf = nullptr;
    s->capture_buf_bytes = 0;
  }
  void* p = device_malloc(bytes);
  s->capture_buf = p;
  s->capture_buf_bytes = bytes;
  return p;
}

void free_capture_scratch(flyx_seq* s) {
  if (!s || !s->capture_buf) return;
  cudaStreamSynchronize(s->st);
  cudaFree(s->capture_buf);
  s->capture_buf = nullptr;
  s->capture_buf_bytes = 0;
}

void ensure_logprobs_scratch(flyx_seq* s) {
  if (!s || s->dry || s->lp_row_dev) return;
  const size_t row_bytes = size_t(FLYX_MAX_WIDE_ROWS) * sizeof(flyx_token_logprob);
  const size_t ring_bytes = size_t(kRing) * row_bytes;
  void* row_dev = device_malloc(row_bytes);
  void* ring_dev = nullptr;
  void* ring_host = nullptr;
  void* ring_host_dev = nullptr;
  try {
    ring_dev = device_malloc(ring_bytes);
    CK(host_alloc_mapped(&ring_host, ring_bytes));
    CK(host_device_pointer(&ring_host_dev, ring_host));
    std::memset(ring_host, 0, ring_bytes);
  } catch (...) {
    if (ring_host) cudaFreeHost(ring_host);
    if (ring_dev) cudaFree(ring_dev);
    cudaFree(row_dev);
    throw;
  }
  s->lp_row_dev = static_cast<flyx_token_logprob*>(row_dev);
  s->lp_ring_dev = static_cast<flyx_token_logprob*>(ring_dev);
  s->lp_ring_host = static_cast<flyx_token_logprob*>(ring_host);
  s->lp_ring_host_dev = static_cast<flyx_token_logprob*>(ring_host_dev);
}

void ensure_score_scratch(flyx_seq* s, size_t rows) {
  if (!s || s->dry || rows == 0) return;
  if (s->score_cap_rows >= rows && s->score_targets_dev && s->score_out_dev) return;
  if (s->score_targets_dev || s->score_out_dev) {
    CK(cudaStreamSynchronize(s->st));
    if (s->score_targets_dev) {
      cudaFree(s->score_targets_dev);
      s->score_targets_dev = nullptr;
    }
    if (s->score_out_dev) {
      cudaFree(s->score_out_dev);
      s->score_out_dev = nullptr;
    }
    s->score_cap_rows = 0;
  }
  void* t_dev = device_malloc(size_mul(rows, sizeof(int32_t)));
  void* o_dev = nullptr;
  try {
    o_dev = device_malloc(size_mul(rows, sizeof(flyx_token_logprob)));
  } catch (...) {
    cudaFree(t_dev);
    throw;
  }
  s->score_targets_dev = static_cast<int32_t*>(t_dev);
  s->score_out_dev = static_cast<flyx_token_logprob*>(o_dev);
  s->score_cap_rows = rows;
}

void free_score_scratch(flyx_seq* s) noexcept {
  if (!s || (!s->score_targets_dev && !s->score_out_dev)) return;
  cudaStreamSynchronize(s->st);
  if (s->score_targets_dev) {
    cudaFree(s->score_targets_dev);
    s->score_targets_dev = nullptr;
  }
  if (s->score_out_dev) {
    cudaFree(s->score_out_dev);
    s->score_out_dev = nullptr;
  }
  s->score_cap_rows = 0;
}

void alloc_batch(flyx_bmodel* m) {
  auto B = std::make_unique<BatchRounds>();
  auto alloc = [&](size_t bytes) {
    unsigned char* p = m->alloc<unsigned char>(bytes);
    CK(cudaMemset(p, 0, bytes));
    return static_cast<void*>(p);
  };
  const DFlashBlock* d = nullptr;
  for (const Block& blk : m->blocks)
    if (const auto* df = std::get_if<DFlashBlock>(&blk)) {
      d = df;
      break;
    }
  if (d && d->groups()) {  // DSpine's and a block without convolutions draft a sequence at a time
    auto af = [&](size_t count) { return static_cast<float*>(alloc(count * sizeof(float))); };
    B->dflash.dtok = static_cast<int*>(alloc(size_t(FLYX_MAX_ROWS) * sizeof(int)));
    B->dflash.alloc(*d, size_t(FLYX_MAX_ROWS), af);
    B->dflash.cand = static_cast<int*>(alloc(size_t(FLYX_MAX_ROWS) * d->sel_topk * sizeof(int)));
    B->dflash.unary = af(size_t(FLYX_MAX_ROWS) * d->sel_topk);
    B->dflash.hid = af(size_t(FLYX_MAX_ROWS) * d->sel_rank);
  }
  B->stack = shared_stack(m);
  // A stack of relative-position attention: the tables its sequences' kernels find their rows' sequence in
  // (regions/batch_rel.cpp seq_tables), a table a ShortConv state, which holds the K/V cache of the one attention
  // block whose visit the state is (rel_model).
  if (B->stack == &kRelStack) {
    // The rounds' rows lie in their lead sequence's buffers and logits: FLYX_MAX_ROWS in all.
    B->seq_entries = m->states.sconv.size() * size_t(FLYX_MAX_ROWS);
    B->seq_dev = m->alloc<RelSeq>(B->seq_entries);
    B->seq_host = m->host_pinned<RelSeq>(B->seq_entries * BatchRounds::kSeqSlots);
    for (cudaEvent_t& e : B->seq_ev) CK(create_event_flags(&e, cudaEventDisableTiming));
    // DSpark beside that stack, whose rounds' drafting sequences draft as one group (regions/batch_rel.cpp
    // rel_draft): the block rows of a round's drafting sequences, and a row a sequence.
    for (const Block& blk : m->blocks)
      if (const auto* ds = std::get_if<DSparkBlock>(&blk)) {
        BatchDSpark& d = B->dspark;
        const size_t S = size_t(FLYX_MAX_ROWS / 2), R = size_t(FLYX_MAX_ROWS);
        const size_t Rk = size_t(ds->markov_rank), DH = size_t(ds->hidden);
        auto af = [&](size_t count) { return static_cast<float*>(alloc(count * sizeof(float))); };
        d.ld_proj = std::max((ds->nh + 2 * ds->nkv) * ds->hd, 2 * ds->inter);
        d.ld_act = std::max(ds->nh * ds->hd, ds->inter);
        d.x = af(R * DH);
        d.h = af(R * DH);
        d.proj = af(R * size_t(d.ld_proj));
        d.act = af(R * size_t(d.ld_act));
        d.q = af(R * size_t(ds->nh) * ds->hd);
        d.hn = af(R * DH);
        d.part = af(attention_partial_floats(FLYX_MAX_ROWS, ds->nh, ds->hd, std::min(kRoundSplits, kAttnCoresSplits)));
        d.tok = static_cast<int*>(alloc(S * sizeof(int)));
        d.emb = af(S * size_t(block<EmbedBlock>(m, ds->embed).hidden));
        d.prev = static_cast<int*>(alloc(S * sizeof(int)));
        d.state = af(S * Rk);
        d.joint = af(S * (2 * Rk + 2 * DH));
        d.jout = af(S * 3 * Rk);
        d.markov = af(S * Rk);
        d.bias = af(S * size_t(kDraftCandCap));
        d.w1 = af(S * Rk);
        break;
      }
  }
  CK(create_stream_flags(&B->st, cudaStreamNonBlocking));
  create_side(&B->side, m->opt.side_ahead);
  CK(create_event_flags(&B->done, cudaEventDisableTiming));
  m->batch = std::move(B);
}

}  // namespace flyx::cuda
