// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Attention layers: K/V on the device, in host windows or a Strata copy, and the QSA and DSA indexers.
#include <algorithm>
#include <cmath>
#include <utility>

#include "backends/cuda/kernels/attention_prefill.h"
#include "backends/cuda/regions/layer_parts.h"

namespace flyx::cuda {

SparseIndex sparse_index(const AttnBlock& a, const int32_t* pos_3d, const float* index_proj,
                         const float* proj, int ld_proj) {
  SparseIndex ix{a.index_dim,
                 a.index_heads,
                 a.group,
                 a.budget / a.group,
                 a.rot,
                 a.theta,
                 a.mrope(pos_3d),
                 a.index_q_norm.w,
                 a.index_k_norm.w,
                 a.index_q_norm.eps,
                 a.index_q_norm.offset};
  if (a.index_mode != FLYX_INDEX_DSA) return ix;
  ix.mode = FLYX_INDEX_DSA;
  ix.kn = a.ik_norm.w;
  ix.kb = a.ik_norm.b;
  ix.k_eps = a.ik_norm.eps;
  ix.key_bits = a.key_bits;
  ix.w_scale = float(1.0 / std::sqrt(double(a.index_dim) * double(a.index_heads)));
  if (index_proj) {
    ix.w = index_proj + size_t(a.index_heads) * a.index_dim;
    ix.ldw = (a.index_heads + 1) * a.index_dim;
    ix.key = proj + (a.n_in() - a.dsa_key);
    ix.ldk = ld_proj;
  }
  return ix;
}

void dsa_inputs(const RowView& rv, const AttnBlock& a, const float* x, int R) {
  const Launch& L = rv.L;
  const int H = a.hidden, Q = a.index_heads, width = (Q + 1) * a.index_dim;
  const float* xn = x;
  if (!a.body_only) {
    rmsnorm(x, H, a.norm.w, a.norm.offset, a.norm.eps, rv.b.h, H, R, H, L.st);
    xn = rv.b.h;
  }
  layernorm(xn, H, a.iq_norm.w, a.iq_norm.b, a.iq_norm.eps, rv.b.act, H, R, H, L.st, &L);
  gemm(rv.b.act, H, a.index_in, Q * a.index_dim, H, rv.b.index_proj, width, R, false, L);
  gemm(xn, H, a.index_w, Q, H, rv.b.index_proj + size_t(Q) * a.index_dim, width, R, false, L);
}

namespace {

// A prefill's attention over a cache whose keys go past its stagings: the device part's whole 64s
// where they are, then a window of the stagings' positions at a time, each copied to a staging (ahead, beside the
// layers and the windows before it), the rows' softmax state carried between them.  The bits of one pass.
void attn_windows(const Pass& ps, const AttnBlock& a, const KvBuf& kb, int windows, const float* q, float* out,
                  int ld_out, FlashForms forms) {
  const RowView& rv = ps.v;
  auto* s = ps.s;
  const int R = ps.rows, nh = a.nh, nkv = a.nkv, hd = a.hd;
  const float scale = a.scale;
  const float* gate = a.gate ? rv.b.proj + a.gate_off() : nullptr;
  // A pass of a round's rows or fewer (pageable caches only: windows() gives the others none) takes a round's
  // kernels, as it does without windows; attention=split has no windows at all (alloc_state).
  if (R <= FLYX_MAX_ROWS) {
    if (!rv.b.split_state) throw std::logic_error("cuda: prefill split window state buffer missing");
    // Two buffers of the rows' state, read and written in turn: a launch reads what the one before left
    // (SplitWindow::carry) while another of its blocks writes what the next will read.
    float* const planes[2] = {rv.b.split_state, rv.b.split_state + size_t(R) * s->m->need.split_state};
    SplitWindow sw;
    int launches = 0;
    run_kv_windows(ps, kb, windows, sw, [&](const KvRef& kv, SplitWindow& w) {
      w.state = planes[launches & 1];
      w.carry = planes[(launches + 1) & 1];
      attention_split(q, kv, nh, nkv, hd, R, true, 0, scale, s->P, gate, rv.ld_proj, out, ld_out, rv.b.part,
                      kPrefillSplits, rv.L, 0, 0, nullptr, w, a.sinks);
      ++launches;
    });
    return;
  }
  if (!rv.b.attn_state) throw std::logic_error("cuda: prefill window state buffer missing");
  FlashWindow w;
  w.state = rv.b.attn_state;
  w.sinks = a.sinks;
  run_kv_windows(ps, kb, windows, w, [&](const KvRef& kv, const FlashWindow& fw) {
    if (!attention_flash(q, kv, nh, nkv, hd, R, scale, s->P, gate, rv.ld_proj, out, ld_out, rv.L, 0, fw, forms))
      throw std::logic_error("cuda: windows of keys on a head dim the tensor-core prefill does not take");
  });
}

// A wide round's 16 rows at a time over a copy in host memory of one chunk (flyx_seq::copy_chunks for all of the
// round's rows): the first 16 wait for it and copy the positions written since, the last give its buffer back, the
// others read it as it is.  The same chunk, splits and keys every time: the bits of one copied for each.
StrataChunks wide_strip(const StrataChunks& all, bool first, bool last) {
  StrataChunks c = all;
  if (!first) c.before = [](int) {};
  if (!last) c.after = [](int) {};
  return c;
}

}  // namespace

void strata_round_attention(const Pass& ps, const KvBuf& kb, int nh, int nkv, int hd, float scale, const float* q,
                            const float* gate, int ld_gate, float* out, float* part, const Launch& L,
                            const RelAttnBlock* rel_blk) {
  auto* s = ps.s;
  const int R = ps.rows, q_dim = nh * hd;
  cudaStream_t st = L.st;
  s->check_strata_rows(R);
  // A copy in host memory, in a round that reads only the copy: its chunks through the copy ring.
  const bool chunked = ps.reads_copy_only(kb) && kb.copy_hosted;
  StrataChunks chunks;
  const int from = ps.strata == kStrataBoth ? s->strata_from : 0;
  auto prep_rel = [&](int a0, int k) -> RelStrata {
    if (!rel_blk) return {};
    const RowView& rv = ps.v;
    const size_t rq_row = size_t(nh) * rel_blk->d_rel;
    rel_bias_table(rv.b.rel_q + size_t(a0) * rq_row, rel_blk->rel_bias, nh, rel_blk->d_rel, rel_blk->rel_extent, k,
                   rv.b.rel_btab, st);
    return {rv.b.rel_btab, rel_blk->rel_extent, rv.b.sink + size_t(a0) * nh, nh};
  };
  if (R <= FLYX_MAX_ROWS) {
    const RelStrata rel = prep_rel(0, R);
    if (chunked) s->copy_chunks(kb, s->P, R, st, &chunks);
    attention_strata(q, kb.ref(), s->strata, nh, nkv, hd, R, scale, s->P, gate, ld_gate, out, q_dim, part, kRoundSplits,
                     L, from, nullptr, nullptr, rel, chunked ? &chunks : nullptr);
  } else {  // a wide round (generic: float32 out): 16 rows at a time, each as a round's rows at its own position
    const size_t q_row = size_t(q_dim);
    const bool once = chunked && s->copy_plan.n == 1;
    if (once) s->copy_chunks(kb, s->P, R, st, &chunks);
    for (int a0 = 0; a0 < R; a0 += FLYX_MAX_ROWS) {
      const int k = std::min(FLYX_MAX_ROWS, R - a0);
      shift_params(s->P, s->P_shift, a0, st);
      const RelStrata rel = prep_rel(a0, k);
      StrataChunks strip;
      if (once) strip = wide_strip(chunks, a0 == 0, a0 + k >= R);
      else if (chunked) s->copy_chunks(kb, s->P_shift, k, st, &strip);
      attention_strata(q + a0 * q_row, kb.ref(), s->strata, nh, nkv, hd, k, scale, s->P_shift,
                       gate ? gate + size_t(a0) * ld_gate : nullptr, ld_gate, out ? out + a0 * q_row : nullptr, q_dim,
                       part, kRoundSplits, L, from, nullptr, s->P, rel, chunked ? &strip : nullptr);
    }
  }
}

bool stage_strata(const Pass& ps, const KvBuf& kb, int nkv, KvRef& kv, bool partial_tiles) {
  const RowView& rv = ps.v;
  const int R = ps.rows, pos = ps.s->position;
  if (ps.round || !rv.b.act || !kb.kq || kb.kq != kb.kq_host || kb.ring ||
      (!partial_tiles && (R < 16 || (R & 15) || (pos & 15))))
    return false;
  const int lead = pos & 15, tiles = (lead + R + 15) / 16;
  const size_t tile = size_t(16) * nkv * kb.words;
  const size_t grids = size_t(lead + R) * nkv, words = size_t(tiles) * tile;
  const size_t bytes = 2 * words * sizeof(uint32_t) + (kb.copy_hosted ? 2 * grids * sizeof(__half2) : 0);
  if (bytes > size_t(R) * rv.ld_act * sizeof(float)) return false;

  kv.kq = reinterpret_cast<uint32_t*>(rv.b.act);
  kv.vq = kv.kq + words;
  if (kb.copy_hosted) {
    kv.kqs = reinterpret_cast<__half2*>(kv.vq + words);
    kv.vqs = kv.kqs + grids;
  } else {  // The grids already live on the device.
    kv.kqs = kb.kqs + size_t(pos - lead) * nkv;
    kv.vqs = kb.vqs + size_t(pos - lead) * nkv;
  }
  const size_t woff = strata_words_at(pos, 0, nkv, kb.words);
  const auto from_host = [&](int t) {
    const size_t at = size_t(t) * tile;
    CK(cudaMemcpyAsync(kv.kq + at, kb.kq + woff + at, tile * sizeof(uint32_t), cudaMemcpyDefault, rv.L.st));
    CK(cudaMemcpyAsync(kv.vq + at, kb.vq + woff + at, tile * sizeof(uint32_t), cudaMemcpyDefault, rv.L.st));
  };
  const bool ends_inside = ((lead + R) & 15) != 0;
  if (lead) from_host(0);
  if (ends_inside && (tiles > 1 || !lead)) from_host(tiles - 1);
  return true;
}

void flush_strata(const Pass& ps, const KvBuf& kb, int nkv, const KvRef& kv) {
  const int lead = ps.s->position & 15, tiles = (lead + ps.rows + 15) / 16;
  const size_t grids = size_t(ps.rows) * nkv, bytes = size_t(tiles) * 16 * nkv * kb.words * sizeof(uint32_t);
  const size_t woff = strata_words_at(ps.s->position, 0, nkv, kb.words);
  cudaStream_t st = ps.v.L.st;
  CK(cudaMemcpyAsync(kb.kq + woff, kv.kq, bytes, cudaMemcpyDefault, st));
  CK(cudaMemcpyAsync(kb.vq + woff, kv.vq, bytes, cudaMemcpyDefault, st));
  if (kb.copy_hosted) {  // A position's own grid: the pass's positions alone.
    const size_t goff = size_t(ps.s->position) * nkv, at = size_t(lead) * nkv;
    CK(cudaMemcpyAsync(kb.kqs + goff, kv.kqs + at, grids * sizeof(__half2), cudaMemcpyDefault, st));
    CK(cudaMemcpyAsync(kb.vqs + goff, kv.vqs + at, grids * sizeof(__half2), cudaMemcpyDefault, st));
  }
}

// A QSA layer's rows on its decode / narrow kernel (a round's, a narrow pass's and, under attention=split, those of a
// wide prompt pass that attn_layer gives the indexed path) ask for the tensor cores as a dense layer's do (rows_mma:
// rows_attention=mma; its part count, rows_attention_parts, or qsa_decode_tc_parts's default of 3); the float32
// kernel under attention=head.
int qsa_decode_tc(const Launch& L) {
  if (!opts(L).rows_mma || opts(L).attention == kAttnPerHead) return 0;
  return opts(L).rows_mma_parts ? opts(L).rows_mma_parts : -1;
}

void attn_in_project(const RowView& rv, const AttnBlock& a, int R, bool fused) {
  const int H = a.hidden, kv = a.nkv * a.hd;
  norm_project_adapted(rv, R, a.norm, a.w_in, a.n_in(), H, fused, a.lora);
  if (a.lora.in_rank <= 0) return;
  if (a.separate_gate) {
    const int out[4] = {a.nh * a.hd, a.kv_shared ? 0 : kv, a.kv_shared || a.v_from_k ? 0 : kv, a.nh * a.hd};
    lora_in_end(rv, a.lora, 4, out, rv.b.h, H, H, R, rv.L);  // q | k | v | gate
  } else {
    const int out[3] = {a.q_width(), kv, kv};  // q's covers the gate's rows (with one)
    lora_in_end(rv, a.lora, 3, out, rv.b.h, H, H, R, rv.L);
  }
}

// Rotary and the K/V append at a round's positions, q into its rows: what attn_round_seq and qsa_round_seq attend
// with.  A block reading another's K/V (kv_shared: Gemma 4's E2B / E4B) preps q alone, over what its source layer
// wrote this pass: no K/V heads and no cache to write.
static const KvBuf& attn_round_prep(const Pass& ps, const AttnBlock& a, const float* proj, int ld_proj, float* q,
                                    const Launch& L) {
  flyx_seq* s = ps.s;
  const KvBuf& kb = s->kv[size_t(a.kv)];
  const KvRef kv_write = a.kv_shared ? KvRef{} : kb.ref();
  attn_prep(proj, ld_proj, 0, a.k_off(), a.v_off(), a.q_norm.w, a.k_norm.w, a.q_norm.offset, a.q_norm.eps, a.theta,
            a.rot, a.nh, a.kv_shared ? 0 : a.nkv, a.hd, ps.rows, s->P, kPosPosition, false, q, kv_write, L.st, 0,
            nullptr, 0, a.mrope(ps.pos_3d), a.qkv_b, nullptr, a.v_eps, a.rope, &L);
  return kb;
}

// A block's rows q over a cache's low-bit copy.
static void attend_copy(const Pass& ps, const AttnBlock& a, const KvBuf& kb, const float* q, const float* gate,
                        int ld_gate, float* out, float* part, const Launch& L) {
  // the copy's attention takes none of these (alloc_state keeps such caches exact)
  if (a.sinks || a.window || a.rope)
    throw std::logic_error("cuda: the low-bit copy of an attention with sinks, a window or proportional rotary");
  strata_round_attention(ps, kb, a.nh, a.nkv, a.hd, a.scale, q, gate, ld_gate, out, part, L);
}

void attn_round_seq(const Pass& ps, const AttnBlock& a, const float* proj, int ld_proj, float* q, float* out,
                    float* part, const Launch& L, bool split_q8, float* also) {
  flyx_seq* s = ps.s;
  const int nh = a.nh, nkv = a.nkv, hd = a.hd, R = ps.rows;
  cudaStream_t st = L.st;
  const KvBuf& kb = attn_round_prep(ps, a, proj, ld_proj, q, L);
  const float* gate = a.gate ? proj + a.gate_off() : nullptr;
  if (ps.reads_cache(kb)) {
    const bool direct = s->reads_direct(kb, R, true);
    if (!direct) s->stage_before(kb, 0, R, st);
    const KvRef kv = direct ? kb.ref() : kb.staged();
    attention(q, kv, nh, nkv, hd, R, true, 0, a.scale, s->P, gate, ld_proj, out, nh * hd, part,
              round_splits(opts(L), nh, nkv, hd), L, 0, a.window, nullptr, a.sinks, FlashForms{}, split_q8, also);
    if (!direct) s->stage_after(kb, st);
  }
  if (ps.reads_copy(kb)) {
    if (split_q8 || also)
      throw std::logic_error("cuda: low-bit copy attention does not stage 8-bit inputs or write also");
    attend_copy(ps, a, kb, q, gate, ld_proj, out, part, L);
  }
}

OutRows attn_round_out_rows(const AttnBlock& a, int R, const Launch& L, bool fused, bool reads_copy) {
  if (!fused) return {};
  const int K = a.nh * a.hd;
  const bool stages = !reads_copy && can_stage_lin(a.w_out, K, R, L);
  if (!a.w_out.q8_inputs()) return {.staged = !a.lora || stages};
  const bool q8 = stages && a.hd % 32 == 0 && !lin_i8_row_f32_takes(a.w_out, K, R, L);
  return {q8, q8};
}

// The tiles a round of a sequence's rows takes for its indexer's scores and for its attention.
static QsaPassTiling round_tiling(const Pass& ps, const SparseIndex& ix) {
  const flyx_seq* s = ps.s;
  const int cap_stride = s->cap / s->m->need.index_group + 1;
  return qsa_pass_tiling(cap_stride, s->index_tile, s->index_scores_bytes, s->index_selected_cap, ix.group,
                         s->position + ps.rows, false);
}

// Whether attn_layer runs a QSA round's indexer beside q|k|v's GEMM and the rotary (qsa_round_index_beside): a
// sequence's fused round of up to 16 rows (no tree, K/V on the device) whose index_in GEMM reads rows staged in 8 bits,
// all of them in one tile of scores and of the attention (indexed_attention's launches, in two streams).
static bool qsa_index_beside(const Pass& ps, const AttnBlock& a, const Launch& L, bool fused) {
  if (!fused || !ps.round || ps.batch || tree_of(ps) || ps.rows > FLYX_MAX_ROWS || a.index_state < 0 ||
      ps.s->kv[size_t(a.kv)].qsa_host() || !a.index_in.q8_inputs() ||
      (a.index_heads + 1) * a.index_dim > kSideColumns)
    return false;
  if (!(has_side(L) && L.scratch && L.scratch->side_parts)) return false;
  const QsaPassTiling tiling = round_tiling(ps, sparse_index(a, ps.pos_3d));
  return tiling.score_tile >= ps.rows && tiling.attend_tile >= ps.rows;
}

// A QSA round's indexer on L.side's stream from the rows staged for the projections: index_in's GEMM (side_scratch:
// split sums of its own), the rows' index keys (qsa_write_index), their groups' scores and the ones each keeps into
// s->index_selected, which qsa_round_seq attends with after L.side->join.  indexed_attention's launches on the same
// inputs: the same bits.
static void qsa_round_index_beside(const Pass& ps, const AttnBlock& a, const Launch& L) {
  flyx_seq* s = ps.s;
  const int R = ps.rows, H = a.hidden, width = (a.index_heads + 1) * a.index_dim;
  const SparseIndex ix = sparse_index(a, ps.pos_3d);
  const QsaPassTiling tiling = round_tiling(ps, ix);
  const IndexCache cache = s->index_bufs.at(a.index_state).ref();
  const Scratch side_scr = side_scratch(*L.scratch);
  launch_beside(*L.side, L, &side_scr, [&](const Launch& on) {
    gemm_presplit(a.index_in, width, H, ps.v.b.index_proj, width, R, false, on);
    qsa_write_index(ix, ps.v.b.index_proj, cache, R, s->P, nullptr, on.st, &on);
    qsa_score_and_select(ix, ps.v.b.index_proj, cache, 0, R, s->index_scores, tiling.stride, s->index_selected, s->P,
                         nullptr, on.st, false, s->index_select_scratch, &on);
  });
}

bool qsa_round_seq(const Pass& ps, const AttnBlock& a, const float* proj, int ld_proj, float* index_proj, float* q,
                   float* out, float* part, const Launch& L, bool may_stage_q8, bool index_beside) {
  flyx_seq* s = ps.s;
  const int nh = a.nh, nkv = a.nkv, hd = a.hd, R = ps.rows;
  const KvBuf& kb = attn_round_prep(ps, a, proj, ld_proj, q, L);
  const SparseIndex ix = sparse_index(a, ps.pos_3d, index_proj, proj, ld_proj);
  const int splits = part ? qsa_decode_splits(ix.keep, ix.group, kQsaDecodeSplits) : 1;
  const bool stage_q8 = may_stage_q8 && splits > 1;
  const float* gate = a.gate ? proj + a.gate_off() : nullptr;
  if (index_beside) {
    join_side(*L.side, L.st);
    qsa_selected_attention(ix, s->index_selected, q, kb.ref(), nh, nkv, hd, gate, ld_proj, out, 0, R, s->P, nullptr,
                           L.st, part, kQsaDecodeSplits, false, nullptr, {}, {}, qsa_decode_tc(L), &L, stage_q8, R);
    return stage_q8;
  }
  const QsaPassTiling tiling = round_tiling(ps, ix);
  indexed_attention(ix, index_proj, s->index_bufs.at(a.index_state).ref(), s->index_scores, tiling.stride,
                    s->index_selected, q, kb.ref(), nh, nkv, hd, gate, ld_proj, out, R, s->P, nullptr, L.st,
                    tiling.score_tile, part, kQsaDecodeSplits, false, s->index_select_scratch, nullptr,
                    qsa_decode_tc(L), tiling.attend_tile, &L, stage_q8);
  return stage_q8;
}

static LastLin attn_last(const RowView& rv, const AttnBlock& a) {
  return {a.w_out, a.hidden, a.nh * a.hd, rv.b.act, a.nh * a.hd, a.lora, a.out_lora_index(), a.o_b};
}

void attn_out_project(const Pass& ps, const AttnBlock& a, int R, bool staged, bool fused) {
  const RowView& rv = ps.v;
  const Launch& L = rv.L;
  const int H = a.hidden;
  const LastLin o = attn_last(rv, a);
  if (!a.post_norm.w)  // (a bias goes onto the residual after the GEMM's sums; in a Q8_0 pass, in its epilogue)
    return last_linear(rv, o, R, staged, rv.b.x, !a.body_only, L);
  // Gemma's / Muse Glimmer's: o's output (and bias, adapter) into h, free here, normed and added to x
  if (a.body_only) throw std::logic_error("cuda: an attention body (body_only) with a norm after o");
  last_linear(rv, o, R, staged, rv.b.h, false, L);
  const Norm* next = nullptr;
  bool next_q8 = false, next_hi_only = false;
  if (!a.lora && next_sandwich_mlp_norm(ps, H, R, L, fused, &next, &next_q8, &next_hi_only)) {
    norm_add_rmsnorm_split(rv.b.x, H, rv.b.h, H, a.post_norm.w, a.post_norm.offset, a.post_norm.eps, nullptr, next->w,
                           next->offset, next->eps, R, H, L, next_q8, nullptr, next_hi_only);
    ps.res->x_staged = {.rows = true, .q8 = next_q8};
  } else {
    norm_add(rv.b.x, H, rv.b.h, H, a.post_norm.w, a.post_norm.offset, a.post_norm.eps, nullptr, R, H, L.st);
  }
}

namespace {

// An attention layer: q | k | v (| gate) of its input, the rows' K/V into the cache, the attention over it (dense, in a
// sliding window, over a low-bit copy, or over the groups an indexer picks), the output projection.
struct Attn {
  const Pass& ps;
  const AttnBlock& a;
  const bool layer_fused;
  const bool capturing = ps.capture && ps.capture->has_block(ps.cur_block);
  const bool fused = layer_fused && !capturing;  // the captured rows are the generic producers'
  const RowView& rv = ps.v;
  flyx_seq* const s = ps.s;
  const Launch& L = rv.L;
  const cudaStream_t st = L.st;
  const int H = a.hidden, R = ps.rows, nh = a.nh, nkv = a.nkv, hd = a.hd, q_dim = nh * hd;
  const bool x16 = residual16(ps);
  const bool indexed = a.index_state >= 0;
  const int index_width = (a.index_heads + 1) * a.index_dim;
  const KvBuf& kb = s->kv[size_t(a.kv)];
  const TreeRows* const tree = tree_of(ps);
  const float* const gate = a.gate ? rv.b.proj + a.gate_off() : nullptr;

  bool index_projected = false;  // the indexer's rows are in rv.b.index_proj ...
  bool index_beside = false;     // ... and its groups being picked on the side stream (qsa_round_index_beside)

  void run() {
    project_in();
    if (ps.res) ps.res->clear_staged();
    if (capturing) capture_in();
    if (indexed && !index_projected) project_index();
    // (a round of several sequences: the rest in regions/batch_hc.cpp)
    if (ps.batch) return attn_seqs(ps, a, fused);
    if (ps.round && !tree && !kb.qsa_host()) {
      if (indexed) return project_out(attend_round_groups());
      if (R <= FLYX_MAX_ROWS) return project_out(attend_round());
    }
    project_out(attend_pass());
  }

  // ---- the input's projections

  void project_in() {
    if (a.body_only) return project_body();
    if (x16) {
      if (!fused) throw std::logic_error("cuda: a bf16 residual's pass runs the fused producers");
      if (norm_a4(a.w_in, H, R, L)) {  // q|k|v's GEMM alone reads the norm's rows: in NVFP4, as it reads them
        on_staged(norm_a4_rows(x16_of(rv), H, a.norm, R, H, L));
      } else {
        rmsnorm_split(x16_of(rv), H, a.norm.w, a.norm.offset, a.norm.eps, R, H, L, a.w_in.q8_inputs());
        on_staged(L);
      }
    } else if (fused && ps.res && ps.res->normed == &a && !a.lora) {
      on_staged(L);  // the node before wrote the norm's staged rows (moe_layer or sandwich post_norm fusion)
    } else {
      attn_in_project(rv, a, R, fused);
    }
  }
  void on_staged(const Launch& on) { gemm_presplit(a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, on); }

  // A hyper-connection's body: x is its input, mixed already, which the MIX before may have staged too.
  void project_body() {
    const StagedX x_in = take_staged(ps);
    const bool staged = fused && staged_for(x_in, a.w_in, H, R, L);
    const bool staged_pass = a.w_in.q8_inputs() && staged_pass_q8(x_in, ps, fused, L);
    index_projected = indexed && a.index_mode == FLYX_INDEX_QSA &&
                      ((staged && staged_for(x_in, a.index_in, H, R, L)) || (staged_pass && a.index_in.q8_inputs()));
    // A round's indexer from the staged rows on the side stream, q|k|v's GEMM beside it on L's alone (its narrow runs
    // too, gemm_blocks_staged_runs: the side stream is the indexer's until qsa_round_seq joins it).
    index_beside = index_projected && qsa_index_beside(ps, a, L, fused);
    if (index_beside) qsa_round_index_beside(ps, a, L);
    Launch on_main = L;
    if (index_beside) on_main.side = nullptr;
    if (staged || staged_pass) on_staged(on_main);
    else gemm(rv.b.x, H, a.w_in, a.n_in(), H, rv.b.proj, rv.ld_proj, R, false, on_main);
    if (index_projected && !index_beside)
      gemm_presplit(a.index_in, index_width, H, rv.b.index_proj, index_width, R, false, L);
  }

  // An indexer reads the input the projections read: a body's mixed rows, else the residual normed again, here: h,
  // which the generic producer normalizes into, is a prefill pass's qbuf too (state.cpp's slot B), free only until the
  // queries are prepared.
  void project_index() {
    if (a.dsa()) dsa_inputs(rv, a, rv.b.x, R);
    else if (a.body_only) gemm(rv.b.x, H, a.index_in, index_width, H, rv.b.index_proj, index_width, R, false, L);
    else norm_project(rv.b.x, rv.b.h, rv.b.index_proj, index_width, R, a.norm, a.index_in, index_width, H, L,
                      layer_fused);
  }

  void capture_in() {
    const float* const in = a.body_only ? rv.b.x : rv.b.h;
    const auto linear = [&](int proj, int at, int cols, const float* bias) {
      capture_gather(ps, proj, false, in, H, 0, H);
      capture_gather(ps, proj, true, rv.b.proj, rv.ld_proj, at, cols, bias);
    };
    linear(FLYX_PROJ_ATTN_Q, 0, q_dim, a.qkv_b);
    if (a.gate) linear(FLYX_PROJ_ATTN_GATE, a.gate_off(), q_dim, nullptr);
    if (!a.kv_shared) linear(FLYX_PROJ_ATTN_K, a.k_off(), nkv * hd, a.qkv_b);
    if (!a.kv_shared && !a.v_from_k) linear(FLYX_PROJ_ATTN_V, a.v_off(), nkv * hd, a.qkv_b);
  }

  // ---- the attention: each leaves its rows for the out projection, in float32 in act or as its GEMM reads them (true)

  // A plain round of up to FLYX_MAX_ROWS rows: the launches of batch.cpp's attn_rows for a sequence, so that a round
  // alone and one shared with others keep the same bits (Gate 4).
  bool attend_round() {
    const OutRows out = attn_round_out_rows(a, R, L, fused, ps.reads_copy(kb));
    attn_round_seq(ps, a, rv.b.proj, rv.ld_proj, rv.b.qbuf, out.staged ? nullptr : rv.b.act, rv.b.part, L, out.q8,
                   also(out.staged));
    return out.staged;
  }
  // An adapter on the out projection reads the attention's float32 rows, beside the staged ones (lora_down_rows: a
  // row's bits whatever the rows).
  float* also(bool staged) const { return staged && a.lora.out_rank > 0 ? rv.b.act : nullptr; }

  // A QSA (or DSA) layer's round over K/V on the device: a sequence's launches in batch_hc.cpp's attn_seqs.
  bool attend_round_groups() {
    const bool may_stage_q8 = fused && !a.lora && a.w_out.q8_inputs() && hd % 32 == 0 && hd <= 256 &&
                              can_stage_lin(a.w_out, q_dim, R, L);
    return qsa_round_seq(ps, a, rv.b.proj, rv.ld_proj, rv.b.index_proj, rv.b.qbuf, rv.b.act, rv.b.part, L,
                         may_stage_q8, index_beside);
  }

  // A prompt pass, and the rounds that are neither of the two: a tree's, a wide one, one whose K/V host memory holds.
  bool attend_pass() {
    // A prompt pass of more rows than the cache's sliding-window ring holds past its window (a temporary plan's) writes
    // and attends through the plan's pass ring: the window before it copied in, the rows the ring keeps copied back
    // after the attention (window_pass_ring).  A block reading another's K/V reads its source's pass ring as it does
    // the source's cache.
    const KvRef pass_ring = ps.round || tree ? KvRef{} : window_pass_ring(s, rv.b, a.kv, R);
    const bool own_ring = pass_ring.k && !a.kv_shared;
    // A block reading another's K/V (kv_shared: Gemma 4's E2B / E4B) preps q alone, over what its source layer wrote
    // this pass: no K/V heads and no cache to write (the bind gives it no k norm, bias or v norm either)
    KvRef kv = a.kv_shared ? KvRef{} : own_ring ? pass_ring : kb.ref();
    if (own_ring) window_pass_ring_begin(s, a.kv, pass_ring, R, st);
    const bool use_stage = !a.kv_shared && !tree && !pass_ring.k && stage_strata(ps, kb, nkv, kv);
    const FlashForms forms = append_kv(kv, use_stage ? s->position : 0);
    if (use_stage) flush_strata(ps, kb, nkv, kv);
    if (indexed) return attend_groups(kv);
    const bool staged = attend(pass_ring, forms);
    if (own_ring) window_pass_ring_end(s, a.kv, pass_ring, R, st);
    return staged;
  }

  // The rows' K/V into kv and their queries into qbuf (or, FlashForms::cs, the rotary factors the attention makes them
  // with).
  FlashForms append_kv(const KvRef& kv, int strata_base) {
    // A QSA layer's K/V in host memory: the positions before a pass are there before its rows take their ring cells
    // (a round's rows before a prompt pass among them); a prompt pass's rows, final once written, go there after, by
    // copies on the session's copy stream (beside the pass's work; joined when the pass ends, prefill_ex).  With
    // a packed qsa_host_store the ring stays exact: host memory and the groups qsa_prepare fetches for [sink, q - W)
    // are rounded.
    const QsaCache* const qsa = kb.qsa_host() ? &kb.qsa : nullptr;
    const bool copies = qsa && !ps.round && s->qsa_side.st;
    // In a multi-sub-pass layer-major prefill (ps.sub > 0), sub-pass j - 1 dispatched async encode/D2H for this same
    // hosted-QSA layer onto s->qsa_side.st (and a shared-KV consumer reads a prior layer's host store). Join
    // s->qsa_side.st onto compute stream st before writing new ring cells in attn_prep or fetching committed groups
    // from host_k/host_v in qsa_prepare (device event wait, zero CPU stall; never during graph capture because
    // !ps.round).
    if (qsa && !ps.round && (ps.sub > 0 || a.kv_shared) && std::exchange(s->qsa_copying, false)) {
      end_side(s->qsa_side);
      join_side(s->qsa_side, st);
    }
    if (qsa) qsa_flush(*qsa, kv, s->P, 0, copies ? R : 0, st);
    // A pass's attention on the kernel for heads of 64 on binary16 caches (gpt-oss's) makes q from the projection's
    // rows itself, by the rows' rotary factors attn_prep leaves in qbuf, and writes the out projection's 8-bit rows
    // itself (FlashForms).  RTX PRO 6000, gpt-oss-20b, a 16K-token prompt's layer on 8192 rows: attn_prep 24 us leaving
    // the factors against 229 writing q (k_attn_prep), no k_stage_q8 (85 us), the attention 4.74 ms against 4.90
    // reading q and writing float32 rows.
    const bool takes_forms = fused && !ps.round && !indexed && attention_takes_forms(kb.ref(), hd, R, a.window, L);
    FlashForms forms;
    if (attn_prep(rv.b.proj, rv.ld_proj, 0, a.k_off(), a.v_off(), a.q_norm.w, a.k_norm.w, a.q_norm.offset, a.q_norm.eps,
                  a.theta, a.rot, nh, a.kv_shared ? 0 : nkv, hd, R, s->P, kPosPosition, false, rv.b.qbuf, kv, st, 0,
                  tree, strata_base, a.mrope(ps.pos_3d), a.qkv_b, takes_forms && !a.kv_shared ? rv.b.qbuf : nullptr,
                  a.v_eps, a.rope, &L)) {
      forms.cs = rv.b.qbuf;
      forms.q_bias = a.qkv_b;
      forms.ld_q = rv.ld_proj;
    }
    forms.q8 = takes_forms && !a.lora && a.w_out.q8_inputs() && !lin_i8_row_f32_takes(a.w_out, q_dim, R, L);
    if (copies) copy_out(*qsa, kv);
    else if (qsa && !ps.round) qsa_flush(*qsa, kv, s->P, R, 0, st);
    return forms;
  }

  // A prompt pass's rows to the layer's K/V in host memory, on the session's copy stream.
  void copy_out(const QsaCache& qsa, const KvRef& kv) {
    const cudaStream_t on = s->qsa_side.st;
    const int end = s->position + R;
    fork_side(s->qsa_side, st);
    if (qsa.packed_host()) {
      const int step = std::max(1, s->qsa_enc_cap);
      for (int lo = s->position; lo < end; lo += step) {
        const int hi = std::min(end, lo + step);
        qsa_encode(qsa, kv, s->qsa_enc_k, s->qsa_enc_v, lo, hi, on);
        s->qsa_copy_packed(qsa, kv, lo, hi, on);
      }
    } else {
      s->qsa_copy(qsa, kv, s->position, end, true, on);
    }
    s->qsa_copying = true;
  }

  // Over the cache, the low-bit copy, or both.
  bool attend(const KvRef& pass_ring, const FlashForms& forms) {
    // The attention writes the out projection's input itself where split_out puts it: for weights that take no 8-bit
    // inputs (a round's three bf16 parts, a pass's rows in bf16 or, where the scratch keeps them for NVFP4 inputs, in
    // float32; at head dim 512 a pass of more than 16 rows only where the tensor-core kernel takes it, since
    // attention() slices the others 16 rows at a time on the split kernel, option attention=split or a sliding window
    // over a cache that keeps first positions for good, each slice its float32 rows), in 8 bits for those that do where
    // it takes FlashForms and the GEMM would stage them (not where it takes float32 rows to per-row INT8); else float32
    // rows, which the out projection's GEMM stages.
    const OutRows round = ps.round ? attn_round_out_rows(a, R, L, fused, ps.reads_copy(kb)) : OutRows{};
    const bool parts = ps.round ? round.staged : fused && !a.w_out.q8_inputs() && !a.lora;
    const bool staged = forms.q8 || round.q8 ||
                        (parts && (R <= FLYX_MAX_ROWS || attention_head_dim(hd) ||
                                   attention_flash_takes(kb.ref(), hd, R, a.window, L)));
    float* const out = staged ? nullptr : rv.b.act;
    const float* const q = forms.cs ? rv.b.proj : rv.b.qbuf;
    if (ps.reads_cache(kb)) {
      if (const int windows = ps.round ? 0 : s->windows(kb, R)) {
        attn_windows(ps, a, kb, windows, q, out, q_dim, forms);
      } else {
        // The positions in host memory through the stagings, the rows just written among them; a small pass past them,
        // where they are (0074).
        const bool direct = s->reads_direct(kb, R, ps.round);
        if (!direct) s->stage_before(kb, 0, R, st);
        const KvRef kv = pass_ring.k ? pass_ring : direct ? kb.ref() : kb.staged();
        if (!attend_split_pass(kv, q, out))
          attention(q, kv, nh, nkv, hd, R, true, 0, a.scale, s->P, gate, rv.ld_proj, out, q_dim, rv.b.part,
                    ps.round ? round_splits(opts(L), nh, nkv, hd) : kPrefillSplits, L, 0, a.window, tree, a.sinks,
                    forms, round.q8, also(staged));
        if (!direct) s->stage_after(kb, st);
      }
    }
    // A round reads the low-bit copy, a few positions the cache; about the switch, its rows replace exact attention's
    // at the switch and past it.
    if (ps.reads_copy(kb)) attend_copy(ps, a, kb, rv.b.qbuf, gate, rv.ld_proj, out, rv.b.part, L);
    return staged;
  }

  // A long prompt pass over an FP8 cache cut into parts of its keys, each a kernel's (flash_gqa_split_config); false:
  // nothing launched, attention() takes the pass.
  bool attend_split_pass(const KvRef& kv, const float* q, float* out) {
    if (ps.round || L.round_rows || tree || R <= FLYX_MAX_ROWS || kb.vk || !kv.fp8() || kv.ring || a.window ||
        a.sinks || opts(L).attention == kAttnSplit)
      return false;
    // The reduction's K cuts belong to the enclosing pass. Splitting the query rows for execution cannot
    // change the prefix or the split count used to compute any row of that pass.
    const int rows = ps.enclosing_rows ? ps.enclosing_rows : R;
    const int prefix = ps.enclosing_rows ? ps.enclosing_position : s->position;
    const auto config = flash_gqa_split_config(opts(L).tuning, nh, nkv, hd, rows, prefix, s->m->max_ctx);
    if (config.splits < 2) return false;
    if (attention_partial_floats(R, nh, hd, config.splits) > rv.b.part_cap_floats)
      throw std::logic_error("cuda: the prefill attention split exceeds its workspace");
    return attention_flash_gqa_split(q, kv, nh, nkv, hd, R, prefix, config.splits, a.scale, s->P, gate, rv.ld_proj, out,
                                     q_dim, rv.b.part, L);
  }

  // Over the groups of positions the indexer picks for each row, after the first rows of a prompt pass, which see no
  // more groups than the layer keeps: those attend to every position before them.
  bool attend_groups(const KvRef& kv) {
    SparseIndex ix = sparse_index(a, ps.pos_3d, rv.b.index_proj, rv.b.proj, rv.ld_proj);
    const IndexCache cache = s->index_bufs.at(a.index_state).ref();
    const bool wide = !ps.round && !tree && R > FLYX_MAX_ROWS;
    const int dense = wide ? dense_rows() : 0;
    if (dense > 0) attend_dense(ix, cache, dense);
    if (dense == R) return false;
    const DevParams* P = s->P;
    if (dense > 0) {
      shift_params(s->P, s->P_shift, dense, st);
      P = s->P_shift;
      if (ix.rope.pos_3d) ix.rope.pos_3d += 3 * dense;
      if (ix.w) ix.w += size_t(dense) * ix.ldw;  // DSA: the rows' head weights and keys as proj's
      if (ix.key) ix.key += size_t(dense) * ix.ldk;
    }
    const bool tensor_cores = wide && opts(L).attention != kAttnSplit;
    const int max_splits = tensor_cores ? 1 : kQsaDecodeSplits;
    const int decode_tc = tensor_cores ? 0 : qsa_decode_tc(L);
    const bool staged = dense == 0 && groups_stage_q8(ix, tensor_cores, max_splits);
    // A round's launches are programmatic dependents; a prompt pass's tensor-core kernels take L for its options
    // and its 8-bit rows only (launched in order on st).
    const Launch* const on = ps.round || tensor_cores ? &L : nullptr;
    // A prompt pass's selections are in its workspace, every row's (its attention one launch); a round's are the
    // session's.
    int* const selected = ps.round ? s->index_selected : rv.b.index_selected;
    if (!selected) throw std::logic_error("cuda: a prompt pass without its indexer's selections in the workspace");
    const QsaPassTiling tiling =
        qsa_pass_tiling(s->cap / s->m->need.index_group + 1, s->index_tile, s->index_scores_bytes,
                        ps.round ? s->index_selected_cap : R, ix.group, s->position + R,
                        !ps.round && !tree && !s->capture_only);
    const QsaCache* const qsa = kb.qsa_host() ? &kb.qsa : nullptr;
    if (dense == 0 && qsa && !tree && s->qsa_stage_matches(a.kv)) {
      const int slot = s->qsa_stage_slot();
      const int stage_hi = qsa->host_store && R > qsa->exact_window
                               ? std::max(s->position, s->position + R - qsa->exact_window)
                               : s->position;
      QsaExactWindow ew{};
      if (qsa->host_store) {
        ew.sink = qsa->sink;
        ew.window = qsa->exact_window;
        ew.host_store = qsa->host_store;
      }
      qsa_write_index(ix, rv.b.index_proj, cache, R, P, nullptr, st);
      qsa_stage_map(s->m->qsa_stage_map, qsa->sink, stage_hi, a.group, st);
      qsa_score_and_select(ix, rv.b.index_proj, cache, 0, R, s->index_scores, tiling.stride, selected, P, nullptr, st,
                           tensor_cores, s->index_select_scratch, on, tiling.score_tile);
      s->qsa_stage_wait(st);
      if (stage_hi > s->position) qsa_stage_round(*qsa, s->m->qsa_stage_kv[slot], kv, s->position, stage_hi, st);
      qsa_selected_attention(ix, selected, rv.b.qbuf, kv, nh, nkv, hd, gate, rv.ld_proj, rv.b.act, 0, R, P, nullptr, st,
                             rv.b.part, max_splits, tensor_cores, s->m->qsa_stage_map, s->m->qsa_stage_kv[slot], ew,
                             decode_tc, on, staged, R);
      s->qsa_stage_after(st);
    } else {
      const size_t at = size_t(dense);
      indexed_attention(ix, rv.b.index_proj + at * index_width, cache, s->index_scores, tiling.stride, selected,
                        rv.b.qbuf + at * q_dim, kv, nh, nkv, hd, gate ? gate + at * rv.ld_proj : nullptr, rv.ld_proj,
                        rv.b.act + at * q_dim, R - dense, P, tree, st, tiling.score_tile, rv.b.part, max_splits,
                        tensor_cores, s->index_select_scratch, qsa, decode_tc, tiling.attend_tile, on, staged,
                        s->position + dense);
    }
    return staged;
  }

  // A prompt pass's rows that see no more groups than the layer keeps attend to every position before them: the causal
  // attention a layer without an indexer runs in a pass of R rows, their index keys written for the rows after them.
  // The kernel is the pass's, never by how many of its rows are such (numerics.md: K): a pass of more than a round's
  // rows takes the tensor cores where attention() would give it them, else attention() as for R; a pass of a round's
  // rows or fewer computes as a round, its rows all QSA as a round's (the device keeps their positions), whatever they
  // see.
  int dense_rows() const {
    // A scaled (FP8/NVFP4) cache whose shape the causal kernels do not take (Flash-Next's 12 query heads a K/V head)
    // runs every row of its passes through the indexed path, whatever the pass: still the pass's kernel (the wide
    // pass's tensor cores, a round's split-K), never its rows'.
    const bool causal = !kb.ks || (kb.fmt == kv_storage::KvFormat::nvfp4 ? kv_nvfp4_supported(opts(L), nh, nkv, hd)
                                                                         : kv_fp8_supported(opts(L), nh, nkv, hd));
    return causal ? std::clamp((a.budget / a.group + 1) * a.group - 1 - s->position, 0, R) : 0;
  }
  void attend_dense(const SparseIndex& ix, const IndexCache& cache, int rows) {
    index_keys(ix, rv.b.index_proj, cache, rows, s->P, st);
    const float scale = 1.f / std::sqrt(float(hd));
    const bool tensor_cores = !L.round_rows && opts(L).attention != kAttnSplit;
    if (!tensor_cores || !attention_flash(rv.b.qbuf, kb.ref(), nh, nkv, hd, rows, scale, s->P, gate, rv.ld_proj,
                                          rv.b.act, q_dim, L))
      attention_split(rv.b.qbuf, kb.ref(), nh, nkv, hd, rows, true, 0, scale, s->P, gate, rv.ld_proj, rv.b.act, q_dim,
                      rv.b.part, kPrefillSplits, L);
  }

  // Whether the groups' attention writes the out projection's 8-bit rows: a round's where it runs in splits; a prompt
  // pass's on the tensor cores as the GEMM would stage them (k_stage_q8's bits), written by the BlockUnion kernel in
  // its epilogue, never the float32 rows.  Not where gemm takes the projection's float32 rows to per-row INT8
  // (lin_i8_row_f32_takes), other bits than k_stage_q8's.
  bool groups_stage_q8(const SparseIndex& ix, bool tensor_cores, int max_splits) const {
    if (!fused || a.lora || !a.w_out.q8_inputs() || hd % 32 != 0) return false;
    if (tensor_cores)
      return (hd == 32 || hd == 64 || hd == 128 || hd == 256) && !lin_i8_row_f32_takes(a.w_out, q_dim, R, L) &&
             L.scratch && size_t(R) * q_dim <= L.scratch->dispatch_abuf_cap();
    const int splits = rv.b.part ? qsa_decode_splits(ix.keep, ix.group, max_splits) : 1;
    return ps.round && hd <= 256 && splits > 1 && can_stage_lin(a.w_out, q_dim, R, L);
  }

  // ---- the output projection

  void project_out(bool staged) {
    const LastLin o = attn_last(rv, a);
    if (x16) {
      if (a.o_b) throw std::logic_error("cuda: a bf16 residual's out projection with a bias");
      if (!staged || !gemm_staged_bf16(a.w_out.q, a.w_out.s, a.w_out.rs, H, q_dim, x16_of(rv), H, R, L, true))
        throw std::logic_error("cuda: a bf16 residual's out projection is a W4A4 GEMM");
    } else if (residual16_pass(ps) && !staged) {
      // fusion=0: as gemm_staged_bf16 adds it; h (H wide; qbuf in a pass) is free here
      last_linear(rv, o, R, false, rv.b.h, false, L);
      add_rows_bf16(rv.b.x, H, rv.b.h, H, H, R, st);
    } else {
      attn_out_project(ps, a, R, staged, fused);
    }
    if (capturing) capture_last(ps, FLYX_PROJ_ATTN_O, o);
  }
};

}  // namespace

void attn_layer(const Pass& ps, const AttnBlock& a, bool fused) { Attn{ps, a, fused}.run(); }

}  // namespace flyx::cuda
