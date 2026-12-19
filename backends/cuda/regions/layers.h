// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What each program node runs on its block (regions/layers.cpp).  fused = the
// override plan.cpp may pick: the producers write the next GEMM's input already
// rounded (split for 1..16 rows, bf16 for more), so the GEMM reads it as is; the
// result is the generic one bit for bit.
#pragma once

#include <algorithm>

#include "backends/cuda/backend.h"
#include "ops/sampling/sampling.h"

namespace flyx::cuda {

// Shared layer building blocks used by both single-sequence (layers.cpp) and multi-sequence batch (batch.cpp) paths.
inline void embed_tokens(const EmbedBlock& e, const int* tokens, float* x, int rows, cudaStream_t st) {
  if (e.blk.data) embed_blocks(tokens, e.blk, e.hidden, x, rows, st);
  else embed(tokens, e.table, e.hidden, x, rows, st);
  scale_rows(x, e.hidden, e.hidden, e.scale, rows, st);  // Gemma's sqrt(hidden); none at 1
}
// A prefill pass whose residual rows are bf16 (as vLLM, SGLang and basalt keep them): more than 16 rows, NVFP4
// inputs in the scratch, and a model whose every residual add is a W4A4 GEMM (layers.cpp).  The fused producers
// keep the rows in bf16 in RowBufs::x's memory (residual16, x16_of); the generic ops (fusion=0) keep them as float32
// rows of bf16 values, each add's sum rounded once (add_rows_bf16): the same bits (AGENTS.md rule 2).
// A prompt pass's MoE layer on binary16 down pairs (option moe_pairs_f16; runtime/moe_pairs16.h): msc with
// MoeScratch::down16 set, in store, where every expert kernel of the pass writes them so; else msc itself.  The startup
// probe's moe_merge asks it too, so it times the sum the pass runs.
const MoeScratch* moe_pairs16_view(const MoeBlock& f, const MoeScratch* msc, bool round, int rows, const Launch& L,
                                   MoeScratch& store);
bool residual16_pass(const Pass& ps);
bool residual16(const Pass& ps);
// The model's part of it, decided once (flyx_bmodel::res16): open_model reports it (-v).
bool residual16_model(flyx_bmodel* m);
inline bf16* x16_of(const RowView& v) { return reinterpret_cast<bf16*>(v.b.x); }
// A view of sc shifted by row_offset rows of width K (matching kernels/common/launch.cu split_out_slice): lets a
// per-sequence fused producer write its rows directly into its slice of the shared batch staging buffer before one
// batched gemm_presplit across all sequences.
inline Scratch slice_scratch(const Scratch& sc, int row_offset, int K, bool q8) {
  Scratch out = sc;
  if (row_offset <= 0) return out;
  const size_t off = size_t(row_offset) * size_t(K);
  if (q8) {
    if (out.q8) out.q8 += off;
    if (out.q8_scale) out.q8_scale += off / 32;
    if (out.q8_sums) out.q8_sums += off / 16;
    out.q8_round_cap = out.q8_round_cap > off ? out.q8_round_cap - off : 0;
  } else {
    if (out.planes) out.planes += off;
    out.planes_rows = std::max(0, out.planes_rows - row_offset);
  }
  return out;
}
bool can_stage_lin(const Lin& w, int K, int R, const Launch& L);
void norm_project(const float* x, float* h, float* out, int ld_out, int R, const Norm& n, const Lin& w, int N, int H,
                  const Launch& L, bool fused);
void norm_and_project(const RowView& v, int R, const Norm& n, const Lin& w, int N, int H, bool fused);
void attn_in_project(const RowView& rv, const AttnBlock& a, int R, int ldu, bool fused);
void attn_round_seq(const Pass& ps, const AttnBlock& a, const float* proj, int ld_proj, float* q, float* out,
                    float* part, const Launch& L, bool split_q8 = false);
void attn_out_project(const RowView& rv, const AttnBlock& a, int R, int ldu, bool split);
void mtp_draft_attention(flyx_seq* s, const AttnBlock& a, const KvBuf& kv, int pos_offset, const float* proj,
                         int ld_proj, float* q, float* out, float* part, const Launch& L, bool split_q8 = false);
// add16 (the generic ops of a pass with a bf16 residual, residual16_pass): the down or out projection into h (H
// wide), then added to x with the sum rounded once to bf16 (add_rows_bf16), as the fused producers add it.
// branch (Gemma 4's MLP beside its experts): post_norm(down's output) written there, x read alone.  pli (Gemma 4's
// E2B / E4B): the pass's per-layer inputs, ld_pli a row, which a block's per-layer stage reads.
void mlp_body(float* x, const MlpBlock& f, int R, float* h, float* proj, int ld_proj, float* act, int ld_act,
              const Launch& L, bool fused, bool add16 = false, float* branch = nullptr, const float* pli = nullptr,
              int ld_pli = 0);
void gdn_out_project(const RowView& v, const GdnBlock& g, int R, bool fused, bool add16 = false);
void head_norm(const HeadBlock& h, const RowView& v, int r0, int n, float* dst, bool x16 = false);
void head_gemm(const HeadBlock& h, const RowView& v, int n, const KernelOptions& ko, const float* in = nullptr);
void head_logits(const HeadBlock& h, const RowView& v, int r0, int n, const KernelOptions& ko, bool x16 = false,
                 bool fused = false);
// Where a draft head's pick keeps its scores and its choice's scratch: a sequence's own, or (logits given) a batch's
// scores with one of its sequences' choice scratch, the batch's rows sharing a launch.
struct DraftPickScratch {
  float* logits;         // rows x max(vocab, kDraftPickFloats)
  float* argv;           // argmax_rows'
  int* argi;
  float* topv;           // topk_rows'
  int* topi;
  int top_rows;
};
inline DraftPickScratch pick_scratch(const flyx_seq* s, float* logits = nullptr) {
  return {logits ? logits : s->logits, s->argv, s->argi, s->topv, s->topi, s->top_rows};
}
// The drafts' top k of nr rows from the head (k 1 without values: their argmax): its 1-bit copy's candidates scored
// exactly on a packed or a bf16 head, else its draft logits whole.  exact_1row: each of several rows gets the rough
// scores it has alone (a batch's rows, one a sequence: the drafts a sequence has by itself).
void draft_head_pick(const HeadBlock& head, const float* x, int nr, int k, int* idx, float* val,
                     const DraftPickScratch& sc, const Launch& L, bool exact_1row = false, float* prob = nullptr,
                     float* margin = nullptr);
inline void draft_head_pick(const HeadBlock& head, const float* x, int nr, int k, int* idx, float* val, flyx_seq* s,
                            const Launch& L, float* prob = nullptr, float* margin = nullptr) {
  draft_head_pick(head, x, nr, k, idx, val, pick_scratch(s), L, false, prob, margin);
}
// Gemma 4's clustered assistant head's pick of k drafts (cluster_head_pick) in a row's draft-pick room
// (DraftPickScratch::logits), in floats from its start: the centroids' scores, the best top_k clusters' scores, their
// top_k * per tokens' scores, then as ints those clusters, their tokens and the places of the k picked.  end: the
// room it takes, which bind() checks a row has.
struct ClusterPickRoom {
  int64_t cscore, cval, score, clusters, cand, pos, end;
};
inline ClusterPickRoom cluster_pick_room(int n_centroids, int top_k, int per, int k) {
  ClusterPickRoom r{};
  const int64_t C = int64_t(top_k) * per;
  r.cval = r.cscore + n_centroids;
  r.score = r.cval + top_k;
  r.clusters = r.score + C;
  r.cand = r.clusters + top_k;
  r.pos = r.cand + C;
  r.end = r.pos + k;
  return r;
}
// Shared two-stage rough+exact pick for additive draft heads: softcap(head(x_base) + extra(x_extra) + bias).
bool draft_head_additive_ready(const HeadBlock& head, const Lin& extra, const SignHead& extra_coarse, int K_extra);
void draft_head_pick_additive_step(const HeadBlock& head, const float* x_base, const Lin& extra,
                                   const SignHead& extra_coarse, const float* extra_bias, const float* x_extra,
                                   int K_extra, float softcap, float* cand_row, int ld, float* scratch_add, int k,
                                   int* idx_out, float* val_out, float* prob_out, float* margin_out, const Launch& L,
                                   const DevParams* P = nullptr, int pos_add = 0, const DevGen* G = nullptr);

// Drafting works on the sequence's own buffers and scratch, on the stream of L (the sequence's, or a batch round's).
// DFlash2: one block of drafts; tree: `width` of its candidates as a tree (FLYX_DRAFT_TREE), the TreeRows with them
void draft_block(flyx_seq* s, const DFlashBlock& b, int width, const Launch& L, bool tree = false, bool fused = false);
// A block drafter's rows (tok) embedded from the target's table, then its norm where it has one: out (tmp: scratch).
void embed_block_rows(const EmbedBlock& E, const int* tok, float* tmp, float* out, int H, int B, cudaStream_t st,
                      bool raw = false);
void mtp_draft(const Pass& ps, const MtpBlock& b, int width, bool fused = false, int start = 0);  // steps [start, width)
void mtp_context(const Pass& ps, const MtpBlock& b, bool fused = false);  // MTP K/V for the rows of a pass
// EAGLE-4: draft steps [start, width), MTP's timing; its context: the pass's rows' h kept, (h, next token) K/V written
void eagle4_draft(flyx_seq* s, const Eagle4Block& b, int width, const Launch& L, bool fused = false, int start = 0);
// MTP on the target's K/V (flyx_kv_shared_mtp_block, Gemma 4's assistant): drafts start .. width - 1, a step each
// at the anchor's position; its context: the pass's rows' final-normed hidden into the ring.
void kv_shared_mtp_draft(flyx_seq* s, const KvSharedMtpBlock& b, int width, const Launch& L, bool fused = false,
                         int start = 0);
void kv_shared_mtp_context(const Pass& ps, const KvSharedMtpBlock& b);
void eagle4_context(const Pass& ps, const Eagle4Block& b, bool fused = false);
// EAGLE-4's tree of `width` drafts (FLYX_DRAFT_TREE; kernels/eagle4.cu): `steps` steps of `beam` rows each after the
// root's (eagle4_tree_steps), the tree in s->tree.
void eagle4_draft_tree(flyx_seq* s, const Eagle4Block& b, int width, const Launch& L, bool fused = false);
// The steps a tree of `width` drafts takes at `beam` nodes a step (the option's, else 2 width / 3), within kEagleSlots.
int eagle4_tree_steps(const flyx_bmodel* m, int width);
// A tree step's candidates a row: a node's `beam` children, and the chain's draft at a trunk node (mtp_choose's, from
// min(kMtpCands, vocab)).
inline int eagle4_tree_cands(int beam, int vocab) { return std::max(beam, std::min(ops::kMtpCands, vocab)); }
void gdn_layer(const Pass& ps, const GdnBlock& g, bool fused = false);
void attn_layer(const Pass& ps, const AttnBlock& a, bool fused = false);
void rel_attn_layer(const Pass& ps, const RelAttnBlock& a, bool fused = false);
void ple_layer(const Pass& ps, const PleBlock& b, bool fused = false);
void hc_layer(const Pass& ps, const HcBlock& hc, bool fused = false);
void flush_pending_hc_scatter(const Pass& ps);
// A pending MoE sum left for the HC SCATTER / MIX after it (ResState::pending_moe for prefill down16, or
// ResState::pending_moe_sum for decode down_buf), written to x (moe_sum_slots_shared); nothing where none is pending.
void flush_pending_moe_sum(const Pass& ps);
// Whether a pass of plan p may keep its hyper-connection streams in bf16 (regions/layers.cpp hc_wide16_pass): the
// model has HC blocks, no MTP layer (whose context and drafts read the streams in float32), and every HC and PLE
// block of the plan runs fused within the one-CTA-a-row kernels' shapes (hc_row_kernel_takes).  A property of the
// model and its fused program alone, so the same with and without a drafter.
bool plan_takes_hc_wide16(const flyx_bmodel* m, const flyx_plan* p);
void moe_layer(const Pass& ps, const MoeBlock& f, bool fused = false);
void flush_pending_post_conv(const Pass& ps, bool require_in_x = true);
void dspark_draft(flyx_seq* s, const DSparkBlock& b, int width, const Launch& L, bool fused = false, int start = 0,
                  int total_width = -1);
void dspark_context(const Pass& ps, const DSparkBlock& b, bool fused = false);
// A block's own adapters (ABI 43) on its last linear (x its float32 input rows, ldx apart), added to rv.b.x; ldu:
// RowNeeds::lora.  lora_begin then lora_in_end does the same for the linears that read one input,
// added to rv.b.proj's columns in turn (out[i] each).
void lora_out(const RowView& rv, const Adapters& l, int linear, const float* x, int ldx, int K, int H, int R, int ldu,
              const Launch& L);
// A block's norm and in-projection with its adapters' first product beside it (lora_begin), the norm's float32 rows
// (rv.b.h, beside a fused producer's staged ones) theirs.
void norm_project_adapted(const RowView& rv, int R, const Norm& n, const Lin& w, int N, int H, bool fused,
                          const Adapters& l, int linears, int ldu);
// The same in two steps around the linear's own GEMM: lora_begin before it (a round's u = a x, its float32 rows on the
// launch's side stream beside the GEMM), then lora_in_end / lora_out_end after it (a prefill pass's u; the join, then
// y += b u); x, ldx and K the same to both.
void lora_begin(const RowView& rv, const bf16* a, int n, const float* x, int ldx, int K, int R, int ldu,
                const Launch& L);
void lora_in_end(const RowView& rv, const Adapters& l, int linears, const int* out, const float* x, int ldx, int K,
                 int R, int ldu, const Launch& L);
void lora_out_end(const RowView& rv, const Adapters& l, int linear, const float* x, int ldx, int K, int H, int R,
                  int ldu, const Launch& L);
void mlp_layer(const Pass& ps, const MlpBlock& f, bool fused = false);
// Gemma 4's E2B / E4B: every layer's input of its own into RowBufs::pli.
void per_layer_input_layer(const Pass& ps, const PerLayerInputBlock& q);
void head(const Pass& ps, const HeadBlock& h, bool last_only);  // logits and the token choice
void draft_context(const Pass& ps, const DFlashBlock& b, bool fused = false);  // DFlash2 context K/V from the target taps
void commit(const Pass& ps);  // fold the accepted rows into the recurrent state
// A tree round's tree (null: a chain round's pass).
inline const TreeRows* tree_of(const Pass& ps) { return ps.round && ps.p->tree ? ps.s->tree : nullptr; }
// After a tree round's accept: its accepted path to rows 0 .. n in every cache and buffer read after it.
void compact_path(const Pass& ps);

}  // namespace flyx::cuda
