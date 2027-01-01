// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What each program node runs on its block (a file a kind of layer, layers.cpp names them).  fused = the
// override plan.cpp may pick: the producers write the next GEMM's input already
// rounded (split for 1..16 rows, bf16 for more), so the GEMM reads it as is; the
// result is the generic one bit for bit.
#pragma once

#include <algorithm>
#include <span>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/side_stream.h"
#include "ops/sampling/sampling.h"

namespace flyx::cuda {

// Shared layer building blocks used by both the single-sequence layers and the multi-sequence batch (batch.cpp).
inline void embed_tokens(const EmbedBlock& e, const int* tokens, float* x, int rows, cudaStream_t st) {
  if (e.blk.data) embed_blocks(tokens, e.blk, e.hidden, x, rows, st);
  else embed(tokens, e.table, e.hidden, x, rows, st);
  scale_rows(x, e.hidden, e.hidden, e.scale, rows, st);  // Gemma's sqrt(hidden); none at 1
}
// A prefill pass whose residual rows are bf16 (as vLLM, SGLang and basalt keep them): more than 16 rows, NVFP4
// inputs in the scratch, and a model whose every residual add is a W4A4 GEMM (flyx_bmodel::res16).  The fused producers
// keep the rows in bf16 in RowBufs::x's memory (residual16, x16_of); the generic ops (fusion=0) keep them as float32
// rows of bf16 values, each add's sum rounded once (add_rows_bf16): the same bits (AGENTS.md rule 2).
// A prompt pass's MoE layer on binary16 down pairs (option moe_pairs_f16; runtime/moe_pairs16.h): msc with
// MoeScratch::down16 set, in store, where every expert kernel of the pass writes them so; else msc itself.  The startup
// probe's moe_merge asks it too, so it times the sum the pass runs.
const MoeScratch* moe_pairs16_view(const MoeBlock& f, const MoeScratch* msc, bool round, int rows, const Launch& L,
                                   MoeScratch& store);
bool residual16_pass(const Pass& ps);
bool residual16(const Pass& ps);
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
// A Launch whose scratch, enable set, is base's from a row on (slice_scratch).  Not copyable: L.scratch never dangles.
struct SlicedLaunch {
  Scratch sc;
  Launch L;
  SlicedLaunch(const Launch& base, bool enable, int row_offset, int K, bool q8) : L(base) {
    if (enable) {
      sc = slice_scratch(*base.scratch, row_offset, K, q8);
      L.scratch = &sc;
    }
  }
  SlicedLaunch(const SlicedLaunch&) = delete;
  SlicedLaunch& operator=(const SlicedLaunch&) = delete;
};
bool can_stage_lin(const Lin& w, int K, int R, const Launch& L);
// Whether gemm takes w's float32 rows to per-row INT8 (layer_parts.h).
bool lin_i8_row_f32_takes(const Lin& w, int K, int R, const Launch& L);
inline const Adapters kNoAdapters{};
// Whether a 1..16-row GEMM on w reads plane 0 (bf16 high part) alone (NVFP4 weights, gemm_fp4_presplit /
// gemm_fp4_glu): producers can omit writing dead mid/lo planes with zero bit change on plane 0.
inline bool lin_hi_only(const Lin& w) { return w.q != nullptr && !w.packed() && !w.round.f32 && !w.round.b16; }
// A block's last linear (o, down), y = w act (+ bias) + its adapter's product, on its float32 rows act [R][K], ld_act
// apart: an adapter reads those whether the GEMM does or takes the same rows as the block's producer staged them
// (last_linear's staged).  lora_at: its place among the block's adapted linears.
struct LastLin {
  const Lin& w;
  int N, K;
  const float* act;
  int ld_act;
  const Adapters& lora;
  int lora_at;
  const float* bias = nullptr;
};
// Into y [R][N], or added to it.
void last_linear(const RowView& rv, const LastLin& o, int R, bool staged, float* y, bool accumulate, const Launch& L);
void norm_project(const float* x, float* h, float* out, int ld_out, int R, const Norm& n, const Lin& w, int N, int H,
                  const Launch& L, bool fused);
void norm_and_project(const RowView& v, int R, const Norm& n, const Lin& w, int N, int H, bool fused);
void attn_in_project(const RowView& rv, const AttnBlock& a, int R, bool fused);
void attn_round_seq(const Pass& ps, const AttnBlock& a, const float* proj, int ld_proj, float* q, float* out,
                    float* part, const Launch& L, bool split_q8 = false, float* also = nullptr);
// A QSA or DSA layer's round over K/V on the device, for one sequence's rows of index_proj: rotary and the K/V append
// as attn_round_seq's, its index keys, its groups' scores and the ones it keeps, then its attention into out; in 8
// bits for the out projection where may_stage_q8 and the split kernel takes them (the answer).  For attn_layer's own
// round and batch_hc.cpp's attn_seqs alike.  index_beside (QSA): attn_layer launched the index's stages on L.side's
// stream (its selection in s->index_selected), joined here before the attention.
bool qsa_round_seq(const Pass& ps, const AttnBlock& a, const float* proj, int ld_proj, float* index_proj, float* q,
                   float* out, float* part, const Launch& L, bool may_stage_q8, bool index_beside = false);
// How a round's attention leaves its rows for the out projection: as that GEMM reads them (staged; q8: in 8 bits), or
// in float32.
struct OutRows {
  bool staged = false, q8 = false;
};
OutRows attn_round_out_rows(const AttnBlock& a, int R, const Launch& L, bool fused, bool reads_copy);
// The out projection of a pass's rows, or of a shared round's as one pass over every row, into the residual; fused: it
// may write the next block's norm too (next_mlp_norm).
void attn_out_project(const Pass& ps, const AttnBlock& a, int R, bool staged, bool fused);
void mtp_draft_attention(flyx_seq* s, const AttnBlock& a, const KvBuf& kv, int pos_offset, const float* proj,
                         int ld_proj, float* q, float* out, float* part, const Launch& L, bool split_q8 = false);
// The norm of the next block's input, which the last add before that block may write too, staged for its first GEMM
// (q8: in 8 bits; hi_only: one plane, that GEMM's weights reading no other).
struct NormAhead {
  const Norm* norm = nullptr;
  bool q8 = false, hi_only = false;
  explicit operator bool() const { return norm != nullptr; }
};
// n's rows as w's GEMM reads them, where the add before may write them in its launch: round_rows as sandwich_q8_takes.
NormAhead staged_norm(const Norm& n, const Lin& w, int H, int R, int round_rows, const Launch& L);
// x = (x + n(y)) scale (null: 1), and next's rows of it (norm_add, norm_add_rmsnorm_split).
void add_normed(float* x, const float* y, int H, const Norm& n, const float* scale, int R, const NormAhead& next,
                const Launch& L);

// How an MLP's first GEMM finds its rows: in float32 alone; as that GEMM reads them staged (its norm's or a body's, by
// the node before); in 8 bits a row, in L.scratch's q8 and row_scale.
enum class MlpRows : uint8_t { f32, staged, i8_row };
// An MLP's weights, whoever holds them: gate | up (up alone without a gate: RELU2, limit its limit) and down.
struct MlpWeights {
  const Lin &gu, &down;
  int H = 0, I = 0;
  int act = FLYX_MOE_SWIGLU;
  float limit = 0.f;
  bool exact = false;  // SwiGLU by situ_exact.h's sequence
  const Adapters& lora = kNoAdapters;
};
// y (+)= down(act(gate(in)) up(in)), without a gate down(act(up(in))), in = the rows rv.b.x, by norm where there is
// one: an MLP block, a MoE's shared expert and the drafters' MLPs, each in its rv's buffers (h: the normed rows; proj:
// gate|up's; act: the activated ones).  Fused: the kernels that do two of the steps, and rows left as the next GEMM
// reads them.  A GEMM that gemm takes from float32 rows to per-row INT8 (lin_i8_row_f32_takes) gets those rows, or
// float32 ones, fused too: rows staged in 8 bits would reach it quantized twice.  The bits are the unfused calls'.
struct MlpRun {
  const RowView& rv;
  const MlpWeights w;
  const int R;
  const bool fused;
  float* y;
  bool add;
  const Norm* norm = nullptr;
  MlpRows input = MlpRows::f32;
  // The activated rows staged however many they are (the launch's scratch is sized for them); else where can_stage_lin
  // takes them.
  bool any_rows = false;
  bool block_mlp = false;  // a prompt pass's activated rows are bf16 ones, as the GLU epilogue leaves them (glu_bf16)
  bool x16 = false;        // rv.b.x holds a bf16 residual (residual16), which down's rows are added to
  const Launch& L = rv.L;
  Launch first = L;  // of the first GEMM

  const int H = w.H, I = w.I;
  const bool gateless = w.act == FLYX_MOE_RELU2;
  const bool gu_row = fused && lin_i8_row_f32_takes(w.gu, H, R, L);
  const bool down_row = fused && lin_i8_row_f32_takes(w.down, I, R, L);

  void run();
  // Its steps
  bool in_one_gemm();    // all of it, where a kernel activates in the gate|up GEMM's epilogue
  void project();        // gate | up's rows into proj, their adapters' first product begun
  void adapters_in();    // ... their adapters' second
  void activate_down();  // the rest, from proj
  void activate();       // proj's rows activated into act, in float32
  LastLin last(int ld_act) const;

 private:
  bool pass_in_one_gemm();
  bool round_in_one_gemm();
  void stage_norm();
  void down(bool staged, const Launch& on);
  // swiglu_split's 8-bit rows hold a warp's 64 values
  bool down_splits() const {
    if (!fused || down_row) return false;
    return any_rows ? !w.down.q8_inputs() || I % 64 == 0 : can_stage_lin(w.down, I, R, L) && I % 64 == 0;
  }
  bool glu_bf16() const {
    return R > FLYX_MAX_ROWS && I % 8 == 0 && !gateless && !w.lora && !w.gu.packed() && !w.down.packed();
  }
  float* act_beside() const { return w.lora.out_rank > 0 ? rv.b.act : nullptr; }  // the float32 rows an adapter reads
};
// What an MLP block runs with beside its rows.
struct MlpWith {
  MlpRows input = MlpRows::f32;
  // The generic ops of a pass with a bf16 residual (residual16_pass): the sum with x is rounded once to bf16
  // (add_rows_bf16), as the fused producers add it.
  bool add16 = false;
  float* branch = nullptr;     // beside experts: its rows (normed by post_norm) go here, x is read alone
  NormAhead next;               // written with the block's last add
  const float* pli = nullptr;  // Gemma 4's E2B / E4B: the pass's per-layer inputs, ld_pli a row
  int ld_pli = 0;
};
void mlp(const RowView& rv, const MlpBlock& f, int R, bool fused, const MlpWith& with = {});
// Its norm and in-projection, with its adapters: they read the producer's float32 rows, beside a fused one's staged
// ones.
void gdn_in_project(const RowView& v, const GdnBlock& g, int R, bool fused);
void gdn_out_project(const RowView& v, const GdnBlock& g, int R, bool fused);
LastLin gdn_last(const RowView& v, const GdnBlock& g);  // its out projection, on the gated norm's rows in act
void head_norm(const HeadBlock& h, const RowView& v, int r0, int n, float* dst, bool x16 = false);
// The logits of rows [r0, r0 + n) of x, capped and scaled as the head has them, into v.logits.  screen
// (HeadBlock::screen, no adapter): the logits the request can choose alone (head_screen_logits).
void head_logits(const HeadBlock& h, const RowView& v, int r0, int n, bool x16 = false, bool fused = false,
                 const HeadScreen* screen = nullptr);
void head_score(const Pass& ps, const HeadBlock& h);
// The logits of the vector the last prompt pass left its head (flyx_seq::head_h), in the session's own first row.
RowView kept_head_logits(flyx_seq* s, const HeadBlock& h);
// The sequences whose blocks a block drafter's layers run over together, one or several: sequence i's block is the B
// rows from i * B of df's buffers.
struct DraftGroup {
  std::span<flyx_seq* const> seq;
  int B;
  const DFlashLayerScratch& df;
  float* part;  // the attention's partials
};
// The norm after the last layer, one sequence's: its block's rows from .. from + rows into y and, stage given, into
// that launch's scratch, where the selector's GEMM (DFlashBlock::sel_hid) reads them.
struct DraftNorm {
  int from, rows;
  float* y;
  const Launch* stage;
};
// Layer j of a block drafter (DFlash2's, DFlash's, DSpark's, DSpine's) over the group's blocks: attention to each
// sequence's context and its block (both ways; causal: each row its own and those before it) and the MLP, the
// token-conditioned convolutions around both where the block has them.  A GEMM takes every row at once; what reads a
// sequence's state, or its block's other rows, launches a sequence each: the same bits for one sequence and several.
// last: what the last layer writes, a DraftNorm a sequence (none: the caller norms the rows).  context_join: the first
// layer's attention waits for it (kept_context_rows).
void block_layer(const DraftGroup& g, const DFlashBlock& b, int j, const Launch& L, bool fused,
                 std::span<const DraftNorm> last = {}, cudaEvent_t context_join = nullptr);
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
// A step of it for `rows` sequences, a row a sequence (row r: seqs.e[r]; x_base the head's width apart, x_extra
// K_extra, the candidate rows ld, scratch_add kDraftCandCap): each row's best candidate into idx_out[r], chosen at
// its sequence's position + pos_add, its confidence and margin into the sequence's prob[at] and margin[at].  A row
// is the row a launch of its sequence alone gives.
void draft_head_pick_additive_step(const HeadBlock& head, const float* x_base, const Lin& extra,
                                   const SignHead& extra_coarse, const float* extra_bias, const float* x_extra,
                                   int K_extra, float softcap, float* cand_rows, int ld, float* scratch_add, int rows,
                                   const DSparkSeqs& seqs, int pos_add, int at, int* idx_out, const Launch& L);

// Drafting works on the sequence's own buffers and scratch, on the stream of L (the sequence's, or a batch round's).
// DFlash2: one block of drafts; tree: `width` of its candidates as a tree (FLYX_DRAFT_TREE), the TreeRows with them
void draft_block(flyx_seq* s, const DFlashBlock& b, int width, const Launch& L, bool tree = false, bool fused = false);
// B rows of tokens (tok) embedded from E's table, then through E's norm where it has one and raw is false (raw:
// the table's rows alone, a DFlash block's embed_raw): out (tmp: scratch).  A block drafter's rows from the
// target's embedding, and every row of a round (regions/batch.cpp: run_batch, raw false).
void embed_block_rows(const EmbedBlock& E, const int* tok, float* tmp, float* out, int H, int B, cudaStream_t st,
                      bool raw = false);
// The input of a chain drafter's step, `rows` rows of [norm_e(embed[tok]) | norm_h(h)] (of each of `streams` streams of
// h) to out.  h null: the ring's at P->position - 1.  tmp: a packed table's embeddings.
void draft_pairs(flyx_seq* s, const EmbedBlock& E, const int* tok, const float* h, const Norm& norm_e,
                 const Norm& norm_h, int H, int rows, int streams, float* tmp, float* out, cudaStream_t st);
// Draft step `step`'s token, of its head's k best, to the step's mtok (mtp_choose), or the test oracle's.
void choose_draft(flyx_seq* s, const int* cand, const float* val, int k, int vocab, int step, cudaStream_t st);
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
PleWindow ple_window(const flyx_seq* s, const PleBlock& b);  // the block's token window in the sequence's state
void ple_layer(const Pass& ps, const PleBlock& b, bool fused = false);
void hc_layer(const Pass& ps, const HcBlock& hc, bool fused = false);
void flush_pending_hc_scatter(const Pass& ps);
// Write a pending static HC update into the streams if the next node cannot consume it.
void flush_pending_hc_write(const Pass& ps);
// A pending MoE sum left for the HC SCATTER / MIX after it (ResState::pending_moe for prefill down16, or
// ResState::pending_moe_sum for decode down_buf), written to x (moe_sum_slots_shared); nothing where none is pending.
void flush_pending_moe_sum(const Pass& ps);
// Whether a pass of plan p may keep its hyper-connection streams in bf16 (regions/hc.cpp hc_wide16_pass): the
// model has HC blocks, and every HC and PLE block of the plan is within the one-CTA-a-row kernels' shapes
// (hc_row_kernel_takes).
bool plan_takes_hc_wide16(const flyx_bmodel* m, const flyx_plan* p);
void moe_layer(const Pass& ps, const MoeBlock& f, bool fused = false);
// A round's latent MoE routed from side rows (MoeBlock::from_side) whose expert cache copies beside (expert_overlap),
// as soon as those rows are written, ahead of the mixer before it in its layer: its router, its routing and the cache's
// plan, the copies forked onto the gather stream, so that they run beside the mixer too.  Whether it launched them,
// which moe_layer then takes as they are (Pass::routed_ahead): the launches it makes itself, on the same rows.
bool moe_route_ahead(const Pass& ps, const MoeBlock& f, bool fused);
void flush_pending_post_conv(const Pass& ps, bool require_in_x = true);
// The steps of every pass ahead of node i of its plan (regions/pass.cpp: forward_nodes, forward_layer_major, a shared
// round's SharedRows::before) on the pass cur, whose residual's state is cur.res: what an earlier node left for a
// later one lands (a sublayer's pending ShortConv, a deferred scatter of the hyper-connections, a MoE layer's deferred
// sum of its routed experts' outputs and its shared expert's, a mixer's deferred WRITE) or is dropped (the rows a mix
// staged for its body) unless node i is the one that takes it, and cur is told the block of node `next`, the one that
// runs after node i and reads what it leaves (Pass::next_block, next_fused, next_moe, next_attn, next_fused_attn), or
// of none (kNoNode, regions/step_spans.h).
void before_node(Pass& cur, size_t i, size_t next, size_t mixer_end = ~size_t(0));
// A gated delta net or attention block's input projection in GGML blocks asked of L2 on the ahead stream from `blocks`
// blocks of threads (blocks_ahead), behind the kernels ps has launched so far: before_node's, as the MoE block before
// it ends (KernelOptions::mixer_ahead_blocks).  false: nothing asked (another block, weights not in GGML blocks, no
// ahead stream, a pass not on its sequence's own stream).
bool warm_mixer_in(const Pass& ps, const Block& b, int blocks);
// The node after node i of ps's plan, up to `end`, that runs next on ps's rows: a block's (FLYX_NODE_RUN) that the pass
// does not skip; else kNoNode.
size_t next_run(const Pass& ps, size_t i, size_t end);
// regions/batch_rel.cpp: a round of several sequences through relative-position attention and MoE blocks.  Their
// layers run once on every row of the round (rel_attn_layer and moe_layer on SharedRows::all, a pass with
// Pass::batch set); what reads or writes a sequence's own state runs for each sequence on its rows of that pass, in
// one launch for all of them (one_launch: the fused layers; the round's table says which sequence a row is, seq_tables)
// or a launch a sequence (the generic ones; BatchPass::own_launch):
// shortconv_seqs: the ShortConv of rows x (ldx apart; C channels from ch_off of the ShortConv state `sconv`; dyn: a
// global layer's taps, n_heads x conv a row) into out, each sequence's rows through its own window and replay as its
// own round's shortconv_pass takes them (plain decoding writes the next window, a round with drafts the replay);
// sublayer_seqs: the fused sublayer boundary (shortconv_res_mix_norm: the pending ShortConv `sc` of state `sconv`,
// the residual's step from x_src to x_dst, the bank's push, the mix by `queries` and the norm) on every row of the
// round in one launch, each sequence's rows through its own window and replay; with the round's tables only
// (BatchPass::seqs), the bank and its depth the pass's;
// rel_attn_seqs: rel_attn_prep and rel_attention on each sequence's rows of the round's projections (k_dyn, v_dyn: a
// global layer's taps; kv_conv: K's and V's ShortConv in the prep kernel, rel_attn_layer's fuse_kv_sc), its K/V
// written to and read from its own cache at its positions.  The attention's rows: float32 in the round's act (false),
// or where one launch writes every sequence's, the out projection's own input rows in the scratch (true: its 8-bit
// rows with q8_rows, else with split_rows its three bf16 parts).
void shortconv_seqs(const Pass& ps, int sconv, const float* x, int ldx, const float* w, const float* dyn, int n_heads,
                    int ch_off, int C, int conv, float* out, int ldo, bool accumulate, const float* res_src,
                    bool one_launch);
void sublayer_seqs(const Pass& ps, int sconv, const SublayerPostConv& sc, const float* x_src, float* x_dst,
                   const float* queries, int n_queries, float* mix_out, SublayerNorm norm_mode, const float* norm_w,
                   float norm_offset, float norm_eps, float* norm_y, const MoeScratch* msc, bool moe_mins);
bool rel_attn_seqs(const Pass& ps, const RelAttnBlock& a, const float* k_dyn, const float* v_dyn, bool kv_conv,
                   bool one_launch, bool q8_rows, bool split_rows);
// Whether a fused round leaves a block's post-ShortConv pending for the next sublayer boundary's kernel
// (shortconv_res_mix_norm: its buffer and its width): rel_attn_layer and moe_layer take those launches by it, and a
// round of several sequences asks it of its rows' pass (regions/batch_rel.cpp rel_one_launch).
inline bool post_conv_pends(const RowBufs& b, int H) { return b.post_out && sublayer_fits(H); }
// regions/batch_hc.cpp: a round of several sequences through a stack of hyper-connections.  Its layers run once on
// every row of the round (hc_layer, gdn_layer, attn_layer, ple_layer, mlp_layer and moe_layer on SharedRows::all, a
// pass with Pass::batch set); what reads or writes a sequence's own state runs for each sequence on its rows of that
// pass, a launch a sequence, with the launchers of a round of its own; the fused layers' on a stream a sequence
// (BatchRounds::seq_sides: forked from the round's stream and joined back, so the round's graph runs the sequences
// abreast), the generic layers' one after the other on the round's stream:
// gdn_seqs: a gated delta net after gdn_layer's in-projection of the round's rows (proj).  Each sequence's mixer on
// its rows: gdn_round into its rows of the out projection's staged input where every sequence's rows take it, else
// its convolution, gates and recurrence into its rows of the round's gdn_o; then the out projection of every row (of
// the staged rows, else as gdn_out_project runs the gated norm and it);
// attn_seqs: an attention after attn_layer's in-projections of the round's rows (an indexer's in index_proj).  Rotary
// and the K/V append of each sequence's rows at its positions, then its attention over its own cache into its float32
// rows of the round's act: through its own index keys, group scores and selection where the block has an indexer, else
// over every position; then the out projection of every row;
// ple_hash_seqs, ple_convolve_seqs: a PLE block's table rows of each sequence's tokens and their convolution into
// its rows of the wide residual, through its own token window (plain decoding writes the next window).
void gdn_seqs(const Pass& ps, const GdnBlock& g, bool fused);
void attn_seqs(const Pass& ps, const AttnBlock& a, bool fused);
void ple_hash_seqs(const Pass& ps, const PleBlock& b, const Launch* L = nullptr);
void ple_convolve_seqs(const Pass& ps, const PleBlock& b);
// The round's tables for regions/batch_rel.cpp's launches, an entry a row for each ShortConv state (the state of a
// relative attention block's visit: its K/V cache too): written for this round's sequences and sent to the device on
// the batch's stream ahead of the round (launch_batch, before the round's kernels or its graph); bp->seqs and
// seqs_dev name them.  Nothing where the model has none (BatchRounds::seq_dev).
void seq_tables(BatchRounds& B, BatchPass* bp);
// The stack of a shared round: the layers a round of several sequences runs on every row at once in one pass of
// all its rows (SharedRows::all), and the drafter beside them.  A stack's hooks are one of these, in a file of its
// own: kRelStack (regions/batch_rel.cpp: relative-position attention and MoE blocks with their AttnRes bank, and
// DSpark), kHcStack (regions/batch_hc.cpp: hyper-connections, and their MTP layer).  shared_stack gives a model the
// first whose model hook takes it, once, at open (alloc_batch keeps it: BatchRounds::stack, with what the stack's
// rounds need of the model); run_batch reaches the hooks through SharedRows, launch_batch through shares_round and
// one_launch.  Beside its hooks a stack has where its layers hand a round's rows over (Pass::batch: to
// the stack's *_seqs functions above), in launch_batch a sequence's rows of its buffers
// (slice) and its tables of a round (seq_tables).
//   model: whether a model's rounds of several sequences share on this stack: what its layers and drafter take of
//     the model's blocks.  A model with what only a stack runs (needs_stack) and no stack runs its rounds one after
//     the other.
//   target: whether a round plan's target is one a shared round of this stack runs (shares_round asks it of the
//     first sequence's, and the others' are the same nodes).
//   takes: node n (of block b) is the stack's on every row of the round, by the plan's implementation of it
//     (RegionImpl::fn on SharedRows::all).  run_batch's own blocks (the embedding, the head) and each sequence's own
//     nodes are not.
//   one_launch: whether the rows' pass of this round launches nothing on a sequence's own state a sequence at a time
//     (every such launch one for all the sequences, through the round's tables): the conditions under which the
//     layers take those launches.  launch_batch records such a pass as a graph of the rows alone (rows_apart, a
//     BatchPass::rows_graph) and counts the others (BatchRounds::by_sequence).  Null: a stack without such tables.
//   own: node k of each sequence's own state that the stack runs in one launch for all the sequences (false: each
//     sequence's own node runs).  Null: none.
//   drafts: takes sequence i's drafting, of a plan that drafts with its node 0, from that node, for the stack's
//     drafter (false: the node runs as it is).
//   draft: the stack's drafter for those sequences together, each one's drafts, their probability and their margin
//     what its own node leaves (Pass::draft_conf stays set: a round whose rows run apart runs its accept in another
//     call of run_batch than its drafting, and that call sees nothing of the drafting but what it left).
//   context: the stack's drafter's context node, `at` nodes past the plans' targets' first, for the round's
//     sequences (false for any other node).
//   abreast: the sequences' launches on their own state side by side, each past the first on a stream of its own
//     (regions/batch.cpp abreast, where its caller asks it); false: one after the other on the round's stream.
// Ahead of every node of the plans' target that a call of run_batch runs (a whole round's, or those of the call's
// part of a round that runs in parts: BatchPart), whichever the stack, the call runs forward_nodes' steps ahead of a
// round's node, but for its audits, on the stack's pass of every row (SharedRows::before: before_node); the
// sequences' drafting, ahead of the target, runs without them.  Nothing follows the last node: forward_nodes' steps
// after a pass's nodes (the joins of its side streams, what is still pending, its stages' ends) have no place in a
// shared round, whose layers leave nothing for them.
struct SharedRows;
struct SharedStack {
  bool (*model)(const flyx_bmodel* m);
  bool (*target)(const flyx_plan* p);
  bool (*takes)(const flyx_node& n, const Block* b);
  bool (*one_launch)(const BatchPass& bp);
  bool (*own)(SharedRows& sr, size_t k);
  bool (*drafts)(SharedRows& sr, size_t i);
  void (*draft)(SharedRows& sr);
  bool (*context)(SharedRows& sr, const flyx_node& n, const Block* b, size_t at);
  bool abreast;
};
// Whether a node is of the AttnRes bank or of the loop (RES_RESET, LOOP_PRELUDE, LOOP_NEXT, RES_MIX): among the
// rows' nodes (rows_node), and the relative-attention stack's (rel_takes).
bool bank_node(const flyx_node& n);
// Whether a model has what only a stack of a shared round runs: hyper-connection streams, an AttnRes bank, a QSA
// indexer, a PLE block, a DSpark drafter.
bool needs_stack(const flyx_bmodel* m);
// Whether these sequences' rounds run as one.  For every model, the plans: each sequence's request, a round's plan
// with a chain of a fixed width under the plain acceptance rule (no tree, adaptive or relaxed round), the others'
// targets the first one's nodes; FLYX_MAX_ROWS rows in all at most.  Without a stack, besides: a model with nothing
// only a stack runs, whose run_batch's own blocks take the first plan (batch_takes).  With one, besides, what every
// stack holds a shared round to.  The model: its paged weights on the device under the live decode plan, asked at
// each launch (launch_batch holds the model's residency lock): every block's object and every expert group resident
// there, none read from host memory, computed on the CPU or staged from pageable memory, which are a sequence's own
// round's on its own stream.  The first plan's target one the stack's shared round runs (SharedStack::target).  Each
// sequence: its attention reading its K/V on the device and exactly this round (no cache in tiers, in pageable
// memory, behind a QSA cache in host memory or in host memory the device reads, no row past the switch to a low-bit
// copy), its ShortConv windows on the device.  It runs before launch_batch validates the sequences.  Given: two
// sequences or more, each with a plan of its own model, the first one's model with BatchRounds.
bool shares_round(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens, int n);
// Whether a round's rows run apart from what is launched on the sequences' own state (run_batch's parts): the plan's
// target is the rows' nodes (rows_node) up to the head, then the sequences' own nodes, and its blocks between the
// embedding and the head are the stack's (SharedStack::takes) and run fused; launch_batch asks the stack's
// one_launch of the round's tables too.
bool rows_apart(const flyx_plan* p, const SharedStack& stack);
// The round's rows all together, for a call of run_batch (a whole round, or one of the three parts of a round whose
// rows run apart: each part has its own, and none sees what another kept): the pass the stack's nodes run on
// (all: every row, Pass::batch set; a block that run_batch runs row by row itself takes a pass of its own, without
// Pass::batch) and the model's stack with what it keeps through the call: the residual's state between the nodes
// as a sequence's own pass keeps it (forward_nodes' ResState), the drafter the round's drafting sequences share,
// those sequences and how they drafted.  node is the stack's takes and own hooks, drafts, draft and context are its
// hooks of those names, before is before_node on all; without a stack each does nothing, and says false.
struct SharedRows {
  explicit SharedRows(const BatchPass& bp);
  SharedRows(const SharedRows&) = delete;
  SharedRows& operator=(const SharedRows&) = delete;
  // Ahead of node k of the round's plan (all's).  (The side-stream work a layer starts for the block after it,
  // warm_side's L2 warm-ups and a relative attention's expert guesses, only a pass on its sequence's own stream
  // starts: the round's stream is not one.)
  void before(size_t k) {
    if (stack) before_node(all, k, next_run(all, k, all.p->nodes.size()));
  }
  bool node(size_t k);
  bool drafts(size_t i) { return stack && stack->drafts(*this, i); }
  void draft() {
    if (stack) stack->draft(*this);
  }
  bool context(const flyx_node& n, const Block* b, size_t at) { return stack && stack->context(*this, n, b, at); }
  const BatchPass& bp;
  const SharedStack* const stack;
  ResState res{};
  Pass all;
  const Block* drafter = nullptr;  // the stack's drafter, where sequences of the round draft with it together
  std::vector<size_t> drafting;    // those sequences
  DraftGroups drafted{};           // how many drafted together (SharedStack::draft), run_batch's answer
};
void dspark_draft(flyx_seq* s, const DSparkBlock& b, int width, const Launch& L, bool fused = false, int start = 0,
                  int total_width = -1);
// The sequences whose DSpark draft steps run together, a launch of each of a step's kernels for all of them (one
// sequence: its own draft; a group of a round of several: regions/batch_rel.cpp), and where their steps' state lies,
// a row a sequence.  Their order: the most drafts first, so that the sequences of a step are the first ones.
struct DSparkSteps {
  int n = 0;
  flyx_seq* seq[kDraftGroupSeqs]{};
  int end[kDraftGroupSeqs]{};  // each one's drafts: its steps are start .. end - 1
  // [n] rows: the last token, the Markov state (rank), the joint row (2 rank + 2 hidden), its projection (3 rank), the
  // Markov vector (rank), the Markov head's candidate scores (kDraftCandCap; one sequence whose heads are read whole:
  // the vocabulary).
  int* prev = nullptr;
  float *state = nullptr, *joint = nullptr, *jout = nullptr, *markov = nullptr, *bias = nullptr;
  // [n][rank]: the Markov embedding's rows of the last tokens.  Null (one sequence): read into its joint row.
  float* w1 = nullptr;
};
// DSpark's draft steps from `start` of sequences whose block has run.  Step 0's rows of the block's normed rows hn
// (hidden apart) and of the head's scores of them (ld apart) are the sequences' in their order; a later step's
// follow the step's before it, a row for each sequence that has the step, in their order: one sequence's step i is
// row i (the rows dspark_draft keeps in the sequence's own buffers).  Each sequence gets its draft of every step,
// its confidence and margin, what its steps alone give it.
void dspark_draft_steps(const DSparkBlock& b, const DSparkSteps& g, int start, const float* hn, float* scores,
                        const Launch& L);
// The rows DSpark's layers run on (dspark_layers): a block's or a group's, `rows` of them.  x: the residual (hidden
// apart), h: a norm's rows (hidden apart), proj: the projections (ld_proj apart), act: the attention's output (nh hd
// apart) and SwiGLU's (ld_act apart).
struct DSparkLayerRows {
  float* x;
  float* h;
  float* proj;
  int ld_proj;
  float* act;
  int ld_act;
  int rows;
};
// DSpark's layers on rows r: each layer's projections, its attention by `attend` (rotary, the K/V of the rows and the
// attention over the drafter's cache, from r.proj into r.act), the out projection and the MLP.  One sequence's block
// (dspark_draft) and a group's of a round of several (regions/batch_rel.cpp) differ in the attention alone.
void dspark_layers(const flyx_bmodel* m, const DSparkBlock& b, const DSparkLayerRows& r, const Launch& L, bool fused,
                   const std::function<void(const DSparkLayer&)>& attend);
void dspark_context(const Pass& ps, const DSparkBlock& b, bool fused = false);
// DSpark's context of R rows of the target's taps (feats, rv.ld_feats apart; or a prompt pass's paged rows: taps):
// the Markov context's mix and norm into rv.b.cx, which `ring` puts in the hidden ring, then each layer's mix and norm
// into rv.b.cx and its K and V projections into rv.b.ckv, which `cache` writes to the layer's drafter cache.  One
// sequence's pass (dspark_context) and a round of several (regions/batch_rel.cpp) differ in ring and cache alone.
void dspark_context_layers(const flyx_bmodel* m, const DSparkBlock& b, const RowView& rv, int R, const float* feats,
                           const float* const* taps, const std::function<void()>& ring,
                           const std::function<void(const DSparkLayer&)>& cache);
// A block's norm and in-projection with its adapters' first product beside it (lora_begin), the norm's float32 rows
// (rv.b.h, beside a fused producer's staged ones) theirs.
void norm_project_adapted(const RowView& rv, int R, const Norm& n, const Lin& w, int N, int H, bool fused,
                          const Adapters& l);
// Returns a shallow copy of L with side cleared whenever lora_begin owns L.side (avoiding double-recording
// L.side->fork / overwriting L.side->join when the concurrent base GEMM runs gemm_blocks_staged_runs).
Launch lora_base_launch(const Launch& L, int rank, int R);
// The same in two steps around the linears' own GEMM: lora_begin before it (u = a x, its float32 rows on the launch's
// side stream beside the GEMM), then lora_in_end after it (a prefill pass's u past kLoraEarlyRows; the join, then
// y += b u, to rv.b.proj's columns in turn, out[i] each); x, ldx and K the same to both.
void lora_begin(const RowView& rv, LoraDownMat a, int n, const float* x, int ldx, int K, int R, const Launch& L);
void lora_in_end(const RowView& rv, const Adapters& l, int linears, const int* out, const float* x, int ldx, int K,
                 int R, const Launch& L);
// gate's and up's second products in the activation's launch (swiglu_split's lora), where it takes them.
std::optional<LoraGlu> lora_in_glu(const RowView& rv, const Adapters& l, int H, int R, const Launch& L);
void mlp_layer(const Pass& ps, const MlpBlock& f, bool fused = false);
// Gemma 4's E2B / E4B: every layer's input of its own into RowBufs::pli.
void per_layer_input_layer(const Pass& ps, const PerLayerInputBlock& q);
void head(const Pass& ps, const HeadBlock& h, bool last_only);  // logits and the token choice
void draft_context(const Pass& ps, const DFlashBlock& b, bool fused = false);  // DFlash2 context K/V from the target taps
// draft_context's step on the rows the sequence's rounds kept the taps of (flyx_seq::KeptTaps): Pass::kept_chunks
// chunks of Pass::kept_rows (1..FLYX_MAX_ROWS) rows back from P->position - leave, those below P->context_end left;
// the pass's row buffers its staging (a round's, before its own rows fill them).  beside: on the pass's side stream
// (forked from its stream, the join recorded at L.side->join) where the side has the staging and the drafter is not
// DSpine's; whether it ran there.
bool kept_context_rows(const Pass& ps, const DFlashBlock& b, bool fused, int leave, bool beside = false);
void commit(const Pass& ps);  // fold the accepted rows into the recurrent state
// A tree round's tree (null: a chain round's pass).
inline const TreeRows* tree_of(const Pass& ps) { return ps.round && ps.p->tree ? ps.s->tree : nullptr; }
// After a tree round's accept: its accepted path to rows 0 .. n in every cache and buffer read after it.
void compact_path(const Pass& ps);

// regions/batch.cpp: abreast: the launches of n of a round's sequences on their own state (each(j, st): the j-th
// one's, on st), between a fork from the round's stream and a join back to it: the first one's on the round's stream,
// each other's on a stream of its own, so that the round's graph runs them side by side.  They read and write
// nothing of one another: each its rows of the round's buffers, its own state and its own scratch.  beside false, or
// a model without a stack that launches so (SharedStack::abreast: the hyper-connection stack does): one after the
// other on the round's stream.  Every round's choice of tokens (choose_tokens) and the hyper-connection stack's
// launches of a sequence (gdn_seqs, attn_seqs, its drafts).
void abreast(const BatchPass& bp, size_t n, bool beside, const std::function<void(size_t, cudaStream_t)>& each);
// own_node: node k of a round's sequence's plan (ps's) as the sequence's own round runs it, on its own buffers and
// scratch (rows_of) on stream st: a drafter's node, or a node ahead of the target, that the round does not run for
// several sequences together.
void own_node(const Pass& ps, size_t k, cudaStream_t st);
// What of a gated delta net reads or writes sequence i's own state in a round of several sequences, on its rows of
// the round's in-projection (BatchPass::v), as a round of its own runs it, on L's stream: for run_batch's own block
// (gdn_rows: the sequences one after the other on the round's stream) and the hyper-connection stack's (gdn_seqs:
// abreast).  (An attention's: attn_round_seq, for attn_rows and the stack's attn_seqs alike; a QSA layer's:
// qsa_round_seq, for attn_layer's own round and the stack's attn_seqs alike.)
// gdn_rounds_fit: whether every sequence's rows take gdn_round (gdn_layer's test for a round of its own);
// gdn_seq: gdn_round into the sequence's rows of the out projection's staged input (round), else its convolution,
// gates and recurrence into its rows of gdn_o.
bool gdn_rounds_fit(const BatchPass& bp, const GdnBlock& g);
void gdn_seq(const BatchPass& bp, size_t i, const GdnBlock& g, bool round, const Launch& L, bool fused_recur = false);
// qsa_decode_tc: what a QSA layer's rows on its decode / narrow kernel (a round's, a narrow pass's and, under
// attention=split, those of a wide prompt pass that attn_layer gives the indexed path) ask of the kernel's
// tensor-core form under L's kernel options (indexed_attention's and qsa_selected_attention's decode_tc_parts).
// attn_layer and the hyper-connection stack's attn_seq (regions/batch_hc.cpp) both ask it: a sequence's rows take
// one kernel in a round of its own and in a round of several sequences.
int qsa_decode_tc(const Launch& L);
// regions/nodes.cpp: copy a drafter tap node's rows (residual, final-normed residual, or hyper-connection stream mean)
// from `rv` into `paged_dst` (if non-null, with leading dimension `m->hidden` and slot 0) or `rv.b.feats +
// feats_offset` (with leading dimension `rv.ld_feats` and slot `n.arg0`), starting at row `skip` for `count` rows.
void run_tap(const flyx_bmodel* m, const RowView& rv, const flyx_node& n, const Block* b, int skip, int count,
             float* paged_dst = nullptr, bool hc_wide16 = false, bool res16 = false);

}  // namespace flyx::cuda
