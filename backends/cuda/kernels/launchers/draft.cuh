// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Drafters: DFlash2, DSpark, DSpine, EAGLE-4 and MTP kernels, their rough heads and their context's rows (draft*.cu,
// dspark.cu, dspine.cu, eagle4.cu).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/backend_types.h"
#include "flyx/kv_storage.h"

namespace flyx::cuda {

// Draft tokens from a two-stage head (draft_head.cu): a 1-bit copy of the
// head W [N][K] (K % 128 == 0, any width: the exact scores read a candidate's bf16 row 4096 values a pass) gives
// rough scores of every token, the kDraftCands best of a row are scored exactly against the bf16 rows of W,
// and their top k (high to low, the lowest index on ties) come out as idx
// [rows][k] and val [rows][k] (val may be null).  rough: scratch of rows x
// max(N, kDraftPickFloats) floats.  For drafts only: the target verifies every one.
// kDraftCandCap: the most candidates scored exactly (the kDraftCands best and their ties).
constexpr int kDraftCands = 256, kDraftPickFloats = 1025, kDraftCandCap = 512;
struct SignHead {
  uint32_t* bits = nullptr;  // word w of row n at sign_word_at: bit j set when weight 32 w + j >= +0
  bf16* scales = nullptr;    // scale g of row n at sign_scale_at: mean |w| of weights 64 g .. 64 g + 63
};
// Tiles of 256 rows x 128 weights, each a tile's rows one after another
// (whole tiles: allocate for N rounded up to 256 rows).
__host__ __device__ inline size_t sign_word_at(int n, int w, int K) {
  return ((size_t(n >> 8) * (K / 128) + (w >> 2)) * 256 + (n & 255)) * 4 + (w & 3);
}
__host__ __device__ inline size_t sign_scale_at(int n, int g, int K) {
  return ((size_t(n >> 8) * (K / 128) + (g >> 1)) * 256 + (n & 255)) * 2 + (g & 1);
}
size_t sign_head_bytes(int N, int K);  // bits and scales
void make_sign_head(const bf16* W, int N, int K, SignHead* h, cudaStream_t st);
// One row: float32 activations on CUDA cores; two rows and more: bf16 activations on tensor cores, a row's bits the
// same at any count; exact_1row: each of several rows the bits of a launch of its own (one row's).
void gemm_sign_rough(const float* x, int ldx, const SignHead& h, int N, int K, float* y, int ldy, int rows,
                     const Launch& L, bool exact_1row = false);
// The rows as a launch of two and more scores them (bf16 activations on tensor cores), a launch of one row too: a
// row has the bits it has among several, whatever rows run with it.
void gemm_sign_rough_rows(const float* x, int ldx, const SignHead& h, int N, int K, float* y, int ldy, int rows,
                          const Launch& L);
// y[r][n] += rough(x[r], h)[n] + (bias ? bias[n] : 0) for r < rows (x ldx apart, y ldy apart), L2-caching h for small
// tables reused across steps: each row the bits of a launch of its own, whatever rows run with it.
void gemm_sign_rough_add(const float* x, int ldx, const SignHead& h, const float* bias, int N, int K, float* y,
                         int ldy, int rows, const Launch& L);
// Shared two-stage candidate-set primitives over rough [rows][ld] (ld >= max(V, kDraftPickFloats)), a row's
// candidates laid out where its rough scores were ([cap] indices, [cap] exact scores, the count): select the `want`
// best per row with their ties (kDraftCands in kDraftCandCap; more in a wider layout, as draft_pick takes them),
// score survivors against any bf16 matrix (overwrite or accumulate + bias + softcap), combine a packed dots_blocks
// candidate vector + bias + softcap, and pick top-k with prob/margin.
void draft_select_cands(float* rough, int ld, int V, int rows, const Launch& L, int want = kDraftCands,
                        int cap = kDraftCandCap);
// How many of `rows` rows a caller gives draft_select_cands at a time so that every launch scans its rows spread
// over the GPU (the partitioned selector, which takes the rows the launch's scratch holds): `rows` where one launch
// takes them all, or where no launch is partitioned.  Any split selects the same candidates for a row.
int draft_select_rows(const Launch& L, int V, int rows);
// A row's pool of candidates (4096 keys and as many indices) as the partitioned selector keeps it in the scratch's
// 8-bit staging (Scratch::q8, q8_round_cap bytes of it) between its two kernels: a session whose block drafter picks
// a round's rows at once holds FLYX_MAX_ROWS of them (RowNeeds::select_q8).
constexpr size_t kSelectPoolRowBytes = size_t(4096) * (sizeof(uint32_t) + sizeof(int));
// draft_pick from rough scores already in `rough` (rows x ld, ld >= max(V, kDraftPickFloats)): the `want` best of
// each row's V (and their ties, up to kDraftCandCap; want <= kDraftCands) scored exactly with the bf16 rows of W
// [V, K] against x, then their top k (draft_pick_topk).  EAGLE-4's candidate head, its rough scores low-rank.
void draft_pick_rough(const float* x, int ldx, const bf16* W, int V, int K, int rows, int want, int k, int* idx,
                      float* val, float* rough, const Launch& L, float* prob = nullptr, float* margin = nullptr);
void draft_score_bf16(const float* x, int ldx, const bf16* W, const float* bias, int K, int rows, float* rough, int ld,
                      bool accumulate, float softcap, cudaStream_t st, int cap = kDraftCandCap,
                      const Launch* L = nullptr);
void draft_combine_cands(const float* add, int ld_add, const float* bias, float softcap, int rows, float* rough, int ld,
                         cudaStream_t st, const Launch* L = nullptr);
void draft_pick_topk(float* rough, int ld, int rows, int k, int* idx, float* val, cudaStream_t st,
                     float* prob = nullptr, float* margin = nullptr, const DevParams* P = nullptr, int pos_add = 0,
                     const DevGen* G = nullptr, int cap = kDraftCandCap, const Launch* L = nullptr);
// A group of drafting sequences whose kernels run together, a launch of each for all of them (DSpark's draft steps;
// a round of several sequences: regions/batch_rel.cpp; kDraftGroupRows block rows, kDraftGroupSeqs sequences at
// most): each sequence's own values, an entry a sequence, which a launch takes by value.
struct DSparkSeq {
  const DevParams* P;  // its position, anchor and oracle
  const DevGen* G;     // its sampling parameters (a sampled draft's noise)
  const float* hring;  // its hidden ring
  const int* oracle;   // the test oracle's drafts by position
  int* drafts;         // its drafts, one a step
  float* prob;         // each draft's confidence and margin (null: not kept)
  float* margin;
};
struct DSparkSeqs {
  DSparkSeq e[kDraftGroupSeqs];
};
// draft_pick_topk's best candidate (k = 1) of `rows` rows, a row a sequence (row r: seqs.e[r]): chosen at that
// sequence's position + pos_add with its sampling parameters, into idx[r], its confidence and margin into the
// sequence's prob[at] and margin[at].  Each row what draft_pick_topk gives it as the one row of a launch.
void draft_pick_topk_seqs(float* rough, int ld, int rows, const DSparkSeqs& seqs, int pos_add, int at, int* idx,
                          cudaStream_t st);
// draft_pick_rough of several sequences' rows in one launch of each kernel, a row a sequence (row r of x and rough:
// seqs[r]; a draft step of sequences that draft in lockstep, regions/layers.cpp): an entry a sequence, which the
// launch takes by value: where its k best candidates and their exact scores go (idx [k], val [k]) and where the best
// one's probability and margin go.  kRoundSeqs sequences and a warp's top k (kDraftSeqsTopk) at most (more:
// refused).  The rows' candidates are selected draft_select_rows rows a launch and scored in one.  A sequence's
// candidates, their exact scores, its k best and its margin are the bits draft_pick_rough gives its row as the one
// row of a launch; its probability is 1 over a sum over its candidates in the order the selector's threads listed
// them, another order in every launch (a launch of its row alone too): the same bits where the order is the same,
// else the sum's rounding apart.
constexpr int kDraftSeqsTopk = 64;
struct PickSeq {
  int* idx;
  float* val;
  float* prob;
  float* margin;
};
struct PickSeqs {
  PickSeq e[kRoundSeqs];
};
void draft_pick_rough_seqs(const PickSeq* seqs, int n, const float* x, int ldx, const bf16* W, int V, int K, int want,
                           int k, float* rough, const Launch& L);
// k past kDraftCands (a wide walk's, up to kWalkMax): that many candidates scored exactly, as far as the rows' room
// allows.
void draft_pick(const float* x, int ldx, const SignHead& h, const bf16* W, int V, int K, int rows, int k, int* idx,
                float* val, float* rough, const Launch& L, bool exact_1row = false, float* prob = nullptr,
                float* margin = nullptr);
// The same for a head of packed GGML blocks W [V][K] (any K % 128 == 0): its 1-bit copy made from its rows as
// float32 (embed_blocks, a run of rows n0 .. n0 + n - 1 at a time: W [n][K]), and the candidates of every row
// scored in float32 from the packed rows in one launch (dots_blocks).
void make_sign_head_rows(const float* W, int n0, int n, int K, SignHead* h, cudaStream_t st);
void draft_pick_blocks(const float* x, int ldx, const SignHead& h, const BlockMat& W, int V, int K, int rows, int k,
                       int* idx, float* val, float* rough, const Launch& L, bool exact_1row = false,
                       float* prob = nullptr, float* margin = nullptr);
// The same for an NVFP4 head (Q [V][K / 2], S [V][K / 16], RS [V], as gemm_fp4 reads it; K % 64 == 0): a row's
// values as float32 are e2m1 x e4m3 (exact) times its row scale, rounded once (embed_fp4: x[r] = W[tokens[r]], a
// thread per 16 values), its 1-bit copy made from those rows (make_sign_head_rows), and the candidates of every row
// scored from the packed rows in one launch (dots_fp4: out[r ld + c] = W[idx[r ld + c]] . x[r] for c < count[r ld],
// a warp a dot, lane l the 16-value groups l, l + 32, .. in order, then a fixed tree; x read 4 floats at a time where
// ldx % 4 == 0 and x is on 16 bytes, the same bits; a row's dots its own whatever rows the launch takes).
void embed_fp4(const int* tokens, const uint8_t* Q, const uint8_t* S, const float* RS, int K, float* x, int rows,
               cudaStream_t st);
void dots_fp4(const uint8_t* Q, const uint8_t* S, const float* RS, int K, const int* idx, const int* count, float* out,
              size_t ld, int cap, const float* x, int ldx, int rows, cudaStream_t st, const Launch* L = nullptr);
void draft_pick_fp4(const float* x, int ldx, const SignHead& h, const uint8_t* Q, const uint8_t* S, const float* RS,
                    int V, int K, int rows, int k, int* idx, float* val, float* rough, const Launch& L,
                    bool exact_1row = false, float* prob = nullptr, float* margin = nullptr);

// EAGLE-4's draft tree as it grows (kernels/eagle4.cu): node u (0 the round's anchor) its token, parent, depth, path
// score and K/V slot (-1: a leaf no step continued from; else its K/V and normed output at P->position - 1 + slot);
// every candidate a step scored is a node, the frontier (front[0 .. fn - 1], one depth, slots f0 ..) the best `beam`
// of them; the frontier's tokens and the two trees its step runs with (prep for attn_prep, att for attention, by
// slot); the node on the oracle's path, and the end of the trunk: the drafter's chain (each node's best child), kept in
// the frontier so that the tree's first drafts are its chain's.
// kEagleTrunk: the chain a tree's first drafts are (Model::block_drafts of a sequential drafter, 7)
constexpr int kEagleSlots = FLYX_MAX_WIDE_ROWS, kEagleNodes = 512, kEagleBeamMax = 8, kEagleTrunk = FLYX_SEQUENTIAL_TRUNK;
struct EagleTree {
  int n, f0, fn, oracle_node, trunk_node;
  int tok[kEagleNodes], parent[kEagleNodes], depth[kEagleNodes], slot[kEagleNodes];
  float score[kEagleNodes];
  bool on_trunk[kEagleNodes];  // the root and the chain's drafts after it (trunk_node the last)
  int front[kEagleBeamMax], tokbuf[kEagleBeamMax];
  TreeRows prep, att;
};
// The root's children (its kc best candidates: cand, val, prob as draft_pick_topk gives them; kc at least beam and
// min(kMtpCands, vocab)), the anchor its root: its `beam` best and the chain's draft (mtp_choose's, by G and the
// reply's counts); then the frontier's rows: hbuf [fn][H] its parents' normed outputs (gnode [slot][H]).
void eagle_tree_start(EagleTree* t, const DevParams* P, const DevGen* G, const int* reply_count, const int* oracle,
                      const int* anchor, const int* cand, const float* val, const float* prob, int kc, int beam,
                      int vocab, const float* gnode, float* hbuf, int H, cudaStream_t st);
// A step's children of the frontier (its rows' kc best candidates each, as the root's), the best `beam` and the
// trunk's the next frontier.
void eagle_tree_grow(EagleTree* t, const DevParams* P, const DevGen* G, const int* reply_count, const int* oracle,
                     const int* cand, const float* val, const float* prob, int kc, int beam, int vocab,
                     const float* gnode, float* hbuf, int H, cudaStream_t st);
// The round's `width` drafts and their tree (TreeRows) from the nodes, the chain's first `trunk` first.
void eagle_tree_finish(const EagleTree* t, int width, int trunk, int* drafts, TreeRows* tree, cudaStream_t st);
// Gemma 4's clustered assistant head (E2B / E4B, ABI 91): the tokens of a row's top_k clusters into cand ([top_k *
// per], cluster by cluster as ranked; order: each cluster's per tokens, int32); out[i] = W[rows[i]] . x (bf16 rows,
// H wide; a warp a row, lane-strided products in ascending k, a xor tree); out[i] = ids[pos[i]].
void cluster_candidates(const int* clusters, int top_k, const int* order, int per, int* cand, cudaStream_t st);
void gather_logits(const bf16* W, int H, const int* rows, int n, const float* x, float* out, cudaStream_t st);
void map_ids(const int* pos, const int* ids, int n, int* out, cudaStream_t st);
// DFlash2 grouped dynamic causal conv; rows are one block (position = row index).
//   y (=|+=) conv(x) with coef[t][c] = base[t][c] + delta[r][t][c / group]
void grouped_conv(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H, int taps,
                  int group, float* y, int ldy, int rows, bool accumulate, cudaStream_t st);
// Fused producer form of non-accumulating grouped_conv writing straight into L's split/q8 GEMM staging buffer
// (q8 requires H % 32 == 0; hi_only omits planes 1 and 2 for 1..16-row NVFP4 consumers), bit-identical to
// grouped_conv(accumulate=false) followed by staging.
void grouped_conv_split(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H, int taps,
                        int group, int rows, const Launch& L, bool q8 = false, bool hi_only = false);
// Fused accumulating grouped_conv (y += conv(x) for all `rows` rows) + downstream RMSNorm over rows
// [norm_from, norm_from + norm_rows) into norm_y (stride ld_norm) and, when `stage` is true, L's split/q8 GEMM staging
// buffer (q8 requires H % 32 == 0; staged norm_y requires ld_norm == H; hi_only omits planes 1 and 2 for 1..16-row
// NVFP4 consumers).  Bit-identical (0 ULP) to grouped_conv(accumulate=true) followed by rmsnorm / rmsnorm_split.
void grouped_conv_add_rmsnorm(const float* x, int ldx, const float* delta, int ld_delta, const float* base, int H,
                              int taps, int group, float* y, int ldy, int rows, const float* norm_w, float norm_offset,
                              float norm_eps, int norm_from, int norm_rows, float* norm_y, int ld_norm,
                              const Launch& L, bool stage = false, bool q8 = false, bool hi_only = false);
// Candidate walk over k <= kWalkMax candidates a row; writes `width` drafts.  Uses oracle tokens when
// P->oracle_len > 0.  With G sampling (temperature > 0), each step takes the best ops::coupled_draft_score: the draft
// at position P->position + 1 + s coupled to the target's noise there; else the best score.  When prob_out or
// margin_out is non-null, writes each step's post-selector truncated softmax probability and top-2 score margin
// (for s < FLYX_MAX_ROWS).  pairs (walk_pair_floats(k) floats; null: none; a session's: flyx_seq::walk_table): where
// rank > 0, k <= kWalkPairMax and width <= FLYX_MAX_ROWS, the scores of every step's candidates after each of the step
// before's, all steps at once, then the walk over them: the same drafts, probabilities and margins, bit for bit.
void selector_walk(const DevParams* P, const int* cand, const float* unary, int k, const float* hid, int rank,
                   const bf16* pred, const bf16* succ, int width, const int* oracle, int* drafts, cudaStream_t st,
                   float softcap, int softcap_mode, const DevGen* G, float* prob_out = nullptr,
                   float* margin_out = nullptr, float* pairs = nullptr);
// The walk's table (selector_walk's pairs): step 0's scores after the anchor, then each later step's after each of
// the k candidates of the step before; none past kWalkPairMax candidates.
constexpr int kWalkPairMax = 32;
__host__ __device__ constexpr size_t walk_pair_rows(int width, int k) { return 1 + size_t(width - 1) * size_t(k); }
constexpr size_t walk_pair_floats(int k) {
  return k <= kWalkPairMax ? walk_pair_rows(FLYX_MAX_ROWS, k) * size_t(k) : 0;
}
// The candidates (k <= kWalkMax a position) as a tree of `width` drafts, best first by the selector's scores as calib
// (a device copy of the launch's flyx_tree_calibration; null: the identity) rates their edges (ops/draft/ref.h
// best_first_tree; sampling, the coupled scores), candidates at `depths` positions: drafts in chain-first order (the
// walk's chain as far as the tree reaches down it, selector_walk's), the round's TreeRows, and when not null each
// draft's own edge probability (prob_out) and a margin of 0 (margin_out).  The oracle tokens as a chain when
// P->oracle_len > 0.  pairs (walk_pair_floats(k) floats; null: none; a session's: flyx_seq::walk_table): where
// rank > 0, k <= kWalkPairMax and depths > 0, precomputes every depth's calibrated edges after each candidate of the
// depth before in parallel, then runs the best-first expansion over them: the same drafts, TreeRows, probabilities
// and margins, bit for bit.
void selector_tree(const DevParams* P, const int* cand, const float* unary, int k, const float* hid, int rank,
                   const bf16* pred, const bf16* succ, int width, int depths, const int* oracle, int* drafts,
                   TreeRows* tree, cudaStream_t st, float softcap, int softcap_mode, const DevGen* G,
                   const flyx_tree_calibration* calib = nullptr, float* prob_out = nullptr,
                   float* margin_out = nullptr, float* pairs = nullptr);
// DSpine (kernels/dspine.cu, ops/dspine/ref.h; regions/layers.cpp's dspine_block runs them between its GEMMs).
// The bridge's write after a layer: per row rms = sqrt(mean(x^2)) and xn = x / (rms + eps) (the read GEMM's input);
// the read rows' codes in place (row 0: sqrt(C) codebook[P->anchor]; else sqrt(C) u / (|u| + eps)); the messages
// from the gate | pred | prev rows [rows][3R] (m_0 = 0, m_r = sigmoid(q_r + s_{r-1} + bias) * v_{r-1}; g, when not
// null, each row's q); x_r += rms_r d_r for r >= 1 (before, when not null, x as it was).
void dspine_normalize(const float* x, int H, float eps, int rows, float* xn, float* rms, cudaStream_t st);
void dspine_codes(float* codes, int C, const bf16* codebook, const DevParams* P, float eps, int rows,
                  cudaStream_t st);
void dspine_message(const float* gates, int R, const float* bias, int rows, float* msg, float* g, cudaStream_t st);
void dspine_apply(float* x, const float* d, const float* rms, int H, int rows, float* before, cudaStream_t st);
// The walk.  For the n = rows * k candidates cand (row t's at t k): heads[i] = head[cand[i]] * nw (W null: heads holds
// the rows already, embed_blocks') and base[i] = <before_{t+1}, heads[i]>; the senders' codes (0: the anchor's, i >= 1
// candidate i - 1's); for each sender the best candidate of the row after it (pick; sv the codes' pred | prev
// [senders][2R], tg the candidates' heads through the last write [n][R], g and rms the rows' before it); the chain of
// `width` drafts from the picks (the test's oracle tokens when P->oracle_len > 0).
void dspine_heads(const int* cand, const bf16* W, const float* nw, const float* before, int H, int k, int n,
                  float* heads, float* base, cudaStream_t st);
void dspine_senders(const DevParams* P, const int* cand, const bf16* codebook, int C, int senders, float* codes,
                    cudaStream_t st);
void dspine_scores(const float* g, const float* sv, const float* bias, const float* tg, const float* base,
                   const float* rms, int R, int k, int senders, int* pick, cudaStream_t st);
// The largest rank dspine_scores takes: a sender's message (R floats) beside its FLYX_DSPINE_MAX_TOPK scores in the
// 48 KiB of shared memory a launch has without opting in, a multiple of 8 (its GEMMs' K).
constexpr int kDSpineMaxRank = (48 * 1024 / int(sizeof(float)) - FLYX_DSPINE_MAX_TOPK) / 8 * 8;
void dspine_walk(const DevParams* P, const int* cand, const int* pick, int k, int width, const int* oracle,
                 int* drafts, cudaStream_t st);
// Copy rows of x into feats at column block `slot` (taps); streams > 1 averages `streams` HC streams of x [rows, streams, H].
void tap_copy(const float* x, int H, float* feats, int ld_feats, int slot, int rows, cudaStream_t st, int streams = 1);
void tap_copy(const bf16* x, int H, float* feats, int ld_feats, int slot, int rows, cudaStream_t st);
// Gather rows [row_offset, row_offset + rows) across `n_taps` separate [*, H] tap planes into contiguous
// [rows, ld_out] output (`t * H` offset per tap). Exact float32 copy for DFlash2 context GEMM staging.
void tap_pack_rows(const float* const* taps, int n_taps, int row_offset, int rows, int H, float* out, int ld_out,
                   cudaStream_t st);
// A block drafter's taps its rounds keep (flyx_seq::KeptTaps, F floats a row, position p at row p % kept_rows):
// keep_taps the round's rows [rows, ld] at positions P->start + r (none after a round that did nothing, P->noop);
// kept_taps_rows those of positions P->position - back + r into out [rows, ld_out], zeros below P->context_end.
// Exact float32 copies.
void keep_taps(const float* taps, int ld, int F, int rows, const DevParams* P, float* kept, int kept_rows,
               cudaStream_t st);
void kept_taps_rows(const float* kept, int kept_rows, int F, const DevParams* P, int back, int rows, float* out,
                    int ld_out, cudaStream_t st);
// P->context_end = max(P->context_end, P->position - leave) (the context step ran on every row before the last
// `leave`), or min(P->context_end, pos) (the rows from pos on are gone: a rewind).
void kept_context_end(DevParams* P, int leave, cudaStream_t st);
void kept_context_below(DevParams* P, int pos, cudaStream_t st);
// Stacked drafter context K/V destination (binary16, FP8, or NVFP4): layer l's data starts at byte offset
// l * layer_bytes and its per-(position, KV head) float32 scales at float offset l * scale_layer_stride.
struct DraftCtxCache {
  void* k = nullptr;
  void* v = nullptr;
  float* ks = nullptr;
  float* vs = nullptr;
  size_t layer_bytes = 0;
  size_t scale_layer_stride = 0;
  int ring = 0;
  kv_storage::KvFormat fmt = kv_storage::KvFormat::binary16;
  bool host_writes = false;
};
// Draft context K/V: kv rows [rows, layers * 2 * nkv * hd] = per layer [k | v]; k -> rmsnorm -> rope -> dst.k[layer][slot],
// v -> dst.v[layer][slot] in dst.fmt (binary16 saturating at +-65504, FP8 e4m3 + per-head scale, or NVFP4 e2m1 +
// block-16 e4m3 scale + per-head row inv matching k_attn_prep).  ring > 0: slot = pos % ring (sliding-window DFlash2
// context ring; rotary still uses logical pos).  kPosKept: the rows at positions below P->context_end write nothing.
// L (optional): launched as a programmatic dependent under KernelOptions::pdl (preloading static k_norms and rotary
// inverse frequencies before pdl_wait(), then calling pdl_trigger()).
void draft_ctx_kv(const float* kv, int ld, const float* k_norms, float eps, double theta, int layers, int nkv, int hd,
                  int rows, const DevParams* P, int pos_sel, bool skip_if_noop, const DraftCtxCache& dst,
                  cudaStream_t st, const Launch* L = nullptr);
void draft_ctx_kv(const float* kv, int ld, const float* k_norms, float eps, double theta, int layers, int nkv, int hd,
                  int rows, const DevParams* P, int pos_sel, bool skip_if_noop, kv16* dK, kv16* dV,
                  size_t layer_stride, cudaStream_t st, int ring = 0, const Launch* L = nullptr);
// draft_ctx_kv of several sequences' rows in one launch (a round of several sequences, regions/batch_rel.cpp): an
// entry a sequence, which a launch takes by value: its parameters, its rows [first, first + rows) of kv, its caches
// with their layer stride and ring; the other operands are draft_ctx_kv's.  Each sequence's cache rows what
// draft_ctx_kv writes for its rows alone.  kRoundSeqs sequences at most (more: refused).
struct CtxKvSeq {
  const DevParams* P;
  kv16* dK;
  kv16* dV;
  size_t layer_stride;
  int first, rows, ring;
};
struct CtxKvSeqs {
  CtxKvSeq e[kRoundSeqs];
};
void draft_ctx_kv_seqs(const CtxKvSeq* seqs, int n, const float* kv, int ld, const float* k_norms, float eps,
                       double theta, int layers, int nkv, int hd, int pos_sel, bool skip_if_noop, cudaStream_t st,
                       const Launch* L = nullptr);

// ---- MTP drafter ------------------------------------------------------------------
constexpr int kHring = 64;  // target hidden kept for the last kHring positions (MTP input after a rollback)

// MTP input rows: cat[r] = [rmsnorm(E[tokens[r]]) * (offset + we) | rmsnorm(h_r) * (offset + wh)] with
// h_0 = h0 if given, else hring[base - 1]; h_r = hn[r - 1] for r > 0 (base from P, PosSel).
// emb (E null): the rows' embeddings already looked up, [rows, H] (embed_blocks).
// streams > 1: HC mode writing rows * streams output rows of [norm_emb(e_r) | norm_hidden_c(h_{r,c})] starting at row_offset.
void mtp_gather(const DevParams* P, int pos_sel, bool skip_if_noop, const float* h0, const float* hring,
                const float* hn, int ldh, const int* tokens, const bf16* E, const float* emb, const float* we,
                const float* wh, float offset, float eps, int H, int rows, float* cat, cudaStream_t st,
                int streams = 1, int row_offset = 0);
// mtp_gather of several sequences' rows in one launch (EAGLE-4's draft step of the sequences that draft in lockstep
// and its context of a round's rows: regions/layers.cpp, regions/batch.cpp): an entry a sequence, which the launch
// takes by value: its parameters, its ring, its rows' tokens and its rows [first, first + rows) of the launch's h0,
// hn, emb and cat (h0: null, the ring's; else a row a sequence's first row, ldh apart as hn's); the other operands
// are mtp_gather's.  Each sequence's rows of cat what mtp_gather writes for its rows alone.  kRoundSeqs sequences at
// most (more: refused).
struct GatherSeq {
  const DevParams* P;
  const float* hring;
  const int* tokens;
  int first, rows;
};
struct GatherSeqs {
  GatherSeq e[kRoundSeqs];
};
void mtp_gather_seqs(const GatherSeq* seqs, int n, int pos_sel, bool skip_if_noop, const float* h0, const float* hn,
                     int ldh, const bf16* E, const float* emb, const float* we, const float* wh, float offset,
                     float eps, int H, float* cat, cudaStream_t st);
// hring[(base + r) % kHring] = hn[r] for the last kHring of `rows` rows.
void hring_put(const DevParams* P, int pos_sel, bool skip_if_noop, const float* hn, int ldh, int rows, float* hring,
               int H, cudaStream_t st);
// hring_put of several sequences' rows in one launch, an entry a sequence as draft_ctx_kv_seqs': its parameters, its
// rows [first, first + rows) of hn and its ring, which holds what hring_put writes for its rows alone.
struct HringSeq {
  const DevParams* P;
  float* hring;
  int first, rows;
};
struct HringSeqs {
  HringSeq e[kRoundSeqs];
};
void hring_put_seqs(const HringSeq* seqs, int n, int pos_sel, bool skip_if_noop, const float* hn, int ldh, int H,
                    cudaStream_t st);
// out = the hidden row 0 of mtp_gather reads: h0, else hring's at base - 1 (EAGLE-4's residual of a draft step).
void pair_hidden(const DevParams* P, int pos_sel, const float* h0, const float* hring, int H, float* out,
                 cudaStream_t st);
// pair_hidden of several sequences in one launch, mtp_gather_seqs' entries and h0: row `first` of out (rows H apart)
// what pair_hidden writes for the sequence alone, the hidden its first row of mtp_gather_seqs reads.  A sequence of
// no rows has no part in the launch.
void pair_hidden_seqs(const GatherSeq* seqs, int n, int pos_sel, const float* h0, int ldh, int H, float* out,
                      cudaStream_t st);
// Test hook: mtok[step + 1] = oracle[P->position + 1 + step] when P->oracle_len > 0.
void mtp_oracle(const DevParams* P, const int* oracle, int step, int* mtok, cudaStream_t st);
// Draft step `step`'s token, mtok[step + 1], from the head's k best (k <= min(ops::kMtpCands, vocab); cand, val: best
// first): ops::draft_choice with the reply's penalties (reply_count and the drafts before it), G's sampling and the
// noise at the draft's position P->position + 1 + step; a candidate outside [0, vocab) is read as none.
void mtp_choose(const DevParams* P, const DevGen* G, const int* reply_count, const int* cand, const float* val, int k,
                int vocab, int step, int* mtok, cudaStream_t st);
// mtp_choose and mtp_oracle of several sequences in one launch each (a draft step of the sequences that draft in
// lockstep, regions/layers.cpp): an entry a sequence, which a launch takes by value: its parameters, its sampling,
// its reply's counts, its candidates and their scores, its oracle and its chain's tokens; k, vocab and step are the
// launch's.  Each sequence's mtok[step + 1] what mtp_choose, then mtp_oracle, writes for it alone.  kRoundSeqs
// sequences at most (more: refused).
struct ChooseSeq {
  const DevParams* P;
  const DevGen* G;
  const int* reply_count;
  const int* cand;
  const float* val;
  const int* oracle;
  int* mtok;
};
struct ChooseSeqs {
  ChooseSeq e[kRoundSeqs];
};
static_assert(sizeof(ChooseSeqs) <= 1012,
              "ChooseSeqs: 1 KB of parameters with a kernel's others (k_mtp_choose_seqs: 12)");
void mtp_choose_seqs(const ChooseSeq* seqs, int n, int k, int vocab, int step, cudaStream_t st);
void mtp_oracle_seqs(const ChooseSeq* seqs, int n, int step, cudaStream_t st);
// A round's given drafts: drafts[i] = oracle[P->position + 1 + i] (0 past P->oracle_len), i < width.
// dst = *P with its position add further on: a wide round's rows a..a+15 run as the round's rows 0..15 of a pass
// at P->position + a (attention_strata takes up to FLYX_MAX_ROWS rows).
void shift_params(const DevParams* P, DevParams* dst, int add, cudaStream_t st);
void given_drafts(const DevParams* P, const int* oracle, int width, int* drafts, cudaStream_t st);
void copy_ints(const int* src, int* dst, int n, cudaStream_t st);
// copy_ints of several sequences in one launch (the tokens of a draft step's sequences side by side, for the rows of
// a packed table: regions/layers.cpp): an entry a sequence, which the launch takes by value; each sequence's dst what
// copy_ints writes it.  kRoundSeqs sequences at most (more: refused).
struct IntsSeq {
  const int* src;
  int* dst;
  int n;
};
struct IntsSeqs {
  IntsSeq e[kRoundSeqs];
};
void copy_ints_seqs(const IntsSeq* seqs, int n, cudaStream_t st);

// ---- DSpark drafter kernels (dspark.cu) -----------------------------------------------------
// Maximum feature_tap planes passed by value to dspark_ctx_mix_norm_taps.
constexpr int kMaxPagedTaps = 32;
// Weighted sum of n_taps tapped features [rows, ld_feats] -> RMSNorm -> out [rows, H].
void dspark_ctx_mix_norm(const float* feats, int ld_feats, const float* mix, const float* norm_w, float eps, int n_taps,
                         int rows, int H, float* out, cudaStream_t st);
// Paged variant of dspark_ctx_mix_norm reading separate [rows, H] tap planes with identical FMA/sum order.
void dspark_ctx_mix_norm_taps(const float* const* taps, const float* mix, const float* norm_w, float eps, int n_taps,
                              int rows, int H, float* out, cudaStream_t st);
// Initialize DSpark draft block: row 0 = rmsnorm(anchor_emb, tok_norm), rows 1..B-1 = mask_embd[0..B-2],
// *prev_out = P->anchor, state_out[0..markov_rank) = 0.
void dspark_prep_block(const DevParams* P, const float* anchor_emb, const float* tok_norm_w, float eps,
                       const float* mask_embd, int B, int H, float* dx, int* prev_out, float* state_out,
                       int markov_rank, cudaStream_t st);
// Non-causal block-uniform attention over context [max(0, P->position - window + 1), P->position) plus B block rows.
void dspark_block_attention(const float* q, const kv16* Kc, const kv16* Vc, int nh, int nkv, int hd, int B, int window,
                            float scale, const DevParams* P, float* out, int ld_out, float* partial, int splits,
                            const Launch& L, int ring = 0);
// The blocks of several sequences in one launch of each kernel (a group of a round's sequences that draft together,
// regions/batch_rel.cpp): the sequences' block rows one after the other in the launch's rows, an entry a sequence,
// which a launch takes by value: its parameters, its rows of the launch (first, rows) and, for a layer's attention,
// its drafter cache of that layer, the layer's window, the cache's ring and sink.  A sequence's rows are what the
// launches of that sequence alone give.
struct DSparkBlockSeq {
  const DevParams* P;
  kv16* K;
  kv16* V;
  int first, rows;
  int window, ring, sink;
};
struct DSparkBlockSeqs {
  int n;
  DSparkBlockSeq e[kDraftGroupSeqs];
};
// Sequence i's anchor (its P->anchor) into tokens[i]: the rows of the anchors' embedding.
void dspark_anchors(const DSparkBlockSeqs& seqs, int* tokens, cudaStream_t st);
// dspark_prep_block of every sequence's block: its rows of dx (from row `first`), from anchor_emb's row i (ld_emb
// apart), with prev_out[i] and state_out's row i (markov_rank apart).
void dspark_prep_block_seqs(const DSparkBlockSeqs& seqs, const float* anchor_emb, int ld_emb, const float* tok_norm_w,
                            float eps, const float* mask_embd, int H, float* dx, int* prev_out, float* state_out,
                            int markov_rank, cudaStream_t st);
// attn_prep of every sequence's block rows (qkv's rows [q heads | k | v] at the column offsets, the rotary over the
// whole head): a sequence's row at its position + (the row within its block), q into q_out's rows, K and V into the
// sequence's binary16 cache (saturating; its ring's slot where it has one).
void dspark_attn_prep_seqs(const float* qkv, int ld, int q_off, int k_off, int v_off, const float* q_norm,
                           const float* k_norm, float norm_offset, float eps, double theta, int nh, int nkv, int hd,
                           const DSparkBlockSeqs& seqs, float* q_out, cudaStream_t st);
// dspark_block_attention of every sequence's block rows, each over its own cache from its own position; q, out and
// partial hold the launch's rows.
void dspark_block_attention_seqs(const float* q, int nh, int nkv, int hd, const DSparkBlockSeqs& seqs, float scale,
                                 float* out, int ld_out, float* partial, int splits, const Launch& L);
// The draft steps' kernels take `rows` sequences in a launch, a row a sequence (row r: seqs.e[r]; the sequences'
// state, joint and Markov rows one after the other): a row is what a launch of that sequence alone gives.
// Pack the Markov RNN's input rows [state (Rk) | w1_row (Rk, untouched if w1_rows is null) | hidden (H) | f_rnn (H:
// the sequence's hidden ring at its position - 1)] into joint_out, 2 Rk + 2 H a row.
void dspark_markov_pack(const DSparkSeqs& seqs, int rows, const float* state, const float* w1_rows,
                        const float* hidden, int Rk, int H, float* joint_out, cudaStream_t st);
// Markov RNN gate update: joint = joint_out + joint_bias -> update state [rows][Rk] in place and write markov_out
// [rows][Rk] (joint_out 3 Rk a row).
void dspark_markov_gate(const float* joint_out, const float* joint_bias, int Rk, float* state, float* markov_out,
                        int rows, cudaStream_t st);
// Combine base + bias + w2_b (nullable), apply optional softcap, write to out (may alias base).
void dspark_combine_logits(const float* base, const float* bias, const float* w2_b, int V, float softcap, float* out,
                           cudaStream_t st);
// Commit each sequence's picked token prev_tok[r] (or its oracle's when its P->oracle_len > 0) to its drafts[step]
// and prev_tok[r].
void dspark_pick_step(const DSparkSeqs& seqs, int rows, int step, int* prev_tok, cudaStream_t st);

}  // namespace flyx::cuda
