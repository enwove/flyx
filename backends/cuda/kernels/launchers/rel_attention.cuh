// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Relative-position-bias attention: its Q, K, V and R (rel_attn_prep.cu), prompt passes (rel_attention_pass.cu) and
// rounds (rel_attention.cu).
#pragma once

#include <climits>
#include <cstddef>

#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// Optional fused K/V ShortConv parameters for rel_attn_prep in rounds (replaces 2 separate shortconv_pass launches).
struct KvShortConv {
  const float *k_w = nullptr, *v_w = nullptr;      // [kv_dim][conv]
  const float *k_dyn = nullptr, *v_dyn = nullptr;  // [rows][nkv][conv] (null for SWA)
  float* win = nullptr;
  size_t win_stride = 0;
  int in_sel = 0, next_sel = -1, skip = 0;
  float* replay = nullptr;
  size_t replay_stride = 0;
  int replay_sel = 0;
  int ch_total = 0, conv = 0;
};

// Relative-position-bias attention prep & attention (ops/attention/ref.h: l2_clip, log_pos_scale, attend_rel).
// prep: clips Q (with q_clip_w) and R (with r_clip_w), applies global log_pos_scale tau to Q & R, clips K,
// no-gamma RMSNorms V, and writes K/V to kv.slot_of(pos) (supports ring KV, binary16/FP8, and Strata low-bit copy).
void rel_attn_prep(const float* q_in, int ldq, const float* k_in, int ldk, const float* v_in, int ldv,
                   const float* r_in, int ldr, const float* q_clip_w, const float* r_clip_w, float qk_clip,
                   float rel_clip, float v_eps, int log_floor, float log_alpha, int nh, int nkv, int hd, int d_rel,
                   int rows, const DevParams* P, int pos_sel, bool is_swa, float* q_out, float* r_out, KvRef kv,
                   cudaStream_t st, int pos_add = 0, int strata_base = 0, const KvShortConv* kv_sc = nullptr,
                   bool warp_heads = false);
// Materialize Strata low-bit codes and quantization grids for positions [pos_begin, pos_end) directly from exact
// K/V planes (FP8+scales or binary16, resident GPU or GPU-accessible pinned host memory).
void materialize_strata_from_kv(KvRef kv, int nkv, int hd, int pos_begin, int pos_end, cudaStream_t st,
                                int src_base = 0);
// Precompute relative-position bias table out[r, h, dist] = dot(rel_bias[dist], r_q[r, h]) for Strata attention.
void rel_bias_table(const float* r_q, const float* rel_bias, int nh, int d_rel, int rel_extent, int rows, float* out,
                    cudaStream_t st);
// Prefill window state for windowed host-RAM staged rel_attention (mirrors FlashWindow).
struct RelWindow {
  int k_lo = 0, k_hi = INT_MAX;
  float* state = nullptr;  // [rows][nh][kFlashStateFloats(hd)]: M, L, A[hd] carried across windows
  bool first = true, last = true;
  // A prompt pass without key windows (state null) whose rows have keys beyond the bias extent: room for the rows'
  // softmax state, [rows][nh][kFlashStateFloats(hd)], with which the far key tiles run on a kernel of their own
  // (option attn_far_tiles; rel_far_pass says which passes take it).  Null: every tile on one kernel.  The same bits
  // unless far_e4m3.
  float* far_state = nullptr;
  // The far key tiles on FP8 tensor cores (an FP8 cache under option flash_fp8 in a load that keeps its K/V on the
  // device, flyx_seq::kv_on_device): each row's own far keys in e4m3 whatever pass the row is in, so other bits.
  bool far_e4m3 = false;
};
// Whether a prompt pass of `rows` rows from `position` takes the far kernel on the launch's GPU: its rows times the
// keys its last row has beyond the bias extent are the launch's attn_far_pairs or more (KernelOptions: the pairs
// from which the second launch pays on that GPU, its own table's; 0: no pass does).  With the far tiles in e4m3
// (RelWindow::far_e4m3) every pass whose last row has a far key does, so that no row's keys take the binary16
// tiles in one pass and e4m3 in another (gate 4).  A group of 16 rows without far keys takes no part in it.
bool rel_far_pass(const Launch& L, int position, int rows, int rel_extent, int window, bool e4m3);
// k_rel_round_gqa's split cap, fixed whatever the GPU and the rows of a launch (up to 2 splits/lane in
// rel_round_output): identical reduction order across GPUs and across plain vs speculative rounds (Gate 4).
constexpr int kAttnRelMaxSplits = 48;
// The splits of a round's partials with which rel_attention's kernel at head dim 128 has room for a row's far key
// tiles (option attn_round_far): its kAttnRelMaxSplits near splits and the 16 far ones after them.
constexpr int kRelRoundPartSplits = 64;
static_assert(kRoundSplits >= kRelRoundPartSplits, "a round's partials hold rel_attention's far partials too");
// Whether rel_attention, rel_attention_seqs and rel_attn_prep take a layer of nh query heads of hd dims over nkv K/V
// heads with relative keys of d_rel dims: any whole number of query heads a K/V head at attention_head_dim's head
// dims, or in a release build (FLYX_TUNE_CANDIDATES off) Inkling-2-Mini's shape alone (three query heads of 128 dims a
// K/V head, relative dim 16), whose rounds take the grouped round kernel.
bool rel_attention_fits(int nh, int nkv, int hd, int d_rel);
// Causal relative-position-bias attention with per-query sink, virtual 0 sink, optional sliding window & ring KV,
// optional prefill key windowing, and optional sigmoid(gate) multiply. out == nullptr writes fused split_out.
// q8 (a round's rows: 1..16, or a wide round's, Launch::round_rows; out == nullptr, no window state): the outputs
// in 8 bits where the output projection reads them, a warp a group of 32 within a head, not as bf16 parts.
// `partial` holds attention_partial_floats(rows, nh, hd, splits) floats.  A round's launch at head dim 128, three
// query heads a KV head and relative dim 16 over a cache of a slot a position takes a row's far key tiles on tensor
// cores (option attn_round_far) only with kRelRoundPartSplits splits or more: the far partials follow the
// kAttnRelMaxSplits near ones there.  With fewer splits every key of such a row goes to the float32 kernel: other
// bits for that row.
void rel_attention(const float* q, const float* r, KvRef kv, const float* rel_bias, const float* sink, int ld_sink,
                   const float* gate, int ld_gate, int nh, int nkv, int hd, int d_rel, int rel_extent, int window,
                   int rows, const DevParams* P, float* out, int ld_out, float* partial, int splits, const Launch& L,
                   int pos_add = 0, const RelWindow& win = {}, bool q8 = false);
// A sequence of a round of several (rel_attn_prep_seqs, rel_attention_seqs): its rows [first, first + rows) of the
// launch's row buffers, the cache its rows' K/V go to and its attention reads, its parameters, and its fused K/V
// ShortConv's window and replay buffers with their selectors (KvShortConv's win, replay, next_sel and skip).
struct RelSeq {
  KvRef kv;
  const DevParams* P = nullptr;
  float* win = nullptr;
  float* replay = nullptr;
  int first = 0, rows = 0;
  int next_sel = -1, skip = 0;
};
// rel_attn_prep of a round's rows (positions from P->position on) for several sequences in one launch.  The launch's
// table has an entry a row: entry r the RelSeq of the sequence row r belongs to (rows 0: none, the row's blocks do
// nothing).  `seqs` is the host's copy of it, `dev` the same entries in device memory, written before the launch
// runs: the kernels read their row's entry there, so their parameters name no sequence.  Row r of a sequence is
// row first + r of q_in, k_in, v_in, r_in, q_out, r_out and of kv_sc's dynamic taps, at position P->position + r,
// its K/V into its sequence's cache; kv_sc gives the weights, strides, channels and in_sel / replay_sel of the fused
// K/V ShortConv, each sequence its own window, replay, next_sel and skip.  Each row the bits rel_attn_prep gives it
// in a launch of its sequence's own.  false (nothing ran): sequences one launch does not take together (FP8 and
// binary16 caches, low-bit copies of different layouts).  What of the table picks its kernel or a launch parameter
// is part of rel_seqs_kernels.
bool rel_attn_prep_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const float* q_in, int ldq, const float* k_in,
                        int ldk, const float* v_in, int ldv, const float* r_in, int ldr, const float* q_clip_w,
                        const float* r_clip_w, float qk_clip, float rel_clip, float v_eps, int log_floor,
                        float log_alpha, int nh, int nkv, int hd, int d_rel, bool is_swa, float* q_out, float* r_out,
                        cudaStream_t st, const KvShortConv* kv_sc = nullptr);
// rel_attention of a round's rows (no prompt pass's kernels, no key windows) for several sequences in one launch of
// each of its kernels, the table as rel_attn_prep_seqs': row r of a sequence is row first + r of q, r, sink, gate,
// the partials and the output (out, or with out == nullptr the fused split_out of the launch's rows: q8 as
// rel_attention's), at position P->position + r over its sequence's keys.  Each row the bits rel_attention gives it
// in a launch of its sequence's own (the same kernels and splits; the per-head kernel with one row a block, which
// gives a row the same bits as four).  false (nothing ran; rel_attention_seqs_takes): FP8 and binary16 caches
// together; a shape rel_attention does not take; or, where a sequence's own launch would take far key tiles on
// tensor cores (option attn_round_far: rel_attention's condition), caches of a slot a position together with ring
// caches, whose launch has no far kernel.  What of the table picks its kernels or a launch parameter is part of
// rel_seqs_kernels.
bool rel_attention_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const float* q, const float* r,
                        const float* rel_bias, const float* sink, int ld_sink, const float* gate, int ld_gate, int nh,
                        int nkv, int hd, int d_rel, int rel_extent, int window, float* out, int ld_out, float* partial,
                        int splits, const Launch& L, bool q8 = false);
// rel_attention_seqs' rule, which it asks first: whether it takes the rows of table `seqs` together with these
// parameters (false where it returns false), for a caller that must know ahead of the launch (a graph of a round's
// rows: regions/batch_rel.cpp rel_one_launch).
bool rel_attention_seqs_takes(const RelSeq* seqs, int rows, int nh, int nkv, int hd, int d_rel, int rel_extent,
                              int window, int splits, const Launch& L);

// What of a table (the host's copy, `rows` entries) picks the kernels and launch parameters of rel_attn_prep_seqs
// and of rel_attention_seqs with `splits` splits: its sequences' caches' kind (FP8 or binary16, with a low-bit copy
// or without, the copy's layout, a slot a position, a ring or both kinds, the lean key loop's or not).  Tables of
// equal values launch the same kernels, to read their own entries: a caller that keeps a launch for other tables (a
// graph of a round's rows) keeps it for those.  -1: sequences neither takes together (they return false); rings
// beside caches of a slot a position, which rel_attention_seqs alone refuses where a sequence's own launch would
// take far key tiles (rel_attention_seqs_takes), have a value of their own.  A launcher of several sequences' rows
// that comes to pick a kernel or a launch parameter by something else of its table gives that a part of this value
// in the same change.
int rel_seqs_kernels(const RelSeq* seqs, int rows, int hd, int splits);

}  // namespace flyx::cuda
