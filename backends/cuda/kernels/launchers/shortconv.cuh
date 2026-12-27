// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Causal depthwise short convolutions, alone and fused with the sublayer boundary after them (shortconv.cu).
#pragma once

#include <cstddef>

#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

struct MoeScratch;  // moe.cuh
struct RelSeq;      // rel_attention.cuh

// The most taps a convolution has.
constexpr int kMaxShortConv = 64;

// Cache per-kernel cluster feasibility for KernelOptions::sc_cluster before a sequence captures its first round.
void prepare_sublayer_clusters(int cluster);

// Causal depthwise short convolution with residual scaling and optional per-head dynamic taps (ops/shortconv/ref.h).
// win: [FLYX_ROUND_SLOTS][conv - 1][ch_total]; replay (rounds): [kGdnReplaySlots][replay_rows][ch_total].
// res_src (optional, when accumulate=true): read the residual to add from res_src instead of out (for ping-pong flush).
struct ShortConvLayer {
  float* win;
  float* replay;
};
void shortconv_pass(const float* x, int ldx, const float* w, const float* dyn, float* win, size_t win_stride,
                    int in_sel, int next_sel, int skip, float* replay, size_t replay_stride, int replay_sel,
                    int ch_off, int ch_total, int C, int conv, int n_heads, const DevParams* P, int rows, float* out,
                    int ldo, cudaStream_t st, bool accumulate = false, const float* res_src = nullptr,
                    bool fast = false);
void shortconv_fold(const ShortConvLayer* layers, int n, size_t win_stride, size_t replay_stride, int in_sel,
                    int out_sel, int replay_sel, int channels, int conv, const DevParams* P, int rows,
                    const int* rows_dev, bool skip_if_noop, cudaStream_t st);
// shortconv_fold of several sequences in one launch (a round of several sequences, regions/batch_rel.cpp): an entry
// a sequence, which a launch takes by value: its `n` layers (laid out alike for all of them: the strides, channels
// and conv) and its parameters; each one folded to the rows its last round accepted (its P->last_n + 1), its windows
// what shortconv_fold with rows_dev = &P->last_n writes them.  kRoundSeqs sequences at most (more: refused).
struct FoldSeq {
  const ShortConvLayer* layers;
  const DevParams* P;
};
struct FoldSeqs {
  FoldSeq e[kRoundSeqs];
};
void shortconv_fold_seqs(const FoldSeq* seqs, int n_seqs, int n, size_t win_stride, size_t replay_stride, int in_sel,
                         int out_sel, int replay_sel, int channels, int conv, bool skip_if_noop, cudaStream_t st);

// Fused Inkling-2 sublayer boundary for rounds (1..16 rows, a wide round's up to FLYX_MAX_WIDE_ROWS except with the
// norm in three bf16 parts; rows of H values where sublayer_fits(H)):
// shortconv_pass(post_raw) + residual update (+ optional res_push to bank) + attn_res_mix (+ optional rmsnorm).
// A row runs on 512 threads: one block, or on sm_90 and later a float4 row over a cluster of blocks
// (KernelOptions::sc_cluster of them).  Bit-identical to separate shortconv_pass + res_push + attn_res_mix +
// rmsnorm(_q8_split / _moe_q8; AttnQ8: rmsnorm_split's rows in 8 bits alone, for projections that all read them so).
struct SublayerPostConv {
  const float* post_raw = nullptr;
  const float* conv_w = nullptr;
  float* win = nullptr;
  size_t win_stride = 0;
  int in_sel = 0, next_sel = -1, skip = 0;
  float* replay = nullptr;
  size_t replay_stride = 0;
  int replay_sel = 0;
  int ch_off = 0, ch_total = 0, conv = 0;
  bool res_push = false;
};
// Whether shortconv_res_mix_norm takes rows of H values: up to 5,120, or in a release build (FLYX_TUNE_CANDIDATES off)
// 2,560 (Inkling-2-Mini's have 2,304).
bool sublayer_fits(int H);
enum class SublayerNorm { None, F32, MoeQ8, AttnQ8Split, AttnQ8 };
void shortconv_res_mix_norm(const SublayerPostConv& sc, const float* x_src, float* x_dst, float* bank, int n_blocks,
                            const float* queries, int n_queries, float* mix_out, SublayerNorm norm_mode,
                            const float* norm_w, float norm_offset, float norm_eps, float* norm_y, int ldy,
                            const MoeScratch* msc, bool moe_mins, const DevParams* P, int rows, int H,
                            const Launch& L);
// shortconv_res_mix_norm of a round's rows for several sequences in one launch, the table as rel_attn_prep_seqs' (an
// entry a row: the RelSeq of the row's sequence, rows 0: none, the row left alone; the host's copy and the device's,
// written before the launch runs).  Row r of a sequence is row first + r of the launch's `rows` rows: of post_raw,
// x_src, x_dst, each bank block (blocks `rows` rows apart), each query's rows of mix_out (queries `rows` rows apart)
// and the norm's outputs (norm_y, the MoE scratch's 8-bit rows, the launch's split_out rows), convolved through its
// sequence's window and replay (RelSeq::win, replay) by its next_sel and skip with its parameters; sc gives post_raw,
// the weights, the strides, in_sel, replay_sel, the channels, conv and res_push (its win, replay, next_sel and skip
// are not read).  Each row, replay row and window the bits shortconv_res_mix_norm gives in a launch of the sequence's
// own rows.  Nothing of the table picks the kernel or a launch parameter (the host checks its entries, the kernel
// reads them): the launch is the same for every table, which a caller that keeps it for other tables relies on.
void shortconv_res_mix_norm_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const SublayerPostConv& sc,
                                 const float* x_src, float* x_dst, float* bank, int n_blocks, const float* queries,
                                 int n_queries, float* mix_out, SublayerNorm norm_mode, const float* norm_w,
                                 float norm_offset, float norm_eps, float* norm_y, int ldy, const MoeScratch* msc,
                                 bool moe_mins, int H, const Launch& L);
// The blocks a float4 row of shortconv_res_mix_norm (seqs: of shortconv_res_mix_norm_seqs) runs over on this device
// under option sc_cluster = requested, for the kernel of this norm mode, query count and H: the cluster's size, or 1
// where the row takes one block (an image or a device before sm_90, a size other than 4 and 8, a kernel the device
// does not run over that many blocks).  A row that is not float4s takes one block whatever the option.
int sublayer_cluster(SublayerNorm norm_mode, int n_queries, int H, int requested, bool seqs);

// shortconv_pass of a round's rows (1..FLYX_MAX_ROWS) for several sequences in one launch, the table as
// rel_attn_prep_seqs' (an entry a row, the host's copy and the device's): row r of a sequence is row first + r of x,
// dyn, out and res_src, convolved through the sequence's own window and replay (RelSeq::win, replay) by its next_sel
// and skip, with its parameters; the other operands are shortconv_pass's.  Each row, replay row and window the bits
// shortconv_pass gives in a launch of the sequence's own.  Nothing of the table picks the kernel or a launch
// parameter: the launch is the same for every table.
void shortconv_pass_seqs(const RelSeq* seqs, const RelSeq* dev, int rows, const float* x, int ldx, const float* w,
                         const float* dyn, size_t win_stride, int in_sel, size_t replay_stride, int replay_sel,
                         int ch_off, int ch_total, int C, int conv, int n_heads, float* out, int ldo, cudaStream_t st,
                         bool accumulate = false, const float* res_src = nullptr);

}  // namespace flyx::cuda
