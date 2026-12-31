// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the files of the layers by kind (layers.cpp and the ones it names) call of each other; their nodes' own entry
// points are layers.h's.
#pragma once

#include <algorithm>
#include <stdexcept>

#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/regions/layers.h"

namespace flyx::cuda {

// layers.cpp
// Whether a fused norm of R rows of H whose staged rows only W4A4 GEMMs on w read writes them in NVFP4 alone (option
// norm_a4: rmsnorm_nvfp4 into the scratch's planes, then Launch::a4_k): a prompt pass's rows (more than 16, not a wide
// round's) on NVFP4 weights that would round rmsnorm_split's float32 rows into those planes themselves
// (prefill_rows_bf16), H within the kernel's registers.  The same bytes in the planes; no float32 rows written or read.
// Each caller passes the one GEMM that reads the norm's rows (no sibling projection, adapter or tap reads them), and
// prefill_rows_bf16 is that GEMM's own choice for K = H (NVFP4 inputs by K: backend.cpp nvfp4_inputs, gemm_prefill.cu
// w4a4), so a weight of bf16 inputs, or of a K the W4A4 kernels do not take, still gets rmsnorm_split's rows.
bool norm_a4(const Lin& w, int H, int R, const Launch& L);
// The norm of R rows of x (float32 or a prompt pass's bf16 residual) into the scratch's NVFP4 planes, and the launch
// the W4A4 GEMMs that read them take (Launch::a4_k).
template <class TIn>
Launch norm_a4_rows(const TIn* x, int ldx, const Norm& n, int R, int H, const Launch& L) {
  const Scratch& sc = *L.scratch;
  if (size_t(R) * size_t(H) > sc.abuf_cap)  // the planes hold what af32 does (scratch_carve)
    throw std::logic_error("cuda: a fused norm's rows in NVFP4 past the scratch");
  rmsnorm_nvfp4(x, ldx, n.w, n.offset, n.eps, R, H, sc.q4, sc.q4_scale, sc.q4_inv, nullptr, L.st);
  Launch a4 = L;
  a4.a4_k = H;
  return a4;
}
// Whether Lin `w` takes the direct float32 -> per-row INT8 prefill GEMM in gemm_blocks
// (gemm_blocks_i8_row_f32_takes).  A fused producer stages no 8-bit rows for such a GEMM, where they would reach it
// quantized twice (gemm_presplit's per-row repack): it writes per-row INT8 itself (rmsnorm_row_i8, swiglu_row_i8), or
// the float32 rows fusion=0's producer writes, and runs gemm (Gate 2).
bool lin_i8_row_f32_takes(const Lin& w, int K, int R, const Launch& L);
bool lin_present(const Lin& w);
// A fused prefill pass's x left staged in 8 bits by the HC MIX right before this block (HcMix's pass_up with
// next_reads_pass_q8): L.scratch's q8 [rows][hidden] and q8_scale [rows][hidden / 32] hold what blocks_stage(x, ...,
// true) would write there (k_stage_q8's bits), so the block's first GEMM on x, of 8-bit inputs, reads them as they are
// (gemm_presplit, or the staged q8_0 kernels) instead of staging x again.  (8-bit rows on more than
// FLYX_MAX_ROWS rows: rounds and the skinny producers stage only up to FLYX_MAX_ROWS, can_stage_lin.)
bool staged_pass_q8(const StagedX& x, const Pass& ps, bool fused, const Launch& L);
// What the node before left of x, taken: this block reads it or nothing does.
StagedX take_staged(const Pass& ps);
// Whether w's GEMM on x (K values a row) reads the rows the node before staged: in w's own form, where it takes them.
bool staged_for(const StagedX& x, const Lin& w, int K, int R, const Launch& L);
// W's per-row form (w_bytes of codes, then ws_bytes of scales) in the room past q8_scale's staged scales
// (i8_row_room): false where it does not hold them.
bool carve_i8_row_w(const Scratch& sc, size_t w_bytes, size_t ws_bytes, int8_t*& w_row, float*& w_rs);
// That room as a per-row INT8 GEMM's split of K (its runs' sums), with the scratch's tile counters.
I8RowSplit i8_row_split_tail(const Scratch& sc);
void capture_gather(const Pass& ps, int32_t proj, bool is_out, const float* src, int ld_src, int col_off, int cols,
                    const float* bias = nullptr);
// The captures of a block's last linear: its input rows, and its output alone where a hook wants it, computed again
// into rv.b.h, free by then.
void capture_last(const Pass& ps, int proj, const LastLin& o);
// Byte ranges asked of L2 on a side stream, from the end of the kernels this pass has launched so far, beside the
// ones it launches next; the side stream rejoins the main stream at the end of this pass (forward_nodes,
// forward_layer_major).  On the expert stream (l2_warm), or with ahead on the ahead stream from `blocks` blocks of
// threads at once: weights asked of L2 ahead of the launch that reads them (blocks_ahead).  false: nothing asked (no
// such stream: for the ahead stream a GPU before sm_90, or a model none of whose weights the GPU's table or the
// options give blocks to ask from, build_seq; no blocks given; a pass that is not on its sequence's own stream).  A
// sequence's own round asks whatever else the device runs: beside other sequences' rounds the bus has less idle time
// for the requests.
bool warm_side(const Pass& ps, const L2Ranges& r, bool ahead = false, int blocks = 0);
// A linear's round weights (Lin::round) of n values: binary16 or float32.
void add_round(L2Ranges& r, const Lin& w, size_t n);

// adapters.cpp
bool round_adapters(int R, const Launch& L);
// u ready for a consumer of its own after the linear's GEMM (lora_*_end's first step): a prefill pass's u (unscaled:
// lora_up takes the scale) where lora_begin left it, else the join with lora_begin's side stream.
void lora_ready(const RowView& rv, LoraDownMat a, int n, const float* x, int ldx, int K, int R, const Launch& L);
// y += b u: lora_up for a round, lora_up_rows for a prefill pass.
void lora_up_any(const RowView& rv, const LoraUp& up, float* y, int ldy, int R, const Launch& L);
// After their linears' GEMMs: the adapters of `linears` linears from l.b[first] that read one input x [R][K], a their
// active a's stacked: u = x a^T, then each active one's y[.][y_col[i] + n] += b u (out[i] outputs).  A relative
// attention's (RelAttnBlock::lora), whose inputs are its own (q, gate and rel the q input's; k, v and o each its own).
void lora_after(const RowView& rv, const Adapters& l, LoraDownMat a, int first, int linears, const int* out,
                const int* y_col, const float* x, int K, float* y, int ldy, int R);

// mlp.cpp
// Next block after an attention post_norm: a non-body, non-adapted MLP (or Gemma 4's MoE whose parallel MLP runs
// first on rv.b.x), compatible with norm_add_rmsnorm_split -> ResState::x_staged.
bool next_sandwich_mlp_norm(const Pass& ps, int H, int R, const Launch& L, bool fused, const Norm** out_norm,
                            bool* out_q8, bool* out_hi_only = nullptr);
// Next block after an MLP or Gemma 4 MoE post_norm: a non-body, non-adapted fused AttnBlock, compatible with
// norm_add_rmsnorm_split -> ps.res->normed.
const AttnBlock* next_sandwich_attn(const Pass& ps, int H, int R, const Launch& L, bool fused);
enum class Relu2Rows { f32, split, i8_row };
// A squared-ReLU MLP (gateless: w_gu holds up alone): x += down(relu2(up(norm(x)))); a body's
// x = down(relu2(up(x))), written, not added; beside experts down's rows into branch (x read alone, a body's too), not
// added.  Fused: the norm's rows staged for the up GEMM (norm_staged: by the block before; a body's x: the MIX
// or READ before), swiglu_split's RELU2 rows for the down GEMM (a body's where can_stage_lin takes them, as its
// SwiGLU's), the bits of the unfused calls.  A GEMM that gemm takes from float32 rows to per-row INT8
// (lin_i8_row_f32_takes) gets them fused too: rows staged in 8 bits would reach it quantized otherwise.  Never the
// GLU epilogue or the round GLU (SwiGLU's), nothing after down (open's rules).
void relu2_body(float* x, const MlpBlock& f, int R, float* h, float* proj, int ld_proj, float* act, int ld_act,
                const Launch& L, bool fused, float* branch, bool norm_staged, Relu2Rows input);
void mlp_body_impl(float* x, const MlpBlock& f, int R, float* h, float* proj, int ld_proj, float* act, int ld_act,
                   const Launch& L, bool fused, bool add16, float* branch, const float* pli, int ld_pli,
                   bool norm_staged, const Norm* next_norm, bool next_q8, bool next_hi_only = false);

// gdn.cpp
// Whether a GDN block's in-projection, in a prefill pass of R rows, writes its rows in bf16 from a Q8_0 pass
// (gemm_blocks_staged_q8_0_bf16; gdn_layer's q8_in16, which also asks for no round and no bf16 residual): one update a
// token with the gated delta net's norm (a gated delta product's rows stay float32), no adapters, one Q8_0 run.
bool gdn_q8_in16_takes(const GdnBlock& g, int H, int R, const Launch& L);

// attention.cpp
// An attention block's indexer as indexed_attention.cu's launchers take it: QSA's, or DSA's with its key
// LayerNorm, key bits and head weights' scale 1 / sqrt(dim heads).  With the rows' index_proj and proj (null: none, for
// compact_index), a DSA row's head weights are index_proj's columns after the queries (dsa_inputs) and its key proj's
// last (index_k's rows of w_in).
SparseIndex sparse_index(const AttnBlock& a, const int32_t* pos_3d, const float* index_proj = nullptr,
                         const float* proj = nullptr, int ld_proj = 0);
// A DSA indexer's inputs (backend_abi.h) for R rows from the block's normed input x_n (a body's x; else x's
// norm, here in float32 into h, a prefill pass's qbuf, free until attn_prep): its query heads index_q(LayerNorm(x_n;
// index_q_in)) (the LayerNorm in act, free until the attention) into index_proj's first heads x dim columns, and its
// head weights index_w(x_n) into the columns after them, which hold QSA's key (a DSA row's key is w_in's: index_k's
// rows).  A float index_w takes float32 inputs in passes of every length (dsa_head_weights: f32_inputs, gemm()'s
// rule).
void dsa_inputs(const RowView& rv, const AttnBlock& a, const float* x, int R);
// Runs a prefill attention kernel over the device prefix [0, from) (if any) followed by `windows` staged host windows,
// updating the window's [k_lo, k_hi), first, and last flags across launches.
template <class Window, class LaunchFn>
void run_kv_windows(const Pass& ps, const KvBuf& kb, int windows, Window& w, LaunchFn&& launch) {
  auto* s = ps.s;
  const int R = ps.rows, from = s->window_from(kb), len = s->window_len(kb), end = s->position + R;
  cudaStream_t st = ps.v.L.st;
  auto step = [&](const KvRef& kv, int k_lo, int k_hi, bool last) {
    w.k_lo = k_lo;
    w.k_hi = k_hi;
    w.last = last;
    launch(kv, w);
    w.first = false;
  };
  if (from > 0) step(kb.ref(), 0, from, false);
  for (int i = 0; i < windows; ++i) {
    const int w0 = from + i * len, w1 = std::min(end, w0 + len);
    step(s->window_before(kb, w0, w1, R, st), w0, w1, i + 1 == windows);
    s->stage_after(kb, st);
  }
}
// Strata low-bit copy attention for a round (attn_round_seq, attn_layer, and rel_attn_layer): single launch up to
// FLYX_MAX_ROWS, or 16-row strips for wide rounds (sharing a single-chunk host copy across strips via wide_strip).
void strata_round_attention(const Pass& ps, const KvBuf& kb, int nh, int nkv, int hd, float scale, const float* q,
                            const float* gate, int ld_gate, float* out, float* part, const Launch& L,
                            const RelAttnBlock* rel_blk = nullptr);
// Stage whole 16-row Strata tiles in the unused activation buffer for contiguous copies to host memory.  With
// partial_tiles, a pass that starts or ends inside a tile is staged too: the staging holds whole tiles from the tile
// of the pass's first position, a tile the pass shares with positions it does not write takes its words from the
// host first, and the flush writes those positions' words back as they were.
bool stage_strata(const Pass& ps, const KvBuf& kb, int nkv, KvRef& kv, bool partial_tiles = false);
void flush_strata(const Pass& ps, const KvBuf& kb, int nkv, const KvRef& kv);

// rel_attention.cpp
// A block's loop gate controllers run in two ways (ops/attnres/ref.h loop_control).  Rounds, and the passes of
// FLYX_MAX_ROWS rows or fewer that compute as rounds, read the exact weights, all of a block's
// controllers in two launches (loop_control).  A prefill pass of more rows runs them as linears on tensor cores from
// bf16 inputs, a block's together where apply_loop_ctrls takes them, else each by apply_loop_ctrl, as its other bf16
// linears run there: the two agree within tolerance (docs/design/numerics.md, "Not promised"), and the float32
// controllers would cost such a pass more than its bf16 linears do.
bool loop_as_round(const Pass& ps);
LoopGate loop_gate(const LoopWeights& w, const float* cur, const float* msg, float* out);
bool can_bf16_presplit(const Lin& w, int rows, int K, const Launch& L);
void apply_loop_ctrl(const float* cur, const float* msg, int rows, int H, int rank, const LoopWeights& w,
                     float* ctrl_cat, float* ctrl_gate, float* ctrl_gf, float* out, bool fused, const Launch& L);
void apply_loop_ctrl_norm(const float* cur, const float* msg, int rows, int H, int rank, const LoopWeights& w,
                          const Norm& n, float* ctrl_cat, float* ctrl_gate, float* ctrl_gf, float* y, int ldy,
                          const Launch& L, bf16* abuf = nullptr);
// A sequence's ShortConv state as a pass's kernels take it: a prompt pass writes the window it reads, plain decoding
// the next window, a round with drafts leaves its rows in the replay, which its commit folds.
struct ConvState {
  float* win;
  size_t w_stride;
  int next_sel, skip;
  float* replay;
  size_t r_stride;
  int channels;
};
ConvState conv_state(const Pass& ps, int sconv);
SublayerPostConv make_sublayer_post_conv(const Pass& ps, const PendingPostConv& pend);
// The ShortConv of the pass's rows x (ldx apart; C channels from ch_off of ShortConv state `sconv`; dyn: a global
// layer's taps, n_heads x conv a row) into out, through the sequence's window and replay: a prompt pass writes the
// window it reads (fast: shortconv_pass's kernel of option prefill_proj_fuse), plain decoding the next window, a
// round with drafts the replay.  A round of several sequences: each one's rows through its own (shortconv_seqs,
// regions/batch_rel.cpp), in one launch for all of them (one_launch: the convolution a fused layer left pending,
// flush_pending_post_conv) or a launch a sequence.
void shortconv_rows(const Pass& ps, int sconv, const float* x, int ldx, const float* w, const float* dyn, int n_heads,
                    int ch_off, int C, int conv, float* out, int ldo, bool accumulate, const float* res_src, bool fast,
                    bool one_launch);
// The residual's rows [rows][hidden] where the pass has them now (ResState::x_cur, else x).
float* residual_rows(const Pass& ps);
// The attention residuals' mix of x with the bank's states (ResState::res_n of them, a paged pass's at their own
// addresses) by each of n queries, into out [n][rows][hidden], on st.
void residual_mix(const Pass& ps, const float* x, const float* queries, int n, float* out, cudaStream_t st);
// A sublayer's end: its output `out` through its ShortConv into dst, added to the residual x, or (res_push) in its
// place once x is one of the bank's states; dst is the residual's rows from then on.
void end_sublayer(const Pass& ps, const PendingPostConv& out, float* x, float* dst, bool fast, bool one_launch);
// The rows [first, first + rows) of the pass's `total`, one sequence's, through a relative attention block's two
// kernels: q | gate | rel in proj, K's then V's rows in kv_conv, qbuf, rel_q and sink between them; at the position P
// holds + pos_add.
struct RelRows {
  const RowView& rv;
  const RelAttnBlock& a;
  int total;
  const DevParams* P;
  int first, rows;
  int pos_add = 0;
  void prep(KvRef kv, const KvShortConv* conv, int strata_base = 0, bool warp_heads = false) const;
  // The gated outputs in act (to_act), or staged for the out projection (rel_attention's null out, its q8).
  void attend(const KvRef& kv, bool to_act, int splits, const RelWindow& win = {}, bool q8 = false) const;
};
// The fused sublayer boundary of a round's rows (shortconv_res_mix_norm: the pending ShortConv `sc` of state `sconv`,
// the residual's step from x_src to x_dst, the bank's push, the mix by `queries` and the norm).  A round of several
// sequences: each one's rows through its own window and replay (sublayer_seqs, regions/batch_rel.cpp).
void sublayer_boundary(const Pass& ps, int sconv, const SublayerPostConv& sc, const float* x_src, float* x_dst,
                       const float* queries, int n_queries, float* mix_out, SublayerNorm norm_mode,
                       const float* norm_w, float norm_offset, float norm_eps, float* norm_y, const MoeScratch* msc,
                       bool moe_mins);

// hc.cpp
// The kernel that runs a hyper-connection's up projection and the mix behind it in one launch, for a round's rows or
// as few, by the weights' format: hc_up_mix (bf16) or hc_up_mix_q8 (Q8_0).  Neither: the projection's GEMM, then the
// mix.
struct HcUpMix {
  bool bf16 = false, q8 = false;
  explicit operator bool() const { return bf16 || q8; }
};
HcUpMix hc_up_mix_of(const HcBlock& hc, int R, const Launch& L);

// moe.cpp
// The table of a paged layer's expert groups for one of its projections, with the arrivals of a pass's expert cache.
ExpertGroupTable group_table(const MoeBlock& f, const ExpertMat& w, const PagedProjectionPlanes& planes);

}  // namespace flyx::cuda
