// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Inkling-2's target ops: loop controllers, relative attention, short convolutions, attention residuals
// (inkling2.cu).
#pragma once

#include <climits>
#include <cstddef>

#include "backends/cuda/kernels/launchers/attention.cuh"
#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

struct MoeScratch;  // moe.cuh

// Cache per-kernel cluster feasibility for KernelOptions::sc_cluster before a sequence captures its first round.
void prepare_sublayer_clusters(int cluster);
// In-place logit scaling and softcapping: z = scale * z, then z = cap * tanh(z / cap) where cap > 0, for finite z
// (leaves -inf untouched).
void softcap_rows(float* logits, int ld, int V, int rows, float cap, cudaStream_t st, float scale = 1.f);

// Block Attention Residuals depth-wise mixing (ops/attnres/ref.h):
//   bank [n_blocks, rows, H] (may be null when n_blocks == 0), cur [rows, H], queries [n_queries, H]
//   -> out [n_queries, rows, H] (query-major so each query's output is contiguous [rows, H]).
// lean (option attn_res_lean, passes of more than 16 rows): groups of four queries the same bits from a kernel that
// fits two blocks an SM.
void attn_res_mix(const float* bank, int n_blocks, const float* cur, const float* queries, int n_queries, int rows,
                  int H, float* out, cudaStream_t st, bool lean = false);

// Cross-pass loop gate controller prep and apply (ops/attnres/ref.h):
//   prep:  cat_out [rows, 2*H] = [rmsnorm(cur, 1e-6) | rmsnorm(msg, 1e-6)]
//   apply: out [rows, H] = cur - tanh(forget) * cur + tanh(gain) * msg  (out may alias cur)
//   apply_norm: fused prefill apply + downstream rmsnorm -> y (exact k_rmsnorm 512-thread sum order)
void loop_ctrl_prep(const float* cur, const float* msg, int rows, int H, float* cat_out, cudaStream_t st);
void loop_ctrl_prep_bf16(const float* cur, const float* msg, int rows, int H, bf16* cat_out, cudaStream_t st);
void loop_ctrl_apply(const float* cur, const float* msg, const float* gain, int ld_gain, const float* forget,
                     int ld_forget, int rows, int H, float* out, cudaStream_t st, bool fast = false);
void loop_ctrl_apply_norm(const float* cur, const float* msg, const float* gain, int ld_gain, const float* forget,
                          int ld_forget, const float* norm_w, float norm_offset, float norm_eps, int rows, int H,
                          float* y, int ldy, cudaStream_t st, bf16* abuf = nullptr);
// Option loop_ctrl_up_fuse (prompt passes): whether loop_ctrl_up_apply gives gemm's bits for this up projection (gemm
// takes k_gemm_tc for it: more than 16 rows, not a round's; rank % 32 == 0, up to 128; H % 64 == 0).
bool loop_ctrl_up_apply_takes(const float* gate, const bf16* W, const float* cur, const float* msg, const float* out,
                              int rank, int rows, int H, const Launch& L);
// The up projection gate [rows][rank] -> gain | forget (W: the stacked bf16 [2 H][rank]) and loop_ctrl_apply in one
// kernel: out [rows][H] (may alias cur), the bits of gemm + loop_ctrl_apply.
void loop_ctrl_up_apply(const float* gate, const bf16* W, int rank, const float* cur, const float* msg, int rows,
                        int H, float* out, cudaStream_t st);
// loop_ctrl_apply_norm's norm on rows v [rows][H] the apply already wrote: its bits.
void loop_ctrl_norm_rows(const float* v, const float* norm_w, float norm_offset, float norm_eps, int rows, int H,
                         float* y, int ldy, cudaStream_t st, bf16* abuf = nullptr);
// The unit-RMS rows (eps 1e-6) of n inputs src[i] [rows][H] in bf16 planes dst[i] [rows][H], each
// loop_ctrl_prep_bf16's half of its input: controllers that share an input share its plane.
struct LoopPlanes {
  const float* src[2 * kLoopCtrls] = {};
  bf16* dst[2 * kLoopCtrls] = {};
};
void loop_ctrl_prep_planes(const LoopPlanes& p, int n, int rows, int H, cudaStream_t st);
// The same controllers as rounds run them (ops/attnres/ref.h loop_control): up to kLoopGates of them over the same
// rows in two launches (an attention block's q, k and v at once), with float32 inputs, weights and sums:
//   gate = down . [rmsnorm(cur, 1e-6) | rmsnorm(msg, 1e-6)]            [rank]
//   out  = cur - tanh(forget . gate) * cur + tanh(gain . gate) * msg   [H]
// A gate output is a block's 128 threads, each its inputs 128 apart in order, then the block's tree (cur's half and
// msg's half apart, each times its norm's scale); an output a warp, its lanes 32 of the rank apart, then their tree.
// A row has the same bits whatever rows and controllers run with it, and whatever outputs a gate block takes
// (loop_gate_outs).  out may be its own controller's cur; no controller's out may be another's cur or msg.  The two
// kernels are programmatic dependents of the kernels before them where L's options say (pdl): in their 8-element
// forms (H and rank multiples of 8, the rank no more than 128, aligned) they ask for their weights before they wait.
constexpr int kLoopGates = 3;
struct LoopGate {
  const float *cur = nullptr, *msg = nullptr;  // [rows][H]
  RoundWeight down, gain, forget;              // [rank][2 H], [H][rank], [H][rank]
  float* out = nullptr;                        // [rows][H]
};
// Floats of scratch a row of one controller takes: the down projection's two half sums an output, the two norms'
// sums of squares.
__host__ __device__ constexpr size_t loop_row_floats(int rank) { return 2 * size_t(rank) + 2; }
// scratch: n * rows * loop_row_floats(rank) floats.
void loop_control(const LoopGate* g, int n, int rows, int H, int rank, float* scratch, const Launch& L);
// The outputs a block of loop_control's gate kernel takes for `rows` rows of `n` controllers of this rank (down_f32:
// a controller's down matrix is in float32), 1, 2 or 4, as loop_control launches it: KernelOptions::loop_gate_outs
// where it names a count; else by the products rows * n from which a block takes two and four outputs
// (KernelOptions::loop_gate_two and loop_gate_four: the GPU's own table's, loop_gate_two and loop_gate_four in
// variants/<arch>/tables/<sku>.toml), where neither names a count two for several controllers on four rows and
// more, else one, and of either rule two at most with a down matrix in float32.  No more outputs than the rank.
int loop_gate_outs(const Launch& L, int rows, int n, int rank, bool down_f32);
// A sparse MoE's router of more than 128 outputs as rounds run it: y[r][n] = sum_k W[n][k] x[r][k], linear_f32's sums
// (below: an output a warp) bit for bit from a kernel that is a programmatic dependent of the kernel before it where
// L's options say (pdl): with 8-element chunks (K a multiple of 8, aligned) a lane asks for the weights of its chunks
// at once, before it waits for the rows.  On 128 outputs or fewer its sums are not linear_f32's (eight warps an
// output there): gemm_router leaves those routers to linear_f32.
void router_f32(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, const Launch& L);
// y[r][n] (+)= sum_k W[n][k] x[r][k] with the exact float32 values of W [N][K] (a sparse MoE's router, an
// attention sink, a dynamic-tap projection, as rounds run them): an output a warp, its lanes 32 values of K apart in
// order, then their tree; where N <= 128 an output 8 warps, each every 8th run of K, their trees summed in order.  A
// row has the same bits whatever rows run with it.
void linear_f32(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                cudaStream_t st, const Launch* L = nullptr);
// A prefill pass's float32 linear of any N (the routers of up to 128 experts moe_route_pass takes, and theirs with
// fusion=0): ops::linear on W as linear_f32 reads it, a row's bits the same in a pass of any length (numerics.md K), not
// linear_f32's.
void linear_f32_pass(const float* x, int ldx, RoundWeight W, int N, int K, float* y, int ldy, int rows, bool accumulate,
                     cudaStream_t st);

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

// Fused Inkling-2 sublayer boundary for rounds (1..16 rows, a wide round's up to FLYX_MAX_WIDE_ROWS except with the
// norm in three bf16 parts; H <= 5120):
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
struct RelSeq;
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
  // (option attn_far_tiles; rel_far_pass says which passes gain).  Null: every tile on one kernel.  The same bits.
  float* far_state = nullptr;
};
// Whether a prompt pass of `rows` rows from `position` takes the far kernel on the launch's GPU: its rows times the
// keys its last row has beyond the bias extent are the launch's attn_far_pairs or more (KernelOptions: the pairs
// from which the second launch pays on that GPU, its own table's; 0: no pass does).  A group of 16 rows without far
// keys takes no part in it.
bool rel_far_pass(const Launch& L, int position, int rows, int rel_extent, int window);
// k_rel_round_gqa's split cap, fixed whatever the GPU and the rows of a launch (up to 2 splits/lane in
// rel_round_output): identical reduction order across GPUs and across plain vs speculative rounds (Gate 4).
constexpr int kAttnRelMaxSplits = 48;
// The splits of a round's partials with which rel_attention's kernel at head dim 128 has room for a row's far key
// tiles (option attn_round_far): its kAttnRelMaxSplits near splits and the 16 far ones after them.
constexpr int kRelRoundPartSplits = 64;
static_assert(kRoundSplits >= kRelRoundPartSplits, "a round's partials hold rel_attention's far partials too");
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
// together; a head dim rel_attention does not take; or, where a sequence's own launch would take far key tiles on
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
