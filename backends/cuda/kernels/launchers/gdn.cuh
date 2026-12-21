// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Gated delta net and Mamba-2 mixers (gdn.cu, gdn_chunk.cu).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/launchers/types.cuh"

namespace flyx::cuda {

// Mamba-2's mixer (flyx_gdn_rule FLYX_GDN_RULE_SSM) runs on the same launchers, dims and buffers with ssm set: nk its
// groups, nv its heads, dk its state size; the conv's channels v | k | q (x | B | C) with bufs.conv_b, gdn_prep the
// gates alone (beta: dt; a unread), gdn_conv_prep the fused conv+gates (k_ssm_conv_gates), gdn_chunk the TF32
// tensor-core chunked SSD prefill (dk in {64, 128}, dv % 32 == 0), gdn_recur the scalar recurrence with bufs.D,
// gdn_round the sm_90+ cluster-CS fused round (k_ssm_round), ssm_round_recur the universal sm_80+ fused conv+gates+
// recur round, and gdn_gated_norm the gate then the group norm (w [nv dv]).  The bf16-only o16/all16 paths take none.
struct GdnDims {
  int nk, nv, dk, dv, ck;   // heads, head dims, conv kernel
  int tiled = 0;            // how value heads map to key heads (flyx_gdn_head_order)
  int sigmoid_output = 0;
  int ssm = 0;              // flyx_gdn_rule
  __host__ __device__ int C() const { return 2 * nk * dk + nv * dv; }
  __host__ __device__ int rep() const { return nv / nk; }  // value heads to a key head
  // The key head value head h reads; value head i (0 .. rep() - 1) of key head kh; whether h is a key head's first.
  __host__ __device__ int key_head(int h) const { return tiled ? h % nk : h / rep(); }
  __host__ __device__ int value_head(int kh, int i) const { return tiled ? i * nk + kh : kh * rep() + i; }
  __host__ __device__ bool first_of_key(int h) const { return tiled ? h < nk : h % rep() == 0; }
};

// One layer's per-row inputs of the recurrence, kept so a round can be folded
// or rewound later: pre-conv rows (rounds only; slot_stride > 0), conv value
// output (v), normalised q and k (written into by conv, normalised in place by
// gdn_prep), beta, g.  Prefill uses a single set (slot_stride == 0) where the
// leading region holds gdn_chunk's per-chunk intermediates (T, A, gam, beta).
constexpr int kGdnChunkSize = 32;
struct GdnBufs {
  float* base = nullptr;
  size_t slot_stride = 0;  // floats between slots (0 = prefill)
  int rows_cap = 0;
  GdnDims d{};
  float* qn = nullptr;     // external normalized-q scratch for rounds (never replayed); null = in-slot (prefill)
  const float* conv_b = nullptr;  // Mamba-2's conv bias [C] (null: none) and skip weights [nv] (d.ssm; a fold reads
  const float* D = nullptr;       // neither)
  __host__ __device__ size_t o_v() const {
    if (slot_stride) return size_t(rows_cap) * d.C();
    // gdn_chunk stores T and A as bf16 (2 * kChunk^2 * sizeof(bf16) = kChunk^2 floats) plus fp32 gam and beta
    // (2 * kChunk floats): 1088 floats per (chunk, head), 16-byte aligned.
    const size_t max_chunks = size_t(rows_cap + 2 * kGdnChunkSize - 2) / kGdnChunkSize;
    return max_chunks * size_t(d.nv) * (kGdnChunkSize * kGdnChunkSize + 2 * kGdnChunkSize);
  }
  __host__ __device__ size_t o_qn() const { return o_v() + size_t(rows_cap) * d.nv * d.dv; }
  __host__ __device__ size_t o_kn() const {
    return o_v() + size_t(rows_cap) * d.nv * d.dv + (slot_stride ? 0 : size_t(rows_cap) * d.nk * d.dk);
  }
  __host__ __device__ size_t o_beta() const { return o_kn() + size_t(rows_cap) * d.nk * d.dk; }
  __host__ __device__ size_t o_g() const { return o_beta() + size_t(rows_cap) * d.nv; }
  __host__ __device__ size_t floats() const { return o_g() + size_t(rows_cap) * d.nv; }
  __host__ __device__ float* qn_ptr(float* slot) const { return qn ? qn : slot + o_qn(); }
  __host__ __device__ const float* qn_ptr(const float* slot) const { return qn ? qn : slot + o_qn(); }
  static GdnBufs prefill(int rows, GdnDims dims) { return {nullptr, 0, rows, dims, nullptr}; }
  static GdnBufs round(int rows, GdnDims dims) {
    GdnBufs b{nullptr, 1, rows, dims, nullptr};
    b.slot_stride = (b.floats() + 3) / 4 * 4;
    return b;
  }
};

// Causal conv (+SiLU) of `rows` rows of `mixed` against the window of slot win_sel.
// Writes the conv output to bufs.conv (slot bufs_sel) and, for rounds (slot_stride > 0),
// copies the rows to bufs.mixed for a later fold.
// win_out_sel >= 0: write the advanced window to that slot (win_sel itself in
// prefill; kSlotNext in plain decoding), not if skip (a SkipWhen) says so.
// win: [4][ck-1][C].
// snap_sel >= 0: the window before row snap_row (0 <= snap_row <= rows) also goes to that slot.
void gdn_conv(const float* mixed, int ld_mixed, const float* conv_w, float* win, size_t win_stride, int win_sel,
              int win_out_sel, int skip, GdnBufs bufs, int bufs_sel, const DevParams* P, int rows, cudaStream_t st,
              int snap_sel = -1, int snap_row = -1, const TreeRows* tree = nullptr);  // tree: a row's last inputs
                                                                                       // are its ancestors'
// The same on a prefill pass's bf16 in-projection rows (gemm_staged_bf16): no tree, the window not skipped.
void gdn_conv(const bf16* mixed, int ld_mixed, const float* conv_w, float* win, size_t win_stride, int win_sel,
              int win_out_sel, GdnBufs bufs, int bufs_sel, const DevParams* P, int rows, cudaStream_t st,
              int snap_sel = -1, int snap_row = -1);
// q,k l2-normalised (q also * 1/sqrt(dk)); beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias).
void gdn_prep(GdnBufs bufs, int bufs_sel, const float* b, const float* a, int ld_ba, const float* A_log,
              const float* dt_bias, const DevParams* P, int rows, cudaStream_t st, int sku = -1);
void gdn_prep(GdnBufs bufs, int bufs_sel, const bf16* b, const bf16* a, int ld_ba, const float* A_log,
              const float* dt_bias, const DevParams* P, int rows, cudaStream_t st, int sku = -1);  // bf16 rows (gdn_conv's)
// gdn_conv then gdn_prep in one kernel for a prefill pass (bufs.slot_stride 0, dk <= 128, ck <= 8; else false and
// nothing launched): the bits of the two, without the raw q and k rows in memory.  r_step: rows a block takes (0 =
// the launcher's choice; any value gives the same bits).
bool gdn_conv_prep(const float* mixed, int ld_mixed, const float* b, const float* a, int ld_ba, const float* conv_w,
                   float* win, size_t win_stride, int win_sel, int win_out_sel, GdnBufs bufs, int bufs_sel,
                   const float* A_log, const float* dt_bias, const DevParams* P, int rows, cudaStream_t st,
                   int snap_sel = -1, int snap_row = -1, int r_step = 0);
bool gdn_conv_prep(const bf16* mixed, int ld_mixed, const bf16* b, const bf16* a, int ld_ba, const float* conv_w,
                   float* win, size_t win_stride, int win_sel, int win_out_sel, GdnBufs bufs, int bufs_sel,
                   const float* A_log, const float* dt_bias, const DevParams* P, int rows, cudaStream_t st,
                   int snap_sel = -1, int snap_row = -1, int r_step = 0);
// Whether the kernels take a Mamba-2 block of these dimensions (d.ssm; its state 16-byte aligned).
bool ssm_takes(const GdnDims& d);
// Recurrence over rows.  S: [4][nv][dv][dk].  Reads slot in_sel, writes slot out_sel (skip if < 0).
// out [rows, nv*dv] may be null (fold).  rows = rows_dev ? *rows_dev + 1 : rows.
// skip: a SkipWhen (true = kSkipIfNoop).
void gdn_recur(float* S, size_t s_stride, int in_sel, int out_sel, GdnBufs bufs, int bufs_sel, const DevParams* P,
               float* out, int rows, const int* rows_dev, int skip, cudaStream_t st);
// A tree round's recurrence: row r from its parent's state, every row's arithmetic gdn_recur's (where a row's parent
// is not the row before it, the slot's state again and the parent's path replayed); no state written.  False: shapes
// it does not take (gdn_recur's lanes kernel's: key dims 16 to 128, an aligned state; up to 16 rows).
bool gdn_recur_tree(const float* S, size_t s_stride, int in_sel, GdnBufs bufs, int bufs_sel, const DevParams* P,
                    float* out, int rows, const TreeRows* tree, cudaStream_t st);
// Prefill: the recurrence over `rows` rows in chunks of gdn_chunk_align()
// positions aligned to absolute positions (pos0: the position of row 0), on
// bf16 tensor cores (each product's inputs split into a high part and its
// remainder, three products) with a float32 state: reads and writes slot `sel` of S,
// writes out [rows, nv*dv].  A row's results do not depend on where the pass
// ends, and a pass that starts at a multiple of the alignment gives the bits
// of a longer pass over the same positions.  bufs: the prefill set
// (slot_stride 0); its pre-conv area holds the chunks' intermediates.  false:
// shapes it does not take (then nothing ran).
// snap_sel >= 0: the state at row snap_row (a chunk boundary inside the pass)
// also goes to that slot.
bool gdn_chunk(float* S, size_t s_stride, int sel, GdnBufs bufs, const DevParams* P, int pos0, float* out, int rows,
               cudaStream_t st, int snap_sel = -1, int snap_row = -1);
int gdn_chunk_align();
// Whether gdn_chunk takes a GDN block of these dimensions (on this device).
bool gdn_chunk_takes(const GdnDims& d);
// Whether this GPU prefills the GDN in chunks at all: the GPUs llama.cpp runs its own chunked kernel on (sm_86, 89,
// 120, 121).  Elsewhere (A100, H100, B200) llama.cpp keeps the float32 recurrence, and so does this backend: never
// coarser than llama.cpp on the same GPU.
bool gdn_chunk_device();
// The rows a prefill set needs at least, so that the intermediates fit for every pass (Qwen3.5 shapes).
int gdn_chunk_rows();
// Window after `rows` (or *rows_dev + 1) rows of bufs.mixed: slot in_sel -> slot out_sel.
void gdn_conv_fold(float* win, size_t win_stride, int in_sel, int out_sel, GdnBufs bufs, int bufs_sel,
                   const DevParams* P, int rows, const int* rows_dev, bool skip_if_noop, cudaStream_t st);
// A round's commit for every gated delta net of a sequence in two launches, not two a layer: gdn_recur (no output,
// kSkipIfNoop) and gdn_conv_fold (skip if noop) of each, the same arithmetic, with each layer's state, window and
// replay buffers from `layers` (device memory, n of them, alike: the same dims, slot strides and rows) and bufs' dims
// and slot stride. False (nothing launched): key dims the lanes kernels do not take.
struct GdnLayer {
  float* S;
  float* win;
  float* replay;
};
bool gdn_fold_layers(const GdnLayer* layers, int n, size_t s_stride, size_t w_stride, GdnBufs bufs, int in_sel,
                     int out_sel, int bufs_sel, const DevParams* P, const int* rows_dev, cudaStream_t st);
// After a tree round's accept: its replay rows (slot kSlotLast) of the accepted path to rows 0 .. n_taken, for the
// commit and rewinds.  layers non-null: all n of them (bufs: their dims and strides), else bufs' own.
void gdn_compact(const GdnLayer* layers, int n, GdnBufs bufs, const DevParams* P, const TreeRows* tree,
                 cudaStream_t st);
// y = rmsnorm(o per head, w) * silu(z)   (o: [rows, nv*dv])
void gdn_gated_norm(const float* o, const float* z, int ld_z, const float* w, float eps, float* y, int rows,
                    GdnDims d, cudaStream_t st, int sku = -1);
// A round's whole mixer between the two projections in one kernel (rows <=
// 16): gdn_conv, gdn_prep, gdn_recur with outputs and gdn_gated_norm on the
// proj rows [mixed | z | b | a], with the same bits (for Mamba-2, d.ssm:
// portable sm_90+ cluster-CS fusion k_ssm_round over CS = nv / nk in 1..8,
// dv in {32, 64, 96, 128}, CS * dv <= 512, rows 1..16 with optional tree).
// Reads window, state and buffers of slot kSlotCur; next_sel >= 0 (plain
// decoding, one row, non-tree): writes the advanced window and state to that
// slot unless P->stopped.  y null: the output goes to the split buffer (for
// gemm_presplit; q8: in 8 bits, for block weights that take 8-bit inputs).
// false: shapes it does not take (then nothing ran).
// True when gdn_round() supports this block's dimensions, row count, alignment, and input rounding.
bool gdn_round_fits(const GdnDims& d, int rows, const float* S, size_t s_stride, const Launch& L, bool q8 = false,
                    bool tree = false);
// Fused GDN/SSM round (conv + prep/gates + recur + gated norm + staging). When y is null, writes into
// split_out_slice(L, total_rows > 0 ? total_rows : rows, row_offset, vd, q8) for gemm_presplit.
bool gdn_round(const float* proj, int ld, const float* conv_w, float* win, size_t win_stride, float* S,
               size_t s_stride, int next_sel, const float* A_log, const float* dt_bias, const float* gw, float eps,
               GdnBufs bufs, const DevParams* P, int rows, float* y, const Launch& L, bool q8 = false,
               int total_rows = 0, int row_offset = 0, float* also = nullptr, const TreeRows* tree = nullptr);
// gdn_round of several sequences' rows in one launch (a round of several sequences, regions/batch.cpp): an entry a
// sequence: its parameters, its window, its state, its replay buffers (the layer's dims in each), its rows
// [first, first + rows) of proj and of the output, and its next_sel; the other operands are gdn_round's, y, also and
// the split buffer the launch's (total_rows rows of it, a sequence's at its own).  Each sequence's state, window,
// replay rows and output rows are what gdn_round gives it for its rows alone (the same bits; a stopped sequence's as
// there).  A sequence of no rows has no part in the launch.  false (nothing launched): a sequence gdn_round does not
// take (gdn_round_fits) or the kernels' table does not hold (GdnSeqs).  kRoundSeqs sequences at most, of one layer,
// their rows one after the other within total_rows (std::invalid_argument otherwise).
struct GdnSeq {
  const DevParams* P;
  float* win;
  float* S;
  GdnBufs bufs;
  int first, rows;
  int next_sel;
};
// The table a kernel of the launch takes by value: the sequences that have rows, in their order, and the layer's
// dims.  800 bytes, so that a kernel's parameters stay within the 1 KB a round graph's kernel node is priced with
// (backend.h: kGraphParamBytes).  What it holds: a gated delta net's sequences (the kernels are k_gdn_round's rule; a
// Mamba-2 block's, d.ssm with its conv bias and skip weights, stay a launch each: gdn_round), a first row and replay
// rows of 255 at most (a round's and its replay buffers': FLYX_MAX_WIDE_ROWS), a slot stride of 32 bits, a next_sel
// of 8.
struct GdnSeqs {
  struct Seq {
    const DevParams* P;
    float *win, *S;
    float *replay, *qn;    // GdnBufs::base, GdnBufs::qn
    uint32_t slot_stride;  // GdnBufs::slot_stride
    uint8_t rows_cap, first, rows;
    int8_t next_sel;
  };
  Seq e[kRoundSeqs];
  GdnDims d;
  __host__ __device__ GdnBufs bufs(int i) const {  // sequence i's replay buffers
    return GdnBufs{e[i].replay, e[i].slot_stride, e[i].rows_cap, d, e[i].qn};
  }
};
static_assert(sizeof(GdnSeqs) <= 800, "GdnSeqs: 1 KB of parameters with a kernel's others (k_gdn_round_seqs: 152)");
static_assert(FLYX_MAX_WIDE_ROWS <= UINT8_MAX, "GdnSeqs: a round's rows in 8 bits");
bool gdn_round_seqs(const GdnSeq* seqs, int n, const float* proj, int ld, const float* conv_w, size_t win_stride,
                    size_t s_stride, const float* A_log, const float* dt_bias, const float* gw, float eps, float* y,
                    const Launch& L, bool q8, int total_rows, float* also = nullptr);
// Universal Mamba-2 round fallback (every SM arch >= 80, any dv / group size): fuses gdn_conv (+ conv_b + SiLU),
// k_ssm_gates, and k_gdn_recur_lanes (+ D skip) into one PDL-overlapping kernel writing float32 out [rows, nv*dv]
// (followed by gdn_gated_norm_split / gdn_gated_norm).  Supports rows 1..16 and optional tree rounds.
bool ssm_round_recur_fits(const GdnDims& d, int rows, const float* S, size_t s_stride, const Launch& L,
                          bool tree = false, int next_sel = -1);
bool ssm_round_recur(const float* proj, int ld, const float* conv_w, float* win, size_t win_stride, float* S,
                     size_t s_stride, int next_sel, const float* A_log, const float* dt_bias, GdnBufs bufs,
                     const DevParams* P, float* out, int rows, const Launch& L, const TreeRows* tree = nullptr);
void gdn_gated_norm_split(const float* o, const float* z, int ld_z, const float* w, float eps, int rows, GdnDims d,
                          const Launch& L, bool q8 = false);
void gdn_gated_norm_split(const float* o, const bf16* z, int ld_z, const float* w, float eps, int rows, GdnDims d,
                          const Launch& L, bool q8 = false);  // z: bf16 rows (gdn_conv's bf16 overload)

}  // namespace flyx::cuda
