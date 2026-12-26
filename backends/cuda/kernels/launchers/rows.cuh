// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Row operations between the GEMMs: norms, embedding, activations, residual adds, K/V rows moved (rows.cu).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backends/cuda/kernels/launchers/kv.cuh"
#include "backends/cuda/kernels/launchers/types.cuh"
#include "flyx/backend_types.h"

namespace flyx::cuda {

struct MoeScratch;  // moe.cuh

// y = x * rsqrt(mean(x^2) + eps) * (offset + w) per row.  y may be x (ldy == ldx: the rows normed in place); x and y
// do not overlap otherwise.
void rmsnorm(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows, int n,
             cudaStream_t st);
// The same of bf16 rows (a prefill pass's bf16 residual): the values of the float32 rows they convert to.
void rmsnorm(const bf16* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows, int n,
             cudaStream_t st);
// rmsnorm of 1..kDraftGroupRows rows picked from x (a group's drafts among its block rows): y's row r is the norm of
// x's row at[r] (host memory), rmsnorm's bits.
void rmsnorm_rows(const float* x, int ldx, const int* at, const float* w, float offset, float eps, float* y, int ldy,
                  int rows, int n, cudaStream_t st);

// x[r] = E[tokens[r]] for r < rows.
void embed(const int* tokens, const bf16* E, int H, float* x, int rows, cudaStream_t st);
void embed(const int* tokens, const bf16* E, int H, bf16* x, int rows, cudaStream_t st);  // bf16 rows, as they are
// tokens = [P.anchor, fill...] when fill >= 0, else [P.anchor, drafts[0..rows-1)]
void build_rows(const DevParams* P, const int* drafts, int fill, int* tokens, int rows, cudaStream_t st);

// out = act(a) * b, a and b are column blocks of the same rows (act: an MLP block's, flyx_moe_act FLYX_MOE_SWIGLU
// for SiLU or FLYX_MOE_GELU_TANH for GELU's tanh form; device.cuh glu_act; exact: binary32 situ_exact::situ for
// FLYX_MOE_SWIGLU matching CPU dense Q4_K MLP at 0 ULP).  FLYX_MOE_RELU2: no gate, out = relu(a)^2 of the rows' one
// block (a gateless shared expert's, or a squared-ReLU MLP's), limit > 0 its act_limit (device.cuh relu2).
void swiglu(const float* gu, int ld, int I, float* out, int ld_out, int rows, cudaStream_t st,
            int act = FLYX_MOE_SWIGLU, bool exact = false, float limit = 0.f);
// The same rows on L.st, launched as a programmatic dependent of the kernel before where opts(L).pdl is set (as
// swiglu_split launches them; float4 k_swiglu_vec4 / k_relu2_4 when aligned in fours, else k_swiglu): the same bits.
void swiglu(const float* gu, int ld, int I, float* out, int ld_out, int rows, const Launch& L, int act,
            bool exact = false, float limit = 0.f);
// x = (x + rmsnorm(y) (offset + w)) * scale (scale null: 1; on the device), n values of each of `rows` rows: a norm
// after a projection, before the residual add (Gemma's), and its layer scalar.
void norm_add(float* x, int ldx, const float* y, int ldy, const float* w, float offset, float eps,
              const float* scale, int rows, int n, cudaStream_t st);
// The same rows on L.st, launched as a programmatic dependent of the kernel before where opts(L).pdl is set
// (preloading static w ahead of pdl_wait() and firing pdl_trigger() after; x, y, and scale read strictly after): the
// same bits.
void norm_add(float* x, int ldx, const float* y, int ldy, const float* w, float offset, float eps,
              const float* scale, int rows, int n, const Launch& L);
// x = (x + rmsnorm(y) (post_offset + post_w)) * scale (scale null: 1; on the device), then stages
// rmsnorm(x) (next_offset + next_w) for the next GEMM (as rmsnorm_split does; also non-null: float32 normed rows
// beside the staged ones; hi_only: for 1..16-row NVFP4 GEMMs that read plane 0 alone, omit planes 1 and 2).
// Bit-identical to norm_add followed by rmsnorm_split for every row count.
void norm_add_rmsnorm_split(float* x, int ldx, const float* y, int ldy, const float* post_w, float post_offset,
                            float post_eps, const float* scale, const float* next_w, float next_offset,
                            float next_eps, int rows, int n, const Launch& L, bool q8 = false, float* also = nullptr,
                            bool hi_only = false);
// Whether a sandwich norm whose staged rows are 8-bit is that one launch and not norm_add then rmsnorm_split: n % 32
// == 0 and either n up to kSandwichQ8 (the fused kernel's one block a row writes the row's codes 512 values after
// 512; the two launches give a wider row a block every 512 values, side by side), or a round of one row (round_rows;
// 0: a prompt pass's) up to round_most wide (KernelOptions::round_sandwich_q8, the GPU's own table's: one row has
// few blocks to run and a launch's start to save).  The table's width was timed on the main model's layers one row
// a round: a drafter's layers and a round of several sequences ask with round_rows 0.
inline constexpr int kSandwichQ8 = 2048;
bool sandwich_q8_takes(int n, int round_rows, int round_most);
// x *= s, n values of each of `rows` rows, each the float32 product (none at s = 1): an embedding's scale; on a Launch,
// launched after the kernel before it (launch_dependent), an adapter's (lora_down's) on its GEMM's product.
void scale_rows(float* x, int ld, int n, float s, int rows, cudaStream_t st);
void scale_rows(float* x, int ld, int n, float s, int rows, const Launch& L);
// Gemma 4's per-layer inputs (E2B, E4B, ABI 91): over each of a row's `layers` dim-wide slices, pli = (rmsnorm(y)
// (offset + w) + pli * table_scale) * mix, y the row's projection already scaled, pli its table row (in place).
void per_layer_inputs(const float* y, int ldy, float* pli, int ldp, int layers, int dim, const float* w, float offset,
                      float eps, float table_scale, float mix, int rows, cudaStream_t st);
// g = act(g) * p, dim values a row (act as swiglu's): an MLP's per-layer gate over its layer's input.
void per_layer_gate(float* g, int ldg, const float* p, int ldp, int dim, int act, int rows, cudaStream_t st);
// Each of n values of `rows` rows x [rows][ld] rounded to bf16 in place (the generic regions' rows where a fused
// producer keeps bf16 ones: prefill_rows_bf16, layers.cpp); add_rows_bf16: x + y first, the float32 sum rounded
// once (a bf16 residual's add, as gemm_staged_bf16's accumulate makes it); add_rows: x + y in float32, each sum
// rounded once (__fadd_rn), kept in float32 (a latent MoE's MLP beside its experts added after them: moe_layer).
void round_rows_bf16(float* x, int ld, int n, int rows, cudaStream_t st);
void add_rows_bf16(float* x, int ld, const float* y, int ldy, int n, int rows, cudaStream_t st);
void add_rows(float* x, int ld, const float* y, int ldy, int n, int rows, cudaStream_t st);
// After a tree round's accept, the accepted path's rows to rows 0 .. n_taken, so what runs after sees a chain: the
// round's K/V slots P->start + taken[d] -> P->start + d of every cache in the table (bytes a position: row_bytes;
// e4m3 caches' scales too), and per-row buffers rows taken[d] -> d (`words` 32-bit words a row, stride ld words).
// Nothing for a round that was a no-op.
struct KvRows {
  int row_bytes, nkv;
  KvRef where;     // where a position's row and scales are (KvRef::slot_of, kscales)
};
void compact_kv(const KvRows* table, int n, int most_row_bytes, const DevParams* P, const TreeRows* tree,
                cudaStream_t st);
void compact_rows(void* rows, size_t ld_words, int words, const DevParams* P, const TreeRows* tree, cudaStream_t st);
// K/V in tiers: copies positions of a layer's K and V caches (`row` bytes a position, a multiple of
// 16) from host memory to their views, the staging an attention then reads.  With at = P->position + pos_add, the
// attention of rows [at, at + span) reads positions [from, min(cap, at + span)); kv_stage copies them all
// (kStageAll), those written before the pass (kStageBefore: [from, at), ahead of the attention on a stream of their
// own), or the pass's rows (kStagePass: [max(from, at), min(cap, at + span))).  `blocks` blocks of 256 threads: the
// bus, not the GPU, sets the speed, and a few leave the rest of it to the layers beside.  A row of `per_row`
// positions (strata's copy: 16) is copied whole when it holds one of them. Scales (FP8):
// the same positions' nkv floats from ks to vks and vs to vvs (indexed by position), when given.
enum KvStagePart { kStageAll, kStageBefore, kStagePass };
struct KvStageScales {
  const float *ks = nullptr, *vs = nullptr;
  float *vks = nullptr, *vvs = nullptr;
  int nkv = 0;
};
void kv_stage(const void* k, void* vk, const void* v, void* vv, size_t row, int from, int cap, const DevParams* P,
              int pos_add, int span, KvStagePart part, int blocks, cudaStream_t st, int per_row = 1,
              const KvStageScales& scales = KvStageScales{});
// Copy positions written by the current pass from a pageable layer's GPU tail ring (slot_of) into a linear staging
// window (vk/vv, scales).
void kv_stage_ring(const void* k, void* vk, const void* v, void* vv, size_t row, int sink, int ring_base, int ring,
                   int from, int cap, const DevParams* P, int pos_add, int span, KvStagePart part, int blocks,
                   cudaStream_t st, const KvStageScales& scales = KvStageScales{});
// At round end (before copy_ring): copy each pageable layer's newly committed rows [pos - n_tokens, pos) from its GPU
// tail ring into its mapped pinned drain slot (P->seq_no % kRing).
void kv_drain_pageable(const PageDrainLayer* layers, int n_layers, const DevParams* P, const flyx_round_result* ring_dev,
                       int max_rows, cudaStream_t st);
// The pass's entry of the result ring [kRing] (P->seq_no % kRing, where new_entry wrote it) to its pinned host mirror
// (`host`: the mirror's mapped device address), stored by a kernel and fenced for the host: the last node of a round,
// which a copy node would start only some time after.  The other entries stay as they are: the host may be reading the
// entry before (two passes in flight).
void ring_publish(const flyx_round_result* ring, flyx_round_result* host, const DevParams* P, cudaStream_t st);

// Fused producers (rows <= 16): write their output already split into the
// skinny GEMMs' scratch (stride = the output width), so the next GEMM skips
// its split kernel; gemm_presplit / gemm_fp4_presplit then read it.  Same
// bits as the unfused pair.  attention() with out == nullptr does the same.
// Launched as programmatic dependents where opts(L).pdl is set (preloading static w ahead of pdl_wait() and firing
// pdl_trigger() after; producer-written x is read strictly after).
// q8: for GGML block weights whose inputs are 8 bits, the output in 8 bits
// where the block kernels read it (blocks_stage's work, the same bits; the
// width a multiple of 32, of 64 for SwiGLU); gemm_presplit then stages nothing.  A wide round's rows
// (Launch::round_rows, 17 to FLYX_MAX_WIDE_ROWS) in 8 bits too, laid out as a round's.  also: the same values in
// float32 [rows][n] beside them (a block's adapters read those; null: none).  hi_only: for 1..16-row NVFP4 GEMMs
// that read plane 0 alone, omit planes 1 and 2.
void rmsnorm_split(const float* x, int ldx, const float* w, float offset, float eps, int rows, int n, const Launch& L,
                   bool q8 = false, float* also = nullptr, bool hi_only = false);
// The same of bf16 rows (a prefill pass's bf16 residual), more than 16 rows.
void rmsnorm_split(const bf16* x, int ldx, const float* w, float offset, float eps, int rows, int n, const Launch& L,
                   bool q8 = false);
// A round's 1..16 rows (n % 32 == 0) for two GEMMs that read them in different forms, in one launch: in 8 bits
// (rmsnorm_split's q8 rows) and as the skinny GEMM's three bf16 parts, which lie apart in the scratch.
void rmsnorm_q8_split(const float* x, int ldx, const float* w, float offset, float eps, int rows, int n,
                      const Launch& L);
// A round's 1..16 rows (n % 32 == 0) of up to kRoundGroupInputs inputs, each through its own norm, in 8 bits in one
// launch: input g's rows the staged rows g rows .. of the scratch (rmsnorm_split's q8 rows of each input, the same
// bits), as a group launch reads them (gemm_blocks_round_group).  A wide round's rows (Launch::round_rows): a part of
// them a launch, the parts one after the other in the scratch (round_parts), as its group's launches read them.
struct NormRows {
  const float* x = nullptr;  // [rows][ldx]
  int ldx = 0;
  const float* w = nullptr;
  float offset = 0.f, eps = 0.f;
};
void rmsnorm_q8_inputs(const NormRows* in, int inputs, int rows, int n, const Launch& L);
// An MLP's adapters' second products on gate and/or up (lora_up's, the same bits) taken by SwiGLU/GeGLU as it reads
// them: u [rows][ldu] (unscaled), with independent gate and up halves (either half may have rank == 0 to skip that
// half; each active half uses its own b [I, rank] or packed B^T [r, I], rank, scale, and u_col offset in u).
struct LoraGlu {
  const float* u = nullptr;
  int ldu = 0;
  const bf16* gate_b = nullptr;
  int gate_rank = 0;
  float gate_scale = 1.f;
  int gate_u_col = 0;
  const bf16* up_b = nullptr;
  int up_rank = 0;
  float up_scale = 1.f;
  int up_u_col = 0;
  // Packed B^T [r, I] split-plane fields (ABI 146; active when packed == true, handles all ranks).
  bool packed = false;
  const uint8_t* gate_q4 = nullptr;
  const uint16_t* gate_s4 = nullptr;
  int gate_rank4 = 0;
  int gate_u_col4 = 0;
  const int8_t* gate_q8 = nullptr;
  const uint16_t* gate_s8 = nullptr;
  int gate_rank8 = 0;
  int gate_u_col8 = 0;
  const uint8_t* up_q4 = nullptr;
  const uint16_t* up_s4 = nullptr;
  int up_rank4 = 0;
  int up_u_col4 = 0;
  const int8_t* up_q8 = nullptr;
  const uint16_t* up_s8 = nullptr;
  int up_rank8 = 0;
  int up_u_col8 = 0;
  __host__ __device__ bool active() const {
    return packed ? (gate_rank4 + gate_rank8 > 0 || up_rank4 + up_rank8 > 0) : (gate_rank > 0 || up_rank > 0);
  }
};
void swiglu_split(const float* gu, int ld, int I, int rows, const Launch& L, bool q8 = false, float* also = nullptr,
                  const LoraGlu& lora = {}, int act = FLYX_MOE_SWIGLU, bool exact = false,
                  float limit = 0.f);  // act, exact and limit: as swiglu's
// A round's norm before a sparse MoE for both its readers at once (1..16 rows, n % 32 == 0): the float32 rows the
// router reads (y), rmsnorm's bits, and what moe_stage_q8 makes of them for the gate|up GEMM.
void rmsnorm_moe_q8(const float* x, int ldx, const float* w, float offset, float eps, float* y, int ldy, int rows,
                    int n, const MoeScratch& sc, bool mins, cudaStream_t st);

// In-place logit scaling and softcapping: z = scale * z, then z = cap * tanh(z / cap) where cap > 0, for finite z
// (leaves -inf untouched).
void softcap_rows(float* logits, int ld, int V, int rows, float cap, cudaStream_t st, float scale = 1.f);

// Copy `n_rows` float32 row slices (`cols` floats starting at `col_off` in each source row of stride `ld_src`) from
// `src[src_rows[i]]` into `dst[dst_rows[i]]` (stride `cols`). Exact bit copy (0 ULP), used by prefill activation
// capture (flyx_activation_capture).
void gather_f32_rows(const float* src, int ld_src, int col_off, int cols, const int32_t* src_rows,
                     const int32_t* dst_rows, int n_rows, float* dst, cudaStream_t st);

}  // namespace flyx::cuda
