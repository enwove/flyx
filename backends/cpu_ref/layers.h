// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The target's layers, each over the rows of the pass in RefSeq::x: attention (attention.cpp), recurrent mixers
// (recurrent.cpp), MLPs and experts (experts.cpp), residual streams and the per-layer embeddings (streams.cpp).
#pragma once

#include <cstdint>
#include <vector>

#include "backends/cpu_ref/model.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"

namespace flyx::backends::cpu_ref {

void group_norm(const RefModel* m, const flyx_norm& norm, const double* x, int streams, int hidden, double* out);

void hc_mix_row(const RefModel* M, const flyx_hc_block& b, const double* wide, double* out, double* inject_out,
                int gemm_rows);

void hc_scatter_row(double* wide, const double* x, const double* inject, int C, int H);

void hyper_connection(RefSeq* s, const flyx_hc_block& b);

// Oldest normalized activation first, followed by the newest token ID first. The unused ID tail starts at -1.
void ple_push(Vec& state, const flyx_state& st, const double* activation, int32_t id);

void ple_layer(RefSeq* s, const flyx_ple_block& b, bool verify);

// A gated delta product of u = max(updates, 1) delta steps a token (u > 1: nk == nv, no adapters, a SiLU
// gate; abi_checks.h gated_delta_product_refusal), its channels [q | k (u nk dk) | v (u nv dv)] with k's, v's and b's
// rows update-major; q, k and v projected apart where qkv is -1; a decay floor; the gate before the norm; a norm per
// head.  At u = 1 with none of them, the plain gated delta net, step for step.
void gdn_mixer(RefSeq* s, const flyx_gdn_block& B, bool verify, int block_idx = -1);

// Where head hh's q rows and its gate's rows start in a q projection (flyx_gate_layout; q_proj's for
// FLYX_GATE_SEPARATE, as FLYX_GATE_AFTER_Q).
inline int q_at(const flyx_attn_block& B, int hh) { return (B.gate == FLYX_GATE_PER_HEAD ? 2 * hh : hh) * B.head_dim; }
inline int gate_at(const flyx_attn_block& B, int hh) {
  return (B.gate == FLYX_GATE_PER_HEAD ? 2 * hh + 1 : B.n_heads + hh) * B.head_dim;
}

// R rows' q projection of h and, with an output gate, the gate's: a row's q and gate rows where q_at and gate_at
// read them (FLYX_GATE_SEPARATE: q's weight's rows, then the gate weight's).
void q_proj(const RefModel* M, const flyx_attn_block& B, const double* h, int R, double* qg, int gemm_rows);

// DeepSeek's lightning indexer (index_mode DSA, backend_abi.h), x the normed input of the row at pos, the engine's
// GEMMs taking gemm_rows rows at once.  dsa_write_key: the row's index key, written to index_state (D of a position's
// D + 3 values; the 3 coordinates QSA keeps stay unused).  dsa_select, the key written (so it competes): every position
// while there are no more than token_budget (empty: dense), else the token_budget best by ops::dsa_score.
void dsa_write_key(RefSeq* s, const flyx_attn_block& b, const double* x, int pos, int gemm_rows);

std::vector<int> dsa_select(RefSeq* s, const flyx_attn_block& b, const double* x, int pos, int gemm_rows);

void round_kv_nvfp4(int nkv, int hd, double* row_vals);

// The K and V rows (width values a position) of the positions a row selected (index_positions), in their order.
void gather_rows(const Vec& KC, const Vec& VC, const std::vector<int>& selected, int width, Vec* k, Vec* v);

void attn_mixer(RefSeq* s, const flyx_attn_block& B, int block_idx = -1);

// An MLP block's output y for one row x, before anything adds it: post_norm(down(act(gate(h)) * up(h))), h = norm(x),
// each linear with its adapter; the engine's GEMMs take gemm_rows rows at once.  RELU2 (NemoChonk's) has no gate:
// down(relu2(up(h))), with neither adapters nor the ABI 91 stages (refused at open).
void mlp_out(const RefModel* M, const flyx_mlp_block& F, const double* x, int gemm_rows, double* y,
             const flyx_activation_capture* cap = nullptr, int block_idx = -1, int cslot = -1);

// x += mlp_out(x) for R rows of x (a body, body_only: x = mlp_out(x)); then, with a per-layer stage, x +=
// per_layer_norm(per_layer_proj(act(per_layer_gate(x)) * pli)) (pli: R rows of the pass's per-layer inputs); then
// x *= out_scale where the block has one.
void mlp(const RefModel* M, const flyx_mlp_block& B, double* x, int R, const Vec* pli = nullptr,
         const flyx_activation_capture* cap = nullptr, int block_idx = -1, int start_pos = 0);

// Depth-wise attention over `bank` blocks plus `cur` (each [R, H]) for `nq` queries [nq, H]; out is [R, nq, H].
void mix_bank(const std::vector<Vec>& bank, const Vec& cur, const double* queries, int nq, int R, int H, Vec* out);

// Run one causal shortconv slice inside FLYX_STATE_SHORTCONV state L at channel offset `off` (length `len`).
// In prefill (!verify), advances sl.sc[L] in place; in a round (verify), records inputs in sl.sc_in[L].
void run_shortconv_slice(RefSeq* s, int L, int off, int len, int conv, int n_heads, const double* in, int w_idx,
                         const double* dyn, bool verify, Vec* out);

void rel_attn_mixer(RefSeq* s, const flyx_rel_attn_block& B, bool verify);

// One row of an MoE block: its routed experts' sum (and its shared expert's) on hr, the row's normed input, into dst.
// The router reads hr, or (has_router_norm, Gemma 4's) its own input from xr, the block's input row, or
// (routed_from_side, NemoChonk's) the row's side rows `side`, which latent experts' latent_down reads too.  Gateless
// experts (RELU2) read their up alone from gate_up, and so does the shared expert beside them.
void moe_row(const RefModel* M, const flyx_moe_block& B, const double* xr, const double* hr, double* dst,
             int gemm_rows, const double* side = nullptr);

void moe_ffn(RefSeq* s, const flyx_moe_block& B, bool verify);

}  // namespace flyx::backends::cpu_ref
