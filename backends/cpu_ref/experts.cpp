// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// MLPs and mixtures of experts.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "backends/cpu_ref/layers.h"
#include "backends/cpu_ref/parts.h"
#include "backends/cpu_ref/sequence.h"
#include "flyx/backend_abi.h"
#include "ops/ops.h"

namespace flyx::backends::cpu_ref {
using namespace ops;

void mlp_out(const RefModel* M, const flyx_mlp_block& F, const double* x, int gemm_rows, double* y,
             const flyx_activation_capture* cap, int block_idx, int cslot) {
  const int H = F.hidden, I = F.inter;
  Vec h(H), g(I), u(I);
  if (F.body_only) std::copy_n(x, H, h.data());  // a hyper-connection's body: its input is mixed already
  else norm(M, F.norm, x, H, h.data());
  if (F.act == FLYX_MOE_RELU2) {
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_UP, false, cslot, h.data(), H);
    lin(M, F.up, h.data(), 1, H, I, u.data(), gemm_rows);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_UP, true, cslot, u.data(), I);
    for (int i = 0; i < I; ++i) u[i] = ops::relu2(u[i], F.act_limit);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_DOWN, false, cslot, u.data(), I);
    lin(M, F.down, u.data(), 1, I, H, y, gemm_rows);
    if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_DOWN, true, cslot, y, H);
    return;
  }
  if (cslot >= 0) {
    capture_write(cap, block_idx, FLYX_PROJ_MLP_GATE, false, cslot, h.data(), H);
    capture_write(cap, block_idx, FLYX_PROJ_MLP_UP, false, cslot, h.data(), H);
  }
  lin(M, F.gate, h.data(), 1, H, I, g.data(), gemm_rows);
  lin(M, F.up, h.data(), 1, H, I, u.data(), gemm_rows);
  lora(M, F.lora[0], h.data(), 1, H, I, g.data());
  lora(M, F.lora[1], h.data(), 1, H, I, u.data());
  if (cslot >= 0) {
    capture_write(cap, block_idx, FLYX_PROJ_MLP_GATE, true, cslot, g.data(), I);
    capture_write(cap, block_idx, FLYX_PROJ_MLP_UP, true, cslot, u.data(), I);
  }
  for (int i = 0; i < I; ++i) g[i] = ops::glu_act(F.act, g[i]) * u[i];
  // NVFP4 inputs in a pass: the engine's gate|up GEMM leaves its activated rows in bf16 (as vLLM's and SGLang's)
  if (gemm_rows > FLYX_MAX_ROWS && M->inputs[size_t(F.down)] == Inputs::kNvfp4Bf16)
    for (int i = 0; i < I; ++i) g[i] = ops::round_bf16(g[i]);
  if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_DOWN, false, cslot, g.data(), I);
  lin(M, F.down, g.data(), 1, I, H, y, gemm_rows);
  lora(M, F.lora[2], g.data(), 1, I, H, y);
  if (cslot >= 0) capture_write(cap, block_idx, FLYX_PROJ_MLP_DOWN, true, cslot, y, H);
  if (F.has_post_norm) norm(M, F.post_norm, y, H, y);
}

void mlp(const RefModel* M, const flyx_mlp_block& B, double* x, int R, const Vec* pli,
         const flyx_activation_capture* cap, int block_idx, int start_pos) {
  const int H = B.hidden;
  const flyx_activation_capture* blk_cap = block_has_capture(cap, block_idx) ? cap : nullptr;
  Vec y(H);
  int P = 0, W = 0;
  if (B.has_per_layer) {
    const auto& q = M->block(B.per_layer_input).per_layer_input;
    P = q.dim;
    W = q.layers * q.dim;
    if (!pli || pli->size() < size_t(R) * size_t(W) || B.per_layer_index < 0 || B.per_layer_index >= q.layers)
      throw std::runtime_error("an MLP block's per-layer stage without the pass's per-layer inputs");
  }
  Vec pg(static_cast<size_t>(P));
  for (int r = 0; r < R; ++r) {
    const int cslot = blk_cap ? capture_slot(blk_cap, start_pos + r) : -1;
    double* xr = &x[size_t(r) * H];
    mlp_out(M, B, xr, R, y.data(), blk_cap, block_idx, cslot);
    for (int c = 0; c < H; ++c) xr[c] = B.body_only ? y[c] : residual_add(M, R, xr[c], y[c]);
    if (B.has_per_layer) {
      const double* pr = &(*pli)[size_t(r) * size_t(W) + size_t(B.per_layer_index) * size_t(P)];
      lin(M, B.per_layer_gate, xr, 1, H, P, pg.data(), R);
      for (int k = 0; k < P; ++k) pg[size_t(k)] = ops::per_layer_gate(B.act, pg[size_t(k)], pr[k]);
      lin(M, B.per_layer_proj, pg.data(), 1, P, H, y.data(), R);
      norm(M, B.per_layer_norm, y.data(), H, y.data());
      for (int c = 0; c < H; ++c) xr[c] = residual_add(M, R, xr[c], y[c]);
    }
    if (B.has_out_scale) {
      const double sc = M->vec(B.out_scale)[0];
      for (int c = 0; c < H; ++c) xr[c] = residual_add(M, R, xr[c] * sc, 0.0);
    }
  }
}

namespace {

// Latent experts (latent > 0, NemoChonk's; RELU2's alone, gate_up their up [E, I, L]): z = latent_down(r), expert e
// down_e(relu2(up_e(z))) of width L, their outputs summed with the routing's weights w in rank order, and
// latent_up(latent_norm(the sum)) into dst.  (No biases, adapters or shared expert beside them: open refuses those.)
void latent_experts(const RefModel* M, const flyx_moe_block& B, const double* r, const int32_t* eidx, const double* w,
                    double* dst, int gemm_rows) {
  const int H = B.hidden, I = B.inter, L = B.latent;
  Vec z(static_cast<size_t>(L)), t(static_cast<size_t>(I)), o(static_cast<size_t>(L)),
      sum(static_cast<size_t>(L), 0.0);
  lin(M, B.latent_down, r, 1, H, L, z.data(), gemm_rows);
  for (int k = 0; k < B.top_k; ++k) {
    lin_expert(M, B.gate_up, eidx[k], z.data(), L, I, t.data(), gemm_rows);
    for (double& v : t) v = ops::relu2(v, B.act_limit);
    lin_expert(M, B.down, eidx[k], t.data(), I, L, o.data(), gemm_rows);
    for (int c = 0; c < L; ++c) sum[size_t(c)] += w[k] * o[size_t(c)];
  }
  norm(M, B.latent_norm, sum.data(), L, sum.data());
  lin(M, B.latent_up, sum.data(), 1, L, H, dst, gemm_rows);
}

}  // namespace

void moe_row(const RefModel* M, const flyx_moe_block& B, const double* xr, const double* hr, double* dst,
             int gemm_rows, const double* side) {
  const int H = B.hidden, I = B.inter, E = B.n_experts, K = B.top_k;
  const bool gateless = B.act == FLYX_MOE_RELU2;
  if ((B.gate_up >= 0) == (B.gate >= 0) || (B.gate >= 0) != (B.up >= 0))
    throw std::runtime_error("an MoE block names its gate and up fused or apart, one way");
  if (gateless && (B.gate_up < 0 || B.gate_b >= 0 || B.up_b >= 0 || B.down_b >= 0 || B.lora[0].rank > 0 ||
                   B.lora[1].rank > 0 || B.lora[2].rank > 0 || (B.has_shared && B.shared_gate >= 0)))
    throw std::runtime_error("an MoE block of gateless experts with a gate, biases or adapters");
  if (B.act == FLYX_MOE_SITU ? !(B.situ_beta > 0.f)
                              : B.act != FLYX_MOE_SWIGLU && B.act != FLYX_MOE_SWIGLU_OAI &&
                                    B.act != FLYX_MOE_GELU_TANH && !gateless)
    throw std::runtime_error("an MoE block's activation out of range");
  const double* r_in = B.routed_from_side ? side : hr;  // what the router and latent_down read
  Vec r_logits(static_cast<size_t>(E));
  if (B.has_router_norm) {  // the router's own input: router_norm(x) * router_in * router_mul (Gemma 4's)
    Vec ri(static_cast<size_t>(H));
    const double* w = B.router_norm.w >= 0 ? M->vec(B.router_norm.w).data() : nullptr;
    const double* in = B.router_in >= 0 ? M->vec(B.router_in).data() : nullptr;
    const double mul = B.router_mul != 0.f ? double(B.router_mul) : 1.0;
    ops::rmsnorm(xr, w, H, B.router_norm.eps, B.router_norm.offset, ri.data());
    for (int c = 0; c < H; ++c) ri[size_t(c)] *= (in ? in[c] : 1.0) * mul;
    lin(M, B.router, ri.data(), 1, H, E, r_logits.data(), gemm_rows);
  } else {
    lin(M, B.router, r_in, 1, H, E, r_logits.data(), gemm_rows);
  }
  if (B.router_logit_b >= 0)
    for (int e = 0; e < E; ++e) r_logits[size_t(e)] += M->vec(B.router_logit_b)[size_t(e)];
  const double* r_bias = B.router_bias >= 0 ? M->vec(B.router_bias).data() : nullptr;
  // an expert's bias row (b [E, n]), none where the block names none
  auto bias = [&](int bw, int e, int n) { return bw >= 0 ? M->vec(bw).data() + size_t(e) * size_t(n) : nullptr; };
  std::vector<int32_t> eidx(static_cast<size_t>(K));
  Vec ew(static_cast<size_t>(K)), gu(static_cast<size_t>(2 * I)), act(static_cast<size_t>(I)),
      down_out(static_cast<size_t>(H));
  const double* expert_scale = B.has_expert_scale ? M->vec(B.expert_scale).data() : nullptr;
  moe_route(r_logits.data(), r_bias, E, K, B.gating != 0, B.norm_weights != 0, B.norm_eps, B.route_scale, eidx.data(),
            ew.data(), expert_scale, B.router_bias_on_logits != 0);
  if (B.latent > 0) return latent_experts(M, B, r_in, eidx.data(), ew.data(), dst, gemm_rows);
  std::fill_n(dst, H, 0.0);
  // The routed experts' adapters (ABI 92): gate's and up's first products, one a row (their a every expert's), and
  // down's weighted first product, summed over the row's experts.
  const flyx_lora& lg = B.lora[0];
  const flyx_lora& lu = B.lora[1];
  const flyx_lora& ld = B.lora[2];
  auto f64 = [&](int w) { return static_cast<const double*>(M->w(w)->data); };
  Vec u_gate(size_t(std::max(lg.rank, 0))), u_up(size_t(std::max(lu.rank, 0))), v_down(size_t(std::max(ld.rank, 0)));
  if (lg.rank > 0) linear(hr, 1, H, M->w(lg.a), lg.rank, u_gate.data());
  if (lu.rank > 0) linear(hr, 1, H, M->w(lu.a), lu.rank, u_up.data());
  for (int k = 0; k < K; ++k) {
    const int e = eidx[size_t(k)];
    if (gateless) {
      lin_expert(M, B.gate_up, e, hr, H, I, gu.data() + I, gemm_rows);
    } else if (B.gate_up >= 0) {
      lin_expert(M, B.gate_up, e, hr, H, 2 * I, gu.data(), gemm_rows);
    } else {
      lin_expert(M, B.gate, e, hr, H, I, gu.data(), gemm_rows);
      lin_expert(M, B.up, e, hr, H, I, gu.data() + I, gemm_rows);
    }
    if (lg.rank > 0) moe_lora_gate_up(u_gate.data(), lg.rank, lg.scale, f64(lg.b), e, I, gu.data());
    if (lu.rank > 0) moe_lora_gate_up(u_up.data(), lu.rank, lu.scale, f64(lu.b), e, I, gu.data() + I);
    for (auto [b, off] : {std::pair{bias(B.gate_b, e, I), 0}, {bias(B.up_b, e, I), I}})
      if (b)
        for (int i = 0; i < I; ++i) gu[size_t(off + i)] += b[i];
    for (int i = 0; i < I; ++i) {
      const double g = gu[size_t(i)], u = gu[size_t(I + i)];
      act[size_t(i)] = B.act == FLYX_MOE_SITU         ? situ(g, u, B.situ_beta, B.situ_linear_beta)
                       : B.act == FLYX_MOE_SWIGLU_OAI ? swiglu_oai(g, u, B.act_alpha, B.act_limit)
                       : B.act == FLYX_MOE_GELU_TANH  ? ops::gelu_tanh(g) * u
                       : gateless                     ? ops::relu2(u, B.act_limit)
                                                      : silu(g) * u;
    }
    lin_expert(M, B.down, e, act.data(), I, H, down_out.data(), gemm_rows);
    if (const double* b = bias(B.down_b, e, H))
      for (int c = 0; c < H; ++c) down_out[size_t(c)] += b[c];
    const double w = ew[size_t(k)];
    for (int c = 0; c < H; ++c) dst[c] += w * down_out[size_t(c)];
    if (ld.rank > 0) moe_lora_down(act.data(), I, f64(ld.a), e, w, ld.rank, v_down.data());
  }
  if (ld.rank > 0) moe_lora_down_out(v_down.data(), ld.rank, ld.scale, f64(ld.b), H, dst);
  if (B.has_shared) {
    Vec gate(static_cast<size_t>(B.shared_inter)), up(static_cast<size_t>(B.shared_inter));
    if (!gateless) lin(M, B.shared_gate, hr, 1, H, B.shared_inter, gate.data(), gemm_rows);
    lin(M, B.shared_up, hr, 1, H, B.shared_inter, up.data(), gemm_rows);
    for (int i = 0; i < B.shared_inter; ++i)
      gate[i] = gateless ? ops::relu2(up[i], B.act_limit) : silu(gate[i]) * up[i];
    lin(M, B.shared_down, gate.data(), 1, B.shared_inter, H, down_out.data(), gemm_rows);
    double weight = 1.0;
    if (B.shared_router >= 0) {
      const auto& router = M->vec(B.shared_router);
      weight = sigmoid(std::inner_product(router.begin(), router.end(), hr, 0.0));
    }
    for (int c = 0; c < H; ++c) dst[c] += weight * down_out[c];
  }
}

void moe_ffn(RefSeq* s, const flyx_moe_block& B, bool verify) {
  const auto* M = s->m;
  const int H = B.hidden, R = s->rows;
  const Vec ffn_inp = s->x;
  Vec cur = ffn_inp;
  if (B.res_query >= 0) {
    const Vec& rq = M->vec(B.res_query);
    mix_bank(s->res_bank, cur, rq.data(), 1, R, H, &cur);
  }
  if (B.loop_rank > 0) {
    Vec msg(size_t(R) * size_t(H)), out_c(size_t(R) * size_t(H));
    for (int r = 0; r < R; ++r)
      std::copy_n(s->loop_msg.data() + (size_t(r) * 4 + 3) * size_t(H), H, msg.data() + size_t(r) * size_t(H));
    loop_control(cur.data(), msg.data(), R, H, B.loop_rank, M->w(B.loop_ctrl_down), M->w(B.loop_ctrl_gain),
                 M->w(B.loop_ctrl_forget), out_c.data());
    cur = std::move(out_c);
  }
  Vec h(size_t(R) * size_t(H));
  if (B.body_only) h = cur;
  else for (int r = 0; r < R; ++r)
    norm(M, B.norm, cur.data() + size_t(r) * size_t(H), H, h.data() + size_t(r) * size_t(H));

  // routed_from_side: the router and latent_down read the pass's side rows, which a block before this one in its
  // layer wrote (an HC READ's has_side; open checks that one does)
  Vec moe_raw(size_t(R) * size_t(H), 0.0);
  for (int r = 0; r < R; ++r)
    moe_row(M, B, &cur[size_t(r) * size_t(H)], &h[size_t(r) * size_t(H)], &moe_raw[size_t(r) * size_t(H)], R,
            B.routed_from_side ? &s->side[size_t(r) * size_t(H)] : nullptr);
  Vec moe_out;
  if (B.post_conv >= 0) {
    run_shortconv_slice(s, B.sconv, B.sconv_offset, H, B.conv, 0, moe_raw.data(), B.post_conv, nullptr, verify,
                        &moe_out);
  } else {
    moe_out = std::move(moe_raw);
  }
  if (B.has_post_norm)
    for (int r = 0; r < R; ++r) norm(M, B.post_norm, &moe_out[size_t(r) * H], H, &moe_out[size_t(r) * H]);
  if (B.has_mlp) {  // the MLP beside the experts (checked at open), on the same rows: its output added to theirs
    Vec y(H);
    for (int r = 0; r < R; ++r) {
      mlp_out(M, M->block(B.mlp).mlp, cur.data() + size_t(r) * size_t(H), R, y.data());
      for (int c = 0; c < H; ++c) moe_out[size_t(r) * H + c] += y[size_t(c)];
    }
  }
  if (B.has_out_norm) {  // x = (x + out_norm(the sum)) * out_scale
    const double sc = B.out_scale >= 0 ? M->vec(B.out_scale)[0] : 1.0;
    Vec y(H);
    for (int r = 0; r < R; ++r) {
      norm(M, B.out_norm, &moe_out[size_t(r) * H], H, y.data());
      for (int c = 0; c < H; ++c) s->x[size_t(r) * H + c] = (ffn_inp[size_t(r) * H + c] + y[size_t(c)]) * sc;
    }
    return;
  }
  if (B.body_only) s->x = std::move(moe_out);
  else for (size_t i = 0; i < s->x.size(); ++i) s->x[i] = ffn_inp[i] + moe_out[i];
}

}  // namespace flyx::backends::cpu_ref
