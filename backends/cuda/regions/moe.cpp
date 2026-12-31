// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Mixture-of-experts layers (MoeRun): the router, the routed experts resident, paged, gathered or on the CPU, the
// shared expert and the sum.
#include <algorithm>
#include <atomic>
#include <cstdio>

#include "backends/cuda/kernels/attn_res_paged.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/gemm_i8_row_tma.cuh"
#include "backends/cuda/kernels/hc_prefill_fast.cuh"
#include "backends/cuda/kernels/moe_prefill_fast.cuh"
#include "backends/cuda/regions/layer_parts.h"
#include "backends/cuda/regions/paged_gather.h"
#include "backends/cuda/regions/paged_pass_gather.h"
#include "backends/cuda/regions/paged_row_banks.h"
#include "backends/cuda/runtime/moe_pairs16.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

namespace flyx::cuda {

ExpertGroupTable group_table(const MoeBlock& f, const ExpertMat& w, const PagedProjectionPlanes& planes) {
  ExpertGroupTable t = expert_group_table(f.paged_group_bases_dev, f.paged_group_experts, f.paged_has_rs, w, planes);
  // (every projection's scales an expert lie ahead of the down planes: paged_group_offsets)
  const uint32_t part = &planes == &f.paged_dn ? kExpertAheadDue | kExpertDownDue : kExpertAheadDue;
  if (const auto* c = f.paged_cache) t.arrivals = {c->due, &c->visit->chunks, f.paged_group_hosts_dev, part};
  return t;
}

// The hybrid cold experts (weight-offload.md): a round on a sequence's own stream whose layer has the CPU kernel for
// its gate|up type hands some of its host experts' gate|up to the CPU, and its 8-bit inputs are staged (by the norm,
// or here) before they go. The decode plan selects the layers, and the routed row counts determine how many
// experts the CPU takes in each visit.
// The round's own gate|up kernel is the one the CPU reproduces: 8-bit inputs on dp4a for the GGML block types and for
// NVFP4 under the q8 rounds (moe_nvfp4_rounds=q8: FLYX_DT_GGML_NVFP4 to the CPU), and the bf16 rows' round
// kernels (kColdBf16Rows) on the round's float32 inputs, with the scratch's grouping for a bank.
static int hybrid_dtype(const ExpertMat& g) {
  if (g.packed()) return g.blk.dtype;
  if (g.bf16_rows()) return kColdBf16Rows;
  return FLYX_DT_GGML_NVFP4;
}

static bool hybrid_kernel(const Pass& ps, const MoeBlock& f, const MoeScratch* msc) {
  if (!moe_act_base(f.act)) return false;  // what the CPU applies (hybrid_ring)
  const int K = f.expert_in();
  auto ok = [&](const ExpertMat& g) {
    if (g.bf16_rows()) return moe_round_bf16(g, ps.rows, f.top_k, msc);
    return moe_round_q8(g, ps.rows, f.top_k, K, msc, ps.v.L);
  };
  if (!ok(f.gate_up)) return false;
  if (!f.separate_gate_up) return true;
  return ok(f.up) && cold_hybrid_same_inputs(hybrid_dtype(f.gate_up), hybrid_dtype(f.up));
}

// Whether the round hands some of the layer's cold experts to the CPU: what its plan says (the layer's experts as they
// are published, paged_any_cpu_compute) of a round the workers take.
static bool hybrid_round(const Pass& ps, const MoeBlock& f, const MoeScratch* msc) {
  const RowView& rv = ps.v;
  if (!ps.round || !rv.b.hybrid_box) return false;
  if (ps.rows > kHybridMaxRows || ps.rows * f.top_k > kHybridPublishPairs || rv.L.st != ps.s->st) return false;
  if (!hybrid_kernel(ps, f, msc)) return false;
  return !f.paged_groups.empty() && f.paged_any_cpu_compute && f.paged_hybrid_ready && !f.paged_all_resident &&
         f.paged_group_experts > 0 && f.paged_group_hosts_dev && f.paged_cpu_ok_dev;
}

// Never of a layer with down biases: the CPU's down pairs and moe_sum_slots add none.
static bool hybrid_down_round(const Pass& ps, const MoeBlock& f, const MoeScratch* msc) {  // of a hybrid_round
  if (!f.paged_hybrid_down || f.down_b) return false;
  if (f.down.bf16_rows() || f.gate_up.bf16_rows())
    return f.down.bf16_rows() && f.gate_up.bf16_rows() && moe_round_bf16(f.down, ps.rows, f.top_k, msc);
  return msc && msc->down_buf && msc->q8_a &&
         (!moe_q8_mins(f.down) || msc->q8_s) &&
         msc->q8_capacity() >= size_t(ps.rows) * size_t(f.top_k) * size_t(f.inter);
}

// Rings the CPU for this visit (x: the experts' float32 inputs [rows][K]) and returns the GPU's gate|up ids,
// the CPU's pairs at -1. A cache split takes all the experts selected by the plan.
static const int* hybrid_ring(const Pass& ps, const MoeBlock& f, const MoeScratch& sc, const float* x, cudaStream_t st,
                              bool with_down, bool cache_split = false) {
  // What two betas say, or gateless experts whole: hybrid CPU workers support only these activations.
  if (!moe_act_base(f.act) && !(f.gateless() && with_down))
    throw std::logic_error("hybrid_ring: an activation the hybrid's CPU does not apply");
  const RowView& rv = ps.v;
  const ExpertMat& g = f.gate_up;
  const int dtype = hybrid_dtype(g);
  HybridPublish a;
  a.slots = rv.b.moe_idx;
  a.rows = ps.rows;
  a.top_k = f.top_k;
  a.experts = f.n_experts;
  if (cache_split) {
    a.cpu_ok = f.paged_cache_handed;
    a.cache_busy = f.paged_cache->cpu_busy;
  } else {
    a.cpu_ok = f.paged_cpu_ok_dev;
    a.split = f.paged_split;
  }
  if (cold_split_f32_input(dtype)) {
    a.xf = x;
  } else {
    a.q8_a = sc.q8_a;
    a.q8_d = sc.q8_d;
    if (with_down && (moe_q8_mins(g) || (f.separate_gate_up && moe_q8_mins(f.up)))) a.q8_s = sc.q8_s;
  }
  a.K = f.expert_in();
  a.N = f.separate_gate_up ? 2 * f.inter : g.N;
  a.dtype = dtype;
  a.paged_group_hosts = f.paged_group_hosts_dev;
  a.paged_group_experts = f.paged_group_experts;
  a.paged_gu_has_rs = int(f.paged_has_rs && g.rs != nullptr);
  a.paged_gu_data_off = f.paged_gu.data_off;
  a.paged_gu_scales_off = f.paged_gu.scales_off;
  a.paged_gu_rs_off = f.paged_gu.rs_off;
  a.expert_payload = f.paged_gu.data_stride;
  a.expert_scales = f.paged_gu.scales_stride;
  if (f.separate_gate_up) {
    const ExpertMat& u = f.up;
    a.up_dtype = hybrid_dtype(u);
    a.paged_up_has_rs = int(f.paged_has_rs && u.rs != nullptr);
    a.paged_up_data_off = f.paged_up.data_off;
    a.paged_up_scales_off = f.paged_up.scales_off;
    a.paged_up_rs_off = f.paged_up.rs_off;
    a.up_expert_payload = f.paged_up.data_stride;
    a.up_expert_scales = f.paged_up.scales_stride;
  }
  if (with_down) {
    const ExpertMat& d = f.down;
    a.down_dtype = hybrid_dtype(d);
    a.down_N = d.N;
    a.I = f.inter;
    if (f.gateless()) {
      a.gateless = true;
      a.act_limit = moe_relu2_limit(f.act);
    } else {
      a.situ_beta = moe_situ_beta(f.act);
      a.situ_linear_beta = moe_situ_linear_beta(f.act);
    }
    a.paged_dn_has_rs = int(f.paged_has_rs && d.rs != nullptr);
    a.paged_dn_data_off = f.paged_dn.data_off;
    a.paged_dn_scales_off = f.paged_dn.scales_off;
    a.paged_dn_rs_off = f.paged_dn.rs_off;
    a.down_expert_payload = f.paged_dn.data_stride;
    a.down_expert_scales = f.paged_dn.scales_stride;
  }
  a.box = rv.b.hybrid_box;
  a.box_K = rv.b.hybrid_box->K_max;
  a.box_N = rv.b.hybrid_box->N_max;
  a.visit = rv.b.hybrid_visit;
  a.ids_out = rv.b.hybrid_ids;
  hybrid_publish(a, st);
  return a.ids_out;
}

// The planes of `w` (up, with it: a gate and an up in one launch) a hybrid finish of its float32 inputs x or, with none,
// the 8-bit rows `rows` computes a late visit's pairs from.
struct HybridRows {
  const float* x = nullptr;
  const int8_t* q8_a = nullptr;
  const float *q8_d = nullptr, *q8_s = nullptr;
};

static void hybrid_finish_planes(HybridFinish& a, int dtype, const HybridRows& rows, const ExpertMat& w,
                                 const ExpertMat* up) {
  a.RS = w.rs;
  if (up) a.RS_up = up->rs;
  if (dtype == kColdBf16Rows) {
    a.xf = rows.x;
    a.W = reinterpret_cast<const uint8_t*>(w.w);
    if (up) a.W_up = reinterpret_cast<const uint8_t*>(up->w);
    return;
  }
  const ExpertMat blocks = nvfp4_q8_view(w);  // the planes as the q8 rounds' blocks; a packed mat as it is
  a.q8_a = rows.q8_a;
  a.q8_d = rows.q8_d;
  a.q8_s = rows.q8_s;
  a.W = blocks.blk.data;
  a.D = blocks.blk.scales;
  if (up) {
    const ExpertMat up_blocks = nvfp4_q8_view(*up);
    a.W_up = up_blocks.blk.data;
    a.D_up = up_blocks.blk.scales;
  }
}

// After the GPU's gate|up GEMM: the CPU's pairs, from its answer or computed here (x: hybrid_ring's), where the GEMM
// writes the others'.
static void hybrid_land(const Pass& ps, const MoeBlock& f, const MoeScratch& sc, const float* x, bool fused) {
  // Only what two betas say admits gate|up alone (cold_cpu_projection_fit).
  if (!moe_act_base(f.act)) throw std::logic_error("hybrid_land: an activation the hybrid's finish does not apply");
  const RowView& rv = ps.v;
  const ExpertMat& g = f.gate_up;
  hybrid_wait(rv.b.hybrid_box, rv.b.hybrid_visit, ps.s->m->opt.expert_hybrid_wait_us, rv.L.st);
  const int pairs = std::min(ps.rows * f.top_k, kHybridMaxJobs * ps.rows);
  auto finish_mat = [&](const ExpertMat& w, int col_off, float* out, int ld_out, const ExpertMat* up) {
    HybridFinish a;
    a.box = rv.b.hybrid_box;
    a.visit = rv.b.hybrid_visit;
    const int dtype = hybrid_dtype(w);
    hybrid_finish_planes(a, dtype, {x, sc.q8_a, sc.q8_d, sc.q8_s}, w, up);
    a.N = w.N;
    a.I = f.inter;
    a.K = f.expert_in();
    a.top_k = f.top_k;
    a.col_off = col_off;
    a.situ_beta = moe_situ_beta(f.act);
    a.situ_linear_beta = moe_situ_linear_beta(f.act);
    a.exact_situ = moe_situ_exact(rv.L, ps.rows, w);
    a.out = out;
    a.ld_out = ld_out;
    if (!f.paged_groups.empty() && f.paged_group_bases_dev && f.paged_group_experts > 0) {
      const bool is_up = f.separate_gate_up && &w == &f.up;
      a.gt = group_table(f, w, is_up ? f.paged_up : f.paged_gu);
      if (up) a.gt_up = group_table(f, *up, f.paged_up);
    }
    hybrid_finish(a, dtype, fused, pairs, rv.L.st);
  };
  if (f.separate_gate_up && !fused) {
    finish_mat(g, 0, rv.b.moe_gu, 2 * f.inter, nullptr);
    finish_mat(f.up, f.inter, rv.b.moe_gu + f.inter, 2 * f.inter, nullptr);
  } else {
    finish_mat(g, 0, fused ? rv.b.moe_act : rv.b.moe_gu, fused ? f.inter : 2 * f.inter,
               f.separate_gate_up ? &f.up : nullptr);
  }
}

// Whole-expert hybrid landing (after GPU down): copies CPU down outputs into sc.down_buf when in time, or runs
// gate|up (reading untouched gate|up inputs from box->x()/dx(), or bf16 experts' from x, hybrid_ring's) -> stage_q8
// (none for bf16 experts, whose down reads the float32 activations) -> down on GPU when late.
static void hybrid_land_down(const Pass& ps, const MoeBlock& f, const MoeScratch& sc, const float* x) {
  // A gateless expert's late up rows go to moe_act raw. Their Q8 staging applies squared ReLU.
  const bool gateless = f.gateless();
  if (!moe_act_base(f.act) && !gateless)
    throw std::logic_error("hybrid_land_down: an activation the hybrid's finish does not apply");
  const RowView& rv = ps.v;
  const ExpertMat& g = f.gate_up;
  const ExpertMat& d = f.down;
  hybrid_wait(rv.b.hybrid_box, rv.b.hybrid_visit, ps.s->m->opt.expert_hybrid_wait_us, rv.L.st);
  const int pairs = std::min(ps.rows * f.top_k, kHybridMaxJobs * ps.rows);
  const bool float_act = f.down.bf16_rows();
  // Late-only gate|up into moe_act using the round's untouched gate|up inputs.
  {
    const int dtype = hybrid_dtype(g);
    const HybridMailbox& box = *rv.b.hybrid_box;
    HybridFinish a;
    a.box = &box;
    a.visit = rv.b.hybrid_visit;
    hybrid_finish_planes(a, dtype, {x, box.x(), box.dx(), box.ds()}, g, f.separate_gate_up ? &f.up : nullptr);
    a.N = g.N;
    a.I = f.inter;
    a.K = f.expert_in();
    a.top_k = f.top_k;
    if (!gateless) {
      a.situ_beta = moe_situ_beta(f.act);
      a.situ_linear_beta = moe_situ_linear_beta(f.act);
      a.exact_situ = moe_situ_exact(rv.L, ps.rows, g);
    }
    a.only_if_late = true;
    a.out = rv.b.moe_act;
    a.ld_out = f.inter;
    if (!f.paged_groups.empty() && f.paged_group_bases_dev && f.paged_group_experts > 0) {
      a.gt = group_table(f, g, f.paged_gu);
      if (f.separate_gate_up) a.gt_up = group_table(f, f.up, f.paged_up);
    }
    hybrid_finish(a, dtype, !gateless, pairs, rv.L.st);
  }
  if (!float_act)
    hybrid_stage_q8_late(rv.b.hybrid_visit, rv.b.moe_act, f.inter, f.inter, sc, pairs, rv.L.st, moe_q8_mins(d),
                         gateless, gateless ? moe_relu2_limit(f.act) : 0.f);
  {
    const int down_dtype = hybrid_dtype(d);
    HybridFinish a;
    a.box = rv.b.hybrid_box;
    a.visit = rv.b.hybrid_visit;
    hybrid_finish_planes(a, down_dtype, {rv.b.moe_act, sc.q8_a, sc.q8_d, sc.q8_s}, d, nullptr);
    a.pair_rows = float_act;
    a.N = d.N;
    a.I = d.N;
    a.K = f.inter;
    a.top_k = f.top_k;
    a.out = sc.down_buf;
    a.ld_out = f.expert_in();
    if (!f.paged_groups.empty() && f.paged_group_bases_dev && f.paged_group_experts > 0) {
      a.gt = group_table(f, d, f.paged_dn);
    }
    hybrid_finish_down(a, down_dtype, pairs, rv.L.st);
  }
}

// Whether the experts' weighted sum is added to the rows it goes to (the residual): not where a ShortConv, a body's
// consumer, the norm after Gemma 4's experts (moe_layer: the MLP beside them) or latent experts' norm reads the sum
// alone.
static bool moe_sum_adds(const MoeBlock& f) { return !f.post_conv && !f.body_only && f.mlp < 0 && f.latent == 0; }

namespace {

// One call of moe_layer: run()'s steps in the order they are taken.  Each group of members is what the step named
// above it settles for the steps after it.
struct MoeRun {
  MoeRun(const Pass& pass, const MoeBlock& block, bool fuse) : ps(pass), f(block), fused_boundary(fuse) {}

  void run() {
    enter();
    place_shared_expert();
    if (shared_from_read) start_shared_side();
    route();
    if (f.paged_groups.empty()) resident_experts();
    else paged_experts();
    leave();
  }

  const Pass& ps;
  const MoeBlock& f;
  // Its routed experts' adapters (ABI 92) on their gate|up rows before the activation, which the generic layer writes:
  // its experts unfused.  Its sublayer boundaries stay fused (shortconv_res_mix_norm writing the float32 normed rows
  // the adapters read, bit for bit the generic steps; down's adapter adds to post_raw before the next boundary).
  const bool fused_boundary, fused = fused_boundary && !f.lora;
  // Experts with no gate (FLYX_MOE_RELU2): their up GEMM writes its rows, and the activation is a launch of its own,
  // but where the GEMM stages the down GEMM's 8-bit rows itself (mmq_gate_up_q8, act8_pass).
  const bool gateless = f.gateless(), fuse_act = fused && !gateless;
  const RowView& rv = ps.v;
  flyx_seq* const s = ps.s;
  const Launch& L = rv.L;
  const cudaStream_t st = L.st;
  const int H = f.hidden, I = f.inter, E = f.n_experts, K = f.top_k, R = ps.rows;
  // Latent experts (NemoChonk's): latent_down takes the rows the router reads (route: the pass's side rows
  // with from_side, else the block's normed ones) into latent_in, the experts' input, Hx = latent wide; their sum into
  // latent_out, normed (latent_norm) and projected back by latent_up (latent_tail).  Hx is H for every other block,
  // whose expert calls take H and I.
  const bool latent = f.latent > 0;
  const int Hx = f.expert_in();
  // The plan follows the router. The down GEMM precedes eviction on both the direct and split paths.
  // With side streams the GEMMs wait for individual experts and the pass settles copies at its end.
  const bool cache_runs = ps.round && !f.paged_groups.empty() && f.paged_cache && R * K <= kExpertCachePairs;
  const bool cache_beside = cache_runs && experts_move_beside(ps);
  // Whether the plan leaves some of the experts it misses to the CPU (expert_cache_plan_split), which computes them
  // from their host copies beside the others' copies and GEMMs: a sequence's own round on the dp4a kernels both ways,
  // whose rows and pairs a mailbox takes.  Answered alike before the routing and after it.
  bool splits_misses() const {
    const MoeScratch* const sc = rv.b.moe_sc.pairs ? &rv.b.moe_sc : nullptr;
    return cache_beside && f.paged_cache_handed && rv.b.hybrid_box && rv.b.hybrid_visit && rv.b.hybrid_ids &&
           R <= kHybridMaxRows && R * K <= kHybridPublishPairs && tables && sc && sc->q8_a && sc->down_buf &&
           !sc->down16 && sc->q8_capacity() >= size_t(R) * size_t(K) * size_t(I) &&
           moe_grouped_kernel(f.gate_up, R, K, Hx, sc, L, biased, gateless) == GroupedMoe::dp4a &&
           moe_grouped_kernel(f.down, R, K, I, sc, L, biased, gateless) == GroupedMoe::dp4a;
  }
  // The gate|up GEMM's output: the activations [I], or its raw rows, [gate | up] or gateless experts' up alone.
  const int raw_ld = gateless ? I : 2 * I, gu_ld = fuse_act ? I : raw_ld;
  // moe_gu for the raw rows of `rows` rows.  Its size counts them where the pass writes them (RowNeeds::moe_pair), so
  // a pass that would write more than its workspace holds is a planning error, refused before the GEMM.
  float* raw_rows(int rows) const {
    if (size_t(rows) * size_t(K) * size_t(raw_ld) > rv.b.moe_gu_floats)
      throw std::logic_error("moe_layer: the raw gate|up rows of " + std::to_string(rows) +
                             " rows in a workspace sized for activations staged in 8 bits");
    return rv.b.moe_gu;
  }
  float* gate_up_out(int rows, bool activated) const { return activated ? rv.b.moe_act : raw_rows(rows); }
  const int ldu = s->m->need.lora;

  // enter: the normed rows the router and the experts read, and where their sum goes.
  void enter();
  // A fused round's kernels write what the next one reads, where the generic layer stages it from float32 rows in
  // a launch between them: the norm the gate|up GEMM's 8-bit rows beside the router's float32 ones, and that GEMM
  // the down GEMM's bf16 rows (in moe_act: the scratch's own bf16 rows lie over the 8-bit ones it is reading).
  bool x_staged_lin = false, x_staged_lin_q8 = false;
  bool x_staged_moe_q8 = false, x_staged_moe_mins = false;
  // x staged in 8 bits by the HC MIX before (x_staged_pass_q8): the shared expert's gate|up reads it where nothing
  // writes L.scratch before that GEMM (shexp_pass_q8, below).
  bool x_pass_q8 = false;
  const MoeScratch* msc = rv.b.moe_sc.pairs ? &rv.b.moe_sc : nullptr;
  bool round_q8 = false;       // the norm stages gate|up's 8-bit rows
  bool has_pending = false;    // a ShortConv was left pending before the layer
  const float* cur = nullptr;  // the rows before the norm
  bool router_presplit = false, staged_ok = false;
  // Gemma 4's MLP beside the experts: its normed output, in post_raw (free: no ShortConv after these experts).
  // Beside latent experts the same, down's rows as they are where the MLP has no norm after them; but where both are
  // bodies the MLP's output is x itself (mlp_into_x), written once no other reader needs x (route),
  // latent_up adding the routed value to it.
  float* const mlp_y = f.mlp >= 0 ? rv.b.post_raw : nullptr;
  const bool mlp_into_x = latent && mlp_y && f.body_only && block<MlpBlock>(s->m, f.mlp).body_only;
  const bool zero_copy_body = f.body_only && !f.post_conv;
  const float* moe_in = rv.b.h;
  float* residual = nullptr;
  float* down_out = nullptr;
  bool gate_up_mins() const { return moe_q8_mins(f.gate_up) || (f.separate_gate_up && moe_q8_mins(f.up)); }
  // The router reads x as the kernel before staged it (x_staged_lin), not its float32 rows.
  bool router_staged() const {
    return staged_ok && x_staged_lin && x_staged_lin_q8 == f.router.q8_inputs() && can_stage_lin(f.router, H, R, L) &&
           !f.router_in && !f.from_side;
  }
  // The router's launch leaves L.scratch's staged rows as they are: it reads them, or x's float32 rows (a float32 or
  // bf16 router on 16 rows or fewer, or a round's: router_f32, linear_f32).
  bool router_keeps_scratch() const {
    return router_staged() || ((f.router.round.f32 || f.router.round.b16) && (R <= 16 || L.round_rows));
  }

  // route: each row's experts and their weights (moe_idx, moe_w).
  void route();
  // Its first part, on the rows the router reads (r_rows), through the expert cache's plan and the copies beside: what
  // a round's READ of the side rows launches ahead of the layer's mixer where routes_ahead (moe_route_ahead).
  void route_experts(const float* r_rows);
  void experts_in();
  void experts_out();
  // A round's latent experts routed from the side rows, whose copies run beside (cache_beside), on a router that reads
  // those rows as they are (router_f32: the READ's 8-bit rows staged for the mixer stay in L.scratch).  Its routing
  // skips grouping into the MoE scratch (routes_grouped checks !routes_ahead), so nothing route_experts launches reads
  // or writes what the mixer, its HC WRITE and the FFN READ between them do, and PCIe-behind-mixer overlap stays on
  // for E <= 256 in multi-row verify rounds too.
  bool routes_ahead() const {
    return cache_beside && f.from_side && !f.router_in && !f.lora && gemm_router_takes(f.router, E, R, L);
  }
  // The same decision at the side READ and the MoE. Only the split path stages into the round's private MoE
  // buffers throughout. The latent projection must leave the READ's first R staged rows for the mixer.
  bool overlaps_split() const {
    return fused && mlp_into_x && gateless && !f.separate_gate_up && !f.paged_any_pageable_cold &&
           f.latent_down.q8_inputs() && H % 32 == 0 && L.scratch && L.scratch->q8_round_cap >= 2 * size_t(R) * H &&
           splits_misses();
  }
  bool products_ahead = false;
  void start_split();
  // Whether the routing groups the pairs in the MoE scratch too (moe_route_counted's group_sc, route_pregrouped).
  bool routes_grouped() const {
    return !routes_ahead() && routes_counted() && ps.round && R >= 2 && E <= 256 && K <= 16 && msc && msc->tasks &&
           !f.paged_any_cpu_compute && !f.lora && !(R > 1 ? f.paged_gather_multi : f.paged_gather_r1) &&
           !splits_misses();
  }
  bool routes_counted() const {
    return fused && R <= FLYX_MAX_ROWS && f.route_histogram && !f.router_logit_b &&
           !f.router_bias_on_logits && E <= 512;
  }
  bool route_pass256 = false;
  int route_pregrouped = 0;
  MoeScratch msc16;

  // place_shared_expert: whether the shared expert runs before, beside or after the routed ones.
  void place_shared_expert();
  void run_shared_body_on(const Launch& L_sh);
  void run_shared_body() { run_shared_body_on(L); }
  void start_shared_side();
  bool can_overlap_shared = false, shared_on_side = false;
  // On the side stream from the HC read on, beside the router and the routing too (run; side_ahead): its gate|up rows
  // in shared_proj, as the router's logits are in proj.
  bool shared_from_read = false;
  bool shared_body_done = false, shared_side_active = false;
  bool shared_sum_deferred = false;
  // direct_down's grouped dp4a down projection, whose kernels wait before they trigger, is the last kernel on st
  bool down_waits_first = false;
  SharedExpertSum shared_pass;
  bool shexp_pass_q8 = false;  // set around the one call that runs the shared expert before anything writes L.scratch
  // x's two roundings from one read before the shared expert runs (stage_x_both): its gate|up's per-row INT8 rows in
  // L.scratch (shexp_x_i8, set around that call) and the routed experts' one-term FP4 planes in the MoE stage buffer,
  // which their gate|up reads as they are (x_planes).
  bool stage_x_both();
  bool shexp_x_i8 = false;
  MoeStaged x_planes = MoeStaged::none;

  // The routed experts, a slice of the rows at a time: those whose pairs the scratch holds at once (group_rows).
  struct Slice {
    int rows;
    bool whole;  // every row of the pass
    const float* in;
    const int *idx, *lora_ids;
    const float* w;
    float* out;
    size_t at;  // its first row's floats into [R][H]
  };
  int slice_rows() const {
    return !ps.round && msc && msc->group_rows > 0 && R > msc->group_rows ? msc->group_rows : R;
  }
  Slice slice(int r0, int most) const {
    const int rows = std::min(most, R - r0);
    const size_t pair = size_t(r0) * K, at = size_t(r0) * H, x_at = size_t(r0) * Hx;
    if (size_t(rows) * size_t(K) * size_t(Hx) > rv.b.moe_gu_floats)
      throw std::logic_error("moe_layer: the experts' output rows of " + std::to_string(rows) +
                             " rows past the workspace");
    return {rows,
            rows == R,
            moe_in + x_at,
            rv.b.moe_idx + pair,
            rv.b.lora_ids ? rv.b.lora_ids + pair : nullptr,
            rv.b.moe_w + pair,
            down_out + x_at,
            at};
  }
  // How a slice's gate|up step left the activations for its down GEMM, in moe_act but where said.
  struct Activations {
    int grouped = 0;        // the rows a task of gate|up's grouping, which down may read again
    bool q8_ready = false;  // staged in 8 bits: in the scratch, or in moe_act (in_act)
    bool in_act = false;    // then down reads them through act_sc
    MoeScratch act_sc;
    bf16* act_bf16 = nullptr;  // bf16 rows
    uint8_t* act8 = nullptr;   // 8-bit rows of an MXFP4 pass
    bool act16 = false;        // bf16 rows of an NVFP4 pass (option moe_act16)
    bool round16 = false;      // float32 rows to round as those are, where gate|up and its activation are not fused
    int dn_terms = kMoeA4Terms;
    void set_in_act(const MoeScratch& sc) {
      act_sc = sc;
      in_act = q8_ready = true;
    }
    const MoeScratch* scratch(const MoeScratch* sc) const { return in_act ? &act_sc : sc; }
  };
  MoeQ8Out act_q8(int rows) const { return moe_q8_out_in(rv.b.moe_act, rows * K, I, moe_q8_mins(f.down)); }
  bf16* act_as_bf16() const { return reinterpret_cast<bf16*>(rv.b.moe_act); }
  // The gate|up GEMMs' 8-bit inputs: whether a round reads them, and whether the kernel before this layer staged them.
  bool rounds_q8(int rows) const {
    return moe_round_q8(f.gate_up, rows, K, Hx, msc, L) &&
           (!f.separate_gate_up || moe_round_q8(f.up, rows, K, Hx, msc, L));
  }
  bool staged_before() const {
    return staged_ok && ps.round && x_staged_moe_q8 && (x_staged_moe_mins || !gate_up_mins());
  }
  bool rows_staged() const { return round_q8 || (staged_before() && rounds_q8(R)); }
  // Whether a gate and up stored apart can run as one GEMM: halves of I rows in one format.
  bool halves_fuse() const {
    const ExpertMat &gate = f.gate_up, &up = f.up;
    return fused && gate.N == I && up.N == I && gate.packed() == up.packed() &&
           (gate.packed() ? gate.blk.dtype == up.blk.dtype : (gate.q && up.q));
  }
  // Whether one gate|up matrix's dp4a GEMM writes its activations in down's 8 bits (act_q8).
  bool dp4a_writes_q8(int rows) const {
    return fused && !f.act.bias && rv.b.moe_act && (moe_act_base(f.act) || gateless) &&
           moe_dp4a_q8out_takes(f.gate_up, rows, K, I, Hx, msc, L, nullptr, f.act.kind);
  }
  bool mmq_gate_up_q8(const Slice& x, Activations& a, const ExpertGroupTable* gt);
  uint8_t* act8_pass(const Slice& x) const;
  // Whether the activation's own launch may write down's 8-bit rows (swiglu_moe_q8) where down reads such: not in a
  // pass whose down reads MXFP8 ones.
  bool activation_to_q8() const {
    if (!ps.round && msc && msc->mxfp8_passes) return false;
    if (!f.separate_gate_up) return fused && gateless;
    return fused && f.act.kind == FLYX_MOE_SWIGLU && !f.act.bias && !moe_situ_exact(L, R, f.gate_up);
  }
  void act_rows(const Slice& x) {
    moe_act_rows(raw_rows(x.rows), raw_ld, I, f.act, x.idx, rv.b.moe_act, I, x.rows * K, st,
                 moe_situ_exact(L, R, f.gate_up));
  }
  void activate(const Slice& x, Activations& a, bool to_q8);
  void lora_gate_up(const Slice& x);
  void lora_down(const Slice& x);

  // Experts resident as one matrix a projection: a layer all on the device, a drafter's.
  void resident_experts();
  void resident_gate_up(const Slice& x, bool q8_in, Activations& a);
  void resident_gate_and_up(const Slice& x, bool q8_in, Activations& a);
  void resident_down(const Slice& x, const Activations& a);

  // Experts in paged groups, on the device or read in place from their host pages.
  void paged_experts();
  bool gathered_round();
  bool takes_hybrid() const;
  void hybrid_experts();
  void split_products(const Launch& on);
  void split_experts();
  void direct_experts();
  bool pass_gathered(const Slice& x);
  void reduce_shared(const Slice& x, bool share);
  void direct_gate_up(const Slice& x, Activations& a);
  void direct_gate_and_up(const Slice& x, Activations& a);
  void direct_down(const Slice& x, const Activations& a);
  void nvfp4_down(const Slice& x, const Activations& a);
  bool act16_pass(int rows) const;
  bool next_takes_sum() const;
  // The groups at their own addresses, a launch each: never a cached layer's, whose rounds move experts by its table.
  const auto& direct_groups() const {
    if (f.paged_cache)
      throw std::logic_error("paged expert_group: a round or pass of a cached layer on kernels that do not read the "
                             "group tables");
    if (ps.direct_expert_epoch)
      *ps.direct_expert_epoch = s->m->expert_base_epoch.load(std::memory_order_relaxed);
    return f.paged_groups;
  }
  // A separately stored gate or up reads its groups through a table on the packed 8-bit block kernels alone (an
  // NVFP4 matrix as their view in rounds of 8-bit inputs), every chunk's rows staged in 8 bits (else the a16h
  // kernels, which read no table); otherwise the per-group bank loop on each group's own pointers.
  bool sep_table(const ExpertMat& w, int rows) const {
    if (!tables || biased || !msc || !msc->q8_a) return false;
    const size_t chunk_rows = size_t(std::min(rows, std::max(1, msc->chunk_rows)));
    return moe_separate_table_takes(w, rows, K, Hx, msc, L) && msc->q8_capacity() >= chunk_rows * size_t(Hx);
  }
  bool sep_tables(int rows) const { return sep_table(f.gate_up, rows) && sep_table(f.up, rows); }
  // tables: the uniform groups' ExpertGroupTable reads every expert (no adapters).  A gate|up matrix's grouped
  // kernels take it (gu_by); a separately stored gate and up each run GEMMs of their own (sep_table), and down's
  // grouped kernels take it either way (dn_by).  Expert biases (gpt-oss's) are the layer's experts', read by their
  // ids: the grouped dp4a and MXFP4 GEMMs alone take them, over all the experts at once (never a gather's copies, a
  // hybrid's rounds or a bank, whose ids are slots), the others' layers run the per-group loop.  BF16 experts read
  // the table beside biases and adapters too (has_table, GroupedMoe::bf16): their per-group loop runs other kernels in
  // a pass.
  const bool biased = f.act.bias || f.down_b;
  const bool has_table = f.paged_group_bases_dev && f.paged_group_experts > 0 && opts(L).moe_tables;
  const bool tables = has_table && !f.lora;
  const ExpertGroupTable gt_gu = group_table(f, f.gate_up, f.paged_gu), gt_up = group_table(f, f.up, f.paged_up),
                         gt_dn = group_table(f, f.down, f.paged_dn);
  GroupedMoe gu_by = GroupedMoe::none, dn_by = GroupedMoe::none;
  bool all_dp4a() const { return gu_by == GroupedMoe::dp4a && dn_by == GroupedMoe::dp4a; }
  // A round whose projections are all bf16 rows read through the groups' tables.
  bool bf16_round() const {
    return ps.round && has_table && f.gate_up.bf16_rows() && f.down.bf16_rows() &&
           (!f.separate_gate_up || f.up.bf16_rows());
  }
  bool dn_q8() const { return dn_by == GroupedMoe::dp4a || dn_by == GroupedMoe::blocks; }
  // The shared expert's product goes in with the weighted sum of the routed experts' pairs.
  bool can_share_sum = false;
  bool sum_takes_shared() const { return can_share_sum && (shared_body_done || can_overlap_shared); }

  // leave: the sum to the residual, a ShortConv or the next block, the shared expert's product added.
  void leave();
  void latent_tail();
};

void MoeRun::enter() {
  // The fused layer reads paged expert groups on FLYX_MAX_ROWS rows at most: a wide round's are the generic
  // layer's, its boundary too (plan.cpp fused_takes_wide).
  if (ps.round && R > FLYX_MAX_ROWS && fused_boundary)
    throw std::logic_error("moe_layer: a wide round on the fused layer (plan.cpp fused_takes_wide)");

  x_pass_q8 = x_staged_pass_q8(ps, fused, L);
  if (ps.res) {
    x_staged_lin = ps.res->x_staged;
    x_staged_lin_q8 = ps.res->x_staged_q8;
    x_staged_moe_q8 = ps.res->x_staged_moe_q8 && !latent;  // (x staged for experts that read latent_in)
    x_staged_moe_mins = ps.res->x_staged_moe_mins;
    ps.res->x_staged = false;
    ps.res->x_staged_moe_q8 = false;
  }
  // (the norm staging the experts' 8-bit rows: not where they read latent_in)
  round_q8 = !f.body_only && !f.separate_gate_up && !latent && fused && ps.round &&
             moe_round_q8(f.gate_up, R, K, H, msc, L);
  bool norm_done = false;
  cur = rv.b.x;

  has_pending = ps.res && ps.res->pending.post_raw != nullptr;
  const bool can_fuse_sub = has_pending && fused_boundary && ps.round && f.res_query && post_conv_pends(rv.b, H) &&
                            (ps.res->res_n + int(ps.res->pending.res_push) + 1) <= 64;
  if (can_fuse_sub) {
    const PendingPostConv pend = ps.res->pending;
    const SublayerPostConv spc = make_sublayer_post_conv(ps, pend);
    float* x_src = ps.res->x_cur ? ps.res->x_cur : rv.b.x;
    float* x_dst = (x_src == rv.b.x) ? rv.b.post_out : rv.b.x;
    SublayerNorm nmode = SublayerNorm::None;
    if (f.loop_rank == 0) nmode = (round_q8 && H % 32 == 0) ? SublayerNorm::MoeQ8 : SublayerNorm::F32;
    sublayer_boundary(ps, pend.sconv, spc, x_src, x_dst, f.res_query, 1,
                      nmode == SublayerNorm::None ? rv.b.attn_in : nullptr, nmode, f.norm.w, f.norm.offset,
                      f.norm.eps, rv.b.h, msc, gate_up_mins());
    if (pend.res_push) ++ps.res->res_n;
    ps.res->pending = {};
    ps.res->x_cur = x_dst;
    norm_done = (nmode != SublayerNorm::None);
    cur = rv.b.attn_in;
  } else {
    if (has_pending) flush_pending_post_conv(ps, false);
    const float* cur_x = (ps.res && ps.res->x_cur) ? ps.res->x_cur : rv.b.x;
    cur = cur_x;
    if (f.res_query) {
      if (ps.res && ps.res->paged_rows) {
        attn_res_mix_ptrs(ps.res->paged_rows->res_ptrs, ps.res->res_n, cur_x, f.res_query, 1, R, H, rv.b.attn_in, st,
                          !ps.round && opts(L).attn_res_lean);
      } else {
        attn_res_mix(rv.b.res_bank, ps.res->res_n, cur_x, f.res_query, 1, R, H, rv.b.attn_in, st,
                     !ps.round && opts(L).attn_res_lean);
      }
      cur = rv.b.attn_in;
    }
  }
  // The next attention's controllers, queries, ShortConv taps, sink, norm, relative bias and Q clip (option warm,
  // bit 16), while this MoE runs: 207.5 -> 211.5 tok/s, 35k-token prompt 159.5 -> 163.3 (its K and V blocks too: a
  // loss).
  if (s->expert_side.st && (opts(L).warm & 16) && ps.next_attn && ps.round) {
    const RelAttnBlock& a = *ps.next_attn;
    const size_t HH = size_t(a.hidden), kvd = size_t(a.nkv) * a.hd;
    L2Ranges ctrl, small;  // L2Ranges holds 12 ranges
    if (a.loop_rank > 0)
      for (int j = 0; j < 3; ++j) {
        const size_t rk = size_t(a.loop_rank);
        add_round(ctrl, a.loop_ctrl[j].down, rk * 2 * HH);
        if (a.loop_ctrl[j].stacked) add_round(ctrl, a.loop_ctrl[j].gain_forget, rk * 2 * HH);
      }
    small.add(a.res_query, a.res_query_bytes());
    small.add(a.k_conv, kvd * a.conv * 4);
    small.add(a.v_conv, kvd * a.conv * 4);
    small.add(a.post_conv, HH * a.conv * 4);
    small.add(a.w_sink.w, size_t(a.nh) * HH * 2);
    small.add(a.q_norm_in.w, HH * 4);
    small.add(a.rel_bias, size_t(a.rel_extent) * a.d_rel * 4);
    small.add(a.q_clip_w, size_t(a.nh) * a.hd * 4);
    warm_side(ps, ctrl);
    warm_side(ps, small);
  }
  // The router's bf16 rows written by the norm where gemm would stage them: not where moe_route_pass or
  // moe_route_pass256 takes the router's weights, which read float32 rows (exact weights up to 128 experts, as
  // gpt-oss's and Inkling-2's, in passes of any length; bf16 weights of 129 to 512 experts in passes of 256 rows or
  // more).  Not a body_only block's, so its rows are rv.b.h (moe_in below); nor a router's with an input of its own,
  // or with float32 inputs in every pass (FLYX_ACT_F32: can_bf16_presplit), or one reading side rows (from_side).
  // moe_route_pass256 rounds its rows to bf16 and selects on the gated scores: never a FLYX_ACT_F32 router's, nor one
  // with the bias on the logits.
  const bool router_route256 = !f.expert_scale && !f.router_bias_on_logits && !f.router.f32_inputs &&
                               moe_route_pass256_takes(rv.b.h, H, f.router.round, R, E, H, K, L);
  router_presplit = !ps.round && fused && opts(L).prefill_proj_fuse && !f.body_only && !f.router_in &&
                    !f.from_side && !router_route256 &&
                    !moe_route_pass_takes(rv.b.h, H, f.router.round, R, E, H, K, L) &&
                    can_bf16_presplit(f.router, R, H, L);
  if (f.loop_rank > 0) {
    const float* msg = rv.b.loop_msg + size_t(3) * R * H;
    if (loop_as_round(ps)) {
      const LoopGate gate = loop_gate(f.loop_ctrl, cur, msg, rv.b.attn_in);
      loop_control(&gate, 1, R, H, f.loop_rank, rv.b.ctrl_scratch, L);
      cur = rv.b.attn_in;
    } else if (fused) {
      apply_loop_ctrl_norm(cur, msg, R, H, f.loop_rank, f.loop_ctrl, f.norm, rv.b.ctrl_cat, rv.b.ctrl_gate,
                           rv.b.ctrl_gf, rv.b.h, H, L, router_presplit ? L.scratch->abuf : nullptr);
      norm_done = true;
    } else {
      apply_loop_ctrl(cur, msg, R, H, f.loop_rank, f.loop_ctrl, rv.b.ctrl_cat, rv.b.ctrl_gate, rv.b.ctrl_gf,
                      rv.b.attn_in, fused, L);
      cur = rv.b.attn_in;
    }
  }

  // Gemma 4's MLP beside the experts, first: its scratch (h, proj, act) is theirs after it (but mlp_into_x's, route).
  if (mlp_y && !mlp_into_x) {
    const auto& sm = block<MlpBlock>(s->m, f.mlp);
    const bool sm_norm_staged = !f.body_only && !f.res_query && f.loop_rank == 0 && cur == rv.b.x && fused &&
                                x_staged_lin && x_staged_lin_q8 == sm.w_gu.q8_inputs();
    mlp_body_impl(const_cast<float*>(cur), sm, R, rv.b.h, rv.b.proj, rv.ld_proj, rv.b.act, rv.ld_act, L, fused, false,
                  mlp_y, nullptr, 0, sm_norm_staged, nullptr, false);
  }
  if (zero_copy_body) {
    moe_in = cur;
  } else if (f.body_only) {
    CK(cudaMemcpyAsync(rv.b.h, cur, size_t(R) * H * sizeof(float), cudaMemcpyDeviceToDevice, st));
  } else if (!norm_done && !(latent && f.from_side)) {  // (latent experts beside side rows read no normed rows)
    if (round_q8)
      rmsnorm_moe_q8(cur, H, f.norm.w, f.norm.offset, f.norm.eps, rv.b.h, H, R, H, *msc, gate_up_mins(), st);
    else if (router_presplit)
      rmsnorm_split(cur, H, f.norm.w, f.norm.offset, f.norm.eps, R, H, L, false, rv.b.h);
    else
      rmsnorm(cur, H, f.norm.w, f.norm.offset, f.norm.eps, rv.b.h, H, R, H, st);
  }
  staged_ok = fused && f.body_only && cur == rv.b.x && !norm_done;
  residual = ps.res && ps.res->x_cur ? ps.res->x_cur : rv.b.x;
  // (Gemma 4's experts beside an MLP: their sum into h, free past their gate|up GEMMs, for the norm after them; latent
  // experts': into latent_out, Hx wide, for latent_norm)
  down_out = latent      ? rv.b.latent_out
             : f.post_conv ? rv.b.post_raw
             : mlp_y       ? rv.b.h
                           : (zero_copy_body && f.shared_inter ? rv.b.h : residual);
}

void MoeRun::route() {
  // What the router and a latent block's latent_down read: the pass's side rows (routed_from_side: an HC READ's second
  // read, or an MTP's side norm, written before this block in its layer: open's rule), else the experts' rows
  if (f.from_side && !rv.b.side) throw std::logic_error("cuda: an MoE block routed from side rows the pass has not");
  const float* const r_rows = f.from_side ? rv.b.side : moe_in;
  const bool staged_mlp = ps.res && ps.res->x_staged_i8_row;
  if (staged_mlp) {
    // Consume the READ's rows before routing or latent_down reuses the scratch. Both take r_rows from side.
    if (!mlp_into_x || !f.from_side || cur != residual)
      throw std::logic_error("cuda: staged MLP input requires latent experts on separate side rows");
    ps.res->x_staged_i8_row = false;
    relu2_body(residual, block<MlpBlock>(s->m, f.mlp), R, rv.b.h, rv.b.proj, rv.ld_proj, rv.b.act, rv.ld_act, L,
               fused, nullptr, false, Relu2Rows::i8_row);
  }
  if (ps.routed_ahead != &f) route_experts(r_rows);
  if (latent) {
    // latent_down's rows, the experts' input (latent_in, Hx wide), then the MLP body beside a body's latent experts
    // into x (mlp_into_x: the router and latent_down have read x)
    products_ahead = ps.routed_ahead == &f && overlaps_split();
    if (!products_ahead) gemm(r_rows, H, f.latent_down, Hx, H, rv.b.latent_in, Hx, R, false, L);
    moe_in = rv.b.latent_in;
    if (mlp_into_x && !staged_mlp) {
      if (cur != residual) throw std::logic_error("cuda: latent experts' MLP body beside rows other than x");
      mlp_body_impl(residual, block<MlpBlock>(s->m, f.mlp), R, rv.b.h, rv.b.proj, rv.ld_proj, rv.b.act, rv.ld_act, L,
                    fused, false, nullptr, nullptr, 0, false, nullptr, false);
    }
  }
  // Option moe_pairs_f16: a prompt pass's down pairs in binary16 where every expert kernel of the pass writes them
  // so: the format is the layer's (its resident experts', else its cold ones'), not the path's, so the mapped, CPU and
  // generic paths round the same pairs the same way.  A layer with down biases keeps float32 pairs: the sums of
  // binary16 pairs add no biases (moe.cu launch_weighted_sum).
  msc = moe_pairs16_view(f, msc, ps.round, R, L, msc16);
}

void MoeRun::route_experts(const float* r_rows) {
  const float* router_x = r_rows;
  if (f.router_in) {  // the router's own input (act: free here)
    rmsnorm(cur, H, f.router_in, 0.f, f.router_eps, rv.b.act, H, R, H, st);
    router_x = rv.b.act;
  }
  // A pass's router on exact weights where moe_route_pass takes it, its routing in the same launch but for 33 to 128
  // experts in a pass of up to 256 rows (fusion=0 always: linear_f32_pass's logits, then moe_route, the same experts
  // and weights); bf16 weights of 129 to 512 experts in passes of 256 rows or more, fused (moe_route_pass256);
  // else, and for a block with expert scales (moe_route's alone), the router's GEMM, then moe_route.  The fused routers
  // select by the gated scores: a router with the bias on the logits takes linear_f32_pass's logits (or its GEMM's,
  // FLYX_ACT_F32's router_f32_pass or linear_f32_pass past 128 experts), then moe_route with bias_on_logits, fused or
  // not.
  route_pass256 = !ps.round && fused && !f.expert_scale && !f.router_bias_on_logits && !f.router.f32_inputs &&
                  moe_route_pass256_takes(router_x, H, f.router.round, R, E, H, K, L);
  const bool route_pass = !f.expert_scale && moe_route_pass_takes(router_x, H, f.router.round, R, E, H, K, L);
  bool histogram_done = false;
  if (route_pass256) {
    moe_route_pass256(router_x, H, f.router.round, R, E, H, K, f.router_bias, f.gating_sigmoid, f.norm_weights,
                      f.norm_eps, f.route_scale, rv.b.moe_idx, rv.b.moe_w, L, f.router_logit_b);
  } else if (route_pass && fused && !f.router_bias_on_logits) {
    moe_route_pass(router_x, H, f.router.round, R, E, H, K, f.router_bias, f.gating_sigmoid, f.norm_weights, f.norm_eps,
                   f.route_scale, rv.b.moe_idx, rv.b.moe_w, rv.b.proj, L, f.router_logit_b);
  } else {
    if (route_pass) linear_f32_pass(router_x, H, f.router.round, E, H, rv.b.proj, E, R, false, st);
    else if (router_presplit || router_staged()) gemm_presplit(f.router, E, H, rv.b.proj, E, R, false, L);
    else if (!gemm_router(router_x, H, f.router, E, H, rv.b.proj, E, R, L))
      gemm(router_x, H, f.router, E, H, rv.b.proj, E, R, false, L);
    if (routes_counted()) {
      const bool can_group = routes_grouped();
      if (moe_route_counted(rv.b.proj, f.router_bias, R, E, K, f.gating_sigmoid, f.norm_weights, f.norm_eps,
                            f.route_scale, rv.b.moe_idx, rv.b.moe_w, f.route_histogram + (ps.round ? E : 0), L,
                            can_group ? msc : nullptr, can_group ? 4 : 0, f.expert_scale))
        route_pregrouped = 4;
      histogram_done = true;
    } else {
      moe_route(rv.b.proj, f.router_bias, R, E, K, f.gating_sigmoid, f.norm_weights, f.norm_eps, f.route_scale,
                rv.b.moe_idx, rv.b.moe_w, L, f.router_logit_b, false, f.expert_scale, f.router_bias_on_logits);
    }
  }

  // The adapters' experts by their ids, which a mapped layer's routes are no longer once placed in slots
  if (f.lora)
    CK(cudaMemcpyAsync(rv.b.lora_ids, rv.b.moe_idx, size_t(R) * K * sizeof(int), cudaMemcpyDeviceToDevice, st));
  if (f.route_histogram && !histogram_done)
    moe_place_ids(rv.b.moe_idx, R * K, E, nullptr, f.route_histogram + (ps.round ? E : 0), nullptr, st);
  if (cache_runs) experts_in();
}

void MoeRun::experts_in() {
  if (cache_beside) {
    // (a layer the pass has visited before: a loop's, or an MTP's at its last step)
    const auto& moving = ps.res->experts_moving;
    if (std::find(moving.begin(), moving.end(), f.paged_cache) != moving.end()) settle_experts(ps);
  }
  if (splits_misses()) {
    const int share = s->m->opt.expert_cache_cpu_share;
    const ExpertCacheSplit split{rv.b.hybrid_box, rv.b.hybrid_visit, f.paged_cache_handed,
                                 share < 0 ? 500 : share, f.paged_split, R,
                                 f.route_histogram ? f.route_histogram + E : nullptr};
    expert_cache_plan_split(*f.paged_cache, split, rv.b.moe_idx, R * K, L);
  } else {
    expert_cache_plan(*f.paged_cache, rv.b.moe_idx, R * K, L);
  }
  if (!cache_beside) return expert_cache_in(*f.paged_cache, st);
  CK(cudaEventRecord(s->experts_in.fork, st));
  CK(cudaStreamWaitEvent(s->experts_in.st, s->experts_in.fork, 0));
  expert_cache_in(*f.paged_cache, s->experts_in.st);
  CK(cudaEventRecord(s->experts_in.join, s->experts_in.st));
}

void MoeRun::experts_out() {
  if (!cache_beside) {
    expert_cache_out(*f.paged_cache, st);
    return expert_cache_settle(*f.paged_cache, st);
  }
  CK(cudaEventRecord(s->experts_out.fork, st));
  for (cudaEvent_t e : {s->experts_out.fork, s->experts_in.join}) CK(cudaStreamWaitEvent(s->experts_out.st, e, 0));
  expert_cache_out(*f.paged_cache, s->experts_out.st);
  ps.res->experts_moving.push_back(f.paged_cache);
}

void MoeRun::place_shared_expert() {
  can_overlap_shared =
      f.shared_inter > 0 && ps.round && !latent && !f.post_conv && !mlp_y && !f.lora &&
      rv.b.post_raw && rv.b.proj && rv.b.act &&
      rv.b.post_raw != rv.b.moe_act && rv.b.proj != rv.b.moe_act && rv.b.act != rv.b.moe_act &&
      rv.b.post_raw != rv.b.moe_gu && rv.b.proj != rv.b.moe_gu && rv.b.act != rv.b.moe_gu;
  // Fork the Q8 shared expert onto L.side beside the routed experts on st: their outputs (post_raw vs down_out) and
  // scratch (side_scratch q8/side_parts/side_count vs MoeScratch/round_count) are disjoint, hiding the shared expert
  // inside routed MoE launch/PCIe stalls with bit-identical results (Gate 4; fusion=0 stays sequential for Gate 2).
  shared_on_side =
      fused && can_overlap_shared && R <= FLYX_MAX_ROWS && L.side && L.side->st && opts(L).side_stream && L.scratch &&
      down_out != moe_in && rv.b.post_raw != down_out && rv.b.proj != down_out && rv.b.act != down_out &&
      f.shared_gu.q8_inputs() && f.shared_down.q8_inputs();
  // From the HC read on, beside the router, routing and any expert-cache plan and copies too, where the side stream goes
  // ahead of st (the GPU's own table or the options: BackendOptions::side_ahead), its gate|up rows have a buffer of
  // their own and the router's launch reads x's float32 rows and writes its logits alone (a float32 or bf16 router in
  // a round: router_f32, linear_f32), the routing after it the MoE scratch, and the expert cache's launches only its
  // tables, room and slots: neither branch writes what the other reads (the shared expert writes shared_proj,
  // L.scratch's 8-bit rows and the side stream's sums, act and post_raw).  Only where the routed experts start it
  // first anyway (resident_experts, or direct_experts with GPU-resident shared weights — including expert_cache and
  // direct pinned cold experts — never a gathered, hybrid, or pageable-staged round, which either run the shared
  // expert on st in their copy/CPU bubble or may throw while staging before leave() joins L.side).  Its blocks go
  // ahead of the routed experts' (the side stream's priority), so it is done before their down GEMM.
  const bool shared_dense_resident =
      !paged::has_paged_weights(s->m) ||
      (ps.cur_block >= 0 && paged::is_paged_block_dense_resident(s->m, ps.cur_block));
  const bool may_gather =
      (R > 1 ? f.paged_gather_multi : f.paged_gather_r1) && s->m->opt.expert_overlap && s->gather_side.st &&
      st == s->st && rv.b.gather_rows > 0 && rv.b.gather_slot && rv.b.gather_ids && rv.b.gathered &&
      f.paged_resident_dev && f.paged_group_hosts_dev &&
      (R <= rv.b.gather_rows || (R > 1 && rv.b.gather_rows > 1 && R <= rv.b.gather_id_rows));
  const bool paged_direct_from_read =
      f.paged_groups.empty() || f.paged_all_resident ||
      (!ps.batch && !f.paged_any_pageable_cold && !f.paged_any_cpu_compute && !may_gather &&
       shared_dense_resident);
  shared_from_read = s->m->opt.side_ahead && shared_on_side && rv.b.shared_proj && !f.router_in && !router_staged() &&
                     (f.router.round.f32 || f.router.round.b16) && paged_direct_from_read;
}

void MoeRun::run_shared_body_on(const Launch& L_sh) {
  if (!f.shared_inter || shared_body_done) return;
  shared_body_done = true;
  const int I_shared = f.shared_inter, gu_n = gateless ? I_shared : 2 * I_shared;
  const int act = gateless ? FLYX_MOE_RELU2 : FLYX_MOE_SWIGLU;
  const float limit = moe_relu2_limit(f.act);
  float* const gu_rows = shared_from_read ? rv.b.shared_proj : rv.b.proj;
  // Beside the router its first launch starts once the read has ended, not as a programmatic dependent of it: the
  // layer waits for the router, and blocks of a stream that goes ahead held the router's back while they waited for
  // the read too (RTX 5070 Ti, Qwen4-35B-A3B: it ended 9 us after the read where 3.3 do).
  KernelOptions in_order = opts(L_sh);
  in_order.pdl = in_order.pdl && !shared_from_read;
  Launch first = L_sh;
  first.opt = &in_order;
  if (fused) {
    const bool sh_staged = (staged_ok && x_staged_lin && router_keeps_scratch() &&
                            x_staged_lin_q8 == f.shared_gu.q8_inputs() && can_stage_lin(f.shared_gu, H, R, L_sh)) ||
                           (shexp_pass_q8 && L_sh.scratch == L.scratch && f.shared_gu.q8_inputs());
    if (!gateless && sh_staged && R <= 16 && f.shared_gu.packed() && f.shared_down.q8_inputs() &&
        gemm_blocks_round_glu_takes(f.shared_gu.blk.data(), int(f.shared_gu.blk.size()), R, I_shared, L_sh)) {
      const RoundGlu glu{gu_rows, 2 * I_shared, I_shared};
      Launch gu = first;
      gu.glu = &glu;
      gemm_presplit(f.shared_gu, 2 * I_shared, H, gu_rows, 2 * I_shared, R, false, gu);
      const Scratch act_q8 = glu_inputs(*L_sh.scratch);
      Launch down = L_sh;
      down.scratch = &act_q8;
      gemm_presplit(f.shared_down, H, I_shared, rv.b.post_raw, H, R, false, down);
    } else {
      if (sh_staged) gemm_presplit(f.shared_gu, gu_n, H, gu_rows, gu_n, R, false, first);
      else if (shexp_x_i8 && L_sh.scratch == L.scratch)
        gemm_blocks_i8_row_staged(f.shared_gu.blk[0], H, gu_rows, gu_n, R, false, first);
      else gemm(moe_in, H, f.shared_gu, gu_n, H, gu_rows, gu_n, R, false, first);
      if (can_stage_lin(f.shared_down, I_shared, R, L_sh) && I_shared % 64 == 0) {
        swiglu_split(gu_rows, gu_n, I_shared, R, L_sh, f.shared_down.q8_inputs(), nullptr, {}, act, false, limit);
        gemm_presplit(f.shared_down, H, I_shared, rv.b.post_raw, H, R, false, L_sh);
      } else {
        swiglu(gu_rows, gu_n, I_shared, rv.b.act, I_shared, R, L_sh.st, act, false, limit);
        gemm(rv.b.act, I_shared, f.shared_down, H, I_shared, rv.b.post_raw, H, R, false, L_sh);
      }
    }
  } else {
    gemm(moe_in, H, f.shared_gu, gu_n, H, gu_rows, gu_n, R, false, L_sh);
    swiglu(gu_rows, gu_n, I_shared, rv.b.act, I_shared, R, L_sh.st, act, false, limit);
    gemm(rv.b.act, I_shared, f.shared_down, H, I_shared, rv.b.post_raw, H, R, false, L_sh);
  }
}

void MoeRun::start_shared_side() {
  if (!shared_on_side || shared_body_done) return;
  const Scratch side_scr = side_scratch(*L.scratch);
  Launch on = L;
  on.st = L.side->st;
  on.scratch = &side_scr;
  on.side = nullptr;
  CK(cudaEventRecord(L.side->fork, st));
  CK(cudaStreamWaitEvent(on.st, L.side->fork, 0));
  run_shared_body_on(on);
  CK(cudaEventRecord(L.side->join, on.st));
  // In a capture the side stream lets go of the branch's last kernel once the join holds it (leave() waits on the
  // join; every branch forked onto the side stream waits on its own fork first).  Kept, it would be a dependency of
  // the next branch too, and with that second edge out the graph runs the HC block's scatter after the join on
  // another stream than the routed experts' down projection: its programmatic dependency on that projection becomes
  // a full one (the scatter starts only once the projection has ended).
  cudaStreamCaptureStatus capturing = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(on.st, &capturing));
  if (capturing == cudaStreamCaptureStatusActive)
    CK(cudaStreamUpdateCaptureDependencies(on.st, nullptr, nullptr, 0, cudaStreamSetCaptureDependencies));
  shared_side_active = true;
}

// The adapters' second products on gate's and up's rows (moe_gu [R K][2 I]: gateless experts have none), their first
// (one a for every expert) on the rows the experts read.
void MoeRun::lora_gate_up(const Slice& x) {
  if (f.lora.in_rank <= 0) return;
  lora_begin(rv, f.lora.down_in(), f.lora.in_rank, x.in, H, H, x.rows, ldu, L);
  lora_ready(rv, f.lora.down_in(), f.lora.in_rank, x.in, H, H, x.rows, ldu, L);
  moe_lora_gate_up(rv.b.lora, ldu, x.lora_ids, x.rows, K, f.lora.b[0], f.lora.rank[0], f.lora.scale[0], f.lora.b[1],
                   f.lora.rank[1], f.lora.scale[1], I, raw_rows(x.rows), raw_ld, st);
}

// Down's adapter: v = sum_k w_k (a[e_k] act_k) a row, then out += b (scale v).
void MoeRun::lora_down(const Slice& x) {
  if (f.lora.out_rank <= 0) return;
  moe_lora_down(rv.b.moe_act, I, x.lora_ids, x.w, x.rows, K, f.lora.a_out, I, f.lora.out_rank, rv.b.lora, ldu, st);
  LoraUp up;
  up.b[0] = f.lora.b[2];
  up.n[0] = H;
  up.rank[0] = f.lora.out_rank;
  up.scale[0] = f.lora.scale[2];
  up.linears = 1;
  lora_up_any(rv, up, x.out, H, x.rows, ldu, L);
}

// moe_gu's rows activated: with to_q8, where down reads 8-bit rows, into the scratch in those; else into moe_act.
void MoeRun::activate(const Slice& x, Activations& a, bool to_q8) {
  lora_gate_up(x);
  if (to_q8 && moe_round_q8_down(f.down, x.rows, K, I, msc, L)) {
    swiglu_moe_q8(raw_rows(x.rows), raw_ld, I, x.rows * K, *msc, moe_q8_mins(f.down), st, f.act.kind,
                  moe_relu2_limit(f.act));
    a.q8_ready = true;
    return;
  }
  act_rows(x);
  if (a.round16) round_rows_bf16(rv.b.moe_act, I, I, x.rows * K, st);
}

// The block kernels' gate|up GEMM of experts with no gate, writing down's 8-bit rows itself; false where either
// projection's kernel refuses them.
bool MoeRun::mmq_gate_up_q8(const Slice& x, Activations& a, const ExpertGroupTable* gt) {
  if (!fused || !gateless || f.act.bias || !rv.b.moe_act ||
      !moe_mmq_fast_q8out_takes(f.gate_up, x.rows, K, I, Hx, msc, L, f.act.kind))
    return false;
  const MoeQ8Out act = act_q8(x.rows);
  const MoeScratch down_sc = moe_down_scratch(*msc, act, x.rows * K, I);
  if (!moe_round_q8_down(f.down, x.rows, K, I, &down_sc, L)) return false;
  a.grouped = moe_bank_gate_up_mmq_q8out(x.in, Hx, f.gate_up, x.idx, x.rows, K, I, Hx, act, msc, L, gt, 0,
                                         moe_relu2_limit(f.act));
  a.set_in_act(down_sc);
  return true;
}

// Where a pass's gate|up GEMM on MXFP4 experts with MXFP8 or 8-bit inputs (gateless ones: FLYX_ACT_Q8's, in MXFP8 where
// the scratch has mxfp8_passes) stages its activations for the down GEMM (values and scales in moe_act). Both
// projections must use the same format, else each GEMM stages its own inputs with the same bits.
// Gateless experts' by the rule moe_gu was sized by.
uint8_t* MoeRun::act8_pass(const Slice& x) const {
  const auto mxfp8 = [](const ExpertMat& w) { return w.blk.mxfp8 || w.blk.mxfp8_q8; };
  const bool takes = gateless ? x.rows > FLYX_MAX_ROWS && !L.round_rows &&
                                    gateless_passes_stage_up(s->m, f, s->m->need.moe_mxfp4_q8_passes)
                              : fused && moe_mxfp4_act8_staged(f.gate_up, x.rows, L, msc) &&
                                    moe_mxfp4_act8_staged(f.down, x.rows, L, msc) && mxfp8(f.gate_up) == mxfp8(f.down);
  return takes ? reinterpret_cast<uint8_t*>(rv.b.moe_act) : nullptr;
}

void MoeRun::resident_experts() {
  start_shared_side();
  const bool q8_in = rows_staged();
  const int most = f.separate_gate_up || f.lora ? R : slice_rows();
  for (int r0 = 0; r0 < R; r0 += most) {
    const Slice x = slice(r0, most);
    Activations a;
    if (f.separate_gate_up) resident_gate_and_up(x, q8_in, a);
    else resident_gate_up(x, q8_in, a);
    resident_down(x, a);
    lora_down(x);
  }
}

void MoeRun::resident_gate_up(const Slice& x, bool q8_in, Activations& a) {
  const ExpertMat &gate = f.gate_up, &down = f.down;
  // The activations in bf16 straight into the down GEMM: an NVFP4 round's, or a pass's on MXFP4 bf16 experts (the
  // down matrix MXFP4 bf16 too): the same bits as staging them.
  if (fuse_act && ((q8_in && moe_round_bf16_down(down, R, K, I, msc, L)) ||
                   (moe_mxfp4_bf16_act_staged(gate, R, L) && moe_mxfp4_bf16_act_staged(down, R, L))))
    a.act_bf16 = act_as_bf16();
  a.act8 = act8_pass(x);
  // (a whole pass's alone: a shorter last slice could take another kernel than the slices before it)
  if (x.whole && !a.act_bf16 && !a.act8 && dp4a_writes_q8(R)) {
    const MoeQ8Out act = act_q8(R);
    const MoeScratch down_sc = moe_down_scratch(*msc, act, R * K, I);
    if (moe_grouped_dp4a_takes(down, R, K, I, &down_sc, L)) {
      a.grouped = moe_bank_gate_up_q8out(x.in, Hx, gate, x.idx, R, K, I, Hx, f.act, act, msc, L, q8_in);
      a.set_in_act(down_sc);
      return;
    }
  }
  if (!a.act8 && mmq_gate_up_q8(x, a, nullptr)) return;
  const bool activated = fuse_act || a.act8;
  a.grouped = moe_gate_up(x.in, Hx, gate, x.idx, x.rows, K, I, Hx, f.act, activated, gate_up_out(x.rows, activated),
                          gu_ld, msc, L, q8_in, a.act_bf16, a.act8);
  if (!activated) activate(x, a, activation_to_q8());
}

void MoeRun::resident_gate_and_up(const Slice& x, bool q8_in, Activations& a) {
  const ExpertMat &gate = f.gate_up, &up = f.up;
  const bool sep_q8 = fused && ps.round && rounds_q8(R);
  if (sep_q8 && halves_fuse() && R <= FLYX_MAX_ROWS && moe_act_base(f.act)) {
    if (q8_in && moe_round_bf16_down(f.down, R, K, I, msc, L)) a.act_bf16 = act_as_bf16();
    a.grouped = moe_gate_up(x.in, Hx, gate, x.idx, R, K, I, Hx, f.act, true, rv.b.moe_act, I, msc, L, q8_in, a.act_bf16,
                            nullptr, &up);
    return;
  }
  if (sep_q8 && !q8_in) moe_stage_q8(x.in, Hx, Hx, R, *msc, gate_up_mins(), st);
  // Each unfused projection writes I rows of its own dtype into one half of [R, K, 2I].
  float* const raw = raw_rows(R);
  moe_gate_up(x.in, Hx, gate, x.idx, R, K, I, Hx, f.act, false, raw, 2 * I, msc, L, sep_q8);
  a.grouped = moe_gate_up(x.in, Hx, up, x.idx, R, K, I, Hx, f.act, false, raw + I, 2 * I, msc, L, sep_q8);
  activate(x, a, sep_q8 && activation_to_q8());
}

void MoeRun::resident_down(const Slice& x, const Activations& a) {
  // The next attention's norm of the rows the weighted sum leaves, in 8 bits as its producer writes them (in one
  // launch for a pass: moe_weighted_sum_norm), where that attention takes them (attn_layer); not in a layer-major
  // pass's sub-pass, after which the next node runs every other sub-pass first, nor where gemm takes that attention's
  // float32 rows to per-row INT8 (lin_i8_row_f32_takes: 8-bit rows would reach it quantized twice)
  const AttnBlock* na = ps.next_fused_attn;
  const bool layer_major = s->m->paged && s->m->paged->has_plan() && s->m->paged->executor().in_pass();
  const bool then_norm = x.whole && fused && na && ps.res && !ps.round && ps.sub < 0 && R > FLYX_MAX_ROWS &&
                         !f.post_conv && !layer_major && down_out == rv.b.x && !f.body_only && !f.shared_inter &&
                         !na->body_only && !na->lora && na->hidden == H && na->w_in.q8_inputs() && !residual16(ps) &&
                         !lin_i8_row_f32_takes(na->w_in, H, R, L);
  moe_down(rv.b.moe_act, I, f.down, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, moe_sum_adds(f), a.scratch(msc), L,
           a.act_bf16, a.grouped, f.down_b, a.act8,
           then_norm ? NextNorm{na->norm.w, na->norm.offset, na->norm.eps} : NextNorm{}, a.q8_ready);
  if (then_norm) ps.res->normed = na;
}

void MoeRun::paged_experts() {
  // The stack's pass of a shared round's every row (Pass::batch) on expert groups off the device: shares_round
  // takes no such round.  A drafter's MoE that a sequence's own node runs in it, and run_batch's own pass of every
  // row (batch_takes), have no Pass::batch: shares_round and batch_takes alone hold those.
  if (ps.batch && !f.paged_all_resident)
    throw std::logic_error("moe_layer: a shared round on expert groups off the device");
  // HybridPool reads a layer's cold experts directly from pinned host slabs.
  if (f.paged_any_pageable_cold && !f.paged_all_resident) {
    // The decode layout's group tables hold a placeholder for a group kept in pageable memory: a round, and a prompt
    // pass on that layout (seq_limits' bound_rows), stage the groups their rows route to and point the table at them
    // (after reading the router's ids back), and every read below goes through that table.  A prompt's own layout
    // streams such groups through its arena: a pass over them anywhere else has nothing that stages them.
    if (!ps.round && !(s->m->paged && s->m->paged->plan_phase() == 1u))
      throw std::logic_error("paged expert_group: a prompt pass over experts kept in pageable memory off the decode "
                             "layout");
    if (!ps.round && !tables)
      throw std::logic_error("paged expert_group: a pass over experts kept in pageable memory on kernels that do not "
                             "read the group tables");
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(st, &capture));
    if (capture != cudaStreamCaptureStatusNone)
      throw std::logic_error("paged expert_group: a captured round or pass that stages pageable experts");
    paged::stage_pageable_decode_experts(s->m, &f, rv.b.moe_idx, R * K, st);
  }
  if (splits_misses()) return split_experts();
  const auto grouped_kernel = [&](const ExpertMat& w, int columns) {
    if (!has_table) return GroupedMoe::none;
    // (gateless experts' MXFP4 blocks as the block kernels', so that every pass of a gateless layer reads the table)
    const GroupedMoe by = moe_grouped_kernel(w, R, K, columns, msc, L, biased, gateless);
    return tables || by == GroupedMoe::bf16 ? by : GroupedMoe::none;
  };
  if (!f.separate_gate_up) gu_by = grouped_kernel(f.gate_up, Hx);
  dn_by = grouped_kernel(f.down, I);
  const bool share_sum_dest_ok =
      (zero_copy_body && !moe_sum_adds(f)) ||
      (!f.body_only && !f.post_conv && !f.out_norm.w && moe_sum_adds(f) && down_out == rv.b.x);
  can_share_sum =
      fused && f.shared_inter > 0 && share_sum_dest_ok && !f.down_b && !f.lora && !mlp_y && !latent && msc &&
      msc->down_buf &&
      moe_sum_slots_shared_takes(msc->down_buf, rv.b.x, moe_in, f.shared_router, rv.b.post_raw, K, H, msc->down16);
  // In a pass the projection scratch overlays the routed pairs (moe_overlay: rv.b.proj aliases msc->down_buf).
  // Finish the shared expert before the routed experts so rv.b.post_raw (outside the overlay) holds its output
  // before routed pairs fill down_buf; the 8-bit downs (dn_q8) also require !round_q8 because round_q8 stages into
  // msc->q8_a inside the overlay.
  if (can_share_sum && !ps.round && (moe_in == rv.b.x || moe_in == rv.b.h) &&
      ((dn_by == GroupedMoe::nvfp4 && msc->down16 && moe_in == rv.b.x) ||
       (dn_by == GroupedMoe::dp4a && !msc->down16 && !round_q8) ||
       (dn_by == GroupedMoe::blocks && !round_q8))) {
    // Its gate|up on x as the HC MIX before staged it: since that kernel, no launch here wrote L.scratch (x read
    // as it is, zero_copy_body; no pending ShortConv, loop control, beside MLP or router input; the router in
    // k_moe_route_pass256, which reads x itself, and its ids placed in place).
    shexp_pass_q8 = x_pass_q8 && staged_ok && route_pass256 && !has_pending && !mlp_y && f.loop_rank == 0 &&
                    !f.router_in && !f.lora;
    shexp_x_i8 = !shexp_pass_q8 && stage_x_both();
    run_shared_body();
    shexp_pass_q8 = shexp_x_i8 = false;
    if (dn_by == GroupedMoe::nvfp4 && msc->down16) shared_pass = {rv.b.x, moe_in, f.shared_router, rv.b.post_raw};
  }
  if (gathered_round()) return;
  if (takes_hybrid()) hybrid_experts();
  else direct_experts();
}

// A round on the 8-bit kernels gathers its cold experts (paged_gather.h) where the load-time probe measured it paying
// for the layer's layout and the flags enabled it for this layer (update_paged_gather_flags), on the shapes
// paged_gather_refusal admits and a scratch holding its copy slots; any other round of such a layer runs direct,
// bit for bit what the gather runs.
bool MoeRun::gathered_round() {
  const int max_copies = std::min(R * K, rv.b.gather_rows * K);
  const bool gather_row_ok =
      R >= 1 && (R <= rv.b.gather_rows || (R > 1 && rv.b.gather_rows > 1 && R <= rv.b.gather_id_rows));
  if ((!f.separate_gate_up && !all_dp4a()) || !ps.round || !gather_row_ok || f.paged_all_resident ||
      f.paged_any_cpu_compute || f.paged_any_pageable_cold || !f.paged_resident_dev || !f.paged_group_hosts_dev ||
      !rv.b.gather_slot || !rv.b.gather_ids || !rv.b.gathered || !s->m->opt.expert_overlap || !s->gather_side.st ||
      st != s->st || !(R > 1 ? f.paged_gather_multi : f.paged_gather_r1))
    return false;
  const PagedGatherLayer layer = paged::paged_gather_layer(f);
  const char* why = paged_gather_refusal(layer, R, msc, L);
  if (!why && paged_layer_gather_bytes(layer, max_copies, false) > rv.b.gather_buf_bytes)
    why = "copies past the sequence's gather scratch";
  // Evidence (verbose, once a process each): the first round that gathers, and any enabled layer's round that
  // runs direct instead (its flags priced a gather this round does not run).
  static std::atomic<bool> told_gather{false}, told_refused{false};
  const char* cls = f.separate_gate_up ? "separate" : "gate|up";
  if (s->m->verbose && !why && !told_gather.exchange(true))
    std::fprintf(stderr,
                 "flyx-cuda: paged gather runs (class=%s, rows=%d, %d/%d copies, fused=%d, %zu scratch bytes)\n", cls,
                 R, max_copies, R * K, int(fused), rv.b.gather_buf_bytes);
  if (s->m->verbose && why && !told_refused.exchange(true))
    std::fprintf(stderr,
                 "flyx-cuda: paged gather enabled but refused in a round of %d rows (class=%s, %s): direct\n", R, cls,
                 why);
  if (why) return false;
  PagedGatherRound gr;
  gr.x = moe_in;
  gr.ids = rv.b.moe_idx;
  gr.weights = rv.b.moe_w;
  gr.rows = R;
  gr.gu = raw_rows(R);
  gr.act = rv.b.moe_act;
  gr.out = down_out;
  gr.accumulate = moe_sum_adds(f);
  gr.sc = msc;
  gr.L = L;
  gr.exact_situ = moe_situ_exact(L, R, f.gate_up);
  gr.q8_ready = rows_staged();
  gr.defer_reduce = sum_takes_shared() && !msc->down16;
  gr.max_copies = max_copies;
  gr.gather_ids = rv.b.gather_ids;
  gr.gather_slot = rv.b.gather_slot;
  gr.gathered = rv.b.gathered;
  gr.gathered_bytes = rv.b.gather_buf_bytes;
  gr.side = s->gather_side;
  gr.copied = s->gather_gate;
  run_paged_gather(
      layer, gr,
      [&]() {
        if (can_overlap_shared) run_shared_body();
      },
      fused);
  shared_sum_deferred = gr.defer_reduce;
  return true;
}

// Whether the CPU computes this round's cold experts beside the device's resident ones.  The pageable stage patches
// only the GPU base table; the CPU uses the independent host table and per-expert cpu_ok mask, which excludes every
// staged group.
bool MoeRun::takes_hybrid() const {
  if (biased || f.lora) return false;
  const bool q8_round = f.separate_gate_up ? ps.round && sep_tables(R) && rounds_q8(R) && dn_q8() : all_dp4a();
  return (q8_round || bf16_round()) && hybrid_round(ps, f, msc);
}

void MoeRun::hybrid_experts() {
  const ExpertMat &gate = f.gate_up, &up = f.up;
  const Slice x = slice(0, R);
  const bool cpu_q8 = !gate.bf16_rows(), cpu_down = hybrid_down_round(ps, f, msc);
  const bool q8_in = rows_staged(), q8_ready = q8_in || cpu_q8, bf16 = bf16_round();
  if (cpu_q8 && !q8_in) moe_stage_q8(x.in, Hx, Hx, R, *msc, gate_up_mins(), st);
  const int* gpu_ids = hybrid_ring(ps, f, *msc, x.in, st, cpu_down);
  const BankRange every = R > 1 ? BankRange{0, E} : BankRange{};

  int grouped = 0;
  bool activated = false;
  if (!f.separate_gate_up && bf16) {
    activated = fuse_act;
    grouped = moe_bank_gate_up(x.in, Hx, gate, gpu_ids, R, K, I, Hx, f.act, fuse_act, gate_up_out(R, fuse_act),
                               gu_ld, msc, L, /*q8_ready=*/false, nullptr, every, nullptr, nullptr, &gt_gu);
  } else if (!f.separate_gate_up) {
    activated = fuse_act;
    grouped = moe_bank_gate_up_grouped(x.in, Hx, gate, gt_gu, gpu_ids, R, K, I, Hx, f.act, fuse_act,
                                       gate_up_out(R, fuse_act), gu_ld, msc, L, q8_ready, nullptr, every);
  } else if (cpu_q8 && halves_fuse() && R <= FLYX_MAX_ROWS && moe_act_base(f.act)) {
    activated = true;
    grouped = moe_bank_gate_up(x.in, Hx, gate, gpu_ids, R, K, I, Hx, f.act, true, rv.b.moe_act, I, msc, L, q8_ready,
                               nullptr, every, nullptr, &up, &gt_gu, &gt_up);
  } else {
    float* const raw = raw_rows(R);
    const int first = moe_bank_gate_up(x.in, Hx, gate, gpu_ids, R, K, I, Hx, f.act, false, raw, 2 * I, msc, L,
                                       q8_ready, nullptr, every, nullptr, nullptr, &gt_gu);
    grouped = moe_bank_gate_up(x.in, Hx, up, gpu_ids, R, K, I, Hx, f.act, false, raw + I, 2 * I, msc, L,
                               q8_ready, nullptr, every, nullptr, nullptr, &gt_up, nullptr, first);
  }
  const auto down = [&](const int* ids, bool accumulate, int regroup, const BankDispatch& dispatch) {
    if (dn_by == GroupedMoe::dp4a)
      moe_bank_down_grouped(rv.b.moe_act, I, f.down, gt_dn, ids, x.w, R, K, Hx, I, x.out, Hx, accumulate, msc, L,
                            nullptr, regroup, dispatch);
    else
      moe_bank_down(rv.b.moe_act, I, f.down, ids, x.w, R, K, Hx, I, x.out, Hx, accumulate, msc, L, nullptr, regroup,
                    dispatch, nullptr, /*q8_ready=*/false, &gt_dn);
  };
  if (cpu_down) {
    if (!activated) act_rows(x);
    // (a bank's call of bf16 rows on one row too: its pairs left for the sum below, which the one-row kernel makes)
    down(gpu_ids, false, grouped, {bf16 ? BankRange{0, E} : every, true});
    if (can_overlap_shared) run_shared_body();
    hybrid_land_down(ps, f, *msc, x.in);
    moe_sum_slots(msc->down_buf, x.w, R, K, Hx, x.out, moe_sum_adds(f), st);
  } else {
    if (can_overlap_shared) run_shared_body();
    hybrid_land(ps, f, *msc, x.in, activated);
    if (!activated) act_rows(x);
    down(x.idx, moe_sum_adds(f), 0, {BankRange{}, false});
  }
}

// Give the CPU the mixer and dense MLP's time too. The GPU products can use the eviction stream between the
// previous layer's writeback and this one's. The incoming copies still run independently on experts_in.
void MoeRun::start_split() {
  Scratch sc = group_input(*L.scratch, 1, R, H);
  Launch projection = L;
  projection.scratch = &sc;
  gemm(rv.b.side, H, f.latent_down, Hx, H, rv.b.latent_in, Hx, R, false, projection);
  moe_in = rv.b.latent_in;
  down_out = rv.b.latent_out;
  const SideStream& side = s->experts_out;
  CK(cudaEventRecord(side.fork, st));
  CK(cudaStreamWaitEvent(side.st, side.fork, 0));
  Launch on = L;
  on.st = side.st;
  on.side = nullptr;
  on.scratch = nullptr;
  split_products(on);
  CK(cudaEventRecord(side.join, side.st));
}

void MoeRun::split_products(const Launch& on) {
  const Slice x = slice(0, R);
  // The CPU reads the same staged rows. Its pairs get id -1 in the GPU's GEMMs.
  moe_stage_q8(x.in, Hx, Hx, R, *msc, gate_up_mins(), on.st);
  const int* gpu_ids = hybrid_ring(ps, f, *msc, x.in, on.st, /*with_down=*/true, /*cache_split=*/true);
  const BankRange every = R > 1 ? BankRange{0, E} : BankRange{};
  float* const act = rv.b.moe_act;
  const int grouped = moe_bank_gate_up_grouped(x.in, Hx, f.gate_up, gt_gu, gpu_ids, R, K, I, Hx, f.act,
                                               /*fuse_act=*/false, act, I, msc, on, /*q8_ready=*/true, nullptr, every);
  swiglu_moe_q8(act, I, I, R * K, *msc, moe_q8_mins(f.down), on.st, f.act.kind, moe_relu2_limit(f.act));
  moe_bank_down_grouped(act, I, f.down, gt_dn, gpu_ids, x.w, R, K, Hx, I, x.out, Hx, /*accumulate=*/false, msc, on,
                        nullptr, grouped, {every, /*defer_reduce=*/true}, /*q8_ready=*/true);
}

// Complete late or refused CPU pairs from the host copies, then sum in the round's original order.
void MoeRun::split_experts() {
  if (products_ahead) CK(cudaStreamWaitEvent(st, s->experts_out.join, 0));
  else split_products(L);
  const Slice x = slice(0, R);
  hybrid_land_down(ps, f, *msc, x.in);
  experts_out();
  moe_sum_slots(msc->down_buf, x.w, R, K, Hx, x.out, moe_sum_adds(f), st);
}

// Every expert read where it is.  Each projection runs its single-launch grouped kernel where it has one (so a round's
// CUDA graph stays compact), whatever the other's (UD-IQ3_XXS: IQ2 and IQ3 gate|up, NVFP4 down), else a launch a group.
void MoeRun::direct_experts() {
  start_shared_side();
  const int most = all_dp4a() ? R : slice_rows();  // (those kernels chunk a pass themselves)
  for (int r0 = 0; r0 < R; r0 += most) {
    const Slice x = slice(r0, most);
    if (pass_gathered(x)) continue;
    Activations a;
    if (f.separate_gate_up) direct_gate_and_up(x, a);
    else direct_gate_up(x, a);
    direct_down(x, a);
    lora_down(x);
  }
  if (cache_runs) experts_out();
}

// A slice's down pairs left in the scratch for the shared expert's product to go in with their weighted sum (share): a
// slice of the pass sums them here, the whole pass with the layer's sum (leave).
void MoeRun::reduce_shared(const Slice& x, bool share) {
  if (share && !x.whole) {
    moe_sum_slots_shared(msc->down_buf, x.w, x.rows, K, H, rv.b.x + x.at, x.in, f.shared_router, rv.b.post_raw + x.at,
                         L, msc->down16, moe_sum_adds(f));
    shared_pass = {rv.b.x, moe_in, f.shared_router, rv.b.post_raw};
  } else {
    shared_sum_deferred = share;
  }
}

// A prompt pass's experts off the device, each read in place from its pinned pages through the group table: copied to
// the device in waves beside the GEMMs instead (paged_pass_gather.h), where its refusal admits the slice.
bool MoeRun::pass_gathered(const Slice& x) {
  if (ps.round || !paged_pass_gathers(s->m, f, R) || gu_by != GroupedMoe::blocks || dn_by != GroupedMoe::blocks ||
      !s->own.gathered || !s->pass_gathered_bytes || !s->pass_lane.stream() || st != s->st)
    return false;
  const PassGatherLayer layer{paged::paged_gather_layer(f), f.paged_cold_experts};
  PassGatherSlice slice;
  slice.x = x.in;
  slice.ids = x.idx;
  slice.weights = x.w;
  slice.rows = x.rows;
  slice.fuse_act = fuse_act;
  slice.act8 = act8_pass(x);
  slice.gu = fuse_act || slice.act8 ? nullptr : raw_rows(x.rows);
  slice.ld_gu = raw_ld;
  slice.act = rv.b.moe_act;
  slice.out = x.out;
  slice.accumulate = moe_sum_adds(f);
  slice.defer_reduce = sum_takes_shared();
  slice.sc = msc;
  slice.L = L;
  slice.exact_situ = moe_situ_exact(L, R, f.gate_up);
  slice.ring = s->own.gathered;
  slice.ring_bytes = s->pass_gathered_bytes;
  slice.lane = &s->pass_lane;
  if (paged::pass_waits_for_counts(s->m)) {
    slice.count_host = s->pass_count_host;
    slice.counted = s->pass_counted;
  }
  const char* why = paged_pass_gather_refusal(layer, slice);
  // Counted for close_model's verbose report; the model's first slice that gathers and first one refused told.
  const uint64_t told = (why ? s->m->pass_gather_refusals : s->m->pass_gathers).fetch_add(1);
  if (s->m->verbose && told == 0 && !why)
    std::fprintf(stderr, "flyx-cuda: paged pass gather runs (rows=%d, waves of %d copies, %zu ring bytes)\n", x.rows,
                 pass_gather_slots(layer, x.rows * K, slice.ring_bytes), slice.ring_bytes);
  if (s->m->verbose && told == 0 && why)
    std::fprintf(stderr, "flyx-cuda: paged pass gather refused for a pass of %d rows (%s): read in place\n", x.rows,
                 why);
  if (why) return false;
  if (run_paged_pass_gather(layer, slice)) s->m->pass_count_waits.fetch_add(1);
  reduce_shared(x, slice.defer_reduce);
  return true;
}

// Whether an NVFP4 pass's activations go to down in bf16, with moe_a4_gu_terms and moe_a4_dn_terms (option moe_act16).
bool MoeRun::act16_pass(int rows) const {
  const auto& o = s->m->opt;
  // (a gateless expert's relu^2 in the act16 up GEMM has no limit: a limited one, moe_relu2_limit, runs unfused)
  return dn_by == GroupedMoe::nvfp4 && !ps.round && R > FLYX_MAX_ROWS && !L.round_rows && o.moe_act16 &&
         f.gate_up.N == ((f.separate_gate_up || gateless) ? I : 2 * I) && gt_gu.group_base && gt_dn.group_base &&
         (!gateless || moe_relu2_limit(f.act) == 0.f) &&
         (!f.separate_gate_up || (f.up.N == I && gt_up.group_base)) &&
         moe_nvfp4_act16_takes(L, rows, f.gate_up.n_experts, K, Hx, I, msc, o.moe_a4_gu_terms, o.moe_a4_dn_terms);
}

void MoeRun::direct_gate_up(const Slice& x, Activations& a) {
  const ExpertMat &gate = f.gate_up, &down = f.down;
  bool activated = fuse_act;
  switch (gu_by) {
    case GroupedMoe::dp4a: {
      const bool q8_in = rows_staged();
      if (all_dp4a() && dp4a_writes_q8(x.rows)) {
        const MoeQ8Out act = act_q8(x.rows);
        a.grouped = moe_bank_gate_up_q8out(x.in, Hx, gate, x.idx, x.rows, K, I, Hx, f.act, act, msc, L, q8_in,
                                           BankRange{}, nullptr, &gt_gu, nullptr, route_pregrouped);
        a.set_in_act(moe_down_scratch(*msc, act, x.rows * K, I));
        return;
      }
      a.grouped = moe_bank_gate_up_grouped(x.in, Hx, gate, gt_gu, x.idx, x.rows, K, I, Hx, f.act, fuse_act,
                                           gate_up_out(x.rows, fuse_act), gu_ld, msc, L, q8_in, nullptr, BankRange{},
                                           all_dp4a() ? route_pregrouped : 0);
      break;
    }
    case GroupedMoe::bf16:
    case GroupedMoe::wide:
    case GroupedMoe::mxfp4:
      if (fuse_act && gu_by == GroupedMoe::mxfp4 && dn_by == GroupedMoe::mxfp4) {
        if (moe_mxfp4_bf16_act_staged(gate, x.rows, L) && moe_mxfp4_bf16_act_staged(down, x.rows, L))
          a.act_bf16 = act_as_bf16();
        else
          a.act8 = act8_pass(x);
      }
      a.grouped = moe_bank_gate_up(x.in, Hx, gate, x.idx, x.rows, K, I, Hx, f.act, fuse_act,
                                   gate_up_out(x.rows, fuse_act), gu_ld, msc, L, /*q8_ready=*/false, a.act_bf16,
                                   BankRange{}, a.act8, nullptr, &gt_gu);
      break;
    case GroupedMoe::nvfp4: {
      // Over all E experts at once (W4A4 on sm_120a with moe_nvfp4=2, else the BF16 tensor core kernel): the bits of
      // moe_gate_up.
      const bool act16 = act16_pass(std::min(R, slice_rows()));
      const int terms = act16 ? s->m->opt.moe_a4_gu_terms : kMoeA4Terms;
      if (act16) a.dn_terms = s->m->opt.moe_a4_dn_terms;
      if (act16 && fused) {
        a.act16 = true;
        a.grouped = moe_bank_gate_up_grouped_nvfp4_act16(x.in, Hx, gate, gt_gu, x.idx, x.rows, K, I, Hx, f.act,
                                                         act_as_bf16(), I, msc, L, nullptr, nullptr, 0, terms);
        return;
      }
      a.round16 = act16;
      a.grouped = moe_bank_gate_up_grouped_nvfp4(x.in, Hx, gate, gt_gu, x.idx, x.rows, K, I, Hx, f.act, fuse_act,
                                                 gate_up_out(x.rows, fuse_act), gu_ld, msc, L, nullptr, nullptr, 0,
                                                 terms);
      break;
    }
    case GroupedMoe::blocks:
      if (gateless || dn_by == GroupedMoe::blocks) a.act8 = act8_pass(x);
      if (dn_by == GroupedMoe::blocks && !a.act8 && mmq_gate_up_q8(x, a, &gt_gu)) return;
      activated = fuse_act || a.act8;
      a.grouped = moe_bank_gate_up(x.in, Hx, gate, x.idx, x.rows, K, I, Hx, f.act, activated,
                                   gate_up_out(x.rows, activated), gu_ld, msc, L, /*q8_ready=*/false, nullptr,
                                   BankRange{}, a.act8, nullptr, &gt_gu);
      break;
    case GroupedMoe::none: {
      // A bank's ids are its slots, not the experts its biases are indexed by: a layer's gate|up biases (gpt-oss's)
      // go on with the activation after the banks (moe_act_rows reads the routed experts), the banks taking none.
      MoeAct bank_act = f.act;
      bank_act.bias = nullptr;
      // (gateless experts' banks stage one set of activations between them, as their table's GEMM does)
      if (gateless) a.act8 = act8_pass(x);
      activated = (fuse_act && !f.act.bias) || a.act8;
      if (f.paged_any_pageable_cold && !f.paged_all_resident)
        throw std::logic_error("paged expert_group: a round or pass with pageable cold gate|up experts cannot fall "
                               "back to direct_groups()");
      MoeStaged staged = MoeStaged::none;
      for (const auto& g : direct_groups())
        moe_bank_gate_up(x.in, Hx, g.gate_up, x.idx, x.rows, K, I, Hx, bank_act, activated,
                         gate_up_out(x.rows, activated), activated ? I : raw_ld, msc, L, /*q8_ready=*/false,
                         nullptr, BankRange{g.first_expert, g.count, &staged}, a.act8);
      break;
    }
  }
  if (!activated) activate(x, a, dn_q8() && activation_to_q8());
}

// Where the shared expert's gate|up takes the float32 -> per-row INT8 GEMM and the routed experts' gate|up (a gate
// and up stored apart, in one act16 launch) one-term planes of every row at once, moe_quant_a4_4over6_i8 writes both
// from one read of x, the bytes each would write: so long as nothing the shared expert writes (its rows in proj, act
// and post_raw, and L.scratch, which the workspace carves apart) lies over the planes.
bool MoeRun::stage_x_both() {
  const ExpertMat &gate = f.gate_up, &up = f.up;
  const Scratch* sc = L.scratch;
  const int I_sh = f.shared_inter, gu_n = gateless ? I_sh : 2 * I_sh;
  if (!fused || ps.round || L.round_rows || R <= FLYX_MAX_ROWS || x_staged_lin || !f.separate_gate_up || gateless ||
      slice_rows() < R || !tables || biased || !act16_pass(R) || s->m->opt.moe_a4_gu_terms != 1 || gate.N != I ||
      up.N != I || !moe_grouped_nvfp4_takes(gate, R, K, H, msc, L) || !moe_grouped_nvfp4_takes(up, R, K, H, msc, L) ||
      !moe_nvfp4_gu_planes_whole(L, R, gate.n_experts, K, H, msc, 1) || !lin_i8_row_f32_takes(f.shared_gu, H, R, L) ||
      !sc || !sc->q8 || !sc->row_scale || (reinterpret_cast<uintptr_t>(moe_in) & 15u))
    return false;
  const auto apart = [](const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a), pb = reinterpret_cast<uintptr_t>(b);
    return pa + a_bytes <= pb || pb + b_bytes <= pa;
  };
  const size_t rows_f32 = size_t(R) * H * sizeof(float), planes = moe_a4_fast_bytes(R, H, 1);
  if (!apart(msc->a4, planes, moe_in, rows_f32) || !apart(msc->a4, planes, sc->q8, size_t(R) * H) ||
      !apart(msc->a4, planes, sc->row_scale, size_t(R) * sizeof(float)) ||
      !apart(msc->a4, planes, rv.b.proj, size_t(R) * gu_n * sizeof(float)) ||
      !apart(msc->a4, planes, rv.b.act, size_t(R) * I_sh * sizeof(float)) ||
      !apart(msc->a4, planes, rv.b.post_raw, rows_f32) || !apart(sc->q8, size_t(R) * H, moe_in, rows_f32))
    return false;
  moe_quant_a4_4over6_i8(moe_in, H, R, H, msc->a4, sc->q8, sc->row_scale, L);
  x_planes = MoeStaged::a4_one;
  return true;
}

// A gate and up stored apart (each group's object holds planes of both), in one launch where a kernel reads both.
void MoeRun::direct_gate_and_up(const Slice& x, Activations& a) {
  const ExpertMat &gate = f.gate_up, &up = f.up;
  const int rows = x.rows;
  // A round, the dp4a kernels writing down's 8-bit rows where they can: the bits of two launches and moe_act_rows.
  if (ps.round && halves_fuse() && rows <= FLYX_MAX_ROWS && moe_act_base(f.act) && sep_tables(rows) &&
      rounds_q8(rows)) {
    const bool q8_in = staged_before();
    if (dn_by == GroupedMoe::dp4a && rv.b.moe_act && moe_dp4a_q8out_takes(gate, rows, K, I, Hx, msc, L, &up)) {
      const MoeQ8Out act = act_q8(rows);
      a.grouped = moe_bank_gate_up_q8out(x.in, Hx, gate, x.idx, rows, K, I, Hx, f.act, act, msc, L, q8_in, BankRange{},
                                         &up, &gt_gu, &gt_up, route_pregrouped);
      a.set_in_act(moe_down_scratch(*msc, act, rows * K, I));
      return;
    }
    a.grouped = moe_bank_gate_up(x.in, Hx, gate, x.idx, rows, K, I, Hx, f.act, true, rv.b.moe_act, I, msc, L, q8_in,
                                 nullptr, BankRange{}, nullptr, &up, &gt_gu, &gt_up, route_pregrouped);
    return;
  }
  // A prompt pass on the 64-row MMQ kernels.
  if (!ps.round && halves_fuse() && !moe_situ_exact(L, R, gate) && moe_act_base(f.act) && sep_tables(rows) &&
      moe_separate_mmq_takes(gate, up, rows, K, Hx, msc, L)) {
    a.grouped = moe_bank_gate_up(x.in, Hx, gate, x.idx, rows, K, I, Hx, f.act, true, rv.b.moe_act, I, msc, L,
                                 /*q8_ready=*/false, nullptr, BankRange{}, nullptr, &up, &gt_gu, &gt_up);
    return;
  }
  // NVFP4: one launch with the activation in registers, or two that share the staged inputs and the grouped tasks.
  if (tables && !biased && moe_grouped_nvfp4_takes(gate, rows, K, Hx, msc, L) &&
      moe_grouped_nvfp4_takes(up, rows, K, Hx, msc, L)) {
    const bool act16 = act16_pass(rows);
    const int terms = act16 ? s->m->opt.moe_a4_gu_terms : kMoeA4Terms;
    if (act16) a.dn_terms = s->m->opt.moe_a4_dn_terms;
    if (fused && gate.N == I && up.N == I) {
      a.act16 = act16;
      a.grouped = act16 ? moe_bank_gate_up_grouped_nvfp4_act16(x.in, Hx, gate, gt_gu, x.idx, rows, K, I, Hx, f.act,
                                                               act_as_bf16(), I, msc, L, &gt_up,
                                                               x.whole ? &x_planes : nullptr, 0, terms)
                        : moe_bank_gate_up_grouped_nvfp4(x.in, Hx, gate, gt_gu, x.idx, rows, K, I, Hx, f.act, true,
                                                         rv.b.moe_act, I, msc, L, &gt_up);
      return;
    }
    a.round16 = act16;
    float* const raw = raw_rows(rows);
    MoeStaged staged = MoeStaged::none;
    const int first = moe_bank_gate_up_grouped_nvfp4(x.in, Hx, gate, gt_gu, x.idx, rows, K, I, Hx, f.act, false,
                                                     raw, 2 * I, msc, L, nullptr, &staged, 0, terms);
    a.grouped = moe_bank_gate_up_grouped_nvfp4(x.in, Hx, up, gt_up, x.idx, rows, K, I, Hx, f.act, false,
                                               raw + I, 2 * I, msc, L, nullptr, &staged, first, terms);
    activate(x, a, false);
    return;
  }
  // Else each on its own, sharing the staged inputs, and the grouped tasks from gate to up to down.
  MoeStaged staged = MoeStaged::none;
  const auto project = [&](const ExpertMat& w, const ExpertGroupTable& gt, bool is_up) {
    float* half = raw_rows(rows) + (is_up ? I : 0);
    if (sep_table(w, rows) || (has_table && w.bf16_rows())) {
      const bool q8_ready = staged_before() && moe_round_q8(w, rows, K, Hx, msc, L);
      a.grouped = moe_bank_gate_up(x.in, Hx, w, x.idx, rows, K, I, Hx, f.act, false, half, 2 * I, msc, L, q8_ready,
                                   nullptr, BankRange{-1, 0, &staged}, nullptr, nullptr, &gt, nullptr, a.grouped);
      return;
    }
    // Pageable groups are staged into the table alone. The 8-bit round path also requires a table.
    if ((f.paged_any_pageable_cold && !f.paged_all_resident) ||
        (ps.round && tables && !biased && paged_separate_table_type(gate) && paged_separate_table_type(up)))
      throw std::logic_error("paged expert_group: a round of separately stored gate/up experts that cannot "
                             "read their group tables (MoE scratch or kernel without them)");
    a.grouped = 0;
    for (const auto& g : direct_groups())
      moe_bank_gate_up(x.in, Hx, is_up ? g.up : g.gate_up, x.idx, rows, K, I, Hx, f.act, false, half, 2 * I, msc, L,
                       /*q8_ready=*/false, nullptr, BankRange{g.first_expert, g.count, &staged});
  };
  project(gate, gt_gu, false);
  project(up, gt_up, true);
  activate(x, a, dn_q8() && activation_to_q8());
}

void MoeRun::direct_down(const Slice& x, const Activations& a) {
  const ExpertMat& down = f.down;
  const bool adds = moe_sum_adds(f);
  switch (dn_by) {
    case GroupedMoe::dp4a:
      shared_sum_deferred = x.whole && sum_takes_shared() && !msc->down16;
      moe_bank_down_grouped(rv.b.moe_act, I, down, gt_dn, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, adds, a.scratch(msc),
                            L, nullptr, a.grouped, {BankRange{}, shared_sum_deferred}, a.q8_ready, f.down_b);
      down_waits_first = shared_sum_deferred;  // its sum deferred: no weighted sum launched after it
      return;
    case GroupedMoe::bf16:
    case GroupedMoe::wide:
    case GroupedMoe::mxfp4:
      moe_bank_down(rv.b.moe_act, I, down, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, adds, msc, L, a.act_bf16, a.grouped,
                    {BankRange{}, /*defer_reduce=*/false}, f.down_b, false, &gt_dn, a.act8);
      return;
    case GroupedMoe::nvfp4: nvfp4_down(x, a); return;
    case GroupedMoe::blocks: {
      const bool share = sum_takes_shared();
      moe_bank_down(rv.b.moe_act, I, down, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, adds, a.scratch(msc), L, nullptr,
                    a.grouped, {BankRange{}, share}, nullptr, a.q8_ready, &gt_dn, a.act8);
      reduce_shared(x, share);
      return;
    }
    case GroupedMoe::none: break;
  }
  if (f.paged_any_pageable_cold && !f.paged_all_resident)
    throw std::logic_error("paged expert_group: a round or pass with pageable cold down experts cannot fall back "
                           "to direct_groups()");
  MoeStaged staged = MoeStaged::none;
  for (const auto& g : direct_groups())
    moe_bank_down(rv.b.moe_act, I, g.down, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, /*accumulate=*/false, msc, L,
                  nullptr, 0, {BankRange{g.first_expert, g.count, &staged}, /*defer_reduce=*/true}, nullptr,
                  /*q8_ready=*/false, nullptr, a.act8);
  // and its down biases with the weighted sum, by the pairs' experts (a deferred bank adds none)
  moe_sum_slots(msc->down_buf, x.w, x.rows, K, Hx, x.out, adds, st, /*fast=*/true, msc->down16, x.idx, f.down_b);
}

// A prefill pass whose sum the next node takes (the HC SCATTER after the MoE, in the same step: its pairs and routing
// still bound there): the binary16 pairs stay in down16 and hc_layer's SCATTER sums them into the streams
// (hc_moe_scatter), or writes the sum to x as nvfp4_down does (flush_pending_moe_sum) where it cannot.
bool MoeRun::next_takes_sum() const {
  if (!shared_pass || !fused || !ps.res || ps.round || R <= FLYX_MAX_ROWS || L.round_rows || !ps.res->next_in_step ||
      (ps.res->paged_rows && ps.res->paged_rows->rows_active) || !ps.next_block || !ps.next_fused || !msc->down16)
    return false;
  const auto* hc = std::get_if<HcBlock>(ps.next_block);
  return hc && hc->phase == FLYX_HC_SCATTER && hc->hidden == H &&
         hc_moe_scatter_takes(HcMoeSum{msc->down16, rv.b.moe_w, moe_in, f.shared_router, rv.b.post_raw, K}, R,
                              hc->streams, H, L);
}

void MoeRun::nvfp4_down(const Slice& x, const Activations& a) {
  const ExpertMat& down = f.down;
  const bool adds = moe_sum_adds(f);
  if (x.whole && next_takes_sum()) {
    const bool kept =
        a.act16 ? moe_bank_down_grouped_nvfp4_act16_keep(act_as_bf16(), I, down, gt_dn, x.idx, x.w, R, K, Hx, I, x.out,
                                                         Hx, adds, msc, L, a.grouped, shared_pass, a.dn_terms)
                : moe_bank_down_grouped_nvfp4_keep(rv.b.moe_act, I, down, gt_dn, x.idx, x.w, R, K, Hx, I, x.out, Hx,
                                                   adds, msc, L, a.grouped, shared_pass);
    if (!kept) return;
    auto& pm = ps.res->pending_moe;
    pm.active = true;
    pm.slots = msc->down_buf;
    pm.down16 = msc->down16;
    pm.ew = rv.b.moe_w;
    pm.input = moe_in;
    pm.router = f.shared_router;
    pm.expert = rv.b.post_raw;
    pm.x = rv.b.x;
    pm.rows = R;
    pm.top_k = K;
    pm.hidden = H;
  } else if (a.act16) {
    moe_bank_down_grouped_nvfp4_act16(act_as_bf16(), I, down, gt_dn, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, adds, msc,
                                      L, a.grouped, shared_pass.offset(x.at), a.dn_terms);
  } else {
    moe_bank_down_grouped_nvfp4(rv.b.moe_act, I, down, gt_dn, x.idx, x.w, x.rows, K, Hx, I, x.out, Hx, adds, msc, L,
                                a.grouped, shared_pass.offset(x.at), a.dn_terms);
  }
}

void MoeRun::leave() {
  if (latent) {
    latent_tail();
    return;
  }
  if (f.post_conv) {
    if (fused_boundary && ps.round && ps.res && post_conv_pends(rv.b, H)) {
      ps.res->pending = PendingPostConv{rv.b.post_raw, f.post_conv, f.sconv, f.sconv_offset, f.conv, false};
      return;
    }
    float* x_cur = (ps.res && ps.res->x_cur) ? ps.res->x_cur : rv.b.x;
    const bool fast_sc = !ps.round && fused && opts(L).prefill_proj_fuse;
    shortconv_rows(ps, f.sconv, rv.b.post_raw, H, f.post_conv, nullptr, 0, f.sconv_offset, H, f.conv, x_cur, H, true,
                   nullptr, fast_sc, false);
  } else if (mlp_y) {
    // Gemma 4's: the experts' output (in h: down_out) normed and added to the MLP's, the sum normed and added to x,
    // x then times the layer's scalar
    norm_add(mlp_y, H, rv.b.h, H, f.post_norm.w, f.post_norm.offset, f.post_norm.eps, nullptr, R, H, st);
    if (const AttnBlock* na = next_sandwich_attn(ps, H, R, L, fused);
        na && !f.shared_inter && residual == rv.b.x && f.out_norm.w) {
      norm_add_rmsnorm_split(residual, H, mlp_y, H, f.out_norm.w, f.out_norm.offset, f.out_norm.eps, f.out_scale,
                             na->norm.w, na->norm.offset, na->norm.eps, R, H, L, na->w_in.q8_inputs(), nullptr,
                             lin_hi_only(na->w_in));
      ps.res->normed = na;
    } else {
      norm_add(residual, H, mlp_y, H, f.out_norm.w, f.out_norm.offset, f.out_norm.eps, f.out_scale, R, H, st);
    }
  }
  if (f.shared_inter && !shared_pass) {
    if (shared_side_active) CK(cudaStreamWaitEvent(st, L.side->join, 0));
    else run_shared_body();
    if (shared_sum_deferred) {
      const auto* next_hc = (fused && ps.round && R <= FLYX_MAX_ROWS && !msc->down16 && !moe_sum_adds(f) &&
                             f.shared_router && ps.res && ps.next_block && ps.next_fused && H <= 2048 &&
                             (H & 3) == 0 && (reinterpret_cast<uintptr_t>(rv.b.hc_wide) & 15u) == 0)
                                ? std::get_if<HcBlock>(ps.next_block)
                                : nullptr;
      if (next_hc && next_hc->phase == FLYX_HC_SCATTER && next_hc->hidden == H) {
        // The scatter's inputs but the experts' rows (the routing's weights, moe_in, the streams and their inject)
        // were written before the routed experts' down projection waited, where that is the last kernel on st (the
        // shared expert's on the side stream): where the GPU's own table or the options say (BackendOptions::
        // scatter_ahead), the scatter reads them, and computes the shared expert's gate, beside that projection.
        const bool inputs_ahead = s->m->opt.scatter_ahead && shared_side_active && down_waits_first;
        ps.res->pending_moe_sum = {msc->down_buf, rv.b.moe_w, moe_in, f.shared_router, rv.b.post_raw, K, H,
                                   inputs_ahead};
      } else {
        moe_sum_slots_shared(msc->down_buf, rv.b.moe_w, R, K, H, rv.b.x, moe_in, f.shared_router, rv.b.post_raw, L,
                             msc->down16, moe_sum_adds(f));
      }
    } else {
      shared_expert_add(rv.b.x, moe_in, f.shared_router, rv.b.post_raw, R, H, st, zero_copy_body ? down_out : nullptr,
                        &L);
    }
  }
}

// Latent experts' tail: their sum (latent_out) normed by latent_norm and projected back by latent_up into dst, the
// routed value: added to x, or a body's x written (x = mlp + routed beside an MLP body, mlp_into_x); beside an MLP that
// ran first (post_raw), added to its output there and the sum to x (x + (routed + mlp), the reference's), or a body's
// x written and the MLP's output added after it.  latent_in, free past the gate|up GEMMs, holds the unfused path's
// normed rows.  (Shared experts, ShortConv and the rest are refused beside RELU2: open's rules.)
void MoeRun::latent_tail() {
  const int Lx = f.latent;
  const Lin& up = f.latent_up;
  float* dst = residual;
  bool acc = !f.body_only || mlp_into_x;
  if (mlp_y && !mlp_into_x) {
    if (f.body_only) acc = false;
    else dst = mlp_y;
  }
  // rmsnorm_split's staged rows as gemm stages them (norm_project): never for exact weights, which gemm_presplit does
  // not take, nor rows the staging's 8-bit groups or planes do not divide, nor where gemm takes the float32 rows to
  // per-row INT8 (lin_i8_row_f32_takes: staged rows would reach that GEMM quantized twice, gemm_presplit's repack)
  const bool up_presplit = fused && !up.round.f32 && !up.round.b16 &&
                           Lx % (up.packed() && up.q8_inputs() ? 32 : 64) == 0 && !lin_i8_row_f32_takes(up, Lx, R, L);
  if (up_presplit) {
    rmsnorm_split(rv.b.latent_out, Lx, f.latent_norm.w, f.latent_norm.offset, f.latent_norm.eps, R, Lx, L,
                  up.q8_inputs());
    gemm_presplit(up, H, Lx, dst, H, R, acc, L);
  } else {
    rmsnorm(rv.b.latent_out, Lx, f.latent_norm.w, f.latent_norm.offset, f.latent_norm.eps, rv.b.latent_in, Lx, R, Lx,
            st);
    gemm(rv.b.latent_in, Lx, up, H, Lx, dst, H, R, acc, L);
  }
  if (mlp_y && !mlp_into_x) add_rows(residual, H, mlp_y, H, H, R, st);
}

}  // namespace

void moe_layer(const Pass& ps, const MoeBlock& f, bool fused) { MoeRun{ps, f, fused}.run(); }

bool moe_route_ahead(const Pass& ps, const MoeBlock& f, bool fused) {
  MoeRun ahead{ps, f, fused};
  if (!ahead.routes_ahead()) return false;
  if (!ps.v.b.side) throw std::logic_error("cuda: an MoE block routed from side rows the pass has not");
  ahead.route_experts(ps.v.b.side);
  if (ahead.overlaps_split()) ahead.start_split();
  ps.s->m->routed_ahead.fetch_add(1, std::memory_order_relaxed);
  return true;
}

}  // namespace flyx::cuda
