// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CUDA prefill workspace layout: single source of truth for buffer offsets, aliasing, sizing, and step floors.
//
// Plain C++ (no CUDA headers) so both the CUDA runtime (state.cpp / pass_hooks.cpp) and pure-CPU unit tests
// exercise the exact same layout engine. Every prefill sizing query (carve_prefill_workspace dry mode,
// prefill_max_workspace_bytes, prefill_workspace_minimum, step_preflight) and every live pointer bind
// (carve_prefill_workspace with base != nullptr) compute through layout_prefill_workspace(), guaranteeing
// byte-for-byte identity between measured budgets and carved pointers.
#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "backends/cuda/runtime/checked_size.h"
#include "core/interfaces/op_sizing.h"
#include "flyx/backend_abi.h"

namespace flyx::cuda {

namespace ws_sizing = flyx::interfaces::op_sizing;

// Class 1 (paged per-layer workspace): op-specific temporary workspace views over one fixed-VA or arena slice.
enum class WorkspaceOpKind : uint8_t { generic = 0, embed, rel_attn, moe, res_mix, head, tap, drafter_context };

constexpr size_t kNoWorkspaceOffset = std::numeric_limits<size_t>::max();

struct BufferSpan {
  size_t offset = kNoWorkspaceOffset;
  size_t bytes = 0;

  constexpr bool valid() const { return offset != kNoWorkspaceOffset; }
  constexpr bool empty() const { return !valid() || bytes == 0; }
  constexpr size_t end() const { return valid() ? offset + bytes : 0; }

  // Convert span offset to a typed pointer from `base`. When `base == nullptr` (dry layout probing with a
  // RowBufs* output), anchors offsets at kBufferAlignBytes (256) so valid spans remain non-null and 256-aligned.
  template <class T>
  T* ptr(void* base) const {
    if (!valid()) return nullptr;
    if (base) return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + offset);
    return reinterpret_cast<T*>(uintptr_t(ws_sizing::kBufferAlignBytes) + offset);
  }
};

// Monotonic 256-byte aligned layout cursor with sub-span helpers for aliased union regions.
struct WorkspaceCursor {
  size_t at = 0;

  static constexpr size_t align256(size_t bytes) {
    return size_t(ws_sizing::align_up(uint64_t(bytes), ws_sizing::kBufferAlignBytes));
  }

  static constexpr size_t align_f(size_t floats) {
    return size_t(ws_sizing::align_up(uint64_t(floats), ws_sizing::kFloatAlignElems));
  }

  BufferSpan take_bytes(size_t bytes) {
    if (bytes == 0) return {};
    const size_t pos = at;
    at += align256(bytes);
    return {pos, bytes};
  }

  BufferSpan take_floats(size_t count) { return take_bytes(count * sizeof(float)); }

  static constexpr BufferSpan at_offset(BufferSpan base, size_t rel_bytes, size_t bytes) {
    if (!base.valid()) return {};
    return {base.offset + rel_bytes, bytes};
  }

  static constexpr BufferSpan at_nonzero(BufferSpan base, size_t rel_bytes, size_t bytes) {
    if (!base.valid() || bytes == 0) return {};
    return {base.offset + rel_bytes, bytes};
  }
};

// Rows used for GEMM input staging (and decode-once staging crossover) by op kind.
constexpr int prefill_scratch_rows(WorkspaceOpKind kind, int R, bool mtp, int hc_streams) {
  if ((kind == WorkspaceOpKind::drafter_context || kind == WorkspaceOpKind::generic) && mtp && hc_streams > 0)
    return std::max(R, hc_streams);
  return R;
}

// Effective MoE rows carved into workspace (wide compact MoE slices at kMoePrefillSliceRows unless MXFP4).
constexpr int prefill_moe_rows(WorkspaceOpKind kind, int R, bool moe_mxfp4) {
  if (kind == WorkspaceOpKind::moe && !moe_mxfp4 && R > ws_sizing::kMoePrefillSliceRows)
    return ws_sizing::kMoePrefillSliceRows;
  return R;
}

// ---- MoE stage buffer layout (shared by prefill workspace & decode rounds) ----------------------

struct MoeStageSpec {
  int hidden = 0;
  int moe_inter = 0;
  int moe_topk = 0;
  bool moe_mxfp4 = false;
  bool moe_pass = false;
  bool moe_nvfp4 = false;
  bool moe_bf16 = false;
  bool stage_whole_pass = false;  // true if any MoeBlock stages a whole chunk in bf16 (stage_pass_block)
  bool nvfp4_pass_bf16 = false;   // true if prompt pass stages NVFP4 expert inputs as whole-pass bf16
  bool nvfp4_pass_a4 = false;     // true if prompt pass stages NVFP4 expert inputs as two-term FP4 planes (sm_120a)
  size_t moe_mmq_inputs = 0;      // largest staged input elements per token among eligible MMQ expert projections
};

struct MoeStageLayout {
  size_t elems = 0;
  size_t q8_elems = 0;
  size_t q8_d_at = 0;
  size_t q8_s_at = 0;
  size_t bytes = 0;
  int chunk_rows = 0;
  bool a4 = false;
  bool bf16 = true;
};

inline int moe_stage_chunk_rows(bool moe_mxfp4, bool moe_pass, int R) {
  return (moe_mxfp4 || moe_pass) ? R : std::min(R, ws_sizing::kMoeDefaultChunkRows);
}

inline MoeStageLayout compute_moe_stage_layout(const MoeStageSpec& s, int R, bool prefill) {
  MoeStageLayout st;
  if (R <= 0) return st;
  const size_t H = size_t(s.hidden), I = size_t(s.moe_inter), K = size_t(s.moe_topk);
  st.chunk_rows = moe_stage_chunk_rows(s.moe_mxfp4, s.moe_pass, R);
  const size_t chunk = size_t(st.chunk_rows);
  const size_t wide = s.stage_whole_pass ? chunk : std::min(chunk, size_t(ws_sizing::kMoeDefaultChunkRows));
  st.elems = std::max(wide * H, wide * K * I);
  size_t a4_bytes = 0;
  if (prefill && s.moe_nvfp4 && R > FLYX_MAX_ROWS) {
    if (s.nvfp4_pass_bf16) {
      st.elems = std::max({st.elems, size_t(R) * H, size_t(R) * K * I});
    } else if (s.nvfp4_pass_a4) {
      a4_bytes = size_t(std::max(ws_sizing::moe_a4_stage_bytes(R, int(H)),
                                 ws_sizing::moe_a4_stage_bytes(R * s.moe_topk, int(I))));
    }
  }
  st.q8_elems = std::max({st.elems, chunk * H, chunk * K * I,
                          prefill ? size_mul(size_t(R), s.moe_mmq_inputs) : size_t(0)});
  const size_t q8_a = WorkspaceCursor::align256(st.q8_elems);
  const size_t q8_d = WorkspaceCursor::align256((st.q8_elems + 31) / 32 * sizeof(float));
  const size_t q8_s = WorkspaceCursor::align256((st.q8_elems + 15) / 16 * sizeof(float));
  st.q8_d_at = q8_a;
  st.q8_s_at = q8_a + q8_d;
  st.bf16 = !s.moe_mxfp4 || s.moe_nvfp4 || s.moe_bf16;
  st.bytes = std::max({st.bf16 ? st.elems * sizeof(uint16_t) : size_t(0), q8_a + q8_d + q8_s, a4_bytes});
  st.a4 = a4_bytes > 0;
  return st;
}

// ---- Prefill workspace specification & single layout engine -------------------------------------

struct PrefillWorkspaceSpec {
  // Model-level row needs (mirrors RowNeeds + flyx_bmodel::hidden).
  int hidden = 0;
  int k_max = 0;
  int target_k_max = 0;
  int proj = 0, act = 0, gdn_o = 0, q = 0;
  int attn_state = 0, split_state = 0;
  int lora = 0, lora_part = 0;
  bool lora_moe = false;
  int cx = 0, ckv = 0;
  bool mtp = false, glu = false, target_glu = false, q8 = false, f32_rows = false;
  bool has_feats = false;
  int ple_embed = 0, ple_input = 0, ple_heads = 0;
  int hc_streams = 0, index_proj = 0, index_keep = 0;
  int max_bank = 0, max_loop_rank = 0;
  int rel_q = 0, max_rel_extent = 0, sink = 0, kv_dim = 0, kv_dyn = 0;
  int moe_experts = 0, moe_topk = 0, moe_inter = 0;
  int moe_latent = 0;  // the widest latent MoE's latent (RowNeeds::latent; 0: none): its latent_in and latent_out rows

  // MoE stage & task room inputs.
  MoeStageSpec moe_stage{};
  // Exact MoE task room for prefill_moe_rows(kind, rows, moe_stage.moe_mxfp4).
  // When 0, defaults to op_sizing::moe_task_room_bound(mr * moe_topk, moe_experts).
  size_t moe_task_room = 0;

  // Per-pass precomputed state & staging inputs.
  size_t part_floats = 0;               // prefill attention partials (prefill_part_floats)
  size_t gdn_pre_floats = 0;            // max GDN prefill chunk scratch floats across GDN states
  // A gated delta product's (a GDN state with updates > 1) part of slot a: its pseudo set and those rows' outputs
  // (RowBufs::gdp_pseudo, gdp_out), and the token set a fusion=0 pass spreads into them (RowBufs::pre, at slot a's
  // start; 0 where no pass spreads: fused, or no chunked prefill), which puts them after it.
  size_t gdp_pseudo_floats = 0, gdp_out_floats = 0, gdp_token_floats = 0;
  size_t decode_once_codes_bytes = 0;   // conditional decode-once weight codes staging
  size_t decode_once_scales_bytes = 0;  // conditional decode-once weight scales staging
  int dflash_stage_taps = 0;            // DFlash2/DSpine tap count for drafter_context staging
  int dflash_target_hidden = 0;         // DFlash2/DSpine target hidden width for drafter_context staging

  // Op selector.
  int rows = 0;
  WorkspaceOpKind kind = WorkspaceOpKind::generic;
  bool is_global = true;
  bool has_loop = false;
  int op_moe_experts = 0;
};

struct PrefillWorkspaceLayout {
  size_t total_bytes = 0;

  // GEMM scratch and optional decode-once weight staging.
  int scratch_rows = 0;
  int scratch_k_max = 0;
  BufferSpan scratch{};
  BufferSpan w_stage_q8{};
  BufferSpan w_stage_scale{};

  // Core op buffers.
  BufferSpan h{};
  BufferSpan proj{};
  BufferSpan act{};
  BufferSpan gdn_o{};
  BufferSpan qbuf{};
  BufferSpan part{};
  size_t part_cap_floats = 0;
  BufferSpan attn_state{};
  BufferSpan split_state{};

  // LoRA buffers.
  BufferSpan lora{};
  BufferSpan lora_part{};

  // Loop / RelAttn / ShortConv buffers.
  BufferSpan loop_msg{};
  BufferSpan attn_in{};
  BufferSpan ctrl_cat{};
  BufferSpan ctrl_gf{};
  BufferSpan ctrl_gate{};
  BufferSpan ctrl_scratch{};
  BufferSpan rel_q{};
  BufferSpan sink{};
  BufferSpan kv_conv{};
  BufferSpan kv_dyn{};
  BufferSpan post_raw{};

  // MoE buffers.
  BufferSpan moe_idx{};
  BufferSpan lora_ids{};
  BufferSpan moe_w{};
  BufferSpan moe_gu{};
  BufferSpan moe_act{};
  BufferSpan moe_pairs{};
  BufferSpan moe_tasks{};
  BufferSpan moe_n_tasks{};
  BufferSpan moe_stage_buf{};
  MoeStageLayout moe_stage{};
  int moe_group_rows = 0;
  // A latent MoE's latent_down rows and routed sum (generic kind alone; kept beside moe_w, outside the overlay: the
  // MLP beside the experts runs on the slots between them).
  BufferSpan latent_in{};
  BufferSpan latent_out{};

  // Drafter context / MTP / HC / PLE / QSA buffers.
  BufferSpan cx{};
  BufferSpan ckv{};
  BufferSpan tap_stage{};
  BufferSpan index_proj{};
  BufferSpan index_selected{};
  BufferSpan mcat{};
  BufferSpan mhn{};
  BufferSpan mx{};
  BufferSpan ple_embed{};
  BufferSpan ple_input{};
  BufferSpan hc_norm{};

  // A gated delta product's pseudo set and outputs, in slot a (PrefillWorkspaceSpec::gdp_pseudo_floats).
  BufferSpan gdp_pseudo{};
  BufferSpan gdp_out{};

  // Binding flags preserving carried RowBufs fields while clearing op-owned optional pointers cleanly.
  bool bind_gdn_pre = false;
  bool bind_part_cap = false;
  bool bind_moe_stage = false;
  bool gdn_qbuf_fallback_h = false;
  bool bind_kv_dyn_clear = false;
  bool bind_lora_ids_clear = false;
  bool bind_tap_stage_clear = false;
  bool bind_cx_ckv_clear = false;
  bool moe_overlay_used = false;
  bool reuse_lm_dead_used = false;

  // Highest byte offset reached across every valid buffer span in this layout.
  size_t max_span_end() const {
    size_t hi = 0;
    auto bump = [&](const BufferSpan& s) {
      if (s.valid()) hi = std::max(hi, s.end());
    };
    bump(scratch);
    bump(w_stage_q8);
    bump(w_stage_scale);
    bump(h);
    bump(proj);
    bump(act);
    bump(gdn_o);
    bump(qbuf);
    bump(part);
    bump(attn_state);
    bump(split_state);
    bump(lora);
    bump(lora_part);
    bump(loop_msg);
    bump(attn_in);
    bump(ctrl_cat);
    bump(ctrl_gf);
    bump(ctrl_gate);
    bump(ctrl_scratch);
    bump(rel_q);
    bump(sink);
    bump(kv_conv);
    bump(kv_dyn);
    bump(post_raw);
    bump(moe_idx);
    bump(lora_ids);
    bump(moe_w);
    bump(moe_gu);
    bump(moe_act);
    bump(moe_pairs);
    bump(moe_tasks);
    bump(moe_n_tasks);
    bump(moe_stage_buf);
    bump(latent_in);
    bump(latent_out);
    bump(cx);
    bump(ckv);
    bump(tap_stage);
    bump(index_proj);
    bump(index_selected);
    bump(mcat);
    bump(mhn);
    bump(mx);
    bump(ple_embed);
    bump(ple_input);
    bump(hc_norm);
    bump(gdp_pseudo);
    bump(gdp_out);
    return hi;
  }
};

namespace detail {

struct LoopCtrlFloats {
  size_t cat = 0;
  size_t gf = 0;
  size_t gate = 0;
  size_t scratch = 0;
  size_t total() const { return cat + gf + gate + scratch; }
};

inline LoopCtrlFloats compute_loop_ctrl_floats(int R, int H, int max_loop_rank, bool has_loop) {
  LoopCtrlFloats c;
  if (!has_loop || max_loop_rank <= 0 || R <= 0) return c;
  c.cat = WorkspaceCursor::align_f(size_t(R) * 2 * size_t(H));
  c.gf = c.cat;
  c.gate = WorkspaceCursor::align_f(size_t(R) * size_t(max_loop_rank));
  c.scratch = WorkspaceCursor::align_f(
      size_t(ws_sizing::kLoopControlGates) * size_t(std::min(R, FLYX_MAX_ROWS)) *
      size_t(ws_sizing::loop_control_row_floats(max_loop_rank)));
  return c;
}

struct MoeExecLayout {
  size_t gu_bytes = 0;
  size_t act_bytes = 0;
  size_t pairs_bytes = 0;
  size_t tasks_bytes = 0;
  size_t ntasks_bytes = 0;
  size_t stage_bytes = 0;
  MoeStageLayout stage{};
  size_t total_bytes = 0;
};

inline MoeExecLayout compute_moe_exec_layout(const PrefillWorkspaceSpec& spec, int mr) {
  MoeExecLayout e;
  const size_t pairs = size_t(mr) * size_t(spec.moe_topk);
  const size_t gu_or_down = std::max(size_t(2) * size_t(spec.moe_inter), size_t(spec.hidden));
  const size_t task_room = spec.moe_task_room > 0
                               ? spec.moe_task_room
                               : size_t(ws_sizing::moe_task_room_bound(int(pairs), spec.moe_experts));
  e.gu_bytes = WorkspaceCursor::align256(pairs * gu_or_down * sizeof(float));
  e.act_bytes = WorkspaceCursor::align256(pairs * size_t(spec.moe_inter) * sizeof(float));
  e.pairs_bytes = WorkspaceCursor::align256(pairs * sizeof(int));
  e.tasks_bytes = WorkspaceCursor::align256(task_room * size_t(ws_sizing::kMoeTaskBytes));
  e.ntasks_bytes = WorkspaceCursor::align256(size_t(ws_sizing::kMoeTaskClasses) * sizeof(int));
  e.stage = compute_moe_stage_layout(spec.moe_stage, mr, /*prefill=*/true);
  e.stage_bytes = WorkspaceCursor::align256(e.stage.bytes);
  e.total_bytes = e.gu_bytes + e.act_bytes + e.pairs_bytes + e.tasks_bytes + e.ntasks_bytes + e.stage_bytes;
  return e;
}

inline void place_moe_exec_in_union(BufferSpan base, const MoeExecLayout& e, int mr, bool nonzero_guard,
                                    PrefillWorkspaceLayout* out) {
  auto sub = [&](size_t rel, size_t bytes) {
    return nonzero_guard ? WorkspaceCursor::at_nonzero(base, rel, bytes)
                         : WorkspaceCursor::at_offset(base, rel, bytes);
  };
  size_t rel = 0;
  out->moe_gu = sub(rel, e.gu_bytes);
  rel += e.gu_bytes;
  out->moe_act = sub(rel, e.act_bytes);
  rel += e.act_bytes;
  out->moe_pairs = sub(rel, e.pairs_bytes);
  rel += e.pairs_bytes;
  out->moe_tasks = sub(rel, e.tasks_bytes);
  rel += e.tasks_bytes;
  out->moe_n_tasks = sub(rel, e.ntasks_bytes);
  rel += e.ntasks_bytes;
  out->moe_stage_buf = sub(rel, e.stage.bytes);
  out->moe_stage = e.stage;
  out->moe_group_rows = mr;
  out->bind_moe_stage = true;
}

inline void place_loop_ctrl_in_union(BufferSpan base, const LoopCtrlFloats& c, PrefillWorkspaceLayout* out) {
  if (c.total() == 0 || !base.valid()) return;
  size_t rel = 0;
  out->ctrl_cat = WorkspaceCursor::at_offset(base, rel, c.cat * sizeof(float));
  rel += c.cat * sizeof(float);
  out->ctrl_gf = WorkspaceCursor::at_offset(base, rel, c.gf * sizeof(float));
  rel += c.gf * sizeof(float);
  out->ctrl_gate = WorkspaceCursor::at_offset(base, rel, c.gate * sizeof(float));
  rel += c.gate * sizeof(float);
  out->ctrl_scratch = WorkspaceCursor::at_offset(base, rel, c.scratch * sizeof(float));
}

}  // namespace detail

// Single layout function for every prefill workspace op kind.
// Computes exact 256-aligned byte offsets and total size; state.cpp binds live or dry pointers directly from this.
inline PrefillWorkspaceLayout layout_prefill_workspace(const PrefillWorkspaceSpec& spec) {
  PrefillWorkspaceLayout out;
  const int R = spec.rows;
  if (R <= 0 || spec.kind == WorkspaceOpKind::embed) return out;

  const int H = spec.hidden;
  WorkspaceCursor cur;

  auto carve_scratch_k = [&](int s_rows, int k_max_op) {
    const int k_cap = spec.k_max > 0 ? ws_sizing::round_up_64(spec.k_max) : 0;
    const int km = std::max(64, std::min(k_cap, ws_sizing::round_up_64(k_max_op)));
    const size_t bytes = size_t(ws_sizing::gemm_scratch_bytes(
        s_rows, km, spec.q8, spec.f32_rows, spec.glu, spec.f32_rows, /*planes_staged=*/true));
    out.scratch_rows = s_rows;
    out.scratch_k_max = km;
    out.scratch = cur.take_bytes(bytes);
    if (s_rows > FLYX_MAX_ROWS && spec.decode_once_scales_bytes > 0) {  // codes may be none (in the blocks)
      out.w_stage_q8 = cur.take_bytes(spec.decode_once_codes_bytes);
      out.w_stage_scale = cur.take_bytes(spec.decode_once_scales_bytes);
    }
  };

  auto carve_lora = [&]() {
    if (spec.lora > 0) out.lora = cur.take_floats(size_t(R) * size_t(spec.lora));
    if (spec.lora_part > 0)
      out.lora_part = cur.take_floats(size_t(std::min(R, ws_sizing::kLoraEarlyRows)) * size_t(spec.lora_part));
  };

  // A latent MoE's latent_down rows and routed sum, live from latent_down to latent_up (op_sizing's moe_kept)
  auto carve_latent = [&]() {
    if (spec.moe_latent <= 0) return;
    out.latent_in = cur.take_floats(size_t(R) * size_t(spec.moe_latent));
    out.latent_out = cur.take_floats(size_t(R) * size_t(spec.moe_latent));
  };

  if (spec.kind == WorkspaceOpKind::res_mix || spec.kind == WorkspaceOpKind::tap) {
    out.h = cur.take_floats(size_t(R) * size_t(H));
    out.total_bytes = cur.at;
    return out;
  }

  if (spec.kind == WorkspaceOpKind::head) {
    carve_scratch_k(R, H);
    out.h = cur.take_floats(size_t(R) * size_t(H));
    carve_lora();
    out.total_bytes = cur.at;
    return out;
  }

  if (spec.kind == WorkspaceOpKind::rel_attn) {
    // 1. Fixed carry prefix shared between RelAttn and Moe inside the same layer visit.
    if (spec.has_loop && spec.max_loop_rank > 0) out.loop_msg = cur.take_floats(size_t(4) * size_t(R) * size_t(H));
    // 2. GEMM scratch at a fixed offset right after carry.
    const int op_k = spec.has_loop ? std::max({2 * H, spec.q, spec.k_max}) : std::max(H, spec.q);
    carve_scratch_k(R, op_k);
    // 3. Projections + attention output overlaid with loop-control scratch; dead loop_msg[0..3) reused when it fits.
    const size_t proj_f = WorkspaceCursor::align_f(size_t(R) * size_t(spec.proj));
    const size_t act_f = WorkspaceCursor::align_f(size_t(R) * size_t(spec.act));
    const size_t sk_f = WorkspaceCursor::align_f(size_t(R) * size_t(spec.sink));
    const size_t kc_f = WorkspaceCursor::align_f(size_t(R) * 2 * size_t(spec.kv_dim));
    const size_t kd_f =
        (spec.is_global && spec.kv_dyn > 0) ? WorkspaceCursor::align_f(size_t(R) * 2 * size_t(spec.kv_dyn)) : 0;
    const bool reuse_lm_dead = out.loop_msg.valid() && (act_f + sk_f + kc_f + kd_f <= size_t(3) * size_t(R) * size_t(H));
    out.reuse_lm_dead_used = reuse_lm_dead;
    const detail::LoopCtrlFloats ctrl = detail::compute_loop_ctrl_floats(R, H, spec.max_loop_rank, spec.has_loop);
    const BufferSpan r1 = cur.take_floats(std::max(reuse_lm_dead ? proj_f : (proj_f + act_f), ctrl.total()));
    if (r1.valid()) {
      out.proj = WorkspaceCursor::at_offset(r1, 0, std::min(r1.bytes, size_t(R) * size_t(spec.proj) * sizeof(float)));
      out.post_raw = WorkspaceCursor::at_offset(r1, 0, std::min(r1.bytes, size_t(R) * size_t(H) * sizeof(float)));
      out.act = reuse_lm_dead
                    ? WorkspaceCursor::at_offset(out.loop_msg, 0, size_t(R) * size_t(spec.act) * sizeof(float))
                    : WorkspaceCursor::at_offset(r1, proj_f * sizeof(float),
                                                 size_t(R) * size_t(spec.act) * sizeof(float));
      detail::place_loop_ctrl_in_union(r1, ctrl, &out);
    } else if (reuse_lm_dead) {
      out.act = WorkspaceCursor::at_offset(out.loop_msg, 0, size_t(R) * size_t(spec.act) * sizeof(float));
    }
    // 4. Queries (aliased with h, as Slot B).
    const size_t q_off = WorkspaceCursor::align_f(std::max(size_t(R) * size_t(spec.q), size_t(R) * size_t(H)));
    const BufferSpan qb = cur.take_floats(q_off);
    out.h = qb;
    out.qbuf = qb;
    // 5. Mixed inputs overlaid with post-QKV attention scratch (part, attn_state/split_state, rel_q).
    const size_t nq = (spec.is_global || spec.has_loop) ? 3 : 1;
    const size_t ai_f = WorkspaceCursor::align_f(nq * size_t(R) * size_t(H));
    const size_t part = spec.part_floats;
    const size_t part_span = WorkspaceCursor::align_f(part);
    const size_t split_st = 2 * size_t(std::min(R, FLYX_MAX_ROWS)) * size_t(spec.split_state);
    const size_t state_f = size_t(R) * size_t(spec.attn_state);
    const size_t state_span = WorkspaceCursor::align_f(std::max(split_st, state_f));
    const size_t rq_f = WorkspaceCursor::align_f(size_t(R) * size_t(spec.rel_q));
    const BufferSpan ai_union = cur.take_floats(std::max(ai_f, part_span + state_span + rq_f));
    out.attn_in = WorkspaceCursor::at_offset(ai_union, 0, ai_f * sizeof(float));
    out.part = WorkspaceCursor::at_offset(ai_union, 0, part * sizeof(float));
    out.part_cap_floats = part;
    out.bind_part_cap = true;
    if (spec.attn_state > 0)
      out.attn_state = WorkspaceCursor::at_offset(ai_union, part_span * sizeof(float), state_f * sizeof(float));
    if (spec.split_state > 0)
      out.split_state = WorkspaceCursor::at_offset(ai_union, part_span * sizeof(float), split_st * sizeof(float));
    out.rel_q = WorkspaceCursor::at_offset(ai_union, (part_span + state_span) * sizeof(float),
                                           size_t(R) * size_t(spec.rel_q) * sizeof(float));
    if (reuse_lm_dead) {
      out.sink = WorkspaceCursor::at_offset(out.loop_msg, act_f * sizeof(float),
                                            size_t(R) * size_t(spec.sink) * sizeof(float));
      out.kv_conv = WorkspaceCursor::at_offset(out.loop_msg, (act_f + sk_f) * sizeof(float),
                                               size_t(R) * 2 * size_t(spec.kv_dim) * sizeof(float));
      if (spec.is_global && spec.kv_dyn > 0)
        out.kv_dyn = WorkspaceCursor::at_offset(out.loop_msg, (act_f + sk_f + kc_f) * sizeof(float),
                                                size_t(R) * 2 * size_t(spec.kv_dyn) * sizeof(float));
    } else {
      out.sink = cur.take_floats(size_t(R) * size_t(spec.sink));
      out.kv_conv = cur.take_floats(size_t(R) * 2 * size_t(spec.kv_dim));
      if (spec.is_global && spec.kv_dyn > 0) out.kv_dyn = cur.take_floats(size_t(R) * 2 * size_t(spec.kv_dyn));
    }
    out.bind_kv_dyn_clear = true;
    carve_lora();
    out.total_bytes = cur.at;
    return out;
  }

  if (spec.kind == WorkspaceOpKind::moe) {
    // 1. Same carry prefix as rel_attn so loop_msg[3] stays at identical address across the layer visit.
    if (spec.has_loop && spec.max_loop_rank > 0) out.loop_msg = cur.take_floats(size_t(4) * size_t(R) * size_t(H));
    // 2. GEMM scratch at the exact same offset after carry.
    const int op_k = spec.has_loop ? std::max(2 * H, spec.k_max) : H;
    carve_scratch_k(R, op_k);
    // 3. MoE execution buffers overlaid with loop-control scratch.
    const int mr = prefill_moe_rows(WorkspaceOpKind::moe, R, spec.moe_stage.moe_mxfp4);
    const detail::LoopCtrlFloats ctrl = detail::compute_loop_ctrl_floats(R, H, spec.max_loop_rank, spec.has_loop);
    const detail::MoeExecLayout moe_exec = detail::compute_moe_exec_layout(spec, mr);
    const size_t ctrl_total_bytes = WorkspaceCursor::align256(ctrl.total() * sizeof(float));
    const BufferSpan moe_union = cur.take_bytes(std::max(moe_exec.total_bytes, ctrl_total_bytes));
    detail::place_moe_exec_in_union(moe_union, moe_exec, mr, /*nonzero_guard=*/false, &out);
    detail::place_loop_ctrl_in_union(moe_union, ctrl, &out);

    const int E = spec.op_moe_experts > 0 ? spec.op_moe_experts : spec.moe_experts;
    const size_t ai_f = WorkspaceCursor::align_f(size_t(R) * size_t(H));
    const size_t hp_f = WorkspaceCursor::align_f(size_t(R) * size_t(H));
    const size_t rproj_f = WorkspaceCursor::align_f(size_t(R) * size_t(E));
    const bool reuse_lm_dead = out.loop_msg.valid() && (ai_f + hp_f + rproj_f <= size_t(3) * size_t(R) * size_t(H));
    out.reuse_lm_dead_used = reuse_lm_dead;
    out.proj = reuse_lm_dead
                   ? WorkspaceCursor::at_offset(out.loop_msg, (ai_f + hp_f) * sizeof(float),
                                                size_t(R) * size_t(E) * sizeof(float))
                   : cur.take_floats(size_t(R) * size_t(E));
    out.moe_idx = cur.take_bytes(size_t(R) * size_t(spec.moe_topk) * sizeof(int));
    if (spec.lora_moe) out.lora_ids = cur.take_bytes(size_t(R) * size_t(spec.moe_topk) * sizeof(int));
    out.bind_lora_ids_clear = true;
    out.moe_w = cur.take_floats(size_t(R) * size_t(spec.moe_topk));
    out.attn_in = reuse_lm_dead
                      ? WorkspaceCursor::at_offset(out.loop_msg, 0, size_t(R) * size_t(H) * sizeof(float))
                      : cur.take_floats(size_t(R) * size_t(H));
    out.post_raw = out.attn_in;
    out.h = reuse_lm_dead
                ? WorkspaceCursor::at_offset(out.loop_msg, ai_f * sizeof(float), size_t(R) * size_t(H) * sizeof(float))
                : cur.take_floats(size_t(R) * size_t(H));
    carve_lora();
    out.total_bytes = cur.at;
    return out;
  }

  if (spec.kind == WorkspaceOpKind::drafter_context) {
    const int s_rows = prefill_scratch_rows(WorkspaceOpKind::drafter_context, R, spec.mtp, spec.hc_streams);
    carve_scratch_k(s_rows, spec.k_max);
    if (spec.cx > 0) out.cx = cur.take_floats(size_t(R) * size_t(spec.cx));
    out.act = out.cx;
    if (spec.ckv > 0) out.ckv = cur.take_floats(size_t(R) * size_t(spec.ckv));
    out.proj = out.ckv;
    out.h = cur.take_floats(size_t(R) * size_t(H));
    if (spec.dflash_stage_taps > 0 && spec.dflash_target_hidden > 0) {
      out.tap_stage = cur.take_floats(size_t(std::min(R, 256)) * size_t(spec.dflash_stage_taps) *
                                      size_t(spec.dflash_target_hidden));
    }
    out.bind_cx_ckv_clear = true;
    out.bind_tap_stage_clear = true;
    out.total_bytes = cur.at;
    return out;
  }

  // WorkspaceOpKind::generic (all other blocks and non-manifest models).
  const int s_rows = prefill_scratch_rows(WorkspaceOpKind::generic, R, spec.mtp, spec.hc_streams);
  const bool ctrl_in_gu = spec.max_bank > 0 && spec.max_loop_rank > 0;
  const bool moe_overlay = spec.moe_experts > 0 && spec.rel_q == 0 && !ctrl_in_gu;
  out.moe_overlay_used = moe_overlay;
  if (ctrl_in_gu) out.loop_msg = cur.take_floats(size_t(4) * size_t(R) * size_t(H));
  carve_scratch_k(s_rows, spec.k_max);
  if (spec.index_proj > 0 && !moe_overlay) out.index_proj = cur.take_floats(size_t(R) * size_t(spec.index_proj));
  if (spec.index_keep > 0 && !moe_overlay)
    out.index_selected = cur.take_bytes(size_t(R) * size_t(spec.index_keep) * sizeof(int));
  carve_lora();

  const size_t part = spec.part_floats;
  if (spec.max_bank > 0) {
    out.attn_in = cur.take_floats(size_t(3) * size_t(R) * size_t(H));
    if (spec.max_loop_rank > 0) {
      if (!(spec.moe_experts > 0)) out.ctrl_cat = cur.take_floats(size_t(R) * 2 * size_t(H));
      out.ctrl_gate = cur.take_floats(size_t(R) * size_t(spec.max_loop_rank));
      if (!(spec.moe_experts > 0)) out.ctrl_gf = cur.take_floats(size_t(R) * 2 * size_t(H));
      out.ctrl_scratch = cur.take_floats(size_t(ws_sizing::kLoopControlGates) * size_t(std::min(R, FLYX_MAX_ROWS)) *
                                         size_t(ws_sizing::loop_control_row_floats(spec.max_loop_rank)));
    }
  }
  const bool attn_in_moe_act = spec.moe_experts > 0;
  if (spec.rel_q > 0 && !attn_in_moe_act) {
    out.rel_q = cur.take_floats(size_t(R) * size_t(spec.rel_q));
    out.sink = cur.take_floats(size_t(R) * size_t(spec.sink));
    out.kv_conv = cur.take_floats(size_t(R) * 2 * size_t(spec.kv_dim));
    if (spec.kv_dyn > 0) out.kv_dyn = cur.take_floats(size_t(R) * 2 * size_t(spec.kv_dyn));
    out.bind_kv_dyn_clear = true;
  }
  if (spec.rel_q > 0 || spec.moe_experts > 0) out.post_raw = cur.take_floats(size_t(R) * size_t(H));

  // Slot a's GDN term: the prefill set (RowBufs::pre) at its start, a gated delta product's pseudo set and outputs at
  // gdp_at (after the token set where a fusion=0 pass spreads from one).
  const size_t gdp_at = spec.gdp_token_floats > 0 ? WorkspaceCursor::align_f(spec.gdp_token_floats) : 0;
  const size_t gdp_floats = spec.gdp_pseudo_floats + spec.gdp_out_floats;
  const size_t pre_floats = std::max(spec.gdn_pre_floats, gdp_floats > 0 ? gdp_at + gdp_floats : size_t(0));
  auto place_gdp = [&](BufferSpan base_a) {
    out.gdp_pseudo =
        WorkspaceCursor::at_nonzero(base_a, gdp_at * sizeof(float), spec.gdp_pseudo_floats * sizeof(float));
    out.gdp_out = WorkspaceCursor::at_nonzero(base_a, (gdp_at + spec.gdp_pseudo_floats) * sizeof(float),
                                              spec.gdp_out_floats * sizeof(float));
  };
  const int mcat_rows = spec.hc_streams > 0 ? std::max(R, spec.hc_streams) : R;
  size_t slot_p = size_t(R) * size_t(spec.proj);
  if (spec.mtp) slot_p = std::max(slot_p, WorkspaceCursor::align_f(size_t(mcat_rows) * 2 * size_t(H)) + size_t(R) * size_t(H));
  if (spec.has_feats) slot_p = std::max(slot_p, size_t(R) * size_t(spec.ckv));
  size_t hc_a_floats = size_t(R) * size_t(spec.act);
  if (spec.mtp) hc_a_floats = std::max(hc_a_floats, size_t(R) * size_t(H));
  if (spec.has_feats) hc_a_floats = std::max(hc_a_floats, size_t(R) * size_t(spec.cx));
  if (spec.ple_heads > 0)
    hc_a_floats = std::max({hc_a_floats, size_t(R) * size_t(spec.ple_embed), size_t(R) * size_t(spec.ple_input)});
  const size_t slot_a = std::max(hc_a_floats, pre_floats);
  const size_t q_off = WorkspaceCursor::align_f(size_t(R) * size_t(spec.q));
  const size_t part_span = WorkspaceCursor::align_f(part);
  const size_t split_st = 2 * size_t(std::min(R, FLYX_MAX_ROWS)) * size_t(spec.split_state);
  const bool separate_state = spec.max_rel_extent > 0 && spec.attn_state > 0;
  const size_t state_floats = size_t(R) * size_t(spec.attn_state);
  const size_t attn_aux =
      separate_state ? part_span + std::max(split_st, state_floats) : std::max(state_floats, part_span + split_st);
  const size_t hc_norm_floats = size_t(R) * size_t(spec.hc_streams) * size_t(H);
  const size_t h_span = WorkspaceCursor::align_f(size_t(R) * size_t(H));
  const size_t slot_b_non_h = std::max(size_t(R) * size_t(spec.gdn_o), q_off + attn_aux);
  const size_t slot_b =
      std::max({size_t(R) * size_t(H), slot_b_non_h, hc_norm_floats ? h_span + hc_norm_floats : size_t(0)});

  if (moe_overlay) {
    out.h = cur.take_floats(size_t(R) * size_t(H));
    out.moe_idx = cur.take_bytes(size_t(R) * size_t(spec.moe_topk) * sizeof(int));
    if (spec.lora_moe) out.lora_ids = cur.take_bytes(size_t(R) * size_t(spec.moe_topk) * sizeof(int));
    out.bind_lora_ids_clear = true;
    out.moe_w = cur.take_floats(size_t(R) * size_t(spec.moe_topk));
    carve_latent();

    // Branch A: MoE execution buffers, 256-aligned from overlay base.
    const detail::MoeExecLayout moe_exec = detail::compute_moe_exec_layout(spec, R);
    // Branch B: slots p, a, and b without h (index_proj and index_selected in a after R * act; hc_norm overlaid
    // after non-GDN a).
    const size_t p_bytes = WorkspaceCursor::align256(slot_p * sizeof(float));
    const size_t act_only_bytes = WorkspaceCursor::align256(size_t(R) * size_t(spec.act) * sizeof(float));
    const size_t index_proj_bytes = WorkspaceCursor::align256(size_t(R) * size_t(spec.index_proj) * sizeof(float));
    const size_t index_selected_bytes = WorkspaceCursor::align256(size_t(R) * size_t(spec.index_keep) * sizeof(int));
    const size_t index_bytes = index_proj_bytes + index_selected_bytes;
    const size_t a_bytes = std::max(WorkspaceCursor::align256(slot_a * sizeof(float)),
                                    index_bytes ? act_only_bytes + index_bytes : size_t(0));
    const size_t b_bytes = WorkspaceCursor::align256(slot_b_non_h * sizeof(float));
    const size_t hc_a_bytes = WorkspaceCursor::align256(hc_a_floats * sizeof(float));
    const size_t hc_norm_bytes = WorkspaceCursor::align256(hc_norm_floats * sizeof(float));
    const size_t non_moe_bytes =
        p_bytes + std::max(a_bytes + b_bytes, hc_norm_bytes ? hc_a_bytes + hc_norm_bytes : size_t(0));
    const BufferSpan overlay = cur.take_bytes(std::max(moe_exec.total_bytes, non_moe_bytes));

    detail::place_moe_exec_in_union(overlay, moe_exec, R, /*nonzero_guard=*/true, &out);

    const BufferSpan base_p = WorkspaceCursor::at_nonzero(overlay, 0, p_bytes);
    const BufferSpan base_a = WorkspaceCursor::at_nonzero(overlay, p_bytes, a_bytes);
    const BufferSpan base_b = WorkspaceCursor::at_nonzero(overlay, p_bytes + a_bytes, b_bytes);
    out.proj = base_p;
    if (spec.mtp) {
      out.mcat = base_p;
      out.mhn = WorkspaceCursor::at_offset(
          base_p, WorkspaceCursor::align_f(size_t(mcat_rows) * 2 * size_t(H)) * sizeof(float),
          size_t(R) * size_t(H) * sizeof(float));
    }
    if (spec.has_feats) out.ckv = base_p;
    out.act = base_a;
    if (spec.index_proj > 0)
      out.index_proj = WorkspaceCursor::at_nonzero(overlay, p_bytes + act_only_bytes, index_proj_bytes);
    if (spec.index_keep > 0)
      out.index_selected =
          WorkspaceCursor::at_nonzero(overlay, p_bytes + act_only_bytes + index_proj_bytes, index_selected_bytes);
    out.bind_gdn_pre = true;
    place_gdp(base_a);
    if (spec.mtp) out.mx = base_a;
    if (spec.has_feats) out.cx = base_a;
    if (spec.ple_heads > 0) out.ple_embed = out.ple_input = base_a;
    if (spec.hc_streams > 0)
      out.hc_norm = WorkspaceCursor::at_nonzero(overlay, p_bytes + hc_a_bytes, hc_norm_bytes);
    if (base_b.valid()) {
      out.gdn_o = base_b;
      out.qbuf = base_b;
      out.part = WorkspaceCursor::at_offset(base_b, q_off * sizeof(float), part * sizeof(float));
      if (spec.attn_state > 0) {
        const size_t st_off = separate_state ? (q_off + part_span) : q_off;
        out.attn_state = WorkspaceCursor::at_offset(base_b, st_off * sizeof(float), state_floats * sizeof(float));
      }
      if (spec.split_state > 0) {
        out.split_state =
            WorkspaceCursor::at_offset(base_b, (q_off + part_span) * sizeof(float), split_st * sizeof(float));
      }
    } else {
      out.gdn_qbuf_fallback_h = true;
    }
    out.part_cap_floats = part;
    out.bind_part_cap = true;
    out.total_bytes = cur.at;
    return out;
  }

  if (spec.moe_experts > 0) {
    out.moe_idx = cur.take_bytes(size_t(R) * size_t(spec.moe_topk) * sizeof(int));
    if (spec.lora_moe) out.lora_ids = cur.take_bytes(size_t(R) * size_t(spec.moe_topk) * sizeof(int));
    out.bind_lora_ids_clear = true;
    out.moe_w = cur.take_floats(size_t(R) * size_t(spec.moe_topk));
    carve_latent();

    const size_t gu_or_down = std::max(size_t(2) * size_t(spec.moe_inter), size_t(H));
    const size_t gu_floats = size_t(R) * size_t(spec.moe_topk) * gu_or_down;
    const size_t ctrl_rows = WorkspaceCursor::align_f(size_t(R) * 2 * size_t(H));
    const BufferSpan gu = cur.take_floats(std::max(gu_floats, ctrl_in_gu ? 2 * ctrl_rows : size_t(0)));
    out.moe_gu = gu;
    if (ctrl_in_gu) {
      out.ctrl_cat = WorkspaceCursor::at_offset(gu, 0, ctrl_rows * sizeof(float));
      out.ctrl_gf = WorkspaceCursor::at_offset(gu, ctrl_rows * sizeof(float), ctrl_rows * sizeof(float));
    }

    const size_t act_floats = size_t(R) * size_t(spec.moe_topk) * size_t(spec.moe_inter);
    const size_t rel_q_floats = WorkspaceCursor::align_f(size_t(R) * size_t(spec.rel_q));
    const size_t sink_floats = WorkspaceCursor::align_f(size_t(R) * size_t(spec.sink));
    const size_t kv_conv_floats = WorkspaceCursor::align_f(size_t(R) * 2 * size_t(spec.kv_dim));
    const size_t kv_dyn_floats = WorkspaceCursor::align_f(size_t(R) * 2 * size_t(spec.kv_dyn));
    const size_t attn_floats =
        (attn_in_moe_act && spec.rel_q > 0) ? (rel_q_floats + sink_floats + kv_conv_floats + kv_dyn_floats) : 0;
    const BufferSpan act_buf = cur.take_floats(std::max(act_floats, attn_floats));
    out.moe_act = act_buf;
    if (attn_floats > 0) {
      out.rel_q = WorkspaceCursor::at_offset(act_buf, 0, rel_q_floats * sizeof(float));
      out.sink = WorkspaceCursor::at_offset(act_buf, rel_q_floats * sizeof(float), sink_floats * sizeof(float));
      out.kv_conv = WorkspaceCursor::at_offset(act_buf, (rel_q_floats + sink_floats) * sizeof(float),
                                               kv_conv_floats * sizeof(float));
      if (spec.kv_dyn > 0)
        out.kv_dyn = WorkspaceCursor::at_offset(
            act_buf, (rel_q_floats + sink_floats + kv_conv_floats) * sizeof(float), kv_dyn_floats * sizeof(float));
    }

    const size_t pairs = size_t(R) * size_t(spec.moe_topk);
    const size_t task_room = spec.moe_task_room > 0
                                 ? spec.moe_task_room
                                 : size_t(ws_sizing::moe_task_room_bound(int(pairs), spec.moe_experts));
    out.moe_pairs = cur.take_bytes(pairs * sizeof(int));
    out.moe_tasks = cur.take_bytes(task_room * size_t(ws_sizing::kMoeTaskBytes));
    out.moe_n_tasks = cur.take_bytes(size_t(ws_sizing::kMoeTaskClasses) * sizeof(int));
    out.moe_stage = compute_moe_stage_layout(spec.moe_stage, R, /*prefill=*/true);
    out.moe_stage_buf = cur.take_bytes(out.moe_stage.bytes);
    out.moe_group_rows = R;
    out.bind_moe_stage = true;
  }

  const BufferSpan base_p = cur.take_floats(slot_p);
  const BufferSpan base_a = cur.take_floats(slot_a);
  const BufferSpan base_b = cur.take_floats(slot_b);
  out.proj = base_p;
  if (spec.mtp) {
    out.mcat = base_p;
    out.mhn = WorkspaceCursor::at_offset(
        base_p, WorkspaceCursor::align_f(size_t(mcat_rows) * 2 * size_t(H)) * sizeof(float),
        size_t(R) * size_t(H) * sizeof(float));
  }
  if (spec.has_feats) out.ckv = base_p;
  out.act = base_a;
  out.bind_gdn_pre = true;
  place_gdp(base_a);
  if (spec.mtp) out.mx = base_a;
  if (spec.has_feats) out.cx = base_a;
  if (spec.ple_heads > 0) out.ple_embed = out.ple_input = base_a;
  if (spec.hc_streams > 0)
    out.hc_norm = WorkspaceCursor::at_offset(base_b, h_span * sizeof(float), hc_norm_floats * sizeof(float));
  out.h = base_b;
  out.gdn_o = base_b;
  out.qbuf = base_b;
  out.part = WorkspaceCursor::at_offset(base_b, q_off * sizeof(float), part * sizeof(float));
  out.part_cap_floats = part;
  out.bind_part_cap = true;
  if (spec.attn_state > 0) {
    const size_t st_off = separate_state ? (q_off + part_span) : q_off;
    out.attn_state = WorkspaceCursor::at_offset(base_b, st_off * sizeof(float), state_floats * sizeof(float));
  }
  if (spec.split_state > 0) {
    out.split_state =
        WorkspaceCursor::at_offset(base_b, (q_off + part_span) * sizeof(float), split_st * sizeof(float));
  }
  out.total_bytes = cur.at;
  return out;
}

// ---- Unified step-floor policy (prefill_workspace_minimum) --------------------------------------

struct PrefillStepFloorPolicy {
  bool split_attention = false;
  bool load_q8 = false;
  int decode_once_from = INT_MAX;
  bool nvfp4_pass_bf16 = false;
  bool has_hc_expand_step = false;
  bool has_hc_collapse_step = false;
  bool has_paged_drafter_context = false;
  bool has_generic_drafter_context = false;
  // A gated delta product's fusion=0 passes spread from a token set (PrefillWorkspaceSpec::gdp_token_floats) that
  // the models' generic sizing, which quotes the fused pass, does not hold.
  bool gdp_token_set = false;
};

// Computes ABI 113 prefill_workspace_minimum bytes using caller-provided layout queries (each delegating to
// layout_prefill_workspace), guaranteeing exact byte-for-byte identity between step floors and carved layouts.
template <class LayerMaxFn, class GenericFn, class Head1Fn, class DrafterCtxFn>
inline uint64_t compute_prefill_workspace_minimum(int32_t rows, int32_t step_kind,
                                                  const PrefillStepFloorPolicy& policy, LayerMaxFn&& layer_max,
                                                  GenericFn&& generic_bytes, Head1Fn&& head1_bytes,
                                                  DrafterCtxFn&& drafter_ctx_bytes) {
  const bool decode_once = rows > FLYX_MAX_ROWS && rows >= policy.decode_once_from;
  const bool staging = policy.load_q8 || decode_once || policy.nvfp4_pass_bf16;
  if (!policy.split_attention && !staging && !policy.gdp_token_set) return 0;
  uint64_t floor_bytes = 0;
  const bool any = step_kind == -1;
  if (any || step_kind == FLYX_RES_STEP_LAYER) floor_bytes = layer_max();
  if ((any || step_kind == FLYX_RES_STEP_EMBED) && policy.has_hc_expand_step)
    floor_bytes = std::max<uint64_t>(floor_bytes, generic_bytes());
  if (any || step_kind == FLYX_RES_STEP_HEAD) {
    if (policy.has_hc_collapse_step) floor_bytes = std::max<uint64_t>(floor_bytes, generic_bytes());
    if (policy.load_q8) floor_bytes = std::max<uint64_t>(floor_bytes, head1_bytes());
  }
  if (staging && (any || step_kind == FLYX_RES_STEP_DRAFTER_CONTEXT) && policy.has_paged_drafter_context)
    floor_bytes = std::max<uint64_t>(floor_bytes, drafter_ctx_bytes());
  if ((any || step_kind == FLYX_RES_STEP_DRAFTER_CONTEXT) && policy.has_generic_drafter_context)
    floor_bytes = std::max<uint64_t>(floor_bytes, generic_bytes());
  return floor_bytes;
}

}  // namespace flyx::cuda
