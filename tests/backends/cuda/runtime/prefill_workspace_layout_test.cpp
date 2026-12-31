// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU exactness tests for backends/cuda/runtime/prefill_workspace_layout.h (single source of truth for CUDA
// prefill workspace carving, op sizing, and ABI 113 prefill_workspace_minimum step floors):
//   * Byte-for-byte identity between layout_prefill_workspace().total_bytes, carved pointer extents (base + end),
//     dry (base == nullptr, 256-anchored) vs live (base != nullptr) pointer offsets, and 256-byte alignment across
//     every WorkspaceOpKind (embed, res_mix, tap, head, rel_attn, moe, drafter_context, generic).
//   * Strict pairwise disjointness of all simultaneously live buffers (and exact aliasing invariants for overlay,
//     dead loop_msg[0..3*R*H) reuse, HC norm overlay, QSA index_proj and selections in slot a, PLE slot-a sharing).
//   * Byte-for-byte identity between core/interfaces/op_sizing.h manifest formulas (generic_workspace_bytes,
//     generic_workspace_parts, head_op_workspace_bytes, drafter_context_workspace_bytes) and
//     layout_prefill_workspace() across dense Qwen3/Muse, GDN Qwen3.5, NemoChonk's gated delta product (u = 3),
//     Qwen4Exp HC+QSA+PLE+MoE, Inkling-2 looped ShortConv+RelAttn+MoE, Gemma 4 hd=512, and gpt-oss MXFP4 MoE shapes
//     across small/medium/wide row counts.
//   * Byte-for-byte identity between compute_prefill_workspace_minimum() and layout_prefill_workspace() /
//     layer_max across split attention, load_q8, decode-once crossovers, NVFP4 whole-pass bf16 staging, a gated
//     delta product's fusion=0 token set, HC expand / collapse, and paged/generic drafter contexts.
#include "backends/cuda/runtime/prefill_workspace_layout.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "tests/common/check.h"

namespace {

using flyx::test::check;
namespace cuda = flyx::cuda;
namespace os = flyx::interfaces::op_sizing;
using cuda::BufferSpan;
using cuda::MoeStageSpec;
using cuda::PrefillStepFloorPolicy;
using cuda::PrefillWorkspaceLayout;
using cuda::PrefillWorkspaceSpec;
using cuda::WorkspaceCursor;
using cuda::WorkspaceOpKind;

struct Range {
  size_t lo = 0;
  size_t hi = 0;
  const char* name = "";
};

bool pairwise_disjoint(std::vector<Range> ranges, std::string* detail = nullptr) {
  std::erase_if(ranges, [](const Range& r) { return r.hi <= r.lo; });
  std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
    return a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi;
  });
  for (size_t i = 1; i < ranges.size(); ++i) {
    if (ranges[i].lo < ranges[i - 1].hi) {
      if (detail) {
        *detail = std::string(ranges[i - 1].name) + " [" + std::to_string(ranges[i - 1].lo) + "," +
                  std::to_string(ranges[i - 1].hi) + ") overlaps " + ranges[i].name + " [" +
                  std::to_string(ranges[i].lo) + "," + std::to_string(ranges[i].hi) + ")";
      }
      return false;
    }
  }
  return true;
}

Range to_range(const BufferSpan& s, const char* name) {
  if (!s.valid() || s.bytes == 0) return {0, 0, name};
  return {s.offset, s.end(), name};
}

// Check universal layout invariants: 256-byte alignment, max_span_end <= total_bytes, tight fit, and exact
// live-vs-dry pointer equivalence (live_ptr - base == dry_ptr - 256).
PrefillWorkspaceLayout verify_layout(const PrefillWorkspaceSpec& spec, const std::string& label,
                                     bool require_tight = true) {
  const PrefillWorkspaceLayout lay = cuda::layout_prefill_workspace(spec);
  check(lay.total_bytes % os::kBufferAlignBytes == 0, label + ": total_bytes is 256-byte aligned");
  const size_t hi = lay.max_span_end();
  check(hi <= lay.total_bytes, label + ": max_span_end (" + std::to_string(hi) + ") <= total_bytes (" +
                                   std::to_string(lay.total_bytes) + ")");
  if (spec.rows <= 0 || spec.kind == WorkspaceOpKind::embed) {
    check(lay.total_bytes == 0 && hi == 0, label + ": zero-sized op carves 0 bytes");
    return lay;
  }
  if (require_tight) {
    check(WorkspaceCursor::align256(hi) == lay.total_bytes,
          label + ": tight fit align256(max_span_end)=" + std::to_string(WorkspaceCursor::align256(hi)) +
              " == total_bytes=" + std::to_string(lay.total_bytes));
  }

  // Verify live vs dry pointer arithmetic across every valid span.
  alignas(256) uint8_t fake_storage[256] = {};
  void* const fake_base = static_cast<void*>(fake_storage);
  const uintptr_t live_base = reinterpret_cast<uintptr_t>(fake_base);
  auto check_span = [&](const BufferSpan& s, const char* name, bool require_align256 = true) {
    if (!s.valid()) {
      check(s.ptr<uint8_t>(fake_base) == nullptr && s.ptr<uint8_t>(nullptr) == nullptr,
            label + "." + name + ": invalid span yields nullptr");
      return;
    }
    if (require_align256) {
      check(s.offset % os::kBufferAlignBytes == 0, label + "." + name + ": 256-byte aligned offset");
    }
    const uintptr_t p_live = reinterpret_cast<uintptr_t>(s.ptr<uint8_t>(fake_base));
    const uintptr_t p_dry = reinterpret_cast<uintptr_t>(s.ptr<uint8_t>(nullptr));
    check(p_live - live_base == s.offset, label + "." + name + ": live pointer offset exact");
    check(p_dry - uintptr_t(os::kBufferAlignBytes) == s.offset, label + "." + name + ": dry pointer offset exact");
    check(s.end() <= lay.total_bytes, label + "." + name + ": carved end <= total_bytes");
  };

  check_span(lay.scratch, "scratch");
  check_span(lay.w_stage_q8, "w_stage_q8");
  check_span(lay.w_stage_scale, "w_stage_scale");
  check_span(lay.h, "h");
  check_span(lay.proj, "proj");
  check_span(lay.act, "act");
  check_span(lay.gdn_o, "gdn_o");
  check_span(lay.qbuf, "qbuf");
  check_span(lay.part, "part");
  check_span(lay.attn_state, "attn_state");
  check_span(lay.split_state, "split_state");
  check_span(lay.lora, "lora");
  check_span(lay.lora_part, "lora_part");
  check_span(lay.loop_msg, "loop_msg");
  check_span(lay.attn_in, "attn_in");
  check_span(lay.ctrl_cat, "ctrl_cat");
  check_span(lay.ctrl_gf, "ctrl_gf");
  check_span(lay.ctrl_gate, "ctrl_gate");
  check_span(lay.ctrl_scratch, "ctrl_scratch");
  check_span(lay.rel_q, "rel_q");
  check_span(lay.sink, "sink");
  check_span(lay.kv_conv, "kv_conv");
  check_span(lay.kv_dyn, "kv_dyn");
  check_span(lay.post_raw, "post_raw");
  check_span(lay.moe_idx, "moe_idx");
  check_span(lay.lora_ids, "lora_ids");
  check_span(lay.moe_w, "moe_w");
  check_span(lay.moe_gu, "moe_gu");
  check_span(lay.moe_act, "moe_act");
  check_span(lay.moe_pairs, "moe_pairs");
  check_span(lay.moe_tasks, "moe_tasks");
  check_span(lay.moe_n_tasks, "moe_n_tasks");
  check_span(lay.moe_stage_buf, "moe_stage_buf");
  check_span(lay.latent_in, "latent_in");
  check_span(lay.latent_out, "latent_out");
  check_span(lay.cx, "cx");
  check_span(lay.ckv, "ckv");
  check_span(lay.tap_stage, "tap_stage");
  check_span(lay.index_proj, "index_proj");
  check_span(lay.index_selected, "index_selected");
  check_span(lay.mcat, "mcat");
  check_span(lay.mhn, "mhn");
  check_span(lay.mx, "mx");
  check_span(lay.ple_embed, "ple_embed");
  check_span(lay.ple_input, "ple_input");
  check_span(lay.hc_norm, "hc_norm");
  check_span(lay.gdp_pseudo, "gdp_pseudo");
  check_span(lay.gdp_out, "gdp_out", false);  // right after the pseudo set: 8-byte aligned, as gdn_chunk's out
  return lay;
}

// Compute the manifest-side attention partial floats that op_sizing::generic_workspace_parts uses for prefill.
size_t manifest_prefill_part_floats(int rows, const os::GenericWorkspaceDims& d) {
  uint64_t part = os::attention_partial_floats(std::min(rows, FLYX_MAX_ROWS), d.n_heads, d.head_dim,
                                               os::detail::kPrefillAttentionSplits);
  if (d.qsa_n_heads > 0 && d.qsa_head_dim > 0) {
    part = std::max(part, os::attention_partial_floats(std::min(rows, FLYX_MAX_ROWS), d.qsa_n_heads, d.qsa_head_dim,
                                                       os::detail::kQsaDecodeSplits));
  }
  if (d.dsa_heads > 0)
    part = std::max(part, os::attention_partial_floats(std::min(rows, FLYX_MAX_ROWS), d.n_heads, d.head_dim,
                                                       os::detail::kQsaDecodeSplits));
  if (rows > FLYX_MAX_ROWS && d.has_global_attn && d.n_heads > 0 && d.head_dim > 0) {
    const uint64_t r = uint64_t(rows);
    const uint64_t split_rows_eff = std::max(7ull * std::min<uint64_t>(r, 736ull), 2ull * r);
    part = std::max(part, split_rows_eff * uint64_t(d.n_heads) * uint64_t(d.head_dim + 2));
  }
  return size_t(part);
}

// Build a matching CUDA PrefillWorkspaceSpec from a GenericWorkspaceDims so we can verify exact byte-for-byte
// equivalence between core/interfaces/op_sizing.h and backends/cuda/runtime/prefill_workspace_layout.h.
PrefillWorkspaceSpec spec_from_generic_dims(const os::GenericWorkspaceDims& d, int rows, WorkspaceOpKind kind,
                                            int stage_taps = 0, bool nvfp4_pass_bf16 = false) {
  PrefillWorkspaceSpec s;
  s.hidden = d.hidden;
  s.k_max = d.k_max > 0 ? os::round_up_64(d.k_max) : os::round_up_64(d.hidden);
  s.proj = d.proj;
  s.act = d.act;
  s.gdn_o = d.gdn_o;
  s.q = d.q;
  s.attn_state = d.n_heads * int(os::flash_state_floats(d.head_dim));
  s.split_state = d.n_heads * int(os::split_state_floats(d.head_dim));
  s.lora = d.lora;
  s.lora_part = d.lora_part;
  s.lora_moe = d.moe_lora;
  s.cx = d.cx;
  s.ckv = d.ckv;
  s.mtp = d.has_mtp;
  s.glu = d.need_glu;
  s.q8 = d.q8_parts;
  s.f32_rows = d.f32_rows;
  s.has_feats = d.has_feats;
  s.ple_embed = d.ple_embed;
  s.ple_input = d.ple_input;
  s.ple_heads = d.ple_embed > 0 ? 1 : 0;
  s.hc_streams = d.hc_streams;
  s.index_proj = os::index_rows(d);
  s.index_keep = d.index_keep;
  s.moe_experts = d.moe_experts;
  s.moe_topk = d.moe_topk;
  s.moe_inter = d.moe_inter;
  s.moe_pair = d.moe_pair;
  s.moe_latent = d.moe_latent;
  s.part_floats = manifest_prefill_part_floats(rows, d);
  const size_t gdn = os::gdn_prefill_floats(rows, d.gdn_nk, d.gdn_nv, d.gdn_dk, d.gdn_dv, d.gdn_updates);
  if (d.gdn_updates > 1) s.gdp_pseudo_floats = gdn;
  else s.gdn_pre_floats = gdn;
  s.dflash_stage_taps = stage_taps;
  s.dflash_target_hidden = stage_taps > 0 ? d.hidden : 0;
  s.rows = rows;
  s.kind = kind;
  s.is_global = d.has_global_attn;
  s.has_loop = false;
  s.op_moe_experts = d.moe_experts;

  // Map MoeStageFormats -> MoeStageSpec matching moe_stage_bytes.
  s.moe_stage.hidden = d.hidden;
  s.moe_stage.moe_inter = d.moe_inter;
  s.moe_stage.moe_topk = d.moe_topk;
  s.moe_stage.moe_mxfp4 = d.moe_stage.mxfp4_only;
  s.moe_stage.moe_nvfp4 = d.moe_stage.nvfp4;
  s.moe_stage.moe_bf16 = d.moe_stage.bf16_inputs;
  s.moe_stage.moe_pass = !d.moe_stage.nvfp4;
  s.moe_stage.stage_whole_pass = d.moe_stage.pass_view;
  s.moe_stage.nvfp4_pass_bf16 = nvfp4_pass_bf16;
  s.moe_stage.nvfp4_pass_a4 = d.moe_stage.nvfp4 && !nvfp4_pass_bf16;
  // moe_stage_bytes prices MMQ q8 inputs at max(H, top_k * inter) per token.
  s.moe_stage.moe_mmq_inputs =
      d.moe_experts > 0 && (d.moe_stage.q8_blocks || !d.moe_stage.nvfp4)
          ? std::max(size_t(d.hidden), size_t(d.moe_topk) * size_t(d.moe_inter))
          : 0;
  return s;
}

// A gated delta product's token set at u updates, which a fusion=0 pass spreads into the pseudo-rows (CUDA's
// GdnBufs::prefill, written out): the chunked prefill's scratch, then a token's u values, q, u keys, u betas and g.
size_t gdp_token_set_floats(int rows, int nk, int nv, int dk, int dv, int u) {
  const uint64_t rg = uint64_t(std::max(rows, 2 * os::kGdnChunkSize)), kd = uint64_t(nk) * uint64_t(dk);
  const uint64_t vd = uint64_t(nv) * uint64_t(dv), c = uint64_t(os::kGdnChunkSize), n = uint64_t(nv), x = uint64_t(u);
  const uint64_t chunks = (rg + 2 * c - 2) / c;
  return size_t(chunks * n * (c * c + 2 * c) + rg * (x * vd + kd + x * kd + x * n + n));
}

// ---- Test 1: Dense Qwen3 / Muse-like models -----------------------------------------------------

void test_dense_qwen3_family() {
  os::GenericWorkspaceDims base{};
  base.hidden = 4096;
  base.k_max = 12288;
  base.proj = 2 * 12288;
  base.act = 12288;
  base.q = 32 * 128;
  base.n_heads = 32;
  base.head_dim = 128;
  base.has_global_attn = true;

  const int row_set[] = {1, 8, 16, 17, 64, 128, 129, 256, 385, 1024, 4096, 8192};
  for (bool q8 : {false, true}) {
    for (bool f32_rows : {false, true}) {
      for (bool adapters : {false, true}) {
        for (bool decode_once : {false, true}) {
          os::GenericWorkspaceDims d = base;
          d.q8_parts = q8;
          d.f32_rows = f32_rows;
          d.need_glu = !q8;
          if (adapters) {
            d.lora = 3 * 16;
            d.lora_part = os::lora_down_part_floats(3 * 16, d.hidden, 1);
          }
          // The staging the backend alone knows of: its layouts hold it past a round's rows, beside what op_sizing
          // states (a drafter's context included).
          const size_t codes = decode_once ? 24576ull * 4096 : 0, scales = codes / 32 * sizeof(float);
          const auto spec_of = [&](int rows, WorkspaceOpKind kind, int stage_taps = 0) {
            PrefillWorkspaceSpec s = spec_from_generic_dims(d, rows, kind, stage_taps);
            s.decode_once_codes_bytes = codes;
            s.decode_once_scales_bytes = scales;
            return s;
          };
          d.has_mtp = true;
          d.has_feats = true;
          d.cx = 2048;
          d.ckv = 5 * 2 * 4 * 128;

          for (int R : row_set) {
            const std::string tag = "qwen3[q8=" + std::to_string(q8) + ",fp4=" + std::to_string(f32_rows) +
                                    ",lora=" + std::to_string(adapters) + ",do=" + std::to_string(decode_once) +
                                    ",R=" + std::to_string(R) + "]";
            const uint64_t staged = os::scratch_rows(R, d) > FLYX_MAX_ROWS
                                        ? WorkspaceCursor::align256(codes) + WorkspaceCursor::align256(scales)
                                        : 0;
            // Generic layer carve vs op_sizing::generic_workspace_bytes
            const PrefillWorkspaceSpec gspec = spec_of(R, WorkspaceOpKind::generic);
            const PrefillWorkspaceLayout glay = verify_layout(gspec, tag + ".generic");
            const uint64_t expected_generic = os::generic_workspace_bytes(R, d, /*prefill=*/true) + staged;
            check(glay.total_bytes == expected_generic,
                  tag + ": generic layout (" + std::to_string(glay.total_bytes) + ") == op_sizing (" +
                      std::to_string(expected_generic) + ")");
            std::string ov;
            check(pairwise_disjoint({to_range(glay.scratch, "scratch"), to_range(glay.w_stage_q8, "w_q8"),
                                     to_range(glay.w_stage_scale, "w_sc"), to_range(glay.lora, "lora"),
                                     to_range(glay.lora_part, "lora_part"), to_range(glay.proj, "proj"),
                                     to_range(glay.act, "act"), to_range(glay.h, "slot_b")},
                                    &ov),
                  tag + ": generic buffers disjoint (" + ov + ")");

            // Head op carve vs op_sizing::head_op_workspace_bytes
            const PrefillWorkspaceSpec hspec = spec_of(R, WorkspaceOpKind::head);
            const PrefillWorkspaceLayout hlay = verify_layout(hspec, tag + ".head");
            const uint64_t expected_head = os::head_op_workspace_bytes(R, d.hidden, d, /*prefill=*/true) + staged;
            check(hlay.total_bytes == expected_head,
                  tag + ": head layout (" + std::to_string(hlay.total_bytes) + ") == op_sizing (" +
                      std::to_string(expected_head) + ")");

            // Drafter context op carve vs op_sizing::drafter_context_workspace_bytes
            const PrefillWorkspaceSpec dspec = spec_of(R, WorkspaceOpKind::drafter_context, 4);
            const PrefillWorkspaceLayout dlay = verify_layout(dspec, tag + ".drafter_ctx");
            const uint64_t expected_ctx = os::drafter_context_workspace_bytes(R, d, 4) + staged;
            check(dlay.total_bytes == expected_ctx,
                  tag + ": drafter_context layout (" + std::to_string(dlay.total_bytes) + ") == op_sizing (" +
                      std::to_string(expected_ctx) + ")");

            // Embed, res_mix, tap
            verify_layout(spec_of(R, WorkspaceOpKind::embed), tag + ".embed");
            const PrefillWorkspaceLayout rlay =
                verify_layout(spec_of(R, WorkspaceOpKind::res_mix), tag + ".res_mix");
            const PrefillWorkspaceLayout tlay =
                verify_layout(spec_of(R, WorkspaceOpKind::tap), tag + ".tap");
            const size_t want_h = WorkspaceCursor::align256(size_t(R) * size_t(d.hidden) * sizeof(float));
            check(rlay.total_bytes == want_h && tlay.total_bytes == want_h,
                  tag + ": res_mix and tap carve exact R*H floats");
          }
        }
      }
    }
  }
}

// ---- Test 2: Hybrid GDN Qwen3.5 & Qwen4Exp HC + QSA + PLE + MoE ---------------------------------

void test_gdn_and_qwen4exp_family() {
  // Qwen3.5-27B GDN + Global Attn dense
  {
    os::GenericWorkspaceDims d{};
    d.hidden = 5120;
    d.k_max = 17408;
    d.proj = 2 * 17408;
    d.act = 17408;
    d.q = 24 * 256;
    d.gdn_o = 48 * 128;
    d.n_heads = 24;
    d.head_dim = 256;
    d.gdn_nk = 16;
    d.gdn_nv = 48;
    d.gdn_dk = 128;
    d.gdn_dv = 128;
    d.q8_parts = true;
    d.has_global_attn = true;
    for (int R : {1, 16, 17, 256, 1024, 4096, 8192}) {
      const PrefillWorkspaceSpec spec = spec_from_generic_dims(d, R, WorkspaceOpKind::generic);
      const PrefillWorkspaceLayout lay = verify_layout(spec, "qwen35_gdn[R=" + std::to_string(R) + "]");
      check(lay.total_bytes == os::generic_workspace_bytes(R, d, true),
            "qwen35_gdn: exact match with op_sizing::generic_workspace_bytes at R=" + std::to_string(R));
    }
  }

  // Three updates per token. The fused pass reuses the GDN output in slot b. With fusion=0 the token set and
  // all the pseudo-rows' outputs must fit in slot a alongside the pseudo set.
  {
    os::GenericWorkspaceDims d{};
    d.hidden = 3072;
    d.k_max = 3072;
    d.proj = 24 * 128 + 3 * (24 * 128 + 24 * 64) + 24 * 64 + 4 * 24;  // [q | 3 k | 3 v | z | 3 b | a]
    d.act = 3072;
    d.gdn_o = 24 * 64;
    d.gdn_nk = d.gdn_nv = 24;
    d.gdn_dk = 128;
    d.gdn_dv = 64;
    d.gdn_updates = 3;
    d.q8_parts = true;
    for (int R : {1, 16, 17, 256, 1024, 4096, 8192}) {
      const std::string tag = "gdp_u3[R=" + std::to_string(R) + "]";
      const PrefillWorkspaceSpec spec = spec_from_generic_dims(d, R, WorkspaceOpKind::generic);
      const PrefillWorkspaceLayout lay = verify_layout(spec, tag);
      check(lay.total_bytes == os::generic_workspace_bytes(R, d, true),
            tag + ": exact match with op_sizing::generic_workspace_bytes");
      const uint64_t rg = uint64_t(std::max(R, 2 * os::kGdnChunkSize)), vd = 24 * 64;
      check(spec.gdp_pseudo_floats == os::gdp_packed_layout(rg, 24, 24, 128, 64, 3).floats &&
                lay.gdp_pseudo.offset == lay.act.offset,
            tag + ": the packed set fits at the start of slot a");
      check(lay.gdp_out.offset == lay.gdn_o.offset && lay.gdp_out.offset >= lay.gdp_pseudo.end() &&
                lay.gdp_out.bytes >= size_t(R) * vd * sizeof(float),
            tag + ": the token outputs fit in slot b");
      os::GenericWorkspaceDims one = d;
      one.gdn_updates = 1;
      const auto one_lay = cuda::layout_prefill_workspace(spec_from_generic_dims(one, R, WorkspaceOpKind::generic));
      check(spec.gdp_pseudo_floats > os::gdn_prefill_floats(R, d.gdn_nk, d.gdn_nv, d.gdn_dk, d.gdn_dv) &&
                lay.total_bytes > one_lay.total_bytes,
            tag + ": the pseudo-rows are wider than one update's set");
      PrefillWorkspaceSpec spread = spec;
      spread.gdp_token_floats = gdp_token_set_floats(R, d.gdn_nk, d.gdn_nv, d.gdn_dk, d.gdn_dv, d.gdn_updates);
      spread.gdp_pseudo_floats = os::gdn_prefill_floats(int(3 * rg), d.gdn_nk, d.gdn_nv, d.gdn_dk, d.gdn_dv);
      spread.gdp_out_floats = 3 * rg * vd;
      const PrefillWorkspaceLayout slay = verify_layout(spread, tag + ".fusion0");
      const size_t tok_bytes = WorkspaceCursor::align_f(spread.gdp_token_floats) * sizeof(float);
      const size_t extra = spread.gdp_pseudo_floats - spec.gdp_pseudo_floats + spread.gdp_out_floats;
      check(slay.total_bytes == lay.total_bytes + tok_bytes + extra * sizeof(float),
            tag + ": fusion=0 adds the token set and all outputs");
      check(slay.gdp_pseudo.offset == slay.act.offset + tok_bytes &&
                slay.gdp_out.offset == slay.gdp_pseudo.end() && slay.gdp_pseudo.bytes > lay.gdp_pseudo.bytes,
            tag + ": fusion=0's pseudo set after the token set at slot a's start");
    }
  }

  // Qwen4Exp HC + QSA + PLE + MoE (both MoE overlay and dense no-overlay; narrow & wide index_proj; HC+MTP R < C)
  for (bool with_moe : {true, false}) {
    for (int ix_proj : {0, 5 * 128, 33 * 128}) {
      os::GenericWorkspaceDims d{};
      d.hidden = 2048;
      d.k_max = 8192;
      d.proj = 12288;
      d.act = 8192;
      d.q = 16 * 256;
      d.gdn_o = 32 * 128;
      d.n_heads = 16;
      d.head_dim = 256;
      d.qsa_n_heads = ix_proj > 0 ? 16 : 0;
      d.qsa_head_dim = ix_proj > 0 ? 256 : 0;
      d.index_proj = ix_proj;
      d.index_keep = ix_proj > 0 ? 2048 : 0;
      d.gdn_nk = 16;
      d.gdn_nv = 32;
      d.gdn_dk = d.gdn_dv = 128;
      d.q8_parts = true;
      d.has_global_attn = true;
      d.hc_streams = 4;
      d.ple_embed = 16 * 128;
      d.ple_input = 4 * 2048 + 1;
      d.has_mtp = true;
      if (with_moe) {
        d.moe_experts = 256;
        d.moe_topk = 8;
        d.moe_inter = 512;
        d.moe_pair.take(d.hidden, /*latent=*/0, 512, /*gateless=*/false, /*stages_up=*/false);
        d.moe_lora = true;
      }

      for (int R : {1, 3, 4, 16, 17, 256, 4096, 8192, 16384}) {
        const std::string tag = "qwen4exp[moe=" + std::to_string(with_moe) + ",ix=" + std::to_string(ix_proj) +
                                ",R=" + std::to_string(R) + "]";
        const PrefillWorkspaceSpec spec = spec_from_generic_dims(d, R, WorkspaceOpKind::generic);
        const PrefillWorkspaceLayout lay = verify_layout(spec, tag);
        const uint64_t expected = os::generic_workspace_bytes(R, d, true);
        check(lay.total_bytes == expected, tag + ": exact byte match with op_sizing::generic_workspace_bytes (" +
                                               std::to_string(lay.total_bytes) + " vs " + std::to_string(expected) +
                                               ")");
        check(lay.moe_overlay_used == with_moe, tag + ": moe_overlay flag matches");
        check(lay.scratch_rows == std::max(R, 4), tag + ": HC+MTP scratch_rows == max(R, hc_streams)");
        check(lay.ple_embed.offset == lay.act.offset && lay.ple_input.offset == lay.act.offset,
              tag + ": PLE embedded & input rows share slot a");
        if (with_moe) {
          // Verify kept buffers below overlay, Branch A pairwise disjoint, Branch B pairwise disjoint,
          // index_proj after R*act, and hc_norm after non-GDN slot a.
          std::string ov;
          check(pairwise_disjoint({to_range(lay.scratch, "scratch"), to_range(lay.post_raw, "post_raw"),
                                   to_range(lay.h, "h"), to_range(lay.moe_idx, "moe_idx"),
                                   to_range(lay.lora_ids, "lora_ids"), to_range(lay.moe_w, "moe_w"),
                                   to_range(lay.moe_gu, "moe_gu"), to_range(lay.moe_act, "moe_act"),
                                   to_range(lay.moe_pairs, "moe_pairs"), to_range(lay.moe_tasks, "moe_tasks"),
                                   to_range(lay.moe_n_tasks, "moe_n_tasks"), to_range(lay.moe_stage_buf, "moe_stage")},
                                  &ov),
                tag + ": kept + MoE Branch A disjoint (" + ov + ")");
          check(pairwise_disjoint({to_range(lay.scratch, "scratch"), to_range(lay.post_raw, "post_raw"),
                                   to_range(lay.h, "h"), to_range(lay.proj, "slot_p"), to_range(lay.act, "slot_a"),
                                   to_range(lay.qbuf, "slot_b")},
                                  &ov),
                tag + ": kept + Slot Branch B disjoint (" + ov + ")");
          if (ix_proj > 0) {
            const size_t act_only = WorkspaceCursor::align256(size_t(R) * size_t(d.act) * sizeof(float));
            check(lay.index_proj.offset == lay.act.offset + act_only && lay.index_proj.end() <= lay.qbuf.offset,
                  tag + ": index_proj sits in slot a after R*act and stays disjoint from qbuf");
            check(lay.index_selected.offset == WorkspaceCursor::align256(lay.index_proj.end()) &&
                      lay.index_selected.bytes == size_t(R) * size_t(d.index_keep) * sizeof(int) &&
                      lay.index_selected.end() <= lay.qbuf.offset,
                  tag + ": the QSA selections sit in slot a after index_proj and stay disjoint from qbuf");
          }
          check(lay.hc_norm.offset > lay.act.offset && lay.hc_norm.end() <= lay.total_bytes,
                tag + ": hc_norm overlaid after non-GDN slot a inside budget");
        } else {
          // Dense without overlay: index_proj in prefix before slot p, hc_norm past h in slot b.
          if (ix_proj > 0) {
            check(lay.index_proj.end() <= lay.proj.offset, tag + ": dense index_proj stays in prefix before slot p");
            check(lay.index_selected.bytes == size_t(R) * size_t(d.index_keep) * sizeof(int) &&
                      lay.index_selected.end() <= lay.proj.offset,
                  tag + ": dense QSA selections stay in prefix before slot p");
          }
          const size_t h_span_bytes = WorkspaceCursor::align_f(size_t(R) * size_t(d.hidden)) * sizeof(float);
          check(lay.hc_norm.offset == lay.h.offset + h_span_bytes && lay.hc_norm.end() <= lay.total_bytes,
                tag + ": dense hc_norm sits past h in slot b");
        }
      }
    }
  }
}

// ---- Test 3: Inkling-2 Looped ShortConv + RelAttn + Compact MoE ---------------------------------

void test_inkling2_looped_family() {
  auto make_inkling_spec = [](int R, WorkspaceOpKind kind, bool is_global, bool has_loop, bool nvfp4_bf16,
                              bool q8_mmq, bool wide_kv_no_reuse, bool adapters) {
    PrefillWorkspaceSpec s;
    s.hidden = 2304;
    s.k_max = 4608;
    const int nh = 24, nkv = 8, hd = 128, d_rel = 16, conv = 2;
    const int q_dim = nh * hd;
    const int kv_dim = nkv * hd;
    s.proj = std::max({2 * q_dim + nh * d_rel, kv_dim, nh});
    s.act = wide_kv_no_reuse ? (3 * s.hidden) : q_dim;
    s.q = q_dim;
    s.attn_state = nh * int(os::flash_state_floats(hd));
    s.split_state = nh * int(os::split_state_floats(hd));
    s.max_bank = 6;
    s.max_loop_rank = 64;
    s.rel_q = nh * d_rel;
    s.max_rel_extent = 1024;
    s.sink = nh;
    s.kv_dim = kv_dim;
    s.kv_dyn = nkv * conv;
    s.moe_experts = 128;
    s.moe_topk = 8;
    s.moe_inter = 1152;
    s.moe_pair.take(s.hidden, /*latent=*/0, 1152, /*gateless=*/false, /*stages_up=*/false);
    s.q8 = true;
    if (adapters) {
      s.lora = 3 * 16;
      s.lora_part = os::lora_down_part_floats(3 * 16, s.hidden, 1);
      s.lora_moe = true;
    }
    s.part_floats = size_t(os::rel_attention_partial_bytes(R, nh, hd, d_rel, true) / sizeof(float));
    s.rows = R;
    s.kind = kind;
    s.is_global = is_global;
    s.has_loop = has_loop;
    s.op_moe_experts = s.moe_experts;

    s.moe_stage.hidden = s.hidden;
    s.moe_stage.moe_inter = s.moe_inter;
    s.moe_stage.moe_topk = s.moe_topk;
    s.moe_stage.moe_nvfp4 = !q8_mmq;
    s.moe_stage.moe_pass = q8_mmq;
    s.moe_stage.nvfp4_pass_bf16 = !q8_mmq && nvfp4_bf16;
    s.moe_stage.nvfp4_pass_a4 = !q8_mmq && !nvfp4_bf16;
    s.moe_stage.moe_mmq_inputs = q8_mmq ? size_t(s.moe_topk) * size_t(s.moe_inter) : 0;
    return s;
  };

  for (int R : {1, 16, 17, 256, 4096, 16384, 16385, 32768}) {
    for (bool has_loop : {false, true}) {
      for (bool is_global : {false, true}) {
        for (bool wide_kv : {false, true}) {
          const std::string tag = "inkling2[R=" + std::to_string(R) + ",loop=" + std::to_string(has_loop) +
                                  ",glob=" + std::to_string(is_global) + ",wide=" + std::to_string(wide_kv) + "]";
          const PrefillWorkspaceSpec aspec =
              make_inkling_spec(R, WorkspaceOpKind::rel_attn, is_global, has_loop, false, false, wide_kv, true);
          const PrefillWorkspaceLayout alay = verify_layout(aspec, tag + ".rel_attn");
          const PrefillWorkspaceSpec mspec =
              make_inkling_spec(R, WorkspaceOpKind::moe, false, has_loop, false, false, wide_kv, true);
          const PrefillWorkspaceLayout mlay = verify_layout(mspec, tag + ".moe");

          // Cross-op invariant: loop_msg and scratch start at the EXACT SAME offset in rel_attn and moe!
          check(alay.loop_msg.offset == mlay.loop_msg.offset && alay.loop_msg.bytes == mlay.loop_msg.bytes,
                tag + ": loop_msg carry at identical offset in rel_attn and moe");
          check(alay.scratch.offset == mlay.scratch.offset,
                tag + ": GEMM scratch at identical offset in rel_attn and moe");

          // Verify loop_msg[3] ([3*R*H, 4*R*H)) is never clobbered by any buffer in rel_attn or moe.
          const Range lm3 = has_loop ? Range{alay.loop_msg.offset + size_t(3) * size_t(R) * size_t(aspec.hidden) * 4,
                                             alay.loop_msg.end(), "loop_msg[3]"}
                                     : Range{0, 0, "none"};
          std::string ov;
          check(pairwise_disjoint({lm3, to_range(alay.scratch, "scratch"), to_range(alay.proj, "proj"),
                                   to_range(alay.act, "act"), to_range(alay.h, "h"), to_range(alay.attn_in, "attn_in"),
                                   to_range(alay.sink, "sink"), to_range(alay.kv_conv, "kv_conv"),
                                   to_range(alay.kv_dyn, "kv_dyn"), to_range(alay.lora, "lora"),
                                   to_range(alay.lora_part, "lora_part")},
                                  &ov),
                tag + ".rel_attn: QKV phase buffers + loop_msg[3] disjoint (" + ov + ")");
          check(pairwise_disjoint({lm3, to_range(alay.scratch, "scratch"), to_range(alay.proj, "proj"),
                                   to_range(alay.act, "act"), to_range(alay.qbuf, "qbuf"), to_range(alay.part, "part"),
                                   to_range(alay.attn_state, "attn_state"), to_range(alay.rel_q, "rel_q"),
                                   to_range(alay.sink, "sink"), to_range(alay.kv_conv, "kv_conv"),
                                   to_range(alay.kv_dyn, "kv_dyn"), to_range(alay.lora, "lora"),
                                   to_range(alay.lora_part, "lora_part")},
                                  &ov),
                tag + ".rel_attn: post-QKV buffers + loop_msg[3] disjoint (" + ov + ")");
          check(pairwise_disjoint({lm3, to_range(mlay.scratch, "scratch"), to_range(mlay.moe_gu, "moe_gu"),
                                   to_range(mlay.moe_act, "moe_act"), to_range(mlay.moe_pairs, "pairs"),
                                   to_range(mlay.moe_tasks, "tasks"), to_range(mlay.moe_n_tasks, "ntasks"),
                                   to_range(mlay.moe_stage_buf, "stage"), to_range(mlay.proj, "rproj"),
                                   to_range(mlay.moe_idx, "idx"), to_range(mlay.lora_ids, "lids"),
                                   to_range(mlay.moe_w, "w"), to_range(mlay.attn_in, "ai"), to_range(mlay.h, "h"),
                                   to_range(mlay.lora, "lora"), to_range(mlay.lora_part, "lora_part")},
                                  &ov),
                tag + ".moe: MoE execution buffers + loop_msg[3] disjoint (" + ov + ")");

          // Verify wide MoE slicing > kMoePrefillSliceRows (16384).
          check(mlay.moe_group_rows == std::min(R, os::kMoePrefillSliceRows),
                tag + ".moe: non-MXFP4 compact MoE slices at kMoePrefillSliceRows");
          if (has_loop && !wide_kv) {
            check(alay.reuse_lm_dead_used && mlay.reuse_lm_dead_used,
                  tag + ": normal Inkling-2 dims reuse dead loop_msg[0..3)");
          }
          if (has_loop && wide_kv) {
            check(!alay.reuse_lm_dead_used, tag + ": wide act disables dead loop_msg reuse in rel_attn");
          }
        }
      }
    }

    // Also verify sequential (non-overlay) generic carve when rel_q > 0 && max_bank > 0 && max_loop_rank > 0.
    const PrefillWorkspaceSpec gspec =
        make_inkling_spec(R, WorkspaceOpKind::generic, true, true, false, true, false, true);
    const PrefillWorkspaceLayout glay = verify_layout(gspec, "inkling2_generic_seq[R=" + std::to_string(R) + "]");
    check(!glay.moe_overlay_used && glay.ctrl_cat.offset == glay.moe_gu.offset &&
              glay.rel_q.offset == glay.moe_act.offset,
          "inkling2 generic sequential keeps ctrl_cat in moe_gu and rel_q in moe_act");

    // Verify NVFP4 whole-pass bf16 vs W4A4 FP4 planes stage sizing on >16 rows:
    // for R <= kMoeDefaultChunkRows (256) the default chunk already holds all R rows in bf16;
    // past 256 rows whole-pass bf16 (2 B/elem) strictly exceeds 256-row chunk + two-term FP4 planes (1.125 B/elem).
    if (R > FLYX_MAX_ROWS) {
      const PrefillWorkspaceLayout bf16_lay = verify_layout(
          make_inkling_spec(R, WorkspaceOpKind::moe, false, false, true, false, false, false),
          "inkling2_nvfp4_bf16[R=" + std::to_string(R) + "]");
      const PrefillWorkspaceLayout a4_lay = verify_layout(
          make_inkling_spec(R, WorkspaceOpKind::moe, false, false, false, false, false, false),
          "inkling2_nvfp4_a4[R=" + std::to_string(R) + "]");
      if (R > os::kMoeDefaultChunkRows) {
        check(bf16_lay.total_bytes > a4_lay.total_bytes,
              "NVFP4 whole-pass bf16 stage exceeds sm_120a FP4 plane stage past 256 rows at R=" + std::to_string(R));
      } else {
        check(bf16_lay.total_bytes == a4_lay.total_bytes,
              "NVFP4 whole-pass bf16 matches chunk stage at R=" + std::to_string(R) + " <= 256");
      }
    }
  }
}

// ---- Test 4: Gemma 4 hd=512 & gpt-oss MXFP4 MoE -------------------------------------------------

void test_gemma4_and_gptoss_family() {
  // Gemma 4 26B-A4B shape: head_dim=512 global attention + MoE + dense MLP beside experts
  {
    os::GenericWorkspaceDims d{};
    d.hidden = 2816;
    d.k_max = 8448;
    d.proj = 16 * 512 + 2 * 2 * 512;
    d.act = 16 * 512;
    d.q = 16 * 512;
    d.n_heads = 16;
    d.head_dim = 512;
    d.q8_parts = true;
    d.has_global_attn = true;
    d.moe_experts = 128;
    d.moe_topk = 8;
    d.moe_inter = 704;
    d.moe_pair.take(d.hidden, /*latent=*/0, 704, /*gateless=*/false, /*stages_up=*/false);
    for (bool bf16_experts : {false, true}) {
      d.moe_stage.pass_view = bf16_experts;
      for (int R : {1, 16, 17, 256, 1024, 4096, 8192}) {
        const std::string tag =
            "gemma4_hd512[bf16=" + std::to_string(bf16_experts) + ",R=" + std::to_string(R) + "]";
        const PrefillWorkspaceSpec spec = spec_from_generic_dims(d, R, WorkspaceOpKind::generic);
        const PrefillWorkspaceLayout lay = verify_layout(spec, tag);
        check(lay.total_bytes == os::generic_workspace_bytes(R, d, true),
              tag + ": exact byte match with op_sizing::generic_workspace_bytes");
      }
    }
  }

  // gpt-oss MXFP4 MoE (32 experts, top 4, inter 2880, hidden 2880; both Q8/MXFP8 inputs and bf16 inputs)
  for (bool bf16_inputs : {false, true}) {
    os::GenericWorkspaceDims d{};
    d.hidden = 2880;
    d.k_max = 2 * 2880;
    d.proj = 64 * 64 + 2 * 8 * 64;
    d.act = d.q = 64 * 64;
    d.n_heads = 64;
    d.head_dim = 64;
    d.q8_parts = true;
    d.has_global_attn = true;
    d.moe_experts = 32;
    d.moe_topk = 4;
    d.moe_inter = 2880;
    d.moe_pair.take(d.hidden, /*latent=*/0, 2880, /*gateless=*/false, /*stages_up=*/false);
    d.moe_stage.mxfp4_only = true;
    d.moe_stage.pass_view = true;
    d.moe_stage.bf16_inputs = bf16_inputs;
    for (int R : {1, 16, 17, 256, 1024, 4096, 16384, 32768}) {
      const std::string tag =
          "gptoss_mxfp4[bf16_in=" + std::to_string(bf16_inputs) + ",R=" + std::to_string(R) + "]";
      const PrefillWorkspaceSpec spec = spec_from_generic_dims(d, R, WorkspaceOpKind::generic);
      const PrefillWorkspaceLayout lay = verify_layout(spec, tag);
      check(lay.total_bytes == os::generic_workspace_bytes(R, d, true),
            tag + ": exact byte match with op_sizing::generic_workspace_bytes");
      check(lay.moe_stage.bf16 == bf16_inputs, tag + ": MXFP4 bf16_a flag exact");
      check(lay.moe_stage.chunk_rows == R, tag + ": MXFP4 takes whole pass chunk_rows");
    }
  }
}

// ---- Test 5: prefill_workspace_minimum byte-for-byte identity across every trigger & step kind --

void test_prefill_workspace_minimum_exactness() {
  os::GenericWorkspaceDims d{};
  d.hidden = 2048;
  d.k_max = 8192;
  d.proj = 12288;
  d.act = 8192;
  d.q = 16 * 256;
  d.gdn_o = 32 * 128;
  d.n_heads = 16;
  d.head_dim = 256;
  d.gdn_nk = 16;
  d.gdn_nv = 32;
  d.gdn_dk = d.gdn_dv = 128;
  d.q8_parts = true;
  d.has_global_attn = true;
  d.hc_streams = 4;
  d.moe_experts = 128;
  d.moe_topk = 8;
  d.moe_inter = 512;
  d.moe_pair.take(d.hidden, /*latent=*/0, 512, /*gateless=*/false, /*stages_up=*/false);
  d.has_feats = true;
  d.cx = 2048;
  d.ckv = 2 * 2 * 256;

  auto eval = [&](int32_t R, int32_t step_kind, const PrefillStepFloorPolicy& pol) -> uint64_t {
    const auto generic_fn = [&]() -> uint64_t {
      auto sp = spec_from_generic_dims(d, R, WorkspaceOpKind::generic, 0, pol.nvfp4_pass_bf16);
      if (pol.split_attention)
        sp.part_floats = size_t(os::attention_partial_floats(R, d.n_heads, d.head_dim, os::detail::kPrefillAttentionSplits));
      return cuda::layout_prefill_workspace(sp).total_bytes;
    };
    const auto head1_fn = [&]() -> uint64_t {
      return cuda::layout_prefill_workspace(spec_from_generic_dims(d, 1, WorkspaceOpKind::head)).total_bytes;
    };
    const auto ctx_fn = [&]() -> uint64_t {
      return cuda::layout_prefill_workspace(spec_from_generic_dims(d, R, WorkspaceOpKind::drafter_context, 3))
          .total_bytes;
    };
    return cuda::compute_prefill_workspace_minimum(R, step_kind, pol, generic_fn, generic_fn, head1_fn, ctx_fn);
  };

  // 1. Default policy: 0 for every step kind and every width.
  {
    PrefillStepFloorPolicy def{};
    for (int R : {1, 16, 17, 384, 385, 4096}) {
      for (int kind : {-1, int(FLYX_RES_STEP_LAYER), int(FLYX_RES_STEP_EMBED), int(FLYX_RES_STEP_HEAD),
                       int(FLYX_RES_STEP_DRAFTER_CONTEXT), int(FLYX_RES_STEP_DRAFTER_ROUND)}) {
        check(eval(R, kind, def) == 0, "default policy returns 0 floor");
      }
    }
  }

  // 2. Split attention with HC expand/collapse and paged drafter context: exact layout bytes.
  {
    PrefillStepFloorPolicy sp{};
    sp.split_attention = true;
    sp.has_hc_expand_step = true;
    sp.has_hc_collapse_step = true;
    sp.has_paged_drafter_context = true;
    for (int R : {16, 65, 1024, 4096}) {
      auto gspec = spec_from_generic_dims(d, R, WorkspaceOpKind::generic);
      gspec.part_floats =
          size_t(os::attention_partial_floats(R, d.n_heads, d.head_dim, os::detail::kPrefillAttentionSplits));
      const uint64_t want = cuda::layout_prefill_workspace(gspec).total_bytes;
      check(eval(R, FLYX_RES_STEP_LAYER, sp) == want, "split: LAYER == exact layout bytes");
      check(eval(R, FLYX_RES_STEP_EMBED, sp) == want, "split + HC expand: EMBED == exact generic layout bytes");
      check(eval(R, FLYX_RES_STEP_HEAD, sp) == want, "split + HC collapse: HEAD == exact generic layout bytes");
      check(eval(R, FLYX_RES_STEP_DRAFTER_CONTEXT, sp) == 0,
            "split alone: paged DFlash/DSpark context names 0 floor");
      check(eval(R, FLYX_RES_STEP_DRAFTER_ROUND, sp) == 0, "split: DRAFTER_ROUND names 0 floor");
      check(eval(R, -1, sp) == want, "split: kind=-1 == max across step kinds");
    }
  }

  // 3. load_q8 without HC: LAYER == layer_max, HEAD == head(1), DRAFTER_CONTEXT == drafter_context(R), EMBED == 0.
  {
    PrefillStepFloorPolicy lq{};
    lq.load_q8 = true;
    lq.has_paged_drafter_context = true;
    for (int R : {1, 16, 17, 512, 4096}) {
      const uint64_t want_layer =
          cuda::layout_prefill_workspace(spec_from_generic_dims(d, R, WorkspaceOpKind::generic)).total_bytes;
      const uint64_t want_head =
          cuda::layout_prefill_workspace(spec_from_generic_dims(d, 1, WorkspaceOpKind::head)).total_bytes;
      const uint64_t want_ctx =
          cuda::layout_prefill_workspace(spec_from_generic_dims(d, R, WorkspaceOpKind::drafter_context, 3)).total_bytes;
      check(eval(R, FLYX_RES_STEP_LAYER, lq) == want_layer, "load_q8: LAYER == exact layout bytes");
      check(eval(R, FLYX_RES_STEP_HEAD, lq) == want_head, "load_q8: HEAD == exact 1-row head layout bytes");
      check(eval(R, FLYX_RES_STEP_DRAFTER_CONTEXT, lq) == want_ctx,
            "load_q8: DRAFTER_CONTEXT == exact drafter_context layout bytes");
      check(eval(R, FLYX_RES_STEP_EMBED, lq) == 0, "load_q8 without HC: EMBED == 0");
      check(eval(R, -1, lq) == std::max({want_layer, want_head, want_ctx}), "load_q8: kind=-1 == max of kinds");
    }
  }

  // 4. decode_once_from crossover at 385: 0 below, exact layout at/above; HEAD == 0 without HC collapse.
  {
    PrefillStepFloorPolicy doc{};
    doc.decode_once_from = 385;
    doc.has_paged_drafter_context = true;
    for (int R : {1, 16, 17, 256, 384}) {
      check(eval(R, FLYX_RES_STEP_LAYER, doc) == 0 && eval(R, FLYX_RES_STEP_DRAFTER_CONTEXT, doc) == 0 &&
                eval(R, -1, doc) == 0,
            "decode_once below crossover returns 0");
    }
    for (int R : {385, 512, 4096}) {
      const uint64_t want_layer =
          cuda::layout_prefill_workspace(spec_from_generic_dims(d, R, WorkspaceOpKind::generic)).total_bytes;
      const uint64_t want_ctx =
          cuda::layout_prefill_workspace(spec_from_generic_dims(d, R, WorkspaceOpKind::drafter_context, 3)).total_bytes;
      check(eval(R, FLYX_RES_STEP_LAYER, doc) == want_layer, "decode_once >= crossover: LAYER == exact layout bytes");
      check(eval(R, FLYX_RES_STEP_DRAFTER_CONTEXT, doc) == want_ctx,
            "decode_once >= crossover: DRAFTER_CONTEXT == exact layout bytes");
      check(eval(R, FLYX_RES_STEP_HEAD, doc) == 0, "decode_once without HC: HEAD == 0");
    }
  }

  // Gateless MXFP4 experts' raw up rows: past a round's rows, in the kinds that carve the layers' workspace.
  {
    PrefillStepFloorPolicy raw{};
    raw.moe_raw_up = true;
    raw.has_hc_expand_step = true;
    raw.has_generic_drafter_context = true;
    raw.has_paged_drafter_context = true;
    for (int R : {1, 16}) check(eval(R, -1, raw) == 0, "raw up rows of a round's rows are quoted: no floor");
    for (int R : {17, 256, 4096}) {
      const uint64_t want =
          cuda::layout_prefill_workspace(spec_from_generic_dims(d, R, WorkspaceOpKind::generic)).total_bytes;
      for (int kind : {-1, int(FLYX_RES_STEP_LAYER), int(FLYX_RES_STEP_EMBED), int(FLYX_RES_STEP_DRAFTER_CONTEXT)})
        check(eval(R, kind, raw) == want, "raw up rows: the exact layout bytes");
      check(eval(R, FLYX_RES_STEP_HEAD, raw) == 0 && eval(R, FLYX_RES_STEP_DRAFTER_ROUND, raw) == 0,
            "raw up rows: a head without HC and a round name 0 floor");
    }
  }

  // 5. NVFP4 whole-pass bf16 staging & generic MTP/EAGLE-4 drafter context.
  {
    d.moe_stage.nvfp4 = true;
    PrefillStepFloorPolicy nv{};
    nv.nvfp4_pass_bf16 = true;
    nv.has_generic_drafter_context = true;
    for (int R : {17, 256, 4096}) {
      const uint64_t want =
          cuda::layout_prefill_workspace(spec_from_generic_dims(d, R, WorkspaceOpKind::generic, 0, true)).total_bytes;
      check(eval(R, FLYX_RES_STEP_LAYER, nv) == want, "nvfp4_pass_bf16: LAYER == exact layout bytes");
      check(eval(R, FLYX_RES_STEP_DRAFTER_CONTEXT, nv) == want,
            "nvfp4_pass_bf16 + generic MTP/EAGLE-4: DRAFTER_CONTEXT == exact generic layout bytes");
      check(eval(R, FLYX_RES_STEP_HEAD, nv) == 0, "nvfp4_pass_bf16 without HC/load_q8: HEAD == 0");
    }
  }

  // 6. A gated delta product's fusion=0 token set (the models' sizing quotes the fused pass): a layer step names its
  //    widest carve, the embedding's and the head's steps their HC generic carve, each the fused carve plus the
  //    token set; a paged drafter's context and a round name none.  Without it (fused), nothing names a floor.
  {
    os::GenericWorkspaceDims g{};
    g.hidden = 3072;
    g.k_max = 3072;
    g.proj = 24 * 128 + 3 * (24 * 128 + 24 * 64) + 24 * 64 + 4 * 24;
    g.act = 3072;
    g.gdn_o = 24 * 64;
    g.gdn_nk = g.gdn_nv = 24;
    g.gdn_dk = 128;
    g.gdn_dv = 64;
    g.gdn_updates = 3;
    g.q8_parts = true;
    for (int hc : {0, 4}) {
      g.hc_streams = hc;
      for (int R : {1, 17, 256, 4096}) {
        const std::string tag = "gdp token set[hc=" + std::to_string(hc) + ",R=" + std::to_string(R) + "]";
        PrefillWorkspaceSpec spread = spec_from_generic_dims(g, R, WorkspaceOpKind::generic);
        spread.gdp_token_floats = gdp_token_set_floats(R, g.gdn_nk, g.gdn_nv, g.gdn_dk, g.gdn_dv, g.gdn_updates);
        const size_t packed = spread.gdp_pseudo_floats;
        const int updates = std::max(R, 2 * os::kGdnChunkSize) * g.gdn_updates;
        spread.gdp_pseudo_floats = os::gdn_prefill_floats(updates, g.gdn_nk, g.gdn_nv, g.gdn_dk, g.gdn_dv);
        spread.gdp_out_floats = size_t(updates) * g.gdn_o;
        const uint64_t want = verify_layout(spread, tag).total_bytes;
        const uint64_t fused =
            cuda::layout_prefill_workspace(spec_from_generic_dims(g, R, WorkspaceOpKind::generic)).total_bytes;
        const auto carve = [&] { return want; };
        const auto head1 = [&]() -> uint64_t {
          return cuda::layout_prefill_workspace(spec_from_generic_dims(g, 1, WorkspaceOpKind::head)).total_bytes;
        };
        const auto ctx = [&]() -> uint64_t {
          return cuda::layout_prefill_workspace(spec_from_generic_dims(g, R, WorkspaceOpKind::drafter_context, 3))
              .total_bytes;
        };
        const auto floor_of = [&](int32_t kind, const PrefillStepFloorPolicy& pol) {
          return cuda::compute_prefill_workspace_minimum(R, kind, pol, carve, carve, head1, ctx);
        };
        PrefillStepFloorPolicy fused_pol{};
        fused_pol.has_hc_expand_step = fused_pol.has_hc_collapse_step = hc > 0;
        fused_pol.has_paged_drafter_context = true;
        check(floor_of(-1, fused_pol) == 0, tag + ": the fused pass names no floor");
        PrefillStepFloorPolicy tok = fused_pol;
        tok.gdp_token_set = true;
        const size_t extra = spread.gdp_pseudo_floats - packed + spread.gdp_out_floats;
        check(want == fused + (WorkspaceCursor::align_f(spread.gdp_token_floats) + extra) * sizeof(float),
              tag + ": the carve includes the token set and all outputs");
        check(floor_of(FLYX_RES_STEP_LAYER, tok) == want, tag + ": LAYER == the carve with the token set");
        check(floor_of(FLYX_RES_STEP_EMBED, tok) == (hc ? want : 0), tag + ": EMBED == the HC generic carve, or 0");
        check(floor_of(FLYX_RES_STEP_HEAD, tok) == (hc ? want : 0), tag + ": HEAD == the HC generic carve, or 0");
        check(floor_of(FLYX_RES_STEP_DRAFTER_CONTEXT, tok) == 0 && floor_of(FLYX_RES_STEP_DRAFTER_ROUND, tok) == 0,
              tag + ": a paged drafter's context and a round name 0");
        check(floor_of(-1, tok) == want, tag + ": kind=-1 == max across step kinds");
      }
    }
  }
}

}  // namespace

// ---- Test 6: NemoChonk's latent MoE (HC + MTP; latent experts beside an MLP) -----------------------------------

// A latent MoE's latent_in and latent_out: carved beside the kept MoE buffers, outside the overlay, R times
// the latent floats each, op_sizing's moe_kept to the byte; apart from both branches (the experts' buffers and the
// slots, which the MLP beside them and the latent tail's GEMM staging run on); none without a latent.
void test_latent_moe_family() {
  struct Shape {
    const char* name;
    int hidden, experts, top_k, inter, mlp, latent, dsa_heads;  // dsa_heads: its DSA indexer's, of 128-wide keys
  };
  for (const Shape sh : {Shape{"nemochonk", 3072, 512, 10, 1856, 4096, 768, 0},
                         Shape{"nemochonk (DSA)", 3072, 512, 10, 1856, 4096, 768, 32},
                         Shape{"nano", 256, 16, 4, 128, 192, 64, 4}, Shape{"flash", 256, 24, 6, 160, 224, 96, 8}}) {
    for (const bool latent : {true, false}) {
      os::GenericWorkspaceDims d{};
      d.hidden = sh.hidden;
      d.k_max = std::max(sh.mlp, sh.hidden);
      d.proj = std::max(sh.mlp, 2 * 32 * 128);
      d.act = sh.mlp;
      d.q = 32 * 128;
      d.gdn_o = 64 * 64;
      d.n_heads = 32;
      d.head_dim = 128;
      d.gdn_nk = 16;
      d.gdn_nv = 64;
      d.gdn_dk = 128;
      d.gdn_dv = 64;
      d.q8_parts = true;
      d.has_global_attn = true;
      d.hc_streams = 3;
      d.has_mtp = true;
      d.moe_experts = sh.experts;
      d.moe_topk = sh.top_k;
      d.moe_inter = sh.inter;
      d.moe_latent = latent ? sh.latent : 0;
      d.moe_pair.take(d.hidden, d.moe_latent, sh.inter, /*gateless=*/true, /*stages_up=*/latent);
      if (sh.dsa_heads) d.dsa_heads = sh.dsa_heads, d.dsa_dim = 128;
      os::GenericWorkspaceDims plain = d;
      plain.moe_latent = 0;
      for (int R : {1, 3, 16, 17, 256, 4096, 16384}) {
        const std::string tag = std::string(sh.name) + "[latent=" + std::to_string(d.moe_latent) +
                                ",R=" + std::to_string(R) + "]";
        const PrefillWorkspaceLayout lay = verify_layout(spec_from_generic_dims(d, R, WorkspaceOpKind::generic), tag);
        const uint64_t expected = os::generic_workspace_bytes(R, d, true);
        check(lay.total_bytes == expected, tag + ": exact byte match with op_sizing::generic_workspace_bytes (" +
                                               std::to_string(lay.total_bytes) + " vs " + std::to_string(expected) +
                                               ")");
        check(lay.moe_overlay_used, tag + ": the MoE overlay");
        check(lay.index_proj.valid() == (sh.dsa_heads > 0) &&
                  (!sh.dsa_heads || (lay.index_proj.bytes == size_t(R) * (1 + sh.dsa_heads) * 128 * sizeof(float) &&
                                     lay.index_proj.offset >= lay.act.offset + size_t(R) * d.act * sizeof(float) &&
                                     lay.index_proj.end() <= lay.qbuf.offset)),
              tag + ": a DSA indexer's rows after the activations in slot a, before slot b");
        const size_t latent_bytes = size_t(R) * size_t(sh.latent) * sizeof(float);
        const size_t rows_bytes = WorkspaceCursor::align256(latent_bytes);  // what each takes of the workspace
        const uint64_t without = os::generic_workspace_bytes(R, plain, true);
        if (!latent) {
          check(!lay.latent_in.valid() && !lay.latent_out.valid(), tag + ": no latent rows without a latent");
          continue;
        }
        check(lay.latent_in.valid() && lay.latent_out.valid() && lay.latent_in.bytes == latent_bytes &&
                  lay.latent_out.bytes == latent_bytes,
              tag + ": latent_in and latent_out of R * latent floats");
        check(expected == without + 2 * rows_bytes, tag + ": the latent rows add 2 R latent floats, aligned");
        std::string ov;
        check(pairwise_disjoint({to_range(lay.scratch, "scratch"), to_range(lay.post_raw, "post_raw"),
                                 to_range(lay.h, "h"), to_range(lay.moe_idx, "moe_idx"), to_range(lay.moe_w, "moe_w"),
                                 to_range(lay.latent_in, "latent_in"), to_range(lay.latent_out, "latent_out"),
                                 to_range(lay.moe_gu, "moe_gu"), to_range(lay.moe_act, "moe_act"),
                                 to_range(lay.moe_pairs, "moe_pairs"), to_range(lay.moe_tasks, "moe_tasks"),
                                 to_range(lay.moe_n_tasks, "moe_n_tasks"), to_range(lay.moe_stage_buf, "moe_stage")},
                                &ov),
              tag + ": kept + latent rows + MoE Branch A disjoint (" + ov + ")");
        check(pairwise_disjoint({to_range(lay.scratch, "scratch"), to_range(lay.post_raw, "post_raw"),
                                 to_range(lay.h, "h"), to_range(lay.moe_idx, "moe_idx"), to_range(lay.moe_w, "moe_w"),
                                 to_range(lay.latent_in, "latent_in"), to_range(lay.latent_out, "latent_out"),
                                 to_range(lay.proj, "slot_p"), to_range(lay.act, "slot_a"),
                                 to_range(lay.qbuf, "slot_b")},
                                &ov),
              tag + ": kept + latent rows + Slot Branch B disjoint (" + ov + ")");
      }
    }
  }
}

// The routed pairs' raw gate|up rows, output rows and activations: for every way a block may run, what its GEMMs
// write, a slice of any width at a time, fits what the manifest quotes and both layouts carve.
void test_moe_pair_widths() {
  struct Case {
    const char* name;
    int hidden, latent, inter;
    bool gateless, stages_up;
  };
  constexpr int K = 10;
  const Case cases[] = {{"gated", 2048, 0, 512, false, false},
                        {"gated, wide output", 3072, 0, 512, false, false},
                        {"gateless, raw", 3072, 768, 4096, true, false},
                        {"gateless, staged", 3072, 768, 4096, true, true},
                        {"gateless, staged, no latent", 3072, 0, 4096, true, true},
                        {"gateless, latent wider than inter", 3072, 768, 512, true, false}};
  for (const Case& c : cases) {
    os::MoePairWidths w;
    w.take(c.hidden, c.latent, c.inter, c.gateless, c.stages_up);
    const uint64_t raw = uint64_t(c.gateless ? c.inter : 2 * c.inter), out = uint64_t(c.latent ? c.latent : c.hidden);
    PrefillWorkspaceSpec s;
    s.hidden = c.hidden, s.k_max = 2 * c.hidden, s.proj = s.act = c.hidden;
    s.moe_experts = 128, s.moe_topk = K, s.moe_inter = c.inter, s.moe_latent = c.latent, s.moe_pair = w;
    s.moe_stage.hidden = c.hidden, s.moe_stage.moe_inter = c.inter, s.moe_stage.moe_topk = K;
    s.moe_stage.moe_pass = true;
    s.op_moe_experts = s.moe_experts;
    for (int R : {1, 15, 16, 17, 40, 56, 57, 256, 257, 8192, 16384, 16400}) {
      const std::string tag = std::string(c.name) + ", " + std::to_string(R) + " rows";
      check(os::moe_pair_floats(R, K, w, false) == uint64_t(R) * K * std::max(raw, out),
            tag + ": a round's set holds raw rows at any width");
      const uint64_t pass = os::moe_pair_floats(R, K, w, true);
      check(pass <= os::moe_pair_floats(R, K, w, false), tag + ": a pass's set within a round's");
      check(os::moe_activation_bytes(R, K, c.inter, w, false) == uint64_t(R) * K * c.inter * sizeof(float),
            tag + ": a round keeps float32 activations at any width");
      uint64_t most = 0, activations = 0;
      for (int rows = 1; rows <= R; ++rows) {
        const bool staged = c.stages_up && rows > FLYX_MAX_ROWS;
        most = std::max(most, uint64_t(rows) * K * (staged ? out : std::max(raw, out)));
        const uint64_t values = uint64_t(rows) * K * c.inter;
        if (staged) {
          activations = std::max(activations, values + values / 32 * sizeof(float));  // Q8
          activations = std::max(activations, values + values / 32 + 20);             // MXFP8
        } else {
          activations = std::max(activations, values * sizeof(float));
        }
      }
      check(pass == most, tag + ": a pass's set is the most a slice of it writes");
      check(os::moe_activation_bytes(R, K, c.inter, w, true) == activations,
            tag + ": the larger of staged rows and a narrow float32 tail");
      for (const WorkspaceOpKind kind : {WorkspaceOpKind::generic, WorkspaceOpKind::moe}) {
        s.rows = R, s.kind = kind;
        const PrefillWorkspaceLayout lay = cuda::layout_prefill_workspace(s);
        check(lay.moe_gu.bytes >= os::moe_pair_floats(lay.moe_group_rows, K, w, true) * sizeof(float),
              tag + ": the carve holds its slice's pairs");
        const uint64_t slice_bytes = os::moe_activation_bytes(lay.moe_group_rows, K, c.inter, w, true);
        check(lay.moe_act.bytes == WorkspaceCursor::align256(slice_bytes),
              tag + ": the carve holds the activations for one slice");
      }
      // The attention rows sharing moe_act in the sequential layout are wider than staged activations, but
      // narrower than float32 ones.
      s.kind = WorkspaceOpKind::generic, s.rel_q = K * c.inter / 2;
      const PrefillWorkspaceLayout seq = cuda::layout_prefill_workspace(s);
      const uint64_t attention = uint64_t(R) * s.rel_q * sizeof(float);
      check(!seq.moe_overlay_used && seq.moe_gu.bytes >= pass * sizeof(float) &&
                seq.moe_act.bytes == std::max(activations, attention) && seq.rel_q.offset == seq.moe_act.offset,
            tag + ": the sequential layout holds both activations and attention rows");
      s.rel_q = 0;
    }
  }
  // Blocks of a model together: the widest of each width, raw rows wherever one block writes them.
  os::MoePairWidths both;
  both.take(3072, 768, 4096, true, true);
  both.take(3072, 0, 704, false, false);
  check(both.out == 3072 && both.up == 4096 && both.pass_up == 1408, "a staged block beside a gated one");
  check(os::moe_activation_bytes(256, K, 4096, both, true) == 256 * K * 4096 * sizeof(float),
        "a mixed set of blocks keeps the full activation width");
  bool refused = false;
  try {
    os::moe_pair_floats(17, K, os::MoePairWidths{}, true);
  } catch (const std::logic_error&) {
    refused = true;
  }
  check(refused, "widths no block was taken into are refused, not sized 0");
}

int main() {
  test_dense_qwen3_family();
  test_gdn_and_qwen4exp_family();
  test_inkling2_looped_family();
  test_gemma4_and_gptoss_family();
  test_prefill_workspace_minimum_exactness();
  test_latent_moe_family();
  test_moe_pair_widths();
  return flyx::test::finish("prefill_workspace_layout_test");
}
