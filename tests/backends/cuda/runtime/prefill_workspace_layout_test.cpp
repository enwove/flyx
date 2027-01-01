// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-CPU tests of backends/cuda/runtime/prefill_workspace_layout.h, the one layout of a prompt pass's workspaces,
// over the shapes of dense Qwen3/Muse, GDN Qwen3.5, NemoChonk's gated delta product and latent MoE, Qwen4Exp's
// HC+QSA+PLE+MoE, Inkling-2's looped ShortConv+RelAttn+MoE, Gemma 4's 512-wide heads and gpt-oss's MXFP4 MoE, at
// small, medium and wide row counts:
//   * total_bytes is what the carved buffers end at, aligned; the dry run's offsets (base == nullptr, anchored at 256)
//     are the live ones; every buffer starts 256-byte aligned, for every WorkspaceOpKind.
//   * Buffers in use at once never overlap, and those that share bytes on purpose do as stated (the MoE overlay, dead
//     loop_msg[0..3*R*H) reuse, the HC norm overlay, QSA index_proj and selections in slot a, PLE in slot a).
//   * The staging an option or the GPU adds (decode-once weights, a gated delta product's fusion=0 token set, NVFP4
//     whole-pass bf16 inputs) adds its bytes and no others.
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
using flyx::interfaces::op_sizing::kBufferAlignBytes;
using flyx::interfaces::op_sizing::kMoePrefillSliceRows;
using cuda::BufferSpan;
using cuda::moe_activation_bytes;
using cuda::moe_pair_floats;
using cuda::MoePairWidths;
using cuda::MoeStageSpec;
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

// Whether a generic step's experts and the blocks beside them take turns in one place.
bool experts_in_turn(const PrefillWorkspaceLayout& lay) {
  return lay.moe_gu.valid() && lay.moe_gu.offset == lay.proj.offset;
}

// Whether a buffer lies in the three loop messages a step reads no more.
bool in_dead_messages(const PrefillWorkspaceLayout& lay, const BufferSpan& buffer) {
  return lay.loop_msg.valid() && buffer.offset < lay.loop_msg.end();
}

// Check universal layout invariants: 256-byte alignment, a size that ends with the last buffer, and exact
// live-vs-dry pointer equivalence (live_ptr - base == dry_ptr - 256).
PrefillWorkspaceLayout verify_layout(const PrefillWorkspaceSpec& spec, const std::string& label,
                                     bool require_tight = true) {
  const PrefillWorkspaceLayout lay = cuda::layout_prefill_workspace(spec);
  check(lay.total_bytes % kBufferAlignBytes == 0, label + ": total_bytes is 256-byte aligned");
  if (spec.rows <= 0 || spec.kind == WorkspaceOpKind::embed)
    check(lay.total_bytes == 0, label + ": zero-sized op carves 0 bytes");

  // Verify live vs dry pointer arithmetic across every valid span.
  alignas(256) uint8_t fake_storage[256] = {};
  void* const fake_base = static_cast<void*>(fake_storage);
  const uintptr_t live_base = reinterpret_cast<uintptr_t>(fake_base);
  size_t last = 0;  // the end of the last buffer
  auto check_span = [&](const BufferSpan& s, const char* name, bool require_align256 = true) {
    last = std::max(last, s.end());
    if (!s.valid()) {
      check(s.ptr<uint8_t>(fake_base) == nullptr && s.ptr<uint8_t>(nullptr) == nullptr,
            label + "." + name + ": invalid span yields nullptr");
      return;
    }
    if (require_align256) {
      check(s.offset % kBufferAlignBytes == 0, label + "." + name + ": 256-byte aligned offset");
    }
    const uintptr_t p_live = reinterpret_cast<uintptr_t>(s.ptr<uint8_t>(fake_base));
    const uintptr_t p_dry = reinterpret_cast<uintptr_t>(s.ptr<uint8_t>(nullptr));
    check(p_live - live_base == s.offset, label + "." + name + ": live pointer offset exact");
    check(p_dry - uintptr_t(kBufferAlignBytes) == s.offset, label + "." + name + ": dry pointer offset exact");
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
  check_span(lay.gdn_pre, "gdn_pre");
  check_span(lay.gdp_pseudo, "gdp_pseudo");
  check_span(lay.gdp_out, "gdp_out", false);  // right after the pseudo set: 8-byte aligned, as gdn_chunk's out
  if (require_tight)
    check(WorkspaceCursor::align256(last) == lay.total_bytes,
          label + ": the size " + std::to_string(lay.total_bytes) + " ends with the last buffer, at " +
              std::to_string(last));
  return lay;
}

// What the tests state of a model to lay its passes out (the loader reads it off the bound blocks: RowNeeds).
struct ModelDims {
  int hidden = 0, k_max = 0, proj = 0, act = 0, q = 0, gdn_o = 0;
  int n_heads = 0, head_dim = 0;
  int gdn_nk = 0, gdn_nv = 0, gdn_dk = 0, gdn_dv = 0, gdn_updates = 1;
  int lora = 0, lora_part = 0;
  int cx = 0, ckv = 0;  // a block drafter's context rows
  bool q8_parts = false, need_glu = false, f32_rows = false;
  bool has_mtp = false, has_feats = false, has_global_attn = false;
  int qsa_n_heads = 0, qsa_head_dim = 0;
  int index_proj = 0, index_keep = 0;
  int dsa_heads = 0, dsa_dim = 0;
  int hc_streams = 0, ple_embed = 0, ple_input = 0;
  int moe_experts = 0, moe_topk = 0, moe_inter = 0, moe_latent = 0;
  MoePairWidths moe_pair{};
  bool moe_lora = false;
  bool mxfp4 = false;        // MXFP4 experts
  bool bf16_inputs = false;  // which take bf16 inputs
  bool pass_view = false;    // a whole chunk staged in bf16 (MXFP4 or bf16 experts)
};

// The buffers the kernels lay out themselves, whose sizes a spec states: near what the kernels take, and of no multiple
// of the alignment (the loader test holds the real ones).
size_t gemm_scratch(const PrefillWorkspaceSpec& s, int rows, int k_max) {
  return size_t(std::max(rows, FLYX_MAX_ROWS)) * size_t(k_max) * (s.f32_rows ? 9 : 5) + 1000;
}
size_t attention_part_floats(int rows, int n_heads, int head_dim) {
  return size_t(std::max(8 * std::min(rows, FLYX_MAX_ROWS), 2 * rows)) * size_t(n_heads) * size_t(head_dim + 2);
}
int lora_part_floats(int rank, int hidden) { return (hidden + 255) / 256 * rank; }
size_t a4_bytes(int rows, int k) { return size_t(rows) * size_t(k) * 9 / 8 + size_t(rows) * sizeof(float); }
constexpr size_t kTaskBytes = 12, kTaskCountBytes = 12;  // a task (one a pair at most); the classes' counts

// A gated delta pass's set, at least two chunks of tokens: the chunks' T and A, a row an update of values, keys and
// betas, and a token's query and g.
constexpr int kGdnChunk = 32;
size_t gdn_floats(int tokens, const ModelDims& d, int updates) {
  if (d.gdn_nk <= 0) return 0;
  const size_t t = size_t(std::max(tokens, 2 * kGdnChunk)), rows = t * size_t(updates), nv = size_t(d.gdn_nv);
  const size_t kd = size_t(d.gdn_nk) * size_t(d.gdn_dk), chunks = (rows + 2 * kGdnChunk - 2) / kGdnChunk;
  return chunks * nv * (kGdnChunk * kGdnChunk + 2 * kGdnChunk) + rows * (nv * size_t(d.gdn_dv) + kd + nv) +
         t * (kd + nv);
}

int attn_state_floats(int n_heads, int head_dim) { return n_heads * (head_dim + 8); }
int split_state_floats(int n_heads, int head_dim) { return n_heads * 4 * (head_dim + 40); }

PrefillWorkspaceSpec spec_of_dims(const ModelDims& d, int rows, WorkspaceOpKind kind, int stage_taps = 0) {
  PrefillWorkspaceSpec s;
  s.hidden = d.hidden;
  s.k_max = cuda::round_up_64(d.k_max);
  s.proj = d.proj;
  s.act = d.act;
  s.gdn_o = d.gdn_o;
  s.q = d.q;
  s.attn_state = attn_state_floats(d.n_heads, d.head_dim);
  s.split_state = split_state_floats(d.n_heads, d.head_dim);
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
  s.index_proj = std::max(d.index_proj, (1 + d.dsa_heads) * d.dsa_dim);
  s.index_keep = d.index_keep;
  s.moe_experts = d.moe_experts;
  s.moe_topk = d.moe_topk;
  s.moe_inter = d.moe_inter;
  s.moe_pair = d.moe_pair;
  if (d.moe_experts > 0) {
    s.moe_tasks_bytes = size_t(cuda::prefill_moe_rows(kind, rows, d.mxfp4)) * size_t(d.moe_topk) * kTaskBytes;
    s.moe_n_tasks_bytes = kTaskCountBytes;
  }
  s.moe_latent = d.moe_latent;
  s.part_floats = std::max(attention_part_floats(rows, d.n_heads, d.head_dim),
                           attention_part_floats(rows, d.qsa_n_heads, d.qsa_head_dim));
  s.gemm_scratch = gemm_scratch;
  (d.gdn_updates > 1 ? s.gdp_pseudo_floats : s.gdn_pre_floats) = gdn_floats(rows, d, d.gdn_updates);
  s.dflash_stage_taps = stage_taps;
  s.dflash_target_hidden = stage_taps > 0 ? d.hidden : 0;
  s.rows = rows;
  s.kind = kind;
  s.is_global = d.has_global_attn;
  s.op_moe_experts = d.moe_experts;
  s.moe_stage.hidden = d.hidden;
  s.moe_stage.moe_inter = d.moe_inter;
  s.moe_stage.moe_topk = d.moe_topk;
  s.moe_stage.moe_mxfp4 = d.mxfp4;
  s.moe_stage.moe_bf16 = d.bf16_inputs;
  s.moe_stage.moe_pass = true;
  s.moe_stage.stage_whole_pass = d.pass_view;
  s.moe_stage.moe_mmq_inputs =
      d.moe_experts > 0 ? std::max(size_t(d.hidden), size_t(d.moe_topk) * size_t(d.moe_inter)) : 0;
  return s;
}

// ---- Test 1: Dense Qwen3 / Muse-like models -----------------------------------------------------

void test_dense_qwen3_family() {
  ModelDims base{};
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
          ModelDims d = base;
          d.q8_parts = q8;
          d.f32_rows = f32_rows;
          d.need_glu = !q8;
          if (adapters) {
            d.lora = 3 * 16;
            d.lora_part = lora_part_floats(3 * 16, d.hidden);
          }
          // Decode-once weight staging: every layout of more than a round's rows holds it.
          const size_t codes = decode_once ? 24576ull * 4096 : 0, scales = codes / 32 * sizeof(float);
          const auto spec_of = [&](int rows, WorkspaceOpKind kind, int stage_taps = 0) {
            PrefillWorkspaceSpec s = spec_of_dims(d, rows, kind, stage_taps);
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
            const uint64_t staged =
                R > FLYX_MAX_ROWS ? WorkspaceCursor::align256(codes) + WorkspaceCursor::align256(scales) : 0;
            const auto lay_of = [&](WorkspaceOpKind kind, const char* name, int stage_taps = 0) {
              const PrefillWorkspaceLayout lay = verify_layout(spec_of(R, kind, stage_taps), tag + name);
              const size_t without = cuda::layout_prefill_workspace(spec_of_dims(d, R, kind, stage_taps)).total_bytes;
              check(lay.total_bytes == without + staged, tag + name + ": decode-once staging adds its bytes alone");
              return lay;
            };
            const PrefillWorkspaceLayout glay = lay_of(WorkspaceOpKind::generic, ".generic");
            std::string ov;
            check(pairwise_disjoint({to_range(glay.scratch, "scratch"), to_range(glay.w_stage_q8, "w_q8"),
                                     to_range(glay.w_stage_scale, "w_sc"), to_range(glay.lora, "lora"),
                                     to_range(glay.lora_part, "lora_part"), to_range(glay.proj, "proj"),
                                     to_range(glay.act, "act"), to_range(glay.h, "slot_b")},
                                    &ov),
                  tag + ": generic buffers disjoint (" + ov + ")");

            lay_of(WorkspaceOpKind::head, ".head");
            lay_of(WorkspaceOpKind::drafter_context, ".drafter_ctx", 4);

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
    ModelDims d{};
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
      verify_layout(spec_of_dims(d, R, WorkspaceOpKind::generic), "qwen35_gdn[R=" + std::to_string(R) + "]");
    }
  }

  // Three updates per token. The fused pass reuses the GDN output in slot b. With fusion=0 the token set and
  // all the pseudo-rows' outputs must fit in slot a alongside the pseudo set.
  {
    ModelDims d{};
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
      const PrefillWorkspaceSpec spec = spec_of_dims(d, R, WorkspaceOpKind::generic);
      const PrefillWorkspaceLayout lay = verify_layout(spec, tag);
      const size_t rg = size_t(std::max(R, 2 * kGdnChunk)), vd = 24 * 64;
      check(lay.gdp_pseudo.bytes == spec.gdp_pseudo_floats * sizeof(float) && lay.gdp_pseudo.offset == lay.act.offset,
            tag + ": the packed set fits at the start of slot a");
      check(lay.gdp_out.offset == lay.gdn_o.offset && lay.gdp_out.offset >= lay.gdp_pseudo.end() &&
                lay.gdp_out.bytes >= size_t(R) * vd * sizeof(float),
            tag + ": the token outputs fit in slot b");
      ModelDims one = d;
      one.gdn_updates = 1;
      const auto one_lay = cuda::layout_prefill_workspace(spec_of_dims(one, R, WorkspaceOpKind::generic));
      check(lay.total_bytes > one_lay.total_bytes,
            tag + ": the pseudo-rows are wider than one update's set");
      PrefillWorkspaceSpec spread = spec;
      spread.gdp_token_floats = gdn_floats(R, d, d.gdn_updates);
      spread.gdp_pseudo_floats = gdn_floats(int(3 * rg), d, 1);
      spread.gdp_out_floats = 3 * rg * vd;
      const PrefillWorkspaceLayout slay = verify_layout(spread, tag + ".fusion0");
      const size_t tok_bytes = WorkspaceCursor::align256(spread.gdp_token_floats * sizeof(float));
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
      ModelDims d{};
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
        const PrefillWorkspaceSpec spec = spec_of_dims(d, R, WorkspaceOpKind::generic);
        const PrefillWorkspaceLayout lay = verify_layout(spec, tag);
        check(experts_in_turn(lay) == with_moe, tag + ": the experts and the blocks beside them take turns");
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
          const size_t h_span_bytes = WorkspaceCursor::align256(size_t(R) * size_t(d.hidden) * sizeof(float));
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
    s.attn_state = attn_state_floats(nh, hd);
    s.split_state = split_state_floats(nh, hd);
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
      s.lora_part = lora_part_floats(3 * 16, s.hidden);
      s.lora_moe = true;
    }
    s.part_floats = attention_part_floats(R, nh, hd);
    s.gemm_scratch = gemm_scratch;
    s.loop_scratch_row_floats = 3 * (2 * size_t(s.max_loop_rank) + 2);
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
    const int mr = cuda::prefill_moe_rows(kind, R, /*moe_mxfp4=*/false);
    s.moe_tasks_bytes = size_t(mr) * size_t(s.moe_topk) * kTaskBytes;
    s.moe_n_tasks_bytes = kTaskCountBytes;
    if (!q8_mmq && !nvfp4_bf16 && R > FLYX_MAX_ROWS)
      s.moe_stage.a4_bytes = std::max(a4_bytes(mr, s.hidden), a4_bytes(mr * s.moe_topk, s.moe_inter));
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
          check(mlay.moe_group_rows == std::min(R, kMoePrefillSliceRows),
                tag + ".moe: non-MXFP4 compact MoE slices at kMoePrefillSliceRows");
          if (has_loop && !wide_kv) {
            check(in_dead_messages(alay, alay.act) && in_dead_messages(alay, alay.kv_conv) &&
                      in_dead_messages(mlay, mlay.attn_in) && in_dead_messages(mlay, mlay.proj),
                  tag + ": normal Inkling-2 dims reuse dead loop_msg[0..3)");
          }
          if (has_loop && wide_kv) {
            check(!in_dead_messages(alay, alay.act) && !in_dead_messages(alay, alay.kv_conv),
                  tag + ": wide act disables dead loop_msg reuse in rel_attn");
          }
        }
      }
    }

    // Also verify sequential (non-overlay) generic carve when rel_q > 0 && max_bank > 0 && max_loop_rank > 0.
    const PrefillWorkspaceSpec gspec =
        make_inkling_spec(R, WorkspaceOpKind::generic, true, true, false, true, false, true);
    const PrefillWorkspaceLayout glay = verify_layout(gspec, "inkling2_generic_seq[R=" + std::to_string(R) + "]");
    check(!experts_in_turn(glay) && glay.ctrl_cat.offset == glay.moe_gu.offset &&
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
      if (R > cuda::kMoeDefaultChunkRows) {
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
    ModelDims d{};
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
      d.pass_view = bf16_experts;
      for (int R : {1, 16, 17, 256, 1024, 4096, 8192}) {
        const std::string tag =
            "gemma4_hd512[bf16=" + std::to_string(bf16_experts) + ",R=" + std::to_string(R) + "]";
        verify_layout(spec_of_dims(d, R, WorkspaceOpKind::generic), tag);
      }
    }
  }

  // gpt-oss MXFP4 MoE (32 experts, top 4, inter 2880, hidden 2880; both Q8/MXFP8 inputs and bf16 inputs)
  for (bool bf16_inputs : {false, true}) {
    ModelDims d{};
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
    d.mxfp4 = true;
    d.pass_view = true;
    d.bf16_inputs = bf16_inputs;
    for (int R : {1, 16, 17, 256, 1024, 4096, 16384, 32768}) {
      const std::string tag =
          "gptoss_mxfp4[bf16_in=" + std::to_string(bf16_inputs) + ",R=" + std::to_string(R) + "]";
      const PrefillWorkspaceSpec spec = spec_of_dims(d, R, WorkspaceOpKind::generic);
      const PrefillWorkspaceLayout lay = verify_layout(spec, tag);
      check(lay.moe_stage.bf16 == bf16_inputs, tag + ": MXFP4 bf16_a flag exact");
      check(lay.moe_stage.chunk_rows == R, tag + ": MXFP4 takes whole pass chunk_rows");
    }
  }
}

}  // namespace

// ---- Test 5: NemoChonk's latent MoE (HC + MTP; latent experts beside an MLP) -----------------------------------

// A latent MoE's latent_in and latent_out: carved beside the kept MoE buffers, outside the overlay, R times
// the latent floats each; apart from both branches (the experts' buffers and the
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
      ModelDims d{};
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
      ModelDims plain = d;
      plain.moe_latent = 0;
      for (int R : {1, 3, 16, 17, 256, 4096, 16384}) {
        const std::string tag = std::string(sh.name) + "[latent=" + std::to_string(d.moe_latent) +
                                ",R=" + std::to_string(R) + "]";
        const PrefillWorkspaceLayout lay = verify_layout(spec_of_dims(d, R, WorkspaceOpKind::generic), tag);
        check(experts_in_turn(lay), tag + ": the MoE overlay");
        check(lay.index_proj.valid() == (sh.dsa_heads > 0) &&
                  (!sh.dsa_heads || (lay.index_proj.bytes == size_t(R) * (1 + sh.dsa_heads) * 128 * sizeof(float) &&
                                     lay.index_proj.offset >= lay.act.offset + size_t(R) * d.act * sizeof(float) &&
                                     lay.index_proj.end() <= lay.qbuf.offset)),
              tag + ": a DSA indexer's rows after the activations in slot a, before slot b");
        const size_t latent_bytes = size_t(R) * size_t(sh.latent) * sizeof(float);
        const size_t rows_bytes = WorkspaceCursor::align256(latent_bytes);  // what each takes of the workspace
        const size_t without =
            cuda::layout_prefill_workspace(spec_of_dims(plain, R, WorkspaceOpKind::generic)).total_bytes;
        if (!latent) {
          check(!lay.latent_in.valid() && !lay.latent_out.valid(), tag + ": no latent rows without a latent");
          continue;
        }
        check(lay.latent_in.valid() && lay.latent_out.valid() && lay.latent_in.bytes == latent_bytes &&
                  lay.latent_out.bytes == latent_bytes,
              tag + ": latent_in and latent_out of R * latent floats");
        check(lay.total_bytes == without + 2 * rows_bytes, tag + ": the latent rows add 2 R latent floats, aligned");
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
// write, a slice of any width at a time, fits what both layouts carve.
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
    MoePairWidths w;
    w.take(c.hidden, c.latent, c.inter, c.gateless, c.stages_up);
    const uint64_t raw = uint64_t(c.gateless ? c.inter : 2 * c.inter), out = uint64_t(c.latent ? c.latent : c.hidden);
    PrefillWorkspaceSpec s;
    s.hidden = c.hidden, s.k_max = 2 * c.hidden, s.proj = s.act = c.hidden;
    s.moe_experts = 128, s.moe_topk = K, s.moe_inter = c.inter, s.moe_latent = c.latent, s.moe_pair = w;
    s.moe_stage.hidden = c.hidden, s.moe_stage.moe_inter = c.inter, s.moe_stage.moe_topk = K;
    s.moe_stage.moe_pass = true;
    s.op_moe_experts = s.moe_experts;
    s.gemm_scratch = gemm_scratch;
    for (int R : {1, 15, 16, 17, 40, 56, 57, 256, 257, 8192, 16384, 16400}) {
      const std::string tag = std::string(c.name) + ", " + std::to_string(R) + " rows";
      check(moe_pair_floats(R, K, w, false) == uint64_t(R) * K * std::max(raw, out),
            tag + ": a round's set holds raw rows at any width");
      const uint64_t pass = moe_pair_floats(R, K, w, true);
      check(pass <= moe_pair_floats(R, K, w, false), tag + ": a pass's set within a round's");
      check(moe_activation_bytes(R, K, c.inter, w, false) == uint64_t(R) * K * c.inter * sizeof(float),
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
      check(moe_activation_bytes(R, K, c.inter, w, true) == activations,
            tag + ": the larger of staged rows and a narrow float32 tail");
      for (const WorkspaceOpKind kind : {WorkspaceOpKind::generic, WorkspaceOpKind::moe}) {
        s.rows = R, s.kind = kind;
        const PrefillWorkspaceLayout lay = cuda::layout_prefill_workspace(s);
        check(lay.moe_gu.bytes >= moe_pair_floats(lay.moe_group_rows, K, w, true) * sizeof(float),
              tag + ": the carve holds its slice's pairs");
        const uint64_t slice_bytes = moe_activation_bytes(lay.moe_group_rows, K, c.inter, w, true);
        check(lay.moe_act.bytes == slice_bytes,
              tag + ": the carve holds the activations for one slice");
      }
      // The attention rows sharing moe_act in the sequential layout are wider than staged activations, but
      // narrower than float32 ones.
      s.kind = WorkspaceOpKind::generic, s.rel_q = K * c.inter / 2;
      const PrefillWorkspaceLayout seq = cuda::layout_prefill_workspace(s);
      const uint64_t attention = uint64_t(R) * s.rel_q * sizeof(float);
      check(!experts_in_turn(seq) && seq.moe_gu.bytes == pass * sizeof(float) && seq.moe_act.bytes == activations &&
                seq.rel_q.bytes == attention && seq.rel_q.offset == seq.moe_act.offset &&
                seq.moe_pairs.offset >= std::max(seq.moe_act.end(), seq.rel_q.end()),
            tag + ": the sequential layout holds both activations and attention rows");
      s.rel_q = 0;
    }
  }
  // Blocks of a model together: the widest of each width, raw rows wherever one block writes them.
  MoePairWidths both;
  both.take(3072, 768, 4096, true, true);
  both.take(3072, 0, 704, false, false);
  check(both.out == 3072 && both.up == 4096 && both.pass_up == 1408, "a staged block beside a gated one");
  check(moe_activation_bytes(256, K, 4096, both, true) == 256 * K * 4096 * sizeof(float),
        "a mixed set of blocks keeps the full activation width");
  bool refused = false;
  try {
    moe_pair_floats(17, K, MoePairWidths{}, true);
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
  test_latent_moe_family();
  test_moe_pair_widths();
  return flyx::test::finish("prefill_workspace_layout_test");
}
