// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CUDA prefill workspace layout: single source of truth for buffer offsets, aliasing and sizing.
//
// Plain C++ (no CUDA headers) so both the CUDA runtime (state.cpp / pass_hooks.cpp) and pure-CPU unit tests
// exercise the exact same layout engine. Every prefill sizing query (carve_prefill_workspace dry mode,
// prefill_max_workspace_bytes, prefill_step_workspaces, step_preflight) and every live pointer bind
// (carve_prefill_workspace with base != nullptr) compute through layout_prefill_workspace(), guaranteeing
// byte-for-byte identity between measured budgets and carved pointers.
//
// The sizes of the buffers a kernel lays out itself (the GEMMs' scratch, a pass's FP4 planes, the experts' tasks, the
// loop controllers' sums, a gated delta pass's set) are the kernel's to say: they come in with the spec, which
// runtime/row_buffers.cpp fills from the kernels' own functions.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "backends/cuda/runtime/checked_size.h"
#include "core/interfaces/op_sizing.h"
#include "flyx/backend_abi.h"

namespace flyx::cuda {

namespace ws_sizing = flyx::interfaces::op_sizing;

// Class 1 (paged per-layer workspace): op-specific temporary workspace views over one fixed-VA or arena slice.
enum class WorkspaceOpKind : uint8_t { generic = 0, embed, rel_attn, moe, res_mix, head, tap, drafter_context };

constexpr size_t kNoWorkspaceOffset = std::numeric_limits<size_t>::max();

// Where a step's workspace holds a buffer.  One the step states but holds no bytes of (none()) is cleared in the step's
// RowBufs; one it says nothing of stays what it was there.
struct BufferSpan {
  size_t offset = kNoWorkspaceOffset;
  size_t bytes = 0;
  bool stated = false;

  static constexpr BufferSpan none() { return {kNoWorkspaceOffset, 0, true}; }
  constexpr bool valid() const { return offset != kNoWorkspaceOffset; }
  constexpr bool empty() const { return !valid() || bytes == 0; }
  constexpr size_t end() const { return valid() ? offset + bytes : 0; }
  // `n` bytes of it, `skip` bytes in.
  constexpr BufferSpan part(size_t skip, size_t n) const {
    return valid() && n > 0 ? BufferSpan{offset + skip, n, true} : none();
  }

  // Convert span offset to a typed pointer from `base`. When `base == nullptr` (dry layout probing with a
  // RowBufs* output), anchors offsets at kBufferAlignBytes (256) so valid spans remain non-null and 256-aligned.
  template <class T>
  T* ptr(void* base) const {
    if (!valid()) return nullptr;
    if (base) return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + offset);
    return reinterpret_cast<T*>(uintptr_t(ws_sizing::kBufferAlignBytes) + offset);
  }
};

// Takes buffers one after another, each at a multiple of 256 bytes.
struct WorkspaceCursor {
  size_t at = 0;

  static constexpr size_t align256(size_t bytes) {
    return size_t(ws_sizing::align_up(uint64_t(bytes), ws_sizing::kBufferAlignBytes));
  }

  BufferSpan take_bytes(size_t bytes) {
    if (bytes == 0) return BufferSpan::none();
    const size_t pos = at;
    at += align256(bytes);
    return {pos, bytes, true};
  }
  BufferSpan take_floats(size_t count) { return take_bytes(count * sizeof(float)); }
  BufferSpan take_ints(size_t count) { return take_bytes(count * sizeof(int)); }

  // Sets of buffers of which one is in use at a time (each a function that takes its own): all of them start here, and
  // what is taken next comes after the longest.
  template <class... Sets>
  void overlay(const Sets&... sets) {
    const size_t start = at;
    size_t longest = start;
    ((at = start, sets(), longest = std::max(longest, at)), ...);
    at = longest;
  }

  // Takes a set inside the first `bytes` bytes of a buffer whose own rows are read no more.  False where the set does
  // not fit there, or there is no such buffer: the caller takes it anew.
  template <class Set>
  bool reuse(const BufferSpan& dead, size_t bytes, const Set& set) {
    if (!dead.valid()) return false;
    const size_t next = at;
    at = dead.offset;
    set();
    const bool fits = at - dead.offset <= bytes;
    at = next;
    return fits;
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

// RowBufs::lora_part: the slices' sums of lora_down_rows (an adapter's first product) for up to these rows, which it
// may split over K (more rows: each block every slice, the same bits).
constexpr int kLoraEarlyRows = 128;

// A width K of the GEMMs' input rows in whole blocks of 64.
constexpr int round_up_64(int k) { return k > 0 ? (k + 63) / 64 * 64 : 0; }

// ---- MoE stage buffer layout (shared by prefill workspace & decode rounds) ----------------------

// Rows of a chunk of routed inputs where the experts' kernels stage a pass chunk by chunk.
constexpr int kMoeDefaultChunkRows = 256;

// The float32 rows a routed pair writes to the buffer its experts' gate|up GEMM and their down GEMM take in turn
// (RowBufs::moe_gu, MoeScratch::down_buf), the widest over a model's MoE blocks.
struct MoePairWidths {
  int out = 0;      // the experts' output: hidden, or a latent block's latent
  int up = 0;       // the raw gate|up rows: gate and up, or gateless experts' up alone
  int pass_up = 0;  // those of a prefill pass of more than FLYX_MAX_ROWS rows

  // One MoE block's.  stages_up: every such pass of its gate|up GEMM writes the activations in 8 bits to the
  // activations' buffer (MoeRun::act8_pass), no raw row.
  void take(int hidden, int latent, int inter, bool gateless, bool stages_up) {
    const int cols = gateless ? inter : 2 * inter;
    out = std::max(out, latent > 0 ? latent : hidden);
    up = std::max(up, cols);
    if (!stages_up) pass_up = std::max(pass_up, cols);
  }
};

// The floats of that buffer for `rows` rows.  A round writes raw gate|up rows at any width; a prefill pass counts them
// at up to FLYX_MAX_ROWS rows whatever pass_up is, as a pass or a last slice so narrow stages none.
inline size_t moe_pair_floats(int rows, int top_k, const MoePairWidths& w, bool prefill) {
  if (rows <= 0 || top_k <= 0) return 0;
  if (w.out <= 0 || w.up <= 0 || w.pass_up < 0 || w.pass_up > w.up)
    throw std::logic_error("moe_pair_floats: the widths of no MoE block");
  const size_t r = size_t(rows), narrow = size_t(std::min(rows, FLYX_MAX_ROWS));
  const size_t up = prefill ? std::max(r * size_t(w.pass_up), narrow * size_t(w.up)) : r * size_t(w.up);
  return size_t(top_k) * std::max(r * size_t(w.out), up);
}

// Where every up projection stages the down input, wide slices write one byte a value and one scale per 32
// values. Reserve the larger of Q8's float scales and MXFP8's byte scales with the down pass's 20-byte read
// margin. A final slice of up to FLYX_MAX_ROWS can still write float32 activations into the same buffer.
inline size_t moe_activation_bytes(int rows, int top_k, int inter, const MoePairWidths& w, bool prefill) {
  if (rows <= 0 || top_k <= 0 || inter <= 0) return 0;
  const size_t row = size_t(top_k) * size_t(inter);
  const size_t values = size_t(rows) * row;
  if (!prefill || w.pass_up || rows <= FLYX_MAX_ROWS) return values * sizeof(float);
  const size_t groups = (values + 31) / 32;
  const size_t staged = values + std::max(groups * sizeof(float), groups + 20);
  return std::max(staged, FLYX_MAX_ROWS * row * sizeof(float));
}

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
  size_t a4_bytes = 0;            // a prompt pass's NVFP4 expert inputs as two-term FP4 planes (sm_120a; 0: none)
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
  return (moe_mxfp4 || moe_pass) ? R : std::min(R, kMoeDefaultChunkRows);
}

inline MoeStageLayout compute_moe_stage_layout(const MoeStageSpec& s, int R, bool prefill) {
  MoeStageLayout st;
  if (R <= 0) return st;
  const size_t H = size_t(s.hidden), I = size_t(s.moe_inter), K = size_t(s.moe_topk);
  st.chunk_rows = moe_stage_chunk_rows(s.moe_mxfp4, s.moe_pass, R);
  const size_t chunk = size_t(st.chunk_rows);
  const size_t wide = s.stage_whole_pass ? chunk : std::min(chunk, size_t(kMoeDefaultChunkRows));
  st.elems = std::max(wide * H, wide * K * I);
  if (prefill && s.moe_nvfp4 && R > FLYX_MAX_ROWS && s.nvfp4_pass_bf16)
    st.elems = std::max({st.elems, size_t(R) * H, size_t(R) * K * I});
  st.q8_elems = std::max({st.elems, chunk * H, chunk * K * I,
                          prefill ? size_mul(size_t(R), s.moe_mmq_inputs) : size_t(0)});
  const size_t q8_a = WorkspaceCursor::align256(st.q8_elems);
  const size_t q8_d = WorkspaceCursor::align256((st.q8_elems + 31) / 32 * sizeof(float));
  const size_t q8_s = WorkspaceCursor::align256((st.q8_elems + 15) / 16 * sizeof(float));
  st.q8_d_at = q8_a;
  st.q8_s_at = q8_a + q8_d;
  st.bf16 = !s.moe_mxfp4 || s.moe_nvfp4 || s.moe_bf16;
  st.bytes = std::max({st.bf16 ? st.elems * sizeof(uint16_t) : size_t(0), q8_a + q8_d + q8_s, s.a4_bytes});
  st.a4 = s.a4_bytes > 0;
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
  MoePairWidths moe_pair{};  // RowNeeds::moe_pair
  int moe_latent = 0;  // the widest latent MoE's latent (RowNeeds::latent; 0: none): its latent_in and latent_out rows

  // The experts' staging, and their tasks and the classes' counts, for prefill_moe_rows(kind, rows, moe_mxfp4) rows.
  MoeStageSpec moe_stage{};
  size_t moe_tasks_bytes = 0, moe_n_tasks_bytes = 0;
  // The loop controllers' partial sums, floats a row of a round's (FLYX_MAX_ROWS).
  size_t loop_scratch_row_floats = 0;
  // The GEMMs' scratch for `rows` input rows of k_max values under this spec's q8, glu and f32_rows.
  size_t (*gemm_scratch)(const PrefillWorkspaceSpec& spec, int rows, int k_max) = nullptr;

  // Per-pass precomputed state & staging inputs.
  size_t part_floats = 0;               // prefill attention partials (prefill_part_floats)
  size_t gdn_pre_floats = 0;            // max GDN prefill chunk scratch floats across GDN states
  // A gated delta product's pseudo set in slot a. A fusion=0 pass that spreads into it puts the token set
  // before it and the pseudo-rows' outputs after it. The fused pass writes one output per token in slot b.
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

  // A gated delta pass's set; a gated delta product's pseudo set and outputs (PrefillWorkspaceSpec::gdp_pseudo_floats).
  BufferSpan gdn_pre{};
  BufferSpan gdp_pseudo{};
  BufferSpan gdp_out{};
};

// Lays out the workspace of one step of a pass.
class PrefillWorkspace {
 public:
  explicit PrefillWorkspace(const PrefillWorkspaceSpec& spec) : spec_(spec) {}

  PrefillWorkspaceLayout lay_out() {
    switch (spec_.kind) {
      case WorkspaceOpKind::embed: break;
      case WorkspaceOpKind::res_mix:
      case WorkspaceOpKind::tap: out_.h = rows(spec_.hidden); break;
      case WorkspaceOpKind::head: head(); break;
      case WorkspaceOpKind::rel_attn: rel_attention(); break;
      case WorkspaceOpKind::moe: moe(); break;
      case WorkspaceOpKind::drafter_context: drafter_context(); break;
      case WorkspaceOpKind::generic: generic(); break;
    }
    out_.total_bytes = cur_.at;
    return out_;
  }

 private:
  // A buffer of `width` floats for every row of the pass.
  BufferSpan rows(int width) { return cur_.take_floats(size_t(spec_.rows) * size_t(width)); }

  void head() {
    scratch(spec_.rows, spec_.hidden);
    out_.h = rows(spec_.hidden);
    adapters();
  }

  // A layer's relative attention.  The loop controller's messages come first, where the same layer's MoE step
  // expects them (moe), and the GEMMs' scratch right after.
  void rel_attention() {
    const int H = spec_.hidden;
    if (loops()) loop_messages();
    scratch(spec_.rows, spec_.has_loop ? std::max({2 * H, spec_.q, spec_.k_max}) : std::max(H, spec_.q));
    const auto outputs = [&] { out_.act = rows(spec_.act); };
    const auto projected = [&] { conv_rows(spec_.is_global); };
    // Three of the four messages are read no more once the inputs are mixed.
    const bool reused = cur_.reuse(out_.loop_msg, three_rows_bytes(), [&] {
      outputs();
      projected();
    });
    cur_.overlay(
        [&] {
          out_.proj = rows(spec_.proj);
          if (!reused) outputs();
        },
        [&] { out_.post_raw = rows(H); }, [&] { loop_control(); });
    cur_.overlay([&] { out_.qbuf = rows(spec_.q); }, [&] { out_.h = rows(H); });
    // The mixed inputs until the queries, keys and values are projected, then the attention's own buffers.
    cur_.overlay([&] { out_.attn_in = rows((spec_.is_global || spec_.has_loop ? 3 : 1) * H); },
                 [&] {
                   out_.part = cur_.take_floats(spec_.part_floats);
                   cur_.overlay([&] { out_.attn_state = rows(spec_.attn_state); }, [&] { split_state(); });
                   out_.rel_q = rows(spec_.rel_q);
                 });
    if (!reused) projected();
    adapters();
  }

  // A layer's experts beside relative attention.
  void moe() {
    const int H = spec_.hidden;
    if (loops()) loop_messages();
    scratch(spec_.rows, spec_.has_loop ? std::max(2 * H, spec_.k_max) : H);
    cur_.overlay([&] { experts(prefill_moe_rows(WorkspaceOpKind::moe, spec_.rows, spec_.moe_stage.moe_mxfp4)); },
                 [&] { loop_control(); });
    const auto router = [&] { out_.proj = rows(spec_.op_moe_experts > 0 ? spec_.op_moe_experts : spec_.moe_experts); };
    const auto inputs = [&] {
      out_.attn_in = rows(H);
      out_.h = rows(H);
    };
    const bool reused = cur_.reuse(out_.loop_msg, three_rows_bytes(), [&] {
      inputs();
      router();
    });
    if (!reused) router();
    routes();
    if (!reused) inputs();
    out_.post_raw = out_.attn_in;
    adapters();
  }

  void drafter_context() {
    scratch(prefill_scratch_rows(spec_.kind, spec_.rows, spec_.mtp, spec_.hc_streams), spec_.k_max);
    out_.cx = out_.act = rows(spec_.cx);
    out_.ckv = out_.proj = rows(spec_.ckv);
    out_.h = rows(spec_.hidden);
    out_.tap_stage = cur_.take_floats(size_t(std::min(spec_.rows, 256)) * size_t(spec_.dflash_stage_taps) *
                                      size_t(spec_.dflash_target_hidden));
  }

  // Every other step: one workspace any block of the model finds its buffers in.  A block's own rows lie in three
  // slots, which blocks use in turn: p (projections), a (activations, or a gated delta pass's set) and b (what
  // attention and the recurrences write).
  void generic() {
    const int H = spec_.hidden;
    const bool has_experts = spec_.moe_experts > 0, controlled = spec_.max_bank > 0 && spec_.max_loop_rank > 0;
    // The experts and the blocks beside them take turns too, where no buffer of the experts holds rows of attention.
    const bool in_turn = has_experts && spec_.rel_q == 0 && !controlled;
    if (controlled) loop_messages();
    scratch(prefill_scratch_rows(spec_.kind, spec_.rows, spec_.mtp, spec_.hc_streams), spec_.k_max);
    if (!in_turn) index_rows();
    adapters();
    if (spec_.max_bank > 0) out_.attn_in = rows(3 * H);
    if (controlled && !has_experts) loop_inputs();
    if (controlled) loop_sums();
    const auto relative = [&] {
      if (spec_.rel_q <= 0) return;
      out_.rel_q = rows(spec_.rel_q);
      conv_rows(true);
    };
    if (!has_experts) relative();
    if (spec_.rel_q > 0 || has_experts) out_.post_raw = rows(H);

    const auto slot_p = [&] {
      cur_.overlay([&] { out_.proj = rows(spec_.proj); },
                   [&] {
                     if (!spec_.mtp) return;
                     out_.mcat = cur_.take_floats(size_t(std::max(spec_.rows, spec_.hc_streams)) * 2 * size_t(H));
                     out_.mhn = rows(H);
                   },
                   [&] {
                     if (spec_.has_feats) out_.ckv = rows(spec_.ckv);
                   });
    };
    const auto slot_a_rows = [&] {
      cur_.overlay([&] { out_.act = rows(spec_.act); },
                   [&] {
                     if (spec_.mtp) out_.mx = rows(H);
                   },
                   [&] {
                     if (spec_.has_feats) out_.cx = rows(spec_.cx);
                   },
                   [&] {
                     if (spec_.ple_heads > 0) out_.ple_embed = rows(spec_.ple_embed);
                   },
                   [&] {
                     if (spec_.ple_heads > 0) out_.ple_input = rows(spec_.ple_input);
                   });
    };
    const auto slot_a = [&] { cur_.overlay(slot_a_rows, [&] { gated_delta_sets(); }); };
    const auto slot_b = [&] { cur_.overlay([&] { out_.gdn_o = rows(spec_.gdn_o); }, [&] { attention_rows(); }); };
    const auto hyper_norms = [&] { out_.hc_norm = rows(spec_.hc_streams * H); };

    if (in_turn) {
      out_.h = rows(H);
      routes();
      latent_rows();
      cur_.overlay([&] { experts(spec_.rows); },
                   [&] {
                     slot_p();
                     cur_.overlay(
                         [&] {
                           slot_a_rows();
                           hyper_norms();
                         },
                         [&] {
                           cur_.overlay(slot_a, [&] {
                             out_.act = rows(spec_.act);
                             index_rows();
                           });
                           slot_b();
                         });
                   });
    } else {
      if (has_experts) {
        routes();
        latent_rows();
        cur_.overlay([&] { expert_rows(spec_.rows); },
                     [&] {
                       if (controlled) loop_inputs();
                     });
        cur_.overlay([&] { expert_activations(spec_.rows); }, relative);
        expert_tasks(spec_.rows);
      }
      slot_p();
      slot_a();
      cur_.overlay(
          [&] {
            out_.h = rows(H);
            hyper_norms();
          },
          slot_b);
    }
    // A fused gated delta product's pass writes one output a token, as any other recurrence.
    if (spec_.gdp_pseudo_floats > 0 && spec_.gdp_out_floats == 0) out_.gdp_out = out_.gdn_o;
  }

  // ---- buffers several steps have

  void scratch(int input_rows, int widest_input) {
    out_.scratch_rows = input_rows;
    out_.scratch_k_max = std::max(64, std::min(round_up_64(spec_.k_max), round_up_64(widest_input)));
    out_.scratch = cur_.take_bytes(spec_.gemm_scratch(spec_, input_rows, out_.scratch_k_max));
    if (input_rows > FLYX_MAX_ROWS && spec_.decode_once_scales_bytes > 0) {  // codes may be none (in the blocks)
      out_.w_stage_q8 = cur_.take_bytes(spec_.decode_once_codes_bytes);
      out_.w_stage_scale = cur_.take_bytes(spec_.decode_once_scales_bytes);
    }
  }

  void adapters() {
    out_.lora = rows(spec_.lora);
    out_.lora_part = cur_.take_floats(size_t(std::min(spec_.rows, kLoraEarlyRows)) * size_t(spec_.lora_part));
  }

  bool loops() const { return spec_.has_loop && spec_.max_loop_rank > 0; }
  size_t three_rows_bytes() const { return 3 * size_t(spec_.rows) * size_t(spec_.hidden) * sizeof(float); }
  void loop_messages() { out_.loop_msg = rows(4 * spec_.hidden); }
  void loop_inputs() {
    out_.ctrl_cat = rows(2 * spec_.hidden);
    out_.ctrl_gf = rows(2 * spec_.hidden);
  }
  void loop_sums() {
    out_.ctrl_gate = rows(spec_.max_loop_rank);
    out_.ctrl_scratch =
        cur_.take_floats(size_t(std::min(spec_.rows, FLYX_MAX_ROWS)) * spec_.loop_scratch_row_floats);
  }
  void loop_control() {
    if (!loops()) return;
    loop_inputs();
    loop_sums();
  }

  void conv_rows(bool global) {
    out_.sink = rows(spec_.sink);
    out_.kv_conv = rows(2 * spec_.kv_dim);
    out_.kv_dyn = rows(global ? 2 * spec_.kv_dyn : 0);
  }

  void index_rows() {
    out_.index_proj = rows(spec_.index_proj);
    out_.index_selected = cur_.take_ints(size_t(spec_.rows) * size_t(spec_.index_keep));
  }

  void split_state() {
    out_.split_state = cur_.take_floats(2 * size_t(std::min(spec_.rows, FLYX_MAX_ROWS)) * size_t(spec_.split_state));
  }

  // The queries, then the partials and the states of the kernels that read them.
  void attention_rows() {
    out_.qbuf = rows(spec_.q);
    const auto state = [&] { out_.attn_state = rows(spec_.attn_state); };
    const auto partials = [&] { out_.part = cur_.take_floats(spec_.part_floats); };
    if (spec_.max_rel_extent > 0 && spec_.attn_state > 0) {  // the state is read beside the partials
      partials();
      cur_.overlay(state, [&] { split_state(); });
    } else {
      cur_.overlay(state, [&] {
        partials();
        split_state();
      });
    }
  }

  void gated_delta_sets() {
    cur_.overlay([&] { out_.gdn_pre = cur_.take_floats(spec_.gdn_pre_floats); },
                 [&] {
                   cur_.take_floats(spec_.gdp_token_floats);  // the product's token set (gdn_pre, which is no shorter)
                   const size_t pseudo = spec_.gdp_pseudo_floats * sizeof(float);
                   const size_t outputs = spec_.gdp_out_floats * sizeof(float);
                   const BufferSpan set = cur_.take_bytes(pseudo + outputs);
                   out_.gdp_pseudo = set.part(0, pseudo);
                   out_.gdp_out = set.part(pseudo, outputs);
                 });
  }

  // ---- the experts

  // Which experts each row takes, and by what weights.
  void routes() {
    const size_t pairs = size_t(spec_.rows) * size_t(spec_.moe_topk);
    out_.moe_idx = cur_.take_ints(pairs);
    out_.lora_ids = cur_.take_ints(spec_.lora_moe ? pairs : 0);
    out_.moe_w = cur_.take_floats(pairs);
  }

  // A latent MoE's latent_down rows and routed sum, live from latent_down to latent_up.
  void latent_rows() {
    out_.latent_in = rows(spec_.moe_latent);
    out_.latent_out = rows(spec_.moe_latent);
  }

  void experts(int pass_rows) {
    expert_rows(pass_rows);
    expert_activations(pass_rows);
    expert_tasks(pass_rows);
  }
  void expert_rows(int pass_rows) {
    out_.moe_gu = cur_.take_floats(moe_pair_floats(pass_rows, spec_.moe_topk, spec_.moe_pair, /*prefill=*/true));
  }
  void expert_activations(int pass_rows) {
    out_.moe_act = cur_.take_bytes(
        moe_activation_bytes(pass_rows, spec_.moe_topk, spec_.moe_inter, spec_.moe_pair, /*prefill=*/true));
  }
  void expert_tasks(int pass_rows) {
    out_.moe_pairs = cur_.take_ints(size_t(pass_rows) * size_t(spec_.moe_topk));
    out_.moe_tasks = cur_.take_bytes(spec_.moe_tasks_bytes);
    out_.moe_n_tasks = cur_.take_bytes(spec_.moe_n_tasks_bytes);
    out_.moe_stage = compute_moe_stage_layout(spec_.moe_stage, pass_rows, /*prefill=*/true);
    out_.moe_stage_buf = cur_.take_bytes(out_.moe_stage.bytes);
    out_.moe_group_rows = pass_rows;
  }

  const PrefillWorkspaceSpec& spec_;
  PrefillWorkspaceLayout out_;
  WorkspaceCursor cur_;
};

// The one layout of every kind of step's workspace: the offsets of its buffers and its size.
inline PrefillWorkspaceLayout layout_prefill_workspace(const PrefillWorkspaceSpec& spec) {
  return spec.rows > 0 ? PrefillWorkspace(spec).lay_out() : PrefillWorkspaceLayout{};
}

}  // namespace flyx::cuda
