// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Shared op-sizing formulas between models/ and backends/ (plain C++, no vendor headers).
//
// Every scratch, state, ring, and staging size here is derived from element types, tensor dimensions, and row counts,
// matching the backend's own kernel sizing formulas so models/ never hardcodes magic byte counts that can drift from
// backends/.  As the CUDA backend integrates this header, its local copies delegate here so there is one source of
// truth across the DLL boundary (see MODEL_TREE.md, Shared Op-Sizing Proposal).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"

namespace flyx::interfaces::op_sizing {

// Alignment and rounding helpers (matching backends/cuda/kernels/common/launch.cu & runtime/state.cpp).
constexpr uint64_t kBufferAlignBytes = 256;
constexpr uint64_t kFloatAlignElems = kBufferAlignBytes / sizeof(float);  // 64 floats = 256 bytes

constexpr uint64_t align_up(uint64_t value, uint64_t align) {
  return align > 0 ? (value + align - 1) / align * align : value;
}

constexpr int round_up_64(int k) { return k > 0 ? (k + 63) / 64 * 64 : 0; }

// ---- element sizing from flyx_dtype ---------------------------------------------------------

// Logical bytes per element for a dense or block-quantized dtype (mirrors core/plan/speed_table.h dtype_bytes).
inline double dtype_element_bytes(flyx_dtype dtype) {
  const int32_t values = flyx_block_values(int32_t(dtype));
  const int32_t bytes = flyx_block_bytes(int32_t(dtype));
  if (values > 0 && bytes > 0) return double(bytes) / double(values);
  switch (dtype) {
    case FLYX_DT_BF16:
    case FLYX_DT_F16: return 2.0;
    case FLYX_DT_F32:
    case FLYX_DT_I32:
    case FLYX_DT_U32: return 4.0;
    case FLYX_DT_F64:
    case FLYX_DT_I64: return 8.0;
    case FLYX_DT_U8:
    case FLYX_DT_F8E4M3: return 1.0;
    case FLYX_DT_NVFP4: return 0.5 + 1.0 / 16.0;  // 4-bit E2M1 codes + 1-byte E4M3 scale per 16 values
    default: return 0.0;
  }
}

// Exact integer byte count for a dense tensor of `elements` elements of `dtype`.
inline uint64_t dense_tensor_bytes(uint64_t elements, flyx_dtype dtype) {
  switch (dtype) {
    case FLYX_DT_U8:
    case FLYX_DT_F8E4M3: return elements;
    case FLYX_DT_BF16:
    case FLYX_DT_F16: return elements * 2ull;
    case FLYX_DT_F32:
    case FLYX_DT_I32:
    case FLYX_DT_U32: return elements * 4ull;
    case FLYX_DT_F64:
    case FLYX_DT_I64: return elements * 8ull;
    default: {
      const int32_t bv = flyx_block_values(int32_t(dtype));
      const int32_t bb = flyx_block_bytes(int32_t(dtype));
      if (bv > 0 && bb > 0) return ((elements + uint64_t(bv) - 1) / uint64_t(bv)) * uint64_t(bb);
      return uint64_t(std::ceil(double(elements) * dtype_element_bytes(dtype)));
    }
  }
}

// ---- GEMM staging scratch (mirrors backends/cuda/kernels/common/launch.cu:28-184) -----------

// Split-K partial sums for >16-row Q8 prefill GEMMs: 6 Mi floats = 24 MiB (launch.cu:33).
constexpr uint64_t kQ8PrefillPartsFloats = uint64_t(6) << 20;
// Tile counters for >16-row Q8 prefill GEMMs (kernels.cuh:272).
constexpr uint64_t kQ8PrefillTiles = 4096;
// Max columns for a split round GEMM launch (launch.cu:36).
constexpr uint64_t kRoundPartsColumns = 36864;
// Max columns for a side-stream split launch (kernels.cuh:371).
constexpr uint64_t kSideStreamColumns = 2048;

// Stride in bf16 elements between the 3 skinny-GEMM planes when placed first in scratch (launch.cu:56-60).
inline uint64_t gemm_plane_gap_elems(int k) {
  constexpr uint64_t kLeast = uint64_t(512) << 10;
  constexpr uint64_t kStep = uint64_t(256) << 10;
  const uint64_t rows16 = uint64_t(FLYX_MAX_ROWS) * uint64_t(std::max(k, 0)) * sizeof(uint16_t);
  return std::max(kLeast, align_up(rows16, kStep)) / sizeof(uint16_t);
}

// Exact layout sizing of GEMM staging scratch (mirrors lay_out in backends/cuda/kernels/common/launch.cu:92-184).
// Handles both prefill (> FLYX_MAX_ROWS) and decode (<= FLYX_MAX_ROWS) branches without hardcoding a single constant.
inline uint64_t gemm_scratch_bytes(int rows, int k_max, bool q8_parts = true, bool f32_rows = false,
                                   bool need_glu = false, bool need_q4 = false, bool planes_staged = true,
                                   uint64_t planes_at = 0) {
  if (rows <= 0 || k_max <= 0) return 0;
  const uint64_t km = uint64_t(std::max(64, round_up_64(k_max)));
  const uint64_t r = uint64_t(rows);
  const uint64_t planes_rows = std::min<uint64_t>(r, FLYX_MAX_ROWS);

  struct Cursor {
    uint64_t at = 0;
    void take(uint64_t count, uint64_t elem_bytes, uint64_t align) {
      at = align_up(at, align);
      at += count * elem_bytes;
    }
  };

  Cursor c{0};
  const bool first = !planes_staged;
  const uint64_t planes_gap = first ? 0 : planes_rows * km;
  const uint64_t planes_elems = 2 * (first ? gemm_plane_gap_elems(int(km)) : planes_gap) + planes_rows * km;
  if (first) {
    c.at += planes_at;
    c.take(planes_elems, sizeof(uint16_t), kBufferAlignBytes);
  }
  // Dedicated zeroed tile counters and per-row scales (launch.cu:106-114).
  c.take(align_up(std::max<uint64_t>(r, FLYX_MAX_ROWS), 4), sizeof(float), 16);
  c.take(kRoundPartsColumns / 8, sizeof(int32_t), 16);
  if (rows > FLYX_MAX_ROWS && q8_parts) c.take(kQ8PrefillTiles, sizeof(int32_t), 16);
  if (q8_parts) c.take(kSideStreamColumns / 8, sizeof(int32_t), 16);
  const uint64_t work = align_up(c.at, kBufferAlignBytes);

  // Branch 1: 8-bit block-weight staging + either >16-row q8_parts OR <=16-row round staging (launch.cu:120-148).
  Cursor cq{work};
  const uint64_t q8_elems = std::max<uint64_t>(r, FLYX_MAX_ROWS) * km;
  cq.take(q8_elems, sizeof(int8_t), kBufferAlignBytes);
  cq.take(q8_elems / 32, sizeof(float), 16);
  const uint64_t q_tail = align_up(cq.at, kBufferAlignBytes);

  Cursor cb{q_tail};
  if (rows > FLYX_MAX_ROWS && q8_parts) cb.take(kQ8PrefillPartsFloats, sizeof(float), kBufferAlignBytes);

  Cursor ca{q_tail};
  if (!first) ca.take(planes_elems, sizeof(uint16_t), kBufferAlignBytes);
  const uint64_t pairs_elems = uint64_t(rows < 8 ? 2 * rows : FLYX_MAX_ROWS) * km;
  ca.take(pairs_elems, sizeof(uint16_t), kBufferAlignBytes);
  ca.take(km, sizeof(float), 16);                                       // q8_sums
  ca.take(uint64_t(FLYX_MAX_ROWS) * km / 32, sizeof(float), 256);       // q8_glu_scale
  ca.take(km, sizeof(float), 256);                                      // q8_glu_sums
  ca.take(uint64_t(FLYX_MAX_ROWS) * km, sizeof(int8_t), 256);           // q8_glu
  if (q8_parts) {
    ca.take(uint64_t(4) * FLYX_MAX_ROWS * kRoundPartsColumns, sizeof(float), kBufferAlignBytes);  // round_parts
    ca.take(uint64_t(4) * FLYX_MAX_ROWS * kSideStreamColumns, sizeof(float), kBufferAlignBytes);  // side_parts
  }
  uint64_t end = std::max(cb.at, ca.at);

  // Branch 2: >16-row bf16 / NVFP4 / non-Q8 block staging (launch.cu:151-176).
  if (rows > FLYX_MAX_ROWS) {
    const uint64_t abuf_elems = r * km;
    Cursor cc{work};
    cc.take(abuf_elems, sizeof(uint16_t), kBufferAlignBytes);
    const uint64_t c_tail = align_up(cc.at, kBufferAlignBytes);
    Cursor cblk{c_tail};
    cblk.take(abuf_elems / 16, sizeof(float), 16);  // run_sums
    Cursor cfp{c_tail};
    if (need_q4 || f32_rows) {
      cfp.take(abuf_elems / 2, sizeof(uint8_t), kBufferAlignBytes);
      cfp.take(abuf_elems / 16, sizeof(uint8_t), kBufferAlignBytes);
      cfp.take(r, sizeof(float), kBufferAlignBytes);
    }
    if (need_glu || f32_rows) cfp.take(abuf_elems, sizeof(uint16_t), kBufferAlignBytes);
    if (f32_rows) {
      cfp.take(abuf_elems, sizeof(float), kBufferAlignBytes);
      cfp.take(r, sizeof(float), kBufferAlignBytes);
    }
    end = std::max(end, std::max(cblk.at, cfp.at));
  }
  return align_up(end, kBufferAlignBytes);
}

// ---- Attention scratch (mirrors attention.cu:1080, kernels.cuh:1138,1557, state.cpp:465,760) -

constexpr int kPrefillAttentionSplits = 8;   // backends/cuda/backend.h:1374
constexpr int kRoundAttentionSplits = 64;    // backends/cuda/kernels/kernels.cuh:1138
constexpr int kQsaDecodeSplits = 32;         // backends/cuda/kernels/kernels.cuh (kQsaDecodeSplits)
constexpr int kFlashStateExtraFloats = 8;    // backends/cuda/kernels/kernels.cuh:1557 (M, L, pad)
constexpr int kRelAttnFlashMaxDRel = 64;     // backends/cuda/runtime/state.cpp:759

inline uint64_t attention_partial_floats(int rows, int n_heads, int head_dim, int splits) {
  if (rows <= 0 || n_heads <= 0 || head_dim <= 0 || splits <= 0) return 0;
  return uint64_t(rows) * uint64_t(n_heads) * uint64_t(splits) * uint64_t(head_dim + 2);
}

inline uint64_t attention_partial_bytes(int rows, int n_heads, int head_dim, int splits) {
  return attention_partial_floats(rows, n_heads, head_dim, splits) * sizeof(float);
}

inline uint64_t rel_attention_partial_bytes(int rows, int n_heads, int head_dim, int d_rel, bool prefill) {
  const int splits = prefill ? kPrefillAttentionSplits : kRoundAttentionSplits;
  const int part_rows = (prefill && d_rel <= kRelAttnFlashMaxDRel) ? std::min(rows, FLYX_MAX_ROWS) : rows;
  return attention_partial_bytes(part_rows, n_heads, head_dim, splits);
}

inline uint64_t flash_state_floats(int head_dim) {
  return head_dim > 0 ? uint64_t(head_dim + kFlashStateExtraFloats) : 0;
}

// Split-window carry state per head (mirrors kSplitStateFloats in backends/cuda/kernels/kernels.cuh:1527).
inline uint64_t split_state_floats(int head_dim) { return head_dim > 0 ? 4ull * uint64_t(head_dim + 40) : 0; }

// Chunked GDN prefill scratch floats (mirrors GdnBufs::prefill(max(R, 64), gd).floats() in kernels.cuh:1728-1748).
// T and A are stored as bf16 (kGdnChunkSize^2 floats total) plus fp32 gam and beta (2 * kGdnChunkSize floats).
constexpr int kGdnChunkSize = 32;
inline uint64_t gdn_prefill_floats(int rows, int nk, int nv, int dk, int dv) {
  if (rows <= 0 || nk <= 0 || nv <= 0 || dk <= 0 || dv <= 0) return 0;
  const uint64_t rg = uint64_t(std::max(rows, 2 * kGdnChunkSize));
  const uint64_t max_chunks = (rg + 2ull * kGdnChunkSize - 2ull) / uint64_t(kGdnChunkSize);
  const uint64_t o_v = max_chunks * uint64_t(nv) * (uint64_t(kGdnChunkSize) * kGdnChunkSize + 2ull * kGdnChunkSize);
  return o_v + rg * (uint64_t(nv) * uint64_t(dv) + 2ull * uint64_t(nk) * uint64_t(dk) + 2ull * uint64_t(nv));
}

// Decode-once Q8 weight staging sub-block size (mirrors gemm_blocks_decode_once_sub in gemm_blocks_decode_once.cu).
inline int decode_once_sub(int dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_IQ3_XXS:
    case FLYX_DT_GGML_IQ3_S:
    case FLYX_DT_GGML_IQ4_XS:
    case FLYX_DT_GGML_IQ2_XXS:
    case FLYX_DT_GGML_IQ1_S: return 32;
    case FLYX_DT_GGML_IQ2_S:
    case FLYX_DT_GGML_IQ2_XS:
    case FLYX_DT_GGML_Q3_K:
    case FLYX_DT_GGML_IQ1_M: return 16;
    default: return 0;
  }
}

// ---- MoE scratch (mirrors kernels.cuh:2470-2479, moe_w4a4.cu:466, state.cpp:348-380,936) ----

constexpr int kMoeA4Terms = 2;                                // kernels.cuh:2539
constexpr uint64_t kMoeTaskBytes = 3 * sizeof(int32_t);       // struct MoeTask { int expert, p0, nb; } (kernels.cuh:2470)
constexpr int kMoeTaskClasses = 3;                            // kernels.cuh:2479
constexpr int kMoeDefaultChunkRows = 256;                     // state.cpp:346
constexpr int kMoePrefillSliceRows = 16384;                   // state.cpp:935 & layers.cpp wide MoE prefill slice

// NVFP4 W4A4 two-term input plane staging (mirrors moe_a4_bytes in backends/cuda/kernels/moe_w4a4.cu:466-469).
inline uint64_t moe_a4_stage_bytes(int rows, int k) {
  if (rows <= 0 || k <= 0) return 0;
  const uint64_t codes = uint64_t(kMoeA4Terms) * uint64_t(rows) * uint64_t(k / 2);
  const uint64_t scales = uint64_t(kMoeA4Terms) * uint64_t(rows) * uint64_t(k / 16);
  return align_up(codes, kBufferAlignBytes) + align_up(scales, kBufferAlignBytes) + uint64_t(rows) * sizeof(float);
}

// Q8 MMQ / block-weight MoE input staging (mirrors q8_a + q8_d + q8_s in state.cpp:372-375).
inline uint64_t moe_q8_stage_bytes(uint64_t elems) {
  if (elems == 0) return 0;
  const uint64_t q8_a = align_up(elems, kBufferAlignBytes);
  const uint64_t q8_d = align_up(((elems + 31) / 32) * sizeof(float), kBufferAlignBytes);
  const uint64_t q8_s = align_up(((elems + 15) / 16) * sizeof(float), kBufferAlignBytes);
  return q8_a + q8_d + q8_s;
}

inline uint64_t moe_bf16_stage_bytes(uint64_t elems) { return elems * sizeof(uint16_t); }

// MoE input stage bytes for a single MoE leaf (mirrors moe_stage_size in state.cpp:348-380).
// When expert_dtype is FLYX_DT_GGML_NVFP4 / FLYX_DT_NVFP4 (and !use_q8_mmq), prefill uses moe_a4_stage_bytes on
// sm_120a (W4A4) vs chunk-256 bf16/q8; when expert_dtype is Q8_0/block MMQ (or unknown in synthetic layouts),
// prefill uses moe_q8_stage_bytes over the full pass; decode uses bf16 over R rows.
inline uint64_t moe_stage_bytes(int rows, int hidden, int top_k, int inter, bool prefill,
                                flyx_dtype expert_dtype = FLYX_DT_GGML_Q8_0, bool force_q8_mmq = false) {
  if (rows <= 0 || hidden <= 0 || top_k <= 0 || inter <= 0) return 0;
  const uint64_t r = uint64_t(rows), h = uint64_t(hidden), tk = uint64_t(top_k), i = uint64_t(inter);
  const uint64_t max_row_elems = std::max(h, tk * i);
  if (!prefill || rows <= FLYX_MAX_ROWS) {
    const uint64_t elems = r * max_row_elems;
    return std::max(moe_bf16_stage_bytes(elems), moe_q8_stage_bytes(elems));
  }
  const bool is_nvfp4 = (expert_dtype == FLYX_DT_NVFP4 || expert_dtype == FLYX_DT_GGML_NVFP4);
  if (is_nvfp4 && !force_q8_mmq) {
    const uint64_t chunk = uint64_t(std::min(rows, kMoeDefaultChunkRows));
    const uint64_t chunk_elems = chunk * max_row_elems;
    const uint64_t a4 = std::max(moe_a4_stage_bytes(rows, hidden), moe_a4_stage_bytes(rows * top_k, inter));
    return std::max({moe_bf16_stage_bytes(chunk_elems), moe_q8_stage_bytes(chunk_elems), a4});
  }
  const uint64_t pass_elems = r * max_row_elems;
  const uint64_t chunk_bf16 = uint64_t(std::min(rows, kMoeDefaultChunkRows)) * max_row_elems;
  return std::max(moe_bf16_stage_bytes(chunk_bf16), moe_q8_stage_bytes(pass_elems));
}

// MoE pairs + compacted tasks + task class counts (mirrors state.cpp:780,936-939 & kernels.cuh:2470-2479).
inline uint64_t moe_pairs_and_tasks_bytes(int rows, int top_k) {
  if (rows <= 0 || top_k <= 0) return 0;
  const uint64_t pairs = uint64_t(rows) * uint64_t(top_k);
  return align_up(pairs * sizeof(int32_t), kBufferAlignBytes) +
         align_up(pairs * kMoeTaskBytes, kBufferAlignBytes) +
         align_up(uint64_t(kMoeTaskClasses) * sizeof(int32_t), kBufferAlignBytes);
}

// Room for the compacted tasks of `pairs` (row, expert) pairs over n_experts, on any GPU (mirrors moe_task_room in
// backends/cuda/kernels/moe_mxfp4_bf16.cu: a task a pair, or the bf16 MXFP4 passes' two classes, experts of up to 112
// rows in tasks of 32 and the others in tasks of 128, where the GPU's table takes them).
inline uint64_t moe_task_room_bound(int pairs, int n_experts) {
  if (pairs <= 0) return 0;
  const int k_max = std::min(n_experts, pairs);
  const int tasks_of_32 = std::min(4 * k_max, pairs / 32 + k_max);
  const int tasks_of_128 = pairs / 128 + std::min(n_experts, pairs / 113);
  return uint64_t(std::max(pairs, tasks_of_32 + tasks_of_128));
}

// The expert formats of a model's routed MoE blocks that size their input stage (RowNeeds in
// backends/cuda/runtime/state.cpp).
struct MoeStageFormats {
  bool mxfp4_only = false;   // every MoE block's experts MXFP4 (gpt-oss's): RowNeeds::moe_mxfp4
  bool nvfp4 = false;        // NVFP4 experts in some block: chunks of 256 rows, a prompt pass's FP4 input planes
  bool bf16_inputs = false;  // MXFP4 experts taking bf16 inputs (FLYX_ACT_BF16): RowNeeds::moe_bf16
  bool pass_view = false;    // some block's kernels stage a whole chunk in bf16 (stage_pass_block: MXFP4 or bf16 experts)
};

// The MoE input stage of a prefill workspace of `rows` rows in the generic (non-compact) carve, every block's
// largest (mirrors moe_stage_size in backends/cuda/runtime/state.cpp; a prompt pass's 8-bit inputs counted at a whole
// pass's rows, the most moe_mmq_inputs asks).
inline uint64_t generic_moe_stage_bytes(int rows, int hidden, int top_k, int inter, const MoeStageFormats& f) {
  if (rows <= 0 || hidden <= 0 || top_k <= 0 || inter <= 0) return 0;
  const uint64_t r = uint64_t(rows);
  const uint64_t row_elems = std::max(uint64_t(hidden), uint64_t(top_k) * uint64_t(inter));
  const uint64_t chunk = f.nvfp4 ? std::min<uint64_t>(r, kMoeDefaultChunkRows) : r;  // moe_chunk_rows
  const uint64_t wide = f.pass_view ? chunk : std::min<uint64_t>(chunk, kMoeDefaultChunkRows);
  uint64_t elems = wide * row_elems;
  uint64_t a4 = 0;
  if (f.nvfp4 && rows > FLYX_MAX_ROWS) {  // the FP4 planes (moe_nvfp4=2 on sm_120a), else the pass's bf16 rows
    a4 = std::max(moe_a4_stage_bytes(rows, hidden), moe_a4_stage_bytes(rows * top_k, inter));
    elems = std::max(elems, r * row_elems);
  }
  const uint64_t q8_elems = std::max(elems, r * row_elems);
  const bool bf16_view = !f.mxfp4_only || f.nvfp4 || f.bf16_inputs;
  return std::max({bf16_view ? moe_bf16_stage_bytes(elems) : 0, moe_q8_stage_bytes(q8_elems), a4});
}

// LoRA down-projection split-K partial buffer floats (mirrors lora_down_part_floats in gemm.cu:548).
constexpr int kLoraSliceK = 256;
inline int lora_down_part_floats(int n, int k, int rows = 1) {
  if (n <= 0 || k <= 0 || rows <= 0) return 0;
  return ((k + kLoraSliceK - 1) / kLoraSliceK) * n * rows;
}

// Exact workspace bytes for WorkspaceOpKind::generic on standard linear-residual transformer/GDN models
// (mirrors carve_prefill_workspace generic branch in backends/cuda/runtime/state.cpp:1007-1175).
struct GenericWorkspaceDims {
  int hidden = 0;
  int k_max = 0;
  int proj = 0;
  int act = 0;
  int q = 0;
  int gdn_o = 0;
  int n_heads = 0;
  int head_dim = 0;
  int gdn_nk = 0;
  int gdn_nv = 0;
  int gdn_dk = 0;
  int gdn_dv = 0;
  int lora = 0;
  int lora_part = 0;
  int cx = 0;
  int ckv = 0;
  uint64_t decode_once_codes_bytes = 0;
  uint64_t decode_once_scales_bytes = 0;
  bool q8_parts = false;
  bool need_glu = false;
  bool f32_rows = false;
  bool has_mtp = false;
  bool has_feats = false;
  bool has_global_attn = false;
  // Indexed (QSA) attention: n_heads/head_dim of the largest attention block with an indexer state, and its
  // projection width (1 + index_heads) * index_dim.  The backend reserves kQsaDecodeSplits partials for such a block
  // in a prefill pass (prefill_part_floats), past the flash base; beside the MoE overlay index_proj sits in slot a
  // right after rows * act (otherwise in the prefix); 0: no indexed attention.
  int qsa_n_heads = 0;
  int qsa_head_dim = 0;
  int index_proj = 0;
  // Hyper-connection residual streams (0: none).  Beside an MTP the backend stages GEMM inputs for at least this
  // many rows (state.cpp's scratch_rows): its draft projects the streams together, even past a pass of fewer rows.
  // In a prefill pass the HC norm (rows x streams x hidden) sits after non-GDN slot a beside the MoE overlay (h
  // apart, overlaying GDN/attention) or past h in slot b otherwise; a round keeps it in its session arena
  // (alloc_rows), not here.
  int hc_streams = 0;
  // Per-layer embeddings (RowNeeds::ple_embed, ple_input; 0: none): in a prefill pass the embedded rows and the
  // conv's input rows share slot a with the activations; a round holds both in sequence after the GEMM staging.
  int ple_embed = 0;
  int ple_input = 0;
  // Routed MoE blocks (gpt-oss's): RowNeeds::moe_experts, moe_topk, moe_inter, lora_moe and the stage's formats.
  int moe_experts = 0;
  int moe_topk = 0;
  int moe_inter = 0;
  bool moe_lora = false;
  MoeStageFormats moe_stage{};
};

// The rows a pass's GEMM staging holds (state.cpp's scratch_rows): its own, or the HC streams beside an MTP.
inline int scratch_rows(int rows, const GenericWorkspaceDims& d) {
  return d.has_mtp && d.hc_streams > 0 ? std::max(rows, d.hc_streams) : rows;
}

// The generic carve's pieces at a pass's rows, each a sum of 256-aligned buffers (so they add exactly).  In a prefill
// pass the MoE execution buffers (gate|up then down rows, activations, pairs, tasks, the input stage) overlay slots
// p, a and b without h (state.cpp's generic carve: moe_layer runs its experts strictly between its routing and its
// shared expert, and no other block touches them), h then taken apart; a round keeps every piece in sequence.  In a
// prefill pass PLE's embedded and input rows share slot a; beside the MoE overlay QSA's index_proj sits in slot a
// right after rows * act and the HC norm sits after non-GDN slot a (overlaying GDN/attention), while without the
// overlay index_proj stays in the prefix and the HC norm sits past h's rows in slot b; a round holds index_proj and
// the PLE rows in the prefix and no HC norm.
struct GenericWorkspaceParts {
  uint64_t prefix = 0;    // GEMM staging, decode-once staging, adapters' products (without overlay: index_proj; round: PLE)
  uint64_t moe_kept = 0;  // the experts' summed rows (post_raw), the routes' ids, adapters' ids and weights
  uint64_t moe_exec = 0;  // gate|up then down rows, activations, pairs, tasks, task classes, input stage
  uint64_t h = 0;         // the normed rows, apart from slot b where the experts overlay the slots
  uint64_t slots = 0;     // slots p, a and b (with overlay: b without h, index_proj in a, hc_norm overlaid after non-GDN a)
  bool overlay = false;   // moe_exec and slots share their bytes
  uint64_t total() const { return prefix + moe_kept + h + (overlay ? std::max(moe_exec, slots) : moe_exec + slots); }
};

// The MoE execution buffers of the generic carve at `rows` rows (branch A of a prefill pass's overlay).
inline uint64_t generic_moe_exec_bytes(int rows, const GenericWorkspaceDims& d) {
  if (rows <= 0 || d.moe_experts <= 0) return 0;
  const uint64_t pairs = uint64_t(rows) * uint64_t(d.moe_topk), inter = uint64_t(d.moe_inter);
  const auto a = [](uint64_t bytes) { return align_up(bytes, kBufferAlignBytes); };
  return a(pairs * std::max(2 * inter, uint64_t(d.hidden)) * sizeof(float)) +  // gate|up's rows, then down's
         a(pairs * inter * sizeof(float)) +                                     // the activation's
         a(pairs * sizeof(int32_t)) +                                           // pairs
         a(moe_task_room_bound(int(pairs), d.moe_experts) * kMoeTaskBytes) +    // tasks
         a(uint64_t(kMoeTaskClasses) * sizeof(int32_t)) +                       // their classes' counts
         a(generic_moe_stage_bytes(rows, d.hidden, d.moe_topk, d.moe_inter, d.moe_stage));
}

inline GenericWorkspaceParts generic_workspace_parts(int rows, const GenericWorkspaceDims& d, bool prefill) {
  GenericWorkspaceParts out;
  if (rows <= 0 || d.hidden <= 0) return out;
  const uint64_t r = uint64_t(rows);
  const auto af = [](uint64_t n) { return align_up(n, kFloatAlignElems); };
  const auto a = [](uint64_t bytes) { return align_up(bytes, kBufferAlignBytes); };
  const bool overlay = prefill && d.moe_experts > 0;
  // GEMM staging and the concatenated MTP input take the staged width; every other slot the pass's rows.
  const int scratch_rows = op_sizing::scratch_rows(rows, d);
  out.prefix = a(gemm_scratch_bytes(scratch_rows, d.k_max, d.q8_parts, d.f32_rows, d.need_glu, d.f32_rows));
  if (prefill && rows > FLYX_MAX_ROWS && d.decode_once_codes_bytes > 0 && d.decode_once_scales_bytes > 0)
    out.prefix += a(d.decode_once_codes_bytes) + a(d.decode_once_scales_bytes);
  if (d.index_proj > 0 && !overlay) out.prefix += a(r * uint64_t(d.index_proj) * sizeof(float));
  if (d.lora > 0) out.prefix += a(r * uint64_t(d.lora) * sizeof(float));
  if (d.lora_part > 0) out.prefix += a(uint64_t(std::min(rows, 256)) * uint64_t(d.lora_part) * sizeof(float));
  if (!prefill && d.ple_embed > 0)
    out.prefix += a(r * uint64_t(d.ple_embed) * sizeof(float)) + a(r * uint64_t(d.ple_input) * sizeof(float));
  if (d.moe_experts > 0) {
    const uint64_t pairs = r * uint64_t(d.moe_topk);
    out.moe_kept = a(r * uint64_t(d.hidden) * sizeof(float)) +  // the experts' summed rows (post_raw)
                   a(pairs * sizeof(int32_t)) +                  // the routed experts' ids
                   (d.moe_lora ? a(pairs * sizeof(int32_t)) : 0) + a(pairs * sizeof(float));  // adapters' ids, weights
    out.moe_exec = generic_moe_exec_bytes(rows, d);
    out.overlay = overlay;
  }

  uint64_t slot_p = r * uint64_t(d.proj);
  if (d.has_mtp) slot_p = std::max(slot_p, af(uint64_t(scratch_rows) * 2 * d.hidden) + r * uint64_t(d.hidden));
  if (d.has_feats) slot_p = std::max(slot_p, r * uint64_t(d.ckv));

  const uint64_t pre_floats = gdn_prefill_floats(rows, d.gdn_nk, d.gdn_nv, d.gdn_dk, d.gdn_dv);
  uint64_t hc_a_floats = r * uint64_t(d.act);
  if (d.has_mtp) hc_a_floats = std::max(hc_a_floats, r * uint64_t(d.hidden));
  if (d.has_feats) hc_a_floats = std::max(hc_a_floats, r * uint64_t(d.cx));
  if (prefill && d.ple_embed > 0)
    hc_a_floats = std::max({hc_a_floats, r * uint64_t(d.ple_embed), r * uint64_t(d.ple_input)});
  const uint64_t slot_a = std::max(hc_a_floats, pre_floats);

  uint64_t part = attention_partial_floats(std::min(rows, FLYX_MAX_ROWS), d.n_heads, d.head_dim,
                                           prefill ? kPrefillAttentionSplits : kRoundAttentionSplits);
  if (d.qsa_n_heads > 0 && d.qsa_head_dim > 0) {
    // An indexed (QSA) block's partials (kQsaDecodeSplits over min(rows, 16) rows), as prefill_part_floats
    // reserves them; in a round the wider round splits above already cover them.
    part = std::max(part, attention_partial_floats(std::min(rows, FLYX_MAX_ROWS), d.qsa_n_heads, d.qsa_head_dim,
                                                   kQsaDecodeSplits));
  }
  if (prefill && rows > FLYX_MAX_ROWS && d.has_global_attn && d.n_heads > 0 && d.head_dim > 0) {
    // Upper bound for split-KV flash prefill partials (up to 7 splits on narrow bands <= 736 rows, 2 splits wide).
    const uint64_t split_rows_eff = std::max(7ull * std::min<uint64_t>(r, 736ull), 2ull * r);
    part = std::max(part, split_rows_eff * uint64_t(d.n_heads) * uint64_t(d.head_dim + 2));
  }
  const uint64_t q_off = af(r * uint64_t(d.q));
  const uint64_t part_span = af(part);
  const uint64_t split_st = 2ull * uint64_t(std::min(rows, FLYX_MAX_ROWS)) *
                            uint64_t(d.n_heads) * split_state_floats(d.head_dim);
  const uint64_t state_floats = r * uint64_t(d.n_heads) * flash_state_floats(d.head_dim);
  const uint64_t attn_aux = std::max(state_floats, part_span + split_st);
  const uint64_t hc_norm = prefill && d.hc_streams > 0 ? r * uint64_t(d.hc_streams) * uint64_t(d.hidden) : 0;
  const uint64_t slot_b_non_h = std::max(r * uint64_t(d.gdn_o), q_off + attn_aux);
  if (out.overlay) {
    out.h = a(r * uint64_t(d.hidden) * sizeof(float));
    const uint64_t p_bytes = a(slot_p * sizeof(float));
    uint64_t a_bytes = a(slot_a * sizeof(float));
    if (d.index_proj > 0)
      a_bytes = std::max(a_bytes,
                         a(r * uint64_t(d.act) * sizeof(float)) + a(r * uint64_t(d.index_proj) * sizeof(float)));
    const uint64_t b_bytes = a(slot_b_non_h * sizeof(float));
    const uint64_t hc_bytes = hc_norm ? a(hc_a_floats * sizeof(float)) + a(hc_norm * sizeof(float)) : 0;
    out.slots = p_bytes + std::max(a_bytes + b_bytes, hc_bytes);
  } else {
    const uint64_t slot_b = std::max({r * uint64_t(d.hidden), slot_b_non_h,
                                      hc_norm ? af(r * uint64_t(d.hidden)) + hc_norm : 0});
    out.slots = a(slot_p * sizeof(float)) + a(slot_a * sizeof(float)) + a(slot_b * sizeof(float));
  }
  return out;
}

inline uint64_t generic_workspace_bytes(int rows, const GenericWorkspaceDims& d, bool prefill) {
  return generic_workspace_parts(rows, d, prefill).total();
}

// Exact workspace bytes for WorkspaceOpKind::drafter_context (mirrors state.cpp:982-1005).
inline uint64_t drafter_context_workspace_bytes(int rows, const GenericWorkspaceDims& d, int stage_taps) {
  if (rows <= 0 || d.hidden <= 0) return 0;
  const uint64_t r = uint64_t(rows);
  uint64_t off = gemm_scratch_bytes(scratch_rows(rows, d), d.k_max, d.q8_parts, d.f32_rows, d.need_glu, d.f32_rows);
  if (rows > FLYX_MAX_ROWS && d.decode_once_codes_bytes > 0 && d.decode_once_scales_bytes > 0) {
    off = align_up(off, kBufferAlignBytes) + align_up(d.decode_once_codes_bytes, kBufferAlignBytes) +
          align_up(d.decode_once_scales_bytes, kBufferAlignBytes);
  }
  auto take_f = [&](uint64_t floats) {
    if (floats == 0) return;
    off = align_up(off, kBufferAlignBytes) + floats * sizeof(float);
  };
  if (d.cx > 0) take_f(r * uint64_t(d.cx));
  if (d.ckv > 0) take_f(r * uint64_t(d.ckv));
  take_f(r * uint64_t(d.hidden));
  if (stage_taps > 0) {
    take_f(uint64_t(std::min(rows, 256)) * uint64_t(stage_taps) * uint64_t(d.hidden));
  }
  return align_up(off, kBufferAlignBytes);
}

inline uint64_t flash_state_bytes(int rows, int n_heads, int head_dim) {
  if (rows <= 0 || n_heads <= 0 || head_dim <= 0) return 0;
  return uint64_t(rows) * uint64_t(n_heads) * flash_state_floats(head_dim) * sizeof(float);
}

// ---- Loop control scratch (mirrors kernels.cuh:2356,2364 & state.cpp:849-856) ---------------

constexpr int kLoopControlGates = 3;  // Q, K, V controllers (kernels.cuh:2356)

inline uint64_t loop_control_row_floats(int loop_rank) {
  return loop_rank > 0 ? 2ull * uint64_t(loop_rank) + 2ull : 0;
}

inline uint64_t loop_control_gate_scratch_bytes(int rows, int loop_rank) {
  if (rows <= 0 || loop_rank <= 0) return 0;
  return uint64_t(kLoopControlGates) * uint64_t(std::min(rows, FLYX_MAX_ROWS)) *
         loop_control_row_floats(loop_rank) * sizeof(float);
}

// Expected fraction of an expert group touched by `rows` uniformly routed rows (top_k of n_experts).
inline double expected_expert_touch_share(int rows, int top_k, int n_experts) {
  if (n_experts <= 0 || top_k <= 0 || rows <= 0) return 0.0;
  if (top_k >= n_experts) return 1.0;
  const double miss = 1.0 - double(top_k) / double(n_experts);
  return 1.0 - std::pow(miss, double(rows));
}

// ---- Recurrent state (ShortConv) (mirrors state.cpp:2651,3460 & kernels.cuh:2380) -----------

// One logical causal ShortConv window: (conv - 1) history frames of `channels` float32 values.
inline uint64_t shortconv_state_bytes(int channels, int conv_taps) {
  if (channels <= 0 || conv_taps <= 1) return 0;
  return uint64_t(conv_taps - 1) * uint64_t(channels) * sizeof(float);
}

// ---- K/V cache & sliding-window ring (mirrors window_ring.h:20-25 & kernels.cuh:955-959) ----

// Default backend session rows_cap before plan lowering (alloc_state in backends/cuda/runtime/state.cpp).
constexpr int64_t kDefaultRingSessionRowsCap = 256;

// Exact K/V bytes for one sequence position (K + V, plus per-head float32 scales when FP8).
inline uint64_t kv_exact_row_bytes(int n_kv, int head_dim, bool fp8) {
  if (n_kv <= 0 || head_dim <= 0) return 0;
  const uint64_t kvd = uint64_t(n_kv) * uint64_t(head_dim);
  return fp8 ? (2ull * kvd * sizeof(uint8_t) + 2ull * uint64_t(n_kv) * sizeof(float))
             : (2ull * kvd * sizeof(uint16_t));
}

// Exact Strata 2..4-bit tile sizing (mirrors StrataLayout & strata_positions in backends/cuda/kernels/kernels.cuh:972-1030).
inline int strata_words(int head_dim, int bits) {
  if (head_dim <= 0 || bits < 2 || bits > 4) return 0;
  const int cph = 16 / bits;
  const int kown = head_dim / 8 / cph;
  const int kleft = head_dim / 8 - kown * cph;
  const int kgpw = kleft ? cph / kleft : 1;
  const int ksh = kleft ? (4 + kgpw - 1) / kgpw : 0;
  const int kwords = 4 * kown + ksh;
  const int vown = head_dim / 16 / cph;
  const int vleft = head_dim / 16 - vown * cph;
  const int vgpw = vleft ? cph / vleft : 1;
  const int vsh = vleft ? (8 + vgpw - 1) / vgpw : 0;
  const int vwords = 8 * vown + vsh;
  return kwords > vwords ? kwords : vwords;
}

inline int64_t strata_positions(int64_t cap) {
  if (cap <= 0) return 0;
  return (cap + 31) / 32 * 32;
}

inline int64_t strata_span(int64_t pos) {
  if (pos <= 0) return 0;
  return (pos + 15) / 16 * 16;
}

// Exact packed byte layout of one visit's ObjectKind::kv_draft object:
//   [kq: q_span][vq: q_span][kqs: grid_span][vqs: grid_span], each sub-plane 256-byte aligned.
struct KvDraftLayout {
  int words = 0;
  int64_t q_positions = 0;
  uint64_t q_bytes = 0;
  uint64_t q_span = 0;
  uint64_t grid_bytes = 0;
  uint64_t grid_span = 0;
  uint64_t kq_off = 0;
  uint64_t vq_off = 0;
  uint64_t kqs_off = 0;
  uint64_t vqs_off = 0;
  uint64_t total_bytes = 0;
};

inline KvDraftLayout kv_draft_layout(int64_t cap, int n_kv, int head_dim, int bits = 2) {
  KvDraftLayout out;
  if (cap <= 0 || n_kv <= 0 || head_dim <= 0) return out;
  out.words = strata_words(head_dim, bits);
  out.q_positions = strata_positions(cap);
  out.q_bytes = uint64_t(out.q_positions) * uint64_t(n_kv) * uint64_t(out.words) * sizeof(uint32_t);
  out.q_span = align_up(out.q_bytes, kBufferAlignBytes);
  out.grid_bytes = uint64_t(cap) * uint64_t(n_kv) * sizeof(uint32_t);  // __half2 = 4 B per (pos, kv_head)
  out.grid_span = align_up(out.grid_bytes, kBufferAlignBytes);
  out.kq_off = 0;
  out.vq_off = out.q_span;
  out.kqs_off = 2 * out.q_span;
  out.vqs_off = 2 * out.q_span + out.grid_span;
  out.total_bytes = 2 * out.q_span + 2 * out.grid_span;
  return out;
}

// Expected fraction of global exact K/V positions read during sparse indexed decode (mirrors StrataSel).
inline double kv_indexer_sparse_read_ratio(int64_t ctx, int bits = 2, int denom = 0,
                                           int least = flyx::kv_storage::kStrataLeast,
                                           int most = flyx::kv_storage::kStrataMost) {
  if (ctx <= 0) return 1.0;
  const int eff_denom = denom > 0 ? denom : flyx::kv_storage::strata_default_denom(bits);
  const int total = int(std::min<int64_t>(ctx, INT32_MAX));
  const int pairs = std::max(total / 2 + (total & 1), 1);
  const int selected = flyx::kv_storage::strata_groups(total, eff_denom, least, /*recent_pairs=*/0, most);
  return std::clamp(double(selected) / double(pairs), 0.0, 1.0);
}

// 2-bit strata draft K/V bytes for one position (approximate per-row helper).
inline uint64_t kv_draft_2bit_row_bytes(int n_kv, int head_dim) {
  if (n_kv <= 0 || head_dim <= 0) return 0;
  const uint64_t words = uint64_t(strata_words(head_dim, 2));
  const uint64_t codes = 2ull * uint64_t(n_kv) * words * sizeof(uint32_t);
  const uint64_t grids = 2ull * uint64_t(n_kv) * sizeof(uint32_t);
  return codes + grids;
}

// Ring slot count for a sliding-window K/V cache (mirrors backends/cuda/runtime/window_ring.h:20-25).
// Returns 0 when the ring would not be smaller than `cap` (linear layout: slot == position).
inline int64_t window_ring_slots(int64_t window, int64_t sink, int64_t rows_cap, int64_t wide_rows, int64_t cap) {
  if (window <= 0 || cap <= 0) return 0;
  const int64_t span = std::max<int64_t>(int64_t(FLYX_ROUND_SLOTS) * FLYX_MAX_ROWS + wide_rows, rows_cap);
  const int64_t ring = (std::max<int64_t>(sink, 0) + window + span + 63) / 64 * 64;
  return ring < cap ? ring : 0;
}

// Ring slot count for a sliding-window block drafter's context K/V (DFlash2; the CUDA backend's dflash_ring_slots in
// backends/cuda/runtime/draft_ring.h is this with its option on): the window, plus the rows a prefill pass writes at once
// (rows_cap) or the rounds a rewind reaches back across (FLYX_ROUND_SLOTS rounds of a block's or a wide round's rows),
// in whole 64s.  0 (a slot a position) without a window or where the ring would not be fewer slots than `cap`.
inline int64_t block_drafter_ring_slots(int64_t window, int64_t block, int64_t rows_cap, int64_t wide_rows,
                                        int64_t cap) {
  if (window <= 0 || cap <= 0) return 0;
  const int64_t rows = std::max<int64_t>(block, FLYX_MAX_ROWS);
  const int64_t extra = std::max<int64_t>(rows_cap, int64_t(FLYX_ROUND_SLOTS) * std::max<int64_t>(rows, wide_rows));
  const int64_t ring = (window + extra + 63) / 64 * 64;
  return ring < cap ? ring : 0;
}

// Physical slot index of sequence position `pos` in a ring K/V cache (mirrors KvRef::slot_of, kernels.cuh:955-959).
inline int64_t kv_ring_slot_of(int64_t pos, int64_t ring_slots, int64_t sink = 0, int64_t ring_pad = 0) {
  if (ring_slots <= 0 || pos < sink) return pos;
  const int64_t base = sink + ring_pad;
  const int64_t period = ring_slots - base;
  if (period <= 0) return base;
  return base + (pos - sink) % period;
}

}  // namespace flyx::interfaces::op_sizing
