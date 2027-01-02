/* Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
 *
 * The part of the backend ABI that device code shares: limits, enums and plain structs of values.  backend_abi.h
 * includes it, and nothing else of the ABI reaches the kernels (backends/cuda/kernels/, checked by
 * tools/check_layering.py): a change to the callbacks or the model description recompiles no kernel.
 *
 * It is part of the ABI: a change here bumps FLYX_BACKEND_ABI_VERSION (backend_abi.h) as any other does.  A type
 * belongs here only when a kernel or a launcher's signature names it.
 */
#ifndef FLYX_BACKEND_TYPES_H
#define FLYX_BACKEND_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FLYX_SEQUENTIAL_TRUNK 7 /* trained chain used as the trunk of a sequential drafter tree */
#define FLYX_MAX_ROWS 16       /* rows in one round: the anchor plus up to 15 drafts */
#define FLYX_DSPINE_MAX_TOPK 16 /* the head's candidates DSpine's walk scores a row, at most (ABI 51) */
/* Rows of a round whose drafts are given (a lookup round, ABI 36), where the backend lowers such plans: a copy of
 * the context verified up to 63 drafts at once.  A round result holds this many tokens. */
#define FLYX_MAX_WIDE_ROWS 64
#define FLYX_MAX_STOP_IDS 8
#define FLYX_MAX_STOP_BUCKETS 8 /* sorted verify checkpoints in an adaptive round plan */
#define FLYX_CHECKPOINTS 4     /* checkpoint slots per sequence */
/* Rounds launched on a sequence and not yet read, at most: the engine reads
 * the oldest before it launches another. */
#define FLYX_MAX_IN_FLIGHT 2
/* Recurrent-state slots per sequence (> FLYX_MAX_IN_FLIGHT): round r starts
 * from slot flyx_round_slot(r) and its commit writes the next one, so two
 * rounds can stay in flight without overwriting the oldest in-flight round's
 * start state, and rewind() reaches back FLYX_ROUND_SLOTS - 1 rounds. */
#define FLYX_ROUND_SLOTS 3

/* The inline rules below are for host and device (CUDA) code alike. */
#if defined(__CUDACC__)
#define FLYX_ABI_INLINE static inline __host__ __device__
#else
#define FLYX_ABI_INLINE static inline
#endif

/* Room at the end of a sequence of max_ctx tokens: every pass leaves room for
 * one more round of FLYX_MAX_ROWS rows.  A prefill that would leave less
 * fails ("context is full"), a round that leaves less stops the sequence
 * (flyx_round_result.stopped), and the engine refuses a prompt that leaves
 * less: one rule for every backend and the core. */
FLYX_ABI_INLINE int flyx_room(int32_t position, int32_t max_ctx) { return position + FLYX_MAX_ROWS <= max_ctx; }

/* The recurrent-state slot round r starts from. */
FLYX_ABI_INLINE int flyx_round_slot(int32_t round) { return round % FLYX_ROUND_SLOTS; }
#ifdef __cplusplus
static_assert(FLYX_ROUND_SLOTS > FLYX_MAX_IN_FLIGHT, "in-flight rounds must not overwrite the oldest start slot");
#endif

typedef enum {
  FLYX_DT_BF16 = 0, FLYX_DT_F16 = 1, FLYX_DT_F32 = 2, FLYX_DT_F64 = 3,
  FLYX_DT_I32 = 4, FLYX_DT_U32 = 5, FLYX_DT_U8 = 6, FLYX_DT_I64 = 7,
  /* NVFP4 linear: logical shape [N, K], two E2M1 values per byte (low nibble
   * first), with scales (flyx_weight) F8E4M3 [N, K/16] and F32 [1]:
   * w = e2m1 * scale * scale2. */
  FLYX_DT_NVFP4 = 8,
  FLYX_DT_F8E4M3 = 9,
  /* GGML block weights, as GGUF files store them: logical shape [N, K] row
   * by row, each row K / values blocks of the type, scales inside the blocks
   * (layouts: third_party/ggml/ggml-common.h; what a stored value is:
   * ops/dtype/ref.h).  GGML's own NVFP4 is not ModelOpt's above. */
  FLYX_DT_GGML_Q4_0 = 10, FLYX_DT_GGML_Q4_1 = 11, FLYX_DT_GGML_Q5_0 = 12, FLYX_DT_GGML_Q5_1 = 13,
  FLYX_DT_GGML_Q8_0 = 14,
  FLYX_DT_GGML_Q2_K = 15, FLYX_DT_GGML_Q3_K = 16, FLYX_DT_GGML_Q4_K = 17, FLYX_DT_GGML_Q5_K = 18,
  FLYX_DT_GGML_Q6_K = 19,
  FLYX_DT_GGML_IQ2_XXS = 20, FLYX_DT_GGML_IQ2_XS = 21, FLYX_DT_GGML_IQ2_S = 22,
  FLYX_DT_GGML_IQ3_XXS = 23, FLYX_DT_GGML_IQ3_S = 24,
  FLYX_DT_GGML_IQ1_S = 25, FLYX_DT_GGML_IQ1_M = 26,
  FLYX_DT_GGML_IQ4_NL = 27, FLYX_DT_GGML_IQ4_XS = 28,
  /* GGML's NVFP4 (ABI 22): blocks of 64 e2m1 values with an unsigned e4m3
   * scale per 16 and no scale per tensor; not ModelOpt's FLYX_DT_NVFP4
   * above, whose values a backend may take it as.  Since ABI 45 an optional
   * per-tensor or per-expert float32 scale may accompany it in scale2. */
  FLYX_DT_GGML_NVFP4 = 29,
  /* GGML's MXFP4 (ABI 45, GGML type 39): 32 e2m1 values with one E8M0 scale. */
  FLYX_DT_GGML_MXFP4 = 30,
  /* GGML's Q2_0 (ABI 45, GGML type 42): 64 2-bit values (q - 1) with one binary16 scale. */
  FLYX_DT_GGML_Q2_0 = 31,
  /* Packed low-rank adapter matrices (ABI 146, patch-packed-1): logical shape [rows, cols], each row storing
   * ceil(cols / 64) little-endian uint16_t bfloat16 block scales followed by ceil(cols * bits / 8) bytes of signed
   * two's-complement codes (4-bit: two nibbles per byte, low nibble first; 8-bit: int8_t).  Exact in float32:
   * float(q) * bf16_to_float(scale). */
  FLYX_DT_LORA_Q4_64 = 32,
  FLYX_DT_LORA_Q8_64 = 33
} flyx_dtype;

/* Whether `dtype` is one of the packed LoRA adapter formats (ABI 146). */
FLYX_ABI_INLINE int flyx_dtype_is_lora_packed(int32_t dtype) {
  return dtype == FLYX_DT_LORA_Q4_64 || dtype == FLYX_DT_LORA_Q8_64;
}
/* 64-element scale blocks per row for a packed LoRA matrix of width `cols`. */
FLYX_ABI_INLINE int64_t flyx_lora_packed_scale_blocks(int64_t cols) {
  return cols > 0 ? (cols + 63) / 64 : 0;
}
/* Code-plane bytes per row for a packed LoRA matrix of width `cols` (0 for non-packed dtypes or cols <= 0). */
FLYX_ABI_INLINE int64_t flyx_lora_packed_code_bytes(int32_t dtype, int64_t cols) {
  if (cols <= 0) return 0;
  if (dtype == FLYX_DT_LORA_Q4_64) return (cols + 1) / 2;
  if (dtype == FLYX_DT_LORA_Q8_64) return cols;
  return 0;
}
/* Serialized patch-packed-1 row bytes for a packed LoRA matrix of width `cols` (scales + codes; 0 otherwise). */
FLYX_ABI_INLINE int64_t flyx_lora_packed_row_bytes(int32_t dtype, int64_t cols) {
  if (!flyx_dtype_is_lora_packed(dtype) || cols <= 0) return 0;
  return 2 * flyx_lora_packed_scale_blocks(cols) + flyx_lora_packed_code_bytes(dtype, cols);
}

/* A GGML block type's weights per block and bytes per block; 0 for any other dtype. */
static inline int32_t flyx_block_values(int32_t dtype) {
  if (dtype >= FLYX_DT_GGML_Q4_0 && dtype <= FLYX_DT_GGML_Q8_0) return 32;
  if (dtype == FLYX_DT_GGML_IQ4_NL || dtype == FLYX_DT_GGML_MXFP4) return 32;
  if (dtype == FLYX_DT_GGML_NVFP4 || dtype == FLYX_DT_GGML_Q2_0) return 64;
  return dtype >= FLYX_DT_GGML_Q2_K && dtype <= FLYX_DT_GGML_IQ4_XS ? 256 : 0;
}
static inline int32_t flyx_block_bytes(int32_t dtype) {
  switch (dtype) {
    case FLYX_DT_GGML_Q4_0: return 18;
    case FLYX_DT_GGML_Q4_1: return 20;
    case FLYX_DT_GGML_Q5_0: return 22;
    case FLYX_DT_GGML_Q5_1: return 24;
    case FLYX_DT_GGML_Q8_0: return 34;
    case FLYX_DT_GGML_Q2_K: return 84;
    case FLYX_DT_GGML_Q3_K: return 110;
    case FLYX_DT_GGML_Q4_K: return 144;
    case FLYX_DT_GGML_Q5_K: return 176;
    case FLYX_DT_GGML_Q6_K: return 210;
    case FLYX_DT_GGML_IQ2_XXS: return 66;
    case FLYX_DT_GGML_IQ2_XS: return 74;
    case FLYX_DT_GGML_IQ2_S: return 82;
    case FLYX_DT_GGML_IQ3_XXS: return 98;
    case FLYX_DT_GGML_IQ3_S: return 110;
    case FLYX_DT_GGML_IQ1_S: return 50;
    case FLYX_DT_GGML_IQ1_M: return 56;
    case FLYX_DT_GGML_IQ4_NL: return 18;
    case FLYX_DT_GGML_IQ4_XS: return 136;
    case FLYX_DT_GGML_NVFP4: return 36;
    case FLYX_DT_GGML_MXFP4: return 17;
    case FLYX_DT_GGML_Q2_0: return 18;
    default: return 0;
  }
}

/* RMSNorm: y = x / sqrt(mean(x^2) + eps) * (offset + w).  w -1: no norm, y = x, where a block says it may be
 * none (an attention block's q_norm and k_norm). */
typedef struct {
  int32_t w;                           /* weight [n] */
  int32_t pad0;
  double offset, eps;
} flyx_norm;

typedef enum {
  FLYX_HC_EXPAND, FLYX_HC_MIX, FLYX_HC_SCATTER, FLYX_HC_COLLAPSE,
  FLYX_HC_READ,   /* a static read of the streams (NemoChonk's wide residual) */
  FLYX_HC_WRITE   /* a static write into the streams */
} flyx_hc_phase;

typedef struct {
  int32_t hidden, streams, ngram, heads_per_order, row_width, eos, table;
  int32_t key, value, conv_w, taps, dilation, state;
  flyx_norm norm_key, norm_query, norm_conv;
  const uint64_t* multipliers; /* ngram entries, newest token first; model-owned until close */
  const uint64_t* offsets;     /* (ngram - 1) * heads_per_order entries, order-major */
  const uint64_t* moduli;
} flyx_ple_block;

/* ABI 77: YaRN rotary frequency scaling (Peng et al., 2023) on an attention block's rotary dims.
 * Inactive when factor <= 1.0 (zero-initialized: plain RoPE).  When active, pair i of [0, rot_dim / 2) blends
 * interpolated frequency 1 / (factor * theta^(2i/rot_dim)) with extrapolated 1 / theta^(2i/rot_dim) over the
 * correction range [low, high] derived from (orig_ctx, beta_fast, beta_slow), and scales cos/sin on the first
 * rot_dim dims by attn_factor (leaving dims [rot_dim, head_dim) unscaled). */
typedef struct {
  double factor;         /* > 1.0 enables YaRN; <= 1.0: plain RoPE */
  int32_t orig_ctx;      /* original_max_position_embeddings (> 0 when active) */
  int32_t truncate;      /* 1: floor(low), ceil(high) (Transformers default); 0: unrounded bounds */
  double beta_fast;      /* high-frequency boundary rotations (default 32.0) */
  double beta_slow;      /* low-frequency boundary rotations (default 1.0) */
  double attn_factor;    /* cos/sin magnitude multiplier (mscale; default 0.1 * ln(factor) + 1.0) */
  double ext_factor;     /* extrapolation blend scale (default 1.0; 0.0 = pure linear interpolation) */
} flyx_rope_yarn;

/* What an attention block's indexer scores and keeps (flyx_attn_block::index_mode). */
typedef enum {
  FLYX_INDEX_QSA = 0,  /* groups of group_size raw rotary keys, their scores summed over the heads' relu products
                          (Qwen4Exp's) */
  FLYX_INDEX_DSA = 1   /* a token's key, scores sum_h w_h relu(q_h . k): DeepSeek's lightning indexer (NemoChonk) */
} flyx_index_mode;

/* Where a DFlash2 selector applies logit softcapping when softcap > 0 (ABI 46). */
typedef enum {
  FLYX_DFLASH2_SOFTCAP_BEFORE = 0,  /* cap * tanh(unary / cap) + edge */
  FLYX_DFLASH2_SOFTCAP_AFTER = 1    /* cap * tanh((unary + edge) / cap) */
} flyx_dflash2_softcap_mode;

typedef enum {
  FLYX_VACT_NONE = 0,
  FLYX_VACT_GELU_TANH = 1,   /* 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
  FLYX_VACT_GELU = 2,        /* 0.5 * x * (1 + erf(x / sqrt(2))) */
  FLYX_VACT_SILU = 3,
  FLYX_VACT_QUICK_GELU = 4   /* x * sigmoid(1.702 * x) */
} flyx_vact_kind;

typedef enum {
  FLYX_VROPE_NONE = 0,
  FLYX_VROPE_AXIAL_2D = 1,   /* 2D axial RoPE over patch (h, w) in spatial-merge order (first half H, second half W) */
  FLYX_VROPE_PAIRWISE_WH = 2, /* adjacent pairs, width then height, one-based patch coordinates */
  FLYX_VROPE_PAIRWISE_HW_INTERLEAVED = 3 /* adjacent pairs, zero-based patch coordinates, the two axes on interleaved
                                          * frequencies: pair i < head_dim / 4 turns by the row at
                                          * theta^(-4 i / head_dim), pair head_dim / 4 + j by the column at
                                          * theta^(-(4 j + 2) / head_dim) (Pixtral) */
} flyx_vrope_kind;

/* An expert's activation on its gate and up rows (ABI 86), and an MLP block's (ABI 91: SWIGLU or GELU_TANH;
 * RELU2, flyx_mlp_block.act).  SWIGLU: silu(gate) * up.  SITU: Inkling-2's (situ_beta, situ_linear_beta).  SWIGLU_OAI
 * (gpt-oss): g = min(gate, act_limit), u = clamp(up, -act_limit, act_limit), (u + 1) * g * sigmoid(act_alpha * g).
 * GELU_TANH (ABI 91, Gemma 4): gelu_tanh(gate) * up.  RELU2 (ABI 138, Nemotron-H): relu(up)^2, an expert with no
 * gate: gate_up is its one matrix before down, [E, I, H] (gate and up -1; no separate_gate_up, biases or adapters),
 * and its shared expert has no gate either (shared_gate -1).  act_limit > 0 limits both (NemoChonk):
 * (act_limit tanh(max(up, 0) / act_limit))^2; 0: relu(up)^2 (the backends refuse one below 0 or not finite).
 * ops/activation/ref.h relu2. */
typedef enum {
  FLYX_MOE_SWIGLU = 0,
  FLYX_MOE_SITU = 1,
  FLYX_MOE_SWIGLU_OAI = 2,
  FLYX_MOE_GELU_TANH = 3,
  FLYX_MOE_RELU2 = 4
} flyx_moe_act;

/* Drafter-agnostic online confidence stopping parameters (ABI 41): computed by core/speculation/ from observed
 * per-draft (prob, margin) and measured bucket costs, evaluated on device inside an adaptive round plan. */
typedef struct {
  int32_t enabled;                          /* 0 = run full plan width; 1 = dynamic intra-round stopping */
  int32_t n_buckets;                        /* matches the adaptive plan's n_checkpoints (<= FLYX_MAX_STOP_BUCKETS) */
  int32_t widths[FLYX_MAX_STOP_BUCKETS];    /* sorted verify widths w_0 < ... < w_{n-1} */
  float costs[FLYX_MAX_STOP_BUCKETS];       /* measured solo round cost (ms) for each bucket width */
  float p_pos[FLYX_MAX_ROWS];               /* online per-position conditional accept rate P(acc_k | acc_<k) */
  float w_bias;                             /* online logistic bias */
  float w_margin;                           /* online weight on clamped top-1/top-2 margin */
  float w_logit_p;                          /* online weight on clamped logit(p_max) */
  float lambda;                             /* online throughput estimate (tokens / ms) */
} flyx_stop_policy;

/* A drafted tree's per-depth Platt calibration (ABI 135; ops/draft/ref.h best_first_tree, docs/design/
 * tree-verification.md): the edge from a node at depth d (0: the anchor) to its candidate c is worth
 * log sigmoid(a[d] * logit(q_c) + b[d]), q_c the candidate's share of the softmax of the node's candidates' scores
 * (the drafter's own, whether the reply samples or not), and a node's value is its path's sum of them: the
 * tree is the width most valuable nodes.  a[d] is taken within [FLYX_TREE_SLOPE_MIN, FLYX_TREE_SLOPE_MAX], so every
 * depth keeps its candidates in their scores' order, and b[d] within +-FLYX_TREE_BIAS_MAX (a NaN: the low end).
 * Identity (a = 1, b = 0): the edge is log q_c. */
#define FLYX_TREE_SLOPE_MIN 0.05f
#define FLYX_TREE_SLOPE_MAX 16.0f
#define FLYX_TREE_BIAS_MAX 16.0f
typedef struct {
  float a[FLYX_MAX_ROWS];
  float b[FLYX_MAX_ROWS];
} flyx_tree_calibration;

/* One entry of the token ring: what a round (or the last prefill chunk) produced. */
typedef struct {
  uint64_t seq_no;              /* 1, 2, 3, ... per sequence */
  int32_t n_tokens;             /* tokens emitted (accepted drafts + the target's own) */
  int32_t n_accepted;           /* drafts accepted */
  int32_t stopped;              /* the round saw a stop id or hit the limit (or was already stopped) */
  int32_t position;             /* tokens in the state after this entry */
  int32_t tokens[FLYX_MAX_WIDE_ROWS];
  int32_t n_drafts;
  int32_t drafts[FLYX_MAX_WIDE_ROWS];
  /* The round's tree (ABI 24): draft i continues draft parents[i] (-1: the anchor); in a chain, i - 1.  With the
   * accepted tokens it names the branch that was accepted (siblings are distinct tokens). */
  int32_t parents[FLYX_MAX_WIDE_ROWS];
  /* Per-draft confidence from the drafter's head (ABI 40; 0 when unavailable): truncated softmax probability of the
   * top candidate and logit margin over the runner-up, independent of drafter architecture.  A tree its drafter
   * rated by a flyx_tree_calibration (ABI 135): each draft's own edge probability q (its share of its parent's
   * candidates, the quantity the calibration maps; 0 for a duplicate) and no margin. */
  float draft_prob[FLYX_MAX_ROWS];
  float draft_margin[FLYX_MAX_ROWS];
  /* Backend clock at publication, in ns. Only differences between consecutive entries
   * of the same sequence are meaningful. The origin is unrelated to the host clock. */
  uint64_t completed_ns;
} flyx_round_result;

/* ABI 118. Nanoseconds per distinct expert (memory) or per routed row (compute).
 * Zero gpu_read_ns keeps the explicit fixed policy. Shared rates include DDR contention. */
typedef struct {
  uint32_t gpu_read_ns, cpu_read_ns, shared_gpu_ns, shared_cpu_ns;
  uint32_t resident_ns, gpu_route_ns, cpu_route_ns;
  uint32_t wake_ns, row_transfer_ns, serial_ns;
} flyx_cold_split;

/* Per-token log-probability and top-K alternatives (ABI 145, shared with flyx.h and CUDA kernels).
 * top_ids[0..n_top) are sorted descending by top_logprobs with deterministic lower-ID tie-breaking. */
#ifndef FLYX_TOKEN_LOGPROB_DEFINED
#define FLYX_TOKEN_LOGPROB_DEFINED
#define FLYX_MAX_TOP_LOGPROBS 20
typedef struct {
  float logprob;                            /* exact log_softmax of chosen/target token */
  int32_t n_top;                            /* 0..FLYX_MAX_TOP_LOGPROBS */
  int32_t top_ids[FLYX_MAX_TOP_LOGPROBS];   /* sorted descending by logprob, ties broken by lower token id */
  float top_logprobs[FLYX_MAX_TOP_LOGPROBS];
} flyx_token_logprob;
#endif /* FLYX_TOKEN_LOGPROB_DEFINED */

#ifdef __cplusplus
}
#endif
#endif /* FLYX_BACKEND_TYPES_H */
