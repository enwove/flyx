/* Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
 *
 * The boundary between the engine and a backend library.
 *
 * Every backend is a shared library loaded at start-up.  It exports one C
 * symbol, FLYX_BACKEND_ENTRY, returning a table of functions.  Only plain C
 * types cross this boundary, so a backend can be built with a different
 * compiler (nvcc, a vendor toolchain) and shipped separately.
 *
 * Division of labour:
 *   models   describe the model: weights, per-sequence state and typed blocks
 *            (flyx_model_desc), and the Program (an ordered list of nodes
 *            that run blocks) for prefill and for a round of each width.
 *   core     decides WHEN: how a prompt is cut into prefill chunks, when a
 *            round is launched, what to do with each round's tokens (stop
 *            strings, rollback, sessions).
 *   backend  decides HOW: kernels, fusion, memory layout, CUDA graphs.  It
 *            runs the block kinds it implements without knowing the model.  All
 *            state that changes from round to round (position, anchor token,
 *            round counter) lives on the device and is advanced by the round
 *            itself, so a round can be replayed without the CPU touching it.
 */
#ifndef FLYX_BACKEND_ABI_H
#define FLYX_BACKEND_ABI_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ABI 65: optional flyx_backend_api::link_rate (pinned host-to-device staging transfer rate in bytes/ms).
 * ABI 66: optional flyx_moe_block::expert_prior (const uint16_t*, [n_experts] routing counts, model-owned),
 *         flyx_device_info::max_prefill_rows (int32_t, backend prefill row cap, 0 = unlimited), and
 *         flyx_memory_info::trimmable / granularity (all trim() copies and device piece granularity).
 * ABI 67: flyx_device_stats::bus_bill (flyx_bus_bill), flyx_plan_facts, and flyx_backend_api::plan_facts.
 * ABI 68: flyx_cold_plan, flyx_cold_state, and flyx_backend_api::plan_apply.
 * ABI 69: flyx_open_options::cpu_cap / cpu_brand / cpu_quota_milli (CoreLedger).
 * ABI 70: flyx_backend_api::prefill_rows_like.
 * ABI 71: flyx_memory_info::workspace_kept, flyx_backend_api::expert_cold_routes, host_copy_rate.
 * ABI 72: flyx_load_estimate::cold_path / cold_pad / link_rate / cold_dot_rate, estimate_cold_routes.
 * ABI 73: flyx_attention_point and flyx_backend_api::measure_attention.
 * ABI 74: flyx_seq_size::qsa_round_bytes and qsa_prompt_bytes, flyx_load_estimate::qsa_host_bytes_per_position,
 *         qsa_index_bytes_per_position and qsa_tile_rows, flyx_backend_api::qsa_fetch_rate.
 * ABI 75 (prefill loans): request_boundary
 *         begin = 2 (the sole open request's prefill quiescence barrier), optional flyx_backend_api::seq_limits
 *         (flyx_seq_limits), flyx_program::temporary, set_expert_residency's grow bringing back first the pages
 *         its shrinks took, last first, and optional flyx_backend_api::keep_lent_pages.
 * ABI 76: flyx_open_options::round_rows (expected decode rows per round for drafter-aware expert_path=auto).
 * ABI 77: flyx_attn_block::yarn for rotary frequency and attention scaling.
 * ABI 78: flyx_device_info::display and mem_card (the card as a repository's flyx-tiers.json names it).
 * ABI 79: flyx_model_desc::instance (what a backend read from a model's weights is kept for its lifetime).
 * ABI 80: flyx_dflash2_block::causal (a DFlash2 block whose rows attend causally within it).
 * ABI 81: flyx_seq_size::pinned_short (a session's page-locked host memory past what the process may still pin).
 * ABI 82: optional flyx_backend_api::vision_room.
 * ABI 83: flyx_seq_size::pinned and optional flyx_backend_api::host_pinned (the page-locked memory a session takes, and
 *         what the process holds and may hold in all).
 * ABI 84: flyx_open_options::file_reads (flyx_file_reads: the core's unbuffered reads of the model file at load).
 * ABI 85: FLYX_ERR_HOST_OOM (seq_new / seq_new_in: the session's page-locked host memory refused).
 * ABI 86: flyx_attn_block's q/k/v/o biases, sinks and window; flyx_moe_block's act (flyx_moe_act), act_alpha /
 *         act_limit, gate and up apart and stacked at load, gate_b / up_b / down_b and router_logit_b (gpt-oss).
 * ABI 87: flyx_activations named as PREFILL/DECODE (FLYX_ACT_NVFP4_BF16), and FLYX_ACT_BF16, FLYX_ACT_MXFP8 and
 *         FLYX_ACT_MXFP8_Q8 for MXFP4 weights (--activations).
 * ABI 88: flyx_load_estimate::wide_prefill_rows / wide_prefill_free and optional
 *         flyx_backend_api::warm_prefill_rows.
 * ABI 89: optional flyx_backend_api::free_pinned_ram_bytes (exact remaining page-locked host bytes: 0 = finite
 *         exhausted zero, finite > 0 = remaining bytes, UINT64_MAX = uncapped; returns < 0 when unknown;
 *         NULL = backend does not report pinned room, unknown).
 * ABI 90 (PR 4 single bump, consolidating interim 90/91): optional flyx_backend_api::layer_ready
 *         (per-layer residency/staging readiness: 1 = resident/staged and ready, 0 = out of range or not ready,
 *         < 0 = unknown/error; NULL = unknown) and flyx_backend_api::opened_placement (authoritative post-open
 *         placement: resident layers, resident routed experts per layer, prefill order, cold path, device weight
 *         bytes, placement epoch > 0); flyx_program gains cold_path/order (0 = auto/old path, else the exact path
 *         the backend executes); flyx_seq_layout carries per-KV-cache device_positions/copy_host (count + array,
 *         0/NULL = scalar broadcast); optional flyx_backend_api::expert_host_copy (per routed expert host-copy
 *         existence) and flyx_backend_api::router_hits (per MoE layer D/T plus per-expert counts).
 * ABI 91 (Gemma 4): flyx_embed_block::scale; flyx_rope_kind and flyx_attn_block::rope_kind
 *         (FLYX_ROPE_PROPORTIONAL), scale, v_norm, v_from_k, has_post_norm / post_norm and kv_shared;
 *         flyx_mlp_block::act (a flyx_moe_act: FLYX_MOE_GELU_TANH), has_post_norm / post_norm, has_out_scale /
 *         out_scale and its per-layer stage (has_per_layer, per_layer_input / per_layer_index, per_layer_gate /
 *         per_layer_proj / per_layer_norm); flyx_moe_block::has_router_norm / router_norm / router_in / router_mul,
 *         has_expert_scale / expert_scale, has_mlp / mlp, has_post_norm / post_norm and has_out_norm / out_norm /
 *         out_scale; FLYX_BLOCK_KV_SHARED_MTP (flyx_kv_shared_mtp_block) and FLYX_BLOCK_PER_LAYER_INPUT
 *         (flyx_per_layer_input_block); FLYX_RUN_SAMPLED (FLYX_NODE_RUN's arg1).  The blocks of a description
 *         change their layout, so no table of an earlier ABI is taken.
 * ABI 92: flyx_rel_attn_block::lora (flyx_rel_linear), flyx_moe_block::lora (its routed experts' gate, up and down)
 *         and flyx_head_block::lora: a PEFT adapter beside a relative attention's linears, a sparse MoE's experts
 *         and the head.  The blocks change their layout again.  A backend of any other ABI is refused
 *         (flyx_backend_abi_compatible): the core and its backends are built together, at one ABI, and none reads an
 *         older table. */
/* ABI 94 merges the planner measurement hooks with ABI 93. ABI 93: exact whole-layer weight residency, directional move measurements, explicit prefill sub-pass width and a prefill workspace quote. */
/* ABI 95 adds the reusable pinned expert budget and separates copied bytes from remapped backing. */
/* ABI 96 exposes unbacked expert prefixes and measures donor remaps separately from backing changes. */
/* ABI 100 (paged-inkling step 2; 98-99 reserved by planner phase 2 step 3): additive resource manifest and walk
 * step-list structs plus optional flyx_backend_api::set_resource_plan so the backend executes from the manifest. */
/* ABI 101: flyx_res_step gains host_release_offset/count (appended; existing field offsets unchanged) so the walk
 * can say when a non-persistent object's host backing is freed, instead of the executor inferring it. */
/* ABI 102: pageable host tier, all appended: flyx_res_object::host_pageable, flyx_res_step stage_offset/count, and
 * flyx_resource_plan stage_before_first/stage_ahead. Existing field offsets unchanged. */
/* ABI 103: flyx_res_object gains expert_first/expert_count (appended after host_pageable). */
/* ABI 104: streaming arena for Keep::streamed objects (DESIGN_paged-inkling.md §12.2): flyx_res_keep enum and
 * flyx_res_object::keep, flyx_res_piece::arena_offset and copy_group (coalesced H2D spans), and
 * flyx_resource_plan::stream_arena_bytes / stream_arena_align / out_active_classes_mask. */
/* ABI 105: unified transient arena packing per-step workspace [s, s] into the pre-mapped streaming arena
 * (flyx_res_step::workspace_arena_offset), flyx_resource_plan::host_peak_bytes / phase = 3, and
 * flyx_backend_api::legacy_migratable_host_bytes so RAM fit credits legacy host caches freed during migration. */
/* ABI 106: expose live paged/reclaimable memory counters in flyx_memory_info, primary unpaged_device session footprint
 * in flyx_seq_size, and prefill_carried_workspace so solver and runtime share one source of truth for budgets. */
/* ABI 107: flyx_resource_plan::phase = 4 (decode layout prewarm & resident-hold seed at load without mapping/copying
 * decode weights onto the device, so load prepares directly for prefill while keeping tail-of-pass decode preload). */
/* ABI 108: per-object compute target (flyx_res_compute_target) on flyx_res_object so any object (e.g. cold MoE
 * expert_group, future CPU attention KV) explicitly declares whether GPU, GPU host_read, or CPU executes it. */
/* ABI 109: flyx_resource_plan::out_object_bytes lets the backend report exact backend-packed weight sizes (e.g. GGML
 * K-quant / IQ block repacking or blocks=bf16) during load-time phase 2/3 set_resource_plan without violating
 * model/backend layering. */
/* ABI 110: unified 3-tier single-copy host tier & ownership policy: replaces flyx_res_object::host_pageable with
 * explicit flyx_res_host_tier (unspecified=-1, none=0, pinned=1, pageable=2) and release_source_on_move (1=single_copy,
 * 0=keep_host), and adds flyx_resource_plan::host_pageable_peak_bytes. */
/* ABI 111: single-source hardware metrics & separated pass telemetry: startup_measure_pcie direction=2 (device-to-device
 * HBM bandwidth), flyx_plan_facts::{link_mapped, cpu_cold_flops, host_read_measured, gather_overhead_ms,
 * gather_save_per_cold_ms}, and flyx_backend_api::last_pass_telemetry. */
/* ABI 112: flyx_backend_api::cold_layer_caps, read-only: what the bound weights can execute for each physical layer's
 * cold routed experts (FLYX_COLD_CAP_* bits), so the planner never hands a layer's experts to a path it cannot run;
 * and flyx_prefill_input::return_to_decode (appended): an explicit end-of-pass signal that the plan returns to the
 * decode layout, apart from whether the pass samples. */
/* ABI 113: which sequence takes the model's single-sequence paged K/V slots, asked rather than found:
 * flyx_seq_layout::paged_kv (appended; FLYX_PAGED_KV_LIVE 0 keeps the ABI 112 behavior), FLYX_ERR_BUSY (seq_new_in of
 * FLYX_PAGED_KV_OWNER while the slots are held), flyx_seq_size::{kv_cap, rows_cap, wide_rows, paged, n_kv_home}
 * (appended: the dry build's capacity, whether it bound the slots' objects, the target's K/V caches), the
 * optional flyx_backend_api::seq_kv_geometry (seq_size's dry build plus each target cache's FLYX_KV_HOME_*), and
 * the optional flyx_backend_api::prefill_workspace_minimum (appended at the table's tail before publication: a
 * pure-host floor a prefill step's declared workspace stands at when the backend's own ops carve more than the
 * model's generic sizing of them; 0 bytes: the manifest stands as written), and the optional
 * flyx_backend_api::expert_prior_scores (appended at the table's tail before publication: a target layer's routing
 * distribution from this machine's decode expert profile, blended with the model prior, for the planner's seed). */
/* ABI 114: flyx_resource_plan::file_reads (appended): on a phase-2 publish alone, and for that call alone, the core's
 * reads of the model file (flyx_file_reads, ABI 84) the open was given, for the experts an expert_pack=publish open
 * deferred and this publish packs into their expert_group objects. */
/* ABI 115: flyx_resource_plan::resident_spans / n_resident_spans (appended): sparse active byte ranges for
 * Keep::resident and Keep::host_read persistent state objects (kv_exact, kv_draft, recurrent_state). Objects named
 * here reserve their full max_bytes VA once and commit physical device/host pages only for the declared active spans
 * (rounded to granules), growing on demand as sequence position advances and releasing tail granules on reset/cut.
 * Objects absent from resident_spans keep whole-object [0, bytes) residency/host-backing. */
/* ABI 116: session-scoped paged state and the bytes held outside a session's own plan. */
/* ABI 117: quote linear demand for an end position and distinguish a session's pages from its peers. */
/* ABI 118: optional per-layer cold expert costs for post-routing work assignment. */
/* ABI 119: flyx_load_estimate::strata_copy (the former wide_prefill_pad): whether FLYX_KV_AUTO keeps a low-bit copy
 * for the model, so a quote made before the open places the switch the open will. */
/* ABI 120: flyx_resource_plan::device_budget_bytes (core's live VRAM ceiling for shared-pool retention) and
 * out_object_host_pageable (post-publish live host backing tier per object: 0 = pinned, 1 = pageable, 2 = none). */
/* ABI 121: flyx_backend_api::prepare_strata_advice (ABI 60) and measure_attention (ABI 73) removed with
 * flyx_strata_request, flyx_strata_report, FLYX_STRATA_WIDTHS, the FLYX_STRATA_DEFAULT/MEASURED/CACHED/PINNED
 * sources and flyx_attention_point: FLYX_STRATA_ADVISE reports the backend's rule alone, nothing measured at load. */
/* ABI 122: flyx_tensor_view::read_batch (appended, with flyx_page_read): several aligned page reads of the shard in
 * flight at once; FLYX_PLE_HYBRID removed (FLYX_PLE_DISK keeps a row cache of ple_hot_bytes, none at 0);
 * flyx_prefill_input::prev_tokens / n_prev_tokens (appended): the tokens just before a pass that starts past 0; and
 * flyx_backend_api::seq_stops_on_device (appended): whether a sequence runs an adaptive round plan with its stopping
 * on the device, so the core chooses fixed widths itself where it does not (no flat checkpoint is chosen in the
 * backend any more); flyx_program::stop_mode (flyx_stop_mode, in place of earlier_checkpoints): how an adaptive round
 * stops, the drafter's word, and a parallel block drafter's first checkpoint may be 0 (a round that verifies none of
 * its drafts). */
/* ABI 123: flyx_resource_plan::carried_prefill_bytes (appended): optional [0, carried_prefill_bytes) prefix reserved
 * inside the pre-mapped streaming arena for a prefill pass's carried row buffers so wide prefills allocate 0 bytes
 * outside DevicePool and never chop high-zone pool weights at phase=0. */
/* ABI 124: explicit resource-plan operations replace phase-multiplexed set_resource_plan & flyx_resource_plan (and
 * remove phase=4 seed): reserve_resources, place_weights (taking flyx_res_layout), enter_prefill, enter_decode (taking
 * flyx_res_pass_plan), and clear_resources; adds flyx_res_slot, flyx_res_clobber, FLYX_RES_PIECE_PROMOTE on
 * flyx_res_piece::flags, and core-supplied held_peak_bytes / stage_ring_bytes. */
/* ABI 125: optional flyx_backend_api::prefill_prefetch (appended at tail): called before prefill planning and
 * enter_prefill with upcoming prompt tokens [pos, pos + n) and up to 8 preceding tokens so backends with off-device
 * tables (e.g. PLE on disk) can overlap host/SSD reads with planning and publish without touching device state. */
/* ABI 126: seq_limits takes the upcoming prompt end and reports the earliest local checkpoint that could
 * still be restored after reaching it. */
#define FLYX_BACKEND_ABI_VERSION 126u
#define FLYX_BACKEND_ENTRY "flyx_backend_get_api"
/* How a backend library exports its entry. */
#if defined(_WIN32)
#define FLYX_BACKEND_EXPORT __declspec(dllexport)
#else
#define FLYX_BACKEND_EXPORT __attribute__((visibility("default")))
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
  FLYX_DT_GGML_Q2_0 = 31
} flyx_dtype;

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

/* Residency caps use zero for automatic, one for all-cold. */
FLYX_ABI_INLINE uint32_t flyx_encode_cap(int32_t cap) { return cap < 0 ? 0u : (uint32_t)cap + 1u; }
FLYX_ABI_INLINE int32_t flyx_decode_cap(uint32_t value) { return value ? (int32_t)(value - 1u) : -1; }

/* One aligned page read of flyx_tensor_view::read_batch (ABI 122): offset, dst and bytes multiples of 4096; bytes past
 * the end of the file read as zeros. */
typedef struct {
  uint64_t offset;
  void* dst;
  size_t bytes;
} flyx_page_read;

/* A tensor of the model file (host memory, read-only). */
typedef struct {
  const char* name;            /* the file's name for it, e.g. "target.L3.attn.q" */
  int32_t dtype;               /* flyx_dtype */
  int32_t ndim;
  int64_t shape[4];
  const void* data;
  uint64_t nbytes;
  /* Optional borrowed shard handle, valid as long as data. read_at returns zero only after reading all bytes. */
  const void* file;
  uint64_t file_offset;          /* base GGUF tensor offset in this shard, unadjusted for sliced views */
  int (*read_at)(const void* file, uint64_t offset, void* dst, size_t bytes);
  /* ABI 122: optional; reads `count` pages of the same shard with many in flight at once.  Returns zero only after
   * reading every page; NULL where the shard reads one range at a time (read_at). */
  int (*read_batch)(const void* file, const flyx_page_read* reqs, size_t count);
} flyx_tensor_view;

/* ---- The model: weights, state, blocks ----------------------
 *
 * models/<arch> builds these from the model file.  A backend runs the block
 * kinds it implements and allocates the state the table declares; it does
 * not know which model it runs, and fails open() on a block it cannot run.
 * Indices are into the tables of flyx_model_desc; -1 means none.  A
 * backend may lay weights out as it likes (stack q|k|v, quantize what only
 * drafting reads) as long as the math below holds. */

/* How a linear's inputs are rounded before they meet its weight: part of the
 * weight's numerics contract (docs/design/numerics.md and
 * 0032).  models/ fills it from what the file says, so it is the same on
 * every backend and GPU; ops/ holds each rounding in float64. */
typedef enum {
  /* Each as PREFILL/DECODE: the inputs of passes of more than FLYX_MAX_ROWS rows / of rounds and shorter passes
   * (--activations names them so). */
  FLYX_ACT_FORMAT = 0,    /* the format's own in both: bf16 (bf16, F16, F32 and NVFP4 weights); binary16 over a row's
                             power-of-two scale (GGML blocks) */
  FLYX_ACT_Q8 = 1,        /* GGML blocks, q8/q8: 8-bit integers with a scale per 32 values (ops/dtype/ref.h:
                             round_q8), llama.cpp's q8_1 */
  FLYX_ACT_NVFP4_BF16 = 2,     /* NVFP4 weights, nvfp4/bf16: e2m1 values, an e4m3 scale per 16 and a scale per row
                             (ops/dtype/ref.h: round_nvfp4), then bf16 */
  FLYX_ACT_BF16 = 3,      /* MXFP4 weights, bf16/bf16: round_bf16 of the float32 values, the weights' values exact in
                             bf16 as well (vLLM's MXFP4 experts, Marlin) */
  FLYX_ACT_MXFP8 = 4,     /* MXFP4 weights, mxfp8/mxfp8: e4m3 values with a power-of-two scale per 32 (ops/dtype/ref.h:
                             round_mxfp8) on block-scaled tensor cores (SGLang's, FlashInfer's CUTLASS kernels) */
  FLYX_ACT_MXFP8_Q8 = 5,  /* MXFP4 weights, mxfp8/q8: FLYX_ACT_MXFP8's in prefill, FLYX_ACT_Q8's in rounds */
} flyx_activations;

/* Host memory in pieces of one size (ABI 22): bytes go piece after piece, so
 * memory of any snapshot's size is pieces any other snapshot gave back.  A
 * null piece is skipped (ABI 31): nothing is written there, or
 * read from there (the state its bytes would set is left as it is), so a
 * snapshot larger than the memory at hand goes a few pieces at a time; the
 * first piece (the header) is always given. */
typedef struct {
  void* const* pieces;
  int32_t n;
  int32_t pad0;
  uint64_t piece_bytes;  /* every piece; at least 4096 */
} flyx_host_pieces;

/* A weight: a tensor of the model file; an NVFP4 tensor comes with its scales. */
typedef struct {
  const flyx_tensor_view* t;
  const flyx_tensor_view* scale;    /* NVFP4: F8E4M3 [N, K/16]; else NULL */
  const flyx_tensor_view* scale2;   /* NVFP4: F32 [1]; else NULL */
  int32_t activations;                 /* flyx_activations */
  int32_t pad0;
} flyx_weight;

/* RMSNorm: y = x / sqrt(mean(x^2) + eps) * (offset + w).  w -1: no norm, y = x, where a block says it may be
 * none (an attention block's q_norm and k_norm). */
typedef struct {
  int32_t w;                           /* weight [n] */
  int32_t pad0;
  double offset, eps;
} flyx_norm;

/* Generalized norm for vision blocks (ABI 44): RMSNorm or LayerNorm with optional weight and bias. */
typedef enum {
  FLYX_NORM_RMS = 0,
  FLYX_NORM_LAYER = 1
} flyx_norm_kind;

typedef struct {
  int32_t kind;                        /* flyx_norm_kind */
  int32_t w;                           /* weight [n], -1 = none */
  int32_t b;                           /* bias [n], -1 = none */
  int32_t pad0;
  double offset, eps;
} flyx_vnorm;

/* A low-rank adapter on a linear y = W x (ABI 42): y = W x + scale b (a x), a [rank, in], b [out, rank], both bf16
 * (ABI 43: the scale; DV's canvas adapters have none, scale 1); a target's own may also be f16 or f32 (ABI 50: a PEFT
 * adapter given beside the model), which the backends run as bf16.  rank 0: none, as a block built zeroed has. */
typedef struct {
  int32_t a, b, rank;
  float scale;
} flyx_lora;

/* A layer's linears, in the order an array of adapters lists them (ABI 42). */
typedef enum {
  FLYX_LIN_Q = 0, FLYX_LIN_K = 1, FLYX_LIN_V = 2, FLYX_LIN_O = 3,
  FLYX_LIN_GATE = 4, FLYX_LIN_UP = 5, FLYX_LIN_DOWN = 6,
  FLYX_LINS = 7
} flyx_linear;

/* A relative attention's linears, in the order its array of adapters lists them (ABI 92). */
typedef enum {
  FLYX_REL_LIN_Q = 0, FLYX_REL_LIN_K = 1, FLYX_REL_LIN_V = 2, FLYX_REL_LIN_O = 3,
  FLYX_REL_LIN_GATE = 4, FLYX_REL_LIN_REL = 5,
  FLYX_REL_LINS = 6
} flyx_rel_linear;

/* A gated delta net's linears, in the order its array of adapters lists them (ABI 50). */
typedef enum {
  FLYX_GDN_LIN_QKV = 0, FLYX_GDN_LIN_Z = 1, FLYX_GDN_LIN_B = 2, FLYX_GDN_LIN_A = 3, FLYX_GDN_LIN_OUT = 4,
  FLYX_GDN_LINS = 5
} flyx_gdn_linear;

typedef enum {
  FLYX_STATE_KV = 1,     /* `layers` K/V caches of n_kv x head_dim per position */
  FLYX_STATE_GDN = 2,    /* gated delta net: state [nv][dv][dk], conv window [conv - 1][2 nk dk + nv dv] */
  FLYX_STATE_RING = 3,   /* `width` floats per position, kept for the positions a rollback can reach */
  /* DV's canvas (ABI 42, flyx_dv_block): per slot of `slots`, its next input token, its expected embedding (`width`
   * floats), its top `topk` candidates with their log-probabilities and its selector projection (`rank` floats); and
   * the position the canvas follows.  Not positional and not kept in checkpoints: a prefill, rewind or restore leaves
   * it unknown, and the drafter starts it over (only drafting reads it). */
  FLYX_STATE_CANVAS = 4,
  /* Causal short-convolution recurrent history (ABI 45): `conv - 1` rows of `channels` float32 values per logical
   * layer; folded to accepted rows at commit, rewound inside FLYX_ROUND_SLOTS, and saved in checkpoints/snapshots. */
  FLYX_STATE_SHORTCONV = 5,
  FLYX_STATE_INDEXER = 6, /* one raw index key of width head_dim per logical position */
  FLYX_STATE_PLE = 7      /* conv-1 rows of channels activations and width preceding token IDs */
} flyx_state_kind;

/* Per-sequence state.  Positional state (KV, RING) is rewritten after a
 * rollback; recurrent state (GDN, SHORTCONV) is folded to the accepted rows at
 * commit, rewound inside the last rounds and kept in checkpoints. */
typedef struct {
  int32_t kind;                        /* flyx_state_kind */
  int32_t draft;                       /* only drafting reads it, so it never changes the output */
  int32_t layers, n_kv, head_dim;      /* KV */
  int32_t nk, nv, dk, dv, conv;        /* GDN; SHORTCONV uses conv */
  int32_t width;                       /* RING; CANVAS: the hidden size */
  int32_t head_order;                  /* GDN: flyx_gdn_head_order */
  int32_t slots, topk, rank;           /* CANVAS (ABI 42): slots, candidates a slot keeps, the selector's rank */
  int32_t window;                      /* KV (ABI 45): sliding window size (> 0: fixed ring); 0 = full context */
  int32_t channels;                    /* SHORTCONV (ABI 45): channel count per logical layer */
  int32_t pad0;
} flyx_state;

/* Layouts a model file may store the same weights in.  A description names
 * the one its file has; nobody reorders a tensor on the host, a backend
 * reads (or uploads) it as it is. */

/* The rows of a gated attention's q weight (2 * n_heads * head_dim of them). */
typedef enum {
  FLYX_GATE_NONE = 0,               /* no output gate: n_heads * head_dim rows */
  FLYX_GATE_AFTER_Q = 1,            /* every head's q, then every head's gate */
  FLYX_GATE_PER_HEAD = 2            /* a head's q, then its gate, head after head (Qwen3.5 checkpoints, GGUF) */
} flyx_gate_layout;

/* The key head value head v of a gated delta net reads, r = nv / nk value
 * heads to a key head.  Every per-value-head tensor follows the same order. */
typedef enum {
  FLYX_GDN_HEADS_GROUPED = 0,       /* v / r: a key head's value heads side by side */
  FLYX_GDN_HEADS_TILED = 1          /* v % nk: the key heads in turn, r times over (GGUF) */
} flyx_gdn_head_order;

/* What a gated delta net's decay weight holds. */
typedef enum {
  FLYX_GDN_DECAY_LOG = 0,           /* A_log */
  FLYX_GDN_DECAY_NEG_EXP = 1        /* -exp(A_log) (GGUF's ssm_a) */
} flyx_gdn_decay;

typedef enum {
  FLYX_BLOCK_EMBED = 1,
  FLYX_BLOCK_ATTN = 2,
  FLYX_BLOCK_GDN = 3,
  FLYX_BLOCK_MLP = 4,
  FLYX_BLOCK_HEAD = 5,
  FLYX_BLOCK_MTP = 6,
  FLYX_BLOCK_DFLASH2 = 7,
  FLYX_BLOCK_DFLASH2_LAYER = 8,
  FLYX_BLOCK_DV = 9,           /* ABI 42 */
  FLYX_BLOCK_DV_LAYER = 10,    /* ABI 42 */
  FLYX_BLOCK_VISION_STEM = 11, /* ABI 44: patch embed + optional bias + optional pos embed / cls */
  FLYX_BLOCK_VIT_ATTN = 12,    /* ABI 44: bidirectional ViT self-attention */
  FLYX_BLOCK_VIT_MLP = 13,     /* ABI 44: ViT FFN (2-layer standard or 3-layer gated) */
  FLYX_BLOCK_VISION_MERGE = 14, /* ABI 44: spatial merge/pool + optional norm + 1/2-layer projector */
  FLYX_BLOCK_REL_ATTN = 15,    /* ABI 45: relative-bias + sink + shortconv + optional SWA attention */
  FLYX_BLOCK_MOE = 16,         /* ABI 45: sparse MoE with SiTU/SwiGLU + optional shortconv & attn-res/loop */
  FLYX_BLOCK_DSPARK = 17,      /* ABI 45: DSpark parallel block drafter with Markov RNN head */
  FLYX_BLOCK_DSPARK_LAYER = 18, /* ABI 45: one layer of DSpark */
  FLYX_BLOCK_DSPINE = 19,       /* ABI 51: DSpine, a block drafter whose rows pass a code bridge's message on */
  FLYX_BLOCK_DSPINE_LAYER = 20, /* ABI 51: a DSpine layer: a Qwen3 layer, then its bridge's read and write */
  FLYX_BLOCK_EAGLE4 = 21,       /* ABI 55: EAGLE-4, a one-layer drafter run a step a draft from target taps */
  FLYX_BLOCK_HC = 22,
  FLYX_BLOCK_PLE = 23,
  FLYX_BLOCK_KV_SHARED_MTP = 24, /* ABI 91: MTP on the target's K/V, a step a draft (Gemma 4's assistant) */
  FLYX_BLOCK_PER_LAYER_INPUT = 25 /* ABI 91: every layer's input of its own (Gemma 4's E2B / E4B) */
} flyx_block_kind;

/* Token rows -> residual rows: x = table[token] * scale, optionally followed by RMSNorm (has_norm != 0, ABI 45). */
typedef struct {
  int32_t hidden, vocab;
  int32_t table;                       /* [vocab, hidden] */
  int32_t has_norm;                    /* ABI 45: 1 = apply norm after lookup; 0 = none */
  flyx_norm norm;
  float scale;                         /* ABI 91: each row times scale (Gemma's sqrt(hidden)); 0 = 1 */
  int32_t pad0;
} flyx_embed_block;

typedef enum {
  FLYX_HC_EXPAND, FLYX_HC_MIX, FLYX_HC_SCATTER, FLYX_HC_COLLAPSE
} flyx_hc_phase;

/* EXPAND broadcasts token rows to the wide residual. MIX saves one injection coefficient per stream.
 * SCATTER adds the projected body output to each stream. COLLAPSE only mixes. */
typedef struct {
  int32_t phase, hidden, streams, rank, down, up, inject;
  flyx_norm norm;
} flyx_hc_block;

typedef struct {
  int32_t hidden, streams, ngram, heads_per_order, row_width, eos, table;
  int32_t key, value, conv_w, taps, dilation, state;
  flyx_norm norm_key, norm_query, norm_conv;
  const uint64_t* multipliers; /* ngram entries, newest token first; model-owned until close */
  const uint64_t* offsets;     /* (ngram - 1) * heads_per_order entries, order-major */
  const uint64_t* moduli;
} flyx_ple_block;

/* ABI 91 (Gemma 4's E2B / E4B): an input of its own for every layer, from the pass's tokens and its embedded rows x
 * (run after the embedding): pli[r] = (norm(proj(x[r]) * proj_scale) + table[token[r]] * table_scale) * mix, layers
 * times dim values a row, each layer's dim-wide slice normed alone.  An MLP block's per-layer stage reads its slice. */
typedef struct {
  int32_t hidden, layers, dim, vocab;
  int32_t table;                       /* [vocab, layers * dim] */
  int32_t proj;                        /* [layers * dim, hidden] */
  flyx_norm norm;                      /* [dim]: every layer's slice */
  float table_scale, proj_scale, mix;
  int32_t pad0;
} flyx_per_layer_input_block;

/* Which dims of a head an attention block's rotary turns, and at which frequencies (ABI 91,
 * flyx_attn_block::rope_kind).  PLAIN: the first rot_dim dims, halves rotated, pair i at theta^(-2i / rot_dim), with
 * YaRN's scaling where the block's yarn is active.  PROPORTIONAL (Gemma 4's global layers): the whole head's halves
 * rotated, pair i (dims i and i + head_dim / 2) at theta^(-2i / head_dim) for i < rot_dim / 2 and not rotated past
 * it: rot_dim dims turn, at the frequencies the whole head would give them; without YaRN and without 3D sections
 * (the backends refuse either beside it).  ops/rope/ref.h (proportional_inv_freq). */
typedef enum { FLYX_ROPE_PLAIN = 0, FLYX_ROPE_PROPORTIONAL = 1 } flyx_rope_kind;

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

/* x += o(attention(rope(q_norm(q)), rope(k_norm(k)), v) [* sigmoid(gate)]) with
 * q, k, v projections of norm(x); per head, causal over the sequence, keys
 * and values from its cache.  gate: the q weight also holds the gate's rows
 * (flyx_gate_layout).  Rotary (theta) on the first rot_dim dims of each
 * head, halves rotated.  q_norm and k_norm may be none (w -1: Llama's heads
 * go to the rotary as projected).  A backend built before
 * fails on such a block ("weight -1 missing": CUDA's at open, cpu_ref's in
 * the first pass) rather than computing anything else, so the ABI kept its
 * number. */
typedef struct {
  int32_t hidden, n_heads, n_kv, head_dim, rot_dim;
  int32_t gate;                        /* flyx_gate_layout */
  double theta;
  flyx_norm norm, q_norm, k_norm;
  int32_t q, k, v, o;
  int32_t kv;                          /* state: its K/V cache (layers 1) */
  /* ABI 43: the block's own adapters on q, k, v and o (flyx_linear order), in every pass that runs it (a V-LoRA,
   * python/convert --lora, or a PEFT adapter: --lora), one rank and scale on the linears that have one (ABI 50: rank 0
   * on the others, none there).  With an output gate (ABI 50) q's covers the gate's rows too, its b's rows in lora_gate's
   * layout, which may be another than the weight's (a PEFT adapter's are Hugging Face's, FLYX_GATE_PER_HEAD): the
   * backend reads them as it reads the weight's. */
  flyx_lora lora[4];
  /* ABI 44: 3D Multimodal RoPE (Qwen3.5/3.8). mrope_section[0..2] = (T, H, W) frequency pair counts summing to
   * rot_dim / 2 (all 0 = standard 1D RoPE). mrope_interleaved: 1 = interleaved T,H,W; 0 = contiguous chunks. */
  int32_t mrope_section[3];
  int32_t mrope_interleaved;
  int32_t lora_gate;                   /* ABI 50: flyx_gate_layout of lora[FLYX_LIN_Q]'s b rows (gate only) */
  int32_t body_only;                   /* input is already mixed; return projection without a residual add */
  int32_t has_indexer, index_q, index_k, index_heads, index_kv_heads, index_dim;
  int32_t group_size, token_budget, index_state;
  flyx_norm index_q_norm, index_k_norm;
  flyx_rope_yarn yarn;                 /* ABI 77: YaRN rotary scaling (factor <= 1.0: plain RoPE) */
  /* ABI 86 (gpt-oss): biases added to q, k, v and o's outputs (-1: none); sinks [n_heads]: a logit per head in the
   * denominator of every softmax of that head, its value read by none (-1: none); window: 0, every position up to
   * the query's, or > 0, the window positions up to it (the query's own included), its K/V state then a ring of
   * that window (flyx_state.window). */
  int32_t q_b, k_b, v_b, o_b;
  int32_t sinks;
  int32_t window;
  /* ABI 91 (Gemma 4): rope_kind, a flyx_rope_kind; scale, q.k's scale (0: 1 / sqrt(head_dim)); v_norm 1: each
   * head's v RMS-normed without a weight (k_norm's eps) before it is cached; v_from_k 1: v is k's projection (no v
   * weight, v -1), taken before k's norm and rotary; has_post_norm 1: x += post_norm(o(...)) (Gemma's post-attention
   * norm) instead of x += o(...), and no adapters beside it (the CUDA backend refuses it on a body, body_only, as
   * well); kv_shared 1: no k or v projection (k and v -1, k_norm none): its K/V state (kv) is another block's, which
   * writes it, this one only reading it (Gemma 4's layers that share an earlier one's cache, its assistant's layers).
   * Zero, as a block built zeroed has: plain rotary and none of the others. */
  int32_t rope_kind;
  float scale;
  int32_t v_norm, v_from_k;
  int32_t has_post_norm;
  int32_t kv_shared;
  flyx_norm post_norm;
} flyx_attn_block;

/* Gated delta net, as ops/ops.h: from h = norm(x), mixed = qkv(h) through
 * the causal conv (conv_w [2 nk dk + nv dv, conv]) and SiLU, q and k
 * l2-normalised, beta = sigmoid(b(h)), g = -exp(A_log) * softplus(a(h) +
 * dt_bias), the delta rule per value head over its state (with the q and k
 * of the key head head_order gives it), then x += out(out_norm(o) *
 * silu(z(h))) with out_norm per value head.  The weight A_log holds what
 * decay says. */
typedef struct {
  int32_t hidden, nk, nv, dk, dv, conv;
  flyx_norm norm, out_norm;
  int32_t qkv, z, b, a, out, conv_w, A_log, dt_bias;
  int32_t state;                       /* its GDN state */
  int32_t head_order;                  /* flyx_gdn_head_order, the state's too */
  int32_t decay;                       /* flyx_gdn_decay */
  /* ABI 50: the block's own adapters on qkv, z, b, a and out (flyx_gdn_linear order), as an attention block's (one
   * rank and scale on those that have one), their per-value-head rows (qkv's value rows, z's, b's, a's) and out's a's
   * columns in lora_head_order, which may be another than the weights' (a PEFT adapter's are Hugging Face's,
   * FLYX_GDN_HEADS_GROUPED): the backend reads them as it reads the weights. */
  flyx_lora lora[FLYX_GDN_LINS];
  int32_t lora_head_order;             /* flyx_gdn_head_order */
  int32_t body_only, out_gate_act;     /* output gate: 0 SiLU, 1 sigmoid. The convolution always uses SiLU. */
} flyx_gdn_block;

/* x += down(act(gate(h)) * up(h)), h = norm(x).  ABI 61: with body_only the input is already mixed (a body inside
 * hyper-connections, as an attention, gated delta net or MoE block's), so h = x, norm is none (w -1) and the block
 * writes its projection, x = down(silu(gate(x)) * up(x)), with no residual add. */
typedef struct {
  int32_t hidden, inter;
  flyx_norm norm;
  int32_t gate, up, down;
  flyx_lora lora[3];                   /* ABI 43: on gate, up and down, as an attention block's, of a plain block alone
                                        * (SwiGLU, none of the ABI 91 stages below: the backends refuse adapters beside
                                        * another activation, a post norm, an out scale or a per-layer stage) */
  int32_t body_only;                   /* ABI 61; of a plain block alone, as the adapters (the backends refuse a body
                                        * of another activation or with the ABI 91 stages below, which add to the
                                        * residual a body does not write) */
  /* ABI 91 (Gemma 4): act, a flyx_moe_act: FLYX_MOE_SWIGLU (silu(gate) * up) or FLYX_MOE_GELU_TANH (gelu_tanh(gate)
   * * up, Gemma's gelu_pytorch_tanh); the backends refuse the others here, whose parameters an MoE block holds;
   * has_post_norm 1: x += post_norm(down(...)) instead of x += down(...); has_out_scale 1: then x *= out_scale ([1],
   * Gemma's layer_scalar: the whole residual, after the add), only with has_post_norm (the backends refuse it
   * without; every Gemma MLP has both).  Zero, as a block built zeroed has: SwiGLU, neither. */
  int32_t act;
  int32_t has_post_norm;
  flyx_norm post_norm;
  int32_t has_out_scale, out_scale;
  /* ABI 91 (Gemma 4's E2B / E4B): has_per_layer 1, only with has_post_norm as has_out_scale: after the residual add,
   * before out_scale, x += per_layer_norm(per_layer_proj(act(per_layer_gate(x)) * pli[per_layer_index])), pli the
   * pass's FLYX_BLOCK_PER_LAYER_INPUT rows (block per_layer_input), act this block's. */
  int32_t has_per_layer, per_layer_input, per_layer_index;
  int32_t per_layer_gate, per_layer_proj; /* [dim, hidden], [hidden, dim] */
  int32_t pad1;
  flyx_norm per_layer_norm;
} flyx_mlp_block;

/* logits = w(norm(x)), optional softcapping (cap * tanh(logit / cap) when softcap > 0, ABI 45),
 * optional truncation to vocab_out unpadded tokens (0 = vocab, ABI 45), then token choice per row. */
typedef struct {
  int32_t hidden, vocab;
  flyx_norm norm;
  int32_t w;                           /* [vocab, hidden]; the embedding's table when tied */
  int32_t vocab_out;                   /* ABI 45: unpadded vocab exposed to sampling (0 = vocab) */
  float softcap;                       /* ABI 45: final logit softcap (0 = none) */
  int32_t pad0;
  /* ABI 92: the head's own adapter (a PEFT adapter: --lora), logits = w h + scale b (a h) before the softcap, a
   * [rank, hidden], b [vocab, rank] (every row of w's, the padding's too).  The target's logits take it; a drafter
   * that borrows this head may draft from w alone (its drafts, never the tokens decoding gives).  rank 0: none. */
  flyx_lora lora;
} flyx_head_block;

/* Multi-token prediction (python/reference/flyx_ref/mtp.py): from the
 * target's final-normed hidden at a position and the next token,
 * x = fc([norm_emb(embed table[token]) | norm_hidden(hidden)]), the attention
 * and MLP blocks, norm, the head's logits: the token after.  Its ring keeps the
 * target's final-normed hidden per position.
 * ABI 59: when has_hc != 0, ring holds the target's uncollapsed wide residual
 * (streams * hidden), norm_hidden has width streams * hidden applied per stream,
 * fc projects each stream independently from [norm_emb(e) | norm_hidden(h_c)],
 * hc_attn (MIX) and hc_ffn (MIX) wrap attn and mlp (which may be FLYX_BLOCK_MOE)
 * with HC scatter, the uncollapsed wide output feeds the next draft step, and
 * hc_head (COLLAPSE) collapses to hidden before head (norm.w == -1). */
typedef struct {
  int32_t embed, head, attn, mlp;      /* blocks (mlp may be FLYX_BLOCK_MOE when has_hc != 0) */
  flyx_norm norm_emb, norm_hidden, norm;
  int32_t fc;                          /* [hidden, 2 * hidden] */
  int32_t ring;                        /* state (width hidden, or streams * hidden when has_hc != 0) */
  int32_t has_hc, hc_attn, hc_ffn, hc_head; /* ABI 59: FLYX_BLOCK_HC blocks when has_hc != 0 */
} flyx_mtp_block;

/* Where a DFlash2 selector applies logit softcapping when softcap > 0 (ABI 46). */
typedef enum {
  FLYX_DFLASH2_SOFTCAP_BEFORE = 0,  /* cap * tanh(unary / cap) + edge */
  FLYX_DFLASH2_SOFTCAP_AFTER = 1    /* cap * tanh((unary + edge) / cap) */
} flyx_dflash2_softcap_mode;

/* DFlash2 block drafter (python/reference/flyx_ref/draft.py): `block`
 * rows (the anchor, then mask_token) through its layers, attending to the
 * context K/V and to each other (both ways unless causal; with a window, only
 * to the positions less than `window` from their own), then per row norm, the head's
 * top sel_topk, and the selector walk (sel_hid, sel_pred, sel_succ).  Its
 * context: fc(the residual rows tapped at n_taps points, side by side) ->
 * hidden_norm -> each layer's k (k_norm, rope) and v into its cache.  The
 * embedding and head blocks may hold packed GGML blocks.
 * ABI 49: convolutions optional (conv_taps 0: attn_conv_* and mlp_conv_* are
 * -1), the block's first drafting row draft_from (1: rows 1.., 0: the anchor's
 * too, predicting the token after it: up to `block` drafts), sel_hid optional
 * (-1: the selector's score with a unit gate), and q8_weights (a projection
 * precision hint beside a target of float weights).  ABI 52: the
 * selector optional (sel_rank 0: sel_pred, sel_succ and sel_hid are -1, the
 * walk takes the head's top sel_topk by their logits alone; DFlash: one, each
 * row's best).  ABI 80: causal (nonzero: each row of the block attends to the
 * context and to the block's rows up to its own, never to a later one, within
 * the window as above; its convolutions are causal either way, so no row then
 * reads a row after it and a block of fewer rows drafts the same first
 * drafts). */
typedef struct {
  int32_t hidden, n_heads, n_kv, head_dim, inter;
  int32_t block, mask_token, n_taps, conv_taps, conv_group, sel_rank, sel_topk;
  double theta;
  int32_t embed, head;                 /* blocks */
  int32_t first_layer, layers;         /* blocks of kind DFLASH2_LAYER */
  flyx_norm hidden_norm, norm;
  int32_t fc, sel_pred, sel_succ, sel_hid;
  int32_t kv;                          /* state: one cache per layer */
  int32_t window;                      /* sliding window of every layer; 0: none */
  float softcap;                       /* ABI 46: selector logit softcap (0 = none) */
  int32_t softcap_mode;                /* ABI 46: flyx_dflash2_softcap_mode */
  int32_t draft_from;                  /* ABI 49: the block's first row that drafts: 1, or 0 (the anchor's) */
  int32_t q8_weights;                  /* ABI 49: beside float target weights, 0: backend chooses, 1: request Q8_0 */
  int32_t causal;                      /* ABI 80: nonzero, the block's rows attend causally (see above) */
} flyx_dflash2_block;

/* A DFlash2 layer: attention (q, k, v, o; q/k norms; rotary on all dims) and
 * MLP, each wrapped in a grouped dynamic conv whose coefficients are
 * base [2][conv_taps][hidden] plus proj(h) when the block has convolutions
 * (conv_taps > 0; else attn_conv_* and mlp_conv_* are -1). */
typedef struct {
  flyx_norm norm, post_norm, q_norm, k_norm;
  int32_t q, k, v, o, gate, up, down;
  int32_t attn_conv_proj, attn_conv_base, mlp_conv_proj, mlp_conv_base;
} flyx_dflash2_layer_block;

/* DSpine block drafter (ABI 51; python/reference/flyx_ref/dspine.py): `block` rows (the anchor, then mask_token)
 * through its layers (DSPINE_LAYER blocks), each a Qwen3 layer whose attention sees the context K/V and the block's
 * rows up to its own (causal; with a window, only the positions less than `window` before its own), then the code
 * bridge's write.  With x_r row r's residual after the layer, rms_r = sqrt(mean(x_r^2)):
 *   c_r = sqrt(code) u_r / (|u_r| + bridge_eps), u_r = read (x_r / (rms_r + bridge_eps))      (r >= 1)
 *   c_0 = sqrt(code) codebook[anchor]
 *   x_r += rms_r write m_r,  m_r = sigmoid(gate c_r + pred c_{r-1} + gate_bias) * (prev c_{r-1})   (r >= 1)
 * (read and write the layer's).  Then per row r >= 1: norm, the head's `topk` best tokens (high to low, the lower
 * id on ties), and the walk: row r's draft is the candidate t maximising <x'_r, norm.w * head[t]> (the first on
 * ties), x'_r the row's last write redone with e = sqrt(code) codebook[the draft before it] (the anchor for row 1)
 * in place of c_{r-1}, from the x_r and c_r before that write.  No row reads a row after it: a block of fewer rows
 * drafts the same first drafts.  Its context is DFlash2's: fc(the residual rows tapped at n_taps points) ->
 * hidden_norm -> each layer's k (k_norm, rope) and v into its cache.  The embedding and head blocks may hold packed
 * GGML blocks.  Only drafting reads it: it never changes the output. */
typedef struct {
  int32_t hidden, n_heads, n_kv, head_dim, inter;
  int32_t block, mask_token, n_taps;
  int32_t code, rank, topk;            /* the bridge's code size and message rank; the walk's candidates (<= 16) */
  int32_t window;                      /* sliding window of every layer; 0: none */
  double theta, bridge_eps;
  int32_t embed, head;                 /* blocks */
  int32_t first_layer, layers;         /* blocks of kind DSPINE_LAYER */
  flyx_norm hidden_norm, norm;
  int32_t fc;
  int32_t codebook;                    /* [vocab, code] */
  int32_t gate, pred, prev;            /* [rank, code] */
  int32_t gate_bias;                   /* [rank] */
  int32_t kv;                          /* state: one cache per layer */
  int32_t float_weights;               /* beside a float target: AUTO lets the backend choose, or request Q8 / NVFP4 */
} flyx_dspine_block;

/* A DSpine layer: attention (q, k, v, o; q/k norms; rotary on all dims), MLP, and the bridge's read [code, hidden]
 * and write [hidden, rank] after them. */
typedef struct {
  flyx_norm norm, post_norm, q_norm, k_norm;
  int32_t q, k, v, o, gate, up, down;
  int32_t read, write;
  int32_t pad0;
} flyx_dspine_layer_block;

/* EAGLE-4 drafter (ABI 55; python/reference/flyx_ref/eagle4.py): one decoder layer run a step per draft, as MTP's,
 * from the target's residual rows at n_taps taps instead of its final-normed hidden.  All norms plain (w, eps).
 *   context features at position j (the residual rows tapped there): h_j = fc([fc_norm_i(tap_i)]_i)
 *   a step from (h, the next token t) at position j:
 *     x = [in_norm(embed[t]) | hidden_norm(h)]                    (2 hidden wide)
 *     q, k, v = x q^T, x k^T, x v^T; rotary (theta, every dim, halves rotated) at j; k and v into its cache
 *     r = h + o(attention over its cache: positions j' <= j, and j' > j - window when window > 0)
 *     r += down(silu(gate(post_norm(r))) * up(post_norm(r)))
 *     g = norm(r): the step's logits head g, and the next step's h
 *   the drafts: the n_cands best tokens by cand_up (cand_down g) (its low-rank scores over the vocabulary; the lower
 *   id on ties), each scored exactly head[t] . g; a draft the best of them (sampling: the target's noise over them).
 * Drafting from the anchor a at position p, h_{p-1} kept in its ring: step 1 (h_{p-1}, a) at p - 1, step i
 * (g_{i-1}, d_{i-1}) at p + i - 2.  Its context (after a pass) writes the K/V of the positions base - 1 ..
 * base + rows - 2 from (h_j, the token at j + 1) and keeps each h_j in the ring.  It reads the target's embedding
 * (embed); the head is its own.  Only drafting reads it: it never changes the output. */
#define FLYX_EAGLE4_MAX_TAPS 8
typedef struct {
  int32_t hidden, n_heads, n_kv, head_dim, inter;
  int32_t n_taps, target_hidden;
  int32_t window;                      /* sliding window of its attention; 0: none */
  double theta;
  int32_t embed;                       /* block: the target's embedding */
  int32_t fc;                          /* [hidden, n_taps * target_hidden] */
  flyx_norm fc_norm[FLYX_EAGLE4_MAX_TAPS];  /* one a tap, each over target_hidden */
  flyx_norm in_norm, hidden_norm, post_norm, norm;
  int32_t q, k, v, o;                  /* q [n_heads head_dim, 2 hidden], k and v [n_kv head_dim, 2 hidden] */
  int32_t gate, up, down;
  int32_t vocab;                       /* tokens it drafts: ids 0..vocab-1 (head and cand_up may hold padding rows) */
  int32_t head;                        /* [rows >= vocab, hidden] */
  int32_t cand_down, cand_up;          /* [cand_rank, hidden], [rows >= vocab, cand_rank] */
  int32_t cand_rank, n_cands;
  int32_t kv;                          /* state: its K/V cache */
  int32_t ring;                        /* state (width hidden): h per position */
  int32_t float_weights;               /* beside a float target: AUTO lets the backend choose, or request Q8 / NVFP4 */
} flyx_eagle4_block;

/* Multi-token prediction on the target's K/V (ABI 91; Gemma 4's assistant, transformers'
 * Gemma4AssistantForCausalLM): `layers` layers of its own width (FLYX_BLOCK_ATTN, kv_shared: q only, reading the K/V
 * of the target's last layer of its kind, sliding or global; FLYX_BLOCK_MLP), run a step a draft from (h, the token
 * t), at the anchor's position p every step: each step reads the target's K/V before p (a sliding layer's from
 * p - window + 1), and writes none.
 *   x = pre_proj [embed(t) | h]         (embed: the target's table and scale; h target_hidden wide)
 *   the layers; g = head.norm(x); h' = post_proj g: the next step's h
 *   the draft: the best of head.w[t] . g over every token (centroids -1), or over the tokens of the top_k clusters
 *   by centroids g (token_order: each cluster's vocab / n_centroids tokens in turn)
 * Step 1 takes the target's final-normed hidden at p - 1 (its ring) and the anchor; step i the step before's h' and
 * draft.  Its context keeps the target's final-normed hidden a position.  Only drafting reads it. */
typedef struct {
  int32_t hidden, target_hidden, vocab;
  int32_t embed;                       /* block: the target's embedding (its table and scale) */
  int32_t pre_proj, post_proj;         /* [hidden, 2 target_hidden], [target_hidden, hidden] */
  int32_t first_layer, layers;         /* blocks first_layer + 2 i (attention) and + 2 i + 1 (MLP) for i < layers */
  int32_t head;                        /* block: FLYX_BLOCK_HEAD, hidden wide, its own norm and table */
  int32_t target_head;                 /* block: the target's head, whose norm its ring's rows take */
  int32_t centroids, token_order;      /* [n_centroids, hidden], int32 or int64 [vocab] (each a token below vocab);
                                        * -1: every token scored */
  int32_t n_centroids, top_k;
  int32_t ring;                        /* state (width target_hidden): the target's final-normed hidden a position */
  int32_t float_weights;               /* its float linears under draft_weights=auto, beside any target: AUTO lets
                                        * the backend choose, or request EXACT (as stored), Q8 or NVFP4 */
} flyx_kv_shared_mtp_block;

/* The tree DV drafts (flyx_dv_block.tree; ops/draft/ref.h). */
typedef enum {
  FLYX_DV_TREE_BEAM = 0,  /* beam_tree, bifill-dv's DYN=T:W[:cov]: the `beam` best nodes a depth, then the T best */
  FLYX_DV_TREE_POOL = 1   /* pool_tree, ST T/R/1: rank tuples leaving the selector's best path once at rank <= R */
} flyx_dv_tree;

/* A layer of DV's canvas (ABI 42): the target's attention block `attn` and MLP block `mlp` run the canvas rows with
 * their base weights (never an adapter of the target's own), these norms in place of the blocks' norms, and an
 * adapter on each of the layer's linears (lora[flyx_linear]). */
typedef struct {
  int32_t attn, mlp;                   /* blocks of the target (FLYX_BLOCK_ATTN, FLYX_BLOCK_MLP) */
  flyx_norm norm, post_norm;           /* before the attention and before the MLP */
  flyx_lora lora[FLYX_LINS];
} flyx_dv_layer_block;

/* DV, bifill-dv's drafter (ABI 42; docs/design/dv.md, python/reference/flyx_ref/dv.py): `slots` canvas rows after a
 * round's anchor run the target's layers (DV_LAYER blocks, one per target layer) in a pass of their own, and a
 * selector grows the next round's tree from what they predict.  Its rounds are trees of drafts, chosen every round
 * beside rounds of other kinds (the engine's plain decoding and lookup rounds; pinned: alone).
 *   CONTEXT in a prefill program: the canvas starts over (every slot MASK, z = 0).
 *   CONTEXT in a round, after ACCEPT: the canvas pass.  With s the round's first position (its anchor's), slot w is
 *     a row at position s + 1 + w that sees the cache up to s, the anchor included, and every slot (causal: the
 *     slots up to itself), never the tree.  Its input is
 *       x_w = (cv_w == mask_token ? mask_emb : embedding[cv_w]) + res_out (silu(g) * u),  [u | g] = res_in z_w,
 *     cv_w and z_w the slot's input token and expected embedding (0 for a new slot); after the layers, norm and the
 *     head's weight give its logits: its `topk` best tokens (ties to the lower id), their probabilities p under the
 *     whole vocabulary, z' = sum over the first res_k of p_k embedding[i_k], and h, its normed hidden state.  The
 *     canvas then slides by the n tokens the round committed: slot w takes slot w + n's (none past the canvas: MASK,
 *     z = 0, no candidates), its input the top token where that has probability >= fill, else MASK.
 *   DRAFT (arg1 = FLYX_DRAFT_TREE): the round's tree of arg0 drafts from the slid canvas.  Depth d + 1 is slot d's
 *     candidates, scored by the selector after each candidate of slot d - 1 (the anchor for slot 0):
 *       S(prev, b) = (sel_alpha log max(p_b, 1e-9) + <A embedding[prev] * H h, B embedding[cand_b]> / sqrt(sel_rank))
 *                    / sel_temp,
 *     log-softmax over the slot's candidates, and the tree `tree` names (ops/draft/ref.h).  A canvas that is not the
 *     one the round before left (after a prefill, a rewind, a restore, a round of another kind) drafts arg0 MASKs
 *     under the anchor instead and starts over.
 * Only drafting reads the canvas and these weights: they never change the output. */
typedef struct {
  int32_t hidden, vocab;
  int32_t slots;                       /* N canvas rows */
  int32_t tree;                        /* flyx_dv_tree */
  int32_t tree_width;                  /* T: the drafts a tree holds at most (a round's DRAFT asks for arg0 <= T) */
  int32_t beam;                        /* BEAM: nodes kept a depth */
  int32_t cov;                         /* BEAM: an edge into slot d adds log max(sum_k exp(lp_k), 1e-6), lp_k =
                                          log max(p_k, 1e-9) over its topk candidates (ops::slot_coverage) */
  int32_t pool_ranks;                  /* POOL: the ranks a deviation from the selector's best path reaches */
  int32_t topk;                        /* candidates a slot keeps: 16 (bifill-dv's; the only count models/ give) */
  int32_t res_k;                       /* candidates z' sums: 16, the first res_k of the topk */
  int32_t mask_token;
  int32_t causal;                      /* a slot sees only the slots up to itself */
  float fill;                          /* a slot's top token is its next input from this probability on */
  float sel_temp;                      /* the selector's scores are divided by it (1: bifill-dv's) */
  int32_t embed, head;                 /* the target's blocks: the canvas reads the table and the head's weight */
  int32_t first_layer, layers;         /* DV_LAYER blocks, the target's layers in order */
  flyx_norm norm;                      /* the canvas's final norm, in place of the head's */
  int32_t mask_emb;                    /* [hidden] */
  int32_t res_in;                      /* [2 hidden, hidden]: u's rows, then g's */
  int32_t res_out;                     /* [hidden, hidden] */
  int32_t sel_rank;
  int32_t sel_a, sel_h, sel_b;         /* [sel_rank, hidden], float32 */
  int32_t sel_alpha;                   /* [1], float32 */
  int32_t canvas;                      /* state: FLYX_STATE_CANVAS */
} flyx_dv_block;

/* ---- Composable Vision Encoder Blocks (ABI 44) ----------------------------------
 * Parameterized building blocks shared across vision-language architectures
 * (Qwen3.5/3.8, SigLIP/Gemma3, Pixtral, InternVL, Llama4): adding a new VLM
 * describes its vision encoder using these blocks and a FLYX_PHASE_VISION
 * program under models/<arch>/ without changing any backend. */

typedef enum {
  FLYX_VACT_NONE = 0,
  FLYX_VACT_GELU_TANH = 1,   /* 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) */
  FLYX_VACT_GELU = 2,        /* 0.5 * x * (1 + erf(x / sqrt(2))) */
  FLYX_VACT_SILU = 3,
  FLYX_VACT_QUICK_GELU = 4   /* x * sigmoid(1.702 * x) */
} flyx_vact_kind;

typedef enum {
  FLYX_VPOS_NONE = 0,
  FLYX_VPOS_ADD_FIXED = 1,   /* pos_w [N, hidden] added directly row-by-row */
  FLYX_VPOS_BILINEAR_2D = 2, /* pos_w [pos_grid_h * pos_grid_w, hidden] bilinearly interpolated (align_corners=1)
                              * and ordered into spatial-merge blocks of merge_size x merge_size */
  FLYX_VPOS_BILINEAR_HALF_PIXEL = 3 /* half-pixel centers with border clamping */
} flyx_vpos_kind;

typedef enum {
  FLYX_VROPE_NONE = 0,
  FLYX_VROPE_AXIAL_2D = 1,   /* 2D axial RoPE over patch (h, w) in spatial-merge order (first half H, second half W) */
  FLYX_VROPE_PAIRWISE_WH = 2 /* adjacent pairs, width then height, one-based patch coordinates */
} flyx_vrope_kind;

typedef enum {
  FLYX_VMERGE_NONE = 0,
  FLYX_VMERGE_SPATIAL_CONCAT = 1, /* merge_size^2 consecutive rows concatenated -> [N / m^2, hidden * m^2] */
  FLYX_VMERGE_AVG_POOL_2D = 2     /* 2D average pool merge_size x merge_size per grid -> [N / m^2, hidden] */
} flyx_vmerge_kind;

/* Patch embedding linear (single weight or split temporal pair W0|W1 as in GGUF mmproj),
 * optional bias, optional positional embedding addition, optional pre-norm. */
typedef struct {
  int32_t in_dim;            /* patch vector width (e.g. 1536 = 2 * 3 * 16 * 16) */
  int32_t hidden;            /* ViT hidden width (e.g. 1152 on Qwen3.8-27B) */
  int32_t patch_w;           /* [hidden, in_dim] (or first half [hidden, in_dim/2] when patch_w2 >= 0) */
  int32_t patch_w2;          /* -1 = single weight; >= 0 = second temporal slice [hidden, in_dim/2] */
  int32_t patch_b;           /* [hidden], -1 = none */
  int32_t pos_mode;          /* flyx_vpos_kind */
  int32_t pos_w;             /* [pos_grid_h * pos_grid_w, hidden], -1 = none */
  int32_t pos_grid_h;        /* base grid height (e.g. 48) */
  int32_t pos_grid_w;        /* base grid width (e.g. 48) */
  int32_t merge_size;        /* spatial merge factor (e.g. 2) for BILINEAR_2D ordering */
  int32_t cls_token;         /* optional [hidden] prepended per image (-1 = none). With CLS, position mode is
                              * NONE or BILINEAR_HALF_PIXEL and rotary mode is NONE or PAIRWISE_WH. */
  int32_t cls_position;      /* optional [hidden] added to cls_token (-1 = none; ABI 57) */
  flyx_vnorm pre_norm;       /* optional norm after pos_embed (w = -1: none) */
} flyx_vision_stem_block;

/* Bidirectional block-diagonal ViT self-attention: x += [layer_scale *] o(attn(rope(q), rope(k), v)) + o_b.
 * Supports fused qkv or split q/k/v, optional biases, optional QK-norm, and arbitrary head_dim % 8 == 0. */
typedef struct {
  int32_t hidden, n_heads, head_dim;
  int32_t rope_mode;         /* flyx_vrope_kind */
  int32_t merge_size;        /* spatial merge factor for AXIAL_2D coordinates */
  int32_t pad0;
  double theta;              /* 2D RoPE base (e.g. 10000.0) */
  flyx_vnorm norm;           /* pre-attention norm */
  flyx_vnorm q_norm, k_norm; /* optional per-head Q/K norm (w = -1: none) */
  int32_t qkv, qkv_b;        /* fused [3*nh*hd, hidden] & [3*nh*hd] (-1 if split q/k/v) */
  int32_t q, k, v;           /* split [nh*hd, hidden] (-1 if fused qkv) */
  int32_t q_b, k_b, v_b;     /* split biases (-1 = none) */
  int32_t o, o_b;            /* [hidden, nh*hd] & [hidden] (-1 = none) */
  int32_t layer_scale;       /* optional [hidden] residual scale (-1 = none) */
  int32_t pad1;
} flyx_vit_attn_block;

/* ViT FFN: x += [layer_scale *] fc2(act(fc1(h)) [* up]) where h = norm(x). */
typedef struct {
  int32_t hidden, inter;
  int32_t gated;             /* 0: fc2(act(fc1(h))); 1: fc2(act(gate(h)) * fc1(h)) */
  int32_t act;               /* flyx_vact_kind */
  flyx_vnorm norm;           /* pre-MLP norm */
  int32_t fc1, fc1_b;        /* [inter, hidden] & [inter] (-1 = none) */
  int32_t gate, gate_b;      /* gated=1: [inter, hidden] & [inter] (-1 if !gated) */
  int32_t fc2, fc2_b;        /* [hidden, inter] & [hidden] (-1 = none) */
  int32_t layer_scale;       /* optional [hidden] residual scale (-1 = none) */
  int32_t pad0;
} flyx_vit_mlp_block;

/* Spatial merge / pooling + optional norm (before or after merge) + 1- or 2-layer projector to out_hidden. */
typedef struct {
  int32_t in_hidden;         /* ViT hidden width (e.g. 1152) */
  int32_t merge_size;        /* spatial merge factor (e.g. 2) */
  int32_t merge_mode;        /* flyx_vmerge_kind */
  int32_t post_norm;         /* 0: norm before merge (width in_hidden); 1: norm after merge (width merged_dim) */
  int32_t fc1_out;           /* intermediate dim of 2-layer projector (e.g. 4608), or 0 for 1-layer (fc2 only) */
  int32_t out_hidden;        /* LLM hidden width (e.g. 5120) */
  int32_t act;               /* flyx_vact_kind between fc1 and fc2 */
  int32_t pad0;
  flyx_vnorm norm;           /* post_ln (w = -1: none) */
  int32_t fc1, fc1_b;        /* [fc1_out, merged_dim] & [fc1_out] (-1 if fc1_out == 0) */
  int32_t fc2, fc2_b;        /* [out_hidden, fc1_out or merged_dim] & [out_hidden] (-1 = none) */
} flyx_vision_merge_block;

/* Relative-position-bias attention with per-query sink, Q/K/R L2 clipping, no-gamma V RMSNorm,
 * K/V/output causal short convolutions (optional per-head dynamic taps on global layers),
 * optional block attention-residual mixing, and optional cross-pass loop control (ABI 45). */
typedef struct {
  int32_t hidden, n_heads, n_kv, head_dim;
  int32_t d_rel, rel_extent, window, conv, log_scale_floor;
  float qk_clip, rel_clip, log_scale_alpha, eps;
  flyx_norm q_norm_in, k_norm_in, v_norm_in;
  int32_t q, k, v, o, gate;
  int32_t rel, rel_bias, q_clip_w, rel_clip_w, sink_proj;
  int32_t k_conv, v_conv, post_conv;
  int32_t k_conv_proj, v_conv_proj;    /* -1 on SWA layers; [conv * n_kv, hidden] on global layers */
  int32_t res_query;                   /* -1 on layer 0; [hidden] (SWA) or [3, hidden] (global) */
  int32_t res_push;                    /* 1: push inpSA to res_bank & replace cur; 0: cur = inpSA + out */
  int32_t loop_msg_query;              /* -1 on pass 0; [4, hidden] on looped passes */
  int32_t loop_rank;                   /* 0 on pass 0; rank of low-rank loop controllers */
  int32_t loop_ctrl_down[3], loop_ctrl_gain[3], loop_ctrl_forget[3]; /* Q, K, V controllers */
  int32_t kv, sconv;                   /* state indices: FLYX_STATE_KV and FLYX_STATE_SHORTCONV */
  /* ABI 92: the block's own adapters on q, k, v, o, gate and rel (flyx_rel_linear order; a PEFT adapter: --lora), as
   * an attention block's: y = W x + scale b (a x) on the rows the linear reads (q, gate and rel the q input's norm, k
   * and v their own), one rank and scale on those that have one, rank 0 on the others.  A block that shares its
   * weights with another visit of the layer (a looped pass) shares these too. */
  flyx_lora lora[FLYX_REL_LINS];
} flyx_rel_attn_block;

/* An expert's activation on its gate and up rows (ABI 86), and an MLP block's (ABI 91: SWIGLU or GELU_TANH,
 * flyx_mlp_block.act).  SWIGLU: silu(gate) * up.  SITU: Inkling-2's (situ_beta, situ_linear_beta).  SWIGLU_OAI
 * (gpt-oss): g = min(gate, act_limit), u = clamp(up, -act_limit, act_limit), (u + 1) * g * sigmoid(act_alpha * g).
 * GELU_TANH (ABI 91, Gemma 4): gelu_tanh(gate) * up.  ops/activation/ref.h. */
typedef enum { FLYX_MOE_SWIGLU = 0, FLYX_MOE_SITU = 1, FLYX_MOE_SWIGLU_OAI = 2, FLYX_MOE_GELU_TANH = 3 } flyx_moe_act;

/* Sparse Mixture-of-Experts block (ABI 45): optional depth-residual mix and cross-pass FFN controller,
 * RMSNorm, F32 router (softmax or sigmoid + optional bias), top-k routing with optional normalization & scale,
 * 3D gate and up [E, I, H] (fused [E, 2*I, H], or apart, ABI 86) + the activation + 3D down [E, H, I], optional
 * post-FFN shortconv. */
typedef struct {
  int32_t hidden, inter, n_experts, top_k, conv;
  int32_t gating;                      /* 0 = softmax, 1 = sigmoid */
  int32_t norm_weights;                /* 1 = normalize selected weights by sum + norm_eps */
  float route_scale, norm_eps, situ_beta, situ_linear_beta;
  flyx_norm norm;
  int32_t router, router_bias;         /* [E, H], [E] or -1 */
  int32_t gate_up, down;               /* 3D [E, 2*I, H] (gate half then up half), [E, H, I] */
  int32_t post_conv;                   /* [H, conv] or -1 */
  int32_t res_query;                   /* [H] or -1 */
  int32_t loop_rank;                   /* 0 on pass 0 */
  int32_t loop_ctrl_down, loop_ctrl_gain, loop_ctrl_forget;
  int32_t sconv, sconv_offset;         /* FLYX_STATE_SHORTCONV index and channel offset */
  /* gate_up -1: gate and up apart as two [E, I, H] weights; separate_gate_up runs them as two GEMMs, each in its
   * own dtype, else they are stacked at load into one [E, 2*I, H]. */
  int32_t body_only, separate_gate_up, gate, up;
  int32_t has_shared, shared_inter, shared_gate, shared_up, shared_down, shared_router;
  /* ABI 66: optional routing count prior per expert, [n_experts] non-negative counts
   * (0-65535, lossless integer routing counts from a model-provided reference corpus;
   * NULL = none).  Used only as an initial placement hint for expert offloading; never
   * affects math.  Model-owned until close (matching flyx_ple_block::multipliers). */
  const uint16_t* expert_prior;
  /* ABI 86 (gpt-oss): the activation (flyx_moe_act) and SWIGLU_OAI's alpha and limit; biases added to an expert's
   * gate, up ([E, I]) and down ([E, H]) outputs (-1: none); router_logit_b [E] added to the router's logits before
   * the gating (router_bias shifts the selection alone). */
  int32_t act;
  float act_alpha, act_limit;
  int32_t gate_b, up_b, down_b;
  int32_t router_logit_b;
  /* ABI 91 (Gemma 4's 26B-A4B), each off in a block built zeroed.  has_router_norm 1: the router reads
   * router_norm(x), an RMSNorm that is weightless where its w is -1 (then with offset 0: unlike a flyx_norm's none,
   * it still normalizes), times router_in [H] (-1: none) and router_mul (0: 1), not the experts' normed rows;
   * has_expert_scale 1: the routed weights times expert_scale [E] after their normalization; has_mlp 1: the MLP
   * block `mlp` (FLYX_BLOCK_MLP of this block's width: its own norm before it, its post_norm after, which it must
   * have, and no out_scale, per-layer stage or adapters, which the backends refuse there) runs beside the experts
   * on the same rows, its output added to theirs; has_post_norm 1: the experts' output normed (post_norm) before
   * that sum; has_out_norm 1: x = (x + out_norm(the sum)) * out_scale ([1], -1: 1) in place of x += it.  The CUDA
   * backend takes has_mlp, has_post_norm and has_out_norm together, on a block without a ShortConv, depth-residual
   * mix, loop controller, down biases or shared experts. */
  int32_t has_router_norm;
  flyx_norm router_norm;
  int32_t router_in;
  float router_mul;
  int32_t has_expert_scale, expert_scale;
  int32_t has_mlp, mlp;
  int32_t has_post_norm;
  flyx_norm post_norm;
  int32_t has_out_norm;
  flyx_norm out_norm;
  int32_t out_scale;
  int32_t expert_residency_step;  /* movable expert prefixes, 0: any exact prefix */
  /* ABI 92: the routed experts' own adapters on gate, up and down (flyx_linear's order from FLYX_LIN_GATE; a PEFT
   * adapter: --lora), one rank and scale on those that have one, rank 0 on the others.  Expert e's
   *   gate_e(h) = W_gate[e] h + scale b[e] (a h)        a [rank, H] every expert's, b [E, I, rank] an expert's own
   *   up_e(h)   likewise
   *   down_e(t) = W_down[e] t + scale b (a[e] t)        a [E, rank, I] an expert's own, b [H, rank] every expert's
   * before the biases and the activation as the weights' products are; whether gate and up are stored fused or apart.
   * The router and the shared expert have none. */
  flyx_lora lora[3];
} flyx_moe_block;

/* One layer of a DSpark parallel block drafter (ABI 45): per-layer context tap mix + K/V projection,
 * non-causal block attention over context K/V (optional sliding window) and block rows, SwiGLU MLP. */
typedef struct {
  int32_t window;                      /* 0 = full context; > 0 = sliding window (e.g. 1025) */
  int32_t kv;                          /* state: FLYX_STATE_KV (draft = 1, layers = 1, window = window) */
  flyx_norm norm, post_norm, q_norm, k_norm, k_ctx_norm, ctx_norm;
  int32_t q, k, v, o, k_ctx, v_ctx, ctx_mix;
  int32_t gate, up, down;
} flyx_dspark_layer_block;

/* DSpark parallel block drafter with Markov RNN head (ABI 45). */
typedef struct {
  int32_t hidden, n_heads, n_kv, head_dim, inter;
  int32_t block, n_taps, markov_rank, vocab_out;
  double theta;
  float softcap;
  int32_t embed, head;                 /* target embed & head blocks */
  int32_t first_layer, layers;         /* FLYX_BLOCK_DSPARK_LAYER blocks */
  flyx_norm tok_norm, norm, markov_ctx_norm;
  int32_t mask_embd;                   /* [block - 1, hidden] */
  int32_t markov_ctx_mix;              /* [n_taps] */
  int32_t markov_w1;                   /* [vocab_out, markov_rank] */
  int32_t markov_w2, markov_w2_b;      /* [vocab_out, markov_rank], [vocab_out] or -1 */
  int32_t joint_proj, joint_proj_b;    /* [3*markov_rank, 2*hidden + 2*markov_rank], [3*markov_rank] */
  int32_t ring;                        /* state: FLYX_STATE_RING (width = hidden, f_rnn per pos) */
} flyx_dspark_block;

typedef struct {
  int32_t kind;                        /* flyx_block_kind */
  int32_t pad0;
  union {
    flyx_embed_block embed;
    flyx_attn_block attn;
    flyx_gdn_block gdn;
    flyx_mlp_block mlp;
    flyx_head_block head;
    flyx_mtp_block mtp;
    flyx_dflash2_block dflash2;
    flyx_dflash2_layer_block dflash2_layer;
    flyx_dv_block dv;                  /* ABI 42 */
    flyx_dv_layer_block dv_layer;      /* ABI 42 */
    flyx_vision_stem_block vision_stem;   /* ABI 44 */
    flyx_vit_attn_block vit_attn;         /* ABI 44 */
    flyx_vit_mlp_block vit_mlp;           /* ABI 44 */
    flyx_vision_merge_block vision_merge; /* ABI 44 */
    flyx_rel_attn_block rel_attn;      /* ABI 45 */
    flyx_moe_block moe;                /* ABI 45 */
    flyx_dspark_block dspark;          /* ABI 45 */
    flyx_dspark_layer_block dspark_layer; /* ABI 45 */
    flyx_dspine_block dspine;             /* ABI 51 */
    flyx_dspine_layer_block dspine_layer; /* ABI 51 */
    flyx_eagle4_block eagle4;             /* ABI 55 */
    flyx_hc_block hc;
    flyx_ple_block ple;
    flyx_kv_shared_mtp_block kv_shared_mtp;     /* ABI 91 */
    flyx_per_layer_input_block per_layer_input; /* ABI 91 */
  };
} flyx_block;

typedef struct {
  int32_t hidden, vocab;               /* the residual stream's width, the vocabulary */
  int32_t n_weights, n_states, n_blocks;
  const flyx_weight* weights;
  const flyx_state* states;
  const flyx_block* blocks;
  /* ABI 79: nonzero, this model's own while it lives (no other model of the process has had it); its weights' bytes do
   * not change while it lives, so a backend may keep what it read from them (CUDA: the experts' profile fingerprint)
   * under it.  0: no such promise, read them again. */
  uint64_t instance;
} flyx_model_desc;

/* ---- Program nodes ---------------------------------------------------------- */

typedef enum {
  FLYX_NODE_RUN = 1,     /* run `block` on the pass's rows: embedding, mixer, MLP; head (arg0 = 1: last row only);
                             * arg1 = FLYX_RUN_SAMPLED: skipped by a prefill pass that samples nothing (ABI 91) */
  FLYX_NODE_TAP,         /* residual rows -> feature slot arg0 of drafter `block`; arg1 = FLYX_TAP_NORMED: through
                             * the norm of the drafter's head block first (DSpark: ABI 45, DFlash2: ABI 46) */
  FLYX_NODE_DRAFT,       /* drafter `block` proposes arg0 tokens after the anchor; arg1 = FLYX_DRAFT_TREE: a
                             * tree of them, which the round verifies as a tree (ABI 24) */
  FLYX_NODE_CONTEXT,     /* drafter `block` takes the pass's rows (a round's: the accepted ones) as context; DV's
                             * (ABI 42): its canvas pass in a round, starting its canvas over in a prefill */
  FLYX_NODE_ACCEPT,      /* compare drafts with the target's choices, advance, emit */
  FLYX_NODE_COMMIT,      /* fold recurrent state to the accepted rows */
  FLYX_NODE_GIVEN,       /* the launch's drafts (gen.drafts) are the round's arg0 drafts; no drafter runs (block -1);
                             * arg1 = FLYX_GIVEN_TREE: they form a tree (gen.parents) */
  /* Depth-residual bank and looped-pass control nodes (ABI 45, pass-local scratch):
   *   RES_RESET    clear res_bank (arg0 = capacity in blocks)
   *   LOOP_PRELUDE snapshot prelude = cur and prelude_blocks = res_bank
   *   LOOP_NEXT    loop_bank = res_bank[prelude_size + 1 .. end], loop_bank_out = cur,
   *                cur = prelude, res_bank = prelude_blocks
   *   RES_MIX      cur = attn_res_mix(res_bank, cur, weight arg0) */
  FLYX_NODE_RES_RESET = 8,
  FLYX_NODE_LOOP_PRELUDE = 9,
  FLYX_NODE_LOOP_NEXT = 10,
  FLYX_NODE_RES_MIX = 11
} flyx_node_kind;

/* FLYX_NODE_RUN's arg1: a prefill pass that samples nothing skips the block, whose rows feed nothing but the head
 * (no cache: Gemma 4's layers on another's K/V, transformers' kv_shared_layers).  The rows' residuals stay as the
 * block before left them, which is what a drafter's context of those rows reads (the sampled row's: every block's).
 * A backend may run it anyway (a pass that keeps a checkpoint inside it).  A pass that skips it saves no pre-head
 * vector for replay_head (ABI 58): its last row's residual is not the head's input. */
#define FLYX_RUN_SAMPLED 1
/* FLYX_NODE_TAP's arg1:
 *   FLYX_TAP_NORMED  (1): copy after the norm of the drafter's head block (the target's output norm, or identity
 *                         when head.norm.w == -1) — the target's final hidden state.
 *   FLYX_TAP_HC_MEAN (2): arithmetic mean across hyper-connection streams of the wide residual (ABI 59), leaving
 *                         the wide residual untouched. */
#define FLYX_TAP_NORMED 1
#define FLYX_TAP_HC_MEAN 2
/* FLYX_NODE_GIVEN's arg1: the round verifies a tree of drafts (docs/design/tree-verification.md). */
#define FLYX_GIVEN_TREE 1
/* FLYX_NODE_DRAFT's arg1: the drafter proposes its arg0 drafts as a tree, best first by its own scores (each node
 * the most likely continuation of one already in the tree), and the round verifies the tree.  A backend refuses a
 * drafter that cannot (ABI 24).  DV drafts nothing but trees, its own (flyx_dv_block, ABI 42). */
#define FLYX_DRAFT_TREE 1

typedef struct { int32_t kind, block, arg0, arg1; } flyx_node;

/* ---- Program: what a backend is asked to run ---------------------------- */

typedef enum { FLYX_PHASE_PREFILL = 0, FLYX_PHASE_ROUND = 1, FLYX_PHASE_VISION = 2 } flyx_phase;

/* Intra-round adaptive stopping mode (ABI 122, flyx_program::stop_mode): declared by the drafter, not guessed by the
 * backend from block types. */
typedef enum {
  FLYX_STOP_NONE = 0,         /* fixed width (n_checkpoints == 0) */
  FLYX_STOP_BLOCK = 1,        /* parallel block drafted once, then stop_decide_block picks verify checkpoint (may start at 0) */
  FLYX_STOP_STEP = 2,         /* sequential step-wise drafting; stopping verifies the checkpoint drafted to (checkpoints >= 1) */
  FLYX_STOP_STEP_EARLIER = 3, /* sequential with cheap refinement steps; stopping may verify any earlier checkpoint up to drafted */
} flyx_stop_mode;

typedef struct {
  int32_t phase;                /* flyx_phase */
  int32_t width;                /* round: drafts verified per round (0 = plain decode) */
  int32_t max_rows;             /* prefill: largest chunk; round: width + 1 */
  int32_t n_nodes;
  const flyx_node* nodes;
  /* Optional intra-round stopping checkpoints (ABI 41; 0 = fixed width): n_checkpoints sorted verify widths
   * 0 <= w_0 < ... < w_{n-1} == width.  Only FLYX_STOP_BLOCK may start at checkpoints[0] == 0 (its block is drafted
   * before the stop, which may then verify none of it); FLYX_STOP_STEP and FLYX_STOP_STEP_EARLIER require w_0 >= 1.
   * Backends that do not lower adaptive plans may refuse n_checkpoints > 0. */
  int32_t n_checkpoints;
  const int32_t* checkpoints;
  /* With checkpoints: how the round stops (flyx_stop_mode, ABI 122), the drafter's word (interfaces/model.h:
   * stop_mode).  The policy's costs are whole rounds', draft steps and verify rows, and a stop has paid its steps: an
   * earlier checkpoint than the one drafted to (FLYX_STOP_STEP_EARLIER) is priced right only where a step costs little
   * beside a verify row. */
  int32_t stop_mode; /* flyx_stop_mode (ABI 122) */
  /* ABI 75: a prefill plan of its own (a prefill loan's wider passes): nonzero, its row buffers are its
   * own, allocated and zeroed by lower and freed by plan_free, and the load's shared prefill buffers and width are left
   * as they are (the sessions keep reading them). 0: a pass-by-pass or auto plan borrows the load's buffers,
   * grown to max_rows. An explicit layer-by-layer plan owns its row buffers for the requested layout.
   * Only a temporary plan may use retained expert pages. */
  int32_t temporary;
  /* ABI 90 (PR 4): the exact execution path the backend runs (0 = auto: the backend's old heuristic, as before;
   * nonzero: the backend executes exactly this path and never auto-chooses another). cold_path: 0 auto,
   * 1 gpu_reads_ram, 2 gpu_and_cpu, 3 cpu. order: 0 auto, 1 pass_by_pass, 2 layer_by_layer. Old callers zero
   * these (auto), so default-off behavior is identical. */
  int32_t cold_path;
  int32_t order;
  /* ABI 93: maximum rows per sub-pass for explicit layer_by_layer. Required in that order, zero otherwise. */
  int32_t sub_rows;
} flyx_program;
/* flyx_program ABI 90 path values (0 = auto in each axis). */
enum {
  FLYX_PROGRAM_COLD_AUTO = 0,
  FLYX_PROGRAM_COLD_GPU_READS_RAM = 1,
  FLYX_PROGRAM_COLD_GPU_AND_CPU = 2,
  FLYX_PROGRAM_COLD_CPU = 3,
  FLYX_PROGRAM_ORDER_AUTO = 0,
  FLYX_PROGRAM_ORDER_PASS_BY_PASS = 1,
  FLYX_PROGRAM_ORDER_LAYER_BY_LAYER = 2
};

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

/* ---- Generation parameters and results ------------------------------------- */

/* Token choice and stop conditions, see ops/sampling/sampling.h for the exact meaning. */
typedef struct {
  float temperature;            /* 0 = greedy */
  float top_p;                  /* 1 = off */
  int32_t top_k;                /* 0 = off */
  /* What a token already chosen in this reply loses from its logit: presence
   * once, frequency per time it was chosen (0 = off).  The backend counts the
   * reply's tokens as it emits them, from set_reply() on. */
  float presence_penalty;
  float frequency_penalty;
  int32_t pad0;
  uint64_t seed;                /* sampling noise is keyed on (seed, position, token) */
  int32_t n_stop_ids;           /* stop_ids[0, min(n_stop_ids, FLYX_MAX_STOP_IDS)) are read */
  int32_t stop_ids[FLYX_MAX_STOP_IDS];
  int32_t limit;                /* stop once the position reaches this */
  /* The tokens the first token this launch (or prefill) chooses may be: bit
   * v % 32 of word v / 32 set = allowed; ceil(vocab / 32) words; NULL = any.
   * Read during the call (copied); the later rows of a round are not masked.
   * See ops/sampling/sampling.h for how a mask meets top-k and top-p. */
  const uint32_t* mask;
  /* A round's drafts, in place of the drafter's (drafts looked up in the
   * sequence itself), and the drafts of a round with a FLYX_NODE_GIVEN
   * node: drafts[i] is the draft for position drafts_at + i, drafts_at
   * being the position after the round's anchor.  Rows past n_drafts get
   * token 0.  Read during launch() only (copied); NULL = the drafter's own.
   * The engine passes them only with no other round in flight, so drafts_at
   * is exact. */
  const int32_t* drafts;
  int32_t n_drafts;
  int32_t drafts_at;
  /* The tree of a round whose plan's GIVEN node has arg1 = FLYX_GIVEN_TREE: draft i is a child of draft
   * parents[i] (-1: of the round's anchor), parents[i] < i.  NULL: a chain (parents[i] = i - 1); rows past
   * n_drafts continue the chain of the row before them.  Read during launch() only (copied). */
  const int32_t* parents;
  /* Relaxed acceptance (lossy; both 0: off, a draft is accepted only when it is the target's own choice).  At a row,
   * a child draft also qualifies when the target gives its token a probability (softmax of the logits over the
   * temperature, 1 when greedy, after penalties) of at least accept_min_p times the row's highest, or above
   * min(accept_typical, sqrt(accept_typical) * exp(-entropy)); of the qualifying children the most probable is taken,
   * and the round ends with the target's own choice at the last row taken.  See ops/sampling/sampling.h. */
  float accept_min_p;
  float accept_typical;
  /* Optional intra-round confidence stopping policy (ABI 41): read during launch() on adaptive plans (copied);
   * NULL or !enabled runs the plan's full width. */
  const flyx_stop_policy* stop_policy;
} flyx_gen_params;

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
   * top candidate and logit margin over the runner-up, independent of drafter architecture. */
  float draft_prob[FLYX_MAX_ROWS];
  float draft_margin[FLYX_MAX_ROWS];
} flyx_round_result;

typedef struct {
  char name[96];
  int32_t sm_major, sm_minor, sm_count;
  /* Whether the backend computes NVFP4 inputs (FLYX_ACT_NVFP4_BF16) on this device (ABI 25): the engine opens a model
   * whose file says NVFP4 inputs with bf16 ones where it does not. */
  int32_t fp4_inputs;
  uint64_t mem_total, mem_free;
  /* Minimum free device bytes at discovery (ABI 53; 0 when unconstrained). May include a live system memory budget
   * beside the allocator's floor. The planner clamps any smaller --vram-reserve to this value for the initial fit. */
  uint64_t reserve_floor;
  /* Launch-grid ceiling (ABI 66; 0 = unlimited), filled by probe(): the most rows a single kernel
   * launch can place, one row per grid.y or grid.z entry, before any opened model's narrower
   * kernel limits. This is not a prefill pass limit: lower() takes pass-by-pass passes up to the
   * opened model's flyx_backend_abilities::prefill_launch_rows. */
  int32_t max_prefill_rows;
  /* The card as a model repository's flyx-tiers.json names the cards it was measured on (ABI 78): whether a display
   * is active on it (1), none is (0) or that is unknown (-1), and its whole memory as nvidia-smi's memory.total says
   * (NVML's total, what the driver keeps for itself included; 0 unknown, as on a device without NVML or a MIG
   * slice, whose card is larger than the device). */
  int32_t display;
  uint64_t mem_card;
} flyx_device_info;

/* Why the clocks are below their maximum (flyx_device_stats.clock_limits). */
enum {
  FLYX_CLOCK_IDLE = 1u << 0,         /* nothing to run */
  FLYX_CLOCK_POWER_CAP = 1u << 1,    /* the power limit (or a power brake) */
  FLYX_CLOCK_THERMAL = 1u << 2,      /* temperature */
  FLYX_CLOCK_HW_SLOWDOWN = 1u << 3,  /* a hardware slowdown signal */
  FLYX_CLOCK_APP_SETTING = 1u << 4,  /* application clocks set by someone */
  FLYX_CLOCK_SYNC_BOOST = 1u << 5,
  FLYX_CLOCK_DISPLAY = 1u << 6       /* the display's clock setting */
};

/* PCIe counters for the last completed instrumented request. Class samples are independent
 * measurements of fixed-width rounds. Seconds include the kernels in each class. */
typedef enum {
  FLYX_BUS_COLD_EXPERTS, FLYX_BUS_HOSTED_COPIES, FLYX_BUS_EXACT_HOST_ROWS,
  FLYX_BUS_STAGING, FLYX_BUS_MAINTENANCE, FLYX_BUS_OTHER, FLYX_BUS_CLASSES
} flyx_bus_class;
typedef struct {
  uint64_t rx_bytes, tx_bytes;
  double seconds;
} flyx_bus_interval;
typedef struct {
  uint64_t rounds, tokens, samples;
  flyx_bus_interval decode, classes[FLYX_BUS_CLASSES];
  uint64_t hosted_scan_payload_bytes, exact_scan_payload_bytes; /* logical history before the query rows */
  double estimated_rx_per_round[FLYX_BUS_CLASSES], estimated_tx_per_round[FLYX_BUS_CLASSES];
  double process_cpu_seconds;
  int32_t hosted_copies, scanned_prefix;
  uint32_t present, counters_valid, shared_device, path;
  uint64_t epoch;
  uint64_t reference_rounds, observed_visits[FLYX_BUS_CLASSES], represented_visits[FLYX_BUS_CLASSES];
  flyx_bus_interval reference, observed[FLYX_BUS_CLASSES];
  flyx_bus_interval copy_transitions, reference_transitions; /* one-time K/V staging inside decode */
} flyx_bus_bill;

/* The loaded plan's figures from the backend (ABI 67): which cold-expert
 * arithmetic the loaded model runs, the machine's rates for every candidate choice, and counters of what the loaded
 * choice did.  Rates in bytes/s, 0 where not measured; counters accumulate from the load (the engine takes their
 * differences over a request). */
typedef struct {
  int32_t cpu_threads, pad0;
  double gpu_read, cpu_read; /* simultaneous; point 0: the GPU alone (cpu_threads 0) */
} flyx_ddr_point;
#define FLYX_MAX_DDR_POINTS 8
typedef struct {
  uint64_t machine;      /* the rates' machine identity (GPU, PCI slot, driver, CPU, threads): keys a calibration */
  int32_t choice;        /* nonzero: routed experts are offloaded where the cold path, rounds and order apply */
  int32_t path;          /* the loaded cold path: 1 mapped, 2 hybrid, 3 the CPU path (0: none offloaded) */
  int32_t rounds;        /* NVFP4 rounds' kernels: 0 tensor cores (mma), 1 vector, 2 8-bit inputs (q8) */
  int32_t cpu_gpu_order; /* the CPU path's dots in the GPU's q8 order */
  int32_t exact_situ;
  int32_t cpu_threads, hybrid_threads;
  int32_t n_ddr;         /* points of the shared DDR envelope in ddr (0: not probed) */
  double link;           /* pinned host-to-device copies */
  double cpu_dot[2];     /* the CPU path's cold dots, one row: ggml's order, the GPU's q8 order */
  double hybrid_dot[3];  /* the hybrid's gate and up on the CPU, one row, per rounds kernel (0 under mma) */
  flyx_ddr_point ddr[FLYX_MAX_DDR_POINTS];
  double resident;       /* resident experts a layer, mean over the offloaded layers */
  /* Decode rounds since load: routed (row, expert) pairs, the cold ones among them; the CPU path's cold seconds and
   * bytes. */
  uint64_t decode_pairs, decode_cold, cpu_cold_bytes;
  double cpu_cold_seconds;
  /* What a switch of the cold path in this process would redo, as this load and its requests timed it (the switch's
   * cost): round graphs captured and their seconds; the CPU path's worker pool start, its expert exchanges (placed
   * from the decode profile at load, moved between requests) and their seconds; the mapped path's page
   * redistributions past the load's and their seconds. */
  uint64_t graph_captures, exchanges, redistributed_pages;
  double capture_seconds, pool_start_seconds, exchange_seconds, redistribute_seconds;
  /* On the mapped path, of its decode pairs the ones the CPU path's placement would have missed on the same routes
   * (its planned residents first by decode heat, else the shipped prior); 0 elsewhere. */
  uint64_t decode_cold_cpu_path;
  /* ABI 68: the hybrid's mode now (flyx_cold_plan::hybrid_mode's numbering; 0 where the path is not the hybrid), for
   * rounds of fewer rows than a wide round and for wide ones (the online take may choose it per row class). */
  int32_t hybrid_mode, hybrid_mode_wide;
  /* ABI 111: measured mapped-host read rate, multi-row CPU cold FLOP/s ceiling, and gather break-even telemetry. */
  double link_mapped;             /* solo GPU kernel mapped-host read rate (bytes/s, 0 if unmeasured) */
  double cpu_cold_flops[3];       /* CPU multi-row cold-expert compute ceiling (FLOP/s) per rounds kernel */
  double host_read_measured;      /* measured in-place kernel host-read rate (bytes/s, 0 if unmeasured) */
  double gather_overhead_ms;      /* measured side-stream cold-expert gather fixed overhead (ms) */
  double gather_save_per_cold_ms; /* measured side-stream gather saving per cold expert (ms) */
  int32_t cold_worker_threads; /* ABI 118: worker count used to select a concurrent DDR measurement */
} flyx_plan_facts;

/* ABI 68: a cold-expert plan applied to a loaded model between requests (plan_apply), only what the loaded
 * representation computes with the same bits: the hybrid's online take seeded (or restarted) from a share.  -1 keeps
 * a field. */
typedef struct {
  int32_t hybrid_start;  /* every slot's share at the restart (0..255, of a visit's host candidates) */
  int32_t hybrid_cap;    /* the take's ceiling (0..255) */
  int32_t hybrid_mode;   /* what a share hands the CPU: 1 gate|up, 2 whole pairs (gate|up, SiTU and down); where the
                            load takes both modes a prior the online take keeps until its first mode trial decides */
  /* 0: a prior, the share of every slot the take has not measured yet (at least its probe step); what it learned
   * stays.  1: the take restarted from hybrid_start within hybrid_cap, what it learned forgotten (tests). */
  int32_t hybrid_restart;
  uint64_t epoch;        /* the engine's plan epoch, reported back in flyx_cold_state */
} flyx_cold_plan;

/* What runs (plan_apply's report). The expert arithmetic field occupies former zeroed ABI 75 padding.
 * Under ABI 90, PLACEMENT_INVARIANT denotes non-split-pinned cold execution (mapped and Gate 4 KL-equivalent
 * hybrid); SPLIT_DEPENDENT denotes the CPU cold path whose arithmetic changes with the resident expert split.
 * A separate timing-dependent enum value for hybrid is deferred to ABI 91. */
enum {
  FLYX_EXPERT_ARITHMETIC_UNKNOWN = 0,
  FLYX_EXPERT_ARITHMETIC_PLACEMENT_INVARIANT = 1,
  FLYX_EXPERT_ARITHMETIC_SPLIT_DEPENDENT = 2,
};
typedef struct {
  uint64_t epoch;               /* the last plan applied (0: none) */
  int32_t path;                 /* flyx_plan_facts::path */
  int32_t tuned;                /* the hybrid's take is online (a plan can restart it) */
  int32_t hybrid_cap, hybrid_ceiling;  /* the take's cap now and its ceiling (-1: no hybrid) */
  int32_t hybrid_low, hybrid_high;     /* the lowest and highest share a slot took since the last restart */
  uint64_t hybrid_visits, hybrid_plain_rounds;  /* since the last restart */
  int32_t hybrid_mode;                 /* flyx_cold_plan::hybrid_mode's numbering (0: no hybrid), narrow rounds */
  int32_t hybrid_modes;                /* the modes this load can take, bit m for mode m */
  int32_t hybrid_mode_wide;           /* ... wide rounds' */
  int32_t expert_arithmetic;         /* FLYX_EXPERT_ARITHMETIC_* of the bound target's cold experts */
  uint64_t hybrid_mode_trials, hybrid_mode_moves;  /* the online take's mode trials and the moves they made */
} flyx_cold_state;

/* The device's live figures, for monitoring (device_stats); -1 = unknown. */
typedef struct {
  int32_t util;                 /* busy, percent of the driver's last sample period */
  int32_t mem_util;             /* memory controller busy, percent */
  int32_t temp_c;
  int32_t sm_clock_mhz;
  int32_t pcie_gen, pcie_width; /* the link as it runs now */
  int32_t fan;                  /* percent */
  int32_t mem_clock_mhz;
  double power_w, power_limit_w;
  uint64_t mem_used, mem_total; /* the whole device, every process (0 = unknown) */
  uint32_t clock_limits;        /* FLYX_CLOCK_* bits; 0 = running at full clocks or unknown */
  uint32_t pad0;
  /* Host memory this process holds page-locked for the device, all of it, as the system counts it (ABI 39): Windows'
   * non-local video memory of the process (DXGI; Task Manager's "Shared GPU memory").  It need not be in the
   * process's working set, which Windows trims under pressure.  0 where the system does not tell it. */
  uint64_t process_host;
  flyx_bus_bill bus_bill;
} flyx_device_stats;

/* Where vision encoder weights live and how they run (ABI 44). */
typedef enum {
  FLYX_VISION_DEV_DISK = 0,     /* default: auto-deleted temp file on disk (0 VRAM, 0 locked host RAM), 3-stage streamed */
  FLYX_VISION_DEV_HOST = 1,     /* pinned host RAM (0 VRAM), double-buffered DMA streamed to GPU */
  FLYX_VISION_DEV_GPU  = 2,     /* vision weights resident in GPU VRAM */
  FLYX_VISION_DEV_AUTO = 3      /* GPU resident when >= 8 GB VRAM remain free after weights, else disk */
} flyx_vision_device;

/* On-the-fly quantization of floating-point vision linear weights at load time (ABI 44).
 * Pre-quantized GGML block weights in mmproj files are always kept packed as-is. */
typedef enum {
  FLYX_VISION_QUANT_Q8    = 0,  /* default: quantize float vision linears to Q8_0 (8.5 bpw, ~46% smaller) */
  FLYX_VISION_QUANT_EXACT = 1,  /* keep file format (BF16/F16/F32 or pre-quantized GGML blocks) */
  FLYX_VISION_QUANT_NVFP4 = 2   /* quantize float vision linears to NVFP4 (4.5 bpw, ~70% smaller) */
} flyx_vision_quant;

/* Drafter linear weight precision policy (ABI 48). */
typedef enum {
  FLYX_DRAFT_WEIGHTS_AUTO  = 0, /* backend chooses precision for the drafter and target weights */
  FLYX_DRAFT_WEIGHTS_NVFP4 = 1, /* quantize float/wider drafter linears to NVFP4 (~4.5 bpw) when it shrinks VRAM */
  FLYX_DRAFT_WEIGHTS_Q8    = 2, /* quantize float drafter linears to Q8_0 (~8.5 bpw); pre-quantized stay packed */
  FLYX_DRAFT_WEIGHTS_EXACT = 3  /* keep drafter weights in file format (and uncompacted draft head) */
} flyx_draft_weights;

typedef enum {
  FLYX_PLE_AUTO = 0, FLYX_PLE_GPU, FLYX_PLE_HOST,
  FLYX_PLE_DISK /* rows read from the file on demand, through a row cache of ple_hot_bytes (none at 0) */
} flyx_ple_placement;

/* ABI 84: reads of the model file's bytes for open() (flyx_open_options::file_reads), from the disk past the file
 * cache, a few large reads in flight, where the core finds that pays (Windows: a model file that does not fit in the
 * memory available; a range found in the file cache is declined).  A backend that copies a range of a view's bytes
 * (src .. src + bytes inside data .. data + nbytes) may ask for it here rather than read the mapping:
 *   begin  queues the read and returns a ticket (> 0), or 0 where the core declines it (the backend reads src);
 *   wait   returns the same bytes as src's, valid until end, or NULL where the core declined or failed the read (the
 *          backend reads src);
 *   end    gives the ticket back, waited or not: every ticket begun is ended before open() returns.
 * Reads are served in the order begun, two or three at once, except that a ticket waited for goes first; a backend
 * may begin the ranges it will read next before it waits for the one it reads now.  begin declines a range longer
 * than FLYX_FILE_READS_MAX_BYTES, so that the core's buffers stay a few of that size.  No callback throws. */
/* 64 MiB: the CUDA loader's staging slot, whose file rows are the longest range it asks for (a GGML block's bytes in
 * the file are at most its packed bytes and scales on the device; an NVFP4 row's are equal). */
#define FLYX_FILE_READS_MAX_BYTES ((uint64_t)64 << 20)
typedef struct {
  void* ctx;
  int64_t (*begin)(void* ctx, const void* src, uint64_t bytes);
  const void* (*wait)(void* ctx, int64_t ticket);
  void (*end)(void* ctx, int64_t ticket);
} flyx_file_reads;

typedef struct {
  int32_t max_ctx;              /* tokens per sequence */
  int32_t verbose;
  int32_t kv_fp8;               /* K/V caches the target reads (state.draft == 0) in FP8 (e4m3, a scale per position and
                                   head); a drafter's as the backend chooses (CUDA: the MTP layer's too, a
                                   DFlash2 drafter's never) */
  /* Backend options, "key=value,key=value" (NULL or "" = none).  Each backend
   * documents its keys and fails open() on one it does not know; a key given
   * twice takes the later value.  The engine passes them through unread. */
  const char* options;
  int32_t vision_device;        /* flyx_vision_device (ABI 44; 0 = disk) */
  int32_t vision_quant;         /* flyx_vision_quant (ABI 44; 0 = q8) */
  int32_t draft_weights;        /* flyx_draft_weights (ABI 48; 0 = auto) */
  /* ABI 48: use this target-only position as AUTO's default switch on every layout (ABI 60: every layout whose
   * strata_from is 0), and since ABI 60 as the latest switch FLYX_STRATA_ADVISE recommends. An explicit backend
   * switch still wins. A zero-initialized direct caller retains layout-dependent AUTO. */
  int32_t lock_auto_from, auto_from;
  int32_t ple_placement;
  /* ple_host_room: the host memory the load may take, available memory less the core's reserves (0: unknown); a PLE
   * table's placement reads it, and the CUDA backend's expert_path=auto keeps its CPU path inside it. */
  uint64_t ple_hot_bytes, ple_host_room;
  /* ABI 62: an elastic placement chosen from estimate_load. Zero keeps the backend option/default.
   * A nonzero value is one plus the number of experts per layer or dense layers retained on device. */
  uint32_t gpu_experts_plus_one, gpu_layers_plus_one;
  /* ABI 69: what this process's core ledger gives the backend's CPU pools (core/resources/core_ledger.h).  cpu_cap
   * points at the threads they may keep busy now, their submitting thread included: the ledger lowers it while other
   * clients run beside them, and the pools read it as they start work (NULL: no ledger; the backend sizes its pools
   * from the hardware threads alone).  cpu_quota_milli: the process's CPU quota in thousandths of a CPU (0: none);
   * cpu_brand: the CPU's brand, part of the key of what the backend measures on this machine (NULL: none). */
  const volatile int32_t* cpu_cap;
  const char* cpu_brand;
  /* ABI 76: round_rows is the expected decode rows per round (0 or 1: plain decoding; >1: a drafter's verify round
   * rows, e.g. fixed width + 1 or adaptive median checkpoint + 1) so expert_path=auto prices each path at that shape. */
  int32_t cpu_quota_milli, round_rows;
  /* ABI 84: the core's reads of the model file during open() (NULL: read the mapping); valid until open() returns. */
  const flyx_file_reads* file_reads;
} flyx_open_options;

typedef struct {
  int32_t dense_on_device;  /* 0: streamed from host, 1: resident */
  int32_t resident_experts;
} flyx_layer_residency;

/* ABI 90 exact-load extension. The original open and estimate hooks keep
 * their existing argument sizes. Counts follow target layer order, with zero
 * for layers without routed experts. A zero count of entries uses scalar caps.
 * A target layer, here and in layer_ready, flyx_opened_placement,
 * expert_host_copy, router_hits and opened_expert_split, is counted over the
 * description's blocks in order: an attention, GDN or relative-attention block
 * opens one, an MLP or MoE block joins the layer such a block left open or
 * else is a layer of its own, the MLP an MoE block runs beside its experts
 * (flyx_moe_block::mlp) is in that MoE block's layer, and a drafter's blocks
 * (an MTP block's attention and MLP, a kv-shared MTP block's layers) are in
 * none. */
typedef struct {
  flyx_open_options open;
  const int32_t* layer_gpu_experts;
  uint32_t n_layer_gpu_experts;
  /* ABI 93: if supplied, bind movable weights to this exact placement. Entries
   * are embed, target layers as above, then head. Embed and head have zero
   * experts. This replaces both scalar caps and layer_gpu_experts. */
  const flyx_layer_residency* layer_residency;
  uint32_t n_layer_residency;
} flyx_open_layout_options;

/* Transfer payload and reusable capacity for the dense layer stream. Both
 * capacity classes are already included in the estimate's host allocation. */
typedef struct {
  uint64_t pinned_weight_bytes;
  uint64_t pageable_weight_bytes;
  uint64_t pinned_staging_bytes;
} flyx_dense_stream_estimate;

/* Pre-flight device memory estimate before open() allocates (ABI 48).
 * Storage estimates are in bytes for the current device, model and open options. */
typedef struct {
  uint64_t weights_bytes;         /* total target + active drafter + resident vision weights on device */
  uint64_t draft_weights_bytes;   /* portion of weights_bytes belonging to neural drafter blocks */
  uint64_t draft_compact_savings; /* device bytes saved by stepping draft_weights to NVFP4 (0 if none) */
  uint64_t min_runtime_bytes;     /* minimum non-weight device overhead (context, workspace, tiny KV/graphs) */
  uint64_t comfort_margin_bytes;  /* headroom above weights + min_runtime to keep full auto drafter precision */
  uint64_t target_kv_bytes_per_position; /* resident exact target K/V, including scales, before placement (ABI 48) */
  /* ABI 60: the target's sliding-window K/V a position below its windows' length, which target_kv_bytes_per_position
   * leaves out (a window's cache is a ring of fixed size past it).  FLYX_KV_AUTO's compatibility switch counts it as
   * the estimate did before. */
  uint64_t window_kv_bytes_per_position;
  int32_t vision_device;                 /* resolved flyx_vision_device for this estimate (ABI 48) */
  int32_t ple_placement;                 /* resolved table placement, AUTO when no PLE table (ABI 56) */
  /* ABI 62: supported placement axes and additional host storage required for the requested split (a PLE table the
   * load keeps in host memory included, in the pageable bytes). Zero for both counts means that this backend/model
   * cannot offload weights.  One count is zero where the description's blocks take no such split (CUDA: an MoE layer
   * no cold-expert path takes is not counted in experts_per_layer, and dense_layers is 0 where layer streaming does
   * not take the description): a cap given on that axis keeps the model whole, and no fit asks for one. */
  int32_t experts_per_layer, dense_layers;
  uint64_t offload_pinned_bytes, offload_pageable_bytes;
  /* ABI 62: nonzero where this split leaves cold experts to the CPU's own arithmetic, so the tokens depend on the
   * split (CUDA without mapped expert pages); zero where every split gives the same tokens. */
  int32_t cpu_experts;
  /* ABI 63: what the open takes beside the weights, sized by the backend's own session code on the description's
   * shapes: session_bytes, a session's device bytes at opts->max_ctx with its K/V and low-bit copies in host memory
   * (read through the open's switch where lock_auto_from, else every position exactly) beside prefill passes of 256
   * rows: its fixed state (a gated delta net's states and their round slots, rings, stagings) and round buffers;
   * session_row_bytes, its growth for each row passes take past 256 (its window rings and stagings hold a pass's rows);
   * and the prefill buffers sessions share for passes of R rows, prefill_fixed_bytes + R * prefill_row_bytes.  Zero
   * where not sized (min_runtime_bytes, a coarser figure the AUTO switch's rule keeps reading, stands in). */
  uint64_t session_bytes, session_row_bytes, prefill_fixed_bytes, prefill_row_bytes;
  /* ABI 64: where the split maps experts, the expert gather buffers a session keeps for each row of the widest round
   * the load lowers (single-row decode and multi-row verification rounds can gather the cold experts their rows route
   * to): a session whose rounds reach R rows (R >= 1) takes R * gather_row_bytes more.  Zero where no expert is
   * mapped. */
  uint64_t gather_row_bytes;
  /* ABI 72: the cold-expert path (1 mapped, 2 hybrid, 3 the CPU path; 0: no cold experts or unknown) and the streaming
   * reference rates in bytes/s (0: not measured): pinned host-to-device copies (`link_rate`) and streaming CPU
   * cold-expert dots in the options' order (`cold_dot_rate`). `expert_path=auto` also uses visit-level (1-row/4-row)
   * and concurrent hybrid rates internally to choose `cold_path`, which describes the allocations as resolved,
   * placement fallbacks included.  cold_pad: padding, zero. */
  int32_t cold_path, cold_pad;
  double link_rate, cold_dot_rate;
  /* ABI 74: for QSA layers, host K/V bytes per position under the active qsa_host_store (0 when QSA host offload is
   * disabled or absent) and device grouped index-key bytes per position under the active index_prec. */
  uint64_t qsa_host_bytes_per_position;
  uint64_t qsa_index_bytes_per_position;
  /* ABI 74: the rows of a prompt pass whose selected QSA groups one fetch from host memory gathers (a scoring tile;
   * 0 where no QSA layer is hosted). */
  int32_t qsa_tile_rows;
  /* K/V's mapping granularity in bytes (0: unknown), in the former zeroed qsa_tile_pad field. */
  uint32_t kv_mapping_granularity;
  /* ABI 88: the backend's recommendation for wider prefill passes on this model and device.
   * wide_prefill_rows rows, where the weights leave the device wide_prefill_free bytes or more (rows 0: none; CUDA:
   * the GPU's tuning table, backends/cuda/variants).  The same bits at any pass length (numerics.md: K). */
  int32_t wide_prefill_rows;
  /* ABI 119: 1 where FLYX_KV_AUTO keeps a low-bit copy for this model (the copy's kernels take every attention block
   * that reads a cache in tiers; CUDA: none with sinks or rotary of its own, and the shapes its kernels are built
   * for), 0 where auto's sequences read every position exactly whatever switch the layout asks, -1 where not sized
   * (session_bytes 0). */
  int32_t strata_copy;
  uint64_t wide_prefill_free;
} flyx_load_estimate;

/* ABI 62: what a residency change moved (set_expert_residency): the bytes of changed backing, the
 * pages whose backing moved, and the milliseconds it took (copies, remaps and the residency's publication). */
typedef struct {
  uint64_t bytes;
  uint32_t pages;
  double ms;
  double host_materialize_ms;  /* pinned donor remaps and the copy of an unbacked eviction */
} flyx_residency_cost;

typedef enum {
  FLYX_WEIGHT_DENSE_LAYER = 0,
  FLYX_WEIGHT_EMBED = 1,
  FLYX_WEIGHT_HEAD = 2,
  FLYX_WEIGHT_ROUTED_EXPERT = 3,
  FLYX_WEIGHT_KINDS = 4
} flyx_weight_kind;

typedef struct {
  uint64_t bytes;
  double ms;
  uint64_t backing_bytes;  /* nonzero when virtual backing changes, including bytes with an existing host copy */
  double host_materialize_ms;
} flyx_weight_move;

typedef struct {
  uint64_t bytes;  /* resident bytes with reclaimable pinned mirrors */
  double donor_ms_per_byte;  /* donor alias remap and access time, excluding DMA */
  uint32_t donor_samples;
} flyx_expert_move_room;

typedef struct {
  flyx_weight_move to_host[FLYX_WEIGHT_KINDS], to_device[FLYX_WEIGHT_KINDS];
  double ms;  /* wall time, including synchronization and publishing */
} flyx_layer_residency_cost;

typedef struct {
  /* Indexed by flyx_weight_kind. Actual availability on this open model. */
  uint8_t can_move_at_runtime[FLYX_WEIGHT_KINDS];
  uint32_t layer_count;
} flyx_residency_abilities;

/* ABI 75 (see the version note): what a session's own state lets one prefill pass take
 * (seq_limits).  max_rows: the most rows a prefill / prefill_ex pass may take on the session, whatever rows its plan
 * was lowered for (a host K/V layer read through a ring of pageable slots holds that many: CUDA's
 * pageable_kv); prefill fails above it.  max_snap_lag: the most rows a pass may run past the position
 * prefill_snapshot asked it to keep (a window ring holds the window there behind that many); prefill fails where the
 * snapshot asked for lies further back.  INT32_MAX where nothing limits it. */
typedef struct {
  int32_t max_rows;
  int32_t max_snap_lag;
  /* Local checkpoints strictly before this position necessarily expire by prompt_end, even if saved in
   * a separate pass. Zero when none are known to expire. Independent snapshots remain usable. */
  int32_t checkpoint_floor;
} flyx_seq_limits;

/* Only an opt-in deferred open can return this status from opened_expert_split. The split was
 * accepted, but some target weights are still to be populated by set_resource_plan. */
#define FLYX_EXPERT_SPLIT_PENDING 2

/* ABI 90 (PR 4): authoritative post-open placement observed from an open model handle (opened_placement). */
typedef enum {
  FLYX_OBSERVED_ORDER_PASS_BY_PASS = 0,
  FLYX_OBSERVED_ORDER_LAYER_BY_LAYER = 1
} flyx_observed_prefill_order;

typedef enum {
  FLYX_OBSERVED_COLD_GPU_READS_RAM = 0,
  FLYX_OBSERVED_COLD_GPU_AND_CPU = 1,
  FLYX_OBSERVED_COLD_CPU = 2
} flyx_observed_cold_path;

typedef struct {
  int32_t gpu_layers;            /* actual target layers resident on device (0 for host-only / all-offloaded) */
  int32_t gpu_experts_per_layer; /* actual routed experts per layer resident on device (0 for dense / all-cold) */
  int32_t prefill_order;         /* flyx_observed_prefill_order */
  int32_t cold_path;             /* flyx_observed_cold_path */
  uint64_t device_weight_bytes;  /* actual model weight bytes resident on device (matches memory().weights) */
  uint64_t placement_epoch;      /* backend-owned monotonic placement epoch (> 0 on valid open) */
} flyx_opened_placement;

/* Device memory as the backend sees it (0 = unknown, e.g. a CPU backend). */
typedef struct {
  uint64_t weights;     /* taken by the model (weights, norms, tables) */
  uint64_t workspace;   /* shared scratch of the kernels */
  uint64_t free, total; /* of the device, now */
  /* What this process holds of the device as the system counts it, all of it: its models, their sequences and the
   * runtime's own (ABI 37).  0 where the system does not tell a process's share. */
  uint64_t process;
  /* Minimum free device bytes at the time of this report (ABI 53; 0 when unconstrained). Includes the allocator's
   * floor and any live system memory budget. Use this reading for placement after discovery. It exceeds `free` when
   * the process is over that budget: free - reserve_floor is then the (negative) room, which releasing n backed
   * device bytes raises by n. */
  uint64_t reserve_floor;
  /* Deprecated Speed Copies counters, retained for ABI compatibility. Of `weights`, `speed` (ABI 54)
   * reports optional target-head copies and `trimmable` (ABI 66) also includes optional draft-head
   * copies. Unified loading does not credit these bytes toward session capacity. */
  uint64_t speed;
  uint64_t trimmable;
  /* Device memory allocation piece granularity in bytes (ABI 66, e.g. VMM piece size): small session-room variations
   * attributable to allocator rounding scale with this granularity rather than a hardcoded constant.  0: unknown. */
  uint64_t granularity;
  /* ABI 71: of `workspace`, what narrower prefill passes keep on the device: the shared prefill buffers' memory a
   * session's own use maps (CUDA: the strata pools over the prefill slab).  A narrower width gives back the workspace
   * past max(its own, this).  0: all of it. */
  uint64_t workspace_kept;
  /* ABI 106: live PagedRuntime pool + HostSlab footprint already excluded from `free`, and legacy weight allocations
   * about to be freed by paged weight migration (0 once migrated or when PagedRuntime is inactive). */
  uint64_t paged_device;
  uint64_t paged_pinned;
  uint64_t paged_pageable;
  uint64_t reclaimable_device;
  uint64_t reclaimable_pinned;
} flyx_memory_info;

typedef struct flyx_bmodel flyx_bmodel;
typedef struct flyx_plan flyx_plan;
typedef struct flyx_seq flyx_seq;

/* Where a sequence's K/V caches live, and how its attention reads them (ABI 27). The engine
 * decides the tiers (GPU memory first, then host memory: EngineOptions::kv_gpu / kv_ram); the backend places the
 * bytes.  Positions [0, device_positions) of every K/V cache the target reads are in device memory, the rest in
 * page-locked host memory the GPU reads over the bus; a kernel sees one cache either way, and the output is the same
 * bits wherever a position is.  device_positions >= max_ctx: all on the device. */
#define FLYX_KV_READ_ALL 0 /* every cached position at every step (exact attention) */
/* Rounds read a low-bit copy of every position on the device and refine the positions each row attends to most
 * from the K/V cache (after StrataFlux); prefill passes read the cache. method_arg: the copy's bits,
 * 2 to 4 (0: 2). */
#define FLYX_KV_STRATA 1
/* Exact where it costs nothing, the copy where exact would be slower (ABI 29): a round's row at a
 * position below the switch reads every position, as FLYX_KV_READ_ALL; at the switch or past it, as FLYX_KV_STRATA.
 * The layout's strata_from sets the switch (ABI 60), else the open's or the backend's own; a session whose every
 * position is below it keeps no copy.  The switch is a position, never a time, so drafts do not change the output.
 * method_arg: the copy's bits (0: 2). */
#define FLYX_KV_AUTO 2
/* copy_host (ABI 30): of the low-bit copies of the caches in host memory (FLYX_KV_STRATA, FLYX_KV_AUTO),
 * how many are in host memory too, each read through a device staging that a round fills while the layers before
 * the copy's attention run; 0: every copy on the device. */
/* strata_from (ABI 60): FLYX_KV_AUTO's switch for this sequence, the first position a round's row reads through the
 * copy.  0: the switch the open set (flyx_open_options::auto_from) or the backend's own, as before ABI 60, so a
 * layout written without the field keeps its meaning; N > 0: position N (N >= max_ctx: every position exact, no
 * copy); -1: position 0, every row through the copy; -2 (FLYX_STRATA_ADVISE): the switch the backend recommends for
 * this layout, which seq_size reports in flyx_seq_size::strata_from without creating anything, for the engine to
 * pass back as a literal; below -2: refused.  A backend option naming the switch outranks every value here.  Other
 * methods ignore the field. */
#define FLYX_STRATA_INHERIT 0
#define FLYX_STRATA_AT_ZERO (-1)
#define FLYX_STRATA_ADVISE (-2)
/* paged_kv (ABI 113): the model's single-sequence paged K/V slots (CUDA: the resource plan's per-visit kv_exact,
 * kv_draft and recurrent_state objects, which at most one live sequence binds, its owner).  Values past OWNER are
 * refused (seq_new_in, seq_size, seq_kv_geometry: -1).
 *   FLYX_PAGED_KV_LIVE (0, as before ABI 113): the slots where nobody holds them now (no owner, no build in flight),
 *     else the sequence's own memory; seq_size prices whichever of the two a seq_new_in now would take.
 *   FLYX_PAGED_KV_OFF (1): never the slots: every cache in the sequence's own memory or tiers (the non-owner's cost).
 *   FLYX_PAGED_KV_OWNER (2): the slots, required.  seq_size and seq_kv_geometry price a build that finds them free
 *     (an owner or a build in flight changes nothing there: the owner's cost); seq_new_in claims them and returns
 *     FLYX_ERR_BUSY while an owner or another build holds them, never building in its own memory instead.  It binds
 *     the slots' objects that exist (flyx_seq_size::paged says whether any did); where the backend has no slots (no
 *     resource plan made them, or a backend without paging) there is nothing to claim or be busy over, and it builds
 *     as LIVE does there.
 * A capture-only sequence (the round graphs' count) never takes the slots. */
#define FLYX_PAGED_KV_LIVE 0
#define FLYX_PAGED_KV_OFF 1
#define FLYX_PAGED_KV_OWNER 2
/* With a nonzero session_id each sequence binds its own state in the shared pools.
 * LIVE/OFF/anonymous OWNER remain for unscoped backend probes only. */
#define FLYX_PAGED_KV_SESSION FLYX_PAGED_KV_OWNER
typedef struct {
  int32_t max_ctx;
  int32_t device_positions;
  int32_t method; /* FLYX_KV_READ_ALL, FLYX_KV_STRATA (ABI 28) or FLYX_KV_AUTO (ABI 29) */
  int32_t method_arg;
  int32_t copy_host;
  int32_t strata_from; /* ABI 60 */
  /* ABI 90 (PR 4): per-KV-cache residency (0/NULL = scalar broadcast of device_positions/copy_host above,
   * which is what the old planner always passes: it fills every entry with its single boundary, so default-off
   * behavior is identical and the struct has ONE meaning). Where present, n counts the target's KV caches and
   * each array holds that many entries (one per cache the target reads, in layer order). */
  int32_t n_device_positions;
  const int32_t* device_positions_per_cache;
  int32_t n_copy_host;
  const int32_t* copy_host_per_cache;
  int32_t paged_kv; /* ABI 113: FLYX_PAGED_KV_* (0: LIVE, as a layout written before the field) */
  uint64_t session_id; /* 0 for the load template and anonymous probes, nonzero for live scoped sessions */
  int64_t demand_end; /* seq_size only: quote demand_device at this token end (0 = full capacity). */
} flyx_seq_layout;

/* Where one of the target's K/V caches lives (ABI 113, flyx_backend_api::seq_kv_geometry); 0 is never written. */
#define FLYX_KV_HOME_PAGED 1      /* the paged slots' objects: bound by the dry build; under FLYX_PAGED_KV_OWNER also a
                                   * cache the backend binds to them once they exist (before the resource plan made
                                   * them), which flyx_seq_size::paged 0 tells apart */
#define FLYX_KV_HOME_ARENA 2      /* the sequence's own memory, every position (CUDA: its device arena) */
#define FLYX_KV_HOME_HOSTED_QSA 3 /* a QSA layer's: every position in host memory, its cache cells on the device */
#define FLYX_KV_HOME_TIERED 4     /* positions past the device's part in host memory (pinned or pageable), staged */

/* What a sequence of a layout takes: device and host bytes (device: its round graphs among them, as seq_bytes's, ABI
 * 35), and the device positions the backend would use (its placement has a granularity: device_positions rounds down
 * to it, never to fewer than asked when all fit). */
typedef struct {
  uint64_t device, host;
  int32_t device_positions;
  int32_t strata_from; /* rounds read the low-bit copy from this position on; max_ctx or more: never (ABI 29) */
  int32_t copies;      /* the caches with a low-bit copy: copy_host at most (ABI 30) */
  /* Of host: the part mapped into the device's address range and nowhere in the process's (the K/V positions past
   * the device's part, ABI 39).  No process memory figure counts it (Linux's resident set, Windows' working set and
   * private bytes); the rest of host is page-locked memory the process maps, which they do. */
  uint64_t host_mapped;
  /* ABI 74: the bytes a decode round of one row is expected to read from host memory into the device's cache of
   * the QSA layers whose K/V the layout puts in host memory (the working set of the reuse distances the backend
   * measured on this model's rounds; before any, as if groups were selected at random); 0: none there.
   * qsa_prompt_bytes: the same for a row of a prompt pass (measured on prompt passes' tiles). */
  uint64_t qsa_round_bytes, qsa_prompt_bytes;
  /* ABI 81: of host, the page-locked bytes the session would take past what the process may still pin now (Windows:
   * the smaller of WDDM's budget for the process less its usage and a reserve, and the machine's reachable commit room
   * — current commit headroom plus each page file's room to grow within its maximum size and volume free space — less
   * the same interfaces::pinned_left reserve, CUDA's host_pinned_budget; not a backend option's cap on the K/V's pinned
   * part, which the split already keeps to), which no spill to pageable memory takes back (the low-bit copies its
   * rounds stream, its checkpoints and staging).  A session of the layout cannot be made while it is nonzero.  0: it
   * fits, or the backend caps no page-locked memory. */
  uint64_t pinned_short;
  /* ABI 83: of host, the page-locked bytes the session takes, its K/V's pinned and pageable layers split as for the
   * room the process may still pin now (the bytes pinned_short counts past that room).  A caller that knows the room
   * at another time (host_pinned) prices the session there with them: where they fit, so do the bytes no spill to
   * pageable memory takes back.  0: none. */
  uint64_t pinned;
  /* ABI 106: device bytes allocated by the sequence outside PagedRuntime ObjectTable/PagePool (arena round buffers +
   * VMM padding + page spill ring + decode round graph pool) when paged KV is active, else equal to `device`. */
  uint64_t unpaged_device;
  /* ABI 113: the capacity the dry build gave the sequence, read from it, which the resource plan's slot objects are
   * sized from before they exist: kv_cap the positions a full cache holds (the context and the rows a round writes past
   * it: CUDA flyx_seq::cap), rows_cap the most rows a prompt pass writes into its rings (CUDA flyx_seq::rows_cap;
   * INT32_MAX where nothing bounds a pass), wide_rows the widest round's rows (CUDA flyx_bmodel::wide_rows). */
  int64_t kv_cap;
  int32_t rows_cap, wide_rows;
  /* ABI 113: 1 when the dry build bound the paged slots' objects (any K/V plane, low-bit copy or recurrent window):
   * what a cache's FLYX_KV_HOME_PAGED cannot say under OWNER before the objects exist; 0 otherwise. */
  int32_t paged;
  /* ABI 113: the target's K/V caches (the ABI 90 per-cache order), the entries seq_kv_geometry's homes take. */
  int32_t n_kv_home;
  /* ABI 116: non-manifest VMM buffers at demand_end. device still quotes full capacity. */
  uint64_t demand_device;
} flyx_seq_size;

/* A sequence's round graphs (ABI 35; measurement and tests): the device bytes counted for the graphs it holds (its
 * own and its shares of rounds of several sequences') and for its room, which seq_bytes counts; its rounds launched
 * from a graph and without one, and the graphs captured for it (its own and the batch graphs it is in); the largest
 * kernel parameters a graph of it held, and its graphs' kernels whose parameters the driver did not say. */
typedef struct {
  uint64_t held, room;
  uint64_t from_graph, without_graph, captured;
  uint64_t params_most, params_unknown;
} flyx_graph_stats;

/* Vision encoder input (ABI 44): flat patch rows and spatial-temporal grid metadata. */
typedef struct {
  const float* patches;        /* [n_patches, patch_dim] row-major float32 */
  int32_t n_patches;
  int32_t patch_dim;
  const int32_t* grid_thw;     /* [n_grids * 3]: (T, H_patches, W_patches) per image/tile */
  int32_t n_grids;
  int32_t n_segs;              /* number of attention segments; with a class token, 0 or n_grids */
  const int32_t* cu_seqlens;   /* [n_segs + 1]: cumulative patch offsets (0 .. n_patches). Class tokens use
                                * one segment per grid, inferred for n_segs=0 or supplied at grid boundaries. */
} flyx_vision_input;

/* Special prefill_snapshot() argument (ABI 44): suppress intra-pass snapshot capture for the next pass. */
#define FLYX_PREFILL_SNAP_NONE (-2)

/* Extended prefill pass input (ABI 44): supports external embedding injection (vision/audio)
 * and explicit 3D MRoPE coordinates with a decode-time scalar rope_delta. */
typedef struct {
  const int32_t* tokens;       /* [n] token IDs */
  int32_t n;
  int32_t n_embeds;            /* number of rows overridden by external embeddings (0 = text-only) */
  const float* embeds;         /* [n_embeds, hidden] float32 embeddings (NULL if n_embeds == 0) */
  const int32_t* embed_rows;   /* [n_embeds] sorted row indices in [0, n) receiving embeds[i] */
  const int32_t* pos_3d;       /* [n * 3] (t, h, w) coordinates for 3D MRoPE (NULL = standard 1D) */
  int32_t set_rope_delta;      /* 1: set sequence's decode rope_delta to `rope_delta` after this pass */
  int32_t rope_delta;          /* offset added to 1D decode positions: pos_1d = seq_pos + rope_delta */
  int32_t has_snap_rope_delta; /* 1: use snap_rope_delta for an intra-pass checkpoint captured in this pass */
  int32_t snap_rope_delta;     /* model-provided decode rope_delta at the intra-pass checkpoint position */
  /* ABI 112: 1 = the plan returns to the decode layout after this pass (the backend may preload it); 0 = no preload
   * (another pass follows, or a timing probe). Independent of whether the pass samples. */
  int32_t return_to_decode;
  /* ABI 122: up to ngram - 1 tokens immediately preceding tokens[0] when pos > 0, in chronological
   * order (prev_tokens[n_prev_tokens - 1] is position pos - 1). NULL / 0 at pos == 0 or unknown. */
  const int32_t* prev_tokens;
  int32_t n_prev_tokens;
} flyx_prefill_input;

/* All functions return 0 on success unless stated otherwise; on failure
 * last_error() describes what happened.  FLYX_ERR_OOM (-2, ABI 48) signals
 * device memory exhaustion (open, lower, seq_new, seq_new_in, seq_size).
 * FLYX_ERR_DEVICE (-3, ABI 62) signals that the device's context failed (CUDA's
 * "sticky" errors: an illegal address, a launch failure, an unknown error):
 * the call that found it and every later one that touches the device return
 * it, memory() among them, so an engine can ask after any failure; only a new
 * process serves again.  A backend that never returns it is still conforming
 * (an engine treats it as any other error).  FLYX_ERR_HOST_OOM (-4, ABI 85):
 * seq_new or seq_new_in refused for want of host memory (the session's
 * page-locked memory): a session that cannot be made now, as for FLYX_ERR_OOM,
 * but no reason to keep less on the device, which would ask more of the host
 * (an engine that does not know it treats it as any other error).  CUDA makes
 * seq_size's counting sequence (seq_new_capture, for the round graphs' size)
 * the same way, and seq_size returns that sequence's host refusal as any other
 * error (-1), not FLYX_ERR_HOST_OOM.  FLYX_ERR_BUSY (-5, ABI 113): seq_new_in
 * of a FLYX_PAGED_KV_OWNER layout while another sequence owns the paged K/V
 * slots or another build holds them: nothing was made, and the call may be
 * repeated once they are given back (seq_free of the owner, or that build's
 * end); no other call returns it. */
#define FLYX_ERR_OOM (-2)
#define FLYX_ERR_DEVICE (-3)
#define FLYX_ERR_HOST_OOM (-4)
#define FLYX_ERR_BUSY (-5)

/* ABI 90: narrow startup measurement probe structs. */
typedef struct {
  int32_t ok;
  int32_t vram_skipped;
  double min_ms;
  double max_ms;
  int32_t sample_count;
  char error[192];
} flyx_startup_point_result;

typedef struct {
  char stage_id[32];
  char executed_kernel[48]; /* Section 11b Rule 10: exact kernel/graph name that actually ran (empty if unreported) */
  double min_ms;
  double max_ms;
  int32_t sample_count;
} flyx_startup_stage_timing;

typedef struct {
  int32_t block_index;
  int32_t rows;
  int32_t context_pos;
  int32_t probe_max_ctx; /* >= context_pos + rows + FLYX_MAX_ROWS; all KV held on device */
  int32_t repeats;
  int32_t force_round;     /* 1: decode/round kernel side (< switch), 0: prefill kernel side (>= switch) */
  int32_t fused;           /* 1: serving fused path */
  int32_t bypass_cold_cpu; /* 1: GPU expert compute; 2: merge only; 3: activations only; 4: router only */
  int32_t residual_bank_depth; /* entries already published at this block in the serving program */
  int32_t loop_bank_depth;
} flyx_startup_stage_req;

/* Additional ABI-90 startup requests use negative force_round, keeping the
 * request/result layouts and function table unchanged. */
enum {
  FLYX_STARTUP_PASS_EMBED = -1,
  FLYX_STARTUP_PREFILL_TAIL = -2,
  FLYX_STARTUP_ROUND_TAIL = -3,
  FLYX_STARTUP_ROUND_DISPATCH = -4,
  FLYX_STARTUP_WIDTH_ROOM = -5,
  FLYX_STARTUP_PASS_PLACEMENT = -6,
  /* row-buffer lifecycle stages; sum_min/max carry free VRAM bytes before/after (bit-cast uint64_t). */
  FLYX_STARTUP_ROW_BUFFERS = -8
};

typedef struct {
  int32_t ok;
  int32_t vram_skipped;
  int32_t crossed_kv_boundary; /* 1 if KV crossed off device (host KV or strata copy) -> refuse */
  int32_t n_stages;
  int32_t sample_count;
  double block_min_ms;
  double block_max_ms;
  double sum_min_ms;        /* min across repeats of sum_i stage_ms[rep][i] */
  double sum_max_ms;        /* max across repeats of sum_i stage_ms[rep][i] */
  double max_sum_diff_ms;   /* max across repeats of |sum_i stage_ms[rep][i] - block_ms[rep]| */
  double event_overhead_ms; /* measured empty-stream event overhead from device */
  flyx_startup_stage_timing stages[16];
  char error[192];
} flyx_startup_stages_result;

typedef struct {
  int32_t sm_clock_mhz;
  int32_t mem_clock_mhz;
} flyx_startup_gpu_clocks;

typedef struct {
  flyx_startup_gpu_clocks before;
  flyx_startup_gpu_clocks after;
  double block_ms;
  double stage_ms;
  char stage_id[32];
  int32_t accepted;
} flyx_startup_clock_sample;

typedef void (*flyx_startup_clock_sample_fn)(void*, const flyx_startup_clock_sample*);

typedef struct {
  flyx_startup_gpu_clocks steady;
  double warmup_ms;
  int32_t rejected_samples;
} flyx_startup_clock_report;

typedef struct {
  char stage_id[32];
  char kernel_name[48];
  int32_t row_lo;
  int32_t row_hi; /* INT32_MAX for open upper range */
} flyx_startup_stage_range;

typedef struct {
  int32_t gdn_round_max_rows;   /* <= uses fused gdn_round; > uses conv + recur */
  int32_t attn_decode_max_rows; /* <= uses round/split; > uses flash/prefill */
  int32_t moe_prefill_min_rows; /* MoE decode -> prefill switch threshold */
  uint64_t gpu_l2_cache_bytes;  /* real GPU L2 cache size in bytes (cudaDeviceProp::l2CacheSize; 0 if unknown) */
  uint64_t cpu_l3_cache_bytes;  /* real host CPU L3 cache size in bytes (OS cache query; 0 if unknown) */
  /* Section 11b Rule 10: backend-reported captured graph widths and per-stage kernel row ranges. */
  int32_t n_graph_widths;
  int32_t graph_widths[16];
  int32_t n_stage_ranges;
  flyx_startup_stage_range stage_ranges[24];
} flyx_startup_switch_info;

/* ABI 90 optional model abilities. Zero is an unavailable placement or an empty path set. */
enum flyx_placement_granularity {
  FLYX_PLACEMENT_NONE = 0,
  FLYX_PLACEMENT_LAYER_SUFFIX,
  FLYX_PLACEMENT_EXPERT,
  FLYX_PLACEMENT_EXPERT_PAGE,
  FLYX_PLACEMENT_TABLE,
};
enum flyx_nonresident_path {
  FLYX_PATH_LAYER_RING = 1u << 0,
  FLYX_PATH_GPU_READS_RAM = 1u << 1,
  FLYX_PATH_GPU_AND_CPU = 1u << 2,
  FLYX_PATH_CPU = 1u << 3,
};
typedef struct {
  int32_t can_place_at_load, load_granularity;
  int32_t can_move_at_runtime, move_granularity;
  uint32_t nonresident_paths; /* flyx_nonresident_path bits */
} flyx_item_abilities;

typedef struct {
  flyx_item_abilities dense_layer, routed_expert, embed, head;
  uint64_t routed_expert_page_bytes; /* CUDA VMM granularity when move_granularity is EXPERT_PAGE */
  int32_t per_layer_expert_counts; /* set_expert_residency accepts independent layer counts */
  uint32_t orders; /* bits indexed by flyx_program_order, excluding AUTO */
  int32_t layer_by_layer_sub_pass_rows; /* configured sub-pass maximum; zero if unavailable */
  int32_t prefill_launch_rows; /* device/kernel limit on a single launch before workspace or context */
  int32_t max_pass_by_pass_rows; /* contiguous workspace widths from 1 through this width; zero if unknown or none */
  int32_t max_layer_by_layer_rows; /* group widths above sub_pass_rows through this width */
  int32_t n_graph_widths;
  int32_t graph_widths[FLYX_MAX_WIDE_ROWS]; /* widths of lowered, graph-eligible round plans */
  int32_t n_captured_graph_widths;
  int32_t captured_graph_widths[FLYX_MAX_WIDE_ROWS]; /* widths with a successful graph capture recorded */
  int32_t n_prefill_widths;
  /* Sorted measurement ladder for the backend's launch widths, independent of workspace fit. */
  int32_t prefill_widths[2 * 24 + FLYX_MAX_WIDE_ROWS + 1];
  /* ABI 91, appended so an older backend leaves it zero: a layer whose experts the load kept wholly resident cannot
   * give them up through set_expert_residency_layers (it refuses before moving a page). */
  int32_t whole_layer_experts_fixed;
} flyx_backend_abilities;

typedef struct {
  uint64_t workspace_bytes; /* full shared workspace at the requested width/order */
  uint64_t workspace_budget_bytes; /* live free memory over the allocator floor plus the shared slab */
} flyx_prefill_workspace;

/* ABI 91: joint class-specific concurrent host RAM contention measurement (Section 5 item e).
 * Reports conservative (max over repeats) durations in ms at matched bytes, thread count, and host class. */
typedef struct {
  int32_t ok;
  int32_t vram_skipped;
  int32_t sample_count;
  int32_t cpu_threads;
  uint64_t probe_bytes;
  double cpu_solo_ms;
  double dma_h2d_solo_ms;
  double dma_d2h_solo_ms;
  double concurrent_cpu_h2d_cpu_ms;
  double concurrent_cpu_h2d_dma_ms;
  double concurrent_cpu_d2h_cpu_ms;
  double concurrent_cpu_d2h_dma_ms;
  double concurrent_h2d_d2h_h2d_ms;
  double concurrent_h2d_d2h_d2h_ms;
  char error[192];
} flyx_startup_concurrent_ram_result;

/* ABI 100: manifest-driven paged execution (flat C structs for the resource object table and walk step lists). */
typedef enum {
  FLYX_RES_OBJ_DENSE_WEIGHTS = 0,
  FLYX_RES_OBJ_EXPERT_GROUP = 1,
  FLYX_RES_OBJ_EMBED_WEIGHTS = 2,
  FLYX_RES_OBJ_HEAD_WEIGHTS = 3,
  FLYX_RES_OBJ_DRAFTER_WEIGHTS = 4,
  FLYX_RES_OBJ_KV_EXACT = 5,
  FLYX_RES_OBJ_KV_DRAFT = 6,
  FLYX_RES_OBJ_RECURRENT_STATE = 7,
  FLYX_RES_OBJ_ROW_RESULT = 8,
  FLYX_RES_OBJ_FEATURE_TAP = 9,
  FLYX_RES_OBJ_STAGING = 10,
  FLYX_RES_OBJ_GRAPH = 11,
  FLYX_RES_OBJ_WORKSPACE = 12
} flyx_res_object_kind;

typedef enum {
  FLYX_RES_OWNER_MODEL = 0,
  FLYX_RES_OWNER_LAYER = 1,
  FLYX_RES_OWNER_VISIT = 2,
  FLYX_RES_OWNER_REGION = 3,
  FLYX_RES_OWNER_MOVER = 4
} flyx_res_owner_kind;

typedef enum {
  FLYX_RES_STEP_LAYER = 0,
  FLYX_RES_STEP_EMBED = 1,
  FLYX_RES_STEP_HEAD = 2,
  FLYX_RES_STEP_DRAFTER_CONTEXT = 3,
  FLYX_RES_STEP_DRAFTER_ROUND = 4
} flyx_res_step_kind;

typedef enum {
  FLYX_RES_KEEP_RESIDENT = 0,
  FLYX_RES_KEEP_STREAMED = 1,
  FLYX_RES_KEEP_LENT = 2,
  FLYX_RES_KEEP_HOST_READ = 3
} flyx_res_keep;

typedef enum {
  FLYX_RES_COMPUTE_GPU = 0,
  FLYX_RES_COMPUTE_GPU_HOST_READ = 1,
  FLYX_RES_COMPUTE_CPU = 2
} flyx_res_compute_target;

/* ABI 112: flyx_backend_api::cold_layer_caps bits for one physical layer's cold routed experts. A CPU bit is structure
 * only (shapes, dtypes, activation, worker slot): it does not mean workers or scratch exist yet; the backend prepares
 * those when a plan first hands it the layer and refuses that plan, changing nothing bound, if it cannot. The exact,
 * mapped and gather bits are evidence, set only where the backend holds it. */
enum {
  FLYX_COLD_CAP_CPU_GATE_UP = 1u << 0,  /* the CPU can run the cold experts' gate|up (the GPU finishes each pair) */
  FLYX_COLD_CAP_CPU_WHOLE = 1u << 1,    /* the CPU can run whole cold pairs (gate|up, activation and down) */
  FLYX_COLD_CAP_CPU_EXACT = 1u << 2,    /* the layer's CPU arithmetic is the GPU kernel's, bit for bit */
  FLYX_COLD_CAP_GPU_MAPPED = 1u << 3,   /* the GPU reads the cold experts in place from mapped host memory */
  FLYX_COLD_CAP_GATHER_R1 = 1u << 4,    /* a measured side-stream gather serves one-row rounds */
  FLYX_COLD_CAP_GATHER_MULTI = 1u << 5  /* a measured side-stream gather serves multi-row rounds */
};

typedef enum {
  FLYX_RES_HOST_UNSPECIFIED = -1, /* plan states no host tier change (keep existing tier) */
  FLYX_RES_HOST_NONE = 0,         /* single-copy VRAM-only resident (0 bytes in host RAM) */
  FLYX_RES_HOST_PINNED = 1,       /* PagePool(host=true): direct PCIe H2D/D2H & GPU host_read */
  FLYX_RES_HOST_PAGEABLE = 2      /* PageablePool: OS-backed RAM staged via pinned ring / pageable decode gather */
} flyx_res_host_tier;

/* Sentinel for flyx_res_piece::arena_offset when a piece does not live in the streaming arena (e.g. Keep::lent,
 * stage, or release_host). */
#define FLYX_RES_NO_ARENA_OFFSET (~(uint64_t)0)

typedef struct {
  int32_t id;
  int32_t kind;        /* flyx_res_object_kind */
  int32_t owner_kind;  /* flyx_res_owner_kind */
  int32_t owner_index;
  int32_t part;
  int32_t slices;
  int32_t persistent;
  int32_t resident;    /* 1 = keep the whole object mapped for the whole walk (reuses ABI 100 pad, size unchanged) */
  uint64_t key;        /* model-assigned stable cross-shape identity */
  uint64_t bytes;        /* logical bytes for this request */
  uint64_t max_bytes;    /* max VA span reserved once across planner shapes */
  const char* name;
  int32_t host_tier;     /* ABI 110: flyx_res_host_tier (-1 = unspecified, 0 = none, 1 = pinned, 2 = pageable) */
  uint32_t expert_first; /* ABI 103: expert_group first routed expert id in this object (0 otherwise) */
  uint32_t expert_count; /* ABI 103: expert_group routed expert count in this object (0 otherwise) */
  int32_t keep;          /* ABI 104: flyx_res_keep (resident, streamed, lent, host_read) */
  int32_t compute_target; /* ABI 108: flyx_res_compute_target (gpu, gpu_host_read, cpu) */
  uint8_t release_source_on_move; /* ABI 110: 1 = single_copy (release host on GPU move; D2H-save on evict), 0 = keep_host */
  uint8_t pad_abi110[3];
} flyx_res_object;

/* Piece flags on flyx_res_piece::flags (ABI 124). */
#define FLYX_RES_PIECE_PROMOTE (1u << 0)  /* final-pass pull landing in its decode slot: adopt in place */

typedef struct {
  int32_t object;
  int32_t slice;
  uint64_t bytes;
  uint64_t offset;
  uint64_t arena_offset;  /* ABI 103: byte offset in the streaming arena, or FLYX_RES_NO_ARENA_OFFSET */
  int32_t copy_group;     /* ABI 103: >= 0 groups consecutive pull pieces into one CoalescedCopy block; -1 = none */
  uint32_t flags;         /* ABI 124: FLYX_RES_PIECE_* */
} flyx_res_piece;

/* Sentinel for flyx_res_slot::pool_offset when a resident object keeps its own fixed VA (never pool-packed). */
#define FLYX_RES_FIXED_VA (~(uint64_t)0)

/* Slot flags on flyx_res_slot::flags (ABI 124). */
#define FLYX_RES_SLOT_DUAL_COPY (1u << 0)  /* host mirror kept; prefill clobber is drop */

/* Core-assigned slot inside the shared DevicePool (or FLYX_RES_FIXED_VA for persistent KV/state). */
typedef struct {
  int32_t object;
  uint32_t flags;       /* FLYX_RES_SLOT_* */
  uint64_t pool_offset; /* 256B-aligned offset from DevicePool base, or FLYX_RES_FIXED_VA */
  uint64_t bytes;       /* logical slot bytes */
} flyx_res_slot;

typedef enum {
  FLYX_RES_CLOBBER_DROP = 0,  /* host mirror valid: invalidate device slot */
  FLYX_RES_CLOBBER_EVICT = 1  /* single copy: async D2H before first_write_step */
} flyx_res_clobber_action;

typedef struct {
  int32_t object;
  int32_t first_write_step;
  uint8_t action; /* flyx_res_clobber_action */
  uint8_t pad[7];
} flyx_res_clobber;

typedef struct {
  int32_t kind;  /* flyx_res_step_kind */
  int32_t visit;
  int32_t physical_layer;
  int32_t chunk;
  int32_t slice;
  int32_t rows;
  uint64_t workspace_bytes;
  uint64_t workspace_carry_bytes;
  uint32_t pull_offset, pull_count;
  uint32_t alloc_offset, alloc_count;
  uint32_t write_back_offset, write_back_count;
  uint32_t release_offset, release_count;
  uint32_t host_release_offset, host_release_count;  /* ABI 101: whole-object host-backing releases after this step */
  uint32_t stage_offset, stage_count;  /* ABI 102: pageable pieces to copy into the pinned staging ring at this step */
  uint64_t workspace_arena_offset;     /* ABI 105: offset of this step's workspace inside the streaming arena (FLYX_RES_NO_ARENA_OFFSET if outside) */
} flyx_res_step;

/* Measured per-granule VMM costs reported by the backend during set_resource_plan (ABI 100). */
typedef struct {
  uint64_t granule_bytes;
  double map_ms_per_granule;
  double unmap_ms_per_granule;
  double access_ms_per_granule;
} flyx_res_vmm_cost;

/* ABI 118. Nanoseconds per distinct expert (memory) or per routed row (compute).
 * Zero gpu_read_ns keeps the explicit fixed policy. Shared rates include DDR contention. */
typedef struct {
  uint32_t gpu_read_ns, cpu_read_ns, shared_gpu_ns, shared_cpu_ns;
  uint32_t resident_ns, gpu_route_ns, cpu_route_ns;
  uint32_t wake_ns, row_transfer_ns, serial_ns;
} flyx_cold_split;

/* ABI 124: load-time VA reservation (reserve_resources) and initial weight placement (place_weights). */
typedef struct {
  uint32_t struct_size;
  uint32_t n_objects;
  uint64_t session_id;
  const flyx_res_object* objects;
  const flyx_res_slot* resident;
  uint32_t n_resident;
  uint32_t n_resident_spans;
  const flyx_res_piece* resident_spans;
  const flyx_cold_split* cold_splits;
  uint32_t n_cold_splits;
  uint32_t pad0;
  uint64_t device_pool_va_bytes;      /* VA ceiling reserved once for DevicePool, never relocated */
  uint64_t max_workspace_bytes;
  uint64_t held_peak_bytes;
  uint64_t pinned_peak_bytes;
  uint64_t pageable_peak_bytes;
  uint64_t device_budget_bytes;       /* 0 = unspecified; >0 = core's live device VRAM ceiling */
  /* ABI 114: place_weights only (NULL on reserve_resources): core's reader for deferred expert packing. */
  const flyx_file_reads* file_reads;
  uint64_t* out_object_bytes;         /* optional (length n_objects): exact backend-packed bytes */
  flyx_res_vmm_cost* out_vmm_cost;
  uint32_t* out_active_classes_mask;
  uint8_t* out_object_host_tier;      /* optional (length n_objects): 0=pinned, 1=pageable, 2=none */
} flyx_res_layout;

/* ABI 124: executable pass publication for enter_prefill and enter_decode. */
typedef struct {
  uint32_t struct_size;
  uint32_t n_objects;
  uint64_t session_id;
  int32_t rows;
  int32_t pass_rows;
  int32_t sub_rows;
  int32_t order;        /* 0 = pass_by_pass, 1 = layer_by_layer */
  int32_t pull_ahead;   /* steps ahead to issue H2D pulls (>= 1); 0 = default 1 */
  int32_t stage_ahead;
  const flyx_res_object* objects;
  const flyx_res_step* steps;
  uint32_t n_steps;
  uint32_t n_pieces;
  const flyx_res_piece* pieces;
  const flyx_res_piece* pull_before_first;
  uint32_t n_pull_before_first;
  uint32_t n_stage_before_first;
  const flyx_res_piece* stage_before_first;
  const flyx_res_slot* resident;      /* core-assigned pool slots & fixed-VA markers */
  uint32_t n_resident;
  uint32_t n_clobbers;
  const flyx_res_clobber* clobbers;   /* enter_prefill: decode slots overwritten by the pass */
  const flyx_res_piece* resident_spans;
  uint32_t n_resident_spans;
  uint32_t n_cold_splits;
  const flyx_cold_split* cold_splits;
  uint64_t stream_arena_bytes;
  uint64_t stream_arena_align;
  uint64_t carried_prefill_bytes;     /* [0, carried_prefill_bytes) arena prefix for carried prefill buffers */
  uint64_t max_workspace_bytes;
  uint64_t held_peak_bytes;           /* core's walk device held peak */
  uint64_t pinned_peak_bytes;         /* core's walk pinned host peak */
  uint64_t pageable_peak_bytes;       /* core's walk pageable host peak */
  uint64_t stage_ring_bytes;          /* core's pinned staging ring capacity */
  uint64_t device_budget_bytes;       /* 0 = unspecified; >0 = core's live device VRAM ceiling */
  flyx_res_vmm_cost* out_vmm_cost;
  uint32_t* out_active_classes_mask;
  uint8_t* out_object_host_tier;      /* optional (length n_objects): 0=pinned, 1=pageable, 2=none */
} flyx_res_pass_plan;

/* ABI 111: separated GPU compute, H2D/D2H copy, and CPU stage telemetry from the last paged pass. */
typedef struct {
  int32_t valid;
  int32_t steps_executed;
  uint64_t h2d_bytes;
  uint64_t d2h_bytes;
  uint64_t stage_bytes;
  double h2d_ms;
  double d2h_ms;
  double stage_ms;
  double compute_ms;
} flyx_pass_telemetry;

/* Mapped bytes unavailable to a session's manifest. Session 0 queries all live mappings.
 * For a named session the walk accounts for its own manifest pages. Its other device
 * buffers must be charged separately at max(demand_live, demand_target). */
typedef struct {
  uint64_t other_device, other_pinned, other_pageable;
  uint64_t demand_live, demand_target;
} flyx_kv_pool_usage;

typedef struct flyx_backend_api {
  uint32_t abi_version;
  uint32_t struct_size;
  const char* name;

  int (*probe)(flyx_device_info* out);
  int (*open)(const flyx_model_desc* model, const flyx_open_options* opts, flyx_bmodel** out);
  void (*close)(flyx_bmodel* m);
  int (*lower)(flyx_bmodel* m, const flyx_program* program, flyx_plan** out);
  void (*plan_free)(flyx_plan* p);

  int (*seq_new)(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out);
  void (*seq_free)(flyx_seq* s);

  /* Run tokens at the current position.  sample != NULL: also choose the next
   * token from the last row with these parameters, make it the anchor and
   * emit it as a ring entry. */
  int (*prefill)(flyx_plan* p, flyx_seq* s, const int32_t* tokens, int32_t n, const flyx_gen_params* sample);
  /* Enqueue one round.  Returns without waiting. */
  int (*launch)(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g);
  /* Wait for and return the oldest ring entry not yet read. */
  int (*read)(flyx_seq* s, flyx_round_result* out);
  /* Move the state back to `pos` tokens with `anchor` as the next input.
   * Returns 1 when done, 0 when `pos` is outside the rollback window (the
   * state is then reset to empty), negative on error.  Waits for the device. */
  int (*rewind)(flyx_seq* s, int32_t pos, int32_t anchor);
  /* Save the state at the latest position a fresh prefill reproduces bit for
   * bit: the current one, or the multiple of prefill_align() the last prefill
   * pass crossed and kept (the last one it crossed, or prefill_snapshot's).
   * Returns that position, negative on error. */
  int (*checkpoint)(flyx_seq* s, int32_t slot);
  /* Restore a checkpoint; returns its position, or negative if the slot is empty or what it needs is gone (the CUDA
   * backend: a drafter's window a later position overwrote in its ring), the state then left as it was. */
  int (*restore)(flyx_seq* s, int32_t slot, int32_t anchor);
  /* Testing: replace drafts with tokens[pos] (0 past the end). n = 0 turns it off. */
  int (*set_oracle)(flyx_seq* s, const int32_t* tokens, int32_t n);

  const char* (*last_error)(void);

  int (*memory)(flyx_bmodel* m, flyx_memory_info* out);
  /* Device bytes one sequence of max_ctx tokens takes: what seq_new allocates and (ABI 35) what the device's driver
   * takes for the rounds the backend keeps ready to launch again (the CUDA backend's graphs), at most, for the round
   * plans lowered so far; the backend keeps a sequence's inside it.  To size a plan no sequence has run yet, it may
   * capture a round of it on a sequence of its own (nothing runs) that it frees before it returns: an error where it
   * cannot make that sequence. */
  int (*seq_bytes)(flyx_bmodel* m, int32_t max_ctx, uint64_t* out);
  /* Prefill passes give a row the bits of one longer pass over the same
   * positions when they start at a multiple of this (1: anywhere). */
  int32_t (*prefill_align)(flyx_bmodel* m);
  /* Live figures of the device probe() chose.  Any thread, at any time after
   * probe(); touches no model or sequence and leaves last_error() alone.
   * Returns non-zero when the backend has none (e.g. a CPU backend). */
  int (*device_stats)(flyx_device_stats* out);
  /* Whether the next call that waits for the device would return at once
   * (ABI 13).  With a ring entry not yet read: 1 when the oldest one is
   * there, so read() would not wait.  With nothing to read: 1 when all that
   * was launched on the sequence has finished, so prefill(), rewind() and
   * checkpoint() would not wait.  0 while the device still works for this
   * sequence; negative on error.  Never waits: an engine that runs several
   * sequences asks before it turns to one of them. */
  int (*ready)(flyx_seq* s);
  /* The reply so far, for the penalties (ABI 14): these n tokens replace what
   * the sequence has counted; n = 0 starts a new reply.  The engine calls it
   * before the pass that chooses a reply's first token and after a rewind
   * inside a reply, and only for requests with a penalty; the tokens emitted
   * after it are counted by the backend.  Waits for the device. */
  int (*set_reply)(flyx_seq* s, const int32_t* tokens, int32_t n);
  /* A checkpoint as bytes any sequence of the same model and options can load
   * (ABI 20): the checkpoint's recurrent part and every
   * positional cache (the target's K/V, the drafters') of the positions
   * before it.  snapshot_bytes: how many bytes snapshot_save writes for
   * checkpoint `slot`.  snapshot_save: writes them to the host pieces `dst`
   * (ABI 22: in order, piece after piece; at least `bytes` in all); returns
   * the checkpoint's position, negative on error.  snapshot_load: makes the
   * bytes snapshot_save wrote (`src`, `bytes` of them) the sequence's state,
   * with `anchor` as the next input, as restore() does; returns the position,
   * negative on error or for bytes of another model or layout.  The
   * sequence's own checkpoints are left as they are.  All wait for the device.
   * ABI 32: begin = 0 saves a complete checkpoint. For a delta the caller
   * already holds the unchanged [0, begin) state of this sequence. Save the
   * rows after it, plus the checkpoint's entire recurrent and ring state.
   * Restore that exact parent before applying the delta; token equality
   * alone does not establish that two independently computed states match. */
  int (*snapshot_bytes)(flyx_seq* s, int32_t slot, int32_t begin, uint64_t* out);
  int (*snapshot_save)(flyx_seq* s, int32_t slot, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes);
  int (*snapshot_load)(flyx_seq* s, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor);
  /* One round of several sequences (ABI 21): sequence i runs
   * round plan plans[i] with gens[i], its rows after sequence i - 1's, at most
   * FLYX_MAX_ROWS rows in all; the plans may differ in their drafter and
   * width only.  Each sequence gets what launch(plans[i], seqs[i], gens[i])
   * gives it, read with read(); the weights are read once for all of them.
   * Returns without waiting.  It fails only before any sequence's round
   * went out (the caller launches a refused batch's rounds again one by
   * one): a sequence whose round fails after another's went out reports
   * that failure at its read, after its rounds before. */
  int (*launch_batch)(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens,
                      int32_t n);
  /* Host memory the device copies to and from at the bus's speed (ABI 22):
   * snapshots of long conversations (gigabytes) that would otherwise go
   * through pageable memory at a fraction of it.  host_alloc: `bytes` of it,
   * or NULL when the backend has none to give (the caller uses its own then);
   * host_free: gives back what host_alloc gave.  Getting it costs about what
   * filling it once does (every page faulted and pinned): a caller keeps it. */
  void* (*host_alloc)(uint64_t bytes);
  void (*host_free)(void* p);
  /* Measurement (ABI 26): row `row` of the head's logits in the last round
   * read (the anchor's row is 0), `vocab` floats into `out`, before the token
   * choice.  For rounds without a drafter, which may reuse the rows as scratch;
   * the CUDA backend scores every row only with backend option head_cert=0.
   * Waits for the device; 0, or negative on error. */
  int (*logits)(flyx_seq* s, int32_t row, float* out);
  /* seq_new and seq_bytes for a layout of the K/V caches (ABI 27); seq_new(m, n) is the layout
   * {n, n, FLYX_KV_READ_ALL}.  The layout's paged_kv (ABI 113) says whether it takes the paged K/V slots: seq_new_in
   * of OWNER returns FLYX_ERR_BUSY while they are held; seq_size prices OWNER as if they were free. */
  int (*seq_new_in)(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out);
  int (*seq_size)(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out);
  /* Deprecated (ABI 34). Legacy backends could release optional weight copies and return the bytes
   * freed. Unified CUDA leaves this NULL. Paged KV reclamation is independent of this callback. */
  uint64_t (*trim)(flyx_bmodel* m, uint64_t bytes);
  /* A sequence's round graphs (ABI 35, flyx_graph_stats); NULL, or non-zero: the backend keeps none. */
  int (*graph_stats)(flyx_seq* s, flyx_graph_stats* out);
  /* Where the next prefill pass keeps the state checkpoint() saves (ABI 38): `pos`, a multiple of prefill_align()
   * the pass crosses, in place of the last one it crosses (a message boundary inside a pass then needs no pass of
   * its own); -1: the last one.  For the next prefill call only.  NULL: always the last one. */
  int (*prefill_snapshot)(flyx_seq* s, int32_t pos);
  /* Stateless vision encoder execution (ABI 44): runs a FLYX_PHASE_VISION plan on `in` and writes
   * [n_out_rows, out_hidden] float32 embeddings into `out_embeds` (capacity `out_cap_rows` rows).
   * Writes actual output row count into `*out_rows` if non-NULL.  Waits for the device.
   * NULL when the backend does not implement vision blocks. */
  int (*encode_vision)(flyx_plan* vision_plan, const flyx_vision_input* in, float* out_embeds,
                       int32_t out_cap_rows, int32_t* out_rows);
  /* Extended prefill pass (ABI 44) supporting external embeddings (vision/audio) and 3D MRoPE positions.
   * NULL: text-only backend (engine falls back to prefill() when inputs are text-only). */
  int (*prefill_ex)(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* sample);
  /* Pre-flight device memory estimate (ABI 48): estimates device bytes for `model` + `opts` before open() allocates,
   * given `free_vram` and `total_vram` (0 = unknown).  Returns 0 on success, non-zero if unavailable.
   * NULL when the backend has no device memory budget (e.g. a CPU backend). */
  int (*estimate_load)(const flyx_model_desc* model, const flyx_open_options* opts, uint64_t free_vram,
                       uint64_t total_vram, flyx_load_estimate* out);
  /* Effective drafter linear weight precision active on `m` (ABI 48), as the drafter's linears are held (not the
   * policy asked): "nvfp4", "q8" (Q8_0 blocks), "exact" (the file's own precision: bf16, or GGML blocks of another
   * type kept as stored), or "" when no neural drafter is active.  NULL: backend does not report it. */
  const char* (*draft_weights)(flyx_bmodel* m);
  /* Replay the output head and token choice from the sequence's saved prompt-end pre-head hidden vector (ABI 58).
   * `p` must be the prefill plan.
   * sample == NULL: query mode; returns the position (> 0) for which the sequence currently holds a valid saved
   * pre-head vector (which may be below the current sequence position after decoded rounds), 0 when none is held,
   * or negative on error.
   * sample != NULL: requires the saved pre-head vector to match the current sequence position (> 0); evaluates
   * the 1-row output head, softcap, penalties, vocabulary mask, and sampling under `sample`, sets the chosen token
   * as the next anchor, increments reply penalty counts, and emits it as a ring entry. Returns 0 on success,
   * 1 when no valid saved pre-head vector matches the current position (leaving sequence state untouched),
   * or negative on error. NULL when the backend does not implement head replay. */
  int (*replay_head)(flyx_plan* p, flyx_seq* s, const flyx_gen_params* sample);
  /* ABI 62: optional request lifetime notification. A successful begin (1) is paired with an end (0) after the
   * reply, including on cancellation or error. Concurrent requests can use different sequences.
   * Prefill quiescence barrier (begin = 2, ABI 75): when this request is the sole open request and its
   * prefill pass has completed (no decode rounds in flight), marks the request quiescent so set_expert_residency may
   * return temporarily lent experts before decode begins or between passes while preserving prompt-end route rankings
   * and move_due. Cleared automatically on the next submission (prefill/launch/launch_batch), on another request's
   * begin = 1, or on begin = 0.  Returns 1 where the barrier is not set (another request is open, or nothing here
   * moves residency): set_expert_residency then refuses (1) as for any open request. */
  int (*request_boundary)(flyx_seq* s, int32_t begin);
  /* ABI 62: optional.  Change how many routed experts a layer keeps in device memory, on average, where the experts
   * are mapped over host pages (the split changes no value): pages move between device and pinned host memory with
   * their addresses kept, and memory() reports the device bytes after.  A shrink takes each plane's coldest device
   * pages (by the routes the backend ranks experts by; ties the highest page first, so a layer's low slots stay) and
   * remembers them; a grow brings back first the pages shrinks took since the last page exchange, the last taken
   * first (a prefill loan's return lands the split it lent from, as a request plan's way back does), then the hottest
   * other host pages (ties the lowest page first).  ABI 75: before, a grow took the hottest host pages
   * and ties went by page order either way.  Only at quiescence: 1 (refused, nothing moved) while any request is open (request_boundary) unless the
   * sole open request entered the prefill quiescence barrier (begin = 2); 2 (refused,
   * nothing moved, and never otherwise for this load) where it maps no expert whose residency moves (every expert
   * resident, cold experts computed on the CPU or exchanged, residency changes off, or its pages failed before); 0
   * with *out filled; negative on error (the device's room: FLYX_ERR_OOM, the pages that moved standing).
   * experts_per_layer -1 asks only: 0 where a change would run now, else 1 or 2 as above; nothing moves. */
  int (*set_expert_residency)(flyx_bmodel* m, int32_t experts_per_layer, flyx_residency_cost* out);
  /* ABI 65: optional.  Measure the device's pinned host-to-device staging transfer rate in bytes per millisecond
   * along the copy path prefill uses (CUDA: portable page-locked 64 MiB buffer with 16 MiB fallback, one warmup copy
   * plus the median of three event-timed async copies).  Returns 0 with *bytes_per_ms > 0 on success, non-zero on
   * failure (leaves no persistent allocations).  NULL when the backend has no host-to-device bus (e.g. cpu_ref). */
  int (*link_rate)(double* bytes_per_ms);
  /* ABI 67: the plan chooser's figures (flyx_plan_facts) of a loaded model; 0 on success.  NULL: the backend has no
   * cold-expert choice to report. */
  int (*plan_facts)(flyx_bmodel* m, flyx_plan_facts* out);
  /* ABI 68: apply `plan` (NULL: none, only the report) and report what runs in *state; 0 on success.  The caller
   * applies a plan only with no request in flight on the model.  Negative where this model's representation has no
   * such plan (nothing changed).  NULL: the backend applies no plans. */
  int (*plan_apply)(flyx_bmodel* m, const flyx_cold_plan* plan, flyx_cold_state* state);
  /* ABI 70: the rows of a prefill pass whose shared buffers take no more device memory than a pass of `rows` rows
   * does as the backend lays one out without its layer-major passes (a backend option: a pass's layers over
   * sub-passes in turn, so that only the rows a layer leaves to the next cost the pass's rows), after a prefill plan
   * was lowered on `m`; `rows` where it runs every pass as one.  `given`: the caller named `rows` (--prefill-chunk),
   * which only the backend's own choice of sub-passes (its option's auto) takes for a pass's memory.  Any pass length
   * gives the same bits (numerics.md: K).  NULL: the backend has no such passes. */
  int32_t (*prefill_rows_like)(flyx_bmodel* m, int32_t rows, int32_t given);
  /* ABI 71: optional.  Where the experts are mapped over host pages, the experts off the device that `rows` rows route
   * to, were each layer to keep what set_expert_residency(n) keeps, as the placement ranks them (its routing profile,
   * the scores it places by): out[n] for n = 0 .. n_out - 1, the expected distinct (visit, expert) pairs over every
   * mapped MoE visit, each expert taken by a row as often as top_k times its share of the layer's scores, the rows
   * independent.  rows 1: a decoded token's cold routes; a prompt pass's rows: the cold experts it reads.  Where the
   * CPU path computes the cold experts, the same of the experts its placement ranks first (a load at n keeps those on
   * the device).  Returns the entries written (at most n_out; 0 where no experts are offloaded or no placement ranks
   * them).  Reads only: no page moves, any time. */
  int32_t (*expert_cold_routes)(flyx_bmodel* m, int32_t rows, double* out, int32_t n_out);
  /* ABI 71: optional.  The host link's rate as measured: bytes a millisecond of a copy from pinned host memory to the
   * device (the copies a prompt pass's cold experts and a residency change's pages take), measured once a process the
   * first time it is asked (some tens of milliseconds) and kept.  0 with *out set; non-zero where it could not be
   * measured (a load tries once: its later calls give the same answer, a later load tries again).  NULL: not
   * reported. */
  int (*host_copy_rate)(flyx_bmodel* m, double* bytes_per_ms);
  /* ABI 72: optional.  estimate_load's companion: the distinct experts off the device that `rows` rows route to
   * at each resident count n = 0 .. n_out - 1, as the selected CPU or mapped placement would rank them. Counts
   * every visit of a layer, as expert_cold_routes does on an open model. Returns the entries written, or 0 where
   * the backend has no applicable routing profile. Reads only and requires no open model. */
  int32_t (*estimate_cold_routes)(const flyx_model_desc* desc, const flyx_open_options* opts, int32_t rows,
                                  double* out, int32_t n_out);
  /* ABI 74: optional, before any open.  The rate, in bytes of host K/V a millisecond, at which a prompt pass that does
   * not stage its QSA layers' host K/V fetches a scoring tile's selected groups (flyx_load_estimate::qsa_tile_rows) from
   * page-locked host memory, under these options' store (qsa_host_store, --kv): measured with the fetch's own access
   * pattern on a tile's worth of groups at scattered places, once a process for each shape (some milliseconds).  0 with
   * *bytes_per_ms set; non-zero where the model hosts no QSA layer or it could not be measured.  NULL: not reported
   * (the planner then prices the fetch at the link's rate). */
  int (*qsa_fetch_rate)(const flyx_model_desc* desc, const flyx_open_options* opts, double* bytes_per_ms);
  /* Optional. Session limits for a prompt ending at prompt_end (0 to query only pass limits).
   * NULL: a pass is bounded by its plan's rows only, and a snapshot asked for anywhere in a pass is kept. */
  int (*seq_limits)(flyx_seq* s, int32_t prompt_end, flyx_seq_limits* out);
  /* ABI 75: optional.  on 1: the device memory set_expert_residency's shrinks free from now on is kept, for the
   * buffers of a temporary plan (flyx_program::temporary) lowered next, which take it before any other device memory
   * (what they leave is freed once they are made), and a temporary plan's plan_free keeps its buffers' memory for the
   * grow that follows, which takes it before any other.  on 0: what is still kept is freed, and pages move as before.
   * A prefill loan's lend, workspace and return then neither free nor take device memory.  Returns 0, negative on
   * error.  NULL: memory is freed and taken as pages move. */
  int (*keep_lent_pages)(flyx_bmodel* m, int32_t on);
  /* ABI 82: optional.  The most patches of one image (one grid) encode_vision encodes on this vision plan now, by the
   * device memory its buffers would take there and what it may take (CUDA: the prefill workspace it borrows, and free
   * memory past the floor device_malloc keeps): 0 with *out_patches set (0: none fits).  A caller encodes an image at
   * fewer patches rather than have it refused.  NULL: no bound but the plan's rows. */
  int (*vision_room)(flyx_plan* vision_plan, int32_t* out_patches);
  /* ABI 83: optional.  The page-locked host memory the process holds for the device, all of it, as the system counts
   * it (*usage: flyx_device_stats::process_host's figure), and the most it may hold (*cap: Windows' WDDM budget for the
   * process less the reserve interfaces::pinned_left keeps, and within the machine's reachable commit room — including
   * page-file growth within maximum size and volume free space — less the same reserve, since a mapped allocation's
   * pages are committed pages; what flyx_seq_size::pinned_short counts a session against is *cap less *usage).
   * Callable before any open.  0 with both set; *cap 0: nothing caps it (pinned_short is then always 0).  NULL: nothing
   * caps it. */
  int (*host_pinned)(uint64_t* usage, uint64_t* cap);
  /* ABI 88: optional.  The prefill passes the engine runs once on the open model after its load, untimed, on a scratch
   * sequence (core/speculation/calibrate.h: warm_prefill), given the load's longest pass (`longest`: its passes' rows,
   * or the context's longest prompt where that is shorter), the passes' alignment (`align`) and the rows the load's
   * rounds already prefilled (`prefilled`): their rows into out[0 .. n_out - 1], ascending, each a multiple of align,
   * more than prefilled and at most longest.  A backend names passes where its kernels for this model change with a
   * pass's rows and load their modules on their first launch, and only under a placement in which such a pass costs
   * what a request's would (no expert or layer a pass moves over the link).  Returns the passes written (0: none).
   * NULL: none. */
  int32_t (*warm_prefill_rows)(flyx_bmodel* m, int32_t longest, int32_t align, int32_t prefilled, int32_t* out,
                               int32_t n_out);
  /* ABI 89: optional.  Exact remaining page-locked host bytes the backend may still pin (*out_room): 0 = finite
   * exhausted zero, finite > 0 = remaining bytes, UINT64_MAX = uncapped.  Returns 0 with *out_room set on success;
   * returns < 0 when unknown.  NULL = backend does not report pinned room (unknown).  Producers tell finite zero
   * apart from uncapped at the source; callers carry the result explicitly as known or unknown and never guess
   * uncapped from usage == 0. */
  int (*free_pinned_ram_bytes)(uint64_t* out_room);
  /* ABI 90: optional.  Per-layer residency/staging observation on an open model: returns 1 if target layer `layer`
   * (0-based target attention/GDN/MLP/MoE layer) is resident or staged and ready to run on `m`; returns 0 if `layer`
   * is out of range, not resident, or not staged; returns < 0 when unknown or on error.  NULL = backend does not
   * report per-layer readiness (unknown). */
  int (*layer_ready)(flyx_bmodel* m, int32_t layer);
  /* ABI 90: optional.  Authoritative post-open placement observation on an open model (flyx_opened_placement):
   * actual device-resident target layers, actual device-resident routed experts per layer, actual prefill pass
   * order, actual cold-expert path, actual device weight bytes, and backend-owned placement epoch (> 0).
   * Returns 0 with *out filled on success; non-zero when unknown or on error.  NULL = backend does not report
   * observed placement (unknown). */
  int (*opened_placement)(flyx_bmodel* m, flyx_opened_placement* out);
  /* ABI 90 (PR 4): optional, read-only. Whether routed expert `expert` of target MoE layer `layer` (both 0-based)
   * has a host copy (1 = yes, eviction is 0 bytes; 0 = no host copy, eviction copies device to host; < 0 =
   * unknown/error). NULL = unknown, never assumed. Zero decisions: the backend only observes and reports. */
  int (*expert_host_copy)(flyx_bmodel* m, int32_t layer, int32_t expert);
  /* ABI 90 (PR 4): optional, read-only router hit counters for target MoE layer `layer` (0-based). On success
   * (0) fills *out_distinct (distinct non-resident experts touched) and *out_rows (non-resident rows), plus the
   * per-expert hit counts into per_expert[0..n_per_expert) where per_expert != NULL and n_per_expert covers the
   * layer's experts (hot-expert ranking); returns non-zero when unknown or on error. NULL = unknown. */
  int (*router_hits)(flyx_bmodel* m, int32_t layer, uint64_t* out_distinct, uint64_t* out_rows,
                     uint64_t* per_expert, int32_t n_per_expert);
  /* ABI 90: optional. Success quotes/binds the exact supplied split.
   * The estimated placement may be refused where the backend needs to
   * inspect bound weight allocations (ABI 93 layer_residency). */
  int (*estimate_load_layout)(const flyx_model_desc* desc, const flyx_open_layout_options* opts,
                              uint64_t free_vram, uint64_t total_vram, flyx_load_estimate* out,
                              flyx_dense_stream_estimate* dense);
  int (*open_layout)(const flyx_model_desc* desc, const flyx_open_layout_options* opts, flyx_bmodel** out);
  /* Read exact bound target-layer counts, one entry per layer. A return of FLYX_EXPERT_SPLIT_PENDING
   * reports the committed counts before packing. opened_placement still counts only materialized experts. */
  int (*opened_expert_split)(flyx_bmodel* m, int32_t* out, uint32_t count);
  /* ABI 90: optional. Size and bind offload staging against the same
   * free pinned room observed before allocation, in bytes. Zero is a known
   * exhausted budget. A backend's explicit pinned budget option still applies. */
  int (*estimate_load_layout_with_pinned_room)(const flyx_model_desc* desc, const flyx_open_layout_options* opts,
                                             uint64_t free_vram, uint64_t total_vram, uint64_t free_pinned_ram_bytes,
                                             flyx_load_estimate* out, flyx_dense_stream_estimate* dense);
  int (*open_layout_with_pinned_room)(const flyx_model_desc* desc, const flyx_open_layout_options* opts,
                                    uint64_t free_pinned_ram_bytes, flyx_bmodel** out);
  /* ABI 93: query with target NULL and an observed array of layer_count entries.
   * With a target, count must equal the full ordered layer count and cost must
   * be non-null. The model must be quiescent, as for request_boundary(2).
   * Success publishes the exact target and the actual transfer cost.
   * Refusal leaves every layer and all existing execution state as it was.
   * For asynchronous graph recapture, plan_facts reports capture separately. */
  int (*layer_residency)(flyx_bmodel* m, const flyx_layer_residency* target, uint32_t count,
                        flyx_layer_residency* observed, flyx_layer_residency_cost* cost);
  int (*residency_abilities)(flyx_bmodel* m, flyx_residency_abilities* out);
  /* Startup probe: measure one real movable layer's transfer bytes and time
   * in both directions using its bound representation, without publishing. */
  int (*measure_layer_move)(flyx_bmodel* m, uint32_t layer, flyx_layer_residency_cost* cost);
  /* ABI 93: quote the exact prefill row layout of a loaded model and explicit program, without allocating.
   * device_bytes includes per-buffer alignment and device page rounding for one row buffer set. Separately shared
   * staging, per-sequence caches and other live plans are billed independently. carried_bytes_per_row counts the
   * fields that keep a slot per sub-pass. */
  int (*prefill_workspace)(flyx_bmodel* m, const flyx_program* program, uint64_t* device_bytes,
                           uint64_t* carried_bytes_per_row);
  /* ABI 90 optional startup measurement tail.
   * Size-checked separately; off unless startup measurement explicitly calls them; NULL when unimplemented;
   * changes zero serving paths. */
  int (*startup_query_switches)(flyx_bmodel* m, flyx_startup_switch_info* out);
  int (*startup_measure_event_overhead)(int32_t repeats, flyx_startup_point_result* out);
  int (*startup_measure_pcie)(int32_t direction /*0=h2d, 1=d2h, 2=d2d HBM*/, int32_t pinned /*1=pinned, 0=pageable*/,
                              uint64_t bytes, int32_t repeats, flyx_startup_point_result* out);
  int (*startup_measure_stages)(flyx_bmodel* m, const flyx_startup_stage_req* req, flyx_startup_stages_result* out);
  int (*startup_measure_cpu_moe)(flyx_bmodel* m, int32_t block_index, int32_t rows, int32_t cpu_threads,
                                 int32_t repeats, flyx_startup_point_result* out);
  int (*startup_measure_graph_capture)(flyx_bmodel* m, int32_t repeats, flyx_startup_point_result* out);
  int (*startup_measure_concurrent_ram)(int32_t pinned /*1=pinned, 0=pageable*/, uint64_t bytes,
                                        int32_t cpu_threads, int32_t repeats,
                                        flyx_startup_concurrent_ram_result* out);
  /* Optional ABI 90 tail. Both queries are read-only. Query after lowering round plans to see their graph widths.
   * The workspace fit is for the loaded placement and current free VRAM. Session limits (seq_limits), KV and any
   * additional scratch still belong in admission. Use startup_query_switches for the kernel names at each width. */
  int (*backend_abilities)(flyx_bmodel* m, flyx_backend_abilities* out);
  int (*prefill_workspace_budget)(flyx_bmodel* m, int32_t rows, int32_t order, flyx_prefill_workspace* out);
  /* ABI 91, optional: set_expert_residency with each layer's own count.  `experts_per_layer` holds one count for every
   * target layer in layer order (zero for a layer without routed experts), as the exact load's layer_gpu_experts do;
   * n_layers 0 with a null array asks only, as set_expert_residency(-1) does.  Layers that read one shared expert
   * table take one count, a layer the load kept resident takes its expert count, and an exact load's counts align to
   * its page granularity; a count the backend cannot take fails with a negative code and nothing moves.  Returns and
   * *out as set_expert_residency's.  Where it is present the backend reports
   * flyx_backend_abilities::per_layer_expert_counts. */
  int (*set_expert_residency_layers)(flyx_bmodel* m, const int32_t* experts_per_layer, uint32_t n_layers,
                                     flyx_residency_cost* out);
  /* Optional ABI 91 tail. Exact device page bytes a movable target layer would hold at this expert count.
   * Return nonzero for unsupported counts and layers. The difference between two quotes is the move's page bytes.
   * Optional unbacked returns bytes in the prefix that lack canonical pinned backing now. */
  int (*expert_device_page_bytes)(flyx_bmodel* m, int32_t layer, int32_t count, uint64_t* out, uint64_t* unbacked);
  /* Optional. For a mapped expert layer at an exact resident count, return the minimum prefill rows
   * for staged projections and their copy bytes, ordered gate (or gate/up together), up, down. */
  int (*expert_prefill_copy)(flyx_bmodel* m, int32_t layer, int32_t count, int32_t* min_rows, uint64_t bytes[3]);
  /* Optional timing probe with device clock readings for each event-timed repeat. */
  int (*startup_measure_clocked_stages)(flyx_bmodel* m, const flyx_startup_stage_req* req,
                                        flyx_startup_stages_result* out, flyx_startup_clock_report* clocks,
                                        flyx_startup_clock_sample_fn record, void* context);
  /* Optional read-only limit on expert backing bytes that can become host-resident in one shrink.
   * Counts the pool already allocated, including mirrors of resident pages, before any new host allocation. */
  int (*expert_move_room)(flyx_bmodel* m, flyx_expert_move_room* room);
  /* ABI 124: explicit resource-plan operations (replaces phase-multiplexed set_resource_plan). All five are set
   * together (or all NULL on backends without manifest execution). Returns 0 on success, negative on error. */
  int (*reserve_resources)(flyx_bmodel* m, const flyx_res_layout* layout);
  int (*place_weights)(flyx_bmodel* m, const flyx_res_layout* layout);
  int (*enter_prefill)(flyx_bmodel* m, const flyx_res_pass_plan* plan);
  int (*enter_decode)(flyx_bmodel* m, const flyx_res_pass_plan* plan);
  int (*clear_resources)(flyx_bmodel* m);
  /* ABI 105: optional. Return the legacy host weight bytes currently held by `m` that paged migration will free
   * layer-by-layer (0 if unoffloaded or already migrated). */
  int (*legacy_migratable_host_bytes)(flyx_bmodel* m, uint64_t* out_bytes);
  /* ABI 106: optional. Quote carried-only prefill workspace assuming per-step workspace lives in the streaming arena. */
  int (*prefill_carried_workspace)(flyx_bmodel* m, const flyx_program* program, uint64_t* device_bytes,
                                   uint64_t* carried_bytes_per_row);
  /* ABI 111: optional. Return separated compute / H2D / D2H / stage telemetry from the last paged pass. */
  int (*last_pass_telemetry)(flyx_bmodel* m, flyx_pass_telemetry* out);
  /* ABI 112: optional, read-only (no pool, worker, scratch or measurement starts). For each physical layer p <
   * capacity, out_caps[p] = the FLYX_COLD_CAP_* bits the weights bound now can execute for that layer's cold routed
   * experts; *out_n_layers = the physical layers it knows (0 before any binding: nothing is executable yet). A layer
   * it does not know, or one without routed experts, gets 0. Returns 0 on success, negative on error. */
  int (*cold_layer_caps)(flyx_bmodel* m, uint32_t* out_caps, uint32_t capacity, uint32_t* out_n_layers);
  /* ABI 113: optional, read-only (seq_size's dry build: no sequence, claim, mapping or device work).  *out as seq_size
   * fills it for `layout` (paged_kv included), and for each of the target's K/V caches i < min(n, out->n_kv_home), in
   * the ABI 90 per-cache order, homes[i] = its FLYX_KV_HOME_*.  n = 0 (homes may be NULL): the count alone.  Copied
   * into the caller's array: nothing returned points into the backend.  Refused (-1): a NULL m, layout or out, n < 0,
   * or homes NULL with n > 0; else seq_size's errors. */
  int (*seq_kv_geometry)(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out, int32_t* homes,
                         int32_t n);
  /* ABI 113 (appended at the tail before publication): optional, pure host only (no device work, allocation,
   * stream or synchronization; safe at load and while planning). The fewest total workspace bytes (the step's
   * carry plus its largest op, as a manifest step declares it) the backend's prefill ops carve for one step of
   * `rows` rows inside a pass of `enclosing_rows` rows (`rows` itself for pass-by-pass, where a caller passes 0)
   * and `step_kind` (a flyx_res_step_kind, or -1 for any step; the backend answers for the kind it is given, and
   * for -1 the largest floor any prefill step can need). *out_bytes = 0: no step of this shape needs more than
   * its manifest declares, and the manifest stands as written. Returns 0 with *out_bytes set; negative on error
   * (a NULL m or out_bytes, rows <= 0, enclosing_rows < 0, or a step_kind past the enum: *out_bytes unchanged). */
  int (*prefill_workspace_minimum)(flyx_bmodel* m, int32_t rows, int32_t enclosing_rows, int32_t step_kind,
                                   uint64_t* out_bytes);
  /* ABI 113 (appended at the tail before publication): optional, read-only, pure host (no device work, allocation,
   * stream or synchronization; the backend read its file at open).  For target layer `layer` (router_hits'
   * addressing), out[0..n) = a probability over its n logical experts: the routes this machine's earlier user
   * requests decoded through the layer (the decode expert profile the backend keeps between runs), blended with the
   * model's expert prior exactly as the backend's own placement blends them, so a caller that seeds from it replaces
   * its prior for the layer rather than adding the model's a second time.  Returns 0 with out[] written; negative,
   * out[] unchanged, where there is no such signal: profiles off, no profile file of this model, none of its routes
   * through this layer, a layout whose placement the backend ranks itself, a NULL m or out, n not the layer's expert
   * count, or a layer it does not know. */
  int (*expert_prior_scores)(flyx_bmodel* m, int32_t layer, double* out, int32_t n);
  /* A read-only snapshot. end = 0 skips the projection. */
  int (*kv_pool_usage)(flyx_bmodel* m, uint64_t session_id, int64_t end, flyx_kv_pool_usage* out);
  /* ABI 122: required, read-only, pure host (no device work, allocation or synchronization).  1 where sequence `s`
   * runs adaptive round plan `plan` (flyx_program::n_checkpoints > 1) with its stopping decided on the device now: the
   * round drafts and verifies only up to the checkpoint its flyx_stop_policy picks as the drafts come.  0 otherwise
   * (no such plan, a NULL argument, a backend without adaptive plans, or a sequence whose rounds cannot stop on its
   * device: no graphs, host calls in the round's bodies, a capture the driver refused); the answer may change between
   * rounds of one sequence.  An adaptive round launched where it is 0 runs whole: it drafts and verifies its widest
   * checkpoint (the output is the same; its cost is the widest's), so the core launches fixed widths there. */
  int (*seq_stops_on_device)(const flyx_seq* s, const flyx_plan* plan);
  /* Early prefill host-side prefetch (ABI 125): called before prefill planning
   * and phase=0 publish with the upcoming prompt tokens [pos, pos + n) and up
   * to 8 preceding tokens so backends with off-device tables (e.g. PLE on disk)
   * can overlap host/SSD reads with planning and publish.  NULL: no-op.
   * Best-effort: never throws/fails the request and never touches device state. */
  void (*prefill_prefetch)(flyx_seq* s, int32_t pos, const int32_t* tokens, int32_t n,
                           const int32_t* prev_tokens, int32_t n_prev);
} flyx_backend_api;

/* A backend of this ABI, its whole table: the core and its backends are built together, and a table of any other ABI
 * or size is refused, never read in part. */
static inline int flyx_backend_abi_compatible(const flyx_backend_api* api) {
  return api && api->abi_version == FLYX_BACKEND_ABI_VERSION && api->struct_size == (uint32_t)sizeof(flyx_backend_api);
}
/* Whether the backend has these optional hooks (NULL: it does not offer them). */
static inline int flyx_backend_has_free_pinned_mem(const flyx_backend_api* api) {
  return api && api->free_pinned_ram_bytes != 0;
}
static inline int flyx_backend_has_layer_ready(const flyx_backend_api* api) { return api && api->layer_ready != 0; }
static inline int flyx_backend_has_opened_placement(const flyx_backend_api* api) {
  return api && api->opened_placement != 0;
}
static inline int flyx_backend_has_expert_host_copy(const flyx_backend_api* api) {
  return api && api->expert_host_copy != 0;
}
static inline int flyx_backend_has_router_hits(const flyx_backend_api* api) { return api && api->router_hits != 0; }
static inline int flyx_backend_has_exact_load(const flyx_backend_api* api) {
  return api && api->estimate_load_layout && api->open_layout && api->opened_expert_split;
}
static inline int flyx_backend_has_pinned_load(const flyx_backend_api* api) {
  return flyx_backend_has_exact_load(api) && api->estimate_load_layout_with_pinned_room &&
         api->open_layout_with_pinned_room;
}
/* True only where ABI 90 optional startup measurement entry points are present and non-NULL. */
static inline int flyx_backend_has_startup_probe(const flyx_backend_api* api) {
  if (!api) return 0;
  if (api->abi_version < 90u) return 0;
  if (api->struct_size <
      (uint32_t)(offsetof(flyx_backend_api, startup_measure_graph_capture) +
                 sizeof(api->startup_measure_graph_capture)))
    return 0;
  return api->startup_measure_event_overhead != 0 && api->startup_measure_pcie != 0 &&
         api->startup_measure_stages != 0 && api->startup_measure_cpu_moe != 0 &&
         api->startup_measure_graph_capture != 0;
}
/* True only where ABI 90 optional concurrent RAM contention probe is present and non-NULL. */
static inline int flyx_backend_has_concurrent_ram_probe(const flyx_backend_api* api) {
  if (!api) return 0;
  if (api->abi_version < 90u) return 0;
  if (api->struct_size <
      (uint32_t)(offsetof(flyx_backend_api, startup_measure_concurrent_ram) +
                 sizeof(api->startup_measure_concurrent_ram)))
    return 0;
  return api->startup_measure_concurrent_ram != 0;
}

static inline int flyx_backend_has_abilities(const flyx_backend_api* api) {
  return api && api->abi_version >= 90u &&
         api->struct_size >= (uint32_t)(offsetof(flyx_backend_api, backend_abilities) + sizeof(api->backend_abilities)) &&
         api->backend_abilities;
}

static inline int flyx_backend_has_residency_layers(const flyx_backend_api* api) {
  return api && api->abi_version >= 91u &&
         api->struct_size >= (uint32_t)(offsetof(flyx_backend_api, set_expert_residency_layers) +
                                       sizeof(api->set_expert_residency_layers)) &&
         api->set_expert_residency_layers;
}

static inline int flyx_backend_has_expert_device_page_bytes(const flyx_backend_api* api) {
  return api && api->abi_version >= 91u &&
         api->struct_size >= (uint32_t)(offsetof(flyx_backend_api, expert_device_page_bytes) +
                                       sizeof(api->expert_device_page_bytes)) &&
         api->expert_device_page_bytes;
}

static inline int flyx_backend_has_expert_prefill_copy(const flyx_backend_api* api) {
  return api && api->struct_size >= (uint32_t)(offsetof(flyx_backend_api, expert_prefill_copy) +
                                               sizeof(api->expert_prefill_copy)) && api->expert_prefill_copy;
}

static inline int flyx_backend_has_startup_clocked_stages(const flyx_backend_api* api) {
  return api && api->struct_size >= (uint32_t)(offsetof(flyx_backend_api, startup_measure_clocked_stages) +
      sizeof(api->startup_measure_clocked_stages)) && api->startup_measure_clocked_stages;
}

static inline int flyx_backend_has_prefill_workspace_budget(const flyx_backend_api* api) {
  return api && api->abi_version >= 90u &&
         api->struct_size >= (uint32_t)(offsetof(flyx_backend_api, prefill_workspace_budget) + sizeof(api->prefill_workspace_budget)) &&
         api->prefill_workspace_budget;
}

static inline int flyx_backend_has_resource_plan(const flyx_backend_api* api) {
  return api && api->abi_version >= 124u &&
         api->struct_size >=
             (uint32_t)(offsetof(flyx_backend_api, clear_resources) + sizeof(api->clear_resources)) &&
         api->reserve_resources != 0 && api->place_weights != 0 && api->enter_prefill != 0 &&
         api->enter_decode != 0 && api->clear_resources != 0;
}
static inline int flyx_backend_has_prefill_workspace_minimum(const flyx_backend_api* api) {
  return api && api->abi_version >= 113u &&
         api->struct_size >= (uint32_t)(offsetof(flyx_backend_api, prefill_workspace_minimum) +
                                        sizeof(api->prefill_workspace_minimum)) &&
         api->prefill_workspace_minimum != 0;
}
static inline int flyx_backend_has_expert_prior_scores(const flyx_backend_api* api) {
  return api && api->abi_version >= 113u &&
         api->struct_size >= (uint32_t)(offsetof(flyx_backend_api, expert_prior_scores) +
                                        sizeof(api->expert_prior_scores)) &&
         api->expert_prior_scores != 0;
}

/* Query the optional extension, including the fixed host-only contract of the built-in CPU reference backend.
 * Returns 1 when no report is available and a negative code on a query error. */
static inline int flyx_backend_query_abilities(const flyx_backend_api* api, flyx_bmodel* m,
                                               flyx_backend_abilities* out) {
  if (!out || !m) return -1;
  if (flyx_backend_has_abilities(api)) return api->backend_abilities(m, out);
  const flyx_backend_abilities empty = {0};
  *out = empty;
  if (!flyx_backend_abi_compatible(api) || !api->name || strcmp(api->name, "cpu_ref") != 0) return 1;
  out->dense_layer.nonresident_paths = FLYX_PATH_CPU;
  out->routed_expert.nonresident_paths = FLYX_PATH_CPU;
  out->embed.nonresident_paths = FLYX_PATH_CPU;
  out->head.nonresident_paths = FLYX_PATH_CPU;
  out->orders = 1u << FLYX_PROGRAM_ORDER_PASS_BY_PASS;
  out->prefill_launch_rows = INT32_MAX - FLYX_MAX_ROWS;
  return 0;
}

typedef const flyx_backend_api* (*flyx_backend_entry_fn)(void);

#ifdef __cplusplus
}
#endif
#endif /* FLYX_BACKEND_ABI_H */
