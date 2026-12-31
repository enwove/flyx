// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CUDA backend's internals, shared by its host sources:
//   backend.cpp         the ABI table, probe, close, the layouts entered
//   open_model.cpp      the open: the options settled, the model bound
//   layouts.cpp         the core's layouts taken: addresses reserved, weights placed, a pass plan entered
//   options.cpp         the table of the options (BackendOptions), its parser and description
//   blocks.h the model as blocks and the state table
//   loader/bind*.cpp    the description's tables -> blocks and state, weights laid out for the kernels
//   loader/weights.cpp  weights onto the device, the NVFP4 copies drafting reads
//   runtime/state.cpp   building and sizing a sequence, row buffers (sizes, layout), the shared prefill buffers
//   runtime/session_state.cpp  a sequence's state: its K/V caches (kv_cache_rules.h what each is, kv_tier_plan.h where
//                       it goes, kv_cache_alloc.h), their pageable layers (kv_spill_buffers.h), recurrent states
//   runtime/prompt_pass.cpp  prefill passes
//   runtime/runner.cpp  rounds (graphs, the token ring) and waiting; batch_rounds.cpp a round of several sequences,
//                       checkpoints.cpp rollback, snapshots.cpp a sequence's state in host memory
//   runtime/vision_encode.cpp  the vision encoder
//   runtime/adaptive_graph.cpp  an adaptive round's conditional graph: drafting, the device's stop, its verify branch
//   runtime/graphs.cpp  what the round graphs take of the device's memory, a session's room for them
//   regions/            what each node runs on its block (layers.h; a file a kind of layer: attention.cpp, moe.cpp,
//                       drafters.cpp, ...; layers.cpp what they share), a GEMM on a weight (linear.cpp), plans: which
//                       blocks the kernels take (supported.cpp), lower() (plan.cpp), a prefill pass's steps
//                       (pass_steps.cpp), running a plan (pass.cpp) and a node (nodes.cpp)
// The kernels they launch are declared in kernels/launchers/ (built by nvcc into a static library).
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <set>
#include <source_location>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backends/cuda/runtime/prefill_workspace_layout.h"
#include "backends/cuda/blocks.h"
#include "backends/cuda/drafter_family.h"
#include "backends/cuda/loader/weight_layout.h"
#include "backends/cuda/errors.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "backends/cuda/variants/attention_rows_config.h"
#include "backends/cuda/runtime/draft_ring.h"
#include "backends/cuda/runtime/bus_bill.h"
#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/copy_calendar.h"
#include "backends/cuda/runtime/cpu_execution.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/offload/ddr_envelope.h"
#include "backends/cuda/runtime/window_ring.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/ple_prefetch.h"
#include "backends/cuda/runtime/stage_lane.h"
#include "backends/cuda/runtime/strata_phase.h"
#include "backends/cuda/runtime/vision_disk.h"
#include "core/interfaces/options.h"
#include "flyx/backend_abi.h"
#include "flyx/kv_storage.h"
#include "ops/dtype/ref.h"

namespace flyx::cuda {

// ---- errors ----------------------------------------------------------------------------------
// The message last_error() returns (per thread).
extern thread_local std::string g_error;
void ck(cudaError_t e, const char* what);
#define CK(x) ::flyx::cuda::ck((x), #x)
// The model's device memory (flyx_bmodel::alloc) and the prefill buffers: cudaMalloc that never takes more than the
// GPU has free.  Windows' driver lets an allocation past the free memory succeed in host memory, read over the bus
// every round (Qwen3.5-4B NVFP4 beside other programs holding 4.7 of 8 GB: 12.5 tok/s plain against 132.4); this
// throws OutOfDeviceMemory instead (and so does a refusal by the driver).  device_room: the same check alone, for
// memory the driver maps (a VMM slab), throwing where device_malloc would; `floor` what it keeps free
// (allocation_floor for one allocation of `bytes`, kPiecesFloor for memory made of pieces of kPieceBytes at most).
void device_room(size_t bytes, size_t floor);
// The most one allocation could take now that device_room with `floor` lets through: free memory less the floor on
// Windows, the free memory elsewhere (the driver refuses past it).
size_t device_spare(size_t floor);
void* device_malloc(size_t bytes, const std::source_location& where = std::source_location::current());
// Stream and event creation wrappers: call the CUDA runtime directly in production, or the loader test's fault
// injection hook when compiled with FLYX_TEST_DEVICE_ALLOC.
cudaError_t create_stream_flags(cudaStream_t* out, unsigned flags);
cudaError_t create_stream_priority(cudaStream_t* out, unsigned flags, int priority);
cudaError_t create_event_flags(cudaEvent_t* out, unsigned flags);
// cudaMemGetInfo, or the loader test's fault injection hook when compiled with FLYX_TEST_DEVICE_ALLOC.
cudaError_t mem_get_info(size_t* free, size_t* total);
// cudaDeviceSynchronize, or the loader test's fault injection hook when compiled with FLYX_TEST_DEVICE_ALLOC.
cudaError_t device_synchronize();
// Mapped page-locked host memory (cudaHostAlloc, cudaHostAllocMapped), pages of the process's own registered as such
// (cudaHostRegister, cudaHostRegisterMapped), the device's address of either (cudaHostGetDevicePointer), and whether the
// current device reads registered pages at the host's address (cudaDevAttrCanUseHostPointerForRegisteredMem: 0 on
// Windows' WDDM driver, an RTX 5070 Ti measured): the runtime's calls in production, the loader test's fault injection
// hook when compiled with FLYX_TEST_DEVICE_ALLOC.
cudaError_t host_alloc_mapped(void** out, size_t bytes);
cudaError_t host_register_mapped(void* p, size_t bytes);
cudaError_t host_device_pointer(void** out, void* p);
cudaError_t registered_at_host_address(int* yes);
// Records m for last_error(); returns -1 (or FLYX_ERR_OOM for device memory exhaustion).
int fail(const std::string& m);
int fail_oom(const std::string& m);
// A call that threw: FLYX_ERR_DEVICE where the device's context failed (told by the device, not the message: past
// the error it still fails to synchronize twice over, the second time with any error the context does not keep
// cleared first, and not for out of memory: a device short of it) or where a switch of plans left a weight with no
// copy to read (DeviceStateLost: the device itself still answers), else FLYX_ERR_OOM for device memory, else -1;
// `what` before the exception's message.  The probe runs only here, on a call that already failed: a call that
// succeeds waits for nothing more.  Either loss is latched for the process (device_lost), its first error kept for
// every later message.
int fail_exception(const std::exception& e, const std::string& what = {});
// Whether fail_exception found the device lost earlier in this process; fail_device_lost() records the message
// naming its first error and returns FLYX_ERR_DEVICE.
bool device_lost();
int fail_device_lost();
// Testing: what fail_exception's probe answers (1 failed, 0 working), as if the device had said so; -1 the device's own.
void device_lost_for_test(int answer);
// Testing: the error fail_exception's probe hears from each of its waits for the device (a cudaError_t, as a device
// short of memory or a failed context answers them), after the device's own wait; 0 the device's own answer.
void device_sync_fault_for_test(int error);
// fail() for a call given no sequence (a session whose seq_new failed or was never made): an error, not a crash.
int no_sequence(const char* call);

// A side stream and its events (Launch::side), made beside the stream it forks from and gone with it.  `ahead`: at the
// device's greatest stream priority, so the blocks of a branch the stream it forks from joins again go ahead of the
// waiting blocks of that stream's kernels (a round's side stream where BackendOptions::side_ahead says, whose graphs
// keep each kernel's priority: runner.cpp instantiate; a stage lane's).
inline void create_side(SideStream* s, bool ahead = false) {
  if (ahead) {
    int least = 0, greatest = 0;
    CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    CK(create_stream_priority(&s->st, cudaStreamNonBlocking, greatest));
  } else {
    CK(create_stream_flags(&s->st, cudaStreamNonBlocking));
  }
  CK(create_event_flags(&s->fork, cudaEventDisableTiming));
  CK(create_event_flags(&s->join, cudaEventDisableTiming));
}
inline void destroy_side(SideStream& s) {
  if (s.fork) cudaEventDestroy(s.fork);
  if (s.join) cudaEventDestroy(s.join);
  if (s.st) cudaStreamDestroy(s.st);
}

// ---- options ---------------------------------------------------------------------------------
// The CUDA backend's options (flyx_open_options::options, "key=value,..."):
//   profile=1             time every node of every pass, printed when the session ends (no graphs)
//   graphs=0              launch a round's kernels one by one instead of replaying its graph
//   fusion=0              the generic implementation of every region, no fused overrides
//   gdn_round=0           a GDN layer's round as four kernels, not one
//   gdn_round_cluster=0   that one kernel as one CTA a head, not a cluster of blocks (sm_90 and later; the same bits,
//                         what GPUs before sm_90 run; in a release build, which has it for them alone, as gdn_round=0)
//   round_glu=0           a round's GLU in a kernel of its own, not in the gate|up GEMM (block weights, 8 bits;
//                         NVFP4 weights on both sides, 1..16 rows: gemm_fp4_glu; the same bits)
//   side_stream=0         a round's narrow GEMMs of a stack after its wide ones, not beside them on a second stream
//                         (and a QSA round's indexer after the attention's input projection, not beside it)
//   side_ahead=0|1        a round's side stream at the device's default / greatest priority, with 1 its graphs'
//                         kernels at their streams' priorities and a MoE round's shared expert on it from the layer's
//                         input read on, beside the router (the same bits; default: the GPU's own table, side_ahead)
//   scatter_ahead=0|1     a MoE round's Hyper-Connection scatter after the routed experts reads its inputs but their
//                         rows, and computes the shared expert's gate, after / before it waits for their down
//                         projection (the same bits; default: the GPU's own table, scatter_ahead)
//   round_wide=16|32      a wide round's rows of a GEMM on packed weights in 8 bits a launch takes (the GPU's own
//                         table's blocks_round_wide, else 16).  A release build compiles the kernel of a 32-row
//                         launch into the code of an architecture where a GPU table that this code runs names
//                         blocks_round_wide (tables::bucket_runs) and refuses 32 at the load on other code;
//                         FLYX_TUNE_CANDIDATES=ON has it on every architecture.  The same bits.
//   lora_lanes=1|2|4|8    measurement: an adapter's second product with that many lanes an output (clamped to the
//                         rank's 8-element steps), not lora_lanes' choice; other bits
//   lora_glu=0            gate's and up's adapter products in lora_up, not taken by the SwiGLU (ranks <= 32)
//   attention=split|head  prefill attention in float32 / no KV-head grouping (and no FP8 K/V)
//   rows_attention_cfg=auto|default|8w1b2s|6w2b2s6r|8w2b2s|8w0b3s|6w2b2s8r|16w0b2s|16w1b2s|16w0b3s|16w1b3s
//                         measurement: override k_attention_rows_mma launch bounds and copy stages for FP8 and NVFP4
//                         caches with 1 or 2 warps per row (16w* at head dim <= 128 only, 8 rows/block at G = 16).
//                         Same bits; non-default overrides require FLYX_TUNE_CANDIDATES=ON (every applicable kv/hd).
//                         (rows_attention=cores, rows_attention_parts, rows_attention_q=fp8, sc_cluster=4,
//                         attn_full_tiles=0, qsa_union=f16 and index_prec=fp32|fp16 too: their kernels
//                         are no default's, and a release build refuses them: options.cpp, with_candidates)
//   qsa_union=auto|off|f16|e4m3  a prompt pass's QSA attention (head dim 256, FP8 caches): the BlockUnion kernel on
//                         e4m3 tensor cores where its code is sm_90's, else the per-row kernels (auto, e4m3); on
//                         binary16 tensor cores everywhere (f16); never (off).  Other bits: measurement
//   index_prec=fp32|fp16|fp8  QSA materialized group-key precision (default: fp8 e4m3 with per-group float32 scale,
//                         ~1/4 memory; fp16: half memory; fp32: exact); a DSA indexer's keys are kept at their own
//                         bits whatever it says (binary16 at index_key_bits 16, float32 at 32)
//   gemm=rows             every GEMM on the CUDA-core row path
//   pdl=0|1 programmatic dependent launch off / on (default: the GPU's table)
//   skinny_l1=0|1         every 1..16-row bf16 GEMM with the driver's shared memory carveout / with the least that
//                         keeps its blocks an SM, the rest L1 (the same bits; default: the GPU's table, by rule)
//   wait=spin|poll|auto   wait for the device by spinning (lowest latency, one core busy), by polling with short sleeps
//                         (the default on Linux), or (auto, the default on Windows) spinning while the last waits for a
//                         round's result took under 1.5 ms (a sleep ends ~0.5 ms late), polling past that (runner.cpp)
//   draft_weights=auto|nvfp4|q8|exact  drafter weight precision (auto: target-matched when roomy, NVFP4 when VRAM is
//                         tight; nvfp4: 4-bit; q8: Q8_0; exact: file precision and uncompacted draft head)
//   draft_kv=16           MTP, DFlash2 and DSpine drafter K/V caches in binary16, not the target's scaled format
//                         (FP8 or NVFP4)
//   draft_experts=auto|exact|q4_k|iq4_xs  the block type an MTP layer's routed experts (read only by drafts) are held
//                         in (loader/draft_experts.h): exact as stored; auto the measured one where the load sheds
//                         target experts, else as stored
//   blocks=bf16           GGML block weights (GGUF) decoded to bf16 at load instead of kept packed
//   embed=gpu an embedding table no head reads on the GPU, not in host memory
//   tuning=defaults every kernel by the defaults' rules, not this GPU's tuning table
//   tuning=NAME the tuning table of that name (rtx4090...), whatever the GPU
//   log_shapes=1          print every GEMM shape once
//   stage_ahead=0         K/V in host memory copied to the device right before each attention, not beside the
//                         layers before it; stage_blocks=N: the blocks that copy beside them;
//                         stage_window=N: with strata or auto, a staging's positions (16384)
//   stage_dma=0           use staging kernels for host Strata prefixes and historical prefill KV windows
//   hc_wide16=0           a prefill pass of more than 16 rows keeps its hyper-connection streams (hc_wide) in
//                         float32, not bf16 (regions/hc.cpp hc_wide16_pass): an off switch for measurement
//   strata_copy_slots=2|3 host Strata copies staged at once with stage_ahead=1 (default 2, no more than there are): the
//                         copy ring's bytes, this many whole copies' or twice as many chunks' (and more where the pool
//                         holds them anyway)
//   strata_copy_chunks=N  a host Strata copy at the full context streamed through the copy ring N chunks of the scan's
//                         splits at a time (1 to 64, a power of two; 1: whole copies); default 0: 16 chunks where the
//                         ring is what keeps copies on the GPU (copy_ring_buys), whole copies elsewhere
//   copy_dma_us=N         with copies in host memory, the stage lane's copies (the copy ring's and stage_dma's windows)
//                         in pieces of what it moves in N microseconds at its measured rate (150; 0: whole)
//   copy_lead=N           a copy's chunks of up to the copy ring's Nth (0: of strata_copy_chunks' positions); the same
//                         bits either way
//   strata_compact=1       remove the structural padding from hosted 256d three-bit Strata copies
//   mtp_window=N          past 8 N positions of context, the MTP layer's draft steps read its last N positions
//                         exactly (4096; 0: its whole cache on the device, every position exact) and the others
//                         through a copy of mtp_copy=BITS bits (2; 0, or heads strata attention is not compiled
//                         for: none, then its first mtp_sink=N exactly, 64);
//                         mtp_ring=0: its cache a slot a position, not a ring (tests)
//                         dflash_ring=0: a sliding-window DFlash2 cache flat, not a ring (tests)
//                         kept_taps=0: every round runs its block drafter's context step (flyx_seq::KeptTaps; tests)
//   qsa_host=auto|0|1     a QSA layer's K/V in host memory, its selected groups read through a device cache
//                         (auto: where the layout puts positions in host memory, the cache as large as its device
//                         positions); ablations: qsa_slots=N the cache's groups (at least 8 x the layer's kept
//                         groups), qsa_window=N at most N positions before a pass read in its ring, qsa_protect=N
//                         tiles a group read lately stays; qsa_stats=1 its counts printed when a session ends,
//                         qsa_trace=N its last N tiles' selections written to qsa-trace-kvK.bin
//   strata_denom=N strata attention refines one pair of positions in N a row (default 16 with
//                         a 2-bit copy, 64 with more; 0: none, the copy alone), at least strata_least=N pairs (32),
//                         plus the last strata_recent=N positions, and at most strata_most=N pairs (256; 0: no
//                         bound); strata_cta2=0: a 2-bit copy's scan a warp each, not on the CTA-packed
//                         kernel (same bits)
//   strata_from=N         --kv-method auto: read the copy from position N on (outranks the switch the engine
//                         sets in each layout and the open's)
//   strata_profile=auto|off|nocache  the core's per-machine disk cache under FLYX_STRATA_PROFILE_DIR (plan_cache:
//                         interfaces::strata_cache_enabled) read and written (auto) or neither (off, nocache);
//                         the backend keeps no cache of its own there
//   moe_dp4a=default|original|1x1|1x2|2x1|2x2|4x1|4x2  measurement: every staged IQ3_XXS, IQ3_S, IQ2_S, IQ2_XXS,
//                         IQ2_XS, IQ4_NL, Q4_K, Q8_0 and NVFP4 expert dp4a GEMM in one configuration
//                         (variants/candidates.toml, moe_dp4a): columns per warp x K/32 units in flight per lane, a
//                         fused column a gate/up pair; these specialize one-row grouped tiles.  default: the tables'
//                         rules (moe_gate_up, moe_down) for fused gate|up and down GEMMs, the original tiles
//                         elsewhere; original: those tiles everywhere.  A release build compiles non-original
//                         configurations only for fused gate|up and down in the row bands and architectures its tables
//                         reach, so forcing a non-original override requires FLYX_TUNE_CANDIDATES=ON.
//   moe_down_half=default|off|1|2|4  measurement: half-warp down tile (k_moe_blocks_q8_dp4a_half, K <= 512, 0-ULP
//                         bit-identical to full-warp moe_dp4a_tile) outputs per half-warp (2*C outputs per warp).
//                         default: consult the GPU table's [rules] moe_down entries (keeping C = 2 on original
//                         32-value tables-free types Q4_0, Q5_0, Q8_0, IQ4_NL, NVFP4 q8, and full-warp elsewhere);
//                         off: force full-warp everywhere; 1|2|4: force half-warp C across all half-capable types
//                         (those plus Q4_K, IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S; forcing across all types and
//                         row bands requires FLYX_TUNE_CANDIDATES=ON).
enum class WaitMode { poll, spin, automatic };  // option wait=poll|spin|auto
enum class PageableKvMode { off, on, automatic };  // option pageable_kv=off|on|auto
struct BackendOptions {
  KernelOptions kernels;  // the ones launches consult
  std::string alloc_audit;  // option alloc_audit=FILE: write every device allocation and the live set at each step to FILE
  std::string paged_step_trace;  // option paged_step_trace=FILE: write per-step GPU/copy/stage/host timings to FILE
  int bus_bill = 0;  // measure one fixed-width round per this many decode launches
  // At a request's end, pin this many more of the session's checkpoint slots (the ones its next checkpoints take),
  // between requests, rather than at the next request's first checkpoints on its way to the first token (cudaHostAlloc
  // of a slot: 10-35 ms for Inkling-2-Mini's 160 MiB, 188 MiB with DSpark's caches, on RTX PRO 6000 hosts).  0: each
  // slot at its first checkpoint.  The bytes are the ones the session's budget counts already (dry_host_bytes); the
  // bits are the same.
  int checkpoint_ahead = 0;
  bool profile = false, graphs = true, fusion = true;
  // A round's side stream ahead of the stream it forks from (create_side's `ahead`): at the device's greatest priority,
  // its graphs instantiated with their kernels' priorities (runner.cpp instantiate), and a MoE round's shared expert on
  // it from the layer's input read on, beside the router and the routing (regions/moe.cpp MoeRun::shared_from_read).
  // The same kernels on the same inputs, so the same bits.  The GPU's own table's side_ahead (the schedule its rounds
  // were timed with; take_table_counts) unless option side_ahead says.
  bool side_ahead = false;
  // A MoE round's Hyper-Connection scatter after the routed experts (hc_moe_scatter_rmsnorm, where the shared expert
  // ran on the side stream and the routed experts' grouped dp4a down projection, which waits before it triggers, is
  // the last kernel before it: regions/moe.cpp MoeRun::leave) reads its inputs but the experts' rows, and computes
  // the shared expert's gate, before it waits for that projection (its inputs_ahead).  The same operations in the
  // same order, so the same bits.  The GPU's own table's scatter_ahead (the schedule its rounds were timed with;
  // take_table_counts) unless option scatter_ahead says.
  bool scatter_ahead = false;
  // A prefill pass that samples runs the blocks only the head reads (FLYX_RUN_SAMPLED) on its last rows alone, the
  // same bits (false: on every row)
  bool sampled_last = true;
  // A target's Q8_0 head is held as planes and a drafted round scores on both only the tokens a screen of the high one
  // leaves its choice (head_screen_logits), the same tokens (false: the head as the file lays it out, every logit
  // computed).  The GPU's own tuning table's head_screen where the option is not given (take_table_counts).
  bool head_screen = false;
  interfaces::DraftWeightsMode draft_weights = interfaces::DraftWeightsMode::kAuto;
  int draft_experts = -1;  // draft_experts: -1 auto, 0 exact (as stored), else the GGML block type (draft_experts.h)
  bool stage_dma = true;
  // A prefill pass of more than FLYX_MAX_ROWS rows keeps its hyper-connection streams in bf16 (hc_wide16_pass):
  // option hc_wide16=0 clears it (float32 streams, the bits of every other pass).
  bool hc_wide16 = true;
  bool moe_act16 = true;
  int moe_a4_gu_terms = 1;
  int moe_a4_dn_terms = 2;
  // How a thread waits for the device (runner.cpp; on WSL2 every CUDA wait spins a core, so the default polls).  On
  // Windows a sleep ends on a high-resolution timer, about 0.5 ms after it is asked to, so a round's result that the
  // last waits say comes within 1.5 ms (kSpinBelowUs) is spun for (auto).
#if defined(_WIN32)
  WaitMode wait = WaitMode::automatic;
#else
  WaitMode wait = WaitMode::poll;
#endif
  bool tuning_defaults = false;  // tuning=defaults
  std::string tuning_table;      // tuning=NAME
  bool pdl_given = false;        // option pdl was given: the GPU table's default does not apply
  bool guess_k_given = false;    // ... option guess_k, prefetch_k: the GPU table's
  bool prefetch_k_given = false; // counts of guessed experts do not apply
  bool ahead_blocks_given = false;  // ... option ahead_blocks: nor its count of blocks that ask L2 ahead
  bool gdn_ahead_blocks_given = false;  // ... option gdn_ahead_blocks: nor that count for gated delta nets
  bool mixer_ahead_blocks_given = false;  // ... option mixer_ahead_blocks: nor that count for mixers' inputs
  bool attn_round_far_given = false;  // ... option attn_round_far: nor its far key tiles of a round's row
  bool attn_far_pairs_given = false;  // ... option attn_far_pairs: nor its rows times far keys of a prompt pass
  bool round_wide_given = false; // option round_wide was given: the GPU table's blocks_round_wide does not apply
  bool side_ahead_given = false; // option side_ahead was given: the GPU table's side_ahead does not apply
  bool scatter_ahead_given = false;  // ... option scatter_ahead: nor its scatter_ahead
  bool select_loads16_given = false;  // ... option select_loads16: nor its select_loads16
  bool head_screen_given = false;  // ... option head_screen: nor its head_screen
  bool context_beside_given = false;  // ... option context_beside: nor its context_beside
  bool full_draft_head = false;  // draft_head=full: draft logits from the whole (NVFP4) head, not draft_pick
  // eagle4_tree=BEAMxSTEPS: EAGLE-4's draft trees, the nodes a step keeps and the steps a tree takes (0: as its width
  // asks, eagle4_tree_steps(): 2 width / 3)
  int eagle4_beam = 4, eagle4_steps = 0;
  bool draft_kv16 = false;       // draft_kv=16: MTP, DFlash2 and DSpine caches in binary16 beside a scaled target
  bool expert_gather = true;
  // Gathered rounds copy only host-resident experts, beside the device-resident GEMMs; a round's expert cache copies
  // beside its GEMMs too (else right before them).
  bool expert_overlap = true;
  bool pass_gather = true;  // prompt passes copy their host-resident experts in waves beside the GEMMs
  bool expert_cache = true;  // rounds replace the experts on the device (runtime/paged/expert_cache.h)
  // With expert_path=hybrid: the thousandths of a cached layer's missing experts that a sequence's own round leaves to the
  // CPU (kernels/launchers/expert_cache.cuh ExpertCacheSplit) in the layers whose experts it computes to the GPU's bits
  // (paged::cache_split_fit), while the others are copied.
  // No share given: auto uses measured costs and an explicit hybrid path takes half.
  int expert_cache_cpu_share = -1;
  // Local decode route cache: auto, 0 (disabled), or a directory.
  std::string expert_profile = "auto";
  int expert_simd = 512;  // upper bound on vector width for cold CPU dots
  // moe_nvfp4_rounds and moe_situ given by name: auto, the default, leaves each to
  // resolve_nvfp4_decode at load (runtime/offload/expert_path.h), which gives an NVFP4 expert file the q8exact bundle
  // (q8 rounds, exact SiTU).
  bool nvfp4_rounds_given = false, moe_situ_given = false, moe_pairs_f16_given = false;
  // The dense CPU MLPs' workers (cold_pool.h) spin this long after a batch before they sleep.
  int expert_cpu_spin_us = 2000;
  // Dense Q4_K MLP CPU offload (-1: auto via planner when Gate 4 bit-exact, 0: off, 1: force CPU for overflow MLPs).
  int dense_cpu = -1;
  // Workers shared with dense CPU MLPs and the time a round waits before computing late experts itself.
  int expert_hybrid_threads = 0, expert_hybrid_wait_us = 2000;
  // ExpertPath: automatic, mapped or hybrid. The exact option resolves to mapped or hybrid at open.
  int expert_path = 0;
  std::string expert_path_cache = "auto";
  bool packed_blocks = true;     // blocks=bf16 clears it
  int hc_quant = 0;              // hc_quant=0 (off, default), 1 (force Q8_0), auto (-1: Q8_0 on quantized models)
  int embed = 0;                 // embed=auto (0: host memory unless the GPU has room, open_model), host (1), gpu (2)
  int vision = FLYX_VISION_DEV_DISK;         // vision=disk (0: temp file, 0 VRAM/RAM), host (1), gpu (2), auto (3)
  int vision_quant = FLYX_VISION_QUANT_Q8;   // vision_quant=q8 (0), exact (1), nvfp4 (2)
  int wide = 0;                  // wide=auto (0: wide lookup rounds where the GPU has room, open_model), 0 (1), 1 (2)
  int strata_copy_slots = 2;
  int strata_copy_chunks = 0;  // 0: auto (copy_ring_geometry)
  bool strata_copy_timing = false;
  bool wddm_budget = false;    // fit within the live Windows local video-memory budget
  // copy_lead=N: a chunk of up to the copy ring's Nth (0: of copy_chunk_positions); copy_dma_us=N: the stage lane's
  // copies in pieces of what it moves in N microseconds (0: whole).
  int copy_lead = 0, copy_dma_us = 150;
  // ple_io_depth=N: at most N page reads of a PLE store in flight (0: all the pages one decode round can read).
  int ple_io_depth = 0;
  // ple_unpinned=copy|file: a PLE table placed in host memory that finds no page-locked room at bind is a pageable
  // copy (0) or read from its file through its row cache (1; a table with no file stays a copy).  -1: read from its
  // file where the open's placement is FLYX_PLE_AUTO (the estimate's choice), a copy where it is FLYX_PLE_HOST.
  int ple_unpinned = -1;
  // Not options: the core's CPU ledger (flyx_open_options::cpu_cap, cpu_brand, cpu_quota_milli; ABI 69,
  // core/resources/core_ledger.h): the threads the CPU pools may keep busy now (null: no ledger, cold_pool.h's
  // cpu_pool_threads), the CPU's brand and its quota in thousandths, for what is measured on this machine.
  const volatile int32_t* cpu_cap = nullptr;
  std::string cpu_brand;
  int cpu_quota_milli = 0;
  // Not an option: expected decode rows per round (flyx_open_options::round_rows; ABI 76; 1: plain decoding,
  // >1: drafter verify round rows).  Priced by expert_path=auto from measured per-row-count rates.
  int round_rows = 1;
  bool strata_compact = false;  // pack the two shared words into the 24 private words of a hosted 256d 3-bit copy
  // Hybrid WDDM pinned + pageable host K/V overflow for Strata sessions (tiers.cpp / kv_tier_plan.cpp):
  //   auto: keep low-bit copies and as many K/V layers as fit in WDDM pinned budget, spill remaining K/V layers to
  //         ordinary pageable RAM (0 bytes WDDM non-local); no-op on Linux unless pinned_host_mb is set.
  //   on:   place all tiered Strata K/V layers in pageable RAM (testing).
  //   off:  always pin all host K/V via cuMemCreate/cudaHostAlloc.
  PageableKvMode pageable_kv = PageableKvMode::automatic;
  int pinned_host_mb = -1;  // override pinned host budget in MiB (-1: query DXGI NON_LOCAL on Windows, unlimited else)
  // A QSA layer's K/V (KvBuf::qsa, qsa_cache.cu): qsa_host=auto in host memory where the layout puts positions there
  // (its device part short of the context), 1 always, 0 never.  Ablations and diagnostics: qsa_slots=N the device
  // cache's groups (0: as the layout's device positions give, at least the layer's keep);
  // qsa_window=N at most N positions before a pass read in the ring (0: what it holds); qsa_protect=N tiles a group
  // read lately stays (0: the hand takes any slot the tile does not read); qsa_stats=1 prints each layer's cache
  // counts when its session ends; qsa_trace=N writes its tiles' selections.
  int qsa_host = -1, qsa_slots = 0, qsa_window = 0, qsa_protect = 0;
  int qsa_rows_cap = -1;  // qsa_rows_cap=auto|0: auto widens hosted-QSA rows_cap within cache_dp; 0 keeps plan width
  int qsa_stage = -1;  // qsa_stage=auto|0|1: stage QSA layers' host K/V on the device during wide prefill passes
  bool qsa_stats = false;
  int qsa_trace = 0;  // qsa_trace=N: each QSA layer's last N tiles' selections written to qsa-trace-kvK.bin at the end
  int qsa_host_store = kQsaStoreAuto;  // qsa_host_store=auto|exact|q4_0|k8v4 (auto: qsa_store_resolve)
  bool qsa_reuse = true;  // qsa_reuse=0: no reuse distances counted (their cost measured; qsa_round_bytes as if none)
  std::string strata_profile = "auto";  // strata_profile=auto|off|nocache: the core's plan_cache reads; none here
};
bool parse_options(const char* text, BackendOptions* o, std::string* err);
// The CPU pools' threads by default, from the core's ledger (BackendOptions::cpu_cap): the hybrid's workers (the
// ledger's threads less the lead's, at most HybridPool::kMaxThreads), and the dense MLPs' ColdPool's (all of the
// ledger's: the round waits for the MLP, and the pool's caller is one of its threads).
// runtime/offload/expert_path_rates.cpp.
int hybrid_pool_threads(const BackendOptions& o);
int effective_hybrid_threads(const BackendOptions& o);
int dense_cpu_mlp_threads(const BackendOptions& o);
// The environment as apply_env_aliases reads it (null: std::getenv; tests pass their own).
using EnvLookup = const char* (*)(const char* name);
// The options' legacy environment spellings (options.cpp's kEnvAliases, docs/server.md): FLYX_SC_CLUSTER for option
// sc_cluster and so on; a variable unset, empty or not an integer leaves its option as it is.
void apply_env_aliases(BackendOptions* o, EnvLookup lookup = nullptr);
// The options a load runs with: those environment spellings, then `text` (FLYX_BACKEND_OPTIONS and --backend-opt),
// which overrides them.
bool resolve_options(const char* text, BackendOptions* o, std::string* err, EnvLookup lookup = nullptr);
// An MoE block whose experts the MXFP4 expert pass kernels take in prompt passes (moe_mxfp4_q8.cu, moe_mxfp4_bf16.cu,
// moe_mxfp4_mxfp8.cu): gpt-oss's, its gate and up stacked (in the file, or apart there and stacked at load) and its
// down MXFP4 weights of `desc`, kept packed (packed_blocks), with the clamped SwiGLU (FLYX_MOE_SWIGLU_OAI).  Experts
// of another activation (SwiGLU, SiTU), gate and up run apart, experts of other types or decoded at load take the
// GGML blocks' expert kernels, as every MoE layer of a model with one such layer does (RowNeeds::moe_mxfp4).  Gateless
// MXFP4 experts (FLYX_MOE_RELU2) take no bf16 or MXFP8 weights' inputs, but 8-bit ones, whose passes the 8-bit pass
// kernel computes, or the MXFP8 one (RowNeeds::moe_mxfp4_q8_passes, moe_mxfp4_mxfp8_passes): not this.
bool mxfp4_pass_moe(const flyx_model_desc& desc, const flyx_moe_block& f, bool packed_blocks);
// The weights that take bf16 or MXFP8 inputs (FLYX_ACT_BF16, FLYX_ACT_MXFP8, _MXFP8_Q8): the experts of MXFP4 pass
// experts' MoE blocks alone (mxfp4_pass_moe: kept packed), which the bf16 tensor-core kernels (moe_mxfp4_bf16.cu) and
// the block-scaled ones (moe_mxfp4_mxfp8.cu, sm_120) take; refused here otherwise rather than computed another way.
bool mxfp4_inputs(const flyx_model_desc& desc, bool packed_blocks, std::string* err);

// Whether DFlash2 / DSpine's stacked context K/V cache supports a scaled format (FP8 or NVFP4):
// block_layer runs attention_split with rows <= FLYX_MAX_ROWS (never attention_flash);
// attention_rows_mma supports FP8 and NVFP4 at attention_rows_head_dim's head dims, G <= 8 * max_warps (64),
// causal/non-causal, and full-context or sliding-window rings (sink == 0, ring_pad == 0); when window == 0 and
// rows_mma is off (rows_attention=cores), k_attention_gqa covers kv_fp8_supported / kv_nvfp4_supported shapes.
inline bool dflash_kv_scaled_supported(const KernelOptions& opt, int nh, int nkv, int hd, int window,
                                       kv_storage::KvFormat fmt) {
  if (fmt == kv_storage::KvFormat::binary16 || opt.attention == kAttnPerHead) return false;
  if (nkv <= 0 || nh < nkv || nh % nkv != 0 || !attention_head_dim(hd)) return false;
  const bool rows_ok =
      opt.rows_mma && attention_rows_head_dim(hd) && (nh / nkv) <= 8 * kAttentionRowsDefault.max_warps;
  if (window > 0) return rows_ok;
  const bool gqa_ok =
      fmt == kv_storage::KvFormat::nvfp4 ? kv_nvfp4_supported(opt, nh, nkv, hd) : kv_fp8_supported(opt, nh, nkv, hd);
  return gqa_ok || rows_ok;
}

// The backend currently opens on the first CUDA-visible device. Pre-open probes and model work share this selection.
inline constexpr int kBackendDevice = 0;
// runtime/device_stats.cpp: NVML figures of the device probe() chose.
void remember_device(int device);
int device_stats(flyx_device_stats* out);
// The card as flyx_device_info names it (ABI 78): NVML's total memory (nvidia-smi's memory.total; 0 without NVML)
// and whether a display is active on it (nvmlDeviceGetDisplayActive, else nvmlDeviceGetDisplayMode; -1 unknown).
void card_of(uint64_t* mem_card, int32_t* display);
// The device's free and total memory, as the budget (memory()) and device_malloc read them.  On Windows NVML's free
// memory (nvidia-smi's): cudaMemGetInfo's there is the video memory manager's budget for the process, 0.65 GB or more
// below it once 5 of 8 GB are held, and 0 while 0.65 GB are free (device_stats.cpp).  false: no figure.
bool gpu_memory(size_t* free, size_t* total);
// NVML's figures of the device's memory, as gpu_memory reads them on Windows (v2: nvmlDeviceGetMemoryInfo_v2, with
// what the driver reserves of the device; v1: nvmlDeviceGetMemoryInfo), and what gpu_memory makes of them from
// cudaMemGetInfo's *free and *total: NVML's free memory, and with v2 the total programs share, NVML's total less the
// reserved memory, which is in neither the used memory nvidia-smi shows nor the free and which no program can
// allocate.  Figures that do not add up leave cudaMemGetInfo's.
struct NvmlFigures {
  bool v1 = false, v2 = false;
  uint64_t total = 0, reserved = 0, free = 0;
};
void memory_of(const NvmlFigures& n, size_t* free, size_t* total);
uint64_t wddm_budget_reserve(uint64_t free, uint64_t budget, uint64_t used, uint64_t allocator_floor);
uint64_t wddm_budget_reserve(uint64_t free, uint64_t allocator_floor);
// What this process holds of that device as the system counts it (flyx_memory_info.process): the models, their
// sequences, and the CUDA context with its kernels' modules.  0 where the system does not tell a process's share.
size_t gpu_process_memory();
// Remaining page-locked host memory room on Windows (the smaller of WDDM's non-local budget less usage and reserve,
// and the machine's reachable commit room less the same reserve); UINT64_MAX where neither caps it.
uint64_t host_pinned_budget();
// The page-locked host bytes a load may pin: pinned_host_mb where given, else host_pinned_budget() (runtime/state.cpp).
uint64_t query_pinned_budget(const BackendOptions& options);
// That budget's arithmetic (interfaces::pinned_left, which the model library's fit counts too): the non-local
// segment's budget less the process's usage and a reserve of max(512 MiB, budget / 16).  The budget is Windows' lend to the process (about half the RAM), not the RAM free: 15.92 GB on a 32 GB
// machine with 4.16 GB available (RTX 5070 Ti, Windows 11 26300, driver 610.88), so the engine's host room
// (os::system_memory's available memory) is what bounds what a load pins there.
uint64_t pinned_left(uint64_t budget, uint64_t usage);
// flyx_backend_api::host_pinned (ABI 83): the process's usage of that segment and the most it may hold (the budget less
// the reserve, and within the machine's reachable commit room less the same reserve), from one reading; *cap 0 where
// nothing caps it.
int host_pinned(uint64_t* usage, uint64_t* cap);
// The pinned ceiling a model's paged host pool and transfer buffers share: what they hold plus host_pinned's room less a
// 256 MiB margin, within the ceiling an OS refusal showed (PagedRuntime::observed_pinned_ceiling); SIZE_MAX where
// nothing caps it.  Each publish takes it (PagedRuntime::set_pinned_ceiling).
size_t compute_live_pinned_ceiling(const flyx_bmodel* m);
// Machine-wide reachable commit room (Windows: current headroom plus reachable page-file growth; UINT64_MAX elsewhere).
uint64_t commit_room();
// Testing: the machine's remaining commit as commit_room reads it, in place of the system's figure (0: the system's).
void commit_room_for_test(uint64_t bytes);
// Controls whether a page-file/volume query fallback logs a -v diagnostic line to stderr.
void set_commit_room_verbose(bool verbose);
// CUDA VMM allocation granularity (typically 2 MiB; fallback 2 MiB if VMM is unavailable).
size_t vmm_granularity();
size_t vmm_piece_bytes();
// Windows: device memory device_malloc keeps free.  Past what its video memory manager keeps free, which grows with
// the allocation's size (device_stats.cpp: 70 MiB for pieces of 2 MiB, 130 for 8 MiB, 250 for 32 MiB, up to 630 MiB for
// 256 MiB to 1 GiB), allocations land in host memory.  kPagedFloor for one allocation of any size, allocation_floor
// for one of `bytes`; kPiecesFloor for memory mapped from pieces of kPieceBytes at most (device_pieces: a session's
// arena, the K/V's device parts, the prefill and staging pools), which the driver places as it does allocations that
// small.
constexpr size_t kPagedFloor = 768ull << 20;
constexpr size_t kPieceBytes = 8ull << 20;
constexpr size_t kPiecesFloor = 256ull << 20;
constexpr size_t allocation_floor(size_t bytes) {
  return bytes < (kPagedFloor - kPiecesFloor) / 2 ? kPiecesFloor + 2 * bytes : kPagedFloor;
}
std::string describe(const BackendOptions& o);

// ---- weights ---------------------------------------------------------------------------------
uint16_t float_to_bf16(float f);
// y (+)= x W^T (+ bias: N values, or null) for a weight in either format; gemm_presplit: x is in the launch's scratch
// already.  The bias is add_bias's add onto y after the GEMM (where a kernel adds it in its epilogue, the same add).
void gemm(const float* x, int ldx, const Lin& W, int N, int K, float* y, int ldy, int rows, bool accumulate,
          const Launch& L, const float* bias = nullptr);
void gemm_presplit(const Lin& W, int N, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                   const float* bias = nullptr);
// Whether gemm reads a round's 1..16 rows of x as three bf16 parts, which a producer may then write itself.
bool gemm_reads_split(const float* x, int ldx, const Lin& W, int K, const Launch& L);
// A fused MLP's round (1..16 rows, option round_glu) with NVFP4 weights on both sides: the GLU act(gate(x)) up(x) in
// the gate|up GEMM's epilogue, x the rows (H apart; null: the launch's scratch, a fused producer's), its bf16 rows in
// proj (which would hold the gate|up rows, ld_proj >= 2 I apart): the scratch the down GEMM reads them from.  The bits
// of gemm (or gemm_presplit) and swiglu_split, a launch and the float32 rows fewer.
bool nvfp4_glu_takes(const Lin& w_gu, const Lin& w_down, const float* x, int H, int I, const float* proj, int ld_proj,
                     int rows, const Launch& L);
Scratch nvfp4_glu(const Lin& w_gu, const float* x, int H, int I, float* proj, int rows, int act, bool exact,
                  const Launch& L);
// A fused MLP's pass (more than 16 rows) on block weights that take 8-bit inputs on both sides, where the gate|up
// GEMM goes to gemm_q8_0_pass's tiles or decode-once's: the GLU in that GEMM's epilogue (gemm_blocks_pass_glu), which
// writes the activated rows in 8 bits where the down GEMM reads a pass's, in the launch's scratch, and no float32
// gate|up rows: the bits of gemm_presplit and swiglu_split.  The GEMM reads its own input while it writes those, so the
// norm's 8-bit rows go into proj instead (free then; pass_rows_at: the scratch as the norm's launch and the GEMM's
// reads see it, `in` below), which a caller whose rows are staged already cannot do.
bool mlp_pass_glu_takes(const Lin& w_gu, const Lin& w_down, int H, int I, const float* proj, int ld_proj, int rows,
                        bool exact, const Launch& L);
void mlp_pass_glu(const Lin& w_gu, int H, int I, int rows, int act, const Launch& in, const Launch& L);
// A round's projections on packed weights of one type whose inputs, in 8 bits, are in the launch's scratch already,
// one input after the other (gemm_blocks_round_group): each run the bits of gemm_presplit on its input's rows.
void gemm_group(const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L, bool asked = false);
// A sparse MoE's router logits y = x W^T where gemm reads W's exact float32 values (a round's rows, a pass of 16 or
// fewer) and the router has more than 128 outputs: gemm's bits from a launch that asks for the weights ahead of the
// rows (router_f32).  False where gemm reads W otherwise and for 128 outputs or fewer (linear_f32's kernel of eight
// warps an output, whose order of sums is not router_f32's): nothing is launched.
bool gemm_router(const float* x, int ldx, const Lin& W, int N, int K, float* y, int ldy, int rows, const Launch& L);
// Whether gemm_router launches router_f32 for these arguments (which reads x's float32 rows and nothing L.scratch
// holds).
bool gemm_router_takes(const Lin& W, int N, int rows, const Launch& L);
// A prefill MLP (rows > 16): gate|up with the GLU, act(g) u, in the GEMM's epilogue (the
// scratch's bf16 rows in, its glu rows out), then a GEMM on those rows.
void gemm_glu_presplit(const Lin& W, int I, int K, int rows, const Launch& L);
void gemm_on_glu(const Lin& W, int N, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L);

// Buffers sized by the rows of a pass.  Each session has its own for rounds
// (FLYX_MAX_ROWS rows); the model has one set for prefill chunks, shared by
// all sessions (one pass runs at a time), so a large chunk costs memory once.
struct RowBufs {
  int *tokens = nullptr, *choice = nullptr;
  int* mcand = nullptr;  // a batched MTP step's kMtpCands candidates a row, and their logits (mtp_choose)
  float* mval = nullptr;
  float *x = nullptr, *h = nullptr, *proj = nullptr, *act = nullptr, *gdn_o = nullptr, *qbuf = nullptr,
        *part = nullptr, *attn_state = nullptr, *split_state = nullptr, *feats = nullptr, *tap_stage = nullptr,
        *cx = nullptr, *ckv = nullptr, *mcat = nullptr, *mx = nullptr, *mhn = nullptr;
  // A multimodal pass's inputs where the model has a vision encoder (carve_prefill; null in a session's own rows and
  // in a model without one): the embedding rows, their row indices and the rows' 3-D positions (the pass's and its
  // MTP step's three each), for every row of the whole pass (never a sub-pass's), in the row buffers a pass borrows.
  float* in_embeds = nullptr;
  int32_t *in_embed_rows = nullptr, *in_pos3d = nullptr;
  // A plan's own buffers (LayerMajor::pass_rings): the pass rings (window_ring.h pass_ring_layout) of passes of
  // pass_ring_rows rows at once, which a sliding-window cache's wider passes write and read through
  // (window_pass_ring); null in the shared prefill buffers and a session's own rows, whose passes the rings take.
  uint8_t* pass_rings = nullptr;
  int pass_ring_rows = 0;
  float* lora = nullptr;  // the target's adapters' first products (RowNeeds::lora a row; none without adapters)
  float* lora_part = nullptr;  // their slices' sums (lora_down_rows; RowNeeds::lora_part a row, kLoraEarlyRows rows)
  float* pli = nullptr;  // the pass's per-layer inputs (RowNeeds::per_layer a row; Gemma 4's E2B / E4B)
  int* lora_ids = nullptr;  // a sparse MoE's routes as expert ids, before moe_place_ids makes them slots (its adapters')
  // Inkling-2 pass-local scratch (null for models without RelAttnBlock / MoeBlock).
  float *ple_embed = nullptr, *ple_input = nullptr;
  int* ple_ids = nullptr;
  float* index_proj = nullptr;
  // A prompt pass's selections, QSA's or a DSA indexer's, all its rows' (RowNeeds::index_keep groups a row; a round's
  // are the session's: flyx_seq::index_selected).
  int* index_selected = nullptr;
  float *hc_wide = nullptr, *hc_norm = nullptr, *hc_inject = nullptr;
  float *res_bank = nullptr, *prelude_cur = nullptr, *prelude_blocks = nullptr;
  float *loop_bank = nullptr, *loop_bank_out = nullptr, *loop_msg = nullptr;
  float* attn_in = nullptr;
  float *ctrl_cat = nullptr, *ctrl_gate = nullptr, *ctrl_gf = nullptr;
  float* ctrl_scratch = nullptr;  // loop_control's (rounds, and passes of FLYX_MAX_ROWS rows or fewer)
  float *rel_q = nullptr, *rel_btab = nullptr, *sink = nullptr, *kv_conv = nullptr, *kv_dyn = nullptr;
  float *post_raw = nullptr, *post_out = nullptr;
  float* pending_post_conv_weights = nullptr;
  int* moe_idx = nullptr;
  int gather_rows = -1;
  int gather_id_rows = 0;
  size_t part_floats = 0;       // round attention partials deferred to build_seq's transient scratch pool
  size_t part_cap_floats = 0;   // prefill attention partials capacity in floats carved into `part`
  size_t gather_buf_bytes = 0;  // paged_gather_bytes(m, pairs) deferred to build_seq's transient scratch pool
  // paged_pass_gather_bytes as a sizing decided it (-1: not yet): build_sequence carries the dry run's to the live one
  int64_t pass_ring_bytes = -1;
  // A prompt pass on the bound decode layout (bound_pass_rows): the widest such pass, as the layout asked it and the
  // dry run clamped it (build_sequence carries it), and its workspace, which PagedPassScope carves in place of the
  // pool's (the pass's row buffers: flyx_seq::bound_bufs).
  int bound_pass_rows = 0;
  uint8_t* bound_ws = nullptr;
  size_t bound_ws_bytes = 0;
  uint8_t* gathered = nullptr;  // paged_gather_bytes(m, pairs): the selected experts' copies, a projection at a time,
                                // or a separately stored layer's gate's and up's together (one fused launch)
  int* gather_ids = nullptr;
  int* gather_slot = nullptr;   // gather_plan's copy a pair makes
  // The hybrid cold experts (rounds): the sequence's mailbox (mapped host memory), its visits' record, and the GPU's
  // gate|up ids without the CPU's pairs.
  HybridMailbox* hybrid_box = nullptr;
  HybridVisit* hybrid_visit = nullptr;
  int* hybrid_ids = nullptr;
  float* moe_guess = nullptr;  // rounds: the experts' scores moe_prefetch guesses from (n_experts floats), then
                              // the rows' mixed residual, the first of which moe_guess_scores reads (hidden floats
                              // a row, up to FLYX_MAX_ROWS rows)
  // moe_act: float32 activations or staged inputs for down (bf16, Q8 or MXFP8). A pass reserves the space
  // op_sizing::moe_activation_bytes gives them, including the float32 tail of a staged pass.
  // moe_gu: the pairs' raw gate|up rows, then the experts' output rows (MoeScratch::down_buf); moe_gu_floats its size
  // (op_sizing::moe_pair_floats), against which moe_layer checks what it is about to write
  float *moe_w = nullptr, *moe_gu = nullptr, *moe_act = nullptr;
  size_t moe_gu_floats = 0;
  // A round's shared expert's gate|up rows where it runs beside the router, whose logits are in proj
  // (BackendOptions::side_ahead; RowNeeds::shared_proj floats a row, FLYX_MAX_ROWS rows at most)
  float* shared_proj = nullptr;
  MoeScratch moe_sc{};  // the expert GEMMs' staged inputs, their grouping and the down projection's slots
  GdnBufs pre{};  // GDN prefill scratch (prefill set only)
  Scratch scratch{};  // the GEMM inputs the kernels stage
  // NemoChonk's blocks', null (none carved) in a model without the blocks that use them.
  // side: the pass's side rows [rows][hidden] (RowNeeds::side; carved by alloc_rows), an HC READ's second read
  // (has_side) or an MTP's side norm (a session's own rows: its drafting rows'), which an MoE with routed_from_side
  // reads later in the same layer visit. Shared across nodes of a step and reused by the next layer-major sub-pass;
  // never op workspace, never saved, rewound or paged.
  float* side = nullptr;
  // latent_in, latent_out: a latent MoE's latent_down rows and routed sum [rows][latent] (RowNeeds::latent).
  float *latent_in = nullptr, *latent_out = nullptr;
  // gdp_pseudo, gdp_out: a gated delta product's prefill on gdn_chunk's pseudo-rows (RowNeeds::gdp; prefill set only):
  // their GDN set (rows_cap >= 3 Rg, slot_stride 0) and outputs. gdp_chunk writes [R][nv dv] to gdn_o. On the
  // spread set gdn_chunk writes [3 R][nv dv] after the pseudo set in slot a.
  GdnBufs gdp_pseudo{};
  float* gdp_out = nullptr;
};

// RowBufs::lora_part: the slices' sums of lora_down_rows (an adapter's first product) for up to these rows, which it
// may split over K (more rows: each block every slice, the same bits).
constexpr int kLoraEarlyRows = flyx::interfaces::op_sizing::kLoraEarlyRows;
// Widths of the row buffers (floats per row), from the blocks (runtime/state.cpp).
struct RowNeeds {
  int proj = 0, act = 0, gdn_o = 0, q = 0;  // projections, activations, GDN output, attention queries
  int attn_state = 0;                       // prefill windowed flash attention softmax state (floats per row)
  int split_state = 0;                      // prefill windowed split attention warp state (floats per row, <= 16 rows)
  int lora = 0;                             // the target's adapters' first products: q|k|v's (3 rank), gate|up's
  int lora_part = 0;                        // their slices' sums a row, the most of any linear (lora_down_rows)
  bool lora_moe = false;                    // a sparse MoE's routed experts with adapters (RowBufs::lora_ids)
  int feats = 0, cx = 0, ckv = 0;           // DFlash2/DSpark context: tapped features, fc output, K/V projections
  int per_layer = 0;                        // per-layer inputs: layers x dim floats (Gemma 4's E2B / E4B)
  bool mtp = false;                         // MTP context rows (2 x hidden, hidden, hidden)
  bool glu = false;                         // non-packed MLP weights (prefill gemm_glu_staged)
  int k_max = 0;                            // largest GEMM K: the scratch staging GEMM inputs is sized by it
  bool target_glu = false;                  // glu from target blocks only (prefill dispatch cap, Gate 4)
  int target_k_max = 0;                     // k_max from target blocks only (prefill dispatch cap, Gate 4)
  bool q8 = false;  // weights with inputs in 8 bits: a prefill scratch holds their GEMMs' runs of K side by side
  size_t round_q8 = 0;  // the 8-bit values a round's group launch stages at most (RelAttnBlock::in_group: its three
                        // inputs of FLYX_MAX_ROWS rows; a skeleton open asks it for every relative attention block,
                        // row_needs), which a round set's scratch holds (scratch_bytes)
  // The bytes a block drafter's head pick keeps its rows' candidate pools in, in the same staging (FLYX_MAX_ROWS of
  // kSelectPoolRowBytes): its rows' scans spread over the GPU (draft_select_cands' partitioned selector)
  size_t select_q8 = 0;
  bool gdn_out_blocks = false;  // a gated delta net's output projection in GGML blocks, which a round asks of L2
                                // ahead (gdn_layer; KernelOptions::gdn_ahead_blocks)
  bool mixer_in_blocks = false;  // a gated delta net or attention block's input projection in GGML blocks, which a
                                 // round asks of L2 ahead after a MoE block (before_node;
                                 // KernelOptions::mixer_ahead_blocks)
  int ple_embed = 0, ple_input = 0, ple_heads = 0;
  int hc_streams = 0, index_proj = 0, index_group = 0, index_keep = 0;
  int max_bank = 0, max_loop_rank = 0;      // Inkling-2 AttnRes bank depth & loop gate rank
  int rel_q = 0, max_rel_nh = 0, max_rel_extent = 0, sink = 0, kv_dim = 0, kv_dyn = 0;
  size_t pending_post_conv_weights = 0;
  int moe_experts = 0, moe_topk = 0, moe_inter = 0;
  flyx::interfaces::op_sizing::MoePairWidths moe_pair{};  // what a routed pair writes to RowBufs::moe_gu
  // The options make passes on gateless MXFP4 experts write raw up rows (gateless_passes_stage_up), wider than the
  // models' sizing quotes, which counts those the formats alone make
  bool moe_raw_up = false;
  int shared_proj = 0;  // a shared expert's gate|up rows beside the router (RowBufs::shared_proj; side_ahead)
  // The sliding-window caches a pass ring takes (window_pass_ring_caches), in the state table's order.
  std::vector<PassRingCache> pass_rings;
  bool moe_nvfp4 = false;                   // NVFP4 expert planes: a prefill scratch holds their FP4 inputs
  size_t moe_mmq_inputs = 0;  // largest staged input per prompt token among eligible expert projections
  // every MoE block's experts MXFP4 pass experts (mxfp4_pass_moe: gpt-oss's): a pass's rows through the experts at
  // once, on the MXFP4 pass kernels
  bool moe_mxfp4 = false;
  // MoE blocks whose passes' MXFP4 experts with 8-bit inputs take moe_mxfp4_q8_pass (MoeScratch::mxfp4_passes):
  // moe_mxfp4's, or gateless experts (FLYX_MOE_RELU2) where no gated block has MXFP4 ones.  Gateless passes keep the
  // workspace and the slices of any GGML blocks' (the kernel gives a row the same bits in any slice).
  bool moe_mxfp4_q8_passes = false;
  // ... those of a model whose MXFP4 experts are gateless blocks' up and down alike, with MXFP8 inputs in place of
  // 8-bit ones (options moe_pass_mxfp8 and moe_mmq; MoeScratch::mxfp8_passes)
  bool moe_mxfp4_mxfp8_passes = false;
  bool moe_bf16 = false;   // MXFP4 experts with bf16 inputs (FLYX_ACT_BF16): the MoE stage holds their rows in bf16
  // no MoE block with an NVFP4 expert (Gemma 4's GGML blocks or bf16 experts): a pass's rows through the experts at
  // once there too (moe_stage_chunk_rows)
  bool moe_pass = false;
  // every projection of the target NVFP4: its 1..16-row GEMMs read their inputs' high plane alone (a round set's planes
  // gemm_tuning_nvfp4_planes_at into its scratch: lay_out), its 17..64-row ones the weights once (wide=auto)
  bool fp4 = false;
  // any linear layer (target or drafter) NVFP4: a round set's scratch reserves the split TMA GEMM's partial sums
  // (Scratch::fp4_parts = gemm_tuning_nvfp4_split_floats(tuning)) so split = 1 rules dispatch on hybrid, MoE, and
  // GGML targets with NVFP4 drafters as well as pure NVFP4 stacks
  bool fp4_lin = false;
  // an MoE block's shared expert uses NVFP4 weights: shared_gu/shared_down can run on the main stream while
  // gather_side copies into own.gathered, so fp4_parts must not share the transient pool with own.gathered
  bool moe_shared_fp4 = false;
  bool dspark = false;
  // Where q8's 8-bit staging comes from, for the prefill workspace floor (prefill_workspace_minimum): a target
  // block's linears or expert banks (q8_target: what the file's own activations, and so a model's generic sizing,
  // declare), and a drafter's own blocks (q8_drafter: draft_weights=q8, auto beside GGML blocks, or packed blocks
  // kept as stored, which the target's activations say nothing of).
  bool q8_target = false, q8_drafter = false;
  // 8-bit staging the load made that a model's generic sizing does not see: hyper-connection projections made Q8_0
  // (hc_quant), or a drafter's 8-bit inputs beside a target without any.  Settled once at load (row_needs).
  bool load_q8 = false;
  // The fewest rows at which decode-once weight staging (decode_once_stage_need) steps into the prefill scratch:
  // the least gemm_blocks_decode_once_min_rows of any candidate matrix under the tuning table; INT_MAX where none
  // (no rule for this GPU, tuning=defaults, or no matrix of a decode-once block type).  Settled once at load.
  int decode_once_from = INT_MAX;
  // NemoChonk's blocks', false and 0 in a model without the blocks that use them: RowBufs::side (an HC READ with
  // has_side, or an MTP with has_side), RowBufs::latent_in and latent_out (the widest latent MoE's latent), and
  // RowBufs::gdp_pseudo and gdp_out (a GDN state with updates > 1).
  bool side = false;
  int latent = 0;
  bool gdp = false;
};

// Where the weight load's time went: GGML blocks read from the file and laid out on the host, and copied to the device.
struct LoadTimes {
  double pack_s = 0, copy_s = 0;
  double read_s = 0;  // waits for the core's reads of the file (flyx_file_reads), apart from pack_s
  uint64_t file_bytes = 0;
};

// ---- what a round graph takes of the device's memory (runtime/graphs.cpp) -------------------------------------------
// The driver keeps every node's launch and every graph's own in pieces of 2 MiB that the process's graphs share, and
// keeps the pieces once the graphs are destroyed, for its next graphs.  What an instantiated graph takes at most, by
// what it holds (`cuda_bench graphs` measures each kind of node; RTX 5060 Ti, driver 610.88; a node's figure there has
// the graph's own 96 KiB in it): a kernel node GraphPrices::kernel (chains of 100, 400 and 1000: 3.5, 3.3 and 2.7 KiB a
// node; launched with programmatic dependent launch the same) while its parameters take kGraphParamBytes at most, and
// kGraphParamCost times each byte past them (4 KB of parameters: 11.5 KiB a node); a copy node between device buffers
// GraphPrices::copy (100 of them: 5.8 KiB a node), one to or from host memory nothing (100 to or from pinned or
// host-mapped memory take no more than the graph's own 96 KiB, as do 100 memsets); a memset node kGraphSetBytes; any
// other kGraphOtherBytes, and the graphs it holds (a conditional node's bodies;
// a child graph) each a graph of its own, its nodes priced the same way (a conditional node with a body of 1, 100 and
// 400 kernels: 192, 256 and 1440 KiB a graph, 96 and 128 KiB more than a chain of 1 and 400); the graph itself
// kGraphBytes (96 KiB for a graph of one node); and its branches past a node's first (a side stream's forks), the
// first kGraphForkBytes and each other kGraphForkMoreBytes (chains of 200 and 400 kernels with 1, 10 and 50 forks to
// a second stream of one kernel each: 102, 113 to 164 and 154 to 256 KiB a graph past its kernels; RTX 5090, driver
// 615).
constexpr size_t kGraphParamBytes = 1024, kGraphParamCost = 3;
constexpr size_t kGraphSetBytes = 1 << 10, kGraphOtherBytes = 16 << 10;
constexpr size_t kGraphBytes = 128 << 10, kGraphForkBytes = 128 << 10, kGraphForkMoreBytes = 6 << 10;
// A kernel node's and a device-to-device copy node's are the driver's for the GPU's architecture, three times apart
// between sm_8x and every architecture from sm_90 (`cuda_bench graphs`, KiB a node in chains of 100, 400 and 1000
// kernels; of 100 copies):
//   sm_120  RTX 5060 Ti and RTX 5070 Ti, driver 610.88, Windows:  3.5, 3.3, 2.7;  5.8 a copy
//   sm_120  RTX PRO 6000 Server, driver 620.70, Linux:            3.5, 3.3, 2.7;  5.8 a copy
//   sm_100  B200; sm_103 B300, driver 620.70, Linux:              3.5, 3.3, 2.7;  5.8 a copy
//   sm_90   H100 SXM and H200, driver 620.70, Linux:              3.2, 3.3, 2.7;  5.8 a copy
//   sm_89   L4 and L40S; sm_86 A10; sm_80 A100, driver 620.70:    9.0, 10.7, 8.5;  21.8 a copy
//   sm_86   RTX 3090, driver 615.71, Linux:                       9.0, 10.7, 8.5 (11.0 in chains of 200, and the
//           same with 4 KB of parameters);  21.8 a copy
// The other kinds and the graph's own are the same on all.  Priced at sm_120's, an RTX 3090's and an RTX 4090's
// (sm_89) sessions took more of the device than the rooms they leased (the memory tests: 340 MiB in rooms of 225);
// priced at sm_8x's, an H100's, H200's, B200's and B300's rooms were four times what their graphs took (the memory
// tests: 451 MiB counted, 104 taken).  So sm_90 and newer have the smaller prices and sm_8x the larger ones.
struct GraphPrices {
  size_t kernel = 0, copy = 0;
};
constexpr GraphPrices graph_prices(int cc) {  // cc: the device's compute capability, major * 10 + minor
  return cc >= 90 ? GraphPrices{3584, 7 << 10} : GraphPrices{11776, 22 << 10};
}
// A graph's nodes by kind (a conditional node's bodies' among them), its largest kernel parameters, and what it takes
// at most (graph_size).
struct GraphSize {
  size_t kernels = 0, copies = 0, sets = 0, others = 0, params_most = 0, bytes = 0;
  size_t host_copies = 0;     // of its copies, those to or from host memory (priced at nothing)
  size_t forks = 0;           // branches past a node's first (a side stream's: regions' SideStream)
  size_t params_unknown = 0;  // kernels whose parameters the driver did not say (priced at kGraphParamBytes)
  size_t bodies = 0;          // graphs its nodes hold (a conditional node's bodies), each priced as a graph
  size_t bodies_unknown = 0;  // conditional nodes whose bodies the driver did not give (priced as the node alone)
  size_t extra_graph_segs = 0;  // segmented round graphs: graphed segments past the first (0 for whole-round)
  size_t extra_fork_segs = 0;   // segmented round graphs: forked graphed segments past the first (0 for whole-round)
};
// A session's room holds a graph of every round plan lowered (graph_keep: an adaptive plan's conditional graph only
// where the session's rounds may stop on the device, and once it is counted never both it and its drafter's plans of
// fixed widths up to its own; two of each where the CPU workers may run cold experts' whole pairs): what a round of
// it takes whose head chooses either way (a narrow round's graph may hold its request's way alone: Pass::choose) on a
// session whose K/V are all on the GPU and read exactly (its first graph, the load's, or one
// captured on a session of kGraphCountCtx tokens; replaced by its next capture once a decode publish changes a paged
// gather flag, PlanGraph::gather_flips), and what the session's other rounds of it take more, in kernel and copy
// nodes (measured on the tiny test model's rounds, -v):
//   kGraphHeadNodes      a plan counted at another head's graph than the one a round runs (heads differ by a few
//                        kernels: a narrow round's choice of one way, 2 or 5; a penalty, 1; relaxed acceptance's
//                        statistics, 1);
//   kMtpWindowNodes      an MTP draft step where the context holds more than 8 MTP windows (the window's gather: +3);
//   kTierNodes           a cache in tiers (its stagings: +2);
//   kStrataNodes         a low-bit copy the session's rounds read (+3; +6 with the copies in host memory or about
//                        auto's switch; +10 with both: 12, a fifth more); a copy in host memory read a chunk at a time
//                        through the copy ring, past its first chunk 2 kernels a chunk (another scan, another copy of
//                        the positions written since its DMA), a stage kernel a chunk without DMA (stage_dma=0), and,
//                        staged ahead, 2 branches a chunk between the stage stream and the attention's (the graph's
//                        first kGraphForkBytes, each other kGraphForkMoreBytes); its DMA's copies, from host memory,
//                        nothing (graph_size prices no copy to or from host memory).
// Beside these, where the session's gather rows take the plan's rounds (any for a plan of one row, more than one for
// a wider plan), 10 kernels and 3 branches for each paged MoE block that may gather cold experts (not all resident,
// no bias, no adapter) and does not in the plan's counted graph (PlanGraph::gathered_at_count): a decode publish may
// turn its gather on before the plan is counted again.
// And a share of a batch graph (graph_keep: what the session's graphs may hold), and a kGraphPoolPart-th of that more,
// which they may not hold, for the driver's pool (graph_room: what seq_bytes counts): it keeps what the graphs a
// session gave up held and gives that to later graphs only where they fit.  In the memory tests, where sessions give up
// graphs for others again and again, the device lost 0.72-0.77 (K/V on the GPU) to 0.96-0.99 (K/V and copies in host
// memory) of what their graphs held at these prices: the part leaves room for a driver that takes a quarter more.
constexpr int kGraphCountCtx = 64;
constexpr size_t kGraphHeadNodes = 8, kMtpWindowNodes = 3, kTierNodes = 2, kStrataNodes = 12;
constexpr size_t kGraphPoolPart = 4;
struct PlanGraph {
  size_t bytes = 0;               // its counted graph's (graph_size); 0 where its round's capture failed
  size_t gathered_at_count = 0;   // paged MoE blocks gathering for this plan when bytes was counted
  size_t cached_at_count = 0;     // MoE block launches that ran the expert cache when bytes was counted
  size_t split_at_count = 0;      // ... and that split its misses with the CPU
  size_t side_at_count = 0;       // ... and could fork the split products at the side read
  size_t extra_segs_at_count = 0;       // extra graphed segments already priced inside bytes (0 if whole-round)
  size_t extra_fork_segs_at_count = 0;  // extra forked graphed segments already priced inside bytes
  size_t forks_at_count = 0;            // total forks (GraphSize::forks) when bytes was counted
  int mtp_steps = 0;              // its MTP draft steps
  bool counted = false;
  // bytes are a session's round whose head chose one way (Pass::choose): its room until seq_size counts the round
  // that chooses either way (count_round_graphs), so that no count depends on which way a session's first round chose
  bool one_way = false;
  uint64_t gather_flips = 0;  // flyx_bmodel::gather_flips read ahead of bytes' capture; behind it, counted again
  int target = 0;         // its target's class among the model's round plans (batch_rounds.cpp target_class); 0: none
  uint64_t rounds = 0;    // the rounds sessions ran of it, each alone (plan_ran)
};
// A graph the session launched in its last kGraphRecent rounds stays when another needs room (make_room: unless no
// round launches it again): that round runs without a graph instead, and the session tries no other capture for
// kGraphRecent rounds (rounds of kinds that alternate never take each other's place, round after round).
constexpr unsigned long long kGraphRecent = 8;

// Fixed-capacity graph cache key for a batch round (no heap allocation per launch).  A graph of a round's rows alone
// (launch_batch: a stack whose rows' pass launches nothing of a sequence's own) is kept by `rows`, the round's rows,
// and `target`, the class of the plans' target (batch_rounds.cpp target_class), with one entry: the lead sequence,
// whose buffers hold the rows.  Both are 0 in the key of a graph of the sequences' whole rounds, an entry for each
// sequence.
struct BatchKey {
  int n = 0;
  int rows = 0, target = 0;
  struct Entry {
    uintptr_t seq = 0;
    uintptr_t plan = 0;
    int flags = 0;
    bool operator!=(const Entry& o) const { return seq != o.seq || plan != o.plan || flags != o.flags; }
    bool operator<(const Entry& o) const {
      if (seq != o.seq) return seq < o.seq;
      if (plan != o.plan) return plan < o.plan;
      return flags < o.flags;
    }
  };
  Entry seqs[FLYX_MAX_ROWS]{};
  bool operator<(const BatchKey& o) const {
    if (n != o.n) return n < o.n;
    for (int i = 0; i < n; ++i)
      if (seqs[i] != o.seqs[i]) return seqs[i] < o.seqs[i];
    if (target != o.target) return target < o.target;
    return rows < o.rows;
  }
};

// Scratch buffers for batched DFlash2 drafting (2+ sequences sharing DFlash2 weight reads, up to FLYX_MAX_ROWS): the
// grouped block's layer buffers (a sequence's own: flyx_seq::drafter.block.dflash), its tokens and selector's inputs.
struct BatchDFlash : DFlashLayerScratch {
  int* dtok = nullptr;
  int* cand = nullptr;
  float *unary = nullptr, *hid = nullptr;
};

// A round's sequences that draft with DSpark together (regions/batch_rel.cpp; one group, in one launch of each
// kernel).  Their block rows, FLYX_MAX_ROWS of them (a round of several sequences' rows): the residual, the normed
// rows, the projections (ld_proj a row), the attention's and SwiGLU's rows (ld_act), the queries, the drafts' normed
// rows and the attention's partials.  FLYX_MAX_ROWS / 2 rows, a row a sequence (a drafting sequence has two block
// rows and more): its anchor and the anchor's embedding (the target's hidden width); the draft steps' state: its last
// token, its Markov state and vector (the Markov rank), its joint row (2 rank + 2 hidden) and that row's projection
// (3 rank), the Markov head's candidate scores (kDraftCandCap) and the Markov embedding's row (rank).
struct BatchDSpark : DSparkRows {
  float *part = nullptr, *emb = nullptr, *w1 = nullptr;
  int* tok = nullptr;
};

struct SharedStack;  // regions/layers.h

// A round's drafting by its stack's drafter for the sequences that draft with it together (regions/batch_rel.cpp
// rel_draft; run_batch returns it), for the model's report: those sequences.
struct DraftGroups {
  int seqs = 0;
};

// Rounds of several sequences (runtime/batch_rounds.cpp launch_batch, regions/batch.cpp): each sequence's
// rows after the one before it, at most FLYX_MAX_ROWS rows in all, borrowing the lead
// sequence's row/logits buffers on the batch stream (every participating sequence is synchronised on ready_ev /
// done).  Its graphs are kept by the sequences and plans they ran, each in its sequences' rooms for graphs: an equal
// share of what it takes in each one's graph_held; a graph of a round's rows alone (BatchKey::rows) by the lead
// sequence, the rows and the target, in the lead's room.
struct BatchRounds {
  // LRU cap on cached batch graphs (a graph of the rows alone keyed by a lead, a count of rows up to FLYX_MAX_ROWS
  // and a target; a whole round's by its sequences and plans).  The sequences' rooms bound what the graphs hold; the
  // cap only keeps their number finite, and a graph it drops costs a wait for the batch stream (drop_batch_graph).
  static constexpr size_t kMaxGraphs = 512;
  static constexpr uint32_t kGraphWarmHits = 8;   // capture only once a batch combo repeats (avoids capture stalls)
  // ... a graph of the rows alone at its key's second launch: its key is a lead and a count of rows, which come again
  // for as long as that sequence leads rounds, whichever sequences the rows are and however they divide them (the
  // sessions' widths change round by round: every count of rows the scheduler plans is such a key).
  static constexpr uint32_t kRowsGraphWarmHits = 2;
  static constexpr size_t kMaxHitEntries = 256;
  struct CachedGraph {
    cudaGraphExec_t exec = nullptr;
    uint64_t used = 0;   // `launched` at its last launch
    size_t share = 0;    // in each of its sequences' graph_held
    unsigned long long ran[FLYX_MAX_ROWS]{};  // each sequence's seq_no at its last launch (BatchKey::seqs' order)
    uint64_t restart_gen[FLYX_MAX_ROWS]{};    // each sequence's restart_gen at capture (BatchKey::seqs' order)
    uint64_t layout_gen = 0;                  // m->layout_gen at capture
    uint64_t gather_gen = 0;                  // m->opened_epoch at capture (paged weights or K/V relayout)
    uint64_t expert_base_epoch = 0;           // non-zero when a direct paged group loop baked host group bases
    DraftGroups drafted{};  // run_batch's of the round it holds (a graph of a whole round: its drafting too)
    std::vector<signed char> kernels{};  // a graph of rows alone: BatchRounds::seq_kernels of the round it was made of
  };
  // The model's stack of a shared round (regions/layers.h SharedStack), decided at open (shared_stack); null: the
  // rounds are run_batch's own row-by-row blocks from end to end, where the model has nothing only a stack runs.
  const SharedStack* stack = nullptr;
  cudaStream_t st = nullptr;
  // The round's narrow GEMMs of a stack beside its wide ones (Launch::side).
  SideStream side{};
  BatchDFlash dflash{};     // allocated only when the model has a DFlashBlock with 2 * block <= FLYX_MAX_ROWS
  BatchDSpark dspark{};     // allocated only when the model has a DSparkBlock and its rounds the tables below
  // A stack of relative-position attention (regions/batch_rel.cpp): the round's tables on the device, seq_entries
  // RelSeq (FLYX_MAX_ROWS a ShortConv state, the most rows such a round takes: a row's sequence in that state's
  // launches), written for each round from one of kSeqSlots page-locked copies in turn; seq_ev: a slot's last upload
  // has run.  Null: none.
  static constexpr int kSeqSlots = 4;
  RelSeq *seq_dev = nullptr, *seq_host = nullptr;
  size_t seq_entries = 0;
  unsigned seq_slot = 0;
  cudaEvent_t seq_ev[kSeqSlots]{};
  // What picks the kernels of the round's attention launches, a value a relative attention block (seq_tables writes
  // them with the tables: rel_seqs_kernels; -1: sequences a launch does not take together).
  std::vector<signed char> seq_kernels;
  // A stack whose sequences launch abreast (SharedStack::abreast: regions/batch_hc.cpp): a stream a sequence past the
  // round's first, on which that sequence's launches on its own state run beside the other sequences' (forked from
  // the round's stream and joined back to it: seq_sides[0].fork, each one's join), made as rounds of more sequences
  // come (abreast).
  std::vector<SideStream> seq_sides;
  cudaEvent_t done = nullptr;  // the last batch round: the sequences' streams wait for it
  // The last batch round's lead sequence, whose logits hold the head's rows of all its sequences (read_logits).  Null:
  // none, freed, or it launched on its own since (leave_lead).
  flyx_seq* last_lead = nullptr;
  std::map<BatchKey, CachedGraph> graphs;
  std::map<BatchKey, uint32_t> hits;  // launches seen before graph capture
  bool graphs_ok = true;
  // batches of two sequences and more (verbose report); graphed: those launched from a graph; by_sequence: those
  // whose rows' pass launches a kernel on the sequences' own state a sequence at a time (SharedStack::one_launch
  // says no); draft_seqs: their sequences that the stack's drafter drafted for together, summed (DraftGroups)
  long launched = 0, captured = 0, rows = 0, sequences = 0, graphed = 0, by_sequence = 0;
  long draft_seqs = 0;
  std::mutex mu;
  // seq_sides idle, for seq_free, drain_model_weight_streams and enter_plan, which wait for streams before what
  // the streams' launches read is unmapped or given back: a round that fails between the fork and the round's wait
  // for the joins leaves launches on them that no stream waits for, and fail_exception's wait for the device may
  // have been refused (context_failed).  The caller holds mu, or the model's residency_mu exclusive: a round, which
  // makes these streams and captures on them (abreast), holds mu and residency_mu shared.
  void drain_seq_sides() const {
    for (const SideStream& s : seq_sides) CK(cudaStreamSynchronize(s.st));
  }
  ~BatchRounds() {
    for (auto& g : graphs) cudaGraphExecDestroy(g.second.exec);
    for (cudaEvent_t e : seq_ev)
      if (e) cudaEventDestroy(e);
    if (done) cudaEventDestroy(done);
    destroy_side(side);
    for (SideStream& s : seq_sides) destroy_side(s);
    if (st) cudaStreamDestroy(st);
  }
};

// Seconds since an arbitrary start, for the load's report.
inline double load_clock() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// fn(a, b) for the rows [a, b) of n, the rows split among up to 16 threads (this one among them): laying out a
// tensor's blocks at load is the CPU's work, and the threads' reads of the file keep the disk busy.
void parallel_rows(size_t n, const std::function<void(size_t, size_t)>& fn);

// Device memory as one address range mapped from pieces of kPieceBytes (the last one shorter), so Windows places it
// as it does allocations that small (kPiecesFloor); freed with the object.  alias: one piece of the granularity
// mapped at every offset, for a sequence that is only captured, never run (graphs.cpp count_round_graphs).
struct DevicePieces {
  unsigned long long va = 0;
  size_t bytes = 0;   // the range's, a multiple of the granularity
  size_t mapped = 0;  // of it mapped so far (what release unmaps)
  std::vector<unsigned long long> handles;
  bool granule_mappings = false;
  DevicePieces() = default;
  DevicePieces(const DevicePieces&) = delete;
  DevicePieces& operator=(const DevicePieces&) = delete;
  ~DevicePieces() { release(); }
  void release();  // runtime/tiers.cpp
};
// `bytes` of device memory in pieces (not zeroed), *out holding them; null where the driver maps no memory (VMM) or
// takes none of its operations, for the caller's device_malloc.  Throws OutOfDeviceMemory where they do not fit
// (device_room, pieces_floor) or the driver refuses a piece.  device_alias: the same range over one piece of physical
// memory.
void* device_pieces(size_t bytes, DevicePieces* out, const std::source_location& where = std::source_location::current());
void* device_alias(size_t bytes, DevicePieces* out, const std::source_location& where = std::source_location::current());
// Device memory a model's weights are carved from while it binds them (ModelAllocations::packing): one range of
// addresses as large as the device, reserved at the first carve and mapped in pieces as the carving reaches them, so
// each weight takes what it asks, 256-byte aligned.  cudaMalloc gives each allocation of 2 MiB or more whole 2 MiB
// pages: Qwen3.8-27B Q4_K_M at 58 of 64 layers took 0.47 GB past its 14.37 GB of weights that way (394 such
// allocations; RTX 5070 Ti, driver 595.112.07), NVFP4 Inkling-2-Mini at 104 experts 0.16 GB, which neither the load's
// estimate nor memory() counted.  Nothing carved is given back before the model closes: what a load releases or moves
// later (streamed layers' planes, the head's copies kept for speed) is allocated apart.
struct DeviceArena {
  DevicePieces pieces;  // the range reserved; mapped so far: pieces.mapped
  size_t used = 0;      // carved so far
  bool off = false;     // no pieces here (no VMM, or the driver refused them): every weight allocated alone
  // The next `bytes` of the range, mapping pieces as needed; null where the arena is off or the range is full (the
  // caller allocates the weight alone).  Throws OutOfDeviceMemory where a piece finds no room (device_room).
  void* carve(size_t bytes);  // runtime/tiers.cpp
};
// Testing (a copy refused, as WDDM refuses one while the machine's memory is short): the next flyx_seq::qsa_collect
// answers `error` (a cudaError_t) after its copies ran, once; 0 disarms.  cudaErrorMemoryAllocation and
// cudaErrorInvalidValue come from calls the runtime refuses, so its last error is what a real refusal leaves (CK clears
// out of memory; it keeps an invalid value).
void qsa_collect_fault_for_test(int error);
// Whether the device maps memory in pieces (VMM: its capability and the driver's functions), and the floor
// device_room keeps below memory made of them: kPiecesFloor for pieces of kPieceBytes at most, kPagedFloor where the
// granularity is larger or there is no VMM (one allocation instead).
bool vmm_supported();
size_t pieces_floor();
// Minimum VRAM reserve floor the backend requires for its device allocations (Windows WDDM: pieces_floor(); 0 elsewhere).
uint64_t device_reserve_floor();
// The copy ring (flyx_seq::copy_ring): the positions a chunk takes at most, a multiple of 32, for a copy read `chunks`
// of the scan's `splits` at a time at contexts of `cap` positions at most (the keys a chunk's splits read wherever a
// round graph runs: kCopyPlanReach, and whole tiles); all of a copy (strata_positions) where that is no more.  Their
// bytes for one cache's copy: its codes (whole 16s) and grids, K's and V's, each 256-byte aligned.
int copy_chunk_positions(int cap, int splits, int chunks);
size_t copy_chunk_span(const KvBuf& b, int positions);
// strata_copy_chunks=0 (auto): a copy at the full context in this many chunks where the ring is used.
constexpr int kCopyChunksAuto = 16;
// The device bytes a session's pool takes of its own (flyx_seq::pool_finish) for `need` bytes of copies on the device
// and the copy ring past them: they overlay the K/V stagings, idle while rounds read only the copies; only past them
// does the pool take more of its own.
size_t pool_owned(size_t need, size_t staging_bytes, size_t gran);
struct CopyRingTiming {
  double bytes_per_ms = 0;
  double extra_node_ms = 0;
  double overlap = 0;
};
// Graph DMA throughput, the time added by splitting into copy nodes, and the fraction of device work that the
// copy engine can overlap while a different buffer is in use. Zero throughput means the probe could not run.
CopyRingTiming copy_ring_timing(int chunks);

// strata_copy_chunks=0: whether a session's copies in host memory stream through the copy ring in chunks, not whole.
// The engine's placement (core/plan/budget.cpp, tiered) hosts the fewest copies that fit and then keeps as many K/V
// positions on the GPU as the room left holds, so the positions a layout keeps there (`positions_bytes` of device
// memory) never take what one more copy on the GPU would (`copy_bytes`) where the room decided the copies' count;
// past it the count was asked for (--kv-copy-gpu) and the ring would buy positions, not a copy.  Nor where they take
// what a ring of whole copies takes past one of chunks (`whole_more`): with those positions given back whole copies
// fit.  Below both the ring is what holds the copies the GPU keeps; else whole copies, whose DMA overlaps the layers
// between them rather than only the ring's worth.
bool copy_ring_buys(size_t positions_bytes, size_t whole_more, size_t copy_bytes, int hosted = 0,
                   int copies = 0, int chunks = 1, bool stage_ahead = false, CopyRingTiming timing = {});

// The window the rows of a ring of slots read (KvBuf::swa_ring): the state table's, or the one the load's options
// gave the cache (the MTP layer's, DSpark's Full layer's).
inline int ring_window(const KvBuf& b, const KvSpec& k) { return b.window > 0 ? b.window : k.window; }

// A layer-major prompt pass (a layer-by-layer prefill program; docs/design/numerics.md, class K): a pass of more rows than
// sub_rows runs every node of its plan over sub-passes of at most sub_rows rows in turn, each one a pass of its own
// rows at its own positions.  A layer's weights and an offloaded MoE visit's cold experts are then read once a pass,
// however many sub-passes it has.  A row buffer one node leaves to a later one (the residual, the AttnRes and loop
// banks at the depths the prefill program reaches, the loop messages, the drafter's taps, the tokens) holds every row
// of the pass, a slot of sub_rows rows a sub-pass, laid out as a pass buffer of sub_rows rows; every other row buffer
// holds sub_rows rows, which the sub-passes share.  Every sub-pass has more than 16 rows, so every row has the bits
// a pass of any length gives it (K).
struct LayerMajor {
  int sub_rows = 0;  // 0: a pass runs as one (no layer-major buffers)
  int slots = 0;     // the sub-passes of the widest pass
  int alignment = 1;  // internal cuts must preserve the recurrent kernel's absolute chunk grid
  // The AttnRes bank's, the prelude's and the loop bank's entries the prefill program keeps (layer_major_depths).
  int res_depth = 0, prelude_depth = 0, loop_depth = 0;
  bool depths = false;          // the depths were counted (a prefill plan was lowered)
  // The buffers hold pass rings (RowBufs::pass_rings): a plan's own (flyx_program::temporary or layer_by_layer), the
  // ones whose passes may run wider than a session's sliding-window rings take.
  bool pass_rings = false;
  DevParams* params = nullptr;  // a sub-pass's device parameters (P moved to its first row), `slots` of them
};
// A layer-major pass cuts on the recurrence grid and keeps both sides on the prefill arithmetic path.
inline int layer_major_subs(int64_t rows, int sub_rows) { return int((rows + sub_rows - 1) / sub_rows); }
std::vector<int> layer_major_boundaries(int rows, const LayerMajor& lm, int position);

}  // namespace flyx::cuda

namespace flyx::cuda {
namespace paged {
class PagedRuntime;
struct PagedRuntimeDeleter {
  void operator()(PagedRuntime* p) const noexcept;
};
struct PagedWeightsState;
struct PagedWeightsDeleter {
  void operator()(PagedWeightsState* p) const noexcept;
};
class SparseKvFetcher;
struct SparseKvFetcherDeleter {
  void operator()(SparseKvFetcher* p) const noexcept;
};
class PoolVmmBuf;
struct PoolVmmBufDeleter {
  void operator()(PoolVmmBuf* p) const noexcept;
};
}  // namespace paged
class VmmDemandBuf;
void ensure_seq_demand_buffers(flyx_seq* s, int64_t active_end, cudaStream_t stream);
bool would_shrink_seq_demand_buffers(const flyx_seq* s, int64_t active_pos);
bool shrink_seq_demand_buffers(flyx_seq* s, int64_t active_pos);

// Direct-to-slab bump allocator attached to flyx_bmodel during dry-run sizing (measure_only=true) or single-pass
// Disk->Final materialization (device=true for VRAM, device=false for Pinned/Pageable host slabs).
struct SlabSink {
  uint8_t* base = nullptr;
  size_t capacity = 0;
  size_t cursor = 0;
  bool device = false;
  bool measure_only = false;
  std::vector<size_t> pieces;  // where each weight carved begins
  void* carve(size_t bytes) {
    if (bytes == 0) return nullptr;
    const size_t aligned = (cursor + 255) & ~size_t(255);
    const size_t end = size_add(aligned, bytes);
    if (!measure_only && end > capacity) {
      throw std::out_of_range("SlabSink overflow: need " + std::to_string(end) + " > cap " +
                              std::to_string(capacity));
    }
    cursor = end;
    pieces.push_back(aligned);
    if (measure_only) {
      return reinterpret_cast<void*>(uintptr_t(0x10000) + aligned);
    }
    return base + aligned;
  }
};
struct SkeletonData;
struct SkeletonDataDeleter {
  void operator()(SkeletonData* p) const noexcept;
};
}  // namespace flyx::cuda

// Device and pinned allocations outlive all model-owned DMA streams and graph handles.
struct ModelAllocations {
  std::unordered_map<void*, size_t> allocs;  // each its own cudaMalloc
  // While `packing` (bind, for the weights it keeps for the model's life), alloc() carves from `arena`; the pieces
  // carved, by address, are freed with the arena when the model closes, never alone (release refuses them).
  bool packing = false;
  flyx::cuda::DeviceArena arena;
  std::unordered_map<void*, size_t> carved;
  std::vector<void*> host_allocs;
  size_t bytes = 0, host_bytes = 0;
  // Written by the model's own load and residency moves (one at a time: bind, or under the pages' lock), read at any
  // time (memory reports): atomic, never a torn or racing read.
  std::atomic<size_t> pinned_bytes{0};
  // Device bytes held by the model's paged VRAM PagePool (updated by PagePool's accounting callback).
  std::atomic<size_t> paged_dev_bytes{0};
  // Subset of paged_dev_bytes borrowed by live session-owned buffers (Strata scratch, SparseKvFetcher) that
  // stay live across plan publishes and must NOT be credited as free/reclaimable pool VRAM in memory().
  mutable std::atomic<size_t> paged_session_ext_dev_bytes{0};
  // Device bytes of the paged decode rounds' pageable expert stage (paged/pageable_stage.h): backed by DevicePool
  // when VMM is active; mirrored here for diagnostics.
  std::atomic<size_t> pageable_stage_bytes{0};
  // Backend's own counters for paged weight host slabs (updated by HostSlab::allocate/release).
  std::atomic<size_t> pinned_weight_bytes{0};
  std::atomic<size_t> pageable_weight_bytes{0};
  ~ModelAllocations() {
    for (const auto& entry : allocs) cudaFree(entry.first);
    for (void* p : host_allocs) cudaFreeHost(p);
  }
};

struct flyx_bmodel : ModelAllocations {
  // ABI 84: the core's reads of the model file (flyx_open_options::file_reads) while bind copies the weights, and
  // (ABI 114, flyx_resource_plan::file_reads) while a phase-2 set_resource_plan packs the experts open deferred; null
  // outside those two calls, and where the core gives none (the loader reads the mapping).
  const flyx_file_reads* file_reads = nullptr;
  int ple_placement = FLYX_PLE_AUTO;
  bool ple_unpinned_file = false;  // a host table without page-locked room is read from its file (ple_unpinned)
  uint64_t ple_hot_bytes = 0;
  // The PLE stores the load made (bind: a table read from its file or copied to pageable memory), for their reads'
  // counts on unload (say_ple_reads, -v).
  std::vector<std::shared_ptr<flyx::backends::PackedRows>> ple_stores;
  void say_ple_reads() const {
    for (const auto& store : ple_stores) {
      const auto st = store->stats();
      if (!st.batches) continue;
      std::fprintf(stderr,
                   "flyx-cuda: n-gram rows: %llu hits, %llu misses, %llu pages read (%.1f us each, at most %llu in "
                   "flight, %llu readers woken %llu times); %llu of %llu gathers waited, %.3f ms each\n",
                   (unsigned long long)st.hits, (unsigned long long)st.misses, (unsigned long long)st.pages_read,
                   st.pages_read ? double(st.read_ns) / 1e3 / double(st.pages_read) : 0.0,
                   (unsigned long long)st.in_flight_most, (unsigned long long)st.readers,
                   (unsigned long long)st.wakeups, (unsigned long long)st.waits, (unsigned long long)st.batches,
                   st.waits ? double(st.wait_ns) / 1e6 / double(st.waits) : 0.0);
    }
  }
  explicit flyx_bmodel(flyx::cuda::BackendOptions options = {}) : opt(std::move(options)) {}
  flyx::cuda::DdrEnvelope ddr;
  std::unique_ptr<flyx::cuda::CpuExecution> cpu_execution;
  // A skeleton load's decode expert profile (bind_skeleton): fingerprints the paged expert layers and reads/merges
  // the v2 profile file for the planner (expert_prior_scores, paged::profile_request_boundary).
  std::unique_ptr<flyx::cuda::DecodeExpertProfile> skeleton_profile;
  flyx::cuda::DecodeExpertProfile* expert_profile() const { return skeleton_profile.get(); }
  flyx::cuda::HybridPool* cpu_workers() const {
    return cpu_execution ? cpu_execution->workers() : nullptr;
  }
  // Declared before paged_weights so ~PagedWeightsState cancels its restores on the runtime's background lane before
  // ~PagedRuntime goes.
  std::unique_ptr<flyx::cuda::paged::PagedRuntime, flyx::cuda::paged::PagedRuntimeDeleter> paged;
  std::unique_ptr<flyx::cuda::paged::PagedWeightsState, flyx::cuda::paged::PagedWeightsDeleter> paged_weights;
  flyx::cuda::SlabSink* slab_sink = nullptr;
  std::unique_ptr<flyx::cuda::SkeletonData, flyx::cuda::SkeletonDataDeleter> skeleton;
  bool paged_any_pageable_decode = false;  // true when active decode plan has >= 1 PageablePool cold expert_group
  // True when such a group, or the decode expert cache, is in a layer whose prompt GEMMs do not all read the group
  // tables (paged_pass_reads_tables): a pass on that layout could not find its experts, and seq_limits takes no prompt
  // there.
  bool paged_pass_unread = false;
  bool paged_any_cpu_decode = false;       // true when active decode plan binds >= 1 CPU-computed cold expert layer
  // True when the active decode plan's rounds may split a cached layer's misses with the CPU
  // (MoeBlock::paged_cache_handed): the plan leaves the CPU nothing, and rounds of several sequences run as ever.
  bool paged_cache_split_decode = false;
  // True when the active decode plan copies dense weights through the decode dense ring (streamed layers, the rests of
  // layers whose MLP the CPU runs): its rounds copy weights ahead of their reads on the host's schedule, so their
  // graphs are cut where the ring turns (decode_dense_plan_segments), and they run one sequence at a time.
  bool paged_streamed_dense_decode = false;
  // True when the active decode plan executes >= 1 dense Q4_K MLP layer on CPU via cudaLaunchHostFunc (eager/serial).
  bool paged_any_cpu_dense_decode = false;
  bool allows_graphs() const { return opt.graphs; }
  // The round graphs (FLYX_ROUND_GRAPHS_*) the bound decode plan's rounds may capture, both before any decode plan is
  // bound: a kind the core left out it priced as room for the plan's weights (flyx_res_pass_plan::round_graphs).
  uint32_t capturing_graphs = FLYX_ROUND_GRAPHS_OWN | FLYX_ROUND_GRAPHS_BATCH;
  bool rounds_capture(uint32_t kind) const { return opt.graphs && (capturing_graphs & kind) != 0; }
  size_t vision_dev_bytes = 0, vision_host_bytes = 0, vision_disk_bytes = 0;
  flyx::cuda::VisionDiskStore vision_disk;  // auto-deleted temp file when vision=disk (0 VRAM, 0 locked host RAM)
  // Tiny 2-slot pinned host ring (<= 16 MiB total) allocated lazily on first disk encode_vision() under prefill_mu.
  // Keeps 0 bytes locked at load/plan_memory/text-only time while avoiding per-image WDDM pin/unpin latency.
  void* vision_disk_stage = nullptr;
  size_t vision_disk_stage_bytes = 0;
  int verbose = 0;
  // FLYX_KV_AUTO's switch the open locked (flyx_open_options::lock_auto_from): the switch of a layout that inherits
  // one (strata_from 0) and the latest the advice recommends (take_method).  -1: none.  A backend option's
  // strata_from (KernelOptions) is the user's and outranks it.
  int auto_from = -1;

  // The model as blocks (blocks.h), built by bind() at open: blocks[i] is the
  // description's block i, so program nodes name them by the same index.
  std::vector<flyx::cuda::Block> blocks;
  // The same visit order is used for binding and live observations after the load skeleton is released.
  std::vector<flyx::cuda::WeightLayer> weight_layers;
  flyx::cuda::StateTable states;
  int hidden = 0, vocab = 0;  // the residual stream's width, the vocabulary
  flyx::cuda::ModelDrafters drafters;  // the step and block drafters' head blocks (drafter_family.h)
  // By block: whether it is a drafter's: its head block, or a layer of its own (loader/bind_drafters.cpp
  // drafter_blocks).  The embedding and head a drafter shares are the target's.
  std::vector<char> drafter_blocks;
  bool of_drafter(size_t block) const { return block < drafter_blocks.size() && drafter_blocks[block]; }
  std::unordered_map<int, float*> vec_weights;  // 1D device vectors referenced by FLYX_NODE_RES_MIX (weight index -> GPU)
  flyx::cuda::RowNeeds need;
  // The target's hyper-connection streams are read and written by HC READ and WRITE (NemoChonk's wide
  // residual, set at bind): float32 streams in every pass (hc_wide16_pass), and no projection, norm or inject rows.
  bool hc_static = false;

  // The rows the shared prefill buffers hold: the widest prefill plan alive (prefill_plans).  A wider plan replaces
  // them; with VMM (prefill_vmm) a narrower one replaces them too once no wider plan is alive (ensure_prefill_rows).
  int prefill_rows = 0;
  std::multiset<int> prefill_plans;  // shared prefill widths (lower, plan_free; under prefill_mu)
  std::multiset<int> owned_prefill_widths;  // independent non-temporary plans' sub-pass widths, for new sequences
  int prefill_align = 1;  // gdn_chunk_align() when every GDN block takes the chunked prefill recurrence
  // CUDA's y/z grid size for the shape-only allocator. Open also checks the device and model kernel offsets.
  int prefill_launch_rows = 65535;
  bool res16 = false;     // whether the model's prefill passes keep the residual in bf16 (backends/common/residual_rule.h)
  // The most rows a round may have: FLYX_MAX_WIDE_ROWS where lookup rounds may be wide (open_model), else
  // FLYX_MAX_ROWS.  Each sequence's row buffers for rounds hold this many rows (build_seq); its GDN and ShortConv
  // replay buffers hold the rows of the widest round plan lowered and not yet freed as the sequence is built
  // (round_plan_rows), this many where there is none (alloc_state).
  int wide_rows = FLYX_MAX_ROWS;
  // The rows of a wide round the head scores at once (settle_rows): wide_rows where the round GEMM of every head
  // block of the model is its packed blocks' with inputs in 8 bits, whose launches take a wide round's rows; else
  // FLYX_MAX_ROWS, the head 16 rows at a time.  A session's logits hold them (build_seq).
  int head_once_rows = FLYX_MAX_ROWS;
  // The rows of taps a sequence keeps for its block drafter's context step (flyx_seq::KeptTaps; settle_rows): four
  // of the widest rounds, 0 where the model has no block drafter or kept_taps=0.
  int kept_tap_rows = 0;
  // The rows of the widest round plan lowered, FLYX_MAX_ROWS at most (a wider one reads strata attention 16 rows at a
  // time): a session's strata scratch holds this many rows, whose log-sum-exps grow with its context.
  int round_rows = 1;
  // The rows of each round plan lowered and not yet freed, uncapped (a wide lookup round's too; lower, plan_free;
  // under prefill_mu): the widest is the round a decode publish sizes the pageable expert stage for, as the engine's
  // planner priced it from the same plans (Plans::widest_round_rows).
  std::multiset<int> round_plan_rows;
  // A chain round plan past FLYX_MAX_ROWS lowered (a wide lookup round): its strata attention reads the copy 16 rows
  // at a time, so a session's copy ring then holds whole copies, each staged once for all of a round's rows
  // (copy_ring_geometry), rather than chunks every 16 rows would copy again.
  bool wide_round = false;
  flyx::cuda::RowBufs prefill_bufs;  // shared by every session's prefill
  // The shared prefill buffers' layer-major layout: sub_rows 0 (their passes run as one; a layer-by-layer plan owns
  // its own layout).
  flyx::cuda::LayerMajor layer_major;
  bool prefill_lm_active = false;  // true when shared prefill_bufs currently hold layer-major banks
  const char* layer_major_model_refusal = nullptr;  // layer_major_refusal's descriptor check
  std::vector<void*> prefill_allocs;
  // Shared carried prefill workspace backed by DevicePool granules when VMM is available (unified with PagedRuntime).
  std::unique_ptr<flyx::cuda::paged::PoolVmmBuf, flyx::cuda::paged::PoolVmmBufDeleter> prefill_vmm;
  void* prefill_vmm_ptr = nullptr;      // cached prefill_vmm->data() (under prefill_mu)
  std::atomic<size_t> prefill_vmm_bytes{0};
  void* prefill_zero_ptr = nullptr;     // scratch counter header re-zeroed after vision borrows the workspace
  size_t prefill_zero_bytes = 0;
  bool prefill_dirty = false;           // true when prefill workspace was written by vision or resized since last prefill
  size_t prefill_bytes = 0;
  std::atomic<size_t> owned_prefill_bytes{0}; // temporary plan-owned wide prefill buffers currently allocated
  int* prefill_tok_host = nullptr;           // pinned staging for passes wider than s->rows_cap (under prefill_mu)
  size_t prefill_tok_host_cap = 0;
  // Shared prefill staging for QSA layers' host K/V ([sink, base) in 1 or 2 slots, double-buffered across QSA layers):
  // allocated with prefill buffers (and priced in prefill_rows_bytes), released when decode rounds run, re-acquired on
  // wide prefill passes under prefill_mu.
  int max_ctx = 0;
  int qsa_stage_positions = 0, qsa_stage_groups = 0, qsa_stage_row = 0, qsa_stage_nkv = 0, qsa_stage_slots = 0;
  int qsa_stage_enc_k_row = 0, qsa_stage_enc_v_row = 0, qsa_stage_chunk = 0;
  flyx::kv_storage::KvFormat qsa_stage_fmt = flyx::kv_storage::KvFormat::binary16;
  size_t qsa_stage_cap_bytes = 0;
  std::atomic<size_t> qsa_stage_held{0};
  std::atomic<size_t> qsa_stage_vmm_bytes{0};
  // These pool loans are already billed to their session or workspace.
  size_t external_pool_bytes() const {
    return paged_session_ext_dev_bytes.load(std::memory_order_relaxed) +
           prefill_vmm_bytes.load(std::memory_order_relaxed) + qsa_stage_vmm_bytes.load(std::memory_order_relaxed);
  }
  std::unique_ptr<flyx::cuda::paged::PoolVmmBuf, flyx::cuda::paged::PoolVmmBufDeleter> qsa_stage_vmm;
  void* qsa_stage_raw = nullptr;
  flyx::cuda::KvRef qsa_stage_kv[2]{};
  void *qsa_stage_enc_k[2]{}, *qsa_stage_enc_v[2]{};
  int* qsa_stage_map = nullptr;
  bool qsa_stage_ready() const { return qsa_stage_held.load(std::memory_order_acquire) > 0 && qsa_stage_map != nullptr; }
  // Device staging for multimodal prefill_ex where the plan's row buffers carve none (a model without a vision encoder
  // given embeds: RowBufs::in_embeds), grown on such a pass (guarded by prefill_mu; memory() counts it).
  float* prefill_embeds = nullptr;
  size_t prefill_embeds_cap = 0;
  int32_t* prefill_embed_rows = nullptr;
  size_t prefill_embed_rows_cap = 0;
  int32_t* prefill_pos3d = nullptr;
  size_t prefill_pos3d_cap = 0;
  cudaEvent_t prefill_ev = nullptr;  // the last prefill pass that used prefill_bufs
  // Held from a pass's wait for prefill_ev to its record, and while the buffers are replaced: sessions on two
  // threads take them one pass after the other.
  // Lock order: residency_mu, batch->mu, graph_mu, prefill_mu, the expert cache's (paged::ExpertCacheTurn),
  // dense_ring_mu (DecodeDenseCaptureBindGuard / DecodeDenseRoundGuard; leaf), active_seqs_mu.
  std::mutex prefill_mu;
  // The QSA caches' reuse distances over every session's rounds (QsaCtl::reuse, collected at request boundaries and
  // when a session ends: qsa_collect), what seq_size prices a cache of a layout with (qsa_round_bytes).
  struct QsaReuse {
    uint64_t hist[flyx::cuda::kQsaReuseBuckets] = {}, cold = 0, n = 0, tiles = 0, rows = 0;
  };
  std::mutex qsa_mu;
  QsaReuse qsa_reuse, qsa_prompt_reuse;  // rounds' tiles (a row each), prompt passes' (rows: theirs)
  flyx::kv_storage::KvFormat kv_format = flyx::kv_storage::KvFormat::binary16;  // the target's K/V caches (open option)
  const flyx::cuda::BackendOptions opt;  // open()'s options; opt.kernels is what every launch for this model consults
  std::string active_draft_weights;  // effective drafter precision ("nvfp4", "q8", "exact", or "" when none)
  std::shared_ptr<const void> draft_experts;  // the requantized draft-only experts' views (draft_experts.h)
  std::function<void()> release_draft_blocks; // releases requantized draft-only blocks once materialize finishes
  std::unique_ptr<flyx::cuda::BatchRounds> batch;  // rounds of several sequences
  // Prompt passes' looped attention blocks by how their three loop gate controllers ran (the verbose report as the
  // model closes): together (option loop_ctrl_stack), and a controller a launch.
  std::atomic<long> loop_together{0}, loop_each{0};
  // Latent MoE blocks a round routed from their side rows ahead of the mixer (moe_route_ahead; the verbose report as
  // the model closes), counted as they launch or are captured.
  std::atomic<long> routed_ahead{0};
  // Round graphs: every round plan lowered (plan_free forgets it) and its graph's size, counted when a
  // session's room for graphs is first asked after it was lowered (graph_room, which seq_bytes counts).
  std::mutex graph_mu;
  int targets = 0;  // the classes given to round plans' targets so far (PlanGraph::target; graph_mu)
  // How many decode publishes changed a paged gather flag (update_paged_gather_flags, under prefill_mu, so without
  // graph_mu): a round graph captured before the last of them is counted again (PlanGraph::gather_flips).  Added
  // with release and read with acquire: a capture past a read of a publish's add reads the flags it wrote.
  std::atomic<uint64_t> gather_flips{0};
  // Checkpoints whose rings went to host memory after them (runtime/checkpoints.cpp: late_copy), counted for
  // close_model's verbose report.
  std::atomic<uint64_t> late_copies{0};
  // Of the prompt pass slices that copied their experts (pass_gathers), those whose host waited for their count of
  // copies (run_paged_pass_gather), for close_model's verbose report.
  std::atomic<uint64_t> pass_count_waits{0};
  // Prompt pass slices that copied their experts off the device into their sequence's ring (regions/paged_pass_gather.h)
  // and those MoeRun admitted that paged_pass_gather_refusal refused (read in place), for close_model's verbose
  // report, with the ring the last live sequence built reserved for them (paged_pass_gather_bytes).
  std::atomic<uint64_t> pass_gathers{0}, pass_gather_refusals{0}, pass_ring_bytes{0};
  // Passes with no published plan that carved their workspace in the sequence's own memory (PagedPassScope's
  // own_ws_: prompt passes on the bound decode layout, a calibration pass or an unaligned cut as narrow), and the room
  // the session built last keeps for the widest such pass (bound_pass_rows: its workspace and row buffers), for
  // close_model's report.
  std::atomic<uint64_t> bound_passes{0}, bound_ws_bytes{0}, bound_bufs_bytes{0};
  std::atomic<int32_t> bound_pass_rows{0};
  std::atomic<uint64_t> expert_base_epoch{1};  // group addresses; zero denotes a graph using only device tables
  std::atomic<uint64_t> opened_epoch{0};  // ABI 90: backend-owned monotonic epoch assigned on open / residency change
  // Moves at every call that may change what is bound (reserve_resources, place_weights, enter_prefill, enter_decode),
  // failed ones included, with residency_mu held exclusively: a session's graphs captured before its restart are
  // captured again only where it moved since (graph_restarted).
  std::atomic<uint64_t> layout_gen{0};
  // Submissions keep this shared until every reader has been enqueued. The
  // residency writer then drains the streams before replacing backing.
  mutable std::shared_mutex residency_mu;
  unsigned open_requests = 0;
  std::atomic<const flyx_seq*> residency_barrier{nullptr};
  // Live sessions bound to this model, drained selectively on paged weight transitions (B3: no cudaDeviceSynchronize).
  std::mutex active_seqs_mu;
  std::vector<flyx_seq*> active_seqs;
  // Cached machine rates for plan_facts(): populated once per model so per-request calls do not re-probe.
  std::mutex plan_rates_mu;
  bool plan_rates_ready = false;
  flyx::cuda::PathRates plan_link_rates{};
  flyx::cuda::Q4KPanelRates plan_cpu_rates{};  // the CPU's kernels: its cold experts', or a dense model's MLPs'
  // The pinned host-to-device rate a session's stage lane measured (flyx_seq::lane_piece, pool_finish):
  // bytes a second, 0 until one did.
  std::atomic<double> lane_rate{0};
  flyx::cuda::GraphPrices graph_prices;  // the device's (graph_prices of its compute capability), set at open
  std::map<const flyx_plan*, flyx::cuda::PlanGraph> round_graphs;

  ~flyx_bmodel() {
    if (verbose) say_ple_reads();
    batch.reset();  // its graphs and stream before the memory they use
    if (prefill_ev) cudaEventDestroy(prefill_ev);
    if (prefill_tok_host) cudaFreeHost(prefill_tok_host);
    if (prefill_embeds) cudaFree(prefill_embeds);
    if (prefill_embed_rows) cudaFree(prefill_embed_rows);
    if (prefill_pos3d) cudaFree(prefill_pos3d);
    qsa_stage_vmm.reset();
    qsa_stage_vmm_bytes.store(0, std::memory_order_relaxed);
    if (qsa_stage_raw) cudaFree(qsa_stage_raw);
    prefill_vmm.reset();
    prefill_vmm_ptr = nullptr;
    prefill_vmm_bytes.store(0, std::memory_order_relaxed);
    for (void* p : prefill_allocs) cudaFree(p);
    if (vision_disk_stage) cudaFreeHost(vision_disk_stage);
  }
  template <class T>
  T* alloc(size_t n, const std::source_location& where = std::source_location::current()) {
    const size_t amount = flyx::cuda::size_mul(n, sizeof(T));
    if (slab_sink) {
      return static_cast<T*>(slab_sink->carve(amount));
    }
    if (packing && amount) {
      const size_t before = arena.pieces.mapped;
      void* p = nullptr;
      try {
        p = arena.carve(amount);
      } catch (...) {
        bytes = flyx::cuda::size_add(bytes, arena.pieces.mapped - before);
        throw;
      }
      bytes = flyx::cuda::size_add(bytes, arena.pieces.mapped - before);
      if (p) {
        carved.emplace(p, amount);
        flyx::cuda::audit::alloc(p, amount, "carve", where);
        return static_cast<T*>(p);
      }
    }
    const size_t total = flyx::cuda::size_add(bytes, amount);
    void* p = flyx::cuda::device_malloc(amount, where);
    try {
      allocs.emplace(p, amount);
    } catch (...) {
      cudaFree(p);
      throw;
    }
    bytes = total;
    return static_cast<T*>(p);
  }
  // Host memory the kernels read in place over the bus (pinned, mapped), for a table the kernels only gather rows
  // of. The pointer returned is the kernels' (it can differ from the host's: write-combined memory
  // under WSL, which reads no faster here); uploads to it go through cudaMemcpyDefault.
  template <class T>
  T* host_alloc(size_t n) {
    const size_t amount = flyx::cuda::size_mul(n, sizeof(T));
    const size_t total = flyx::cuda::size_add(host_bytes, amount);
    host_allocs.reserve(host_allocs.size() + 1);
    void* p = nullptr;
    CK(flyx::cuda::cuda_alloc_pinned(&p, amount, cudaHostAllocMapped));
    host_allocs.push_back(p);
    host_bytes = total;
    pinned_bytes += amount;
    void* d = nullptr;
    CK(cudaHostGetDevicePointer(&d, p, 0));
    return static_cast<T*>(d);
  }
  // Page-locked host memory for async H2D DMA streaming (e.g. offloaded vision weights): raw host pointer,
  // 0 bytes of GPU VRAM, freed with host_allocs on model close.
  template <class T>
  T* host_pinned(size_t n, T** device_alias = nullptr) {
    if (n == 0) return nullptr;
    const size_t amount = flyx::cuda::size_mul(n, sizeof(T));
    const size_t total = flyx::cuda::size_add(host_bytes, amount);
    host_allocs.reserve(host_allocs.size() + 1);
    void* p = nullptr;
    CK(flyx::cuda::cuda_alloc_pinned(&p, amount, device_alias ? cudaHostAllocMapped : cudaHostAllocDefault));
    host_allocs.push_back(p);
    host_bytes = total;
    pinned_bytes += amount;
    if (device_alias) {
      void* mapped = nullptr;
      CK(cudaHostGetDevicePointer(&mapped, p, 0));
      *device_alias = static_cast<T*>(mapped);
    }
    return static_cast<T*>(p);
  }
  // Gives back an allocation of n bytes made by alloc() outside packing.  A weight carved from the arena stays until
  // the model closes: giving one back alone would free nothing, so it is a caller's error.
  void release(void* p, size_t n) {
    if (carved.count(p)) throw std::logic_error("a weight carved from the arena released alone");
    auto it = allocs.find(p);
    if (it == allocs.end() || it->second != n) throw std::logic_error("invalid model allocation release");
    CK(cudaFree(p));
    bytes -= n;
    allocs.erase(it);
  }
};

namespace flyx::cuda {
struct Pass;

// ---- regions: the generic implementation of every node, and overrides --------------------
// lower() resolves each node to the most specific implementation that fits
// the plan (rows) and the model (shapes); option fusion=0 keeps the
// generic ones.  An override must give the same result as the generic
// implementation (here: bit for bit; the golden tests run both).
// A node runs on its block (null for nodes without one: tap, accept, commit).
using RegionFn = void (*)(const Pass&, const flyx_node&, const Block*);
struct RegionImpl {
  int kind;                               // flyx_node_kind, 0 = any
  const char* name;
  int max_rows;                           // applies to plans of at most this many rows
  bool (*fits)(const flyx_bmodel*, const Block&);  // shape conditions, may be null
  RegionFn fn;
};
}  // namespace flyx::cuda

// The execution plan: every node of the program resolved to an implementation.
struct flyx_plan {
  flyx_bmodel* m;
  int phase, width, max_rows;
  std::vector<flyx_node> nodes;
  std::vector<const flyx::cuda::Block*> block;      // per node: the block it runs (null: none)
  std::vector<const flyx::cuda::RegionImpl*> impl;  // per node
  // The block node i runs as a layer of the pass (FLYX_NODE_RUN); null: another kind of node.
  const flyx::cuda::Block* run_block(size_t i) const {
    return nodes[i].kind == FLYX_NODE_RUN && i < block.size() ? block[i] : nullptr;
  }
  // A round of a tree of given drafts (FLYX_GIVEN_TREE) or of its drafter's (FLYX_DRAFT_TREE): its rows by the
  // session's TreeRows, the accepted path compacted after the accept; tree_kv: the K/V caches its attention layers
  // write (flyx_seq::kv indices).  drafted: the drafter writes the TreeRows in the round, the launch does not;
  // selector_tree: DFlash2's block drafts it (selector_tree), each draft's edge probability its confidence.
  bool tree = false, drafted_tree = false, has_draft = false, selector_tree = false;
  std::vector<int> tree_kv;
  std::vector<int> checkpoints;  // sorted verify checkpoints for adaptive conditional round graph (empty: fixed width)
  // flyx_program's: how an adaptive round drafts and stops (FLYX_STOP_NONE: a fixed width); adaptive_graph.cpp.
  flyx_stop_mode stop_mode = FLYX_STOP_NONE;
  bool adaptive() const { return checkpoints.size() > 1; }
  // A temporary plan's own prefill buffers (flyx_program::temporary: a prefill loan's), freed on plan_free without
  // touching the shared ones: in device pieces where the driver maps them (owned_prefill_pieces), else one allocation.
  flyx::cuda::LayerMajor owned_layer_major;
  bool pass_by_pass = false;
  bool temporary = false;
  // flyx_program::bound: passes on a session's bound decode layout, in the row buffers the sequence keeps
  // (flyx_seq::bound_bufs; the shared ones where it keeps none), owned_layer_major a pass-by-pass layout.
  bool bound = false;
  void* owned_prefill_alloc = nullptr;
  size_t owned_prefill_bytes = 0;
  bool owned_prefill_in_pool = false;
  size_t owned_prefill_pool_bytes = 0;
  std::unique_ptr<flyx::cuda::DevicePieces> owned_prefill_pieces;
  flyx::cuda::RowBufs owned_prefill_bufs{};
};

namespace flyx::cuda {

// The head a pass makes its last row's logits with (a head run with arg0); null: the plan has none.
inline const HeadBlock* last_row_head(const flyx_plan* p) {
  for (size_t i = 0; i < p->nodes.size(); ++i)
    if (const auto* h = std::get_if<HeadBlock>(p->run_block(i)); h && p->nodes[i].arg0) return h;
  return nullptr;
}

// The first node a round runs after its drafting (its drafter's, or the drafts it is given).
inline size_t target_start(const flyx_plan* p) {
  size_t i = 0;
  while (i < p->nodes.size() && (p->nodes[i].kind == FLYX_NODE_DRAFT || p->nodes[i].kind == FLYX_NODE_GIVEN)) ++i;
  return i;
}

// FLYX_KV_AUTO's switch where neither a backend option, the layout (ABI 60) nor the open sets one: this many
// positions past the device's part of the K/V.  Once a session spills into host memory, switching immediately (0 host
// overhang) avoids sizing the device staging window for a 32K exact host suffix and keeps long-context budgeting
// compact on tight 16 GB cards.
constexpr int kStrataHostExact = 0;
// A round graph reading copies in host memory holds the committed prefix it was captured at (RoundGraph::copy_prefix,
// a multiple of 16): rounds launch it while the session's prefix is no more than kCopyPrefixSpan past it, then it is
// captured again.  Its copy chunks (flyx_seq::CopyPlan) hold the keys its rows' splits read at any position it runs
// at: the prefix's next span, the rows of the rounds in flight past it and a wide round's.
constexpr int kCopyPrefixSpan = 4096;
constexpr int kCopyPlanReach = kCopyPrefixSpan + 16 + (FLYX_MAX_IN_FLIGHT + 1) * FLYX_MAX_WIDE_ROWS;
constexpr int kMaxPrefillRows = 16384;
constexpr int kPrefillSplits = 8;


}  // namespace flyx::cuda

struct flyx_seq {
  // The rows of the PLE blocks whose table is off the device: a prefill's fetched ahead of the pass, a round's on a
  // side stream across its first layers (runtime/ple_prefetch.h).  Its buffers are the session's (alloc_state).
  flyx::cuda::PlePrefetcher ple_prefetch;
  // A PLE read failed (PlePrefetcher): the rows it fed are not the model's, the state past the host's position unknown.
  std::atomic<bool> ple_failed{false};
  // Rounds a failed call left unread, dropped by the next rewind, restore or whole snapshot load (check_idle): their
  // writes may have gone past the position the host knows, which those recover from as from a failed PLE read.  A
  // round of several sequences that failed with work of it out (launch_batch) leaves its sequences the same way: no
  // round, prompt pass or head replay runs on such a sequence and no row of its logits is read (refuse_unknown_state)
  // before one of those recovers it, as the device's position, round and seq_no may be ahead of the host's.
  bool unread_dropped = false;
  bool state_unknown() const { return unread_dropped || ple_failed.load(std::memory_order_acquire); }
  // A batch member's round that failed after another member's went out (launch_serial_batch), or a round of several
  // sequences that failed with work of it out on the batch's stream (launch_batch, which leaves each of its sequences
  // unread_dropped too): its read reports this where the round's entry would be, after the entries pending when it
  // failed (failed_launch_after: read_no once those are read) and before any launched since; a rewind, restore or
  // snapshot load clears it.
  std::string failed_launch;
  unsigned long long failed_launch_after = 0;
  void keep_failed_launch(const std::string& why) {
    failed_launch = why;
    failed_launch_after = read_no + pending.size();
  }
  bool failed_launch_due() const { return !failed_launch.empty() && read_no >= failed_launch_after; }
  int* route_error = nullptr;  // sticky invalid-ID flag for a streamed prefill
  flyx_bmodel* m = nullptr;
  // rows_cap: the rows one pass writes to a ring at once (a layer-major pass's sub-pass: LayerMajor), which sizes the
  // window rings; pass_cap: the rows of a prefill pass of the model's shared buffers at most (a temporary plan's, a
  // prefill loan's, runs as one up to max_pass_rows).
  int max_ctx = 0, cap = 0, rows_cap = 0, pass_cap = 0;
  // The most rows one pass run as one takes on this session (a pageable K/V layer's ring of slots holds that many,
  // beside its recent window, and an attention block's window ring past the window where no pass ring takes its
  // cache: window_ring_pass_rows), and the most rows a pass may run past its intra-pass snapshot before a window ring
  // wraps over the window there: what seq_limits reports, each at least rows_cap.
  int max_pass_rows = 0;
  int ring_snap_cap = 0;
  cudaStream_t st = nullptr;
  flyx::cuda::SideStream side{};  // a round's narrow GEMMs of a stack beside its wide ones (Launch::side)
  // A round's expert reads ahead (moe_prefetch): a stream of its own, so they never queue before Launch::side's GEMMs.
  flyx::cuda::SideStream expert_side{};
  // A round's weights asked of L2 ahead of their launches (blocks_ahead: an attention group's input projections, a
  // gated delta net's output projection): a stream of its own, so they queue neither before the experts' reads ahead
  // nor before Launch::side's GEMMs.
  flyx::cuda::SideStream ahead_side{};
  // Gathered rounds: the host-resident experts' copies beside the device-resident experts' GEMMs (gather_gate: the
  // gate|up copies are in).
  flyx::cuda::SideStream gather_side{};
  // A round's expert cache copies beside its experts' GEMMs (MoeRun::cache_beside): the missing experts in, ahead of
  // the GEMMs' blocks where both wait for the device, and the leaving ones out.
  flyx::cuda::SideStream experts_in{}, experts_out{};
  // A drafted round's start: the fold of its gated delta nets the round before it left (gdn_fold_due) beside its
  // drafting (Pass::fold_ahead).
  flyx::cuda::SideStream fold_side{};
  // The last round launched left its gated delta nets' fold to the next (Pass::fold_ahead; P->fold_due on the device,
  // where that round accepted): a round that does not run it at its start, and a call that reads the state, runs it
  // first (settle_fold).
  bool fold_due = false;
  cudaEvent_t gather_gate = nullptr;
  // Gathered prompt passes (regions/paged_pass_gather.h): the lane their copies run on, into the halves of the ring in
  // own.gathered (pass_gathered_bytes of it), a pair of the lane's events a half; the plan's count of copies read back
  // (pass_count_host, pinned, where a ring is reserved) and the event after its copy.
  flyx::cuda::StageLane pass_lane;
  size_t pass_gathered_bytes = 0;
  cudaEvent_t pass_counted = nullptr;
  int* pass_count_host = nullptr;
  cudaEvent_t expert_read = nullptr;  // last read of mutable residuals, before the immutable weight prefetch
  std::vector<void*> allocs;
  flyx::cuda::DevicePieces arena_pieces;  // the device arena (dev_arena), where the driver maps memory

  flyx::cuda::DevParams* P = nullptr;
  flyx::cuda::DevParams* params_host = nullptr;    // pinned staging for set_params
  flyx::cuda::DevGen* G = nullptr;
  flyx::cuda::DevGen* gen_host = nullptr;          // pinned
  flyx::cuda::DevGen gen_last{};
  bool gen_valid = false;
  uint32_t* mask = nullptr;            // the first chosen token's allowed set (G->mask), ceil(vocab / 32) words
  uint32_t* mask_host = nullptr;       // pinned staging
  int mask_words = 0;
  flyx::cuda::Reply reply{};                       // the reply's tokens as the penalties count them (set_reply, accept)
  flyx_round_result* ring_dev = nullptr;
  flyx_round_result* ring_host = nullptr;      // pinned mirror
  flyx_round_result* ring_host_dev = nullptr;  // the mirror as kernels address it (mapped: ring_publish writes it)
  int* tok_host = nullptr;             // pinned staging for prefill tokens
  cudaEvent_t ev[flyx::cuda::kRing]{};

  // state, as the model's state table declares it
  std::vector<flyx::cuda::KvBuf> kv;
  std::vector<flyx::cuda::GdnBuf> gdn;
  float* gdn_qn = nullptr;  // shared round normalized-q scratch across GDN layers (never replayed)
  std::vector<flyx::cuda::ShortConvBuf> sconv;
  std::vector<flyx::cuda::IndexBuf> index_bufs;
  int index_tile = flyx::cuda::kIndexTile;
  int index_selected_cap = FLYX_MAX_ROWS;  // the rows index_selected holds: a round's (wide_rows)
  float* index_scores = nullptr;
  int* index_selected = nullptr;  // a round's selections (a prompt pass's: RowBufs::index_selected)
  void* index_select_scratch = nullptr;
  // Every gated delta net's state, window and replay buffers on the device, for a round's commit in two launches
  // (gdn_fold_layers); null where the layers are not alike or their states not 16-byte aligned.
  flyx::cuda::GdnLayer* gdn_layers = nullptr;
  // Every ShortConv layer's window and replay buffers on the device, for a round's commit in one launch.
  flyx::cuda::ShortConvLayer* sconv_layers = nullptr;
  std::vector<float*> sconv_layers_wins;  // last window pointers uploaded to sconv_layers (synced when pool VA moves)
  bool sconv_alike = false;
  float* ring = nullptr;               // the hidden ring (MTP/DSpark input), kHring x ring_width
  float* ring_snap = nullptr;          // 1-row hidden snapshot at pass_snap - 1 (preserved past kHring overwrites)
  float* ring_ckp[FLYX_CHECKPOINTS]{};  // host memory, as the GDN checkpoints (host_alloc)
  float* head_h = nullptr;              // saved prompt-end post-norm pre-head hidden vector [hidden] (device)
  float* head_ckp[FLYX_CHECKPOINTS]{};  // host checkpoint copy of head_h (in ckp_blocks[c][0])
  flyx::cuda::RowBufs own;              // this session's row buffers (rounds)
  // A prompt pass on the bound decode layout wider than the shared prefill buffers the sequence was built beside
  // (pass_cap): its row buffers, own.bound_pass_rows rows, which a bound plan's passes (flyx_program::bound) run in.
  flyx::cuda::RowBufs bound_bufs;
  size_t bound_bufs_bytes = 0;
  struct Ckpt {
    bool valid = false;
    bool has_head = false;
    int pos = 0;
    int rope_delta = 0;
  } ckp[FLYX_CHECKPOINTS];
  // The drafter's device window and one compact host copy for the last prompt with a replayable head.
  flyx::cuda::DraftRing dring;
  uint8_t* draft_replay = nullptr;

  // The step and block drafters' scratch (drafter_family.h), each null where the model has no such drafter.
  flyx::cuda::SeqDrafterState drafter;
  // A block drafter's (DFlash2's, DSpine's) context step reads a row's taps alone, so a round need not run it: a
  // round of the sequence's own keeps its rows' taps instead (draft_context), and a round that drafts from the block
  // first runs the step on the last Pass::kept_rows (min(FLYX_MAX_ROWS, rows)) positions (kept_context, in its graph),
  // the rows before them ahead of it (settle_kept), as a round that does not draft does on every row waiting where its
  // rows would overrun the taps kept.  So does a call that reads or copies the drafter's cache or runs the step
  // itself (a prompt pass, a checkpoint, a round of several sequences), and the publish of a prefill plan, for every
  // sequence (its weights may have no pages outside its steps).  The K and V rows are the bits the step writes a round
  // at a time (a row's bits whatever rows run beside it).  P->context_end: the position below which the step ran.
  struct KeptTaps {
    // [flyx_bmodel::kept_tap_rows][the block's n_taps * target_hidden]: position p's taps at row p % kept_tap_rows.
    float* taps = nullptr;
    // The rows of the rounds launched since the step last ran: at least the positions waiting, P->context_end to
    // P->position (a rewind lowers both by the positions it drops; a settle or a restore sets it again).
    int span = 0;
  } kept_taps;
  // The round's context step runs beside its drafting (kept_context, KernelOptions::context_beside), joined at
  // L.side->join: set while its graph is captured, until the drafter's first attention waits on it.
  bool kept_beside = false;
  int* oracle = nullptr;
  int oracle_cap = 0;
  // gen.drafts: written where the oracle is read, through a ring of pinned
  // slots (FLYX_MAX_ROWS drafts + the oracle length each), so a launch
  // never waits for a copy still pending; with at most two rounds in flight a
  // slot is free again by the time the ring comes back to it.
  static constexpr int kDraftSlots = 4;
  int* drafts_host = nullptr;
  // P shifted (shift_params): a wide round's strata attention 16 rows at a time, a prompt pass's QSA rows, the last
  // rows a pass runs the blocks only the head reads on (params_at)
  flyx::cuda::DevParams* P_shift = nullptr;
  int drafts_slot = 0;
  int test_oracle_len = 0;             // set_oracle's length: restored after a round with gen.drafts
  bool drafts_given = false;           // the last launch set the oracle length for its drafts
  // Tree rounds: the round's tree (written by the launch through a ring of pinned slots, as the drafts; the accept
  // writes the path it took), the K/V caches the compaction moves (built at the first tree launch), and the rows'
  // distributions for relaxed acceptance.
  flyx::cuda::TreeRows* tree = nullptr;
  flyx::cuda::TreeRows* tree_host = nullptr;       // kDraftSlots slots
  int tree_slot = 0;
  flyx::cuda::KvRows* tree_kv = nullptr;
  int n_tree_kv = -1, tree_kv_bytes = 0;  // -1: not built
  float* accept_stats = nullptr;       // 3 floats a row
  float* draft_prob = nullptr;         // per-draft confidence p_max (FLYX_MAX_ROWS)
  float* draft_margin = nullptr;       // per-draft logit margin z1 - z2 (FLYX_MAX_ROWS)
  flyx_stop_policy* stop_host = nullptr;  // kDraftSlots pinned slots for async policy upload
  flyx_stop_policy* stop_dev = nullptr;   // device copy read by adaptive conditional graph
  flyx::cuda::DevStopState* stop_state = nullptr;
  int stop_slot = 0;
  // A drafted tree's calibration (flyx_gen_params::tree_calibration): uploaded by every tree round's launch through
  // kDraftSlots pinned slots into the one device copy its selector_tree reads, so its graph replays as captured.
  flyx_tree_calibration* tree_cal_host = nullptr;
  flyx_tree_calibration* tree_cal_dev = nullptr;
  int tree_cal_slot = 0;
  // The driver refused this session's adaptive conditional graph: its rounds no longer stop on the device
  // (adaptive_graph::can_stop), so the core launches fixed widths in their place (seq_stops_on_device).
  bool stop_graph_failed = false;
  // A wide round's relaxed acceptance (its logits read 16 rows at a time): each draft's logit in its parent's row
  // (child_logits), FLYX_MAX_WIDE_ROWS - 1 of them; null without wide rows.
  float* child_z = nullptr;

  // scratch (head, sampling, DFlash2 drafter)
  int *drafts = nullptr, *dtok = nullptr, *cand = nullptr, *argi = nullptr;
  float *logits = nullptr, *argv = nullptr, *unary = nullptr, *hid = nullptr;
  size_t logits_bytes = 0;  // capacity of `logits` in bytes (build_seq; disjoint from cz/ci/fp4_parts)
  float* topv = nullptr;  // topk_rows' slices' candidates: top_rows x kTopkParts x 16
  int* topi = nullptr;
  float* walk_pairs = nullptr;  // the DFlash2 selector walk's table (selector_walk's pairs; null: none)
  // The table a walk of drafter block b takes: none where b's codebooks are in host memory (DFlashBlock::sel_host),
  // whose rows the walk a step at a time reads once a step, as the planner prices them.
  float* walk_table(const flyx::cuda::DFlashBlock& b) const { return b.sel_host ? nullptr : walk_pairs; }
  int top_rows = 0;
  float* cz = nullptr;  // sampling scratch: head rows x vocab
  int* ci = nullptr;
  int ld_proj = 0, ld_act = 0, ld_feats = 0, ld_ckv = 0;

  // host mirror (valid whenever nothing is in flight)
  int position = 0, round = 0;
  // Whether this sequence's state on the paged slots (K/V, recurrent windows) is worth keeping across a resource
  // publish (layouts.cpp enter_plan's keep_state): set before a pass, a round, a restore or a snapshot load writes
  // any of it, cleared only when the position goes back to 0 (set_params).  Unlike `position` (which read_result moves
  // on without residency_mu while a publish may run) it is written only under residency_mu shared by the sequence's
  // own calls and read under it exclusive (paged::publish_keeps_state), so a publish between a round's launch and its
  // read, or after a restore, sees the state the slots really hold.
  bool kept_state = false;
  int rope_delta = 0;                 // scalar MRoPE offset for decode / follow-up text turns
  int32_t prev_pos3d[3] = {0, 0, 0};  // last row's 3D position from previous multimodal prefill chunk (for MTP)
  int prev_pos3d_at = -1;             // sequence position that prev_pos3d corresponds to (-1: none)
  int head_pos = -1;                  // sequence position head_h was captured for (-1: none)
  bool head_captured = false;         // set by prefill head node during forward(ps)
  // The GDN state and conv window at the last multiple of prefill_align the
  // last prefill pass crossed (pass_snap: where the pass in progress puts it),
  // in round slot snap_slot; -1: none.  Valid until the next pass or round.
  int pass_snap = -1, snap_pos = -1, snap_slot = 0, snap_rope_delta = 0;
  int want_snap = -1;  // prefill_snapshot's position for the next pass (-1: the last multiple it crosses)
  std::unique_ptr<flyx::cuda::BusBill> bus_bill;
  unsigned long long seq_no = 0, read_no = 0;
  // Its last round ran with other sequences' (launch_batch): that round among the model's (BatchRounds::launched; 0:
  // the last launch that scored its head was its own, own_entry: a round alone, a prompt pass that chose a token,
  // replay_head) and its rows there, [shared_first, shared_first + shared_rows) of the round's, whose head rows the
  // round's lead sequence holds (read_logits).
  long shared_round = 0;
  int shared_first = 0, shared_rows = 0;
  struct PendingOp {
    char kind = 0;  // 'P' prefill entry, 'R' round entry
    int rows = 0;   // rows the pass may write past `position`
    bool want_logprobs = false;
  };
  std::deque<PendingOp> pending;
  std::atomic<int> write_hi{0};        // upper bound on position + in_flight_rows(); read across threads in copy_home
  int in_flight_rows() const {
    int total = 0;
    for (const PendingOp& p : pending) total += p.rows;
    return total;
  }
  void update_write_hi() { write_hi.store(position + in_flight_rows(), std::memory_order_release); }
  // One past the highest position a pass or a round read since has written to the caches kept in a ring of slots
  // (KvBuf::swa_ring: the target's sliding-window layers, DSpark's, the MTP layer's, whose entries are a position
  // behind), since a reset, restore or snapshot load set it to the position: such a ring holds no position before
  // ring_hi - (ring - sink), those overwritten (a restore or a snapshot's load puts back the window before its
  // position and the sink, no more: window_ring_keep).  Prefill passes advance it without a round, past what the
  // rounds' rollback span keeps (rewind_floor).
  int ring_hi = 0;
  // The position a restore or a snapshot's load last set the sequence to (0 since a reset): such a ring holds the
  // window of no row before it.
  int ring_from = 0;
  // The first position a rewind can return to: from there on, every ring still holds the window the row at that
  // position reads ([pos - window + 1, pos)).  A rewind to before it is outside the rollback window.
  int rewind_floor() const;
  // Whether the state after any token is its K/V alone, a cell a position: no gated delta net, ShortConv window, QSA
  // index, or hidden ring, whose state at a position a later row replaces.  A prefill pass then keeps a checkpoint at
  // any position inside it (snap_lag), and a rewind returns to any position the caches still hold (holds_position).
  bool positional() const { return gdn.empty() && sconv.empty() && index_bufs.empty() && qsa_layers.empty() && !ring; }
  // The most rows a prefill pass may run past a position whose state it keeps (seq_limits' max_snap_lag); 0: none kept.
  int snap_lag() const { return m->prefill_align > 1 || positional() ? ring_snap_cap : 0; }
  // Whether the state after `pos` tokens, `pos` before the sequence's own position, is still all there.  Not with a
  // hidden ring (the MTP and DSpark drafters' input, its last kHring rows).
  bool holds_position(int pos) const;
  double round_wait_us = 0;            // moving average of the waits for round results
  double round_kept = 1;               // moving average of the rows a round committed
  cudaEvent_t idle_ev = nullptr;       // recorded to wait for the stream without spinning
  cudaEvent_t ready_ev = nullptr;      // everything queued on the stream: a batch round waits for it (launch_batch)
  struct Meta {  // per round slot: the committed rows of the round that started from it
    bool valid = false;
    int start = 0, rows = 0;
    int rope_delta = 0;
  } meta[FLYX_ROUND_SLOTS];

  bool graphs = true;
  bool residency_request_open = false;
  // A round's graph per plan and round flags (penalties, relaxed verification, strata phase, adaptive mode, the
  // head's choice).  Whole-round graphs store a single `exec` with `segs` empty; segmented decode-dense-ring rounds
  // store per-segment execs (and 1-node eager CPU-MLP cuts) in `segs` with `exec` null.
  struct RoundGraph {
    struct Segment {
      cudaGraphExec_t exec = nullptr;  // null iff eager_cpu_mlp == true
      size_t begin = 0, end = 0;
      bool ring_turn = false;          // decode_dense_turn for the first node's block goes before this segment
      bool eager_cpu_mlp = false;      // true: 1-node [begin, begin+1) MlpBlock executed eagerly via execute_dense_cpu_mlp
      bool has_x_post = false;         // static x_cur selector for eager_cpu_mlp (false: v.b.x, true: v.b.post_out)
    };
    cudaGraphExec_t exec = nullptr;
    std::vector<Segment> segs;
    int copy_prefix = 0;          // positions transferred by fixed-size H2D nodes captured in this graph
    size_t bytes = 0;             // what it takes at most (graph_size), in graph_held
    unsigned long long used = 0;  // its last launch's seq_no
    uint64_t gather_gen = 0;      // opened_epoch when this graph was captured
    uint64_t expert_base_epoch = 0;
    uint64_t restart_gen = 0;     // the session's restart_gen when this graph was captured
    uint64_t layout_gen = 0;      // the model's layout_gen when this graph was captured

    cudaError_t destroy_checked() noexcept {
      cudaError_t err = cudaSuccess;
      if (exec) {
        const cudaError_t e = cudaGraphExecDestroy(exec);
        if (err == cudaSuccess && e != cudaSuccess) err = e;
        exec = nullptr;
      }
      for (Segment& seg : segs) {
        if (seg.exec) {
          const cudaError_t e = cudaGraphExecDestroy(seg.exec);
          if (err == cudaSuccess && e != cudaSuccess) err = e;
          seg.exec = nullptr;
        }
      }
      segs.clear();
      return err;
    }

    void destroy() noexcept { (void)destroy_checked(); }
  };
  std::map<std::pair<const flyx_plan*, int>, RoundGraph> graph;
  // How its last round's head chose (greedy or sampled): the way the graphs prewarm_round_graph captures choose.
  flyx::cuda::ChooseBy last_choice = flyx::cuda::ChooseBy::greedy;
  // Bumped where the session's history is replaced (reset_state, a rewind to before its last rounds, a whole
  // snapshot_load) after it held one: its round graphs and its batch graphs captured before are captured again at their
  // next launch where a resource plan was published or cleared since their capture (graph_restarted).  A graph
  // captured in a session's last conversation and replayed in its next, after a long prompt's publishes, far past the
  // position it was captured at, lost the GPU's context under heavy expert offload with several sessions (illegal
  // address), though no epoch had moved (#431).  A prompt that runs on the bound layout publishes nothing: the
  // session's next rounds replay the graphs it has.
  uint64_t restart_gen = 0;
  // restart_gen at the last restart from a failed call (reset_state of a sequence whose state is unknown): what the
  // failure left bound is not known, so the graphs captured before it are captured again, a publish since or not.
  uint64_t failed_restart_gen = 0;
  // Its graphs' bytes and its shares of batch graphs, within its room.  Atomic: a batch graph dropped
  // by another batch's capture, on whatever thread drives that batch, gives its share back to every sequence it held.
  std::atomic<size_t> graph_held{0};
  unsigned long long graph_retry = 0;  // no capture before this seq_no: the last one found no room
  bool graph_short = false;            // a round ran without its graph for want of room (said once, verbose)
  flyx_graph_stats graph_stats{};      // its rounds from a graph and without, its captures, its graphs' parameters

  // Option profile=1: rounds run without graphs and every node is timed.
  struct Prof {
    double ms = 0;
    long calls = 0;
  };
  bool profile = false;
  std::map<std::string, Prof> prof;
  std::vector<cudaEvent_t> prof_ev;
  void print_profile();

  void release_mapped();  // runtime/tiers.cpp
  // Every stream of the sequence's own (null: it has none of the kind), its passes' first; all their work done.
  std::array<cudaStream_t, 12> streams() const {
    return {st, stage_lane.stream(), side.st, expert_side.st, ahead_side.st, gather_side.st, experts_in.st,
            experts_out.st, fold_side.st, qsa_side.st, qsa_lane.stream(), pass_lane.stream()};
  }
  void drain() const {
    for (cudaStream_t on : streams())
      if (on) CK(cudaStreamSynchronize(on));
  }
  ~flyx_seq() {
    for (cudaStream_t on : streams())
      if (on) cudaStreamSynchronize(on);
    if (profile) print_profile();
    for (auto e : prof_ev)
      if (e) cudaEventDestroy(e);
    for (auto& g : graph) g.second.destroy();
    graph.clear();  // release split executions before freeing the buffers they reference
    for (auto& e : ev)
      if (e) cudaEventDestroy(e);
    if (idle_ev) cudaEventDestroy(idle_ev);
    if (ready_ev) cudaEventDestroy(ready_ev);
    ple_prefetch.release();  // its reads into the session's host buffers end before those are freed
    if (capture_buf) {
      cudaFree(capture_buf);
      capture_buf = nullptr;
      capture_buf_bytes = 0;
    }
    if (lp_row_dev) {
      cudaFree(lp_row_dev);
      lp_row_dev = nullptr;
    }
    if (lp_ring_dev) {
      cudaFree(lp_ring_dev);
      lp_ring_dev = nullptr;
    }
    if (lp_ring_host) {
      cudaFreeHost(lp_ring_host);
      lp_ring_host = nullptr;
      lp_ring_host_dev = nullptr;
    }
    if (score_targets_dev) {
      cudaFree(score_targets_dev);
      score_targets_dev = nullptr;
    }
    if (score_out_dev) {
      cudaFree(score_out_dev);
      score_out_dev = nullptr;
    }
    score_cap_rows = 0;
    for (void* p : allocs) cudaFree(p);
    for (void* p : host_allocs) cudaFreeHost(p);
    release_host_pages();
    if (page_pinned_host) cudaFreeHost(page_pinned_host);
    if (paged_strata_vmm) {
      if (m) m->paged_session_ext_dev_bytes.fetch_sub(paged_strata_vmm_bytes, std::memory_order_relaxed);
      paged_strata_vmm.reset();
      paged_strata_vmm_bytes = 0;
      paged_strata_buf = nullptr;
    } else if (paged_strata_buf) {
      cudaFree(paged_strata_buf);
      paged_strata_buf = nullptr;
    }
    sparse_kv_fetcher.reset();
    demand_bufs.clear();
    release_mapped();
    flyx::cuda::destroy_side(side);
    if (expert_read) cudaEventDestroy(expert_read);
    flyx::cuda::destroy_side(expert_side);
    flyx::cuda::destroy_side(ahead_side);
    if (gather_gate) cudaEventDestroy(gather_gate);
    if (pass_counted) cudaEventDestroy(pass_counted);
    flyx::cuda::destroy_side(gather_side);
    flyx::cuda::destroy_side(experts_in);
    flyx::cuda::destroy_side(experts_out);
    flyx::cuda::destroy_side(fold_side);
    flyx::cuda::destroy_side(qsa_side);
    if (st) cudaStreamDestroy(st);
  }
  // dry: count the bytes the allocations would take, allocate nothing (seq_bytes).
  bool dry = false;
  // capture_only: a sequence whose rounds are captured, never run (graphs.cpp count_round_graphs): its device arena
  // one piece of physical memory under all its addresses (device_alias), not zeroed.
  bool capture_only = false;
  std::optional<flyx::cuda::CacheSplitStats> reported_visits{std::in_place};  // empty after a failed read
  // True when this sequence may bind its K/V and ShortConv planes to ObjectTable's paged objects, its session's own
  // (kv_slot_policy.h; decided once before dry-run + real allocation so both passes match).
  bool allow_paged_kv = true;
  // ABI 113: its layout's paged_kv (FLYX_PAGED_KV_*, take_method), and where alloc_state put each cache of kv[]
  // (FLYX_KV_HOME_*, paged/kv_slot_policy.h kv_home), which seq_kv_geometry reports.
  uint64_t session_id = 0;
  int paged_kv_mode = FLYX_PAGED_KV_LIVE;
  // The PagedRuntime::backing_epoch and highest active position [0, paged_backed_pos) at which every paged plane a
  // round of this sequence addresses was last found backed (bind_kv.h paged_round_backed); 0: not since it was built.
  // Only a positive check is remembered.
  uint64_t paged_backed_epoch = 0;
  int64_t paged_backed_pos = 0;
  std::vector<int8_t> kv_home;
  // Whether it bound any: its K/V planes, low-bit copy or ShortConv windows are ObjectTable's per-sequence objects,
  // which are bound by session ID.
  bool binds_paged_slots() const {
    for (const flyx::cuda::KvBuf& kb : kv)
      if (kb.paged_k_id >= 0 || kb.paged_v_id >= 0 || kb.paged_draft_id >= 0) return true;
    for (const flyx::cuda::ShortConvBuf& sc : sconv)
      if (sc.paged) return true;
    return false;
  }
  size_t dry_bytes = 0, dry_host_bytes = 0, dry_demand_bytes = 0;
  size_t dry_tier_bytes = 0;    // of dry_bytes: the tiers' device parts and the pool of copies and stagings, not the arena's
  size_t dry_mapped_bytes = 0;  // of dry_host_bytes: the K/V's host parts, mapped for the device only (tiered_alloc)
  size_t dry_pageable_bytes = 0;  // of dry_host_bytes: the K/V's pageable layers (pageable_alloc_raw), never pinned
  // Per-session slab arenas: sized in a dry pass so seq_new() does 1 cudaMalloc + 1 cudaHostAlloc instead of
  // 600+ per-layer driver calls (eliminates ~800 ms WDDM/WSL stalls when opening a concurrent session).
  size_t arena_dev_bytes = 0, arena_host_bytes = 0;
  unsigned char *dev_arena = nullptr, *host_arena = nullptr;
  size_t dev_arena_off = 0, dev_arena_cap = 0;
  size_t host_arena_off = 0, host_arena_cap = 0;
  // Lazy per-slot pinned host slabs for recurrent checkpoints: accounted in dry_host_bytes
  // upfront for budgeting, allocated on first checkpoint(c) so sessions that never fill all slots avoid
  // pinning hundreds of MB of host RAM at session creation.
  size_t ckp_slot_bytes = 0;  // a slot's most (checkpoint_slot_bytes)
  struct CkpBlock {
    unsigned char* at = nullptr;
    int positions = -1;  // the furthest checkpoint it has room for; -1: not laid out yet
    size_t bytes = 0;
  };
  std::vector<CkpBlock> ckp_blocks[FLYX_CHECKPOINTS];  // runtime/checkpoints.cpp: checkpoint_blocks
  // The blocks no slot holds, of each kind (a slot's block index): one a slot gave up for a wider one, kept for the next
  // checkpoint it has room for (checkpoints.cpp: ensure_checkpoint_block).  ckp_pinned: the bytes of every block,
  // in slots and spare, within the FLYX_CHECKPOINTS * ckp_slot_bytes dry_host_bytes counts.
  std::vector<std::vector<CkpBlock>> ckp_spare;
  size_t ckp_pinned = 0;
  // A checkpoint whose rings' sinks and windows are still the rings' alone (checkpoints.cpp: late_*): checkpoint()
  // copies the recurrent state at once and leaves the rings' part until something needs it in host memory, which a
  // reply seldom does.  `pos`: the checkpoint's position.  The rings hold what it keeps of them until a row at pos +
  // ckp_room is written (window_ring_keeps: the rounds and passes from pos write the slots past the window) or one
  // before pos, and no launch writes there while it is still to copy (late_before).
  struct LateCopy {
    bool on = false;
    int pos = 0;
  };
  LateCopy ckp_late[FLYX_CHECKPOINTS]{};
  // The rows every ring a checkpoint copies late holds beside its sink and its window (the fewest of them); -1: no
  // such ring.  Without one, or with a ring that has no room (0), every checkpoint is copied whole at once.
  int ckp_room = -1;
  // K/V positions [0, device_positions) in device memory, the rest in host memory: the caches whose
  // device part is shorter than the context are address ranges mapped from both (tiered_alloc), each with a view
  // whose rest is a device staging the caches of its role share (an attention reads one layer's at a time).
  int device_positions = INT32_MAX;
  // ABI 90: optional per-cache boundaries overriding the scalar `device_positions` / `copy_host` when non-empty.
  std::vector<int> device_positions_per_cache;
  std::vector<int> copy_host_per_cache;
  // How a round's attention reads the K/V (flyx_seq_layout::method): FLYX_KV_STRATA keeps a low-bit copy of every
  // position of the caches in tiers, `kv_bits` a value, and reads it with strata attention.
  int kv_method = FLYX_KV_READ_ALL, kv_bits = 0;
  // FLYX_KV_AUTO: a round's rows at positions below strata_from read every position, the rest the
  // copy; FLYX_KV_STRATA is strata_from 0.  strata_phase: which of the two a round launched now reads (the rows of the
  // rounds in flight are not known on the host yet, so a few rounds about the switch run both).
  int strata_from = 0;
  int strata_phase(int rows) const;
  // Forgets the pairs strata attention kept on the device: positions from the one set on may be
  // written again.
  void forget_hot();
  flyx::cuda::StrataScratch strata;
  // The rows strata holds: flyx_bmodel::round_rows when the session was built, every round plan being lowered before
  // the sessions (plan::build).  A wide round (past FLYX_MAX_ROWS) reads strata attention 16 rows at a time.
  int strata_rows = 0;
  void check_strata_rows(int rows) const {
    if (std::min(rows, FLYX_MAX_ROWS) > strata_rows)
      throw std::logic_error("cuda: a round of " + std::to_string(rows) + " rows past its session's strata scratch (" +
                             std::to_string(strata_rows) + " rows)");
  }
  size_t strata_lse_bytes = 0;  // device bytes of strata.lse (reused for head logits / sampling sort after layers)
  // Lazy standalone Strata scratch for paged kv_draft (0 bytes allocated while in Exact mode; allocated on first
  // activation of ObjectClass::kv_draft in sync_paged_kv_pointers and freed in ~flyx_seq).
  uint8_t* paged_strata_buf = nullptr;
  size_t paged_strata_buf_bytes = 0;
  std::unique_ptr<flyx::cuda::paged::PoolVmmBuf, flyx::cuda::paged::PoolVmmBufDeleter> paged_strata_vmm;
  size_t paged_strata_vmm_bytes = 0;
  flyx::cuda::StrataShape paged_strata;  // what it is sized for; nh 0: the paged runtime holds no copies
  std::unique_ptr<flyx::cuda::paged::SparseKvFetcher, flyx::cuda::paged::SparseKvFetcherDeleter> sparse_kv_fetcher;
  // Last decode-synced paged K/V, kv_draft, pageable-fetcher, strata-scratch, and ShortConv bindings on this sequence.
  // Updated ONLY inside sync_paged_kv_pointers (never by prefill's rebind_step_kv_pointers or
  // restore_fixed_kv_pointers), mirroring PagedWeightsState::last_decode_dense_bases so prefill pointer rebinds cannot
  // hide residency or pool transitions from CUDA graph invalidation (m->opened_epoch / s->n_tree_kv).
  struct PagedKvSyncState {
    struct KvEntry {
      const void* k = nullptr;
      const void* v = nullptr;
      const float* ks = nullptr;
      const float* vs = nullptr;
      bool paged_kv_host_read = false;
      const uint32_t* kq = nullptr;
      const uint32_t* vq = nullptr;
      const __half2* kqs = nullptr;
      const __half2* vqs = nullptr;
      bool paged_draft_host_read = false;
      bool pageable = false;
      int device_positions = 0;
      int page_ring_base = 0;
      int page_ring = 0;
      int page_safe = 0;
      const uint8_t* k_page = nullptr;
      const uint8_t* v_page = nullptr;
      const float* ks_page = nullptr;
      const float* vs_page = nullptr;
      const flyx::cuda::PageGatherCtx* page_ctx = nullptr;
      const flyx::cuda::PageGatherReq* page_req_host = nullptr;
      const flyx::cuda::PageGatherReq* page_req_dev = nullptr;
      const int32_t* page_miss_count_host = nullptr;
      const int32_t* page_miss_count_dev = nullptr;
      const int32_t* page_miss_map = nullptr;
      const uint8_t* page_bounce_kv_host = nullptr;
      const uint8_t* page_bounce_kv_dev = nullptr;
      const float* page_bounce_scale_host = nullptr;
      const float* page_bounce_scale_dev = nullptr;
      int page_max_misses = 0;
      bool operator==(const KvEntry&) const = default;
    };
    bool valid = false;
    std::vector<KvEntry> kv;
    std::vector<const float*> sconv_wins;
    const flyx::cuda::PageDrainLayer* page_drain_dev = nullptr;
    std::vector<int> page_layers;
    const uint8_t* paged_strata_buf = nullptr;
    size_t paged_strata_buf_bytes = 0;
    int strata_rows = 0;
    bool operator==(const PagedKvSyncState&) const = default;
  };
  PagedKvSyncState paged_kv_sync;
  // Per-sequence demand-paged VMM buffers for kv_cap-scaled unpaged device state (QSA IndexBuf::groups /
  // group_scales, plain-arena linear KvBuf planes > 1 VMM granule): VA reserved once at seq_new, committed on
  // demand as position grows and tail-unmapped on reset/rewind/restore/teardown.
  struct DemandBufDeleter {
    void operator()(flyx::cuda::VmmDemandBuf* p) const noexcept;
  };
  struct DemandBufEntry {
    std::unique_ptr<flyx::cuda::VmmDemandBuf, DemandBufDeleter> buf;
    size_t elem_stride = 0;  // bytes per logical slot
    int64_t max_slots = 0;   // maximum logical slots covered by the reserved VA
    int group = 1;           // position divisor (1 for linear KvBuf, ib.group for IndexBuf)
    int pad_slots = 0;       // extra trailing slots beyond ceil(pos / group) (e.g. 1 for IndexBuf)
    bool zero_on_grow = false;
  };
  // Declared before demand_bufs so their destructors can still debit this counter.
  std::atomic<size_t> demand_live{0};
  int64_t dry_demand_end = 0;
  std::vector<DemandBufEntry> demand_bufs;
  struct Mapped {
    unsigned long long va = 0, view = 0;
    size_t dev = 0, bytes = 0, va_bytes = 0, stage = 0;  // stage: the view's bytes past dev, its staging's
    std::vector<unsigned long long> dev_handles;         // the device part in pieces (tiers.cpp), at va and at view
    std::vector<unsigned long long> ring_handles;        // a pageable cache's device tail ring, in pieces, past it
    unsigned long long rest = 0;                         // the host part's handle
    int slot = -1;                                       // the staging the view maps past its device part
  };
  // A staging's size. 0: as large as a cache's host part. Else, with strata attention (FLYX_KV_STRATA
  // or AUTO), stage_window positions, and at least what a round reading the caches reaches past the device part
  // (stage_reach: auto's switch plus the rows of the rounds in flight); a prefill whose keys go past it reads them a
  // window at a time, carrying each row's softmax state in prefill_bufs.attn_state.
  int stage_window = 0, stage_reach = 0;
  std::vector<Mapped> mapped;
  struct Staging {
    int role = 0;    // 0 K, 1 V
    int parity = 0;  // two of a role and size: the next cache's positions are copied to one while an attention reads
                     // the other (KernelOptions::stage_ahead; one without)
    size_t bytes = 0;
    size_t offset = 0;  // in the pool
    size_t row = 0;     // bytes a position: the staging's start holds position device_rows on
    int device_rows = 0;
    float* scales = nullptr;  // FP8: the same positions' scales of its role, device memory
  };
  std::vector<Staging> staging;
  // The device pool: the stagings, and the copy's device home (KvBuf::kq_dev) when the caches in
  // tiers have a copy, one memory as large as the larger of the two (staging_bytes, copy_bytes), mapped twice: a pass
  // that reads the caches through the stagings runs with the copy at home in host memory, a round that reads only the
  // copy with it in the pool.  The copy lies at the pool's start, the stagings at its end, so they share no more than
  // they must.  pool_finish, after the caches: the pool and its mappings.  copy_home moves only what changed, on the
  // sequence's stream: to the pool (dev), the 16s of positions written since the copy last moved (copy_dirty_from on)
  // and what the stagings wrote over (their rows up to staged_to); to host memory, the positions written.
  std::vector<unsigned long long> pool_pieces;  // the pool's own memory, a piece of the granularity each
  unsigned long long pool_va = 0;
  size_t pool_bytes = 0, owned_pool_bytes = 0, staging_bytes = 0, copy_bytes = 0;
  // The copies in host memory: copy_host of the copies (flyx_seq_layout), spread over the layers. A round that reads
  // only the copy scans each a chunk of its splits at a time (CopyPlan) through the copy ring: one ring of
  // positions (ring_layout; copy_calendar.h) in the pool from copy_stage_off, after the copies on the device, sized for
  // copy_ring chunks (0: no copy in host memory) of copy_chunk_bytes at least, each the K and V codes and grids of
  // copy_chunk_positions positions of one copy.  At the full context a copy takes copy_chunks_cap chunks at most
  // (option strata_copy_chunks, copy_ring_geometry): 1 holds whole copies.
  int copy_host = 0, copies = 0, copy_ring = 0, copy_chunk_positions = 0, copy_chunks_cap = 0;
  size_t copy_chunk_bytes = 0, copy_stage_off = 0;
  // The chunks of a pass's copies in host memory: chunk c is splits [split[c], split[c + 1]) of the scan's and holds
  // positions [lo[c], hi[c]) (lo a multiple of 32), the keys those splits read at every position a launch made at
  // `anchor` can run at (kCopyPlanReach); positions before dma_end are copied ahead by DMA (0: by the stage kernel).
  struct CopyPlan {
    int anchor = -1, dma_end = 0, n = 0;
    int split[flyx::cuda::kStrataMaxChunks + 1] = {};
    int lo[flyx::cuda::kStrataMaxChunks] = {}, hi[flyx::cuda::kStrataMaxChunks] = {};
  };
  CopyPlan copy_plan;
  // The fewest chunks of the scan's `splits` (a power of two) whose keys every launch made at `anchor` reads, at
  // contexts of `cap` positions, take `positions` positions each at most; the pass's (copy_for) for rounds launched
  // at committed prefix `anchor`; what attention_strata reads a copy in host memory through.
  static CopyPlan plan_copy_chunks(int cap, int splits, int positions, int anchor);
  void plan_copies(int anchor);
  void copy_chunks(const flyx::cuda::KvBuf& kb, const flyx::cuda::DevParams* P, int rows, cudaStream_t st,
                   flyx::cuda::StrataChunks* out);
  bool copy_pooled = false, copy_dev = false;
  int copy_dirty_from = 0, staged_to = 0;
  void pool_finish();
  void copy_home(bool dev);
  void copy_written(int from) { copy_dirty_from = std::min(copy_dirty_from, from); }
  void staged(int to) { staged_to = std::max(staged_to, std::min(to, cap)); }
  // `positions` x `row` bytes, rows [0, device_positions) in device memory and the rest in page-locked host memory,
  // one address range (runtime/tiers.cpp); a plain device allocation when every row fits there (view null).  Else
  // view is the range's view, mapping staging[slot] past its device rows.
  struct Tiered {
    void *at = nullptr, *view = nullptr;
    uint8_t* page = nullptr;  // pageable host backing when pageable == true (0 bytes WDDM pinned)
    int device_rows = INT32_MAX, slot = -1, stage_rows = INT32_MAX;  // stage_rows: positions its staging holds
    int page_ring_base = 0;   // first tail-ring slot (>= device_rows; +1 gap when dev % row != 0)
    int page_ring = 0;        // total GPU slots (page_ring_base + ring_tail) when pageable == true
    float* scales = nullptr;  // its staging's scales (scale_floats a position: FP8's KV heads; 0: none)
  };
  Tiered tiered_alloc(size_t positions, size_t row, int role, int parity, int scale_floats, bool pageable = false,
                      int ring_tail = 0, bool even_dev = false, int cache_dev_pos = -1);
  // Hybrid WDDM pinned + pageable host K/V overflow (runtime/tiers.cpp, runtime/kv_tier_plan.h).
  uint64_t pinned_budget = UINT64_MAX;  // sampled once per seq_size / seq_new_in so dry-run & real build agree
  size_t page_spill_vram = 0;           // extra VRAM headroom reserved in seq_size() for WDDM spill
  size_t page_spill_host = 0;           // extra host memory headroom reserved in seq_size() for WDDM spill
  bool page_spill_auto = false;         // seq_size() dry run under finite WDDM auto budget (graphs.cpp conservative)
  std::vector<std::pair<void*, size_t>> pageable_allocs;
  std::deque<flyx::cuda::PageGatherCtx> page_ctxs;  // stable pointers captured by cudaLaunchHostFunc graph nodes
  std::vector<int> page_layers;                     // kv[] indices backed by pageable host RAM
  std::vector<int> qsa_layers;                      // kv[] indices of QSA layers whose K/V is in host memory (KvBuf::qsa)
  flyx::cuda::KvRef qsa_spill;                      // their tiles' groups past the slots (QsaCache::spill), shared
  size_t index_scores_bytes = 0, index_select_scratch_bytes = 0;
  size_t qsa_spill_kv_bytes = 0, qsa_spill_scale_bytes = 0;
  size_t transient_pool_bytes = 0;                  // shared transient pool bytes without own.gathered
  // Lazy device staging for prefill activation capture (0 bytes when unused; freed in ~flyx_seq).
  void* capture_buf = nullptr;
  size_t capture_buf_bytes = 0;
  // Lazy logprobs ring & prefill scoring scratch (ABI 145; 0 bytes when unused; freed in ~flyx_seq).
  flyx_token_logprob* lp_row_dev = nullptr;
  flyx_token_logprob* lp_ring_dev = nullptr;
  flyx_token_logprob* lp_ring_host = nullptr;
  flyx_token_logprob* lp_ring_host_dev = nullptr;
  uint64_t lp_ring_seq[flyx::cuda::kRing]{};
  int32_t lp_ring_n[flyx::cuda::kRing]{};
  int32_t* score_targets_dev = nullptr;
  flyx_token_logprob* score_out_dev = nullptr;
  size_t score_cap_rows = 0;
  std::vector<flyx::cuda::QsaCtl> qsa_seen;         // their counts as qsa_collect last added them to the model's
  // The QSA caches' reuse distances since the last call, added to the model's (flyx_bmodel::qsa_reuse).
  void qsa_collect();
  // QSA layers' K/V in host memory (qsa_cache.cu): `committed` the position whose earlier positions are final, `pos`
  // the position the sequence goes on from (a rewind, a restore, a snapshot loaded): what host memory lacks of them
  // copied there, the cached groups from the earlier of the two on forgotten, the ring's window and the positions below
  // sink from `reload` on read back from host memory.  Then a snapshot reads (or a load wrote) host memory.
  void qsa_resync(int committed, int pos, int reload);
  // The positions [0, pos) of every QSA layer's K/V in host memory, final (after qsa_resync's copy).
  void qsa_settle(int pos);
  // A QSA layer's positions [lo, hi) between its device cells (`r`, where its passes write) and host memory, by
  // copies on stream `on` (the cells below sink in place, the others in the ring, to its end at a time).
  void qsa_copy(const flyx::cuda::QsaCache& c, const flyx::cuda::KvRef& r, int lo, int hi, bool to_host,
                cudaStream_t on);
  void qsa_copy_packed(const flyx::cuda::QsaCache& c, const flyx::cuda::KvRef& r, int lo, int hi, cudaStream_t on);
  void *qsa_enc_k = nullptr, *qsa_enc_v = nullptr;
  int qsa_enc_cap = 0;
  // A prompt pass's QSA rows go to host memory on qsa_side (attention.cpp; a session that runs passes has it), copies
  // qsa_join puts the session's stream after (when the pass ends, and before anything else touches those cells).
  flyx::cuda::SideStream qsa_side{};
  bool qsa_copying = false;
  void qsa_join() noexcept;
  // Cross-layer prefill staging for QSA layers' host K/V: qsa_stage_begin starts the first 1..2 layers' copies on
  // qsa_lane, each to a staging slot (i % slots), qsa_stage_wait synchronizes before attention, qsa_stage_after gives
  // the slot back and starts the next layer's copy while intervening layers run, qsa_stage_end joins the lane back.
  flyx::cuda::StageLane qsa_lane;
  std::vector<int> qsa_stage_order;  // the layers' kv[] indices
  bool qsa_round_dirty = false;
  unsigned long long qsa_staged_passes = 0, qsa_staged_bytes = 0;
  void qsa_stage_begin(std::vector<int> order, cudaStream_t st);
  void qsa_stage_copy(size_t item);  // of the order, to its slot
  bool qsa_stage_matches(int kv_idx) const {
    return qsa_lane.reading() && qsa_stage_order[qsa_lane.next()] == kv_idx;
  }
  int qsa_stage_slot() const { return int(qsa_lane.next() % size_t(m->qsa_stage_slots)); }
  void qsa_stage_wait(cudaStream_t st) { qsa_lane.wait(st); }
  void qsa_stage_after(cudaStream_t st);
  void qsa_stage_end(cudaStream_t st) noexcept;
  void* page_pinned_host = nullptr;                 // single mapped pinned allocation for gather bounce + round drain
  void* page_pinned_dev = nullptr;
  flyx::cuda::PageDrainLayer* page_drain_dev = nullptr;
  std::vector<flyx::cuda::PageDrainLayer> page_drain_host;
  void* pageable_alloc_raw(size_t bytes);
  void flush_page_prefill(int start, int n);
  // The same for one cache (kv index `idx`), where it is pageable: a layer-major pass's attention after each sub-pass.
  void flush_page_layer(int idx, int start, int n);
  void drain_page_host(unsigned long long seq, int pos, int n_tokens);
  void reload_page_ring(int pos);
  // True when an exact (non-strata-only) round reaches past any pageable layer's rounded device_positions:
  // stage_before() uses pageable cudaMemcpyAsync, which CUDA forbids inside stream graph capture.
  bool has_page_exact(int strata, int rows) const {
    if (page_layers.empty() || strata == flyx::cuda::kStrataAll) return false;
    const long long reach = (long long)position + in_flight_rows() + rows;
    for (int idx : page_layers)
      if (reach > kv[size_t(idx)].device_positions) return true;
    return false;
  }
  // The copies to the staging beside the pass (runtime/tiers.cpp). stage_begin, given what the pass's
  // attentions read through stagings in their order (a cache's views, or its copy in host memory),
  // forks the stage stream and starts the first one's copy of each staging there: the positions written before the
  // pass, while the layers before its attention run.  stage_before (copy_chunks for a copy's chunks), before an
  // attention, waits for its copy and copies the pass's own rows (all of them without stage_begin: a batch's pass);
  // stage_after marks the staging free and starts the copy of the next one that uses it; stage_end joins the stream
  // back.
  struct StageItem {
    int kv = -1;        // the cache (index in kv)
    bool copy = false;  // a chunk of its low-bit copy (copy_plan's `chunk`), else its views
    int from = 0;  // first position the staging kernel copies; for a copy's chunk, DMA handles those before it
    int to = 0, parity = -1;  // prefill window [from, to) at parity
    int chunk = -1;
    // A copy's chunk at ring position `at` (calendar::place), its own copy from position `dma_lo` on
    // (those before it the chunk before wrote, whose positions it continues in the ring).
    int at = -1, dma_lo = -1;
  };
  // Its events: a pair a staging (by k's index); with copies in host memory (copy_ring), a pair an item of the order.
  flyx::cuda::StageLane stage_lane;
  std::vector<StageItem> stage_order;
  // The copy ring's positions in its bytes (from copy_stage_off), and the pieces of the lane's copies (0: whole).
  flyx::cuda::calendar::Layout ring_layout{};
  size_t lane_piece = 0;
  // A copy of the lane in lane_piece pieces.
  void lane_copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t st) const;
  // A chunk's views at ring position `at`, addressed by position as the home is.
  flyx::cuda::StrataChunks::View ring_view(const flyx::cuda::KvBuf& kb, int at, int first) const;
  size_t stage_index(const StageItem& x) const {  // the staging an item that is no copy's chunk takes
    const flyx::cuda::KvBuf& b = kv[size_t(x.kv)];
    return size_t(x.parity >= 0 ? b.wslot[x.parity] : b.slot);
  }
  // A prefill's windows of a cache's keys: none when its stagings hold what it reads, else the ones
  // past the device part's whole 64s, of the stagings' positions each (the first starts at window_from).
  int windows(const flyx::cuda::KvBuf& kb, int rows) const;
  // Whether the caches keep every position in device memory at any capacity: the layout's (no GPU/host split, which
  // the engine chooses once for a load and gives every session it opens), so no prompt pass of any of the load's
  // sessions reads its keys in windows.
  bool kv_on_device() const { return device_positions == INT32_MAX && device_positions_per_cache.empty(); }
  int window_from(const flyx::cuda::KvBuf& kb) const {
    return kb.device_positions / flyx::cuda::kFlashWindowAlign * flyx::cuda::kFlashWindowAlign;
  }
  int window_len(const flyx::cuda::KvBuf& kb) const {
    return kb.stage_rows / flyx::cuda::kFlashWindowAlign * flyx::cuda::kFlashWindowAlign;
  }
  // Before a window's attention: its copy (made ahead, or now) done and the pass's rows in it copied; the KvRef the
  // attention reads its keys through.
  flyx::cuda::KvRef window_before(const flyx::cuda::KvBuf& kb, int w0, int w1, int rows, cudaStream_t st);
  void window_stage(const flyx::cuda::KvBuf& b, int w0, int w1, int parity, int rows, flyx::cuda::KvStagePart part,
                    int blocks, cudaStream_t st) const;
  // A small pass (a prefill's last rows, a short message) whose keys go past the stagings reads host memory where it
  // is: its round kernel reads each key once, at the bus's speed.
  bool reads_direct(const flyx::cuda::KvBuf& kb, int rows, bool round) const {
    return kb.vk && !kb.pageable && !round && rows <= FLYX_MAX_ROWS && (long long)position + rows > kb.staged_cap();
  }
  void stage_begin(std::vector<StageItem> order, cudaStream_t st);
  void stage_ahead(const StageItem& x);  // what the item's attention reads that was written before the pass
  void stage_wait(const flyx::cuda::KvBuf& kb, bool copy, cudaStream_t st);
  void stage_before(const flyx::cuda::KvBuf& kb, int pos_add, int span, cudaStream_t st);
  void stage_after(const flyx::cuda::KvBuf& kb, cudaStream_t st);
  void stage_end(cudaStream_t st);
  void create_stage_lane();
  std::vector<void*> host_allocs;
  // The host arena where the driver's own allocation was refused (host_arena_alloc): pages of the process's own,
  // registered mapped; freed with host_allocs (release_host_pages).
  std::vector<std::pair<void*, size_t>> host_pages;
  // The host arena: `bytes` of zeroed page-locked host memory the device reads in place (mapped), freed with the
  // sequence.  Throws OutOfHostMemory where the driver refuses it, leaving nothing of the refused calls behind
  // (runtime/tiers.cpp).
  void* host_arena_alloc(size_t bytes);
  void release_host_pages();  // runtime/tiers.cpp
  // Small pinned host staging, mapped into the device's address space (a kernel writes the result ring there:
  // ring_publish); not counted in dry_host_bytes; freed with host_allocs.
  template <class T>
  T* pinned_alloc(size_t n) {
    const size_t bytes = flyx::cuda::size_mul(n, sizeof(T));
    const size_t aligned = flyx::cuda::checkpoint_align(bytes);
    if (dry) {
      arena_host_bytes = flyx::cuda::size_add(arena_host_bytes, aligned);
      return reinterpret_cast<T*>(uintptr_t(256));
    }
    if (bytes == 0) return nullptr;
    if (host_arena && aligned <= host_arena_cap - host_arena_off) {
      unsigned char* p = host_arena + host_arena_off;
      host_arena_off += aligned;
      return reinterpret_cast<T*>(p);  // zeroed once with the arena
    }
    void* p = nullptr;
    host_allocs.reserve(host_allocs.size() + 1);
    CK(flyx::cuda::cuda_alloc_pinned(&p, bytes, cudaHostAllocMapped));
    host_allocs.push_back(p);
    return static_cast<T*>(p);
  }
  // Page-locked host memory, zeroed: state the session copies to and from the device now and then and no kernel
  // reads in a round (the checkpoints). Not in dry_bytes (the device's budget).
  template <class T>
  T* host_alloc(size_t n) {
    const size_t bytes = flyx::cuda::size_mul(n, sizeof(T));
    const size_t aligned = flyx::cuda::checkpoint_align(bytes);
    if (dry) {
      dry_host_bytes = flyx::cuda::size_add(dry_host_bytes, aligned);
      arena_host_bytes = flyx::cuda::size_add(arena_host_bytes, aligned);
      return reinterpret_cast<T*>(uintptr_t(256));
    }
    if (bytes == 0) return nullptr;
    if (host_arena && aligned <= host_arena_cap - host_arena_off) {
      unsigned char* p = host_arena + host_arena_off;
      host_arena_off += aligned;
      return reinterpret_cast<T*>(p);  // zeroed once with the arena
    }
    void* p = nullptr;
    host_allocs.reserve(host_allocs.size() + 1);
    CK(flyx::cuda::cuda_alloc_pinned(&p, bytes, cudaHostAllocDefault));
    std::memset(p, 0, bytes);
    host_allocs.push_back(p);
    return static_cast<T*>(p);
  }
  template <class T>
  T* alloc(size_t n, const std::source_location& where = std::source_location::current()) {
    const size_t bytes = flyx::cuda::size_mul(n, sizeof(T));
    const size_t aligned = flyx::cuda::checkpoint_align(bytes);
    if (dry) {
      dry_bytes = flyx::cuda::size_add(dry_bytes, aligned);
      arena_dev_bytes = flyx::cuda::size_add(arena_dev_bytes, aligned);
      return reinterpret_cast<T*>(uintptr_t(256));
    }
    if (bytes == 0) return nullptr;
    if (dev_arena && aligned <= dev_arena_cap - dev_arena_off) {
      unsigned char* p = dev_arena + dev_arena_off;
      dev_arena_off += aligned;
      flyx::cuda::audit::extent(p, aligned, "session arena", where);
      return reinterpret_cast<T*>(p);  // zeroed once with the arena on st
    }
    allocs.reserve(allocs.size() + 1);
    void* p = flyx::cuda::device_malloc(bytes, where);
    allocs.push_back(p);
    CK(cudaMemsetAsync(p, 0, bytes, st));  // through the session's stream (runner.cpp: set_params)
    return static_cast<T*>(p);
  }
};

// Whether a graph captured at a session's restart_gen and the model's layout_gen is captured again for a restart: the
// session restarted since, and a resource plan was published or cleared since (#431's replay followed a long prompt's
// publishes) or the restart followed a failed call.  A restart whose prompt ran on the bound layout replays the graphs
// the session has.
inline bool graph_restarted(const flyx_seq* s, uint64_t restart_gen, uint64_t layout_gen) {
  return restart_gen != s->restart_gen &&
         (layout_gen != s->m->layout_gen.load(std::memory_order_relaxed) || s->failed_restart_gen > restart_gen);
}

namespace flyx::cuda {

template <class B>
const B& block(const flyx_bmodel* m, int i) {
  return std::get<B>(m->blocks[size_t(i)]);
}
template <class B>
B& block(flyx_bmodel* m, int i) {
  return std::get<B>(m->blocks[size_t(i)]);
}

// The rows a pass works on: their buffers and leading dimensions, and the launch (the stream, the
// scratch the GEMM inputs are staged in).  A sequence's pass works on its own (rows_of); a round of several
// sequences runs its shared parts on the batch's rows and each sequence's own parts on that sequence's slice, all
// on the batch's stream.
struct RowView {
  RowBufs b;
  float* logits = nullptr;  // the head's rows, vocab floats each
  int ld_proj = 0, ld_act = 0, ld_feats = 0, ld_ckv = 0, ld_lora = 0;
  Launch L{};
};
// The sequence's row buffers (its own when bufs is null, or the prefill buffers it borrows), on its stream.
RowView rows_of(flyx_seq* s, RowBufs* bufs = nullptr);

// Deferred post-sublayer ShortConv + residual update fused into the next sublayer's AttnRes + RMSNorm in rounds.
struct PendingPostConv {
  const float* post_raw = nullptr;
  const float* conv_w = nullptr;
  int sconv = -1, ch_off = 0, conv = 0;
  bool res_push = false;
};

struct PagedRowState;

// x as the node before a block left it for that block's first GEMM on it, beside x's float32 rows or in their place.
struct StagedX {
  bool rows = false;      // in L.scratch: the 8-bit round layout (q8), else the skinny and prefill kernels' split
  bool q8 = false;
  bool moe_q8 = false;    // in rv.b.moe_sc: the contiguous 8-bit expert layout (moe_mins: with its minima)
  bool moe_mins = false;
  // In L.scratch's q8 and row_scale, per-row INT8, for the GDN or squared-ReLU MLP right after an HC READ
  // (gemm_blocks_i8_row_staged): x's float32 rows are then not written, and the body overwrites them unread.
  bool i8_row = false;
};

// Pass-local host counters for Inkling-2 Block Attention Residuals / loop passes (compile-time constants per node,
// safe during CUDA graph capture).
struct ResState {
  int res_n = 0, prelude_n = 0, loop_n = 0;
  float* x_cur = nullptr;              // active residual buffer (rv.b.x or rv.b.post_out)
  PagedRowState* paged_rows = nullptr;  // Class 5 zero-copy streaming-arena / fixed-VA bank state (prefill)
  PendingPostConv pending{};         // deferred post_conv to fuse into next sublayer
  bool expert_work = false;          // this pass forked onto expert_side and must rejoin before leaving capture
  bool ahead_work = false;           // ... onto ahead_side, likewise
  // The layers whose expert cache copies this pass forked onto experts_in and experts_out, likewise (settle_experts).
  std::vector<const flyx::cuda::ExpertCacheTables*> experts_moving;
  bool fold_work = false;            // ... onto fold_side (a commit's ShortConv windows), likewise
  // forward_nodes' round on a session with PLE rows off the device: its embedding begins their reads (begin_round),
  // and the pass's end joins any it did not use (end_pass), so that a capture ends joined.
  bool ple_fetch = false;
  // An HC SCATTER of x left for the norm of the HC MIX or COLLAPSE or the PLE block after it, which does both in one
  // launch; any other node first writes it (flush_pending_hc_scatter).
  struct PendingHcScatter {
    int streams = 0, hidden = 0;
    float* wide_copy = nullptr;  // the streams written here too
    explicit operator bool() const { return streams > 0; }
  };
  PendingHcScatter pending_hc_scatter{};
  // A static HC WRITE of x left for the following READ (hc_write_read). Within a step its vectors
  // belong to the layer. Across layer-major steps carry_hc_write saves them with the sub-pass.
  // Any other node first writes it (flush_pending_hc_write).
  struct PendingHcWrite {
    const float* w = nullptr;  // [streams]
    const float* r = nullptr;  // [streams]: the retention's diagonal
    int streams = 0, hidden = 0;
    explicit operator bool() const { return w != nullptr; }
  };
  PendingHcWrite pending_hc_write{};
  // Deferred MoE routed weighted sum + scalar-gated shared expert add (decode rounds, hidden <= 2048): fused into the
  // immediately following HC scatter (hc_moe_scatter) or HC scatter+rmsnorm (hc_moe_scatter_rmsnorm).
  struct PendingMoeSumShared {
    const float* down_buf = nullptr;
    const float* ew = nullptr;
    const float* moe_input = nullptr;
    const float* shared_router = nullptr;
    const float* shared_expert = nullptr;
    int top_k = 0;
    int hidden = 0;
    // The last kernel on the pass's stream is the routed experts' down projection, which waits before it triggers
    // (the shared expert on the side stream), and BackendOptions::scatter_ahead is on: hc_moe_scatter_rmsnorm's
    // inputs_ahead.
    bool inputs_ahead = false;
    explicit operator bool() const { return down_buf != nullptr; }
  };
  PendingMoeSumShared pending_moe_sum{};
  StagedX x_staged{};  // for the block right after the node that staged it, which takes it (take_staged)
  const AttnBlock* normed = nullptr;  // the attention whose norm's 8-bit rows the node before it wrote (moe_layer)
  void clear_staged() {
    x_staged = {};
    normed = nullptr;
  }
  // A prefill pass of more than FLYX_MAX_ROWS rows whose program reads its streams only through the bf16 launchers of
  // the HC and PLE blocks and HC-mean taps (hc_wide16_pass, decided at its FLYX_HC_EXPAND): RowBufs::hc_wide holds
  // them in bf16, [rows][streams][hidden] from its first byte (half its floats), until the pass ends.
  bool hc_wide16 = false;
  // Set by forward_nodes ahead of each node: the node after it runs in the same step (step_spans.h), so what this
  // node leaves in the step's workspace (L.scratch, the MoE overlay) is still there when it runs.
  bool next_in_step = false;
  // A prefill MoE's routed pairs (binary16, in the step's MoE overlay) and its shared expert, left by moe_layer for the
  // FLYX_HC_SCATTER right after it in the same step (hc_moe_scatter: the sum folded into the streams, no residual round
  // trip).  Any other node first materializes the sum into x (flush_pending_hc_scatter: moe_sum_slots_shared).
  struct PendingMoeSum {
    bool active = false;
    const float* slots = nullptr;   // down_buf (moe_sum_slots_shared's check)
    const __half* down16 = nullptr; // [rows][top_k][hidden]
    const float* ew = nullptr;      // [rows][top_k]
    const float* input = nullptr;   // [rows][hidden]: the MoE's input (x itself: x == input)
    const float* router = nullptr;  // [hidden]: the shared expert's gate
    const float* expert = nullptr;  // [rows][hidden]: the shared expert's output
    float* x = nullptr;             // [rows][hidden]: where the sum belongs
    int rows = 0, top_k = 0, hidden = 0;
  } pending_moe{};
};

struct CaptureHookDev {
  int32_t block = -1;
  int32_t proj = FLYX_PROJ_NONE;
  int32_t in_dim = 0;
  int32_t out_dim = 0;
  float* in_dev = nullptr;   // [n_matched, in_dim] if want_in, else nullptr
  float* out_dev = nullptr;  // [n_matched, out_dim] if want_out, else nullptr
  float* in_host = nullptr;  // caller in_dst + k_lo * in_dim if want_in
  float* out_host = nullptr; // caller out_dst + k_lo * out_dim if want_out
};

struct CaptureSubSlice {
  const int32_t* src_rows = nullptr;  // device [n_rows]: local row index within this sub-pass
  const int32_t* dst_rows = nullptr;  // device [n_rows]: destination row index within [0, n_matched)
  int32_t dst_off = 0;                // contiguous offset in [0, n_matched) (dst_rows[i] == dst_off + i)
  int32_t n_rows = 0;
};

struct CaptureRun {
  int32_t k_lo = 0;
  int32_t n_matched = 0;
  std::vector<CaptureHookDev> hooks;
  std::vector<CaptureSubSlice> subs;
  std::unordered_map<int32_t, std::vector<size_t>> by_block;

  bool has_block(int32_t blk) const { return blk >= 0 && by_block.find(blk) != by_block.end(); }
  const CaptureSubSlice& slice(int sub) const { return subs[size_t(sub >= 0 ? sub : 0)]; }
  template <class Fn>
  void for_each(int32_t blk, int32_t proj, Fn&& fn) const {
    const auto it = by_block.find(blk);
    if (it == by_block.end()) return;
    for (size_t idx : it->second)
      if (hooks[idx].proj == proj) fn(hooks[idx]);
  }
  bool wants_out(int32_t blk, int32_t proj) const {
    bool yes = false;
    for_each(blk, proj, [&](const CaptureHookDev& h) { yes = yes || h.out_dev != nullptr; });
    return yes;
  }
};

struct ScoreRun {
  const int32_t* targets_host = nullptr;  // [rows] host targets (-1 = skip row)
  const int32_t* targets_dev = nullptr;   // [rows] device targets
  flyx_token_logprob* out_dev = nullptr;  // [rows] device output
  int rows = 0;
  int top_logprobs = 0;
};

struct BatchPass;
struct Pass {
  flyx_plan* p;
  flyx_seq* s;
  int rows;              // target rows in this pass
  bool round;            // round (else prefill)
  bool sample_last;      // prefill: head on the last row
  bool pen = false;      // the request has a penalty: the head's logits are penalized before the choice
  bool relaxed = false;  // the request asks for relaxed acceptance (a round with drafts)
  // The head's choice: both ways (each kernel returns early where G chooses the other), or a narrow round's
  // request's alone (greedy or sampled: its graph's key says which) where it screens no head held as planes.
  ChooseBy choose = ChooseBy::either;
  // A drafted round with no penalty, relaxed acceptance or logprobs and at least one verification branch
  // of at most kHeadScreenRows rows. Only those branches can screen a head held as planes (HeadBlock::screen).
  // The graph includes full scoring for requests that need it (head_screen_logits).
  bool screen = false;
  bool draft_conf = true;  // s->draft_prob / s->draft_margin were written by this round's drafter
  int strata = 0;        // a round's attention over the caches with a copy (flyx_seq::strata_phase): kStrataNone,
                         // kStrataAll, kStrataBoth
  int accept_width = -1; // override p->width for FLYX_NODE_ACCEPT inside adaptive verify branches (-1: p->width)
  // Multimodal prefill_ex overrides (device pointers; null/0 on pure-text passes and all rounds).
  const float* embeds = nullptr;
  const int32_t* embed_rows = nullptr;
  int n_embeds = 0;
  const int32_t* pos_3d = nullptr;
  const int32_t* mtp_pos_3d = nullptr;
  RowView v{};           // the rows it works on (rows_of(s) for a sequence's own pass)
  // A round of a sequence that keeps its taps (flyx_seq::KeptTaps): its context step keeps its rows' taps, and it
  // first runs the step on the kept rows of the last kept_chunks * kept_rows positions (a round that drafts from the
  // block: one chunk of min(FLYX_MAX_ROWS, rows) rows; settle_kept: those it gives).
  bool keeps_taps = false;
  int kept_chunks = 0;
  int kept_rows = FLYX_MAX_ROWS;
  // A drafted chain round of a sequence whose gated delta nets fold in two launches (fold_ahead option): beside its
  // drafting it runs the fold the round before it left (gdn_fold_due on flyx_seq::fold_side, joined before its
  // target's first node), and leaves its own to the next (its accept sets P->fold_due); its commit folds its ShortConv
  // windows on fold_side, beside its context step.
  bool fold_ahead = false;
  ResState* res = nullptr;  // pass-local AttnRes / loop bank counters (stack-owned by forward_nodes)
  const MoeBlock* next_moe = nullptr;       // the MoE right after this node (forward_nodes): its L2 warm-up
  const RelAttnBlock* next_attn = nullptr;  // the attention right after this node: its L2 warm-up
  const Block* next_block = nullptr;        // immediate next RUN node's block (forward_nodes, forward_layer_major): cross-node staging / HC scatter fusion
  bool next_fused = false;                  // whether that next node uses a fused override
  BusBill* audit = nullptr;
  // A round of several sequences whose every row this pass holds (run_batch's pass of the layers that run row by row
  // on the model's stack of a shared round, regions/layers.h SharedRows::all): what reads or writes a sequence's own
  // state runs for each of its sequences on its rows.  Null: a pass of one sequence, s, or run_batch's own pass of
  // every row (its branches for a block of per-layer inputs, an MLP and a MoE block).
  const BatchPass* batch = nullptr;
  // A layer-major pass's sub-pass (LayerMajor): its index and the pass's count; -1 and 0 for a pass of its own.
  int sub = -1, subs = 0;
  int enclosing_rows = 0, enclosing_position = 0;  // the pass's attention reduction, shared by its sub-passes
  // A layer-major pass's multimodal rows (prompt_pass.cpp): sub-pass j's embeds are [embed_lo[j], embed_lo[j + 1]) of
  // embeds, their rows (embed_rows) counted from the sub-pass's first row; null where the pass has none.
  const int* embed_lo = nullptr;
  // forward() of a layer-major pass on a session with pageable K/V ran its sub-passes one after the other and moved
  // each one's rows to host memory itself (flush_page_prefill): the caller's flush of the pass is done.
  bool* pages_flushed = nullptr;
  const AttnBlock* next_fused_attn = nullptr;  // the attention right after this node, on its fused producers
  // A prefill pass the plan returns to the decode layout after (flyx_prefill_input::return_to_decode, ABI 112): only
  // it starts the tail-of-pass decode preload.  False for every other pass, probes and calibration included.
  bool return_to_decode = false;
  uint64_t* direct_expert_epoch = nullptr;  // shared by every branch of a round graph during capture
  const CaptureRun* capture = nullptr;      // prefill activation capture (null: disabled, zero overhead)
  const ScoreRun* score = nullptr;          // prefill teacher-forcing scoring (null: disabled, zero overhead)
  bool want_logprobs = false;               // compute logprobs_rows + gather_accepted_logprobs (ABI 145)
  int cur_block = -1;                       // current FLYX_NODE_RUN block index (set by pass.cpp)
  // A latent MoE whose router, routing and expert-cache copies this pass launched as its side rows were written
  // (moe_route_ahead), before the mixer that comes first in its layer: its moe_layer takes them as they are.
  const MoeBlock* routed_ahead = nullptr;
  int width() const { return accept_width >= 0 ? accept_width : p->width; }
  bool reads_copy(const KvBuf& kb) const { return round && kb.kq && strata != kStrataNone; }
  bool reads_cache(const KvBuf& kb) const { return !reads_copy(kb) || strata == kStrataBoth; }
  // The copy alone: a copy in host memory read through its staging.
  bool reads_copy_only(const KvBuf& kb) const { return reads_copy(kb) && strata == kStrataAll; }
};

// Whether the description keeps the rules of backends/common/abi_checks.h (HC READ and WRITE's, the gated delta
// product's, DSA's, squared ReLU's, the latent experts', side rows', the bias on the logits', the MTP layers' and
// FLYX_ACT_F32's, in cpu_ref's order), which open checks before anything else reads the description; *why: the
// refusal of the first rule it breaks.
bool keeps_mode_rules(const flyx_model_desc& d, std::string* why);
// Metadata-only skeleton bind: shapes blocks/states and binds only non-paged fixed blocks (0 target
// weight I/O); paged weight objects are materialized directly from disk at phase=2.
void bind_skeleton(flyx_bmodel* m, const flyx_model_desc& d);
// Maximum gather bounce bytes across mapped or paged MoE layers.
size_t paged_gather_bytes(const flyx_bmodel* m, int pairs);
// Whether MoE block f's prompt passes copy the experts they route to off the device, as far as the model and the
// options decide it (flyx_backend_api::cold_layer_caps' FLYX_COLD_CAP_PASS_GATHER): option pass_gather, paged experts
// in one gate|up matrix without biases or adapters, and GEMMs the prompt MMQ kernel runs for every bank with float32
// down pairs (moe_pass_mmq_weights, moe_blocks_pairs16).
bool paged_pass_gather_layer(const flyx_bmodel* m, const MoeBlock& f);
// Whether MoE block f's prompt passes read every expert through the group tables, as far as the model and the options
// decide it: paged experts without adapters, whose GEMMs are the prompt MMQ kernel's (moe_pass_mmq_weights) or
// NVFP4's without biases, the MXFP4 pass kernel's, or bf16 rows'.  A pass on a decode layout finds the experts its
// rounds moved, and stages the pageable groups its rows route to, in those tables alone (MoeRun::paged_experts).
bool paged_pass_reads_tables(const flyx_bmodel* m, const MoeBlock& f);
// Whether a prompt pass of `rows` rows on MoE block f copies its experts off the device into its sequence's ring
// (regions/paged_pass_gather.h), as far as the model, the options and the bound layout decide it:
// paged_pass_gather_layer, more than FLYX_MAX_ROWS rows, and experts the layout leaves off the device that the GPU
// reads in place through the group tables.  MoeRun adds what a pass decides (the grouped kernels it takes, the ring's
// room: paged_pass_gather_refusal).  sizing, a sequence's ring: every layer paged_pass_gather_layer admits, whatever
// layout is bound, for a prompt's layout may move experts the decode layout keeps off the device.
bool paged_pass_gathers(const flyx_bmodel* m, const MoeBlock& f, int rows, bool sizing = false);
// The ring a sequence's prompt passes of up to `rows` rows gather their experts off the device into: the plan's ranks
// and gathered ids, and two halves of a wave's copies, each about kPassGatherHalfBytes (at least one copy) of the
// layers paged_pass_gathers admits for the sizing; 0 where it admits none.
constexpr size_t kPassGatherHalfBytes = size_t(32) << 20;
size_t paged_pass_gather_bytes(const flyx_bmodel* m, int rows);
// Resolve placement from the representation the loader uploads. Optionally report resident bytes and vision weights.
int resolve_vision_device(const flyx_model_desc& desc, const BackendOptions& opt, uint64_t free_vram,
                          uint64_t* resident_bytes, std::vector<char>* vision_weights = nullptr);
// The host bytes a position of the target's hosted QSA layers takes under these options (ABI 129:
// flyx_backend_api::qsa_host_bytes_per_position): pure host, no device.
int qsa_host_bytes_per_position(const flyx_model_desc* desc, const flyx_open_options* opts, uint64_t* out_bytes);

// loader/weights.cpp
bool want_sign_head(const HeadBlock& h, const BackendOptions& o);
bool build_sign_head_into(flyx_bmodel* m, const bf16* w, const BlockMat* wb, int N, int K, uint32_t* dst_bits,
                          bf16* dst_scales, bool to_device, const char* what, const Lin* fp4 = nullptr);

// regions/linear.cpp (gemm and gemm_presplit above)
void draft_logits(const HeadBlock& h, const float* x, int ldx, float* y, int rows, const Launch& L);

// regions/supported.cpp, plan.cpp, nodes.cpp and pass.cpp: which blocks the kernels take, the block a node runs, the
// implementation lower() picks for it, and running a plan's nodes.
bool supported(const flyx_bmodel* m, const Block& b, std::string* why);
// The end of a refusal of a shape that a release build, which has the kernels of the released models' shapes alone
// (FLYX_TUNE_CANDIDATES off), may leave out.  tests/CMakeLists.txt skips a tiny model's test by these words.
inline const char* more_shapes() {
  return FLYX_TUNE_CANDIDATES ? "" : "; this build has the released models' shapes, -DFLYX_TUNE_CANDIDATES=ON more";
}
bool kernel_limits(const flyx_model_desc& d, int* prefill_launch_rows, std::string* why);
const Block* block_of(const flyx_bmodel* m, const flyx_node& n, std::string* err);
const RegionImpl* resolve(const flyx_bmodel* m, const flyx_node& n, const Block* b, int max_rows);
extern const RegionImpl kGeneric;  // every node's generic implementation
std::string node_name(const flyx_node& n, const Block* b);
void forward(const Pass& ps, int copy_prefix = 0);
void forward_target(const Pass& ps, int copy_prefix = 0);
// One segment [begin, end) of a segmented decode round (runtime/runner.cpp): disables internal DecodeDenseRoundGuard,
// bounds lookahead strictly to `end`, flushes all deferred ResState work and side streams before returning, and carries
// only {x_cur, res_n, prelude_n, loop_n} across segments in *carry (resume = false on the first segment, true after).
void forward_segment(const Pass& ps, size_t begin, size_t end, int copy_prefix, ResState* carry, bool resume);
void draft_step_range(const Pass& ps, int start, int end);
// Whether the pass's layers move the experts their caches miss and give up on streams beside its own, until
// settle_experts: the pass's stream follows those copies, then the experts take their slots (ResState::experts_moving).
bool experts_move_beside(const Pass& ps);
void settle_experts(const Pass& ps);
// The context step on the rows a round of ps.s's own kept the taps of (flyx_seq::KeptTaps; Pass::kept_chunks,
// Pass::kept_rows), but the last `leave` positions, in the pass's row buffers before its own rows fill them;
// settle_kept: every such row but the last `leave`, out of a round.  beside: a round's on its side stream
// (KernelOptions::context_beside; flyx_seq::kept_beside), joined by the drafter's first attention or kept_context_join.
void kept_context(const Pass& ps, int leave = 0, bool beside = false);
// The round's context step joined on its stream where it runs beside the drafting and nothing has joined it yet.
void kept_context_join(const Pass& ps);
void settle_kept(flyx_seq* s, int leave = 0);
// The gated delta nets' fold the last round left (P->fold_due: gdn_fold_due) on st: a drafted round's, beside its
// drafting (Pass::fold_ahead).
void fold_left(flyx_seq* s, cudaStream_t st);
// fold_left on the sequence's stream where the last round launched left one (flyx_seq::fold_due), ahead of what reads
// the state (a prompt pass, a checkpoint, a rewind, a round of several sequences, a round that does not run it).
void settle_fold(flyx_seq* s);
void run_node(const Pass& ps, const flyx_node& n, const Block* b);  // the generic implementation of a node
bool generic_impl(const RegionImpl* r);                                // r is the generic one (not a fused override)
// The block node i runs with a fused override; null: with the generic implementation, or none (flyx_plan::run_block).
inline const Block* fused_block(const flyx_plan* p, size_t i) {
  return generic_impl(p->impl[i]) ? nullptr : p->run_block(i);
}
int lower(flyx_bmodel* m, const flyx_program* prog, flyx_plan** out);
void plan_free(flyx_plan* p);

// A round of several sequences: each sequence's pass (its plan, rows and head) on its slice of the
// batch's rows, and the batch's rows all together; one stream (regions/batch.cpp).
struct BatchPass {
  std::vector<Pass> seq;   // each sequence's pass; its view a slice of v
  std::vector<int> first;  // each sequence's first row in the batch
  RowView v;               // all the rows
  int rows = 0;
  uint64_t* direct_expert_epoch = nullptr;  // set during graph capture if any MoE layer baked direct group bases
  // A stack of relative-position attention: this round's tables (seq_tables), the host's copy and the device's,
  // FLYX_MAX_ROWS entries a ShortConv state.
  const RelSeq *seqs = nullptr, *seqs_dev = nullptr;
  // launch_batch sets rows_graph while it records the rows' pass as a graph of the rows alone, which the rounds of
  // other sequences launch too: nothing one sequence launches for itself may be in it.  It records one only where
  // the stack says the pass has nothing such (SharedStack::one_launch); what launches such a thing calls own_launch
  // first, which throws there (std::logic_error): the capture ends refused and launch_batch fails the round with it.
  bool rows_graph = false;
  void own_launch() const {
    if (rows_graph) throw std::logic_error("run_batch: a sequence's own launch in a graph of the round's rows");
  }
};
// run_batch's parts: the whole round, or its three parts apart, for a round whose rows' pass launches nothing of a
// sequence's own (SharedStack::one_launch: launch_batch keeps that pass as a graph of the rows alone): what is
// launched on the sequences' own state ahead of the rows (their drafting, their rows' tokens), the rows' pass up to
// the head's logits, and what is launched on it after the rows (their choice, accept and commit; a drafter's
// context).  The answer: the drafting of the stack's drafter, where the call ran it.
enum BatchPart { kBatchBefore = 1, kBatchRows = 2, kBatchAfter = 4, kBatchRound = 7 };
DraftGroups run_batch(const BatchPass& bp, BatchPart part = kBatchRound);
// Whether a target's node is of the rows' pass (kBatchRows): a block on every row, a tap of the rows, the AttnRes
// bank's and the loop's nodes.  The others are each sequence's own (its accept and commit, a drafter's context).
bool rows_node(const flyx_node& n);
// Whether run_batch computes a plan's target nodes: embeddings, per-layer inputs, gated delta nets, non-indexed
// attention (including biases, sinks, windows, custom rotary/scale, v_from_k, v_norm, kv_shared, post_norm), MLPs,
// stateless GPU-resident/mapped MoE blocks, and the head.  Stateful blocks (QSA, RelAttn, HC, PLE, post_conv/AttnRes/
// loop MoE) and CPU/hybrid/pageable cold-expert MoE fall back to serial per-sequence rounds, but for the blocks of
// a model's stack of a shared round (SharedStack: launch_batch asks this of a model without one).  Checked before
// anything of the batch is queued.  When check_residency is false (graph-room sizing in runtime/graphs.cpp), omits
// dynamic residency / CPU cold-work checks and accepts null block pointers on synthetic test plans.
bool batch_takes(const flyx_plan* p, bool check_residency = true);

// runtime/state.cpp
RowNeeds row_needs(const flyx_bmodel* m);
// Whether every pass of more than FLYX_MAX_ROWS rows on a MoE block stages its experts' activations in 8 bits in the up
// GEMM (moe_mxfp4_q8_pass), writing no raw up row: gateless experts, both projections MXFP4 blocks with 8-bit inputs,
// under fusion and moe_mmq (q8_passes: RowNeeds::moe_mxfp4_q8_passes).  The rule row_needs sizes RowBufs::moe_gu by and
// moe_layer runs by.
bool gateless_passes_stage_up(const flyx_bmodel* m, const MoeBlock& f, bool q8_passes);
int max_drafts(const Block& drafter);  // most drafts a round of this drafter can verify (0: not a drafter)
// The shared prefill buffers for a plan of `rows` rows about to be lowered: the widest plan alive's, `rows` or wider.
// Grown where they hold fewer; with VMM also shrunk where no plan alive is wider (their memory then the device's again,
// beyond what a session's strata pool still maps of the old slab).  Lowering and freeing happen at quiescence: no pass
// runs on the buffers then.
int ensure_prefill_rows(flyx_bmodel* m, int rows);
bool layer_major_model_takes(flyx_bmodel* m, std::string* why = nullptr);
// Why a description's topology runs no layer-major pass ("a kv-shared MTP or EAGLE-4 drafter", "per-layer inputs",
// "adapters"); nullptr where it may.  The load keeps it as flyx_bmodel::layer_major_model_refusal.
const char* layer_major_refusal(const flyx_model_desc& d);
int backend_abilities(flyx_bmodel* m, flyx_backend_abilities* out);
// Sub-pass `slot` of a layer-major pass, its first row the pass's `first_row`: the prefill buffers with the ones a
// node leaves to the next in its slot (LayerMajor).
RowBufs layer_major_slot(const flyx_bmodel* m, const LayerMajor& lm, const RowBufs& b, int slot, int first_row);
// The sub-passes' rows plan p's passes run in: the shared buffers' layer-major layout (LayerMajor::sub_rows), 0 for a
// temporary plan (a prefill loan's own row buffers hold no layer-major banks: its passes run as one).
inline const LayerMajor& layer_major_of(const flyx_plan* p) {
  return p->owned_prefill_alloc || p->bound ? p->owned_layer_major : p->m->layer_major;
}
inline int layer_major_rows_of(const flyx_plan* p) { return p->pass_by_pass ? 0 : layer_major_of(p).sub_rows; }
LayerMajor prefill_layout(const flyx_bmodel* m, int rows, int sub_rows, LayerMajor lm);
size_t prefill_carried_bytes(const flyx_bmodel* m, int rows, const LayerMajor& lm, uint64_t* carried_bytes_per_row);
size_t prefill_layout_bytes(const flyx_bmodel* m, int rows, const LayerMajor& lm, uint64_t* carried_bytes_per_row);
// The sliding-window caches a pass ring takes (RowNeeds::pass_rings): a target's cache of one layer (KvSpec::window,
// not a drafter's, not a QSA layer's) that only the target's attention blocks over a window without an indexer read.
std::vector<PassRingCache> window_pass_ring_caches(const flyx_bmodel* m);
// The pass ring a prompt pass of `rows` rows writes and reads cache kv through, in the plan's buffers b (a KvRef of
// its slots), where the session's ring takes fewer rows past its window (window_ring_room); else a KvRef
// with k null, the pass on the session's ring.  Throws where it would take one that b does not hold.
KvRef window_pass_ring(const flyx_seq* s, const RowBufs& b, int kv, int rows);
// Before the pass's attention prep: the window before s->position copied into the pass ring, its other slots zeroed;
// after its attention: the rows the session's ring keeps copied back (window_ring.h WindowPassCopies).  On st, in
// stream order with the pass (prompt passes run eagerly: never in a graph capture).
void window_pass_ring_begin(const flyx_seq* s, int kv, const KvRef& ring, int rows, cudaStream_t st);
void window_pass_ring_end(const flyx_seq* s, int kv, const KvRef& ring, int rows, cudaStream_t st);

// Class 1 (paged per-layer workspace): op-specific temporary workspace views over one fixed-VA range in PagedRuntime
// (WorkspaceOpKind and layout_prefill_workspace live in runtime/prefill_workspace_layout.h).  carved_scratch (when
// given): whether the op's layout holds a GEMM scratch, bound into b->scratch at base.  An op whose layout holds none
// (embed, res_mix, tap) leaves b->scratch as the last op that carved one left it, in that op's workspace.
size_t carve_prefill_workspace(const flyx_bmodel* m, int R, int enclosing_rows, WorkspaceOpKind kind, bool is_global,
                               bool has_loop, int moe_experts, void* base, RowBufs* b,
                               bool* carved_scratch = nullptr);
size_t prefill_max_workspace_bytes(const flyx_bmodel* m, int R, int enclosing_rows);
// The most workspace a prompt pass of R rows (one pass, no sub-rows) carves over every op it runs: the layers'
// (prefill_max_workspace_bytes), a DFlash or DSpark drafter's context (its tap stage among it) and the head's
// last row: the workspace a sequence keeps for a pass on its bound decode layout covers it (bound_pass_rows).
size_t prefill_pass_workspace_bytes(const flyx_bmodel* m, int R);
// The widest prompt pass a sequence keeps room for on its bound decode layout: the rows its layout asks
// (flyx_seq_layout::bound_pass_rows), no more than one pass of the sequence takes (`max_pass_rows`); 0 where the
// layout asks none or the model has no paged runtime (its passes carve their plan's own workspace).
int bound_pass_rows(const flyx_bmodel* m, int asked, int max_pass_rows);
// The ABI's prefill_workspace_minimum (113): pure host. A floor only where a choice of the backend's own outgrows
// the generic sizing the models quote: the forced split attention (partials over every row of the pass), 8-bit
// staging the load made (RowNeeds::load_q8: hyper-connection projections made Q8_0, or a drafter's 8-bit inputs
// beside a target without any), decode-once weight staging from the width the tuning table first takes it
// (RowNeeds::decode_once_from), NVFP4 experts' inputs staged as bf16 rows of the whole pass where moe_w4a4 does not
// take them (nvfp4_pass_stage_bf16), a gated delta product's fusion=0 token set, and gateless MXFP4 experts' raw up rows
// where the options keep a pass from staging their activations in 8 bits (RowNeeds::moe_raw_up). Each step kind then
// names the carve of the ops it runs (runtime/state.cpp); otherwise 0, the manifest stands.
int prefill_workspace_minimum(flyx_bmodel* m, int32_t rows, int32_t enclosing_rows, int32_t step_kind,
                              uint64_t* out_bytes);
void zero_workspace_counters(const Scratch& sc, cudaStream_t st);
// The MoE stage buffer of a set of R rows (runtime/state.cpp): its layout, and the scratch's views of it at base.
MoeStageLayout moe_stage_size(const flyx_bmodel* m, int R, bool prefill);
void bind_moe_stage(MoeScratch& sc, const MoeStageLayout& stage, uint8_t* base, const flyx_bmodel* m, int R);
// Delta-maps the fixed-VA prefill workspace in m->paged to at least `bytes` (0 = unmap). Returns the fixed device VA.
uint8_t* map_prefill_workspace(flyx_bmodel* m, size_t bytes, cudaStream_t wait_stream_on_shrink = nullptr);
void unmap_prefill_workspace(flyx_bmodel* m, cudaStream_t wait_stream = nullptr, bool release_to_driver = false);
int prefill_workspace(flyx_bmodel* m, const flyx_program* prog, uint64_t* bytes, uint64_t* carried_bytes_per_row);
int prefill_carried_workspace(flyx_bmodel* m, const flyx_program* prog, uint64_t* bytes,
                              uint64_t* carried_bytes_per_row);
int alloc_prefill_buffers(flyx_bmodel* m, flyx_plan* p, int rows);
void carve_pool_prefill(flyx_bmodel* m, flyx_plan* p, int rows);
void free_prefill_buffers(flyx_bmodel* m, flyx_plan* p);
// The device bytes ensure_prefill_rows takes for passes of `rows` rows (the buffers alloc_rows lays out, in the
// granularity's pieces), allocating nothing.
size_t prefill_rows_bytes(const flyx_bmodel* m, int rows);
// The options' kernel tuning table (kernels.tuning) for device 0: none with tuning=defaults, the one tuning= names
// (refused, saying why, where it is no table or not compiled for the loaded code), else the GPU's own or its
// architecture's (gemm_tuning_auto; kernels.tuning_arch says which).  open_model takes it, and with it a session's
// round scratch (gemm_tuning_nvfp4_planes_at).
bool resolve_tuning(BackendOptions* r, std::string* why);
// The counts of the options' table into the options, where the options name none: its guessed experts (guess_experts,
// prefetch_experts), its far key tiles of relative-position attention (attn_round_far, a round's row; and
// attn_far_pairs, a prompt pass), the rows a launch of a wide round's packed GEMMs takes (blocks_round_wide), the
// least blocks a wide round's relative attention gives a row and KV head (rel_round_wide_least), the widest 8-bit
// row of which a one-row round's sandwich norm is one launch (round_sandwich_q8), the rows from which a round's
// Hyper-Connection down projection takes its K in slices and up to which its up projection takes 4 rows a block
// (hc_down_slices, hc_up_rows4), the rule for the loop gate's outputs (loop_gate_two, loop_gate_four), the blocks that
// ask L2 ahead (ahead_blocks: a relative attention group's input projections; gdn_ahead_blocks: a gated delta net's
// output projection; mixer_ahead_blocks: a gated delta net or attention block's input projection after a MoE block),
// whether a round's side stream goes ahead of the stream it forks from (side_ahead: off for no table), whether a MoE
// round's Hyper-Connection scatter reads its inputs but the routed experts' rows before it waits for their down
// projection (scatter_ahead: off for no table), whether a target's Q8_0 head is held as planes (head_screen) and
// whether a drafted round's context step runs beside its drafting (context_beside).  A count is the measurement of the
// GPUs the table names, so each is read by own_table (resolve_tuning's kernels.tuning_arch): a GPU that runs the table
// as its architecture's takes the accessors' answers for no table (the options' defaults: round_wide 16, the head as
// the file lays it out): no far tile on tensor cores in a round, whose rows then have the float32 kernel's bits on
// every such GPU.  open_model calls it ahead of settle_rows.
void take_table_counts(BackendOptions* r);
// A model's row needs, the passes' alignment and the rounds' widest rows (open).
void settle_rows(flyx_bmodel* m, const flyx_model_desc& d);
// flyx_backend_api::open (open_model.cpp).
int open_model(const flyx_model_desc* desc, const flyx_open_options* opts, flyx_bmodel** out);
// flyx_backend_api's entries for a resource plan (layouts.cpp).
int reserve_resources(flyx_bmodel* m, const flyx_res_layout* layout);
int place_weights(flyx_bmodel* m, const flyx_res_layout* layout);
int enter_prefill(flyx_bmodel* m, const flyx_res_pass_plan* plan);
int enter_decode(flyx_bmodel* m, const flyx_res_pass_plan* plan);
// Waits for every stream that reads the model's weights, the rounds' expert cache settled with them.
void drain_model_weight_streams(flyx_bmodel* m);
// QSA prefill staging shape and lifetime (runtime/state.cpp; ensure/release require m->prefill_mu held).
void init_qsa_stage_shape(flyx_bmodel* m);
bool ensure_qsa_stage(flyx_bmodel* m, bool allow_oom);
void release_qsa_stage(flyx_bmodel* m);
// Whether NVFP4 weights take FP4 inputs in prefill passes (*on), as the open sets the kernels' prefill_fp4.
bool nvfp4_inputs(const flyx_model_desc& desc, bool* on, std::string* err);
void reserve_prefill_inputs(flyx_bmodel* m, size_t embed_rows, size_t position_rows);
int request_boundary(flyx_seq* s, int32_t begin);
// Lazily attach HybridMailbox + GPU buffers to `s` when HybridPool activates after seq_new (e.g. paged ComputeTarget::cpu).
void ensure_seq_hybrid_box(flyx_bmodel* m, flyx_seq* s);
// Temporary device staging for prefill activation capture (0 bytes when capture is off; released on prefill_ex exit
// and in ~flyx_seq).
void* ensure_capture_scratch(flyx_seq* s, size_t bytes);
void free_capture_scratch(flyx_seq* s);
// Lazy per-session logprobs ring (freed in ~flyx_seq) and temporary teacher-forcing scoring scratch (0 bytes when
// unused; released on prefill_ex/score_head exit and in ~flyx_seq).
void ensure_logprobs_scratch(flyx_seq* s);
void ensure_score_scratch(flyx_seq* s, size_t rows);
void free_score_scratch(flyx_seq* s) noexcept;

// runtime/plan_facts.cpp: the plan chooser's figures (ABI 67).
int plan_facts(flyx_bmodel* m, flyx_plan_facts* out);
int seq_new(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out);
void seq_free(flyx_seq* s);
int seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out);
// A sequence of max_ctx tokens, every position on the device, whose rounds are only captured, never run
// (flyx_seq::capture_only): its device arena takes one piece of physical memory where the driver maps memory.
int seq_new_capture(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out);
int seq_size(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out);
int kv_pool_usage(flyx_bmodel* m, uint64_t session_id, int64_t end, flyx_kv_pool_usage* out);
// homes (ABI 113, seq_kv_geometry): the target's caches' FLYX_KV_HOME_*, in the ABI 90 per-cache order, then the
// drafters' (ABI 147) in state order.
int seq_size_with_reuse(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out, size_t* gather_pool,
                        size_t* gather_lse, std::vector<int8_t>* homes = nullptr);
// ABI 113: seq_size's dry build of `layout`, and its caches' FLYX_KV_HOME_* in homes[0, min(n, n_kv_home +
// n_draft_kv_home)): the target's, then the drafters' (ABI 147).
int seq_kv_geometry(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out, int32_t* homes, int32_t n);
int memory(flyx_bmodel* m, flyx_memory_info* out);
void alloc_batch(flyx_bmodel* m);  // the batch rounds' buffers, at open
// The stacks of a shared round (regions/layers.h SharedStack: batch_rel.cpp, batch_hc.cpp) and a model's, or null
// (alloc_batch keeps it: BatchRounds::stack).
extern const SharedStack kRelStack;
extern const SharedStack kHcStack;
const SharedStack* shared_stack(const flyx_bmodel* m);
// Strata attention's scratch for `rows` rows of `shape` from the session's arena, its selection `st.how` set;
// s->strata's log-sum-exp bytes in s->strata_lse_bytes.
void strata_scratch(const flyx_bmodel* m, flyx_seq* s, flyx::cuda::StrataScratch& st,
                    const flyx::cuda::StrataShape& shape, int rows);
// Lazily allocate (or grow) standalone s->strata scratch when a paged kv_draft object first activates.
// Returns true when the scratch buffer was newly allocated or reallocated (so captured graphs must recapture).
bool ensure_paged_strata_scratch(const flyx_bmodel* m, flyx_seq* s, int want_rows = 0);
// runtime/tiers.cpp: the copy ring of a session with copies in host memory, by its cap and layout:
// s->copy_chunk_positions, copy_chunks_cap and copy_ring (strata_copy_chunks a copy at the full context, 0: where
// copy_ring_buys, kCopyChunksAuto; whole copies where a wide round plan is lowered, flyx_bmodel::wide_round, or where
// a chunk would hold no less), after every cache of the session's state is made (its stagings, positions and copies).
void copy_ring_geometry(const flyx_bmodel* m, flyx_seq* s);

// runtime/graphs.cpp: a captured graph's nodes by kind and what it takes at most once instantiated; a
// round plan lowered, a captured graph's size as its count (plan_counted), freed; the room for a session's
// graphs (0 with graphs off; `count`: the plans without a count, or with one behind the gather flags, sized first, on
// a session of their own, which throws where that cannot be made; before the experts are packed, a plan without a
// count priced at a provisional estimate instead); room for a graph of `bytes` beside the session's own and its
// shares of batch graphs, those no round launches again and then the ones it ran least lately given up (false: none,
// the round runs without a graph).
GraphSize graph_size(cudaGraph_t g, const GraphPrices& price);
// The kernels a captured graph holds (its conditional bodies' and child graphs' too) loaded into the process: CUDA
// loads a kernel's module at its first launch or at the instantiation of a graph that holds it (lazy module loading),
// which is a request's first rounds unless the load does it.  Asks each kernel's attributes once a process; nothing is
// instantiated or run.  The load's warm-up of the kernels its rounds will run: the round graphs it captures to size
// them (round_graph_size).
void load_graph_kernels(cudaGraph_t g);
void plan_lowered(flyx_bmodel* m, const flyx_plan* p);
// A captured graph's bytes as the plan's count, where the plan has none, one of fewer `flips` (the model's
// gather_flips as the caller read them ahead of the capture), or one of a round whose head chose one way where this
// graph's chooses either (one_way: its head chose its request's way alone, PlanGraph::one_way).
void plan_counted(flyx_bmodel* m, const flyx_plan* p, size_t bytes, uint64_t flips, bool one_way = false,
                  size_t extra_segs = 0, size_t extra_fork_segs = 0, size_t forks = 0);
void plan_ran(flyx_bmodel* m, const flyx_plan* p);  // a session ran a round of p alone (PlanGraph::rounds)
void forget_graphs(flyx_bmodel* m, const flyx_plan* p);
// The drafter block whose adaptive graph runs flat plan p's rounds on s (a chain of its drafts no wider than a counted
// adaptive plan of the same drafter, where s's rounds may stop on the device), -1 for none: graph_keep keeps no room
// for p's own graph beside that one.  m->graph_mu held.
int subsuming_drafter(const flyx_seq& s, const flyx_plan* p);
// What the session's graphs may hold (graph_keep_parts: its own rounds' graphs, its share of a batch graph; graph_keep:
// both), and with the pool's part beside each (graph_room: what seq_bytes counts, flyx_seq_size's graph_device and
// graph_batch_device).
struct GraphRoom {
  size_t own = 0, batch = 0;
  size_t total() const { return own + batch; }
};
GraphRoom graph_keep_parts(const flyx_seq& s, bool count = false);
size_t graph_keep(const flyx_seq& s, bool count = false);
size_t active_graph_keep(const flyx_seq& s);
GraphRoom graph_room(const flyx_seq& s, bool count = false);
bool make_graph_room(flyx_seq* s, size_t bytes);
// Destroys the round graphs of `kinds` (FLYX_ROUND_GRAPHS_*) every sequence holds: their own rounds' (OWN), the batch
// graphs (BATCH), each once its launches are done.  Under residency_mu exclusive, before the batch's lock and the
// sequences' (the lock order).
void drop_round_graphs(flyx_bmodel* m, uint32_t kinds);
// A batch graph dropped (once the batch stream is done with it: *synced), its share given back to its sequences
// (`quiet`: a CUDA error let go, not thrown, for seq_free); room for a share of a new one in each of `seqs` (the
// batch's lock held; false: none, the batch runs without a graph).
using BatchGraphs = std::map<BatchKey, BatchRounds::CachedGraph>;
BatchGraphs::iterator drop_batch_graph(BatchRounds& B, BatchGraphs::iterator it, bool* synced, bool quiet = false);
bool make_batch_room(BatchRounds& B, flyx_seq* const* seqs, int n, size_t share);

// runtime/sleep.cpp: sleeps about `us` microseconds (on Windows a high-resolution timer: at least ~0.5 ms)
void sleep_us(int64_t us);

// runtime/prompt_pass.cpp
int prefill(flyx_plan* p, flyx_seq* s, const int32_t* tokens, int32_t n, const flyx_gen_params* sample);
int prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* sample);

// runtime/runner.cpp, batch_rounds.cpp, checkpoints.cpp
// A pass's result into the token ring's host mirror (ring_publish), pageable K/V's rows drained first (`drain`).
void copy_ring(flyx_seq* s, cudaStream_t st, bool drain = true);
int launch_batch(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens,
                 int32_t n);
// Testing: the next round of several sequences that comes to `point` fails there, once, as a driver call refused
// there would.  Of a round that runs its rows together: kBatchFaultRows: the launch of its rows, their graph's or
// the first of their kernels (a graph of the whole round refused: nothing of the round is out; in every other case
// the round is, out once its launches begin).  kBatchFaultOwn (the rounds whose rows are a graph apart from their
// sequences' own launches): behind those launches after the rows, each sequence's accept and commit out and its ring
// entry not copied.  kBatchFaultDone: behind the round's last launch, at its events.  Of a round that runs its
// sequences one after the other (launch_serial_batch): kBatchFaultSerial: ahead of the submission of a sequence
// after the first, nothing of that sequence's round out.  kBatchFaultNone: none.
enum BatchFault { kBatchFaultNone, kBatchFaultRows, kBatchFaultOwn, kBatchFaultDone, kBatchFaultSerial };
void batch_fault_for_test(int point);
// What a round of several sequences asks of a batch (regions/batch.cpp shares_round): a request under a relaxed
// acceptance rule; two round plans that run the same nodes after their drafting, by the same implementations.
bool relaxed(const flyx_gen_params* g);
bool same_target(const flyx_plan* a, const flyx_plan* b);
void sync_stream(flyx_seq* s);
void set_params(flyx_seq* s, int position, int anchor, int round);
void reset_state(flyx_seq* s, int anchor);
int vision_room(flyx_plan* p, int32_t* out_patches);
int encode_vision(flyx_plan* p, const flyx_vision_input* in, float* out_embeds, int32_t out_cap_rows,
                  int32_t* out_rows);
int launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g);
// ABI 122: 1 where s runs adaptive plan p with its stopping on the device (its conditional graph), else 0.
int seq_stops_on_device(const flyx_seq* s, const flyx_plan* p);
// A round of plan p on s whose head chooses either way (a narrow round's graph may hold one: Pass::choose), captured
// as launch() would and not kept: its graph's size (graph_room).  An adaptive plan's: its conditional graph where s's
// rounds stop on the device, else none (the core runs fixed widths there).
GraphSize round_graph_size(flyx_plan* p, flyx_seq* s);
// Captures and instantiates the next round graph the session is likely to run (choosing as its last round did,
// greedy before any; the plans the model's sessions ran most first) under a ready decode layout, inside the session's
// budgeted graph room, so that its first decode rounds launch from a graph without a capture's stall.  False: it holds
// them all, or takes no more.
bool prewarm_round_graph(flyx_seq* s);
int graph_stats(flyx_seq* s, flyx_graph_stats* out);  // the ABI's
int read_result(flyx_seq* s, flyx_round_result* out);
int read_logits(flyx_seq* s, int32_t row, float* out);
int ready(flyx_seq* s);
int set_reply(flyx_seq* s, const int32_t* tokens, int32_t n);
int rewind(flyx_seq* s, int32_t pos, int32_t anchor);
int checkpoint(flyx_seq* s, int32_t c);
int prefill_snapshot(flyx_seq* s, int32_t pos);
int seq_commit(flyx_seq* s, int32_t positions, int32_t checkpoints);
void checkpoint_drop(flyx_seq* s, int32_t c);
int seq_limits(flyx_seq* s, int32_t prompt_end, flyx_seq_limits* out);
int restore(flyx_seq* s, int32_t c, int32_t anchor);
// A checkpoint in host memory and back (runtime/snapshots.cpp).
int snapshot_bytes(flyx_seq* s, int32_t c, int32_t begin, uint64_t* out);
int snapshot_save(flyx_seq* s, int32_t c, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes);
int snapshot_load(flyx_seq* s, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor);
int replay_head(flyx_plan* p, flyx_seq* s, const flyx_gen_params* sample);
int read_logprobs(flyx_seq* s, uint64_t seq_no, flyx_token_logprob* out, int32_t cap);
int score_head(flyx_plan* p, flyx_seq* s, int32_t target_id, int32_t top_logprobs, flyx_token_logprob* out);
int set_oracle(flyx_seq* s, const int32_t* tokens, int32_t n);

// runtime/startup_probe.cpp (device timing & PCIe/HBM bandwidth probes)
int startup_measure_event_overhead(int32_t repeats, flyx_startup_point_result* out);
int startup_measure_pcie(int32_t direction, int32_t pinned, uint64_t bytes, int32_t repeats,
                         flyx_startup_point_result* out);

}  // namespace flyx::cuda
