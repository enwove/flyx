// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The CUDA backend's internals, shared by its host sources:
//   backend.cpp         the ABI table, probe, open (options), close
//   blocks.h the model as blocks and the state table
//   loader/bind.cpp     the description's tables -> blocks and state, weights laid out for the kernels
//   loader/weights.cpp  weights onto the device, the NVFP4 copies drafting reads
//   runtime/state.cpp   sequence state and row buffers (sizes, layout), the shared prefill buffers
//   runtime/runner.cpp  prefill passes, rounds (graphs, the token ring), waiting, rollback, checkpoints
//   runtime/graphs.cpp  what the round graphs take of the device's memory, a session's room for them
//   regions/            what each node runs on its block (layers.cpp), a GEMM on a weight (linear.cpp),
//                       plans: which blocks the kernels take, lower() and running a plan (plan.cpp)
// The kernels they launch are declared in kernels/kernels.cuh (built by nvcc into a static library).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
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
#include <stdexcept>
#include <set>
#include <source_location>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backends/cuda/blocks.h"
#include "backends/cuda/errors.h"
#include "backends/cuda/kernels/kernels.cuh"
#include "backends/cuda/runtime/draft_ring.h"
#include "backends/cuda/runtime/bus_bill.h"
#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/copy_calendar.h"
#include "backends/cuda/runtime/offload/offload_runtime.h"
#include "backends/cuda/runtime/offload/ddr_envelope.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/paged/slot_owner.h"
#include "backends/cuda/runtime/strata_profile.h"
#include "backends/cuda/runtime/vision_disk.h"
#include "core/interfaces/options.h"
#include "flyx/backend_abi.h"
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
// memory the driver maps (a VMM slab), throwing where device_malloc would; `floor` what it keeps free (kPagedFloor
// for one allocation of `bytes`, kPiecesFloor for memory made of pieces of kPieceBytes at most).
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
// A driver refusal left a virtual address that live plans can no longer use.
struct InvalidDeviceMapping : std::runtime_error {
  using std::runtime_error::runtime_error;
};
// A call that threw: FLYX_ERR_DEVICE where the device's context failed (told by the device, not the message: past
// the error it still fails to synchronize twice over, the second time with any error the context does not keep
// cleared first, and not for out of memory: a device short of it), else FLYX_ERR_OOM for device memory, else -1;
// `what` before the exception's message.  The probe runs only here, on a call that already failed: a call that
// succeeds waits for nothing more.  The failed context is latched for the process (device_lost), its first error kept
// for every later message. An address mapping that could not be restored also latches the device before any later
// launch can use the address.
int fail_exception(const std::exception& e, const std::string& what = {});
// Whether the device's context failed earlier in this process (fail_exception); fail_device_lost() records the
// message naming its first error and returns FLYX_ERR_DEVICE.
bool device_lost();
int fail_device_lost();
// Testing: what fail_exception's probe answers (1 failed, 0 working), as if the device had said so; -1 the device's own.
void device_lost_for_test(int answer);
// Testing: the error fail_exception's probe hears from each of its waits for the device (a cudaError_t, as a device
// short of memory or a failed context answers them), after the device's own wait; 0 the device's own answer.
void device_sync_fault_for_test(int error);
// The pinned host bytes the models open in this process hold (flyx_bmodel::pinned_bytes, open_model to close_model):
// what an estimate taken with a model open adds back to the pinned budget they count against (plan_offload).
uint64_t open_models_pinned();
// fail() for a call given no sequence (a session whose seq_new failed or was never made): an error, not a crash.
int no_sequence(const char* call);

// A side stream and its events (Launch::side), made beside the stream it forks from and gone with it.
inline void create_side(SideStream* s) {
  CK(create_stream_flags(&s->st, cudaStreamNonBlocking));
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
//   dv_conditional=0      a DV round's canvas pass inline in the round's graph, not the body of a conditional node that
//                         skips it after a no-op round (measurement and tests: what the conditional node takes)
//   fusion=0              the generic implementation of every region, no fused overrides
//   gdn_round=0           a GDN layer's round as four kernels, not one
//   stacks=0              every run of one block type in a stack its own round launch (gemm_blocks_staged_runs)
//   round_glu=0           a round's GLU in a kernel of its own, not in the gate|up GEMM (block weights, 8 bits)
//   side_stream=0         a round's narrow GEMMs of a stack after its wide ones, not beside them on a second stream
//   round_wide=16|32      a wide round's rows of a GEMM on packed weights in 8 bits a launch takes (the GPU table's
//                         blocks_round_wide, else 16).  A release build compiles the kernel of a 32-row launch for
//                         the architectures of the GPU tables that name blocks_round_wide and refuses 32 at the
//                         load on another; FLYX_TUNE_CANDIDATES=ON has it on every architecture.  The same bits.
//   batch_rows=16..64     the rows a round of several sequences takes in all (the GPU's own table's batch_rows, else
//                         16), on a model whose shared rounds take a wide round's rows: its sessions are laid out
//                         for them (16 on any other model, whatever the option says); the same bits
//   lora_lanes=1|2|4|8    measurement: an adapter's second product with that many lanes an output (or the most below
//                         it its rank divides into), not lora_lanes' choice; other bits
//   lora_glu=0            gate's and up's adapter products in lora_up, not taken by the SwiGLU (one-lane ranks)
//   attention=split|head  prefill attention in float32 / no KV-head grouping (and no FP8 K/V)
//   index_prec=fp32|fp16|fp8  QSA materialized group-key precision (default: fp8 e4m3 with per-group float32 scale,
//                         ~1/4 memory; fp16: half memory; fp32: exact)
//   gemm=rows             every GEMM on the CUDA-core row path
//   pdl=0|1 programmatic dependent launch off / on (default: the GPU's table)
//   skinny_l1=0|1         every 1..16-row bf16 GEMM with the driver's shared memory carveout / with the least that
//                         keeps its blocks an SM, the rest L1 (the same bits; default: the GPU's table, by rule)
//   head_cert=0 greedy choices read the whole head, not the certified head (a softcapped head is never certified)
//   wait=spin|poll|auto   wait for the device by spinning (lowest latency, one core busy), by polling with short sleeps
//                         (the default on Linux), or (auto, the default on Windows) spinning while the last waits for a
//                         round's result took under 1.5 ms (a sleep ends ~0.5 ms late), polling past that (runner.cpp)
//   draft_weights=auto|nvfp4|q8|exact  drafter weight precision (auto: target-matched when roomy, NVFP4 when VRAM is
//                         tight; nvfp4: 4-bit; q8: Q8_0; exact: file precision and uncompacted draft head)
//   draft_kv=16           the MTP layer's K/V cache in binary16, not FP8 with the target's (when they are FP8)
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
//   strata_copy_slots=2|3 host Strata copies staged at once with stage_ahead=1 (default 2, no more than there are): the
//                         copy ring's buffers, twice as many (and more where the pool holds them anyway) when they
//                         hold chunks of a copy
//   strata_copy_chunks=N  a host Strata copy at the full context streamed through the copy ring N chunks of the scan's
//                         splits at a time (1 to 64, a power of two; 1: whole copies, as many buffers as
//                         strata_copy_slots); default 0: 16 chunks where the ring is what keeps copies on the GPU
//                         (copy_ring_buys), whole copies elsewhere
//   copy_calendar=0       the copy ring as fixed buffers, the stage lane starting each staging's first copy at
//                         once, its copies whole (as before the calendar).  The default (1): the copy ring's bytes as
//                         one ring of positions (runtime/copy_calendar.h): a pass's chunks placed first-in first-out
//                         in read order, as many in flight as the bytes hold, each waiting for the last item that
//                         wrote its positions; the stage lane (copies and stage_dma's windows) started strictly in
//                         read order; its copies in pieces of copy_dma_us=N microseconds of the lane's measured rate
//                         (150; 0: whole); copy_lead=N: chunks of up to a ring's Nth (0: a fixed buffer's); the same
//                         bits either way
//   strata_compact=1       remove the structural padding from hosted 256d three-bit Strata copies
//   mtp_window=N          past 8 N positions of context, the MTP layer's draft steps read its last N positions
//                         exactly (4096; 0: its whole cache on the device, every position exact) and the others
//                         through a copy of mtp_copy=BITS bits (2; 0, or heads strata attention is not compiled
//                         for: none, then its first mtp_sink=N exactly, 64);
//                         mtp_ring=0: its cache a slot a position, not a ring (tests)
//                         dflash_ring=0: a sliding-window DFlash2 cache flat, not a ring (tests)
//   qsa_host=auto|0|1     a QSA layer's K/V in host memory, its selected groups read through a device cache
//                         (auto: where the layout puts positions in host memory, the cache as large as its device
//                         positions); ablations: qsa_slots=N the cache's groups (at least 8 x the layer's kept
//                         groups), qsa_window=N at most N positions before a pass read in its ring, qsa_protect=N
//                         tiles a group read lately stays; qsa_stats=1 its counts printed when a session ends,
//                         qsa_trace=N its last N tiles' selections written to qsa-trace-kvK.bin
//   strata_denom=N strata attention refines one pair of positions in N a row (default 16 with
//                         a 2-bit copy, 64 with more; 0: none, the copy alone), at least strata_least=N pairs (32),
//                         plus the last strata_recent=N positions, and at most strata_most=N pairs (256; 0: no
//                         bound); strata_scan=cores, strata_grid=normal: measurement; strata_cta2=0: a 2-bit
//                         copy's scan a warp each, not on the CTA-packed kernel (same bits)
//   strata_from=N         --kv-method auto: read the copy from position N on (outranks the switch the engine
//                         sets in each layout and the open's)
//   kv_full_precision_rows=N  new name for strata_from (same semantics and storage; last value wins
//                         across both spellings; strata_from stays as the compatibility alias)
//   strata_profile=auto|off|nocache  --kv-method auto: the switch from one layer's attention measured at load
//                         (prepare_strata_advice, runtime/strata_probe.cpp) and kept in the user's cache for the next
//                         load of this machine, model and placement (auto); off: the placement's switch alone (Phase
//                         1's rule); nocache: measured at every load, nothing read from or written to the cache
//   act_group=64|128|256  measurement: 8-bit inputs with one scale this many values (bench/quality/kld.cpp; with
//                         fusion=0 and round_glu=0, whose producers round their own outputs per 32)
//   act_fp4=1|2           measurement: inputs first rounded as NVFP4 (1) or MXFP8 (2) activations would be
//   moe_dp4a=default|original|1x1|1x2|2x1|2x2|4x1|4x2  measurement: every staged IQ3_XXS, IQ2_S, IQ2_XXS,
//                         IQ2_XS, IQ4_NL and Q4_K expert dp4a GEMM in one configuration (variants/candidates.toml,
//                         moe_dp4a): columns per warp x K/32 units in flight per lane, a fused column a gate/up pair;
//                         these specialize one-row grouped tiles.  default: the tables' rules (moe_gate_up) for fused
//                         gate|up GEMMs, the original tiles elsewhere; original: those tiles everywhere.  A release
//                         build compiles non-original configurations only for fused gate|up in the row bands and
//                         architectures its tables reach, so forcing a non-original override requires
//                         FLYX_TUNE_CANDIDATES=ON.
//   moe_expert_tasks=N    the rows from which a staged expert dp4a GEMM takes whole experts as its tasks (NVFP4's
//                         planes in 8 bits and Q8_0: an expert's weights read and decoded once for all its pairs);
//                         0: never; without the option the GPU's tuning table's, by block type.  The same bits.
//   moe_expert_spread=N   the pairs from which such a task can take two task slots, each half of the grid's column
//                         blocks (an expert of more pairs than most of the call's: its blocks, which last longer,
//                         start early in the grid); 0: one slot a task; without the option the GPU's tuning
//                         table's.  The same bits.
enum class WaitMode { poll, spin, automatic };  // option wait=poll|spin|auto
enum class PageableKvMode { off, on, automatic };  // option pageable_kv=off|on|auto
struct BackendOptions {
  KernelOptions kernels;  // the ones launches consult
  bool ddr_probe = false;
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
  interfaces::DraftWeightsMode draft_weights = interfaces::DraftWeightsMode::kAuto;
  int draft_experts = -1;  // draft_experts: -1 auto, 0 exact (as stored), else the GGML block type (draft_experts.h)
  bool dv_conditional = true;  // option dv_conditional=0 clears it: DV's canvas pass inline in a round's graph
  bool stage_dma = true;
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
  bool guess_k_given = false;    // ... option guess_k (or its environment spelling), prefetch_k: the GPU table's
  bool prefetch_k_given = false; // counts of guessed experts do not apply
  bool ahead_blocks_given = false;  // ... option ahead_blocks: nor its count of blocks that ask L2 ahead
  bool attn_round_far_given = false;  // ... option attn_round_far: nor its far key tiles of a round's row
  bool attn_far_pairs_given = false;  // ... option attn_far_pairs: nor its rows times far keys of a prompt pass
  bool round_wide_given = false; // option round_wide was given: the GPU table's blocks_round_wide does not apply
  bool batch_rows_given = false; // option batch_rows was given: nor the GPU table's batch_rows
  bool full_draft_head = false;  // draft_head=full: draft logits from the whole (NVFP4) head, not draft_pick
  // eagle4_tree=BEAMxSTEPS: EAGLE-4's draft trees, the nodes a step keeps and the steps a tree takes (0: as its width
  // asks, eagle4_tree_steps(): 2 width / 3)
  int eagle4_beam = 4, eagle4_steps = 0;
  bool draft_kv16 = false;       // draft_kv=16: the MTP layer's cache in binary16 beside the target's FP8
  int gpu_layers = INT_MAX;  // dense layers retained before the streamed suffix
  bool expert_adapt = true, expert_integer = true;
  bool expert_load_order = false, expert_relocate_batch = false;
  bool expert_gather = true;
  int expert_probe_rounds = 0;  // report routed hits once at this decode round in each request
  bool expert_overlap = true;  // gathered rounds copy only host-resident experts, beside the device-resident GEMMs
  // Local decode route cache: auto, 0 (disabled), or a directory.
  std::string expert_profile = "auto";
  std::string expert_hybrid_cache = "auto";  // the hybrid's measured take tables between loads: auto, 0 or a folder
  bool expert_ticket = true, expert_mapped_output = true, expert_direct = true;
  int expert_simd = 512;  // upper bound on vector width for cold CPU dots
  bool keep_expert_archive = true;
  int expert_prefill_min = -1;  // minimum prompt rows for streamed GPU experts, zero uses the CPU path
  int expert_threads = 0;  // maximum CPU workers including the submitting thread, zero uses the default
  // Layer-major prompt passes (LayerMajor): a pass of more rows runs each node of the plan over sub-passes of up to
  // this many rows in turn, a layer's weights and an offloaded MoE's cold experts read once a pass; 0: off;
  // kLayerMajorAuto ("auto"): the sub-passes' rows chosen for the pass the engine sizes (prefill_rows_like).
  int prefill_layer_major = 0;
  // The CPU path's staged banks of cold experts: at most this many experts each (0: about 128 MiB of them).
  int expert_bank_experts = 0;
  // The CPU cold-expert path's own kernels (weight-offload.md): GGUF NVFP4 and Q8_0 on 8-bit inputs with exact integer
  // dots (cold_q8.cpp); 0 keeps the generic cold dots. expert_cpu_kernels applies only where the CPU path runs.
  // (expert_cpu_order=gpu and expert_cpu_planes were removed with the GPU-bits reproduction kernels in Gate 4: both
  // still parse as deprecated no-ops, the CPU path always keeping its own copy in its own arithmetic.)
  bool expert_cpu_kernels = true;
  // Deprecated no-op (parsed so existing callers keep loading): the GPU's q8 order was removed in Gate 4.
  // auto (the default) leaves it to resolve_nvfp4_decode, which always resolves ggml now.
  bool expert_cpu_gpu_order = false;
  bool cpu_uses_gpu_order() const { return expert_cpu_kernels && expert_cpu_gpu_order; }
  // Deprecated no-op (parsed so existing callers keep loading): the bank-plane fast path was removed with the
  // GPU-bits reproduction kernels in Gate 4. The CPU path always keeps its own copy of the cold experts.
  bool expert_cpu_planes = true;
  // Deprecated no-op (parsed so existing callers keep loading): the load estimate always reports every split
  // that leaves cold experts to the CPU as moving the tokens (cpu_experts), now that no CPU arithmetic is
  // placement-invariant.
  bool expert_split_strict = false;
  // moe_nvfp4_rounds (or moe_vec_rounds), moe_situ and expert_cpu_order given by name: auto, the default, leaves each
  // to resolve_nvfp4_decode at load (runtime/offload/expert_path.h), which gives an NVFP4 expert file the q8exact
  // bundle (q8 rounds, exact SiTU; the CPU order always resolves ggml now).
  bool nvfp4_rounds_given = false, moe_situ_given = false, expert_cpu_order_given = false, moe_pairs_f16_given = false;
  // The CPU cold-expert path places each layer's resident experts from the local decode profile at load (expert_profile
  // names its folder): 1 within each layer's count, 2 the layers' counts from it too (the uniform split's bytes, by
  // routes a byte), 3 (the default) the same by routes (the fewest bytes the CPU reads); 0 keeps the path's own
  // placement (IDs in order, then prompt routes between sessions).
  int expert_cpu_profile = 3;
  // The CPU cold-expert path's own workers (cold_pool.h): a visit's gate|up and down in one batch of small tasks the
  // threads claim, spinning spin_us after a batch before they sleep; expert_threads sets their number (0: the physical
  // cores within the affinity and a CPU quota).  0 keeps RowPool.
  bool expert_cpu_pool = true;
  int expert_cpu_spin_us = 2000;
  // The CPU cold-expert path queues a visit's weighted sum before the CPU computes, the sum waiting on the GPU for the
  // host's word that the CPU's rows are written, so no launch stands between the CPU's end and the sum.
  bool expert_cpu_handoff = true;
  // ... and a decode round's visits leave that host side to a thread of its own (cold_driver.h), so the round's launch
  // returns once its GPU work is queued and the engine reads the round before while the CPU computes this one.
  bool expert_cpu_driver = true;
  // The hybrid cold experts (weight-offload.md): rounds hand part of their host experts' gate|up to the CPU (1; 0
  // off, 1 gate|up, 2 whole pairs).  share: the percent of a visit's host experts the CPU takes (-1: online-tuned
  // from half; -2: the measured take); threads: its workers (0: the cores but one, at most 16; explicit values capped
  // at 64); wait_us: how long a round waits for them before computing those experts itself.
  int expert_hybrid = 0, expert_hybrid_share = -1, expert_hybrid_threads = 0, expert_hybrid_wait_us = 2000;
  // expert_hybrid_mode: 0 auto (where the load hands visits either way, gate|up or whole pairs, the online take
  // chooses the mode per row class, starting from expert_hybrid's), 1 fixed (expert_hybrid's mode throughout).
  int expert_hybrid_mode = 0;
  // NVFP4 expert offload's path (runtime/offload/expert_path.h): 0 auto (the default: chosen per machine from its
  // measured link and CPU rates where the offloaded experts are mostly NVFP4, else as expert_direct and expert_hybrid
  // say), 1 mapped, 2 hybrid (mapped with part of gate|up on the CPU), 3 cpu (the CPU cold-expert path); the option's
  // exact is 1 or 2 once parsed (parse_options: the GPU's bits under the rounds the options name).  Under auto,
  // expert_direct or expert_hybrid given by name decide as before.  expert_path_cache: the machine's measured rates
  // between loads (auto, 0 or a folder).
  int expert_path = 0;
  std::string expert_path_cache = "auto";
  bool expert_path_chosen = false;  // auto chose the path from the machine's rates (resolve_expert_path), not an option
  bool expert_cpu_refused = false;  // resolve_expert_path refused the CPU path (host/commit guard or pinned budget)
  std::string expert_cpu_refusal;
  bool expert_direct_given = false, expert_hybrid_given = false;
  std::vector<int32_t> layer_gpu_experts;  // exact-load target layer counts; empty uses the scalar cap
  std::vector<flyx_layer_residency> layer_residency;
  int gpu_experts = INT_MAX;  // resident expert IDs [0, gpu_experts) at each MoE layer
  bool packed_blocks = true;     // blocks=bf16 clears it
  int hc_quant = 0;              // hc_quant=0 (off, default), 1 (force Q8_0), auto (-1: Q8_0 on quantized models)
  int embed = 0;                 // embed=auto (0: host memory unless the GPU has room, open_model), host (1), gpu (2)
  int vision = FLYX_VISION_DEV_DISK;         // vision=disk (0: temp file, 0 VRAM/RAM), host (1), gpu (2), auto (3)
  int vision_quant = FLYX_VISION_QUANT_Q8;   // vision_quant=q8 (0), exact (1), nvfp4 (2)
  int wide = 0;                  // wide=auto (0: wide lookup rounds where the GPU has room, open_model), 0 (1), 1 (2)
  // batch_rows=N: the rows a round of several sequences takes in all where the model's shared rounds take a wide
  // round's rows (settle_rows); take_table_counts: the GPU's own table's unless the option was given.
  int batch_rows = FLYX_MAX_ROWS;
  int strata_copy_slots = 2;
  int strata_copy_chunks = 0;  // 0: auto (copy_ring_geometry)
  bool strata_copy_timing = false;
  bool wddm_budget = false;    // fit within the live Windows local video-memory budget
  // copy_calendar (default on; 0: the fixed buffers): the copy ring as one ring of positions, the stage lane in read
  // order (runtime/tiers.cpp); copy_lead=N: a chunk of up to a ring's Nth (0: of a fixed buffer's positions);
  // copy_dma_us=N: the lane's copies in pieces of what it moves in N microseconds (0: whole).
  bool copy_calendar = true;
  int copy_lead = 0, copy_dma_us = 150;
  // ple_io_depth=N: at most N page reads of a PLE store in flight (0: all the pages one decode round can read).
  int ple_io_depth = 0;
  // Not options: the core's CPU ledger (flyx_open_options::cpu_cap, cpu_brand, cpu_quota_milli; ABI 69,
  // core/resources/core_ledger.h): the threads the CPU pools may keep busy now (null: no ledger, cold_pool.h's
  // cpu_pool_threads), the CPU's brand and its quota in thousandths, for what is measured on this machine.
  const volatile int32_t* cpu_cap = nullptr;
  std::string cpu_brand;
  int cpu_quota_milli = 0;
  // Not an option: the host room the core gives the load (flyx_open_options::ple_host_room: available host memory less
  // the core's reserves; 0: not given), which expert_path=auto's CPU path must fit in (cpu_path_fits_host).
  uint64_t host_room = 0;
  // Not an option: expected decode rows per round (flyx_open_options::round_rows; ABI 76; 1: plain decoding,
  // >1: drafter verify round rows).  Priced by expert_path=auto from measured per-row-count rates.
  int round_rows = 1;
  bool strata_compact = false;  // pack the two shared words into the 24 private words of a hosted 256d 3-bit copy
  // Hybrid WDDM pinned + pageable host K/V overflow for Strata sessions (tiers.cpp / state.cpp):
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
  int qsa_stage = -1;  // qsa_stage=auto|0|1: stage QSA layers' host K/V on the device during wide prefill passes
  bool qsa_stats = false;
  int qsa_trace = 0;  // qsa_trace=N: each QSA layer's last N tiles' selections written to qsa-trace-kvK.bin at the end
  int qsa_host_store = kQsaStoreAuto;  // qsa_host_store=auto|exact|sym4|q4_0|k8v4|nvfp4 (auto: qsa_store_resolve)
  bool qsa_reuse = true;  // qsa_reuse=0: no reuse distances counted (their cost measured; qsa_round_bytes as if none)
  strata_profile::Mode strata_profile = strata_profile::Mode::automatic;  // strata_profile=auto|off|nocache
  // Where the load's strata advice has nothing to measure (the switch at its floor, or no depth worth measuring) but
  // rounds past the switch read the copy: 1 launches the probe's kernels once at load all the same (the unpriced
  // warm-up), so their modules load there and not in a request's first round past the switch.
  int strata_warm = 1;
};
// The core's placement trial is authoritative over a backend default.
inline bool apply_weight_caps(const flyx_open_options* options, BackendOptions* out) {
  if (!options) return true;
  const uint32_t maximum = uint32_t(INT_MAX) + 1;
  if (options->gpu_experts_plus_one > maximum || options->gpu_layers_plus_one > maximum) return false;
  if (options->gpu_experts_plus_one) out->gpu_experts = flyx_decode_cap(options->gpu_experts_plus_one);
  if (options->gpu_layers_plus_one) out->gpu_layers = flyx_decode_cap(options->gpu_layers_plus_one);
  return true;
}

bool parse_options(const char* text, BackendOptions* o, std::string* err);
// The CPU pools' threads by default, from the core's ledger (BackendOptions::cpu_cap): the hybrid's workers (the
// ledger's threads but its lead's, at most HybridPool::kDefaultMaxThreads), and a RowPool's (RowPool::default_threads,
// within the ledger's under a quota).  runtime/offload/expert_path_rates.cpp.
int hybrid_pool_threads(const BackendOptions& o);
size_t row_pool_threads(const BackendOptions& o);
// The environment as apply_env_aliases reads it (null: std::getenv; tests pass their own).
using EnvLookup = const char* (*)(const char* name);
// The options' legacy environment spellings (backend.cpp's kEnvAliases, docs/server.md): FLYX_SC_CLUSTER for option
// sc_cluster and so on; a variable unset, empty or not an integer leaves its option as it is.
void apply_env_aliases(BackendOptions* o, EnvLookup lookup = nullptr);
// The options a load runs with: those environment spellings, then `text` (FLYX_BACKEND_OPTIONS and --backend-opt),
// which overrides them.
bool resolve_options(const char* text, BackendOptions* o, std::string* err, EnvLookup lookup = nullptr);
// An MoE block whose experts the MXFP4 expert pass kernels take in prompt passes (moe_mxfp4_q8.cu, moe_mxfp4_bf16.cu,
// moe_mxfp4_mxfp8.cu): gpt-oss's, its gate and up stacked (in the file, or apart there and stacked at load) and its
// down MXFP4 weights of `desc`, kept packed (packed_blocks), with the clamped SwiGLU (FLYX_MOE_SWIGLU_OAI).  Experts
// of another activation (SwiGLU, SiTU), gate and up run apart, experts of other types or decoded at load take the
// GGML blocks' expert kernels, as every MoE layer of a model with one such layer does (RowNeeds::moe_mxfp4).
bool mxfp4_pass_moe(const flyx_model_desc& desc, const flyx_moe_block& f, bool packed_blocks);
// Whether every MoE block of `desc` is one, and there is one: bind's RowNeeds::moe_mxfp4 for the description.
bool mxfp4_pass_model(const flyx_model_desc& desc, bool packed_blocks);
// The automatic prefill passes wider than the engine's own that the options' tuning table names for the model
// (flyx_load_estimate::wide_prefill_rows and wide_prefill_free, ABI 88): only for a model of MXFP4 pass experts
// (mxfp4_pass_model) whose MoE blocks are of one shape, by the rows an expert gets (gemm_tuning_wide_prefill); false:
// none, the engine's own rule.
bool wide_prefill_for(const flyx_model_desc& desc, const BackendOptions& o, int32_t* rows, uint64_t* free_bytes);
// The weights that take bf16 or MXFP8 inputs (FLYX_ACT_BF16, FLYX_ACT_MXFP8, _MXFP8_Q8): the experts of MXFP4 pass
// experts' MoE blocks alone (mxfp4_pass_moe: kept packed), which the bf16 tensor-core kernels (moe_mxfp4_bf16.cu) and
// the block-scaled ones (moe_mxfp4_mxfp8.cu, sm_120) take; refused here otherwise rather than computed another way.
bool mxfp4_inputs(const flyx_model_desc& desc, bool packed_blocks, std::string* err);

// The backend currently opens on the first CUDA-visible device. Pre-open probes and model work share this selection.
inline constexpr int kBackendDevice = 0;
// runtime/device_stats.cpp: NVML figures of the device probe() chose.
void remember_device(int device);
flyx_startup_gpu_clocks device_clocks();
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
// That budget's arithmetic (interfaces::pinned_left, which the model library's fit counts too): the non-local
// segment's budget less the process's usage and a reserve of max(512 MiB, budget / 16).  The budget is Windows' lend to the process (about half the RAM), not the RAM free: 15.92 GB on a 32 GB
// machine with 4.16 GB available (RTX 5070 Ti, Windows 11 26300, driver 610.88), so the engine's host room
// (os::system_memory's available memory) is what bounds what a load pins there.
uint64_t pinned_left(uint64_t budget, uint64_t usage);
// flyx_backend_api::host_pinned (ABI 83): the process's usage of that segment and the most it may hold (the budget less
// the reserve, and within the machine's reachable commit room less the same reserve), from one reading; *cap 0 where
// nothing caps it.
int host_pinned(uint64_t* usage, uint64_t* cap);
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
// 256 MiB to 1 GiB), allocations land in host memory.  kPagedFloor for one allocation of any size; kPiecesFloor for
// memory mapped from pieces of kPieceBytes at most (device_pieces: a session's arena, the K/V's device parts, the
// prefill and staging pools), which the driver places as it does allocations that small.
constexpr size_t kPagedFloor = 768ull << 20;
constexpr size_t kPieceBytes = 8ull << 20;
constexpr size_t kPiecesFloor = 256ull << 20;
std::string describe(const BackendOptions& o);

// ---- weights ---------------------------------------------------------------------------------
uint16_t float_to_bf16(float f);
// A GGML NVFP4 tensor ([N, K], K % 64 == 0) as the NVFP4 planes: q [N][K / 2] (two e2m1 codes a byte, low nibble
// first), s [N][K / 16] (an e4m3 scale per 16); its row scale is 1. order (optional): the stored row of row r.
void ggml_nvfp4_planes(const flyx_tensor_view* v, const std::function<size_t(size_t)>& order, uint8_t* q,
                       uint8_t* s);
// y (+)= x W^T (+ bias: N values, or null) for a weight in either format; gemm_presplit: x is in the launch's scratch
// already.  The bias is add_bias's add onto y after the GEMM (where a kernel adds it in its epilogue, the same add).
void gemm(const float* x, int ldx, const Lin& W, int N, int K, float* y, int ldy, int rows, bool accumulate,
          const Launch& L, const float* bias = nullptr);
void gemm_presplit(const Lin& W, int N, int K, float* y, int ldy, int rows, bool accumulate, const Launch& L,
                   const float* bias = nullptr);
// Whether gemm reads a round's 1..16 rows of x as three bf16 parts, which a producer may then write itself.
bool gemm_reads_split(const float* x, int ldx, const Lin& W, int K, const Launch& L);
// A round's projections on packed weights of one type whose inputs, in 8 bits, are in the launch's scratch already,
// one input after the other (gemm_blocks_round_group): each run the bits of gemm_presplit on its input's rows.
void gemm_group(const RoundGroupRun* runs, int n, int inputs, int K, int rows, const Launch& L, bool asked = false);
// A sparse MoE's router logits y = x W^T where gemm reads W's exact float32 values (a round's rows, a pass of 16 or
// fewer) and the router has more than 128 outputs: gemm's bits from a launch that asks for the weights ahead of the
// rows (router_f32).  False where gemm reads W otherwise and for 128 outputs or fewer (linear_f32's kernel of eight
// warps an output, whose order of sums is not router_f32's): nothing is launched.
bool gemm_router(const float* x, int ldx, const Lin& W, int N, int K, float* y, int ldy, int rows, const Launch& L);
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
  float* lora = nullptr;  // the target's adapters' first products (RowNeeds::lora a row; none without adapters)
  float* lora_part = nullptr;  // their slices' sums (lora_down_rows; RowNeeds::lora_part a row, kLoraEarlyRows rows)
  float* pli = nullptr;  // the pass's per-layer inputs (RowNeeds::per_layer a row; Gemma 4's E2B / E4B)
  int* lora_ids = nullptr;  // a sparse MoE's routes as expert ids, before moe_place_ids makes them slots (its adapters')
  // Inkling-2 pass-local scratch (null for models without RelAttnBlock / MoeBlock).
  float *ple_embed = nullptr, *ple_input = nullptr;
  int* ple_ids = nullptr;
  float* index_proj = nullptr;
  float *hc_wide = nullptr, *hc_norm = nullptr, *hc_inject = nullptr;
  float *res_bank = nullptr, *prelude_cur = nullptr, *prelude_blocks = nullptr;
  float *loop_bank = nullptr, *loop_bank_out = nullptr, *loop_msg = nullptr;
  float *inp_saved = nullptr, *attn_in = nullptr;
  float *ctrl_cat = nullptr, *ctrl_gate = nullptr, *ctrl_gf = nullptr;
  float* ctrl_scratch = nullptr;  // loop_control's (rounds, and passes of FLYX_MAX_ROWS rows or fewer)
  float *rel_q = nullptr, *rel_btab = nullptr, *sink = nullptr, *kv_conv = nullptr, *kv_dyn = nullptr;
  float *post_raw = nullptr, *post_out = nullptr;
  float* pending_post_conv_weights = nullptr;
  int* moe_idx = nullptr;
  int gather_rows = -1;
  size_t part_floats = 0;       // round attention partials deferred to build_seq's transient scratch pool
  size_t part_cap_floats = 0;   // prefill attention partials capacity in floats carved into `part`
  size_t gather_buf_bytes = 0;  // gather_bytes(pairs) deferred to build_seq's transient scratch pool
  uint8_t* gathered = nullptr;  // gather_bytes(pairs): the selected experts' copies, a projection at a time
  int* gather_ids = nullptr;
  int* gather_slot = nullptr;   // gather_plan's copy a pair makes
  // The hybrid cold experts (rounds): the sequence's mailbox (mapped host memory), its visits' record, and the GPU's
  // gate|up ids and gather copies without the CPU's pairs.
  HybridMailbox* hybrid_box = nullptr;
  HybridVisit* hybrid_visit = nullptr;
  int *hybrid_ids = nullptr, *hybrid_copy = nullptr;
  float* moe_guess = nullptr;  // rounds: the experts' scores moe_prefetch guesses from (n_experts floats), then
                              // the rows' mixed residual, the first of which moe_guess_scores reads (hidden floats
                              // a row, up to FLYX_MAX_ROWS rows)
  // moe_act: the activations in float32, or in bf16 where a fused round's gate|up GEMM writes the down GEMM's input
  float *moe_w = nullptr, *moe_gu = nullptr, *moe_act = nullptr;
  MoeScratch moe_sc{};  // the expert GEMMs' staged inputs, their grouping and the down projection's slots
  GdnBufs pre{};  // GDN prefill scratch (prefill set only)
  Scratch scratch{};  // the GEMM inputs the kernels stage
};

// RowBufs::lora_part: the slices' sums of lora_down_rows (an adapter's first product) for up to these rows, which it
// may split over K (more rows: each block every slice, the same bits).
constexpr int kLoraEarlyRows = 128;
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
  bool q8 = false;  // weights with inputs in 8 bits: a prefill scratch holds their GEMMs' runs of K side by side
  size_t round_q8 = 0;  // the 8-bit values a round's group launch stages at most (RelAttnBlock::in_group: its three
                        // inputs of FLYX_MAX_ROWS rows), which a round set's scratch holds (scratch_bytes)
  int ple_embed = 0, ple_input = 0, ple_heads = 0;
  int hc_streams = 0, index_proj = 0, index_group = 0, index_keep = 0;
  int max_bank = 0, max_loop_rank = 0;      // Inkling-2 AttnRes bank depth & loop gate rank
  int rel_q = 0, max_rel_nh = 0, max_rel_extent = 0, sink = 0, kv_dim = 0, kv_dyn = 0;
  size_t pending_post_conv_weights = 0;
  int moe_experts = 0, moe_topk = 0, moe_inter = 0;
  bool moe_nvfp4 = false;                   // NVFP4 expert planes: a prefill scratch holds their FP4 inputs
  size_t moe_mmq_inputs = 0;  // largest staged input per prompt token among eligible expert projections
  // every MoE block's experts MXFP4 pass experts (mxfp4_pass_moe: gpt-oss's): a pass's rows through the experts at
  // once, on the MXFP4 pass kernels (MoeScratch::mxfp4_passes)
  bool moe_mxfp4 = false;
  bool moe_bf16 = false;   // MXFP4 experts with bf16 inputs (FLYX_ACT_BF16): the MoE stage holds their rows in bf16
  // no MoE block with an NVFP4 expert (Gemma 4's GGML blocks or bf16 experts): a pass's rows through the experts at
  // once there too (moe_chunk_rows)
  bool moe_pass = false;
  // every projection of the stack NVFP4 (an MTP layer's aside): its 1..16-row GEMMs read their inputs' high plane alone
  // (a round set's planes gemm_tuning_nvfp4_planes_at into its scratch: lay_out), its 17..64-row ones the weights once
  // (wide=auto)
  bool fp4 = false;
  bool dspark = false;
};

// option head_cert: head_certify's scratch (row norms, bound keys, surviving columns and their count), shared in shape
// by each sequence and by batch rounds.
struct CertScratch {
  float* norms = nullptr;  // activation norms followed by input rounding residual norms, each [rows]
  int *key = nullptr, *cols = nullptr, *count = nullptr;
};

// Where the load's time went (open_model reports it with verbose): GGML blocks read from the file and laid out
// on the host, and copied to the device.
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
// other kGraphOtherBytes, and the graphs it holds (a conditional node's bodies: DV's canvas pass, regions/layers.cpp;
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
};
// A session's room holds a graph of every round plan lowered: what a greedy round of it takes on a session whose
// K/V are all on the GPU and read exactly (its first graph, the load's, or one captured on a session of
// kGraphCountCtx tokens), and what the session's other rounds of it take more, in kernel and copy nodes (measured on
// the tiny test model's rounds, -v):
//   kGraphHeadNodes      a plan counted at another head's graph than the one a round runs (heads differ by a few
//                        kernels: Qwen3-0.6B's greedy round 322, sampled with a penalty 318);
//   kMtpWindowNodes      an MTP draft step where the context holds more than 8 MTP windows (the window's gather: +3);
//   kTierNodes           a cache in tiers (its stagings: +2);
//   kStrataNodes         a low-bit copy the session's rounds read (+3; +6 with the copies in host memory or about
//                        auto's switch; +10 with both: 12, a fifth more); a copy in host memory read a chunk at a time
//                        through the copy ring, past its first chunk 2 kernels a chunk (another scan, another copy of
//                        the positions written since its DMA), a stage kernel a chunk without DMA (stage_dma=0), and,
//                        staged ahead, 2 branches a chunk between the stage stream and the attention's (the graph's
//                        first kGraphForkBytes, each other kGraphForkMoreBytes); its DMA's copies, from host memory,
//                        nothing (graph_size prices no copy to or from host memory).
// And a share of a batch graph (graph_keep: what the session's graphs may hold), and a kGraphPoolPart-th of that more,
// which they may not hold, for the driver's pool (graph_room: what seq_bytes counts): it keeps what the graphs a
// session gave up held and gives that to later graphs only where they fit.  In the memory tests, where sessions give up
// graphs for others again and again, the device lost 0.72-0.77 (K/V on the GPU) to 0.96-0.99 (K/V and copies in host
// memory) of what their graphs held at these prices: the part leaves room for a driver that takes a quarter more.
constexpr int kGraphCountCtx = 64;
constexpr size_t kGraphHeadNodes = 8, kMtpWindowNodes = 3, kTierNodes = 2, kStrataNodes = 12;
constexpr size_t kGraphPoolPart = 4;
struct PlanGraph {
  size_t bytes = 0;       // its counted graph's (graph_size); 0 where its round's capture failed
  int mtp_steps = 0;      // its MTP draft steps
  bool counted = false;
  int target = 0;         // the class of its target among the model's round plans (runner.cpp target_class); 0: none yet
};
// A graph the session launched in its last kGraphRecent rounds stays when another needs room: that round runs without
// a graph instead, and the session tries no other capture for kGraphRecent rounds (rounds of kinds that alternate
// never take each other's place, round after round).
constexpr unsigned long long kGraphRecent = 8;

// Fixed-capacity graph cache key for a batch round (no heap allocation per launch).  A graph of a round's rows alone
// (launch_batch: a stack whose rows' pass launches nothing of a sequence's own) is kept by `rows`, the round's rows,
// and `target`, the class of the plans' target (runner.cpp target_class), with one entry: the lead sequence, whose
// buffers hold the rows.  Both are 0 in the key of a graph of the sequences' whole rounds, an entry for each sequence.
struct BatchKey {
  int n = 0;
  bool cert = false;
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
    if (cert != o.cert) return cert < o.cert;
    for (int i = 0; i < n; ++i)
      if (seqs[i] != o.seqs[i]) return seqs[i] < o.seqs[i];
    if (target != o.target) return target < o.target;
    return rows < o.rows;
  }
};

// Scratch buffers for batched DFlash2 drafting (2+ sequences sharing DFlash2 weight reads, up to FLYX_MAX_ROWS).
struct BatchDFlash {
  int* dtok = nullptr;
  float *dx = nullptr, *dh = nullptr, *dhc = nullptr, *dtmp = nullptr;
  float *dproj = nullptr, *dact = nullptr, *ddelta = nullptr, *dq = nullptr;
  int* cand = nullptr;
  float *unary = nullptr, *hid = nullptr;
  int ld_dproj = 0, ld_dact = 0;
};

// A round's sequences that draft with DSpark together (regions/batch_rel.cpp; the sequences of a group in one
// launch of each kernel).  Their block rows, `rows` of them: the rows of a round of several sequences
// (BatchRounds::seq_rows), a group's after the rows of the groups before it: the residual, the normed rows, the
// projections (ld_proj a row), the attention's and SwiGLU's rows (ld_act), the queries, the drafts' normed rows and
// the attention's partials.  `seqs` rows, a row a sequence (a drafting sequence has two block rows and more, and a
// round FLYX_MAX_ROWS sequences at most): its anchor and the anchor's embedding (the target's hidden width); the
// draft steps' state: its last token, its Markov state and vector (the Markov rank), its joint row (2 rank + 2
// hidden) and that row's projection (3 rank), the Markov head's candidate scores (kDraftCandCap) and the Markov
// embedding's row (rank).
struct BatchDSpark {
  int rows = 0, seqs = 0;
  float *x = nullptr, *h = nullptr, *proj = nullptr, *act = nullptr, *q = nullptr, *hn = nullptr, *part = nullptr;
  int ld_proj = 0, ld_act = 0;
  int *tok = nullptr, *prev = nullptr;
  float *emb = nullptr, *state = nullptr, *joint = nullptr, *jout = nullptr, *markov = nullptr, *bias = nullptr,
        *w1 = nullptr;
};

// A round's drafting by its stack's drafter for the sequences that draft with it together (regions/batch_rel.cpp
// rel_draft), for the model's report: those sequences, the groups they drafted in, and the groups of them that ran
// on the round's side stream.
struct DraftGroups {
  int seqs = 0, groups = 0, side = 0;
};

// Rounds of several sequences (runtime/runner.cpp launch_batch, regions/batch.cpp): each sequence's
// rows after the one before it, at most FLYX_MAX_ROWS sequences and seq_rows rows in all, borrowing the lead
// sequence's row/logits/cert buffers on the batch stream (every participating sequence is synchronised on ready_ev /
// done).  Its graphs are kept by the sequences and plans they ran, each in its sequences' rooms for graphs: an equal
// share of what it takes in each one's graph_held; a graph of a round's rows alone (BatchKey::rows) by the lead
// sequence, the rows and the target, in the lead's room.
struct BatchRounds {
  // LRU cap on cached batch graphs: a graph of the rows alone for every count of rows a round takes
  // (FLYX_MAX_WIDE_ROWS) of eight leads.  The sequences' rooms bound what the graphs hold; the cap only keeps their
  // number finite, and a graph it drops costs a wait for the batch stream (drop_batch_graph).
  static constexpr size_t kMaxGraphs = 8 * FLYX_MAX_WIDE_ROWS;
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
    bool by_sequence = false;  // BatchPass::by_sequence of the round it holds
    DraftGroups drafted{};     // BatchPass::drafted of the round it holds (a graph of a whole round: its drafting too)
    std::vector<signed char> kernels{};  // a graph of rows alone: BatchRounds::seq_kernels of the round it was made of
    uint64_t gather_gen = 0;  // the weights' and K/V's addresses it was captured with (graph_gen), as RoundGraph's
  };
  cudaStream_t st = nullptr;
  // The round's narrow GEMMs of a stack beside its wide ones (Launch::side); ahead of the rows' pass, every other
  // group of the sequences that draft together (regions/batch_rel.cpp rel_draft).
  SideStream side{};
  BatchDFlash dflash{};     // allocated only when the model has a DFlashBlock with 2 * block <= FLYX_MAX_ROWS
  BatchDSpark dspark{};     // allocated only when the model has a DSparkBlock and its rounds the tables below
  // A stack of relative-position attention (regions/batch_rel.cpp): the round's tables on the device, seq_entries
  // RelSeq (seq_rows a ShortConv state: a row's sequence in that state's launches), written for each round from
  // one of kSeqSlots page-locked copies in turn; seq_ev: a slot's last upload has run.  Null: none.
  // seq_rows: the most rows such a round takes, every sequence's together (flyx_bmodel::batch_rows: the round's
  // rows lie in its lead sequence's buffers and logits, which hold that many).
  static constexpr int kSeqSlots = 4;
  RelSeq *seq_dev = nullptr, *seq_host = nullptr;
  size_t seq_entries = 0;
  int seq_rows = FLYX_MAX_ROWS;
  unsigned seq_slot = 0;
  cudaEvent_t seq_ev[kSeqSlots]{};
  // What picks the kernels of the round's attention launches, a value a relative attention block (seq_tables writes
  // them with the tables: rel_seqs_kernels; -1: sequences a launch does not take together), and whether the rows'
  // pass of this model's rounds is kept as a graph of its own (false once such a pass launched a sequence's own).
  std::vector<signed char> seq_kernels;
  bool rows_graphs = true;
  // A stack of hyper-connections (regions/batch_hc.cpp): a stream a sequence past the round's first, on which that
  // sequence's launches on its own state run beside the other sequences' (forked from the round's stream and joined
  // back to it: seq_sides[0].fork, each one's join).  seq_abreast: the most of them the model's rounds take (0: none,
  // its sequences launch one after the other); they are made as rounds of more sequences come (abreast).
  std::vector<SideStream> seq_sides;
  int seq_abreast = 0;
  cudaEvent_t done = nullptr;  // the last batch round: the sequences' streams wait for it
  // The last batch round's lead sequence, whose logits hold the head's rows of all its sequences, and the lead's
  // seq_no after it: the rows are that round's until the lead launches again (read_logits).  Null: none, or freed.
  flyx_seq* last_lead = nullptr;
  unsigned long long last_lead_no = 0;
  std::map<BatchKey, CachedGraph> graphs;
  std::map<BatchKey, uint32_t> hits;  // launches seen before graph capture
  bool graphs_ok = true;
  // batches of two sequences and more (verbose report); graphed: those launched from a graph; by_sequence: those
  // with a launch a sequence of a kernel on the sequences' own state (BatchPass::by_sequence); drafted: their
  // drafting by the stack's drafter, summed (BatchPass::drafted)
  long launched = 0, captured = 0, rows = 0, sequences = 0, graphed = 0, by_sequence = 0;
  long draft_seqs = 0, draft_groups = 0, draft_side = 0;
  std::mutex mu;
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

// Physical VMM pieces backing the model's prefill workspace, shared with sessions' strata copy pools.
// Ref-counted so existing sessions keep valid mappings if a wider plan grows the slab past its addresses.  At one range
// of addresses reserved for wider ones (prefill_vmm_resize): handles back [0, bytes) of it; kept, the pieces after
// them a narrowing unmapped that a pool still maps (the device keeps them while it does), mapped again first when it
// widens; holders, the pieces each pool maps from the start (hold, unhold).
struct VmmSlab {
  std::vector<unsigned long long> handles, kept;
  size_t gran = 0, bytes = 0;
  std::mutex mu;
  std::multiset<size_t> holders;
  void hold(size_t pieces);
  void unhold(size_t pieces);
  size_t held();  // the most pieces a pool maps
  ~VmmSlab();  // runtime/tiers.cpp
};

// reserve: the addresses to reserve for the slab and the wider ones it may become (at least `bytes`).
void* prefill_vmm_alloc(flyx_bmodel* m, size_t bytes, size_t* actual_bytes, size_t reserve = 0,
                        const std::source_location& where = std::source_location::current());
void prefill_vmm_free(flyx_bmodel* m);
// Testing: the next prefill_vmm_alloc's zeroing of its fresh slab fails with `error` (a cudaError_t) instead of
// reaching the device; 0 disarms.
void prefill_zero_fault_for_test(int error);
// The slab made `bytes` (rounded to pieces) at its own addresses: narrower, the pieces past it unmapped and released
// but those a pool still maps (kept); wider, kept pieces mapped again and new ones made, those zeroed.  false where it
// cannot (no slab, or past its reserved addresses: the caller makes a new one); throws as allocations do where wider
// pieces find no room, the slab then as it was.  *fresh: the first byte of the pieces made new (bytes where none).
bool prefill_vmm_resize(flyx_bmodel* m, size_t bytes, size_t* fresh);
// Release any kept physical pieces above the current max holder count (called under m->prefill_mu after unhold).
void prefill_vmm_reclaim(flyx_bmodel* m);

// keep_lent_pages (ABI 75): the device pages a prefill loan's lend frees (relocate_expert_page), kept while on for
// its temporary plan's buffers (lent_pages_range) and, once that plan is freed, for the grow that returns them, so a
// loan neither frees nor takes device memory.  Windows gave back as free memory about half of what a lend freed (NVML's
// and cudaMemGetInfo's alike, unchanged 5 s later), and placed the 8 MiB pieces of a workspace taken again past it in
// host memory: Inkling-2-Mini NVFP4, a 32K-token prompt, 2048-row loan passes, RTX 5070 Ti 16 GB, driver 610.88: 17 and
// 18 of the workspace's 39 chunks of 32 MiB written at 40 to 150 GB/s, not some 800, its first pass 41.7 s, not 0.2.
// Each a granule's handle, unmapped; off frees them.  Its lock is taken last.
struct LentPages {
  std::mutex mu;
  bool on = false;
  std::vector<unsigned long long> handles;
  LentPages() = default;
  LentPages(const LentPages&) = delete;
  LentPages& operator=(const LentPages&) = delete;
  ~LentPages() { set(false); }
  void set(bool keep);                // off: the kept pages freed
  bool take(unsigned long long* h);   // a kept page, if any
  bool keep(unsigned long long h);    // kept (while on); false: the caller frees it
  size_t kept();                      // the pages kept
  void free_kept();                   // the pages kept freed, keeping on (runtime/tiers.cpp, as the above)
};

// Device memory as one address range mapped from pieces of kPieceBytes (the last one shorter), so Windows places it
// as it does allocations that small (kPiecesFloor); freed with the object.  alias: one piece of the granularity
// mapped at every offset, for a sequence that is only captured, never run (graphs.cpp count_round_graphs).
struct DevicePieces {
  unsigned long long va = 0;
  size_t bytes = 0;   // the range's, a multiple of the granularity
  size_t mapped = 0;  // of it mapped so far (what release unmaps)
  std::vector<unsigned long long> handles;
  bool granule_mappings = false;
  LentPages* lent = nullptr;  // release() gives the handles to it while it keeps pages (lent_pages_range)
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
void* expert_pages(size_t total, size_t resident, DevicePieces* out, std::span<const uint8_t> placement = {},
                   const std::source_location& where = std::source_location::current());
// `bytes` of device memory a granule a page, the pages `lent` keeps first, new ones for the rest (device_room's for
// them); its release gives them back to `lent` while it keeps pages.  Null as device_pieces; throws as it does.
void* lent_pages_range(size_t bytes, DevicePieces* out, LentPages* lent, const std::source_location& where = std::source_location::current());
// A contiguous view of existing granule handles. The mappings borrow their backing.
void* expert_page_view(const std::vector<unsigned long long>& handles, DevicePieces* out);
cudaError_t movable_weight_copy_done(cudaStream_t stream);
int movable_weight_remap_fault();
// Device memory a model's weights are carved from while it binds them (ModelAllocations::packing): one range of
// addresses as large as the device, reserved at the first carve and mapped in pieces as the carving reaches them, so
// each weight takes what it asks, 256-byte aligned.  cudaMalloc gives each allocation of 2 MiB or more whole 2 MiB
// pages: Qwen3.8-27B Q4_K_M at 58 of 64 layers took 0.47 GB past its 14.37 GB of weights that way (394 such
// allocations; RTX 5070 Ti, driver 595.112.07), NVFP4 Inkling-2-Mini at 104 experts 0.16 GB, which neither the load's
// estimate nor memory() counted.  Nothing carved is given back before the model closes: what a load releases or moves
// later (streamed layers' planes, mapped expert pages, the head's copies kept for speed) is allocated apart.
struct DeviceArena {
  DevicePieces pieces;  // the range reserved; mapped so far: pieces.mapped
  size_t used = 0;      // carved so far
  bool off = false;     // no pieces here (no VMM, or the driver refused them): every weight allocated alone
  // The next `bytes` of the range, mapping pieces as needed; null where the arena is off or the range is full (the
  // caller allocates the weight alone).  Throws OutOfDeviceMemory where a piece finds no room (device_room).
  void* carve(size_t bytes);  // runtime/tiers.cpp
};
// The page moves below remap expert pages at quiescence.  Where the driver refuses one of their remaps they throw
// PageMoveRefused, the handles they keep as before the call (the page's mapping then maybe gone: remap_expert_page
// puts the handle the caller's tables name back); another error (a copy's) a std::runtime_error.
void replace_expert_view_page(DevicePieces& view, size_t page, unsigned long long handle);
void copy_expert_pages(const DevicePieces& a, size_t ai, const DevicePieces& b, size_t bi, uint8_t* scratch);
// The two pages' backings swapped (their handles, once both are mapped again).
void exchange_expert_backing(DevicePieces& a, size_t ai, DevicePieces& b, size_t bi);
// The page's backing moved to the device (to_device) or to pinned host memory, its bytes kept: a new piece at the other
// location, the bytes copied into it, the page's own address remapped onto it and the old piece released.  The address
// stays, so captured graphs stay valid.  Throws OutOfDeviceMemory where the device has no room for the piece.  Only
// at quiescence (no round reads the page).  `lent` (keep_lent_pages): a page to the device takes a kept page before a
// new one, and one to host memory leaves its device page kept, not freed, while it keeps pages.  A copy the device
// refuses for memory throws OutOfDeviceMemory (to_device) or OutOfHostMemory with the page as it was, as a refused
// piece does: CUDA keeps no such error, and WDDM refuses a copy while the machine's memory is short.
void relocate_expert_page(DevicePieces& pieces, size_t page, bool to_device, LentPages* lent = nullptr);
void copy_prepared_expert_page(const DevicePieces& source, size_t index, DevicePieces& destination, bool to_device);
// The batch's VA remains owned by the model if cleanup is refused. Its mapped pages form a prefix.
struct ExpertRelocationStaging {
  unsigned long long address = 0;
  size_t bytes = 0, mapped = 0;
  ExpertRelocationStaging() = default;
  ExpertRelocationStaging(const ExpertRelocationStaging&) = delete;
  ExpertRelocationStaging& operator=(const ExpertRelocationStaging&) = delete;
  ~ExpertRelocationStaging();
  int clear();  // zero on success, otherwise the driver's result, with unfinished cleanup retained
  void release();  // throws PageMoveRefused while unfinished cleanup is still owned
};
// Relocate a plane's pages in order, reducing the batch size if its staging reservation is refused.
// The callback publishes a committed page's residency and prompt aliases.
// On failure, changing is the page whose original VA or aliases need repair, or SIZE_MAX if none do.  A batch's copy
// the device refuses for memory throws as relocate_expert_page's does, the batch's pages as they were.
void relocate_expert_pages(DevicePieces& pieces, std::span<const size_t> pages, bool to_device, LentPages* lent,
                           ExpertRelocationStaging& staging, size_t& changing,
                           const std::function<void(size_t)>& committed);
// The page mapped at its address to `handle` again, readable and writable by the device (whatever was there unmapped
// first; a few tries): after a refused move, the handle the caller's tables name.  False where the driver still
// refuses.  Its own driver calls take no injected fault (vmm_fault_for_test).
bool remap_expert_page(DevicePieces& pieces, size_t page, unsigned long long handle) noexcept;
// Testing (the moves above, as WDDM refuses a remap now and then): the driver calls of page moves, and those making the
// host pages of expert_pages, numbered from 1 once armed, calls `first` to `first + count - 1` fail with `result` (a
// CUresult) instead of reaching the driver; `count` 0 disarms.  Off unless a test arms it.
void vmm_fault_for_test(int first, int count, int result);
// Testing: the driver calls vmm_fault_for_test has counted since it was last armed.
int vmm_fault_calls_for_test();
// Testing: refuse batched staging reservations larger than this many pages. Zero disarms and resets the count.
void vmm_limit_expert_staging_for_test(size_t pages);
// Testing (a relocation's copy refused, as WDDM refuses one while the machine's memory is short): the waits for
// relocate_expert_page's and relocate_expert_pages' copies, numbered from 1 once armed, waits `first` to
// `first + count - 1` answer `error` (a cudaError_t) after the copies ran; `count` 0 disarms.
void expert_copy_fault_for_test(int first, int count, int error);
// Testing (a copy refused, as WDDM refuses one while the machine's memory is short): the next flyx_seq::qsa_collect
// answers `error` (a cudaError_t) after its copies ran, once; 0 disarms.  cudaErrorMemoryAllocation and
// cudaErrorInvalidValue come from calls the runtime refuses, so its last error is what a real refusal leaves (CK clears
// out of memory; it keeps an invalid value).
void qsa_collect_fault_for_test(int error);
size_t vmm_expert_staging_refusals_for_test();
// Testing: every request boundary that moves mapped expert pages exchanges at least `pairs` page pairs, the best by
// what they save even where they save nothing, so a test can count on a page move whatever the moves would repay; 0
// disarms.
void expert_move_pairs_for_test(int pairs);
// A driver result (a CUresult) for an expert page of `bytes`: nothing where it succeeded.  A refusal for want of
// memory is OutOfHostMemory for a page of host memory (`host`) and OutOfDeviceMemory for one of device memory; another
// error a std::runtime_error naming `what`.
void expert_page_check(int result, bool host, size_t bytes, const char* what);
// The CPU's reads of a host-located expert page (the hybrid cold experts' workers), beside the device's access; a
// remap drops them.  False where the driver refuses.
bool grant_host_reads(const DevicePieces& pieces, size_t page);
// Whether the device maps memory in pieces (VMM: its capability and the driver's functions), and the floor
// device_room keeps below memory made of them: kPiecesFloor for pieces of kPieceBytes at most, kPagedFloor where the
// granularity is larger or there is no VMM (one allocation instead).
bool vmm_supported();
// The physical piece size DeviceArena maps when VMM is active (0 when VMM is off and alloc() uses cudaMalloc).
size_t weight_arena_piece();
bool expert_pages_supported();
// Tests: how long a probe refused for want of host memory stands before a call probes again (ms; 5,000 by default).
void expert_pages_retry_for_test(int ms);
// Why expert pages are not supported here (empty where they are): the driver's VMM missing, turned off in this process
// by a refusal of device pieces, or host-backed pages refused.
std::string expert_pages_refusal();
// Tests: VMM as a refusal of device pieces leaves it for the process (on), and back (off).
void vmm_fallback_for_test(bool on);
size_t pieces_floor();
// Minimum VRAM reserve floor the backend requires for its device allocations (Windows WDDM: pieces_floor(); 0 elsewhere).
uint64_t device_reserve_floor();
// The copy ring (flyx_seq::copy_ring): the positions a buffer holds, a multiple of 32, for a copy read `chunks` of the
// scan's `splits` at a time at contexts of `cap` positions at most (the keys a chunk's splits read wherever a round
// graph runs: kCopyPlanReach, and whole tiles); all of a copy (strata_positions) where that is no more.  A buffer's
// bytes for one cache's copy: its codes (whole 16s) and grids, K's and V's, each 256-byte aligned.
int copy_chunk_positions(int cap, int splits, int chunks);
size_t copy_chunk_span(const KvBuf& b, int positions);
// strata_copy_chunks=0 (auto): a copy at the full context in this many chunks where the ring is used.
constexpr int kCopyChunksAuto = 16;
// The device bytes a session's pool takes of its own (flyx_seq::pool_finish) for `need` bytes of copies on the device
// and the copy ring past them: they overlay the K/V stagings, idle while rounds read only the copies, and past them
// the model's prefill slab (`prefill_avail` bytes, the model's: 0 without one); only past both their own.
size_t pool_owned(size_t need, size_t staging_bytes, size_t prefill_avail, size_t gran);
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
// what whole copies' buffers take past the ring's (`whole_more`): with those positions given back whole copies fit.
// Below both the ring is what holds the copies the GPU keeps; else whole copies, whose DMA overlaps the layers
// between them rather than only the ring's buffers' worth.
bool copy_ring_buys(size_t positions_bytes, size_t whole_more, size_t copy_bytes, int hosted = 0,
                   int copies = 0, int chunks = 1, bool stage_ahead = false, CopyRingTiming timing = {});

// The window the rows of a ring of slots read (KvBuf::swa_ring): the state table's, or the one the load's options
// gave the cache (the MTP layer's, DSpark's Full layer's).
inline int ring_window(const KvBuf& b, const KvSpec& k) { return b.window > 0 ? b.window : k.window; }

// A layer-major prompt pass (option prefill_layer_major; docs/design/numerics.md, class K): a pass of more rows than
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
  int auto_sub = 0;             // option auto: the sub-passes' rows prefill_rows_like chose (0: none yet)
  DevParams* params = nullptr;  // a sub-pass's device parameters (P moved to its first row), `slots` of them
};
// A layer-major pass cuts on the recurrence grid and keeps both sides on the prefill arithmetic path.
inline int layer_major_subs(int64_t rows, int sub_rows) { return int((rows + sub_rows - 1) / sub_rows); }
std::vector<int> layer_major_boundaries(int rows, const LayerMajor& lm, int position);

}  // namespace flyx::cuda

namespace flyx::cuda {
struct ColdWorkspace;
struct LayerRing;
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
}  // namespace paged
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
  // Written by the model's own load and residency moves (one at a time: bind, or under the pages' lock), read by
  // another model's load estimate at any time (open_models_pinned): atomic, never a torn or racing read.
  std::atomic<size_t> pinned_bytes{0};
  // Device bytes held by the model's paged VRAM PagePool (updated by PagePool's accounting callback).
  std::atomic<size_t> paged_dev_bytes{0};
  // Backend's own counters for paged weight host slabs (updated by HostSlab::allocate/release).
  std::atomic<size_t> pinned_weight_bytes{0};
  std::atomic<size_t> pageable_weight_bytes{0};
  ~ModelAllocations() {
    for (const auto& entry : allocs) cudaFree(entry.first);
    for (void* p : host_allocs) cudaFreeHost(p);
  }
};

struct flyx_bmodel : ModelAllocations {
  bool cpu_expert_arithmetic = false;
  // ABI 84: the core's reads of the model file (flyx_open_options::file_reads) while bind copies the weights; null
  // outside open_model, and where the core gives none (the loader reads the mapping).
  const flyx_file_reads* file_reads = nullptr;
  int ple_placement = FLYX_PLE_AUTO;
  bool ple_auto = false;  // ple_placement is auto's choice (the estimate's), not the options'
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
  std::unique_ptr<flyx::cuda::OffloadRuntime> offload;
  // Declared before paged_weights so ~PagedWeightsState joins tail_thread before ~PagedRuntime destroys transfer_engine_.
  std::unique_ptr<flyx::cuda::paged::PagedRuntime, flyx::cuda::paged::PagedRuntimeDeleter> paged;
  std::unique_ptr<flyx::cuda::paged::PagedWeightsState, flyx::cuda::paged::PagedWeightsDeleter> paged_weights;
  bool paged_any_pageable_decode = false;  // true when active decode plan has >= 1 PageablePool cold expert_group
  bool allows_graphs() const { return opt.graphs && (!offload || offload->allows_graphs()); }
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
  // FLYX_KV_AUTO's measurements (prepare_strata_advice), for the context they were measured at: advise_switch decides
  // from them (strata_profile::decide) for any layout of it.  Null: none (Phase 1's rule).
  std::shared_ptr<const flyx::cuda::strata_profile::Evidence> strata_evidence;
  std::string strata_evidence_geometry;  // the placement it was measured on (ResolvedPlacement::geometry)

  // The model as blocks (blocks.h), built by bind() at open: blocks[i] is the
  // description's block i, so program nodes name them by the same index.
  std::vector<flyx::cuda::Block> blocks;
  flyx::cuda::StateTable states;
  int hidden = 0, vocab = 0;  // the residual stream's width, the vocabulary
  int mtp_block = -1, dflash_block = -1;  // the drafters (at most one of each), -1: none
  int dv_block = -1, dspark_block = -1;   // DV and DSpark drafters, -1: none
  int eagle4_block = -1;                  // the EAGLE-4 drafter (it drafts a step a draft, as MTP), -1: none
  int kv_shared_mtp_block = -1;           // the kv-shared MTP drafter (a step a draft, as MTP), -1: none
  int head_block = -1;                    // the head they read
  std::unordered_map<int, float*> vec_weights;  // 1D device vectors referenced by FLYX_NODE_RES_MIX (weight index -> GPU)
  flyx::cuda::RowNeeds need;

  // The rows the shared prefill buffers hold: the widest prefill plan alive (prefill_plans).  A wider plan replaces
  // them; with VMM (prefill_slab) a narrower one replaces them too once no wider plan is alive (ensure_prefill_rows).
  int prefill_rows = 0;
  bool startup_cold_probes = false;  // enabled by the measured pass planner
  std::multiset<int> prefill_plans;  // shared prefill widths (lower, plan_free; under prefill_mu)
  std::multiset<int> owned_prefill_widths;  // independent non-temporary plans' sub-pass widths, for new sequences
  int prefill_align = 1;  // gdn_chunk_align() when every GDN block takes the chunked prefill recurrence
  // CUDA's y/z grid size for the shape-only allocator. Open also checks the device and model kernel offsets.
  int prefill_launch_rows = 65535;
  bool can_place_dense_layers = false;
  bool can_place_experts = false;
  bool can_place_embed = false;
  int res16 = -1;         // residual16(): whether the model's prefill passes may keep the residual in bf16 (-1: unknown)
  // The rows each sequence's round buffers hold (settle_rows): the most of given_rows and batch_rows.
  int wide_rows = FLYX_MAX_ROWS;
  // The most rows one sequence's round may have: FLYX_MAX_WIDE_ROWS where lookup rounds may be wide (open_model) or
  // DV's widest tree's, else FLYX_MAX_ROWS.
  int given_rows = FLYX_MAX_ROWS;
  // The rows a round of several sequences takes in all (the ABI's batch_rows; launch_batch's limit): the options'
  // batch_rows (the GPU's own table's, or the option's) where the model's shared rounds take a wide round's rows
  // (shares_wide_rounds), else FLYX_MAX_ROWS.
  int batch_rows = FLYX_MAX_ROWS;
  // The rows of a wide round the head scores at once (settle_rows): wide_rows where the head's round GEMM is its
  // packed blocks' with inputs in 8 bits, whose launches take a wide round's rows; else FLYX_MAX_ROWS, the head 16
  // rows at a time.  A session's logits hold them (build_seq).
  int head_once_rows = FLYX_MAX_ROWS;
  // The rows of the widest round plan lowered, FLYX_MAX_ROWS at most (a wider one reads strata attention 16 rows at a
  // time): a session's strata scratch holds this many rows, whose log-sum-exps grow with its context.
  int round_rows = 1;
  // A chain round plan past FLYX_MAX_ROWS lowered (a wide lookup round): its strata attention reads the copy 16 rows
  // at a time, so a session's copy ring then holds whole copies, each staged once for all of a round's rows
  // (copy_ring_geometry), rather than chunks every 16 rows would copy again.
  bool wide_round = false;
  flyx::cuda::RowBufs prefill_bufs;  // shared by every session's prefill
  // The prefill buffers' layer-major layout (option prefill_layer_major): sub_rows 0 where passes run as one.
  flyx::cuda::LayerMajor layer_major;
  bool prefill_lm_active = false;  // true when shared prefill_bufs currently hold layer-major banks
  const char* layer_major_model_refusal = nullptr;  // the offload planner's descriptor check
  std::vector<void*> prefill_allocs;
  std::shared_ptr<flyx::cuda::VmmSlab> prefill_slab;  // VMM backing when available (shared with strata pools)
  unsigned long long prefill_va = 0;
  size_t prefill_va_bytes = 0;     // mapped at prefill_va (prefill_slab's bytes)
  size_t prefill_va_reserved = 0;  // the addresses reserved there: prefill_vmm_resize widens within them
  void* prefill_zero_ptr = nullptr;     // scratch counter header re-zeroed after a strata session borrowed the slab
  size_t prefill_zero_bytes = 0;
  flyx_seq* prefill_owner = nullptr;    // session whose strata pool currently occupies prefill_slab (under prefill_mu)
  bool prefill_dirty = false;           // true when prefill_slab was written by a strata session since last prefill
  size_t prefill_bytes = 0;
  std::atomic<size_t> owned_prefill_bytes{0}; // temporary plan-owned wide prefill buffers currently allocated
  flyx::cuda::LentPages lent_pages;          // keep_lent_pages: a prefill loan's device pages between its moves
  int* prefill_tok_host = nullptr;           // pinned staging for passes wider than s->rows_cap (under prefill_mu)
  size_t prefill_tok_host_cap = 0;
  // Shared prefill staging for QSA layers' host K/V ([sink, base) in 1 or 2 slots, double-buffered across QSA layers):
  // allocated with prefill buffers (and priced in prefill_rows_bytes), released when decode rounds run, re-acquired on
  // wide prefill passes under prefill_mu.
  int max_ctx = 0;
  int qsa_stage_positions = 0, qsa_stage_groups = 0, qsa_stage_row = 0, qsa_stage_nkv = 0, qsa_stage_slots = 0;
  int qsa_stage_enc_k_row = 0, qsa_stage_enc_v_row = 0, qsa_stage_chunk = 0;
  bool qsa_stage_fp8 = false;
  size_t qsa_stage_cap_bytes = 0;
  std::atomic<size_t> qsa_stage_held{0};
  flyx::cuda::DevicePieces qsa_stage_pieces;
  void* qsa_stage_raw = nullptr;
  flyx::cuda::KvRef qsa_stage_kv[2]{};
  void *qsa_stage_enc_k[2]{}, *qsa_stage_enc_v[2]{};
  int* qsa_stage_map = nullptr;
  bool qsa_stage_ready() const { return qsa_stage_held.load(std::memory_order_acquire) > 0 && qsa_stage_map != nullptr; }
  // Reusable device staging for multimodal prefill_ex (guarded by prefill_mu; allocated lazily on first VLM prefill).
  float* prefill_embeds = nullptr;
  size_t prefill_embeds_cap = 0;
  int32_t* prefill_embed_rows = nullptr;
  size_t prefill_embed_rows_cap = 0;
  int32_t* prefill_pos3d = nullptr;
  size_t prefill_pos3d_cap = 0;
  cudaEvent_t prefill_ev = nullptr;  // the last prefill pass that used prefill_bufs
  // Held from a pass's wait for prefill_ev to its record, and while the buffers are replaced: sessions on two
  // threads take them one pass after the other.
  std::mutex prefill_mu;                // lock order: prefill_mu before batch->mu
  // The QSA caches' reuse distances over every session's rounds (QsaCtl::reuse, collected at request boundaries and
  // when a session ends: qsa_collect), what seq_size prices a cache of a layout with (qsa_round_bytes).
  struct QsaReuse {
    uint64_t hist[flyx::cuda::kQsaReuseBuckets] = {}, cold = 0, n = 0, tiles = 0, rows = 0;
  };
  std::mutex qsa_mu;
  QsaReuse qsa_reuse, qsa_prompt_reuse;  // rounds' tiles (a row each), prompt passes' (rows: theirs)
  bool kv_fp8 = false;   // the target's K/V caches in e4m3 (open option)
  bool has_certified_head = false;       // an optional head copy survived bind and trim
  const flyx::cuda::BackendOptions opt;  // open()'s options; opt.kernels is what every launch for this model consults
  std::string active_draft_weights;  // effective drafter precision ("nvfp4", "q8", "exact", or "" when none)
  std::shared_ptr<const void> draft_experts;  // the requantized draft-only experts' views (draft_experts.h)
  std::unique_ptr<flyx::cuda::BatchRounds> batch;  // rounds of several sequences
  // Prompt passes' looped attention blocks by how their three loop gate controllers ran (the verbose report as the
  // model closes): together (option loop_ctrl_stack), of those the ones on planes the block's mixes wrote (option
  // attn_res_planes), and a controller a launch.
  std::atomic<long> loop_together{0}, loop_mix_planes{0}, loop_each{0};
  // Round graphs: every round plan lowered (plan_free forgets it) and its graph's size, counted when a
  // session's room for graphs is first asked after it was lowered (graph_room, which seq_bytes counts).
  std::mutex graph_mu;
  int targets = 0;  // the classes given to round plans' targets so far (PlanGraph::target; graph_mu)
  // Round graphs captured and instantiated, and the seconds they took (plan_facts: a switch's recapture).
  std::atomic<uint64_t> graph_captures{0}, graph_capture_ns{0};
  std::atomic<uint64_t> plan_epoch{0};  // the last plan plan_apply applied (ABI 64)
  // Checkpoints whose rings went to host memory after them (runtime/runner.cpp: late_copy), and those given up there
  // because rows had been launched past what the rings keep: close_model's verbose report.
  std::atomic<uint64_t> late_copies{0}, late_lost{0};
  std::atomic<uint64_t> opened_epoch{0};  // ABI 90: backend-owned monotonic epoch assigned on open / residency change
  // Submissions keep this shared until every reader has been enqueued. The
  // residency writer then drains the streams before replacing backing.
  mutable std::shared_mutex residency_mu;
  unsigned open_requests = 0;
  std::atomic<const flyx_seq*> residency_barrier{nullptr};
  bool residency_failed = false;
  // Live sessions bound to this model, drained selectively on paged weight transitions (B3: no cudaDeviceSynchronize).
  std::mutex active_seqs_mu;
  std::vector<flyx_seq*> active_seqs;
  // The one sequence bound to ObjectTable's single-sequence kv_exact / kv_draft / recurrent_state objects, or the build
  // claiming them (paged/slot_owner.h; guarded by active_seqs_mu). A second concurrent session cannot share those
  // mutable buffers without aliasing the first session's KV cache and ShortConv history, so it keeps private
  // per-sequence allocations; only the owner's passes map the objects. owner() is a built, registered sequence only.
  flyx::cuda::paged::SlotOwner<flyx_seq> paged_kv_owner;
  // Cached machine rates and key for plan_facts(): populated once per model so per-request calls do not re-probe.
  std::mutex plan_rates_mu;
  bool plan_rates_ready = false;
  flyx::cuda::PathRates plan_rates{};
  uint64_t plan_machine = 0;
  // host_copy_rate's answer for this load, under plan_rates_mu: one attempt a load, so a measurement that failed (no
  // device room) is not retried by every later caller; a later load can try again through the process's link cache.
  bool host_copy_tried = false;
  double host_copy_bytes = 0;
  // The pinned host-to-device rate a session's stage lane measured (copy_calendar's pieces, flyx_seq::pool_finish):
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
    if (qsa_stage_raw) cudaFree(qsa_stage_raw);
    flyx::cuda::prefill_vmm_free(this);
    for (void* p : prefill_allocs) cudaFree(p);
    if (vision_disk_stage) cudaFreeHost(vision_disk_stage);
  }
  template <class T>
  T* alloc(size_t n, const std::source_location& where = std::source_location::current()) {
    const size_t amount = flyx::cuda::size_mul(n, sizeof(T));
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
    CK(cudaHostAlloc(&p, amount, cudaHostAllocMapped));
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
    CK(cudaHostAlloc(&p, amount, device_alias ? cudaHostAllocMapped : cudaHostAllocDefault));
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
class SplitRound;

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
  // A round of a tree of given drafts (FLYX_GIVEN_TREE) or of its drafter's (FLYX_DRAFT_TREE): its rows by the
  // session's TreeRows, the accepted path compacted after the accept; tree_kv: the K/V caches its attention layers
  // write (flyx_seq::kv indices).  drafted: the drafter writes the TreeRows in the round, the launch does not.
  bool tree = false, drafted_tree = false, has_draft = false;
  size_t resident_routes = 0; // per row, in fully resident MoE visits of a hybrid round
  std::vector<int> tree_kv;
  std::vector<int> checkpoints;  // sorted verify checkpoints for adaptive conditional round graph (empty: fixed width)
  bool earlier_checkpoints = false;  // flyx_program's: a stop may verify a checkpoint before the one it drafted to
  bool adaptive() const { return checkpoints.size() > 1; }
  // A temporary plan's own prefill buffers (flyx_program::temporary: a prefill loan's), freed on plan_free without
  // touching the shared ones: in device pieces where the driver maps them (owned_prefill_pieces), else one allocation.
  flyx::cuda::LayerMajor owned_layer_major;
  bool pass_by_pass = false;
  bool temporary = false;
  void* owned_prefill_alloc = nullptr;
  size_t owned_prefill_bytes = 0;
  std::unique_ptr<flyx::cuda::DevicePieces> owned_prefill_pieces;
  flyx::cuda::RowBufs owned_prefill_bufs{};
};

namespace flyx::cuda {

// An attention block whose rows of several sequences run as attn_rows runs a dense stack's (batch_takes), and as
// attn_seqs runs a sequence's in a stack of hyper-connections that shares a round (hc_round_model): q|k|v from w_in
// and the q and k norms (no biases, no v of k's projection or v norm, no K/V read from another block's), rope_table's
// rotary (no factors of the block's own), 1 / sqrt(hd) as the scores' scale, every key (no window or sinks), o added
// straight to x (no norm after it): none of Gemma 4's stages.
inline bool attn_rows_takes(const AttnBlock& a) {
  return !(a.qkv_b || a.o_b || a.sinks || a.window > 0 || a.rope || a.v_from_k || a.v_eps > 0.f || a.kv_shared ||
           a.post_norm.w || a.scale != 1.f / std::sqrt(float(a.hd)));
}

// A stack of hyper-connections whose sequences share a round (regions/batch_hc.cpp): its mixes, bodies' projections,
// routed experts and head run once on every row, each sequence's gated delta nets, attention (QSA indexers and groups
// included) and PLE window on its own rows.  Every layer and expert resident on the device (no offload runtime), a
// PLE table the kernels read where it is (on the device, or in mapped host memory: not one fetched through a
// sequence's stage), no adapters, and no drafter but the stack's own MTP layer.  Its attention blocks are what
// attn_seqs runs for a sequence (attn_rows_takes), and no block reads per-layer inputs, which a shared round has no
// node for.
inline bool hc_round_model(const flyx_bmodel* m) {
  if (m->need.hc_streams == 0 || m->offload || m->need.lora > 0 || m->need.per_layer > 0) return false;
  if (m->dflash_block >= 0 || m->dv_block >= 0 || m->eagle4_block >= 0 || m->dspark_block >= 0 ||
      m->kv_shared_mtp_block >= 0)
    return false;
  for (const Block& b : m->blocks) {
    if (const auto* p = std::get_if<PleBlock>(&b); p && !p->table) return false;
    if (const auto* a = std::get_if<AttnBlock>(&b); a && !attn_rows_takes(*a)) return false;
  }
  return true;
}

// A model whose rounds of several sessions run one after the other (launch_batch's launch_serial_batch): run_batch's
// row-by-row blocks have no QSA indexer (nor its cache of a K/V in host memory) or PLE outside a stack of
// hyper-connections, which shares a round where hc_round_model says so.  A stack of relative-position attention
// with its AttnRes bank, its MoE blocks and a DSpark drafter's taps and context share a round
// (regions/batch_rel.cpp) where every layer and expert is resident on the device (no offload runtime: no exact
// layout's movable weights, nothing streamed, mapped or left to the CPU), no block has an adapter (ABI 92: its
// rows' kernels take none) and DSpark is the only drafter; MoE blocks or DSpark beside any other stack do not.
inline bool serial_batch_model(const flyx_bmodel* m) {
  if (m->need.hc_streams > 0) return !hc_round_model(m);
  if (m->need.index_proj > 0 || m->need.index_group > 0 || m->need.ple_embed > 0) return true;
  if (m->need.max_bank > 0)
    return m->offload || m->need.lora > 0 || m->mtp_block >= 0 || m->dflash_block >= 0 || m->dv_block >= 0 ||
           m->eagle4_block >= 0 || m->kv_shared_mtp_block >= 0;
  return m->need.moe_experts > 0 || m->dspark_block >= 0;
}

// The first node a round runs after its drafting (its drafter's, or the drafts it is given).
inline size_t target_start(const flyx_plan* p) {
  size_t i = 0;
  while (i < p->nodes.size() && (p->nodes[i].kind == FLYX_NODE_DRAFT || p->nodes[i].kind == FLYX_NODE_GIVEN)) ++i;
  return i;
}

// What a round's attention reads of a cache with a low-bit copy: the cache (every position), the
// copy (strata attention), or both, the copy's output replacing the rows at the switch or past it.
enum StrataPhase { kStrataNone, kStrataAll, kStrataBoth };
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
constexpr int kMaxLayerMajorRows = 65536;
constexpr int kPrefillSplits = 8;
constexpr int kMinLayerMajorSubRows = 64;
constexpr int kLayerMajorAuto = -1;  // option prefill_layer_major=auto
// prefill_layer_major=auto: a pass of this many sub-passes in a plain pass's memory.  Measured on Inkling-2-Mini (RTX
// 5070 Ti, PCIe 4.0 x16 and 5.0 x8; report: layer-major/report.md): a sub-pass costs ~50 ms of launches beside a pass
// and a cold read 170-340 ms, so 2 to 4 a pass were within a few percent of each other on both links, 3 the best on
// the wider one and 4 on the narrower; 1-row-in-4 sub-passes of the plain pass lost 36% at 256K.  One GPU measured,
// so auto stays opt-in (prefill_layer_major=0 by default) and a fixed prefill_layer_major=N names the sub-pass rows on
// another; a GPU that measures otherwise needs a rule from the sub-pass's launch cost and the link's cold reads, not a
// second constant.
constexpr int kLayerMajorAutoSubs = 3;


}  // namespace flyx::cuda

struct flyx_seq {
  static constexpr int kPleBufs = 2;
  struct PleOp {
    flyx::backends::PackedRows* store = nullptr;
    const int* ids = nullptr;
    uint8_t* packed = nullptr;
    size_t count = 0;
    flyx::backends::PackedRows::AsyncBatch* pending = nullptr;
    std::atomic<bool>* failed = nullptr;
  };
  struct PleBuf {
    int* ids = nullptr;
    uint8_t *host = nullptr, *device = nullptr;
    flyx::backends::PackedRows::AsyncBatch pending;
    cudaEvent_t ready_ev = nullptr;  // recorded on ple_side.st after H2D completes
    cudaEvent_t free_ev = nullptr;   // recorded on st after ple_decode finishes reading device
    PleOp ops[flyx::cuda::kPleStage + 1]{};
  };
  struct PleStage {
    PleBuf bufs[kPleBufs]{};
  };
  std::vector<PleStage> ple_stages;
  flyx::cuda::SideStream ple_side{};  // async PLE D2H / issue / collect / H2D stream overlapped with compute
  std::atomic<bool> ple_failed{false};
  // Rounds a failed call left unread, dropped by the next rewind, restore or whole snapshot load (check_idle): their
  // writes may have gone past the position the host knows, which those recover from as from a failed PLE read.  A
  // round of several sequences that failed with work of it out (launch_batch) leaves its sequences the same way; no
  // round is launched on such a sequence (validate_round) and no row of its logits is read (read_logits) before one
  // of those recovers it.  A prompt pass or replay_head on such a sequence is the caller's error: neither is refused
  // (after a failed PLE read both are: check_ple_io), and the device's position, round and seq_no may be ahead of
  // the host's.
  bool unread_dropped = false;
  bool state_unknown() const { return unread_dropped || ple_failed.load(std::memory_order_acquire); }
  // A batch member's round that failed after another member's went out (launch_serial_batch), or a round of several
  // sequences that failed with work of it out on the batch's stream (launch_batch, which leaves each of its sequences
  // unread_dropped too): its read reports this after its rounds before; a rewind, restore or snapshot load clears it.
  std::string failed_launch;
  int* route_error = nullptr;  // sticky invalid-ID flag for a streamed prefill
  flyx_bmodel* m;
  // rows_cap: the rows one pass writes to a ring at once (a layer-major pass's sub-pass: LayerMajor), which sizes the
  // window rings; pass_cap: the rows of a prefill pass of the model's shared buffers at most (a temporary plan's, a
  // prefill loan's, runs as one up to max_pass_rows).
  int max_ctx = 0, cap = 0, rows_cap = 0, pass_cap = 0;
  // The most rows one pass run as one takes on this session (a pageable K/V layer's ring of slots holds that many,
  // beside its recent window, and an attention block's window ring past the window), and the most rows a pass may run
  // past its intra-pass snapshot before a window ring wraps over the window there: what seq_limits reports, each at
  // least rows_cap.
  int max_pass_rows = 0;
  int ring_snap_cap = 0;
  cudaStream_t st = nullptr;
  flyx::cuda::SideStream side{};  // a round's narrow GEMMs of a stack beside its wide ones (Launch::side)
  // A round's expert reads ahead (moe_prefetch): a stream of its own, so they never queue before Launch::side's GEMMs.
  flyx::cuda::SideStream expert_side{};
  // A round's attention weights asked of L2 ahead of their launches (blocks_ahead): a stream of its own, so they
  // queue neither before the experts' reads ahead nor before Launch::side's GEMMs.
  flyx::cuda::SideStream ahead_side{};
  // Gathered rounds: the host-resident experts' copies beside the device-resident experts' GEMMs (gather_gate: the
  // gate|up copies are in).
  flyx::cuda::SideStream gather_side{};
  cudaEvent_t gather_gate = nullptr;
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
  float* index_scores = nullptr;
  int* index_selected = nullptr;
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
  float* head_ckp[FLYX_CHECKPOINTS]{};  // host checkpoint copy of head_h (in ckp_arena[c])
  flyx::cuda::RowBufs own;              // this session's row buffers (rounds)
  struct Ckpt {
    bool valid = false;
    bool has_head = false;
    int pos = 0;
    int rope_delta = 0;
  } ckp[FLYX_CHECKPOINTS];
  // A sliding-window DFlash2 context cache kept as a ring (KvBuf::ring, alloc_state): the positions it still holds
  // for the drafter's window, at the position and at each checkpoint.  A rewind, restore or snapshot whose window a
  // later position overwrote is refused (runtime/runner.cpp: ring_wrote).
  flyx::cuda::DraftRing dring;

  // drafter scratch
  float* mg = nullptr;                 // MTP normalized draft hidden
  int* mtok = nullptr;                 // MTP: [anchor, d1, ..., dK]
  int* mcand = nullptr;                // MTP: a draft step's kMtpCands candidates and their logits (mtp_choose)
  float* mval = nullptr;
  float* ez = nullptr;                 // EAGLE-4: cand_down g, its candidate head's low-rank code (kEagleBeamMax rows)
  // EAGLE-4's draft trees: the tree, every frontier node's normed output by K/V slot [kEagleSlots][hidden], a step's
  // rows' hidden inputs [kEagleBeamMax][hidden], and their candidates (eagle4_tree_cands each) and best's probability
  flyx::cuda::EagleTree* etree = nullptr;
  float *egnode = nullptr, *ehbuf = nullptr, *eval = nullptr, *eprob = nullptr;
  int* ecand = nullptr;
  int* oracle = nullptr;
  int oracle_cap = 0;
  // gen.drafts: written where the oracle is read, through a ring of pinned
  // slots (FLYX_MAX_ROWS drafts + the oracle length each), so a launch
  // never waits for a copy still pending; with at most two rounds in flight a
  // slot is free again by the time the ring comes back to it.
  static constexpr int kDraftSlots = 4;
  int* drafts_host = nullptr;
  // P shifted (shift_params): a wide round's strata attention 16 rows at a time, a prompt pass's QSA rows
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
  // The driver refused this session's adaptive conditional graph: its adaptive rounds run as flat rounds of the
  // checkpoint their policy prefers before any draft (runner.cpp: stops_on_device).
  bool stop_graph_failed = false;
  // A wide round's relaxed acceptance (its logits read 16 rows at a time): each draft's logit in its parent's row
  // (child_logits), FLYX_MAX_WIDE_ROWS - 1 of them; null without wide rows.
  float* child_z = nullptr;

  // scratch (head, sampling, DFlash2 drafter)
  int *drafts = nullptr, *dtok = nullptr, *cand = nullptr, *argi = nullptr;
  float *logits = nullptr, *argv = nullptr, *unary = nullptr, *hid = nullptr;
  float* topv = nullptr;  // topk_rows' slices' candidates: top_rows x kTopkParts x 16
  int* topi = nullptr;
  int top_rows = 0;
  float* cz = nullptr;  // sampling scratch: head rows x vocab
  int* ci = nullptr;
  // DV (docs/design/dv.md): the canvas the next round's tree grows from, what the canvas pass after a round leaves,
  // the round's selector table [depths][16][16], and that pass's rows (`slots` of them, a pass of its own: their
  // buffers, logits, attention partials and GEMM scratch), whose K/V go to the caches' scratch slots [s0, s0 + slots)
  // past the text's.  All on the device: a round's graph reads and writes them, two rounds in flight.
  struct DvRows {
    flyx::cuda::DvCanvas canvas{};
    flyx::cuda::DvStats stats{};
    float* table = nullptr;
    float *x = nullptr, *h = nullptr, *proj = nullptr, *act = nullptr, *q = nullptr, *lora = nullptr, *ug = nullptr,
          *logits = nullptr, *part = nullptr;
    // The adapters' products in bf16, as the drafting GEMMs write them for their b (ld_lora).
    flyx::cuda::bf16* lora16 = nullptr;
    // A round graph's canvas pass, captured on a stream of its own as the body of a conditional node that skips it
    // after a no-op round (dv_context_unless_noop); off where the driver refused such a graph.
    cudaStream_t body = nullptr;
    bool skip_noop = true;
    int ld_lora = 0, splits = 0, s0 = -1;
    flyx::cuda::Scratch scratch{};
  } dv;
  flyx::cuda::CertScratch cert{};  // option head_cert: head_certify's scratch
  float *dx = nullptr, *dh = nullptr, *dhc = nullptr, *dtmp = nullptr, *dproj = nullptr, *dact = nullptr,
        *ddelta = nullptr, *dq = nullptr;
  // DSpark drafter scratch (null when m->dspark_block < 0).
  float *ds_x = nullptr, *ds_h = nullptr, *ds_proj = nullptr, *ds_act = nullptr, *ds_q = nullptr;
  float *ds_hn = nullptr, *ds_state = nullptr, *ds_joint = nullptr, *ds_jout = nullptr, *ds_markov = nullptr,
        *ds_bias = nullptr;
  int* ds_prev = nullptr;
  int ld_proj = 0, ld_act = 0, ld_feats = 0, ld_dproj = 0, ld_dact = 0, ld_ckv = 0;
  int ld_ds_proj = 0, ld_ds_act = 0;
  // DSpine's bridge and walk (regions/layers.cpp dspine_block); null without a DSpine drafter.  n = the block's rows,
  // c = topk of the walk's candidates a row, senders = 1 + (n - 2) c (the anchor, then each candidate of a row but
  // the last's).
  struct DSpineRows {
    float* codes = nullptr;   // the rows' codes [n][code]; the walk's senders' [senders][code]
    float* gates = nullptr;   // their gate | pred | prev [n][3 rank]; the senders' pred | prev [senders][2 rank]
    float* msg = nullptr;     // the rows' messages [n][rank]
    float* rms = nullptr;     // the rows' rms before the write [n] (the last layer's after the block)
    float* before = nullptr;  // the last layer's rows before its write [n][hidden]
    float* g = nullptr;       // and their gate projections [n][rank]
    float* heads = nullptr;   // the candidates' head rows times the final norm's weight [(n - 1) c][hidden]
    float* tg = nullptr;      // those through the last write [(n - 1) c][rank]
    float* base = nullptr;    // each candidate's score from its row alone [(n - 1) c]
    int* pick = nullptr;      // each sender's best candidate of the row after it [senders]
  } dsp;

  // host mirror (valid whenever nothing is in flight)
  int position = 0, round = 0;
  // Whether this sequence's state on the paged slots (K/V, recurrent windows) is worth keeping across a resource
  // publish (set_resource_plan's preserve_resident_kv): set before a pass, a round, a restore or a snapshot load writes
  // any of it, cleared only when the position goes back to 0 (set_params).  Unlike `position` (which read_result moves
  // on without residency_mu while a publish may run) it is written only under residency_mu shared by the sequence's
  // own calls and read under it exclusive (paged::owner_state_to_keep), so a publish between a round's launch and its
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
  struct TimedHybridRound {
    cudaEvent_t begin{};
    uint64_t revision = 0;
    bool pending = false;
    ~TimedHybridRound() {
      if (begin) cudaEventDestroy(begin);
    }
  };
  std::unique_ptr<TimedHybridRound[]> hybrid_timing;
  std::unique_ptr<flyx::cuda::BusBill> bus_bill;
  flyx::cuda::BusBill::OpenMaintenance open_maintenance;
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
  double round_wait_us = 0;            // moving average of the waits for round results
  double* startup_graph_submit_ms = nullptr;  // only set on the startup probe's private sequence
  cudaEvent_t idle_ev = nullptr;       // recorded to wait for the stream without spinning
  cudaEvent_t ready_ev = nullptr;      // everything queued on the stream: a batch round waits for it (launch_batch)
  struct Meta {  // per round slot: the committed rows of the round that started from it
    bool valid = false;
    int start = 0, rows = 0;
    int rope_delta = 0;
  } meta[FLYX_ROUND_SLOTS];

  bool graphs = true;
  bool residency_request_open = false;
  int expert_probe_rounds = 0;
  // A round's graph per plan and what its head does: 1 the certified head
  // (greedy rounds with head_cert), 2 the penalties before the choice.
  struct RoundGraph {
    cudaGraphExec_t exec;
    int copy_prefix;              // positions transferred by fixed-size H2D nodes captured in this graph
    size_t bytes = 0;             // what it takes at most (graph_size), in graph_held
    unsigned long long used = 0;  // its last launch's seq_no
    std::shared_ptr<flyx::cuda::SplitRound> split;
    uint64_t gather_gen = 0;      // the weights' and K/V's addresses it was captured with (graph_gen)
  };
  std::map<std::pair<const flyx_plan*, int>, RoundGraph> graph;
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
  void release_prefill_pool();  // runtime/tiers.cpp
  ~flyx_seq() {
    if (st) cudaStreamSynchronize(st);
    if (stage_side.st) cudaStreamSynchronize(stage_side.st);
    if (side.st) cudaStreamSynchronize(side.st);
    if (expert_side.st) cudaStreamSynchronize(expert_side.st);
    if (ahead_side.st) cudaStreamSynchronize(ahead_side.st);
    if (gather_side.st) cudaStreamSynchronize(gather_side.st);
    if (qsa_side.st) cudaStreamSynchronize(qsa_side.st);
    if (qsa_stage_side.st) cudaStreamSynchronize(qsa_stage_side.st);
    if (ple_side.st) cudaStreamSynchronize(ple_side.st);
    release_prefill_pool();
    if (profile) print_profile();
    for (auto e : prof_ev)
      if (e) cudaEventDestroy(e);
    for (auto& g : graph)
      if (g.second.exec) cudaGraphExecDestroy(g.second.exec);
    graph.clear();  // release split executions before freeing the buffers they reference
    for (auto& e : ev)
      if (e) cudaEventDestroy(e);
    if (idle_ev) cudaEventDestroy(idle_ev);
    if (ready_ev) cudaEventDestroy(ready_ev);
    for (auto& ps : ple_stages) {
      for (auto& b : ps.bufs) {
        b.pending = {};
        if (b.ready_ev) cudaEventDestroy(b.ready_ev);
        if (b.free_ev) cudaEventDestroy(b.free_ev);
      }
    }
    ple_stages.clear();
    flyx::cuda::destroy_side(ple_side);
    for (void* p : allocs) cudaFree(p);
    for (void* p : host_allocs) cudaFreeHost(p);
    release_host_pages();
    if (page_pinned_host) cudaFreeHost(page_pinned_host);
    if (paged_strata_buf) cudaFree(paged_strata_buf);
    sparse_kv_fetcher.reset();
    release_mapped();
    for (auto e : stage_ready)
      if (e) cudaEventDestroy(e);
    for (auto e : stage_free)
      if (e) cudaEventDestroy(e);
    flyx::cuda::destroy_side(stage_side);
    if (dv.body) cudaStreamDestroy(dv.body);
    flyx::cuda::destroy_side(side);
    if (expert_read) cudaEventDestroy(expert_read);
    flyx::cuda::destroy_side(expert_side);
    flyx::cuda::destroy_side(ahead_side);
    if (gather_gate) cudaEventDestroy(gather_gate);
    flyx::cuda::destroy_side(gather_side);
    flyx::cuda::destroy_side(qsa_side);
    for (auto& e : qsa_stage_ready)
      if (e) cudaEventDestroy(e);
    for (auto& e : qsa_stage_free)
      if (e) cudaEventDestroy(e);
    flyx::cuda::destroy_side(qsa_stage_side);
    if (st) cudaStreamDestroy(st);
  }
  // dry: count the bytes the allocations would take, allocate nothing (seq_bytes).
  bool dry = false;
  // capture_only: a sequence whose rounds are captured, never run (graphs.cpp count_round_graphs): its device arena
  // one piece of physical memory under all its addresses (device_alias), not zeroed.
  bool capture_only = false;
  // True when this sequence may bind its K/V and ShortConv planes to ObjectTable's single-sequence paged objects
  // (decided once before dry-run + real allocation so both passes match).
  bool allow_paged_kv = true;
  // ABI 113: its layout's paged_kv (FLYX_PAGED_KV_*, take_method), and where alloc_state put each cache of kv[]
  // (FLYX_KV_HOME_*, paged/kv_slot_policy.h kv_home), which seq_kv_geometry reports for the target's.
  int paged_kv_mode = FLYX_PAGED_KV_LIVE;
  // The PagedRuntime::backing_epoch at which every paged plane a round of this sequence addresses was last found backed
  // (bind_kv.h paged_round_backed); 0: not since it was built.  Only a positive check is remembered.
  uint64_t paged_backed_epoch = 0;
  std::vector<int8_t> kv_home;
  // Whether it bound any: its K/V planes, low-bit copy or ShortConv windows are ObjectTable's per-sequence objects,
  // which only flyx_bmodel::paged_kv_owner's sequence binds.
  bool binds_paged_slots() const {
    for (const flyx::cuda::KvBuf& kb : kv)
      if (kb.paged_k_id >= 0 || kb.paged_v_id >= 0 || kb.paged_draft_id >= 0) return true;
    for (const flyx::cuda::ShortConvBuf& sc : sconv)
      if (sc.paged) return true;
    return false;
  }
  size_t dry_bytes = 0, dry_host_bytes = 0;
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
  size_t ckp_slot_bytes = 0;
  unsigned char* ckp_arena[FLYX_CHECKPOINTS]{};
  // A checkpoint whose rings' sinks and windows are still to be copied to host memory (runtime/runner.cpp: late_*):
  // checkpoint() copies the recurrent state at once and leaves the rings' part for the request's end, so that
  // neither a reply's first token nor its rounds wait for it.  `pos`: the checkpoint's position.  The rings hold what
  // it copies until a row at pos + ckp_room is written (window_ring_keeps: the rounds and passes from pos write the
  // slots past the window), and no launch writes that far while it is still to copy (late_before; a copy that finds
  // rows launched that far all the same is not made, and its checkpoint is given up).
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
  int paged_strata_nh = 0, paged_strata_nkv = 0, paged_strata_hd = 0, paged_strata_g_hd = 0;
  std::unique_ptr<flyx::cuda::paged::SparseKvFetcher, flyx::cuda::paged::SparseKvFetcherDeleter> sparse_kv_fetcher;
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
  // The MTP layer's last positions a draft step attends to, gathered in order, and the parameters
  // that make its attention read exactly them.
  flyx::cuda::KvRef mtp_window{};
  flyx::cuda::DevParams* P_window = nullptr;
  flyx::cuda::StrataScratch mtp_strata;  // strata attention over the MTP layer's copy: one row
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
  std::shared_ptr<flyx::cuda::VmmSlab> shared_prefill;  // model's prefill VMM slab mapped at [owned_pool_bytes, pool_bytes)
  unsigned long long pool_va = 0;
  size_t pool_bytes = 0, owned_pool_bytes = 0, prefill_shared = 0, staging_bytes = 0, copy_bytes = 0;
  // The copies in host memory: copy_host of the copies (flyx_seq_layout), spread over the layers. A round that reads
  // only the copy scans each a chunk of its splits at a time (CopyPlan) through the copy ring: copy_ring buffers of
  // copy_chunk_bytes in the pool from copy_stage_off, after the copies on the device, each holding copy_chunk_positions
  // positions of one copy's K and V codes and grids.  At the full context a copy takes copy_chunks_cap chunks at most
  // (option strata_copy_chunks, copy_ring_geometry): 1 holds whole copies, as two layers' stagings did.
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
  // contexts of `cap` positions, fit buffers of `positions` positions each; the pass's (copy_for) for rounds launched
  // at committed prefix `anchor`; a chunk's buffer and its views, addressed by position as the home is; what
  // attention_strata reads a copy in host memory through.
  static CopyPlan plan_copy_chunks(int cap, int splits, int positions, int anchor);
  void plan_copies(int anchor);
  uint8_t* copy_ring_at(int slot) const {
    return reinterpret_cast<uint8_t*>(pool_va + copy_stage_off) + size_t(slot) * copy_chunk_bytes;
  }
  flyx::cuda::StrataChunks::View copy_view(const flyx::cuda::KvBuf& kb, int slot, int first) const;
  void copy_chunks(const flyx::cuda::KvBuf& kb, const flyx::cuda::DevParams* P, int rows, cudaStream_t st,
                   flyx::cuda::StrataChunks* out);
  bool copy_pooled = false, copy_dev = false, prefill_clobbered = true;
  bool uses_shared_prefill() const { return prefill_shared > 0 && shared_prefill && m && shared_prefill == m->prefill_slab; }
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
  // Hybrid WDDM pinned + pageable host K/V overflow (runtime/tiers.cpp, runtime/state.cpp).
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
  size_t transient_pool_bytes = 0;                  // shared transient pool bytes without own.gathered (gather_row_bytes)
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
  // A prompt pass's QSA rows go to host memory on qsa_side (layers.cpp; a session that runs passes has it), copies
  // qsa_join puts the session's stream after (when the pass ends, and before anything else touches those cells).
  flyx::cuda::SideStream qsa_side{};
  bool qsa_copying = false;
  void qsa_join() noexcept;
  // Cross-layer prefill staging for QSA layers' host K/V: qsa_stage_begin prefetches the first 1..2 layers on
  // qsa_stage_side, qsa_stage_wait synchronizes before attention, qsa_stage_after releases the slot and starts the
  // next layer's copy while intervening layers run, qsa_stage_end joins the stream.
  flyx::cuda::SideStream qsa_stage_side{};
  cudaEvent_t qsa_stage_ready[2]{}, qsa_stage_free[2]{};
  std::vector<int> qsa_stage_order;
  size_t qsa_stage_next = 0, qsa_stage_issued = 0;
  bool qsa_stage_on = false, qsa_round_dirty = false;
  unsigned long long qsa_staged_passes = 0, qsa_staged_bytes = 0;
  void qsa_stage_begin(std::vector<int> order, cudaStream_t st);
  void qsa_stage_copy(int kv_idx, int slot);
  bool qsa_stage_matches(int kv_idx) const {
    return qsa_stage_on && qsa_stage_next < qsa_stage_order.size() && qsa_stage_order[qsa_stage_next] == kv_idx;
  }
  int qsa_stage_slot() const { return int(qsa_stage_next % size_t(m->qsa_stage_slots)); }
  void qsa_stage_wait(cudaStream_t st);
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
  // stage_text, for a pass after the round's attentions (DV's canvas, whose own rows go to the staging past the
  // text): the positions in host memory before P->position, at once.
  struct StageItem {
    int kv = -1;        // the cache (index in kv)
    bool copy = false;  // a chunk of its low-bit copy (copy_plan's `chunk`, in ring buffer `slot`), else its views
    int from = 0;  // first position the staging kernel copies; for a copy's chunk, DMA handles those before it
    int to = 0, parity = -1;  // prefill window [from, to) at parity
    int chunk = -1, slot = -1;
    // copy_calendar: a copy's chunk at ring position `at` (calendar::place), its own copy from position `dma_lo` on
    // (those before it the chunk before wrote, whose positions it continues in the ring); the item of the order whose
    // release its copy waits for (calendar::waits; -1: none).
    int at = -1, dma_lo = -1, wait = -1;
    // A layer-major pass's sub-pass (LayerMajor): the position it starts at and its device parameters, which what
    // was written before it is read up to (stage_ahead), copied ahead while an earlier sub-pass runs; -1 and null: the
    // sequence's own (a pass of its own).
    int pass_at = -1;
    flyx::cuda::DevParams* pass_params = nullptr;
  };
  flyx::cuda::SideStream stage_side{};
  std::vector<cudaEvent_t> stage_ready, stage_free;  // per staging: the K/V's (k's index), then the copies'
  std::vector<StageItem> stage_order;
  size_t stage_next = 0;
  bool stage_on = false;
  // copy_calendar: the ring of positions in the copy ring's bytes (from copy_stage_off), the lane's copies' pieces
  // (0: whole), the order's items started on the lane so far; stage_ready and stage_free an item of the order each.
  bool calendar = false;
  flyx::cuda::calendar::Layout ring_layout{};
  size_t lane_piece = 0;
  size_t stage_started = 0;
  std::vector<int> stage_waits;  // calendar::waits of the order: StageItem::wait
  // A copy of the lane in lane_piece pieces; the order's items from stage_started on, in order, whose waits are
  // among the first `released` items (calendar::startable), started on the lane.
  void lane_copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t st) const;
  void lane_start(size_t released);
  flyx::cuda::StrataChunks::View ring_view(const flyx::cuda::KvBuf& kb, int at, int first) const;
  size_t stage_event(const StageItem& x) const {
    const flyx::cuda::KvBuf& b = kv[size_t(x.kv)];
    return x.copy ? staging.size() + size_t(x.slot) : size_t(x.parity >= 0 ? b.wslot[x.parity] : b.slot);
  }
  // A prefill's windows of a cache's keys: none when its stagings hold what it reads, else the ones
  // past the device part's whole 64s, of the stagings' positions each (the first starts at window_from).
  int windows(const flyx::cuda::KvBuf& kb, int rows) const;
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
  void stage_ahead(const StageItem& x);
  void stage_wait(const flyx::cuda::KvBuf& kb, bool copy, cudaStream_t st);
  void stage_before(const flyx::cuda::KvBuf& kb, int pos_add, int span, cudaStream_t st);
  void stage_after(const flyx::cuda::KvBuf& kb, cudaStream_t st);
  void stage_end(cudaStream_t st);
  void stage_text(const flyx::cuda::KvBuf& kb, cudaStream_t st);
  void create_stage_stream();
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
    CK(cudaHostAlloc(&p, bytes, cudaHostAllocMapped));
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
    CK(cudaHostAlloc(&p, bytes, cudaHostAllocDefault));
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
  int ld_proj = 0, ld_act = 0, ld_feats = 0, ld_ckv = 0;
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

// Pass-local host counters for Inkling-2 Block Attention Residuals / loop passes (compile-time constants per node,
// safe during CUDA graph capture).
struct ResState {
  int res_n = 0, prelude_n = 0, loop_n = 0;
  float* x_cur = nullptr;              // active residual buffer (rv.b.x or rv.b.post_out)
  PagedRowState* paged_rows = nullptr;  // Class 5 zero-copy streaming-arena / fixed-VA bank state (prefill)
  PendingPostConv pending{};         // deferred post_conv to fuse into next sublayer
  bool expert_work = false;          // this pass forked onto expert_side and must rejoin before leaving capture
  bool ahead_work = false;           // ... onto ahead_side, likewise
  const PleBlock* pass_ple = nullptr;  // first disk-backed PLE block in this pass for early prefetch
  bool ple_prefetched = false;       // this pass forked onto ple_side and must rejoin before leaving capture
  int ple_prefetched_state = -1;     // sconv state index of the prefetched PleBlock
  int ple_prefetched_rows1 = 0;      // rows issued onto bufs[1] by ple_prefetch_begin (0 when R <= kPleStage)
  // Deferred HC scatter (fused into the following HC MIX/COLLAPSE rmsnorm) and pre-staged x from hc_up_mix.
  bool pending_hc_scatter = false;
  int pending_hc_streams = 0, pending_hc_hidden = 0;
  float* pending_hc_wide_copy = nullptr;
  bool x_staged = false;        // L.scratch holds rv.b.x staged for the immediate next body block
  bool x_staged_q8 = false;     // true: 8-bit round layout in L.scratch; false: skinny/prefill split
  bool x_staged_moe_q8 = false; // rv.b.moe_sc holds rv.b.x staged in contiguous 8-bit expert layout
  bool x_staged_moe_mins = false;
  const AttnBlock* normed = nullptr;  // the attention whose norm's 8-bit rows the node before it wrote (moe_layer)
};

struct StageProbeHook {
  void (*enter)(void* ctx, const char* stage_id, cudaStream_t st) = nullptr;
  void* ctx = nullptr;
};

struct BatchPass;
struct Pass {
  flyx_plan* p;
  flyx_seq* s;
  int rows;              // target rows in this pass
  bool round;            // round (else prefill)
  bool sample_last;      // prefill: head on the last row
  bool cert = false;     // the head chooses with the certified head (greedy, no mask, option head_cert)
  bool pen = false;      // the request has a penalty: the head's logits are penalized before the choice
  bool relaxed = false;  // the request asks for relaxed acceptance (a round with drafts)
  bool draft_conf = true;  // s->draft_prob / s->draft_margin were written by this round's drafter
  int strata = 0;        // a round's attention over the caches with a copy (flyx_seq::strata_phase): kStrataNone,
                         // kStrataAll, kStrataBoth
  int accept_width = -1; // override p->width for FLYX_NODE_ACCEPT inside adaptive verify branches (-1: p->width);
                         // a whole pass of an adaptive plan with it drafts that many (a flat round at a checkpoint)
  // Multimodal prefill_ex overrides (device pointers; null/0 on pure-text passes and all rounds).
  const float* embeds = nullptr;
  const int32_t* embed_rows = nullptr;
  int n_embeds = 0;
  const int32_t* pos_3d = nullptr;
  const int32_t* mtp_pos_3d = nullptr;
  RowView v{};           // the rows it works on (rows_of(s) for a sequence's own pass)
  ResState* res = nullptr;  // pass-local AttnRes / loop bank counters (stack-owned by forward_nodes)
  const MoeBlock* next_moe = nullptr;       // the MoE right after this node (forward_nodes): its L2 warm-up
  const RelAttnBlock* next_attn = nullptr;  // the attention right after this node: its L2 warm-up
  const Block* next_block = nullptr;        // immediate next RUN node's block (forward_nodes): cross-node staging
  bool next_fused = false;                  // whether that next node uses a fused override
  SplitRound* split = nullptr;  // records host boundaries during split capture
  BusBill* audit = nullptr;
  // A round of several sequences whose every row this pass holds (run_batch's pass of the layers that run row by row
  // on the model's stack of a shared round, regions/layers.h SharedRows::all): what reads or writes a sequence's own
  // state runs for each of its sequences on its rows.  Null: the pass of one sequence, s.
  const BatchPass* batch = nullptr;
  // Row classes (bit 0: fewer than kHybridTakeWideRows rows, bit 1: more) whose rounds the per-token hybrid runs
  // plain: their MoE layers record none of the hand-off (hybrid_round).
  uint8_t hybrid_plain = 0;
  // Row classes (bit 0: narrow, bit 1: wide) running whole-pair hybrid visits (gate|up + exact SiTU + down;
  // hybrid_down_round).
  uint8_t hybrid_down = 0;
  // A layer-major pass's sub-pass (LayerMajor): its index and the pass's count; -1 and 0 for a pass of its own.
  int sub = -1, subs = 0;
  int enclosing_rows = 0, enclosing_position = 0;  // the pass's attention reduction, shared by its sub-passes
  // A layer-major pass's multimodal rows (runner.cpp): sub-pass j's embeds are [embed_lo[j], embed_lo[j + 1]) of
  // embeds, their rows (embed_rows) counted from the sub-pass's first row; null where the pass has none.
  const int* embed_lo = nullptr;
  // forward() of a layer-major pass on a session with pageable K/V ran its sub-passes one after the other and moved
  // each one's rows to host memory itself (flush_page_prefill): the caller's flush of the pass is done.
  bool* pages_flushed = nullptr;
  const AttnBlock* next_fused_attn = nullptr;  // the attention right after this node, on its fused producers
  StageProbeHook stage_probe{};                // optional per-stage device-event probe (null in normal serving)
  bool bypass_cold_cpu = false;                // startup probe: measure GPU expert kernels without CPU handoff
  bool probe_moe_router_only = false;         // startup probe: stop before expert GEMMs or transfers
  int moe_probe_k = 0;                         // startup probe: partial top_k override (0 = normal f.top_k)
  // Startup probe of a mapped layer's MoE (bypass_cold_cpu): the [R, top_k] expert ids the GPU GEMMs take instead of the
  // router's, naming only experts whose pages are on the device (null: the router's).  The probe's identical rows route
  // every pair to the same few experts, and a cold one's pages are read over the host link, which is a transfer's time
  // and not the kernel's.
  const int* probe_routes = nullptr;
  // A prefill pass the plan returns to the decode layout after (flyx_prefill_input::return_to_decode, ABI 112): only
  // it starts the tail-of-pass decode preload.  False for every other pass, probes and calibration included.
  bool return_to_decode = false;
  int width() const { return accept_width >= 0 ? accept_width : p->width; }
  bool reads_copy(const KvBuf& kb) const { return round && kb.kq && strata != kStrataNone; }
  bool reads_cache(const KvBuf& kb) const { return !reads_copy(kb) || strata == kStrataBoth; }
  // The copy alone: a copy in host memory read through its staging.
  bool reads_copy_only(const KvBuf& kb) const { return reads_copy(kb) && strata == kStrataAll; }
};

// loader/bind.cpp: blocks and the state table from the description's tables; uploads the weights.
void bind(flyx_bmodel* m, const flyx_model_desc& d, LoadTimes* times = nullptr,
          std::optional<uint64_t> free_pinned_ram_bytes = std::nullopt);
// Resolve placement from the representation the loader uploads. Optionally report resident bytes and vision weights.
int resolve_vision_device(const flyx_model_desc& desc, const BackendOptions& opt, uint64_t free_vram,
                          uint64_t* resident_bytes, std::vector<char>* vision_weights = nullptr);
// Pre-flight device memory estimate (ABI 48: flyx_backend_api::estimate_load).
int estimate_load_layout(const flyx_model_desc* desc, const flyx_open_layout_options* opts, uint64_t free_vram,
                         uint64_t total_vram, flyx_load_estimate* out, flyx_dense_stream_estimate* dense);
int estimate_load_layout_with_pinned_room(const flyx_model_desc* desc, const flyx_open_layout_options* opts,
                                         uint64_t free_vram, uint64_t total_vram, uint64_t free_pinned_ram_bytes,
                                         flyx_load_estimate* out, flyx_dense_stream_estimate* dense);
int estimate_load(const flyx_model_desc* desc, const flyx_open_options* opts, uint64_t free_vram,
                  uint64_t total_vram, flyx_load_estimate* out);
// The prefill buffers' quote estimate_load reports (prefill_fixed_bytes + rows x prefill_row_bytes) of a description
// sized by its blocks' shapes, with `bo` as the open resolves it (the tuning table chosen): reads no device, so the
// tests check the estimate's quote on the host.  False where the description is not sized by shape (no estimate then).
bool estimate_prefill_quote(const flyx_model_desc& desc, const BackendOptions& bo, const flyx_open_options* opts,
                            uint64_t* fixed, uint64_t* row);
// The estimate's memo of which float matrices keep a float32 copy (lin_f32), emptied when a model closes.
void forget_f32_copies();
// The DV block i's selector token tables (DvBlock::sel_ta, sel_tb: [vocab][sel_rank] float32 each, counted with the
// weights), made once, when lowering a plan that drafts with them: past bind, where out of GPU memory is no refusal
// of the model but a plan the engine lowers again once the backend has given back what it keeps for speed (trim).
void make_dv_tables(flyx_bmodel* m, int i);

// loader/weights.cpp
void make_draft_weights(flyx_bmodel* m);
void make_head_fp8(flyx_bmodel* m);
void make_head_w12(flyx_bmodel* m);
uint64_t trim(flyx_bmodel* m, uint64_t bytes);  // the ABI's trim: speed-only copies of the head
uint64_t head_speed_bytes(const flyx_bmodel* m);  // flyx_memory_info::speed: what trim() gives back first
uint64_t draft_speed_bytes(const flyx_bmodel* m);  // trim() steps 3-4: optional draft-head copies (h.draft, h.coarse, markov_coarse)

// regions/linear.cpp (gemm and gemm_presplit above)
void draft_logits(const HeadBlock& h, const float* x, int ldx, float* y, int rows, const Launch& L);

// regions/plan.cpp: which blocks the kernels take, the block a node runs, the
// implementation lower() picks for it, and running a plan's nodes.
bool supported(const flyx_bmodel* m, const Block& b, std::string* why);
bool kernel_limits(const flyx_model_desc& d, int* prefill_launch_rows, std::string* why);
const Block* block_of(const flyx_bmodel* m, const flyx_node& n, std::string* err);
const RegionImpl* resolve(const flyx_bmodel* m, const flyx_node& n, const Block* b, int max_rows);
extern const RegionImpl kGeneric;  // every node's generic implementation
std::string node_name(const flyx_node& n, const Block* b);
void forward(const Pass& ps, int copy_prefix = 0);
int startup_measure_pass_work(flyx_bmodel*, const flyx_startup_stage_req&, flyx_startup_stages_result&,
                              flyx_startup_clock_sample_fn record = nullptr, void* clock_context = nullptr);
std::pair<uint64_t, uint64_t> startup_prefill_room(flyx_bmodel* m, int rows);
void forward_target(const Pass& ps, int copy_prefix = 0);
void draft_step_range(const Pass& ps, int start, int end);
bool sequential_draft(const flyx_plan* p);
void run_node(const Pass& ps, const flyx_node& n, const Block* b);  // the generic implementation of a node
bool generic_impl(const RegionImpl* r);                                // r is the generic one (not a fused override)
int lower(flyx_bmodel* m, const flyx_program* prog, flyx_plan** out);
void plan_free(flyx_plan* p);

// A round of several sequences: each sequence's pass (its plan, rows and head) on its slice of the
// batch's rows, and the batch's rows all together; one stream (regions/batch.cpp).
struct BatchPass {
  std::vector<Pass> seq;   // each sequence's pass; its view a slice of v
  std::vector<int> first;  // each sequence's first row in the batch
  RowView v;               // all the rows
  int rows = 0;
  bool cert = false;       // every sequence chooses with the certified head
  // A stack of relative-position attention: this round's tables (seq_tables), the host's copy and the device's,
  // seq_rows entries a ShortConv state (BatchRounds::seq_rows).
  const RelSeq *seqs = nullptr, *seqs_dev = nullptr;
  int seq_rows = FLYX_MAX_ROWS;
  // run_batch says so: a kernel on a sequence's own state ran a launch a sequence (the generic layers; caches one
  // launch does not take together) where the round's tables give one launch for every sequence's rows.
  mutable bool by_sequence = false;
  // The stack's drafter says so: the round's sequences that drafted with it together, their groups and the groups on
  // the side stream (regions/batch_rel.cpp rel_draft).
  mutable DraftGroups drafted{};
  // launch_batch sets rows_graph while it captures the rows' pass as a graph of the rows alone, which the rounds of
  // other sequences launch too: nothing one sequence launches for itself may be in it.  What launches such a thing in
  // run_batch calls own_launch first: in that capture it throws (the capture ends without a graph) and own_refused
  // says so.
  bool rows_graph = false;
  mutable bool own_refused = false;
  void own_launch() const {
    if (!rows_graph) return;
    own_refused = true;
    throw std::logic_error("run_batch: a sequence's own launch in a graph of the round's rows");
  }
};
// run_batch's parts: the whole round, or its three parts apart, for a round whose rows' pass launches nothing of a
// sequence's own (a stack of relative-position attention with its tables: launch_batch keeps that pass as a graph
// of the rows alone): what is launched on the sequences' own state ahead of the rows (their drafting, their rows'
// tokens), the rows' pass up to the head's logits, and what is launched on it after the rows (their choice, accept
// and commit; a drafter's context).
enum BatchPart { kBatchRound, kBatchBefore, kBatchRows, kBatchAfter };
void run_batch(const BatchPass& bp, BatchPart part = kBatchRound);
// Whether a target's node is of the rows' pass (kBatchRows): a block on every row, a tap of the rows, the AttnRes
// bank's and the loop's nodes.  The others are each sequence's own (its accept and commit, a drafter's context).
bool rows_node(const flyx_node& n);
// Whether run_batch computes a plan's target nodes: embeddings, gated delta nets, attention without gpt-oss's biases,
// sinks or window, MLPs and the head (a sparse MoE, gpt-oss's attention: each sequence's round alone).  Checked before
// anything of the batch is queued.
bool batch_takes(const flyx_plan* p);

// runtime/state.cpp
RowNeeds row_needs(const flyx_bmodel* m);
int max_drafts(const Block& drafter);  // most drafts a round of this drafter can verify (0: not a drafter)
// The shared prefill buffers for a plan of `rows` rows about to be lowered: the widest plan alive's, `rows` or wider.
// Grown where they hold fewer; with VMM also shrunk where no plan alive is wider (their memory then the device's again,
// beyond what a session's strata pool still maps of the old slab).  Lowering and freeing happen at quiescence: no pass
// runs on the buffers then.
int ensure_prefill_rows(flyx_bmodel* m, int rows, std::optional<bool> force_layer_major = std::nullopt);
bool layer_major_model_takes(flyx_bmodel* m, std::string* why = nullptr);
int layer_major_group_limit(const flyx_bmodel* m);
int explicit_layer_major_sub_rows(flyx_bmodel* m);
int backend_abilities(flyx_bmodel* m, flyx_backend_abilities* out);
int loaded_cold_path(const flyx_bmodel* m);
int prefill_workspace_budget(flyx_bmodel* m, int32_t rows, int32_t order, flyx_prefill_workspace* out);
void report_prefill_widths(flyx_bmodel* m, flyx_backend_abilities& out);
flyx::cuda::RowBufs alloc_probe_round_rows(flyx_bmodel* m, int rows, flyx_seq* owner);
// Whether the legacy opt-in layer-major prefill option can be used on this model.
bool layer_major_takes(flyx_bmodel* m, std::string* why);
// Sub-pass `slot` of a layer-major pass, its first row the pass's `first_row`: the prefill buffers with the ones a
// node leaves to the next in its slot (LayerMajor).
RowBufs layer_major_slot(const flyx_bmodel* m, const LayerMajor& lm, const RowBufs& b, int slot, int first_row);
// The ABI's prefill_rows_like (70): the rows of a layer-major pass whose buffers take no more than a plain pass of
// `rows` rows; `rows` where passes run as one or no prefill plan was lowered yet.
int32_t prefill_rows_like(flyx_bmodel* m, int32_t rows, int32_t given);
// The ABI's warm_prefill_rows (88): the prefill passes a load runs once after it, on a model of MXFP4 pass experts
// (RowNeeds::moe_mxfp4) that keeps every expert and layer on the GPU (no OffloadRuntime), where CUDA loads a kernel's
// module on its first launch (lazy_module_loading); none otherwise.
int32_t warm_prefill_rows(flyx_bmodel* m, int32_t longest, int32_t align, int32_t prefilled, int32_t* out,
                          int32_t n_out);
// The ABI's free_pinned_ram_bytes (89): exact remaining page-locked host bytes (host_pinned_budget: 0 = finite
// exhausted zero, UINT64_MAX only when truly uncapped).
int free_pinned_ram_bytes(uint64_t* out_room);
// The sub-passes' rows of a layer-major pass: the option's, or auto's choice; 0: none (passes run as one).
int layer_major_sub_rows(const flyx_bmodel* m);
// The sub-passes' rows plan p's passes run in: the shared buffers' layer-major layout (LayerMajor::sub_rows), 0 for a
// temporary plan (a prefill loan's own row buffers hold no layer-major banks: its passes run as one).
inline const LayerMajor& layer_major_of(const flyx_plan* p) {
  return p->owned_prefill_alloc ? p->owned_layer_major : p->m->layer_major;
}
inline int layer_major_rows_of(const flyx_plan* p) { return p->pass_by_pass ? 0 : layer_major_of(p).sub_rows; }
LayerMajor prefill_layout(const flyx_bmodel* m, int rows, int sub_rows, LayerMajor lm);
size_t prefill_carried_bytes(const flyx_bmodel* m, int rows, const LayerMajor& lm, uint64_t* carried_bytes_per_row);
size_t prefill_layout_bytes(const flyx_bmodel* m, int rows, const LayerMajor& lm, uint64_t* carried_bytes_per_row);

// Class 1 (paged per-layer workspace): op-specific temporary workspace views over one fixed-VA range in PagedRuntime.
enum class WorkspaceOpKind : uint8_t { generic = 0, embed, rel_attn, moe, res_mix, head, tap, drafter_context };
size_t carve_prefill_workspace(const flyx_bmodel* m, int R, int enclosing_rows, WorkspaceOpKind kind, bool is_global,
                               bool has_loop, int moe_experts, void* base, RowBufs* b);
size_t prefill_max_workspace_bytes(const flyx_bmodel* m, int R, int enclosing_rows);
// The ABI's prefill_workspace_minimum (113): pure host. The desktop flash sizing the models quote covers the
// auto attention; only the forced split attention carves its partials over every row of the pass, past that
// sizing, so only it (and only a layer step, the only step that runs an attention op) names a floor: the widest
// carve any of the model's ops makes at these rows. Every other mode and step kind: 0, the manifest stands.
int prefill_workspace_minimum(flyx_bmodel* m, int32_t rows, int32_t enclosing_rows, int32_t step_kind,
                              uint64_t* out_bytes);
void zero_workspace_counters(const Scratch& sc, cudaStream_t st);
// Delta-maps the fixed-VA prefill workspace in m->paged to at least `bytes` (0 = unmap). Returns the fixed device VA.
uint8_t* map_prefill_workspace(flyx_bmodel* m, size_t bytes, cudaStream_t wait_stream_on_shrink = nullptr);
void unmap_prefill_workspace(flyx_bmodel* m, cudaStream_t wait_stream = nullptr, bool release_to_driver = false);
int prefill_workspace(flyx_bmodel* m, const flyx_program* prog, uint64_t* bytes, uint64_t* carried_bytes_per_row);
int prefill_carried_workspace(flyx_bmodel* m, const flyx_program* prog, uint64_t* bytes,
                              uint64_t* carried_bytes_per_row);
int alloc_prefill_buffers(flyx_bmodel* m, flyx_plan* p, int rows);
void free_prefill_buffers(flyx_bmodel* m, flyx_plan* p);
// The device bytes ensure_prefill_rows takes for passes of `rows` rows (the buffers alloc_rows lays out, in the
// granularity's pieces), allocating nothing.
size_t prefill_rows_bytes(const flyx_bmodel* m, int rows);
// Linear upper-envelope quote `(fixed, per_row)` for prefill workspace across all supported pass widths.
void prefill_rows_quote(const flyx_bmodel* m, uint64_t* out_fixed, uint64_t* out_row);
// The options' kernel tuning table (kernels.tuning) for device 0: none with tuning=defaults, the one tuning= names
// (refused, saying why, where it is no table or not compiled for the loaded code), else the GPU's own or its
// architecture's (gemm_tuning_auto; kernels.tuning_arch says which).  open_model and estimate_load share it, so an
// estimate sizes a session's round scratch (gemm_tuning_nvfp4_planes_at) as the open does.
bool resolve_tuning(BackendOptions* r, std::string* why);
// The counts of the options' table into the options, where the options name none: its guessed experts (guess_experts,
// prefetch_experts), its far key tiles of relative-position attention (attn_round_far, a round's row; and
// attn_far_pairs, a prompt pass), the rows a launch of a wide round's packed GEMMs takes (blocks_round_wide), the
// blocks a wide round's relative attention gives a row and KV head (rel_round_wide_waves, rel_round_wide_least),
// the rows a round of several sequences takes (batch_rows), the rule for the loop gate's outputs (loop_gate_two,
// loop_gate_four) and the blocks that ask L2 ahead (ahead_blocks).  A count is the measurement of the GPUs the table
// names, so each is read by own_table (resolve_tuning's kernels.tuning_arch): a GPU that runs the table as its
// architecture's takes the accessors' answers for no table (the options' defaults; round_wide 16, a launch's rows
// as with 0): no far tile on tensor cores in a round, whose rows then have the float32 kernel's bits on every such
// GPU.  open_model and estimate_load share it: an estimate sizes a session's rows (settle_rows) as the open does.
void take_table_counts(BackendOptions* r);
// Whether a model's rounds of several sequences take a wide round's rows (more than FLYX_MAX_ROWS in all): a stack
// of relative-position attention that shares rounds (rel_round_model), a head that scores a wide round's rows at
// once (its round GEMM its packed blocks' with inputs in 8 bits) and every MoE block on its fused layer for such
// rows (MoeBlock::wide_fused: the generic layer launches a sequence at a time, which no rows' graph holds).
bool shares_wide_rounds(const flyx_bmodel* m);
// A stack of relative-position attention whose sequences share rounds (regions/batch_rel.cpp): its AttnRes bank, each
// attention block's visit a ShortConv state of its own (a state's table holds the K/V cache of the one block whose
// visit the state is), and batches that do not run a sequence at a time (serial_batch_model).
bool rel_round_model(const flyx_bmodel* m);
// A model's row needs, the passes' alignment and the rounds' widest rows (open, and the load estimate's sizing).
void settle_rows(flyx_bmodel* m, const flyx_model_desc& d,
                 std::optional<uint64_t> free_after_weights = std::nullopt);
// QSA prefill staging shape and lifetime (runtime/state.cpp; ensure/release require m->prefill_mu held).
void init_qsa_stage_shape(flyx_bmodel* m);
bool ensure_qsa_stage(flyx_bmodel* m, bool allow_oom);
void release_qsa_stage(flyx_bmodel* m);
// Whether NVFP4 weights take FP4 inputs in prefill passes (*on), as the open sets the kernels' prefill_fp4.
bool nvfp4_inputs(const flyx_model_desc& desc, bool* on, std::string* err);
void reserve_prefill_inputs(flyx_bmodel* m, size_t embed_rows, size_t position_rows);
int request_boundary(flyx_seq* s, int32_t begin);
int set_expert_residency(flyx_bmodel* m, int32_t experts_per_layer, flyx_residency_cost* out);
int layer_residency(flyx_bmodel* m, const flyx_layer_residency* target, uint32_t count,
                    flyx_layer_residency* observed, flyx_layer_residency_cost* cost);
int residency_abilities(flyx_bmodel* m, flyx_residency_abilities* out);
int measure_layer_move(flyx_bmodel* m, uint32_t layer, flyx_layer_residency_cost* cost);
bool read_weight_residency_options(const flyx_open_layout_options* exact, BackendOptions* out);
// ABI 91: the same with every target layer's own count (a layer without routed experts: 0); n_layers 0 asks only.
int set_expert_residency_layers(flyx_bmodel* m, const int32_t* experts_per_layer, uint32_t n_layers,
                                flyx_residency_cost* out);
// The target layers' block indices in layer order (a mixer and the feed-forward it holds), draft blocks left out.
std::vector<std::vector<int>> collect_target_layers(const flyx_bmodel* m);
// Lazily attach HybridMailbox + GPU buffers to `s` when HybridPool activates after seq_new (e.g. paged ComputeTarget::cpu).
void ensure_seq_hybrid_box(flyx_bmodel* m, flyx_seq* s);

// runtime/plan_facts.cpp: the plan chooser's figures (ABI 67).
int plan_facts(flyx_bmodel* m, flyx_plan_facts* out);
// The hybrid's online take restarted between requests (ABI 68).
int plan_apply(flyx_bmodel* m, const flyx_cold_plan* plan, flyx_cold_state* state);
int32_t expert_cold_routes(flyx_bmodel* m, int32_t rows, double* out, int32_t n_out);
int host_copy_rate(flyx_bmodel* m, double* bytes_per_ms);
// loader/bind.cpp: estimate_load's companion (ABI 72).
int32_t estimate_cold_routes(const flyx_model_desc* desc, const flyx_open_options* opts, int32_t rows, double* out,
                             int32_t n_out);
// loader/bind.cpp: the unstaged QSA fetch's rate under these options (ABI 74), measured by backend.cpp's
// measure_qsa_fetch on the shape it gives.
int qsa_fetch_rate(const flyx_model_desc* desc, const flyx_open_options* opts, double* bytes_per_ms);
int measure_qsa_fetch(int k_row_bytes, int v_row_bytes, int lane_bytes, int group_rows, int groups,
                      double* bytes_per_ms);
// runtime/state.cpp: a round's attention at depths, exact and through the copy (ABI 73).
int32_t measure_attention(flyx_bmodel* m, const int32_t* depths, int32_t n, double budget_ms,
                          flyx_attention_point* out);
int seq_new(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out);
void seq_free(flyx_seq* s);
int seq_bytes(flyx_bmodel* m, int32_t max_ctx, uint64_t* out);
int seq_new_in(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq** out);
// A sequence of max_ctx tokens, every position on the device, whose rounds are only captured, never run
// (flyx_seq::capture_only): its device arena takes one piece of physical memory where the driver maps memory.
int seq_new_capture(flyx_bmodel* m, int32_t max_ctx, flyx_seq** out);
int seq_size(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out);
// homes (ABI 113, seq_kv_geometry): the target's caches' FLYX_KV_HOME_*, in the ABI 90 per-cache order.
int seq_size_with_reuse(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out, size_t* gather_pool,
                        size_t* gather_lse, std::vector<int8_t>* homes = nullptr);
// ABI 113: seq_size's dry build of `layout`, and the target's caches' FLYX_KV_HOME_* in homes[0, min(n, n_kv_home)).
int seq_kv_geometry(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out, int32_t* homes, int32_t n);
int memory(flyx_bmodel* m, flyx_memory_info* out);
void alloc_batch(flyx_bmodel* m);  // the batch rounds' buffers, at open
// Strata attention's scratch for `rows` rows of nh query heads over nkv KV heads (g_hd: query heads a KV head times
// the head dim, at most; 0: nh / nkv * hd), its selection `st.how` set; s->strata's log-sum-exp bytes in
// s->strata_lse_bytes.
void strata_scratch(const flyx_bmodel* m, flyx_seq* s, flyx::cuda::StrataScratch& st, int rows, int nh, int nkv,
                    int hd, int g_hd = 0);
// Lazily allocate (or grow) standalone s->strata scratch when a paged kv_draft object first activates.
// Returns true when the scratch buffer was newly allocated or reallocated (so captured graphs must recapture).
bool ensure_paged_strata_scratch(const flyx_bmodel* m, flyx_seq* s, int want_rows = 0);
// runtime/tiers.cpp: the copy ring of a session with copies in host memory, by its cap and layout:
// s->copy_chunk_positions, copy_chunks_cap and copy_ring (strata_copy_chunks a copy at the full context, 0: where
// copy_ring_buys, kCopyChunksAuto; whole copies where a wide round plan is lowered, flyx_bmodel::wide_round, or where
// a chunk would hold no less), after every cache of the session's state is made (its stagings, positions and copies).
void copy_ring_geometry(const flyx_bmodel* m, flyx_seq* s);

// runtime/graphs.cpp: a captured graph's nodes by kind and what it takes at most once instantiated; a
// round plan lowered, its first graph's size (counted once: the first capture's), freed; the room for a session's
// graphs (0 with graphs off; `count`: the plans no session captured yet sized first, on a session of their own, which
// throws where that cannot be made); room for a graph of `bytes` beside the session's own and its shares of batch
// graphs, the ones it ran least lately given up (false: none, the round runs without a graph).
GraphSize graph_size(cudaGraph_t g, const GraphPrices& price);
// The kernels a captured graph holds (its conditional bodies' and child graphs' too) loaded into the process: CUDA
// loads a kernel's module at its first launch or at the instantiation of a graph that holds it (lazy module loading),
// which is a request's first rounds unless the load does it.  Asks each kernel's attributes once a process; nothing is
// instantiated or run.  The load's warm-up of the kernels its rounds will run: the round graphs it captures to size
// them (round_graph_size) and the copy's attention kernels (prepare_strata_advice).
void load_graph_kernels(cudaGraph_t g);
// Whether CUDA loads a kernel's module at its first launch (lazy module loading, the driver's default) rather than
// every module with the context (CUDA_MODULE_LOADING=EAGER): false only where the driver says eager
// (cuModuleGetLoadingMode), asked once a process.
bool lazy_module_loading();
void plan_lowered(flyx_bmodel* m, const flyx_plan* p);
void plan_counted(flyx_bmodel* m, const flyx_plan* p, size_t bytes);
void forget_graphs(flyx_bmodel* m, const flyx_plan* p);
size_t graph_keep(const flyx_seq& s, bool count = false);  // what the session's graphs may hold
size_t graph_room(const flyx_seq& s, bool count = false);  // and the pool's part beside it: what seq_bytes counts
bool make_graph_room(flyx_seq* s, size_t bytes);
// A batch graph dropped (once the batch stream is done with it: *synced), its share given back to its sequences
// (`quiet`: a CUDA error let go, not thrown, for seq_free); room for a share of a new one in each of `seqs` (the
// batch's lock held; false: none, the batch runs without a graph).
using BatchGraphs = std::map<BatchKey, BatchRounds::CachedGraph>;
BatchGraphs::iterator drop_batch_graph(BatchRounds& B, BatchGraphs::iterator it, bool* synced, bool quiet = false);
bool make_batch_room(BatchRounds& B, flyx_seq* const* seqs, int n, size_t share);

// runtime/sleep.cpp: sleeps about `us` microseconds (on Windows a high-resolution timer: at least ~0.5 ms)
void sleep_us(int64_t us);

// runtime/runner.cpp
int launch_batch(flyx_plan* const* plans, flyx_seq* const* seqs, const flyx_gen_params* const* gens,
                 int32_t n);
// Testing: the next round of several sequences that runs its rows together and comes to `point` fails there, once,
// as a driver call refused there would.  kBatchFaultRows: the launch of its rows, their graph's or the first of
// their kernels (a graph of the whole round refused: nothing of the round is out; in every other case the round
// is, out once its launches begin).  kBatchFaultOwn (the rounds whose rows are a graph apart from their sequences'
// own launches): behind those launches after the rows, each sequence's accept and commit out and its ring entry not
// copied.  kBatchFaultDone: behind the round's last launch, at its events.  kBatchFaultNone: none.
enum BatchFault { kBatchFaultNone, kBatchFaultRows, kBatchFaultOwn, kBatchFaultDone };
void batch_fault_for_test(int point);
// What a stack's shared rounds ask of a batch (regions/layers.h SharedStack::shares): a request under a relaxed
// acceptance rule; two round plans that run the same nodes after their drafting, by the same implementations.
bool relaxed(const flyx_gen_params* g);
bool same_target(const flyx_plan* a, const flyx_plan* b);
void sync_stream(flyx_seq* s);
void set_params(flyx_seq* s, int position, int anchor, int round);  // and forget_canvas
void reset_state(flyx_seq* s, int anchor);
// DV's canvas follows no round (DvCanvas::next_start = -1): its next round drafts DV's first tree and its canvas pass
// starts from MASK (a prefill's CONTEXT, a rewind, a restore, a snapshot load); queued on st.
void forget_canvas(flyx_seq* s, cudaStream_t st);
int prefill(flyx_plan* p, flyx_seq* s, const int32_t* tokens, int32_t n, const flyx_gen_params* sample);
int prefill_ex(flyx_plan* p, flyx_seq* s, const flyx_prefill_input* in, const flyx_gen_params* sample);
int vision_room(flyx_plan* p, int32_t* out_patches);
int encode_vision(flyx_plan* p, const flyx_vision_input* in, float* out_embeds, int32_t out_cap_rows,
                  int32_t* out_rows);
int launch(flyx_plan* p, flyx_seq* s, const flyx_gen_params* g);
// A greedy round of plan p on s, captured as launch() would and not kept: its graph's size (graph_room).
GraphSize round_graph_size(flyx_plan* p, flyx_seq* s);
int graph_stats(flyx_seq* s, flyx_graph_stats* out);  // the ABI's
int read_result(flyx_seq* s, flyx_round_result* out);
int read_logits(flyx_seq* s, int32_t row, float* out);
int ready(flyx_seq* s);
int set_reply(flyx_seq* s, const int32_t* tokens, int32_t n);
int rewind(flyx_seq* s, int32_t pos, int32_t anchor);
int checkpoint(flyx_seq* s, int32_t c);
int prefill_snapshot(flyx_seq* s, int32_t pos);
int seq_limits(flyx_seq* s, flyx_seq_limits* out);
int keep_lent_pages(flyx_bmodel* m, int32_t on);
int restore(flyx_seq* s, int32_t c, int32_t anchor);
// A checkpoint in host memory and back (runtime/runner.cpp).
int snapshot_bytes(flyx_seq* s, int32_t c, int32_t begin, uint64_t* out);
int snapshot_save(flyx_seq* s, int32_t c, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes);
int snapshot_load(flyx_seq* s, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor);
int replay_head(flyx_plan* p, flyx_seq* s, const flyx_gen_params* sample);
int prepare_strata_advice(flyx_bmodel* m, const flyx_seq_layout* layout, const flyx_strata_request* req,
                          flyx_strata_report* out);
int set_oracle(flyx_seq* s, const int32_t* tokens, int32_t n);

// runtime/startup_probe.cpp (ABI 90 startup measurement probes)
int startup_query_switches(flyx_bmodel* m, flyx_startup_switch_info* out);
int startup_measure_event_overhead(int32_t repeats, flyx_startup_point_result* out);
int startup_measure_pcie(int32_t direction, int32_t pinned, uint64_t bytes, int32_t repeats,
                         flyx_startup_point_result* out);
int startup_measure_stages(flyx_bmodel* m, const flyx_startup_stage_req* req, flyx_startup_stages_result* out);
int startup_measure_clocked_stages(flyx_bmodel* m, const flyx_startup_stage_req* req, flyx_startup_stages_result* out,
                                   flyx_startup_clock_report* clocks, flyx_startup_clock_sample_fn record, void* context);
int startup_measure_cpu_moe(flyx_bmodel* m, int32_t block_index, int32_t rows, int32_t cpu_threads, int32_t repeats,
                            flyx_startup_point_result* out);
int startup_measure_graph_capture(flyx_bmodel* m, int32_t repeats, flyx_startup_point_result* out);
int startup_measure_concurrent_ram(int32_t pinned, uint64_t bytes, int32_t cpu_threads, int32_t repeats,
                                   flyx_startup_concurrent_ram_result* out);

}  // namespace flyx::cuda
