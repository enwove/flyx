// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Paged Inkling Classes 3 & 4 (dense_weights, expert_group, plus embed_weights & head_weights):
// binds pinned external host slabs into PagedRuntime's ObjectTable, populates newly
// resident VRAM objects, and updates block pointers.
#pragma once

#include "flyx/backend_abi.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

struct flyx_bmodel;

namespace flyx::cuda {
struct Launch;
struct MlpBlock;
struct MoeBlock;
struct PagedGatherLayer;  // regions/paged_gather.h
}

namespace flyx::cuda::paged {

struct StepLists;

void size_cpu_mailbox(flyx_bmodel* m);

// Read-only load-time probe (ABI 109): raises each weight object's bytes/max_bytes to at least its actual
// backend-packed byte size (e.g. GGML K-quant/IQ repacking or blocks=bf16) before VA reservation and migration.
void probe_packed_weight_bytes(flyx_bmodel* m, std::vector<flyx_res_object>* objects);

// Load-time placement has no executable pass. Decode takes its splits and fill permissions from the same pass.
void bind_paged_weights(flyx_bmodel* m, const flyx_res_pass_plan* pass = nullptr);

// After a decode publish of `plan` and its binds (which ran the gather probe and cleared the tail preload): lets the
// publishes that follow leave the weights alone while they stay where this one put them (PagedRuntime::settle_weights).
void settle_paged_weights(flyx_bmodel* m, const flyx_res_pass_plan& plan);

// True if `m` has migrated its weights onto PagedRuntime.
bool has_paged_weights(const flyx_bmodel* m);

// Whether a prompt pass's gathered slices may hold the host until the device has counted their copies
// (regions/paged_pass_gather.h, PassGatherSlice::count_host): not while the decode expert cache is live, for the pass
// then holds the cache's turn (ExpertCacheTurn), which every other stream's round waits for.
bool pass_waits_for_counts(const flyx_bmodel* m);

// Maximum round row count that any migrated paged MoE layer wants to gather on a side stream (0: none, 1: single-row
// only, planned_rows: multi-row). Avoids reserving hundreds of MiB of unused gather scratch when no layer gathers.
int max_paged_gather_rows(const flyx_bmodel* m, int planned_rows);

// True if applying `plan` will change any active weight object's resident pin set, size, or bound base pointer (B3).
bool plan_changes_paged_weights(const flyx_bmodel* m, const flyx_res_pass_plan* plan, uint32_t phase);

// Synchronize the binder's internal H2D copy stream (called before unmapping/rebinding resident weight pins).
void drain_paged_weight_streams(flyx_bmodel* m);

// Worst-case extra graphed segments (past the 1 whole-round baseline graph) a flat round plan `p` may split into
// on `m` across any 1..L dense-ring spill / cpu_split assignment (0 when weights are not paged or `p` is adaptive):
// used by graphs.cpp to reserve per-segment graph and first-fork headroom without double-counting counted segments.
size_t paged_dense_max_extra_segments(const flyx_bmodel* m, const flyx_plan* p);
bool paged_has_dense_weights(const flyx_bmodel* m);

// True if `block_index`'s dense/embed/head weight object is currently resident on device.
bool is_paged_block_dense_resident(const flyx_bmodel* m, int block_index);

// The MoE block of the drafter's own routed layer (PagedWeightsState::drafter_expert_layer: an MTP's experts), which a
// round's drafts alone run, one sequence at a time (a skeleton load's before its pack); -1: none paged.
int drafter_expert_block(const flyx_bmodel* m);

// The MTP block whose layer is two drafter_weights parts (models/drafters/drafter_tree.h, mtp_weight_parts_refusal:
// hyper-connections, the model's only embedding and head), -1 for none.  Its prefill context is a drafter context
// step (regions/pass_steps.cpp), whatever the weights' migration: the manifest names that step whenever it names the
// parts.
int paged_mtp_part_block(const flyx_bmodel* m);

// Read per-logical-expert routing hits from a migrated paged MoE layer's route_histogram (prefill + decode counters).
// Returns 0 on success, -1 if `moe` is not a migrated paged expert layer with a histogram.
int read_paged_router_hits(const flyx_bmodel* m, const MoeBlock* moe, uint64_t* out_distinct, uint64_t* out_rows,
                           uint64_t* per_expert, int32_t n_per_expert);

// The decode expert profile's key (ExpertAddressSpace's histogram: gate|up or gate, and down weights) of the migrated
// paged layer holding block `block_index`, whose MoeBlock no longer names its mapped pair, or of a skeleton load's
// layer before its planes are paged; false if none.
bool paged_layer_profile_weights(const flyx_bmodel* m, int block_index, std::pair<int, int>* out);
// A request's start (begin) or end on `seq`'s stream, for the decode expert profile once the weights are paged: the
// routes the requests' rounds decoded between the first open request's start and the last one's end, merged into the
// profile file (bind_weights.cpp).  No-op unless migrated with profiles on; never throws: a failure stops recording.
void profile_request_boundary(flyx_bmodel* m, const void* seq, cudaStream_t stream, bool begin) noexcept;

// A migrated paged MoE block (stacked gate|up or gate and up stored apart), as paged_gather.h's functions take it (its
// bound group tables, its projections' planes; the whole-layer matrices bind_paged_layer_mats left on it).  The layer
// (moe_layer), the probe and the flags build it here alone.
PagedGatherLayer paged_gather_layer(const MoeBlock& moe);

// Read-only getter for the one-time paged gather micro-probe results (returns false until measured): the rates of the
// layout class (gate|up stacked, or stored apart) most of the paged expert layers have.
bool read_paged_gather_probe(const flyx_bmodel* m, double* r1_ovh_ms, double* r1_save_ms, double* multi_ovh_ms,
                             double* multi_save_ms);

// Gate 4 evidence for one MoE block (plan_facts' cpu_gpu_order and cold_layer_caps' CPU_EXACT read only this): the
// CPU's cold-expert arithmetic is the GPU kernel's bit for bit (Q8_0, or NVFP4 under q8 rounds; moe_act_base's
// activations; stacked gate|up or separately stored gate and up with matching bit-exact dtypes). Reads
// described_experts metadata when skeleton weights are not yet bound. The caller adds the exact activation.
bool moe_cold_cpu_bit_exact(const MoeBlock& moe, int rounds);
// Adds the number of the block's expert weights to `values`, under the type the CPU's workers take them in
// (hybrid_mailbox.h cold_split_dot_type's); those the rounds leave to the GPU are not counted.
void add_cold_cpu_values(const MoeBlock& moe, int rounds, std::map<int, double>* values);

// The option gate for the automatic split of a decode cache's misses. Also used before weights are bound.
bool cache_split_auto(const flyx_bmodel* m);
bool cache_split_shape(const MoeBlock& moe);

// Whether the CPU can run one dense Q4_K SwiGLU MLP block (dense_cpu_mlp_runtime.cpp).  Its bits are the GPU round's
// where moe_situ is kSituExact (gate 4).
bool dense_mlp_cpu_fit(const MlpBlock& f);

// Dispatches a decode round's CPU-assigned dense Q4_K MLP block (GPU RMSNorm -> CPU Q4_K panel MLP -> GPU post_norm/add).
void execute_dense_cpu_mlp(flyx_bmodel* m, const MlpBlock& f, float* x, int rows, float* h, const Launch& L);

// ABI 112 cold_layer_caps, read-only (no worker, scratch or measurement starts): FLYX_COLD_CAP_* bits of each bound
// paged expert layer at its physical layer; *out_n_layers 0 before weights migrate.
int read_cold_layer_caps(const flyx_bmodel* m, uint32_t* out_caps, uint32_t capacity, uint32_t* out_n_layers);

// Before place_weights / enter_prefill / enter_decode changes anything bound: every object handed to the CPU must be
// a cold expert group of a bound layer the CPU can run, and the CPU workers and their scratch must start (only now,
// when a plan first hands them a layer). Throws with the reason otherwise; a refused plan leaves bindings as they were.
void prepare_cpu_cold_experts(flyx_bmodel* m, const flyx_res_object* objects, uint32_t n_objects,
                              const flyx_cold_split* cold_splits, uint32_t n_cold_splits, const char* op_name);

// Called when PagedRuntime::load_plan(nullptr) drops all resident pins.
void on_paged_plan_cleared(flyx_bmodel* m);

// Gives back the decode rounds' pageable expert stage (pageable_stage.h) before an executable publish maps its plan:
// that plan was priced with these bytes free (memory() reports them with the paged pool), and a decode plan's own
// bind sizes the stage again (take_pageable_stage).  The decode dense ring stops with it: its slots are the bound
// plan's pool span, which the next plan may give a prompt's arena.  Under residency_mu exclusive.
void release_pageable_stage(flyx_bmodel* m);
// Holds the stage the bound decode plan's rounds take (bind_paged_weights sized it), after the publish's pool gave
// back the pages that plan does not hold: an allocation that fails fails the publish, never a round.
void take_pageable_stage(flyx_bmodel* m);
// Of each of `n` layout objects, how the decode dense ring carries it, after place_weights packed them (either array
// may be null; 0 for an object that is no layer's dense weights): the bytes of its packing the CPU's MLP reads in
// place, which the ring leaves in host memory (DenseObject::cpu_hi - cpu_lo: flyx_res_layout's
// out_object_cpu_mlp_bytes), and those of the blocks it copies apart from the rest (DenseObject::lead_bytes:
// out_object_lead_bytes).
void report_dense_parts(const flyx_bmodel* m, const flyx_res_object* objects, uint32_t n, uint64_t* cpu_mlp,
                        uint64_t* lead);

// Refresh streamed weight pointers (expert_group dev_bases + paged_groups, dense_weights, embed_weights,
// head_weights) from ObjectTable for the active step on compute stream `st`. Called from PagedPassScope::begin_step
// after StepExecutor::begin_step has bound the step's streaming-arena offsets and ordered `st` after pull_done_.
void rebind_step_weight_pointers(flyx_bmodel* m, int step_kind, int physical_layer, cudaStream_t st);

// Restore every weight block pointer and expert dev_bases table to its plan-publish fixed-VA / host_read baseline
// on stream `st` when a prefill pass finishes.
void restore_fixed_weight_pointers(flyx_bmodel* m, cudaStream_t st);

// On-demand pageable cold-expert staging for decode rounds (768K-1M+ contexts where cold experts overflow pinned
// RAM into PageablePool): reads routed expert IDs from `moe_idx_dev`, stages any hit pageable expert groups into
// a small VRAM scratch buffer via the parallel copy ring, and patches `dev_bases` so the exact same grouped GPU
// MoE kernels execute bit-identically (Gate 4). No-op when no hit expert is pageable.
void stage_pageable_decode_experts(flyx_bmodel* m, const MoeBlock* moe, const int* moe_idx_dev, int n_pairs,
                                   cudaStream_t st);

// The decode dense ring (decode_dense_ring.cpp) for a round's nodes [begin, end) of `p` on compute stream `st`: begin
// orders the parts the round reads (of the streamed dense layers, and of the CPU dense layers' rests), binds their
// objects to the ring's slots and copies the first into each; turn, ahead of a node of `block`, takes the slot of the
// part read so far for the next one it holds and waits for the copy of the part the node reads; end binds the objects
// back to their baselines.  No-ops unless the bound decode plan streams dense weights or runs dense MLPs on the CPU
// (paged_streamed_dense_decode).
void decode_dense_round_begin(flyx_bmodel* m, const flyx_plan* p, size_t begin, size_t end, cudaStream_t st);
void decode_dense_turn(flyx_bmodel* m, int block, cudaStream_t st);
void decode_dense_round_end(flyx_bmodel* m, cudaStream_t st);
// Whether a turn ahead of a node of `block` does anything: what the nodes before it left to be launched goes first.
bool decode_dense_turns(const flyx_bmodel* m, int block);
// Whether a node of `next`, right after one of `block`, reads a part the ring lands for it: nothing of the next node's
// weights may be read ahead of its turn.
bool decode_dense_lands_at(const flyx_bmodel* m, int block, int next);

// One segment of a segmented decode round (runtime/runner.cpp): cut at the decode dense ring's turns and around eager
// CPU MLPs (MlpBlock::paged_cpu_mlp), so that resident layers, a streamed layer's parts and tails each capture into
// fixed-address CUDA graphs without a copy into the ring mid-capture.
struct DecodeDenseSegment {
  size_t begin = 0, end = 0;     // [begin, end) node indices in flyx_plan
  bool ring_turn = false;        // call decode_dense_turn ahead of it, for its first node's block
  bool eager_cpu_mlp = false;    // true: 1-node [begin, begin+1) MlpBlock with paged_cpu_mlp; executed eagerly
  bool copy_ring_tail = false;   // true on the final graphed segment (appends copy_ring(s))
};

std::vector<DecodeDenseSegment> decode_dense_plan_segments(const flyx_bmodel* m, const flyx_plan* p, int rows);

// Re-arms the surviving decode plan's dense ring after a failed enter_decode/enter_prefill publish that already
// ran release_pageable_stage() (quiescing the ring) before throwing.  Under residency_mu exclusive.
void restore_decode_dense_ring_after_failed_publish(flyx_bmodel* m);

// RAII guard for dry segmented graph capture (zero DMA, zero PassMark mutations): holds dense_ring_mu, binds the ring's
// objects to their places in the slots, and restores baselines before releasing dense_ring_mu on destruction.
struct DecodeDenseCaptureBindGuard {
  std::unique_lock<std::mutex> ring_lock;
  flyx_bmodel* m = nullptr;
  bool active = false;

  DecodeDenseCaptureBindGuard(flyx_bmodel* model, bool enable);
  DecodeDenseCaptureBindGuard(const DecodeDenseCaptureBindGuard&) = delete;
  DecodeDenseCaptureBindGuard& operator=(const DecodeDenseCaptureBindGuard&) = delete;

  ~DecodeDenseCaptureBindGuard() noexcept;
};

// RAII scope guard pairing decode_dense_round_begin / decode_dense_round_end under dense_ring_mu: finish() ends the
// round on the normal path (propagating errors) and releases dense_ring_mu, while the destructor restores baselines,
// marks the round end, and unlocks on exception unwind.
struct DecodeDenseRoundGuard {
  std::unique_lock<std::mutex> ring_lock;
  flyx_bmodel* m = nullptr;
  cudaStream_t st = nullptr;
  bool active = false;

  DecodeDenseRoundGuard(flyx_bmodel* model, const flyx_plan* p, size_t begin, size_t end, cudaStream_t stream,
                        bool enable);
  DecodeDenseRoundGuard(const DecodeDenseRoundGuard&) = delete;
  DecodeDenseRoundGuard& operator=(const DecodeDenseRoundGuard&) = delete;

  void finish();
  ~DecodeDenseRoundGuard() noexcept;
};

// The tail of a prompt's last pass copies the decode plan's weights back into their slots of the shared phase pool as
// the pass's steps leave them.  Without a shared pool there is nothing to do ahead: the decode plan copies them.
void prepare_tail_decode_preload(flyx_bmodel* m, const StepLists& active_lists);
void record_tail_step_event(flyx_bmodel* m, size_t step_idx, cudaStream_t compute_stream,
                            cudaStream_t exec_copy_stream = nullptr);
void advance_tail_decode_preload(flyx_bmodel* m, size_t completed_step);
void cancel_tail_decode_preload(flyx_bmodel* m) noexcept;

// Synthetic binding descriptors used by paged_test to drive PagedPassScope::begin_step ->
// rebind_step_weight_pointers -> restore_fixed_weight_pointers end-to-end without a GGUF checkpoint.
struct PagedDenseTestBinding {
  int tid = -1;
  int kind = 0;                 // ObjectClass (embed_weights, head_weights, dense_weights)
  int layer_index = -1;         // physical layer (-1 for embed/head)
  size_t packed_bytes = 0;
  uint8_t** target_ptr = nullptr;
  size_t fixup_offset = 0;
  bool gpu_accessible = true;
  int dflash2_block = -1;        // >= 0: the selector codebooks of this DFlash2 block (DenseObject::dflash2_codebooks)
};

struct PagedExpertLayerTestBinding {
  int physical_layer = -1;
  int moe_block_index = -1;
  std::vector<int> group_tids;
  std::vector<int> group_first_expert;
  std::vector<int> group_counts;
  std::vector<size_t> group_packed_bytes;
  bool gpu_accessible = true;
  // The MoE block stores its up apart (set MoeBlock::separate_gate_up too): each group binds an up plane at
  // packed_bytes / 4, between gate's (0) and down's (packed_bytes / 2).
  bool separate_up = false;
};

void install_paged_weight_bindings_for_test(flyx_bmodel* m,
                                            const std::vector<PagedDenseTestBinding>& dense_descs,
                                            const std::vector<PagedExpertLayerTestBinding>& expert_descs);

}  // namespace flyx::cuda::paged
