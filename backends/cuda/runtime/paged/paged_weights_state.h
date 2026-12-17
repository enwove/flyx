// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Internal state and shared helpers for the paged weight subsystem (split out of bind_weights.cpp).
// Included only by backends/cuda/runtime/paged/*.cpp — never from backend.h or external headers.
#pragma once

#include "backends/cuda/runtime/paged/bind_weights.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/paged/restore_pacing.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

constexpr uint32_t kWeightClassesMask =
    object_class_bit(ObjectClass::dense_weights) | object_class_bit(ObjectClass::expert_group) |
    object_class_bit(ObjectClass::embed_weights) | object_class_bit(ObjectClass::head_weights) |
    object_class_bit(ObjectClass::drafter_weights);

bool is_weight_class(ObjectClass c);
size_t available_pinned_room(flyx_bmodel* m, const PagedRuntime& rt);
void check_pinned_room(flyx_bmodel* m, const PagedRuntime& rt, size_t need_bytes);

struct DenseObject {
  int tid = -1;
  ObjectClass kind = ObjectClass::dense_weights;
  int layer_index = -1;              // physical layer index for dense_weights (-1 for embed/head)
  std::vector<int> weight_layers;    // all indices in LayerRing::weight_layers() sharing this physical layer
  std::vector<int> blocks;
  std::vector<PagedFixup> fixups;
  size_t packed_bytes = 0;
  uint8_t* baseline_base = nullptr;  // fixed-VA / host_read baseline set by bind_paged_weights
  uint8_t* last_bound_base = nullptr;
  bool currently_resident = false;
  bool test_gpu_accessible = false;  // used only by synthetic from_test fixtures
};

struct ExpertGroupEntry {
  int tid = -1;
  int part = 0;
  int first_expert = 0;
  int count = 0;
  PagedGroupLayout layout;
  uint8_t* host_ptr = nullptr;  // cached mirror of ObjectTable::get(tid).host_ptr() (unified host_pool_/pageable_pool_)
  size_t packed_bytes = 0;
  size_t slab_bytes = 0;
  bool gpu_accessible = false;
};

struct ExpertLayer {
  int physical_layer = -1;
  std::vector<int> weight_layers;  // all visit indices in LayerRing::weight_layers() sharing this physical layer
  std::vector<int> moe_blocks;     // all MoeBlock indices sharing this physical layer
  int n_experts = 0;
  int top_k = 0;
  int group_experts = 0;
  bool biased = false;
  PagedGroupLayout layout;
  std::vector<ExpertGroupEntry> groups;
  static constexpr int kDevBasesSlots = 8;  // pinned host ring for zero-stall async dev_bases updates on compute stream
  const uint8_t** dev_bases = nullptr;   // device [n_groups]
  const uint8_t** dev_hosts = nullptr;   // device [n_groups]
  uint8_t* dev_resident = nullptr;       // device [n_experts]
  uint8_t* dev_cpu_ok = nullptr;         // device [n_experts] 0/1: off-GPU & CPU-readable pinned host slab
  const uint8_t** host_bases_ring = nullptr;       // cudaHostAlloc [kDevBasesSlots * n_groups]
  cudaEvent_t base_slot_done[kDevBasesSlots] = {}; // compute-stream completion fence per ring slot
  uint8_t base_slot_pending[kDevBasesSlots] = {};
  int next_base_slot = 0;
  std::vector<const uint8_t*> baseline_bases;  // fixed-VA / host_read baseline set by bind_paged_weights
  std::vector<const uint8_t*> last_bases;
  std::vector<const uint8_t*> last_hosts;
  std::vector<uint8_t> last_resident;
  std::vector<uint8_t> last_cpu_ok;
  uint32_t* route_histogram = nullptr;  // device [2 * n_experts]: [0..E-1] prefill, [E..2*E-1] decode
  std::vector<double> prior_scores;     // normalized logical expert prior probabilities [n_experts] (empty if uniform)
  int resident_experts = 0;

  ExpertLayer() = default;
  ExpertLayer(const ExpertLayer&) = delete;
  ExpertLayer& operator=(const ExpertLayer&) = delete;
  ExpertLayer(ExpertLayer&& o) noexcept
      : physical_layer(o.physical_layer),
        weight_layers(std::move(o.weight_layers)),
        moe_blocks(std::move(o.moe_blocks)),
        n_experts(o.n_experts),
        top_k(o.top_k),
        group_experts(o.group_experts),
        biased(o.biased),
        layout(std::move(o.layout)),
        groups(std::move(o.groups)),
        dev_bases(std::exchange(o.dev_bases, nullptr)),
        dev_hosts(std::exchange(o.dev_hosts, nullptr)),
        dev_resident(std::exchange(o.dev_resident, nullptr)),
        dev_cpu_ok(std::exchange(o.dev_cpu_ok, nullptr)),
        host_bases_ring(std::exchange(o.host_bases_ring, nullptr)),
        next_base_slot(std::exchange(o.next_base_slot, 0)),
        baseline_bases(std::move(o.baseline_bases)),
        last_bases(std::move(o.last_bases)),
        last_hosts(std::move(o.last_hosts)),
        last_resident(std::move(o.last_resident)),
        last_cpu_ok(std::move(o.last_cpu_ok)),
        route_histogram(std::exchange(o.route_histogram, nullptr)),
        prior_scores(std::move(o.prior_scores)),
        resident_experts(o.resident_experts) {
    for (int s = 0; s < kDevBasesSlots; ++s) {
      base_slot_done[s] = std::exchange(o.base_slot_done[s], nullptr);
      base_slot_pending[s] = std::exchange(o.base_slot_pending[s], 0);
    }
  }
  ~ExpertLayer() {
    for (int s = 0; s < kDevBasesSlots; ++s) {
      if (base_slot_done[s]) cudaEventDestroy(base_slot_done[s]);
    }
    if (host_bases_ring) cudaFreeHost(host_bases_ring);
    if (dev_bases) cudaFree(dev_bases);
    if (dev_hosts) cudaFree(dev_hosts);
    if (dev_resident) cudaFree(dev_resident);
    if (dev_cpu_ok) cudaFree(dev_cpu_ok);
  }
};

void bind_paged_group_mats(PagedExpertGroup& pg, const PagedGroupLayout& lo, uint8_t* base, int count);
void bind_paged_layer_mats(MoeBlock& moe, int n_experts);
bool is_object_resident(const PagedRuntime& rt, int tid);

struct TailPreloadItem {
  int tid = -1;
  int ready_after_step = -1;
  int wait_compute_step = -1;
  int wait_wb_step = -1;
  size_t bytes = 0;
  size_t gran_bytes = 0;
  size_t pool_offset = ObjectRecord::kNoPoolOffset;  // != kNoPoolOffset: already mapped in shared phase pool
  const uint8_t* host_src = nullptr;
  bool gpu_accessible = false;
  bool low_zone = false;  // true: overlaps a prefill arena slot released after ready_after_step (needs step event wait)
  bool is_expert = false;
};

struct TailCopyJob {
  int tid = -1;
  uint8_t* dev_dst = nullptr;
  const uint8_t* host_src = nullptr;
  size_t bytes = 0;
  size_t pool_offset = ObjectRecord::kNoPoolOffset;
  bool gpu_accessible = false;
  bool low_zone = false;
  cudaEvent_t wait_event = nullptr;
  cudaEvent_t wait_wb_event = nullptr;
  std::vector<cudaEvent_t> wait_evict_events;
  TransferTicket ticket;  // the queue's order (push_by_deadline): background, deadline = the step it is ready after
};

struct TailCompleted {
  int tid = -1;
  size_t bytes = 0;
  size_t pool_offset = ObjectRecord::kNoPoolOffset;
};

void copy_resident_bytes(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes, bool host_gpu_accessible,
                         HostTransferEngine& xfer, cudaStream_t stream);
void copy_resident_object(PagedRuntime& rt, int tid, const uint8_t* host_src, size_t bytes, bool host_gpu_accessible,
                          cudaStream_t stream);

int mtp_part_block(const flyx_bmodel* m);
std::vector<std::vector<int>> drafter_part_blocks(const flyx_bmodel* m);
int paged_sign_head_drafter_part(const flyx_bmodel* m, const std::vector<std::vector<int>>& part_blocks);

struct PagedSignHeadPlan {
  std::vector<int> head_ids;
  bool dspark_markov = false;
};

PagedSignHeadPlan plan_paged_sign_heads(const flyx_bmodel* m);
std::pair<size_t, size_t> sign_head_plane_bytes(int N, int K);
size_t advance_paged_sign_head_tail(const flyx_bmodel* m, size_t base_cursor, const PagedSignHeadPlan& plan);
size_t advance_paged_dv_tables_tail(const flyx_bmodel* m, size_t base_cursor);

// Whether a drafter block reads embedding block `embed` (its `embed` names it), and whether in its prefill context too
// (mtp_context, eagle4_context and dv_context gather its rows; the others read it in draft rounds only).
struct EmbedDrafterReaders {
  bool rounds = false, context = false;
};

EmbedDrafterReaders embed_drafter_readers(const flyx_bmodel* m, int embed);

// A layout class's paged gather rates from the load-time probe (ms; measure_paged_gather): per cold expert saved by
// gathering it rather than reading it in place, and the gather's fixed cost a layer visit, for single-row rounds and
// rounds of multi_rows rows.  Zero saving: not measured, refused (refusal) or not paying, and never enabled.
struct PagedGatherRates {
  double r1_overhead = 0.0, r1_save = 0.0, multi_overhead = 0.0, multi_save = 0.0;
  int multi_rows = 8;
  bool probed = false;
  const char* refusal = nullptr;  // a static string
};

// The decode expert profile's recording once the planes moved here (profile_request_boundary): ExpertAddressSpace's
// request boundaries stop at the migration, and its v2 file goes on taking a user request's decode routes from the
// paged route_histogram's decode half, read in one batch when the first open request begins and when the last ends.
struct PagedProfileRecorder {
  std::unordered_map<int, std::pair<int, int>> weights_by_phys;  // migrated layer -> its histogram's key there
  std::mutex mu;
  std::vector<const void*> open;  // the sequences whose request is open (began after the migration)
  // The window's start: each expert layer's decode half and the counter it was read from (a rebound one starts over).
  std::vector<std::vector<uint32_t>> base;
  std::vector<const uint32_t*> base_hist;
  uint32_t* pinned = nullptr;
  size_t pinned_cap = 0;
  bool failed = false;  // a read failed: no more recording for this model, its requests untouched
  ~PagedProfileRecorder() {
    if (pinned) (void)cudaFreeHost(pinned);
  }
};

struct PagedWeightsState {
  bool migrated = false;
  bool from_test = false;
  bool from_skeleton = false;
  int device = 0;
  size_t host_granule = 0;
  size_t n_weight_layers = 0;
  cudaStream_t copy_stream = nullptr;
  std::vector<DenseObject> dense_objs;
  std::vector<ExpertLayer> expert_layers;
  std::unordered_map<int, size_t> block_to_dense;     // block index -> dense_objs index
  std::unordered_map<int, size_t> phys_to_dense;      // physical layer -> dense_objs index
  std::unordered_map<int, size_t> phys_to_expert;     // physical layer -> expert_layers index
  int embed_obj_idx = -1;
  int head_obj_idx = -1;
  // Tied heads and drafters also read the embedding outside its own step. Check residency for each reader.
  bool embed_kept = false;
  int embed_block = -1;
  int embed_tied_heads = 0;
  EmbedDrafterReaders embed_drafters;
  std::vector<int> drafter_obj_idx;  // dense_objs index of each migrated drafter_weights part
  std::unordered_map<int, size_t> resident_populated; // table id -> logical_bytes already populated in VRAM (M4)
  // Last committed decode (phase 1) baseline pointer signature: avoids bumping m->opened_epoch (and re-capturing
  // identical decode CUDA graphs) when bouncing decode -> prefill -> identical decode across requests.
  bool has_decode_sig = false;
  bool initial_high_zone_populated = false;
  std::vector<uint8_t*> last_decode_dense_bases;
  std::vector<const uint8_t*> last_decode_expert_bases;
  std::vector<uint8_t> last_decode_expert_gather;
  bool paged_gather_measured = false;
  double r1_gather_overhead = 0.0;
  double r1_gather_save_per_cold = 0.0;
  double multi_gather_overhead = 0.0;
  double multi_gather_save_per_cold = 0.0;
  int multi_gather_probe_rows = 8;
  // The separately stored gate/up layers' rates (paged_separate_gather.h); the fields above are gate|up's.
  PagedGatherRates sep_gather;
  // update_paged_gather_flags has priced the layers for a decode plan: their paged_gather_r1/multi flags are the
  // decision a later session's reserve takes (max_paged_gather_rows), not the measured rates again.
  bool gather_flags_published = false;
  // Decode rounds' staging of routed pageable expert groups (pageable_stage.h): backed by PagedRuntime's single
  // DevicePool (pageable_decode_vmm) when VMM is active so granules recycle with zero driver alloc churn, falling
  // back to device_malloc (pageable_decode_raw) otherwise.
  PoolVmmBuf pageable_decode_vmm;
  void* pageable_decode_raw = nullptr;
  uint8_t* pageable_decode_buf = nullptr;
  size_t pageable_decode_buf_bytes = 0;
  size_t pageable_stage_planned = 0;  // what the bound plan's rounds take: take_pageable_stage holds it
  size_t last_retier_moves = 0;
  size_t last_retier_bytes = 0;
  double last_retier_ms = 0.0;

  // Tail-of-pass async decode-resident weight preload state.
  std::vector<TailPreloadItem> tail_schedule;
  size_t tail_cursor = 0;
  size_t tail_total_decode_only_bytes = 0;
  size_t tail_scheduled_bytes = 0;
  size_t tail_headroom_bytes = 0;
  size_t tail_preloaded_bytes = 0;
  std::vector<int> tail_pinned_tids;
  flyx_bmodel* tail_owner = nullptr;
  flyx_bmodel* owner_model = nullptr;
  HybridPool* workers() const { return owner_model ? owner_model->cpu_workers() : nullptr; }
  // prepare_cpu_cold_experts started the workers before load_plan: the next bind registers the host slabs load_plan
  // left them to read.
  bool hybrid_planes_pending = false;
  PagedProfileRecorder profile;
  std::mutex tail_mu;
  std::condition_variable tail_cv;
  std::condition_variable tail_done_cv;
  std::deque<TailCopyJob> tail_queue;
  std::vector<TailCompleted> tail_completed;
  size_t tail_inflight = 0;
  bool tail_stop = false;
  bool tail_running = false;
  std::atomic<bool> tail_flush{false};
  std::atomic<bool> tail_cancel{false};
  std::atomic<bool> tail_stop_low_zone{false};
  std::vector<cudaEvent_t> tail_step_events;
  std::vector<uint8_t> tail_step_needs_event;
  std::vector<cudaEvent_t> tail_wb_events;
  std::vector<uint8_t> tail_wb_needs_event;
  // The tail worker's two chunks in flight (restore_pacing.h): each one's start and end on copy_stream (timed: the
  // link rate its chunk sizes follow), the older one's end waited for before a third is issued.
  cudaEvent_t tail_pace_ev[2] = {};
  cudaEvent_t tail_pace_start_ev[2] = {};
  uint64_t tail_seq = 0;  // TransferTicket::seq of the jobs queued
  RestoreTelemetry tail_telemetry;
  cudaStream_t hist_stream = nullptr;
  uint32_t* host_hist_pinned = nullptr;
  size_t host_hist_cap = 0;
  std::vector<size_t> hist_offsets;
  std::vector<uint8_t> hist_valid;
  bool hist_cached_for_gather = false;
  std::exception_ptr tail_err;
  std::thread tail_thread;

  void stop_tail_worker() noexcept {
    if (!tail_running) return;
    tail_cancel.store(true, std::memory_order_release);
    tail_flush.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(tail_mu);
      tail_stop = true;
    }
    tail_cv.notify_all();
    if (tail_thread.joinable()) tail_thread.join();
    tail_running = false;
    tail_stop = false;
    tail_queue.clear();
    tail_completed.clear();
    tail_inflight = 0;
    tail_err = nullptr;
  }

  ~PagedWeightsState() {
    stop_tail_worker();
    if (auto* pool = workers()) {
      pool->quiesce();
      pool->clear_planes();
      if (owner_model->cpu_execution) owner_model->cpu_execution->stop();
    }
    pageable_decode_vmm.release();
    if (pageable_decode_raw) {
      (void)cudaFree(pageable_decode_raw);
      pageable_decode_raw = nullptr;
    }
    pageable_decode_buf = nullptr;
    pageable_decode_buf_bytes = 0;
    if (copy_stream) {
      (void)cudaStreamSynchronize(copy_stream);
      (void)cudaStreamDestroy(copy_stream);
    }
    if (hist_stream) {
      (void)cudaStreamSynchronize(hist_stream);
      (void)cudaStreamDestroy(hist_stream);
    }
    if (host_hist_pinned) {
      (void)cudaFreeHost(host_hist_pinned);
      host_hist_pinned = nullptr;
    }
    for (cudaEvent_t ev : tail_step_events) {
      if (ev) (void)cudaEventDestroy(ev);
    }
    for (cudaEvent_t ev : tail_wb_events) {
      if (ev) (void)cudaEventDestroy(ev);
    }
    for (int i = 0; i < 2; ++i) {
      if (tail_pace_ev[i]) (void)cudaEventDestroy(tail_pace_ev[i]);
      if (tail_pace_start_ev[i]) (void)cudaEventDestroy(tail_pace_start_ev[i]);
    }
  }
};

void hold_pageable_stage(flyx_bmodel* m, PagedWeightsState& st, size_t bytes);

// Cross-TU internal helpers implemented in sibling TUs:
// cold_cpu_experts.cpp
// What the CPU can run of expert layer `li`'s cold experts, by shape, dtype and activation alone (no worker, scratch
// or measurement): the one rule the pool's layer slots, cold_layer_caps (ABI 112) and set_resource_plan's check all
// read.  gate_up: the CPU computes their gate|up; whole: also the activation and down; why: the first condition that
// failed.  Where the layer can, adds what its scratch needs to *scratch, *max_K and *max_N (each optional).
struct ColdCpuLayerFit {
  bool gate_up = false;
  bool whole = false;
  const char* why = "";
};

void sync_hybrid_planes(PagedWeightsState& st, const ObjectTable& tbl);
ColdCpuLayerFit cold_cpu_projection_fit(const flyx_bmodel* m, const MoeBlock& moe, const PagedGroupLayout& lo,
                                        HybridScratchShape* scratch, int* max_K, int* max_N);
bool ensure_paged_hybrid_pool(flyx_bmodel* m, PagedWeightsState& st, std::string* why = nullptr);

// gather_probe.cpp
void measure_paged_gather(flyx_bmodel* m, PagedWeightsState& st,
                          const std::unordered_map<int, uint8_t*>* high_zone_dev_ptrs = nullptr);
void update_paged_gather_flags(flyx_bmodel* m, PagedWeightsState& st, bool* any_ptr_changed);

// weight_pack.cpp
void materialize_from_disk(flyx_bmodel* m, PagedWeightsState& st);

}  // namespace flyx::cuda::paged
