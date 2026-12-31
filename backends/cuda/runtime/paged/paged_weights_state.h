// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Internal state and shared helpers for the paged weight subsystem (split out of bind_weights.cpp).
// Included only by backends/cuda/runtime/paged/*.cpp and the tests — never from backend.h or external headers.
#pragma once

#include "backends/cuda/runtime/paged/bind_weights.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/dense_cpu_mlp_runtime.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/pool_buf.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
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

inline constexpr size_t align_up_256(size_t n) noexcept { return (n + 255u) & ~size_t(255u); }
inline void free_device_ptr(void* p) noexcept {
  if (p) (void)cudaFree(p);
}

// Growable page-locked uint32_t host buffer (route histogram D2H staging for gather/router-hits and profile).
struct PinnedU32Buf {
  uint32_t* data = nullptr;
  size_t cap = 0;

  PinnedU32Buf() = default;
  PinnedU32Buf(const PinnedU32Buf&) = delete;
  PinnedU32Buf& operator=(const PinnedU32Buf&) = delete;
  ~PinnedU32Buf() noexcept { reset(); }

  void reset() noexcept {
    if (data) {
      (void)cudaFreeHost(data);
      data = nullptr;
    }
    cap = 0;
  }

  bool ensure(size_t count) noexcept;
};

struct DenseObject {
  int tid = -1;
  ObjectClass kind = ObjectClass::dense_weights;
  int layer_index = -1;              // physical layer index for dense_weights (-1 for embed/head)
  std::vector<int> weight_layers;    // all indices in weight_layers() sharing this physical layer
  std::vector<int> blocks;
  std::vector<PagedFixup> fixups;
  size_t packed_bytes = 0;
  size_t slab_bytes = 0;
  uint8_t* baseline_base = nullptr;  // fixed-VA / host_read baseline set by bind_paged_weights
  uint8_t* last_bound_base = nullptr;
  // A layer whose MLP the CPU can compute (dense_mlp_cpu_fit): bytes [cpu_lo, cpu_hi) of the packed object hold that
  // MLP's gate|up and down blocks and nothing else a pointer reaches, a whole number of 256-byte strides (note_cpu_mlp;
  // cpu_hi 0: none).  cpu_split: a decode round's ring copies the rest alone, [cpu_hi, packed_bytes) right after
  // [0, cpu_lo), and binds those blocks to the host copy the CPU reads them from.
  size_t cpu_lo = 0, cpu_hi = 0;
  bool cpu_split = false;
  bool last_bound_split = false;
  // The object's first blocks (a layer's attention), whose weights are its first bytes and no other block's: a decode
  // round reads them, then the rest (its MLP), so the ring copies the two apart (0: one piece).  Never past cpu_lo.
  size_t lead_blocks = 0;
  size_t lead_bytes = 0;
  int lead_slot_of(int block) const {
    const auto at = std::find(blocks.begin(), blocks.end(), block);
    return size_t(at - blocks.begin()) < lead_blocks ? 0 : 1;
  }
  // As the bound decode plan's ring carries it: ring_bytes() of it, the first ring_lead in slot 0, the others in slot
  // 1.  An object of one piece lies whole in the slot that the object before it does not end in (take_slots: `last`
  // that one's slot; returns the one this ends in).
  size_t ring_lead = 0;
  size_t ring_bytes() const { return packed_bytes - (cpu_split ? cpu_hi - cpu_lo : 0); }
  size_t part_bytes(int slot) const { return slot == 0 ? ring_lead : ring_bytes() - ring_lead; }
  int slot_of(int block) const { return lead_blocks > 0 ? lead_slot_of(block) : ring_lead > 0 ? 0 : 1; }
  int take_slots(int last) {
    ring_lead = lead_blocks > 0 ? lead_bytes : last == 1 ? ring_bytes() : 0;
    return part_bytes(1) > 0 ? 1 : 0;
  }
  bool currently_resident = false;
  bool currently_cpu_mlp = false;
  bool test_gpu_accessible = false;  // used only by synthetic from_test fixtures
  bool dflash2_codebooks = false;    // DFlash2's selector codebooks (blocks: its DFlash2 block), whose bind tells
                                     // the block where they are (DFlashBlock::sel_host)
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
  std::vector<int> weight_layers;  // all visit indices in weight_layers() sharing this physical layer
  std::vector<int> moe_blocks;     // all MoeBlock indices sharing this physical layer
  int n_experts = 0;
  int top_k = 0;
  int group_experts = 0;
  bool biased = false;
  PagedGroupLayout layout;
  std::vector<ExpertGroupEntry> groups;
  const uint8_t** dev_bases = nullptr;   // device [n_groups]
  const uint8_t** dev_hosts = nullptr;   // device [n_groups]
  uint8_t* dev_resident = nullptr;       // device [n_experts]
  uint8_t* dev_cpu_ok = nullptr;         // device [n_experts] 0/1: off-GPU & CPU-readable pinned host slab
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
        baseline_bases(std::move(o.baseline_bases)),
        last_bases(std::move(o.last_bases)),
        last_hosts(std::move(o.last_hosts)),
        last_resident(std::move(o.last_resident)),
        last_cpu_ok(std::move(o.last_cpu_ok)),
        route_histogram(std::exchange(o.route_histogram, nullptr)),
        prior_scores(std::move(o.prior_scores)),
        resident_experts(o.resident_experts) {}
  ~ExpertLayer() {
    for (void* p : {static_cast<void*>(dev_bases), static_cast<void*>(dev_hosts), static_cast<void*>(dev_resident),
                    static_cast<void*>(dev_cpu_ok)}) {
      free_device_ptr(p);
    }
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
  size_t pool_offset = ObjectRecord::kNoPoolOffset;  // its slot in the shared phase pool
  const uint8_t* host_src = nullptr;
  bool gpu_accessible = false;
  bool low_zone = false;  // true: overlaps a prefill arena slot released after ready_after_step (needs step event wait)
  bool is_expert = false;
};

// One copy between pinned host and device memory on `stream`: a lane's inside TransferLanes' work, or the caller's.
void copy_on_stream(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream);

// Enqueue on `stream`: a lane's, inside TransferLanes::issue's work (they never call the lanes themselves).
void copy_resident_bytes(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes, bool host_gpu_accessible,
                         HostTransferEngine& xfer, cudaStream_t stream);
void copy_resident_object(PagedRuntime& rt, int tid, const uint8_t* host_src, size_t bytes, bool host_gpu_accessible,
                          cudaStream_t stream);

struct DrafterPartSpec {
  std::vector<int> blocks;
  // True for the decode-only sparse selector codebook part (sel_pred + sel_succ) split off FLYX_BLOCK_DFLASH2.
  bool dflash2_codebooks = false;
};

int mtp_part_block(const flyx_bmodel* m);
std::vector<DrafterPartSpec> drafter_part_blocks(const flyx_bmodel* m);
int paged_sign_head_drafter_part(const flyx_bmodel* m, const std::vector<DrafterPartSpec>& part_blocks);

struct PagedSignHeadPlan {
  std::vector<int> head_ids;
  bool dspark_markov = false;
};

PagedSignHeadPlan plan_paged_sign_heads(const flyx_bmodel* m);
std::pair<size_t, size_t> sign_head_plane_bytes(int N, int K);
size_t advance_paged_sign_head_tail(const flyx_bmodel* m, size_t base_cursor, const PagedSignHeadPlan& plan);

// Whether a drafter block reads embedding block `embed` (its `embed` names it), and whether in its prefill context too
// (mtp_context and eagle4_context gather its rows; the others read it in draft rounds only).
struct EmbedDrafterReaders {
  bool rounds = false, context = false;
};

EmbedDrafterReaders embed_drafter_readers(const flyx_bmodel* m, int embed);

// Whether a drafter's prefill context reads the target's head (its norm): kv_shared_mtp_context, and mtp_context of an
// MTP layer that has the target's head and no HC streams.  The manifest's drafter_context step uses the head's
// weights then (DrafterWeightPart::context_reads_target_head), so the plan may hold them anywhere for it.
bool drafter_context_reads_head(const flyx_bmodel* m);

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
  PinnedU32Buf pinned;
  bool failed = false;  // a read failed: no more recording for this model, its requests untouched
};

// The decode dense ring (decode_dense_ring.cpp): the device room of one layer, in two slots, which the decode rounds
// copy the streamed dense objects through, and the layers whose MLP the CPU computes without that MLP.  Slot 0 takes
// their leads (DenseObject::lead_bytes), slot 1 what follows them, each as soon as its last reader is done.  The slots
// are the span of the shared phase pool the bound decode plan names (its stream arena: PagedRuntime::decode_ring_span),
// so no publish maps or unmaps them: a prompt's arena takes the same granules while no decode plan is bound.  The
// copies are the paged runtime's TransferEngine's: restores on its background lane (pinned sources chunked on the tail
// stream, pageable ones staged through the host on the lane's thread), after the compute-stream marks
// (PassMark::kDecodeRing) of the slot's last reader and of the last round's end.
struct DecodeDenseRing {
  static constexpr size_t kSlotAlign = 256;
  // A part of an object, as a slot holds it.
  struct Part {
    int obj = -1;  // dense_objs index (-1: none, a node the ring has nothing to do with)
    int slot = 0;
    friend bool operator==(const Part&, const Part&) = default;
  };
  std::vector<size_t> objs;             // dense_objs indices the bound decode plan streams, and the CPU layers' rests
  std::unordered_set<size_t> member;
  size_t slot_bytes[2] = {0, 0};        // the largest part each slot takes, in kSlotAlign strides
  uint8_t* base = nullptr;              // the plan's span (null: the bound plan has no ring)
  // Where an object of the ring is bound for as long as the plan is: its lead ends where slot 1 begins.
  uint8_t* base_of(const DenseObject& obj) const { return base + slot_bytes[0] - obj.ring_lead; }
  // The span was bound by this publish: its first copy follows what the publish issued on the copy lanes over it (a
  // promotion, an eviction's read, the switch's scratch copies).
  bool fresh[2] = {false, false};
  // The last round's end was marked (sequences' rounds run on their own streams: a round's copies follow it).
  bool round_marked = false;
  uint64_t queued[2] = {0, 0};          // the copy into each slot the compute stream does not follow yet (its lane id)
  // The round in flight: the parts its nodes read, in their order; the next one to read; what each slot holds or is
  // being filled with (its place in the order); the part being read (its slot -1: none).
  std::vector<Part> order;
  size_t next = 0;
  size_t held[2] = {0, 0};
  Part reading;
  bool in_round = false;
  uint64_t copies = 0;
  uint64_t copied_bytes = 0;
  uint64_t pageable_copies = 0;
  // The pool owns the slots: a teardown the ring was not quiesced for waits for the lane's copies into them.
  void destroy() noexcept {
    if (base) (void)cudaDeviceSynchronize();
    base = nullptr;
    round_marked = false;
    queued[0] = queued[1] = 0;
  }
};

struct PagedWeightsState {
  bool migrated = false;
  bool from_test = false;
  int device = 0;
  size_t host_granule = 0;
  // No copy stream of its own: every load, bind and table copy goes through the paged runtime's TransferLanes (set by
  // materialize_from_disk and the test install; the runtime outlives this state).  ~PagedWeightsState drains them
  // before the tables they write go.
  TransferLanes* copy_lanes = nullptr;
  std::vector<DenseObject> dense_objs;
  std::vector<ExpertLayer> expert_layers;
  std::unordered_map<int, size_t> block_to_dense;     // block index -> dense_objs index
  std::unordered_map<int, size_t> phys_to_dense;      // physical layer -> dense_objs index
  std::unordered_map<int, size_t> phys_to_expert;     // physical layer -> expert_layers index
  // The drafter's own routed layer (an MTP's experts, SkeletonData::drafter_expert_layer): its drafter's round reads
  // it, no layer step does (-1: none paged).
  int drafter_expert_layer = -1;
  int embed_obj_idx = -1;
  int head_obj_idx = -1;
  // Tied heads and drafters also read the embedding outside its own step. Check residency for each reader.
  bool embed_kept = false;
  int embed_block = -1;
  int embed_tied_heads = 0;
  EmbedDrafterReaders embed_drafters;
  bool head_read_by_context = false;  // drafter_context_reads_head: the head is read outside its own step too
  std::vector<int> drafter_obj_idx;  // dense_objs index of each migrated drafter_weights part
  std::unordered_map<int, size_t> resident_populated; // table id -> logical_bytes already populated in VRAM (M4)
  // Serializes in-place m->blocks / dense_ring pointer mutations between dry segmented capture (seq_size ->
  // count_round_graphs -> DecodeDenseCaptureBindGuard) and live decode rounds (DecodeDenseRoundGuard / capture).
  // Lock order: leaf after residency_mu (shared), graph_mu, prefill_mu, and expert_cache.mu.
  std::mutex dense_ring_mu;
  // Last committed decode (phase 1) baseline pointer signature: avoids bumping m->opened_epoch (and re-capturing
  // identical decode CUDA graphs) when bouncing decode -> prefill -> identical decode across requests.
  bool has_decode_sig = false;
  bool initial_high_zone_populated = false;
  std::vector<uint8_t*> last_decode_dense_bases;
  std::vector<uint8_t> last_decode_dense_cpu;
  std::vector<const uint8_t*> last_decode_expert_bases;
  std::vector<uint8_t> last_decode_expert_gather;
  uint8_t* last_decode_ring_base = nullptr;
  std::array<size_t, 2> last_decode_ring_slots{};
  std::vector<std::pair<size_t, uint8_t>> last_decode_ring_objs;  // {dense_objs idx, cpu_split}
  bool paged_gather_measured = false;
  PagedGatherRates fused_gather;
  // Cap on multi-row gather scratch rows chosen once by update_paged_gather_flags so post-publish scratch never OOMs
  // (0 = not yet sized, -1 = insufficient post-publish VRAM for multi-row gather, >= 2 = row cap).
  int multi_gather_max_rows = 0;
  // The separately stored gate/up layers' rates (paged_gather.h); fused_gather holds gate|up's.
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
  DecodeDenseRing dense_ring;
  std::unique_ptr<DenseCpuMlpRuntime> dense_cpu_mlp;
  ExpertCacheState expert_cache;
  size_t last_retier_moves = 0;
  size_t last_retier_bytes = 0;
  double last_retier_ms = 0.0;

  // Tail-of-pass async decode-resident weight preload state.
  std::vector<TailPreloadItem> tail_schedule;
  size_t tail_cursor = 0;
  size_t tail_scheduled_bytes = 0;
  size_t tail_headroom_bytes = 0;
  size_t tail_preloaded_bytes = 0;
  // The engine whose background lane runs this state's restores (PagedRuntime's): ~PagedWeightsState cancels them,
  // and waits for the copies they issued, before the memory they touch goes.
  TransferEngine* tail_engine = nullptr;
  flyx_bmodel* owner_model = nullptr;
  HybridPool* workers() const { return owner_model ? owner_model->cpu_workers() : nullptr; }
  // prepare_cpu_cold_experts started the workers before load_plan: the next bind registers the host slabs load_plan
  // left them to read.
  bool hybrid_planes_pending = false;
  PagedProfileRecorder profile;
  // The steps whose compute (write-backs) a scheduled restore follows: pass_hooks records those marks
  // (CudaTransferBackend::mark) for the background lane.
  std::vector<uint8_t> tail_step_needs_event;
  std::vector<uint8_t> tail_wb_needs_event;
  uint64_t tail_seq = 0;  // TransferTicket::seq of the jobs queued
  cudaStream_t hist_stream = nullptr;
  PinnedU32Buf host_hist_pinned;
  std::vector<size_t> hist_offsets;
  std::vector<uint8_t> hist_valid;
  bool hist_cached_for_gather = false;

  ~PagedWeightsState() {
    if (tail_engine) tail_engine->background().cancel_and_sync();
    if (copy_lanes) {
      try {
        copy_lanes->sync_all();
      } catch (...) {
        (void)cudaGetLastError();
      }
    }
    if (auto* pool = workers()) {
      pool->quiesce();
      pool->clear_planes();
      if (owner_model->cpu_execution) owner_model->cpu_execution->stop();
    }
    dense_cpu_mlp.reset();
    dense_ring.destroy();
    pageable_decode_vmm.release();
    free_device_ptr(pageable_decode_raw);
    pageable_decode_raw = nullptr;
    pageable_decode_buf = nullptr;
    pageable_decode_buf_bytes = 0;
    if (hist_stream) {
      (void)cudaStreamSynchronize(hist_stream);
      (void)cudaStreamDestroy(hist_stream);
    }
    host_hist_pinned.reset();
  }
};

struct WeightHostRef {
  const uint8_t* ptr = nullptr;
  bool gpu_accessible = false;
};

inline uint8_t* dense_host_ptr(const ObjectRecord& rec, bool from_test) {
  return (from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr;
}

inline bool dense_gpu_accessible(const DenseObject& obj, const ObjectRecord& rec, bool from_test) {
  return from_test ? obj.test_gpu_accessible : rec.is_host_gpu_accessible();
}

inline void refresh_expert_group_host(ExpertGroupEntry& ge, const ObjectRecord& rec, bool from_test) {
  ge.host_ptr = dense_host_ptr(rec, from_test);
  ge.gpu_accessible = rec.is_host_gpu_accessible();
}

// Rebinds `obj`'s fixups to `base` (or, with non-null `split_host`, to a decode-ring slot carrying [0, cpu_lo) then
// [cpu_hi, packed_bytes) while the CPU-MLP weights in [cpu_lo, cpu_hi) stay on `split_host`). Returns true iff the
// bound address or split mode changed.
inline bool bind_dense_object(DenseObject& obj, uint8_t* base, uint8_t* split_host = nullptr) {
  const bool split = split_host != nullptr;
  if (obj.last_bound_base == base && obj.last_bound_split == split) return false;
  const size_t gap = obj.cpu_hi - obj.cpu_lo;
  for (const auto& fix : obj.fixups) {
    if (!split || fix.offset < obj.cpu_lo) fix.set(base + fix.offset);
    else if (fix.offset >= obj.cpu_hi) fix.set(base + (fix.offset - gap));
    else fix.set(split_host + fix.offset);
  }
  obj.last_bound_base = base;
  obj.last_bound_split = split;
  return true;
}

std::unordered_map<int, WeightHostRef> build_weight_host_map(const PagedWeightsState& st, const ObjectTable& tbl);

// Orders `stream` behind any pending eviction reading `pool_offset`..`pool_offset + bytes` (when pool-resident) or
// touching `tid` (synchronously on the host when the subsequent copy reads host memory from the CPU).
void wait_evictions_before_copy(PagedRuntime& rt, cudaStream_t stream, int tid, size_t pool_offset, size_t bytes,
                                bool host_gpu_accessible);

template <typename T>
void upload_h2d_vec(TransferLanes& lanes, T* dev_dst, const std::vector<T>& src) {
  (void)lanes.h2d([&](cudaStream_t s) {
    copy_on_stream(dev_dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, s);
  });
}

template <typename T>
bool upload_table_if_changed(TransferLanes& lanes, T* dev_dst, std::vector<T>& cached, std::vector<T>&& next) {
  if (!dev_dst || next == cached) return false;
  upload_h2d_vec(lanes, dev_dst, next);
  cached = std::move(next);
  return true;
}

bool upload_layer_dev_hosts(TransferLanes& lanes, ExpertLayer& el);

inline void clear_tail_stats(PagedWeightsState& st) noexcept {
  st.tail_preloaded_bytes = 0;
  st.tail_scheduled_bytes = 0;
  st.tail_headroom_bytes = 0;
}

void hold_pageable_stage(flyx_bmodel* m, PagedWeightsState& st, size_t bytes);
// decode_dense_ring.cpp: the objects the bound decode plan's ring carries, bound to the plan's span (bind), and the
// ring quiesced before any publish (release_pageable_stage): no copy into its slots in flight, no round reading them.
void plan_decode_dense_ring(flyx_bmodel* m, PagedWeightsState& st);
void quiesce_decode_dense_ring(flyx_bmodel* m, PagedWeightsState& st);
// The bytes of a packed dense object (at `base`, its blocks bound there) that hold the MLP the CPU can compute
// (DenseObject::cpu_lo, cpu_hi): the object's packing, whichever path a plan gives it.
void note_cpu_mlp(const flyx_bmodel* m, DenseObject& obj, const uint8_t* base);
// The lead of `obj` (DenseObject::lead_bytes): the cut between two of its blocks that leaves the smaller larger part,
// among those no block's weights straddle.  `first`: where each block's weights begin, `fixups` how many addresses the
// blocks before it hold.
struct BlockStart {
  size_t offset = 0, fixups = 0;
};
void note_ring_lead(DenseObject& obj, const std::vector<BlockStart>& first);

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
// Whether the CPU can compute, whole and to the GPU's bits, part of the experts a round's cache plan misses in such a
// layer (ExpertCacheSplit): latent experts with no gate, MXFP4 on 8-bit inputs.  Independent of cold_cpu_projection_fit:
// these layers' cold experts stay the GPU's in every plan.  Adds what they need of the scratch as that does.
bool cache_split_fit(const MoeBlock& moe, const PagedGroupLayout& lo, HybridScratchShape* scratch, int* max_K,
                     int* max_N);
// Whether the options allow that split (automatic or explicit hybrid, with copies beside the rounds),
// and whether layer `li`'s rounds then make it: never the drafter's own layer.
bool cache_split_asked(const flyx_bmodel* m);
bool layer_splits_misses(const flyx_bmodel* m, const PagedWeightsState& st, size_t li);
bool ensure_paged_hybrid_pool(flyx_bmodel* m, PagedWeightsState& st, std::string* why = nullptr);

// weight_bind.cpp
// Every expert layer's route counters into host_hist_pinned (hist_offsets), once the rounds and passes that count are
// done.  False on an error, the counters as they were.
bool fetch_route_histograms(PagedWeightsState& st);

// gather_probe.cpp
void measure_paged_gather(flyx_bmodel* m, PagedWeightsState& st,
                          const std::unordered_map<int, uint8_t*>* high_zone_dev_ptrs = nullptr);
void update_paged_gather_flags(flyx_bmodel* m, PagedWeightsState& st, bool* any_ptr_changed);

// weight_pack.cpp
void materialize_from_disk(flyx_bmodel* m, PagedWeightsState& st);

}  // namespace flyx::cuda::paged
