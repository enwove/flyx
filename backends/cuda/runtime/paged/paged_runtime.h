// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-model paged runtime: owns the VRAM and pinned-host PagePools, fixed-VA ObjectTable, active walk StepLists, and
// StepExecutor. Receives flat ABI 100 resource plans from core and makes zero placement decisions of its own.
#pragma once

#include "backends/cuda/runtime/paged/host_transfer_engine.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/pageable_pool.h"
#include "backends/cuda/runtime/paged/shared_pool_allocator.h"
#include "backends/cuda/runtime/paged/step_executor.h"
#include "flyx/backend_abi.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct flyx_seq;

namespace flyx::cuda::paged {

constexpr uint32_t object_class_bit(ObjectClass c) { return 1u << uint32_t(c); }
constexpr uint32_t kAllObjectClasses = (1u << (kMaxObjectClass + 1)) - 1u;

class PagedRuntime {
 public:
  explicit PagedRuntime(int device = -1, uint32_t active_classes_mask = kAllObjectClasses,
                        PagePool::BytesCallback on_dev_bytes = {}, PagePool::BytesCallback on_host_bytes = {},
                        bool register_audit = true, PageablePool::BytesCallback on_pageable_bytes = {});
  PagedRuntime(const PagedRuntime&) = delete;
  PagedRuntime& operator=(const PagedRuntime&) = delete;
  ~PagedRuntime();

  // Load or update the resource object table and step lists from ABI 100 flat structs.
  // Existing objects keep their fixed VA ranges; oversize objects or workspace throw std::out_of_range.
  // Refuses to replace lists while StepExecutor::in_pass() is true. Resident pins are acquired (and size deltas
  // grown) before the lists commit, so a pin failure leaves the previous plan live (M-7); dropped pins and shrink
  // deltas are retired right after the commit. When `preserve_resident_kv` is true, any resident persistent
  // kv_exact / recurrent_state object being retired is saved to pinned host backing before its fixed VA is unmapped.
  void load_plan(const flyx_resource_plan* plan, bool preserve_resident_kv = false,
                 size_t phase0_pool_ceiling = std::numeric_limits<size_t>::max(),
                 size_t live_pinned_ceiling = std::numeric_limits<size_t>::max());

  // ABI 120: populate plan->out_object_host_pageable (0 = pinned, 1 = pageable, 2 = no host backing) from the live
  // ObjectTable state. No-op when plan or out_object_host_pageable is null.
  void fill_live_host_pageable(const flyx_resource_plan* plan) const;

  // Resident contents are the class wiring's to load (this runtime only maps/pins). After a successful load_plan
  // these expose where a pin lives and how large it is, and load_resident_contents fills it from a host buffer.
  bool is_resident_object(int tid) const;
  bool is_host_read_object(int tid) const { return host_read_tids_.count(tid) != 0; }
  uint64_t kv_draft_epoch(int tid) const {
    const auto it = kv_draft_epoch_.find(tid);
    return it != kv_draft_epoch_.end() ? it->second : 0;
  }
  size_t resident_bytes_for_object(int tid) const;  // pinned bytes for tid (0 when not resident)
  const uint8_t* resident_device_ptr(int tid) const;  // fixed VA or shared-pool ptr (nullptr when not resident)
  void load_resident_contents(int tid, const uint8_t* host_src, size_t bytes, cudaStream_t stream);
  // Objects marked resident in the phase-2 load plan stay resident across every plan in the session (no host copy).
  bool is_session_resident_object(int tid) const;
  void pin_resident_object(int tid, size_t bytes);
  void unpin_resident_object(int tid);
  // Demand-paging helpers for fixed-VA persistent objects (kv_exact, kv_draft, recurrent_state):
  // - grow_resident_span: maps any unmapped granules covering [offset, offset + bytes) into an already-resident
  //   fixed-VA object (no-op fast path when already mapped; returns true if any granules were mapped).
  // - trim_resident_object_spans: after the caller has drained all GPU streams touching `tid`, releases every
  //   mapped granule of `tid` outside `keep_spans` (returns true if any granules were unmapped).
  bool grow_resident_span(int tid, size_t offset, size_t bytes);
  bool trim_resident_object_spans(int tid, const std::vector<std::pair<size_t, size_t>>& keep_spans);

  // First pack into the shared phase pool. A phase-2 plan's resident single_copy expert_group (release_source_on_move)
  // that has no bytes anywhere yet (no host backing, no fixed-VA pages, no pool slot) is a first-pack candidate, not
  // session-resident: the weight binding decides it. A group it packs from the file (expert_pack=publish) is placed by
  // place_first_pack_in_pool: 256-byte slots of the shared phase pool (the streaming arena's VA, granule-mapped), a
  // resident hold with no fixed VA, its only copy, which later executable plans keep, move (D2D) or write back to
  // host like any other single_copy weight. Any other candidate (its layer not deferred) is adopted as session-resident,
  // the fixed-VA path it always had; so is any candidate still open when an executable or phase-4 plan publishes.
  bool is_first_pack_candidate(int tid) const { return first_pack_candidates_.count(tid) != 0; }
  void adopt_first_pack_candidate(int tid);
  void adopt_first_pack_candidates();
  // Places every (tid, bytes) of `items` (all candidates) in fresh 256-byte slots of the shared phase pool above every
  // slot bound now, maps the granules they need, binds them and holds them resident. Contents are the caller's to write
  // and then mark (mark_runtime_populated). Throws before binding anything when a candidate is missing or the pool
  // cannot be mapped.
  void place_first_pack_in_pool(const std::vector<std::pair<int, size_t>>& items);
  // A group place_first_pack_in_pool placed (whatever its residency now): never session-resident at a later phase 2.
  bool is_first_pack_pool_object(int tid) const { return first_pack_pool_tids_.count(tid) != 0; }

  // --- M2: Symmetric single-copy move primitives & deadlock-free full-duplex PhaseTransitionExecutor ---
  // Move a resident/mapped device object back to host (`dst_tier` = pinned or pageable), syncing D2H before
  // releasing device backing and marking the object host-valid. Refuses if StepExecutor::in_pass().
  void move_device_to_host(int tid, HostTier dst_tier, cudaStream_t d2h_stream = nullptr,
                           uint8_t* bounce_pinned = nullptr, size_t bounce_bytes = 0);

  // Move a host-backed object into device residency (fixed VA when target_pool_offset == kNoPoolOffset, else shared
  // phase pool). When `release_host` is true (single_copy policy), synchronizes H2D and immediately returns host
  // granules back to host_pool_ / pageable_pool_. Refuses if StepExecutor::in_pass().
  void move_host_to_device(int tid, bool release_host, cudaStream_t h2d_stream = nullptr,
                           uint8_t* bounce_pinned = nullptr, size_t bounce_bytes = 0,
                           size_t target_pool_offset = ObjectRecord::kNoPoolOffset);

  struct SeesawD2hMove {
    int tid = -1;
    HostTier dst_tier = HostTier::pinned;
  };
  struct SeesawH2dMove {
    int tid = -1;
    bool release_host = true;
    size_t pool_offset = ObjectRecord::kNoPoolOffset;
  };
  struct SeesawRetierMove {
    int tid = -1;
    HostTier dst_tier = HostTier::pinned;
  };
  struct SeesawTransitionSpec {
    std::vector<int> q_shrink;
    std::vector<SeesawD2hMove> q_d2h;
    std::vector<SeesawH2dMove> q_h2d;
    std::vector<SeesawRetierMove> q_retier;
    size_t bounce_bytes_override = 0;  // 0 = reuse idle stage_buf_ or 64 MiB pinned bounce
  };
  struct SeesawTransitionStats {
    size_t h2d_moves = 0;
    size_t d2h_moves = 0;
    size_t retier_moves = 0;
    size_t bounce_breaks = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    double wall_ms = 0.0;
  };
  // Three-step deadlock-free phase transition executor:
  //   1) Q_shrink (zero-copy discards),
  //   2) full-duplex paired Q_d2h (d2h_stream_) + Q_h2d (h2d_stream_) with O(1) bounce deadlock breaker,
  //   3) Q_retier (pinned->pageable first, then pageable->pinned).
  SeesawTransitionStats execute_seesaw_transition(const SeesawTransitionSpec& spec);

  cudaStream_t d2h_stream() const { return d2h_stream_; }

  // Shared pre-mapped phase pool (prefill <-> decode zero-VMM transitions): phase-switching resident objects live
  // inside ObjectTable::stream_arena_va_ sized to max(prefill_pool_end, decode_pool_end). Decode-resident weights
  // placed at offset >= prefill_pool_end survive prefill untouched and need zero re-copy on warm requests.
  using PoolSlot = SharedPoolSlot;
  bool has_shared_phase_pool() const { return shared_phase_pool_enabled_; }
  bool is_pool_resident_object(int tid) const;
  bool is_pool_contents_valid(int tid, size_t bytes) const;
  void mark_pool_contents_valid(int tid, size_t offset, size_t bytes);
  bool is_runtime_populated(int tid, size_t bytes) const;
  void mark_runtime_populated(int tid, size_t bytes);
  void clear_runtime_populated(int tid);
  std::vector<PoolSlot> high_zone_decode_pool_weights() const;
  std::vector<PoolSlot> decode_pool_weights() const;
  uint8_t* decode_pool_ptr(int tid) const;
  size_t shared_pool_prefill_end_bytes() const { return prefill_pool_end_bytes_; }
  size_t shared_pool_prefill_arena_end_bytes() const { return prefill_arena_end_bytes_; }
  size_t shared_pool_decode_end_bytes() const { return decode_pool_end_bytes_; }

  // Reserve (or verify) the single fixed-VA step workspace object of at least `va_bytes`.
  int ensure_workspace_va(size_t va_bytes);

  // Prewarm and optionally cap device, pinned-host, and pageable-host pools for active classes.
  void prewarm_pools(size_t dev_bytes, size_t host_bytes, size_t dev_cap = std::numeric_limits<size_t>::max(),
                     size_t host_cap = std::numeric_limits<size_t>::max(), VmmStats* stats = nullptr,
                     size_t pageable_cap = std::numeric_limits<size_t>::max());

  // Lookup an object's table id by its stable model key (-1 if absent).
  int find_object_by_key(uint64_t key) const;

  const flyx_res_vmm_cost& vmm_cost() const { return vmm_cost_; }
  uint32_t active_classes_mask() const { return active_classes_mask_; }
  void set_active_classes_mask(uint32_t mask) { active_classes_mask_ = mask; }

  bool has_plan() const { return has_plan_; }
  uint32_t plan_phase() const { return plan_phase_; }
  // Advances whenever a range kernels may address can lose its backing or change its home (a plan published or cleared,
  // a resident pin dropped, a move between tiers, direct holds given back): a check of a sequence's planes made at one
  // value holds while it stays (bind_kv.h paged_round_backed).  Never 0.
  uint64_t backing_epoch() const { return backing_epoch_.load(std::memory_order_acquire); }
  int plan_pull_ahead() const { return pull_ahead_; }
  // Whole-object ranges (object, 0, logical bytes) pinned as resident at load_plan; the executor never releases them.
  const std::vector<StepPiece>& resident_pieces() const { return resident_holds_; }
  // Weight objects pinned as resident in the last committed decode (phase 1) plan; used to preload
  // decode-resident weights asynchronously during the tail of subsequent prefill passes within VRAM headroom.
  const std::vector<StepPiece>& last_decode_resident_holds() const { return last_decode_resident_holds_; }
  int workspace_object() const { return workspace_id_; }
  size_t workspace_va_bytes() const { return workspace_va_bytes_; }
  size_t stream_arena_mapped_bytes() const { return table_.stream_arena_mapped_bytes(); }
  size_t stream_arena_live_bytes() const { return table_.stream_arena_live_bytes(); }
  struct LoadDiag {
    double layout_ms = 0.0;
    double retire_d2h_ms = 0.0;
    double reloc_d2h_ms = 0.0;
    double stepc_h2d_ms = 0.0;
    double retier_ms = 0.0;
    double scratch_wb_ms = 0.0;
    size_t retire_count = 0;
    size_t reloc_count = 0;
    size_t stepc_count = 0;
    uint64_t reloc_bytes = 0;
    uint64_t stepc_bytes = 0;
  };
  const LoadDiag& last_load_diag() const { return last_load_diag_; }
  const VmmStats& load_vmm_stats() const { return load_vmm_stats_; }
  void reset_load_vmm_stats() { load_vmm_stats_ = {}; }
  uint64_t plan_peak_bytes() const { return peak_bytes_; }
  size_t simulated_peak_dev_bytes() const { return simulated_peak_dev_bytes_; }
  size_t reserved_host_pool_bytes() const { return reserved_host_pool_bytes_; }
  int plan_rows() const { return plan_rows_; }
  int plan_sub_rows() const { return plan_sub_rows_; }
  int plan_order() const { return plan_order_; }
  bool workspace_in_arena() const { return workspace_in_arena_; }
  bool owns_prefill_workspace_in_arena(int rows, int sub_rows) const {
    if (!has_plan_ || plan_phase_ != 0u || !workspace_in_arena_ || rows != plan_rows_) return false;
    const int eff_sub = (sub_rows > 0 && sub_rows < rows) ? sub_rows : rows;
    const int plan_eff_sub = (plan_sub_rows_ > 0 && plan_sub_rows_ < plan_rows_) ? plan_sub_rows_ : plan_rows_;
    return eff_sub == plan_eff_sub;
  }

  PagePool& device_pool() { return dev_pool_; }
  const PagePool& device_pool() const { return dev_pool_; }
  PagePool& host_pool() { return host_pool_; }
  const PagePool& host_pool() const { return host_pool_; }
  PageablePool& pageable_pool() { return pageable_pool_; }
  const PageablePool& pageable_pool() const { return pageable_pool_; }
  // Each live session owns one set of fixed VAs. Retired sets can be reused only after stream drain.
  void attach_session(uint64_t id);
  void detach_session(uint64_t id);
  int session_object(uint64_t id, int template_tid) const;
  uint64_t active_session() const { return active_session_; }
  void other_session_bytes(uint64_t id, uint64_t& device, uint64_t& pinned, uint64_t& pageable) const;

  ObjectTable& objects() { return table_; }
  const ObjectTable& objects() const { return table_; }
  HostTransferEngine& transfer_engine() { return transfer_engine_; }
  const HostTransferEngine& transfer_engine() const { return transfer_engine_; }
  StepExecutor& executor() { return executor_; }
  const StepExecutor& executor() const { return executor_; }
  const StepLists& lists() const { return lists_; }

  // Direct-mapped K/V ranges (bind_kv.h): whole-cache ranges a sequence without a matching published
  // plan (load calibration) runs on. Held until the next load_plan, which releases them before any
  // other plan mutation. ensure grows an object's held range to `bytes` (zeroing it on first acquire
  // when `zero`); returns the held end.
  size_t ensure_direct_range(int tid, size_t bytes, cudaStream_t stream, bool zero);
  size_t ensure_direct_span(int tid, size_t offset, size_t bytes, cudaStream_t stream, bool zero);
  void release_direct_kv_holds();
  bool has_direct_kv_holds() const { return !direct_holds_.empty(); }
  const flyx_seq* direct_seq() const { return direct_seq_; }
  void set_direct_seq(const flyx_seq* s) { direct_seq_ = s; }

 private:
  void probe_vmm_cost();
  void note_backing_change() noexcept { backing_epoch_.fetch_add(1, std::memory_order_acq_rel); }
  void ensure_transition_streams();
  void release_transition_resources() noexcept;
  size_t active_host_lent_bytes() const noexcept;
  size_t active_pageable_lent_bytes() const noexcept;
  void trim_host_pool_reclaiming(size_t keep_idle_bytes, VmmStats* stats = nullptr) noexcept;
  // Release every held resident range, newest first (best effort, never throws).
  void retire_resident_holds() noexcept;
  // The streaming arena moved to a new VA with its first `preserved_bytes` mapped to the same handles in the same order
  // (ObjectTable::ensure_stream_arena): a weight whose only copy is a valid pool slot inside them keeps that validity
  // at the new base (its bytes did not move); every other entry is dropped, as a VA change always dropped it.
  void rebase_single_copy_pool_validity(uintptr_t old_va, size_t preserved_bytes) noexcept;
  // Pool contents past `mapped_bytes` were unmapped: no entry there is valid any more.
  void drop_pool_validity_past(size_t mapped_bytes) noexcept;
  void build_decode_pool_layout(const std::vector<StepPiece>& specs,
                                const std::unordered_set<int>& permanent_fixed_tids,
                                std::unordered_map<int, PoolSlot>* out_layout,
                                size_t* out_end_bytes,
                                const std::unordered_map<int, PoolSlot>* prev_layout = nullptr,
                                size_t base_offset = 0,
                                size_t ceiling_hint = 0,
                                size_t soft_ceiling_cap = std::numeric_limits<size_t>::max()) const;

  PagePool dev_pool_;
  PagePool host_pool_;
  PageablePool pageable_pool_;
  ObjectTable table_;
  // Declared before executor_ so ~StepExecutor drains and releases stage/wb buffers before ~HostTransferEngine.
  HostTransferEngine transfer_engine_;
  StepExecutor executor_;
  StepLists lists_;
  cudaStream_t d2h_stream_ = nullptr;
  cudaStream_t h2d_stream_ = nullptr;

  uint32_t active_classes_mask_ = kAllObjectClasses;
  flyx_res_vmm_cost vmm_cost_{};

  std::unordered_map<uint64_t, int> key_to_id_;
  using SessionObjects = std::unordered_map<int, int>;  // template tid -> private tid
  std::unordered_map<uint64_t, SessionObjects> sessions_;
  std::vector<SessionObjects> idle_sessions_;
  std::unordered_map<int, uint64_t> session_of_;
  uint64_t active_session_ = 0;
  std::vector<int> manifest_to_table_;
  int workspace_id_ = -1;
  size_t workspace_va_bytes_ = 0;
  bool has_plan_ = false;
  // Read by launches under residency_mu shared while seq_free's drain gives direct holds back without it: atomic.
  std::atomic<uint64_t> backing_epoch_{1};
  bool workspace_in_arena_ = false;
  uint32_t plan_phase_ = 2u;
  int pull_ahead_ = 1;
  std::vector<StepPiece> resident_holds_;
  std::vector<size_t> resident_bytes_by_tid_;               // O(1) mirror of resident_holds_ indexed by table object id
  std::vector<StepPiece> fixed_resident_holds_;             // subset of resident_holds_ backed by per-object fixed VAs
  void set_resident_bytes_index(int tid, size_t bytes);
  void rebuild_resident_bytes_index();
  std::vector<StepPiece> last_decode_resident_holds_;
  std::unordered_set<int> host_read_tids_;                // active-class objects placed in Keep::host_read (GPU-accessible pinned host)
  std::unordered_map<int, uint64_t> kv_draft_epoch_;      // bumped whenever a kv_draft object's backing changes or is clobbered
  uint64_t next_kv_draft_epoch_ = 1;
  std::unordered_set<int> session_resident_tids_;         // objects kept resident in every session phase (no host copy)
  std::unordered_set<int> first_pack_candidates_;         // phase-2 single_copy resident expert groups not yet decided
  std::unordered_set<int> first_pack_pool_tids_;          // groups place_first_pack_in_pool put in the shared pool
  size_t load_arena_bytes_ = 0;                           // the last phase-2 plan's stream_arena_bytes
  bool has_seen_phase2_ = false;
  bool shared_phase_pool_enabled_ = false;
  std::vector<StepPiece> decode_resident_specs_;            // all active decode-resident objects (KV/SC + weights)
  std::unordered_set<int> decode_resident_tids_;
  std::unordered_map<int, PoolSlot> decode_pool_layout_;    // deterministic offsets inside stream_arena_va_ for decode
  size_t decode_pool_end_bytes_ = 0;
  size_t prefill_pool_end_bytes_ = 0;                       // high-water end of [0, prefill_pool_end) touched by prefill
  size_t prefill_arena_end_bytes_ = 0;                      // streaming arena end [0, needed_arena_bytes) clobbered by prefill
  uintptr_t pool_valid_va_base_ = 0;
  std::unordered_map<int, PoolSlot> pool_valid_contents_;   // pool-resident objects whose GPU bytes are currently valid
  std::map<size_t, PoolSlot> pool_valid_spans_;             // pairwise-disjoint offset index for pool_valid_contents_
  void clear_pool_valid_contents() noexcept;
  void erase_pool_valid_tid(int tid) noexcept;
  std::unordered_map<int, size_t> runtime_populated_;       // fixed-VA objects populated in VRAM by load_plan / single-copy move
  std::vector<StepPiece> direct_holds_;                 // ranges acquired by ensure_direct_range, in order
  std::unordered_map<int, size_t> direct_held_end_;     // object id -> mapped end held directly at offset 0
  std::map<std::pair<int, size_t>, size_t> direct_span_held_end_;  // (object id, base offset) -> mapped end held directly
  const flyx_seq* direct_seq_ = nullptr;                // sequence the direct holds were mapped for
  uint64_t peak_bytes_ = 0;
  size_t simulated_peak_dev_bytes_ = 0;
  size_t reserved_host_pool_bytes_ = 0;
  int plan_rows_ = 0;
  int plan_sub_rows_ = 0;
  int plan_order_ = 0;
  VmmStats load_vmm_stats_{};
  LoadDiag last_load_diag_{};
};

}  // namespace flyx::cuda::paged
