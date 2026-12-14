// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Static streaming-arena memory planner over a ResourceManifest and its WalkResult (DESIGN_paged-inkling.md §12.2).
//
// Physics: on WDDM, cuMemUnmap costs ~64 us per 2 MiB granule (12,753 unmaps = 816 ms + 215 ms set-access on one 32K
// Inkling pass). Resident objects keep their own fixed VA mapped once at load, while streamed objects copy into a
// pre-mapped streaming arena that is never unmapped during a pass — turning every pull into copy-only with zero VMM
// calls.
//
// Alignment: the arena is pre-mapped, so there is no per-object 2 MiB granule rounding. Each standalone lifetime and
// each coalesced copy block starts on a 256-byte boundary (kStreamArenaAlignBytes = 256), matching CUDA's cudaMalloc
// and tensor carving alignment (backends/cuda/loader/weights.cpp:1573,1581,1932; backends/cuda/loader/bind.cpp:284;
// backends/cuda/runtime/state.cpp:775; backends/cuda/kernels/moe_w4a4.cu:468) and exceeding the 16-byte global pointer
// alignment required by TMA and W4A4 GEMM kernels (backends/cuda/kernels/gemm_w4a4.cu:654; gemm_q8_tma.cu:347).
// Inside a coalesced block of adjacent same-layer expert objects pulled and released together, members are placed
// strictly back-to-back in ascending model order (expert_first) so the executor issues a single contiguous H2D copy.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/pool_layout.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// Device pointer alignment for streaming-arena allocations (matches weights.cpp:1573, bind.cpp:284, state.cpp:775).
inline constexpr uint64_t kStreamArenaAlignBytes = 256;
// Windows/CUDA WDDM VMM granule size used when reporting legacy map/unmap granule counts avoided by the arena.
inline constexpr uint64_t kLegacyVmmGranuleBytes = 2ull << 20;
// Bit position for per-step workspace in active_classes_mask (matches backends/cuda/runtime/paged/object_table.h
// ObjectClass::workspace == 12; pinned by static_assert there).
inline constexpr uint32_t kWorkspaceClassBit = 1u << 12;

enum class StreamArenaStrategy : uint8_t {
  // Scan steps in execution order: free lifetimes released before step s, place blocks acquired at step s (largest
  // first within the step) at the lowest aligned free gap.
  step_order_first_fit = 0,
  // Offline static interval packing: sort all lifetime blocks by (bytes desc, duration desc, first_live_step asc) and
  // place each at the lowest aligned offset that does not overlap any already-placed block with an overlapping step
  // range. Prevents long-lived row_result blocks from fragmenting large short-lived expert weight holes.
  largest_first = 1,
};

struct StreamArenaOptions {
  uint64_t alignment_bytes = kStreamArenaAlignBytes;
  bool coalesce_adjacent_experts = true;
  uint64_t legacy_vmm_granule_bytes = kLegacyVmmGranuleBytes;
  StreamArenaStrategy strategy = StreamArenaStrategy::largest_first;
  // Bitmask of interfaces::ObjectKind values to pack into the streaming arena (bit i = 1u << uint32_t(kind)).
  // Bit 12 (kWorkspaceClassBit) gates packing per-step workspace [s, s] lifetimes into the same arena.
  // Defaults to all kinds; callers with incremental backend class activation pass the backend's active class mask so
  // unmigrated classes do not inflate the mapped arena.
  uint32_t object_kind_mask = ~0u;
  // Pack each step's workspace as a transient [s, s] lifetime in the same pre-mapped arena (gated also by
  // object_kind_mask & kWorkspaceClassBit). Set false for decode plans, which do not use the streaming arena.
  bool include_workspace = true;
  // Pack Keep::lent prefill lifetimes (e.g. run c's non-evicting row_result slices) into the same pre-mapped
  // transient arena so allocate/release emit zero per-step cuMemMap/cuMemUnmap calls. Set false for decode plans.
  bool include_lent = false;
  // When false (used by walk() during residency search), skip offset-only write-back anti-overlap refinement and
  // legacy VMM granule stats that never change arena_bytes or peak_*_bytes.
  bool optimize_wb_overlap = true;
  bool compute_legacy_vmm = true;
  // Optional carried prefill row-buffer prefix [0, align_up(carried_prefill_bytes, alignment_bytes)) reserved at the
  // base of the streaming arena so wide prefills allocate 0 bytes outside DevicePool.
  uint64_t carried_prefill_bytes = 0;
  // Optional decode PoolLayout: when emit is true (plan_stream_arena), performs zero-growth in-place promotion
  // refinement so late-step decode-resident pulls land at their exact decode slot S.offset and stay un-overwritten
  // through the end of the pass without growing arena_bytes by a single byte.
  const PoolLayout* decode_layout = nullptr;
};

// One live span of a streamed piece (object, slice, piece_offset, bytes) inside the streaming arena.
// Multiple pulls of the same object in one pass (e.g. looped core layers) produce distinct StreamLifetime entries that
// may be placed at different arena offsets.
struct StreamLifetime {
  int id = 0;
  int object = -1;
  int slice = 0;
  uint64_t piece_offset = 0;  // byte offset inside the logical object
  uint64_t bytes = 0;
  int acquire_step = -1;     // -1: pull_before_first; >= 0: step whose pull_for_next or allocate acquires it
  int first_live_step = 0;   // max(acquire_step, 0): first step during which this lifetime occupies arena VRAM
  int release_step = 0;      // step whose release list frees this lifetime (occupied through end of release_step)
  bool from_pull = true;     // true: H2D pull (pull_before_first / pull_for_next); false: write-only allocate
  uint64_t arena_offset = 0; // assigned byte offset inside the streaming arena
  int coalesced_block_id = -1;
};

// One contiguous H2D copy into the streaming arena (merging adjacent model objects pulled & released together).
struct CoalescedCopy {
  int acquire_step = -1;     // -1: pull_before_first; >= 0: step issuing pull_for_next
  int release_step = 0;
  uint64_t arena_offset = 0; // 256-byte-aligned base offset in the streaming arena
  uint64_t bytes = 0;        // sum of member bytes (copied in one contiguous H2D transfer)
  int first_object = -1;
  int object_count = 0;
  std::vector<int> lifetime_ids;  // StreamLifetime::id indices in ascending model/arena order
};

struct StreamArenaPlan {
  uint64_t arena_bytes = 0;           // total pre-mapped transient arena size (aligned up to alignment_bytes)
  uint64_t carried_prefill_bytes = 0; // reserved [0, carried_prefill_bytes) prefix for carried prefill buffers
  uint64_t peak_streamed_bytes = 0;   // streamed-only lower bound: max_s (streamed_bytes + prefetch_bytes)
  int peak_streamed_step = -1;
  uint64_t peak_transient_bytes = 0;  // combined lower bound: max_s (streamed + prefetch + workspace_in_arena)
  int peak_transient_step = -1;
  uint64_t alignment_bytes = kStreamArenaAlignBytes;
  StreamArenaStrategy strategy = StreamArenaStrategy::largest_first;
  uint32_t object_kind_mask = ~0u;
  bool include_workspace = false;
  bool include_lent = false;

  std::vector<StreamLifetime> lifetimes;
  std::vector<uint64_t> step_workspace_offsets;  // per step: aligned offset in arena, or ~0ull when outside arena / 0 B
  std::vector<CoalescedCopy> pull_before_first_copies;
  std::vector<std::vector<CoalescedCopy>> step_pull_copies;  // indexed by acquire_step (0..steps.size()-1)

  uint64_t raw_pull_pieces = 0;              // total uncoalesced H2D pull pieces across the pass
  uint64_t coalesced_pull_copies = 0;        // total H2D copies after coalescing adjacent experts
  uint64_t legacy_vmm_mapped_granules = 0;   // 2 MiB granules mapped under per-object VMM today
  uint64_t legacy_vmm_unmapped_granules = 0; // 2 MiB granules unmapped under per-object VMM today

  bool valid = true;
  std::string error;
};

// Pricing needs the exact packed capacity, but no address table or DMA commands.
struct StreamArenaSize {
  bool valid;
  uint64_t arena_bytes, peak_streamed_bytes, peak_transient_bytes;
};
StreamArenaSize measure_stream_arena(const interfaces::ResourceManifest& manifest, const WalkPlan& walk_plan,
                                     const WalkResult& walk, const StreamArenaOptions& options);

// Compute static non-overlapping arena offsets and coalesced H2D copy lists for every streamed piece in `walk`.
StreamArenaPlan plan_stream_arena(const interfaces::ResourceManifest& manifest, const WalkPlan& walk_plan,
                                  const WalkResult& walk, const StreamArenaOptions& options = {});

// Exhaustively verify a StreamArenaPlan: no address overlap among simultaneously live lifetimes, alignment of every
// standalone lifetime and coalesced copy block, arena_bytes >= peak_streamed_bytes, per-step live sum == walk
// streamed + prefetch bytes, and back-to-back model-order adjacency inside every coalesced copy.
bool validate_stream_arena(const interfaces::ResourceManifest& manifest, const WalkPlan& walk_plan,
                           const WalkResult& walk, const StreamArenaPlan& plan, std::string* err = nullptr);

}  // namespace flyx::plan
