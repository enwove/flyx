// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode phase pool's layout, decided in core: where each pool-resident decode object sits in the shared
// pre-mapped phase pool, which of them keep a host mirror across a prefill, and what a prefill pass does to them.
//
// The prefill's transient arena lies in the same pool: in a range the slots leave free where one is wide enough
// (prefill_arena_offset), else from offset 0, so a decode slot low in the pool is the first a prefill overwrites.  The
// layout is a reverse-layer watermark (offset 0 -> top):
//   drafter_weights   a drafter's parts (a prompt pass reads those its context step reads): lowest
//   head_weights      used only at a prefill's last step (with any dense / expert weights no layer owns)
//   layer L_{N-1} .. L_0   descending layer: within a layer its expert groups (coldest first when heat is given,
//                     else descending first expert id) then its dense weights, so L_0, which a prefill needs first,
//                     sits highest and is the last a growing arena reaches
//   embed_weights     used before L_0: highest
// Persistent per-sequence state (kv_exact, kv_draft, recurrent_state) keeps its fixed VA: never packed here, its
// address must not move while kernels write it.  Weights a session keeps on a fixed VA are left out the same way.
//
// The dual-copy boundary D_dual (tag_dual_copy; load_placement.cpp sizes it from the pinned room and RAM left, so the
// host mirrors always fit).  A slot wholly below it keeps its host copy: a prefill that clobbers it simply drops the
// device copy.  A slot reaching above it is single-copy: only a prefill arena that grows past D_dual reaches it, and it
// is saved by D2H first (evict).
//
// Plain C++: no backend, model or kernel knowledge; deterministic for equal inputs.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "core/interfaces/resource_manifest.h"

namespace flyx::plan {

inline constexpr uint64_t kPoolSlotAlignment = 256;
// `bytes` as a slot of the pool takes them.
inline uint64_t align_pool_slot(uint64_t bytes) { return (bytes + kPoolSlotAlignment - 1) & ~(kPoolSlotAlignment - 1); }

struct PoolSlotLayout {
  int object_id = -1;
  uint64_t offset = 0;  // from the phase pool's base, kPoolSlotAlignment-aligned (or PoolLayoutRequest::alignment)
  uint64_t bytes = 0;   // the object's bytes (unpadded)
  bool dual_copy = false;
};

struct PoolLayoutRequest {
  std::vector<int> objects;              // manifest ids the decode plan keeps resident in the phase pool
  std::vector<double> heat;              // per object id (empty: no heat): expert groups pack coldest lowest
  std::vector<uint8_t> fixed_va;         // per object id (empty: none): kept on its own fixed VA (session-resident)
  uint64_t alignment = kPoolSlotAlignment;  // a power of two
};

struct PoolLayout {
  bool valid = true;
  std::string error;
  std::vector<PoolSlotLayout> slots;  // ascending offset, disjoint
  std::vector<int> fixed_objects;     // requested objects kept on a fixed VA (persistent state, fixed_va), ascending id
  uint64_t end_bytes = 0;             // end of the last slot (not rounded to a granule)
  uint64_t dual_copy_boundary = 0;    // the boundary tag_dual_copy applied (D_dual); 0 when none was applied
  uint64_t dual_copy_bytes = 0;       // sum of dual_copy slots' bytes (<= dual_copy_boundary)
};

// A decode pool as it is bound (exec::PlanAllocator's): its shared weights' slots by key, in offset order (ties by key).
// Ids differ from one manifest to the next; the key names the weight and `object` the id it had in the manifest the
// pool was laid out on, where to look for the key first.  A prompt's publish places its arena against these slots
// (PlanAllocator::prepare), which update_pool_layout and the expert cache's swaps moved away from a fresh layout of the
// decode plan's residents.
struct BoundPool {
  struct Slot {
    uint64_t key = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    int32_t object = -1;
    bool dual_copy = false;
    bool operator==(const Slot& o) const {
      return key == o.key && offset == o.offset && bytes == o.bytes && dual_copy == o.dual_copy;
    }
  };
  std::vector<Slot> slots;
  uint64_t end_bytes = 0;
  uint64_t hash = 0;  // of the slots; 0 without one
  void seal();        // puts the slots in order and hashes them
  bool operator==(const BoundPool& o) const { return hash == o.hash && end_bytes == o.end_bytes && slots == o.slots; }
};

// Whether two bound pools hold the same slots; unknown (nullptr) equals only unknown.
inline bool same_bound_pool(const std::shared_ptr<const BoundPool>& a, const std::shared_ptr<const BoundPool>& b) {
  return a == b || (a && b && *a == *b);
}

// `pool`'s slots on `manifest`, by key, as PlanAllocator::prepare places a prompt's arena against them: `known` holds the
// slots of the weights the manifest has with the same bytes, `taken` every slot, object -1 for the others (a weight
// only another plan reads, a drafter's), both in offset order.  `known`'s end is its last slot's; `taken`'s the pool's.
void bound_pool_on(const interfaces::ResourceManifest& manifest, const BoundPool& pool, PoolLayout* known,
                   PoolLayout* taken);

// The slot of every object id below object_count, in one pass over the slots: entry i is the first slot holding
// object i, or nullptr.  Slots naming other ids are left out.
std::vector<const PoolSlotLayout*> slots_by_object(const PoolLayout& layout, size_t object_count);

// Lays out `request.objects` in reverse-layer watermark order.  Refuses (valid = false) out-of-range or duplicate
// ids, mis-sized per-object vectors, a non-power-of-two alignment, and kinds that never sit in a decode pool
// (row_result, feature_tap, staging, graph).  Zero-byte objects get no slot.  No slot is dual_copy until tag_dual_copy.
PoolLayout build_pool_layout(const interfaces::ResourceManifest& manifest, const PoolLayoutRequest& request);

// Room a decode pool may take past the bytes its plan packs, so that an expert swap on a pool filled to within a few
// MiB places its incoming objects in holes and at the tail instead of moving the slots that stay (update_pool_layout's
// hard ceiling).  One of each routed layer's largest experts (`largest_expert_bytes`: an entry per layer that routes
// experts), each at the slot alignment: the holes a swap leaves are filled by size, and what finds no hole is the
// experts a layer gains past the ones it gave up, placed among other layers' sizes.  The steady decode budget and the
// sessions' room leave it out, so the pool's extent stays inside the device memory the plan was given.  On
// Qwen4-35B-A3B (40 layers of 1.86-2.23 MiB experts) it is 80 MiB; the most its swaps on a 16 GB card needed was 64.
uint64_t decode_pool_fragment_bytes(const std::vector<uint64_t>& largest_expert_bytes);

// Incremental update of a previous decode pool layout: keeps unchanged slots at their exact previous offsets and
// places the incoming objects around them, moving no kept slot where it can.  In order: best fit within
// `ceiling_bytes` (0 = max(prev.end_bytes, packed sum)); the holes filled by size within it, then within
// `hard_ceiling_bytes` (0 or below the ceiling: none); same-size interior holes closed from the tail; a bounded tail
// slide; and last the longest prefix of kept slots that stays put with the rest packed above it (within the hard
// ceiling).  A fresh build_pool_layout only where the packed sum passes the ceiling.
PoolLayout update_pool_layout(const interfaces::ResourceManifest& manifest, const PoolLayoutRequest& request,
                              const PoolLayout* prev, uint64_t ceiling_bytes = 0, uint64_t hard_ceiling_bytes = 0);

// Lays out prefill-resident objects: persistent state and fixed_va stay fixed; any packable resident weight already in
// `decode_layout` at offset >= align_up(arena_bytes, alignment) stays in-place (0 copies); remaining packable weights
// pack at aligned offsets >= arena_bytes (preferring gaps outside surviving decode slots below decode_layout.end_bytes).
// When `ceiling_bytes > 0` and appending remaining weights would exceed `ceiling_bytes`, tries a bounded low-prefix
// slide into interior gaps inside [floor, ceiling_bytes) so prefill stays within the existing pool without a full
// repack. When `hard_ceiling_bytes > 0` and the layout still exceeds it, the layout within it that leaves the most
// decode bytes in place of: the longest prefix of the in-place weights kept with the rest packed above it from
// `floor`; the shortest prefix of them moved into the gaps the rest leaves; a full dense pack from `floor`.  A slide
// that moved most of the in-place weights' bytes gives way to the first two where they leave more in place.
PoolLayout build_prefill_resident_slots(const interfaces::ResourceManifest& manifest, const PoolLayoutRequest& request,
                                        uint64_t arena_bytes, const PoolLayout* decode_layout = nullptr,
                                        uint64_t ceiling_bytes = 0, uint64_t hard_ceiling_bytes = 0);

// Where a prefill arena of `arena_bytes` lies in the pool with no slot of `decode_layout` the prefill keeps resident
// (`kept`, per decode object id; a slot of no object, id -1, is one the prefill does not read and leaves where it is)
// moved, below `ceiling_bytes` (the most the pass's pool may take; 0: no limit): the lowest range no decode slot holds
// (the room above the layout's end is one), so that the next decode finds them all as they were, else the lowest over
// slots the prefill gives up.  None where no range is wide enough, or a kept slot ends past the ceiling: the arena then
// takes the pool from offset 0 and the slots it reaches move (prefill_arena_keeps_slots, build_prefill_resident_slots).
std::optional<uint64_t> prefill_arena_offset(const PoolLayout& decode_layout, const std::vector<uint8_t>& kept,
                                             uint64_t arena_bytes, uint64_t ceiling_bytes = 0,
                                             uint64_t alignment = kPoolSlotAlignment);

// Keep the shared weights where they are, fit any new ones into gaps or at the end, then find space for the
// arena. The decode pool includes slots the pass does not read (object -1). None if any shared weight must move.
struct PrefillPlacement {
  PoolLayout pool;
  uint64_t arena_offset = 0;
};
std::optional<PrefillPlacement> prefill_beside_slots(const interfaces::ResourceManifest& manifest,
                                                      const PoolLayoutRequest& request, const PoolLayout& decode,
                                                      const std::vector<uint8_t>& kept, uint64_t arena_bytes,
                                                      uint64_t ceiling_bytes);

// Whether a prefill arena of `arena_bytes` leaves in place every slot of `decode_layout` the prefill keeps resident
// (`kept`, per decode object id) that it does not reach.  It reaches none where a free range takes it whole
// (prefill_arena_offset).  From offset 0, the kept slots the arena reaches, and any ending past
// `ceiling_bytes` (the most the pass's pool may take; 0: no limit), take the lowest gap the other kept slots leave
// (first fit in slot order, as build_prefill_resident_slots places them): from the arena up to the soft ceiling
// PlanAllocator gives the layout, the decode layout's end raised by what the slots the prefill gives up above the
// arena do not cover, and never below the arena plus every kept slot (an arena past the whole decode layout keeps
// nothing in place, and moves nothing it need not).  Where they do not fit, the prefill layout moves kept slots too,
// up to a repack from the arena that moves every one: the prefill and the decode after it then copy those weights
// again.
bool prefill_arena_keeps_slots(const PoolLayout& decode_layout, const std::vector<uint8_t>& kept, uint64_t arena_bytes,
                               uint64_t ceiling_bytes = 0, uint64_t alignment = kPoolSlotAlignment);

// Tags every slot with offset + bytes <= boundary dual_copy (and clears the rest); records the boundary.
void tag_dual_copy(PoolLayout& layout, uint64_t boundary);

// One prefill step's write into the pool: [lo, hi) from the pool base.  object_id names the arena piece written
// (-1: workspace or unknown).
struct StepArenaWrite {
  int step = 0;
  uint64_t lo = 0, hi = 0;
  int object_id = -1;
};

// The objects of every decode slot a prefill pass's arena writes intersect, ordered by slot offset.  Slots no write
// reaches are left out: they stay warm for the next decode.  Writes with hi <= lo are ignored.
std::vector<int> clobber_list(const PoolLayout& decode_layout, const std::vector<StepArenaWrite>& writes);

// A final-pass streamed pull of one object's piece into the arena.
struct StreamedPull {
  int object_id = -1;
  int step = 0;               // the step whose arena write this pull is
  uint64_t arena_offset = 0;  // destination in the pool
  uint64_t piece_offset = 0;  // offset within the object
  uint64_t bytes = 0;
  bool promote_in_place = false;
};

// Marks pulls the next decode can adopt in place (no copy): (a) the object is decode-resident at slot S, (b) the pull
// lands at S.offset and covers all of S (piece_offset 0, bytes >= S.bytes), and (c) no later step of the pass writes
// [S.offset, S.offset + S.bytes) and no other piece writes it at the pull's own step.  Every other pull is cleared.
void compute_in_place_promotions(const PoolLayout& decode_layout, const std::vector<StepArenaWrite>& writes,
                                 std::vector<StreamedPull>& pulls);

}  // namespace flyx::plan
