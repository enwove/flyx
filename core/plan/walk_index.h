// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a walk (core/plan/resource_walk.h) reads off the manifest alone, whatever the placement: whether the manifest
// can be walked, when each object is used, and the byte ranges each piece's uses touch.  A planner that walks many
// placements of one manifest builds this once and hands it to every walk.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/byte_spans.h"
#include "core/plan/use_timeline.h"

namespace flyx::plan {

struct SubUseRange {
  uint64_t r_begin = 0;
  uint64_t r_end = 0;
  bool has_write = false;
  uint64_t w_begin = 0;
  uint64_t w_end = 0;
};

// All the uses one step makes of one piece.
struct PieceUse {
  int step = 0;
  uint64_t read_begin = 0;
  uint64_t read_end = 0;
  bool has_write = false;
  uint64_t write_begin = 0;
  uint64_t write_end = 0;
  uint64_t in_place = 0;
  uint8_t access = 0;
  // Filled only when 2+ StepUses hit the same (object, slice, step) (e.g. FP8 KV data + scale planes)
  // so disjoint sub-planes avoid bridging a multi-hundred-MiB empty gap on write_back / host backing.
  std::span<const SubUseRange> sub_ranges;

  uint64_t bytes() const { return read_end - read_begin; }
  uint64_t write_bytes() const {
    if (!has_write) return 0;
    if (sub_ranges.empty()) return write_end - write_begin;
    uint64_t total = 0;
    for (const auto& sr : sub_ranges) {
      if (sr.has_write && sr.w_end > sr.w_begin) total += sr.w_end - sr.w_begin;
    }
    return total;
  }
};

// One piece (object, slice) and its uses in step order.
struct PieceUses {
  int slice = 0;
  std::span<const PieceUse> uses;
};

// The bytes of the `granule_bytes` granules the sorted, disjoint `spans` of a `cap`-byte object touch, at most `cap`;
// the spans' own bytes when the object is smaller than a granule or there is no granule size.
uint64_t granule_union_bytes(std::span<const ByteSpan> spans, uint64_t granule_bytes, uint64_t cap);

// Holds a pointer to the manifest, which must outlive the index and not change while the index is used.
class WalkIndex {
 public:
  explicit WalkIndex(const interfaces::ResourceManifest& m);
  explicit WalkIndex(interfaces::ResourceManifest&&) = delete;
  WalkIndex(const WalkIndex&) = delete;  // the spans point into this index's own arrays
  WalkIndex& operator=(const WalkIndex&) = delete;

  const interfaces::ResourceManifest& manifest() const { return *manifest_; }
  const UseTimeline& timeline() const { return timeline_; }

  // Why no placement of this manifest can be walked, or nullptr.
  const char* error() const { return error_; }

  // A weight every use of which reads the whole object, once a step: its timeline says everything about it, so it
  // has no piece list.
  bool whole_weight(size_t id) const { return objects_[id].whole_weight; }
  // Per visit of a whole weight (as timeline()[id].visits): StepUse::read_in_place_bytes.
  std::span<const uint64_t> whole_in_place(size_t id) const {
    const Object& o = objects_[id];
    return std::span(whole_in_place_).subspan(o.in_place, o.whole_weight ? timeline_[id].visits.size() : 0);
  }
  // The object's pieces, slices ascending. Empty for a whole weight and when error() is set.
  std::span<const PieceUses> pieces(size_t id) const {
    return std::span(pieces_).subspan(objects_[id].pieces, objects_[id].n_pieces);
  }

  // StepUse::read_in_place_bytes summed over the object's uses. 0 when error() is set.
  uint64_t in_place_bytes(size_t id) const {
    uint64_t sum = 0;
    for (const uint64_t b : whole_in_place(id)) sum += b;
    for (const PieceUses& p : pieces(id)) {
      for (const PieceUse& u : p.uses) sum += u.in_place;
    }
    return error_ ? 0 : sum;
  }

  // The byte ranges the steps read or write of a persistent non-weight object, sorted, disjoint and clamped to the
  // object. Such an object (kv_exact, kv_draft, recurrent_state) reserves its full capacity but commits only what
  // the steps touch. Empty for any other object and for one no step uses.
  std::span<const ByteSpan> state_spans(size_t id) const {
    return std::span(state_spans_).subspan(objects_[id].spans, objects_[id].n_spans);
  }
  // Whether the steps touch only part of such an object: it then commits its state_spans(), not its whole capacity.
  bool partial_state(size_t id) const {
    const std::span<const ByteSpan> spans = state_spans(id);
    return !spans.empty() && spans.front() != ByteSpan{0, manifest_->objects[id].bytes};
  }
  // The granule_union_bytes of state_spans(); the object's bytes when it has none.
  uint64_t committed_bytes(size_t id, uint64_t granule_bytes) const {
    const uint64_t bytes = manifest_->objects[id].bytes;
    const std::span<const ByteSpan> spans = state_spans(id);
    return spans.empty() ? bytes : granule_union_bytes(spans, granule_bytes, bytes);
  }

 private:
  struct Object {
    size_t in_place = 0;
    size_t pieces = 0, n_pieces = 0;
    size_t spans = 0, n_spans = 0;
    bool whole_weight = false;
  };

  const interfaces::ResourceManifest* manifest_;
  UseTimeline timeline_;
  const char* error_ = nullptr;
  std::vector<Object> objects_;
  std::vector<uint64_t> whole_in_place_;
  std::vector<PieceUses> pieces_;
  std::vector<PieceUse> uses_;
  std::vector<SubUseRange> sub_ranges_;
  std::vector<ByteSpan> state_spans_;
};

}  // namespace flyx::plan
