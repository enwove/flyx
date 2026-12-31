// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/plan_steps.h"

#include "backends/cuda/runtime/paged/plan_translate.h"
#include "backends/cuda/runtime/paged/span_overlap.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <utility>
#include <vector>

namespace flyx::cuda::paged {

namespace {

size_t arena_offset_of(uint64_t stated) {
  return stated == FLYX_RES_NO_ARENA_OFFSET ? kNoArenaOffset : size_t(stated);
}

class StepReader {
 public:
  StepReader(const PlanInput& plan, const PlanObjects& objects, const ArenaRange& arena, size_t granule,
             bool with_workspace)
      : plan_(plan), objects_(objects), arena_(arena), granule_(granule), with_workspace_(with_workspace) {}

  PlanSteps read() {
    read_pieces(plan_.pull_before_first, plan_.n_pull_before_first, Use::pull, &out_.lists.pull_before_first);
    read_pieces(plan_.stage_before_first, plan_.n_stage_before_first, Use::host, &out_.lists.stage_before_first);
    out_.lists.steps.reserve(plan_.n_steps);
    for (step_ = 0; step_ < plan_.n_steps; ++step_) out_.lists.steps.push_back(read_step(plan_.steps[step_]));
    return std::move(out_);
  }

 private:
  // What a list does with its pieces: copies them to the device, allocates or releases them there, or touches only
  // their host copy.
  enum class Use { pull, device, host };

  StepEntry read_step(const flyx_res_step& fs) {
    StepEntry e;
    e.kind = fs.kind;
    e.visit = fs.visit;
    e.physical_layer = fs.physical_layer;
    e.chunk = fs.chunk;
    e.slice = fs.slice;
    e.rows = fs.rows;
    e.workspace_bytes = size_t(fs.workspace_bytes);
    e.workspace_arena_offset = arena_offset_of(fs.workspace_arena_offset);
    const bool workspace = with_workspace_ && e.workspace_bytes > 0;
    if (workspace && !plan_.loads()) place_workspace(e);

    read_range(fs.pull_offset, fs.pull_count, Use::pull, &e.pull_for_next);
    read_range(fs.alloc_offset, fs.alloc_count, Use::device, &e.allocate);
    read_range(fs.write_back_offset, fs.write_back_count, Use::host, &e.write_back);
    read_range(fs.release_offset, fs.release_count, Use::device, &e.release);
    read_range(fs.host_release_offset, fs.host_release_count, Use::host, &e.release_host);
    read_range(fs.stage_offset, fs.stage_count, Use::host, &e.stage);

    if (workspace && e.workspace_arena_offset != kNoArenaOffset) check_workspace_overlap(e);
    check_release_overlap(e);
    return e;
  }

  void read_range(uint32_t offset, uint32_t count, Use use, std::vector<StepPiece>* out) {
    if (count == 0) return;
    if (uint64_t(offset) + uint64_t(count) > plan_.n_pieces) {
      refuse_plan<std::out_of_range>("piece range out of bounds");
    }
    read_pieces(plan_.pieces + offset, count, use, out);
  }

  void read_pieces(const flyx_res_piece* pieces, uint32_t count, Use use, std::vector<StepPiece>* out) {
    out->reserve(count);
    for (uint32_t k = 0; k < count; ++k) {
      if (!goes_through_dense_ring(pieces[k])) out->push_back(read_piece(pieces[k], use));
    }
  }

  // A decode plan's streamed dense weights move through the dense decode ring, not through the step lists.  The plan
  // states their pieces so that its arena and its lanes are priced.
  bool goes_through_dense_ring(const flyx_res_piece& fp) const {
    if (!plan_.decodes() || !objects_.has(fp.object)) return false;
    const int tid = objects_.tid(fp.object, "piece");
    return objects_.streamed(tid) && objects_[tid].kind == ObjectClass::dense_weights;
  }

  StepPiece read_piece(const flyx_res_piece& fp, Use use) {
    const int tid = objects_.tid(fp.object, "piece");
    const ObjectRecord& rec = objects_[tid];
    if (fp.offset > rec.va_bytes || fp.bytes > rec.va_bytes - fp.offset) {
      refuse_plan<std::out_of_range>("piece range [", fp.offset, ", ", fp.offset + fp.bytes,
                                     ") exceeds reserved VA (", rec.va_bytes, ") for ", rec.name);
    }
    StepPiece piece;
    piece.object = tid;
    piece.slice = fp.slice;
    piece.bytes = size_t(fp.bytes);
    piece.offset = size_t(fp.offset);
    piece.arena_offset = arena_offset_of(fp.arena_offset);
    piece.copy_group = fp.copy_group;
    piece.promote_in_place = use == Use::pull && (fp.flags & FLYX_RES_PIECE_PROMOTE) != 0u;
    if (!plan_.loads() && piece.bytes > 0 && objects_.active(tid)) place_piece(piece, rec, use);
    return piece;
  }

  // On the device a piece lies in the arena or, where its object is not streamed, at the object's own addresses.
  void place_piece(const StepPiece& piece, const ObjectRecord& rec, Use use) {
    if (piece.arena_offset != kNoArenaOffset) {
      if (plan_.decodes()) {
        refuse_plan<std::invalid_argument>("decode plan uses streaming-arena offset on '", rec.name,
                                           "' (captured CUDA graphs hold fixed pointers)");
      }
      if (piece.arena_offset < arena_.carried_end) {
        refuse_plan<std::out_of_range>("piece arena offset (", piece.arena_offset,
                                       ") overlaps carried_prefill_bytes (up to ", arena_.carried_end, ") for ",
                                       rec.name);
      }
      if (!ends_in_arena(piece.arena_offset, piece.bytes)) {
        refuse_plan<std::out_of_range>("piece arena range [", piece.arena_offset, ", ",
                                       piece.arena_offset + piece.bytes, ") exceeds stream_arena_bytes (up to ",
                                       arena_.end, ") for ", rec.name);
      }
      out_.uses_arena = true;
    } else if (use == Use::pull || (use == Use::device && objects_.streamed(piece.object))) {
      refuse_plan<std::invalid_argument>("streamed piece on '", rec.name,
                                         "' has no arena_offset (per-pull VMM mapping is deleted; provide a "
                                         "StreamArenaPlan)");
    } else if (use == Use::device &&
               !(plan_.decodes() &&
                 lives_in_decode_seq_allocation(rec.kind, interfaces::OwnerKind(rec.owner_kind)))) {
      out_.maps_own_addresses = true;
    }
  }

  bool ends_in_arena(size_t offset, size_t bytes) const {
    return offset <= arena_.end && bytes <= arena_.end - offset;
  }

  void place_workspace(const StepEntry& e) {
    if (e.workspace_arena_offset == kNoArenaOffset) {
      out_.workspace_outside_arena = true;
      const size_t bytes = vmm::round_up(e.workspace_bytes, granule_);
      if (bytes > out_.outside_workspace_bytes) {
        out_.outside_workspace_bytes = bytes;
        out_.outside_workspace_step = int(step_);
      }
      return;
    }
    out_.workspace_in_arena = true;
    if (plan_.decodes()) {
      refuse_plan<std::invalid_argument>("decode plan places workspace in streaming arena (captured CUDA graphs hold "
                                         "fixed pointers)");
    }
    if (e.workspace_arena_offset < arena_.carried_end) {
      refuse_plan<std::out_of_range>("step ", step_, " workspace arena offset (", e.workspace_arena_offset,
                                     ") overlaps carried_prefill_bytes (up to ", arena_.carried_end, ")");
    }
    if (!ends_in_arena(e.workspace_arena_offset, e.workspace_bytes)) {
      refuse_plan<std::out_of_range>("step ", step_, " workspace arena range [", e.workspace_arena_offset, ", ",
                                     e.workspace_arena_offset + e.workspace_bytes,
                                     ") exceeds stream_arena_bytes (up to ", arena_.end, ")");
    }
    out_.uses_arena = true;
  }

  // The next step's pulls land while this step computes in its workspace.
  void check_workspace_overlap(const StepEntry& e) const {
    for (const StepPiece& p : e.pull_for_next) {
      if (!on_device(p) || p.arena_offset == kNoArenaOffset) continue;
      if (spans_overlap(e.workspace_arena_offset, e.workspace_arena_offset + e.workspace_bytes, p.arena_offset,
                        p.arena_offset + p.bytes)) {
        refuse_plan<std::logic_error>("step ", step_, " workspace arena range overlaps pull_for_next");
      }
    }
  }

  // A step may not release bytes it also pulls for a later one.  The index answers for a whole step (a valid MoE step
  // has some 10^4 pairs); only a step it finds one in is searched for the first pair, which the refusal names.
  void check_release_overlap(const StepEntry& e) const {
    if (!release_overlaps_pull(e.release, e.pull_for_next, granule_, kNoArenaOffset,
                               [&](int tid) { return objects_.active(tid); })) {
      return;
    }
    for (const StepPiece& r : e.release) {
      if (!on_device(r)) continue;
      for (const StepPiece& p : e.pull_for_next) {
        if (!on_device(p)) continue;
        if (r.arena_offset != kNoArenaOffset && p.arena_offset != kNoArenaOffset) {
          if (spans_overlap(r.arena_offset, r.arena_offset + r.bytes, p.arena_offset, p.arena_offset + p.bytes)) {
            refuse_plan<std::logic_error>("step ", step_, " release arena range overlaps pull_for_next");
          }
        } else if (r.object == p.object && spans_overlap(first_granule(r), end_granule(r), first_granule(p),
                                                         end_granule(p))) {
          refuse_plan<std::logic_error>("step ", step_, " release overlaps pull_for_next on object ",
                                        objects_[r.object].name);
        }
      }
    }
  }

  bool on_device(const StepPiece& p) const { return p.bytes > 0 && objects_.active(p.object); }
  size_t first_granule(const StepPiece& p) const { return p.offset / granule_; }
  size_t end_granule(const StepPiece& p) const { return (p.offset + p.bytes + granule_ - 1) / granule_; }

  const PlanInput& plan_;
  const PlanObjects& objects_;
  const ArenaRange& arena_;
  const size_t granule_;
  const bool with_workspace_;
  uint32_t step_ = 0;
  PlanSteps out_;
};

}  // namespace

ArenaRange plan_arena_range(const PlanInput& plan) {
  const size_t carried = plan.prefills() ? size_t(plan.carried_prefill_bytes) : 0;
  if (carried > plan.stream_arena_bytes) {
    refuse_plan<std::out_of_range>("carried_prefill_bytes (", carried, ") exceeds stream_arena_bytes (",
                                   plan.stream_arena_bytes, ")");
  }
  if ((plan.stream_arena_offset & 255u) != 0 || plan.stream_arena_offset > UINT64_MAX - plan.stream_arena_bytes) {
    refuse_plan<std::invalid_argument>("stream_arena_offset (", plan.stream_arena_offset,
                                       ") is not 256-byte aligned or overflows");
  }
  const size_t begin = size_t(plan.stream_arena_offset);
  return {begin, begin + carried, size_t(plan.stream_arena_offset + plan.stream_arena_bytes)};
}

PlanSteps read_plan_steps(const PlanInput& plan, const PlanObjects& objects, const ArenaRange& arena, size_t granule,
                          bool with_workspace) {
  return StepReader(plan, objects, arena, granule, with_workspace).read();
}

}  // namespace flyx::cuda::paged
