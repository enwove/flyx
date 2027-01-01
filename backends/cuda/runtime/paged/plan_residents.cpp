// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/plan_residents.h"

#include "backends/cuda/runtime/paged/flat_key_set.h"
#include "backends/cuda/runtime/paged/plan_translate.h"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace flyx::cuda::paged {

namespace {

using PoolSlot = PagedRuntime::PoolSlot;

class ResidentReader {
 public:
  ResidentReader(const PlanInput& plan, const PlanObjects& objects, const ResidentSpans& spans, size_t arena_begin,
                 size_t arena_end, size_t table_size, const std::unordered_set<int>& packed, LoadPlacement* load)
      : plan_(plan),
        objects_(objects),
        spans_(spans),
        arena_begin_(arena_begin),
        arena_end_(arena_end),
        packed_(packed),
        load_(load),
        covered_(table_size) {}

  PlanResidents read() {
    TidFlags named(plan_.n_resident);
    slots_.reserve(plan_.n_resident);
    for (uint32_t i = 0; i < plan_.n_resident; ++i) {
      const flyx_res_slot& slot = plan_.resident[i];
      const int tid = objects_.tid(slot.object, "resident slot");
      if (!named.insert(slot.object)) {
        refuse_plan<std::invalid_argument>("duplicate object id ", slot.object, " in resident[]");
      }
      if (objects_.active(tid) && slot.bytes > 0) read_slot(slot, tid);
    }
    sort_slots();
    for (uint32_t i = 0; i < plan_.n_objects; ++i) read_keep(plan_.objects[i], int32_t(i));
    if (!plan_.loads()) out_.slots = std::move(slots_);
    return std::move(out_);
  }

 private:
  void read_slot(const flyx_res_slot& slot, int tid) {
    const ObjectRecord& rec = objects_[tid];
    if (slot.bytes > rec.va_bytes) {
      refuse_plan<std::out_of_range>("resident slot bytes (", slot.bytes, ") exceed reserved VA (", rec.va_bytes,
                                     ") for '", rec.name, "'");
    }
    covered_.insert(tid);
    if (slot.pool_offset == FLYX_RES_FIXED_VA) {
      if (!plan_.loads()) keep_at_own_addresses(tid, size_t(slot.bytes));
      else if (packed_.count(tid) == 0) load_->session_resident.insert(tid);
      return;
    }
    check_pool_slot(slot, rec);
    const PoolSlot placed{tid, size_t(slot.pool_offset), size_t(slot.bytes)};
    slots_.push_back(placed);
    if (plan_.loads()) place_at_load(placed, rec, (slot.flags & FLYX_RES_SLOT_DUAL_COPY) != 0u);
    else out_.pieces.push_back({tid, 0, placed.bytes, 0});
  }

  void keep_at_own_addresses(int tid, size_t bytes) {
    const auto spans = spans_.find(tid);
    if (spans == spans_.end()) {
      out_.fixed.push_back({tid, 0, bytes, 0});
      out_.pieces.push_back(out_.fixed.back());
      return;
    }
    out_.fixed.insert(out_.fixed.end(), spans->second.begin(), spans->second.end());
    out_.pieces.insert(out_.pieces.end(), spans->second.begin(), spans->second.end());
  }

  void check_pool_slot(const flyx_res_slot& slot, const ObjectRecord& rec) const {
    if (is_kv_or_state_kind(rec.kind)) {
      refuse_plan<std::invalid_argument>("persistent state object '", rec.name,
                                         "' cannot sit in DevicePool (must use FLYX_RES_FIXED_VA)");
    }
    if ((slot.pool_offset & 255u) != 0) {
      refuse_plan<std::invalid_argument>("resident pool slot offset ", slot.pool_offset, " for '", rec.name,
                                         "' is not 256-byte aligned");
    }
    if (slot.pool_offset + slot.bytes < slot.pool_offset) {
      refuse_plan<std::invalid_argument>("resident pool slot offset overflows on '", rec.name, "'");
    }
    if (slot.pool_offset < arena_end_ && arena_begin_ < slot.pool_offset + slot.bytes) {
      refuse_plan<std::invalid_argument>("resident pool slot '", rec.name, "' at offset ", slot.pool_offset,
                                         " overlaps streaming arena [", arena_begin_, ", ", arena_end_, ")");
    }
  }

  // A weight with no bytes anywhere yet waits for the first pack, unless that has placed it.
  void place_at_load(const PoolSlot& slot, const ObjectRecord& rec, bool dual_copy) {
    if (dual_copy) load_->dual_copy.insert(slot.tid);
    if (packed_.count(slot.tid) != 0) return;
    if (is_weight_object_kind(rec.kind) && !rec.has_host_backing() && rec.mapped_bytes() == 0 &&
        !rec.is_pool_resident() && rec.arena_bindings.empty()) {
      load_->first_pack.insert(slot.tid);
      load_->first_pack_slots[slot.tid] = slot;
    } else {
      load_->session_resident.insert(slot.tid);
    }
  }

  void sort_slots() {
    std::sort(slots_.begin(), slots_.end(), [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
    for (size_t i = 1; i < slots_.size(); ++i) {
      if (slots_[i].offset < slots_[i - 1].offset + slots_[i - 1].bytes) {
        refuse_plan<std::invalid_argument>("overlapping resident pool slots at offset ", slots_[i].offset);
      }
    }
  }

  // What the plan states of an object must agree with its slots; without one it is streamed or read in place.
  void read_keep(const flyx_res_object& fo, int32_t index) {
    if (fo.bytes == 0) return;
    const int32_t object = objects_.in_range(fo.id) ? fo.id : index;
    if (!objects_.has(object)) return;
    const int tid = objects_.tid(object, "object");
    if (!objects_.active(tid)) return;
    if (fo.resident != 0) {
      if (covered_.contains(tid)) return;
      refuse_plan<std::invalid_argument>("resident object '", objects_[tid].name, "' has no entry in resident[]");
    }
    if (plan_.loads()) return;
    if (fo.keep == FLYX_RES_KEEP_HOST_READ) out_.host_read.push_back(tid);
    if (plan_.decodes() && fo.keep == FLYX_RES_KEEP_STREAMED && objects_[tid].kind == ObjectClass::dense_weights) {
      out_.decode_streamed.insert(tid);
    }
  }

  const PlanInput& plan_;
  const PlanObjects& objects_;
  const ResidentSpans& spans_;
  const size_t arena_begin_;
  const size_t arena_end_;
  const std::unordered_set<int>& packed_;
  LoadPlacement* const load_;
  TidFlags covered_;  // the objects with a slot, by table id
  std::vector<PoolSlot> slots_;
  PlanResidents out_;
};

}  // namespace

ResidentSpans read_resident_spans(const PlanInput& plan, const PlanObjects& objects) {
  ResidentSpans spans;
  if (plan.loads() || !plan.resident_spans) return spans;
  for (uint32_t i = 0; i < plan.n_resident_spans; ++i) {
    const flyx_res_piece& fp = plan.resident_spans[i];
    if (fp.bytes == 0) continue;
    const int tid = objects.tid(fp.object, "resident_span");
    const ObjectRecord& rec = objects[tid];
    if (fp.offset > rec.va_bytes || fp.bytes > rec.va_bytes - fp.offset) {
      refuse_plan<std::out_of_range>("resident_span range exceeds reserved VA for ", rec.name);
    }
    spans[tid].push_back({tid, fp.slice, size_t(fp.bytes), size_t(fp.offset)});
  }
  return spans;
}

PlanResidents read_plan_residents(const PlanInput& plan, const PlanObjects& objects, const ResidentSpans& spans,
                                  size_t arena_begin, size_t arena_end, size_t table_size,
                                  const std::unordered_set<int>& packed, LoadPlacement* load) {
  return ResidentReader(plan, objects, spans, arena_begin, arena_end, table_size, packed, load).read();
}

size_t fixed_resident_bytes(const std::vector<StepPiece>& fixed, const PlanInput& plan, const PlanObjects& objects,
                            size_t granule) {
  size_t bytes = 0;
  std::unordered_map<int, std::vector<uint8_t>> touched;  // a flag a granule
  for (const StepPiece& piece : fixed) {
    if (piece.bytes == 0 || !objects.active(piece.object)) continue;
    const ObjectRecord& rec = objects[piece.object];
    if (plan.decodes() && lives_in_decode_seq_allocation(rec.kind, interfaces::OwnerKind(rec.owner_kind))) continue;
    const size_t end = (piece.offset + piece.bytes + granule - 1) / granule;
    std::vector<uint8_t>& granules = touched[piece.object];
    if (granules.size() < end) granules.resize(end, 0);
    for (size_t g = piece.offset / granule; g < end; ++g) {
      if (!granules[g]) bytes += granule;
      granules[g] = 1;
    }
  }
  return bytes;
}

}  // namespace flyx::cuda::paged
