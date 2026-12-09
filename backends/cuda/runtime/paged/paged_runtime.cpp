// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <stdexcept>

namespace flyx::cuda::paged {

PagedRuntime::PagedRuntime(int device)
    : dev_pool_(/*host=*/false, device),
      host_pool_(/*host=*/true, dev_pool_.device()),
      table_(dev_pool_, host_pool_, /*register_audit=*/true),
      executor_(table_) {}

PagedRuntime::~PagedRuntime() {
  table_.release_all_device();
}

int PagedRuntime::ensure_workspace_va(size_t va_bytes) {
  if (va_bytes == 0) return workspace_id_;
  const size_t rounded = vmm::round_up(va_bytes, dev_pool_.granule());
  if (workspace_id_ >= 0) {
    if (rounded > workspace_va_bytes_) {
      throw std::out_of_range("paged PagedRuntime: workspace need (" + std::to_string(rounded) +
                              " B) exceeds load-time reserved VA (" + std::to_string(workspace_va_bytes_) + " B)");
    }
    return workspace_id_;
  }
  ObjectDesc d;
  d.name = "paged workspace";
  d.kind = ObjectClass::workspace;
  d.owner_kind = FLYX_RES_OWNER_MODEL;
  d.owner_index = 0;
  d.part = 0;
  d.va_bytes = rounded;
  d.bytes = 0;
  d.persistent = false;
  workspace_id_ = table_.add_object(d);
  workspace_va_bytes_ = rounded;
  return workspace_id_;
}

int PagedRuntime::find_object(ObjectClass kind, int owner_kind, int owner_index, int part) const {
  const auto it = key_to_id_.find({uint8_t(kind), owner_kind, owner_index, part});
  return it == key_to_id_.end() ? -1 : it->second;
}

void PagedRuntime::load_plan(const flyx_resource_plan* plan) {
  if (!plan) {
    lists_ = {};
    manifest_to_table_.clear();
    has_plan_ = false;
    return;
  }
  if (plan->struct_size != sizeof(flyx_resource_plan)) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: unexpected flyx_resource_plan struct_size");
  }

  manifest_to_table_.assign(plan->n_objects, -1);
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& fo = plan->objects[i];
    const auto kind = static_cast<ObjectClass>(fo.kind);
    const ObjKey key{uint8_t(kind), fo.owner_kind, fo.owner_index, fo.part};
    auto it = key_to_id_.find(key);
    int tid = -1;
    if (it == key_to_id_.end()) {
      ObjectDesc d;
      d.name = fo.name ? fo.name : "";
      d.kind = kind;
      d.owner_kind = fo.owner_kind;
      d.owner_index = fo.owner_index;
      d.part = fo.part;
      d.slices = std::max<int>(fo.slices, 1);
      d.persistent = fo.persistent != 0;
      d.bytes = size_t(fo.bytes);
      d.va_bytes = size_t(std::max(fo.max_bytes, fo.bytes));
      tid = table_.add_object(d);
      key_to_id_.emplace(key, tid);
    } else {
      tid = it->second;
      if (size_t(fo.bytes) <= table_.get(tid).va_bytes) {
        table_.set_logical_bytes(tid, size_t(fo.bytes));
      }
    }
    if (fo.id >= 0 && uint32_t(fo.id) < manifest_to_table_.size()) {
      manifest_to_table_[size_t(fo.id)] = tid;
    } else {
      manifest_to_table_[i] = tid;
    }
  }

  // Ensure the shared fixed-VA workspace object covers the plan's max workspace bytes.
  size_t max_ws = size_t(plan->max_workspace_bytes);
  for (uint32_t i = 0; i < plan->n_steps; ++i) {
    max_ws = std::max(max_ws, size_t(plan->steps[i].workspace_bytes));
  }
  if (max_ws > 0 && workspace_id_ < 0) {
    ensure_workspace_va(max_ws);
  }

  auto translate = [&](const flyx_res_piece& fp) -> StepPiece {
    StepPiece sp;
    sp.object = (fp.object >= 0 && size_t(fp.object) < manifest_to_table_.size()) ? manifest_to_table_[size_t(fp.object)]
                                                                                  : -1;
    sp.slice = fp.slice;
    sp.bytes = size_t(fp.bytes);
    sp.offset = size_t(fp.offset);
    return sp;
  };

  lists_ = {};
  lists_.workspace_object = workspace_id_;
  lists_.pull_before_first.reserve(plan->n_pull_before_first);
  for (uint32_t i = 0; i < plan->n_pull_before_first; ++i) {
    lists_.pull_before_first.push_back(translate(plan->pull_before_first[i]));
  }

  lists_.steps.reserve(plan->n_steps);
  for (uint32_t i = 0; i < plan->n_steps; ++i) {
    const flyx_res_step& fs = plan->steps[i];
    StepEntry e;
    e.kind = fs.kind;
    e.visit = fs.visit;
    e.physical_layer = fs.physical_layer;
    e.chunk = fs.chunk;
    e.slice = fs.slice;
    e.rows = fs.rows;
    e.workspace_bytes = size_t(fs.workspace_bytes);
    auto copy_range = [&](uint32_t off, uint32_t cnt, std::vector<StepPiece>* dst) {
      if (cnt == 0) return;
      if (uint64_t(off) + uint64_t(cnt) > plan->n_pieces)
        throw std::out_of_range("paged PagedRuntime::load_plan: piece range out of bounds");
      dst->reserve(cnt);
      for (uint32_t k = 0; k < cnt; ++k) dst->push_back(translate(plan->pieces[off + k]));
    };
    copy_range(fs.pull_offset, fs.pull_count, &e.pull_for_next);
    copy_range(fs.write_back_offset, fs.write_back_count, &e.write_back);
    copy_range(fs.release_offset, fs.release_count, &e.release);
    lists_.steps.push_back(std::move(e));
  }

  peak_bytes_ = plan->peak_bytes;
  plan_rows_ = plan->rows;
  plan_sub_rows_ = plan->sub_rows;
  plan_order_ = plan->order;
  has_plan_ = true;
}

int PagedRuntime::find_step(int kind, int visit, int slice, size_t start_from) const {
  for (size_t i = start_from; i < lists_.steps.size(); ++i) {
    const auto& s = lists_.steps[i];
    if (s.kind == kind && s.visit == visit && s.slice == slice) return int(i);
  }
  return -1;
}

void PagedRuntimeDeleter::operator()(PagedRuntime* p) const noexcept { delete p; }

}  // namespace flyx::cuda::paged
