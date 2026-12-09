// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/bind_rows.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {
namespace {

float* resolve_live_row_ptr(const ObjectTable& objs, int tid, size_t slice_offset_bytes, size_t slice_bytes,
                            const char* role) {
  if (tid < 0) {
    throw std::logic_error(std::string("paged bind_rows: missing ObjectTable id for ") + role);
  }
  const ObjectRecord& rec = objs.get(tid);
  if (slice_bytes > 0 && !objs.device_range_resident_or_bound(tid, slice_offset_bytes, slice_bytes)) {
    throw std::logic_error(std::string("paged bind_rows: ") + role + " ('" + rec.name + "' range [" +
                           std::to_string(slice_offset_bytes) + ", " +
                           std::to_string(slice_offset_bytes + slice_bytes) +
                           ")) is neither bound in the streaming arena nor mapped on its fixed VA");
  }
  return reinterpret_cast<float*>(objs.current_device_ptr(tid, slice_offset_bytes, slice_bytes));
}

float* fixed_row_ptr(const ObjectTable& objs, int tid, size_t slice_offset_bytes) {
  if (tid < 0) return nullptr;
  const ObjectRecord& rec = objs.get(tid);
  if (!rec.fixed_device_ptr() || slice_offset_bytes > rec.va_bytes) return nullptr;
  return reinterpret_cast<float*>(rec.fixed_device_ptr() + slice_offset_bytes);
}

}  // namespace

bool has_paged_row_results(const flyx_bmodel* m) {
  if (!m || !m->paged) return false;
  if ((m->paged->active_classes_mask() & object_class_bit(ObjectClass::row_result)) == 0) return false;
  const auto& objs = m->paged->objects();
  for (size_t id = 0; id < objs.size(); ++id) {
    const auto& rec = objs.get(int(id));
    if (rec.active && rec.kind == ObjectClass::row_result) return true;
  }
  return false;
}

bool resolve_paged_hidden_objects(const flyx_bmodel* m, int chunk, std::vector<int>* hidden_ids) {
  if (!hidden_ids) return false;
  hidden_ids->clear();
  if (!m || !m->paged) return false;
  const auto& objs = m->paged->objects();
  // Mode A (models/inkling2/model_tree.cpp:1047): part_stride == 2, hidden[0..V] sit at part == chunk * 2.
  const int want_part = chunk * 2;
  int embed_id = -1;
  int max_visit = -1;
  for (size_t id = 0; id < objs.size(); ++id) {
    const auto& rec = objs.get(int(id));
    if (!rec.active || rec.kind != ObjectClass::row_result || rec.part != want_part) continue;
    if (rec.owner_kind == FLYX_RES_OWNER_MODEL && rec.owner_index == 0) {
      embed_id = int(id);
    } else if (rec.owner_kind == FLYX_RES_OWNER_VISIT && rec.owner_index >= 0) {
      max_visit = std::max(max_visit, rec.owner_index);
    }
  }
  if (embed_id < 0 || max_visit < 0) return false;
  hidden_ids->assign(size_t(max_visit + 2), -1);
  (*hidden_ids)[0] = embed_id;
  for (size_t id = 0; id < objs.size(); ++id) {
    const auto& rec = objs.get(int(id));
    if (rec.active && rec.kind == ObjectClass::row_result && rec.part == want_part &&
        rec.owner_kind == FLYX_RES_OWNER_VISIT && rec.owner_index >= 0 &&
        size_t(rec.owner_index + 1) < hidden_ids->size()) {
      (*hidden_ids)[size_t(rec.owner_index + 1)] = int(id);
    }
  }
  return true;
}

void bind_paged_rows(flyx_bmodel* /*m*/) {
  // Row results are transient activations produced during a prefill pass (no load-time contents to copy into
  // resident pins; PagedRuntime already maps/pins any Keep::resident row_result objects at load_plan, and
  // rebind_step_row_pointers resolves resident fixed VAs and streamed arena addresses at every step).
}

void rebind_step_row_pointers(const flyx_bmodel* m, int step_kind, int visit, std::span<const int> hidden_ids,
                              size_t slice_offset_bytes, size_t slice_bytes, bool need_loop, ResState* res,
                              RowBufs* bufs) {
  if (!m || !m->paged || !res || !res->paged_rows) return;
  const ObjectTable& objs = m->paged->objects();
  PagedRowState* pr = res->paged_rows;

  if (step_kind == FLYX_RES_STEP_EMBED) {
    if (hidden_ids.empty() || hidden_ids[0] < 0) {
      throw std::logic_error("paged rebind_step_row_pointers: missing hidden[0] object for embed step");
    }
    pr->x_cur_obj = hidden_ids[0];
    pr->visit_out_obj = -1;
    pr->visit_out = nullptr;
    pr->loop_bank_out = nullptr;
    pr->res_ptrs = {};
    pr->loop_ptrs = {};
    float* x0 = resolve_live_row_ptr(objs, pr->x_cur_obj, slice_offset_bytes, slice_bytes, "embed output");
    res->x_cur = x0;
    if (bufs) bufs->x = x0;
    return;
  }

  if (step_kind == FLYX_RES_STEP_LAYER) {
    if (visit < 0 || size_t(visit + 1) >= hidden_ids.size()) {
      throw std::out_of_range("paged rebind_step_row_pointers: visit " + std::to_string(visit) +
                              " out of hidden_ids range (" + std::to_string(hidden_ids.size()) + ")");
    }
    float* x_in = resolve_live_row_ptr(objs, pr->x_cur_obj, slice_offset_bytes, slice_bytes, "layer input x_cur");
    res->x_cur = x_in;
    if (bufs) bufs->x = x_in;

    pr->visit_out_obj = hidden_ids[size_t(visit + 1)];
    pr->visit_out = resolve_live_row_ptr(objs, pr->visit_out_obj, slice_offset_bytes, slice_bytes, "layer visit_out");

    pr->res_ptrs = {};
    for (int k = 0; k < res->res_n; ++k) {
      pr->res_ptrs.ptr[k] =
          resolve_live_row_ptr(objs, pr->res_objs[k], slice_offset_bytes, slice_bytes, "AttnRes bank entry");
    }

    // Only resolve cross-pass loop bank pointers on visits that actually read them (active_loop_rank > 0):
    // coda visits keep the stale loop_n counter from the last loop pass while the walk has already released
    // the loop bank objects from the streaming arena.
    pr->loop_ptrs = {};
    pr->loop_bank_out = nullptr;
    if (need_loop) {
      if (pr->loop_bank_out_obj >= 0) {
        pr->loop_bank_out =
            resolve_live_row_ptr(objs, pr->loop_bank_out_obj, slice_offset_bytes, slice_bytes, "loop_bank_out");
      }
      for (int k = 0; k < res->loop_n; ++k) {
        pr->loop_ptrs.ptr[k] =
            resolve_live_row_ptr(objs, pr->loop_objs[k], slice_offset_bytes, slice_bytes, "loop bank entry");
      }
    }
    return;
  }

  if (step_kind == FLYX_RES_STEP_HEAD) {
    float* x_in = resolve_live_row_ptr(objs, pr->x_cur_obj, slice_offset_bytes, slice_bytes, "head input x_cur");
    res->x_cur = x_in;
    if (bufs) bufs->x = x_in;
    pr->visit_out_obj = -1;
    pr->visit_out = nullptr;
    pr->loop_bank_out = nullptr;
    pr->loop_ptrs = {};
    pr->res_ptrs = {};
    for (int k = 0; k < res->res_n; ++k) {
      pr->res_ptrs.ptr[k] =
          resolve_live_row_ptr(objs, pr->res_objs[k], slice_offset_bytes, slice_bytes, "head AttnRes bank entry");
    }
  }
}

void restore_fixed_row_pointers(const flyx_bmodel* m, ResState* res, size_t slice_offset_bytes, RowBufs* bufs) {
  if (!m || !m->paged || !res || !res->paged_rows) return;
  const ObjectTable& objs = m->paged->objects();
  PagedRowState* pr = res->paged_rows;
  res->x_cur = fixed_row_ptr(objs, pr->x_cur_obj, slice_offset_bytes);
  if (bufs) bufs->x = res->x_cur;
  pr->visit_out = fixed_row_ptr(objs, pr->visit_out_obj, slice_offset_bytes);
  pr->loop_bank_out = fixed_row_ptr(objs, pr->loop_bank_out_obj, slice_offset_bytes);
  pr->res_ptrs = {};
  for (int k = 0; k < res->res_n && k < kPagedBankMaxStates; ++k) {
    pr->res_ptrs.ptr[k] = fixed_row_ptr(objs, pr->res_objs[k], slice_offset_bytes);
  }
  pr->loop_ptrs = {};
  for (int k = 0; k < res->loop_n && k < kPagedBankMaxStates; ++k) {
    pr->loop_ptrs.ptr[k] = fixed_row_ptr(objs, pr->loop_objs[k], slice_offset_bytes);
  }
}

bool ProbeRowGuard::init(flyx_bmodel* m, int rows, int res_depth, int loop_depth, PagedRowState* row_state,
                         float** x_cur_out, cudaStream_t st) {
  if (!m || !row_state || !x_cur_out || rows <= 0) return false;
  if (!has_paged_row_results(m) && m->need.max_bank == 0) return false;

  const size_t slice_bytes = size_t(rows) * size_t(m->hidden) * sizeof(float);
  // Need: x_cur, visit_out, plus bank entries for res_depth and loop_depth + 1 (loop_bank_out).
  const int bank_need = std::max(res_depth, loop_depth + 1);

  std::vector<int> hidden_ids;
  if (has_paged_row_results(m) && resolve_paged_hidden_objects(m, /*chunk=*/0, &hidden_ids)) {
    const int total_need = std::min(int(hidden_ids.size()), 2 + bank_need);
    if (total_need < 2) return false;
    m_ = m;
    st_ = st;
    mapped_bytes_ = slice_bytes;
    auto& objs = m->paged->objects();
    mapped_ids_.clear();
    mapped_ids_.reserve(size_t(total_need));
    for (int k = 0; k < total_need; ++k) {
      const int tid = hidden_ids[size_t(k)];
      if (tid < 0) continue;
      const auto& rec = objs.get(tid);
      if (slice_bytes > rec.va_bytes) return false;
      objs.acquire_device_range(tid, 0, slice_bytes);
      mapped_ids_.push_back(tid);
      CK(cudaMemsetAsync(rec.fixed_device_ptr(), 0x3d, slice_bytes, st));
    }
    if (mapped_ids_.size() < 2) return false;

    *row_state = PagedRowState{};
    row_state->x_cur_obj = mapped_ids_[0];
    row_state->visit_out_obj = mapped_ids_[1];
    row_state->prelude_cur_obj = mapped_ids_[0];
    float* x0 = fixed_row_ptr(objs, mapped_ids_[0], 0);
    float* x1 = fixed_row_ptr(objs, mapped_ids_[1], 0);
    *x_cur_out = x0;
    row_state->visit_out = x1;
    auto bank_tid = [&](int idx) -> int {
      const size_t slot = mapped_ids_.size() > 2 ? (2 + (size_t(idx) % (mapped_ids_.size() - 2))) : 0;
      return mapped_ids_[slot];
    };
    for (int k = 0; k < res_depth && k < kPagedBankMaxStates; ++k) {
      const int tid = bank_tid(k);
      row_state->res_objs[k] = tid;
      row_state->res_ptrs.ptr[k] = fixed_row_ptr(objs, tid, 0);
    }
    for (int k = 0; k < loop_depth && k < kPagedBankMaxStates; ++k) {
      const int tid = bank_tid(k);
      row_state->loop_objs[k] = tid;
      row_state->loop_ptrs.ptr[k] = fixed_row_ptr(objs, tid, 0);
    }
    row_state->loop_bank_out_obj = bank_tid(loop_depth);
    row_state->loop_bank_out = fixed_row_ptr(objs, row_state->loop_bank_out_obj, 0);
    return true;
  }

  // Startup measurement can run before Engine::publish_load_resource_manifest populates ObjectTable;
  // allocate temporary device slices for the probe alone so alloc_rows keeps zero carried-row slab fallback.
  const int total_need = 2 + bank_need;
  const size_t total_bytes = size_mul(size_t(total_need), slice_bytes);
  device_room(total_bytes, device_reserve_floor());
  temp_dev_ = device_malloc(total_bytes);
  m_ = m;
  st_ = st;
  mapped_bytes_ = slice_bytes;
  CK(cudaMemsetAsync(temp_dev_, 0x3d, total_bytes, st));

  auto slice_ptr = [&](int idx) -> float* {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(temp_dev_) + size_t(idx) * slice_bytes);
  };
  *row_state = PagedRowState{};
  *x_cur_out = slice_ptr(0);
  row_state->visit_out = slice_ptr(1);
  for (int k = 0; k < res_depth && k < kPagedBankMaxStates; ++k) row_state->res_ptrs.ptr[k] = slice_ptr(2 + k);
  for (int k = 0; k < loop_depth && k < kPagedBankMaxStates; ++k) row_state->loop_ptrs.ptr[k] = slice_ptr(2 + k);
  row_state->loop_bank_out = slice_ptr(2 + loop_depth);
  return true;
}

ProbeRowGuard::~ProbeRowGuard() {
  if (!m_) return;
  if (st_) (void)cudaStreamSynchronize(st_);
  if (temp_dev_) {
    cudaFree(temp_dev_);
    temp_dev_ = nullptr;
  }
  if (m_->paged && !mapped_ids_.empty()) {
    auto& objs = m_->paged->objects();
    for (int tid : mapped_ids_) {
      try {
        objs.release_device_range(tid, 0, mapped_bytes_);
      } catch (...) {
      }
    }
    // trim(0) releases only idle unlent granules; do not leave freed probe row granules stranded
    // when resident objects are mapped.
    m_->paged->device_pool().trim(0);
  }
}

}  // namespace flyx::cuda::paged
