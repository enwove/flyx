// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/pass_hooks.h"

#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace flyx::cuda::paged {

void PagedPassScope::build_active_lists() {
  const auto& src = m_->paged->lists();
  const auto& objs = m_->paged->objects();
  uint32_t mask = m_->paged->active_classes_mask();
  // When a second concurrent sequence runs a paged pass with its own private KV/ShortConv buffers,
  // exclude kv_exact and recurrent_state from the executor's lists so it cannot overwrite the
  // paged_kv_owner sequence's ObjectTable backing.
  if (seq_ != nullptr) {
    bool owns_kv = true;
    {
      std::lock_guard<std::mutex> slock(m_->active_seqs_mu);
      if (m_->paged_kv_owner != nullptr && m_->paged_kv_owner != seq_) owns_kv = false;
    }
    if (!owns_kv) {
      mask &= ~object_class_bit(ObjectClass::kv_exact);
      mask &= ~object_class_bit(ObjectClass::recurrent_state);
    }
  }
  auto filter = [&](const std::vector<StepPiece>& in, std::vector<StepPiece>* out) {
    out->clear();
    for (const auto& p : in) {
      if (p.object < 0) continue;
      const ObjectRecord& rec = objs.get(p.object);
      // bind_kv.cpp binds only target visit K/V planes (FLYX_RES_OWNER_VISIT); drafter K/V stays in the
      // session's own arena and has no host backing in ObjectTable.
      if (rec.kind == ObjectClass::kv_exact && rec.owner_kind != FLYX_RES_OWNER_VISIT) continue;
      if ((mask & object_class_bit(rec.kind)) != 0) {
        out->push_back(p);
      }
    }
  };
  active_lists_ = {};
  active_lists_.pull_ahead = src.pull_ahead;  // the executor ring must match the walk's emission depth (M-1/fixes)
  active_lists_.stage_ahead = src.stage_ahead;
  active_lists_.workspace_object =
      (mask & object_class_bit(ObjectClass::workspace)) != 0 ? src.workspace_object : -1;
  filter(src.pull_before_first, &active_lists_.pull_before_first);
  filter(src.stage_before_first, &active_lists_.stage_before_first);
  active_lists_.steps.reserve(src.steps.size());
  for (const auto& st : src.steps) {
    StepEntry e;
    e.kind = st.kind;
    e.visit = st.visit;
    e.physical_layer = st.physical_layer;
    e.chunk = st.chunk;
    e.slice = st.slice;
    e.rows = st.rows;
    e.workspace_bytes = st.workspace_bytes;
    filter(st.pull_for_next, &e.pull_for_next);
    filter(st.allocate, &e.allocate);
    filter(st.write_back, &e.write_back);
    filter(st.release, &e.release);
    filter(st.release_host, &e.release_host);
    filter(st.stage, &e.stage);
    active_lists_.steps.push_back(std::move(e));
  }
}

PagedPassScope::PagedPassScope(flyx_bmodel* m, cudaStream_t st, int pass_rows, int sub_rows, bool layer_major,
                               bool active, bool release_on_exit, flyx_seq* seq, bool aligned_slices)
    : m_(m), seq_(seq), st_(st), pass_rows_(pass_rows), active_(active), release_on_exit_(release_on_exit) {
  if (!active_ || !m_) return;
  if (m_->paged) {
    start_exec_vmm_ = m_->paged->executor().stats().vmm;
    const bool plan_matches =
        aligned_slices && m_->paged->has_plan() && !m_->paged->lists().steps.empty() &&
        m_->paged->plan_rows() == pass_rows &&
        ((layer_major && m_->paged->plan_order() == 1 && m_->paged->plan_sub_rows() == sub_rows) ||
         (layer_major && sub_rows >= pass_rows && m_->paged->plan_order() == 0) ||
         (!layer_major && (m_->paged->plan_order() == 0 ||
                           (m_->paged->plan_order() == 1 && m_->paged->plan_sub_rows() >= pass_rows))));
    if (plan_matches && !m_->paged->executor().in_pass()) {
      build_active_lists();
      m_->paged->executor().start_pass(active_lists_, st_, /*time_events=*/m_->verbose != 0);
      plan_active_ = true;
    } else if (seq) {
      // No matching published plan (load calibration's scratch sequence or unaligned multi-slice cut): map the
      // bound caches' ranges directly (bind_kv.h) and hold them until the next load_plan, as the workspace direct
      // path below maps its VA. The step executor stays out of it.
      direct_kv_ = ensure_direct_kv_mapped(m_, seq, st_);
    }
  }
}

void PagedPassScope::attach_row_states(ResState* states, const int* slice_first_rows, const int* slice_rows,
                                       int count) {
  if (!active_ || !m_ || !states || !slice_first_rows || !slice_rows || count <= 0) return;
  if (!has_paged_row_results(m_) || !resolve_paged_hidden_objects(m_, /*chunk=*/0, &hidden_ids_)) {
    if (m_->need.max_bank > 0) {
      throw std::logic_error(
          "PagedPassScope::attach_row_states: banked model requires published row_result objects in ObjectTable "
          "(prefill carried row-bank slabs are deleted; publish the load/prefill resource manifest first)");
    }
    return;
  }

  const size_t row_bytes = size_t(m_->hidden) * sizeof(float);
  row_states_.assign(size_t(count), PagedRowState{});
  attached_states_.resize(size_t(count), nullptr);
  slice_offsets_.resize(size_t(count), 0);
  slice_bytes_.resize(size_t(count), 0);
  for (int j = 0; j < count; ++j) {
    attached_states_[size_t(j)] = &states[j];
    slice_offsets_[size_t(j)] = size_t(slice_first_rows[j]) * row_bytes;
    slice_bytes_[size_t(j)] = size_t(slice_rows[j]) * row_bytes;
    states[j].paged_rows = &row_states_[size_t(j)];
  }

  if (!plan_active_) {
    // No matching published plan (direct api->prefill, calibration scratch, or unaligned multi-slice cut): map
    // hidden[0..V] directly on their fixed VAs for this pass and release them on pass exit.
    const size_t total_bytes = size_t(pass_rows_) * row_bytes;
    if (total_bytes == 0) return;
    auto& objs = m_->paged->objects();
    direct_row_bytes_ = total_bytes;
    direct_row_objs_.reserve(hidden_ids_.size());
    for (int tid : hidden_ids_) {
      if (tid < 0) continue;
      objs.acquire_device_range(tid, 0, total_bytes, &direct_vmm_);
      direct_row_objs_.push_back(tid);
    }
  }
}

void PagedPassScope::bind_row_step(int kind, int visit, int slice, bool need_loop, Pass* p) {
  if (!rows_active() || !p || !p->res || slice < 0 || size_t(slice) >= row_states_.size()) return;
  rebind_step_row_pointers(m_, kind, visit, hidden_ids_, slice_offsets_[size_t(slice)], slice_bytes_[size_t(slice)],
                           need_loop, p->res, &p->v.b);
}

void PagedPassScope::restore_and_release_rows() noexcept {
  for (size_t j = 0; j < attached_states_.size(); ++j) {
    if (!attached_states_[j]) continue;
    try {
      restore_fixed_row_pointers(m_, attached_states_[j], slice_offsets_[j]);
    } catch (...) {
    }
    attached_states_[j]->paged_rows = nullptr;
  }
  attached_states_.clear();
  if (!direct_row_objs_.empty() && m_ && m_->paged) {
    if (st_) (void)cudaStreamSynchronize(st_);
    auto& objs = m_->paged->objects();
    for (auto it = direct_row_objs_.rbegin(); it != direct_row_objs_.rend(); ++it) {
      try {
        objs.release_device_range(*it, 0, direct_row_bytes_, &direct_vmm_);
      } catch (...) {
      }
    }
    direct_row_objs_.clear();
    direct_row_bytes_ = 0;
  }
}

PagedPassScope::~PagedPassScope() {
  if (!active_ || !m_) return;
  try {
    if (plan_active_ && m_->paged) {
      if (active_step_ >= 0) {
        m_->paged->executor().abort_pass();
      } else {
        try {
          m_->paged->executor().finish_pass();
        } catch (const std::exception& e) {
          // finish_pass refuses loudly when the lists left acquisitions unreleased (M-2); a scope-guard
          // destructor cannot propagate that, so surface it on stderr before aborting the remnants.
          std::fprintf(stderr, "flyx-cuda: paged pass finish refused: %s\n", e.what());
          m_->paged->executor().abort_pass();
        }
      }
      if (seq_) restore_fixed_kv_pointers(m_, seq_);
      if (has_paged_weights(m_)) restore_fixed_weight_pointers(m_, st_);
      restore_and_release_rows();
      // trim(0) releases only idle unlent granules; never gate on !has_paged_weights or lent==0
      // or transient pass granules stay stranded in the pool after a temporary pass exits.
      if (release_on_exit_) {
        m_->paged->device_pool().trim(0, &direct_vmm_);
      }
    } else {
      restore_and_release_rows();
      unmap_prefill_workspace(m_, st_, release_on_exit_);
    }

    if (m_->verbose && m_->paged) {
      const auto& ev = m_->paged->executor().stats().vmm;
      const uint64_t maps = (ev.map_calls - start_exec_vmm_.map_calls) + direct_vmm_.map_calls;
      const uint64_t unmaps = (ev.unmap_calls - start_exec_vmm_.unmap_calls) + direct_vmm_.unmap_calls;
      const uint64_t acc = (ev.access_calls - start_exec_vmm_.access_calls) + direct_vmm_.access_calls;
      const uint64_t creates = (ev.create_calls - start_exec_vmm_.create_calls) + direct_vmm_.create_calls;
      const uint64_t m_g = (ev.map_granules - start_exec_vmm_.map_granules) + direct_vmm_.map_granules;
      const uint64_t u_g = (ev.unmap_granules - start_exec_vmm_.unmap_granules) + direct_vmm_.unmap_granules;
      const double map_ms = (ev.map_ms - start_exec_vmm_.map_ms) + direct_vmm_.map_ms;
      const double unmap_ms = (ev.unmap_ms - start_exec_vmm_.unmap_ms) + direct_vmm_.unmap_ms;
      const double acc_ms = (ev.access_ms - start_exec_vmm_.access_ms) + direct_vmm_.access_ms;
      const double create_ms = (ev.create_ms - start_exec_vmm_.create_ms) + direct_vmm_.create_ms;
      if (maps || unmaps || acc || creates || plan_active_) {
        std::fprintf(stderr,
                     "flyx-cuda: paged pass (%s): steps=%zu maps=%llu (%llu g, %.3f ms) unmaps=%llu (%llu g, %.3f ms) "
                     "access=%llu (%.3f ms) creates=%llu (%.3f ms) total_vmm=%.3f ms pass_peak_ws=%.1f MiB "
                     "arena=%.1f MiB pass_peak_lent=%.1f MiB direct_grows=%llu pool_peak_lent=%.1f MiB\n",
                     plan_active_ ? "manifest" : "direct", cursor_, (unsigned long long)maps, (unsigned long long)m_g,
                     map_ms, (unsigned long long)unmaps, (unsigned long long)u_g, unmap_ms, (unsigned long long)acc,
                     acc_ms, (unsigned long long)creates, create_ms, map_ms + unmap_ms + acc_ms + create_ms,
                     double(pass_peak_ws_bytes_) / double(1 << 20),
                     double(m_->paged->stream_arena_mapped_bytes()) / double(1 << 20),
                     double(pass_peak_lent_bytes_) / double(1 << 20), (unsigned long long)direct_grows_,
                     double(m_->paged->device_pool().peak_lent_bytes()) / double(1 << 20));
      }
    }
  } catch (...) {
    if (plan_active_ && m_->paged) m_->paged->executor().abort_pass();
    if (plan_active_ && seq_) restore_fixed_kv_pointers(m_, seq_);
    if (plan_active_ && has_paged_weights(m_)) {
      try {
        restore_fixed_weight_pointers(m_, st_);
      } catch (...) {
      }
    }
    restore_and_release_rows();
  }
}

void PagedPassScope::refresh_ws_base(size_t prev_mapped) {
  if (!m_ || !m_->paged || m_->paged->workspace_object() < 0) return;
  const auto& rec = m_->paged->objects().get(m_->paged->workspace_object());
  if (rec.mapped_bytes != prev_mapped) {
    last_zeroed_sc_ = nullptr;  // newly mapped pages may hold non-zero contents
  }
  if (rec.mapped_bytes > pass_peak_ws_bytes_) pass_peak_ws_bytes_ = rec.mapped_bytes;
  const size_t lent = m_->paged->device_pool().lent_bytes();
  if (lent > pass_peak_lent_bytes_) pass_peak_lent_bytes_ = lent;
  base_ = rec.device_ptr();
}

uint8_t* PagedPassScope::begin_step(int kind, int visit, int slice, size_t min_ws_bytes) {
  if (!active_) return nullptr;
  const size_t prev_mapped = (m_->paged && m_->paged->workspace_object() >= 0)
                                 ? m_->paged->objects().get(m_->paged->workspace_object()).mapped_bytes
                                 : 0;
  if (plan_active_) {
    const auto& steps = active_lists_.steps;
    if (cursor_ < steps.size() && steps[cursor_].kind == kind && steps[cursor_].visit == visit &&
        steps[cursor_].slice == slice) {
      const size_t step_idx = cursor_;
      m_->paged->executor().begin_step(step_idx);
      active_step_ = int(step_idx);
      ++cursor_;
      const int ws_id = m_->paged->workspace_object();
      const size_t mapped = ws_id >= 0 ? m_->paged->objects().get(ws_id).mapped_bytes : 0;
      if (min_ws_bytes > mapped) {
        ++direct_grows_;
        m_->paged->objects().map_device(ws_id, min_ws_bytes, &direct_vmm_);
      }
      refresh_ws_base(prev_mapped);
      // Refresh this step's paged K/V, ShortConv, and streamed weight pointers (expert_group dev_bases +
      // paged_groups, dense_weights, embed_weights, head_weights) from ObjectTable so kernels read the
      // active streaming-arena addresses (or fixed VA when resident).
      if (seq_ && kind == FLYX_RES_STEP_LAYER && visit >= 0) {
        rebind_step_kv_pointers(m_, seq_, visit);
      }
      if (has_paged_weights(m_)) {
        const int phys = steps[step_idx].physical_layer >= 0 ? steps[step_idx].physical_layer : visit;
        rebind_step_weight_pointers(m_, kind, phys, st_);
      }
      // A recurrent_state range the walk allocated (no host copy precedes it) starts as the zero state
      // the old arena allocation was memset to: the first ShortConv rows read that history. Zeroing is
      // this step's binding, on the compute stream ahead of the step's kernels.
      if (st_)
        for (const StepPiece& piece : steps[step_idx].allocate) {
          const ObjectRecord& rec = m_->paged->objects().get(piece.object);
          if (rec.kind == ObjectClass::recurrent_state && piece.bytes > 0) {
            uint8_t* dst = m_->paged->objects().current_device_ptr(piece.object, piece.offset, piece.bytes);
            CK(cudaMemsetAsync(dst, 0, piece.bytes, st_));
          }
        }
      return base_;
    }
    if (has_paged_weights(m_) || rows_active()) {
      throw std::logic_error("PagedPassScope::begin_step: step mismatch at cursor=" + std::to_string(cursor_) +
                             " (expected kind=" + std::to_string(kind) + " visit=" + std::to_string(visit) +
                             " slice=" + std::to_string(slice) + ")");
    }
  }
  base_ = map_prefill_workspace(m_, min_ws_bytes, st_);
  refresh_ws_base(prev_mapped);
  return base_;
}

void PagedPassScope::end_step() {
  if (!active_ || !plan_active_ || active_step_ < 0) return;
  const size_t idx = size_t(active_step_);
  active_step_ = -1;
  m_->paged->executor().end_step(idx);
}

uint8_t* PagedPassScope::map_workspace_only(size_t bytes) {
  if (!active_) return nullptr;
  const size_t prev_mapped = (m_->paged && m_->paged->workspace_object() >= 0)
                                 ? m_->paged->objects().get(m_->paged->workspace_object()).mapped_bytes
                                 : 0;
  if (plan_active_ && m_->paged && m_->paged->workspace_object() >= 0) {
    const int ws_id = m_->paged->workspace_object();
    // Grow-only: this helper backs carve extents inside an open step, so it must never shrink the mapping under
    // buffers the step already carved (the next begin_step resizes to the manifest size anyway).
    const size_t target = std::max(vmm::round_up(bytes, m_->paged->objects().granule()), prev_mapped);
    if (target < prev_mapped && st_) CK(cudaStreamSynchronize(st_));
    m_->paged->objects().map_device(ws_id, target, &direct_vmm_);
    refresh_ws_base(prev_mapped);
    return base_;
  }
  base_ = map_prefill_workspace(m_, bytes, st_);
  refresh_ws_base(prev_mapped);
  return base_;
}

void PagedPassScope::bind_op(const flyx_bmodel* m, int R, int enclosing_rows, WorkspaceOpKind kind, bool is_global,
                             bool has_loop, int moe_experts, Pass* p) {
  if (!active_) return;
  carve_prefill_workspace(m, R, enclosing_rows, kind, is_global, has_loop, moe_experts, base_, &p->v.b);
  p->v.L.scratch = &p->v.b.scratch;
  if (p->v.b.scratch.row_scale && p->v.b.scratch.row_scale != last_zeroed_sc_) {
    zero_workspace_counters(p->v.b.scratch, st_);
    last_zeroed_sc_ = p->v.b.scratch.row_scale;
  }
}

}  // namespace flyx::cuda::paged
