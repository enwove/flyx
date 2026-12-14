// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/regions/paged_row_banks.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/paged/bind_rows.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace flyx::cuda {
namespace {

bool contains_tid(const std::vector<int>& list, int tid) {
  return std::find(list.begin(), list.end(), tid) != list.end();
}

void push_unique_tid(std::vector<int>& list, int tid) {
  if (tid >= 0 && !contains_tid(list, tid)) list.push_back(tid);
}

// The prefill program's taps: (block, slot) -> manifest tap index (the order of the program's distinct taps, each the
// count of MoE/MLP blocks run before it and its flag: the manifest's after_visits and normed), and how many.
int tap_slot_table(const flyx_plan* p, std::unordered_map<int, std::vector<int>>* block_tap_slots) {
  if (block_tap_slots) block_tap_slots->clear();
  if (!p) return 0;
  int moe_done = 0;
  std::vector<std::pair<int, int>> unique_taps;
  for (size_t i = 0; i < p->nodes.size(); ++i) {
    const flyx_node& nd = p->nodes[i];
    const Block* blk = p->block[i];
    if (nd.kind == FLYX_NODE_RUN && blk &&
        (std::holds_alternative<MoeBlock>(*blk) || std::holds_alternative<MlpBlock>(*blk)))
      ++moe_done;
    if (nd.kind != FLYX_NODE_TAP) continue;
    const std::pair<int, int> key{moe_done, nd.arg1};
    int manifest_idx = -1;
    for (size_t t = 0; t < unique_taps.size(); ++t) {
      if (unique_taps[t] == key) {
        manifest_idx = int(t);
        break;
      }
    }
    if (manifest_idx < 0) {
      manifest_idx = int(unique_taps.size());
      unique_taps.push_back(key);
    }
    if (block_tap_slots) {
      auto& slots = (*block_tap_slots)[nd.block];
      if (nd.arg0 >= int(slots.size())) slots.resize(size_t(nd.arg0 + 1), -1);
      slots[size_t(nd.arg0)] = manifest_idx;
    }
  }
  return int(unique_taps.size());
}

// Collect every ObjectTable ID currently reachable from `res` / `pr` for future steps on this slice.
// Any direct-mapped slice NOT in this root set can never be read again by RelAttn, Moe, LOOP_PRELUDE, LOOP_NEXT,
// RES_MIX, HEAD, or TAP, so releasing it after end_step() is exact.
void collect_live_roots(const ResState& res, const PagedRowState& pr, bool include_visit_out, std::vector<int>* out) {
  out->clear();
  push_unique_tid(*out, pr.x_cur_obj);
  push_unique_tid(*out, pr.prelude_cur_obj);
  push_unique_tid(*out, pr.loop_bank_out_obj);
  if (include_visit_out) push_unique_tid(*out, pr.visit_out_obj);
  for (int k = 0; k < res.res_n && k < kPagedBankMaxStates; ++k) push_unique_tid(*out, pr.res_objs[k]);
  for (int k = 0; k < res.prelude_n && k < kPagedBankMaxStates; ++k) push_unique_tid(*out, pr.prelude_objs[k]);
  for (int k = 0; k < res.loop_n && k < kPagedBankMaxStates; ++k) push_unique_tid(*out, pr.loop_objs[k]);
  if (!pr.taps_consumed) {
    for (int tid : pr.tap_obj_ids) push_unique_tid(*out, tid);
  }
}

}  // namespace

bool resolve_attn_res_hidden_objects(const flyx_bmodel* m, int chunk, std::vector<int>* hidden_ids) {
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
    if (!rec.active || rec.kind != paged::ObjectClass::row_result || rec.part != want_part) continue;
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
    if (rec.active && rec.kind == paged::ObjectClass::row_result && rec.part == want_part &&
        rec.owner_kind == FLYX_RES_OWNER_VISIT && rec.owner_index >= 0 &&
        size_t(rec.owner_index + 1) < hidden_ids->size()) {
      (*hidden_ids)[size_t(rec.owner_index + 1)] = int(id);
    }
  }
  return true;
}

void rebind_step_row_pointers(const flyx_bmodel* m, int step_kind, int visit, std::span<const int> hidden_ids,
                              size_t slice_offset_bytes, size_t slice_bytes, bool need_loop, ResState* res,
                              RowBufs* bufs) {
  if (!m || !m->paged || !res || !res->paged_rows) return;
  const paged::ObjectTable& objs = m->paged->objects();
  PagedRowState* pr = res->paged_rows;

  if (step_kind == FLYX_RES_STEP_EMBED) {
    if (hidden_ids.empty()) return;
    if (hidden_ids[0] < 0) {
      throw std::logic_error("paged_row_banks: missing hidden[0] object for embed step");
    }
    pr->x_cur_obj = hidden_ids[0];
    pr->visit_out_obj = -1;
    pr->visit_out = nullptr;
    pr->loop_bank_out = nullptr;
    pr->res_ptrs = {};
    pr->loop_ptrs = {};
    float* x0 = paged::resolve_live_row_ptr(objs, pr->x_cur_obj, slice_offset_bytes, slice_bytes, "embed output");
    res->x_cur = x0;
    if (bufs) bufs->x = x0;
    return;
  }

  if (step_kind == FLYX_RES_STEP_LAYER) {
    if (hidden_ids.empty()) return;
    if (visit < 0 || size_t(visit + 1) >= hidden_ids.size()) {
      throw std::out_of_range("paged_row_banks: visit " + std::to_string(visit) + " out of hidden_ids range (" +
                              std::to_string(hidden_ids.size()) + ")");
    }
    float* x_in = paged::resolve_live_row_ptr(objs, pr->x_cur_obj, slice_offset_bytes, slice_bytes, "layer input x_cur");
    res->x_cur = x_in;
    if (bufs) bufs->x = x_in;

    pr->visit_out_obj = hidden_ids[size_t(visit + 1)];
    pr->visit_out =
        paged::resolve_live_row_ptr(objs, pr->visit_out_obj, slice_offset_bytes, slice_bytes, "layer visit_out");

    pr->res_ptrs = {};
    for (int k = 0; k < res->res_n; ++k) {
      pr->res_ptrs.ptr[k] =
          paged::resolve_live_row_ptr(objs, pr->res_objs[k], slice_offset_bytes, slice_bytes, "AttnRes bank entry");
    }

    // Only resolve cross-pass loop bank pointers on visits that actually read them (active_loop_rank > 0):
    // coda visits keep the stale loop_n counter from the last loop pass while the walk has already released
    // the loop bank objects from the streaming arena.
    pr->loop_ptrs = {};
    pr->loop_bank_out = nullptr;
    if (need_loop) {
      if (pr->loop_bank_out_obj >= 0) {
        pr->loop_bank_out =
            paged::resolve_live_row_ptr(objs, pr->loop_bank_out_obj, slice_offset_bytes, slice_bytes, "loop_bank_out");
      }
      for (int k = 0; k < res->loop_n; ++k) {
        pr->loop_ptrs.ptr[k] =
            paged::resolve_live_row_ptr(objs, pr->loop_objs[k], slice_offset_bytes, slice_bytes, "loop bank entry");
      }
    }
    return;
  }

  if (step_kind == FLYX_RES_STEP_HEAD) {
    if (hidden_ids.empty()) return;
    float* x_in = paged::resolve_live_row_ptr(objs, pr->x_cur_obj, slice_offset_bytes, slice_bytes, "head input x_cur");
    res->x_cur = x_in;
    if (bufs) bufs->x = x_in;
    pr->visit_out_obj = -1;
    pr->visit_out = nullptr;
    pr->loop_bank_out = nullptr;
    pr->loop_ptrs = {};
    pr->res_ptrs = {};
    for (int k = 0; k < res->res_n; ++k) {
      pr->res_ptrs.ptr[k] =
          paged::resolve_live_row_ptr(objs, pr->res_objs[k], slice_offset_bytes, slice_bytes, "head AttnRes bank entry");
    }
    return;
  }

  if (step_kind == FLYX_RES_STEP_DRAFTER_CONTEXT || step_kind == FLYX_RES_STEP_DRAFTER_ROUND) {
    // The slice's rows the taps hold (a slice before them opens no context step: its tap_bytes 0, no pointer).
    pr->tap_ptrs.assign(pr->tap_obj_ids.size(), nullptr);
    if (pr->tap_bytes == 0) return;
    for (size_t t = 0; t < pr->tap_obj_ids.size(); ++t) {
      pr->tap_ptrs[t] = paged::resolve_live_row_ptr(objs, pr->tap_obj_ids[t], pr->tap_offset_bytes, pr->tap_bytes,
                                                    "feature_tap_read");
    }
  }
}

void restore_fixed_row_pointers(const flyx_bmodel* m, ResState* res, size_t slice_offset_bytes, RowBufs* bufs) {
  if (!m || !m->paged || !res || !res->paged_rows) return;
  const paged::ObjectTable& objs = m->paged->objects();
  PagedRowState* pr = res->paged_rows;
  if (pr->x_cur_obj >= 0) {
    res->x_cur = paged::fixed_row_ptr(objs, pr->x_cur_obj, slice_offset_bytes);
    if (bufs) bufs->x = res->x_cur;
  }
  pr->visit_out = paged::fixed_row_ptr(objs, pr->visit_out_obj, slice_offset_bytes);
  pr->loop_bank_out = paged::fixed_row_ptr(objs, pr->loop_bank_out_obj, slice_offset_bytes);
  pr->res_ptrs = {};
  for (int k = 0; k < res->res_n && k < kPagedBankMaxStates; ++k) {
    pr->res_ptrs.ptr[k] = paged::fixed_row_ptr(objs, pr->res_objs[k], slice_offset_bytes);
  }
  pr->loop_ptrs = {};
  for (int k = 0; k < res->loop_n && k < kPagedBankMaxStates; ++k) {
    pr->loop_ptrs.ptr[k] = paged::fixed_row_ptr(objs, pr->loop_objs[k], slice_offset_bytes);
  }
  for (size_t t = 0; t < pr->tap_ptrs.size() && t < pr->tap_obj_ids.size(); ++t) {
    pr->tap_ptrs[t] = pr->tap_bytes ? paged::fixed_row_ptr(objs, pr->tap_obj_ids[t], pr->tap_offset_bytes) : nullptr;
  }
}

std::vector<const float*> PagedRowState::taps_for_block(int block_idx) const {
  if (tap_ptrs.empty() || !block_tap_slots) return {};
  const auto it = block_tap_slots->find(block_idx);
  if (it == block_tap_slots->end()) {
    throw std::out_of_range("paged_row_banks: missing tap slot table for block " + std::to_string(block_idx));
  }
  std::vector<const float*> out;
  out.reserve(it->second.size());
  for (int manifest_idx : it->second) {
    if (manifest_idx < 0 || size_t(manifest_idx) >= tap_ptrs.size()) {
      throw std::out_of_range("paged_row_banks: tap manifest index out of range");
    }
    out.push_back(tap_ptrs[size_t(manifest_idx)]);
  }
  return out;
}

PagedTapWindow paged_tap_window(const flyx_bmodel* m, const flyx_seq* s, const flyx_plan* p, int pass_rows,
                                int plan_chunk) {
  PagedTapWindow w;
  w.rows = pass_rows;
  if (!m || !m->paged || !p || pass_rows <= 0 || !paged::has_paged_feature_taps(m)) return w;
  const int taps = tap_slot_table(p, nullptr);
  if (taps <= 0) return w;
  const int chunk = plan_chunk >= 0 ? plan_chunk : 0;
  const auto& objs = m->paged->objects();
  std::vector<int> ids(size_t(taps), -1);
  const int part_lo = chunk * taps, part_hi = part_lo + taps;
  for (size_t id = 0; id < objs.size(); ++id) {
    const auto& rec = objs.get(int(id));
    if (!rec.active || rec.kind != paged::ObjectClass::feature_tap) continue;
    if (rec.part >= part_lo && rec.part < part_hi) ids[size_t(rec.part - part_lo)] = int(id);
  }
  for (int t = 0; t < taps; ++t)
    if (ids[size_t(t)] < 0)
      throw std::logic_error("paged_tap_window: missing feature_tap slot " + std::to_string(t) + " for chunk " +
                             std::to_string(chunk));
  // The rows each tap holds: under a published plan, what its manifest declared (every tap the same); without one,
  // as many as its reserved VA holds.
  const size_t row_bytes = size_t(m->hidden) * sizeof(float);
  size_t held = 0;
  for (int t = 0; t < taps; ++t) {
    const auto& rec = objs.get(ids[size_t(t)]);
    size_t rows = 0;
    if (plan_chunk >= 0) {
      if (row_bytes == 0 || rec.logical_bytes % row_bytes != 0)
        throw std::logic_error("paged_tap_window: '" + rec.name + "' declares " + std::to_string(rec.logical_bytes) +
                               " bytes, not whole rows of " + std::to_string(row_bytes));
      rows = rec.logical_bytes / row_bytes;
      if (t > 0 && rows != held)
        throw std::logic_error("paged_tap_window: the plan's taps hold different rows (" + std::to_string(held) +
                               " and " + std::to_string(rows) + " in '" + rec.name + "')");
    } else {
      rows = row_bytes ? rec.va_bytes / row_bytes : 0;
      if (t > 0) rows = std::min(rows, held);
    }
    held = rows;
  }
  const int kept = int(std::min<size_t>(size_t(pass_rows), held));
  if (kept <= 0)
    throw std::logic_error("paged_tap_window: the feature taps of chunk " + std::to_string(chunk) +
                           " hold no row of a pass of " + std::to_string(pass_rows));
  w.ids = std::move(ids);
  w.chunk = chunk;
  w.start = pass_rows - kept;
  w.rows = kept;
  if (w.start == 0) return w;
  // Only the last `kept` rows tapped: right only where one reader alone reads the taps, a block drafter's context,
  // whose cache's ring keeps no more rows than that (the rows before them it would overwrite within the pass).
  if (m->dflash_block < 0 || m->dspark_block >= 0 || m->eagle4_block >= 0)
    throw std::logic_error("paged_tap_window: feature taps of " + std::to_string(kept) + " rows for a pass of " +
                           std::to_string(pass_rows) + ", beside a drafter that reads every row's taps");
  const DFlashBlock& b = block<DFlashBlock>(m, m->dflash_block);
  const int ring = s && b.kv >= 0 && size_t(b.kv) < s->kv.size() ? s->kv[size_t(b.kv)].ring : 0;
  if (b.window <= 0 || ring <= 0 || kept < ring)
    throw std::logic_error(
        "paged_tap_window: feature taps of the last " + std::to_string(kept) + " rows of a pass of " +
        std::to_string(pass_rows) + ", but the drafter's context cache keeps " +
        (ring > 0 ? "a ring of " + std::to_string(ring) + " slots" : std::string("every position (no ring")) +
        (ring > 0 ? "" : b.window > 0 ? ": dflash_ring=0?)" : ": no window)") +
        ": the taps hold too few rows for this cache (its manifest sized them by the ring it was made for)");
  return w;
}

TapSliceRows tap_slice_rows(const PagedTapWindow& w, int slice_first, int slice_rows, size_t row_bytes) {
  TapSliceRows r;
  const int lo = std::max(slice_first, w.start), hi = slice_first + slice_rows;
  if (lo >= hi) return r;
  r.skip = lo - slice_first;
  r.rows = hi - lo;
  r.offset_bytes = size_t(lo - w.start) * row_bytes;
  r.bytes = size_t(r.rows) * row_bytes;
  return r;
}

PagedTapWrite resolve_paged_tap_write(const flyx_bmodel* m, const Pass& ps, int block, int slot) {
  PagedTapWrite out;
  if (!m || !m->paged || ps.round || !ps.res || !ps.res->paged_rows) return out;
  PagedRowState* pr = ps.res->paged_rows;
  if (pr->tap_obj_ids.empty()) return out;
  if (!pr->block_tap_slots) {
    throw std::logic_error("paged_row_banks: block_tap_slots not initialized for active feature_tap pass");
  }
  const auto it = pr->block_tap_slots->find(block);
  if (it == pr->block_tap_slots->end() || slot < 0 || size_t(slot) >= it->second.size()) {
    throw std::out_of_range("paged_row_banks: tap (block " + std::to_string(block) + ", slot " +
                            std::to_string(slot) + ") out of range");
  }
  const int manifest_idx = it->second[size_t(slot)];
  if (manifest_idx < 0 || size_t(manifest_idx) >= pr->tap_obj_ids.size()) {
    throw std::out_of_range("paged_row_banks: tap manifest index " + std::to_string(manifest_idx) + " out of range (" +
                            std::to_string(pr->tap_obj_ids.size()) + ")");
  }
  const int tid = pr->tap_obj_ids[size_t(manifest_idx)];
  out.paged = true;
  out.skip_rows = pr->tap_skip_rows;
  out.rows = pr->tap_rows;
  if (pr->tap_rows <= 0) return out;  // the taps hold none of this slice's rows
  if (pr->scope && !pr->scope->plan_active()) pr->scope->ensure_direct_tap(pr->slice_index, tid);
  out.dst = paged::resolve_live_row_ptr(m->paged->objects(), tid, pr->tap_offset_bytes, pr->tap_bytes,
                                        "feature_tap_write");
  return out;
}

void PagedRowPassScope::set_tap_program(const flyx_plan* p) {
  total_manifest_taps_ = tap_slot_table(p, &block_tap_slots_);
}

bool PagedRowPassScope::plan_active() const { return pass_ && pass_->plan_active(); }

PagedRowPassScope::PagedRowPassScope(flyx_bmodel* m, paged::PagedPassScope* pass) : m_(m), pass_(pass) {}

PagedRowPassScope::~PagedRowPassScope() { restore_and_release(); }

void PagedRowPassScope::attach(ResState* states, const int* slice_first_rows, const int* slice_rows, int count,
                               const PagedTapWindow& taps) {
  if (!m_ || !pass_ || !pass_->active() || !states || !slice_first_rows || !slice_rows || count <= 0) return;
  const bool want_rows = paged::has_paged_row_results(m_);
  const bool want_taps = paged::has_paged_feature_taps(m_) && total_manifest_taps_ > 0;
  if (!want_rows) {
    // S1: prefill carried row-bank slabs (res_bank, prelude_*, loop_bank*) are deleted; a model with banks
    // cannot run prefill without active Class 5 row_result objects in ObjectTable.
    if (m_->need.max_bank > 0) {
      throw std::logic_error(
          "PagedRowPassScope::attach: model requires AttnRes/loop banks (max_bank > 0), but Class 5 paged "
          "row_result objects are not active in ObjectTable");
    }
    if (!want_taps) return;
  }
  // S4: resolve hidden objects for the published plan's actual chunk (part == chunk * 2); chunk 0 on direct passes.
  const int chunk = pass_->plan_active() ? pass_->plan_chunk() : 0;
  if (want_rows) {
    if (!resolve_attn_res_hidden_objects(m_, chunk, &hidden_ids_)) {
      if (m_->need.max_bank > 0) {
        throw std::logic_error(
            "PagedRowPassScope::attach: model requires AttnRes/loop banks (max_bank > 0), but "
            "resolve_attn_res_hidden_objects failed for chunk " +
            std::to_string(chunk));
      }
      if (!want_taps) return;
    }
  }
  resolved_chunk_ = chunk;
  if (!hidden_ids_.empty()) pass_->set_strict_steps(true);
  tap_ids_.clear();
  active_step_is_drafter_ctx_ = false;
  if (want_taps) {
    // paged_tap_window resolved the chunk's taps and the rows they hold before the pass planned its steps.
    if (!taps.active() || taps.chunk != chunk || int(taps.ids.size()) != total_manifest_taps_)
      throw std::logic_error("PagedRowPassScope::attach: the pass's feature tap window (chunk " +
                             std::to_string(taps.chunk) + ", " + std::to_string(taps.ids.size()) +
                             " taps) is not the chunk " + std::to_string(chunk) + " it runs (" +
                             std::to_string(total_manifest_taps_) + " taps)");
    tap_ids_ = taps.ids;
  }
  if (hidden_ids_.empty() && tap_ids_.empty()) return;

  const size_t row_bytes = size_t(m_->hidden) * sizeof(float);
  row_states_.assign(size_t(count), PagedRowState{});
  attached_states_.resize(size_t(count), nullptr);
  slice_offsets_.resize(size_t(count), 0);
  slice_bytes_.resize(size_t(count), 0);
  direct_mapped_tids_.assign(size_t(count), {});
  direct_tap_tids_.assign(size_t(count), {});
  for (int j = 0; j < count; ++j) {
    attached_states_[size_t(j)] = &states[j];
    slice_offsets_[size_t(j)] = size_t(slice_first_rows[j]) * row_bytes;
    slice_bytes_[size_t(j)] = size_t(slice_rows[j]) * row_bytes;
    PagedRowState& st = row_states_[size_t(j)];
    st.tap_obj_ids = tap_ids_;
    st.block_tap_slots = &block_tap_slots_;
    st.scope = this;
    st.slice_index = j;
    st.slice_offset_bytes = slice_offsets_[size_t(j)];
    st.slice_bytes = slice_bytes_[size_t(j)];
    if (!tap_ids_.empty()) {
      const TapSliceRows tr = tap_slice_rows(taps, slice_first_rows[j], slice_rows[j], row_bytes);
      st.tap_skip_rows = tr.skip;
      st.tap_rows = tr.rows;
      st.tap_offset_bytes = tr.offset_bytes;
      st.tap_bytes = tr.bytes;
    }
    states[j].paged_rows = &st;
  }
  // B1: on !plan_active_ passes, NEVER map whole-segment hidden[0..V] upfront; bind_step() acquires only the
  // slice ranges the current step touches and on_step_end() releases every slice dropped from the live root set.
}

void PagedRowPassScope::ensure_direct_slice(int slice, int tid) {
  if (tid < 0 || slice < 0 || size_t(slice) >= direct_mapped_tids_.size()) return;
  const size_t bytes = slice_bytes_[size_t(slice)];
  if (bytes == 0) return;
  auto& mapped = direct_mapped_tids_[size_t(slice)];
  if (contains_tid(mapped, tid)) return;
  m_->paged->objects().acquire_device_range(tid, slice_offsets_[size_t(slice)], bytes, pass_->direct_vmm_stats());
  mapped.push_back(tid);
  direct_live_bytes_ += bytes;
  if (direct_live_bytes_ > direct_peak_bytes_) direct_peak_bytes_ = direct_live_bytes_;
}

void PagedRowPassScope::ensure_direct_tap(int slice, int tid) {
  if (tid < 0 || slice < 0 || size_t(slice) >= direct_tap_tids_.size()) return;
  const PagedRowState& pr = row_states_[size_t(slice)];
  if (pr.tap_bytes == 0) return;
  auto& mapped = direct_tap_tids_[size_t(slice)];
  if (contains_tid(mapped, tid)) return;
  m_->paged->objects().acquire_device_range(tid, pr.tap_offset_bytes, pr.tap_bytes, pass_->direct_vmm_stats());
  mapped.push_back(tid);
  direct_live_bytes_ += pr.tap_bytes;
  if (direct_live_bytes_ > direct_peak_bytes_) direct_peak_bytes_ = direct_live_bytes_;
}

void PagedRowPassScope::bind_step(int kind, int visit, int slice, bool need_loop, Pass* p) {
  if ((!rows_active() && !taps_active()) || !p || !p->res || slice < 0 || size_t(slice) >= row_states_.size()) return;
  active_step_is_drafter_ctx_ = (kind == FLYX_RES_STEP_DRAFTER_CONTEXT || kind == FLYX_RES_STEP_DRAFTER_ROUND);
  if (pass_->plan_active()) {
    // S4: verify the active step's chunk matches the resolved object chunk from attach().
    const int step_chunk = pass_->active_step_chunk();
    if (step_chunk != resolved_chunk_) {
      throw std::logic_error("PagedRowPassScope::bind_step: active step chunk " + std::to_string(step_chunk) +
                             " does not match resolved hidden-object chunk " + std::to_string(resolved_chunk_));
    }
  } else {
    // B1: lazily acquire ONLY the slice ranges this step will read or write on its fixed VA.
    const PagedRowState& pr = row_states_[size_t(slice)];
    if (rows_active()) {
      if (kind == FLYX_RES_STEP_EMBED) {
        if (!hidden_ids_.empty()) ensure_direct_slice(slice, hidden_ids_[0]);
      } else if (kind == FLYX_RES_STEP_LAYER) {
        ensure_direct_slice(slice, pr.x_cur_obj);
        if (visit >= 0 && size_t(visit + 1) < hidden_ids_.size()) {
          ensure_direct_slice(slice, hidden_ids_[size_t(visit + 1)]);
        }
        for (int k = 0; k < p->res->res_n && k < kPagedBankMaxStates; ++k) ensure_direct_slice(slice, pr.res_objs[k]);
        if (need_loop) {
          ensure_direct_slice(slice, pr.loop_bank_out_obj);
          for (int k = 0; k < p->res->loop_n && k < kPagedBankMaxStates; ++k) {
            ensure_direct_slice(slice, pr.loop_objs[k]);
          }
        }
      } else if (kind == FLYX_RES_STEP_HEAD) {
        ensure_direct_slice(slice, pr.x_cur_obj);
        for (int k = 0; k < p->res->res_n && k < kPagedBankMaxStates; ++k) ensure_direct_slice(slice, pr.res_objs[k]);
      }
    }
    if (kind == FLYX_RES_STEP_DRAFTER_CONTEXT || kind == FLYX_RES_STEP_DRAFTER_ROUND) {
      for (int tid : tap_ids_) ensure_direct_tap(slice, tid);
    }
  }
  rebind_step_row_pointers(m_, kind, visit, hidden_ids_, slice_offsets_[size_t(slice)], slice_bytes_[size_t(slice)],
                           need_loop, p->res, &p->v.b);
}

void PagedRowPassScope::on_step_end(int slice) {
  if ((!rows_active() && !taps_active()) || !pass_) return;
  if (active_step_is_drafter_ctx_ && slice >= 0 && size_t(slice) < row_states_.size()) {
    row_states_[size_t(slice)].taps_consumed = true;
    active_step_is_drafter_ctx_ = false;
  }
  if (pass_->plan_active()) return;
  if (slice < 0 || size_t(slice) >= direct_mapped_tids_.size()) return;
  // The slice's taps, once its context read them: nothing reads them again.
  auto& taps = direct_tap_tids_[size_t(slice)];
  if (!taps.empty() && row_states_[size_t(slice)].taps_consumed) {
    if (pass_->stream()) CK(cudaStreamSynchronize(pass_->stream()));
    const PagedRowState& pr = row_states_[size_t(slice)];
    auto& objs = m_->paged->objects();
    for (int tid : taps) {
      objs.release_device_range(tid, pr.tap_offset_bytes, pr.tap_bytes, pass_->direct_vmm_stats());
      direct_live_bytes_ = direct_live_bytes_ >= pr.tap_bytes ? (direct_live_bytes_ - pr.tap_bytes) : 0;
    }
    taps.clear();
  }
  auto& mapped = direct_mapped_tids_[size_t(slice)];
  if (mapped.empty()) return;

  std::vector<int> live;
  collect_live_roots(*attached_states_[size_t(slice)], row_states_[size_t(slice)], /*include_visit_out=*/false, &live);
  std::vector<int> dead;
  std::vector<int> kept;
  kept.reserve(mapped.size());
  for (int tid : mapped) {
    if (contains_tid(live, tid))
      kept.push_back(tid);
    else
      dead.push_back(tid);
  }
  if (dead.empty()) return;

  // cuMemUnmap is host-synchronous: wait for kernels reading the retired slice to finish before releasing granules.
  if (pass_->stream()) CK(cudaStreamSynchronize(pass_->stream()));
  auto& objs = m_->paged->objects();
  const size_t off = slice_offsets_[size_t(slice)];
  const size_t bytes = slice_bytes_[size_t(slice)];
  for (int tid : dead) {
    objs.release_device_range(tid, off, bytes, pass_->direct_vmm_stats());
    direct_live_bytes_ = direct_live_bytes_ >= bytes ? (direct_live_bytes_ - bytes) : 0;
  }
  mapped.swap(kept);
}

void PagedRowPassScope::release_all_direct_slices() noexcept {
  if (!m_ || !m_->paged || (direct_mapped_tids_.empty() && direct_tap_tids_.empty())) return;
  bool any = false;
  for (const auto& mapped : direct_mapped_tids_) any = any || !mapped.empty();
  for (const auto& mapped : direct_tap_tids_) any = any || !mapped.empty();
  if (!any) return;
  if (pass_ && pass_->stream()) (void)cudaStreamSynchronize(pass_->stream());
  auto& objs = m_->paged->objects();
  paged::VmmStats* stats = pass_ ? pass_->direct_vmm_stats() : nullptr;
  for (size_t j = direct_mapped_tids_.size(); j-- > 0;) {
    auto& mapped = direct_mapped_tids_[j];
    const size_t off = slice_offsets_[j];
    const size_t bytes = slice_bytes_[j];
    for (auto it = mapped.rbegin(); it != mapped.rend(); ++it) {
      try {
        objs.release_device_range(*it, off, bytes, stats);
      } catch (...) {
      }
    }
    mapped.clear();
  }
  for (size_t j = direct_tap_tids_.size(); j-- > 0;) {
    auto& mapped = direct_tap_tids_[j];
    const PagedRowState& pr = row_states_[j];
    for (auto it = mapped.rbegin(); it != mapped.rend(); ++it) {
      try {
        objs.release_device_range(*it, pr.tap_offset_bytes, pr.tap_bytes, stats);
      } catch (...) {
      }
    }
    mapped.clear();
  }
  direct_live_bytes_ = 0;
}

void PagedRowPassScope::restore_and_release() noexcept {
  for (size_t j = 0; j < attached_states_.size(); ++j) {
    if (!attached_states_[j]) continue;
    try {
      restore_fixed_row_pointers(m_, attached_states_[j], slice_offsets_[j]);
    } catch (...) {
    }
    attached_states_[j]->paged_rows = nullptr;
  }
  attached_states_.clear();
  release_all_direct_slices();
}

void ProbeRowGuard::release_acquired() noexcept {
  if (!m_) return;
  if (st_) (void)cudaStreamSynchronize(st_);
  if (temp_dev_) {
    cudaFree(temp_dev_);
    temp_dev_ = nullptr;
  }
  if (m_->paged && !mapped_ids_.empty()) {
    auto& objs = m_->paged->objects();
    for (auto it = mapped_ids_.rbegin(); it != mapped_ids_.rend(); ++it) {
      try {
        objs.release_device_range(*it, 0, mapped_bytes_);
      } catch (...) {
      }
    }
    mapped_ids_.clear();
    if (m_->paged->device_pool().lent_bytes() == 0) {
      m_->paged->device_pool().trim(0);
    }
  }
  mapped_bytes_ = 0;
}

bool ProbeRowGuard::init(flyx_bmodel* m, int rows, int res_depth, int loop_depth, PagedRowState* row_state,
                         float** x_cur_out, cudaStream_t st) {
  if (!m || !row_state || !x_cur_out || rows <= 0) return false;
  if (!paged::has_paged_row_results(m) && m->need.max_bank == 0) return false;
  // S5: startup probes run strictly between passes; refuse if a paged pass is active so 0x3d fills on fixed VAs
  // cannot alias or corrupt a live pass.
  if (m->paged && m->paged->executor().in_pass()) {
    throw std::logic_error("ProbeRowGuard::init: startup probes may only run between paged passes");
  }

  const size_t slice_bytes = size_t(rows) * size_t(m->hidden) * sizeof(float);
  // Need: x_cur, visit_out, plus bank entries for res_depth and loop_depth + 1 (loop_bank_out).
  const int bank_need = std::max(res_depth, loop_depth + 1);

  std::vector<int> hidden_ids;
  if (paged::has_paged_row_results(m) && resolve_attn_res_hidden_objects(m, /*chunk=*/0, &hidden_ids)) {
    const int total_need = std::min(int(hidden_ids.size()), 2 + bank_need);
    if (total_need < 2) return false;
    m_ = m;
    st_ = st;
    mapped_bytes_ = slice_bytes;
    auto& objs = m->paged->objects();
    mapped_ids_.clear();
    mapped_ids_.reserve(size_t(total_need));
    try {
      for (int k = 0; k < total_need; ++k) {
        const int tid = hidden_ids[size_t(k)];
        if (tid < 0) continue;
        const auto& rec = objs.get(tid);
        if (slice_bytes > rec.va_bytes) {
          release_acquired();
          return false;
        }
        objs.acquire_device_range(tid, 0, slice_bytes);
        mapped_ids_.push_back(tid);
        CK(cudaMemsetAsync(rec.fixed_device_ptr(), 0x3d, slice_bytes, st));
      }
      if (mapped_ids_.size() < 2) {
        release_acquired();
        return false;
      }
    } catch (...) {
      release_acquired();
      throw;
    }

    *row_state = PagedRowState{};
    row_state->x_cur_obj = mapped_ids_[0];
    row_state->visit_out_obj = mapped_ids_[1];
    row_state->prelude_cur_obj = mapped_ids_[0];
    float* x0 = paged::fixed_row_ptr(objs, mapped_ids_[0], 0);
    float* x1 = paged::fixed_row_ptr(objs, mapped_ids_[1], 0);
    *x_cur_out = x0;
    row_state->visit_out = x1;
    auto bank_tid = [&](int idx) -> int {
      const size_t slot = mapped_ids_.size() > 2 ? (2 + (size_t(idx) % (mapped_ids_.size() - 2))) : 0;
      return mapped_ids_[slot];
    };
    for (int k = 0; k < res_depth && k < kPagedBankMaxStates; ++k) {
      const int tid = bank_tid(k);
      row_state->res_objs[k] = tid;
      row_state->res_ptrs.ptr[k] = paged::fixed_row_ptr(objs, tid, 0);
    }
    for (int k = 0; k < loop_depth && k < kPagedBankMaxStates; ++k) {
      const int tid = bank_tid(k);
      row_state->loop_objs[k] = tid;
      row_state->loop_ptrs.ptr[k] = paged::fixed_row_ptr(objs, tid, 0);
    }
    row_state->loop_bank_out_obj = bank_tid(loop_depth);
    row_state->loop_bank_out = paged::fixed_row_ptr(objs, row_state->loop_bank_out_obj, 0);
    return true;
  }

  // Probe-only temporary allocation: startup_measure_clocked_stages can run during model load before
  // Engine::publish_load_resource_manifest populates ObjectTable. Serving prefill never takes this path.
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

ProbeRowGuard::~ProbeRowGuard() { release_acquired(); }

}  // namespace flyx::cuda
