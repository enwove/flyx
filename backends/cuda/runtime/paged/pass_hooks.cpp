// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/pass_hooks.h"

#include "backends/cuda/regions/layers.h"
#include "backends/cuda/regions/paged_row_banks.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/bind_rows.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/paged_home.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace flyx::cuda::paged {

namespace {

// A pass no published plan matches reads every weight at the address the last publish bound (bind_paged_weights'
// baseline, which ~PagedPassScope restores after each planned pass): only a planned step rebinds a weight
// (rebind_step_weight_pointers).  A weight the live plan pulls -- bind_paged_weights' streamed set, its
// pull_before_first and pull_for_next -- is bound to its fixed VA, which nothing maps outside that plan's steps.  The
// pass is refused here, before any of its work, when a step it opens reads such a weight (its layer's dense and expert
// objects, the embedding, the head, the drafter's) and the range the plan pulls has no device pages there.  A weight
// the pass never reads, or one whose fixed VA is mapped, leaves it admitted.  `opens[i]`: whether the traversal opens
// needs[i] (a pass by pass skips its idle spans); every need when the sizes differ.
void refuse_unbacked_direct_weights(flyx_bmodel* m, int pass_rows, const std::vector<StepNeed>& needs,
                                    const std::vector<char>& opens) {
  if (!has_paged_weights(m) || !m->paged || !m->paged->has_plan()) return;
  PagedRuntime& rt = *m->paged;
  const StepLists& lists = rt.lists();
  bool embed = false, head = false, drafter = false;
  std::vector<int> layers;  // the physical layers of the layer steps the pass opens
  for (size_t i = 0; i < needs.size(); ++i) {
    if (opens.size() == needs.size() && !opens[i]) continue;
    const StepNeed& n = needs[i];
    switch (n.kind) {
      case FLYX_RES_STEP_EMBED: embed = true; break;
      case FLYX_RES_STEP_HEAD: head = true; break;
      case FLYX_RES_STEP_DRAFTER_CONTEXT:
      case FLYX_RES_STEP_DRAFTER_ROUND: drafter = true; break;
      case FLYX_RES_STEP_LAYER: {
        if (n.visit < 0) break;
        int phys = n.visit;  // begin_step's reading: the plan's physical layer of the visit, else the visit
        for (const StepEntry& e : lists.steps) {
          if (e.kind == FLYX_RES_STEP_LAYER && e.visit == n.visit) {
            if (e.physical_layer >= 0) phys = e.physical_layer;
            break;
          }
        }
        if (std::find(layers.begin(), layers.end(), phys) == layers.end()) layers.push_back(phys);
        break;
      }
      default: break;
    }
  }
  const ObjectTable& objs = rt.objects();
  const auto reads = [&](const ObjectRecord& rec) {
    switch (rec.kind) {
      case ObjectClass::embed_weights: return embed;
      case ObjectClass::head_weights: return head;
      case ObjectClass::drafter_weights: return drafter;
      case ObjectClass::dense_weights:
      case ObjectClass::expert_group:
        return rec.owner_kind == FLYX_RES_OWNER_LAYER &&
               std::find(layers.begin(), layers.end(), rec.owner_index) != layers.end();
      default: return false;  // K/V, recurrent state, rows: the direct mappings' (ensure_direct_kv_mapped, row scope)
    }
  };
  std::vector<int> unbacked;
  std::string first;
  const auto check = [&](const StepPiece& p) {
    if (p.object < 0 || p.bytes == 0) return;
    const ObjectRecord& rec = objs.get(p.object);
    if (!reads(rec)) return;
    // bind_paged_weights binds a resident object at its device base, a streamed one at its fixed VA.
    if (rt.is_resident_object(p.object) || rec.device_range_mapped(p.offset, p.bytes)) return;
    if (std::find(unbacked.begin(), unbacked.end(), p.object) != unbacked.end()) return;
    if (unbacked.empty())
      first = "'" + rec.name + "' [" + std::to_string(p.offset) + ", " + std::to_string(p.offset + p.bytes) + ")";
    unbacked.push_back(p.object);
  };
  for (const StepPiece& p : lists.pull_before_first) check(p);
  for (const StepEntry& e : lists.steps)
    for (const StepPiece& p : e.pull_for_next) check(p);
  if (unbacked.empty()) return;
  const std::string why = rt.plan_phase() != 0u          ? "it is not a prefill plan"
                          : rt.plan_rows() != pass_rows  ? "its rows differ"
                          : rt.executor().in_pass()      ? "another paged pass is in flight"
                                                         : "its order or sub-rows differ";
  throw std::logic_error(
      "PagedPassScope: a prefill pass of " + std::to_string(pass_rows) +
      " rows runs without the published plan (phase " + std::to_string(rt.plan_phase()) + ", " +
      std::to_string(rt.plan_rows()) + " rows, order " +
      std::to_string(rt.plan_order()) + ", sub-rows " + std::to_string(rt.plan_sub_rows()) + ": " + why +
      "), so it reads its weights where that plan's publish bound them, and the plan streams " +
      std::to_string(unbacked.size()) + " weight object(s) the pass reads, first " + first +
      ", whose fixed VA has no device pages outside the plan's own steps: refused before any of its work.  Publish a "
      "prefill plan of this pass's shape (" + std::to_string(pass_rows) +
      " rows) before submitting it, or one keeping those weights resident or read from host memory");
}

}  // namespace

StepLists PagedPassScope::active_lists(flyx_bmodel* m, flyx_seq* seq) {
  const auto& src = m->paged->lists();
  const auto& objs = m->paged->objects();
  uint32_t mask = m->paged->active_classes_mask();
  if (seq && seq->binds_paged_slots() && seq->session_id != m->paged->active_session())
    throw std::logic_error("paged pass does not belong to the selected session");
  // A sequence built in its own memory must not pull, write back, zero or rebind the objects; a pass of no sequence
  // sees the load template's.
  const bool map_state = seq ? seq->binds_paged_slots() : m->paged->active_session() == 0;
  if (!map_state)
    mask &= ~(object_class_bit(ObjectClass::kv_exact) | object_class_bit(ObjectClass::kv_draft) |
              object_class_bit(ObjectClass::recurrent_state));
  // The cache planes this sequence's caches bind: a cache in tiers binds none, and its visit's planes, which the plan
  // still states, hold nothing of the sequence; nor do a drafter's planes it keeps in its own memory
  // (paged_pass_keeps_cache_plane).
  std::vector<int> bound_kv;
  if (seq)
    for (const KvBuf& kb : seq->kv)
      for (const int id : {kb.paged_k_id, kb.paged_v_id, kb.paged_draft_id})
        if (id >= 0) bound_kv.push_back(id);
  auto filter = [&](const std::vector<StepPiece>& in, std::vector<StepPiece>* out) {
    out->clear();
    for (const auto& p : in) {
      if (p.object < 0) continue;
      const ObjectRecord& rec = objs.get(p.object);
      if (held_by_sequence(rec.kind, rec.owner_kind)) continue;  // in the sequence's own memory: nothing to map
      const bool cache_plane =
          seq != nullptr && (rec.owner_kind == FLYX_RES_OWNER_VISIT || rec.owner_kind == FLYX_RES_OWNER_DRAFTER) &&
          (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::kv_draft);
      if (!paged_pass_keeps_cache_plane(cache_plane, p.object, bound_kv)) continue;
      if ((mask & object_class_bit(rec.kind)) != 0) {
        out->push_back(p);
      }
    }
  };
  StepLists out;
  out.stage_ring_bytes = src.stage_ring_bytes;
  out.pull_ahead = src.pull_ahead;  // the executor ring must match the walk's emission depth (M-1/fixes)
  out.stage_ahead = src.stage_ahead;
  out.arena_begin = src.arena_begin;
  out.carried_prefill_bytes = src.carried_prefill_bytes;
  out.workspace_object = (mask & object_class_bit(ObjectClass::workspace)) != 0 ? src.workspace_object : -1;
  filter(src.pull_before_first, &out.pull_before_first);
  filter(src.stage_before_first, &out.stage_before_first);
  out.steps.reserve(src.steps.size());
  for (const auto& st : src.steps) {
    StepEntry e;
    e.kind = st.kind;
    e.visit = st.visit;
    e.physical_layer = st.physical_layer;
    e.chunk = st.chunk;
    e.slice = st.slice;
    e.rows = st.rows;
    e.workspace_bytes = st.workspace_bytes;
    e.workspace_arena_offset = st.workspace_arena_offset;
    filter(st.pull_for_next, &e.pull_for_next);
    filter(st.allocate, &e.allocate);
    filter(st.write_back, &e.write_back);
    filter(st.release, &e.release);
    filter(st.release_host, &e.release_host);
    filter(st.stage, &e.stage);
    out.steps.push_back(std::move(e));
  }
  return out;
}

bool PagedPassScope::plan_matches(const flyx_bmodel* m, int pass_rows, int sub_rows, bool layer_major, bool active,
                                  bool aligned_slices) {
  if (!active || !m || !m->paged) return false;
  const PagedRuntime& rt = *m->paged;
  const bool matches =
      aligned_slices && rt.has_plan() && rt.plan_phase() == 0u && !rt.lists().steps.empty() &&
      rt.plan_rows() == pass_rows &&
      ((layer_major && rt.plan_order() == 1 && rt.plan_sub_rows() == sub_rows) ||
       (layer_major && sub_rows >= pass_rows && rt.plan_order() == 0) ||
       (!layer_major && (rt.plan_order() == 0 || (rt.plan_order() == 1 && rt.plan_sub_rows() >= pass_rows))));
  return matches && !rt.executor().in_pass();
}

int PagedPassScope::matching_plan_chunk(const flyx_bmodel* m, int pass_rows, int sub_rows, bool layer_major,
                                        bool active, bool aligned_slices) {
  if (!plan_matches(m, pass_rows, sub_rows, layer_major, active, aligned_slices)) return -1;
  return m->paged->lists().steps.front().chunk;  // active_lists() keeps every step: plan_chunk()'s
}

PassAdmission PagedPassScope::decide(flyx_bmodel* m, int pass_rows, int sub_rows, bool layer_major, bool active,
                                     flyx_seq* seq, bool aligned_slices) {
  PassAdmission a;
  a.m_ = m;
  a.seq_ = seq;
  a.pass_rows_ = pass_rows;
  a.active_ = active;
  a.layer_major_ = layer_major;
  if (!plan_matches(m, pass_rows, sub_rows, layer_major, active, aligned_slices)) return a;
  a.lists_ = active_lists(m, seq);
  a.plan_ = true;
  return a;
}

PassAdmission PagedPassScope::admit(flyx_bmodel* m, int pass_rows, int sub_rows, bool layer_major, bool active,
                                    flyx_seq* seq, bool aligned_slices, const std::vector<StepNeed>& needs,
                                    const std::vector<char>& opens) {
  PassAdmission a = decide(m, pass_rows, sub_rows, layer_major, active, seq, aligned_slices);
  if (!a.plan_) {
    if (a.active_ && m && m->paged) refuse_unbacked_direct_weights(m, pass_rows, needs, opens);
    return a;
  }
  const int ws_id = m->paged->workspace_object();
  std::vector<DeclaredStep> declared;
  declared.reserve(a.lists_.steps.size());
  for (const StepEntry& e : a.lists_.steps) {
    // begin_step's own reading of a step's workspace: packed in the arena, else on the fixed-VA object.
    const bool in_arena = ws_id >= 0 && e.workspace_bytes > 0 && e.workspace_arena_offset != kNoArenaOffset;
    declared.push_back({e.kind, e.visit, e.slice, e.workspace_bytes, in_arena});
  }
  const size_t va_bytes = ws_id >= 0 ? m->paged->objects().get(ws_id).va_bytes : 0;
  // Strict where begin_step will be: paged weights, or the row results the pass's PagedRowPassScope binds by the plan's
  // step -- attach sets strict_steps on this condition, for the plan's chunk (plan_chunk(): its first step's).
  std::vector<int> hidden_ids;
  const bool rows_bind = has_paged_row_results(m) &&
                         resolve_attn_res_hidden_objects(m, a.lists_.steps.front().chunk, &hidden_ids);
  a.preflight_ = preflight_steps(declared, needs, ws_id >= 0, va_bytes, has_paged_weights(m) || rows_bind);
  throw_if_refused(a.preflight_);
  return a;
}

PagedPassScope::PagedPassScope(flyx_bmodel* m, cudaStream_t st, int pass_rows, int sub_rows, bool layer_major,
                               bool active, bool release_on_exit, flyx_seq* seq, bool aligned_slices,
                               bool return_to_decode)
    : PagedPassScope(decide(m, pass_rows, sub_rows, layer_major, active, seq, aligned_slices), st, release_on_exit,
                     return_to_decode) {}

PagedPassScope::PagedPassScope(PassAdmission a, cudaStream_t st, bool release_on_exit, bool return_to_decode)
    : m_(a.m_),
      seq_(a.seq_),
      st_(st),
      pass_rows_(a.pass_rows_),
      active_(a.active_),
      release_on_exit_(release_on_exit),
      return_to_decode_(return_to_decode),
      active_lists_(std::move(a.lists_)),
      preflight_(std::move(a.preflight_)) {
  if (!active_ || !m_ || !m_->paged) return;
  start_exec_vmm_ = m_->paged->executor().stats().vmm;
  if (a.plan_) {
    // Admitted against an idle executor: a pass begun on this engine since is another's, whose tail preload the undo
    // below would cancel, so refuse before starting anything.
    if (m_->paged->executor().in_pass())
      throw std::logic_error("PagedPassScope: a paged pass began on this engine after this pass's admission");
    start_checked(
        preflight_,
        [&] {
          if (has_paged_weights(m_)) {
            // Only a pass the plan returns to decode after schedules a tail preload: an earlier pass's would be dropped
            // by the next pass anyway (a sync, and its low-zone copies lost).  Any pass still drops a stale one left
            // unpublished (a request that ended before its decode publish) before start_pass binds the arena: with no
            // steps, prepare cancels only what is held (no sync when nothing is) and schedules nothing.
            static const StepLists kNoTail{};
            prepare_tail_decode_preload(m_, return_to_decode ? active_lists_ : kNoTail);
            if (m_->verbose)
              std::fprintf(stderr, "flyx-cuda: paged pass rows=%d tail preload %s\n", pass_rows_,
                           return_to_decode ? "prepared (returns to decode)" : "skipped (no return to decode)");
          }
          if (!m_->opt.paged_step_trace.empty() && !m_->paged->executor().trace_enabled()) {
            m_->paged->executor().set_trace_path(m_->opt.paged_step_trace);
          }
          // Always record lightweight CUDA stream events on paged prefill passes (~0.1 ms total) so ABI 111
          // last_pass_telemetry returns separated pure H2D/D2H/stage/compute_ms without I/O stall contamination (P4).
          m_->paged->executor().start_pass(active_lists_, st_, /*time_events=*/true);
        },
        // start_pass refuses atomically (the executor stays idle): what is left is the tail preload this pass
        // prepared, which no decode publish follows.
        [&]() noexcept {
          if (has_paged_weights(m_)) cancel_tail_decode_preload(m_);
        });
    plan_active_ = true;
  } else if (seq_) {
    // No matching published plan (a prompt pass on the bound decode layout, load calibration's scratch sequence or
    // an unaligned multi-slice cut): sync live KV/ShortConv pointers to ObjectTable's active backing (shared pool if
    // pool-resident, fixed VA otherwise) before mapping any unmapped ranges directly (bind_kv.h).
    sync_paged_kv_pointers(m_, seq_);
    direct_kv_ = ensure_direct_kv_mapped(m_, seq_, st_, int64_t(seq_->position) + int64_t(pass_rows_));
    // Its workspace in the sequence's own memory where it keeps one for passes this wide (bound_pass_rows sized it for
    // any one pass of as many rows): a prompt pass on the bound decode layout, and as well a calibration pass on the
    // load's scratch sequence or an unaligned cut of no more rows.  A layer-major pass maps its sub-passes' from the
    // pool.  bound_passes counts every pass that carved there.
    own_ws_ = !a.layer_major_ && seq_->own.bound_ws && pass_rows_ <= seq_->own.bound_pass_rows;
    if (own_ws_) m_->bound_passes.fetch_add(1, std::memory_order_relaxed);
  }
}

PagedPassScope::~PagedPassScope() {
  if (!active_ || !m_) return;
  try {
    if (plan_active_ && m_->paged) {
      if (active_step_ >= 0) {
        if (has_paged_weights(m_)) cancel_tail_decode_preload(m_);
        m_->paged->executor().abort_pass();
      } else {
        try {
          m_->paged->executor().finish_pass(return_to_decode_);
        } catch (const std::exception& e) {
          // finish_pass refuses loudly when the lists left acquisitions unreleased (M-2); a scope-guard
          // destructor cannot propagate that, so surface it on stderr before aborting the remnants.
          std::fprintf(stderr, "flyx-cuda: paged pass finish refused: %s\n", e.what());
          if (has_paged_weights(m_)) cancel_tail_decode_preload(m_);
          m_->paged->executor().abort_pass();
        }
      }
      if (seq_) restore_fixed_kv_pointers(m_, seq_);
      if (has_paged_weights(m_)) restore_fixed_weight_pointers(m_, st_);
      if (direct_grows_ > 0) unmap_prefill_workspace(m_, st_, false);
      // When Class 5 (row_result) is paged (or on linear-residual models with max_bank == 0 where workspace is paged),
      // keep decode's pre-created device granules warm across temporary prefill passes so the next decode publish
      // does not re-run cuMemCreate on thousands of granules every request.
      const bool rows_paged =
          (m_->paged->active_classes_mask() & object_class_bit(ObjectClass::row_result)) != 0u;
      const bool linear_ws_paged =
          (m_->need.max_bank == 0) &&
          ((m_->paged->active_classes_mask() & object_class_bit(ObjectClass::workspace)) != 0u);
      if (release_on_exit_ && (!has_paged_weights(m_) || (!rows_paged && !linear_ws_paged))) {
        m_->paged->device_pool().trim(0, &direct_vmm_);
      }
    } else {
      unmap_prefill_workspace(m_, st_, release_on_exit_);
    }

    if (m_->verbose && m_->paged) {
      const auto& es = m_->paged->executor().stats();
      const auto& ev = es.vmm;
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
                     "arena=%.1f MiB pass_peak_lent=%.1f MiB direct_grows=%llu pool_peak_lent=%.1f MiB "
                     "stage_ops=%llu stage=%.2f MiB stage_ms=%.3f ms stage_bw=%.2f GB/s stage_wait_ms=%.3f ms "
                     "pinned=%.1f MiB pinned_weights=%.1f MiB pageable_weights=%.1f MiB\n",
                     plan_active_ ? "manifest" : "direct", cursor_, (unsigned long long)maps, (unsigned long long)m_g,
                     map_ms, (unsigned long long)unmaps, (unsigned long long)u_g, unmap_ms, (unsigned long long)acc,
                     acc_ms, (unsigned long long)creates, create_ms, map_ms + unmap_ms + acc_ms + create_ms,
                     double(pass_peak_ws_bytes_) / double(1 << 20),
                     double(m_->paged->stream_arena_mapped_bytes()) / double(1 << 20),
                     double(pass_peak_lent_bytes_) / double(1 << 20), (unsigned long long)direct_grows_,
                     double(m_->paged->device_pool().peak_lent_bytes()) / double(1 << 20),
                     (unsigned long long)es.stage_ops, double(es.stage_bytes) / double(1 << 20), es.stage_ms,
                     es.stage_ms > 0.0 ? (double(es.stage_bytes) / (es.stage_ms * 1e6)) : 0.0, es.stage_wait_ms,
                     double(m_->pinned_bytes.load(std::memory_order_relaxed)) / double(1 << 20),
                     double(m_->paged->objects().weight_pinned_host_bytes()) / double(1 << 20),
                     double(m_->paged->objects().weight_pageable_host_bytes()) / double(1 << 20));
      }
      if (plan_active_) {
        // This pass's fence program (start_pass compiled it inline), and the executor's passes so far.
        const FencePlanStats& fp = m_->paged->executor().fence_plan_stats();
        std::fprintf(stderr,
                     "flyx-cuda: fence plan: steps=%zu ops=%zu waits=%zu clamped=%d compile=%.3f ms passes=%llu "
                     "ops=%llu total=%.3f ms max=%.3f ms\n",
                     fp.last_steps, fp.last_ops, fp.last_waits, fp.last_clamped, fp.last_ms,
                     (unsigned long long)fp.passes, (unsigned long long)fp.ops, fp.total_ms, fp.max_ms);
      }
    }
  } catch (...) {
    if (plan_active_ && has_paged_weights(m_)) cancel_tail_decode_preload(m_);
    if (plan_active_ && m_->paged) m_->paged->executor().abort_pass();
    if (plan_active_ && seq_) restore_fixed_kv_pointers(m_, seq_);
    if (plan_active_ && has_paged_weights(m_)) {
      try {
        restore_fixed_weight_pointers(m_, st_);
      } catch (...) {
      }
    }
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
  active_ws_bytes_ = rec.mapped_bytes;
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
      m_->paged->executor().begin_step(step_idx, /*defer_pull_for_next=*/true);
      active_step_ = int(step_idx);
      ++cursor_;
      const auto tr0 = m_->paged->executor().trace_enabled()
                           ? std::chrono::steady_clock::now()
                           : std::chrono::steady_clock::time_point{};
      const int ws_id = m_->paged->workspace_object();
      const auto& st_entry = steps[step_idx];
      const bool ws_in_arena =
          (ws_id >= 0 && st_entry.workspace_bytes > 0 && st_entry.workspace_arena_offset != kNoArenaOffset);
      if (ws_in_arena) {
        if (min_ws_bytes > st_entry.workspace_bytes) {
          throw std::out_of_range("PagedPassScope::begin_step: op workspace need (" + std::to_string(min_ws_bytes) +
                                  " B) exceeds manifest step " + std::to_string(step_idx) +
                                  " arena workspace (" + std::to_string(st_entry.workspace_bytes) +
                                  " B); prefill workspace layout exceeds step budget");
        }
        base_ = m_->paged->objects().current_device_ptr(ws_id, 0, st_entry.workspace_bytes);
        active_ws_bytes_ = st_entry.workspace_bytes;
        // Workspace moved into a freshly bound arena slice that may contain prior step bytes: re-zero tile counters.
        last_zeroed_sc_ = nullptr;
        if (st_entry.workspace_bytes > pass_peak_ws_bytes_) pass_peak_ws_bytes_ = st_entry.workspace_bytes;
        const size_t lent = m_->paged->device_pool().lent_bytes();
        if (lent > pass_peak_lent_bytes_) pass_peak_lent_bytes_ = lent;
      } else {
        const size_t mapped = ws_id >= 0 ? m_->paged->objects().get(ws_id).mapped_bytes : 0;
        if (min_ws_bytes > mapped) {
          ++direct_grows_;
          m_->paged->objects().map_device(ws_id, min_ws_bytes, &direct_vmm_);
        }
        refresh_ws_base(prev_mapped);
      }
      // Refresh this step's paged K/V, ShortConv, and streamed weight pointers (expert_group dev_bases +
      // paged_groups, dense_weights, embed_weights, head_weights) from ObjectTable so kernels read the
      // active streaming-arena addresses (or fixed VA when resident).
      if (seq_ && kind == FLYX_RES_STEP_LAYER && visit >= 0) {
        rebind_step_kv_pointers(m_, seq_, visit);
      }
      if (seq_ && (kind == FLYX_RES_STEP_DRAFTER_CONTEXT || kind == FLYX_RES_STEP_DRAFTER_ROUND)) {
        rebind_step_drafter_kv_pointers(m_, seq_);
      }
      if (has_paged_weights(m_)) {
        const int phys = steps[step_idx].physical_layer >= 0 ? steps[step_idx].physical_layer : visit;
        rebind_step_weight_pointers(m_, kind, phys, st_);
      }
      // A recurrent_state range the walk allocated (no host copy precedes it) starts as the zero state
      // the old arena allocation was memset to: the first ShortConv rows read that history. Zeroing is
      // this step's binding, on the compute stream ahead of the step's kernels.
      // Resident recurrent_state objects (kept in dev_pool_ across phases, so omitted from steps[].allocate)
      // carry the prior session's tail across sequential sessions on the same engine; zero them at position 0
      // on the first slice so every fresh session starts from a clean zero history.
      if (st_) {
        std::vector<int> zeroed_recurrent;
        for (const StepPiece& piece : steps[step_idx].allocate) {
          const ObjectRecord& rec = m_->paged->objects().get(piece.object);
          if (rec.kind == ObjectClass::recurrent_state && piece.bytes > 0) {
            uint8_t* dst = m_->paged->objects().current_device_ptr(piece.object, piece.offset, piece.bytes);
            CK(cudaMemsetAsync(dst, 0, piece.bytes, st_));
            zeroed_recurrent.push_back(piece.object);
          }
        }
        if (seq_ && seq_->position == 0 && kind == FLYX_RES_STEP_LAYER && visit >= 0 && slice == 0) {
          for (const ShortConvBuf& sc : seq_->sconv) {
            if (!sc.paged || sc.paged_visit != visit || sc.paged_obj_id < 0 || !sc.win) continue;
            if (std::find(zeroed_recurrent.begin(), zeroed_recurrent.end(), sc.paged_obj_id) !=
                zeroed_recurrent.end())
              continue;
            const size_t win_bytes = size_t(FLYX_ROUND_SLOTS) * sc.w_stride * sizeof(float);
            if (win_bytes > 0 &&
                m_->paged->objects().device_range_resident_or_bound(sc.paged_obj_id, 0, win_bytes)) {
              CK(cudaMemsetAsync(sc.win, 0, win_bytes, st_));
            }
          }
        }
      }
      if (m_->paged->executor().trace_enabled()) {
        m_->paged->executor().add_trace_rebind_ms(
            step_idx, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count());
      }
      return base_;
    }
    if (has_paged_weights(m_) || strict_steps_) {
      throw std::logic_error("PagedPassScope::begin_step: step mismatch at cursor=" + std::to_string(cursor_) +
                             " (expected kind=" + std::to_string(kind) + " visit=" + std::to_string(visit) +
                             " slice=" + std::to_string(slice) + ")");
    }
  }
  if (own_ws_) return own_workspace(min_ws_bytes);
  base_ = map_prefill_workspace(m_, min_ws_bytes, st_);
  refresh_ws_base(prev_mapped);
  return base_;
}

uint8_t* PagedPassScope::own_workspace(size_t bytes) {
  // bound_pass_rows sized it for the pass's widest op (prefill_pass_workspace_bytes): a wider one is a sizing fault.
  if (bytes > seq_->own.bound_ws_bytes)
    throw std::out_of_range("PagedPassScope: a pass of " + std::to_string(pass_rows_) + " rows asks " +
                            std::to_string(bytes) + " B of workspace, past the " +
                            std::to_string(seq_->own.bound_ws_bytes) + " B its sequence keeps for it");
  // The last pass's carvings are in it: as newly mapped pages, nothing in it is known zero.
  if (base_ != seq_->own.bound_ws) last_zeroed_sc_ = nullptr;
  base_ = seq_->own.bound_ws;
  active_ws_bytes_ = seq_->own.bound_ws_bytes;
  pass_peak_ws_bytes_ = std::max(pass_peak_ws_bytes_, bytes);
  return base_;
}

void PagedPassScope::issue_next_pull() {
  if (!active_ || !plan_active_ || active_step_ < 0 || !m_ || !m_->paged) return;
  m_->paged->executor().issue_next_pull();
  // Advance tail-of-pass decode preload here — after this step's compute kernels are already queued on st_ —
  // so cuMemMap/cuMemSetAccess overlaps with GPU compute rather than stalling an empty compute stream at step exit.
  if (pending_tail_step_ >= 0 && has_paged_weights(m_)) {
    const size_t done_idx = size_t(pending_tail_step_);
    pending_tail_step_ = -1;
    advance_tail_decode_preload(m_, done_idx, active_lists_.steps.size(), /*is_last_step=*/false);
  }
}

void PagedPassScope::end_step() {
  if (!active_ || !plan_active_ || active_step_ < 0) return;
  const size_t idx = size_t(active_step_);
  active_step_ = -1;
  if (idx < active_lists_.steps.size()) {
    const auto& st_entry = active_lists_.steps[idx];
    if (st_entry.workspace_bytes > 0 && st_entry.workspace_arena_offset != kNoArenaOffset) {
      base_ = nullptr;
      active_ws_bytes_ = 0;
    }
  }
  m_->paged->executor().end_step(idx);
  if (has_paged_weights(m_)) {
    record_tail_step_event(m_, idx, st_, m_->paged->executor().copy_stream());
    if (idx + 1 == active_lists_.steps.size()) {
      pending_tail_step_ = -1;
      advance_tail_decode_preload(m_, idx, active_lists_.steps.size(), /*is_last_step=*/true);
    } else {
      pending_tail_step_ = int(idx);
    }
  }
}

uint8_t* PagedPassScope::map_workspace_only(size_t bytes) {
  if (!active_) return nullptr;
  const size_t prev_mapped = (m_->paged && m_->paged->workspace_object() >= 0)
                                 ? m_->paged->objects().get(m_->paged->workspace_object()).mapped_bytes
                                 : 0;
  if (plan_active_ && m_->paged && m_->paged->workspace_object() >= 0) {
    const int ws_id = m_->paged->workspace_object();
    if (active_step_ >= 0 && size_t(active_step_) < active_lists_.steps.size()) {
      const auto& st_entry = active_lists_.steps[size_t(active_step_)];
      if (st_entry.workspace_bytes > 0 && st_entry.workspace_arena_offset != kNoArenaOffset) {
        if (bytes > st_entry.workspace_bytes) {
          throw std::out_of_range("PagedPassScope::map_workspace_only: op workspace need (" +
                                  std::to_string(bytes) + " B) exceeds active step " + std::to_string(active_step_) +
                                  " arena workspace (" + std::to_string(st_entry.workspace_bytes) + " B)");
        }
        return base_;
      }
    }
    // Grow-only: this helper backs carve extents inside an open fixed-VA step, so it must never shrink the mapping
    // under buffers the step already carved (the next begin_step resizes to the manifest size anyway).
    const size_t target = std::max(vmm::round_up(bytes, m_->paged->objects().granule()), prev_mapped);
    if (target > m_->paged->objects().get(ws_id).va_bytes) {
      if (prev_mapped > 0) {
        if (st_) CK(cudaStreamSynchronize(st_));
        m_->paged->objects().unmap_device(ws_id, &direct_vmm_);
      }
      m_->paged->ensure_workspace_va(target);
    } else if (target < prev_mapped && st_) {
      CK(cudaStreamSynchronize(st_));
    }
    m_->paged->objects().map_device(ws_id, target, &direct_vmm_);
    refresh_ws_base(prev_mapped);
    return base_;
  }
  if (own_ws_) return own_workspace(bytes);
  base_ = map_prefill_workspace(m_, bytes, st_);
  refresh_ws_base(prev_mapped);
  return base_;
}

void PagedPassScope::bind_op(const flyx_bmodel* m, int R, int enclosing_rows, WorkspaceOpKind kind, bool is_global,
                             bool has_loop, int moe_experts, Pass* p) {
  if (!active_) return;
  bool carved_scratch = false;
  const size_t carved = carve_prefill_workspace(m, R, enclosing_rows, kind, is_global, has_loop, moe_experts, base_,
                                                &p->v.b, &carved_scratch);
  if (carved > active_ws_bytes_) {
    throw std::out_of_range("PagedPassScope::bind_op: carved workspace (" + std::to_string(carved) +
                            " B) exceeds active workspace budget (" + std::to_string(active_ws_bytes_) + " B)");
  }
  p->v.L.scratch = &p->v.b.scratch;
  // Only a scratch this op carved is in its step's workspace.  An op that carves none (embed, res_mix, tap: the head
  // step's first ops) leaves p->v.b.scratch where an earlier step's op carved it, in that step's arena slice: released
  // at that step's end and filled by the pulls for later steps as soon as that step's compute is done (the fence
  // program orders them after it, not after this step's).  Zeroing those counters here, on the compute stream, would
  // write over what such a pull landed there first (DSpark's feature taps for its context step).
  if (carved_scratch && p->v.b.scratch.row_scale && p->v.b.scratch.row_scale != last_zeroed_sc_) {
    zero_workspace_counters(p->v.b.scratch, st_);
    last_zeroed_sc_ = p->v.b.scratch.row_scale;
  }
}

}  // namespace flyx::cuda::paged
