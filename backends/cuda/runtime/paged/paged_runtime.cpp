// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include "backends/cuda/runtime/paged/phase_switch.h"
#include "backends/cuda/runtime/paged/plan_translate.h"
#include "backends/cuda/runtime/paged/span_overlap.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "core/interfaces/resource_manifest.h"

#include <algorithm>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace flyx::cuda::paged {
PagedRuntime::PagedRuntime(int device, uint32_t active_classes_mask, PagePool::BytesCallback on_dev_bytes,
                           PagePool::BytesCallback on_host_bytes, bool register_audit,
                           PageablePool::BytesCallback on_pageable_bytes)
    : dev_pool_(/*host=*/false, device, std::move(on_dev_bytes)),
      host_pool_(/*host=*/true, dev_pool_.device(), on_host_bytes),
      pageable_pool_(dev_pool_.granule(), std::move(on_pageable_bytes)),
      table_(dev_pool_, host_pool_, register_audit, &pageable_pool_),
      transfer_engine_(std::move(on_host_bytes)),
      lanes_(CudaTransferBackend::BackgroundHooks{
          [this] { return table_.granule(); }, [this] { return executor_.stage_busy(); },
          [this](uint8_t* dst, const uint8_t* src, size_t bytes, cudaStream_t stream,
                 const std::function<bool()>& before_chunk) {
            transfer_engine_.copy_pageable_h2d(dst, src, bytes, stream, /*parallel=*/true, before_chunk);
          }}),
      evictions_(table_, transfer_engine_, lanes_),
      executor_(table_, &transfer_engine_, &lanes_),
      active_classes_mask_(active_classes_mask),
      vmm_cost_(vmm_call_cost(dev_pool_.device(), dev_pool_.granule())),
      sessions_(table_) {
  d2h_stream_ = lanes_.backend.stream(FenceStream::kD2H);
  h2d_stream_ = lanes_.backend.stream(FenceStream::kH2DCritical);
  executor_.set_evictions(&evictions_);
  host_pool_.set_reclaim_callback([this](size_t need_bytes, VmmStats* stats) {
    table_.host_arena(HostTier::pinned).reclaim(need_bytes, stats);
  });
}

PagedRuntime::~PagedRuntime() {
  // The background lane's restores read host copies this runtime frees, and its thread asks the executor; what it
  // issued lands before any VA range is unmapped.
  lanes_.engine.background().cancel_and_sync();
  host_pool_.set_reclaim_callback({});
  // Drain every stream owned by the executor and any in-flight async evictions BEFORE unmapping any VMM VA ranges.
  executor_.drain();
  try {
    evictions_.drain();
  } catch (...) {
  }
  release_transition_resources();
  retire_resident_holds();
  release_direct_kv_holds();
  table_.release_all_device();
}

void PagedRuntime::release_transition_resources() noexcept {
  // The streams are lanes_'s (they live as long as the runtime): drain them and tear down every transient transfer
  // buffer (including the D2H eviction ring, which holds non-owning lanes_.stream(kD2H) and a worker thread, plus the
  // WC H2D ring and write-back bounces) BEFORE ~TransferLanes() destroys the streams.
  if (d2h_stream_) (void)cudaStreamSynchronize(d2h_stream_);
  if (h2d_stream_) (void)cudaStreamSynchronize(h2d_stream_);
  (void)cudaGetLastError();
  transfer_engine_.release_transient_buffers();
}

size_t PagedRuntime::active_host_lent_bytes() const noexcept {
  const size_t lent = host_pool_.lent_bytes();
  const size_t idle = table_.host_arena(HostTier::pinned).idle_bytes();
  return lent > idle ? (lent - idle) : 0;
}

size_t PagedRuntime::active_pageable_lent_bytes() const noexcept {
  const size_t lent = pageable_pool_.lent_bytes();
  const size_t idle = table_.host_arena(HostTier::pageable).idle_bytes();
  return lent > idle ? (lent - idle) : 0;
}

void PagedRuntime::trim_host_pool_reclaiming(size_t keep_idle_bytes, VmmStats* stats) noexcept {
  if (keep_idle_bytes == 0) {
    (void)table_.host_arena(HostTier::pageable).trim(0);
  }
  const size_t created = host_pool_.created_bytes();
  const size_t active_lent = active_host_lent_bytes();
  const size_t target_created =
      keep_idle_bytes < std::numeric_limits<size_t>::max() - active_lent
          ? (active_lent + keep_idle_bytes)
          : std::numeric_limits<size_t>::max();
  if (created > target_created) {
    const size_t need_free = created - target_created;
    const size_t pool_free = host_pool_.created_bytes() > host_pool_.lent_bytes()
                                 ? (host_pool_.created_bytes() - host_pool_.lent_bytes())
                                 : 0;
    if (need_free > pool_free) {
      (void)table_.host_arena(HostTier::pinned).reclaim(need_free - pool_free, stats);
    }
  }
  host_pool_.trim(keep_idle_bytes, stats);
}

void PagedRuntime::note_pinned_oom(size_t reserve_margin) noexcept {
  const size_t gran = std::max<size_t>(host_pool_.granule(), size_t(1));
  const size_t cur_total = host_pool_.created_bytes() + transfer_engine_.total_accounted_pinned_bytes();
  const size_t safe = cur_total > reserve_margin ? ((cur_total - reserve_margin) / gran) * gran : 0;
  if (safe > 0 && safe < observed_pinned_ceiling_) observed_pinned_ceiling_ = safe;
}

void PagedRuntime::drain_transition_copies() noexcept {
  try {
    evictions_.drain();
  } catch (...) {
  }
  if (d2h_stream_) (void)cudaStreamSynchronize(d2h_stream_);
  if (h2d_stream_) (void)cudaStreamSynchronize(h2d_stream_);
  (void)cudaGetLastError();
}

void PagedRuntime::reclaim_transient_pinned_memory(bool release_stage_ring) noexcept {
  drain_transition_copies();
  try {
    table_.free_transient_host_spans();
  } catch (...) {
  }
  if (release_stage_ring) {
    try {
      executor_.release_stage_ring();
    } catch (...) {
    }
  }
  transfer_engine_.release_transient_buffers();
  trim_host_pool_reclaiming(0);
}

void PagedRuntime::reclaim_emergency_pinned_memory(size_t target_free_bytes, bool release_stage_ring) noexcept {
  (void)cudaGetLastError();
  note_pinned_oom();
  reclaim_transient_pinned_memory(release_stage_ring);
  try {
    reclaim_pinned_weights(target_free_bytes, nullptr, {}, /*allow_expert_gather=*/true);
  } catch (...) {
    (void)cudaGetLastError();  // best effort: the caller retries the allocation
  }
}

// Both phase changes and emergency reclaim run after the old kernels have drained. Use the incoming
// schedule before commit, and the runtime's copy after commit. Each object's earliest pull wins.
bool PagedRuntime::reclaim_pinned_weights(size_t target, const TranslatedPlan* incoming,
                                          const std::vector<int>& protect, bool allow_expert_gather) {
  const size_t before = host_pool_.created_bytes();
  if (!target || !before) return false;
  const auto& lists = incoming ? incoming->lists : lists_;
  const auto& host_reads = incoming ? incoming->host_read_tids : host_read_tids_;
  const size_t n = table_.size();
  std::vector<int> priority(n, 0);
  for (const auto* holds : {&holds_.fixed(), &holds_.pool()})
    for (const auto& sp : *holds) priority[size_t(sp.object)] = 1;
  if (incoming)
    for (const auto& sp : incoming->resident) priority[size_t(sp.object)] = 1;
  auto mark = [&](const auto& pulls, int step) {
    for (const auto& p : pulls) {
      if (!p.bytes || p.object < 0 || table_.get(p.object).planned_host_tier == HostTier::pageable) continue;
      auto& rank = priority[size_t(p.object)];
      if (rank < 2) rank = 2 + int(lists.steps.size()) - step;
    }
  };
  mark(lists.pull_before_first, 0);
  for (size_t i = 0; i < lists.steps.size(); ++i) mark(lists.steps[i].pull_for_next, int(i) + 1);
  for (int tid : host_reads) {
    // Only decode's expert gather has a direct pageable substitute for an in-place host read.
    priority[size_t(tid)] = allow_expert_gather && table_.get(tid).kind == ObjectClass::expert_group
                                ? 3 + int(lists.steps.size()) : -1;
  }
  for (int tid : protect)
    if (tid >= 0 && size_t(tid) < n) priority[size_t(tid)] = -1;

  std::vector<int> candidates;
  for (size_t i = 0; i < n; ++i) {
    const int tid = int(i);
    if (priority[i] < 0 || evictions_.leaving(tid)) continue;
    const auto& rec = table_.get(tid);
    if (!is_weight_object_kind(rec.kind) || rec.host_tier != HostTier::pinned ||
        !rec.logical_bytes || rec.is_dirty() || !rec.host_range_valid(0, rec.logical_bytes)) continue;
    candidates.push_back(tid);
  }
  // Equal deadlines stay together by slab, so the physical pool can return complete pages.
  std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
    auto key = [&](int id) {
      const auto& r = table_.get(id);
      const int kind = r.kind == ObjectClass::expert_group ? 0 : (r.kind == ObjectClass::embed_weights ? 2 : 1);
      return std::tuple{priority[size_t(id)], kind, r.host_ptr(), id};
    };
    return key(a) < key(b);
  });
  const auto copy = [this](const HostCopySpan* spans, size_t count) {
    transfer_engine_.parallel_memcpy_batch(spans, count);
  };
  const size_t goal = before - std::min(before, target);
  size_t cursor = 0;
  while (cursor < candidates.size() && host_pool_.created_bytes() > goal) {
    const int rank = priority[size_t(candidates[cursor])];
    std::vector<int> wave;
    size_t bytes = 0;
    while (cursor < candidates.size() && priority[size_t(candidates[cursor])] == rank && bytes < (size_t(64) << 20)) {
      const int tid = candidates[cursor++];
      wave.push_back(tid);
      bytes += table_.get(tid).logical_bytes;
    }
    table_.retier_host_backing_batch(wave, HostTier::pageable, &load_vmm_stats_, copy);
    trim_host_pool_reclaiming(0, &load_vmm_stats_);
  }
  return host_pool_.created_bytes() < before;
}

size_t PagedRuntime::other_session_device_bytes(uint64_t id) const {
  // Use the same mapping counts as the core quote. Aliased spans on a single page count only once.
  uint64_t device = 0, pinned = 0, pageable = 0;
  other_session_bytes(id, device, pinned, pageable);
  return device;
}

void PagedRuntime::retire_resident_holds() noexcept {
  note_backing_change();
  table_.clear_all_resident_pool_bindings();
  for (auto it = holds_.fixed().rbegin(); it != holds_.fixed().rend(); ++it) {
    try {
      table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
    } catch (...) {
    }
  }
  holds_.clear();
  contents_.clear();
}

int PagedRuntime::ensure_workspace_va(size_t va_bytes) {
  if (va_bytes == 0) return workspace_id_;
  const size_t rounded = vmm::round_up(va_bytes, dev_pool_.granule());
  if (workspace_id_ >= 0) {
    if (rounded > workspace_va_bytes_) {
      // Between passes nothing is mapped on the workspace, so its reservation may grow to the newest need (a
      // small first publish must not strand later, larger shapes — the load grid publishes in arbitrary order).
      table_.grow_device_va(workspace_id_, rounded);
      workspace_va_bytes_ = rounded;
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
  d.persistent = false;
  workspace_id_ = table_.add_object(d);
  workspace_va_bytes_ = rounded;
  return workspace_id_;
}

int PagedRuntime::find_object_by_key(uint64_t key) const { return table_.find_by_key(key); }

bool PagedRuntime::is_resident_object(int tid) const { return resident_bytes_for_object(tid) > 0; }

bool PagedRuntime::is_session_resident_object(int tid) const {
  return session_resident_tids_.find(tid) != session_resident_tids_.end();
}

void PagedRuntime::pin_resident_object(int tid, size_t bytes) {
  if (bytes == 0) return;
  const size_t existing = resident_bytes_for_object(tid);
  if (existing >= bytes) return;
  if (existing > 0) {
    throw std::logic_error("paged PagedRuntime::pin_resident_object: object " + std::to_string(tid) +
                           " is already pinned at a smaller size");
  }
  table_.acquire_device_range(tid, 0, bytes, &load_vmm_stats_);
  holds_.add_fixed({tid, 0, bytes, 0});
}

void PagedRuntime::unpin_resident_object(int tid) {
  note_backing_change();
  const std::vector<StepPiece> mapped = holds_.remove(tid);
  if (table_.get(tid).is_pool_resident()) {
    table_.unbind_resident_pool_range(tid);
    contents_.erase(tid);
    return;
  }
  for (const StepPiece& p : mapped)
    if (p.bytes > 0) table_.release_device_range(p.object, p.offset, p.bytes, &load_vmm_stats_);
  runtime_populated_.erase(tid);
}

bool PagedRuntime::grow_resident_span(int tid, size_t offset, size_t bytes) {
  if (tid < 0 || bytes == 0 || size_t(tid) >= table_.size()) return false;
  const ObjectRecord& rec = table_.get(tid);
  if (rec.is_pool_resident() || rec.map_mode == DeviceMapMode::whole_prefix) return false;
  const size_t gran = dev_pool_.granule();
  if (gran == 0 || offset >= rec.va_bytes) return false;
  const size_t end = std::min(offset + bytes, rec.va_bytes);
  if (end <= offset) return false;
  const size_t g0 = offset / gran;
  const size_t g1 = (end + gran - 1) / gran;

  // Collect granules already held for this object.
  std::vector<uint8_t> held(std::max(g1, rec.va_bytes / gran + 1), 0);
  for (const auto& sp : holds_.fixed())
    if (sp.object == tid && sp.bytes != 0) mark_granules(held, sp.offset, sp.bytes, gran);
  std::vector<std::pair<size_t, size_t>> missing_runs;
  for_each_granule_run(g0, g1, gran, rec.va_bytes, [&](size_t g) { return !held[g]; },
                       [&](size_t lo, size_t len) { missing_runs.emplace_back(lo, len); });
  if (missing_runs.empty()) return false;

  std::vector<std::pair<size_t, size_t>> acquired;
  try {
    for (const auto& [lo, len] : missing_runs) {
      table_.acquire_device_range(tid, lo, len, &load_vmm_stats_);
      acquired.emplace_back(lo, len);
    }
  } catch (...) {
    for (auto it = acquired.rbegin(); it != acquired.rend(); ++it) {
      try {
        table_.release_device_range(tid, it->first, it->second, nullptr);
      } catch (...) {
      }
    }
    throw;
  }

  for (size_t gg = g0; gg < g1 && gg < held.size(); ++gg) held[gg] = 1;
  std::vector<StepPiece> merged;
  for_each_granule_run(0, held.size(), gran, rec.va_bytes, [&](size_t g) { return held[g] != 0; },
                       [&](size_t lo, size_t len) { merged.push_back({tid, 0, len, lo}); });
  holds_.replace_fixed(tid, merged);
  note_backing_change();
  return true;
}

bool PagedRuntime::trim_resident_object_spans(int tid, const std::vector<std::pair<size_t, size_t>>& keep_spans) {
  if (tid < 0 || size_t(tid) >= table_.size()) return false;
  const ObjectRecord& rec = table_.get(tid);
  if (rec.is_pool_resident() || rec.map_mode == DeviceMapMode::whole_prefix) return false;
  const size_t gran = dev_pool_.granule();
  if (gran == 0 || rec.va_bytes == 0) return false;
  const size_t n_gran = (rec.va_bytes + gran - 1) / gran;
  std::vector<uint8_t> old_g(n_gran, 0), keep_g(n_gran, 0);
  bool any_old = false;
  for (const auto& sp : holds_.fixed())
    if (sp.object == tid && sp.bytes != 0) any_old |= mark_granules(old_g, sp.offset, sp.bytes, gran);
  if (!any_old) return false;
  for (const auto& [lo, len] : keep_spans)
    if (len != 0 && lo < rec.va_bytes) mark_granules(keep_g, lo, std::min(lo + len, rec.va_bytes) - lo, gran);
  std::vector<std::pair<size_t, size_t>> release_runs;
  for_each_granule_run(0, n_gran, gran, rec.va_bytes, [&](size_t g) { return old_g[g] && !keep_g[g]; },
                       [&](size_t lo, size_t len) { release_runs.emplace_back(lo, len); });
  if (release_runs.empty()) return false;
  note_backing_change();
  for (const auto& [lo, len] : release_runs) {
    table_.release_device_range(tid, lo, len, &load_vmm_stats_);
  }
  runtime_populated_.erase(tid);
  std::vector<StepPiece> kept;
  for_each_granule_run(0, n_gran, gran, rec.va_bytes, [&](size_t g) { return old_g[g] && keep_g[g]; },
                       [&](size_t lo, size_t len) { kept.push_back({tid, 0, len, lo}); });
  holds_.replace_fixed(tid, kept);
  if (rec.kind == ObjectClass::kv_draft) {
    kv_draft_epoch_[tid] = next_kv_draft_epoch_++;
  }
  return true;
}

void PagedRuntime::adopt_first_pack_candidates() {
  for (int tid : first_pack_candidates_) session_resident_tids_.insert(tid);
  first_pack_candidates_.clear();
  first_pack_planned_slots_.clear();
}

void PagedRuntime::place_first_pack_in_pool(const std::vector<std::pair<int, size_t>>& items) {
  if (items.empty()) return;
  if (executor_.in_pass()) {
    throw std::logic_error("paged PagedRuntime::place_first_pack_in_pool: cannot place objects while a pass is active");
  }
  std::vector<PoolSlot> slots;
  slots.reserve(items.size());
  std::unordered_set<int> seen;
  for (const auto& [tid, bytes] : items) {
    if (!is_first_pack_candidate(tid) || !seen.insert(tid).second) {
      throw std::logic_error("paged PagedRuntime::place_first_pack_in_pool: object " + std::to_string(tid) +
                             " is not an open first-pack candidate");
    }
    const ObjectRecord& rec = table_.get(tid);
    if (!is_weight_object_kind(rec.kind) || bytes == 0 || bytes > rec.va_bytes || rec.has_host_backing() ||
        rec.mapped_bytes() > 0 || rec.is_pool_resident() || !rec.arena_bindings.empty()) {
      throw std::logic_error("paged PagedRuntime::place_first_pack_in_pool: object '" + rec.name +
                             "' is not an unplaced weight of " + std::to_string(bytes) + " B");
    }
    const auto sit = first_pack_planned_slots_.find(tid);
    if (sit == first_pack_planned_slots_.end() || sit->second.bytes != bytes || (sit->second.offset & 255u) != 0) {
      throw std::logic_error("paged PagedRuntime::place_first_pack_in_pool: core did not assign a valid pool slot for '" +
                             rec.name + "'");
    }
    slots.push_back(sit->second);
  }
  std::sort(slots.begin(), slots.end(), [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
  size_t end = 0;
  for (size_t i = 0; i < slots.size(); ++i) {
    if (i > 0 && slots[i].offset < slots[i - 1].offset + slots[i - 1].bytes) {
      throw std::logic_error("paged PagedRuntime::place_first_pack_in_pool: overlapping core-assigned pool slots");
    }
    end = std::max(end, slots[i].offset + slots[i].bytes);
  }
  const size_t gran = dev_pool_.granule();
  const size_t target = vmm::round_up(end, gran);
  table_.arena().ensure(target, &load_vmm_stats_);
  note_backing_change();
  std::vector<int> bound;
  try {
    for (const PoolSlot& slot : slots) {
      table_.bind_resident_pool_range(slot.tid, slot.offset, slot.bytes);
      bound.push_back(slot.tid);
    }
  } catch (...) {
    for (int tid : bound) table_.unbind_resident_pool_range(tid);
    throw;
  }
  for (const PoolSlot& slot : slots) {
    holds_.add_pool({slot.tid, 0, slot.bytes, 0});
    decode_pool_layout_[slot.tid] = slot;
    decode_pool_end_bytes_ = std::max(decode_pool_end_bytes_, slot.offset + slot.bytes);
    first_pack_candidates_.erase(slot.tid);
    first_pack_planned_slots_.erase(slot.tid);
    first_pack_pool_tids_.insert(slot.tid);
    // No stale validity (a slot is valid only once its packer marks it).
    contents_.erase(slot.tid);
  }
}

const uint8_t* PagedRuntime::resident_device_ptr(int tid) const {
  if (!is_resident_object(tid)) return nullptr;
  return table_.current_device_base_ptr(tid);
}

bool PagedRuntime::is_pool_contents_valid(int tid, size_t bytes) const {
  const PoolSlot* const held = contents_.is_at(table_.arena().ptr()) ? contents_.find(tid) : nullptr;
  if (!held || held->bytes != bytes) return false;
  const auto& rec = table_.get(tid);
  if (rec.is_pool_resident()) return held->offset == rec.resident_pool_offset;
  const auto slot = decode_pool_layout_.find(tid);
  return slot != decode_pool_layout_.end() && slot->second.offset == held->offset;
}

bool PagedRuntime::is_high_zone_vram_valid(int tid, size_t bytes) const {
  const auto* hz = executor_.find_high_zone_source(tid);
  if (!hz || hz->bytes < bytes || !contents_.is_at(table_.arena().ptr())) return false;
  const PoolSlot* const held = contents_.find(tid);
  return held && held->offset == hz->offset && held->bytes >= bytes;
}

void PagedRuntime::mark_pool_contents_valid(int tid, size_t offset, size_t bytes) {
  if (!table_.arena().ptr()) return;
  contents_.move_to(table_.arena().ptr());
  contents_.mark({tid, offset, bytes});
}

bool PagedRuntime::is_runtime_populated(int tid, size_t bytes) const {
  if (bytes == 0 || !is_resident_object(tid)) return false;
  const auto& rec = table_.get(tid);
  if (rec.is_pool_resident()) return is_pool_contents_valid(tid, bytes);
  const auto it = runtime_populated_.find(tid);
  return it != runtime_populated_.end() && it->second == bytes && rec.mapped_bytes() >= bytes;
}

void PagedRuntime::mark_runtime_populated(int tid, size_t bytes) {
  if (tid < 0 || bytes == 0) return;
  const auto& rec = table_.get(tid);
  if (rec.is_pool_resident()) {
    mark_pool_contents_valid(tid, rec.resident_pool_offset, bytes);
  } else {
    runtime_populated_[tid] = bytes;
  }
}

void PagedRuntime::forget_contents(int tid) noexcept {
  contents_.erase(tid);
  runtime_populated_.erase(tid);
}

std::vector<PoolSlot> PagedRuntime::high_zone_decode_pool_weights() const {
  std::vector<PoolSlot> out;
  if (!shared_phase_pool_enabled_ || !table_.arena().ptr()) return out;
  const size_t mapped = table_.arena().mapped_bytes();
  // Collect currently bound phase-0 pool-resident slots so we include every decode weight clear of the prefill arena
  // that does not collide with any *other* active pool-resident object.
  std::vector<KeyedSpanOverlapExcept::Item> active_other;
  for (size_t i = 0; i < table_.size(); ++i) {
    const auto& rec = table_.get(int(i));
    if (rec.is_pool_resident() && rec.resident_pool_bytes > 0) {
      const size_t lo = rec.resident_pool_offset;
      active_other.push_back({int64_t(i), lo, lo + rec.resident_pool_bytes});
    }
  }
  const KeyedSpanOverlapExcept active_index(std::move(active_other));
  for (const auto& [tid, slot] : decode_pool_layout_) {
    if (!is_weight_object_kind(table_.get(tid).kind)) continue;
    if (slot.offset + slot.bytes > mapped) continue;
    if (slot.offset < prefill_arena_end_ && prefill_arena_begin_ < slot.offset + slot.bytes) continue;
    // Any active pool resident of another object on this slot (the object's own residency never collides).
    const bool collides = active_index.any_other(int64_t(tid), slot.offset, slot.offset + slot.bytes,
                                                 [](const KeyedSpanOverlapExcept::Item&) { return true; });
    if (!collides) out.push_back(slot);
  }
  std::sort(out.begin(), out.end(), [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
  return out;
}

std::vector<PoolSlot> PagedRuntime::decode_pool_weights() const {
  std::vector<PoolSlot> out;
  if (!shared_phase_pool_enabled_ || !table_.arena().ptr()) return out;
  const size_t mapped = table_.arena().mapped_bytes();
  out.reserve(decode_pool_layout_.size());
  for (const auto& [tid, slot] : decode_pool_layout_) {
    if (!is_weight_object_kind(table_.get(tid).kind)) continue;
    if (slot.bytes > 0 && slot.offset + slot.bytes <= mapped) out.push_back(slot);
  }
  std::sort(out.begin(), out.end(), [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
  return out;
}

uint8_t* PagedRuntime::decode_pool_ptr(int tid) const {
  if (!table_.arena().ptr()) return nullptr;
  const auto it = decode_pool_layout_.find(tid);
  if (it == decode_pool_layout_.end()) return nullptr;
  if (it->second.offset + it->second.bytes > table_.arena().mapped_bytes()) return nullptr;
  return table_.arena().ptr() + it->second.offset;
}

uint8_t* PagedRuntime::resident_load_target(int tid, const uint8_t* host_src, size_t bytes) const {
  const size_t held = resident_bytes_for_object(tid);
  if (held == 0) {
    throw std::logic_error("paged PagedRuntime::resident_load_target: object " + std::to_string(tid) +
                           " is not pinned resident (load a plan marking it resident first)");
  }
  if (bytes == 0) return nullptr;
  if (!host_src) {
    throw std::invalid_argument("paged PagedRuntime::resident_load_target: null host source for object " +
                                std::to_string(tid));
  }
  if (bytes > held) {
    throw std::out_of_range("paged PagedRuntime::resident_load_target: " + std::to_string(bytes) +
                            " B exceeds the pinned range (" + std::to_string(held) + " B) for object " +
                            std::to_string(tid));
  }
  return const_cast<uint8_t*>(resident_device_ptr(tid));
}

void PagedRuntime::attach_session(uint64_t id) { sessions_.attach(id); }

void PagedRuntime::detach_session(uint64_t id) {
  const std::vector<int> objects = sessions_.detach(id);
  if (objects.empty()) return;
  for (int tid : objects) {
    // Fixed-VA holds, never pool slots.
    (void)holds_.remove(tid);
    table_.rest_device(tid);  // the session that takes this set wants the same granules at the same addresses
    table_.release_host_backing(tid, &load_vmm_stats_);
    table_.clear_host_valid(tid);
    host_read_tids_.erase(tid);
    kv_draft_epoch_.erase(tid);
  }
  note_backing_change();
}

void PagedRuntime::reserve(const flyx_res_layout& layout) {
  const PlanInput in = layout_to_input(layout, 3u, "reserve");
  apply_plan(&in, /*preserve_resident_kv=*/false, std::numeric_limits<size_t>::max(),
             std::numeric_limits<size_t>::max());
}

void PagedRuntime::place(const flyx_res_layout& layout, size_t live_pinned_ceiling) {
  const PlanInput in = layout_to_input(layout, 2u, "place");
  apply_plan(&in, /*preserve_resident_kv=*/false, std::numeric_limits<size_t>::max(), live_pinned_ceiling);
}

void PagedRuntime::enter_prefill(const flyx_res_pass_plan& plan, bool preserve_resident_kv, size_t phase0_pool_ceiling,
                                 size_t live_pinned_ceiling) {
  const PlanInput in = pass_to_input(plan, 0u, "enter_prefill");
  apply_plan(&in, preserve_resident_kv, phase0_pool_ceiling, live_pinned_ceiling);
}

void PagedRuntime::enter_decode(const flyx_res_pass_plan& plan, bool preserve_resident_kv, size_t live_pinned_ceiling) {
  const PlanInput in = pass_to_input(plan, 1u, "enter_decode");
  apply_plan(&in, preserve_resident_kv, std::numeric_limits<size_t>::max(), live_pinned_ceiling);
}

void PagedRuntime::clear() {
  apply_plan(nullptr, /*preserve_resident_kv=*/false, std::numeric_limits<size_t>::max(),
             std::numeric_limits<size_t>::max());
}

void PagedRuntime::apply_plan(const PlanInput* plan, bool preserve_resident_kv, size_t phase0_pool_ceiling,
                              size_t live_pinned_ceiling) {
  if (executor_.in_pass()) {
    throw std::logic_error("paged PagedRuntime::load_plan: cannot replace plan while a pass is active");
  }
  evictions_.drain();
  note_backing_change();
  preserve_and_release_direct_holds(*this, preserve_resident_kv);
  decode_device_keep_ = kNoDecodeDeviceTrim;  // an earlier decode publish's, which its bind never reached
  if (!plan) {
    clear_active_plan(*this);
    return;
  }
  last_load_diag_.weights_stayed = false;
  try {
    if (apply_plan_around_weights(*plan, preserve_resident_kv, phase0_pool_ceiling, live_pinned_ceiling)) return;
    unsettle();
    TranslatedPlan tp = translate_plan(*this, *plan, phase0_pool_ceiling);
    PhaseSwitch sw(*this, *plan, tp, preserve_resident_kv, live_pinned_ceiling);
    sw.execute();
    last_load_diag_.device = tp.device;
  } catch (...) {
    // A failed switch has no next pass to consume the warm pages. After
    // rollback only idle granules can leave the pool. Preserve the first error.
    try {
      dev_pool_.trim(0);
    } catch (...) {
    }
    throw;
  }
}

bool PagedRuntime::apply_plan_around_weights(const PlanInput& plan, bool preserve_resident_kv,
                                             size_t phase0_pool_ceiling, size_t live_pinned_ceiling) {
  StayingWeights stay;
  if (!weights_settled() || !settled_weights_.match(plan, table_, &stay)) return false;
  PlanInput rest = plan;
  rest.objects = stay.objects.data();
  rest.n_objects = uint32_t(stay.objects.size());
  rest.resident = stay.slots.data();
  rest.n_resident = uint32_t(stay.slots.size());
  rest.out_object_host_tier = nullptr;
  TranslatedPlan tp = translate_plan(*this, rest, phase0_pool_ceiling, &stay);
  if (tp.arena_mapped_target < decode_pool_end_bytes_) return false;
  PhaseSwitch sw(*this, rest, tp, preserve_resident_kv, live_pinned_ceiling);
  sw.execute();
  last_load_diag_.device = tp.device;
  last_load_diag_.weights_stayed = true;
  fill_live_host_tier(plan.objects, plan.n_objects, plan.out_object_host_tier);
  return true;
}

bool PagedRuntime::weights_settled() const noexcept {
  return settled_ && settled_changes_ == table_.weight_changes() && settled_contents_ == contents_.changes() &&
         table_.arena().mapped_bytes() >= decode_pool_end_bytes_;
}

bool PagedRuntime::plan_keeps_weights(const flyx_res_pass_plan& plan, uint32_t phase) const {
  StayingWeights stay;
  return weights_settled() && settled_weights_.match(pass_to_input(plan, phase, "plan_keeps_weights"), table_, &stay);
}

void PagedRuntime::settle_weights(const flyx_res_pass_plan& plan) {
  if (weights_settled()) return;
  unsettle();
  if (!has_plan_ || plan_phase_ != 1u || !shared_phase_pool_enabled_ || !contents_.is_at(table_.arena().ptr()) ||
      evictions_.any() || !first_pack_candidates_.empty() || !last_promoted_tids_.empty() ||
      !decode_streamed_tids_.empty() || !plan.objects || plan.n_objects != manifest_to_table_.size()) {
    return;
  }
  auto is_weight = [&](int tid) { return is_weight_object_kind(table_.get(tid).kind); };
  if (std::any_of(holds_.fixed().begin(), holds_.fixed().end(),
                  [&](const StepPiece& p) { return is_weight(p.object); }) ||
      std::any_of(host_read_tids_.begin(), host_read_tids_.end(), is_weight)) {
    return;
  }
  std::vector<SettledWeights::Weight> weights;
  weights.reserve(holds_.pool().size());
  size_t pool_end = 0;
  for (uint32_t i = 0; i < plan.n_objects; ++i) {
    const flyx_res_object& fo = plan.objects[i];
    if (fo.id != int32_t(i)) return;
    const int tid = manifest_to_table_[i];
    if (tid < 0) return;
    const ObjectRecord& rec = table_.get(tid);
    if (!is_weight_object_kind(rec.kind)) continue;
    const auto slot = decode_pool_layout_.find(tid);
    // Resident at its slot of the decode layout, every byte valid there; no host copy still to release or to demote.
    if (int32_t(rec.kind) != fo.kind || fo.resident == 0 || fo.keep != FLYX_RES_KEEP_RESIDENT || fo.bytes == 0 ||
        (active_classes_mask_ & object_class_bit(rec.kind)) == 0 || !rec.is_pool_resident() ||
        rec.mapped_bytes() != 0 || rec.is_arena_bound() || rec.logical_bytes != fo.bytes ||
        rec.resident_pool_bytes != fo.bytes || slot == decode_pool_layout_.end() ||
        slot->second.offset != rec.resident_pool_offset || slot->second.bytes != fo.bytes ||
        !is_pool_contents_valid(tid, size_t(fo.bytes)) || (rec.release_host_on_move && rec.has_host_backing()) ||
        (rec.host_tier == HostTier::pinned && rec.planned_host_tier == HostTier::pageable)) {
      return;
    }
    SettledWeights::Weight w;
    w.key = fo.key ? fo.key : fallback_object_key(fo);
    w.bytes = fo.bytes;
    w.va_bytes = rec.va_bytes;
    w.pool_offset = rec.resident_pool_offset;
    w.tid = tid;
    w.kind = fo.kind;
    w.compute_target = fo.compute_target;
    w.live_host_tier = live_host_tier(rec);
    w.keeps_host_copy = is_dual_copy_host(tid);
    pool_end = std::max(pool_end, rec.resident_pool_offset + rec.resident_pool_bytes);
    weights.push_back(w);
  }
  // Every weight object of the table, and nothing else, has a slot.
  const size_t n = weights.size();
  if (n == 0 || n != table_.size() - table_.non_weight_objects().size() || n != holds_.pool().size() ||
      n != decode_pool_layout_.size() || n != contents_.slots().size() || pool_end != decode_pool_end_bytes_) {
    return;
  }
  settled_weights_.set(std::move(weights));
  settled_changes_ = table_.weight_changes();
  settled_contents_ = contents_.changes();
  settled_ = true;
}

void PagedRuntime::finish_pass(bool return_to_decode) {
  executor_.finish_pass(return_to_decode);
  if (!return_to_decode || !table_.arena().ptr()) return;
  const size_t mapped = table_.arena().mapped_bytes();
  for (const PoolSlot& s : executor_.take_promoted()) {
    if (s.offset > mapped || s.bytes > mapped - s.offset) continue;
    mark_pool_contents_valid(s.tid, s.offset, s.bytes);
    last_promoted_tids_.insert(s.tid);
  }
}

uint8_t PagedRuntime::live_host_tier(const ObjectRecord& rec) noexcept {
  if (!rec.has_host_backing()) return kLiveHostNone;
  return rec.host_tier == HostTier::pageable ? kLiveHostPageable : kLiveHostPinned;
}

void PagedRuntime::fill_live_host_tier(const flyx_res_object* objects, uint32_t n_objects, uint8_t* out_tier) const {
  if (!out_tier || !objects || n_objects == 0) return;
  const bool settled = weights_settled();
  size_t cursor = 0;
  for (uint32_t i = 0; i < n_objects; ++i) {
    const flyx_res_object& fo = objects[i];
    const uint64_t key = fo.key ? fo.key : fallback_object_key(fo);
    if (settled) {
      if (const SettledWeights::Weight* w = settled_weights_.find(key, table_, &cursor)) {
        out_tier[i] = w->live_host_tier;
        continue;
      }
    }
    const int tid = table_.find_by_key(key);
    out_tier[i] = tid < 0 ? kLiveHostNone : live_host_tier(table_.get(tid));
  }
}

void PagedRuntimeDeleter::operator()(PagedRuntime* p) const noexcept { delete p; }

}  // namespace flyx::cuda::paged
