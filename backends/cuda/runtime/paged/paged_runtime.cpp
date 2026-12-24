// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include "backends/cuda/runtime/paged/granule_runs.h"
#include "backends/cuda/runtime/paged/phase_switch.h"
#include "backends/cuda/runtime/paged/plan_translate.h"
#include "backends/cuda/runtime/paged/span_overlap.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "core/interfaces/resource_manifest.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace flyx::cuda::paged {
namespace {

double median_of(std::array<double, 5> v) {
  std::sort(v.begin(), v.end());
  return v[2];
}

std::mutex& vmm_cost_cache_mu() {
  static std::mutex mu;
  return mu;
}

std::unordered_map<int, flyx_res_vmm_cost>& vmm_cost_cache() {
  static std::unordered_map<int, flyx_res_vmm_cost> cache;
  return cache;
}

}  // namespace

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
      executor_(table_, &transfer_engine_, &lanes_),
      active_classes_mask_(active_classes_mask) {
  d2h_stream_ = lanes_.backend.stream(FenceStream::kD2H);
  h2d_stream_ = lanes_.backend.stream(FenceStream::kH2DCritical);
  evict_bridge_.owner = this;
  executor_.set_evict_fence_bridge(&evict_bridge_);
  host_pool_.set_reclaim_callback([this](size_t need_bytes, VmmStats* stats) {
    table_.reclaim_host_span_pool(HostTier::pinned, need_bytes, stats);
  });
  probe_vmm_cost();
}

PagedRuntime::~PagedRuntime() {
  // The background lane's restores read host copies this runtime frees, and its thread asks the executor; what it
  // issued lands before any VA range is unmapped.
  lanes_.engine.background().cancel_and_sync();
  host_pool_.set_reclaim_callback({});
  // Drain every stream owned by the executor and any in-flight async evictions BEFORE unmapping any VMM VA ranges.
  executor_.drain();
  try {
    drain_evictions();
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
  const size_t idle = table_.pinned_span_idle_bytes();
  return lent > idle ? (lent - idle) : 0;
}

size_t PagedRuntime::active_pageable_lent_bytes() const noexcept {
  const size_t lent = pageable_pool_.lent_bytes();
  const size_t idle = table_.pageable_span_idle_bytes();
  return lent > idle ? (lent - idle) : 0;
}

void PagedRuntime::trim_host_pool_reclaiming(size_t keep_idle_bytes, VmmStats* stats) noexcept {
  if (keep_idle_bytes == 0) {
    (void)table_.trim_host_span_pool(HostTier::pageable, 0);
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
      (void)table_.reclaim_host_span_pool(HostTier::pinned, need_free - pool_free, stats);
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
    drain_evictions();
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
  for (const auto* holds : {&fixed_resident_holds_, &pool_resident_holds_})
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
    if (priority[i] < 0 || has_pending_eviction_for_object(tid)) continue;
    const auto& rec = table_.get(tid);
    if (!is_weight_object_class(rec.kind) || rec.host_tier != HostTier::pinned ||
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
  auto copy = [this](const ObjectTable::HostCopySpan* spans, size_t count) {
    std::vector<HostTransferEngine::CopySpan> tmp(count);
    for (size_t i = 0; i < count; ++i) tmp[i] = {spans[i].dst, spans[i].src, spans[i].bytes};
    transfer_engine_.parallel_memcpy_batch(tmp.data(), tmp.size());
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
  for (auto it = fixed_resident_holds_.rbegin(); it != fixed_resident_holds_.rend(); ++it) {
    try {
      table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
    } catch (...) {
    }
  }
  fixed_resident_holds_.clear();
  pool_resident_holds_.clear();
  resident_bytes_by_tid_.clear();
  clear_pool_valid_contents();
}

void PagedRuntime::set_resident_bytes_index(int tid, size_t bytes) {
  if (tid < 0) return;
  const size_t idx = size_t(tid);
  if (idx >= resident_bytes_by_tid_.size()) {
    if (bytes == 0) return;
    resident_bytes_by_tid_.resize(idx + 1, 0);
  }
  resident_bytes_by_tid_[idx] = bytes;
}

void PagedRuntime::add_resident_bytes_index(const std::vector<StepPiece>& holds) {
  for (const auto& piece : holds) {
    set_resident_bytes_index(piece.object, resident_bytes_for_object(piece.object) + piece.bytes);
  }
}

void PagedRuntime::set_resident_holds(std::vector<StepPiece> fixed, std::vector<StepPiece> pool) {
  fixed_resident_holds_ = std::move(fixed);
  pool_resident_holds_ = std::move(pool);
  resident_bytes_by_tid_.assign(table_.size(), 0);
  add_resident_bytes_index(fixed_resident_holds_);
  add_resident_bytes_index(pool_resident_holds_);
}

void PagedRuntime::set_fixed_resident_holds(std::vector<StepPiece> fixed) {
  for (const auto& piece : fixed_resident_holds_) set_resident_bytes_index(piece.object, 0);
  fixed_resident_holds_ = std::move(fixed);
  add_resident_bytes_index(fixed_resident_holds_);
}

void PagedRuntime::replace_fixed_holds(int tid, const std::vector<StepPiece>& pieces) {
  auto of_tid = [tid](const StepPiece& p) { return p.object == tid; };
  auto& holds = fixed_resident_holds_;
  holds.erase(std::remove_if(holds.begin(), holds.end(), of_tid), holds.end());
  holds.insert(holds.end(), pieces.begin(), pieces.end());
  set_resident_bytes_index(tid, 0);
  add_resident_bytes_index(pieces);
}

std::vector<StepPiece> PagedRuntime::resident_pieces() const {
  std::vector<StepPiece> out = fixed_resident_holds_;
  out.insert(out.end(), pool_resident_holds_.begin(), pool_resident_holds_.end());
  return out;
}

void PagedRuntime::probe_vmm_cost() {
  const size_t gran = dev_pool_.granule();
  const int dev = dev_pool_.device();
  {
    std::lock_guard<std::mutex> lock(vmm_cost_cache_mu());
    const auto& cache = vmm_cost_cache();
    auto it = cache.find(dev);
    if (it != cache.end() && it->second.granule_bytes == gran) {
      vmm_cost_ = it->second;
      return;
    }
  }
  const auto& api = vmm::driver();

  uintptr_t va = 0;
  uint64_t handle = 0;
  bool mapped = false;
  try {
    va = vmm::reserve(gran);
    handle = vmm::create(gran, /*host=*/false, dev);
    std::array<double, 5> map_samples{}, access_samples{}, unmap_samples{};
    for (int i = 0; i < 5; ++i) {
      auto t0 = vmm::Clock::now();
      vmm::check(api.map(va, gran, 0, handle, 0), "probing VMM map");
      map_samples[size_t(i)] = vmm::elapsed_ms(t0);
      mapped = true;

      t0 = vmm::Clock::now();
      vmm::access(va, gran, dev, /*cpu=*/false);
      access_samples[size_t(i)] = vmm::elapsed_ms(t0);

      t0 = vmm::Clock::now();
      vmm::check(api.unmap(va, gran), "probing VMM unmap");
      unmap_samples[size_t(i)] = vmm::elapsed_ms(t0);
      mapped = false;
    }
    api.release(handle);
    handle = 0;
    api.free_va(va, gran);
    va = 0;

    constexpr double kMinPositiveMs = 1e-6;  // clock floor (1 ns) so measured values are strictly > 0
    vmm_cost_.granule_bytes = gran;
    vmm_cost_.map_ms_per_granule = std::max(median_of(map_samples), kMinPositiveMs);
    vmm_cost_.access_ms_per_granule = std::max(median_of(access_samples), kMinPositiveMs);
    vmm_cost_.unmap_ms_per_granule = std::max(median_of(unmap_samples), kMinPositiveMs);
    {
      std::lock_guard<std::mutex> lock(vmm_cost_cache_mu());
      vmm_cost_cache()[dev] = vmm_cost_;
    }
  } catch (...) {
    if (mapped && va) api.unmap(va, gran);
    if (handle) api.release(handle);
    if (va) api.free_va(va, gran);
    throw;
  }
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
  d.bytes = 0;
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
  set_resident_bytes_index(tid, bytes);
  fixed_resident_holds_.push_back({tid, 0, bytes, 0});
}

void PagedRuntime::unpin_resident_object(int tid) {
  note_backing_change();
  pool_resident_holds_.erase(
      std::remove_if(pool_resident_holds_.begin(), pool_resident_holds_.end(),
                     [tid](const StepPiece& p) { return p.object == tid; }),
      pool_resident_holds_.end());
  set_resident_bytes_index(tid, 0);
  if (table_.get(tid).is_pool_resident()) {
    table_.unbind_resident_pool_range(tid);
    erase_pool_valid_tid(tid);
    return;
  }
  std::vector<StepPiece> to_rel;
  fixed_resident_holds_.erase(
      std::remove_if(fixed_resident_holds_.begin(), fixed_resident_holds_.end(),
                     [&](const StepPiece& p) {
                       if (p.object == tid) {
                         to_rel.push_back(p);
                         return true;
                       }
                       return false;
                     }),
      fixed_resident_holds_.end());
  for (const StepPiece& p : to_rel) {
    if (p.bytes > 0) table_.release_device_range(p.object, p.offset, p.bytes, &load_vmm_stats_);
  }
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

  // Collect granules already held by fixed_resident_holds_ for this object.
  std::vector<uint8_t> held(std::max(g1, rec.va_bytes / gran + 1), 0);
  for (const auto& sp : fixed_resident_holds_)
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
  replace_fixed_holds(tid, merged);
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
  for (const auto& sp : fixed_resident_holds_)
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
  replace_fixed_holds(tid, kept);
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
    if (!is_weight_object_class(rec.kind) || bytes == 0 || bytes > rec.va_bytes || rec.has_host_backing() ||
        rec.mapped_bytes > 0 || rec.is_pool_resident() || !rec.arena_bindings.empty()) {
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
  if (table_.stream_arena_mapped_bytes() == 0) {
    table_.reserve_stream_arena_va(target + load_arena_bytes_);
  }
  table_.ensure_stream_arena(target, &load_vmm_stats_);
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
    pool_resident_holds_.push_back({slot.tid, 0, slot.bytes, 0});
    set_resident_bytes_index(slot.tid, slot.bytes);
    decode_pool_layout_[slot.tid] = slot;
    decode_pool_end_bytes_ = std::max(decode_pool_end_bytes_, slot.offset + slot.bytes);
    first_pack_candidates_.erase(slot.tid);
    first_pack_planned_slots_.erase(slot.tid);
    first_pack_pool_tids_.insert(slot.tid);
    // No stale validity (a slot is valid only once its packer marks it).
    erase_pool_valid_tid(slot.tid);
  }
}

void PagedRuntime::drop_pool_validity_past(size_t mapped_bytes) noexcept {
  for (auto it = pool_valid_contents_.begin(); it != pool_valid_contents_.end();) {
    if (it->second.offset + it->second.bytes > mapped_bytes) {
      it = erase_pool_valid_it(it);
    } else {
      ++it;
    }
  }
}

size_t PagedRuntime::resident_bytes_for_object(int tid) const {
  if (tid < 0 || size_t(tid) >= resident_bytes_by_tid_.size()) return 0;
  return resident_bytes_by_tid_[size_t(tid)];
}

const uint8_t* PagedRuntime::resident_device_ptr(int tid) const {
  if (!is_resident_object(tid)) return nullptr;
  return table_.current_device_base_ptr(tid);
}

bool PagedRuntime::is_pool_contents_valid(int tid, size_t bytes) const {
  if (!table_.stream_arena_ptr() || uintptr_t(table_.stream_arena_ptr()) != pool_valid_va_base_) return false;
  const auto it = pool_valid_contents_.find(tid);
  if (it == pool_valid_contents_.end() || it->second.bytes != bytes) return false;
  const auto& rec = table_.get(tid);
  if (rec.is_pool_resident()) {
    return it->second.offset == rec.resident_pool_offset;
  }
  const auto dit = decode_pool_layout_.find(tid);
  return dit != decode_pool_layout_.end() && dit->second.offset == it->second.offset;
}

bool PagedRuntime::is_high_zone_vram_valid(int tid, size_t bytes) const {
  const auto* hz = executor_.find_high_zone_source(tid);
  if (!hz || hz->bytes < bytes) return false;
  if (!table_.stream_arena_ptr() || uintptr_t(table_.stream_arena_ptr()) != pool_valid_va_base_) return false;
  const auto it = pool_valid_contents_.find(tid);
  return it != pool_valid_contents_.end() && it->second.offset == hz->offset && it->second.bytes >= bytes;
}

void PagedRuntime::clear_pool_valid_contents() noexcept {
  unsettle();
  pool_valid_contents_.clear();
  pool_valid_spans_.clear();
}

std::unordered_map<int, PagedRuntime::PoolSlot>::iterator PagedRuntime::erase_pool_valid_it(
    std::unordered_map<int, PoolSlot>::iterator it) noexcept {
  unsettle();
  const auto sit = pool_valid_spans_.find(it->second.offset);
  if (sit != pool_valid_spans_.end() && sit->second.tid == it->first) {
    pool_valid_spans_.erase(sit);
  }
  return pool_valid_contents_.erase(it);
}

void PagedRuntime::erase_pool_valid_tid(int tid) noexcept {
  const auto it = pool_valid_contents_.find(tid);
  if (it != pool_valid_contents_.end()) (void)erase_pool_valid_it(it);
}

void PagedRuntime::mark_pool_contents_valid(int tid, size_t offset, size_t bytes) {
  const uintptr_t cur_va = uintptr_t(table_.stream_arena_ptr());
  if (!cur_va || bytes == 0) return;
  if (cur_va != pool_valid_va_base_) {
    clear_pool_valid_contents();
    pool_valid_va_base_ = cur_va;
  }
  unsettle();
  // Physical pool invariant: writing `tid` into [offset, offset + bytes) invalidates `tid`'s prior slot (if any)
  // AND any other previously valid object whose pool span overlaps [offset, offset + bytes).
  erase_pool_valid_tid(tid);
  const size_t hi = offset + bytes;
  auto sit = pool_valid_spans_.lower_bound(offset);
  if (sit != pool_valid_spans_.begin()) {
    auto prev = std::prev(sit);
    if (prev->second.offset + prev->second.bytes > offset) sit = prev;
  }
  while (sit != pool_valid_spans_.end() && sit->second.offset < hi) {
    pool_valid_contents_.erase(sit->second.tid);
    sit = pool_valid_spans_.erase(sit);
  }
  const PoolSlot slot{tid, offset, bytes};
  pool_valid_contents_[tid] = slot;
  pool_valid_spans_[offset] = slot;
}

bool PagedRuntime::is_runtime_populated(int tid, size_t bytes) const {
  if (bytes == 0 || !is_resident_object(tid)) return false;
  const auto& rec = table_.get(tid);
  if (rec.is_pool_resident()) return is_pool_contents_valid(tid, bytes);
  const auto it = runtime_populated_.find(tid);
  return it != runtime_populated_.end() && it->second == bytes && rec.mapped_bytes >= bytes;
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

std::vector<PagedRuntime::PoolSlot> PagedRuntime::high_zone_decode_pool_weights() const {
  std::vector<PoolSlot> out;
  if (!shared_phase_pool_enabled_ || !table_.stream_arena_ptr()) return out;
  const size_t mapped = table_.stream_arena_mapped_bytes();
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
    if (!is_weight_object_class(table_.get(tid).kind)) continue;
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

std::vector<PagedRuntime::PoolSlot> PagedRuntime::decode_pool_weights() const {
  std::vector<PoolSlot> out;
  if (!shared_phase_pool_enabled_ || !table_.stream_arena_ptr()) return out;
  const size_t mapped = table_.stream_arena_mapped_bytes();
  out.reserve(decode_pool_layout_.size());
  for (const auto& [tid, slot] : decode_pool_layout_) {
    if (!is_weight_object_class(table_.get(tid).kind)) continue;
    if (slot.bytes > 0 && slot.offset + slot.bytes <= mapped) out.push_back(slot);
  }
  std::sort(out.begin(), out.end(), [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
  return out;
}

uint8_t* PagedRuntime::decode_pool_ptr(int tid) const {
  if (!table_.stream_arena_ptr()) return nullptr;
  const auto it = decode_pool_layout_.find(tid);
  if (it == decode_pool_layout_.end()) return nullptr;
  if (it->second.offset + it->second.bytes > table_.stream_arena_mapped_bytes()) return nullptr;
  return table_.stream_arena_ptr() + it->second.offset;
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

// The load template describes maximum VA sizes. Clone only mutable state, never weights or
// transient workspaces. A recycled set lends no physical pages (its device granules are the pool's, at rest) and has
// no published key.
void PagedRuntime::attach_session(uint64_t id) {
  if (!id || sessions_.count(id)) throw std::logic_error("invalid or duplicate paged session");
  auto& objects = sessions_[id];
  if (!idle_sessions_.empty()) {
    objects = std::move(idle_sessions_.back());
    idle_sessions_.pop_back();
  }
  try {
    const std::vector<int> templates = table_.non_weight_objects();  // a copy: the loop adds objects
    for (int i : templates) {
      const auto& base = table_.get(i);
      if (!is_kv_or_state_kind(base.kind) || session_of_.count(i)) continue;
      const auto key = interfaces::scoped_object_key(interfaces::ObjectKind(base.kind),
          {interfaces::OwnerKind(base.owner_kind), base.owner_index}, base.part, interfaces::ObjectScope::session, id);
      if (table_.find_by_key(key) >= 0) throw std::logic_error("duplicate scoped session key");
      int tid;
      if (auto it = objects.find(i); it != objects.end()) {
        tid = it->second;
        table_.set_key(tid, key);
        table_.set_logical_bytes(tid, base.logical_bytes);
      } else {
        ObjectDesc d;
        d.name = base.name;
        d.kind = base.kind;
        d.owner_kind = base.owner_kind;
        d.owner_index = base.owner_index;
        d.part = base.part;
        d.key = key;
        d.slices = base.slices;
        d.persistent = base.persistent;
        d.bytes = base.logical_bytes;
        d.va_bytes = base.va_bytes;
        tid = table_.add_object(d);
        objects.emplace(i, tid);
      }
      session_of_[tid] = id;
    }
  } catch (...) {
    detach_session(id);
    throw;
  }
}

int PagedRuntime::session_object(uint64_t id, int template_tid) const {
  if (!id) return template_tid;
  return sessions_.at(id).at(template_tid);
}

void PagedRuntime::other_session_bytes(uint64_t id, uint64_t& device, uint64_t& pinned, uint64_t& pageable) const {
  for (const auto& [other, objects] : sessions_) {
    if (other == id) continue;
    for (const auto& [base, tid] : objects) {
      const auto& rec = table_.get(tid);
      device += rec.mapped_bytes;
      (rec.host_tier == HostTier::pageable ? pageable : pinned) += rec.host_mapped_bytes;
    }
  }
}

void PagedRuntime::detach_session(uint64_t id) {
  auto it = sessions_.find(id);
  if (it == sessions_.end()) return;
  // A session owns K/V and state objects: fixed-VA holds, never pool slots.
  fixed_resident_holds_.erase(std::remove_if(fixed_resident_holds_.begin(), fixed_resident_holds_.end(),
                                             [&](const StepPiece& sp) {
                                               const auto owner = session_of_.find(sp.object);
                                               return owner != session_of_.end() && owner->second == id;
                                             }),
                              fixed_resident_holds_.end());
  for (const auto& [base, tid] : it->second) {
    table_.rest_device(tid);  // the session that takes this set wants the same granules at the same addresses
    table_.release_host_backing(tid, &load_vmm_stats_);
    table_.clear_host_valid(tid);
    set_resident_bytes_index(tid, 0);
    host_read_tids_.erase(tid);
    kv_draft_epoch_.erase(tid);
    table_.set_key(tid, 0);
    session_of_[tid] = 0;
  }
  idle_sessions_.push_back(std::move(it->second));
  sessions_.erase(it);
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
  drain_evictions();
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
  return settled_ && settled_changes_ == table_.weight_changes() &&
         table_.stream_arena_mapped_bytes() >= decode_pool_end_bytes_;
}

bool PagedRuntime::plan_keeps_weights(const flyx_res_pass_plan& plan, uint32_t phase) const {
  StayingWeights stay;
  return weights_settled() && settled_weights_.match(pass_to_input(plan, phase, "plan_keeps_weights"), table_, &stay);
}

void PagedRuntime::settle_weights(const flyx_res_pass_plan& plan) {
  if (weights_settled()) return;
  unsettle();
  if (!has_plan_ || plan_phase_ != 1u || !shared_phase_pool_enabled_ || !table_.stream_arena_ptr() ||
      uintptr_t(table_.stream_arena_ptr()) != pool_valid_va_base_ || has_pending_evictions() ||
      !evict_pending_tids_.empty() || !first_pack_candidates_.empty() || !last_promoted_tids_.empty() ||
      !decode_streamed_tids_.empty() || !plan.objects || plan.n_objects != manifest_to_table_.size()) {
    return;
  }
  auto is_weight = [&](int tid) { return is_weight_object_class(table_.get(tid).kind); };
  if (std::any_of(fixed_resident_holds_.begin(), fixed_resident_holds_.end(),
                  [&](const StepPiece& p) { return is_weight(p.object); }) ||
      std::any_of(host_read_tids_.begin(), host_read_tids_.end(), is_weight)) {
    return;
  }
  std::vector<SettledWeights::Weight> weights;
  weights.reserve(pool_resident_holds_.size());
  size_t pool_end = 0;
  for (uint32_t i = 0; i < plan.n_objects; ++i) {
    const flyx_res_object& fo = plan.objects[i];
    if (fo.id != int32_t(i)) return;
    const int tid = manifest_to_table_[i];
    if (tid < 0) return;
    const ObjectRecord& rec = table_.get(tid);
    if (!is_weight_object_class(rec.kind)) continue;
    const auto slot = decode_pool_layout_.find(tid);
    // Resident at its slot of the decode layout, every byte valid there; no host copy still to release or to demote.
    if (int32_t(rec.kind) != fo.kind || fo.resident == 0 || fo.keep != FLYX_RES_KEEP_RESIDENT || fo.bytes == 0 ||
        (active_classes_mask_ & object_class_bit(rec.kind)) == 0 || !rec.is_pool_resident() ||
        rec.mapped_bytes != 0 || rec.is_arena_bound() || rec.logical_bytes != fo.bytes ||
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
  if (n == 0 || n != table_.size() - table_.non_weight_objects().size() || n != pool_resident_holds_.size() ||
      n != decode_pool_layout_.size() || n != pool_valid_contents_.size() || pool_end != decode_pool_end_bytes_) {
    return;
  }
  settled_weights_.set(std::move(weights));
  settled_changes_ = table_.weight_changes();
  settled_ = true;
}

PagedRuntime::ActiveEvictSegment* PagedRuntime::find_active_evict_seg(EvictSegmentRef ref) const noexcept {
  for (const auto& seg : active_evict_segs_) {
    if (seg->epoch == ref.epoch && seg->seg_idx == ref.index) return seg.get();
  }
  return nullptr;
}

void PagedRuntime::wait_segment_d2h_recorded(ActiveEvictSegment* seg) {
  if (!seg || seg->spec.dst_tier == EvictTier::pinned) return;
  std::unique_lock<std::mutex> lk(evict_mu_);
  evict_cv_.wait(lk, [&] { return seg->d2h_recorded || evict_ring_err_ != nullptr; });
  if (evict_ring_err_) {
    std::exception_ptr ep = evict_ring_err_;
    evict_ring_err_ = nullptr;
    lk.unlock();
    std::rethrow_exception(ep);
  }
}

void PagedRuntime::arm_async_evictions(std::vector<EvictSegment> segments) {
  if (segments.empty()) return;
  uint8_t* const arena_base = table_.stream_arena_ptr();
  if (!arena_base) {
    throw std::logic_error("paged PagedRuntime::arm_async_evictions: null stream_arena_ptr");
  }
  const uint64_t epoch = evict_tracker_.arm(segments);
  std::vector<HostTransferEngine::PageableD2hJob> ring_jobs;
  for (size_t s = 0; s < segments.size(); ++s) {
    auto seg = std::make_unique<ActiveEvictSegment>();
    seg->epoch = epoch;
    seg->seg_idx = s;
    seg->spec = std::move(segments[s]);
    CK(cudaEventCreateWithFlags(&seg->d2h_event, cudaEventDisableTiming));
    ActiveEvictSegment* seg_ptr = seg.get();
    for (const EvictClobber& item : seg->spec.items) {
      evict_pending_tids_.insert(item.object_id);
      runtime_populated_.erase(item.object_id);
    }
    if (seg->spec.dst_tier == EvictTier::pinned) {
      // A pinned host copy's D2H on the runtime's D2H lane, in its order with the phase switch's batches there.
      (void)lanes_.d2h([&](cudaStream_t lane) {
        for (const EvictClobber& item : seg->spec.items) {
          const ObjectRecord& rec = table_.get(item.object_id);
          CK(cudaMemcpyAsync(rec.host_ptr(), arena_base + item.slot_offset, item.slot_bytes, cudaMemcpyDeviceToHost,
                             lane));
        }
        CK(cudaEventRecord(seg->d2h_event, lane));
      });
      seg->d2h_recorded = true;
    } else {
      for (size_t ii = 0; ii < seg->spec.items.size(); ++ii) {
        const EvictClobber& item = seg->spec.items[ii];
        const ObjectRecord& rec = table_.get(item.object_id);
        HostTransferEngine::PageableD2hJob job;
        job.object_id = item.object_id;
        job.seg_idx = s;
        job.dev_src = arena_base + item.slot_offset;
        job.pageable_dst = rec.host_ptr();
        job.bytes = item.slot_bytes;
        job.seg_last = (ii + 1 == seg->spec.items.size());
        job.seg_d2h_event = seg->d2h_event;
        if (job.seg_last) {
          job.on_seg_d2h_recorded = [this, seg_ptr](size_t) {
            {
              std::lock_guard<std::mutex> lk(evict_mu_);
              seg_ptr->d2h_recorded = true;
            }
            evict_cv_.notify_all();
          };
        }
        job.on_job_host_done = [this, epoch](int tid, size_t) {
          {
            std::lock_guard<std::mutex> lk(evict_mu_);
            evict_pageable_done_items_.emplace_back(epoch, tid);
          }
          evict_cv_.notify_all();
        };
        ring_jobs.push_back(std::move(job));
      }
    }
    active_evict_segs_.push_back(std::move(seg));
  }
  if (!ring_jobs.empty()) {
    // The ring's copies go on the D2H lane too: in its order with the pinned evictions and the phase switch's batches.
    transfer_engine_.submit_pageable_d2h_batch(
        dev_pool_.device(), lanes_.stream(FenceStream::kD2H), std::move(ring_jobs), [this](std::exception_ptr ep) {
          {
            std::lock_guard<std::mutex> lk(evict_mu_);
            if (!evict_ring_err_) evict_ring_err_ = ep;
          }
          evict_cv_.notify_all();
        });
  }
}

void PagedRuntime::poll_evictions() {
  if (evict_tracker_.pending_count() == 0 && evict_pending_tids_.empty()) return;
  std::vector<std::pair<uint64_t, int>> pg_done;
  std::exception_ptr err;
  {
    std::lock_guard<std::mutex> lk(evict_mu_);
    pg_done.swap(evict_pageable_done_items_);
    err = evict_ring_err_;
    evict_ring_err_ = nullptr;
  }
  if (err) std::rethrow_exception(err);

  for (const auto& [ep, tid] : pg_done) {
    for (auto& seg : active_evict_segs_) {
      if (seg->epoch != ep || seg->spec.dst_tier != EvictTier::pageable || seg->host_done) continue;
      for (const EvictClobber& item : seg->spec.items) {
        if (item.object_id != tid) continue;
        if (seg->host_valid_applied.insert(tid).second) {
          table_.add_host_valid_range(tid, 0, item.slot_bytes);
        }
        if (seg->host_valid_applied.size() >= seg->spec.items.size()) {
          seg->d2h_done = true;
          seg->host_done = true;
          evict_tracker_.complete({seg->epoch, seg->seg_idx});
        }
        break;
      }
    }
  }
  for (auto& seg : active_evict_segs_) {
    if (seg->host_done || seg->spec.dst_tier != EvictTier::pinned) continue;
    const cudaError_t q = cudaEventQuery(seg->d2h_event);
    if (q == cudaSuccess) {
      for (const EvictClobber& item : seg->spec.items) {
        if (seg->host_valid_applied.insert(item.object_id).second) {
          table_.add_host_valid_range(item.object_id, 0, item.slot_bytes);
        }
      }
      seg->d2h_done = true;
      seg->host_done = true;
      evict_tracker_.complete({seg->epoch, seg->seg_idx});
    } else if (q != cudaErrorNotReady) {
      CK(q);
    }
  }
  // Recompute pending object set whenever anything progressed.
  evict_pending_tids_.clear();
  for (const auto& seg : active_evict_segs_) {
    if (seg->host_done) continue;
    for (const EvictClobber& item : seg->spec.items) {
      if (seg->host_valid_applied.count(item.object_id) == 0) {
        evict_pending_tids_.insert(item.object_id);
      }
    }
  }
}

void PagedRuntime::wait_evict_fences_for_range(cudaStream_t stream, size_t lo, size_t hi) {
  if (!stream || lo >= hi || evict_tracker_.pending_count() == 0) return;
  poll_evictions();
  if (evict_tracker_.pending_count() == 0) return;
  for (const EvictSegmentRef ref : evict_tracker_.pending_overlapping(lo, hi)) {
    ActiveEvictSegment* seg = find_active_evict_seg(ref);
    if (!seg || seg->d2h_done) continue;
    wait_segment_d2h_recorded(seg);
    CK(cudaStreamWaitEvent(stream, seg->d2h_event, 0));
  }
}

void PagedRuntime::wait_evict_for_object(int tid, cudaStream_t stream, bool host_cpu_read) {
  if (evict_pending_tids_.count(tid) == 0) return;
  poll_evictions();
  if (evict_pending_tids_.count(tid) == 0) return;
  for (const EvictSegmentRef ref : evict_tracker_.pending_for_object(tid)) {
    ActiveEvictSegment* seg = find_active_evict_seg(ref);
    if (!seg || seg->host_done || seg->host_valid_applied.count(tid) != 0) continue;
    if (!host_cpu_read && stream && seg->spec.dst_tier == EvictTier::pinned) {
      CK(cudaStreamWaitEvent(stream, seg->d2h_event, 0));
    } else if (seg->spec.dst_tier == EvictTier::pinned) {
      CK(cudaEventSynchronize(seg->d2h_event));
      poll_evictions();
    } else {
      for (;;) {
        poll_evictions();
        if (seg->host_done || seg->host_valid_applied.count(tid) != 0) break;
        std::unique_lock<std::mutex> lk(evict_mu_);
        evict_cv_.wait(lk, [&] {
          if (evict_ring_err_ != nullptr) return true;
          for (const auto& [ep, done_tid] : evict_pageable_done_items_) {
            if (ep == seg->epoch && done_tid == tid) return true;
          }
          return false;
        });
      }
    }
  }
}

bool PagedRuntime::poll_evict_object_ready(int tid) {
  if (evict_pending_tids_.count(tid) == 0) return true;
  poll_evictions();
  return evict_pending_tids_.count(tid) == 0;
}

std::vector<cudaEvent_t> PagedRuntime::collect_evict_events_for_range(size_t lo, size_t hi) {
  std::vector<cudaEvent_t> out;
  if (lo >= hi || evict_tracker_.pending_count() == 0) return out;
  poll_evictions();
  if (evict_tracker_.pending_count() == 0) return out;
  for (const EvictSegmentRef ref : evict_tracker_.pending_overlapping(lo, hi)) {
    ActiveEvictSegment* seg = find_active_evict_seg(ref);
    if (!seg || seg->d2h_done) continue;
    wait_segment_d2h_recorded(seg);
    out.push_back(seg->d2h_event);
  }
  return out;
}

std::vector<cudaEvent_t> PagedRuntime::collect_evict_events_for_object(int tid) {
  std::vector<cudaEvent_t> out;
  if (evict_pending_tids_.count(tid) == 0) return out;
  poll_evictions();
  if (evict_pending_tids_.count(tid) == 0) return out;
  for (const EvictSegmentRef ref : evict_tracker_.pending_for_object(tid)) {
    ActiveEvictSegment* seg = find_active_evict_seg(ref);
    if (!seg || seg->host_done || seg->host_valid_applied.count(tid) != 0) continue;
    if (seg->spec.dst_tier == EvictTier::pinned) {
      out.push_back(seg->d2h_event);
    }
  }
  return out;
}

void PagedRuntime::drain_evictions() {
  if (active_evict_segs_.empty()) return;
  bool any_pinned = false;
  for (const auto& seg : active_evict_segs_) {
    if (!seg->host_done && seg->spec.dst_tier == EvictTier::pinned) {
      any_pinned = true;
      break;
    }
  }
  if (any_pinned && d2h_stream_) {
    CK(cudaStreamSynchronize(d2h_stream_));
  }
  transfer_engine_.drain_d2h_ring();
  // A zero-slot worker used the driver fallback. Let the next pass try for pinned slots again.
  if (!transfer_engine_.d2h_ring_bytes()) transfer_engine_.release_d2h_ring();
  poll_evictions();
  for (auto& seg : active_evict_segs_) {
    if (!seg->host_done) {
      for (const EvictClobber& item : seg->spec.items) {
        if (seg->host_valid_applied.insert(item.object_id).second) {
          table_.add_host_valid_range(item.object_id, 0, item.slot_bytes);
        }
      }
      seg->d2h_done = true;
      seg->host_done = true;
      evict_tracker_.complete({seg->epoch, seg->seg_idx});
    }
  }
  active_evict_segs_.clear();
  evict_pending_tids_.clear();
}

void PagedRuntime::record_promoted_slots(const std::vector<PromotedArenaSlot>& slots) {
  if (slots.empty() || !table_.stream_arena_ptr()) return;
  const size_t mapped = table_.stream_arena_mapped_bytes();
  for (const PromotedArenaSlot& s : slots) {
    if (s.object < 0 || size_t(s.object) >= table_.size() || s.bytes == 0) continue;
    if (s.offset > mapped || s.bytes > mapped - s.offset) continue;
    mark_pool_contents_valid(s.object, s.offset, s.bytes);
    last_promoted_tids_.insert(s.object);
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
