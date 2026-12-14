// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_runtime.h"

#include "backends/cuda/runtime/paged/host_copy.h"
#include "core/interfaces/resource_manifest.h"
#include "backends/cuda/runtime/paged/paged_home.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace flyx::cuda::paged {
namespace {

uint64_t fallback_key(const flyx_res_object& fo) {
  const uint64_t k = uint64_t(uint8_t(fo.kind)) & 0xFFu;
  const uint64_t ok = uint64_t(uint8_t(fo.owner_kind)) & 0xFFu;
  const uint64_t oi = uint64_t(uint32_t(fo.owner_index)) & 0xFFFFFFu;
  const uint64_t pt = uint64_t(uint32_t(fo.part)) & 0xFFFFFFu;
  return (k << 56) | (ok << 48) | (oi << 24) | pt;
}

double median_of(std::array<double, 5> v) {
  std::sort(v.begin(), v.end());
  return v[2];
}

size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

bool is_kv_or_state_kind(ObjectClass k) {
  return k == ObjectClass::kv_exact || k == ObjectClass::kv_draft || k == ObjectClass::recurrent_state;
}

bool is_weight_class(ObjectClass k) {
  return k == ObjectClass::dense_weights || k == ObjectClass::expert_group || k == ObjectClass::embed_weights ||
         k == ObjectClass::head_weights || k == ObjectClass::drafter_weights;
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
    : dev_pool_(/*host=*/false, device, std::numeric_limits<size_t>::max(), std::move(on_dev_bytes)),
      host_pool_(/*host=*/true, dev_pool_.device(), std::numeric_limits<size_t>::max(), on_host_bytes),
      pageable_pool_(dev_pool_.granule(), std::numeric_limits<size_t>::max(), std::move(on_pageable_bytes)),
      table_(dev_pool_, host_pool_, register_audit, &pageable_pool_),
      transfer_engine_(std::move(on_host_bytes)),
      executor_(table_, &transfer_engine_),
      active_classes_mask_(active_classes_mask) {
  table_.set_lazy_pinned_arena_unmap(true);
  table_.set_lazy_pageable_arena_decommit(true);
  host_pool_.set_reclaim_callback([this](size_t need_bytes, VmmStats* stats) {
    table_.reclaim_idle_pinned_arena(need_bytes, stats);
  });
  pageable_pool_.set_reclaim_callback([this](size_t need_bytes) {
    table_.reclaim_idle_pageable_arena(need_bytes);
  });
  probe_vmm_cost();
}

PagedRuntime::~PagedRuntime() {
  host_pool_.set_reclaim_callback({});
  pageable_pool_.set_reclaim_callback({});
  // Drain every stream owned by the executor BEFORE unmapping any VMM VA ranges (F-04).
  executor_.drain();
  release_transition_resources();
  retire_resident_holds();
  release_direct_kv_holds();
  table_.release_all_device();
}

void PagedRuntime::ensure_transition_streams() {
  if (!d2h_stream_) CK(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking));
  if (!h2d_stream_) CK(cudaStreamCreateWithFlags(&h2d_stream_, cudaStreamNonBlocking));
}

void PagedRuntime::release_transition_resources() noexcept {
  if (d2h_stream_) {
    (void)cudaStreamSynchronize(d2h_stream_);
    (void)cudaStreamDestroy(d2h_stream_);
    d2h_stream_ = nullptr;
  }
  if (h2d_stream_) {
    (void)cudaStreamSynchronize(h2d_stream_);
    (void)cudaStreamDestroy(h2d_stream_);
    h2d_stream_ = nullptr;
  }
  transfer_engine_.release_transient_bounces();
}

size_t PagedRuntime::active_host_lent_bytes() const noexcept {
  const size_t lent = host_pool_.lent_bytes();
  const size_t idle = table_.pinned_arena_idle_bytes();
  return lent > idle ? (lent - idle) : 0;
}

size_t PagedRuntime::active_pageable_lent_bytes() const noexcept {
  const size_t lent = pageable_pool_.lent_bytes();
  const size_t idle = table_.pageable_arena_idle_bytes();
  return lent > idle ? (lent - idle) : 0;
}

void PagedRuntime::trim_host_pool_reclaiming(size_t keep_idle_bytes, VmmStats* stats) noexcept {
  if (keep_idle_bytes == 0) {
    table_.reclaim_idle_pageable_arena(std::numeric_limits<size_t>::max());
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
      table_.reclaim_idle_pinned_arena(need_free - pool_free, stats);
    }
  }
  host_pool_.trim(keep_idle_bytes, stats);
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
  resident_holds_.clear();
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

void PagedRuntime::rebuild_resident_bytes_index() {
  resident_bytes_by_tid_.assign(table_.size(), 0);
  for (const auto& piece : resident_holds_) {
    if (piece.object >= 0 && piece.bytes > 0) {
      const size_t idx = size_t(piece.object);
      if (idx >= resident_bytes_by_tid_.size()) resident_bytes_by_tid_.resize(idx + 1, 0);
      resident_bytes_by_tid_[idx] += piece.bytes;
    }
  }
}

void PagedRuntime::build_decode_pool_layout(const std::vector<StepPiece>& specs,
                                            const std::unordered_set<int>& permanent_fixed_tids,
                                            std::unordered_map<int, PoolSlot>* out_layout,
                                            size_t* out_end_bytes,
                                            const std::unordered_map<int, PoolSlot>* prev_layout,
                                            size_t base_offset,
                                            size_t ceiling_hint,
                                            size_t soft_ceiling_cap) const {
  size_t min_expert_bytes = std::numeric_limits<size_t>::max();
  size_t max_expert_bytes = 0;
  for (const auto& sp : specs) {
    if (sp.object < 0 || sp.bytes == 0 || permanent_fixed_tids.count(sp.object) != 0) continue;
    const auto& rec = table_.get(sp.object);
    if (rec.kind == ObjectClass::expert_group) {
      min_expert_bytes = std::min(min_expert_bytes, sp.bytes);
      max_expert_bytes = std::max(max_expert_bytes, sp.bytes);
    }
  }
  const bool multi_expert_sizes =
      (max_expert_bytes > min_expert_bytes && min_expert_bytes < std::numeric_limits<size_t>::max());
  auto zone_of = [&](const ObjectRecord& rec, size_t bytes) -> uint8_t {
    if (rec.kind == ObjectClass::drafter_weights) return 0;
    if (is_kv_or_state_kind(rec.kind)) return 1;
    // Place always-resident dense/head/embed weights (zone 5) and pageable expert weights (zones 6..7) in the
    // protected high-zone slabs above prefill's [0..needed_arena_bytes) arena so dense/head (0% eviction churn) and
    // slow pageable weights survive prefill untouched with zero reload copy.
    const bool is_pg = (rec.host_tier == HostTier::pageable) || (rec.planned_host_pageable == 1) ||
                       (rec.planned_host_pageable != 0 && rec.host_pageable);
    if (rec.kind == ObjectClass::expert_group) {
      if (is_pg) return (multi_expert_sizes && bytes > min_expert_bytes) ? 6 : 7;
      return (multi_expert_sizes && bytes > min_expert_bytes) ? 2 : 4;
    }
    return 5;
  };

  std::vector<SharedPoolItem> items;
  items.reserve(specs.size());
  for (const auto& sp : specs) {
    if (sp.object < 0 || sp.bytes == 0 || permanent_fixed_tids.count(sp.object) != 0) continue;
    const auto& rec = table_.get(sp.object);
    const bool kv = is_kv_or_state_kind(rec.kind);
    const size_t slot_bytes = kv ? std::max(sp.bytes, rec.logical_bytes) : sp.bytes;
    items.push_back(SharedPoolItem{sp.object, slot_bytes, zone_of(rec, slot_bytes)});
  }

  SharedPoolParams params;
  params.base_offset = base_offset;
  params.granule_bytes = std::max<size_t>(dev_pool_.granule(), 256u);
  params.ceiling_hint = ceiling_hint;
  size_t cap_ceiling = soft_ceiling_cap;
  if (dev_pool_.cap_bytes() < std::numeric_limits<size_t>::max()) {
    const size_t total_mapped = table_.total_mapped_device_bytes();
    const size_t arena_mapped = table_.stream_arena_mapped_bytes();
    const size_t non_arena_dev = total_mapped > arena_mapped ? (total_mapped - arena_mapped) : 0;
    const size_t dev_arena_cap =
        (dev_pool_.cap_bytes() >= non_arena_dev) ? (dev_pool_.cap_bytes() - non_arena_dev) : 0;
    cap_ceiling = std::min(cap_ceiling, dev_arena_cap);
  }
  params.max_soft_ceiling = cap_ceiling;
  (void)SharedPoolAllocator::solve(items, prev_layout, params, out_layout, out_end_bytes);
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

void PagedRuntime::prewarm_pools(size_t dev_bytes, size_t host_bytes, size_t dev_cap, size_t host_cap,
                                 VmmStats* stats, size_t pageable_cap) {
  if (dev_cap < std::numeric_limits<size_t>::max()) dev_pool_.set_cap_bytes(dev_cap);
  if (host_cap < std::numeric_limits<size_t>::max()) host_pool_.set_cap_bytes(host_cap);
  if (pageable_cap < std::numeric_limits<size_t>::max()) pageable_pool_.set_cap_bytes(pageable_cap);
  if (dev_bytes > 0) dev_pool_.prewarm(dev_bytes, stats);
  if (host_bytes > 0) host_pool_.prewarm(host_bytes, stats);
}

int PagedRuntime::find_object_by_key(uint64_t key) const {
  const auto it = key_to_id_.find(key);
  return it == key_to_id_.end() ? -1 : it->second;
}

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
  const StepPiece sp{tid, 0, bytes, 0};
  resident_holds_.push_back(sp);
  set_resident_bytes_index(tid, bytes);
  fixed_resident_holds_.push_back(sp);
}

void PagedRuntime::unpin_resident_object(int tid) {
  note_backing_change();
  resident_holds_.erase(
      std::remove_if(resident_holds_.begin(), resident_holds_.end(),
                     [tid](const StepPiece& p) { return p.object == tid; }),
      resident_holds_.end());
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
  for (const auto& sp : fixed_resident_holds_) {
    if (sp.object != tid || sp.bytes == 0) continue;
    const size_t s0 = sp.offset / gran;
    const size_t s1 = (sp.offset + sp.bytes + gran - 1) / gran;
    for (size_t g = s0; g < s1 && g < held.size(); ++g) held[g] = 1;
  }
  std::vector<std::pair<size_t, size_t>> missing_runs;
  size_t g = g0;
  while (g < g1) {
    if (held[g]) {
      ++g;
      continue;
    }
    const size_t r0 = g;
    while (g < g1 && !held[g]) ++g;
    const size_t lo = r0 * gran;
    const size_t hi = std::min(g * gran, rec.va_bytes);
    if (hi > lo) missing_runs.emplace_back(lo, hi - lo);
  }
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
  for (size_t idx = 0; idx < held.size();) {
    if (!held[idx]) {
      ++idx;
      continue;
    }
    const size_t r0 = idx;
    while (idx < held.size() && held[idx]) ++idx;
    const size_t lo = r0 * gran;
    const size_t hi = std::min(idx * gran, rec.va_bytes);
    if (hi > lo) merged.push_back({tid, 0, hi - lo, lo});
  }
  fixed_resident_holds_.erase(
      std::remove_if(fixed_resident_holds_.begin(), fixed_resident_holds_.end(),
                     [tid](const StepPiece& p) { return p.object == tid; }),
      fixed_resident_holds_.end());
  resident_holds_.erase(
      std::remove_if(resident_holds_.begin(), resident_holds_.end(),
                     [tid](const StepPiece& p) { return p.object == tid; }),
      resident_holds_.end());
  for (const StepPiece& p : merged) {
    fixed_resident_holds_.push_back(p);
    resident_holds_.push_back(p);
  }
  rebuild_resident_bytes_index();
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
  for (const auto& sp : fixed_resident_holds_) {
    if (sp.object != tid || sp.bytes == 0) continue;
    const size_t s0 = sp.offset / gran;
    const size_t s1 = std::min(n_gran, (sp.offset + sp.bytes + gran - 1) / gran);
    for (size_t g = s0; g < s1; ++g) {
      old_g[g] = 1;
      any_old = true;
    }
  }
  if (!any_old) return false;
  for (const auto& [lo, len] : keep_spans) {
    if (len == 0 || lo >= rec.va_bytes) continue;
    const size_t hi = std::min(lo + len, rec.va_bytes);
    const size_t s0 = lo / gran;
    const size_t s1 = std::min(n_gran, (hi + gran - 1) / gran);
    for (size_t g = s0; g < s1; ++g) keep_g[g] = 1;
  }
  std::vector<std::pair<size_t, size_t>> release_runs;
  for (size_t g = 0; g < n_gran;) {
    if (!(old_g[g] && !keep_g[g])) {
      ++g;
      continue;
    }
    const size_t r0 = g;
    while (g < n_gran && old_g[g] && !keep_g[g]) ++g;
    const size_t lo = r0 * gran;
    const size_t hi = std::min(g * gran, rec.va_bytes);
    if (hi > lo) release_runs.emplace_back(lo, hi - lo);
  }
  if (release_runs.empty()) return false;
  note_backing_change();
  for (const auto& [lo, len] : release_runs) {
    table_.release_device_range(tid, lo, len, &load_vmm_stats_);
  }
  runtime_populated_.erase(tid);
  std::vector<StepPiece> kept;
  for (size_t g = 0; g < n_gran;) {
    if (!(old_g[g] && keep_g[g])) {
      ++g;
      continue;
    }
    const size_t r0 = g;
    while (g < n_gran && old_g[g] && keep_g[g]) ++g;
    const size_t lo = r0 * gran;
    const size_t hi = std::min(g * gran, rec.va_bytes);
    if (hi > lo) kept.push_back({tid, 0, hi - lo, lo});
  }
  fixed_resident_holds_.erase(
      std::remove_if(fixed_resident_holds_.begin(), fixed_resident_holds_.end(),
                     [tid](const StepPiece& p) { return p.object == tid; }),
      fixed_resident_holds_.end());
  resident_holds_.erase(
      std::remove_if(resident_holds_.begin(), resident_holds_.end(),
                     [tid](const StepPiece& p) { return p.object == tid; }),
      resident_holds_.end());
  for (const StepPiece& p : kept) {
    fixed_resident_holds_.push_back(p);
    resident_holds_.push_back(p);
  }
  rebuild_resident_bytes_index();
  if (rec.kind == ObjectClass::kv_draft) {
    kv_draft_epoch_[tid] = next_kv_draft_epoch_++;
  }
  return true;
}

void PagedRuntime::adopt_first_pack_candidate(int tid) {
  if (first_pack_candidates_.erase(tid) != 0) session_resident_tids_.insert(tid);
}

void PagedRuntime::adopt_first_pack_candidates() {
  for (int tid : first_pack_candidates_) session_resident_tids_.insert(tid);
  first_pack_candidates_.clear();
}

void PagedRuntime::place_first_pack_in_pool(const std::vector<std::pair<int, size_t>>& items) {
  if (items.empty()) return;
  if (executor_.in_pass()) {
    throw std::logic_error("paged PagedRuntime::place_first_pack_in_pool: cannot place objects while a pass is active");
  }
  std::vector<StepPiece> specs;
  specs.reserve(items.size());
  std::unordered_set<int> seen;
  for (const auto& [tid, bytes] : items) {
    if (!is_first_pack_candidate(tid) || !seen.insert(tid).second) {
      throw std::logic_error("paged PagedRuntime::place_first_pack_in_pool: object " + std::to_string(tid) +
                             " is not an open first-pack candidate");
    }
    const ObjectRecord& rec = table_.get(tid);
    if (rec.kind != ObjectClass::expert_group || bytes == 0 || bytes > rec.va_bytes || rec.has_host_backing() ||
        rec.mapped_bytes > 0 || rec.is_pool_resident() || !rec.arena_bindings.empty()) {
      throw std::logic_error("paged PagedRuntime::place_first_pack_in_pool: object '" + rec.name +
                             "' is not an unplaced expert group of " + std::to_string(bytes) + " B");
    }
    specs.push_back({tid, 0, bytes, 0});
  }
  // Fresh 256-byte slots (the pool's own solver and zones, as a decode layout lays them) above every slot bound now:
  // nothing bound moves, nothing placed overlaps it.
  size_t base = 0;
  for (size_t i = 0; i < table_.size(); ++i) {
    const auto& rec = table_.get(int(i));
    if (rec.is_pool_resident()) base = std::max(base, rec.resident_pool_offset + rec.resident_pool_bytes);
  }
  std::unordered_map<int, PoolSlot> layout;
  size_t end = 0;
  build_decode_pool_layout(specs, /*permanent_fixed_tids=*/{}, &layout, &end, /*prev_layout=*/nullptr, align256(base));
  if (layout.size() != specs.size()) {
    throw std::logic_error("paged PagedRuntime::place_first_pack_in_pool: the pool layout lost an object");
  }
  for (const auto& sp : specs) {
    const auto it = layout.find(sp.object);
    if (it == layout.end() || it->second.bytes != sp.bytes || (it->second.offset & 255u) != 0) {
      throw std::logic_error("paged PagedRuntime::place_first_pack_in_pool: the pool layout misplaced an object");
    }
  }
  const size_t gran = dev_pool_.granule();
  const size_t target = vmm::round_up(end, gran);
  if (table_.stream_arena_mapped_bytes() == 0) {
    // Nothing mapped yet: reserve VA for the phase-2 plan's arena on top of these slots (and the device cap, as
    // ensure_stream_arena pads a relocation), so a first prefill growing the pool maps in place instead of moving it.
    const size_t cap = dev_pool_.cap_bytes();
    const size_t cap_hint = (cap < std::numeric_limits<size_t>::max()) ? cap : size_t(0);
    const size_t pad = std::min<size_t>(std::max<size_t>(target / 4u, size_t(64) << 20), size_t(4) << 30);
    table_.reserve_stream_arena_va(std::max({target + load_arena_bytes_, target + pad, cap_hint}));
  }
  const uintptr_t va_before = uintptr_t(table_.stream_arena_ptr());
  const size_t mapped_before = table_.stream_arena_mapped_bytes();
  table_.ensure_stream_arena(target, &load_vmm_stats_);
  rebase_single_copy_pool_validity(va_before, mapped_before);
  note_backing_change();
  std::vector<int> bound;
  try {
    for (const auto& sp : specs) {
      const PoolSlot& slot = layout.at(sp.object);
      table_.bind_resident_pool_range(sp.object, slot.offset, slot.bytes);
      bound.push_back(sp.object);
    }
  } catch (...) {
    for (int tid : bound) table_.unbind_resident_pool_range(tid);
    throw;
  }
  for (const auto& sp : specs) {
    resident_holds_.push_back(sp);
    set_resident_bytes_index(sp.object, sp.bytes);
    first_pack_candidates_.erase(sp.object);
    first_pack_pool_tids_.insert(sp.object);
    // No stale validity (a slot is valid only once its packer marks it).
    erase_pool_valid_tid(sp.object);
  }
}

void PagedRuntime::rebase_single_copy_pool_validity(uintptr_t old_va, size_t preserved_bytes) noexcept {
  const uintptr_t cur_va = uintptr_t(table_.stream_arena_ptr());
  if (old_va == 0 || cur_va == 0 || cur_va == old_va || pool_valid_va_base_ != old_va) return;
  std::vector<PoolSlot> kept;
  for (const auto& [tid, slot] : pool_valid_contents_) {
    if (slot.offset + slot.bytes > preserved_bytes) continue;
    const ObjectRecord& rec = table_.get(tid);
    if (!is_weight_class(rec.kind) || rec.has_host_copy() || rec.external_host) continue;
    kept.push_back(slot);
  }
  clear_pool_valid_contents();
  pool_valid_va_base_ = cur_va;
  for (const PoolSlot& s : kept) {
    pool_valid_contents_[s.tid] = s;
    pool_valid_spans_[s.offset] = s;
  }
}

void PagedRuntime::drop_pool_validity_past(size_t mapped_bytes) noexcept {
  for (auto it = pool_valid_contents_.begin(); it != pool_valid_contents_.end();) {
    if (it->second.offset + it->second.bytes > mapped_bytes) {
      const auto sit = pool_valid_spans_.find(it->second.offset);
      if (sit != pool_valid_spans_.end() && sit->second.tid == it->first) pool_valid_spans_.erase(sit);
      it = pool_valid_contents_.erase(it);
    } else {
      ++it;
    }
  }
}

void PagedRuntime::move_device_to_host(int tid, HostTier dst_tier, cudaStream_t d2h_stream, uint8_t* bounce_pinned,
                                       size_t bounce_bytes) {
  if (executor_.in_pass()) {
    throw std::logic_error("paged PagedRuntime::move_device_to_host: cannot move object while a pass is active");
  }
  note_backing_change();
  if (dst_tier == HostTier::none) {
    throw std::invalid_argument("paged PagedRuntime::move_device_to_host: dst_tier cannot be HostTier::none");
  }
  const auto& rec0 = table_.get(tid);
  const size_t len = rec0.logical_bytes > 0
                         ? rec0.logical_bytes
                         : (rec0.is_pool_resident() ? rec0.resident_pool_bytes : rec0.mapped_bytes);
  if (len == 0) return;
  if (!table_.device_range_resident_or_bound(tid, 0, len)) {
    throw std::logic_error("paged PagedRuntime::move_device_to_host: device range is not resident/mapped for " +
                           rec0.name);
  }

  // If the object already had stale host backing in another tier, release it first because device holds the live copy.
  if (rec0.has_host_backing() && !rec0.external_host && rec0.host_tier != dst_tier) {
    table_.release_host_backing(tid, &load_vmm_stats_);
  }
  table_.ensure_host_backing(tid, len, dst_tier, &load_vmm_stats_);

  if (!d2h_stream) {
    ensure_transition_streams();
    d2h_stream = d2h_stream_;
  }
  const auto& rec = table_.get(tid);
  const uint8_t* dev_src = table_.current_device_ptr(tid, 0, len);
  const bool synced =
      copy_d2h_host_aware(rec.host_ptr(), dst_tier, dev_src, len, d2h_stream, bounce_pinned, bounce_bytes);
  if (!synced) CK(cudaStreamSynchronize(d2h_stream));

  table_.add_host_valid_range(tid, 0, len);
  table_.clear_dirty_range(tid, 0, len);

  // Release device backing only AFTER D2H synchronization has completed.
  const bool was_res = is_resident_object(tid);
  unpin_resident_object(tid);
  if (!was_res && table_.get(tid).mapped_bytes > 0) {
    table_.unmap_device(tid, &load_vmm_stats_);
  }
}

void PagedRuntime::move_host_to_device(int tid, bool release_host, cudaStream_t h2d_stream, uint8_t* bounce_pinned,
                                       size_t bounce_bytes, size_t target_pool_offset) {
  if (executor_.in_pass()) {
    throw std::logic_error("paged PagedRuntime::move_host_to_device: cannot move object while a pass is active");
  }
  note_backing_change();
  const auto& rec = table_.get(tid);
  const size_t len = rec.logical_bytes > 0 ? rec.logical_bytes : rec.va_bytes;
  if (len == 0) return;
  if (!rec.host_ptr() || rec.host_valid.empty()) {
    throw std::logic_error("paged PagedRuntime::move_host_to_device: no valid host copy for " + rec.name);
  }

  // Allocate target device backing if not already resident at the requested placement.
  if (target_pool_offset != ObjectRecord::kNoPoolOffset) {
    if (!rec.is_pool_resident() || rec.resident_pool_offset != target_pool_offset || rec.resident_pool_bytes < len) {
      if (rec.is_pool_resident()) table_.unbind_resident_pool_range(tid);
      table_.bind_resident_pool_range(tid, target_pool_offset, len);
    }
    if (!is_resident_object(tid)) {
      resident_holds_.push_back({tid, 0, len, 0});
      set_resident_bytes_index(tid, len);
    }
  } else if (!table_.device_range_resident_or_bound(tid, 0, len)) {
    pin_resident_object(tid, len);
  }

  if (!h2d_stream) {
    ensure_transition_streams();
    h2d_stream = h2d_stream_;
  }
  bool any_async = false;
  auto h2d_copy = [this](uint8_t* dst, const uint8_t* src, size_t n) {
    transfer_engine_.parallel_memcpy(dst, src, n, /*dst_write_combined=*/true);
  };
  for (const auto& [begin, end] : rec.host_valid) {
    const size_t lo = begin;
    const size_t hi = std::min(end, len);
    if (hi <= lo) continue;
    uint8_t* dst = table_.current_device_ptr(tid, lo, hi - lo);
    const bool synced = copy_h2d_host_aware(dst, rec.host_ptr() + lo, rec.host_tier, hi - lo, h2d_stream,
                                            bounce_pinned, bounce_bytes, h2d_copy);
    if (!synced) any_async = true;
  }
  if (any_async) CK(cudaStreamSynchronize(h2d_stream));

  if (target_pool_offset != ObjectRecord::kNoPoolOffset) {
    mark_pool_contents_valid(tid, target_pool_offset, len);
  }
  table_.clear_dirty_range(tid, 0, len);

  // Single-copy ownership: return host granules immediately after H2D event completes.
  if (release_host && !rec.external_host) {
    table_.release_host_backing(tid, &load_vmm_stats_);
  }
}

PagedRuntime::SeesawTransitionStats PagedRuntime::execute_seesaw_transition(const SeesawTransitionSpec& spec) {
  if (executor_.in_pass()) {
    throw std::logic_error("paged PagedRuntime::execute_seesaw_transition: cannot transition while a pass is active");
  }
  note_backing_change();
  const auto t0 = vmm::Clock::now();
  ensure_transition_streams();

  SeesawTransitionStats stats{};
  const size_t gran = dev_pool_.granule();

  // Step 1: Q_shrink — discard device-only / non-single-copy objects first to maximize headroom.
  for (int tid : spec.q_shrink) {
    if (tid < 0) continue;
    const bool was_res = is_resident_object(tid);
    unpin_resident_object(tid);
    if (!was_res && table_.get(tid).mapped_bytes > 0) {
      table_.unmap_device(tid, &load_vmm_stats_);
    }
  }

  auto obj_len = [&](int tid) -> size_t {
    const auto& r = table_.get(tid);
    return r.logical_bytes > 0 ? r.logical_bytes
                               : (r.is_pool_resident() ? r.resident_pool_bytes : r.va_bytes);
  };
  auto dev_avail = [&]() -> size_t {
    const size_t cap = dev_pool_.cap_bytes();
    if (cap == std::numeric_limits<size_t>::max()) return cap;
    const size_t lent = dev_pool_.lent_bytes();
    return cap > lent ? (cap - lent) : 0;
  };
  auto host_avail = [&](HostTier tier) -> size_t {
    if (tier == HostTier::pageable) {
      const size_t cap = pageable_pool_.cap_bytes();
      if (cap == std::numeric_limits<size_t>::max()) return cap;
      const size_t lent = active_pageable_lent_bytes();
      return cap > lent ? (cap - lent) : 0;
    }
    const size_t cap = host_pool_.cap_bytes();
    if (cap == std::numeric_limits<size_t>::max()) return cap;
    const size_t lent = active_host_lent_bytes();
    return cap > lent ? (cap - lent) : 0;
  };
  auto dev_need = [&](const SeesawH2dMove& m) -> size_t {
    if (m.pool_offset != ObjectRecord::kNoPoolOffset) return 0;
    const size_t len = obj_len(m.tid);
    if (table_.device_range_resident_or_bound(m.tid, 0, len)) return 0;
    return vmm::round_up(len, gran);
  };
  auto host_need = [&](const SeesawD2hMove& m) -> size_t {
    const auto& r = table_.get(m.tid);
    const size_t len = obj_len(m.tid);
    if (r.has_host_backing() && r.host_tier == m.dst_tier) return 0;
    // Conservative granule upper bound for packed arena boundary overlap.
    return vmm::round_up(len, gran) + (r.kind == ObjectClass::expert_group ? gran : 0);
  };

  // Obtain direction-separated pinned bounce buffers (outside host_pool_/pageable_pool_ caps):
  //   - bounce_ptr (D2H + Case D deadlock breaker): ALWAYS cached (cudaHostAllocDefault) because CPU reads from it.
  //   - h2d_bounce_ptr (H2D-only): Write-Combining (cudaHostAllocWriteCombined) unless bounce_bytes_override > 0.
  const size_t want_bounce =
      spec.bounce_bytes_override > 0 ? std::max(gran, vmm::round_up(spec.bounce_bytes_override, gran))
                                     : (size_t(64) << 20);
  uint8_t* bounce_ptr = nullptr;
  size_t bounce_cap = 0;
  auto ensure_bounce = [&]() {
    if (bounce_ptr) return;
    if (spec.bounce_bytes_override > 0) {
      // Honor explicit override strictly (used by tests verifying chunked bounce on small bounce buffers).
      bounce_ptr = transfer_engine_.acquire_exact_cached_bounce(want_bounce);
      bounce_cap = want_bounce;
    } else {
      bounce_ptr = transfer_engine_.acquire_d2h_cached_bounce(want_bounce, &bounce_cap, gran,
                                                              [this] { trim_host_pool_reclaiming(0); });
    }
  };
  uint8_t* h2d_bounce_ptr = nullptr;
  size_t h2d_bounce_cap = 0;
  auto ensure_h2d_bounce = [&]() {
    if (h2d_bounce_ptr) return;
    if (spec.bounce_bytes_override > 0) {
      ensure_bounce();
      h2d_bounce_ptr = bounce_ptr;
      h2d_bounce_cap = bounce_cap;
    } else {
      h2d_bounce_ptr = transfer_engine_.acquire_h2d_wc_bounce(
          want_bounce, &h2d_bounce_cap, gran, /*can_borrow_stage_buf=*/executor_.stage_idle(),
          [this] { trim_host_pool_reclaiming(0); });
    }
  };

  std::vector<SeesawD2hMove> rem_d2h = spec.q_d2h;
  std::vector<SeesawH2dMove> rem_h2d = spec.q_h2d;

  // Step 2: Full-duplex paired seesaw loop (H2D on h2d_stream_ + D2H on d2h_stream_, releasing source pages right
  // after each side's event completes, with O(1) bounce deadlock breaker when both pools are 100% full).
  while (!rem_d2h.empty() || !rem_h2d.empty()) {
    int di = -1;
    for (size_t i = 0; i < rem_d2h.size(); ++i) {
      if (host_need(rem_d2h[i]) <= host_avail(rem_d2h[i].dst_tier)) {
        di = int(i);
        break;
      }
    }
    int hi = -1;
    for (size_t i = 0; i < rem_h2d.size(); ++i) {
      if (dev_need(rem_h2d[i]) <= dev_avail()) {
        hi = int(i);
        break;
      }
    }

    // Case A: Both directions fit — issue true full-duplex concurrent H2D + D2H when both sides are pinned!
    if (di >= 0 && hi >= 0) {
      const SeesawD2hMove dm = rem_d2h[size_t(di)];
      const SeesawH2dMove hm = rem_h2d[size_t(hi)];
      const auto& hrec = table_.get(hm.tid);
      const size_t d_len = obj_len(dm.tid);
      const size_t h_len = obj_len(hm.tid);
      if (dm.dst_tier == HostTier::pinned && hrec.host_tier == HostTier::pinned && hrec.host_range_valid(0, h_len)) {
        if (table_.get(dm.tid).has_host_backing() && !table_.get(dm.tid).external_host &&
            table_.get(dm.tid).host_tier != HostTier::pinned) {
          table_.release_host_backing(dm.tid, &load_vmm_stats_);
        }
        table_.ensure_host_backing(dm.tid, d_len, HostTier::pinned, &load_vmm_stats_);
        if (hm.pool_offset != ObjectRecord::kNoPoolOffset) {
          if (!hrec.is_pool_resident() || hrec.resident_pool_offset != hm.pool_offset) {
            if (hrec.is_pool_resident()) table_.unbind_resident_pool_range(hm.tid);
            table_.bind_resident_pool_range(hm.tid, hm.pool_offset, h_len);
          }
          if (!is_resident_object(hm.tid)) {
            resident_holds_.push_back({hm.tid, 0, h_len, 0});
            set_resident_bytes_index(hm.tid, h_len);
          }
        } else if (!table_.device_range_resident_or_bound(hm.tid, 0, h_len)) {
          pin_resident_object(hm.tid, h_len);
        }

        // Launch full-duplex PCIe 5.0 transfers simultaneously on d2h_stream_ and h2d_stream_.
        CK(cudaMemcpyAsync(table_.get(dm.tid).host_ptr(), table_.current_device_ptr(dm.tid, 0, d_len), d_len,
                           cudaMemcpyDeviceToHost, d2h_stream_));
        CK(cudaMemcpyAsync(table_.current_device_ptr(hm.tid, 0, h_len), table_.get(hm.tid).host_ptr(), h_len,
                           cudaMemcpyHostToDevice, h2d_stream_));
        CK(cudaStreamSynchronize(d2h_stream_));
        CK(cudaStreamSynchronize(h2d_stream_));

        table_.add_host_valid_range(dm.tid, 0, d_len);
        table_.clear_dirty_range(dm.tid, 0, d_len);
        const bool was_res = is_resident_object(dm.tid);
        unpin_resident_object(dm.tid);
        if (!was_res && table_.get(dm.tid).mapped_bytes > 0) table_.unmap_device(dm.tid, &load_vmm_stats_);

        if (hm.pool_offset != ObjectRecord::kNoPoolOffset) {
          mark_pool_contents_valid(hm.tid, hm.pool_offset, h_len);
        }
        table_.clear_dirty_range(hm.tid, 0, h_len);
        if (hm.release_host && !table_.get(hm.tid).external_host) {
          table_.release_host_backing(hm.tid, &load_vmm_stats_);
        }
        ++stats.d2h_moves;
        ++stats.h2d_moves;
        stats.d2h_bytes += d_len;
        stats.h2d_bytes += h_len;
        rem_d2h.erase(rem_d2h.begin() + di);
        rem_h2d.erase(rem_h2d.begin() + hi);
        continue;
      }
      // Mixed pageable/pinned pair: execute both moves via direction-separated bounce helpers.
      if (dm.dst_tier == HostTier::pageable) ensure_bounce();
      if (hrec.host_tier == HostTier::pageable) ensure_h2d_bounce();
      move_device_to_host(dm.tid, dm.dst_tier, d2h_stream_, bounce_ptr, bounce_cap);
      move_host_to_device(hm.tid, hm.release_host, h2d_stream_, h2d_bounce_ptr, h2d_bounce_cap, hm.pool_offset);
      ++stats.d2h_moves;
      ++stats.h2d_moves;
      stats.d2h_bytes += d_len;
      stats.h2d_bytes += h_len;
      rem_d2h.erase(rem_d2h.begin() + di);
      rem_h2d.erase(rem_h2d.begin() + hi);
      continue;
    }

    // Case B: Only D2H fits right now -> drain it to free VRAM for H2D!
    if (di >= 0) {
      const SeesawD2hMove dm = rem_d2h[size_t(di)];
      const size_t d_len = obj_len(dm.tid);
      if (dm.dst_tier == HostTier::pageable) ensure_bounce();
      move_device_to_host(dm.tid, dm.dst_tier, d2h_stream_, bounce_ptr, bounce_cap);
      ++stats.d2h_moves;
      stats.d2h_bytes += d_len;
      rem_d2h.erase(rem_d2h.begin() + di);
      continue;
    }

    // Case C: Only H2D fits right now -> drain it to free Host RAM for D2H!
    if (hi >= 0) {
      const SeesawH2dMove hm = rem_h2d[size_t(hi)];
      const size_t h_len = obj_len(hm.tid);
      if (table_.get(hm.tid).host_tier == HostTier::pageable) ensure_h2d_bounce();
      move_host_to_device(hm.tid, hm.release_host, h2d_stream_, h2d_bounce_ptr, h2d_bounce_cap, hm.pool_offset);
      ++stats.h2d_moves;
      stats.h2d_bytes += h_len;
      rem_h2d.erase(rem_h2d.begin() + hi);
      continue;
    }

    // Case D: DEADLOCK BREAKER — neither pool can accept a whole object!
    if (rem_d2h.empty()) {
      const size_t need = dev_need(rem_h2d.front());
      throw OutOfDeviceMemory("paged PhaseTransitionExecutor: VRAM cap exceeded (" + std::to_string(need) +
                              " B needed, " + std::to_string(dev_avail()) + " B available, no D2H left)");
    }
    if (rem_h2d.empty()) {
      const size_t need = host_need(rem_d2h.front());
      throw OutOfHostMemory("paged PhaseTransitionExecutor: host pool cap exceeded (" + std::to_string(need) +
                            " B needed, " + std::to_string(host_avail(rem_d2h.front().dst_tier)) +
                            " B available, no H2D left)");
    }

    ensure_bounce();
    // Pick smallest remaining D2H object and smallest remaining H2D object (preferring same host tier so freeing H2D
    // host granules directly feeds the bounced D2H object's destination tier).
    size_t min_di = 0;
    size_t min_hi = 0;
    bool found_same_tier = false;
    for (size_t di0 = 0; di0 < rem_d2h.size(); ++di0) {
      for (size_t hi0 = 0; hi0 < rem_h2d.size(); ++hi0) {
        if (rem_d2h[di0].dst_tier != table_.get(rem_h2d[hi0].tid).host_tier) continue;
        const size_t score = obj_len(rem_d2h[di0].tid) + dev_need(rem_h2d[hi0]);
        const size_t best_score = obj_len(rem_d2h[min_di].tid) + dev_need(rem_h2d[min_hi]);
        if (!found_same_tier || score < best_score) {
          min_di = di0;
          min_hi = hi0;
          found_same_tier = true;
        }
      }
    }
    if (!found_same_tier) {
      for (size_t i = 1; i < rem_d2h.size(); ++i) {
        if (obj_len(rem_d2h[i].tid) < obj_len(rem_d2h[min_di].tid)) min_di = i;
      }
      for (size_t i = 1; i < rem_h2d.size(); ++i) {
        if (dev_need(rem_h2d[i]) < dev_need(rem_h2d[min_hi])) min_hi = i;
      }
    }

    const size_t d_min_len = obj_len(rem_d2h[min_di].tid);
    const size_t h_min_dev = dev_need(rem_h2d[min_hi]);

    // Subcase D1: Single-shot bounce (stage 1+ small D2H objects into bounce_ptr, move fitting H2D objects into
    // freed VRAM to release their host granules, then flush bounced objects into the freed host pool).
    if (d_min_len <= bounce_cap && h_min_dev <= bounce_cap) {
      struct BouncedItem {
        SeesawD2hMove move;
        size_t bounce_off = 0;
        size_t len = 0;
      };
      std::vector<BouncedItem> bounced;
      size_t bounce_used = 0;
      auto bounce_one = [&](HostTier prefer_tier) -> bool {
        size_t pick = rem_d2h.size();
        for (size_t i = 0; i < rem_d2h.size(); ++i) {
          const size_t l = obj_len(rem_d2h[i].tid);
          if (l > bounce_cap - bounce_used) continue;
          const bool match = (rem_d2h[i].dst_tier == prefer_tier);
          const bool pick_match = (pick < rem_d2h.size() && rem_d2h[pick].dst_tier == prefer_tier);
          if (pick == rem_d2h.size() || (match && !pick_match) ||
              (match == pick_match && l < obj_len(rem_d2h[pick].tid))) {
            pick = i;
          }
        }
        if (pick == rem_d2h.size()) return false;
        const SeesawD2hMove dm = rem_d2h[pick];
        const size_t l = obj_len(dm.tid);
        CK(cudaMemcpyAsync(bounce_ptr + bounce_used, table_.current_device_ptr(dm.tid, 0, l), l,
                           cudaMemcpyDeviceToHost, d2h_stream_));
        CK(cudaStreamSynchronize(d2h_stream_));
        const bool was_res = is_resident_object(dm.tid);
        unpin_resident_object(dm.tid);
        if (!was_res && table_.get(dm.tid).mapped_bytes > 0) table_.unmap_device(dm.tid, &load_vmm_stats_);
        bounced.push_back({dm, bounce_used, l});
        bounce_used += (l + 255u) & ~size_t(255u);
        rem_d2h.erase(rem_d2h.begin() + ptrdiff_t(pick));
        return true;
      };
      const HostTier h_tier = table_.get(rem_h2d[min_hi].tid).host_tier;
      while (!rem_d2h.empty() && dev_avail() < h_min_dev) {
        if (!bounce_one(h_tier)) break;
      }
      if (!bounced.empty() && dev_avail() >= h_min_dev) {
        bool moved_any_h2d = false;
        auto drain_fitting_h2d = [&]() {
          // Prefer moving H2D objects from tiers needed by `bounced` first so their host granules free immediately.
          for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0; i < rem_h2d.size();) {
              const bool tier_wanted = std::any_of(bounced.begin(), bounced.end(), [&](const BouncedItem& b) {
                return b.move.dst_tier == table_.get(rem_h2d[i].tid).host_tier;
              });
              if ((pass == 0 && !tier_wanted) || dev_need(rem_h2d[i]) > dev_avail()) {
                ++i;
                continue;
              }
              const SeesawH2dMove hm = rem_h2d[i];
              const size_t hl = obj_len(hm.tid);
              // Pass nullptr bounce for pageable H2D so we do not overwrite live `bounced` contents in bounce_ptr.
              move_host_to_device(hm.tid, hm.release_host, h2d_stream_, nullptr, 0, hm.pool_offset);
              ++stats.h2d_moves;
              stats.h2d_bytes += hl;
              rem_h2d.erase(rem_h2d.begin() + ptrdiff_t(i));
              moved_any_h2d = true;
            }
          }
        };
        drain_fitting_h2d();
        // Flush bounced items as host granules become available; if packed-arena boundary sharing still holds
        // granules back, bounce another D2H + drain another H2D while bounce headroom lasts.
        while (!bounced.empty()) {
          bool flushed_any = false;
          for (size_t bi = 0; bi < bounced.size();) {
            const auto& b = bounced[bi];
            if (host_need(b.move) <= host_avail(b.move.dst_tier)) {
              if (table_.get(b.move.tid).has_host_backing() && !table_.get(b.move.tid).external_host &&
                  table_.get(b.move.tid).host_tier != b.move.dst_tier) {
                table_.release_host_backing(b.move.tid, &load_vmm_stats_);
              }
              table_.ensure_host_backing(b.move.tid, b.len, b.move.dst_tier, &load_vmm_stats_);
              std::memcpy(table_.get(b.move.tid).host_ptr(), bounce_ptr + b.bounce_off, b.len);
              table_.add_host_valid_range(b.move.tid, 0, b.len);
              table_.clear_dirty_range(b.move.tid, 0, b.len);
              ++stats.d2h_moves;
              stats.d2h_bytes += b.len;
              bounced.erase(bounced.begin() + ptrdiff_t(bi));
              flushed_any = true;
            } else {
              ++bi;
            }
          }
          if (bounced.empty()) break;
          if (!flushed_any) {
            if (!rem_h2d.empty() && bounce_one(bounced.front().move.dst_tier)) {
              drain_fitting_h2d();
              continue;
            }
            // Final attempt: let ObjectTable try exact packed-arena fit (conservative host_need overestimates by 1g).
            for (const auto& b : bounced) {
              if (table_.get(b.move.tid).has_host_backing() && !table_.get(b.move.tid).external_host &&
                  table_.get(b.move.tid).host_tier != b.move.dst_tier) {
                table_.release_host_backing(b.move.tid, &load_vmm_stats_);
              }
              table_.ensure_host_backing(b.move.tid, b.len, b.move.dst_tier, &load_vmm_stats_);
              std::memcpy(table_.get(b.move.tid).host_ptr(), bounce_ptr + b.bounce_off, b.len);
              table_.add_host_valid_range(b.move.tid, 0, b.len);
              table_.clear_dirty_range(b.move.tid, 0, b.len);
              ++stats.d2h_moves;
              stats.d2h_bytes += b.len;
            }
            bounced.clear();
          }
        }
        ++stats.bounce_breaks;
        if (!moved_any_h2d) {
          throw OutOfDeviceMemory("paged PhaseTransitionExecutor: bounce break could not free enough VRAM for H2D");
        }
        continue;
      }
      // Restore bounced objects if we couldn't free enough VRAM for h_min_dev (falls through to chunked break below).
      for (const auto& b : bounced) {
        pin_resident_object(b.move.tid, b.len);
        CK(cudaMemcpyAsync(table_.current_device_ptr(b.move.tid, 0, b.len), bounce_ptr + b.bounce_off, b.len,
                           cudaMemcpyHostToDevice, h2d_stream_));
        CK(cudaStreamSynchronize(h2d_stream_));
        rem_d2h.push_back(b.move);
      }
    }

    // Subcase D2: Granule-chunked bounce swap for giant objects exceeding bounce_cap (e.g. 256 MiB KV <-> 256 MiB KV
    // under 100%-full VRAM + RAM caps using a fixed 4-64 MiB bounce buffer!).
    const SeesawD2hMove dm = rem_d2h[min_di];
    const SeesawH2dMove hm = rem_h2d[min_hi];
    const size_t d_len = obj_len(dm.tid);
    const size_t h_len = obj_len(hm.tid);
    const auto& drec = table_.get(dm.tid);
    const auto& hrec = table_.get(hm.tid);
    if (drec.is_pool_resident() || hm.pool_offset != ObjectRecord::kNoPoolOffset ||
        drec.kind == ObjectClass::expert_group || hrec.kind == ObjectClass::expert_group || !hm.release_host) {
      throw OutOfDeviceMemory("paged PhaseTransitionExecutor: deadlock breaker cannot chunk non-fixed-VA objects");
    }
    if (drec.has_host_backing() && !drec.external_host && drec.host_tier != dm.dst_tier) {
      table_.release_host_backing(dm.tid, &load_vmm_stats_);
    }
    const size_t chunk_gran = std::max(gran, (bounce_cap / gran) * gran);
    const size_t max_len = std::max(d_len, h_len);
    for (size_t off = 0; off < max_len; off += chunk_gran) {
      const size_t d_chunk = off < d_len ? std::min(chunk_gran, d_len - off) : 0;
      const size_t h_chunk = off < h_len ? std::min(chunk_gran, h_len - off) : 0;
      if (d_chunk > 0) {
        CK(cudaMemcpyAsync(bounce_ptr, table_.current_device_ptr(dm.tid, off, d_chunk), d_chunk, cudaMemcpyDeviceToHost,
                           d2h_stream_));
        CK(cudaStreamSynchronize(d2h_stream_));
        table_.release_device_range(dm.tid, off, d_chunk, &load_vmm_stats_);
        runtime_populated_.erase(dm.tid);
      }
      if (h_chunk > 0) {
        table_.acquire_device_range(hm.tid, off, h_chunk, &load_vmm_stats_);
        const auto& hr = table_.get(hm.tid);
        const bool synced = copy_h2d_host_aware(table_.current_device_ptr(hm.tid, off, h_chunk), hr.host_ptr() + off,
                                                hr.host_tier, h_chunk, h2d_stream_);
        if (!synced) CK(cudaStreamSynchronize(h2d_stream_));
        table_.release_host_granule_range(hm.tid, off, h_chunk, &load_vmm_stats_);
      }
      if (d_chunk > 0) {
        table_.ensure_host_backing_range(dm.tid, off, d_chunk, dm.dst_tier, &load_vmm_stats_);
        std::memcpy(table_.get(dm.tid).host_ptr() + off, bounce_ptr, d_chunk);
        table_.add_host_valid_range(dm.tid, off, d_chunk);
      }
    }
    // Synchronize resident_holds_ / fixed_resident_holds_ metadata for swapped giant objects.
    for (auto it = resident_holds_.begin(); it != resident_holds_.end(); ++it) {
      if (it->object == dm.tid) {
        resident_holds_.erase(it);
        break;
      }
    }
    set_resident_bytes_index(dm.tid, 0);
    for (auto it = fixed_resident_holds_.begin(); it != fixed_resident_holds_.end(); ++it) {
      if (it->object == dm.tid) {
        fixed_resident_holds_.erase(it);
        break;
      }
    }
    table_.clear_dirty_range(dm.tid, 0, d_len);
    const StepPiece h_sp{hm.tid, 0, h_len, 0};
    resident_holds_.push_back(h_sp);
    set_resident_bytes_index(hm.tid, h_len);
    fixed_resident_holds_.push_back(h_sp);
    table_.clear_dirty_range(hm.tid, 0, h_len);
    ++stats.d2h_moves;
    ++stats.h2d_moves;
    ++stats.bounce_breaks;
    stats.d2h_bytes += d_len;
    stats.h2d_bytes += h_len;
    rem_d2h.erase(rem_d2h.begin() + ptrdiff_t(min_di));
    rem_h2d.erase(rem_h2d.begin() + ptrdiff_t(min_hi));
  }

  // Step 3: Q_retier — execute pinned->pageable demotions BEFORE pageable->pinned promotions to free pinned RAM first.
  auto batch_copy = [this](const ObjectTable::HostCopySpan* spans, size_t count) {
    std::vector<HostTransferEngine::CopySpan> tmp(count);
    for (size_t i = 0; i < count; ++i) tmp[i] = {spans[i].dst, spans[i].src, spans[i].bytes};
    transfer_engine_.parallel_memcpy_batch(tmp.data(), tmp.size());
  };
  for (int pass = 0; pass < 2; ++pass) {
    const HostTier want_dst = (pass == 0) ? HostTier::pageable : HostTier::pinned;
    std::vector<int> pass_ids;
    for (const auto& rm : spec.q_retier) {
      if (rm.tid < 0 || rm.dst_tier != want_dst) continue;
      if (table_.get(rm.tid).host_tier == rm.dst_tier && table_.get(rm.tid).has_host_backing()) continue;
      pass_ids.push_back(rm.tid);
    }
    if (!pass_ids.empty()) {
      table_.retier_host_backing_batch(pass_ids, want_dst, &load_vmm_stats_, batch_copy);
      stats.retier_moves += pass_ids.size();
    }
  }

  stats.wall_ms = vmm::elapsed_ms(t0);
  return stats;
}

size_t PagedRuntime::resident_bytes_for_object(int tid) const {
  if (tid < 0 || size_t(tid) >= resident_bytes_by_tid_.size()) return 0;
  return resident_bytes_by_tid_[size_t(tid)];
}

const uint8_t* PagedRuntime::resident_device_ptr(int tid) const {
  if (!is_resident_object(tid)) return nullptr;
  return table_.current_device_base_ptr(tid);
}

bool PagedRuntime::is_pool_resident_object(int tid) const {
  return tid >= 0 && size_t(tid) < table_.size() && table_.get(tid).is_pool_resident();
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

void PagedRuntime::clear_pool_valid_contents() noexcept {
  pool_valid_contents_.clear();
  pool_valid_spans_.clear();
}

void PagedRuntime::erase_pool_valid_tid(int tid) noexcept {
  const auto it = pool_valid_contents_.find(tid);
  if (it == pool_valid_contents_.end()) return;
  const auto sit = pool_valid_spans_.find(it->second.offset);
  if (sit != pool_valid_spans_.end() && sit->second.tid == tid) {
    pool_valid_spans_.erase(sit);
  }
  pool_valid_contents_.erase(it);
}

void PagedRuntime::mark_pool_contents_valid(int tid, size_t offset, size_t bytes) {
  const uintptr_t cur_va = uintptr_t(table_.stream_arena_ptr());
  if (!cur_va || bytes == 0) return;
  if (cur_va != pool_valid_va_base_) {
    clear_pool_valid_contents();
    pool_valid_va_base_ = cur_va;
  }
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

void PagedRuntime::clear_runtime_populated(int tid) {
  runtime_populated_.erase(tid);
  erase_pool_valid_tid(tid);
}

std::vector<PagedRuntime::PoolSlot> PagedRuntime::high_zone_decode_pool_weights() const {
  std::vector<PoolSlot> out;
  if (!shared_phase_pool_enabled_ || !table_.stream_arena_ptr()) return out;
  const size_t mapped = table_.stream_arena_mapped_bytes();
  // Collect currently bound phase-0 pool-resident slots so we include every decode weight above
  // prefill_arena_end_bytes_ that does not collide with any *other* active pool-resident object.
  std::vector<PoolSlot> active_other;
  for (size_t i = 0; i < table_.size(); ++i) {
    const auto& rec = table_.get(int(i));
    if (rec.is_pool_resident() && rec.resident_pool_bytes > 0) {
      active_other.push_back(PoolSlot{int(i), rec.resident_pool_offset, rec.resident_pool_bytes});
    }
  }
  const size_t arena_floor = prefill_arena_end_bytes_;
  for (const auto& [tid, slot] : decode_pool_layout_) {
    if (!is_weight_class(table_.get(tid).kind)) continue;
    if (slot.offset < arena_floor || slot.offset + slot.bytes > mapped) continue;
    bool collides = false;
    const size_t slo = slot.offset, shi = slot.offset + slot.bytes;
    for (const auto& a : active_other) {
      if (a.tid == tid) continue;
      if (slo < a.offset + a.bytes && a.offset < shi) {
        collides = true;
        break;
      }
    }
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
    if (!is_weight_class(table_.get(tid).kind)) continue;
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

void PagedRuntime::load_resident_contents(int tid, const uint8_t* host_src, size_t bytes, cudaStream_t stream) {
  const size_t held = resident_bytes_for_object(tid);
  if (held == 0) {
    throw std::logic_error("paged PagedRuntime::load_resident_contents: object " + std::to_string(tid) +
                           " is not pinned resident (load a plan marking it resident first)");
  }
  if (bytes == 0) return;
  if (!host_src) {
    throw std::invalid_argument("paged PagedRuntime::load_resident_contents: null host source for object " +
                                std::to_string(tid));
  }
  if (bytes > held) {
    throw std::out_of_range("paged PagedRuntime::load_resident_contents: " + std::to_string(bytes) +
                            " B exceeds the pinned range (" + std::to_string(held) + " B) for object " +
                            std::to_string(tid));
  }
  // The caller (class wiring) owns filling resident contents; the runtime only maps/pins the VA range.
  CK(cudaMemcpyAsync(const_cast<uint8_t*>(resident_device_ptr(tid)), host_src, bytes, cudaMemcpyHostToDevice,
                     stream));
}

// The load template describes maximum VA sizes. Clone only mutable state, never weights or
// transient workspaces. A recycled set is empty of physical pages and has no published key.
void PagedRuntime::attach_session(uint64_t id) {
  if (!id || sessions_.count(id)) throw std::logic_error("invalid or duplicate paged session");
  auto& objects = sessions_[id];
  if (!idle_sessions_.empty()) {
    objects = std::move(idle_sessions_.back());
    idle_sessions_.pop_back();
  }
  try {
    const size_t n = table_.size();
    for (int i = 0; size_t(i) < n; ++i) {
      const auto& base = table_.get(i);
      if (!is_kv_or_state_kind(base.kind) || session_of_.count(i)) continue;
      const auto key = interfaces::scoped_object_key(interfaces::ObjectKind(base.kind),
          {interfaces::OwnerKind(base.owner_kind), base.owner_index}, base.part, interfaces::ObjectScope::session, id);
      if (key_to_id_.count(key)) throw std::logic_error("duplicate scoped session key");
      int tid;
      if (auto it = objects.find(i); it != objects.end()) {
        tid = it->second;
        table_.get(tid).key = key;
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
      key_to_id_.emplace(key, tid);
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
  const auto forget = [&](auto& holds) {
    holds.erase(std::remove_if(holds.begin(), holds.end(), [&](const auto& sp) {
      const auto owner = session_of_.find(sp.object);
      return owner != session_of_.end() && owner->second == id;
    }), holds.end());
  };
  forget(fixed_resident_holds_);
  forget(resident_holds_);
  forget(decode_resident_specs_);
  rebuild_resident_bytes_index();
  for (const auto& [base, tid] : it->second) {
    auto& rec = table_.get(tid);
    table_.unmap_device(tid, &load_vmm_stats_);
    table_.release_host_backing(tid, &load_vmm_stats_);
    table_.clear_host_valid(tid);
    host_read_tids_.erase(tid);
    decode_resident_tids_.erase(tid);
    kv_draft_epoch_.erase(tid);
    key_to_id_.erase(rec.key);
    session_of_[tid] = 0;
  }
  idle_sessions_.push_back(std::move(it->second));
  sessions_.erase(it);
  note_backing_change();
}

void PagedRuntime::load_plan(const flyx_resource_plan* plan, bool preserve_resident_kv, size_t phase0_pool_ceiling,
                             size_t live_pinned_ceiling) {
  if (executor_.in_pass()) {
    throw std::logic_error("paged PagedRuntime::load_plan: cannot replace plan while a pass is active");
  }
  // Every outcome (committed, rolled back, cleared) may move a range's backing: checks made before it are stale.
  note_backing_change();
  // Direct-mapped K/V ranges (bind_kv.h) belong to the outgoing lists' regime: release them before
  // any plan mutation (their streams are drained by the caller contract of a publish, as reads are
  // complete when plans publish between requests). When a live session has written state onto those
  // fixed VAs (e.g. an unaligned layer-major pass transitioning to decode or a continuation chunk),
  // preserve its persistent KV/ShortConv ranges in pinned host backing before unmapping them: every range held, the
  // prefixes from offset 0 (data planes, windows) and the spans from a base inside the object (FP8 scale planes,
  // paged_direct_ranges), so a later plan's pull of the prior scales finds them.
  if (preserve_resident_kv && !direct_holds_.empty()) {
    cudaStream_t save_st = nullptr;
    try {
      for (const PagedObjectRange& held : paged_direct_ranges(direct_held_end_, direct_span_held_end_)) {
        const int tid = held.object;
        const ObjectRecord& rec = table_.get(tid);
        if (!rec.persistent || !rec.device_ptr()) continue;
        if (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::recurrent_state) continue;
        const size_t lo = held.lo, hi = std::min(held.hi, rec.va_bytes);
        if (hi <= lo || !rec.device_range_mapped(lo, hi - lo)) continue;
        const size_t len = hi - lo;
        table_.ensure_host_backing_range(tid, lo, len, &load_vmm_stats_);
        if (!save_st) CK(cudaStreamCreateWithFlags(&save_st, cudaStreamNonBlocking));
        const auto& saved_rec = table_.get(tid);
        copy_d2h_host_aware(saved_rec.host_ptr() + lo, saved_rec.host_tier, rec.device_ptr() + lo, len, save_st);
        table_.add_host_valid_range(tid, lo, len);
      }
      if (save_st) {
        CK(cudaStreamSynchronize(save_st));
        CK(cudaStreamDestroy(save_st));
      }
    } catch (...) {
      if (save_st) (void)cudaStreamDestroy(save_st);
      throw;
    }
  }
  release_direct_kv_holds();
  if (!plan) {
    retire_resident_holds();
    last_decode_resident_holds_.clear();
    host_read_tids_.clear();
    kv_draft_epoch_.clear();
    session_resident_tids_.clear();
    first_pack_candidates_.clear();
    first_pack_pool_tids_.clear();
    load_arena_bytes_ = 0;
    decode_resident_specs_.clear();
    decode_resident_tids_.clear();
    decode_pool_layout_.clear();
    decode_pool_end_bytes_ = 0;
    prefill_pool_end_bytes_ = 0;
    prefill_arena_end_bytes_ = 0;
    pool_valid_va_base_ = 0;
    clear_pool_valid_contents();
    runtime_populated_.clear();
    shared_phase_pool_enabled_ = false;
    has_seen_phase2_ = false;
    table_.release_host_scratch_arena(nullptr);
    table_.reclaim_idle_pinned_arena(std::numeric_limits<size_t>::max(), nullptr);
    table_.reclaim_idle_pageable_arena(std::numeric_limits<size_t>::max());
    executor_.release_stage_ring();
    lists_ = {};
    manifest_to_table_.clear();
    has_plan_ = false;
    return;
  }
  // pull_ahead rides in the old ABI 100 pad: 0 is the legacy default written by plans built before the field
  // existed, so it means 1. Anything else must be a real lookahead depth.
  int pull_ahead = plan->pull_ahead;
  if (pull_ahead == 0) pull_ahead = 1;
  if (pull_ahead < 1) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: pull_ahead must be at least 1");
  }
  if (plan->struct_size != sizeof(flyx_resource_plan)) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: unexpected flyx_resource_plan struct_size");
  }
  if (plan->n_objects > 0 && !plan->objects) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null objects array with n_objects > 0");
  }
  if (plan->n_steps > 0 && !plan->steps) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null steps array with n_steps > 0");
  }
  if (plan->n_pull_before_first > 0 && !plan->pull_before_first) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null pull_before_first array");
  }
  if (plan->n_stage_before_first > 0 && !plan->stage_before_first) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null stage_before_first array");
  }
  if (plan->stage_ahead < 0) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: stage_ahead must be at least 0");
  }
  if (plan->n_pieces > 0 && !plan->pieces) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: null pieces array");
  }
  const int64_t max_pull_ahead = std::max<int64_t>(1, int64_t(plan->n_steps));
  if (int64_t(pull_ahead) > max_pull_ahead) {
    throw std::invalid_argument("paged PagedRuntime::load_plan: pull_ahead " + std::to_string(pull_ahead) +
                                " is outside [1, " + std::to_string(max_pull_ahead) + "] for " +
                                std::to_string(plan->n_steps) +
                                " steps (the executor ring holds pull_ahead + 1 event slots; a deeper lookahead "
                                "has no step to serve)");
  }

  // Report live GPU measured VMM costs and active ObjectClass bitmask back to core if requested.
  if (plan->out_vmm_cost) {
    *plan->out_vmm_cost = vmm_cost_;
  }
  if (plan->out_active_classes_mask) {
    *plan->out_active_classes_mask = active_classes_mask_;
  }
  const size_t plan_dev_cap =
      (plan->device_budget_bytes > 0)
          ? size_t(std::min<uint64_t>(plan->device_budget_bytes, std::numeric_limits<size_t>::max()))
          : std::numeric_limits<size_t>::max();
  const size_t eff_phase0_ceiling = std::min(phase0_pool_ceiling, plan_dev_cap);

  // Phase 4 (ABI 107): decode-layout prewarm & shared-pool layout seed at load (no device mapping or active-plan
  // mutation). Records decode's resident objects (KV/SC + weights), builds the deterministic shared-pool layout for
  // non-session-resident decode objects, and prewarms dev_pool_ to decode's exact VRAM footprint.
  if (plan->phase == 4u) {
    adopt_first_pack_candidates();  // undecided by any weight binding: the fixed-VA session residency they had
    const size_t gran = dev_pool_.granule();
    auto is_active_tid = [&](int tid) {
      return (active_classes_mask_ & object_class_bit(table_.get(tid).kind)) != 0;
    };
    std::vector<StepPiece> decode_all;
    std::vector<StepPiece> decode_weights;
    std::unordered_set<int> decode_tids;
    size_t fixed_dev_bytes = 0;
    for (uint32_t i = 0; i < plan->n_objects; ++i) {
      const flyx_res_object& fo = plan->objects[i];
      if (fo.resident == 0 || fo.bytes == 0) continue;
      const uint64_t key = fo.key ? fo.key : fallback_key(fo);
      const auto it = key_to_id_.find(key);
      if (it == key_to_id_.end()) continue;
      const int tid = it->second;
      if (!is_active_tid(tid)) continue;
      const StepPiece sp{tid, 0, size_t(fo.bytes), 0};
      decode_all.push_back(sp);
      decode_tids.insert(tid);
      if (session_resident_tids_.count(tid) != 0 || table_.get(tid).mapped_bytes > 0) {
        fixed_dev_bytes += vmm::round_up(size_t(fo.bytes), gran);
      }
      if (is_weight_class(table_.get(tid).kind)) {
        decode_weights.push_back(sp);
      }
    }
    shared_phase_pool_enabled_ = true;
    decode_resident_specs_ = std::move(decode_all);
    decode_resident_tids_ = std::move(decode_tids);
    last_decode_resident_holds_ = std::move(decode_weights);
    std::unordered_set<int> perm_fixed = session_resident_tids_;
    for (const auto& sp : fixed_resident_holds_) perm_fixed.insert(sp.object);
    // A first-packed group holding its only copy in a valid pool slot seeds the decode layout there, so the decode
    // plans that follow find it in place (no relocation of bytes no host holds).
    std::unordered_map<int, PoolSlot> first_pack_slots;
    for (int tid : first_pack_pool_tids_) {
      const auto& rec = table_.get(tid);
      if (rec.is_pool_resident() && is_pool_contents_valid(tid, rec.resident_pool_bytes)) {
        first_pack_slots[tid] = PoolSlot{tid, rec.resident_pool_offset, rec.resident_pool_bytes};
      }
    }
    build_decode_pool_layout(decode_resident_specs_, perm_fixed, &decode_pool_layout_, &decode_pool_end_bytes_,
                             first_pack_slots.empty() ? nullptr : &first_pack_slots);
    const size_t decode_dev_bytes = fixed_dev_bytes + vmm::round_up(decode_pool_end_bytes_, gran);
    if (active_classes_mask_ != 0 && decode_dev_bytes > dev_pool_.created_bytes()) {
      const size_t dev_cap = std::min(dev_pool_.cap_bytes(), plan_dev_cap);
      const size_t target = (dev_cap < std::numeric_limits<size_t>::max())
                                ? std::min(decode_dev_bytes, dev_cap)
                                : decode_dev_bytes;
      if (target > dev_pool_.created_bytes()) dev_pool_.prewarm(target);
    }
    return;
  }

  // Phase 1: validate every object and step header BEFORE mutating ObjectTable or active lists.
  const bool is_load_va_phase = (plan->phase == 2u || plan->phase == 3u);
  const size_t gran = dev_pool_.granule();
  std::unordered_set<uint64_t> seen_keys;
  seen_keys.reserve(plan->n_objects);
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& fo = plan->objects[i];
    if (fo.kind < 0 || fo.kind > kMaxObjectClass) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: out-of-range ObjectClass " +
                                  std::to_string(fo.kind));
    }
    const auto kind = static_cast<ObjectClass>(fo.kind);
    // Decode uses captured CUDA graphs that hold fixed device pointers: refuse any decode plan that streams an
    // active-class object through the streaming arena (resident, lent, or host_read only).
    if (plan->phase == 1u && (active_classes_mask_ & object_class_bit(kind)) != 0 &&
        fo.keep == FLYX_RES_KEEP_STREAMED) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: decode plan marks active object '") +
                                  (fo.name ? fo.name : "") +
                                  "' as streamed; captured CUDA graphs hold fixed pointers, so decode objects must be "
                                  "resident, lent, or host_read");
    }
    if (!is_load_va_phase && fo.keep == FLYX_RES_KEEP_RESIDENT && fo.bytes > 0 && fo.resident == 0) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: object '") + (fo.name ? fo.name : "") +
                                  "' declares keep=resident with resident=0");
    }
    if (fo.host_tier < FLYX_RES_HOST_UNSPECIFIED || fo.host_tier > FLYX_RES_HOST_PAGEABLE) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: out-of-range host_tier " +
                                  std::to_string(fo.host_tier));
    }
    // Dense/embed/head/drafter/kv_draft host_read objects are dereferenced directly by GPU kernels and require
    // pinned host memory; expert_group and indexed kv_exact host_read objects may stay in PageablePool and execute
    // via bit-exact pageable gather (stage_pageable_decode_experts / SparseKvFetcher).
    if (fo.keep == FLYX_RES_KEEP_HOST_READ && fo.host_tier == FLYX_RES_HOST_PAGEABLE &&
        kind != ObjectClass::expert_group && kind != ObjectClass::kv_exact) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: object '") + (fo.name ? fo.name : "") +
                                  "' declares keep=host_read with host_tier=pageable (host_read requires pinned memory "
                                  "outside expert_group and kv_exact)");
    }
    if (fo.compute_target < FLYX_RES_COMPUTE_GPU || fo.compute_target > FLYX_RES_COMPUTE_CPU) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: out-of-range compute_target " +
                                  std::to_string(fo.compute_target));
    }
    if (fo.compute_target == FLYX_RES_COMPUTE_CPU && fo.host_tier == FLYX_RES_HOST_PAGEABLE) {
      throw std::invalid_argument(std::string("paged PagedRuntime::load_plan: object '") + (fo.name ? fo.name : "") +
                                  "' declares compute_target=cpu with host_tier=pageable (CPU compute requires pinned slab)");
    }
    const uint64_t key = fo.key ? fo.key : fallback_key(fo);
    if (plan->session_id && is_kv_or_state_kind(kind)) {
      const auto found = key_to_id_.find(key);
      if (found == key_to_id_.end() || !session_of_.count(found->second) ||
          session_of_.at(found->second) != plan->session_id)
        throw std::invalid_argument("missing session binding for " + std::string(fo.name ? fo.name : "KV"));
    }
    if (!seen_keys.insert(key).second) {
      throw std::invalid_argument("paged PagedRuntime::load_plan: duplicate object key in plan");
    }
    const auto it = key_to_id_.find(key);
    if (it != key_to_id_.end()) {
      const auto& rec = table_.get(it->second);
      const size_t need_bytes = size_t(std::max(fo.max_bytes, fo.bytes));
      if (need_bytes > rec.va_bytes) {
        throw std::out_of_range("paged PagedRuntime::load_plan: object '" + rec.name + "' need (" +
                                std::to_string(need_bytes) + " B) exceeds reserved VA (" +
                                std::to_string(rec.va_bytes) + " B)");
      }
    }
  }
  for (uint32_t i = 0; i < plan->n_steps; ++i) {
    if (plan->steps[i].workspace_bytes > plan->max_workspace_bytes) {
      throw std::out_of_range("paged PagedRuntime::load_plan: step " + std::to_string(i) + " workspace (" +
                              std::to_string(plan->steps[i].workspace_bytes) +
                              " B) exceeds plan->max_workspace_bytes (" +
                              std::to_string(plan->max_workspace_bytes) + " B)");
    }
  }
  // Executable plans must fit the reservation made so far; phase-2 load publishes may grow it (phase 2 below).
  if (workspace_id_ >= 0 && plan->max_workspace_bytes > 0 && !is_load_va_phase) {
    const size_t ws_rounded = vmm::round_up(size_t(plan->max_workspace_bytes), gran);
    if (ws_rounded > workspace_va_bytes_) {
      throw std::out_of_range("paged PagedRuntime::load_plan: workspace need (" + std::to_string(ws_rounded) +
                              " B) exceeds load-time reserved VA (" + std::to_string(workspace_va_bytes_) + " B)");
    }
  }

  // Phase 2: bind/register objects into ObjectTable (reusing fixed VAs for existing keys).
  std::vector<int> next_manifest_to_table(plan->n_objects, -1);
  std::unordered_map<int, int> tid_keep;
  tid_keep.reserve(plan->n_objects);
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& fo = plan->objects[i];
    const auto kind = static_cast<ObjectClass>(fo.kind);
    const uint64_t key = fo.key ? fo.key : fallback_key(fo);
    auto it = key_to_id_.find(key);
    int tid = -1;
    const int8_t stated_tier =
        (fo.host_tier == FLYX_RES_HOST_PAGEABLE)
            ? int8_t(1)
            : ((fo.host_tier == FLYX_RES_HOST_PINNED) ? int8_t(0) : int8_t(-1));
    const bool release_host = (fo.release_source_on_move != 0);
    if (it == key_to_id_.end()) {
      ObjectDesc d;
      d.name = fo.name ? fo.name : "";
      d.kind = kind;
      d.owner_kind = fo.owner_kind;
      d.owner_index = fo.owner_index;
      d.part = fo.part;
      d.expert_first = fo.expert_first;
      d.expert_count = fo.expert_count;
      d.key = key;
      d.slices = std::max<int>(fo.slices, 1);
      d.persistent = fo.persistent != 0;
      d.host_pageable = (stated_tier > 0);
      d.release_host_on_move = release_host;
      d.planned_host_pageable = stated_tier;
      d.compute_target = int8_t(fo.compute_target);
      d.bytes = size_t(fo.bytes);
      d.va_bytes = size_t(std::max(fo.max_bytes, fo.bytes));
      tid = table_.add_object(d);
      key_to_id_.emplace(key, tid);
    } else {
      tid = it->second;
      const bool has_backing = table_.get(tid).has_host_backing();
      table_.set_logical_bytes(tid, size_t(fo.bytes));
      table_.set_planned_host_pageable(tid, stated_tier);
      table_.set_release_host_on_move(tid, release_host);
      table_.set_compute_target(tid, int8_t(fo.compute_target));
      // Keep ObjectRecord::host_pageable describing the actual host backing: never overwrite from plans that state
      // no tier (< 0, floor/decode plans) or once host backing is allocated (re-tier moves update it explicitly).
      if (stated_tier >= 0 && !has_backing && (plan->phase == 2u || fo.keep != FLYX_RES_KEEP_RESIDENT)) {
        table_.set_host_pageable(tid, stated_tier != 0);
      }
    }
    tid_keep[tid] = fo.keep;
    if (fo.id >= 0 && uint32_t(fo.id) < next_manifest_to_table.size()) {
      next_manifest_to_table[size_t(fo.id)] = tid;
    } else {
      next_manifest_to_table[i] = tid;
    }
  }

  if (plan->max_workspace_bytes > 0) {
    ensure_workspace_va(size_t(plan->max_workspace_bytes));
  }

  auto is_active = [&](int tid) -> bool {
    if (tid < 0) return false;
    const auto owner = session_of_.find(tid);
    if (owner != session_of_.end() && owner->second != plan->session_id) return false;
    return (active_classes_mask_ & object_class_bit(table_.get(tid).kind)) != 0;
  };

  // Phase 3: validate and translate every piece into next_lists before swapping lists_.
  size_t active_arena_end = 0;
  auto translate = [&](const flyx_res_piece& fp, bool is_pull, bool is_device_lifecycle) -> StepPiece {
    if (fp.object < 0 || size_t(fp.object) >= next_manifest_to_table.size() ||
        next_manifest_to_table[size_t(fp.object)] < 0) {
      throw std::out_of_range("paged PagedRuntime::load_plan: piece references invalid object id " +
                              std::to_string(fp.object));
    }
    const int tid = next_manifest_to_table[size_t(fp.object)];
    const auto& rec = table_.get(tid);
    if (fp.offset > rec.va_bytes || fp.bytes > rec.va_bytes - fp.offset) {
      throw std::out_of_range("paged PagedRuntime::load_plan: piece range [" + std::to_string(fp.offset) + ", " +
                              std::to_string(fp.offset + fp.bytes) + ") exceeds reserved VA (" +
                              std::to_string(rec.va_bytes) + ") for " + rec.name);
    }
    StepPiece sp;
    sp.object = tid;
    sp.slice = fp.slice;
    sp.bytes = size_t(fp.bytes);
    sp.offset = size_t(fp.offset);
    sp.arena_offset = (fp.arena_offset == FLYX_RES_NO_ARENA_OFFSET) ? kNoArenaOffset : size_t(fp.arena_offset);
    sp.copy_group = fp.copy_group;
    if (!is_load_va_phase && is_active(tid) && sp.bytes > 0) {
      const auto kit = tid_keep.find(tid);
      const bool obj_streamed = (kit != tid_keep.end() && kit->second == FLYX_RES_KEEP_STREAMED);
      if (sp.arena_offset != kNoArenaOffset) {
        if (plan->phase == 1u) {
          throw std::invalid_argument("paged PagedRuntime::load_plan: decode plan uses streaming-arena offset on '" +
                                      rec.name + "' (captured CUDA graphs hold fixed pointers)");
        }
        if (sp.arena_offset > plan->stream_arena_bytes || sp.bytes > plan->stream_arena_bytes - sp.arena_offset) {
          throw std::out_of_range("paged PagedRuntime::load_plan: piece arena range [" +
                                  std::to_string(sp.arena_offset) + ", " +
                                  std::to_string(sp.arena_offset + sp.bytes) + ") exceeds stream_arena_bytes (" +
                                  std::to_string(plan->stream_arena_bytes) + ") for " + rec.name);
        }
        active_arena_end = std::max(active_arena_end, sp.arena_offset + sp.bytes);
      } else if (is_pull || (is_device_lifecycle && obj_streamed)) {
        throw std::invalid_argument("paged PagedRuntime::load_plan: streamed piece on '" + rec.name +
                                    "' has no arena_offset (per-pull VMM mapping is deleted; provide a StreamArenaPlan)");
      }
    }
    return sp;
  };

  StepLists next_lists;
  next_lists.workspace_object = workspace_id_;
  next_lists.pull_ahead = pull_ahead;
  next_lists.stage_ahead = plan->stage_ahead;
  next_lists.pull_before_first.reserve(plan->n_pull_before_first);
  for (uint32_t i = 0; i < plan->n_pull_before_first; ++i) {
    next_lists.pull_before_first.push_back(translate(plan->pull_before_first[i], /*is_pull=*/true, /*is_dev=*/true));
  }
  next_lists.stage_before_first.reserve(plan->n_stage_before_first);
  for (uint32_t i = 0; i < plan->n_stage_before_first; ++i) {
    next_lists.stage_before_first.push_back(translate(plan->stage_before_first[i], /*is_pull=*/false, /*is_dev=*/false));
  }

  const bool ws_active = (active_classes_mask_ & object_class_bit(ObjectClass::workspace)) != 0;
  bool saw_ws_in_arena = false;
  bool saw_ws_outside_arena = false;
  next_lists.steps.reserve(plan->n_steps);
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
    e.workspace_arena_offset = (fs.workspace_arena_offset == FLYX_RES_NO_ARENA_OFFSET)
                                   ? kNoArenaOffset
                                   : size_t(fs.workspace_arena_offset);
    if (!is_load_va_phase && ws_active && e.workspace_bytes > 0) {
      if (e.workspace_arena_offset != kNoArenaOffset)
        saw_ws_in_arena = true;
      else
        saw_ws_outside_arena = true;
    }
    if (!is_load_va_phase && ws_active && e.workspace_bytes > 0 && e.workspace_arena_offset != kNoArenaOffset) {
      if (plan->phase == 1u) {
        throw std::invalid_argument("paged PagedRuntime::load_plan: decode plan places workspace in streaming arena "
                                    "(captured CUDA graphs hold fixed pointers)");
      }
      if (e.workspace_arena_offset > plan->stream_arena_bytes ||
          e.workspace_bytes > plan->stream_arena_bytes - e.workspace_arena_offset) {
        throw std::out_of_range("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                " workspace arena range [" + std::to_string(e.workspace_arena_offset) + ", " +
                                std::to_string(e.workspace_arena_offset + e.workspace_bytes) +
                                ") exceeds stream_arena_bytes (" + std::to_string(plan->stream_arena_bytes) + " B)");
      }
      active_arena_end = std::max(active_arena_end, e.workspace_arena_offset + e.workspace_bytes);
    }
    auto copy_range = [&](uint32_t off, uint32_t cnt, std::vector<StepPiece>* dst, bool is_pull, bool is_dev) {
      if (cnt == 0) return;
      if (uint64_t(off) + uint64_t(cnt) > plan->n_pieces) {
        throw std::out_of_range("paged PagedRuntime::load_plan: piece range out of bounds");
      }
      dst->reserve(cnt);
      for (uint32_t k = 0; k < cnt; ++k) dst->push_back(translate(plan->pieces[off + k], is_pull, is_dev));
    };
    copy_range(fs.pull_offset, fs.pull_count, &e.pull_for_next, /*is_pull=*/true, /*is_dev=*/true);
    copy_range(fs.alloc_offset, fs.alloc_count, &e.allocate, /*is_pull=*/false, /*is_dev=*/true);
    copy_range(fs.write_back_offset, fs.write_back_count, &e.write_back, /*is_pull=*/false, /*is_dev=*/false);
    copy_range(fs.release_offset, fs.release_count, &e.release, /*is_pull=*/false, /*is_dev=*/true);
    copy_range(fs.host_release_offset, fs.host_release_count, &e.release_host, /*is_pull=*/false, /*is_dev=*/false);
    copy_range(fs.stage_offset, fs.stage_count, &e.stage, /*is_pull=*/false, /*is_dev=*/false);

    // Reject release or arena-bound workspace overlapping pull_for_next on the same arena bytes or fixed-VA granules.
    // Inactive classes are not placed in the streaming arena or executed by StepExecutor, so skip them here just as
    // translate() does above.
    if (ws_active && e.workspace_bytes > 0 && e.workspace_arena_offset != kNoArenaOffset) {
      for (const auto& p : e.pull_for_next) {
        if (p.bytes == 0 || !is_active(p.object) || p.arena_offset == kNoArenaOffset) continue;
        if (e.workspace_arena_offset < p.arena_offset + p.bytes &&
            p.arena_offset < e.workspace_arena_offset + e.workspace_bytes) {
          throw std::logic_error("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                 " workspace arena range overlaps pull_for_next");
        }
      }
    }
    for (const auto& r : e.release) {
      if (r.bytes == 0 || !is_active(r.object)) continue;
      for (const auto& p : e.pull_for_next) {
        if (p.bytes == 0 || !is_active(p.object)) continue;
        if (r.arena_offset != kNoArenaOffset && p.arena_offset != kNoArenaOffset) {
          if (r.arena_offset < p.arena_offset + p.bytes && p.arena_offset < r.arena_offset + r.bytes) {
            throw std::logic_error("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                   " release arena range overlaps pull_for_next");
          }
          continue;
        }
        if (p.object != r.object) continue;
        const size_t rg0 = r.offset / gran, rg1 = (r.offset + r.bytes + gran - 1) / gran;
        const size_t pg0 = p.offset / gran, pg1 = (p.offset + p.bytes + gran - 1) / gran;
        if (rg0 < pg1 && pg0 < rg1) {
          throw std::logic_error("paged PagedRuntime::load_plan: step " + std::to_string(i) +
                                 " release overlaps pull_for_next on object " + table_.get(r.object).name);
        }
      }
    }
    next_lists.steps.push_back(std::move(e));
  }

  // Phase 3b: whole-object ranges this plan keeps resident. Only executable plans (phase 0/1) of currently migrated
  // classes pin anything; phase 2 (load VA reservation) leaves any existing pins alone. A resident object's bytes
  // are its logical bytes for this request, not the grid-max VA reservation.
  // Pool simulation/prewarm stays gated on having any active class; resident collection is gated per object on
  // its own class bit only (M-8), so flipping the mask cannot conflate the two switches.
  const bool simulate_pools = active_classes_mask_ != 0 && !is_load_va_phase;
  const bool keep_resident_holds = is_load_va_phase;
  last_load_diag_ = {};
  const size_t needed_arena_bytes = active_arena_end > 0 ? size_t(plan->stream_arena_bytes) : 0;
  std::vector<StepPiece> next_resident;
  std::unordered_set<int> next_host_read_tids;
  for (int tid : host_read_tids_)
    if (!is_active(tid)) next_host_read_tids.insert(tid);
  std::vector<int> next_host_read_kv_tids;
  if (plan->phase == 2u) {
    has_seen_phase2_ = true;
    shared_phase_pool_enabled_ = true;
    session_resident_tids_.clear();
    first_pack_candidates_.clear();
    load_arena_bytes_ = size_t(plan->stream_arena_bytes);
    for (uint32_t i = 0; i < plan->n_objects; ++i) {
      const flyx_res_object& fo = plan->objects[i];
      if (fo.resident == 0 || fo.bytes == 0) continue;
      const int tid = (fo.id >= 0 && uint32_t(fo.id) < next_manifest_to_table.size())
                            ? next_manifest_to_table[size_t(fo.id)]
                            : next_manifest_to_table[i];
      if (tid < 0 || !is_active(tid)) continue;
      // A group once first-packed into the pool is an ordinary single_copy object of the executable plans from then
      // on: never session-resident (its fixed VA was never used).
      if (first_pack_pool_tids_.count(tid) != 0) continue;
      const ObjectRecord& rec = table_.get(tid);
      if (rec.kind == ObjectClass::expert_group && fo.release_source_on_move != 0 && !rec.has_host_backing() &&
          rec.mapped_bytes == 0 && !rec.is_pool_resident() && rec.arena_bindings.empty()) {
        first_pack_candidates_.insert(tid);
      } else {
        session_resident_tids_.insert(tid);
      }
    }
  } else if (!is_load_va_phase) {
    adopt_first_pack_candidates();  // undecided by any weight binding: the fixed-VA session residency they had
  }
  // ABI 115: translate optional sparse active spans for Keep::resident / Keep::host_read persistent state objects.
  std::unordered_map<int, std::vector<StepPiece>> active_spans_by_tid;
  if (!keep_resident_holds && plan->resident_spans && plan->n_resident_spans > 0) {
    for (uint32_t i = 0; i < plan->n_resident_spans; ++i) {
      const flyx_res_piece& fp = plan->resident_spans[i];
      if (fp.bytes == 0) continue;
      if (fp.object < 0 || size_t(fp.object) >= next_manifest_to_table.size() ||
          next_manifest_to_table[size_t(fp.object)] < 0) {
        throw std::out_of_range("paged PagedRuntime::load_plan: resident_span references invalid object id " +
                                std::to_string(fp.object));
      }
      const int tid = next_manifest_to_table[size_t(fp.object)];
      const auto& rec = table_.get(tid);
      if (fp.offset > rec.va_bytes || fp.bytes > rec.va_bytes - fp.offset) {
        throw std::out_of_range("paged PagedRuntime::load_plan: resident_span range exceeds reserved VA for " +
                                rec.name);
      }
      active_spans_by_tid[tid].push_back({tid, fp.slice, size_t(fp.bytes), size_t(fp.offset)});
    }
  }
  if (!keep_resident_holds) {
    for (uint32_t i = 0; i < plan->n_objects; ++i) {
      const flyx_res_object& fo = plan->objects[i];
      if (fo.bytes == 0) continue;
      const int tid = (fo.id >= 0 && uint32_t(fo.id) < next_manifest_to_table.size())
                            ? next_manifest_to_table[size_t(fo.id)]
                            : next_manifest_to_table[i];
      if (tid < 0 || !is_active(tid)) continue;
      if (fo.resident != 0) {
        const auto sit = active_spans_by_tid.find(tid);
        if (sit != active_spans_by_tid.end() && !sit->second.empty()) {
          for (const StepPiece& sp : sit->second) next_resident.push_back(sp);
        } else {
          next_resident.push_back({tid, 0, size_t(fo.bytes), 0});
        }
      } else if (fo.keep == FLYX_RES_KEEP_HOST_READ) {
        next_host_read_tids.insert(tid);
        if (is_kv_or_state_kind(table_.get(tid).kind)) {
          next_host_read_kv_tids.push_back(tid);
        }
      }
    }
  }

  // Classify active resident objects into:
  // 1) Permanent fixed-VA holds (objects that stay resident across both prefill and decode: keep their fixed VA
  //    address and pages forever, zero copy and zero VMM across phase switches); and
  // 2) Phase-switching pool-resident objects (packed 256B-aligned inside the shared pre-mapped phase pool
  //    ObjectTable::stream_arena_va_ sized to max(prefill_pool_end, decode_pool_end) so prefill <-> decode switches
  //    perform zero cuMemMap / cuMemUnmap / cuMemSetAccess).
  const bool next_shared_pool_enabled =
      shared_phase_pool_enabled_ || (plan->phase == 2u) || (plan->phase == 4u) ||
      (plan->phase == 0u && (needed_arena_bytes > 0 || plan_phase_ == 1u || table_.stream_arena_mapped_bytes() > 0)) ||
      (plan->phase == 1u && (plan_phase_ == 0u || table_.stream_arena_mapped_bytes() > 0));
  std::vector<StepPiece> next_fixed_resident;
  std::vector<PoolSlot> next_pool_slots;
  std::unordered_map<int, PoolSlot> next_decode_layout = decode_pool_layout_;
  size_t next_decode_pool_end = decode_pool_end_bytes_;
  size_t next_prefill_pool_end = prefill_pool_end_bytes_;
  bool pool_shrunk_for_fixed = false;
  if (!keep_resident_holds) {
    if (!next_shared_pool_enabled) {
      next_fixed_resident = next_resident;
    } else if (plan->phase == 0u) {
      std::vector<StepPiece> prefill_only_res;
      std::unordered_set<int> perm_fixed = session_resident_tids_;
      for (const auto& sp : next_resident) {
        const auto& rec = table_.get(sp.object);
        // Persistent mutable KV/state objects written live by GPU kernels must never be placed in a shifting
        // phase-0 pool slot (pass-width changes or phase 0->1 switches would move their address without copying
        // their live state). Pin them on their dedicated fixed VA whenever phase 0 keeps them resident.
        // A first-packed group stays in the pool (its fixed VA never mapped): moving it to a fixed VA would only
        // bounce its only copy through host memory.
        const bool pool_only = first_pack_pool_tids_.count(sp.object) != 0 && rec.mapped_bytes == 0;
        const bool keep_fixed = (session_resident_tids_.count(sp.object) != 0) || (rec.mapped_bytes > 0) ||
                                (rec.persistent && is_kv_or_state_kind(rec.kind)) ||
                                (!pool_only && decode_resident_tids_.count(sp.object) != 0 &&
                                 decode_pool_layout_.empty()) ||
                                (!pool_only && !has_seen_phase2_ && decode_resident_tids_.empty() && plan_phase_ != 1u);
        if (keep_fixed) {
          next_fixed_resident.push_back(sp);
          perm_fixed.insert(sp.object);
        } else {
          prefill_only_res.push_back(sp);
        }
      }
      // The previous decode can belong to another session (or to the load template).
      // Its mutable state has a dedicated VA. Packing those spans into the phase arena
      // would allocate a second, full-capacity copy for every idle session.
      if (plan->session_id) {
        for (const auto& sp : decode_resident_specs_) {
          const auto& rec = table_.get(sp.object);
          if (rec.persistent && is_kv_or_state_kind(rec.kind)) perm_fixed.insert(sp.object);
        }
      }
      bool rebuild_decode_pool = !decode_resident_specs_.empty() && decode_pool_layout_.empty();
      if (!rebuild_decode_pool && !decode_resident_specs_.empty() && !next_decode_layout.empty()) {
        for (int fid : perm_fixed) {
          if (next_decode_layout.count(fid) != 0) {
            rebuild_decode_pool = true;
            pool_shrunk_for_fixed = true;
            break;
          }
        }
      }
      if (rebuild_decode_pool) {
        build_decode_pool_layout(decode_resident_specs_, perm_fixed, &next_decode_layout, &next_decode_pool_end);
      }
      // Preserve existing live/decode pool slots strictly at/above `needed_arena_bytes` using the exact same O(delta)
      // in-place slot reuser & per-size-class slab compactor as phase=1 so both load->prefill and inter-prompt
      // decode->prefill (`phase=1 -> phase=0`) avoid relocating ~2,000 unchanged experts (~10 GiB, ~4 s).
      size_t prefill_end = needed_arena_bytes;
      if (!prefill_only_res.empty()) {
        std::unordered_map<int, PoolSlot> prev_phase0_hint = next_decode_layout;
        for (const auto& [tid, slot] : pool_valid_contents_) prev_phase0_hint[tid] = slot;
        for (size_t i = 0; i < table_.size(); ++i) {
          const auto& rec = table_.get(int(i));
          if (rec.is_pool_resident()) {
            prev_phase0_hint[int(i)] = PoolSlot{int(i), rec.resident_pool_offset, rec.resident_pool_bytes};
          }
        }
        size_t phase0_ceiling_hint = next_decode_pool_end;
        size_t phase0_soft_cap = std::numeric_limits<size_t>::max();
        if (eff_phase0_ceiling < std::numeric_limits<size_t>::max()) {
          size_t fixed_dev = 0;
          std::unordered_map<int, std::vector<uint8_t>> fg;
          for (const auto& sp : next_fixed_resident) {
            if (sp.bytes == 0 || !is_active(sp.object)) continue;
            const size_t g0 = sp.offset / gran;
            const size_t g1 = (sp.offset + sp.bytes + gran - 1) / gran;
            auto& bits = fg[sp.object];
            if (bits.size() < g1) bits.resize(g1, 0);
            for (size_t g = g0; g < g1; ++g) {
              if (!bits[g]) {
                bits[g] = 1;
                fixed_dev += gran;
              }
            }
          }
          const size_t avail_arena =
              eff_phase0_ceiling > fixed_dev ? ((eff_phase0_ceiling - fixed_dev) / gran) * gran : 0;
          if (avail_arena >= needed_arena_bytes) {
            phase0_ceiling_hint = std::min(phase0_ceiling_hint, avail_arena);
            phase0_soft_cap = avail_arena;
          } else {
            phase0_ceiling_hint = 0;
            phase0_soft_cap = needed_arena_bytes;
          }
        }
        std::unordered_map<int, PoolSlot> phase0_layout;
        build_decode_pool_layout(prefill_only_res, perm_fixed, &phase0_layout, &prefill_end, &prev_phase0_hint,
                                 needed_arena_bytes, phase0_ceiling_hint, phase0_soft_cap);
        next_pool_slots.reserve(phase0_layout.size());
        for (const auto& [tid, slot] : phase0_layout) next_pool_slots.push_back(slot);
        std::sort(next_pool_slots.begin(), next_pool_slots.end(),
                  [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
      }
      next_prefill_pool_end = prefill_end;
    } else if (plan->phase == 1u) {
      std::unordered_set<int> perm_fixed = session_resident_tids_;
      for (const auto& sp : next_resident) {
        const auto& rec = table_.get(sp.object);
        // Demand-paged persistent KV/draft/state objects (carrying sparse resident_spans) pin on their dedicated
        // fixed VA so multi-span granule diffs and dynamic grow/trim never collide with the weight phase pool;
        // Only anonymous, whole-object KV can safely move with the phase pool.
        const bool keep_fixed = (session_resident_tids_.count(sp.object) != 0) || (rec.mapped_bytes > 0) ||
                                (rec.persistent && is_kv_or_state_kind(rec.kind) &&
                                 (plan->session_id || active_spans_by_tid.count(sp.object) != 0));
        if (keep_fixed) {
          next_fixed_resident.push_back(sp);
          perm_fixed.insert(sp.object);
        }
      }
      // Build live pool occupancy hint (currently bound pool slots + valid high-zone contents from prior decode)
      // so build_decode_pool_layout preserves unchanged objects in-place with O(delta) transfers.
      const auto t_lay0 = vmm::Clock::now();
      std::unordered_map<int, PoolSlot> prev_pool_hint = pool_valid_contents_;
      for (size_t i = 0; i < table_.size(); ++i) {
        const auto& rec = table_.get(int(i));
        if (rec.is_pool_resident()) {
          prev_pool_hint[int(i)] = PoolSlot{int(i), rec.resident_pool_offset, rec.resident_pool_bytes};
        }
      }
      build_decode_pool_layout(next_resident, perm_fixed, &next_decode_layout, &next_decode_pool_end, &prev_pool_hint,
                               /*base_offset=*/0, /*ceiling_hint=*/table_.stream_arena_mapped_bytes());
      last_load_diag_.layout_ms = vmm::elapsed_ms(t_lay0);
      next_pool_slots.reserve(next_decode_layout.size());
      for (const auto& [tid, slot] : next_decode_layout) next_pool_slots.push_back(slot);
      std::sort(next_pool_slots.begin(), next_pool_slots.end(),
                [](const PoolSlot& a, const PoolSlot& b) { return a.offset < b.offset; });
    } else {
      next_fixed_resident = next_resident;
    }
  }

  // Phase 4a: simulate the device peak (fixed-VA resident pins + shared phase pool counted once + lent + workspace)
  // and the pinned-host write-back footprint for the active classes, refusing here if either exceeds its pool cap.
  size_t peak_dev_bytes = 0;
  size_t arena_mapped_target = table_.stream_arena_mapped_bytes();
  size_t host_prewarm_bytes = 0;
  size_t sim_host_peak = 0;
  size_t sim_stage_ring_bytes = 0;
  size_t non_pers_host_peak = 0;
  size_t pers_host_total = 0;
  // Account for single-copy resident weights whose host backing will be released immediately after H2D AND
  // non-resident weights explicitly demoting pinned -> pageable in Step C (before next_host_read_kv_tids /
  // host_scratch_arena_ allocate) so Phase 4a does not double-count resident/demoting weights + KV.
  size_t releasing_weight_pinned = 0;
  size_t releasing_weight_pageable = 0;
  size_t demoting_weight_pinned = 0;
  size_t retiring_weight_pinned = 0;
  size_t retiring_weight_pageable = 0;
  std::unordered_set<int> next_res_tids_sim;
  next_res_tids_sim.reserve(next_resident.size());
  for (const auto& sp : next_resident) next_res_tids_sim.insert(sp.object);
  if (!keep_resident_holds) {
    for (const auto& sp : next_resident) {
      const auto& rec = table_.get(sp.object);
      if (!is_weight_class(rec.kind) || !rec.release_host_on_move || !rec.has_host_backing() || rec.external_host) {
        continue;
      }
      const size_t b = rec.logical_bytes;
      if (rec.host_tier == HostTier::pinned) releasing_weight_pinned += b;
      else if (rec.host_tier == HostTier::pageable) releasing_weight_pageable += b;
    }
    for (const auto& old : resident_holds_) {
      if (next_res_tids_sim.count(old.object) != 0 || !is_active(old.object)) continue;
      const auto& rec = table_.get(old.object);
      if (!is_weight_class(rec.kind) || rec.has_host_copy() || rec.external_host) continue;
      const size_t b = rec.logical_bytes > 0 ? rec.logical_bytes : old.bytes;
      const bool dst_pg = (rec.planned_host_pageable == 1) ||
                          (rec.planned_host_pageable != 0 && rec.host_pageable);
      if (dst_pg) retiring_weight_pageable += b;
      else retiring_weight_pinned += b;
    }
    for (size_t i = 0; i < table_.size(); ++i) {
      const int tid = int(i);
      if (next_res_tids_sim.count(tid) != 0) continue;
      const auto& rec = table_.get(tid);
      if (!is_weight_class(rec.kind) || rec.external_host) continue;
      if (rec.host_tier == HostTier::pinned && rec.planned_host_pageable == 1) {
        demoting_weight_pinned += rec.logical_bytes;
      }
    }
  }
  const size_t raw_weight_pinned = table_.weight_pinned_host_bytes();
  const size_t raw_weight_pageable = table_.weight_pageable_host_bytes();
  const size_t weight_pinned_bytes =
      (raw_weight_pinned > (releasing_weight_pinned + demoting_weight_pinned)
           ? (raw_weight_pinned - releasing_weight_pinned - demoting_weight_pinned)
           : 0) +
      retiring_weight_pinned;
  const size_t weight_pageable_bytes =
      (raw_weight_pageable > releasing_weight_pageable ? (raw_weight_pageable - releasing_weight_pageable) : 0) +
      demoting_weight_pinned + retiring_weight_pageable;
  std::unordered_map<int, size_t> non_pers_max_wb;
  std::unordered_map<int, std::vector<std::pair<size_t, size_t>>> pers_wb_ranges;
  auto add_pers_wb_range = [&](int tid, size_t lo, size_t hi) {
    if (hi <= lo) return;
    auto& rs = pers_wb_ranges[tid];
    rs.push_back({lo, hi});
    std::sort(rs.begin(), rs.end());
    std::vector<std::pair<size_t, size_t>> merged;
    for (const auto& iv : rs) {
      if (!merged.empty() && iv.first <= merged.back().second) {
        merged.back().second = std::max(merged.back().second, iv.second);
      } else {
        merged.push_back(iv);
      }
    }
    rs = std::move(merged);
  };
  if (simulate_pools) {
    const size_t cur_mapped_pool = table_.stream_arena_mapped_bytes();
    size_t min_pool_need = 0;
    size_t desired_pool_need = 0;
    if (!next_shared_pool_enabled) {
      const bool release_arena_for_decode = (plan->phase == 1u && needed_arena_bytes == 0);
      min_pool_need = release_arena_for_decode
                          ? 0
                          : (needed_arena_bytes > 0 ? std::max(cur_mapped_pool, vmm::round_up(needed_arena_bytes, gran))
                                                    : cur_mapped_pool);
      desired_pool_need = min_pool_need;
    } else {
      const size_t this_phase_need =
          vmm::round_up(plan->phase == 0u ? next_prefill_pool_end : next_decode_pool_end, gran);
      const size_t other_phase_need =
          vmm::round_up(plan->phase == 0u ? next_decode_pool_end : next_prefill_pool_end, gran);
      min_pool_need = this_phase_need;
      desired_pool_need = pool_shrunk_for_fixed
                              ? std::max(this_phase_need, other_phase_need)
                              : std::max({cur_mapped_pool, this_phase_need, other_phase_need});
    }
    size_t cur_dev_bytes = 0;
    int peak_step = 0;
    std::unordered_map<int, std::vector<uint32_t>> sim_refs;
    auto sim_add = [&](const StepPiece& p) {
      // Streamed and pool-resident pieces live inside the shared pre-mapped pool (counted once via arena_mapped_target).
      if (p.bytes == 0 || !is_active(p.object) || p.arena_offset != kNoArenaOffset) return;
      // S2: decode row, feature-tap, and non-visit drafter K/V buffers live in the unpaged seq allocation
      // (already deducted via seq_size.unpaged_device; fixed addresses for CUDA graphs, never mapped by PagedRuntime).
      const auto& sim_rec = table_.get(p.object);
      if (plan->phase == 1u &&
          (sim_rec.kind == ObjectClass::row_result || sim_rec.kind == ObjectClass::feature_tap ||
           ((sim_rec.kind == ObjectClass::kv_exact || sim_rec.kind == ObjectClass::recurrent_state) &&
            sim_rec.owner_kind != FLYX_RES_OWNER_VISIT)))
        return;
      auto& refs = sim_refs[p.object];
      const size_t g0 = p.offset / gran, g1 = (p.offset + p.bytes + gran - 1) / gran;
      if (refs.size() < g1) refs.resize(g1, 0);
      for (size_t g = g0; g < g1; ++g) {
        if (refs[g]++ == 0) cur_dev_bytes += gran;
      }
    };
    auto sim_sub = [&](const StepPiece& p) {
      if (p.bytes == 0 || !is_active(p.object) || p.arena_offset != kNoArenaOffset) return;
      const auto& sim_rec = table_.get(p.object);
      if (plan->phase == 1u &&
          (sim_rec.kind == ObjectClass::row_result || sim_rec.kind == ObjectClass::feature_tap ||
           ((sim_rec.kind == ObjectClass::kv_exact || sim_rec.kind == ObjectClass::recurrent_state) &&
            sim_rec.owner_kind != FLYX_RES_OWNER_VISIT)))
        return;
      auto& refs = sim_refs[p.object];
      const size_t g0 = p.offset / gran, g1 = (p.offset + p.bytes + gran - 1) / gran;
      for (size_t g = g0; g < g1 && g < refs.size(); ++g) {
        if (refs[g] > 0 && --refs[g] == 0) cur_dev_bytes -= gran;
      }
    };
    for (const auto& p : next_fixed_resident) sim_add(p);
    // Clamp speculative other-phase pool growth to device cap (and any live phase-0 headroom ceiling leaving room for
    // carried prefill buffers outside the paged pool) against the FULL simulated non-arena peak across steps
    // (including pull_before_first and per-step lent/KV allocations), so wide prefill trims the high-zone tail cleanly.
    const size_t dev_cap = dev_pool_.cap_bytes();
    const size_t eff_dev_cap =
        (plan->phase == 0u) ? std::min(dev_cap, eff_phase0_ceiling) : std::min(dev_cap, plan_dev_cap);
    size_t peak_non_arena_dev = 0;
    auto consider_peak = [&](int step, size_t ws_bytes) {
      const size_t total = cur_dev_bytes + ws_bytes;
      if (total > peak_non_arena_dev) {
        peak_non_arena_dev = total;
        peak_step = step;
      }
    };
    for (const auto& p : next_lists.pull_before_first) sim_add(p);
    consider_peak(0, 0);
    // Live host-backing peak, not the cumulative sum: an object's backing (pool-backed write-back targets only)
    // grows to its furthest write-back end and is freed at its release_host step, so prewarm and the cap check
    // size to what is simultaneously live (49 transient row-results peak at ~7 live, not 49).
    std::unordered_map<int, size_t> host_live_by_obj;
    std::unordered_map<int, size_t> pageable_live_by_obj;
    std::unordered_map<int, std::vector<uint8_t>> host_gran_by_obj;
    std::unordered_map<int, std::vector<uint8_t>> pageable_gran_by_obj;
    std::unordered_map<int, size_t> non_pers_live_by_obj;
    size_t host_total = 0;
    size_t host_peak = 0;
    size_t pageable_total = 0;
    size_t pageable_peak = 0;
    size_t non_pers_live = 0;
    int host_exceed_step = -1;
    auto add_sparse_granules = [&](std::unordered_map<int, std::vector<uint8_t>>& gmap,
                                   std::unordered_map<int, size_t>& lmap, int tid, size_t g0, size_t g1,
                                   size_t& total_out) -> size_t {
      auto& bits = gmap[tid];
      if (bits.size() < g1) bits.resize(g1, 0);
      size_t added = 0;
      for (size_t g = g0; g < g1; ++g) {
        if (!bits[g]) {
          bits[g] = 1;
          added += gran;
        }
      }
      if (added > 0) {
        lmap[tid] += added;
        total_out += added;
      }
      return added;
    };
    bool any_pinned_host_read_kv = false;
    for (int tid : next_host_read_kv_tids) {
      const auto& rec = table_.get(tid);
      if (!rec.external_host && rec.logical_bytes > 0) {
        const bool dst_pageable = (rec.planned_host_pageable == 1);
        const auto sit = active_spans_by_tid.find(tid);
        auto add_hr_range = [&](size_t lo, size_t hi) {
          if (hi <= lo) return;
          const size_t g0 = lo / gran;
          const size_t g1 = (hi + gran - 1) / gran;
          if (dst_pageable) {
            (void)add_sparse_granules(pageable_gran_by_obj, pageable_live_by_obj, tid, g0, g1, pageable_total);
          } else {
            any_pinned_host_read_kv = true;
            pers_host_total += add_sparse_granules(host_gran_by_obj, host_live_by_obj, tid, g0, g1, host_total);
            add_pers_wb_range(tid, lo, hi);
          }
        };
        if (sit != active_spans_by_tid.end() && !sit->second.empty()) {
          for (const StepPiece& sp : sit->second) add_hr_range(sp.offset, sp.offset + sp.bytes);
        } else {
          add_hr_range(0, rec.logical_bytes);
        }
      }
    }
    if (host_total > host_peak) host_peak = host_total;
    if (pageable_total > pageable_peak) pageable_peak = pageable_total;
    size_t cur_ws_bytes = 0;
    for (size_t si = 0; si < next_lists.steps.size(); ++si) {
      const auto& st = next_lists.steps[si];
      if (ws_active) {
        // When workspace is packed inside the pre-mapped transient arena, its bytes are already counted once in
        // arena_mapped_target (zero extra granules outside the arena).
        cur_ws_bytes = (st.workspace_arena_offset != kNoArenaOffset) ? 0 : vmm::round_up(st.workspace_bytes, gran);
      }
      for (const auto& p : st.allocate) sim_add(p);
      for (const auto& p : st.pull_for_next) sim_add(p);
      consider_peak(int(si), cur_ws_bytes);
      for (const auto& p : st.write_back) {
        if (p.bytes == 0 || !is_active(p.object)) continue;
        const auto& rec = table_.get(p.object);
        if (!rec.external_host) {
          const size_t raw_end = p.offset + p.bytes;
          const size_t need = vmm::round_up(raw_end, gran);
          const bool dst_pageable =
              (rec.planned_host_pageable == 1) ||
              (rec.planned_host_pageable != 0 &&
               (rec.host_tier == HostTier::pageable || (rec.host_tier == HostTier::none && rec.host_pageable)));
          if (rec.persistent) {
            const size_t g0 = p.offset / gran;
            const size_t g1 = (raw_end + gran - 1) / gran;
            add_pers_wb_range(p.object, p.offset, raw_end);
            if (dst_pageable) {
              (void)add_sparse_granules(pageable_gran_by_obj, pageable_live_by_obj, p.object, g0, g1, pageable_total);
            } else {
              pers_host_total +=
                  add_sparse_granules(host_gran_by_obj, host_live_by_obj, p.object, g0, g1, host_total);
            }
          } else if (dst_pageable) {
            size_t& pslot = pageable_live_by_obj[p.object];
            if (need > pslot) {
              pageable_total += need - pslot;
              pslot = need;
            }
          } else {
            size_t& slot = host_live_by_obj[p.object];
            if (need > slot) {
              host_total += need - slot;
              slot = need;
            }
            size_t& nm = non_pers_max_wb[p.object];
            if (raw_end > nm) nm = raw_end;
            const size_t need_256 = vmm::round_up(raw_end, size_t(256));
            size_t& nslot = non_pers_live_by_obj[p.object];
            if (need_256 > nslot) {
              non_pers_live += need_256 - nslot;
              nslot = need_256;
            }
          }
        }
      }
      if (host_total > host_peak) host_peak = host_total;
      if (pageable_total > pageable_peak) pageable_peak = pageable_total;
      if (non_pers_live > non_pers_host_peak) non_pers_host_peak = non_pers_live;
      if (host_exceed_step < 0 && host_pool_.cap_bytes() < std::numeric_limits<size_t>::max() &&
          weight_pinned_bytes + host_total > host_pool_.cap_bytes()) {
        host_exceed_step = int(si);
      }
      for (const auto& p : st.release) sim_sub(p);
      for (const auto& p : st.release_host) {
        const auto it = host_live_by_obj.find(p.object);
        if (it != host_live_by_obj.end()) {
          host_total -= it->second;
          host_live_by_obj.erase(it);
        }
        host_gran_by_obj.erase(p.object);
        const auto pit = pageable_live_by_obj.find(p.object);
        if (pit != pageable_live_by_obj.end()) {
          pageable_total -= pit->second;
          pageable_live_by_obj.erase(pit);
        }
        pageable_gran_by_obj.erase(p.object);
        const auto nit = non_pers_live_by_obj.find(p.object);
        if (nit != non_pers_live_by_obj.end()) {
          non_pers_live -= nit->second;
          non_pers_live_by_obj.erase(nit);
        }
      }
    }
    arena_mapped_target = desired_pool_need;
    if (eff_dev_cap < std::numeric_limits<size_t>::max() && peak_non_arena_dev + arena_mapped_target > eff_dev_cap) {
      const size_t avail = eff_dev_cap > peak_non_arena_dev ? ((eff_dev_cap - peak_non_arena_dev) / gran) * gran : 0;
      arena_mapped_target = std::max(min_pool_need, avail);
    }
    peak_dev_bytes = peak_non_arena_dev + arena_mapped_target;
    // The pinned staging ring (StepExecutor allocates directly via cudaHostAlloc, so it adds to the cap check
    // without prewarming host_pool_ to avoid double-reserving pinned RAM).
    const size_t stage_ring_bytes = compute_stage_ring_bytes(next_lists);
    sim_stage_ring_bytes = stage_ring_bytes;
    sim_host_peak = host_peak;
    host_prewarm_bytes = weight_pinned_bytes + host_peak;
    const size_t host_total_need = weight_pinned_bytes + host_peak + stage_ring_bytes;
    const size_t pageable_total_need = weight_pageable_bytes + pageable_peak;
    if (dev_cap < std::numeric_limits<size_t>::max() && peak_dev_bytes > dev_cap) {
      throw std::out_of_range("paged PagedRuntime::load_plan: simulated device peak (" +
                              std::to_string(peak_dev_bytes) + " B at step " + std::to_string(peak_step) +
                              ") exceeds device pool cap (" + std::to_string(dev_cap) + " B) by " +
                              std::to_string(peak_dev_bytes - dev_cap) +
                              " B; the cap is the VRAM budget for the active classes, so raise it or shrink the "
                              "plan's live bytes at the peak step");
    }
    const size_t host_cap = host_pool_.cap_bytes();
    if (host_cap < std::numeric_limits<size_t>::max() && host_total_need > host_cap) {
      const int step = host_exceed_step >= 0 ? host_exceed_step : int(next_lists.steps.size()) - 1;
      throw std::out_of_range("paged PagedRuntime::load_plan: simulated pinned-host peak (" +
                              std::to_string(host_total_need) + " B at step " + std::to_string(step) +
                              ", stage_ring=" + std::to_string(stage_ring_bytes) +
                              " B) exceeds host pool cap (" + std::to_string(host_cap) + " B) by " +
                              std::to_string(host_total_need - host_cap) +
                              " B; the cap is the pinned-RAM budget for write-back backing and staging, so raise it "
                              "or shrink the plan's pinned footprint");
    }
    const size_t pageable_cap = pageable_pool_.cap_bytes();
    if (pageable_cap < std::numeric_limits<size_t>::max() && pageable_total_need > pageable_cap) {
      throw std::out_of_range("paged PagedRuntime::load_plan: simulated pageable-host peak (" +
                              std::to_string(pageable_total_need) + " B) exceeds pageable pool cap (" +
                              std::to_string(pageable_cap) + " B) by " +
                              std::to_string(pageable_total_need - pageable_cap) + " B");
    }
  }

  // Phase 4b (before commit): reserve/grow the shared phase pool and transition fixed-VA pins without transient
  // old-union-new VRAM spikes (M5) while preserving atomic rollback on failure (M-7). In steady state with the shared
  // phase pool enabled, fixed-VA deltas are empty and the shared pool is already mapped to max(prefill, decode), so
  // prefill <-> decode transitions perform zero VMM calls.
  if (is_load_va_phase && plan->stream_arena_bytes > 0 && table_.stream_arena_mapped_bytes() == 0) {
    table_.reserve_stream_arena_va(size_t(plan->stream_arena_bytes));
  }
  struct PendingShrink {
    int object = -1;
    size_t offset = 0;
    size_t bytes = 0;
    StepPiece old_piece;
  };
  std::vector<StepPiece> planned_fixed_holds;
  std::vector<StepPiece> planned_resident_holds;
  std::vector<PoolSlot> inplace_valid_pool_slots;
  std::vector<std::pair<size_t, size_t>> inplace_scratch_ranges;
  std::unordered_set<int> retired_fixed_tids;
  if (!keep_resident_holds) {
    std::vector<StepPiece> to_acquire;
    std::vector<StepPiece> to_retire;
    std::vector<PendingShrink> to_shrink;

    // Exact per-object granule set diff between old fixed_resident_holds_ and next_fixed_resident:
    // supports multi-span demand-paged objects (e.g. FP8 data+scale or 4-plane kv_draft), avoids
    // redundant unmap/remap of retained granules, and keeps every granule refcounted exactly once.
    auto merge_granule_disjoint = [&](int tid, std::vector<StepPiece>& spans) {
      if (spans.size() <= 1) return;
      std::sort(spans.begin(), spans.end(), [](const StepPiece& a, const StepPiece& b) {
        return a.offset != b.offset ? a.offset < b.offset : a.bytes < b.bytes;
      });
      std::vector<StepPiece> out;
      for (const StepPiece& sp : spans) {
        if (sp.bytes == 0) continue;
        if (!out.empty()) {
          const size_t prev_g1 = (out.back().offset + out.back().bytes + gran - 1) / gran;
          const size_t cur_g0 = sp.offset / gran;
          if (cur_g0 < prev_g1) {
            const size_t end = std::max(out.back().offset + out.back().bytes, sp.offset + sp.bytes);
            out.back().bytes = end - out.back().offset;
            continue;
          }
        }
        out.push_back(sp);
      }
      spans = std::move(out);
      (void)tid;
    };

    std::unordered_map<int, std::vector<StepPiece>> old_fixed_by_tid;
    for (const auto& sp : fixed_resident_holds_) {
      if (sp.object < 0 || sp.bytes == 0) continue;
      if (!is_active(sp.object)) {
        planned_fixed_holds.push_back(sp);  // unmigrated class: leave its pin alone (M-8)
      } else {
        old_fixed_by_tid[sp.object].push_back(sp);
      }
    }
    std::unordered_map<int, std::vector<StepPiece>> new_fixed_by_tid;
    for (const auto& sp : next_fixed_resident) {
      if (sp.object < 0 || sp.bytes == 0) continue;
      if (table_.get(sp.object).map_mode == DeviceMapMode::whole_prefix) {
        throw std::logic_error("paged PagedRuntime::load_plan: cannot pin object '" + table_.get(sp.object).name +
                               "' while mapped in whole_prefix mode");
      }
      new_fixed_by_tid[sp.object].push_back(sp);
    }
    std::unordered_set<int> all_fixed_tids;
    for (const auto& [tid, _] : old_fixed_by_tid) all_fixed_tids.insert(tid);
    for (const auto& [tid, _] : new_fixed_by_tid) all_fixed_tids.insert(tid);

    for (int tid : all_fixed_tids) {
      const size_t va_b = table_.get(tid).va_bytes;
      const size_t n_gran = (va_b + gran - 1) / gran;
      std::vector<uint8_t> old_g(n_gran, 0), new_g(n_gran, 0);
      auto oit = old_fixed_by_tid.find(tid);
      if (oit != old_fixed_by_tid.end()) {
        for (const auto& sp : oit->second) {
          const size_t g0 = sp.offset / gran;
          const size_t g1 = std::min(n_gran, (sp.offset + sp.bytes + gran - 1) / gran);
          for (size_t g = g0; g < g1; ++g) old_g[g] = 1;
        }
      }
      auto nit = new_fixed_by_tid.find(tid);
      if (nit != new_fixed_by_tid.end()) {
        merge_granule_disjoint(tid, nit->second);
        for (const auto& sp : nit->second) {
          planned_fixed_holds.push_back(sp);
          const size_t g0 = sp.offset / gran;
          const size_t g1 = std::min(n_gran, (sp.offset + sp.bytes + gran - 1) / gran);
          for (size_t g = g0; g < g1; ++g) new_g[g] = 1;
        }
      }
      for (size_t g = 0; g < n_gran;) {
        if (!(old_g[g] && !new_g[g])) {
          ++g;
          continue;
        }
        const size_t r0 = g;
        while (g < n_gran && old_g[g] && !new_g[g]) ++g;
        const size_t lo = r0 * gran;
        const size_t hi = std::min(g * gran, va_b);
        if (hi > lo) {
          to_retire.push_back({tid, 0, hi - lo, lo});
          retired_fixed_tids.insert(tid);
        }
      }
      for (size_t g = 0; g < n_gran;) {
        if (!(new_g[g] && !old_g[g])) {
          ++g;
          continue;
        }
        const size_t r0 = g;
        while (g < n_gran && new_g[g] && !old_g[g]) ++g;
        const size_t lo = r0 * gran;
        const size_t hi = std::min(g * gran, va_b);
        if (hi > lo) to_acquire.push_back({tid, 0, hi - lo, lo});
      }
    }

    // Build planned_resident_holds = granule-disjoint fixed holds + pool-resident holds + preserved unmigrated holds.
    planned_resident_holds.clear();
    for (const auto& sp : planned_fixed_holds) {
      if (is_active(sp.object)) planned_resident_holds.push_back(sp);
    }
    for (const auto& slot : next_pool_slots) {
      planned_resident_holds.push_back({slot.tid, 0, slot.bytes, 0});
    }
    std::unordered_set<int> next_res_tids;
    next_res_tids.reserve(planned_resident_holds.size());
    for (const auto& p : planned_resident_holds) next_res_tids.insert(p.object);
    std::vector<StepPiece> retired_from_residency;
    for (const auto& old : resident_holds_) {
      if (next_res_tids.count(old.object) != 0) continue;
      if (!is_active(old.object)) {
        planned_resident_holds.push_back(old);
      } else {
        retired_from_residency.push_back(old);
      }
    }

    // Snapshot previous pool bindings for M-7 atomic rollback and identify objects eligible for:
    //   1) In-VRAM D2D pool relocation (pool -> pool within invariant stream_arena_va_, ~800 GB/s, 0 PCIe/host RAM);
    //   2) Zero-VMM batched full-duplex wave swap (single-copy pool evicts <-> pinned single-copy pool promotes,
    //      reusing freed pinned_arena_ granules across waves with ~97% fewer WDDM map/access/unmap calls).
    const size_t prev_arena_mapped = table_.stream_arena_mapped_bytes();
    const bool can_use_arena_inplace =
        next_shared_pool_enabled && table_.stream_arena_ptr() != nullptr && prev_arena_mapped > 0 &&
        (!simulate_pools || arena_mapped_target <= table_.stream_arena_va_bytes());
    std::vector<PoolSlot> prev_pool_bindings;
    std::unordered_map<int, PoolSlot> prev_pool_by_tid;
    for (size_t i = 0; i < table_.size(); ++i) {
      const auto& rec = table_.get(int(i));
      if (rec.is_pool_resident()) {
        const PoolSlot ps{int(i), rec.resident_pool_offset, rec.resident_pool_bytes};
        prev_pool_bindings.push_back(ps);
        prev_pool_by_tid[int(i)] = ps;
      }
    }
    std::unordered_map<int, PoolSlot> next_pool_by_tid;
    for (const auto& slot : next_pool_slots) next_pool_by_tid[slot.tid] = slot;

    struct PoolWaveEvict {
      int tid = -1;
      size_t old_off = 0;
      size_t bytes = 0;
    };
    struct PoolWavePromote {
      int tid = -1;
      size_t new_off = 0;
      size_t bytes = 0;
    };
    struct PoolD2dReloc {
      int tid = -1;
      size_t old_off = 0;
      size_t new_off = 0;
      size_t bytes = 0;
      bool is_kv = false;
      bool scratch_used = false;
    };
    std::vector<PoolWavePromote> wave_promote;
    if (can_use_arena_inplace) {
      const uintptr_t cur_va = uintptr_t(table_.stream_arena_ptr());
      for (const auto& slot : next_pool_slots) {
        if (prev_pool_by_tid.count(slot.tid) != 0) continue;
        const auto& rec = table_.get(slot.tid);
        if (!is_weight_class(rec.kind) || !rec.release_host_on_move || !rec.has_host_backing() || rec.external_host ||
            rec.host_tier != HostTier::pinned) {
          continue;
        }
        const size_t len = rec.logical_bytes > 0 ? rec.logical_bytes : slot.bytes;
        if (len == 0 || len > slot.bytes || !rec.host_range_valid(0, len)) continue;
        if (cur_va == pool_valid_va_base_) {
          const auto vit = pool_valid_contents_.find(slot.tid);
          if (vit != pool_valid_contents_.end() && vit->second.offset == slot.offset && vit->second.bytes == len) {
            continue;
          }
        }
        wave_promote.push_back({slot.tid, slot.offset, len});
      }
    }
    const bool has_pinned_promote = !wave_promote.empty();
    std::vector<PoolWaveEvict> wave_evict;
    std::vector<PoolD2dReloc> d2d_reloc;
    std::unordered_map<int, std::vector<std::pair<size_t, size_t>>> incoming_pulls;
    {
      auto record_pulls = [&](const std::vector<StepPiece>& ps) {
        for (const auto& p : ps) {
          if (p.bytes > 0 && p.object >= 0) incoming_pulls[p.object].push_back({p.offset, p.offset + p.bytes});
        }
      };
      record_pulls(next_lists.pull_before_first);
      for (const auto& st : next_lists.steps) record_pulls(st.pull_for_next);
    }
    bool has_stepc_pinned_release = false;
    for (const auto& sp : planned_resident_holds) {
      if (sp.object < 0 || sp.bytes == 0) continue;
      const auto& srec = table_.get(sp.object);
      if (is_weight_class(srec.kind) && srec.release_host_on_move && !srec.external_host &&
          srec.host_tier == HostTier::pinned && srec.has_host_backing()) {
        has_stepc_pinned_release = true;
        break;
      }
    }
    auto is_streamed_pinned_retire = [&](int tid, const ObjectRecord& rec) -> bool {
      return plan->phase == 0u && incoming_pulls.count(tid) != 0 && rec.planned_host_pageable == 0;
    };

    // Before retiring any resident persistent object (fixed-VA OR pool-resident, e.g. decode KV/ShortConv when
    // switching back to a continuation prefill pass with pos_begin > 0, or while another live session owns the paged
    // KV slots), save ranges back to pinned host backing so tokens written on-device during decode or loaded via
    // snapshot_load survive. Fresh single-session prefill passes (pos_begin == 0, preserve_resident_kv == false)
    // emit zero KV/ShortConv pulls, so this copies 0 bytes on fresh prompts.
    {

      // Before allocating pinned host backing for KV/state demoted from GPU to host_read in decode,
      // release prefill-only host scratch arena (and stage ring / idle pool when pinned host KV is needed).
      if (plan->phase == 1u && !next_host_read_kv_tids.empty()) {
        table_.release_host_scratch_arena(nullptr);
        bool any_pinned_kv = false;
        for (int tid : next_host_read_kv_tids) {
          if (table_.get(tid).planned_host_pageable != 1) {
            any_pinned_kv = true;
            break;
          }
        }
        if (any_pinned_kv) {
          executor_.release_stage_ring();
          trim_host_pool_reclaiming(0, &load_vmm_stats_);
        }
      }

      // Step A (single-copy seesaw phase 1 -> phase 0): before D2H-retiring single-copy decode weights back to host,
      // release or demote any pinned kv_exact / kv_draft objects whose incoming prefill plan no longer needs them
      // pinned (fresh prompt with !preserve_resident_kv drops pinned KV zero-copy; continuation prompt retiers to
      // PageablePool when planned_host_pageable == 1), freeing 6-12 GiB of host_pool_ granules immediately.
      if (plan->phase == 0u) {
        for (size_t i = 0; i < table_.size(); ++i) {
          const int tid = int(i);
          const auto& rec = table_.get(tid);
          if (!is_active(tid) || rec.external_host || rec.host_tier != HostTier::pinned) continue;
          if (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::kv_draft) continue;
          if (next_host_read_tids.count(tid) != 0) continue;
          // Keep already-mapped pinned KV backing untouched when preserving live KV or small (<= 64 MiB/plane,
          // preserving 0-VMM steady phase switching on short contexts); on fresh 384K-1M prompts, release idle
          // full-context pinned KV granules from phase=1 so phase=0 commits only the sparse prompt write-back range.
          const bool incoming_pinned_wb =
              (rec.kind == ObjectClass::kv_exact && rec.planned_host_pageable != 1 && pers_wb_ranges.count(tid) != 0 &&
               (preserve_resident_kv || rec.host_mapped_bytes <= (size_t(64) << 20)));
          if (incoming_pinned_wb) continue;
          if (rec.kind == ObjectClass::kv_draft || !preserve_resident_kv) {
            table_.release_host_backing(tid, &load_vmm_stats_);
          } else if (rec.planned_host_pageable == 1) {
            table_.retier_host_backing(tid, HostTier::pageable, &load_vmm_stats_);
          }
        }
      }

      // Reuse persistent d2h_stream_ (avoid per-publish cudaStreamCreate/Destroy overhead) and preserve BOTH
      // persistent KV/ShortConv objects AND any single-copy resident weights whose host backing was released!
      const auto t_ret0 = vmm::Clock::now();
      // Pre-allocate host arena slices in two contiguous batches (pinned + pageable) for retiring single-copy
      // expert_group weights so Windows WDDM executes O(segments) cuMemSetAccess calls instead of one per expert.
      const size_t eff_host_cap = std::min(host_pool_.cap_bytes(), live_pinned_ceiling);
      std::unordered_map<int, HostTier> batched_retire_tier;
      {
        std::vector<std::pair<int, size_t>> pinned_batch;
        std::vector<std::pair<int, size_t>> pageable_batch;
        const size_t est_pinned_base = active_host_lent_bytes();
        const size_t free_backed = table_.pinned_arena_free_backed_bytes();
        size_t batch_pinned_raw = 0;
        // Pass 0 allocates pinned slots for phase=0 streamed weights whose StepLists require pinned backing (no
        // stage ops exist for them); pass 1 handles all remaining retiring experts (e.g. decode host_read).
        for (int pass = 0; pass < 2; ++pass) {
          for (const auto& old : retired_from_residency) {
            if (old.offset != 0 || old.bytes == 0) continue;
            const ObjectRecord& rec = table_.get(old.object);
            if (rec.kind != ObjectClass::expert_group || rec.has_host_copy() || rec.external_host ||
                rec.has_host_backing() || rec.tier_arena_ptr)
              continue;
            if (!table_.device_range_resident_or_bound(old.object, 0, old.bytes)) continue;
            const bool streamed_pin = is_streamed_pinned_retire(old.object, rec);
            if ((pass == 0) != streamed_pin) continue;
            const bool demoting_to_host_read = (next_host_read_tids.count(old.object) != 0);
            HostTier t =
                demoting_to_host_read
                    ? (rec.planned_host_pageable == 1 ? HostTier::pageable : HostTier::pinned)
                    : (rec.planned_host_pageable == 1
                           ? HostTier::pageable
                           : (rec.planned_host_pageable == 0 ? HostTier::pinned
                                                             : (rec.host_pageable ? HostTier::pageable : HostTier::pinned)));
            if (can_use_arena_inplace && has_pinned_promote && t == HostTier::pinned) {
              const auto pit = prev_pool_by_tid.find(old.object);
              if (pit != prev_pool_by_tid.end() && old.bytes <= pit->second.bytes) continue;  // deferred to wave_evict
            }
            const size_t aligned = vmm::round_up(std::max<size_t>(rec.logical_bytes, old.bytes), size_t(256));
            const size_t next_raw = batch_pinned_raw + aligned;
            const size_t net_new = next_raw > free_backed ? (next_raw - free_backed) : 0;
            // Never silently downgrade a phase=0 streamed planned-pinned weight to pageable when Step C has no
            // incoming pinned releases to promote it back (its StepLists has no stage ops; bind_weights would throw).
            const bool may_spill_pageable = !streamed_pin || has_stepc_pinned_release;
            if (t == HostTier::pinned && may_spill_pageable && eff_host_cap < std::numeric_limits<size_t>::max() &&
                est_pinned_base + vmm::round_up(net_new, gran) > eff_host_cap) {
              t = HostTier::pageable;
            }
            if (t == HostTier::pinned) {
              pinned_batch.emplace_back(old.object, old.bytes);
              batch_pinned_raw = next_raw;
            } else {
              pageable_batch.emplace_back(old.object, old.bytes);
            }
            batched_retire_tier[old.object] = t;
          }
        }
        if (pinned_batch.size() > 1) {
          table_.ensure_host_backing_batch(pinned_batch, HostTier::pinned, &load_vmm_stats_);
        }
        if (pageable_batch.size() > 1) {
          table_.ensure_host_backing_batch(pageable_batch, HostTier::pageable, &load_vmm_stats_);
        }
      }
      bool any_d2h_async = false;
      size_t d2h_bounce_cap = 0;
      uint8_t* d2h_bounce = nullptr;
      for (const auto& old : retired_from_residency) {
        const ObjectRecord& rec = table_.get(old.object);
        const bool single_copy_weight = is_weight_class(rec.kind) && !rec.has_host_copy() && !rec.external_host;
        if (!rec.persistent && !single_copy_weight) continue;
        const auto it = incoming_pulls.find(old.object);
        const bool demoting_to_host_read =
            (next_host_read_tids.count(old.object) != 0) &&
            (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state || single_copy_weight);
        const bool save_whole =
            single_copy_weight ||
            ((preserve_resident_kv || demoting_to_host_read) &&
             (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state));
        if (it == incoming_pulls.end() && !save_whole) continue;
        HostTier target_tier =
            demoting_to_host_read
                ? (((rec.kind == ObjectClass::expert_group || rec.kind == ObjectClass::kv_exact) &&
                    rec.planned_host_pageable == 1)
                       ? HostTier::pageable
                       : HostTier::pinned)
                : (rec.planned_host_pageable == 1
                       ? HostTier::pageable
                       : (rec.planned_host_pageable == 0 ? HostTier::pinned
                                                         : (rec.host_pageable ? HostTier::pageable : HostTier::pinned)));
        if (const auto btit = batched_retire_tier.find(old.object); btit != batched_retire_tier.end()) {
          target_tier = btit->second;
        }
        // Defer single-copy pool-resident weights retiring to pinned host into the zero-VMM batched full-duplex wave
        // swap whenever incoming pinned promotes exist, so freed promote granules are reused directly without WDDM
        // cuMemMap/cuMemSetAccess/cuMemUnmap churn.
        if (can_use_arena_inplace && has_pinned_promote && single_copy_weight && target_tier == HostTier::pinned &&
            old.offset == 0 && !rec.has_host_backing()) {
          const auto pit = prev_pool_by_tid.find(old.object);
          if (pit != prev_pool_by_tid.end() && old.bytes > 0 && old.bytes <= pit->second.bytes &&
              table_.device_range_resident_or_bound(old.object, 0, old.bytes)) {
            wave_evict.push_back({old.object, pit->second.offset, old.bytes});
            continue;
          }
        }
        // Zero-spike single-copy seesaw: when host_pool_ is tight during Step A (before Step C releases incoming
        // resident weights' pinned granules), land retiring single-copy weights in PageablePool first; Step C will
        // retier any planned-pinned host_read weights into the exact pinned granules freed by incoming H2D moves.
        const bool may_spill_unbatched = !is_streamed_pinned_retire(old.object, rec) || has_stepc_pinned_release;
        const size_t unbatched_free_backed = table_.pinned_arena_free_backed_bytes();
        const size_t unbatched_net = old.bytes > unbatched_free_backed ? (old.bytes - unbatched_free_backed) : 0;
        if (single_copy_weight && !rec.has_host_backing() && target_tier == HostTier::pinned && may_spill_unbatched &&
            eff_host_cap < std::numeric_limits<size_t>::max() &&
            active_host_lent_bytes() + vmm::round_up(unbatched_net, gran) > eff_host_cap) {
          target_tier = HostTier::pageable;
        }
        // A fixed-VA demand-paged KV/recurrent object's granules hold every token decode rounds wrote inside those
        // mapped granules (even past the original plan span's byte end within the same 2 MiB granule). Clamp saves
        // to the full mapped granule span [mapped_lo, mapped_hi) so retiring or switching to a continuation prefill
        // never drops tokens written inside an already-mapped granule.
        const bool fixed_kv_gran = !rec.is_pool_resident() && is_kv_or_state_kind(rec.kind) && gran > 0;
        const size_t mapped_lo = fixed_kv_gran ? (old.offset / gran) * gran : old.offset;
        const size_t mapped_hi =
            fixed_kv_gran ? std::min(rec.va_bytes, ((old.offset + old.bytes + gran - 1) / gran) * gran)
                          : (old.offset + old.bytes);
        auto save_span = [&](size_t lo, size_t hi) {
          const size_t clamped_lo = std::max(lo, mapped_lo);
          const size_t clamped_hi = std::min(hi, mapped_hi);
          if (clamped_hi <= clamped_lo) return;
          const size_t len = clamped_hi - clamped_lo;
          if (!table_.device_range_resident_or_bound(old.object, clamped_lo, len)) return;
          if (table_.get(old.object).has_host_backing() && !table_.get(old.object).external_host &&
              table_.get(old.object).host_tier != target_tier) {
            table_.retier_host_backing(old.object, target_tier, &load_vmm_stats_);
          }
          table_.ensure_host_backing_range(old.object, clamped_lo, len, target_tier, &load_vmm_stats_);
          ensure_transition_streams();
          const auto& drec = table_.get(old.object);
          if (drec.host_tier == HostTier::pageable && !d2h_bounce) {
            d2h_bounce = transfer_engine_.acquire_d2h_cached_bounce(size_t(16) << 20, &d2h_bounce_cap,
                                                                    dev_pool_.granule(),
                                                                    [this] { trim_host_pool_reclaiming(0); });
          }
          const bool synced =
              copy_d2h_host_aware(drec.host_ptr() + clamped_lo, drec.host_tier,
                                  table_.current_device_ptr(old.object, clamped_lo, len), len, d2h_stream_,
                                  d2h_bounce, d2h_bounce_cap);
          if (!synced) any_d2h_async = true;
          table_.add_host_valid_range(old.object, clamped_lo, len);
        };
        if (save_whole) {
          save_span(mapped_lo, mapped_hi);
        } else {
          for (const auto& [lo, hi] : it->second) save_span(lo, hi);
        }
        runtime_populated_.erase(old.object);
      }
      // Also preserve any retiring tail granules of a persistent KV/recurrent object that stays partially resident.
      if (preserve_resident_kv) {
        for (const auto& sp : to_retire) {
          if (next_res_tids.count(sp.object) == 0 || sp.bytes == 0) continue;
          const ObjectRecord& rec = table_.get(sp.object);
          if (!rec.persistent || (rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::recurrent_state))
            continue;
          if (!table_.device_range_resident_or_bound(sp.object, sp.offset, sp.bytes)) continue;
          const HostTier target_tier =
              rec.planned_host_pageable == 1 ? HostTier::pageable
                                             : (rec.planned_host_pageable == 0
                                                    ? HostTier::pinned
                                                    : (rec.host_pageable ? HostTier::pageable : HostTier::pinned));
          if (rec.has_host_backing() && !rec.external_host && rec.host_tier != target_tier) {
            table_.retier_host_backing(sp.object, target_tier, &load_vmm_stats_);
          }
          table_.ensure_host_backing_range(sp.object, sp.offset, sp.bytes, target_tier, &load_vmm_stats_);
          ensure_transition_streams();
          const auto& drec = table_.get(sp.object);
          if (drec.host_tier == HostTier::pageable && !d2h_bounce) {
            d2h_bounce = transfer_engine_.acquire_d2h_cached_bounce(size_t(16) << 20, &d2h_bounce_cap,
                                                                    dev_pool_.granule(),
                                                                    [this] { trim_host_pool_reclaiming(0); });
          }
          const bool synced =
              copy_d2h_host_aware(drec.host_ptr() + sp.offset, drec.host_tier,
                                  table_.current_device_ptr(sp.object, sp.offset, sp.bytes), sp.bytes, d2h_stream_,
                                  d2h_bounce, d2h_bounce_cap);
          if (!synced) any_d2h_async = true;
          table_.add_host_valid_range(sp.object, sp.offset, sp.bytes);
        }
      }
      if (any_d2h_async && d2h_stream_) {
        CK(cudaStreamSynchronize(d2h_stream_));
      }
      last_load_diag_.retire_count = retired_from_residency.size();
      last_load_diag_.retire_d2h_ms = vmm::elapsed_ms(t_ret0);
    }

    std::vector<StepPiece> relocated_persistent;
    for (const auto& sp : next_resident) {
      const auto& rec = table_.get(sp.object);
      const bool single_copy_weight = is_weight_class(rec.kind) && !rec.has_host_copy() && !rec.external_host;
      if (!(rec.persistent && is_kv_or_state_kind(rec.kind)) && !single_copy_weight) continue;
      const auto pit = prev_pool_by_tid.find(sp.object);
      if (pit == prev_pool_by_tid.end()) continue;  // was fixed-VA (stays fixed-VA) or newly acquired
      const auto nit = next_pool_by_tid.find(sp.object);
      const bool same_slot = (nit != next_pool_by_tid.end() && nit->second.offset == pit->second.offset &&
                              nit->second.bytes >= pit->second.bytes);
      if (!same_slot && pit->second.bytes > 0) {
        const size_t move_len = std::min(sp.bytes, pit->second.bytes);
        if (can_use_arena_inplace && nit != next_pool_by_tid.end() && nit->second.bytes >= move_len &&
            table_.device_range_resident_or_bound(sp.object, 0, move_len)) {
          d2d_reloc.push_back(
              {sp.object, pit->second.offset, nit->second.offset, move_len, is_kv_or_state_kind(rec.kind)});
        } else {
          relocated_persistent.push_back({sp.object, 0, move_len, 0});
        }
      }
    }
    if (!relocated_persistent.empty()) {
      const auto t_rel0 = vmm::Clock::now();
      last_load_diag_.reloc_count += relocated_persistent.size();
      for (const auto& rp : relocated_persistent) last_load_diag_.reloc_bytes += rp.bytes;
      cudaStream_t reloc_st = nullptr;
      size_t reloc_bounce_cap = 0;
      uint8_t* reloc_bounce = nullptr;
      try {
        for (const auto& rp : relocated_persistent) {
          if (!table_.device_range_resident_or_bound(rp.object, 0, rp.bytes)) continue;
          const auto& pre_rec = table_.get(rp.object);
          if (is_weight_class(pre_rec.kind) && !pre_rec.has_host_backing() && !pre_rec.external_host) {
            // Save temporarily-relocating single-copy weights in PageablePool (never pinned) so a nearly-full
            // pinned host_pool_ (e.g. 6-12 GiB Strata KV) never OOMs during pool slot shifts.
            table_.ensure_host_backing_range(rp.object, 0, rp.bytes, HostTier::pageable, &load_vmm_stats_);
          } else {
            table_.ensure_host_backing_range(rp.object, 0, rp.bytes, &load_vmm_stats_);
          }
          if (!reloc_st) CK(cudaStreamCreateWithFlags(&reloc_st, cudaStreamNonBlocking));
          const auto& rrec = table_.get(rp.object);
          if (rrec.host_tier == HostTier::pageable && !reloc_bounce) {
            reloc_bounce = transfer_engine_.acquire_d2h_cached_bounce(
                size_t(16) << 20, &reloc_bounce_cap, dev_pool_.granule(), [this] { trim_host_pool_reclaiming(0); });
          }
          copy_d2h_host_aware(rrec.host_ptr(), rrec.host_tier, table_.current_device_ptr(rp.object, 0, rp.bytes),
                              rp.bytes, reloc_st, reloc_bounce, reloc_bounce_cap);
          table_.add_host_valid_range(rp.object, 0, rp.bytes);
        }
        if (reloc_st) {
          CK(cudaStreamSynchronize(reloc_st));
          CK(cudaStreamDestroy(reloc_st));
        }
        last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_rel0);
      } catch (...) {
        if (reloc_st) (void)cudaStreamDestroy(reloc_st);
        throw;
      }
    }

    const bool run_inplace_pool_ops = can_use_arena_inplace && (!d2d_reloc.empty() || !wave_evict.empty());
    if (!run_inplace_pool_ops) wave_promote.clear();

    std::vector<StepPiece> retired_before;
    std::vector<PendingShrink> shrunk_before;
    std::vector<StepPiece> rollback_acquired;
    size_t arena_mapped_floor = prev_arena_mapped;  // the least the arena kept mapped since this plan began
    try {
      for (const auto& old : to_retire) {
        table_.release_device_range(old.object, old.offset, old.bytes, &load_vmm_stats_);
        runtime_populated_.erase(old.object);
        retired_before.push_back(old);
      }
      for (const auto& shrink : to_shrink) {
        table_.release_device_range(shrink.object, shrink.offset, shrink.bytes, &load_vmm_stats_);
        runtime_populated_.erase(shrink.object);
        shrunk_before.push_back(shrink);
      }
      table_.clear_all_resident_pool_bindings();
      if (!next_shared_pool_enabled && plan->phase == 1u && needed_arena_bytes == 0 && prev_arena_mapped > 0) {
        table_.unmap_stream_arena_tail(0, &load_vmm_stats_);
        arena_mapped_floor = std::min(arena_mapped_floor, table_.stream_arena_mapped_bytes());
      } else if (simulate_pools && arena_mapped_target > prev_arena_mapped) {
        const uintptr_t va_before_grow = uintptr_t(table_.stream_arena_ptr());
        table_.ensure_stream_arena(arena_mapped_target, &load_vmm_stats_);
        // A grow past the reserved VA moves the arena to a new VA with every mapped granule in its place: a slot that
        // stays where it was and holds a weight's only copy is still valid there.
        rebase_single_copy_pool_validity(va_before_grow, prev_arena_mapped);
      } else if (simulate_pools && arena_mapped_target < prev_arena_mapped && !run_inplace_pool_ops) {
        table_.unmap_stream_arena_tail(arena_mapped_target, &load_vmm_stats_);
        arena_mapped_floor = std::min(arena_mapped_floor, table_.stream_arena_mapped_bytes());
      }
      for (const auto& acq : to_acquire) {
        table_.acquire_device_range(acq.object, acq.offset, acq.bytes, &load_vmm_stats_);
        rollback_acquired.push_back(acq);
      }

      // All device allocations succeeded (commit point): execute in-VRAM D2D pool relocations (~800 GB/s) and
      // zero-VMM batched full-duplex wave swaps before binding final pool slots or shrinking the arena tail.
      if (run_inplace_pool_ops) {
        struct HostReuseGuard {
          ObjectTable& tbl;
          VmmStats* stats;
          HostReuseGuard(ObjectTable& t, VmmStats* s) : tbl(t), stats(s) { tbl.begin_host_arena_reuse(); }
          ~HostReuseGuard() { tbl.end_host_arena_reuse(stats); }
        };
        const auto t_wave0 = vmm::Clock::now();
        ensure_transition_streams();
        uint8_t* const arena_base = table_.stream_arena_ptr();
        const size_t arena_mapped = table_.stream_arena_mapped_bytes();
        HostReuseGuard reuse_guard(table_, &load_vmm_stats_);

        auto ranges_overlap = [](size_t a0, size_t alen, size_t b0, size_t blen) noexcept {
          return a0 < b0 + blen && b0 < a0 + alen;
        };
        struct SrcSpan {
          size_t lo = 0;
          size_t hi = 0;
          int tid = -1;
          bool removed = false;
        };
        std::vector<SrcSpan> active_src;
        std::unordered_map<int, size_t> src_idx_by_tid;
        auto rebuild_active_src = [&]() {
          active_src.clear();
          active_src.reserve(wave_evict.size() + d2d_reloc.size());
          for (const auto& ev : wave_evict) active_src.push_back({ev.old_off, ev.old_off + ev.bytes, -1, false});
          for (const auto& d : d2d_reloc) active_src.push_back({d.old_off, d.old_off + d.bytes, d.tid, false});
          std::sort(active_src.begin(), active_src.end(),
                    [](const SrcSpan& a, const SrcSpan& b) { return a.lo < b.lo; });
          src_idx_by_tid.clear();
          src_idx_by_tid.reserve(d2d_reloc.size());
          for (size_t i = 0; i < active_src.size(); ++i) {
            if (active_src[i].tid >= 0) src_idx_by_tid[active_src[i].tid] = i;
          }
        };
        auto dst_blocked_fast = [&](size_t off, size_t len, int ignore_tid = -1) noexcept -> bool {
          const size_t end = off + len;
          auto it = std::upper_bound(active_src.begin(), active_src.end(), off,
                                     [](size_t val, const SrcSpan& s) { return val < s.hi; });
          for (; it != active_src.end() && it->lo < end; ++it) {
            if (!it->removed && !(ignore_tid >= 0 && it->tid == ignore_tid)) return true;
          }
          return false;
        };
        // Stationary live arena slots that in-VRAM scratch staging must never overwrite.
        std::vector<std::pair<size_t, size_t>> stationary_live;
        stationary_live.reserve(next_pool_slots.size());
        {
          const uintptr_t cur_va = uintptr_t(arena_base);
          for (const auto& slot : next_pool_slots) {
            const auto pit = prev_pool_by_tid.find(slot.tid);
            const bool same_prev =
                (pit != prev_pool_by_tid.end() && pit->second.offset == slot.offset && pit->second.bytes == slot.bytes);
            bool valid_prev = false;
            if (!same_prev && cur_va == pool_valid_va_base_) {
              const auto vit = pool_valid_contents_.find(slot.tid);
              valid_prev =
                  (vit != pool_valid_contents_.end() && vit->second.offset == slot.offset && vit->second.bytes == slot.bytes);
            }
            if (same_prev || valid_prev) {
              stationary_live.push_back({slot.offset, slot.offset + slot.bytes});
            }
          }
        }
        auto build_free_gaps = [&]() -> std::vector<std::pair<size_t, size_t>> {
          std::vector<std::pair<size_t, size_t>> busy = stationary_live;
          busy.reserve(stationary_live.size() + inplace_valid_pool_slots.size() + wave_evict.size() + d2d_reloc.size());
          for (const auto& s : inplace_valid_pool_slots) busy.push_back({s.offset, s.offset + s.bytes});
          for (const auto& ev : wave_evict) busy.push_back({ev.old_off, ev.old_off + ev.bytes});
          for (const auto& d : d2d_reloc) busy.push_back({d.old_off, d.old_off + d.bytes});
          std::sort(busy.begin(), busy.end());
          std::vector<std::pair<size_t, size_t>> free_gaps;
          size_t cur = 0;
          for (const auto& [lo, hi] : busy) {
            const size_t alo = (cur + 255u) & ~size_t(255u);
            if (lo > alo) free_gaps.push_back({alo, lo});
            if (hi > cur) cur = hi;
          }
          const size_t tail_lo = (cur + 255u) & ~size_t(255u);
          if (arena_mapped > tail_lo) free_gaps.push_back({tail_lo, arena_mapped});
          return free_gaps;
        };

        struct StagedD2d {
          PoolD2dReloc item;
          bool in_wave_bounce = false;
          std::vector<uint8_t> buf;
        };
        std::vector<StagedD2d> staged_d2d;
        bool bounce_in_use = false;
        size_t wave_bounce_cap = 0;
        uint8_t* wave_bounce = nullptr;
        constexpr size_t kWaveBytes = size_t(32) << 20;
        constexpr size_t kMinSelfOverlapChunk = size_t(64) << 10;
        bool h2d_d2d_pending = false;

        if (!d2d_reloc.empty()) {
          last_load_diag_.reloc_count += d2d_reloc.size();
          for (const auto& d : d2d_reloc) last_load_diag_.reloc_bytes += d.bytes;
        }

        while (!d2d_reloc.empty() || !wave_evict.empty() || !wave_promote.empty() || !staged_d2d.empty()) {
          // 1. Drain all currently unblocked in-VRAM D2D relocations & staged cycle-breakers on FIFO h2d_stream_.
          //    Alternating forward/backward scans + O(log N) disjoint interval checks drain cascading shift chains
          //    in 1-2 passes without O(N^2) scans or per-wave cudaStreamSynchronize stalls.
          rebuild_active_src();
          bool d2d_progressed = true;
          int scan_dir = 0;
          while (d2d_progressed) {
            d2d_progressed = false;
            std::vector<PoolD2dReloc> ready_d2d;
            if (!d2d_reloc.empty()) {
              std::vector<uint8_t> taken(d2d_reloc.size(), 0);
              const size_t n_rel = d2d_reloc.size();
              for (size_t step = 0; step < n_rel; ++step) {
                const size_t i = (scan_dir & 1) ? (n_rel - 1u - step) : step;
                const PoolD2dReloc& cand = d2d_reloc[i];
                if (!dst_blocked_fast(cand.new_off, cand.bytes, cand.tid)) {
                  const bool self_ov = ranges_overlap(cand.new_off, cand.bytes, cand.old_off, cand.bytes);
                  const size_t delta =
                      cand.new_off < cand.old_off ? (cand.old_off - cand.new_off) : (cand.new_off - cand.old_off);
                  if (!self_ov || delta >= kMinSelfOverlapChunk) {
                    ready_d2d.push_back(cand);
                    taken[i] = 1;
                    const auto sit = src_idx_by_tid.find(cand.tid);
                    if (sit != src_idx_by_tid.end()) active_src[sit->second].removed = true;
                  }
                }
              }
              if (!ready_d2d.empty()) {
                size_t w = 0;
                for (size_t i = 0; i < n_rel; ++i) {
                  if (!taken[i]) {
                    if (w != i) d2d_reloc[w] = d2d_reloc[i];
                    ++w;
                  }
                }
                d2d_reloc.resize(w);
              }
              ++scan_dir;
            }
            if (!ready_d2d.empty()) {
              const auto t_d0 = vmm::Clock::now();
              for (const auto& d : ready_d2d) {
                if (!ranges_overlap(d.new_off, d.bytes, d.old_off, d.bytes)) {
                  CK(cudaMemcpyAsync(arena_base + d.new_off, arena_base + d.old_off, d.bytes, cudaMemcpyDeviceToDevice,
                                     h2d_stream_));
                } else if (d.new_off < d.old_off) {
                  const size_t delta = d.old_off - d.new_off;
                  for (size_t off = 0; off < d.bytes; off += delta) {
                    const size_t chunk = std::min(delta, d.bytes - off);
                    CK(cudaMemcpyAsync(arena_base + d.new_off + off, arena_base + d.old_off + off, chunk,
                                       cudaMemcpyDeviceToDevice, h2d_stream_));
                  }
                } else {
                  const size_t delta = d.new_off - d.old_off;
                  for (size_t rem = d.bytes; rem > 0;) {
                    const size_t chunk = std::min(delta, rem);
                    rem -= chunk;
                    CK(cudaMemcpyAsync(arena_base + d.new_off + rem, arena_base + d.old_off + rem, chunk,
                                       cudaMemcpyDeviceToDevice, h2d_stream_));
                  }
                }
              }
              h2d_d2d_pending = true;
              last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_d0);
              for (const auto& d : ready_d2d) {
                if (d.is_kv) table_.clear_host_valid(d.tid);
                inplace_valid_pool_slots.push_back({d.tid, d.new_off, d.bytes});
              }
              d2d_progressed = true;
            }
            for (size_t i = 0; i < staged_d2d.size();) {
              if (!dst_blocked_fast(staged_d2d[i].item.new_off, staged_d2d[i].item.bytes)) {
                const auto t_d0 = vmm::Clock::now();
                const auto& d = staged_d2d[i].item;
                if (staged_d2d[i].in_wave_bounce) {
                  CK(cudaMemcpyAsync(arena_base + d.new_off, wave_bounce, d.bytes, cudaMemcpyHostToDevice,
                                     h2d_stream_));
                  h2d_d2d_pending = true;
                  bounce_in_use = false;
                } else {
                  if (h2d_d2d_pending) {
                    CK(cudaStreamSynchronize(h2d_stream_));
                    h2d_d2d_pending = false;
                  }
                  if (!wave_bounce) {
                    wave_bounce = transfer_engine_.acquire_d2h_cached_bounce(
                        size_t(16) << 20, &wave_bounce_cap, dev_pool_.granule(),
                        [this] { trim_host_pool_reclaiming(0); });
                  }
                  const size_t b_off = bounce_in_use ? (wave_bounce_cap / 2u) : 0u;
                  const size_t b_cap = wave_bounce_cap - b_off;
                  const bool synced = copy_h2d_host_aware(arena_base + d.new_off, staged_d2d[i].buf.data(),
                                                          HostTier::pageable, d.bytes, h2d_stream_,
                                                          wave_bounce + b_off, b_cap);
                  if (!synced) CK(cudaStreamSynchronize(h2d_stream_));
                  h2d_d2d_pending = false;
                }
                last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_d0);
                if (d.is_kv) table_.clear_host_valid(d.tid);
                inplace_valid_pool_slots.push_back({d.tid, d.new_off, d.bytes});
                staged_d2d.erase(staged_d2d.begin() + ptrdiff_t(i));
                d2d_progressed = true;
              } else {
                ++i;
              }
            }
          }

          // 2. Select pinned promotes disjoint from all remaining evict/reloc sources. Cap to kWaveBytes only while
          //    evicts or D2D relocations are still pending (so freed host handles recycle in small waves); once only
          //    promotes remain, stream the entire remaining batch in one async DMA pass without per-32 MiB sync stalls.
          std::vector<PoolWavePromote> cur_promotes;
          size_t promote_bytes = 0;
          if (!wave_promote.empty()) {
            const size_t promote_limit =
                (wave_evict.empty() && d2d_reloc.empty() && staged_d2d.empty()) ? std::numeric_limits<size_t>::max()
                                                                                : kWaveBytes;
            std::vector<uint8_t> taken(wave_promote.size(), 0);
            for (size_t i = 0; i < wave_promote.size() && promote_bytes < promote_limit; ++i) {
              if (!dst_blocked_fast(wave_promote[i].new_off, wave_promote[i].bytes)) {
                promote_bytes += wave_promote[i].bytes;
                cur_promotes.push_back(wave_promote[i]);
                taken[i] = 1;
              }
            }
            if (!cur_promotes.empty()) {
              size_t w = 0;
              for (size_t i = 0; i < wave_promote.size(); ++i) {
                if (!taken[i]) {
                  if (w != i) wave_promote[w] = wave_promote[i];
                  ++w;
                }
              }
              wave_promote.resize(w);
            }
          }

          // 3. Select up to kWaveBytes of evicts, prioritizing those blocking a pending promote or D2D reloc.
          std::vector<PoolWaveEvict> cur_evicts;
          size_t evict_bytes = 0;
          if (!wave_evict.empty()) {
            std::vector<std::pair<size_t, size_t>> pending_dsts;
            pending_dsts.reserve(wave_promote.size() + d2d_reloc.size());
            for (const auto& pr : wave_promote) pending_dsts.push_back({pr.new_off, pr.new_off + pr.bytes});
            for (const auto& d : d2d_reloc) pending_dsts.push_back({d.new_off, d.new_off + d.bytes});
            std::sort(pending_dsts.begin(), pending_dsts.end());
            auto overlaps_pending_dst = [&](const PoolWaveEvict& ev) noexcept -> bool {
              const size_t end = ev.old_off + ev.bytes;
              auto it = std::upper_bound(pending_dsts.begin(), pending_dsts.end(), ev.old_off,
                                         [](size_t val, const std::pair<size_t, size_t>& r) { return val < r.second; });
              return it != pending_dsts.end() && it->first < end;
            };
            std::vector<uint8_t> taken(wave_evict.size(), 0);
            for (int pass = 0; pass < 2 && evict_bytes < kWaveBytes; ++pass) {
              for (size_t i = 0; i < wave_evict.size() && evict_bytes < kWaveBytes; ++i) {
                if (taken[i]) continue;
                if (pass == 0 && !overlaps_pending_dst(wave_evict[i])) continue;
                if (!cur_evicts.empty() && evict_bytes + wave_evict[i].bytes > kWaveBytes) continue;
                evict_bytes += wave_evict[i].bytes;
                cur_evicts.push_back(wave_evict[i]);
                taken[i] = 1;
              }
            }
            if (!cur_evicts.empty()) {
              size_t w = 0;
              for (size_t i = 0; i < wave_evict.size(); ++i) {
                if (!taken[i]) {
                  if (w != i) wave_evict[w] = wave_evict[i];
                  ++w;
                }
              }
              wave_evict.resize(w);
            }
          }

          // 4. Launch full-duplex concurrent D2H (cur_evicts) + H2D (cur_promotes), reusing freed pinned spans!
          if (!cur_evicts.empty() || !cur_promotes.empty()) {
            bool any_d2h = false;
            for (const auto& ev : cur_evicts) {
              HostTier dst_tier = HostTier::pinned;
              const auto& erec = table_.get(ev.tid);
              const bool may_spill_wave = !is_streamed_pinned_retire(ev.tid, erec) || has_stepc_pinned_release;
              const size_t wave_host_cap = std::min(host_pool_.cap_bytes(), live_pinned_ceiling);
              const size_t wave_free_backed = table_.pinned_arena_free_backed_bytes();
              const size_t wave_net = ev.bytes > wave_free_backed ? (ev.bytes - wave_free_backed) : 0;
              if (may_spill_wave && wave_host_cap < std::numeric_limits<size_t>::max() &&
                  active_host_lent_bytes() + vmm::round_up(wave_net, gran) > wave_host_cap) {
                dst_tier = HostTier::pageable;
              }
              table_.ensure_host_backing_range(ev.tid, 0, ev.bytes, dst_tier, &load_vmm_stats_);
              const auto& drec = table_.get(ev.tid);
              if (drec.host_tier == HostTier::pageable) {
                if (!wave_bounce) {
                  wave_bounce = transfer_engine_.acquire_d2h_cached_bounce(
                      size_t(16) << 20, &wave_bounce_cap, dev_pool_.granule(),
                      [this] { trim_host_pool_reclaiming(0); });
                }
                const bool synced = copy_d2h_host_aware(drec.host_ptr(), HostTier::pageable, arena_base + ev.old_off,
                                                        ev.bytes, d2h_stream_, wave_bounce, wave_bounce_cap);
                if (!synced) any_d2h = true;
              } else {
                CK(cudaMemcpyAsync(drec.host_ptr(), arena_base + ev.old_off, ev.bytes, cudaMemcpyDeviceToHost,
                                   d2h_stream_));
                any_d2h = true;
              }
            }
            for (const auto& pr : cur_promotes) {
              const auto& prec = table_.get(pr.tid);
              CK(cudaMemcpyAsync(arena_base + pr.new_off, prec.host_ptr(), pr.bytes, cudaMemcpyHostToDevice,
                                 h2d_stream_));
            }
            if (any_d2h) CK(cudaStreamSynchronize(d2h_stream_));
            if (!cur_promotes.empty()) {
              CK(cudaStreamSynchronize(h2d_stream_));
              h2d_d2d_pending = false;
            }
            for (const auto& ev : cur_evicts) {
              table_.add_host_valid_range(ev.tid, 0, ev.bytes);
              runtime_populated_.erase(ev.tid);
            }
            for (const auto& pr : cur_promotes) {
              inplace_valid_pool_slots.push_back({pr.tid, pr.new_off, pr.bytes});
              table_.release_host_backing(pr.tid, &load_vmm_stats_);
              ++last_load_diag_.stepc_count;
              last_load_diag_.stepc_bytes += pr.bytes;
            }
            continue;
          }

          // 5. Batch cycle / tiny self-overlap breaker once all evicts have drained: pack up to 32 unblocked
          //    tiny-self-overlap or cycle-breaking items into free arena gaps in one pass at 800 GB/s D2D before
          //    ever falling back to host staging.
          if (!d2d_reloc.empty()) {
            auto free_gaps = build_free_gaps();
            size_t batched_vram = 0;
            const auto t_d0 = vmm::Clock::now();
            for (int pass = 0; pass < 2 && batched_vram < 32u && !free_gaps.empty(); ++pass) {
              if (pass == 1 && batched_vram > 0) break;
              for (size_t i = 0; i < d2d_reloc.size() && batched_vram < 32u && !free_gaps.empty(); ++i) {
                PoolD2dReloc& d = d2d_reloc[i];
                if (d.scratch_used) continue;
                const bool blocked = dst_blocked_fast(d.new_off, d.bytes, d.tid);
                if (pass == 0 && blocked) continue;
                if (pass == 1 && batched_vram > 0) break;
                size_t pick_gap = free_gaps.size();
                for (size_t gi = 0; gi < free_gaps.size(); ++gi) {
                  const size_t glo = free_gaps[gi].first;
                  const size_t ghi = free_gaps[gi].second;
                  if (ghi - glo < d.bytes) continue;
                  if (ranges_overlap(glo, d.bytes, d.old_off, d.bytes) ||
                      ranges_overlap(glo, d.bytes, d.new_off, d.bytes)) {
                    continue;
                  }
                  pick_gap = gi;
                  break;
                }
                if (pick_gap == free_gaps.size()) continue;
                const size_t scratch_off = free_gaps[pick_gap].first;
                const size_t next_lo = (scratch_off + d.bytes + 255u) & ~size_t(255u);
                if (next_lo < free_gaps[pick_gap].second) free_gaps[pick_gap].first = next_lo;
                else free_gaps.erase(free_gaps.begin() + ptrdiff_t(pick_gap));
                CK(cudaMemcpyAsync(arena_base + scratch_off, arena_base + d.old_off, d.bytes, cudaMemcpyDeviceToDevice,
                                   h2d_stream_));
                h2d_d2d_pending = true;
                inplace_scratch_ranges.push_back({scratch_off, scratch_off + d.bytes});
                d.old_off = scratch_off;
                d.scratch_used = true;
                ++batched_vram;
              }
            }
            if (batched_vram > 0) {
              last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_d0);
              continue;
            }
            // Prefer an unblocked tiny-self-overlap item so it finishes in-place without stalling a chain; otherwise
            // pick the smallest cycle-breaker.
            size_t pick = d2d_reloc.size();
            for (size_t i = 0; i < d2d_reloc.size(); ++i) {
              if (!dst_blocked_fast(d2d_reloc[i].new_off, d2d_reloc[i].bytes, d2d_reloc[i].tid)) {
                if (pick == d2d_reloc.size() || d2d_reloc[i].bytes < d2d_reloc[pick].bytes) pick = i;
              }
            }
            const bool pick_unblocked = (pick < d2d_reloc.size());
            if (!pick_unblocked) {
              pick = 0;
              for (size_t i = 1; i < d2d_reloc.size(); ++i) {
                if (d2d_reloc[i].bytes < d2d_reloc[pick].bytes) pick = i;
              }
            }
            PoolD2dReloc d = d2d_reloc[pick];
            d2d_reloc.erase(d2d_reloc.begin() + ptrdiff_t(pick));
            const auto t_h0 = vmm::Clock::now();
            if (!wave_bounce) {
              wave_bounce = transfer_engine_.acquire_d2h_cached_bounce(
                  size_t(16) << 20, &wave_bounce_cap, dev_pool_.granule(), [this] { trim_host_pool_reclaiming(0); });
            }
            if (pick_unblocked && !bounce_in_use && d.bytes <= wave_bounce_cap) {
              // Fast async pinned self-overlap bounce on FIFO h2d_stream_: zero heap alloc, zero sync, immediately done.
              CK(cudaMemcpyAsync(wave_bounce, arena_base + d.old_off, d.bytes, cudaMemcpyDeviceToHost, h2d_stream_));
              CK(cudaMemcpyAsync(arena_base + d.new_off, wave_bounce, d.bytes, cudaMemcpyHostToDevice, h2d_stream_));
              h2d_d2d_pending = true;
              if (d.is_kv) table_.clear_host_valid(d.tid);
              inplace_valid_pool_slots.push_back({d.tid, d.new_off, d.bytes});
              last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_h0);
              continue;
            }
            if (!bounce_in_use && d.bytes <= (wave_bounce_cap / 2u)) {
              // Fast async pinned cycle-breaker in lower half of wave_bounce; upper half stays free for pageable bounce.
              CK(cudaMemcpyAsync(wave_bounce, arena_base + d.old_off, d.bytes, cudaMemcpyDeviceToHost, h2d_stream_));
              h2d_d2d_pending = true;
              bounce_in_use = true;
              StagedD2d stg;
              stg.item = d;
              stg.in_wave_bounce = true;
              last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_h0);
              staged_d2d.push_back(std::move(stg));
              continue;
            }
            if (h2d_d2d_pending) {
              CK(cudaStreamSynchronize(h2d_stream_));
              h2d_d2d_pending = false;
            }
            const size_t b_off = bounce_in_use ? (wave_bounce_cap / 2u) : 0u;
            const size_t b_cap = wave_bounce_cap - b_off;
            StagedD2d stg;
            stg.item = d;
            stg.buf.resize(d.bytes);
            const bool synced = copy_d2h_host_aware(stg.buf.data(), HostTier::pageable, arena_base + d.old_off,
                                                    d.bytes, d2h_stream_, wave_bounce + b_off, b_cap);
            if (!synced) CK(cudaStreamSynchronize(d2h_stream_));
            last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_h0);
            staged_d2d.push_back(std::move(stg));
            continue;
          }
          break;
        }
        if (h2d_d2d_pending) {
          const auto t_d0 = vmm::Clock::now();
          CK(cudaStreamSynchronize(h2d_stream_));
          last_load_diag_.reloc_d2h_ms += vmm::elapsed_ms(t_d0);
        }
        last_load_diag_.retire_d2h_ms += vmm::elapsed_ms(t_wave0);
        if (simulate_pools && arena_mapped_target < prev_arena_mapped) {
          table_.unmap_stream_arena_tail(arena_mapped_target, &load_vmm_stats_);
          arena_mapped_floor = std::min(arena_mapped_floor, table_.stream_arena_mapped_bytes());
        }
      }

      for (const auto& slot : next_pool_slots) {
        table_.bind_resident_pool_range(slot.tid, slot.offset, slot.bytes);
      }
      if (!relocated_persistent.empty()) {
        cudaStream_t restore_st = nullptr;
        try {
          for (const auto& rp : relocated_persistent) {
            if (!table_.device_range_resident_or_bound(rp.object, 0, rp.bytes)) continue;
            const auto& rrec = table_.get(rp.object);
            if (!rrec.has_host_backing()) continue;
            // Single-copy weights with release_host_on_move are restored once in Step C and release host right after.
            if (is_weight_class(rrec.kind) && rrec.release_host_on_move && !rrec.external_host) continue;
            if (!restore_st) CK(cudaStreamCreateWithFlags(&restore_st, cudaStreamNonBlocking));
            copy_h2d_host_aware(table_.current_device_ptr(rp.object, 0, rp.bytes), rrec.host_ptr(), rrec.host_tier,
                                rp.bytes, restore_st);
          }
          if (restore_st) {
            CK(cudaStreamSynchronize(restore_st));
            CK(cudaStreamDestroy(restore_st));
          }
          // VRAM is now authoritative for restored persistent KV/state objects: clear temporary relocation
          // host_valid ranges so a subsequent bind_paged_kv cannot overwrite live prefill/decode VRAM state.
          for (const auto& rp : relocated_persistent) {
            const auto& rrec = table_.get(rp.object);
            if (is_kv_or_state_kind(rrec.kind)) {
              table_.clear_host_valid(rp.object);
            }
          }
        } catch (...) {
          if (restore_st) (void)cudaStreamDestroy(restore_st);
          throw;
        }
      }
    } catch (...) {
      table_.clear_all_resident_pool_bindings();
      for (auto it = rollback_acquired.rbegin(); it != rollback_acquired.rend(); ++it) {
        try {
          table_.release_device_range(it->object, it->offset, it->bytes, nullptr);
          runtime_populated_.erase(it->object);
        } catch (...) {
        }
      }
      // Pages unmapped since this plan began come back as other memory: no slot past the floor holds what it held (a
      // weight whose only copy lived there was saved to host before; its slot's validity goes, so the next plan
      // copies it back from that host copy rather than trust the remapped bytes).
      drop_pool_validity_past(std::min(arena_mapped_floor, table_.stream_arena_mapped_bytes()));
      try {
        if (table_.stream_arena_mapped_bytes() > prev_arena_mapped) {
          table_.unmap_stream_arena_tail(prev_arena_mapped);
        } else if (table_.stream_arena_mapped_bytes() < prev_arena_mapped) {
          const uintptr_t va_before_regrow = uintptr_t(table_.stream_arena_ptr());
          const size_t mapped_before_regrow = table_.stream_arena_mapped_bytes();
          table_.ensure_stream_arena(prev_arena_mapped, nullptr);
          rebase_single_copy_pool_validity(va_before_regrow, mapped_before_regrow);
        }
      } catch (...) {
      }
      for (auto it = shrunk_before.rbegin(); it != shrunk_before.rend(); ++it) {
        try {
          table_.acquire_device_range(it->object, it->offset, it->bytes, nullptr);
        } catch (...) {
        }
      }
      for (auto it = retired_before.rbegin(); it != retired_before.rend(); ++it) {
        try {
          table_.acquire_device_range(it->object, it->offset, it->bytes, nullptr);
        } catch (...) {
        }
      }
      for (const auto& prev : prev_pool_bindings) {
        try {
          table_.bind_resident_pool_range(prev.tid, prev.offset, prev.bytes);
        } catch (...) {
        }
      }
      throw;
    }
  }

  // Commit translated plan.
  const uint32_t prev_plan_phase = plan_phase_;
  manifest_to_table_.swap(next_manifest_to_table);
  lists_ = std::move(next_lists);
  pull_ahead_ = pull_ahead;
  peak_bytes_ = plan->peak_bytes;
  if (simulate_pools) simulated_peak_dev_bytes_ = peak_dev_bytes;
  if (plan->phase == 2u || plan->phase == 0u) {
    reserved_host_pool_bytes_ = size_t(plan->host_peak_bytes);
  } else if (plan->host_peak_bytes > reserved_host_pool_bytes_) {
    reserved_host_pool_bytes_ = size_t(plan->host_peak_bytes);
  }
  plan_rows_ = plan->rows;
  plan_sub_rows_ = plan->sub_rows;
  plan_order_ = plan->order;
  plan_phase_ = plan->phase;
  workspace_in_arena_ =
      (!is_load_va_phase && ws_active && saw_ws_in_arena && !saw_ws_outside_arena && workspace_id_ >= 0 &&
       needed_arena_bytes > 0);
  has_plan_ = true;
  active_session_ = plan->session_id;
  if (!keep_resident_holds) {
    std::unordered_map<int, size_t> prev_fixed_draft_bytes;
    for (const auto& sp : fixed_resident_holds_) {
      if (sp.object >= 0 && table_.get(sp.object).kind == ObjectClass::kv_draft) {
        prev_fixed_draft_bytes[sp.object] += sp.bytes;
      }
    }
    const auto prev_host_read_tids = std::move(host_read_tids_);
    host_read_tids_ = std::move(next_host_read_tids);

    resident_holds_ = std::move(planned_resident_holds);
    rebuild_resident_bytes_index();
    fixed_resident_holds_ = std::move(planned_fixed_holds);
    shared_phase_pool_enabled_ = next_shared_pool_enabled;
    decode_pool_layout_ = std::move(next_decode_layout);
    decode_pool_end_bytes_ = next_decode_pool_end;
    prefill_pool_end_bytes_ = next_prefill_pool_end;
    if (plan->phase == 0u) prefill_arena_end_bytes_ = needed_arena_bytes;

    const uintptr_t cur_va = uintptr_t(table_.stream_arena_ptr());
    if (cur_va != pool_valid_va_base_) {
      clear_pool_valid_contents();
      pool_valid_va_base_ = cur_va;
    }
    // A tail this plan unmapped took its bytes with it: a slot there is no longer valid (Step C and the binding would
    // otherwise trust it and drop the host copy a retired single_copy weight was just saved to).
    drop_pool_validity_past(table_.stream_arena_mapped_bytes());
    if (plan->phase == 0u) {
      // Prefill streaming arena clobbers [0, needed_arena_bytes), and any resident pool slot in next_pool_slots
      // clobbers only OTHER objects whose previous pool span overlaps that slot. Any object staying at its exact
      // same (offset, bytes) in next_pool_slots (e.g., high-zone or stay-at-decode-layout reuse) survives untouched.
      for (auto it = pool_valid_contents_.begin(); it != pool_valid_contents_.end();) {
        const size_t lo = it->second.offset;
        const size_t hi = lo + it->second.bytes;
        bool clobbered = (lo < needed_arena_bytes);
        if (!clobbered) {
          for (const PoolSlot& slot : next_pool_slots) {
            const size_t slo = slot.offset;
            const size_t shi = slo + slot.bytes;
            if (hi <= slo || lo >= shi) continue;
            if (slot.tid != it->first || slo != lo || slot.bytes != it->second.bytes) {
              clobbered = true;
              break;
            }
          }
        }
        if (clobbered) {
          const auto sit = pool_valid_spans_.find(lo);
          if (sit != pool_valid_spans_.end() && sit->second.tid == it->first) pool_valid_spans_.erase(sit);
          it = pool_valid_contents_.erase(it);
        } else {
          ++it;
        }
      }
    } else if (plan->phase == 1u) {
      // Keep only decode pool entries whose (offset, bytes) still match decode_pool_layout_.
      for (auto it = pool_valid_contents_.begin(); it != pool_valid_contents_.end();) {
        const auto dit = decode_pool_layout_.find(it->first);
        if (dit == decode_pool_layout_.end() || dit->second.offset != it->second.offset ||
            dit->second.bytes != it->second.bytes) {
          const auto sit = pool_valid_spans_.find(it->second.offset);
          if (sit != pool_valid_spans_.end() && sit->second.tid == it->first) pool_valid_spans_.erase(sit);
          it = pool_valid_contents_.erase(it);
        } else {
          ++it;
        }
      }
    }
    if (!inplace_scratch_ranges.empty()) {
      for (auto it = pool_valid_contents_.begin(); it != pool_valid_contents_.end();) {
        const size_t lo = it->second.offset;
        const size_t hi = lo + it->second.bytes;
        bool clobbered = false;
        for (const auto& [slo, shi] : inplace_scratch_ranges) {
          if (lo < shi && slo < hi) {
            clobbered = true;
            break;
          }
        }
        if (clobbered) {
          const auto sit = pool_valid_spans_.find(lo);
          if (sit != pool_valid_spans_.end() && sit->second.tid == it->first) pool_valid_spans_.erase(sit);
          it = pool_valid_contents_.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (const auto& slot : inplace_valid_pool_slots) {
      mark_pool_contents_valid(slot.tid, slot.offset, slot.bytes);
    }

    // Bump kv_draft_epoch_ for any ObjectClass::kv_draft whose backing changed, was clobbered, or went inactive
    // so sync_paged_kv_pointers lazily rematerializes stale/clobbered Strata buffers on next activation.
    std::unordered_map<int, size_t> cur_fixed_draft_bytes;
    for (const auto& sp : fixed_resident_holds_) {
      if (sp.object >= 0 && table_.get(sp.object).kind == ObjectClass::kv_draft) {
        cur_fixed_draft_bytes[sp.object] += sp.bytes;
      }
    }
    for (size_t i = 0; i < table_.size(); ++i) {
      const int tid = int(i);
      const auto& rec = table_.get(tid);
      if (rec.kind != ObjectClass::kv_draft) continue;
      const bool kept_fixed =
          cur_fixed_draft_bytes.count(tid) != 0 && prev_fixed_draft_bytes.count(tid) != 0 &&
          retired_fixed_tids.count(tid) == 0 && cur_fixed_draft_bytes[tid] >= prev_fixed_draft_bytes[tid];
      const bool kept_pool = rec.is_pool_resident() && pool_valid_contents_.count(tid) != 0;
      const bool kept_host = host_read_tids_.count(tid) != 0 && prev_host_read_tids.count(tid) != 0;
      if (!kept_fixed && !kept_pool && !kept_host) {
        kv_draft_epoch_[tid] = next_kv_draft_epoch_++;
      }
    }
  }
  if (plan->phase == 1u) {
    decode_resident_specs_ = resident_holds_;
    decode_resident_tids_.clear();
    last_decode_resident_holds_.clear();
    for (const auto& p : resident_holds_) {
      if (p.object < 0 || p.bytes == 0) continue;
      decode_resident_tids_.insert(p.object);
      if (is_weight_class(table_.get(p.object).kind)) {
        last_decode_resident_holds_.push_back(p);
      }
    }
  }

  // Prewarm to the simulated peaks (phase 4a already refused any peak over a pool cap, so this never silently
  // under-caps). When Class 5 (row_result) is active OR the shared phase pool manages workspace on a linear-residual
  // model (no unmigrated banked row buffers outside PagedRuntime), keep decode's created device granules warm in
  // dev_pool_ across prefill (phase 0) instead of releasing handles before prefill and cuMemCreate-ing them right back.
  const bool rows_paged = (active_classes_mask_ & object_class_bit(ObjectClass::row_result)) != 0u;
  const bool keep_warm_in_prefill = rows_paged || (ws_active && next_shared_pool_enabled);
  if (simulate_pools) {
    if (peak_dev_bytes > dev_pool_.created_bytes()) {
      dev_pool_.prewarm(peak_dev_bytes);
    } else if (dev_pool_.created_bytes() > peak_dev_bytes && (plan->phase != 0u || !keep_warm_in_prefill)) {
      const size_t lent = dev_pool_.lent_bytes();
      dev_pool_.trim(peak_dev_bytes > lent ? (peak_dev_bytes - lent) : 0);
    }
    const size_t host_cap = host_pool_.cap_bytes();
    const size_t host_pool_cap_after_stage =
        (host_cap < std::numeric_limits<size_t>::max() && host_cap > sim_stage_ring_bytes)
            ? (host_cap - sim_stage_ring_bytes)
            : host_cap;
    // Keep the pinned host scratch arena mapped across phase 1 (decode) so warm prefill passes avoid ~900 WDDM
    // cuMemUnmap + cuMemMap + cuMemSetAccess calls per request; release only if phase 0 needs none or cap requires.
    if ((plan->phase == 0u &&
         (non_pers_host_peak == 0 ||
          (table_.host_scratch_arena_mapped_bytes() > 0 &&
           weight_pinned_bytes + pers_host_total + table_.host_scratch_arena_mapped_bytes() >
               host_pool_cap_after_stage))) ||
        (plan->phase == 1u && table_.host_scratch_arena_mapped_bytes() > 0 &&
         weight_pinned_bytes + pers_host_total + table_.host_scratch_arena_mapped_bytes() >
             host_pool_cap_after_stage)) {
      table_.release_host_scratch_arena(nullptr);
    }
    try {
      // Step C (single-copy seesaw phase 0 -> phase 1 & single-copy prefill): populate any incoming single-copy
      // resident weight objects that currently hold valid host backing and IMMEDIATELY release their host granules
      // BEFORE allocating the stage ring, pinned host_read KV caches (next_host_read_kv_tids), or host_scratch_arena_!
      // This reuses the exact same 2 MiB host_pool_ handles with zero old_union_new pinned spike.
      if (!keep_resident_holds) {
        const auto t_sc0 = vmm::Clock::now();
        std::vector<int> to_release_host;
        bool any_h2d_async = false;
        bool used_wc_ring = false;
        for (const auto& sp : resident_holds_) {
          const int tid = sp.object;
          if (tid < 0 || sp.bytes == 0) continue;
          const auto& rec = table_.get(tid);
          if (!is_weight_class(rec.kind) || !rec.release_host_on_move || !rec.has_host_backing() || rec.external_host) {
            continue;
          }
          const size_t len = rec.logical_bytes > 0 ? rec.logical_bytes : sp.bytes;
          if (len == 0 || !rec.host_range_valid(0, len)) continue;
          const bool already_valid =
              rec.is_pool_resident() ? is_pool_contents_valid(tid, len) : is_runtime_populated(tid, len);
          if (!already_valid) {
            if (!table_.device_range_resident_or_bound(tid, 0, len)) continue;
            ensure_transition_streams();
            uint8_t* dev_dst = table_.current_device_ptr(tid, 0, len);
            if (rec.host_tier == HostTier::pageable) {
              // 4 x 16 MiB Write-Combined pipelined ring + striped parallel memcpy (zero sync bubbles).
              transfer_engine_.copy_pageable_h2d(dev_dst, rec.host_ptr(), len, h2d_stream_, /*parallel=*/true);
              used_wc_ring = true;
              any_h2d_async = true;
            } else {
              CK(cudaMemcpyAsync(dev_dst, rec.host_ptr(), len, cudaMemcpyHostToDevice, h2d_stream_));
              any_h2d_async = true;
            }
            if (rec.is_pool_resident()) {
              mark_pool_contents_valid(tid, rec.resident_pool_offset, len);
            } else {
              mark_runtime_populated(tid, len);
            }
            ++last_load_diag_.stepc_count;
            last_load_diag_.stepc_bytes += len;
          }
          to_release_host.push_back(tid);
        }
        if (any_h2d_async && h2d_stream_) {
          CK(cudaStreamSynchronize(h2d_stream_));
          if (used_wc_ring) transfer_engine_.clear_wc_ring_pending();
        }
        last_load_diag_.stepc_h2d_ms = vmm::elapsed_ms(t_sc0);
        // Batch all single-copy host releases + pageable<->pinned retiers inside a single host-arena reuse window:
        // 1) pageable->pinned retiers reuse freed pinned granules with zero WDDM cuMemMap/cuMemSetAccess/cuMemUnmap;
        // 2) all remaining freed granules coalesce into 1..N contiguous cuMemUnmap calls instead of ~1,300 IOCTLs.
        {
          struct StepCHostReuseGuard {
            ObjectTable& tbl;
            VmmStats* stats;
            StepCHostReuseGuard(ObjectTable& t, VmmStats* s) : tbl(t), stats(s) { tbl.begin_host_arena_reuse(); }
            ~StepCHostReuseGuard() { tbl.end_host_arena_reuse(stats); }
          };
          StepCHostReuseGuard reuse_guard(table_, &load_vmm_stats_);
          for (int tid : to_release_host) {
            table_.release_host_backing(tid, &load_vmm_stats_);
          }
          // Also demote any non-resident weight explicitly placed in PageablePool (768K-1M decode) from PinnedPool
          // to PageablePool BEFORE allocating the stage ring or next_host_read_kv_tids so freed host_pool_ granules
          // are immediately reusable without peak pinned spikes, then promote any planned-pinned host_read weights
          // (including single-copy weights temporarily landed in PageablePool during Step A).
          const auto t_rt0 = vmm::Clock::now();
          std::unordered_set<int> cur_res_tids;
          cur_res_tids.reserve(resident_holds_.size());
          for (const auto& sp : resident_holds_) cur_res_tids.insert(sp.object);
          std::vector<int> demote_ids;
          for (size_t i = 0; i < table_.size(); ++i) {
            const int tid = int(i);
            if (cur_res_tids.count(tid) != 0) continue;
            const auto& rec = table_.get(tid);
            if (!is_weight_class(rec.kind) || rec.external_host) continue;
            if (rec.host_tier == HostTier::pinned && rec.planned_host_pageable == 1) {
              demote_ids.push_back(tid);
            }
          }
          auto batch_copy = [this](const ObjectTable::HostCopySpan* spans, size_t count) {
            std::vector<HostTransferEngine::CopySpan> tmp(count);
            for (size_t i = 0; i < count; ++i) tmp[i] = {spans[i].dst, spans[i].src, spans[i].bytes};
            transfer_engine_.parallel_memcpy_batch(tmp.data(), tmp.size());
          };
          if (!demote_ids.empty()) {
            table_.retier_host_backing_batch(demote_ids, HostTier::pageable, &load_vmm_stats_, batch_copy);
          }
          std::vector<int> promote_ids;
          std::unordered_set<int> seen_promote;
          const size_t hard_promote_cap = host_pool_.cap_bytes();
          const size_t eff_promote_cap = std::min(hard_promote_cap, live_pinned_ceiling);
          const size_t promote_base_lent = active_host_lent_bytes();
          const size_t promote_free_backed = table_.pinned_arena_free_backed_bytes();
          size_t promote_raw = 0;
          auto consider_promote = [&](int tid, bool required_streamed_pinned) {
            if (tid < 0 || !seen_promote.insert(tid).second) return;
            if (cur_res_tids.count(tid) != 0) return;
            const auto& rec = table_.get(tid);
            if (!is_weight_class(rec.kind) || rec.external_host) return;
            if (rec.host_tier == HostTier::pageable && rec.planned_host_pageable == 0) {
              const size_t aligned = vmm::round_up(rec.logical_bytes, size_t(256));
              const size_t next_raw = promote_raw + aligned;
              const size_t net_new = next_raw > promote_free_backed ? (next_raw - promote_free_backed) : 0;
              const size_t cap = required_streamed_pinned ? hard_promote_cap : eff_promote_cap;
              if (rec.kind == ObjectClass::expert_group && cap < std::numeric_limits<size_t>::max() &&
                  promote_base_lent + vmm::round_up(net_new, gran) > cap) {
                return;
              }
              promote_raw = next_raw;
              promote_ids.push_back(tid);
            }
          };
          // Restore any phase=0 streamed planned-pinned weights that Step A temporarily spilled to PageablePool
          // FIRST so their backing matches StepLists (no stage ops) before optional host_read promotions.
          if (plan->phase == 0u) {
            for (const auto& p : lists_.pull_before_first) {
              if (p.bytes > 0) consider_promote(p.object, /*required_streamed_pinned=*/true);
            }
            for (const auto& st : lists_.steps) {
              for (const auto& p : st.pull_for_next) {
                if (p.bytes > 0) consider_promote(p.object, /*required_streamed_pinned=*/true);
              }
            }
          }
          for (int tid : host_read_tids_) {
            consider_promote(tid, /*required_streamed_pinned=*/false);
          }
          if (!promote_ids.empty()) {
            table_.retier_host_backing_batch(promote_ids, HostTier::pinned, &load_vmm_stats_, batch_copy);
          }
          last_load_diag_.retier_ms += vmm::elapsed_ms(t_rt0);
        }
      }
      const size_t live_weight_pinned = table_.weight_pinned_host_bytes();
      const size_t desired_pool =
          std::max(live_weight_pinned + sim_host_peak, live_weight_pinned + pers_host_total + non_pers_host_peak);
      const size_t eff_host_cap = std::min(host_cap, live_pinned_ceiling);
      const size_t plan_pin_cap =
          (plan->host_peak_bytes > 0) ? size_t(plan->host_peak_bytes) : std::numeric_limits<size_t>::max();
      const size_t tight_pin_cap = std::min(eff_host_cap, plan_pin_cap);
      // Pre-allocate (or release if tight in decode) the contiguous pinned staging ring AFTER Step C has freed
      // single-copy resident weight granules and demoted pageable weights. Trim only the excess above
      // host_pool_cap_after_stage so pooled WDDM host handles stay warm for phase=1 (avoiding multi-second
      // cuMemCreate(HOST) churn), falling back to full trim(0) only if WDDM refuses contiguous cudaHostAlloc.
      if (plan->phase == 0u && sim_stage_ring_bytes > 0) {
        const size_t cur_ring = executor_.stage_ring_bytes();
        const bool ring_fits_cap =
            (tight_pin_cap == std::numeric_limits<size_t>::max()) || (desired_pool + cur_ring <= tight_pin_cap);
        const bool need_realloc_ring = (cur_ring < sim_stage_ring_bytes) || (cur_ring > sim_stage_ring_bytes && !ring_fits_cap);
        if (need_realloc_ring) {
          transfer_engine_.release_transient_bounces();
          executor_.release_stage_ring();
          const size_t created = host_pool_.created_bytes();
          const size_t lent = active_host_lent_bytes();
          const size_t unlent = created > lent ? (created - lent) : 0;
          const size_t trim_cap =
              (tight_pin_cap < std::numeric_limits<size_t>::max() && tight_pin_cap > sim_stage_ring_bytes)
                  ? std::min(host_pool_cap_after_stage, tight_pin_cap - sim_stage_ring_bytes)
                  : host_pool_cap_after_stage;
          if (trim_cap < std::numeric_limits<size_t>::max()) {
            if (created > trim_cap) {
              trim_host_pool_reclaiming(trim_cap > lent ? (trim_cap - lent) : 0, &load_vmm_stats_);
            }
          } else if (unlent > 0) {
            // When host_pool_ has no explicit cap (runtime), trim excess idle handles before contiguous cudaHostAlloc
            // (and down to desired_pool when large PageablePool weights are committed so total RAM avoids OS paging).
            const size_t keep_idle =
                (active_pageable_lent_bytes() > (size_t(8) << 30))
                    ? (desired_pool > lent ? (desired_pool - lent) : 0)
                    : (unlent > sim_stage_ring_bytes ? (unlent - sim_stage_ring_bytes) : 0);
            trim_host_pool_reclaiming(keep_idle, &load_vmm_stats_);
          }
        }
        const size_t ring_max =
            (tight_pin_cap < std::numeric_limits<size_t>::max())
                ? (tight_pin_cap > desired_pool ? std::max(sim_stage_ring_bytes, tight_pin_cap - desired_pool)
                                                : sim_stage_ring_bytes)
                : std::numeric_limits<size_t>::max();
        try {
          executor_.preallocate_stage_ring(lists_, ring_max);
        } catch (...) {
          (void)cudaGetLastError();
          trim_host_pool_reclaiming(0, &load_vmm_stats_);
          executor_.preallocate_stage_ring(lists_, sim_stage_ring_bytes);
        }
      } else if (executor_.stage_ring_bytes() > 0 &&
                 ((plan->phase == 1u &&
                   std::any_of(next_host_read_kv_tids.begin(), next_host_read_kv_tids.end(),
                               [&](int tid) { return table_.get(tid).planned_host_pageable != 1; })) ||
                  (tight_pin_cap < std::numeric_limits<size_t>::max() &&
                   desired_pool + executor_.stage_ring_bytes() > tight_pin_cap))) {
        executor_.release_stage_ring();
      }
      if (transfer_engine_.transient_bounce_bytes() > 0 && tight_pin_cap < std::numeric_limits<size_t>::max() &&
          desired_pool + executor_.stage_ring_bytes() + transfer_engine_.transient_bounce_bytes() > tight_pin_cap) {
        transfer_engine_.release_transient_bounces();
      }
      const size_t cur_outside_pin = executor_.stage_ring_bytes() + transfer_engine_.transient_bounce_bytes();
      const size_t tight_pool_cap =
          (tight_pin_cap < std::numeric_limits<size_t>::max())
              ? (tight_pin_cap > cur_outside_pin ? (tight_pin_cap - cur_outside_pin) : 0)
              : host_pool_cap_after_stage;
      const size_t prewarm_target = std::min(desired_pool, host_pool_cap_after_stage);
      if (prewarm_target > host_pool_.created_bytes()) {
        host_pool_.prewarm(prewarm_target, &load_vmm_stats_);
      } else if (tight_pool_cap < std::numeric_limits<size_t>::max() && host_pool_.created_bytes() > tight_pool_cap) {
        const size_t lent = active_host_lent_bytes();
        const size_t keep_idle = tight_pool_cap > lent ? (tight_pool_cap - lent) : 0;
        trim_host_pool_reclaiming(keep_idle, &load_vmm_stats_);
      } else if (plan->phase == 0u && active_pageable_lent_bytes() > (size_t(8) << 30)) {
        // When phase=0 streams large PageablePool weights (e.g. 768K-1M ctx), release excess idle pinned handles
        // left over from phase=1's host KV so total (Pinned + Pageable) stays in physical RAM without OS paging.
        const size_t lent = active_host_lent_bytes();
        const size_t keep_idle = prewarm_target > lent ? (prewarm_target - lent) : 0;
        if (host_pool_.created_bytes() > lent + keep_idle + (size_t(256) << 20)) {
          trim_host_pool_reclaiming(keep_idle, &load_vmm_stats_);
        }
      }
      // Ensure active host backing in the planned tier (Pinned for zero-copy PCIe or Pageable for SparseKvFetcher
      // tail-ring + bounce gather) for every Keep::host_read KV/draft/state object, committing only declared
      // active spans (ABI 115) instead of full kv_cap capacity.
      for (int tid : next_host_read_kv_tids) {
        const auto& rec = table_.get(tid);
        if (!rec.external_host && rec.logical_bytes > 0) {
          const HostTier dst_tier = (rec.planned_host_pageable == 1) ? HostTier::pageable : HostTier::pinned;
          const auto sit = active_spans_by_tid.find(tid);
          const bool has_sparse = (sit != active_spans_by_tid.end() && !sit->second.empty());
          try {
            if (has_sparse && !preserve_resident_kv && rec.has_host_backing()) {
              size_t want_gran = 0;
              for (const StepPiece& sp : sit->second) want_gran += vmm::round_up(sp.bytes, gran);
              if (rec.host_mapped_bytes > want_gran + gran) {
                table_.release_host_backing(tid, &load_vmm_stats_);
              }
            }
            if (table_.get(tid).host_tier != HostTier::none && table_.get(tid).host_tier != dst_tier) {
              table_.retier_host_backing(tid, dst_tier, &load_vmm_stats_);
            }
            if (has_sparse) {
              for (const StepPiece& sp : sit->second) {
                table_.ensure_host_backing_range(tid, sp.offset, sp.bytes, dst_tier, &load_vmm_stats_);
                if (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state) {
                  table_.add_host_valid_range(tid, sp.offset, sp.bytes);
                }
              }
            } else {
              table_.ensure_host_backing_range(tid, 0, rec.logical_bytes, dst_tier, &load_vmm_stats_);
              if (rec.kind == ObjectClass::kv_exact || rec.kind == ObjectClass::recurrent_state) {
                table_.add_host_valid_range(tid, 0, rec.logical_bytes);
              }
            }
          } catch (const std::exception& e) {
            throw std::runtime_error(std::string(e.what()) + " [host_read_kv=" + rec.name +
                                     " tier=" + (dst_tier == HostTier::pageable ? "pageable" : "pinned") +
                                     " n_kv_tids=" + std::to_string(next_host_read_kv_tids.size()) +
                                     " host_lent=" + std::to_string(host_pool_.lent_bytes() >> 20) + "MiB" +
                                     " host_created=" + std::to_string(host_pool_.created_bytes() >> 20) + "MiB" +
                                     " w_pin=" + std::to_string(table_.weight_pinned_host_bytes() >> 20) + "MiB" +
                                     " w_pg=" + std::to_string(table_.weight_pageable_host_bytes() >> 20) + "MiB]");
          }
        }
      }
      if (plan->phase == 0u) {
        const auto t_swb0 = vmm::Clock::now();
        for (const auto& [tid, max_end] : non_pers_max_wb) table_.set_host_scratch_hint(tid, max_end);
        // Pre-map the pinned host scratch arena once for non-persistent write-back objects (row_result) so per-step
        // write_back / release_host perform zero WDDM cuMemMap/cuMemSetAccess/cuMemUnmap calls during the pass.
        if (non_pers_host_peak > 0 && live_weight_pinned + pers_host_total < host_pool_cap_after_stage) {
          const size_t scratch_target =
              std::min(non_pers_host_peak, host_pool_cap_after_stage - (live_weight_pinned + pers_host_total));
          if (scratch_target > 0) table_.ensure_host_scratch_arena(scratch_target, nullptr);
        }
        // Pre-map only the exact persistent KV/ShortConv write-back ranges once at plan publish (zero host VMM in
        // end_step and zero wasted host RAM on unwritten KV gap between data and FP8 scale planes).
        for (const auto& [tid, ranges] : pers_wb_ranges) {
          const auto& prec = table_.get(tid);
          const HostTier wb_tier = (prec.planned_host_pageable == 1) ? HostTier::pageable : HostTier::pinned;
          for (const auto& [lo, hi] : ranges) {
            if (hi > lo) table_.ensure_host_backing_range(tid, lo, hi - lo, wb_tier, nullptr);
          }
        }
        last_load_diag_.scratch_wb_ms += vmm::elapsed_ms(t_swb0);
      }
    } catch (...) {
      // Release transient pinned allocations on failure so callers falling back to decode layout start clean.
      try {
        table_.release_host_scratch_arena(nullptr);
      } catch (...) {
      }
      try {
        executor_.release_stage_ring();
      } catch (...) {
      }
      try {
        trim_host_pool_reclaiming(0);
      } catch (...) {
      }
      throw;
    }
  }
  fill_live_host_pageable(plan);
}

void PagedRuntime::fill_live_host_pageable(const flyx_resource_plan* plan) const {
  if (!plan || !plan->out_object_host_pageable || !plan->objects || plan->n_objects == 0) return;
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& fo = plan->objects[i];
    const uint64_t key = fo.key ? fo.key : fallback_key(fo);
    const auto it = key_to_id_.find(key);
    if (it == key_to_id_.end()) {
      plan->out_object_host_pageable[i] = 2u;
      continue;
    }
    const ObjectRecord& rec = table_.get(it->second);
    if (!rec.has_host_backing()) {
      plan->out_object_host_pageable[i] = 2u;
    } else {
      const bool is_pg = rec.external_host ? rec.host_pageable : (rec.host_tier == HostTier::pageable);
      plan->out_object_host_pageable[i] = is_pg ? 1u : 0u;
    }
  }
}

void PagedRuntimeDeleter::operator()(PagedRuntime* p) const noexcept { delete p; }

}  // namespace flyx::cuda::paged
