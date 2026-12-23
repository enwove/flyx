// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/working_set.h"

#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "core/interfaces/resource_manifest.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace flyx::cuda::paged {

// Pin ObjectClass bit positions to core/interfaces/resource_manifest.h ObjectKind so active_classes_mask
// bitmasks passed across the ABI never drift silently if an enum gains a mid-list entry.
static_assert(int(ObjectClass::dense_weights) == int(interfaces::ObjectKind::dense_weights));
static_assert(int(ObjectClass::expert_group) == int(interfaces::ObjectKind::expert_group));
static_assert(int(ObjectClass::embed_weights) == int(interfaces::ObjectKind::embed_weights));
static_assert(int(ObjectClass::head_weights) == int(interfaces::ObjectKind::head_weights));
static_assert(int(ObjectClass::drafter_weights) == int(interfaces::ObjectKind::drafter_weights));
static_assert(int(ObjectClass::kv_exact) == int(interfaces::ObjectKind::kv_exact));
static_assert(int(ObjectClass::kv_draft) == int(interfaces::ObjectKind::kv_draft));
static_assert(int(ObjectClass::recurrent_state) == int(interfaces::ObjectKind::recurrent_state));
static_assert(int(ObjectClass::row_result) == int(interfaces::ObjectKind::row_result));
static_assert(int(ObjectClass::feature_tap) == int(interfaces::ObjectKind::feature_tap));
static_assert(int(ObjectClass::staging) == int(interfaces::ObjectKind::staging));
static_assert(int(ObjectClass::graph) == int(interfaces::ObjectKind::graph));
static_assert(int(ObjectClass::workspace) == 12);  // matches kWorkspaceClassBit in core/plan/stream_arena.h

namespace {

using Intervals = std::vector<std::pair<size_t, size_t>>;

void add_interval(Intervals& list, size_t begin, size_t end) {
  if (end <= begin) return;
  list.push_back({begin, end});
  std::sort(list.begin(), list.end());
  size_t out = 0;
  for (size_t i = 0; i < list.size(); ++i) {
    if (out > 0 && list[i].first <= list[out - 1].second) {
      list[out - 1].second = std::max(list[out - 1].second, list[i].second);
    } else {
      list[out++] = list[i];
    }
  }
  list.resize(out);
}

void subtract_interval(Intervals& list, size_t begin, size_t end) {
  if (end <= begin || list.empty()) return;
  Intervals next;
  next.reserve(list.size() + 1);
  for (const auto& iv : list) {
    if (iv.second <= begin || iv.first >= end) {
      next.push_back(iv);
    } else {
      if (iv.first < begin) next.push_back({iv.first, begin});
      if (iv.second > end) next.push_back({end, iv.second});
    }
  }
  list.swap(next);
}

bool contains_interval(const Intervals& list, size_t begin, size_t end) {
  if (end <= begin) return true;
  for (const auto& iv : list) {
    if (iv.first <= begin && iv.second >= end) return true;
    if (iv.first > begin) break;
  }
  return false;
}

bool overlaps_interval(const Intervals& list, size_t begin, size_t end) {
  if (end <= begin) return false;
  for (const auto& iv : list) {
    if (iv.first < end && iv.second > begin) return true;
    if (iv.first >= end) break;
  }
  return false;
}

void check_range(const ObjectRecord& rec, size_t offset, size_t bytes, const char* op) {
  if (offset > rec.va_bytes || bytes > rec.va_bytes - offset) {
    throw std::out_of_range(std::string("paged ObjectTable::") + op + ": range [" + std::to_string(offset) + ", " +
                            std::to_string(offset + bytes) + ") exceeds reserved VA (" + std::to_string(rec.va_bytes) +
                            ") for " + rec.name);
  }
}

// Unified low-level physical-granule backing engine shared across contiguous HostSpanPool arenas,
// sparse per-object fixed-VA KV/state/device ranges, and the streaming arena.
struct VmmGranuleBacking {
  PagePool* pool = nullptr;
  uintptr_t va_base = 0;
  std::vector<uint64_t>* handles = nullptr;
  size_t* backed_bytes = nullptr;
  bool cpu_access = false;
  std::vector<uint32_t>* refs = nullptr;
  std::vector<size_t>* pending_access = nullptr;

  size_t granule() const noexcept { return pool->granule(); }
};

void vmm_map_slots(VmmGranuleBacking& b, const std::vector<size_t>& sorted_slots, VmmStats* stats, const char* what) {
  if (sorted_slots.empty()) return;
  const size_t gran = b.granule();
  std::vector<uint64_t> fresh;
  b.pool->acquire_granules(sorted_slots.size(), &fresh, stats);
  const auto& api = vmm::driver();
  const int dev = b.pool->device();
  std::vector<size_t> mapped;
  mapped.reserve(sorted_slots.size());
  try {
    size_t i = 0;
    while (i < sorted_slots.size()) {
      const size_t run_start = sorted_slots[i];
      size_t run_g = 0;
      while (i < sorted_slots.size() && sorted_slots[i] == run_start + run_g) {
        const size_t g = sorted_slots[i];
        const auto t0 = vmm::Clock::now();
        vmm::check(api.map(b.va_base + g * gran, gran, 0, fresh[i], 0), what);
        if (stats) {
          stats->map_calls += 1;
          stats->map_granules += 1;
          stats->map_ms += vmm::elapsed_ms(t0);
        }
        (*b.handles)[g] = fresh[i];
        *b.backed_bytes += gran;
        if (b.pending_access) b.pending_access->push_back(g);
        mapped.push_back(g);
        ++run_g;
        ++i;
      }
      if (!b.pending_access) {
        const auto t0 = vmm::Clock::now();
        vmm::access(b.va_base + run_start * gran, run_g * gran, dev, b.cpu_access);
        if (stats) {
          stats->access_calls += 1;
          stats->access_granules += run_g;
          stats->access_ms += vmm::elapsed_ms(t0);
        }
      }
    }
  } catch (...) {
    for (size_t slot : mapped) {
      (void)api.unmap(b.va_base + slot * gran, gran);
      (*b.handles)[slot] = 0;
      *b.backed_bytes = *b.backed_bytes >= gran ? (*b.backed_bytes - gran) : 0;
      if (b.pending_access) {
        auto& pend = *b.pending_access;
        pend.erase(std::remove(pend.begin(), pend.end(), slot), pend.end());
      }
    }
    b.pool->give_back(fresh);
    throw;
  }
}

bool vmm_unmap_run(VmmGranuleBacking& b, size_t run_start, size_t run_end, VmmStats* stats, bool strict,
                   const char* what) {
  if (!b.va_base || !b.handles || run_end <= run_start) return true;
  const size_t gran = b.granule();
  const size_t count = run_end - run_start;
  const size_t run_bytes = count * gran;
  std::vector<uint64_t> ret;
  ret.reserve(count);
  for (size_t g = run_start; g < run_end && g < b.handles->size(); ++g) {
    if ((*b.handles)[g]) ret.push_back((*b.handles)[g]);
  }
  const auto t0 = vmm::Clock::now();
  const CUresult rc = vmm::driver().unmap(b.va_base + run_start * gran, run_bytes);
  if (rc != CUDA_SUCCESS) {
    // Handles stay recorded and lent whenever cuMemUnmap fails so no still-mapped handle is returned to the pool.
    if (strict) vmm::check(rc, what);
    return false;
  }
  if (stats) {
    stats->unmap_calls += 1;
    stats->unmap_granules += count;
    stats->unmap_ms += vmm::elapsed_ms(t0);
  }
  for (size_t g = run_start; g < run_end && g < b.handles->size(); ++g) {
    (*b.handles)[g] = 0;
    if (b.refs && g < b.refs->size()) (*b.refs)[g] = 0;
  }
  if (b.pending_access) {
    auto& pend = *b.pending_access;
    pend.erase(std::remove_if(pend.begin(), pend.end(), [&](size_t pg) { return pg >= run_start && pg < run_end; }),
               pend.end());
  }
  *b.backed_bytes = *b.backed_bytes >= run_bytes ? (*b.backed_bytes - run_bytes) : 0;
  if (!ret.empty()) {
    if (strict) {
      b.pool->give_back(ret);
    } else {
      try {
        b.pool->give_back(ret);
      } catch (...) {
      }
    }
  }
  return true;
}

size_t vmm_unmap_range(VmmGranuleBacking& b, size_t first_g, size_t end_g, VmmStats* stats, bool strict,
                       const char* what, size_t max_bytes = std::numeric_limits<size_t>::max()) {
  if (!b.va_base || !b.handles || max_bytes == 0) return 0;
  const size_t gran = b.granule();
  const size_t limit = std::min(end_g, b.handles->size());
  size_t unmapped = 0;
  size_t g = first_g;
  while (g < limit && unmapped < max_bytes) {
    if (!(*b.handles)[g]) {
      ++g;
      continue;
    }
    const size_t run_start = g;
    const size_t rem_g = (max_bytes == std::numeric_limits<size_t>::max())
                             ? (limit - g)
                             : ((max_bytes - unmapped + gran - 1) / gran);
    while (g < limit && (g - run_start) < rem_g && (*b.handles)[g]) ++g;
    if (vmm_unmap_run(b, run_start, g, stats, strict, what)) {
      unmapped += (g - run_start) * gran;
    }
  }
  return unmapped;
}

void vmm_rollback_unaccessed_slots(VmmGranuleBacking& b, const size_t* slots, size_t count) noexcept {
  if (!b.va_base || !b.handles || !slots || count == 0) return;
  const size_t gran = b.granule();
  const auto& api = vmm::driver();
  std::vector<uint64_t> rollback;
  rollback.reserve(count);
  for (size_t k = 0; k < count; ++k) {
    const size_t g = slots[k];
    if (g < b.handles->size() && (*b.handles)[g] != 0) {
      (void)api.unmap(b.va_base + g * gran, gran);
      rollback.push_back((*b.handles)[g]);
      (*b.handles)[g] = 0;
      *b.backed_bytes = *b.backed_bytes >= gran ? (*b.backed_bytes - gran) : 0;
    }
  }
  if (!rollback.empty()) {
    try {
      b.pool->give_back(rollback);
    } catch (...) {
    }
  }
}

struct PageableGranuleBacking {
  PageablePool* pool = nullptr;
  uint8_t* va_base = nullptr;
  std::vector<uint8_t>* committed = nullptr;
  std::vector<uint8_t>* ws_locked = nullptr;
  size_t* backed_bytes = nullptr;

  size_t granule() const noexcept { return pool->granule(); }
};

void pageable_commit_slots(PageableGranuleBacking& b, const std::vector<size_t>& sorted_slots) {
  if (sorted_slots.empty()) return;
  const size_t gran = b.granule();
  std::vector<std::pair<size_t, size_t>> committed_runs;
  try {
    size_t i = 0;
    while (i < sorted_slots.size()) {
      const size_t run_start = sorted_slots[i];
      size_t run_g = 1;
      while (i + run_g < sorted_slots.size() && sorted_slots[i + run_g] == run_start + run_g) ++run_g;
      b.pool->commit_range(b.va_base, run_start * gran, run_g * gran);
      for (size_t s = run_start; s < run_start + run_g; ++s) (*b.committed)[s] = 1;
      *b.backed_bytes += run_g * gran;
      committed_runs.push_back({run_start, run_g});
      i += run_g;
    }
  } catch (...) {
    for (const auto& [rs, rg] : committed_runs) {
      b.pool->decommit_range(b.va_base, rs * gran, rg * gran);
      for (size_t s = rs; s < rs + rg; ++s) (*b.committed)[s] = 0;
      *b.backed_bytes = *b.backed_bytes >= rg * gran ? (*b.backed_bytes - rg * gran) : 0;
    }
    throw;
  }
}

void pageable_unlock_ws_range(PageableGranuleBacking& b, size_t first_g, size_t end_g) noexcept {
  if (!b.va_base || !b.ws_locked) return;
  const size_t gran = b.granule();
  const size_t limit = std::min(end_g, b.ws_locked->size());
  size_t u = first_g;
  while (u < limit) {
    if (!(*b.ws_locked)[u]) {
      ++u;
      continue;
    }
    const size_t u0 = u;
    while (u < limit && (*b.ws_locked)[u]) {
      (*b.ws_locked)[u] = 0;
      ++u;
    }
    unlock_working_set_range(b.va_base + u0 * gran, (u - u0) * gran);
  }
}

size_t pageable_decommit_range(PageableGranuleBacking& b, size_t first_g, size_t end_g,
                               size_t max_bytes = std::numeric_limits<size_t>::max()) noexcept {
  if (!b.va_base || !b.committed || max_bytes == 0) return 0;
  const size_t gran = b.granule();
  const size_t limit = std::min(end_g, b.committed->size());
  size_t decommitted = 0;
  size_t g = first_g;
  while (g < limit && decommitted < max_bytes) {
    if (!(*b.committed)[g]) {
      ++g;
      continue;
    }
    const size_t run_start = g;
    const size_t rem_g = (max_bytes == std::numeric_limits<size_t>::max())
                             ? (limit - g)
                             : ((max_bytes - decommitted + gran - 1) / gran);
    while (g < limit && (g - run_start) < rem_g && (*b.committed)[g]) {
      (*b.committed)[g] = 0;
      ++g;
    }
    pageable_unlock_ws_range(b, run_start, g);
    const size_t run_bytes = (g - run_start) * gran;
    b.pool->decommit_range(b.va_base, run_start * gran, run_bytes);
    *b.backed_bytes = *b.backed_bytes >= run_bytes ? (*b.backed_bytes - run_bytes) : 0;
    decommitted += run_bytes;
  }
  return decommitted;
}

void pageable_lock_working_set(PageableGranuleBacking& b, size_t& locked, size_t lock_budget) {
  if (!b.va_base || !b.committed || !b.ws_locked) return;
  const size_t gran = b.granule();
  size_t g = 0;
  while (g < b.committed->size() && locked + gran <= lock_budget) {
    if (!(*b.committed)[g] || (*b.ws_locked)[g]) {
      ++g;
      continue;
    }
    const size_t run_start = g;
    while (g < b.committed->size() && (*b.committed)[g] && !(*b.ws_locked)[g] &&
           locked + (g - run_start + 1) * gran <= lock_budget) {
      ++g;
    }
    const size_t run_bytes = (g - run_start) * gran;
    if (run_bytes > 0 && lock_working_set_range(b.va_base + run_start * gran, run_bytes)) {
      for (size_t s = run_start; s < g; ++s) (*b.ws_locked)[s] = 1;
      locked += run_bytes;
    } else {
      return;
    }
  }
}

template <class Vec, class Fn>
void for_each_backed_run(uintptr_t va_base, size_t gran, const Vec& slots, Fn&& fn) {
  if (!va_base || gran == 0) return;
  size_t g = 0;
  while (g < slots.size()) {
    if (!slots[g]) {
      ++g;
      continue;
    }
    const size_t run_start = g;
    while (g < slots.size() && slots[g]) ++g;
    fn(reinterpret_cast<const uint8_t*>(va_base + run_start * gran), (g - run_start) * gran);
  }
}

template <class Vec>
size_t count_idle_span_bytes(const HostSpanPool* pool, size_t gran, size_t backed_bytes, const Vec& slots) noexcept {
  if (!pool || backed_bytes == 0 || gran == 0) return 0;
  size_t idle = 0;
  for (const auto& [lo, len] : pool->free_spans()) {
    const size_t g0 = (lo + gran - 1) / gran;
    const size_t g1 = (lo + len) / gran;
    for (size_t g = g0; g < g1 && g < slots.size(); ++g) {
      if (slots[g] != 0) idle += gran;
    }
  }
  return idle;
}

}  // namespace

const char* object_class_scope(ObjectClass kind) {
  switch (kind) {
    case ObjectClass::dense_weights: return "dense_weights";
    case ObjectClass::expert_group: return "expert_group";
    case ObjectClass::embed_weights: return "embed_weights";
    case ObjectClass::head_weights: return "head_weights";
    case ObjectClass::drafter_weights: return "drafter_weights";
    case ObjectClass::kv_exact: return "kv_exact";
    case ObjectClass::kv_draft: return "kv_draft";
    case ObjectClass::recurrent_state: return "recurrent_state";
    case ObjectClass::row_result: return "row_result";
    case ObjectClass::feature_tap: return "feature_tap";
    case ObjectClass::staging: return "staging";
    case ObjectClass::graph: return "graph";
    case ObjectClass::workspace: return "workspace";
  }
  return "other";
}

bool ObjectRecord::host_range_backed(size_t offset, size_t bytes) const {
  if (bytes == 0) return true;
  if (!host_ptr()) return false;
  if (offset > va_bytes || bytes > va_bytes - offset) return false;
  if (host_span_ptr) return offset + bytes <= host_span.bytes;
  if (granule == 0 || host_tier == HostTier::none) return false;
  const size_t first_g = offset / granule;
  const size_t end_g = (offset + bytes + granule - 1) / granule;
  if (host_tier == HostTier::pageable) {
    if (end_g > pageable_granules.size()) return false;
    for (size_t g = first_g; g < end_g; ++g) {
      if (!pageable_granules[g]) return false;
    }
  } else {
    if (end_g > host_granules.size()) return false;
    for (size_t g = first_g; g < end_g; ++g) {
      if (!host_granules[g]) return false;
    }
  }
  return true;
}

bool ObjectRecord::host_range_valid(size_t offset, size_t bytes) const {
  if (bytes == 0) return true;
  if (!host_range_backed(offset, bytes)) return false;
  return contains_interval(host_valid, offset, offset + bytes);
}

bool ObjectRecord::device_range_mapped(size_t offset, size_t bytes) const {
  if (bytes == 0) return true;
  if (!device_va || granule == 0) return false;
  if (offset > va_bytes || bytes > va_bytes - offset) return false;
  const size_t first_g = offset / granule;
  const size_t end_g = (offset + bytes + granule - 1) / granule;
  if (end_g > device_granules.size()) return false;
  for (size_t g = first_g; g < end_g; ++g) {
    if (!device_granules[g]) return false;
  }
  return true;
}

bool ObjectRecord::has_dirty_in(size_t offset, size_t bytes) const {
  return overlaps_interval(dirty_ranges, offset, offset + bytes);
}

ObjectTable::ObjectTable(PagePool& device_pool, PagePool& host_pool, bool register_audit, PageablePool* pageable_pool)
    : device_pool_(device_pool), host_pool_(host_pool), pageable_pool_(pageable_pool), register_audit_(register_audit) {
  if (device_pool_.granule() != host_pool_.granule()) {
    throw std::invalid_argument("paged ObjectTable: device and host pools must share allocation granularity");
  }
  if (!pageable_pool_) {
    owned_pageable_pool_ = std::make_unique<PageablePool>(device_pool_.granule());
    pageable_pool_ = owned_pageable_pool_.get();
  }
  if (pageable_pool_->granule() != device_pool_.granule()) {
    throw std::invalid_argument("paged ObjectTable: pageable pool must share allocation granularity");
  }
  holds_for_pool_ = device_pool_.set_holder(
      this, [this](size_t need_bytes, VmmStats* stats) { give_back_stream_arena_held(need_bytes, stats); });
}

ObjectTable::~ObjectTable() {
  const auto& api = vmm::driver();
  device_pool_.unmap_at_rest();  // the granules at rest are mapped in the objects' ranges freed below
  if (stream_arena_audit_token_) audit::dynamic_drop(stream_arena_audit_token_.get());
  if (holds_for_pool_) {
    give_back_stream_arena_held(std::numeric_limits<size_t>::max(), nullptr);
    device_pool_.drop_holder(this);
  }
  if (stream_arena_va_ && stream_arena_mapped_bytes_ > 0) {
    VmmGranuleBacking sb{&device_pool_, stream_arena_va_, &stream_arena_granules_, &stream_arena_mapped_bytes_,
                         /*cpu_access=*/false, nullptr, nullptr};
    (void)vmm_unmap_range(sb, 0, stream_arena_granules_.size(), nullptr, /*strict=*/false, "destroying streaming arena");
    stream_arena_granules_.clear();
    stream_arena_live_bytes_ = 0;
  }
  if (stream_arena_va_ && stream_arena_va_bytes_ > 0) {
    api.free_va(stream_arena_va_, stream_arena_va_bytes_);
    stream_arena_va_ = 0;
    stream_arena_va_bytes_ = 0;
  }
  release_all_host_span_arenas();
  for (size_t i = 0; i < objects_.size(); ++i) {
    if (i < audit_tokens_.size() && audit_tokens_[i]) audit::dynamic_drop(audit_tokens_[i].get());
    auto& rec = objects_[i];
    if (!rec.active) continue;
    // Unmap all mapped device granule runs and return each run's handles right after its unmap.
    if (rec.device_va && rec.mapped_bytes > 0) {
      VmmGranuleBacking db{&device_pool_, rec.device_va, &rec.device_granules, &rec.mapped_bytes,
                           /*cpu_access=*/false, &rec.device_refs, nullptr};
      (void)vmm_unmap_range(db, 0, rec.device_granules.size(), nullptr, /*strict=*/false, "destroying device pages");
    }
    if (rec.device_va && rec.va_bytes > 0) {
      free_object_va(rec.device_va, rec.va_bytes);
      rec.device_va = 0;
    }
    // Unmap all mapped pinned host granule runs and return each run's handles right after its unmap.
    if (rec.host_va && rec.host_mapped_bytes > 0) {
      VmmGranuleBacking hb{&host_pool_, rec.host_va, &rec.host_granules, &rec.host_mapped_bytes,
                           /*cpu_access=*/true, nullptr, nullptr};
      (void)vmm_unmap_range(hb, 0, rec.host_granules.size(), nullptr, /*strict=*/false, "destroying pinned host pages");
    }
    if (rec.host_va && rec.va_bytes > 0) {
      free_object_va(rec.host_va, rec.va_bytes);
      rec.host_va = 0;
    }
    // Decommit and release any per-object pageable host VA.
    release_pageable_backing(rec);
    if (rec.pageable_va && rec.pageable_va_bytes > 0) {
      PageablePool::free_va(rec.pageable_va, rec.pageable_va_bytes);
      rec.pageable_va = nullptr;
      rec.pageable_va_bytes = 0;
    }
  }
  release_all_object_va_slabs();
}

uintptr_t ObjectTable::alloc_object_va(size_t bytes) {
  if (bytes == 0) return 0;
  const size_t gran = device_pool_.granule();
  const size_t need = vmm::round_up(bytes, gran);
  for (VaSlab& slab : object_va_slabs_) {
    for (auto it = slab.free_ranges.begin(); it != slab.free_ranges.end(); ++it) {
      if (it->second < need) continue;
      const size_t off = it->first;
      const size_t rem = it->second - need;
      slab.free_ranges.erase(it);
      if (rem > 0) slab.free_ranges.emplace(off + need, rem);
      return slab.base + off;
    }
  }
  constexpr size_t kDefaultSlabBytes = size_t(64) << 30;
  size_t slab_bytes = std::max(need, vmm::round_up(kDefaultSlabBytes, gran));
  uintptr_t base = 0;
  while (true) {
    try {
      base = vmm::reserve(slab_bytes);
      break;
    } catch (...) {
      if (slab_bytes <= need) throw;
      slab_bytes = std::max(need, vmm::round_up(slab_bytes / 2u, gran));
    }
  }
  VaSlab slab;
  slab.base = base;
  slab.bytes = slab_bytes;
  if (slab_bytes > need) slab.free_ranges.emplace(need, slab_bytes - need);
  object_va_slabs_.push_back(std::move(slab));
  return base;
}

void ObjectTable::free_object_va(uintptr_t ptr, size_t bytes) noexcept {
  if (!ptr || bytes == 0) return;
  const size_t gran = device_pool_.granule();
  const size_t len = vmm::round_up(bytes, gran);
  for (VaSlab& slab : object_va_slabs_) {
    if (ptr < slab.base || ptr >= slab.base + slab.bytes) continue;
    size_t lo = size_t(ptr - slab.base);
    size_t hi = std::min(lo + len, slab.bytes);
    auto next = slab.free_ranges.lower_bound(lo);
    if (next != slab.free_ranges.begin()) {
      auto prev = std::prev(next);
      if (prev->first + prev->second >= lo) {
        lo = prev->first;
        hi = std::max(hi, prev->first + prev->second);
        slab.free_ranges.erase(prev);
      }
    }
    while (next != slab.free_ranges.end() && next->first <= hi) {
      hi = std::max(hi, next->first + next->second);
      next = slab.free_ranges.erase(next);
    }
    try {
      slab.free_ranges.emplace(lo, hi - lo);
    } catch (...) {
    }
    return;
  }
}

void ObjectTable::release_all_object_va_slabs() noexcept {
  const auto& api = vmm::driver();
  for (const VaSlab& slab : object_va_slabs_) {
    if (slab.base && slab.bytes > 0) (void)api.free_va(slab.base, slab.bytes);
  }
  object_va_slabs_.clear();
}

void ObjectTable::register_audit_for(int id) {
  if (!register_audit_ || !audit::on()) return;
  const auto& rec = objects_[size_t(id)];
  auto token = std::make_unique<int>(id);
  const void* token_ptr = token.get();
  const audit::Scope scope(object_class_scope(rec.kind), rec.name);
  audit::dynamic(token_ptr, "paged_object", [this, id]() -> size_t {
    return size_t(id) < objects_.size() ? objects_[size_t(id)].mapped_bytes : 0;
  });
  audit_tokens_[size_t(id)] = std::move(token);
}

int ObjectTable::add_object(const ObjectDesc& desc) {
  const int id = desc.id >= 0 ? desc.id : int(objects_.size());
  if (size_t(id) >= objects_.size()) {
    objects_.resize(size_t(id) + 1);
    audit_tokens_.resize(size_t(id) + 1);
  }
  ObjectRecord& rec = objects_[size_t(id)];
  if (rec.active) throw std::logic_error("paged ObjectTable: duplicate object id " + std::to_string(id));

  const size_t gran = device_pool_.granule();
  const size_t va_bytes = vmm::round_up(std::max(desc.va_bytes, desc.bytes), gran);
  const size_t n_granules = va_bytes / gran;

  uintptr_t reserved_va = 0;
  if (va_bytes > 0) reserved_va = alloc_object_va(va_bytes);

  try {
    rec.active = true;
    rec.id = id;
    rec.name = desc.name;
    rec.kind = desc.kind;
    rec.owner_kind = desc.owner_kind;
    rec.owner_index = desc.owner_index;
    rec.part = desc.part;
    rec.expert_first = desc.expert_first;
    rec.expert_count = desc.expert_count;
    rec.key = desc.key;
    rec.slices = std::max(desc.slices, 1);
    rec.persistent = desc.persistent;
    rec.host_tier = HostTier::none;
    rec.planned_host_tier = desc.planned_host_tier;
    rec.release_host_on_move = desc.release_host_on_move;
    rec.compute_target = desc.compute_target;
    rec.va_bytes = va_bytes;
    rec.logical_bytes = desc.bytes;
    rec.granule = gran;
    rec.device_va = reserved_va;
    rec.mapped_bytes = 0;
    rec.device_granules.assign(n_granules, 0);
    rec.device_refs.assign(n_granules, 0);
    rec.device_rest.clear();
    rec.host_va = 0;
    rec.host_mapped_bytes = 0;
    rec.host_granules.assign(n_granules, 0);
    rec.pageable_va = nullptr;
    rec.pageable_va_bytes = 0;
    rec.pageable_committed_bytes = 0;
    rec.pageable_granules.assign(n_granules, 0);
    rec.pageable_ws_locked.assign(n_granules, 0);
    rec.host_span = HostSpan{};
    rec.host_span_ptr = nullptr;
    rec.host_span_base = nullptr;
    rec.map_mode = DeviceMapMode::none;
    rec.host_valid.clear();
    rec.dirty_ranges.clear();
    bool counted_va = false;
    register_audit_for(id);
    try {
      if (rec.key != 0) key_index_.emplace(rec.key, id);
      if (rec.va_bytes > 0) {
        if (rec.device_va) device_va_index_[rec.device_va] = id;
        backed_va_counts_[KindOwnerKey{rec.kind, rec.owner_kind}] += 1;
        counted_va = true;
      }
      if (!is_weight_object_class(rec.kind)) {
        non_weight_ids_.insert(std::lower_bound(non_weight_ids_.begin(), non_weight_ids_.end(), id), id);
      }
      const OwnerKey ok{rec.kind, rec.owner_kind, rec.owner_index, rec.part};
      auto [oit, oins] = owner_index_.emplace(ok, id);
      if (!oins && id < oit->second) oit->second = id;
    } catch (...) {
      if (counted_va) {
        auto bit = backed_va_counts_.find(KindOwnerKey{rec.kind, rec.owner_kind});
        if (bit != backed_va_counts_.end() && bit->second > 0) --bit->second;
      }
      if (reserved_va) {
        const auto dit = device_va_index_.find(reserved_va);
        if (dit != device_va_index_.end() && dit->second == id) device_va_index_.erase(dit);
      }
      if (rec.key != 0) {
        const auto kit = key_index_.find(rec.key);
        if (kit != key_index_.end() && kit->second == id) key_index_.erase(kit);
      }
      const auto nit = std::lower_bound(non_weight_ids_.begin(), non_weight_ids_.end(), id);
      if (nit != non_weight_ids_.end() && *nit == id) non_weight_ids_.erase(nit);
      throw;
    }
  } catch (...) {
    if (size_t(id) < audit_tokens_.size() && audit_tokens_[size_t(id)]) {
      audit::dynamic_drop(audit_tokens_[size_t(id)].get());
      audit_tokens_[size_t(id)].reset();
    }
    if (reserved_va && va_bytes > 0) free_object_va(reserved_va, va_bytes);
    rec = ObjectRecord{};
    throw;
  }
  if (is_weight_object_class(rec.kind)) ++weight_changes_;
  return id;
}

void ObjectTable::grow_device_va(int id, size_t new_va_bytes) {
  auto& rec = change(id);
  const size_t gran = device_pool_.granule();
  const size_t rounded = vmm::round_up(new_va_bytes, gran);
  if (rounded <= rec.va_bytes) return;
  if (rec.mapped_bytes > 0 || rec.host_mapped_bytes > 0 || rec.pageable_committed_bytes > 0) {
    throw std::logic_error("paged ObjectTable::grow_device_va: object '" + rec.name +
                           "' has mapped pages; growing its VA reservation is only valid between passes");
  }
  if (rec.device_va && rec.va_bytes > 0) {
    if (!rec.device_rest.empty()) device_pool_.unmap_at_rest();  // none may stay mapped in the range freed here
    rec.device_rest.clear();
    device_va_index_.erase(rec.device_va);
    free_object_va(rec.device_va, rec.va_bytes);
    rec.device_va = 0;
  }
  if (rec.host_va && rec.va_bytes > 0) {
    free_object_va(rec.host_va, rec.va_bytes);
    rec.host_va = 0;
  }
  if (rec.pageable_va && rec.pageable_va_bytes > 0) {
    PageablePool::free_va(rec.pageable_va, rec.pageable_va_bytes);
    rec.pageable_va = nullptr;
    rec.pageable_va_bytes = 0;
  }
  if (rec.va_bytes > 0) {
    auto it = backed_va_counts_.find(KindOwnerKey{rec.kind, rec.owner_kind});
    if (it != backed_va_counts_.end() && it->second > 0) --it->second;
  }
  rec.va_bytes = 0;
  rec.device_granules.clear();
  rec.device_refs.clear();
  rec.host_granules.clear();
  rec.pageable_granules.clear();
  rec.pageable_ws_locked.clear();
  const uintptr_t new_device_va = rounded > 0 ? alloc_object_va(rounded) : 0;
  try {
    rec.device_granules.assign(rounded / gran, 0);
    rec.device_refs.assign(rounded / gran, 0);
    rec.host_granules.assign(rounded / gran, 0);
    rec.pageable_granules.assign(rounded / gran, 0);
    rec.pageable_ws_locked.assign(rounded / gran, 0);
    if (rounded > 0) {
      backed_va_counts_[KindOwnerKey{rec.kind, rec.owner_kind}] += 1;
      if (new_device_va) device_va_index_[new_device_va] = id;
    }
  } catch (...) {
    if (new_device_va && rounded > 0) {
      device_va_index_.erase(new_device_va);
      free_object_va(new_device_va, rounded);
    }
    throw;
  }
  rec.va_bytes = rounded;
  rec.device_va = new_device_va;
}

void ObjectTable::set_logical_bytes(int id, size_t bytes) {
  const auto& rec = get(id);
  if (bytes > rec.va_bytes)
    throw std::out_of_range("paged ObjectTable: logical bytes (" + std::to_string(bytes) + ") exceed reserved VA (" +
                            std::to_string(rec.va_bytes) + ") for " + rec.name);
  if (rec.logical_bytes != bytes) change(id).logical_bytes = bytes;
}

void ObjectTable::set_release_host_on_move(int id, bool release_host_on_move) {
  if (get(id).release_host_on_move != release_host_on_move) change(id).release_host_on_move = release_host_on_move;
}

void ObjectTable::set_planned_host_tier(int id, HostTier tier) {
  if (get(id).planned_host_tier != tier) change(id).planned_host_tier = tier;
}

void ObjectTable::set_compute_target(int id, int8_t compute_target) {
  if (get(id).compute_target != compute_target) change(id).compute_target = compute_target;
}

void ObjectTable::set_key(int id, uint64_t key) {
  if (get(id).key == key) return;
  auto& rec = change(id);
  if (rec.key != 0) {
    const auto it = key_index_.find(rec.key);
    if (it != key_index_.end() && it->second == id) key_index_.erase(it);
  }
  rec.key = key;
  if (key != 0) key_index_[key] = id;
}

void ObjectTable::exchange_contents(int a, int b) {
  if (a == b) return;
  ObjectRecord &x = change(a), &y = change(b);  // (each counts in weight_changes())
  if (x.kind != y.kind || x.owner_kind != y.owner_kind || x.va_bytes != y.va_bytes ||
      x.logical_bytes != y.logical_bytes || x.slices != y.slices || x.persistent != y.persistent)
    throw std::logic_error("paged ObjectTable: exchange of unlike objects " + x.name + " and " + y.name);
  if (x.is_dirty() || y.is_dirty() || x.is_arena_bound() || y.is_arena_bound())
    throw std::logic_error("paged ObjectTable: exchange of objects in use: " + x.name + " and " + y.name);
  // One of them has just lost its device bytes to the other, and either may be read from the host next.
  for (const ObjectRecord* r : {&x, &y})
    if (!r->host_span_ptr || !r->host_range_valid(0, r->logical_bytes))
      throw std::logic_error("paged ObjectTable: exchange of an object without its host copy: " + r->name);
  auto owner = [](const ObjectRecord& r) { return OwnerKey{r.kind, r.owner_kind, r.owner_index, r.part}; };
  const auto xk = key_index_.find(x.key), yk = key_index_.find(y.key);
  const auto xo = owner_index_.find(owner(x)), yo = owner_index_.find(owner(y));
  std::swap(x.name, y.name);
  std::swap(x.owner_index, y.owner_index);
  std::swap(x.part, y.part);
  std::swap(x.expert_first, y.expert_first);
  std::swap(x.expert_count, y.expert_count);
  std::swap(x.key, y.key);
  std::swap(x.host_tier, y.host_tier);
  std::swap(x.planned_host_tier, y.planned_host_tier);
  std::swap(x.host_span, y.host_span);
  std::swap(x.host_span_ptr, y.host_span_ptr);
  std::swap(x.host_span_base, y.host_span_base);
  if (xk != key_index_.end() && xk->second == a) xk->second = b;
  if (yk != key_index_.end() && yk != xk && yk->second == b) yk->second = a;
  if (xo != owner_index_.end() && xo->second == a) xo->second = b;
  if (yo != owner_index_.end() && yo != xo && yo->second == b) yo->second = a;
}

int ObjectTable::find_by_key(uint64_t key) const noexcept {
  if (key == 0) return -1;
  const auto it = key_index_.find(key);
  return it == key_index_.end() ? -1 : it->second;
}

int ObjectTable::find_by_owner(ObjectClass kind, int owner_kind, int owner_index, int part) const noexcept {
  const auto it = owner_index_.find(OwnerKey{kind, owner_kind, owner_index, part});
  return it == owner_index_.end() ? -1 : it->second;
}

bool ObjectTable::has_backed_va_object(ObjectClass kind, int owner_kind) const noexcept {
  const auto it = backed_va_counts_.find(KindOwnerKey{kind, owner_kind});
  return it != backed_va_counts_.end() && it->second > 0;
}

int ObjectTable::find_device_address(const void* ptr, size_t* out_offset, bool* out_in_pool) const noexcept {
  if (!ptr) return -1;
  const auto addr = reinterpret_cast<uintptr_t>(ptr);
  if (stream_arena_va_ && addr >= stream_arena_va_ && addr < stream_arena_va_ + stream_arena_va_bytes_) {
    const size_t pool_off = size_t(addr - stream_arena_va_);
    auto it = pool_spans_.upper_bound(pool_off);
    if (it != pool_spans_.begin()) {
      --it;
      if (it->second.is_resident && pool_off < it->second.end) {
        if (out_offset) *out_offset = pool_off - it->first;
        if (out_in_pool) *out_in_pool = true;
        return it->second.id;
      }
    }
  }
  auto it = device_va_index_.upper_bound(addr);
  if (it != device_va_index_.begin()) {
    --it;
    const auto& rec = objects_[size_t(it->second)];
    if (rec.active && addr >= it->first && addr < it->first + rec.va_bytes) {
      if (out_offset) *out_offset = size_t(addr - it->first);
      if (out_in_pool) *out_in_pool = false;
      return it->second;
    }
  }
  return -1;
}

bool ObjectTable::uses_host_span_pool(const ObjectRecord& rec) noexcept {
  return rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::kv_draft &&
         rec.kind != ObjectClass::recurrent_state;
}

HostSpanLifetime ObjectTable::host_span_lifetime_for(const ObjectRecord& rec) noexcept {
  return is_weight_object_class(rec.kind) ? HostSpanLifetime::persistent : HostSpanLifetime::transient;
}

void ObjectTable::ensure_span_arena_initialized(HostTier tier, size_t min_bytes) {
  HostSpanArena& arena = span_arena_for(tier);
  if (arena.pool) return;
  const size_t gran = device_pool_.granule();
  size_t hint = 0;
  for (const auto& o : objects_) {
    if (!o.active || !uses_host_span_pool(o)) continue;
    const size_t ob = std::max(o.logical_bytes, o.va_bytes);
    hint += vmm::round_up(ob, HostSpanPool::kAlign);
  }
  const size_t headroom = size_t(4) << 30;
  size_t va_cap = vmm::round_up(std::max({min_bytes, hint + headroom, headroom}), gran);
  const size_t min_fallback = vmm::round_up(std::max(min_bytes, size_t(1) << 30), gran);

  arena.tier = tier;
  arena.granule = gran;
  if (tier == HostTier::pinned) {
    while (true) {
      try {
        arena.va_base = vmm::reserve(va_cap);
        break;
      } catch (...) {
        if (va_cap <= min_fallback) throw;
        va_cap = vmm::round_up(std::max(va_cap / 2u, min_fallback), gran);
      }
    }
    arena.va_bytes = va_cap;
    arena.pinned_handles.assign(va_cap / gran, 0);
  } else {
    while (true) {
      try {
        arena.va_base = reinterpret_cast<uintptr_t>(PageablePool::reserve_va(va_cap));
        break;
      } catch (...) {
        if (va_cap <= min_fallback) throw;
        va_cap = vmm::round_up(std::max(va_cap / 2u, min_fallback), gran);
      }
    }
    arena.va_bytes = va_cap;
    const size_t ng = va_cap / gran;
    arena.pageable_committed.assign(ng, 0);
    arena.pageable_ws_locked.assign(ng, 0);
  }

  HostSpanBacking backing;
  backing.granule_bytes = gran;
  backing.va_capacity_bytes = va_cap;
  backing.budget_bytes = va_cap;
  backing.map_chunk = [this, tier](size_t offset, size_t /*bytes*/) -> bool {
    HostSpanArena& a = span_arena_for(tier);
    const size_t g = offset / a.granule;
    if (tier == HostTier::pinned) {
      // A chunk whose unmap failed is still mapped with its handle recorded: it is backed as it stands.
      if (g < a.pinned_handles.size() && a.pinned_handles[g]) return true;
      VmmGranuleBacking vb{&host_pool_, a.va_base, &a.pinned_handles, &a.backed_bytes, /*cpu_access=*/true, nullptr,
                           &a.pending_access_granules};
      vmm_map_slots(vb, {g}, a.active_stats, "mapping pinned host span pool");
      return true;
    }
    PageableGranuleBacking pb{pageable_pool_, reinterpret_cast<uint8_t*>(a.va_base), &a.pageable_committed,
                              &a.pageable_ws_locked, &a.backed_bytes};
    pageable_commit_slots(pb, {g});
    return true;
  };
  backing.unmap_chunk = [this, tier](size_t offset, size_t /*bytes*/) {
    HostSpanArena& a = span_arena_for(tier);
    const size_t g = offset / a.granule;
    if (tier == HostTier::pinned) {
      if (g >= a.pinned_handles.size() || !a.pinned_handles[g]) return;
      VmmGranuleBacking vb{&host_pool_, a.va_base, &a.pinned_handles, &a.backed_bytes, /*cpu_access=*/true, nullptr,
                           &a.pending_access_granules};
      // A failed unmap leaves the granule mapped: its handle stays recorded and counted (map_chunk reuses it).
      (void)vmm_unmap_run(vb, g, g + 1, a.active_stats, /*strict=*/false, "unmapping pinned host span pool");
      return;
    }
    if (g >= a.pageable_committed.size() || !a.pageable_committed[g]) return;
    PageableGranuleBacking pb{pageable_pool_, reinterpret_cast<uint8_t*>(a.va_base), &a.pageable_committed,
                              &a.pageable_ws_locked, &a.backed_bytes};
    (void)pageable_decommit_range(pb, g, g + 1);
  };
  arena.pool = std::make_unique<HostSpanPool>(std::move(backing));
}

void ObjectTable::ensure_span_granules_backed(HostSpanArena& arena, const std::vector<HostSpan>& spans,
                                              VmmStats* stats) {
  const size_t gran = arena.granule;
  std::vector<size_t> missing;
  for (const HostSpan& sp : spans) {
    const size_t g0 = sp.offset / gran;
    const size_t g1 = (sp.end() + gran - 1) / gran;
    for (size_t g = g0; g < g1; ++g) {
      const bool backed = (arena.tier == HostTier::pinned) ? (arena.pinned_handles[g] != 0)
                                                           : (arena.pageable_committed[g] != 0);
      if (!backed) missing.push_back(g);
    }
  }
  if (missing.empty()) return;
  std::sort(missing.begin(), missing.end());
  missing.erase(std::unique(missing.begin(), missing.end()), missing.end());

  if (arena.tier == HostTier::pinned) {
    VmmGranuleBacking vb{&host_pool_, arena.va_base, &arena.pinned_handles, &arena.backed_bytes, /*cpu_access=*/true,
                         nullptr, &arena.pending_access_granules};
    vmm_map_slots(vb, missing, stats, "remapping pinned host span granule");
    return;
  }

  PageableGranuleBacking pb{pageable_pool_, reinterpret_cast<uint8_t*>(arena.va_base), &arena.pageable_committed,
                            &arena.pageable_ws_locked, &arena.backed_bytes};
  pageable_commit_slots(pb, missing);
}

void ObjectTable::flush_pending_pinned_access(VmmStats* stats, std::vector<PinnedAccessRange>* out_deferred) {
  auto& pend = pinned_span_.pending_access_granules;
  if (pend.empty()) return;
  std::sort(pend.begin(), pend.end());
  pend.erase(std::unique(pend.begin(), pend.end()), pend.end());
  const size_t gran = pinned_span_.granule;
  const int dev = host_pool_.device();
  size_t i = 0;
  try {
    while (i < pend.size()) {
      const size_t run_start = pend[i];
      size_t run_g = 1;
      while (i + run_g < pend.size() && pend[i + run_g] == run_start + run_g) ++run_g;
      if (out_deferred) {
        out_deferred->push_back({run_start, run_start + run_g});
      } else {
        const auto t0 = vmm::Clock::now();
        vmm::access(pinned_span_.va_base + run_start * gran, run_g * gran, dev, /*cpu=*/true);
        if (stats) {
          stats->access_calls += 1;
          stats->access_granules += run_g;
          stats->access_ms += vmm::elapsed_ms(t0);
        }
      }
      i += run_g;
    }
  } catch (...) {
    // Unmap and return every granule in pend[i..end) whose vmm::access() did not succeed so no granule in
    // pinned_handles[] is ever left mapped without host+device access permissions (PROT_NONE leak).
    VmmGranuleBacking vb{&host_pool_, pinned_span_.va_base, &pinned_span_.pinned_handles, &pinned_span_.backed_bytes,
                         /*cpu_access=*/true, nullptr, nullptr};
    vmm_rollback_unaccessed_slots(vb, pend.data() + i, pend.size() - i);
    pend.clear();
    throw;
  }
  pend.clear();
}

size_t ObjectTable::reclaim_interior_free_granules(HostSpanArena& arena, size_t need_bytes, VmmStats* stats) noexcept {
  if (!arena.pool || need_bytes == 0 || arena.backed_bytes == 0) return 0;
  const size_t gran = arena.granule;
  const bool pinned = arena.tier == HostTier::pinned;
  VmmGranuleBacking vb{&host_pool_, arena.va_base, &arena.pinned_handles, &arena.backed_bytes, /*cpu_access=*/true,
                       nullptr, &arena.pending_access_granules};
  PageableGranuleBacking pb{pageable_pool_, reinterpret_cast<uint8_t*>(arena.va_base), &arena.pageable_committed,
                            &arena.pageable_ws_locked, &arena.backed_bytes};
  // The highest free granules first.  Persistent spans take the lowest free span that fits, so what is given back is
  // what the allocator reaches for last, and the spans that follow land on granules still backed: an expert swap's
  // evicted copies take the pinned memory the last trim kept, not the granules it unmapped and released.
  size_t reclaimed = 0;
  const auto& free_map = arena.pool->free_spans();
  for (auto it = free_map.rbegin(); it != free_map.rend() && reclaimed < need_bytes; ++it) {
    const size_t g_lo = (it->first + gran - 1) / gran;
    size_t g_hi = (it->first + it->second) / gran;
    while (g_hi > g_lo && reclaimed < need_bytes) {
      const size_t want_g = need_bytes == std::numeric_limits<size_t>::max()
                                ? g_hi - g_lo
                                : std::min(g_hi - g_lo, (need_bytes - reclaimed + gran - 1) / gran);
      const size_t from = g_hi - want_g;
      reclaimed += pinned ? vmm_unmap_range(vb, from, g_hi, stats, /*strict=*/false,
                                            "reclaiming pinned host span granule")
                          : pageable_decommit_range(pb, from, g_hi);
      g_hi = from;
    }
  }
  return reclaimed;
}

size_t ObjectTable::trim_host_span_pool(HostTier tier, size_t target_backed_bytes, VmmStats* stats) noexcept {
  HostSpanArena& arena = span_arena_for(tier);
  if (!arena.pool || arena.backed_bytes <= target_backed_bytes) return 0;
  const size_t before = arena.backed_bytes;
  VmmStats* prev_stats = arena.active_stats;
  arena.active_stats = stats;
  if (!arena.in_op) {
    arena.in_op = true;
    try {
      const size_t mapped = arena.pool->mapped_bytes();
      const size_t need_drop = arena.backed_bytes - target_backed_bytes;
      const size_t trim_target = mapped > need_drop ? (mapped - need_drop) : 0;
      (void)arena.pool->trim_to(trim_target);
      // Restore the soft budget to va_bytes: the driver and the OS bound what is backed.
      (void)arena.pool->trim_to(arena.va_bytes);
    } catch (...) {
    }
    arena.in_op = false;
  }
  if (arena.backed_bytes > target_backed_bytes) {
    (void)reclaim_interior_free_granules(arena, arena.backed_bytes - target_backed_bytes, stats);
  }
  arena.active_stats = prev_stats;
  return before >= arena.backed_bytes ? (before - arena.backed_bytes) : 0;
}

size_t ObjectTable::reclaim_host_span_pool(HostTier tier, size_t need_bytes, VmmStats* stats) noexcept {
  HostSpanArena& arena = span_arena_for(tier);
  if (!arena.pool || need_bytes == 0 || arena.backed_bytes == 0) return 0;
  const size_t target = arena.backed_bytes > need_bytes ? (arena.backed_bytes - need_bytes) : 0;
  return trim_host_span_pool(tier, target, stats);
}

void ObjectTable::free_transient_host_spans() noexcept {
  // Weights hold persistent spans only (host_span_lifetime_for).
  for (int id : non_weight_ids_) {
    ObjectRecord& rec = objects_[size_t(id)];
    if (!rec.active || !rec.is_transient_host_span()) continue;
    rec.host_span = HostSpan{};
    rec.host_span_ptr = nullptr;
    rec.host_span_base = nullptr;
    rec.host_tier = HostTier::none;
    rec.host_valid.clear();
  }
  if (pinned_span_.pool) pinned_span_.pool->free_transients();
  if (pageable_span_.pool) pageable_span_.pool->free_transients();
}

std::vector<HostSpan> ObjectTable::alloc_host_span_batch(const std::vector<HostSpanRequest>& reqs, HostTier tier,
                                                         VmmStats* stats,
                                                         std::vector<PinnedAccessRange>* out_deferred) {
  if (reqs.empty()) return {};
  size_t total_need = 0;
  for (const auto& r : reqs) total_need += vmm::round_up(std::max<size_t>(r.bytes, HostSpanPool::kAlign), HostSpanPool::kAlign);
  ensure_span_arena_initialized(tier, total_need);
  HostSpanArena& arena = span_arena_for(tier);
  VmmStats* prev_stats = arena.active_stats;
  arena.active_stats = stats;
  arena.in_op = true;
  const size_t mapped_before = arena.pool->mapped_bytes();
  HostSpanStatus status = HostSpanStatus::ok;
  std::vector<HostSpan> spans;
  try {
    spans = arena.pool->alloc_batch(reqs, &status);
    if (status != HostSpanStatus::ok || spans.size() != reqs.size()) {
      arena.in_op = false;
      arena.active_stats = prev_stats;
      throw std::out_of_range("paged ObjectTable: host span pool allocation failed (status=" +
                              std::to_string(int(status)) + ", bytes=" + std::to_string(total_need) + ")");
    }
    ensure_span_granules_backed(arena, spans, stats);
    if (tier == HostTier::pinned) {
      flush_pending_pinned_access(stats, out_deferred);
    }
  } catch (...) {
    for (auto it = spans.rbegin(); it != spans.rend(); ++it) (void)arena.pool->free(*it);
    try {
      (void)arena.pool->trim_to(mapped_before);
      (void)arena.pool->trim_to(arena.va_bytes);
    } catch (...) {
    }
    arena.pending_access_granules.clear();
    arena.in_op = false;
    arena.active_stats = prev_stats;
    throw;
  }
  arena.in_op = false;
  arena.active_stats = prev_stats;
  return spans;
}

HostSpan ObjectTable::alloc_host_span_one(size_t want_bytes, HostTier tier, HostSpanLifetime lifetime, uint32_t tag,
                                          VmmStats* stats, std::vector<PinnedAccessRange>* out_deferred) {
  std::vector<HostSpan> spans = alloc_host_span_batch({HostSpanRequest{want_bytes, lifetime, tag}}, tier, stats, out_deferred);
  return spans.empty() ? HostSpan{} : spans.front();
}

void ObjectTable::free_host_span(HostTier tier, const HostSpan& span) noexcept {
  if (!span.valid()) return;
  HostSpanArena& arena = span_arena_for(tier);
  if (arena.pool) (void)arena.pool->free(span);
}

void ObjectTable::release_all_host_span_arenas() noexcept {
  for (auto& rec : objects_) {
    if (rec.host_span_ptr) {
      rec.host_span = HostSpan{};
      rec.host_span_ptr = nullptr;
      rec.host_span_base = nullptr;
      rec.host_tier = HostTier::none;
      rec.host_valid.clear();
    }
  }
  auto teardown = [&](HostSpanArena& arena) {
    arena.active_stats = nullptr;
    arena.pending_access_granules.clear();
    arena.pool.reset();  // ~HostSpanPool invokes unmap_chunk top-down for every mapped chunk
    if (arena.va_base && arena.va_bytes > 0) {
      if (arena.tier == HostTier::pinned) {
        (void)vmm::driver().free_va(arena.va_base, arena.va_bytes);
      } else {
        PageablePool::free_va(reinterpret_cast<uint8_t*>(arena.va_base), arena.va_bytes);
      }
    }
    arena.va_base = 0;
    arena.va_bytes = 0;
    arena.backed_bytes = 0;
    arena.pinned_handles.clear();
    arena.pageable_committed.clear();
    arena.pageable_ws_locked.clear();
  };
  teardown(pinned_span_);
  teardown(pageable_span_);
}

void ObjectTable::ensure_pageable_backing_range(ObjectRecord& rec, size_t offset, size_t bytes) {
  const size_t gran = pageable_pool_->granule();
  const size_t first_g = offset / gran;
  const size_t end_g = (offset + bytes + gran - 1) / gran;
  if (rec.pageable_granules.size() < end_g) {
    rec.pageable_granules.resize(rec.va_bytes / gran, 0);
    rec.pageable_ws_locked.resize(rec.va_bytes / gran, 0);
  }
  std::vector<size_t> missing;
  for (size_t g = first_g; g < end_g; ++g) {
    if (!rec.pageable_granules[g]) missing.push_back(g);
  }
  if (missing.empty()) {
    rec.host_tier = HostTier::pageable;
    return;
  }
  if (!rec.pageable_va) {
    rec.pageable_va = PageablePool::reserve_va(rec.va_bytes);
    rec.pageable_va_bytes = rec.va_bytes;
  }
  PageableGranuleBacking pb{pageable_pool_, rec.pageable_va, &rec.pageable_granules, &rec.pageable_ws_locked,
                            &rec.pageable_committed_bytes};
  pageable_commit_slots(pb, missing);
  rec.host_tier = HostTier::pageable;
}

void ObjectTable::release_pageable_backing(ObjectRecord& rec) noexcept {
  if (!rec.pageable_va || rec.pageable_committed_bytes == 0) return;
  PageableGranuleBacking pb{pageable_pool_, rec.pageable_va, &rec.pageable_granules, &rec.pageable_ws_locked,
                            &rec.pageable_committed_bytes};
  (void)pageable_decommit_range(pb, 0, rec.pageable_granules.size());
}

void ObjectTable::ensure_host_backing_range(int id, size_t offset, size_t bytes, VmmStats* stats) {
  const auto& rec = get(id);
  ensure_host_backing_range(id, offset, bytes, rec.effective_host_tier(), stats);
}

void ObjectTable::apply_pinned_arena_access(const PinnedAccessRange& range, VmmStats* stats) {
  if (!pinned_span_.va_base || range.end_g <= range.first_g) return;
  const size_t gran = pinned_span_.granule;
  const size_t run_g = range.end_g - range.first_g;
  const auto t0 = vmm::Clock::now();
  try {
    vmm::access(pinned_span_.va_base + range.first_g * gran, run_g * gran, host_pool_.device(), /*cpu=*/true);
  } catch (...) {
    VmmGranuleBacking vb{&host_pool_, pinned_span_.va_base, &pinned_span_.pinned_handles, &pinned_span_.backed_bytes,
                         /*cpu_access=*/true, nullptr, nullptr};
    std::vector<size_t> slots;
    slots.reserve(run_g);
    for (size_t g = range.first_g; g < range.end_g; ++g) slots.push_back(g);
    vmm_rollback_unaccessed_slots(vb, slots.data(), slots.size());
    throw;
  }
  if (stats) {
    stats->access_calls += 1;
    stats->access_granules += run_g;
    stats->access_ms += vmm::elapsed_ms(t0);
  }
}

void ObjectTable::ensure_host_backing_batch(const std::vector<std::pair<int, size_t>>& items, HostTier tier,
                                            VmmStats* stats,
                                            std::vector<PinnedAccessRange>* out_deferred_access) {
  if (items.empty()) return;
  if (tier != HostTier::pinned && tier != HostTier::pageable) {
    for (const auto& [id, bytes] : items) ensure_host_backing(id, bytes, tier, stats);
    return;
  }
  std::vector<int> batch_ids;
  std::vector<HostSpanRequest> reqs;
  batch_ids.reserve(items.size());
  reqs.reserve(items.size());
  for (const auto& [id, bytes] : items) {
    const auto& rec = get(id);
    if (bytes == 0) continue;
    if (uses_host_span_pool(rec) && !rec.has_host_backing()) {
      const HostSpanLifetime lt = host_span_lifetime_for(rec);
      const size_t need =
          (lt == HostSpanLifetime::persistent) ? std::max(rec.logical_bytes, bytes)
                                               : std::max(bytes, rec.host_scratch_hint_bytes);
      batch_ids.push_back(id);
      reqs.push_back(HostSpanRequest{need, lt, uint32_t(rec.kind)});
    } else {
      ensure_host_backing(id, bytes, tier, stats);
    }
  }
  if (reqs.empty()) return;
  const std::vector<HostSpan> spans = alloc_host_span_batch(reqs, tier, stats, out_deferred_access);
  const HostSpanArena& arena = span_arena_for(tier);
  for (size_t i = 0; i < batch_ids.size(); ++i) {
    auto& rec = change(batch_ids[i]);
    rec.host_span = spans[i];
    rec.host_span_ptr = reinterpret_cast<uint8_t*>(arena.va_base + spans[i].offset);
    rec.host_span_base = reinterpret_cast<const uint8_t*>(arena.va_base);
    rec.host_tier = tier;
  }
}

void ObjectTable::map_host_granule_slots(ObjectRecord& rec, const std::vector<size_t>& slots, VmmStats* stats) {
  if (slots.empty()) return;
  const size_t gran = host_pool_.granule();
  if (!rec.host_va) rec.host_va = alloc_object_va(rec.va_bytes);
  const size_t need_bytes = slots.size() * gran;
  const size_t created = host_pool_.created_bytes();
  const size_t lent = host_pool_.lent_bytes();
  const size_t avail_idle = created > lent ? (created - lent) : 0;
  if (avail_idle < need_bytes) (void)reclaim_host_span_pool(HostTier::pinned, need_bytes - avail_idle, stats);
  VmmGranuleBacking hb{&host_pool_, rec.host_va, &rec.host_granules, &rec.host_mapped_bytes, /*cpu_access=*/true,
                       nullptr, nullptr};
  vmm_map_slots(hb, slots, stats, "mapping pinned host backing");
}

void ObjectTable::unmap_all_host_granules(ObjectRecord& rec, VmmStats* stats) {
  if (!rec.host_va || rec.host_mapped_bytes == 0) return;
  VmmGranuleBacking hb{&host_pool_, rec.host_va, &rec.host_granules, &rec.host_mapped_bytes, /*cpu_access=*/true,
                       nullptr, nullptr};
  (void)vmm_unmap_range(hb, 0, rec.host_granules.size(), stats, /*strict=*/true, "unmapping pinned host backing");
}

void ObjectTable::ensure_host_backing_range(int id, size_t offset, size_t bytes, HostTier tier, VmmStats* stats) {
  auto& rec = change(id);
  if (bytes == 0) return;
  if (tier == HostTier::none) {
    throw std::invalid_argument("paged ObjectTable::ensure_host_backing_range: HostTier::none requested for " +
                                rec.name);
  }
  check_range(rec, offset, bytes, "ensure_host_backing_range");
  if (rec.has_host_backing() && rec.host_tier != HostTier::none && rec.host_tier != tier) {
    throw std::logic_error("paged ObjectTable::ensure_host_backing_range: object '" + rec.name +
                           "' is already backed in another host tier (call release_host_backing or "
                           "retier_host_backing first)");
  }

  if (uses_host_span_pool(rec)) {
    const HostSpanLifetime lt = host_span_lifetime_for(rec);
    const size_t need_end = offset + bytes;
    if (rec.host_span_ptr) {
      if (need_end <= rec.host_span.bytes) return;
      // Grow span atomically (alloc larger -> copy valid ranges -> free old span).
      const HostSpan old_span = rec.host_span;
      const uint8_t* const old_ptr = rec.host_span_ptr;
      const HostSpan new_span = alloc_host_span_one(std::max(need_end, rec.host_scratch_hint_bytes), tier, lt,
                                                    uint32_t(rec.kind), stats);
      const HostSpanArena& arena = span_arena_for(tier);
      uint8_t* const new_ptr = reinterpret_cast<uint8_t*>(arena.va_base + new_span.offset);
      for (const auto& [lo, hi] : rec.host_valid) {
        if (hi > lo) std::memcpy(new_ptr + lo, old_ptr + lo, hi - lo);
      }
      free_host_span(tier, old_span);
      rec.host_span = new_span;
      rec.host_span_ptr = new_ptr;
      rec.host_span_base = reinterpret_cast<const uint8_t*>(arena.va_base);
      return;
    }
    const size_t want = (lt == HostSpanLifetime::persistent) ? std::max(rec.logical_bytes, need_end)
                                                             : std::max(need_end, rec.host_scratch_hint_bytes);
    const HostSpan span = alloc_host_span_one(want, tier, lt, uint32_t(rec.kind), stats);
    const HostSpanArena& arena = span_arena_for(tier);
    rec.host_span = span;
    rec.host_span_ptr = reinterpret_cast<uint8_t*>(arena.va_base + span.offset);
    rec.host_span_base = reinterpret_cast<const uint8_t*>(arena.va_base);
    rec.host_tier = tier;
    return;
  }

  // Sparse persistent KV / draft / recurrent_state: dedicated per-object host_va or pageable_va.
  if (tier == HostTier::pageable) {
    ensure_pageable_backing_range(rec, offset, bytes);
    return;
  }
  const size_t gran = host_pool_.granule();
  const size_t first_g = offset / gran;
  const size_t end_g = (offset + bytes + gran - 1) / gran;
  std::vector<size_t> need_slots;
  for (size_t g = first_g; g < end_g; ++g) {
    if (!rec.host_granules[g]) need_slots.push_back(g);
  }
  map_host_granule_slots(rec, need_slots, stats);
  rec.host_tier = HostTier::pinned;
}

void ObjectTable::retier_host_backing(int id, HostTier dst_tier, VmmStats* stats,
                                      const std::function<void(uint8_t*, const uint8_t*, size_t)>& copy_fn) {
  auto do_copy = [&](uint8_t* dst, const uint8_t* src, size_t n) {
    if (copy_fn) copy_fn(dst, src, n);
    else std::memcpy(dst, src, n);
  };
  auto& rec = change(id);
  if (dst_tier == HostTier::none) {
    release_host_backing(id, stats);
    return;
  }
  if (!rec.has_host_backing()) {
    const size_t len = rec.logical_bytes > 0 ? rec.logical_bytes : rec.va_bytes;
    if (len > 0) ensure_host_backing_range(id, 0, len, dst_tier, stats);
    return;
  }
  if (rec.host_tier == dst_tier) return;

  const auto saved_valid = rec.host_valid;
  const uint8_t* const old_ptr = rec.host_ptr();
  size_t max_end = rec.logical_bytes;
  for (const auto& [lo, hi] : saved_valid) max_end = std::max(max_end, hi);

  if (rec.host_span_ptr) {
    const HostTier old_tier = rec.host_tier;
    const HostSpan old_span = rec.host_span;
    const HostSpan new_span = alloc_host_span_one(std::max(max_end, old_span.requested), dst_tier, old_span.lifetime,
                                                  old_span.tag, stats);
    const HostSpanArena& dst_arena = span_arena_for(dst_tier);
    uint8_t* const new_ptr = reinterpret_cast<uint8_t*>(dst_arena.va_base + new_span.offset);
    for (const auto& [lo, hi] : saved_valid) {
      if (hi > lo) do_copy(new_ptr + lo, old_ptr + lo, hi - lo);
    }
    free_host_span(old_tier, old_span);
    rec.host_span = new_span;
    rec.host_span_ptr = new_ptr;
    rec.host_span_base = reinterpret_cast<const uint8_t*>(dst_arena.va_base);
    rec.host_tier = dst_tier;
    rec.host_valid = saved_valid;
    return;
  }

  // Sparse per-object VA backing (KV/state): allocate target tier first (atomic on OOM), copy, then release old tier.
  const HostTier old_tier = rec.host_tier;
  if (dst_tier == HostTier::pinned) {
    const size_t gran = host_pool_.granule();
    std::vector<std::pair<size_t, size_t>> ranges = saved_valid;
    if (ranges.empty() && max_end > 0) ranges.push_back({0, max_end});
    std::vector<size_t> need_slots;
    for (const auto& [lo, hi] : ranges) {
      if (hi <= lo) continue;
      const size_t g0 = lo / gran;
      const size_t g1 = (hi + gran - 1) / gran;
      for (size_t g = g0; g < g1; ++g) {
        if (!rec.host_granules[g]) need_slots.push_back(g);
      }
    }
    std::sort(need_slots.begin(), need_slots.end());
    need_slots.erase(std::unique(need_slots.begin(), need_slots.end()), need_slots.end());
    map_host_granule_slots(rec, need_slots, stats);
    uint8_t* const dst_ptr = reinterpret_cast<uint8_t*>(rec.host_va);
    for (const auto& [lo, hi] : saved_valid) {
      if (hi > lo) do_copy(dst_ptr + lo, old_ptr + lo, hi - lo);
    }
    if (old_tier == HostTier::pageable) release_pageable_backing(rec);
    rec.host_tier = HostTier::pinned;
    rec.host_valid = saved_valid;
  } else {
    std::vector<std::pair<size_t, size_t>> ranges = saved_valid;
    if (ranges.empty() && max_end > 0) ranges.push_back({0, max_end});
    try {
      for (const auto& [lo, hi] : ranges) {
        if (hi > lo) ensure_pageable_backing_range(rec, lo, hi - lo);
      }
    } catch (...) {
      release_pageable_backing(rec);
      rec.host_tier = old_tier;
      throw;
    }
    for (const auto& [lo, hi] : saved_valid) {
      if (hi > lo) do_copy(rec.pageable_va + lo, old_ptr + lo, hi - lo);
    }
    unmap_all_host_granules(rec, stats);
    rec.host_tier = HostTier::pageable;
    rec.host_valid = saved_valid;
  }
}

void ObjectTable::retier_host_backing_batch(const std::vector<int>& ids, HostTier dst_tier, VmmStats* stats,
                                            const std::function<void(const HostCopySpan*, size_t)>& batch_copy,
                                            size_t max_batch_bytes) {
  if (ids.empty()) return;
  if (dst_tier == HostTier::none || !batch_copy) {
    for (int id : ids) retier_host_backing(id, dst_tier, stats);
    return;
  }
  auto single_copy = [&](uint8_t* dst, const uint8_t* src, size_t n) {
    HostCopySpan sp{dst, src, n};
    batch_copy(&sp, 1);
  };
  struct PendingSpan {
    int id = -1;
    HostTier old_tier = HostTier::none;
    HostSpan old_span{};
    const uint8_t* old_ptr = nullptr;
    size_t want = 0;
    std::vector<std::pair<size_t, size_t>> saved_valid;
  };
  std::vector<PendingSpan> wave;
  size_t wave_bytes = 0;
  const size_t limit = std::max<size_t>(max_batch_bytes, size_t(16) << 20);

  auto flush_wave = [&]() {
    if (wave.empty()) return;
    std::vector<HostSpanRequest> reqs;
    reqs.reserve(wave.size());
    for (const auto& item : wave) {
      reqs.push_back(HostSpanRequest{item.want, item.old_span.lifetime, item.old_span.tag});
    }
    const std::vector<HostSpan> new_spans = alloc_host_span_batch(reqs, dst_tier, stats);
    const HostSpanArena& dst_arena = span_arena_for(dst_tier);
    std::vector<HostCopySpan> copy_spans;
    copy_spans.reserve(wave.size());
    for (size_t i = 0; i < wave.size(); ++i) {
      uint8_t* const dst_ptr = reinterpret_cast<uint8_t*>(dst_arena.va_base + new_spans[i].offset);
      for (const auto& [lo, hi] : wave[i].saved_valid) {
        if (hi > lo) copy_spans.push_back(HostCopySpan{dst_ptr + lo, wave[i].old_ptr + lo, hi - lo});
      }
    }
    if (!copy_spans.empty()) batch_copy(copy_spans.data(), copy_spans.size());
    size_t freed_pg = 0;
    for (size_t i = 0; i < wave.size(); ++i) {
      const auto& item = wave[i];
      free_host_span(item.old_tier, item.old_span);
      if (item.old_tier == HostTier::pageable) freed_pg += item.old_span.bytes;
      auto& rec = change(item.id);
      rec.host_span = new_spans[i];
      rec.host_span_ptr = reinterpret_cast<uint8_t*>(dst_arena.va_base + new_spans[i].offset);
      rec.host_span_base = reinterpret_cast<const uint8_t*>(dst_arena.va_base);
      rec.host_tier = dst_tier;
      rec.host_valid = item.saved_valid;
    }
    if (freed_pg > 0) (void)reclaim_host_span_pool(HostTier::pageable, freed_pg);
    wave.clear();
    wave_bytes = 0;
  };

  for (int id : ids) {
    const auto& rec = get(id);
    if (!rec.has_host_backing() || rec.host_tier == dst_tier) {
      if (rec.host_tier != dst_tier) {
        flush_wave();
        retier_host_backing(id, dst_tier, stats, single_copy);
      }
      continue;
    }
    if (!rec.host_span_ptr) {
      flush_wave();
      retier_host_backing(id, dst_tier, stats, single_copy);
      continue;
    }
    size_t max_end = rec.logical_bytes;
    for (const auto& [lo, hi] : rec.host_valid) max_end = std::max(max_end, hi);
    PendingSpan p;
    p.id = id;
    p.old_tier = rec.host_tier;
    p.old_span = rec.host_span;
    p.old_ptr = rec.host_span_ptr;
    p.want = std::max(max_end, rec.host_span.requested);
    p.saved_valid = rec.host_valid;
    wave_bytes += p.want;
    wave.push_back(std::move(p));
    if (wave_bytes >= limit) flush_wave();
  }
  flush_wave();
}

void ObjectTable::release_host_backing(int id, VmmStats* stats) {
  auto& rec = change(id);
  if (rec.host_span_ptr) {
    free_host_span(rec.host_tier, rec.host_span);
    rec.host_span = HostSpan{};
    rec.host_span_ptr = nullptr;
    rec.host_span_base = nullptr;
    rec.host_tier = HostTier::none;
    rec.host_valid.clear();
    return;
  }
  if (rec.pageable_committed_bytes > 0) release_pageable_backing(rec);
  unmap_all_host_granules(rec, stats);
  rec.host_tier = HostTier::none;
  rec.host_valid.clear();
}

void ObjectTable::release_host_granule_range(int id, size_t offset, size_t bytes, VmmStats* stats) {
  auto& rec = change(id);
  if (bytes == 0) return;
  check_range(rec, offset, bytes, "release_host_granule_range");
  if (rec.host_span_ptr) {
    if (offset == 0 && bytes >= rec.logical_bytes) release_host_backing(id, stats);
    return;
  }
  const size_t gran = device_pool_.granule();
  if ((offset % gran) != 0) {
    throw std::invalid_argument("paged ObjectTable::release_host_granule_range: offset must be granule-aligned");
  }
  const size_t first_g = offset / gran;
  const size_t end_g = std::min((offset + bytes + gran - 1) / gran, rec.va_bytes / gran);
  if (rec.host_tier == HostTier::pageable && rec.pageable_va && rec.pageable_committed_bytes > 0) {
    PageableGranuleBacking pb{pageable_pool_, rec.pageable_va, &rec.pageable_granules, &rec.pageable_ws_locked,
                              &rec.pageable_committed_bytes};
    (void)pageable_decommit_range(pb, first_g, end_g);
    subtract_interval(rec.host_valid, offset, offset + bytes);
    if (rec.pageable_committed_bytes == 0) rec.host_tier = HostTier::none;
    return;
  }
  if (rec.host_va && rec.host_mapped_bytes > 0) {
    VmmGranuleBacking hb{&host_pool_, rec.host_va, &rec.host_granules, &rec.host_mapped_bytes, /*cpu_access=*/true,
                         nullptr, nullptr};
    (void)vmm_unmap_range(hb, first_g, end_g, stats, /*strict=*/true, "unmapping pinned host granule range");
    subtract_interval(rec.host_valid, offset, offset + bytes);
    if (rec.host_mapped_bytes == 0) rec.host_tier = HostTier::none;
  }
}

size_t ObjectTable::lock_pageable_working_set(size_t lock_budget, WorkingSetFloorResult* out_floor) {
  if (out_floor) *out_floor = {};
  if (lock_budget == 0) return 0;
  size_t already_locked = 0;
  const size_t gran = pageable_pool_->granule();
  for (const auto& rec : objects_) {
    if (!rec.active || rec.pageable_ws_locked.empty()) continue;
    for (uint8_t b : rec.pageable_ws_locked)
      if (b) already_locked += gran;
  }
  for (uint8_t b : pageable_span_.pageable_ws_locked)
    if (b) already_locked += pageable_span_.granule;

  const size_t floor_target = already_locked + lock_budget + (size_t(256) << 20);
  const WorkingSetFloorResult fl = set_working_set_floor(floor_target);
  if (out_floor) *out_floor = fl;
  if (!fl.ok) return 0;

  size_t locked = 0;
  for (auto& rec : objects_) {
    if (!rec.active || rec.pageable_committed_bytes == 0) continue;
    PageableGranuleBacking pb{pageable_pool_, rec.pageable_va, &rec.pageable_granules, &rec.pageable_ws_locked,
                              &rec.pageable_committed_bytes};
    pageable_lock_working_set(pb, locked, lock_budget);
  }
  if (pageable_span_.va_base && pageable_span_.backed_bytes > 0) {
    PageableGranuleBacking pb{pageable_pool_, reinterpret_cast<uint8_t*>(pageable_span_.va_base),
                              &pageable_span_.pageable_committed, &pageable_span_.pageable_ws_locked,
                              &pageable_span_.backed_bytes};
    pageable_lock_working_set(pb, locked, lock_budget);
  }
  return locked;
}

void ObjectTable::for_each_readable_expert_host_run(
    const std::function<void(const uint8_t* base, size_t bytes)>& fn) const {
  if (!fn) return;
  if (pinned_span_.va_base && pinned_span_.backed_bytes > 0) {
    for_each_backed_run(pinned_span_.va_base, pinned_span_.granule, pinned_span_.pinned_handles, fn);
  }
  if (pageable_span_.va_base && pageable_span_.backed_bytes > 0) {
    for_each_backed_run(pageable_span_.va_base, pageable_span_.granule, pageable_span_.pageable_committed, fn);
  }
}

size_t ObjectTable::pinned_span_free_bytes() const noexcept {
  if (!pinned_span_.pool || pinned_span_.backed_bytes == 0) return 0;
  const size_t gran = pinned_span_.granule;
  size_t free_backed = 0;
  for (const auto& [lo, len] : pinned_span_.pool->free_spans()) {
    const size_t hi = lo + len;
    const size_t g0 = lo / gran;
    const size_t g1 = (hi + gran - 1) / gran;
    for (size_t g = g0; g < g1 && g < pinned_span_.pinned_handles.size(); ++g) {
      if (pinned_span_.pinned_handles[g] != 0) {
        const size_t glo = std::max(lo, g * gran);
        const size_t ghi = std::min(hi, (g + 1) * gran);
        free_backed += ghi - glo;
      }
    }
  }
  return free_backed;
}

size_t ObjectTable::pinned_span_idle_bytes() const noexcept {
  return count_idle_span_bytes(pinned_span_.pool.get(), pinned_span_.granule, pinned_span_.backed_bytes,
                               pinned_span_.pinned_handles);
}

size_t ObjectTable::pageable_span_idle_bytes() const noexcept {
  return count_idle_span_bytes(pageable_span_.pool.get(), pageable_span_.granule, pageable_span_.backed_bytes,
                               pageable_span_.pageable_committed);
}

size_t ObjectTable::weight_pinned_host_bytes() const { return pinned_span_.persistent_live_bytes(); }

size_t ObjectTable::weight_pageable_host_bytes() const { return pageable_span_.persistent_live_bytes(); }

void ObjectTable::set_host_scratch_hint(int id, size_t bytes) { change(id).host_scratch_hint_bytes = bytes; }

void ObjectTable::prewarm_transient_pinned_scratch(size_t target_bytes, VmmStats* stats) {
  if (target_bytes == 0) return;
  const HostSpan s = alloc_host_span_one(target_bytes, HostTier::pinned, HostSpanLifetime::transient,
                                         uint32_t(ObjectClass::row_result), stats);
  free_host_span(HostTier::pinned, s);
}

namespace {
// The caller enforces the mapping mode. Only newly mapped pages participate in rollback.
void acquire_device_granules(PagePool& pool, ObjectRecord& rec, size_t first_g, size_t end_g, VmmStats* stats) {
  const size_t gran = pool.granule();
  std::vector<size_t> missing, rested;
  for (size_t g = first_g; g < end_g; ++g) {
    if (rec.device_granules[g]) continue;
    // The slot's granule at rest, where the pool still holds it: mapped and accessible as rest_device left it.
    const uint64_t h = g < rec.device_rest.size() ? std::exchange(rec.device_rest[g], 0) : 0;
    if (h && pool.take_at_rest(h, rec.device_va + g * gran)) {
      rec.device_granules[g] = h;
      rec.mapped_bytes += gran;
      rested.push_back(g);
    } else {
      missing.push_back(g);
    }
  }
  if (!missing.empty()) {
    VmmGranuleBacking db{&pool, rec.device_va, &rec.device_granules, &rec.mapped_bytes, /*cpu_access=*/false,
                         &rec.device_refs, nullptr};
    try {
      vmm_map_slots(db, missing, stats, "mapping device pages");
    } catch (...) {
      // Only newly mapped pages roll back there; the ones taken from rest go back to it.
      std::vector<PagePool::Mapped> back;
      for (size_t g : rested) back.push_back({rec.device_granules[g], rec.device_va + g * gran});
      pool.give_back_at_rest(back);
      for (size_t g : rested) {
        rec.device_rest[g] = std::exchange(rec.device_granules[g], 0);
        rec.mapped_bytes -= gran;
      }
      throw;
    }
  }
  for (size_t g = first_g; g < end_g; ++g) {
    rec.device_refs[g] += 1;
  }
}

void unmap_device_run(PagePool& pool, ObjectRecord& rec, size_t first, size_t end, VmmStats* stats) {
  VmmGranuleBacking db{&pool, rec.device_va, &rec.device_granules, &rec.mapped_bytes, /*cpu_access=*/false,
                       &rec.device_refs, nullptr};
  (void)vmm_unmap_run(db, first, end, stats, /*strict=*/true, "unmapping device pages");
}
}  // namespace

void ObjectTable::force_unmap_granule_range(ObjectRecord& rec, size_t first_g, size_t end_g, VmmStats* stats) {
  VmmGranuleBacking db{&device_pool_, rec.device_va, &rec.device_granules, &rec.mapped_bytes, /*cpu_access=*/false,
                       &rec.device_refs, nullptr};
  (void)vmm_unmap_range(db, first_g, end_g, stats, /*strict=*/true, "unmapping device pages");
}

void ObjectTable::acquire_device_range(int id, size_t offset, size_t bytes, VmmStats* stats) {
  auto& rec = change(id);
  if (bytes == 0) return;
  const MappedBytesScope mapped(*this, rec);
  check_range(rec, offset, bytes, "acquire_device_range");
  if (rec.map_mode == DeviceMapMode::whole_prefix) {
    throw std::logic_error("paged ObjectTable::acquire_device_range: object '" + rec.name +
                           "' is mapped as a whole prefix (map_device); interval acquires may not mix with it");
  }
  if (rec.is_pool_resident()) {
    throw std::logic_error("paged ObjectTable::acquire_device_range: object '" + rec.name +
                           "' is bound in the shared phase pool; cannot mix fixed-VA mapping with pool residency");
  }

  const size_t gran = device_pool_.granule();
  const size_t first_g = offset / gran;
  const size_t end_g = (offset + bytes + gran - 1) / gran;

  acquire_device_granules(device_pool_, rec, first_g, end_g, stats);
  rec.map_mode = DeviceMapMode::interval;
}

void ObjectTable::release_device_range(int id, size_t offset, size_t bytes, VmmStats* stats) {
  auto& rec = change(id);
  if (bytes == 0) return;
  const MappedBytesScope mapped(*this, rec);
  check_range(rec, offset, bytes, "release_device_range");

  const size_t gran = device_pool_.granule();
  const size_t first_g = offset / gran;
  const size_t end_g = (offset + bytes + gran - 1) / gran;

  // Two-phase: verify every granule in the range is currently held before unmapping any.
  for (size_t g = first_g; g < end_g; ++g) {
    if (rec.device_refs[g] == 0 || !rec.device_granules[g]) {
      throw std::logic_error("paged ObjectTable::release_device_range: granule " + std::to_string(g) +
                             " is not mapped for " + rec.name);
    }
  }

  size_t g = first_g;
  while (g < end_g) {
    if (rec.device_refs[g] > 1) {
      rec.device_refs[g] -= 1;
      ++g;
      continue;
    }
    // Contiguous run of granules dropping 1 -> 0: batch into one cuMemUnmap call.
    const size_t run_start = g;
    while (g < end_g && rec.device_refs[g] == 1) {
      ++g;
    }
    unmap_device_run(device_pool_, rec, run_start, g, stats);
  }

  if (rec.mapped_bytes == 0) rec.map_mode = DeviceMapMode::none;
}

void ObjectTable::map_device(int id, size_t target_bytes, VmmStats* stats) {
  auto& rec = change(id);
  const MappedBytesScope mapped(*this, rec);
  const size_t gran = device_pool_.granule();
  const size_t target = vmm::round_up(target_bytes, gran);
  if (target > rec.va_bytes) {
    throw std::out_of_range("paged ObjectTable: target bytes (" + std::to_string(target) +
                            ") exceed reserved VA (" + std::to_string(rec.va_bytes) + ") for " + rec.name);
  }
  const size_t target_g = target / gran;

  if (rec.map_mode == DeviceMapMode::interval) {
    throw std::logic_error("paged ObjectTable::map_device: object '" + rec.name +
                           "' is mapped as refcounted intervals (acquire_device_range); whole-prefix mapping may "
                           "not mix with it");
  }

  // Current prefix length. Sound only because the mode guard above keeps interval mappings off this object: in
  // whole-prefix (or unmapped) mode every mapped granule lies in [0, cur_g).
  const size_t cur_g = rec.mapped_bytes / gran;
  if (target_g == cur_g) {
    // Verify prefix actually occupies [0, cur_g) (no holes); if exact match, zero driver calls!
    bool contiguous = true;
    for (size_t g = 0; g < cur_g; ++g) {
      if (!rec.device_granules[g]) {
        contiguous = false;
        break;
      }
    }
    if (contiguous) {
      if (target_g > 0) rec.map_mode = DeviceMapMode::whole_prefix;
      return;
    }
    throw std::logic_error("paged ObjectTable::map_device: prefix of '" + rec.name + "' has holes");
  }

  if (target_g > cur_g) {
    // Grow only the missing suffix. Its references start at one, and the retained prefix is untouched.
    acquire_device_granules(device_pool_, rec, cur_g, target_g, stats);
    rec.map_mode = DeviceMapMode::whole_prefix;
    return;
  }

  // Delta shrink: unmap strictly [target_g, cur_g); retained prefix [0, target_g) is NEVER discarded or remapped.
  force_unmap_granule_range(rec, target_g, cur_g, stats);
  rec.map_mode = target_g > 0 ? DeviceMapMode::whole_prefix : DeviceMapMode::none;
}

void ObjectTable::unmap_device(int id, VmmStats* stats) {
  auto& rec = change(id);
  const MappedBytesScope mapped(*this, rec);
  // Teardown path for either mode: force-unmap every mapped granule and clear refcounts.
  force_unmap_granule_range(rec, 0, rec.device_granules.size(), stats);
  rec.map_mode = DeviceMapMode::none;
}

void ObjectTable::rest_device(int id) {
  auto& rec = change(id);
  const MappedBytesScope mapped(*this, rec);
  const size_t gran = device_pool_.granule();
  std::vector<PagePool::Mapped> rest;
  for (size_t g = 0; g < rec.device_granules.size(); ++g) {
    if (rec.device_granules[g]) rest.push_back({rec.device_granules[g], rec.device_va + g * gran});
  }
  if (!rest.empty()) {
    rec.device_rest.resize(rec.device_granules.size(), 0);
    device_pool_.give_back_at_rest(rest);
    for (size_t g = 0; g < rec.device_granules.size(); ++g) {
      if (!rec.device_granules[g]) continue;
      rec.device_rest[g] = std::exchange(rec.device_granules[g], 0);
      rec.device_refs[g] = 0;
    }
    rec.mapped_bytes = 0;
  }
  rec.map_mode = DeviceMapMode::none;
}

void ObjectTable::add_host_valid_range(int id, size_t offset, size_t bytes) {
  auto& rec = change(id);
  check_range(rec, offset, bytes, "add_host_valid_range");
  add_interval(rec.host_valid, offset, offset + bytes);
}

void ObjectTable::clear_host_valid_range(int id, size_t offset, size_t bytes) {
  if (bytes == 0) return;
  subtract_interval(change(id).host_valid, offset, offset + bytes);
}

void ObjectTable::clear_host_valid(int id) { change(id).host_valid.clear(); }

void ObjectTable::mark_dirty_range(int id, size_t offset, size_t bytes) {
  auto& rec = change(id);
  check_range(rec, offset, bytes, "mark_dirty_range");
  add_interval(rec.dirty_ranges, offset, offset + bytes);
}

void ObjectTable::clear_dirty_range(int id, size_t offset, size_t bytes) {
  auto& rec = change(id);
  subtract_interval(rec.dirty_ranges, offset, offset + bytes);
}

void ObjectTable::mark_dirty(int id, bool dirty) {
  auto& rec = change(id);
  if (!dirty) {
    rec.dirty_ranges.clear();
  } else {
    const size_t len = rec.logical_bytes > 0 ? rec.logical_bytes : rec.va_bytes;
    add_interval(rec.dirty_ranges, 0, len);
  }
}

void ObjectTable::ensure_stream_arena_audit() {
  if (!register_audit_ || !audit::on() || stream_arena_audit_token_) return;
  auto token = std::make_unique<int>(-1);
  const void* token_ptr = token.get();
  const audit::Scope scope("stream_arena", "streaming arena");
  audit::dynamic(token_ptr, "paged_stream_arena", [this]() -> size_t { return stream_arena_mapped_bytes_; });
  stream_arena_audit_token_ = std::move(token);
}

void ObjectTable::reserve_stream_arena_va(size_t va_bytes) {
  if (va_bytes == 0) return;
  const size_t gran = device_pool_.granule();
  size_t fr = 0, tot = 0;
  if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) {
    (void)cudaGetLastError();
    tot = 0;
  }
  // Virtual address space costs zero physical VRAM; reserving at least the full device VRAM once fixes the
  // DevicePool base VA permanently so pools grow/shrink in place without ever relocating live pointers.
  const size_t rounded = vmm::round_up(std::max<size_t>({va_bytes, tot, size_t(4) << 30}), gran);
  if (rounded <= stream_arena_va_bytes_) return;
  if (stream_arena_mapped_bytes_ > 0) {
    throw std::out_of_range(
        "paged ObjectTable::reserve_stream_arena_va: DevicePool VA is fixed once mapped (" +
        std::to_string(stream_arena_va_bytes_) + " B < requested " + std::to_string(rounded) + " B)");
  }
  give_back_stream_arena_held(std::numeric_limits<size_t>::max(), nullptr);  // nothing stays mapped in the old VA
  if (stream_arena_held_bytes() > 0) {
    throw std::runtime_error(
        "paged ObjectTable::reserve_stream_arena_va: the held streaming arena granules could not be unmapped");
  }
  if (stream_arena_va_ && stream_arena_va_bytes_ > 0) {
    vmm::driver().free_va(stream_arena_va_, stream_arena_va_bytes_);
  }
  stream_arena_va_ = vmm::reserve(rounded);
  stream_arena_va_bytes_ = rounded;
  stream_arena_granules_.assign(rounded / gran, 0);
}

void ObjectTable::ensure_stream_arena(size_t target_bytes, VmmStats* stats) {
  if (target_bytes == 0) return;
  const size_t gran = device_pool_.granule();
  const size_t target = vmm::round_up(target_bytes, gran);
  ensure_stream_arena_audit();
  if (target <= stream_arena_mapped_bytes_) return;  // already mapped large enough: 0 VMM calls
  {
    // The held granules first: mapped already.
    std::lock_guard<std::mutex> lock(stream_arena_held_mu_);
    const size_t take = std::min(target - stream_arena_mapped_bytes_, stream_arena_held_bytes_);
    if (take > 0) {
      device_pool_.take_held(take);
      stream_arena_held_bytes_ -= take;
      stream_arena_mapped_bytes_ += take;
    }
  }
  if (target <= stream_arena_mapped_bytes_) return;

  if (!stream_arena_va_) {
    reserve_stream_arena_va(target);
  }
  if (target > stream_arena_va_bytes_) {
    throw std::out_of_range("paged ObjectTable::ensure_stream_arena: requested " + std::to_string(target) +
                            " B exceeds fixed DevicePool VA reservation (" + std::to_string(stream_arena_va_bytes_) +
                            " B)");
  }

  const size_t cur_g = stream_arena_mapped_bytes_ / gran;
  const size_t target_g = target / gran;
  // Fast grow-in-place: map strictly [cur_g, target_g) with zero unmaps and a permanently fixed VA base.
  std::vector<size_t> slots;
  slots.reserve(target_g - cur_g);
  for (size_t g = cur_g; g < target_g; ++g) slots.push_back(g);
  VmmGranuleBacking sb{&device_pool_, stream_arena_va_, &stream_arena_granules_, &stream_arena_mapped_bytes_,
                       /*cpu_access=*/false, nullptr, nullptr};
  vmm_map_slots(sb, slots, stats, "mapping streaming arena");
}

void ObjectTable::shrink_stream_arena(size_t keep_mapped_bytes, VmmStats* stats) noexcept {
  const size_t gran = device_pool_.granule();
  const size_t keep = vmm::round_up(keep_mapped_bytes, gran);
  if (!stream_arena_va_ || keep >= stream_arena_mapped_bytes_) return;
  if (holds_for_pool_) {
    std::lock_guard<std::mutex> lock(stream_arena_held_mu_);
    const size_t past = stream_arena_mapped_bytes_ - keep;
    try {
      device_pool_.hold(past);
      stream_arena_mapped_bytes_ = keep;
      stream_arena_held_bytes_ += past;  // [keep, the held granules' end)
      return;
    } catch (...) {
    }
  }
  // Unmapped instead: the held granules past them go first, so that what stays mapped ends where the mapped bytes do.
  // Where they could not be unmapped, the arena stays as it is: the held run starts where the mapped bytes end.
  give_back_stream_arena_held(std::numeric_limits<size_t>::max(), stats);
  if (stream_arena_held_bytes() > 0) return;
  const size_t keep_g = keep / gran;
  const size_t cur_g = stream_arena_mapped_bytes_ / gran;
  VmmGranuleBacking sb{&device_pool_, stream_arena_va_, &stream_arena_granules_, &stream_arena_mapped_bytes_,
                       /*cpu_access=*/false, nullptr, nullptr};
  (void)vmm_unmap_run(sb, keep_g, cur_g, stats, /*strict=*/false, "unmapping streaming arena tail");
}

size_t ObjectTable::stream_arena_held_bytes() const {
  std::lock_guard<std::mutex> lock(stream_arena_held_mu_);
  return stream_arena_held_bytes_;
}

void ObjectTable::give_back_stream_arena_held(size_t need_bytes, VmmStats* stats) noexcept {
  std::lock_guard<std::mutex> lock(stream_arena_held_mu_);
  if (stream_arena_held_bytes_ == 0 || need_bytes == 0) return;
  const size_t gran = device_pool_.granule();
  const size_t held_g = stream_arena_held_bytes_ / gran;
  const size_t give_g = std::min(held_g, need_bytes / gran + (need_bytes % gran != 0 ? 1 : 0));
  const size_t end_g = (stream_arena_mapped_bytes_ + stream_arena_held_bytes_) / gran;
  device_pool_.unhold(give_g * gran);
  // The last ones: the held granules stay one run after the mapped bytes.
  VmmGranuleBacking sb{&device_pool_, stream_arena_va_, &stream_arena_granules_, &stream_arena_held_bytes_,
                       /*cpu_access=*/false, nullptr, nullptr};
  if (!vmm_unmap_run(sb, end_g - give_g, end_g, stats, /*strict=*/false, "giving back held streaming arena granules")) {
    try {
      device_pool_.hold(give_g * gran);  // still mapped, still held
    } catch (...) {
    }
  }
}

void ObjectTable::bind_arena_range(int id, size_t piece_offset, size_t bytes, size_t arena_offset) {
  auto& rec = change(id);
  if (bytes == 0) return;
  check_range(rec, piece_offset, bytes, "bind_arena_range");
  if (rec.mapped_bytes > 0) {
    throw std::logic_error("paged ObjectTable::bind_arena_range: object '" + rec.name +
                           "' has fixed-VA mapped pages; cannot mix fixed-VA mapping with streaming-arena binding");
  }
  if (rec.is_pool_resident()) {
    throw std::logic_error("paged ObjectTable::bind_arena_range: object '" + rec.name +
                           "' is bound in the shared phase pool; cannot mix pool residency with streaming-arena binding");
  }
  if (!stream_arena_va_ || arena_offset > stream_arena_mapped_bytes_ ||
      bytes > stream_arena_mapped_bytes_ - arena_offset) {
    throw std::out_of_range("paged ObjectTable::bind_arena_range: arena range [" + std::to_string(arena_offset) + ", " +
                            std::to_string(arena_offset + bytes) + ") exceeds mapped streaming arena (" +
                            std::to_string(stream_arena_mapped_bytes_) + " B) for " + rec.name);
  }
  // Runtime interval-overlap guard: no two simultaneously live streaming-arena bindings or active resident pool
  // bindings may share pool bytes. Checked in O(log N) via pool_spans_.
  const size_t new_end = arena_offset + bytes;
  auto check_conflict = [&](const std::map<size_t, PoolSpanEntry>::const_iterator& it) {
    if (arena_offset < it->second.end && it->first < new_end) {
      const auto& other = objects_[size_t(it->second.id)];
      if (it->second.is_resident) {
        throw std::logic_error("paged ObjectTable::bind_arena_range: arena range [" + std::to_string(arena_offset) +
                               ", " + std::to_string(new_end) + ") for '" + rec.name +
                               "' overlaps resident pool range [" + std::to_string(it->first) + ", " +
                               std::to_string(it->second.end) + ") of '" + other.name + "'");
      }
      throw std::logic_error("paged ObjectTable::bind_arena_range: arena range [" + std::to_string(arena_offset) +
                             ", " + std::to_string(new_end) + ") for '" + rec.name + "' overlaps live arena binding [" +
                             std::to_string(it->first) + ", " + std::to_string(it->second.end) + ") of '" + other.name +
                             "'");
    }
  };
  auto it = pool_spans_.lower_bound(arena_offset);
  if (it != pool_spans_.begin()) check_conflict(std::prev(it));
  if (it != pool_spans_.end()) check_conflict(it);
  rec.arena_bindings.push_back({piece_offset, bytes, arena_offset});
  pool_spans_.emplace_hint(it, arena_offset, PoolSpanEntry{new_end, id, false});
  ++pool_arena_span_count_;
  stream_arena_live_bytes_ += bytes;
}

void ObjectTable::unbind_arena_range(int id, size_t piece_offset, size_t bytes, size_t arena_offset) {
  auto& rec = change(id);
  if (bytes == 0) return;
  check_range(rec, piece_offset, bytes, "unbind_arena_range");

  // Prefer exact match (newest first), then split-range fallback for partial releases.
  const bool match_arena = arena_offset != ~size_t(0);
  for (auto it = rec.arena_bindings.rbegin(); it != rec.arena_bindings.rend(); ++it) {
    if (it->piece_offset == piece_offset && it->bytes == bytes &&
        (!match_arena || it->arena_offset == arena_offset)) {
      if (pool_spans_.erase(it->arena_offset) > 0 && pool_arena_span_count_ > 0) --pool_arena_span_count_;
      rec.arena_bindings.erase(std::next(it).base());
      stream_arena_live_bytes_ = stream_arena_live_bytes_ >= bytes ? (stream_arena_live_bytes_ - bytes) : 0;
      return;
    }
  }

  // Partial overlap subtraction on arena bindings (newest first).
  size_t remaining = bytes;
  const size_t rel_begin = piece_offset;
  const size_t rel_end = piece_offset + bytes;
  std::vector<ArenaBinding> next;
  next.reserve(rec.arena_bindings.size() + 1);
  for (auto it = rec.arena_bindings.rbegin(); it != rec.arena_bindings.rend(); ++it) {
    const ArenaBinding b = *it;
    const size_t b_begin = b.piece_offset;
    const size_t b_end = b.piece_offset + b.bytes;
    if (remaining == 0 || b_end <= rel_begin || b_begin >= rel_end) {
      next.push_back(b);
      continue;
    }
    const size_t ov_begin = std::max(b_begin, rel_begin);
    const size_t ov_end = std::min(b_end, rel_end);
    const size_t ov_len = ov_end - ov_begin;
    remaining = remaining >= ov_len ? (remaining - ov_len) : 0;
    if (b_begin < ov_begin) {
      next.push_back({b_begin, ov_begin - b_begin, b.arena_offset});
    }
    if (ov_end < b_end) {
      next.push_back({ov_end, b_end - ov_end, b.arena_offset + (ov_end - b_begin)});
    }
  }
  if (remaining > 0) {
    throw std::logic_error("paged ObjectTable::unbind_arena_range: range [" + std::to_string(piece_offset) + ", " +
                           std::to_string(piece_offset + bytes) + ") is not bound in streaming arena for " + rec.name);
  }
  for (const auto& b : rec.arena_bindings) {
    if (pool_spans_.erase(b.arena_offset) > 0 && pool_arena_span_count_ > 0) --pool_arena_span_count_;
  }
  rec.arena_bindings.assign(next.rbegin(), next.rend());
  for (const auto& b : rec.arena_bindings) {
    pool_spans_.emplace(b.arena_offset, PoolSpanEntry{b.arena_offset + b.bytes, id, false});
    ++pool_arena_span_count_;
  }
  stream_arena_live_bytes_ = stream_arena_live_bytes_ >= bytes ? (stream_arena_live_bytes_ - bytes) : 0;
}

void ObjectTable::clear_all_arena_bindings() noexcept {
  if (pool_arena_span_count_ == 0) return;  // each binding has its span
  for (auto& rec : objects_) {
    if (rec.arena_bindings.empty()) continue;
    if (is_weight_object_class(rec.kind)) ++weight_changes_;
    rec.arena_bindings.clear();
  }
  if (pool_resident_span_count_ == 0) {
    pool_spans_.clear();
  } else {
    for (auto it = pool_spans_.begin(); it != pool_spans_.end();) {
      if (!it->second.is_resident) it = pool_spans_.erase(it);
      else ++it;
    }
  }
  pool_arena_span_count_ = 0;
  stream_arena_live_bytes_ = 0;
}

void ObjectTable::bind_resident_pool_range(int id, size_t pool_offset, size_t bytes) {
  auto& rec = change(id);
  if (bytes == 0) return;
  if (rec.mapped_bytes > 0) {
    throw std::logic_error("paged ObjectTable::bind_resident_pool_range: object '" + rec.name +
                           "' has fixed-VA mapped pages; cannot mix fixed-VA mapping with shared pool residency");
  }
  if (!rec.arena_bindings.empty()) {
    throw std::logic_error("paged ObjectTable::bind_resident_pool_range: object '" + rec.name +
                           "' has active streaming-arena bindings");
  }
  if (!stream_arena_va_ || pool_offset > stream_arena_mapped_bytes_ ||
      bytes > stream_arena_mapped_bytes_ - pool_offset) {
    throw std::out_of_range("paged ObjectTable::bind_resident_pool_range: pool range [" + std::to_string(pool_offset) +
                            ", " + std::to_string(pool_offset + bytes) + ") exceeds mapped shared pool (" +
                            std::to_string(stream_arena_mapped_bytes_) + " B) for " + rec.name);
  }
  const size_t new_end = pool_offset + bytes;
  auto check_conflict = [&](const std::map<size_t, PoolSpanEntry>::const_iterator& it) {
    if (it->second.id == id) return;
    if (pool_offset < it->second.end && it->first < new_end) {
      const auto& other = objects_[size_t(it->second.id)];
      if (it->second.is_resident) {
        throw std::logic_error("paged ObjectTable::bind_resident_pool_range: pool range [" +
                               std::to_string(pool_offset) + ", " + std::to_string(new_end) + ") for '" + rec.name +
                               "' overlaps resident pool range [" + std::to_string(it->first) + ", " +
                               std::to_string(it->second.end) + ") of '" + other.name + "'");
      }
      throw std::logic_error("paged ObjectTable::bind_resident_pool_range: pool range [" + std::to_string(pool_offset) +
                             ", " + std::to_string(new_end) + ") for '" + rec.name + "' overlaps live arena binding [" +
                             std::to_string(it->first) + ", " + std::to_string(it->second.end) + ") of '" + other.name +
                             "'");
    }
  };
  auto it = pool_spans_.lower_bound(pool_offset);
  if (it != pool_spans_.begin()) check_conflict(std::prev(it));
  for (auto fit = it; fit != pool_spans_.end() && fit->first < new_end; ++fit) {
    check_conflict(fit);
  }
  if (rec.is_pool_resident()) {
    if (pool_spans_.erase(rec.resident_pool_offset) > 0 && pool_resident_span_count_ > 0) --pool_resident_span_count_;
    it = pool_spans_.lower_bound(pool_offset);
  }
  rec.resident_pool_offset = pool_offset;
  rec.resident_pool_bytes = bytes;
  pool_spans_.emplace_hint(it, pool_offset, PoolSpanEntry{new_end, id, true});
  ++pool_resident_span_count_;
}

void ObjectTable::unbind_resident_pool_range(int id) noexcept {
  if (id < 0 || size_t(id) >= objects_.size()) return;
  auto& rec = objects_[size_t(id)];
  if (rec.is_pool_resident()) {
    if (pool_spans_.erase(rec.resident_pool_offset) > 0 && pool_resident_span_count_ > 0) --pool_resident_span_count_;
    if (is_weight_object_class(rec.kind)) ++weight_changes_;
  }
  rec.resident_pool_offset = ObjectRecord::kNoPoolOffset;
  rec.resident_pool_bytes = 0;
}

void ObjectTable::clear_all_resident_pool_bindings() noexcept {
  ++weight_changes_;
  for (auto& rec : objects_) {
    rec.resident_pool_offset = ObjectRecord::kNoPoolOffset;
    rec.resident_pool_bytes = 0;
  }
  if (pool_resident_span_count_ > 0) {
    if (pool_arena_span_count_ == 0) {
      pool_spans_.clear();
    } else {
      for (auto it = pool_spans_.begin(); it != pool_spans_.end();) {
        if (it->second.is_resident) it = pool_spans_.erase(it);
        else ++it;
      }
    }
    pool_resident_span_count_ = 0;
  }
}

namespace {

bool resolve_arena_span(const ObjectRecord& rec, uintptr_t arena_va, size_t offset, size_t bytes,
                        uintptr_t* out_addr) {
  const auto& bindings = rec.arena_bindings;
  if (bindings.empty() || !arena_va) return false;
  if (bytes == 0) {
    for (const auto& b : bindings) {
      if (offset >= b.piece_offset && offset <= b.piece_offset + b.bytes) {
        *out_addr = arena_va + b.arena_offset + (offset - b.piece_offset);
        return true;
      }
    }
    return false;
  }
  const size_t target_end = offset + bytes;
  // Zero-allocation fast path: a single binding covers [offset, target_end).
  for (const auto& b : bindings) {
    if (b.piece_offset <= offset && b.piece_offset + b.bytes >= target_end) {
      *out_addr = arena_va + b.arena_offset + (offset - b.piece_offset);
      return true;
    }
  }
  if (bindings.size() == 1) return false;
  // Multi-binding contiguous cover with one consistent linear base (zero heap allocation).
  for (const auto& seed : bindings) {
    if (seed.piece_offset > offset || seed.piece_offset + seed.bytes <= offset) continue;
    const uintptr_t linear_base = arena_va + seed.arena_offset - seed.piece_offset;
    size_t covered = seed.piece_offset + seed.bytes;
    while (covered < target_end) {
      size_t best_end = covered;
      for (const auto& b : bindings) {
        const size_t b_end = b.piece_offset + b.bytes;
        if (b.piece_offset <= covered && b_end > best_end &&
            (arena_va + b.arena_offset - b.piece_offset) == linear_base) {
          best_end = b_end;
        }
      }
      if (best_end == covered) break;
      covered = best_end;
    }
    if (covered >= target_end) {
      *out_addr = linear_base + offset;
      return true;
    }
  }
  return false;
}

}  // namespace

uint8_t* ObjectTable::current_device_ptr(int id, size_t offset, size_t bytes) const {
  const auto& rec = get(id);
  if (!rec.arena_bindings.empty()) {
    uintptr_t addr = 0;
    if (!resolve_arena_span(rec, stream_arena_va_, offset, bytes, &addr)) {
      throw std::logic_error("paged ObjectTable::current_device_ptr: range [" + std::to_string(offset) + ", " +
                             std::to_string(offset + bytes) + ") is not contiguously bound in streaming arena for " +
                             rec.name);
    }
    return reinterpret_cast<uint8_t*>(addr);
  }
  if (rec.is_pool_resident()) {
    if (!stream_arena_va_ || offset > rec.resident_pool_bytes || bytes > rec.resident_pool_bytes - offset) {
      throw std::out_of_range("paged ObjectTable::current_device_ptr: range [" + std::to_string(offset) + ", " +
                              std::to_string(offset + bytes) + ") exceeds resident pool slot (" +
                              std::to_string(rec.resident_pool_bytes) + " B) for " + rec.name);
    }
    return reinterpret_cast<uint8_t*>(stream_arena_va_ + rec.resident_pool_offset + offset);
  }
  return rec.fixed_device_ptr() + offset;
}

uint8_t* ObjectTable::current_device_base_ptr(int id) const {
  const auto& rec = get(id);
  if (!rec.arena_bindings.empty()) {
    const auto& first = rec.arena_bindings.front();
    const uintptr_t base = stream_arena_va_ + first.arena_offset - first.piece_offset;
    for (size_t i = 1; i < rec.arena_bindings.size(); ++i) {
      const auto& b = rec.arena_bindings[i];
      if (stream_arena_va_ + b.arena_offset - b.piece_offset != base) {
        throw std::logic_error("paged ObjectTable::current_device_base_ptr: object '" + rec.name +
                               "' has non-contiguous arena bindings; use current_device_ptr(id, offset, bytes)");
      }
    }
    return reinterpret_cast<uint8_t*>(base);
  }
  if (rec.is_pool_resident() && stream_arena_va_) {
    return reinterpret_cast<uint8_t*>(stream_arena_va_ + rec.resident_pool_offset);
  }
  return rec.fixed_device_ptr();
}

bool ObjectTable::device_range_resident_or_bound(int id, size_t offset, size_t bytes) const {
  const auto& rec = get(id);
  if (bytes == 0) return true;
  if (!rec.arena_bindings.empty()) {
    uintptr_t unused = 0;
    return resolve_arena_span(rec, stream_arena_va_, offset, bytes, &unused);
  }
  if (rec.is_pool_resident()) {
    return stream_arena_va_ != 0 && offset <= rec.resident_pool_bytes && bytes <= rec.resident_pool_bytes - offset;
  }
  return rec.device_range_mapped(offset, bytes);
}

void ObjectTable::release_all_device(VmmStats* stats) {
  clear_all_arena_bindings();
  clear_all_resident_pool_bindings();
  give_back_stream_arena_held(std::numeric_limits<size_t>::max(), stats);
  if (stream_arena_va_ && stream_arena_mapped_bytes_ > 0) {
    const size_t cur_g = stream_arena_mapped_bytes_ / device_pool_.granule();
    VmmGranuleBacking sb{&device_pool_, stream_arena_va_, &stream_arena_granules_, &stream_arena_mapped_bytes_,
                         /*cpu_access=*/false, nullptr, nullptr};
    (void)vmm_unmap_run(sb, 0, cur_g, stats, /*strict=*/true, "unmapping streaming arena");
  }
  for (size_t i = 0; i < objects_.size(); ++i) {
    if (objects_[i].active && objects_[i].mapped_bytes > 0) unmap_device(int(i), stats);
  }
}

const ObjectRecord& ObjectTable::get(int id) const {
  if (id < 0 || size_t(id) >= objects_.size() || !objects_[size_t(id)].active)
    throw std::out_of_range("paged ObjectTable: invalid object id " + std::to_string(id));
  return objects_[size_t(id)];
}

ObjectRecord& ObjectTable::change(int id) {
  if (id < 0 || size_t(id) >= objects_.size() || !objects_[size_t(id)].active)
    throw std::out_of_range("paged ObjectTable: invalid object id " + std::to_string(id));
  ObjectRecord& rec = objects_[size_t(id)];
  if (is_weight_object_class(rec.kind)) ++weight_changes_;
  return rec;
}

}  // namespace flyx::cuda::paged
