// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/working_set.h"

#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "core/interfaces/resource_manifest.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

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
static_assert(int(ObjectClass::workspace) == 12);  // matches kWorkspaceClassBit in core/plan/formula/footprint.h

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
  // The bound external buffer's length is a hard bound: bytes past it are not in this allocation at all.
  if (external_host) return external_host_bytes == 0 || offset + bytes <= external_host_bytes;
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
}

ObjectTable::~ObjectTable() {
  const auto& api = vmm::driver();
  const size_t gran = device_pool_.granule();
  if (stream_arena_audit_token_) audit::dynamic_drop(stream_arena_audit_token_.get());
  if (stream_arena_va_ && stream_arena_mapped_bytes_ > 0) {
    const size_t mapped_g = stream_arena_mapped_bytes_ / gran;
    api.unmap(stream_arena_va_, stream_arena_mapped_bytes_);
    std::vector<uint64_t> ret;
    ret.reserve(mapped_g);
    for (size_t g = 0; g < mapped_g && g < stream_arena_granules_.size(); ++g) {
      if (stream_arena_granules_[g]) ret.push_back(stream_arena_granules_[g]);
    }
    stream_arena_granules_.clear();
    stream_arena_mapped_bytes_ = 0;
    stream_arena_live_bytes_ = 0;
    try {
      device_pool_.give_back(ret);
    } catch (...) {
    }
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
      size_t g = 0;
      while (g < rec.device_granules.size()) {
        if (!rec.device_granules[g]) {
          ++g;
          continue;
        }
        const size_t run_start = g;
        std::vector<uint64_t> run_ret;
        while (g < rec.device_granules.size() && rec.device_granules[g]) {
          run_ret.push_back(rec.device_granules[g]);
          rec.device_granules[g] = 0;
          rec.device_refs[g] = 0;
          ++g;
        }
        api.unmap(rec.device_va + run_start * gran, (g - run_start) * gran);
        try {
          device_pool_.give_back(run_ret);
        } catch (...) {
        }
      }
      rec.mapped_bytes = 0;
    }
    if (rec.device_va && rec.va_bytes > 0) {
      free_object_va(rec.device_va, rec.va_bytes);
      rec.device_va = 0;
    }
    // Unmap all mapped pinned host granule runs and return each run's handles right after its unmap.
    if (rec.host_va && rec.host_mapped_bytes > 0) {
      size_t g = 0;
      while (g < rec.host_granules.size()) {
        if (!rec.host_granules[g]) {
          ++g;
          continue;
        }
        const size_t run_start = g;
        std::vector<uint64_t> run_ret;
        while (g < rec.host_granules.size() && rec.host_granules[g]) {
          run_ret.push_back(rec.host_granules[g]);
          rec.host_granules[g] = 0;
          ++g;
        }
        api.unmap(rec.host_va + run_start * gran, (g - run_start) * gran);
        try {
          host_pool_.give_back(run_ret);
        } catch (...) {
        }
      }
      rec.host_mapped_bytes = 0;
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
  if (desc.has_host_copy && !desc.external_host) {
    throw std::invalid_argument("paged ObjectTable::add_object: has_host_copy requires non-null external_host for " +
                                desc.name);
  }
  if (desc.external_host && desc.external_host_bytes == 0) {
    throw std::invalid_argument("paged ObjectTable::add_object: external_host_bytes must state the bound buffer's "
                                "exact length for " +
                                desc.name + " (host ranges past the buffer would overflow the caller's allocation)");
  }
  const int id = desc.id >= 0 ? desc.id : int(objects_.size());
  if (size_t(id) >= objects_.size()) {
    objects_.resize(size_t(id) + 1);
    audit_tokens_.resize(size_t(id) + 1);
  }
  ObjectRecord& rec = objects_[size_t(id)];
  if (rec.active) throw std::logic_error("paged ObjectTable: duplicate object id " + std::to_string(id));

  const size_t gran = device_pool_.granule();
  const size_t va_bytes = vmm::round_up(std::max(desc.va_bytes, desc.bytes), gran);
  if (desc.external_host_bytes > va_bytes) {
    throw std::out_of_range("paged ObjectTable::add_object: external_host_bytes exceeds reserved VA (" +
                            std::to_string(va_bytes) + ") for " + desc.name);
  }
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
    rec.host_pageable = desc.host_pageable;
    rec.host_tier = desc.external_host ? (desc.host_pageable ? HostTier::pageable : HostTier::pinned) : HostTier::none;
    rec.release_host_on_move = desc.release_host_on_move;
    rec.planned_host_pageable = desc.planned_host_pageable;
    rec.compute_target = desc.compute_target;
    rec.va_bytes = va_bytes;
    rec.logical_bytes = desc.bytes;
    rec.granule = gran;
    rec.device_va = reserved_va;
    rec.mapped_bytes = 0;
    rec.device_granules.assign(n_granules, 0);
    rec.device_refs.assign(n_granules, 0);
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
    rec.external_host = desc.external_host;
    rec.external_host_bytes = desc.external_host_bytes;  // exact bound-buffer length (required when bound, M-6)
    rec.external_host_alloc_base = desc.external_host;
    rec.map_mode = DeviceMapMode::none;
    rec.host_valid.clear();
    rec.dirty_ranges.clear();
    if (desc.has_host_copy) {
      const size_t valid_len = desc.bytes > 0 ? desc.bytes : va_bytes;
      if (valid_len > rec.external_host_bytes) {
        throw std::invalid_argument("paged ObjectTable::add_object: the valid host copy (" +
                                    std::to_string(valid_len) + " B) exceeds the bound buffer (" +
                                    std::to_string(rec.external_host_bytes) + " B) for " + desc.name);
      }
      add_interval(rec.host_valid, 0, valid_len);
    }
    register_audit_for(id);
  } catch (...) {
    if (reserved_va && va_bytes > 0) free_object_va(reserved_va, va_bytes);
    rec = ObjectRecord{};
    throw;
  }
  return id;
}

void ObjectTable::bind_external_host(int id, uint8_t* host_ptr, bool has_copy, size_t valid_bytes,
                                     const uint8_t* alloc_base) {
  auto& rec = get(id);
  if (has_copy && !host_ptr) {
    throw std::invalid_argument("paged ObjectTable::bind_external_host: has_copy requires non-null host_ptr for " +
                                rec.name);
  }
  if (host_ptr && valid_bytes == 0) {
    throw std::invalid_argument("paged ObjectTable::bind_external_host: valid_bytes must state the bound buffer's "
                                "exact length for " +
                                rec.name + " (host ranges past the buffer would overflow the caller's allocation)");
  }
  if (valid_bytes > rec.va_bytes) {
    throw std::out_of_range("paged ObjectTable::bind_external_host: valid_bytes exceeds VA for " + rec.name);
  }
  rec.external_host = host_ptr;
  // Remember the buffer's length so host ranges past it can be refused instead of overflowing the caller's pinned
  // allocation. The length is always explicit (M-6); a null bind records no buffer.
  rec.external_host_bytes = host_ptr ? valid_bytes : 0;
  rec.external_host_alloc_base = host_ptr ? (alloc_base ? alloc_base : host_ptr) : nullptr;
  if (host_ptr) {
    rec.host_tier = rec.host_pageable ? HostTier::pageable : HostTier::pinned;
  } else if (!rec.host_span_ptr && rec.host_mapped_bytes == 0 && rec.pageable_committed_bytes == 0) {
    rec.host_tier = HostTier::none;
  }
  rec.host_valid.clear();
  if (has_copy) {
    add_interval(rec.host_valid, 0, rec.external_host_bytes);
  }
}

void ObjectTable::grow_device_va(int id, size_t new_va_bytes) {
  auto& rec = get(id);
  const size_t gran = device_pool_.granule();
  const size_t rounded = vmm::round_up(new_va_bytes, gran);
  if (rounded <= rec.va_bytes) return;
  if (rec.mapped_bytes > 0 || rec.host_mapped_bytes > 0 || rec.pageable_committed_bytes > 0) {
    throw std::logic_error("paged ObjectTable::grow_device_va: object '" + rec.name +
                           "' has mapped pages; growing its VA reservation is only valid between passes");
  }
  if (rec.device_va && rec.va_bytes > 0) {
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
  } catch (...) {
    if (new_device_va && rounded > 0) free_object_va(new_device_va, rounded);
    throw;
  }
  rec.va_bytes = rounded;
  rec.device_va = new_device_va;
}

void ObjectTable::set_logical_bytes(int id, size_t bytes) {
  auto& rec = get(id);
  if (bytes > rec.va_bytes)
    throw std::out_of_range("paged ObjectTable: logical bytes (" + std::to_string(bytes) + ") exceed reserved VA (" +
                            std::to_string(rec.va_bytes) + ") for " + rec.name);
  rec.logical_bytes = bytes;
}

void ObjectTable::set_host_pageable(int id, bool host_pageable) {
  auto& rec = get(id);
  rec.host_pageable = host_pageable;
  if (rec.external_host) rec.host_tier = host_pageable ? HostTier::pageable : HostTier::pinned;
}

void ObjectTable::set_release_host_on_move(int id, bool release_host_on_move) {
  get(id).release_host_on_move = release_host_on_move;
}

void ObjectTable::set_planned_host_pageable(int id, int8_t planned_host_pageable) {
  get(id).planned_host_pageable = planned_host_pageable;
}

void ObjectTable::set_compute_target(int id, int8_t compute_target) { get(id).compute_target = compute_target; }

bool ObjectTable::uses_host_span_pool(const ObjectRecord& rec) noexcept {
  return rec.kind != ObjectClass::kv_exact && rec.kind != ObjectClass::kv_draft &&
         rec.kind != ObjectClass::recurrent_state;
}

HostSpanLifetime ObjectTable::host_span_lifetime_for(const ObjectRecord& rec) noexcept {
  const bool is_weight = rec.kind == ObjectClass::dense_weights || rec.kind == ObjectClass::expert_group ||
                         rec.kind == ObjectClass::embed_weights || rec.kind == ObjectClass::head_weights ||
                         rec.kind == ObjectClass::drafter_weights;
  return is_weight ? HostSpanLifetime::persistent : HostSpanLifetime::transient;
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
  backing.map_chunk = [this, tier](size_t offset, size_t bytes) -> bool {
    HostSpanArena& a = span_arena_for(tier);
    const size_t g = offset / a.granule;
    if (tier == HostTier::pinned) {
      // A chunk whose unmap failed is still mapped with its handle recorded: it is backed as it stands.
      if (g < a.pinned_handles.size() && a.pinned_handles[g]) return true;
      const size_t cap = host_pool_.cap_bytes();
      if (cap < std::numeric_limits<size_t>::max() && host_pool_.lent_bytes() + bytes > cap) {
        (void)reclaim_interior_free_granules(a, (host_pool_.lent_bytes() + bytes) - cap, a.active_stats);
      }
      std::vector<uint64_t> fresh;
      host_pool_.acquire_granules(1, &fresh, a.active_stats);
      const uint64_t h = fresh[0];
      try {
        const auto t0 = vmm::Clock::now();
        vmm::check(vmm::driver().map(a.va_base + offset, bytes, 0, h, 0), "mapping pinned host span pool");
        if (a.active_stats) {
          a.active_stats->map_calls += 1;
          a.active_stats->map_granules += 1;
          a.active_stats->map_ms += vmm::elapsed_ms(t0);
        }
      } catch (...) {
        host_pool_.give_back(fresh);
        throw;
      }
      a.pinned_handles[g] = h;
      a.backed_bytes += bytes;
      a.pending_access_granules.push_back(g);
      return true;
    }
    const size_t pcap = pageable_pool_->cap_bytes();
    if (pcap < std::numeric_limits<size_t>::max() && pageable_pool_->created_bytes() + bytes > pcap) {
      (void)reclaim_interior_free_granules(a, (pageable_pool_->created_bytes() + bytes) - pcap, nullptr);
    }
    pageable_pool_->commit_range(reinterpret_cast<uint8_t*>(a.va_base), offset, bytes);
    a.pageable_committed[g] = 1;
    a.backed_bytes += bytes;
    return true;
  };
  backing.unmap_chunk = [this, tier](size_t offset, size_t bytes) {
    HostSpanArena& a = span_arena_for(tier);
    const size_t g = offset / a.granule;
    if (tier == HostTier::pinned) {
      if (g >= a.pinned_handles.size() || !a.pinned_handles[g]) return;
      const uint64_t h = a.pinned_handles[g];
      const auto t0 = vmm::Clock::now();
      // A failed unmap leaves the granule mapped: its handle stays recorded and counted (map_chunk reuses it), never
      // given back while still mapped nor dropped from the pool's lent handles.
      if (vmm::driver().unmap(a.va_base + offset, bytes) != CUDA_SUCCESS) return;
      a.pinned_handles[g] = 0;
      auto& pend = a.pending_access_granules;
      pend.erase(std::remove(pend.begin(), pend.end(), g), pend.end());
      if (a.active_stats) {
        a.active_stats->unmap_calls += 1;
        a.active_stats->unmap_granules += 1;
        a.active_stats->unmap_ms += vmm::elapsed_ms(t0);
      }
      a.backed_bytes = a.backed_bytes >= bytes ? (a.backed_bytes - bytes) : 0;
      std::vector<uint64_t> ret = {h};
      try {
        host_pool_.give_back(ret);
      } catch (...) {
      }
      return;
    }
    if (g >= a.pageable_committed.size() || !a.pageable_committed[g]) return;
    if (g < a.pageable_ws_locked.size() && a.pageable_ws_locked[g]) {
      unlock_working_set_range(reinterpret_cast<uint8_t*>(a.va_base + offset), bytes);
      a.pageable_ws_locked[g] = 0;
    }
    a.pageable_committed[g] = 0;
    pageable_pool_->decommit_range(reinterpret_cast<uint8_t*>(a.va_base), offset, bytes);
    a.backed_bytes = a.backed_bytes >= bytes ? (a.backed_bytes - bytes) : 0;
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
    const size_t need_bytes = missing.size() * gran;
    const size_t cap = host_pool_.cap_bytes();
    if (cap < std::numeric_limits<size_t>::max() && host_pool_.lent_bytes() + need_bytes > cap) {
      (void)reclaim_interior_free_granules(arena, (host_pool_.lent_bytes() + need_bytes) - cap, stats);
    }
    std::vector<uint64_t> fresh;
    host_pool_.acquire_granules(missing.size(), &fresh, stats);
    const auto& api = vmm::driver();
    std::vector<size_t> mapped;
    mapped.reserve(missing.size());
    try {
      for (size_t i = 0; i < missing.size(); ++i) {
        const size_t g = missing[i];
        const auto t0 = vmm::Clock::now();
        vmm::check(api.map(arena.va_base + g * gran, gran, 0, fresh[i], 0), "remapping pinned host span granule");
        if (stats) {
          stats->map_calls += 1;
          stats->map_granules += 1;
          stats->map_ms += vmm::elapsed_ms(t0);
        }
        arena.pinned_handles[g] = fresh[i];
        arena.backed_bytes += gran;
        arena.pending_access_granules.push_back(g);
        mapped.push_back(g);
      }
    } catch (...) {
      for (size_t g : mapped) {
        (void)api.unmap(arena.va_base + g * gran, gran);
        arena.pinned_handles[g] = 0;
        arena.backed_bytes = arena.backed_bytes >= gran ? (arena.backed_bytes - gran) : 0;
        auto& pend = arena.pending_access_granules;
        pend.erase(std::remove(pend.begin(), pend.end(), g), pend.end());
      }
      host_pool_.give_back(fresh);
      throw;
    }
    return;
  }

  const size_t pneed = missing.size() * gran;
  const size_t pcap = pageable_pool_->cap_bytes();
  if (pcap < std::numeric_limits<size_t>::max() && pageable_pool_->created_bytes() + pneed > pcap) {
    (void)reclaim_interior_free_granules(arena, (pageable_pool_->created_bytes() + pneed) - pcap, nullptr);
  }
  std::vector<std::pair<size_t, size_t>> committed_runs;
  try {
    size_t i = 0;
    while (i < missing.size()) {
      const size_t run_start = missing[i];
      size_t run_g = 1;
      while (i + run_g < missing.size() && missing[i + run_g] == run_start + run_g) ++run_g;
      pageable_pool_->commit_range(reinterpret_cast<uint8_t*>(arena.va_base), run_start * gran, run_g * gran);
      for (size_t s = run_start; s < run_start + run_g; ++s) arena.pageable_committed[s] = 1;
      arena.backed_bytes += run_g * gran;
      committed_runs.push_back({run_start, run_g});
      i += run_g;
    }
  } catch (...) {
    for (const auto& [rs, rg] : committed_runs) {
      pageable_pool_->decommit_range(reinterpret_cast<uint8_t*>(arena.va_base), rs * gran, rg * gran);
      for (size_t s = rs; s < rs + rg; ++s) arena.pageable_committed[s] = 0;
      arena.backed_bytes = arena.backed_bytes >= rg * gran ? (arena.backed_bytes - rg * gran) : 0;
    }
    throw;
  }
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
    const auto& api = vmm::driver();
    std::vector<uint64_t> rollback;
    rollback.reserve(pend.size() - i);
    for (size_t k = i; k < pend.size(); ++k) {
      const size_t g = pend[k];
      if (g < pinned_span_.pinned_handles.size() && pinned_span_.pinned_handles[g] != 0) {
        (void)api.unmap(pinned_span_.va_base + g * gran, gran);
        rollback.push_back(pinned_span_.pinned_handles[g]);
        pinned_span_.pinned_handles[g] = 0;
        pinned_span_.backed_bytes =
            pinned_span_.backed_bytes >= gran ? (pinned_span_.backed_bytes - gran) : 0;
      }
    }
    if (!rollback.empty()) {
      try {
        host_pool_.give_back(rollback);
      } catch (...) {
      }
    }
    pend.clear();
    throw;
  }
  pend.clear();
}

size_t ObjectTable::reclaim_interior_free_granules(HostSpanArena& arena, size_t need_bytes, VmmStats* stats) noexcept {
  if (!arena.pool || need_bytes == 0 || arena.backed_bytes == 0) return 0;
  const size_t gran = arena.granule;
  size_t reclaimed = 0;
  const auto& free_map = arena.pool->free_spans();
  if (arena.tier == HostTier::pinned) {
    const auto& api = vmm::driver();
    for (const auto& [lo, len] : free_map) {
      if (reclaimed >= need_bytes) break;
      const size_t g_lo = (lo + gran - 1) / gran;
      const size_t g_hi = (lo + len) / gran;
      size_t g = g_lo;
      while (g < g_hi && g < arena.pinned_handles.size() && reclaimed < need_bytes) {
        if (!arena.pinned_handles[g]) {
          ++g;
          continue;
        }
        const size_t run_start = g;
        const size_t rem_g = (need_bytes == std::numeric_limits<size_t>::max())
                                 ? (g_hi - g)
                                 : ((need_bytes - reclaimed + gran - 1) / gran);
        std::vector<uint64_t> ret;
        while (g < g_hi && g < arena.pinned_handles.size() && ret.size() < rem_g && arena.pinned_handles[g]) {
          ret.push_back(arena.pinned_handles[g]);
          ++g;
        }
        const size_t run_g = g - run_start;
        const size_t run_bytes = run_g * gran;
        const auto t0 = vmm::Clock::now();
        // Handles leave the arena only once their run is unmapped: a failed unmap keeps them mapped and recorded.
        if (api.unmap(arena.va_base + run_start * gran, run_bytes) == CUDA_SUCCESS) {
          for (size_t r = run_start; r < g; ++r) arena.pinned_handles[r] = 0;
          auto& pend = arena.pending_access_granules;
          pend.erase(std::remove_if(pend.begin(), pend.end(), [&](size_t pg) { return pg >= run_start && pg < g; }),
                     pend.end());
          if (stats) {
            stats->unmap_calls += 1;
            stats->unmap_granules += run_g;
            stats->unmap_ms += vmm::elapsed_ms(t0);
          }
          arena.backed_bytes = arena.backed_bytes >= run_bytes ? (arena.backed_bytes - run_bytes) : 0;
          reclaimed += run_bytes;
          try {
            host_pool_.give_back(ret);
          } catch (...) {
          }
        }
      }
    }
    return reclaimed;
  }

  for (const auto& [lo, len] : free_map) {
    if (reclaimed >= need_bytes) break;
    const size_t g_lo = (lo + gran - 1) / gran;
    const size_t g_hi = (lo + len) / gran;
    size_t g = g_lo;
    while (g < g_hi && g < arena.pageable_committed.size() && reclaimed < need_bytes) {
      if (!arena.pageable_committed[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      const size_t rem_g = (need_bytes == std::numeric_limits<size_t>::max())
                               ? (g_hi - g)
                               : ((need_bytes - reclaimed + gran - 1) / gran);
      size_t run_g = 0;
      while (g < g_hi && g < arena.pageable_committed.size() && run_g < rem_g && arena.pageable_committed[g]) {
        arena.pageable_committed[g] = 0;
        ++g;
        ++run_g;
      }
      size_t u = run_start;
      while (u < g) {
        if (!arena.pageable_ws_locked[u]) {
          ++u;
          continue;
        }
        const size_t u0 = u;
        while (u < g && arena.pageable_ws_locked[u]) {
          arena.pageable_ws_locked[u] = 0;
          ++u;
        }
        unlock_working_set_range(reinterpret_cast<uint8_t*>(arena.va_base + u0 * gran), (u - u0) * gran);
      }
      const size_t run_bytes = run_g * gran;
      pageable_pool_->decommit_range(reinterpret_cast<uint8_t*>(arena.va_base), run_start * gran, run_bytes);
      arena.backed_bytes = arena.backed_bytes >= run_bytes ? (arena.backed_bytes - run_bytes) : 0;
      reclaimed += run_bytes;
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
      // Restore soft budget cap to va_bytes; physical caps are enforced by host_pool_ / pageable_pool_.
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
  for (auto& rec : objects_) {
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
  size_t need_g = 0;
  for (size_t g = first_g; g < end_g; ++g) {
    if (!rec.pageable_granules[g]) ++need_g;
  }
  if (need_g == 0) {
    rec.host_tier = HostTier::pageable;
    rec.host_pageable = true;
    return;
  }
  if (!rec.pageable_va) {
    rec.pageable_va = PageablePool::reserve_va(rec.va_bytes);
    rec.pageable_va_bytes = rec.va_bytes;
  }
  const size_t cap = pageable_pool_->cap_bytes();
  const size_t created = pageable_pool_->created_bytes();
  if (cap < std::numeric_limits<size_t>::max() && created + need_g * gran > cap) {
    reclaim_host_span_pool(HostTier::pageable, (created + need_g * gran) - cap);
  }
  std::vector<std::pair<size_t, size_t>> committed_runs;
  try {
    size_t g = first_g;
    while (g < end_g) {
      if (rec.pageable_granules[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      while (g < end_g && !rec.pageable_granules[g]) ++g;
      const size_t run_g = g - run_start;
      pageable_pool_->commit_range(rec.pageable_va, run_start * gran, run_g * gran);
      for (size_t s = run_start; s < g; ++s) rec.pageable_granules[s] = 1;
      committed_runs.push_back({run_start, run_g});
      rec.pageable_committed_bytes += run_g * gran;
    }
  } catch (...) {
    for (const auto& [rs, rg] : committed_runs) {
      pageable_pool_->decommit_range(rec.pageable_va, rs * gran, rg * gran);
      for (size_t s = rs; s < rs + rg; ++s) rec.pageable_granules[s] = 0;
      rec.pageable_committed_bytes =
          rec.pageable_committed_bytes >= rg * gran ? (rec.pageable_committed_bytes - rg * gran) : 0;
    }
    throw;
  }
  rec.host_tier = HostTier::pageable;
  rec.host_pageable = true;
}

void ObjectTable::release_pageable_backing(ObjectRecord& rec) noexcept {
  if (!rec.pageable_va || rec.pageable_committed_bytes == 0) return;
  const size_t gran = pageable_pool_->granule();
  size_t g = 0;
  while (g < rec.pageable_granules.size()) {
    if (!rec.pageable_granules[g]) {
      ++g;
      continue;
    }
    const size_t run_start = g;
    while (g < rec.pageable_granules.size() && rec.pageable_granules[g]) {
      if (g < rec.pageable_ws_locked.size() && rec.pageable_ws_locked[g]) {
        unlock_working_set_range(rec.pageable_va + g * gran, gran);
        rec.pageable_ws_locked[g] = 0;
      }
      rec.pageable_granules[g] = 0;
      ++g;
    }
    const size_t run_g = g - run_start;
    pageable_pool_->decommit_range(rec.pageable_va, run_start * gran, run_g * gran);
    rec.pageable_committed_bytes =
        rec.pageable_committed_bytes >= run_g * gran ? (rec.pageable_committed_bytes - run_g * gran) : 0;
  }
}

void ObjectTable::ensure_host_backing_range(int id, size_t offset, size_t bytes, VmmStats* stats) {
  const auto& rec = get(id);
  const HostTier tier =
      rec.host_tier != HostTier::none ? rec.host_tier : (rec.host_pageable ? HostTier::pageable : HostTier::pinned);
  ensure_host_backing_range(id, offset, bytes, tier, stats);
}

void ObjectTable::apply_pinned_arena_access(const PinnedAccessRange& range, VmmStats* stats) {
  if (!pinned_span_.va_base || range.end_g <= range.first_g) return;
  const size_t gran = pinned_span_.granule;
  const size_t run_g = range.end_g - range.first_g;
  const auto t0 = vmm::Clock::now();
  try {
    vmm::access(pinned_span_.va_base + range.first_g * gran, run_g * gran, host_pool_.device(), /*cpu=*/true);
  } catch (...) {
    const auto& api = vmm::driver();
    std::vector<uint64_t> rollback;
    rollback.reserve(run_g);
    for (size_t g = range.first_g; g < range.end_g && g < pinned_span_.pinned_handles.size(); ++g) {
      if (pinned_span_.pinned_handles[g] != 0) {
        (void)api.unmap(pinned_span_.va_base + g * gran, gran);
        rollback.push_back(pinned_span_.pinned_handles[g]);
        pinned_span_.pinned_handles[g] = 0;
        pinned_span_.backed_bytes =
            pinned_span_.backed_bytes >= gran ? (pinned_span_.backed_bytes - gran) : 0;
      }
    }
    if (!rollback.empty()) {
      try {
        host_pool_.give_back(rollback);
      } catch (...) {
      }
    }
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
    auto& rec = get(id);
    if (bytes == 0) continue;
    if (uses_host_span_pool(rec) && !rec.external_host && !rec.has_host_backing()) {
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
    auto& rec = get(batch_ids[i]);
    rec.host_span = spans[i];
    rec.host_span_ptr = reinterpret_cast<uint8_t*>(arena.va_base + spans[i].offset);
    rec.host_span_base = reinterpret_cast<const uint8_t*>(arena.va_base);
    rec.host_tier = tier;
    rec.host_pageable = (tier == HostTier::pageable);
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
  const size_t cap = host_pool_.cap_bytes();
  const bool hits_cap = (cap < std::numeric_limits<size_t>::max()) && (lent + need_bytes > cap);
  if (hits_cap || avail_idle < need_bytes) {
    const size_t want = hits_cap ? std::max(need_bytes, (lent + need_bytes) - cap) : (need_bytes - avail_idle);
    (void)reclaim_host_span_pool(HostTier::pinned, want, stats);
  }
  std::vector<uint64_t> fresh;
  host_pool_.acquire_granules(slots.size(), &fresh, stats);
  const auto& api = vmm::driver();
  const int dev = host_pool_.device();
  std::vector<size_t> mapped;
  mapped.reserve(slots.size());
  try {
    size_t i = 0;
    while (i < slots.size()) {
      const size_t run_start = slots[i];
      size_t run_g = 0;
      while (i < slots.size() && slots[i] == run_start + run_g) {
        const size_t g = slots[i];
        const auto t0 = vmm::Clock::now();
        vmm::check(api.map(rec.host_va + g * gran, gran, 0, fresh[i], 0), "mapping pinned host backing");
        if (stats) {
          stats->map_calls += 1;
          stats->map_granules += 1;
          stats->map_ms += vmm::elapsed_ms(t0);
        }
        rec.host_granules[g] = fresh[i];
        mapped.push_back(g);
        ++run_g;
        ++i;
      }
      const auto t0 = vmm::Clock::now();
      vmm::access(rec.host_va + run_start * gran, run_g * gran, dev, /*cpu=*/true);
      if (stats) {
        stats->access_calls += 1;
        stats->access_granules += run_g;
        stats->access_ms += vmm::elapsed_ms(t0);
      }
    }
  } catch (...) {
    for (size_t slot : mapped) {
      (void)api.unmap(rec.host_va + slot * gran, gran);
      rec.host_granules[slot] = 0;
    }
    host_pool_.give_back(fresh);
    throw;
  }
  rec.host_mapped_bytes += slots.size() * gran;
}

void ObjectTable::unmap_all_host_granules(ObjectRecord& rec, VmmStats* stats) {
  if (!rec.host_va || rec.host_mapped_bytes == 0) return;
  const auto& api = vmm::driver();
  const size_t gran = host_pool_.granule();
  size_t g = 0;
  while (g < rec.host_granules.size()) {
    if (!rec.host_granules[g]) {
      ++g;
      continue;
    }
    const size_t run_start = g;
    std::vector<uint64_t> run_ret;
    while (g < rec.host_granules.size() && rec.host_granules[g]) {
      run_ret.push_back(rec.host_granules[g]);
      rec.host_granules[g] = 0;
      ++g;
    }
    const size_t run_granules = g - run_start;
    const auto t0 = vmm::Clock::now();
    vmm::check(api.unmap(rec.host_va + run_start * gran, run_granules * gran), "unmapping pinned host backing");
    if (stats) {
      stats->unmap_calls += 1;
      stats->unmap_granules += run_granules;
      stats->unmap_ms += vmm::elapsed_ms(t0);
    }
    rec.host_mapped_bytes -= run_granules * gran;
    host_pool_.give_back(run_ret);
  }
}

void ObjectTable::ensure_host_backing_range(int id, size_t offset, size_t bytes, HostTier tier, VmmStats* stats) {
  auto& rec = get(id);
  if (bytes == 0) return;
  if (tier == HostTier::none) {
    throw std::invalid_argument("paged ObjectTable::ensure_host_backing_range: HostTier::none requested for " +
                                rec.name);
  }
  check_range(rec, offset, bytes, "ensure_host_backing_range");
  if (rec.external_host) {
    if (rec.external_host_bytes > 0 && offset + bytes > rec.external_host_bytes) {
      throw std::out_of_range("paged ObjectTable::ensure_host_backing_range: range [" + std::to_string(offset) +
                              ", " + std::to_string(offset + bytes) + ") exceeds external host buffer (" +
                              std::to_string(rec.external_host_bytes) + " B) for " + rec.name);
    }
    return;
  }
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
    rec.host_pageable = (tier == HostTier::pageable);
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
  rec.host_pageable = false;
}

void ObjectTable::retier_host_backing(int id, HostTier dst_tier, VmmStats* stats,
                                      const std::function<void(uint8_t*, const uint8_t*, size_t)>& copy_fn) {
  auto do_copy = [&](uint8_t* dst, const uint8_t* src, size_t n) {
    if (copy_fn) copy_fn(dst, src, n);
    else std::memcpy(dst, src, n);
  };
  auto& rec = get(id);
  if (dst_tier == HostTier::none) {
    release_host_backing(id, stats);
    return;
  }
  if (rec.external_host) {
    throw std::logic_error("paged ObjectTable::retier_host_backing: cannot re-tier externally bound host buffer for " +
                           rec.name);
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
    rec.host_pageable = (dst_tier == HostTier::pageable);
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
    rec.host_pageable = false;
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
      rec.host_pageable = (old_tier == HostTier::pageable);
      throw;
    }
    for (const auto& [lo, hi] : saved_valid) {
      if (hi > lo) do_copy(rec.pageable_va + lo, old_ptr + lo, hi - lo);
    }
    unmap_all_host_granules(rec, stats);
    rec.host_tier = HostTier::pageable;
    rec.host_pageable = true;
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
    size_t freed_pin = 0;
    for (size_t i = 0; i < wave.size(); ++i) {
      const auto& item = wave[i];
      free_host_span(item.old_tier, item.old_span);
      if (item.old_tier == HostTier::pageable) freed_pg += item.old_span.bytes;
      else if (item.old_tier == HostTier::pinned) freed_pin += item.old_span.bytes;
      auto& rec = get(item.id);
      rec.host_span = new_spans[i];
      rec.host_span_ptr = reinterpret_cast<uint8_t*>(dst_arena.va_base + new_spans[i].offset);
      rec.host_span_base = reinterpret_cast<const uint8_t*>(dst_arena.va_base);
      rec.host_tier = dst_tier;
      rec.host_pageable = (dst_tier == HostTier::pageable);
      rec.host_valid = item.saved_valid;
    }
    if (freed_pg > 0) (void)reclaim_host_span_pool(HostTier::pageable, freed_pg);
    if (freed_pin > 0 && host_pool_.cap_bytes() < std::numeric_limits<size_t>::max()) {
      (void)reclaim_host_span_pool(HostTier::pinned, freed_pin, stats);
    }
    wave.clear();
    wave_bytes = 0;
  };

  for (int id : ids) {
    auto& rec = get(id);
    if (rec.external_host || !rec.has_host_backing() || rec.host_tier == dst_tier) {
      if (!rec.external_host && rec.host_tier != dst_tier) {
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
  auto& rec = get(id);
  if (rec.external_host) return;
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
  auto& rec = get(id);
  if (bytes == 0 || rec.external_host) return;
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
    size_t g = first_g;
    while (g < end_g && g < rec.pageable_granules.size()) {
      if (!rec.pageable_granules[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      while (g < end_g && g < rec.pageable_granules.size() && rec.pageable_granules[g]) {
        if (g < rec.pageable_ws_locked.size() && rec.pageable_ws_locked[g]) {
          unlock_working_set_range(rec.pageable_va + g * gran, gran);
          rec.pageable_ws_locked[g] = 0;
        }
        rec.pageable_granules[g] = 0;
        ++g;
      }
      const size_t run_g = g - run_start;
      pageable_pool_->decommit_range(rec.pageable_va, run_start * gran, run_g * gran);
      rec.pageable_committed_bytes =
          rec.pageable_committed_bytes >= run_g * gran ? (rec.pageable_committed_bytes - run_g * gran) : 0;
    }
    subtract_interval(rec.host_valid, offset, offset + bytes);
    if (rec.pageable_committed_bytes == 0) rec.host_tier = HostTier::none;
    return;
  }
  if (rec.host_va && rec.host_mapped_bytes > 0) {
    const auto& api = vmm::driver();
    size_t g = first_g;
    while (g < end_g && g < rec.host_granules.size()) {
      if (!rec.host_granules[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      std::vector<uint64_t> ret;
      while (g < end_g && g < rec.host_granules.size() && rec.host_granules[g]) {
        ret.push_back(rec.host_granules[g]);
        rec.host_granules[g] = 0;
        ++g;
      }
      const size_t run_g = g - run_start;
      const auto t0 = vmm::Clock::now();
      vmm::check(api.unmap(rec.host_va + run_start * gran, run_g * gran), "unmapping pinned host granule range");
      if (stats) {
        stats->unmap_calls += 1;
        stats->unmap_granules += run_g;
        stats->unmap_ms += vmm::elapsed_ms(t0);
      }
      rec.host_mapped_bytes -= run_g * gran;
      host_pool_.give_back(ret);
    }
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
  auto lock_runs = [&](uint8_t* base, const std::vector<uint8_t>& committed, std::vector<uint8_t>& ws_locked,
                       size_t g_bytes) {
    if (!base) return;
    size_t g = 0;
    while (g < committed.size() && locked + g_bytes <= lock_budget) {
      if (!committed[g] || ws_locked[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      while (g < committed.size() && committed[g] && !ws_locked[g] &&
             locked + (g - run_start + 1) * g_bytes <= lock_budget) {
        ++g;
      }
      const size_t run_bytes = (g - run_start) * g_bytes;
      if (run_bytes > 0 && lock_working_set_range(base + run_start * g_bytes, run_bytes)) {
        for (size_t s = run_start; s < g; ++s) ws_locked[s] = 1;
        locked += run_bytes;
      } else {
        return;
      }
    }
  };

  for (auto& rec : objects_) {
    if (!rec.active || rec.pageable_committed_bytes == 0) continue;
    lock_runs(rec.pageable_va, rec.pageable_granules, rec.pageable_ws_locked, gran);
  }
  if (pageable_span_.va_base && pageable_span_.backed_bytes > 0) {
    lock_runs(reinterpret_cast<uint8_t*>(pageable_span_.va_base), pageable_span_.pageable_committed,
              pageable_span_.pageable_ws_locked, pageable_span_.granule);
  }
  return locked;
}

void ObjectTable::for_each_readable_expert_host_run(
    const std::function<void(const uint8_t* base, size_t bytes)>& fn) const {
  if (!fn) return;
  if (pinned_span_.va_base && pinned_span_.backed_bytes > 0) {
    const size_t gran = pinned_span_.granule;
    size_t g = 0;
    while (g < pinned_span_.pinned_handles.size()) {
      if (!pinned_span_.pinned_handles[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      while (g < pinned_span_.pinned_handles.size() && pinned_span_.pinned_handles[g]) ++g;
      fn(reinterpret_cast<const uint8_t*>(pinned_span_.va_base + run_start * gran), (g - run_start) * gran);
    }
  }
  if (pageable_span_.va_base && pageable_span_.backed_bytes > 0) {
    const size_t gran = pageable_span_.granule;
    size_t g = 0;
    while (g < pageable_span_.pageable_committed.size()) {
      if (!pageable_span_.pageable_committed[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      while (g < pageable_span_.pageable_committed.size() && pageable_span_.pageable_committed[g]) ++g;
      fn(reinterpret_cast<const uint8_t*>(pageable_span_.va_base + run_start * gran), (g - run_start) * gran);
    }
  }
  for (const auto& rec : objects_) {
    if (!rec.active || rec.kind != ObjectClass::expert_group || !rec.external_host) continue;
    const size_t len = rec.external_host_bytes > 0 ? rec.external_host_bytes : rec.logical_bytes;
    if (len > 0) fn(rec.external_host, len);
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
  if (!pinned_span_.pool || pinned_span_.backed_bytes == 0) return 0;
  const size_t gran = pinned_span_.granule;
  size_t idle = 0;
  for (const auto& [lo, len] : pinned_span_.pool->free_spans()) {
    const size_t g0 = (lo + gran - 1) / gran;
    const size_t g1 = (lo + len) / gran;
    for (size_t g = g0; g < g1 && g < pinned_span_.pinned_handles.size(); ++g) {
      if (pinned_span_.pinned_handles[g] != 0) idle += gran;
    }
  }
  return idle;
}

size_t ObjectTable::pageable_span_idle_bytes() const noexcept {
  if (!pageable_span_.pool || pageable_span_.backed_bytes == 0) return 0;
  const size_t gran = pageable_span_.granule;
  size_t idle = 0;
  for (const auto& [lo, len] : pageable_span_.pool->free_spans()) {
    const size_t g0 = (lo + gran - 1) / gran;
    const size_t g1 = (lo + len) / gran;
    for (size_t g = g0; g < g1 && g < pageable_span_.pageable_committed.size(); ++g) {
      if (pageable_span_.pageable_committed[g] != 0) idle += gran;
    }
  }
  return idle;
}

size_t ObjectTable::weight_pinned_host_bytes() const { return pinned_span_.persistent_live_bytes(); }

size_t ObjectTable::weight_pageable_host_bytes() const { return pageable_span_.persistent_live_bytes(); }

void ObjectTable::set_host_scratch_hint(int id, size_t bytes) { get(id).host_scratch_hint_bytes = bytes; }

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
  size_t need_granules = 0;
  for (size_t g = first_g; g < end_g; ++g) {
    if (!rec.device_granules[g]) ++need_granules;
  }

  if (need_granules > 0) {
    std::vector<uint64_t> fresh;
    const auto& api = vmm::driver();
    const int dev = pool.device();
    std::vector<size_t> mapped_slots;
    mapped_slots.reserve(need_granules);
    pool.acquire_granules(need_granules, &fresh, stats);
    try {
      size_t f_idx = 0;
      size_t g = first_g;
      while (g < end_g) {
        if (rec.device_granules[g]) {
          ++g;
          continue;
        }
        const size_t run_start = g;
        while (g < end_g && !rec.device_granules[g]) {
          const uint64_t h = fresh[f_idx++];
          const auto t0 = vmm::Clock::now();
          vmm::check(api.map(rec.device_va + g * gran, gran, 0, h, 0), "mapping device pages");
          if (stats) {
            stats->map_calls += 1;
            stats->map_granules += 1;
            stats->map_ms += vmm::elapsed_ms(t0);
          }
          rec.device_granules[g] = h;
          mapped_slots.push_back(g);
          ++g;
        }
        const size_t run_granules = g - run_start;
        const auto t0 = vmm::Clock::now();
        vmm::access(rec.device_va + run_start * gran, run_granules * gran, dev, /*cpu=*/false);
        if (stats) {
          stats->access_calls += 1;
          stats->access_granules += run_granules;
          stats->access_ms += vmm::elapsed_ms(t0);
        }
      }
    } catch (...) {
      for (size_t slot : mapped_slots) {
        api.unmap(rec.device_va + slot * gran, gran);
        rec.device_granules[slot] = 0;
      }
      pool.give_back(fresh);
      throw;
    }
    rec.mapped_bytes += need_granules * gran;
  }

  for (size_t g = first_g; g < end_g; ++g) {
    rec.device_refs[g] += 1;
  }
}

void unmap_device_run(PagePool& pool, ObjectRecord& rec, size_t first, size_t end, VmmStats* stats) {
  const size_t gran = pool.granule(), count = end - first;
  std::vector<uint64_t> handles(rec.device_granules.begin() + first, rec.device_granules.begin() + end);
  const auto t0 = vmm::Clock::now();
  vmm::check(vmm::driver().unmap(rec.device_va + first * gran, count * gran), "unmapping device pages");
  if (stats) {
    stats->unmap_calls += 1;
    stats->unmap_granules += count;
    stats->unmap_ms += vmm::elapsed_ms(t0);
  }
  for (size_t g = first; g < end; ++g) {
    rec.device_granules[g] = 0;
    rec.device_refs[g] = 0;
  }
  rec.mapped_bytes -= count * gran;
  // Return this run now so a later failed unmap cannot strand its handles.
  pool.give_back(handles);
}
}  // namespace

void ObjectTable::force_unmap_granule_range(ObjectRecord& rec, size_t first_g, size_t end_g, VmmStats* stats) {
  size_t g = first_g;
  while (g < end_g && g < rec.device_granules.size()) {
    if (!rec.device_granules[g]) {
      ++g;
      continue;
    }
    const size_t run_start = g;
    while (g < end_g && g < rec.device_granules.size() && rec.device_granules[g]) ++g;
    unmap_device_run(device_pool_, rec, run_start, g, stats);
  }
}

void ObjectTable::acquire_device_range(int id, size_t offset, size_t bytes, VmmStats* stats) {
  auto& rec = get(id);
  if (bytes == 0) return;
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
  auto& rec = get(id);
  if (bytes == 0) return;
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
  auto& rec = get(id);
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
  auto& rec = get(id);
  // Teardown path for either mode: force-unmap every mapped granule and clear refcounts.
  force_unmap_granule_range(rec, 0, rec.device_granules.size(), stats);
  rec.map_mode = DeviceMapMode::none;
}

void ObjectTable::add_host_valid_range(int id, size_t offset, size_t bytes) {
  auto& rec = get(id);
  check_range(rec, offset, bytes, "add_host_valid_range");
  if (rec.external_host && rec.external_host_bytes > 0 && offset + bytes > rec.external_host_bytes) {
    throw std::out_of_range("paged ObjectTable::add_host_valid_range: range [" + std::to_string(offset) + ", " +
                            std::to_string(offset + bytes) + ") exceeds external host buffer (" +
                            std::to_string(rec.external_host_bytes) + " B) for " + rec.name);
  }
  add_interval(rec.host_valid, offset, offset + bytes);
}

void ObjectTable::clear_host_valid_range(int id, size_t offset, size_t bytes) {
  if (bytes == 0) return;
  subtract_interval(get(id).host_valid, offset, offset + bytes);
}

void ObjectTable::clear_host_valid(int id) { get(id).host_valid.clear(); }

void ObjectTable::mark_dirty_range(int id, size_t offset, size_t bytes) {
  auto& rec = get(id);
  check_range(rec, offset, bytes, "mark_dirty_range");
  add_interval(rec.dirty_ranges, offset, offset + bytes);
}

void ObjectTable::clear_dirty_range(int id, size_t offset, size_t bytes) {
  auto& rec = get(id);
  subtract_interval(rec.dirty_ranges, offset, offset + bytes);
}

void ObjectTable::mark_dirty(int id, bool dirty) {
  auto& rec = get(id);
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
  const size_t cap = device_pool_.cap_bytes();
  const size_t cap_hint = (cap < std::numeric_limits<size_t>::max()) ? cap : size_t(0);
  // Virtual address space costs zero physical VRAM; reserving at least the full device VRAM once fixes the
  // DevicePool base VA permanently so pools grow/shrink in place without ever relocating live pointers.
  const size_t rounded = vmm::round_up(std::max<size_t>({va_bytes, cap_hint, tot, size_t(4) << 30}), gran);
  if (rounded <= stream_arena_va_bytes_) return;
  if (stream_arena_mapped_bytes_ > 0) {
    throw std::out_of_range(
        "paged ObjectTable::reserve_stream_arena_va: DevicePool VA is fixed once mapped (" +
        std::to_string(stream_arena_va_bytes_) + " B < requested " + std::to_string(rounded) + " B)");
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
  const size_t need = target_g - cur_g;
  const auto& api = vmm::driver();
  const int dev = device_pool_.device();

  // Fast grow-in-place: map strictly [cur_g, target_g) with zero unmaps and a permanently fixed VA base.
  std::vector<uint64_t> fresh;
  device_pool_.acquire_granules(need, &fresh, stats);
  std::vector<size_t> mapped_slots;
  mapped_slots.reserve(need);
  try {
    size_t f_idx = 0;
    for (size_t g = cur_g; g < target_g; ++g) {
      const uint64_t h = fresh[f_idx++];
      const auto t0 = vmm::Clock::now();
      vmm::check(api.map(stream_arena_va_ + g * gran, gran, 0, h, 0), "mapping streaming arena");
      if (stats) {
        stats->map_calls += 1;
        stats->map_granules += 1;
        stats->map_ms += vmm::elapsed_ms(t0);
      }
      stream_arena_granules_[g] = h;
      mapped_slots.push_back(g);
    }
    const auto t0 = vmm::Clock::now();
    vmm::access(stream_arena_va_ + cur_g * gran, need * gran, dev, /*cpu=*/false);
    if (stats) {
      stats->access_calls += 1;
      stats->access_granules += need;
      stats->access_ms += vmm::elapsed_ms(t0);
    }
  } catch (...) {
    for (size_t slot : mapped_slots) {
      api.unmap(stream_arena_va_ + slot * gran, gran);
      stream_arena_granules_[slot] = 0;
    }
    device_pool_.give_back(fresh);
    throw;
  }
  stream_arena_mapped_bytes_ = target;
}

void ObjectTable::unmap_stream_arena_tail(size_t keep_mapped_bytes, VmmStats* stats) noexcept {
  const size_t gran = device_pool_.granule();
  const size_t keep = vmm::round_up(keep_mapped_bytes, gran);
  if (!stream_arena_va_ || keep >= stream_arena_mapped_bytes_) return;
  const size_t keep_g = keep / gran;
  const size_t cur_g = stream_arena_mapped_bytes_ / gran;
  const size_t drop_g = cur_g - keep_g;
  const auto& api = vmm::driver();
  const auto t0 = vmm::Clock::now();
  if (api.unmap(stream_arena_va_ + keep_g * gran, drop_g * gran) != 0) {
    // Do not return handles to device_pool_ if cuMemUnmap failed while they are still mapped.
    return;
  }
  if (stats) {
    stats->unmap_calls += 1;
    stats->unmap_granules += drop_g;
    stats->unmap_ms += vmm::elapsed_ms(t0);
  }
  std::vector<uint64_t> ret;
  ret.reserve(drop_g);
  for (size_t g = keep_g; g < cur_g && g < stream_arena_granules_.size(); ++g) {
    if (stream_arena_granules_[g]) {
      ret.push_back(stream_arena_granules_[g]);
      stream_arena_granules_[g] = 0;
    }
  }
  stream_arena_mapped_bytes_ = keep;
  try {
    device_pool_.give_back(ret);
  } catch (...) {
  }
}

void ObjectTable::bind_arena_range(int id, size_t piece_offset, size_t bytes, size_t arena_offset) {
  auto& rec = get(id);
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
  auto& rec = get(id);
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
  for (auto& rec : objects_) rec.arena_bindings.clear();
  if (pool_arena_span_count_ > 0) {
    if (pool_resident_span_count_ == 0) {
      pool_spans_.clear();
    } else {
      for (auto it = pool_spans_.begin(); it != pool_spans_.end();) {
        if (!it->second.is_resident) it = pool_spans_.erase(it);
        else ++it;
      }
    }
    pool_arena_span_count_ = 0;
  }
  stream_arena_live_bytes_ = 0;
}

void ObjectTable::bind_resident_pool_range(int id, size_t pool_offset, size_t bytes) {
  auto& rec = get(id);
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
  }
  rec.resident_pool_offset = ObjectRecord::kNoPoolOffset;
  rec.resident_pool_bytes = 0;
}

void ObjectTable::clear_all_resident_pool_bindings() noexcept {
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
  if (rec.arena_bindings.empty() || !arena_va) return false;
  if (bytes == 0) {
    for (const auto& b : rec.arena_bindings) {
      if (offset >= b.piece_offset && offset <= b.piece_offset + b.bytes) {
        *out_addr = arena_va + b.arena_offset + (offset - b.piece_offset);
        return true;
      }
    }
    return false;
  }
  // Check whether arena_bindings cover [offset, offset + bytes) contiguously with one consistent linear base.
  const size_t target_end = offset + bytes;
  std::vector<ArenaBinding> sorted = rec.arena_bindings;
  std::sort(sorted.begin(), sorted.end(), [](const ArenaBinding& a, const ArenaBinding& b) {
    if (a.piece_offset != b.piece_offset) return a.piece_offset < b.piece_offset;
    return a.bytes > b.bytes;
  });
  size_t covered = offset;
  bool have_base = false;
  uintptr_t linear_base = 0;
  for (const auto& b : sorted) {
    const size_t b_end = b.piece_offset + b.bytes;
    if (b_end <= covered) continue;
    if (b.piece_offset > covered) return false;
    const uintptr_t b_base = arena_va + b.arena_offset - b.piece_offset;
    if (!have_base) {
      linear_base = b_base;
      have_base = true;
    } else if (b_base != linear_base) {
      return false;
    }
    covered = std::max(covered, b_end);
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
  if (stream_arena_va_ && stream_arena_mapped_bytes_ > 0) {
    const auto& api = vmm::driver();
    const size_t gran = device_pool_.granule();
    const size_t cur_g = stream_arena_mapped_bytes_ / gran;
    const auto t0 = vmm::Clock::now();
    vmm::check(api.unmap(stream_arena_va_, stream_arena_mapped_bytes_), "unmapping streaming arena");
    if (stats) {
      stats->unmap_calls += 1;
      stats->unmap_granules += cur_g;
      stats->unmap_ms += vmm::elapsed_ms(t0);
    }
    std::vector<uint64_t> ret;
    ret.reserve(cur_g);
    for (size_t g = 0; g < cur_g && g < stream_arena_granules_.size(); ++g) {
      if (stream_arena_granules_[g]) {
        ret.push_back(stream_arena_granules_[g]);
        stream_arena_granules_[g] = 0;
      }
    }
    stream_arena_mapped_bytes_ = 0;
    device_pool_.give_back(ret);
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

ObjectRecord& ObjectTable::get(int id) {
  if (id < 0 || size_t(id) >= objects_.size() || !objects_[size_t(id)].active)
    throw std::out_of_range("paged ObjectTable: invalid object id " + std::to_string(id));
  return objects_[size_t(id)];
}

size_t ObjectTable::total_mapped_device_bytes() const {
  size_t total = stream_arena_mapped_bytes_;
  for (const auto& rec : objects_) {
    if (rec.active) total += rec.mapped_bytes;
  }
  return total;
}

}  // namespace flyx::cuda::paged
