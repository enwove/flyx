// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/object_table.h"

#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "core/interfaces/resource_manifest.h"

#include <algorithm>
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

bool ObjectRecord::host_range_valid(size_t offset, size_t bytes) const {
  if (bytes == 0) return true;
  if (!host_ptr()) return false;
  if (offset > va_bytes || bytes > va_bytes - offset) return false;
  // The bound external buffer's length is a hard bound: bytes past it are not in this allocation at all.
  if (external_host && external_host_bytes > 0 && offset + bytes > external_host_bytes) return false;
  if (!contains_interval(host_valid, offset, offset + bytes)) return false;
  if (host_arena_ptr) {
    return offset + bytes <= host_arena_bytes;
  }
  if (!external_host) {
    const size_t first_g = offset / granule;
    const size_t end_g = (offset + bytes + granule - 1) / granule;
    if (end_g > host_granules.size()) return false;
    for (size_t g = first_g; g < end_g; ++g) {
      if (!host_granules[g]) return false;
    }
  }
  return true;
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

ObjectTable::ObjectTable(PagePool& device_pool, PagePool& host_pool, bool register_audit)
    : device_pool_(device_pool), host_pool_(host_pool), register_audit_(register_audit) {
  if (device_pool_.granule() != host_pool_.granule()) {
    throw std::invalid_argument("paged ObjectTable: device and host pools must share allocation granularity");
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
  release_host_scratch_arena(nullptr);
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
      api.free_va(rec.device_va, rec.va_bytes);
      rec.device_va = 0;
    }
    // Unmap all mapped host granule runs and return each run's handles right after its unmap.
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
      api.free_va(rec.host_va, rec.va_bytes);
      rec.host_va = 0;
    }
  }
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
  if (va_bytes > 0) reserved_va = vmm::reserve(va_bytes);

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
    if (reserved_va && va_bytes > 0) vmm::driver().free_va(reserved_va, va_bytes);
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
  if (rec.mapped_bytes > 0 || rec.host_mapped_bytes > 0) {
    throw std::logic_error("paged ObjectTable::grow_device_va: object '" + rec.name +
                           "' has mapped pages; growing its VA reservation is only valid between passes");
  }
  if (rec.device_va && rec.va_bytes > 0) vmm::driver().free_va(rec.device_va, rec.va_bytes);
  rec.va_bytes = rounded;
  rec.device_va = rounded > 0 ? vmm::reserve(rounded) : 0;
  rec.device_granules.assign(rounded / gran, 0);
  rec.device_refs.assign(rounded / gran, 0);
  if (!rec.host_va) rec.host_granules.assign(rounded / gran, 0);
}

void ObjectTable::set_logical_bytes(int id, size_t bytes) {
  auto& rec = get(id);
  if (bytes > rec.va_bytes)
    throw std::out_of_range("paged ObjectTable: logical bytes (" + std::to_string(bytes) + ") exceed reserved VA (" +
                            std::to_string(rec.va_bytes) + ") for " + rec.name);
  rec.logical_bytes = bytes;
}

void ObjectTable::set_host_pageable(int id, bool host_pageable) { get(id).host_pageable = host_pageable; }

void ObjectTable::set_planned_host_pageable(int id, int8_t planned_host_pageable) {
  get(id).planned_host_pageable = planned_host_pageable;
}

void ObjectTable::set_compute_target(int id, int8_t compute_target) { get(id).compute_target = compute_target; }

void ObjectTable::ensure_host_backing_range(int id, size_t offset, size_t bytes, VmmStats* stats) {
  auto& rec = get(id);
  if (bytes == 0) return;
  check_range(rec, offset, bytes, "ensure_host_backing_range");
  if (rec.external_host) {
    // The caller's pinned buffer is the only host backing there is: a range past its length would write past the
    // allocation (heap corruption), so refuse it here, before any D2H copy is enqueued.
    if (rec.external_host_bytes > 0 && offset + bytes > rec.external_host_bytes) {
      throw std::out_of_range("paged ObjectTable::ensure_host_backing_range: range [" + std::to_string(offset) +
                              ", " + std::to_string(offset + bytes) + ") exceeds external host buffer (" +
                              std::to_string(rec.external_host_bytes) + " B) for " + rec.name);
    }
    return;
  }

  // Non-persistent objects use a first-fit slice inside the pre-mapped pinned host scratch arena when available,
  // avoiding per-step WDDM cuMemMap/cuMemSetAccess/cuMemUnmap stalls (~25-35 ms per step on 32K ring-2).
  if (!rec.persistent && host_scratch_va_ && host_scratch_mapped_bytes_ > 0) {
    const size_t need_end = offset + bytes;
    if (rec.host_arena_ptr) {
      if (need_end <= rec.host_arena_bytes) return;
      // Cannot resize in place if a larger range is requested later; fall back to pool-backed host VA.
    } else if (rec.host_mapped_bytes == 0) {
      const size_t want_bytes =
          vmm::round_up(std::max(need_end, rec.host_scratch_hint_bytes), size_t(256));
      size_t cursor = 0;
      bool placed = false;
      for (const auto& iv : host_scratch_used_) {
        if (iv.first >= cursor && iv.first - cursor >= want_bytes) {
          placed = true;
          break;
        }
        cursor = std::max(cursor, iv.second);
      }
      if (!placed && host_scratch_mapped_bytes_ >= cursor &&
          host_scratch_mapped_bytes_ - cursor >= want_bytes) {
        placed = true;
      }
      if (placed) {
        rec.host_arena_off = cursor;
        rec.host_arena_bytes = want_bytes;
        rec.host_arena_ptr = reinterpret_cast<uint8_t*>(host_scratch_va_) + cursor;
        add_interval(host_scratch_used_, cursor, cursor + want_bytes);
        return;
      }
    }
  }

  const size_t gran = host_pool_.granule();
  const size_t first_g = offset / gran;
  const size_t end_g = (offset + bytes + gran - 1) / gran;

  size_t need_granules = 0;
  for (size_t g = first_g; g < end_g; ++g) {
    if (!rec.host_granules[g]) ++need_granules;
  }
  if (need_granules == 0) return;

  if (!rec.host_va) rec.host_va = vmm::reserve(rec.va_bytes);

  std::vector<uint64_t> fresh;
  host_pool_.acquire_granules(need_granules, &fresh, stats);

  const auto& api = vmm::driver();
  const int dev = host_pool_.device();
  std::vector<size_t> mapped_slots;
  mapped_slots.reserve(need_granules);

  try {
    size_t f_idx = 0;
    size_t g = first_g;
    while (g < end_g) {
      if (rec.host_granules[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      while (g < end_g && !rec.host_granules[g]) {
        const uint64_t h = fresh[f_idx++];
        const auto t0 = vmm::Clock::now();
        vmm::check(api.map(rec.host_va + g * gran, gran, 0, h, 0), "mapping pinned host backing");
        if (stats) {
          stats->map_calls += 1;
          stats->map_granules += 1;
          stats->map_ms += vmm::elapsed_ms(t0);
        }
        rec.host_granules[g] = h;
        mapped_slots.push_back(g);
        ++g;
      }
      const size_t run_granules = g - run_start;
      const auto t0 = vmm::Clock::now();
      vmm::access(rec.host_va + run_start * gran, run_granules * gran, dev, /*cpu=*/true);
      if (stats) {
        stats->access_calls += 1;
        stats->access_granules += run_granules;
        stats->access_ms += vmm::elapsed_ms(t0);
      }
    }
  } catch (...) {
    for (size_t slot : mapped_slots) {
      api.unmap(rec.host_va + slot * gran, gran);
      rec.host_granules[slot] = 0;
    }
    host_pool_.give_back(fresh);
    throw;
  }

  rec.host_mapped_bytes += need_granules * gran;
}

void ObjectTable::release_host_backing(int id, VmmStats* stats) {
  auto& rec = get(id);
  if (rec.external_host) return;
  if (rec.host_arena_ptr) {
    subtract_interval(host_scratch_used_, rec.host_arena_off, rec.host_arena_off + rec.host_arena_bytes);
    rec.host_arena_ptr = nullptr;
    rec.host_arena_off = 0;
    rec.host_arena_bytes = 0;
    rec.host_valid.clear();
    return;
  }
  if (!rec.host_va || rec.host_mapped_bytes == 0) {
    rec.host_valid.clear();
    return;
  }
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
    // Return this run's handles now, not after the loop, so a throwing unmap cannot strand them.
    host_pool_.give_back(run_ret);
  }
  rec.host_valid.clear();
}

void ObjectTable::set_host_scratch_hint(int id, size_t bytes) {
  get(id).host_scratch_hint_bytes = bytes;
}

void ObjectTable::ensure_host_scratch_arena(size_t target_bytes, VmmStats* stats) {
  const size_t gran = host_pool_.granule();
  const size_t want = vmm::round_up(target_bytes, gran);
  if (want <= host_scratch_mapped_bytes_) return;
  if (want > host_scratch_va_bytes_) {
    if (!host_scratch_used_.empty()) {
      throw std::logic_error("paged ObjectTable::ensure_host_scratch_arena: cannot grow VA while slices are live");
    }
    release_host_scratch_arena(stats);
    host_scratch_va_ = vmm::reserve(want);
    host_scratch_va_bytes_ = want;
    host_scratch_granules_.assign(want / gran, 0);
  }
  const size_t old_g = host_scratch_mapped_bytes_ / gran;
  const size_t new_g = want / gran;
  const size_t add_g = new_g - old_g;
  std::vector<uint64_t> fresh;
  host_pool_.acquire_granules(add_g, &fresh, stats);
  const auto& api = vmm::driver();
  const int dev = host_pool_.device();
  size_t mapped = 0;
  try {
    for (size_t i = 0; i < add_g; ++i) {
      const size_t g = old_g + i;
      const auto t0 = vmm::Clock::now();
      vmm::check(api.map(host_scratch_va_ + g * gran, gran, 0, fresh[i], 0), "mapping pinned host scratch arena");
      if (stats) {
        stats->map_calls += 1;
        stats->map_granules += 1;
        stats->map_ms += vmm::elapsed_ms(t0);
      }
      host_scratch_granules_[g] = fresh[i];
      ++mapped;
    }
    const auto t0 = vmm::Clock::now();
    vmm::access(host_scratch_va_ + old_g * gran, add_g * gran, dev, /*cpu=*/true);
    if (stats) {
      stats->access_calls += 1;
      stats->access_granules += add_g;
      stats->access_ms += vmm::elapsed_ms(t0);
    }
  } catch (...) {
    for (size_t i = 0; i < mapped; ++i) {
      api.unmap(host_scratch_va_ + (old_g + i) * gran, gran);
      host_scratch_granules_[old_g + i] = 0;
    }
    host_pool_.give_back(fresh);
    throw;
  }
  host_scratch_mapped_bytes_ = want;
}

void ObjectTable::release_host_scratch_arena(VmmStats* stats) noexcept {
  for (auto& rec : objects_) {
    if (rec.host_arena_ptr) {
      rec.host_arena_ptr = nullptr;
      rec.host_arena_off = 0;
      rec.host_arena_bytes = 0;
      rec.host_valid.clear();
    }
  }
  host_scratch_used_.clear();
  const auto& api = vmm::driver();
  const size_t gran = host_pool_.granule();
  if (host_scratch_va_ && host_scratch_mapped_bytes_ > 0) {
    const auto t0 = vmm::Clock::now();
    api.unmap(host_scratch_va_, host_scratch_mapped_bytes_);
    if (stats) {
      stats->unmap_calls += 1;
      stats->unmap_granules += host_scratch_mapped_bytes_ / gran;
      stats->unmap_ms += vmm::elapsed_ms(t0);
    }
    std::vector<uint64_t> ret;
    ret.reserve(host_scratch_granules_.size());
    for (uint64_t h : host_scratch_granules_) {
      if (h) ret.push_back(h);
    }
    host_scratch_granules_.clear();
    host_scratch_mapped_bytes_ = 0;
    try {
      host_pool_.give_back(ret);
    } catch (...) {
    }
  }
  if (host_scratch_va_ && host_scratch_va_bytes_ > 0) {
    api.free_va(host_scratch_va_, host_scratch_va_bytes_);
    host_scratch_va_ = 0;
    host_scratch_va_bytes_ = 0;
  }
}

void ObjectTable::force_unmap_granule_range(ObjectRecord& rec, size_t first_g, size_t end_g, VmmStats* stats) {
  const auto& api = vmm::driver();
  const size_t gran = device_pool_.granule();
  size_t g = first_g;
  while (g < end_g && g < rec.device_granules.size()) {
    if (!rec.device_granules[g]) {
      ++g;
      continue;
    }
    const size_t run_start = g;
    while (g < end_g && g < rec.device_granules.size() && rec.device_granules[g]) ++g;
    const size_t run_granules = g - run_start;
    const auto t0 = vmm::Clock::now();
    vmm::check(api.unmap(rec.device_va + run_start * gran, run_granules * gran), "unmapping device pages");
    if (stats) {
      stats->unmap_calls += 1;
      stats->unmap_granules += run_granules;
      stats->unmap_ms += vmm::elapsed_ms(t0);
    }
    std::vector<uint64_t> run_ret;
    run_ret.reserve(run_granules);
    for (size_t s = run_start; s < g; ++s) {
      run_ret.push_back(rec.device_granules[s]);
      rec.device_granules[s] = 0;
      rec.device_refs[s] = 0;
    }
    rec.mapped_bytes -= run_granules * gran;
    // Return this run's handles now: if a later run's unmap throws, earlier runs are already back in the pool.
    device_pool_.give_back(run_ret);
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

  size_t need_granules = 0;
  for (size_t g = first_g; g < end_g; ++g) {
    if (!rec.device_granules[g]) ++need_granules;
  }

  if (need_granules > 0) {
    std::vector<uint64_t> fresh;
    device_pool_.acquire_granules(need_granules, &fresh, stats);
    const auto& api = vmm::driver();
    const int dev = device_pool_.device();
    std::vector<size_t> mapped_slots;
    mapped_slots.reserve(need_granules);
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
      device_pool_.give_back(fresh);
      throw;
    }
    rec.mapped_bytes += need_granules * gran;
  }

  for (size_t g = first_g; g < end_g; ++g) {
    rec.device_refs[g] += 1;
  }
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

  const auto& api = vmm::driver();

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
    const size_t run_granules = g - run_start;
    const auto t0 = vmm::Clock::now();
    vmm::check(api.unmap(rec.device_va + run_start * gran, run_granules * gran), "unmapping device pages");
    if (stats) {
      stats->unmap_calls += 1;
      stats->unmap_granules += run_granules;
      stats->unmap_ms += vmm::elapsed_ms(t0);
    }
    std::vector<uint64_t> run_ret;
    run_ret.reserve(run_granules);
    for (size_t s = run_start; s < g; ++s) {
      run_ret.push_back(rec.device_granules[s]);
      rec.device_granules[s] = 0;
      rec.device_refs[s] = 0;
    }
    rec.mapped_bytes -= run_granules * gran;
    // Return this run's handles now: if a later run's unmap throws, earlier runs are already back in the pool
    // instead of stranded as lent-but-unmapped.
    device_pool_.give_back(run_ret);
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
    // Delta grow: map strictly [cur_g, target_g) with whole-prefix refcounts (1 per granule); retained prefix
    // [0, cur_g) is untouched. (Not via acquire_device_range, which would flip the object to interval mode.)
    const size_t need = target_g - cur_g;
    std::vector<uint64_t> fresh;
    device_pool_.acquire_granules(need, &fresh, stats);
    const auto& api = vmm::driver();
    const int dev = device_pool_.device();
    std::vector<size_t> mapped_slots;
    mapped_slots.reserve(need);
    try {
      size_t f_idx = 0;
      for (size_t g = cur_g; g < target_g; ++g) {
        const uint64_t h = fresh[f_idx++];
        const auto t0 = vmm::Clock::now();
        vmm::check(api.map(rec.device_va + g * gran, gran, 0, h, 0), "mapping device pages");
        if (stats) {
          stats->map_calls += 1;
          stats->map_granules += 1;
          stats->map_ms += vmm::elapsed_ms(t0);
        }
        rec.device_granules[g] = h;
        rec.device_refs[g] = 1;
        mapped_slots.push_back(g);
      }
      const auto t0 = vmm::Clock::now();
      vmm::access(rec.device_va + cur_g * gran, need * gran, dev, /*cpu=*/false);
      if (stats) {
        stats->access_calls += 1;
        stats->access_granules += need;
        stats->access_ms += vmm::elapsed_ms(t0);
      }
    } catch (...) {
      for (size_t slot : mapped_slots) {
        api.unmap(rec.device_va + slot * gran, gran);
        rec.device_granules[slot] = 0;
        rec.device_refs[slot] = 0;
      }
      device_pool_.give_back(fresh);
      throw;
    }
    rec.mapped_bytes += need * gran;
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
  const size_t rounded = vmm::round_up(va_bytes, gran);
  if (rounded <= stream_arena_va_bytes_) return;
  if (stream_arena_mapped_bytes_ > 0) {
    throw std::logic_error(
        "paged ObjectTable::reserve_stream_arena_va: streaming arena already has mapped pages (use "
        "ensure_stream_arena between passes to grow)");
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

  const size_t cur_g = stream_arena_mapped_bytes_ / gran;
  const size_t target_g = target / gran;
  const size_t need = target_g - cur_g;
  const auto& api = vmm::driver();
  const int dev = device_pool_.device();

  if (target <= stream_arena_va_bytes_) {
    // Fast grow-in-place: map strictly [cur_g, target_g) with zero unmaps.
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
    return;
  }

  // Grow VA reservation between passes (requires zero active streamed bindings).
  if (stream_arena_live_bytes_ > 0) {
    throw std::logic_error(
        "paged ObjectTable::ensure_stream_arena: cannot grow arena VA while streamed lifetimes are bound");
  }
  uintptr_t new_va = vmm::reserve(target);
  std::vector<uint64_t> fresh;
  try {
    device_pool_.acquire_granules(need, &fresh, stats);
  } catch (...) {
    api.free_va(new_va, target);
    throw;
  }

  // Keep existing handles alive while relocating VA from old reservation to new_va.
  std::vector<uint64_t> all_handles;
  all_handles.reserve(target_g);
  for (size_t g = 0; g < cur_g; ++g) all_handles.push_back(stream_arena_granules_[g]);
  for (uint64_t h : fresh) all_handles.push_back(h);

  if (stream_arena_va_ && cur_g > 0) {
    const auto t0 = vmm::Clock::now();
    vmm::check(api.unmap(stream_arena_va_, cur_g * gran), "relocating streaming arena VA");
    if (stats) {
      stats->unmap_calls += 1;
      stats->unmap_granules += cur_g;
      stats->unmap_ms += vmm::elapsed_ms(t0);
    }
  }
  if (stream_arena_va_ && stream_arena_va_bytes_ > 0) {
    api.free_va(stream_arena_va_, stream_arena_va_bytes_);
    stream_arena_va_ = 0;
    stream_arena_va_bytes_ = 0;
    stream_arena_mapped_bytes_ = 0;
    stream_arena_granules_.clear();
  }

  std::vector<size_t> mapped_slots;
  mapped_slots.reserve(target_g);
  try {
    for (size_t g = 0; g < target_g; ++g) {
      const auto t0 = vmm::Clock::now();
      vmm::check(api.map(new_va + g * gran, gran, 0, all_handles[g], 0), "mapping streaming arena");
      if (stats) {
        stats->map_calls += 1;
        stats->map_granules += 1;
        stats->map_ms += vmm::elapsed_ms(t0);
      }
      mapped_slots.push_back(g);
    }
    const auto t0 = vmm::Clock::now();
    vmm::access(new_va, target, dev, /*cpu=*/false);
    if (stats) {
      stats->access_calls += 1;
      stats->access_granules += target_g;
      stats->access_ms += vmm::elapsed_ms(t0);
    }
  } catch (...) {
    for (size_t slot : mapped_slots) api.unmap(new_va + slot * gran, gran);
    api.free_va(new_va, target);
    device_pool_.give_back(all_handles);
    throw;
  }

  stream_arena_va_ = new_va;
  stream_arena_va_bytes_ = target;
  stream_arena_mapped_bytes_ = target;
  stream_arena_granules_ = std::move(all_handles);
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
  // bindings may share pool bytes.
  const size_t new_end = arena_offset + bytes;
  for (const auto& other : objects_) {
    if (!other.active) continue;
    if (other.is_pool_resident()) {
      const size_t r_lo = other.resident_pool_offset;
      const size_t r_hi = r_lo + other.resident_pool_bytes;
      if (arena_offset < r_hi && r_lo < new_end) {
        throw std::logic_error("paged ObjectTable::bind_arena_range: arena range [" + std::to_string(arena_offset) +
                               ", " + std::to_string(new_end) + ") for '" + rec.name +
                               "' overlaps resident pool range [" + std::to_string(r_lo) + ", " +
                               std::to_string(r_hi) + ") of '" + other.name + "'");
      }
    }
    if (other.arena_bindings.empty()) continue;
    for (const auto& b : other.arena_bindings) {
      const size_t b_end = b.arena_offset + b.bytes;
      if (arena_offset < b_end && b.arena_offset < new_end) {
        throw std::logic_error("paged ObjectTable::bind_arena_range: arena range [" + std::to_string(arena_offset) +
                               ", " + std::to_string(new_end) + ") for '" + rec.name +
                               "' overlaps live arena binding [" + std::to_string(b.arena_offset) + ", " +
                               std::to_string(b_end) + ") of '" + other.name + "'");
      }
    }
  }
  rec.arena_bindings.push_back({piece_offset, bytes, arena_offset});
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
  rec.arena_bindings.assign(next.rbegin(), next.rend());
  stream_arena_live_bytes_ = stream_arena_live_bytes_ >= bytes ? (stream_arena_live_bytes_ - bytes) : 0;
}

void ObjectTable::clear_all_arena_bindings() noexcept {
  for (auto& rec : objects_) rec.arena_bindings.clear();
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
  for (const auto& other : objects_) {
    if (!other.active || other.id == id) continue;
    if (other.is_pool_resident()) {
      const size_t o_lo = other.resident_pool_offset;
      const size_t o_hi = o_lo + other.resident_pool_bytes;
      if (pool_offset < o_hi && o_lo < new_end) {
        throw std::logic_error("paged ObjectTable::bind_resident_pool_range: pool range [" +
                               std::to_string(pool_offset) + ", " + std::to_string(new_end) + ") for '" + rec.name +
                               "' overlaps resident pool range [" + std::to_string(o_lo) + ", " +
                               std::to_string(o_hi) + ") of '" + other.name + "'");
      }
    }
    for (const auto& b : other.arena_bindings) {
      const size_t b_end = b.arena_offset + b.bytes;
      if (pool_offset < b_end && b.arena_offset < new_end) {
        throw std::logic_error("paged ObjectTable::bind_resident_pool_range: pool range [" +
                               std::to_string(pool_offset) + ", " + std::to_string(new_end) + ") for '" + rec.name +
                               "' overlaps live arena binding [" + std::to_string(b.arena_offset) + ", " +
                               std::to_string(b_end) + ") of '" + other.name + "'");
      }
    }
  }
  rec.resident_pool_offset = pool_offset;
  rec.resident_pool_bytes = bytes;
}

void ObjectTable::unbind_resident_pool_range(int id) noexcept {
  if (id < 0 || size_t(id) >= objects_.size()) return;
  auto& rec = objects_[size_t(id)];
  rec.resident_pool_offset = ObjectRecord::kNoPoolOffset;
  rec.resident_pool_bytes = 0;
}

void ObjectTable::clear_all_resident_pool_bindings() noexcept {
  for (auto& rec : objects_) {
    rec.resident_pool_offset = ObjectRecord::kNoPoolOffset;
    rec.resident_pool_bytes = 0;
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
