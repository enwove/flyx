// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/object_table.h"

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

bool ObjectRecord::host_range_backed(size_t offset, size_t bytes) const {
  if (bytes == 0) return true;
  if (!host_ptr()) return false;
  if (offset > va_bytes || bytes > va_bytes - offset) return false;
  // The bound external buffer's length is a hard bound: bytes past it are not in this allocation at all.
  if (external_host) return external_host_bytes == 0 || offset + bytes <= external_host_bytes;
  if (host_arena_ptr) return offset + bytes <= host_arena_bytes;
  if (tier_arena_ptr) return offset + bytes <= tier_arena_bytes;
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
  release_host_scratch_arena(nullptr);
  release_all_tier_arenas();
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
      api.free_va(rec.host_va, rec.va_bytes);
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
    rec.tier_arena_seg = -1;
    rec.tier_arena_ptr = nullptr;
    rec.tier_arena_base = nullptr;
    rec.tier_arena_off = 0;
    rec.tier_arena_bytes = 0;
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
  if (host_ptr) {
    rec.host_tier = rec.host_pageable ? HostTier::pageable : HostTier::pinned;
  } else if (!rec.tier_arena_ptr && !rec.host_arena_ptr && rec.host_mapped_bytes == 0 &&
             rec.pageable_committed_bytes == 0) {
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
  if (rec.device_va && rec.va_bytes > 0) vmm::driver().free_va(rec.device_va, rec.va_bytes);
  if (rec.pageable_va && rec.pageable_va_bytes > 0) {
    PageablePool::free_va(rec.pageable_va, rec.pageable_va_bytes);
    rec.pageable_va = nullptr;
    rec.pageable_va_bytes = 0;
  }
  rec.va_bytes = rounded;
  rec.device_va = rounded > 0 ? vmm::reserve(rounded) : 0;
  rec.device_granules.assign(rounded / gran, 0);
  rec.device_refs.assign(rounded / gran, 0);
  if (!rec.host_va) rec.host_granules.assign(rounded / gran, 0);
  rec.pageable_granules.assign(rounded / gran, 0);
  rec.pageable_ws_locked.assign(rounded / gran, 0);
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

void ObjectTable::alloc_tier_arena_slice(ObjectRecord& rec, size_t want_bytes, HostTier tier, VmmStats* stats) {
  const size_t gran = device_pool_.granule();
  const size_t want_aligned = vmm::round_up(std::max<size_t>(want_bytes, size_t(256)), size_t(256));
  auto& segs = (tier == HostTier::pinned) ? pinned_arena_ : pageable_arena_;

  // First-fit search in existing segments of `tier`. For pinned tier arenas, prefer spans whose granules are
  // already mapped (minimum unmapped granule count, stopping immediately on 0) so batched transitions reuse
  // recently freed host spans with zero WDDM cuMemMap / cuMemSetAccess / cuMemUnmap calls.
  int chosen_seg = -1;
  size_t chosen_off = 0;
  size_t best_need_g = std::numeric_limits<size_t>::max();
  for (size_t si = 0; si < segs.size(); ++si) {
    const auto& seg = segs[si];
    for (const auto& sp : seg.free_spans) {
      if (sp.second < sp.first || sp.second - sp.first < want_aligned) continue;
      if (tier != HostTier::pinned) {
        chosen_seg = int(si);
        chosen_off = sp.first;
        best_need_g = 0;
        break;
      }
      const size_t fg = sp.first / gran;
      const size_t eg = (sp.first + want_aligned + gran - 1) / gran;
      size_t unmapped = 0;
      for (size_t g = fg; g < eg; ++g) {
        if (!seg.pinned_handles[g]) ++unmapped;
      }
      if (unmapped < best_need_g) {
        chosen_seg = int(si);
        chosen_off = sp.first;
        best_need_g = unmapped;
        if (best_need_g == 0) break;
      }
    }
    if (chosen_seg >= 0 && best_need_g == 0) break;
  }

  if (chosen_seg < 0) {
    // Size the new VA reservation to hold all registered expert_group objects contiguously (0 physical RAM until
    // granules are mapped/committed) so same-layer experts pack back-to-back for StepExecutor coalescing.
    size_t hint = 0;
    for (const auto& o : objects_) {
      if (!o.active || o.kind != ObjectClass::expert_group) continue;
      const size_t ob = o.logical_bytes > 0 ? o.logical_bytes : o.va_bytes;
      hint += vmm::round_up(ob, size_t(256));
    }
    size_t seg_va = vmm::round_up(std::max({want_aligned, hint, size_t(256) << 20}), gran);
    HostArenaSegment seg;
    seg.tier = tier;
    seg.granule = gran;
    if (tier == HostTier::pinned) {
      try {
        seg.va_base = vmm::reserve(seg_va);
      } catch (...) {
        const size_t fallback_va = vmm::round_up(std::max(want_aligned, size_t(1) << 30), gran);
        if (fallback_va >= seg_va) throw;
        seg_va = fallback_va;
        seg.va_base = vmm::reserve(seg_va);
      }
      seg.va_bytes = seg_va;
      const size_t ng = seg_va / gran;
      seg.granule_refs.assign(ng, 0);
      seg.pinned_handles.assign(ng, 0);
    } else {
      seg.va_base = reinterpret_cast<uintptr_t>(PageablePool::reserve_va(seg_va));
      seg.va_bytes = seg_va;
      const size_t ng = seg_va / gran;
      seg.granule_refs.assign(ng, 0);
      seg.pageable_committed.assign(ng, 0);
      seg.pageable_ws_locked.assign(ng, 0);
    }
    seg.free_spans.push_back({0, seg_va});
    chosen_seg = int(segs.size());
    chosen_off = 0;
    segs.push_back(std::move(seg));
  }

  auto& seg = segs[size_t(chosen_seg)];
  subtract_interval(seg.free_spans, chosen_off, chosen_off + want_aligned);

  const size_t first_g = chosen_off / gran;
  const size_t end_g = (chosen_off + want_aligned + gran - 1) / gran;

  if (tier == HostTier::pinned) {
    size_t need_g = 0;
    size_t reused_idle_g = 0;
    for (size_t g = first_g; g < end_g; ++g) {
      if (seg.granule_refs[g] == 0) {
        if (seg.pinned_handles[g]) ++reused_idle_g;
        else ++need_g;
      }
      seg.granule_refs[g] += 1;
    }
    pinned_arena_idle_bytes_ =
        pinned_arena_idle_bytes_ >= reused_idle_g * gran ? (pinned_arena_idle_bytes_ - reused_idle_g * gran) : 0;
    auto rollback_refs = [&]() noexcept {
      for (size_t g = first_g; g < end_g; ++g) {
        if (seg.granule_refs[g] > 0) --seg.granule_refs[g];
        if (seg.granule_refs[g] == 0 && seg.pinned_handles[g]) pinned_arena_idle_bytes_ += gran;
      }
      add_interval(seg.free_spans, chosen_off, chosen_off + want_aligned);
    };
    if (need_g > 0) {
      std::vector<uint64_t> fresh;
      try {
        acquire_host_granules_reclaiming(need_g, &fresh, stats);
      } catch (...) {
        rollback_refs();
        throw;
      }
      const auto& api = vmm::driver();
      const int dev = host_pool_.device();
      std::vector<size_t> mapped_slots;
      mapped_slots.reserve(need_g);
      try {
        size_t f_idx = 0;
        size_t g = first_g;
        while (g < end_g) {
          if (seg.pinned_handles[g]) {
            ++g;
            continue;
          }
          const size_t run_start = g;
          while (g < end_g && !seg.pinned_handles[g]) {
            const uint64_t h = fresh[f_idx++];
            const auto t0 = vmm::Clock::now();
            vmm::check(api.map(seg.va_base + g * gran, gran, 0, h, 0), "mapping pinned host arena");
            if (stats) {
              stats->map_calls += 1;
              stats->map_granules += 1;
              stats->map_ms += vmm::elapsed_ms(t0);
            }
            seg.pinned_handles[g] = h;
            mapped_slots.push_back(g);
            ++g;
          }
          const size_t run_g = g - run_start;
          const auto t0 = vmm::Clock::now();
          vmm::access(seg.va_base + run_start * gran, run_g * gran, dev, /*cpu=*/true);
          if (stats) {
            stats->access_calls += 1;
            stats->access_granules += run_g;
            stats->access_ms += vmm::elapsed_ms(t0);
          }
        }
      } catch (...) {
        for (size_t slot : mapped_slots) {
          (void)api.unmap(seg.va_base + slot * gran, gran);
          seg.pinned_handles[slot] = 0;
        }
        host_pool_.give_back(fresh);
        rollback_refs();
        throw;
      }
      seg.backed_bytes += need_g * gran;
    }
  } else {
    size_t reused_idle_g = 0;
    for (size_t g = first_g; g < end_g; ++g) {
      if (seg.granule_refs[g] == 0 && seg.pageable_committed[g]) ++reused_idle_g;
      seg.granule_refs[g] += 1;
    }
    pageable_arena_idle_bytes_ =
        pageable_arena_idle_bytes_ >= reused_idle_g * gran ? (pageable_arena_idle_bytes_ - reused_idle_g * gran) : 0;
    std::vector<std::pair<size_t, size_t>> committed_runs;
    try {
      size_t g = first_g;
      while (g < end_g) {
        if (seg.pageable_committed[g]) {
          ++g;
          continue;
        }
        const size_t run_start = g;
        while (g < end_g && !seg.pageable_committed[g]) ++g;
        const size_t run_g = g - run_start;
        commit_pageable_range_reclaiming(reinterpret_cast<uint8_t*>(seg.va_base), run_start * gran, run_g * gran);
        for (size_t s = run_start; s < g; ++s) seg.pageable_committed[s] = 1;
        committed_runs.push_back({run_start, run_g});
        seg.backed_bytes += run_g * gran;
      }
    } catch (...) {
      for (const auto& [rs, rg] : committed_runs) {
        pageable_pool_->decommit_range(reinterpret_cast<uint8_t*>(seg.va_base), rs * gran, rg * gran);
        for (size_t s = rs; s < rs + rg; ++s) seg.pageable_committed[s] = 0;
        seg.backed_bytes = seg.backed_bytes >= rg * gran ? (seg.backed_bytes - rg * gran) : 0;
      }
      for (size_t g = first_g; g < end_g; ++g) {
        if (seg.granule_refs[g] > 0) --seg.granule_refs[g];
        if (seg.granule_refs[g] == 0 && seg.pageable_committed[g]) pageable_arena_idle_bytes_ += gran;
      }
      add_interval(seg.free_spans, chosen_off, chosen_off + want_aligned);
      throw;
    }
  }

  rec.tier_arena_seg = chosen_seg;
  rec.tier_arena_off = chosen_off;
  rec.tier_arena_bytes = want_aligned;
  rec.tier_arena_ptr = reinterpret_cast<uint8_t*>(seg.va_base + chosen_off);
  rec.tier_arena_base = reinterpret_cast<const uint8_t*>(seg.va_base);
  rec.host_tier = tier;
  rec.host_pageable = (tier == HostTier::pageable);
}

void ObjectTable::free_tier_arena_slice(ObjectRecord& rec, VmmStats* stats) noexcept {
  if (!rec.tier_arena_ptr || rec.tier_arena_seg < 0) return;
  auto& segs = (rec.host_tier == HostTier::pinned) ? pinned_arena_ : pageable_arena_;
  if (size_t(rec.tier_arena_seg) < segs.size()) {
    auto& seg = segs[size_t(rec.tier_arena_seg)];
    const size_t gran = seg.granule;
    const size_t first_g = rec.tier_arena_off / gran;
    const size_t end_g = (rec.tier_arena_off + rec.tier_arena_bytes + gran - 1) / gran;
    add_interval(seg.free_spans, rec.tier_arena_off, rec.tier_arena_off + rec.tier_arena_bytes);
    for (size_t g = first_g; g < end_g && g < seg.granule_refs.size(); ++g) {
      if (seg.granule_refs[g] > 0) {
        --seg.granule_refs[g];
        if (seg.tier == HostTier::pinned && seg.granule_refs[g] == 0 && seg.pinned_handles[g]) {
          pinned_arena_idle_bytes_ += gran;
        } else if (seg.tier == HostTier::pageable && seg.granule_refs[g] == 0 && seg.pageable_committed[g]) {
          pageable_arena_idle_bytes_ += gran;
        }
      }
    }
    if (seg.tier == HostTier::pinned) {
      if (!host_arena_defer_unmap_ && !lazy_pinned_arena_unmap_) {
        const auto& api = vmm::driver();
        size_t g = first_g;
        while (g < end_g && g < seg.granule_refs.size()) {
          if (seg.granule_refs[g] != 0 || !seg.pinned_handles[g]) {
            ++g;
            continue;
          }
          const size_t run_start = g;
          std::vector<uint64_t> ret;
          while (g < end_g && g < seg.granule_refs.size() && seg.granule_refs[g] == 0 && seg.pinned_handles[g]) {
            ret.push_back(seg.pinned_handles[g]);
            seg.pinned_handles[g] = 0;
            ++g;
          }
          const size_t run_g = g - run_start;
          const auto t0 = vmm::Clock::now();
          if (api.unmap(seg.va_base + run_start * gran, run_g * gran) == CUDA_SUCCESS) {
            if (stats) {
              stats->unmap_calls += 1;
              stats->unmap_granules += run_g;
              stats->unmap_ms += vmm::elapsed_ms(t0);
            }
            seg.backed_bytes = seg.backed_bytes >= run_g * gran ? (seg.backed_bytes - run_g * gran) : 0;
            pinned_arena_idle_bytes_ =
                pinned_arena_idle_bytes_ >= run_g * gran ? (pinned_arena_idle_bytes_ - run_g * gran) : 0;
            try {
              host_pool_.give_back(ret);
            } catch (...) {
            }
          }
        }
      }
    } else {
      if (!host_arena_defer_unmap_ && !lazy_pageable_arena_decommit_) {
        size_t g = first_g;
        while (g < end_g && g < seg.granule_refs.size()) {
          if (seg.granule_refs[g] != 0 || !seg.pageable_committed[g]) {
            ++g;
            continue;
          }
          const size_t run_start = g;
          while (g < end_g && g < seg.granule_refs.size() && seg.granule_refs[g] == 0 && seg.pageable_committed[g]) {
            seg.pageable_committed[g] = 0;
            ++g;
          }
          size_t u = run_start;
          while (u < g) {
            if (!seg.pageable_ws_locked[u]) {
              ++u;
              continue;
            }
            const size_t u0 = u;
            while (u < g && seg.pageable_ws_locked[u]) {
              seg.pageable_ws_locked[u] = 0;
              ++u;
            }
            unlock_working_set_range(reinterpret_cast<uint8_t*>(seg.va_base + u0 * gran), (u - u0) * gran);
          }
          const size_t run_g = g - run_start;
          const size_t run_bytes = run_g * gran;
          pageable_pool_->decommit_range(reinterpret_cast<uint8_t*>(seg.va_base), run_start * gran, run_bytes);
          seg.backed_bytes = seg.backed_bytes >= run_bytes ? (seg.backed_bytes - run_bytes) : 0;
          pageable_arena_idle_bytes_ =
              pageable_arena_idle_bytes_ >= run_bytes ? (pageable_arena_idle_bytes_ - run_bytes) : 0;
        }
      }
    }
  }
  rec.tier_arena_seg = -1;
  rec.tier_arena_ptr = nullptr;
  rec.tier_arena_base = nullptr;
  rec.tier_arena_off = 0;
  rec.tier_arena_bytes = 0;
  rec.host_tier = HostTier::none;
}

size_t ObjectTable::reclaim_idle_pinned_arena(size_t need_bytes, VmmStats* stats) noexcept {
  if (need_bytes == 0 || pinned_arena_idle_bytes_ == 0) return 0;
  const auto& api = vmm::driver();
  size_t reclaimed = 0;
  for (auto& seg : pinned_arena_) {
    const size_t gran = seg.granule;
    size_t g = 0;
    while (g < seg.granule_refs.size() && reclaimed < need_bytes) {
      if (seg.granule_refs[g] != 0 || !seg.pinned_handles[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      const size_t rem_g =
          (need_bytes == std::numeric_limits<size_t>::max())
              ? (seg.granule_refs.size() - g)
              : ((need_bytes - reclaimed + gran - 1) / gran);
      std::vector<uint64_t> ret;
      while (g < seg.granule_refs.size() && ret.size() < rem_g && seg.granule_refs[g] == 0 && seg.pinned_handles[g]) {
        ret.push_back(seg.pinned_handles[g]);
        seg.pinned_handles[g] = 0;
        ++g;
      }
      const size_t run_g = g - run_start;
      const auto t0 = vmm::Clock::now();
      if (api.unmap(seg.va_base + run_start * gran, run_g * gran) == CUDA_SUCCESS) {
        if (stats) {
          stats->unmap_calls += 1;
          stats->unmap_granules += run_g;
          stats->unmap_ms += vmm::elapsed_ms(t0);
        }
        const size_t run_bytes = run_g * gran;
        seg.backed_bytes = seg.backed_bytes >= run_bytes ? (seg.backed_bytes - run_bytes) : 0;
        pinned_arena_idle_bytes_ =
            pinned_arena_idle_bytes_ >= run_bytes ? (pinned_arena_idle_bytes_ - run_bytes) : 0;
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

size_t ObjectTable::reclaim_idle_pageable_arena(size_t need_bytes) noexcept {
  if (need_bytes == 0 || pageable_arena_idle_bytes_ == 0 || !pageable_pool_) return 0;
  size_t reclaimed = 0;
  for (auto& seg : pageable_arena_) {
    const size_t gran = seg.granule;
    size_t g = 0;
    while (g < seg.granule_refs.size() && reclaimed < need_bytes) {
      if (seg.granule_refs[g] != 0 || !seg.pageable_committed[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      const size_t rem_g =
          (need_bytes == std::numeric_limits<size_t>::max())
              ? (seg.granule_refs.size() - g)
              : ((need_bytes - reclaimed + gran - 1) / gran);
      size_t run_g = 0;
      while (g < seg.granule_refs.size() && run_g < rem_g && seg.granule_refs[g] == 0 && seg.pageable_committed[g]) {
        seg.pageable_committed[g] = 0;
        ++g;
        ++run_g;
      }
      size_t u = run_start;
      while (u < g) {
        if (!seg.pageable_ws_locked[u]) {
          ++u;
          continue;
        }
        const size_t u0 = u;
        while (u < g && seg.pageable_ws_locked[u]) {
          seg.pageable_ws_locked[u] = 0;
          ++u;
        }
        unlock_working_set_range(reinterpret_cast<uint8_t*>(seg.va_base + u0 * gran), (u - u0) * gran);
      }
      const size_t run_bytes = run_g * gran;
      pageable_pool_->decommit_range(reinterpret_cast<uint8_t*>(seg.va_base), run_start * gran, run_bytes);
      seg.backed_bytes = seg.backed_bytes >= run_bytes ? (seg.backed_bytes - run_bytes) : 0;
      pageable_arena_idle_bytes_ =
          pageable_arena_idle_bytes_ >= run_bytes ? (pageable_arena_idle_bytes_ - run_bytes) : 0;
      reclaimed += run_bytes;
    }
  }
  return reclaimed;
}

void ObjectTable::commit_pageable_range_reclaiming(uint8_t* base, size_t offset, size_t bytes) {
  if (bytes == 0) return;
  if (pageable_arena_idle_bytes_ > 0 && pageable_pool_) {
    const size_t cap = pageable_pool_->cap_bytes();
    const size_t created = pageable_pool_->created_bytes();
    if (cap < std::numeric_limits<size_t>::max() && created + bytes > cap) {
      reclaim_idle_pageable_arena((created + bytes) - cap);
    }
  }
  pageable_pool_->commit_range(base, offset, bytes);
}

void ObjectTable::acquire_host_granules_reclaiming(size_t need_g, std::vector<uint64_t>* out, VmmStats* stats) {
  const size_t gran = host_pool_.granule();
  const size_t need_bytes = need_g * gran;
  if (pinned_arena_idle_bytes_ > 0 && need_bytes > 0) {
    const size_t created = host_pool_.created_bytes();
    const size_t lent = host_pool_.lent_bytes();
    const size_t avail_idle = created > lent ? (created - lent) : 0;
    const size_t cap = host_pool_.cap_bytes();
    const bool hits_cap = (cap < std::numeric_limits<size_t>::max()) && (lent + need_bytes > cap);
    if (hits_cap || avail_idle < need_bytes) {
      const size_t reclaim_want =
          hits_cap ? std::max(need_bytes, (lent + need_bytes) - cap) : (need_bytes - avail_idle);
      reclaim_idle_pinned_arena(reclaim_want, stats);
    }
  }
  if (pageable_arena_idle_bytes_ > 0 && need_bytes > 0) {
    const size_t created = host_pool_.created_bytes();
    const size_t lent = host_pool_.lent_bytes();
    const size_t avail_idle = created > lent ? (created - lent) : 0;
    if (avail_idle < need_bytes) {
      reclaim_idle_pageable_arena(need_bytes - avail_idle);
    }
  }
  host_pool_.acquire_granules(need_g, out, stats);
}

void ObjectTable::end_host_arena_reuse(VmmStats* stats) noexcept {
  host_arena_defer_unmap_ = false;
  if (!lazy_pinned_arena_unmap_) {
    reclaim_idle_pinned_arena(std::numeric_limits<size_t>::max(), stats);
  }
  if (!lazy_pageable_arena_decommit_) {
    reclaim_idle_pageable_arena(std::numeric_limits<size_t>::max());
  } else if (pageable_arena_idle_bytes_ > 0) {
    // Keep idle committed pageable cache bounded at 6 GiB (or 1 GiB when active pageable > 8 GiB on 1M-ctx)
    // so OS physical RAM stays bounded across long contexts while keeping phase 0 <-> 1 transitions zero-syscall.
    const size_t active_pg = weight_pageable_host_bytes();
    const size_t keep_lim = (active_pg > (size_t(8) << 30)) ? (size_t(1) << 30) : (size_t(6) << 30);
    if (pageable_arena_idle_bytes_ > keep_lim) {
      reclaim_idle_pageable_arena(pageable_arena_idle_bytes_ - keep_lim);
    }
  }
}

void ObjectTable::release_all_tier_arenas() noexcept {
  for (auto& rec : objects_) {
    if (rec.tier_arena_ptr) {
      rec.tier_arena_seg = -1;
      rec.tier_arena_ptr = nullptr;
      rec.tier_arena_base = nullptr;
      rec.tier_arena_off = 0;
      rec.tier_arena_bytes = 0;
      rec.host_tier = HostTier::none;
      rec.host_valid.clear();
    }
  }
  const auto& api = vmm::driver();
  for (auto& seg : pinned_arena_) {
    const size_t gran = seg.granule;
    size_t g = 0;
    while (g < seg.pinned_handles.size()) {
      if (!seg.pinned_handles[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      std::vector<uint64_t> ret;
      while (g < seg.pinned_handles.size() && seg.pinned_handles[g]) {
        ret.push_back(seg.pinned_handles[g]);
        seg.pinned_handles[g] = 0;
        ++g;
      }
      (void)api.unmap(seg.va_base + run_start * gran, (g - run_start) * gran);
      try {
        host_pool_.give_back(ret);
      } catch (...) {
      }
    }
    if (seg.va_base && seg.va_bytes > 0) (void)api.free_va(seg.va_base, seg.va_bytes);
  }
  pinned_arena_.clear();
  pinned_arena_idle_bytes_ = 0;

  for (auto& seg : pageable_arena_) {
    const size_t gran = seg.granule;
    size_t g = 0;
    while (g < seg.pageable_committed.size()) {
      if (!seg.pageable_committed[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      while (g < seg.pageable_committed.size() && seg.pageable_committed[g]) {
        if (seg.pageable_ws_locked[g]) {
          unlock_working_set_range(reinterpret_cast<uint8_t*>(seg.va_base + g * gran), gran);
          seg.pageable_ws_locked[g] = 0;
        }
        seg.pageable_committed[g] = 0;
        ++g;
      }
      pageable_pool_->decommit_range(reinterpret_cast<uint8_t*>(seg.va_base), run_start * gran, (g - run_start) * gran);
    }
    if (seg.va_base && seg.va_bytes > 0) {
      PageablePool::free_va(reinterpret_cast<uint8_t*>(seg.va_base), seg.va_bytes);
    }
  }
  pageable_arena_.clear();
  pageable_arena_idle_bytes_ = 0;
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
      commit_pageable_range_reclaiming(rec.pageable_va, run_start * gran, run_g * gran);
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
  if (range.seg < 0 || size_t(range.seg) >= pinned_arena_.size() || range.end_g <= range.first_g) return;
  const auto& seg = pinned_arena_[size_t(range.seg)];
  const size_t gran = seg.granule;
  const size_t run_g = range.end_g - range.first_g;
  const auto t0 = vmm::Clock::now();
  vmm::access(seg.va_base + range.first_g * gran, run_g * gran, host_pool_.device(), /*cpu=*/true);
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
  struct BatchItem {
    int id = -1;
    size_t want_bytes = 0;
    size_t aligned = 0;
    size_t off = 0;
  };
  std::vector<BatchItem> batch;
  batch.reserve(items.size());
  size_t total_aligned = 0;
  for (const auto& [id, bytes] : items) {
    auto& rec = get(id);
    if (bytes == 0) continue;
    if (rec.kind == ObjectClass::expert_group && !rec.external_host && !rec.has_host_backing() && !rec.tier_arena_ptr) {
      const size_t need = std::max(rec.logical_bytes, bytes);
      const size_t aligned = vmm::round_up(std::max<size_t>(need, size_t(256)), size_t(256));
      batch.push_back({id, need, aligned, total_aligned});
      total_aligned += aligned;
    } else {
      ensure_host_backing(id, bytes, tier, stats);
    }
  }
  if (batch.size() <= 1) {
    for (const auto& bi : batch) ensure_host_backing(bi.id, bi.want_bytes, tier, stats);
    return;
  }

  const size_t gran = device_pool_.granule();
  auto& segs = (tier == HostTier::pinned) ? pinned_arena_ : pageable_arena_;

  auto place_contiguous_chunk = [&](int seg_idx, size_t off, const std::vector<BatchItem>& chunk,
                                    size_t chunk_aligned) {
    auto& seg = segs[size_t(seg_idx)];
    subtract_interval(seg.free_spans, off, off + chunk_aligned);
    const size_t batch_first_g = off / gran;
    const size_t batch_end_g = (off + chunk_aligned + gran - 1) / gran;

    if (tier == HostTier::pinned) {
      size_t need_g = 0;
      size_t reused_idle_g = 0;
      for (const auto& bi : chunk) {
        const size_t fg = (off + bi.off) / gran;
        const size_t eg = (off + bi.off + bi.aligned + gran - 1) / gran;
        for (size_t g = fg; g < eg; ++g) {
          if (seg.granule_refs[g] == 0) {
            if (seg.pinned_handles[g]) ++reused_idle_g;
            else ++need_g;
          }
          seg.granule_refs[g] += 1;
        }
      }
      pinned_arena_idle_bytes_ =
          pinned_arena_idle_bytes_ >= reused_idle_g * gran ? (pinned_arena_idle_bytes_ - reused_idle_g * gran) : 0;
      auto rollback_refs = [&]() noexcept {
        for (const auto& bi : chunk) {
          const size_t fg = (off + bi.off) / gran;
          const size_t eg = (off + bi.off + bi.aligned + gran - 1) / gran;
          for (size_t g = fg; g < eg; ++g) {
            if (seg.granule_refs[g] > 0) --seg.granule_refs[g];
            if (seg.granule_refs[g] == 0 && seg.pinned_handles[g]) pinned_arena_idle_bytes_ += gran;
          }
        }
        add_interval(seg.free_spans, off, off + chunk_aligned);
      };
      if (need_g > 0) {
        std::vector<uint64_t> fresh;
        try {
          acquire_host_granules_reclaiming(need_g, &fresh, stats);
        } catch (...) {
          rollback_refs();
          throw;
        }
        const auto& api = vmm::driver();
        const int dev = host_pool_.device();
        std::vector<size_t> mapped_slots;
        mapped_slots.reserve(need_g);
        try {
          size_t f_idx = 0;
          size_t g = batch_first_g;
          while (g < batch_end_g) {
            if (seg.pinned_handles[g]) {
              ++g;
              continue;
            }
            const size_t run_start = g;
            while (g < batch_end_g && !seg.pinned_handles[g]) {
              const uint64_t h = fresh[f_idx++];
              const auto t0 = vmm::Clock::now();
              vmm::check(api.map(seg.va_base + g * gran, gran, 0, h, 0), "mapping pinned host arena batch");
              if (stats) {
                stats->map_calls += 1;
                stats->map_granules += 1;
                stats->map_ms += vmm::elapsed_ms(t0);
              }
              seg.pinned_handles[g] = h;
              mapped_slots.push_back(g);
              ++g;
            }
            const size_t run_g = g - run_start;
            if (out_deferred_access) {
              out_deferred_access->push_back({seg_idx, run_start, g});
            } else {
              const auto t0 = vmm::Clock::now();
              vmm::access(seg.va_base + run_start * gran, run_g * gran, dev, /*cpu=*/true);
              if (stats) {
                stats->access_calls += 1;
                stats->access_granules += run_g;
                stats->access_ms += vmm::elapsed_ms(t0);
              }
            }
          }
        } catch (...) {
          for (size_t slot : mapped_slots) {
            (void)api.unmap(seg.va_base + slot * gran, gran);
            seg.pinned_handles[slot] = 0;
          }
          host_pool_.give_back(fresh);
          rollback_refs();
          throw;
        }
        seg.backed_bytes += need_g * gran;
      }
    } else {
      size_t reused_idle_g = 0;
      for (const auto& bi : chunk) {
        const size_t fg = (off + bi.off) / gran;
        const size_t eg = (off + bi.off + bi.aligned + gran - 1) / gran;
        for (size_t g = fg; g < eg; ++g) {
          if (seg.granule_refs[g] == 0 && seg.pageable_committed[g]) ++reused_idle_g;
          seg.granule_refs[g] += 1;
        }
      }
      pageable_arena_idle_bytes_ =
          pageable_arena_idle_bytes_ >= reused_idle_g * gran ? (pageable_arena_idle_bytes_ - reused_idle_g * gran) : 0;
      std::vector<std::pair<size_t, size_t>> committed_runs;
      try {
        size_t g = batch_first_g;
        while (g < batch_end_g) {
          if (seg.pageable_committed[g]) {
            ++g;
            continue;
          }
          const size_t run_start = g;
          while (g < batch_end_g && !seg.pageable_committed[g]) ++g;
          const size_t run_g = g - run_start;
          commit_pageable_range_reclaiming(reinterpret_cast<uint8_t*>(seg.va_base), run_start * gran, run_g * gran);
          for (size_t s = run_start; s < g; ++s) seg.pageable_committed[s] = 1;
          committed_runs.push_back({run_start, run_g});
          seg.backed_bytes += run_g * gran;
        }
      } catch (...) {
        for (const auto& [rs, rg] : committed_runs) {
          pageable_pool_->decommit_range(reinterpret_cast<uint8_t*>(seg.va_base), rs * gran, rg * gran);
          for (size_t s = rs; s < rs + rg; ++s) seg.pageable_committed[s] = 0;
          seg.backed_bytes = seg.backed_bytes >= rg * gran ? (seg.backed_bytes - rg * gran) : 0;
        }
        for (const auto& bi : chunk) {
          const size_t fg = (off + bi.off) / gran;
          const size_t eg = (off + bi.off + bi.aligned + gran - 1) / gran;
          for (size_t g = fg; g < eg; ++g) {
            if (seg.granule_refs[g] > 0) --seg.granule_refs[g];
            if (seg.granule_refs[g] == 0 && seg.pageable_committed[g]) pageable_arena_idle_bytes_ += gran;
          }
        }
        add_interval(seg.free_spans, off, off + chunk_aligned);
        throw;
      }
    }

    for (const auto& bi : chunk) {
      auto& rec = get(bi.id);
      const size_t obj_off = off + bi.off;
      rec.tier_arena_seg = seg_idx;
      rec.tier_arena_off = obj_off;
      rec.tier_arena_bytes = bi.aligned;
      rec.tier_arena_ptr = reinterpret_cast<uint8_t*>(seg.va_base + obj_off);
      rec.tier_arena_base = reinterpret_cast<const uint8_t*>(seg.va_base);
      rec.host_tier = tier;
      rec.host_pageable = (tier == HostTier::pageable);
    }
  };

  int chosen_seg = -1;
  size_t chosen_off = 0;
  size_t best_need_g = std::numeric_limits<size_t>::max();
  auto find_single_span = [&](size_t want_bytes, int* out_seg, size_t* out_off, size_t* out_need_g) {
    *out_seg = -1;
    *out_off = 0;
    *out_need_g = std::numeric_limits<size_t>::max();
    for (size_t si = 0; si < segs.size(); ++si) {
      const auto& seg = segs[si];
      for (const auto& sp : seg.free_spans) {
        if (sp.second < sp.first || sp.second - sp.first < want_bytes) continue;
        const size_t fg = sp.first / gran;
        const size_t eg = (sp.first + want_bytes + gran - 1) / gran;
        size_t unmapped = 0;
        for (size_t g = fg; g < eg; ++g) {
          const bool backed = (tier == HostTier::pinned)
                                  ? (g < seg.pinned_handles.size() && seg.pinned_handles[g] != 0)
                                  : (g < seg.pageable_committed.size() && seg.pageable_committed[g] != 0);
          if (!backed) ++unmapped;
        }
        if (unmapped < *out_need_g) {
          *out_seg = int(si);
          *out_off = sp.first;
          *out_need_g = unmapped;
          if (*out_need_g == 0) return;
        }
      }
    }
  };
  find_single_span(total_aligned, &chosen_seg, &chosen_off, &best_need_g);

  // Take the single-span fast path immediately when it reuses already-backed granules with zero new allocations.
  if (chosen_seg >= 0 && best_need_g == 0) {
    place_contiguous_chunk(chosen_seg, chosen_off, batch, total_aligned);
    return;
  }

  // Before committing new granules from an unmapped segment tail (or opening a new segment), greedily pack
  // contiguous sub-batches into existing free_spans that already hold backed granules, preventing trapped-hole
  // pinned/pageable bloat across decode -> prefill retirement waves.
  size_t cursor = 0;
  if (!segs.empty()) {
    size_t min_aligned = std::numeric_limits<size_t>::max();
    for (const auto& bi : batch) min_aligned = std::min(min_aligned, bi.aligned);
    struct CandidateSpan {
      int seg_idx = 0;
      size_t lo = 0;
      size_t len = 0;
      size_t backed_bytes = 0;
    };
    std::vector<CandidateSpan> spans;
    for (size_t si = 0; si < segs.size(); ++si) {
      const auto& seg = segs[si];
      for (const auto& sp : seg.free_spans) {
        if (sp.second <= sp.first || sp.second - sp.first < min_aligned) continue;
        size_t backed = 0;
        const size_t g0 = sp.first / gran;
        const size_t g1 = (sp.second + gran - 1) / gran;
        for (size_t g = g0; g < g1; ++g) {
          const bool has_back = (tier == HostTier::pinned)
                                    ? (g < seg.pinned_handles.size() && seg.pinned_handles[g] != 0)
                                    : (g < seg.pageable_committed.size() && seg.pageable_committed[g] != 0);
          if (has_back) {
            const size_t glo = std::max(sp.first, g * gran);
            const size_t ghi = std::min(sp.second, (g + 1) * gran);
            backed += ghi - glo;
          }
        }
        if (backed > 0) {
          spans.push_back({int(si), sp.first, sp.second - sp.first, backed});
        }
      }
    }
    std::sort(spans.begin(), spans.end(), [](const CandidateSpan& a, const CandidateSpan& b) {
      if (a.backed_bytes != b.backed_bytes) return a.backed_bytes > b.backed_bytes;
      if (a.len != b.len) return a.len > b.len;
      return a.seg_idx != b.seg_idx ? a.seg_idx < b.seg_idx : a.lo < b.lo;
    });
    for (const auto& sp : spans) {
      if (cursor >= batch.size()) break;
      std::vector<BatchItem> chunk;
      size_t chunk_bytes = 0;
      while (cursor < batch.size() && chunk_bytes + batch[cursor].aligned <= sp.len) {
        BatchItem bi = batch[cursor++];
        bi.off = chunk_bytes;
        chunk_bytes += bi.aligned;
        chunk.push_back(bi);
      }
      if (!chunk.empty()) {
        place_contiguous_chunk(sp.seg_idx, sp.lo, chunk, chunk_bytes);
      }
    }
    if (cursor >= batch.size()) return;
  }

  std::vector<BatchItem> remaining;
  remaining.reserve(batch.size() - cursor);
  size_t rem_aligned = 0;
  for (size_t i = cursor; i < batch.size(); ++i) {
    BatchItem bi = batch[i];
    bi.off = rem_aligned;
    rem_aligned += bi.aligned;
    remaining.push_back(bi);
  }

  // Prefer an existing segment's unmapped tail span for the remainder before reserving a new VA segment.
  int rem_seg = -1;
  size_t rem_off = 0;
  size_t rem_need_g = 0;
  find_single_span(rem_aligned, &rem_seg, &rem_off, &rem_need_g);
  if (rem_seg >= 0) {
    place_contiguous_chunk(rem_seg, rem_off, remaining, rem_aligned);
    return;
  }

  size_t hint = 0;
  for (const auto& o : objects_) {
    if (!o.active || o.kind != ObjectClass::expert_group) continue;
    const size_t ob = o.logical_bytes > 0 ? o.logical_bytes : o.va_bytes;
    hint += vmm::round_up(ob, size_t(256));
  }
  size_t seg_va = vmm::round_up(std::max({rem_aligned, hint, size_t(256) << 20}), gran);
  HostArenaSegment seg;
  seg.tier = tier;
  seg.granule = gran;
  if (tier == HostTier::pinned) {
    try {
      seg.va_base = vmm::reserve(seg_va);
    } catch (...) {
      const size_t fallback_va = vmm::round_up(std::max(rem_aligned, size_t(1) << 30), gran);
      if (fallback_va >= seg_va) {
        for (const auto& bi : remaining) ensure_host_backing(bi.id, bi.want_bytes, tier, stats);
        return;
      }
      seg_va = fallback_va;
      seg.va_base = vmm::reserve(seg_va);
    }
    seg.va_bytes = seg_va;
    const size_t ng = seg_va / gran;
    seg.granule_refs.assign(ng, 0);
    seg.pinned_handles.assign(ng, 0);
  } else {
    seg.va_base = reinterpret_cast<uintptr_t>(PageablePool::reserve_va(seg_va));
    seg.va_bytes = seg_va;
    const size_t ng = seg_va / gran;
    seg.granule_refs.assign(ng, 0);
    seg.pageable_committed.assign(ng, 0);
    seg.pageable_ws_locked.assign(ng, 0);
  }
  seg.free_spans.push_back({0, seg_va});
  const int new_seg_idx = int(segs.size());
  segs.push_back(std::move(seg));
  place_contiguous_chunk(new_seg_idx, 0, remaining, rem_aligned);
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
    // The caller's buffer is the only host backing there is: a range past its length would write past the
    // allocation (heap corruption), so refuse it here, before any D2H copy is enqueued.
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

  // Packed 256B weight host arena for non-granule-aligned expert_group objects (prevents 2 MiB rounding waste
  // across thousands of single-expert objects while keeping same-layer objects contiguous for StepExecutor).
  if (rec.kind == ObjectClass::expert_group) {
    const size_t need_end = std::max(rec.logical_bytes, offset + bytes);
    if (rec.tier_arena_ptr) {
      if (offset + bytes <= rec.tier_arena_bytes) return;
      throw std::out_of_range("paged ObjectTable::ensure_host_backing_range: range [" + std::to_string(offset) +
                              ", " + std::to_string(offset + bytes) + ") exceeds packed host arena slice (" +
                              std::to_string(rec.tier_arena_bytes) + " B) for " + rec.name);
    }
    alloc_tier_arena_slice(rec, need_end, tier, stats);
    return;
  }

  if (tier == HostTier::pageable) {
    ensure_pageable_backing_range(rec, offset, bytes);
    return;
  }

  // Non-persistent pinned objects use a first-fit slice inside the pre-mapped pinned host scratch arena when available,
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
        rec.host_tier = HostTier::pinned;
        rec.host_pageable = false;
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
  if (need_granules == 0) {
    rec.host_tier = HostTier::pinned;
    rec.host_pageable = false;
    return;
  }

  if (!rec.host_va) rec.host_va = vmm::reserve(rec.va_bytes);

  std::vector<uint64_t> fresh;
  acquire_host_granules_reclaiming(need_granules, &fresh, stats);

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

  if (rec.kind == ObjectClass::expert_group && rec.tier_arena_ptr) {
    // Save old slice descriptors so we allocate the destination slice first (atomic on OOM).
    const HostTier old_tier = rec.host_tier;
    const int old_seg = rec.tier_arena_seg;
    const size_t old_off = rec.tier_arena_off;
    const size_t old_bytes = rec.tier_arena_bytes;
    uint8_t* const old_slice_ptr = rec.tier_arena_ptr;
    const uint8_t* const old_slice_base = rec.tier_arena_base;

    rec.tier_arena_seg = -1;
    rec.tier_arena_ptr = nullptr;
    rec.tier_arena_base = nullptr;
    rec.tier_arena_off = 0;
    rec.tier_arena_bytes = 0;
    rec.host_tier = HostTier::none;
    try {
      alloc_tier_arena_slice(rec, std::max(max_end, old_bytes), dst_tier, stats);
    } catch (...) {
      rec.tier_arena_seg = old_seg;
      rec.tier_arena_off = old_off;
      rec.tier_arena_bytes = old_bytes;
      rec.tier_arena_ptr = old_slice_ptr;
      rec.tier_arena_base = old_slice_base;
      rec.host_tier = old_tier;
      rec.host_pageable = (old_tier == HostTier::pageable);
      throw;
    }
    for (const auto& [lo, hi] : saved_valid) {
      if (hi > lo) do_copy(rec.tier_arena_ptr + lo, old_ptr + lo, hi - lo);
    }
    // Free old slice via a temporary ObjectRecord header referencing the old arena slot.
    ObjectRecord old_holder;
    old_holder.host_tier = old_tier;
    old_holder.tier_arena_seg = old_seg;
    old_holder.tier_arena_off = old_off;
    old_holder.tier_arena_bytes = old_bytes;
    old_holder.tier_arena_ptr = old_slice_ptr;
    old_holder.tier_arena_base = old_slice_base;
    free_tier_arena_slice(old_holder, stats);
    if (old_tier == HostTier::pageable && lazy_pageable_arena_decommit_) {
      reclaim_idle_pageable_arena(old_bytes);
    }
    rec.host_valid = saved_valid;
    return;
  }

  // Per-object VA backing: rec.host_va (pinned) and rec.pageable_va (pageable) are independent, so allocate the
  // target tier first (atomic on OOM), copy valid ranges, then release the old tier.
  const HostTier old_tier = rec.host_tier;
  if (dst_tier == HostTier::pinned) {
    // Allocate pinned granules covering every valid range (or logical_bytes if empty).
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
    if (!need_slots.empty()) {
      if (!rec.host_va) rec.host_va = vmm::reserve(rec.va_bytes);
      std::vector<uint64_t> fresh;
      acquire_host_granules_reclaiming(need_slots.size(), &fresh, stats);
      const auto& api = vmm::driver();
      const int dev = host_pool_.device();
      std::vector<size_t> mapped;
      mapped.reserve(need_slots.size());
      try {
        size_t i = 0;
        while (i < need_slots.size()) {
          const size_t run_start = need_slots[i];
          size_t run_g = 0;
          while (i < need_slots.size() && need_slots[i] == run_start + run_g) {
            const size_t g = need_slots[i];
            vmm::check(api.map(rec.host_va + g * gran, gran, 0, fresh[i], 0), "mapping pinned host backing (retier)");
            rec.host_granules[g] = fresh[i];
            mapped.push_back(g);
            ++run_g;
            ++i;
          }
          vmm::access(rec.host_va + run_start * gran, run_g * gran, dev, /*cpu=*/true);
        }
      } catch (...) {
        for (size_t slot : mapped) {
          (void)api.unmap(rec.host_va + slot * gran, gran);
          rec.host_granules[slot] = 0;
        }
        host_pool_.give_back(fresh);
        throw;
      }
      rec.host_mapped_bytes += need_slots.size() * gran;
    }
    uint8_t* const dst_ptr = reinterpret_cast<uint8_t*>(rec.host_va);
    for (const auto& [lo, hi] : saved_valid) {
      if (hi > lo) do_copy(dst_ptr + lo, old_ptr + lo, hi - lo);
    }
    if (old_tier == HostTier::pageable) release_pageable_backing(rec);
    rec.host_tier = HostTier::pinned;
    rec.host_pageable = false;
    rec.host_valid = saved_valid;
  } else {
    // pinned -> pageable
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
    // Release old pinned granules (or scratch slice).
    if (rec.host_arena_ptr) {
      subtract_interval(host_scratch_used_, rec.host_arena_off, rec.host_arena_off + rec.host_arena_bytes);
      rec.host_arena_ptr = nullptr;
      rec.host_arena_off = 0;
      rec.host_arena_bytes = 0;
    } else if (rec.host_va && rec.host_mapped_bytes > 0) {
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
        const size_t run_g = g - run_start;
        vmm::check(api.unmap(rec.host_va + run_start * gran, run_g * gran), "unmapping pinned host backing (retier)");
        rec.host_mapped_bytes -= run_g * gran;
        host_pool_.give_back(run_ret);
      }
    }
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
  struct PendingArena {
    int id = -1;
    HostTier old_tier = HostTier::none;
    int old_seg = -1;
    size_t old_off = 0;
    size_t old_bytes = 0;
    uint8_t* old_slice_ptr = nullptr;
    const uint8_t* old_slice_base = nullptr;
    std::vector<std::pair<size_t, size_t>> saved_valid;
  };
  std::vector<PendingArena> wave;
  std::vector<HostCopySpan> spans;
  size_t wave_bytes = 0;
  const size_t limit = std::max<size_t>(max_batch_bytes, size_t(16) << 20);

  auto flush_wave = [&]() {
    if (wave.empty()) return;
    if (!spans.empty()) batch_copy(spans.data(), spans.size());
    size_t freed_pg = 0;
    for (const auto& item : wave) {
      ObjectRecord old_holder;
      old_holder.host_tier = item.old_tier;
      old_holder.tier_arena_seg = item.old_seg;
      old_holder.tier_arena_off = item.old_off;
      old_holder.tier_arena_bytes = item.old_bytes;
      old_holder.tier_arena_ptr = item.old_slice_ptr;
      old_holder.tier_arena_base = item.old_slice_base;
      free_tier_arena_slice(old_holder, stats);
      if (item.old_tier == HostTier::pageable) freed_pg += item.old_bytes;
      get(item.id).host_valid = item.saved_valid;
    }
    if (freed_pg > 0 && lazy_pageable_arena_decommit_) {
      reclaim_idle_pageable_arena(freed_pg);
    }
    wave.clear();
    spans.clear();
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
    if (rec.kind != ObjectClass::expert_group || !rec.tier_arena_ptr) {
      flush_wave();
      retier_host_backing(id, dst_tier, stats, single_copy);
      continue;
    }
    PendingArena p;
    p.id = id;
    p.old_tier = rec.host_tier;
    p.old_seg = rec.tier_arena_seg;
    p.old_off = rec.tier_arena_off;
    p.old_bytes = rec.tier_arena_bytes;
    p.old_slice_ptr = rec.tier_arena_ptr;
    p.old_slice_base = rec.tier_arena_base;
    p.saved_valid = rec.host_valid;
    const uint8_t* const old_ptr = rec.host_ptr();
    size_t max_end = rec.logical_bytes;
    for (const auto& [lo, hi] : p.saved_valid) max_end = std::max(max_end, hi);

    rec.tier_arena_seg = -1;
    rec.tier_arena_ptr = nullptr;
    rec.tier_arena_base = nullptr;
    rec.tier_arena_off = 0;
    rec.tier_arena_bytes = 0;
    rec.host_tier = HostTier::none;
    try {
      alloc_tier_arena_slice(rec, std::max(max_end, p.old_bytes), dst_tier, stats);
    } catch (...) {
      rec.tier_arena_seg = p.old_seg;
      rec.tier_arena_off = p.old_off;
      rec.tier_arena_bytes = p.old_bytes;
      rec.tier_arena_ptr = p.old_slice_ptr;
      rec.tier_arena_base = p.old_slice_base;
      rec.host_tier = p.old_tier;
      rec.host_pageable = (p.old_tier == HostTier::pageable);
      flush_wave();
      throw;
    }
    for (const auto& [lo, hi] : p.saved_valid) {
      if (hi > lo) {
        spans.push_back(HostCopySpan{rec.tier_arena_ptr + lo, old_ptr + lo, hi - lo});
        wave_bytes += (hi - lo);
      }
    }
    wave.push_back(std::move(p));
    if (wave_bytes >= limit) flush_wave();
  }
  flush_wave();
}

void ObjectTable::release_host_backing(int id, VmmStats* stats) {
  auto& rec = get(id);
  if (rec.external_host) return;
  if (rec.host_arena_ptr) {
    subtract_interval(host_scratch_used_, rec.host_arena_off, rec.host_arena_off + rec.host_arena_bytes);
    rec.host_arena_ptr = nullptr;
    rec.host_arena_off = 0;
    rec.host_arena_bytes = 0;
    rec.host_tier = HostTier::none;
    rec.host_valid.clear();
    return;
  }
  if (rec.tier_arena_ptr) {
    free_tier_arena_slice(rec, stats);
    rec.host_valid.clear();
    return;
  }
  if (rec.pageable_committed_bytes > 0) {
    release_pageable_backing(rec);
  }
  if (rec.host_va && rec.host_mapped_bytes > 0) {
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
  }
  rec.host_tier = HostTier::none;
  rec.host_valid.clear();
}

void ObjectTable::release_host_granule_range(int id, size_t offset, size_t bytes, VmmStats* stats) {
  auto& rec = get(id);
  if (bytes == 0 || rec.external_host) return;
  check_range(rec, offset, bytes, "release_host_granule_range");
  if (rec.tier_arena_ptr || rec.host_arena_ptr) {
    // Arena-backed objects free as one slice when the entire logical object is released.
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
  for (const auto& rec : objects_) {
    if (!rec.active || rec.pageable_ws_locked.empty()) continue;
    const size_t gran = pageable_pool_->granule();
    for (uint8_t b : rec.pageable_ws_locked)
      if (b) already_locked += gran;
  }
  for (const auto& seg : pageable_arena_) {
    for (uint8_t b : seg.pageable_ws_locked)
      if (b) already_locked += seg.granule;
  }
  // Size the soft working-set minimum to cover only VirtualLock'd pageable weight slabs plus slack;
  // never pass pm.working_set_bytes (which includes mapped CUDA pinned host memory and file views).
  const size_t floor_target = already_locked + lock_budget + (size_t(256) << 20);
  const WorkingSetFloorResult fl = set_working_set_floor(floor_target);
  if (out_floor) *out_floor = fl;
  if (!fl.ok) return 0;

  size_t locked = 0;
  auto lock_runs = [&](uint8_t* base, const std::vector<uint8_t>& committed, std::vector<uint8_t>& ws_locked,
                       size_t gran) {
    if (!base) return;
    size_t g = 0;
    while (g < committed.size() && locked + gran <= lock_budget) {
      if (!committed[g] || ws_locked[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      while (g < committed.size() && committed[g] && !ws_locked[g] &&
             locked + (g - run_start + 1) * gran <= lock_budget) {
        ++g;
      }
      const size_t run_g = g - run_start;
      const size_t run_bytes = run_g * gran;
      if (run_bytes > 0 && lock_working_set_range(base + run_start * gran, run_bytes)) {
        for (size_t s = run_start; s < g; ++s) ws_locked[s] = 1;
        locked += run_bytes;
      } else {
        // OS refused working-set lock on this run; stop requesting further locks.
        return;
      }
    }
  };

  for (auto& rec : objects_) {
    if (!rec.active || rec.pageable_committed_bytes == 0) continue;
    lock_runs(rec.pageable_va, rec.pageable_granules, rec.pageable_ws_locked, pageable_pool_->granule());
  }
  for (auto& seg : pageable_arena_) {
    lock_runs(reinterpret_cast<uint8_t*>(seg.va_base), seg.pageable_committed, seg.pageable_ws_locked, seg.granule);
  }
  return locked;
}

void ObjectTable::for_each_readable_expert_host_run(
    const std::function<void(const uint8_t* base, size_t bytes)>& fn) const {
  if (!fn) return;
  for (const auto& seg : pinned_arena_) {
    const size_t gran = seg.granule;
    size_t g = 0;
    while (g < seg.pinned_handles.size()) {
      if (!seg.pinned_handles[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      while (g < seg.pinned_handles.size() && seg.pinned_handles[g]) ++g;
      fn(reinterpret_cast<const uint8_t*>(seg.va_base + run_start * gran), (g - run_start) * gran);
    }
  }
  for (const auto& seg : pageable_arena_) {
    const size_t gran = seg.granule;
    size_t g = 0;
    while (g < seg.pageable_committed.size()) {
      if (!seg.pageable_committed[g]) {
        ++g;
        continue;
      }
      const size_t run_start = g;
      while (g < seg.pageable_committed.size() && seg.pageable_committed[g]) ++g;
      fn(reinterpret_cast<const uint8_t*>(seg.va_base + run_start * gran), (g - run_start) * gran);
    }
  }
  for (const auto& rec : objects_) {
    if (!rec.active || rec.kind != ObjectClass::expert_group || !rec.external_host) continue;
    const size_t len = rec.external_host_bytes > 0 ? rec.external_host_bytes : rec.logical_bytes;
    if (len > 0) fn(rec.external_host, len);
  }
}

size_t ObjectTable::weight_pinned_host_bytes() const {
  size_t total = 0;
  for (const auto& seg : pinned_arena_) total += seg.backed_bytes;
  if (total > pinned_arena_idle_bytes_) total -= pinned_arena_idle_bytes_;
  else total = 0;
  for (const auto& rec : objects_) {
    if (!rec.active) continue;
    if (rec.kind == ObjectClass::dense_weights || rec.kind == ObjectClass::embed_weights ||
        rec.kind == ObjectClass::head_weights || rec.kind == ObjectClass::drafter_weights) {
      total += rec.host_mapped_bytes;
    }
  }
  return total;
}

size_t ObjectTable::pinned_arena_free_backed_bytes() const noexcept {
  size_t free_backed = 0;
  for (const auto& seg : pinned_arena_) {
    const size_t gran = seg.granule;
    if (!gran) continue;
    for (const auto& [lo, hi] : seg.free_spans) {
      if (hi <= lo) continue;
      const size_t g0 = lo / gran;
      const size_t g1 = (hi + gran - 1) / gran;
      for (size_t g = g0; g < g1 && g < seg.pinned_handles.size(); ++g) {
        if (seg.pinned_handles[g] != 0 && seg.granule_refs[g] > 0) {
          const size_t glo = std::max(lo, g * gran);
          const size_t ghi = std::min(hi, (g + 1) * gran);
          free_backed += ghi - glo;
        }
      }
    }
  }
  return free_backed;
}

size_t ObjectTable::weight_pageable_host_bytes() const {
  size_t total = 0;
  for (const auto& seg : pageable_arena_) total += seg.backed_bytes;
  if (total > pageable_arena_idle_bytes_) total -= pageable_arena_idle_bytes_;
  else total = 0;
  for (const auto& rec : objects_) {
    if (!rec.active) continue;
    if (rec.kind == ObjectClass::dense_weights || rec.kind == ObjectClass::embed_weights ||
        rec.kind == ObjectClass::head_weights || rec.kind == ObjectClass::drafter_weights) {
      total += rec.pageable_committed_bytes;
    }
  }
  return total;
}

size_t ObjectTable::total_pageable_host_bytes() const {
  return pageable_pool_ ? pageable_pool_->created_bytes() : 0;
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
  acquire_host_granules_reclaiming(add_g, &fresh, stats);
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
      rec.host_tier = HostTier::none;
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

  // Grow VA reservation between passes (requires zero active streamed bindings). Reserve generous VA headroom
  // (virtual address space costs zero physical VRAM) so small pool growth (+12 MiB) maps only the new tail
  // granules in place instead of tearing down and remapping the entire multi-GiB pool.
  if (stream_arena_live_bytes_ > 0) {
    throw std::logic_error(
        "paged ObjectTable::ensure_stream_arena: cannot grow arena VA while streamed lifetimes are bound");
  }
  const size_t cap = device_pool_.cap_bytes();
  const size_t cap_hint = (cap < std::numeric_limits<size_t>::max() && cap > 0) ? cap : size_t(0);
  const size_t pad = std::min<size_t>(std::max<size_t>(target / 4u, size_t(64) << 20), size_t(4) << 30);
  const size_t padded = (target <= std::numeric_limits<size_t>::max() - pad) ? (target + pad) : target;
  const size_t reserve_target = vmm::round_up(std::max<size_t>({target, cap_hint, padded}), gran);
  uintptr_t new_va = vmm::reserve(reserve_target);
  std::vector<uint64_t> fresh;
  try {
    device_pool_.acquire_granules(need, &fresh, stats);
  } catch (...) {
    api.free_va(new_va, reserve_target);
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
    api.free_va(new_va, reserve_target);
    device_pool_.give_back(all_handles);
    throw;
  }

  stream_arena_va_ = new_va;
  stream_arena_va_bytes_ = reserve_target;
  stream_arena_mapped_bytes_ = target;
  all_handles.resize(reserve_target / gran, 0);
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
