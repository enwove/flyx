// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/object_table.h"

#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <stdexcept>

namespace flyx::cuda::paged {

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

ObjectTable::ObjectTable(PagePool& device_pool, PagePool& host_pool, bool register_audit)
    : device_pool_(device_pool), host_pool_(host_pool), register_audit_(register_audit) {}

ObjectTable::~ObjectTable() {
  const auto& api = vmm::driver();
  for (size_t i = 0; i < objects_.size(); ++i) {
    if (i < audit_tokens_.size() && audit_tokens_[i]) audit::dynamic_drop(audit_tokens_[i].get());
    auto& rec = objects_[i];
    if (rec.mapped_bytes > 0 && rec.device_va) {
      api.unmap(rec.device_va, rec.mapped_bytes);
      rec.mapped_bytes = 0;
    }
    device_pool_.give_back(rec.device_pages);
    if (rec.device_va && rec.va_bytes > 0) {
      api.free_va(rec.device_va, rec.va_bytes);
      rec.device_va = 0;
    }
    if (rec.host_mapped_bytes > 0 && rec.host_va) {
      api.unmap(rec.host_va, rec.host_mapped_bytes);
      rec.host_mapped_bytes = 0;
    }
    host_pool_.give_back(rec.host_pages);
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
  audit_tokens_[size_t(id)] = std::move(token);
  const audit::Scope scope(object_class_scope(rec.kind), rec.name);
  audit::dynamic(token_ptr, "paged_object", [this, id]() -> size_t {
    return size_t(id) < objects_.size() ? objects_[size_t(id)].mapped_bytes : 0;
  });
}

int ObjectTable::add_object(const ObjectDesc& desc) {
  const int id = desc.id >= 0 ? desc.id : int(objects_.size());
  if (size_t(id) >= objects_.size()) {
    objects_.resize(size_t(id) + 1);
    audit_tokens_.resize(size_t(id) + 1);
  }
  const size_t gran = device_pool_.granule();
  const size_t va_bytes = vmm::round_up(std::max(desc.va_bytes, desc.bytes), gran);

  ObjectRecord& rec = objects_[size_t(id)];
  if (rec.device_va) throw std::logic_error("paged ObjectTable: duplicate object id " + std::to_string(id));
  rec.id = id;
  rec.name = desc.name;
  rec.kind = desc.kind;
  rec.owner_kind = desc.owner_kind;
  rec.owner_index = desc.owner_index;
  rec.part = desc.part;
  rec.slices = std::max(desc.slices, 1);
  rec.persistent = desc.persistent;
  rec.va_bytes = va_bytes;
  rec.logical_bytes = desc.bytes;
  rec.external_host = desc.external_host;
  rec.has_host_copy = desc.has_host_copy;
  rec.dirty = false;

  if (va_bytes > 0) rec.device_va = vmm::reserve(va_bytes);
  register_audit_for(id);
  return id;
}

void ObjectTable::bind_external_host(int id, uint8_t* host_ptr, bool has_copy) {
  auto& rec = get(id);
  rec.external_host = host_ptr;
  rec.has_host_copy = has_copy;
}

void ObjectTable::set_logical_bytes(int id, size_t bytes) {
  auto& rec = get(id);
  if (bytes > rec.va_bytes)
    throw std::out_of_range("paged ObjectTable: logical bytes exceed reserved VA for " + rec.name);
  rec.logical_bytes = bytes;
}

void ObjectTable::ensure_host_backing(int id, size_t bytes, VmmStats* stats) {
  auto& rec = get(id);
  if (rec.external_host) return;
  const size_t gran = host_pool_.granule();
  const size_t target = vmm::round_up(bytes, gran);
  if (target == 0) return;
  if (target > rec.va_bytes)
    throw std::out_of_range("paged ObjectTable: host backing exceeds reserved VA for " + rec.name);
  if (target <= rec.host_mapped_bytes) return;

  if (!rec.host_va) rec.host_va = vmm::reserve(rec.va_bytes);

  const auto& api = vmm::driver();
  const size_t old_mapped = rec.host_mapped_bytes;
  const size_t delta = target - old_mapped;
  std::vector<PageExtent> fresh;
  host_pool_.acquire(delta, &fresh, stats);

  size_t mapped_delta = 0;
  try {
    for (const auto& p : fresh) {
      const auto t0 = vmm::Clock::now();
      vmm::check(api.map(rec.host_va + old_mapped + mapped_delta, p.bytes, 0, p.handle, 0),
                 "mapping pinned host backing");
      if (stats) {
        stats->map_calls += 1;
        stats->map_ms += vmm::elapsed_ms(t0);
      }
      mapped_delta += p.bytes;
    }
    const auto t0 = vmm::Clock::now();
    vmm::access(rec.host_va + old_mapped, mapped_delta, host_pool_.device(), /*cpu=*/true);
    if (stats) {
      stats->access_calls += 1;
      stats->access_ms += vmm::elapsed_ms(t0);
    }
  } catch (...) {
    if (mapped_delta > 0) api.unmap(rec.host_va + old_mapped, mapped_delta);
    host_pool_.give_back(fresh);
    throw;
  }

  rec.host_pages.insert(rec.host_pages.end(), fresh.begin(), fresh.end());
  rec.host_mapped_bytes = old_mapped + mapped_delta;
}

void ObjectTable::map_device(int id, size_t target_bytes, VmmStats* stats) {
  auto& rec = get(id);
  const size_t gran = device_pool_.granule();
  const size_t target = vmm::round_up(target_bytes, gran);
  if (target > rec.va_bytes)
    throw std::out_of_range("paged ObjectTable: target bytes (" + std::to_string(target) +
                            ") exceed reserved VA (" + std::to_string(rec.va_bytes) + ") for " + rec.name);
  if (target == rec.mapped_bytes) return;  // exact match: zero driver calls

  const auto& api = vmm::driver();
  const int dev = device_pool_.device();

  if (target > rec.mapped_bytes) {
    const size_t old_mapped = rec.mapped_bytes;
    const size_t delta = target - old_mapped;
    std::vector<PageExtent> fresh;
    device_pool_.acquire(delta, &fresh, stats);
    size_t mapped_delta = 0;
    try {
      for (const auto& p : fresh) {
        const auto t0 = vmm::Clock::now();
        vmm::check(api.map(rec.device_va + old_mapped + mapped_delta, p.bytes, 0, p.handle, 0),
                   "mapping device pages");
        if (stats) {
          stats->map_calls += 1;
          stats->map_ms += vmm::elapsed_ms(t0);
        }
        mapped_delta += p.bytes;
      }
      const auto t0 = vmm::Clock::now();
      vmm::access(rec.device_va + old_mapped, mapped_delta, dev, /*cpu=*/false);
      if (stats) {
        stats->access_calls += 1;
        stats->access_ms += vmm::elapsed_ms(t0);
      }
    } catch (...) {
      if (mapped_delta > 0) api.unmap(rec.device_va + old_mapped, mapped_delta);
      device_pool_.give_back(fresh);
      throw;
    }
    rec.device_pages.insert(rec.device_pages.end(), fresh.begin(), fresh.end());
    rec.mapped_bytes = old_mapped + mapped_delta;
    return;
  }

  // Shrink (target < rec.mapped_bytes): pop trailing extents that start at or overlap target.
  size_t cur_end = rec.mapped_bytes;
  size_t pop_start = cur_end;
  size_t pop_count = 0;
  while (pop_count < rec.device_pages.size() && pop_start > target) {
    const size_t idx = rec.device_pages.size() - 1 - pop_count;
    pop_start -= rec.device_pages[idx].bytes;
    ++pop_count;
  }
  const size_t unmap_bytes = cur_end - pop_start;
  {
    const auto t0 = vmm::Clock::now();
    vmm::check(api.unmap(rec.device_va + pop_start, unmap_bytes), "unmapping device pages");
    if (stats) {
      stats->unmap_calls += 1;
      stats->unmap_ms += vmm::elapsed_ms(t0);
    }
  }
  std::vector<PageExtent> returned(rec.device_pages.end() - ptrdiff_t(pop_count), rec.device_pages.end());
  rec.device_pages.resize(rec.device_pages.size() - pop_count);
  rec.mapped_bytes = pop_start;
  device_pool_.give_back(returned);

  // If target cut inside a larger multi-granule block (pop_start < target), map the small remainder [pop_start, target).
  if (pop_start < target) {
    map_device(id, target, stats);
  }
}

void ObjectTable::unmap_device(int id, VmmStats* stats) { map_device(id, 0, stats); }

void ObjectTable::mark_dirty(int id, bool dirty) { get(id).dirty = dirty; }

void ObjectTable::mark_host_copy(int id, bool has_copy) { get(id).has_host_copy = has_copy; }

void ObjectTable::release_all_device(VmmStats* stats) {
  for (size_t i = 0; i < objects_.size(); ++i) {
    if (objects_[i].mapped_bytes > 0) unmap_device(int(i), stats);
  }
}

const ObjectRecord& ObjectTable::get(int id) const {
  if (id < 0 || size_t(id) >= objects_.size())
    throw std::out_of_range("paged ObjectTable: invalid object id " + std::to_string(id));
  return objects_[size_t(id)];
}

ObjectRecord& ObjectTable::get(int id) {
  if (id < 0 || size_t(id) >= objects_.size())
    throw std::out_of_range("paged ObjectTable: invalid object id " + std::to_string(id));
  return objects_[size_t(id)];
}

size_t ObjectTable::total_mapped_device_bytes() const {
  size_t total = 0;
  for (const auto& rec : objects_) total += rec.mapped_bytes;
  return total;
}

}  // namespace flyx::cuda::paged
