// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The objects, their names, and their device memory at addresses of their own.
#include "backends/cuda/runtime/paged/object_table.h"

#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace flyx::cuda::paged {

namespace {

// Takes `id` out of an index, where it is the one entered.
template <class Index, class Key>
void erase_entry(Index& index, const Key& key, int id) noexcept {
  const auto it = index.find(key);
  if (it != index.end() && it->second == id) index.erase(it);
}

}  // namespace

void ObjectRecord::check_range(size_t offset, size_t bytes, const char* op) const {
  if (offset > va_bytes || bytes > va_bytes - offset) {
    throw std::out_of_range(std::string("paged ObjectTable::") + op + ": range [" + std::to_string(offset) + ", " +
                            std::to_string(offset + bytes) + ") exceeds reserved VA (" + std::to_string(va_bytes) +
                            ") for " + name);
  }
}

bool ObjectRecord::host_range_backed(size_t offset, size_t bytes) const {
  if (bytes == 0) return true;
  if (!host_ptr() || offset > va_bytes || bytes > va_bytes - offset) return false;
  if (host_base) return offset + bytes <= host_span.bytes;
  return host_tier != HostTier::none && own_host().backed(granules_of(offset, bytes, granule));
}

bool ObjectRecord::host_range_valid(size_t offset, size_t bytes) const {
  if (bytes == 0) return true;
  return host_range_backed(offset, bytes) && contains_interval(host_valid, offset, offset + bytes);
}

bool ObjectRecord::device_range_mapped(size_t offset, size_t bytes) const {
  if (bytes == 0) return true;
  return offset <= va_bytes && bytes <= va_bytes - offset && device.backed(granules_of(offset, bytes, granule));
}

bool ObjectRecord::has_dirty_in(size_t offset, size_t bytes) const {
  return overlaps_interval(dirty_ranges, offset, offset + bytes);
}

ObjectTable::ObjectTable(PagePool& device_pool, PagePool& host_pool, bool register_audit, PageablePool* pageable_pool)
    : device_pool_(device_pool),
      host_pool_(host_pool),
      owned_pageable_pool_(pageable_pool ? nullptr : std::make_unique<PageablePool>(device_pool.granule())),
      pageable_pool_(pageable_pool ? pageable_pool : owned_pageable_pool_.get()),
      register_audit_(register_audit),
      addresses_(device_pool.granule()),
      arena_(device_pool, register_audit),
      pinned_arena_(host_pool),
      pageable_arena_(*pageable_pool_) {
  if (host_pool_.granule() != device_pool_.granule() || pageable_pool_->granule() != device_pool_.granule())
    throw std::invalid_argument("paged ObjectTable: its pools must share one allocation granularity");
}

ObjectTable::~ObjectTable() {
  device_pool_.unmap_at_rest();  // the granules at rest are mapped in the objects' ranges
  for (const auto& token : audit_tokens_)
    if (token) audit::dynamic_drop(token.get());
  for (ObjectRecord& rec : objects_) {
    for (BackedRange* range : {&rec.device, &rec.pinned, &rec.pageable}) (void)range->try_unback(range->all(), nullptr);
    rec.pageable.free_addresses();  // (the others are addresses_'s)
  }
}

void ObjectTable::register_audit_for(int id) {
  if (!register_audit_ || !audit::on()) return;
  const auto& rec = objects_[size_t(id)];
  auto token = std::make_unique<int>(id);
  const audit::Scope scope(object_kind_name(rec.kind), rec.name);
  audit::dynamic(token.get(), "paged_object", [this, id] { return objects_[size_t(id)].mapped_bytes(); });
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
  try {
    static_cast<ObjectDesc&>(rec) = desc;
    rec.id = id;
    rec.slices = std::max(desc.slices, 1);
    rec.granule = device_pool_.granule();
    rec.device = BackedRange(device_pool_, "device pages");
    rec.pinned = BackedRange(host_pool_, "pinned host pages");
    rec.pageable = BackedRange(*pageable_pool_, "pageable host pages");
    reserve_addresses(rec, std::max(desc.va_bytes, desc.logical_bytes));
    if (rec.key != 0) key_index_.emplace(rec.key, id);
    if (!is_weight_object_kind(rec.kind))
      non_weight_ids_.insert(std::lower_bound(non_weight_ids_.begin(), non_weight_ids_.end(), id), id);
    const auto owner = owner_index_.emplace(owner_key(rec), id).first;
    owner->second = std::min(owner->second, id);
    register_audit_for(id);
  } catch (...) {
    std::erase(non_weight_ids_, id);
    erase_entry(key_index_, rec.key, id);
    erase_entry(owner_index_, owner_key(rec), id);
    free_addresses(rec);
    rec = ObjectRecord{};
    throw;
  }
  rec.active = true;
  if (is_weight_object_kind(rec.kind)) ++weight_changes_;
  return id;
}

void ObjectTable::reserve_addresses(ObjectRecord& rec, size_t va_bytes) {
  va_bytes = vmm::round_up(va_bytes, rec.granule);
  if (va_bytes == 0) return;
  rec.device.place(addresses_.take(va_bytes), va_bytes);
  rec.va_bytes = va_bytes;
  rec.device_uses.assign(va_bytes / rec.granule, 0);
  device_va_index_[rec.device.va()] = rec.id;
  ++backed_va_counts_[{rec.kind, rec.owner_kind}];
}

void ObjectTable::free_addresses(ObjectRecord& rec) noexcept {
  erase_entry(device_va_index_, rec.device.va(), rec.id);
  if (rec.va_bytes > 0) --backed_va_counts_[{rec.kind, rec.owner_kind}];
  for (BackedRange* range : {&rec.device, &rec.pinned}) {
    if (!range->va()) continue;
    addresses_.give_back(range->va(), range->va_bytes());
    range->place(0, 0);
  }
  rec.pageable.free_addresses();
  rec.device_uses.clear();
  rec.va_bytes = 0;
}

void ObjectTable::grow_device_va(int id, size_t new_va_bytes) {
  auto& rec = change(id);
  if (vmm::round_up(new_va_bytes, rec.granule) <= rec.va_bytes) return;
  if (rec.mapped_bytes() > 0 || rec.pinned.backed_bytes() > 0 || rec.pageable.backed_bytes() > 0) {
    throw std::logic_error("paged ObjectTable::grow_device_va: object '" + rec.name +
                           "' has mapped pages; growing its VA reservation is only valid between passes");
  }
  if (rec.device.rested()) device_pool_.unmap_at_rest();  // none may stay mapped in the range freed here
  free_addresses(rec);
  reserve_addresses(rec, new_va_bytes);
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
  erase_entry(key_index_, rec.key, id);
  rec.key = key;
  if (key != 0) key_index_[key] = id;
}

void ObjectTable::exchange_names(int a, int b) {
  if (a == b) return;
  ObjectRecord &x = change(a), &y = change(b);  // (each counts in weight_changes())
  if (x.kind != y.kind || x.owner_kind != y.owner_kind || x.va_bytes != y.va_bytes ||
      x.logical_bytes != y.logical_bytes || x.slices != y.slices || x.persistent != y.persistent)
    throw std::logic_error("paged ObjectTable: exchange of unlike objects " + x.name + " and " + y.name);
  if (x.is_dirty() || y.is_dirty() || x.is_arena_bound() || y.is_arena_bound())
    throw std::logic_error("paged ObjectTable: exchange of objects in use: " + x.name + " and " + y.name);
  const auto xk = key_index_.find(x.key), yk = key_index_.find(y.key);
  const auto xo = owner_index_.find(owner_key(x)), yo = owner_index_.find(owner_key(y));
  std::swap(static_cast<ObjectName&>(x), static_cast<ObjectName&>(y));
  if (xk != key_index_.end() && xk->second == a) xk->second = b;
  if (yk != key_index_.end() && yk != xk && yk->second == b) yk->second = a;
  if (xo != owner_index_.end() && xo->second == a) xo->second = b;
  if (yo != owner_index_.end() && yo != xo && yo->second == b) yo->second = a;
}

int ObjectTable::find_by_key(uint64_t key) const noexcept {
  const auto it = key_index_.find(key);
  return it == key_index_.end() ? -1 : it->second;
}

int ObjectTable::find_by_owner(ObjectClass kind, int owner_kind, int owner_index, int part) const noexcept {
  const auto it = owner_index_.find({int(kind), owner_kind, owner_index, part});
  return it == owner_index_.end() ? -1 : it->second;
}

bool ObjectTable::has_backed_va_object(ObjectClass kind, int owner_kind) const noexcept {
  const auto it = backed_va_counts_.find({kind, owner_kind});
  return it != backed_va_counts_.end() && it->second > 0;
}

int ObjectTable::find_device_address(const void* ptr, size_t* out_offset, bool* out_in_pool) const noexcept {
  const auto addr = reinterpret_cast<uintptr_t>(ptr);
  const auto found = [&](int id, size_t offset, bool in_pool) {
    if (out_offset) *out_offset = offset;
    if (out_in_pool) *out_in_pool = in_pool;
    return id;
  };
  const auto arena = reinterpret_cast<uintptr_t>(arena_.ptr());
  if (arena && addr >= arena && addr < arena + arena_.va_bytes()) {
    const auto at = arena_.overlap(addr - arena, addr - arena + 1);
    if (at != arena_.spans().end() && at->second.resident) return found(at->second.id, addr - arena - at->first, true);
  }
  auto at = device_va_index_.upper_bound(addr);
  if (at == device_va_index_.begin()) return -1;
  --at;
  return addr < at->first + objects_[size_t(at->second)].va_bytes ? found(at->second, addr - at->first, false) : -1;
}

void ObjectTable::map_granules(ObjectRecord& rec, const GranuleRange& range, VmmStats* stats) {
  std::vector<size_t> missing;
  rec.device.missing(range, &missing);
  rec.device.back(missing, stats);
  for (size_t g = range.first_g; g < range.end_g; ++g) ++rec.device_uses[g];
}

void ObjectTable::unmap_granules(ObjectRecord& rec, const GranuleRange& range, VmmStats* stats) {
  const auto forget = [&] {
    for (size_t g = range.first_g; g < range.end_g; ++g)
      if (!rec.device.backed(g)) rec.device_uses[g] = 0;
  };
  try {
    (void)rec.device.unback(range, stats);
  } catch (...) {  // the granules the driver refused to unmap keep their uses
    forget();
    throw;
  }
  forget();
}

void ObjectTable::acquire_device_range(int id, size_t offset, size_t bytes, VmmStats* stats) {
  auto& rec = change(id);
  if (bytes == 0) return;
  const MappedBytesScope mapped(*this, rec);
  rec.check_range(offset, bytes, "acquire_device_range");
  if (rec.map_mode == DeviceMapMode::whole_prefix) {
    throw std::logic_error("paged ObjectTable::acquire_device_range: object '" + rec.name +
                           "' is mapped as a whole prefix (map_device); interval acquires may not mix with it");
  }
  if (rec.is_pool_resident()) {
    throw std::logic_error("paged ObjectTable::acquire_device_range: object '" + rec.name +
                           "' is bound in the shared phase pool; cannot mix fixed-VA mapping with pool residency");
  }
  map_granules(rec, granules_of(offset, bytes, rec.granule), stats);
  rec.map_mode = DeviceMapMode::interval;
}

void ObjectTable::release_device_range(int id, size_t offset, size_t bytes, VmmStats* stats) {
  auto& rec = change(id);
  if (bytes == 0) return;
  const MappedBytesScope mapped(*this, rec);
  rec.check_range(offset, bytes, "release_device_range");
  const GranuleRange range = granules_of(offset, bytes, rec.granule);
  // Two-phase: verify every granule in the range is currently held before unmapping any.
  for (size_t g = range.first_g; g < range.end_g; ++g) {
    if (rec.device_uses[g] == 0 || !rec.device.backed(g)) {
      throw std::logic_error("paged ObjectTable::release_device_range: granule " + std::to_string(g) +
                             " is not mapped for " + rec.name);
    }
  }
  for (size_t g = range.first_g; g < range.end_g;) {
    if (rec.device_uses[g] > 1) {
      --rec.device_uses[g++];
      continue;
    }
    // A run of granules on their last use: one cuMemUnmap.
    const size_t first = g;
    while (g < range.end_g && rec.device_uses[g] == 1) ++g;
    unmap_granules(rec, {first, g}, stats);
  }
  if (rec.mapped_bytes() == 0) rec.map_mode = DeviceMapMode::none;
}

void ObjectTable::map_device(int id, size_t target_bytes, VmmStats* stats) {
  auto& rec = change(id);
  const MappedBytesScope mapped(*this, rec);
  const size_t target = vmm::round_up(target_bytes, rec.granule);
  if (target > rec.va_bytes) {
    throw std::out_of_range("paged ObjectTable: target bytes (" + std::to_string(target) +
                            ") exceed reserved VA (" + std::to_string(rec.va_bytes) + ") for " + rec.name);
  }
  if (rec.map_mode == DeviceMapMode::interval) {
    throw std::logic_error("paged ObjectTable::map_device: object '" + rec.name +
                           "' is mapped as refcounted intervals (acquire_device_range); whole-prefix mapping may "
                           "not mix with it");
  }
  // In this mode what is mapped is a prefix, of this length.
  const size_t now = rec.mapped_bytes();
  if (!rec.device_range_mapped(0, now))
    throw std::logic_error("paged ObjectTable::map_device: prefix of '" + rec.name + "' has holes");
  if (target > now) map_granules(rec, {now / rec.granule, target / rec.granule}, stats);
  if (target < now) unmap_granules(rec, {target / rec.granule, now / rec.granule}, stats);
  rec.map_mode = target > 0 ? DeviceMapMode::whole_prefix : DeviceMapMode::none;
}

void ObjectTable::unmap_device(int id, VmmStats* stats) {
  auto& rec = change(id);
  const MappedBytesScope mapped(*this, rec);
  unmap_granules(rec, rec.device.all(), stats);
  rec.map_mode = DeviceMapMode::none;
}

void ObjectTable::rest_device(int id) {
  auto& rec = change(id);
  const MappedBytesScope mapped(*this, rec);
  rec.device.rest();
  std::fill(rec.device_uses.begin(), rec.device_uses.end(), 0);
  rec.map_mode = DeviceMapMode::none;
}

void ObjectTable::release_all_device(VmmStats* stats) {
  clear_all_arena_bindings();
  clear_all_resident_pool_bindings();
  arena_.release(stats);
  for (const ObjectRecord& rec : objects_)
    if (rec.active && rec.mapped_bytes() > 0) unmap_device(rec.id, stats);
}

const ObjectRecord& ObjectTable::get(int id) const {
  if (id < 0 || size_t(id) >= objects_.size() || !objects_[size_t(id)].active)
    throw std::out_of_range("paged ObjectTable: invalid object id " + std::to_string(id));
  return objects_[size_t(id)];
}

ObjectRecord& ObjectTable::change(int id) {
  ObjectRecord& rec = const_cast<ObjectRecord&>(get(id));
  if (is_weight_object_kind(rec.kind)) ++weight_changes_;
  return rec;
}

}  // namespace flyx::cuda::paged
