// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Fixed-VA object table built from a model's resource manifest.
//
// Each object gets one virtual address range reserved once at load (cuMemAddressReserve), so kernels and CUDA graphs
// keep fixed pointers across map/unmap cycles. Backing pages come from shared VRAM and pinned-host PagePools.
#pragma once

#include "backends/cuda/runtime/paged/page_pool.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace flyx::cuda::paged {

enum class ObjectClass : uint8_t {
  dense_weights = 0,
  expert_group = 1,
  embed_weights = 2,
  head_weights = 3,
  drafter_weights = 4,
  kv_exact = 5,
  kv_draft = 6,
  recurrent_state = 7,
  row_result = 8,
  feature_tap = 9,
  staging = 10,
  graph = 11,
  workspace = 12,
};

const char* object_class_scope(ObjectClass kind);

struct ObjectDesc {
  int id = -1;            // manifest object id (-1: assign next sequential id)
  std::string name;
  ObjectClass kind = ObjectClass::dense_weights;
  int owner_kind = 0;     // 0=model, 1=layer, 2=visit, 3=region, 4=mover
  int owner_index = 0;
  int part = 0;
  size_t va_bytes = 0;    // max VA span to reserve once (rounded up to granule)
  size_t bytes = 0;       // logical size for the current request
  int slices = 1;
  bool persistent = false;
  uint8_t* external_host = nullptr;
  bool has_host_copy = false;
};

struct ObjectRecord {
  int id = 0;
  std::string name;
  ObjectClass kind = ObjectClass::dense_weights;
  int owner_kind = 0;
  int owner_index = 0;
  int part = 0;
  int slices = 1;
  bool persistent = false;

  size_t va_bytes = 0;
  size_t logical_bytes = 0;

  uintptr_t device_va = 0;
  size_t mapped_bytes = 0;
  std::vector<PageExtent> device_pages;

  uintptr_t host_va = 0;
  size_t host_mapped_bytes = 0;
  std::vector<PageExtent> host_pages;
  uint8_t* external_host = nullptr;

  bool has_host_copy = false;
  bool dirty = false;

  uint8_t* device_ptr() const { return reinterpret_cast<uint8_t*>(device_va); }
  uint8_t* host_ptr() const { return external_host ? external_host : reinterpret_cast<uint8_t*>(host_va); }
  bool is_mapped() const { return mapped_bytes > 0; }
};

class ObjectTable {
 public:
  ObjectTable(PagePool& device_pool, PagePool& host_pool, bool register_audit = true);
  ObjectTable(const ObjectTable&) = delete;
  ObjectTable& operator=(const ObjectTable&) = delete;
  ~ObjectTable();

  // Reserve a fixed VA range for one object. Returns its object id.
  int add_object(const ObjectDesc& desc);

  // Attach an external pinned host buffer (e.g. P1 WeightPages::host_data() or P2 host slot).
  void bind_external_host(int id, uint8_t* host_ptr, bool has_copy);

  // Update logical byte size (must fit within reserved va_bytes).
  void set_logical_bytes(int id, size_t bytes);

  // Ensure pinned host backing of at least `bytes` exists (uses external_host if bound, else host_pool_).
  void ensure_host_backing(int id, size_t bytes, VmmStats* stats = nullptr);

  // Delta-map device pages so [device_va, device_va + round_up(target_bytes)) is mapped.
  // No-op (0 driver calls) when round_up(target_bytes) == mapped_bytes.
  // Batches cuMemUnmap and cuMemSetAccess to one call per contiguous delta range.
  void map_device(int id, size_t target_bytes, VmmStats* stats = nullptr);

  // Unmap all device pages for `id` and return them to device_pool_. Never touches host_pool_.
  void unmap_device(int id, VmmStats* stats = nullptr);

  void mark_dirty(int id, bool dirty = true);
  void mark_host_copy(int id, bool has_copy = true);

  // Unmap all objects' device pages and return them to device_pool_.
  void release_all_device(VmmStats* stats = nullptr);

  const ObjectRecord& get(int id) const;
  ObjectRecord& get(int id);
  size_t size() const { return objects_.size(); }
  size_t total_mapped_device_bytes() const;
  size_t granule() const { return device_pool_.granule(); }

  PagePool& device_pool() { return device_pool_; }
  PagePool& host_pool() { return host_pool_; }

 private:
  void register_audit_for(int id);

  PagePool& device_pool_;
  PagePool& host_pool_;
  bool register_audit_ = true;
  std::vector<ObjectRecord> objects_;
  // Stable audit identity tokens (pointer addresses remain valid across vector growth).
  std::vector<std::unique_ptr<int>> audit_tokens_;
};

}  // namespace flyx::cuda::paged
