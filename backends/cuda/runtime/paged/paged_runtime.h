// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-model paged runtime: owns the VRAM and pinned-host PagePools, fixed-VA ObjectTable, active walk StepLists, and
// StepExecutor. Receives flat ABI 100 resource plans from core and makes zero placement decisions of its own.
#pragma once

#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/step_executor.h"
#include "flyx/backend_abi.h"

#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

namespace flyx::cuda::paged {

class PagedRuntime {
 public:
  explicit PagedRuntime(int device = -1);
  PagedRuntime(const PagedRuntime&) = delete;
  PagedRuntime& operator=(const PagedRuntime&) = delete;
  ~PagedRuntime();

  // Load or update the resource object table and step lists from ABI 100 flat structs.
  // Existing objects keep their fixed VA ranges; new objects reserve VA once.
  void load_plan(const flyx_resource_plan* plan);

  // Reserve (or ensure) the single fixed-VA step workspace object of at least `va_bytes`.
  int ensure_workspace_va(size_t va_bytes);

  // Lookup an object's table id by its manifest identity (-1 if absent).
  int find_object(ObjectClass kind, int owner_kind, int owner_index, int part = 0) const;

  bool has_plan() const { return has_plan_; }
  int workspace_object() const { return workspace_id_; }
  size_t workspace_va_bytes() const { return workspace_va_bytes_; }
  uint64_t plan_peak_bytes() const { return peak_bytes_; }
  int plan_rows() const { return plan_rows_; }
  int plan_sub_rows() const { return plan_sub_rows_; }
  int plan_order() const { return plan_order_; }

  PagePool& device_pool() { return dev_pool_; }
  PagePool& host_pool() { return host_pool_; }
  ObjectTable& objects() { return table_; }
  const ObjectTable& objects() const { return table_; }
  StepExecutor& executor() { return executor_; }
  const StepLists& lists() const { return lists_; }

  // Find the step index matching (kind, visit, slice) starting from `cursor` (-1 if none).
  int find_step(int kind, int visit, int slice, size_t start_from = 0) const;

 private:
  using ObjKey = std::tuple<uint8_t, int, int, int>;  // (kind, owner_kind, owner_index, part)

  PagePool dev_pool_;
  PagePool host_pool_;
  ObjectTable table_;
  StepExecutor executor_;
  StepLists lists_;

  std::map<ObjKey, int> key_to_id_;
  std::vector<int> manifest_to_table_;
  int workspace_id_ = -1;
  size_t workspace_va_bytes_ = 0;
  bool has_plan_ = false;
  uint64_t peak_bytes_ = 0;
  int plan_rows_ = 0;
  int plan_sub_rows_ = 0;
  int plan_order_ = 0;
};

}  // namespace flyx::cuda::paged
