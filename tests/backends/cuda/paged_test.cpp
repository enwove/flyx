// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit and GPU tests for the paged VMM infrastructure (PagePool, ObjectTable, StepExecutor, PagedRuntime)
// including all review regression cases (F-01..F-15) and walk-vs-executor stats parity.
#include "backends/cuda/backend.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/regions/paged_row_banks.h"
#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/offload/layer_ring.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "backends/cuda/runtime/paged/paged_group_offsets.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/bind_rows.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/host_transfer_engine.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/pageable_pool.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/vmm_demand.h"
#include "backends/cuda/runtime/paged/pass_hooks.h"
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"
#include "backends/cuda/runtime/paged/step_executor.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern "C" const flyx_backend_api* flyx_backend_get_api(void);

namespace flyx::cuda::paged_test {
cudaError_t launch_fill_u32(uint32_t* dst, size_t n, uint32_t seed, cudaStream_t stream);
cudaError_t launch_add_u32(uint32_t* dst, const uint32_t* src, size_t n, uint32_t bias, cudaStream_t stream);
cudaError_t launch_slow_add_u32(uint32_t* dst, const uint32_t* src, size_t n, uint32_t bias,
                                unsigned long long delay_cycles, cudaStream_t stream);
}  // namespace flyx::cuda::paged_test

namespace {

using namespace flyx::cuda;
using namespace flyx::cuda::paged;
using flyx::cuda::paged_test::launch_add_u32;
using flyx::cuda::paged_test::launch_fill_u32;
using flyx::cuda::paged_test::launch_slow_add_u32;

int g_failed = 0;

void expect(bool cond, const char* what, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
    ++g_failed;
  }
}

#define EXPECT(cond) expect((cond), #cond, __LINE__)

template <class Exc, class Fn>
bool throws_type(Fn&& fn) {
  try {
    fn();
  } catch (const Exc&) {
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

// Case 8 (F-11): 1-granule pool edge cases, double give_back, acquire(0), cross-size reuse, prewarm peak, callbacks.
void test_page_pool_edge_cases() {
  std::atomic<int64_t> ledger{0};
  PagePool pool(/*host=*/false, -1, std::numeric_limits<size_t>::max(),
                [&](int64_t delta) { ledger.fetch_add(delta, std::memory_order_relaxed); });
  const size_t g = pool.granule();
  EXPECT(g > 0);
  VmmStats st;

  // acquire(0) is a no-op.
  std::vector<uint64_t> empty;
  pool.acquire_granules(0, &empty, &st);
  EXPECT(empty.empty() && st.create_calls == 0 && pool.created_bytes() == 0);

  // prewarm creates idle handles without touching lent_bytes or peak_lent_bytes.
  pool.prewarm(16 * g, &st);
  EXPECT(pool.created_bytes() == 16 * g);
  EXPECT(pool.free_bytes() == 16 * g);
  EXPECT(pool.lent_bytes() == 0);
  EXPECT(pool.peak_lent_bytes() == 0);
  EXPECT(size_t(ledger.load()) == 16 * g);
  EXPECT(st.create_calls == 16);

  // Cross-size reuse: 16g prewarmed serves 4g + 6g + 6g with 0 creates and 0 fragmentation.
  std::vector<uint64_t> a, b, c;
  pool.acquire_granules(4, &a, &st);
  pool.acquire_granules(6, &b, &st);
  pool.acquire_granules(6, &c, &st);
  EXPECT(st.create_calls == 16);
  EXPECT(pool.lent_bytes() == 16 * g);
  EXPECT(pool.peak_lent_bytes() == 16 * g);

  // Double give_back MUST throw std::logic_error and not alias handle on free list.
  const uint64_t h0 = a[0];
  pool.give_back(a);
  EXPECT(a.empty());
  EXPECT(throws_type<std::logic_error>([&] { pool.give_back(h0); }));
  EXPECT(pool.lent_bytes() == 12 * g);

  // Re-prewarming must preserve peak_lent_bytes (16*g).
  pool.prewarm(20 * g, &st);
  EXPECT(pool.peak_lent_bytes() == 16 * g);
  EXPECT(pool.created_bytes() == 20 * g);

  pool.give_back(b);
  pool.give_back(c);
  EXPECT(pool.lent_bytes() == 0);

  // Cap enforcement: cap at 20*g, ask for 21*g throws OutOfDeviceMemory without leaking lent handles.
  pool.set_cap_bytes(20 * g);
  std::vector<uint64_t> too_many;
  EXPECT(throws_type<OutOfDeviceMemory>([&] { pool.acquire_granules(21, &too_many, &st); }));
  EXPECT(pool.lent_bytes() == 0);

  pool.trim(0, &st);
  EXPECT(pool.created_bytes() == 0 && pool.free_bytes() == 0 && ledger.load() == 0);

  // ObjectTable destruction with mapped device + host pages returns 100% of handles to both pools.
  PagePool host_pool(/*host=*/true);
  {
    ObjectTable table(pool, host_pool, /*register_audit=*/false);
    ObjectDesc d;
    d.name = "teardown_check";
    d.kind = ObjectClass::kv_exact;
    d.va_bytes = 4 * g;
    d.bytes = 4 * g;
    const int id = table.add_object(d);
    table.map_device(id, 4 * g);
    table.ensure_host_backing(id, 4 * g);
    EXPECT(pool.lent_bytes() == 4 * g);
    EXPECT(host_pool.lent_bytes() == 4 * g);
  }
  EXPECT(pool.lent_bytes() == 0);
  EXPECT(host_pool.lent_bytes() == 0);
}

// Case 1 (F-03): Delta remap & shrink cutting inside formerly-multi-granule sizes (16g->10g, 33g->31g) + unaligned.
void test_delta_remap_and_shrink_preservation() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  ObjectDesc d;
  d.name = "workspace";
  d.kind = ObjectClass::workspace;
  d.va_bytes = 36 * g;
  const int ws = table.add_object(d);
  const uintptr_t fixed_va = table.get(ws).device_va;
  EXPECT(fixed_va != 0);

  VmmStats st;
  // Map 16*g, write pattern across all 16*g.
  table.map_device(ws, 16 * g, &st);
  EXPECT(table.get(ws).mapped_bytes == 16 * g);
  EXPECT(st.map_calls == 16 && st.map_granules == 16 && st.access_calls == 1 && st.unmap_calls == 0);
  const size_t n16 = (16 * g) / sizeof(uint32_t);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(ws).device_ptr()), n16, 0x1000u, nullptr));
  CK(cudaDeviceSynchronize());

  // No-op: same size -> 0 driver calls.
  table.map_device(ws, 16 * g, &st);
  EXPECT(st.map_calls == 16 && st.access_calls == 1 && st.unmap_calls == 0);

  // Shrink 16g -> 10g (formerly straddled 16x block!): MUST unmap strictly [10g, 16g) in 1 call, 0 maps, prefix intact!
  table.map_device(ws, 10 * g, &st);
  EXPECT(table.get(ws).mapped_bytes == 10 * g);
  EXPECT(table.get(ws).device_va == fixed_va);
  EXPECT(st.map_calls == 16);  // ZERO new maps on shrink!
  EXPECT(st.access_calls == 1);
  EXPECT(st.unmap_calls == 1 && st.unmap_granules == 6);
  uint32_t w_head = 0, w_tail = 0;
  CK(cudaMemcpy(&w_head, table.get(ws).device_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&w_tail, table.get(ws).device_ptr() + 10 * g - sizeof(uint32_t), sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
  EXPECT(w_head == 0x1000u);
  EXPECT(w_tail == 0x1000u + uint32_t((10 * g) / sizeof(uint32_t) - 1));

  // Grow 10g -> 33g, write full 33g, shrink 33g -> 31g: prefix [0, 31g) MUST remain completely intact, 0 maps on shrink!
  table.map_device(ws, 33 * g, &st);
  EXPECT(table.get(ws).mapped_bytes == 33 * g);
  const size_t n33 = (33 * g) / sizeof(uint32_t);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(ws).device_ptr()), n33, 0x7000u, nullptr));
  CK(cudaDeviceSynchronize());
  const uint64_t maps_before_shrink = st.map_calls;
  const uint64_t acc_before_shrink = st.access_calls;
  table.map_device(ws, 31 * g, &st);
  EXPECT(table.get(ws).mapped_bytes == 31 * g);
  EXPECT(st.map_calls == maps_before_shrink);
  EXPECT(st.access_calls == acc_before_shrink);
  EXPECT(st.unmap_calls == 2 && st.unmap_granules == 8);
  CK(cudaMemcpy(&w_tail, table.get(ws).device_ptr() + 31 * g - sizeof(uint32_t), sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
  EXPECT(w_tail == 0x7000u + uint32_t((31 * g) / sizeof(uint32_t) - 1));

  // Unaligned byte sizes: 3*g + 12345 -> rounds to 4*g; then 1*g + 777 -> rounds to 2*g; prefix preserved.
  table.map_device(ws, 3 * g + 12345, &st);
  EXPECT(table.get(ws).mapped_bytes == 4 * g);
  table.map_device(ws, 1 * g + 777, &st);
  EXPECT(table.get(ws).mapped_bytes == 2 * g);
  CK(cudaMemcpy(&w_tail, table.get(ws).device_ptr() + 2 * g - sizeof(uint32_t), sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
  EXPECT(w_tail == 0x7000u + uint32_t((2 * g) / sizeof(uint32_t) - 1));

  table.unmap_device(ws, &st);
  EXPECT(table.get(ws).mapped_bytes == 0 && dev_pool.lent_bytes() == 0);
}

// Case 2 (F-02): Pull without valid host copy MUST throw (and never skip silently or leak pages).
void test_pull_without_host_copy_throws() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  // has_host_copy=true with null external_host must throw immediately.
  ObjectDesc bad;
  bad.name = "bad_host";
  bad.va_bytes = 2 * g;
  bad.bytes = 2 * g;
  bad.has_host_copy = true;
  bad.external_host = nullptr;
  EXPECT(throws_type<std::invalid_argument>([&] { table.add_object(bad); }));

  // Object without host copy: pull must throw std::logic_error, leaving 0 arena bindings and 0 pull_ops.
  table.ensure_stream_arena(2 * g);
  ObjectDesc d;
  d.name = "unbacked_weight";
  d.kind = ObjectClass::dense_weights;
  d.va_bytes = 2 * g;
  d.bytes = 2 * g;
  const int id = table.add_object(d);
  EXPECT(throws_type<std::invalid_argument>([&] { table.bind_external_host(id, nullptr, true); }));

  StepLists lists;
  lists.pull_before_first.push_back({id, 0, 2 * g, 0, /*arena_offset=*/0});
  lists.steps.push_back(StepEntry{});

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  EXPECT(throws_type<std::logic_error>([&] { exec.start_pass(lists, compute); }));
  EXPECT(!exec.in_pass());
  EXPECT(table.get(id).mapped_bytes == 0);
  EXPECT(table.stream_arena_live_bytes() == 0);
  EXPECT(exec.stats().pull_ops == 0);
  EXPECT(exec.stats().h2d_bytes == 0);

  // Pull piece missing an arena_offset must be refused loudly (no per-pull VMM fallback).
  uint8_t* h = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&h), 2 * g, cudaHostAllocDefault));
  table.bind_external_host(id, h, true, 2 * g);
  EXPECT(throws_type<std::invalid_argument>([&] { exec.issue_pull({{id, 0, 2 * g, 0, kNoArenaOffset}}, nullptr); }));
  EXPECT(table.stream_arena_live_bytes() == 0 && table.get(id).mapped_bytes == 0);
  CK(cudaFreeHost(h));
}

// Case 3 (F-01, F-05): Non-zero offsets, interleaved multi-slice live/release, sub-granule refcount, partial WB.
void test_nonzero_offsets_slices_and_partial_writeback() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.ensure_stream_arena(4 * g);

  // Two slices of one 4g object: slice 0 at [0, 2g), slice 1 at [2g, 4g).
  ObjectDesc d;
  d.name = "visit_rows";
  d.kind = ObjectClass::row_result;
  d.va_bytes = 4 * g;
  d.bytes = 4 * g;
  d.slices = 2;
  d.persistent = true;
  const int rows = table.add_object(d);

  // Step 0: allocate slice 0 [0, 2g) at arena 0, fill with 0xAAA00000+i.
  // Step 1: allocate slice 1 [2g, 4g) at arena 2g, fill with 0xBBB00000+i; write-back & release slice 0.
  // Step 2: verify slice 1 is STILL bound and intact; write-back & release slice 1; pull slice 0 back at arena 0.
  // Step 3: verify slice 0 exact data, release slice 0.
  StepLists lists;
  StepEntry s0, s1, s2, s3;
  s0.allocate.push_back({rows, 0, 2 * g, 0, /*arena_offset=*/0});
  s1.allocate.push_back({rows, 1, 2 * g, 2 * g, /*arena_offset=*/2 * g});
  s1.write_back.push_back({rows, 0, 2 * g, 0, /*arena_offset=*/0});
  s1.release.push_back({rows, 0, 2 * g, 0, /*arena_offset=*/0});
  s2.write_back.push_back({rows, 1, 2 * g, 2 * g, /*arena_offset=*/2 * g});
  s2.release.push_back({rows, 1, 2 * g, 2 * g, /*arena_offset=*/2 * g});
  s2.pull_for_next.push_back({rows, 0, 2 * g, 0, /*arena_offset=*/0});  // disjoint arena range from slice 1 release!
  s3.release.push_back({rows, 0, 2 * g, 0, /*arena_offset=*/0});
  lists.steps = {s0, s1, s2, s3};

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  exec.start_pass(lists, compute);

  // Step 0: produce slice 0.
  exec.begin_step(0);
  EXPECT(table.stream_arena_live_bytes() == 2 * g);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(rows, 0, 2 * g)), (2 * g) / 4, 0xAAA00000u,
                     compute));
  table.mark_dirty_range(rows, 0, 2 * g);
  exec.end_step(0);

  // Step 1: produce slice 1 while slice 0 is still live; write-back & release ONLY slice 0.
  exec.begin_step(1);
  EXPECT(table.stream_arena_live_bytes() == 4 * g);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(rows, 2 * g, 2 * g)), (2 * g) / 4,
                     0xBBB00000u, compute));
  table.mark_dirty_range(rows, 2 * g, 2 * g);
  exec.end_step(1);

  // After step 1: slice 0 is unbound (2g live), slice 1 STILL bound!
  EXPECT(table.stream_arena_live_bytes() == 2 * g);

  // Step 2: slice 1 data MUST still be intact in the arena! Pulling slice 0 orders FIFO after step 1's D2H on
  // copy_stream_ without stalling the host thread (slice 1 has not been written back yet: F-05).
  exec.begin_step(2);
  EXPECT(!table.get(rows).host_range_valid(2 * g, 2 * g));
  EXPECT(!table.get(rows).host_range_valid(0, 4 * g));
  uint32_t s1_word = 0;
  CK(cudaMemcpyAsync(&s1_word, table.current_device_ptr(rows, 2 * g, 2 * g), sizeof(uint32_t), cudaMemcpyDeviceToHost,
                     compute));
  CK(cudaStreamSynchronize(compute));
  EXPECT(s1_word == 0xBBB00000u);
  exec.end_step(2);

  // Step 3: slice 0 was pulled back from host [0, 2g) -> verify exact pattern!
  exec.begin_step(3);
  EXPECT(table.stream_arena_live_bytes() == 2 * g);
  uint32_t s0_head = 0, s0_tail = 0;
  const uint8_t* s0_ptr = table.current_device_ptr(rows, 0, 2 * g);
  CK(cudaMemcpyAsync(&s0_head, s0_ptr, sizeof(uint32_t), cudaMemcpyDeviceToHost, compute));
  CK(cudaMemcpyAsync(&s0_tail, s0_ptr + 2 * g - 4, sizeof(uint32_t), cudaMemcpyDeviceToHost, compute));
  CK(cudaStreamSynchronize(compute));
  EXPECT(s0_head == 0xAAA00000u);
  EXPECT(s0_tail == 0xAAA00000u + uint32_t((2 * g) / 4 - 1));
  exec.end_step(3);
  exec.finish_pass();
  EXPECT(table.get(rows).host_range_valid(0, 2 * g));
  EXPECT(table.get(rows).host_range_valid(2 * g, 2 * g));
  EXPECT(table.get(rows).host_range_valid(0, 4 * g));
  EXPECT(exec.stats().vmm.map_calls == 0 && exec.stats().vmm.unmap_calls == 0);

  // Partial write-back + oversize pull MUST throw (F-05).
  ObjectDesc kv_desc;
  kv_desc.name = "partial_kv";
  kv_desc.kind = ObjectClass::kv_exact;
  kv_desc.va_bytes = 4 * g;
  kv_desc.bytes = 4 * g;
  kv_desc.persistent = false;
  const int kv = table.add_object(kv_desc);
  {
    StepLists wb_lists;
    StepEntry e0;
    e0.allocate.push_back({kv, 0, 4 * g, 0, /*arena_offset=*/0});
    e0.write_back.push_back({kv, 0, g, 2 * g, /*arena_offset=*/2 * g});  // write-back ONLY [2g, 3g)
    e0.release.push_back({kv, 0, 4 * g, 0, /*arena_offset=*/0});
    wb_lists.steps.push_back(e0);
    exec.start_pass(wb_lists, compute);
    exec.begin_step(0);
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(kv, 2 * g, g)), g / 4, 0x55500000u,
                       compute));
    exec.end_step(0);
    exec.finish_pass();
    EXPECT(table.get(kv).host_range_valid(2 * g, g));
    EXPECT(!table.get(kv).host_range_valid(0, 4 * g));
    // Pulling full [0, 4g) MUST throw!
    EXPECT(throws_type<std::logic_error>([&] { exec.issue_pull({{kv, 0, 4 * g, 0, /*arena_offset=*/0}}, nullptr); }));
    // Pulling ONLY the valid tail [2g, 3g) succeeds and reads back exact data!
    exec.issue_pull({{kv, 0, g, 2 * g, /*arena_offset=*/0}}, nullptr);
    CK(cudaStreamSynchronize(exec.copy_stream()));
    uint32_t tail_val = 0;
    CK(cudaMemcpy(&tail_val, table.current_device_ptr(kv, 2 * g, g), sizeof(uint32_t), cudaMemcpyDeviceToHost));
    EXPECT(tail_val == 0x55500000u);
    table.unbind_arena_range(kv, 2 * g, g, 0);
  }

  // Sub-granule shared granule refcount on fixed-VA interval mapping (used for resident/lent):
  table.acquire_device_range(kv, 0, 1024);
  table.acquire_device_range(kv, 1024, 1024);
  EXPECT(table.get(kv).mapped_bytes == g);
  table.release_device_range(kv, 0, 1024);
  EXPECT(table.get(kv).mapped_bytes == g);  // granule 0 stays mapped for second slice!
  table.release_device_range(kv, 1024, 1024);
  EXPECT(table.get(kv).mapped_bytes == 0);  // now unmapped!
  EXPECT(table.stream_arena_live_bytes() == 0);
  EXPECT(dev_pool.lent_bytes() == 4 * g);  // only the pre-mapped streaming arena remains mapped
}

// Case 4 (F-04, F-14): Untimed async overlap (>2 steps, NO per-step compute sync, slow kernel, empty pull_for_next).
void test_async_overlap_untimed_and_deferred_timing() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  const size_t w_bytes = 4 * g;
  const size_t count = w_bytes / sizeof(uint32_t);
  constexpr int kSteps = 5;

  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.ensure_stream_arena(2 * w_bytes);  // double-buffered arena slots at 0 and w_bytes
  std::vector<uint32_t*> host_w(kSteps, nullptr);
  std::vector<int> w_ids(kSteps, -1);
  for (int i = 0; i < kSteps; ++i) {
    CK(cudaHostAlloc(&host_w[size_t(i)], w_bytes, cudaHostAllocDefault));
    for (size_t k = 0; k < count; ++k) host_w[size_t(i)][k] = uint32_t((i + 1) * 10000) + uint32_t(k);
    ObjectDesc d;
    d.name = "async_w" + std::to_string(i);
    d.kind = ObjectClass::dense_weights;
    d.va_bytes = w_bytes;
    d.bytes = w_bytes;
    d.external_host = reinterpret_cast<uint8_t*>(host_w[size_t(i)]);
    d.external_host_bytes = w_bytes;
    d.has_host_copy = true;
    w_ids[size_t(i)] = table.add_object(d);
  }
  ObjectDesc ws_d;
  ws_d.name = "async_ws";
  ws_d.kind = ObjectClass::workspace;
  ws_d.va_bytes = w_bytes;
  const int ws_id = table.add_object(ws_d);

  // Step 0 uses w0@0 (pulls w1@w_bytes); step 1 uses w1@w_bytes (empty pull_for_next); step 2 uses ws only
  // (pulls w3@0); step 3 uses w3@0 (pulls w4@w_bytes); step 4 uses w4@w_bytes.
  StepLists lists;
  lists.workspace_object = ws_id;
  lists.pull_before_first.push_back({w_ids[0], 0, w_bytes, 0, /*arena_offset=*/0});
  for (int i = 0; i < kSteps; ++i) {
    StepEntry e;
    e.workspace_bytes = w_bytes;
    if (i == 0) {
      e.pull_for_next.push_back({w_ids[1], 0, w_bytes, 0, w_bytes});
      e.release.push_back({w_ids[0], 0, w_bytes, 0, 0});
    } else if (i == 1) {
      e.release.push_back({w_ids[1], 0, w_bytes, 0, w_bytes});
    } else if (i == 2) {
      e.pull_for_next.push_back({w_ids[3], 0, w_bytes, 0, 0});
    } else if (i == 3) {
      e.pull_for_next.push_back({w_ids[4], 0, w_bytes, 0, w_bytes});
      e.release.push_back({w_ids[3], 0, w_bytes, 0, 0});
    } else if (i == 4) {
      e.release.push_back({w_ids[4], 0, w_bytes, 0, w_bytes});
    }
    lists.steps.push_back(std::move(e));
  }

  uint32_t* host_results = nullptr;
  CK(cudaHostAlloc(&host_results, kSteps * sizeof(uint32_t), cudaHostAllocDefault));

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);

  for (bool timed : {false, true}) {
    exec.reset_stats();
    std::memset(host_results, 0, kSteps * sizeof(uint32_t));
    exec.start_pass(lists, compute, timed);
    for (int i = 0; i < kSteps; ++i) {
      exec.begin_step(size_t(i));
      // NO cudaStreamSynchronize(compute) inside the loop! Slow kernel stays in flight at end_step release!
      if (i != 2) {
        CK(launch_slow_add_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(ws_id)),
                               reinterpret_cast<const uint32_t*>(table.current_device_ptr(w_ids[size_t(i)])), count,
                               11u, /*delay_cycles=*/2000000ull, compute));
        CK(cudaMemcpyAsync(&host_results[i], table.current_device_ptr(ws_id), sizeof(uint32_t), cudaMemcpyDeviceToHost,
                           compute));
      } else {
        CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(ws_id)), 16, 0x9999u, compute));
        CK(cudaMemcpyAsync(&host_results[i], table.current_device_ptr(ws_id), sizeof(uint32_t), cudaMemcpyDeviceToHost,
                           compute));
      }
      exec.end_step(size_t(i));
    }
    exec.finish_pass();
    EXPECT(host_results[0] == 10011u);
    EXPECT(host_results[1] == 20011u);
    EXPECT(host_results[2] == 0x9999u);
    EXPECT(host_results[3] == 40011u);
    EXPECT(host_results[4] == 50011u);
    EXPECT(table.stream_arena_live_bytes() == 0);
    EXPECT(dev_pool.lent_bytes() == 2 * w_bytes);  // only the pre-mapped streaming arena stays mapped
    EXPECT(exec.stats().vmm.unmap_calls == 1);     // workspace teardown only; 0 streamed unmaps
    if (timed) {
      EXPECT(exec.stats().h2d_ms > 0.0);
      EXPECT(exec.stats().compute_ms > 0.0);
    }
  }

  CK(cudaFreeHost(host_results));
  for (uint32_t* p : host_w) CK(cudaFreeHost(p));
}

// Case 5 (F-04): Release overlapping in-flight pull_for_next is rejected (both arena range and fixed-VA).
void test_release_pull_overlap_rejected() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.ensure_stream_arena(2 * g);

  uint32_t* hb = nullptr;
  CK(cudaHostAlloc(&hb, 2 * g, cudaHostAllocDefault));
  ObjectDesc d;
  d.name = "overlap_obj";
  d.va_bytes = 2 * g;
  d.bytes = 2 * g;
  d.external_host = reinterpret_cast<uint8_t*>(hb);
  d.external_host_bytes = 2 * g;
  d.has_host_copy = true;
  const int obj = table.add_object(d);

  StepLists lists;
  StepEntry s0;
  s0.release.push_back({obj, 0, g, 0, /*arena_offset=*/0});
  s0.pull_for_next.push_back({obj, 0, g, 0, /*arena_offset=*/0});
  lists.steps.push_back(s0);

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  EXPECT(throws_type<std::logic_error>([&] { exec.start_pass(lists, compute); }));
  EXPECT(!exec.in_pass());
  CK(cudaFreeHost(hb));
}

// Case 6 (F-09, F-10): Error injection (zero-cap host pool on WB, 2nd-piece atomic rollback, state machine).
void test_error_injection_and_state_machine() {
  PagePool dev_pool(/*host=*/false);
  PagePool zero_host(/*host=*/true, -1, /*cap_bytes=*/0);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, zero_host, /*register_audit=*/false);

  uint32_t* ext_hb = nullptr;
  CK(cudaHostAlloc(&ext_hb, g, cudaHostAllocDefault));
  ObjectDesc d0, d1;
  d0.name = "ext_backed";
  d0.va_bytes = g;
  d0.bytes = g;
  d0.persistent = true;
  d0.external_host = reinterpret_cast<uint8_t*>(ext_hb);
  d0.external_host_bytes = g;
  d0.has_host_copy = true;
  d1.name = "pool_backed";
  d1.va_bytes = g;
  d1.bytes = g;
  d1.persistent = true;
  const int o0 = table.add_object(d0);
  const int o1 = table.add_object(d1);

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);

  // Zero-cap host pool on write-back: piece 0 has external host, piece 1 needs pool -> MUST fail before mutating piece 0!
  {
    StepLists lists;
    StepEntry s0;
    s0.allocate.push_back({o0, 0, g, 0});
    s0.allocate.push_back({o1, 0, g, 0});
    s0.write_back.push_back({o0, 0, g, 0});
    s0.write_back.push_back({o1, 0, g, 0});
    lists.steps.push_back(s0);
    exec.start_pass(lists, compute);
    exec.begin_step(0);
    table.mark_dirty(o0, true);
    table.mark_dirty(o1, true);
    EXPECT(throws_type<OutOfHostMemory>([&] { exec.end_step(0); }));
    EXPECT(exec.state() == PassState::Aborted);
    EXPECT(table.get(o0).is_dirty());  // piece 0 was NOT cleared before piece 1 failed!
    EXPECT(exec.stats().d2h_bytes == 0);
    exec.abort_pass();
    EXPECT(exec.state() == PassState::Idle);
    table.unmap_device(o0);
    table.unmap_device(o1);
  }

  // Two-phase pull: piece 0 valid, piece 1 missing host copy -> throws, piece 0 stays UNBOUND!
  table.ensure_stream_arena(2 * g);
  EXPECT(throws_type<std::logic_error>(
      [&] { exec.issue_pull({{o0, 0, g, 0, 0}, {o1, 0, g, 0, g}}, nullptr); }));
  EXPECT(table.stream_arena_live_bytes() == 0 && table.get(o0).mapped_bytes == 0 && table.get(o1).mapped_bytes == 0);

  // Two-phase release: piece 0 clean, piece 1 dirty persistent -> throws, piece 0 stays MAPPED!
  {
    StepLists lists;
    StepEntry s0;
    s0.allocate.push_back({o0, 0, g, 0});
    s0.allocate.push_back({o1, 0, g, 0});
    s0.release.push_back({o0, 0, g, 0});
    s0.release.push_back({o1, 0, g, 0});
    lists.steps.push_back(s0);
    exec.start_pass(lists, compute);
    exec.begin_step(0);
    table.mark_dirty(o0, false);
    table.mark_dirty(o1, true);
    EXPECT(throws_type<std::logic_error>([&] { exec.end_step(0); }));
    EXPECT(table.get(o0).mapped_bytes == g);  // piece 0 was NOT unmapped!
    exec.abort_pass();
    table.unmap_device(o0);
    table.unmap_device(o1);
  }

  // State machine out-of-order checks (F-10).
  {
    StepLists lists;
    lists.steps.push_back(StepEntry{});
    lists.steps.push_back(StepEntry{});
    EXPECT(throws_type<std::logic_error>([&] { exec.begin_step(0); }));  // before start_pass
    EXPECT(throws_type<std::logic_error>([&] { exec.end_step(0); }));    // before begin_step
    exec.start_pass(lists, compute);
    EXPECT(throws_type<std::logic_error>([&] { exec.start_pass(lists, compute); }));  // double start_pass
    EXPECT(throws_type<std::logic_error>([&] { exec.begin_step(1); }));               // out-of-order
    exec.begin_step(0);
    EXPECT(throws_type<std::logic_error>([&] { exec.begin_step(0); }));  // double begin_step
    EXPECT(throws_type<std::logic_error>([&] { exec.finish_pass(); }));  // finish inside step
    exec.end_step(0);
    EXPECT(throws_type<std::logic_error>([&] { exec.end_step(0); }));  // double end_step
    exec.finish_pass();
    EXPECT(!exec.in_pass());
    EXPECT(throws_type<std::logic_error>([&] { exec.begin_step(1); }));  // after finish_pass
  }

  CK(cudaFreeHost(ext_hb));
}

// Regression test for step 1 run b's refusal: releasing with external host copy + zero-cap pinned pool succeeds
// via the pre-mapped streaming arena with zero per-pull VMM calls.
void test_unmap_without_pinned_destination() {
  PagePool dev_pool(/*host=*/false);
  PagePool empty_host_pool(/*host=*/true, -1, /*cap_bytes=*/0);
  const size_t g = dev_pool.granule();
  const size_t bytes = 4 * g;
  ObjectTable table(dev_pool, empty_host_pool, /*register_audit=*/false);
  table.ensure_stream_arena(bytes);

  uint32_t* host_buf = nullptr;
  CK(cudaHostAlloc(&host_buf, bytes, cudaHostAllocDefault));
  for (size_t i = 0; i < bytes / 4; ++i) host_buf[i] = 0xCAFE0000u + uint32_t(i);

  ObjectDesc d;
  d.name = "L0 dense";
  d.kind = ObjectClass::dense_weights;
  d.va_bytes = bytes;
  d.bytes = bytes;
  d.external_host = reinterpret_cast<uint8_t*>(host_buf);
  d.external_host_bytes = bytes;
  d.has_host_copy = true;
  const int obj = table.add_object(d);

  StepLists lists;
  lists.pull_before_first.push_back({obj, 0, bytes, 0, /*arena_offset=*/0});
  StepEntry s0;
  s0.release.push_back({obj, 0, bytes, 0, /*arena_offset=*/0});
  lists.steps.push_back(s0);

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  exec.start_pass(lists, compute);
  exec.begin_step(0);
  EXPECT(table.stream_arena_live_bytes() == bytes);
  uint32_t readback = 0;
  CK(cudaMemcpyAsync(&readback, table.current_device_ptr(obj), 4, cudaMemcpyDeviceToHost, compute));
  CK(cudaStreamSynchronize(compute));
  EXPECT(readback == 0xCAFE0000u);
  exec.end_step(0);
  exec.finish_pass();

  EXPECT(table.stream_arena_live_bytes() == 0 && dev_pool.lent_bytes() == bytes);
  EXPECT(exec.stats().vmm.map_calls == 0 && exec.stats().vmm.unmap_calls == 0 && exec.stats().vmm.access_calls == 0);
  EXPECT(empty_host_pool.created_bytes() == 0 && exec.stats().d2h_bytes == 0 && exec.stats().h2d_bytes == bytes);
  CK(cudaFreeHost(host_buf));
}

// Case 7 (F-01, F-06, F-07, F-08, F-13) + Case 9 (audit lifecycle):
// End-to-end PagedRuntime driven from flatten_resource_plan(walk(floor_plan(m))) with exact live-bytes and VMM parity.
void test_paged_runtime_walk_integration_and_stats_parity() {
  std::atomic<int64_t> dev_acct{0}, host_acct{0};
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses,
                  [&](int64_t d) { dev_acct.fetch_add(d, std::memory_order_relaxed); },
                  [&](int64_t d) { host_acct.fetch_add(d, std::memory_order_relaxed); },
                  /*register_audit=*/true);

  const size_t g = rt.device_pool().granule();
  EXPECT(rt.vmm_cost().granule_bytes == g);
  EXPECT(rt.vmm_cost().map_ms_per_granule > 0.0);
  EXPECT(rt.vmm_cost().unmap_ms_per_granule > 0.0);
  EXPECT(rt.vmm_cost().access_ms_per_granule > 0.0);

  // Build a realistic multi-layer, multi-slice manifest (weights + KV with tail write-back + 2-slice row_result).
  using namespace flyx::interfaces;
  ResourceManifest m;
  auto add_obj = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx, uint64_t bytes, int slices = 1,
                     bool persistent = false, int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, idx};
    o.bytes = bytes;
    o.slices = slices;
    o.persistent = persistent;
    o.part = part;
    return m.add_object(o);
  };
  const int w0 = add_obj("L0 dense", ObjectKind::dense_weights, OwnerKind::layer, 0, 4 * g);
  const int w1 = add_obj("L1 dense", ObjectKind::dense_weights, OwnerKind::layer, 1, 4 * g);
  const int kv0 = add_obj("KV v0", ObjectKind::kv_exact, OwnerKind::visit, 0, 4 * g, 1, true);
  const int rows = add_obj("rows v0", ObjectKind::row_result, OwnerKind::visit, 0, 4 * g, 2, false);

  auto mk_step = [&](const char* name, int visit, int layer, int slice, uint64_t ws, std::vector<StepUse> uses) {
    ResourceStep s;
    s.kind = StepKind::layer;
    s.name = name;
    s.visit = visit;
    s.physical_layer = layer;
    s.slice = slice;
    s.uses = std::move(uses);
    s.workspace_ops = {{"op", ws}};
    return s;
  };
  // Visit 0 slice 0 (writes rows[0], writes KV[0..2g))
  m.steps.push_back(mk_step("v0_s0", 0, 0, 0, 2 * g,
                            {{w0, 0, 4 * g, Access::read, 0, 0, 0, 0},
                             {kv0, 0, 2 * g, Access::read_write, 2 * g, 0, 0, 0},
                             {rows, 0, 2 * g, Access::write, 2 * g, 0, 0, 0}}));
  // Visit 0 slice 1 (shares w0, extends KV to 4g writing tail [2g..4g), writes rows[1] at offset 2g)
  m.steps.push_back(mk_step("v0_s1", 0, 0, 1, 4 * g,
                            {{w0, 0, 4 * g, Access::read, 0, 0, 0, 0},
                             {kv0, 0, 4 * g, Access::read_write, 2 * g, 0, 0, 2 * g},
                             {rows, 1, 2 * g, Access::write, 2 * g, 0, 2 * g, 2 * g}}));
  // Visit 1 slice 0 (reads w1 + rows[0], shrinks workspace 4g -> 2g)
  m.steps.push_back(mk_step("v1_s0", 1, 1, 0, 2 * g,
                            {{w1, 0, 4 * g, Access::read, 0, 0, 0, 0},
                             {rows, 0, 2 * g, Access::read, 0, 0, 0, 0}}));
  // Visit 1 slice 1 (shares w1, reads rows[1] at offset 2g)
  m.steps.push_back(mk_step("v1_s1", 1, 1, 1, 2 * g,
                            {{w1, 0, 4 * g, Access::read, 0, 0, 0, 0},
                             {rows, 1, 2 * g, Access::read, 0, 0, 2 * g, 0}}));

  flyx::plan::WalkOptions wopt;
  flyx::plan::VmmCostModel vm;
  vm.granule_bytes = rt.vmm_cost().granule_bytes;
  vm.map_ms_per_granule = rt.vmm_cost().map_ms_per_granule;
  vm.unmap_ms_per_granule = rt.vmm_cost().unmap_ms_per_granule;
  vm.access_ms_per_granule = rt.vmm_cost().access_ms_per_granule;
  wopt.vmm = vm;
  const auto wr = flyx::plan::walk(m, flyx::plan::floor_plan(m), wopt);
  EXPECT(wr.valid);
  EXPECT(wr.vmm_overhead_total_ms > 0.0);

  ManifestRequest req;
  req.rows = 16;
  req.pass_rows = 16;
  req.sub_rows = 8;
  req.order = ManifestOrder::layer_by_layer;
  auto flat = flyx::plan::flatten_resource_plan(m, wr, req);
  flyx_res_vmm_cost out_cost{};
  flat.mutable_c_plan()->out_vmm_cost = &out_cost;

  rt.load_plan(flat.c_plan());
  EXPECT(out_cost.granule_bytes == g && out_cost.unmap_ms_per_granule > 0.0);
  // Load-time pool prewarming + backend accounting (F-06):
  EXPECT(rt.device_pool().created_bytes() > 0);
  EXPECT(size_t(dev_acct.load()) == rt.device_pool().created_bytes());
  EXPECT(size_t(host_acct.load()) == rt.host_pool().created_bytes());

  // Bind host sources for weights and initial KV prefix (as load does for file-backed weights / initial KV).
  uint32_t *h_w0 = nullptr, *h_w1 = nullptr, *h_kv = nullptr;
  CK(cudaHostAlloc(&h_w0, 4 * g, cudaHostAllocDefault));
  CK(cudaHostAlloc(&h_w1, 4 * g, cudaHostAllocDefault));
  CK(cudaHostAlloc(&h_kv, 4 * g, cudaHostAllocDefault));
  std::memset(h_w0, 0x11, 4 * g);
  std::memset(h_w1, 0x22, 4 * g);
  std::memset(h_kv, 0x33, 4 * g);

  const int tid_w0 = rt.find_object_by_key(m.objects[size_t(w0)].key);
  const int tid_w1 = rt.find_object_by_key(m.objects[size_t(w1)].key);
  const int tid_kv = rt.find_object_by_key(m.objects[size_t(kv0)].key);
  EXPECT(tid_w0 >= 0 && tid_w1 >= 0 && tid_kv >= 0);
  rt.objects().bind_external_host(tid_w0, reinterpret_cast<uint8_t*>(h_w0), true, 4 * g);
  rt.objects().bind_external_host(tid_w1, reinterpret_cast<uint8_t*>(h_w1), true, 4 * g);
  rt.objects().bind_external_host(tid_kv, reinterpret_cast<uint8_t*>(h_kv), true, 4 * g);

  // Execute the full flattened plan and assert at EVERY step: mapped_bytes == walk live_bytes!
  CudaStream compute;
  compute.create();
  rt.executor().reset_stats();
  rt.executor().start_pass(rt.lists(), compute, /*time_events=*/true);

  // Mid-pass load_plan MUST be refused (F-10)!
  EXPECT(throws_type<std::logic_error>([&] { rt.load_plan(flat.c_plan()); }));

  for (size_t s = 0; s < rt.lists().steps.size(); ++s) {
    rt.executor().begin_step(s);
    // All sizes in this manifest are exact multiples of g: total mapped bytes equal the unified transient arena
    // (arena_live_bytes == held_bytes), and live bytes inside the arena equal streamed + prefetch + workspace!
    EXPECT(rt.objects().total_mapped_device_bytes() == wr.steps[s].arena_live_bytes);
    EXPECT(rt.objects().stream_arena_live_bytes() ==
           wr.steps[s].streamed_bytes + wr.steps[s].prefetch_bytes + wr.steps[s].workspace_bytes);
    rt.executor().end_step(s);
  }
  rt.executor().finish_pass();

  // Zero cuMemCreate during serving (prewarmed at load, F-06)!
  EXPECT(rt.executor().stats().vmm.create_calls == 0);
  EXPECT(rt.executor().stats().vmm.release_calls == 0);
  EXPECT(rt.objects().stream_arena_live_bytes() == 0);
  EXPECT(rt.device_pool().lent_bytes() == vmm::round_up(wr.stream_arena_bytes, g));

  // EXACT walk-vs-executor VMM stats parity under the streaming arena: load maps the arena once; pass unmaps
  // workspace only (ZERO streamed unmaps)!
  const auto& vmm = rt.executor().stats().vmm;
  const auto& lvmm = rt.load_vmm_stats();
  EXPECT(lvmm.map_calls + vmm.map_calls == wr.vmm_map_calls_total);
  EXPECT(vmm.unmap_calls == wr.vmm_unmap_calls_total);
  EXPECT(lvmm.access_calls + vmm.access_calls == wr.vmm_access_calls_total);
  EXPECT(lvmm.map_granules + vmm.map_granules == wr.vmm_mapped_granules_total);
  EXPECT(vmm.unmap_granules == wr.vmm_unmapped_granules_total);
  EXPECT(lvmm.access_granules + vmm.access_granules == wr.vmm_access_granules_total);

  // Re-publish validation checks (F-07, F-13, F-15):
  {
    auto bad_ws = flat;
    bad_ws.header.max_workspace_bytes = 8 * g;  // exceeds reserved 4*g VA
    EXPECT(throws_type<std::out_of_range>([&] { rt.load_plan(bad_ws.c_plan()); }));
  }
  {
    auto bad_obj = flat;
    bad_obj.objects[0].bytes = 8 * g;  // exceeds reserved 4*g VA
    bad_obj.objects[0].max_bytes = 8 * g;
    EXPECT(throws_type<std::out_of_range>([&] { rt.load_plan(bad_obj.c_plan()); }));
  }
  {
    auto bad_kind = flat;
    bad_kind.objects[0].kind = 99;
    EXPECT(throws_type<std::invalid_argument>([&] { rt.load_plan(bad_kind.c_plan()); }));
  }
  {
    auto dup_key = flat;
    dup_key.objects[1].key = dup_key.objects[0].key;
    EXPECT(throws_type<std::invalid_argument>([&] { rt.load_plan(dup_key.c_plan()); }));
  }
  {
    auto bad_piece = flat;
    bad_piece.pull_before_first[0].object = 999;
    EXPECT(throws_type<std::out_of_range>([&] { rt.load_plan(bad_piece.c_plan()); }));
  }
  {
    auto bad_off = flat;
    bad_off.pull_before_first[0].offset = 3 * g;
    bad_off.pull_before_first[0].bytes = 2 * g;  // 5g > 4g VA
    EXPECT(throws_type<std::out_of_range>([&] { rt.load_plan(bad_off.c_plan()); }));
  }

  std::printf(
      "paged_test walk-vs-exec: maps=%llu/%llu unmaps=%llu/%llu access=%llu/%llu granules=%llu/%llu "
      "walk_vmm=%.3f ms exec_vmm=%.3f ms\n",
      (unsigned long long)vmm.map_calls, (unsigned long long)wr.vmm_map_calls_total,
      (unsigned long long)vmm.unmap_calls, (unsigned long long)wr.vmm_unmap_calls_total,
      (unsigned long long)vmm.access_calls, (unsigned long long)wr.vmm_access_calls_total,
      (unsigned long long)vmm.map_granules, (unsigned long long)wr.vmm_mapped_granules_total, wr.vmm_overhead_total_ms,
      vmm.total_ms());

  CK(cudaFreeHost(h_w0));
  CK(cudaFreeHost(h_w1));
  CK(cudaFreeHost(h_kv));
}

// Case 9: Audit-enabled ObjectTable lifecycle & duplicate zero-VA guard (F-15).
void test_audit_enabled_lifecycle() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/true);

  // Duplicate zero-VA object id MUST throw (guarded by explicit active flag, not device_va != 0).
  ObjectDesc z;
  z.id = 0;
  z.name = "zero_va";
  z.va_bytes = 0;
  z.bytes = 0;
  EXPECT(table.add_object(z) == 0);
  EXPECT(throws_type<std::logic_error>([&] { table.add_object(z); }));

  ObjectDesc real;
  real.id = 1;
  real.name = "audited_ws";
  real.kind = ObjectClass::workspace;
  real.va_bytes = 2 * g;
  EXPECT(table.add_object(real) == 1);
  table.map_device(1, 2 * g);
  EXPECT(table.total_mapped_device_bytes() == 2 * g);
  table.unmap_device(1);
  EXPECT(table.total_mapped_device_bytes() == 0);
}

// --- Hand-built flat plans for the runtime-level cases below ---

void hand_add_object(flyx::plan::FlatResourcePlan& flat, const char* name, int kind, uint64_t key, uint64_t bytes,
                     int resident = 0, int persistent = 0, uint64_t max_bytes = 0, int keep = -1) {
  flat.names.emplace_back(name);
  flyx_res_object o{};
  o.id = int(flat.objects.size());
  o.kind = kind;
  o.owner_kind = 1;
  o.owner_index = o.id;
  o.part = 0;
  o.slices = 1;
  o.persistent = persistent;
  o.resident = resident;
  o.keep = keep >= 0 ? keep : (resident ? FLYX_RES_KEEP_RESIDENT : FLYX_RES_KEEP_STREAMED);
  o.key = key;
  o.bytes = bytes;
  o.max_bytes = max_bytes > 0 ? max_bytes : bytes;
  flat.objects.push_back(o);
}

flyx_res_piece hand_piece(int object, uint64_t bytes, uint64_t offset = 0,
                          uint64_t arena_offset = FLYX_RES_NO_ARENA_OFFSET, int32_t copy_group = -1) {
  flyx_res_piece p{};
  p.object = object;
  p.slice = 0;
  p.bytes = bytes;
  p.offset = offset;
  p.arena_offset = arena_offset;
  p.copy_group = copy_group;
  return p;
}

void hand_step(flyx::plan::FlatResourcePlan& flat, const std::vector<flyx_res_piece>& pull,
               const std::vector<flyx_res_piece>& alloc, const std::vector<flyx_res_piece>& wb,
               const std::vector<flyx_res_piece>& rel, uint64_t workspace = 0,
               uint64_t workspace_arena_offset = FLYX_RES_NO_ARENA_OFFSET) {
  flyx_res_step s{};
  s.kind = 0;
  s.workspace_bytes = workspace;
  s.workspace_arena_offset = workspace_arena_offset;
  auto add = [&](const std::vector<flyx_res_piece>& src, uint32_t* off, uint32_t* cnt) {
    *off = uint32_t(flat.pieces.size());
    *cnt = uint32_t(src.size());
    for (const auto& p : src) flat.pieces.push_back(p);
  };
  add(pull, &s.pull_offset, &s.pull_count);
  add(alloc, &s.alloc_offset, &s.alloc_count);
  add(wb, &s.write_back_offset, &s.write_back_count);
  add(rel, &s.release_offset, &s.release_count);
  flat.steps.push_back(s);
}

void hand_finish(flyx::plan::FlatResourcePlan& flat, int pull_ahead = 1, uint64_t max_workspace = 0,
                 uint64_t stream_arena_bytes = 0, uint32_t phase = 0) {
  flat.header = flyx_resource_plan{};
  flat.header.struct_size = uint32_t(sizeof(flyx_resource_plan));
  flat.header.phase = phase;
  flat.header.rows = 1;
  flat.header.pass_rows = 1;
  flat.header.sub_rows = 1;
  flat.header.order = 0;
  flat.header.pull_ahead = pull_ahead;
  flat.header.max_workspace_bytes = max_workspace;
  flat.header.stream_arena_bytes = stream_arena_bytes;
  flat.header.stream_arena_align = 256;
  flat.rebind_pointers();
}

uint32_t read_device_u32(const uint8_t* ptr) {
  uint32_t v = 0;
  CK(cudaMemcpy(&v, ptr, sizeof(v), cudaMemcpyDeviceToHost));
  return v;
}

// Case N-5: resident objects are pinned at load_plan (before step 0), counted in the pool prewarm, never released
// by the executor, kept (not remapped) across a same-set re-publish, and retired when a plan drops them.
void test_resident_objects_pinned_at_load() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();

  flyx::plan::FlatResourcePlan flat;
  hand_add_object(flat, "resident experts", /*kind=*/1, /*key=*/101, 2 * g, /*resident=*/1);
  hand_add_object(flat, "dense", /*kind=*/0, /*key=*/102, 2 * g);
  flat.pull_before_first.push_back(hand_piece(1, 2 * g, 0, /*arena_offset=*/0));
  hand_step(flat, {}, {}, {}, {hand_piece(1, 2 * g, 0, /*arena_offset=*/0)});
  hand_finish(flat, /*pull_ahead=*/1, /*max_workspace=*/0, /*stream_arena_bytes=*/2 * g);

  rt.load_plan(flat.c_plan());
  EXPECT(rt.plan_pull_ahead() == 1 && rt.lists().pull_ahead == 1);
  const int expert = rt.find_object_by_key(101);
  EXPECT(expert >= 0);
  EXPECT(rt.resident_pieces().size() == 1);
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);  // 2g resident pin + 2g streaming arena mapped at load
  EXPECT(rt.device_pool().created_bytes() == 4 * g);
  EXPECT(rt.device_pool().lent_bytes() == 4 * g);

  // Resident contents live on the device from load on.
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(rt.objects().get(expert).device_ptr()), (2 * g) / 4, 0xE5000000u,
                     nullptr));
  CK(cudaDeviceSynchronize());

  uint8_t* host_dense = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&host_dense), 2 * g, cudaHostAllocDefault));
  std::memset(host_dense, 0x11, 2 * g);
  const int dense = rt.find_object_by_key(102);
  rt.objects().bind_external_host(dense, host_dense, true, 2 * g);

  CudaStream compute;
  compute.create();
  rt.executor().start_pass(rt.lists(), compute);
  rt.executor().begin_step(0);
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);  // resident pin + streaming arena (zero VMM on pull!)
  EXPECT(rt.objects().stream_arena_live_bytes() == 2 * g);
  rt.executor().end_step(0);
  rt.executor().finish_pass();
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);  // arena stays mapped; resident pin untouched
  EXPECT(rt.objects().stream_arena_live_bytes() == 0);
  EXPECT(rt.objects().get(expert).mapped_bytes == 2 * g);
  EXPECT(read_device_u32(rt.objects().get(expert).device_ptr()) == 0xE5000000u);

  // Re-publishing the same resident set keeps the pin (no remap, contents survive).
  rt.load_plan(flat.c_plan());
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);
  EXPECT(read_device_u32(rt.objects().get(expert).device_ptr()) == 0xE5000000u);

  // A plan that no longer marks the object resident retires the pin (streaming arena stays mapped).
  auto flat2 = flat;
  flat2.objects[0].resident = 0;
  flat2.objects[0].keep = FLYX_RES_KEEP_HOST_READ;
  rt.load_plan(flat2.c_plan());
  EXPECT(rt.resident_pieces().empty());
  EXPECT(rt.objects().get(expert).mapped_bytes == 0);
  EXPECT(rt.objects().total_mapped_device_bytes() == 2 * g);  // streaming arena only

  CK(cudaFreeHost(host_dense));
}

// Case N-2: aborting mid-pass releases every pull/allocate the pass acquired (but nothing held before the pass).
void test_abort_pass_releases_acquisitions() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.ensure_stream_arena(2 * g);

  uint32_t *ha = nullptr, *hb = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&ha), g, cudaHostAllocDefault));
  CK(cudaHostAlloc(reinterpret_cast<void**>(&hb), g, cudaHostAllocDefault));
  std::memset(ha, 0xA0, g);
  std::memset(hb, 0xB0, g);
  auto add_ext = [&](const char* name, uint8_t* host) {
    ObjectDesc d;
    d.name = name;
    d.kind = ObjectClass::dense_weights;
    d.va_bytes = g;
    d.bytes = g;
    d.external_host = host;
    d.external_host_bytes = g;
    d.has_host_copy = true;
    return table.add_object(d);
  };
  const int a = add_ext("a", reinterpret_cast<uint8_t*>(ha));
  const int b = add_ext("b", reinterpret_cast<uint8_t*>(hb));
  ObjectDesc dc;
  dc.name = "c_alloc";
  dc.va_bytes = g;
  dc.bytes = g;
  const int c = table.add_object(dc);
  ObjectDesc dx;
  dx.name = "pre_pass_pin";
  dx.va_bytes = g;
  dx.bytes = g;
  const int x = table.add_object(dx);
  ObjectDesc dd;
  dd.name = "no_host";
  dd.va_bytes = g;
  dd.bytes = g;
  const int d = table.add_object(dd);

  // Held before the pass (e.g. a resident pin): abort must return mapped bytes to pin + streaming arena.
  table.acquire_device_range(x, 0, g);
  EXPECT(table.total_mapped_device_bytes() == 3 * g);

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  {
    StepLists lists;
    lists.pull_before_first.push_back({a, 0, g, 0, /*arena_offset=*/0});
    StepEntry s0;
    s0.pull_for_next.push_back({b, 0, g, 0, /*arena_offset=*/g});
    s0.allocate.push_back({c, 0, g, 0});  // Keep::lent fixed-VA allocate
    s0.release.push_back({a, 0, g, 0, /*arena_offset=*/0});
    lists.steps = {s0, StepEntry{}};
    exec.start_pass(lists, compute);
    exec.begin_step(0);
    exec.end_step(0);
    EXPECT(table.total_mapped_device_bytes() == 4 * g);  // pin + 2g arena + lent c
    EXPECT(table.stream_arena_live_bytes() == g);        // b bound in arena
    exec.begin_step(1);
    exec.abort_pass();  // mid-pass abort, inside a step
    EXPECT(table.total_mapped_device_bytes() == 3 * g);  // pin + 2g arena, lent c freed
    EXPECT(table.stream_arena_live_bytes() == 0);        // b unbound
    EXPECT(table.get(b).mapped_bytes == 0 && table.get(c).mapped_bytes == 0);
    EXPECT(table.get(x).mapped_bytes == g);
  }
  {
    // A begin_step that fails (pull with no host copy) leaves the pass Aborted; aborting still cleans up.
    StepLists lists;
    StepEntry s0;
    s0.pull_for_next.push_back({d, 0, g, 0, /*arena_offset=*/0});
    lists.steps = {s0};
    exec.start_pass(lists, compute);
    EXPECT(throws_type<std::logic_error>([&] { exec.begin_step(0); }));
    EXPECT(exec.state() == PassState::Aborted);
    exec.abort_pass();
    EXPECT(table.total_mapped_device_bytes() == 3 * g && table.stream_arena_live_bytes() == 0);
  }

  table.release_device_range(x, 0, g);
  EXPECT(table.total_mapped_device_bytes() == 2 * g && dev_pool.lent_bytes() == 2 * g);
  CK(cudaFreeHost(ha));
  CK(cudaFreeHost(hb));
}

// Case N-3: begin_step marks allocate/write-back ranges dirty itself, so releasing a dirty persistent range
// without its write-back is refused (and a partial write-back does not license releasing the rest).
void test_dirty_tracking_and_persistent_guard() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  auto add_persistent = [&](const char* name) {
    ObjectDesc d;
    d.name = name;
    d.kind = ObjectClass::kv_exact;
    d.va_bytes = 2 * g;
    d.bytes = 2 * g;
    d.persistent = true;
    return table.add_object(d);
  };
  const int no_wb = add_persistent("kv_no_wb");
  const int with_wb = add_persistent("kv_with_wb");
  const int partial = add_persistent("kv_partial");

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);

  {  // allocate + release, no write-back piece anywhere: end_step must refuse.
    StepLists lists;
    StepEntry s0;
    s0.allocate.push_back({no_wb, 0, 2 * g, 0});
    s0.release.push_back({no_wb, 0, 2 * g, 0});
    lists.steps = {s0};
    exec.start_pass(lists, compute);
    exec.begin_step(0);
    EXPECT(table.get(no_wb).is_dirty());  // marked by begin_step, no manual mark_dirty call
    EXPECT(table.get(no_wb).has_dirty_in(0, 2 * g));
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(no_wb).device_ptr()), (2 * g) / 4, 0xD1000000u,
                       compute));
    EXPECT(throws_type<std::logic_error>([&] { exec.end_step(0); }));
    EXPECT(table.get(no_wb).mapped_bytes == 2 * g);  // refused before any unmap
    exec.abort_pass();
    EXPECT(table.get(no_wb).mapped_bytes == 0);
  }
  {  // allocate + write-back + release: clean release, host copy valid afterwards.
    StepLists lists;
    StepEntry s0;
    s0.allocate.push_back({with_wb, 0, 2 * g, 0});
    s0.write_back.push_back({with_wb, 0, 2 * g, 0});
    s0.release.push_back({with_wb, 0, 2 * g, 0});
    lists.steps = {s0};
    exec.start_pass(lists, compute);
    exec.begin_step(0);
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(with_wb).device_ptr()), (2 * g) / 4, 0xD2000000u,
                       compute));
    exec.end_step(0);
    exec.finish_pass();
    EXPECT(table.get(with_wb).host_range_valid(0, 2 * g));
    EXPECT(!table.get(with_wb).is_dirty());
    EXPECT(table.get(with_wb).mapped_bytes == 0);
  }
  {  // partial write-back + whole release: the unwritten-back tail is still dirty, so still refused.
    StepLists lists;
    StepEntry s0;
    s0.allocate.push_back({partial, 0, 2 * g, 0});
    s0.write_back.push_back({partial, 0, g, 0});
    s0.release.push_back({partial, 0, 2 * g, 0});
    lists.steps = {s0};
    exec.start_pass(lists, compute);
    exec.begin_step(0);
    EXPECT(throws_type<std::logic_error>([&] { exec.end_step(0); }));
    EXPECT(table.get(partial).mapped_bytes == 2 * g);
    exec.abort_pass();
    EXPECT(table.get(partial).mapped_bytes == 0);
  }
  EXPECT(table.total_mapped_device_bytes() == 0 && dev_pool.lent_bytes() == 0);
}

// Case N-4: an external host buffer shorter than the object bounds every host range; write-back past its end
// throws instead of writing past the caller's pinned allocation.
void test_external_host_length_checked() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  uint8_t* buf = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&buf), 2 * g, cudaHostAllocDefault));
  ObjectDesc d;
  d.name = "short_ext";
  d.kind = ObjectClass::kv_exact;
  d.va_bytes = 4 * g;
  d.bytes = 4 * g;
  d.persistent = true;
  const int obj = table.add_object(d);
  table.bind_external_host(obj, buf, true, 2 * g);  // buffer is only the first 2g

  EXPECT(table.get(obj).host_range_valid(0, 2 * g));
  EXPECT(!table.get(obj).host_range_valid(2 * g, 2 * g));
  EXPECT(!table.get(obj).host_range_valid(0, 4 * g));
  EXPECT(throws_type<std::out_of_range>([&] { table.ensure_host_backing_range(obj, 2 * g, 2 * g); }));
  EXPECT(throws_type<std::out_of_range>([&] { table.add_host_valid_range(obj, 2 * g, 2 * g); }));
  EXPECT(throws_type<std::out_of_range>([&] { table.bind_external_host(obj, buf, true, 8 * g); }));
  // The failed rebind above must not have replaced the recorded 2g length.
  EXPECT(!table.get(obj).host_range_valid(0, 4 * g));

  // End to end: a write-back piece past the buffer is refused in end_step before any D2H is enqueued.
  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  StepLists lists;
  StepEntry s0;
  s0.allocate.push_back({obj, 0, 4 * g, 0});
  s0.write_back.push_back({obj, 0, 2 * g, 2 * g});
  lists.steps = {s0};
  exec.start_pass(lists, compute);
  exec.begin_step(0);
  EXPECT(throws_type<std::out_of_range>([&] { exec.end_step(0); }));
  EXPECT(exec.stats().d2h_bytes == 0);
  exec.abort_pass();
  EXPECT(table.get(obj).mapped_bytes == 0);

  CK(cudaFreeHost(buf));
}

// Case N-1: whole-prefix (map_device) and interval (acquire/release_device_range) mapping never mix on one
// object; fully unmapping returns it to mode none, where either mode may start again.
void test_map_mode_exclusivity() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  ObjectDesc d;
  d.name = "mode_obj";
  d.va_bytes = 8 * g;
  d.bytes = 8 * g;
  const int obj = table.add_object(d);
  EXPECT(table.get(obj).map_mode == DeviceMapMode::none);

  table.acquire_device_range(obj, 3 * g, g);  // interval slice away from the prefix
  EXPECT(table.get(obj).map_mode == DeviceMapMode::interval);
  EXPECT(throws_type<std::logic_error>([&] { table.map_device(obj, 4 * g); }));
  EXPECT(throws_type<std::logic_error>([&] { table.map_device(obj, 0); }));
  table.release_device_range(obj, 3 * g, g);
  EXPECT(table.get(obj).map_mode == DeviceMapMode::none && table.get(obj).mapped_bytes == 0);

  table.map_device(obj, 2 * g);
  EXPECT(table.get(obj).map_mode == DeviceMapMode::whole_prefix);
  EXPECT(throws_type<std::logic_error>([&] { table.acquire_device_range(obj, 0, g); }));
  table.map_device(obj, g);  // shrink stays in whole-prefix mode
  EXPECT(table.get(obj).map_mode == DeviceMapMode::whole_prefix && table.get(obj).mapped_bytes == g);
  table.unmap_device(obj);
  EXPECT(table.get(obj).map_mode == DeviceMapMode::none && table.get(obj).mapped_bytes == 0);

  table.acquire_device_range(obj, 0, g);  // either mode may start again from none
  EXPECT(table.get(obj).map_mode == DeviceMapMode::interval);
  table.unmap_device(obj);  // force teardown works for interval mode too
  EXPECT(table.get(obj).map_mode == DeviceMapMode::none && table.get(obj).mapped_bytes == 0);
  EXPECT(dev_pool.lent_bytes() == 0);
}

// Case N-6: a plan whose simulated peak exceeds a pool cap is refused at load, naming the peak, its step, and
// the shortfall (for both the device cap and the pinned-host cap).
void test_prewarm_refuses_over_cap_plan() {
  const size_t unlimited = std::numeric_limits<size_t>::max();
  {
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    const size_t g = rt.device_pool().granule();
    rt.prewarm_pools(0, 0, /*dev_cap=*/4 * g, unlimited);
    flyx::plan::FlatResourcePlan flat;
    hand_add_object(flat, "dense4", /*kind=*/0, /*key=*/201, 4 * g);
    flat.pull_before_first.push_back(hand_piece(0, 4 * g, 0, /*arena_offset=*/0));
    hand_step(flat, {}, {}, {}, {}, /*workspace=*/2 * g);  // peak at step 0: 4g arena + 2g workspace = 6g
    hand_finish(flat, 1, /*max_workspace=*/2 * g, /*stream_arena_bytes=*/4 * g);

    std::string msg;
    bool caught = false;
    try {
      rt.load_plan(flat.c_plan());
    } catch (const std::out_of_range& e) {
      caught = true;
      msg = e.what();
    }
    EXPECT(caught);
    EXPECT(msg.find("exceeds device pool cap") != std::string::npos);
    EXPECT(msg.find(std::to_string(6 * g)) != std::string::npos);         // the peak
    EXPECT(msg.find("at step 0") != std::string::npos);                   // where it occurs
    EXPECT(msg.find("by " + std::to_string(2 * g)) != std::string::npos);  // the shortfall
    EXPECT(!rt.has_plan());                                                // refused, not half-loaded
  }
  {
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    const size_t g = rt.device_pool().granule();
    rt.prewarm_pools(0, 0, unlimited, /*host_cap=*/2 * g);
    flyx::plan::FlatResourcePlan flat;
    hand_add_object(flat, "kv4", /*kind=*/5, /*key=*/202, 4 * g, /*resident=*/0, /*persistent=*/1);
    hand_step(flat, {}, {hand_piece(0, 4 * g, 0, /*arena_offset=*/0)}, {hand_piece(0, 4 * g, 0, /*arena_offset=*/0)},
              {});
    hand_finish(flat, 1, 0, /*stream_arena_bytes=*/4 * g);

    std::string msg;
    bool caught = false;
    try {
      rt.load_plan(flat.c_plan());
    } catch (const std::out_of_range& e) {
      caught = true;
      msg = e.what();
    }
    EXPECT(caught);
    EXPECT(msg.find("exceeds host pool cap") != std::string::npos);
    EXPECT(msg.find(std::to_string(4 * g)) != std::string::npos);
    EXPECT(msg.find("at step 0") != std::string::npos);
    EXPECT(msg.find("by " + std::to_string(2 * g)) != std::string::npos);
    EXPECT(!rt.has_plan());
  }
}

// Event ring: with pull_ahead k, step i's pull_for_next targets step i+k and each piece waits on its issuing
// step's slot. Exercised for k = 1, 2, 3 with no per-step host synchronisation.
void test_pull_ahead_ring() {
  constexpr int kSteps = 6;
  for (int k : {1, 2, 3}) {
    std::vector<uint32_t*> hosts(kSteps, nullptr);
    {
      PagePool dev_pool(/*host=*/false);
      PagePool host_pool(/*host=*/true);
      const size_t g = dev_pool.granule();
      const size_t bytes = g;
      const size_t count = bytes / sizeof(uint32_t);
      ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
      // Ring of (k + 1) slots in the streaming arena so pull_ahead=k never collides with live steps.
      const size_t ring_slots = size_t(k) + 1;
      table.ensure_stream_arena(ring_slots * bytes);
      std::vector<int> w_ids(kSteps, -1);
      for (int i = 0; i < kSteps; ++i) {
        CK(cudaHostAlloc(reinterpret_cast<void**>(&hosts[size_t(i)]), bytes, cudaHostAllocDefault));
        for (size_t j = 0; j < count; ++j) hosts[size_t(i)][j] = uint32_t((i + 1) * 10000) + uint32_t(j);
        ObjectDesc d;
        d.name = "ring_w" + std::to_string(i);
        d.kind = ObjectClass::dense_weights;
        d.va_bytes = bytes;
        d.bytes = bytes;
        d.external_host = reinterpret_cast<uint8_t*>(hosts[size_t(i)]);
        d.external_host_bytes = bytes;
        d.has_host_copy = true;
        w_ids[size_t(i)] = table.add_object(d);
      }
      ObjectDesc ws_d;
      ws_d.name = "ring_ws";
      ws_d.kind = ObjectClass::workspace;
      ws_d.va_bytes = bytes;
      const int ws = table.add_object(ws_d);

      auto slot_off = [&](int idx) -> size_t { return (size_t(idx) % ring_slots) * bytes; };
      StepLists lists;
      lists.workspace_object = ws;
      lists.pull_ahead = k;
      for (int t = 0; t < kSteps; ++t) {
        if (t < k) lists.pull_before_first.push_back({w_ids[size_t(t)], 0, bytes, 0, slot_off(t)});
      }
      for (int i = 0; i < kSteps; ++i) {
        StepEntry e;
        e.workspace_bytes = bytes;
        e.release.push_back({w_ids[size_t(i)], 0, bytes, 0, slot_off(i)});
        if (i + k < kSteps) e.pull_for_next.push_back({w_ids[size_t(i + k)], 0, bytes, 0, slot_off(i + k)});
        lists.steps.push_back(std::move(e));
      }

      std::vector<uint32_t> results(kSteps, 0);
      CudaStream compute;
      compute.create();
      StepExecutor exec(table);
      exec.start_pass(lists, compute);
      EXPECT(exec.pull_ahead() == k);
      for (int i = 0; i < kSteps; ++i) {
        exec.begin_step(size_t(i));
        CK(launch_add_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(ws)),
                          reinterpret_cast<const uint32_t*>(table.current_device_ptr(w_ids[size_t(i)])), count, 11u,
                          compute));
        CK(cudaMemcpyAsync(&results[size_t(i)], table.current_device_ptr(ws), sizeof(uint32_t), cudaMemcpyDeviceToHost,
                           compute));
        exec.end_step(size_t(i));  // no host sync inside the loop: waits ride on the ring events
      }
      exec.finish_pass();
      for (int i = 0; i < kSteps; ++i) {
        EXPECT(results[size_t(i)] == uint32_t((i + 1) * 10000) + 11u);
      }
      EXPECT(exec.stats().pull_ops == size_t(kSteps));
      EXPECT(exec.stats().h2d_bytes == size_t(kSteps) * bytes);
      EXPECT(exec.stats().vmm.unmap_calls == 1);  // workspace teardown only; 0 streamed unmaps
      EXPECT(table.stream_arena_live_bytes() == 0 && dev_pool.lent_bytes() == ring_slots * bytes);
    }
    for (uint32_t* h : hosts) CK(cudaFreeHost(h));
  }
}

// Case M-2: finish_pass refuses loudly (naming object, range, step) when a pass acquired ranges its steps never
// released, retiring them first; partial-overlap releases split tracked entries exactly, and abort stays quiet.
void test_finish_pass_refuses_unreleased_acquisitions() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  uint8_t* host = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&host), 2 * g, cudaHostAllocDefault));
  std::memset(host, 0x5A, 2 * g);
  ObjectDesc d;
  d.name = "leftover_obj";
  d.kind = ObjectClass::dense_weights;
  d.va_bytes = 2 * g;
  d.bytes = 2 * g;
  d.external_host = host;
  d.external_host_bytes = 2 * g;
  d.has_host_copy = true;
  const int obj = table.add_object(d);

  ObjectDesc d2;
  d2.name = "overlap_obj";
  d2.va_bytes = 6 * g;
  d2.bytes = 6 * g;
  const int obj2 = table.add_object(d2);

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);

  auto finish_error = [&]() -> std::string {
    try {
      exec.finish_pass();
    } catch (const std::logic_error& e) {
      return e.what();
    }
    return {};
  };

  {  // Pulled before the first step, never released: finish must refuse, naming the leftover.
    table.ensure_stream_arena(2 * g);
    StepLists lists;
    lists.pull_before_first.push_back({obj, 0, 2 * g, 0, /*arena_offset=*/0});
    lists.steps.push_back(StepEntry{});
    exec.start_pass(lists, compute);
    exec.begin_step(0);
    exec.end_step(0);
    const std::string msg = finish_error();
    EXPECT(!msg.empty());
    EXPECT(msg.find("never released") != std::string::npos);
    EXPECT(msg.find("leftover_obj") != std::string::npos);
    EXPECT(msg.find("[0, " + std::to_string(2 * g) + ")") != std::string::npos);
    EXPECT(msg.find("acquired at step -1") != std::string::npos);
    EXPECT(!exec.in_pass());  // refusal still resets to Idle
    EXPECT(table.stream_arena_live_bytes() == 0);  // and the leftover was unbound, not leaked
    EXPECT(exec.stats().unreleased_pass_acquisitions == 1);
    EXPECT(exec.stats().unreleased_pass_bytes == 2 * g);
  }
  {  // Partial overlap: acquire [0,4g), release only [2g,4g): the [0,2g) remainder is the named leftover.
    StepLists lists;
    StepEntry s0;
    s0.allocate.push_back({obj2, 0, 4 * g, 0});
    s0.release.push_back({obj2, 0, 2 * g, 2 * g});
    lists.steps = {s0, StepEntry{}};
    exec.start_pass(lists, compute);
    exec.begin_step(0);
    exec.end_step(0);
    exec.begin_step(1);
    exec.end_step(1);
    const std::string msg = finish_error();
    EXPECT(msg.find("[0, " + std::to_string(2 * g) + ")") != std::string::npos);
    EXPECT(msg.find("acquired at step 0") != std::string::npos);
    EXPECT(!exec.in_pass());
    EXPECT(table.get(obj2).mapped_bytes == 0);  // exact-match tracking used to strand the tail here
  }
  {  // Stacked overlapping acquires + a partial release + abort: quiet cleanup still returns every granule.
    StepLists lists;
    StepEntry s0, s1;
    s0.allocate.push_back({obj2, 0, 4 * g, 0});
    s1.allocate.push_back({obj2, 0, 4 * g, 2 * g});
    s1.release.push_back({obj2, 0, 3 * g, 0});
    lists.steps = {s0, s1};
    exec.start_pass(lists, compute);
    exec.begin_step(0);
    exec.end_step(0);
    exec.begin_step(1);
    exec.abort_pass();
    EXPECT(table.get(obj2).mapped_bytes == 0 && dev_pool.lent_bytes() == 2 * g);
  }

  CK(cudaFreeHost(host));
}

// Case M-5: a pull clears dirtiness when the copy completes (deferred per ring slot), not when it is enqueued.
void test_pull_clears_dirty_on_completion() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.ensure_stream_arena(2 * g);

  uint8_t* host = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&host), 2 * g, cudaHostAllocDefault));
  std::memset(host, 0xC3, 2 * g);
  ObjectDesc d;
  d.name = "pull_clean_obj";
  d.kind = ObjectClass::kv_exact;
  d.va_bytes = 2 * g;
  d.bytes = 2 * g;
  d.persistent = true;
  d.external_host = host;
  d.external_host_bytes = 2 * g;
  d.has_host_copy = true;
  const int obj = table.add_object(d);
  table.mark_dirty_range(obj, 0, 2 * g);  // stale device contents until the pull lands

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  StepLists lists;
  StepEntry s0, s1;
  s0.pull_for_next.push_back({obj, 0, 2 * g, 0, /*arena_offset=*/0});
  s1.release.push_back({obj, 0, 2 * g, 0, /*arena_offset=*/0});
  lists.steps = {s0, s1};

  exec.start_pass(lists, compute);
  exec.begin_step(0);  // pull enqueued on the copy stream, almost certainly still in flight...
  EXPECT(table.get(obj).is_dirty());  // ...but the clear is deferred to completion, not applied at enqueue
  exec.end_step(0);
  exec.begin_step(1);  // compute stream now waits on the pull event; host flag still deferred
  EXPECT(table.get(obj).is_dirty());
  exec.end_step(1);  // streamed release checks pending pull clears without host stall
  exec.finish_pass();
  EXPECT(!table.get(obj).is_dirty());
  EXPECT(table.get(obj).host_range_valid(0, 2 * g));
  EXPECT(table.stream_arena_live_bytes() == 0);

  CK(cudaFreeHost(host));
}

// Case M-4: pull_ahead is bounded to [1, n_steps] at both the runtime and the executor.
void test_pull_ahead_bounds() {
  {
    PagePool dev_pool(/*host=*/false);
    PagePool host_pool(/*host=*/true);
    ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
    CudaStream compute;
    compute.create();
    StepExecutor exec(table);
    auto lists_for = [&](int ahead, int nsteps) {
      StepLists lists;
      lists.pull_ahead = ahead;
      for (int i = 0; i < nsteps; ++i) lists.steps.push_back(StepEntry{});
      return lists;
    };
    EXPECT(throws_type<std::invalid_argument>([&] { exec.start_pass(lists_for(3, 2), compute); }));
    EXPECT(throws_type<std::invalid_argument>([&] { exec.start_pass(lists_for(0, 2), compute); }));
    EXPECT(throws_type<std::invalid_argument>([&] { exec.start_pass(lists_for(-2, 2), compute); }));
    EXPECT(!exec.in_pass());
    exec.start_pass(lists_for(2, 2), compute);  // the boundary value itself is legal
    exec.abort_pass();
  }
  {
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    const size_t g = rt.device_pool().granule();
    flyx::plan::FlatResourcePlan flat;
    hand_add_object(flat, "dense", /*kind=*/0, /*key=*/501, g);
    hand_step(flat, {}, {}, {}, {});
    hand_step(flat, {}, {}, {}, {});
    hand_finish(flat, /*pull_ahead=*/3);
    std::string msg;
    bool caught = false;
    try {
      rt.load_plan(flat.c_plan());
    } catch (const std::invalid_argument& e) {
      caught = true;
      msg = e.what();
    }
    EXPECT(caught);
    EXPECT(msg.find("pull_ahead 3 is outside [1, 2]") != std::string::npos);
    EXPECT(!rt.has_plan());

    auto flat_ok = flat;
    flat_ok.header.pull_ahead = 2;
    rt.load_plan(flat_ok.c_plan());
    EXPECT(rt.plan_pull_ahead() == 2);
  }
}

// Case M-3 (runtime side): resident contents load through the runtime's accessors, and a size-changing
// re-publish resizes the pin in place, preserving the overlapping contents.
void test_resident_resize_preserves_contents() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();
  auto make_flat = [&](uint64_t bytes, int resident) {
    flyx::plan::FlatResourcePlan f;
    hand_add_object(f, "resident experts", /*kind=*/1, /*key=*/301, bytes, resident, 0, /*max_bytes=*/8 * g);
    hand_step(f, {}, {}, {}, {});
    hand_finish(f, 1);
    return f;
  };

  auto v1 = make_flat(4 * g, 1);
  rt.load_plan(v1.c_plan());
  const int expert = rt.find_object_by_key(301);
  EXPECT(expert >= 0 && rt.is_resident_object(expert));
  EXPECT(rt.resident_bytes_for_object(expert) == 4 * g);
  EXPECT(rt.resident_device_ptr(expert) == rt.objects().get(expert).device_ptr());

  uint32_t* host = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&host), 4 * g, cudaHostAllocDefault));
  for (size_t i = 0; i < (4 * g) / sizeof(uint32_t); ++i) host[i] = 0xA0000000u + uint32_t(i);
  rt.load_resident_contents(expert, reinterpret_cast<const uint8_t*>(host), 4 * g, nullptr);
  CK(cudaStreamSynchronize(nullptr));
  EXPECT(read_device_u32(rt.objects().get(expert).device_ptr()) == 0xA0000000u);
  EXPECT(read_device_u32(rt.objects().get(expert).device_ptr() + 4 * g - 4) ==
         0xA0000000u + uint32_t((4 * g) / 4 - 1));
  EXPECT(throws_type<std::out_of_range>(
      [&] { rt.load_resident_contents(expert, reinterpret_cast<const uint8_t*>(host), 5 * g, nullptr); }));

  auto v2 = make_flat(6 * g, 1);  // grow: delta granules acquired, overlap untouched
  rt.load_plan(v2.c_plan());
  EXPECT(rt.resident_bytes_for_object(expert) == 6 * g);
  EXPECT(rt.objects().get(expert).mapped_bytes == 6 * g);
  EXPECT(read_device_u32(rt.objects().get(expert).device_ptr()) == 0xA0000000u);
  EXPECT(read_device_u32(rt.objects().get(expert).device_ptr() + 4 * g - 4) ==
         0xA0000000u + uint32_t((4 * g) / 4 - 1));

  auto v3 = make_flat(2 * g, 1);  // shrink: tail released, prefix untouched
  rt.load_plan(v3.c_plan());
  EXPECT(rt.resident_bytes_for_object(expert) == 2 * g);
  EXPECT(rt.objects().get(expert).mapped_bytes == 2 * g);
  EXPECT(read_device_u32(rt.objects().get(expert).device_ptr()) == 0xA0000000u);

  auto v4 = make_flat(2 * g, 0);  // no longer resident: pin retired
  rt.load_plan(v4.c_plan());
  EXPECT(!rt.is_resident_object(expert));
  EXPECT(rt.resident_device_ptr(expert) == nullptr);
  EXPECT(rt.objects().get(expert).mapped_bytes == 0);

  CK(cudaFreeHost(host));
}

// Case M-7: pins are acquired before the lists commit, so a pin failure leaves the previous plan live.
void test_pin_failure_leaves_old_plan_live() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();

  flyx::plan::FlatResourcePlan flat_a;
  hand_add_object(flat_a, "experts", /*kind=*/1, /*key=*/401, 4 * g);
  hand_add_object(flat_a, "dense", /*kind=*/0, /*key=*/402, 2 * g);
  hand_step(flat_a, {}, {}, {}, {});
  hand_finish(flat_a, 1);
  flat_a.header.rows = 111;
  rt.load_plan(flat_a.c_plan());
  EXPECT(rt.plan_rows() == 111 && rt.resident_pieces().empty());

  const int expert = rt.find_object_by_key(401);
  rt.objects().map_device(expert, 2 * g);  // whole-prefix mode: the interval pin acquire must refuse

  auto flat_b = flat_a;
  flat_b.objects[0].resident = 1;
  flat_b.header.rows = 222;
  EXPECT(throws_type<std::logic_error>([&] { rt.load_plan(flat_b.c_plan()); }));
  EXPECT(rt.plan_rows() == 111);                    // old plan still live...
  EXPECT(rt.lists().steps.size() == 1);             // ...with its lists...
  EXPECT(rt.resident_pieces().empty());             // ...and no half-taken pin
  EXPECT(rt.objects().get(expert).mapped_bytes == 2 * g);  // the manual whole-prefix map is untouched

  rt.objects().unmap_device(expert);
  rt.load_plan(flat_b.c_plan());
  EXPECT(rt.plan_rows() == 222);
  EXPECT(rt.resident_pieces().size() == 1);
  EXPECT(rt.objects().get(expert).mapped_bytes == 4 * g);
}

// Case M-8: resident collection follows the per-class mask only, separate from pool simulation/prewarm.
void test_mask_gates_resident_collection() {
  {
    PagedRuntime rt(/*device=*/-1, /*active_classes_mask=*/0u, {}, {}, /*register_audit=*/false);
    const size_t g = rt.device_pool().granule();
    flyx::plan::FlatResourcePlan flat;
    hand_add_object(flat, "experts", /*kind=*/1, /*key=*/601, 2 * g, /*resident=*/1);
    hand_step(flat, {}, {}, {}, {});
    hand_finish(flat, 1);
    rt.load_plan(flat.c_plan());
    EXPECT(rt.resident_pieces().empty());  // class not migrated: nothing pinned, nothing simulated
    EXPECT(rt.objects().total_mapped_device_bytes() == 0);
  }
  {
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    const size_t g = rt.device_pool().granule();
    flyx::plan::FlatResourcePlan flat;
    hand_add_object(flat, "experts", /*kind=*/1, /*key=*/602, 2 * g, /*resident=*/1);
    hand_step(flat, {}, {}, {}, {});
    hand_finish(flat, 1);
    rt.load_plan(flat.c_plan());
    EXPECT(rt.resident_pieces().size() == 1 && rt.objects().total_mapped_device_bytes() == 2 * g);

    auto dropped = flat;
    dropped.objects[0].resident = 0;
    dropped.objects[0].keep = FLYX_RES_KEEP_STREAMED;
    rt.set_active_classes_mask(0);
    rt.load_plan(dropped.c_plan());
    EXPECT(rt.resident_pieces().size() == 1);  // inactive class: pin carried, not retired under it
    EXPECT(rt.objects().total_mapped_device_bytes() == 2 * g);

    rt.set_active_classes_mask(kAllObjectClasses);
    rt.load_plan(dropped.c_plan());
    EXPECT(rt.resident_pieces().empty());
    EXPECT(rt.objects().total_mapped_device_bytes() == 0);
  }
}

// Case M-6: an external host buffer's length is required explicitly at add_object and bind time.
void test_external_length_required() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  uint8_t* buf = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&buf), 2 * g, cudaHostAllocDefault));

  ObjectDesc no_len;
  no_len.name = "no_len";
  no_len.va_bytes = 2 * g;
  no_len.bytes = 2 * g;
  no_len.external_host = buf;
  EXPECT(throws_type<std::invalid_argument>([&] { table.add_object(no_len); }));

  ObjectDesc short_copy;
  short_copy.name = "short_copy";
  short_copy.va_bytes = 2 * g;
  short_copy.bytes = 2 * g;
  short_copy.external_host = buf;
  short_copy.external_host_bytes = g;  // buffer shorter than the claimed valid copy
  short_copy.has_host_copy = true;
  EXPECT(throws_type<std::invalid_argument>([&] { table.add_object(short_copy); }));

  ObjectDesc plain;
  plain.name = "plain";
  plain.va_bytes = 2 * g;
  plain.bytes = 2 * g;
  const int id = table.add_object(plain);
  EXPECT(throws_type<std::invalid_argument>([&] { table.bind_external_host(id, buf, false, 0); }));
  EXPECT(table.get(id).external_host == nullptr);  // failed bind left the record unchanged
  table.bind_external_host(id, buf, false, 2 * g);
  EXPECT(table.get(id).external_host == buf && table.get(id).external_host_bytes == 2 * g);
  EXPECT(!table.get(id).host_range_valid(0, g));  // bound without a copy: nothing valid yet
  table.bind_external_host(id, nullptr, false, 0);  // explicit unbind
  EXPECT(table.get(id).external_host == nullptr && table.get(id).external_host_bytes == 0);

  CK(cudaFreeHost(buf));
}

// Pageable tier (executor): pulls of pageable objects wait for their pinned-ring stage (one CPU copy thread),
// H2D from the slot into the streaming arena, and slots recycle across pulls with zero VMM calls.
void test_pageable_stage_pull() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  const size_t bytes = 2 * g;
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.ensure_stream_arena(2 * bytes);

  auto make_pageable = [&](const char* name, uint32_t seed) {
    uint32_t* buf = static_cast<uint32_t*>(std::malloc(bytes));
    EXPECT(buf != nullptr);
    for (size_t i = 0; i < bytes / sizeof(uint32_t); ++i) buf[i] = seed + uint32_t(i);
    ObjectDesc d;
    d.name = name;
    d.kind = ObjectClass::dense_weights;
    d.va_bytes = bytes;
    d.bytes = bytes;
    const int id = table.add_object(d);
    table.bind_external_host(id, reinterpret_cast<uint8_t*>(buf), true, bytes);
    return std::pair<int, uint32_t*>{id, buf};
  };
  auto [a, ha] = make_pageable("pageable_a", 0xA1000000u);
  auto [b, hb] = make_pageable("pageable_b", 0xB2000000u);

  StepLists lists;
  lists.pull_ahead = 1;
  lists.stage_before_first.push_back({a, 0, bytes, 0});
  lists.pull_before_first.push_back({a, 0, bytes, 0, /*arena_offset=*/0});
  StepEntry s0, s1, s2;
  s0.stage.push_back({b, 0, bytes, 0});
  s0.pull_for_next.push_back({b, 0, bytes, 0, /*arena_offset=*/bytes});
  s0.release.push_back({a, 0, bytes, 0, /*arena_offset=*/0});
  s1.stage.push_back({a, 0, bytes, 0});
  s1.pull_for_next.push_back({a, 0, bytes, 0, /*arena_offset=*/0});
  s1.release.push_back({b, 0, bytes, 0, /*arena_offset=*/bytes});
  s2.release.push_back({a, 0, bytes, 0, /*arena_offset=*/0});
  lists.steps = {s0, s1, s2};

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  exec.start_pass(lists, compute);
  exec.begin_step(0);
  EXPECT(read_device_u32(table.current_device_ptr(a)) == 0xA1000000u);
  EXPECT(read_device_u32(table.current_device_ptr(a) + bytes - 4) == 0xA1000000u + uint32_t(bytes / 4 - 1));
  exec.end_step(0);
  exec.begin_step(1);
  EXPECT(read_device_u32(table.current_device_ptr(b)) == 0xB2000000u);
  EXPECT(read_device_u32(table.current_device_ptr(b) + bytes - 4) == 0xB2000000u + uint32_t(bytes / 4 - 1));
  exec.end_step(1);
  exec.begin_step(2);
  EXPECT(read_device_u32(table.current_device_ptr(a)) == 0xA1000000u);
  exec.end_step(2);
  exec.finish_pass();
  EXPECT(exec.stats().stage_ops == 3);
  EXPECT(exec.stats().stage_bytes == 3 * bytes);
  EXPECT(exec.stats().vmm.map_calls == 0 && exec.stats().vmm.unmap_calls == 0 && exec.stats().vmm.access_calls == 0);
  EXPECT(table.stream_arena_live_bytes() == 0 && dev_pool.lent_bytes() == 2 * bytes);

  std::free(ha);
  std::free(hb);
}

// Pageable tier: multi-piece stage_ahead=2 across multiple steps (simulating layer_by_layer with 4 pieces/layer)
// sizes the contiguous pinned staging ring to avoid overwriting still-unpulled pieces and rejects host_read + host_pageable=1.
void test_pageable_multi_piece_stage_ahead2_and_tier_validation() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/true);
  const size_t g = rt.device_pool().granule();
  const size_t piece_bytes = 4096;

  using namespace flyx::interfaces;
  ResourceManifest m;
  std::vector<int> w_ids;
  for (int l = 0; l < 5; ++l) {
    for (int part = 0; part < 4; ++part) {
      ResourceObject o;
      o.name = "L" + std::to_string(l) + "_p" + std::to_string(part);
      o.kind = part == 0 ? ObjectKind::dense_weights : ObjectKind::expert_group;
      o.owner = {OwnerKind::layer, l};
      o.part = part;
      o.bytes = piece_bytes;
      w_ids.push_back(m.add_object(o));
    }
  }
  for (int l = 0; l < 5; ++l) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L" + std::to_string(l);
    st.visit = l;
    st.physical_layer = l;
    for (int part = 0; part < 4; ++part) {
      st.uses.push_back({w_ids[size_t(l * 4 + part)], 0, piece_bytes, Access::read, 0, 0, 0, 0});
    }
    m.steps.push_back(std::move(st));
  }

  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  wp.host_pageable.assign(m.objects.size(), 1);
  wp.pull_ahead = 1;
  wp.stage_ahead = 2;
  const auto wr = flyx::plan::walk(m, wp);
  EXPECT(wr.valid);
  const auto arena_plan = flyx::plan::plan_stream_arena(m, wp, wr);
  EXPECT(arena_plan.valid);
  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.rows = 1;
  req.pass_rows = 1;
  auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp, &arena_plan);
  flat.mutable_c_plan()->phase = 2u;
  rt.load_plan(flat.c_plan());
  flat.mutable_c_plan()->phase = 0u;
  rt.load_plan(flat.c_plan());

  std::vector<uint8_t*> pageable_bufs;
  for (int i = 0; i < int(m.objects.size()); ++i) {
    uint8_t* buf = static_cast<uint8_t*>(std::malloc(piece_bytes));
    EXPECT(buf != nullptr);
    const uint32_t tag = 0x55000000u + uint32_t(i) * 16u;
    for (size_t off = 0; off < piece_bytes; off += 4) {
      const uint32_t val = tag + uint32_t(off / 4);
      std::memcpy(buf + off, &val, 4);
    }
    const int tid = rt.find_object_by_key(m.objects[size_t(i)].key);
    EXPECT(tid >= 0);
    EXPECT(rt.objects().get(tid).host_pageable == true);
    rt.objects().bind_external_host(tid, buf, true, piece_bytes);
    pageable_bufs.push_back(buf);
  }

  CudaStream compute;
  compute.create();
  rt.executor().start_pass(rt.lists(), compute);
  for (int l = 0; l < 5; ++l) {
    rt.executor().begin_step(size_t(l));
    for (int part = 0; part < 4; ++part) {
      const int id = l * 4 + part;
      const int tid = rt.find_object_by_key(m.objects[size_t(id)].key);
      const uint8_t* dptr = rt.objects().current_device_ptr(tid);
      const uint32_t want = 0x55000000u + uint32_t(id) * 16u;
      EXPECT(read_device_u32(dptr) == want);
      EXPECT(read_device_u32(dptr + piece_bytes - 4) == want + uint32_t(piece_bytes / 4 - 1));
    }
    rt.executor().end_step(size_t(l));
  }
  rt.executor().finish_pass();
  EXPECT(compute_stage_ring_bytes(rt.lists()) == 12 * piece_bytes);  // S4: 3 batches * 4 pieces * 4 KiB
  EXPECT(rt.executor().stats().stage_ops == 20);
  EXPECT(rt.executor().stats().stage_bytes == 20 * piece_bytes);
  for (uint8_t* buf : pageable_bufs) std::free(buf);

  // Verify load_plan rejects FLYX_RES_KEEP_HOST_READ with host_tier=FLYX_RES_HOST_PAGEABLE on non-expert objects.
  bool threw_host_read_pageable = false;
  try {
    flat.objects[0].keep = FLYX_RES_KEEP_HOST_READ;
    flat.objects[0].host_tier = FLYX_RES_HOST_PAGEABLE;
    flat.mutable_c_plan()->phase = 1u;
    rt.load_plan(flat.c_plan());
  } catch (const std::invalid_argument&) {
    threw_host_read_pageable = true;
  }
  EXPECT(threw_host_read_pageable);
  (void)g;
}

// S2/S3/S5: (1) issue_pull throws when a pageable piece lacks a matching staged entry (wrong slice or un-staged)
// and finish_pass throws when staged entries are never pulled; (2) BUFFER_ID fails closed on distinct host
// allocations even when adjacent/unregistered; (3) variable-size randomized pieces with wrap gaps run end-to-end.
void test_pageable_guards_and_variable_size_ring() {
  using namespace flyx::interfaces;
  {
    // S2a: pull a pageable object that was NOT staged -> issue_pull throws loudly (refuses direct pageable pull).
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/true);
    const size_t piece_bytes = 4096;
    ResourceManifest m;
    ResourceObject o;
    o.name = "pg_unstaged";
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, 0};
    o.bytes = piece_bytes;
    const int w = m.add_object(o);
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L0";
    st.uses.push_back({w, 0, piece_bytes, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);

    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
    wp.host_pageable.assign(1, 1);
    const auto wr = flyx::plan::walk(m, wp);
    const auto arena_plan = flyx::plan::plan_stream_arena(m, wp, wr);
    ManifestRequest req;
    req.rows = 1;
    req.pass_rows = 1;
    auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp, &arena_plan);
    // Corrupt: drop stage_before_first so pull_before_first pulls pageable directly with no stage entry.
    flat.mutable_c_plan()->stage_before_first = nullptr;
    flat.mutable_c_plan()->n_stage_before_first = 0;
    rt.load_plan(flat.c_plan());
    const int tid = rt.find_object_by_key(m.objects[0].key);
    void* pg_buf = std::malloc(piece_bytes);
    EXPECT(pg_buf != nullptr);
    std::memset(pg_buf, 0x3A, piece_bytes);
    rt.objects().bind_external_host(tid, static_cast<uint8_t*>(pg_buf), true, piece_bytes);

    CudaStream compute;
    compute.create();
    bool threw_unstaged = false;
    try {
      rt.executor().start_pass(rt.lists(), compute);
    } catch (const std::logic_error& e) {
      threw_unstaged = std::string(e.what()).find("refusing direct pull from pageable memory") != std::string::npos;
    }
    EXPECT(threw_unstaged);
    rt.executor().abort_pass();
    std::free(pg_buf);
  }
  {
    // S2b: stage a piece whose slice is never consumed by any pull -> finish_pass throws cleanly.
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/true);
    const size_t piece_bytes = 4096;
    ResourceManifest m;
    ResourceObject o;
    o.name = "pg_orphan_stage";
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, 0};
    o.slices = 2;
    o.bytes = piece_bytes;
    const int w = m.add_object(o);
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L0";
    st.uses.push_back({w, 0, piece_bytes, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);

    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
    wp.host_pageable.assign(1, 0);
    const auto wr = flyx::plan::walk(m, wp);
    const auto arena_plan = flyx::plan::plan_stream_arena(m, wp, wr);
    ManifestRequest req;
    req.rows = 1;
    req.pass_rows = 1;
    auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp, &arena_plan);
    // Inject one extra stage piece on slice 1 while only slice 0 is pulled (pinned object allows non-staged slice 0).
    flyx_res_piece extra{};
    extra.object = 0;
    extra.slice = 1;
    extra.bytes = piece_bytes;
    extra.offset = 0;
    extra.arena_offset = FLYX_RES_NO_ARENA_OFFSET;
    extra.copy_group = -1;
    flat.stage_before_first.push_back(extra);
    flat.mutable_c_plan()->stage_before_first = flat.stage_before_first.data();
    flat.mutable_c_plan()->n_stage_before_first = uint32_t(flat.stage_before_first.size());
    rt.load_plan(flat.c_plan());

    const int tid = rt.find_object_by_key(m.objects[0].key);
    void* pin_buf = nullptr;
    CK(cudaHostAlloc(&pin_buf, piece_bytes, cudaHostAllocDefault));
    std::memset(pin_buf, 0x4B, piece_bytes);
    rt.objects().bind_external_host(tid, static_cast<uint8_t*>(pin_buf), true, piece_bytes);

    CudaStream compute;
    compute.create();
    rt.executor().start_pass(rt.lists(), compute);
    rt.executor().begin_step(0);
    rt.executor().end_step(0);
    bool threw_unconsumed = false;
    try {
      rt.executor().finish_pass();
    } catch (const std::logic_error& e) {
      threw_unconsumed = std::string(e.what()).find("never consumed by a pull") != std::string::npos;
    }
    EXPECT(threw_unconsumed);
    CK(cudaFreeHost(pin_buf));
  }
  {
    // S3: same_host_alloc fails closed when BUFFER_ID cannot be verified or differs across two distinct buffers:
    // even if two separate pinned cudaHostAlloc buffers share copy_group=0, they do not coalesce into 1 op,
    // while two slices inside one cudaHostAlloc buffer DO coalesce.
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/true);
    const size_t half = 4096;
    uint8_t *buf_a = nullptr, *buf_b = nullptr;
    CK(cudaHostAlloc(reinterpret_cast<void**>(&buf_a), half * 2, cudaHostAllocDefault));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&buf_b), half, cudaHostAllocDefault));
    std::memset(buf_a, 0x11, half * 2);
    std::memset(buf_b, 0x22, half);

    ResourceManifest m;
    auto add_w = [&](const char* name, int layer, uint64_t bytes) {
      ResourceObject o;
      o.name = name;
      o.kind = ObjectKind::expert_group;
      o.owner = {OwnerKind::layer, layer};
      o.part = layer;
      o.bytes = bytes;
      return m.add_object(o);
    };
    const int o0 = add_w("w0", 0, half);
    const int o1 = add_w("w1", 1, half);
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L0";
    st.uses.push_back({o0, 0, half, Access::read, 0, 0, 0, 0});
    st.uses.push_back({o1, 0, half, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);
    const auto wp = flyx::plan::floor_plan(m);
    const auto wr = flyx::plan::walk(m, wp);
    const auto arena_plan = flyx::plan::plan_stream_arena(m, wp, wr);
    ManifestRequest req;
    req.rows = 1;
    req.pass_rows = 1;
    auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp, &arena_plan);
    for (auto& p : flat.pull_before_first) p.copy_group = 0;
    rt.load_plan(flat.c_plan());
    const int t0 = rt.find_object_by_key(m.objects[0].key);
    const int t1 = rt.find_object_by_key(m.objects[1].key);

    // Case 1: two halves of single allocation buf_a -> coalesced into 1 H2D op.
    rt.objects().bind_external_host(t0, buf_a, true, half);
    rt.objects().bind_external_host(t1, buf_a + half, true, half);
    CudaStream compute;
    compute.create();
    rt.executor().reset_stats();
    rt.executor().start_pass(rt.lists(), compute);
    rt.executor().begin_step(0);
    rt.executor().end_step(0);
    rt.executor().finish_pass();
    EXPECT(rt.executor().stats().pull_ops == 1 && rt.executor().stats().pull_pieces == 2);

    // Case 2: distinct cudaHostAlloc allocations -> never coalesced (even with same copy_group=0).
    rt.objects().bind_external_host(t1, buf_b, true, half);
    rt.executor().reset_stats();
    rt.executor().start_pass(rt.lists(), compute);
    rt.executor().begin_step(0);
    rt.executor().end_step(0);
    rt.executor().finish_pass();
    EXPECT(rt.executor().stats().pull_ops == 2 && rt.executor().stats().pull_pieces == 2);
    CK(cudaFreeHost(buf_a));
    CK(cudaFreeHost(buf_b));
  }
  {
    // S4/S5: randomized variable-size pageable pieces across 10 steps with wrap gaps + slow GPU overlap.
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/true);
    const size_t sizes[] = {512, 4096, 65536, 1536, 16384, 768};
    ResourceManifest m;
    std::vector<size_t> obj_sizes;
    uint32_t rng = 0x13572468u;
    for (int s = 0; s < 10; ++s) {
      ResourceStep st;
      st.kind = StepKind::layer;
      st.name = "S" + std::to_string(s);
      st.visit = s;
      st.physical_layer = s;
      rng = rng * 1664525u + 1013904223u;
      const int n_pcs = 2 + int((rng >> 16) % 2u);
      for (int p = 0; p < n_pcs; ++p) {
        rng = rng * 1664525u + 1013904223u;
        const size_t sz = sizes[(rng >> 12) % (sizeof(sizes) / sizeof(sizes[0]))];
        ResourceObject o;
        o.name = "S" + std::to_string(s) + "_p" + std::to_string(p);
        o.kind = ObjectKind::dense_weights;
        o.owner = {OwnerKind::layer, s};
        o.part = p;
        o.bytes = sz;
        const int oid = m.add_object(o);
        obj_sizes.push_back(sz);
        st.uses.push_back({oid, 0, sz, Access::read, 0, 0, 0, 0});
      }
      m.steps.push_back(std::move(st));
    }
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
    wp.host_pageable.assign(m.objects.size(), 1);
    wp.pull_ahead = 1;
    wp.stage_ahead = 2;
    const auto wr = flyx::plan::walk(m, wp);
    EXPECT(wr.valid);
    const auto arena_plan = flyx::plan::plan_stream_arena(m, wp, wr);
    EXPECT(arena_plan.valid);
    ManifestRequest req;
    req.rows = 1;
    req.pass_rows = 1;
    const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp, &arena_plan);
    rt.load_plan(flat.c_plan());
    EXPECT(compute_stage_ring_bytes(rt.lists()) == wr.stage_ring_bytes);

    std::vector<uint8_t*> bufs;
    size_t total_staged = 0;
    for (size_t i = 0; i < m.objects.size(); ++i) {
      uint8_t* buf = static_cast<uint8_t*>(std::malloc(obj_sizes[i]));
      EXPECT(buf != nullptr);
      const uint32_t tag = 0x77000000u + uint32_t(i) * 1024u;
      for (size_t off = 0; off < obj_sizes[i]; off += 4) {
        const uint32_t v = tag + uint32_t(off / 4);
        std::memcpy(buf + off, &v, 4);
      }
      const int tid = rt.find_object_by_key(m.objects[i].key);
      rt.objects().bind_external_host(tid, buf, true, obj_sizes[i]);
      bufs.push_back(buf);
      total_staged += obj_sizes[i];
    }

    CudaStream compute;
    compute.create();
    rt.executor().reset_stats();
    rt.executor().start_pass(rt.lists(), compute);
    // Walk's stage_ring_bytes must equal both backend's compute_stage_ring_bytes and the actual
    // allocated StepExecutor::stage_ring_bytes() byte for byte.
    EXPECT(flyx::cuda::paged::compute_stage_ring_bytes(rt.lists()) == wr.stage_ring_bytes);
    size_t next_obj = 0;
    for (int s = 0; s < 10; ++s) {
      rt.executor().begin_step(size_t(s));
      const int n_pcs = int(m.steps[size_t(s)].uses.size());
      for (int p = 0; p < n_pcs; ++p) {
        const size_t i = next_obj++;
        const size_t sz = obj_sizes[i];
        const int tid = rt.find_object_by_key(m.objects[i].key);
        const uint8_t* dptr = rt.objects().current_device_ptr(tid);
        uint32_t first_w = 0, last_w = 0;
        CK(cudaMemcpyAsync(&first_w, dptr, 4, cudaMemcpyDeviceToHost, compute));
        CK(cudaMemcpyAsync(&last_w, dptr + sz - 4, 4, cudaMemcpyDeviceToHost, compute));
        CK(cudaStreamSynchronize(compute));
        const uint32_t tag = 0x77000000u + uint32_t(i) * 1024u;
        EXPECT(first_w == tag && last_w == tag + uint32_t(sz / 4 - 1));
      }
      rt.executor().end_step(size_t(s));
    }
    EXPECT(rt.executor().stage_ring_bytes() == wr.stage_ring_bytes);
    rt.executor().finish_pass();
    EXPECT(rt.executor().stats().stage_bytes == total_staged);
    for (uint8_t* b : bufs) std::free(b);
  }
}

// Every field of two expert matrices, addresses and blocks included.
bool same_expert_mat(const ExpertMat& a, const ExpertMat& b) {
  return a.n_experts == b.n_experts && a.N == b.N && a.w == b.w && a.q == b.q && a.s == b.s && a.rs == b.rs &&
         a.blk.data == b.blk.data && a.blk.scales == b.blk.scales && a.blk.dtype == b.blk.dtype &&
         a.blk.rows == b.blk.rows && a.blk.q8 == b.blk.q8 && a.blk.bf16 == b.blk.bf16 && a.blk.mxfp8 == b.blk.mxfp8 &&
         a.blk.mxfp8_q8 == b.blk.mxfp8_q8 && a.blk.e8 == b.blk.e8;
}

// A described template (paged_group_layout): the opened layer's template's fields without its addresses.
bool described_like(const ExpertMat& d, const ExpertMatPlanes& planes, const ExpertMat& opened) {
  ExpertMat stripped = opened;
  stripped.w = nullptr, stripped.q = nullptr, stripped.s = nullptr, stripped.rs = nullptr;
  stripped.blk.data = nullptr, stripped.blk.scales = nullptr, stripped.blk.e8 = nullptr;
  return same_expert_mat(d, stripped) && planes == ExpertMatPlanes::of(opened);
}

// The group layout made from the description alone (paged_group_layout: no MappedExpertPair, no address) against
// describe_paged_group's on the opened layer: every stride, offset and flag, the templates' fields, and the matrices
// bind_paged_group_mats makes of both at one real object base (a host buffer of the group's bytes), field by field,
// each plane at base + its offset.  The gather flags are the opened layer's priced choice, not layout.
void expect_described_template(const PagedGroupLayout& lo, const PagedExpertLayer& layer, int G) {
  const PagedGroupLayout d = paged_group_layout(layer, G);
  EXPECT(d.described && !lo.described);
  EXPECT(d.separate == lo.separate && d.biased == lo.biased && d.has_rs == lo.has_rs && d.group_bytes == lo.group_bytes);
  EXPECT(d.gu_data_stride == lo.gu_data_stride && d.gu_scales_stride == lo.gu_scales_stride &&
         d.up_data_stride == lo.up_data_stride && d.up_scales_stride == lo.up_scales_stride &&
         d.dn_data_stride == lo.dn_data_stride && d.dn_scales_stride == lo.dn_scales_stride);
  EXPECT(d.gu_data_off == lo.gu_data_off && d.gu_scales_off == lo.gu_scales_off && d.gu_rs_off == lo.gu_rs_off &&
         d.up_data_off == lo.up_data_off && d.up_scales_off == lo.up_scales_off && d.up_rs_off == lo.up_rs_off &&
         d.dn_data_off == lo.dn_data_off && d.dn_scales_off == lo.dn_scales_off && d.dn_rs_off == lo.dn_rs_off);
  EXPECT(described_like(d.gu_template, d.gu_planes, lo.gu_template) &&
         described_like(d.dn_template, d.dn_planes, lo.dn_template));
  if (lo.separate) EXPECT(described_like(d.up_template, d.up_planes, lo.up_template));
  // the opened templates point at the layer's mapped planes; bound, both point into the object alone
  std::vector<uint8_t> object(lo.group_bytes);
  uint8_t* base = object.data();
  PagedExpertGroup a, b;
  lo.bind(a, base, G);
  d.bind(b, base, G);
  EXPECT(same_expert_mat(a.gate_up, b.gate_up) && same_expert_mat(a.down, b.down) && same_expert_mat(a.up, b.up));
  auto at = [&](const ExpertMat& m, const ExpertMatPlanes& p, size_t data_off, size_t scales_off, size_t rs_off) {
    const void* data = m.w ? static_cast<const void*>(m.w) : m.q ? static_cast<const void*>(m.q) : m.blk.data;
    const void* scales = m.s ? static_cast<const void*>(m.s) : static_cast<const void*>(m.blk.scales);
    return ExpertMatPlanes::of(m) == p && data == base + data_off && (!p.scales() || scales == base + scales_off) &&
           (!p.rs || m.rs == reinterpret_cast<const float*>(base + rs_off)) && m.n_experts == G &&
           (!p.blk_data || m.blk.rows == G * m.N) && data_off < lo.group_bytes;
  };
  EXPECT(at(b.gate_up, d.gu_planes, d.gu_data_off, d.gu_scales_off, d.gu_rs_off));
  EXPECT(at(b.down, d.dn_planes, d.dn_data_off, d.dn_scales_off, d.dn_rs_off));
  if (d.separate) EXPECT(at(b.up, d.up_planes, d.up_data_off, d.up_scales_off, d.up_rs_off));
  else EXPECT(same_expert_mat(b.up, ExpertMat{}));
}

// B1 + B2 on a real migrated model opened with open_layout + set_resource_plan (production bind_weights, no from_test):
// (1) Second prefill publish that flips a streamed weight object's tier is caught (throws tier mismatch).
// (2) Floor/decode publish with empty host_pageable (-1) does not overwrite ObjectRecord::host_pageable.
// (3) Step-down of resident experts from VRAM to host_read performs a re-tier move (pageable -> pinned),
//     timed & counted against pinned_weight_bytes, and binds GPU-accessible pointers for decode.
// (4) Re-tier beyond m->opt.pinned_host_mb refuses with needed/room/shortfall and leaves old slab untouched.
// Every mapped MoE layer of an opened model against its description alone (paged_expert_layer, what a packer reads
// before any open): the planes expert_mat mapped, and describe_paged_group's groups of every size up to the layer's (a
// layer's partial last group among them), field by field.  The templates' pointers are the opened layer's own.
void expect_described_groups(const flyx_model_desc& d, flyx_bmodel* m) {
  EXPECT(m->offload && m->offload->maps_experts());
  if (!m->offload) return;
  const ExpertAddressSpace& space = m->offload->mapped_experts();
  int layers = 0;
  for (int b = 0; b < d.n_blocks; ++b) {
    if (d.blocks[b].kind != FLYX_BLOCK_MOE) continue;
    const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(b)]);
    if (!moe || !moe->mapped) continue;
    ++layers;
    const MappedExpertPair& pair = *moe->mapped;
    const PagedExpertLayer layer = paged_expert_layer(d.weights, d.n_weights, d.blocks[b].moe, m->opt.packed_blocks);
    auto planes = [](const MappedExpertPair::Projection& p, const PagedExpertProjection& want) {
      return p.payload == want.shape.payload && p.scales == want.shape.scales &&
             (p.e8 != 0 || p.mat.blk.e8 != nullptr) == want.shape.e8 && (p.mat.rs != nullptr) == want.shape.rs &&
             bool(p.mat.w || p.mat.q || p.mat.blk.data) == want.shape.data &&
             bool(p.mat.s || p.mat.blk.scales) == want.shape.scale_plane && p.mat.n_experts == want.experts &&
             p.mat.N == want.rows && (!p.mat.blk.data || p.mat.blk.dtype == want.dtype);
    };
    EXPECT(layer.separate == pair.separate && layer.biased == pair.biased);
    EXPECT(planes(pair.gate, layer.gate_up) && planes(pair.down, layer.down));
    if (pair.separate) EXPECT(planes(pair.up, layer.up));
    auto group_of = [](const ExpertMat& t, const PagedExpertProjection& want, int G) {
      return t.n_experts == G && t.N == want.rows && (!t.blk.data || t.blk.rows == G * want.rows);
    };
    for (int G = 1; G <= layer.gate_up.experts; ++G) {
      const PagedGroupLayout lo = space.describe_paged_group(pair, G);
      const PagedGroupGeometry g = layer.group(G);
      const PagedGroupOffsets& o = g.offsets;
      EXPECT(lo.separate == g.separate && lo.biased == layer.biased);
      EXPECT(lo.gu_data_stride == g.gu.data && lo.gu_scales_stride == g.gu.scales && lo.up_data_stride == g.up.data &&
             lo.up_scales_stride == g.up.scales && lo.dn_data_stride == g.dn.data &&
             lo.dn_scales_stride == g.dn.scales);
      EXPECT(lo.gu_data_off == o.gu_data && lo.gu_scales_off == o.gu_scales && lo.gu_rs_off == o.gu_rs &&
             lo.up_data_off == o.up_data && lo.up_scales_off == o.up_scales && lo.up_rs_off == o.up_rs &&
             lo.dn_data_off == o.dn_data && lo.dn_scales_off == o.dn_scales && lo.dn_rs_off == o.dn_rs &&
             lo.has_rs == o.has_rs && lo.group_bytes == o.bytes);
      EXPECT(group_of(lo.gu_template, layer.gate_up, G) && group_of(lo.dn_template, layer.down, G) &&
             (!g.separate || group_of(lo.up_template, layer.up, G)));
      expect_described_template(lo, layer, G);
    }
    // paged_group_layout's refusals, before anything is laid: groups of no experts or of more than the layer's, and
    // the planes the packer (expert_into) refuses, bf16 rows and E8M0 exponents
    const int E = layer.gate_up.experts;
    EXPECT(throws_type<std::invalid_argument>([&] { (void)paged_group_layout(layer, 0); }));
    EXPECT(throws_type<std::invalid_argument>([&] { (void)paged_group_layout(layer, E + 1); }));
    PagedExpertLayer bf16_rows = layer;
    bf16_rows.down.layout.format = ExpertLayout::bf16_rows;
    EXPECT(throws_type<std::runtime_error>([&] { (void)paged_group_layout(bf16_rows, E); }));
    PagedExpertLayer e8 = layer;
    e8.gate_up.layout.e8_row = 32;
    EXPECT(throws_type<std::runtime_error>([&] { (void)paged_group_layout(e8, E); }));
  }
  EXPECT(layers > 0);
}

// expert_pack=publish against the legacy load on one MoE model description (its expert weights filled with a pattern
// of their own: no expert's bytes equal another's, gate's not up's): open it both ways, publish the same phase-2 plan of
// expert_group objects in pinned, pageable and session-resident (VRAM, no host copy) tiers, a uniform split with a short
// last group and an uneven one, and compare every group object plane by plane.  The deferred open must have deferred
// (no planes, the descriptions kept) and the migration must have packed (the descriptions dropped, the layer in its
// groups); the packed objects' bytes outside the planes are zero.  A plan without expert_group objects is refused and
// leaves the layer deferred, never running on planes it never loaded.
// ABI 114: the same objects, byte for byte, where the publish is given the core's reads of the file
// (flyx_resource_plan::file_reads, a mock here: MockReads): every expert byte through them with the views' own bytes
// zeroed (a packer that read the mapping instead would pack zeros), each byte once, no range past
// FLYX_FILE_READS_MAX_BYTES; where they decline every range, or fail every wait, the mapping's.  Every ticket begun is
// ended before set_resource_plan returns, none is begun after, and flyx_bmodel::file_reads is null again; a legacy
// open's publish and a refused one begin none.
void expect_deferred_pack_matches_legacy(const flyx_model_desc& base, uint64_t tok_bytes, uint64_t dense_bytes) {
  int moe_b = -1;
  for (int b = 0; b < base.n_blocks; ++b)
    if (base.blocks[b].kind == FLYX_BLOCK_MOE) moe_b = b;
  EXPECT(moe_b >= 0);
  if (moe_b < 0) return;
  const flyx_moe_block& f = base.blocks[moe_b].moe;
  const int E = f.n_experts;
  // The expert weights' own patterned bytes (binary16 scales finite: every byte below 0x40; NVFP4 never 0xFF)
  std::vector<flyx_tensor_view> views(size_t(base.n_weights));
  std::vector<flyx_weight> weights(base.weights, base.weights + base.n_weights);
  std::vector<std::vector<uint8_t>> filled;
  filled.reserve(4);
  for (int w = 0; w < base.n_weights; ++w) {
    views[size_t(w)] = *base.weights[w].t;
    weights[size_t(w)].t = &views[size_t(w)];
    if (w != f.gate_up && w != f.gate && w != f.up && w != f.down) continue;
    std::vector<uint8_t> bytes(size_t(views[size_t(w)].nbytes));
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t(1 + (size_t(w) * 31 + i * 7 + i / 977) % 63);
    filled.push_back(std::move(bytes));
    views[size_t(w)].data = filled.back().data();
  }
  flyx_model_desc d = base;
  d.weights = weights.data();
  const PagedExpertLayer layer = paged_expert_layer(d.weights, d.n_weights, f, /*packed_blocks=*/true);

  // The core's reads (ABI 114) as a mock over the expert weights' bytes: `serve` answers a range from a copy of the
  // pattern (shadow) at its address, `decline` begins none, `fail` begins every range and fails every wait.
  struct MockReads {
    enum Mode { serve, decline, fail };
    Mode mode = serve;
    flyx_file_reads abi{};
    std::vector<std::pair<const uint8_t*, std::vector<uint8_t>>> shadow;  // a view's first byte, its pattern
    std::map<int64_t, std::pair<const uint8_t*, uint64_t>> live;           // begun, not ended
    std::vector<std::pair<uintptr_t, uintptr_t>> served;                   // waited for and answered: first, end
    int64_t next = 1;
    int begun = 0, waits = 0, ended = 0, bad = 0, late = 0;
    bool in_call = false;  // inside the set_resource_plan it was given to
    const uint8_t* copy_of(const uint8_t* p, uint64_t n) const {
      for (const auto& [first, bytes] : shadow)
        if (p >= first && n <= bytes.size() && size_t(p - first) <= bytes.size() - n) return bytes.data() + (p - first);
      return nullptr;
    }
    // The bytes served, each once: the sum of the ranges, which must not overlap.
    uint64_t served_once() const {
      auto spans = served;
      std::sort(spans.begin(), spans.end());
      uint64_t sum = 0;
      for (size_t i = 0; i < spans.size(); ++i) {
        if (i && spans[i].first < spans[i - 1].second) return 0;
        sum += spans[i].second - spans[i].first;
      }
      return sum;
    }
    explicit MockReads(Mode m) : mode(m) {
      abi.ctx = this;
      abi.begin = [](void* c, const void* src, uint64_t bytes) -> int64_t {
        auto& r = *static_cast<MockReads*>(c);
        r.late += !r.in_call;
        if (r.mode == decline) return 0;
        const auto* p = static_cast<const uint8_t*>(src);
        if (!bytes || bytes > FLYX_FILE_READS_MAX_BYTES || !r.copy_of(p, bytes)) {
          ++r.bad;
          return 0;
        }
        ++r.begun;
        r.live[r.next] = {p, bytes};
        return r.next++;
      };
      abi.wait = [](void* c, int64_t t) -> const void* {
        auto& r = *static_cast<MockReads*>(c);
        r.late += !r.in_call;
        ++r.waits;
        const auto it = r.live.find(t);
        if (it == r.live.end()) {
          ++r.bad;
          return nullptr;
        }
        if (r.mode == fail) return nullptr;
        const auto first = reinterpret_cast<uintptr_t>(it->second.first);
        r.served.push_back({first, first + it->second.second});
        return r.copy_of(it->second.first, it->second.second);
      };
      abi.end = [](void* c, int64_t t) {
        auto& r = *static_cast<MockReads*>(c);
        r.late += !r.in_call;
        ++r.ended;
        if (!r.live.erase(t)) ++r.bad;
      };
    }
  };
  uint64_t expert_bytes = 0;  // every expert tensor's, which a served publish takes through the reads once
  for (const auto& bytes : filled) expert_bytes += bytes.size();
  std::vector<flyx_layer_residency> residency(size_t(d.n_blocks), flyx_layer_residency{1, 0});
  residency[size_t(moe_b)].resident_experts = E;

  const flyx_backend_api* api = flyx_backend_get_api();
  struct Opened {
    const flyx_backend_api* api = nullptr;
    flyx_bmodel* m = nullptr;
    ~Opened() {
      if (m) api->close(m);
    }
  };
  auto open = [&](bool publish, Opened& o) {
    flyx_open_options opts{};
    opts.options = publish ? "head_cert=0,expert_pack=publish" : "head_cert=0";
    flyx_open_layout_options lopts{};
    lopts.open = opts;
    lopts.layer_residency = residency.data();
    lopts.n_layer_residency = uint32_t(residency.size());
    o.api = api;
    const int rc = api->open_layout ? api->open_layout(&d, &lopts, &o.m) : -1;
    if (rc != 0 || !o.m)
      std::fprintf(stderr, "deferred pack: open (%s) failed rc=%d err=%s\n", publish ? "publish" : "legacy", rc,
                   api->last_error ? api->last_error() : "(null)");
    EXPECT(rc == 0 && o.m != nullptr);
    if (rc != 0 || !o.m) return false;
    const auto* moe = std::get_if<MoeBlock>(&o.m->blocks[size_t(moe_b)]);
    EXPECT(moe && moe->mapped);
    if (!moe || !moe->mapped) return false;
    const MappedExpertPair& pair = *moe->mapped;
    // The planner must be able to seed the first placement before the deferred weights acquire any storage.
    EXPECT(o.m->offload->mapped_experts().allows_exact_moves());
    flyx_opened_placement opened{};
    EXPECT(api->opened_placement(o.m, &opened) == 0);
    EXPECT(opened.gpu_experts_per_layer == (publish ? 0 : E));
    int32_t committed = -1;
    EXPECT(api->opened_expert_split(o.m, &committed, 1) == (publish ? FLYX_EXPERT_SPLIT_PENDING : 0));
    EXPECT(committed == E);
    const bool planes = pair.gate.mat.w || pair.gate.mat.q || pair.gate.mat.blk.data || pair.down.mat.w ||
                        pair.down.mat.q || pair.down.mat.blk.data;
    if (publish) {
      // deferred for real: no planes, the descriptions kept; anything else would compare the legacy path with itself
      EXPECT(pair.deferred != nullptr && !planes && !o.m->deferred_expert_weights.empty());
      if (!pair.deferred || planes) return false;
    } else {
      EXPECT(pair.deferred == nullptr && planes && o.m->deferred_expert_weights.empty());
    }
    return true;
  };

  enum Tier { pinned, pageable, resident };
  struct Group {
    int count;
    Tier tier;
  };
  using namespace flyx::interfaces;
  struct Plan {
    ResourceManifest man;
    std::vector<int> exp_oids;
    std::vector<uint64_t> exp_bytes;
    flyx::plan::FlatResourcePlan flat;
  };
  // embed pinned, dense and head pageable, the groups at their tiers; a group's object 256 bytes past its planes
  // where `slack` (logical_bytes above the packed bytes: zeros the packer writes too).  single_copy: the resident
  // groups' ownership is single_copy (release_source_on_move), every other object's keep_host.
  auto make_plan = [&](const std::vector<Group>& groups, Plan& pl, bool single_copy = false) {
    auto add = [&](const char* name, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes, int part = 0,
                   int first = 0, int count = 0) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = {owner, index};
      o.bytes = bytes;
      o.part = part;
      o.expert_first = uint32_t(first);
      o.expert_count = uint32_t(count);
      return pl.man.add_object(o);
    };
    const int emb = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0, tok_bytes);
    const int head = add("head", ObjectKind::head_weights, OwnerKind::model, 1, tok_bytes);
    const int dense = add("L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0, dense_bytes);
    static const char* const names[] = {"L0.exp0", "L0.exp1", "L0.exp2", "L0.exp3"};
    int first = 0;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const uint64_t bytes = layer.group(groups[gi].count).offsets.bytes + (gi + 1 == groups.size() ? 256 : 0);
      pl.exp_oids.push_back(add(names[gi], ObjectKind::expert_group, OwnerKind::layer, 0, bytes, int(gi), first,
                                groups[gi].count));
      pl.exp_bytes.push_back(bytes);
      first += groups[gi].count;
    }
    ResourceStep s0, s1, s2;
    s0.kind = StepKind::embed;
    s0.name = "embed";
    s0.uses.push_back({emb, 0, tok_bytes, Access::read, 0, 0, 0, 0});
    s1.kind = StepKind::layer;
    s1.name = "L0";
    s1.visit = 0;
    s1.physical_layer = 0;
    s1.uses.push_back({dense, 0, dense_bytes, Access::read, 0, 0, 0, 0});
    for (size_t gi = 0; gi < groups.size(); ++gi)
      s1.uses.push_back({pl.exp_oids[gi], 0, pl.exp_bytes[gi], Access::read, 0, 0, 0, 0});
    s2.kind = StepKind::head;
    s2.name = "head";
    s2.uses.push_back({head, 0, tok_bytes, Access::read, 0, 0, 0, 0});
    pl.man.steps = {s0, s1, s2};
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(pl.man);
    wp.host_pageable.assign(pl.man.objects.size(), 1);
    wp.host_pageable[size_t(emb)] = 0;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const size_t oid = size_t(pl.exp_oids[gi]);
      wp.host_pageable[oid] = groups[gi].tier == pageable ? 1 : 0;
      if (groups[gi].tier == resident) wp.keep[oid] = flyx::plan::Keep::resident;
    }
    if (single_copy) {
      wp.ownership.assign(pl.man.objects.size(), flyx::plan::OwnershipPolicy::keep_host_for_streaming);
      for (size_t gi = 0; gi < groups.size(); ++gi)
        if (groups[gi].tier == resident) wp.ownership[size_t(pl.exp_oids[gi])] = flyx::plan::OwnershipPolicy::single_copy;
    }
    const auto wr = flyx::plan::walk(pl.man, wp);
    EXPECT(wr.valid);
    const auto arena = flyx::plan::plan_stream_arena(pl.man, wp, wr);
    EXPECT(arena.valid);
    ManifestRequest req{};
    req.phase = ManifestPhase::prefill;
    req.rows = 4;
    req.pass_rows = 4;
    pl.flat = flyx::plan::flatten_resource_plan(pl.man, wr, req, 0, nullptr, &wp, &arena);
    pl.flat.mutable_c_plan()->phase = 2u;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const flyx_res_object& fo = pl.flat.objects[size_t(pl.exp_oids[gi])];
      EXPECT((fo.resident != 0) == (groups[gi].tier == resident));
      EXPECT((fo.release_source_on_move != 0) == (single_copy && groups[gi].tier == resident));
    }
  };

  // Each group object's bytes after the phase-2 publish, read from its host slab or (resident) its device memory.
  // reads: the core's reads given to that publish (ABI 114), a serving one with the views' own bytes zeroed for it.
  // single_copy: the phase-2 plan names the resident groups single_copy.  A deferred open then packs them into the
  // shared phase pool (256-byte slots, granules mapped only under them, no fixed-VA pages, not session-resident); a
  // legacy open, whose layer the open laid out, keeps them session-resident on their fixed VAs as before.
  auto migrate = [&](bool publish, const std::vector<Group>& groups, std::vector<std::vector<uint8_t>>& out,
                     MockReads* reads = nullptr, bool single_copy = false) {
    Opened o;
    if (!open(publish, o)) return false;
    Plan pl;
    make_plan(groups, pl, single_copy);
    // A deferred open's views zeroed under a serving mock (a legacy open's planes may be the mapping itself)
    const bool zeroed = publish && reads && reads->mode == MockReads::serve;
    struct Restore {  // the views' pattern back for the next open, however this one ends
      std::vector<std::vector<uint8_t>>& filled;
      const MockReads* reads;
      ~Restore() {
        if (reads)
          for (size_t i = 0; i < filled.size(); ++i)
            std::memcpy(filled[i].data(), reads->shadow[i].second.data(), filled[i].size());
      }
    } restore{filled, zeroed ? reads : nullptr};
    if (reads) {
      if (zeroed)
        for (auto& bytes : filled) std::memset(bytes.data(), 0, bytes.size());
      pl.flat.mutable_c_plan()->file_reads = &reads->abi;
      reads->in_call = true;
    }
    const int rc = api->set_resource_plan(o.m, pl.flat.c_plan());
    if (reads) {
      reads->in_call = false;
      EXPECT(o.m->file_reads == nullptr);  // the backend keeps no pointer past the call
      EXPECT(reads->live.empty() && reads->begun == reads->ended && reads->bad == 0);
    }
    if (rc != 0)
      std::fprintf(stderr, "deferred pack: %s phase-2 publish failed rc=%d err=%s\n", publish ? "publish" : "legacy",
                   rc, api->last_error ? api->last_error() : "");
    EXPECT(rc == 0);
    if (rc != 0) return false;
    const auto& moe = std::get<MoeBlock>(o.m->blocks[size_t(moe_b)]);
    EXPECT(moe.mapped == nullptr && moe.paged_groups.size() == groups.size());
    EXPECT(o.m->deferred_expert_weights.empty());  // dropped once the migration packed every deferred layer
    const PagedRuntime& prt = *o.m->paged;
    const ObjectTable& ptbl = prt.objects();
    const bool to_pool = publish && single_copy;
    std::vector<std::pair<size_t, size_t>> pool_slots;  // the resident groups' (offset, bytes) when packed in the pool
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const int tid = o.m->paged->find_object_by_key(pl.man.objects[size_t(pl.exp_oids[gi])].key);
      EXPECT(tid >= 0);
      if (tid < 0) return false;
      const auto& rec = o.m->paged->objects().get(tid);
      std::vector<uint8_t> bytes(size_t(pl.exp_bytes[gi]));
      if (groups[gi].tier == resident) {
        const uint8_t* dev = o.m->paged->resident_device_ptr(tid);
        EXPECT(!rec.has_host_backing() && dev != nullptr);
        if (to_pool) {
          EXPECT(!prt.is_session_resident_object(tid) && !prt.is_first_pack_candidate(tid) &&
                 prt.is_first_pack_pool_object(tid) && prt.is_pool_resident_object(tid) && rec.mapped_bytes == 0);
          EXPECT(dev == ptbl.stream_arena_ptr() + rec.resident_pool_offset && rec.resident_pool_offset % 256 == 0 &&
                 rec.resident_pool_bytes >= bytes.size());
          EXPECT(prt.is_runtime_populated(tid, rec.logical_bytes));  // the packer's bytes are the slot's valid ones
          pool_slots.push_back({rec.resident_pool_offset, rec.resident_pool_bytes});
        } else {
          EXPECT(prt.is_session_resident_object(tid) && !prt.is_first_pack_pool_object(tid) &&
                 !prt.is_first_pack_candidate(tid) && !rec.is_pool_resident() && rec.mapped_bytes >= bytes.size());
        }
        if (!dev) return false;
        CK(cudaMemcpy(bytes.data(), dev, bytes.size(), cudaMemcpyDeviceToHost));
      } else {
        EXPECT(!o.m->paged->is_session_resident_object(tid) && rec.host_ptr() != nullptr &&
               rec.host_pageable == (groups[gi].tier == pageable));
        if (!rec.host_ptr()) return false;
        std::memcpy(bytes.data(), rec.host_ptr(), bytes.size());
      }
      out.push_back(std::move(bytes));
    }
    if (to_pool) {
      // Packed 256 bytes apart from the pool's start (nothing else in it at phase 2), only the granules under them
      // mapped, and no fixed-VA page anywhere: a 2 MiB VA per group would map at least one granule each.
      EXPECT(!pool_slots.empty());
      std::sort(pool_slots.begin(), pool_slots.end());
      for (size_t i = 0; i < pool_slots.size(); ++i) {
        const size_t want = i == 0 ? 0 : (pool_slots[i - 1].first + pool_slots[i - 1].second + 255) / 256 * 256;
        EXPECT(pool_slots[i].first == want);
      }
      if (!pool_slots.empty()) {
        const size_t gran = ptbl.granule();
        const size_t end = pool_slots.back().first + pool_slots.back().second;
        EXPECT(ptbl.stream_arena_mapped_bytes() == (end + gran - 1) / gran * gran);
        EXPECT(ptbl.total_mapped_device_bytes() == ptbl.stream_arena_mapped_bytes());
      }
    }
    return true;
  };

  // Every plane of a group: [offset, bytes) of gate|up's, up's (separate) and down's payload, block scales and
  // per-expert scales
  auto planes_of = [&](int count) {
    const PagedGroupGeometry g = layer.group(count);
    const PagedGroupOffsets& o = g.offsets;
    std::vector<std::pair<size_t, size_t>> p;
    auto proj = [&](const PagedProjectionBytes& b, size_t data, size_t scales, size_t rs) {
      p.push_back({data, size_t(count) * b.data});
      if (b.scales) p.push_back({scales, size_t(count) * b.scales});
      if (b.rs) p.push_back({rs, size_t(count) * sizeof(float)});
    };
    proj(g.gu, o.gu_data, o.gu_scales, o.gu_rs);
    if (g.separate) proj(g.up, o.up_data, o.up_scales, o.up_rs);
    proj(g.dn, o.dn_data, o.dn_scales, o.dn_rs);
    return p;
  };

  // A group the phase-2 publish packed straight into VRAM (session-resident, no host copy) is not pinned for good: an
  // executable plan that streams it or reads it from host saves the whole object to that plan's host tier before its
  // device pages go back to the pool (its fixed VA kept), and a later plan making it resident under single_copy brings
  // it back to the same address and drops the host copy again.  `ref` is the packed object the legacy comparison
  // above passed (the legacy load's planes, zeros elsewhere); every copy of the group must hold exactly it.  A
  // keep_host return (release_source_on_move = 0) keeps both copies: core must name single_copy for the returns.
  auto swap_cycle = [&](const std::vector<Group>& groups, const std::vector<uint8_t>& ref) {
    Opened o;
    if (!open(true, o)) return;
    Plan pl;
    make_plan(groups, pl);
    EXPECT(api->set_resource_plan(o.m, pl.flat.c_plan()) == 0);
    const int oid = pl.exp_oids[0];
    const int tid = o.m->paged->find_object_by_key(pl.man.objects[size_t(oid)].key);
    EXPECT(tid >= 0 && groups[0].tier == resident && ref.size() == size_t(pl.exp_bytes[0]));
    if (tid < 0 || groups[0].tier != resident || ref.size() != size_t(pl.exp_bytes[0])) return;
    PagedRuntime& rt = *o.m->paged;
    const ObjectTable& tbl = rt.objects();
    const size_t n = ref.size();
    const uint8_t* const dev0 = rt.resident_device_ptr(tid);
    const size_t host0 = tbl.weight_pinned_host_bytes() + tbl.weight_pageable_host_bytes();
    EXPECT(dev0 != nullptr && rt.is_session_resident_object(tid) && !tbl.get(tid).has_host_backing() &&
           rt.resident_bytes_for_object(tid) >= n);
    if (!dev0) return;
    auto same_as_ref = [&](const uint8_t* bytes, const char* where) {
      const bool same = bytes && std::memcmp(bytes, ref.data(), n) == 0;
      if (!same) std::fprintf(stderr, "session-resident swap: %s bytes differ from the packed group\n", where);
      return same;
    };
    auto device_bytes = [&]() {
      std::vector<uint8_t> b(n);
      CK(cudaMemcpy(b.data(), rt.resident_device_ptr(tid), n, cudaMemcpyDeviceToHost));
      return b;
    };
    EXPECT(same_as_ref(device_bytes().data(), "phase-2 device"));

    // Tiers as the phase-2 plan's (embed pinned, dense and head pageable, the other groups at their own) except the
    // swapped group's; a decode plan keeps everything resident (it may stream nothing).
    using flyx::plan::Keep;
    using flyx::plan::OwnershipPolicy;
    auto publish = [&](ManifestPhase phase, Keep keep0, bool pageable0, OwnershipPolicy own0, const char* what) {
      const size_t n_obj = pl.man.objects.size();
      flyx::plan::WalkPlan wp = flyx::plan::floor_plan(pl.man);
      wp.host_pageable.assign(n_obj, 1);
      for (size_t i = 0; i < n_obj; ++i)
        if (pl.man.objects[i].kind == ObjectKind::embed_weights) wp.host_pageable[i] = 0;
      for (size_t gi = 0; gi < groups.size(); ++gi)
        wp.host_pageable[size_t(pl.exp_oids[gi])] = groups[gi].tier == pageable ? 1 : 0;
      if (phase == ManifestPhase::decode) wp.keep.assign(n_obj, Keep::resident);
      wp.keep[size_t(oid)] = keep0;
      wp.host_pageable[size_t(oid)] = pageable0 ? 1 : 0;
      wp.ownership.assign(n_obj, OwnershipPolicy::keep_host_for_streaming);
      wp.ownership[size_t(oid)] = own0;
      const auto wr = flyx::plan::walk(pl.man, wp);
      EXPECT(wr.valid);
      const auto arena = flyx::plan::plan_stream_arena(pl.man, wp, wr);
      EXPECT(arena.valid);
      ManifestRequest req{};
      req.phase = phase;
      req.rows = phase == ManifestPhase::decode ? 1 : 4;
      req.pass_rows = req.rows;
      if (phase == ManifestPhase::decode) req.round_rows = 1;
      const auto flat = flyx::plan::flatten_resource_plan(pl.man, wr, req, 0, nullptr, &wp, &arena);
      EXPECT(flat.c_plan()->phase == (phase == ManifestPhase::decode ? 1u : 0u));
      EXPECT((flat.objects[size_t(oid)].resident != 0) == (keep0 == Keep::resident));
      EXPECT((flat.objects[size_t(oid)].release_source_on_move != 0) == (own0 == OwnershipPolicy::single_copy));
      const int rc = api->set_resource_plan(o.m, flat.c_plan());
      if (rc != 0)
        std::fprintf(stderr, "session-resident swap: %s publish failed rc=%d err=%s\n", what, rc,
                     api->last_error ? api->last_error() : "");
      EXPECT(rc == 0);
      return rc == 0;
    };
    const auto& moe = std::get<MoeBlock>(o.m->blocks[size_t(moe_b)]);
    auto group_base = [&]() -> const uint8_t* {
      EXPECT(!moe.paged_groups.empty());
      if (moe.paged_groups.empty()) return nullptr;
      const ExpertMat& gu = moe.paged_groups[0].gate_up;
      return gu.blk.data ? static_cast<const uint8_t*>(gu.blk.data)
                         : (gu.q ? gu.q : reinterpret_cast<const uint8_t*>(gu.w));
    };
    // Out: the device pages are back in the pool, the fixed VA stays reserved, the whole object is valid in `tier`.
    auto expect_out = [&](HostTier tier, const char* what) {
      const ObjectRecord& rec = tbl.get(tid);
      EXPECT(!rt.is_resident_object(tid) && rt.resident_bytes_for_object(tid) == 0 && rec.mapped_bytes == 0);
      for (const auto& sp : rt.resident_pieces()) EXPECT(sp.object != tid);
      EXPECT(rec.device_va == reinterpret_cast<uintptr_t>(dev0));
      EXPECT(rec.has_host_backing() && rec.host_tier == tier && rec.host_range_valid(0, n));
      EXPECT(same_as_ref(rec.host_ptr(), what));
      EXPECT(rt.is_session_resident_object(tid));  // the phase-2 mark stays: only its tier moved
      EXPECT(tbl.weight_pinned_host_bytes() + tbl.weight_pageable_host_bytes() > host0);
    };
    // Back: resident at its first address again, the bytes the packer wrote, the binding on the device copy.
    auto expect_back = [&](bool host_kept, const char* what) {
      const ObjectRecord& rec = tbl.get(tid);
      EXPECT(rt.is_resident_object(tid) && rt.resident_bytes_for_object(tid) >= n);
      EXPECT(rt.resident_device_ptr(tid) == dev0 && rec.mapped_bytes >= n);
      EXPECT(same_as_ref(device_bytes().data(), what));
      EXPECT(rec.has_host_backing() == host_kept);
      EXPECT((tbl.weight_pinned_host_bytes() + tbl.weight_pageable_host_bytes() == host0) == !host_kept);
      const uint8_t* base = group_base();
      EXPECT(moe.paged_groups[0].resident && base >= dev0 && base < dev0 + n);
    };

    // 1. Prefill streams it from pageable memory.
    if (!publish(ManifestPhase::prefill, Keep::streamed, true, OwnershipPolicy::keep_host_for_streaming,
                 "prefill streamed"))
      return;
    expect_out(HostTier::pageable, "streamed (pageable host)");
    // 2. Decode makes it resident under single_copy: Step C copies it up once and drops the host copy.
    if (!publish(ManifestPhase::decode, Keep::resident, false, OwnershipPolicy::single_copy, "decode single_copy"))
      return;
    EXPECT(rt.last_load_diag().stepc_bytes == n);
    expect_back(false, "decode resident after streamed");
    // 3. Prefill reads it in place from pinned memory: saved pinned, bound there.
    if (!publish(ManifestPhase::prefill, Keep::host_read, false, OwnershipPolicy::keep_host_for_streaming,
                 "prefill host_read"))
      return;
    expect_out(HostTier::pinned, "host_read (pinned host)");
    {
      const uint8_t* dev_host0 = nullptr;
      CK(cudaMemcpy(&dev_host0, moe.paged_group_hosts_dev, sizeof(const uint8_t*), cudaMemcpyDeviceToHost));
      EXPECT(rt.is_host_read_object(tid) && moe.paged_groups[0].host_read && dev_host0 == tbl.get(tid).host_ptr());
      const uint8_t* base = group_base();
      EXPECT(base >= tbl.get(tid).host_ptr() && base < tbl.get(tid).host_ptr() + n);
    }
    // 4. Counterexample: a keep_host return copies it up but keeps the host copy too (two copies of one group).
    if (!publish(ManifestPhase::decode, Keep::resident, false, OwnershipPolicy::keep_host_for_streaming,
                 "decode keep_host"))
      return;
    expect_back(true, "decode resident keep_host");
    // 5. The same decode under single_copy: nothing copied again (the device copy is known valid), host dropped.
    if (!publish(ManifestPhase::decode, Keep::resident, false, OwnershipPolicy::single_copy, "decode single_copy again"))
      return;
    EXPECT(rt.last_load_diag().stepc_bytes == 0);
    expect_back(false, "decode resident single_copy again");
  };

  // The deferred pack's groups against the legacy load's: every plane the same bytes, zeros outside them, groups and
  // (separate) gate and up told apart.
  auto expect_planes_match = [&](const std::vector<Group>& groups, const std::vector<std::vector<uint8_t>>& packed,
                                 const std::vector<std::vector<uint8_t>>& legacy) {
    for (size_t gi = 0; gi < groups.size(); ++gi) {
      const auto planes = planes_of(groups[gi].count);
      std::vector<uint8_t> in_plane(packed[gi].size(), 0);
      bool holds = false;
      for (const auto& [off, bytes] : planes) {
        EXPECT(off + bytes <= packed[gi].size());
        if (off + bytes > packed[gi].size()) continue;
        // the same bytes the legacy load's planes gave the same group
        const bool same = std::memcmp(packed[gi].data() + off, legacy[gi].data() + off, bytes) == 0;
        if (!same) std::fprintf(stderr, "deferred pack: group %zu plane at %zu (%zu bytes) differs\n", gi, off, bytes);
        EXPECT(same);
        for (size_t i = off; i < off + bytes; ++i) {
          in_plane[i] = 1;
          holds = holds || packed[gi][i] != 0;
        }
      }
      EXPECT(holds);  // a group of zeros on both sides would compare equal and prove nothing
      bool zeros = true;
      for (size_t i = 0; i < packed[gi].size(); ++i) zeros = zeros && (in_plane[i] || packed[gi][i] == 0);
      EXPECT(zeros);  // the packed object is zeroed outside its planes (alignment gaps, logical_bytes slack)
    }
    // A comparison that tells groups apart: the next group's payload is not this one's
    for (size_t gi = 0; gi + 1 < groups.size(); ++gi) {
      const size_t n = std::min(planes_of(groups[gi].count)[0].second, planes_of(groups[gi + 1].count)[0].second);
      EXPECT(std::memcmp(packed[gi].data(), packed[gi + 1].data(), n) != 0);
    }
    if (layer.separate) {  // gate's and up's planes hold different bytes: a swap would show
      const PagedGroupOffsets o = layer.group(groups[0].count).offsets;
      EXPECT(std::memcmp(packed[0].data() + o.gu_data, packed[0].data() + o.up_data,
                         size_t(groups[0].count) * layer.group(1).up.data) != 0);
    }
  };

  // An executable (or phase-4 seed) plan over make_plan's manifest: tiers as the phase-2 plan's except group `oid`'s;
  // a decode plan keeps every object resident (it may stream nothing); every object keep_host but `oid` (own0).
  auto publish_plan = [&](flyx_bmodel* m, const Plan& pl, const std::vector<Group>& groups, ManifestPhase phase,
                          int oid, flyx::plan::Keep keep0, bool pageable0, flyx::plan::OwnershipPolicy own0, bool seed,
                          const char* what) {
    using flyx::plan::Keep;
    using flyx::plan::OwnershipPolicy;
    const size_t n_obj = pl.man.objects.size();
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(pl.man);
    wp.host_pageable.assign(n_obj, 1);
    for (size_t i = 0; i < n_obj; ++i)
      if (pl.man.objects[i].kind == ObjectKind::embed_weights) wp.host_pageable[i] = 0;
    for (size_t gi = 0; gi < groups.size(); ++gi)
      wp.host_pageable[size_t(pl.exp_oids[gi])] = groups[gi].tier == pageable ? 1 : 0;
    if (phase == ManifestPhase::decode) wp.keep.assign(n_obj, Keep::resident);
    wp.keep[size_t(oid)] = keep0;
    wp.host_pageable[size_t(oid)] = pageable0 ? 1 : 0;
    wp.ownership.assign(n_obj, OwnershipPolicy::keep_host_for_streaming);
    wp.ownership[size_t(oid)] = own0;
    const auto wr = flyx::plan::walk(pl.man, wp);
    EXPECT(wr.valid);
    const auto arena = flyx::plan::plan_stream_arena(pl.man, wp, wr);
    EXPECT(arena.valid);
    ManifestRequest req{};
    req.phase = phase;
    req.rows = phase == ManifestPhase::decode ? 1 : 4;
    req.pass_rows = req.rows;
    if (phase == ManifestPhase::decode) req.round_rows = 1;
    const auto flat = flyx::plan::flatten_resource_plan(pl.man, wr, req, 0, nullptr, &wp, &arena);
    EXPECT(flat.c_plan()->phase == (phase == ManifestPhase::decode ? 1u : 0u));
    EXPECT((flat.objects[size_t(oid)].resident != 0) == (keep0 == Keep::resident));
    EXPECT((flat.objects[size_t(oid)].release_source_on_move != 0) == (own0 == OwnershipPolicy::single_copy));
    flyx_resource_plan c = *flat.c_plan();
    if (seed) c.phase = 4u;  // the load-time decode seed (ABI 107): a layout and a prewarm, nothing mapped or moved
    const int rc = api->set_resource_plan(m, &c);
    if (rc != 0)
      std::fprintf(stderr, "first-pack pool: %s publish failed rc=%d err=%s\n", what, rc,
                   api->last_error ? api->last_error() : "");
    EXPECT(rc == 0);
    return rc == 0;
  };

  // Groups 0 and 1 first-packed into the shared phase pool by the phase-2 publish (single_copy: their only copy), then
  // through executable plans.  refs: the packed objects the comparison with the legacy load passed; every copy of a
  // group, in VRAM or on the host, must hold exactly it.
  //   A. phase 4 seeds the decode layout at their slots, and the first decode plan finds them there: same address,
  //      nothing relocated, nothing copied, no host copy made.
  //   B. the first plan a prefill keeping group 0 resident while its phase-2 slot lies inside the prefill's streaming
  //      arena: it moves up within VRAM (D2D, no host copy); group 1, streamed, is written back first.  Then group 0
  //      streamed (written back to pageable), the arena overwritten as a pass would, decode brings it back (from the
  //      host unless its slot past the arena was untouched), a host_read prefill writes it back to pinned memory, and
  //      decode brings it back again.  Never session-resident, never a fixed-VA page.
  auto pool_cycle = [&](const std::vector<Group>& groups, const std::vector<std::vector<uint8_t>>& refs) {
    using flyx::plan::Keep;
    using flyx::plan::OwnershipPolicy;
    EXPECT(groups.size() >= 2 && refs.size() >= 2 && groups[0].tier == resident && groups[1].tier == resident);
    if (groups.size() < 2 || refs.size() < 2 || groups[0].tier != resident || groups[1].tier != resident) return;
    auto device_bytes = [](const uint8_t* p, size_t n) {
      std::vector<uint8_t> b(n, 0);
      if (p) CK(cudaMemcpy(b.data(), p, n, cudaMemcpyDeviceToHost));
      return b;
    };
    struct Run {
      Opened o;
      Plan pl;
      int tid[2] = {-1, -1};
      size_t n[2] = {0, 0};
    };
    auto start = [&](Run& r) {
      if (!open(true, r.o)) return false;
      make_plan(groups, r.pl, /*single_copy=*/true);
      EXPECT(api->set_resource_plan(r.o.m, r.pl.flat.c_plan()) == 0);
      for (int k = 0; k < 2; ++k) {
        r.tid[k] = r.o.m->paged->find_object_by_key(r.pl.man.objects[size_t(r.pl.exp_oids[size_t(k)])].key);
        r.n[k] = size_t(r.pl.exp_bytes[size_t(k)]);
        EXPECT(r.tid[k] >= 0 && refs[size_t(k)].size() == r.n[k]);
        if (r.tid[k] < 0 || refs[size_t(k)].size() != r.n[k]) return false;
        EXPECT(r.o.m->paged->is_first_pack_pool_object(r.tid[k]));
      }
      return true;
    };
    auto host_total = [](const PagedRuntime& rt) {
      return rt.objects().weight_pinned_host_bytes() + rt.objects().weight_pageable_host_bytes();
    };
    auto group_base = [&](Run& r, int k) -> const uint8_t* {
      const auto& moe = std::get<MoeBlock>(r.o.m->blocks[size_t(moe_b)]);
      EXPECT(moe.paged_groups.size() > size_t(k));
      if (moe.paged_groups.size() <= size_t(k)) return nullptr;
      const ExpertMat& gu = moe.paged_groups[size_t(k)].gate_up;
      return gu.blk.data ? static_cast<const uint8_t*>(gu.blk.data)
                         : (gu.q ? gu.q : reinterpret_cast<const uint8_t*>(gu.w));
    };
    // In: a valid slot of the shared pool holding the packed bytes, the binding on it, no fixed VA, not session-resident.
    auto expect_in_pool = [&](Run& r, int k, const char* what) -> const uint8_t* {
      const PagedRuntime& rt = *r.o.m->paged;
      const ObjectTable& tbl = rt.objects();
      const ObjectRecord& rec = tbl.get(r.tid[k]);
      const uint8_t* dev = rt.resident_device_ptr(r.tid[k]);
      EXPECT(rt.is_resident_object(r.tid[k]) && rec.is_pool_resident() && rec.mapped_bytes == 0 &&
             !rt.is_session_resident_object(r.tid[k]));
      EXPECT(dev != nullptr && dev == tbl.stream_arena_ptr() + rec.resident_pool_offset &&
             rec.resident_pool_offset % 256 == 0 && rec.resident_pool_bytes >= r.n[k]);
      EXPECT(rt.is_runtime_populated(r.tid[k], rec.logical_bytes));
      const bool same = device_bytes(dev, r.n[k]) == refs[size_t(k)];
      if (!same) std::fprintf(stderr, "first-pack pool: %s: group %d device bytes differ\n", what, k);
      EXPECT(same);
      const auto& moe = std::get<MoeBlock>(r.o.m->blocks[size_t(moe_b)]);
      const uint8_t* base = group_base(r, k);
      EXPECT(moe.paged_groups.size() > size_t(k) && moe.paged_groups[size_t(k)].resident && dev && base >= dev &&
             base < dev + r.n[k]);
      return dev;
    };
    // Out: no device bytes of its own (slot unbound, no fixed VA), the whole object valid in `tier` on the host.
    auto expect_written_back = [&](Run& r, int k, HostTier tier, const char* what) {
      const PagedRuntime& rt = *r.o.m->paged;
      const ObjectRecord& rec = rt.objects().get(r.tid[k]);
      EXPECT(!rt.is_resident_object(r.tid[k]) && !rec.is_pool_resident() && rec.mapped_bytes == 0 &&
             !rt.is_session_resident_object(r.tid[k]));
      for (const auto& sp : rt.resident_pieces()) EXPECT(sp.object != r.tid[k]);
      EXPECT(rec.has_host_backing() && rec.host_tier == tier && rec.host_range_valid(0, r.n[k]));
      const bool same = rec.host_ptr() && std::memcmp(rec.host_ptr(), refs[size_t(k)].data(), r.n[k]) == 0;
      if (!same) std::fprintf(stderr, "first-pack pool: %s: group %d host bytes differ\n", what, k);
      EXPECT(same);
    };

    {  // A
      Run r;
      if (start(r)) {
        PagedRuntime& rt = *r.o.m->paged;
        const ObjectTable& tbl = rt.objects();
        const uint8_t* dev0[2] = {expect_in_pool(r, 0, "phase 2"), expect_in_pool(r, 1, "phase 2")};
        const size_t host0 = host_total(rt);
        const int oid0 = r.pl.exp_oids[0];
        if (publish_plan(r.o.m, r.pl, groups, ManifestPhase::decode, oid0, Keep::resident, false,
                         OwnershipPolicy::single_copy, /*seed=*/true, "decode seed")) {
          for (int k = 0; k < 2; ++k) EXPECT(rt.decode_pool_ptr(r.tid[k]) == dev0[k]);
        }
        if (publish_plan(r.o.m, r.pl, groups, ManifestPhase::decode, oid0, Keep::resident, false,
                         OwnershipPolicy::single_copy, /*seed=*/false, "first decode")) {
          EXPECT(rt.last_load_diag().stepc_bytes == 0 && rt.last_load_diag().reloc_count == 0 &&
                 rt.last_load_diag().retire_count == 0);
          for (int k = 0; k < 2; ++k) {
            EXPECT(expect_in_pool(r, k, "first decode") == dev0[k]);
            EXPECT(!tbl.get(r.tid[k]).has_host_backing());
          }
          EXPECT(host_total(rt) == host0);  // nothing written back, no host copy made
        }
      }
    }

    {  // B
      Run r;
      if (start(r)) {
        PagedRuntime& rt = *r.o.m->paged;
        const ObjectTable& tbl = rt.objects();
        const int oid0 = r.pl.exp_oids[0];
        const uint8_t* const dev0 = expect_in_pool(r, 0, "phase 2");
        (void)expect_in_pool(r, 1, "phase 2");
        const size_t off0 = tbl.get(r.tid[0]).resident_pool_offset;
        const uint8_t* const va0 = tbl.stream_arena_ptr();
        // B1: resident in the first prefill, its slot in that prefill's arena: moved up in VRAM.
        const uint8_t* dev_b1 = nullptr;
        size_t off_b1 = 0;
        if (!publish_plan(r.o.m, r.pl, groups, ManifestPhase::prefill, oid0, Keep::resident, false,
                          OwnershipPolicy::single_copy, false, "prefill resident"))
          return;
        {
          const size_t arena = rt.shared_pool_prefill_arena_end_bytes();
          const ObjectRecord& rec = tbl.get(r.tid[0]);
          EXPECT(tbl.stream_arena_ptr() == va0);  // phase 2 reserved the VA: the pool grew in place
          EXPECT(arena > off0);                    // its phase-2 slot was in the way: the case is real
          EXPECT(rec.resident_pool_offset >= arena);
          EXPECT(rt.last_load_diag().reloc_count >= 1 && rt.last_load_diag().reloc_bytes >= r.n[0]);
          EXPECT(rt.last_load_diag().stepc_bytes == 0 && !rec.has_host_backing());
          dev_b1 = expect_in_pool(r, 0, "prefill resident (moved)");
          off_b1 = rec.resident_pool_offset;
          EXPECT(dev_b1 != dev0);
          expect_written_back(r, 1, HostTier::pinned, "group 1 streamed by the prefill");
        }
        // B2: streamed from pageable memory: written back, then the pass's arena overwritten.
        if (!publish_plan(r.o.m, r.pl, groups, ManifestPhase::prefill, oid0, Keep::streamed, true,
                          OwnershipPolicy::keep_host_for_streaming, false, "prefill streamed"))
          return;
        expect_written_back(r, 0, HostTier::pageable, "streamed (pageable host)");
        const size_t arena_b2 = rt.shared_pool_prefill_arena_end_bytes();
        EXPECT(arena_b2 > 0 && arena_b2 <= tbl.stream_arena_mapped_bytes());
        CK(cudaMemset(tbl.stream_arena_ptr(), 0xEE, arena_b2));
        CK(cudaDeviceSynchronize());
        // B3: decode single_copy brings it back: copied from the host unless its old slot past the arena was kept.
        if (!publish_plan(r.o.m, r.pl, groups, ManifestPhase::decode, oid0, Keep::resident, false,
                          OwnershipPolicy::single_copy, false, "decode back"))
          return;
        const uint8_t* const dev_b3 = expect_in_pool(r, 0, "decode back");
        const size_t off_b3 = tbl.get(r.tid[0]).resident_pool_offset;
        {
          // Its old slot past the arena may still hold it (nothing copied) unless the runtime let that tail go; a slot
          // the arena covered, or a new one, is always copied from the host.
          const uint64_t sc = rt.last_load_diag().stepc_bytes;
          const bool may_reuse = dev_b3 == dev_b1 && off_b1 >= arena_b2;
          EXPECT(sc == r.n[0] || (may_reuse && sc == 0));
          EXPECT(!tbl.get(r.tid[0]).has_host_backing());
          (void)expect_in_pool(r, 1, "group 1 in decode");
        }
        // B4: read in place from pinned memory by a prefill: written back to pinned, bound there.
        if (!publish_plan(r.o.m, r.pl, groups, ManifestPhase::prefill, oid0, Keep::host_read, false,
                          OwnershipPolicy::keep_host_for_streaming, false, "prefill host_read"))
          return;
        expect_written_back(r, 0, HostTier::pinned, "host_read (pinned host)");
        {
          const auto& moe = std::get<MoeBlock>(r.o.m->blocks[size_t(moe_b)]);
          const uint8_t* dev_host0 = nullptr;
          CK(cudaMemcpy(&dev_host0, moe.paged_group_hosts_dev, sizeof(const uint8_t*), cudaMemcpyDeviceToHost));
          EXPECT(rt.is_host_read_object(r.tid[0]) && moe.paged_groups[0].host_read &&
                 dev_host0 == tbl.get(r.tid[0]).host_ptr());
        }
        const size_t arena_b4 = rt.shared_pool_prefill_arena_end_bytes();
        EXPECT(arena_b4 > 0 && arena_b4 <= tbl.stream_arena_mapped_bytes());
        CK(cudaMemset(tbl.stream_arena_ptr(), 0xEE, arena_b4));
        CK(cudaDeviceSynchronize());
        // B5: and back again under single_copy.
        if (!publish_plan(r.o.m, r.pl, groups, ManifestPhase::decode, oid0, Keep::resident, false,
                          OwnershipPolicy::single_copy, false, "decode back again"))
          return;
        const uint8_t* const dev_b5 = expect_in_pool(r, 0, "decode back again");
        const uint64_t sc5 = rt.last_load_diag().stepc_bytes;
        const bool may_reuse5 = dev_b5 == dev_b3 && off_b3 >= arena_b4;
        EXPECT(sc5 == r.n[0] || (may_reuse5 && sc5 == 0));
        EXPECT(!tbl.get(r.tid[0]).has_host_backing());
        EXPECT(!rt.is_session_resident_object(r.tid[0]) && !rt.is_session_resident_object(r.tid[1]));
      }
    }
  };

  const std::vector<std::vector<Group>> splits = {
      {{E - 1, pinned}, {1, pageable}},                        // uniform with a short last group
      {{1, resident}, {E - 2, pageable}, {1, pinned}},         // uneven, one of each tier
  };
  auto mock = [&](MockReads::Mode mode) {
    auto r = std::make_unique<MockReads>(mode);
    for (const auto& bytes : filled) r->shadow.push_back({bytes.data(), bytes});
    return r;
  };
  std::vector<std::unique_ptr<MockReads>> mocks;  // every one checked for a late call once the models are closed
  for (size_t si = 0; si < splits.size(); ++si) {
    const auto& groups = splits[si];
    std::vector<std::vector<uint8_t>> legacy, packed, served, mapped;
    MockReads* legacy_reads = mocks.emplace_back(mock(MockReads::serve)).get();
    MockReads* serving = mocks.emplace_back(mock(MockReads::serve)).get();
    // the mapping's after the reads: declined on one split, failed on the other
    MockReads* mapping = mocks.emplace_back(mock(si == 0 ? MockReads::decline : MockReads::fail)).get();
    const bool ran = migrate(false, groups, legacy, legacy_reads) && migrate(true, groups, packed) &&
                     migrate(true, groups, served, serving) && migrate(true, groups, mapped, mapping);
    EXPECT(ran && legacy.size() == groups.size() && packed.size() == groups.size());
    if (!ran || legacy.size() != groups.size() || packed.size() != groups.size()) continue;
    // The legacy open laid its experts itself: its publish reads nothing.
    EXPECT(legacy_reads->begun == 0 && legacy_reads->waits == 0);
    // Every expert byte through the reads, each once (the views were zeros), and the same objects as the mapping's.
    EXPECT(serving->begun > 0 && serving->waits == serving->begun && serving->served_once() == expert_bytes);
    EXPECT(served == packed);
    EXPECT(mapped == packed);
    EXPECT(mapping->mode == MockReads::decline ? mapping->begun == 0 : mapping->begun > 0 && mapping->served.empty());
    expect_planes_match(groups, packed, legacy);
    if (groups[0].tier == resident) swap_cycle(groups, packed[0]);
  }

  // First pack into the shared phase pool: two resident groups the phase-2 plan names single_copy.  The legacy open
  // (its layer not deferred) keeps the fixed-VA session residency; the deferred open packs them into the pool, the
  // same bytes the fixed-VA pack writes; then pool_cycle takes them through the executable plans.
  {
    const std::vector<Group> two = {{1, resident}, {1, resident}, {E - 2, pageable}};
    std::vector<std::vector<uint8_t>> legacy_sc, fixed, pooled;
    const bool ran = migrate(false, two, legacy_sc, nullptr, /*single_copy=*/true) && migrate(true, two, fixed) &&
                     migrate(true, two, pooled, nullptr, /*single_copy=*/true);
    EXPECT(ran && legacy_sc.size() == two.size() && fixed.size() == two.size() && pooled.size() == two.size());
    if (ran && legacy_sc.size() == two.size() && fixed.size() == two.size() && pooled.size() == two.size()) {
      EXPECT(pooled == fixed);
      expect_planes_match(two, pooled, legacy_sc);
      pool_cycle(two, pooled);
    }
  }

  // A plan that would leave the deferred layer where it is (no expert_group objects) is refused before it changes
  // anything: the layer stays deferred, its descriptions kept, the reads it was given untouched.
  {
    Opened o;
    MockReads* refused = mocks.emplace_back(mock(MockReads::serve)).get();
    if (open(true, o)) {
      Plan pl;
      make_plan({}, pl);
      pl.flat.mutable_c_plan()->file_reads = &refused->abi;
      refused->in_call = true;
      EXPECT(api->set_resource_plan(o.m, pl.flat.c_plan()) != 0);
      refused->in_call = false;
      EXPECT(o.m->file_reads == nullptr && refused->begun == 0 && refused->live.empty() && refused->bad == 0);
      const char* err = api->last_error ? api->last_error() : "";
      EXPECT(err && std::string(err).find("deferred") != std::string::npos);
      const auto& moe = std::get<MoeBlock>(o.m->blocks[size_t(moe_b)]);
      EXPECT(moe.mapped != nullptr && moe.mapped->deferred != nullptr && !o.m->deferred_expert_weights.empty());
    }
  }
  for (const auto& r : mocks) EXPECT(r->late == 0 && r->live.empty());  // none called once its publish returned
}

void test_real_model_weight_tier_enforcement_and_retier() {
  constexpr int H = 2048, I = 2048, E = 4, V = 16;
  const size_t gu_row = size_t(H) / 64 * 36;
  std::vector<uint8_t> gu_data(size_t(E) * 2 * I * gu_row, 0);
  std::vector<uint8_t> dn_data(size_t(E) * H * (size_t(I) / 64 * 36), 0);
  std::vector<uint16_t> router_data(size_t(E) * H, 0);
  std::vector<uint16_t> tok_data(size_t(V) * H, 0);
  std::vector<float> norm_data(H, 1.f);
  flyx_tensor_view views[] = {
      {"tok", FLYX_DT_BF16, 2, {V, H}, tok_data.data(), tok_data.size() * 2},
      {"norm", FLYX_DT_F32, 1, {H}, norm_data.data(), norm_data.size() * 4},
      {"gate_up", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I, H}, gu_data.data(), gu_data.size()},
      {"down", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn_data.data(), dn_data.size()},
      {"router", FLYX_DT_BF16, 2, {E, H}, router_data.data(), router_data.size() * 2},
  };
  flyx_weight weights[] = {{&views[0]}, {&views[1]}, {&views[2]}, {&views[3]}, {&views[4]}};
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  blocks[1].moe.hidden = H;
  blocks[1].moe.inter = I;
  blocks[1].moe.n_experts = E;
  blocks[1].moe.top_k = 1;
  blocks[1].moe.gating = 1;
  blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
  blocks[1].moe.gate_up = 2;
  blocks[1].moe.down = 3;
  blocks[1].moe.router = 4;
  blocks[1].moe.router_bias = -1;
  blocks[1].moe.gate = blocks[1].moe.up = -1;
  blocks[1].moe.gate_b = blocks[1].moe.up_b = blocks[1].moe.down_b = blocks[1].moe.router_logit_b = -1;
  blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
  blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};
  flyx_model_desc d{};
  d.vocab = V;
  d.hidden = H;
  d.weights = weights;
  d.n_weights = 5;
  d.blocks = blocks;
  d.n_blocks = 3;
  // NVFP4 gate|up and down, a float32 scale an expert: packed from the file at publish as the legacy load lays them
  expect_deferred_pack_matches_legacy(d, std::max<uint64_t>(256ull << 10, tok_data.size() * 2),
                                      std::max<uint64_t>(256ull << 10, router_data.size() * 2 + norm_data.size() * 4));

  const flyx_backend_api* api = flyx_backend_get_api();
  // Layout: embed (dense=1), MoE layer 0 (dense=1, 4 resident experts), head (dense=1).
  const flyx_layer_residency init_layout[3] = {{1, 0}, {1, E}, {1, 0}};
  flyx_open_options opts{};
  opts.options = "head_cert=0";
  flyx_open_layout_options lopts{};
  lopts.open = opts;
  lopts.layer_residency = init_layout;
  lopts.n_layer_residency = 3;

  flyx_bmodel* m = nullptr;
  const int open_rc = api->open_layout ? api->open_layout(&d, &lopts, &m) : -1;
  if (open_rc != 0 || !m) {
    std::fprintf(stderr, "open_layout failed rc=%d err=%s\n", open_rc, api->last_error ? api->last_error() : "(null)");
  }
  EXPECT(open_rc == 0 && m != nullptr);
  struct CloseGuard {
    const flyx_backend_api* api;
    flyx_bmodel* m;
    ~CloseGuard() {
      if (m) api->close(m);
    }
  } guard{api, m};

  // Build matching ResourceManifest over all weight objects for embed + L0 + head.
  using namespace flyx::interfaces;
  ResourceManifest man;
  std::vector<int> expert_oids;
  auto* ring = m->offload ? m->offload->layers() : nullptr;
  EXPECT(ring != nullptr && !ring->weight_layers().empty());

  const uint64_t tok_bytes = std::max<uint64_t>(256ull << 10, tok_data.size() * 2);
  const int emb_oid = [&]() {
    ResourceObject o;
    o.name = "embed";
    o.kind = ObjectKind::embed_weights;
    o.owner = {OwnerKind::model, 0};
    o.bytes = tok_bytes;
    return man.add_object(o);
  }();
  const int head_oid = [&]() {
    ResourceObject o;
    o.name = "head";
    o.kind = ObjectKind::head_weights;
    o.owner = {OwnerKind::model, 1};
    o.bytes = tok_bytes;
    return man.add_object(o);
  }();
  const auto& moe = std::get<MoeBlock>(m->blocks[1]);
  const int moe_dense_oid = [&]() {
    ResourceObject o;
    o.name = "L0.dense";
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, 0};
    o.bytes = std::max<uint64_t>(256ull << 10, router_data.size() * 2 + norm_data.size() * 4);
    return man.add_object(o);
  }();
  EXPECT(moe.mapped != nullptr && m->offload && m->offload->maps_experts());
  expect_described_groups(d, m);  // NVFP4 gate|up and down, a float32 scale an expert
  const size_t exp_slab = m->offload->mapped_experts().describe_paged_group(*moe.mapped, E).group_bytes;
  const int exp_oid = [&]() {
    ResourceObject o;
    o.name = "L0.exp0";
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, 0};
    o.part = 0;
    o.expert_first = 0;
    o.expert_count = uint32_t(E);
    o.bytes = exp_slab;
    return man.add_object(o);
  }();

  ResourceStep s0, s1, s2;
  s0.kind = StepKind::embed;
  s0.name = "embed";
  s0.uses.push_back({emb_oid, 0, tok_bytes, Access::read, 0, 0, 0, 0});
  s1.kind = StepKind::layer;
  s1.name = "L0";
  s1.visit = 0;
  s1.physical_layer = 0;
  s1.uses.push_back({moe_dense_oid, 0, man.objects[size_t(moe_dense_oid)].bytes, Access::read, 0, 0, 0, 0});
  s1.uses.push_back({exp_oid, 0, exp_slab, Access::read, 0, 0, 0, 0});
  s2.kind = StepKind::head;
  s2.name = "head";
  s2.uses.push_back({head_oid, 0, tok_bytes, Access::read, 0, 0, 0, 0});
  man.steps = {s0, s1, s2};

  // Phase 2 + Prefill publish placing embed pinned (read in place on GPU) and L0.dense/L0.exp0/head pageable.
  flyx::plan::WalkPlan wp_pg = flyx::plan::floor_plan(man);
  wp_pg.host_pageable.assign(man.objects.size(), 1);
  wp_pg.host_pageable[size_t(emb_oid)] = 0;
  const auto wr_pg = flyx::plan::walk(man, wp_pg);
  EXPECT(wr_pg.valid);
  const auto arena_pg = flyx::plan::plan_stream_arena(man, wp_pg, wr_pg);
  EXPECT(arena_pg.valid);
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = 4;
  req.pass_rows = 4;
  auto flat_p2 = flyx::plan::flatten_resource_plan(man, wr_pg, req, 0, nullptr, &wp_pg, &arena_pg);
  flat_p2.mutable_c_plan()->phase = 2u;
  uint64_t legacy_before_mig = 0;
  EXPECT(api->legacy_migratable_host_bytes && api->legacy_migratable_host_bytes(m, &legacy_before_mig) == 0 &&
         legacy_before_mig > 0);
  const int p2_rc = api->set_resource_plan(m, flat_p2.c_plan());
  if (p2_rc != 0) {
    std::fprintf(stderr, "flat_p2 failed rc=%d err=%s\n", p2_rc, api->last_error ? api->last_error() : "(null)");
  }
  EXPECT(p2_rc == 0);
  uint64_t legacy_after_mig = 1;
  EXPECT(api->legacy_migratable_host_bytes(m, &legacy_after_mig) == 0 && legacy_after_mig == 0);
  EXPECT(m->paged != nullptr);
  const size_t pinned_before_retier = m->pinned_weight_bytes.load();
  const size_t pageable_before_retier = m->pageable_weight_bytes.load();
  EXPECT(pageable_before_retier >= exp_slab && pinned_before_retier > 0);

  const int exp_tid = m->paged->find_object_by_key(man.objects[size_t(exp_oid)].key);
  EXPECT(exp_tid >= 0 && m->paged->objects().get(exp_tid).host_pageable == true);

  // (1) B1: Publish second prefill plan flipping streamed exp_oid tier pageable -> pinned: must be caught (throws)!
  {
    flyx::plan::WalkPlan wp_flip = wp_pg;
    wp_flip.host_pageable[size_t(exp_oid)] = 0;
    const auto wr_flip = flyx::plan::walk(man, wp_flip);
    const auto arena_flip = flyx::plan::plan_stream_arena(man, wp_flip, wr_flip);
    const auto flat_flip = flyx::plan::flatten_resource_plan(man, wr_flip, req, 0, nullptr, &wp_flip, &arena_flip);
    EXPECT(api->set_resource_plan(m, flat_flip.c_plan()) != 0);
    const char* err = api->last_error ? api->last_error() : "";
    EXPECT(err && std::string(err).find("tier mismatch for streamed") != std::string::npos);
    EXPECT(m->paged->objects().get(exp_tid).host_pageable == true);
  }

  // (2) B2: Floor decode plan (empty host_pageable -> fo.host_tier == FLYX_RES_HOST_UNSPECIFIED) keeps exp_oid resident:
  // ObjectRecord::host_pageable MUST stay true (describing the actual pageable slab, not overwritten).
  ManifestRequest dreq{};
  dreq.phase = ManifestPhase::decode;
  dreq.rows = 1;
  dreq.pass_rows = 1;
  dreq.round_rows = 1;
  {
    flyx::plan::WalkPlan wp_dec_res = flyx::plan::floor_plan(man);
    wp_dec_res.keep.assign(man.objects.size(), flyx::plan::Keep::resident);
    const auto wr_dec = flyx::plan::walk(man, wp_dec_res);
    const auto arena_dec = flyx::plan::plan_stream_arena(man, wp_dec_res, wr_dec);
    const auto flat_dec = flyx::plan::flatten_resource_plan(man, wr_dec, dreq, 0, nullptr, &wp_dec_res, &arena_dec);
    EXPECT(flat_dec.objects[size_t(exp_oid)].host_tier == FLYX_RES_HOST_UNSPECIFIED);
    EXPECT(api->set_resource_plan(m, flat_dec.c_plan()) == 0);
    EXPECT(m->paged->objects().get(exp_tid).host_pageable == true);
  }

  // (4) B2 refusal: before succeeding with a sufficient pinned budget, set pinned_host_mb = 0 and try
  // stepping exp_oid down to host_read -> refuses with pinned budget/shortfall and leaves slab pageable!
  {
    auto& mut_opt = const_cast<BackendOptions&>(m->opt);
    const int saved_mb = mut_opt.pinned_host_mb;
    mut_opt.pinned_host_mb = 0;
    flyx::plan::WalkPlan wp_stepdown = flyx::plan::floor_plan(man);
    wp_stepdown.keep.assign(man.objects.size(), flyx::plan::Keep::resident);
    wp_stepdown.keep[size_t(exp_oid)] = flyx::plan::Keep::host_read;
    const auto wr_sd = flyx::plan::walk(man, wp_stepdown);
    const auto arena_sd = flyx::plan::plan_stream_arena(man, wp_stepdown, wr_sd);
    const auto flat_sd = flyx::plan::flatten_resource_plan(man, wr_sd, dreq, 0, nullptr, &wp_stepdown, &arena_sd);
    EXPECT(api->set_resource_plan(m, flat_sd.c_plan()) != 0);
    const char* err = api->last_error ? api->last_error() : "";
    EXPECT(err && std::string(err).find("pinned budget room") != std::string::npos &&
           std::string(err).find("shortfall") != std::string::npos);
    EXPECT(m->paged->objects().get(exp_tid).host_pageable == true);
    mut_opt.pinned_host_mb = saved_mb;
  }

  // (3) B2 step-down re-tier: restore sufficient pinned budget, step exp_oid down to host_read ->
  // moves slab pageable -> pinned, updates ObjectRecord::host_pageable = false, binds host_read pointer.
  {
    flyx::plan::WalkPlan wp_stepdown = flyx::plan::floor_plan(man);
    wp_stepdown.keep.assign(man.objects.size(), flyx::plan::Keep::resident);
    wp_stepdown.keep[size_t(exp_oid)] = flyx::plan::Keep::host_read;
    const auto wr_sd = flyx::plan::walk(man, wp_stepdown);
    const auto arena_sd = flyx::plan::plan_stream_arena(man, wp_stepdown, wr_sd);
    const auto flat_sd = flyx::plan::flatten_resource_plan(man, wr_sd, dreq, 0, nullptr, &wp_stepdown, &arena_sd);
    EXPECT(api->set_resource_plan(m, flat_sd.c_plan()) == 0);
    EXPECT(m->paged->objects().get(exp_tid).host_pageable == false);
    EXPECT(m->pinned_weight_bytes.load() > pinned_before_retier);
    EXPECT(m->pageable_weight_bytes.load() < pageable_before_retier);
    const auto& blk_moe = std::get<MoeBlock>(m->blocks[1]);
    const auto& pg = blk_moe.paged_groups[0];
    const uint8_t* new_host = m->paged->objects().get(exp_tid).host_ptr();
    const uint8_t* dev_host0 = nullptr;
    CK(cudaMemcpy(&dev_host0, blk_moe.paged_group_hosts_dev, sizeof(const uint8_t*), cudaMemcpyDeviceToHost));
    const uint8_t* gu_ptr =
        pg.gate_up.blk.data ? static_cast<const uint8_t*>(pg.gate_up.blk.data) : pg.gate_up.q;
    EXPECT(pg.host_read == true);
    EXPECT(new_host != nullptr);
    EXPECT(dev_host0 == new_host);
    EXPECT(gu_ptr >= new_host && gu_ptr < new_host + exp_slab);
  }
}

// The tiny MoE model of test_real_model_weight_tier_enforcement_and_retier (embedding, one MoE layer, a head tied to the
// embedding's table), opened with every weight layer movable, and a manifest over its four weight objects: the
// embedding, layer 0's dense weights and experts, the head; steps embed, layer 0, head.
struct TinyTiedModel {
  static constexpr int H = 2048, I = 2048, E = 4, V = 16;
  std::vector<uint8_t> gu_data, dn_data;
  std::vector<uint16_t> router_data, tok_data;
  std::vector<float> norm_data;
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  flyx_block blocks[3]{};
  flyx_model_desc d{};
  const flyx_backend_api* api = nullptr;
  flyx_bmodel* m = nullptr;
  flyx::interfaces::ResourceManifest man;
  int emb_oid = -1, head_oid = -1, dense_oid = -1, exp_oid = -1;
  uint64_t tok_bytes = 0;

  TinyTiedModel() {
    const size_t gu_row = size_t(H) / 64 * 36;
    gu_data.assign(size_t(E) * 2 * I * gu_row, 0);
    dn_data.assign(size_t(E) * H * (size_t(I) / 64 * 36), 0);
    router_data.assign(size_t(E) * H, 0);
    tok_data.resize(size_t(V) * H);
    for (size_t i = 0; i < tok_data.size(); ++i) tok_data[i] = uint16_t(0x3c00u + (i * 37u) % 977u);  // distinct bytes
    norm_data.assign(H, 1.f);
    views = {
        {"tok", FLYX_DT_BF16, 2, {V, H}, tok_data.data(), tok_data.size() * 2},
        {"norm", FLYX_DT_F32, 1, {H}, norm_data.data(), norm_data.size() * 4},
        {"gate_up", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I, H}, gu_data.data(), gu_data.size()},
        {"down", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn_data.data(), dn_data.size()},
        {"router", FLYX_DT_BF16, 2, {E, H}, router_data.data(), router_data.size() * 2},
    };
    for (auto& v : views) weights.push_back({&v});
    blocks[0].kind = FLYX_BLOCK_EMBED;
    blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
    blocks[1].kind = FLYX_BLOCK_MOE;
    blocks[1].moe.hidden = H;
    blocks[1].moe.inter = I;
    blocks[1].moe.n_experts = E;
    blocks[1].moe.top_k = 1;
    blocks[1].moe.gating = 1;
    blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
    blocks[1].moe.gate_up = 2;
    blocks[1].moe.down = 3;
    blocks[1].moe.router = 4;
    blocks[1].moe.router_bias = -1;
    blocks[1].moe.gate = blocks[1].moe.up = -1;
    blocks[1].moe.gate_b = blocks[1].moe.up_b = blocks[1].moe.down_b = blocks[1].moe.router_logit_b = -1;
    blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
    blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
    blocks[2].kind = FLYX_BLOCK_HEAD;
    blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};  // w = weight 0: tied to the embedding's table
    d.vocab = V;
    d.hidden = H;
    d.weights = weights.data();
    d.n_weights = int(weights.size());
    d.blocks = blocks;
    d.n_blocks = 3;

    api = flyx_backend_get_api();
    const flyx_layer_residency init_layout[3] = {{1, 0}, {1, E}, {1, 0}};
    flyx_open_options opts{};
    opts.options = "head_cert=0";
    flyx_open_layout_options lopts{};
    lopts.open = opts;
    lopts.layer_residency = init_layout;
    lopts.n_layer_residency = 3;
    const int rc = api->open_layout ? api->open_layout(&d, &lopts, &m) : -1;
    if (rc != 0 || !m)
      std::fprintf(stderr, "open_layout failed rc=%d err=%s\n", rc, api->last_error ? api->last_error() : "(null)");
    if (rc != 0) m = nullptr;
    if (!m) return;

    using namespace flyx::interfaces;
    tok_bytes = std::max<uint64_t>(256ull << 10, tok_data.size() * 2);
    auto add = [&](const char* name, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = {owner, index};
      o.bytes = bytes;
      return man.add_object(o);
    };
    emb_oid = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0, tok_bytes);
    head_oid = add("head", ObjectKind::head_weights, OwnerKind::model, 1, tok_bytes);
    dense_oid = add("L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0,
                    std::max<uint64_t>(256ull << 10, router_data.size() * 2 + norm_data.size() * 4));
    const auto& moe = std::get<MoeBlock>(m->blocks[1]);
    if (!m->offload || !m->offload->layers() || !moe.mapped) {
      std::fprintf(stderr, "TinyTiedModel: the layer ring or the mapped experts are missing\n");
      api->close(m);
      m = nullptr;
      return;
    }
    const size_t exp_slab = m->offload->mapped_experts().describe_paged_group(*moe.mapped, E).group_bytes;
    {
      ResourceObject o;
      o.name = "L0.exp0";
      o.kind = ObjectKind::expert_group;
      o.owner = {OwnerKind::layer, 0};
      o.part = 0;
      o.expert_first = 0;
      o.expert_count = uint32_t(E);
      o.bytes = exp_slab;
      exp_oid = man.add_object(o);
    }
    ResourceStep s0, s1, s2;
    s0.kind = StepKind::embed;
    s0.name = "embed";
    s0.uses.push_back({emb_oid, 0, tok_bytes, Access::read, 0, 0, 0, 0});
    s1.kind = StepKind::layer;
    s1.name = "L0";
    s1.visit = 0;
    s1.physical_layer = 0;
    s1.uses.push_back({dense_oid, 0, man.objects[size_t(dense_oid)].bytes, Access::read, 0, 0, 0, 0});
    s1.uses.push_back({exp_oid, 0, exp_slab, Access::read, 0, 0, 0, 0});
    s2.kind = StepKind::head;
    s2.name = "head";
    s2.uses.push_back({head_oid, 0, tok_bytes, Access::read, 0, 0, 0, 0});
    man.steps = {s0, s1, s2};
  }
  ~TinyTiedModel() {
    if (m) api->close(m);
  }
  TinyTiedModel(const TinyTiedModel&) = delete;
  TinyTiedModel& operator=(const TinyTiedModel&) = delete;

  // A phase-2 prefill plan: `keep` for every object, the embedding's own keep apart; every host copy pinned.
  int publish(flyx::plan::Keep keep, flyx::plan::Keep embed_keep) {
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(man);
    wp.keep.assign(man.objects.size(), keep);
    wp.keep[size_t(emb_oid)] = embed_keep;
    wp.host_pageable.assign(man.objects.size(), 0);
    const auto wr = flyx::plan::walk(man, wp);
    EXPECT(wr.valid);
    const auto arena = flyx::plan::plan_stream_arena(man, wp, wr);
    EXPECT(arena.valid);
    flyx::interfaces::ManifestRequest req{};
    req.phase = flyx::interfaces::ManifestPhase::prefill;
    req.rows = 4;
    req.pass_rows = 4;
    auto flat = flyx::plan::flatten_resource_plan(man, wr, req, 0, nullptr, &wp, &arena);
    flat.mutable_c_plan()->phase = 2u;
    return api->set_resource_plan(m, flat.c_plan());
  }
  std::string last_error() const { return api->last_error && api->last_error() ? api->last_error() : ""; }
  int tid_of(int oid) const { return m->paged->find_object_by_key(man.objects[size_t(oid)].key); }
};

// The load leaves an embedding a drafter keeps (bind.cpp keep(embed): MTP, DFlash2, ...) out of the layer ring.  Where
// it is in allocations of its own (m->allocs) the embed_weights object takes it as the head object takes a kept head:
// quoted by probe_packed_weight_bytes, copied into the object's host slab, the allocations given back (one copy, not
// two), and every pointer bound to the object -- the EmbedBlock's and a tied head's pointer to the very same matrix
// (WeightLoader's memo hands a kept head the embedding's table), which the head object leaves out.  A step other than
// the embedding's that reads it (the tied head's) finds it readable there or is refused.
void test_kept_embed_object_moves_with_tied_head() {
  TinyTiedModel t;
  EXPECT(t.m != nullptr);
  if (!t.m) return;
  flyx_bmodel* m = t.m;
  auto* ring = m->offload ? m->offload->layers() : nullptr;
  EXPECT(ring != nullptr);
  if (!ring) return;
  auto& e = std::get<EmbedBlock>(m->blocks[0]);
  auto& h = std::get<HeadBlock>(m->blocks[2]);
  EXPECT(e.blk.data == nullptr && h.wb.data == nullptr && !e.has_norm);  // bf16 tables

  // The layout a drafter's keep(embed) and keep(head) leave on the paged path: both out of the ring, the embedding's
  // table in an allocation of its own, the tied head reading it, the head's norm in one of its own.
  constexpr int H = TinyTiedModel::H, V = TinyTiedModel::V;
  const size_t table_bytes = size_t(V) * H * sizeof(uint16_t), norm_bytes = size_t(H) * sizeof(float);
  const bool packing = m->packing;
  m->packing = false;
  bf16* table = m->alloc<bf16>(size_t(V) * H);
  float* head_norm = m->alloc<float>(size_t(H));
  m->packing = packing;
  CK(cudaMemcpy(table, t.tok_data.data(), table_bytes, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(head_norm, t.norm_data.data(), norm_bytes, cudaMemcpyHostToDevice));
  const int kept_blocks[2] = {0, 2};
  ring->release_paged_blocks(m, kept_blocks);
  e.table = table;
  h.w = table;
  h.norm.w = head_norm;
  EXPECT(m->allocs.count(table) == 1 && m->allocs.count(head_norm) == 1);

  // Quoted: the embedding's table in the embed object (one 256-aligned plane at 0), the head object its norm alone.
  {
    std::vector<flyx_res_object> q(2);
    std::memset(q.data(), 0, q.size() * sizeof(flyx_res_object));
    q[0].kind = FLYX_RES_OBJ_EMBED_WEIGHTS;
    q[1].kind = FLYX_RES_OBJ_HEAD_WEIGHTS;
    probe_packed_weight_bytes(m, &q);
    EXPECT(q[0].bytes == table_bytes);
    EXPECT(q[1].bytes == norm_bytes);
  }

  EXPECT(t.publish(flyx::plan::Keep::streamed, flyx::plan::Keep::streamed) == 0);
  if (!m->paged || !has_paged_weights(m)) {
    EXPECT(false);
    return;
  }
  // Moved: the allocations given back, the tied head bound with the embedding, both at the object's address.
  EXPECT(m->allocs.count(table) == 0 && m->allocs.count(head_norm) == 0);
  EXPECT(reinterpret_cast<void*>(e.table) != table && e.table == h.w);
  EXPECT(reinterpret_cast<void*>(h.norm.w) != head_norm);
  const int emb_tid = t.tid_of(t.emb_oid);
  EXPECT(emb_tid >= 0);
  if (emb_tid < 0) return;
  ObjectTable& tbl = m->paged->objects();
  {
    const ObjectRecord& rec = tbl.get(emb_tid);
    EXPECT(rec.has_host_backing() && rec.host_ptr() != nullptr);
    if (rec.host_ptr()) EXPECT(std::memcmp(rec.host_ptr(), t.tok_data.data(), table_bytes) == 0);
    const auto* p = reinterpret_cast<const uint8_t*>(e.table);
    EXPECT(p == rec.host_ptr() || p == rec.fixed_device_ptr() ||
           (rec.mapped_bytes > 0 && p == tbl.current_device_base_ptr(emb_tid)));
  }
  // Quoted after the move from the object itself.
  {
    std::vector<flyx_res_object> q(1);
    std::memset(q.data(), 0, sizeof(flyx_res_object));
    q[0].kind = FLYX_RES_OBJ_EMBED_WEIGHTS;
    probe_packed_weight_bytes(m, &q);
    EXPECT(q[0].bytes == table_bytes);
  }

  // The head step reads the embedding through the tied head: readable in GPU-readable pinned host memory ...
  const bool on_device = is_paged_block_dense_resident(m, 0) || tbl.get(emb_tid).mapped_bytes > 0;
  EXPECT(!on_device);  // the plan streams it
  if (!on_device && tbl.get(emb_tid).is_host_gpu_accessible()) {
    EXPECT(!throws_type<std::logic_error>([&] { rebind_step_weight_pointers(m, FLYX_RES_STEP_HEAD, -1, nullptr); }));
    EXPECT(e.table == h.w && reinterpret_cast<const uint8_t*>(e.table) == tbl.get(emb_tid).host_ptr());
    // ... refused in pageable memory, where the head would read its unmapped fixed VA.
    tbl.retier_host_backing(emb_tid, HostTier::pageable);
    std::string what;
    try {
      rebind_step_weight_pointers(m, FLYX_RES_STEP_HEAD, -1, nullptr);
    } catch (const std::logic_error& err) {
      what = err.what();
    }
    EXPECT(what.find("a head tied to it reads the kept embedding 'embed'") != std::string::npos);
    // A step that does not read it checks nothing: no drafter reads this embedding.
    EXPECT(!throws_type<std::logic_error>(
        [&] { rebind_step_weight_pointers(m, FLYX_RES_STEP_DRAFTER_ROUND, -1, nullptr); }));
    tbl.retier_host_backing(emb_tid, HostTier::pinned);
    EXPECT(!throws_type<std::logic_error>([&] { rebind_step_weight_pointers(m, FLYX_RES_STEP_HEAD, -1, nullptr); }));
    if (tbl.get(emb_tid).host_ptr())
      EXPECT(std::memcmp(tbl.get(emb_tid).host_ptr(), t.tok_data.data(), table_bytes) == 0);
    restore_fixed_weight_pointers(m, nullptr);
    EXPECT(e.table == h.w);
  }
}

// A kept embedding carved from the load's arena (m->carved: freed only when the model closes) cannot move: a copy
// would leave the arena's beside the object's.  It stays where the load put it -- nothing quoted, released or rebound --
// and a plan that pulls it from host memory (it has none) is refused when published, on the first publish before
// anything migrates and on every later one, never at its pass's first stage.  A plan that leaves it alone publishes.
void test_carved_kept_embed_stays_and_refuses_streaming() {
  TinyTiedModel t;
  EXPECT(t.m != nullptr);
  if (!t.m) return;
  flyx_bmodel* m = t.m;
  auto* ring = m->offload ? m->offload->layers() : nullptr;
  EXPECT(ring != nullptr);
  if (!ring) return;
  constexpr int H = TinyTiedModel::H, V = TinyTiedModel::V;
  const size_t table_bytes = size_t(V) * H * sizeof(uint16_t);
  const bool packing = m->packing;
  m->packing = true;
  bf16* table = m->alloc<bf16>(size_t(V) * H);
  m->packing = packing;
  if (!m->carved.count(table)) {
    std::printf("paged_test: no weight arena here (no VMM pieces): carved kept embedding skipped\n");
    return;
  }
  CK(cudaMemcpy(table, t.tok_data.data(), table_bytes, cudaMemcpyHostToDevice));
  auto& e = std::get<EmbedBlock>(m->blocks[0]);
  const int kept_blocks[1] = {0};
  ring->release_paged_blocks(m, kept_blocks);
  e.table = table;

  {
    std::vector<flyx_res_object> q(1);
    std::memset(q.data(), 0, sizeof(flyx_res_object));
    q[0].kind = FLYX_RES_OBJ_EMBED_WEIGHTS;
    probe_packed_weight_bytes(m, &q);
    EXPECT(q[0].bytes == 0);  // the object would hold none of it
  }
  uint64_t legacy0 = 0;
  EXPECT(t.api->legacy_migratable_host_bytes && t.api->legacy_migratable_host_bytes(m, &legacy0) == 0);

  // First publish streams it: refused in the migration's pre-flight, nothing moved.
  EXPECT(t.publish(flyx::plan::Keep::streamed, flyx::plan::Keep::streamed) != 0);
  std::string err = t.last_error();
  EXPECT(err.find("pulls embed_weights 'embed' from host memory") != std::string::npos);
  EXPECT(err.find("keep(embed)") != std::string::npos && err.find("carved") != std::string::npos);
  uint64_t legacy1 = 1;
  EXPECT(t.api->legacy_migratable_host_bytes(m, &legacy1) == 0 && legacy1 == legacy0);
  EXPECT(e.table == table && m->carved.count(table) == 1);

  // Left alone (every object resident): published; the embedding stays, its pointer untouched.
  EXPECT(t.publish(flyx::plan::Keep::resident, flyx::plan::Keep::resident) == 0);
  EXPECT(has_paged_weights(m));
  EXPECT(e.table == table && m->carved.count(table) == 1);
  std::vector<uint16_t> back(size_t(V) * H, 0);
  CK(cudaMemcpy(back.data(), table, table_bytes, cudaMemcpyDeviceToHost));
  EXPECT(std::memcmp(back.data(), t.tok_data.data(), table_bytes) == 0);

  // A later plan that streams it: refused at its bind, the embedding where it was.
  EXPECT(t.publish(flyx::plan::Keep::resident, flyx::plan::Keep::streamed) != 0);
  err = t.last_error();
  EXPECT(err.find("pulls embed_weights 'embed' from host memory") != std::string::npos);
  EXPECT(e.table == table && m->carved.count(table) == 1);
}

// A layer that stores its gate and up apart (Qwen4-35B-A3B's: IQ4_XS gate and up, Q4_K down) migrates into
// expert_group objects of two experts each: every group's object holds gate's, up's and down's planes at the offsets
// paged_group_offsets gives (16-byte aligned planes, 256-byte objects), each the experts' bytes the mapped pages held
// (the up never read as gate|up's second half), and every binding (publish, re-tier) moves the up with its object.
void test_real_model_separate_gate_up_expert_groups() {
  constexpr int H = 2048, I = 512, E = 4, V = 16, G = 2;
  const size_t gate_bytes = size_t(E) * I * (H / 256) * 136;  // IQ4_XS [E, I, H]
  const size_t down_bytes = size_t(E) * H * (I / 256) * 144;  // Q4_K [E, H, I]
  // Finite binary16 scales whatever the bytes: every byte below 0x40 (no exponent of all ones)
  auto pattern = [](size_t n, int seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint8_t(1 + (size_t(seed) * 31 + i * 7 + i / 977) % 63);
    return v;
  };
  std::vector<uint8_t> gate_data = pattern(gate_bytes, 1), up_data = pattern(gate_bytes, 2),
                       dn_data = pattern(down_bytes, 3);
  std::vector<uint16_t> router_data(size_t(E) * H, 0);
  std::vector<uint16_t> tok_data(size_t(V) * H, 0);
  std::vector<float> norm_data(H, 1.f);
  flyx_tensor_view views[] = {
      {"tok", FLYX_DT_BF16, 2, {V, H}, tok_data.data(), tok_data.size() * 2},
      {"norm", FLYX_DT_F32, 1, {H}, norm_data.data(), norm_data.size() * 4},
      {"gate", FLYX_DT_GGML_IQ4_XS, 3, {E, I, H}, gate_data.data(), gate_data.size()},
      {"down", FLYX_DT_GGML_Q4_K, 3, {E, H, I}, dn_data.data(), dn_data.size()},
      {"router", FLYX_DT_BF16, 2, {E, H}, router_data.data(), router_data.size() * 2},
      {"up", FLYX_DT_GGML_IQ4_XS, 3, {E, I, H}, up_data.data(), up_data.size()},
  };
  flyx_weight weights[] = {{&views[0]}, {&views[1]}, {&views[2]}, {&views[3]}, {&views[4]}, {&views[5]}};
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  blocks[1].moe.hidden = H;
  blocks[1].moe.inter = I;
  blocks[1].moe.n_experts = E;
  blocks[1].moe.top_k = 1;
  blocks[1].moe.gating = 1;
  blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
  blocks[1].moe.gate_up = -1;
  blocks[1].moe.separate_gate_up = 1;
  blocks[1].moe.gate = 2;
  blocks[1].moe.up = 5;
  blocks[1].moe.down = 3;
  blocks[1].moe.router = 4;
  blocks[1].moe.router_bias = -1;
  blocks[1].moe.act = FLYX_MOE_SWIGLU;
  blocks[1].moe.gate_b = blocks[1].moe.up_b = blocks[1].moe.down_b = blocks[1].moe.router_logit_b = -1;
  blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
  blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};
  flyx_model_desc d{};
  d.vocab = V;
  d.hidden = H;
  d.weights = weights;
  d.n_weights = 6;
  d.blocks = blocks;
  d.n_blocks = 3;
  // IQ4_XS gate and up apart, Q4_K down: packed from the file at publish as the legacy load lays them
  expect_deferred_pack_matches_legacy(d, std::max<uint64_t>(256ull << 10, tok_data.size() * 2),
                                      std::max<uint64_t>(256ull << 10, router_data.size() * 2 + norm_data.size() * 4));

  const flyx_backend_api* api = flyx_backend_get_api();
  const flyx_layer_residency init_layout[3] = {{1, 0}, {1, E}, {1, 0}};
  flyx_open_options opts{};
  opts.options = "head_cert=0";
  flyx_open_layout_options lopts{};
  lopts.open = opts;
  lopts.layer_residency = init_layout;
  lopts.n_layer_residency = 3;
  flyx_bmodel* m = nullptr;
  const int open_rc = api->open_layout ? api->open_layout(&d, &lopts, &m) : -1;
  if (open_rc != 0 || !m) {
    std::fprintf(stderr, "open_layout failed rc=%d err=%s\n", open_rc, api->last_error ? api->last_error() : "(null)");
  }
  EXPECT(open_rc == 0 && m != nullptr);
  if (open_rc != 0 || !m) return;
  struct CloseGuard {
    const flyx_backend_api* api;
    flyx_bmodel* m;
    ~CloseGuard() {
      if (m) api->close(m);
    }
  } guard{api, m};

  const auto& moe = std::get<MoeBlock>(m->blocks[1]);
  EXPECT(moe.separate_gate_up && moe.mapped != nullptr && moe.mapped->separate && m->offload &&
         m->offload->maps_experts());
  if (!moe.mapped || !moe.mapped->separate) return;
  auto& space = m->offload->mapped_experts();
  using Layout = PagedGroupLayout;
  const Layout lo = space.describe_paged_group(*moe.mapped, G);
  expect_described_groups(d, m);  // IQ4_XS gate and up run apart, Q4_K down

  // The group's planes: gate's, up's, down's in that order, each 16-byte aligned, disjoint, inside a 256-byte object,
  // at paged_group_offsets' offsets of the mapped strides (a gate|up layout of the same strides moves nothing).
  EXPECT(lo.separate && !lo.has_rs && lo.gu_template.N == I && lo.up_template.N == I && lo.dn_template.N == H);
  EXPECT(lo.gu_template.n_experts == G && lo.up_template.n_experts == G && lo.dn_template.n_experts == G);
  EXPECT(lo.gu_data_stride == size_t(I) * (H / 256) * 128 && lo.gu_scales_stride == size_t(I) * (H / 256) * 8);
  EXPECT(lo.up_data_stride == lo.gu_data_stride && lo.up_scales_stride == lo.gu_scales_stride);
  EXPECT(lo.gu_data_stride + lo.gu_scales_stride + lo.up_data_stride + lo.up_scales_stride + lo.dn_data_stride +
             lo.dn_scales_stride == moe.mapped->gate.payload / E + moe.mapped->gate.scales / E +
                                        moe.mapped->up.payload / E + moe.mapped->up.scales / E +
                                        moe.mapped->down.payload / E + moe.mapped->down.scales / E);
  const PagedProjectionBytes gu_b{lo.gu_data_stride, lo.gu_scales_stride, false};
  const PagedProjectionBytes up_b{lo.up_data_stride, lo.up_scales_stride, false};
  const PagedProjectionBytes dn_b{lo.dn_data_stride, lo.dn_scales_stride, false};
  const PagedGroupOffsets want = paged_group_offsets(G, gu_b, &up_b, dn_b);
  EXPECT(lo.gu_data_off == want.gu_data && lo.gu_scales_off == want.gu_scales && lo.up_data_off == want.up_data &&
         lo.up_scales_off == want.up_scales && lo.dn_data_off == want.dn_data &&
         lo.dn_scales_off == want.dn_scales && lo.group_bytes == want.bytes);
  const PagedGroupOffsets packed = paged_group_offsets(G, gu_b, nullptr, dn_b);
  EXPECT(packed.gu_scales == lo.gu_scales_off && packed.up_data == 0 && packed.dn_data < lo.dn_data_off);
  struct PlaneRange {
    size_t off, stride;
  };
  const PlaneRange ranges[] = {{lo.gu_data_off, lo.gu_data_stride}, {lo.gu_scales_off, lo.gu_scales_stride},
                               {lo.up_data_off, lo.up_data_stride}, {lo.up_scales_off, lo.up_scales_stride},
                               {lo.dn_data_off, lo.dn_data_stride}, {lo.dn_scales_off, lo.dn_scales_stride}};
  for (size_t i = 0; i < 6; ++i) {
    EXPECT(ranges[i].off % 16 == 0 && ranges[i].stride > 0);
    if (i) EXPECT(ranges[i].off >= ranges[i - 1].off + G * ranges[i - 1].stride);
  }
  EXPECT(lo.group_bytes % 256 == 0 && lo.group_bytes >= ranges[5].off + G * ranges[5].stride);
  // Qwen4-35B-A3B's experts (H 2048, I 512; IQ4_XS gate and up, Q4_K down): 1,720,320 bytes an expert, no padding
  EXPECT(lo.group_bytes == size_t(G) * 1720320);

  // The mapped planes' bytes before migration (every expert resident, slots in logical order)
  auto read_plane = [](const void* src, size_t bytes) {
    std::vector<uint8_t> out(bytes);
    CK(cudaMemcpy(out.data(), src, bytes, cudaMemcpyDefault));
    return out;
  };
  const auto& pair = *moe.mapped;
  const std::vector<uint8_t> want_planes[6] = {
      read_plane(pair.gate.mat.blk.data, pair.gate.payload), read_plane(pair.gate.mat.blk.scales, pair.gate.scales),
      read_plane(pair.up.mat.blk.data, pair.up.payload),     read_plane(pair.up.mat.blk.scales, pair.up.scales),
      read_plane(pair.down.mat.blk.data, pair.down.payload), read_plane(pair.down.mat.blk.scales, pair.down.scales)};
  EXPECT(want_planes[0] != want_planes[2]);  // gate and up hold different bytes: a swap would show

  using namespace flyx::interfaces;
  ResourceManifest man;
  const uint64_t tok_bytes = std::max<uint64_t>(256ull << 10, tok_data.size() * 2);
  auto add = [&](const char* name, ObjectKind kind, OwnerKind owner, int index, uint64_t bytes, int part = 0,
                 int first = 0, int count = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {owner, index};
    o.bytes = bytes;
    o.part = part;
    o.expert_first = uint32_t(first);
    o.expert_count = uint32_t(count);
    return man.add_object(o);
  };
  const int emb_oid = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0, tok_bytes);
  const int head_oid = add("head", ObjectKind::head_weights, OwnerKind::model, 1, tok_bytes);
  const int dense_oid = add("L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0,
                            std::max<uint64_t>(256ull << 10, router_data.size() * 2 + norm_data.size() * 4));
  const int exp_oid[2] = {add("L0.exp0", ObjectKind::expert_group, OwnerKind::layer, 0, lo.group_bytes, 0, 0, G),
                          add("L0.exp1", ObjectKind::expert_group, OwnerKind::layer, 0, lo.group_bytes, 1, G, G)};
  ResourceStep s0, s1, s2;
  s0.kind = StepKind::embed;
  s0.name = "embed";
  s0.uses.push_back({emb_oid, 0, tok_bytes, Access::read, 0, 0, 0, 0});
  s1.kind = StepKind::layer;
  s1.name = "L0";
  s1.visit = 0;
  s1.physical_layer = 0;
  s1.uses.push_back({dense_oid, 0, man.objects[size_t(dense_oid)].bytes, Access::read, 0, 0, 0, 0});
  for (int oid : exp_oid) s1.uses.push_back({oid, 0, lo.group_bytes, Access::read, 0, 0, 0, 0});
  s2.kind = StepKind::head;
  s2.name = "head";
  s2.uses.push_back({head_oid, 0, tok_bytes, Access::read, 0, 0, 0, 0});
  man.steps = {s0, s1, s2};

  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(man);
  wp.host_pageable.assign(man.objects.size(), 1);
  wp.host_pageable[size_t(emb_oid)] = 0;
  const auto wr = flyx::plan::walk(man, wp);
  EXPECT(wr.valid);
  const auto arena = flyx::plan::plan_stream_arena(man, wp, wr);
  EXPECT(arena.valid);
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = 4;
  req.pass_rows = 4;
  auto flat = flyx::plan::flatten_resource_plan(man, wr, req, 0, nullptr, &wp, &arena);
  flat.mutable_c_plan()->phase = 2u;
  const int rc = api->set_resource_plan(m, flat.c_plan());
  if (rc != 0) std::fprintf(stderr, "separate flat failed rc=%d err=%s\n", rc, api->last_error ? api->last_error() : "");
  EXPECT(rc == 0);
  uint64_t legacy_after = 1;
  EXPECT(api->legacy_migratable_host_bytes(m, &legacy_after) == 0 && legacy_after == 0);

  // Migrated: the separate layer runs from its groups (no MappedExpertPair), each group's planes bound at its object's
  // offsets, the whole-layer up of every expert from group 0's.
  EXPECT(moe.mapped == nullptr && moe.paged_groups.size() == 2 && moe.paged_group_experts == G);
  EXPECT(moe.paged_up_data_off == lo.up_data_off && moe.paged_up_scales_off == lo.up_scales_off &&
         moe.paged_up_data_stride == lo.up_data_stride && moe.paged_gu_data_off == lo.gu_data_off &&
         moe.paged_dn_data_off == lo.dn_data_off && !moe.paged_hybrid_ready && !moe.paged_gather_r1);
  if (moe.paged_groups.size() != 2) return;
  EXPECT(moe.up.n_experts == E && moe.up.blk.data == moe.paged_groups[0].up.blk.data);
  int tids[2] = {};
  for (int gi = 0; gi < 2; ++gi) {
    const auto& pg = moe.paged_groups[size_t(gi)];
    const uint8_t* base = pg.gate_up.blk.data - lo.gu_data_off;
    EXPECT(pg.first_expert == gi * G && pg.count == G && pg.up.n_experts == G && pg.up.N == I);
    EXPECT(pg.up.blk.data == base + lo.up_data_off);
    EXPECT(reinterpret_cast<const uint8_t*>(pg.up.blk.scales) == base + lo.up_scales_off);
    EXPECT(reinterpret_cast<const uint8_t*>(pg.gate_up.blk.scales) == base + lo.gu_scales_off);
    EXPECT(pg.down.blk.data == base + lo.dn_data_off);
    EXPECT(reinterpret_cast<const uint8_t*>(pg.down.blk.scales) == base + lo.dn_scales_off);
    // The object's bytes: each plane the mapped plane's experts [first, first + G), the up's from the up's pages
    tids[gi] = m->paged->find_object_by_key(man.objects[size_t(exp_oid[gi])].key);
    EXPECT(tids[gi] >= 0);
    if (tids[gi] < 0) continue;
    const uint8_t* host = m->paged->objects().get(tids[gi]).host_ptr();
    EXPECT(host != nullptr);
    if (!host) continue;
    for (size_t i = 0; i < 6; ++i) {
      const size_t bytes = size_t(G) * ranges[i].stride;
      EXPECT(std::memcmp(host + ranges[i].off, want_planes[i].data() + size_t(gi) * bytes, bytes) == 0);
    }
  }

  // Re-tier group 1 down to host_read: its object moves pageable -> pinned, and its up follows it there.
  ManifestRequest dreq{};
  dreq.phase = ManifestPhase::decode;
  dreq.rows = 1;
  dreq.pass_rows = 1;
  dreq.round_rows = 1;
  flyx::plan::WalkPlan wp_sd = flyx::plan::floor_plan(man);
  wp_sd.keep.assign(man.objects.size(), flyx::plan::Keep::resident);
  wp_sd.keep[size_t(exp_oid[1])] = flyx::plan::Keep::host_read;
  const auto wr_sd = flyx::plan::walk(man, wp_sd);
  const auto arena_sd = flyx::plan::plan_stream_arena(man, wp_sd, wr_sd);
  const auto flat_sd = flyx::plan::flatten_resource_plan(man, wr_sd, dreq, 0, nullptr, &wp_sd, &arena_sd);
  EXPECT(api->set_resource_plan(m, flat_sd.c_plan()) == 0);
  if (tids[1] < 0) return;
  const auto& pg1 = std::get<MoeBlock>(m->blocks[1]).paged_groups[1];
  const uint8_t* new_host = m->paged->objects().get(tids[1]).host_ptr();
  EXPECT(pg1.host_read && new_host != nullptr);
  EXPECT(pg1.gate_up.blk.data == new_host + lo.gu_data_off && pg1.up.blk.data == new_host + lo.up_data_off &&
         pg1.down.blk.data == new_host + lo.dn_data_off);
  if (new_host)
    EXPECT(std::memcmp(new_host + lo.up_data_off, want_planes[2].data() + size_t(G) * lo.up_data_stride,
                       size_t(G) * lo.up_data_stride) == 0);
}

// Multi-piece pageable staging ring: when one step stages many pageable pieces (e.g. dense + 16 expert
// groups) with stage_ahead=2 and pull_ahead=1, every staged piece must survive in the circular pinned
// staging buffer until its pull consumes it (never overwritten by sibling pieces in the same step),
// consecutive pieces coalesce into fewer H2D copies, and streamed VMM calls stay zero.
void test_stream_arena_multipiece_pageable_stage_ring() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  const size_t piece_bytes = 256 * 1024;  // 256 KiB per piece; 6 pieces = 1.5 MiB < 1 granule
  constexpr int kPiecesPerStep = 6;
  constexpr int kSteps = 3;
  const size_t step_bytes = size_t(kPiecesPerStep) * piece_bytes;
  const size_t arena_bytes = ((2 * step_bytes + g - 1) / g) * g;
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.ensure_stream_arena(arena_bytes);

  // Create 2*kPiecesPerStep distinct pageable objects (group A used at steps 0 & 2, group B at step 1).
  std::vector<int> ids;
  std::vector<uint32_t*> bufs;
  std::vector<uint32_t> seeds;
  for (int i = 0; i < 2 * kPiecesPerStep; ++i) {
    uint32_t* buf = static_cast<uint32_t*>(std::malloc(piece_bytes));
    EXPECT(buf != nullptr);
    const uint32_t seed = 0x51000000u + (uint32_t(i) << 16);
    for (size_t w = 0; w < piece_bytes / sizeof(uint32_t); ++w) buf[w] = seed + uint32_t(w);
    ObjectDesc d;
    d.name = "mp_" + std::to_string(i);
    d.kind = ObjectClass::expert_group;
    d.va_bytes = piece_bytes;
    d.bytes = piece_bytes;
    d.host_pageable = true;
    const int id = table.add_object(d);
    table.bind_external_host(id, reinterpret_cast<uint8_t*>(buf), true, piece_bytes);
    ids.push_back(id);
    bufs.push_back(buf);
    seeds.push_back(seed);
  }

  StepLists lists;
  lists.pull_ahead = 1;
  lists.stage_ahead = 2;
  // Step 0 uses group A (ids[0..5]) at arena offset 0; step 1 uses group B (ids[6..11]) at step_bytes;
  // step 2 reuses group A at arena offset 0 after step 0 releases it.
  for (int k = 0; k < kPiecesPerStep; ++k) {
    lists.stage_before_first.push_back({ids[k], 0, piece_bytes, 0});
    lists.pull_before_first.push_back({ids[k], 0, piece_bytes, 0, size_t(k) * piece_bytes, /*copy_group=*/0});
  }
  StepEntry s0, s1, s2;
  // With stage_ahead=2: before_first stages step 0 & step 1, s0 stages step 2.
  for (int k = 0; k < kPiecesPerStep; ++k) {
    lists.stage_before_first.push_back({ids[kPiecesPerStep + k], 0, piece_bytes, 0});
    s0.stage.push_back({ids[k], 0, piece_bytes, 0});
    s0.pull_for_next.push_back(
        {ids[kPiecesPerStep + k], 0, piece_bytes, 0, step_bytes + size_t(k) * piece_bytes, /*copy_group=*/1});
    s0.release.push_back({ids[k], 0, piece_bytes, 0, size_t(k) * piece_bytes});
    s1.pull_for_next.push_back({ids[k], 0, piece_bytes, 0, size_t(k) * piece_bytes, /*copy_group=*/2});
    s1.release.push_back({ids[kPiecesPerStep + k], 0, piece_bytes, 0, step_bytes + size_t(k) * piece_bytes});
    s2.release.push_back({ids[k], 0, piece_bytes, 0, size_t(k) * piece_bytes});
  }
  lists.steps = {s0, s1, s2};

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  exec.start_pass(lists, compute);

  auto check_group = [&](int base_idx) {
    for (int k = 0; k < kPiecesPerStep; ++k) {
      const int idx = base_idx + k;
      const uint8_t* ptr = table.current_device_ptr(ids[idx]);
      EXPECT(ptr != nullptr);
      EXPECT(read_device_u32(ptr) == seeds[idx]);
      EXPECT(read_device_u32(ptr + piece_bytes - 4) == seeds[idx] + uint32_t(piece_bytes / 4 - 1));
    }
  };

  exec.begin_step(0);
  check_group(0);
  exec.end_step(0);

  exec.begin_step(1);
  check_group(kPiecesPerStep);
  exec.end_step(1);

  exec.begin_step(2);
  check_group(0);
  exec.end_step(2);

  exec.finish_pass();
  EXPECT(exec.stats().stage_ops == size_t(kSteps * kPiecesPerStep));
  EXPECT(exec.stats().stage_bytes == size_t(kSteps) * step_bytes);
  // Consecutive pieces in the circular staging buffer coalesce into 1-2 H2D copies per step (at most 1 wrap).
  EXPECT(exec.stats().pull_ops <= size_t(kSteps * 2));
  EXPECT(exec.stats().vmm.map_calls == 0 && exec.stats().vmm.unmap_calls == 0 && exec.stats().vmm.access_calls == 0);
  EXPECT(table.stream_arena_live_bytes() == 0);

  for (uint32_t* p : bufs) std::free(p);
}

// Streaming arena Case A1: mapped once at load_plan, never unmapped during a pass, grows only at a larger publish,
// and emits 0 streamed map/unmap/set-access calls across a multi-step looped pass.
void test_stream_arena_zero_vmm_and_grow_at_publish() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/true);
  const size_t g = rt.device_pool().granule();

  using namespace flyx::interfaces;
  auto build_plan = [&](size_t obj_bytes) {
    ResourceManifest m;
    auto add = [&](const char* name, int layer) {
      ResourceObject o;
      o.name = name;
      o.kind = ObjectKind::dense_weights;
      o.owner = {OwnerKind::layer, layer};
      o.bytes = obj_bytes;
      return m.add_object(o);
    };
    const int w0 = add("L0", 0);
    const int w1 = add("L1", 1);
    for (int p = 0; p < 2; ++p) {  // 2 passes over L0, L1 (looped)
      ResourceStep s0, s1;
      s0.name = "p" + std::to_string(p) + "_L0";
      s0.visit = p * 2;
      s0.physical_layer = 0;
      s0.uses.push_back({w0, 0, obj_bytes, Access::read, 0, 0, 0, 0});
      s1.name = "p" + std::to_string(p) + "_L1";
      s1.visit = p * 2 + 1;
      s1.physical_layer = 1;
      s1.uses.push_back({w1, 0, obj_bytes, Access::read, 0, 0, 0, 0});
      m.steps.push_back(std::move(s0));
      m.steps.push_back(std::move(s1));
    }
    const auto wp = flyx::plan::floor_plan(m);
    const auto wr = flyx::plan::walk(m, wp);
    EXPECT(wr.valid);
    ManifestRequest req;
    req.rows = 8;
    req.pass_rows = 8;
    std::unordered_map<uint64_t, uint64_t> max_b;
    for (const auto& o : m.objects) max_b[o.key] = 4 * g;
    return flyx::plan::flatten_resource_plan(m, wr, req, 0, &max_b, &wp);
  };

  // First publish: 2 x 1g objects -> 2g streaming arena mapped once.
  auto flat1 = build_plan(g);
  rt.reset_load_vmm_stats();
  rt.load_plan(flat1.c_plan());
  EXPECT(rt.stream_arena_mapped_bytes() == 2 * g);
  EXPECT(rt.load_vmm_stats().map_granules == 2 && rt.load_vmm_stats().unmap_granules == 0);

  uint32_t *h0 = nullptr, *h1 = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&h0), 2 * g, cudaHostAllocDefault));
  CK(cudaHostAlloc(reinterpret_cast<void**>(&h1), 2 * g, cudaHostAllocDefault));
  for (size_t i = 0; i < (2 * g) / 4; ++i) {
    h0[i] = 0x11000000u + uint32_t(i);
    h1[i] = 0x22000000u + uint32_t(i);
  }
  const int tid0 = rt.find_object_by_key(flat1.objects[0].key);
  const int tid1 = rt.find_object_by_key(flat1.objects[1].key);
  rt.objects().bind_external_host(tid0, reinterpret_cast<uint8_t*>(h0), true, 2 * g);
  rt.objects().bind_external_host(tid1, reinterpret_cast<uint8_t*>(h1), true, 2 * g);

  CudaStream compute;
  compute.create();
  rt.executor().reset_stats();
  rt.executor().start_pass(rt.lists(), compute);
  for (size_t s = 0; s < rt.lists().steps.size(); ++s) {
    rt.executor().begin_step(s);
    const int cur_tid = (s % 2 == 0) ? tid0 : tid1;
    const uint32_t want = (s % 2 == 0) ? 0x11000000u : 0x22000000u;
    uint32_t got = 0;
    CK(cudaMemcpyAsync(&got, rt.objects().current_device_ptr(cur_tid), 4, cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
    EXPECT(got == want);
    EXPECT(rt.objects().total_mapped_device_bytes() == 2 * g);
    rt.executor().end_step(s);
  }
  rt.executor().finish_pass();
  EXPECT(rt.executor().stats().vmm.map_calls == 0);
  EXPECT(rt.executor().stats().vmm.unmap_calls == 0);
  EXPECT(rt.executor().stats().vmm.access_calls == 0);
  EXPECT(rt.stream_arena_live_bytes() == 0);

  // Re-publishing the same size does 0 VMM calls.
  rt.reset_load_vmm_stats();
  rt.load_plan(flat1.c_plan());
  EXPECT(rt.load_vmm_stats().map_calls == 0 && rt.load_vmm_stats().unmap_calls == 0);

  // Publishing a larger plan (2 x 2g -> 4g arena) grows the streaming arena at publish.
  auto flat2 = build_plan(2 * g);
  rt.reset_load_vmm_stats();
  rt.load_plan(flat2.c_plan());
  EXPECT(rt.stream_arena_mapped_bytes() == 4 * g);
  EXPECT(rt.load_vmm_stats().map_granules >= 2);

  // Publishing a smaller plan afterwards keeps the 4g arena mapped (0 VMM calls, never shrinks).
  rt.reset_load_vmm_stats();
  rt.load_plan(flat1.c_plan());
  EXPECT(rt.stream_arena_mapped_bytes() == 4 * g);
  EXPECT(rt.load_vmm_stats().map_calls == 0 && rt.load_vmm_stats().unmap_calls == 0);

  CK(cudaFreeHost(h0));
  CK(cudaFreeHost(h1));
}

// Streaming arena Case A2: 4 adjacent experts backed by a production-style packed VMM layer host slab coalesce
// into 1 cudaMemcpyAsync (pull_ops==1); separate non-contiguous host allocations fall back cleanly per slab
// (pull_ops==4) without reading across slab boundaries.
void test_stream_arena_coalesced_expert_copies() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t exp_bytes = 64 * 1024;  // sub-granule (64 KiB each, 256 KiB total) -> no 2 MiB rounding per expert!

  using namespace flyx::interfaces;
  ResourceManifest m;
  for (int e = 0; e < 4; ++e) {
    ResourceObject o;
    o.name = "L0 expert " + std::to_string(e);
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, 0};
    o.part = e;
    o.expert_first = uint32_t(e);
    o.expert_count = 1;
    o.bytes = exp_bytes;
    m.add_object(o);
  }
  ResourceStep s0;
  s0.name = "L0";
  for (int e = 0; e < 4; ++e) s0.uses.push_back({e, 0, exp_bytes, Access::read, 0, 0, 0, 0});
  m.steps.push_back(std::move(s0));

  const auto wp = flyx::plan::floor_plan(m);
  const auto wr = flyx::plan::walk(m, wp);
  ManifestRequest req;
  req.rows = 8;
  req.pass_rows = 8;
  const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp);
  EXPECT(flat.header.stream_arena_bytes == 4 * exp_bytes);
  rt.load_plan(flat.c_plan());

  // Part 1: Production packed-layer VMM host slab (matching bind_weights.cpp ExpertLayer::layer_host):
  // one cuMemAddressReserve + cuMemCreate(host) + cuMemMap + cuMemSetAccess sliced strictly back-to-back per expert.
  int dev = 0;
  CK(cudaGetDevice(&dev));
  const size_t hgran = vmm::granularity(/*host=*/true, dev);
  const size_t hbytes = vmm::round_up(4 * exp_bytes, hgran);
  const auto& vapi = vmm::driver();
  const uintptr_t hva = vmm::reserve(hbytes);
  const uint64_t hhandle = vmm::create(hbytes, /*host=*/true, dev);
  vmm::check(vapi.map(hva, hbytes, 0, hhandle, 0), "A2 map packed host slab");
  vmm::access(hva, hbytes, dev, /*cpu=*/true);
  auto* host_packed = reinterpret_cast<uint32_t*>(hva);
  for (int e = 0; e < 4; ++e) {
    uint32_t* dst = host_packed + size_t(e) * (exp_bytes / 4);
    for (size_t i = 0; i < exp_bytes / 4; ++i) dst[i] = uint32_t(0xE0000000u + (e << 20)) + uint32_t(i);
    const int tid = rt.find_object_by_key(flat.objects[size_t(e)].key);
    rt.objects().bind_external_host(tid, reinterpret_cast<uint8_t*>(dst), true, exp_bytes,
                                    reinterpret_cast<const uint8_t*>(host_packed));
  }

  CudaStream compute;
  compute.create();
  rt.executor().reset_stats();
  rt.executor().start_pass(rt.lists(), compute);
  rt.executor().begin_step(0);
  // All 4 adjacent experts sit strictly back-to-back in both layer_host and the arena -> ONE H2D copy!
  const uint8_t* base0 = rt.objects().current_device_ptr(rt.find_object_by_key(flat.objects[0].key));
  for (int e = 0; e < 4; ++e) {
    const int tid = rt.find_object_by_key(flat.objects[size_t(e)].key);
    const uint8_t* ptr = rt.objects().current_device_ptr(tid);
    EXPECT(ptr == base0 + size_t(e) * exp_bytes);
    uint32_t first_word = 0;
    CK(cudaMemcpyAsync(&first_word, ptr, 4, cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
    EXPECT(first_word == uint32_t(0xE0000000u + (e << 20)));
  }
  rt.executor().end_step(0);
  rt.executor().finish_pass();

  EXPECT(rt.executor().stats().pull_ops == 1);      // ONE coalesced cudaMemcpyAsync!
  EXPECT(rt.executor().stats().pull_pieces == 4);   // covering all 4 expert objects
  EXPECT(rt.executor().stats().h2d_bytes == 4 * exp_bytes);
  EXPECT(rt.executor().stats().vmm.map_calls == 0 && rt.executor().stats().vmm.unmap_calls == 0);
  (void)vapi.unmap(hva, hbytes);
  (void)vapi.release(hhandle);
  (void)vapi.free_va(hva, hbytes);

  // Part 2: Non-contiguous separate host allocations fallback -> executor splits into 4 exact copies without overrunning.
  uint32_t* sep[4] = {};
  for (int e = 0; e < 4; ++e) {
    CK(cudaHostAlloc(reinterpret_cast<void**>(&sep[e]), exp_bytes + 4096, cudaHostAllocDefault));
    for (size_t i = 0; i < exp_bytes / 4; ++i) sep[e][i] = uint32_t(0xD0000000u + (e << 20)) + uint32_t(i);
    const int tid = rt.find_object_by_key(flat.objects[size_t(e)].key);
    rt.objects().bind_external_host(tid, reinterpret_cast<uint8_t*>(sep[e]), true, exp_bytes);
  }
  rt.executor().reset_stats();
  rt.executor().start_pass(rt.lists(), compute);
  rt.executor().begin_step(0);
  for (int e = 0; e < 4; ++e) {
    const int tid = rt.find_object_by_key(flat.objects[size_t(e)].key);
    uint32_t first_word = 0;
    CK(cudaMemcpyAsync(&first_word, rt.objects().current_device_ptr(tid), 4, cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
    EXPECT(first_word == uint32_t(0xD0000000u + (e << 20)));
  }
  rt.executor().end_step(0);
  rt.executor().finish_pass();
  EXPECT(rt.executor().stats().pull_ops == 4);
  EXPECT(rt.executor().stats().pull_pieces == 4);
  EXPECT(rt.executor().stats().h2d_bytes == 4 * exp_bytes);
  for (int e = 0; e < 4; ++e) CK(cudaFreeHost(sep[e]));
}

// Streaming arena Case A3: async D2H write-back + immediate arena-offset reuse hazard guard, plus re-pull at a
// different arena offset on a later step (verifying current_device_ptr tracks the new offset).
void test_stream_arena_looped_offset_reuse_and_wb_hazard() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  const size_t bytes = 2 * g;
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.ensure_stream_arena(4 * g);  // slot A = [0, 2g), slot B = [2g, 4g)

  ObjectDesc dk;
  dk.name = "kv_loop";
  dk.kind = ObjectClass::kv_exact;
  dk.va_bytes = bytes;
  dk.bytes = bytes;
  dk.persistent = true;
  const int kv = table.add_object(dk);

  ObjectDesc ds;
  ds.name = "scratch_reuser";
  ds.kind = ObjectClass::row_result;
  ds.va_bytes = bytes;
  ds.bytes = bytes;
  ds.persistent = false;
  const int reuser = table.add_object(ds);

  // Step 0: allocate kv at arena offset 0, fill 0xAA000000+i, write-back & release (async D2H on copy_stream_).
  // Step 1: immediately allocate reuser at THE SAME arena offset 0 and overwrite with 0xFF000000+i on compute_stream_
  //         (begin_step must wait compute_stream_ on wb_done_ so reuser does not clobber kv's D2H!), and pull kv
  //         back into slot B (arena offset 2g) for step 2.
  // Step 2: verify kv is now at arena_base + 2g and holds step 0's exact 0xAA000000+i pattern!
  StepLists lists;
  StepEntry s0, s1, s2;
  s0.allocate.push_back({kv, 0, bytes, 0, /*arena_offset=*/0});
  s0.write_back.push_back({kv, 0, bytes, 0, /*arena_offset=*/0});
  s0.release.push_back({kv, 0, bytes, 0, /*arena_offset=*/0});
  s1.allocate.push_back({reuser, 0, bytes, 0, /*arena_offset=*/0});
  s1.pull_for_next.push_back({kv, 0, bytes, 0, /*arena_offset=*/2 * g});
  s1.release.push_back({reuser, 0, bytes, 0, /*arena_offset=*/0});
  s2.release.push_back({kv, 0, bytes, 0, /*arena_offset=*/2 * g});
  lists.steps = {s0, s1, s2};

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  exec.start_pass(lists, compute);

  exec.begin_step(0);
  EXPECT(table.current_device_ptr(kv) == table.stream_arena_ptr());
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(kv)), bytes / 4, 0xAA000000u, compute));
  exec.end_step(0);

  exec.begin_step(1);
  EXPECT(table.current_device_ptr(reuser) == table.stream_arena_ptr());
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(reuser)), bytes / 4, 0xFF000000u, compute));
  exec.end_step(1);

  exec.begin_step(2);
  const uint8_t* kv_new_ptr = table.current_device_ptr(kv);
  EXPECT(kv_new_ptr == table.stream_arena_ptr() + 2 * g);
  uint32_t head = 0, tail = 0;
  CK(cudaMemcpyAsync(&head, kv_new_ptr, 4, cudaMemcpyDeviceToHost, compute));
  CK(cudaMemcpyAsync(&tail, kv_new_ptr + bytes - 4, 4, cudaMemcpyDeviceToHost, compute));
  CK(cudaStreamSynchronize(compute));
  EXPECT(head == 0xAA000000u);
  EXPECT(tail == 0xAA000000u + uint32_t(bytes / 4 - 1));
  exec.end_step(2);
  exec.finish_pass();

  EXPECT(exec.stats().vmm.map_calls == 0 && exec.stats().vmm.unmap_calls == 0 && exec.stats().vmm.access_calls == 0);
  EXPECT(table.stream_arena_live_bytes() == 0);
}

// Streaming arena Case A4: decode plan (phase == 1) marking an active object streamed is refused loudly because
// captured CUDA graphs hold fixed pointers; resident decode plans succeed and keep fixed VAs.
void test_decode_plan_streamed_refused() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();

  // Bad decode plan: active object marked streamed -> MUST throw std::invalid_argument.
  flyx::plan::FlatResourcePlan bad_dec;
  hand_add_object(bad_dec, "decode_streamed_kv", /*kind=*/5, /*key=*/901, 2 * g, /*resident=*/0, /*persistent=*/1,
                  2 * g, FLYX_RES_KEEP_STREAMED);
  hand_step(bad_dec, {}, {}, {}, {});
  hand_finish(bad_dec, 1, 0, 2 * g, /*phase=*/1);
  std::string msg;
  bool caught = false;
  try {
    rt.load_plan(bad_dec.c_plan());
  } catch (const std::invalid_argument& e) {
    caught = true;
    msg = e.what();
  }
  EXPECT(caught);
  EXPECT(msg.find("decode plan") != std::string::npos);
  EXPECT(msg.find("captured CUDA graphs") != std::string::npos);
  EXPECT(!rt.has_plan());

  // Good decode plan: active KV marked resident -> succeeds and pins on fixed VA.
  flyx::plan::FlatResourcePlan ok_dec;
  hand_add_object(ok_dec, "decode_resident_kv", /*kind=*/5, /*key=*/901, 2 * g, /*resident=*/1, /*persistent=*/1,
                  2 * g, FLYX_RES_KEEP_RESIDENT);
  hand_step(ok_dec, {}, {}, {}, {});
  hand_finish(ok_dec, 1, 0, 0, /*phase=*/1);
  rt.load_plan(ok_dec.c_plan());
  const int tid = rt.find_object_by_key(901);
  EXPECT(tid >= 0 && rt.is_resident_object(tid));
  EXPECT(rt.objects().current_device_ptr(tid) == rt.objects().get(tid).fixed_device_ptr());
  EXPECT(rt.stream_arena_mapped_bytes() == 0);
}

// Case B2 + M5: expert_first/expert_count round-trip at group size 1 (per-expert objects), and disjoint resident
// pin transitions retire dropped pins before acquiring new ones so pool_peak_lent never spikes to old + new.
void test_expert_range_and_disjoint_pin_peak() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();

  flyx::interfaces::ResourceManifest m;
  for (uint32_t e = 0; e < 8; ++e) {
    flyx::interfaces::ResourceObject o;
    o.name = "L0 expert " + std::to_string(e);
    o.kind = flyx::interfaces::ObjectKind::expert_group;
    o.owner = {flyx::interfaces::OwnerKind::layer, 0};
    o.bytes = g;
    o.part = int(e);
    o.expert_first = e;
    o.expert_count = 1;
    m.add_object(std::move(o));
  }
  flyx::interfaces::ResourceStep st;
  st.kind = flyx::interfaces::StepKind::layer;
  st.visit = 0;
  st.physical_layer = 0;
  st.rows = 1;
  for (int e = 0; e < 8; ++e) st.uses.push_back({e, 0, g, flyx::interfaces::Access::read, 0, 0, 0, 0});
  m.steps.push_back(std::move(st));
  m.visits = 1;

  flyx::interfaces::ManifestRequest req;
  req.phase = flyx::interfaces::ManifestPhase::decode;
  req.rows = 1;

  // Plan A: experts 0..3 resident (4 granules); experts 4..7 host_read.
  flyx::plan::WalkPlan wp_a = flyx::plan::floor_plan(m);
  for (int e = 0; e < 4; ++e) wp_a.keep[size_t(e)] = flyx::plan::Keep::resident;
  for (int e = 4; e < 8; ++e) wp_a.keep[size_t(e)] = flyx::plan::Keep::host_read;
  const auto wr_a = flyx::plan::walk(m, wp_a);
  EXPECT(wr_a.valid);
  const auto flat_a = flyx::plan::flatten_resource_plan(m, wr_a, req, 0, nullptr, &wp_a);
  rt.load_plan(flat_a.c_plan());
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);
  EXPECT(rt.device_pool().peak_lent_bytes() == 4 * g);
  for (uint32_t e = 0; e < 8; ++e) {
    const int tid = rt.find_object_by_key(m.objects[e].key);
    EXPECT(tid >= 0);
    EXPECT(rt.objects().get(tid).expert_first == e);
    EXPECT(rt.objects().get(tid).expert_count == 1u);
  }

  // Plan B: disjoint resident set — experts 4..7 resident (4 granules), experts 0..3 host_read.
  // Dropped pins (0..3) must be retired before acquiring 4..7 so peak_lent stays 4 * g, never 8 * g.
  flyx::plan::WalkPlan wp_b = flyx::plan::floor_plan(m);
  for (int e = 0; e < 4; ++e) wp_b.keep[size_t(e)] = flyx::plan::Keep::host_read;
  for (int e = 4; e < 8; ++e) wp_b.keep[size_t(e)] = flyx::plan::Keep::resident;
  const auto wr_b = flyx::plan::walk(m, wp_b);
  EXPECT(wr_b.valid);
  const auto flat_b = flyx::plan::flatten_resource_plan(m, wr_b, req, 0, nullptr, &wp_b);
  rt.load_plan(flat_b.c_plan());
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);
  EXPECT(rt.device_pool().peak_lent_bytes() == 4 * g);
}

// Streaming arena Case A5: mixed resident + streamed expert groups (fixed VA + arena offsets side-by-side in a
// device base-pointer table), plus prefill -> decode publish retiring the prefill streaming arena so decode pins
// reuse its handles without a VRAM spike.
void test_stream_arena_mixed_resident_streamed_and_decode_retire() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();

  using namespace flyx::interfaces;
  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, int owner_idx, int part, uint32_t e0, uint32_t ec) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {kind == ObjectKind::embed_weights || kind == ObjectKind::head_weights ? OwnerKind::model
                                                                                     : OwnerKind::layer,
               owner_idx};
    o.part = part;
    o.expert_first = e0;
    o.expert_count = ec;
    o.bytes = g;
    return m.add_object(std::move(o));
  };
  const int emb = add("embed", ObjectKind::embed_weights, 0, 0, 0, 0);
  const int d0 = add("L0_dense", ObjectKind::dense_weights, 0, 0, 0, 0);
  const int eg0 = add("L0_eg0", ObjectKind::expert_group, 0, 0, 0, 8);
  const int eg1 = add("L0_eg1", ObjectKind::expert_group, 0, 1, 8, 8);
  const int head = add("head", ObjectKind::head_weights, 0, 0, 0, 0);

  ResourceStep s_emb, s_l0, s_head;
  s_emb.kind = StepKind::embed;
  s_emb.name = "embed";
  s_emb.uses.push_back({emb, 0, g, Access::read, 0, 0, 0, 0});
  s_l0.kind = StepKind::layer;
  s_l0.name = "L0";
  s_l0.visit = 0;
  s_l0.physical_layer = 0;
  s_l0.uses.push_back({d0, 0, g, Access::read, 0, 0, 0, 0});
  s_l0.uses.push_back({eg0, 0, g, Access::read, 0, 0, 0, 0});
  s_l0.uses.push_back({eg1, 0, g, Access::read, 0, 0, 0, 0});
  s_head.kind = StepKind::head;
  s_head.name = "head";
  s_head.uses.push_back({head, 0, g, Access::read, 0, 0, 0, 0});
  m.steps = {s_emb, s_l0, s_head};
  m.visits = 1;

  // Prefill: eg0 resident (fixed VA), while embed, d0, eg1, head stream through the streaming arena.
  flyx::plan::WalkPlan wp_pre = flyx::plan::floor_plan(m);
  wp_pre.keep[size_t(eg0)] = flyx::plan::Keep::resident;
  const auto wr_pre = flyx::plan::walk(m, wp_pre);
  EXPECT(wr_pre.valid);
  ManifestRequest req_pre;
  req_pre.phase = ManifestPhase::prefill;
  req_pre.rows = 8;
  req_pre.pass_rows = 8;
  const auto flat_pre = flyx::plan::flatten_resource_plan(m, wr_pre, req_pre, 0, nullptr, &wp_pre);
  rt.load_plan(flat_pre.c_plan());
  const size_t arena_pre = rt.stream_arena_mapped_bytes();
  EXPECT(arena_pre > 0);

  uint32_t* hbuf[5] = {};
  for (int i = 0; i < 5; ++i) {
    CK(cudaHostAlloc(reinterpret_cast<void**>(&hbuf[i]), g, cudaHostAllocDefault));
    for (size_t w = 0; w < g / 4; ++w) hbuf[i][w] = uint32_t(0xA0000000u + (i << 20)) + uint32_t(w);
    const int tid = rt.find_object_by_key(flat_pre.objects[size_t(i)].key);
    rt.objects().bind_external_host(tid, reinterpret_cast<uint8_t*>(hbuf[i]), true, g);
  }
  const int tid_eg0 = rt.find_object_by_key(flat_pre.objects[size_t(eg0)].key);
  const int tid_eg1 = rt.find_object_by_key(flat_pre.objects[size_t(eg1)].key);
  const int tid_d0 = rt.find_object_by_key(flat_pre.objects[size_t(d0)].key);
  CudaStream compute;
  compute.create();
  rt.load_resident_contents(tid_eg0, reinterpret_cast<uint8_t*>(hbuf[eg0]), g, compute);
  CK(cudaStreamSynchronize(compute));

  // Simulate device expert base pointer table updated asynchronously at step L0.
  const uint8_t** dev_bases = nullptr;
  CK(cudaMalloc(reinterpret_cast<void**>(&dev_bases), 2 * sizeof(const uint8_t*)));
  const uint8_t** host_bases = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&host_bases), 2 * sizeof(const uint8_t*), cudaHostAllocDefault));

  rt.executor().reset_stats();
  rt.executor().start_pass(rt.lists(), compute);
  rt.executor().begin_step(0);
  rt.executor().end_step(0);

  rt.executor().begin_step(1);  // L0: eg0 on fixed VA, eg1 and d0 in streaming arena.
  const uint8_t* p_eg0 = rt.objects().current_device_ptr(tid_eg0);
  const uint8_t* p_eg1 = rt.objects().current_device_ptr(tid_eg1);
  const uint8_t* p_d0 = rt.objects().current_device_ptr(tid_d0);
  EXPECT(p_eg0 == rt.objects().get(tid_eg0).fixed_device_ptr());
  EXPECT(p_eg1 >= rt.objects().stream_arena_ptr() && p_eg1 < rt.objects().stream_arena_ptr() + arena_pre);
  EXPECT(p_d0 >= rt.objects().stream_arena_ptr() && p_d0 < rt.objects().stream_arena_ptr() + arena_pre);
  host_bases[0] = p_eg0;
  host_bases[1] = p_eg1;
  CK(cudaMemcpyAsync(dev_bases, host_bases, 2 * sizeof(const uint8_t*), cudaMemcpyHostToDevice, compute));
  const uint8_t* readback_bases[2] = {};
  CK(cudaMemcpyAsync(readback_bases, dev_bases, 2 * sizeof(const uint8_t*), cudaMemcpyDeviceToHost, compute));
  uint32_t w0 = 0, w1 = 0, wd = 0;
  CK(cudaMemcpyAsync(&w0, p_eg0, 4, cudaMemcpyDeviceToHost, compute));
  CK(cudaMemcpyAsync(&w1, p_eg1, 4, cudaMemcpyDeviceToHost, compute));
  CK(cudaMemcpyAsync(&wd, p_d0, 4, cudaMemcpyDeviceToHost, compute));
  CK(cudaStreamSynchronize(compute));
  EXPECT(readback_bases[0] == p_eg0 && readback_bases[1] == p_eg1);
  EXPECT(w0 == 0xA0200000u && w1 == 0xA0300000u && wd == 0xA0100000u);
  rt.executor().end_step(1);

  rt.executor().begin_step(2);
  rt.executor().end_step(2);
  rt.executor().finish_pass();
  EXPECT(rt.executor().stats().vmm.map_calls == 0 && rt.executor().stats().vmm.unmap_calls == 0);

  // Transition to decode (phase 1): eg0 stays on its fixed VA (session-resident across both phases), while the 4
  // phase-switching objects bind into the shared pre-mapped phase pool (zero unmap of the streaming arena, and all
  // subsequent prefill <-> decode transitions perform zero VMM calls).
  flyx::plan::WalkPlan wp_dec = flyx::plan::floor_plan(m);
  for (size_t i = 0; i < m.objects.size(); ++i) wp_dec.keep[i] = flyx::plan::Keep::resident;
  const auto wr_dec = flyx::plan::walk(m, wp_dec);
  EXPECT(wr_dec.valid);
  ManifestRequest req_dec;
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = 1;
  const auto flat_dec = flyx::plan::flatten_resource_plan(m, wr_dec, req_dec, 0, nullptr, &wp_dec);
  rt.load_plan(flat_dec.c_plan());
  EXPECT(rt.stream_arena_mapped_bytes() == 4 * g);
  EXPECT(rt.objects().total_mapped_device_bytes() == 5 * g);  // 1g fixed VA (eg0) + 4g shared pool
  EXPECT(rt.resident_device_ptr(tid_eg0) == rt.objects().get(tid_eg0).fixed_device_ptr());
  EXPECT(rt.is_pool_resident_object(tid_eg1));
  EXPECT(rt.is_pool_resident_object(tid_d0));

  // Round-trip decode -> prefill -> decode performs zero VMM calls.
  rt.reset_load_vmm_stats();
  rt.load_plan(flat_pre.c_plan());
  rt.load_plan(flat_dec.c_plan());
  EXPECT(rt.load_vmm_stats().map_granules == 0 && rt.load_vmm_stats().unmap_granules == 0 &&
         rt.load_vmm_stats().access_granules == 0 && rt.load_vmm_stats().create_calls == 0);

  CK(cudaFreeHost(host_bases));
  CK(cudaFree(dev_bases));
  for (int i = 0; i < 5; ++i) CK(cudaFreeHost(hbuf[i]));
}

// Streaming arena Case A6 (B1): end-to-end PagedPassScope::begin_step -> rebind_step_kv_pointers +
// rebind_step_weight_pointers -> ~PagedPassScope restore across embed, 2 physical layers, 3 visits (including a
// looped physical layer's 2nd visit at a DIFFERENT arena offset), and head. Asserts kb.k/v/ks/vs, sc.win (zeroed
// on allocate), dense/embed/head fixups, moe.paged_groups, GPU dev_bases contents, and pass-exit restore.
void test_stream_arena_rebind_kv_and_weights_end_to_end() {
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();
  const size_t w_bytes = 64 * 1024;
  const size_t kv_bytes = 32 * 1024;
  const size_t kv_scale_off = 24 * 1024;
  const size_t sc_bytes = 16 * 1024;

  using namespace flyx::interfaces;
  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx, int part, size_t bytes,
                 bool persistent = false, uint32_t e0 = 0, uint32_t ec = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, idx};
    o.part = part;
    o.bytes = bytes;
    o.persistent = persistent;
    o.expert_first = e0;
    o.expert_count = ec;
    return m.add_object(std::move(o));
  };

  // Embed, 2 physical layers (phys 0 has 1 resident + 1 streamed expert group; phys 1 has 2 streamed expert groups),
  // head, and 3 visits (v0 -> phys 0, v1 -> phys 1, v2 -> phys 0 looped) with separate K/V planes + ShortConv windows.
  const int emb = add("embed", ObjectKind::embed_weights, OwnerKind::model, 0, 0, w_bytes);
  const int d0 = add("L0_dense", ObjectKind::dense_weights, OwnerKind::layer, 0, 0, w_bytes);
  const int eg0_0 = add("L0_eg0", ObjectKind::expert_group, OwnerKind::layer, 0, 0, w_bytes, false, 0, 8);
  const int eg0_1 = add("L0_eg1", ObjectKind::expert_group, OwnerKind::layer, 0, 1, w_bytes, false, 8, 8);
  const int d1 = add("L1_dense", ObjectKind::dense_weights, OwnerKind::layer, 1, 0, w_bytes);
  const int eg1_0 = add("L1_eg0", ObjectKind::expert_group, OwnerKind::layer, 1, 0, w_bytes, false, 0, 8);
  const int eg1_1 = add("L1_eg1", ObjectKind::expert_group, OwnerKind::layer, 1, 1, w_bytes, false, 8, 8);
  const int head = add("head", ObjectKind::head_weights, OwnerKind::model, 0, 0, w_bytes);
  // A larger live blocker held across v1..v2 forces looped phys 0 (v2) to land at a DIFFERENT arena offset than v0!
  const int blocker = add("blocker_v1", ObjectKind::row_result, OwnerKind::visit, 1, 0, 4 * w_bytes);

  int kv_k[3], kv_v[3], sc[3];
  for (int v = 0; v < 3; ++v) {
    kv_k[v] = add(("v" + std::to_string(v) + "_K").c_str(), ObjectKind::kv_exact, OwnerKind::visit, v, 0, kv_bytes, true);
    kv_v[v] = add(("v" + std::to_string(v) + "_V").c_str(), ObjectKind::kv_exact, OwnerKind::visit, v, 1, kv_bytes, true);
    sc[v] = add(("v" + std::to_string(v) + "_SC").c_str(), ObjectKind::recurrent_state, OwnerKind::visit, v, 0, sc_bytes, true);
  }

  // Steps: embed, v0 (phys 0), v1 (phys 1), v2 (phys 0 looped), head.
  ResourceStep s_emb, s_v0, s_v1, s_v2, s_head;
  s_emb.kind = StepKind::embed;
  s_emb.name = "embed";
  s_emb.rows = 8;
  s_emb.uses = {{emb, 0, w_bytes, Access::read, 0, 0, 0, 0}};

  s_v0.kind = StepKind::layer;
  s_v0.name = "v0_phys0";
  s_v0.visit = 0;
  s_v0.physical_layer = 0;
  s_v0.rows = 8;
  s_v0.uses = {{d0, 0, w_bytes, Access::read, 0, 0, 0, 0},
               {eg0_0, 0, w_bytes, Access::read, 0, 0, 0, 0},
               {eg0_1, 0, w_bytes, Access::read, 0, 0, 0, 0},
               {kv_k[0], 0, kv_bytes, Access::write, 0, 0, 0, 0},
               {kv_v[0], 0, kv_bytes, Access::write, 0, 0, 0, 0},
               {sc[0], 0, sc_bytes, Access::write, 0, 0, 0, 0}};

  s_v1.kind = StepKind::layer;
  s_v1.name = "v1_phys1";
  s_v1.visit = 1;
  s_v1.physical_layer = 1;
  s_v1.rows = 8;
  s_v1.uses = {{d1, 0, w_bytes, Access::read, 0, 0, 0, 0},
               {eg1_0, 0, w_bytes, Access::read, 0, 0, 0, 0},
               {eg1_1, 0, w_bytes, Access::read, 0, 0, 0, 0},
               {blocker, 0, 4 * w_bytes, Access::write, 0, 0, 0, 0},
               {kv_k[1], 0, kv_bytes, Access::write, 0, 0, 0, 0},
               {kv_v[1], 0, kv_bytes, Access::write, 0, 0, 0, 0},
               {sc[1], 0, sc_bytes, Access::write, 0, 0, 0, 0}};

  s_v2.kind = StepKind::layer;
  s_v2.name = "v2_phys0_looped";
  s_v2.visit = 2;
  s_v2.physical_layer = 0;
  s_v2.rows = 8;
  s_v2.uses = {{d0, 0, w_bytes, Access::read, 0, 0, 0, 0},
               {eg0_0, 0, w_bytes, Access::read, 0, 0, 0, 0},
               {eg0_1, 0, w_bytes, Access::read, 0, 0, 0, 0},
               {blocker, 0, 4 * w_bytes, Access::read, 0, 0, 0, 0},
               {kv_k[2], 0, kv_bytes, Access::write, 0, 0, 0, 0},
               {kv_v[2], 0, kv_bytes, Access::write, 0, 0, 0, 0},
               {sc[2], 0, sc_bytes, Access::write, 0, 0, 0, 0}};

  s_head.kind = StepKind::head;
  s_head.name = "head";
  s_head.rows = 8;
  s_head.uses = {{head, 0, w_bytes, Access::read, 0, 0, 0, 0}};

  m.steps = {s_emb, s_v0, s_v1, s_v2, s_head};
  m.visits = 3;

  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  wp.keep[size_t(eg0_0)] = flyx::plan::Keep::resident;  // mixed: eg0_0 resident on fixed VA, eg0_1 streamed!
  wp.hold_between_uses.assign(m.objects.size(), 0);
  wp.hold_between_uses[size_t(blocker)] = 1;  // keep blocker live across v1 -> v2
  const auto wr = flyx::plan::walk(m, wp);
  EXPECT(wr.valid);
  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.rows = 8;
  req.pass_rows = 8;
  const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, g, nullptr, &wp);
  rt.load_plan(flat.c_plan());

  auto tid_of = [&](int oid) { return rt.find_object_by_key(flat.objects[size_t(oid)].key); };
  const int w_objs[] = {emb, d0, eg0_0, eg0_1, d1, eg1_0, eg1_1, head};
  // Allocate one packed host slab for all 8 weight objects (matching production's packed LayerHostSlab) so
  // coalesced cudaMemcpyAsync across adjacent expert groups stays strictly within one cudaHostAlloc object.
  uint32_t* host_slab = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&host_slab), 8 * w_bytes, cudaHostAllocDefault));
  uint32_t* hbufs[8] = {};
  for (int i = 0; i < 8; ++i) {
    hbufs[i] = host_slab + size_t(i) * (w_bytes / 4);
    for (size_t k = 0; k < w_bytes / 4; ++k) hbufs[i][k] = uint32_t(0xC0000000u + (i << 20)) + uint32_t(k);
    rt.objects().bind_external_host(tid_of(w_objs[i]), reinterpret_cast<uint8_t*>(hbufs[i]), true, w_bytes);
  }
  CudaStream compute;
  compute.create();
  rt.load_resident_contents(tid_of(eg0_0), reinterpret_cast<uint8_t*>(hbufs[2]), w_bytes, compute);
  CK(cudaStreamSynchronize(compute));

  // Build synthetic MoeBlocks on bm.blocks and install PagedWeightsState via production bind_weights machinery.
  bm.blocks.emplace_back(MoeBlock{});  // block 0 -> phys 0
  bm.blocks.emplace_back(MoeBlock{});  // block 1 -> phys 1
  // Block 0 stores its up apart (an up plane in each group's object), block 1 a gate|up matrix: every rebind moves the
  // up with its group's object, and a gate|up layer binds none.
  std::get<MoeBlock>(bm.blocks[0]).separate_gate_up = true;
  const size_t up_off = w_bytes / 4;
  uint8_t *p_emb = nullptr, *p_d0 = nullptr, *p_d1 = nullptr, *p_head = nullptr;
  const size_t kFixOff = 256;
  install_paged_weight_bindings_for_test(
      &bm,
      {
          {tid_of(emb), int(ObjectClass::embed_weights), -1, w_bytes, &p_emb, kFixOff, true},
          {tid_of(d0), int(ObjectClass::dense_weights), 0, w_bytes, &p_d0, kFixOff, true},
          {tid_of(d1), int(ObjectClass::dense_weights), 1, w_bytes, &p_d1, kFixOff, true},
          {tid_of(head), int(ObjectClass::head_weights), -1, w_bytes, &p_head, kFixOff, true},
      },
      {
          {0, 0, {tid_of(eg0_0), tid_of(eg0_1)}, {0, 8}, {8, 8}, {w_bytes, w_bytes}, true, /*separate_up=*/true},
          {1, 1, {tid_of(eg1_0), tid_of(eg1_1)}, {0, 8}, {8, 8}, {w_bytes, w_bytes}, true},
      });

  // Build synthetic flyx_seq with 3 visits of FP8 KvBuf + ShortConvBuf bound to fixed VAs.
  flyx_seq seq;
  for (int v = 0; v < 3; ++v) {
    KvBuf kb;
    kb.paged_visit = v;
    kb.paged_k_id = tid_of(kv_k[v]);
    kb.paged_v_id = tid_of(kv_v[v]);
    kb.paged_k_scale_off = kv_scale_off;
    kb.paged_v_scale_off = kv_scale_off;
    kb.k = rt.objects().get(kb.paged_k_id).fixed_device_ptr();
    kb.v = rt.objects().get(kb.paged_v_id).fixed_device_ptr();
    kb.ks = reinterpret_cast<float*>(static_cast<uint8_t*>(kb.k) + kv_scale_off);
    kb.vs = reinterpret_cast<float*>(static_cast<uint8_t*>(kb.v) + kv_scale_off);
    seq.kv.push_back(kb);

    ShortConvBuf sb;
    sb.paged = true;
    sb.paged_visit = v;
    sb.paged_obj_id = tid_of(sc[v]);
    sb.win = reinterpret_cast<float*>(rt.objects().get(sb.paged_obj_id).fixed_device_ptr());
    seq.sconv.push_back(sb);
  }

  // Record baselines to assert exact restore at pass exit.
  uint8_t* const base_emb = p_emb;
  uint8_t* const base_d0 = p_d0;
  uint8_t* const base_d1 = p_d1;
  uint8_t* const base_head = p_head;
  const uint8_t* base_eg0[2] = {rt.objects().get(tid_of(eg0_0)).fixed_device_ptr(),
                                rt.objects().get(tid_of(eg0_1)).fixed_device_ptr()};
  const uint8_t* base_eg1[2] = {rt.objects().get(tid_of(eg1_0)).fixed_device_ptr(),
                                rt.objects().get(tid_of(eg1_1)).fixed_device_ptr()};
  uint8_t* const arena_lo = rt.objects().stream_arena_ptr();
  uint8_t* const arena_hi = arena_lo + rt.stream_arena_mapped_bytes();

  // Poison the streaming arena with 0xDEADBEEF before the pass so allocate-zeroing of ShortConv is provably tested.
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(arena_lo), rt.stream_arena_mapped_bytes() / 4, 0xDEAD0000u, compute));
  CK(cudaStreamSynchronize(compute));

  auto read_u32 = [&](const uint8_t* dev_ptr) {
    uint32_t val = 0;
    CK(cudaMemcpyAsync(&val, dev_ptr, 4, cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
    return val;
  };
  auto read_bases = [&](const MoeBlock& moe, const uint8_t* out[2]) {
    CK(cudaMemcpyAsync(out, moe.paged_group_bases_dev, 2 * sizeof(const uint8_t*), cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
  };

  uint8_t* d0_ptr_v0 = nullptr;
  const uint8_t* eg0_1_ptr_v0 = nullptr;

  {
    rt.executor().reset_stats();
    PagedPassScope scope(&bm, compute, /*pass_rows=*/8, /*sub_rows=*/0, /*layer_major=*/false, /*active=*/true,
                         /*release_on_exit=*/false, &seq);

    // Step 0: EMBED
    scope.begin_step(FLYX_RES_STEP_EMBED, -1, 0, 0);
    EXPECT(p_emb == rt.objects().current_device_ptr(tid_of(emb)) + kFixOff);
    EXPECT(p_emb >= arena_lo && p_emb < arena_hi);
    EXPECT(read_u32(p_emb - kFixOff) == 0xC0000000u);
    scope.end_step();

    // Step 1: VISIT 0 (physical layer 0)
    scope.begin_step(FLYX_RES_STEP_LAYER, 0, 0, 0);
    EXPECT(seq.kv[0].k == rt.objects().current_device_base_ptr(tid_of(kv_k[0])));
    EXPECT(seq.kv[0].v == rt.objects().current_device_base_ptr(tid_of(kv_v[0])));
    EXPECT(seq.kv[0].ks == reinterpret_cast<float*>(static_cast<uint8_t*>(seq.kv[0].k) + kv_scale_off));
    EXPECT(seq.kv[0].vs == reinterpret_cast<float*>(static_cast<uint8_t*>(seq.kv[0].v) + kv_scale_off));
    EXPECT(static_cast<uint8_t*>(seq.kv[0].k) >= arena_lo && static_cast<uint8_t*>(seq.kv[0].k) < arena_hi);
    EXPECT(seq.sconv[0].win == reinterpret_cast<float*>(rt.objects().current_device_base_ptr(tid_of(sc[0]))));
    EXPECT(read_u32(reinterpret_cast<const uint8_t*>(seq.sconv[0].win)) == 0u);  // zeroed on allocate!
    EXPECT(p_d0 == rt.objects().current_device_ptr(tid_of(d0)) + kFixOff);
    EXPECT(read_u32(p_d0 - kFixOff) == 0xC0100000u);
    d0_ptr_v0 = p_d0;

    const auto& moe0 = std::get<MoeBlock>(bm.blocks[0]);
    const uint8_t* got_b0[2] = {};
    read_bases(moe0, got_b0);
    EXPECT(got_b0[0] == base_eg0[0]);  // resident group 0 stays on fixed VA
    EXPECT(got_b0[1] == rt.objects().current_device_ptr(tid_of(eg0_1)));  // streamed group 1 in arena
    EXPECT(got_b0[1] >= arena_lo && got_b0[1] < arena_hi);
    EXPECT(moe0.paged_groups[0].gate_up.q == got_b0[0]);
    EXPECT(moe0.paged_groups[1].gate_up.q == got_b0[1]);
    EXPECT(read_u32(got_b0[0]) == 0xC0200000u);
    EXPECT(read_u32(got_b0[1]) == 0xC0300000u);
    // The separately stored up: its own plane in each group's object, moved with the streamed group
    EXPECT(moe0.paged_groups[0].up.q == got_b0[0] + up_off);
    EXPECT(moe0.paged_groups[1].up.q == got_b0[1] + up_off);
    EXPECT(moe0.paged_groups[1].down.q == got_b0[1] + w_bytes / 2);
    EXPECT(moe0.up.q == moe0.paged_groups[0].up.q && moe0.up.n_experts == 16);
    EXPECT(read_u32(moe0.paged_groups[1].up.q) == 0xC0300000u + uint32_t(up_off / 4));
    eg0_1_ptr_v0 = got_b0[1];
    scope.end_step();

    // Step 2: VISIT 1 (physical layer 1)
    scope.begin_step(FLYX_RES_STEP_LAYER, 1, 0, 0);
    EXPECT(seq.kv[1].k == rt.objects().current_device_base_ptr(tid_of(kv_k[1])));
    EXPECT(seq.kv[1].v == rt.objects().current_device_base_ptr(tid_of(kv_v[1])));
    EXPECT(seq.kv[1].ks == reinterpret_cast<float*>(static_cast<uint8_t*>(seq.kv[1].k) + kv_scale_off));
    EXPECT(seq.kv[1].vs == reinterpret_cast<float*>(static_cast<uint8_t*>(seq.kv[1].v) + kv_scale_off));
    EXPECT(seq.sconv[1].win == reinterpret_cast<float*>(rt.objects().current_device_base_ptr(tid_of(sc[1]))));
    EXPECT(read_u32(reinterpret_cast<const uint8_t*>(seq.sconv[1].win)) == 0u);
    EXPECT(p_d1 == rt.objects().current_device_ptr(tid_of(d1)) + kFixOff);
    EXPECT(read_u32(p_d1 - kFixOff) == 0xC0400000u);
    const auto& moe1 = std::get<MoeBlock>(bm.blocks[1]);
    const uint8_t* got_b1[2] = {};
    read_bases(moe1, got_b1);
    EXPECT(got_b1[0] == rt.objects().current_device_ptr(tid_of(eg1_0)));
    EXPECT(got_b1[1] == rt.objects().current_device_ptr(tid_of(eg1_1)));
    EXPECT(moe1.paged_groups[0].up.q == nullptr && moe1.paged_groups[1].up.q == nullptr && moe1.up.q == nullptr);
    EXPECT(read_u32(got_b1[0]) == 0xC0500000u);
    EXPECT(read_u32(got_b1[1]) == 0xC0600000u);
    scope.end_step();

    // Step 3: VISIT 2 (physical layer 0 LOOPED second visit — re-pulled into a DIFFERENT arena offset!)
    scope.begin_step(FLYX_RES_STEP_LAYER, 2, 0, 0);
    EXPECT(seq.kv[2].k == rt.objects().current_device_base_ptr(tid_of(kv_k[2])));
    EXPECT(seq.kv[2].v == rt.objects().current_device_base_ptr(tid_of(kv_v[2])));
    EXPECT(seq.kv[2].ks == reinterpret_cast<float*>(static_cast<uint8_t*>(seq.kv[2].k) + kv_scale_off));
    EXPECT(seq.kv[2].vs == reinterpret_cast<float*>(static_cast<uint8_t*>(seq.kv[2].v) + kv_scale_off));
    EXPECT(seq.sconv[2].win == reinterpret_cast<float*>(rt.objects().current_device_base_ptr(tid_of(sc[2]))));
    EXPECT(read_u32(reinterpret_cast<const uint8_t*>(seq.sconv[2].win)) == 0u);
    EXPECT(p_d0 == rt.objects().current_device_ptr(tid_of(d0)) + kFixOff);
    EXPECT(read_u32(p_d0 - kFixOff) == 0xC0100000u);
    const uint8_t* got_b0_loop[2] = {};
    read_bases(moe0, got_b0_loop);
    EXPECT(got_b0_loop[0] == base_eg0[0]);  // resident group 0 unchanged
    EXPECT(got_b0_loop[1] == rt.objects().current_device_ptr(tid_of(eg0_1)));
    EXPECT(got_b0_loop[1] >= arena_lo && got_b0_loop[1] < arena_hi);
    EXPECT(p_d0 != d0_ptr_v0 || got_b0_loop[1] != eg0_1_ptr_v0);  // looped visit placed at a different arena offset!
    EXPECT(read_u32(got_b0_loop[0]) == 0xC0200000u);
    EXPECT(read_u32(got_b0_loop[1]) == 0xC0300000u);
    EXPECT(moe0.paged_groups[1].up.q == got_b0_loop[1] + up_off);
    EXPECT(read_u32(moe0.paged_groups[1].up.q) == 0xC0300000u + uint32_t(up_off / 4));
    scope.end_step();

    // Step 4: HEAD
    scope.begin_step(FLYX_RES_STEP_HEAD, -1, 0, 0);
    EXPECT(p_head == rt.objects().current_device_ptr(tid_of(head)) + kFixOff);
    EXPECT(read_u32(p_head - kFixOff) == 0xC0700000u);
    scope.end_step();
  }  // ~PagedPassScope runs finish_pass + restore_fixed_kv_pointers + restore_fixed_weight_pointers

  // Verify zero streamed VMM calls and complete pass-exit restore to fixed-VA baselines.
  EXPECT(rt.executor().stats().vmm.map_calls == 0);
  EXPECT(rt.executor().stats().vmm.unmap_calls == 0);
  EXPECT(rt.executor().stats().vmm.access_calls == 0);
  EXPECT(rt.stream_arena_live_bytes() == 0);
  for (int v = 0; v < 3; ++v) {
    uint8_t* fk = rt.objects().get(tid_of(kv_k[v])).fixed_device_ptr();
    uint8_t* fv = rt.objects().get(tid_of(kv_v[v])).fixed_device_ptr();
    EXPECT(seq.kv[size_t(v)].k == fk && seq.kv[size_t(v)].v == fv);
    EXPECT(seq.kv[size_t(v)].ks == reinterpret_cast<float*>(fk + kv_scale_off));
    EXPECT(seq.kv[size_t(v)].vs == reinterpret_cast<float*>(fv + kv_scale_off));
    EXPECT(seq.sconv[size_t(v)].win == reinterpret_cast<float*>(rt.objects().get(tid_of(sc[v])).fixed_device_ptr()));
  }
  EXPECT(p_emb == base_emb && p_d0 == base_d0 && p_d1 == base_d1 && p_head == base_head);
  const uint8_t* rest_b0[2] = {};
  const uint8_t* rest_b1[2] = {};
  read_bases(std::get<MoeBlock>(bm.blocks[0]), rest_b0);
  read_bases(std::get<MoeBlock>(bm.blocks[1]), rest_b1);
  EXPECT(rest_b0[0] == base_eg0[0] && rest_b0[1] == base_eg0[1]);
  EXPECT(rest_b1[0] == base_eg1[0] && rest_b1[1] == base_eg1[1]);
  EXPECT(std::get<MoeBlock>(bm.blocks[0]).paged_groups[1].up.q == base_eg0[1] + up_off);

  CK(cudaFreeHost(host_slab));
}

// Streaming arena L3 guard: ObjectTable::bind_arena_range must throw loudly if a new binding overlaps any
// currently live streaming-arena binding (same object or different object).
void test_stream_arena_overlap_guard() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.ensure_stream_arena(2 * g);

  ObjectDesc da, db;
  da.name = "obj_a";
  da.kind = ObjectClass::dense_weights;
  da.va_bytes = g;
  da.bytes = g;
  db.name = "obj_b";
  db.kind = ObjectClass::dense_weights;
  db.va_bytes = g;
  db.bytes = g;
  const int a = table.add_object(da);
  const int b = table.add_object(db);

  table.bind_arena_range(a, 0, g, 0);
  bool threw_other = false;
  try {
    table.bind_arena_range(b, 0, g, g / 2);  // overlaps [0, g)
  } catch (const std::logic_error&) {
    threw_other = true;
  }
  EXPECT(threw_other);
  // Disjoint range [g, 2g) succeeds cleanly.
  table.bind_arena_range(b, 0, g, g);
  table.unbind_arena_range(b, 0, g, g);
  table.unbind_arena_range(a, 0, g, 0);
  EXPECT(table.stream_arena_live_bytes() == 0);
}

// Class 5 (row results): end-to-end streaming-arena rebinding, spill/re-pull at a different arena offset,
// resident fixed-VA stability, LOOP_PRELUDE/LOOP_NEXT logical-ID tracking, walk-driven release_host, and
// pass-exit restore_fixed_row_pointers.
void test_stream_arena_rebind_row_pointers_and_restore() {
  flyx_bmodel bm;
  bm.hidden = 256;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();
  const int rows = 64;
  const size_t row_bytes = size_t(rows) * size_t(bm.hidden) * sizeof(float);  // 64 KiB (256-byte aligned)

  using namespace flyx::interfaces;
  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx, int part, size_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, idx};
    o.part = part;
    o.bytes = bytes;
    o.slices = 1;
    o.persistent = false;
    return m.add_object(std::move(o));
  };

  // hidden[0] (embed), hidden[1] (visit 0, resident fixed VA), hidden[2] (visit 1, streamed + spilled + re-pulled),
  // hidden[3] (visit 2, streamed), hidden[4] (visit 3, streamed), plus a large blocker object forcing hidden[2]'s
  // re-pull at step 4 (visit 3) to land at a different streaming-arena offset than its initial write at step 2.
  const int h0 = add("embedding output", ObjectKind::row_result, OwnerKind::model, 0, 0, row_bytes);
  const int h1 = add("output of visit 0", ObjectKind::row_result, OwnerKind::visit, 0, 0, row_bytes);
  const int h2 = add("output of visit 1", ObjectKind::row_result, OwnerKind::visit, 1, 0, row_bytes);
  const int h3 = add("output of visit 2", ObjectKind::row_result, OwnerKind::visit, 2, 0, row_bytes);
  const int h4 = add("output of visit 3", ObjectKind::row_result, OwnerKind::visit, 3, 0, row_bytes);
  const int blocker = add("arena_offset_blocker", ObjectKind::dense_weights, OwnerKind::layer, 99, 0, 4 * row_bytes);

  // Steps: 0=embed(w h0), 1=v0(r h0, w h1), 2=v1(r h0,h1, w h2), 3=v2(r h0,h1,blocker, w h3; h2 NOT used -> spills!),
  //        4=v3 looped(r h0,h1,h2,h3,blocker, w h4; h2 re-pulled at different offset!), 5=head(r h0,h1,h2,h4).
  ResourceStep s0, s1, s2, s3, s4, s5;
  s0.kind = StepKind::embed;
  s0.name = "embed";
  s0.rows = rows;
  s0.uses = {{h0, 0, row_bytes, Access::write, row_bytes, 0, 0, 0}};

  s1.kind = StepKind::layer;
  s1.name = "v0";
  s1.visit = 0;
  s1.physical_layer = 0;
  s1.rows = rows;
  s1.uses = {{h0, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {h1, 0, row_bytes, Access::write, row_bytes, 0, 0, 0}};

  s2.kind = StepKind::layer;
  s2.name = "v1";
  s2.visit = 1;
  s2.physical_layer = 1;
  s2.rows = rows;
  s2.uses = {{h0, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {h1, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {h2, 0, row_bytes, Access::write, row_bytes, 0, 0, 0}};

  s3.kind = StepKind::layer;
  s3.name = "v2";
  s3.visit = 2;
  s3.physical_layer = 2;
  s3.rows = rows;
  s3.uses = {{h0, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {h1, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {h3, 0, row_bytes, Access::write, row_bytes, 0, 0, 0}};

  s4.kind = StepKind::layer;
  s4.name = "v3_looped";
  s4.visit = 3;
  s4.physical_layer = 1;
  s4.rows = rows;
  s4.uses = {{h0, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {h1, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {h2, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {h3, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {blocker, 0, 4 * row_bytes, Access::read, 0, 0, 0, 0},
             {h4, 0, row_bytes, Access::write, row_bytes, 0, 0, 0}};

  s5.kind = StepKind::head;
  s5.name = "head";
  s5.rows = rows;
  s5.uses = {{h0, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {h1, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {h2, 0, row_bytes, Access::read, 0, 0, 0, 0},
             {h4, 0, row_bytes, Access::read, 0, 0, 0, 0}};

  m.steps = {s0, s1, s2, s3, s4, s5};
  m.visits = 4;

  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  wp.keep[size_t(h1)] = flyx::plan::Keep::resident;  // mixed: h1 resident fixed VA, others streamed in arena
  const auto wr = flyx::plan::walk(m, wp);
  EXPECT(wr.valid);
  EXPECT(wr.d2h_total == row_bytes);  // h2 written back at step 2 (gap at step 3)
  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.rows = rows;
  req.pass_rows = rows;
  const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, g, nullptr, &wp);
  rt.load_plan(flat.c_plan());

  auto tid_of = [&](int oid) { return rt.find_object_by_key(flat.objects[size_t(oid)].key); };
  uint8_t* blocker_host = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&blocker_host), 4 * row_bytes, cudaHostAllocDefault));
  std::memset(blocker_host, 0x77, 4 * row_bytes);
  rt.objects().bind_external_host(tid_of(blocker), blocker_host, true, 4 * row_bytes);

  CudaStream compute;
  compute.create();
  auto read_u32 = [&](const float* dev_ptr) {
    uint32_t val = 0;
    CK(cudaMemcpyAsync(&val, dev_ptr, 4, cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
    return val;
  };

  uint8_t* const arena_lo = rt.objects().stream_arena_ptr();
  uint8_t* const arena_hi = arena_lo + rt.stream_arena_mapped_bytes();
  float* const h1_fixed = reinterpret_cast<float*>(rt.objects().get(tid_of(h1)).fixed_device_ptr());
  float* const h4_fixed = reinterpret_cast<float*>(rt.objects().get(tid_of(h4)).fixed_device_ptr());

  ResState res_state{};
  Pass pass{};
  pass.rows = rows;
  pass.res = &res_state;
  const int zero_first = 0;
  float* h2_write_ptr = nullptr;
  float* h2_repull_ptr = nullptr;

  {
    rt.executor().reset_stats();
    PagedPassScope scope(&bm, compute, /*pass_rows=*/rows, /*sub_rows=*/0, /*layer_major=*/false, /*active=*/true,
                         /*release_on_exit=*/false);
    PagedRowPassScope row_scope(&bm, &scope);
    EXPECT(scope.plan_active());
    row_scope.attach(&res_state, &zero_first, &rows, 1);
    EXPECT(row_scope.rows_active() && res_state.paged_rows != nullptr);
    auto* pr = res_state.paged_rows;

    // Step 0: EMBED writes h0 into streaming arena.
    scope.begin_step(FLYX_RES_STEP_EMBED, -1, 0, 0);
    row_scope.bind_step(FLYX_RES_STEP_EMBED, -1, 0, false, &pass);
    EXPECT(res_state.x_cur == pass.v.b.x);
    EXPECT(reinterpret_cast<uint8_t*>(res_state.x_cur) >= arena_lo &&
           reinterpret_cast<uint8_t*>(res_state.x_cur) < arena_hi);
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(res_state.x_cur), row_bytes / 4, 0x50000000u, compute));
    scope.end_step();
    row_scope.on_step_end(0);

    // Step 1: visit 0 pushes h0 to res_objs[0], writes h1 (resident fixed VA!).
    scope.begin_step(FLYX_RES_STEP_LAYER, 0, 0, 0);
    row_scope.bind_step(FLYX_RES_STEP_LAYER, 0, 0, false, &pass);
    EXPECT(pr->visit_out == h1_fixed);  // resident object stays on fixed VA
    EXPECT(read_u32(res_state.x_cur) == 0x50000000u);
    pr->res_objs[res_state.res_n] = pr->x_cur_obj;
    pr->res_ptrs.ptr[res_state.res_n] = res_state.x_cur;
    ++res_state.res_n;
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(pr->visit_out), row_bytes / 4, 0x51000000u, compute));
    res_state.x_cur = pr->visit_out;
    pr->x_cur_obj = pr->visit_out_obj;
    scope.end_step();
    row_scope.on_step_end(0);

    // LOOP_PRELUDE between v0 and v1: save h1 + res_objs[0]=h0 by logical ID only.
    pr->prelude_cur_obj = pr->x_cur_obj;
    for (int k = 0; k < res_state.res_n; ++k) pr->prelude_objs[k] = pr->res_objs[k];
    res_state.prelude_n = res_state.res_n;

    // Step 2: visit 1 reads h0 (bank[0]) and h1 (x_cur), pushes h1 to bank[1], writes h2 into arena -> spills on end!
    scope.begin_step(FLYX_RES_STEP_LAYER, 1, 0, 0);
    row_scope.bind_step(FLYX_RES_STEP_LAYER, 1, 0, false, &pass);
    EXPECT(res_state.x_cur == h1_fixed);
    EXPECT(read_u32(pr->res_ptrs.ptr[0]) == 0x50000000u);
    EXPECT(read_u32(res_state.x_cur) == 0x51000000u);
    h2_write_ptr = pr->visit_out;
    EXPECT(reinterpret_cast<uint8_t*>(h2_write_ptr) >= arena_lo &&
           reinterpret_cast<uint8_t*>(h2_write_ptr) < arena_hi);
    pr->res_objs[res_state.res_n] = pr->x_cur_obj;
    pr->res_ptrs.ptr[res_state.res_n] = res_state.x_cur;
    ++res_state.res_n;
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(h2_write_ptr), row_bytes / 4, 0x52000000u, compute));
    res_state.x_cur = h2_write_ptr;
    pr->x_cur_obj = pr->visit_out_obj;
    scope.end_step();
    row_scope.on_step_end(0);

    // LOOP_NEXT between v1 and v2: loop_bank_out_obj = h2, x_cur_obj = prelude_cur_obj (h1), res_n = 1 (h0).
    pr->loop_bank_out_obj = pr->x_cur_obj;
    res_state.loop_n = 0;
    pr->x_cur_obj = pr->prelude_cur_obj;
    for (int k = 0; k < res_state.prelude_n; ++k) pr->res_objs[k] = pr->prelude_objs[k];
    res_state.res_n = res_state.prelude_n;

    // Step 3: visit 2 (need_loop=false: h2 is spilled & unbound; stale loop_bank_out_obj must NOT be dereferenced).
    scope.begin_step(FLYX_RES_STEP_LAYER, 2, 0, 0);
    row_scope.bind_step(FLYX_RES_STEP_LAYER, 2, 0, /*need_loop=*/false, &pass);
    EXPECT(res_state.x_cur == h1_fixed);
    EXPECT(pr->loop_bank_out == nullptr);  // cleared when need_loop=false
    pr->res_objs[res_state.res_n] = pr->x_cur_obj;
    pr->res_ptrs.ptr[res_state.res_n] = res_state.x_cur;
    ++res_state.res_n;
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(pr->visit_out), row_bytes / 4, 0x53000000u, compute));
    res_state.x_cur = pr->visit_out;
    pr->x_cur_obj = pr->visit_out_obj;
    scope.end_step();
    row_scope.on_step_end(0);

    // Step 4: visit 3 (need_loop=true): h2 has been re-pulled from pinned host RAM into the streaming arena!
    scope.begin_step(FLYX_RES_STEP_LAYER, 3, 0, 0);
    row_scope.bind_step(FLYX_RES_STEP_LAYER, 3, 0, /*need_loop=*/true, &pass);
    h2_repull_ptr = pr->loop_bank_out;
    EXPECT(h2_repull_ptr != nullptr);
    EXPECT(h2_repull_ptr != h2_write_ptr);  // blocker occupied [0, 4x) at step 3, relocating h2's re-pull
    EXPECT(reinterpret_cast<uint8_t*>(h2_repull_ptr) >= arena_lo &&
           reinterpret_cast<uint8_t*>(h2_repull_ptr) < arena_hi);
    // Write-back anti-overlap places h2's step-2 slot disjoint from step-3 blocker when arena slack allows;
    // verify blocker itself landed intact in the arena while h2 relocated to a distinct offset.
    EXPECT(read_u32(reinterpret_cast<const float*>(rt.objects().current_device_ptr(tid_of(blocker)))) == 0x77777777u);
    EXPECT(read_u32(pr->res_ptrs.ptr[0]) == 0x50000000u);
    EXPECT(pr->res_ptrs.ptr[1] == h1_fixed && read_u32(pr->res_ptrs.ptr[1]) == 0x51000000u);
    EXPECT(read_u32(h2_repull_ptr) == 0x52000000u);  // intact after spill + re-pull!
    EXPECT(read_u32(res_state.x_cur) == 0x53000000u);
    // Push h2 into res_objs for head step too (testing res_ptrs rebind on re-pulled object).
    pr->res_objs[res_state.res_n] = pr->loop_bank_out_obj;
    pr->res_ptrs.ptr[res_state.res_n] = h2_repull_ptr;
    ++res_state.res_n;
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(pr->visit_out), row_bytes / 4, 0x54000000u, compute));
    res_state.x_cur = pr->visit_out;
    pr->x_cur_obj = pr->visit_out_obj;
    scope.end_step();
    row_scope.on_step_end(0);

    // Step 5: HEAD reads h0, h1 (fixed VA), h2 (re-pulled), and h4 (x_cur).
    scope.begin_step(FLYX_RES_STEP_HEAD, -1, 0, 0);
    row_scope.bind_step(FLYX_RES_STEP_HEAD, -1, 0, /*need_loop=*/false, &pass);
    EXPECT(read_u32(pr->res_ptrs.ptr[0]) == 0x50000000u);
    EXPECT(pr->res_ptrs.ptr[1] == h1_fixed && read_u32(pr->res_ptrs.ptr[1]) == 0x51000000u);
    EXPECT(pr->res_ptrs.ptr[2] == h2_repull_ptr && read_u32(pr->res_ptrs.ptr[2]) == 0x52000000u);
    EXPECT(read_u32(res_state.x_cur) == 0x54000000u);
    scope.end_step();
    row_scope.on_step_end(0);
  }  // ~PagedRowPassScope restores fixed pointers; ~PagedPassScope calls finish_pass

  // Zero streamed VMM calls, arena fully unbound, host backing of h2 released by walk's release_host, and
  // pass-exit restore returned res_state.x_cur to h4's fixed VA and cleared paged_rows.
  EXPECT(rt.executor().stats().vmm.map_calls == 0);
  EXPECT(rt.executor().stats().vmm.unmap_calls == 0);
  EXPECT(rt.executor().stats().vmm.access_calls == 0);
  EXPECT(rt.stream_arena_live_bytes() == 0);
  EXPECT(rt.objects().get(tid_of(h2)).host_mapped_bytes == 0);
  EXPECT(rt.objects().get(tid_of(h2)).host_ptr() == nullptr);
  EXPECT(rt.host_pool().lent_bytes() == rt.objects().host_scratch_arena_mapped_bytes());
  EXPECT(res_state.paged_rows == nullptr);
  EXPECT(res_state.x_cur == h4_fixed);

  // Direct unit check of restore_fixed_row_pointers with non-zero slice offset across all bank tables.
  {
    PagedRowState manual_pr{};
    ResState manual_res{};
    RowBufs manual_bufs{};
    manual_res.paged_rows = &manual_pr;
    manual_res.res_n = 2;
    manual_res.loop_n = 1;
    manual_pr.x_cur_obj = tid_of(h4);
    manual_pr.visit_out_obj = tid_of(h3);
    manual_pr.res_objs[0] = tid_of(h0);
    manual_pr.res_objs[1] = tid_of(h1);
    manual_pr.loop_objs[0] = tid_of(h2);
    manual_pr.loop_bank_out_obj = tid_of(h3);
    // Seed with arena pointers, then restore.
    manual_res.x_cur = reinterpret_cast<float*>(arena_lo);
    manual_bufs.x = reinterpret_cast<float*>(arena_lo);
    manual_pr.visit_out = reinterpret_cast<float*>(arena_lo);
    manual_pr.res_ptrs.ptr[0] = reinterpret_cast<float*>(arena_lo);
    manual_pr.res_ptrs.ptr[1] = reinterpret_cast<float*>(arena_lo);
    manual_pr.loop_ptrs.ptr[0] = reinterpret_cast<float*>(arena_lo);
    manual_pr.loop_bank_out = reinterpret_cast<float*>(arena_lo);
    const size_t slice_off = 4096;
    restore_fixed_row_pointers(&bm, &manual_res, slice_off, &manual_bufs);
    EXPECT(manual_res.x_cur == reinterpret_cast<float*>(rt.objects().get(tid_of(h4)).fixed_device_ptr() + slice_off));
    EXPECT(manual_bufs.x == manual_res.x_cur);
    EXPECT(manual_pr.visit_out == reinterpret_cast<float*>(rt.objects().get(tid_of(h3)).fixed_device_ptr() + slice_off));
    EXPECT(manual_pr.res_ptrs.ptr[0] ==
           reinterpret_cast<const float*>(rt.objects().get(tid_of(h0)).fixed_device_ptr() + slice_off));
    EXPECT(manual_pr.res_ptrs.ptr[1] ==
           reinterpret_cast<const float*>(rt.objects().get(tid_of(h1)).fixed_device_ptr() + slice_off));
    EXPECT(manual_pr.loop_ptrs.ptr[0] ==
           reinterpret_cast<const float*>(rt.objects().get(tid_of(h2)).fixed_device_ptr() + slice_off));
    EXPECT(manual_pr.loop_bank_out ==
           reinterpret_cast<float*>(rt.objects().get(tid_of(h3)).fixed_device_ptr() + slice_off));
  }

  CK(cudaFreeHost(blocker_host));
}

// Class 5 multi-slice (layer-by-layer) test: simultaneous slice-0 + slice-1 arena bindings during pull_ahead,
// non-zero slice offsets, write-back -> re-pull -> walk-driven release_host syncing in-flight H2D pulls.
void test_stream_arena_row_multislice_and_host_release_sync() {
  flyx_bmodel bm;
  bm.hidden = 256;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();
  const int sub_rows = 32;
  const int total_rows = 2 * sub_rows;
  const size_t slice_bytes = size_t(sub_rows) * size_t(bm.hidden) * sizeof(float);  // 32 KiB per slice

  using namespace flyx::interfaces;
  ResourceManifest m;
  auto add = [&](const char* name, OwnerKind ok, int idx) {
    ResourceObject o;
    o.name = name;
    o.kind = ObjectKind::row_result;
    o.owner = {ok, idx};
    o.part = 0;
    o.bytes = 2 * slice_bytes;
    o.slices = 2;
    o.persistent = false;
    return m.add_object(std::move(o));
  };
  const int h0 = add("embedding output", OwnerKind::model, 0);
  const int h1 = add("output of visit 0", OwnerKind::visit, 0);

  // Layer-by-layer with S=2: embed(s0), embed(s1), v0(s0), v0(s1), head(s0), head(s1).
  // h0 s0 written at step 0, skipped at step 1 (spills to host!), re-pulled at step 1 for step 2;
  // h0 s1 written at step 1, skipped at step 2 (spills!), re-pulled at step 2 for step 3 -> release_host at step 3!
  auto mk = [&](StepKind k, int v, int sl, std::vector<StepUse> uses) {
    ResourceStep st;
    st.kind = k;
    st.visit = v;
    st.physical_layer = v;
    st.slice = sl;
    st.rows = sub_rows;
    st.uses = std::move(uses);
    return st;
  };
  m.steps = {
      mk(StepKind::embed, -1, 0, {{h0, 0, slice_bytes, Access::write, slice_bytes, 0, 0, 0}}),
      mk(StepKind::embed, -1, 1, {{h0, 1, slice_bytes, Access::write, slice_bytes, 0, slice_bytes, slice_bytes}}),
      mk(StepKind::layer, 0, 0,
         {{h0, 0, slice_bytes, Access::read, 0, 0, 0, 0},
          {h1, 0, slice_bytes, Access::write, slice_bytes, 0, 0, 0}}),
      mk(StepKind::layer, 0, 1,
         {{h0, 1, slice_bytes, Access::read, 0, 0, slice_bytes, 0},
          {h1, 1, slice_bytes, Access::write, slice_bytes, 0, slice_bytes, slice_bytes}}),
      mk(StepKind::head, -1, 0, {{h1, 0, slice_bytes, Access::read, 0, 0, 0, 0}}),
      mk(StepKind::head, -1, 1, {{h1, 1, slice_bytes, Access::read, 0, 0, slice_bytes, 0}}),
  };
  m.visits = 1;

  const flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  const auto wr = flyx::plan::walk(m, wp);
  EXPECT(wr.valid);
  EXPECT(wr.d2h_total == 4 * slice_bytes);
  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.order = ManifestOrder::layer_by_layer;
  req.rows = total_rows;
  req.pass_rows = total_rows;
  req.sub_rows = sub_rows;
  const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, g, nullptr, &wp);
  rt.load_plan(flat.c_plan());

  CudaStream compute;
  compute.create();
  auto read_u32 = [&](const float* dev_ptr) {
    uint32_t val = 0;
    CK(cudaMemcpyAsync(&val, dev_ptr, 4, cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
    return val;
  };

  ResState res[2]{};
  Pass sub[2]{};
  const int first_rows[2] = {0, sub_rows};
  const int row_cnts[2] = {sub_rows, sub_rows};
  for (int j = 0; j < 2; ++j) {
    sub[j].rows = sub_rows;
    sub[j].res = &res[j];
  }

  {
    PagedPassScope scope(&bm, compute, total_rows, sub_rows, /*layer_major=*/true, /*active=*/true,
                         /*release_on_exit=*/false);
    PagedRowPassScope row_scope(&bm, &scope);
    EXPECT(scope.plan_active());
    row_scope.attach(res, first_rows, row_cnts, 2);
    for (int j = 0; j < 2; ++j) {
      scope.begin_step(FLYX_RES_STEP_EMBED, -1, j, 0);
      row_scope.bind_step(FLYX_RES_STEP_EMBED, -1, j, false, &sub[j]);
      CK(launch_fill_u32(reinterpret_cast<uint32_t*>(res[j].x_cur), slice_bytes / 4, 0x60000000u + uint32_t(j),
                         compute));
      scope.end_step();
      row_scope.on_step_end(j);
    }
    for (int j = 0; j < 2; ++j) {
      scope.begin_step(FLYX_RES_STEP_LAYER, 0, j, 0);
      row_scope.bind_step(FLYX_RES_STEP_LAYER, 0, j, false, &sub[j]);
      EXPECT(read_u32(res[j].x_cur) == 0x60000000u + uint32_t(j));
      CK(launch_fill_u32(reinterpret_cast<uint32_t*>(res[j].paged_rows->visit_out), slice_bytes / 4,
                         0x61000000u + uint32_t(j), compute));
      res[j].x_cur = res[j].paged_rows->visit_out;
      res[j].paged_rows->x_cur_obj = res[j].paged_rows->visit_out_obj;
      scope.end_step();
      row_scope.on_step_end(j);
    }
    for (int j = 0; j < 2; ++j) {
      scope.begin_step(FLYX_RES_STEP_HEAD, -1, j, 0);
      row_scope.bind_step(FLYX_RES_STEP_HEAD, -1, j, false, &sub[j]);
      EXPECT(read_u32(res[j].x_cur) == 0x61000000u + uint32_t(j));
      scope.end_step();
      row_scope.on_step_end(j);
    }
  }

  EXPECT(rt.stream_arena_live_bytes() == 0);
  EXPECT(rt.objects().get(rt.find_object_by_key(m.objects[size_t(h0)].key)).host_ptr() == nullptr);
  EXPECT(rt.objects().get(rt.find_object_by_key(m.objects[size_t(h1)].key)).host_ptr() == nullptr);
  EXPECT(rt.host_pool().lent_bytes() == rt.objects().host_scratch_arena_mapped_bytes());  // h0/h1 scratch slices freed; arena stays pre-mapped
  EXPECT(res[0].paged_rows == nullptr && res[1].paged_rows == nullptr);
}

// B2: unified transient arena packs per-step workspace [s, s] alongside streamed weights with zero VMM calls
// during the pass, reclaims temporal slack between streamed peak and workspace peak, and matches walk held_peak.
void test_unified_transient_arena_workspace_and_vmm_zero() {
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();

  using namespace flyx::interfaces;
  ResourceManifest m;
  auto add = [&](const char* name, int layer, uint64_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, layer};
    o.bytes = bytes;
    return m.add_object(std::move(o));
  };
  // Step 0: 2g weight + 1g ws (total 3g + 1g prefetch = 4g); Step 1: 1g weight + 2g ws (total 3g + 2g prefetch = 5g);
  // Step 2: 2g weight + 1g ws (total 3g). Arena packs streamed + workspace together; 0 VMM calls during pass.
  const int w0 = add("L0", 0, 2 * g);
  const int w1 = add("L1", 1, g);
  const int w2 = add("L2", 2, 2 * g);
  auto mk = [&](int v, int obj, uint64_t bytes, uint64_t ws) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "v" + std::to_string(v);
    st.visit = v;
    st.physical_layer = v;
    st.rows = 16;
    st.workspace_carry_bytes = ws;
    st.uses = {{obj, 0, bytes, Access::read, 0, 0, 0, 0}};
    return st;
  };
  m.steps = {mk(0, w0, 2 * g, g), mk(1, w1, g, 2 * g), mk(2, w2, 2 * g, g)};
  m.visits = 3;

  const auto wp = flyx::plan::floor_plan(m);
  flyx::plan::WalkOptions wo;
  wo.held_granule_bytes = g;
  const auto wr = flyx::plan::walk(m, wp, wo);
  EXPECT(wr.valid && wr.stream_arena_bytes == 5 * g && wr.held_peak_bytes == 5 * g);

  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.rows = 16;
  req.pass_rows = 16;
  const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 2 * g, nullptr, &wp);
  rt.load_plan(flat.c_plan());
  EXPECT(rt.simulated_peak_dev_bytes() == wr.held_peak_bytes);
  EXPECT(rt.stream_arena_mapped_bytes() == 5 * g);

  uint32_t *h0 = nullptr, *h1 = nullptr, *h2 = nullptr;
  CK(cudaHostAlloc(&h0, 2 * g, cudaHostAllocDefault));
  CK(cudaHostAlloc(&h1, g, cudaHostAllocDefault));
  CK(cudaHostAlloc(&h2, 2 * g, cudaHostAllocDefault));
  std::memset(h0, 0xA1, 2 * g);
  std::memset(h1, 0xB2, g);
  std::memset(h2, 0xC3, 2 * g);
  const int tid0 = rt.find_object_by_key(flat.objects[0].key);
  const int tid1 = rt.find_object_by_key(flat.objects[1].key);
  const int tid2 = rt.find_object_by_key(flat.objects[2].key);
  rt.objects().bind_external_host(tid0, reinterpret_cast<uint8_t*>(h0), true, 2 * g);
  rt.objects().bind_external_host(tid1, reinterpret_cast<uint8_t*>(h1), true, g);
  rt.objects().bind_external_host(tid2, reinterpret_cast<uint8_t*>(h2), true, 2 * g);

  CudaStream compute;
  compute.create();
  uint8_t* const arena_lo = rt.objects().stream_arena_ptr();
  uint8_t* const arena_hi = arena_lo + rt.stream_arena_mapped_bytes();

  rt.executor().reset_stats();
  {
    PagedPassScope scope(&bm, compute, 16, 0, /*layer_major=*/false, /*active=*/true, /*release_on_exit=*/false);
    EXPECT(scope.plan_active());
    const int tids[3] = {tid0, tid1, tid2};
    const uint32_t want[3] = {0xA1A1A1A1u, 0xB2B2B2B2u, 0xC3C3C3C3u};
    const size_t ws_sz[3] = {g, 2 * g, g};
    for (int s = 0; s < 3; ++s) {
      uint8_t* ws_ptr = scope.begin_step(FLYX_RES_STEP_LAYER, s, 0, ws_sz[s]);
      EXPECT(ws_ptr >= arena_lo && ws_ptr + ws_sz[s] <= arena_hi);
      // Writing to workspace must not corrupt the concurrently live weight object in the same arena.
      CK(launch_fill_u32(reinterpret_cast<uint32_t*>(ws_ptr), ws_sz[s] / 4, 0x55550000u + uint32_t(s), compute));
      uint32_t got = 0;
      CK(cudaMemcpyAsync(&got, rt.objects().current_device_ptr(tids[s]), 4, cudaMemcpyDeviceToHost, compute));
      CK(cudaStreamSynchronize(compute));
      EXPECT(got == want[s]);
      EXPECT(rt.objects().total_mapped_device_bytes() == wr.held_peak_bytes);
      // Requesting more workspace than the manifest step declared throws loudly (no silent fixed-VA fallback).
      EXPECT(throws_type<std::out_of_range>([&] { scope.map_workspace_only(ws_sz[s] + 4096); }));
      scope.end_step();
    }
  }
  EXPECT(rt.executor().stats().vmm.map_calls == 0);
  EXPECT(rt.executor().stats().vmm.unmap_calls == 0);
  EXPECT(rt.executor().stats().vmm.access_calls == 0);
  EXPECT(rt.stream_arena_live_bytes() == 0);
  CK(cudaFreeHost(h0));
  CK(cudaFreeHost(h1));
  CK(cudaFreeHost(h2));
}

// B1 + S1 + S5: direct unaligned row pass acquires only live-root slices and releases dead slices on step exit
// (never whole-segment 13*slice_bytes), S1 throws when max_bank > 0 lacks row objects, and S5 ProbeRowGuard
// refuses inside an active pass and releases partial acquisitions on VA overflow.
void test_direct_unaligned_row_pass_bounded_by_live_roots() {
  flyx_bmodel bm;
  bm.hidden = 256;
  bm.need.max_bank = 6;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;

  // S1: attach() throws when model has max_bank > 0 but no row_result objects are loaded yet.
  {
    CudaStream compute;
    compute.create();
    PagedPassScope scope(&bm, compute, 64, 32, /*layer_major=*/true, /*active=*/true, /*release_on_exit=*/false,
                         nullptr, /*aligned_slices=*/false);
    PagedRowPassScope row_scope(&bm, &scope);
    ResState rs{};
    int f0 = 0, r0 = 64;
    EXPECT(throws_type<std::logic_error>([&] { row_scope.attach(&rs, &f0, &r0, 1); }));
  }

  // Register 13 hidden objects (embed + 12 visits) across 3 unaligned slices [16, 32, 16] = 64 rows.
  using namespace flyx::interfaces;
  const int n_visits = 12;
  const int total_rows = 64;
  const int slice_first[3] = {0, 16, 48};
  const int slice_rows[3] = {16, 32, 16};
  const size_t row_bytes = size_t(bm.hidden) * sizeof(float);
  const size_t seg_bytes = size_t(total_rows) * row_bytes;

  ResourceManifest m;
  auto add_h = [&](const char* name, OwnerKind ok, int idx) {
    ResourceObject o;
    o.name = name;
    o.kind = ObjectKind::row_result;
    o.owner = {ok, idx};
    o.part = 0;
    o.bytes = seg_bytes;
    o.slices = 2;
    return m.add_object(std::move(o));
  };
  add_h("embed", OwnerKind::model, 0);
  for (int v = 0; v < n_visits; ++v) add_h(("v" + std::to_string(v)).c_str(), OwnerKind::visit, v);
  ResourceStep dummy;
  dummy.kind = StepKind::embed;
  dummy.rows = total_rows;
  dummy.uses = {{0, 0, seg_bytes, Access::write, seg_bytes, 0, 0, 0}};
  m.steps = {dummy};
  m.visits = n_visits;

  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.rows = total_rows;
  req.pass_rows = total_rows;
  auto wr = flyx::plan::walk(m, flyx::plan::floor_plan(m));
  auto flat = flyx::plan::flatten_resource_plan(m, wr, req);
  flat.mutable_c_plan()->phase = 2u;  // load-time VA reservation only (no plan-active prefill)
  rt.load_plan(flat.c_plan());

  CudaStream compute;
  compute.create();
  auto read_u32 = [&](const float* dev_ptr) {
    uint32_t val = 0;
    CK(cudaMemcpyAsync(&val, dev_ptr, 4, cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
    return val;
  };

  ResState res[3]{};
  Pass sub[3]{};
  for (int j = 0; j < 3; ++j) {
    sub[j].rows = slice_rows[j];
    sub[j].res = &res[j];
  }

  size_t observed_peak_direct = 0;
  {
    PagedPassScope scope(&bm, compute, total_rows, 32, /*layer_major=*/true, /*active=*/true,
                         /*release_on_exit=*/false, nullptr, /*aligned_slices=*/false);
    PagedRowPassScope row_scope(&bm, &scope);
    EXPECT(!scope.plan_active());
    row_scope.attach(res, slice_first, slice_rows, 3);
    EXPECT(row_scope.rows_active());
    // Must map ZERO bytes upfront at attach() (no whole-segment 13 * seg_bytes blowup).
    EXPECT(row_scope.direct_live_bytes() == 0);

    for (int j = 0; j < 3; ++j) {
      row_scope.bind_step(FLYX_RES_STEP_EMBED, -1, j, false, &sub[j]);
      CK(launch_fill_u32(reinterpret_cast<uint32_t*>(res[j].x_cur), size_t(slice_rows[j]) * bm.hidden,
                         0x70000000u + uint32_t(j), compute));
      row_scope.on_step_end(j);
    }
    for (int v = 0; v < n_visits; ++v) {
      const bool push = (v % 4 == 0);
      for (int j = 0; j < 3; ++j) {
        row_scope.bind_step(FLYX_RES_STEP_LAYER, v, j, false, &sub[j]);
        const uint32_t want_in = (v == 0 ? 0x70000000u : (0x71000000u + uint32_t(v - 1) * 16u)) + uint32_t(j);
        EXPECT(read_u32(res[j].x_cur) == want_in);
        auto* pr = res[j].paged_rows;
        if (push) {
          pr->res_objs[res[j].res_n] = pr->x_cur_obj;
          pr->res_ptrs.ptr[res[j].res_n] = res[j].x_cur;
          ++res[j].res_n;
        }
        CK(launch_fill_u32(reinterpret_cast<uint32_t*>(pr->visit_out), size_t(slice_rows[j]) * bm.hidden,
                           0x71000000u + uint32_t(v) * 16u + uint32_t(j), compute));
        res[j].x_cur = pr->visit_out;
        pr->x_cur_obj = pr->visit_out_obj;
        row_scope.on_step_end(j);
      }
    }
    for (int j = 0; j < 3; ++j) {
      row_scope.bind_step(FLYX_RES_STEP_HEAD, -1, j, false, &sub[j]);
      EXPECT(read_u32(res[j].x_cur) == 0x71000000u + uint32_t(n_visits - 1) * 16u + uint32_t(j));
      row_scope.on_step_end(j);
    }
    observed_peak_direct = row_scope.direct_peak_bytes();
  }
  // 12 visits pushing every 4 => at most 3 bank entries + x_cur + visit_out = 5 live objects (vs 13 whole-segment).
  EXPECT(observed_peak_direct > 0 && observed_peak_direct <= 5 * seg_bytes && observed_peak_direct < 13 * seg_bytes / 2);
  EXPECT(rt.device_pool().lent_bytes() == 0);

  // S5: ProbeRowGuard partial-failure cleanup when requested rows exceed reserved VA.
  {
    ProbeRowGuard guard;
    PagedRowState prs{};
    float* px = nullptr;
    const size_t huge_rows = (rt.device_pool().granule() / row_bytes) * 4;  // exceeds reserved 1-granule VA
    EXPECT(!guard.init(&bm, int(huge_rows), 2, 1, &prs, &px, compute));
    EXPECT(rt.device_pool().lent_bytes() == 0);  // released immediately before returning false, not at ~guard
  }
}

// S2: decode plan publish sim ignores Keep::lent row_result pieces (decode rows live in seq round arena, never
// ObjectTable), so simulated_peak_dev_bytes matches resident weights alone (0 phantom row granules).
void test_decode_sim_skips_phantom_lent_row_granules() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();

  using namespace flyx::interfaces;
  ResourceManifest m;
  ResourceObject w;
  w.name = "L0 dense";
  w.kind = ObjectKind::dense_weights;
  w.owner = {OwnerKind::layer, 0};
  w.bytes = g;
  const int wid = m.add_object(std::move(w));
  std::vector<int> rids;
  for (int i = 0; i < 10; ++i) {
    ResourceObject r;
    r.name = "dec_h" + std::to_string(i);
    r.kind = ObjectKind::row_result;
    r.owner = {OwnerKind::visit, i};
    r.bytes = 9216;
    rids.push_back(m.add_object(std::move(r)));
  }
  ResourceStep s0;
  s0.kind = StepKind::layer;
  s0.visit = 0;
  s0.rows = 1;
  s0.uses.push_back({wid, 0, g, Access::read, 0, 0, 0, 0});
  for (int rid : rids) s0.uses.push_back({rid, 0, 9216, Access::write, 9216, 0, 0, 0});
  m.steps = {s0};

  flyx::plan::WalkPlan wp = flyx::plan::keep_everything(m, flyx::plan::Keep::resident);
  for (int rid : rids) wp.keep[size_t(rid)] = flyx::plan::Keep::lent;
  flyx::plan::WalkOptions wo;
  wo.include_workspace_in_arena = false;
  wo.exclude_decode_lent_rows = true;
  wo.held_granule_bytes = g;
  const auto wr = flyx::plan::walk(m, wp, wo);
  EXPECT(wr.valid && wr.held_peak_bytes == g);

  ManifestRequest req;
  req.phase = ManifestPhase::decode;
  req.round_rows = 1;
  flyx::plan::StreamArenaOptions aopt;
  aopt.include_workspace = false;
  const auto ap = flyx::plan::plan_stream_arena(m, wp, wr, aopt);
  const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp, &ap);
  rt.load_plan(flat.c_plan());
  EXPECT(rt.simulated_peak_dev_bytes() == g);
  EXPECT(rt.simulated_peak_dev_bytes() == wr.held_peak_bytes);
}

void test_workspace_in_arena_flag_and_shape_match() {
  using namespace flyx::interfaces;
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();

  ResourceManifest m;
  ResourceObject w;
  w.name = "w0";
  w.kind = ObjectKind::dense_weights;
  w.owner = {OwnerKind::layer, 0};
  w.bytes = g;
  const int w_id = m.add_object(std::move(w));

  ResourceStep s0;
  s0.kind = StepKind::layer;
  s0.visit = 0;
  s0.rows = 16384;
  s0.workspace_carry_bytes = g;
  s0.uses.push_back({w_id, 0, g, Access::read, 0, 0, 0, 0});
  m.steps = {s0};

  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);

  flyx::plan::WalkOptions wo_uni;
  wo_uni.include_workspace_in_arena = true;
  wo_uni.held_granule_bytes = g;
  const auto wr_uni = flyx::plan::walk(m, wp, wo_uni);
  EXPECT(wr_uni.valid);

  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.order = ManifestOrder::layer_by_layer;
  req.rows = 32768;
  req.sub_rows = 16384;

  flyx::plan::StreamArenaOptions ao_uni;
  ao_uni.include_workspace = true;
  const auto ap_uni = flyx::plan::plan_stream_arena(m, wp, wr_uni, ao_uni);
  const auto flat_uni = flyx::plan::flatten_resource_plan(m, wr_uni, req, 0, nullptr, &wp, &ap_uni);
  rt.load_plan(flat_uni.c_plan());
  EXPECT(rt.workspace_in_arena());
  EXPECT(rt.owns_prefill_workspace_in_arena(32768, 16384));
  EXPECT(!rt.owns_prefill_workspace_in_arena(32768, 8192));
  EXPECT(!rt.owns_prefill_workspace_in_arena(16384, 16384));

  // Separate fixed-VA workspace (include_workspace_in_arena=false) must NOT claim workspace_in_arena.
  flyx::plan::WalkOptions wo_sep;
  wo_sep.include_workspace_in_arena = false;
  wo_sep.held_granule_bytes = g;
  const auto wr_sep = flyx::plan::walk(m, wp, wo_sep);
  EXPECT(wr_sep.valid);
  flyx::plan::StreamArenaOptions ao_sep;
  ao_sep.include_workspace = false;
  const auto ap_sep = flyx::plan::plan_stream_arena(m, wp, wr_sep, ao_sep);
  const auto flat_sep = flyx::plan::flatten_resource_plan(m, wr_sep, req, 0, nullptr, &wp, &ap_sep);
  rt.load_plan(flat_sep.c_plan());
  EXPECT(!rt.workspace_in_arena());
  EXPECT(!rt.owns_prefill_workspace_in_arena(32768, 16384));
}

// Persistent stage ring reuse, warm dev_pool retention across decode->prefill, and tail-of-pass async
// decode-resident weight preload strictly within idle VRAM headroom (zero extra cuMemCreate), started only by the pass
// the plan returns to decode after (PagedPassScope's return_to_decode, ABI 112).
enum class TailCase {
  passes,  // a prompt's passes: the earlier ones start no preload, the last one does
  stale,   // a preload left by a pass that never reached its decode publish is dropped by the next pass
  abort,   // a pass that throws mid-step leaves no preload behind, and the next passes run as before
};

void run_tail_decode_preload(TailCase tail_case) {
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();
  const size_t w_bytes = 2 * g;  // 4 MiB per layer

  using namespace flyx::interfaces;
  auto make_manifest = [&](ManifestPhase phase) {
    ResourceManifest m;
    for (int L = 0; L < 3; ++L) {
      ResourceObject o;
      o.name = "layer " + std::to_string(L) + " dense";
      o.kind = ObjectKind::dense_weights;
      o.owner = {OwnerKind::layer, L};
      o.part = 0;
      o.bytes = w_bytes;
      m.add_object(std::move(o));
    }
    m.visits = 3;
    for (int L = 0; L < 3; ++L) {
      ResourceStep st;
      st.kind = StepKind::layer;
      st.visit = L;
      st.physical_layer = L;
      st.rows = (phase == ManifestPhase::decode) ? 1 : 16;
      st.uses.push_back({L, 0, w_bytes, Access::read, 0, 0, 0, 0});
      m.steps.push_back(std::move(st));
    }
    return m;
  };

  // 1. Publish decode plan (phase 1): all 3 layers resident -> dev_pool_ creates 6g handles.
  const ResourceManifest dec_m = make_manifest(ManifestPhase::decode);
  const auto dec_wp = flyx::plan::keep_everything(dec_m, flyx::plan::Keep::resident);
  flyx::plan::WalkOptions dec_wo;
  dec_wo.include_workspace_in_arena = false;
  dec_wo.held_granule_bytes = g;
  const auto dec_wr = flyx::plan::walk(dec_m, dec_wp, dec_wo);
  EXPECT(dec_wr.valid);
  ManifestRequest dec_req;
  dec_req.phase = ManifestPhase::decode;
  dec_req.round_rows = 1;
  flyx::plan::StreamArenaOptions dec_ao;
  dec_ao.include_workspace = false;
  const auto dec_ap = flyx::plan::plan_stream_arena(dec_m, dec_wp, dec_wr, dec_ao);
  const auto dec_flat = flyx::plan::flatten_resource_plan(dec_m, dec_wr, dec_req, 0, nullptr, &dec_wp, &dec_ap);
  rt.load_plan(dec_flat.c_plan());
  EXPECT(rt.device_pool().created_bytes() == 6 * g);
  EXPECT(rt.last_decode_resident_holds().size() == 3);

  // Bind pageable host slabs with distinct byte patterns for all 3 layers.
  std::vector<std::vector<uint8_t>> host_slabs(3, std::vector<uint8_t>(w_bytes, 0));
  std::vector<int> tids(3, -1);
  std::vector<uint8_t*> dummy_ptrs(3, nullptr);
  std::vector<PagedDenseTestBinding> dense_descs;
  for (int L = 0; L < 3; ++L) {
    std::memset(host_slabs[size_t(L)].data(), 0xA0 + L, w_bytes);
    tids[size_t(L)] = rt.find_object_by_key(dec_m.objects[size_t(L)].key);
    EXPECT(tids[size_t(L)] >= 0);
    rt.objects().bind_external_host(tids[size_t(L)], host_slabs[size_t(L)].data(), true, w_bytes);
    rt.objects().set_host_pageable(tids[size_t(L)], true);
    PagedDenseTestBinding d;
    d.tid = tids[size_t(L)];
    d.kind = int(ObjectClass::dense_weights);
    d.layer_index = L;
    d.packed_bytes = w_bytes;
    d.target_ptr = &dummy_ptrs[size_t(L)];
    d.gpu_accessible = false;
    dense_descs.push_back(d);
  }
  install_paged_weight_bindings_for_test(&bm, dense_descs, {});

  // 2. Publish prefill plan (phase 0): all 3 layers streamed from pageable slabs, arena = 4g -> 2g idle headroom.
  const ResourceManifest pre_m = make_manifest(ManifestPhase::prefill);
  flyx::plan::WalkPlan pre_wp = flyx::plan::floor_plan(pre_m);
  pre_wp.pull_ahead = 1;
  pre_wp.stage_ahead = 1;
  pre_wp.host_pageable.assign(3, 1);
  flyx::plan::WalkOptions pre_wo;
  pre_wo.include_workspace_in_arena = true;
  pre_wo.held_granule_bytes = g;
  const auto pre_wr = flyx::plan::walk(pre_m, pre_wp, pre_wo);
  EXPECT(pre_wr.valid);
  ManifestRequest pre_req;
  pre_req.phase = ManifestPhase::prefill;
  pre_req.rows = 16;
  pre_req.pass_rows = 16;
  flyx::plan::StreamArenaOptions pre_ao;
  pre_ao.include_workspace = true;
  const auto pre_ap = flyx::plan::plan_stream_arena(pre_m, pre_wp, pre_wr, pre_ao);
  const auto pre_flat = flyx::plan::flatten_resource_plan(pre_m, pre_wr, pre_req, 0, nullptr, &pre_wp, &pre_ap);
  rt.load_plan(pre_flat.c_plan());
  // Shared pre-mapped phase pool sized to max(prefill 4g, decode 6g) = 6g using dev_pool_'s warm handles (0 creates).
  // [0, 4g) is prefill's streaming arena; [4g, 6g) is the disjoint high zone holding w2 without ever overlapping prefill.
  EXPECT(rt.device_pool().created_bytes() == 6 * g);
  EXPECT(rt.stream_arena_mapped_bytes() == 6 * g);
  EXPECT(rt.shared_pool_prefill_end_bytes() == 4 * g);
  EXPECT(rt.shared_pool_decode_end_bytes() == 6 * g);
  const size_t ring_bytes = rt.executor().stage_ring_bytes();
  EXPECT(ring_bytes > 0);

  CudaStream compute;
  compute.create();
  // One pass of the plan over the 3 layers (each read back as streamed); `return_to_decode`: the plan returns to the
  // decode layout after it.  The default (no argument) is a probe's or calibration's pass: it never returns.
  auto run_pass = [&](bool return_to_decode) {
    PagedPassScope scope(&bm, compute, 16, 0, /*layer_major=*/false, /*active=*/true, /*release_on_exit=*/true,
                         /*seq=*/nullptr, /*aligned_slices=*/true, return_to_decode);
    EXPECT(scope.plan_active());
    for (int L = 0; L < 3; ++L) {
      scope.begin_step(FLYX_RES_STEP_LAYER, L, 0, 0);
      scope.issue_next_pull();
      EXPECT(read_device_u32(dummy_ptrs[size_t(L)]) == (uint32_t(0xA0 + L) * 0x01010101u));
      scope.end_step();
    }
  };
  // The same-shape publish takes its fast path unless a preload is held (plan_changes_paged_weights): what it says
  // before any pass, which a pass that does not return to decode must leave as it was.
  const bool same_shape_changes = plan_changes_paged_weights(&bm, pre_flat.c_plan());

  if (tail_case == TailCase::stale) {
    // A last pass's preload, and then (its request ended before the decode publish) another prompt's first pass:
    // the preload is dropped before that pass binds the arena, its copy never committed as valid.
    run_pass(true);
    EXPECT(plan_changes_paged_weights(&bm, pre_flat.c_plan()));  // a held preload: no fast path
    run_pass(false);
    EXPECT(plan_changes_paged_weights(&bm, pre_flat.c_plan()) == same_shape_changes);
    drain_paged_weight_streams(&bm);
    EXPECT(!rt.is_pool_contents_valid(tids[2], w_bytes));
    run_pass(true);
    drain_paged_weight_streams(&bm);
    EXPECT(rt.is_pool_contents_valid(tids[2], w_bytes));
    EXPECT(read_device_u32(rt.decode_pool_ptr(tids[2])) == 0xA2A2A2A2u);
    return;
  }
  if (tail_case == TailCase::abort) {
    // A last pass that throws after its first step (a refusal or a cancel inside the pass): the scope's exit cancels
    // the preload with the pass (the same sync and release as before), and nothing of it is committed.
    bool threw = false;
    try {
      PagedPassScope scope(&bm, compute, 16, 0, /*layer_major=*/false, /*active=*/true, /*release_on_exit=*/true,
                           /*seq=*/nullptr, /*aligned_slices=*/true, /*return_to_decode=*/true);
      EXPECT(scope.plan_active());
      scope.begin_step(FLYX_RES_STEP_LAYER, 0, 0, 0);
      scope.issue_next_pull();
      throw std::runtime_error("pass stopped mid-step");
    } catch (const std::runtime_error&) {
      threw = true;
    }
    EXPECT(threw);
    EXPECT(!rt.executor().in_pass());
    EXPECT(plan_changes_paged_weights(&bm, pre_flat.c_plan()) == same_shape_changes);
    drain_paged_weight_streams(&bm);
    EXPECT(!rt.is_pool_contents_valid(tids[2], w_bytes));
    run_pass(false);
    drain_paged_weight_streams(&bm);
    EXPECT(!rt.is_pool_contents_valid(tids[2], w_bytes));
    run_pass(true);
    drain_paged_weight_streams(&bm);
    EXPECT(rt.is_pool_contents_valid(tids[2], w_bytes));
    EXPECT(read_device_u32(rt.decode_pool_ptr(tids[2])) == 0xA2A2A2A2u);
    return;
  }

  // 2a. A 3-pass prompt's first two passes (another prefill pass follows each), and a probe's pass (the default):
  // none starts a preload, so high-zone w2 stays unloaded, and nothing held denies the same-shape fast path.
  run_pass(false);
  run_pass(false);
  {
    PagedPassScope probe(&bm, compute, 16, 0, /*layer_major=*/false, /*active=*/true, /*release_on_exit=*/true);
    EXPECT(probe.plan_active());
    for (int L = 0; L < 3; ++L) {
      probe.begin_step(FLYX_RES_STEP_LAYER, L, 0, 0);
      probe.issue_next_pull();
      probe.end_step();
    }
  }
  EXPECT(plan_changes_paged_weights(&bm, pre_flat.c_plan()) == same_shape_changes);
  drain_paged_weight_streams(&bm);
  EXPECT(!rt.is_pool_contents_valid(tids[2], w_bytes));

  // 2b. Its last pass: high-zone w2 ([4g, 6g)) is preloaded asynchronously into the shared phase pool with zero VMM
  // and zero extra cuMemCreate, and the stage ring stayed persistent after finish_pass.
  run_pass(true);
  EXPECT(rt.executor().stage_ring_bytes() == ring_bytes);
  EXPECT(rt.device_pool().created_bytes() == 6 * g);
  drain_paged_weight_streams(&bm);
  EXPECT(rt.is_pool_contents_valid(tids[2], w_bytes));
  EXPECT(read_device_u32(rt.decode_pool_ptr(tids[2])) == 0xA2A2A2A2u);

  // 3. Back-to-back prefill pass without decode publish keeps high-zone w2 valid (zero re-copy, zero VMM).
  run_pass(true);
  EXPECT(rt.executor().stage_ring_bytes() == ring_bytes);
  drain_paged_weight_streams(&bm);
  EXPECT(rt.is_pool_contents_valid(tids[2], w_bytes));
  EXPECT(read_device_u32(rt.decode_pool_ptr(tids[2])) == 0xA2A2A2A2u);

  // 4. Subsequent decode publish performs ZERO VMM calls (0 maps, 0 unmaps, 0 access, 0 creates) and preserves w2!
  rt.reset_load_vmm_stats();
  rt.load_plan(dec_flat.c_plan());
  EXPECT(rt.device_pool().created_bytes() == 6 * g);
  EXPECT(rt.load_vmm_stats().create_calls == 0);
  EXPECT(rt.load_vmm_stats().map_granules == 0);
  EXPECT(rt.load_vmm_stats().unmap_granules == 0);
  EXPECT(rt.load_vmm_stats().access_granules == 0);
  EXPECT(rt.is_pool_contents_valid(tids[2], w_bytes));
  EXPECT(read_device_u32(rt.resident_device_ptr(tids[2])) == 0xA2A2A2A2u);
}

void test_persistent_stage_ring_and_tail_decode_preload() { run_tail_decode_preload(TailCase::passes); }
void test_tail_decode_preload_stale_dropped_before_pass() { run_tail_decode_preload(TailCase::stale); }
void test_tail_decode_preload_aborted_pass() { run_tail_decode_preload(TailCase::abort); }

// ABI 107 (phase 4): decode-layout prewarm & resident-hold seed prewarms dev_pool_ to decode's granule peak and
// populates last_decode_resident_holds_ WITHOUT mapping any decode objects or disturbing an active plan.
void test_phase4_decode_seed_prewarms_without_mapping() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();

  using namespace flyx::interfaces;
  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, int idx, size_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {OwnerKind::layer, idx};
    o.bytes = bytes;
    return m.add_object(o);
  };
  const int w0 = add("L0_w", ObjectKind::dense_weights, 0, 2 * g);
  const int w1 = add("L1_w", ObjectKind::dense_weights, 1, 2 * g);
  const int w2 = add("L2_w", ObjectKind::dense_weights, 2, 2 * g);
  for (int L = 0; L < 3; ++L) {
    ResourceStep s;
    s.kind = StepKind::layer;
    s.visit = L;
    s.physical_layer = L;
    s.uses.push_back({L == 0 ? w0 : (L == 1 ? w1 : w2), 0, 2 * g, Access::read, 0, 0, 0, 0});
    m.steps.push_back(s);
  }
  m.visits = 3;

  // 1. Phase-2 VA reservation (0 mapped, 0 created).
  flyx::plan::WalkPlan wp_load = flyx::plan::floor_plan(m);
  const auto wr_load = flyx::plan::walk(m, wp_load);
  EXPECT(wr_load.valid);
  ManifestRequest req_load;
  req_load.phase = ManifestPhase::prefill;
  req_load.rows = 16;
  req_load.pass_rows = 16;
  auto flat_load = flyx::plan::flatten_resource_plan(m, wr_load, req_load, 0, nullptr, &wp_load);
  flat_load.mutable_c_plan()->phase = 2u;
  rt.load_plan(flat_load.c_plan());
  EXPECT(rt.device_pool().created_bytes() == 0);
  EXPECT(rt.objects().total_mapped_device_bytes() == 0);
  EXPECT(rt.last_decode_resident_holds().empty());

  // 2. Phase-4 decode seed: all 3 weights resident (6g). Must prewarm dev_pool_ to 6g and populate
  //    last_decode_resident_holds_ (3 weights) while mapping 0 device bytes and leaving plan_phase == 2.
  flyx::plan::WalkPlan wp_dec = flyx::plan::floor_plan(m);
  wp_dec.keep[size_t(w0)] = flyx::plan::Keep::resident;
  wp_dec.keep[size_t(w1)] = flyx::plan::Keep::resident;
  wp_dec.keep[size_t(w2)] = flyx::plan::Keep::resident;
  const auto wr_dec = flyx::plan::walk(m, wp_dec);
  EXPECT(wr_dec.valid);
  ManifestRequest req_dec;
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = 1;
  req_dec.pass_rows = 1;
  auto flat_dec = flyx::plan::flatten_resource_plan(m, wr_dec, req_dec, 0, nullptr, &wp_dec);
  flyx_resource_plan seed_plan = *flat_dec.c_plan();
  seed_plan.phase = 4u;
  rt.reset_load_vmm_stats();
  rt.load_plan(&seed_plan);
  EXPECT(rt.device_pool().created_bytes() == 6 * g);
  EXPECT(rt.objects().total_mapped_device_bytes() == 0);
  EXPECT(rt.resident_pieces().empty());
  EXPECT(rt.last_decode_resident_holds().size() == 3);
  EXPECT(rt.plan_phase() == 2u);
  EXPECT(rt.load_vmm_stats().map_calls == 0);
}

// Shared pre-mapped phase pool: session-resident objects keep fixed VAs across both phases; phase-switching objects
// (prefill-only resident, decode-only weights, decode-only KV) share one pre-mapped pool sized to max(prefill, decode)
// so prefill <-> decode transitions perform zero VMM calls and high-zone decode weights survive prefill untouched.
void test_shared_phase_pool_zero_vmm_and_high_zone_preserve() {
  using namespace flyx::interfaces;
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();

  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx, int part, size_t bytes, bool pers = false) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, idx};
    o.part = part;
    o.bytes = bytes;
    o.persistent = pers;
    return m.add_object(o);
  };
  const int w_sess = add("w_sess", ObjectKind::dense_weights, OwnerKind::layer, 0, 0, g);
  const int w_pre  = add("w_pre_only", ObjectKind::head_weights, OwnerKind::model, 0, 0, g);
  const int w_d0   = add("w_d0", ObjectKind::dense_weights, OwnerKind::layer, 1, 0, 2 * g);
  const int w_d1   = add("w_d1", ObjectKind::dense_weights, OwnerKind::layer, 2, 0, 2 * g);
  const int w_d2   = add("w_d2", ObjectKind::dense_weights, OwnerKind::layer, 3, 0, 2 * g);
  const int kv_dec = add("kv_dec", ObjectKind::kv_exact, OwnerKind::visit, 0, 0, g / 2, true);
  m.visits = 4;
  for (int i = 0; i < 4; ++i) {
    ResourceStep s;
    s.kind = StepKind::layer;
    s.visit = i;
    s.physical_layer = i;
    s.rows = 16;
    const int wid = (i == 0) ? w_sess : (i == 1 ? w_d0 : (i == 2 ? w_d1 : w_d2));
    s.uses.push_back({wid, 0, m.objects[size_t(wid)].bytes, Access::read, 0, 0, 0, 0});
    if (i == 0) s.uses.push_back({kv_dec, 0, g / 2, Access::write, 0, 0, 0, 0});
    if (i == 3) s.uses.push_back({w_pre, 0, g, Access::read, 0, 0, 0, 0});
    m.steps.push_back(s);
  }

  // 1. Phase-2 load reservation (w_sess marked session-resident).
  flyx::plan::WalkPlan wp_load = flyx::plan::floor_plan(m);
  wp_load.keep[size_t(w_sess)] = flyx::plan::Keep::resident;
  const auto wr_load = flyx::plan::walk(m, wp_load);
  EXPECT(wr_load.valid);
  ManifestRequest req_pre;
  req_pre.phase = ManifestPhase::prefill;
  req_pre.rows = 16;
  req_pre.pass_rows = 16;
  auto flat_load = flyx::plan::flatten_resource_plan(m, wr_load, req_pre, 0, nullptr, &wp_load);
  flat_load.mutable_c_plan()->phase = 2u;
  rt.load_plan(flat_load.c_plan());

  // 2. Phase-4 decode seed: w_sess + kv_dec (0.5g) + w_d0..w_d2 (6g) resident -> decode pool = 6.5g -> 7g mapped.
  flyx::plan::WalkPlan wp_dec = flyx::plan::floor_plan(m);
  wp_dec.keep[size_t(w_sess)] = flyx::plan::Keep::resident;
  wp_dec.keep[size_t(w_d0)] = flyx::plan::Keep::resident;
  wp_dec.keep[size_t(w_d1)] = flyx::plan::Keep::resident;
  wp_dec.keep[size_t(w_d2)] = flyx::plan::Keep::resident;
  wp_dec.keep[size_t(kv_dec)] = flyx::plan::Keep::resident;
  wp_dec.keep[size_t(w_pre)] = flyx::plan::Keep::host_read;
  const auto wr_dec = flyx::plan::walk(m, wp_dec);
  EXPECT(wr_dec.valid);
  ManifestRequest req_dec;
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = 1;
  req_dec.pass_rows = 1;
  auto flat_dec = flyx::plan::flatten_resource_plan(m, wr_dec, req_dec, 0, nullptr, &wp_dec);
  flyx_resource_plan seed = *flat_dec.c_plan();
  seed.phase = 4u;
  rt.load_plan(&seed);
  EXPECT(rt.has_shared_phase_pool());
  EXPECT(rt.objects().total_mapped_device_bytes() == 0);

  // Bind host slabs for all weights so bind_paged_weights can populate them.
  std::vector<std::vector<uint8_t>> host_slabs(5);
  const int w_oids[5] = {w_sess, w_pre, w_d0, w_d1, w_d2};
  std::vector<uint8_t*> dummy_ptrs(5, nullptr);
  std::vector<PagedDenseTestBinding> dense_descs;
  for (int i = 0; i < 5; ++i) {
    const size_t nb = m.objects[size_t(w_oids[i])].bytes;
    host_slabs[size_t(i)].assign(nb, uint8_t(0xB0 + i));
    const int tid = rt.find_object_by_key(m.objects[size_t(w_oids[i])].key);
    EXPECT(tid >= 0);
    rt.objects().bind_external_host(tid, host_slabs[size_t(i)].data(), true, nb);
    rt.objects().set_host_pageable(tid, true);
    PagedDenseTestBinding d;
    d.tid = tid;
    d.kind = int(m.objects[size_t(w_oids[i])].kind);
    d.layer_index = i;
    d.packed_bytes = nb;
    d.target_ptr = &dummy_ptrs[size_t(i)];
    d.gpu_accessible = false;
    dense_descs.push_back(d);
  }
  install_paged_weight_bindings_for_test(&bm, dense_descs, {});

  // 3. Load-time Phase-0 prefill: w_sess fixed VA (1g), w_pre in shared pool after stream_arena (4g -> prefill_end=5g);
  //    shared pool sized once to max(5g, 6.5g) = 7g; total mapped = 1g fixed + 7g pool = 8g!
  flyx::plan::WalkPlan wp_pre = flyx::plan::floor_plan(m);
  wp_pre.keep[size_t(w_sess)] = flyx::plan::Keep::resident;
  wp_pre.keep[size_t(w_pre)] = flyx::plan::Keep::resident;
  wp_pre.pull_ahead = 1;
  flyx::plan::WalkOptions wo_pre;
  wo_pre.include_workspace_in_arena = true;
  wo_pre.held_granule_bytes = g;
  const auto wr_pre = flyx::plan::walk(m, wp_pre, wo_pre);
  EXPECT(wr_pre.valid);
  flyx::plan::StreamArenaOptions ao_pre;
  ao_pre.include_workspace = true;
  const auto ap_pre = flyx::plan::plan_stream_arena(m, wp_pre, wr_pre, ao_pre);
  const auto flat_pre = flyx::plan::flatten_resource_plan(m, wr_pre, req_pre, 0, nullptr, &wp_pre, &ap_pre);
  rt.load_plan(flat_pre.c_plan());
  bind_paged_weights(&bm);

  const int tid_sess = rt.find_object_by_key(m.objects[size_t(w_sess)].key);
  const int tid_pre  = rt.find_object_by_key(m.objects[size_t(w_pre)].key);
  const int tid_d2   = rt.find_object_by_key(m.objects[size_t(w_d2)].key);
  const int tid_kv   = rt.find_object_by_key(m.objects[size_t(kv_dec)].key);
  const uint8_t* sess_ptr_p0 = rt.resident_device_ptr(tid_sess);
  EXPECT(sess_ptr_p0 == rt.objects().get(tid_sess).fixed_device_ptr());
  EXPECT(rt.is_pool_resident_object(tid_pre));
  EXPECT(rt.stream_arena_mapped_bytes() == 7 * g);
  EXPECT(rt.objects().total_mapped_device_bytes() == 8 * g);
  // w_d2 sits at [4.5g, 6.5g) vs prefill_end; check any high-zone weights were pre-populated at load.
  for (const auto& hz : rt.high_zone_decode_pool_weights()) {
    EXPECT(rt.is_pool_contents_valid(hz.tid, hz.bytes));
  }
  EXPECT(read_device_u32(rt.resident_device_ptr(tid_sess)) == 0xB0B0B0B0u);
  EXPECT(read_device_u32(rt.resident_device_ptr(tid_pre)) == 0xB1B1B1B1u);

  // 4. Phase-0 -> Phase-1 -> Phase-0 -> Phase-1: ZERO VMM calls on every transition; w_sess keeps exact address!
  rt.reset_load_vmm_stats();
  rt.load_plan(flat_dec.c_plan());
  bind_paged_weights(&bm);
  EXPECT(rt.load_vmm_stats().map_granules == 0 && rt.load_vmm_stats().unmap_granules == 0 &&
         rt.load_vmm_stats().access_granules == 0 && rt.load_vmm_stats().create_calls == 0);
  EXPECT(rt.resident_device_ptr(tid_sess) == sess_ptr_p0);
  EXPECT(rt.is_pool_resident_object(tid_d2));
  EXPECT(rt.is_pool_resident_object(tid_kv));
  EXPECT(read_device_u32(rt.resident_device_ptr(tid_d2)) == 0xB4B4B4B4u);
  const uint8_t* d2_ptr_dec1 = rt.resident_device_ptr(tid_d2);
  const uint8_t* kv_ptr_dec1 = rt.resident_device_ptr(tid_kv);

  rt.load_plan(flat_pre.c_plan());
  bind_paged_weights(&bm);
  rt.load_plan(flat_dec.c_plan());
  bind_paged_weights(&bm);
  EXPECT(rt.load_vmm_stats().map_granules == 0 && rt.load_vmm_stats().unmap_granules == 0 &&
         rt.load_vmm_stats().access_granules == 0 && rt.load_vmm_stats().create_calls == 0);
  EXPECT(rt.resident_device_ptr(tid_sess) == sess_ptr_p0);
  EXPECT(rt.resident_device_ptr(tid_d2) == d2_ptr_dec1);
  EXPECT(rt.resident_device_ptr(tid_kv) == kv_ptr_dec1);
  EXPECT(read_device_u32(rt.resident_device_ptr(tid_d2)) == 0xB4B4B4B4u);
}

// M1: Unified PageablePool + 256B-packed Pinned/Pageable host arenas (zero 2 MiB rounding waste on G=1 experts,
// coalesced multi-granule VMM H2D pull, immediate granule return on release, and atomic pinned <-> pageable retier).
void test_m1_pageable_pool_and_packed_tier_arenas() {
  const size_t gran = vmm::granularity(/*host=*/true, 0);
  int64_t pageable_cb_bytes = 0;
  PageablePool pageable_pool(gran, /*cap_bytes=*/64 * gran,
                             [&](int64_t d) { pageable_cb_bytes += d; });

  // 1. Standalone block acquire / cap enforcement / give_back / trim.
  {
    std::vector<uint8_t*> blks;
    pageable_pool.acquire_blocks(3, &blks);
    EXPECT(blks.size() == 3);
    EXPECT(pageable_pool.lent_bytes() == 3 * gran);
    EXPECT(pageable_pool.created_bytes() == 3 * gran);
    EXPECT(pageable_cb_bytes == int64_t(3 * gran));
    for (size_t i = 0; i < blks.size(); ++i) std::memset(blks[i], int(0x30 + i), 4096);
    pageable_pool.give_back(blks);
    EXPECT(blks.empty());
    EXPECT(pageable_pool.lent_bytes() == 0);
    EXPECT(pageable_pool.free_bytes() == 3 * gran);
    pageable_pool.trim(0);
    EXPECT(pageable_pool.created_bytes() == 0 && pageable_pool.free_bytes() == 0 && pageable_cb_bytes == 0);
  }

  // 2. Eight 4.27 MiB expert_group objects packed in PinnedHostArena: 8 * 4.27 MiB = 34.16 MiB -> 18 granules (36 MiB)
  //    instead of 8 * 6 MiB = 48 MiB, strictly contiguous, and pulled in ONE coalesced cudaMemcpyAsync across granules.
  {
    PagePool dev_pool(/*host=*/false);
    PagePool host_pool(/*host=*/true);
    ObjectTable table(dev_pool, host_pool, /*register_audit=*/false, &pageable_pool);

    const size_t exp_bytes = (size_t(4) << 20) + (size_t(280) << 10);  // 4.27 MiB, 256B-aligned
    EXPECT((exp_bytes % 256u) == 0);
    std::vector<int> exp_ids;
    for (int e = 0; e < 8; ++e) {
      ObjectDesc d;
      d.name = "m1_exp_" + std::to_string(e);
      d.kind = ObjectClass::expert_group;
      d.owner_kind = FLYX_RES_OWNER_LAYER;
      d.owner_index = 0;
      d.part = e;
      d.expert_first = uint32_t(e);
      d.expert_count = 1;
      d.bytes = exp_bytes;
      d.va_bytes = exp_bytes;
      exp_ids.push_back(table.add_object(d));
    }

    for (int e = 0; e < 8; ++e) {
      table.ensure_host_backing(exp_ids[size_t(e)], exp_bytes, HostTier::pinned);
      auto& rec = table.get(exp_ids[size_t(e)]);
      EXPECT(rec.host_tier == HostTier::pinned && rec.is_tier_arena_backed());
      std::memset(rec.host_ptr(), int(0xA0 + e), exp_bytes);
      table.add_host_valid_range(exp_ids[size_t(e)], 0, exp_bytes);
    }

    const size_t total_packed = 8 * exp_bytes;
    const size_t expected_granules = (total_packed + gran - 1) / gran;
    EXPECT(host_pool.lent_bytes() == expected_granules * gran);  // 36 MiB, NOT 48 MiB
    for (int e = 1; e < 8; ++e) {
      const auto& prev = table.get(exp_ids[size_t(e - 1)]);
      const auto& cur = table.get(exp_ids[size_t(e)]);
      EXPECT(cur.host_ptr() == prev.host_ptr() + exp_bytes);
      EXPECT(cur.host_alloc_base() == prev.host_alloc_base());
    }

    // Pull all 8 packed experts into streaming arena in ONE coalesced cudaMemcpyAsync across 18 VMM handles!
    table.ensure_stream_arena(total_packed);
    StepExecutor exec(table);
    std::vector<StepPiece> pull_pieces;
    for (int e = 0; e < 8; ++e) {
      pull_pieces.push_back({exp_ids[size_t(e)], 0, exp_bytes, 0, size_t(e) * exp_bytes, /*copy_group=*/7});
    }
    exec.issue_pull(pull_pieces, nullptr);
    EXPECT(exec.stats().pull_ops == 1);
    EXPECT(exec.stats().pull_pieces == 8);
    EXPECT(exec.stats().h2d_bytes == total_packed);

    std::vector<uint8_t> verify(4096);
    for (int e = 0; e < 8; ++e) {
      uint8_t* dev_p = table.current_device_ptr(exp_ids[size_t(e)], 0, exp_bytes);
      CK(cudaMemcpy(verify.data(), dev_p, verify.size(), cudaMemcpyDeviceToHost));
      EXPECT(verify[0] == uint8_t(0xA0 + e) && verify.back() == uint8_t(0xA0 + e));
      CK(cudaMemcpy(verify.data(), dev_p + exp_bytes - verify.size(), verify.size(), cudaMemcpyDeviceToHost));
      EXPECT(verify[0] == uint8_t(0xA0 + e) && verify.back() == uint8_t(0xA0 + e));
    }
    table.clear_all_arena_bindings();

    // Retier experts 0..3 pinned -> pageable and verify byte-exact copy + pinned granules reclaimed!
    const size_t pinned_before = host_pool.lent_bytes();
    for (int e = 0; e < 4; ++e) {
      table.retier_host_backing(exp_ids[size_t(e)], HostTier::pageable);
      const auto& rec = table.get(exp_ids[size_t(e)]);
      EXPECT(rec.host_tier == HostTier::pageable && rec.host_pageable == true);
      EXPECT(rec.host_range_valid(0, exp_bytes));
      EXPECT(rec.host_ptr()[0] == uint8_t(0xA0 + e) && rec.host_ptr()[exp_bytes - 1] == uint8_t(0xA0 + e));
    }
    EXPECT(host_pool.lent_bytes() < pinned_before);
    EXPECT(pageable_pool.lent_bytes() == ((4 * exp_bytes + gran - 1) / gran) * gran);

    // Retier expert 0 back pageable -> pinned and verify bytes survive round-trip.
    table.retier_host_backing(exp_ids[0], HostTier::pinned);
    EXPECT(table.get(exp_ids[0]).host_tier == HostTier::pinned);
    EXPECT(table.get(exp_ids[0]).host_ptr()[0] == 0xA0 && table.get(exp_ids[0]).host_ptr()[exp_bytes - 1] == 0xA0);

    // Release all host backing and verify both pools return to 0 lent bytes.
    for (int id : exp_ids) table.release_host_backing(id);
    EXPECT(host_pool.lent_bytes() == 0);
    EXPECT(pageable_pool.lent_bytes() == 0);
    EXPECT(pageable_pool.created_bytes() == 0);
    EXPECT(pageable_cb_bytes == 0);
    table.release_all_device();
  }
}

// M1: Pageable kv_exact write-back (GPU -> async pinned bounce -> PageablePool) followed by stage -> H2D pull
// round-trip verifying zero pinned KV pool usage and 100% bit-exact persistence.
void test_m1_pageable_kv_writeback_stage_pull_and_reload() {
  const size_t gran = vmm::granularity(/*host=*/true, 0);
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  PageablePool pageable_pool(gran);
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false, &pageable_pool);

  const size_t kv_bytes = size_t(3) << 20;  // 3 MiB (1.5 granules)
  ObjectDesc d;
  d.name = "m1_pageable_kv";
  d.kind = ObjectClass::kv_exact;
  d.owner_kind = FLYX_RES_OWNER_VISIT;
  d.owner_index = 0;
  d.part = 0;
  d.bytes = kv_bytes;
  d.va_bytes = kv_bytes;
  d.persistent = true;
  d.host_pageable = true;
  const int kv_id = table.add_object(d);

  table.ensure_stream_arena(kv_bytes);

  StepLists lists;
  lists.pull_ahead = 1;
  lists.stage_ahead = 1;
  StepEntry s0;
  s0.kind = FLYX_RES_STEP_LAYER;
  s0.visit = 0;
  s0.allocate.push_back({kv_id, 0, kv_bytes, 0, 0, -1});
  s0.write_back.push_back({kv_id, 0, kv_bytes, 0, 0, -1});
  s0.release.push_back({kv_id, 0, kv_bytes, 0, 0, -1});

  StepEntry s1;
  s1.kind = FLYX_RES_STEP_LAYER;
  s1.visit = 1;
  s1.stage.push_back({kv_id, 0, kv_bytes, 0, kNoArenaOffset, -1});
  s1.pull_for_next.push_back({kv_id, 0, kv_bytes, 0, 0, -1});

  StepEntry s2;
  s2.kind = FLYX_RES_STEP_LAYER;
  s2.visit = 2;
  s2.release.push_back({kv_id, 0, kv_bytes, 0, 0, -1});

  lists.steps = {s0, s1, s2};

  cudaStream_t comp_st = nullptr;
  CK(cudaStreamCreateWithFlags(&comp_st, cudaStreamNonBlocking));
  std::vector<uint8_t> pattern(kv_bytes);
  for (size_t i = 0; i < kv_bytes; ++i) pattern[i] = uint8_t((i * 131u + 17u) & 0xFFu);

  StepExecutor exec(table);
  exec.start_pass(lists, comp_st);

  // Step 0: write pattern into GPU arena, write_back to PageablePool (async bounce), release.
  exec.begin_step(0);
  uint8_t* dev_w = table.current_device_ptr(kv_id, 0, kv_bytes);
  CK(cudaMemcpyAsync(dev_w, pattern.data(), kv_bytes, cudaMemcpyHostToDevice, comp_st));
  exec.end_step(0);

  // Step 1: stage from PageablePool (syncs & flushes Step 0's bounce WB) and pull into GPU arena for Step 2.
  exec.begin_step(1);
  exec.end_step(1);

  // Step 2: wait for staged H2D pull from PageablePool and verify every byte on GPU!
  exec.begin_step(2);
  uint8_t* dev_r = table.current_device_ptr(kv_id, 0, kv_bytes);
  std::vector<uint8_t> got(kv_bytes, 0);
  CK(cudaMemcpyAsync(got.data(), dev_r, kv_bytes, cudaMemcpyDeviceToHost, comp_st));
  CK(cudaStreamSynchronize(comp_st));
  EXPECT(got == pattern);
  exec.end_step(2);
  exec.finish_pass();

  // KV object lives in PageablePool (4 MiB committed), using 0 bytes of host_pool_.
  EXPECT(table.get(kv_id).host_tier == HostTier::pageable);
  EXPECT(table.get(kv_id).host_range_valid(0, kv_bytes));
  EXPECT(pageable_pool.lent_bytes() == 2 * gran);
  EXPECT(host_pool.lent_bytes() == 0);

  // Also verify retier_host_backing pageable -> pinned on per-object kv_exact preserves all bytes.
  table.retier_host_backing(kv_id, HostTier::pinned);
  EXPECT(table.get(kv_id).host_tier == HostTier::pinned);
  EXPECT(pageable_pool.lent_bytes() == 0);
  EXPECT(host_pool.lent_bytes() == 2 * gran);
  EXPECT(std::memcmp(table.get(kv_id).host_ptr(), pattern.data(), kv_bytes) == 0);

  table.release_host_backing(kv_id);
  EXPECT(host_pool.lent_bytes() == 0 && pageable_pool.lent_bytes() == 0);
  table.release_all_device();
  CK(cudaStreamDestroy(comp_st));
}

// M2: Symmetric single-copy moves + deadlock-free full-duplex PhaseTransitionExecutor (10 bidirectional Prefill <->
// Decode seesaw rounds under 100%-full VRAM + tight Pinned/Pageable caps, giant-object chunked bounce breaker,
// automatic single-copy weight preservation in load_plan, and exact 0-granule leak check).
void test_m2_dual_full_seesaw_10_rounds_crc32() {
  auto crc32_buf = [](const uint8_t* data, size_t len) -> uint32_t {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
      crc ^= uint32_t(data[i]);
      for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
  };
  auto fill_pattern = [](uint8_t* dst, size_t len, uint32_t seed) {
    uint32_t x = seed * 2654435761u + 0x9E3779B9u;
    size_t i = 0;
    for (; i + 4 <= len; i += 4) {
      x ^= x << 13;
      x ^= x >> 17;
      x ^= x << 5;
      std::memcpy(dst + i, &x, 4);
    }
    for (; i < len; ++i) dst[i] = uint8_t((seed + i * 37u) & 0xFFu);
  };

  // Part A: 10 full bidirectional seesaw rounds across 16 mixed objects (expert_group + dense_weights + kv_exact)
  // under 100%-full VRAM cap + tight Pinned & Pageable caps, verifying CRC32 of EVERY byte of EVERY object every round.
  {
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    const size_t gran = rt.device_pool().granule();
    const size_t exp_bytes = (size_t(4) << 20) + (size_t(256) << 10);  // 4.25 MiB (256B-aligned; 3g fixed VA on GPU)
    const size_t dense_bytes = 2 * gran;                               // 4 MiB (2g)
    const size_t kv_bytes = 2 * gran;                                  // 4 MiB (2g)

    // State P (Prefill on GPU = 18 granules = 36 MiB == 100% of dev_cap!):
    //   dense[0..3] (8g) + kv[0..1] (4g) + exp[0..1] (6g) = 18g.
    //   Host: exp[2..5] pinned (4*4.25=17 MiB -> 9g = 18 MiB) + kv[2..3] pageable (4g) + exp[6..7] pageable (5g)
    // State D (Decode on GPU = 18 granules = 36 MiB == 100% of dev_cap!):
    //   exp[2..5] (12g) + kv[2..3] (4g) + dense[0] (2g) = 18g.
    //   Host: dense[1..3] pinned (6g) + kv[0..1] pinned (4g) + exp[0..1] pageable (5g) + exp[6..7] pageable (5g)
    const size_t dev_cap = 18 * gran;       // 36 MiB: 100% full in BOTH State P and State D!
    const size_t pinned_cap = 10 * gran;    // 20 MiB: exact tight fit for 10g!
    const size_t pageable_cap = 12 * gran;  // 24 MiB: exact tight fit for 10-11g!
    rt.prewarm_pools(0, 0, dev_cap, pinned_cap, nullptr, pageable_cap);

    std::vector<int> exp_ids, dense_ids, kv_ids;
    std::vector<int> all_ids;
    std::unordered_map<int, uint32_t> expected_crc;
    std::unordered_map<int, size_t> obj_sizes;

    auto make_obj = [&](const std::string& name, ObjectClass kind, int owner_idx, int part, size_t bytes,
                        bool persistent) -> int {
      ObjectDesc d;
      d.name = name;
      d.kind = kind;
      d.owner_kind = (kind == ObjectClass::kv_exact) ? FLYX_RES_OWNER_VISIT : FLYX_RES_OWNER_LAYER;
      d.owner_index = owner_idx;
      d.part = part;
      if (kind == ObjectClass::expert_group) {
        d.expert_first = uint32_t(part);
        d.expert_count = 1;
      }
      d.bytes = bytes;
      d.va_bytes = bytes;
      d.persistent = persistent;
      const int tid = rt.objects().add_object(d);
      all_ids.push_back(tid);
      obj_sizes[tid] = bytes;
      return tid;
    };
    for (int i = 0; i < 8; ++i) exp_ids.push_back(make_obj("m2_exp_" + std::to_string(i), ObjectClass::expert_group, 0, i, exp_bytes, false));
    for (int i = 0; i < 4; ++i) dense_ids.push_back(make_obj("m2_dense_" + std::to_string(i), ObjectClass::dense_weights, i, 0, dense_bytes, false));
    for (int i = 0; i < 4; ++i) kv_ids.push_back(make_obj("m2_kv_" + std::to_string(i), ObjectClass::kv_exact, i, 0, kv_bytes, true));

    // Seed initial State P: GPU objects pinned & filled directly (zero host copy!), host objects in Pinned/Pageable.
    std::vector<uint8_t> tmp(exp_bytes);
    auto seed_gpu = [&](int tid, uint32_t seed) {
      const size_t n = obj_sizes[tid];
      fill_pattern(tmp.data(), n, seed);
      expected_crc[tid] = crc32_buf(tmp.data(), n);
      rt.pin_resident_object(tid, n);
      CK(cudaMemcpy(const_cast<uint8_t*>(rt.resident_device_ptr(tid)), tmp.data(), n, cudaMemcpyHostToDevice));
      EXPECT(!rt.objects().get(tid).has_host_backing());
    };
    auto seed_host = [&](int tid, HostTier tier, uint32_t seed) {
      const size_t n = obj_sizes[tid];
      fill_pattern(tmp.data(), n, seed);
      expected_crc[tid] = crc32_buf(tmp.data(), n);
      rt.objects().ensure_host_backing(tid, n, tier);
      std::memcpy(rt.objects().get(tid).host_ptr(), tmp.data(), n);
      rt.objects().add_host_valid_range(tid, 0, n);
      EXPECT(rt.objects().get(tid).mapped_bytes == 0);
    };

    uint32_t seed = 100;
    for (int i = 0; i < 4; ++i) seed_gpu(dense_ids[size_t(i)], seed++);
    for (int i = 0; i < 2; ++i) seed_gpu(kv_ids[size_t(i)], seed++);
    for (int i = 0; i < 2; ++i) seed_gpu(exp_ids[size_t(i)], seed++);
    for (int i = 2; i < 6; ++i) seed_host(exp_ids[size_t(i)], HostTier::pinned, seed++);
    for (int i = 2; i < 4; ++i) seed_host(kv_ids[size_t(i)], HostTier::pageable, seed++);
    for (int i = 6; i < 8; ++i) seed_host(exp_ids[size_t(i)], HostTier::pageable, seed++);

    EXPECT(rt.device_pool().lent_bytes() == dev_cap);  // 100% full!

    auto verify_all = [&](const std::unordered_set<int>& expect_gpu) {
      EXPECT(rt.device_pool().lent_bytes() <= dev_cap);
      EXPECT(rt.host_pool().lent_bytes() <= pinned_cap);
      EXPECT(rt.pageable_pool().lent_bytes() <= pageable_cap);
      std::vector<uint8_t> readback(exp_bytes);
      for (int tid : all_ids) {
        const size_t n = obj_sizes[tid];
        const auto& rec = rt.objects().get(tid);
        if (expect_gpu.count(tid) != 0) {
          EXPECT(rt.is_resident_object(tid));
          EXPECT(!rec.has_host_backing());  // single-copy ownership!
          CK(cudaMemcpy(readback.data(), rt.resident_device_ptr(tid), n, cudaMemcpyDeviceToHost));
          EXPECT(crc32_buf(readback.data(), n) == expected_crc[tid]);
        } else {
          EXPECT(!rt.is_resident_object(tid));
          EXPECT(rec.mapped_bytes == 0);
          EXPECT(rec.has_host_backing() && rec.host_range_valid(0, n));
          EXPECT(crc32_buf(rec.host_ptr(), n) == expected_crc[tid]);
        }
      }
    };

    const std::unordered_set<int> state_p_gpu = {dense_ids[0], dense_ids[1], dense_ids[2], dense_ids[3],
                                                 kv_ids[0],    kv_ids[1],    exp_ids[0],   exp_ids[1]};
    const std::unordered_set<int> state_d_gpu = {exp_ids[2], exp_ids[3], exp_ids[4], exp_ids[5],
                                                 kv_ids[2],  kv_ids[3],  dense_ids[0]};
    verify_all(state_p_gpu);

    size_t total_bounce_breaks = 0;
    for (int round = 0; round < 10; ++round) {
      // State P -> State D (with both VRAM and Host pools tightly full -> forces deadlock breaking & paired full-duplex!)
      PagedRuntime::SeesawTransitionSpec p_to_d;
      p_to_d.q_d2h = {{dense_ids[1], HostTier::pinned},   {dense_ids[2], HostTier::pinned},
                      {dense_ids[3], HostTier::pinned},   {kv_ids[0], HostTier::pinned},
                      {kv_ids[1], HostTier::pinned},      {exp_ids[0], HostTier::pageable},
                      {exp_ids[1], HostTier::pageable}};
      p_to_d.q_h2d = {{exp_ids[2], true}, {exp_ids[3], true}, {exp_ids[4], true}, {exp_ids[5], true},
                      {kv_ids[2], true},  {kv_ids[3], true}};
      // Also exercise Q_retier on surviving host object exp_ids[6] every even/odd round!
      p_to_d.q_retier = {{exp_ids[6], HostTier::pageable}};
      const auto st_pd = rt.execute_seesaw_transition(p_to_d);
      EXPECT(st_pd.d2h_moves == 7 && st_pd.h2d_moves == 6);
      total_bounce_breaks += st_pd.bounce_breaks;
      verify_all(state_d_gpu);

      // State D -> State P
      PagedRuntime::SeesawTransitionSpec d_to_p;
      d_to_p.q_d2h = {{exp_ids[2], HostTier::pinned},   {exp_ids[3], HostTier::pinned},
                      {exp_ids[4], HostTier::pinned},   {exp_ids[5], HostTier::pinned},
                      {kv_ids[2], HostTier::pageable},  {kv_ids[3], HostTier::pageable}};
      d_to_p.q_h2d = {{dense_ids[1], true}, {dense_ids[2], true}, {dense_ids[3], true},
                      {kv_ids[0], true},    {kv_ids[1], true},    {exp_ids[0], true},
                      {exp_ids[1], true}};
      const auto st_dp = rt.execute_seesaw_transition(d_to_p);
      EXPECT(st_dp.d2h_moves == 6 && st_dp.h2d_moves == 7);
      total_bounce_breaks += st_dp.bounce_breaks;
      verify_all(state_p_gpu);
    }
    EXPECT(total_bounce_breaks >= 10);  // Dual-full VRAM+Host caps MUST trigger bounce deadlock breaking!

    // Teardown & strict 0-granule leak verification across all 3 physical pools.
    for (int tid : all_ids) {
      rt.unpin_resident_object(tid);
      rt.objects().release_host_backing(tid);
    }
    rt.objects().release_all_device();
    rt.device_pool().trim(0);
    rt.host_pool().trim(0);
    rt.pageable_pool().trim(0);
    EXPECT(rt.device_pool().lent_bytes() == 0 && rt.device_pool().created_bytes() == 0);
    EXPECT(rt.host_pool().lent_bytes() == 0 && rt.host_pool().created_bytes() == 0);
    EXPECT(rt.pageable_pool().lent_bytes() == 0 && rt.pageable_pool().created_bytes() == 0);
  }

  // Part B: Giant-object chunked bounce deadlock breaker (16 MiB GPU <-> 16 MiB Pinned & 16 MiB Pageable)
  // under exact 16 MiB VRAM cap + 16 MiB Pinned cap + 16 MiB Pageable cap using only a 4 MiB bounce buffer!
  {
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    const size_t gran = rt.device_pool().granule();
    const size_t giant = 8 * gran;  // 16 MiB (> 4 MiB bounce_bytes_override)
    rt.prewarm_pools(0, 0, giant, giant, nullptr, giant);

    auto make_giant = [&](const char* name, ObjectClass kind, int idx) {
      ObjectDesc d;
      d.name = name;
      d.kind = kind;
      d.owner_kind = FLYX_RES_OWNER_VISIT;
      d.owner_index = idx;
      d.bytes = giant;
      d.va_bytes = giant;
      d.persistent = true;
      return rt.objects().add_object(d);
    };
    const int obj_a = make_giant("giant_a", ObjectClass::kv_exact, 0);
    const int obj_b = make_giant("giant_b", ObjectClass::kv_exact, 1);
    const int obj_c = make_giant("giant_c", ObjectClass::kv_exact, 2);

    std::vector<uint8_t> buf_a(giant), buf_b(giant), buf_c(giant), check(giant);
    fill_pattern(buf_a.data(), giant, 1001);
    fill_pattern(buf_b.data(), giant, 2002);
    fill_pattern(buf_c.data(), giant, 3003);
    const uint32_t crc_a = crc32_buf(buf_a.data(), giant);
    const uint32_t crc_b = crc32_buf(buf_b.data(), giant);
    const uint32_t crc_c = crc32_buf(buf_c.data(), giant);

    rt.pin_resident_object(obj_a, giant);
    CK(cudaMemcpy(const_cast<uint8_t*>(rt.resident_device_ptr(obj_a)), buf_a.data(), giant, cudaMemcpyHostToDevice));
    rt.objects().ensure_host_backing(obj_b, giant, HostTier::pinned);
    std::memcpy(rt.objects().get(obj_b).host_ptr(), buf_b.data(), giant);
    rt.objects().add_host_valid_range(obj_b, 0, giant);
    rt.objects().ensure_host_backing(obj_c, giant, HostTier::pageable);
    std::memcpy(rt.objects().get(obj_c).host_ptr(), buf_c.data(), giant);
    rt.objects().add_host_valid_range(obj_c, 0, giant);

    // Swap 16 MiB GPU (obj_a) <-> 16 MiB Pinned (obj_b) with 4 MiB bounce!
    PagedRuntime::SeesawTransitionSpec sw1;
    sw1.q_d2h = {{obj_a, HostTier::pinned}};
    sw1.q_h2d = {{obj_b, /*release_host=*/true}};
    sw1.bounce_bytes_override = 2 * gran;  // 4 MiB < 16 MiB -> MUST trigger Subcase D2 granule-chunked swap!
    const auto st1 = rt.execute_seesaw_transition(sw1);
    EXPECT(st1.bounce_breaks == 1 && st1.d2h_moves == 1 && st1.h2d_moves == 1);
    EXPECT(!rt.is_resident_object(obj_a) && rt.objects().get(obj_a).host_tier == HostTier::pinned);
    EXPECT(rt.is_resident_object(obj_b) && !rt.objects().get(obj_b).has_host_backing());
    EXPECT(crc32_buf(rt.objects().get(obj_a).host_ptr(), giant) == crc_a);
    CK(cudaMemcpy(check.data(), rt.resident_device_ptr(obj_b), giant, cudaMemcpyDeviceToHost));
    EXPECT(crc32_buf(check.data(), giant) == crc_b);

    // Swap 16 MiB GPU (obj_b) <-> 16 MiB Pageable (obj_c) with 4 MiB bounce!
    PagedRuntime::SeesawTransitionSpec sw2;
    sw2.q_d2h = {{obj_b, HostTier::pageable}};
    sw2.q_h2d = {{obj_c, /*release_host=*/true}};
    sw2.bounce_bytes_override = 2 * gran;
    const auto st2 = rt.execute_seesaw_transition(sw2);
    EXPECT(st2.bounce_breaks == 1 && st2.d2h_moves == 1 && st2.h2d_moves == 1);
    EXPECT(!rt.is_resident_object(obj_b) && rt.objects().get(obj_b).host_tier == HostTier::pageable);
    EXPECT(rt.is_resident_object(obj_c) && !rt.objects().get(obj_c).has_host_backing());
    EXPECT(crc32_buf(rt.objects().get(obj_b).host_ptr(), giant) == crc_b);
    CK(cudaMemcpy(check.data(), rt.resident_device_ptr(obj_c), giant, cudaMemcpyDeviceToHost));
    EXPECT(crc32_buf(check.data(), giant) == crc_c);

    for (int tid : {obj_a, obj_b, obj_c}) {
      rt.unpin_resident_object(tid);
      rt.objects().release_host_backing(tid);
    }
    rt.objects().release_all_device();
    rt.device_pool().trim(0);
    rt.host_pool().trim(0);
    rt.pageable_pool().trim(0);
    EXPECT(rt.device_pool().lent_bytes() == 0 && rt.device_pool().created_bytes() == 0);
    EXPECT(rt.host_pool().lent_bytes() == 0 && rt.host_pool().created_bytes() == 0);
    EXPECT(rt.pageable_pool().lent_bytes() == 0 && rt.pageable_pool().created_bytes() == 0);
  }

  // Part C: load_plan() automatically D2H-preserves a retired single-copy resident weight (no host copy) before unmap.
  {
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    const size_t gran = rt.device_pool().granule();
    const size_t w_bytes = 2 * gran;

    using namespace flyx::interfaces;
    ResourceManifest m;
    ResourceObject o;
    o.name = "m2_single_copy_w";
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, 0};
    o.bytes = w_bytes;
    const int wi = m.add_object(o);
    ResourceStep s0;
    s0.name = "L0";
    s0.uses.push_back({wi, 0, w_bytes, Access::read, 0, 0, 0, 0});
    m.steps.push_back(s0);

    // Plan 1: keep weight resident in decode (phase 1).
    auto wp_res = flyx::plan::floor_plan(m);
    wp_res.keep[size_t(wi)] = flyx::plan::Keep::resident;
    auto wr_res = flyx::plan::walk(m, wp_res);
    ManifestRequest req_dec;
    req_dec.rows = 1;
    req_dec.pass_rows = 1;
    req_dec.phase = ManifestPhase::decode;
    auto flat_res = flyx::plan::flatten_resource_plan(m, wr_res, req_dec, 0, nullptr, &wp_res);
    rt.load_plan(flat_res.c_plan());

    const int tid = rt.find_object_by_key(m.objects[size_t(wi)].key);
    EXPECT(tid >= 0 && rt.is_resident_object(tid));
    std::vector<uint8_t> w_data(w_bytes);
    fill_pattern(w_data.data(), w_bytes, 7777);
    const uint32_t want_crc = crc32_buf(w_data.data(), w_bytes);
    CK(cudaMemcpy(const_cast<uint8_t*>(rt.resident_device_ptr(tid)), w_data.data(), w_bytes, cudaMemcpyHostToDevice));
    rt.objects().set_release_host_on_move(tid, true);
    EXPECT(!rt.objects().get(tid).has_host_backing());

    // Plan 2: demote weight to streamed in prefill (phase 0) -> load_plan MUST save single-copy weight to host!
    auto wp_str = flyx::plan::floor_plan(m);
    auto wr_str = flyx::plan::walk(m, wp_str);
    ManifestRequest req_pre;
    req_pre.rows = 8;
    req_pre.pass_rows = 8;
    req_pre.phase = ManifestPhase::prefill;
    auto flat_str = flyx::plan::flatten_resource_plan(m, wr_str, req_pre, 0, nullptr, &wp_str);
    rt.load_plan(flat_str.c_plan());

    EXPECT(!rt.is_resident_object(tid));
    EXPECT(rt.objects().get(tid).has_host_backing() && rt.objects().get(tid).host_range_valid(0, w_bytes));
    EXPECT(crc32_buf(rt.objects().get(tid).host_ptr(), w_bytes) == want_crc);
  }
}

// M3: End-to-end ABI 110 single-copy seesaw lifecycle in load_plan():
//   - Tight host_pool_ cap (3 granules = 6 MiB): cannot simultaneously hold 2g pinned weights + 1g pinned cold + 2g KV!
//   - Phase 1 (decode): w_hot is Keep::resident + release_source_on_move=1 (H2D populated in Step C & pinned host
//     released immediately!), w_cold is Keep::host_read + FLYX_RES_HOST_PAGEABLE (demoted pinned->pageable in Step C),
//     and kv is Keep::host_read + FLYX_RES_HOST_PINNED (2g, reuses freed pinned granules with 0 Host OOM!).
//   - Phase 0 (prefill): Step A releases pinned kv -> Step B D2H-saves w_hot back to PinnedPool -> 100% bit-exact CRC32!
void test_m3_single_copy_release_on_move_and_kv_reuse() {
  using namespace flyx::interfaces;
  const size_t g = vmm::granularity(/*host=*/false, 0);
  const uint32_t mask = object_class_bit(ObjectClass::dense_weights) |
                        object_class_bit(ObjectClass::expert_group) |
                        object_class_bit(ObjectClass::kv_exact);
  PagedRuntime rt(/*device=*/-1, mask, {}, {}, /*register_audit=*/false);
  rt.device_pool().set_cap_bytes(8 * g);
  // Tight pinned cap: 4 granules = 8 MiB. Cannot hold w_hot (2g) + w_cold (1g) + kv (2g) = 5g simultaneously!
  rt.host_pool().set_cap_bytes(4 * g);
  rt.pageable_pool().set_cap_bytes(8 * g);

  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, OwnerKind owner, int idx, int part, size_t bytes,
                 bool persistent = false) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {owner, idx};
    o.part = part;
    o.bytes = bytes;
    o.persistent = persistent;
    o.key = default_object_key(kind, o.owner, part);
    return m.add_object(o);
  };
  const int w_hot  = add("w_hot",  ObjectKind::expert_group, OwnerKind::layer, 0, 0, 2 * g);
  const int w_cold = add("w_cold", ObjectKind::expert_group, OwnerKind::layer, 0, 1, 1 * g);
  const int kv     = add("kv",     ObjectKind::kv_exact,     OwnerKind::visit, 0, 0, 2 * g, true);
  m.visits = 1;
  ResourceStep s0;
  s0.kind = StepKind::layer;
  s0.visit = 0;
  s0.physical_layer = 0;
  s0.rows = 1;
  s0.uses.push_back({w_hot,  0, 2 * g, Access::read, 0, 0, 0, 0});
  s0.uses.push_back({w_cold, 0, 1 * g, Access::read, 0, 0, 0, 0});
  s0.uses.push_back({kv,     0, 2 * g, Access::read_write, 0, 0, 0, 0});
  m.steps.push_back(s0);

  // 1. Seed objects at phase=2 and place w_hot (2g) + w_cold (1g) in PinnedPool (= 3g, 100% full!).
  flyx::plan::WalkPlan wp_load = flyx::plan::floor_plan(m);
  wp_load.host_pageable = {0, 0, 1};
  const auto wr_load = flyx::plan::walk(m, wp_load);
  EXPECT(wr_load.valid);
  ManifestRequest req_pre;
  req_pre.phase = ManifestPhase::prefill;
  req_pre.rows = 1;
  req_pre.pass_rows = 1;
  auto flat_load = flyx::plan::flatten_resource_plan(m, wr_load, req_pre, 0, nullptr, &wp_load);
  flat_load.mutable_c_plan()->phase = 2u;
  rt.load_plan(flat_load.c_plan());

  const int tid_hot  = rt.find_object_by_key(m.objects[size_t(w_hot)].key);
  const int tid_cold = rt.find_object_by_key(m.objects[size_t(w_cold)].key);
  const int tid_kv   = rt.find_object_by_key(m.objects[size_t(kv)].key);
  EXPECT(tid_hot >= 0 && tid_cold >= 0 && tid_kv >= 0);

  auto crc32_buf = [](const uint8_t* p, size_t n) -> uint32_t {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
      c ^= p[i];
      for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
    }
    return ~c;
  };
  std::vector<uint8_t> pat_hot(2 * g), pat_cold(1 * g);
  for (size_t i = 0; i < pat_hot.size(); ++i) pat_hot[i] = uint8_t((i * 17u + 3u) & 0xFFu);
  for (size_t i = 0; i < pat_cold.size(); ++i) pat_cold[i] = uint8_t((i * 29u + 7u) & 0xFFu);
  const uint32_t crc_hot = crc32_buf(pat_hot.data(), pat_hot.size());
  const uint32_t crc_cold = crc32_buf(pat_cold.data(), pat_cold.size());

  rt.objects().ensure_host_backing_range(tid_hot, 0, 2 * g, HostTier::pinned);
  std::memcpy(rt.objects().get(tid_hot).host_ptr(), pat_hot.data(), 2 * g);
  rt.objects().add_host_valid_range(tid_hot, 0, 2 * g);
  rt.objects().ensure_host_backing_range(tid_cold, 0, 1 * g, HostTier::pinned);
  std::memcpy(rt.objects().get(tid_cold).host_ptr(), pat_cold.data(), 1 * g);
  rt.objects().add_host_valid_range(tid_cold, 0, 1 * g);
  EXPECT(rt.host_pool().lent_bytes() == 3 * g);

  // 2. Phase 1 (decode): w_hot single-copy resident (releases 2g pinned!), w_cold demotes pinned->pageable (frees 1g!),
  //    kv takes 2g pinned host_read under the 3g cap (impossible without Step C release + demotion!).
  flyx::plan::WalkPlan wp_dec = flyx::plan::floor_plan(m);
  wp_dec.keep = {flyx::plan::Keep::resident, flyx::plan::Keep::host_read, flyx::plan::Keep::host_read};
  wp_dec.ownership = {flyx::plan::OwnershipPolicy::single_copy, flyx::plan::OwnershipPolicy::single_copy,
                      flyx::plan::OwnershipPolicy::single_copy};
  wp_dec.host_tier = {int8_t(FLYX_RES_HOST_NONE), int8_t(FLYX_RES_HOST_PAGEABLE), int8_t(FLYX_RES_HOST_PINNED)};
  const auto wr_dec = flyx::plan::walk(m, wp_dec);
  EXPECT(wr_dec.valid);
  ManifestRequest req_dec;
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = 1;
  req_dec.pass_rows = 1;
  const auto flat_dec = flyx::plan::flatten_resource_plan(m, wr_dec, req_dec, 0, nullptr, &wp_dec);
  rt.load_plan(flat_dec.c_plan());

  EXPECT(!rt.objects().get(tid_hot).has_host_backing());
  EXPECT(rt.objects().get(tid_cold).host_tier == HostTier::pageable);
  EXPECT(rt.objects().get(tid_kv).host_tier == HostTier::pinned);
  EXPECT(rt.host_pool().lent_bytes() <= 3 * g);
  EXPECT(crc32_buf(rt.objects().get(tid_cold).host_ptr(), 1 * g) == crc_cold);
  std::vector<uint8_t> dev_readback(2 * g, 0);
  CK(cudaMemcpy(dev_readback.data(), rt.resident_device_ptr(tid_hot), 2 * g, cudaMemcpyDeviceToHost));
  EXPECT(crc32_buf(dev_readback.data(), dev_readback.size()) == crc_hot);

  // 3. Phase 0 (prefill, fresh prompt): Step A releases 2g pinned kv -> Step B D2H-saves single-copy w_hot back to
  //    PinnedPool (2g <= 3g cap!) with 100% bit-exact CRC32!
  flyx::plan::WalkPlan wp_pre = flyx::plan::floor_plan(m);
  wp_pre.keep = {flyx::plan::Keep::streamed, flyx::plan::Keep::streamed, flyx::plan::Keep::streamed};
  wp_pre.host_pageable = {0, 1, 1};
  wp_pre.stage_ahead = 1;
  const auto wr_pre = flyx::plan::walk(m, wp_pre);
  EXPECT(wr_pre.valid);
  const auto flat_pre = flyx::plan::flatten_resource_plan(m, wr_pre, req_pre, 0, nullptr, &wp_pre);
  rt.load_plan(flat_pre.c_plan(), /*preserve_resident_kv=*/false);

  EXPECT(rt.objects().get(tid_hot).host_tier == HostTier::pinned);
  EXPECT(crc32_buf(rt.objects().get(tid_hot).host_ptr(), 2 * g) == crc_hot);
  EXPECT(rt.objects().get(tid_cold).host_tier == HostTier::pageable);
  EXPECT(crc32_buf(rt.objects().get(tid_cold).host_ptr(), 1 * g) == crc_cold);
}

// P4-B: O(delta) in-place decode pool slot reuse across mixed-size expert swaps and VA-headroom growth.
// Verifies:
//   1. Unchanged objects (head + kept coda/core experts) preserve their exact resident_pool_offset across a
//      phase=1 -> phase=1 expert swap (zero unnecessary relocation of unchanged weights).
//   2. Same-size swaps reuse exact-fit vacated slots without expanding shared_pool past ceil_granule(tight_end).
//   3. Cross-size swap (2 core experts swapped for 1 coda expert) does not shift unrelated kept experts or leak slivers.
void test_p4b_inplace_decode_pool_slot_reuse() {
  using namespace flyx::interfaces;
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses);
  const size_t g = rt.device_pool().granule();
  const size_t core_b = 2 * g;  // e.g. 4 MiB core expert
  const size_t coda_b = 4 * g;  // e.g. 8 MiB coda expert
  const size_t head_b = 6 * g;  // e.g. 12 MiB shared head

  ResourceManifest m;
  auto add_obj = [&](const char* name, ObjectKind kind, int layer, int exp, size_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {kind == ObjectKind::head_weights ? OwnerKind::model : OwnerKind::layer, layer};
    o.part = exp;
    o.expert_first = uint32_t(std::max(exp, 0));
    o.expert_count = (kind == ObjectKind::expert_group) ? 1u : 0u;
    o.bytes = bytes;
    o.key = default_object_key(kind, o.owner, exp);
    return m.add_object(o);
  };
  const int o_head = add_obj("head", ObjectKind::head_weights, 0, 0, head_b);
  std::vector<int> o_coda, o_core;
  for (int i = 0; i < 4; ++i) {
    o_coda.push_back(add_obj(("coda_" + std::to_string(i)).c_str(), ObjectKind::expert_group, 23, i, coda_b));
  }
  for (int i = 0; i < 6; ++i) {
    o_core.push_back(add_obj(("core_" + std::to_string(i)).c_str(), ObjectKind::expert_group, 0, i, core_b));
  }
  {
    m.visits = 1;
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "decode";
    st.visit = 0;
    st.physical_layer = 0;
    st.rows = 1;
    for (const auto& o : m.objects) st.uses.push_back({o.id, 0, o.bytes, Access::read, 0, 0, 0, 0});
    m.steps.push_back(std::move(st));
  }

  ManifestRequest req_load;
  req_load.phase = ManifestPhase::prefill;
  req_load.rows = 1;
  req_load.pass_rows = 1;
  flyx::plan::WalkPlan wp_load = flyx::plan::floor_plan(m);
  const auto wr_load = flyx::plan::walk(m, wp_load);
  EXPECT(wr_load.valid);
  auto flat_load = flyx::plan::flatten_resource_plan(m, wr_load, req_load, 0, nullptr, &wp_load);
  flat_load.mutable_c_plan()->phase = 2u;
  rt.load_plan(flat_load.c_plan());

  // Seed deterministic host data for every object.
  std::vector<int> tids(m.objects.size(), -1);
  for (size_t i = 0; i < m.objects.size(); ++i) {
    tids[i] = rt.find_object_by_key(m.objects[i].key);
    EXPECT(tids[i] >= 0);
    rt.objects().ensure_host_backing_range(tids[i], 0, size_t(m.objects[i].bytes), HostTier::pinned);
    auto* hp = rt.objects().get(tids[i]).host_ptr();
    std::memset(hp, int(0x30 + i), size_t(m.objects[i].bytes));
    rt.objects().add_host_valid_range(tids[i], 0, size_t(m.objects[i].bytes));
  }

  auto publish_decode = [&](const std::vector<int>& res_ids) {
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
    wp.keep.assign(m.objects.size(), flyx::plan::Keep::host_read);
    wp.ownership.assign(m.objects.size(), flyx::plan::OwnershipPolicy::single_copy);
    wp.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_PINNED));
    for (int id : res_ids) {
      wp.keep[size_t(id)] = flyx::plan::Keep::resident;
      wp.host_tier[size_t(id)] = int8_t(FLYX_RES_HOST_NONE);
    }
    const auto wr = flyx::plan::walk(m, wp);
    EXPECT(wr.valid);
    ManifestRequest req;
    req.phase = ManifestPhase::decode;
    req.rows = 1;
    req.pass_rows = 1;
    const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp);
    rt.load_plan(flat.c_plan());
  };

  // Decode 1: head + coda[0,1] + core[0,1,2,3].
  publish_decode({o_head, o_coda[0], o_coda[1], o_core[0], o_core[1], o_core[2], o_core[3]});
  const size_t pool_after_1 = rt.stream_arena_mapped_bytes();
  const size_t off_head_1 = rt.objects().get(tids[size_t(o_head)]).resident_pool_offset;
  const size_t off_coda0_1 = rt.objects().get(tids[size_t(o_coda[0])]).resident_pool_offset;
  const size_t off_core0_1 = rt.objects().get(tids[size_t(o_core[0])]).resident_pool_offset;
  const size_t off_core2_1 = rt.objects().get(tids[size_t(o_core[2])]).resident_pool_offset;
  const size_t off_core3_1 = rt.objects().get(tids[size_t(o_core[3])]).resident_pool_offset;
  EXPECT(off_head_1 >= 2 * coda_b);  // protected interior Zone 3 between coda (Zone 2) and core (Zone 4)

  // Decode 2 (same-size swap: coda[1]->coda[2], core[1]->core[4]): EVERY unchanged object keeps exact offset!
  publish_decode({o_head, o_coda[0], o_coda[2], o_core[0], o_core[4], o_core[2], o_core[3]});
  EXPECT(rt.stream_arena_mapped_bytes() == pool_after_1);
  EXPECT(rt.objects().get(tids[size_t(o_head)]).resident_pool_offset == off_head_1);
  EXPECT(rt.objects().get(tids[size_t(o_coda[0])]).resident_pool_offset == off_coda0_1);
  EXPECT(rt.objects().get(tids[size_t(o_core[0])]).resident_pool_offset == off_core0_1);
  EXPECT(rt.objects().get(tids[size_t(o_core[2])]).resident_pool_offset == off_core2_1);
  EXPECT(rt.objects().get(tids[size_t(o_core[3])]).resident_pool_offset == off_core3_1);

  // Decode 3 (cross-size swap: evict core[0] & core[4], bring in coda[3] of equal total bytes 4g):
  // Head and coda[0]/coda[2] must remain completely untouched in place with zero pool growth!
  publish_decode({o_head, o_coda[0], o_coda[2], o_coda[3], o_core[2], o_core[3]});
  EXPECT(rt.stream_arena_mapped_bytes() == pool_after_1);
  EXPECT(rt.objects().get(tids[size_t(o_head)]).resident_pool_offset == off_head_1);
  EXPECT(rt.objects().get(tids[size_t(o_coda[0])]).resident_pool_offset == off_coda0_1);

  // Sub-case B: non-multiple cross-size imbalance (mirrors Inkling-2-Mini 8.46 MiB coda vs 4.48 MiB core with <2 MiB
  // slack): evict 4 scattered non-adjacent coda slots, add 7 core slots of nearly equal total bytes. Stage 1
  // per-size-class hole-closing + lockstep boundary/tail swap must keep >= 75% of unchanged experts untouched!
  {
    PagedRuntime rt2(/*device=*/-1, kAllObjectClasses);
    const size_t coda_nb = 8460288;  // exact Inkling-2-Mini coda expert bytes (~8.07 MiB)
    const size_t core_nb = 4478976;  // exact Inkling-2-Mini core expert bytes (~4.27 MiB)
    ResourceManifest m2;
    auto add2 = [&](const char* name, ObjectKind kind, int layer, int exp, size_t bytes) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = {kind == ObjectKind::head_weights ? OwnerKind::model : OwnerKind::layer, layer};
      o.part = exp;
      o.expert_first = uint32_t(exp);
      o.expert_count = (kind == ObjectKind::expert_group) ? 1u : 0u;
      o.bytes = bytes;
      o.key = default_object_key(kind, o.owner, exp);
      return m2.add_object(o);
    };
    std::vector<int> c2, k2;
    for (int i = 0; i < 24; ++i) c2.push_back(add2(("c_" + std::to_string(i)).c_str(), ObjectKind::expert_group, 23, i, coda_nb));
    for (int i = 0; i < 90; ++i) k2.push_back(add2(("k_" + std::to_string(i)).c_str(), ObjectKind::expert_group, 0, i, core_nb));
    m2.visits = 1;
    ResourceStep st2;
    st2.kind = StepKind::layer;
    st2.name = "dec2";
    st2.visit = 0;
    st2.physical_layer = 0;
    st2.rows = 1;
    for (const auto& o : m2.objects) st2.uses.push_back({o.id, 0, o.bytes, Access::read, 0, 0, 0, 0});
    m2.steps.push_back(std::move(st2));

    auto wp2_load = flyx::plan::floor_plan(m2);
    auto wr2_load = flyx::plan::walk(m2, wp2_load);
    EXPECT(wr2_load.valid);
    ManifestRequest rq2;
    rq2.phase = ManifestPhase::prefill;
    rq2.rows = 1;
    rq2.pass_rows = 1;
    auto fl2 = flyx::plan::flatten_resource_plan(m2, wr2_load, rq2, 0, nullptr, &wp2_load);
    fl2.mutable_c_plan()->phase = 2u;
    rt2.load_plan(fl2.c_plan());
    std::vector<int> tids2(m2.objects.size(), -1);
    for (size_t i = 0; i < m2.objects.size(); ++i) {
      tids2[i] = rt2.find_object_by_key(m2.objects[i].key);
      rt2.objects().ensure_host_backing_range(tids2[i], 0, size_t(m2.objects[i].bytes), HostTier::pinned);
      std::memset(rt2.objects().get(tids2[i]).host_ptr(), int(i & 0x7f), size_t(m2.objects[i].bytes));
      rt2.objects().add_host_valid_range(tids2[i], 0, size_t(m2.objects[i].bytes));
    }
    auto pub2 = [&](const std::vector<int>& res) {
      auto wp = flyx::plan::floor_plan(m2);
      wp.keep.assign(m2.objects.size(), flyx::plan::Keep::host_read);
      wp.ownership.assign(m2.objects.size(), flyx::plan::OwnershipPolicy::single_copy);
      wp.host_tier.assign(m2.objects.size(), int8_t(FLYX_RES_HOST_PINNED));
      for (int id : res) {
        wp.keep[size_t(id)] = flyx::plan::Keep::resident;
        wp.host_tier[size_t(id)] = int8_t(FLYX_RES_HOST_NONE);
      }
      auto wr = flyx::plan::walk(m2, wp);
      EXPECT(wr.valid);
      ManifestRequest rq;
      rq.phase = ManifestPhase::decode;
      rq.rows = 1;
      rq.pass_rows = 1;
      auto fl = flyx::plan::flatten_resource_plan(m2, wr, rq, 0, nullptr, &wp);
      rt2.load_plan(fl.c_plan());
    };
    // Initial: 24 coda + 80 core.
    std::vector<int> set1;
    for (int i = 0; i < 24; ++i) set1.push_back(c2[size_t(i)]);
    for (int i = 0; i < 80; ++i) set1.push_back(k2[size_t(i)]);
    pub2(set1);
    std::unordered_map<int, size_t> off1;
    for (int id : set1) off1[id] = rt2.objects().get(tids2[size_t(id)]).resident_pool_offset;
    const size_t pool2_1 = rt2.stream_arena_mapped_bytes();

    // Swap: evict 4 non-adjacent coda (1, 5, 9, 13) = 33.84 MB, add 7 core (80..86) = 31.35 MB + swap 2 core.
    std::vector<int> set2;
    for (int i = 0; i < 24; ++i) {
      if (i == 1 || i == 5 || i == 9 || i == 13) continue;
      set2.push_back(c2[size_t(i)]);
    }
    for (int i = 0; i < 87; ++i) {
      if (i == 3 || i == 25) continue;
      set2.push_back(k2[size_t(i)]);
    }
    set2.push_back(k2[87]);
    pub2(set2);
    int unchanged_total = 0, stayed_exact = 0;
    for (int id : set2) {
      auto it = off1.find(id);
      if (it == off1.end()) continue;
      ++unchanged_total;
      if (rt2.objects().get(tids2[size_t(id)]).resident_pool_offset == it->second) ++stayed_exact;
    }
    EXPECT(rt2.stream_arena_mapped_bytes() <= pool2_1);
    if (unchanged_total - stayed_exact > 24) {
      std::fprintf(stderr, "p4b subcase B: stayed=%d / %d (relocated=%d)\n", stayed_exact, unchanged_total,
                   unchanged_total - stayed_exact);
    }
    EXPECT(unchanged_total >= 90 && (unchanged_total - stayed_exact) <= 24);  // O(delta) relocations, >= 75% untouched!
  }
}

}  // namespace

void test_m4_1_host_transfer_engine_wc_and_cached() {
  std::atomic<int64_t> accounted{0};
  {
    HostTransferEngine eng([&](int64_t d) { accounted.fetch_add(d, std::memory_order_relaxed); });
    EXPECT(eng.write_combined_enabled());

    // 1. Directional separation: pass_stage_buf_ is WC -> H2D may borrow it, D2H MUST NEVER borrow it.
    const size_t gran = size_t(2) << 20;
    uint8_t* stage_buf = eng.allocate_pass_stage_ring(size_t(8) << 20);
    EXPECT(stage_buf != nullptr);
    EXPECT(eng.pass_stage_bytes() == (size_t(8) << 20));
    EXPECT(accounted.load() == int64_t(eng.total_accounted_pinned_bytes()));

    size_t h2d_cap = 0;
    uint8_t* h2d_borrowed = eng.acquire_h2d_wc_bounce(size_t(4) << 20, &h2d_cap, gran, /*can_borrow_stage_buf=*/true);
    EXPECT(h2d_borrowed == stage_buf);
    EXPECT(h2d_cap == (size_t(4) << 20));

    size_t d2h_cap = 0;
    uint8_t* d2h_cached = eng.acquire_d2h_cached_bounce(size_t(4) << 20, &d2h_cap, gran);
    EXPECT(d2h_cached != nullptr && d2h_cached != stage_buf);
    EXPECT(d2h_cap >= (size_t(4) << 20));

    // 2. Multi-chunk Write-Combining H2D (37 MiB > 2 x 16 MiB ring slots) -> GPU -> cached D2H bit-exact CRC32.
    const size_t kBytes = (size_t(37) << 20) + 12345u;
    std::vector<uint8_t> src(kBytes), dst(kBytes, 0);
    for (size_t i = 0; i < kBytes; ++i) src[i] = uint8_t((i * 131u + 17u) & 0xFFu);

    uint8_t* dev_buf = nullptr;
    CK(cudaMalloc(reinterpret_cast<void**>(&dev_buf), kBytes));
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      eng.copy_pageable_h2d(dev_buf, src.data(), kBytes, stream, /*parallel=*/true);
      CK(cudaStreamSynchronize(stream));
      eng.clear_wc_ring_pending();

      const bool synced = copy_d2h_host_aware(dst.data(), HostTier::pageable, dev_buf, kBytes, stream, d2h_cached,
                                              d2h_cap);
      if (!synced) CK(cudaStreamSynchronize(stream));
      EXPECT(std::memcmp(src.data(), dst.data(), kBytes) == 0);

      // 3. Async striped copy into WC pass_stage_buf_ -> H2D -> D2H bit-exact.
      const size_t kAsyncBytes = (size_t(6) << 20) + 777u;
      std::fill(dst.begin(), dst.begin() + ptrdiff_t(kAsyncBytes), 0);
      auto task = std::make_shared<HostTransferEngine::AsyncCopyTask>();
      task->src = src.data();
      task->dst = stage_buf;
      task->bytes = kAsyncBytes;
      task->n_stripes = eng.worker_count();
      task->dst_write_combined = true;
      task->time_origin = std::chrono::steady_clock::now();
      std::mutex mu;
      std::condition_variable cv;
      bool done = false;
      task->on_complete = [&](int64_t, int64_t, uint64_t) {
        std::lock_guard<std::mutex> lk(mu);
        done = true;
        cv.notify_one();
      };
      eng.submit_async_copy(task);
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return done; });
      }
      CK(cudaMemcpyAsync(dev_buf, stage_buf, kAsyncBytes, cudaMemcpyHostToDevice, stream));
      const bool synced2 = copy_d2h_host_aware(dst.data(), HostTier::pageable, dev_buf, kAsyncBytes, stream, d2h_cached,
                                               d2h_cap);
      if (!synced2) CK(cudaStreamSynchronize(stream));
      EXPECT(std::memcmp(src.data(), dst.data(), kAsyncBytes) == 0);

      // 4. Write-back cached bounce slot accounting.
      uint8_t* wb = eng.ensure_wb_bounce_slot(0, size_t(2) << 20);
      EXPECT(wb != nullptr && wb != stage_buf);
      EXPECT(accounted.load() == int64_t(eng.total_accounted_pinned_bytes()));
    } catch (...) {
      (void)cudaStreamDestroy(stream);
      (void)cudaFree(dev_buf);
      throw;
    }
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(dev_buf));
  }
  // All pinned allocations released cleanly back to zero on ~HostTransferEngine().
  EXPECT(accounted.load() == 0);
}

void test_m4_4_sparse_kv_fetcher_bit_exact() {
  // Verify SparseKvFetcher's chunked pageable->GPU Strata materialization (materialize_strata_from_kv with src_base)
  // produces 100% bit-identical kq/vq/kqs/vqs codes vs direct GPU VRAM materialization across >4096 positions,
  // and verify dry-run memory sizing bounds.
  constexpr int kCap = 5008;  // spans multiple 1024-pos chunks and partial trailing tile
  constexpr int kPosEnd = 4997;
  constexpr int kNkv = 4;
  constexpr int kHd = 256;
  constexpr int kBits = 2;
  constexpr int kWords = 16;  // 256 dims * 2 bits / 32 = 16 words
  const size_t row_bytes = size_t(kNkv) * size_t(kHd);  // FP8: 1 B/elem
  const size_t kv_bytes = size_t(kCap) * row_bytes;
  const size_t sc_bytes = size_t(kCap) * size_t(kNkv) * sizeof(float);
  const size_t tile_bytes = size_t(16) * size_t(kNkv) * size_t(kWords) * sizeof(uint32_t);
  const size_t q_bytes = size_t((kCap + 15) / 16) * tile_bytes;
  const size_t qs_bytes = size_t(kCap) * size_t(kNkv) * sizeof(__half2);

  std::vector<uint8_t> h_k(kv_bytes), h_v(kv_bytes);
  std::vector<float> h_ks(size_t(kCap) * size_t(kNkv)), h_vs(size_t(kCap) * size_t(kNkv));
  uint32_t rng = 0x12345678u;
  auto next_u32 = [&] {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
  };
  for (size_t i = 0; i < kv_bytes; ++i) {
    h_k[i] = uint8_t(next_u32() & 0x7eu);
    h_v[i] = uint8_t(next_u32() & 0x7eu);
  }
  for (size_t i = 0; i < h_ks.size(); ++i) {
    h_ks[i] = 0.05f + float(next_u32() & 0xffu) * (1.0f / 255.0f);
    h_vs[i] = 0.05f + float(next_u32() & 0xffu) * (1.0f / 255.0f);
  }

  uint8_t *d_k = nullptr, *d_v = nullptr;
  float *d_ks = nullptr, *d_vs = nullptr;
  uint32_t *d_kq_ref = nullptr, *d_vq_ref = nullptr, *d_kq_pg = nullptr, *d_vq_pg = nullptr;
  __half2 *d_kqs_ref = nullptr, *d_vqs_ref = nullptr, *d_kqs_pg = nullptr, *d_vqs_pg = nullptr;
  CK(cudaMalloc(&d_k, kv_bytes));
  CK(cudaMalloc(&d_v, kv_bytes));
  CK(cudaMalloc(&d_ks, sc_bytes));
  CK(cudaMalloc(&d_vs, sc_bytes));
  CK(cudaMalloc(&d_kq_ref, q_bytes));
  CK(cudaMalloc(&d_vq_ref, q_bytes));
  CK(cudaMalloc(&d_kqs_ref, qs_bytes));
  CK(cudaMalloc(&d_vqs_ref, qs_bytes));
  CK(cudaMalloc(&d_kq_pg, q_bytes));
  CK(cudaMalloc(&d_vq_pg, q_bytes));
  CK(cudaMalloc(&d_kqs_pg, qs_bytes));
  CK(cudaMalloc(&d_vqs_pg, qs_bytes));

  cudaStream_t st = nullptr;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  CK(cudaMemcpyAsync(d_k, h_k.data(), kv_bytes, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_v, h_v.data(), kv_bytes, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_ks, h_ks.data(), sc_bytes, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_vs, h_vs.data(), sc_bytes, cudaMemcpyHostToDevice, st));
  CK(cudaMemsetAsync(d_kq_ref, 0, q_bytes, st));
  CK(cudaMemsetAsync(d_vq_ref, 0, q_bytes, st));
  CK(cudaMemsetAsync(d_kqs_ref, 0, qs_bytes, st));
  CK(cudaMemsetAsync(d_vqs_ref, 0, qs_bytes, st));
  CK(cudaMemsetAsync(d_kq_pg, 0, q_bytes, st));
  CK(cudaMemsetAsync(d_vq_pg, 0, q_bytes, st));
  CK(cudaMemsetAsync(d_kqs_pg, 0, qs_bytes, st));
  CK(cudaMemsetAsync(d_vqs_pg, 0, qs_bytes, st));

  flyx::cuda::KvRef ref_kv{};
  ref_kv.k = d_k;
  ref_kv.v = d_v;
  ref_kv.ks = d_ks;
  ref_kv.vs = d_vs;
  ref_kv.kq = d_kq_ref;
  ref_kv.vq = d_vq_ref;
  ref_kv.kqs = d_kqs_ref;
  ref_kv.vqs = d_vqs_ref;
  ref_kv.bits = kBits;
  ref_kv.words = kWords;
  ref_kv.grid = 1;
  flyx::cuda::materialize_strata_from_kv(ref_kv, kNkv, kHd, 0, kPosEnd, st, /*src_base=*/0);

  HostTransferEngine xfer;
  constexpr int kChunk = 1024;
  uint8_t *d_ck = nullptr, *d_cv = nullptr;
  float *d_cks = nullptr, *d_cvs = nullptr;
  CK(cudaMalloc(&d_ck, size_t(kChunk) * row_bytes));
  CK(cudaMalloc(&d_cv, size_t(kChunk) * row_bytes));
  CK(cudaMalloc(&d_cks, size_t(kChunk) * size_t(kNkv) * sizeof(float)));
  CK(cudaMalloc(&d_cvs, size_t(kChunk) * size_t(kNkv) * sizeof(float)));

  flyx::cuda::KvRef pg_kv = ref_kv;
  pg_kv.k = d_ck;
  pg_kv.v = d_cv;
  pg_kv.ks = d_cks;
  pg_kv.vs = d_cvs;
  pg_kv.kq = d_kq_pg;
  pg_kv.vq = d_vq_pg;
  pg_kv.kqs = d_kqs_pg;
  pg_kv.vqs = d_vqs_pg;

  for (int p0 = 0; p0 < kPosEnd; p0 += kChunk) {
    const int p1 = std::min(kPosEnd, p0 + kChunk);
    const size_t n = size_t(p1 - p0);
    xfer.copy_pageable_h2d(d_ck, h_k.data() + size_t(p0) * row_bytes, n * row_bytes, st, /*parallel=*/true);
    xfer.copy_pageable_h2d(d_cv, h_v.data() + size_t(p0) * row_bytes, n * row_bytes, st, /*parallel=*/true);
    xfer.copy_pageable_h2d(reinterpret_cast<uint8_t*>(d_cks),
                           reinterpret_cast<const uint8_t*>(h_ks.data() + size_t(p0) * kNkv),
                           n * size_t(kNkv) * sizeof(float), st, /*parallel=*/false);
    xfer.copy_pageable_h2d(reinterpret_cast<uint8_t*>(d_cvs),
                           reinterpret_cast<const uint8_t*>(h_vs.data() + size_t(p0) * kNkv),
                           n * size_t(kNkv) * sizeof(float), st, /*parallel=*/false);
    flyx::cuda::materialize_strata_from_kv(pg_kv, kNkv, kHd, p0, p1, st, /*src_base=*/p0);
  }
  CK(cudaStreamSynchronize(st));

  std::vector<uint8_t> kq_a(q_bytes), kq_b(q_bytes), vq_a(q_bytes), vq_b(q_bytes);
  std::vector<uint8_t> kqs_a(qs_bytes), kqs_b(qs_bytes), vqs_a(qs_bytes), vqs_b(qs_bytes);
  CK(cudaMemcpy(kq_a.data(), d_kq_ref, q_bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(kq_b.data(), d_kq_pg, q_bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vq_a.data(), d_vq_ref, q_bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vq_b.data(), d_vq_pg, q_bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(kqs_a.data(), d_kqs_ref, qs_bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(kqs_b.data(), d_kqs_pg, qs_bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vqs_a.data(), d_vqs_ref, qs_bytes, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(vqs_b.data(), d_vqs_pg, qs_bytes, cudaMemcpyDeviceToHost));
  EXPECT(std::memcmp(kq_a.data(), kq_b.data(), q_bytes) == 0);
  EXPECT(std::memcmp(vq_a.data(), vq_b.data(), q_bytes) == 0);
  EXPECT(std::memcmp(kqs_a.data(), kqs_b.data(), qs_bytes) == 0);
  EXPECT(std::memcmp(vqs_a.data(), vqs_b.data(), qs_bytes) == 0);

  const size_t est_vram = SparseKvFetcher::estimate_vram_bytes(8, 4, 256, 1, true, 8, 512);
  const size_t est_pin = SparseKvFetcher::estimate_pinned_bytes(8, 4, 256, 1, true, 8, 16, 512);
  EXPECT(est_vram > (8u << 20) && est_vram < (16u << 20));
  EXPECT(est_pin > (16u << 20) && est_pin < (32u << 20));

  (void)cudaFree(d_ck);
  (void)cudaFree(d_cv);
  (void)cudaFree(d_cks);
  (void)cudaFree(d_cvs);
  (void)cudaFree(d_k);
  (void)cudaFree(d_v);
  (void)cudaFree(d_ks);
  (void)cudaFree(d_vs);
  (void)cudaFree(d_kq_ref);
  (void)cudaFree(d_vq_ref);
  (void)cudaFree(d_kqs_ref);
  (void)cudaFree(d_vqs_ref);
  (void)cudaFree(d_kq_pg);
  (void)cudaFree(d_vq_pg);
  (void)cudaFree(d_kqs_pg);
  (void)cudaFree(d_vqs_pg);
  (void)cudaStreamDestroy(st);
}

void test_m4_4_sparse_kv_fetcher_preserves_inflight_tail_ring() {
  // Regression test for M4-4 Gate 4 bug:
  // Once SparseKvFetcher binds a pageable_staged KV layer, steady decode rounds write newly generated
  // tokens directly into the 512-slot VRAM tail ring (slot = pos % 512) while pipelining 2 rounds in
  // flight. Subsequent sync_bindings() calls as s->position advances (or even when gather buffers grow
  // for wider speculative rows) MUST NOT call reload_page_ring(s->position), because copying [pos-512, pos)
  // overwrites ring slot (pos % 512) written by an in-flight round with stale position (pos - 512).
  // Re-binding after unbind_all() (e.g. post-prefill) MUST reload the ring cleanly from k_page.
  using namespace flyx::interfaces;
  flyx_bmodel bm;
  bm.round_rows = 2;
  bm.wide_rows = 8;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;

  constexpr int kCap = 1024;
  constexpr int kNkv = 4;
  constexpr int kHd = 256;
  const size_t row_bytes = size_t(kNkv) * size_t(kHd);  // 1024 B (FP8)
  const size_t kv_plane_bytes = size_t(kCap) * row_bytes;
  const size_t sc_plane_bytes = size_t(kCap) * size_t(kNkv) * sizeof(float);
  const size_t kv_obj_bytes = kv_plane_bytes + sc_plane_bytes;
  const size_t draft_bytes = 512 * 1024;  // generous 2-bit Strata draft buffer for 1024 pos

  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, int part, uint64_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {OwnerKind::visit, 0};
    o.part = part;
    o.bytes = bytes;
    o.persistent = true;
    return m.add_object(o);
  };
  const int k_id = add("kv_k_v0", ObjectKind::kv_exact, 0, kv_obj_bytes);
  const int v_id = add("kv_v_v0", ObjectKind::kv_exact, 1, kv_obj_bytes);
  const int d_id = add("kv_d_v0", ObjectKind::kv_draft, 0, draft_bytes);
  m.visits = 1;
  ResourceStep step;
  step.kind = StepKind::layer;
  step.visit = 0;
  step.physical_layer = 0;
  step.rows = 1;
  step.uses.push_back({k_id, 0, kv_obj_bytes, Access::read_write, 0, 0, 0, 0});
  step.uses.push_back({v_id, 0, kv_obj_bytes, Access::read_write, 0, 0, 0, 0});
  step.uses.push_back({d_id, 0, draft_bytes, Access::read_write, 0, 0, 0, 0});
  m.steps.push_back(step);

  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  wp.keep[size_t(k_id)] = flyx::plan::Keep::host_read;
  wp.keep[size_t(v_id)] = flyx::plan::Keep::host_read;
  wp.keep[size_t(d_id)] = flyx::plan::Keep::resident;
  wp.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_UNSPECIFIED));
  wp.host_tier[size_t(k_id)] = int8_t(FLYX_RES_HOST_PAGEABLE);
  wp.host_tier[size_t(v_id)] = int8_t(FLYX_RES_HOST_PAGEABLE);
  wp.host_pageable.assign(m.objects.size(), 0);
  wp.host_pageable[size_t(k_id)] = 1;
  wp.host_pageable[size_t(v_id)] = 1;
  const flyx::plan::WalkResult wr = flyx::plan::walk(m, wp);
  EXPECT(wr.valid);
  ManifestRequest req_dec;
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = 1;
  req_dec.pass_rows = 1;
  auto flat_load = flyx::plan::flatten_resource_plan(m, wr, req_dec, 0, nullptr, &wp);
  flat_load.mutable_c_plan()->phase = 2u;
  rt.load_plan(flat_load.c_plan());
  auto flat_dec = flyx::plan::flatten_resource_plan(m, wr, req_dec, 0, nullptr, &wp);
  flat_dec.mutable_c_plan()->phase = 1u;
  rt.load_plan(flat_dec.c_plan());

  int tk = -1, tv = -1, td = -1;
  for (size_t i = 0; i < rt.objects().size(); ++i) {
    const auto& rec = rt.objects().get(int(i));
    if (rec.kind == ObjectClass::kv_exact && rec.part == 0) tk = int(i);
    if (rec.kind == ObjectClass::kv_exact && rec.part == 1) tv = int(i);
    if (rec.kind == ObjectClass::kv_draft) td = int(i);
  }
  EXPECT(tk >= 0 && tv >= 0 && td >= 0);

  uint8_t* hk = rt.objects().get(tk).host_ptr();
  uint8_t* hv = rt.objects().get(tv).host_ptr();
  EXPECT(hk != nullptr && hv != nullptr);
  std::memset(hk, 0x11, kv_plane_bytes);
  std::memset(hv, 0x11, kv_plane_bytes);
  // pos 88 (600 - 512) -> sentinel 0x22; pos 599 -> sentinel 0x55.
  std::memset(hk + size_t(88) * row_bytes, 0x22, row_bytes);
  std::memset(hk + size_t(599) * row_bytes, 0x55, row_bytes);

  flyx_seq seq;
  seq.m = &bm;
  seq.cap = kCap;
  seq.position = 600;
  seq.strata.sel_stride = 64;
  CK(cudaStreamCreateWithFlags(&seq.st, cudaStreamNonBlocking));

  KvBuf kb;
  kb.paged_visit = 0;
  kb.paged_k_id = tk;
  kb.paged_v_id = tv;
  kb.paged_draft_id = td;
  kb.paged_k_scale_off = kv_plane_bytes;
  kb.paged_v_scale_off = kv_plane_bytes;
  kb.paged_kv_hd = kHd;
  kb.nkv = kNkv;
  kb.row = row_bytes;
  kb.kq = reinterpret_cast<uint32_t*>(rt.objects().current_device_base_ptr(td));
  seq.kv.push_back(kb);

  SparseKvFetcher fetcher;
  EXPECT(SparseKvFetcher::classify(rt, seq.kv[0]) == SparseKvTier::pageable_staged);
  EXPECT(fetcher.sync_bindings(&bm, &seq, /*want_rows=*/2));
  EXPECT(seq.kv[0].pageable);
  EXPECT(seq.page_layers.size() == 1 && seq.page_layers[0] == 0);

  // Initial bind reloaded [88..600): slot 88 (pos 88) = 0x22, slot 87 (pos 599) = 0x55.
  uint8_t b88 = 0, b87 = 0;
  CK(cudaMemcpy(&b88, static_cast<const uint8_t*>(seq.kv[0].k) + size_t(88) * row_bytes, 1, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&b87, static_cast<const uint8_t*>(seq.kv[0].k) + size_t(87) * row_bytes, 1, cudaMemcpyDeviceToHost));
  EXPECT(b88 == 0x22 && b87 == 0x55);

  // Simulate an in-flight decode round writing pos=600 (slot 600 % 512 == 88) with 0xEE while k_page[88] is still 0x22.
  std::vector<uint8_t> live_row(row_bytes, 0xEE);
  CK(cudaMemcpyAsync(static_cast<uint8_t*>(seq.kv[0].k) + size_t(88) * row_bytes, live_row.data(), row_bytes,
                     cudaMemcpyHostToDevice, seq.st));
  CK(cudaStreamSynchronize(seq.st));

  // Steady decode sync_bindings with advancing s->position AND with growing want_rows MUST preserve 0xEE in slot 88!
  seq.position = 601;
  (void)fetcher.sync_bindings(&bm, &seq, /*want_rows=*/2);
  CK(cudaMemcpy(&b88, static_cast<const uint8_t*>(seq.kv[0].k) + size_t(88) * row_bytes, 1, cudaMemcpyDeviceToHost));
  EXPECT(b88 == 0xEE);

  seq.position = 602;
  (void)fetcher.sync_bindings(&bm, &seq, /*want_rows=*/6);  // grows gather buffers while same_binding == true
  CK(cudaMemcpy(&b88, static_cast<const uint8_t*>(seq.kv[0].k) + size_t(88) * row_bytes, 1, cudaMemcpyDeviceToHost));
  EXPECT(b88 == 0xEE);

  // After unbind_all() (prefill transition), re-binding at pos=601 MUST reload slot 88 (pos 600) from k_page[600].
  EXPECT(fetcher.unbind_all(&seq));
  std::memset(hk + size_t(600) * row_bytes, 0x77, row_bytes);
  seq.position = 601;
  EXPECT(fetcher.sync_bindings(&bm, &seq, /*want_rows=*/2));
  CK(cudaMemcpy(&b88, static_cast<const uint8_t*>(seq.kv[0].k) + size_t(88) * row_bytes, 1, cudaMemcpyDeviceToHost));
  EXPECT(b88 == 0x77);

  fetcher.release();
  CK(cudaStreamDestroy(seq.st));
  seq.st = nullptr;
  seq.m = nullptr;
}

// Strata's pageable layers and a QSA layer's page-locked home move rows between their home and their device cells
// through one mover (SparseKvFetcher's move_home_rows): flush_page_layer, reload_page_ring and qsa_copy each count a call
// of it under the home's tier (a path that stopped calling it fails here), and each moves every position's K and V row
// and an FP8 cache's scales to or from its KvBuf::ref() cell (Strata's tail ring after its device part; QSA's sink in
// place and its ring past the slots, which only qsa_prepare fills).  Nothing moves below a Strata home's origin.
void test_sparse_kv_home_moves_share_one_path() {
  using flyx::interfaces::SparseKvTier;
  constexpr int kNkv = 2, kHd = 8;
  constexpr size_t kRowB = size_t(kNkv) * kHd;  // FP8: a byte an element
  auto value = [](int pos, int plane, size_t i) { return uint8_t(1 + (pos * 7 + plane * 61 + int(i)) % 251); };
  auto scale = [](int pos, int plane, int h) { return 0.5f + float(pos) + 0.25f * float(plane) + 0.125f * float(h); };
  cudaStream_t st = nullptr;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  struct Planes {  // device cells of K, V and their scales
    uint8_t *k = nullptr, *v = nullptr;
    float *ks = nullptr, *vs = nullptr;
    int cells = 0;
    cudaStream_t stream = nullptr;
    Planes(int n, cudaStream_t s) : cells(n), stream(s) {
      CK(cudaMalloc(&k, size_t(n) * kRowB));
      CK(cudaMalloc(&v, size_t(n) * kRowB));
      CK(cudaMalloc(&ks, size_t(n) * kNkv * sizeof(float)));
      CK(cudaMalloc(&vs, size_t(n) * kNkv * sizeof(float)));
      clear();
    }
    void clear() {
      CK(cudaMemsetAsync(k, 0, size_t(cells) * kRowB, stream));
      CK(cudaMemsetAsync(v, 0, size_t(cells) * kRowB, stream));
      CK(cudaMemsetAsync(ks, 0, size_t(cells) * kNkv * sizeof(float), stream));
      CK(cudaMemsetAsync(vs, 0, size_t(cells) * kNkv * sizeof(float), stream));
    }
    void write(const std::vector<uint8_t>& rk, const std::vector<uint8_t>& rv,
               const std::vector<float>* rks = nullptr, const std::vector<float>* rvs = nullptr) const {
      CK(cudaMemcpyAsync(k, rk.data(), rk.size(), cudaMemcpyHostToDevice, stream));
      CK(cudaMemcpyAsync(v, rv.data(), rv.size(), cudaMemcpyHostToDevice, stream));
      if (rks) CK(cudaMemcpyAsync(ks, rks->data(), rks->size() * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (rvs) CK(cudaMemcpyAsync(vs, rvs->data(), rvs->size() * sizeof(float), cudaMemcpyHostToDevice, stream));
      CK(cudaStreamSynchronize(stream));
    }
    std::vector<uint8_t> read(const uint8_t* p) const {
      std::vector<uint8_t> out(size_t(cells) * kRowB);
      CK(cudaMemcpyAsync(out.data(), p, out.size(), cudaMemcpyDeviceToHost, stream));
      CK(cudaStreamSynchronize(stream));
      return out;
    }
    std::vector<float> read_scales(const float* p) const {
      std::vector<float> out(size_t(cells) * kNkv);
      CK(cudaMemcpyAsync(out.data(), p, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CK(cudaStreamSynchronize(stream));
      return out;
    }
    ~Planes() {
      (void)cudaStreamSynchronize(stream);
      (void)cudaFree(k);
      (void)cudaFree(v);
      (void)cudaFree(ks);
      (void)cudaFree(vs);
    }
  };

  // ---- Strata: 16 positions on the device, a pad cell, a tail ring of 12; its pageable home from position 16 ----
  {
    constexpr int kDp = 16, kBase = kDp + 1, kTail = 12, kRingCells = kBase + kTail, kCap = 64;
    Planes dev(kRingCells, st);
    std::vector<uint8_t> hk(size_t(kCap - kDp) * kRowB, 0), hv(hk.size(), 0);
    std::vector<float> hks(size_t(kCap - kDp) * kNkv, 0.f), hvs(hks.size(), 0.f);
    flyx_seq seq;
    seq.st = st;
    KvBuf b;
    b.pageable = true;
    b.device_positions = kDp;
    b.page_ring_base = kBase;
    b.page_ring = kRingCells;
    b.page_safe = 8;
    b.row = kRowB;
    b.nkv = kNkv;
    b.cap = kCap;
    b.k = dev.k;
    b.v = dev.v;
    b.ks = dev.ks;
    b.vs = dev.vs;
    b.k_page = hk.data();
    b.v_page = hv.data();
    b.ks_page = hks.data();
    b.vs_page = hvs.data();
    seq.kv.push_back(b);
    seq.page_layers = {0};
    const KvRef cells = seq.kv[0].ref();
    EXPECT(cells.sink == kDp && cells.ring == kRingCells && cells.slot_of(kDp) == kBase);
    EXPECT(SparseKvFetcher::tier_of(seq.kv[0]) == SparseKvTier::pageable_staged);
    EXPECT(strata_page_home(seq.kv[0]).origin == kDp);

    // A pass's rows [34, 44) in their ring cells (cells 23..28, then 17..20: the ring wraps), flushed to the home.
    std::vector<uint8_t> rk(size_t(kRingCells) * kRowB, 0), rv(rk.size(), 0);
    std::vector<float> rks(size_t(kRingCells) * kNkv, 0.f), rvs(rks.size(), 0.f);
    for (int p = 34; p < 44; ++p) {
      const size_t c = size_t(cells.slot_of(p));
      for (size_t i = 0; i < kRowB; ++i) rk[c * kRowB + i] = value(p, 0, i), rv[c * kRowB + i] = value(p, 1, i);
      for (int h = 0; h < kNkv; ++h) rks[c * kNkv + h] = scale(p, 0, h), rvs[c * kNkv + h] = scale(p, 1, h);
    }
    dev.write(rk, rv, &rks, &rvs);
    const uint64_t paged0 = home_moves_for_test(SparseKvTier::pageable_staged);
    const uint64_t pinned0 = home_moves_for_test(SparseKvTier::pinned_zero_copy);
    seq.flush_page_layer(0, 34, 10);
    CK(cudaStreamSynchronize(st));
    bool flushed = true;
    for (int p = 34; p < 44; ++p) {
      const size_t at = size_t(p - kDp);
      for (size_t i = 0; i < kRowB; ++i)
        flushed = flushed && hk[at * kRowB + i] == value(p, 0, i) && hv[at * kRowB + i] == value(p, 1, i);
      for (int h = 0; h < kNkv; ++h)
        flushed = flushed && hks[at * kNkv + h] == scale(p, 0, h) && hvs[at * kNkv + h] == scale(p, 1, h);
    }
    EXPECT(flushed);
    EXPECT(home_moves_for_test(SparseKvTier::pageable_staged) == paged0 + 1);
    EXPECT(home_moves_for_test(SparseKvTier::pinned_zero_copy) == pinned0);
    seq.flush_page_layer(0, 4, 8);  // positions [4, 12): on the device for good, none of them in the home
    CK(cudaStreamSynchronize(st));
    EXPECT(home_moves_for_test(SparseKvTier::pageable_staged) == paged0 + 1);

    // A rollback's reload: the whole home by position, the ring cleared, then pos 50's window [38, 50) back.
    for (int p = kDp; p < kCap; ++p) {
      const size_t at = size_t(p - kDp);
      for (size_t i = 0; i < kRowB; ++i) hk[at * kRowB + i] = value(p, 2, i), hv[at * kRowB + i] = value(p, 3, i);
      for (int h = 0; h < kNkv; ++h) hks[at * kNkv + h] = scale(p, 2, h), hvs[at * kNkv + h] = scale(p, 3, h);
    }
    dev.clear();
    seq.reload_page_ring(50);
    CK(cudaStreamSynchronize(st));
    const auto gk = dev.read(dev.k), gv = dev.read(dev.v);
    const auto gks = dev.read_scales(dev.ks), gvs = dev.read_scales(dev.vs);
    bool reloaded = true;
    for (int p = 50 - kTail; p < 50; ++p) {
      const size_t c = size_t(cells.slot_of(p));
      for (size_t i = 0; i < kRowB; ++i)
        reloaded = reloaded && gk[c * kRowB + i] == value(p, 2, i) && gv[c * kRowB + i] == value(p, 3, i);
      for (int h = 0; h < kNkv; ++h)
        reloaded = reloaded && gks[c * kNkv + h] == scale(p, 2, h) && gvs[c * kNkv + h] == scale(p, 3, h);
    }
    EXPECT(reloaded);
    EXPECT(std::all_of(gk.begin(), gk.begin() + std::ptrdiff_t(size_t(kBase) * kRowB),
                       [](uint8_t x) { return x == 0; }));  // the device part and the pad: never the mover's
    EXPECT(home_moves_for_test(SparseKvTier::pageable_staged) == paged0 + 2);
    seq.kv.clear();
    seq.page_layers.clear();
    seq.st = nullptr;
  }

  // ---- QSA: sink 8 in place, 2 slots of group 4, a ring of 12 (28 cells); every position in the pinned home ----
  {
    constexpr int kSink = 8, kGroup = 4, kSlotsQ = 2, kQTail = 12, kCells = kSink + kSlotsQ * kGroup + kQTail;
    constexpr int kCap = 64;
    Planes dev(kCells, st);
    flyx_seq seq;
    seq.st = st;
    KvBuf b;
    QsaCache& c = b.qsa;
    c.sink = kSink;
    c.group = kGroup;
    c.slots = kSlotsQ;
    c.tail = kQTail;
    c.nkv = kNkv;
    c.row = int(kRowB);
    c.host_k_row = c.host_v_row = int(kRowB);
    CK(cudaHostAlloc(&c.host_k, size_t(kCap) * kRowB, cudaHostAllocDefault));
    CK(cudaHostAlloc(&c.host_v, size_t(kCap) * kRowB, cudaHostAllocDefault));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&c.host_ks), size_t(kCap) * kNkv * sizeof(float), cudaHostAllocDefault));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&c.host_vs), size_t(kCap) * kNkv * sizeof(float), cudaHostAllocDefault));
    auto* qk = static_cast<uint8_t*>(c.host_k);
    auto* qv = static_cast<uint8_t*>(c.host_v);
    for (int p = 0; p < kCap; ++p) {
      for (size_t i = 0; i < kRowB; ++i)
        qk[size_t(p) * kRowB + i] = value(p, 4, i), qv[size_t(p) * kRowB + i] = value(p, 5, i);
      for (int h = 0; h < kNkv; ++h)
        c.host_ks[size_t(p) * kNkv + h] = scale(p, 4, h), c.host_vs[size_t(p) * kNkv + h] = scale(p, 5, h);
    }
    b.k = dev.k;
    b.v = dev.v;
    b.ks = dev.ks;
    b.vs = dev.vs;
    b.nkv = kNkv;
    b.row = kRowB;
    const KvRef cells = b.ref();
    EXPECT(b.qsa_host() && cells.ring == kCells && cells.sink == kSink && cells.ring_pad == kSlotsQ * kGroup);
    EXPECT(SparseKvFetcher::tier_of(b) == SparseKvTier::pinned_zero_copy);
    EXPECT(qsa_exact_home(c).origin == 0 && qsa_exact_home(c).row == kRowB);

    // A resync's reload (qsa_resync): the sink's positions, then the window before pos 40 ([28, 40), wrapping).
    const uint64_t paged0 = home_moves_for_test(SparseKvTier::pageable_staged);
    const uint64_t pinned0 = home_moves_for_test(SparseKvTier::pinned_zero_copy);
    seq.qsa_copy(c, cells, 0, kSink, /*to_host=*/false, st);
    seq.qsa_copy(c, cells, 40 - kQTail, 40, /*to_host=*/false, st);
    CK(cudaStreamSynchronize(st));
    const auto gk = dev.read(dev.k), gv = dev.read(dev.v);
    const auto gks = dev.read_scales(dev.ks), gvs = dev.read_scales(dev.vs);
    bool reloaded = true;
    for (int p = 0; p < 40; ++p) {
      if (p >= kSink && p < 40 - kQTail) continue;
      const size_t cell = size_t(cells.slot_of(p));
      for (size_t i = 0; i < kRowB; ++i)
        reloaded = reloaded && gk[cell * kRowB + i] == value(p, 4, i) && gv[cell * kRowB + i] == value(p, 5, i);
      for (int h = 0; h < kNkv; ++h)
        reloaded = reloaded && gks[cell * kNkv + h] == scale(p, 4, h) && gvs[cell * kNkv + h] == scale(p, 5, h);
    }
    EXPECT(reloaded);
    EXPECT(std::all_of(gk.begin() + std::ptrdiff_t(size_t(kSink) * kRowB),
                       gk.begin() + std::ptrdiff_t(size_t(kSink + kSlotsQ * kGroup) * kRowB),
                       [](uint8_t x) { return x == 0; }));  // the slots: qsa_prepare's, never the mover's
    EXPECT(home_moves_for_test(SparseKvTier::pinned_zero_copy) == pinned0 + 2);
    EXPECT(home_moves_for_test(SparseKvTier::pageable_staged) == paged0);

    // A prompt pass's rows [40, 46) from their ring cells to the home (layers.cpp's qsa_copy on the copy stream).
    std::vector<uint8_t> rk = gk, rv = gv;
    for (int p = 40; p < 46; ++p) {
      const size_t cell = size_t(cells.slot_of(p));
      for (size_t i = 0; i < kRowB; ++i) rk[cell * kRowB + i] = value(p, 6, i), rv[cell * kRowB + i] = value(p, 7, i);
    }
    dev.write(rk, rv);
    seq.qsa_copy(c, cells, 40, 46, /*to_host=*/true, st);
    CK(cudaStreamSynchronize(st));
    bool copied = true;
    for (int p = 40; p < 46; ++p)
      for (size_t i = 0; i < kRowB; ++i)
        copied = copied && qk[size_t(p) * kRowB + i] == value(p, 6, i) && qv[size_t(p) * kRowB + i] == value(p, 7, i);
    EXPECT(copied);
    EXPECT(qk[size_t(39) * kRowB] == value(39, 4, 0) && qk[size_t(46) * kRowB] == value(46, 4, 0));
    EXPECT(home_moves_for_test(SparseKvTier::pinned_zero_copy) == pinned0 + 3);
    (void)cudaFreeHost(c.host_k);
    (void)cudaFreeHost(c.host_v);
    (void)cudaFreeHost(c.host_ks);
    (void)cudaFreeHost(c.host_vs);
    seq.st = nullptr;
  }
  CK(cudaStreamDestroy(st));
}

// Regression test: writing a decode weight into a shared-pool range (e.g. via tail_preload) must invalidate any
// previously valid pool_valid_contents_ entry whose span overlaps that range, so a subsequent phase=1 publish never
// mistakes overwritten bytes for valid resident contents of the earlier object.
void test_mark_pool_contents_valid_invalidates_overlaps() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  ObjectTable& tbl = rt.objects();
  const size_t gran = tbl.granule();
  tbl.reserve_stream_arena_va(4 * gran);
  tbl.ensure_stream_arena(4 * gran);

  auto add_exp = [&](const char* name, int part, size_t bytes) {
    ObjectDesc d;
    d.name = name;
    d.kind = ObjectClass::expert_group;
    d.owner_kind = FLYX_RES_OWNER_LAYER;
    d.owner_index = 0;
    d.part = part;
    d.va_bytes = bytes;
    d.bytes = bytes;
    return tbl.add_object(d);
  };
  const int tA = add_exp("A", 0, gran);
  const int tB = add_exp("B", 1, gran);
  const int tC = add_exp("C", 2, 2 * gran);
  const int tD = add_exp("D", 3, gran);

  // Bind A at [0, gran), B at [gran, 2*gran), D at [2*gran, 3*gran) and mark them valid.
  tbl.bind_resident_pool_range(tA, 0, gran);
  tbl.bind_resident_pool_range(tB, gran, gran);
  tbl.bind_resident_pool_range(tD, 2 * gran, gran);
  rt.mark_pool_contents_valid(tA, 0, gran);
  rt.mark_pool_contents_valid(tB, gran, gran);
  rt.mark_pool_contents_valid(tD, 2 * gran, gran);
  EXPECT(rt.is_pool_contents_valid(tA, gran));
  EXPECT(rt.is_pool_contents_valid(tB, gran));
  EXPECT(rt.is_pool_contents_valid(tD, gran));

  // Unbind A and B (simulating phase-0 retirement while leaving pool_valid_contents_ warm), then mark C valid at
  // [gran/2, 5*gran/2) overlapping A, B, and D. All three overlapped entries must be invalidated while C becomes valid.
  tbl.unbind_resident_pool_range(tA);
  tbl.unbind_resident_pool_range(tB);
  tbl.unbind_resident_pool_range(tD);
  tbl.bind_resident_pool_range(tC, gran / 2, 2 * gran);
  rt.mark_pool_contents_valid(tC, gran / 2, 2 * gran);
  EXPECT(rt.is_pool_contents_valid(tC, 2 * gran));

  // Re-binding A, B, or D at their prior offsets must report NOT valid because C overwrote those physical pool bytes.
  tbl.unbind_resident_pool_range(tC);
  tbl.bind_resident_pool_range(tA, 0, gran);
  tbl.bind_resident_pool_range(tB, gran, gran);
  tbl.bind_resident_pool_range(tD, 2 * gran, gran);
  EXPECT(!rt.is_pool_contents_valid(tA, gran));
  EXPECT(!rt.is_pool_contents_valid(tB, gran));
  EXPECT(!rt.is_pool_contents_valid(tD, gran));

  // Writing a disjoint slot for A at [0, gran/2) leaves C (at [gran/2, 5*gran/2)) intact.
  tbl.unbind_resident_pool_range(tA);
  tbl.unbind_resident_pool_range(tB);
  tbl.unbind_resident_pool_range(tD);
  tbl.bind_resident_pool_range(tA, 0, gran / 2);
  tbl.bind_resident_pool_range(tC, gran / 2, 2 * gran);
  rt.mark_pool_contents_valid(tA, 0, gran / 2);
  EXPECT(rt.is_pool_contents_valid(tA, gran / 2));
  EXPECT(rt.is_pool_contents_valid(tC, 2 * gran));

  tbl.clear_all_resident_pool_bindings();
}

// A decode plan's resident kv_draft makes sync_paged_kv_pointers (materialize_draft) size the session's lazy Strata
// scratch for max(want_rows, round_rows) rows; the dry seq_size holds round_rows rows.  launch_batch passes each member
// its own width + 1 (as submit_round does alone): a member's rows never grow the scratch past round_rows, while the
// batch's sum of rows (what it passed before) does.
void test_batch_member_rows_size_paged_strata_scratch() {
  using namespace flyx::interfaces;
  flyx_bmodel bm;
  bm.round_rows = 2;  // the widest round plan lowered: two rows
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;

  constexpr int kCap = 1024, kNh = 8, kNkv = 2, kHd = 128;
  const uint64_t kv_bytes = uint64_t(kCap) * kNkv * kHd * 2;
  const uint64_t draft_bytes = 64 * 1024;
  ResourceManifest m;
  auto add = [&](const char* name, ObjectKind kind, int part, uint64_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {OwnerKind::visit, 0};
    o.part = part;
    o.bytes = bytes;
    o.persistent = true;
    return m.add_object(o);
  };
  const int k_id = add("kv_k_v0", ObjectKind::kv_exact, 0, kv_bytes);
  const int v_id = add("kv_v_v0", ObjectKind::kv_exact, 1, kv_bytes);
  const int d_id = add("kv_d_v0", ObjectKind::kv_draft, 0, draft_bytes);
  m.visits = 1;
  ResourceStep step;
  step.kind = StepKind::layer;
  step.visit = 0;
  step.physical_layer = 0;
  step.rows = 1;
  step.uses.push_back({k_id, 0, kv_bytes, Access::read_write, 0, 0, 0, 0});
  step.uses.push_back({v_id, 0, kv_bytes, Access::read_write, 0, 0, 0, 0});
  step.uses.push_back({d_id, 0, draft_bytes, Access::read_write, 0, 0, 0, 0});
  m.steps.push_back(step);

  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  wp.keep[size_t(k_id)] = flyx::plan::Keep::resident;
  wp.keep[size_t(v_id)] = flyx::plan::Keep::resident;
  wp.keep[size_t(d_id)] = flyx::plan::Keep::resident;  // an Indexed decode plan's draft
  const flyx::plan::WalkResult wr = flyx::plan::walk(m, wp);
  EXPECT(wr.valid);
  ManifestRequest req_dec;
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = 1;
  req_dec.pass_rows = 1;
  auto flat_load = flyx::plan::flatten_resource_plan(m, wr, req_dec, 0, nullptr, &wp);
  flat_load.mutable_c_plan()->phase = 2u;
  rt.load_plan(flat_load.c_plan());
  auto flat_dec = flyx::plan::flatten_resource_plan(m, wr, req_dec, 0, nullptr, &wp);
  flat_dec.mutable_c_plan()->phase = 1u;
  rt.load_plan(flat_dec.c_plan());

  int tk = -1, tv = -1, td = -1;
  for (size_t i = 0; i < rt.objects().size(); ++i) {
    const auto& rec = rt.objects().get(int(i));
    if (rec.kind == ObjectClass::kv_exact && rec.part == 0) tk = int(i);
    if (rec.kind == ObjectClass::kv_exact && rec.part == 1) tv = int(i);
    if (rec.kind == ObjectClass::kv_draft) td = int(i);
  }
  EXPECT(tk >= 0 && tv >= 0 && td >= 0);
  if (tk < 0 || tv < 0 || td < 0) return;
  EXPECT(rt.is_resident_object(td));

  // A batch member: a LIVE session whose draft the decode plan activates (no ring to materialize: paged_kv_hd 0).
  auto member = [&](flyx_seq& s) {
    s.m = &bm;
    s.cap = kCap;
    s.position = 0;
    s.paged_strata_nh = kNh;
    s.paged_strata_nkv = kNkv;
    s.paged_strata_hd = kHd;
    KvBuf kb;
    kb.paged_visit = 0;
    kb.paged_k_id = tk;
    kb.paged_v_id = tv;
    kb.paged_draft_id = td;
    kb.nkv = kNkv;
    s.kv.push_back(kb);
  };
  flyx_seq a, b, summed;
  member(a);
  member(b);
  member(summed);

  // Two members of 2 and 1 rows: each scratch holds round_rows rows, the size the dry session counts.
  sync_paged_kv_pointers(&bm, &a, /*materialize_draft=*/true, /*want_rows=*/2);
  sync_paged_kv_pointers(&bm, &b, /*materialize_draft=*/true, /*want_rows=*/1);
  EXPECT(a.kv[0].kq != nullptr && a.paged_strata_buf != nullptr);
  EXPECT(a.strata_rows == bm.round_rows && b.strata_rows == bm.round_rows);
  EXPECT(a.paged_strata_buf_bytes > 0 && b.paged_strata_buf_bytes == a.paged_strata_buf_bytes);
  // Again at the same rows (the next batch round): nothing reallocated.
  const uint8_t* held = a.paged_strata_buf;
  sync_paged_kv_pointers(&bm, &a, /*materialize_draft=*/true, /*want_rows=*/2);
  EXPECT(a.paged_strata_buf == held && a.strata_rows == bm.round_rows);

  // The batch's sum (2 + 1 rows) past round_rows: a scratch larger than the dry size holds.
  sync_paged_kv_pointers(&bm, &summed, /*materialize_draft=*/true, /*want_rows=*/3);
  EXPECT(summed.strata_rows == 3 && summed.paged_strata_buf_bytes > a.paged_strata_buf_bytes);

  for (flyx_seq* s : {&a, &b, &summed}) s->m = nullptr;
}

// A prefill pass of other rows than the published plan's runs without it (PagedPassScope::decide) and reads every
// weight where that plan's publish bound it, which ~PagedPassScope restores after each planned pass: a weight the plan
// streams sits on its fixed VA there, with no device pages outside the plan's own steps (qwen4exp's PLE-long split: a
// 320-row default plan, then a raw 200-row pass, cudaErrorIllegalAddress first seen at the pass's prefill event).  The
// admission refuses such a pass, naming the weight, before any of its work; a pass of the plan's shape still runs
// planned, and an unplanned one reading none of those weights (their spans idle, or their pages mapped) is admitted.
void test_direct_pass_refuses_streamed_weights() {
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();

  // Embedding and layer 0 resident; layer 1 and the head streamed: step 1 pulls layer 1 for step 2, step 2 the head.
  flyx::plan::FlatResourcePlan flat;
  hand_add_object(flat, "embed", FLYX_RES_OBJ_EMBED_WEIGHTS, /*key=*/901, g, /*resident=*/1);
  hand_add_object(flat, "L0_dense", FLYX_RES_OBJ_DENSE_WEIGHTS, /*key=*/902, g, /*resident=*/1);
  hand_add_object(flat, "L1_dense", FLYX_RES_OBJ_DENSE_WEIGHTS, /*key=*/903, g);
  hand_add_object(flat, "head", FLYX_RES_OBJ_HEAD_WEIGHTS, /*key=*/904, g);
  flat.objects[0].owner_kind = flat.objects[3].owner_kind = FLYX_RES_OWNER_MODEL;
  flat.objects[0].owner_index = flat.objects[3].owner_index = 0;
  flat.objects[1].owner_index = 0;  // physical layer 0
  flat.objects[2].owner_index = 1;  // physical layer 1
  hand_step(flat, {}, {}, {}, {});
  hand_step(flat, {hand_piece(2, g, 0, /*arena_offset=*/0)}, {}, {}, {});
  hand_step(flat, {hand_piece(3, g, 0, /*arena_offset=*/g)}, {}, {}, {hand_piece(2, g, 0, /*arena_offset=*/0)});
  hand_step(flat, {}, {}, {}, {hand_piece(3, g, 0, /*arena_offset=*/g)});
  hand_finish(flat, /*pull_ahead=*/1, /*max_workspace=*/0, /*stream_arena_bytes=*/2 * g);
  const int kinds[] = {FLYX_RES_STEP_EMBED, FLYX_RES_STEP_LAYER, FLYX_RES_STEP_LAYER, FLYX_RES_STEP_HEAD};
  const int visits[] = {-1, 0, 1, -1};
  for (size_t i = 0; i < 4; ++i) {
    flat.steps[i].kind = kinds[i];
    flat.steps[i].visit = visits[i];
    flat.steps[i].physical_layer = visits[i];
  }
  flat.header.rows = 8;
  flat.header.pass_rows = 8;
  rt.load_plan(flat.c_plan());

  const int emb = rt.find_object_by_key(901), l0 = rt.find_object_by_key(902);
  const int l1 = rt.find_object_by_key(903), head = rt.find_object_by_key(904);
  uint8_t *p_emb = nullptr, *p_l0 = nullptr, *p_l1 = nullptr, *p_head = nullptr;
  install_paged_weight_bindings_for_test(&bm,
                                         {
                                             {emb, int(ObjectClass::embed_weights), -1, g, &p_emb, 0, true},
                                             {l0, int(ObjectClass::dense_weights), 0, g, &p_l0, 0, true},
                                             {l1, int(ObjectClass::dense_weights), 1, g, &p_l1, 0, true},
                                             {head, int(ObjectClass::head_weights), -1, g, &p_head, 0, true},
                                         },
                                         {});
  EXPECT(has_paged_weights(&bm) && rt.has_plan() && rt.plan_phase() == 0u && rt.plan_rows() == 8);
  EXPECT(rt.is_resident_object(emb) && rt.is_resident_object(l0));
  // The streamed weights' bound addresses: their fixed VAs, unmapped between the plan's steps.
  EXPECT(p_l1 == rt.objects().get(l1).fixed_device_ptr() && p_head == rt.objects().get(head).fixed_device_ptr());
  EXPECT(!rt.objects().get(l1).device_range_mapped(0, g) && !rt.objects().get(head).device_range_mapped(0, g));

  const std::vector<StepNeed> needs{{FLYX_RES_STEP_EMBED, -1, 0, 0},
                                    {FLYX_RES_STEP_LAYER, 0, 0, 0},
                                    {FLYX_RES_STEP_LAYER, 1, 0, 0},
                                    {FLYX_RES_STEP_HEAD, -1, 0, 0}};
  // The plan's own shape: admitted under it (begin_step binds each streamed weight to its arena slice in its step).
  {
    PassAdmission a = PagedPassScope::admit(&bm, 8, 0, /*layer_major=*/false, /*active=*/true, nullptr,
                                            /*aligned_slices=*/true, needs);
    EXPECT(a.plan_active() && a.preflight().error.empty());
  }
  // Five rows, every step opened: layer 1 and the head would be read on their unmapped fixed VAs.  Refused by name.
  std::string what;
  try {
    (void)PagedPassScope::admit(&bm, 5, 0, false, true, nullptr, true, needs);
  } catch (const std::logic_error& e) {
    what = e.what();
  }
  EXPECT(what.find("a prefill pass of 5 rows runs without the published plan") != std::string::npos);
  EXPECT(what.find("its rows differ") != std::string::npos);
  EXPECT(what.find("streams 2 weight object(s)") != std::string::npos);
  EXPECT(what.find("first 'L1_dense' [0, ") != std::string::npos);
  // A refusal started nothing: no pass, no direct hold, the weights where they were bound.
  EXPECT(!rt.executor().in_pass() && rt.direct_seq() == nullptr);
  EXPECT(p_l1 == rt.objects().get(l1).fixed_device_ptr() && !rt.objects().get(l1).device_range_mapped(0, g));
  // Layer 1's span and the head's idle (a pass that skips them whole): it reads resident weights alone, admitted.
  {
    const std::vector<char> opens{1, 1, 0, 0};
    PassAdmission a = PagedPassScope::admit(&bm, 5, 0, false, true, nullptr, true, needs, opens);
    EXPECT(!a.plan_active());
  }
  // Only the head idle: layer 1 is still read, refused.
  {
    const std::vector<char> opens{1, 1, 1, 0};
    EXPECT(throws_type<std::logic_error>(
        [&] { (void)PagedPassScope::admit(&bm, 5, 0, false, true, nullptr, true, needs, opens); }));
  }
  // Inactive (a round's traversal): nothing checked.
  EXPECT(!PagedPassScope::admit(&bm, 5, 0, false, /*active=*/false, nullptr, true, needs).plan_active());
  // The pages the bound addresses have decide, not the plan's keep: with both fixed VAs mapped the pass is admitted.
  rt.objects().map_device(l1, g);
  rt.objects().map_device(head, g);
  {
    PassAdmission a = PagedPassScope::admit(&bm, 5, 0, false, true, nullptr, true, needs);
    EXPECT(!a.plan_active());
  }
  rt.objects().unmap_device(head);
  rt.objects().unmap_device(l1);
}

// A pass with no matching plan holds an FP8 K/V object's planes directly (ensure_direct_kv_mapped): the data plane from
// offset 0 (ensure_direct_range) and the scale plane from its scale offset (ensure_direct_span).  A publish that keeps the
// session's state (preserve_resident_kv) saves both to host memory before unmapping them, byte for byte, and marks both
// valid, so the next plan's pull of the prior positions' scales finds them.  Saving the data plane alone left the scale
// plane with no host copy: the Inkling-2 layer-major pageable case's "no valid host copy for K/V visit 0 (L0) K
// [8648, 8704)" (scales of the 128-slot ring's slots 57..63), and a decode plan reading the scales a page held before.
void test_direct_kv_preserve_saves_scale_plane() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();
  const size_t data = g, scales = g / 8;  // [data plane][scale plane], the scale plane from offset `data`
  flyx::plan::FlatResourcePlan flat;
  hand_add_object(flat, "K/V visit 0 (L0) K", FLYX_RES_OBJ_KV_EXACT, /*key=*/961, 2 * g, /*resident=*/0,
                  /*persistent=*/1);
  hand_step(flat, {}, {}, {}, {});
  hand_finish(flat, /*pull_ahead=*/1, /*max_workspace=*/0, /*stream_arena_bytes=*/g);
  rt.load_plan(flat.c_plan());
  const int k = rt.find_object_by_key(961);
  EXPECT(k >= 0);
  if (k < 0) return;

  cudaStream_t st = nullptr;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  rt.ensure_direct_range(k, data, st, /*zero=*/false);
  rt.ensure_direct_span(k, data, scales, st, /*zero=*/false);
  EXPECT(rt.has_direct_kv_holds());
  std::vector<uint8_t> want(data + scales);
  for (size_t i = 0; i < want.size(); ++i) want[i] = uint8_t((i * 29u + 7u) & 0xFFu);
  CK(cudaMemcpyAsync(rt.objects().get(k).device_ptr(), want.data(), want.size(), cudaMemcpyHostToDevice, st));
  CK(cudaStreamSynchronize(st));

  rt.load_plan(flat.c_plan(), /*preserve_resident_kv=*/true);
  const ObjectRecord& rec = rt.objects().get(k);
  EXPECT(!rt.has_direct_kv_holds());
  EXPECT(rec.host_range_valid(0, data));
  EXPECT(rec.host_range_valid(data, scales));  // v14 saved [0, data) alone
  EXPECT(rec.host_ptr() != nullptr && std::memcmp(rec.host_ptr(), want.data(), want.size()) == 0);
  // Past the planes held: never mapped, never written, not claimed valid.
  EXPECT(!rec.host_range_valid(data + scales, 1));
  CK(cudaStreamDestroy(st));
  rt.load_plan(nullptr);
}

// When snapshot_load or restore commits bytes to host_valid while a KV/ShortConv object has no device pages mapped,
// ensure_direct_range and ensure_direct_span must replay intersecting host_valid intervals to device on the caller's
// stream and subtract only the replayed intervals from host_valid (leaving unmapped tail planes such as FP8 scales
// valid until their own span is mapped).
void test_direct_kv_replays_host_valid_per_span() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();
  const size_t data = g, scales = g / 8;
  flyx::plan::FlatResourcePlan flat;
  hand_add_object(flat, "K/V visit 0 (L0) K", FLYX_RES_OBJ_KV_EXACT, /*key=*/962, 2 * g, /*resident=*/0,
                  /*persistent=*/1);
  hand_step(flat, {}, {}, {}, {});
  hand_finish(flat, /*pull_ahead=*/1, /*max_workspace=*/0, /*stream_arena_bytes=*/g);
  rt.load_plan(flat.c_plan());
  const int k = rt.find_object_by_key(962);
  EXPECT(k >= 0);
  if (k < 0) return;

  std::vector<uint8_t> want_data(data), want_scales(scales);
  for (size_t i = 0; i < data; ++i) want_data[i] = uint8_t((i * 31u + 13u) & 0xFFu);
  for (size_t i = 0; i < scales; ++i) want_scales[i] = uint8_t((i * 17u + 5u) & 0xFFu);

  auto& objs = rt.objects();
  objs.ensure_host_backing_range(k, 0, data + scales);
  std::memcpy(objs.get(k).host_ptr(), want_data.data(), data);
  std::memcpy(objs.get(k).host_ptr() + data, want_scales.data(), scales);
  objs.add_host_valid_range(k, 0, data);
  objs.add_host_valid_range(k, data, scales);

  cudaStream_t st = nullptr;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  rt.ensure_direct_range(k, data, st, /*zero=*/false);
  CK(cudaStreamSynchronize(st));
  std::vector<uint8_t> got_data(data, 0);
  CK(cudaMemcpy(got_data.data(), objs.get(k).device_ptr(), data, cudaMemcpyDeviceToHost));
  EXPECT(got_data == want_data);
  EXPECT(!objs.get(k).host_range_valid(0, data));
  EXPECT(objs.get(k).host_range_valid(data, scales));

  rt.ensure_direct_span(k, data, scales, st, /*zero=*/false);
  CK(cudaStreamSynchronize(st));
  std::vector<uint8_t> got_scales(scales, 0);
  CK(cudaMemcpy(got_scales.data(), objs.get(k).device_ptr() + data, scales, cudaMemcpyDeviceToHost));
  EXPECT(got_scales == want_scales);
  EXPECT(objs.get(k).host_valid.empty());

  CK(cudaStreamDestroy(st));
  rt.load_plan(nullptr);
}

// Unified Disk->Final skeleton loader (paged_skeleton=1): verifies that opening a model in skeleton mode allocates
// zero target weight GPU memory and zero legacy offload structures (no LayerRing, no MappedExperts), reports exact
// packed object sizes via phase=3 out_object_bytes, and materializes resident/pinned/pageable objects in phase=2
// bit-for-bit identical to the legacy open_layout + migrate_weights path.
void test_paged_skeleton_materialize_and_parity() {
  constexpr int H = 2048, I = 2048, E = 4, V = 16;
  const size_t gu_row = size_t(H) / 64 * 36;
  const size_t dn_row = size_t(I) / 64 * 36;
  std::vector<uint8_t> gu_data(size_t(E) * 2 * I * gu_row);
  std::vector<uint8_t> dn_data(size_t(E) * H * dn_row);
  for (size_t i = 0; i < gu_data.size(); ++i) gu_data[i] = uint8_t(1 + (i * 13 + i / 509) % 63);
  for (size_t i = 0; i < dn_data.size(); ++i) dn_data[i] = uint8_t(1 + (i * 17 + i / 613) % 63);
  std::vector<float> gu_sc(static_cast<size_t>(E));
  std::vector<float> dn_sc(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) {
    gu_sc[size_t(e)] = 0.05f + 0.01f * float(e);
    dn_sc[size_t(e)] = 0.04f + 0.02f * float(e);
  }
  std::vector<uint16_t> router_data(size_t(E) * H, 0x3C00u);
  std::vector<uint16_t> tok_data(size_t(V) * H, 0x3C00u);
  // Give the tied head distinct rows while keeping token zero as the greedy input across rounds.
  for (int v = 1; v < V; ++v)
    for (int h = v; h < H; h += 16) tok_data[size_t(v) * H + h] = 0;
  std::vector<float> norm_data(H, 1.f);

  flyx_tensor_view views[] = {
      {"tok", FLYX_DT_BF16, 2, {V, H}, tok_data.data(), tok_data.size() * 2},
      {"norm", FLYX_DT_F32, 1, {H}, norm_data.data(), norm_data.size() * 4},
      {"gate_up", FLYX_DT_GGML_NVFP4, 3, {E, 2 * I, H}, gu_data.data(), gu_data.size()},
      {"down", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn_data.data(), dn_data.size()},
      {"router", FLYX_DT_BF16, 2, {E, H}, router_data.data(), router_data.size() * 2},
      {"gate_up.scale", FLYX_DT_F32, 1, {E}, gu_sc.data(), gu_sc.size() * 4},
      {"down.scale", FLYX_DT_F32, 1, {E}, dn_sc.data(), dn_sc.size() * 4},
  };
  flyx_weight weights[] = {
      {&views[0]}, {&views[1]}, {&views[2], nullptr, &views[5]}, {&views[3], nullptr, &views[6]}, {&views[4]},
  };
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  blocks[1].moe.hidden = H;
  blocks[1].moe.inter = I;
  blocks[1].moe.n_experts = E;
  blocks[1].moe.top_k = E;  // Every round routes to resident, pinned and pageable weights.
  blocks[1].moe.gating = 1;
  blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
  blocks[1].moe.gate_up = 2;
  blocks[1].moe.down = 3;
  blocks[1].moe.router = 4;
  blocks[1].moe.router_bias = -1;
  blocks[1].moe.gate = blocks[1].moe.up = -1;
  blocks[1].moe.gate_b = blocks[1].moe.up_b = blocks[1].moe.down_b = blocks[1].moe.router_logit_b = -1;
  blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
  blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};

  flyx_model_desc d{};
  d.vocab = V;
  d.hidden = H;
  d.weights = weights;
  d.n_weights = 5;
  d.blocks = blocks;
  d.n_blocks = 3;

  const flyx_backend_api* api = flyx_backend_get_api();
  struct CloseGuard {
    const flyx_backend_api* api = nullptr;
    flyx_bmodel* m = nullptr;
    ~CloseGuard() {
      if (m) api->close(m);
    }
  };

  // 1. Open in skeleton mode: 0 target GPU weight bytes, 0 LayerRing, 0 MappedExperts.
  flyx_open_options sk_opts{};
  sk_opts.options = "paged_skeleton=1,head_cert=0,moe_nvfp4_rounds=q8,moe_situ=exact,expert_hybrid_wait_us=200000";
  CloseGuard sk_g{api, nullptr};
  const int sk_rc = api->open(&d, &sk_opts, &sk_g.m);
  if (sk_rc != 0 || !sk_g.m) {
    std::fprintf(stderr, "paged_skeleton open failed rc=%d err=%s\n", sk_rc,
                 api->last_error ? api->last_error() : "(null)");
  }
  EXPECT(sk_rc == 0 && sk_g.m != nullptr);
  if (!sk_g.m) return;
  flyx_bmodel* ms = sk_g.m;
  EXPECT(ms->skeleton != nullptr);
  EXPECT(ms->skeleton_mode);
  EXPECT(!ms->offload && ms->cpu_execution);
  EXPECT(ms->cpu_execution && ms->cpu_execution->max_k() == H && ms->cpu_execution->max_n() == 2 * I);
  // Skeleton plan_facts must already report bit-exact CPU order from described_experts metadata before Phase 2.
  {
    flyx_plan_facts pf{};
    EXPECT(api->plan_facts && api->plan_facts(ms, &pf) == 0);
    EXPECT(pf.exact_situ != 0 && pf.cpu_gpu_order != 0);
  }
  EXPECT(ms->bytes == 0);
  uint64_t mig_bytes = 123;
  EXPECT(api->legacy_migratable_host_bytes && api->legacy_migratable_host_bytes(ms, &mig_bytes) == 0 && mig_bytes == 0);

  // 2. Open reference legacy model with open_layout.
  const flyx_layer_residency init_layout[3] = {{1, 0}, {1, E}, {1, 0}};
  flyx_open_layout_options lg_opts{};
  lg_opts.open.options = "head_cert=0";
  lg_opts.layer_residency = init_layout;
  lg_opts.n_layer_residency = 3;
  CloseGuard lg_g{api, nullptr};
  const int lg_rc = api->open_layout ? api->open_layout(&d, &lg_opts, &lg_g.m) : -1;
  if (lg_rc != 0 || !lg_g.m) {
    std::fprintf(stderr, "legacy open_layout failed rc=%d err=%s\n", lg_rc,
                 api->last_error ? api->last_error() : "(null)");
  }
  EXPECT(lg_rc == 0 && lg_g.m != nullptr);
  if (!lg_g.m) return;
  flyx_bmodel* ml = lg_g.m;

  // Build identical ResourceManifest over embed, dense L0, 4 single-expert groups (mix of resident/pinned/pageable),
  // and tied head.
  using namespace flyx::interfaces;
  const PagedExpertLayer pel = paged_expert_layer(d.weights, d.n_weights, blocks[1].moe, /*packed_blocks=*/true);
  const uint64_t grp_bytes = pel.group(1).offsets.bytes;
  const uint64_t tok_bytes = std::max<uint64_t>(256ull << 10, tok_data.size() * 2);
  const uint64_t dense_bytes = std::max<uint64_t>(256ull << 10, router_data.size() * 2 + norm_data.size() * 4);
  const uint64_t head_bytes = std::max<uint64_t>(256ull << 10, norm_data.size() * 4);

  ResourceManifest man;
  auto add_obj = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx, uint64_t bytes, int part = 0,
                     int first = 0, int count = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, idx};
    o.part = part;
    o.bytes = bytes;
    o.expert_first = uint32_t(first);
    o.expert_count = uint32_t(count);
    return man.add_object(o);
  };
  const int emb_oid = add_obj("embed", ObjectKind::embed_weights, OwnerKind::model, 0, tok_bytes);
  const int head_oid = add_obj("head", ObjectKind::head_weights, OwnerKind::model, 1, head_bytes);
  const int dense_oid = add_obj("L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0, dense_bytes);
  int exp_oids[E];
  const char* exp_names[E] = {"L0.exp0", "L0.exp1", "L0.exp2", "L0.exp3"};
  for (int e = 0; e < E; ++e)
    exp_oids[e] = add_obj(exp_names[e], ObjectKind::expert_group, OwnerKind::layer, 0, grp_bytes, e, e, 1);

  ResourceStep s0, s1, s2;
  s0.kind = StepKind::embed;
  s0.name = "embed";
  s0.uses.push_back({emb_oid, 0, tok_bytes, Access::read, 0, 0, 0, 0});
  s1.kind = StepKind::layer;
  s1.name = "L0";
  s1.visit = 0;
  s1.physical_layer = 0;
  s1.uses.push_back({dense_oid, 0, dense_bytes, Access::read, 0, 0, 0, 0});
  for (int e = 0; e < E; ++e) s1.uses.push_back({exp_oids[e], 0, grp_bytes, Access::read, 0, 0, 0, 0});
  s2.kind = StepKind::head;
  s2.name = "head";
  s2.uses.push_back({head_oid, 0, head_bytes, Access::read, 0, 0, 0, 0});
  man.steps = {s0, s1, s2};

  // Mix all 3 tiers: exp0 & exp1 resident on GPU, exp2 pinned host, exp3 pageable host; embed/dense/head resident.
  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(man);
  wp.keep[size_t(emb_oid)] = flyx::plan::Keep::resident;
  wp.keep[size_t(dense_oid)] = flyx::plan::Keep::resident;
  wp.keep[size_t(head_oid)] = flyx::plan::Keep::resident;
  wp.keep[size_t(exp_oids[0])] = flyx::plan::Keep::resident;
  wp.keep[size_t(exp_oids[1])] = flyx::plan::Keep::resident;
  wp.host_pageable.assign(man.objects.size(), 0);
  wp.host_pageable[size_t(exp_oids[3])] = 1;
  const auto wr = flyx::plan::walk(man, wp);
  EXPECT(wr.valid);
  const auto arena = flyx::plan::plan_stream_arena(man, wp, wr);
  EXPECT(arena.valid);
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = 4;
  req.pass_rows = 4;

  // 3. Phase 3 on skeleton: VA reserve + exact packed bytes probe without materializing weights.
  auto flat_p3 = flyx::plan::flatten_resource_plan(man, wr, req, 0, nullptr, &wp, &arena);
  std::vector<uint64_t> probed_sk(man.objects.size(), 0);
  flat_p3.mutable_c_plan()->phase = 3u;
  flat_p3.mutable_c_plan()->out_object_bytes = probed_sk.data();
  EXPECT(api->set_resource_plan(ms, flat_p3.c_plan()) == 0);
  EXPECT(ms->skeleton != nullptr);  // still unmaterialized after phase=3
  EXPECT(probed_sk[size_t(emb_oid)] >= tok_data.size() * 2);
  EXPECT(probed_sk[size_t(dense_oid)] > 0);
  for (int e = 0; e < E; ++e) EXPECT(probed_sk[size_t(exp_oids[e])] == grp_bytes);

  // 4. Phase 2 on both skeleton (Disk->Final materialize) and legacy (migrate_weights).
  auto flat_p2_sk = flyx::plan::flatten_resource_plan(man, wr, req, 0, nullptr, &wp, &arena);
  std::vector<uint64_t> post_sk(man.objects.size(), 0);
  flat_p2_sk.mutable_c_plan()->phase = 2u;
  flat_p2_sk.mutable_c_plan()->out_object_bytes = post_sk.data();
  EXPECT(api->set_resource_plan(ms, flat_p2_sk.c_plan()) == 0);
  EXPECT(ms->skeleton == nullptr);
  EXPECT(!ms->offload && ms->cpu_execution);
  EXPECT(ms->cpu_execution && ms->cpu_execution->max_k() == H && ms->cpu_execution->max_n() == 2 * I);
  EXPECT(ms->paged_weights != nullptr);
  EXPECT(std::get<MoeBlock>(ms->blocks[1]).paged_groups.size() == static_cast<size_t>(E));
  EXPECT(std::get<MoeBlock>(ms->blocks[1]).mapped == nullptr);
  for (size_t i = 0; i < man.objects.size(); ++i) EXPECT(post_sk[i] == probed_sk[i]);
  {
    flyx_plan_facts pf{};
    EXPECT(api->plan_facts && api->plan_facts(ms, &pf) == 0);
    EXPECT(pf.exact_situ != 0 && pf.cpu_gpu_order != 0);
    uint32_t caps[4] = {}, n_caps = 0;
    EXPECT(api->cold_layer_caps && api->cold_layer_caps(ms, caps, 4, &n_caps) == 0 && n_caps == 1);
    const uint32_t want_bits = FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_CPU_EXACT;
    EXPECT((caps[0] & want_bits) == want_bits);
  }

  auto flat_p2_lg = flyx::plan::flatten_resource_plan(man, wr, req, 0, nullptr, &wp, &arena);
  flat_p2_lg.mutable_c_plan()->phase = 2u;
  EXPECT(api->set_resource_plan(ml, flat_p2_lg.c_plan()) == 0);

  // 5. Verify byte-for-byte parity on every expert group (resident GPU + pinned host + pageable host).
  auto read_obj = [](flyx_bmodel* m, uint64_t key, uint64_t bytes) -> std::vector<uint8_t> {
    std::vector<uint8_t> out(size_t(bytes), 0);
    const int tid = m->paged->find_object_by_key(key);
    EXPECT(tid >= 0);
    if (tid < 0) return out;
    const ObjectRecord& rec = m->paged->objects().get(tid);
    if (m->paged->is_resident_object(tid)) {
      const uint8_t* dev = m->paged->resident_device_ptr(tid);
      EXPECT(dev != nullptr);
      if (dev) CK(cudaMemcpy(out.data(), dev, size_t(bytes), cudaMemcpyDeviceToHost));
    } else {
      EXPECT(rec.host_ptr() != nullptr);
      if (rec.host_ptr()) std::memcpy(out.data(), rec.host_ptr(), size_t(bytes));
    }
    return out;
  };
  for (int e = 0; e < E; ++e) {
    const uint64_t key = man.objects[size_t(exp_oids[e])].key;
    const std::vector<uint8_t> sk_bytes = read_obj(ms, key, grp_bytes);
    const std::vector<uint8_t> lg_bytes = read_obj(ml, key, grp_bytes);
    EXPECT(sk_bytes == lg_bytes);
  }
  // Two sessions predate the first CPU plan. A pageable group stages through the GPU table
  // while a different group in the same layer is handed to the CPU via the session mailbox.
  auto ok = [&](int rc) {
    if (rc) throw std::runtime_error(api->last_error());
  };
  const flyx_node nodes[] = {{FLYX_NODE_RUN, 0}, {FLYX_NODE_RUN, 1}, {FLYX_NODE_RUN, 2},
                             {FLYX_NODE_ACCEPT, -1}, {FLYX_NODE_COMMIT, -1}};
  const flyx_program round{FLYX_PHASE_ROUND, 0, 1, 5, nodes};
  flyx_plan* raw = nullptr;
  ok(api->lower(ms, &round, &raw));
  std::unique_ptr<flyx_plan, decltype(api->plan_free)> rd(raw, api->plan_free);
  auto session = [&] {
    flyx_seq* seq = nullptr;
    ok(api->seq_new(ms, 32, &seq));
    return std::unique_ptr<flyx_seq, decltype(api->seq_free)>(seq, api->seq_free);
  };
  auto a = session(), b = session();
  EXPECT(!ms->cpu_workers() && !a->own.hybrid_box && !b->own.hybrid_box);
  req.phase = ManifestPhase::decode;
  req.rows = req.pass_rows = 1;
  for (int e : {2, 3}) wp.keep[exp_oids[e]] = flyx::plan::Keep::host_read;
  auto publish = [&](bool cpu, bool prefer_gpu = false) {
    wp.cold_splits.clear();
    if (prefer_gpu) {
      wp.cold_splits.resize(size_t(man.objects[exp_oids[2]].owner.index) + 1);
      auto& cost = wp.cold_splits.back();
      cost.gpu_read_ns = 100;
      cost.cpu_read_ns = 1000000;
      cost.resident_ns = 10;
    }
    wp.compute_target.assign(man.objects.size(), FLYX_RES_COMPUTE_GPU);
    wp.compute_target[exp_oids[2]] = cpu ? FLYX_RES_COMPUTE_CPU : FLYX_RES_COMPUTE_GPU_HOST_READ;
    wp.compute_target[exp_oids[3]] = FLYX_RES_COMPUTE_GPU_HOST_READ;
    auto walk = flyx::plan::walk(man, wp);
    EXPECT(walk.valid);
    auto plan = flyx::plan::flatten_resource_plan(man, walk, req, 0, nullptr, &wp);
    plan.mutable_c_plan()->phase = 1;
    ok(api->set_resource_plan(ms, plan.c_plan()));
    const auto& moe = std::get<MoeBlock>(ms->blocks[1]);
    EXPECT(moe.paged_any_cpu_compute == cpu && moe.paged_any_pageable_cold);
    EXPECT((moe.paged_split.gpu_read_ns != 0) == prefer_gpu);
    uint8_t mask[E]{};
    CK(cudaMemcpy(mask, moe.paged_cpu_ok_dev, sizeof(mask), cudaMemcpyDeviceToHost));
    for (int e = 0; e < E; ++e) EXPECT(mask[e] == (cpu && e == 2));
  };
  auto run = [&](flyx_seq* seq, uint32_t handed) {
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = 16;
    flyx_round_result result{};
    ok(api->launch(rd.get(), seq, &gen));
    ok(api->read(seq, &result));
    HybridVisit visit{};
    CK(cudaMemcpy(&visit, seq->own.hybrid_visit, sizeof(visit), cudaMemcpyDeviceToHost));
    EXPECT(visit.handed == handed);
    EXPECT(visit.landed_late == 0);
    std::vector<float> logits(V);
    ok(api->logits(seq, 0, logits.data()));
    return logits;
  };
  publish(false);
  const auto reference = run(a.get(), 0);
  EXPECT(reference[0] > reference[1]);
  publish(true);
  EXPECT(run(b.get(), 1) == reference);
  EXPECT(run(a.get(), 1) == reference);
  EXPECT(a->own.hybrid_box && b->own.hybrid_box && a->own.hybrid_box != b->own.hybrid_box);
  a.reset();
  publish(false);
  EXPECT(run(b.get(), 1) == reference);
  publish(true);
  EXPECT(run(b.get(), 2) == reference);
  // Only costs change. Replay must see the new policy even with unchanged addresses and CPU eligibility.
  publish(true, true);
  EXPECT(run(b.get(), 2) == reference);
  publish(true);
  EXPECT(run(b.get(), 3) == reference);
}

// Paged separate gate/up (e.g. Qwen4) CPU cold experts: verifies skeleton mailbox sizing and plan_facts cpu_gpu_order,
// Phase 2 materialization with mixed resident/pinned/pageable tiers, bit-exact R=1 and R=2 decode parity against the
// GPU path, and bit-exact late GPU fallback through ExpertGroupTable gt_up.
void test_paged_separate_gate_up_cpu_cold_parity() {
  constexpr int H = 512, I = 512, E = 4, V = 16;
  const size_t gu_row = size_t(H) / 64 * 36;
  const size_t dn_row = size_t(I) / 64 * 36;
  std::vector<uint8_t> gate_data(size_t(E) * I * gu_row);
  std::vector<uint8_t> up_data(size_t(E) * I * gu_row);
  std::vector<uint8_t> dn_data(size_t(E) * H * dn_row);
  for (size_t i = 0; i < gate_data.size(); ++i) gate_data[i] = uint8_t(1 + (i * 13 + i / 509) % 63);
  for (size_t i = 0; i < up_data.size(); ++i) up_data[i] = uint8_t(1 + (i * 29 + i / 401) % 63);
  for (size_t i = 0; i < dn_data.size(); ++i) dn_data[i] = uint8_t(1 + (i * 17 + i / 613) % 63);
  std::vector<float> gate_sc(static_cast<size_t>(E)), up_sc(static_cast<size_t>(E)), dn_sc(static_cast<size_t>(E));
  for (int e = 0; e < E; ++e) {
    gate_sc[size_t(e)] = 0.05f + 0.01f * float(e);
    up_sc[size_t(e)] = 0.06f + 0.015f * float(e);
    dn_sc[size_t(e)] = 0.04f + 0.02f * float(e);
  }
  std::vector<uint16_t> router_data(size_t(E) * H, 0x3C00u);
  std::vector<uint16_t> tok_data(size_t(V) * H, 0x3C00u);
  for (int v = 1; v < V; ++v)
    for (int h = v; h < H; h += 16) tok_data[size_t(v) * H + h] = 0;
  std::vector<float> norm_data(H, 1.f);

  flyx_tensor_view views[] = {
      {"tok", FLYX_DT_BF16, 2, {V, H}, tok_data.data(), tok_data.size() * 2},
      {"norm", FLYX_DT_F32, 1, {H}, norm_data.data(), norm_data.size() * 4},
      {"gate", FLYX_DT_GGML_NVFP4, 3, {E, I, H}, gate_data.data(), gate_data.size()},
      {"up", FLYX_DT_GGML_NVFP4, 3, {E, I, H}, up_data.data(), up_data.size()},
      {"down", FLYX_DT_GGML_NVFP4, 3, {E, H, I}, dn_data.data(), dn_data.size()},
      {"router", FLYX_DT_BF16, 2, {E, H}, router_data.data(), router_data.size() * 2},
      {"gate.scale", FLYX_DT_F32, 1, {E}, gate_sc.data(), gate_sc.size() * 4},
      {"up.scale", FLYX_DT_F32, 1, {E}, up_sc.data(), up_sc.size() * 4},
      {"down.scale", FLYX_DT_F32, 1, {E}, dn_sc.data(), dn_sc.size() * 4},
  };
  flyx_weight weights[] = {
      {&views[0]},
      {&views[1]},
      {&views[2], nullptr, &views[6]},
      {&views[3], nullptr, &views[7]},
      {&views[4], nullptr, &views[8]},
      {&views[5]},
  };
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed = {H, V, 0, 0, {-1, 0, 0.0, 1e-6}};
  blocks[1].kind = FLYX_BLOCK_MOE;
  blocks[1].moe.hidden = H;
  blocks[1].moe.inter = I;
  blocks[1].moe.n_experts = E;
  blocks[1].moe.top_k = E;
  blocks[1].moe.gating = 1;
  blocks[1].moe.norm = {1, 0, 0.0, 1e-6};
  blocks[1].moe.gate_up = -1;
  blocks[1].moe.separate_gate_up = 1;
  blocks[1].moe.gate = 2;
  blocks[1].moe.up = 3;
  blocks[1].moe.down = 4;
  blocks[1].moe.router = 5;
  blocks[1].moe.router_bias = -1;
  blocks[1].moe.gate_b = blocks[1].moe.up_b = blocks[1].moe.down_b = blocks[1].moe.router_logit_b = -1;
  blocks[1].moe.post_conv = blocks[1].moe.res_query = blocks[1].moe.sconv = -1;
  blocks[1].moe.loop_ctrl_down = blocks[1].moe.loop_ctrl_gain = blocks[1].moe.loop_ctrl_forget = -1;
  blocks[2].kind = FLYX_BLOCK_HEAD;
  blocks[2].head = {H, V, {1, 0, 0.0, 1e-6}, 0, V, 0.f, 0};

  flyx_model_desc d{};
  d.vocab = V;
  d.hidden = H;
  d.weights = weights;
  d.n_weights = 6;
  d.blocks = blocks;
  d.n_blocks = 3;

  const flyx_backend_api* api = flyx_backend_get_api();
  struct CloseGuard {
    const flyx_backend_api* api = nullptr;
    flyx_bmodel* m = nullptr;
    ~CloseGuard() {
      if (m) api->close(m);
    }
  };
  flyx_open_options sk_opts{};
  sk_opts.options = "paged_skeleton=1,head_cert=0,moe_nvfp4_rounds=q8,moe_situ=exact,expert_hybrid_wait_us=200000";
  CloseGuard sk_g{api, nullptr};
  EXPECT(api->open(&d, &sk_opts, &sk_g.m) == 0 && sk_g.m != nullptr);
  if (!sk_g.m) return;
  flyx_bmodel* ms = sk_g.m;
  EXPECT(ms->skeleton != nullptr && ms->skeleton_mode);
  EXPECT(ms->cpu_execution && ms->cpu_execution->max_k() == H && ms->cpu_execution->max_n() == 2 * I);
  {
    flyx_plan_facts pf{};
    EXPECT(api->plan_facts && api->plan_facts(ms, &pf) == 0);
    EXPECT(pf.exact_situ != 0 && pf.cpu_gpu_order != 0);
  }

  using namespace flyx::interfaces;
  const PagedExpertLayer pel = paged_expert_layer(d.weights, d.n_weights, blocks[1].moe, /*packed_blocks=*/true);
  const uint64_t grp_bytes = pel.group(1).offsets.bytes;
  const uint64_t tok_bytes = std::max<uint64_t>(256ull << 10, tok_data.size() * 2);
  const uint64_t dense_bytes = std::max<uint64_t>(256ull << 10, router_data.size() * 2 + norm_data.size() * 4);
  const uint64_t head_bytes = std::max<uint64_t>(256ull << 10, norm_data.size() * 4);
  ResourceManifest man;
  auto add_obj = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx, uint64_t bytes, int part = 0,
                     int first = 0, int count = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {ok, idx};
    o.part = part;
    o.bytes = bytes;
    o.expert_first = uint32_t(first);
    o.expert_count = uint32_t(count);
    return man.add_object(o);
  };
  const int emb_oid = add_obj("embed", ObjectKind::embed_weights, OwnerKind::model, 0, tok_bytes);
  const int head_oid = add_obj("head", ObjectKind::head_weights, OwnerKind::model, 1, head_bytes);
  const int dense_oid = add_obj("L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0, dense_bytes);
  int exp_oids[E];
  const char* exp_names[E] = {"L0.exp0", "L0.exp1", "L0.exp2", "L0.exp3"};
  for (int e = 0; e < E; ++e)
    exp_oids[e] = add_obj(exp_names[e], ObjectKind::expert_group, OwnerKind::layer, 0, grp_bytes, e, e, 1);

  ResourceStep s0, s1, s2;
  s0.kind = StepKind::embed;
  s0.name = "embed";
  s0.uses.push_back({emb_oid, 0, tok_bytes, Access::read, 0, 0, 0, 0});
  s1.kind = StepKind::layer;
  s1.name = "L0";
  s1.visit = 0;
  s1.physical_layer = 0;
  s1.uses.push_back({dense_oid, 0, dense_bytes, Access::read, 0, 0, 0, 0});
  for (int e = 0; e < E; ++e) s1.uses.push_back({exp_oids[e], 0, grp_bytes, Access::read, 0, 0, 0, 0});
  s2.kind = StepKind::head;
  s2.name = "head";
  s2.uses.push_back({head_oid, 0, head_bytes, Access::read, 0, 0, 0, 0});
  man.steps = {s0, s1, s2};

  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(man);
  wp.keep[size_t(emb_oid)] = flyx::plan::Keep::resident;
  wp.keep[size_t(dense_oid)] = flyx::plan::Keep::resident;
  wp.keep[size_t(head_oid)] = flyx::plan::Keep::resident;
  wp.keep[size_t(exp_oids[0])] = flyx::plan::Keep::resident;
  wp.keep[size_t(exp_oids[1])] = flyx::plan::Keep::resident;
  wp.host_pageable.assign(man.objects.size(), 0);
  wp.host_pageable[size_t(exp_oids[3])] = 1;
  const auto wr = flyx::plan::walk(man, wp);
  EXPECT(wr.valid);
  const auto arena = flyx::plan::plan_stream_arena(man, wp, wr);
  EXPECT(arena.valid);
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = 4;

  auto flat_p2 = flyx::plan::flatten_resource_plan(man, wr, req, 0, nullptr, &wp, &arena);
  flat_p2.mutable_c_plan()->phase = 2u;
  EXPECT(api->set_resource_plan(ms, flat_p2.c_plan()) == 0);
  {
    uint32_t caps[4] = {}, n_caps = 0;
    EXPECT(api->cold_layer_caps && api->cold_layer_caps(ms, caps, 4, &n_caps) == 0 && n_caps == 1);
    const uint32_t want_bits = FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_CPU_EXACT;
    EXPECT((caps[0] & want_bits) == want_bits);
  }

  auto ok = [&](int rc) {
    if (rc) throw std::runtime_error(api->last_error());
  };
  const flyx_node nodes1[] = {{FLYX_NODE_RUN, 0}, {FLYX_NODE_RUN, 1}, {FLYX_NODE_RUN, 2},
                              {FLYX_NODE_ACCEPT, -1}, {FLYX_NODE_COMMIT, -1}};
  const flyx_node nodes2[] = {{FLYX_NODE_GIVEN, 0}, {FLYX_NODE_RUN, 0}, {FLYX_NODE_RUN, 1},
                              {FLYX_NODE_RUN, 2},   {FLYX_NODE_ACCEPT, -1}, {FLYX_NODE_COMMIT, -1}};
  const flyx_program prog1{FLYX_PHASE_ROUND, 0, 1, 5, nodes1};
  const flyx_program prog2{FLYX_PHASE_ROUND, 0, 2, 6, nodes2};
  flyx_plan *raw1 = nullptr, *raw2 = nullptr;
  ok(api->lower(ms, &prog1, &raw1));
  ok(api->lower(ms, &prog2, &raw2));
  std::unique_ptr<flyx_plan, decltype(api->plan_free)> rd1(raw1, api->plan_free);
  std::unique_ptr<flyx_plan, decltype(api->plan_free)> rd2(raw2, api->plan_free);

  auto session = [&] {
    flyx_seq* seq = nullptr;
    ok(api->seq_new(ms, 32, &seq));
    return std::unique_ptr<flyx_seq, decltype(api->seq_free)>(seq, api->seq_free);
  };
  auto s_gpu = session(), s_cpu = session();

  req.phase = ManifestPhase::decode;
  req.rows = req.pass_rows = 1;
  for (int e : {2, 3}) wp.keep[size_t(exp_oids[e])] = flyx::plan::Keep::host_read;
  auto publish = [&](bool cpu) {
    wp.compute_target.assign(man.objects.size(), FLYX_RES_COMPUTE_GPU);
    wp.compute_target[size_t(exp_oids[2])] = cpu ? FLYX_RES_COMPUTE_CPU : FLYX_RES_COMPUTE_GPU_HOST_READ;
    wp.compute_target[size_t(exp_oids[3])] = FLYX_RES_COMPUTE_GPU_HOST_READ;
    auto walk = flyx::plan::walk(man, wp);
    EXPECT(walk.valid);
    auto plan = flyx::plan::flatten_resource_plan(man, walk, req, 0, nullptr, &wp);
    plan.mutable_c_plan()->phase = 1;
    ok(api->set_resource_plan(ms, plan.c_plan()));
    const auto& moe = std::get<MoeBlock>(ms->blocks[1]);
    EXPECT(moe.separate_gate_up && moe.paged_any_cpu_compute == cpu && moe.paged_any_pageable_cold);
    if (cpu) EXPECT(moe.paged_hybrid_ready && moe.paged_hybrid_down);
  };

  auto run1 = [&](flyx_seq* seq, uint32_t want_handed, uint32_t want_late) {
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = 16;
    flyx_round_result result{};
    ok(api->launch(rd1.get(), seq, &gen));
    ok(api->read(seq, &result));
    HybridVisit visit{};
    CK(cudaMemcpy(&visit, seq->own.hybrid_visit, sizeof(visit), cudaMemcpyDeviceToHost));
    EXPECT(visit.handed == want_handed);
    EXPECT(visit.landed_late == want_late);
    std::vector<float> logits(V);
    ok(api->logits(seq, 0, logits.data()));
    return logits;
  };

  auto run2 = [&](flyx_seq* seq, int32_t drafts_at, uint32_t want_handed, uint32_t want_late) {
    const int32_t draft_tok = 1;
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = 16;
    gen.drafts = &draft_tok;
    gen.n_drafts = 1;
    gen.drafts_at = drafts_at;
    flyx_round_result result{};
    ok(api->launch(rd2.get(), seq, &gen));
    ok(api->read(seq, &result));
    HybridVisit visit{};
    CK(cudaMemcpy(&visit, seq->own.hybrid_visit, sizeof(visit), cudaMemcpyDeviceToHost));
    EXPECT(visit.handed == want_handed);
    EXPECT(visit.landed_late == want_late);
    std::vector<float> logits(2 * V);
    ok(api->logits(seq, 0, logits.data()));
    ok(api->logits(seq, 1, logits.data() + V));
    return logits;
  };

  // R=1 GPU reference vs CPU whole-expert parity.
  publish(false);
  const auto ref_r1 = run1(s_gpu.get(), 0, 0);
  const auto ref_r2 = run2(s_gpu.get(), 1, 0, 0);
  publish(true);
  EXPECT(run1(s_cpu.get(), 1, 0) == ref_r1);
  // R=2 (grouped BankRange{0, E}) CPU whole-expert parity.
  EXPECT(run2(s_cpu.get(), 1, 2, 0) == ref_r2);
  // Forced late/refused GPU fallback through ExpertGroupTable gt_up: must match GPU reference bit-for-bit.
  auto s_late = session();
  ms->cpu_workers()->quiesce();
  const auto late_r1 = run1(s_late.get(), 1, 1);
  ms->cpu_workers()->resume();
  EXPECT(late_r1 == ref_r1);
}

// ABI 115 demand-paged multi-span resident_spans on PagedRuntime + unpaged VmmDemandBuf:
// 1) Loading a 16g kv_exact with resident_spans {[0, 1g), [12g, 12g + 512 KiB)} maps only 2g (leaving the 11g gap
//    unmapped), preserves contents across span growth with 1-granule delta VMM (0 unmaps), supports grow_resident_span
//    and trim_resident_object_spans, and backs only active spans under Keep::host_read.
// 2) VmmDemandBuf reserves VA with 0 physical VRAM, grows prefix granules preserving contents, shrinks tail granules,
//    and returns its atomic tracker to 0 on release.
void test_demand_paged_resident_spans_and_vmm_demand_buf() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();
  const size_t scale_off = 12 * g;
  const size_t scale_len = 512ull << 10;

  auto build_plan = [&](size_t data_len, int keep, bool set_spans) {
    flyx::plan::FlatResourcePlan flat;
    hand_add_object(flat, "K/V demand K", FLYX_RES_OBJ_KV_EXACT, /*key=*/9901, 16 * g,
                    /*resident=*/keep == FLYX_RES_KEEP_RESIDENT ? 1 : 0, /*persistent=*/1);
    flat.objects[0].keep = uint8_t(keep);
    if (keep == FLYX_RES_KEEP_HOST_READ) {
      flat.objects[0].host_tier = uint8_t(FLYX_RES_HOST_PINNED);
    }
    if (set_spans) {
      flat.resident_spans.push_back(flyx_res_piece{0, 0, uint64_t(data_len), 0, 0});
      flat.resident_spans.push_back(flyx_res_piece{0, 0, uint64_t(scale_len), uint64_t(scale_off), 0});
    }
    hand_step(flat, {}, {}, {}, {});
    hand_finish(flat, /*pull_ahead=*/1, /*max_workspace=*/0, /*stream_arena_bytes=*/0);
    flat.header.phase = 1u;
    flat.rebind_pointers();
    return flat;
  };

  // Switching from decode to another session's prefill must not pack the preceding
  // session's entire 16g VA into the shared phase arena. Only two granules per prefix.
  {
    PagedRuntime shared(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    auto seed = build_plan(g, FLYX_RES_KEEP_RESIDENT, true);
    seed.header.phase = 2u;
    shared.load_plan(seed.c_plan());
    const int base = shared.find_object_by_key(9901);
    EXPECT(base >= 0);
    if (base < 0) return;
    shared.attach_session(1);
    shared.attach_session(2);
    EXPECT(shared.objects().total_mapped_device_bytes() == 0);
    auto publish = [&](uint64_t id, unsigned phase) {
      auto plan = build_plan(g, FLYX_RES_KEEP_RESIDENT, true);
      plan.header.phase = phase;
      plan.header.session_id = id;
      plan.objects[0].key = shared.objects().get(shared.session_object(id, base)).key;
      shared.load_plan(plan.c_plan());
    };
    publish(1, 1);
    const auto first = shared.objects().get(shared.session_object(1, base)).fixed_device_ptr();
    const uint32_t marker = 0xCAFE0123u;
    CK(cudaMemcpy(first, &marker, sizeof(marker), cudaMemcpyHostToDevice));
    publish(2, 0);
    EXPECT(shared.stream_arena_mapped_bytes() == 0);
    EXPECT(shared.objects().total_mapped_device_bytes() == 4 * g);
    EXPECT(read_device_u32(first) == marker);
    shared.detach_session(1);
    EXPECT(shared.objects().total_mapped_device_bytes() == 2 * g);
    shared.detach_session(2);
    EXPECT(shared.objects().total_mapped_device_bytes() == 0);
  }

  // 1. Multi-span resident_spans: maps only 2 granules out of 16g VA.
  const auto p1 = build_plan(g, FLYX_RES_KEEP_RESIDENT, true);
  rt.load_plan(p1.c_plan());
  const int tid = rt.find_object_by_key(9901);
  EXPECT(tid >= 0);
  if (tid < 0) return;
  const ObjectRecord& rec = rt.objects().get(tid);
  EXPECT(rt.is_resident_object(tid));
  EXPECT(!rt.is_pool_resident_object(tid));
  EXPECT(rec.device_range_mapped(0, g));
  EXPECT(!rec.device_range_mapped(g, g));
  EXPECT(rec.device_range_mapped(scale_off, scale_len));
  EXPECT(rt.objects().total_mapped_device_bytes() == 2 * g);

  const uint32_t s_data = 0xCAFE1111u, s_scale = 0xBEEF2222u;
  CK(cudaMemcpy(rec.fixed_device_ptr(), &s_data, sizeof(s_data), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(rec.fixed_device_ptr() + scale_off, &s_scale, sizeof(s_scale), cudaMemcpyHostToDevice));

  // 2. Plan reload growing data span from 1g -> 2g maps exactly 1 new granule (0 unmaps) and keeps sentinels intact.
  rt.reset_load_vmm_stats();
  const auto p2 = build_plan(2 * g, FLYX_RES_KEEP_RESIDENT, true);
  rt.load_plan(p2.c_plan());
  EXPECT(rt.load_vmm_stats().map_granules == 1 && rt.load_vmm_stats().unmap_granules == 0);
  EXPECT(rt.objects().total_mapped_device_bytes() == 3 * g);
  EXPECT(read_device_u32(rec.fixed_device_ptr()) == s_data);
  EXPECT(read_device_u32(rec.fixed_device_ptr() + scale_off) == s_scale);

  // 3. Dynamic grow_resident_span (2g -> 3g) and trim_resident_object_spans (back to 1g + scale).
  EXPECT(rt.grow_resident_span(tid, 0, 3 * g));
  EXPECT(!rt.grow_resident_span(tid, 0, 3 * g));  // idempotent O(1) no-op
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);
  EXPECT(rt.trim_resident_object_spans(tid, {{0, g}, {scale_off, scale_len}}));
  EXPECT(rt.objects().total_mapped_device_bytes() == 2 * g);
  EXPECT(rec.device_range_mapped(0, g) && !rec.device_range_mapped(g, g) &&
         rec.device_range_mapped(scale_off, scale_len));
  EXPECT(read_device_u32(rec.fixed_device_ptr()) == s_data);
  EXPECT(read_device_u32(rec.fixed_device_ptr() + scale_off) == s_scale);

  // 4. Demand-paged Keep::host_read backs only active spans in pinned host RAM (2g, not 16g).
  const auto p_hr = build_plan(g, FLYX_RES_KEEP_HOST_READ, true);
  rt.load_plan(p_hr.c_plan());
  EXPECT(rt.is_host_read_object(tid) && !rt.is_resident_object(tid));
  EXPECT(rec.host_range_backed(0, g) && !rec.host_range_backed(g, g) &&
         rec.host_range_backed(scale_off, scale_len));
  EXPECT(rec.host_mapped_bytes == 2 * g);
  rt.load_plan(nullptr);

  // 5. VmmDemandBuf lifecycle: reserve (0 physical), ensure, content preservation across grow, shrink, release.
  std::atomic<size_t> tracker{0};
  {
    flyx::cuda::VmmDemandBuf db;
    void* base = db.reserve(/*device=*/-1, 6 * g, &tracker, "test demand");
    EXPECT(base != nullptr && db.mapped_bytes() == 0 && tracker.load() == 0);
    EXPECT(db.ensure(g / 2));
    EXPECT(!db.ensure(g));  // already covered by granule 0
    EXPECT(db.mapped_bytes() == g && tracker.load() == g);
    const uint32_t magic = 0x5A5A9C9Cu;
    CK(cudaMemcpy(base, &magic, sizeof(magic), cudaMemcpyHostToDevice));
    EXPECT(db.ensure(3 * g));
    EXPECT(db.mapped_bytes() == 3 * g && tracker.load() == 3 * g);
    EXPECT(read_device_u32(static_cast<const uint8_t*>(base)) == magic);
    EXPECT(db.would_shrink(g) && db.shrink(g));
    EXPECT(db.mapped_bytes() == g && tracker.load() == g);
    EXPECT(read_device_u32(static_cast<const uint8_t*>(base)) == magic);
  }
  EXPECT(tracker.load() == 0);

  // A four-token index group has one pad slot. At 12 -> 13 tokens its
  // four slots grow to five, crossing a page independently of the linear KV.
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  auto& pool = bm.paged->device_pool();
  flyx_seq a, b;
  a.session_id = 7;
  b.session_id = 9;
  bm.active_seqs = {&a, &b};
  auto add_buffer = [&](flyx_seq& seq, int group, int pad) {
    flyx_seq::DemandBufEntry d;
    d.buf.reset(new VmmDemandBuf);
    d.elem_stride = g / 4;
    d.max_slots = 12;
    d.group = group;
    d.pad_slots = pad;
    d.buf->reserve(-1, 3 * g, &seq.demand_live, "test shared demand", &pool);
    seq.demand_bufs.push_back(std::move(d));
  };
  add_buffer(a, 4, 1);
  add_buffer(a, 1, 0);
  add_buffer(b, 1, 0);
  flyx_kv_pool_usage usage{};
  EXPECT(kv_pool_usage(&bm, a.session_id, 12, &usage) == 0);
  EXPECT(usage.demand_target == 4 * g && usage.demand_live == 0 && pool.lent_bytes() == 0);
  ensure_seq_demand_buffers(&a, 12, nullptr);
  ensure_seq_demand_buffers(&b, 1, nullptr);
  EXPECT(kv_pool_usage(&bm, a.session_id, 13, &usage) == 0);
  EXPECT(usage.other_device == g && usage.demand_live == 4 * g && usage.demand_target == 5 * g);
  EXPECT(pool.lent_bytes() == 5 * g);
  ensure_seq_demand_buffers(&a, 13, nullptr);
  EXPECT(kv_pool_usage(&bm, 0, 0, &usage) == 0 && usage.other_device == 6 * g);
  EXPECT(shrink_seq_demand_buffers(&a, 0));
  EXPECT(kv_pool_usage(&bm, b.session_id, 1, &usage) == 0);
  EXPECT(usage.other_device == 0 && usage.demand_live == g && usage.demand_target == g);
  EXPECT(shrink_seq_demand_buffers(&b, 0) && pool.lent_bytes() == 0);
  bm.active_seqs.clear();
}

// Regression: retiring a fixed-VA weight object that already holds a valid host copy must clear
// runtime_populated_ so a later resident publish repopulates its newly mapped device granules instead
// of trusting uninitialized/reused granules from dev_pool_.
static void test_fixed_va_retire_clears_runtime_populated() {
  using namespace flyx::cuda::paged;
  using namespace flyx::interfaces;
  using namespace flyx::plan;

  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t bytes = 256u << 10;
  constexpr uint64_t kWeightKey = 9951ull;

  auto make_plan = [&](bool resident, uint32_t phase) {
    ResourceManifest m;
    ResourceObject o;
    o.id = 0;
    o.key = kWeightKey;
    o.name = "L0 dense";
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, 0};
    o.bytes = bytes;
    m.objects.push_back(o);
    ResourceStep s;
    s.kind = StepKind::layer;
    s.visit = 0;
    s.physical_layer = 0;
    StepUse u;
    u.object = 0;
    u.bytes = bytes;
    u.access = Access::read;
    s.uses.push_back(u);
    m.steps.push_back(s);

    WalkPlan wp = floor_plan(m);
    wp.keep[0] = resident ? Keep::resident : Keep::streamed;
    WalkOptions wopt;
    wopt.held_granule_bytes = rt.device_pool().granule();
    wopt.stream_arena_kind_mask = 0;
    wopt.include_workspace_in_arena = false;
    wopt.pack_resident_weights_in_pool = false;
    const WalkResult wr = walk(m, wp, wopt);
    EXPECT(wr.valid);
    ManifestRequest req;
    req.phase = phase == 1u ? ManifestPhase::decode : ManifestPhase::prefill;
    req.rows = phase == 1u ? 1 : 64;
    req.pass_rows = req.rows;
    req.context = 512;
    return flatten_resource_plan(m, wr, req, 0, nullptr, &wp, nullptr);
  };

  // 1. First resident publish on fixed VA with valid host backing (phase 0 without stream arena stays fixed-VA).
  const FlatResourcePlan p_res = make_plan(/*resident=*/true, /*phase=*/0u);
  const FlatResourcePlan p_str = make_plan(/*resident=*/false, /*phase=*/0u);
  rt.load_plan(p_res.c_plan());
  const int tid = rt.find_object_by_key(kWeightKey);
  EXPECT(tid >= 0);
  if (tid < 0) return;
  EXPECT(rt.is_resident_object(tid) && !rt.is_pool_resident_object(tid));
  rt.objects().ensure_host_backing(tid, bytes, HostTier::pinned);
  rt.objects().add_host_valid_range(tid, 0, bytes);
  rt.mark_runtime_populated(tid, bytes);
  EXPECT(rt.is_runtime_populated(tid, bytes));

  // 2. Retire to streamed when host backing is already valid (skips D2H save path).
  rt.load_plan(p_str.c_plan());
  EXPECT(!rt.is_resident_object(tid));
  EXPECT(!rt.is_runtime_populated(tid, bytes));

  // 3. Re-acquire residency on fresh device granules: must NOT claim already populated!
  rt.load_plan(p_res.c_plan());
  EXPECT(rt.is_resident_object(tid) && !rt.is_pool_resident_object(tid));
  EXPECT(!rt.is_runtime_populated(tid, bytes));

  // 4. Direct unpin_resident_object must also clear runtime_populated_.
  rt.mark_runtime_populated(tid, bytes);
  EXPECT(rt.is_runtime_populated(tid, bytes));
  rt.unpin_resident_object(tid);
  EXPECT(!rt.is_resident_object(tid));
  EXPECT(!rt.is_runtime_populated(tid, bytes));
  rt.load_plan(nullptr);
}

// Regression test: when host_pool_.cap_bytes() is unbounded (production) and a phase-0 plan carries a tight
// plan->host_peak_bytes budget, load_plan must clamp stage_ring slack rounding, release transient D2H/H2D
// bounce buffers, and trim idle host_pool_ handles so total pinned memory stays within plan->host_peak_bytes.
static void test_tight_host_peak_caps_stage_ring_and_trims_idle_pool() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  if (!flyx::cuda::vmm_supported()) return;

  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*audit=*/false);
  const size_t gran = rt.host_pool().granule();
  // Two 36 MiB pageable objects streamed back-to-back push sim_stage_ring_bytes >= 64 MiB so
  // StepExecutor::preallocate_stage_ring would otherwise add +32..64 MiB slack padding.
  const size_t obj_bytes = vmm::round_up(size_t(36) << 20, gran);
  ResourceManifest m;
  for (int i = 0; i < 2; ++i) {
    ResourceObject o;
    o.id = i;
    o.key = 0x99200ull + uint64_t(i);
    o.name = i == 0 ? "L0.pg" : "L1.pg";
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, i};
    o.bytes = obj_bytes;
    m.objects.push_back(o);

    ResourceStep s;
    s.kind = StepKind::layer;
    s.name = o.name;
    s.visit = i;
    s.physical_layer = i;
    s.uses.push_back({i, 0, obj_bytes, Access::read, 0, 0, 0, 0});
    m.steps.push_back(s);
  }
  WalkPlan wp = floor_plan(m);
  wp.pull_ahead = 1;
  wp.stage_ahead = 1;
  wp.host_pageable = {1, 1};
  WalkOptions wopt;
  wopt.held_granule_bytes = gran;
  wopt.stream_arena_kind_mask = kAllObjectClasses;
  const WalkResult wr = walk(m, wp, wopt);
  EXPECT(wr.valid && wr.stage_ring_bytes >= (size_t(64) << 20));

  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = 64;
  req.context = 512;
  const StreamArenaPlan arena = plan_stream_arena(m, wp, wr);
  FlatResourcePlan flat = flatten_resource_plan(m, wr, req, 0, nullptr, &wp, &arena);
  flat.mutable_c_plan()->phase = 0u;

  // Inflate idle host_pool_ handles and a 16 MiB transient bounce before load_plan.
  rt.host_pool().prewarm(size_t(16) << 20);
  size_t bounce_cap = 0;
  uint8_t* bounce = rt.transfer_engine().acquire_d2h_cached_bounce(size_t(16) << 20, &bounce_cap, gran);
  EXPECT(bounce != nullptr && rt.transfer_engine().transient_bounce_bytes() >= (size_t(16) << 20));
  EXPECT(rt.host_pool().created_bytes() >= (size_t(16) << 20));

  rt.load_plan(flat.c_plan());
  const size_t sim_ring = compute_stage_ring_bytes(rt.lists());
  const size_t got_ring = rt.executor().stage_ring_bytes();
  const size_t got_bounce = rt.transfer_engine().transient_bounce_bytes();
  const size_t got_pool = rt.host_pool().created_bytes();
  EXPECT(sim_ring >= (size_t(64) << 20));
  EXPECT(got_ring == sim_ring);
  EXPECT(got_bounce == 0);
  EXPECT(got_pool + got_ring + got_bounce <= size_t(flat.c_plan()->host_peak_bytes));
  rt.load_plan(nullptr);
}

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::printf("paged_test: no CUDA device, skipping\n");
    return 77;
  }
  auto run = [](const char* name, void (*fn)()) {
    (void)cudaGetLastError();
    try {
      fn();
    } catch (const std::exception& e) {
      std::fprintf(stderr, "UNCAUGHT in %s: %s\n", name, e.what());
      (void)cudaGetLastError();
      ++g_failed;
    } catch (...) {
      std::fprintf(stderr, "UNCAUGHT unknown exception in %s\n", name);
      (void)cudaGetLastError();
      ++g_failed;
    }
  };
  run("test_page_pool_edge_cases", test_page_pool_edge_cases);
  run("test_delta_remap_and_shrink_preservation", test_delta_remap_and_shrink_preservation);
  run("test_pull_without_host_copy_throws", test_pull_without_host_copy_throws);
  run("test_nonzero_offsets_slices_and_partial_writeback", test_nonzero_offsets_slices_and_partial_writeback);
  run("test_async_overlap_untimed_and_deferred_timing", test_async_overlap_untimed_and_deferred_timing);
  run("test_release_pull_overlap_rejected", test_release_pull_overlap_rejected);
  run("test_error_injection_and_state_machine", test_error_injection_and_state_machine);
  run("test_unmap_without_pinned_destination", test_unmap_without_pinned_destination);
  run("test_paged_runtime_walk_integration_and_stats_parity", test_paged_runtime_walk_integration_and_stats_parity);
  run("test_audit_enabled_lifecycle", test_audit_enabled_lifecycle);
  run("test_resident_objects_pinned_at_load", test_resident_objects_pinned_at_load);
  run("test_abort_pass_releases_acquisitions", test_abort_pass_releases_acquisitions);
  run("test_dirty_tracking_and_persistent_guard", test_dirty_tracking_and_persistent_guard);
  run("test_external_host_length_checked", test_external_host_length_checked);
  run("test_map_mode_exclusivity", test_map_mode_exclusivity);
  run("test_prewarm_refuses_over_cap_plan", test_prewarm_refuses_over_cap_plan);
  run("test_pull_ahead_ring", test_pull_ahead_ring);
  run("test_finish_pass_refuses_unreleased_acquisitions", test_finish_pass_refuses_unreleased_acquisitions);
  run("test_pull_clears_dirty_on_completion", test_pull_clears_dirty_on_completion);
  run("test_pull_ahead_bounds", test_pull_ahead_bounds);
  run("test_resident_resize_preserves_contents", test_resident_resize_preserves_contents);
  run("test_pin_failure_leaves_old_plan_live", test_pin_failure_leaves_old_plan_live);
  run("test_mask_gates_resident_collection", test_mask_gates_resident_collection);
  run("test_external_length_required", test_external_length_required);
  run("test_pageable_stage_pull", test_pageable_stage_pull);
  run("test_pageable_multi_piece_stage_ahead2_and_tier_validation",
      test_pageable_multi_piece_stage_ahead2_and_tier_validation);
  run("test_pageable_guards_and_variable_size_ring", test_pageable_guards_and_variable_size_ring);
  run("test_real_model_weight_tier_enforcement_and_retier", test_real_model_weight_tier_enforcement_and_retier);
  run("test_real_model_separate_gate_up_expert_groups", test_real_model_separate_gate_up_expert_groups);
  run("test_kept_embed_object_moves_with_tied_head", test_kept_embed_object_moves_with_tied_head);
  run("test_carved_kept_embed_stays_and_refuses_streaming", test_carved_kept_embed_stays_and_refuses_streaming);
  run("test_stream_arena_multipiece_pageable_stage_ring", test_stream_arena_multipiece_pageable_stage_ring);
  run("test_stream_arena_zero_vmm_and_grow_at_publish", test_stream_arena_zero_vmm_and_grow_at_publish);
  run("test_stream_arena_coalesced_expert_copies", test_stream_arena_coalesced_expert_copies);
  run("test_stream_arena_looped_offset_reuse_and_wb_hazard", test_stream_arena_looped_offset_reuse_and_wb_hazard);
  run("test_decode_plan_streamed_refused", test_decode_plan_streamed_refused);
  run("test_expert_range_and_disjoint_pin_peak", test_expert_range_and_disjoint_pin_peak);
  run("test_stream_arena_mixed_resident_streamed_and_decode_retire",
      test_stream_arena_mixed_resident_streamed_and_decode_retire);
  run("test_stream_arena_rebind_kv_and_weights_end_to_end", test_stream_arena_rebind_kv_and_weights_end_to_end);
  run("test_stream_arena_overlap_guard", test_stream_arena_overlap_guard);
  run("test_stream_arena_rebind_row_pointers_and_restore", test_stream_arena_rebind_row_pointers_and_restore);
  run("test_stream_arena_row_multislice_and_host_release_sync",
      test_stream_arena_row_multislice_and_host_release_sync);
  run("test_unified_transient_arena_workspace_and_vmm_zero", test_unified_transient_arena_workspace_and_vmm_zero);
  run("test_direct_unaligned_row_pass_bounded_by_live_roots", test_direct_unaligned_row_pass_bounded_by_live_roots);
  run("test_decode_sim_skips_phantom_lent_row_granules", test_decode_sim_skips_phantom_lent_row_granules);
  run("test_workspace_in_arena_flag_and_shape_match", test_workspace_in_arena_flag_and_shape_match);
  run("test_persistent_stage_ring_and_tail_decode_preload", test_persistent_stage_ring_and_tail_decode_preload);
  run("test_tail_decode_preload_stale_dropped_before_pass", test_tail_decode_preload_stale_dropped_before_pass);
  run("test_tail_decode_preload_aborted_pass", test_tail_decode_preload_aborted_pass);
  run("test_phase4_decode_seed_prewarms_without_mapping", test_phase4_decode_seed_prewarms_without_mapping);
  run("test_shared_phase_pool_zero_vmm_and_high_zone_preserve",
      test_shared_phase_pool_zero_vmm_and_high_zone_preserve);
  run("test_m1_pageable_pool_and_packed_tier_arenas", test_m1_pageable_pool_and_packed_tier_arenas);
  run("test_m1_pageable_kv_writeback_stage_pull_and_reload", test_m1_pageable_kv_writeback_stage_pull_and_reload);
  run("test_m2_dual_full_seesaw_10_rounds_crc32", test_m2_dual_full_seesaw_10_rounds_crc32);
  run("test_m3_single_copy_release_on_move_and_kv_reuse", test_m3_single_copy_release_on_move_and_kv_reuse);
  run("test_p4b_inplace_decode_pool_slot_reuse", test_p4b_inplace_decode_pool_slot_reuse);
  run("test_m4_1_host_transfer_engine_wc_and_cached", test_m4_1_host_transfer_engine_wc_and_cached);
  run("test_m4_4_sparse_kv_fetcher_bit_exact", test_m4_4_sparse_kv_fetcher_bit_exact);
  run("test_m4_4_sparse_kv_fetcher_preserves_inflight_tail_ring",
      test_m4_4_sparse_kv_fetcher_preserves_inflight_tail_ring);
  run("test_sparse_kv_home_moves_share_one_path", test_sparse_kv_home_moves_share_one_path);
  run("test_mark_pool_contents_valid_invalidates_overlaps",
      test_mark_pool_contents_valid_invalidates_overlaps);
  run("test_batch_member_rows_size_paged_strata_scratch", test_batch_member_rows_size_paged_strata_scratch);
  run("test_direct_pass_refuses_streamed_weights", test_direct_pass_refuses_streamed_weights);
  run("test_direct_kv_preserve_saves_scale_plane", test_direct_kv_preserve_saves_scale_plane);
  run("test_direct_kv_replays_host_valid_per_span", test_direct_kv_replays_host_valid_per_span);
  run("test_paged_skeleton_materialize_and_parity", test_paged_skeleton_materialize_and_parity);
  run("test_paged_separate_gate_up_cpu_cold_parity", test_paged_separate_gate_up_cpu_cold_parity);
  run("test_demand_paged_resident_spans_and_vmm_demand_buf", test_demand_paged_resident_spans_and_vmm_demand_buf);
  run("test_fixed_va_retire_clears_runtime_populated", test_fixed_va_retire_clears_runtime_populated);
  run("test_tight_host_peak_caps_stage_ring_and_trims_idle_pool",
      test_tight_host_peak_caps_stage_ring_and_trims_idle_pool);
  if (g_failed) {
    std::fprintf(stderr, "paged_test: %d checks failed\n", g_failed);
    return 1;
  }
  std::printf("paged_test: all checks passed\n");
  return 0;
}
