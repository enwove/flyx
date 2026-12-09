// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit and GPU tests for the paged VMM infrastructure (PagePool, ObjectTable, StepExecutor, PagedRuntime)
// including all review regression cases (F-01..F-15) and walk-vs-executor stats parity.
#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/step_executor.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "core/plan/resource_walk.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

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

  // Object without host copy: pull must throw std::logic_error, leaving 0 mapped pages and 0 pull_ops.
  ObjectDesc d;
  d.name = "unbacked_weight";
  d.kind = ObjectClass::dense_weights;
  d.va_bytes = 2 * g;
  d.bytes = 2 * g;
  const int id = table.add_object(d);
  EXPECT(throws_type<std::invalid_argument>([&] { table.bind_external_host(id, nullptr, true); }));

  StepLists lists;
  lists.pull_before_first.push_back({id, 0, 2 * g, 0});
  lists.steps.push_back(StepEntry{});

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  EXPECT(throws_type<std::logic_error>([&] { exec.start_pass(lists, compute); }));
  EXPECT(!exec.in_pass());
  EXPECT(table.get(id).mapped_bytes == 0);
  EXPECT(dev_pool.lent_bytes() == 0);
  EXPECT(exec.stats().pull_ops == 0);
  EXPECT(exec.stats().h2d_bytes == 0);
}

// Case 3 (F-01, F-05): Non-zero offsets, interleaved multi-slice live/release, sub-granule refcount, partial WB.
void test_nonzero_offsets_slices_and_partial_writeback() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  // Two slices of one 4g object: slice 0 at [0, 2g), slice 1 at [2g, 4g).
  ObjectDesc d;
  d.name = "visit_rows";
  d.kind = ObjectClass::row_result;
  d.va_bytes = 4 * g;
  d.bytes = 4 * g;
  d.slices = 2;
  d.persistent = true;
  const int rows = table.add_object(d);

  // Step 0: allocate slice 0 [0, 2g), fill with 0xAAA00000+i.
  // Step 1: allocate slice 1 [2g, 4g), fill with 0xBBB00000+i; write-back ONLY slice 1 tail [2g, 3g) and release slice 0!
  // Step 2: verify slice 1 is STILL mapped and intact; write-back slice 1 [2g, 4g), release slice 1.
  // Step 3: pull slice 1 [2g, 4g) back in and verify exact data!
  StepLists lists;
  StepEntry s0, s1, s2, s3;
  s0.allocate.push_back({rows, 0, 2 * g, 0});
  s1.allocate.push_back({rows, 1, 2 * g, 2 * g});
  s1.write_back.push_back({rows, 0, 2 * g, 0});
  s1.release.push_back({rows, 0, 2 * g, 0});
  s2.write_back.push_back({rows, 1, 2 * g, 2 * g});
  s2.release.push_back({rows, 1, 2 * g, 2 * g});
  s2.pull_for_next.push_back({rows, 0, 2 * g, 0});  // pull slice 0 back for step 3 (disjoint from slice 1 release!)
  s3.release.push_back({rows, 0, 2 * g, 0});
  lists.steps = {s0, s1, s2, s3};

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  exec.start_pass(lists, compute);

  // Step 0: produce slice 0.
  exec.begin_step(0);
  EXPECT(table.get(rows).mapped_bytes == 2 * g);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(rows).device_ptr()), (2 * g) / 4, 0xAAA00000u, compute));
  table.mark_dirty_range(rows, 0, 2 * g);
  exec.end_step(0);

  // Step 1: produce slice 1 while slice 0 is still live; write-back & release ONLY slice 0.
  exec.begin_step(1);
  EXPECT(table.get(rows).mapped_bytes == 4 * g);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(rows).device_ptr() + 2 * g), (2 * g) / 4, 0xBBB00000u,
                     compute));
  table.mark_dirty_range(rows, 2 * g, 2 * g);
  exec.end_step(1);

  // After step 1: slice 0 is unmapped (2g), slice 1 STILL mapped (2g)!
  EXPECT(table.get(rows).mapped_bytes == 2 * g);
  EXPECT(table.get(rows).host_range_valid(0, 2 * g));
  EXPECT(!table.get(rows).host_range_valid(2 * g, 2 * g));
  EXPECT(!table.get(rows).host_range_valid(0, 4 * g));  // partial WB must NOT claim full object valid (F-05)!

  // Step 2: slice 1 data MUST still be intact on device!
  exec.begin_step(2);
  uint32_t s1_word = 0;
  CK(cudaMemcpyAsync(&s1_word, table.get(rows).device_ptr() + 2 * g, sizeof(uint32_t), cudaMemcpyDeviceToHost,
                     compute));
  CK(cudaStreamSynchronize(compute));
  EXPECT(s1_word == 0xBBB00000u);
  exec.end_step(2);

  // Step 3: slice 0 was pulled back from host [0, 2g) -> verify exact pattern!
  exec.begin_step(3);
  EXPECT(table.get(rows).mapped_bytes == 2 * g);
  uint32_t s0_head = 0, s0_tail = 0;
  CK(cudaMemcpyAsync(&s0_head, table.get(rows).device_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost, compute));
  CK(cudaMemcpyAsync(&s0_tail, table.get(rows).device_ptr() + 2 * g - 4, sizeof(uint32_t), cudaMemcpyDeviceToHost,
                     compute));
  CK(cudaStreamSynchronize(compute));
  EXPECT(s0_head == 0xAAA00000u);
  EXPECT(s0_tail == 0xAAA00000u + uint32_t((2 * g) / 4 - 1));
  exec.end_step(3);
  exec.finish_pass();

  // Partial write-back + oversize pull MUST throw (F-05).
  ObjectDesc kv_desc;
  kv_desc.name = "partial_kv";
  kv_desc.kind = ObjectClass::kv_exact;
  kv_desc.va_bytes = 4 * g;
  kv_desc.bytes = 4 * g;
  kv_desc.persistent = true;
  const int kv = table.add_object(kv_desc);
  {
    StepLists wb_lists;
    StepEntry e0;
    e0.allocate.push_back({kv, 0, 4 * g, 0});
    e0.write_back.push_back({kv, 0, g, 2 * g});  // write-back ONLY [2g, 3g)
    e0.release.push_back({kv, 0, 4 * g, 0});
    wb_lists.steps.push_back(e0);
    exec.start_pass(wb_lists, compute);
    exec.begin_step(0);
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(kv).device_ptr() + 2 * g), g / 4, 0x55500000u, compute));
    exec.end_step(0);
    exec.finish_pass();
    EXPECT(table.get(kv).host_range_valid(2 * g, g));
    EXPECT(!table.get(kv).host_range_valid(0, 4 * g));
    // Pulling full [0, 4g) MUST throw!
    EXPECT(throws_type<std::logic_error>([&] { exec.issue_pull({{kv, 0, 4 * g, 0}}, nullptr); }));
    // Pulling ONLY the valid tail [2g, 3g) succeeds and reads back exact data!
    exec.issue_pull({{kv, 0, g, 2 * g}}, nullptr);
    CK(cudaStreamSynchronize(exec.copy_stream()));
    uint32_t tail_val = 0;
    CK(cudaMemcpy(&tail_val, table.get(kv).device_ptr() + 2 * g, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    EXPECT(tail_val == 0x55500000u);
    table.release_device_range(kv, 2 * g, g);
  }

  // Sub-granule shared granule refcount: [0, 1024) and [1024, 2048) share granule 0.
  table.acquire_device_range(kv, 0, 1024);
  table.acquire_device_range(kv, 1024, 1024);
  EXPECT(table.get(kv).mapped_bytes == g);
  table.release_device_range(kv, 0, 1024);
  EXPECT(table.get(kv).mapped_bytes == g);  // granule 0 stays mapped for second slice!
  table.release_device_range(kv, 1024, 1024);
  EXPECT(table.get(kv).mapped_bytes == 0);  // now unmapped!
  EXPECT(dev_pool.lent_bytes() == 0);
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
    d.has_host_copy = true;
    w_ids[size_t(i)] = table.add_object(d);
  }
  ObjectDesc ws_d;
  ws_d.name = "async_ws";
  ws_d.kind = ObjectClass::workspace;
  ws_d.va_bytes = w_bytes;
  const int ws_id = table.add_object(ws_d);

  // Step 0 uses w0 (pulls w1); step 1 uses w1 (empty pull_for_next -> slot skip); step 2 uses ws only (pulls w3);
  // step 3 uses w3 (pulls w4); step 4 uses w4.
  StepLists lists;
  lists.workspace_object = ws_id;
  lists.pull_before_first.push_back({w_ids[0], 0, w_bytes, 0});
  for (int i = 0; i < kSteps; ++i) {
    StepEntry e;
    e.workspace_bytes = w_bytes;
    if (i == 0) {
      e.pull_for_next.push_back({w_ids[1], 0, w_bytes, 0});
      e.release.push_back({w_ids[0], 0, w_bytes, 0});
    } else if (i == 1) {
      // Alternating empty pull_for_next!
      e.release.push_back({w_ids[1], 0, w_bytes, 0});
    } else if (i == 2) {
      e.pull_for_next.push_back({w_ids[3], 0, w_bytes, 0});
    } else if (i == 3) {
      e.pull_for_next.push_back({w_ids[4], 0, w_bytes, 0});
      e.release.push_back({w_ids[3], 0, w_bytes, 0});
    } else if (i == 4) {
      e.release.push_back({w_ids[4], 0, w_bytes, 0});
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
        CK(launch_slow_add_u32(reinterpret_cast<uint32_t*>(table.get(ws_id).device_ptr()),
                               reinterpret_cast<const uint32_t*>(table.get(w_ids[size_t(i)]).device_ptr()), count, 11u,
                               /*delay_cycles=*/2000000ull, compute));
        CK(cudaMemcpyAsync(&host_results[i], table.get(ws_id).device_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost,
                           compute));
      } else {
        CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(ws_id).device_ptr()), 16, 0x9999u, compute));
        CK(cudaMemcpyAsync(&host_results[i], table.get(ws_id).device_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost,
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
    EXPECT(dev_pool.lent_bytes() == 0);
    if (timed) {
      EXPECT(exec.stats().h2d_ms > 0.0);
      EXPECT(exec.stats().compute_ms > 0.0);
    }
  }

  CK(cudaFreeHost(host_results));
  for (uint32_t* p : host_w) CK(cudaFreeHost(p));
}

// Case 5 (F-04): Release overlapping in-flight pull_for_next is rejected.
void test_release_pull_overlap_rejected() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  uint32_t* hb = nullptr;
  CK(cudaHostAlloc(&hb, 2 * g, cudaHostAllocDefault));
  ObjectDesc d;
  d.name = "overlap_obj";
  d.va_bytes = 2 * g;
  d.bytes = 2 * g;
  d.external_host = reinterpret_cast<uint8_t*>(hb);
  d.has_host_copy = true;
  const int obj = table.add_object(d);

  StepLists lists;
  StepEntry s0;
  s0.release.push_back({obj, 0, g, 0});
  s0.pull_for_next.push_back({obj, 0, g, 0});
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

  // Two-phase pull: piece 0 valid, piece 1 missing host copy -> throws, piece 0 stays UNMAPPED!
  EXPECT(throws_type<std::logic_error>([&] { exec.issue_pull({{o0, 0, g, 0}, {o1, 0, g, 0}}, nullptr); }));
  EXPECT(table.get(o0).mapped_bytes == 0 && table.get(o1).mapped_bytes == 0);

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

// Regression test for step 1 run b's refusal: releasing with external host copy + zero-cap pinned pool succeeds.
void test_unmap_without_pinned_destination() {
  PagePool dev_pool(/*host=*/false);
  PagePool empty_host_pool(/*host=*/true, -1, /*cap_bytes=*/0);
  const size_t g = dev_pool.granule();
  const size_t bytes = 4 * g;
  ObjectTable table(dev_pool, empty_host_pool, /*register_audit=*/false);

  uint32_t* host_buf = nullptr;
  CK(cudaHostAlloc(&host_buf, bytes, cudaHostAllocDefault));
  for (size_t i = 0; i < bytes / 4; ++i) host_buf[i] = 0xCAFE0000u + uint32_t(i);

  ObjectDesc d;
  d.name = "L0 dense";
  d.kind = ObjectClass::dense_weights;
  d.va_bytes = bytes;
  d.bytes = bytes;
  d.external_host = reinterpret_cast<uint8_t*>(host_buf);
  d.has_host_copy = true;
  const int obj = table.add_object(d);

  StepLists lists;
  lists.pull_before_first.push_back({obj, 0, bytes, 0});
  StepEntry s0;
  s0.release.push_back({obj, 0, bytes, 0});
  lists.steps.push_back(s0);

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  exec.start_pass(lists, compute);
  exec.begin_step(0);
  EXPECT(table.get(obj).mapped_bytes == bytes);
  uint32_t readback = 0;
  CK(cudaMemcpyAsync(&readback, table.get(obj).device_ptr(), 4, cudaMemcpyDeviceToHost, compute));
  CK(cudaStreamSynchronize(compute));
  EXPECT(readback == 0xCAFE0000u);
  exec.end_step(0);
  exec.finish_pass();

  EXPECT(table.get(obj).mapped_bytes == 0 && dev_pool.lent_bytes() == 0);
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
    // All sizes in this manifest are exact multiples of g, so live_bytes matches exactly!
    EXPECT(rt.objects().total_mapped_device_bytes() == wr.steps[s].live_bytes);
    rt.executor().end_step(s);
  }
  rt.executor().finish_pass();

  // Zero cuMemCreate during serving (prewarmed at load, F-06)!
  EXPECT(rt.executor().stats().vmm.create_calls == 0);
  EXPECT(rt.executor().stats().vmm.release_calls == 0);
  EXPECT(rt.device_pool().lent_bytes() == 0);

  // EXACT walk-vs-executor VMM stats parity (F-08)!
  const auto& vmm = rt.executor().stats().vmm;
  EXPECT(vmm.map_calls == wr.vmm_map_calls_total);
  EXPECT(vmm.unmap_calls == wr.vmm_unmap_calls_total);
  EXPECT(vmm.access_calls == wr.vmm_access_calls_total);
  EXPECT(vmm.map_granules == wr.vmm_mapped_granules_total);
  EXPECT(vmm.unmap_granules == wr.vmm_unmapped_granules_total);
  EXPECT(vmm.access_granules == wr.vmm_access_granules_total);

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

}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::printf("paged_test: no CUDA device, skipping\n");
    return 77;
  }
  test_page_pool_edge_cases();
  test_delta_remap_and_shrink_preservation();
  test_pull_without_host_copy_throws();
  test_nonzero_offsets_slices_and_partial_writeback();
  test_async_overlap_untimed_and_deferred_timing();
  test_release_pull_overlap_rejected();
  test_error_injection_and_state_machine();
  test_unmap_without_pinned_destination();
  test_paged_runtime_walk_integration_and_stats_parity();
  test_audit_enabled_lifecycle();
  if (g_failed) {
    std::fprintf(stderr, "paged_test: %d checks failed\n", g_failed);
    return 1;
  }
  std::printf("paged_test: all checks passed\n");
  return 0;
}
