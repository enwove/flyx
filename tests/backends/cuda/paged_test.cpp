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

  // Partial write-back + oversize pull MUST throw (F-05). Non-persistent here: this subcase releases the whole
  // range after a partial write-back, which the persistent-dirty guard (now fed by begin_step) rightly refuses;
  // that guard has its own case below.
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
    d.external_host_bytes = w_bytes;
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
  d.external_host_bytes = 2 * g;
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
  d.external_host_bytes = bytes;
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

// --- Hand-built flat plans for the runtime-level cases below ---

void hand_add_object(flyx::plan::FlatResourcePlan& flat, const char* name, int kind, uint64_t key, uint64_t bytes,
                     int resident = 0, int persistent = 0, uint64_t max_bytes = 0) {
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
  o.key = key;
  o.bytes = bytes;
  o.max_bytes = max_bytes > 0 ? max_bytes : bytes;
  flat.objects.push_back(o);
}

flyx_res_piece hand_piece(int object, uint64_t bytes, uint64_t offset = 0) {
  flyx_res_piece p{};
  p.object = object;
  p.slice = 0;
  p.bytes = bytes;
  p.offset = offset;
  return p;
}

void hand_step(flyx::plan::FlatResourcePlan& flat, const std::vector<flyx_res_piece>& pull,
               const std::vector<flyx_res_piece>& alloc, const std::vector<flyx_res_piece>& wb,
               const std::vector<flyx_res_piece>& rel, uint64_t workspace = 0) {
  flyx_res_step s{};
  s.kind = 0;
  s.workspace_bytes = workspace;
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

void hand_finish(flyx::plan::FlatResourcePlan& flat, int pull_ahead = 1, uint64_t max_workspace = 0) {
  flat.header = flyx_resource_plan{};
  flat.header.struct_size = uint32_t(sizeof(flyx_resource_plan));
  flat.header.phase = 0;
  flat.header.rows = 1;
  flat.header.pass_rows = 1;
  flat.header.sub_rows = 1;
  flat.header.order = 0;
  flat.header.pull_ahead = pull_ahead;
  flat.header.max_workspace_bytes = max_workspace;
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
  flat.pull_before_first.push_back(hand_piece(1, 2 * g));
  hand_step(flat, {}, {}, {}, {hand_piece(1, 2 * g)});
  hand_finish(flat, /*pull_ahead=*/1);

  rt.load_plan(flat.c_plan());
  EXPECT(rt.plan_pull_ahead() == 1 && rt.lists().pull_ahead == 1);
  const int expert = rt.find_object_by_key(101);
  EXPECT(expert >= 0);
  EXPECT(rt.resident_pieces().size() == 1);
  EXPECT(rt.objects().total_mapped_device_bytes() == 2 * g);  // pinned before step 0
  EXPECT(rt.device_pool().created_bytes() == 4 * g);          // resident + prefetch peak prewarmed
  EXPECT(rt.device_pool().lent_bytes() == 2 * g);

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
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);  // resident pin + pulled dense
  rt.executor().end_step(0);
  rt.executor().finish_pass();
  EXPECT(rt.objects().total_mapped_device_bytes() == 2 * g);  // executor released dense only, never the pin
  EXPECT(rt.objects().get(expert).mapped_bytes == 2 * g);
  EXPECT(read_device_u32(rt.objects().get(expert).device_ptr()) == 0xE5000000u);

  // Re-publishing the same resident set keeps the pin (no remap, contents survive).
  rt.load_plan(flat.c_plan());
  EXPECT(rt.objects().total_mapped_device_bytes() == 2 * g);
  EXPECT(read_device_u32(rt.objects().get(expert).device_ptr()) == 0xE5000000u);

  // A plan that no longer marks the object resident retires the pin.
  auto flat2 = flat;
  flat2.objects[0].resident = 0;
  rt.load_plan(flat2.c_plan());
  EXPECT(rt.resident_pieces().empty());
  EXPECT(rt.objects().total_mapped_device_bytes() == 0);

  CK(cudaFreeHost(host_dense));
}

// Case N-2: aborting mid-pass releases every pull/allocate the pass acquired (but nothing held before the pass).
void test_abort_pass_releases_acquisitions() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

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

  // Held before the pass (e.g. a resident pin): abort must return mapped bytes to exactly this.
  table.acquire_device_range(x, 0, g);
  EXPECT(table.total_mapped_device_bytes() == g);

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  {
    StepLists lists;
    lists.pull_before_first.push_back({a, 0, g, 0});
    StepEntry s0;
    s0.pull_for_next.push_back({b, 0, g, 0});
    s0.allocate.push_back({c, 0, g, 0});
    s0.release.push_back({a, 0, g, 0});
    lists.steps = {s0, StepEntry{}};
    exec.start_pass(lists, compute);
    exec.begin_step(0);
    exec.end_step(0);
    EXPECT(table.total_mapped_device_bytes() == 3 * g);  // pin + b pulled + c allocated
    exec.begin_step(1);
    exec.abort_pass();  // mid-pass abort, inside a step
    EXPECT(table.total_mapped_device_bytes() == g);      // back to the pre-pass value, pin untouched
    EXPECT(table.get(b).mapped_bytes == 0 && table.get(c).mapped_bytes == 0);
    EXPECT(table.get(x).mapped_bytes == g);
  }
  {
    // A begin_step that fails (pull with no host copy) leaves the pass Aborted; aborting still cleans up.
    StepLists lists;
    StepEntry s0;
    s0.pull_for_next.push_back({d, 0, g, 0});
    lists.steps = {s0};
    exec.start_pass(lists, compute);
    EXPECT(throws_type<std::logic_error>([&] { exec.begin_step(0); }));
    EXPECT(exec.state() == PassState::Aborted);
    exec.abort_pass();
    EXPECT(table.total_mapped_device_bytes() == g);
  }

  table.release_device_range(x, 0, g);
  EXPECT(table.total_mapped_device_bytes() == 0 && dev_pool.lent_bytes() == 0);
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
    flat.pull_before_first.push_back(hand_piece(0, 4 * g));
    hand_step(flat, {}, {}, {}, {}, /*workspace=*/2 * g);  // peak at step 0: 4g pulled + 2g workspace = 6g
    hand_finish(flat, 1, /*max_workspace=*/2 * g);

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
    hand_step(flat, {}, {hand_piece(0, 4 * g)}, {hand_piece(0, 4 * g)}, {});
    hand_finish(flat);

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

      StepLists lists;
      lists.workspace_object = ws;
      lists.pull_ahead = k;
      for (int t = 0; t < kSteps; ++t) {
        if (t < k) lists.pull_before_first.push_back({w_ids[size_t(t)], 0, bytes, 0});
      }
      for (int i = 0; i < kSteps; ++i) {
        StepEntry e;
        e.workspace_bytes = bytes;
        e.release.push_back({w_ids[size_t(i)], 0, bytes, 0});
        if (i + k < kSteps) e.pull_for_next.push_back({w_ids[size_t(i + k)], 0, bytes, 0});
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
        CK(launch_add_u32(reinterpret_cast<uint32_t*>(table.get(ws).device_ptr()),
                          reinterpret_cast<const uint32_t*>(table.get(w_ids[size_t(i)]).device_ptr()), count, 11u,
                          compute));
        CK(cudaMemcpyAsync(&results[size_t(i)], table.get(ws).device_ptr(), sizeof(uint32_t),
                           cudaMemcpyDeviceToHost, compute));
        exec.end_step(size_t(i));  // no host sync inside the loop: waits ride on the ring events
      }
      exec.finish_pass();
      for (int i = 0; i < kSteps; ++i) {
        EXPECT(results[size_t(i)] == uint32_t((i + 1) * 10000) + 11u);
      }
      EXPECT(exec.stats().pull_ops == size_t(kSteps));
      EXPECT(exec.stats().h2d_bytes == size_t(kSteps) * bytes);
      EXPECT(table.total_mapped_device_bytes() == 0 && dev_pool.lent_bytes() == 0);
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
    StepLists lists;
    lists.pull_before_first.push_back({obj, 0, 2 * g, 0});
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
    EXPECT(table.get(obj).mapped_bytes == 0);  // and the leftover was retired, not leaked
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
    EXPECT(table.get(obj2).mapped_bytes == 0 && dev_pool.lent_bytes() == 0);
  }

  CK(cudaFreeHost(host));
}

// Case M-5: a pull clears dirtiness when the copy completes (deferred per ring slot), not when it is enqueued.
void test_pull_clears_dirty_on_completion() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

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
  s0.pull_for_next.push_back({obj, 0, 2 * g, 0});
  s1.release.push_back({obj, 0, 2 * g, 0});
  lists.steps = {s0, s1};

  exec.start_pass(lists, compute);
  exec.begin_step(0);  // pull enqueued on the copy stream, almost certainly still in flight...
  EXPECT(table.get(obj).is_dirty());  // ...but the clear is deferred to completion, not applied at enqueue
  exec.end_step(0);
  exec.begin_step(1);  // compute stream now waits on the pull event; host flag still deferred
  EXPECT(table.get(obj).is_dirty());
  exec.end_step(1);  // release path synchronises the pulls, then commits the clears before the dirty guard
  exec.finish_pass();
  EXPECT(!table.get(obj).is_dirty());
  EXPECT(table.get(obj).host_range_valid(0, 2 * g));
  EXPECT(table.get(obj).mapped_bytes == 0);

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
// H2D from the slot, and slots recycle across pulls. Source buffers are plain pageable malloc memory.
void test_pageable_stage_pull() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  const size_t bytes = 2 * g;
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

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
  lists.pull_before_first.push_back({a, 0, bytes, 0});
  StepEntry s0, s1, s2;
  s0.stage.push_back({b, 0, bytes, 0});
  s0.pull_for_next.push_back({b, 0, bytes, 0});
  s0.release.push_back({a, 0, bytes, 0});
  s1.stage.push_back({a, 0, bytes, 0});
  s1.pull_for_next.push_back({a, 0, bytes, 0});
  s1.release.push_back({b, 0, bytes, 0});
  s2.release.push_back({a, 0, bytes, 0});
  lists.steps = {s0, s1, s2};

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  exec.start_pass(lists, compute);
  exec.begin_step(0);
  EXPECT(read_device_u32(table.get(a).device_ptr()) == 0xA1000000u);
  EXPECT(read_device_u32(table.get(a).device_ptr() + bytes - 4) == 0xA1000000u + uint32_t(bytes / 4 - 1));
  exec.end_step(0);
  exec.begin_step(1);
  EXPECT(read_device_u32(table.get(b).device_ptr()) == 0xB2000000u);
  EXPECT(read_device_u32(table.get(b).device_ptr() + bytes - 4) == 0xB2000000u + uint32_t(bytes / 4 - 1));
  exec.end_step(1);
  exec.begin_step(2);
  EXPECT(read_device_u32(table.get(a).device_ptr()) == 0xA1000000u);
  exec.end_step(2);
  exec.finish_pass();
  EXPECT(exec.stats().stage_ops == 3);
  EXPECT(exec.stats().stage_bytes == 3 * bytes);
  EXPECT(table.total_mapped_device_bytes() == 0 && dev_pool.lent_bytes() == 0);

  std::free(ha);
  std::free(hb);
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
  test_resident_objects_pinned_at_load();
  test_abort_pass_releases_acquisitions();
  test_dirty_tracking_and_persistent_guard();
  test_external_host_length_checked();
  test_map_mode_exclusivity();
  test_prewarm_refuses_over_cap_plan();
  test_pull_ahead_ring();
  test_finish_pass_refuses_unreleased_acquisitions();
  test_pull_clears_dirty_on_completion();
  test_pull_ahead_bounds();
  test_resident_resize_preserves_contents();
  test_pin_failure_leaves_old_plan_live();
  test_mask_gates_resident_collection();
  test_external_length_required();
  test_pageable_stage_pull();
  test_expert_range_and_disjoint_pin_peak();
  if (g_failed) {
    std::fprintf(stderr, "paged_test: %d checks failed\n", g_failed);
    return 1;
  }
  std::printf("paged_test: all checks passed\n");
  return 0;
}
