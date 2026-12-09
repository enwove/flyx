// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit and GPU tests for the paged VMM infrastructure (PagePool, ObjectTable, StepExecutor).
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/step_executor.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace flyx::cuda::paged_test {
cudaError_t launch_fill_u32(uint32_t* dst, size_t n, uint32_t seed, cudaStream_t stream);
cudaError_t launch_add_u32(uint32_t* dst, const uint32_t* src, size_t n, uint32_t bias, cudaStream_t stream);
}  // namespace flyx::cuda::paged_test

namespace {

using namespace flyx::cuda;
using namespace flyx::cuda::paged;
using flyx::cuda::paged_test::launch_add_u32;
using flyx::cuda::paged_test::launch_fill_u32;

int g_failed = 0;

void expect(bool cond, const char* what, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
    ++g_failed;
  }
}

#define EXPECT(cond) expect((cond), #cond, __LINE__)

void test_page_pool_reuse_and_classes() {
  const size_t g = vmm_granularity();
  EXPECT(g > 0);
  PagePool pool(/*host=*/false);
  VmmStats st;

  // 21 granules = 1*16g + 1*4g + 1*1g = 3 physical handles instead of 21.
  std::vector<PageExtent> a;
  pool.acquire(21 * g, &a, &st);
  EXPECT(a.size() == 3);
  EXPECT(st.create_calls == 3);
  EXPECT(pool.lent_bytes() == 21 * g);
  EXPECT(pool.created_bytes() == 21 * g);
  EXPECT(pool.free_bytes() == 0);

  pool.give_back(a);
  EXPECT(a.empty());
  EXPECT(pool.lent_bytes() == 0);
  EXPECT(pool.free_bytes() == 21 * g);

  // Re-acquiring the same size must make zero cuMemCreate calls.
  const uint64_t creates_before = st.create_calls;
  pool.acquire(21 * g, &a, &st);
  EXPECT(st.create_calls == creates_before);
  EXPECT(pool.lent_bytes() == 21 * g);
  pool.give_back(a);

  // Enforce cap: cap at 21*g, ask for 22*g must throw OutOfDeviceMemory without leaking.
  pool.set_cap_bytes(21 * g);
  bool threw = false;
  try {
    std::vector<PageExtent> b;
    pool.acquire(22 * g, &b, &st);
  } catch (const OutOfDeviceMemory&) {
    threw = true;
  }
  EXPECT(threw);
  EXPECT(pool.lent_bytes() == 0);

  // Idle block reclaim when cap requires a different size class.
  std::vector<PageExtent> c;
  pool.acquire(6 * g, &c, &st);
  EXPECT(pool.lent_bytes() == 6 * g);
  EXPECT(pool.created_bytes() <= 21 * g);
  pool.give_back(c);
  pool.trim(0, &st);
  EXPECT(pool.created_bytes() == 0);
  EXPECT(pool.free_bytes() == 0);
}

void test_delta_remap_and_fixed_va() {
  const size_t g = vmm_granularity();
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  ObjectDesc d;
  d.name = "workspace";
  d.kind = ObjectClass::workspace;
  d.va_bytes = 24 * g;
  d.bytes = 0;
  const int ws = table.add_object(d);
  const uintptr_t fixed_va = table.get(ws).device_va;
  EXPECT(fixed_va != 0);

  VmmStats st;
  // Grow 0 -> 10*g (2*4g + 2*1g = 4 maps, 1 access)
  table.map_device(ws, 10 * g, &st);
  EXPECT(table.get(ws).mapped_bytes == 10 * g);
  EXPECT(table.get(ws).device_va == fixed_va);
  const uint64_t maps1 = st.map_calls;
  const uint64_t acc1 = st.access_calls;

  // Write pattern via GPU kernel into [0, 10*g)
  const size_t n10 = (10 * g) / sizeof(uint32_t);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(ws).device_ptr()), n10, 0x1000u, nullptr));
  CK(cudaDeviceSynchronize());

  // No-op: map_device(10*g) again -> 0 map, 0 unmap, 0 access calls!
  table.map_device(ws, 10 * g, &st);
  EXPECT(st.map_calls == maps1);
  EXPECT(st.access_calls == acc1);
  EXPECT(st.unmap_calls == 0);

  // Delta grow: 10*g -> 14*g -> maps ONLY +4*g (1 map, 1 access); prefix data stays intact!
  table.map_device(ws, 14 * g, &st);
  EXPECT(table.get(ws).mapped_bytes == 14 * g);
  EXPECT(table.get(ws).device_va == fixed_va);
  EXPECT(st.map_calls == maps1 + 1);
  EXPECT(st.access_calls == acc1 + 1);
  EXPECT(st.unmap_calls == 0);

  // Verify prefix data survived the delta grow untouched.
  uint32_t first_word = 0, last_prefix = 0;
  CK(cudaMemcpy(&first_word, table.get(ws).device_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&last_prefix, table.get(ws).device_ptr() + 10 * g - sizeof(uint32_t), sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
  EXPECT(first_word == 0x1000u);
  EXPECT(last_prefix == 0x1000u + uint32_t(n10 - 1));

  // Delta shrink: 14*g -> 8*g -> unmaps trailing extents in ONE cuMemUnmap call, prefix [0, 8*g) intact!
  table.map_device(ws, 8 * g, &st);
  EXPECT(table.get(ws).mapped_bytes == 8 * g);
  EXPECT(st.unmap_calls == 1);
  EXPECT(dev_pool.lent_bytes() == 8 * g);

  uint32_t check_word = 0;
  CK(cudaMemcpy(&check_word, table.get(ws).device_ptr() + 8 * g - sizeof(uint32_t), sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
  EXPECT(check_word == 0x1000u + uint32_t((8 * g) / sizeof(uint32_t) - 1));

  table.unmap_device(ws, &st);
  EXPECT(table.get(ws).mapped_bytes == 0);
  EXPECT(dev_pool.lent_bytes() == 0);
}

// Regression test for step 1 run b's refusal ("pinned pool short by 723,517,440 B"):
// releasing an object that ALREADY has a host copy while the pinned host pool has 0 bytes free MUST succeed with zero
// bus traffic and zero pinned destination allocation.
void test_unmap_without_pinned_destination() {
  const size_t g = vmm_granularity();
  const size_t bytes = 4 * g;

  PagePool dev_pool(/*host=*/false);
  PagePool empty_host_pool(/*host=*/true, -1, /*cap_bytes=*/0);
  ObjectTable table(dev_pool, empty_host_pool, /*register_audit=*/false);

  uint32_t* host_buf = nullptr;
  CK(cudaHostAlloc(&host_buf, bytes, cudaHostAllocDefault));
  const size_t count = bytes / sizeof(uint32_t);
  for (size_t i = 0; i < count; ++i) host_buf[i] = 0xCAFE0000u + uint32_t(i);

  ObjectDesc d;
  d.name = "L0 dense";
  d.kind = ObjectClass::dense_weights;
  d.va_bytes = bytes;
  d.bytes = bytes;
  d.persistent = false;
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
  std::vector<uint32_t> readback(16, 0);
  CK(cudaMemcpyAsync(readback.data(), table.get(obj).device_ptr(), readback.size() * sizeof(uint32_t),
                     cudaMemcpyDeviceToHost, compute));
  CK(cudaStreamSynchronize(compute));
  for (size_t i = 0; i < readback.size(); ++i) EXPECT(readback[i] == 0xCAFE0000u + uint32_t(i));

  exec.end_step(0);
  exec.finish_pass();

  EXPECT(table.get(obj).mapped_bytes == 0);
  EXPECT(dev_pool.lent_bytes() == 0);
  EXPECT(empty_host_pool.created_bytes() == 0);
  EXPECT(exec.stats().h2d_bytes == bytes);
  EXPECT(exec.stats().d2h_bytes == 0);
  EXPECT(exec.stats().release_ops == 1);

  CK(cudaFreeHost(host_buf));
}

void test_write_back_and_repull() {
  const size_t g = vmm_granularity();
  const size_t bytes = 2 * g;
  const size_t count = bytes / sizeof(uint32_t);

  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  ObjectDesc d;
  d.name = "K/V visit 0";
  d.kind = ObjectClass::kv_exact;
  d.va_bytes = bytes;
  d.bytes = bytes;
  d.persistent = true;
  d.has_host_copy = false;
  const int kv = table.add_object(d);

  StepLists lists;
  lists.pull_before_first.push_back({kv, 0, bytes, 0});
  StepEntry s0, s1, s2;
  s0.write_back.push_back({kv, 0, bytes, 0});
  s0.release.push_back({kv, 0, bytes, 0});
  s1.pull_for_next.push_back({kv, 0, bytes, 0});
  s2.release.push_back({kv, 0, bytes, 0});
  lists.steps = {s0, s1, s2};

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  exec.start_pass(lists, compute);

  exec.begin_step(0);
  EXPECT(table.get(kv).mapped_bytes == bytes);
  EXPECT(exec.stats().h2d_bytes == 0);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(kv).device_ptr()), count, 0x4200u, compute));
  table.mark_dirty(kv, true);
  exec.end_step(0);

  EXPECT(table.get(kv).mapped_bytes == 0);
  EXPECT(table.get(kv).has_host_copy);
  EXPECT(!table.get(kv).dirty);
  EXPECT(exec.stats().d2h_bytes == bytes);

  exec.begin_step(1);
  exec.end_step(1);

  exec.begin_step(2);
  EXPECT(table.get(kv).mapped_bytes == bytes);
  EXPECT(exec.stats().h2d_bytes == bytes);
  uint32_t head = 0, tail = 0;
  CK(cudaMemcpyAsync(&head, table.get(kv).device_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost, compute));
  CK(cudaMemcpyAsync(&tail, table.get(kv).device_ptr() + bytes - sizeof(uint32_t), sizeof(uint32_t),
                     cudaMemcpyDeviceToHost, compute));
  CK(cudaStreamSynchronize(compute));
  EXPECT(head == 0x4200u);
  EXPECT(tail == 0x4200u + uint32_t(count - 1));
  exec.end_step(2);
  exec.finish_pass();

  EXPECT(dev_pool.lent_bytes() == 0);
}

void test_step_executor_walk_lists() {
  const size_t g = vmm_granularity();
  const size_t w_bytes = 8 * g;  // 16 MiB per layer weight
  const size_t count = w_bytes / sizeof(uint32_t);
  constexpr int kLayers = 4;

  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  std::vector<uint32_t*> host_weights(kLayers, nullptr);
  std::vector<int> w_ids(kLayers, -1);
  for (int l = 0; l < kLayers; ++l) {
    CK(cudaHostAlloc(&host_weights[size_t(l)], w_bytes, cudaHostAllocDefault));
    for (size_t i = 0; i < count; ++i) host_weights[size_t(l)][i] = uint32_t((l + 1) * 100000) + uint32_t(i);
    ObjectDesc d;
    d.name = "L" + std::to_string(l) + " dense";
    d.kind = ObjectClass::dense_weights;
    d.va_bytes = w_bytes;
    d.bytes = w_bytes;
    d.external_host = reinterpret_cast<uint8_t*>(host_weights[size_t(l)]);
    d.has_host_copy = true;
    w_ids[size_t(l)] = table.add_object(d);
  }

  ObjectDesc ws_desc;
  ws_desc.name = "step workspace";
  ws_desc.kind = ObjectClass::workspace;
  ws_desc.va_bytes = 12 * g;
  const int ws_id = table.add_object(ws_desc);

  const size_t ws_sizes[kLayers] = {8 * g, 12 * g, 8 * g, 8 * g};
  StepLists lists;
  lists.workspace_object = ws_id;
  lists.pull_before_first.push_back({w_ids[0], 0, w_bytes, 0});
  for (int l = 0; l < kLayers; ++l) {
    StepEntry e;
    e.visit = l;
    e.physical_layer = l;
    e.workspace_bytes = ws_sizes[l];
    if (l + 1 < kLayers) e.pull_for_next.push_back({w_ids[size_t(l + 1)], 0, w_bytes, 0});
    e.release.push_back({w_ids[size_t(l)], 0, w_bytes, 0});
    lists.steps.push_back(std::move(e));
  }

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  exec.start_pass(lists, compute, /*time_events=*/true);

  for (int l = 0; l < kLayers; ++l) {
    exec.begin_step(size_t(l));
    const size_t expected_live = w_bytes + (l + 1 < kLayers ? w_bytes : 0) + ws_sizes[l];
    EXPECT(table.total_mapped_device_bytes() == expected_live);

    CK(launch_add_u32(reinterpret_cast<uint32_t*>(table.get(ws_id).device_ptr()),
                      reinterpret_cast<const uint32_t*>(table.get(w_ids[size_t(l)]).device_ptr()), count, 7u, compute));
    uint32_t sample = 0;
    CK(cudaMemcpyAsync(&sample, table.get(ws_id).device_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
    EXPECT(sample == uint32_t((l + 1) * 100000) + 7u);

    exec.end_step(size_t(l));
  }
  exec.finish_pass();

  // Peak live across the 4 steps was step 1: 8g (L1) + 8g (L2 prefetch) + 12g (workspace) = 28g.
  EXPECT(dev_pool.peak_lent_bytes() == 28 * g);
  EXPECT(dev_pool.created_bytes() <= 28 * g);
  EXPECT(dev_pool.lent_bytes() == 0);
  EXPECT(exec.stats().h2d_bytes == kLayers * w_bytes);
  EXPECT(exec.stats().d2h_bytes == 0);
  EXPECT(exec.stats().steps_executed == kLayers);

  std::printf(
      "paged_test stats: maps=%llu (%.3f ms) unmaps=%llu (%.3f ms) access=%llu (%.3f ms) creates=%llu (%.3f ms) "
      "h2d=%.3f ms\n",
      (unsigned long long)exec.stats().vmm.map_calls, exec.stats().vmm.map_ms,
      (unsigned long long)exec.stats().vmm.unmap_calls, exec.stats().vmm.unmap_ms,
      (unsigned long long)exec.stats().vmm.access_calls, exec.stats().vmm.access_ms,
      (unsigned long long)exec.stats().vmm.create_calls, exec.stats().vmm.create_ms, exec.stats().h2d_ms);

  for (uint32_t* p : host_weights) CK(cudaFreeHost(p));
}

}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::printf("paged_test: no CUDA device, skipping\n");
    return 77;
  }
  test_page_pool_reuse_and_classes();
  test_delta_remap_and_fixed_va();
  test_unmap_without_pinned_destination();
  test_write_back_and_repull();
  test_step_executor_walk_lists();
  if (g_failed) {
    std::fprintf(stderr, "paged_test: %d checks failed\n", g_failed);
    return 1;
  }
  std::printf("paged_test: all checks passed\n");
  return 0;
}
