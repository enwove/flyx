// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit and GPU tests for the paged VMM infrastructure (PagePool, ObjectTable, StepExecutor, PagedRuntime)
// including all review regression cases (F-01..F-15) and walk-vs-executor stats parity.
#include "backends/cuda/backend.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/regions/paged_row_banks.h"
#include "backends/cuda/runtime/alloc_audit.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/paged/paged_group_offsets.h"
#include "backends/cuda/runtime/paged/bind_kv.h"
#include "backends/cuda/runtime/paged/bind_rows.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/expert_cache.h"
#include "backends/cuda/runtime/paged/host_copy.h"
#include "backends/cuda/runtime/paged/host_transfer_engine.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/page_pool.h"
#include "backends/cuda/runtime/paged/pageable_pool.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/paged_weights_state.h"
#include "backends/cuda/runtime/paged/weight_publish.h"
#include "backends/cuda/runtime/paged/phase_switch.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/paged/pass_hooks.h"
#include "backends/cuda/runtime/paged/sparse_kv_fetcher.h"
#include "backends/cuda/runtime/paged/step_executor.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "backends/cuda/runtime/side_stream.h"
#include "core/interfaces/adapter_sizing.h"
#include "core/interfaces/drafter_kv.h"
#include "core/plan/dense_offload.h"
#include "core/plan/pool_layout.h"
#include "core/plan/resource_walk.h"
#include "core/plan/stream_arena.h"
#include "ops/ple/hash.h"
#include "tests/common/keep_everything.h"
#include "tests/common/pool_slot.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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
  PagePool pool(/*host=*/false, -1, [&](int64_t delta) { ledger.fetch_add(delta, std::memory_order_relaxed); });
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
    d.logical_bytes = 4 * g;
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
  const uintptr_t fixed_va = table.get(ws).device.va();
  EXPECT(fixed_va != 0);

  VmmStats st;
  // Map 16*g, write pattern across all 16*g.
  table.map_device(ws, 16 * g, &st);
  EXPECT(table.get(ws).mapped_bytes() == 16 * g);
  EXPECT(st.map_calls == 16 && st.map_granules == 16 && st.access_calls == 1 && st.unmap_calls == 0);
  const size_t n16 = (16 * g) / sizeof(uint32_t);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(ws).fixed_device_ptr()), n16, 0x1000u, nullptr));
  CK(cudaDeviceSynchronize());

  // No-op: same size -> 0 driver calls.
  table.map_device(ws, 16 * g, &st);
  EXPECT(st.map_calls == 16 && st.access_calls == 1 && st.unmap_calls == 0);

  // Shrink 16g -> 10g (formerly straddled 16x block!): MUST unmap strictly [10g, 16g) in 1 call, 0 maps, prefix intact!
  table.map_device(ws, 10 * g, &st);
  EXPECT(table.get(ws).mapped_bytes() == 10 * g);
  EXPECT(table.get(ws).device.va() == fixed_va);
  EXPECT(st.map_calls == 16);  // ZERO new maps on shrink!
  EXPECT(st.access_calls == 1);
  EXPECT(st.unmap_calls == 1 && st.unmap_granules == 6);
  uint32_t w_head = 0, w_tail = 0;
  CK(cudaMemcpy(&w_head, table.get(ws).fixed_device_ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(&w_tail, table.get(ws).fixed_device_ptr() + 10 * g - sizeof(uint32_t), sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
  EXPECT(w_head == 0x1000u);
  EXPECT(w_tail == 0x1000u + uint32_t((10 * g) / sizeof(uint32_t) - 1));

  // Grow 10g -> 33g, write full 33g, shrink 33g -> 31g: prefix [0, 31g) MUST remain completely intact, 0 maps on shrink!
  table.map_device(ws, 33 * g, &st);
  EXPECT(table.get(ws).mapped_bytes() == 33 * g);
  const size_t n33 = (33 * g) / sizeof(uint32_t);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(ws).fixed_device_ptr()), n33, 0x7000u, nullptr));
  CK(cudaDeviceSynchronize());
  const uint64_t maps_before_shrink = st.map_calls;
  const uint64_t acc_before_shrink = st.access_calls;
  table.map_device(ws, 31 * g, &st);
  EXPECT(table.get(ws).mapped_bytes() == 31 * g);
  EXPECT(st.map_calls == maps_before_shrink);
  EXPECT(st.access_calls == acc_before_shrink);
  EXPECT(st.unmap_calls == 2 && st.unmap_granules == 8);
  CK(cudaMemcpy(&w_tail, table.get(ws).fixed_device_ptr() + 31 * g - sizeof(uint32_t), sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
  EXPECT(w_tail == 0x7000u + uint32_t((31 * g) / sizeof(uint32_t) - 1));

  // Unaligned byte sizes: 3*g + 12345 -> rounds to 4*g; then 1*g + 777 -> rounds to 2*g; prefix preserved.
  table.map_device(ws, 3 * g + 12345, &st);
  EXPECT(table.get(ws).mapped_bytes() == 4 * g);
  table.map_device(ws, 1 * g + 777, &st);
  EXPECT(table.get(ws).mapped_bytes() == 2 * g);
  CK(cudaMemcpy(&w_tail, table.get(ws).fixed_device_ptr() + 2 * g - sizeof(uint32_t), sizeof(uint32_t),
                cudaMemcpyDeviceToHost));
  EXPECT(w_tail == 0x7000u + uint32_t((2 * g) / sizeof(uint32_t) - 1));

  table.unmap_device(ws, &st);
  EXPECT(table.get(ws).mapped_bytes() == 0 && dev_pool.lent_bytes() == 0);
}

// Case 2 (F-02): Pull without valid host copy MUST throw (and never skip silently or leak pages).
void test_pull_without_host_copy_throws() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  // Object without host copy: pull must throw std::logic_error, leaving 0 arena bindings and 0 pull_ops.
  table.arena().ensure(2 * g);
  ObjectDesc d;
  d.name = "unbacked_weight";
  d.kind = ObjectClass::dense_weights;
  d.va_bytes = 2 * g;
  d.logical_bytes = 2 * g;
  const int id = table.add_object(d);
  EXPECT(throws_type<std::invalid_argument>([&] { table.ensure_host_backing(id, 2 * g, HostTier::none); }));

  StepLists lists;
  lists.pull_before_first.push_back({id, 0, 2 * g, 0, /*arena_offset=*/0});
  lists.steps.push_back(StepEntry{});

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  EXPECT(throws_type<std::logic_error>([&] { exec.start_pass(lists, compute); }));
  EXPECT(!exec.in_pass());
  EXPECT(table.get(id).mapped_bytes() == 0);
  EXPECT(table.arena().live_bytes() == 0);
  EXPECT(exec.stats().pull_ops == 0);
  EXPECT(exec.stats().h2d_bytes == 0);

  // Pull piece missing an arena_offset must be refused loudly (no per-pull VMM fallback).
  table.ensure_host_backing(id, 2 * g, HostTier::pinned);
  table.add_host_valid_range(id, 0, 2 * g);
  EXPECT(throws_type<std::invalid_argument>([&] { exec.issue_pull({{id, 0, 2 * g, 0, kNoArenaOffset}}, nullptr); }));
  EXPECT(table.arena().live_bytes() == 0 && table.get(id).mapped_bytes() == 0);
}

// A final pull can change address on the way back to decode. Only the actual surviving binding is a source.
void test_final_pull_sources() {
  PagePool dev_pool(/*host=*/false), host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.arena().ensure(2 * g);
  ObjectDesc d;
  d.name = "streamed";
  d.kind = ObjectClass::dense_weights;
  d.va_bytes = d.logical_bytes = g;
  const int id = table.add_object(d);
  table.ensure_host_backing(id, g, HostTier::pinned);
  table.add_host_valid_range(id, 0, g);
  StepLists lists;
  const StepPiece a{id, 0, g, 0, 0}, b{id, 0, g, 0, g};
  lists.pull_before_first = {a, b};
  lists.steps.resize(2);
  lists.steps[0].release = {a};
  // The last step reuses the first pull's slot for its workspace. Only b survives.
  ObjectDesc ws;
  ws.name = "workspace";
  ws.kind = ObjectClass::workspace;
  ws.va_bytes = g;
  lists.workspace_object = table.add_object(ws);
  lists.steps[1].workspace_bytes = g;
  lists.steps[1].workspace_arena_offset = 0;
  lists.steps[1].release = {b};
  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  const auto pass = [&] {
    exec.start_pass(lists, compute);
    for (size_t i = 0; i < lists.steps.size(); ++i) {
      exec.begin_step(i);
      exec.end_step(i);
    }
  };
  pass();
  exec.finish_pass(true);
  const auto sources = exec.take_return_sources();
  EXPECT(sources.size() == 1 && sources.front().offset == g && sources.front().bytes == g);
  EXPECT(exec.take_return_sources().empty());
  pass();
  exec.tail_writes(2 * g - 1, 1);
  exec.finish_pass(true);
  EXPECT(exec.take_return_sources().empty());
  pass();
  exec.finish_pass(true);
  exec.issue_pull({b}, nullptr);
  table.unbind_arena_range(id, 0, g, g);
  EXPECT(exec.take_return_sources().empty());
  pass();
  exec.finish_pass(false);
  EXPECT(exec.take_return_sources().empty());
  pass();
  exec.abort_pass();
  EXPECT(exec.take_return_sources().empty());
}

// The stream arena past what the plans use stays mapped, held for the device pool: counted idle, taken back by the next
// publish without a mapping call, and given back (unmapped) only when the pool runs short of free handles or trims
// past them.
void test_stream_arena_holds_its_tail() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  VmmStats st;
  table.arena().ensure(6 * g, &st);
  EXPECT(st.map_calls == 6 && st.access_calls == 1 && table.arena().mapped_bytes() == 6 * g);

  // A decode publish whose plans use 2 granules: no unmap, the pool counts the other 4 idle.
  table.arena().shrink(2 * g);
  EXPECT(table.arena().mapped_bytes() == 2 * g && table.arena().held_bytes() == 4 * g);
  EXPECT(dev_pool.lent_bytes() == 2 * g && dev_pool.free_bytes() == 4 * g && dev_pool.created_bytes() == 6 * g);
  EXPECT(dev_pool.usage().lent == 2 * g && dev_pool.usage().idle == 4 * g);

  // The next prompt's publish takes 3 back: no mapping call, and the arena writes them.
  st = {};
  table.arena().ensure(5 * g, &st);
  EXPECT(st.map_calls == 0 && st.access_calls == 0 && st.unmap_calls == 0);
  EXPECT(table.arena().mapped_bytes() == 5 * g && table.arena().held_bytes() == g);
  EXPECT(cudaMemset(table.arena().ptr() + 4 * g, 0x5a, g) == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess);

  // An acquire short of free handles has the held one given back before the pool makes a new one.
  st = {};
  std::vector<uint64_t> loan;
  dev_pool.acquire_granules(2, &loan, &st);
  EXPECT(loan.size() == 2 && st.unmap_calls == 1 && st.create_calls == 1 && table.arena().held_bytes() == 0);
  EXPECT(dev_pool.created_bytes() == 7 * g && dev_pool.free_bytes() == 0);
  dev_pool.give_back(loan);

  // A trim gives the free handles back first, the held ones only past them.
  table.arena().shrink(3 * g);
  EXPECT(table.arena().held_bytes() == 2 * g && dev_pool.free_bytes() == 4 * g);
  st = {};
  dev_pool.trim(3 * g, &st);
  EXPECT(st.unmap_calls == 0 && st.release_calls == 1 && table.arena().held_bytes() == 2 * g &&
         dev_pool.free_bytes() == 3 * g);
  dev_pool.trim(0, &st);
  EXPECT(st.unmap_calls == 1 && table.arena().held_bytes() == 0 && dev_pool.free_bytes() == 0);
  EXPECT(dev_pool.created_bytes() == 3 * g && table.arena().mapped_bytes() == 3 * g);

  // Part of the held run given back, then the rest taken back: the part given back is the run's last granule, so the
  // ones taken back are still mapped, and the arena writes all of them.
  const auto mapped = [&](size_t from, size_t to) {
    bool all = true;
    for (size_t at = from; at < to; at += g) {
      int on = 0;
      all &= vmm::driver().pointer_get_attr(&on, CU_POINTER_ATTRIBUTE_MAPPED,
                                            reinterpret_cast<CUdeviceptr>(table.arena().ptr() + at)) ==
                 CUDA_SUCCESS &&
             on != 0;
    }
    return all;
  };
  table.arena().ensure(6 * g, &st);
  table.arena().shrink(2 * g);
  st = {};
  dev_pool.acquire_granules(1, &loan, &st);
  EXPECT(st.unmap_calls == 1 && st.create_calls == 0 && table.arena().held_bytes() == 3 * g);
  EXPECT(mapped(0, 5 * g) && !mapped(5 * g, 6 * g));
  st = {};
  table.arena().ensure(5 * g, &st);
  EXPECT(st.map_calls == 0 && st.access_calls == 0 && table.arena().mapped_bytes() == 5 * g &&
         table.arena().held_bytes() == 0);
  const bool whole = mapped(0, 5 * g);  // (a write to an unmapped granule would end the process's CUDA context)
  EXPECT(whole);
  if (whole) {
    EXPECT(cudaMemset(table.arena().ptr(), 0x3c, 5 * g) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess);
  }
  dev_pool.give_back(loan);
  table.release_all_device(&st);
  EXPECT(table.arena().mapped_bytes() == 0 &&
         dev_pool.created_bytes() == dev_pool.lent_bytes() + dev_pool.free_bytes());
}

// Case 3 (F-01, F-05): Non-zero offsets, interleaved multi-slice live/release, sub-granule refcount, partial WB.
void test_nonzero_offsets_slices_and_partial_writeback() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.arena().ensure(4 * g);

  // Two slices of one 4g object: slice 0 at [0, 2g), slice 1 at [2g, 4g).
  ObjectDesc d;
  d.name = "visit_rows";
  d.kind = ObjectClass::row_result;
  d.va_bytes = 4 * g;
  d.logical_bytes = 4 * g;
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
  EXPECT(table.arena().live_bytes() == 2 * g);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(rows, 0, 2 * g)), (2 * g) / 4, 0xAAA00000u,
                     compute));
  table.mark_dirty_range(rows, 0, 2 * g);
  exec.end_step(0);

  // Step 1: produce slice 1 while slice 0 is still live; write-back & release ONLY slice 0.
  exec.begin_step(1);
  EXPECT(table.arena().live_bytes() == 4 * g);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(rows, 2 * g, 2 * g)), (2 * g) / 4,
                     0xBBB00000u, compute));
  table.mark_dirty_range(rows, 2 * g, 2 * g);
  exec.end_step(1);

  // After step 1: slice 0 is unbound (2g live), slice 1 STILL bound!
  EXPECT(table.arena().live_bytes() == 2 * g);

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
  EXPECT(table.arena().live_bytes() == 2 * g);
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
  kv_desc.logical_bytes = 4 * g;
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
  EXPECT(table.get(kv).mapped_bytes() == g);
  table.release_device_range(kv, 0, 1024);
  EXPECT(table.get(kv).mapped_bytes() == g);  // granule 0 stays mapped for second slice!
  table.release_device_range(kv, 1024, 1024);
  EXPECT(table.get(kv).mapped_bytes() == 0);  // now unmapped!
  EXPECT(table.arena().live_bytes() == 0);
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
  table.arena().ensure(3 * w_bytes);  // double-buffered slots at 0 and w_bytes, then the workspace
  std::vector<int> w_ids(kSteps, -1);
  for (int i = 0; i < kSteps; ++i) {
    ObjectDesc d;
    d.name = "async_w" + std::to_string(i);
    d.kind = ObjectClass::dense_weights;
    d.va_bytes = w_bytes;
    d.logical_bytes = w_bytes;
    w_ids[size_t(i)] = table.add_object(d);
    table.ensure_host_backing(w_ids[size_t(i)], w_bytes, HostTier::pinned);
    auto* hw = reinterpret_cast<uint32_t*>(table.get(w_ids[size_t(i)]).host_ptr());
    for (size_t k = 0; k < count; ++k) hw[k] = uint32_t((i + 1) * 10000) + uint32_t(k);
    table.add_host_valid_range(w_ids[size_t(i)], 0, w_bytes);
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
    e.workspace_arena_offset = 2 * w_bytes;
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
    EXPECT(table.arena().live_bytes() == 0);
    EXPECT(dev_pool.lent_bytes() == 3 * w_bytes);  // only the pre-mapped streaming arena stays mapped
    EXPECT(exec.stats().vmm.unmap_calls == 0);
    if (timed) {
      EXPECT(exec.stats().h2d_ms > 0.0);
      EXPECT(exec.stats().compute_ms > 0.0);
    }
  }

  CK(cudaFreeHost(host_results));
}

// Case 5 (F-04): Release overlapping in-flight pull_for_next is rejected (both arena range and fixed-VA).
void test_release_pull_overlap_rejected() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.arena().ensure(2 * g);

  ObjectDesc d;
  d.name = "overlap_obj";
  d.va_bytes = 2 * g;
  d.logical_bytes = 2 * g;
  const int obj = table.add_object(d);
  table.ensure_host_backing(obj, 2 * g, HostTier::pinned);
  table.add_host_valid_range(obj, 0, 2 * g);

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
}

// Case 6 (F-09, F-10): Error injection (tight-cap host pool on WB, 2nd-piece atomic rollback, state machine).
void test_error_injection_and_state_machine() {
  PagePool dev_pool(/*host=*/false);
  const size_t g = dev_pool.granule();
  PagePool tight_host(/*host=*/true);
  tight_host.set_cap_bytes(g);
  ObjectTable table(dev_pool, tight_host, /*register_audit=*/false);

  ObjectDesc d0, d1;
  d0.name = "pre_backed";
  d0.va_bytes = g;
  d0.logical_bytes = g;
  d0.persistent = true;
  d1.name = "pool_backed";
  d1.va_bytes = g;
  d1.logical_bytes = g;
  d1.persistent = true;
  const int o0 = table.add_object(d0);
  const int o1 = table.add_object(d1);
  // Pre-back o0 in pinned HostSpanPool, consuming the single granule allowed by tight_host.
  table.ensure_host_backing(o0, g, HostTier::pinned);
  table.add_host_valid_range(o0, 0, g);

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);

  // Tight-cap host pool on write-back: piece 0 is already backed, piece 1 needs a new granule -> MUST fail before mutating piece 0!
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
  table.arena().ensure(2 * g);
  EXPECT(throws_type<std::logic_error>(
      [&] { exec.issue_pull({{o0, 0, g, 0, 0}, {o1, 0, g, 0, g}}, nullptr); }));
  EXPECT(table.arena().live_bytes() == 0 && table.get(o0).mapped_bytes() == 0 && table.get(o1).mapped_bytes() == 0);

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
    EXPECT(table.get(o0).mapped_bytes() == g);  // piece 0 was NOT unmapped!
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
}

// Regression test for step 1 run b's refusal: releasing a read-only weight whose pinned backing already fills
// host_pool's cap succeeds via the pre-mapped streaming arena with zero per-pull VMM calls and zero D2H / extra host allocs.
void test_unmap_without_pinned_destination() {
  PagePool dev_pool(/*host=*/false);
  const size_t g = dev_pool.granule();
  const size_t bytes = 4 * g;
  PagePool exact_host_pool(/*host=*/true);
  exact_host_pool.set_cap_bytes(bytes);
  ObjectTable table(dev_pool, exact_host_pool, /*register_audit=*/false);
  table.arena().ensure(bytes);

  ObjectDesc d;
  d.name = "L0 dense";
  d.kind = ObjectClass::dense_weights;
  d.va_bytes = bytes;
  d.logical_bytes = bytes;
  const int obj = table.add_object(d);
  table.ensure_host_backing(obj, bytes, HostTier::pinned);
  auto* host_buf = reinterpret_cast<uint32_t*>(table.get(obj).host_ptr());
  for (size_t i = 0; i < bytes / 4; ++i) host_buf[i] = 0xCAFE0000u + uint32_t(i);
  table.add_host_valid_range(obj, 0, bytes);
  EXPECT(exact_host_pool.created_bytes() == bytes);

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
  EXPECT(table.arena().live_bytes() == bytes);
  uint32_t readback = 0;
  CK(cudaMemcpyAsync(&readback, table.current_device_ptr(obj), 4, cudaMemcpyDeviceToHost, compute));
  CK(cudaStreamSynchronize(compute));
  EXPECT(readback == 0xCAFE0000u);
  exec.end_step(0);
  exec.finish_pass();

  EXPECT(table.arena().live_bytes() == 0 && dev_pool.lent_bytes() == bytes);
  EXPECT(exec.stats().vmm.map_calls == 0 && exec.stats().vmm.unmap_calls == 0 && exec.stats().vmm.access_calls == 0);
  EXPECT(exact_host_pool.created_bytes() == bytes && exec.stats().d2h_bytes == 0 && exec.stats().h2d_bytes == bytes);
}

void publish_flat(PagedRuntime& rt, const flyx::plan::FlatResourcePlan& flat,
                  bool preserve_resident_kv = false,
                  size_t live_device_ceiling = std::numeric_limits<size_t>::max(),
                  size_t live_pinned_ceiling = std::numeric_limits<size_t>::max()) {
  if (flat.is_decode)
    rt.enter_decode(*flat.c_pass(), preserve_resident_kv, live_pinned_ceiling);
  else
    rt.enter_prefill(*flat.c_pass(), preserve_resident_kv, live_device_ceiling, live_pinned_ceiling);
}

// The ranges pinned as resident: the objects' own fixed-VA ones and the shared pool's slots.
size_t resident_pieces(const PagedRuntime& rt) {
  return rt.fixed_resident_pieces().size() + rt.pool_resident_pieces().size();
}

void place_flat(PagedRuntime& rt, const flyx::plan::FlatResourcePlan& flat) {
  const flyx_res_layout lay = flat.make_layout();
  rt.place(lay);
}

// A pinned object's contents from `host_src` as the weight binding copies them: on the critical lane, ordered on
// `stream` (null: rt.lanes().sync to wait for them).
void load_resident(PagedRuntime& rt, int tid, const uint8_t* host_src, size_t bytes, cudaStream_t stream) {
  uint8_t* const dst = rt.resident_load_target(tid, host_src, bytes);
  (void)rt.lanes().h2d(
      [&](cudaStream_t lane) { CK(cudaMemcpyAsync(dst, host_src, bytes, cudaMemcpyHostToDevice, lane)); }, stream);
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
    s.workspace_bytes = ws;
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
  wopt.held_granule_bytes = g;
  const auto wr = flyx::plan::walk(m, flyx::plan::floor_plan(m), wopt);
  EXPECT(wr.valid);

  ManifestRequest req;
  req.rows = 16;
  req.pass_rows = 16;
  req.sub_rows = 8;
  req.order = ManifestOrder::layer_by_layer;
  auto flat = flyx::plan::flatten_resource_plan(m, wr, req);
  flyx_res_vmm_cost out_cost{};
  flat.mutable_c_pass()->out_vmm_cost = &out_cost;

  publish_flat(rt, flat);
  EXPECT(out_cost.granule_bytes == g && out_cost.unmap_ms_per_granule > 0.0);
  // Load-time pool prewarming + backend accounting (F-06):
  EXPECT(rt.device_pool().created_bytes() > 0);
  EXPECT(size_t(dev_acct.load()) == rt.device_pool().created_bytes());
  EXPECT(size_t(host_acct.load()) == rt.host_pool().created_bytes());

  // Back host sources for weights and initial KV prefix in ObjectTable's HostSpanPool / pinned host VA.
  const int tid_w0 = rt.find_object_by_key(m.objects[size_t(w0)].key);
  const int tid_w1 = rt.find_object_by_key(m.objects[size_t(w1)].key);
  const int tid_kv = rt.find_object_by_key(m.objects[size_t(kv0)].key);
  EXPECT(tid_w0 >= 0 && tid_w1 >= 0 && tid_kv >= 0);
  rt.objects().ensure_host_backing(tid_w0, 4 * g, HostTier::pinned);
  rt.objects().ensure_host_backing(tid_w1, 4 * g, HostTier::pinned);
  rt.objects().ensure_host_backing(tid_kv, 4 * g, HostTier::pinned);
  std::memset(rt.objects().get(tid_w0).host_ptr(), 0x11, 4 * g);
  std::memset(rt.objects().get(tid_w1).host_ptr(), 0x22, 4 * g);
  std::memset(rt.objects().get(tid_kv).host_ptr(), 0x33, 4 * g);
  rt.objects().add_host_valid_range(tid_w0, 0, 4 * g);
  rt.objects().add_host_valid_range(tid_w1, 0, 4 * g);
  rt.objects().add_host_valid_range(tid_kv, 0, 4 * g);

  // Execute the full flattened plan and compare every step's bytes with the walk's.
  CudaStream compute;
  compute.create();
  rt.executor().reset_stats();
  rt.executor().start_pass(rt.lists(), compute, /*time_events=*/true);

  // Mid-pass load_plan MUST be refused (F-10)!
  EXPECT(throws_type<std::logic_error>([&] { publish_flat(rt, flat); }));

  for (size_t s = 0; s < rt.lists().steps.size(); ++s) {
    rt.executor().begin_step(s);
    // The arena alone is mapped, all pass long; what lives in it follows the step.
    EXPECT(rt.objects().total_mapped_device_bytes() == wr.held_peak_bytes);
    EXPECT(rt.objects().arena().live_bytes() ==
           wr.steps[s].streamed_bytes + wr.steps[s].prefetch_bytes + wr.steps[s].workspace_bytes);
    rt.executor().end_step(s);
  }
  rt.executor().finish_pass();

  // Zero cuMemCreate during serving (prewarmed at load, F-06)!
  EXPECT(rt.executor().stats().vmm.create_calls == 0);
  EXPECT(rt.executor().stats().vmm.release_calls == 0);
  EXPECT(rt.objects().arena().live_bytes() == 0);
  EXPECT(rt.device_pool().lent_bytes() == vmm::round_up(wr.stream_arena_bytes, g));

  // Publishing maps what the walk says the pool holds; the pass itself maps and unmaps nothing.
  const auto& vmm = rt.executor().stats().vmm;
  const auto& lvmm = rt.load_vmm_stats();
  EXPECT(lvmm.map_granules == wr.held_peak_bytes / g);
  EXPECT(vmm.map_calls == 0 && vmm.unmap_calls == 0 && vmm.access_calls == 0);

  // Re-publish validation checks (F-07, F-13, F-15):
  {
    auto bad_ws = flat;
    bad_ws.header.max_workspace_bytes = 8 * g;  // exceeds reserved 4*g VA
    EXPECT(throws_type<std::out_of_range>([&] { publish_flat(rt, bad_ws); }));
  }
  {
    auto bad_obj = flat;
    bad_obj.objects[0].bytes = 8 * g;  // exceeds reserved 4*g VA
    bad_obj.objects[0].max_bytes = 8 * g;
    EXPECT(throws_type<std::out_of_range>([&] { publish_flat(rt, bad_obj); }));
  }
  {
    auto bad_kind = flat;
    bad_kind.objects[0].kind = 99;
    EXPECT(throws_type<std::invalid_argument>([&] { publish_flat(rt, bad_kind); }));
  }
  {
    auto dup_key = flat;
    dup_key.objects[1].key = dup_key.objects[0].key;
    EXPECT(throws_type<std::invalid_argument>([&] { publish_flat(rt, dup_key); }));
  }
  {
    auto bad_piece = flat;
    bad_piece.pull_before_first[0].object = 999;
    EXPECT(throws_type<std::out_of_range>([&] { publish_flat(rt, bad_piece); }));
  }
  {
    auto bad_off = flat;
    bad_off.pull_before_first[0].offset = 3 * g;
    bad_off.pull_before_first[0].bytes = 2 * g;  // 5g > 4g VA
    EXPECT(throws_type<std::out_of_range>([&] { publish_flat(rt, bad_off); }));
  }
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
  z.logical_bytes = 0;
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
  flat.header = flyx_res_pass_plan{};
  flat.header.struct_size = uint32_t(sizeof(flyx_res_pass_plan));
  flat.is_decode = (phase == 1u);
  flat.header.rows = 1;
  flat.header.pass_rows = 1;
  flat.header.sub_rows = 1;
  flat.header.order = 0;
  flat.header.pull_ahead = pull_ahead;
  flat.header.max_workspace_bytes = max_workspace;
  flat.header.stream_arena_bytes = stream_arena_bytes;
  flat.header.stream_arena_align = 256;
  if (flat.resident_slots.empty()) {
    for (size_t i = 0; i < flat.objects.size(); ++i) {
      if (flat.objects[i].resident != 0 && flat.objects[i].bytes > 0) {
        flyx_res_slot rs{};
        rs.object = int32_t(i);
        rs.flags = 0u;
        rs.pool_offset = FLYX_RES_FIXED_VA;
        rs.bytes = flat.objects[i].bytes;
        flat.resident_slots.push_back(rs);
      }
    }
  }
  flat.rebind_pointers();
}

uint32_t read_device_u32(const uint8_t* ptr, cudaStream_t stream = nullptr) {
  uint32_t v = 0;
  if (stream) {
    CK(cudaMemcpyAsync(&v, ptr, sizeof(v), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
  } else {
    CK(cudaMemcpy(&v, ptr, sizeof(v), cudaMemcpyDeviceToHost));
  }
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

  publish_flat(rt, flat);
  EXPECT(rt.plan_pull_ahead() == 1 && rt.lists().pull_ahead == 1);
  const int expert = rt.find_object_by_key(101);
  EXPECT(expert >= 0);
  EXPECT(resident_pieces(rt) == 1);
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);  // 2g resident pin + 2g streaming arena mapped at load
  EXPECT(rt.device_pool().created_bytes() == 4 * g);
  EXPECT(rt.device_pool().lent_bytes() == 4 * g);

  // Resident contents live on the device from load on.
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(rt.objects().get(expert).fixed_device_ptr()), (2 * g) / 4, 0xE5000000u,
                     nullptr));
  CK(cudaDeviceSynchronize());

  const int dense = rt.find_object_by_key(102);
  rt.objects().ensure_host_backing(dense, 2 * g, HostTier::pinned);
  std::memset(rt.objects().get(dense).host_ptr(), 0x11, 2 * g);
  rt.objects().add_host_valid_range(dense, 0, 2 * g);

  CudaStream compute;
  compute.create();
  rt.executor().start_pass(rt.lists(), compute);
  rt.executor().begin_step(0);
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);  // resident pin + streaming arena (zero VMM on pull!)
  EXPECT(rt.objects().arena().live_bytes() == 2 * g);
  rt.executor().end_step(0);
  rt.executor().finish_pass();
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);  // arena stays mapped; resident pin untouched
  EXPECT(rt.objects().arena().live_bytes() == 0);
  EXPECT(rt.objects().get(expert).mapped_bytes() == 2 * g);
  EXPECT(read_device_u32(rt.objects().get(expert).fixed_device_ptr()) == 0xE5000000u);

  // Re-publishing the same resident set keeps the pin (no remap, contents survive).
  publish_flat(rt, flat);
  EXPECT(rt.objects().total_mapped_device_bytes() == 4 * g);
  EXPECT(read_device_u32(rt.objects().get(expert).fixed_device_ptr()) == 0xE5000000u);

  // A plan that no longer marks the object resident retires the pin (streaming arena stays mapped).
  auto flat2 = flat;
  flat2.objects[0].resident = 0;
  flat2.objects[0].keep = FLYX_RES_KEEP_HOST_READ;
  flat2.resident_slots.clear();
  flat2.rebind_pointers();
  publish_flat(rt, flat2);
  EXPECT(resident_pieces(rt) == 0);
  EXPECT(rt.objects().get(expert).mapped_bytes() == 0);
  EXPECT(rt.objects().total_mapped_device_bytes() == 2 * g);  // streaming arena only
}

// Case N-2: aborting mid-pass releases every pull/allocate the pass acquired (but nothing held before the pass).
void test_abort_pass_releases_acquisitions() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.arena().ensure(2 * g);

  auto add_backed = [&](const char* name, int fill_byte) {
    ObjectDesc d;
    d.name = name;
    d.kind = ObjectClass::dense_weights;
    d.va_bytes = g;
    d.logical_bytes = g;
    const int id = table.add_object(d);
    table.ensure_host_backing(id, g, HostTier::pinned);
    std::memset(table.get(id).host_ptr(), fill_byte, g);
    table.add_host_valid_range(id, 0, g);
    return id;
  };
  const int a = add_backed("a", 0xA0);
  const int b = add_backed("b", 0xB0);
  ObjectDesc dc;
  dc.name = "c_alloc";
  dc.va_bytes = g;
  dc.logical_bytes = g;
  const int c = table.add_object(dc);
  ObjectDesc dx;
  dx.name = "pre_pass_pin";
  dx.va_bytes = g;
  dx.logical_bytes = g;
  const int x = table.add_object(dx);
  ObjectDesc dd;
  dd.name = "no_host";
  dd.va_bytes = g;
  dd.logical_bytes = g;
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
    EXPECT(table.arena().live_bytes() == g);        // b bound in arena
    exec.begin_step(1);
    exec.abort_pass();  // mid-pass abort, inside a step
    EXPECT(table.total_mapped_device_bytes() == 3 * g);  // pin + 2g arena, lent c freed
    EXPECT(table.arena().live_bytes() == 0);        // b unbound
    EXPECT(table.get(b).mapped_bytes() == 0 && table.get(c).mapped_bytes() == 0);
    EXPECT(table.get(x).mapped_bytes() == g);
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
    EXPECT(table.total_mapped_device_bytes() == 3 * g && table.arena().live_bytes() == 0);
  }

  table.release_device_range(x, 0, g);
  EXPECT(table.total_mapped_device_bytes() == 2 * g && dev_pool.lent_bytes() == 2 * g);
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
    d.logical_bytes = 2 * g;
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
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(no_wb).fixed_device_ptr()), (2 * g) / 4, 0xD1000000u,
                       compute));
    EXPECT(throws_type<std::logic_error>([&] { exec.end_step(0); }));
    EXPECT(table.get(no_wb).mapped_bytes() == 2 * g);  // refused before any unmap
    exec.abort_pass();
    EXPECT(table.get(no_wb).mapped_bytes() == 0);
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
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(with_wb).fixed_device_ptr()), (2 * g) / 4, 0xD2000000u,
                       compute));
    exec.end_step(0);
    exec.finish_pass();
    EXPECT(table.get(with_wb).host_range_valid(0, 2 * g));
    EXPECT(!table.get(with_wb).is_dirty());
    EXPECT(table.get(with_wb).mapped_bytes() == 0);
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
    EXPECT(table.get(partial).mapped_bytes() == 2 * g);
    exec.abort_pass();
    EXPECT(table.get(partial).mapped_bytes() == 0);
  }
  EXPECT(table.total_mapped_device_bytes() == 0 && dev_pool.lent_bytes() == 0);
}

// Case N-4: ObjectTable host backing enforces reserved VA bounds on ensure_host_backing_range, add_host_valid_range,
// and write-backs past the object's VA, and release_host_backing clears validity and backing cleanly.
void test_host_backing_bounds_checked() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  ObjectDesc d;
  d.name = "bounded_kv";
  d.kind = ObjectClass::kv_exact;
  d.va_bytes = 2 * g;
  d.logical_bytes = 2 * g;
  d.persistent = true;
  const int obj = table.add_object(d);
  table.ensure_host_backing_range(obj, 0, g, HostTier::pinned);
  table.add_host_valid_range(obj, 0, g);

  EXPECT(table.get(obj).host_range_valid(0, g));
  EXPECT(!table.get(obj).host_range_valid(g, g));
  EXPECT(!table.get(obj).host_range_valid(0, 2 * g));
  EXPECT(throws_type<std::out_of_range>([&] { table.ensure_host_backing_range(obj, g, 2 * g, HostTier::pinned); }));
  EXPECT(throws_type<std::out_of_range>([&] { table.add_host_valid_range(obj, g, 2 * g); }));
  EXPECT(throws_type<std::invalid_argument>([&] { table.ensure_host_backing_range(obj, 0, g, HostTier::none); }));
  EXPECT(table.get(obj).host_range_valid(0, g) && !table.get(obj).host_range_valid(0, 2 * g));

  table.release_host_backing(obj);
  EXPECT(!table.get(obj).has_host_backing());
  EXPECT(!table.get(obj).host_range_valid(0, g));
  EXPECT(host_pool.lent_bytes() == 0);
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
  d.logical_bytes = 8 * g;
  const int obj = table.add_object(d);
  EXPECT(table.get(obj).map_mode == DeviceMapMode::none);

  table.acquire_device_range(obj, 3 * g, g);  // interval slice away from the prefix
  EXPECT(table.get(obj).map_mode == DeviceMapMode::interval);
  EXPECT(throws_type<std::logic_error>([&] { table.map_device(obj, 4 * g); }));
  EXPECT(throws_type<std::logic_error>([&] { table.map_device(obj, 0); }));
  table.release_device_range(obj, 3 * g, g);
  EXPECT(table.get(obj).map_mode == DeviceMapMode::none && table.get(obj).mapped_bytes() == 0);

  table.map_device(obj, 2 * g);
  EXPECT(table.get(obj).map_mode == DeviceMapMode::whole_prefix);
  EXPECT(throws_type<std::logic_error>([&] { table.acquire_device_range(obj, 0, g); }));
  table.map_device(obj, g);  // shrink stays in whole-prefix mode
  EXPECT(table.get(obj).map_mode == DeviceMapMode::whole_prefix && table.get(obj).mapped_bytes() == g);
  table.unmap_device(obj);
  EXPECT(table.get(obj).map_mode == DeviceMapMode::none && table.get(obj).mapped_bytes() == 0);

  table.acquire_device_range(obj, 0, g);  // either mode may start again from none
  EXPECT(table.get(obj).map_mode == DeviceMapMode::interval);
  table.unmap_device(obj);  // force teardown works for interval mode too
  EXPECT(table.get(obj).map_mode == DeviceMapMode::none && table.get(obj).mapped_bytes() == 0);
  EXPECT(dev_pool.lent_bytes() == 0);
}

// Granules at rest: an object that rests gives its granules back idle and still mapped, the same ranges come back
// with no driver call and the bytes they held, and the pool takes one out of its mapping before another borrower or
// a trim gets it, its clean granules first.
void test_granules_at_rest() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  {
    ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
    ObjectDesc d;
    d.name = "rest_kv";
    d.va_bytes = 8 * g;
    d.logical_bytes = 8 * g;
    const int kv = table.add_object(d);
    d.name = "rest_other";
    const int other = table.add_object(d);

    VmmStats first;
    table.acquire_device_range(kv, 0, 3 * g, &first);
    EXPECT(first.map_granules == 3 && first.access_granules == 3 && first.create_calls == 3);
    uint8_t* const p = table.get(kv).fixed_device_ptr();
    CK(cudaMemset(p, 0x5a, 3 * g));
    table.rest_device(kv);
    EXPECT(table.get(kv).mapped_bytes() == 0 && table.get(kv).map_mode == DeviceMapMode::none);
    EXPECT(dev_pool.lent_bytes() == 0 && dev_pool.free_bytes() == 3 * g && dev_pool.created_bytes() == 3 * g);
    table.rest_device(kv);  // nothing mapped: nothing to do
    EXPECT(dev_pool.free_bytes() == 3 * g);

    // The same ranges and one granule more: driver calls for the new one alone, the bytes as they were left.
    VmmStats again;
    table.acquire_device_range(kv, 0, 4 * g, &again);
    EXPECT(again.map_granules == 1 && again.access_granules == 1 && again.create_calls == 1);
    EXPECT(again.unmap_granules == 0);
    EXPECT(table.get(kv).mapped_bytes() == 4 * g && table.get(kv).map_mode == DeviceMapMode::interval);
    EXPECT(dev_pool.lent_bytes() == 4 * g && dev_pool.free_bytes() == 0);
    std::vector<uint8_t> held(3 * g);
    CK(cudaMemcpy(held.data(), p, held.size(), cudaMemcpyDeviceToHost));
    EXPECT(std::all_of(held.begin(), held.end(), [](uint8_t b) { return b == 0x5a; }));
    VmmStats released;
    table.release_device_range(kv, 0, 4 * g, &released);  // a release is an unmap as before
    EXPECT(released.unmap_granules == 4 && table.get(kv).mapped_bytes() == 0 && dev_pool.free_bytes() == 4 * g);

    // Another borrower: the two clean granules, then one at rest, out of its mapping first.
    table.acquire_device_range(kv, 0, 2 * g);
    table.rest_device(kv);
    VmmStats others;
    table.acquire_device_range(other, 0, 3 * g, &others);
    EXPECT(others.map_granules == 3 && others.unmap_granules == 1 && others.create_calls == 0);
    EXPECT(dev_pool.lent_bytes() == 3 * g && dev_pool.free_bytes() == g);
    // The first object again: the slot whose granule still rests takes it, the other maps a new one.
    VmmStats half;
    table.acquire_device_range(kv, 0, 2 * g, &half);
    EXPECT(half.map_granules == 1 && half.create_calls == 1 && half.unmap_granules == 0);
    EXPECT(table.get(kv).mapped_bytes() == 2 * g && dev_pool.lent_bytes() == 5 * g && dev_pool.free_bytes() == 0);

    // A whole-prefix object rests and comes back the same way.
    table.unmap_device(other);
    table.map_device(other, 2 * g);
    table.rest_device(other);
    VmmStats prefix;
    table.map_device(other, 2 * g, &prefix);
    EXPECT(prefix.map_granules == 0 && prefix.access_granules == 0 && prefix.unmap_granules == 0);
    EXPECT(table.get(other).map_mode == DeviceMapMode::whole_prefix && table.get(other).mapped_bytes() == 2 * g);
    table.unmap_device(other);

    // A trim releases the granules at rest too, unmapped; the slots map new ones afterwards.
    table.rest_device(kv);
    EXPECT(dev_pool.lent_bytes() == 0 && dev_pool.free_bytes() == 5 * g);
    VmmStats trimmed;
    dev_pool.trim(0, &trimmed);
    EXPECT(trimmed.unmap_granules == 2 && trimmed.release_calls == 5 && dev_pool.created_bytes() == 0);
    VmmStats fresh;
    table.acquire_device_range(kv, 0, 2 * g, &fresh);
    EXPECT(fresh.map_granules == 2 && fresh.create_calls == 2);

    // A range grown while granules rest in it: they are unmapped before the old range is freed.
    table.rest_device(kv);
    table.grow_device_va(kv, 16 * g);
    EXPECT(table.get(kv).va_bytes == 16 * g && dev_pool.free_bytes() == 2 * g);
    VmmStats grown;
    table.acquire_device_range(kv, 0, 2 * g, &grown);
    EXPECT(grown.map_granules == 2 && grown.create_calls == 0 && grown.unmap_granules == 0);
    table.rest_device(kv);  // left at rest: the table's end unmaps them
  }
  EXPECT(dev_pool.lent_bytes() == 0 && dev_pool.free_bytes() == 2 * g);
  VmmStats end;
  dev_pool.trim(0, &end);
  EXPECT(end.unmap_granules == 0 && end.release_calls == 2 && dev_pool.created_bytes() == 0);
}

// A repeated early reader, a later reader and a direct host read compete for one granule.
void test_pressure_reclaims_farthest_read() {
  PagedRuntime rt(-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.host_pool().granule();
  flyx::plan::FlatResourcePlan flat;
  for (int i = 0; i < 3; ++i) {
    hand_add_object(flat, "weight", int(flyx::interfaces::ObjectKind::dense_weights), 501 + i, g);
    flat.objects.back().host_tier = FLYX_RES_HOST_PINNED;
  }
  flat.objects[2].keep = FLYX_RES_KEEP_HOST_READ;
  const auto early = hand_piece(0, g, 0, 0), late = hand_piece(1, g, 0, g);
  flat.pull_before_first.push_back(early);
  hand_step(flat, {}, {}, {}, {early});
  hand_step(flat, {late}, {}, {}, {});
  hand_step(flat, {early}, {}, {}, {late});
  hand_step(flat, {}, {}, {}, {early});
  hand_finish(flat, /*pull_ahead=*/1, /*max_workspace=*/0, /*stream_arena_bytes=*/2 * g);
  publish_flat(rt, flat);
  std::vector<int> tids;
  for (int i = 0; i < 3; ++i) {
    const int tid = rt.find_object_by_key(501 + i);
    tids.push_back(tid);
    rt.objects().ensure_host_backing_range(tid, 0, g, HostTier::pinned);
    std::memset(rt.objects().get(tid).host_ptr(), 0x31 + i, g);
    rt.objects().add_host_valid_range(tid, 0, g);
  }
  const size_t initial = rt.host_pool().lent_bytes();
  rt.reclaim_emergency_pinned_memory(g);
  EXPECT(rt.host_pool().created_bytes() + g <= initial);
  EXPECT(rt.objects().get(tids[0]).host_tier == HostTier::pinned);
  EXPECT(rt.objects().get(tids[1]).host_tier == HostTier::pageable);
  EXPECT(rt.objects().get(tids[2]).host_tier == HostTier::pinned);
  const auto* data = rt.objects().get(tids[1]).host_ptr();
  EXPECT(std::all_of(data, data + g, [](uint8_t b) { return b == 0x32; }));
  rt.reclaim_emergency_pinned_memory(3 * g);
  EXPECT(rt.objects().get(tids[2]).host_tier == HostTier::pinned);
}

// Case N-6: a plan whose simulated device peak exceeds its budget or the live ceiling is refused at load, naming the
// peak and the shortfall.
void test_refuses_plan_over_device_budget() {
  {
    PagedRuntime rt(-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    const size_t g = rt.device_pool().granule();
    rt.device_pool().prewarm(2 * g);
    flyx::plan::FlatResourcePlan flat;
    hand_add_object(flat, "dense4", 0, 201, 4 * g);
    flat.pull_before_first.push_back(hand_piece(0, 4 * g, 0, 0));
    hand_step(flat, {}, {}, {}, {}, 2 * g, 4 * g);
    hand_finish(flat, 1, 2 * g, 6 * g);
    // Either the plan or the live ceiling can independently veto publication.
    flat.mutable_c_pass()->device_budget_bytes = 5 * g;
    EXPECT(throws_type<OutOfDeviceMemory>([&] { publish_flat(rt, flat); }));
    EXPECT(!rt.has_plan() && rt.device_pool().created_bytes() == 0);
    flat.mutable_c_pass()->device_budget_bytes = 6 * g;
    EXPECT(throws_type<OutOfDeviceMemory>([&] { publish_flat(rt, flat, false, 5 * g); }));
    EXPECT(!rt.has_plan() && rt.device_pool().created_bytes() == 0);
    publish_flat(rt, flat, false, 6 * g);
    EXPECT(rt.has_plan() && rt.device_pool().created_bytes() <= 6 * g);
  }
  {
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    const size_t g = rt.device_pool().granule();
    rt.device_pool().prewarm(2 * g);
    EXPECT(rt.device_pool().free_bytes() >= 2 * g);
    flyx::plan::FlatResourcePlan flat;
    hand_add_object(flat, "dense4", /*kind=*/0, /*key=*/201, 4 * g);
    flat.pull_before_first.push_back(hand_piece(0, 4 * g, 0, /*arena_offset=*/0));
    hand_step(flat, {}, {}, {}, {}, /*workspace=*/2 * g, /*workspace_arena_offset=*/4 * g);  // the peak: 6g
    hand_finish(flat, 1, /*max_workspace=*/2 * g, /*stream_arena_bytes=*/6 * g);
    flat.mutable_c_pass()->device_budget_bytes = 4 * g;

    std::string msg;
    bool caught = false;
    try {
      publish_flat(rt, flat);
    } catch (const OutOfDeviceMemory& e) {
      caught = true;
      msg = e.what();
    }
    EXPECT(caught);
    EXPECT(msg.find("exceeds device pool cap") != std::string::npos);
    EXPECT(msg.find(std::to_string(6 * g)) != std::string::npos);         // the peak
    EXPECT(msg.find("by " + std::to_string(2 * g)) != std::string::npos);  // the shortfall
    EXPECT(!rt.has_plan());                                                // refused, not half-loaded
    EXPECT(rt.device_pool().free_bytes() == 0);  // pressure refusal returns warm granules
  }
}

// A decode publish leaves the idle device pages its plan does not hold for the buffers its bind takes from the pool
// next (the dense ring and the pageable expert stage), and gives back only what they leave past the plan's need.
void test_decode_publish_trims_device_pool_after_its_bind() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();
  flyx::plan::FlatResourcePlan flat;
  hand_add_object(flat, "resident dense", /*kind=*/0, /*key=*/701, 2 * g, /*resident=*/1);
  hand_step(flat, {}, {}, {}, {});
  hand_finish(flat, /*pull_ahead=*/1, /*max_workspace=*/0, /*stream_arena_bytes=*/0, /*phase=*/1);
  rt.device_pool().prewarm(5 * g);  // what a prompt's arena and the last stage left idle
  rt.reset_load_vmm_stats();
  publish_flat(rt, flat);
  EXPECT(rt.device_pool().lent_bytes() == 2 * g);
  EXPECT(rt.load_vmm_stats().release_calls == 0 && rt.device_pool().free_bytes() == 3 * g);

  // The stage takes two of them and makes none; the trim after the bind gives back the third.
  VmmStats st;
  std::vector<uint64_t> stage;
  rt.device_pool().acquire_granules(2, &stage, &st);
  EXPECT(st.create_calls == 0);
  rt.trim_device_pool_after_decode_bind();
  EXPECT(rt.load_vmm_stats().release_calls == 1 && rt.device_pool().free_bytes() == 0 &&
         rt.device_pool().created_bytes() == 4 * g);
  rt.device_pool().give_back(stage);
  rt.trim_device_pool_after_decode_bind();  // once a publish: the stage given back stays for the next publish
  EXPECT(rt.load_vmm_stats().release_calls == 1 && rt.device_pool().free_bytes() == 2 * g);

  // The next publish drops a trim its decode bind never ran.
  publish_flat(rt, flat);
  EXPECT(rt.device_pool().free_bytes() == 2 * g);
  rt.clear();
  const size_t idle = rt.device_pool().free_bytes();
  rt.trim_device_pool_after_decode_bind();
  EXPECT(rt.device_pool().free_bytes() == idle);
}

// Event ring: with pull_ahead k, step i's pull_for_next targets step i+k and each piece waits on its issuing
// step's slot. Exercised for k = 1, 2, 3 with no per-step host synchronisation.
void test_pull_ahead_ring() {
  constexpr int kSteps = 6;
  for (int k : {1, 2, 3}) {
    {
      PagePool dev_pool(/*host=*/false);
      PagePool host_pool(/*host=*/true);
      const size_t g = dev_pool.granule();
      const size_t bytes = g;
      const size_t count = bytes / sizeof(uint32_t);
      ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
      // Ring of (k + 1) slots in the streaming arena so pull_ahead=k never collides with live steps.
      const size_t ring_slots = size_t(k) + 1;
      table.arena().ensure((ring_slots + 1) * bytes);  // the workspace after them
      std::vector<int> w_ids(kSteps, -1);
      for (int i = 0; i < kSteps; ++i) {
        ObjectDesc d;
        d.name = "ring_w" + std::to_string(i);
        d.kind = ObjectClass::dense_weights;
        d.va_bytes = bytes;
        d.logical_bytes = bytes;
        w_ids[size_t(i)] = table.add_object(d);
        table.ensure_host_backing(w_ids[size_t(i)], bytes, HostTier::pinned);
        auto* hw = reinterpret_cast<uint32_t*>(table.get(w_ids[size_t(i)]).host_ptr());
        for (size_t j = 0; j < count; ++j) hw[j] = uint32_t((i + 1) * 10000) + uint32_t(j);
        table.add_host_valid_range(w_ids[size_t(i)], 0, bytes);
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
        e.workspace_arena_offset = ring_slots * bytes;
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
      EXPECT(exec.stats().vmm.unmap_calls == 0);
      EXPECT(table.arena().live_bytes() == 0 && dev_pool.lent_bytes() == (ring_slots + 1) * bytes);
    }
  }
}

// Case M-2: finish_pass refuses loudly (naming object, range, step) when a pass acquired ranges its steps never
// released, retiring them first; partial-overlap releases split tracked entries exactly, and abort stays quiet.
void test_finish_pass_refuses_unreleased_acquisitions() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);

  ObjectDesc d;
  d.name = "leftover_obj";
  d.kind = ObjectClass::dense_weights;
  d.va_bytes = 2 * g;
  d.logical_bytes = 2 * g;
  const int obj = table.add_object(d);
  table.ensure_host_backing(obj, 2 * g, HostTier::pinned);
  std::memset(table.get(obj).host_ptr(), 0x5A, 2 * g);
  table.add_host_valid_range(obj, 0, 2 * g);

  ObjectDesc d2;
  d2.name = "overlap_obj";
  d2.va_bytes = 6 * g;
  d2.logical_bytes = 6 * g;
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
    table.arena().ensure(2 * g);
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
    EXPECT(table.arena().live_bytes() == 0);  // and the leftover was unbound, not leaked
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
    EXPECT(table.get(obj2).mapped_bytes() == 0);  // exact-match tracking used to strand the tail here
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
    EXPECT(table.get(obj2).mapped_bytes() == 0 && dev_pool.lent_bytes() == 2 * g);
  }
}

// Case M-5: a pull clears dirtiness when the copy completes (deferred per ring slot), not when it is enqueued.
void test_pull_clears_dirty_on_completion() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.arena().ensure(2 * g);

  ObjectDesc d;
  d.name = "pull_clean_obj";
  d.kind = ObjectClass::kv_exact;
  d.va_bytes = 2 * g;
  d.logical_bytes = 2 * g;
  d.persistent = true;
  const int obj = table.add_object(d);
  table.ensure_host_backing(obj, 2 * g, HostTier::pinned);
  std::memset(table.get(obj).host_ptr(), 0xC3, 2 * g);
  table.add_host_valid_range(obj, 0, 2 * g);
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
  EXPECT(table.arena().live_bytes() == 0);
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
      publish_flat(rt, flat);
    } catch (const std::invalid_argument& e) {
      caught = true;
      msg = e.what();
    }
    EXPECT(caught);
    EXPECT(msg.find("pull_ahead 3 is outside [1, 2]") != std::string::npos);
    EXPECT(!rt.has_plan());

    auto flat_ok = flat;
    flat_ok.header.pull_ahead = 2;
    publish_flat(rt, flat_ok);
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
  publish_flat(rt, v1);
  const int expert = rt.find_object_by_key(301);
  EXPECT(expert >= 0 && rt.is_resident_object(expert));
  EXPECT(rt.resident_bytes_for_object(expert) == 4 * g);
  EXPECT(rt.resident_device_ptr(expert) == rt.objects().get(expert).fixed_device_ptr());

  uint32_t* host = nullptr;
  CK(cudaHostAlloc(reinterpret_cast<void**>(&host), 4 * g, cudaHostAllocDefault));
  for (size_t i = 0; i < (4 * g) / sizeof(uint32_t); ++i) host[i] = 0xA0000000u + uint32_t(i);
  load_resident(rt, expert, reinterpret_cast<const uint8_t*>(host), 4 * g, nullptr);
  rt.lanes().sync(FenceStream::kH2DCritical);
  EXPECT(read_device_u32(rt.objects().get(expert).fixed_device_ptr()) == 0xA0000000u);
  EXPECT(read_device_u32(rt.objects().get(expert).fixed_device_ptr() + 4 * g - 4) ==
         0xA0000000u + uint32_t((4 * g) / 4 - 1));
  EXPECT(throws_type<std::out_of_range>(
      [&] { (void)rt.resident_load_target(expert, reinterpret_cast<const uint8_t*>(host), 5 * g); }));

  auto v2 = make_flat(6 * g, 1);  // grow: delta granules acquired, overlap untouched
  publish_flat(rt, v2);
  EXPECT(rt.resident_bytes_for_object(expert) == 6 * g);
  EXPECT(rt.objects().get(expert).mapped_bytes() == 6 * g);
  EXPECT(read_device_u32(rt.objects().get(expert).fixed_device_ptr()) == 0xA0000000u);
  EXPECT(read_device_u32(rt.objects().get(expert).fixed_device_ptr() + 4 * g - 4) ==
         0xA0000000u + uint32_t((4 * g) / 4 - 1));

  auto v3 = make_flat(2 * g, 1);  // shrink: tail released, prefix untouched
  publish_flat(rt, v3);
  EXPECT(rt.resident_bytes_for_object(expert) == 2 * g);
  EXPECT(rt.objects().get(expert).mapped_bytes() == 2 * g);
  EXPECT(read_device_u32(rt.objects().get(expert).fixed_device_ptr()) == 0xA0000000u);

  auto v4 = make_flat(2 * g, 0);  // no longer resident: pin retired
  publish_flat(rt, v4);
  EXPECT(!rt.is_resident_object(expert));
  EXPECT(rt.resident_device_ptr(expert) == nullptr);
  EXPECT(rt.objects().get(expert).mapped_bytes() == 0);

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
  publish_flat(rt, flat_a);
  EXPECT(rt.plan_rows() == 111 && resident_pieces(rt) == 0);

  const int expert = rt.find_object_by_key(401);
  rt.objects().map_device(expert, 2 * g);  // whole-prefix mode: the interval pin acquire must refuse

  auto flat_b = flat_a;
  flat_b.objects[0].resident = 1;
  flat_b.resident_slots.push_back(flyx_res_slot{0, 0u, FLYX_RES_FIXED_VA, 4 * g});
  flat_b.rebind_pointers();
  flat_b.header.rows = 222;
  EXPECT(throws_type<std::logic_error>([&] { publish_flat(rt, flat_b); }));
  EXPECT(rt.plan_rows() == 111);                    // old plan still live...
  EXPECT(rt.lists().steps.size() == 1);             // ...with its lists...
  EXPECT(resident_pieces(rt) == 0);                 // ...and no half-taken pin
  EXPECT(rt.objects().get(expert).mapped_bytes() == 2 * g);  // the manual whole-prefix map is untouched

  rt.objects().unmap_device(expert);
  publish_flat(rt, flat_b);
  EXPECT(rt.plan_rows() == 222);
  EXPECT(resident_pieces(rt) == 1);
  EXPECT(rt.objects().get(expert).mapped_bytes() == 4 * g);
}

// Case M-7 for a session's state.  A decode plan keeps two K/V planes and two draft copies resident on their fixed
// VAs; the next plan reads the planes from host memory, lends the draft copies and pins another object.  The switch
// saves the planes to host memory and gives the four objects' pages back, the pool at its cap refuses the pin's pages,
// and the rollback maps the four for the previous plan with whichever pages the pool hands out.  The previous plan
// stays live: the planes' bytes are on those pages, and a draft copy holds its bytes or has a new epoch (its
// sequences rebuild it).  The same plan, published with room for the pin, reads the planes from the host copies.
void test_refused_switch_keeps_session_state() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();
  const size_t plane = 2 * g, words = plane / sizeof(uint32_t);
  // Objects 0 and 1 are the K/V planes, 2 and 3 the draft copies; word w of object i holds seed[i] + w.
  const char* const name[4] = {"K/V visit 0 (L0) K", "K/V visit 0 (L0) V", "K/V visit 0 (L0) draft",
                               "K/V visit 1 (L1) draft"};
  const uint32_t seed[4] = {0x4B000000u, 0x56000000u, 0xD0000000u, 0xD1000000u};

  auto build = [&](bool state_resident) {
    flyx::plan::FlatResourcePlan flat;
    for (int i = 0; i < 4; ++i) {
      const bool draft = i >= 2;
      const int keep = state_resident ? FLYX_RES_KEEP_RESIDENT : draft ? FLYX_RES_KEEP_LENT : FLYX_RES_KEEP_HOST_READ;
      hand_add_object(flat, name[i], draft ? FLYX_RES_OBJ_KV_DRAFT : FLYX_RES_OBJ_KV_EXACT, /*key=*/uint64_t(971 + i),
                      plane, state_resident ? 1 : 0, /*persistent=*/1, /*max_bytes=*/0, keep);
      if (!state_resident && !draft) flat.objects[i].host_tier = uint8_t(FLYX_RES_HOST_PINNED);
    }
    if (!state_resident) {
      // A K/V object of 16 granules.  No visit owns it (hand_add_object's objects are a layer's), so the decode fit
      // check does not count its pages: the pool refuses them inside the switch.
      hand_add_object(flat, "K/V pin", FLYX_RES_OBJ_KV_EXACT, /*key=*/975, 16 * g, /*resident=*/1, /*persistent=*/1);
    }
    hand_step(flat, {}, {}, {}, {});
    hand_finish(flat, /*pull_ahead=*/1, /*max_workspace=*/0, /*stream_arena_bytes=*/0, /*phase=*/1u);
    return flat;
  };
  const auto plan_resident = build(true), plan_host_read = build(false);

  publish_flat(rt, plan_resident);
  int id[4];
  uint64_t epoch[4];
  for (int i = 0; i < 4; ++i) {
    id[i] = rt.find_object_by_key(uint64_t(971 + i));
    EXPECT(id[i] >= 0);
    if (id[i] < 0) return;
    epoch[i] = rt.kv_draft_epoch(id[i]);
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(rt.objects().get(id[i]).fixed_device_ptr()), words, seed[i],
                       nullptr));
  }
  CK(cudaDeviceSynchronize());

  std::vector<uint32_t> got(words);
  auto is_object = [&](int i) {
    for (size_t w = 0; w < words; ++w) {
      if (got[w] != seed[i] + uint32_t(w)) return false;
    }
    return true;
  };
  auto on_device = [&](int i) {
    CK(cudaMemcpy(got.data(), rt.objects().get(id[i]).fixed_device_ptr(), plane, cudaMemcpyDeviceToHost));
    return is_object(i);
  };
  auto in_host_copy = [&](int i) {
    const ObjectRecord& rec = rt.objects().get(id[i]);
    if (!rec.host_ptr() || !rec.host_range_valid(0, plane)) return false;
    std::memcpy(got.data(), rec.host_ptr(), plane);
    return is_object(i);
  };
  for (int i = 0; i < 4; ++i) EXPECT(on_device(i));

  // The pool holds the four objects' pages and no idle one: the pin's are refused once theirs are given back.
  rt.device_pool().trim(0);
  rt.device_pool().set_cap_bytes(rt.device_pool().created_bytes());
  std::string refusal;
  try {
    publish_flat(rt, plan_host_read, /*preserve_resident_kv=*/true);
  } catch (const OutOfDeviceMemory& e) {
    refusal = e.what();
  }
  EXPECT(refusal.find("paged pool cap reached") != std::string::npos);  // the pool's refusal, inside the switch
  for (int i = 0; i < 4; ++i) {
    EXPECT(rt.is_resident_object(id[i]) && !rt.is_host_read_object(id[i]));  // the previous plan is live
    EXPECT(rt.objects().get(id[i]).device_range_mapped(0, plane));
  }
  for (int i = 0; i < 2; ++i) {
    EXPECT(on_device(i));
    EXPECT(!rt.objects().get(id[i]).has_host_copy());  // the device holds them: no host bytes to replay over later rows
  }
  for (int i = 2; i < 4; ++i) EXPECT(on_device(i) || rt.kv_draft_epoch(id[i]) != epoch[i]);

  // With room for the pin the switch goes through, and the planes are read from the host copies it saves.
  rt.device_pool().set_cap_bytes(std::numeric_limits<size_t>::max());
  publish_flat(rt, plan_host_read, /*preserve_resident_kv=*/true);
  for (int i = 0; i < 2; ++i) {
    EXPECT(rt.is_host_read_object(id[i]) && !rt.is_resident_object(id[i]));
    EXPECT(in_host_copy(i));
  }
  rt.clear();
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
    publish_flat(rt, flat);
    EXPECT(resident_pieces(rt) == 0);  // class not migrated: nothing pinned, nothing simulated
    EXPECT(rt.objects().total_mapped_device_bytes() == 0);
  }
  {
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    const size_t g = rt.device_pool().granule();
    flyx::plan::FlatResourcePlan flat;
    hand_add_object(flat, "experts", /*kind=*/1, /*key=*/602, 2 * g, /*resident=*/1);
    hand_step(flat, {}, {}, {}, {});
    hand_finish(flat, 1);
    publish_flat(rt, flat);
    EXPECT(resident_pieces(rt) == 1 && rt.objects().total_mapped_device_bytes() == 2 * g);

    auto dropped = flat;
    dropped.objects[0].resident = 0;
    dropped.objects[0].keep = FLYX_RES_KEEP_STREAMED;
    dropped.resident_slots.clear();
    dropped.rebind_pointers();
    rt.set_active_classes_mask(0);
    publish_flat(rt, dropped);
    EXPECT(resident_pieces(rt) == 1);  // inactive class: pin carried, not retired under it
    EXPECT(rt.objects().total_mapped_device_bytes() == 2 * g);

    rt.set_active_classes_mask(kAllObjectClasses);
    publish_flat(rt, dropped);
    EXPECT(resident_pieces(rt) == 0);
    EXPECT(rt.objects().total_mapped_device_bytes() == 0);
  }
}

// Pageable tier (executor): pulls of pageable objects wait for their pinned-ring stage (one CPU copy thread),
// H2D from the slot into the streaming arena, and slots recycle across pulls with zero VMM calls.
void test_pageable_stage_pull() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  const size_t bytes = 2 * g;
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.arena().ensure(2 * bytes);

  auto make_pageable = [&](const char* name, uint32_t seed) {
    ObjectDesc d;
    d.name = name;
    d.kind = ObjectClass::dense_weights;
    d.va_bytes = bytes;
    d.logical_bytes = bytes;
    d.planned_host_tier = HostTier::pageable;
    const int id = table.add_object(d);
    table.ensure_host_backing(id, bytes, HostTier::pageable);
    auto* buf = reinterpret_cast<uint32_t*>(table.get(id).host_ptr());
    EXPECT(buf != nullptr);
    for (size_t i = 0; i < bytes / sizeof(uint32_t); ++i) buf[i] = seed + uint32_t(i);
    table.add_host_valid_range(id, 0, bytes);
    return id;
  };
  const int a = make_pageable("pageable_a", 0xA1000000u);
  const int b = make_pageable("pageable_b", 0xB2000000u);

  StepLists lists;
  lists.pull_ahead = 1;
  lists.stage_ring_bytes = 2 * bytes;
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
  EXPECT(read_device_u32(table.current_device_ptr(a), compute) == 0xA1000000u);
  EXPECT(read_device_u32(table.current_device_ptr(a) + bytes - 4, compute) == 0xA1000000u + uint32_t(bytes / 4 - 1));
  exec.end_step(0);
  exec.begin_step(1);
  EXPECT(read_device_u32(table.current_device_ptr(b), compute) == 0xB2000000u);
  EXPECT(read_device_u32(table.current_device_ptr(b) + bytes - 4, compute) == 0xB2000000u + uint32_t(bytes / 4 - 1));
  exec.end_step(1);
  exec.begin_step(2);
  EXPECT(read_device_u32(table.current_device_ptr(a), compute) == 0xA1000000u);
  exec.end_step(2);
  exec.finish_pass();
  EXPECT(exec.stats().stage_ops == 3);
  EXPECT(exec.stats().stage_bytes == 3 * bytes);
  EXPECT(exec.stats().vmm.map_calls == 0 && exec.stats().vmm.unmap_calls == 0 && exec.stats().vmm.access_calls == 0);
  EXPECT(table.arena().live_bytes() == 0 && dev_pool.lent_bytes() == 2 * bytes);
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
  place_flat(rt, flat);
  rt.enter_prefill(*flat.c_pass());

  for (int i = 0; i < int(m.objects.size()); ++i) {
    const int tid = rt.find_object_by_key(m.objects[size_t(i)].key);
    EXPECT(tid >= 0);
    EXPECT(rt.objects().get(tid).is_host_pageable() == true);
    rt.objects().ensure_host_backing(tid, piece_bytes, HostTier::pageable);
    uint8_t* buf = rt.objects().get(tid).host_ptr();
    EXPECT(buf != nullptr);
    const uint32_t tag = 0x55000000u + uint32_t(i) * 16u;
    for (size_t off = 0; off < piece_bytes; off += 4) {
      const uint32_t val = tag + uint32_t(off / 4);
      std::memcpy(buf + off, &val, 4);
    }
    rt.objects().add_host_valid_range(tid, 0, piece_bytes);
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
      EXPECT(read_device_u32(dptr, compute) == want);
      EXPECT(read_device_u32(dptr + piece_bytes - 4, compute) == want + uint32_t(piece_bytes / 4 - 1));
    }
    rt.executor().end_step(size_t(l));
  }
  rt.executor().finish_pass();
  EXPECT(rt.lists().stage_ring_bytes == 12 * piece_bytes);  // S4: 3 batches * 4 pieces * 4 KiB
  // Contiguous HostSpanPool pageable pieces coalesce per batch in coalesce_stage_run (3 batches: before_first, L3, L4).
  EXPECT(rt.executor().stats().stage_ops >= 3 && rt.executor().stats().stage_ops < 20);
  EXPECT(rt.executor().stats().stage_bytes == 20 * piece_bytes);

  // Verify load_plan rejects FLYX_RES_KEEP_HOST_READ with host_tier=FLYX_RES_HOST_PAGEABLE on non-expert objects.
  bool threw_host_read_pageable = false;
  try {
    flat.objects[0].keep = FLYX_RES_KEEP_HOST_READ;
    flat.objects[0].host_tier = FLYX_RES_HOST_PAGEABLE;
    flat.is_decode = true;
    rt.enter_decode(*flat.c_pass());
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
    flat.mutable_c_pass()->stage_before_first = nullptr;
    flat.mutable_c_pass()->n_stage_before_first = 0;
    publish_flat(rt, flat);
    const int tid = rt.find_object_by_key(m.objects[0].key);
    rt.objects().ensure_host_backing(tid, piece_bytes, HostTier::pageable);
    std::memset(rt.objects().get(tid).host_ptr(), 0x3A, piece_bytes);
    rt.objects().add_host_valid_range(tid, 0, piece_bytes);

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
    flat.mutable_c_pass()->stage_before_first = flat.stage_before_first.data();
    flat.mutable_c_pass()->n_stage_before_first = uint32_t(flat.stage_before_first.size());
    // A stage must be priced even when deliberately injecting an orphan.
    bool rejected = false;
    try {
      publish_flat(rt, flat);
    } catch (const std::invalid_argument& e) {
      rejected = std::string(e.what()).find("staging ring capacity") != std::string::npos;
    }
    EXPECT(rejected);
    flat.mutable_c_pass()->stage_ring_bytes = 2 * piece_bytes;
    publish_flat(rt, flat);

    const int tid = rt.find_object_by_key(m.objects[0].key);
    rt.objects().ensure_host_backing(tid, piece_bytes, HostTier::pinned);
    std::memset(rt.objects().get(tid).host_ptr(), 0x4B, piece_bytes);
    rt.objects().add_host_valid_range(tid, 0, piece_bytes);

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
  }
  {
    // S3: contiguous spans packed inside ObjectTable's pinned HostSpanPool share host_alloc_base() and coalesce into
    // 1 H2D op, whereas non-adjacent spans do not coalesce even with the same copy_group=0.
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/true);
    const size_t half = 4096;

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
    publish_flat(rt, flat);
    const int t0 = rt.find_object_by_key(m.objects[0].key);
    const int t1 = rt.find_object_by_key(m.objects[1].key);

    // Case 1: contiguous batch-packed spans in pinned HostSpanPool -> coalesced into 1 H2D op.
    rt.objects().ensure_host_backing_batch({{t0, half}, {t1, half}}, HostTier::pinned);
    std::memset(rt.objects().get(t0).host_ptr(), 0x11, half);
    std::memset(rt.objects().get(t1).host_ptr(), 0x22, half);
    rt.objects().add_host_valid_range(t0, 0, half);
    rt.objects().add_host_valid_range(t1, 0, half);
    CudaStream compute;
    compute.create();
    rt.executor().reset_stats();
    rt.executor().start_pass(rt.lists(), compute);
    rt.executor().begin_step(0);
    rt.executor().end_step(0);
    rt.executor().finish_pass();
    EXPECT(rt.executor().stats().pull_ops == 1 && rt.executor().stats().pull_pieces == 2);

    // Case 2: non-contiguous spans separated by a spacer -> never coalesced (even with same copy_group=0).
    rt.objects().release_host_backing(t1);
    ObjectDesc spacer_desc;
    spacer_desc.name = "s3_spacer";
    spacer_desc.kind = ObjectClass::dense_weights;
    spacer_desc.va_bytes = half;
    spacer_desc.logical_bytes = half;
    const int spacer = rt.objects().add_object(spacer_desc);
    rt.objects().ensure_host_backing(spacer, half, HostTier::pinned);
    rt.objects().ensure_host_backing(t1, half, HostTier::pinned);
    std::memset(rt.objects().get(t1).host_ptr(), 0x22, half);
    rt.objects().add_host_valid_range(t1, 0, half);
    rt.executor().reset_stats();
    rt.executor().start_pass(rt.lists(), compute);
    rt.executor().begin_step(0);
    rt.executor().end_step(0);
    rt.executor().finish_pass();
    EXPECT(rt.executor().stats().pull_ops == 2 && rt.executor().stats().pull_pieces == 2);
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
    publish_flat(rt, flat);
    EXPECT(rt.lists().stage_ring_bytes == wr.stage_ring_bytes);

    size_t total_staged = 0;
    for (size_t i = 0; i < m.objects.size(); ++i) {
      const int tid = rt.find_object_by_key(m.objects[i].key);
      rt.objects().ensure_host_backing(tid, obj_sizes[i], HostTier::pageable);
      uint8_t* buf = rt.objects().get(tid).host_ptr();
      EXPECT(buf != nullptr);
      const uint32_t tag = 0x77000000u + uint32_t(i) * 1024u;
      for (size_t off = 0; off < obj_sizes[i]; off += 4) {
        const uint32_t v = tag + uint32_t(off / 4);
        std::memcpy(buf + off, &v, 4);
      }
      rt.objects().add_host_valid_range(tid, 0, obj_sizes[i]);
      total_staged += obj_sizes[i];
    }

    CudaStream compute;
    compute.create();
    rt.executor().reset_stats();
    rt.executor().start_pass(rt.lists(), compute);
    // The walk's capacity must reach both the bound lists and the actual
    // allocated StepExecutor::stage_ring_bytes() byte for byte.
    EXPECT(rt.lists().stage_ring_bytes == wr.stage_ring_bytes);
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
  }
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
  table.arena().ensure(arena_bytes);

  // Create 2*kPiecesPerStep distinct pageable objects (group A used at steps 0 & 2, group B at step 1).
  std::vector<int> ids;
  std::vector<uint32_t> seeds;
  for (int i = 0; i < 2 * kPiecesPerStep; ++i) {
    ObjectDesc d;
    d.name = "mp_" + std::to_string(i);
    d.kind = ObjectClass::expert_group;
    d.va_bytes = piece_bytes;
    d.logical_bytes = piece_bytes;
    d.planned_host_tier = HostTier::pageable;
    const int id = table.add_object(d);
    table.ensure_host_backing(id, piece_bytes, HostTier::pageable);
    auto* buf = reinterpret_cast<uint32_t*>(table.get(id).host_ptr());
    EXPECT(buf != nullptr);
    const uint32_t seed = 0x51000000u + (uint32_t(i) << 16);
    for (size_t w = 0; w < piece_bytes / sizeof(uint32_t); ++w) buf[w] = seed + uint32_t(w);
    table.add_host_valid_range(id, 0, piece_bytes);
    ids.push_back(id);
    seeds.push_back(seed);
  }

  StepLists lists;
  lists.pull_ahead = 1;
  lists.stage_ahead = 2;
  lists.stage_ring_bytes = 2 * step_bytes;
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
      EXPECT(read_device_u32(ptr, compute) == seeds[idx]);
      EXPECT(read_device_u32(ptr + piece_bytes - 4, compute) == seeds[idx] + uint32_t(piece_bytes / 4 - 1));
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
  // Contiguous HostSpanPool pageable pieces coalesce across runs (2 batches: before_first and step 0).
  EXPECT(exec.stats().stage_ops >= 2 && exec.stats().stage_ops < size_t(kSteps * kPiecesPerStep));
  EXPECT(exec.stats().stage_bytes == size_t(kSteps) * step_bytes);
  // Consecutive pieces in the circular staging buffer coalesce into 1-2 H2D copies per step (at most 1 wrap).
  EXPECT(exec.stats().pull_ops <= size_t(kSteps * 2));
  EXPECT(exec.stats().vmm.map_calls == 0 && exec.stats().vmm.unmap_calls == 0 && exec.stats().vmm.access_calls == 0);
  EXPECT(table.arena().live_bytes() == 0);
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
  publish_flat(rt, flat1);
  EXPECT(rt.stream_arena_mapped_bytes() == 2 * g);
  EXPECT(rt.load_vmm_stats().map_granules == 2 && rt.load_vmm_stats().unmap_granules == 0);

  const int tid0 = rt.find_object_by_key(flat1.objects[0].key);
  const int tid1 = rt.find_object_by_key(flat1.objects[1].key);
  rt.objects().ensure_host_backing(tid0, 2 * g, HostTier::pinned);
  rt.objects().ensure_host_backing(tid1, 2 * g, HostTier::pinned);
  auto* h0 = reinterpret_cast<uint32_t*>(rt.objects().get(tid0).host_ptr());
  auto* h1 = reinterpret_cast<uint32_t*>(rt.objects().get(tid1).host_ptr());
  for (size_t i = 0; i < (2 * g) / 4; ++i) {
    h0[i] = 0x11000000u + uint32_t(i);
    h1[i] = 0x22000000u + uint32_t(i);
  }
  rt.objects().add_host_valid_range(tid0, 0, 2 * g);
  rt.objects().add_host_valid_range(tid1, 0, 2 * g);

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
  publish_flat(rt, flat1);
  EXPECT(rt.load_vmm_stats().map_calls == 0 && rt.load_vmm_stats().unmap_calls == 0);

  // Publishing a larger plan (2 x 2g -> 4g arena) grows the streaming arena at publish.
  auto flat2 = build_plan(2 * g);
  rt.reset_load_vmm_stats();
  publish_flat(rt, flat2);
  EXPECT(rt.stream_arena_mapped_bytes() == 4 * g);
  EXPECT(rt.load_vmm_stats().map_granules >= 2);

  // Publishing a smaller plan afterwards keeps the 4g arena mapped (0 VMM calls, never shrinks).
  rt.reset_load_vmm_stats();
  publish_flat(rt, flat1);
  EXPECT(rt.stream_arena_mapped_bytes() == 4 * g);
  EXPECT(rt.load_vmm_stats().map_calls == 0 && rt.load_vmm_stats().unmap_calls == 0);
}

// Streaming arena Case A2: 4 adjacent experts backed by ObjectTable's packed pinned HostSpanPool coalesce
// into 1 cudaMemcpyAsync (pull_ops==1); non-contiguous spans fall back cleanly per span (pull_ops==4).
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
  publish_flat(rt, flat);

  // Part 1: Batch-packed spans in ObjectTable's pinned HostSpanPool sit strictly back-to-back in one VMM reservation.
  std::vector<std::pair<int, size_t>> batch;
  int tids[4] = {};
  for (int e = 0; e < 4; ++e) {
    tids[e] = rt.find_object_by_key(flat.objects[size_t(e)].key);
    batch.emplace_back(tids[e], exp_bytes);
  }
  rt.objects().ensure_host_backing_batch(batch, HostTier::pinned);
  for (int e = 0; e < 4; ++e) {
    auto* dst = reinterpret_cast<uint32_t*>(rt.objects().get(tids[e]).host_ptr());
    for (size_t i = 0; i < exp_bytes / 4; ++i) dst[i] = uint32_t(0xE0000000u + (e << 20)) + uint32_t(i);
    rt.objects().add_host_valid_range(tids[e], 0, exp_bytes);
  }

  CudaStream compute;
  compute.create();
  rt.executor().reset_stats();
  rt.executor().start_pass(rt.lists(), compute);
  rt.executor().begin_step(0);
  // All 4 adjacent experts sit strictly back-to-back in both HostSpanPool and the arena -> ONE H2D copy!
  const uint8_t* base0 = rt.objects().current_device_ptr(tids[0]);
  for (int e = 0; e < 4; ++e) {
    const uint8_t* ptr = rt.objects().current_device_ptr(tids[e]);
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

  // Part 2: Non-contiguous spans separated by spacers -> executor splits into 4 exact copies without overrunning.
  for (int e = 0; e < 4; ++e) rt.objects().release_host_backing(tids[e]);
  for (int e = 0; e < 4; ++e) {
    ObjectDesc sp;
    sp.name = "a2_spacer_" + std::to_string(e);
    sp.kind = ObjectClass::dense_weights;
    sp.va_bytes = 4096;
    sp.logical_bytes = 4096;
    const int sp_id = rt.objects().add_object(sp);
    rt.objects().ensure_host_backing(sp_id, 4096, HostTier::pinned);
    rt.objects().ensure_host_backing(tids[e], exp_bytes, HostTier::pinned);
    auto* dst = reinterpret_cast<uint32_t*>(rt.objects().get(tids[e]).host_ptr());
    for (size_t i = 0; i < exp_bytes / 4; ++i) dst[i] = uint32_t(0xD0000000u + (e << 20)) + uint32_t(i);
    rt.objects().add_host_valid_range(tids[e], 0, exp_bytes);
  }
  rt.executor().reset_stats();
  rt.executor().start_pass(rt.lists(), compute);
  rt.executor().begin_step(0);
  for (int e = 0; e < 4; ++e) {
    uint32_t first_word = 0;
    CK(cudaMemcpyAsync(&first_word, rt.objects().current_device_ptr(tids[e]), 4, cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
    EXPECT(first_word == uint32_t(0xD0000000u + (e << 20)));
  }
  rt.executor().end_step(0);
  rt.executor().finish_pass();
  EXPECT(rt.executor().stats().pull_ops == 4);
  EXPECT(rt.executor().stats().pull_pieces == 4);
  EXPECT(rt.executor().stats().h2d_bytes == 4 * exp_bytes);
}

// Streaming arena Case A3: async D2H write-back + immediate arena-offset reuse hazard guard, plus re-pull at a
// different arena offset on a later step (verifying current_device_ptr tracks the new offset).
void test_stream_arena_looped_offset_reuse_and_wb_hazard() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  const size_t bytes = 2 * g;
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.arena().ensure(4 * g);  // slot A = [0, 2g), slot B = [2g, 4g)

  ObjectDesc dk;
  dk.name = "kv_loop";
  dk.kind = ObjectClass::kv_exact;
  dk.va_bytes = bytes;
  dk.logical_bytes = bytes;
  dk.persistent = true;
  const int kv = table.add_object(dk);

  ObjectDesc ds;
  ds.name = "scratch_reuser";
  ds.kind = ObjectClass::row_result;
  ds.va_bytes = bytes;
  ds.logical_bytes = bytes;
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
  EXPECT(table.current_device_ptr(kv) == table.arena().ptr());
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(kv)), bytes / 4, 0xAA000000u, compute));
  exec.end_step(0);

  exec.begin_step(1);
  EXPECT(table.current_device_ptr(reuser) == table.arena().ptr());
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(reuser)), bytes / 4, 0xFF000000u, compute));
  exec.end_step(1);

  exec.begin_step(2);
  const uint8_t* kv_new_ptr = table.current_device_ptr(kv);
  EXPECT(kv_new_ptr == table.arena().ptr() + 2 * g);
  uint32_t head = 0, tail = 0;
  CK(cudaMemcpyAsync(&head, kv_new_ptr, 4, cudaMemcpyDeviceToHost, compute));
  CK(cudaMemcpyAsync(&tail, kv_new_ptr + bytes - 4, 4, cudaMemcpyDeviceToHost, compute));
  CK(cudaStreamSynchronize(compute));
  EXPECT(head == 0xAA000000u);
  EXPECT(tail == 0xAA000000u + uint32_t(bytes / 4 - 1));
  exec.end_step(2);
  exec.finish_pass();

  EXPECT(exec.stats().vmm.map_calls == 0 && exec.stats().vmm.unmap_calls == 0 && exec.stats().vmm.access_calls == 0);
  EXPECT(table.arena().live_bytes() == 0);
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
    publish_flat(rt, bad_dec);
  } catch (const std::invalid_argument& e) {
    caught = true;
    msg = e.what();
  }
  EXPECT(caught);
  EXPECT(msg.find("decode plan") != std::string::npos);
  EXPECT(msg.find("captured CUDA graphs") != std::string::npos);
  EXPECT(!rt.has_plan());

  // Bad decode plan: head_weights marked streamed -> MUST throw std::invalid_argument (the decode dense ring only
  // copies dense_weights, never head_weights).
  {
    flyx::plan::FlatResourcePlan bad_head;
    hand_add_object(bad_head, "decode_streamed_head", FLYX_RES_OBJ_HEAD_WEIGHTS, /*key=*/902, 2 * g, /*resident=*/0,
                    /*persistent=*/0, 2 * g, FLYX_RES_KEEP_STREAMED);
    hand_step(bad_head, {}, {}, {}, {});
    hand_finish(bad_head, 1, 0, 2 * g, /*phase=*/1);
    std::string head_msg;
    bool head_caught = false;
    try {
      publish_flat(rt, bad_head);
    } catch (const std::invalid_argument& e) {
      head_caught = true;
      head_msg = e.what();
    }
    EXPECT(head_caught);
    EXPECT(head_msg.find("decode plan") != std::string::npos);
    EXPECT(head_msg.find("captured CUDA graphs") != std::string::npos);
    EXPECT(!rt.has_plan());
  }

  // Good decode plan: active KV marked resident -> succeeds and pins on fixed VA.
  flyx::plan::FlatResourcePlan ok_dec;
  hand_add_object(ok_dec, "decode_resident_kv", /*kind=*/5, /*key=*/901, 2 * g, /*resident=*/1, /*persistent=*/1,
                  2 * g, FLYX_RES_KEEP_RESIDENT);
  hand_step(ok_dec, {}, {}, {}, {});
  hand_finish(ok_dec, 1, 0, 0, /*phase=*/1);
  publish_flat(rt, ok_dec);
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
  publish_flat(rt, flat_a);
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
  publish_flat(rt, flat_b);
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
  const auto ap_pre = flyx::plan::plan_stream_arena(m, wp_pre, wr_pre);
  flyx::plan::PoolLayoutRequest pf_lreq;
  pf_lreq.objects = {eg0};
  pf_lreq.fixed_va.assign(m.objects.size(), 0);
  pf_lreq.fixed_va[size_t(eg0)] = 1;
  const auto pf_layout = flyx::plan::build_prefill_resident_slots(m, pf_lreq, ap_pre.arena_bytes);
  const auto flat_pre = flyx::plan::flatten_resource_plan(m, wr_pre, req_pre, 0, nullptr, &wp_pre, &ap_pre, &pf_layout);
  publish_flat(rt, flat_pre);
  const size_t arena_pre = rt.stream_arena_mapped_bytes();
  EXPECT(arena_pre > 0);

  for (int i = 0; i < 5; ++i) {
    const int tid = rt.find_object_by_key(flat_pre.objects[size_t(i)].key);
    rt.objects().ensure_host_backing(tid, g, HostTier::pinned);
    auto* hb = reinterpret_cast<uint32_t*>(rt.objects().get(tid).host_ptr());
    for (size_t w = 0; w < g / 4; ++w) hb[w] = uint32_t(0xA0000000u + (i << 20)) + uint32_t(w);
    rt.objects().add_host_valid_range(tid, 0, g);
  }
  const int tid_eg0 = rt.find_object_by_key(flat_pre.objects[size_t(eg0)].key);
  const int tid_eg1 = rt.find_object_by_key(flat_pre.objects[size_t(eg1)].key);
  const int tid_d0 = rt.find_object_by_key(flat_pre.objects[size_t(d0)].key);
  CudaStream compute;
  compute.create();
  load_resident(rt, tid_eg0, rt.objects().get(tid_eg0).host_ptr(), g, compute);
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
  EXPECT(p_eg1 >= rt.objects().arena().ptr() && p_eg1 < rt.objects().arena().ptr() + arena_pre);
  EXPECT(p_d0 >= rt.objects().arena().ptr() && p_d0 < rt.objects().arena().ptr() + arena_pre);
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
  const int tid_head = rt.find_object_by_key(flat_pre.objects[size_t(head)].key);
  const auto* arena = rt.objects().arena().ptr();
  const size_t head_offset = size_t(rt.objects().current_device_ptr(tid_head) - arena);
  rt.executor().end_step(2);
  rt.finish_pass(/*return_to_decode=*/true);
  EXPECT(rt.executor().stats().vmm.map_calls == 0 && rt.executor().stats().vmm.unmap_calls == 0);

  // Transition to decode (phase 1): eg0 stays on its fixed VA (session-resident across both phases), while the 4
  // phase-switching objects bind into the shared pre-mapped phase pool (zero unmap of the streaming arena, and all
  // subsequent prefill <-> decode transitions perform zero VMM calls).
  flyx::plan::WalkPlan wp_dec = flyx::plan::floor_plan(m);
  for (size_t i = 0; i < m.objects.size(); ++i) wp_dec.keep[i] = flyx::plan::Keep::resident;
  wp_dec.ownership.assign(m.objects.size(), flyx::plan::OwnershipPolicy::keep_host_for_streaming);
  const auto wr_dec = flyx::plan::walk(m, wp_dec);
  EXPECT(wr_dec.valid);
  ManifestRequest req_dec;
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = 1;
  flyx::plan::PoolLayoutRequest dec_lreq;
  for (int i = 0; i < int(m.objects.size()); ++i) dec_lreq.objects.push_back(i);
  dec_lreq.fixed_va.assign(m.objects.size(), 0);
  dec_lreq.fixed_va[size_t(eg0)] = 1;
  auto dec_layout = flyx::plan::build_pool_layout(m, dec_lreq);
  // Force a different home for the last weight without moving any boundaries (all slots have the same size).
  for (auto& slot : dec_layout.slots) {
    if (slot.object_id == head && slot.offset == head_offset) {
      auto& other = slot.offset ? dec_layout.slots.front() : dec_layout.slots.back();
      std::swap(slot.object_id, other.object_id);
      break;
    }
  }
  const auto flat_dec = flyx::plan::flatten_resource_plan(m, wr_dec, req_dec, 0, nullptr, &wp_dec, nullptr, &dec_layout);
  publish_flat(rt, flat_dec);
  EXPECT(rt.stream_arena_mapped_bytes() == 4 * g);
  EXPECT(rt.objects().total_mapped_device_bytes() == 5 * g);  // 1g fixed VA (eg0) + 4g shared pool
  EXPECT(rt.resident_device_ptr(tid_eg0) == rt.objects().get(tid_eg0).fixed_device_ptr());
  EXPECT(rt.objects().get(tid_eg1).is_pool_resident());
  EXPECT(rt.objects().get(tid_d0).is_pool_resident());

  EXPECT(rt.last_load_diag().reloc_bytes == g);
  EXPECT(rt.is_pool_contents_valid(tid_head, g));
  std::vector<uint8_t> check(g);
  CK(cudaMemcpy(check.data(), rt.resident_device_ptr(tid_head), g, cudaMemcpyDeviceToHost));
  EXPECT(std::memcmp(check.data(), rt.objects().get(tid_head).host_ptr(), g) == 0);

  // Round-trip decode -> prefill -> decode performs zero VMM calls.
  rt.reset_load_vmm_stats();
  publish_flat(rt, flat_pre);
  publish_flat(rt, flat_dec);
  EXPECT(rt.load_vmm_stats().map_granules == 0 && rt.load_vmm_stats().unmap_granules == 0 &&
         rt.load_vmm_stats().access_granules == 0 && rt.load_vmm_stats().create_calls == 0);

  CK(cudaFreeHost(host_bases));
  CK(cudaFree(dev_bases));
}

// Streaming arena Case A6 (B1): end-to-end PagedPassScope::begin_step -> rebind_step_kv_pointers +
// rebind_step_weight_pointers -> ~PagedPassScope restore across embed, 2 physical layers, 3 visits (including a
// looped physical layer's 2nd visit at a DIFFERENT arena offset), a drafter context that reads the head's weights (its
// norm), and head. Asserts kb.k/v/ks/vs, sc.win (zeroed on allocate), dense/embed/head fixups, the experts' bases, GPU
// dev_bases contents, and pass-exit restore.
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

  // Steps: embed, v0 (phys 0), v1 (phys 1), v2 (phys 0 looped), drafter context, head.
  ResourceStep s_emb, s_v0, s_v1, s_v2, s_ctx, s_head;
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

  s_ctx.kind = StepKind::drafter_context;
  s_ctx.name = "drafter context";
  s_ctx.rows = 8;
  s_ctx.uses = {{head, 0, w_bytes, Access::read, 0, 0, 0, 0}};

  s_head.kind = StepKind::head;
  s_head.name = "head";
  s_head.rows = 8;
  s_head.uses = {{head, 0, w_bytes, Access::read, 0, 0, 0, 0}};

  m.steps = {s_emb, s_v0, s_v1, s_v2, s_ctx, s_head};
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
  const auto ap = flyx::plan::plan_stream_arena(m, wp, wr);
  flyx::plan::PoolLayoutRequest lreq;
  lreq.objects = {eg0_0};
  lreq.fixed_va.assign(m.objects.size(), 0);
  lreq.fixed_va[size_t(eg0_0)] = 1;
  const auto pf_layout = flyx::plan::build_prefill_resident_slots(m, lreq, ap.arena_bytes);
  const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, g, nullptr, &wp, &ap, &pf_layout);
  publish_flat(rt, flat);

  auto tid_of = [&](int oid) { return rt.find_object_by_key(flat.objects[size_t(oid)].key); };
  const int w_objs[] = {emb, d0, eg0_0, eg0_1, d1, eg1_0, eg1_1, head};
  // Pack all 8 weight objects contiguously in ObjectTable's pinned HostSpanPool so coalesced cudaMemcpyAsync
  // across adjacent expert groups stays strictly within one pinned VMM reservation.
  std::vector<std::pair<int, size_t>> w_batch;
  for (int i = 0; i < 8; ++i) w_batch.emplace_back(tid_of(w_objs[i]), w_bytes);
  rt.objects().ensure_host_backing_batch(w_batch, HostTier::pinned);
  for (int i = 0; i < 8; ++i) {
    const int tid = tid_of(w_objs[i]);
    auto* dst = reinterpret_cast<uint32_t*>(rt.objects().get(tid).host_ptr());
    for (size_t k = 0; k < w_bytes / 4; ++k) dst[k] = uint32_t(0xC0000000u + (i << 20)) + uint32_t(k);
    rt.objects().add_host_valid_range(tid, 0, w_bytes);
  }
  CudaStream compute;
  compute.create();
  load_resident(rt, tid_of(eg0_0), rt.objects().get(tid_of(eg0_0)).host_ptr(), w_bytes, compute);
  CK(cudaStreamSynchronize(compute));

  // Build synthetic MoeBlocks on bm.blocks and install PagedWeightsState via production bind_weights machinery.
  bm.blocks.emplace_back(MoeBlock{});  // block 0 -> phys 0
  bm.blocks.emplace_back(MoeBlock{});  // block 1 -> phys 1
  // Block 0 stores its up apart (an up plane in each group's object), block 1 a gate|up matrix: every rebind moves the
  // up with its group's object, and a gate|up layer binds none.
  std::get<MoeBlock>(bm.blocks[0]).separate_gate_up = true;
  // The target's head (block 2) and an MTP layer without hyper-connections that borrows it: its context reads the head's
  // norm, so the context step binds the head (drafter_context_reads_head).
  bm.blocks.emplace_back(HeadBlock{});
  MtpBlock mtp;
  mtp.head = 2;
  bm.blocks.emplace_back(std::move(mtp));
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
  uint8_t* const arena_lo = rt.objects().arena().ptr();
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
    EXPECT(moe0.gate_up.q == got_b0[0] && moe0.gate_up.n_experts == 16);
    EXPECT(read_u32(got_b0[0]) == 0xC0200000u);
    EXPECT(read_u32(got_b0[1]) == 0xC0300000u);
    // The separately stored up: its own plane in each group's object, moved with the streamed group
    EXPECT(moe0.up.q == got_b0[0] + up_off && moe0.up.n_experts == 16);
    EXPECT(moe0.down.q == got_b0[0] + w_bytes / 2);
    EXPECT(read_u32(got_b0[1] + up_off) == 0xC0300000u + uint32_t(up_off / 4));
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
    EXPECT(moe1.gate_up.q == got_b1[0] && moe1.up.q == nullptr);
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
    EXPECT(read_u32(got_b0_loop[1] + up_off) == 0xC0300000u + uint32_t(up_off / 4));
    scope.end_step();

    // Step 4: DRAFTER CONTEXT, which reads the streamed head (a target head's norm)
    scope.begin_step(FLYX_RES_STEP_DRAFTER_CONTEXT, -1, 0, 0);
    EXPECT(p_head == rt.objects().current_device_ptr(tid_of(head)) + kFixOff);
    EXPECT(p_head >= arena_lo && p_head < arena_hi);
    EXPECT(read_u32(p_head - kFixOff) == 0xC0700000u);
    scope.end_step();

    // Step 5: HEAD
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
  EXPECT(std::get<MoeBlock>(bm.blocks[0]).up.q == base_eg0[0] + up_off);
}

// A drafter's context that takes the target head's norm (kv_shared_mtp_context): the context step binds the head where
// the plan holds it for that step, as the head step does, and a plan that holds it nowhere the GPU reads is refused at
// the step, before a kernel reads the head's unmapped fixed VA.
void test_drafter_context_binds_target_head() {
  using namespace flyx::interfaces;
  const size_t w_bytes = 64 * 1024;
  const size_t kFixOff = 256;
  // `listed`: the context step lists the head among its uses, as the manifest of such a drafter does.
  for (const bool listed : {true, false}) {
    flyx_bmodel bm;
    bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
    PagedRuntime& rt = *bm.paged;
    const size_t g = rt.device_pool().granule();

    ResourceManifest m;
    auto add = [&](const char* name, ObjectKind kind, OwnerKind owner) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = {owner, 0};
      o.bytes = w_bytes;
      return m.add_object(std::move(o));
    };
    const int d0 = add("L0_dense", ObjectKind::dense_weights, OwnerKind::layer);
    const int head = add("head", ObjectKind::head_weights, OwnerKind::model);
    ResourceStep s_layer, s_context, s_head;
    s_layer.kind = StepKind::layer;
    s_layer.name = "v0_phys0";
    s_layer.visit = 0;
    s_layer.physical_layer = 0;
    s_layer.rows = 8;
    s_layer.uses = {{d0, 0, w_bytes, Access::read, 0, 0, 0, 0}};
    s_context.kind = StepKind::drafter_context;
    s_context.name = "drafter context";
    s_context.rows = 8;
    if (listed) s_context.uses = {{head, 0, w_bytes, Access::read, 0, 0, 0, 0}};
    s_head.kind = StepKind::head;
    s_head.name = "head";
    s_head.rows = 8;
    s_head.uses = {{head, 0, w_bytes, Access::read, 0, 0, 0, 0}};
    m.steps = {s_layer, s_context, s_head};
    m.visits = 1;

    const flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);  // every weight streamed through the arena
    const auto wr = flyx::plan::walk(m, wp);
    EXPECT(wr.valid);
    ManifestRequest req;
    req.phase = ManifestPhase::prefill;
    req.rows = 8;
    req.pass_rows = 8;
    const auto ap = flyx::plan::plan_stream_arena(m, wp, wr);
    const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, g, nullptr, &wp, &ap);
    publish_flat(rt, flat);

    const int tid_d0 = rt.find_object_by_key(flat.objects[size_t(d0)].key);
    const int tid_head = rt.find_object_by_key(flat.objects[size_t(head)].key);
    rt.objects().ensure_host_backing_batch({{tid_d0, w_bytes}, {tid_head, w_bytes}}, HostTier::pinned);
    const int tids[] = {tid_d0, tid_head};
    for (int i = 0; i < 2; ++i) {
      auto* dst = reinterpret_cast<uint32_t*>(rt.objects().get(tids[i]).host_ptr());
      for (size_t k = 0; k < w_bytes / 4; ++k) dst[k] = uint32_t(0xC0000000u + (i << 20)) + uint32_t(k);
      rt.objects().add_host_valid_range(tids[i], 0, w_bytes);
    }

    // The target's head and a drafter whose context reads it: what makes the head a context step's weight.
    bm.blocks.emplace_back(HeadBlock{});
    KvSharedMtpBlock drafter;
    drafter.target_head = 0;
    bm.blocks.emplace_back(std::move(drafter));
    uint8_t *p_d0 = nullptr, *p_head = nullptr;
    // The head's host copy is not GPU-readable: only the plan's device range serves a reader of it.
    install_paged_weight_bindings_for_test(
        &bm,
        {
            {tid_d0, int(ObjectClass::dense_weights), 0, w_bytes, &p_d0, kFixOff, true},
            {tid_head, int(ObjectClass::head_weights), -1, w_bytes, &p_head, kFixOff, /*gpu_accessible=*/false},
        },
        {});
    uint8_t* const fixed_head = rt.objects().get(tid_head).fixed_device_ptr() + kFixOff;
    EXPECT(p_head == fixed_head);
    uint8_t* const arena_lo = rt.objects().arena().ptr();
    uint8_t* const arena_hi = arena_lo + rt.stream_arena_mapped_bytes();

    CudaStream compute;
    compute.create();
    bool refused = false;
    try {
      PagedPassScope scope(&bm, compute, /*pass_rows=*/8, /*sub_rows=*/0, /*layer_major=*/false, /*active=*/true,
                           /*release_on_exit=*/false);
      scope.begin_step(FLYX_RES_STEP_LAYER, 0, 0, 0);
      EXPECT(p_head == fixed_head);  // a layer's step leaves the head where it was
      scope.end_step();

      scope.begin_step(FLYX_RES_STEP_DRAFTER_CONTEXT, -1, 0, 0);
      EXPECT(listed);
      EXPECT(p_head == rt.objects().current_device_ptr(tid_head) + kFixOff);
      EXPECT(p_head >= arena_lo && p_head < arena_hi);
      EXPECT(read_device_u32(p_head - kFixOff, compute) == 0xC0100000u);
      scope.end_step();

      scope.begin_step(FLYX_RES_STEP_HEAD, -1, 0, 0);
      EXPECT(p_head == rt.objects().current_device_ptr(tid_head) + kFixOff);
      EXPECT(read_device_u32(p_head - kFixOff, compute) == 0xC0100000u);
      scope.end_step();
    } catch (const std::logic_error& e) {
      refused = true;
      EXPECT(std::string(e.what()).find("a drafter's context reads the head") != std::string::npos);
    }
    EXPECT(refused == !listed);
    EXPECT(!rt.executor().in_pass());
    EXPECT(p_head == fixed_head);  // the pass's exit puts the pointer back
  }
}

// Streaming arena L3 guard: ObjectTable::bind_arena_range must throw loudly if a new binding overlaps any
// currently live streaming-arena binding (same object or different object).
void test_stream_arena_overlap_guard() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  table.arena().ensure(2 * g);

  ObjectDesc da, db;
  da.name = "obj_a";
  da.kind = ObjectClass::dense_weights;
  da.va_bytes = g;
  da.logical_bytes = g;
  db.name = "obj_b";
  db.kind = ObjectClass::dense_weights;
  db.va_bytes = g;
  db.logical_bytes = g;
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
  EXPECT(table.arena().live_bytes() == 0);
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
  publish_flat(rt, flat);

  auto tid_of = [&](int oid) { return rt.find_object_by_key(flat.objects[size_t(oid)].key); };
  rt.objects().ensure_host_backing(tid_of(blocker), 4 * row_bytes, HostTier::pinned);
  std::memset(rt.objects().get(tid_of(blocker)).host_ptr(), 0x77, 4 * row_bytes);
  rt.objects().add_host_valid_range(tid_of(blocker), 0, 4 * row_bytes);

  CudaStream compute;
  compute.create();
  auto read_u32 = [&](const float* dev_ptr) {
    uint32_t val = 0;
    CK(cudaMemcpyAsync(&val, dev_ptr, 4, cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
    return val;
  };

  uint8_t* const arena_lo = rt.objects().arena().ptr();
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
    row_scope.attach(&res_state, &zero_first, &rows, 1, PagedTapWindow{});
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
  EXPECT(rt.objects().get(tid_of(h2)).pinned.backed_bytes() == 0);
  EXPECT(rt.objects().get(tid_of(h2)).host_ptr() == nullptr);
  EXPECT(rt.host_pool().lent_bytes() == rt.objects().host_arena(HostTier::pinned).backed_bytes());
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
  publish_flat(rt, flat);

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
    row_scope.attach(res, first_rows, row_cnts, 2, PagedTapWindow{});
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
  // h0's and h1's spans are freed: the arena alone holds pinned memory.
  EXPECT(rt.host_pool().lent_bytes() == rt.objects().host_arena(HostTier::pinned).backed_bytes());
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
    st.workspace_bytes = ws;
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
  publish_flat(rt, flat);
  EXPECT(rt.simulated_peak_dev_bytes() == wr.held_peak_bytes);
  EXPECT(rt.stream_arena_mapped_bytes() == 5 * g);

  const int tid0 = rt.find_object_by_key(flat.objects[0].key);
  const int tid1 = rt.find_object_by_key(flat.objects[1].key);
  const int tid2 = rt.find_object_by_key(flat.objects[2].key);
  rt.objects().ensure_host_backing(tid0, 2 * g, HostTier::pinned);
  rt.objects().ensure_host_backing(tid1, g, HostTier::pinned);
  rt.objects().ensure_host_backing(tid2, 2 * g, HostTier::pinned);
  std::memset(rt.objects().get(tid0).host_ptr(), 0xA1, 2 * g);
  std::memset(rt.objects().get(tid1).host_ptr(), 0xB2, g);
  std::memset(rt.objects().get(tid2).host_ptr(), 0xC3, 2 * g);
  rt.objects().add_host_valid_range(tid0, 0, 2 * g);
  rt.objects().add_host_valid_range(tid1, 0, g);
  rt.objects().add_host_valid_range(tid2, 0, 2 * g);

  CudaStream compute;
  compute.create();
  uint8_t* const arena_lo = rt.objects().arena().ptr();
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
      // A step's workspace is the plan's: no second one at the workspace's own address while it is open.
      EXPECT(throws_type<std::logic_error>([&] { scope.map_workspace_only(g); }));
      scope.end_step();
    }
  }
  EXPECT(rt.executor().stats().vmm.map_calls == 0);
  EXPECT(rt.executor().stats().vmm.unmap_calls == 0);
  EXPECT(rt.executor().stats().vmm.access_calls == 0);
  EXPECT(rt.stream_arena_live_bytes() == 0);
}

// PagedPassScope::bind_op zeroes the tile counters of a scratch only where the op carved one.  An op that carves
// none (res_mix, tap, embed: the head step's first ops are the final bank mix and the last feature tap) leaves the
// pass's RowBufs::scratch where an earlier step's op carved it, in that step's arena slice: released at that step's end
// and filled by the pulls for later steps, which the fence program orders after that step's compute and not after this
// one.  Zeroing those counters on the compute stream would write over what such a pull landed there first: DSpark's
// feature taps for its context step, whose context K/V took zeros for rows of a prompt pass under load (the ring
// snapshot check of inkling2_cuda_*).  The stand-in for the pull here: the released slice's counters overwritten.
void test_bind_op_zeroes_only_its_own_counters() {
  flyx_bmodel bm;
  bm.hidden = 64;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();
  constexpr int R = 16;
  const size_t head_bytes =
      carve_prefill_workspace(&bm, R, 0, WorkspaceOpKind::head, true, false, 0, nullptr, nullptr);
  const size_t ws = (head_bytes + g - 1) / g * g;

  using namespace flyx::interfaces;
  ResourceManifest m;
  auto add = [&](const char* name, int layer) {
    ResourceObject o;
    o.name = name;
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, layer};
    o.bytes = g;
    return m.add_object(std::move(o));
  };
  const int w0 = add("L0", 0);
  const int w1 = add("L1", 1);
  auto mk = [&](int v, int obj) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "v" + std::to_string(v);
    st.visit = v;
    st.physical_layer = v;
    st.rows = R;
    st.workspace_bytes = ws;
    st.uses = {{obj, 0, g, Access::read, 0, 0, 0, 0}};
    return st;
  };
  m.steps = {mk(0, w0), mk(1, w1)};
  m.visits = 2;
  const auto wp = flyx::plan::floor_plan(m);
  flyx::plan::WalkOptions wo;
  wo.held_granule_bytes = g;
  const auto wr = flyx::plan::walk(m, wp, wo);
  EXPECT(wr.valid);
  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.rows = R;
  req.pass_rows = R;
  const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 2 * g, nullptr, &wp);
  publish_flat(rt, flat);
  for (int k = 0; k < 2; ++k) {
    const int tid = rt.find_object_by_key(flat.objects[size_t(k)].key);
    rt.objects().ensure_host_backing(tid, g, HostTier::pinned);
    std::memset(rt.objects().get(tid).host_ptr(), 0x11 * (k + 1), g);
    rt.objects().add_host_valid_range(tid, 0, g);
  }

  CudaStream compute;
  compute.create();
  auto counters_hold = [&](const int* dev, size_t n, uint8_t byte) {
    std::vector<uint8_t> host(n * sizeof(int));
    CK(cudaMemcpyAsync(host.data(), dev, host.size(), cudaMemcpyDeviceToHost, compute));
    CK(cudaStreamSynchronize(compute));
    return std::all_of(host.begin(), host.end(), [&](uint8_t b) { return b == byte; });
  };
  auto inside = [](const void* p, const uint8_t* lo, size_t bytes) {
    const auto* q = static_cast<const uint8_t*>(p);
    return q >= lo && q < lo + bytes;
  };
  ResState res_state{};
  Pass pass{};
  pass.rows = R;
  pass.res = &res_state;
  {
    PagedPassScope scope(&bm, compute, R, 0, /*layer_major=*/false, /*active=*/true, /*release_on_exit=*/false);
    EXPECT(scope.plan_active());
    // Step 0: a layer's op carves a scratch in the step's slice; its counters start at zero.
    uint8_t* const ws0 = scope.begin_step(FLYX_RES_STEP_LAYER, 0, 0, ws);
    scope.bind_op(&bm, R, 0, WorkspaceOpKind::head, true, false, 0, &pass);
    const Scratch sc0 = pass.v.b.scratch;
    EXPECT(sc0.round_count && sc0.round_count_cap > 0 && inside(sc0.round_count, ws0, ws));
    EXPECT(counters_hold(sc0.round_count, sc0.round_count_cap, 0x00));
    scope.end_step();
    // A later step's pull lands in the slice step 0 released.
    CK(cudaMemsetAsync(sc0.round_count, 0x5A, sc0.round_count_cap * sizeof(int), compute));
    // Step 1's first op carves no scratch: the scratch stays step 0's, and nothing is written there.
    uint8_t* const ws1 = scope.begin_step(FLYX_RES_STEP_LAYER, 1, 0, ws);
    scope.bind_op(&bm, R, 0, WorkspaceOpKind::res_mix, false, false, 0, &pass);
    EXPECT(pass.v.b.scratch.round_count == sc0.round_count);
    EXPECT(counters_hold(sc0.round_count, sc0.round_count_cap, 0x5A));
    scope.bind_op(&bm, R, 0, WorkspaceOpKind::tap, false, false, 0, &pass);
    EXPECT(counters_hold(sc0.round_count, sc0.round_count_cap, 0x5A));
    // An op of step 1 that carves a scratch zeroes the counters it carved, in step 1's slice.
    scope.bind_op(&bm, R, 0, WorkspaceOpKind::head, true, false, 0, &pass);
    const Scratch sc1 = pass.v.b.scratch;
    EXPECT(sc1.round_count && inside(sc1.round_count, ws1, ws));
    EXPECT(counters_hold(sc1.round_count, sc1.round_count_cap, 0x00));
    scope.end_step();
  }
  EXPECT(rt.stream_arena_live_bytes() == 0);
}

// B1 + S1: direct unaligned row pass acquires only live-root slices and releases dead slices on step exit
// (never whole-segment 13*slice_bytes) and S1 throws when max_bank > 0 lacks row objects.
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
    EXPECT(throws_type<std::logic_error>([&] { row_scope.attach(&rs, &f0, &r0, 1, PagedTapWindow{}); }));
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
  place_flat(rt, flat);  // load-time VA reservation only (no plan-active prefill)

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
    row_scope.attach(res, slice_first, slice_rows, 3, PagedTapWindow{});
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

  flyx::plan::WalkPlan wp = flyx::test::keep_everything(m, flyx::plan::Keep::resident);
  for (int rid : rids) wp.keep[size_t(rid)] = flyx::plan::Keep::lent;
  flyx::plan::WalkOptions wo;
  wo.decode = true;
  wo.held_granule_bytes = g;
  const auto wr = flyx::plan::walk(m, wp, wo);
  EXPECT(wr.valid && wr.held_peak_bytes == g);

  ManifestRequest req;
  req.phase = ManifestPhase::decode;
  req.round_rows = 1;
  flyx::plan::StreamArenaOptions aopt;
  aopt.decode = true;
  const auto ap = flyx::plan::plan_stream_arena(m, wp, wr, aopt);
  const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp, &ap);
  publish_flat(rt, flat);
  EXPECT(rt.simulated_peak_dev_bytes() == g);
  EXPECT(rt.simulated_peak_dev_bytes() == wr.held_peak_bytes);
}

// What a pass finds of its own in the published arena goes by its shape, and every step that carves has its workspace
// there.
void test_arena_holds_a_pass_of_its_shape() {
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
  s0.workspace_bytes = g;
  s0.uses.push_back({w_id, 0, g, Access::read, 0, 0, 0, 0});
  m.steps = {s0};

  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);

  flyx::plan::WalkOptions wo_uni;
  wo_uni.held_granule_bytes = g;
  wo_uni.carried_prefill_bytes = g;
  const auto wr_uni = flyx::plan::walk(m, wp, wo_uni);
  EXPECT(wr_uni.valid);

  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.order = ManifestOrder::layer_by_layer;
  req.rows = 32768;
  req.sub_rows = 16384;

  flyx::plan::StreamArenaOptions ao_uni;
  ao_uni.carried_prefill_bytes = g;
  const auto ap_uni = flyx::plan::plan_stream_arena(m, wp, wr_uni, ao_uni);
  const auto flat_uni = flyx::plan::flatten_resource_plan(m, wr_uni, req, 0, nullptr, &wp, &ap_uni);
  publish_flat(rt, flat_uni);
  EXPECT(rt.carried_prefill_bytes() == g);
  EXPECT(rt.owns_carried_prefill_in_arena(32768, 16384));
  EXPECT(!rt.owns_carried_prefill_in_arena(32768, 8192));
  EXPECT(!rt.owns_carried_prefill_in_arena(16384, 16384));

  // A plan that gives a step's workspace no place in the arena is refused, and the published one stays.
  flyx::plan::WalkOptions wo_sep;
  wo_sep.stream_arena_kind_mask = ~flyx::plan::kWorkspaceClassBit;
  wo_sep.held_granule_bytes = g;
  const auto wr_sep = flyx::plan::walk(m, wp, wo_sep);
  EXPECT(wr_sep.valid);
  flyx::plan::StreamArenaOptions ao_sep;
  ao_sep.object_kind_mask = wo_sep.stream_arena_kind_mask;
  const auto ap_sep = flyx::plan::plan_stream_arena(m, wp, wr_sep, ao_sep);
  const auto flat_sep = flyx::plan::flatten_resource_plan(m, wr_sep, req, 0, nullptr, &wp, &ap_sep);
  EXPECT(throws_type<std::invalid_argument>([&] { publish_flat(rt, flat_sep); }));
  EXPECT(rt.owns_carried_prefill_in_arena(32768, 16384));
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
  const auto dec_wp = flyx::test::keep_everything(dec_m, flyx::plan::Keep::resident);
  flyx::plan::WalkOptions dec_wo;
  dec_wo.decode = true;
  dec_wo.held_granule_bytes = g;
  const auto dec_wr = flyx::plan::walk(dec_m, dec_wp, dec_wo);
  EXPECT(dec_wr.valid);
  ManifestRequest dec_req;
  dec_req.phase = ManifestPhase::decode;
  dec_req.round_rows = 1;
  flyx::plan::StreamArenaOptions dec_ao;
  dec_ao.decode = true;
  const auto dec_ap = flyx::plan::plan_stream_arena(dec_m, dec_wp, dec_wr, dec_ao);
  const auto dec_flat = flyx::plan::flatten_resource_plan(dec_m, dec_wr, dec_req, 0, nullptr, &dec_wp, &dec_ap);
  publish_flat(rt, dec_flat);
  EXPECT(rt.device_pool().created_bytes() == 6 * g);
  EXPECT(rt.last_decode_resident_holds().size() == 3);

  // Back pageable host spans with distinct byte patterns for all 3 layers.
  std::vector<int> tids(3, -1);
  std::vector<uint8_t*> dummy_ptrs(3, nullptr);
  std::vector<PagedDenseTestBinding> dense_descs;
  for (int L = 0; L < 3; ++L) {
    tids[size_t(L)] = rt.find_object_by_key(dec_m.objects[size_t(L)].key);
    EXPECT(tids[size_t(L)] >= 0);
    rt.objects().ensure_host_backing(tids[size_t(L)], w_bytes, HostTier::pageable);
    std::memset(rt.objects().get(tids[size_t(L)]).host_ptr(), 0xA0 + L, w_bytes);
    rt.objects().add_host_valid_range(tids[size_t(L)], 0, w_bytes);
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
  pre_wo.held_granule_bytes = g;
  const auto pre_wr = flyx::plan::walk(pre_m, pre_wp, pre_wo);
  EXPECT(pre_wr.valid);
  ManifestRequest pre_req;
  pre_req.phase = ManifestPhase::prefill;
  pre_req.rows = 16;
  pre_req.pass_rows = 16;
  flyx::plan::StreamArenaOptions pre_ao;
  const auto pre_ap = flyx::plan::plan_stream_arena(pre_m, pre_wp, pre_wr, pre_ao);
  const auto pre_flat = flyx::plan::flatten_resource_plan(pre_m, pre_wr, pre_req, 0, nullptr, &pre_wp, &pre_ap);
  publish_flat(rt, pre_flat);
  // Shared pre-mapped phase pool sized to max(prefill 4g, decode 6g) = 6g using dev_pool_'s warm handles (0 creates).
  // [0, 4g) is prefill's streaming arena; [4g, 6g) is the disjoint high zone holding w0 (front layer) without ever
  // overlapping prefill.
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
      EXPECT(read_device_u32(dummy_ptrs[size_t(L)], compute) == (uint32_t(0xA0 + L) * 0x01010101u));
      scope.end_step();
    }
  };
  // The same-shape publish takes its fast path unless a preload is held (plan_changes_paged_weights): what it says
  // before any pass, which a pass that does not return to decode must leave as it was.
  const bool same_shape_changes = plan_changes_paged_weights(&bm, pre_flat.c_pass(), 0u);

  if (tail_case == TailCase::stale) {
    // A last pass's preload, and then (its request ended before the decode publish) another prompt's first pass:
    // the preload is dropped before that pass binds the arena, its copy never committed as valid.
    run_pass(true);
    EXPECT(plan_changes_paged_weights(&bm, pre_flat.c_pass(), 0u));  // a held preload: no fast path
    run_pass(false);
    EXPECT(plan_changes_paged_weights(&bm, pre_flat.c_pass(), 0u) == same_shape_changes);
    drain_paged_weight_streams(&bm);
    EXPECT(!rt.is_pool_contents_valid(tids[0], w_bytes));
    run_pass(true);
    drain_paged_weight_streams(&bm);
    EXPECT(rt.is_pool_contents_valid(tids[0], w_bytes));
    EXPECT(read_device_u32(rt.decode_pool_ptr(tids[0])) == 0xA0A0A0A0u);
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
    EXPECT(plan_changes_paged_weights(&bm, pre_flat.c_pass(), 0u) == same_shape_changes);
    drain_paged_weight_streams(&bm);
    EXPECT(!rt.is_pool_contents_valid(tids[0], w_bytes));
    run_pass(false);
    drain_paged_weight_streams(&bm);
    EXPECT(!rt.is_pool_contents_valid(tids[0], w_bytes));
    run_pass(true);
    drain_paged_weight_streams(&bm);
    EXPECT(rt.is_pool_contents_valid(tids[0], w_bytes));
    EXPECT(read_device_u32(rt.decode_pool_ptr(tids[0])) == 0xA0A0A0A0u);
    return;
  }

  // 2a. A 3-pass prompt's first two passes (another prefill pass follows each), and a probe's pass (the default):
  // none starts a preload, so high-zone w0 stays unloaded, and nothing held denies the same-shape fast path.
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
  EXPECT(plan_changes_paged_weights(&bm, pre_flat.c_pass(), 0u) == same_shape_changes);
  drain_paged_weight_streams(&bm);
  EXPECT(!rt.is_pool_contents_valid(tids[0], w_bytes));

  // 2b. Its last pass: high-zone w0 ([4g, 6g)) is preloaded asynchronously into the shared phase pool with zero VMM
  // and zero extra cuMemCreate, and the stage ring stayed persistent after finish_pass.
  run_pass(true);
  EXPECT(rt.executor().stage_ring_bytes() == ring_bytes);
  EXPECT(rt.device_pool().created_bytes() == 6 * g);
  drain_paged_weight_streams(&bm);
  EXPECT(rt.is_pool_contents_valid(tids[0], w_bytes));
  EXPECT(read_device_u32(rt.decode_pool_ptr(tids[0])) == 0xA0A0A0A0u);

  // 3. Back-to-back prefill pass without decode publish keeps high-zone w0 valid (zero re-copy, zero VMM).
  run_pass(true);
  EXPECT(rt.executor().stage_ring_bytes() == ring_bytes);
  drain_paged_weight_streams(&bm);
  EXPECT(rt.is_pool_contents_valid(tids[0], w_bytes));
  EXPECT(read_device_u32(rt.decode_pool_ptr(tids[0])) == 0xA0A0A0A0u);

  // 4. Subsequent decode publish performs ZERO VMM calls (0 maps, 0 unmaps, 0 access, 0 creates) and preserves w0!
  rt.reset_load_vmm_stats();
  publish_flat(rt, dec_flat);
  EXPECT(rt.device_pool().created_bytes() == 6 * g);
  EXPECT(rt.load_vmm_stats().create_calls == 0);
  EXPECT(rt.load_vmm_stats().map_granules == 0);
  EXPECT(rt.load_vmm_stats().unmap_granules == 0);
  EXPECT(rt.load_vmm_stats().access_granules == 0);
  EXPECT(rt.is_pool_contents_valid(tids[0], w_bytes));
  EXPECT(read_device_u32(rt.resident_device_ptr(tids[0])) == 0xA0A0A0A0u);
}

void test_persistent_stage_ring_and_tail_decode_preload() { run_tail_decode_preload(TailCase::passes); }
void test_tail_decode_preload_stale_dropped_before_pass() { run_tail_decode_preload(TailCase::stale); }
void test_tail_decode_preload_aborted_pass() { run_tail_decode_preload(TailCase::abort); }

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

  // 1. place_weights reservation (w_sess marked session-resident).
  flyx::plan::WalkPlan wp_load = flyx::plan::floor_plan(m);
  wp_load.keep[size_t(w_sess)] = flyx::plan::Keep::resident;
  const auto wr_load = flyx::plan::walk(m, wp_load);
  EXPECT(wr_load.valid);
  ManifestRequest req_pre;
  req_pre.phase = ManifestPhase::prefill;
  req_pre.rows = 16;
  req_pre.pass_rows = 16;
  flyx::plan::PoolLayoutRequest load_lreq;
  load_lreq.objects = {w_sess};
  load_lreq.fixed_va.assign(m.objects.size(), 0);
  load_lreq.fixed_va[size_t(w_sess)] = 1;
  const auto load_layout = flyx::plan::build_pool_layout(m, load_lreq);
  auto flat_load = flyx::plan::flatten_resource_plan(m, wr_load, req_pre, 0, nullptr, &wp_load, nullptr, &load_layout);
  place_flat(rt, flat_load);

  // Back pinned host spans for all weights so bind_paged_weights can populate them.
  const int w_oids[5] = {w_sess, w_pre, w_d0, w_d1, w_d2};
  std::vector<uint8_t*> dummy_ptrs(5, nullptr);
  std::vector<PagedDenseTestBinding> dense_descs;
  for (int i = 0; i < 5; ++i) {
    const size_t nb = m.objects[size_t(w_oids[i])].bytes;
    const int tid = rt.find_object_by_key(m.objects[size_t(w_oids[i])].key);
    EXPECT(tid >= 0);
    rt.objects().ensure_host_backing(tid, nb, HostTier::pinned);
    std::memset(rt.objects().get(tid).host_ptr(), uint8_t(0xB0 + i), nb);
    rt.objects().add_host_valid_range(tid, 0, nb);
    PagedDenseTestBinding d;
    d.tid = tid;
    d.kind = int(m.objects[size_t(w_oids[i])].kind);
    d.layer_index = i;
    d.packed_bytes = nb;
    d.target_ptr = &dummy_ptrs[size_t(i)];
    d.gpu_accessible = true;
    dense_descs.push_back(d);
  }
  install_paged_weight_bindings_for_test(&bm, dense_descs, {});

  // 2. Initial enter_decode: w_sess + kv_dec (0.5g) + w_d0..w_d2 (6g) resident -> decode pool = 6.5g -> 7g mapped.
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
  flyx::plan::PoolLayoutRequest dec_lreq;
  dec_lreq.objects = {w_sess, w_d0, w_d1, w_d2, kv_dec};
  dec_lreq.fixed_va.assign(m.objects.size(), 0);
  dec_lreq.fixed_va[size_t(w_sess)] = 1;
  const auto dec_layout = flyx::plan::build_pool_layout(m, dec_lreq);
  auto flat_dec = flyx::plan::flatten_resource_plan(m, wr_dec, req_dec, 0, nullptr, &wp_dec, nullptr, &dec_layout);
  rt.enter_decode(*flat_dec.c_pass());
  bind_paged_weights(&bm);
  EXPECT(rt.has_shared_phase_pool());

  // 3. enter_prefill: w_sess (1g) & kv_dec (1g granule) fixed VA, w_pre in shared pool after stream_arena (4g ->
  //    prefill_end=5g); shared pool stays at max(5g, 6g) = 6g; total mapped = 2g fixed + 6g pool = 8g!
  flyx::plan::WalkPlan wp_pre = flyx::plan::floor_plan(m);
  wp_pre.keep[size_t(w_sess)] = flyx::plan::Keep::resident;
  wp_pre.keep[size_t(kv_dec)] = flyx::plan::Keep::resident;
  wp_pre.keep[size_t(w_pre)] = flyx::plan::Keep::resident;
  wp_pre.pull_ahead = 1;
  flyx::plan::WalkOptions wo_pre;
  wo_pre.held_granule_bytes = g;
  const auto wr_pre = flyx::plan::walk(m, wp_pre, wo_pre);
  EXPECT(wr_pre.valid);
  flyx::plan::StreamArenaOptions ao_pre;
  const auto ap_pre = flyx::plan::plan_stream_arena(m, wp_pre, wr_pre, ao_pre);
  flyx::plan::PoolLayoutRequest pre_lreq;
  pre_lreq.objects = {w_sess, kv_dec, w_pre};
  pre_lreq.fixed_va.assign(m.objects.size(), 0);
  pre_lreq.fixed_va[size_t(w_sess)] = 1;
  const auto pre_layout = flyx::plan::build_prefill_resident_slots(m, pre_lreq, ap_pre.arena_bytes, &dec_layout);
  const auto flat_pre =
      flyx::plan::flatten_resource_plan(m, wr_pre, req_pre, 0, nullptr, &wp_pre, &ap_pre, &pre_layout, &dec_layout);
  rt.enter_prefill(*flat_pre.c_pass());
  bind_paged_weights(&bm);

  const int tid_sess = rt.find_object_by_key(m.objects[size_t(w_sess)].key);
  const int tid_pre  = rt.find_object_by_key(m.objects[size_t(w_pre)].key);
  const int tid_d2   = rt.find_object_by_key(m.objects[size_t(w_d2)].key);
  const int tid_kv   = rt.find_object_by_key(m.objects[size_t(kv_dec)].key);
  const uint8_t* sess_ptr_p0 = rt.resident_device_ptr(tid_sess);
  EXPECT(sess_ptr_p0 == rt.objects().get(tid_sess).fixed_device_ptr());
  EXPECT(rt.objects().get(tid_pre).is_pool_resident());
  EXPECT(rt.stream_arena_mapped_bytes() == 6 * g);
  EXPECT(rt.objects().total_mapped_device_bytes() == 8 * g);
  // Check any surviving high-zone weights were pre-populated at load.
  for (const auto& hz : rt.high_zone_decode_pool_weights()) {
    EXPECT(rt.is_pool_contents_valid(hz.tid, hz.bytes));
  }
  EXPECT(read_device_u32(rt.resident_device_ptr(tid_sess)) == 0xB0B0B0B0u);
  EXPECT(read_device_u32(rt.resident_device_ptr(tid_pre)) == 0xB1B1B1B1u);

  // 4. Phase-0 -> Phase-1 -> Phase-0 -> Phase-1: ZERO VMM calls on every transition; w_sess & kv_dec keep fixed VAs!
  rt.reset_load_vmm_stats();
  publish_flat(rt, flat_dec);
  bind_paged_weights(&bm);
  EXPECT(rt.load_vmm_stats().map_granules == 0 && rt.load_vmm_stats().unmap_granules == 0 &&
         rt.load_vmm_stats().access_granules == 0 && rt.load_vmm_stats().create_calls == 0);
  EXPECT(rt.resident_device_ptr(tid_sess) == sess_ptr_p0);
  EXPECT(rt.objects().get(tid_d2).is_pool_resident());
  EXPECT(rt.is_resident_object(tid_kv) && !rt.objects().get(tid_kv).is_pool_resident());
  EXPECT(read_device_u32(rt.resident_device_ptr(tid_d2)) == 0xB4B4B4B4u);
  const uint8_t* d2_ptr_dec1 = rt.resident_device_ptr(tid_d2);
  const uint8_t* kv_ptr_dec1 = rt.resident_device_ptr(tid_kv);

  publish_flat(rt, flat_pre);
  bind_paged_weights(&bm);
  publish_flat(rt, flat_dec);
  bind_paged_weights(&bm);
  EXPECT(rt.load_vmm_stats().map_granules == 0 && rt.load_vmm_stats().unmap_granules == 0 &&
         rt.load_vmm_stats().access_granules == 0 && rt.load_vmm_stats().create_calls == 0);
  EXPECT(rt.resident_device_ptr(tid_sess) == sess_ptr_p0);
  EXPECT(rt.resident_device_ptr(tid_d2) == d2_ptr_dec1);
  EXPECT(rt.resident_device_ptr(tid_kv) == kv_ptr_dec1);
  EXPECT(read_device_u32(rt.resident_device_ptr(tid_d2)) == 0xB4B4B4B4u);
}

// A bind that throws after it listed copies from pageable memory, which are queued last: the weights it listed are not
// on the device, so the next publish copies them.  (They used to stay marked as there, and were read as they lay.)
// `pooled`: the weights lie in slots of the shared pool, else on addresses of their own.
void failed_bind_forgets_unqueued_copies(bool pooled) {
  using namespace flyx::interfaces;
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();

  constexpr int kPinned = 0, kPageable = 1, kNoCopy = 2, kWeights = 3;  // the third fails the bind
  ResourceManifest m;
  std::vector<int> oids;
  for (int i = 0; i < kWeights; ++i) {
    ResourceObject o;
    o.name = "w" + std::to_string(i);
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, i};
    o.bytes = g;
    oids.push_back(m.add_object(o));
    ResourceStep s;
    s.kind = StepKind::layer;
    s.visit = s.physical_layer = i;
    s.rows = 1;
    s.uses.push_back({oids.back(), 0, g, Access::read, 0, 0, 0, 0});
    m.steps.push_back(s);
  }
  m.visits = kWeights;
  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  for (const int oid : oids) wp.keep[size_t(oid)] = flyx::plan::Keep::resident;
  const auto wr = flyx::plan::walk(m, wp);
  EXPECT(wr.valid);
  ManifestRequest req;
  req.phase = ManifestPhase::decode;
  req.rows = req.pass_rows = 1;
  flyx::plan::PoolLayoutRequest lreq;
  lreq.objects = oids;
  lreq.fixed_va.assign(m.objects.size(), pooled ? 0 : 1);
  const auto layout = flyx::plan::build_pool_layout(m, lreq);
  const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp, nullptr, &layout);
  place_flat(rt, flat);

  std::vector<int> tids;
  for (const int oid : oids) tids.push_back(rt.find_object_by_key(m.objects[size_t(oid)].key));
  const auto give_host_copy = [&](int i) {
    rt.objects().ensure_host_backing(tids[size_t(i)], g, i == kPageable ? HostTier::pageable : HostTier::pinned);
    std::memset(rt.objects().get(tids[size_t(i)]).host_ptr(), 0xC0 + i, g);
    rt.objects().add_host_valid_range(tids[size_t(i)], 0, g);
  };
  give_host_copy(kPinned);
  give_host_copy(kPageable);
  std::vector<uint8_t*> bound(kWeights, nullptr);
  std::vector<PagedDenseTestBinding> dense;
  for (int i = 0; i < kWeights; ++i) {
    PagedDenseTestBinding d;
    d.tid = tids[size_t(i)];
    d.kind = int(ObjectKind::dense_weights);
    d.layer_index = i;
    d.packed_bytes = g;
    d.target_ptr = &bound[size_t(i)];
    d.gpu_accessible = i != kPageable;
    dense.push_back(d);
  }
  install_paged_weight_bindings_for_test(&bm, dense, {});

  publish_flat(rt, flat);
  EXPECT(rt.objects().get(tids[kPageable]).is_pool_resident() == pooled);
  CK(cudaMemset(const_cast<uint8_t*>(rt.resident_device_ptr(tids[kPageable])), 0xEE, g));
  EXPECT(throws_type<std::logic_error>([&] { bind_paged_weights(&bm); }));
  EXPECT(rt.is_runtime_populated(tids[kPinned], g));  // its copy was queued before the bind failed
  EXPECT(!rt.is_runtime_populated(tids[kPageable], g));

  give_host_copy(kNoCopy);
  publish_flat(rt, flat);
  bind_paged_weights(&bm);
  for (int i = 0; i < kWeights; ++i) {
    EXPECT(rt.is_runtime_populated(tids[size_t(i)], g));
    EXPECT(read_device_u32(rt.resident_device_ptr(tids[size_t(i)])) == 0x01010101u * uint32_t(0xC0 + i));
  }
}

void test_failed_bind_forgets_unqueued_copies() {
  failed_bind_forgets_unqueued_copies(/*pooled=*/false);
  failed_bind_forgets_unqueued_copies(/*pooled=*/true);
}

// M1: Unified PageablePool + 256B-packed Pinned/Pageable host arenas (zero 2 MiB rounding waste on G=1 experts,
// coalesced multi-granule VMM H2D pull, immediate granule return on release, and atomic pinned <-> pageable retier).
void test_m1_pageable_pool_and_packed_tier_arenas() {
  const size_t gran = vmm::granularity(/*host=*/true, 0);
  int64_t pageable_cb_bytes = 0;
  PageablePool pageable_pool(gran, [&](int64_t d) { pageable_cb_bytes += d; });

  // Eight 4.27 MiB expert_group objects packed in PinnedHostArena: 8 * 4.27 MiB = 34.16 MiB -> 18 granules (36 MiB)
  // instead of 8 * 6 MiB = 48 MiB, strictly contiguous, and pulled in ONE coalesced cudaMemcpyAsync across granules.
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
      d.logical_bytes = exp_bytes;
      d.va_bytes = exp_bytes;
      exp_ids.push_back(table.add_object(d));
    }

    for (int e = 0; e < 8; ++e) {
      table.ensure_host_backing(exp_ids[size_t(e)], exp_bytes, HostTier::pinned);
      auto& rec = table.get(exp_ids[size_t(e)]);
      EXPECT(rec.host_tier == HostTier::pinned && rec.is_host_span_backed());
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
    table.arena().ensure(total_packed);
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

    // Retier experts 0..3 pinned -> pageable and verify byte-exact copy + live pinned drops + explicit trim reclaims!
    const size_t pinned_before = host_pool.lent_bytes();
    for (int e = 0; e < 4; ++e) {
      table.retier_host_backing(exp_ids[size_t(e)], HostTier::pageable);
      const auto& rec = table.get(exp_ids[size_t(e)]);
      EXPECT(rec.host_tier == HostTier::pageable && rec.is_host_pageable());
      EXPECT(rec.host_range_valid(0, exp_bytes));
      EXPECT(rec.host_ptr()[0] == uint8_t(0xA0 + e) && rec.host_ptr()[exp_bytes - 1] == uint8_t(0xA0 + e));
    }
    EXPECT(table.host_arena(HostTier::pinned).live_bytes() < pinned_before);
    EXPECT(table.host_arena(HostTier::pinned).trim(0) > 0);
    EXPECT(host_pool.lent_bytes() < pinned_before);
    EXPECT(pageable_pool.lent_bytes() == ((4 * exp_bytes + gran - 1) / gran) * gran);

    // Retier expert 0 back pageable -> pinned and verify bytes survive round-trip.
    table.retier_host_backing(exp_ids[0], HostTier::pinned);
    EXPECT(table.get(exp_ids[0]).host_tier == HostTier::pinned);
    EXPECT(table.get(exp_ids[0]).host_ptr()[0] == 0xA0 && table.get(exp_ids[0]).host_ptr()[exp_bytes - 1] == 0xA0);

    // Release all host backing: live drops to 0 immediately; explicit trim returns every granule to pools.
    for (int id : exp_ids) table.release_host_backing(id);
    EXPECT(table.host_arena(HostTier::pinned).live_bytes() == 0);
    EXPECT(table.host_arena(HostTier::pageable).live_bytes() == 0);
    (void)table.host_arena(HostTier::pinned).trim(0);
    (void)table.host_arena(HostTier::pageable).trim(0);
    EXPECT(host_pool.lent_bytes() == 0);
    EXPECT(pageable_pool.lent_bytes() == 0);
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
  d.logical_bytes = kv_bytes;
  d.va_bytes = kv_bytes;
  d.persistent = true;
  d.planned_host_tier = HostTier::pageable;
  const int kv_id = table.add_object(d);

  table.arena().ensure(kv_bytes);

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
  lists.stage_ring_bytes = 2 * kv_bytes;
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
    publish_flat(rt, flat_res);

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
    publish_flat(rt, flat_str);

    EXPECT(!rt.is_resident_object(tid));
    EXPECT(rt.objects().get(tid).has_host_backing() && rt.objects().get(tid).host_range_valid(0, w_bytes));
    EXPECT(crc32_buf(rt.objects().get(tid).host_ptr(), w_bytes) == want_crc);
  }
}

// M3: End-to-end ABI 110 single-copy seesaw lifecycle in load_plan():
//   - The pinned pool stays at 3 granules: it never holds 2g pinned weights + 1g pinned cold + 2g KV at once.
//   - Phase 1 (decode): w_hot is Keep::resident + release_source_on_move=1 (H2D populated in Step C & pinned host
//     released immediately!), w_cold is Keep::host_read + FLYX_RES_HOST_PAGEABLE (demoted pinned->pageable in Step C),
//     and kv is Keep::host_read + FLYX_RES_HOST_PINNED (2g, reuses freed pinned granules).
//   - Phase 0 (prefill): Step A releases pinned kv -> Step B D2H-saves w_hot back to PinnedPool -> 100% bit-exact CRC32!
void test_m3_single_copy_release_on_move_and_kv_reuse() {
  using namespace flyx::interfaces;
  const size_t g = vmm::granularity(/*host=*/false, 0);
  const uint32_t mask = object_class_bit(ObjectClass::dense_weights) |
                        object_class_bit(ObjectClass::expert_group) |
                        object_class_bit(ObjectClass::kv_exact);
  PagedRuntime rt(/*device=*/-1, mask, {}, {}, /*register_audit=*/false);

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

  // 1. Seed objects at phase=2 and place w_hot (2g) + w_cold (1g) in PinnedPool (= 3g).
  flyx::plan::WalkPlan wp_load = flyx::plan::floor_plan(m);
  wp_load.host_pageable = {0, 0, 1};
  const auto wr_load = flyx::plan::walk(m, wp_load);
  EXPECT(wr_load.valid);
  ManifestRequest req_pre;
  req_pre.phase = ManifestPhase::prefill;
  req_pre.rows = 1;
  req_pre.pass_rows = 1;
  auto flat_load = flyx::plan::flatten_resource_plan(m, wr_load, req_pre, 0, nullptr, &wp_load);
  place_flat(rt, flat_load);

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
  //    kv takes 2g pinned host_read in what Step C's release and demotion gave back: still 3g at most.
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
  publish_flat(rt, flat_dec);

  EXPECT(!rt.objects().get(tid_hot).has_host_backing());
  EXPECT(rt.objects().get(tid_cold).host_tier == HostTier::pageable);
  EXPECT(rt.objects().get(tid_kv).host_tier == HostTier::pinned);
  EXPECT(rt.host_pool().lent_bytes() <= 3 * g);
  EXPECT(crc32_buf(rt.objects().get(tid_cold).host_ptr(), 1 * g) == crc_cold);
  std::vector<uint8_t> dev_readback(2 * g, 0);
  CK(cudaMemcpy(dev_readback.data(), rt.resident_device_ptr(tid_hot), 2 * g, cudaMemcpyDeviceToHost));
  EXPECT(crc32_buf(dev_readback.data(), dev_readback.size()) == crc_hot);

  // 3. Phase 0 (prefill, fresh prompt): Step A releases 2g pinned kv -> Step B D2H-saves single-copy w_hot back to
  //    PinnedPool with 100% bit-exact CRC32!
  flyx::plan::WalkPlan wp_pre = flyx::plan::floor_plan(m);
  wp_pre.keep = {flyx::plan::Keep::streamed, flyx::plan::Keep::streamed, flyx::plan::Keep::streamed};
  wp_pre.host_pageable = {0, 1, 1};
  wp_pre.stage_ahead = 1;
  const auto wr_pre = flyx::plan::walk(m, wp_pre);
  EXPECT(wr_pre.valid);
  const auto flat_pre = flyx::plan::flatten_resource_plan(m, wr_pre, req_pre, 0, nullptr, &wp_pre);
  publish_flat(rt, flat_pre, /*preserve_resident_kv=*/false);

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
  place_flat(rt, flat_load);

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

  flyx::plan::PoolLayout cur_dec_layout;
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
    flyx::plan::PoolLayoutRequest lreq;
    lreq.objects = res_ids;
    cur_dec_layout = cur_dec_layout.slots.empty()
                         ? flyx::plan::build_pool_layout(m, lreq)
                         : flyx::plan::update_pool_layout(m, lreq, &cur_dec_layout, rt.stream_arena_mapped_bytes());
    EXPECT(cur_dec_layout.valid);
    const auto flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp, nullptr, &cur_dec_layout);
    publish_flat(rt, flat);
  };

  // Decode 1: head + coda[0,1] + core[0,1,2,3].
  publish_decode({o_head, o_coda[0], o_coda[1], o_core[0], o_core[1], o_core[2], o_core[3]});
  const size_t pool_after_1 = rt.stream_arena_mapped_bytes();
  const size_t off_head_1 = rt.objects().get(tids[size_t(o_head)]).resident_pool_offset;
  const size_t off_coda0_1 = rt.objects().get(tids[size_t(o_coda[0])]).resident_pool_offset;
  const size_t off_core0_1 = rt.objects().get(tids[size_t(o_core[0])]).resident_pool_offset;
  const size_t off_core2_1 = rt.objects().get(tids[size_t(o_core[2])]).resident_pool_offset;
  const size_t off_core3_1 = rt.objects().get(tids[size_t(o_core[3])]).resident_pool_offset;
  EXPECT(off_head_1 < off_coda0_1 && off_coda0_1 < off_core0_1);  // monotonic order: head < tail-layer coda < front-layer core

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
    place_flat(rt2, fl2);
    std::vector<int> tids2(m2.objects.size(), -1);
    for (size_t i = 0; i < m2.objects.size(); ++i) {
      tids2[i] = rt2.find_object_by_key(m2.objects[i].key);
      rt2.objects().ensure_host_backing_range(tids2[i], 0, size_t(m2.objects[i].bytes), HostTier::pinned);
      std::memset(rt2.objects().get(tids2[i]).host_ptr(), int(i & 0x7f), size_t(m2.objects[i].bytes));
      rt2.objects().add_host_valid_range(tids2[i], 0, size_t(m2.objects[i].bytes));
    }
    flyx::plan::PoolLayout cur_dec2;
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
      flyx::plan::PoolLayoutRequest lreq;
      lreq.objects = res;
      cur_dec2 = cur_dec2.slots.empty()
                     ? flyx::plan::build_pool_layout(m2, lreq)
                     : flyx::plan::update_pool_layout(m2, lreq, &cur_dec2, rt2.stream_arena_mapped_bytes());
      EXPECT(cur_dec2.valid);
      auto fl = flyx::plan::flatten_resource_plan(m2, wr, rq, 0, nullptr, &wp, nullptr, &cur_dec2);
      publish_flat(rt2, fl);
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
  for (bool use_wc : {false, true}) {
    HostTransferEngine eng([&](int64_t d) { accounted.fetch_add(d, std::memory_order_relaxed); }, use_wc);
    EXPECT(eng.write_combined_enabled() == use_wc);

    // 1. Directional separation: pass_stage_buf_ is H2D-only -> H2D may borrow it, D2H MUST NEVER borrow it.
    uint8_t* stage_buf = eng.allocate_pass_stage_ring(size_t(8) << 20);
    EXPECT(stage_buf != nullptr);
    EXPECT(eng.pass_stage_bytes() == (size_t(8) << 20));
    EXPECT(accounted.load() == int64_t(eng.total_accounted_pinned_bytes()));

    const size_t h2d_cap = size_t(4) << 20;
    uint8_t* h2d_borrowed = stage_buf;
    {
      auto cached = eng.lease_staging(h2d_cap);
      EXPECT(cached && cached.data() != stage_buf && cached.bytes() >= h2d_cap);
    }

    // 2. Multi-chunk Write-Combining H2D (37 MiB > 2 x 16 MiB ring slots) -> GPU -> cached D2H bit-exact CRC32.
    const size_t kBytes = (size_t(37) << 20) + 12345u;
    std::vector<uint8_t> src(kBytes), dst(kBytes, 0);
    for (size_t i = 0; i < kBytes; ++i) src[i] = uint8_t((i * 131u + 17u) & 0xFFu);

    uint8_t* dev_buf = nullptr;
    CK(cudaMalloc(reinterpret_cast<void**>(&dev_buf), kBytes));
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      auto upload = copy_h2d_host_aware(eng, dev_buf, src.data(), HostTier::pageable, kBytes, stream);
      EXPECT(upload.source_released);
      const auto original = src;
      std::fill(src.begin(), src.end(), 0);
      auto download = copy_d2h_host_aware(eng, dst.data(), HostTier::pageable, dev_buf, kBytes, stream);
      EXPECT(download.source_released && download.destination_ready);
      EXPECT(accounted.load() == int64_t(eng.total_accounted_pinned_bytes()));
      src = original;
      EXPECT(std::memcmp(src.data(), dst.data(), kBytes) == 0);

      // Reuse both slots and drain a short tail. Give each chunk a different pattern to catch stale slots.
      const size_t n = h2d_cap + h2d_cap / 2 + 37;
      for (size_t i = 0; i < n; ++i) src[i] ^= uint8_t(1 + i / (h2d_cap / 2));
      size_t copied = 0;
      auto copy = [&](uint8_t* d, const uint8_t* s, size_t len) {
        std::memcpy(d, s, len);
        copied += len;
      };
      EXPECT(host_copy::copy_staged<cudaMemcpyHostToDevice>(dev_buf, src.data(), n, stream, h2d_borrowed,
                                                             h2d_cap, {}).destination_ready);
      {
        auto cached = eng.lease_staging(h2d_cap);
        EXPECT(host_copy::copy_staged<cudaMemcpyDeviceToHost>(dst.data(), dev_buf, n, stream, cached.data(),
                                                               h2d_cap, copy).destination_ready);
      }
      EXPECT(copied == n && std::memcmp(src.data(), dst.data(), n) == 0);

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
      EXPECT(copy_d2h_host_aware(eng, dst.data(), HostTier::pageable, dev_buf, kAsyncBytes, stream).destination_ready);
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
  // Default constructor disables write-combining (cached pinned memory avoids PAT attribute flips on alloc/free).
  {
    HostTransferEngine eng_default;
    EXPECT(!eng_default.write_combined_enabled());
  }
  // All pinned allocations released cleanly back to zero on ~HostTransferEngine().
  EXPECT(accounted.load() == 0);
}

// Ring growth, cancellation and an exact round trip even with no transient pinned allowance.
void test_host_transfer_low_pin_fallback() {
  constexpr size_t kMiB = size_t(1) << 20;
  std::atomic<int64_t> accounted{0};
  {
    HostTransferEngine eng([&](int64_t d) { accounted.fetch_add(d, std::memory_order_relaxed); });
    eng.set_transient_pin_limit(0);
    EXPECT(eng.transient_pin_limit() == 0);

    const size_t kBytes = 37 * kMiB + 4321u;
    std::vector<uint8_t> src(kBytes), dst(kBytes, 0);
    for (size_t i = 0; i < kBytes; ++i) src[i] = uint8_t((i * 151u + 7u) & 0xFFu);
    uint8_t* dev = nullptr;
    CK(cudaMalloc(reinterpret_cast<void**>(&dev), kBytes));
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto read_back = [&] {
      std::fill(dst.begin(), dst.end(), 0);
      CK(cudaMemcpy(dst.data(), dev, kBytes, cudaMemcpyDeviceToHost));
    };
    try {
      // 1. No budget: ring without a slot, lease empty -> the driver's path. Pageable H2D and D2H stay exact.
      const auto up = copy_h2d_host_aware(eng, dev, src.data(), HostTier::pageable, kBytes, stream);
      EXPECT(up.source_released);
      CK(cudaStreamSynchronize(stream));
      read_back();
      EXPECT(std::memcmp(src.data(), dst.data(), kBytes) == 0);
      std::fill(dst.begin(), dst.end(), 0);
      const auto down = copy_d2h_host_aware(eng, dst.data(), HostTier::pageable, dev, kBytes, stream);
      EXPECT(down.destination_ready);
      EXPECT(std::memcmp(src.data(), dst.data(), kBytes) == 0);
      CK(cudaMemsetAsync(dev, 0, kBytes, stream));
      eng.copy_pageable_h2d(dev, src.data(), kBytes, stream, /*parallel=*/true);  // must not throw
      CK(cudaStreamSynchronize(stream));
      read_back();
      EXPECT(std::memcmp(src.data(), dst.data(), kBytes) == 0);
      EXPECT(eng.wc_ring_slots() == 0);
      EXPECT(eng.transient_pinned_bytes() == 0);
      EXPECT(eng.transient_bounce_bytes() == 0);
      EXPECT(eng.total_accounted_pinned_bytes() == 0);
      EXPECT(accounted.load() == 0);
      {
        const StagingStats st = eng.staging_stats();
        EXPECT(st.unstaged(StagingFallback::pin_limit) == 3 * uint64_t(kBytes));
        EXPECT(st.total_unstaged_bytes() == 3 * uint64_t(kBytes));
        EXPECT(st.ring_redirect_bytes == 2 * uint64_t(kBytes));  // the host-aware H2D and copy_pageable_h2d
        EXPECT(st.peak_transient_bytes == 0);
      }
      EXPECT(throws_type<OutOfHostMemory>([&] { (void)eng.ensure_wb_bounce_slot(0, kMiB); }));

      // The fallback still asks before_chunk between chunks (tail preload's cancel): stop after the first one.
      CK(cudaMemsetAsync(dev, 0, kBytes, stream));
      int asked = 0;
      eng.copy_pageable_h2d(dev, src.data(), kBytes, stream, /*parallel=*/true, [&] { return asked++ == 0; });
      CK(cudaStreamSynchronize(stream));
      read_back();
      const size_t first = HostTransferEngine::kWcRingChunkBytes;
      EXPECT(asked == 2);
      EXPECT(std::memcmp(src.data(), dst.data(), first) == 0);
      EXPECT(std::all_of(dst.begin() + ptrdiff_t(first), dst.end(), [](uint8_t v) { return v == 0; }));

      // 2. Room for one ring slot: the ring runs on it alone, exact across 3 chunks; the lease finds no room.
      eng.reset_staging_stats();
      eng.set_transient_pin_limit(HostTransferEngine::kWcRingChunkBytes);
      CK(cudaMemsetAsync(dev, 0, kBytes, stream));
      eng.copy_pageable_h2d(dev, src.data(), kBytes, stream, /*parallel=*/true);
      CK(cudaStreamSynchronize(stream));
      read_back();
      EXPECT(std::memcmp(src.data(), dst.data(), kBytes) == 0);
      EXPECT(eng.wc_ring_slots() == 1);
      EXPECT(eng.transient_pinned_bytes() == HostTransferEngine::kWcRingChunkBytes);
      std::fill(dst.begin(), dst.end(), 0);
      EXPECT(copy_d2h_host_aware(eng, dst.data(), HostTier::pageable, dev, kBytes, stream).destination_ready);
      EXPECT(std::memcmp(src.data(), dst.data(), kBytes) == 0);
      EXPECT(eng.staging_stats().unstaged(StagingFallback::pin_limit) == uint64_t(kBytes));
      EXPECT(eng.transient_pinned_bytes() <= eng.transient_pin_limit());

      // 3. The H2D ring owns the entire allowance. The D2H worker must make progress without a slot.
      int device = 0;
      CK(cudaGetDevice(&device));
      std::vector<uint8_t> evicted(20 * kMiB + 77u, 0);
      std::atomic<int> host_done{0};
      D2hRing::Job job;
      CudaEvent done;
      done.create();
      std::atomic<int> recorded{0};
      job.read = done;
      job.on_recorded = [&] { ++recorded; };
      job.src = dev;
      job.dst = evicted.data();
      job.bytes = evicted.size();
      job.on_done = [&] { host_done.fetch_add(1, std::memory_order_relaxed); };
      std::vector<D2hRing::Job> jobs;
      jobs.push_back(std::move(job));
      eng.d2h_ring().submit(device, stream, std::move(jobs));
      eng.d2h_ring().drain();
      EXPECT(host_done.load() == 1);
      EXPECT(std::memcmp(evicted.data(), src.data(), evicted.size()) == 0);
      EXPECT(recorded.load() == 1);
      CK(cudaEventSynchronize(done));
      EXPECT(eng.d2h_ring().bytes() == 0);
      EXPECT(eng.transient_pinned_bytes() == eng.transient_pin_limit());
      EXPECT(eng.staging_stats().unstaged(StagingFallback::pin_limit) == kBytes + evicted.size());
      eng.d2h_ring().release();
      EXPECT(eng.transient_pinned_bytes() == HostTransferEngine::kWcRingChunkBytes);

      // 4. A raised limit lets the ring grow to all its slots on the next copy.
      eng.set_transient_pin_limit(TransientPinBudget::kUnlimited);
      CK(cudaMemsetAsync(dev, 0, kBytes, stream));
      eng.copy_pageable_h2d(dev, src.data(), kBytes, stream, /*parallel=*/true);
      CK(cudaStreamSynchronize(stream));
      read_back();
      EXPECT(std::memcmp(src.data(), dst.data(), kBytes) == 0);
      EXPECT(eng.wc_ring_slots() == HostTransferEngine::kWcRingSlots);
      EXPECT(accounted.load() == int64_t(eng.total_accounted_pinned_bytes()));
      eng.release_wc_ring();
      EXPECT(eng.transient_pinned_bytes() == 0);
    } catch (...) {
      (void)cudaStreamDestroy(stream);
      (void)cudaFree(dev);
      throw;
    }
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(dev));
  }
  EXPECT(accounted.load() == 0);
}

// A page-locked allocation the driver refuses as already mapped (Windows: its next ones, at the address it picks
// again, are refused the same way) is pages of the engine's own, registered: a pass's staging ring carries bytes to
// the device and back exactly, its pages go back with it, pages refused at their address too are set aside for
// others, and with neither to be had a ring is refused as host memory while a transient buffer is done without.
// Only memory the host does not have counts as a failed pinned allocation; a refused address does not.
void test_host_transfer_refused_address() {
  constexpr size_t kMiB = size_t(1) << 20;
  constexpr int kEveryCall = 1 << 20;
  struct AskTheDriverAgain {
    ~AskTheDriverAgain() {
      HostTransferEngine::pinned_alloc_fault_for_test(0, 0);
      HostTransferEngine::host_register_fault_for_test(0, 0);
    }
  } ask_the_driver_again;
  auto known_to_cuda = [](const void* p) {
    cudaPointerAttributes a{};
    const cudaError_t e = cudaPointerGetAttributes(&a, p);
    (void)cudaGetLastError();
    return e == cudaSuccess && a.type != cudaMemoryTypeUnregistered;
  };
  const std::string already_mapped = "(" + std::to_string(int(cudaErrorAlreadyMapped)) + ")";
  std::atomic<int64_t> accounted{0};
  for (bool use_wc : {false, true}) {
    HostTransferEngine eng([&](int64_t d) { accounted.fetch_add(d, std::memory_order_relaxed); }, use_wc);
    const size_t kRing = 24 * kMiB + 1000u;  // not whole pages
    std::vector<uint8_t> src(kRing), back(kRing, 0);
    for (size_t i = 0; i < kRing; ++i) src[i] = uint8_t((i * 167u + 29u) & 0xFFu);
    uint8_t* dev = nullptr;
    CK(cudaMalloc(reinterpret_cast<void**>(&dev), kRing));
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
      // 1. The ring's address refused: registered pages, which the driver copies from and to as it does its own.
      HostTransferEngine::pinned_alloc_fault_for_test(cudaErrorAlreadyMapped, 1);
      uint8_t* ring = eng.allocate_pass_stage_ring(kRing);
      EXPECT(ring != nullptr && eng.pass_stage_bytes() == kRing && eng.own_pinned_buffers_for_test() == 1);
      EXPECT(known_to_cuda(ring));
      EXPECT(accounted.load() == int64_t(kRing) && eng.total_accounted_pinned_bytes() == kRing);
      std::memcpy(ring, src.data(), kRing);
      CK(cudaMemcpyAsync(dev, ring, kRing, cudaMemcpyHostToDevice, stream));
      CK(cudaStreamSynchronize(stream));
      CK(cudaMemcpy(back.data(), dev, kRing, cudaMemcpyDeviceToHost));
      EXPECT(std::memcmp(src.data(), back.data(), kRing) == 0);
      std::memset(ring, 0, kRing);
      CK(cudaMemcpyAsync(ring, dev, kRing, cudaMemcpyDeviceToHost, stream));
      CK(cudaStreamSynchronize(stream));
      EXPECT(std::memcmp(src.data(), ring, kRing) == 0);
      EXPECT(eng.allocate_pass_stage_ring(kRing) == ring);  // the ring kept: nothing asked of the driver
      eng.release_pass_stage_ring();
      EXPECT(eng.own_pinned_buffers_for_test() == 0 && accounted.load() == 0 && !known_to_cuda(ring));

      // 2. The pages' address refused too: set aside, the ring registered at another.
      HostTransferEngine::pinned_alloc_fault_for_test(cudaErrorAlreadyMapped, 1);
      HostTransferEngine::host_register_fault_for_test(cudaErrorAlreadyMapped, 1);
      ring = eng.allocate_pass_stage_ring(kRing);
      EXPECT(ring != nullptr && eng.own_pinned_buffers_for_test() == 1 && known_to_cuda(ring));
      eng.release_pass_stage_ring();
      EXPECT(eng.own_pinned_buffers_for_test() == 0 && accounted.load() == 0);
      EXPECT(eng.staging_stats().pin_alloc_failures == 0);

      // 3. Neither to be had (no memory for the pages, or every address refused): the ring refused as host memory,
      // saying both answers, nothing left behind.  Memory refused counts as a failed pinned allocation; addresses
      // refused do not.
      for (const cudaError_t registered : {cudaErrorMemoryAllocation, cudaErrorAlreadyMapped}) {
        const uint64_t failures = eng.staging_stats().pin_alloc_failures;
        HostTransferEngine::pinned_alloc_fault_for_test(cudaErrorAlreadyMapped, 1);
        HostTransferEngine::host_register_fault_for_test(registered, kEveryCall);
        std::string why;
        try {
          (void)eng.allocate_pass_stage_ring(kRing);
        } catch (const OutOfHostMemory& e) {
          why = e.what();
        }
        HostTransferEngine::host_register_fault_for_test(0, 0);
        const size_t said_allocated = why.find("allocated, ");
        const size_t said_registered = why.find("; registered, ");
        EXPECT(said_allocated != std::string::npos && said_registered != std::string::npos &&
               why.find(already_mapped, said_allocated) < said_registered &&
               why.find("(" + std::to_string(int(registered)) + ")", said_registered) != std::string::npos);
        EXPECT(eng.pass_stage_buf() == nullptr && eng.own_pinned_buffers_for_test() == 0 && accounted.load() == 0);
        const uint64_t counted = eng.staging_stats().pin_alloc_failures - failures;
        EXPECT(counted == (registered == cudaErrorMemoryAllocation ? 1u : 0u));
      }
      // Every address was refused: under this limit no more are set aside, and the next ring whose allocation is
      // refused as already mapped is refused at once, though the driver would register pages now.  Under a new limit
      // the pages are tried again.
      HostTransferEngine::pinned_alloc_fault_for_test(cudaErrorAlreadyMapped, 1);
      std::string at_once;
      try {
        (void)eng.allocate_pass_stage_ring(kRing);
      } catch (const OutOfHostMemory& e) {
        at_once = e.what();
      }
      EXPECT(at_once.find(already_mapped) != std::string::npos && at_once.find("registered, ") == std::string::npos);
      EXPECT(eng.pass_stage_buf() == nullptr && eng.own_pinned_buffers_for_test() == 0 && accounted.load() == 0);
      eng.set_transient_pin_limit(TransientPinBudget::kUnlimited);
      HostTransferEngine::pinned_alloc_fault_for_test(cudaErrorAlreadyMapped, 1);
      ring = eng.allocate_pass_stage_ring(kRing);
      EXPECT(ring != nullptr && eng.own_pinned_buffers_for_test() == 1);
      eng.release_pass_stage_ring();
      // Another answer to the registration is an error as any other, not a refusal.
      HostTransferEngine::pinned_alloc_fault_for_test(cudaErrorAlreadyMapped, 1);
      HostTransferEngine::host_register_fault_for_test(cudaErrorInvalidValue, 1);
      bool as_host_memory = false, as_error = false;
      try {
        (void)eng.allocate_pass_stage_ring(kRing);
      } catch (const OutOfHostMemory&) {
        as_host_memory = true;
      } catch (const CudaError&) {
        as_error = true;
      }
      EXPECT(as_error && !as_host_memory && eng.own_pinned_buffers_for_test() == 0 && accounted.load() == 0);
      // A ring the driver has no memory for is the host's shortage too (not the device's): no pages tried.
      const uint64_t before_short = eng.staging_stats().pin_alloc_failures;
      HostTransferEngine::pinned_alloc_fault_for_test(cudaErrorMemoryAllocation, 2);
      EXPECT(throws_type<OutOfHostMemory>([&] { (void)eng.allocate_pass_stage_ring(kRing); }));
      HostTransferEngine::pinned_alloc_fault_for_test(0, 0);
      EXPECT(eng.own_pinned_buffers_for_test() == 0 && accounted.load() == 0);
      EXPECT(eng.staging_stats().pin_alloc_failures == before_short + 1);
      ring = eng.allocate_pass_stage_ring(kRing);
      EXPECT(ring != nullptr && eng.own_pinned_buffers_for_test() == 0 && known_to_cuda(ring));
      eng.release_pass_stage_ring();

      // 4. A transient buffer (the staging lease): registered pages the same way, and with neither to be had the
      // copy goes without staging, exact.
      HostTransferEngine::pinned_alloc_fault_for_test(cudaErrorAlreadyMapped, 1);
      {
        auto lease = eng.lease_staging(4 * kMiB);
        EXPECT(lease && eng.own_pinned_buffers_for_test() == 1 && known_to_cuda(lease.data()));
      }
      eng.release_transient_bounces();
      EXPECT(eng.own_pinned_buffers_for_test() == 0 && eng.transient_pinned_bytes() == 0 && accounted.load() == 0);
      eng.reset_staging_stats();
      HostTransferEngine::pinned_alloc_fault_for_test(cudaErrorAlreadyMapped, kEveryCall);
      HostTransferEngine::host_register_fault_for_test(cudaErrorMemoryAllocation, kEveryCall);
      {
        auto lease = eng.lease_staging(4 * kMiB);
        EXPECT(!lease && lease.fallback_reason() == StagingFallback::pin_alloc_failed);
      }
      CK(cudaMemsetAsync(dev, 0, kRing, stream));
      EXPECT(copy_h2d_host_aware(eng, dev, src.data(), HostTier::pageable, kRing, stream).source_released);
      CK(cudaStreamSynchronize(stream));
      HostTransferEngine::pinned_alloc_fault_for_test(0, 0);
      HostTransferEngine::host_register_fault_for_test(0, 0);
      CK(cudaMemcpy(back.data(), dev, kRing, cudaMemcpyDeviceToHost));
      EXPECT(std::memcmp(src.data(), back.data(), kRing) == 0);
      EXPECT(eng.staging_stats().pin_alloc_failures > 0 && eng.transient_pinned_bytes() == 0);
      EXPECT(eng.own_pinned_buffers_for_test() == 0 && accounted.load() == 0);
    } catch (...) {
      (void)cudaStreamDestroy(stream);
      (void)cudaFree(dev);
      throw;
    }
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(dev));
  }
  EXPECT(accounted.load() == 0);
}

// PR4: the staging lease never waits for itself and never waits without bound. A thread holding the lease that
// copies again (a relocation cycle's copy) gets an empty lease at once and copies unstaged; release_transient_bounces
// from the holder frees nothing it still uses; a copy while another thread holds the lease finishes unstaged after the
// bounded wait while that thread still holds it. No clock is read: a broken bound hangs instead of passing.
void test_host_transfer_lease_reentrant_and_bounded() {
  constexpr size_t kMiB = size_t(1) << 20;
  HostTransferEngine eng;
  const size_t kBytes = 3 * kMiB + 99u;
  std::vector<uint8_t> src(kBytes), dst(kBytes, 0);
  for (size_t i = 0; i < kBytes; ++i) src[i] = uint8_t((i * 29u + 3u) & 0xFFu);
  uint8_t* dev = nullptr;
  CK(cudaMalloc(reinterpret_cast<void**>(&dev), kBytes));
  CK(cudaMemcpy(dev, src.data(), kBytes, cudaMemcpyHostToDevice));
  cudaStream_t stream = nullptr;
  CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  try {
    {
      auto held = eng.lease_staging(kMiB);
      EXPECT(bool(held));
      EXPECT(eng.staging_lease_held_by_this_thread());
      const size_t held_bytes = eng.transient_bounce_bytes();
      auto again = eng.lease_staging(kMiB);
      EXPECT(!again && again.fallback_reason() == StagingFallback::lease_reentrant);
      EXPECT(copy_d2h_host_aware(eng, dst.data(), HostTier::pageable, dev, kBytes, stream).destination_ready);
      EXPECT(std::memcmp(src.data(), dst.data(), kBytes) == 0);
      EXPECT(eng.staging_stats().unstaged(StagingFallback::lease_reentrant) == uint64_t(kBytes));
      eng.release_transient_bounces();  // the holder's own buffer stays
      EXPECT(eng.transient_bounce_bytes() == held_bytes && held_bytes == held.bytes());
      std::memset(held.data(), 0x5A, held.bytes());  // still ours to write
    }
    EXPECT(!eng.staging_lease_held_by_this_thread());

    std::mutex mu;
    std::condition_variable cv;
    bool holding = false, got = false, let_go = false;
    std::thread holder([&] {
      auto lease = eng.lease_staging(kMiB);
      std::unique_lock<std::mutex> lk(mu);
      got = bool(lease);
      holding = true;
      cv.notify_all();
      cv.wait(lk, [&] { return let_go; });
    });
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return holding; });
    }
    EXPECT(got);
    std::fill(dst.begin(), dst.end(), 0);
    EXPECT(copy_d2h_host_aware(eng, dst.data(), HostTier::pageable, dev, kBytes, stream).destination_ready);
    EXPECT(std::memcmp(src.data(), dst.data(), kBytes) == 0);
    {
      std::lock_guard<std::mutex> lk(mu);
      EXPECT(!let_go);  // the copy finished while the other thread still held the lease
      let_go = true;
    }
    cv.notify_all();
    holder.join();
    const StagingStats st = eng.staging_stats();
    EXPECT(st.unstaged(StagingFallback::lease_contended) == uint64_t(kBytes));
    EXPECT(st.lease_waits >= 1 && st.lease_wait_ns > 0);
    auto after = eng.lease_staging(kMiB);
    EXPECT(bool(after));
  } catch (...) {
    (void)cudaStreamDestroy(stream);
    (void)cudaFree(dev);
    throw;
  }
  CK(cudaStreamDestroy(stream));
  CK(cudaFree(dev));
}

// PR4: an H2D ring slot is overwritten only after the DMA that read it completed, whichever stream queued that DMA.
// Stream A's copies wait behind a slow kernel; stream B's copy through the same slots must wait for them, and A's
// destination still gets A's bytes although A's source was overwritten right after its copy returned.
void test_host_transfer_ring_reuse_across_streams() {
  constexpr size_t kMiB = size_t(1) << 20;
  HostTransferEngine eng;
  // Exactly one chunk a slot: A's copy never waits on itself, so the first wait is B's on A's DMA.
  const size_t kBytes = size_t(HostTransferEngine::kWcRingSlots) * HostTransferEngine::kWcRingChunkBytes;
  std::vector<uint8_t> src_a(kBytes), src_b(kBytes), want_a(kBytes), got(kBytes);
  for (size_t i = 0; i < kBytes; ++i) {
    src_a[i] = uint8_t((i * 7u + 1u) & 0xFFu);
    src_b[i] = uint8_t((i * 13u + 5u) & 0xFFu);
  }
  want_a = src_a;
  uint8_t *dev_a = nullptr, *dev_b = nullptr;
  uint32_t* spin = nullptr;
  CK(cudaMalloc(reinterpret_cast<void**>(&dev_a), kBytes));
  CK(cudaMalloc(reinterpret_cast<void**>(&dev_b), kBytes));
  CK(cudaMalloc(reinterpret_cast<void**>(&spin), 256 * sizeof(uint32_t)));
  cudaStream_t a = nullptr, b = nullptr;
  CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
  CK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
  try {
    eng.ensure_wc_ring();
    EXPECT(eng.wc_ring_slots() == HostTransferEngine::kWcRingSlots);
    CK(launch_slow_add_u32(spin, spin, 256, 1u, /*delay_cycles=*/400000000ull, a));
    eng.copy_pageable_h2d(dev_a, src_a.data(), kBytes, a, /*parallel=*/true);
    std::fill(src_a.begin(), src_a.end(), 0xEE);  // consumed at return
    eng.copy_pageable_h2d(dev_b, src_b.data(), kBytes, b, /*parallel=*/true);
    CK(cudaStreamSynchronize(a));
    CK(cudaStreamSynchronize(b));
    EXPECT(eng.staging_stats().ring_slot_waits >= 1);
    CK(cudaMemcpy(got.data(), dev_a, kBytes, cudaMemcpyDeviceToHost));
    EXPECT(std::memcmp(got.data(), want_a.data(), kBytes) == 0);
    CK(cudaMemcpy(got.data(), dev_b, kBytes, cudaMemcpyDeviceToHost));
    EXPECT(std::memcmp(got.data(), src_b.data(), kBytes) == 0);
    // Releasing the ring with no DMA pending and copying again starts from an empty ring.
    eng.release_wc_ring();
    EXPECT(eng.wc_ring_slots() == 0 && eng.transient_pinned_bytes() == 0);
    eng.copy_pageable_h2d(dev_a, src_b.data(), kMiB, a, /*parallel=*/false);
    CK(cudaStreamSynchronize(a));
    CK(cudaMemcpy(got.data(), dev_a, kMiB, cudaMemcpyDeviceToHost));
    EXPECT(std::memcmp(got.data(), src_b.data(), kMiB) == 0);
  } catch (...) {
    (void)cudaStreamSynchronize(a);
    (void)cudaStreamSynchronize(b);
    (void)cudaStreamDestroy(a);
    (void)cudaStreamDestroy(b);
    (void)cudaFree(dev_a);
    (void)cudaFree(dev_b);
    (void)cudaFree(spin);
    throw;
  }
  CK(cudaStreamDestroy(a));
  CK(cudaStreamDestroy(b));
  CK(cudaFree(dev_a));
  CK(cudaFree(dev_b));
  CK(cudaFree(spin));
}

// A pass aborted while a pageable write-back still sits in its pinned bounce lands it in host memory before the
// bounce is freed (the bounce may hold the range's only copy), and the range ends host-valid and clean.
void test_abort_pass_commits_bounced_write_back() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  ObjectDesc d;
  d.name = "row_result_pageable";
  d.kind = ObjectClass::expert_group;
  d.va_bytes = g;
  d.logical_bytes = g;
  d.planned_host_tier = HostTier::pageable;
  const int o = table.add_object(d);
  table.ensure_host_backing(o, g, HostTier::pageable);
  auto* host = reinterpret_cast<uint32_t*>(table.get(o).host_ptr());
  EXPECT(host != nullptr);
  if (!host) return;
  std::memset(host, 0, g);
  table.add_host_valid_range(o, 0, g);
  EXPECT(table.get(o).host_tier == HostTier::pageable);

  CudaStream compute;
  compute.create();
  StepExecutor exec(table);
  StepLists lists;
  lists.pull_ahead = 1;
  StepEntry s0;
  s0.allocate.push_back({o, 0, g, 0});
  s0.write_back.push_back({o, 0, g, 0});
  lists.steps = {s0, StepEntry{}, StepEntry{}};
  exec.start_pass(lists, compute);
  exec.begin_step(0);
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.current_device_ptr(o, 0, g)), g / sizeof(uint32_t),
                     0xC0DE0000u, compute));
  table.mark_dirty(o, true);
  exec.end_step(0);    // queues the D2H into slot 0's bounce
  exec.begin_step(1);  // slot 1: slot 0's write-back is still pending
  exec.abort_pass();
  EXPECT(exec.state() == PassState::Idle);
  bool exact = true;
  for (size_t w = 0; w < g / sizeof(uint32_t) && exact; ++w) exact = host[w] == 0xC0DE0000u + uint32_t(w);
  EXPECT(exact);
  EXPECT(table.get(o).host_range_valid(0, g));
  EXPECT(!table.get(o).is_dirty());
  EXPECT(table.get(o).mapped_bytes() == 0);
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
  place_flat(rt, flat_load);
  auto flat_dec = flyx::plan::flatten_resource_plan(m, wr, req_dec, 0, nullptr, &wp);
  rt.enter_decode(*flat_dec.c_pass());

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

    // A prompt pass's rows [40, 46) from their ring cells to the home (attention.cpp's qsa_copy on the copy stream).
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
// entry of the pool's valid contents whose span overlaps that range, so a subsequent phase=1 publish never
// mistakes overwritten bytes for valid resident contents of the earlier object.
void test_mark_pool_contents_valid_invalidates_overlaps() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  ObjectTable& tbl = rt.objects();
  const size_t gran = tbl.granule();
  tbl.arena().reserve(4 * gran);
  tbl.arena().ensure(4 * gran);

  auto add_exp = [&](const char* name, int part, size_t bytes) {
    ObjectDesc d;
    d.name = name;
    d.kind = ObjectClass::expert_group;
    d.owner_kind = FLYX_RES_OWNER_LAYER;
    d.owner_index = 0;
    d.part = part;
    d.va_bytes = bytes;
    d.logical_bytes = bytes;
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

  // Unbind A and B (simulating phase-0 retirement while leaving the pool's contents valid), then mark C valid at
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
  place_flat(rt, flat_load);
  auto flat_dec = flyx::plan::flatten_resource_plan(m, wr, req_dec, 0, nullptr, &wp);
  rt.enter_decode(*flat_dec.c_pass());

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
    s.paged_strata = {kNh, kNkv, kHd};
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
  EXPECT(a.kv[0].kq != nullptr && a.paged_strata_mem.data() != nullptr);
  EXPECT(a.strata_rows == bm.round_rows && b.strata_rows == bm.round_rows);
  EXPECT(a.paged_strata_mem.asked_bytes() > 0 && b.paged_strata_mem.asked_bytes() == a.paged_strata_mem.asked_bytes());
  // Again at the same rows (the next batch round): nothing reallocated.
  const void* held = a.paged_strata_mem.data();
  sync_paged_kv_pointers(&bm, &a, /*materialize_draft=*/true, /*want_rows=*/2);
  EXPECT(a.paged_strata_mem.data() == held && a.strata_rows == bm.round_rows);

  // The batch's sum (2 + 1 rows) past round_rows: a scratch larger than the dry size holds.
  sync_paged_kv_pointers(&bm, &summed, /*materialize_draft=*/true, /*want_rows=*/3);
  EXPECT(summed.strata_rows == 3 && summed.paged_strata_mem.asked_bytes() > a.paged_strata_mem.asked_bytes());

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
  publish_flat(rt, flat);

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
  EXPECT(!rt.executor().in_pass() && !rt.has_direct_kv_holds());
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
  publish_flat(rt, flat);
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
  CK(cudaMemcpyAsync(rt.objects().get(k).fixed_device_ptr(), want.data(), want.size(), cudaMemcpyHostToDevice, st));
  CK(cudaStreamSynchronize(st));

  publish_flat(rt, flat, /*preserve_resident_kv=*/true);
  const ObjectRecord& rec = rt.objects().get(k);
  EXPECT(!rt.has_direct_kv_holds());
  EXPECT(rec.host_range_valid(0, data));
  EXPECT(rec.host_range_valid(data, scales));  // v14 saved [0, data) alone
  EXPECT(rec.host_ptr() != nullptr && std::memcmp(rec.host_ptr(), want.data(), want.size()) == 0);
  // Past the planes held: never mapped, never written, not claimed valid.
  EXPECT(!rec.host_range_valid(data + scales, 1));
  CK(cudaStreamDestroy(st));
  rt.clear();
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
  publish_flat(rt, flat);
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
  CK(cudaMemcpy(got_data.data(), objs.get(k).fixed_device_ptr(), data, cudaMemcpyDeviceToHost));
  EXPECT(got_data == want_data);
  EXPECT(!objs.get(k).host_range_valid(0, data));
  EXPECT(objs.get(k).host_range_valid(data, scales));

  rt.ensure_direct_span(k, data, scales, st, /*zero=*/false);
  CK(cudaStreamSynchronize(st));
  std::vector<uint8_t> got_scales(scales, 0);
  CK(cudaMemcpy(got_scales.data(), objs.get(k).fixed_device_ptr() + data, scales, cudaMemcpyDeviceToHost));
  EXPECT(got_scales == want_scales);
  EXPECT(objs.get(k).host_valid.empty());

  CK(cudaStreamDestroy(st));
  rt.clear();
}

// Several sessions' sequences run on direct holds between two publishes (prompt passes on the bound decode layout).  A
// sequence that ends gives back its own and no other's, whichever ran last: its session's objects are the next
// session's, whose pages a hold left behind would unmap at the next publish (a restored conversation that answered from
// pages no one had written), and another session's K/V is on its holds still.  The publish saves every sequence's.
void test_direct_kv_holds_leave_with_their_sequence() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule(), few = g / 128;  // a hold of a few positions maps a whole granule
  const auto plan = [&](uint64_t session, uint64_t key) {
    flyx::plan::FlatResourcePlan flat;
    hand_add_object(flat, "K/V visit 0 (L0) K", FLYX_RES_OBJ_KV_EXACT, key, 4 * g, /*resident=*/1, /*persistent=*/1);
    flat.objects[0].keep = uint8_t(FLYX_RES_KEEP_RESIDENT);
    flat.resident_spans.push_back(flyx_res_piece{0, 0, uint64_t(g), 0, 0});
    hand_step(flat, {}, {}, {}, {});
    hand_finish(flat, /*pull_ahead=*/1, /*max_workspace=*/0, /*stream_arena_bytes=*/0, /*phase=*/1u);
    flat.header.session_id = session;
    flat.rebind_pointers();
    return flat;
  };
  place_flat(rt, plan(0, 963));
  const int base = rt.find_object_by_key(963);
  EXPECT(base >= 0);
  if (base < 0) return;
  ObjectTable& objs = rt.objects();

  cudaStream_t st = nullptr;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  const auto pattern = [](size_t n, unsigned seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint8_t((i * 37u + seed * 11u + 3u) & 0xFFu);
    return v;
  };
  const auto write = [&](int object, const std::vector<uint8_t>& bytes) {
    CK(cudaMemcpy(objs.get(object).fixed_device_ptr(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
  };
  const auto on_device = [&](int object, const std::vector<uint8_t>& bytes) {
    if (!objs.get(object).device_range_mapped(0, bytes.size())) return false;
    std::vector<uint8_t> got(bytes.size());
    CK(cudaMemcpy(got.data(), objs.get(object).fixed_device_ptr(), got.size(), cudaMemcpyDeviceToHost));
    return got == bytes;
  };
  const auto pass = [&](const flyx_seq& seq, int object) {
    rt.use_direct_holds(object, &seq);
    rt.ensure_direct_range(object, few, st, /*zero=*/false);
    CK(cudaStreamSynchronize(st));
  };
  const auto end = [&](const flyx_seq& seq, uint64_t session) {
    rt.leave_direct_holds(&seq);
    rt.detach_session(session);
    EXPECT(!rt.uses_direct_holds(&seq));
  };
  const flyx_seq first, second, last;
  for (const uint64_t id : {1, 2, 3}) rt.attach_session(id);
  const int a = rt.session_object(1, base), b = rt.session_object(2, base), c = rt.session_object(3, base);
  const std::vector<uint8_t> kept = pattern(few, 2), restored = pattern(g, 4);

  // The one that ran last ends: the others' holds stay.
  pass(first, a);
  pass(second, b);
  pass(last, c);
  write(b, kept);
  end(last, 3);
  EXPECT(rt.uses_direct_holds(&first) && rt.uses_direct_holds(&second) && on_device(b, kept));

  // One that did not ends: the next session takes its object, commits it (commit_paged_kv) and restores a conversation
  // longer than the hold was, and the publish it joins the layout with leaves every byte.  The other's hold is saved.
  end(first, 1);
  rt.attach_session(4);
  const int next = rt.session_object(4, base);
  rt.attach_session(5);
  EXPECT((next == a && rt.session_object(5, base) == c) || (next == c && rt.session_object(5, base) == a));
  for (const int object : {a, c}) {
    EXPECT(rt.grow_resident_span(object, 0, g));
    write(object, restored);
  }
  publish_flat(rt, plan(4, objs.get(next).key), /*preserve_resident_kv=*/true);
  EXPECT(on_device(a, restored) && on_device(c, restored));
  const ObjectRecord& saved = objs.get(b);
  EXPECT(saved.host_range_valid(0, few) && std::memcmp(saved.host_ptr(), kept.data(), few) == 0);
  EXPECT(!rt.has_direct_kv_holds() && !rt.uses_direct_holds(&second));
  CK(cudaStreamDestroy(st));
  rt.clear();
}

// Unified Disk->Final skeleton loader (every CUDA open): verifies that opening a model in skeleton mode allocates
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
  sk_opts.options = "moe_nvfp4_rounds=q8,moe_situ=exact,expert_hybrid_wait_us=200000";
  CloseGuard sk_g{api, nullptr};
  const int sk_rc = api->open(&d, &sk_opts, &sk_g.m);
  if (sk_rc != 0 || !sk_g.m) {
    std::fprintf(stderr, "skeleton open failed rc=%d err=%s\n", sk_rc,
                 api->last_error ? api->last_error() : "(null)");
  }
  EXPECT(sk_rc == 0 && sk_g.m != nullptr);
  if (!sk_g.m) return;
  flyx_bmodel* ms = sk_g.m;
  EXPECT(ms->skeleton != nullptr);
  EXPECT(ms->cpu_execution != nullptr);
  EXPECT(ms->cpu_execution && ms->cpu_execution->max_k() == H && ms->cpu_execution->max_n() == 2 * I);
  // Skeleton plan_facts must already report bit-exact CPU order from described_experts metadata before Phase 2.
  {
    flyx_plan_facts pf{};
    EXPECT(api->plan_facts && api->plan_facts(ms, &pf) == 0);
    EXPECT(pf.exact_situ != 0 && pf.cpu_gpu_order != 0);
  }
  EXPECT(ms->bytes == 0);

  // 2. Open reference all-GPU-resident skeleton model to compare mixed-tier materialization byte-for-byte.
  flyx_open_options ref_opts{};
  CloseGuard lg_g{api, nullptr};
  const int lg_rc = api->open(&d, &ref_opts, &lg_g.m);
  if (lg_rc != 0 || !lg_g.m) {
    std::fprintf(stderr, "reference skeleton open failed rc=%d err=%s\n", lg_rc,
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

  // 3. reserve_resources on skeleton: VA reserve + exact packed bytes probe without materializing weights.
  auto flat_p3 = flyx::plan::flatten_resource_plan(man, wr, req, 0, nullptr, &wp, &arena);
  std::vector<uint64_t> probed_sk(man.objects.size(), 0);
  flyx_res_layout res_p3 = flat_p3.make_layout();
  res_p3.out_object_bytes = probed_sk.data();
  EXPECT(api->reserve_resources(ms, &res_p3) == 0);
  EXPECT(ms->skeleton != nullptr);  // still unmaterialized after reserve
  EXPECT(probed_sk[size_t(emb_oid)] >= tok_data.size() * 2);
  EXPECT(probed_sk[size_t(dense_oid)] > 0);
  for (int e = 0; e < E; ++e) EXPECT(probed_sk[size_t(exp_oids[e])] == grp_bytes);
  for (size_t i = 0; i < man.objects.size(); ++i)
    if (probed_sk[i] > 0) man.objects[i].bytes = probed_sk[i];
  for (auto& step : man.steps)
    for (auto& u : step.uses)
      if (u.object >= 0 && size_t(u.object) < probed_sk.size() && probed_sk[size_t(u.object)] > 0)
        u.bytes = probed_sk[size_t(u.object)];
  const auto wr_p2 = flyx::plan::walk(man, wp);
  EXPECT(wr_p2.valid);
  const auto arena_p2 = flyx::plan::plan_stream_arena(man, wp, wr_p2);
  EXPECT(arena_p2.valid);

  // 4. place_weights on both skeleton (Disk->Final materialize) and reference.
  auto flat_p2_sk = flyx::plan::flatten_resource_plan(man, wr_p2, req, 0, nullptr, &wp, &arena_p2);
  std::vector<uint64_t> post_sk(man.objects.size(), 0);
  flyx_res_layout lay_p2_sk = flat_p2_sk.make_layout();
  lay_p2_sk.out_object_bytes = post_sk.data();
  EXPECT(api->place_weights(ms, &lay_p2_sk) == 0);
  EXPECT(ms->skeleton == nullptr);
  EXPECT(ms->cpu_execution != nullptr);
  EXPECT(ms->cpu_execution && ms->cpu_execution->max_k() == H && ms->cpu_execution->max_n() == 2 * I);
  EXPECT(ms->paged_weights != nullptr);
  EXPECT(std::get<MoeBlock>(ms->blocks[1]).paged_group_experts == 1);
  for (size_t i = 0; i < man.objects.size(); ++i) EXPECT(post_sk[i] == probed_sk[i]);
  {
    flyx_plan_facts pf{};
    EXPECT(api->plan_facts && api->plan_facts(ms, &pf) == 0);
    EXPECT(pf.exact_situ != 0 && pf.cpu_gpu_order != 0);
    uint32_t caps[4] = {}, n_caps = 0;
    EXPECT(api->cold_layer_caps && api->cold_layer_caps(ms, caps, 4, &n_caps) == 0 && n_caps == 1);
    const uint32_t want_bits = FLYX_COLD_CAP_CPU_GATE_UP | FLYX_COLD_CAP_CPU_WHOLE | FLYX_COLD_CAP_CPU_EXACT;
    EXPECT((caps[0] & want_bits) == want_bits);
    // The same bound layer with squared-ReLU experts, on hidden rows (Nemotron-H's) or latent ones
    // (NemoChonk's): no CPU bit (the CPU's dots take SwiGLU and SiTU), so the planner hands none of them to the CPU
    // (tests/core/plan/cold_layer_caps_test.cpp); its mapped reads stay.
    MoeBlock& moe = std::get<MoeBlock>(ms->blocks[1]);
    const auto gpu_only = [&] {
      return api->cold_layer_caps(ms, caps, 4, &n_caps) == 0 && n_caps == 1 && (caps[0] & want_bits) == 0 &&
             (caps[0] & FLYX_COLD_CAP_GPU_MAPPED);
    };
    const auto act = moe.act.kind;
    moe.act.kind = FLYX_MOE_RELU2;
    EXPECT(gpu_only());
    moe.latent = H / 2;
    EXPECT(gpu_only());
    moe.act.kind = act;
    moe.latent = 0;
    EXPECT(!gpu_only());
  }

  // Materialize all objects as GPU-resident on the reference skeleton model.
  flyx::plan::WalkPlan wp_ref = flyx::plan::floor_plan(man);
  wp_ref.keep.assign(man.objects.size(), flyx::plan::Keep::resident);
  const auto wr_ref = flyx::plan::walk(man, wp_ref);
  EXPECT(wr_ref.valid);
  const auto arena_ref = flyx::plan::plan_stream_arena(man, wp_ref, wr_ref);
  EXPECT(arena_ref.valid);
  auto flat_p3_ref = flyx::plan::flatten_resource_plan(man, wr_ref, req, 0, nullptr, &wp_ref, &arena_ref);
  const flyx_res_layout res_p3_ref = flat_p3_ref.make_layout();
  EXPECT(api->reserve_resources(ml, &res_p3_ref) == 0);
  auto flat_p2_lg = flyx::plan::flatten_resource_plan(man, wr_ref, req, 0, nullptr, &wp_ref, &arena_ref);
  const flyx_res_layout lay_p2_lg = flat_p2_lg.make_layout();
  EXPECT(api->place_weights(ml, &lay_p2_lg) == 0);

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
    ok(api->enter_decode(ms, plan.c_pass()));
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
void test_paged_separate_gate_up(bool swap_groups) {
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
  // (no expert cache: a cached layer's rounds read its table alone, and the swaps below run the bank loop too)
  sk_opts.options = "moe_nvfp4_rounds=q8,moe_situ=exact,expert_hybrid_wait_us=200000,expert_cache=0";
  CloseGuard sk_g{api, nullptr};
  EXPECT(api->open(&d, &sk_opts, &sk_g.m) == 0 && sk_g.m != nullptr);
  if (!sk_g.m) return;
  flyx_bmodel* ms = sk_g.m;
  EXPECT(ms->skeleton != nullptr);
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
  wp.host_pageable[size_t(exp_oids[3])] = !swap_groups;
  const auto wr = flyx::plan::walk(man, wp);
  EXPECT(wr.valid);
  const auto arena = flyx::plan::plan_stream_arena(man, wp, wr);
  EXPECT(arena.valid);
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = 4;

  auto flat_p3 = flyx::plan::flatten_resource_plan(man, wr, req, 0, nullptr, &wp, &arena);
  std::vector<uint64_t> probed(man.objects.size(), 0);
  flyx_res_layout res_p3 = flat_p3.make_layout();
  res_p3.out_object_bytes = probed.data();
  EXPECT(api->reserve_resources(ms, &res_p3) == 0);
  for (size_t i = 0; i < man.objects.size(); ++i)
    if (probed[i] > 0) man.objects[i].bytes = probed[i];
  for (auto& step : man.steps)
    for (auto& u : step.uses)
      if (u.object >= 0 && size_t(u.object) < probed.size() && probed[size_t(u.object)] > 0)
        u.bytes = probed[size_t(u.object)];
  const auto wr_p2 = flyx::plan::walk(man, wp);
  EXPECT(wr_p2.valid);
  const auto arena_p2 = flyx::plan::plan_stream_arena(man, wp, wr_p2);
  EXPECT(arena_p2.valid);
  auto flat_p2 = flyx::plan::flatten_resource_plan(man, wr_p2, req, 0, nullptr, &wp, &arena_p2);
  const flyx_res_layout lay_p2 = flat_p2.make_layout();
  EXPECT(api->place_weights(ms, &lay_p2) == 0);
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
    ok(api->enter_decode(ms, plan.c_pass()));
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

  if (swap_groups) {
    // The round's graph reads the experts through the layer's table: a swap moves them under it.
    auto& moe = std::get<MoeBlock>(ms->blocks[1]);
    auto place = [&](int first) {
      wp.compute_target.assign(man.objects.size(), FLYX_RES_COMPUTE_GPU);
      for (int e = 0; e < E; ++e) {
        const size_t i = size_t(exp_oids[e]);
        const bool hot = e >= first && e < first + 2;
        wp.keep[i] = hot ? flyx::plan::Keep::resident : flyx::plan::Keep::host_read;
        if (!hot) wp.compute_target[i] = FLYX_RES_COMPUTE_GPU_HOST_READ;
      }
      auto walk = flyx::plan::walk(man, wp);
      EXPECT(walk.valid);
      auto plan = flyx::plan::flatten_resource_plan(man, walk, req, 0, nullptr, &wp);
      ok(api->enter_decode(ms, plan.c_pass()));
      EXPECT(!moe.paged_any_pageable_cold);
    };
    place(0);
    const auto table_first = run1(s_gpu.get(), 0, 0);  // at position 0
    const auto table_logits = run1(s_gpu.get(), 0, 0);  // at position 1, the same graph
    EXPECT(s_gpu->graph_stats.captured == 1);
    // A recapture can update the old executable or replace it. Either way the session
    // must own and charge exactly the current graph, even after repeated restarts.
    auto one_graph = [](const flyx_seq& seq) {
      return seq.graph.size() == 1 && seq.graph.begin()->second.exec &&
             seq.graph_held == seq.graph.begin()->second.bytes;
    };
    EXPECT(one_graph(*s_gpu));
    const auto* previous = moe.gate_up.q;
    place(2);
    EXPECT(previous != moe.gate_up.q);
    // Within a conversation (a rewind inside the rollback window) the graph outlives the swap.
    EXPECT(api->rewind(s_gpu.get(), 1, 0) == 1);
    EXPECT(run1(s_gpu.get(), 0, 0) == table_logits);
    EXPECT(s_gpu->graph_stats.captured == 1);
    // A restart with a publish since the capture captures every graph again, though no epoch moved (graph_restarted,
    // #431), the one captured at position 0 included: a rewind to 0, the swap's publish since.
    EXPECT(api->rewind(s_gpu.get(), 0, 0) == 1);
    EXPECT(run1(s_gpu.get(), 0, 0) == table_first);
    EXPECT(s_gpu->graph_stats.captured == 2);
    auto to_five = [&] {
      for (int i = 0; i < 4; ++i) run1(s_gpu.get(), 0, 0);  // positions 1..4: position 1 leaves the rollback window
      EXPECT(s_gpu->position == 5);
    };
    to_five();
    EXPECT(s_gpu->graph_stats.captured == 2);
    // A restart with none since (a prompt run on the bound layout) replays the graph, and its rounds give the logits a
    // graph captured afresh gave: a rewind to before the rollback window, which this model's K/V alone can serve, then
    // a rewind to 0.
    EXPECT(api->rewind(s_gpu.get(), 1, 0) == 1 && s_gpu->position == 1);
    EXPECT(run1(s_gpu.get(), 0, 0) == table_logits);
    EXPECT(s_gpu->graph_stats.captured == 2);
    EXPECT(api->rewind(s_gpu.get(), 0, 0) == 1);
    EXPECT(run1(s_gpu.get(), 0, 0) == table_first);
    EXPECT(s_gpu->graph_stats.captured == 2);
    // A publish of the same layout is a publish all the same: the restart after it captures again.
    place(2);
    to_five();
    EXPECT(api->rewind(s_gpu.get(), 1, 0) == 1 && s_gpu->position == 1);
    EXPECT(run1(s_gpu.get(), 0, 0) == table_logits);
    EXPECT(s_gpu->graph_stats.captured == 3);
    // A session at 0 that has run nothing since its restart moves no restart_gen (seq_commit's graphs are such).
    EXPECT(api->rewind(s_gpu.get(), 0, 0) == 1);  // from position 2: a restart
    const uint64_t gen = s_gpu->restart_gen;
    EXPECT(api->rewind(s_gpu.get(), 0, 0) == 1);  // at 0: none
    EXPECT(s_gpu->restart_gen == gen);
    EXPECT(run1(s_gpu.get(), 0, 0) == table_first);
    EXPECT(s_gpu->graph_stats.captured == 3);
    // A restart from a failed call captures again with no publish since: what the failure left bound is not known.
    to_five();
    s_gpu->unread_dropped = true;
    EXPECT(api->rewind(s_gpu.get(), 0, 0) == 1);
    EXPECT(run1(s_gpu.get(), 0, 0) == table_first);
    EXPECT(s_gpu->graph_stats.captured == 4);
    EXPECT(one_graph(*s_gpu));
    // A stale graph cannot run or keep its charge while capturing is on hold.
    place(2);
    EXPECT(api->rewind(s_gpu.get(), 0, 0) == 1);
    s_gpu->graph_retry = s_gpu->seq_no + 1;
    EXPECT(run1(s_gpu.get(), 0, 0) == table_first);
    EXPECT(s_gpu->graph.empty() && s_gpu->graph_held == 0 && s_gpu->graph_stats.captured == 4);
    EXPECT(run1(s_gpu.get(), 0, 0) == table_logits);
    EXPECT(one_graph(*s_gpu) && s_gpu->graph_stats.captured == 5);
    // Keep the charge but force a topology mismatch. CUDA must reject the update,
    // and the replacement must run the real round, not this empty graph.
    CK(cudaStreamSynchronize(s_gpu->st));
    auto& old = s_gpu->graph.begin()->second;
    CK(old.destroy_checked());
    cudaGraph_t empty = nullptr;
    cudaGraphNode_t node = nullptr;
    CK(cudaGraphCreate(&empty, 0));
    CK(cudaGraphAddEmptyNode(&node, empty, nullptr, 0));
    CK(cudaGraphInstantiateWithFlags(&old.exec, empty, 0));
    CK(cudaGraphDestroy(empty));
    place(2);
    EXPECT(api->rewind(s_gpu.get(), 0, 0) == 1);
    EXPECT(run1(s_gpu.get(), 0, 0) == table_first);
    EXPECT(one_graph(*s_gpu) && s_gpu->graph_stats.captured == 6);
    return;
  }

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

// LoRA adapters (both BF16 PEFT and 4-bit patch-packed-1) are carved in AdapterCarve (m->arena), not in paged
// weight slabs. Verify probe_packed_weight_bytes shrinks manifest dense_weights and head_weights to exact slab
// bytes excluding adapter_sizing::block_bytes, materialize_from_disk allocates zero dead adapter tail slack,
// migrated re-probing preserves exact slab_bytes, and bound adapter pointers live inside ms->arena.
void test_lora_paged_slab_excludes_adapter_bytes() {
  using namespace flyx::interfaces;
  constexpr int H = 256, I = 512, V = 128;
  constexpr int R_MLP = 16, R_HEAD = 16;
  const flyx_backend_api* api = flyx_backend_get_api();
  struct CloseGuard {
    const flyx_backend_api* api = nullptr;
    flyx_bmodel* m = nullptr;
    ~CloseGuard() {
      if (m) api->close(m);
    }
  };
  auto run_case = [&](bool packed4) {
    std::vector<std::vector<uint8_t>> bufs;
    std::vector<flyx_tensor_view> views;
    bufs.reserve(16);
    views.reserve(16);
    auto add_bf16 = [&](const char* name, int64_t r, int64_t c, uint16_t val) -> int32_t {
      const size_t n = size_t(r) * size_t(c);
      std::vector<uint8_t> raw(n * sizeof(uint16_t));
      for (size_t i = 0; i < n; ++i) std::memcpy(raw.data() + i * 2, &val, 2);
      bufs.push_back(std::move(raw));
      flyx_tensor_view tv{};
      tv.name = name;
      tv.dtype = FLYX_DT_BF16;
      tv.ndim = 2;
      tv.shape[0] = r;
      tv.shape[1] = c;
      tv.data = bufs.back().data();
      tv.nbytes = uint64_t(bufs.back().size());
      views.push_back(tv);
      return int32_t(views.size() - 1);
    };
    auto add_f32_vec = [&](const char* name, int64_t n, float val) -> int32_t {
      std::vector<uint8_t> raw(size_t(n) * sizeof(float));
      for (int64_t i = 0; i < n; ++i) std::memcpy(raw.data() + size_t(i) * 4, &val, 4);
      bufs.push_back(std::move(raw));
      flyx_tensor_view tv{};
      tv.name = name;
      tv.dtype = FLYX_DT_F32;
      tv.ndim = 1;
      tv.shape[0] = n;
      tv.data = bufs.back().data();
      tv.nbytes = uint64_t(bufs.back().size());
      views.push_back(tv);
      return int32_t(views.size() - 1);
    };
    auto add_packed4 = [&](const char* name, int64_t rows, int64_t cols, uint8_t code_byte) -> int32_t {
      const size_t nb = size_t(flyx_lora_packed_scale_blocks(cols));
      const size_t rb = size_t(flyx_lora_packed_row_bytes(FLYX_DT_LORA_Q4_64, cols));
      std::vector<uint8_t> raw(size_t(rows) * rb, 0);
      const uint16_t scale_one = 0x3F80u;  // 1.0 in BF16
      for (int64_t r = 0; r < rows; ++r) {
        uint8_t* row = raw.data() + size_t(r) * rb;
        for (size_t b = 0; b < nb; ++b) std::memcpy(row + b * 2, &scale_one, 2);
        std::memset(row + nb * 2, int(code_byte), rb - nb * 2);
      }
      bufs.push_back(std::move(raw));
      flyx_tensor_view tv{};
      tv.name = name;
      tv.dtype = FLYX_DT_LORA_Q4_64;
      tv.ndim = 2;
      tv.shape[0] = rows;
      tv.shape[1] = cols;
      tv.data = bufs.back().data();
      tv.nbytes = uint64_t(bufs.back().size());
      views.push_back(tv);
      return int32_t(views.size() - 1);
    };
    auto make_lora = [&](const char* name_a, const char* name_b, int rank, int in_dim, int out_dim) -> flyx_lora {
      flyx_lora l{};
      l.rank = rank;
      l.scale = 0.5f;
      l.a8 = -1;
      l.b8 = -1;
      l.rank8 = 0;
      if (packed4) {
        l.a = add_packed4(name_a, rank, in_dim, 0x12u);
        l.b = add_packed4(name_b, rank, out_dim, 0x21u);
      } else {
        l.a = add_bf16(name_a, rank, in_dim, 0x3B00u);
        l.b = add_bf16(name_b, out_dim, rank, 0x3B00u);
      }
      return l;
    };

    const int32_t w_tok = add_bf16("tok", V, H, 0x3C00u);
    const int32_t w_norm = add_f32_vec("norm", H, 1.f);
    const int32_t w_gate = add_bf16("mlp.gate", I, H, 0x3B00u);
    const int32_t w_up = add_bf16("mlp.up", I, H, 0x3B00u);
    const int32_t w_down = add_bf16("mlp.down", H, I, 0x3B00u);

    flyx_block blocks[3]{};
    blocks[0].kind = FLYX_BLOCK_EMBED;
    blocks[0].embed.hidden = H;
    blocks[0].embed.vocab = V;
    blocks[0].embed.table = w_tok;
    blocks[0].embed.has_norm = 0;
    blocks[0].embed.norm = {-1, 0, 0.0, 1e-6};

    blocks[1].kind = FLYX_BLOCK_MLP;
    blocks[1].mlp.hidden = H;
    blocks[1].mlp.inter = I;
    blocks[1].mlp.norm = {w_norm, 0, 0.0, 1e-6};
    blocks[1].mlp.gate = w_gate;
    blocks[1].mlp.up = w_up;
    blocks[1].mlp.down = w_down;
    blocks[1].mlp.act = FLYX_MOE_SWIGLU;
    blocks[1].mlp.lora[0] = make_lora("mlp.gate.lora_a", "mlp.gate.lora_b", R_MLP, H, I);
    blocks[1].mlp.lora[1] = make_lora("mlp.up.lora_a", "mlp.up.lora_b", R_MLP, H, I);
    blocks[1].mlp.lora[2] = make_lora("mlp.down.lora_a", "mlp.down.lora_b", R_MLP, I, H);

    blocks[2].kind = FLYX_BLOCK_HEAD;
    blocks[2].head.hidden = H;
    blocks[2].head.vocab = V;
    blocks[2].head.norm = {w_norm, 0, 0.0, 1e-6};
    blocks[2].head.w = w_tok;  // tied to embedding table
    blocks[2].head.vocab_out = V;
    blocks[2].head.lora = make_lora("head.lora_a", "head.lora_b", R_HEAD, H, V);

    std::vector<flyx_weight> weights;
    weights.reserve(views.size());
    for (const auto& v : views) weights.push_back(flyx_weight{&v, nullptr, nullptr, 0, 0});

    flyx_model_desc d{};
    d.vocab = V;
    d.hidden = H;
    d.weights = weights.data();
    d.n_weights = int32_t(weights.size());
    d.blocks = blocks;
    d.n_blocks = 3;

    const uint64_t dense_adapter_bytes = adapter_sizing::block_bytes(d, 1);
    const uint64_t head_adapter_bytes = adapter_sizing::block_bytes(d, 2);
    EXPECT(dense_adapter_bytes > 0);
    EXPECT(head_adapter_bytes > 0);

    flyx_open_options sk_opts{};
    CloseGuard sk_g{api, nullptr};
    const int sk_rc = api->open(&d, &sk_opts, &sk_g.m);
    if (sk_rc != 0 || !sk_g.m) {
      std::fprintf(stderr, "lora skeleton open (packed4=%d) failed rc=%d err=%s\n", int(packed4), sk_rc,
                   api->last_error ? api->last_error() : "(null)");
    }
    EXPECT(sk_rc == 0 && sk_g.m != nullptr);
    if (!sk_g.m) return;
    flyx_bmodel* ms = sk_g.m;
    EXPECT(ms->skeleton != nullptr);
    EXPECT(ms->bytes >= dense_adapter_bytes + head_adapter_bytes);

    // Mirror decoder_tree.cpp: manifest object bytes include adapter_sizing::block_bytes for adapted blocks.
    const uint64_t tok_bytes = adapter_sizing::align256(views[size_t(w_tok)].nbytes);
    const uint64_t norm_bytes = adapter_sizing::align256(views[size_t(w_norm)].nbytes);
    const uint64_t dense_base_bytes =
        norm_bytes + adapter_sizing::align256(views[size_t(w_gate)].nbytes) +
        adapter_sizing::align256(views[size_t(w_up)].nbytes) + adapter_sizing::align256(views[size_t(w_down)].nbytes);
    const uint64_t dense_bytes = dense_base_bytes + dense_adapter_bytes;
    const uint64_t head_bytes = norm_bytes + head_adapter_bytes;

    ResourceManifest man;
    auto add_obj = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx, uint64_t bytes) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = {ok, idx};
      o.bytes = bytes;
      return man.add_object(o);
    };
    const int emb_oid = add_obj("embed", ObjectKind::embed_weights, OwnerKind::model, 0, tok_bytes);
    const int dense_oid = add_obj("L0.dense", ObjectKind::dense_weights, OwnerKind::layer, 0, dense_bytes);
    const int head_oid = add_obj("head", ObjectKind::head_weights, OwnerKind::model, 1, head_bytes);

    ResourceStep s0, s1, s2;
    s0.kind = StepKind::embed;
    s0.name = "embed";
    s0.uses.push_back({emb_oid, 0, tok_bytes, Access::read, 0, 0, 0, 0});
    s1.kind = StepKind::layer;
    s1.name = "L0";
    s1.visit = 0;
    s1.physical_layer = 0;
    s1.uses.push_back({dense_oid, 0, dense_bytes, Access::read, 0, 0, 0, 0});
    s2.kind = StepKind::head;
    s2.name = "head";
    s2.uses.push_back({head_oid, 0, head_bytes, Access::read, 0, 0, 0, 0});
    man.steps = {s0, s1, s2};

    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(man);
    wp.keep.assign(man.objects.size(), flyx::plan::Keep::resident);
    const auto wr = flyx::plan::walk(man, wp);
    EXPECT(wr.valid);
    const auto arena = flyx::plan::plan_stream_arena(man, wp, wr);
    EXPECT(arena.valid);
    ManifestRequest req{};
    req.phase = ManifestPhase::prefill;
    req.rows = req.pass_rows = 4;

    // 1. reserve_resources (phase=3): probe exact slab bytes excluding adapter bytes.
    auto flat_p3 = flyx::plan::flatten_resource_plan(man, wr, req, 0, nullptr, &wp, &arena);
    std::vector<uint64_t> probed_sk(man.objects.size(), 0);
    flyx_res_layout res_p3 = flat_p3.make_layout();
    res_p3.out_object_bytes = probed_sk.data();
    EXPECT(api->reserve_resources(ms, &res_p3) == 0);
    EXPECT(ms->skeleton != nullptr);
    EXPECT(probed_sk[size_t(emb_oid)] == tok_bytes);
    EXPECT(probed_sk[size_t(dense_oid)] > 0 &&
           probed_sk[size_t(dense_oid)] <= man.objects[size_t(dense_oid)].bytes - dense_adapter_bytes);
    EXPECT(probed_sk[size_t(head_oid)] > 0 &&
           probed_sk[size_t(head_oid)] <= man.objects[size_t(head_oid)].bytes - head_adapter_bytes);

    // 2. place_weights (phase=2) using exact probed sizes (matching Engine::build_adjusted_manifest).
    ResourceManifest man_adj = man;
    for (size_t i = 0; i < man_adj.objects.size(); ++i)
      if (probed_sk[i] > 0) man_adj.objects[i].bytes = probed_sk[i];
    for (auto& step : man_adj.steps)
      for (auto& u : step.uses)
        if (u.object >= 0 && size_t(u.object) < probed_sk.size() && probed_sk[size_t(u.object)] > 0)
          u.bytes = probed_sk[size_t(u.object)];
    const auto wr_p2 = flyx::plan::walk(man_adj, wp);
    EXPECT(wr_p2.valid);
    const auto arena_p2 = flyx::plan::plan_stream_arena(man_adj, wp, wr_p2);
    EXPECT(arena_p2.valid);
    auto flat_p2 = flyx::plan::flatten_resource_plan(man_adj, wr_p2, req, 0, nullptr, &wp, &arena_p2);
    std::vector<uint64_t> post_sk(man_adj.objects.size(), 0);
    flyx_res_layout lay_p2 = flat_p2.make_layout();
    lay_p2.out_object_bytes = post_sk.data();
    EXPECT(api->place_weights(ms, &lay_p2) == 0);
    EXPECT(ms->skeleton == nullptr);
    EXPECT(ms->paged_weights != nullptr && ms->paged_weights->migrated);
    for (size_t i = 0; i < man.objects.size(); ++i) EXPECT(post_sk[i] == probed_sk[i]);

    // 3. Verify DenseObject slab_bytes/packed_bytes (zero dead adapter tail slack) and ObjectTable logical_bytes.
    const PagedWeightsState& wst = *ms->paged_weights;
    const auto dit = wst.phys_to_dense.find(0);
    EXPECT(dit != wst.phys_to_dense.end());
    EXPECT(wst.head_obj_idx >= 0);
    if (dit != wst.phys_to_dense.end() && wst.head_obj_idx >= 0) {
      const DenseObject& dense_obj = wst.dense_objs[dit->second];
      const DenseObject& head_obj = wst.dense_objs[size_t(wst.head_obj_idx)];
      EXPECT(dense_obj.slab_bytes == probed_sk[size_t(dense_oid)]);
      EXPECT(dense_obj.packed_bytes == dense_obj.slab_bytes);
      EXPECT(head_obj.slab_bytes == probed_sk[size_t(head_oid)]);
      EXPECT(head_obj.packed_bytes == head_obj.slab_bytes);
      EXPECT(ms->paged->objects().get(dense_obj.tid).logical_bytes == probed_sk[size_t(dense_oid)]);
      EXPECT(ms->paged->objects().get(head_obj.tid).logical_bytes == probed_sk[size_t(head_oid)]);
    }

    // 4. Re-probing after migration with original inflated manifest sizes reproduces exact shrunken sizes.
    std::vector<flyx_res_object> reprobe = flat_p3.objects;
    paged::probe_packed_weight_bytes(ms, &reprobe);
    EXPECT(reprobe.size() == probed_sk.size());
    for (size_t i = 0; i < reprobe.size(); ++i) {
      EXPECT(reprobe[i].bytes == probed_sk[i]);
      EXPECT(reprobe[i].max_bytes == probed_sk[i]);
    }

    // 5. Verify bound adapter pointers live inside ms->arena (and ms->bytes accounts for the adapter carve).
    auto in_adapter_carve = [&](const void* p) -> bool {
      if (!p) return false;
      const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
      if (ms->arena.pieces.va != 0 && ms->arena.used > 0) {
        const uintptr_t lo = uintptr_t(ms->arena.pieces.va);
        if (addr >= lo && addr < lo + ms->arena.used) return true;
      }
      for (const auto& [base, sz] : ms->allocs) {
        const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
        if (addr >= lo && addr < lo + sz) return true;
      }
      return false;
    };
    const auto& mlp_b = std::get<MlpBlock>(ms->blocks[1]);
    const auto& head_b = std::get<HeadBlock>(ms->blocks[2]);
    if (packed4) {
      EXPECT(mlp_b.lora.packed && mlp_b.lora.max_rank == R_MLP);
      EXPECT(in_adapter_carve(mlp_b.lora.a_in_p.q4) && in_adapter_carve(mlp_b.lora.a_in_p.s4));
      EXPECT(in_adapter_carve(mlp_b.lora.a_out_p.q4) && in_adapter_carve(mlp_b.lora.a_out_p.s4));
      for (int j = 0; j < 3; ++j)
        EXPECT(in_adapter_carve(mlp_b.lora.b_p[j].q4) && in_adapter_carve(mlp_b.lora.b_p[j].s4));
      EXPECT(head_b.lora.packed && head_b.lora.max_rank == R_HEAD);
      EXPECT(in_adapter_carve(head_b.lora.a_out_p.q4) && in_adapter_carve(head_b.lora.a_out_p.s4));
      EXPECT(in_adapter_carve(head_b.lora.b_p[0].q4) && in_adapter_carve(head_b.lora.b_p[0].s4));
    } else {
      EXPECT(!mlp_b.lora.packed && mlp_b.lora.max_rank == R_MLP);
      EXPECT(in_adapter_carve(mlp_b.lora.a_in) && in_adapter_carve(mlp_b.lora.a_out));
      for (int j = 0; j < 3; ++j) EXPECT(in_adapter_carve(mlp_b.lora.b[j]));
      EXPECT(!head_b.lora.packed && head_b.lora.max_rank == R_HEAD);
      EXPECT(in_adapter_carve(head_b.lora.a_out) && in_adapter_carve(head_b.lora.b[0]));
    }
    EXPECT(ms->bytes >= dense_adapter_bytes + head_adapter_bytes);
  };
  run_case(/*packed4=*/false);
  run_case(/*packed4=*/true);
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
    hand_finish(flat, /*pull_ahead=*/1, /*max_workspace=*/0, /*stream_arena_bytes=*/0, /*phase=*/1u);
    flat.rebind_pointers();
    return flat;
  };

  // Switching from decode to another session's prefill must not pack the preceding
  // session's entire 16g VA into the shared phase arena. Only two granules per prefix.
  {
    PagedRuntime shared(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    auto seed = build_plan(g, FLYX_RES_KEEP_RESIDENT, true);
    place_flat(shared, seed);
    const int base = shared.find_object_by_key(9901);
    EXPECT(base >= 0);
    if (base < 0) return;
    shared.attach_session(1);
    shared.attach_session(2);
    EXPECT(shared.objects().total_mapped_device_bytes() == 0);
    auto publish = [&](uint64_t id, unsigned phase) {
      auto plan = build_plan(g, FLYX_RES_KEEP_RESIDENT, true);
      plan.is_decode = (phase == 1u);
      plan.header.session_id = id;
      plan.objects[0].key = shared.objects().get(shared.session_object(id, base)).key;
      publish_flat(shared, plan);
    };
    publish(1, 1);
    const auto first = shared.objects().get(shared.session_object(1, base)).fixed_device_ptr();
    const uint32_t marker = 0xCAFE0123u;
    CK(cudaMemcpy(first, &marker, sizeof(marker), cudaMemcpyHostToDevice));
    publish(2, 0);
    EXPECT(shared.stream_arena_mapped_bytes() == 0);
    EXPECT(shared.objects().total_mapped_device_bytes() == 4 * g);
    EXPECT(read_device_u32(first) == marker);
    // A session's budget counts what the others hold in every kind of memory.
    shared.objects().ensure_host_backing_range(shared.session_object(1, base), 0, g, HostTier::pageable);
    uint64_t device = 0, pinned = 0, pageable = 0;
    shared.other_session_bytes(2, device, pinned, pageable);
    EXPECT(device == 2 * g && pinned == 0 && pageable == g);
    shared.detach_session(1);
    EXPECT(shared.pageable_pool().lent_bytes() == 0);
    EXPECT(shared.objects().total_mapped_device_bytes() == 2 * g);
    shared.detach_session(2);
    EXPECT(shared.objects().total_mapped_device_bytes() == 0);
  }

  // 1. Multi-span resident_spans: maps only 2 granules out of 16g VA.
  const auto p1 = build_plan(g, FLYX_RES_KEEP_RESIDENT, true);
  publish_flat(rt, p1);
  const int tid = rt.find_object_by_key(9901);
  EXPECT(tid >= 0);
  if (tid < 0) return;
  const ObjectRecord& rec = rt.objects().get(tid);
  EXPECT(rt.is_resident_object(tid));
  EXPECT(!rt.objects().get(tid).is_pool_resident());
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
  publish_flat(rt, p2);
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
  publish_flat(rt, p_hr);
  EXPECT(rt.is_host_read_object(tid) && !rt.is_resident_object(tid));
  EXPECT(rec.host_range_backed(0, g) && !rec.host_range_backed(g, g) &&
         rec.host_range_backed(scale_off, scale_len));
  EXPECT(rec.pinned.backed_bytes() == 2 * g);
  rt.clear();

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
    const WalkResult wr = walk(m, wp, wopt);
    EXPECT(wr.valid);
    ManifestRequest req;
    req.phase = phase == 1u ? ManifestPhase::decode : ManifestPhase::prefill;
    req.rows = phase == 1u ? 1 : 64;
    req.pass_rows = req.rows;
    req.context = 512;
    PoolLayout fixed_lay;
    if (resident) {
      PoolLayoutRequest lreq;
      lreq.objects = {0};
      lreq.fixed_va = {1};
      fixed_lay = build_pool_layout(m, lreq);
    }
    return flatten_resource_plan(m, wr, req, 0, nullptr, &wp, nullptr, resident ? &fixed_lay : nullptr);
  };

  // 1. First resident publish on fixed VA with valid host backing (phase 0 without stream arena stays fixed-VA).
  const FlatResourcePlan p_res = make_plan(/*resident=*/true, /*phase=*/0u);
  const FlatResourcePlan p_str = make_plan(/*resident=*/false, /*phase=*/0u);
  publish_flat(rt, p_res);
  const int tid = rt.find_object_by_key(kWeightKey);
  EXPECT(tid >= 0);
  if (tid < 0) return;
  EXPECT(rt.is_resident_object(tid) && !rt.objects().get(tid).is_pool_resident());
  rt.objects().ensure_host_backing(tid, bytes, HostTier::pinned);
  rt.objects().add_host_valid_range(tid, 0, bytes);
  rt.mark_runtime_populated(tid, bytes);
  EXPECT(rt.is_runtime_populated(tid, bytes));

  // 2. Retire to streamed when host backing is already valid (skips D2H save path).
  publish_flat(rt, p_str);
  EXPECT(!rt.is_resident_object(tid));
  EXPECT(!rt.is_runtime_populated(tid, bytes));

  // 3. Re-acquire residency on fresh device granules: must NOT claim already populated!
  publish_flat(rt, p_res);
  EXPECT(rt.is_resident_object(tid) && !rt.objects().get(tid).is_pool_resident());
  EXPECT(!rt.is_runtime_populated(tid, bytes));

  // 4. Direct unpin_resident_object must also clear runtime_populated_.
  rt.mark_runtime_populated(tid, bytes);
  EXPECT(rt.is_runtime_populated(tid, bytes));
  rt.unpin_resident_object(tid);
  EXPECT(!rt.is_resident_object(tid));
  EXPECT(!rt.is_runtime_populated(tid, bytes));
  rt.clear();
}

// A phase-0 plan that carries a tight plan->host_peak_bytes budget: load_plan allocates the plan's stage ring byte for
// byte, releases the transient D2H/H2D bounce buffers and trims idle host_pool_ handles, so that the pinned memory in
// all stays within plan->host_peak_bytes.
static void test_tight_host_peak_caps_stage_ring_and_trims_idle_pool() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  if (!flyx::cuda::vmm_supported()) return;

  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*audit=*/false);
  const size_t gran = rt.host_pool().granule();
  // Two 36 MiB pageable objects streamed back-to-back: a ring of 64 MiB or more.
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

  // Inflate idle host_pool_ handles and a 16 MiB transient bounce before enter_prefill.
  rt.host_pool().prewarm(size_t(16) << 20);
  EXPECT(rt.transfer_engine().lease_staging(size_t(16) << 20).data() != nullptr);
  EXPECT(rt.transfer_engine().transient_bounce_bytes() >= (size_t(16) << 20));
  EXPECT(rt.host_pool().created_bytes() >= (size_t(16) << 20));

  rt.enter_prefill(*flat.c_pass());
  const size_t sim_ring = rt.lists().stage_ring_bytes;
  const size_t got_ring = rt.executor().stage_ring_bytes();
  const size_t got_bounce = rt.transfer_engine().transient_bounce_bytes();
  const size_t got_pool = rt.host_pool().created_bytes();
  EXPECT(sim_ring >= (size_t(64) << 20));
  EXPECT(got_ring == sim_ring);
  EXPECT(got_bounce == 0);
  EXPECT(got_pool + got_ring + got_bounce <= size_t(flat.c_pass()->pinned_peak_bytes));
  rt.clear();
}

static void test_stage_ring_headroom_and_pinned_reclaim() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  if (!flyx::cuda::vmm_supported()) return;

  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*audit=*/false);
  const size_t gran = rt.host_pool().granule();

  // 1) Verify HostTransferEngine::total_accounted_pinned_bytes covers WC ring, WB bounce, and transient bounce,
  //    and PagedRuntime::reclaim_transient_pinned_memory() drops all of them back to 0.
  rt.transfer_engine().ensure_wc_ring();
  const size_t bounce_cap = rt.transfer_engine().lease_staging(size_t(8) << 20).bytes();
  uint8_t* wb = rt.transfer_engine().ensure_wb_bounce_slot(0, size_t(4) << 20);
  EXPECT(bounce_cap > 0 && wb != nullptr);
  const size_t wc_bytes = size_t(HostTransferEngine::kWcRingSlots) * HostTransferEngine::kWcRingChunkBytes;
  EXPECT(rt.transfer_engine().total_accounted_pinned_bytes() >= wc_bytes + bounce_cap + (size_t(4) << 20));
  rt.host_pool().prewarm(size_t(8) << 20);
  rt.reclaim_transient_pinned_memory();
  EXPECT(rt.transfer_engine().total_accounted_pinned_bytes() == 0);
  EXPECT(rt.host_pool().created_bytes() == 0);

  // 2) Verify enter_prefill reserves sim_stage_ring_bytes out of live_pinned_ceiling during synchronous retirement
  //    so retiring single-copy weights spill to pageable instead of starving preallocate_stage_ring().
  const size_t obj_b = vmm::round_up(HostTransferEngine::kWcRingChunkBytes, gran);
  ResourceManifest m;
  for (int i = 0; i < 4; ++i) {
    ResourceObject o;
    o.id = i;
    o.key = 0x99300ull + uint64_t(i);
    o.name = "W" + std::to_string(i);
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, i};
    o.part = 0;
    o.expert_first = 0;
    o.expert_count = 1;
    o.bytes = obj_b;
    m.objects.push_back(o);
  }
  for (int i = 0; i < 4; ++i) {
    ResourceStep s;
    s.kind = StepKind::layer;
    s.name = "L" + std::to_string(i);
    s.visit = i;
    s.physical_layer = i;
    s.uses.push_back({i, 0, obj_b, Access::read, 0, 0, 0, 0});
    m.steps.push_back(s);
  }

  // Phase 1 (decode): objects 0,1 resident single-copy on device; objects 2,3 pageable.
  WalkPlan wp_dec = floor_plan(m);
  wp_dec.keep = {Keep::resident, Keep::resident, Keep::host_read, Keep::host_read};
  wp_dec.host_pageable = {0, 0, 1, 1};
  wp_dec.ownership.assign(4, OwnershipPolicy::single_copy);
  WalkOptions wopt;
  wopt.held_granule_bytes = gran;
  wopt.stream_arena_kind_mask = kAllObjectClasses;
  const WalkResult wr_dec = walk(m, wp_dec, wopt);
  EXPECT(wr_dec.valid);
  ManifestRequest req_dec{};
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = req_dec.pass_rows = 1;
  req_dec.context = 512;
  const FlatResourcePlan flat_dec = flatten_resource_plan(m, wr_dec, req_dec, 0, nullptr, &wp_dec);
  rt.enter_decode(*flat_dec.c_pass());
  // Populate objects 0 and 1 on device so retiring them requires D2H backup to host.
  for (int i = 0; i < 2; ++i) {
    const int tid = rt.find_object_by_key(flat_dec.objects[size_t(i)].key);
    EXPECT(tid >= 0);
    uint8_t* dev = rt.objects().current_device_ptr(tid, 0, obj_b);
    EXPECT(dev != nullptr);
    CK(cudaMemset(dev, 0x20 + i, obj_b));
    rt.objects().release_host_backing(tid);
  }
  CK(cudaDeviceSynchronize());

  // Phase 0 (prefill): objects 0,1 retire from device (planned pinned, not pulled directly) while objects 2,3 stream
  // from pageable via a stage ring. Set live_pinned_ceiling tightly to just enough for the stage ring + 1 granule so
  // synchronous retirement MUST spill retiring weights to pageable rather than eating the stage ring headroom.
  WalkPlan wp_pre = floor_plan(m);
  wp_pre.pull_ahead = 1;
  wp_pre.stage_ahead = 1;
  wp_pre.keep = {Keep::host_read, Keep::host_read, Keep::streamed, Keep::streamed};
  wp_pre.host_pageable = {0, 0, 1, 1};
  wp_pre.ownership.assign(4, OwnershipPolicy::single_copy);
  const WalkResult wr_pre = walk(m, wp_pre, wopt);
  EXPECT(wr_pre.valid && wr_pre.stage_ring_bytes > 0);
  ManifestRequest req_pre{};
  req_pre.phase = ManifestPhase::prefill;
  req_pre.rows = req_pre.pass_rows = 64;
  req_pre.context = 512;
  const StreamArenaPlan arena_pre = plan_stream_arena(m, wp_pre, wr_pre);
  const FlatResourcePlan flat_pre = flatten_resource_plan(m, wr_pre, req_pre, 0, nullptr, &wp_pre, &arena_pre);

  // Give objects 2,3 pageable host backing first so prefill can stream them.
  for (int i = 2; i < 4; ++i) {
    const int tid = rt.find_object_by_key(flat_pre.objects[size_t(i)].key);
    rt.objects().ensure_host_backing_range(tid, 0, obj_b, HostTier::pageable);
    std::memset(rt.objects().get(tid).host_ptr(), 0x40 + i, obj_b);
    rt.objects().add_host_valid_range(tid, 0, obj_b);
  }

  const size_t tight_ceiling = vmm::round_up(wr_pre.stage_ring_bytes + gran, gran);
  rt.enter_prefill(*flat_pre.c_pass(), /*preserve_resident_kv=*/false, std::numeric_limits<size_t>::max(),
                   tight_ceiling);
  EXPECT(rt.executor().stage_ring_bytes() >= wr_pre.stage_ring_bytes);
  // Both retired objects spilled to pageable so pinned host_pool_ stayed within ceiling minus stage ring.
  int spilled_to_pageable = 0;
  for (int i = 0; i < 2; ++i) {
    const int tid = rt.find_object_by_key(flat_pre.objects[size_t(i)].key);
    if (rt.objects().get(tid).host_tier == HostTier::pageable) ++spilled_to_pageable;
  }
  EXPECT(spilled_to_pageable >= 1);

  // Give decode no space for an upload slot until the outgoing pass relinquishes its stage ring.
  // The weights must come back through the ring under that same ceiling, with no stale pin-limit fallback.
  const size_t ceiling = rt.host_pool().created_bytes() + rt.executor().stage_ring_bytes();
  rt.transfer_engine().reset_staging_stats();
  rt.enter_decode(*flat_dec.c_pass(), /*preserve_resident_kv=*/false, ceiling);
  EXPECT(rt.executor().stage_ring_bytes() == 0);
  EXPECT(rt.last_load_diag().stepc_bytes >= size_t(spilled_to_pageable) * obj_b);
  EXPECT(rt.transfer_engine().staging_stats().ring_redirect_bytes == 0);
  EXPECT(rt.host_pool().created_bytes() + rt.transfer_engine().total_accounted_pinned_bytes() <= ceiling);
  for (int i = 0; i < 2; ++i) {
    const int tid = rt.find_object_by_key(flat_dec.objects[size_t(i)].key);
    uint8_t value = 0;
    CK(cudaMemcpy(&value, rt.objects().current_device_ptr(tid, 0, obj_b), 1, cudaMemcpyDeviceToHost));
    EXPECT(value == 0x20 + i);
  }
  rt.clear();
}

// ABI 120 regressions:
//   1) flyx_resource_plan::device_budget_bytes clamps phase=0 shared-pool high-zone retention so load/prefill
//      never overshoots core's VRAM budget (e.g. --vram-reserve 1.5);
//   2) ObjectTable::ensure_host_backing_batch reuses fragmented free_spans in existing pinned_arena_ segments
//      instead of leaking a fresh segment across decode -> prefill retirement waves;
//   3) PagedRuntime::load_plan reports exact post-publish live host tiers via out_object_host_pageable (0=pinned,
//      1=pageable, 2=no host backing).
void test_abi120_device_budget_and_live_host_tier_feedback() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();
  using namespace flyx::interfaces;

  // Build 6 expert_group objects of 1.5 * g bytes (non-granule-aligned like Qwen4 1.69 MiB experts) so releasing
  // alternating objects leaves fragmented free_spans inside seg 0 while neighbors keep granules alive.
  const size_t obj_b = g + g / 2;
  ResourceManifest m;
  for (int i = 0; i < 6; ++i) {
    ResourceObject o;
    o.name = "L0_eg" + std::to_string(i);
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, 0};
    o.part = i;
    o.expert_first = uint32_t(i);
    o.expert_count = 1;
    o.bytes = obj_b;
    m.add_object(std::move(o));
  }
  ResourceStep st;
  st.kind = StepKind::layer;
  st.name = "L0";
  st.visit = 0;
  st.physical_layer = 0;
  st.rows = 16;
  for (int i = 0; i < 6; ++i) st.uses.push_back({i, 0, obj_b, Access::read, 0, 0, 0, 0});
  m.steps.push_back(std::move(st));
  m.visits = 1;

  // Phase 2 VA reservation (shared pool enabled).
  flyx::plan::WalkPlan wp_load = flyx::plan::floor_plan(m);
  const auto wr_load = flyx::plan::walk(m, wp_load);
  EXPECT(wr_load.valid);
  ManifestRequest req_load;
  req_load.phase = ManifestPhase::prefill;
  req_load.rows = 16;
  req_load.pass_rows = 16;
  auto flat_load = flyx::plan::flatten_resource_plan(m, wr_load, req_load, 0, nullptr, &wp_load);
  place_flat(rt, flat_load);

  std::vector<int> tids(6, -1);
  for (int i = 0; i < 6; ++i) {
    tids[size_t(i)] = rt.find_object_by_key(flat_load.objects[size_t(i)].key);
    EXPECT(tids[size_t(i)] >= 0);
  }

  // Test 2: ensure_host_backing_batch packs all 6 in pinned seg 0, releases alternating (0, 2, 4), verifies
  // pinned_arena_free_backed_bytes() > 0, then re-allocates (0, 2, 4) into seg 0 without growing host_pool_.
  std::vector<std::pair<int, size_t>> all_six;
  for (int i = 0; i < 6; ++i) all_six.push_back({tids[size_t(i)], obj_b});
  rt.objects().ensure_host_backing_batch(all_six, HostTier::pinned);
  const size_t initial_lent = rt.host_pool().lent_bytes();
  EXPECT(initial_lent == vmm::round_up(6 * obj_b, g));

  rt.objects().release_host_backing(tids[0]);
  rt.objects().release_host_backing(tids[2]);
  rt.objects().release_host_backing(tids[4]);
  EXPECT(rt.objects().host_arena(HostTier::pinned).free_bytes() > 0);

  std::vector<std::pair<int, size_t>> alt_three = {{tids[0], obj_b}, {tids[2], obj_b}, {tids[4], obj_b}};
  rt.objects().ensure_host_backing_batch(alt_three, HostTier::pinned);
  EXPECT(rt.host_pool().lent_bytes() == initial_lent);  // reused seg 0 backed free_spans with zero new granules!

  // Put tids[5] in pageable RAM and mark all 6 valid so enter_decode can load them cleanly.
  for (int i = 0; i < 6; ++i) rt.objects().add_host_valid_range(tids[size_t(i)], 0, obj_b);
  rt.objects().retier_host_backing(tids[5], HostTier::pageable);

  // Test 1: Decode has all 6 objects resident (~9 * g pool, tids[0] single-copy, tids[1..4] pinned, tids[5] pageable).
  // Prefill with device_budget_bytes = 5 * g MUST clamp shared pool to <= 5 * g instead of retaining all 9 * g!
  flyx::plan::WalkPlan wp_dec = flyx::plan::floor_plan(m);
  wp_dec.ownership.assign(6, flyx::plan::OwnershipPolicy::keep_host_for_streaming);
  wp_dec.ownership[0] = flyx::plan::OwnershipPolicy::single_copy;
  wp_dec.host_tier.assign(6, int8_t(FLYX_RES_HOST_PINNED));
  wp_dec.host_tier[0] = int8_t(FLYX_RES_HOST_NONE);
  wp_dec.host_tier[5] = int8_t(FLYX_RES_HOST_PAGEABLE);
  for (int i = 0; i < 6; ++i) wp_dec.keep[size_t(i)] = flyx::plan::Keep::resident;
  const auto wr_dec = flyx::plan::walk(m, wp_dec);
  EXPECT(wr_dec.valid);
  ManifestRequest req_dec;
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = 1;
  auto flat_dec = flyx::plan::flatten_resource_plan(m, wr_dec, req_dec, 0, nullptr, &wp_dec);
  rt.enter_decode(*flat_dec.c_pass());

  // Phase 0 plan: tids[0] single_copy resident, tids[1..4] pinned streamed, tids[5] pageable streamed;
  // single-step uses only tids[0] and tids[1] in stream arena, with device_budget_bytes = 5 * g (< 9 * g decode).
  ResourceManifest m_pf;
  m_pf.objects = m.objects;
  ResourceStep spf;
  spf.kind = StepKind::layer;
  spf.name = "L0";
  spf.visit = 0;
  spf.physical_layer = 0;
  spf.rows = 16;
  spf.uses.push_back({0, 0, obj_b, Access::read, 0, 0, 0, 0});
  spf.uses.push_back({1, 0, obj_b, Access::read, 0, 0, 0, 0});
  m_pf.steps.push_back(std::move(spf));
  m_pf.visits = 1;

  flyx::plan::WalkPlan wp_pf = flyx::plan::floor_plan(m_pf);
  wp_pf.keep[0] = flyx::plan::Keep::resident;
  wp_pf.ownership.assign(6, flyx::plan::OwnershipPolicy::keep_host_for_streaming);
  wp_pf.ownership[0] = flyx::plan::OwnershipPolicy::single_copy;
  wp_pf.host_pageable.assign(6, 0);
  wp_pf.host_pageable[5] = 1;
  flyx::plan::WalkOptions wopt;
  wopt.held_granule_bytes = g;
  const auto wr_pf = flyx::plan::walk(m_pf, wp_pf, wopt);
  EXPECT(wr_pf.valid);
  flyx::plan::StreamArenaOptions aopt;
  aopt.object_kind_mask = kAllObjectClasses;
  const auto arena_pf = flyx::plan::plan_stream_arena(m_pf, wp_pf, wr_pf, aopt);
  EXPECT(arena_pf.valid);
  auto flat_pf = flyx::plan::flatten_resource_plan(m_pf, wr_pf, req_load, 0, nullptr, &wp_pf, &arena_pf);
  std::vector<uint8_t> live_tiers(flat_pf.objects.size(), uint8_t(0xFFu));
  flat_pf.mutable_c_pass()->device_budget_bytes = 5 * g;
  flat_pf.mutable_c_pass()->out_object_host_tier = live_tiers.data();
  rt.enter_prefill(*flat_pf.c_pass());

  // Device mappings must stay within device_budget_bytes (5 * g), NOT expand to 9 * g decode pool.
  EXPECT(rt.objects().total_mapped_device_bytes() <= 5 * g);
  // Test 3: out_object_host_tier reports 2 (no host backing) for single_copy tids[0], 0 (pinned) for
  // tids[1..4], and 1 (pageable) for tids[5].
  EXPECT(live_tiers[0] == 2u);
  EXPECT(live_tiers[1] == 0u && live_tiers[2] == 0u && live_tiers[3] == 0u && live_tiers[4] == 0u);
  EXPECT(live_tiers[5] == 1u);
  rt.clear();
}

// Regression: warm pinned host_pool_ handles acquired during phase=0 are retained across phase=1 decode (zero
// cuMemRelease churn), while still honoring a tighter live_pinned_ceiling (eff_host_cap).
static void test_warm_pinned_pool_retained_across_phase1() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  if (!flyx::cuda::vmm_supported()) return;

  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.host_pool().granule();
  ResourceManifest m;
  for (int i = 0; i < 4; ++i) {
    ResourceObject o;
    o.id = i;
    o.key = 0xAA100ull + uint64_t(i);
    o.name = "warm_w_" + std::to_string(i);
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, 0};
    o.part = i;
    o.expert_first = uint32_t(i);
    o.expert_count = 1;
    o.bytes = g;
    m.objects.push_back(o);
  }
  ResourceStep s0;
  s0.kind = StepKind::layer;
  s0.name = "L0";
  s0.visit = 0;
  s0.physical_layer = 0;
  s0.rows = 16;
  for (int i = 0; i < 4; ++i) s0.uses.push_back({i, 0, g, Access::read, 0, 0, 0, 0});
  m.steps.push_back(s0);
  m.visits = 1;

  // Phase 0: 4 pinned streamed experts, a pool of 6*g.
  WalkPlan wp0 = floor_plan(m);
  wp0.host_pageable = {0, 0, 0, 0};
  const WalkResult wr0 = walk(m, wp0);
  EXPECT(wr0.valid);
  ManifestRequest req0{};
  req0.phase = ManifestPhase::prefill;
  req0.rows = req0.pass_rows = 16;
  const StreamArenaPlan arena0 = plan_stream_arena(m, wp0, wr0);
  FlatResourcePlan flat0 = flatten_resource_plan(m, wr0, req0, 0, nullptr, &wp0, &arena0);
  flat0.header.pinned_peak_bytes = 6 * g;
  rt.host_pool().prewarm(6 * g);
  rt.enter_prefill(*flat0.c_pass());
  EXPECT(rt.host_pool().created_bytes() == 6 * g);

  // Phase 1 decode needing 2*g whose pinned peak keeps the prompt's 6*g (the core's kept room) under a generous
  // live_pinned_ceiling: all 6*g handles stay, with zero cuMemRelease calls.
  WalkPlan wp1 = floor_plan(m);
  wp1.keep = {Keep::resident, Keep::resident, Keep::host_read, Keep::host_read};
  wp1.host_pageable = {0, 0, 0, 0};
  const WalkResult wr1 = walk(m, wp1);
  EXPECT(wr1.valid);
  ManifestRequest req1{};
  req1.phase = ManifestPhase::decode;
  req1.rows = req1.pass_rows = 1;
  FlatResourcePlan flat1 = flatten_resource_plan(m, wr1, req1, 0, nullptr, &wp1);
  flat1.header.pinned_peak_bytes = 6 * g;
  const uint64_t rel_before = rt.load_vmm_stats().release_calls;
  rt.enter_decode(*flat1.c_pass());
  EXPECT(rt.load_vmm_stats().release_calls == rel_before);
  EXPECT(rt.host_pool().created_bytes() == 6 * g);
  EXPECT(rt.plan_pinned_peak_bytes() == 6 * g);

  // Tight live_pinned_ceiling (3*g) must still trim idle handles down to <= 3*g.
  rt.enter_decode(*flat1.c_pass(), /*preserve_resident_kv=*/false, 3 * g);
  EXPECT(rt.host_pool().created_bytes() <= 3 * g);
  EXPECT(rt.transfer_engine().transient_pin_limit() <= 3 * g - rt.host_pool().created_bytes());

  // A decode whose pinned peak keeps nothing past its own 2*g gives the rest back, however much an earlier plan
  // published: the published peak alone bounds the pool.
  rt.host_pool().prewarm(6 * g);
  flat1.header.pinned_peak_bytes = 2 * g;
  rt.enter_decode(*flat1.c_pass());
  EXPECT(rt.host_pool().created_bytes() <= 2 * g);
  EXPECT(rt.plan_pinned_peak_bytes() == 2 * g);
  rt.clear();
}

// A prefill pass's plan counts the rows it writes back to the host, not the pinned copy a resident weight keeps.  The
// next pass's publish keeps the scratch the pass mapped for them: it would map it again in that pass.
static void test_prefill_publish_keeps_pass_scratch_warm() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  if (!flyx::cuda::vmm_supported()) return;

  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.host_pool().granule();
  ResourceManifest m;
  ResourceObject wo;
  wo.name = "w";
  wo.kind = ObjectKind::dense_weights;
  wo.owner = {OwnerKind::layer, 0};
  wo.bytes = 8 * g;
  wo.key = default_object_key(ObjectKind::dense_weights, wo.owner, 0);
  const int w = m.add_object(wo);
  auto add_rows = [&](const char* name, OwnerKind ok, int idx) {
    ResourceObject o;
    o.name = name;
    o.kind = ObjectKind::row_result;
    o.owner = {ok, idx};
    o.bytes = 2 * g;
    o.slices = 2;
    o.persistent = false;
    return m.add_object(std::move(o));
  };
  const int h0 = add_rows("embedding output", OwnerKind::model, 0);
  const int h1 = add_rows("output of visit 0", OwnerKind::visit, 0);
  // Layer by layer over two slices: each slice's rows wait on the host while the other slice runs.
  auto mk = [&](StepKind k, int v, int sl, std::vector<StepUse> uses) {
    ResourceStep st;
    st.kind = k;
    st.visit = v;
    st.physical_layer = v;
    st.slice = sl;
    st.rows = 32;
    st.uses = std::move(uses);
    return st;
  };
  m.steps = {
      mk(StepKind::embed, -1, 0, {{h0, 0, g, Access::write, g, 0, 0, 0}}),
      mk(StepKind::embed, -1, 1, {{h0, 1, g, Access::write, g, 0, g, g}}),
      mk(StepKind::layer, 0, 0,
         {{w, 0, 8 * g, Access::read, 0, 0, 0, 0}, {h0, 0, g, Access::read, 0, 0, 0, 0},
          {h1, 0, g, Access::write, g, 0, 0, 0}}),
      mk(StepKind::layer, 0, 1,
         {{w, 0, 8 * g, Access::read, 0, 0, 0, 0}, {h0, 1, g, Access::read, 0, 0, g, 0},
          {h1, 1, g, Access::write, g, 0, g, g}}),
      mk(StepKind::head, -1, 0, {{h1, 0, g, Access::read, 0, 0, 0, 0}}),
      mk(StepKind::head, -1, 1, {{h1, 1, g, Access::read, 0, 0, g, 0}}),
  };
  m.visits = 1;

  WalkPlan wp = floor_plan(m);
  wp.keep[size_t(w)] = Keep::resident;
  wp.host_pageable.assign(m.objects.size(), 0);
  const WalkResult wr = walk(m, wp);
  EXPECT(wr.valid && wr.d2h_total > 0);
  EXPECT(wr.host_peak_bytes < 8 * g);  // the rows alone: the weight's host copy is not the pass's
  ManifestRequest req;
  req.phase = ManifestPhase::prefill;
  req.order = ManifestOrder::layer_by_layer;
  req.rows = req.pass_rows = 64;
  req.sub_rows = 32;
  const FlatResourcePlan flat = flatten_resource_plan(m, wr, req, g, nullptr, &wp);
  publish_flat(rt, flat);

  // The weight's pinned copy, as loading leaves it.
  const int tid_w = rt.find_object_by_key(m.objects[size_t(w)].key);
  EXPECT(tid_w >= 0);
  rt.objects().ensure_host_backing_range(tid_w, 0, 8 * g, HostTier::pinned);
  rt.objects().add_host_valid_range(tid_w, 0, 8 * g);
  publish_flat(rt, flat);
  // The pass's scratch for its rows on the host; then the next pass's publish.
  rt.objects().prewarm_transient_pinned_scratch(g);
  const size_t created = rt.host_pool().created_bytes();
  EXPECT(created > 8 * g);
  const VmmStats before = rt.load_vmm_stats();
  publish_flat(rt, flat);
  EXPECT(rt.load_vmm_stats().release_calls == before.release_calls);
  EXPECT(rt.load_vmm_stats().unmap_granules == before.unmap_granules);
  EXPECT(rt.host_pool().created_bytes() == created);
  EXPECT(rt.objects().weight_host_bytes(HostTier::pinned) == 8 * g);
  rt.clear();
}

// Regression: single-copy decode weights sitting above phase=0's arena survive in VRAM high zone
// (0 D2H retire, pessimistic stage ops stripped, 800 GB/s D2D pull in StepExecutor) and are safely D2H-saved
// whenever a subsequent phase=1 evicts them to host_read or a wider phase=0 clobbers their high-zone slots.
static void test_high_zone_single_copy_d2d_pull_and_lifecycle() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  if (!flyx::cuda::vmm_supported()) return;

  auto crc32_buf = [](const uint8_t* data, size_t len) -> uint32_t {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
      crc ^= uint32_t(data[i]);
      for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
  };
  auto fill_pat = [](std::vector<uint8_t>& buf, uint32_t seed) {
    uint32_t x = seed * 2654435761u + 0x9E3779B9u;
    for (size_t i = 0; i < buf.size(); ++i) {
      x ^= x << 13;
      x ^= x >> 17;
      x ^= x << 5;
      buf[i] = uint8_t(x & 0xFFu);
    }
  };

  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();
  // 4 single-copy expert_group weights of 2*g each (8*g total in decode pool).
  const size_t w_b = 2 * g;
  ResourceManifest m;
  for (int i = 0; i < 4; ++i) {
    ResourceObject o;
    o.id = i;
    o.key = 0xBB200ull + uint64_t(i);
    o.name = "hz_exp_" + std::to_string(i);
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, i};
    o.part = 0;
    o.expert_first = 0;
    o.expert_count = 1;
    o.bytes = w_b;
    m.objects.push_back(o);
  }
  for (int i = 0; i < 4; ++i) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L" + std::to_string(i);
    st.visit = i;
    st.physical_layer = i;
    st.rows = 16;
    st.uses.push_back({i, 0, w_b, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);
  }
  m.visits = 4;

  // Phase 2 seed to enable shared phase pool with 10*g VA.
  WalkPlan wp_load = floor_plan(m);
  wp_load.keep = {Keep::host_read, Keep::host_read, Keep::host_read, Keep::host_read};
  const WalkResult wr_load = walk(m, wp_load);
  ManifestRequest req_load{};
  req_load.phase = ManifestPhase::prefill;
  req_load.rows = req_load.pass_rows = 16;
  FlatResourcePlan flat_load = flatten_resource_plan(m, wr_load, req_load, 0, nullptr, &wp_load);
  flat_load.header.stream_arena_bytes = 10 * g;
  place_flat(rt, flat_load);

  std::array<int, 4> tids{};
  std::array<uint32_t, 4> crcs{};
  for (int i = 0; i < 4; ++i) {
    tids[size_t(i)] = rt.find_object_by_key(m.objects[size_t(i)].key);
    EXPECT(tids[size_t(i)] >= 0);
    std::vector<uint8_t> pat(w_b);
    fill_pat(pat, uint32_t(100 + i));
    crcs[size_t(i)] = crc32_buf(pat.data(), pat.size());
    rt.objects().ensure_host_backing_range(tids[size_t(i)], 0, w_b, HostTier::pinned);
    std::memcpy(rt.objects().get(tids[size_t(i)]).host_ptr(), pat.data(), w_b);
    rt.objects().add_host_valid_range(tids[size_t(i)], 0, w_b);
  }

  // Phase 1 decode: all 4 weights single-copy resident in shared pool at [0, 8*g); host backing released!
  WalkPlan wp_dec = floor_plan(m);
  wp_dec.keep = {Keep::resident, Keep::resident, Keep::resident, Keep::resident};
  wp_dec.ownership = {OwnershipPolicy::single_copy, OwnershipPolicy::single_copy,
                      OwnershipPolicy::single_copy, OwnershipPolicy::single_copy};
  wp_dec.host_tier = {int8_t(FLYX_RES_HOST_NONE), int8_t(FLYX_RES_HOST_NONE),
                      int8_t(FLYX_RES_HOST_NONE), int8_t(FLYX_RES_HOST_NONE)};
  const WalkResult wr_dec = walk(m, wp_dec);
  ManifestRequest req_dec{};
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = req_dec.pass_rows = 1;
  FlatResourcePlan flat_dec = flatten_resource_plan(m, wr_dec, req_dec, 0, nullptr, &wp_dec);
  publish_flat(rt, flat_dec);
  for (int i = 0; i < 4; ++i) {
    EXPECT(rt.is_resident_object(tids[size_t(i)]));
    EXPECT(!rt.objects().get(tids[size_t(i)]).has_host_backing());
    EXPECT(rt.is_pool_contents_valid(tids[size_t(i)], w_b));
  }

  // Phase 0 prefill: stream all 4 weights sequentially with pull_ahead=1 -> arena needs 4*g ([0, 4*g)).
  // Weights at offset >= 4*g (2 weights, 4*g) must survive in VRAM high zone even though plan marks all pageable!
  WalkPlan wp_pf = floor_plan(m);
  wp_pf.keep = {Keep::streamed, Keep::streamed, Keep::streamed, Keep::streamed};
  wp_pf.host_pageable = {1, 1, 1, 1};
  wp_pf.pull_ahead = 1;
  wp_pf.stage_ahead = 1;
  WalkOptions wopt{};
  wopt.held_granule_bytes = g;
  wopt.stream_arena_kind_mask = kAllObjectClasses;
  const WalkResult wr_pf = walk(m, wp_pf, wopt);
  EXPECT(wr_pf.valid);
  const StreamArenaPlan arena_pf = plan_stream_arena(m, wp_pf, wr_pf);
  EXPECT(arena_pf.arena_bytes == 4 * g);
  FlatResourcePlan flat_pf = flatten_resource_plan(m, wr_pf, req_load, 0, nullptr, &wp_pf, &arena_pf);
  rt.enter_prefill(*flat_pf.c_pass());

  EXPECT(rt.last_load_diag().high_zone_surviving_count == 2u);
  EXPECT(rt.last_load_diag().high_zone_surviving_bytes == 4 * g);
  std::vector<int> hz_indices;
  for (int i = 0; i < 4; ++i) {
    const int tid = tids[size_t(i)];
    if (rt.is_high_zone_vram_valid(tid, w_b)) {
      EXPECT(!rt.objects().get(tid).has_host_backing());
      hz_indices.push_back(i);
    } else {
      EXPECT(rt.objects().get(tid).has_host_backing());
    }
  }
  EXPECT(hz_indices.size() == 2u);
  // Stripped stage ops: neither surviving high-zone tid should remain in stage_before_first or steps[].stage.
  auto has_stage_for = [&](int tid) {
    for (const auto& p : rt.lists().stage_before_first)
      if (p.object == tid) return true;
    for (const auto& st : rt.lists().steps)
      for (const auto& p : st.stage)
        if (p.object == tid) return true;
    return false;
  };
  for (int idx : hz_indices) EXPECT(!has_stage_for(tids[size_t(idx)]));

  // Execute the pass on a CUDA stream and verify every pulled weight's arena bytes match its CRC32 bit-for-bit!
  cudaStream_t comp_st = nullptr;
  CK(cudaStreamCreateWithFlags(&comp_st, cudaStreamNonBlocking));
  std::vector<uint8_t> readback(w_b);
  const uint64_t d2d_before = rt.executor().stats().d2d_bytes;
  rt.executor().start_pass(rt.lists(), comp_st);
  for (int i = 0; i < 4; ++i) {
    rt.executor().begin_step(size_t(i));
    const int tid = tids[size_t(i)];
    const uint8_t* dev_p = rt.objects().current_device_ptr(tid, 0, w_b);
    CK(cudaMemcpyAsync(readback.data(), dev_p, w_b, cudaMemcpyDeviceToHost, comp_st));
    CK(cudaStreamSynchronize(comp_st));
    EXPECT(crc32_buf(readback.data(), w_b) == crcs[size_t(i)]);
    rt.executor().end_step(size_t(i));
  }
  rt.executor().finish_pass();
  CK(cudaStreamDestroy(comp_st));
  EXPECT(rt.executor().stats().d2d_bytes - d2d_before == 4 * g);

  // Phase 1 decode evicting one high-zone-only weight (hz_indices[1]) to host_read while keeping hz_indices[0]
  // resident: evicted high-zone weight MUST be safely D2H-saved to host with bit-exact CRC32!
  const int stay_idx = hz_indices[0];
  const int evict_idx = hz_indices[1];
  WalkPlan wp_dec2 = wp_dec;
  wp_dec2.keep[size_t(evict_idx)] = Keep::host_read;
  wp_dec2.host_tier[size_t(evict_idx)] = int8_t(FLYX_RES_HOST_PINNED);
  const WalkResult wr_dec2 = walk(m, wp_dec2);
  FlatResourcePlan flat_dec2 = flatten_resource_plan(m, wr_dec2, req_dec, 0, nullptr, &wp_dec2);
  publish_flat(rt, flat_dec2);
  EXPECT(rt.is_resident_object(tids[size_t(stay_idx)]));
  EXPECT(!rt.objects().get(tids[size_t(stay_idx)]).has_host_backing());
  EXPECT(!rt.is_resident_object(tids[size_t(evict_idx)]));
  EXPECT(rt.objects().get(tids[size_t(evict_idx)]).has_host_backing());
  EXPECT(crc32_buf(rt.objects().get(tids[size_t(evict_idx)]).host_ptr(), w_b) == crcs[size_t(evict_idx)]);
  CK(cudaMemcpy(readback.data(), rt.resident_device_ptr(tids[size_t(stay_idx)]), w_b, cudaMemcpyDeviceToHost));
  EXPECT(crc32_buf(readback.data(), w_b) == crcs[size_t(stay_idx)]);

  // Wider Phase 0 clobbering all 8*g (stream_arena_bytes = 8*g): stay_idx MUST be D2H-saved before clobber!
  FlatResourcePlan flat_wide = flatten_resource_plan(m, wr_pf, req_load, 0, nullptr, &wp_pf, &arena_pf);
  flat_wide.header.stream_arena_bytes = 8 * g;
  rt.enter_prefill(*flat_wide.c_pass());
  EXPECT(rt.last_load_diag().high_zone_surviving_count == 0u);
  EXPECT(rt.objects().get(tids[size_t(stay_idx)]).has_host_backing());
  EXPECT(crc32_buf(rt.objects().get(tids[size_t(stay_idx)]).host_ptr(), w_b) == crcs[size_t(stay_idx)]);
  rt.clear();
}

// A prefill whose arena lies in a range of the pool that no kept slot holds (plan::prefill_arena_offset): above the
// decode layout's end, or over a slot the prefill gives up.  The pass's pulls land there with their own bytes, the kept
// weights are neither moved nor copied on the way in or back, and only a given-up slot is filled again.
static void test_prefill_arena_in_a_free_range() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  if (!flyx::cuda::vmm_supported()) return;

  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();
  const size_t w_b = 2 * g;
  constexpr int kLayers = 5;
  ResourceManifest m;
  for (int i = 0; i < kLayers; ++i) {
    ResourceObject o;
    o.id = i;
    o.key = 0xBD400ull + uint64_t(i);
    o.name = "free_range_" + std::to_string(i);
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, i};
    o.bytes = w_b;
    m.objects.push_back(o);
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L" + std::to_string(i);
    st.visit = st.physical_layer = i;
    st.rows = 16;
    st.uses.push_back({i, 0, w_b, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);
  }
  m.visits = kLayers;

  ManifestRequest req_pf{}, req_dec{};
  req_pf.phase = ManifestPhase::prefill;
  req_pf.rows = req_pf.pass_rows = 16;
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = req_dec.pass_rows = 1;
  WalkPlan wp_load = floor_plan(m);
  wp_load.keep.assign(kLayers, Keep::host_read);
  const WalkResult wr_load = walk(m, wp_load);
  FlatResourcePlan flat_load = flatten_resource_plan(m, wr_load, req_pf, 0, nullptr, &wp_load);
  flat_load.header.stream_arena_bytes = 12 * g;
  place_flat(rt, flat_load);

  std::vector<int> tids(kLayers);
  std::vector<std::vector<uint8_t>> want(kLayers);
  for (int i = 0; i < kLayers; ++i) {
    tids[size_t(i)] = rt.find_object_by_key(m.objects[size_t(i)].key);
    want[size_t(i)].resize(w_b);
    for (size_t b = 0; b < w_b; ++b) want[size_t(i)][b] = uint8_t(b * 31 + (b >> 12) * 7 + size_t(i) * 53);
    rt.objects().ensure_host_backing_range(tids[size_t(i)], 0, w_b, HostTier::pinned);
    std::memcpy(rt.objects().get(tids[size_t(i)]).host_ptr(), want[size_t(i)].data(), w_b);
    rt.objects().add_host_valid_range(tids[size_t(i)], 0, w_b);
  }
  std::vector<uint8_t> got(w_b);
  auto holds = [&](const uint8_t* p, int i) {
    CK(cudaMemcpy(got.data(), p, w_b, cudaMemcpyDeviceToHost));
    return got == want[size_t(i)];
  };

  // Decode: layers 1..4 in [0, 8g), the highest lowest; layer 0 read from host memory.
  WalkPlan wp_dec = floor_plan(m);
  wp_dec.keep.assign(kLayers, Keep::resident);
  wp_dec.keep[0] = Keep::host_read;
  PoolLayoutRequest dec_objects;
  dec_objects.objects = {1, 2, 3, 4};
  const PoolLayout dec_layout = build_pool_layout(m, dec_objects);
  const FlatResourcePlan flat_dec =
      flatten_resource_plan(m, walk(m, wp_dec), req_dec, 0, nullptr, &wp_dec, nullptr, &dec_layout);

  // The decode slots without their weights get them, as bind_paged_weights does after a publish.  Returns how many.
  auto fill = [&] {
    int filled = 0;
    for (int i = 1; i < kLayers; ++i) {
      const int tid = tids[size_t(i)];
      if (rt.is_pool_contents_valid(tid, w_b)) continue;
      CK(cudaMemcpy(rt.objects().current_device_ptr(tid, 0, w_b), want[size_t(i)].data(), w_b, cudaMemcpyHostToDevice));
      rt.mark_runtime_populated(tid, w_b);
      ++filled;
    }
    return filled;
  };
  publish_flat(rt, flat_dec);
  EXPECT(fill() == kLayers - 1);

  // `given_up`: the decode layer the prefill streams beside layer 0 (0: none, both of the arena's slots are layer 0's).
  for (const int given_up : {0, 3}) {
    std::vector<const uint8_t*> at(kLayers, nullptr);
    for (int i = 1; i < kLayers; ++i) {
      at[size_t(i)] = rt.resident_device_ptr(tids[size_t(i)]);
      EXPECT(holds(at[size_t(i)], i));
    }

    WalkPlan wp_pf = wp_dec;
    wp_pf.keep[0] = Keep::streamed;
    if (given_up) wp_pf.keep[size_t(given_up)] = Keep::streamed;
    WalkOptions wopt{};
    wopt.held_granule_bytes = g;
    wopt.stream_arena_kind_mask = kAllObjectClasses;
    const WalkResult wr_pf = walk(m, wp_pf, wopt);
    EXPECT(wr_pf.valid);
    StreamArenaPlan arena = plan_stream_arena(m, wp_pf, wr_pf);
    std::vector<uint8_t> kept(kLayers, 0);
    PoolLayoutRequest pf_objects;
    for (int i = 1; i < kLayers; ++i)
      if (i != given_up) kept[size_t(i)] = 1, pf_objects.objects.push_back(i);
    const auto offset = prefill_arena_offset(dec_layout, kept, arena.arena_bytes, given_up ? 8 * g : 12 * g);
    // Layer 4 lies at 0, 3 at 2g, 2 at 4g, 1 at 6g: the arena takes the room past them, or layer 3's slot.
    EXPECT(offset && *offset == (given_up ? 2 * g : 8 * g));
    if (!offset) return;
    arena.move_to(*offset);
    const PoolLayout pf_layout = build_prefill_resident_slots(m, pf_objects, 0, &dec_layout);
    const FlatResourcePlan flat_pf =
        flatten_resource_plan(m, wr_pf, req_pf, 0, nullptr, &wp_pf, &arena, &pf_layout, &dec_layout);
    EXPECT(flat_pf.header.stream_arena_offset == *offset);
    publish_flat(rt, flat_pf);
    EXPECT(rt.last_load_diag().reloc_count == 0 && rt.last_load_diag().stepc_count == 0);

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    rt.executor().start_pass(rt.lists(), stream);
    for (int i = 0; i < kLayers; ++i) {
      rt.executor().begin_step(size_t(i));
      if (!kept[size_t(i)]) {
        const uint8_t* p = rt.objects().current_device_ptr(tids[size_t(i)], 0, w_b);
        CK(cudaMemcpyAsync(got.data(), p, w_b, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        EXPECT(got == want[size_t(i)]);
      }
      rt.executor().end_step(size_t(i));
    }
    rt.executor().finish_pass();
    CK(cudaStreamDestroy(stream));
    for (int i = 1; i < kLayers; ++i)
      if (kept[size_t(i)]) {
        EXPECT(rt.resident_device_ptr(tids[size_t(i)]) == at[size_t(i)]);
        EXPECT(holds(at[size_t(i)], i));
      }

    publish_flat(rt, flat_dec);
    EXPECT(rt.last_load_diag().reloc_count == 0);
    for (int i = 1; i < kLayers; ++i) {
      EXPECT(rt.resident_device_ptr(tids[size_t(i)]) == at[size_t(i)]);
      EXPECT(rt.is_pool_contents_valid(tids[size_t(i)], w_b) == (kept[size_t(i)] != 0));
    }
    EXPECT(fill() == (given_up ? 1 : 0));
  }
  rt.clear();
}

// A decode publish keeps the pool mapped as far as the prompts' passes reached, past the decode layout: a long prompt's
// passes end on a narrower one, whose arena ends sooner, and the next prompt as long maps nothing again, nor does the
// decode publish between give anything back.  What only a decode layout mapped past every prefill's reach goes back
// when a compacted layout follows it.
static void test_decode_publish_keeps_the_prompts_arena() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  if (!flyx::cuda::vmm_supported()) return;

  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();
  const size_t w_b = 2 * g;
  constexpr int kLayers = 4;
  // The layers' steps carry `rows_bytes` of a pass's rows each: a wide pass's 6 granules, the narrow last pass's 1.
  auto manifest = [&](uint64_t rows_bytes) {
    ResourceManifest m;
    for (int i = 0; i < kLayers; ++i) {
      ResourceObject o;
      o.id = i;
      o.key = 0xBD500ull + uint64_t(i);
      o.name = "keep_reach_" + std::to_string(i);
      o.kind = ObjectKind::dense_weights;
      o.owner = {OwnerKind::layer, i};
      o.bytes = w_b;
      m.objects.push_back(o);
      ResourceStep st;
      st.kind = StepKind::layer;
      st.name = "L" + std::to_string(i);
      st.visit = st.physical_layer = i;
      st.rows = 16;
      st.workspace_bytes = rows_bytes;
      st.uses.push_back({i, 0, w_b, Access::read, 0, 0, 0, 0});
      m.steps.push_back(st);
    }
    m.visits = kLayers;
    return m;
  };
  const ResourceManifest m = manifest(0);
  const ResourceManifest m_wide = manifest(6 * g);
  const ResourceManifest m_narrow = manifest(g);

  ManifestRequest req_pf{}, req_dec{};
  req_pf.phase = ManifestPhase::prefill;
  req_pf.rows = req_pf.pass_rows = 16;
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = req_dec.pass_rows = 1;
  WalkPlan wp_load = floor_plan(m);
  wp_load.keep.assign(kLayers, Keep::host_read);
  FlatResourcePlan flat_load = flatten_resource_plan(m, walk(m, wp_load), req_pf, 0, nullptr, &wp_load);
  flat_load.header.stream_arena_bytes = 32 * g;
  place_flat(rt, flat_load);

  std::vector<int> tids(kLayers);
  std::vector<std::vector<uint8_t>> want(kLayers);
  for (int i = 0; i < kLayers; ++i) {
    tids[size_t(i)] = rt.find_object_by_key(m.objects[size_t(i)].key);
    want[size_t(i)].assign(w_b, uint8_t(0x40 + i));
    rt.objects().ensure_host_backing_range(tids[size_t(i)], 0, w_b, HostTier::pinned);
    std::memcpy(rt.objects().get(tids[size_t(i)]).host_ptr(), want[size_t(i)].data(), w_b);
    rt.objects().add_host_valid_range(tids[size_t(i)], 0, w_b);
  }
  // The decode slots without their weights get them, as bind_paged_weights does after a publish.
  auto fill = [&](std::initializer_list<int> layers) {
    for (const int i : layers) {
      const int tid = tids[size_t(i)];
      if (rt.is_pool_contents_valid(tid, w_b)) continue;
      CK(cudaMemcpy(rt.objects().current_device_ptr(tid, 0, w_b), want[size_t(i)].data(), w_b, cudaMemcpyHostToDevice));
      rt.mark_runtime_populated(tid, w_b);
    }
  };
  // Decode: layers 1..3 resident in [0, 6g) (`compact`: layer 3 alone, in [0, 2g)); layer 0 read from host memory.
  auto decode_layout = [&](bool compact) {
    PoolLayoutRequest objects;
    objects.objects = compact ? std::vector<int>{3} : std::vector<int>{1, 2, 3};
    return build_pool_layout(m, objects);
  };
  auto decode = [&](bool compact, const PoolLayout& layout) {
    WalkPlan wp = floor_plan(m);
    wp.keep.assign(kLayers, compact ? Keep::host_read : Keep::resident);
    wp.keep[0] = Keep::host_read;
    wp.keep[3] = Keep::resident;
    return flatten_resource_plan(m, walk(m, wp), req_dec, 0, nullptr, &wp, nullptr, &layout);
  };
  const PoolLayout dec_layout = decode_layout(false);
  const PoolLayout compact_layout = decode_layout(true);
  const FlatResourcePlan flat_dec = decode(false, dec_layout);
  const FlatResourcePlan flat_compact = decode(true, compact_layout);
  // A pass streams layer 0 past the decode layout, its rows beside it.
  auto prefill = [&](const ResourceManifest& mp) {
    WalkPlan wp = floor_plan(mp);
    wp.keep.assign(kLayers, Keep::resident);
    wp.keep[0] = Keep::streamed;
    WalkOptions wopt{};
    wopt.held_granule_bytes = g;
    wopt.stream_arena_kind_mask = kAllObjectClasses;
    const WalkResult wr = walk(mp, wp, wopt);
    EXPECT(wr.valid);
    StreamArenaPlan arena = plan_stream_arena(mp, wp, wr);
    const std::vector<uint8_t> kept = {0, 1, 1, 1};
    const auto offset = prefill_arena_offset(dec_layout, kept, arena.arena_bytes, 32 * g);
    EXPECT(offset && *offset == 6 * g);
    arena.move_to(offset.value_or(0));
    PoolLayoutRequest objects;
    objects.objects = {1, 2, 3};
    const PoolLayout layout = build_prefill_resident_slots(mp, objects, 0, &dec_layout);
    return flatten_resource_plan(mp, wr, req_pf, 0, nullptr, &wp, &arena, &layout, &dec_layout);
  };
  const FlatResourcePlan flat_wide = prefill(m_wide);
  const FlatResourcePlan flat_narrow = prefill(m_narrow);
  const size_t wide_end = size_t(flat_wide.header.stream_arena_offset + flat_wide.header.stream_arena_bytes);
  const size_t narrow_end = size_t(flat_narrow.header.stream_arena_offset + flat_narrow.header.stream_arena_bytes);
  EXPECT(wide_end % g == 0 && narrow_end % g == 0 && 6 * g < narrow_end && narrow_end < wide_end);

  // No prompt yet: a compacted decode layout gives back the granules only the first one mapped.
  publish_flat(rt, flat_dec);
  fill({1, 2, 3});
  EXPECT(rt.stream_arena_mapped_bytes() == 6 * g);
  publish_flat(rt, flat_compact);
  EXPECT(rt.stream_arena_mapped_bytes() == 2 * g && rt.shared_pool_prefill_reach_bytes() == 0);
  publish_flat(rt, flat_dec);
  fill({1, 2, 3});

  // A long prompt: its wide passes, then the narrow last one.
  publish_flat(rt, flat_wide);
  publish_flat(rt, flat_narrow);
  EXPECT(rt.stream_arena_mapped_bytes() == wide_end && rt.shared_pool_prefill_end_bytes() == narrow_end &&
         rt.shared_pool_prefill_reach_bytes() == wide_end);
  // Its reply's decode layout and the next long prompt: no granule mapped, given back or made.
  rt.reset_load_vmm_stats();
  publish_flat(rt, flat_dec);
  fill({1, 2, 3});
  EXPECT(rt.stream_arena_mapped_bytes() == wide_end);
  publish_flat(rt, flat_wide);
  EXPECT(rt.stream_arena_mapped_bytes() == wide_end);
  const VmmStats st = rt.load_vmm_stats();
  EXPECT(st.map_calls == 0 && st.unmap_calls == 0 && st.access_calls == 0 && st.create_calls == 0 &&
         st.release_calls == 0);
  // A compacted decode layout keeps what the prompts reached too.
  publish_flat(rt, flat_narrow);
  publish_flat(rt, flat_compact);
  EXPECT(rt.stream_arena_mapped_bytes() == wide_end);
  rt.clear();
}

// A decode publish that swaps experts (single copies, pinned on the host while off the device), after a trim gave back
// part of the idle pinned memory (as the one after a prompt does): the evicted experts' host copies land on the pinned
// granules the trim kept, the promoted ones in the device slots the evicted ones leave.  No page is created or
// released, none mapped or unmapped: the trim gave back the free granules the span allocator reaches for last.
static void test_expert_swap_publish_reuses_the_swapped_memory() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  constexpr int kSwap = 6;            // experts evicted, and as many promoted
  constexpr int kExperts = 3 * kSwap;  // [0, kSwap) stay on the device, [kSwap, 2 kSwap) leave it, the rest come in
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses);
  const size_t g = rt.device_pool().granule();
  const size_t e_b = 3 * g - (size_t(64) << 10);
  ResourceManifest m;
  std::vector<int> ex;
  for (int e = 0; e < kExperts; ++e) {
    ResourceObject o;
    o.name = "e" + std::to_string(e);
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, 0};
    o.part = e;
    o.expert_first = uint32_t(e);
    o.expert_count = 1;
    o.bytes = e_b;
    o.key = default_object_key(o.kind, o.owner, e);
    ex.push_back(m.add_object(o));
  }
  m.visits = 1;
  ResourceStep st;
  st.kind = StepKind::layer;
  st.name = "L0";
  st.physical_layer = 0;
  st.rows = 1;
  for (const auto& o : m.objects) st.uses.push_back({o.id, 0, o.bytes, Access::read, 0, 0, 0, 0});
  m.steps.push_back(st);

  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = 1;
  WalkPlan wp_load = floor_plan(m);
  const FlatResourcePlan flat_load = flatten_resource_plan(m, walk(m, wp_load), req, 0, nullptr, &wp_load);
  place_flat(rt, flat_load);
  std::vector<int> tids;
  std::vector<std::vector<uint8_t>> want;
  for (const auto& o : m.objects) {  // pinned host copies, packed in expert order
    const int t = rt.find_object_by_key(o.key);
    tids.push_back(t);
    rt.objects().ensure_host_backing_range(t, 0, e_b, HostTier::pinned);
    want.emplace_back(e_b);
    for (size_t i = 0; i < e_b; ++i) want.back()[i] = uint8_t(size_t(o.id) * 41 + i * 13 + (i >> 9));
    std::memcpy(rt.objects().get(t).host_ptr(), want.back().data(), e_b);
    rt.objects().add_host_valid_range(t, 0, e_b);
  }

  // `on_device` on the device, the others pinned on the host.
  PoolLayout layout;
  req.phase = ManifestPhase::decode;
  auto decode_plan = [&](const std::vector<int>& on_device) {
    WalkPlan wp = floor_plan(m);
    wp.keep.assign(m.objects.size(), Keep::host_read);
    wp.ownership.assign(m.objects.size(), OwnershipPolicy::single_copy);
    wp.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_PINNED));
    PoolLayoutRequest lreq;
    for (int e : on_device) {
      wp.keep[size_t(ex[size_t(e)])] = Keep::resident;
      wp.host_tier[size_t(ex[size_t(e)])] = int8_t(FLYX_RES_HOST_NONE);
      lreq.objects.push_back(ex[size_t(e)]);
    }
    layout = layout.slots.empty() ? build_pool_layout(m, lreq)
                                  : update_pool_layout(m, lreq, &layout, rt.stream_arena_mapped_bytes());
    EXPECT(layout.valid);
    FlatResourcePlan flat = flatten_resource_plan(m, walk(m, wp), req, 0, nullptr, &wp, nullptr, &layout);
    // The core's kept room: the load's pinned peak stays in the decode's (plan::kept_pinned_bytes, budgets unchecked).
    flat.header.pinned_peak_bytes = std::max(flat.header.pinned_peak_bytes, flat_load.header.pinned_peak_bytes);
    return flat;
  };
  auto experts = [](int lo, int hi) {
    std::vector<int> v;
    for (int e = lo; e < hi; ++e) v.push_back(e);
    return v;
  };
  auto device_holds = [&](int e) {
    std::vector<uint8_t> b(e_b);
    CK(cudaMemcpy(b.data(), rt.resident_device_ptr(tids[size_t(e)]), e_b, cudaMemcpyDeviceToHost));
    return b == want[size_t(e)];
  };
  auto host_holds = [&](int e) {
    const auto& rec = rt.objects().get(tids[size_t(e)]);
    return rec.host_tier == HostTier::pinned && rec.host_range_valid(0, e_b) &&
           std::memcmp(rec.host_ptr(), want[size_t(e)].data(), e_b) == 0;
  };

  // The first 2 kSwap experts come to the device: their pinned memory, at the bottom of the pool, is idle.
  publish_flat(rt, decode_plan(experts(0, 2 * kSwap)));
  for (int e = 0; e < 2 * kSwap; ++e) EXPECT(device_holds(e) && !rt.objects().get(tids[size_t(e)]).has_host_backing());
  // A trim keeps the granules kSwap experts' copies take idle and gives the rest back.
  const size_t backed_before_trim = rt.objects().host_arena(HostTier::pinned).backed_bytes();
  rt.trim_host_pool_reclaiming(vmm::round_up(kSwap * e_b, g));
  const size_t backed = rt.objects().host_arena(HostTier::pinned).backed_bytes();
  const size_t created = rt.host_pool().created_bytes();
  EXPECT(backed < backed_before_trim);

  // The swap: [kSwap, 2 kSwap) leave the device, [2 kSwap, 3 kSwap) come in.
  rt.reset_load_vmm_stats();
  std::vector<int> after = experts(0, kSwap);
  for (int e : experts(2 * kSwap, kExperts)) after.push_back(e);
  publish_flat(rt, decode_plan(after), false, std::numeric_limits<size_t>::max(),
               created + rt.transfer_engine().total_accounted_pinned_bytes());
  const VmmStats s = rt.load_vmm_stats();
  EXPECT(rt.last_load_diag().retire_count == size_t(kSwap) && rt.last_load_diag().stepc_count == size_t(kSwap));
  EXPECT(s.create_calls == 0 && s.release_calls == 0);
  EXPECT(s.map_calls == 0 && s.unmap_calls == 0 && s.access_calls == 0);
  EXPECT(rt.host_pool().created_bytes() == created);
  EXPECT(rt.objects().host_arena(HostTier::pinned).backed_bytes() == backed);
  for (int e = 0; e < kExperts; ++e) EXPECT(e < kSwap || e >= 2 * kSwap ? device_holds(e) : host_holds(e));
  rt.clear();
}

// The stage ring tests' prompt: kStageRingSteps layer steps, each reading two dense weights of kStageRingPiece bytes
// (L<s>_p0 and L<s>_p1), staged rings of 3 and 4.5 MiB (two and three batches ahead), of a size no pool granule has.
constexpr size_t kStageRingPiece = size_t(768) << 10;
constexpr int kStageRingSteps = 5;
static flyx::interfaces::ResourceManifest stage_ring_layers() {
  using namespace flyx::interfaces;
  ResourceManifest m;
  for (int s = 0; s < kStageRingSteps; ++s) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L" + std::to_string(s);
    st.visit = s;
    st.physical_layer = s;
    for (int p = 0; p < 2; ++p) {
      ResourceObject o;
      o.name = st.name + "_p" + std::to_string(p);
      o.kind = ObjectKind::dense_weights;
      o.owner = {OwnerKind::layer, s};
      o.part = p;
      o.bytes = kStageRingPiece;
      st.uses.push_back({m.add_object(o), 0, kStageRingPiece, Access::read, 0, 0, 0, 0});
    }
    m.steps.push_back(std::move(st));
  }
  return m;
}

// Two prompts whose stage needs differ (the second stages two batches ahead instead of three): core's walk keeps the
// ring the first one page-locked (kept_stage_ring_bytes), so the second publish, with pinned memory at its ceiling,
// neither frees nor page-locks a ring, and its pass stages every piece through the larger ring intact.
static void test_prompt_passes_keep_the_stage_ring() {
  using namespace flyx::interfaces;
  std::mutex mu;
  std::vector<int64_t> pinned_deltas;
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {},
                  [&](int64_t d) {
                    std::lock_guard<std::mutex> lk(mu);
                    pinned_deltas.push_back(d);
                  },
                  /*register_audit=*/true);
  ResourceManifest m = stage_ring_layers();
  flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
  wp.host_pageable.assign(m.objects.size(), 1);
  wp.pull_ahead = 1;
  auto ring_deltas = [&](size_t ring) {
    std::lock_guard<std::mutex> lk(mu);
    return std::count_if(pinned_deltas.begin(), pinned_deltas.end(),
                         [&](int64_t d) { return size_t(d < 0 ? -d : d) == ring; });
  };
  CudaStream compute;
  compute.create();
  auto run_pass = [&] {
    rt.executor().reset_stats();
    rt.executor().start_pass(rt.lists(), compute);
    for (int s = 0; s < kStageRingSteps; ++s) {
      rt.executor().begin_step(size_t(s));
      for (const StepUse& u : m.steps[size_t(s)].uses) {
        const uint8_t* dptr = rt.objects().current_device_ptr(rt.find_object_by_key(m.objects[size_t(u.object)].key));
        uint32_t first_w = 0, last_w = 0;
        CK(cudaMemcpyAsync(&first_w, dptr, 4, cudaMemcpyDeviceToHost, compute));
        CK(cudaMemcpyAsync(&last_w, dptr + kStageRingPiece - 4, 4, cudaMemcpyDeviceToHost, compute));
        CK(cudaStreamSynchronize(compute));
        const uint32_t tag = 0x52000000u + uint32_t(u.object) * 0x10000u;
        EXPECT(first_w == tag && last_w == tag + uint32_t(kStageRingPiece / 4 - 1));
      }
      rt.executor().end_step(size_t(s));
    }
    rt.executor().finish_pass();
    EXPECT(rt.executor().stats().stage_bytes == m.objects.size() * kStageRingPiece);
  };

  // The first prompt stages three batches ahead: a 4.5 MiB ring, page-locked once.
  flyx::plan::WalkPlan first = wp;
  first.stage_ahead = 2;
  const auto wr1 = flyx::plan::walk(m, first);
  EXPECT(wr1.valid && wr1.stage_ring_bytes == 6 * kStageRingPiece);
  const auto arena1 = flyx::plan::plan_stream_arena(m, first, wr1);
  ManifestRequest req;
  req.rows = 1;
  req.pass_rows = 1;
  const auto flat1 = flyx::plan::flatten_resource_plan(m, wr1, req, 0, nullptr, &first, &arena1);
  publish_flat(rt, flat1);
  for (size_t i = 0; i < m.objects.size(); ++i) {
    const int tid = rt.find_object_by_key(m.objects[i].key);
    rt.objects().ensure_host_backing(tid, kStageRingPiece, HostTier::pageable);
    uint8_t* buf = rt.objects().get(tid).host_ptr();
    for (size_t off = 0; off < kStageRingPiece; off += 4) {
      const uint32_t v = 0x52000000u + uint32_t(i) * 0x10000u + uint32_t(off / 4);
      std::memcpy(buf + off, &v, 4);
    }
    rt.objects().add_host_valid_range(tid, 0, kStageRingPiece);
  }
  run_pass();
  const size_t ring = rt.executor().stage_ring_bytes();
  const uint8_t* ring_buf = rt.transfer_engine().pass_stage_buf();
  EXPECT(ring == wr1.stage_ring_bytes && ring_deltas(ring) == 1);

  // The second stages two batches ahead: it needs 3 MiB, and the walk keeps the held 4.5 MiB ring.
  flyx::plan::WalkPlan second = wp;
  second.stage_ahead = 1;
  EXPECT(flyx::plan::walk(m, second).stage_ring_bytes == 4 * kStageRingPiece);
  flyx::plan::WalkOptions held;
  held.stage_ring_floor_bytes = ring;
  const auto wr2 = flyx::plan::walk(m, second, held);
  EXPECT(wr2.valid && wr2.stage_ring_bytes == ring && flyx::plan::walk_stage_ring_alloc_bytes(wr2) == 0);
  const auto arena2 = flyx::plan::plan_stream_arena(m, second, wr2);
  const auto flat2 = flyx::plan::flatten_resource_plan(m, wr2, req, 0, nullptr, &second, &arena2);
  const size_t at_ceiling = rt.host_pool().created_bytes() + rt.transfer_engine().total_accounted_pinned_bytes();
  {
    std::lock_guard<std::mutex> lk(mu);
    pinned_deltas.clear();
  }
  publish_flat(rt, flat2, /*preserve_resident_kv=*/false, std::numeric_limits<size_t>::max(), at_ceiling);
  EXPECT(ring_deltas(ring) == 0 && ring_deltas(wr2.stage_ring_bytes) == 0);
  EXPECT(rt.executor().stage_ring_bytes() == ring && rt.transfer_engine().pass_stage_buf() == ring_buf);
  run_pass();
}

// A decode publish that drops the held stage ring (no pinned room beside it for its write-combined copies) budgets the
// transfers on the pinned ceiling taken again after the drop.  The ceiling here grows with what the transfer engine
// holds and leaves the host pool no room, as Linux's map-count room does: the ceiling taken with the ring held, kept,
// would count the ring's freed room twice.
static void test_decode_dropping_the_stage_ring_counts_its_room_once() {
  using namespace flyx::interfaces;
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/true);
  ResourceManifest m = stage_ring_layers();
  flyx::plan::WalkPlan prompt = flyx::plan::floor_plan(m);
  prompt.host_pageable.assign(m.objects.size(), 1);
  prompt.pull_ahead = 1;
  prompt.stage_ahead = 2;
  const auto wr = flyx::plan::walk(m, prompt);
  EXPECT(wr.valid && wr.stage_ring_bytes == 6 * kStageRingPiece);
  const auto arena = flyx::plan::plan_stream_arena(m, prompt, wr);
  ManifestRequest req;
  req.rows = 1;
  req.pass_rows = 1;
  publish_flat(rt, flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &prompt, &arena));
  const size_t ring = rt.executor().stage_ring_bytes();
  EXPECT(ring == wr.stage_ring_bytes);

  const size_t pool_cap = rt.host_pool().created_bytes();
  rt.set_pinned_ceiling([&] { return pool_cap + rt.transfer_engine().total_accounted_pinned_bytes(); });
  flyx::plan::WalkPlan dec = flyx::test::keep_everything(m, flyx::plan::Keep::resident);
  const auto wr_dec = flyx::plan::walk(m, dec);
  EXPECT(wr_dec.valid);
  ManifestRequest dec_req;
  dec_req.phase = ManifestPhase::decode;
  dec_req.round_rows = 1;
  const auto arena_dec = flyx::plan::plan_stream_arena(m, dec, wr_dec);
  const auto flat_dec = flyx::plan::flatten_resource_plan(m, wr_dec, dec_req, 0, nullptr, &dec, &arena_dec);
  const size_t held_before = rt.transfer_engine().total_accounted_pinned_bytes();
  publish_flat(rt, flat_dec, /*preserve_resident_kv=*/false, std::numeric_limits<size_t>::max(),
               pool_cap + held_before);
  EXPECT(rt.executor().stage_ring_bytes() == 0);
  const size_t held_after = rt.transfer_engine().total_accounted_pinned_bytes();
  EXPECT(held_after + ring <= held_before);
  const size_t created = rt.host_pool().created_bytes();
  const size_t ceiling_after = pool_cap + held_after;
  EXPECT(rt.transfer_engine().transient_pin_limit() == ceiling_after - std::min(ceiling_after, created));
  rt.clear();
}

// A publish that moves a pool slot in place, gives back the pool's mapped tail under a tight device ceiling and pins a
// new object on its own VA maps the pin with the granules the tail gave back: it creates none, and the pool lends no
// more at its peak than the plan before it (`mapped`).  `refused`: the tail gives back less than the pin maps and the
// pool may create nothing, so the publish is refused, before the relocation, with the decode plan whole.
// The others have the driver refuse the pin's mapping, once the copies inside the pool have run and the pool holds its
// tail for the pin; the decode plan's slots are bound again, and what its weights lost is settled:
//   `refused_late`: the tail is still mapped, so its two slots stand over their own bytes, layer 2's only copy among
//     them; the slot the move wrote over is read from host memory again.
//   `refused_late_tail_unmapped`: the pool had taken the tail's granules, so its two slots come back on other pages
//     and are read again too (layer 2 has a host copy here).
//   `lost_with_the_tail`: the same while the pool holds layer 2's only copy.
//   `lost_under_a_move`: the prefill keeps layer 3 too, the pool its only copy: it moves to the pool's bottom and
//     layer 2 onto its slot, inside what the pool keeps mapped.
//   `lost_after_promotion`: the prefill brings layer 0 into the pool from page-locked memory, which the copy then
//     releases; the decode plan reads it from there.
enum class LateHold {
  mapped,
  refused,
  refused_late,
  refused_late_tail_unmapped,
  lost_with_the_tail,
  lost_under_a_move,
  lost_after_promotion,
};

static void check_new_fixed_hold_after_the_pool_tail(LateHold what) {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  if (!flyx::cuda::vmm_supported()) return;

  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();
  const size_t w_b = 2 * g;
  constexpr int kLayers = 5;
  ResourceManifest m;
  for (int i = 0; i < kLayers; ++i) {
    ResourceObject o;
    o.id = i;
    o.key = 0xBD500ull + uint64_t(i);
    o.name = "tail_to_fixed_" + std::to_string(i);
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, i};
    o.bytes = w_b;
    m.objects.push_back(o);
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L" + std::to_string(i);
    st.visit = st.physical_layer = i;
    st.rows = 16;
    st.uses.push_back({i, 0, w_b, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);
  }
  m.visits = kLayers;

  ManifestRequest req_pf{}, req_dec{};
  req_pf.phase = ManifestPhase::prefill;
  req_pf.rows = req_pf.pass_rows = 16;
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = req_dec.pass_rows = 1;
  WalkPlan wp_load = floor_plan(m);
  wp_load.keep.assign(kLayers, Keep::host_read);
  FlatResourcePlan flat_load = flatten_resource_plan(m, walk(m, wp_load), req_pf, 0, nullptr, &wp_load);
  flat_load.header.stream_arena_bytes = 12 * g;
  place_flat(rt, flat_load);

  std::vector<int> tids(kLayers);
  std::vector<std::vector<uint8_t>> want(kLayers);
  for (int i = 0; i < kLayers; ++i) {
    tids[size_t(i)] = rt.find_object_by_key(m.objects[size_t(i)].key);
    want[size_t(i)].resize(w_b);
    for (size_t b = 0; b < w_b; ++b) want[size_t(i)][b] = uint8_t(b * 29 + (b >> 12) * 5 + size_t(i) * 61);
    rt.objects().ensure_host_backing_range(tids[size_t(i)], 0, w_b, HostTier::pinned);
    std::memcpy(rt.objects().get(tids[size_t(i)]).host_ptr(), want[size_t(i)].data(), w_b);
    rt.objects().add_host_valid_range(tids[size_t(i)], 0, w_b);
  }

  // Decode: layers 1..4 in the pool's [0, 8g) (4 at 0, 3 at 2g, 2 at 4g, 1 at 6g); layer 0 read from host memory.
  WalkPlan wp_dec = floor_plan(m);
  wp_dec.keep.assign(kLayers, Keep::resident);
  wp_dec.keep[0] = Keep::host_read;
  PoolLayoutRequest dec_objects;
  dec_objects.objects = {1, 2, 3, 4};
  const PoolLayout dec_layout = build_pool_layout(m, dec_objects);
  const PoolSlotLayout* dec_2 = flyx::test::slot_of(dec_layout, 2);
  EXPECT(dec_2 && dec_2->offset == 4 * g);
  publish_flat(rt, flatten_resource_plan(m, walk(m, wp_dec), req_dec, 0, nullptr, &wp_dec, nullptr, &dec_layout));
  EXPECT(rt.stream_arena_mapped_bytes() == 8 * g);
  for (int i = 1; i < kLayers; ++i) {
    CK(cudaMemcpy(rt.objects().current_device_ptr(tids[size_t(i)], 0, w_b), want[size_t(i)].data(), w_b,
                  cudaMemcpyHostToDevice));
    rt.mark_runtime_populated(tids[size_t(i)], w_b);
  }
  // A pageable copy may still be landing when the publish's own streams relocate into its range (layer 2 onto layer
  // 4's [0, 2g)).
  CK(cudaDeviceSynchronize());
  const bool refused = what == LateHold::refused;
  const bool refused_late = what != LateHold::mapped && !refused;
  const bool tail_unmapped =
      what == LateHold::refused_late_tail_unmapped || what == LateHold::lost_with_the_tail;
  const bool lost = what == LateHold::lost_with_the_tail || what == LateHold::lost_under_a_move ||
                    what == LateHold::lost_after_promotion;
  // Layer 2's only copy is the pool's: moving its slot is a device-to-device relocation, made in place.  A weight held
  // on the host too moves the same way while its slot is valid.
  const bool single_copy = what != LateHold::refused_late_tail_unmapped;
  std::vector<int> only_in_pool;
  if (single_copy) only_in_pool.push_back(2);
  if (what == LateHold::lost_under_a_move) only_in_pool.push_back(3);
  for (int i : only_in_pool) rt.objects().release_host_backing(tids[size_t(i)]);
  EXPECT(rt.objects().get(tids[2]).has_host_copy() == !single_copy);

  // Prefill: layer 2 moves to the pool's bottom, layer 0 is pinned on its own VA, the others are read from host
  // memory.  Under a 6g ceiling beside layer 0's 2g the pool keeps 4g mapped: 4g of its tail go back, 2g of which
  // layer 0 maps.  `lost_under_a_move` keeps layer 3 below layer 2; `lost_after_promotion` has layer 0 in the pool,
  // above layer 2, in place of the pin.
  const bool promoted = what == LateHold::lost_after_promotion;
  WalkPlan wp_pf = floor_plan(m);
  wp_pf.keep.assign(kLayers, Keep::host_read);
  wp_pf.ownership.assign(kLayers, OwnershipPolicy::keep_host_for_streaming);
  wp_pf.host_tier.assign(kLayers, int8_t(FLYX_RES_HOST_PINNED));
  PoolLayoutRequest pf_objects;
  pf_objects.objects = {0, 2};
  if (what == LateHold::lost_under_a_move) pf_objects.objects.push_back(3);
  for (int i : pf_objects.objects) wp_pf.keep[size_t(i)] = Keep::resident;
  if (promoted) only_in_pool.push_back(0);  // once the publish has copied it there
  for (int i : only_in_pool) {
    wp_pf.ownership[size_t(i)] = OwnershipPolicy::single_copy;
    wp_pf.host_tier[size_t(i)] = int8_t(FLYX_RES_HOST_NONE);
  }
  WalkOptions wopt{};
  wopt.held_granule_bytes = g;
  wopt.stream_arena_kind_mask = kAllObjectClasses;
  const WalkResult wr_pf = walk(m, wp_pf, wopt);
  EXPECT(wr_pf.valid);
  pf_objects.fixed_va.assign(kLayers, 0);
  pf_objects.fixed_va[0] = promoted ? 0 : 1;
  const PoolLayout pf_layout = build_prefill_resident_slots(m, pf_objects, 0);
  const PoolSlotLayout* pf_2 = flyx::test::slot_of(pf_layout, 2);
  if (what == LateHold::lost_under_a_move) {
    const PoolSlotLayout* pf_3 = flyx::test::slot_of(pf_layout, 3);
    EXPECT(pf_3 && pf_3->offset == 0 && pf_2 && pf_2->offset == 2 * g);
  } else {
    EXPECT(pf_2 && pf_2->offset == 0);
  }
  if (promoted) {
    const PoolSlotLayout* pf_0 = flyx::test::slot_of(pf_layout, 0);
    EXPECT(pf_0 && pf_0->offset == 2 * g);
  }
  const FlatResourcePlan flat_pf =
      flatten_resource_plan(m, wr_pf, req_pf, 0, nullptr, &wp_pf, nullptr, &pf_layout, &dec_layout);
  std::vector<uint8_t> got(w_b);
  const size_t dec_offset[kLayers] = {0, 6 * g, 4 * g, 2 * g, 0};
  const auto slot_bytes = [&](int layer) -> const std::vector<uint8_t>& {
    CK(cudaMemcpy(got.data(), rt.resident_device_ptr(tids[size_t(layer)]), w_b, cudaMemcpyDeviceToHost));
    return got;
  };
  if (refused) {
    // Under a 9g ceiling the pool keeps 7g mapped: its tail gives back 1g of the 2g layer 0 maps, and the pool, with
    // nothing idle, may not create the other.
    rt.device_pool().trim(0);
    rt.device_pool().set_cap_bytes(rt.device_pool().created_bytes());
    std::string refusal;
    try {
      publish_flat(rt, flat_pf, /*preserve_resident_kv=*/false, /*live_device_ceiling=*/9 * g);
    } catch (const OutOfDeviceMemory& e) {
      refusal = e.what();
    }
    EXPECT(refusal.find("paged pool cap reached") != std::string::npos);
    // The decode plan is whole: every slot where it was with its own bytes, and the host copies kept.
    EXPECT(rt.stream_arena_mapped_bytes() == 8 * g);
    for (int i = 1; i < kLayers; ++i) {
      const int tid = tids[size_t(i)];
      EXPECT(rt.resident_device_ptr(tid) == rt.objects().arena().ptr() + dec_offset[i]);
      EXPECT(rt.is_pool_contents_valid(tid, w_b));
      EXPECT(slot_bytes(i) == want[size_t(i)]);
      EXPECT(rt.objects().get(tid).has_host_copy() == (i != 2));
    }
    rt.device_pool().set_cap_bytes(std::numeric_limits<size_t>::max());
  }
  if (refused_late) {
    // The refusal comes once the copies inside the pool have settled and the pool holds its tail; the pool takes the
    // tail's granules first where the case says so, as it does for a pin it then fails to map.
    const std::string refusal = "the pin's mapping refused (test)";
    rt.set_late_hold_fault_for_test([&rt, tail_unmapped, refusal] {
      if (tail_unmapped) rt.device_pool().trim(0);
      throw OutOfDeviceMemory(refusal);
    });
    std::string out_of_memory, state_lost;
    try {
      publish_flat(rt, flat_pf, /*preserve_resident_kv=*/false, /*live_device_ceiling=*/6 * g);
    } catch (const OutOfDeviceMemory& e) {
      out_of_memory = e.what();
    } catch (const DeviceStateLost& e) {
      state_lost = e.what();
    }
    rt.set_late_hold_fault_for_test({});
    if (lost) {
      // A weight the decode plan reads has no copy left: the refusal is named, and nothing is served from here.
      EXPECT(out_of_memory.empty());
      EXPECT(state_lost.find(refusal) != std::string::npos);
      rt.clear();
      return;
    }
    EXPECT(out_of_memory == refusal);
    // The decode plan's slots are bound where they were.  Layer 4's holds layer 2's bytes, and the tail's two are
    // other pages where the pool took its granules: those are valid no longer and have their host copies.
    EXPECT(rt.stream_arena_mapped_bytes() == 8 * g);
    for (int i = 1; i < kLayers; ++i) {
      const int tid = tids[size_t(i)];
      const bool stands = i == 3 || (i != 4 && !tail_unmapped);
      EXPECT(rt.resident_device_ptr(tid) == rt.objects().arena().ptr() + dec_offset[i]);
      EXPECT(rt.is_pool_contents_valid(tid, w_b) == stands);
      EXPECT(stands || rt.objects().get(tid).has_host_copy());
      if (stands) EXPECT(slot_bytes(i) == want[size_t(i)]);
    }
    EXPECT(slot_bytes(4) == want[2]);
    if (!tail_unmapped) {
      // The decode plan's bind reads layer 4 from host memory again, over layer 2's bytes.
      std::array<uint8_t*, kLayers> bound{};
      std::vector<PagedDenseTestBinding> dense;
      for (int i = 0; i < kLayers; ++i) {
        PagedDenseTestBinding d;
        d.tid = tids[size_t(i)];
        d.kind = int(ObjectClass::dense_weights);
        d.layer_index = i;
        d.packed_bytes = w_b;
        d.target_ptr = &bound[size_t(i)];
        dense.push_back(d);
      }
      install_paged_weight_bindings_for_test(&bm, dense, {});
      bind_paged_weights(&bm);
      CK(cudaDeviceSynchronize());
      for (int i = 1; i < kLayers; ++i) {
        EXPECT(rt.is_pool_contents_valid(tids[size_t(i)], w_b));
        EXPECT(slot_bytes(i) == want[size_t(i)]);
      }
    }
  }
  const size_t peak_before = rt.device_pool().peak_lent_bytes();
  rt.reset_load_vmm_stats();
  publish_flat(rt, flat_pf, /*preserve_resident_kv=*/false, /*live_device_ceiling=*/(refused ? 9 : 6) * g);
  EXPECT(rt.stream_arena_mapped_bytes() == (refused ? 7 : 4) * g);
  EXPECT(rt.is_resident_object(tids[0]));
  EXPECT(rt.objects().current_device_ptr(tids[0]) == rt.objects().get(tids[0]).fixed_device_ptr());
  EXPECT(rt.resident_device_ptr(tids[2]) == rt.objects().arena().ptr());
  if (tail_unmapped) {
    // Layer 2's slot was valid no longer: nothing is moved from it, and its new slot waits for the bind's copy.
    EXPECT(rt.last_load_diag().reloc_count == 0);
    EXPECT(!rt.is_pool_contents_valid(tids[2], w_b));
  } else {
    EXPECT(rt.last_load_diag().reloc_count == 1);
    EXPECT(rt.load_vmm_stats().create_calls == (refused ? 1u : 0u));
    if (what == LateHold::mapped) EXPECT(rt.device_pool().peak_lent_bytes() == peak_before);
    EXPECT(slot_bytes(2) == want[2]);
  }
  rt.clear();
}

static void test_new_fixed_hold_takes_the_granules_the_pool_tail_gave_back() {
  check_new_fixed_hold_after_the_pool_tail(LateHold::mapped);
}

static void test_refused_fixed_hold_after_the_pool_tail_moves_nothing() {
  check_new_fixed_hold_after_the_pool_tail(LateHold::refused);
}

static void test_fixed_hold_refused_after_the_move_reads_the_overwritten_slot_again() {
  check_new_fixed_hold_after_the_pool_tail(LateHold::refused_late);
}

static void test_fixed_hold_refused_after_the_tail_was_unmapped_reads_its_slots_again() {
  check_new_fixed_hold_after_the_pool_tail(LateHold::refused_late_tail_unmapped);
}

static void test_fixed_hold_refused_after_an_only_copy_went_with_the_tail_is_fatal() {
  check_new_fixed_hold_after_the_pool_tail(LateHold::lost_with_the_tail);
}

static void test_fixed_hold_refused_after_a_move_onto_an_only_copy_is_fatal() {
  check_new_fixed_hold_after_the_pool_tail(LateHold::lost_under_a_move);
}

static void test_fixed_hold_refused_after_a_promotion_released_its_source_is_fatal() {
  check_new_fixed_hold_after_the_pool_tail(LateHold::lost_after_promotion);
}

// Regression (multi-turn HTTP 500 "drafter ... DFlash2 selector codebooks is session-resident with no host copy"): a
// single-copy weight that only decode reads (a drafter part never in prefill's manifest, like DFlash2's selector
// codebooks) loses its host copy on turn 1's decode publish.  Turn 2's prefill leaves it in the shared pool's high zone
// (above the prefill arena, not retired), where no step pulls it: bind_paged_weights must accept it there instead of
// refusing the plan, and turn 2's decode finds its bytes intact in the same slot.
static void test_high_zone_decode_only_weight_survives_prefill_bind() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  if (!flyx::cuda::vmm_supported()) return;

  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();
  const size_t w_b = 2 * g;

  // Object 0 is the decode-only weight (layer 0: the reverse-layer watermark puts it highest in the decode pool,
  // [6g, 8g)); objects 1..3 are layers 1..3, which prefill streams.  Decode's manifest reads all four; prefill's never
  // reads object 0.
  ResourceManifest m_dec;
  for (int i = 0; i < 4; ++i) {
    ResourceObject o;
    o.id = i;
    o.key = 0xBC300ull + uint64_t(i);
    o.name = i == 0 ? "hz_decode_only" : "hz_layer_" + std::to_string(i);
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, i};
    o.part = 0;
    o.bytes = w_b;
    m_dec.objects.push_back(o);
  }
  for (int i = 0; i < 4; ++i) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L" + std::to_string(i);
    st.visit = i;
    st.physical_layer = i;
    st.rows = 16;
    st.uses.push_back({i, 0, w_b, Access::read, 0, 0, 0, 0});
    m_dec.steps.push_back(st);
  }
  m_dec.visits = 4;
  ResourceManifest m_pf = m_dec;
  m_pf.steps[0].uses.clear();

  // Load: everything host_read, 10g of shared-pool VA.
  WalkPlan wp_load = floor_plan(m_pf);
  wp_load.keep = {Keep::host_read, Keep::host_read, Keep::host_read, Keep::host_read};
  const WalkResult wr_load = walk(m_pf, wp_load);
  ManifestRequest req_pf{};
  req_pf.phase = ManifestPhase::prefill;
  req_pf.rows = req_pf.pass_rows = 16;
  FlatResourcePlan flat_load = flatten_resource_plan(m_pf, wr_load, req_pf, 0, nullptr, &wp_load);
  flat_load.header.stream_arena_bytes = 10 * g;
  place_flat(rt, flat_load);

  std::array<int, 4> tids{};
  std::array<uint8_t*, 4> bound{};
  std::vector<PagedDenseTestBinding> dense_descs;
  for (int i = 0; i < 4; ++i) {
    tids[size_t(i)] = rt.find_object_by_key(m_dec.objects[size_t(i)].key);
    EXPECT(tids[size_t(i)] >= 0);
    rt.objects().ensure_host_backing(tids[size_t(i)], w_b, HostTier::pinned);
    std::memset(rt.objects().get(tids[size_t(i)]).host_ptr(), uint8_t(0xC0 + i), w_b);
    rt.objects().add_host_valid_range(tids[size_t(i)], 0, w_b);
    PagedDenseTestBinding d;
    d.tid = tids[size_t(i)];
    d.kind = int(ObjectClass::dense_weights);
    d.layer_index = i;
    d.packed_bytes = w_b;
    d.target_ptr = &bound[size_t(i)];
    d.gpu_accessible = true;
    dense_descs.push_back(d);
  }
  install_paged_weight_bindings_for_test(&bm, dense_descs, {});
  const int dec_only = tids[0];

  // Turn 1 decode: all four single-copy resident; publishing it releases every host copy.
  WalkPlan wp_dec = floor_plan(m_dec);
  wp_dec.keep = {Keep::resident, Keep::resident, Keep::resident, Keep::resident};
  wp_dec.ownership = {OwnershipPolicy::single_copy, OwnershipPolicy::single_copy,
                      OwnershipPolicy::single_copy, OwnershipPolicy::single_copy};
  wp_dec.host_tier = {int8_t(FLYX_RES_HOST_NONE), int8_t(FLYX_RES_HOST_NONE),
                      int8_t(FLYX_RES_HOST_NONE), int8_t(FLYX_RES_HOST_NONE)};
  const WalkResult wr_dec = walk(m_dec, wp_dec);
  EXPECT(wr_dec.valid);
  ManifestRequest req_dec{};
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = req_dec.pass_rows = 1;
  FlatResourcePlan flat_dec = flatten_resource_plan(m_dec, wr_dec, req_dec, 0, nullptr, &wp_dec);
  publish_flat(rt, flat_dec);
  bind_paged_weights(&bm);
  for (int i = 0; i < 4; ++i) {
    EXPECT(rt.is_resident_object(tids[size_t(i)]));
    EXPECT(!rt.objects().get(tids[size_t(i)]).has_host_backing());
    EXPECT(rt.is_pool_contents_valid(tids[size_t(i)], w_b));
  }
  const uint8_t* const dec_only_ptr = rt.resident_device_ptr(dec_only);
  EXPECT(dec_only_ptr != nullptr && rt.objects().get(dec_only).resident_pool_offset >= 4 * g);

  // Turn 2 prefill streams layers 1..3 through a 4g arena; the decode-only weight sits above it, unread.
  WalkPlan wp_pf = floor_plan(m_pf);
  wp_pf.keep = {Keep::streamed, Keep::streamed, Keep::streamed, Keep::streamed};
  wp_pf.host_pageable = {1, 1, 1, 1};
  wp_pf.pull_ahead = 1;
  wp_pf.stage_ahead = 1;
  WalkOptions wopt{};
  wopt.held_granule_bytes = g;
  wopt.stream_arena_kind_mask = kAllObjectClasses;
  const WalkResult wr_pf = walk(m_pf, wp_pf, wopt);
  EXPECT(wr_pf.valid);
  const StreamArenaPlan arena_pf = plan_stream_arena(m_pf, wp_pf, wr_pf);
  EXPECT(arena_pf.arena_bytes == 4 * g);
  FlatResourcePlan flat_pf = flatten_resource_plan(m_pf, wr_pf, req_pf, 0, nullptr, &wp_pf, &arena_pf);
  rt.enter_prefill(*flat_pf.c_pass());
  EXPECT(!rt.lists().steps.empty());
  EXPECT(!rt.is_resident_object(dec_only));
  EXPECT(!rt.objects().get(dec_only).has_host_backing());
  EXPECT(rt.is_high_zone_vram_valid(dec_only, w_b));
  bool dec_only_moved = false;  // no stage or pull names it: bind_weights' "streamed" is false for it
  for (const auto& p : rt.lists().stage_before_first) dec_only_moved |= p.object == dec_only;
  for (const auto& st : rt.lists().steps) {
    for (const auto& p : st.stage) dec_only_moved |= p.object == dec_only;
    for (const auto& p : st.pull_for_next) dec_only_moved |= p.object == dec_only;
  }
  EXPECT(!dec_only_moved);
  std::string refused;
  try {
    bind_paged_weights(&bm);
  } catch (const std::logic_error& e) {
    refused = e.what();
  }
  EXPECT(refused.empty());
  if (!refused.empty()) std::fprintf(stderr, "  bind_paged_weights refused: %s\n", refused.c_str());

  // Turn 3 decode: the decode-only weight is resident in the same slot with its turn-1 bytes; no host copy came back.
  publish_flat(rt, flat_dec);
  bind_paged_weights(&bm);
  EXPECT(rt.is_resident_object(dec_only));
  EXPECT(rt.resident_device_ptr(dec_only) == dec_only_ptr);
  EXPECT(rt.is_pool_contents_valid(dec_only, w_b));
  EXPECT(!rt.objects().get(dec_only).has_host_backing());
  std::vector<uint8_t> readback(w_b);
  CK(cudaMemcpy(readback.data(), rt.resident_device_ptr(dec_only), w_b, cudaMemcpyDeviceToHost));
  EXPECT(std::all_of(readback.begin(), readback.end(), [](uint8_t b) { return b == 0xC0; }));
  rt.clear();
}

// DFlash2's selector codebooks tell their block where they are (DFlashBlock::sel_host, bind_paged_weights): a decode
// plan that reads them in place from host memory (host_read) binds the block to their host copy and its walks to the
// step kernel (flyx_seq::walk_table: no table), whose reads are the planner's price of them (a pred row and the
// candidates' succ rows a draft step); one that keeps them resident binds the device copy and gives the walks the
// session's table; and back.
static void test_dflash2_codebooks_bind_tells_their_place() {
  if (!flyx::cuda::vmm_supported()) return;
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();
  const uint64_t key = 0xDF2C0ull;
  auto decode_plan = [&](bool resident) {
    flyx::plan::FlatResourcePlan flat;
    hand_add_object(flat, "drafter 0 DFlash2 selector codebooks", FLYX_RES_OBJ_DRAFTER_WEIGHTS, key, g,
                    resident ? 1 : 0, /*persistent=*/0, /*max_bytes=*/0,
                    resident ? FLYX_RES_KEEP_RESIDENT : FLYX_RES_KEEP_HOST_READ);
    flat.objects.back().host_tier = uint8_t(FLYX_RES_HOST_PINNED);
    hand_step(flat, {}, {}, {}, {});
    hand_finish(flat, /*pull_ahead=*/1, /*max_workspace=*/0, /*stream_arena_bytes=*/0, /*phase=*/1u);
    return flat;
  };
  const auto on_host = decode_plan(false), on_device = decode_plan(true);
  publish_flat(rt, on_host);
  const int tid = rt.find_object_by_key(key);
  EXPECT(tid >= 0);
  if (tid < 0) return;
  rt.objects().ensure_host_backing(tid, g, HostTier::pinned);
  std::memset(rt.objects().get(tid).host_ptr(), 0x5C, g);
  rt.objects().add_host_valid_range(tid, 0, g);
  bm.blocks.emplace_back(DFlashBlock{});
  uint8_t* bound = nullptr;
  PagedDenseTestBinding codebooks;
  codebooks.tid = tid;
  codebooks.kind = int(ObjectClass::drafter_weights);
  codebooks.packed_bytes = g;
  codebooks.target_ptr = &bound;
  codebooks.dflash2_block = 0;
  install_paged_weight_bindings_for_test(&bm, {codebooks}, {});
  const DFlashBlock& b = std::get<DFlashBlock>(bm.blocks[0]);
  flyx_seq seq;
  float table = 0.f;
  seq.walk_pairs = &table;
  bind_paged_weights(&bm);
  EXPECT(rt.is_host_read_object(tid) && bound == rt.objects().get(tid).host_ptr());
  EXPECT(b.sel_host && seq.walk_table(b) == nullptr);
  publish_flat(rt, on_device);
  bind_paged_weights(&bm);
  EXPECT(rt.is_resident_object(tid) && bound != rt.objects().get(tid).host_ptr());
  EXPECT(!b.sel_host && seq.walk_table(b) == &table);
  publish_flat(rt, on_host);
  bind_paged_weights(&bm);
  EXPECT(rt.is_host_read_object(tid) && b.sel_host && seq.walk_table(b) == nullptr);
  seq.walk_pairs = nullptr;
  rt.clear();
}

void test_stage1_monotonic_dual_copy_and_single_copy_pool() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses);
  const size_t g = rt.device_pool().granule();
  const size_t w_b = 2 * g;

  ResourceManifest m;
  auto add_obj = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx, int part) {
    ResourceObject o;
    o.id = int(m.objects.size());
    o.name = name;
    o.kind = kind;
    o.owner = {ok, idx};
    o.part = part;
    o.expert_first = (kind == ObjectKind::expert_group) ? uint32_t(part) : 0u;
    o.expert_count = (kind == ObjectKind::expert_group) ? 1u : 0u;
    o.bytes = w_b;
    o.key = default_object_key(kind, o.owner, part);
    return m.add_object(o);
  };
  const int o_draft = add_obj("drafter", ObjectKind::drafter_weights, OwnerKind::model, 0, 0);
  const int o_head = add_obj("head", ObjectKind::head_weights, OwnerKind::model, 0, 0);
  const int o_l1_exp = add_obj("l1_exp", ObjectKind::expert_group, OwnerKind::layer, 1, 0);
  const int o_l1_dense = add_obj("l1_dense", ObjectKind::dense_weights, OwnerKind::layer, 1, 0);
  const int o_l0_exp = add_obj("l0_exp", ObjectKind::expert_group, OwnerKind::layer, 0, 0);
  const int o_l0_dense = add_obj("l0_dense", ObjectKind::dense_weights, OwnerKind::layer, 0, 0);

  m.visits = 3;
  {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L0";
    st.visit = 0;
    st.physical_layer = 0;
    st.rows = 16;
    st.uses.push_back({o_l0_dense, 0, w_b, Access::read, 0, 0, 0, 0});
    st.uses.push_back({o_l0_exp, 0, w_b, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);
  }
  {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L1";
    st.visit = 1;
    st.physical_layer = 1;
    st.rows = 16;
    st.uses.push_back({o_l1_dense, 0, w_b, Access::read, 0, 0, 0, 0});
    st.uses.push_back({o_l1_exp, 0, w_b, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);
  }
  {
    ResourceStep st;
    st.kind = StepKind::head;
    st.name = "head";
    st.visit = 2;
    st.physical_layer = -1;
    st.rows = 1;
    st.uses.push_back({o_head, 0, w_b, Access::read, 0, 0, 0, 0});
    st.uses.push_back({o_draft, 0, w_b, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);
  }

  // Phase 2 seed to enable shared phase pool with 14*g VA.
  WalkPlan wp_load = floor_plan(m);
  wp_load.keep.assign(m.objects.size(), Keep::host_read);
  const WalkResult wr_load = walk(m, wp_load);
  ManifestRequest req_pf{};
  req_pf.phase = ManifestPhase::prefill;
  req_pf.rows = req_pf.pass_rows = 16;
  FlatResourcePlan flat_load = flatten_resource_plan(m, wr_load, req_pf, 0, nullptr, &wp_load);
  flat_load.header.stream_arena_bytes = 14 * g;
  place_flat(rt, flat_load);

  std::vector<int> tids(m.objects.size(), -1);
  for (size_t i = 0; i < m.objects.size(); ++i) {
    tids[i] = rt.find_object_by_key(m.objects[i].key);
    EXPECT(tids[i] >= 0);
    rt.objects().ensure_host_backing_range(tids[i], 0, w_b, HostTier::pinned);
    std::memset(rt.objects().get(tids[i]).host_ptr(), int(0x40 + i), w_b);
    rt.objects().add_host_valid_range(tids[i], 0, w_b);
  }

  // Phase 1 decode: drafter/head/L1_exp/L1_dense are dual-copy pinned; L0_exp/L0_dense are single-copy.
  WalkPlan wp_dec = floor_plan(m);
  wp_dec.keep.assign(m.objects.size(), Keep::resident);
  wp_dec.ownership.assign(m.objects.size(), OwnershipPolicy::single_copy);
  wp_dec.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_NONE));
  wp_dec.moves_off_device_in_other_phase.assign(m.objects.size(), 0);
  for (int id : {o_draft, o_head, o_l1_exp, o_l1_dense}) {
    wp_dec.ownership[size_t(id)] = OwnershipPolicy::keep_host_for_streaming;
    wp_dec.host_tier[size_t(id)] = int8_t(FLYX_RES_HOST_PINNED);
    wp_dec.moves_off_device_in_other_phase[size_t(id)] = 1;
  }
  const WalkResult wr_dec = walk(m, wp_dec);
  EXPECT(wr_dec.valid);
  ManifestRequest req_dec{};
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = req_dec.pass_rows = 1;
  FlatResourcePlan flat_dec = flatten_resource_plan(m, wr_dec, req_dec, 0, nullptr, &wp_dec);
  publish_flat(rt, flat_dec);

  // Monotonic layout order: drafter < head < L1_exp < L1_dense < L0_exp < L0_dense.
  auto off_of = [&](int id) { return rt.objects().get(tids[size_t(id)]).resident_pool_offset; };
  EXPECT(off_of(o_draft) < off_of(o_head));
  EXPECT(off_of(o_head) < off_of(o_l1_exp));
  EXPECT(off_of(o_l1_exp) < off_of(o_l1_dense));
  EXPECT(off_of(o_l1_dense) < off_of(o_l0_exp));
  EXPECT(off_of(o_l0_exp) < off_of(o_l0_dense));
  for (int id : {o_draft, o_head, o_l1_exp, o_l1_dense}) {
    EXPECT(rt.objects().get(tids[size_t(id)]).has_host_backing());
  }
  for (int id : {o_l0_exp, o_l0_dense}) {
    EXPECT(!rt.objects().get(tids[size_t(id)]).has_host_backing());
  }

  // Phase 0 prefill whose streaming arena [0, 8*g) overlaps ALL 4 dual-copy objects (drafter + head + L1_exp + L1_dense):
  // 0 D2H is needed while single-copy L0_exp + L0_dense at [8*g, 12*g) survive untouched in the high zone!
  const uint64_t d2h_before = rt.executor().stats().d2h_bytes;
  WalkPlan wp_pf = floor_plan(m);
  wp_pf.keep.assign(m.objects.size(), Keep::streamed);
  wp_pf.host_pageable.assign(m.objects.size(), 0);
  wp_pf.pull_ahead = 1;
  WalkOptions wopt{};
  wopt.held_granule_bytes = g;
  wopt.stream_arena_kind_mask = kAllObjectClasses;
  const WalkResult wr_pf = walk(m, wp_pf, wopt);
  EXPECT(wr_pf.valid);
  const StreamArenaPlan arena_pf = plan_stream_arena(m, wp_pf, wr_pf);
  EXPECT(arena_pf.arena_bytes == 8 * g);
  FlatResourcePlan flat_pf = flatten_resource_plan(m, wr_pf, req_pf, 0, nullptr, &wp_pf, &arena_pf);
  rt.enter_prefill(*flat_pf.c_pass());

  EXPECT(rt.executor().stats().d2h_bytes == d2h_before);
  EXPECT(rt.last_load_diag().high_zone_surviving_count == 2u);
  EXPECT(rt.last_load_diag().high_zone_surviving_bytes == 4 * g);
  EXPECT(rt.is_high_zone_vram_valid(tids[size_t(o_l0_exp)], w_b));
  EXPECT(rt.is_high_zone_vram_valid(tids[size_t(o_l0_dense)], w_b));
  EXPECT(!rt.objects().get(tids[size_t(o_l0_exp)]).has_host_backing());
  EXPECT(!rt.objects().get(tids[size_t(o_l0_dense)]).has_host_backing());
  rt.clear();
}

// Two experts whose bytes a round exchanged (ObjectTable::exchange_names, ::exchange_host_places): keys and owners
// follow the bytes, device addresses stay, so a plan with the new names moves nothing and one with the old names (an
// older layout) brings the named experts back.  An expert with a host copy leaves the device for that copy's place; one
// on the device alone for the place of the expert that came in.  Objects of different sorts or with device writes the
// host copy lacks are refused.
void test_exchange_experts_between_decode_plans() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  constexpr int kExperts = 4;
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses);
  const size_t g = rt.device_pool().granule();

  ResourceManifest m;
  auto add_obj = [&](const char* name, ObjectKind kind, int part) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = {OwnerKind::layer, 3};
    o.part = part;
    o.expert_first = kind == ObjectKind::expert_group ? uint32_t(part) : 0u;
    o.expert_count = kind == ObjectKind::expert_group ? 1u : 0u;
    o.bytes = g;
    o.key = default_object_key(kind, o.owner, part);
    return m.add_object(o);
  };
  int ex[kExperts];
  for (int e = 0; e < kExperts; ++e) ex[e] = add_obj(("e" + std::to_string(e)).c_str(), ObjectKind::expert_group, e);
  const int dense = add_obj("dense", ObjectKind::dense_weights, 0);
  m.visits = 1;
  ResourceStep st;
  st.kind = StepKind::layer;
  st.name = "L3";
  st.physical_layer = 3;
  st.rows = 1;
  for (const auto& o : m.objects) st.uses.push_back({o.id, 0, g, Access::read, 0, 0, 0, 0});
  m.steps.push_back(st);

  // Everything read in place first, for the host copies: each object's bytes its own pattern.
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = 1;
  WalkPlan wp = floor_plan(m);
  wp.keep.assign(m.objects.size(), Keep::host_read);
  FlatResourcePlan load = flatten_resource_plan(m, walk(m, wp), req, 0, nullptr, &wp);
  load.header.stream_arena_bytes = 8 * g;
  place_flat(rt, load);
  auto tid_of = [&](int id) { return rt.find_object_by_key(m.objects[size_t(id)].key); };
  std::vector<uint8_t> want[kExperts + 1];
  for (const auto& o : m.objects) {
    const int t = tid_of(o.id);
    rt.objects().ensure_host_backing_range(t, 0, g, HostTier::pinned);
    want[o.id].resize(g);
    for (size_t i = 0; i < g; ++i) want[o.id][i] = uint8_t(size_t(o.id) * 37 + i * 7 + (i >> 8) * 13);
    std::memcpy(rt.objects().get(t).host_ptr(), want[o.id].data(), g);
    rt.objects().add_host_valid_range(t, 0, g);
  }
  auto host_holds = [&](int tid, int id) {
    return std::memcmp(rt.objects().get(tid).host_ptr(), want[id].data(), g) == 0;
  };

  // Decode plans with two experts and the dense weights resident at given places, every host copy kept.
  req.phase = ManifestPhase::decode;
  auto decode_plan = [&](int at0, int at1) {
    WalkPlan d = floor_plan(m);
    d.keep.assign(m.objects.size(), Keep::host_read);
    for (int id : {ex[at0], ex[at1], dense}) d.keep[size_t(id)] = Keep::resident;
    d.ownership.assign(m.objects.size(), OwnershipPolicy::keep_host_for_streaming);
    d.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_PINNED));
    FlatResourcePlan f = flatten_resource_plan(m, walk(m, d), req, 0, nullptr, &d);
    for (auto& s : f.resident_slots) s.pool_offset = (s.object == ex[at0] ? 0 : s.object == ex[at1] ? 1 : 2) * g;
    f.rebind_pointers();
    return f;
  };
  auto device_holds = [&](int tid, int id) {
    std::vector<uint8_t> b(g);
    CK(cudaMemcpy(b.data(), rt.resident_device_ptr(tid), g, cudaMemcpyDeviceToHost));
    return b == want[id];
  };
  // Publishes a plan and fills the residents the device does not hold yet from their host copies, as bind_paged_weights
  // does: the bytes copied.
  auto bind = [&](const FlatResourcePlan& f) {
    publish_flat(rt, f);
    size_t copied = rt.last_load_diag().stepc_bytes + rt.last_load_diag().reloc_bytes;
    for (const auto& slot : f.resident_slots) {
      const int t = tid_of(slot.object);
      if (rt.is_pool_contents_valid(t, g)) continue;
      load_resident(rt, t, static_cast<const uint8_t*>(rt.objects().get(t).host_ptr()), g, nullptr);
      rt.lanes().sync(FenceStream::kH2DCritical);
      rt.mark_pool_contents_valid(t, rt.objects().get(t).resident_pool_offset, g);
      copied += g;
    }
    return copied;
  };
  const FlatResourcePlan plan01 = decode_plan(0, 1);
  EXPECT(bind(plan01) == 3 * g);
  const int t0 = tid_of(ex[0]), t2 = tid_of(ex[2]);
  EXPECT(device_holds(t0, ex[0]) && device_holds(tid_of(ex[1]), ex[1]));

  // A round copies expert 2 over expert 0, which has its host copy.
  const uint8_t* slot = rt.resident_device_ptr(t0);
  CK(cudaMemcpy(const_cast<uint8_t*>(slot), rt.objects().get(t2).host_ptr(), g, cudaMemcpyHostToDevice));
  const uint64_t changes = rt.objects().weight_changes();
  rt.objects().exchange_names(t0, t2);
  rt.objects().exchange_host_places(t0, t2);
  EXPECT(rt.objects().weight_changes() > changes);  // (a publish that found the weights settled looks again)
  EXPECT(tid_of(ex[2]) == t0 && tid_of(ex[0]) == t2);
  EXPECT(rt.objects().find_by_owner(ObjectClass::expert_group, int(OwnerKind::layer), 3, 2) == t0);
  EXPECT(rt.objects().find_by_owner(ObjectClass::expert_group, int(OwnerKind::layer), 3, 0) == t2);
  EXPECT(rt.objects().get(t0).name == "e2" && rt.objects().get(t0).expert_first == 2u);
  EXPECT(rt.resident_device_ptr(t0) == slot && rt.is_resident_object(t0) && !rt.is_resident_object(t2));
  EXPECT(host_holds(t0, ex[2]) && host_holds(t2, ex[0]));

  // The layout that names what the device holds: nothing moves.
  EXPECT(bind(decode_plan(2, 1)) == 0);
  EXPECT(tid_of(ex[2]) == t0 && device_holds(t0, ex[2]) && rt.resident_device_ptr(t0) == slot);

  // The older one: expert 0 comes back, and every expert's bytes are its own again.
  EXPECT(bind(plan01) == g);
  EXPECT(device_holds(tid_of(ex[0]), ex[0]) && device_holds(tid_of(ex[1]), ex[1]));
  for (int e = 0; e < kExperts; ++e) EXPECT(host_holds(tid_of(ex[e]), ex[e]));

  EXPECT(throws_type<std::logic_error>([&] { rt.objects().exchange_names(tid_of(ex[0]), tid_of(dense)); }));
  rt.objects().mark_dirty_range(tid_of(ex[0]), 0, g);
  EXPECT(throws_type<std::logic_error>([&] { rt.objects().exchange_names(tid_of(ex[0]), tid_of(ex[3])); }));
  rt.objects().mark_dirty(tid_of(ex[0]), false);
  EXPECT(host_holds(tid_of(ex[0]), ex[0]) && host_holds(tid_of(ex[3]), ex[3]));  // (a refusal changes nothing)

  // Expert 1 on the device alone: a round puts 3 in its slot and 1 in 3's host place.
  const int t1 = tid_of(ex[1]), t3 = tid_of(ex[3]);
  rt.objects().release_host_backing(t1);
  EXPECT(!rt.objects().get(t1).has_host_backing());
  uint8_t* const place = rt.objects().get(t3).host_ptr();
  CK(cudaMemcpy(const_cast<uint8_t*>(rt.resident_device_ptr(t1)), want[ex[3]].data(), g, cudaMemcpyHostToDevice));
  std::memcpy(place, want[ex[1]].data(), g);
  rt.objects().exchange_names(t1, t3);
  EXPECT(tid_of(ex[3]) == t1 && tid_of(ex[1]) == t3 && rt.objects().get(t3).host_ptr() == place);
  EXPECT(!rt.objects().get(t1).has_host_backing() && host_holds(t3, ex[1]) && device_holds(t1, ex[3]));
  EXPECT(bind(decode_plan(0, 3)) == 0 && device_holds(t1, ex[3]));

  // A host place changes hands with what is valid there, also with an object that has none.
  rt.objects().exchange_host_places(t1, t3);
  EXPECT(rt.objects().get(t1).host_ptr() == place && rt.objects().get(t1).host_range_valid(0, g));
  EXPECT(!rt.objects().get(t3).has_host_backing() && !rt.objects().get(t3).host_range_valid(0, g));
  EXPECT(throws_type<std::logic_error>([&] { rt.objects().exchange_host_places(t1, tid_of(dense)); }));
  rt.objects().exchange_host_places(t3, t1);
  EXPECT(rt.objects().get(t3).host_ptr() == place && host_holds(t3, ex[1]));
  rt.clear();
}

// A decode layout that moves every slot of the pool keeps the weights it holds twice where they land: a chain of slots
// each moved one place up, then pairs that trade places (through a free range of the pool), each copied on the device
// and none from its host copy again.
void test_decode_moves_keep_dual_copy_weights() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  constexpr int kWeights = 4;
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses);
  const size_t g = rt.device_pool().granule();

  ResourceManifest m;
  int w[kWeights];
  for (int i = 0; i < kWeights; ++i) {
    ResourceObject o;
    o.name = "w" + std::to_string(i);
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, i};
    o.bytes = g;
    o.key = default_object_key(o.kind, o.owner, 0);
    w[i] = m.add_object(o);
  }
  m.visits = 1;
  for (int i = 0; i < kWeights; ++i) {
    ResourceStep st;
    st.kind = StepKind::layer;
    st.name = "L" + std::to_string(i);
    st.physical_layer = i;
    st.rows = 1;
    st.uses.push_back({w[i], 0, g, Access::read, 0, 0, 0, 0});
    m.steps.push_back(st);
  }

  // Everything read in place first, for the host copies: each weight's bytes its own pattern.
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = 1;
  WalkPlan wp = floor_plan(m);
  wp.keep.assign(m.objects.size(), Keep::host_read);
  FlatResourcePlan load = flatten_resource_plan(m, walk(m, wp), req, 0, nullptr, &wp);
  load.header.stream_arena_bytes = 8 * g;
  place_flat(rt, load);
  auto tid_of = [&](int id) { return rt.find_object_by_key(m.objects[size_t(id)].key); };
  std::vector<uint8_t> want[kWeights];
  for (int i = 0; i < kWeights; ++i) {
    const int t = tid_of(w[i]);
    rt.objects().ensure_host_backing_range(t, 0, g, HostTier::pinned);
    want[i].resize(g);
    for (size_t b = 0; b < g; ++b) want[i][b] = uint8_t(size_t(i) * 41 + b * 5 + (b >> 9) * 11);
    std::memcpy(rt.objects().get(t).host_ptr(), want[i].data(), g);
    rt.objects().add_host_valid_range(t, 0, g);
  }

  // Decode plans holding every weight at the given slots, each keeping its host copy.
  req.phase = ManifestPhase::decode;
  auto decode_plan = [&](const std::array<int, kWeights>& at) {
    WalkPlan d = floor_plan(m);
    d.keep.assign(m.objects.size(), Keep::resident);
    d.ownership.assign(m.objects.size(), OwnershipPolicy::keep_host_for_streaming);
    d.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_PINNED));
    FlatResourcePlan f = flatten_resource_plan(m, walk(m, d), req, 0, nullptr, &d);
    for (auto& s : f.resident_slots)
      for (int i = 0; i < kWeights; ++i)
        if (s.object == w[i]) s.pool_offset = size_t(at[size_t(i)]) * g;
    f.rebind_pointers();
    return f;
  };
  // Publishes a plan and fills the slots whose contents the publish left invalid from their host copies, as
  // bind_paged_weights does: the bytes copied from host memory.
  auto bind = [&](const FlatResourcePlan& f) {
    publish_flat(rt, f);
    size_t refilled = 0;
    for (const auto& slot : f.resident_slots) {
      const int t = tid_of(slot.object);
      if (rt.is_pool_contents_valid(t, g)) continue;
      load_resident(rt, t, static_cast<const uint8_t*>(rt.objects().get(t).host_ptr()), g, nullptr);
      rt.lanes().sync(FenceStream::kH2DCritical);
      rt.mark_pool_contents_valid(t, rt.objects().get(t).resident_pool_offset, g);
      refilled += g;
    }
    return refilled;
  };
  auto all_held = [&](const std::array<int, kWeights>& at) {
    for (int i = 0; i < kWeights; ++i) {
      const int t = tid_of(w[i]);
      std::vector<uint8_t> b(g);
      CK(cudaMemcpy(b.data(), rt.resident_device_ptr(t), g, cudaMemcpyDeviceToHost));
      if (b != want[i] || rt.objects().get(t).resident_pool_offset != size_t(at[size_t(i)]) * g) return false;
    }
    return true;
  };

  const std::array<int, kWeights> first = {0, 1, 2, 3}, up = {1, 2, 3, 4}, traded = {2, 1, 4, 3};
  EXPECT(bind(decode_plan(first)) == kWeights * g && all_held(first));
  EXPECT(bind(decode_plan(up)) == 0);
  EXPECT(rt.last_load_diag().reloc_bytes == kWeights * g && all_held(up));
  EXPECT(bind(decode_plan(traded)) == 0);
  EXPECT(rt.last_load_diag().reloc_bytes == kWeights * g && all_held(traded));
  rt.clear();
}

// Rounds of several sequences run on streams of their own, and while an expert cache is live each may move the experts
// the next one reads: what a stream launches inside an ExpertCacheTurn runs after all that the last stream launched in
// its own, even after an eager round failed with work outstanding on either copy stream.
void test_expert_cache_turns_follow_one_another() {
  flyx_bmodel bm;
  bm.paged_weights.reset(new PagedWeightsState);
  ExpertCacheState& cache = bm.paged_weights->expert_cache;
  CK(cudaEventCreateWithFlags(&cache.turn, cudaEventDisableTiming));
  int* word = nullptr;
  CK(cudaMalloc(&word, sizeof(int)));
  cudaEvent_t second_done = nullptr;
  CK(cudaEventCreateWithFlags(&second_done, cudaEventDisableTiming));
  enum class End { normal, gone, failed_in, failed_out };
  for (const bool live : {true, false})
    for (const auto end : {End::normal, End::gone, End::failed_in, End::failed_out}) {
      cache.live_layers = live ? 3 : 0;
      cache.last = nullptr;
      cache.dirty = false;
      std::atomic<bool> open{false};
      cudaStream_t a = nullptr, b = nullptr;
      CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
      CK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
      SideStream in, out;
      if (end == End::failed_in) create_side(&in);
      if (end == End::failed_out) create_side(&out);
      const cudaStream_t stalled = in.st ? in.st : out.st ? out.st : a;
      {
        ExpertCacheTurn turn(&bm, a);
        CK(cudaLaunchHostFunc(
            stalled, [](void* p) { while (!*static_cast<std::atomic<bool>*>(p)) std::this_thread::yield(); }, &open));
        if (stalled != a) turn.recover(in, out);
      }
      EXPECT(cache.dirty == live && expert_cache_dirty(&bm) == live);
      if (end == End::gone) leave_expert_cache(&bm, a);
      {
        ExpertCacheTurn turn(&bm, b);
        CK(cudaMemsetAsync(word, 1, sizeof(int), b));
        CK(cudaEventRecord(second_done, b));
      }
      const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(live ? 100 : 5000);
      bool ran = false;
      while (!ran && std::chrono::steady_clock::now() < until) {
        (void)cudaStreamQuery(stalled);  // (a query hands what is batched to the GPU)
        ran = cudaEventQuery(second_done) == cudaSuccess;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      EXPECT(ran == !live);  // no cache: the streams run on their own
      open = true;
      CK(cudaStreamSynchronize(b));
      CK(cudaStreamSynchronize(stalled));
      if (stalled != a) CK(cudaStreamSynchronize(a));
      destroy_side(in);
      destroy_side(out);
      CK(cudaStreamDestroy(a));
      CK(cudaStreamDestroy(b));
    }
  cache.live_layers = 1;
  cache.needs_sync = true;
  EXPECT(throws_type<std::runtime_error>([&] { ExpertCacheTurn refused(&bm, nullptr); }));
  cache.needs_sync = false;
  CK(cudaEventDestroy(second_done));
  CK(cudaFree(word));
  cache.live_layers = 0;
  cache.dirty = false;
}

// A turn's wait is for the last turn's end, which that turn recorded on its own stream as it ended: no turn records on
// another's stream, which may be capturing a round's graph by then (a round is captured outside its turn).  Here a's
// next round is captured while b's turn launches: the capture holds nothing of b's, and b's work runs.
void test_expert_cache_turn_beside_a_capture() {
  flyx_bmodel bm;
  bm.paged_weights.reset(new PagedWeightsState);
  ExpertCacheState& cache = bm.paged_weights->expert_cache;
  CK(cudaEventCreateWithFlags(&cache.turn, cudaEventDisableTiming));
  cache.live_layers = 1;
  int* word = nullptr;
  CK(cudaMalloc(&word, sizeof(int)));
  CK(cudaMemset(word, 0, sizeof(int)));
  cudaStream_t a = nullptr, b = nullptr;
  CK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
  CK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
  {
    ExpertCacheTurn turn(&bm, a);
    CK(cudaMemsetAsync(word, 0, sizeof(int), a));
  }
  cudaGraph_t graph = nullptr;
  EXPECT(cudaStreamBeginCapture(a, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
  {
    ExpertCacheTurn turn(&bm, b);
    EXPECT(cudaMemsetAsync(word, 1, sizeof(int), b) == cudaSuccess);
  }
  const cudaError_t ended = cudaStreamEndCapture(a, &graph);
  EXPECT(ended == cudaSuccess && graph != nullptr);
  size_t nodes = 1;
  if (graph) EXPECT(cudaGraphGetNodes(graph, nullptr, &nodes) == cudaSuccess && nodes == 0);
  int value = 0;
  EXPECT(cudaStreamSynchronize(b) == cudaSuccess &&
         cudaMemcpy(&value, word, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && value == 0x01010101);
  (void)cudaGetLastError();
  if (graph) (void)cudaGraphDestroy(graph);
  (void)cudaStreamSynchronize(a);
  (void)cudaStreamDestroy(a);
  (void)cudaStreamDestroy(b);
  (void)cudaFree(word);
  (void)cudaGetLastError();
  cache.live_layers = 0;
  cache.dirty = false;
}

// Capture both inline and early products. CUDA can omit edges already ordered by the main stream.
// The tables point at scratch, so the graphs are never launched.
void test_expert_cache_beside_forks() {
  constexpr int kBlocks = 6;
  prepare_expert_cache();
  uint8_t* scratch = nullptr;
  CK(cudaMalloc(&scratch, 4096));
  ExpertCacheTables layers[kBlocks];
  for (int i = 0; i < kBlocks; ++i) {
    auto& t = layers[i];
    t.head = reinterpret_cast<ExpertCacheHead*>(scratch);
    t.moves = reinterpret_cast<ExpertCacheMove*>(scratch + 1024);
    t.room = scratch;
    t.layer = i;
    t.experts = 4;
    t.most_slots = 8;
    t.bytes = size_t(1) << 20;
    t.ahead = t.bytes / 2;
  }
  const int* ids = reinterpret_cast<const int*>(scratch + 3072);
  cudaStream_t st = nullptr;
  SideStream in, out;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  for (SideStream* side : {&in, &out}) create_side(side);
  struct Visit {
    int layer, pairs;
  };
  const auto capture = [&](int room, bool early, std::initializer_list<Visit> visits, int batches) {
    for (auto& t : layers) t.room_experts = room;
    ExpertMoves moves;
    cudaGraph_t graph = nullptr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (const auto& [layer, pairs] : visits) {
      const auto& t = layers[layer];
      moves.reserve(t, pairs, out, st);
      expert_cache_plan(t, ids, pairs, {st});
      fork_side(in, st);
      expert_cache_in(t, in.st);
      end_side(in);
      if (early) {
        CK(cudaMemsetAsync(scratch + 3584, 0, 16, st));  // side projection
        fork_side(out, st);
        CK(cudaMemsetAsync(scratch + 3632, 0, 16, st));  // mixer
      }
      const cudaStream_t products = early ? out.st : st;
      CK(cudaMemsetAsync(scratch + 3600, 0, 16, products));
      CK(cudaMemsetAsync(scratch + 3616, 0, 16, products));
      if (early) {
        end_side(out);
        join_side(out, st);
        CK(cudaMemsetAsync(scratch + 3648, 0, 16, st));  // late pairs
      }
      fork_side(out, st);
      join_side(in, out.st);
      expert_cache_out(t, out.st);
      CK(cudaMemsetAsync(scratch + 3664, 0, 16, st));  // sum beside the writeback
    }
    moves.finish(out, st);
    CK(cudaStreamEndCapture(st, &graph));
    const GraphSize size = graph_size(graph, graph_prices(120));
    EXPECT(size.kernels == 3 * visits.size() + 2 * batches);  // plan, in, out and two launches per settlement
    const size_t budget = kExpertCacheForks + (early ? kExpertCacheSplitForks : 0);
    EXPECT(size.forks <= budget * visits.size());
    (void)cudaGraphDestroy(graph);
    return size.forks;
  };
  const std::initializer_list<Visit> visits = {{0, 2}, {1, 2}, {2, 2}, {3, 2}, {4, 2}, {5, 2}};
  for (int room : {1, 4, 12}) {
    const int batches = kBlocks / std::max(1, room / 2);
    const size_t inline_forks = capture(room, false, visits, batches);
    EXPECT(inline_forks >= (kExpertCacheForks - 1) * kBlocks);
    EXPECT(capture(room, true, visits, batches) > inline_forks);
  }
  // Cache A fits layers 0 and 1 exactly (five pairs can name only four experts). Layer 2 starts a new batch
  // in A alone. Cache B fits layers 3 and 4 together but must settle before the second visit to 4.
  layers[3].head = layers[4].head = layers[0].head + 1;
  capture(8, false, {{0, 5}, {3, 2}, {1, 4}, {2, 1}, {4, 2}, {5, 4}, {4, 2}}, 4);
  for (SideStream* side : {&in, &out}) destroy_side(*side);
  (void)cudaStreamDestroy(st);
  (void)cudaFree(scratch);
  (void)cudaGetLastError();
}

// Every resident of a layer the cache seeds is a slot, also one whose only host copy goes with the bind: the expert a
// round moves out takes the host place of the one that comes in.  A copy the GPU cannot read in host memory has no such
// place, and the layer no cache: a cold expert's, or one kept beside a resident.
void test_expert_cache_seeds_single_copies() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  constexpr int kExperts = 4;
  flyx_bmodel bm;
  bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
  PagedRuntime& rt = *bm.paged;
  const size_t g = rt.device_pool().granule();
  ResourceManifest m;
  int ex[kExperts];
  for (int e = 0; e < kExperts; ++e) {
    ResourceObject o;
    o.name = "e" + std::to_string(e);
    o.kind = ObjectKind::expert_group;
    o.owner = {OwnerKind::layer, 3};
    o.part = e;
    o.expert_first = uint32_t(e);
    o.expert_count = 1;
    o.bytes = g;
    o.key = default_object_key(o.kind, o.owner, e);
    ex[e] = m.add_object(o);
  }
  m.visits = 1;
  ResourceStep step;
  step.kind = StepKind::layer;
  step.name = "L3";
  step.physical_layer = 3;
  step.rows = 1;
  for (const auto& o : m.objects) step.uses.push_back({o.id, 0, g, Access::read, 0, 0, 0, 0});
  m.steps.push_back(step);
  ManifestRequest req{};
  req.phase = ManifestPhase::prefill;
  req.rows = req.pass_rows = 1;
  WalkPlan wp = floor_plan(m);
  wp.keep.assign(m.objects.size(), Keep::host_read);
  FlatResourcePlan load = flatten_resource_plan(m, walk(m, wp), req, 0, nullptr, &wp);
  load.header.stream_arena_bytes = 8 * g;
  place_flat(rt, load);
  int tid[kExperts];
  for (int e = 0; e < kExperts; ++e) {
    tid[e] = rt.find_object_by_key(m.objects[size_t(ex[e])].key);
    rt.objects().ensure_host_backing_range(tid[e], 0, g, HostTier::pinned);
    rt.objects().add_host_valid_range(tid[e], 0, g);
  }

  req.phase = ManifestPhase::decode;
  wp.keep[size_t(ex[0])] = wp.keep[size_t(ex[1])] = Keep::resident;
  wp.ownership.assign(m.objects.size(), OwnershipPolicy::keep_host_for_streaming);
  wp.host_tier.assign(m.objects.size(), FLYX_RES_HOST_PINNED);
  FlatResourcePlan decode = flatten_resource_plan(m, walk(m, wp), req, 0, nullptr, &wp);
  publish_flat(rt, decode);

  // The layer: one MoE block that reads its experts through the group tables.
  static uint8_t page;  // an address the host never reads
  static const uint8_t* const bases_dev[1] = {&page};
  auto& moe = bm.blocks.emplace_back().emplace<MoeBlock>();
  moe.paged_group_bases_dev = bases_dev;
  moe.paged_group_experts = 1;
  for (ExpertMat* w : {&moe.gate_up, &moe.down}) {
    w->blk.data = &page;
    w->blk.q8 = true;
  }
  bm.paged_weights.reset(new PagedWeightsState);
  PagedWeightsState& st = *bm.paged_weights;
  ExpertLayer& el = st.expert_layers.emplace_back();
  el.physical_layer = 3;
  el.moe_blocks = {0};
  el.n_experts = kExperts;
  el.top_k = 1;
  el.group_experts = 1;
  el.groups.resize(kExperts);
  for (int e = 0; e < kExperts; ++e) {
    el.groups[size_t(e)].tid = tid[e];
    el.groups[size_t(e)].first_expert = e;
    el.groups[size_t(e)].count = 1;
    el.groups[size_t(e)].slab_bytes = g;
  }
  st.hist_cached_for_gather = true;  // (no prompt routes to read)
  ExpertCacheState& cache = st.expert_cache;
  std::vector<uint8_t> image(size_t(1) << 16, 0);
  static ExpertCacheHead head;  // (the device's tables: never read here)
  cache.host = image.data();
  cache.layers.resize(1);
  cache.layers[0].tables.head = &head;
  cache.layers[0].tables.bytes = g;
  cache.layers[0].prompt_seen.assign(kExperts, 0);
  cache.layers[0].cache = 0;
  cache.caches.resize(1);
  cache.caches[0].bytes = g;
  cache.caches[0].layers = {0};
  std::vector<uint8_t> fills(m.objects.size(), FLYX_EXPERT_EAGER);
  flyx_res_pass_plan pass = *decode.c_pass();
  pass.expert_fill = fills.data();
  auto seeds = [&](int pulled = -1) {
    retire_expert_cache(st);
    WeightPublish pub(&bm, st, &pass);
    if (pulled >= 0) {
      pub.pulled.resize(pub.tbl.size());
      pub.pulled[size_t(pulled)] = 1;
    }
    const bool live = seed_expert_cache_layer(pub, 0);
    EXPECT(live == expert_cache_live(st, 0) && cache.live_layers == int(live));
    EXPECT(pub.vacant(tid[0]) == (fills[size_t(ex[0])] == FLYX_EXPERT_VACANT));
    return live;
  };

  // Experts 0 and 1 on the device: with their host copies, 1's released with the bind, and 1 without one.
  EXPECT(seeds() && cache.caches[0].slots.size() == 2);
  EXPECT(!seeds(tid[2]));  // a streamed expert cannot lend its temporary address
  const auto target = rt.objects().get(tid[2]).compute_target;
  rt.objects().set_compute_target(tid[2], FLYX_RES_COMPUTE_CPU);
  EXPECT(!seeds());
  rt.objects().set_compute_target(tid[2], target);
  // Permission alone cannot evict a restored slot. Only a lost slot with a complete pinned mirror can defer.
  uint8_t& fill = fills[size_t(ex[0])];
  fill = FLYX_EXPERT_ON_DEMAND;
  rt.mark_pool_contents_valid(tid[0], rt.objects().get(tid[0]).resident_pool_offset, g);
  EXPECT(seeds() && fill == FLYX_EXPERT_ON_DEMAND);
  rt.forget_contents(tid[0]);
  EXPECT(seeds() && fill == FLYX_EXPERT_VACANT && cache.deferred_bytes == g);
  fill = FLYX_EXPERT_ON_DEMAND;
  rt.objects().set_release_host_on_move(tid[0], true);
  EXPECT(seeds() && fill == FLYX_EXPERT_ON_DEMAND && cache.deferred_bytes == 0);
  rt.objects().set_release_host_on_move(tid[0], false);
  fill = FLYX_EXPERT_EAGER;
  rt.objects().set_release_host_on_move(tid[1], true);
  EXPECT(seeds() && cache.caches[0].slots.size() == 2);
  rt.objects().release_host_backing(tid[1]);
  EXPECT(seeds() && cache.caches[0].slots.size() == 2);
  // Half of 0's copy valid; then half of the cold expert 2's.
  for (const int e : {0, 2}) {
    rt.objects().clear_host_valid_range(tid[e], 0, g / 2);
    EXPECT(!seeds());
    rt.objects().add_host_valid_range(tid[e], 0, g / 2);
    EXPECT(seeds());
  }
  retire_expert_cache(st);
  cache.host = nullptr;
  bm.paged_weights.reset();
  rt.clear();
}

void test_resident_slot_validation() {
  PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
  const size_t g = rt.device_pool().granule();
  auto make_base = [&](uint32_t phase) {
    flyx::plan::FlatResourcePlan f;
    hand_add_object(f, "w0", /*kind=*/0, /*key=*/901, g, /*resident=*/1);
    hand_add_object(f, "w1", /*kind=*/0, /*key=*/902, g, /*resident=*/1);
    hand_add_object(f, "kv", /*kind=*/5, /*key=*/903, g, /*resident=*/1, /*persistent=*/1);
    hand_step(f, {}, {}, {}, {});
    hand_finish(f, 1, 0, phase == 0u ? g : 0, phase);
    return f;
  };
  // 1. Persistent KV packed in pool instead of FLYX_RES_FIXED_VA -> refused.
  {
    auto f = make_base(1u);
    f.resident_slots[2].pool_offset = 2 * g;
    f.rebind_pointers();
    EXPECT(throws_type<std::invalid_argument>([&] { publish_flat(rt, f); }));
  }
  // 2. Misaligned pool offset -> refused.
  {
    auto f = make_base(1u);
    f.resident_slots[0].pool_offset = 128;
    f.rebind_pointers();
    EXPECT(throws_type<std::invalid_argument>([&] { publish_flat(rt, f); }));
  }
  // 3. Overlapping pool slots -> refused.
  {
    auto f = make_base(1u);
    f.resident_slots[0].pool_offset = 0;
    f.resident_slots[1].pool_offset = g / 2;
    f.rebind_pointers();
    EXPECT(throws_type<std::invalid_argument>([&] { publish_flat(rt, f); }));
  }
  // 4. Prefill pool slot overlapping streaming arena [0, g) -> refused.
  {
    auto f = make_base(0u);
    f.pull_before_first.push_back(hand_piece(0, g, 0, 0));
    f.objects[0].resident = 0;
    f.objects[0].keep = FLYX_RES_KEEP_STREAMED;
    f.resident_slots.erase(f.resident_slots.begin());
    f.resident_slots[0].pool_offset = g / 2;  // overlaps [0, g)
    f.rebind_pointers();
    EXPECT(throws_type<std::invalid_argument>([&] { publish_flat(rt, f); }));
  }
  // 5. Missing resident[] slot for a resident=1 object -> refused.
  {
    auto f = make_base(1u);
    f.resident_slots.pop_back();
    f.rebind_pointers();
    EXPECT(throws_type<std::invalid_argument>([&] { publish_flat(rt, f); }));
  }
}

// A model whose weights all fit, for the settled-weight cases below: a dense layer, three experts that share a granule,
// a head and a drafter in the shared pool, a K/V plane and a draft copy at fixed addresses, a 2g prefill workspace in
// an arena past the weights.
struct SettledModel {
  static constexpr int kWeights = 6, kHead = 4, kDrafter = 5;
  PagedRuntime rt{/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false};
  const size_t g = rt.device_pool().granule();
  std::array<size_t, kWeights> bytes{2 * g, 65536, 65536 + 256, 65536, g, g};
  std::array<size_t, kWeights> at{};
  size_t arena_at = 0;

  SettledModel() {
    size_t end = 0;
    for (int i = 0; i < kWeights; ++i) end = (at[size_t(i)] = end) + bytes[size_t(i)];
    arena_at = vmm::round_up(end, g);
    // Load: the objects' address ranges and the pool's, nothing resident.
    auto load = plan(1u, 4);
    for (auto& o : load.objects) o.resident = 0, o.keep = FLYX_RES_KEEP_HOST_READ;
    load.resident_slots.clear();
    load.is_decode = false;
    load.header.stream_arena_bytes = arena_at + 8 * g;
    load.rebind_pointers();
    place_flat(rt, load);
  }

  static uint64_t key(int object) { return 0x5E7700u + uint64_t(object); }
  int tid(int object) const { return rt.find_object_by_key(key(object)); }
  int kv() const { return tid(kWeights); }

  // `left_out`: a weight the plan does not name (-1: names all).  As core states them: a decode plan would keep a host
  // copy of a resident weight, a prefill none.
  flyx::plan::FlatResourcePlan plan(uint32_t phase, size_t kv_granules, int left_out = -1) const {
    static const int kind[kWeights] = {FLYX_RES_OBJ_DENSE_WEIGHTS, FLYX_RES_OBJ_EXPERT_GROUP, FLYX_RES_OBJ_EXPERT_GROUP,
                                       FLYX_RES_OBJ_EXPERT_GROUP, FLYX_RES_OBJ_HEAD_WEIGHTS,
                                       FLYX_RES_OBJ_DRAFTER_WEIGHTS};
    flyx::plan::FlatResourcePlan flat;
    auto slot = [&](uint64_t offset, uint64_t slot_bytes) {
      flyx_res_slot s{};
      s.object = int32_t(flat.objects.size()) - 1;
      s.pool_offset = offset;
      s.bytes = slot_bytes;
      flat.resident_slots.push_back(s);
    };
    for (int i = 0; i < kWeights; ++i) {
      if (i == left_out) continue;
      hand_add_object(flat, ("weight " + std::to_string(i)).c_str(), kind[i], key(i), bytes[size_t(i)], /*resident=*/1);
      flat.objects.back().host_tier = phase == 1u ? FLYX_RES_HOST_PINNED : FLYX_RES_HOST_NONE;
      flat.objects.back().release_source_on_move = phase == 0u;
      slot(at[size_t(i)], bytes[size_t(i)]);
    }
    hand_add_object(flat, "K/V", FLYX_RES_OBJ_KV_EXACT, key(kWeights), kv_granules * g, 1, /*persistent=*/1, 4 * g);
    slot(FLYX_RES_FIXED_VA, kv_granules * g);
    hand_add_object(flat, "K/V draft", FLYX_RES_OBJ_KV_DRAFT, key(kWeights + 1), g, 1, /*persistent=*/1);
    slot(FLYX_RES_FIXED_VA, g);
    const bool prefill = phase == 0u;
    hand_step(flat, {}, {}, {}, {}, prefill ? 2 * g : 0, prefill ? uint64_t(arena_at) : FLYX_RES_NO_ARENA_OFFSET);
    hand_finish(flat, 1, prefill ? 2 * g : 0, prefill ? 2 * g : 0, phase);
    if (prefill) flat.header.stream_arena_offset = arena_at;
    return flat;
  }

  uint32_t seed(int i) const { return 0xA0000000u + (uint32_t(i) << 24); }
  // The slots without their weights get them, as bind_paged_weights does after a publish.  Returns how many.
  int fill() {
    int filled = 0;
    for (int i = 0; i < kWeights; ++i) {
      const int t = tid(i);
      if (!rt.is_resident_object(t) || rt.is_runtime_populated(t, bytes[size_t(i)])) continue;
      CK(launch_fill_u32(reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(rt.resident_device_ptr(t))),
                         bytes[size_t(i)] / 4, seed(i), nullptr));
      rt.mark_runtime_populated(t, bytes[size_t(i)]);
      ++filled;
    }
    CK(cudaDeviceSynchronize());
    return filled;
  }
  // Weight `i` is resident at its slot, every byte its own.
  bool in_place(int i) const {
    const int t = tid(i);
    if (rt.resident_device_ptr(t) != rt.objects().arena().ptr() + at[size_t(i)]) return false;
    if (rt.resident_bytes_for_object(t) != bytes[size_t(i)] || !rt.is_pool_contents_valid(t, bytes[size_t(i)]))
      return false;
    std::vector<uint32_t> got(bytes[size_t(i)] / 4);
    CK(cudaMemcpy(got.data(), rt.resident_device_ptr(t), bytes[size_t(i)], cudaMemcpyDeviceToHost));
    for (size_t w = 0; w < got.size(); ++w)
      if (got[w] != seed(i) + uint32_t(w)) return false;
    return true;
  }
  bool all_in_place() const {
    for (int i = 0; i < kWeights; ++i)
      if (!in_place(i)) return false;
    return true;
  }
  bool stayed() const { return rt.weights_stayed(); }

  // What a publish leaves behind, for a comparison with the publish that takes the whole plan.
  std::vector<uint64_t> state(const flyx::plan::FlatResourcePlan& flat) const {
    std::vector<uint8_t> tiers(flat.objects.size(), 0xFF);
    rt.fill_live_host_tier(flat.objects.data(), uint32_t(flat.objects.size()), tiers.data());
    std::vector<uint64_t> s(tiers.begin(), tiers.end());
    for (int o = 0; o < kWeights + 2; ++o) {
      const ObjectRecord& rec = rt.objects().get(tid(o));
      s.insert(s.end(), {rt.resident_bytes_for_object(tid(o)), rec.logical_bytes, rec.mapped_bytes(),
                         uint64_t(rec.resident_pool_offset), uint64_t(rec.host_tier), rt.is_host_read_object(tid(o)),
                         rt.kv_draft_epoch(tid(o))});
    }
    s.insert(s.end(), {rt.stream_arena_mapped_bytes(), rt.objects().total_mapped_device_bytes(),
                       rt.device_pool().created_bytes(), rt.device_pool().lent_bytes(), rt.simulated_peak_dev_bytes(),
                       rt.plan_pinned_peak_bytes(), rt.shared_pool_prefill_end_bytes(),
                       rt.shared_pool_decode_end_bytes(), rt.shared_pool_prefill_arena_bytes(), rt.plan_phase(),
                       resident_pieces(rt), rt.fixed_resident_pieces().size(),
                       rt.last_decode_resident_holds().size(), rt.lists().steps.size(),
                       rt.last_load_diag().device.limit, rt.last_load_diag().device.required_arena,
                       rt.last_load_diag().device.outside_arena, rt.backing_epoch()});
    return s;
  }
};

// Publishes that leave settled weights alone end in the state the whole plan's publish ends in, a K/V plane that grows
// or shrinks included; the pass they publish runs.
void test_settled_weights_stay_as_the_whole_publish_leaves_them() {
  if (!flyx::cuda::vmm_supported()) return;
  SettledModel fast, whole;  // only `fast` settles
  EXPECT(!fast.rt.weights_settled());
  struct Publish {
    uint32_t phase;
    size_t kv;
  };
  const Publish publishes[] = {{1, 1}, {0, 1}, {1, 1}, {0, 2}, {1, 3}, {1, 2}, {0, 4}, {0, 4}, {1, 4}};
  bool first = true;
  for (const Publish& p : publishes) {
    const auto flat = fast.plan(p.phase, p.kv);
    const uint64_t changes = fast.rt.objects().weight_changes();
    for (SettledModel* m : {&fast, &whole}) {
      std::vector<uint8_t> tiers(flat.objects.size(), 0xFF);
      auto stated = flat;
      stated.header.out_object_host_tier = tiers.data();
      publish_flat(m->rt, stated, /*preserve_resident_kv=*/true);
      EXPECT(std::all_of(tiers.begin(), tiers.begin() + SettledModel::kWeights,
                         [](uint8_t t) { return t == 2u; }));  // no host copies
      EXPECT(m->fill() == (first ? SettledModel::kWeights : 0));
    }
    EXPECT(fast.stayed() == !first && !whole.stayed());
    EXPECT(first || fast.rt.objects().weight_changes() == changes);
    EXPECT(fast.state(flat) == whole.state(flat));
    EXPECT(fast.all_in_place() && whole.all_in_place());
    if (p.phase == 1u) fast.rt.settle_weights(*flat.c_pass());
    EXPECT(fast.rt.weights_settled());

    // The K/V plane keeps its first granule's rows through every size.
    const uint8_t* kv = fast.rt.resident_device_ptr(fast.kv());
    auto* rows = reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(kv));
    if (first) CK(launch_fill_u32(rows, fast.g / 4, 0x4B560000u, nullptr));
    CK(cudaDeviceSynchronize());
    EXPECT(read_device_u32(kv) == 0x4B560000u && fast.rt.objects().get(fast.kv()).mapped_bytes() == p.kv * fast.g);
    if (p.phase == 0u) {
      CudaStream compute;
      compute.create();
      fast.rt.executor().start_pass(fast.rt.lists(), compute);
      fast.rt.executor().begin_step(0);
      CK(launch_fill_u32(reinterpret_cast<uint32_t*>(fast.rt.objects().arena().ptr() + fast.arena_at),
                         2 * fast.g / 4, 0u, compute));
      fast.rt.executor().end_step(0);
      fast.rt.executor().finish_pass();
      EXPECT(fast.all_in_place());
    }
    first = false;
  }
  fast.rt.clear();
  EXPECT(!fast.rt.weights_settled());
  whole.rt.clear();
}

// A plan that names every weight but the drafter's leaves it in its slot; one that moves, streams, resizes or retargets a
// weight, or a weight changed since the last decode publish, takes the whole publish, and the weights settle again after
// it; a decode plan that keeps a weight off the device settles none; a weight header the whole publish refuses is
// refused.
void test_settled_weights_fall_back_to_the_whole_publish() {
  if (!flyx::cuda::vmm_supported()) return;
  SettledModel m;
  auto decode = m.plan(1u, 1);
  const auto prefill = m.plan(0u, 1);
  auto settle = [&](const flyx::plan::FlatResourcePlan& flat) {
    m.fill();
    m.rt.settle_weights(*flat.c_pass());
    return m.rt.weights_settled();
  };
  publish_flat(m.rt, decode);
  m.rt.settle_weights(*decode.c_pass());
  EXPECT(!m.rt.weights_settled());  // the slots have no contents yet
  EXPECT(settle(decode));

  publish_flat(m.rt, m.plan(0u, 1, SettledModel::kDrafter));
  EXPECT(m.stayed() && m.all_in_place());
  publish_flat(m.rt, decode);
  EXPECT(m.stayed() && m.all_in_place());

  // A plan in another order is the same placement.
  {
    auto turned = m.plan(0u, 1);
    std::swap(turned.objects[1], turned.objects[2]);
    std::swap(turned.objects[1].id, turned.objects[2].id);
    turned.resident_slots[1].object = 2;
    turned.resident_slots[2].object = 1;
    turned.rebind_pointers();
    publish_flat(m.rt, turned);
    EXPECT(m.stayed() && m.all_in_place());
    publish_flat(m.rt, decode);
  }

  // The decode layout moves the drafter: its bytes follow it.
  m.at[SettledModel::kDrafter] += 3 * m.g;
  m.arena_at += 3 * m.g;
  auto moved = m.plan(1u, 1);
  EXPECT(m.rt.plan_keeps_weights(*decode.c_pass(), 1u) && !m.rt.plan_keeps_weights(*moved.c_pass(), 1u));
  publish_flat(m.rt, moved);
  EXPECT(!m.stayed() && !m.rt.weights_settled() && m.rt.last_load_diag().reloc_count == 1);
  EXPECT(m.all_in_place() && settle(moved));
  publish_flat(m.rt, m.plan(0u, 1));
  EXPECT(m.stayed() && m.all_in_place());
  publish_flat(m.rt, moved);
  EXPECT(m.stayed());

  // A prefill whose arena takes the head's slot: the head goes to host memory and streams back in.
  {
    const uint64_t slot = m.at[SettledModel::kHead];
    auto evict = m.plan(0u, 1);
    flyx_res_object& head = evict.objects[SettledModel::kHead];
    head.resident = 0;
    head.keep = FLYX_RES_KEEP_STREAMED;
    head.host_tier = FLYX_RES_HOST_PINNED;
    head.release_source_on_move = 0;
    evict.resident_slots.erase(evict.resident_slots.begin() + SettledModel::kHead);
    evict.steps[0].workspace_bytes = 0;
    evict.steps[0].workspace_arena_offset = FLYX_RES_NO_ARENA_OFFSET;
    evict.pull_before_first.push_back(hand_piece(SettledModel::kHead, m.g, 0, slot));
    evict.steps[0].release_offset = uint32_t(evict.pieces.size());
    evict.steps[0].release_count = 1;
    evict.pieces.push_back(hand_piece(SettledModel::kHead, m.g, 0, slot));
    evict.clobbers.push_back(SettledModel::kHead);
    evict.header.stream_arena_offset = slot;
    evict.header.stream_arena_bytes = m.g;
    evict.rebind_pointers();
    publish_flat(m.rt, evict);
    EXPECT(!m.stayed() && !m.rt.weights_settled());
    const int head_tid = m.tid(SettledModel::kHead);
    EXPECT(!m.rt.is_resident_object(head_tid));
    CudaStream compute;
    compute.create();
    m.rt.executor().start_pass(m.rt.lists(), compute);
    m.rt.executor().begin_step(0);
    EXPECT(read_device_u32(m.rt.objects().current_device_ptr(head_tid, 0, m.g), compute) ==
           m.seed(SettledModel::kHead));
    m.rt.executor().end_step(0);
    m.rt.executor().finish_pass();
    publish_flat(m.rt, moved);
    EXPECT(!m.stayed());
    EXPECT(settle(moved) && m.all_in_place());
    // The head keeps the host copy it was given until a plan asks for its release.
    auto head_tier = [&] {
      uint8_t tier = 0xFF;
      m.rt.fill_live_host_tier(&moved.objects[SettledModel::kHead], 1, &tier);
      return int(tier);
    };
    auto keeps_copy = m.plan(0u, 1);
    keeps_copy.objects[SettledModel::kHead].release_source_on_move = 0;
    publish_flat(m.rt, keeps_copy);
    EXPECT(m.stayed() && m.all_in_place() && head_tier() == 0);
    publish_flat(m.rt, moved);
    EXPECT(m.stayed() && head_tier() == 0);
    publish_flat(m.rt, m.plan(0u, 1));
    EXPECT(!m.stayed() && m.all_in_place() && head_tier() == 2);
    publish_flat(m.rt, moved);
    EXPECT(!m.stayed() && settle(moved));
  }

  // A plan that resizes a weight, or computes one elsewhere, takes the whole publish.
  {
    auto resized = moved;
    resized.objects[2].bytes = resized.resident_slots[2].bytes = m.bytes[2] - 256;
    EXPECT(!m.rt.plan_keeps_weights(*resized.c_pass(), 1u));
    publish_flat(m.rt, resized);
    EXPECT(!m.stayed() && !m.rt.weights_settled());
    publish_flat(m.rt, moved);
    EXPECT(!m.stayed() && settle(moved) && m.all_in_place());

    auto on_cpu = moved;
    on_cpu.objects[1].compute_target = FLYX_RES_COMPUTE_CPU;
    EXPECT(!m.rt.plan_keeps_weights(*on_cpu.c_pass(), 1u));
    publish_flat(m.rt, on_cpu);
    EXPECT(!m.stayed() && settle(on_cpu) && m.all_in_place());
    // CPU compute from a pageable host copy, which the whole publish refuses.
    auto pageable = m.plan(0u, 1);
    pageable.objects[1].compute_target = FLYX_RES_COMPUTE_CPU;
    pageable.objects[1].host_tier = FLYX_RES_HOST_PAGEABLE;
    EXPECT(!m.rt.plan_keeps_weights(*pageable.c_pass(), 0u));
    EXPECT(throws_type<std::invalid_argument>([&] { publish_flat(m.rt, pageable); }));
    EXPECT(m.all_in_place());
    publish_flat(m.rt, moved);
    EXPECT(!m.stayed() && settle(moved));
  }

  // A decode plan that reads a weight from host memory, or streams one, leaves the weights unsettled.
  for (const int keep : {FLYX_RES_KEEP_HOST_READ, FLYX_RES_KEEP_STREAMED}) {
    auto off = moved;
    off.objects[0].resident = 0;
    off.objects[0].keep = keep;
    off.resident_slots.erase(off.resident_slots.begin());
    off.rebind_pointers();
    publish_flat(m.rt, off);
    m.rt.settle_weights(*off.c_pass());
    EXPECT(!m.stayed() && !m.rt.weights_settled() && !m.rt.is_resident_object(m.tid(0)));
    publish_flat(m.rt, moved);
    EXPECT(!m.stayed() && settle(moved) && m.all_in_place());
  }

  // Any change to a weight object unsettles them until the next decode publish.
  m.rt.objects().ensure_host_backing(m.tid(SettledModel::kHead), m.g, HostTier::pageable);
  EXPECT(!m.rt.weights_settled());
  publish_flat(m.rt, m.plan(0u, 1));
  EXPECT(!m.stayed() && !m.rt.weights_settled() && m.all_in_place());
  publish_flat(m.rt, moved);
  EXPECT(!m.stayed() && settle(moved));

  // An invalid plan is refused as the whole publish refuses it: a slot under the prefill's arena, a host tier out of
  // range.
  {
    auto bad = m.plan(0u, 1);
    bad.header.stream_arena_offset = 0;
    bad.steps[0].workspace_arena_offset = 0;
    EXPECT(throws_type<std::invalid_argument>([&] { publish_flat(m.rt, bad); }));
    EXPECT(m.all_in_place());
    publish_flat(m.rt, moved);
    EXPECT(settle(moved));
    auto tier = m.plan(0u, 1);
    tier.objects[1].host_tier = FLYX_RES_HOST_PAGEABLE + 1;
    EXPECT(!m.rt.plan_keeps_weights(*tier.c_pass(), 0u));
    EXPECT(throws_type<std::invalid_argument>([&] { publish_flat(m.rt, tier); }));
    EXPECT(m.all_in_place());
  }
  m.rt.clear();
}

// A refusal, before or inside the switch, leaves the settled weights as they were; a budget that cuts the pool below
// them takes the whole publish, which moves out what no longer fits.
void test_settled_weights_and_a_refused_publish() {
  if (!flyx::cuda::vmm_supported()) return;
  SettledModel m;
  // The drafter sits past the prefill's arena.
  m.at[SettledModel::kDrafter] = m.arena_at + 2 * m.g;
  const auto decode = m.plan(1u, 1), prefill = m.plan(0u, 1);
  publish_flat(m.rt, decode);
  m.fill();
  m.rt.settle_weights(*decode.c_pass());
  EXPECT(m.rt.weights_settled());
  const uint8_t* kv = m.rt.resident_device_ptr(m.kv());
  CK(launch_fill_u32(reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(kv)), m.g / 4, 0x4B560000u, nullptr));
  CK(cudaDeviceSynchronize());

  // Before the switch: the live ceiling holds the weights but not the K/V beside them.
  EXPECT(throws_type<OutOfDeviceMemory>(
      [&] { publish_flat(m.rt, prefill, /*preserve_resident_kv=*/true, m.rt.stream_arena_mapped_bytes()); }));
  EXPECT(m.rt.weights_settled() && m.rt.plan_phase() == 1u && m.all_in_place());

  // Inside it: the pool has no page for a K/V plane the decode fit check does not count.
  {
    auto pinned = m.plan(1u, 1);
    hand_add_object(pinned, "K/V pin", FLYX_RES_OBJ_KV_EXACT, SettledModel::key(40), 16 * m.g, 1, /*persistent=*/1);
    flyx_res_slot s{};
    s.object = int32_t(pinned.objects.size()) - 1;
    s.pool_offset = FLYX_RES_FIXED_VA;
    s.bytes = 16 * m.g;
    pinned.resident_slots.push_back(s);
    pinned.rebind_pointers();
    m.rt.device_pool().trim(0);
    m.rt.device_pool().set_cap_bytes(m.rt.device_pool().created_bytes());
    std::string refusal;
    try {
      publish_flat(m.rt, pinned, /*preserve_resident_kv=*/true);
    } catch (const OutOfDeviceMemory& e) {
      refusal = e.what();
    }
    EXPECT(refusal.find("paged pool cap reached") != std::string::npos);
    m.rt.device_pool().set_cap_bytes(std::numeric_limits<size_t>::max());
    EXPECT(m.rt.weights_settled() && m.all_in_place());
    EXPECT(m.rt.is_resident_object(m.kv()) && read_device_u32(kv) == 0x4B560000u);
  }
  publish_flat(m.rt, prefill, /*preserve_resident_kv=*/true);
  EXPECT(m.stayed() && m.all_in_place());
  publish_flat(m.rt, decode, /*preserve_resident_kv=*/true);
  EXPECT(m.stayed() && m.all_in_place());

  // A prefill without the drafter, whose budget ends the pool at its arena: the drafter's only copy goes to the host.
  const size_t pool = m.arena_at + 2 * m.g, beside = 2 * m.g;
  publish_flat(m.rt, m.plan(0u, 1, SettledModel::kDrafter), /*preserve_resident_kv=*/true, pool + beside);
  EXPECT(!m.stayed() && !m.rt.weights_settled() && m.rt.stream_arena_mapped_bytes() == pool);
  const int drafter = m.tid(SettledModel::kDrafter);
  const ObjectRecord& rec = m.rt.objects().get(drafter);
  EXPECT(!m.rt.is_resident_object(drafter) && rec.has_host_backing() && rec.host_range_valid(0, m.g));
  if (rec.has_host_backing()) {
    EXPECT(*reinterpret_cast<const uint32_t*>(rec.host_ptr()) == m.seed(SettledModel::kDrafter));
  }
  for (int i = 0; i < SettledModel::kDrafter; ++i) EXPECT(m.in_place(i));
  publish_flat(m.rt, decode, /*preserve_resident_kv=*/true);
  EXPECT(!m.stayed() && m.fill() == 1);
  m.rt.settle_weights(*decode.c_pass());
  EXPECT(m.rt.weights_settled() && m.all_in_place());
  m.rt.clear();
}

void test_async_reverse_layer_eviction_and_pageable_ring() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  const size_t g = vmm::granularity(/*host=*/false, 0);
  const uint32_t mask = object_class_bit(ObjectClass::dense_weights) | object_class_bit(ObjectClass::head_weights) |
                        object_class_bit(ObjectClass::workspace);

  // `moved`: L3 and L1 sit in each other's slots of the layout core plans the pass against, as after a pass of the
  // prompt that left them away from their decode slots, and the pass first writes the two slots at different steps.
  // L3 goes to pinned memory, alone in its segment: it leaves from the bytes it holds, ahead of the first write there.
  auto run_scenario = [&](bool force_pageable, bool abort_mid_pass, size_t w_bytes, bool moved = false) {
    PagedRuntime rt(/*device=*/-1, mask, {}, {}, /*register_audit=*/false);
    const size_t ws_bytes = g;

    ResourceManifest m;
    auto add_w = [&](const char* name, ObjectKind kind, OwnerKind owner, int idx, size_t bytes) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = {owner, idx};
      o.part = 0;
      o.bytes = bytes;
      o.key = default_object_key(kind, o.owner, 0);
      return m.add_object(o);
    };
    const int o_head = add_w("head", ObjectKind::head_weights, OwnerKind::model, 0, w_bytes);
    const int o_l0 = add_w("L0", ObjectKind::dense_weights, OwnerKind::layer, 0, w_bytes);
    const int o_l1 = add_w("L1", ObjectKind::dense_weights, OwnerKind::layer, 1, w_bytes);
    const int o_l2 = add_w("L2", ObjectKind::dense_weights, OwnerKind::layer, 2, w_bytes);
    const int o_l3 = add_w("L3", ObjectKind::dense_weights, OwnerKind::layer, 3, w_bytes);
    m.visits = 4;
    for (int l = 0; l < 4; ++l) {
      ResourceStep s;
      s.kind = StepKind::layer;
      s.visit = l;
      s.physical_layer = l;
      s.rows = 8;
      // `moved`: layer 2's workspace takes arena bytes the steps before it leave alone.
      s.workspace_bytes = moved && l == 2 ? 2 * w_bytes : ws_bytes;
      s.uses.push_back({o_l0 + l, 0, w_bytes, Access::read, 0, 0, 0, 0});
      m.steps.push_back(std::move(s));
    }
    {
      ResourceStep sh;
      sh.kind = StepKind::head;
      sh.rows = 8;
      sh.workspace_bytes = ws_bytes;
      sh.uses.push_back({o_head, 0, w_bytes, Access::read, 0, 0, 0, 0});
      m.steps.push_back(std::move(sh));
    }

    // 1. Place decode layout in reverse-layer order: head (dual-copy) < L3 < L2 < L1 < L0 (all single-copy).
    PoolLayoutRequest dreq;
    dreq.objects = {o_head, o_l0, o_l1, o_l2, o_l3};
    dreq.fixed_va.assign(m.objects.size(), 0);
    PoolLayout dlay = build_pool_layout(m, dreq);
    EXPECT(dlay.valid);
    tag_dual_copy(dlay, w_bytes);  // only `head` at offset 0 is dual-copy; L3..L0 are single-copy!
    EXPECT(flyx::test::slot_of(dlay, o_head)->dual_copy);
    EXPECT(!flyx::test::slot_of(dlay, o_l3)->dual_copy);
    EXPECT(!flyx::test::slot_of(dlay, o_l0)->dual_copy);

    auto fill_pattern = [](uint8_t* p, size_t n, uint32_t seed) {
      uint32_t s = seed ? seed : 1u;
      for (size_t i = 0; i < n; ++i) {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        p[i] = uint8_t(s & 0xFFu);
      }
    };
    auto crc32_buf = [](const uint8_t* p, size_t n) -> uint32_t {
      uint32_t c = 0xFFFFFFFFu;
      for (size_t i = 0; i < n; ++i) {
        c ^= p[i];
        for (int b = 0; b < 8; ++b) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
      }
      return ~c;
    };

    WalkPlan wp_dec = floor_plan(m);
    wp_dec.keep.assign(m.objects.size(), Keep::resident);
    wp_dec.ownership.assign(m.objects.size(), OwnershipPolicy::single_copy);
    wp_dec.ownership[size_t(o_head)] = OwnershipPolicy::keep_host_for_streaming;
    wp_dec.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_NONE));
    wp_dec.host_tier[size_t(o_head)] = int8_t(FLYX_RES_HOST_PINNED);
    const ResourceManifest round = flyx::test::without_workspaces(m);
    const WalkResult wr_dec = walk(round, wp_dec);
    EXPECT(wr_dec.valid);

    ManifestRequest req_dec;
    req_dec.phase = ManifestPhase::decode;
    req_dec.rows = 1;
    req_dec.pass_rows = 1;
    auto flat_dec = flatten_resource_plan(round, wr_dec, req_dec, 0, nullptr, &wp_dec, nullptr, &dlay);
    flat_dec.rebind_pointers();
    place_flat(rt, flat_dec);
    publish_flat(rt, flat_dec);

    // Seed unique CRC32 byte patterns into every weight on GPU (and pinned host mirror for dual-copy `head`).
    std::vector<uint32_t> want_crc(5, 0);
    std::vector<int> tids(5, -1);
    for (int i = 0; i < 5; ++i) {
      tids[size_t(i)] = rt.find_object_by_key(m.objects[size_t(i)].key);
      EXPECT(tids[size_t(i)] >= 0 && rt.is_resident_object(tids[size_t(i)]));
      std::vector<uint8_t> buf(w_bytes);
      fill_pattern(buf.data(), w_bytes, uint32_t(1000 + i * 137));
      want_crc[size_t(i)] = crc32_buf(buf.data(), w_bytes);
      const auto& rec = rt.objects().get(tids[size_t(i)]);
      CK(cudaMemcpy(const_cast<uint8_t*>(rt.resident_device_ptr(tids[size_t(i)])), buf.data(), w_bytes,
                    cudaMemcpyHostToDevice));
      rt.mark_pool_contents_valid(tids[size_t(i)], rec.resident_pool_offset, w_bytes);
      if (i == o_head) {
        rt.objects().ensure_host_backing_range(tids[size_t(i)], 0, w_bytes, HostTier::pinned);
        std::memcpy(rt.objects().get(tids[size_t(i)]).host_ptr(), buf.data(), w_bytes);
        rt.objects().add_host_valid_range(tids[size_t(i)], 0, w_bytes);
        rt.mark_dual_copy_host(tids[size_t(i)]);
      } else {
        EXPECT(!rt.objects().get(tids[size_t(i)]).has_host_backing());
      }
    }

    // 2. Compile prefill plan that streams all 5 weights into arena [0, arena_bytes) < dlay.end_bytes,
    //    clobbering head (DROP), L3, L2 (and possibly L1) while L0 survives in the high zone!
    WalkPlan wp_pre = floor_plan(m);
    wp_pre.keep.assign(m.objects.size(), Keep::streamed);
    wp_pre.host_pageable.assign(m.objects.size(), force_pageable ? 1 : 0);
    wp_pre.host_pageable[size_t(o_head)] = 0;
    wp_pre.host_tier.assign(m.objects.size(), int8_t(force_pageable ? FLYX_RES_HOST_PAGEABLE : FLYX_RES_HOST_PINNED));
    wp_pre.host_tier[size_t(o_head)] = int8_t(FLYX_RES_HOST_PINNED);
    if (moved) {
      wp_pre.host_pageable[size_t(o_l3)] = 0;
      wp_pre.host_tier[size_t(o_l3)] = int8_t(FLYX_RES_HOST_PINNED);
    }
    wp_pre.pull_ahead = 1;
    wp_pre.stage_ahead = force_pageable ? 1 : 0;
    const WalkResult wr_pre = walk(m, wp_pre);
    EXPECT(wr_pre.valid);
    StreamArenaOptions aopt;
    const StreamArenaPlan aplan = plan_stream_arena(m, wp_pre, wr_pre, aopt);
    EXPECT(aplan.valid && aplan.arena_bytes < dlay.end_bytes);

    ManifestRequest req_pre;
    req_pre.phase = ManifestPhase::prefill;
    req_pre.rows = 8;
    req_pre.pass_rows = 8;
    PoolLayout core_layout = dlay;
    if (moved) {
      for (PoolSlotLayout& s : core_layout.slots) {
        if (s.object_id == o_l3 || s.object_id == o_l1) s.object_id = s.object_id == o_l3 ? o_l1 : o_l3;
      }
    }
    auto flat_pre = flatten_resource_plan(m, wr_pre, req_pre, 0, nullptr, &wp_pre, &aplan, nullptr, &core_layout,
                                          /*emit_promotions=*/false);
    EXPECT(!flat_pre.clobbers.empty());

    // Enter prefill: async eviction must arm without upfront sync!
    publish_flat(rt, flat_pre);
    const auto& diag = rt.last_load_diag();
    EXPECT(diag.async_evict_count >= 1);
    EXPECT(diag.async_evict_segments >= 1);
    if (moved) {
      EXPECT(diag.async_evict_pinned_count == 1 && diag.async_evict_segments == 2);
      // The first step of the pass that writes into the bytes a weight holds.
      auto first_write = [&](int obj) {
        const PoolSlotLayout* held = flyx::test::slot_of(dlay, obj);
        auto meets = [&](size_t at, size_t bytes) {
          return at != kNoArenaOffset && bytes > 0 && at < held->offset + held->bytes && held->offset < at + bytes;
        };
        const StepLists& lists = rt.lists();
        for (const auto& p : lists.pull_before_first) {
          if (meets(p.arena_offset, p.bytes)) return size_t(0);
        }
        for (size_t si = 0; si < lists.steps.size(); ++si) {
          const auto& st = lists.steps[si];
          bool written = meets(st.workspace_arena_offset, st.workspace_bytes);
          for (const auto& p : st.allocate) written = written || meets(p.arena_offset, p.bytes);
          for (const auto& p : st.pull_for_next) written = written || meets(p.arena_offset, p.bytes);
          if (written) return si;
        }
        return lists.steps.size();
      };
      EXPECT(first_write(o_l3) < first_write(o_l1) && first_write(o_l1) < rt.lists().steps.size());
    } else if (force_pageable) {
      EXPECT(diag.async_evict_pageable_count == diag.async_evict_count);
      EXPECT(rt.transfer_engine().d2h_ring().bytes() == size_t(D2hRing::kSlots) * D2hRing::kSlotBytes);
    } else {
      EXPECT(diag.async_evict_pinned_count == diag.async_evict_count);
    }
    EXPECT(diag.high_zone_surviving_count >= 1);

    // Collect which objects were evicted vs high-zone survivors.
    std::vector<int> evicted_objs;
    std::vector<int> survivor_objs;
    for (int i = 1; i < 5; ++i) {
      if (rt.objects().get(tids[size_t(i)]).has_host_backing()) evicted_objs.push_back(i);
      else survivor_objs.push_back(i);
    }
    EXPECT(!evicted_objs.empty());
    EXPECT(!survivor_objs.empty());

    // 3. Execute prefill pass (or abort mid-pass): overwrite every step's workspace slice with 0xAA on compute_stream
    //    to prove GPU-side eviction fences prevent premature clobber, AND verify every pulled weight matches CRC32!
    CudaStream comp;
    comp.create();
    StepExecutor& exec = rt.executor();
    exec.start_pass(rt.lists(), comp);
    for (size_t si = 0; si < rt.lists().steps.size(); ++si) {
      exec.begin_step(si);
      const auto& st = rt.lists().steps[si];
      if (st.has_workspace()) {
        CK(cudaMemsetAsync(rt.objects().arena().ptr() + st.workspace_arena_offset, 0xAA, st.workspace_bytes, comp));
      }
      // Verify the weight pulled for this step has exact CRC32 on GPU!
      const int obj_idx = (si < 4) ? (o_l0 + int(si)) : o_head;
      const int tid = tids[size_t(obj_idx)];
      const uint8_t* dev_p = rt.objects().current_device_ptr(tid, 0, w_bytes);
      EXPECT(dev_p != nullptr);
      std::vector<uint8_t> gpu_rb(w_bytes, 0);
      CK(cudaStreamSynchronize(comp));
      CK(cudaMemcpy(gpu_rb.data(), dev_p, w_bytes, cudaMemcpyDeviceToHost));
      EXPECT(crc32_buf(gpu_rb.data(), w_bytes) == want_crc[size_t(obj_idx)]);
      if (abort_mid_pass && si == 0) {
        exec.abort_pass();
        break;
      }
      exec.end_step(si);
    }
    if (!abort_mid_pass) exec.finish_pass();

    // 4. After finish_pass OR abort_pass: zero pending evictions, EVERY evicted single-copy weight is host_valid
    //    with 100% bit-exact CRC32 (never corrupted by 0xAA and never discarded on abort!).
    EXPECT(!rt.evictions().any());
    for (int idx : evicted_objs) {
      const int tid = tids[size_t(idx)];
      const auto& rec = rt.objects().get(tid);
      EXPECT(rec.has_host_backing() && rec.host_range_valid(0, w_bytes));
      const bool pageable = force_pageable && !(moved && idx == o_l3);
      EXPECT(rec.host_tier == (pageable ? HostTier::pageable : HostTier::pinned));
      EXPECT(crc32_buf(rec.host_ptr(), w_bytes) == want_crc[size_t(idx)]);
    }
    for (int idx : survivor_objs) {
      const int tid = tids[size_t(idx)];
      const PoolSlotLayout* ds = flyx::test::slot_of(dlay, idx);
      EXPECT(ds != nullptr);
      std::vector<uint8_t> hz_rb(w_bytes, 0);
      CK(cudaMemcpy(hz_rb.data(), rt.objects().arena().ptr() + ds->offset, w_bytes, cudaMemcpyDeviceToHost));
      EXPECT(crc32_buf(hz_rb.data(), w_bytes) == want_crc[size_t(idx)]);
    }
  };

  // Part 1: Pinned async eviction (2 x 2 MiB weights) + full pass.
  run_scenario(/*force_pageable=*/false, /*abort_mid_pass=*/false, 2 * g);
  // Part 2: Pageable 4 x 16 MiB cached D2H ring — both packed small objects (< 16 MiB) and multi-chunk (20 MiB).
  run_scenario(/*force_pageable=*/true, /*abort_mid_pass=*/false, g);
  run_scenario(/*force_pageable=*/true, /*abort_mid_pass=*/false, 10 * g);
  // Part 3: abort_pass() drains single-copy evictions losslessly (both pinned and pageable!).
  run_scenario(/*force_pageable=*/false, /*abort_mid_pass=*/true, 2 * g);
  run_scenario(/*force_pageable=*/true, /*abort_mid_pass=*/true, 10 * g);
  // Part 4: weights away from the slots core's layout gives them (issue 638).
  run_scenario(/*force_pageable=*/true, /*abort_mid_pass=*/false, 2 * g, /*moved=*/true);
}

// Cut 3d: final-pass in-place promotion (FLYX_RES_PIECE_PROMOTE).
// Verifies:
//  1) plan_stream_arena(..., decode_layout) + flatten_resource_plan(..., emit_promotions=true) tags promoted pulls;
//  2) non-final pass finish_pass(false) and abort_pass() NEVER promote slots prematurely;
//  3) final pass finish_pass(true) makes landed pulls valid in the pool, so enter_decode skips
//     Step C H2D for promoted weights, releases their single-copy host backing, and preserves bit-exact CRC32.
void test_final_pass_inplace_promotion() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;

  auto fill_pattern = [](uint8_t* dst, size_t n, uint32_t seed) {
    uint32_t* p = reinterpret_cast<uint32_t*>(dst);
    for (size_t i = 0; i < n / 4; ++i) p[i] = seed ^ uint32_t(i * 2654435761u);
  };
  auto crc32_buf = [](const uint8_t* data, size_t n) -> uint32_t {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) {
      crc ^= data[i];
      for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
    }
    return ~crc;
  };

  struct RunOutcome {
    size_t promoted_count = 0;
    uint64_t promoted_bytes = 0;
    size_t stepc_count = 0;
    uint64_t stepc_bytes = 0;
    size_t n_plan_promoted = 0;
    size_t w_bytes = 0;
  };

  auto run_mode = [&](int mode) -> RunOutcome {
    // mode 0 = non-final finish_pass(false), mode 1 = abort_pass(), mode 2 = final finish_pass(true)
    PagedRuntime rt(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false);
    const size_t g = rt.device_pool().granule();
    const size_t w_bytes = 2 * g;  // 4 MiB per weight

    ResourceManifest m;
    auto add_obj = [&](const char* name, ObjectKind kind, OwnerKind ok, int idx) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = {ok, idx};
      o.part = 0;
      o.bytes = w_bytes;
      o.key = default_object_key(kind, o.owner, 0);
      return m.add_object(std::move(o));
    };
    const int o_head = add_obj("head", ObjectKind::head_weights, OwnerKind::model, 0);
    const int o_l0 = add_obj("L0_dense", ObjectKind::dense_weights, OwnerKind::layer, 0);
    const int o_l1 = add_obj("L1_dense", ObjectKind::dense_weights, OwnerKind::layer, 1);
    const int o_l2 = add_obj("L2_dense", ObjectKind::dense_weights, OwnerKind::layer, 2);
    const int o_l3 = add_obj("L3_dense", ObjectKind::dense_weights, OwnerKind::layer, 3);

    // 5 prefill steps: L0 -> L1 -> L2 -> L3 -> head, with workspace on early layers only so late pulls land in place.
    for (int l = 0; l < 4; ++l) {
      ResourceStep st;
      st.kind = StepKind::layer;
      st.name = "L" + std::to_string(l);
      st.visit = l;
      st.physical_layer = l;
      st.rows = 8;
      if (l < 2) st.workspace_bytes = w_bytes / 2;
      st.uses.push_back({o_l0 + l, 0, w_bytes, Access::read, 0, 0, 0, 0});
      m.steps.push_back(std::move(st));
    }
    {
      ResourceStep st;
      st.kind = StepKind::head;
      st.name = "head";
      st.rows = 8;
      st.uses.push_back({o_head, 0, w_bytes, Access::read, 0, 0, 0, 0});
      m.steps.push_back(std::move(st));
    }
    m.visits = 4;

    // Decode pool layout: reverse order head (offset 0) < L3 < L2 < L1 < L0; all single-copy so every
    // clobbered object exercises eviction + promotion (or Step C H2D when not promoted).
    PoolLayoutRequest dreq;
    for (int i = 0; i < 5; ++i) dreq.objects.push_back(i);
    dreq.fixed_va.assign(m.objects.size(), 0);
    PoolLayout dlay = build_pool_layout(m, dreq);
    EXPECT(dlay.valid);
    tag_dual_copy(dlay, 0);  // all single-copy

    WalkPlan wp_dec = floor_plan(m);
    wp_dec.keep.assign(m.objects.size(), Keep::resident);
    wp_dec.ownership.assign(m.objects.size(), OwnershipPolicy::single_copy);
    wp_dec.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_NONE));
    const ResourceManifest round = flyx::test::without_workspaces(m);
    const WalkResult wr_dec = walk(round, wp_dec);
    EXPECT(wr_dec.valid);
    ManifestRequest req_dec;
    req_dec.phase = ManifestPhase::decode;
    req_dec.rows = 1;
    req_dec.pass_rows = 1;
    auto flat_dec = flatten_resource_plan(round, wr_dec, req_dec, 0, nullptr, &wp_dec, nullptr, &dlay);
    publish_flat(rt, flat_dec);

    std::vector<int> tids(5, -1);
    std::vector<uint32_t> want_crc(5, 0);
    for (int i = 0; i < 5; ++i) {
      tids[size_t(i)] = rt.find_object_by_key(flat_dec.objects[size_t(i)].key);
      EXPECT(tids[size_t(i)] >= 0);
      std::vector<uint8_t> buf(w_bytes);
      fill_pattern(buf.data(), w_bytes, 0xD1000000u + uint32_t(i << 16));
      want_crc[size_t(i)] = crc32_buf(buf.data(), w_bytes);
      const PoolSlotLayout* ds = flyx::test::slot_of(dlay, i);
      EXPECT(ds != nullptr);
      CK(cudaMemcpy(rt.objects().arena().ptr() + ds->offset, buf.data(), w_bytes, cudaMemcpyHostToDevice));
      rt.mark_pool_contents_valid(tids[size_t(i)], ds->offset, w_bytes);
      EXPECT(!rt.objects().get(tids[size_t(i)]).has_host_backing());
    }

    // Prefill plan with decode_layout hint and emit_promotions=true.
    WalkPlan wp_pre = floor_plan(m);
    wp_pre.keep.assign(m.objects.size(), Keep::streamed);
    wp_pre.host_pageable.assign(m.objects.size(), 0);
    wp_pre.host_tier.assign(m.objects.size(), int8_t(FLYX_RES_HOST_PINNED));
    wp_pre.pull_ahead = 1;
    const WalkResult wr_pre = walk(m, wp_pre);
    EXPECT(wr_pre.valid);
    StreamArenaOptions aopt;
    aopt.decode_layout = &dlay;
    const StreamArenaPlan aplan = plan_stream_arena(m, wp_pre, wr_pre, aopt);
    EXPECT(aplan.valid && aplan.arena_bytes < dlay.end_bytes);

    ManifestRequest req_pre;
    req_pre.phase = ManifestPhase::prefill;
    req_pre.rows = 8;
    req_pre.pass_rows = 8;
    auto flat_pre =
        flatten_resource_plan(m, wr_pre, req_pre, 0, nullptr, &wp_pre, &aplan, nullptr, &dlay, /*emit_promotions=*/true);

    size_t n_plan_promoted = 0;
    std::unordered_set<int> promoted_oids;
    for (const auto& fp : flat_pre.pull_before_first) {
      if ((fp.flags & FLYX_RES_PIECE_PROMOTE) != 0u) {
        ++n_plan_promoted;
        promoted_oids.insert(fp.object);
      }
    }
    for (const auto& fp : flat_pre.pieces) {
      if ((fp.flags & FLYX_RES_PIECE_PROMOTE) != 0u) {
        ++n_plan_promoted;
        promoted_oids.insert(fp.object);
      }
    }
    EXPECT(n_plan_promoted >= 1);

    publish_flat(rt, flat_pre);

    // Confirm plan_translate propagated promote_in_place onto StepLists.
    size_t translated_promoted = 0;
    for (const auto& p : rt.lists().pull_before_first)
      if (p.promote_in_place) ++translated_promoted;
    for (const auto& st : rt.lists().steps)
      for (const auto& p : st.pull_for_next)
        if (p.promote_in_place) ++translated_promoted;
    EXPECT(translated_promoted == n_plan_promoted);

    CudaStream comp;
    comp.create();
    StepExecutor& exec = rt.executor();
    exec.start_pass(rt.lists(), comp);
    for (size_t si = 0; si < rt.lists().steps.size(); ++si) {
      exec.begin_step(si);
      const auto& st = rt.lists().steps[si];
      if (st.has_workspace()) {
        CK(cudaMemsetAsync(rt.objects().arena().ptr() + st.workspace_arena_offset, 0x55, st.workspace_bytes, comp));
      }
      if (mode == 1 && si == 1) {
        exec.abort_pass();
        break;
      }
      exec.end_step(si);
    }
    if (mode == 0) exec.finish_pass(/*return_to_decode=*/false);
    else if (mode == 2) rt.finish_pass(/*return_to_decode=*/true);

    // Re-enter decode and inspect diagnostics + bit-exact GPU contents!
    publish_flat(rt, flat_dec);
    const auto& dec_diag = rt.last_load_diag();
    for (int i = 0; i < 5; ++i) {
      const PoolSlotLayout* ds = flyx::test::slot_of(dlay, i);
      EXPECT(ds != nullptr);
      EXPECT(rt.is_pool_contents_valid(tids[size_t(i)], w_bytes));
      EXPECT(!rt.objects().get(tids[size_t(i)]).has_host_backing());
      std::vector<uint8_t> gpu_rb(w_bytes, 0);
      CK(cudaMemcpy(gpu_rb.data(), rt.objects().arena().ptr() + ds->offset, w_bytes, cudaMemcpyDeviceToHost));
      EXPECT(crc32_buf(gpu_rb.data(), w_bytes) == want_crc[size_t(i)]);
    }

    RunOutcome out;
    out.promoted_count = dec_diag.promoted_in_place_count;
    out.promoted_bytes = dec_diag.promoted_in_place_bytes;
    out.stepc_count = dec_diag.stepc_count;
    out.stepc_bytes = dec_diag.stepc_bytes;
    out.n_plan_promoted = n_plan_promoted;
    out.w_bytes = w_bytes;
    return out;
  };

  const RunOutcome non_final = run_mode(0);
  const RunOutcome aborted = run_mode(1);
  const RunOutcome final_pass = run_mode(2);

  EXPECT(non_final.promoted_count == 0 && non_final.promoted_bytes == 0);
  EXPECT(aborted.promoted_count == 0 && aborted.promoted_bytes == 0);
  EXPECT(final_pass.promoted_count == final_pass.n_plan_promoted);
  EXPECT(final_pass.promoted_bytes == uint64_t(final_pass.n_plan_promoted) * uint64_t(final_pass.w_bytes));
  EXPECT(final_pass.stepc_count + final_pass.promoted_count == non_final.stepc_count);
  EXPECT(final_pass.stepc_bytes + final_pass.promoted_bytes == non_final.stepc_bytes);
}

void test_hybrid_pool_quiesce_sleeps_immediately() {
  using flyx::cuda::HybridPool;

  // HybridPool::quiesce() clears awake_until_ immediately so workers enter CV wait instead of spinning kAwakeMs,
  // and wake() while paused keeps workers asleep.  The awake window is read exactly; what the workers do is polled,
  // to deadlines only a stuck worker misses: under ctest -j a worker can be kept off a core for longer than a fixed
  // 25 ms or kAwakeMs, and a wait also ends every 200 ms and starts again (all_sleeping() false for a moment).
  HybridPool pool(3, flyx::cuda::CpuIsa::scalar);
  auto wait_sleeping = [&](bool want) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
      if (pool.all_sleeping() == want) return true;
      if (std::chrono::steady_clock::now() >= deadline) return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  };
  // A launch wakes them: launches kAwakeMs apart until a worker is seen out of its wait.  One launch alone can pass
  // unseen: a worker kept off a core until its window has closed again goes back to waiting.
  auto wake_until_awake = [&] {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
      pool.wake();
      if (pool.awake_until_for_test() == 0) return false;  // the launch opened no window
      const auto next = std::chrono::steady_clock::now() + std::chrono::milliseconds(HybridPool::kAwakeMs);
      while (std::chrono::steady_clock::now() < next) {
        if (!pool.all_sleeping()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      if (std::chrono::steady_clock::now() >= deadline) return false;
    }
  };
  EXPECT(wait_sleeping(true));
  EXPECT(wake_until_awake());
  pool.quiesce();
  EXPECT(pool.paused());
  EXPECT(pool.awake_until_for_test() == 0);  // at once: no worker spins out kAwakeMs (50 ms)
  EXPECT(wait_sleeping(true));
  pool.wake();
  EXPECT(pool.awake_until_for_test() == 0);  // paused: the launch opens no window
  EXPECT(wait_sleeping(true));
  pool.resume();
  EXPECT(!pool.paused());
  EXPECT(wake_until_awake());
  pool.quiesce();
  EXPECT(pool.awake_until_for_test() == 0);
  EXPECT(wait_sleeping(true));
}

void test_object_va_slab_suballoc_and_grow_coalescing() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  {
    ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
    constexpr int kCount = 64;
    std::vector<int> ids;
    ids.reserve(kCount);
    for (int i = 0; i < kCount; ++i) {
      ObjectDesc d;
      d.name = "slab_kv_" + std::to_string(i);
      d.kind = ObjectClass::kv_exact;
      d.va_bytes = 2 * g;
      d.logical_bytes = 2 * g;
      ids.push_back(table.add_object(d));
    }
    const uintptr_t base0 = table.get(ids[0]).device.va();
    EXPECT(base0 != 0 && (base0 % g) == 0);
    // All 64 objects sub-allocate contiguously from one coarse VaSlab without per-object cuMemAddressReserve.
    for (int i = 0; i < kCount; ++i) {
      EXPECT(table.get(ids[i]).device.va() == base0 + size_t(i) * 2 * g);
    }

    // Map device + host granules on two adjacent slab-allocated objects and verify full data isolation.
    const int a = ids[kCount - 2];
    const int b = ids[kCount - 1];
    table.map_device(a, 2 * g);
    table.map_device(b, 2 * g);
    table.ensure_host_backing(a, 2 * g);
    table.ensure_host_backing(b, 2 * g);
    const uintptr_t host_a = table.get(a).pinned.va();
    const uintptr_t host_b = table.get(b).pinned.va();
    EXPECT(host_a == base0 + size_t(kCount) * 2 * g);
    EXPECT(host_b == base0 + size_t(kCount + 1) * 2 * g);

    std::memset(table.get(a).host_ptr(), 0x5A, 2 * g);
    std::memset(table.get(b).host_ptr(), 0xA5, 2 * g);
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(a).fixed_device_ptr()), (2 * g) / 4, 0x11000000u,
                       nullptr));
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(b).fixed_device_ptr()), (2 * g) / 4, 0x22000000u,
                       nullptr));
    CK(cudaDeviceSynchronize());
    uint32_t va_first = 0, vb_first = 0;
    CK(cudaMemcpy(&va_first, table.get(a).fixed_device_ptr(), 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&vb_first, table.get(b).fixed_device_ptr(), 4, cudaMemcpyDeviceToHost));
    EXPECT(va_first == 0x11000000u && vb_first == 0x22000000u);
    EXPECT(table.get(a).host_ptr()[0] == 0x5Au && table.get(a).host_ptr()[2 * g - 1] == 0x5Au);
    EXPECT(table.get(b).host_ptr()[0] == 0xA5u && table.get(b).host_ptr()[2 * g - 1] == 0xA5u);

    // Unmap object b (both device and host) and grow its VA: its old device_va and host_va return to the slab,
    // host_va coalesces with the free tail, and the grown 6*g range allocates cleanly inside the same slab.
    table.unmap_device(b);
    table.release_host_backing(b);
    EXPECT(table.get(b).mapped_bytes() == 0 && table.get(b).pinned.backed_bytes() == 0);
    table.grow_device_va(b, 6 * g);
    EXPECT(table.get(b).va_bytes == 6 * g);
    EXPECT(table.get(b).pinned.va() == 0);
    // Freed host_b coalesced with the slab tail, so the grown 6*g device_va reuses host_b's start offset in-place.
    EXPECT(table.get(b).device.va() == host_b);
    table.map_device(b, 6 * g);
    table.ensure_host_backing(b, 6 * g);
    EXPECT(table.get(b).pinned.va() == host_b + 6 * g);
    CK(launch_fill_u32(reinterpret_cast<uint32_t*>(table.get(b).fixed_device_ptr()), (6 * g) / 4, 0x33000000u,
                       nullptr));
    CK(cudaDeviceSynchronize());
    uint32_t vb_tail = 0;
    CK(cudaMemcpy(&vb_tail, table.get(b).fixed_device_ptr() + 6 * g - 4, 4, cudaMemcpyDeviceToHost));
    EXPECT(vb_tail == 0x33000000u + uint32_t((6 * g) / 4 - 1));
    // Object a must remain untouched after b grew and mapped in the same slab.
    CK(cudaMemcpy(&va_first, table.get(a).fixed_device_ptr(), 4, cudaMemcpyDeviceToHost));
    EXPECT(va_first == 0x11000000u && table.get(a).host_ptr()[0] == 0x5Au);
  }
  EXPECT(dev_pool.lent_bytes() == 0);
  EXPECT(host_pool.lent_bytes() == 0);
}

void test_ple_prefetch_cross_pass_double_buffer() {
  constexpr int kTableRows = 4096;
  constexpr int kNgram = 4;
  constexpr int kHeadsPerOrder = 2;
  constexpr int kHeads = (kNgram - 1) * kHeadsPerOrder;  // 6
  constexpr int kRowWidth = 16;
  constexpr size_t kStride = size_t(kRowWidth) * sizeof(uint16_t);  // BF16 = 32 bytes/row

  // Build deterministic BF16 table in memory served through PackedRows disk read_at (hot_bytes = 0 so every batch
  // read increments PackedRows::stats().batches and pages_read).
  std::vector<uint8_t> table_bytes(size_t(kTableRows) * kStride, 0);
  auto encode_bf16 = [](float v) -> uint16_t {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return uint16_t(bits >> 16);
  };
  for (int row = 0; row < kTableRows; ++row) {
    auto* dst = reinterpret_cast<uint16_t*>(table_bytes.data() + size_t(row) * kStride);
    for (int d = 0; d < kRowWidth; ++d) {
      // Exact in BF16 (small integer / quarter steps) so decoded float32 matches bit-for-bit.
      const float val = float((row % 127) - 63) + 0.25f * float(d % 4);
      dst[d] = encode_bf16(val);
    }
  }
  struct MemFile {
    const uint8_t* data;
    size_t size;
    std::atomic<uint64_t> read_calls{0};
    std::atomic<bool> fail{false};     // every read fails (a disk error)
    std::atomic<int> delay_us{0};      // every read takes this long (a slow disk)
    static int read_at(const void* ctx, uint64_t off, void* dst, size_t n) {
      auto* self = const_cast<MemFile*>(static_cast<const MemFile*>(ctx));
      self->read_calls.fetch_add(1, std::memory_order_relaxed);
      if (const int us = self->delay_us.load(std::memory_order_relaxed); us > 0)
        std::this_thread::sleep_for(std::chrono::microseconds(us));
      if (self->fail.load(std::memory_order_relaxed)) return -1;
      if (off + n > self->size) return -1;
      std::memcpy(dst, self->data + off, n);
      return 0;
    }
  } mf{table_bytes.data(), table_bytes.size()};

  flyx_tensor_view tv{};
  tv.ndim = 2;
  tv.shape[0] = kTableRows;
  tv.shape[1] = kRowWidth;
  tv.dtype = FLYX_DT_BF16;
  tv.nbytes = table_bytes.size();
  tv.file = &mf;
  tv.read_at = MemFile::read_at;
  tv.file_offset = 0;

  flyx::backends::PackedRows::Options ropts;
  ropts.io_threads = 2;
  auto store = std::make_shared<flyx::backends::PackedRows>(tv, FLYX_PLE_DISK, /*hot_bytes=*/0, /*host_room=*/0, ropts);

  flyx_bmodel m;
  PleBlock pb;
  pb.dims.ngram = kNgram;
  pb.dims.heads_per_order = kHeadsPerOrder;
  pb.dims.row_width = kRowWidth;
  pb.dims.eos = 0;
  pb.host_multipliers = {1315423911ull, 2654435761ull, 2246822519ull, 3266489917ull};
  pb.host_offsets = {0, 512, 1024, 1536, 2048, 2560};
  pb.host_moduli = {512, 512, 512, 512, 512, 512};
  pb.state = 0;
  pb.dtype = FLYX_DT_BF16;
  pb.scale = 1.0f;
  pb.stride = kStride;
  pb.store = store;
  m.blocks.push_back(pb);

  flyx_seq seq;
  seq.m = &m;
  CK(cudaStreamCreateWithFlags(&seq.st, cudaStreamNonBlocking));
  seq.ple_prefetch.allocate(&seq, &m, &seq.ple_failed);

  constexpr int kTotalToks = 80;
  std::vector<int32_t> tokens(kTotalToks);
  for (int i = 0; i < kTotalToks; ++i) tokens[size_t(i)] = 5 + (i * 19 + 3) % 97;

  // Compute expected decoded float32 output for every [pos, pos + n) via host hash_pass.
  auto verify_materialize = [&](int32_t pos0, int n, const int32_t* toks, const int32_t* prev, int32_t n_prev) {
    const size_t floats = size_t(n) * size_t(kHeads) * size_t(kRowWidth);
    float* dev_out = nullptr;
    CK(cudaMalloc(&dev_out, floats * sizeof(float)));
    CK(cudaMemsetAsync(dev_out, 0, floats * sizeof(float), seq.st));
    seq.position = pos0;
    Pass ps{};
    ps.s = &seq;
    ps.rows = n;
    ps.v.L.st = seq.st;
    ps.v.b.ple_embed = dev_out;
    seq.ple_prefetch.materialize(ps, std::get<PleBlock>(m.blocks[0]));
    EXPECT(!seq.ple_failed.load(std::memory_order_acquire));
    std::vector<float> got(floats, -999.0f);
    CK(cudaMemcpyAsync(got.data(), dev_out, floats * sizeof(float), cudaMemcpyDeviceToHost, seq.st));
    CK(cudaStreamSynchronize(seq.st));
    CK(cudaFree(dev_out));

    std::vector<int32_t> ids(size_t(n) * size_t(kHeads));
    flyx::ops::ple::hash_pass(pb.dims, pb.host_multipliers.data(), pb.host_offsets.data(), pb.host_moduli.data(), pos0,
                              toks, n, prev, n_prev, ids.data());
    bool exact = true;
    for (int r = 0; r < n && exact; ++r) {
      for (int h = 0; h < kHeads && exact; ++h) {
        const int32_t row_id = ids[size_t(r) * size_t(kHeads) + size_t(h)];
        for (int d = 0; d < kRowWidth; ++d) {
          const float want = float((row_id % 127) - 63) + 0.25f * float(d % 4);
          if (got[(size_t(r) * size_t(kHeads) + size_t(h)) * size_t(kRowWidth) + size_t(d)] != want) {
            exact = false;
            break;
          }
        }
      }
    }
    EXPECT(exact);
  };

  // Case A: 2-pass reuse — prefetch [0, 64), run Pass 1 [0, 32) in two sub-passes, keep tail via finish_prefill_pass,
  // then prefetch+run Pass 2 [32, 64) with ZERO extra PackedRows batches or disk reads.
  using Offer = PlePrefetcher::Offer;
  store->reset_stats();
  EXPECT(seq.ple_prefetch.offer(&m, 0, tokens.data(), 32, nullptr, 0).cover == PlePrefetcher::Cover::kMiss);
  seq.ple_prefetch.prefetch_prompt(&m, 0, tokens.data(), 64, nullptr, 0);
  EXPECT(store->stats().batches == 1);
  // The read-ahead's offer: [0, 32) whole, its read's key and lease; [0, 80) only its first 64 rows; other tokens none.
  const Offer early = seq.ple_prefetch.offer(&m, 0, tokens.data(), 32, nullptr, 0);
  EXPECT(early.cover == PlePrefetcher::Cover::kFull && early.covered == 32 && early.pos0 == 0 && early.rows == 32);
  EXPECT(early.kind == flyx::interfaces::PrefetchKind::kPleTable && early.block == 0 && early.generation != 0 &&
         early.content_hash != 0);
  EXPECT(early.io == PlePrefetcher::IoStatus::kReading && early.host_lease_bytes > 0);
  EXPECT(early.host_lease_bytes == seq.ple_prefetch.host_lease_bytes());
  const Offer longer = seq.ple_prefetch.offer(&m, 0, tokens.data(), kTotalToks, nullptr, 0);
  EXPECT(longer.cover == PlePrefetcher::Cover::kPrefix && longer.covered == 64 &&
         flyx::interfaces::same_read(longer, early));
  std::vector<int32_t> other(tokens.begin(), tokens.begin() + 32);
  other[5] ^= 1;
  const Offer changed = seq.ple_prefetch.offer(&m, 0, other.data(), 32, nullptr, 0);
  EXPECT(changed.cover == PlePrefetcher::Cover::kMiss && changed.covered == 0 && changed.host_lease_bytes == 0);
  EXPECT(store->stats().batches == 1);  // offers read nothing
  const int subs_a[3] = {0, 16, 32};
  const Offer taken = seq.ple_prefetch.begin_prefill(&m, 0, tokens.data(), 32, nullptr, 0, subs_a, 2);
  EXPECT(taken.cover == PlePrefetcher::Cover::kFull && flyx::interfaces::same_read(taken, early));
  EXPECT(store->stats().batches == 1);
  verify_materialize(0, 16, tokens.data(), nullptr, 0);
  verify_materialize(16, 16, tokens.data() + 16, tokens.data(), 16);
  seq.ple_prefetch.finish_prefill_pass(32);
  // The kept tail: the same read, now waited for.
  const Offer kept = seq.ple_prefetch.offer(&m, 32, tokens.data() + 32, 32, tokens.data() + 24, 8);
  EXPECT(kept.cover == PlePrefetcher::Cover::kFull && flyx::interfaces::same_read(kept, early) &&
         kept.io == PlePrefetcher::IoStatus::kComplete);

  seq.ple_prefetch.prefetch_prompt(&m, 32, tokens.data() + 32, 32, tokens.data() + 24, 8);
  seq.ple_prefetch.begin_prefill(&m, 32, tokens.data() + 32, 32, tokens.data() + 24, 8);
  EXPECT(store->stats().batches == 1);  // zero re-read on Pass 2!
  verify_materialize(32, 32, tokens.data() + 32, tokens.data() + 24, 8);
  seq.ple_prefetch.end_prefill();
  EXPECT(seq.ple_prefetch.host_lease_bytes() == 0);  // the lease ends with the rows
  EXPECT(seq.ple_prefetch.offer(&m, 32, tokens.data() + 32, 32, tokens.data() + 24, 8).cover ==
         PlePrefetcher::Cover::kMiss);

  // Case B: 3-pass double-buffered lookahead (`pass` + `next`) with boundary straddling and promotion.
  // Prefetch [0, 48) -> Pass 1 [0, 24) -> finish(24) -> prefetch [24, 72) queues ONLY [48, 72) into `next` ->
  // Pass 2 straddles [24, 56) across `pass` [24, 48) + `next` [48, 56) -> finish(56) promotes `next` -> Pass 3 [56, 72).
  store->reset_stats();
  seq.ple_prefetch.prefetch_prompt(&m, 0, tokens.data(), 48, nullptr, 0);
  EXPECT(store->stats().batches == 1);
  seq.ple_prefetch.begin_prefill(&m, 0, tokens.data(), 24, nullptr, 0);
  EXPECT(store->stats().batches == 1);
  verify_materialize(0, 24, tokens.data(), nullptr, 0);
  seq.ple_prefetch.finish_prefill_pass(24);

  seq.ple_prefetch.prefetch_prompt(&m, 24, tokens.data() + 24, 48, tokens.data() + 16, 8);
  EXPECT(store->stats().batches == 2);  // `pass` kept [24, 48), `next` queued [48, 72)
  // The straddling pass's offer: `pass`'s prefix continued by `next`, both leases.
  const Offer straddle = seq.ple_prefetch.offer(&m, 24, tokens.data() + 24, 32, tokens.data() + 16, 8);
  EXPECT(straddle.cover == PlePrefetcher::Cover::kFull && straddle.covered == 32);
  EXPECT(straddle.host_lease_bytes == seq.ple_prefetch.host_lease_bytes());
  seq.ple_prefetch.begin_prefill(&m, 24, tokens.data() + 24, 32, tokens.data() + 16, 8);
  EXPECT(store->stats().batches == 2);  // straddling [24, 56) reuses `pass` + `next` with zero extra batch!
  verify_materialize(24, 32, tokens.data() + 24, tokens.data() + 16, 8);
  seq.ple_prefetch.finish_prefill_pass(56);  // promotes `next` [48, 72) -> `pass`

  seq.ple_prefetch.prefetch_prompt(&m, 56, tokens.data() + 56, 16, tokens.data() + 48, 8);
  seq.ple_prefetch.begin_prefill(&m, 56, tokens.data() + 56, 16, tokens.data() + 48, 8);
  EXPECT(store->stats().batches == 2);  // Pass 3 [56, 72) served from promoted `next`, still 2 batches total!
  verify_materialize(56, 16, tokens.data() + 56, tokens.data() + 48, 8);
  seq.ple_prefetch.end_prefill();

  // Case C: History mismatch inside ngram-1 window invalidates retained tail and re-hashes with mutated history.
  store->reset_stats();
  seq.ple_prefetch.prefetch_prompt(&m, 0, tokens.data(), 64, nullptr, 0);
  EXPECT(store->stats().batches == 1);
  seq.ple_prefetch.finish_prefill_pass(32);
  std::vector<int32_t> bad_prev(tokens.begin() + 24, tokens.begin() + 32);
  bad_prev.back() += 1;  // flip pos 31, inside ngram-1 history of pos 32!
  seq.ple_prefetch.begin_prefill(&m, 32, tokens.data() + 32, 32, bad_prev.data(), int32_t(bad_prev.size()));
  EXPECT(store->stats().batches == 2);  // must miss and re-issue!
  verify_materialize(32, 32, tokens.data() + 32, bad_prev.data(), int32_t(bad_prev.size()));
  seq.ple_prefetch.end_prefill();

  // Case D: Single pass wider than early prefetch keeps `pass` prefix alive (zero cancelled batches) and queues only
  // the uncovered tail into `next`.
  store->reset_stats();
  const uint64_t cancelled_before = flyx::backends::PackedRows::cancelled_batches_for_test();
  seq.ple_prefetch.prefetch_prompt(&m, 0, tokens.data(), 32, nullptr, 0);
  EXPECT(store->stats().batches == 1);
  const int subs_d[5] = {0, 16, 32, 48, 64};
  seq.ple_prefetch.begin_prefill(&m, 0, tokens.data(), 64, nullptr, 0, subs_d, 4);
  EXPECT(store->stats().batches == 2);  // [0, 32) kept in `pass`, [32, 64) issued into `next`
  EXPECT(flyx::backends::PackedRows::cancelled_batches_for_test() == cancelled_before);
  verify_materialize(0, 16, tokens.data(), nullptr, 0);
  verify_materialize(16, 16, tokens.data() + 16, tokens.data(), 16);
  verify_materialize(32, 16, tokens.data() + 32, tokens.data() + 24, 8);
  verify_materialize(48, 16, tokens.data() + 48, tokens.data() + 40, 8);
  seq.ple_prefetch.end_prefill();

  // Case W: a lookahead wider than `pass` + `next` (the unified loop's, a fixed window sliding over passes narrower
  // than it) keeps `next` where it already holds the tail's first rows and the two hold more rows than the widest pass
  // so far: nothing cancelled, no row read twice.  Once `next` is promoted, the rows past it are queued.
  store->reset_stats();
  const uint64_t cancelled_w = flyx::backends::PackedRows::cancelled_batches_for_test();
  seq.ple_prefetch.prefetch_prompt(&m, 0, tokens.data(), 32, nullptr, 0);
  seq.ple_prefetch.begin_prefill(&m, 0, tokens.data(), 8, nullptr, 0);
  verify_materialize(0, 8, tokens.data(), nullptr, 0);
  seq.ple_prefetch.finish_prefill_pass(8);
  seq.ple_prefetch.prefetch_prompt(&m, 8, tokens.data() + 8, 32, tokens.data(), 8);
  EXPECT(store->stats().batches == 2);  // `next` [32, 40)
  seq.ple_prefetch.begin_prefill(&m, 8, tokens.data() + 8, 8, tokens.data(), 8);
  verify_materialize(8, 8, tokens.data() + 8, tokens.data(), 8);
  seq.ple_prefetch.finish_prefill_pass(16);
  seq.ple_prefetch.prefetch_prompt(&m, 16, tokens.data() + 16, 32, tokens.data() + 8, 8);
  EXPECT(store->stats().batches == 2);  // [16, 48): `next` [32, 40) kept, [40, 48) not yet queued
  EXPECT(flyx::backends::PackedRows::cancelled_batches_for_test() == cancelled_w);
  seq.ple_prefetch.begin_prefill(&m, 16, tokens.data() + 16, 16, tokens.data() + 8, 8);
  verify_materialize(16, 16, tokens.data() + 16, tokens.data() + 8, 8);
  seq.ple_prefetch.finish_prefill_pass(32);  // promotes `next` [32, 40)
  seq.ple_prefetch.prefetch_prompt(&m, 32, tokens.data() + 32, 32, tokens.data() + 24, 8);
  EXPECT(store->stats().batches == 3);  // [40, 64) into `next`
  seq.ple_prefetch.begin_prefill(&m, 32, tokens.data() + 32, 16, tokens.data() + 24, 8);
  EXPECT(store->stats().batches == 3);  // [32, 48) across the promoted `pass` and the new `next`
  verify_materialize(32, 16, tokens.data() + 32, tokens.data() + 24, 8);
  EXPECT(flyx::backends::PackedRows::cancelled_batches_for_test() == cancelled_w);
  seq.ple_prefetch.end_prefill();

  // Where the two hold no more rows than the widest pass, `next` takes the window's whole tail (its first rows read
  // again): the pass that reaches past `pass` finds its rows read ahead, whether it ends where the narrow `next` ended
  // ([24, 36)) or runs past it ([24, 38)), and `next` is promoted after it, so the pass after that finds its rows read
  // ahead too.
  for (const int32_t cross : {12, 14}) {
    store->reset_stats();
    seq.ple_prefetch.reset_stats();
    seq.ple_prefetch.prefetch_prompt(&m, 0, tokens.data(), 32, nullptr, 0);
    seq.ple_prefetch.begin_prefill(&m, 0, tokens.data(), 4, nullptr, 0);
    verify_materialize(0, 4, tokens.data(), nullptr, 0);
    seq.ple_prefetch.finish_prefill_pass(4);
    seq.ple_prefetch.prefetch_prompt(&m, 4, tokens.data() + 4, 32, tokens.data(), 4);
    EXPECT(store->stats().batches == 2);  // `next` [32, 36)
    seq.ple_prefetch.begin_prefill(&m, 4, tokens.data() + 4, 14, tokens.data(), 4);  // the widest pass: 14 rows
    verify_materialize(4, 14, tokens.data() + 4, tokens.data(), 4);
    seq.ple_prefetch.finish_prefill_pass(18);
    seq.ple_prefetch.prefetch_prompt(&m, 18, tokens.data() + 18, 32, tokens.data() + 10, 8);
    EXPECT(store->stats().batches == 2);  // 14 + 4 rows from 18, more than 14: `next` [32, 36) kept
    seq.ple_prefetch.begin_prefill(&m, 18, tokens.data() + 18, 6, tokens.data() + 10, 8);
    verify_materialize(18, 6, tokens.data() + 18, tokens.data() + 10, 8);
    seq.ple_prefetch.finish_prefill_pass(24);
    seq.ple_prefetch.prefetch_prompt(&m, 24, tokens.data() + 24, 32, tokens.data() + 16, 8);
    EXPECT(store->stats().batches == 3);  // 8 + 4 rows from 24, no more than 14: `next` [32, 56)
    const Offer crossing = seq.ple_prefetch.begin_prefill(&m, 24, tokens.data() + 24, cross, tokens.data() + 16, 8);
    EXPECT(crossing.cover == PlePrefetcher::Cover::kFull && store->stats().batches == 3);
    verify_materialize(24, cross, tokens.data() + 24, tokens.data() + 16, 8);
    const int32_t after = 24 + cross;
    seq.ple_prefetch.finish_prefill_pass(after);  // promotes `next` [32, 56)
    EXPECT(seq.ple_prefetch.offer(&m, after, tokens.data() + after, 12, tokens.data() + after - 8, 8).cover ==
           PlePrefetcher::Cover::kFull);
    seq.ple_prefetch.prefetch_prompt(&m, after, tokens.data() + after, 32, tokens.data() + after - 8, 8);
    EXPECT(store->stats().batches == 4);  // [56, after + 32) into `next`
    seq.ple_prefetch.begin_prefill(&m, after, tokens.data() + after, 12, tokens.data() + after - 8, 8);
    EXPECT(store->stats().batches == 4);
    verify_materialize(after, 12, tokens.data() + after, tokens.data() + after - 8, 8);
    EXPECT(seq.ple_prefetch.stats().early_full_hits == 5 && seq.ple_prefetch.stats().early_tail_issues == 0 &&
           seq.ple_prefetch.stats().misses == 0);
    seq.ple_prefetch.end_prefill();
  }

  // Case P: the backend's entry (prefetch_inputs, ABI 131) with FLYX_PREFETCH_PLE beside EMBED and VISION (which have
  // nothing to read here) reads ahead the rows a pass then takes whole.  Tokens past the vocabulary and negative ones
  // (a prompt's image placeholders, whatever their ids) hash to rows of the table, as on the device.  A request for a
  // session of another model, or for none, reads nothing.
  {
    const flyx_backend_api* api = flyx_backend_get_api();
    std::vector<int32_t> odd(tokens.begin(), tokens.begin() + 32);
    odd[3] = INT32_MAX;
    odd[4] = -7;
    odd[5] = INT32_MIN;
    odd[9] = 151655;
    store->reset_stats();
    flyx_prefetch_req req{};
    req.flags = FLYX_PREFETCH_PLE | FLYX_PREFETCH_EMBED | FLYX_PREFETCH_VISION;
    req.seq = &seq;
    req.tokens = odd.data();
    req.n = 32;
    api->prefetch_inputs(&m, nullptr);
    flyx_bmodel other;
    api->prefetch_inputs(&other, &req);
    flyx_prefetch_req no_seq = req;
    no_seq.seq = nullptr;
    api->prefetch_inputs(&m, &no_seq);
    EXPECT(store->stats().batches == 0);
    api->prefetch_inputs(&m, &req);
    EXPECT(store->stats().batches == 1);
    const PlePrefetcher::Offer early = seq.ple_prefetch.offer(&m, 0, odd.data(), 32, nullptr, 0);
    EXPECT(early.kind == flyx::interfaces::PrefetchKind::kPleTable && early.cover == PlePrefetcher::Cover::kFull);
    const PlePrefetcher::Offer took = seq.ple_prefetch.begin_prefill(&m, 0, odd.data(), 32, nullptr, 0);
    EXPECT(took.cover == PlePrefetcher::Cover::kFull && flyx::interfaces::same_read(took, early));
    EXPECT(store->stats().batches == 1);  // the pass read nothing more
    verify_materialize(0, 32, odd.data(), nullptr, 0);
    seq.ple_prefetch.end_prefill();
  }

  // Case E:a read-ahead batch whose read failed fails its pass and is dropped at once: the next request with
  // the same tokens reads its rows anew and gets them exact, never the failed batch's.
  {
    std::vector<int32_t> fresh(32);
    for (int i = 0; i < 32; ++i) fresh[size_t(i)] = 1000 + (i * 37 + 11) % 911;
    seq.ple_prefetch.reset_stats();
    mf.fail.store(true);
    seq.ple_prefetch.prefetch_prompt(&m, 0, fresh.data(), 32, nullptr, 0);
    seq.ple_prefetch.begin_prefill(&m, 0, fresh.data(), 32, nullptr, 0);
    {
      float* dev_out = nullptr;
      const size_t floats = size_t(32) * size_t(kHeads) * size_t(kRowWidth);
      CK(cudaMalloc(&dev_out, floats * sizeof(float)));
      seq.position = 0;
      Pass ps{};
      ps.s = &seq;
      ps.rows = 32;
      ps.v.L.st = seq.st;
      ps.v.b.ple_embed = dev_out;
      seq.ple_prefetch.materialize(ps, std::get<PleBlock>(m.blocks[0]));
      CK(cudaStreamSynchronize(seq.st));
      CK(cudaFree(dev_out));
    }
    EXPECT(seq.ple_failed.load(std::memory_order_acquire));
    EXPECT(seq.ple_prefetch.stats().dropped_failed == 1);
    mf.fail.store(false);
    seq.ple_failed.store(false, std::memory_order_release);
    // No end_prefill: a caller that only finishes the pass must not hand the failed rows to the next request.
    seq.ple_prefetch.finish_prefill_pass(0);
    const uint64_t batches_before = store->stats().batches;
    seq.ple_prefetch.prefetch_prompt(&m, 0, fresh.data(), 32, nullptr, 0);
    EXPECT(store->stats().batches == batches_before + 1);
    seq.ple_prefetch.begin_prefill(&m, 0, fresh.data(), 32, nullptr, 0);
    verify_materialize(0, 32, fresh.data(), nullptr, 0);
    seq.ple_prefetch.end_prefill();
  }

  // Case F: a short request inserted while a long prompt's read-ahead is still reading (a slow disk) drops it
  // (waiting for its reads in flight) and is served exact; so is an explicit cancel (end_prefill) mid-read; the long
  // prompt afterwards reads its rows anew and gets them exact, pass by pass.
  {
    std::vector<int32_t> other(16);
    for (int i = 0; i < 16; ++i) other[size_t(i)] = 3000 + (i * 53 + 7) % 701;
    seq.ple_prefetch.reset_stats();
    mf.delay_us.store(500);
    seq.ple_prefetch.prefetch_prompt(&m, 0, tokens.data(), 64, nullptr, 0);
    mf.delay_us.store(0);
    seq.ple_prefetch.prefetch_prompt(&m, 0, other.data(), 16, nullptr, 0);  // replaces the long read-ahead
    seq.ple_prefetch.begin_prefill(&m, 0, other.data(), 16, nullptr, 0);
    EXPECT(seq.ple_prefetch.stats().early_full_hits == 1);
    verify_materialize(0, 16, other.data(), nullptr, 0);
    seq.ple_prefetch.end_prefill();

    mf.delay_us.store(500);
    seq.ple_prefetch.prefetch_prompt(&m, 0, tokens.data(), 64, nullptr, 0);
    seq.ple_prefetch.end_prefill();  // cancelled mid-read: waits for its reads, hands nothing on
    mf.delay_us.store(0);

    const uint64_t batches_before = store->stats().batches;
    seq.ple_prefetch.prefetch_prompt(&m, 0, tokens.data(), 64, nullptr, 0);
    EXPECT(store->stats().batches == batches_before + 1);
    seq.ple_prefetch.begin_prefill(&m, 0, tokens.data(), 32, nullptr, 0);
    verify_materialize(0, 32, tokens.data(), nullptr, 0);
    seq.ple_prefetch.finish_prefill_pass(32);
    seq.ple_prefetch.begin_prefill(&m, 32, tokens.data() + 32, 32, tokens.data() + 24, 8);
    EXPECT(store->stats().batches == batches_before + 1);  // the second pass reads nothing more
    verify_materialize(32, 32, tokens.data() + 32, tokens.data() + 24, 8);
    seq.ple_prefetch.end_prefill();
    EXPECT(seq.ple_prefetch.stats().early_full_hits == 3);
    EXPECT(seq.ple_prefetch.stats().dropped_failed == 0);
    EXPECT(seq.ple_prefetch.stats().consumer_waits >= 2);  // one slice each: the short prompt's, the long one's
  }

  seq.ple_prefetch.release();
  CK(cudaStreamDestroy(seq.st));
  seq.st = nullptr;
}

void test_prefill_warm_trim_target_wddm_pressure() {
  constexpr size_t kMiB = size_t(1) << 20;
  constexpr size_t kGran = 2 * kMiB;
  const size_t created = 13400 * kMiB;
  const size_t target = 12600 * kMiB;  // 800 MiB excess above prefill's peak_dev_bytes
  const size_t lent = 11000 * kMiB;
  const size_t free_idle = created - lent;  // 2400 MiB idle in pool
  const size_t min_idle = target - lent;    // 1600 MiB needed for prefill's own peak

  // Healthy VRAM (>= WDDM floor): keep all warm granules, zero trim churn.
  EXPECT(prefill_warm_trim_target(created, lent, free_idle, target, kGran, 900 * kMiB, 768 * kMiB) == free_idle);
  EXPECT(prefill_warm_trim_target(created, lent, free_idle, target, kGran, 768 * kMiB, 768 * kMiB) == free_idle);

  // Live free VRAM below WDDM floor by 565 MiB -> trim 566 MiB (rounded to 2 MiB granule), keeping remaining warm.
  EXPECT(prefill_warm_trim_target(created, lent, free_idle, target, kGran, 203 * kMiB, 768 * kMiB) ==
         free_idle - 566 * kMiB);

  // Deficit larger than excess (e.g. DXGI overcommit floor=1200 MiB, free=100 MiB) -> clamp at min_idle.
  EXPECT(prefill_warm_trim_target(created, lent, free_idle, target, kGran, 100 * kMiB, 1200 * kMiB) == min_idle);

  // No excess above target (created <= target) -> never trims.
  EXPECT(prefill_warm_trim_target(target, lent, min_idle, target, kGran, 100 * kMiB, 768 * kMiB) == min_idle);

  // Guard against underflow when deficit exceeds free_idle.
  EXPECT(prefill_warm_trim_target(created, lent, 100 * kMiB, lent, kGran, 0, 768 * kMiB) == 0);
}

// Phase R2: verify ObjectTable O(1) owner/key/backed-VA indexes, O(log N) find_device_address parity against
// linear scan (pool-resident + fixed-VA + grow_device_va), zero-allocation resolve_arena_span (single, multi-span
// out-of-order, gap, conflicting linear bases), collapsed HostTier state, and sparse release_host_granule_range
// (pinned + pageable with working-set lock/unlock).
void test_r2_object_table_indexes_arena_resolve_and_sparse_host_release() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  PageablePool pageable_pool(g);
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false, &pageable_pool);

  EXPECT(!table.has_backed_va_object(ObjectClass::kv_draft, FLYX_RES_OWNER_VISIT));
  EXPECT(table.find_by_key(0) == -1);
  EXPECT(table.find_by_key(777) == -1);
  EXPECT(table.find_by_owner(ObjectClass::kv_exact, FLYX_RES_OWNER_VISIT, 0, 0) == -1);

  ObjectDesc dk;
  dk.name = "kv_k_v0";
  dk.kind = ObjectClass::kv_exact;
  dk.owner_kind = FLYX_RES_OWNER_VISIT;
  dk.owner_index = 0;
  dk.part = 0;
  dk.key = 90001;
  dk.va_bytes = 6 * g;
  dk.logical_bytes = 6 * g;
  dk.persistent = true;
  dk.planned_host_tier = HostTier::pageable;
  const int tid_k = table.add_object(dk);

  // Session clone sharing (kind, owner_kind, owner_index, part) with a higher tid must NOT displace template tid.
  ObjectDesc dk_clone = dk;
  dk_clone.name = "kv_k_v0_s1";
  dk_clone.key = 90002;
  const int tid_k_clone = table.add_object(dk_clone);
  EXPECT(table.find_by_owner(ObjectClass::kv_exact, FLYX_RES_OWNER_VISIT, 0, 0) == tid_k);
  EXPECT(table.find_by_key(90001) == tid_k);
  EXPECT(table.find_by_key(90002) == tid_k_clone);
  table.set_key(tid_k_clone, 90003);
  EXPECT(table.find_by_key(90002) == -1 && table.find_by_key(90003) == tid_k_clone);
  table.set_key(tid_k_clone, 0);
  EXPECT(table.find_by_key(90003) == -1);

  // kv_draft backed VA tracking (starts 0 VA, becomes backed after grow_device_va).
  ObjectDesc dd;
  dd.name = "kv_draft_v0";
  dd.kind = ObjectClass::kv_draft;
  dd.owner_kind = FLYX_RES_OWNER_VISIT;
  dd.owner_index = 0;
  dd.part = 0;
  dd.key = 90004;
  dd.va_bytes = 0;
  dd.logical_bytes = 0;
  const int tid_draft = table.add_object(dd);
  EXPECT(!table.has_backed_va_object(ObjectClass::kv_draft, FLYX_RES_OWNER_VISIT));
  table.grow_device_va(tid_draft, 2 * g);
  EXPECT(table.has_backed_va_object(ObjectClass::kv_draft, FLYX_RES_OWNER_VISIT));

  // Verify find_device_address matches linear scan for fixed VA, pool-resident, and unmapped/non-resident arena.
  table.arena().ensure(4 * g);
  ObjectDesc dw;
  dw.name = "pool_weight";
  dw.kind = ObjectClass::dense_weights;
  dw.owner_kind = FLYX_RES_OWNER_LAYER;
  dw.owner_index = 0;
  dw.part = 0;
  dw.key = 90005;
  dw.va_bytes = 3 * g;
  dw.logical_bytes = 3 * g;
  const int tid_w = table.add_object(dw);
  table.bind_resident_pool_range(tid_w, g, 2 * g);

  size_t off = 0;
  bool in_pool = false;
  EXPECT(table.find_device_address(table.arena().ptr() + g + 1234, &off, &in_pool) == tid_w);
  EXPECT(in_pool && off == 1234);
  EXPECT(table.find_device_address(table.get(tid_draft).fixed_device_ptr() + 512, &off, &in_pool) == tid_draft);
  EXPECT(!in_pool && off == 512);
  EXPECT(table.find_device_address(table.arena().ptr() + 64, &off, &in_pool) == -1);
  table.unbind_resident_pool_range(tid_w);

  // Zero-allocation resolve_arena_span: out-of-order multi-binding linear chain, gap, conflicting linear bases.
  table.bind_arena_range(tid_w, g, g, 2 * g);   // logical [g, 2g) -> arena [2g, 3g), linear_base = arena + g
  table.bind_arena_range(tid_w, 0, g, g);       // logical [0, g)  -> arena [g, 2g),  linear_base = arena + g
  EXPECT(table.device_range_resident_or_bound(tid_w, 0, 2 * g));
  EXPECT(table.current_device_ptr(tid_w, 0, 2 * g) == table.arena().ptr() + g);
  EXPECT(table.current_device_ptr(tid_w, g / 2, g) == table.arena().ptr() + g + g / 2);
  EXPECT(!table.device_range_resident_or_bound(tid_w, 0, 3 * g));  // gap at [2g, 3g)
  // Bind [2g, 3g) at a non-contiguous arena offset 0 (linear_base = arena - 2g != arena + g): must reject span!
  table.bind_arena_range(tid_w, 2 * g, g, 0);
  EXPECT(!table.device_range_resident_or_bound(tid_w, 0, 3 * g));
  EXPECT(table.device_range_resident_or_bound(tid_w, 2 * g, g));
  EXPECT(table.current_device_ptr(tid_w, 2 * g, g) == table.arena().ptr());
  table.clear_all_arena_bindings();

  // Collapsed HostTier state + sparse release_host_granule_range (pageable + working set lock/unlock, then pinned).
  const auto& rk = table.get(tid_k);
  EXPECT(rk.host_tier == HostTier::none && rk.planned_host_tier == HostTier::pageable && rk.is_host_pageable());
  table.ensure_host_backing_range(tid_k, 0, 4 * g);  // selects effective_host_tier() == pageable
  EXPECT(rk.host_tier == HostTier::pageable && rk.pageable.backed_bytes() == 4 * g && !rk.is_host_gpu_accessible());
  std::memset(rk.host_ptr(), 0x33, g);
  std::memset(rk.host_ptr() + 3 * g, 0x77, g);
  table.add_host_valid_range(tid_k, 0, 4 * g);
  (void)table.lock_pageable_working_set(4 * g);
  table.release_host_granule_range(tid_k, g, 2 * g);  // decommit middle [g, 3g), unlocking WS, keeping [0, g) & [3g, 4g)
  EXPECT(rk.pageable.backed_bytes() == 2 * g && rk.host_tier == HostTier::pageable);
  EXPECT(rk.host_range_backed(0, g) && !rk.host_range_backed(g, 2 * g) && rk.host_range_backed(3 * g, g));
  EXPECT(rk.host_ptr()[0] == 0x33 && rk.host_ptr()[3 * g] == 0x77);
  table.release_host_backing(tid_k);
  EXPECT(rk.host_tier == HostTier::none && rk.pageable.backed_bytes() == 0);

  table.set_planned_host_tier(tid_k, HostTier::pinned);
  EXPECT(!rk.is_host_pageable());
  table.ensure_host_backing_range(tid_k, 0, 3 * g);
  EXPECT(rk.host_tier == HostTier::pinned && rk.pinned.backed_bytes() == 3 * g && rk.is_host_gpu_accessible());
  table.release_host_granule_range(tid_k, g, g);
  EXPECT(rk.pinned.backed_bytes() == 2 * g && rk.host_range_backed(0, g) && !rk.host_range_backed(g, g) &&
         rk.host_range_backed(2 * g, g));
  table.release_host_backing(tid_k);
  EXPECT(rk.host_tier == HostTier::none && rk.pinned.backed_bytes() == 0 && host_pool.lent_bytes() == 0);
  table.release_all_device();
}

// weight_changes() moves with every change to a weight object and with nothing else; the mapped total and the list of
// other objects follow each call.
void test_object_table_weight_changes_and_totals() {
  PagePool dev_pool(/*host=*/false);
  PagePool host_pool(/*host=*/true);
  const size_t g = dev_pool.granule();
  PageablePool pageable_pool(g);
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false, &pageable_pool);
  auto add = [&](int id, ObjectClass kind, size_t bytes) {
    ObjectDesc d;
    d.id = id;
    d.name = "object_" + std::to_string(id);
    d.kind = kind;
    d.key = 91000u + uint64_t(id);
    d.owner_index = id;
    d.va_bytes = bytes;
    d.logical_bytes = bytes;
    return table.add_object(d);
  };
  uint64_t seen = table.weight_changes();
  auto changed = [&] {
    const uint64_t before = std::exchange(seen, table.weight_changes());
    return seen != before;
  };

  const int kv = add(5, ObjectClass::kv_exact, 4 * g);
  EXPECT(!changed());
  const int fixed_w = add(3, ObjectClass::dense_weights, 2 * g);
  const int pool_w = add(4, ObjectClass::expert_group, 2 * g);
  EXPECT(changed());
  const int draft = add(1, ObjectClass::kv_draft, 2 * g);
  EXPECT(table.non_weight_objects() == (std::vector<int>{draft, kv}));  // id order, whatever the order they came in
  EXPECT(!changed());

  // The mapped total: whole mappings, ranges, the arena, and a release of each.
  table.arena().ensure(4 * g);
  table.map_device(kv, 3 * g);
  table.acquire_device_range(draft, 0, g);
  table.acquire_device_range(draft, 0, g);  // a second hold of the same granule maps nothing
  EXPECT(table.total_mapped_device_bytes() == 8 * g);
  EXPECT(!changed());
  table.acquire_device_range(fixed_w, 0, 2 * g);
  EXPECT(changed() && table.total_mapped_device_bytes() == 10 * g);
  table.release_device_range(draft, 0, g);
  EXPECT(table.total_mapped_device_bytes() == 10 * g);
  table.release_device_range(draft, 0, g);
  table.map_device(kv, g);
  EXPECT(table.total_mapped_device_bytes() == 7 * g);
  EXPECT(!changed());
  bool threw = false;
  try {
    table.map_device(kv, 5 * g);  // more than its address range
  } catch (const std::exception&) {
    threw = true;
  }
  EXPECT(threw && table.total_mapped_device_bytes() == 7 * g);
  table.release_device_range(fixed_w, 0, 2 * g);
  EXPECT(changed() && table.total_mapped_device_bytes() == 5 * g);

  // A weight's slot, host copy, tier and flags count; stating what already holds does not.
  table.bind_resident_pool_range(pool_w, g, 2 * g);
  EXPECT(changed());
  table.ensure_host_backing(pool_w, 2 * g, HostTier::pinned);
  table.add_host_valid_range(pool_w, 0, 2 * g);
  EXPECT(changed());
  table.set_planned_host_tier(pool_w, HostTier::pinned);
  table.set_release_host_on_move(pool_w, true);
  EXPECT(changed());
  table.set_planned_host_tier(pool_w, HostTier::pinned);
  table.set_release_host_on_move(pool_w, true);
  table.set_logical_bytes(pool_w, 2 * g);
  table.set_compute_target(pool_w, table.get(pool_w).compute_target);
  table.set_key(pool_w, table.get(pool_w).key);
  EXPECT(!changed());
  table.release_host_backing(pool_w);
  EXPECT(changed());

  // The streaming arena's bindings: a K/V piece's do not count, a weight's do, and clearing with none bound does not.
  table.bind_arena_range(draft, 0, g, 0);
  table.clear_all_arena_bindings();
  table.clear_all_arena_bindings();
  EXPECT(!changed() && table.arena().live_bytes() == 0);
  table.bind_arena_range(fixed_w, 0, g, 0);
  EXPECT(changed());
  table.clear_all_arena_bindings();
  EXPECT(changed() && table.get(pool_w).is_pool_resident());
  table.unbind_resident_pool_range(pool_w);
  EXPECT(changed());
  table.unbind_resident_pool_range(pool_w);
  EXPECT(!changed());

  // A K/V object at rest (a session's end): its granules leave the total, and its next mapping takes them back.
  const size_t mapped = table.total_mapped_device_bytes();
  table.rest_device(kv);
  EXPECT(!changed() && table.total_mapped_device_bytes() == mapped - g);
  table.map_device(kv, g);
  EXPECT(!changed() && table.total_mapped_device_bytes() == mapped);
  table.release_all_device();
  EXPECT(table.total_mapped_device_bytes() == 0);
}

// Jobs of every size through the ring's slots: nothing, a few bytes, several side by side on the device or in host
// memory, more than all slots hold.  Each one's bytes arrive, its event and its calls come once and in order; an error
// reaches on_error and drain(), and the ring goes on with the next batch.
void test_d2h_ring_packs_jobs_in_order() {
  using namespace flyx::cuda::paged;
  constexpr size_t kPage = 4096;
  const size_t sizes[] = {kPage,   3 * kPage, 0,        77,    D2hRing::kSlotBytes - 5 * kPage, 2 * kPage,
                          D2hRing::kSlotBytes, 0, (D2hRing::kSlots + 1) * D2hRing::kSlotBytes + 13, kPage};
  constexpr size_t kJobs = std::size(sizes);
  size_t total = 0;
  for (size_t n : sizes) total += n + kPage;
  uint8_t* dev = nullptr;
  CK(cudaMalloc(&dev, total));
  std::vector<uint8_t> src(total), dst(total);
  for (size_t i = 0; i < total; ++i) src[i] = uint8_t((i * 2654435761u) >> 13);
  CK(cudaMemcpy(dev, src.data(), total, cudaMemcpyHostToDevice));
  {
    CudaStream stream;
    stream.create();
    HostTransferEngine engine;
    D2hRing& ring = engine.d2h_ring();
    for (const bool apart : {false, true}) {  // side by side, or a page between them on the device
      std::fill(dst.begin(), dst.end(), uint8_t(0));
      std::vector<CudaEvent> read(kJobs);
      std::vector<size_t> recorded, done, from(kJobs), to(kJobs);
      std::vector<D2hRing::Job> jobs(kJobs);
      for (size_t i = 0, in = 0, out = 0; i < kJobs; ++i) {
        from[i] = in, to[i] = out;
        jobs[i].src = dev + in;
        jobs[i].dst = dst.data() + out;
        jobs[i].bytes = sizes[i];
        if (i % 2) {
          read[i].create();
          jobs[i].read = read[i];
          jobs[i].on_recorded = [&recorded, i] { recorded.push_back(i); };
        }
        jobs[i].on_done = [&done, i] { done.push_back(i); };
        in += sizes[i] + (apart ? kPage : 0);
        out += sizes[i] + (apart && i % 3 == 0 ? 1 : 0);
      }
      ring.submit(0, stream, std::move(jobs));
      ring.drain();
      EXPECT(ring.bytes() == size_t(D2hRing::kSlots) * D2hRing::kSlotBytes);
      EXPECT(recorded.size() == kJobs / 2 && done.size() == kJobs);
      EXPECT(std::is_sorted(recorded.begin(), recorded.end()) && std::is_sorted(done.begin(), done.end()));
      for (size_t i = 0; i < kJobs; ++i) {
        EXPECT(std::memcmp(dst.data() + to[i], src.data() + from[i], sizes[i]) == 0);
        if (i % 2) EXPECT(cudaEventQuery(read[i]) == cudaSuccess);
      }
    }
    // A job that fails: those after it are dropped, on_error has heard of it once drain() ends, the next batch goes.
    std::atomic<int> told{0};
    int after = 0;
    std::vector<D2hRing::Job> failing(2);
    for (D2hRing::Job& job : failing) job = {dev, dst.data(), kPage, nullptr, {}, [&] { ++after; }};
    failing[0].on_done = [] { throw std::runtime_error("refused here"); };
    ring.submit(0, stream, std::move(failing), [&](std::exception_ptr) {
      std::this_thread::sleep_for(std::chrono::milliseconds(50));  // a drain() that does not wait for this ends first
      ++told;
    });
    bool thrown = false;
    try {
      ring.drain();
    } catch (const std::runtime_error&) {
      thrown = true;
    }
    EXPECT(thrown && told == 1 && after == 0);
    std::fill(dst.begin(), dst.end(), uint8_t(0));
    std::vector<D2hRing::Job> next(1);
    next[0] = {dev, dst.data(), 2 * kPage, nullptr, {}, [&] { ++after; }};
    ring.submit(0, stream, std::move(next));
    ring.drain();
    EXPECT(told == 1 && after == 1);
    EXPECT(std::memcmp(dst.data(), src.data(), 2 * kPage) == 0);
    ring.release();
    EXPECT(ring.bytes() == 0 && engine.transient_pinned_bytes() == 0);
  }
  CK(cudaFree(dev));
}

// Evictions beside a pass: a copy makes its object's host copy valid once it arrived; one that fails is reported once
// and leaves the object without a host copy, and the next switch's evictions run as ever.
void test_evictions_mark_only_what_arrived() {
  PagePool dev_pool(/*host=*/false), host_pool(/*host=*/true);
  ObjectTable table(dev_pool, host_pool, /*register_audit=*/false);
  const size_t g = dev_pool.granule();
  table.arena().reserve(4 * g);
  table.arena().ensure(2 * g);
  CudaStream compute;
  compute.create();
  CK(cudaMemsetAsync(table.arena().ptr(), 0x11, g, compute));
  CK(cudaMemsetAsync(table.arena().ptr() + g, 0x22, g, compute));
  CK(cudaStreamSynchronize(compute));

  const auto add = [&](HostTier tier) {
    ObjectDesc d;
    d.kind = ObjectClass::dense_weights;
    d.va_bytes = d.logical_bytes = g;
    d.planned_host_tier = tier;
    const int id = table.add_object(d);
    table.ensure_host_backing(id, g, tier);
    return id;
  };
  const int pinned = add(HostTier::pinned), pageable = add(HostTier::pageable);
  const auto whole = [&](int id, int value) {
    const uint8_t* const host = table.get(id).host_ptr();
    return table.get(id).host_range_valid(0, g) && host[0] == value && host[g - 1] == value;
  };
  HostTransferEngine engine;
  {
    TransferLanes lanes;
    Evictions evictions(table, engine, lanes);
    // No memory is mapped at the pageable one's source: its copy is refused.
    evictions.start(build_evict_segments(
        {{pinned, 0, g, 0, EvictTier::pinned}, {pageable, 3 * g, g, 1, EvictTier::pageable}}));
    EXPECT(evictions.leaving(pinned) && evictions.leaving(pageable));
    bool refused = false;
    try {
      evictions.drain();
    } catch (const std::exception&) {
      refused = true;
    }
    EXPECT(refused && !evictions.any());
    evictions.drain();
    EXPECT(!table.get(pageable).host_range_valid(0, g));

    evictions.start(build_evict_segments(
        {{pinned, 0, g, 0, EvictTier::pinned}, {pageable, g, g, 1, EvictTier::pageable}}));
    evictions.before_write(compute, 0, 2 * g);  // after both are read
    CK(cudaMemsetAsync(table.arena().ptr(), 0x33, 2 * g, compute));
    evictions.before_cpu_read(pageable);
    EXPECT(!evictions.leaving(pageable) && whole(pageable, 0x22));
    evictions.drain();
    EXPECT(!evictions.any() && whole(pinned, 0x11));
    CK(cudaStreamSynchronize(compute));
    engine.d2h_ring().release();
  }
  (void)cudaGetLastError();
}

// Destroying PagedRuntime while the pageable D2H eviction ring is warm (holding non-owning lanes_.stream(kD2H))
// must tear down the ring before ~TransferLanes() destroys the CUDA streams; otherwise ~HostTransferEngine()
// calls cudaStreamSynchronize on a freed CUstream handle (SIGSEGV on Linux libcuda).
void test_paged_runtime_destructor_releases_warm_d2h_ring() {
  using namespace flyx::cuda::paged;
  const size_t bytes = size_t(4) << 20;
  uint8_t* dev_src = nullptr;
  CK(cudaMalloc(&dev_src, bytes));
  std::vector<uint8_t> src_host(bytes);
  for (size_t i = 0; i < bytes; ++i) src_host[i] = uint8_t((i * 37u + 11u) & 0xFFu);
  CK(cudaMemcpy(dev_src, src_host.data(), bytes, cudaMemcpyHostToDevice));
  std::vector<uint8_t> dst_host(bytes, 0u);
  {
    PagedRuntime rt(0);
    D2hRing::Job job;
    job.src = dev_src;
    job.dst = dst_host.data();
    job.bytes = bytes;
    std::vector<D2hRing::Job> jobs;
    jobs.push_back(std::move(job));
    D2hRing& ring = rt.transfer_engine().d2h_ring();
    ring.submit(0, rt.lanes().stream(FenceStream::kD2H), std::move(jobs));
    ring.drain();
    EXPECT(ring.bytes() > 0);
    EXPECT(std::memcmp(dst_host.data(), src_host.data(), bytes) == 0);
    // Intentionally leave the D2H ring warm across ~PagedRuntime().
  }
  EXPECT(cudaGetLastError() == cudaSuccess);
  CK(cudaFree(dev_src));
}

// Regression test for Issue #564:
// Prefill's rebind_step_kv_pointers() and restore_fixed_kv_pointers() overwrite live KvBuf/ShortConvBuf pointers and
// unbind SparseKvFetcher without bumping m->opened_epoch or resetting s->n_tree_kv.  When decode resumes and
// sync_paged_kv_pointers() runs, comparing only against the already-rewritten live fields would miss residency/tier
// transitions (resident -> host_read, kv_draft activation, pageable_staged <-> resident, ShortConv move) and launch a
// stale CUDA round graph holding an unmapped fixed_device_ptr().
void test_paged_kv_sync_tracks_decode_bindings_across_prefill_rebind() {
  using namespace flyx::interfaces;
  flyx_bmodel bm;
  bm.opened_epoch.store(1, std::memory_order_relaxed);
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
  const size_t draft_bytes = 512 * 1024;
  const size_t sconv_bytes = size_t(FLYX_ROUND_SLOTS) * 4 * 64 * sizeof(float);

  auto build_manifest = [&](bool include_draft) {
    ResourceManifest cur;
    auto add = [&](const char* name, ObjectKind kind, int part, uint64_t bytes) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = {OwnerKind::visit, 0};
      o.part = part;
      o.bytes = bytes;
      o.persistent = true;
      return cur.add_object(o);
    };
    const int lk = add("kv_k_v0", ObjectKind::kv_exact, 0, kv_obj_bytes);
    const int lv = add("kv_v_v0", ObjectKind::kv_exact, 1, kv_obj_bytes);
    const int ld = include_draft ? add("kv_d_v0", ObjectKind::kv_draft, 0, draft_bytes) : -1;
    const int lsc = add("sconv_v0", ObjectKind::recurrent_state, 0, sconv_bytes);
    cur.visits = 1;
    ResourceStep st;
    st.kind = StepKind::layer;
    st.visit = 0;
    st.physical_layer = 0;
    st.rows = 1;
    st.uses.push_back({lk, 0, kv_obj_bytes, Access::read_write, 0, 0, 0, 0});
    st.uses.push_back({lv, 0, kv_obj_bytes, Access::read_write, 0, 0, 0, 0});
    if (ld >= 0) st.uses.push_back({ld, 0, draft_bytes, Access::read_write, 0, 0, 0, 0});
    st.uses.push_back({lsc, 0, sconv_bytes, Access::read_write, 0, 0, 0, 0});
    cur.steps.push_back(st);
    return std::tuple{cur, lk, lv, ld, lsc};
  };

  // Reserve all 4 objects (including kv_draft) in ObjectTable at load.
  {
    auto [load_m, lk, lv, ld, lsc] = build_manifest(/*include_draft=*/true);
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(load_m);
    wp.keep[size_t(lk)] = flyx::plan::Keep::resident;
    wp.keep[size_t(lv)] = flyx::plan::Keep::resident;
    wp.keep[size_t(ld)] = flyx::plan::Keep::resident;
    wp.keep[size_t(lsc)] = flyx::plan::Keep::resident;
    const flyx::plan::WalkResult wr = flyx::plan::walk(load_m, wp);
    EXPECT(wr.valid);
    ManifestRequest req;
    req.phase = ManifestPhase::decode;
    req.rows = 1;
    req.pass_rows = 1;
    auto flat_load = flyx::plan::flatten_resource_plan(load_m, wr, req, 0, nullptr, &wp);
    place_flat(rt, flat_load);
  }

  auto publish_decode = [&](flyx::plan::Keep kv_keep, bool kv_pageable, flyx::plan::Keep draft_keep,
                            flyx::plan::Keep sconv_keep) {
    const bool include_draft = (draft_keep != flyx::plan::Keep::streamed);
    auto [cur, lk, lv, ld, lsc] = build_manifest(include_draft);
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(cur);
    wp.keep[size_t(lk)] = kv_keep;
    wp.keep[size_t(lv)] = kv_keep;
    if (ld >= 0) wp.keep[size_t(ld)] = draft_keep;
    wp.keep[size_t(lsc)] = sconv_keep;
    wp.host_tier.assign(cur.objects.size(), int8_t(FLYX_RES_HOST_UNSPECIFIED));
    wp.host_pageable.assign(cur.objects.size(), 0);
    if (kv_pageable) {
      wp.host_tier[size_t(lk)] = int8_t(FLYX_RES_HOST_PAGEABLE);
      wp.host_tier[size_t(lv)] = int8_t(FLYX_RES_HOST_PAGEABLE);
      wp.host_pageable[size_t(lk)] = 1;
      wp.host_pageable[size_t(lv)] = 1;
    }
    const flyx::plan::WalkResult wr = flyx::plan::walk(cur, wp);
    EXPECT(wr.valid);
    ManifestRequest req;
    req.phase = ManifestPhase::decode;
    req.rows = 1;
    req.pass_rows = 1;
    auto flat_dec = flyx::plan::flatten_resource_plan(cur, wr, req, 0, nullptr, &wp);
    rt.enter_decode(*flat_dec.c_pass());
  };

  // Phase 1a: kv_exact GPU resident, kv_draft inactive (omitted from decode plan), ShortConv GPU resident.
  publish_decode(flyx::plan::Keep::resident, /*kv_pageable=*/false, flyx::plan::Keep::streamed,
                 flyx::plan::Keep::resident);

  int tk = -1, tv = -1, td = -1, tsc = -1;
  for (size_t i = 0; i < rt.objects().size(); ++i) {
    const auto& rec = rt.objects().get(int(i));
    if (rec.kind == ObjectClass::kv_exact && rec.part == 0) tk = int(i);
    if (rec.kind == ObjectClass::kv_exact && rec.part == 1) tv = int(i);
    if (rec.kind == ObjectClass::kv_draft) td = int(i);
    if (rec.kind == ObjectClass::recurrent_state) tsc = int(i);
  }
  EXPECT(tk >= 0 && tv >= 0 && td >= 0 && tsc >= 0);

  flyx_seq seq;
  seq.m = &bm;
  seq.cap = kCap;
  seq.position = 128;
  seq.strata.sel_stride = 64;
  CK(cudaStreamCreateWithFlags(&seq.st, cudaStreamNonBlocking));

  KvBuf kb;
  kb.paged_visit = 0;
  kb.paged_k_id = tk;
  kb.paged_v_id = tv;
  kb.paged_draft_id = td;
  kb.paged_k_scale_off = kv_plane_bytes;
  kb.paged_v_scale_off = kv_plane_bytes;
  kb.paged_draft_vq_off = 128 * 1024;
  kb.paged_draft_kqs_off = 256 * 1024;
  kb.paged_draft_vqs_off = 320 * 1024;
  kb.paged_kv_hd = kHd;
  kb.nkv = kNkv;
  kb.row = row_bytes;
  kb.cap = kCap;
  kb.k = rt.objects().current_device_base_ptr(tk);
  kb.v = rt.objects().current_device_base_ptr(tv);
  kb.ks = reinterpret_cast<float*>(static_cast<uint8_t*>(kb.k) + kv_plane_bytes);
  kb.vs = reinterpret_cast<float*>(static_cast<uint8_t*>(kb.v) + kv_plane_bytes);
  seq.kv.push_back(kb);

  ShortConvBuf sc;
  sc.paged = true;
  sc.paged_visit = 0;
  sc.paged_obj_id = tsc;
  sc.conv = 4;
  sc.channels = 64;
  sc.w_stride = 4 * 64;
  sc.win = reinterpret_cast<float*>(rt.objects().current_device_base_ptr(tsc));
  seq.sconv.push_back(sc);

  // 1) Initial decode sync records baseline snapshot and bumps epoch / resets n_tree_kv.
  seq.n_tree_kv = 1;
  uint64_t ep = bm.opened_epoch.load(std::memory_order_relaxed);
  sync_paged_kv_pointers(&bm, &seq, /*materialize_draft=*/false, 1);
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep + 1);
  EXPECT(seq.n_tree_kv == -1);
  EXPECT(!seq.kv[0].paged_kv_host_read);

  // Steady-state repeat decode sync must be a no-op (no spurious graph invalidation).
  seq.n_tree_kv = 1;
  ep = bm.opened_epoch.load(std::memory_order_relaxed);
  sync_paged_kv_pointers(&bm, &seq, /*materialize_draft=*/false, 1);
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep);
  EXPECT(seq.n_tree_kv == 1);

  // 2) Exact Issue #564 transition: kv_exact moves GPU resident -> pinned host_read, and prefill runs
  // rebind_step_kv_pointers + restore_fixed_kv_pointers BEFORE decode's sync_paged_kv_pointers.
  publish_decode(flyx::plan::Keep::host_read, /*kv_pageable=*/false, flyx::plan::Keep::streamed,
                 flyx::plan::Keep::resident);
  rebind_step_kv_pointers(&bm, &seq, 0);
  restore_fixed_kv_pointers(&bm, &seq);
  // Prefill already rewrote live kb pointers to host_ptr() / host_read=true without bumping opened_epoch.
  EXPECT(seq.kv[0].paged_kv_host_read);
  EXPECT(seq.kv[0].k == rt.objects().get(tk).host_ptr());
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep);
  EXPECT(seq.n_tree_kv == 1);

  sync_paged_kv_pointers(&bm, &seq, /*materialize_draft=*/false, 1);
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep + 1);
  EXPECT(seq.n_tree_kv == -1);

  // Steady-state repeat stays clean.
  seq.n_tree_kv = 1;
  ep = bm.opened_epoch.load(std::memory_order_relaxed);
  sync_paged_kv_pointers(&bm, &seq, /*materialize_draft=*/false, 1);
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep);
  EXPECT(seq.n_tree_kv == 1);

  // 3) kv_draft activation across prefill rebind + restore must invalidate graphs.
  publish_decode(flyx::plan::Keep::host_read, /*kv_pageable=*/false, flyx::plan::Keep::resident,
                 flyx::plan::Keep::resident);
  rebind_step_kv_pointers(&bm, &seq, 0);
  restore_fixed_kv_pointers(&bm, &seq);
  EXPECT(seq.kv[0].kq != nullptr);
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep);

  sync_paged_kv_pointers(&bm, &seq, /*materialize_draft=*/false, 1);
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep + 1);
  EXPECT(seq.n_tree_kv == -1);

  // 4) Enter pageable_staged, then leave pageable_staged -> GPU resident across prefill rebind + restore.
  seq.n_tree_kv = 1;
  ep = bm.opened_epoch.load(std::memory_order_relaxed);
  publish_decode(flyx::plan::Keep::host_read, /*kv_pageable=*/true, flyx::plan::Keep::resident,
                 flyx::plan::Keep::resident);
  restore_fixed_kv_pointers(&bm, &seq);
  sync_paged_kv_pointers(&bm, &seq, /*materialize_draft=*/false, 2);
  EXPECT(seq.kv[0].pageable && seq.kv[0].page_ctx != nullptr);
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep + 1);
  EXPECT(seq.n_tree_kv == -1);

  seq.n_tree_kv = 1;
  ep = bm.opened_epoch.load(std::memory_order_relaxed);
  publish_decode(flyx::plan::Keep::resident, /*kv_pageable=*/false, flyx::plan::Keep::resident,
                 flyx::plan::Keep::resident);
  // Prefill unbinds SparseKvFetcher and restores kb.k/v to fixed device pointers before decode sync.
  rebind_step_kv_pointers(&bm, &seq, 0);
  restore_fixed_kv_pointers(&bm, &seq);
  EXPECT(!seq.kv[0].pageable && seq.kv[0].page_ctx == nullptr);
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep);

  sync_paged_kv_pointers(&bm, &seq, /*materialize_draft=*/false, 2);
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep + 1);
  EXPECT(seq.n_tree_kv == -1);

  // 5) ShortConv window transition (resident -> pinned host_read) across prefill restore must invalidate graphs.
  seq.n_tree_kv = 1;
  ep = bm.opened_epoch.load(std::memory_order_relaxed);
  publish_decode(flyx::plan::Keep::resident, /*kv_pageable=*/false, flyx::plan::Keep::resident,
                 flyx::plan::Keep::host_read);
  rebind_step_kv_pointers(&bm, &seq, 0);
  restore_fixed_kv_pointers(&bm, &seq);
  EXPECT(seq.sconv[0].win == reinterpret_cast<float*>(rt.objects().get(tsc).host_ptr()));
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep);

  sync_paged_kv_pointers(&bm, &seq, /*materialize_draft=*/false, 2);
  EXPECT(bm.opened_epoch.load(std::memory_order_relaxed) == ep + 1);
  EXPECT(seq.n_tree_kv == -1);
}

// A drafter cache's planes (FLYX_RES_OWNER_DRAFTER, parts 2 x ordinal + side, its two layers stacked in each —
// binary16, FP8, and NVFP4) beside a visit's: paged_drafter_kv_planes binds them by owner in the session's own layout
// (unbound for a drafter the manifest declares none of, refused where their VA cannot hold the cache), a visit's steps
// rebind the visit's cache alone and a drafter's steps the drafter's alone (data and scales), draft_ref /
// draft_ctx_cache address every layer's data and scales, and ensure_direct_kv_mapped / paged_round_backed /
// ensure_active_paged_kv / trim_paged_kv_tail cover every stacked layer's data and scale granules.
void test_drafter_kv_planes_bind_by_owner_and_rebind_at_drafter_steps() {
  using namespace flyx::interfaces;
  using flyx::kv_storage::KvFormat;
  for (const KvFormat fmt : {KvFormat::binary16, KvFormat::fp8, KvFormat::nvfp4}) {
    flyx_bmodel bm;
    bm.opened_epoch.store(1, std::memory_order_relaxed);
    bm.wide_rows = 8;
    bm.paged.reset(new PagedRuntime(/*device=*/-1, kAllObjectClasses, {}, {}, /*register_audit=*/false));
    PagedRuntime& rt = *bm.paged;

    constexpr int kLayers = 2, kNkv = 32, kHd = 32, kActive = 64;
    const bool scaled = fmt != KvFormat::binary16;
    const size_t row = size_t(flyx::kv_storage::row_bytes(kNkv, kHd, fmt));
    const size_t scale_row = size_t(flyx::kv_storage::scale_row_bytes(kNkv, fmt));
    const size_t row_all = row + scale_row;
    const size_t gran = rt.device_pool().granule();
    // For scaled formats pick kCap = 2 * gran / scale_row (so data_layer, scale_layer = 2 * gran, and scale_off are
    // all exact multiples of gran, placing each layer's data/scales and each scale layer's tail in distinct granules).
    const int kCap = scaled ? int(std::max<size_t>(1024, (2 * gran) / scale_row)) : 1024;
    const size_t data_layer = size_t(kCap) * row;
    const size_t scale_layer = size_t(kCap) * scale_row;
    const size_t scale_off = size_t(kLayers) * data_layer;
    const size_t plane = size_t(kLayers) * size_t(kCap) * row_all;
    const size_t visit_plane = size_t(kCap) * row_all;

    ResourceManifest m;
    auto add = [&](const char* name, OwnerKind owner, int part, uint64_t bytes) {
      ResourceObject o;
      o.name = name;
      o.kind = ObjectKind::kv_exact;
      o.owner = {owner, 0};
      o.part = part;
      o.bytes = bytes;
      o.persistent = true;
      return m.add_object(o);
    };
    const int vk = add("visit K", OwnerKind::visit, 0, visit_plane);
    const int vv = add("visit V", OwnerKind::visit, 1, visit_plane);
    const int dk = add("drafter K/V 0 K", OwnerKind::drafter, drafter_kv_part(0, 0), plane);
    const int dv = add("drafter K/V 0 V", OwnerKind::drafter, drafter_kv_part(0, 1), plane);
    m.visits = 1;
    ResourceStep layer;
    layer.kind = StepKind::layer;
    layer.visit = 0;
    layer.physical_layer = 0;
    layer.rows = 1;
    for (const int id : {vk, vv}) {
      layer.uses.push_back({id, 0, size_t(kActive) * row, Access::read_write, 0, 0, 0, 0});
      if (scaled)
        layer.uses.push_back({id, 0, size_t(kActive) * scale_row, Access::read_write, 0, 0, data_layer, 0});
    }
    ResourceStep round;
    round.kind = StepKind::drafter_round;
    round.rows = 1;
    for (const int id : {dk, dv}) {
      for (int l = 0; l < kLayers; ++l)
        round.uses.push_back({id, 0, size_t(kActive) * row, Access::read_write, 0, 0, size_t(l) * data_layer, 0});
      if (scaled)
        for (int l = 0; l < kLayers; ++l)
          round.uses.push_back({id, 0, size_t(kActive) * scale_row, Access::read_write, 0, 0,
                                scale_off + size_t(l) * scale_layer, 0});
    }
    m.steps = {layer, round};
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(m);
    wp.keep.assign(m.objects.size(), flyx::plan::Keep::resident);
    const flyx::plan::WalkResult wr = flyx::plan::walk(m, wp);
    EXPECT(wr.valid);
    ManifestRequest req;
    req.phase = ManifestPhase::decode;
    req.rows = req.pass_rows = 1;
    req.kv_format = fmt;
    const flyx::plan::FlatResourcePlan flat = flyx::plan::flatten_resource_plan(m, wr, req, 0, nullptr, &wp);
    place_flat(rt, flat);

    const PagedKvPlanes planes =
        paged_drafter_kv_planes(&bm, 0, int64_t(kLayers) * kCap, row, scaled, scale_row, 0);
    EXPECT(planes.bound && planes.k_id >= 0 && planes.v_id >= 0 && planes.k_id != planes.v_id);
    EXPECT(planes.bound && rt.objects().get(planes.k_id).owner_kind == FLYX_RES_OWNER_DRAFTER &&
           rt.objects().get(planes.k_id).part == 0 && rt.objects().get(planes.v_id).part == 1);
    EXPECT(planes.k == rt.objects().current_device_base_ptr(planes.k_id));
    if (scaled) {
      EXPECT(planes.k_scale_off == scale_off && planes.v_scale_off == scale_off);
      EXPECT(planes.ks == reinterpret_cast<float*>(planes.k + scale_off));
      EXPECT(planes.vs == reinterpret_cast<float*>(planes.v + scale_off));
    } else {
      EXPECT(planes.k_scale_off == 0 && planes.v_scale_off == 0 && planes.ks == nullptr && planes.vs == nullptr);
    }
    EXPECT(!paged_drafter_kv_planes(&bm, 1, int64_t(kLayers) * kCap, row, scaled, scale_row, 0).bound);
    const size_t va = rt.objects().get(planes.k_id).va_bytes;
    EXPECT(throws_type<std::runtime_error>(
        [&] { (void)paged_drafter_kv_planes(&bm, 0, int64_t(va / row_all) + 1, row, scaled, scale_row, 0); }));
    const PagedKvPlanes visit =
        paged_kv_planes(&bm, 0, kCap, row, scaled, scale_row, false, /*own_layout=*/true, 0);
    EXPECT(visit.bound);

    flyx_seq seq;
    seq.m = &bm;
    seq.cap = kCap;
    seq.paged_kv_mode = FLYX_PAGED_KV_OWNER;
    auto cache = [&](const PagedKvPlanes& p, int layers) {
      KvBuf kb;
      kb.paged_k_id = p.k_id;
      kb.paged_v_id = p.v_id;
      kb.paged_k_scale_off = p.k_scale_off;
      kb.paged_v_scale_off = p.v_scale_off;
      kb.layers = layers;
      kb.layer_slots = size_t(kCap);
      kb.nkv = kNkv;
      kb.row = row;
      kb.fmt = fmt;
      kb.cap = kCap;
      kb.paged_kv_hd = kHd;
      return kb;
    };
    KvBuf target = cache(visit, 1);
    target.paged_visit = 0;
    KvBuf draft = cache(planes, kLayers);
    draft.paged_drafter = 0;
    draft.lead_rows = bm.wide_rows;
    seq.kv = {target, draft};

    rebind_step_kv_pointers(&bm, &seq, 0);
    EXPECT(seq.kv[0].k == visit.k && seq.kv[0].v == visit.v && seq.kv[0].ks == visit.ks && seq.kv[0].vs == visit.vs);
    EXPECT(seq.kv[1].k == nullptr && seq.kv[1].v == nullptr && seq.kv[1].ks == nullptr && seq.kv[1].vs == nullptr);
    seq.kv[0].k = seq.kv[0].v = nullptr;
    seq.kv[0].ks = seq.kv[0].vs = nullptr;
    rebind_step_drafter_kv_pointers(&bm, &seq);
    EXPECT(seq.kv[1].k == planes.k && seq.kv[1].v == planes.v && seq.kv[1].ks == planes.ks &&
           seq.kv[1].vs == planes.vs);
    EXPECT(seq.kv[0].k == nullptr && seq.kv[0].v == nullptr && seq.kv[0].ks == nullptr && seq.kv[0].vs == nullptr);
    EXPECT(seq.binds_paged_slots());

    // Per-layer views (draft_ref, draft_ctx_cache) match stacked data & scale offsets.
    const DraftCtxCache dcc = seq.kv[1].draft_ctx_cache();
    EXPECT(dcc.k == planes.k && dcc.v == planes.v && dcc.ks == planes.ks && dcc.vs == planes.vs &&
           dcc.layer_bytes == data_layer && dcc.scale_layer_stride == size_t(kCap) * kNkv && dcc.fmt == fmt);
    for (int l = 0; l < kLayers; ++l) {
      const KvRef r = seq.kv[1].draft_ref(l);
      EXPECT(r.fmt == fmt && r.k == planes.k + size_t(l) * data_layer && r.v == planes.v + size_t(l) * data_layer);
      if (scaled) {
        EXPECT(r.scaled() && r.ks == planes.ks + size_t(l) * size_t(kCap) * kNkv &&
               r.vs == planes.vs + size_t(l) * size_t(kCap) * kNkv);
      } else {
        EXPECT(!r.scaled() && r.ks == nullptr && r.vs == nullptr && r.saturate);
      }
    }

    // Direct mapping (ensure_direct_kv_mapped) maps every stacked layer's data AND scale spans (distinct granules).
    rebind_step_kv_pointers(&bm, &seq, 0);
    EXPECT(ensure_direct_kv_mapped(&bm, &seq, nullptr, /*active_end=*/32));
    const size_t direct_slots = 32 + size_t(draft.lead_rows);
    for (const int tid : {planes.k_id, planes.v_id}) {
      for (int l = 0; l < kLayers; ++l) {
        EXPECT(rt.objects().device_range_resident_or_bound(tid, size_t(l) * data_layer, direct_slots * row));
        if (scaled)
          EXPECT(rt.objects().device_range_resident_or_bound(tid, scale_off + size_t(l) * scale_layer,
                                                             direct_slots * scale_row));
      }
      if (scaled) EXPECT(!rt.objects().device_range_resident_or_bound(tid, scale_off + gran, scale_row));
    }
    rt.release_direct_kv_holds();

    // Published decode plan: paged_round_backed, ensure_active_paged_kv, and trim_paged_kv_tail cover all layers'
    // data and scale spans.
    publish_flat(rt, flat);
    sync_paged_kv_pointers(&bm, &seq);
    std::string why;
    seq.position = 0;
    EXPECT(paged_round_backed(&bm, &seq, &why, 8));
    if (scaled) {
      const int mid_pos = kCap / 2 + 16;
      seq.position = mid_pos;
      seq.paged_backed_epoch = 0;
      EXPECT(!paged_round_backed(&bm, &seq, &why, 8));
      EXPECT(ensure_active_paged_kv(&bm, &seq, mid_pos + 16, nullptr));
      EXPECT(paged_round_backed(&bm, &seq, &why, 8));
      EXPECT(trim_paged_kv_tail(&bm, &seq, 1));
      for (const int tid : {planes.k_id, planes.v_id}) {
        for (int l = 0; l < kLayers; ++l) {
          EXPECT(rt.objects().device_range_resident_or_bound(tid, size_t(l) * data_layer, row));
          EXPECT(rt.objects().device_range_resident_or_bound(tid, scale_off + size_t(l) * scale_layer, scale_row));
          EXPECT(!rt.objects().device_range_resident_or_bound(tid, scale_off + size_t(l) * scale_layer + gran,
                                                              scale_row));
        }
      }
    }
    rt.clear();
  }
}

// Reclaiming single-copy host spans freed after bind_active_class_objects() releases dead load-staging
// granules right at load (session_id == 0) instead of stalling Request 1's phase=0 publish with cuMemUnmap.
static void test_post_bind_single_copy_host_pool_reclaim() {
  using namespace flyx::interfaces;
  using namespace flyx::plan;
  if (!flyx::cuda::vmm_supported()) return;

  const size_t g = vmm::granularity(/*host=*/false, 0);
  const uint32_t mask = object_class_bit(ObjectClass::dense_weights);
  PagedRuntime rt(/*device=*/-1, mask, {}, {}, /*register_audit=*/false);

  ResourceManifest m;
  auto add = [&](const char* name, int idx, size_t bytes) {
    ResourceObject o;
    o.name = name;
    o.kind = ObjectKind::dense_weights;
    o.owner = {OwnerKind::layer, idx};
    o.part = 0;
    o.bytes = bytes;
    o.key = default_object_key(ObjectKind::dense_weights, o.owner, 0);
    return m.add_object(o);
  };
  const int w_single = add("w_single", 0, 3 * g);
  const int w_dual = add("w_dual", 1, 2 * g);
  m.visits = 1;
  ResourceStep s0;
  s0.kind = StepKind::layer;
  s0.visit = 0;
  s0.physical_layer = 0;
  s0.rows = 1;
  s0.uses.push_back({w_single, 0, 3 * g, Access::read, 0, 0, 0, 0});
  s0.uses.push_back({w_dual, 0, 2 * g, Access::read, 0, 0, 0, 0});
  m.steps.push_back(s0);

  // 1. Load placement seeds both objects into PinnedPool (5 * g total).
  WalkPlan wp_load = floor_plan(m);
  wp_load.host_pageable = {0, 0};
  const WalkResult wr_load = walk(m, wp_load);
  EXPECT(wr_load.valid);
  ManifestRequest req_load{};
  req_load.phase = ManifestPhase::prefill;
  req_load.rows = req_load.pass_rows = 1;
  const FlatResourcePlan flat_load = flatten_resource_plan(m, wr_load, req_load, 0, nullptr, &wp_load);
  place_flat(rt, flat_load);

  const int tid_single = rt.find_object_by_key(m.objects[size_t(w_single)].key);
  const int tid_dual = rt.find_object_by_key(m.objects[size_t(w_dual)].key);
  EXPECT(tid_single >= 0 && tid_dual >= 0);

  std::vector<uint8_t> pat_dual(2 * g);
  for (size_t i = 0; i < pat_dual.size(); ++i) pat_dual[i] = uint8_t((i * 31u + 13u) & 0xFFu);
  rt.objects().ensure_host_backing_range(tid_single, 0, 3 * g, HostTier::pinned);
  rt.objects().add_host_valid_range(tid_single, 0, 3 * g);
  rt.objects().ensure_host_backing_range(tid_dual, 0, 2 * g, HostTier::pinned);
  std::memcpy(rt.objects().get(tid_dual).host_ptr(), pat_dual.data(), 2 * g);
  rt.objects().add_host_valid_range(tid_dual, 0, 2 * g);
  EXPECT(rt.host_pool().created_bytes() == 5 * g);

  // 2. Load decode publish: w_single is single-copy resident, w_dual is dual-copy host_read.
  WalkPlan wp_dec = floor_plan(m);
  wp_dec.keep = {Keep::resident, Keep::host_read};
  wp_dec.ownership = {OwnershipPolicy::single_copy, OwnershipPolicy::keep_host_for_streaming};
  wp_dec.host_pageable = {0, 0};
  const WalkResult wr_dec = walk(m, wp_dec);
  EXPECT(wr_dec.valid);
  ManifestRequest req_dec{};
  req_dec.phase = ManifestPhase::decode;
  req_dec.rows = req_dec.pass_rows = 1;
  FlatResourcePlan flat_dec = flatten_resource_plan(m, wr_dec, req_dec, 0, nullptr, &wp_dec);
  // The core's kept room: the load's 5 * g stay in the decode's pinned peak (plan::kept_pinned_bytes).
  flat_dec.header.pinned_peak_bytes = std::max(flat_dec.header.pinned_peak_bytes, flat_load.header.pinned_peak_bytes);
  publish_flat(rt, flat_dec);

  // Simulate bind_active_class_objects() populating w_single on device and releasing its host span.
  rt.objects().release_host_backing(tid_single);
  EXPECT(rt.objects().host_arena(HostTier::pinned).idle_bytes() == 3 * g);
  EXPECT(rt.active_host_lent_bytes() == 2 * g);
  EXPECT(rt.host_pool().created_bytes() == 5 * g);

  // Post-bind load reclaim returns the 3 * g dead load granules immediately while preserving w_dual.
  VmmStats trim_stats{};
  rt.trim_host_pool_reclaiming(0, &trim_stats);
  EXPECT(rt.objects().host_arena(HostTier::pinned).idle_bytes() == 0);
  EXPECT(rt.active_host_lent_bytes() == 2 * g);
  EXPECT(rt.host_pool().created_bytes() == 2 * g);
  EXPECT(trim_stats.unmap_granules == 3);
  EXPECT(std::memcmp(rt.objects().get(tid_dual).host_ptr(), pat_dual.data(), 2 * g) == 0);

  // 3. Subsequent Request 1 phase=0 prefill publish sees zero host unmap churn under tight ceiling.
  WalkPlan wp_pre = floor_plan(m);
  wp_pre.keep = {Keep::resident, Keep::host_read};
  wp_pre.ownership = {OwnershipPolicy::single_copy, OwnershipPolicy::keep_host_for_streaming};
  wp_pre.host_pageable = {0, 0};
  const WalkResult wr_pre = walk(m, wp_pre);
  EXPECT(wr_pre.valid);
  ManifestRequest req_pre{};
  req_pre.phase = ManifestPhase::prefill;
  req_pre.rows = req_pre.pass_rows = 1;
  FlatResourcePlan flat_pre = flatten_resource_plan(m, wr_pre, req_pre, 1, nullptr, &wp_pre);
  flat_pre.header.pinned_peak_bytes = 2 * g;
  const uint64_t unmap_before = rt.load_vmm_stats().unmap_granules;
  rt.enter_prefill(*flat_pre.c_pass(), /*preserve_resident_kv=*/false,
                   std::numeric_limits<size_t>::max(), /*live_pinned_ceiling=*/2 * g);
  EXPECT(rt.load_vmm_stats().unmap_granules == unmap_before);
}

// Partitioning unit test for decode_dense_plan_segments(): layers cut in two at K=1, K=2 and all streamed, cpu_split
// (with eager_cpu_mlp cuts for rows <= FLYX_MAX_ROWS and graphed MLP for wide rows > FLYX_MAX_ROWS), leading DFlash2
// drafter in segment 0, streamed node 0 (no empty [0, 0) segment), trailing eager MLP (emits trailing copy_ring_tail
// segment), and layers of one part.
static void test_decode_dense_plan_segments_partitioning() {
  flyx_bmodel bm;
  bm.blocks.resize(10);
  bm.blocks[0].emplace<DFlashBlock>();
  bm.blocks[1].emplace<EmbedBlock>();
  bm.blocks[2].emplace<AttnBlock>();
  bm.blocks[3].emplace<MlpBlock>();
  bm.blocks[4].emplace<AttnBlock>();
  bm.blocks[5].emplace<MlpBlock>();
  bm.blocks[6].emplace<AttnBlock>();
  bm.blocks[7].emplace<MlpBlock>();
  bm.blocks[8].emplace<HeadBlock>();

  bm.paged_weights.reset(new PagedWeightsState);
  PagedWeightsState& wst = *bm.paged_weights;
  wst.migrated = true;
  wst.dense_objs.resize(3);
  for (size_t l = 0; l < 3; ++l) {
    wst.dense_objs[l].kind = ObjectClass::dense_weights;
    wst.dense_objs[l].layer_index = int(l);
    wst.dense_objs[l].blocks = {int(2 + 2 * l), int(3 + 2 * l)};
    wst.dense_objs[l].packed_bytes = 1024;
    wst.dense_objs[l].lead_blocks = 1;
    wst.dense_objs[l].lead_bytes = wst.dense_objs[l].cpu_lo = 256;
    wst.dense_objs[l].cpu_hi = 1024;
    (void)wst.dense_objs[l].take_slots(1);
    wst.block_to_dense[int(2 + 2 * l)] = l;
    wst.block_to_dense[int(3 + 2 * l)] = l;
  }

  auto make_plan_with = [&](std::initializer_list<flyx_node> nodes) {
    flyx_plan p{};
    p.m = &bm;
    p.phase = FLYX_PHASE_ROUND;
    for (const flyx_node& nd : nodes) {
      p.nodes.push_back(nd);
      p.block.push_back(nd.block >= 0 && size_t(nd.block) < bm.blocks.size() ? &bm.blocks[size_t(nd.block)] : nullptr);
      p.impl.push_back(nullptr);
    }
    return p;
  };

  // Standard 3-layer plan with leading DFlash2: [DRAFT 0, Embed 1, L0(2,3), L1(4,5), L2(6,7), Head 8, ACCEPT, COMMIT].
  const flyx_plan dflash_plan = make_plan_with({
      {FLYX_NODE_DRAFT, 0, 3, 0},
      {FLYX_NODE_RUN, 1, 0, 0},
      {FLYX_NODE_RUN, 2, 0, 0},
      {FLYX_NODE_RUN, 3, 0, 0},
      {FLYX_NODE_RUN, 4, 0, 0},
      {FLYX_NODE_RUN, 5, 0, 0},
      {FLYX_NODE_RUN, 6, 0, 0},
      {FLYX_NODE_RUN, 7, 0, 0},
      {FLYX_NODE_RUN, 8, 0, 0},
      {FLYX_NODE_ACCEPT, -1, 0, 0},
      {FLYX_NODE_COMMIT, -1, 0, 0},
  });

  // begin, end, whether the ring turns ahead of it, whether it is an MLP on the CPU
  using Seg = std::tuple<size_t, size_t, bool, bool>;
  const auto cut = [&](const flyx_plan& p, int rows) {
    std::vector<Seg> out;
    const auto segs = decode_dense_plan_segments(&bm, &p, rows);
    for (const auto& sg : segs) {
      out.emplace_back(sg.begin, sg.end, sg.ring_turn, sg.eager_cpu_mlp);
      EXPECT(sg.copy_ring_tail == (&sg == &segs.back()));
    }
    return out;
  };

  // 1) K = 1 (L1 streamed) with leading DFlash2: DFlash2, Embed and L0, then L1's attention, then its MLP and the rest:
  //    no later part takes its slot, so nothing parts it from L2.
  bm.paged_streamed_dense_decode = true;
  bm.paged_any_cpu_dense_decode = false;
  wst.dense_ring.member = {1};
  EXPECT((cut(dflash_plan, 4) == std::vector<Seg>{{0, 4, false, false}, {4, 5, true, false}, {5, 11, true, false}}));

  // 2) K = 2 (L0 and L2 streamed): L1 starts a segment of its own, so that L2's MLP is copied from there on.
  wst.dense_ring.member = {0, 2};
  EXPECT((cut(dflash_plan, 1) == std::vector<Seg>{{0, 2, false, false}, {2, 3, true, false}, {3, 4, true, false},
                                                  {4, 6, true, false}, {6, 7, true, false}, {7, 11, true, false}}));

  // 3) All 3 layers streamed: a segment for each part.
  wst.dense_ring.member = {0, 1, 2};
  EXPECT((cut(dflash_plan, 1) ==
          std::vector<Seg>{{0, 2, false, false}, {2, 3, true, false}, {3, 4, true, false}, {4, 5, true, false},
                           {5, 6, true, false}, {6, 7, true, false}, {7, 11, true, false}}));

  // 4) cpu_split on L1 (its attention rides the ring, Mlp block 5 has paged_cpu_mlp = true) + L2 streamed.
  wst.dense_ring.member = {1, 2};
  bm.paged_any_cpu_dense_decode = true;
  std::get<MlpBlock>(bm.blocks[5]).paged_cpu_mlp = true;
  wst.dense_objs[1].cpu_split = true;
  EXPECT((cut(dflash_plan, 1) == std::vector<Seg>{{0, 4, false, false}, {4, 5, true, false}, {5, 6, true, true},
                                                  {6, 7, true, false}, {7, 11, true, false}}));
  // Wide round (rows > FLYX_MAX_ROWS): the MLP runs on the GPU.
  EXPECT((cut(dflash_plan, FLYX_MAX_ROWS + 1) ==
          std::vector<Seg>{{0, 4, false, false}, {4, 5, true, false}, {5, 6, true, false}, {6, 7, true, false},
                           {7, 11, true, false}}));
  std::get<MlpBlock>(bm.blocks[5]).paged_cpu_mlp = false;
  wst.dense_objs[1].cpu_split = false;
  bm.paged_any_cpu_dense_decode = false;

  // 5) Synthetic plan with node 0 itself streamed: NO empty [0, 0) segment emitted.
  const flyx_plan node0_streamed = make_plan_with({
      {FLYX_NODE_RUN, 2, 0, 0},
      {FLYX_NODE_RUN, 3, 0, 0},
      {FLYX_NODE_RUN, 4, 0, 0},
      {FLYX_NODE_RUN, 5, 0, 0},
      {FLYX_NODE_ACCEPT, -1, 0, 0},
  });
  wst.dense_ring.member = {0, 1};
  EXPECT((cut(node0_streamed, 1) == std::vector<Seg>{{0, 1, true, false}, {1, 2, true, false}, {2, 3, true, false},
                                                     {3, 5, true, false}}));

  // Layers of one part take the slots in turn: a segment each, and nothing parts L0 from L1, whose slot no later part
  // takes.
  int last_slot = 1;
  for (DenseObject& obj : wst.dense_objs) {
    obj.lead_blocks = obj.lead_bytes = 0;
    last_slot = obj.take_slots(last_slot);
  }
  wst.dense_ring.member = {0, 1, 2};
  EXPECT((cut(dflash_plan, 1) == std::vector<Seg>{{0, 2, false, false}, {2, 4, true, false}, {4, 6, true, false},
                                                  {6, 11, true, false}}));

  // 6) Synthetic plan ending on an eager CPU MLP node: emits a trailing [N, N) graphed segment for copy_ring_tail.
  bm.paged_streamed_dense_decode = false;
  bm.paged_any_cpu_dense_decode = true;
  std::get<MlpBlock>(bm.blocks[3]).paged_cpu_mlp = true;
  const flyx_plan tail_mlp = make_plan_with({
      {FLYX_NODE_RUN, 1, 0, 0},
      {FLYX_NODE_RUN, 2, 0, 0},
      {FLYX_NODE_RUN, 3, 0, 0},
  });
  {
    const auto segs = decode_dense_plan_segments(&bm, &tail_mlp, 1);
    EXPECT(segs.size() == 3);
    EXPECT(segs[0].begin == 0 && segs[0].end == 2 && !segs[0].eager_cpu_mlp && !segs[0].copy_ring_tail);
    EXPECT(segs[1].begin == 2 && segs[1].end == 3 && segs[1].eager_cpu_mlp && !segs[1].copy_ring_tail);
    EXPECT(segs[2].begin == 3 && segs[2].end == 3 && !segs[2].eager_cpu_mlp && segs[2].copy_ring_tail);
  }
}

namespace {

// Self-contained tiny multi-layer dense Q4_K SwiGLU model fixture (Embed + L x (Attn + Mlp) + tied Head) for
// end-to-end segmented decode-dense-ring CUDA graph tests (pure streamed, cpu_split, and ring relocation).
struct TinyDenseQ4KFixture {
  static constexpr int H = 256, I = 256, NH = 4, NKV = 2, HD = 64, V = 16;
  int n_layers = 0;
  std::vector<std::vector<uint16_t>> bf16_bufs;
  std::vector<std::vector<float>> f32_bufs;
  std::vector<std::vector<uint8_t>> q4k_bufs;
  std::vector<std::string> names;
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  std::vector<flyx_state> states;
  std::vector<flyx_block> blocks;
  std::vector<flyx_node> round_nodes;
  flyx_model_desc desc{};

  explicit TinyDenseQ4KFixture(int layers) : n_layers(layers) {
    bf16_bufs.reserve(size_t(1 + 4 * layers));
    f32_bufs.reserve(size_t(1 + 2 * layers));
    q4k_bufs.reserve(size_t(3 * layers));
    names.reserve(size_t(2 + 9 * layers));
    views.reserve(size_t(2 + 9 * layers));
    weights.reserve(size_t(2 + 9 * layers));

    auto add_bf16 = [&](std::string name, int rows, int cols, uint32_t seed) -> int32_t {
      std::vector<uint16_t> buf(size_t(rows) * size_t(cols));
      for (size_t i = 0; i < buf.size(); ++i) {
        // Finite small BF16 magnitudes around +/-0.03..0.15 varying deterministically by layer & index.
        const uint32_t h = uint32_t((i * 2654435761u) ^ (seed * 2246822519u));
        const uint16_t sign = (h & 1u) ? 0x8000u : 0x0000u;
        const uint16_t mag = uint16_t(0x3D00u + ((h >> 8) & 0x00FFu));  // ~0.03125 .. 0.125
        buf[i] = uint16_t(sign | mag);
      }
      bf16_bufs.push_back(std::move(buf));
      names.push_back(std::move(name));
      flyx_tensor_view tv{};
      tv.name = names.back().c_str();
      tv.dtype = FLYX_DT_BF16;
      tv.ndim = 2;
      tv.shape[0] = rows;
      tv.shape[1] = cols;
      tv.data = bf16_bufs.back().data();
      tv.nbytes = bf16_bufs.back().size() * sizeof(uint16_t);
      views.push_back(tv);
      weights.push_back(flyx_weight{&views.back(), nullptr, nullptr, FLYX_ACT_FORMAT, 0});
      return int32_t(weights.size() - 1);
    };

    auto add_norm = [&](std::string name, int n, float base) -> int32_t {
      std::vector<float> buf(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) buf[size_t(i)] = base + 0.01f * float(i % 13);
      f32_bufs.push_back(std::move(buf));
      names.push_back(std::move(name));
      flyx_tensor_view tv{};
      tv.name = names.back().c_str();
      tv.dtype = FLYX_DT_F32;
      tv.ndim = 1;
      tv.shape[0] = n;
      tv.data = f32_bufs.back().data();
      tv.nbytes = f32_bufs.back().size() * sizeof(float);
      views.push_back(tv);
      weights.push_back(flyx_weight{&views.back(), nullptr, nullptr, FLYX_ACT_FORMAT, 0});
      return int32_t(weights.size() - 1);
    };

    auto add_q4k = [&](std::string name, int rows, int cols, uint32_t seed) -> int32_t {
      const size_t blk_bytes = size_t(flyx_block_bytes(FLYX_DT_GGML_Q4_K));
      const size_t n_sb = size_t(cols / 256);
      std::vector<uint8_t> buf(size_t(rows) * n_sb * blk_bytes, 0);
      for (int r = 0; r < rows; ++r) {
        for (size_t sb = 0; sb < n_sb; ++sb) {
          uint8_t* p = buf.data() + (size_t(r) * n_sb + sb) * blk_bytes;
          // d = 0x2C00 (0.0625 fp16), dmin = 0x2800 (0.03125 fp16)
          const uint16_t d = 0x2C00u, dmin = 0x2800u;
          std::memcpy(p, &d, 2);
          std::memcpy(p + 2, &dmin, 2);
          for (int k = 0; k < 12; ++k) p[4 + k] = uint8_t(1u + ((seed + uint32_t(r * 7 + k * 3)) & 31u));
          for (int k = 0; k < 128; ++k) p[16 + k] = uint8_t((seed * 13u + uint32_t(r * 17 + k * 5)) & 0xFFu);
        }
      }
      q4k_bufs.push_back(std::move(buf));
      names.push_back(std::move(name));
      flyx_tensor_view tv{};
      tv.name = names.back().c_str();
      tv.dtype = FLYX_DT_GGML_Q4_K;
      tv.ndim = 2;
      tv.shape[0] = rows;
      tv.shape[1] = cols;
      tv.data = q4k_bufs.back().data();
      tv.nbytes = q4k_bufs.back().size();
      views.push_back(tv);
      weights.push_back(flyx_weight{&views.back(), nullptr, nullptr, FLYX_ACT_Q8, 0});
      return int32_t(weights.size() - 1);
    };

    const int32_t w_tok = add_bf16("tok", V, H, 101u);
    const int32_t w_head_norm = add_norm("head.norm", H, 1.0f);

    states.resize(size_t(layers));
    blocks.resize(size_t(2 + 2 * layers));
    blocks[0].kind = FLYX_BLOCK_EMBED;
    blocks[0].embed.hidden = H;
    blocks[0].embed.vocab = V;
    blocks[0].embed.table = w_tok;
    blocks[0].embed.has_norm = 0;
    blocks[0].embed.norm = {-1, 0, 0.0, 1e-6};

    for (int l = 0; l < layers; ++l) {
      const std::string pfx = "L" + std::to_string(l) + ".";
      const uint32_t sbase = 1000u + uint32_t(l) * 100u;
      const int32_t wn_a = add_norm(pfx + "attn.norm", H, 0.9f + 0.05f * float(l));
      const int32_t wq = add_bf16(pfx + "attn.q", NH * HD, H, sbase + 1u);
      const int32_t wk = add_bf16(pfx + "attn.k", NKV * HD, H, sbase + 2u);
      const int32_t wv = add_bf16(pfx + "attn.v", NKV * HD, H, sbase + 3u);
      const int32_t wo = add_bf16(pfx + "attn.o", H, NH * HD, sbase + 4u);
      const int32_t wn_m = add_norm(pfx + "mlp.norm", H, 1.0f + 0.04f * float(l));
      const int32_t wg = add_q4k(pfx + "mlp.gate", I, H, sbase + 5u);
      const int32_t wu = add_q4k(pfx + "mlp.up", I, H, sbase + 6u);
      const int32_t wd = add_q4k(pfx + "mlp.down", H, I, sbase + 7u);

      flyx_state& st = states[size_t(l)];
      st.kind = FLYX_STATE_KV;
      st.draft = 0;
      st.layers = 1;
      st.n_kv = NKV;
      st.head_dim = HD;
      st.window = 0;

      flyx_block& ba = blocks[size_t(1 + 2 * l)];
      ba.kind = FLYX_BLOCK_ATTN;
      ba.attn.hidden = H;
      ba.attn.n_heads = NH;
      ba.attn.n_kv = NKV;
      ba.attn.head_dim = HD;
      ba.attn.rot_dim = HD;
      ba.attn.gate = FLYX_GATE_NONE;
      ba.attn.theta = 10000.0;
      ba.attn.norm = {wn_a, 0, 0.0, 1e-6};
      ba.attn.q_norm = {-1, 0, 0.0, 1e-6};
      ba.attn.k_norm = {-1, 0, 0.0, 1e-6};
      ba.attn.post_norm = {-1, 0, 0.0, 1e-6};
      ba.attn.q = wq;
      ba.attn.k = wk;
      ba.attn.v = wv;
      ba.attn.o = wo;
      ba.attn.kv = l;
      ba.attn.q_b = ba.attn.k_b = ba.attn.v_b = ba.attn.o_b = ba.attn.sinks = -1;
      ba.attn.gate_w = -1;
      ba.attn.index_q = ba.attn.index_k = ba.attn.index_state = ba.attn.index_w = -1;
      ba.attn.index_q_norm = {-1, 0, 0.0, 1e-6};
      ba.attn.index_k_norm = {-1, 0, 0.0, 1e-6};
      ba.attn.index_q_in = {0, -1, -1, 0, 0.0, 1e-6};
      ba.attn.index_k_out = {0, -1, -1, 0, 0.0, 1e-6};

      flyx_block& bm = blocks[size_t(2 + 2 * l)];
      bm.kind = FLYX_BLOCK_MLP;
      bm.mlp.hidden = H;
      bm.mlp.inter = I;
      bm.mlp.norm = {wn_m, 0, 0.0, 1e-6};
      bm.mlp.gate = wg;
      bm.mlp.up = wu;
      bm.mlp.down = wd;
      bm.mlp.act = FLYX_MOE_SWIGLU;
      bm.mlp.post_norm = {-1, 0, 0.0, 1e-6};
      bm.mlp.per_layer_norm = {-1, 0, 0.0, 1e-6};
      bm.mlp.out_scale = -1;
      bm.mlp.per_layer_input = bm.mlp.per_layer_index = bm.mlp.per_layer_gate = bm.mlp.per_layer_proj = -1;
    }

    flyx_block& bh = blocks.back();
    bh.kind = FLYX_BLOCK_HEAD;
    bh.head.hidden = H;
    bh.head.vocab = V;
    bh.head.norm = {w_head_norm, 0, 0.0, 1e-6};
    bh.head.w = w_tok;
    bh.head.vocab_out = V;

    for (int bi = 0; bi < int(blocks.size()); ++bi) round_nodes.push_back({FLYX_NODE_RUN, bi, 0, 0});
    round_nodes.push_back({FLYX_NODE_ACCEPT, -1, 0, 0});
    round_nodes.push_back({FLYX_NODE_COMMIT, -1, 0, 0});

    desc.hidden = H;
    desc.vocab = V;
    desc.n_weights = int32_t(weights.size());
    desc.weights = weights.data();
    desc.n_states = int32_t(states.size());
    desc.states = states.data();
    desc.n_blocks = int32_t(blocks.size());
    desc.blocks = blocks.data();
  }

  flyx::interfaces::ResourceManifest make_manifest() const {
    using namespace flyx::interfaces;
    ResourceManifest man;
    auto add_obj = [&](const std::string& name, ObjectKind kind, OwnerKind ok, int idx, uint64_t bytes) {
      ResourceObject o;
      o.name = name;
      o.kind = kind;
      o.owner = {ok, idx};
      o.bytes = bytes;
      return man.add_object(o);
    };
    const int emb_oid = add_obj("embed", ObjectKind::embed_weights, OwnerKind::model, 0, 256ull << 10);
    std::vector<int> layer_oids;
    for (int l = 0; l < n_layers; ++l) {
      layer_oids.push_back(add_obj("L" + std::to_string(l) + ".dense", ObjectKind::dense_weights, OwnerKind::layer, l,
                                   512ull << 10));
    }
    const int head_oid = add_obj("head", ObjectKind::head_weights, OwnerKind::model, 1, 256ull << 10);
    ResourceStep s_emb;
    s_emb.kind = StepKind::embed;
    s_emb.name = "embed";
    s_emb.uses.push_back({emb_oid, 0, 256ull << 10, Access::read, 0, 0, 0, 0});
    man.steps.push_back(std::move(s_emb));
    for (int l = 0; l < n_layers; ++l) {
      ResourceStep sl;
      sl.kind = StepKind::layer;
      sl.name = "L" + std::to_string(l);
      sl.visit = l;
      sl.physical_layer = l;
      sl.uses.push_back({layer_oids[size_t(l)], 0, 512ull << 10, Access::read, 0, 0, 0, 0});
      man.steps.push_back(std::move(sl));
    }
    ResourceStep s_head;
    s_head.kind = StepKind::head;
    s_head.name = "head";
    s_head.uses.push_back({head_oid, 0, 256ull << 10, Access::read, 0, 0, 0, 0});
    man.steps.push_back(std::move(s_head));
    man.visits = n_layers;
    return man;
  }
};

struct TinyDenseRuntime {
  const flyx_backend_api* api = flyx_backend_get_api();
  flyx_bmodel* m = nullptr;
  flyx_plan* rd = nullptr;
  flyx::interfaces::ResourceManifest man;
  std::vector<uint64_t> cpu_mlp_bytes;
  bool whole_layers = false;  // set before opening: the ring carries each layer in one part

  void check_ok(int rc) const {
    if (rc != 0) throw std::runtime_error(api->last_error ? api->last_error() : "backend error");
  }

  void open_and_materialize(const TinyDenseQ4KFixture& fx, const char* opt_str) {
    flyx_open_options opts{};
    opts.max_ctx = 64;
    opts.options = opt_str;
    check_ok(api->open(&fx.desc, &opts, &m));
    man = fx.make_manifest();

    // Reserve with all-resident prefill layout & large pool VA so phase-1 ring spans and relocation offsets always fit.
    flyx::plan::WalkPlan wp = flyx::plan::floor_plan(man);
    wp.keep.assign(man.objects.size(), flyx::plan::Keep::resident);
    wp.ownership.assign(man.objects.size(), flyx::plan::OwnershipPolicy::keep_host_for_streaming);
    wp.host_pageable.assign(man.objects.size(), 0);
    const auto wr0 = flyx::plan::walk(man, wp);
    EXPECT(wr0.valid);
    flyx::interfaces::ManifestRequest req{};
    req.phase = flyx::interfaces::ManifestPhase::prefill;
    req.rows = req.pass_rows = 4;
    auto flat_p3 = flyx::plan::flatten_resource_plan(man, wr0, req, 0, nullptr, &wp);
    std::vector<uint64_t> probed(man.objects.size(), 0);
    flyx_res_layout res_p3 = flat_p3.make_layout();
    res_p3.device_pool_va_bytes = std::max<uint64_t>(res_p3.device_pool_va_bytes, 16ull << 20);
    res_p3.out_object_bytes = probed.data();
    check_ok(api->reserve_resources(m, &res_p3));
    for (size_t i = 0; i < man.objects.size(); ++i)
      if (probed[i] > 0) man.objects[i].bytes = probed[i];
    for (auto& step : man.steps)
      for (auto& u : step.uses)
        if (u.object >= 0 && size_t(u.object) < probed.size() && probed[size_t(u.object)] > 0)
          u.bytes = probed[size_t(u.object)];

    const auto wr2 = flyx::plan::walk(man, wp);
    EXPECT(wr2.valid);
    auto flat_p2 = flyx::plan::flatten_resource_plan(man, wr2, req, 0, nullptr, &wp);
    cpu_mlp_bytes.assign(man.objects.size(), 0);
    flyx_res_layout lay_p2 = flat_p2.make_layout();
    lay_p2.device_pool_va_bytes = std::max<uint64_t>(lay_p2.device_pool_va_bytes, 16ull << 20);
    lay_p2.out_object_cpu_mlp_bytes = cpu_mlp_bytes.data();
    std::vector<uint64_t> lead_bytes(man.objects.size(), 0);
    lay_p2.out_object_lead_bytes = lead_bytes.data();
    check_ok(api->place_weights(m, &lay_p2));
    for (auto& o : man.objects) {
      const bool layer = o.kind == flyx::interfaces::ObjectKind::dense_weights && o.owner.index >= 0;
      EXPECT((lead_bytes[size_t(o.id)] > 0 && lead_bytes[size_t(o.id)] < o.bytes) == layer);
      o.lead_bytes = whole_layers ? 0 : lead_bytes[size_t(o.id)];
    }
    if (whole_layers)
      for (DenseObject& obj : m->paged_weights->dense_objs) obj.lead_blocks = obj.lead_bytes = 0;

    flyx_program prog{};
    prog.phase = FLYX_PHASE_ROUND;
    prog.max_rows = 1;
    prog.n_nodes = int32_t(fx.round_nodes.size());
    prog.nodes = fx.round_nodes.data();
    check_ok(api->lower(m, &prog, &rd));
  }

  int publish_decode_rc(const std::vector<flyx::plan::Keep>& layer_keep,
                        const std::vector<int32_t>& layer_compute,
                        uint64_t extra_ring_offset = 0,
                        uint64_t device_budget_bytes = 0) {
    using namespace flyx::plan;
    WalkPlan wp = floor_plan(man);
    wp.keep.assign(man.objects.size(), Keep::resident);
    wp.ownership.assign(man.objects.size(), OwnershipPolicy::keep_host_for_streaming);
    wp.host_pageable.assign(man.objects.size(), 0);
    wp.compute_target.assign(man.objects.size(), FLYX_RES_COMPUTE_GPU);
    RingSlots ring;
    PoolLayoutRequest lreq;
    for (const auto& o : man.objects) {
      const size_t id = size_t(o.id);
      if (o.kind == flyx::interfaces::ObjectKind::dense_weights && o.owner.index >= 0 &&
          size_t(o.owner.index) < layer_keep.size()) {
        wp.keep[id] = layer_keep[size_t(o.owner.index)];
        wp.compute_target[id] = layer_compute[size_t(o.owner.index)];
        if (wp.keep[id] == Keep::streamed) {
          (void)ring.take(o.bytes, o.lead_bytes);
        } else if (wp.keep[id] == Keep::host_read && wp.compute_target[id] == FLYX_RES_COMPUTE_CPU) {
          (void)ring.take(o.bytes - std::min(o.bytes, cpu_mlp_bytes[id]), o.lead_bytes);
        }
      }
      if (wp.keep[id] == Keep::resident && o.bytes > 0) lreq.objects.push_back(o.id);
    }
    const WalkResult wr = walk(man, wp);
    EXPECT(wr.valid);
    const PoolLayout dec_layout = build_pool_layout(man, lreq);
    EXPECT(dec_layout.valid);
    StreamArenaPlan arena;
    arena.arena_bytes = ring.bytes();
    const uint64_t base_off = (dec_layout.end_bytes + kPoolSlotAlignment - 1) & ~(kPoolSlotAlignment - 1);
    arena.move_to(base_off + extra_ring_offset);
    flyx::interfaces::ManifestRequest req{};
    req.phase = flyx::interfaces::ManifestPhase::decode;
    req.rows = req.pass_rows = 1;
    auto flat_dec = flatten_resource_plan(man, wr, req, 0, nullptr, &wp, &arena, &dec_layout, &dec_layout);
    flat_dec.header.device_budget_bytes = device_budget_bytes;
    return api->enter_decode(m, flat_dec.c_pass());
  }

  void publish_decode(const std::vector<flyx::plan::Keep>& layer_keep,
                      const std::vector<int32_t>& layer_compute,
                      uint64_t extra_ring_offset = 0) {
    check_ok(publish_decode_rc(layer_keep, layer_compute, extra_ring_offset, 0));
  }

  struct DecodeRun {
    std::vector<int32_t> tokens;
    std::vector<float> last_logits;
    flyx_graph_stats stats{};
    size_t seg_count = 0;
    bool has_eager_mlp_seg = false;
  };

  DecodeRun run_rounds(int n_rounds, float temperature, uint64_t seed) {
    flyx_seq* raw = nullptr;
    check_ok(api->seq_new(m, 32, &raw));
    std::unique_ptr<flyx_seq, decltype(api->seq_free)> seq(raw, api->seq_free);
    DecodeRun out;
    out.last_logits.resize(TinyDenseQ4KFixture::V, 0.f);
    for (int step = 0; step < n_rounds; ++step) {
      flyx_gen_params gen{};
      gen.temperature = temperature;
      gen.top_p = 1.f;
      gen.top_k = temperature > 0.f ? 8 : 0;
      gen.seed = seed;
      gen.limit = 32;
      flyx_round_result rr{};
      check_ok(api->launch(rd, seq.get(), &gen));
      check_ok(api->read(seq.get(), &rr));
      EXPECT(rr.n_tokens == 1);
      out.tokens.push_back(rr.tokens[0]);
      if (step + 1 == n_rounds) check_ok(api->logits(seq.get(), 0, out.last_logits.data()));
    }
    check_ok(api->graph_stats(seq.get(), &out.stats));
    if (!seq->graph.empty()) {
      const auto& rg = seq->graph.begin()->second;
      out.seg_count = rg.segs.size();
      for (const auto& sg : rg.segs) out.has_eager_mlp_seg = out.has_eager_mlp_seg || sg.eager_cpu_mlp;
    }
    return out;
  }

  ~TinyDenseRuntime() {
    if (rd) api->plan_free(rd);
    if (m) api->close(m);
  }
};

}  // namespace

// End-to-end pure streamed decode-dense-ring segmented CUDA graphs (K = 1, K = 2, all 3 layers streamed, each copied in
// two parts or whole): verifies from_graph > 0, without_graph == 0, exact segment count, 0-ULP greedy and fixed-seed
// sampled parity against both graphs=0 (eager ring) and 100%-resident execution, plus dry seq_size() /
// count_round_graphs() while paged_streamed_dense_decode == true.
static void test_decode_dense_ring_segmented_graphs_parity() {
  if (!flyx::cuda::vmm_supported()) return;
  using flyx::plan::Keep;
  TinyDenseQ4KFixture fx(3);

  for (const bool whole : {false, true}) {
    TinyDenseRuntime graphed, eager;
    graphed.whole_layers = eager.whole_layers = whole;
    graphed.open_and_materialize(fx, "moe_situ=exact");
    eager.open_and_materialize(fx, "graphs=0,moe_situ=exact");

    const std::vector<int32_t> all_gpu(3, FLYX_RES_COMPUTE_GPU);
    // Resident baseline (graphs=1).
    graphed.publish_decode({Keep::resident, Keep::resident, Keep::resident}, all_gpu);
    EXPECT(!graphed.m->paged_streamed_dense_decode);
    const auto res_greedy = graphed.run_rounds(4, 0.f, 0);
    const auto res_sampled = graphed.run_rounds(4, 0.8f, 42ull);
    EXPECT(res_greedy.stats.from_graph == 4 && res_greedy.stats.without_graph == 0 && res_greedy.seg_count == 0);

    struct Case {
      std::vector<Keep> keeps;
      size_t expect_segs;
    };
    const Case cases[] = {
        {{Keep::resident, Keep::streamed, Keep::resident}, whole ? 2u : 3u},  // K = 1
        {{Keep::streamed, Keep::resident, Keep::streamed}, whole ? 3u : 6u},  // K = 2
        {{Keep::streamed, Keep::streamed, Keep::streamed}, whole ? 4u : 7u},  // all 3 streamed
    };

    for (const Case& c : cases) {
      graphed.publish_decode(c.keeps, all_gpu);
      eager.publish_decode(c.keeps, all_gpu);
      EXPECT(graphed.m->paged_streamed_dense_decode && !graphed.m->paged_any_cpu_dense_decode);
      EXPECT(graphed.m->rounds_capture(FLYX_ROUND_GRAPHS_OWN));

      // Verify seq_size() -> count_round_graphs() -> flat_round_graph_size() succeeds while dense_ring is active.
      {
        flyx_seq_layout lay{};
        lay.max_ctx = 32;
        lay.device_positions = 32;
        lay.method = FLYX_KV_READ_ALL;
        lay.paged_kv = FLYX_PAGED_KV_OFF;
        flyx_seq_size sz{};
        graphed.check_ok(graphed.api->seq_size(graphed.m, &lay, &sz));
        EXPECT(sz.graph_device > 0);
      }

      const auto g_greedy = graphed.run_rounds(4, 0.f, 0);
      const auto e_greedy = eager.run_rounds(4, 0.f, 0);
      EXPECT(g_greedy.stats.from_graph == 4 && g_greedy.stats.without_graph == 0);
      EXPECT(g_greedy.seg_count == c.expect_segs && !g_greedy.has_eager_mlp_seg);
      EXPECT(e_greedy.stats.from_graph == 0 && e_greedy.stats.without_graph == 4);
      EXPECT(g_greedy.tokens == e_greedy.tokens && g_greedy.tokens == res_greedy.tokens);
      EXPECT(std::memcmp(g_greedy.last_logits.data(), e_greedy.last_logits.data(),
                         g_greedy.last_logits.size() * sizeof(float)) == 0);
      EXPECT(std::memcmp(g_greedy.last_logits.data(), res_greedy.last_logits.data(),
                         g_greedy.last_logits.size() * sizeof(float)) == 0);

      const auto g_sampled = graphed.run_rounds(4, 0.8f, 42ull);
      const auto e_sampled = eager.run_rounds(4, 0.8f, 42ull);
      EXPECT(g_sampled.stats.from_graph == 4 && g_sampled.stats.without_graph == 0);
      EXPECT(g_sampled.seg_count == c.expect_segs);
      EXPECT(g_sampled.tokens == e_sampled.tokens && g_sampled.tokens == res_sampled.tokens);
      EXPECT(std::memcmp(g_sampled.last_logits.data(), e_sampled.last_logits.data(),
                         g_sampled.last_logits.size() * sizeof(float)) == 0);
    }
  }
}

// End-to-end cpu_split + streamed dense decode with segmented CUDA graphs: Layer 0 resident, Layer 1 cpu_split
// (Attn rides ring, Q4_K SwiGLU MLP executes eagerly via DenseCpuMlpRuntime), Layer 2 streamed. Verifies eager MLP
// segment cut + graphed resident/attention segments, from_graph > 0, without_graph == 0, and 0-ULP parity vs graphs=0.
static void test_decode_dense_ring_cpu_split_segmented_graphs_parity() {
  if (!flyx::cuda::vmm_supported()) return;
  using flyx::plan::Keep;
  TinyDenseQ4KFixture fx(3);

  TinyDenseRuntime graphed, eager;
  graphed.open_and_materialize(fx, "moe_situ=exact");
  eager.open_and_materialize(fx, "graphs=0,moe_situ=exact");

  const std::vector<Keep> keeps = {Keep::resident, Keep::host_read, Keep::streamed};
  const std::vector<int32_t> targets = {FLYX_RES_COMPUTE_GPU, FLYX_RES_COMPUTE_CPU, FLYX_RES_COMPUTE_GPU};
  graphed.publish_decode(keeps, targets);
  eager.publish_decode(keeps, targets);
  EXPECT(graphed.m->paged_streamed_dense_decode && graphed.m->paged_any_cpu_dense_decode);
  EXPECT(graphed.m->rounds_capture(FLYX_ROUND_GRAPHS_OWN));

  const auto g_greedy = graphed.run_rounds(4, 0.f, 0);
  const auto e_greedy = eager.run_rounds(4, 0.f, 0);
  // Segments: [Embed, L0], [L1.attn], [L1.mlp eager], [L2.attn], [L2.mlp, Head, Accept, Commit, copy_ring].
  EXPECT(g_greedy.stats.from_graph == 4 && g_greedy.stats.without_graph == 0);
  EXPECT(g_greedy.seg_count == 5 && g_greedy.has_eager_mlp_seg);
  EXPECT(g_greedy.tokens == e_greedy.tokens);
  EXPECT(std::memcmp(g_greedy.last_logits.data(), e_greedy.last_logits.data(),
                     g_greedy.last_logits.size() * sizeof(float)) == 0);

  const auto g_sampled = graphed.run_rounds(4, 0.8f, 99ull);
  const auto e_sampled = eager.run_rounds(4, 0.8f, 99ull);
  EXPECT(g_sampled.stats.from_graph == 4 && g_sampled.stats.without_graph == 0);
  EXPECT(g_sampled.tokens == e_sampled.tokens);
  EXPECT(std::memcmp(g_sampled.last_logits.data(), e_sampled.last_logits.data(),
                     g_sampled.last_logits.size() * sizeof(float)) == 0);
}

// Ring VA relocation (shifting decode_ring_span().ptr while dense_objs residency stays identical) MUST bump
// opened_epoch (decode_sig_changed) so cached segmented graphs are evicted and recaptured cleanly at the new ring VA.
static void test_decode_dense_ring_relocation_bumps_opened_epoch() {
  if (!flyx::cuda::vmm_supported()) return;
  using flyx::plan::Keep;
  TinyDenseQ4KFixture fx(2);

  TinyDenseRuntime rt, eager;
  rt.open_and_materialize(fx, "moe_situ=exact");
  eager.open_and_materialize(fx, "graphs=0,moe_situ=exact");

  const std::vector<Keep> keeps = {Keep::resident, Keep::streamed};
  const std::vector<int32_t> all_gpu(2, FLYX_RES_COMPUTE_GPU);
  rt.publish_decode(keeps, all_gpu, /*extra_ring_offset=*/0);
  eager.publish_decode(keeps, all_gpu, /*extra_ring_offset=*/0);
  EXPECT(rt.m->paged_streamed_dense_decode);
  const uint8_t* const base0 = rt.m->paged_weights->dense_ring.base;
  EXPECT(base0 != nullptr);

  auto make_seq = [](TinyDenseRuntime& r) {
    flyx_seq* raw = nullptr;
    r.check_ok(r.api->seq_new(r.m, 32, &raw));
    return std::unique_ptr<flyx_seq, decltype(r.api->seq_free)>(raw, r.api->seq_free);
  };
  auto seq = make_seq(rt);
  auto eseq = make_seq(eager);

  auto launch_one = [](TinyDenseRuntime& r, flyx_seq* s, std::vector<float>* logits_out) {
    flyx_gen_params gen{};
    gen.top_p = 1.f;
    gen.limit = 32;
    flyx_round_result rr{};
    r.check_ok(r.api->launch(r.rd, s, &gen));
    r.check_ok(r.api->read(s, &rr));
    if (logits_out) {
      logits_out->assign(TinyDenseQ4KFixture::V, 0.f);
      r.check_ok(r.api->logits(s, 0, logits_out->data()));
    }
    return rr.tokens[0];
  };

  std::vector<float> logits0, e_logits0;
  const int32_t tok0 = launch_one(rt, seq.get(), &logits0);
  const int32_t e_tok0 = launch_one(eager, eseq.get(), &e_logits0);
  flyx_graph_stats gs0{};
  rt.check_ok(rt.api->graph_stats(seq.get(), &gs0));
  EXPECT(gs0.captured == 1 && gs0.from_graph == 1 && gs0.without_graph == 0);
  EXPECT(tok0 == e_tok0 && std::memcmp(logits0.data(), e_logits0.data(), logits0.size() * sizeof(float)) == 0);
  const uint64_t ep0 = rt.m->opened_epoch.load(std::memory_order_relaxed);

  // Re-publish identical plan with same offset: opened_epoch must stay steady (no spurious recapture).
  rt.publish_decode(keeps, all_gpu, /*extra_ring_offset=*/0);
  EXPECT(rt.m->paged_weights->dense_ring.base == base0);
  EXPECT(rt.m->opened_epoch.load(std::memory_order_relaxed) == ep0);

  // Re-publish identical residency with shifted ring offset (+4096 B): MUST bump opened_epoch and recapture
  // on the very next round (without rewinding seq, so restart_gen stays constant and opened_epoch alone fires).
  rt.publish_decode(keeps, all_gpu, /*extra_ring_offset=*/4096);
  EXPECT(rt.m->paged_weights->dense_ring.base == base0 + 4096);
  EXPECT(rt.m->opened_epoch.load(std::memory_order_relaxed) == ep0 + 1);

  std::vector<float> logits1, e_logits1;
  const int32_t tok1 = launch_one(rt, seq.get(), &logits1);
  const int32_t e_tok1 = launch_one(eager, eseq.get(), &e_logits1);
  flyx_graph_stats gs1{};
  rt.check_ok(rt.api->graph_stats(seq.get(), &gs1));
  EXPECT(gs1.captured == 2 && gs1.from_graph == 2 && gs1.without_graph == 0);
  EXPECT(tok1 == e_tok1 && std::memcmp(logits1.data(), e_logits1.data(), logits1.size() * sizeof(float)) == 0);

  // Failed publish after release_pageable_stage() quiesced the ring (device_budget_bytes = 1 -> FLYX_ERR_OOM):
  // MUST re-arm the surviving decode plan's dense ring so subsequent rounds and seq_size() still succeed cleanly.
  const int fail_rc = rt.publish_decode_rc({Keep::streamed, Keep::streamed}, all_gpu, /*extra_ring_offset=*/0,
                                           /*device_budget_bytes=*/1);
  EXPECT(fail_rc != 0);
  EXPECT(rt.m->paged_streamed_dense_decode && rt.m->paged_weights->dense_ring.base == base0 + 4096);
  {
    flyx_seq_layout lay{};
    lay.max_ctx = 32;
    lay.device_positions = 32;
    lay.method = FLYX_KV_READ_ALL;
    lay.paged_kv = FLYX_PAGED_KV_OFF;
    flyx_seq_size sz{};
    rt.check_ok(rt.api->seq_size(rt.m, &lay, &sz));
    EXPECT(sz.graph_device > 0);
  }
  std::vector<float> logits2, e_logits2;
  const int32_t tok2 = launch_one(rt, seq.get(), &logits2);
  const int32_t e_tok2 = launch_one(eager, eseq.get(), &e_logits2);
  flyx_graph_stats gs2{};
  rt.check_ok(rt.api->graph_stats(seq.get(), &gs2));
  EXPECT(gs2.from_graph == 3 && gs2.without_graph == 0);
  EXPECT(tok2 == e_tok2 && std::memcmp(logits2.data(), e_logits2.data(), logits2.size() * sizeof(float)) == 0);
}

// End-to-end coverage of segmented decode-dense-ring CUDA graphs under:
//  1) in_flight == 2 pipelining (two rounds queued concurrently on one stream),
//  2) 2-sequence launch_batch serial fallback,
//  3) fusion=0 (Gate 2) with cpu_split + streamed dense decode,
//  4) L = 1 cpu_split make_graph_room fit after load-time single-graph count_round_graphs().
static void test_decode_dense_ring_segmented_pipeline_batch_fusion_and_room() {
  if (!flyx::cuda::vmm_supported()) return;
  using flyx::plan::Keep;

  // 1) in_flight == 2 pipelining + 2) 2-sequence launch_batch serial fallback on 3-layer streamed model.
  {
    TinyDenseQ4KFixture fx(3);
    TinyDenseRuntime graphed, eager;
    graphed.open_and_materialize(fx, "moe_situ=exact");
    eager.open_and_materialize(fx, "graphs=0,moe_situ=exact");

    const std::vector<Keep> keeps = {Keep::streamed, Keep::resident, Keep::streamed};
    const std::vector<int32_t> all_gpu(3, FLYX_RES_COMPUTE_GPU);
    graphed.publish_decode(keeps, all_gpu);
    eager.publish_decode(keeps, all_gpu);

    // 1) in_flight == 2 steady-state pipelining (4 rounds: launch 0, launch 1, read 0, launch 2, read 1, ...).
    {
      const auto ref = eager.run_rounds(4, 0.f, 0);
      flyx_seq* raw = nullptr;
      graphed.check_ok(graphed.api->seq_new(graphed.m, 32, &raw));
      std::unique_ptr<flyx_seq, decltype(graphed.api->seq_free)> seq(raw, graphed.api->seq_free);
      flyx_gen_params gen{};
      gen.top_p = 1.f;
      gen.limit = 32;
      std::vector<int32_t> pipe_toks;
      graphed.check_ok(graphed.api->launch(graphed.rd, seq.get(), &gen));
      for (int step = 0; step < 4; ++step) {
        if (step + 1 < 4) graphed.check_ok(graphed.api->launch(graphed.rd, seq.get(), &gen));
        flyx_round_result rr{};
        graphed.check_ok(graphed.api->read(seq.get(), &rr));
        EXPECT(rr.n_tokens == 1);
        pipe_toks.push_back(rr.tokens[0]);
      }
      std::vector<float> pipe_logits(TinyDenseQ4KFixture::V, 0.f);
      graphed.check_ok(graphed.api->logits(seq.get(), 0, pipe_logits.data()));
      flyx_graph_stats gs{};
      graphed.check_ok(graphed.api->graph_stats(seq.get(), &gs));
      EXPECT(gs.from_graph == 4 && gs.without_graph == 0);
      EXPECT(pipe_toks == ref.tokens);
      EXPECT(std::memcmp(pipe_logits.data(), ref.last_logits.data(), pipe_logits.size() * sizeof(float)) == 0);
    }

    // 2) 2-sequence launch_batch serial fallback (distinct seeds across 4 rounds).
    {
      auto run_batch2 = [](TinyDenseRuntime& rt, std::vector<int32_t>* out_a, std::vector<int32_t>* out_b,
                           std::vector<float>* log_a, std::vector<float>* log_b, flyx_graph_stats* st_a,
                           flyx_graph_stats* st_b) {
        flyx_seq *ra = nullptr, *rb = nullptr;
        rt.check_ok(rt.api->seq_new(rt.m, 32, &ra));
        rt.check_ok(rt.api->seq_new(rt.m, 32, &rb));
        std::unique_ptr<flyx_seq, decltype(rt.api->seq_free)> sa(ra, rt.api->seq_free);
        std::unique_ptr<flyx_seq, decltype(rt.api->seq_free)> sb(rb, rt.api->seq_free);
        flyx_gen_params ga{}, gb{};
        ga.temperature = 0.8f;
        ga.top_p = 1.f;
        ga.top_k = 8;
        ga.seed = 101ull;
        ga.limit = 32;
        gb = ga;
        gb.seed = 202ull;
        flyx_plan* plans[2] = {rt.rd, rt.rd};
        flyx_seq* seqs[2] = {sa.get(), sb.get()};
        const flyx_gen_params* gens[2] = {&ga, &gb};
        for (int step = 0; step < 4; ++step) {
          rt.check_ok(rt.api->launch_batch(plans, seqs, gens, 2));
          flyx_round_result rra{}, rrb{};
          rt.check_ok(rt.api->read(sa.get(), &rra));
          rt.check_ok(rt.api->read(sb.get(), &rrb));
          out_a->push_back(rra.tokens[0]);
          out_b->push_back(rrb.tokens[0]);
        }
        log_a->assign(TinyDenseQ4KFixture::V, 0.f);
        log_b->assign(TinyDenseQ4KFixture::V, 0.f);
        rt.check_ok(rt.api->logits(sa.get(), 0, log_a->data()));
        rt.check_ok(rt.api->logits(sb.get(), 0, log_b->data()));
        rt.check_ok(rt.api->graph_stats(sa.get(), st_a));
        rt.check_ok(rt.api->graph_stats(sb.get(), st_b));
      };
      std::vector<int32_t> ga_t, gb_t, ea_t, eb_t;
      std::vector<float> ga_l, gb_l, ea_l, eb_l;
      flyx_graph_stats ga_s{}, gb_s{}, ea_s{}, eb_s{};
      run_batch2(graphed, &ga_t, &gb_t, &ga_l, &gb_l, &ga_s, &gb_s);
      run_batch2(eager, &ea_t, &eb_t, &ea_l, &eb_l, &ea_s, &eb_s);
      EXPECT(ga_s.from_graph == 4 && ga_s.without_graph == 0);
      EXPECT(gb_s.from_graph == 4 && gb_s.without_graph == 0);
      EXPECT(ga_t == ea_t && gb_t == eb_t);
      EXPECT(std::memcmp(ga_l.data(), ea_l.data(), ga_l.size() * sizeof(float)) == 0);
      EXPECT(std::memcmp(gb_l.data(), eb_l.data(), gb_l.size() * sizeof(float)) == 0);
    }
  }

  // 3) fusion=0 (Gate 2) with cpu_split + streamed dense decode.
  {
    TinyDenseQ4KFixture fx(3);
    TinyDenseRuntime graphed, eager;
    graphed.open_and_materialize(fx, "fusion=0,moe_situ=exact");
    eager.open_and_materialize(fx, "graphs=0,fusion=0,moe_situ=exact");

    const std::vector<Keep> keeps = {Keep::resident, Keep::host_read, Keep::streamed};
    const std::vector<int32_t> targets = {FLYX_RES_COMPUTE_GPU, FLYX_RES_COMPUTE_CPU, FLYX_RES_COMPUTE_GPU};
    graphed.publish_decode(keeps, targets);
    eager.publish_decode(keeps, targets);
    EXPECT(graphed.m->paged_streamed_dense_decode && graphed.m->paged_any_cpu_dense_decode);

    const auto g_run = graphed.run_rounds(4, 0.f, 0);
    const auto e_run = eager.run_rounds(4, 0.f, 0);
    EXPECT(g_run.stats.from_graph == 4 && g_run.stats.without_graph == 0);
    EXPECT(g_run.seg_count == 5 && g_run.has_eager_mlp_seg);
    EXPECT(g_run.tokens == e_run.tokens);
    EXPECT(std::memcmp(g_run.last_logits.data(), e_run.last_logits.data(),
                       g_run.last_logits.size() * sizeof(float)) == 0);
  }

  // 4) L = 1 cpu_split make_graph_room fit: count_round_graphs() runs while 100%-resident (single graph), then
  //    Layer 0 switches to cpu_split (3 graphed segments + 1 eager MLP cut) and must fit inside graph_keep() with
  //    zero eager fallback.
  {
    TinyDenseQ4KFixture fx1(1);
    TinyDenseRuntime graphed, eager;
    graphed.open_and_materialize(fx1, "moe_situ=exact");
    eager.open_and_materialize(fx1, "graphs=0,moe_situ=exact");

    // Count whole-round single graph via seq_size() while all-resident.
    graphed.publish_decode({Keep::resident}, {FLYX_RES_COMPUTE_GPU});
    EXPECT(!graphed.m->paged_streamed_dense_decode && !graphed.m->paged_any_cpu_dense_decode);
    {
      flyx_seq_layout lay{};
      lay.max_ctx = 32;
      lay.device_positions = 32;
      lay.method = FLYX_KV_READ_ALL;
      lay.paged_kv = FLYX_PAGED_KV_OFF;
      flyx_seq_size sz{};
      graphed.check_ok(graphed.api->seq_size(graphed.m, &lay, &sz));
      EXPECT(sz.graph_device > 0);
    }

    // Switch L0 to cpu_split -> [Embed], [L0.Attn], [L0.Mlp eager], [Head+Accept+Commit+copy_ring] = 4 segments
    // (3 graphed = 2 extra segments past load-time single-graph count).
    graphed.publish_decode({Keep::host_read}, {FLYX_RES_COMPUTE_CPU});
    eager.publish_decode({Keep::host_read}, {FLYX_RES_COMPUTE_CPU});
    EXPECT(graphed.m->paged_streamed_dense_decode && graphed.m->paged_any_cpu_dense_decode);

    const auto g_run = graphed.run_rounds(4, 0.f, 0);
    const auto e_run = eager.run_rounds(4, 0.f, 0);
    EXPECT(g_run.stats.from_graph == 4 && g_run.stats.without_graph == 0);
    EXPECT(g_run.seg_count == 4 && g_run.has_eager_mlp_seg);
    EXPECT(g_run.tokens == e_run.tokens);
    EXPECT(std::memcmp(g_run.last_logits.data(), e_run.last_logits.data(),
                       g_run.last_logits.size() * sizeof(float)) == 0);
  }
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
      // The rest do not run: a case left midway may leave a stream capturing or the device faulted, and theirs would
      // fault it again, one after the other.
      std::fprintf(stderr, "UNCAUGHT in %s: %s\n", name, e.what());
      std::exit(1);
    }
  };
  run("test_page_pool_edge_cases", test_page_pool_edge_cases);
  run("test_delta_remap_and_shrink_preservation", test_delta_remap_and_shrink_preservation);
  run("test_pull_without_host_copy_throws", test_pull_without_host_copy_throws);
  run("test_final_pull_sources", test_final_pull_sources);
  run("test_stream_arena_holds_its_tail", test_stream_arena_holds_its_tail);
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
  run("test_host_backing_bounds_checked", test_host_backing_bounds_checked);
  run("test_map_mode_exclusivity", test_map_mode_exclusivity);
  run("test_granules_at_rest", test_granules_at_rest);
  run("test_pressure_reclaims_farthest_read", test_pressure_reclaims_farthest_read);
  run("test_refuses_plan_over_device_budget", test_refuses_plan_over_device_budget);
  run("test_decode_publish_trims_device_pool_after_its_bind", test_decode_publish_trims_device_pool_after_its_bind);
  run("test_pull_ahead_ring", test_pull_ahead_ring);
  run("test_finish_pass_refuses_unreleased_acquisitions", test_finish_pass_refuses_unreleased_acquisitions);
  run("test_pull_clears_dirty_on_completion", test_pull_clears_dirty_on_completion);
  run("test_pull_ahead_bounds", test_pull_ahead_bounds);
  run("test_resident_resize_preserves_contents", test_resident_resize_preserves_contents);
  run("test_pin_failure_leaves_old_plan_live", test_pin_failure_leaves_old_plan_live);
  run("test_refused_switch_keeps_session_state", test_refused_switch_keeps_session_state);
  run("test_mask_gates_resident_collection", test_mask_gates_resident_collection);
  run("test_pageable_stage_pull", test_pageable_stage_pull);
  run("test_pageable_multi_piece_stage_ahead2_and_tier_validation",
      test_pageable_multi_piece_stage_ahead2_and_tier_validation);
  run("test_pageable_guards_and_variable_size_ring", test_pageable_guards_and_variable_size_ring);
  run("test_stream_arena_multipiece_pageable_stage_ring", test_stream_arena_multipiece_pageable_stage_ring);
  run("test_stream_arena_zero_vmm_and_grow_at_publish", test_stream_arena_zero_vmm_and_grow_at_publish);
  run("test_stream_arena_coalesced_expert_copies", test_stream_arena_coalesced_expert_copies);
  run("test_stream_arena_looped_offset_reuse_and_wb_hazard", test_stream_arena_looped_offset_reuse_and_wb_hazard);
  run("test_decode_plan_streamed_refused", test_decode_plan_streamed_refused);
  run("test_expert_range_and_disjoint_pin_peak", test_expert_range_and_disjoint_pin_peak);
  run("test_stream_arena_mixed_resident_streamed_and_decode_retire",
      test_stream_arena_mixed_resident_streamed_and_decode_retire);
  run("test_stream_arena_rebind_kv_and_weights_end_to_end", test_stream_arena_rebind_kv_and_weights_end_to_end);
  run("test_drafter_context_binds_target_head", test_drafter_context_binds_target_head);
  run("test_stream_arena_overlap_guard", test_stream_arena_overlap_guard);
  run("test_stream_arena_rebind_row_pointers_and_restore", test_stream_arena_rebind_row_pointers_and_restore);
  run("test_stream_arena_row_multislice_and_host_release_sync",
      test_stream_arena_row_multislice_and_host_release_sync);
  run("test_unified_transient_arena_workspace_and_vmm_zero", test_unified_transient_arena_workspace_and_vmm_zero);
  run("test_bind_op_zeroes_only_its_own_counters", test_bind_op_zeroes_only_its_own_counters);
  run("test_direct_unaligned_row_pass_bounded_by_live_roots", test_direct_unaligned_row_pass_bounded_by_live_roots);
  run("test_decode_sim_skips_phantom_lent_row_granules", test_decode_sim_skips_phantom_lent_row_granules);
  run("test_arena_holds_a_pass_of_its_shape", test_arena_holds_a_pass_of_its_shape);
  run("test_persistent_stage_ring_and_tail_decode_preload", test_persistent_stage_ring_and_tail_decode_preload);
  run("test_tail_decode_preload_stale_dropped_before_pass", test_tail_decode_preload_stale_dropped_before_pass);
  run("test_tail_decode_preload_aborted_pass", test_tail_decode_preload_aborted_pass);
  run("test_shared_phase_pool_zero_vmm_and_high_zone_preserve",
      test_shared_phase_pool_zero_vmm_and_high_zone_preserve);
  run("test_failed_bind_forgets_unqueued_copies", test_failed_bind_forgets_unqueued_copies);
  run("test_m1_pageable_pool_and_packed_tier_arenas", test_m1_pageable_pool_and_packed_tier_arenas);
  run("test_m1_pageable_kv_writeback_stage_pull_and_reload", test_m1_pageable_kv_writeback_stage_pull_and_reload);
  run("test_m2_dual_full_seesaw_10_rounds_crc32", test_m2_dual_full_seesaw_10_rounds_crc32);
  run("test_m3_single_copy_release_on_move_and_kv_reuse", test_m3_single_copy_release_on_move_and_kv_reuse);
  run("test_p4b_inplace_decode_pool_slot_reuse", test_p4b_inplace_decode_pool_slot_reuse);
  run("test_m4_1_host_transfer_engine_wc_and_cached", test_m4_1_host_transfer_engine_wc_and_cached);
  run("test_host_transfer_low_pin_fallback", test_host_transfer_low_pin_fallback);
  run("test_host_transfer_refused_address", test_host_transfer_refused_address);
  run("test_host_transfer_lease_reentrant_and_bounded", test_host_transfer_lease_reentrant_and_bounded);
  run("test_host_transfer_ring_reuse_across_streams", test_host_transfer_ring_reuse_across_streams);
  run("test_abort_pass_commits_bounced_write_back", test_abort_pass_commits_bounced_write_back);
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
  run("test_direct_kv_holds_leave_with_their_sequence", test_direct_kv_holds_leave_with_their_sequence);
  run("test_paged_skeleton_materialize_and_parity", test_paged_skeleton_materialize_and_parity);
  run("test_paged_separate_gate_up_cpu_cold_parity", [] { test_paged_separate_gate_up(false); });
  run("test_paged_separate_gate_up_graph_swap", [] { test_paged_separate_gate_up(true); });
  run("test_lora_paged_slab_excludes_adapter_bytes", test_lora_paged_slab_excludes_adapter_bytes);
  run("test_demand_paged_resident_spans_and_vmm_demand_buf", test_demand_paged_resident_spans_and_vmm_demand_buf);
  run("test_fixed_va_retire_clears_runtime_populated", test_fixed_va_retire_clears_runtime_populated);
  run("test_tight_host_peak_caps_stage_ring_and_trims_idle_pool",
      test_tight_host_peak_caps_stage_ring_and_trims_idle_pool);
  run("test_stage_ring_headroom_and_pinned_reclaim", test_stage_ring_headroom_and_pinned_reclaim);
  run("test_abi120_device_budget_and_live_host_tier_feedback",
      test_abi120_device_budget_and_live_host_tier_feedback);
  run("test_warm_pinned_pool_retained_across_phase1", test_warm_pinned_pool_retained_across_phase1);
  run("test_prefill_publish_keeps_pass_scratch_warm", test_prefill_publish_keeps_pass_scratch_warm);
  run("test_prefill_arena_in_a_free_range", test_prefill_arena_in_a_free_range);
  run("test_decode_publish_keeps_the_prompts_arena", test_decode_publish_keeps_the_prompts_arena);
  run("test_expert_swap_publish_reuses_the_swapped_memory", test_expert_swap_publish_reuses_the_swapped_memory);
  run("test_prompt_passes_keep_the_stage_ring", test_prompt_passes_keep_the_stage_ring);
  run("test_decode_dropping_the_stage_ring_counts_its_room_once",
      test_decode_dropping_the_stage_ring_counts_its_room_once);
  run("test_new_fixed_hold_takes_the_granules_the_pool_tail_gave_back",
      test_new_fixed_hold_takes_the_granules_the_pool_tail_gave_back);
  run("test_refused_fixed_hold_after_the_pool_tail_moves_nothing",
      test_refused_fixed_hold_after_the_pool_tail_moves_nothing);
  run("test_fixed_hold_refused_after_the_move_reads_the_overwritten_slot_again",
      test_fixed_hold_refused_after_the_move_reads_the_overwritten_slot_again);
  run("test_fixed_hold_refused_after_the_tail_was_unmapped_reads_its_slots_again",
      test_fixed_hold_refused_after_the_tail_was_unmapped_reads_its_slots_again);
  run("test_fixed_hold_refused_after_an_only_copy_went_with_the_tail_is_fatal",
      test_fixed_hold_refused_after_an_only_copy_went_with_the_tail_is_fatal);
  run("test_fixed_hold_refused_after_a_move_onto_an_only_copy_is_fatal",
      test_fixed_hold_refused_after_a_move_onto_an_only_copy_is_fatal);
  run("test_fixed_hold_refused_after_a_promotion_released_its_source_is_fatal",
      test_fixed_hold_refused_after_a_promotion_released_its_source_is_fatal);
  run("test_high_zone_single_copy_d2d_pull_and_lifecycle",
      test_high_zone_single_copy_d2d_pull_and_lifecycle);
  run("test_high_zone_decode_only_weight_survives_prefill_bind",
      test_high_zone_decode_only_weight_survives_prefill_bind);
  run("test_dflash2_codebooks_bind_tells_their_place", test_dflash2_codebooks_bind_tells_their_place);
  run("test_stage1_monotonic_dual_copy_and_single_copy_pool",
      test_stage1_monotonic_dual_copy_and_single_copy_pool);
  run("test_exchange_experts_between_decode_plans", test_exchange_experts_between_decode_plans);
  run("test_decode_moves_keep_dual_copy_weights", test_decode_moves_keep_dual_copy_weights);
  run("test_expert_cache_turns_follow_one_another", test_expert_cache_turns_follow_one_another);
  run("test_expert_cache_turn_beside_a_capture", test_expert_cache_turn_beside_a_capture);
  run("test_expert_cache_beside_forks", test_expert_cache_beside_forks);
  run("test_expert_cache_seeds_single_copies", test_expert_cache_seeds_single_copies);
  run("test_resident_slot_validation", test_resident_slot_validation);
  run("test_settled_weights_stay_as_the_whole_publish_leaves_them",
      test_settled_weights_stay_as_the_whole_publish_leaves_them);
  run("test_settled_weights_fall_back_to_the_whole_publish", test_settled_weights_fall_back_to_the_whole_publish);
  run("test_settled_weights_and_a_refused_publish", test_settled_weights_and_a_refused_publish);
  run("test_async_reverse_layer_eviction_and_pageable_ring", test_async_reverse_layer_eviction_and_pageable_ring);
  run("test_final_pass_inplace_promotion", test_final_pass_inplace_promotion);
  run("test_hybrid_pool_quiesce_sleeps_immediately", test_hybrid_pool_quiesce_sleeps_immediately);
  run("test_object_va_slab_suballoc_and_grow_coalescing", test_object_va_slab_suballoc_and_grow_coalescing);
  run("test_ple_prefetch_cross_pass_double_buffer", test_ple_prefetch_cross_pass_double_buffer);
  run("test_prefill_warm_trim_target_wddm_pressure", test_prefill_warm_trim_target_wddm_pressure);
  run("test_r2_object_table_indexes_arena_resolve_and_sparse_host_release",
      test_r2_object_table_indexes_arena_resolve_and_sparse_host_release);
  run("test_object_table_weight_changes_and_totals", test_object_table_weight_changes_and_totals);
  run("test_d2h_ring_packs_jobs_in_order", test_d2h_ring_packs_jobs_in_order);
  run("test_evictions_mark_only_what_arrived", test_evictions_mark_only_what_arrived);
  run("test_paged_runtime_destructor_releases_warm_d2h_ring",
      test_paged_runtime_destructor_releases_warm_d2h_ring);
  run("test_paged_kv_sync_tracks_decode_bindings_across_prefill_rebind",
      test_paged_kv_sync_tracks_decode_bindings_across_prefill_rebind);
  run("test_post_bind_single_copy_host_pool_reclaim", test_post_bind_single_copy_host_pool_reclaim);
  run("test_drafter_kv_planes_bind_by_owner_and_rebind_at_drafter_steps",
      test_drafter_kv_planes_bind_by_owner_and_rebind_at_drafter_steps);
  run("test_decode_dense_plan_segments_partitioning", test_decode_dense_plan_segments_partitioning);
  run("test_decode_dense_ring_segmented_graphs_parity", test_decode_dense_ring_segmented_graphs_parity);
  run("test_decode_dense_ring_cpu_split_segmented_graphs_parity",
      test_decode_dense_ring_cpu_split_segmented_graphs_parity);
  run("test_decode_dense_ring_relocation_bumps_opened_epoch", test_decode_dense_ring_relocation_bumps_opened_epoch);
  run("test_decode_dense_ring_segmented_pipeline_batch_fusion_and_room",
      test_decode_dense_ring_segmented_pipeline_batch_fusion_and_room);
  {
    // Every pass these tests started took its fences from its fence program (step_executor.h), none refused.
    const flyx::cuda::paged::FencePlanTotals plans = flyx::cuda::paged::fence_plan_process_totals();
    std::printf("paged_test: fence plan: %llu passes, %llu refused\n", (unsigned long long)plans.passes,
                (unsigned long long)plans.refused);
    EXPECT(plans.passes > 0);
    EXPECT(plans.refused == 0);
  }
  if (g_failed) {
    std::fprintf(stderr, "paged_test: %d checks failed\n", g_failed);
    return 1;
  }
  std::printf("paged_test: all checks passed\n");
  return 0;
}
