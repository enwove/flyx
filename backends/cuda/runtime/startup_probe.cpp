// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CUDA backend abilities report and device timing / PCIe-HBM bandwidth probes.
#include "backends/cuda/backend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/paged_weights_state.h"

namespace flyx::cuda {

namespace {

void copy_err(char (&dst)[192], const std::string& msg) {
  std::snprintf(dst, sizeof(dst), "%s", msg.c_str());
}

struct GateHandle {
  void* raw = nullptr;
  volatile int* host = nullptr;
  const int* dev = nullptr;
  void alloc() {
    CK(cuda_alloc_pinned(&raw, 256, cudaHostAllocMapped));
    void* d = nullptr;
    CK(cudaHostGetDevicePointer(&d, raw, 0));
    host = static_cast<volatile int*>(raw);
    dev = static_cast<const int*>(d);
    *host = 1;
  }
  ~GateHandle() {
    if (host) *host = 1;
    if (raw) cudaFreeHost(raw);
  }
};

struct GateOpen {
  volatile int* host = nullptr;
  ~GateOpen() {
    if (host) *host = 1;
  }
};

}  // namespace

int backend_abilities(flyx_bmodel* m, flyx_backend_abilities* out) {
  if (!m || !out) return fail("backend_abilities: null argument");
  *out = {};
  out->prefill_launch_rows = std::min(m->prefill_launch_rows, kMaxPrefillRows);
  out->context_kept_rows = m->kept_tap_rows;
  // settle_kept runs the step on the kept rows FLYX_MAX_ROWS at a time, each chunk a read of the block's weights.
  out->context_read_rows = std::min(m->kept_tap_rows, FLYX_MAX_ROWS);
  // draft_head_pick: a head with its 1-bit copy (packed in a drafter part's tail) scores its kDraftCands best and
  // their ties exactly (a pick of more candidates, up to twice its own: answered as this all the same).
  out->draft_pick_rows = paged::plan_paged_sign_heads(m).head_ids.empty() ? 0 : kDraftCandCap;
  return 0;
}

int startup_measure_event_overhead(int32_t repeats, flyx_startup_point_result* out) {
  if (!out) return fail("startup_measure_event_overhead: null output");
  *out = {};
  if (device_lost()) return fail_device_lost();
  const int n = std::max<int>(50, repeats);
  cudaStream_t st = nullptr;
  cudaEvent_t t0 = nullptr, t1 = nullptr;
  struct Guard {
    cudaStream_t& st;
    cudaEvent_t& t0;
    cudaEvent_t& t1;
    ~Guard() {
      if (st && !device_lost()) (void)cudaStreamSynchronize(st);
      if (t0) cudaEventDestroy(t0);
      if (t1) cudaEventDestroy(t1);
      if (st) cudaStreamDestroy(st);
    }
  } guard{st, t0, t1};
  try {
    CK(create_stream_flags(&st, cudaStreamNonBlocking));
    CK(create_event_flags(&t0, cudaEventDefault));
    CK(create_event_flags(&t1, cudaEventDefault));
    for (int w = 0; w < 4; ++w) {
      CK(cudaEventRecord(t0, st));
      CK(cudaEventRecord(t1, st));
      CK(cudaEventSynchronize(t1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, t0, t1));
    }
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0.0;
    for (int i = 0; i < n; ++i) {
      CK(cudaEventRecord(t0, st));
      CK(cudaEventRecord(t1, st));
      CK(cudaEventSynchronize(t1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, t0, t1));
      const double dt = std::max(0.0, double(ms));
      min_ms = std::min(min_ms, dt);
      max_ms = std::max(max_ms, dt);
    }
    out->ok = 1;
    out->min_ms = min_ms;
    out->max_ms = max_ms;
    return 0;
  } catch (const std::exception& e) {
    copy_err(out->error, e.what());
    return fail_exception(e, "startup_measure_event_overhead: ");
  }
}

int startup_measure_pcie(int32_t direction, int32_t pinned, uint64_t bytes, int32_t repeats,
                         flyx_startup_point_result* out) {
  if (!out) return fail("startup_measure_pcie: null output");
  *out = {};
  if (bytes == 0 || (direction != 0 && direction != 1 && direction != 2) || (pinned != 0 && pinned != 1)) {
    copy_err(out->error, "startup_measure_pcie: invalid argument");
    return fail(out->error);
  }
  if (device_lost()) return fail_device_lost();
  const int n = std::max<int>(3, repeats);

  void* dev = nullptr;
  void* dev2 = nullptr;
  void* pin_host = nullptr;
  cudaStream_t st = nullptr;
  cudaEvent_t t0 = nullptr, t1 = nullptr;
  struct Guard {
    void*& dev;
    void*& dev2;
    void*& pin_host;
    cudaStream_t& st;
    cudaEvent_t& t0;
    cudaEvent_t& t1;
    ~Guard() {
      if (st && !device_lost()) (void)cudaStreamSynchronize(st);
      if (t0) cudaEventDestroy(t0);
      if (t1) cudaEventDestroy(t1);
      if (st) cudaStreamDestroy(st);
      if (dev2) cudaFree(dev2);
      if (dev) cudaFree(dev);
      if (pin_host) cudaFreeHost(pin_host);
    }
  } guard{dev, dev2, pin_host, st, t0, t1};

  try {
    const bool is_d2d = (direction == 2);
    device_room(size_t(bytes) * (is_d2d ? 2u : 1u), device_reserve_floor());
    dev = device_malloc(size_t(bytes));
    if (is_d2d) dev2 = device_malloc(size_t(bytes));
    CK(create_stream_flags(&st, cudaStreamNonBlocking));
    CK(create_event_flags(&t0, cudaEventDefault));
    CK(create_event_flags(&t1, cudaEventDefault));
    CK(cudaMemsetAsync(dev, 0x3c, size_t(bytes), st));
    if (is_d2d) CK(cudaMemsetAsync(dev2, 0x5a, size_t(bytes), st));

    std::vector<uint8_t> page_host;
    void* host_ptr = nullptr;
    std::unique_ptr<GateHandle> gate;
    const bool use_gate = is_d2d || (pinned != 0);
    if (is_d2d) {
      gate = std::make_unique<GateHandle>();
      gate->alloc();
    } else if (pinned) {
      CK(cuda_alloc_pinned(&pin_host, size_t(bytes), cudaHostAllocDefault));
      std::memset(pin_host, 0x5a, size_t(bytes));
      host_ptr = pin_host;
      gate = std::make_unique<GateHandle>();
      gate->alloc();
    } else {
      page_host.assign(size_t(bytes), 0x5a);
      host_ptr = page_host.data();
    }

    const cudaMemcpyKind kind =
        is_d2d ? cudaMemcpyDeviceToDevice : ((direction == 0) ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost);
    void* dst = is_d2d ? dev2 : ((direction == 0) ? dev : host_ptr);
    const void* src = is_d2d ? dev : ((direction == 0) ? host_ptr : dev);
    CK(cudaStreamSynchronize(st));

    auto run_once = [&]() -> double {
      if (use_gate) {
        // Host-gated timing isolates DMA duration from host launch latency. Pageable transfers cannot use a
        // stream-spinning gate because CUDA's driver synchronizes on the CPU inside cudaMemcpyAsync.
        GateOpen opener{gate->host};
        *gate->host = 0;
        probe_gate(gate->dev, st);
        CK(cudaGetLastError());
        CK(cudaEventRecord(t0, st));
        CK(cudaMemcpyAsync(dst, src, size_t(bytes), kind, st));
        CK(cudaEventRecord(t1, st));
        *gate->host = 1;
        CK(cudaEventSynchronize(t1));
      } else {
        CK(cudaStreamSynchronize(st));
        CK(cudaEventRecord(t0, st));
        CK(cudaMemcpyAsync(dst, src, size_t(bytes), kind, st));
        CK(cudaEventRecord(t1, st));
        CK(cudaEventSynchronize(t1));
      }
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, t0, t1));
      return std::max(1e-5, double(ms));
    };

    (void)run_once();  // 1 warmup pass
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0.0;
    for (int i = 0; i < n; ++i) {
      const double dt = run_once();
      min_ms = std::min(min_ms, dt);
      max_ms = std::max(max_ms, dt);
    }
    out->ok = 1;
    out->min_ms = min_ms;
    out->max_ms = max_ms;
    return 0;
  } catch (const OutOfDeviceMemory& e) {
    copy_err(out->error, e.what());
    return 0;
  } catch (const std::exception& e) {
    copy_err(out->error, e.what());
    return fail_exception(e, "startup_measure_pcie: ");
  }
}

}  // namespace flyx::cuda
