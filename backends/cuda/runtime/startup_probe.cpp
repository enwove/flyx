// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// CUDA backend abilities report and device timing / PCIe-HBM bandwidth probes.
#include "backends/cuda/backend.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "flyx/gemm_tables.inc"
#include "backends/cuda/runtime/cuda_alloc.h"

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

void report_graph_widths(flyx_bmodel* m, flyx_backend_abilities& out) {
  // A streamed or CPU-expert round can capture a split graph even when it cannot capture one whole graph.
  if (!m->opt.graphs) return;
  bool eligible[FLYX_MAX_WIDE_ROWS + 1]{};
  bool captured[FLYX_MAX_WIDE_ROWS + 1]{};
  std::lock_guard lock(m->graph_mu);
  for (const auto& [plan, graph] : m->round_graphs) {
    if (plan->phase != FLYX_PHASE_ROUND) continue;
    const int rows = plan->width + 1;
    if (rows < 1 || rows > FLYX_MAX_WIDE_ROWS) continue;
    eligible[rows] = true;
    if (graph.counted && graph.bytes > 0) captured[rows] = true;
  }
  for (int rows = 1; rows <= FLYX_MAX_WIDE_ROWS; ++rows) {
    if (eligible[rows]) out.graph_widths[out.n_graph_widths++] = rows;
    if (captured[rows]) out.captured_graph_widths[out.n_captured_graph_widths++] = rows;
  }
}

void report_measurement_widths(flyx_bmodel* m, flyx_backend_abilities& out) {
  const int limit = out.prefill_launch_rows;
  if (limit <= 0) return;
  auto* end = out.prefill_widths;
  auto add = [&](int rows) {
    if (rows > 0 && rows <= limit && end != std::end(out.prefill_widths) &&
        std::find(out.prefill_widths, end, rows) == end) {
      *end++ = rows;
    }
  };
  auto add_range = [&](int32_t lo, int32_t hi) {
    hi = std::min(hi, m->prefill_launch_rows);
    if (lo > hi) return;
    add(lo);
    add(hi);
  };
  add(limit);
  for (int64_t rows = 1; rows <= limit; rows *= 2) add(int(rows));
  // Short passes can use a round kernel even if no graph was lowered for that width.
  for (int rows = 1; rows <= FLYX_MAX_ROWS; ++rows) add(rows);
  const int32_t kInf = std::numeric_limits<int32_t>::max();
  for (const Block& b : m->blocks) {
    if (const auto* g = std::get_if<GdnBlock>(&b)) {
      int round_max = 0;
      if (m->opt.fusion) {
        const auto& dims = g->gd;
        const size_t stride = size_t(dims.nv) * dims.dv * dims.dk;
        const Launch launch{nullptr, nullptr, &m->opt.kernels};
        for (int rows = 1; rows <= FLYX_MAX_ROWS; ++rows)
          if (gdn_round_fits(dims, rows, nullptr, stride, launch, g->w_out.q8_inputs())) round_max = rows;
      }
      add_range(FLYX_MAX_ROWS + 1, kInf);
      if (round_max > 0) {
        add_range(1, round_max);
        add_range(round_max + 1, 27);
      } else {
        add_range(1, 27);
      }
      add_range(28, kInf);
      add_range(1, 11);
      add_range(12, kInf);
    } else if (const auto* a = std::get_if<AttnBlock>(&b)) {
      add_range(FLYX_MAX_ROWS + 1, kInf);
      const bool is_fp8 = a->kv >= 0 && size_t(a->kv) < m->states.kv.size() && m->states.kv[a->kv].fp8();
      if (is_fp8 && !a->sinks) {
        const int sku = m->opt.kernels.tuning;
        for (const auto& r : tables::kFlashGqa) {
          if (r.sku == sku && r.nh == a->nh && r.nkv == a->nkv && r.hd == a->hd) {
            const int32_t lo = (std::max)(int32_t(FLYX_MAX_ROWS + 1), int32_t(r.row_min));
            const int32_t hi = r.row_max >= 1000000 ? kInf : int32_t(r.row_max);
            if (lo <= hi) add_range(lo, hi);
          }
        }
      }
    } else if (std::holds_alternative<RelAttnBlock>(b) || std::holds_alternative<MoeBlock>(b) ||
               std::holds_alternative<MlpBlock>(b)) {
      add_range(FLYX_MAX_ROWS + 1, kInf);
    }
  }
  for (int i = 0; i < out.n_graph_widths; ++i) add(out.graph_widths[i]);
  std::sort(out.prefill_widths, end);
  out.n_prefill_widths = int32_t(end - out.prefill_widths);
}

}  // namespace

int loaded_cold_path(const flyx_bmodel* /*m*/) {
  return FLYX_PROGRAM_COLD_AUTO;
}

int backend_abilities(flyx_bmodel* m, flyx_backend_abilities* out) try {
  if (!m || !out) return fail("backend_abilities: null argument");
  *out = {};
  if (m->can_place_dense_layers)
    out->dense_layer = {1, FLYX_PLACEMENT_LAYER_SUFFIX, 0, FLYX_PLACEMENT_NONE, FLYX_PATH_LAYER_RING};
  if (m->can_place_experts)
    out->routed_expert = {1, FLYX_PLACEMENT_EXPERT, 0, FLYX_PLACEMENT_NONE, 0};
  if (m->can_place_embed)
    out->embed = {1, FLYX_PLACEMENT_TABLE, 0, FLYX_PLACEMENT_NONE, FLYX_PATH_GPU_READS_RAM};
  const int cold = loaded_cold_path(m);
  if (cold == FLYX_PROGRAM_COLD_GPU_READS_RAM) out->routed_expert.nonresident_paths = FLYX_PATH_GPU_READS_RAM;
  if (cold == FLYX_PROGRAM_COLD_GPU_AND_CPU) out->routed_expert.nonresident_paths = FLYX_PATH_GPU_AND_CPU;
  if (cold == FLYX_PROGRAM_COLD_CPU) out->routed_expert.nonresident_paths = FLYX_PATH_CPU;
  report_prefill_widths(m, *out);
  report_graph_widths(m, *out);
  report_measurement_widths(m, *out);
  return 0;
} catch (const std::exception& e) {
  return fail(e.what());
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
    out->sample_count = n;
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
    out->sample_count = n;
    return 0;
  } catch (const OutOfDeviceMemory& e) {
    out->vram_skipped = 1;
    copy_err(out->error, e.what());
    return 0;
  } catch (const std::exception& e) {
    copy_err(out->error, e.what());
    return fail_exception(e, "startup_measure_pcie: ");
  }
}

}  // namespace flyx::cuda
