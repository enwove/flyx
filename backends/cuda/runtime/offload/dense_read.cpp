// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/dense_read.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>

#include "backends/cuda/kernels/block_layout.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "core/interfaces/atomic_file.h"

namespace flyx::cuda {
namespace {

constexpr size_t kProbeBytes = size_t(256) << 20;  // the copies the timed launches read: past any L2

// The probe's weight: the first dense MLP's gate|up run on packed weights with 8-bit inputs.
struct Shape {
  int dtype = 0, n = 0, k = 0;
};
Shape probe_shape(const std::vector<Block>& blocks) {
  for (const Block& b : blocks)
    if (const auto* mlp = std::get_if<MlpBlock>(&b); mlp && mlp->w_gu.q8_inputs()) {
      const BlockMat& w = mlp->w_gu.blk[0];
      if (blocks_layout(w.dtype).values > 0 && mlp->hidden > 0 && w.rows > 0) return {w.dtype, w.rows, mlp->hidden};
    }
  return {};
}

// Host pages the device reads where they lie, mapped as the paged weights' (vmm.h): released on every way out.
struct HostPages {
  uintptr_t va = 0;
  size_t total = 0, mapped = 0;
  std::vector<uint64_t> handles;
  HostPages(size_t bytes, int device) {
    const size_t gran = vmm::granularity(true, device);
    total = vmm::round_up(bytes, gran);
    va = vmm::reserve(total);
    for (size_t at = 0; at < total; at += gran) {
      handles.push_back(vmm::create(gran, true, device));
      vmm::check(vmm::driver().map(CUdeviceptr(va + at), gran, 0, CUmemGenericAllocationHandle(handles.back()), 0),
                 "mapping a dense read probe page");
      mapped += gran;
    }
    vmm::access(va, total, device);
  }
  ~HostPages() {
    const vmm::Driver& d = vmm::driver();
    if (mapped) (void)d.unmap(CUdeviceptr(va), mapped);
    for (const uint64_t h : handles) (void)d.release(CUmemGenericAllocationHandle(h));
    if (va) (void)d.free_va(CUdeviceptr(va), total);
  }
  uint8_t* at(size_t offset) const { return reinterpret_cast<uint8_t*>(va + offset); }
};

struct DeviceBuffer {
  void* p = nullptr;
  ~DeviceBuffer() {
    if (p) cudaFree(p);
  }
};

// The round GEMV on `copies` copies of the weight in host pages, one after another, best of three: GB/s of weights.
double measure(const Shape& s, const BackendOptions& o) {
  int device = 0, vmm_ok = 0;
  CK(cudaGetDevice(&device));
  if (vmm::driver().attribute(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, CUdevice(device)) !=
          CUDA_SUCCESS ||
      !vmm_ok)
    return 0;
  const BlockLayout l = blocks_layout(s.dtype);
  const size_t blocks = size_t(s.n) * size_t(s.k) / size_t(l.values);
  const size_t payload = (blocks * size_t(l.stride) + 255) / 256 * 256, scales = blocks * size_t(l.scales) * 2;
  const size_t one = payload + (scales + 255) / 256 * 256;
  const int copies = int(std::max<size_t>(1, kProbeBytes / one));
  HostPages pages(one * size_t(copies), device);
  CK(cudaMemset(pages.at(0), 0, pages.total));  // zero blocks: valid in every type, and the timing is the reads'

  DeviceBuffer scratch_mem, x, y;
  const size_t sb = scratch_bytes(1, s.k);
  CK(cuda_alloc_device(&scratch_mem.p, sb));
  CK(cuda_alloc_device(&x.p, size_t(s.k) * sizeof(float)));
  CK(cuda_alloc_device(&y.p, size_t(s.n) * sizeof(float)));
  CK(cudaMemset(x.p, 0, size_t(s.k) * sizeof(float)));
  const Scratch sc = scratch_in(scratch_mem.p, sb, 1, s.k);
  const Launch L{nullptr, &sc, &o.kernels};
  blocks_stage(static_cast<const float*>(x.p), s.k, s.k, 1, L, true);
  auto pass = [&] {
    for (int c = 0; c < copies; ++c) {
      BlockMat w{};
      w.data = pages.at(size_t(c) * one);
      w.scales = l.scales ? reinterpret_cast<const uint16_t*>(pages.at(size_t(c) * one + payload)) : nullptr;
      w.dtype = s.dtype;
      w.rows = s.n;
      w.q8 = true;
      gemm_blocks_staged(w, s.k, static_cast<float*>(y.p), s.n, 1, false, L);
    }
  };
  cudaEvent_t t0 = nullptr, t1 = nullptr;
  CK(cudaEventCreate(&t0));
  CK(cudaEventCreate(&t1));
  double best = 0;
  try {
    pass();  // warm: tables, clocks
    for (int i = 0; i < 3; ++i) {
      CK(cudaEventRecord(t0));
      pass();
      CK(cudaEventRecord(t1));
      CK(cudaEventSynchronize(t1));
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, t0, t1));
      if (ms > 0) best = std::max(best, double(one) * copies / (double(ms) * 1e-3) / 1e9);
    }
  } catch (...) {
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    throw;
  }
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
  return best;
}

// A short prompt's pass: more rows than a round's, so the prompt MMQ kernel, and few enough that the experts it
// routes to take a tile of rows or two each.
constexpr int kPassReadRows = 32;

// The pass probe's experts: the down projection of the model's first MoE layer whose prompt passes read the experts
// off the device in place (paged_pass_gather_layer refuses it) where the prompt MMQ kernel runs it.
struct PassShape {
  int dtype = 0, n = 0, k = 0, experts = 0, top_k = 0;
  const ExpertMat* down = nullptr;
};
PassShape pass_probe_shape(const flyx_bmodel* m) {
  for (const Block& b : m->blocks) {
    const auto* f = std::get_if<MoeBlock>(&b);
    if (!f || !f->described_experts || f->n_experts <= 0 || f->top_k <= 0 || f->inter <= 0 ||
        paged_pass_gather_layer(m, *f) || !moe_pass_mmq_weights(f->down, m->need.moe_mxfp4, m->opt.kernels))
      continue;
    if (blocks_layout(f->down.blk.dtype).values <= 0 || f->down.N <= 0) continue;
    return {f->down.blk.dtype, f->down.N, f->inter, f->n_experts, f->top_k, &f->down};
  }
  return {};
}

// The pass's down GEMM (moe_down, kPassReadRows rows) over as many experts as kProbeBytes holds in host pages, its
// pairs spread over them evenly, best of three after a warm pass: GB/s of the experts' weights it reads.
double measure_pass(const flyx_bmodel* m, const PassShape& s) {
  int device = 0, vmm_ok = 0;
  CK(cudaGetDevice(&device));
  if (vmm::driver().attribute(&vmm_ok, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, CUdevice(device)) !=
          CUDA_SUCCESS ||
      !vmm_ok)
    return 0;
  const BlockLayout l = blocks_layout(s.dtype);
  const size_t blocks = size_t(s.n) * size_t(s.k) / size_t(l.values);  // an expert's
  const size_t data = blocks * size_t(l.stride), scales = blocks * size_t(l.scales) * 2;
  const int R = kPassReadRows, K = s.top_k, M = R * K;
  const int experts = int(std::min<size_t>({size_t(s.experts), size_t(M), kProbeBytes / (data + scales)}));
  if (experts < 1) return 0;
  const size_t data_bytes = (data * size_t(experts) + 255) / 256 * 256;
  HostPages pages(data_bytes + scales * size_t(experts), device);
  CK(cudaMemset(pages.at(0), 0, pages.total));  // zero blocks: valid in every type, and the timing is the reads'
  ExpertMat w = *s.down;
  w.n_experts = experts;
  w.rs = nullptr;
  w.blk.data = pages.at(0);
  w.blk.scales = l.scales ? reinterpret_cast<const uint16_t*>(pages.at(data_bytes)) : nullptr;
  w.blk.rows = experts * s.n;

  std::vector<int> ids(static_cast<size_t>(M));
  for (int p = 0; p < M; ++p) ids[size_t(p)] = p % experts;
  const MoeStageLayout stage = moe_stage_size(m, R, /*prefill=*/true);
  const int task_room = moe_task_room(m->opt.kernels.tuning, M, experts, R);
  DeviceBuffer pairs, tasks, n_tasks, down_buf, stage_mem, act, ew, eidx, out;
  CK(cuda_alloc_device(&pairs.p, size_t(M) * sizeof(int)));
  CK(cuda_alloc_device(&tasks.p, size_t(task_room) * sizeof(MoeTask)));
  CK(cuda_alloc_device(&n_tasks.p, size_t(kMoeTaskClasses) * sizeof(int)));
  CK(cuda_alloc_device(&down_buf.p, size_t(M) * size_t(std::max(s.n, 2 * s.k)) * sizeof(float)));
  CK(cuda_alloc_device(&stage_mem.p, std::max<size_t>(stage.bytes, 256)));
  CK(cuda_alloc_device(&act.p, size_t(M) * size_t(s.k) * sizeof(float)));
  CK(cuda_alloc_device(&ew.p, size_t(M) * sizeof(float)));
  CK(cuda_alloc_device(&eidx.p, size_t(M) * sizeof(int)));
  CK(cuda_alloc_device(&out.p, size_t(R) * size_t(s.n) * sizeof(float)));
  CK(cudaMemset(act.p, 0, size_t(M) * size_t(s.k) * sizeof(float)));
  CK(cudaMemset(ew.p, 0, size_t(M) * sizeof(float)));
  CK(cudaMemcpy(eidx.p, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
  MoeScratch sc{};
  sc.pairs = static_cast<int*>(pairs.p);
  sc.tasks = static_cast<MoeTask*>(tasks.p);
  sc.n_tasks = static_cast<int*>(n_tasks.p);
  sc.down_buf = static_cast<float*>(down_buf.p);
  bind_moe_stage(sc, stage, static_cast<uint8_t*>(stage_mem.p), m, R);
  sc.max_experts = std::max(sc.max_experts, experts);
  sc.max_top_k = std::max(sc.max_top_k, K);
  const Launch L{nullptr, nullptr, &m->opt.kernels};
  auto pass = [&] {
    moe_down(static_cast<const float*>(act.p), s.k, w, static_cast<const int*>(eidx.p),
             static_cast<const float*>(ew.p), R, K, s.n, s.k, static_cast<float*>(out.p), s.n, false, &sc, L);
  };
  cudaEvent_t t0 = nullptr, t1 = nullptr;
  CK(cudaEventCreate(&t0));
  CK(cudaEventCreate(&t1));
  double best = 0;
  try {
    pass();  // warm: tables, clocks
    for (int i = 0; i < 3; ++i) {
      CK(cudaEventRecord(t0));
      pass();
      CK(cudaEventRecord(t1));
      CK(cudaEventSynchronize(t1));
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, t0, t1));
      if (ms > 0) best = std::max(best, double(data + scales) * experts / (double(ms) * 1e-3) / 1e9);
    }
  } catch (...) {
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    throw;
  }
  cudaEventDestroy(t0);
  cudaEventDestroy(t1);
  return best;
}

// A rate kept for this process and in the cache's file beside the expert path rates (<what>-v1-<key>.txt, the key
// the machine's and `shape`'s), else measured and written there.
template <class Measure>
double cached_rate(const BackendOptions& o, const char* what, const char* shape, Measure&& measure_now) {
  static std::mutex mu;
  static std::vector<std::pair<uint64_t, double>> kept;
  const uint64_t machine = expert_path_machine_key(o);
  char id[160];
  std::snprintf(id, sizeof(id), "%016llx|%s|%s", static_cast<unsigned long long>(machine), what, shape);
  const uint64_t key = machine ? expert_path_key(id) : 0;
  std::lock_guard lock(mu);
  for (const auto& [k, rate] : kept)
    if (key && k == key) return rate;
  std::filesystem::path file;
  if (key) {
    const auto folder = expert_path_folder(o.expert_path_cache);
    if (!folder.empty()) {
      char name[64];
      std::snprintf(name, sizeof(name), "%s-v1-%016llx.txt", what, static_cast<unsigned long long>(key));
      for (char* c = name; *c; ++c)
        if (*c == ' ') *c = '-';
      file = folder / name;
    }
  }
  double rate = 0;
  if (!file.empty()) {
    if (const auto text = interfaces::read_small_file(file, 4u << 10)) {
      unsigned long long file_key = 0;
      double cached = 0;
      char end = 0;
      char format[64];
      std::snprintf(format, sizeof(format), "flyx %s 1 %%llx %%lf%%c", what);
      if (std::sscanf(text->c_str(), format, &file_key, &cached, &end) == 3 && end == '\n' && file_key == key &&
          std::isfinite(cached) && cached > 0 && cached < 1e6)
        rate = cached;
    }
  }
  if (!(rate > 0)) {
    rate = measure_now();
    if (!file.empty() && rate > 0) {
      char text[128];
      std::snprintf(text, sizeof(text), "flyx %s 1 %016llx %.4f\n", what, static_cast<unsigned long long>(key), rate);
      (void)interfaces::write_file_atomic(file, text);
    }
  }
  if (key && rate > 0) kept.emplace_back(key, rate);
  return rate;
}

}  // namespace

double dense_read_rate(const std::vector<Block>& blocks, const BackendOptions& o) {
  const Shape s = probe_shape(blocks);
  if (!s.dtype) return 0;
  char shape[48];
  std::snprintf(shape, sizeof(shape), "%d|%d|%d", s.dtype, s.n, s.k);
  return cached_rate(o, "dense read", shape, [&] { return measure(s, o); });
}

double expert_pass_read_rate(const flyx_bmodel* m) {
  if (!m || !paged::has_paged_weights(m)) return 0;
  const PassShape s = pass_probe_shape(m);
  if (!s.dtype) return 0;
  char shape[64];
  std::snprintf(shape, sizeof(shape), "%d|%d|%d|%d|%d", s.dtype, s.n, s.k, s.experts, s.top_k);
  return cached_rate(m->opt, "pass read", shape, [&] { return measure_pass(m, s); });
}

}  // namespace flyx::cuda
