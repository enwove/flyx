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

// The round GEMV on `copies` copies of the weight in host pages, one after another, best of three: GB/s of weight bytes.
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

}  // namespace

double dense_read_rate(const std::vector<Block>& blocks, const BackendOptions& o) {
  const Shape s = probe_shape(blocks);
  if (!s.dtype) return 0;
  static std::mutex mu;
  static std::vector<std::pair<uint64_t, double>> kept;
  const uint64_t machine = expert_path_machine_key(o);
  char id[96];
  std::snprintf(id, sizeof(id), "%016llx|dense read|%d|%d|%d", static_cast<unsigned long long>(machine), s.dtype,
                s.n, s.k);
  const uint64_t key = machine ? expert_path_key(id) : 0;
  std::lock_guard lock(mu);
  for (const auto& [k, rate] : kept)
    if (key && k == key) return rate;
  std::filesystem::path file;
  if (key) {
    const auto folder = expert_path_folder(o.expert_path_cache);
    if (!folder.empty()) {
      char name[48];
      std::snprintf(name, sizeof(name), "dense-read-v1-%016llx.txt", static_cast<unsigned long long>(key));
      file = folder / name;
    }
  }
  double rate = 0;
  if (!file.empty()) {
    if (const auto text = interfaces::read_small_file(file, 4u << 10)) {
      unsigned long long file_key = 0;
      double cached = 0;
      char end = 0;
      if (std::sscanf(text->c_str(), "flyx dense read 1 %llx %lf%c", &file_key, &cached, &end) == 3 && end == '\n' &&
          file_key == key && std::isfinite(cached) && cached > 0 && cached < 1e6)
        rate = cached;
    }
  }
  if (!(rate > 0)) {
    rate = measure(s, o);
    if (!file.empty() && rate > 0) {
      char text[96];
      std::snprintf(text, sizeof(text), "flyx dense read 1 %016llx %.4f\n", static_cast<unsigned long long>(key), rate);
      (void)interfaces::write_file_atomic(file, text);
    }
  }
  if (key && rate > 0) kept.emplace_back(key, rate);
  return rate;
}

}  // namespace flyx::cuda
