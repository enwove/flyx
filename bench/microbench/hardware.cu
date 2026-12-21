// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hardware's peaks: tensor cores, device memory, and the bus.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

// ---- peak rates of the tensor cores' instructions ------------------------------------------------
// One instruction at a time, issued as the GEMMs issue it (mma.sync, operands in registers, nothing from memory):
// 16 warps a block, a block an SM, kMmaChains independent sums a warp so that no instruction waits for the one
// before.  An instruction is 2 m n k operations.  Each block reads its SM's cycle counter, so operations per clock
// and SM do not depend on the clock the GPU runs at; the times come from the GPU's events.
enum MmaKind { kMmaF16F32, kMmaBf16F32, kMmaF16F16, kMmaS8S32, kMmaE4m3F32 };

constexpr int kMmaChains = 8, kMmaWarps = 16;

// Operand bits: random signs and mantissas, magnitudes small enough that no sum overflows.
template <int KIND>
__device__ uint32_t mma_operand(uint32_t x) {
  x ^= x >> 16, x *= 0x7feb352du, x ^= x >> 15, x *= 0x846ca68bu, x ^= x >> 16;
  if (KIND == kMmaF16F32 || KIND == kMmaF16F16) {  // two binary16 values of 2^-8 .. 2^-5
    const auto half = [](uint32_t h) { return (h & 0x83FFu) | ((7u + ((h >> 10) & 3u)) << 10); };
    return half(x & 0xFFFFu) | half(x >> 16) << 16;
  }
  if (KIND == kMmaBf16F32) {
    const auto bf = [](uint32_t h) { return (h & 0x807Fu) | ((119u + ((h >> 7) & 3u)) << 7); };
    return bf(x & 0xFFFFu) | bf(x >> 16) << 16;
  }
  if (KIND == kMmaE4m3F32) {  // four e4m3 values of 2^-4 .. 2^-1
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
      const uint32_t b = (x >> (8 * i)) & 0xFFu;
      v |= ((b & 0x87u) | ((3u + ((b >> 3) & 3u)) << 3)) << (8 * i);
    }
    return v;
  }
  return x;  // four int8 values
}

template <int KIND>
__global__ void __launch_bounds__(32 * kMmaWarps) k_mma_peak(int iters, uint32_t seed, float* sink, long long* cycles,
                                                             int* sm) {
  const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t a[4], b[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) a[i] = mma_operand<KIND>(seed + 6 * id + i);
#pragma unroll
  for (int i = 0; i < 2; ++i) b[i] = mma_operand<KIND>(seed + 6 * id + 4 + i);
  float cf[kMmaChains][4] = {};
  uint32_t cu[kMmaChains][4] = {};
  __syncthreads();
  const long long t0 = clock64();
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int c = 0; c < kMmaChains; ++c) {
      if constexpr (KIND == kMmaF16F32)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+f"(cf[c][0]), "+f"(cf[c][1]), "+f"(cf[c][2]), "+f"(cf[c][3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      else if constexpr (KIND == kMmaBf16F32)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+f"(cf[c][0]), "+f"(cf[c][1]), "+f"(cf[c][2]), "+f"(cf[c][3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      else if constexpr (KIND == kMmaF16F16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(cu[c][0]), "+r"(cu[c][1])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      else if constexpr (KIND == kMmaS8S32)
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+r"(cu[c][0]), "+r"(cu[c][1]), "+r"(cu[c][2]), "+r"(cu[c][3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
        __trap();  // e4m3 operands are sm_89's: bench_mma skips the row below it
#else
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};"
                     : "+f"(cf[c][0]), "+f"(cf[c][1]), "+f"(cf[c][2]), "+f"(cf[c][3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
      }
    }
  }
  __syncthreads();
  const long long t1 = clock64();
  if (threadIdx.x == 0) {
    unsigned s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    cycles[blockIdx.x] = t1 - t0;
    sm[blockIdx.x] = int(s);
  }
  float keep = 0.f;
#pragma unroll
  for (int c = 0; c < kMmaChains; ++c)
#pragma unroll
    for (int e = 0; e < 4; ++e) keep += cf[c][e] + __uint_as_float(cu[c][e]);
  if (keep == 1234.5f) sink[id] = keep;  // the sums stay live (practically never stored)
}

template <int KIND>
void launch_mma_peak(int blocks, int iters, float* sink, long long* cycles, int* sm) {
  k_mma_peak<KIND><<<blocks, 32 * kMmaWarps>>>(iters, 12345u, sink, cycles, sm);
}

void bench_mma() {
  header();
  cudaDeviceProp p{};
  CK(cudaGetDeviceProperties(&p, 0));
  const int sms = p.multiProcessorCount, iters = 1 << 16, runs = 5;
  float* sink;
  long long* cycles;
  int* sm;
  CK(cudaMalloc(&sink, size_t(sms) * 32 * kMmaWarps * sizeof(float)));
  CK(cudaMalloc(&cycles, sms * sizeof(long long)));
  CK(cudaMalloc(&sm, sms * sizeof(int)));
  const struct {
    const char* name;
    int k;
    void (*run)(int, int, float*, long long*, int*);
    int min_cc;  // compute capability the instruction needs, as 10 * major + minor
  } kinds[] = {
      {"f16 x f16 -> f32    m16n8k16  (ours)", 16, launch_mma_peak<kMmaF16F32>, 80},
      {"bf16 x bf16 -> f32  m16n8k16", 16, launch_mma_peak<kMmaBf16F32>, 80},
      {"f16 x f16 -> f16    m16n8k16", 16, launch_mma_peak<kMmaF16F16>, 80},
      {"s8 x s8 -> s32      m16n8k32  (llama.cpp's batches)", 32, launch_mma_peak<kMmaS8S32>, 80},
      {"e4m3 x e4m3 -> f32  m16n8k32", 32, launch_mma_peak<kMmaE4m3F32>, 89},
  };
  std::printf("tensor-core instructions, mma.sync, operands in registers: %d blocks x %d warps x %d chains, "
              "best of %d runs\n", sms, kMmaWarps, kMmaChains, runs);
  std::printf("%-52s %9s %13s %9s %9s\n", "instruction", "T(FL)OPS", "ops/clk/SM", "vs ours", "SM clock");
  double ours = 0;
  std::vector<long long> host_cycles(sms);
  std::vector<int> host_sm(sms);
  for (const auto& kind : kinds) {
    if (10 * p.major + p.minor < kind.min_cc) {
      std::printf("%-52s (needs sm_%d)\n", kind.name, kind.min_cc);
      continue;
    }
    const double ops_per_block = 2.0 * 16 * 8 * kind.k * kMmaChains * kMmaWarps * double(iters);
    double best_ms = 1e30, best_cycles = 0;
    for (int r = 0; r < runs + 1; ++r) {  // the first run warms up
      cudaEvent_t a, b;
      CK(cudaEventCreate(&a));
      CK(cudaEventCreate(&b));
      CK(cudaEventRecord(a));
      kind.run(sms, iters, sink, cycles, sm);
      CK(cudaEventRecord(b));
      CK(cudaEventSynchronize(b));
      CK(cudaGetLastError());
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, a, b));
      cudaEventDestroy(a);
      cudaEventDestroy(b);
      CK(cudaMemcpy(host_cycles.data(), cycles, sms * sizeof(long long), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(host_sm.data(), sm, sms * sizeof(int), cudaMemcpyDeviceToHost));
      std::vector<int> seen = host_sm;
      std::sort(seen.begin(), seen.end());
      if (std::unique(seen.begin(), seen.end()) != seen.end()) std::printf("  (two blocks shared an SM in this run)\n");
      std::vector<long long> c = host_cycles;
      std::sort(c.begin(), c.end());
      if (r > 0 && ms < best_ms) best_ms = ms, best_cycles = double(c[c.size() / 2]);
    }
    const double rate = ops_per_block * sms / (best_ms * 1e9), per_clock = ops_per_block / best_cycles;
    if (ours == 0) ours = per_clock;
    std::printf("%-52s %9.1f %13.0f %8.2fx %6.2f GHz\n", kind.name, rate, per_clock, per_clock / ours,
                best_cycles / (best_ms * 1e6));
  }
  // The host's clock against the GPU's over the same stretch: a virtual machine's can run fast.
  {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaDeviceSynchronize());
    const auto h0 = std::chrono::steady_clock::now();
    CK(cudaEventRecord(a));
    for (int i = 0; i < 20; ++i) kinds[0].run(sms, iters, sink, cycles, sm);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    const auto h1 = std::chrono::steady_clock::now();
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    const double host_ms = std::chrono::duration<double, std::milli>(h1 - h0).count();
    std::printf("host clock over GPU clock, %.0f ms of GPU time: %.4f\n", ms, host_ms / ms);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
  cudaFree(sink);
  cudaFree(cycles);
  cudaFree(sm);
}

// ---- memory: bandwidth against the bytes an SM has on their way ----------------------------------
// Little's law: bandwidth = bytes in flight / latency.  How many bytes an SM must have on their way for the GPU to
// read at its full bandwidth, kept two ways: in registers (every thread U loads of 16 bytes, then their use, as the
// round kernels hold their weights) and in shared memory (every warp a ring of S slots of 512 bytes filled by
// cp.async, S - 1 on their way); with all the SMs reading or only 60% of them (a kernel's last wave).  One block an SM
// (its shared memory keeps others off), 512 MB read once a launch.
template <int U>
__global__ void k_stream_regs(const uint4* __restrict__ p, size_t n16, uint32_t* out) {
  extern __shared__ uint4 keep_off[];  // (only its size counts)
  uint32_t acc = 0;
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i + (U - 1) * stride < n16; i += U * stride) {
    uint4 v[U];
#pragma unroll
    for (int u = 0; u < U; ++u) v[u] = __ldcs(p + i + u * stride);
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
  }
  if (acc == 0x9e3779b9u) *out = acc + keep_off[0].x;  // (practically never: the loads stay)
}

template <int S>
__global__ void k_stream_ring(const uint4* __restrict__ p, size_t n16, uint32_t* out) {
  extern __shared__ uint4 ring[];  // [warps][S][32]
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  uint4* mine = ring + size_t(warp) * S * 32;
  const size_t w = blockIdx.x * size_t(warps) + warp, nw = size_t(gridDim.x) * warps, chunks = n16 / 32;
  // the warp's chunks of 512 bytes: w, w + nw, w + 2 nw, ...
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    const size_t c = w + s * nw;
    if (c < chunks) cp_async16(&mine[s * 32 + lane], p + c * 32 + lane);
    cp_async_commit();
  }
  uint32_t acc = 0;
  for (size_t k = 0; w + k * nw < chunks; ++k) {
    const size_t c = w + (k + S - 1) * nw;
    if (c < chunks) cp_async16(&mine[((k + S - 1) % S) * 32 + lane], p + c * 32 + lane);
    cp_async_commit();
    cp_async_wait<S - 1>();  // chunk k is in (each lane reads only what it copied)
    const uint4 v = mine[(k % S) * 32 + lane];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x9e3779b9u) *out = acc;
}

void bench_stream() {
  header();
  cudaDeviceProp p{};
  CK(cudaGetDeviceProperties(&p, 0));
  const int sms = p.multiProcessorCount;
  const size_t bytes = size_t(512) << 20, n16 = bytes / 16;
  uint4* buf;
  uint32_t* out;
  CK(cudaMalloc(&buf, bytes));
  CK(cudaMalloc(&out, 4));
  k_fill<<<1024, 256>>>(reinterpret_cast<uint8_t*>(buf), bytes, 5u, 0, 0);
  const size_t keep_off = 64 << 10;  // shared memory a block: one block an SM
  auto run = [&](auto kernel, int warps, int blocks, size_t smem) {
    CK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    const double ms = time_ms([&] { kernel<<<blocks, 32 * warps, smem>>>(buf, n16, out); }, 10);
    CK(cudaGetLastError());
    return bytes / (ms * 1e6);
  };
  std::printf("GB/s reading 512 MB; KB: bytes on their way an SM; all %d SMs / %d of them\n", sms, sms * 6 / 10);
  for (int warps : {4, 8, 16, 32}) {
    std::printf("in registers, %2d warps an SM:", warps);
    auto regs = [&](auto kernel, int u) {
      const double a = run(kernel, warps, sms, keep_off), b = run(kernel, warps, sms * 6 / 10, keep_off);
      std::printf(" | U%d %4.0f KB %5.0f / %5.0f", u, warps * 32 * 16 * u / 1024.0, a, b);
    };
    regs(k_stream_regs<1>, 1);
    regs(k_stream_regs<2>, 2);
    regs(k_stream_regs<4>, 4);
    regs(k_stream_regs<8>, 8);
    std::printf("\n");
  }
  for (int warps : {4, 8, 16, 32}) {
    std::printf("cp.async ring, %2d warps an SM:", warps);
    auto ring = [&](auto kernel, int s) {
      const size_t smem = std::max(keep_off, size_t(warps) * s * 512);
      if (smem > size_t(p.sharedMemPerBlockOptin)) return;
      const double a = run(kernel, warps, sms, smem), b = run(kernel, warps, sms * 6 / 10, smem);
      std::printf(" | S%-2d %4.0f KB %5.0f / %5.0f", s, warps * (s - 1) * 512 / 1024.0, a, b);
    };
    ring(k_stream_ring<2>, 2);
    ring(k_stream_ring<4>, 4);
    ring(k_stream_ring<8>, 8);
    ring(k_stream_ring<16>, 16);
    std::printf("\n");
  }
  cudaFree(buf);
  cudaFree(out);
}

// Transfer ceiling for the layer ring. Allocate and touch pinned memory before the timed interval.
void bench_h2d() {
  cudaStream_t stream;
  cudaEvent_t begin, end;
  CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CK(cudaEventCreate(&begin));
  CK(cudaEventCreate(&end));
  constexpr size_t capacity = size_t(256) << 20;
  uint8_t *host, *device;
  CK(cudaMallocHost(&host, capacity));
  CK(cudaMalloc(&device, capacity));
  std::memset(host, 0x5a, capacity);
  for (size_t bytes : {size_t(4) << 20, size_t(32) << 20, capacity}) {
    const int repetitions = int(4 * capacity / bytes);
    CK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
    CK(cudaEventRecord(begin, stream));
    for (int i = 0; i < repetitions; ++i)
      CK(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream));
    CK(cudaEventRecord(end, stream));
    CK(cudaEventSynchronize(end));
    float ms;
    CK(cudaEventElapsedTime(&ms, begin, end));
    std::printf("pinned H2D %zu MiB x %d: %.3f GB/s (%.2f ms)\n", bytes >> 20, repetitions,
                bytes * double(repetitions) / (ms * 1e6), ms);
  }
  CK(cudaFree(device));
  CK(cudaFreeHost(host));
  CK(cudaEventDestroy(begin));
  CK(cudaEventDestroy(end));
  CK(cudaStreamDestroy(stream));
}

// ---- reading host memory in place ----------------------------------------------
// A kernel sums a buffer of pinned, mapped host memory where it lies: what the GPU reads over the bus, and
// whether a buffer's device address is its host address (with UVA it is, but for write-combined memory under WSL).
__global__ void k_sum_words(const uint32_t* p, size_t n, unsigned long long* out) {
  unsigned long long s = 0;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) s += p[i];
  atomicAdd(out, s);
}

void bench_host_read() {
  unsigned long long* out = nullptr;
  CK(cudaMalloc(&out, 8));
  for (const unsigned flags : {unsigned(cudaHostAllocMapped), unsigned(cudaHostAllocMapped | cudaHostAllocWriteCombined)})
    for (const size_t mb : {size_t(64), size_t(512)}) {
      const size_t bytes = mb << 20, n = bytes / 4;
      void* h = nullptr;
      CK(cudaHostAlloc(&h, bytes, flags));
      auto* w = static_cast<uint32_t*>(h);
      unsigned long long want = 0;
      for (size_t i = 0; i < n; ++i) {  // written once, never read back (slow on write-combined memory)
        const uint32_t v = uint32_t(i & 0xFF);
        w[i] = v;
        want += v;
      }
      void* d = nullptr;
      CK(cudaHostGetDevicePointer(&d, h, 0));
      const auto* p = static_cast<const uint32_t*>(d);
      unsigned long long got = 0;
      CK(cudaMemset(out, 0, 8));
      k_sum_words<<<280, 256>>>(p, n, out);
      CK(cudaMemcpy(&got, out, 8, cudaMemcpyDeviceToHost));
      const double ms = time_ms([&] { k_sum_words<<<280, 256>>>(p, n, out); }, 4);
      std::printf("%-22s %4zu MB: %5.1f GB/s, sum %s, device address %s the host's\n",
                  flags & cudaHostAllocWriteCombined ? "mapped, write-combined" : "mapped", mb, bytes / (ms * 1e6),
                  got == want ? "right" : "WRONG", d == h ? "is" : "is not");
      CK(cudaFreeHost(h));
    }
  CK(cudaFree(out));
}

}  // namespace

std::vector<Benchmark> hardware_benchmarks() {
  return {
      {"mma", "", "peak rate of each tensor-core instruction; the host's clock against the GPU's", kScratch,
       [](int, char**) { return bench_mma(), 0; }},
      {"stream", "", "device memory bandwidth against the bytes an SM has on their way", kScratch,
       [](int, char**) { return bench_stream(), 0; }},
      {"h2d", "", "copies from pinned host memory", kOwnMemory, [](int, char**) { return bench_h2d(), 0; }},
      {"host_read", "", "the GPU reading pinned host memory in place", kScratch,
       [](int, char**) { return bench_host_read(), 0; }},
      {"graphs", "[K]", "the device memory an instantiated graph takes, by its nodes", kScratch,
       [](int c, char** v) { return bench_graphs(c, v), 0; }},
      {"paging", "malloc|pieces|one STEP [PIECE [FILL_TO]]", "where the driver pages allocations out to host memory",
       kOwnMemory, bench_paging},
      {"granules", "[RANGE]", "mapping, making accessible and unmapping RANGE MiB, by the size of its handles",
       kOwnMemory, bench_granules},
  };
}

}  // namespace flyx::bench
