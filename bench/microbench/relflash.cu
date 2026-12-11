// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cuda_bench relflash [ROWS [CTX [probe]]]: the relative-position attention of a prompt pass at Inkling-2-Mini's head
// shape (24 query heads over 8 KV heads, head dim 128, d_rel 16, bias extent 1024), one pass of ROWS rows (4096) at
// position CTX (131072), random queries, keys and values, as the engine launches it (rel_attention):
//   a sliding-window visit (window 1024 over a ring cache: every key within the bias extent),
//   a global visit (every position before the row),
//   the global visit's far key tiles alone (keys at least the bias extent before every row, their softmax state
//   written as a pass of key windows carries it),
// each over binary16 and FP8 caches and under each block shape (a KV head's query group a block with 32 rows of each
// head or 64, a head a block, and what this GPU's tuning table takes), the global visit also with the far key tiles on
// their own kernel (option attn_far_tiles, the softmax state lent): ms a launch and TFLOPS of the QK^T and PV
// products, to hold against the card's tensor-core peak (cuda_bench mma).
// With `probe`: the f16 tensor-core instruction's rate by the warps a block and the independent sums a warp has in
// flight: what a kernel's warps an SM and dependency chains can reach of that peak.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

// W warps a block, CH independent chains of f16 MMAs a warp, operands in registers: the cycles a block takes.
template <int CH>
__global__ void k_mma_chains(int iters, float* sink, long long* cycles) {
  const uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
  const auto half = [](uint32_t h) { return (h & 0x83FFu) | ((7u + ((h >> 10) & 3u)) << 10); };  // 2^-8 .. 2^-5
  uint32_t a[4], b[2];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t x = weight_hash(6 * id + i, 12345u);
    a[i] = half(x & 0xFFFFu) | half(x >> 16) << 16;
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t x = weight_hash(6 * id + 4 + i, 12345u);
    b[i] = half(x & 0xFFFFu) | half(x >> 16) << 16;
  }
  float c[CH][4];
#pragma unroll
  for (int ch = 0; ch < CH; ++ch) c[ch][0] = c[ch][1] = c[ch][2] = c[ch][3] = 0.f;
  __syncthreads();
  const long long t0 = clock64();
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int ch = 0; ch < CH; ++ch) mma_f16(c[ch], a, b);
  }
  __syncthreads();
  const long long t1 = clock64();
  if (threadIdx.x == 0) cycles[blockIdx.x] = t1 - t0;
  float keep = 0.f;
#pragma unroll
  for (int ch = 0; ch < CH; ++ch) keep += c[ch][0] + c[ch][1] + c[ch][2] + c[ch][3];
  if (keep == 1234.5f) sink[id] = keep;  // the sums stay live (practically never stored)
}

template <int CH>
void launch_mma_chains(int blocks, int warps, int iters, float* sink, long long* cycles) {
  k_mma_chains<CH><<<blocks, 32 * warps>>>(iters, sink, cycles);
}

void probe_mma(int sms) {
  constexpr int kMaxBlocksSm = 4, iters = 1 << 15;
  float* sink;
  long long* cycles;
  CK(cudaMalloc(&sink, size_t(sms) * kMaxBlocksSm * 1024 * sizeof(float)));
  CK(cudaMalloc(&cycles, size_t(sms) * kMaxBlocksSm * sizeof(long long)));
  std::vector<long long> host(size_t(sms) * kMaxBlocksSm);
  std::printf("\nf16 m16n8k16, operands in registers, by the blocks an SM, a block's warps and the independent sums a "
              "warp has in flight:\nMMAs a cycle an SM (the median block's cycles from its first MMA to its warps' "
              "last) and that block's cycles an MMA of one warp\n%-20s", "blocks/SM x warps");
  constexpr int chains[] = {1, 2, 4, 8, 16};
  for (int ch : chains) std::printf("  %2d sum%s            ", ch, ch > 1 ? "s" : " ");
  std::printf("\n");
  const struct {
    int blocks_sm, warps;
  } shapes[] = {{1, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 6}, {1, 8}, {1, 12}, {1, 16}, {2, 4}, {2, 6}, {2, 8}};
  for (const auto& s : shapes) {
    std::printf("%d x %-16d", s.blocks_sm, s.warps);
    const int blocks = sms * s.blocks_sm;
    for (int ch : chains) {
      double best = 1e30;
      for (int run = 0; run < 3; ++run) {
        switch (ch) {
          case 1: launch_mma_chains<1>(blocks, s.warps, iters, sink, cycles); break;
          case 2: launch_mma_chains<2>(blocks, s.warps, iters, sink, cycles); break;
          case 4: launch_mma_chains<4>(blocks, s.warps, iters, sink, cycles); break;
          case 8: launch_mma_chains<8>(blocks, s.warps, iters, sink, cycles); break;
          default: launch_mma_chains<16>(blocks, s.warps, iters, sink, cycles); break;
        }
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(host.data(), cycles, size_t(blocks) * sizeof(long long), cudaMemcpyDeviceToHost));
        std::sort(host.begin(), host.begin() + blocks);
        best = std::min(best, double(host[blocks / 2]));
      }
      std::printf("  %.3f (%5.1f cycles)", double(s.blocks_sm) * s.warps * ch * iters / best,
                  best / (double(ch) * iters));
    }
    std::printf("\n");
  }
  CK(cudaFree(sink));
  CK(cudaFree(cycles));
}

}  // namespace

void bench_relflash(int argc, char** argv) {
  header();
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, 0));
  std::printf("an SM: %d registers, %zu B of shared memory (%zu a block), %d warps\n", prop.regsPerMultiprocessor,
              prop.sharedMemPerMultiprocessor, prop.sharedMemPerBlockOptin, prop.maxThreadsPerMultiProcessor / 32);
  constexpr int nh = 24, nkv = 8, hd = 128, d_rel = 16, extent = 1024, window = 1024, kt = 32;
  const int rows = argc > 2 ? std::atoi(argv[2]) : 4096;
  const int ctx = argc > 3 ? std::atoi(argv[3]) : 131072;
  if (argc > 4 && std::string(argv[4]) == "probe") probe_mma(prop.multiProcessorCount);
  if (rows < 17 || ctx < 0) {
    std::fprintf(stderr, "cuda_bench relflash: a prompt pass has more than 16 rows\n");
    std::exit(2);
  }
  const int total = ctx + rows, ring = window + rows;
  const size_t q_n = size_t(rows) * nh * hd, kv_n = size_t(total) * nkv * hd, ring_n = size_t(ring) * nkv * hd;
  const size_t state_n = size_t(rows) * nh * kFlashStateFloats(hd);
  float *q, *r, *sink, *bias, *out, *state, *ks, *vs;
  kv16 *K, *V, *Kr, *Vr;
  uint8_t *K8, *V8;
  CK(cudaMalloc(&q, q_n * sizeof(float)));
  CK(cudaMalloc(&out, q_n * sizeof(float)));
  CK(cudaMalloc(&r, size_t(rows) * nh * d_rel * sizeof(float)));
  CK(cudaMalloc(&sink, size_t(rows) * nh * sizeof(float)));
  CK(cudaMalloc(&bias, size_t(extent) * d_rel * sizeof(float)));
  CK(cudaMalloc(&state, state_n * sizeof(float)));
  CK(cudaMalloc(&K, kv_n * sizeof(kv16)));
  CK(cudaMalloc(&V, kv_n * sizeof(kv16)));
  CK(cudaMalloc(&Kr, ring_n * sizeof(kv16)));
  CK(cudaMalloc(&Vr, ring_n * sizeof(kv16)));
  CK(cudaMalloc(&K8, kv_n));
  CK(cudaMalloc(&V8, kv_n));
  CK(cudaMalloc(&ks, size_t(total) * nkv * sizeof(float)));
  CK(cudaMalloc(&vs, size_t(total) * nkv * sizeof(float)));
  k_fill_f<<<1024, 256>>>(q, q_n, 3u, -1.f, 2.f);
  k_fill_f<<<256, 256>>>(r, size_t(rows) * nh * d_rel, 5u, -1.f, 2.f);
  k_fill_f<<<64, 256>>>(sink, size_t(rows) * nh, 7u, -0.5f, 1.f);
  k_fill_f<<<64, 256>>>(bias, size_t(extent) * d_rel, 9u, -0.3f, 0.6f);
  k_fill_kv<<<1024, 256>>>(K, kv_n, 11u, -1.f, 2.f);
  k_fill_kv<<<1024, 256>>>(V, kv_n, 13u, -1.f, 2.f);
  k_fill_kv<<<1024, 256>>>(Kr, ring_n, 17u, -1.f, 2.f);
  k_fill_kv<<<1024, 256>>>(Vr, ring_n, 19u, -1.f, 2.f);
  k_fill<<<1024, 256>>>(K8, kv_n, 23u, 8, 104);  // finite e4m3
  k_fill<<<1024, 256>>>(V8, kv_n, 29u, 8, 104);
  k_fill_f<<<256, 256>>>(ks, size_t(total) * nkv, 31u, 0.002f, 0.004f);
  k_fill_f<<<256, 256>>>(vs, size_t(total) * nkv, 37u, 0.002f, 0.004f);
  DevParams* P;
  CK(cudaMalloc(&P, sizeof(DevParams)));
  DevParams host{};
  host.position = ctx;
  CK(cudaMemcpy(P, &host, sizeof(host), cudaMemcpyHostToDevice));
  CK(cudaDeviceSynchronize());

  // The block shapes, each forced by option attn_gqa_block: the group with 32 rows of each head, a head a block, the
  // group with 64 rows of each head (k_rel_flash_prefill_gqa3's four row warps a head); and this GPU's table's.
  KernelOptions group = g_bench_opts, head = g_bench_opts, wide = g_bench_opts;
  group.attn_gqa_block = 1;
  head.attn_gqa_block = 0;
  wide.attn_gqa_block = 2;
  struct Shape {
    const char* name;
    Launch L;
  } shapes[] = {{"a KV head's group, 32 rows", BL(0)},
                {"a head a block", BL(0)},
                {"a KV head's group, 64 rows", BL(0)},
                {"this GPU's table", BL(0)}};
  shapes[0].L.opt = &group;
  shapes[1].L.opt = &head;
  shapes[2].L.opt = &wide;

  const int far_keys = std::max(0, (ctx - extent + 1) & ~(kt - 1));  // every row's far key tiles
  for (bool fp8 : {false, true}) {
    KvRef ring_kv = fp8 ? KvRef{K8, V8, ks, vs} : KvRef{Kr, Vr, nullptr, nullptr};  // FP8: the ring's slots of K8, V8
    ring_kv.ring = ring;
    const KvRef kv = fp8 ? KvRef{K8, V8, ks, vs} : KvRef{K, V, nullptr, nullptr};
    std::printf("\n%s caches, %d rows at %d: ms a launch (TFLOPS)\n%-28s %22s %22s %22s %22s\n",
                fp8 ? "FP8" : "binary16", rows, ctx, "block shape", "sliding window", "global", "global, far kernel",
                "far tiles alone");
    const double flop_swa = 4.0 * double(rows) * window * nh * hd;
    const double flop_global = 4.0 * (double(rows) * ctx + double(rows) * (rows + 1) / 2) * nh * hd;
    const double flop_far = 4.0 * double(rows) * far_keys * nh * hd;
    for (const Shape& s : shapes) {
      const double swa = time_ms([&] {
        rel_attention(q, r, ring_kv, bias, sink, nh, nullptr, 0, nh, nkv, hd, d_rel, extent, window, rows, P, out,
                      nh * hd, nullptr, 8, s.L);
      }, 20);
      const double global = time_ms([&] {
        rel_attention(q, r, kv, bias, sink, nh, nullptr, 0, nh, nkv, hd, d_rel, extent, 0, rows, P, out, nh * hd,
                      nullptr, 8, s.L);
      }, 3);
      RelWindow lent;
      lent.far_state = state;
      const double split = time_ms([&] {
        rel_attention(q, r, kv, bias, sink, nh, nullptr, 0, nh, nkv, hd, d_rel, extent, 0, rows, P, out, nh * hd,
                      nullptr, 8, s.L, 0, lent);
      }, 3);
      std::printf("%-28s %10.3f (%6.1f)    %10.3f (%6.1f)    %10.3f (%6.1f)   ", s.name, swa, flop_swa / (swa * 1e9),
                  global, flop_global / (global * 1e9), split, flop_global / (split * 1e9));
      if (far_keys > 0) {
        const RelWindow far_win{0, far_keys, state, true, false};
        const double ms = time_ms([&] {
          rel_attention(q, r, kv, bias, sink, nh, nullptr, 0, nh, nkv, hd, d_rel, extent, 0, rows, P, nullptr,
                        nh * hd, nullptr, 8, s.L, 0, far_win);
        }, 3);
        std::printf(" %10.3f (%6.1f)", ms, flop_far / (ms * 1e9));
      }
      std::printf("\n");
    }
  }
  for (void* p : {(void*)q, (void*)out, (void*)r, (void*)sink, (void*)bias, (void*)state, (void*)K, (void*)V,
                  (void*)Kr, (void*)Vr, (void*)K8, (void*)V8, (void*)ks, (void*)vs, (void*)P})
    CK(cudaFree(p));
}

}  // namespace flyx::bench
