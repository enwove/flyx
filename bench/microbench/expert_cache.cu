// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cuda_bench expert_cache: the decode expert cache's kernels (backends/cuda/kernels/launchers/expert_cache.cuh) on
// this GPU, the numbers behind docs/design/weight-offload.md's.  What a layer's plan and its empty copies take in a
// captured graph of 28 layers, every routed expert found in a slot (512 experts, 256 slots, rounds of 1, 4 and 8 rows
// of 10 experts), against a graph of a memset a layer; and the copies' rate in and out by their count and blocks,
// against the copy engine's, and the time to settle them, for experts the size of a NemoChonk Nano expert.  Each
// figure is the median of 41 launches, each timed from the host to the stream's end.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "bench/microbench/bench.cuh"

namespace flyx::bench {

namespace {

// A layer's cache as the backend lays it out: E experts of B bytes in mapped pinned host memory, S slots on the
// device, experts 0 .. held - 1 in slots 0 .. held - 1.
struct CacheLayer {
  Buffers mem;
  ExpertCacheTables t{};
  uint8_t *host = nullptr, *host_dev = nullptr, *pool = nullptr;

  CacheLayer(int E, int S, size_t B, int held) {
    host = mem.pinned<uint8_t>(size_t(E) * B);
    CK(cudaHostGetDevicePointer(&host_dev, host, 0));
    pool = mem.zeroed<uint8_t>(size_t(S) * B);
    std::vector<ExpertCacheName> slot_expert(static_cast<size_t>(E));
    std::vector<int32_t> expert_slot(size_t(E), kExpertCacheHost);
    std::vector<uint32_t> used(size_t(E), 0);
    std::vector<uint8_t*> slot_base(size_t(E), nullptr);
    std::vector<const uint8_t*> bases(static_cast<size_t>(E)), hosts(static_cast<size_t>(E));
    std::vector<uint8_t> resident(size_t(E), 0);
    for (int s = 0; s < S; ++s) slot_base[size_t(s)] = pool + size_t(s) * B;
    for (int e = 0; e < E; ++e) bases[size_t(e)] = hosts[size_t(e)] = host_dev + size_t(e) * B;
    for (int e = 0; e < held; ++e) {
      slot_expert[size_t(e)] = {0, uint16_t(e)};
      expert_slot[size_t(e)] = e;
      used[size_t(e)] = uint32_t(held - e);
      bases[size_t(e)] = slot_base[size_t(e)];
      resident[size_t(e)] = 1;
    }
    ExpertCacheHead head{};
    head.slots = S;
    head.tick = uint32_t(held);
    t.head = mem.copy(std::vector<ExpertCacheHead>{head});
    t.slot_expert = mem.copy(slot_expert);
    t.slot_used = mem.copy(used);
    t.slot_reused = mem.zeroed<uint8_t>(size_t(E));
    t.slot_base = mem.copy(slot_base);
    t.due = mem.zeroed<uint32_t>(size_t(E));
    t.layers = mem.copy(std::vector<ExpertCacheLayerTables>{
        {mem.copy(expert_slot), t.due, mem.copy(bases), mem.copy(hosts), mem.copy(resident)}});
    t.room_experts = 12;
    t.moves = mem.zeroed<ExpertCacheMove>(size_t(t.room_experts));
    t.room = mem.zeroed<uint8_t>(size_t(t.room_experts) * B);
    t.visit = mem.zeroed<ExpertCacheVisit>(1);
    t.experts = t.most_slots = E;
    t.bytes = B;
    t.ahead = B / 2;
  }
};

}  // namespace

void bench_expert_cache() {
  header();
  std::printf("expert cache: the time of a layer's plan, and the copies' rate\n");
  constexpr int E = kNano.E, S = 256, top_k = kNano.top, layers = 28;
  const size_t B = 2 * expert_block_bytes(FLYX_DT_GGML_MXFP4, kNano.I, kNano.H);
  cudaStream_t st = nullptr;
  CK(cudaStreamCreate(&st));
  prepare_expert_cache();
  auto median_us = [&](auto&& launch) {
    std::vector<double> us;
    for (int i = 0; i < 41; ++i) {
      CK(cudaStreamSynchronize(st));
      const auto t0 = std::chrono::steady_clock::now();
      launch();
      CK(cudaStreamSynchronize(st));
      us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
  };
  {
    CacheLayer layer(E, S, 4096, S);
    for (int rows : {1, 4, 8}) {
      std::vector<int> r;
      for (int i = 0; i < rows * top_k; ++i) r.push_back(i * 7 % S);  // experts in slots: all found
      int* ids = layer.mem.copy(r);
      auto graph = [&](int plans, int copies) {
        cudaGraph_t g;
        cudaGraphExec_t x;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < layers; ++l) {
          if (l < plans) expert_cache_plan(layer.t, ids, int(r.size()), {st});
          if (l < copies) {
            expert_cache_in(layer.t, st);
            expert_cache_out(layer.t, st);
          }
          if (!plans) CK(cudaMemsetAsync(layer.t.visit, 0, 4, st));
        }
        if (copies) expert_cache_settle(layer.t, st);
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&x, g, 0));
        CK(cudaGraphDestroy(g));
        return x;
      };
      cudaGraphExec_t none = graph(0, 0), plan = graph(layers, 0), both = graph(layers, layers);
      const double a = median_us([&] { CK(cudaGraphLaunch(none, st)); });
      const double b = median_us([&] { CK(cudaGraphLaunch(plan, st)); });
      const double c = median_us([&] { CK(cudaGraphLaunch(both, st)); });
      std::printf("  %d rows, %d layers in a graph, all found: memset %.1f us, plan %.1f us, plan and copies %.1f us "
                  "(%.2f us a layer)\n", rows, layers, a, b, c, c / layers);
      for (cudaGraphExec_t x : {none, plan, both}) CK(cudaGraphExecDestroy(x));
    }
  }
  CacheLayer layer(24, 12, B, 0);
  for (int n : {1, 2, 4, 10}) {
    const ExpertCacheTables& t = layer.t;
    std::vector<ExpertCacheMove> moves(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      uint8_t* const place = layer.host_dev + size_t(i) * B;
      moves[size_t(i)] = {place, place, i, {0, uint16_t(i)}, {~0u, ~0u}};
    }
    const ExpertCacheVisit visit{0, n};
    ExpertCacheHead head{};
    head.slots = 12;
    head.moves = n;
    CK(cudaMemcpy(t.moves, moves.data(), moves.size() * sizeof(ExpertCacheMove), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(t.visit, &visit, sizeof(visit), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(t.head, &head, sizeof(head), cudaMemcpyHostToDevice));
    const double mb = double(n) * double(B) / 1e6;
    std::printf("  %2d copies of %.2f MB:\n", n, double(B) / 1e6);
    for (const bool in : {true, false}) {
      std::printf("    %s:", in ? "in" : "out");
      for (int blocks : {4, 8, 16, 32, 64, 128, 256}) {
        const double us = median_us([&] { (in ? expert_cache_in : expert_cache_out)(t, st, blocks); });
        std::printf("  %d blocks %.1f GB/s (%.0f us)", blocks, mb / us * 1e3, us);
      }
      const double dma = median_us([&] {
        for (const ExpertCacheMove& m : moves) {
          uint8_t* const slot = layer.pool + size_t(m.slot) * B;
          CK(in ? cudaMemcpyAsync(slot, m.host, B, cudaMemcpyHostToDevice, st)
                : cudaMemcpyAsync(m.back, slot, B, cudaMemcpyDeviceToHost, st));
        }
      });
      std::printf("  copy engine %.1f GB/s (%.0f us)\n", mb / dma * 1e3, dma);
    }
    const double settle = median_us([&] {
      CK(cudaMemcpyAsync(t.head, &head, sizeof(head), cudaMemcpyHostToDevice, st));
      expert_cache_settle(t, st);
    });
    std::printf("    settle: %.0f us\n", settle);
  }
  CK(cudaStreamDestroy(st));
}

}  // namespace flyx::bench
