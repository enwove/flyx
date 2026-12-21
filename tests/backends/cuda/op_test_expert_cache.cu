// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode expert cache (launchers/expert_cache.cuh): its device tables held to a host model of the policy plan
// by plan, and the bytes every expert's base points at to the expert's own; and what a plan and the copies take on
// a GPU.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

#include "backends/cuda/kernels/launchers/expert_cache.cuh"
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {
namespace {

// The policy on the host: what expert_cache_plan's comment says, a slot at a time.
struct CacheModel {
  int experts = 0, slots = 0;
  uint32_t tick = 0;
  uint64_t pinned = 0, hits = 0, fills = 0, mapped = 0;
  std::vector<int> slot_expert, expert_slot;
  std::vector<uint32_t> used, bonus;

  void plan(const std::vector<int>& ids) {
    ++tick;
    std::vector<char> routed(size_t(experts), 0);
    for (int e : ids)
      if (e >= 0 && e < experts) routed[size_t(e)] = 1;
    std::vector<int> misses;
    for (int e = 0; e < experts; ++e) {
      if (!routed[size_t(e)]) continue;
      const int s = expert_slot[size_t(e)];
      if (s == kExpertCachePinned) ++pinned;
      if (s == kExpertCacheHost) misses.push_back(e);
      if (s < 0) continue;
      ++hits;
      used[size_t(s)] = tick;
    }
    for (int e : misses) {
      int victim = -1;
      uint64_t oldest = 0;
      for (int s = 0; s < slots; ++s) {
        const int held = slot_expert[size_t(s)];
        if (held >= 0 && routed[size_t(held)]) continue;
        const uint64_t age = held < 0 ? 0 : uint64_t(used[size_t(s)]) + bonus[size_t(held)] + 1;
        if (victim < 0 || age < oldest) victim = s, oldest = age;
      }
      if (victim < 0) {
        ++mapped;
        continue;
      }
      if (const int out = slot_expert[size_t(victim)]; out >= 0) expert_slot[size_t(out)] = kExpertCacheHost;
      slot_expert[size_t(victim)] = e;
      expert_slot[size_t(e)] = victim;
      used[size_t(victim)] = tick;
      ++fills;
    }
  }
};

// A layer's cache as the backend lays it out: `slots` slots, `pinned` experts at device addresses of their own, the
// others' copies in pinned host memory.
struct CacheRig {
  ExpertCacheTables t{};
  CacheModel model;
  int experts, slots, fixed;
  size_t bytes;
  uint8_t *host = nullptr, *host_dev = nullptr, *pool = nullptr;
  std::vector<uint8_t*> bases;

  // held: the experts the slots hold from the start (the backend's: a layer's residents); the rest are empty.
  CacheRig(int E, int S, int P, size_t B, int held) : experts(E), slots(S), fixed(P), bytes(B) {
    CK(cudaHostAlloc(&host, size_t(E) * B, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&host_dev, host, 0));
    std::uniform_int_distribution<uint32_t> word;
    for (size_t i = 0; i < size_t(E) * B / 4; ++i) reinterpret_cast<uint32_t*>(host)[i] = word(rng);
    pool = dev<uint8_t>(size_t(S + P) * B);
    model.experts = E;
    model.slots = S;
    model.slot_expert.assign(size_t(S), -1);
    model.expert_slot.assign(size_t(E), kExpertCacheHost);
    model.used.assign(size_t(S), 0);
    model.bonus.assign(size_t(E), 0);
    std::vector<int> order(static_cast<size_t>(E));
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    bases.assign(size_t(E), nullptr);
    std::vector<uint8_t*> hosts(static_cast<size_t>(E)), slot_base(static_cast<size_t>(E), nullptr);
    std::vector<uint8_t> resident(static_cast<size_t>(E), 0);
    for (int e = 0; e < E; ++e) bases[size_t(e)] = hosts[size_t(e)] = host_dev + size_t(e) * B;
    for (int s = 0; s < S; ++s) slot_base[size_t(s)] = pool + size_t(s) * B;
    for (int i = 0; i < held + P; ++i) {
      const int e = order[size_t(i)];
      uint8_t* at = pool + size_t(i < held ? i : S + i - held) * B;
      CK(cudaMemcpy(at, host + size_t(e) * B, B, cudaMemcpyHostToDevice));
      bases[size_t(e)] = at;
      resident[size_t(e)] = 1;
      model.expert_slot[size_t(e)] = i < held ? i : kExpertCachePinned;
      if (i < held) model.slot_expert[size_t(i)] = e, model.used[size_t(i)] = uint32_t(held - i);
    }
    model.tick = uint32_t(held);
    auto put = [&](auto*& at, const auto& v) {
      using T = typename std::decay_t<decltype(v)>::value_type;
      T* d = dev<T>(size_t(E));
      CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
      at = (std::remove_reference_t<decltype(at)>)d;  // (the kernels' view of it: their experts' bytes are const)
    };
    ExpertCacheHead h{};
    h.slots = S;
    h.tick = model.tick;
    t.head = dev<ExpertCacheHead>(1);
    CK(cudaMemcpy(t.head, &h, sizeof h, cudaMemcpyHostToDevice));
    put(t.slot_expert, model.slot_expert);
    put(t.slot_used, model.used);
    put(t.slot_base, slot_base);
    put(t.expert_slot, model.expert_slot);
    put(t.expert_bonus, model.bonus);
    put(t.bases, bases);
    put(t.hosts, hosts);
    put(t.resident, resident);
    t.copies = dev<int32_t>(1);
    t.copy = dev<ExpertCacheCopy>(size_t(E));
    t.experts = E;
    t.bytes = B;
  }
  CacheRig(const CacheRig&) = delete;
  ~CacheRig() {
    cudaDeviceSynchronize();
    for (void* p : {static_cast<void*>(t.head), static_cast<void*>(t.slot_expert), static_cast<void*>(t.slot_used),
                    static_cast<void*>(t.slot_base), static_cast<void*>(t.expert_slot),
                    static_cast<void*>(t.expert_bonus), static_cast<void*>(t.bases),
                    const_cast<void*>(static_cast<const void*>(t.hosts)), static_cast<void*>(t.resident),
                    static_cast<void*>(t.copies), static_cast<void*>(t.copy), static_cast<void*>(pool)})
      cudaFree(p);
    cudaFreeHost(host);
  }

  template <class T>
  std::vector<T> read(const T* p, size_t n) const {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }

  // The device's tables against the model's, and every expert's base: an expert's slot or fixed address or its host
  // copy; `contents`: the bytes there too.  An empty string, or the first difference.
  std::string differs(bool contents) const {
    CK(cudaDeviceSynchronize());
    const auto head = read(t.head, 1)[0];
    const auto se = read(t.slot_expert, size_t(slots));
    const auto su = read(t.slot_used, size_t(slots));
    const auto es = read(t.expert_slot, size_t(experts));
    const auto res = read(t.resident, size_t(experts));
    const auto base = read(t.bases, size_t(experts));
    if (head.slots != slots || head.tick != model.tick) return "slots or tick";
    if (head.pinned != model.pinned || head.hits != model.hits || head.fills != model.fills ||
        head.mapped != model.mapped)
      return "counts: pinned " + std::to_string(head.pinned) + "/" + std::to_string(model.pinned) + " hits " +
             std::to_string(head.hits) + "/" + std::to_string(model.hits) + " fills " + std::to_string(head.fills) +
             "/" + std::to_string(model.fills) + " mapped " + std::to_string(head.mapped) + "/" +
             std::to_string(model.mapped);
    for (int s = 0; s < slots; ++s)
      if (se[size_t(s)] != model.slot_expert[size_t(s)] || su[size_t(s)] != model.used[size_t(s)])
        return "slot " + std::to_string(s) + " holds " + std::to_string(se[size_t(s)]) + " not " +
               std::to_string(model.slot_expert[size_t(s)]);
    std::vector<uint8_t> got(contents ? bytes : 0);
    for (int e = 0; e < experts; ++e) {
      const int s = model.expert_slot[size_t(e)];
      if (es[size_t(e)] != s) return "expert " + std::to_string(e) + "'s slot";
      if (res[size_t(e)] != (s != kExpertCacheHost)) return "expert " + std::to_string(e) + "'s resident flag";
      const uint8_t* want = s >= 0 ? pool + size_t(s) * bytes
                            : s == kExpertCachePinned ? bases[size_t(e)] : host_dev + size_t(e) * bytes;
      if (base[size_t(e)] != want) return "expert " + std::to_string(e) + "'s base";
      if (!contents) continue;
      if (s == kExpertCacheHost) continue;  // (its base is the copy the others are held to)
      CK(cudaMemcpy(got.data(), want, bytes, cudaMemcpyDeviceToHost));
      if (std::memcmp(got.data(), host + size_t(e) * bytes, bytes) != 0)
        return "expert " + std::to_string(e) + "'s bytes";
    }
    return "";
  }
};

// `pairs` routes over E experts, top_k distinct ones a row, a few hot experts taking most (as routes do).
std::vector<int> routes(int E, int rows, int top_k, double skew) {
  std::vector<int> ids;
  std::uniform_real_distribution<double> u(0.0, 1.0);
  for (int r = 0; r < rows; ++r) {
    std::vector<int> row;
    while (int(row.size()) < std::min(top_k, E)) {
      const int e = std::min(E - 1, int(std::pow(u(rng), skew) * E));
      if (std::find(row.begin(), row.end(), e) == row.end()) row.push_back(e);
    }
    ids.insert(ids.end(), row.begin(), row.end());
  }
  return ids;
}

void cache_trace(const char* what, int E, int S, int P, int held, size_t B, int rows, int top_k, int plans, bool bonus,
                 bool graph) {
  seed("expert_cache", E, S, P, held, int(B), rows, top_k, int(bonus), int(graph));
  CacheRig rig(E, S, P, B, held);
  if (bonus) {
    std::uniform_int_distribution<uint32_t> d(0, 12);
    for (auto& b : rig.model.bonus) b = d(rng);
    CK(cudaMemcpy(rig.t.expert_bonus, rig.model.bonus.data(), size_t(E) * 4, cudaMemcpyHostToDevice));
  }
  const int pairs = rows * std::min(top_k, E);
  int* ids = dev<int>(size_t(pairs));
  cudaStream_t st = nullptr;
  CK(cudaStreamCreate(&st));
  cudaGraph_t g = nullptr;
  cudaGraphExec_t exec = nullptr;
  if (graph) {
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    expert_cache_plan(rig.t, ids, pairs, st);
    expert_cache_fill(rig.t, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&exec, g, 0));
  }
  std::string bad;
  int at = 0;
  for (; at < plans && bad.empty(); ++at) {
    auto r = routes(E, rows, top_k, 3.0);
    if (at % 5 == 4) r[size_t(at) % r.size()] = at % 2 ? -1 : E + 7;  // what an invalid row's router may leave
    CK(cudaMemcpy(ids, r.data(), r.size() * 4, cudaMemcpyHostToDevice));
    if (graph) {
      CK(cudaGraphLaunch(exec, st));
    } else {
      expert_cache_plan(rig.t, ids, pairs, st);
      expert_cache_fill(rig.t, st, at % 3 ? 0 : 7);
    }
    rig.model.plan(r);
    bad = rig.differs(at % 8 == 7 || at + 1 == plans);
  }
  const CacheModel& m = rig.model;
  std::printf("  %-4s %-48s %d plans: %llu fixed, %llu found, %llu copied, %llu left%s%s\n", bad.empty() ? "ok" : "FAIL",
              what, at, (unsigned long long)m.pinned, (unsigned long long)m.hits, (unsigned long long)m.fills,
              (unsigned long long)m.mapped, bad.empty() ? "" : "; plan ", bad.empty() ? "" : bad.c_str());
  if (!bad.empty()) ++g_fail;
  if (exec) cudaGraphExecDestroy(exec);
  if (g) cudaGraphDestroy(g);
  CK(cudaStreamSynchronize(st));
  cudaStreamDestroy(st);
  cudaFree(ids);
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

}  // namespace

void test_expert_cache() {
  std::printf("expert cache\n");
  cache_trace("a round of one row", 128, 40, 0, 40, 4096, 1, 8, 200, false, false);
  cache_trace("... from a captured graph", 128, 40, 0, 40, 4096, 1, 8, 200, false, true);
  cache_trace("512 experts, 16 rows", 512, 260, 0, 260, 2064, 16, 10, 60, false, true);
  cache_trace("... some fixed, slots empty at first", 512, 200, 57, 120, 4112, 4, 10, 60, false, false);
  cache_trace("... priors", 512, 100, 0, 100, 1040, 4, 10, 60, true, false);
  cache_trace("1024 experts, 64 rows", 1024, 700, 20, 700, 1024, 64, 16, 24, false, true);
  cache_trace("fewer slots than a round's experts", 128, 12, 3, 12, 4096, 8, 8, 60, false, false);
  cache_trace("33 experts, one slot", 33, 1, 0, 0, 16, 1, 4, 40, false, false);
}

// --filter expert_cache_rate: what a plan and an empty fill take in a captured graph of 28 layers (every expert found),
// and the copies' rate by their count and the launch's blocks.
void sweep_expert_cache() {
  std::printf("expert cache: the time of a layer's plan, and the copies' rate\n");
  const int E = 512, S = 256, top_k = 10, layers = 28;
  const size_t B = 3538944;  // about a Mistral 5 Nano expert
  seed("expert_cache_rate");
  cudaStream_t st = nullptr;
  CK(cudaStreamCreate(&st));
  auto timed = [&](auto&& launch) {
    std::vector<double> us;
    for (int i = 0; i < 41; ++i) {
      CK(cudaStreamSynchronize(st));
      const auto t0 = std::chrono::steady_clock::now();
      launch();
      CK(cudaStreamSynchronize(st));
      us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    return median(us);
  };
  {
    CacheRig rig(E, S, 0, 4096, S);
    for (int rows : {1, 4, 8}) {
      std::vector<int> r;
      for (int i = 0; i < rows * top_k; ++i) r.push_back(rig.model.slot_expert[size_t(i * 7 % S)]);
      int* ids = dev<int>(r.size());
      CK(cudaMemcpy(ids, r.data(), r.size() * 4, cudaMemcpyHostToDevice));
      auto graph = [&](int plans, int fills) {
        cudaGraph_t g;
        cudaGraphExec_t x;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < layers; ++l) {
          if (l < plans) expert_cache_plan(rig.t, ids, int(r.size()), st);
          if (l < fills) expert_cache_fill(rig.t, st);
          if (!plans) CK(cudaMemsetAsync(rig.t.copies, 0, 4, st));
        }
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&x, g, 0));
        CK(cudaGraphDestroy(g));
        return x;
      };
      cudaGraphExec_t none = graph(0, 0), plan = graph(layers, 0), both = graph(layers, layers);
      const double a = timed([&] { CK(cudaGraphLaunch(none, st)); });
      const double b = timed([&] { CK(cudaGraphLaunch(plan, st)); });
      const double c = timed([&] { CK(cudaGraphLaunch(both, st)); });
      std::printf("  %d rows, %d layers in a graph, all found: memset %.1f us, plan %.1f us, plan + fill %.1f us (%.2f us "
                  "a layer)\n", rows, layers, a, b, c, c / layers);
      for (auto x : {none, plan, both}) CK(cudaGraphExecDestroy(x));
      cudaFree(ids);
    }
  }
  CacheRig rig(24, 12, 0, B, 0);
  for (int n : {1, 2, 4, 10}) {
    std::vector<ExpertCacheCopy> copy(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) copy[size_t(i)] = {rig.host_dev + size_t(i) * B, rig.pool + size_t(i) * B};
    CK(cudaMemcpy(rig.t.copy, copy.data(), copy.size() * sizeof(ExpertCacheCopy), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(rig.t.copies, &n, 4, cudaMemcpyHostToDevice));
    std::printf("  %2d copies of %.2f MB:", n, double(B) / 1e6);
    for (int blocks : {16, 32, 64, 128, 256}) {
      const double us = timed([&] { expert_cache_fill(rig.t, st, blocks); });
      std::printf("  %d blocks %.1f GB/s (%.0f us)", blocks, double(n) * double(B) / us / 1e3, us);
    }
    const double dma = timed([&] {
      for (const auto& c : copy) CK(cudaMemcpyAsync(c.dst, c.src, B, cudaMemcpyHostToDevice, st));
    });
    std::printf("  copy engine %.1f GB/s (%.0f us)\n", double(n) * double(B) / dma / 1e3, dma);
  }
  CK(cudaStreamDestroy(st));
}

}  // namespace flyx::optest
