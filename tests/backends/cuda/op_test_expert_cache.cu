// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode expert cache (launchers/expert_cache.cuh): its device tables held to a host model of the policy plan
// by plan, and the bytes at every expert's places to the expert's own (its times: cuda_bench expert_cache).
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

#include "backends/cuda/kernels/launchers/expert_cache.cuh"
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {
namespace {

// The policy on the host: what expert_cache_plan's comment says, a slot at a time.  An expert is its number among those
// of every layer (E a layer).
struct CacheModel {
  int per_layer = 0;
  uint32_t layers = 1, tick = 0;
  uint64_t hits = 0, fills = 0, mapped = 0;
  std::vector<int> slot_expert, expert_slot;
  std::vector<int> place;  // an expert's host place (-1: it is on the device alone)
  std::vector<uint32_t> used;

  void plan(int layer, const std::vector<int>& ids) {
    ++tick;
    std::vector<char> routed(size_t(per_layer), 0);
    for (int e : ids)
      if (e >= 0 && e < per_layer) routed[size_t(e)] = 1;
    std::vector<int> misses;
    for (int e = 0; e < per_layer; ++e) {
      if (!routed[size_t(e)]) continue;
      const int s = expert_slot[size_t(layer * per_layer + e)];
      if (s < 0) misses.push_back(layer * per_layer + e);
      else ++hits, used[size_t(s)] = tick;
    }
    for (int e : misses) {
      int victim = -1;
      for (int s = 0; s < int(used.size()); ++s)
        if (tick - used[size_t(s)] >= layers && (victim < 0 || tick - used[size_t(s)] > tick - used[size_t(victim)]))
          victim = s;
      if (victim < 0) {
        ++mapped;
        continue;
      }
      const int out = slot_expert[size_t(victim)];
      expert_slot[size_t(out)] = kExpertCacheHost;
      if (place[size_t(out)] < 0) std::swap(place[size_t(out)], place[size_t(e)]);
      slot_expert[size_t(victim)] = e;
      expert_slot[size_t(e)] = victim;
      used[size_t(victim)] = tick;
      ++fills;
    }
  }
};

// A cache as the backend lays it out: `layers` layers of E experts, S of them in the slots, and in pinned host memory
// the others and the copies of all but `alone` of the experts the slots hold.
struct CacheRig {
  std::vector<ExpertCacheTables> t;  // by layer
  CacheModel model;
  int experts, slots;  // of every layer
  size_t bytes;
  std::vector<uint32_t> own;  // every expert's bytes
  uint8_t *host = nullptr, *host_dev = nullptr, *pool = nullptr;
  std::vector<ExpertCacheLayerTables> layer_tables;
  std::vector<void*> held;

  CacheRig(int layers, int E, int S, size_t B, int alone)
      : t(size_t(layers)), experts(layers * E), slots(S), bytes(B), own(size_t(layers * E) * B / 4) {
    const size_t N = size_t(experts);
    CK(cudaHostAlloc(&host, N * B, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&host_dev, host, 0));
    std::uniform_int_distribution<uint32_t> word;
    for (uint32_t& w : own) w = word(rng);
    std::memset(host, 0, N * B);
    pool = put(std::vector<uint8_t>(size_t(S) * B, 0));
    model.per_layer = E;
    model.layers = uint32_t(layers);
    model.tick = ~0u - 3 * model.layers;  // (the clock wraps round in the fourth round)
    model.expert_slot.assign(N, kExpertCacheHost);
    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    model.place.assign(N, -1);
    for (int i = alone; i < experts; ++i) model.place[size_t(order[size_t(i)])] = i - alone;
    std::vector<const uint8_t*> bases(N), hosts(N);
    std::vector<uint8_t> resident(N, 0);
    std::vector<uint8_t*> slot_base;
    std::vector<ExpertCacheName> names;
    for (int e = 0; e < experts; ++e) {
      const int at = model.place[size_t(e)];
      if (at < 0) continue;
      std::memcpy(host + size_t(at) * B, of(e), B);
      bases[size_t(e)] = hosts[size_t(e)] = host_dev + size_t(at) * B;
    }
    for (int s = 0; s < S; ++s) {
      const int e = order[size_t(s)];
      slot_base.push_back(pool + size_t(s) * B);
      CK(cuda_copy(slot_base.back(), of(e), B, cudaMemcpyHostToDevice));
      bases[size_t(e)] = slot_base.back();
      resident[size_t(e)] = 1;
      model.expert_slot[size_t(e)] = s;
      model.slot_expert.push_back(e);
      model.used.push_back(model.tick - uint32_t(s));
      names.push_back({uint16_t(e / E), uint16_t(e % E)});
    }
    int32_t* const expert_slot = put(model.expert_slot);
    const uint8_t **const base_at = put(bases), **const host_at = put(hosts);
    uint8_t* const resident_at = put(resident);
    for (int l = 0; l < layers; ++l)
      layer_tables.push_back({expert_slot + l * E, base_at + l * E, host_at + l * E, resident_at + l * E});
    ExpertCacheHead head;
    head.slots = S;
    head.layers = model.layers;
    head.tick = model.tick;
    ExpertCacheTables all;
    all.head = put(std::vector{head});
    all.slot_expert = put(names, N);
    all.slot_used = put(model.used, N);
    all.slot_base = put(slot_base, N);
    all.layers = put(layer_tables);
    all.experts = E;
    all.most_slots = experts;
    all.bytes = B;
    all.aside = put(std::vector<uint8_t>(B * kExpertCacheAside));
    for (int l = 0; l < layers; ++l) {
      all.layer = l;
      all.copies = put(std::vector<int32_t>(1, 0));
      all.copy = put(std::vector<ExpertCacheCopy>(size_t(E)));
      t[size_t(l)] = all;
    }
  }
  CacheRig(const CacheRig&) = delete;
  ~CacheRig() {
    cudaDeviceSynchronize();
    for (void* p : held) cudaFree(p);
    cudaFreeHost(host);
  }

  // `v` on the device, in room for `n` of its kind.
  template <class T>
  T* put(const std::vector<T>& v, size_t n = 0) {
    T* const d = dev<T>(std::max(n, v.size()));
    CK(cuda_copy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    held.push_back(const_cast<void*>(static_cast<const void*>(d)));
    return d;
  }

  const uint8_t* of(int e) const { return reinterpret_cast<const uint8_t*>(own.data()) + size_t(e) * bytes; }

  template <class T>
  std::vector<T> read(const T* p, size_t n) const {
    std::vector<T> v(n);
    CK(cuda_copy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }

  // The device's tables against the model's, and every expert's base: its slot's address or its host place; `contents`:
  // the bytes there and at the host places too.  An empty string, or the first difference.
  std::string differs(bool contents) const {
    CK(cudaDeviceSynchronize());
    const size_t N = size_t(experts);
    const ExpertCacheHead head = read(t[0].head, 1)[0];
    const auto names = read(t[0].slot_expert, size_t(slots));
    const auto used = read(t[0].slot_used, size_t(slots));
    const auto at_slot = read(layer_tables[0].expert_slot, N);
    const auto res = read(layer_tables[0].resident, N);
    const auto base = read(layer_tables[0].bases, N), hosts = read(layer_tables[0].hosts, N);
    if (head.slots != slots || head.tick != model.tick) return "slots or tick";
    if (head.hits != model.hits || head.fills != model.fills || head.mapped != model.mapped)
      return "counts: hits " + std::to_string(head.hits) + "/" + std::to_string(model.hits) + " fills " +
             std::to_string(head.fills) + "/" + std::to_string(model.fills) + " mapped " +
             std::to_string(head.mapped) + "/" + std::to_string(model.mapped);
    for (int s = 0; s < slots; ++s) {
      const int e = names[size_t(s)].layer * model.per_layer + names[size_t(s)].expert;
      if (e != model.slot_expert[size_t(s)] || used[size_t(s)] != model.used[size_t(s)])
        return "slot " + std::to_string(s) + " holds " + std::to_string(e) + " not " +
               std::to_string(model.slot_expert[size_t(s)]);
    }
    std::vector<uint8_t> got(contents ? bytes : 0);
    for (int e = 0; e < experts; ++e) {
      const int s = model.expert_slot[size_t(e)], at = model.place[size_t(e)];
      const uint8_t* const place = at < 0 ? nullptr : host_dev + size_t(at) * bytes;
      const uint8_t* const want = s >= 0 ? pool + size_t(s) * bytes : place;
      if (at_slot[size_t(e)] != s) return "expert " + std::to_string(e) + "'s slot";
      if (res[size_t(e)] != (s >= 0)) return "expert " + std::to_string(e) + "'s resident flag";
      if (hosts[size_t(e)] != place) return "expert " + std::to_string(e) + "'s host place";
      if (base[size_t(e)] != want) return "expert " + std::to_string(e) + "'s base";
      if (!contents) continue;
      if (place && std::memcmp(host + size_t(at) * bytes, of(e), bytes) != 0)
        return "expert " + std::to_string(e) + "'s bytes in host memory";
      if (s < 0) continue;
      CK(cuda_copy(got.data(), want, bytes, cudaMemcpyDeviceToHost));
      if (std::memcmp(got.data(), of(e), bytes) != 0) return "expert " + std::to_string(e) + "'s bytes";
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

// `rounds` rounds of a plan a layer, the layers in order, held to the model after each round.
void cache_trace(const char* what, int layers, int E, int S, int alone, size_t B, int rows, int top_k, int rounds,
                 bool graph) {
  seed("expert_cache", layers, E, S, alone, int(B), rows, top_k, int(graph));
  CacheRig rig(layers, E, S, B, alone);
  const int pairs = rows * std::min(top_k, E);
  int* ids = dev<int>(size_t(pairs) * size_t(layers));
  cudaStream_t st = nullptr;
  CK(cudaStreamCreate(&st));
  // The copies whole, or as a round's go beside its GEMMs: in two parts, the experts that leave set aside and then sent
  // home.
  const auto launch = [&](int l, int blocks, bool parts) {
    const ExpertCacheTables& t = rig.t[size_t(l)];
    expert_cache_plan(t, ids + l * pairs, pairs, st);
    const size_t part = t.bytes / 32 * 16;
    if (parts && part) {
      expert_cache_fill(t, st, blocks, 0, part, true);
      expert_cache_fill(t, st, blocks, part, 0, true);
      expert_cache_home(t, st, blocks);
    } else {
      expert_cache_fill(t, st, blocks);
    }
  };
  cudaGraph_t g = nullptr;
  cudaGraphExec_t exec = nullptr;
  if (graph) {
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int l = 0; l < layers; ++l) launch(l, 0, l % 2 == 1);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&exec, g, 0));
  }
  std::string bad;
  int at = 0;
  for (; at < rounds && bad.empty(); ++at) {
    std::vector<int> all;
    for (int l = 0; l < layers; ++l) {
      auto r = routes(E, rows, top_k, l % 3 == 2 ? 1.0 : 3.0);  // (a layer in three routes to all alike)
      if (at % 5 == 4) r[size_t(at) % r.size()] = at % 2 ? -1 : E + 7;  // what an invalid row's router may leave
      rig.model.plan(l, r);
      all.insert(all.end(), r.begin(), r.end());
    }
    CK(cuda_copy(ids, all.data(), all.size() * sizeof(int), cudaMemcpyHostToDevice));
    if (graph) CK(cudaGraphLaunch(exec, st));
    else
      for (int l = 0; l < layers; ++l) launch(l, at % 3 ? 0 : 7, at % 4 == 1);
    bad = rig.differs(at % 8 == 7 || at + 1 == rounds);
  }
  const CacheModel& m = rig.model;
  std::printf("  %-4s %-48s %d rounds: %llu found, %llu copied, %llu left%s%s\n", bad.empty() ? "ok" : "FAIL", what, at,
              (unsigned long long)m.hits, (unsigned long long)m.fills, (unsigned long long)m.mapped,
              bad.empty() ? "" : "; round ", bad.c_str());
  if (!bad.empty()) ++g_fail;
  if (exec) cudaGraphExecDestroy(exec);
  if (g) cudaGraphDestroy(g);
  CK(cudaStreamSynchronize(st));
  cudaStreamDestroy(st);
  cudaFree(ids);
}

}  // namespace

void test_expert_cache() {
  std::printf("expert cache\n");
  prepare_expert_cache();
  cache_trace("one layer, a round of one row", 1, 128, 40, 0, 4096, 1, 8, 200, false);
  cache_trace("... experts on the device alone", 1, 128, 40, 40, 4096, 1, 8, 200, true);
  cache_trace("five layers share the slots", 5, 64, 90, 0, 4096, 1, 8, 120, false);
  cache_trace("... from a captured graph, half of them alone", 5, 64, 90, 45, 4096, 1, 8, 120, true);
  cache_trace("... every slot's alone, 4 rows", 5, 64, 160, 160, 1040, 4, 8, 60, true);
  cache_trace("40 layers of 256, 5,801 slots", 40, 256, 5801, 5801, 16, 4, 8, 12, true);
  cache_trace("two layers of 1024, 64 rows", 2, 1024, 1403, 1403, 1024, 64, 16, 12, true);
  cache_trace("the most slots a cache has room for", kExpertCacheSlots / 1024, 1024, kExpertCacheSlots - 500,
              kExpertCacheSlots - 500, 16, 4, 16, 4, true);
  cache_trace("fewer slots than a round's experts", 3, 128, 12, 6, 4096, 8, 8, 40, false);
  cache_trace("33 experts, one slot", 1, 33, 1, 0, 16, 1, 4, 40, false);
}

}  // namespace flyx::optest
