// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The decode expert cache (launchers/expert_cache.cuh): its device tables held to a host model of the policy round by
// round, the bytes at every expert's places to the expert's own, and what a layer's kernels read of its routed experts
// while the copies run beside them (its times: cuda_bench expert_cache).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

#include "backends/cuda/kernels/expert_base.cuh"
#include "backends/cuda/kernels/launchers/expert_cache.cuh"
#include "flyx/cold_split.h"
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {
namespace {

// The policy on the host: what expert_cache_plan's comment says, and expert_cache_plan_split's, a slot at a time.
struct CacheModel {
  struct Move {
    int expert, slot;
  };
  int per_layer = 0, room = 0;
  uint32_t layers = 1, tick = 0;
  uint64_t hits = 0, fills = 0, mapped = 0;
  std::vector<int> slot_expert, expert_slot;
  std::vector<int> place;  // an expert's host place (-1: it is on the device alone)
  std::vector<uint32_t> used;
  std::vector<uint8_t> handed;  // the last split's experts, and all of them so far
  uint64_t taken = 0;

  // A nonnegative share splits misses with the CPU when the last visit is answered.
  void plan(const std::vector<int>& ids, int share, bool answered, flyx_cold_split policy, int n_rows) {
    ++tick;
    std::vector<char> routed(size_t(per_layer), 0);
    for (int e : ids)
      if (e >= 0 && e < per_layer) routed[size_t(e)] = 1;
    std::vector<int> misses;
    for (int e = 0; e < per_layer; ++e) {
      if (!routed[size_t(e)]) continue;
      const int s = expert_slot[size_t(layer * per_layer + e)];
      if (s == kExpertCacheHost) misses.push_back(layer * per_layer + e);
      else ++hits;
      if (s >= 0) used[size_t(s)] = tick;
    }
    handed.assign(size_t(experts), 0);
    if (share >= 0 && answered) {
      std::vector<int> order;  // the misses by first occurrence, then stably by their rows
      for (int e : ids)
        if (std::find(misses.begin(), misses.end(), e) != misses.end() &&
            std::find(order.begin(), order.end(), e) == order.end())
          order.push_back(e);
      const auto rows = [&](int e) { return std::count(ids.begin(), ids.end(), e); };
      order.erase(std::remove_if(order.begin(), order.end(), [&](int e) { return rows(e) > kHybridMaxRows; }),
                  order.end());
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rows(a) < rows(b); });
      int most = std::min(int(std::lround(double(misses.size()) * share / 1000.0)), kHybridMaxJobs);
      if (policy.gpu_read_ns) {
        std::vector<int> jobs;
        for (int e : order) jobs.push_back(int(rows(e)));
        const int available = slots - int(std::count(used.begin(), used.end(), tick));
        most = cold_split::choose_cache(policy, n_rows, int(misses.size()), available, jobs.data(),
                                        std::min(int(jobs.size()), kHybridMaxJobs));
      }
      for (int i = 0; i < std::min(most, int(order.size())); ++i) handed[size_t(order[size_t(i)])] = 1;
      const size_t before = misses.size();
      misses.erase(std::remove_if(misses.begin(), misses.end(), [&](int e) { return handed[size_t(e)] != 0; }),
                   misses.end());
      taken += before - misses.size();
      mapped += before - misses.size();
    }
    for (int e : misses) {
      int victim = -1;
      const auto taken = [&](int s) {
        return std::any_of(moves.begin(), moves.end(), [&](Move m) { return m.slot == s; });
      };
      for (int s = 0; s < int(used.size()) && int(moves.size()) < room; ++s)
        if (tick - used[size_t(s)] >= layers && (victim < 0 || tick - used[size_t(s)] > tick - used[size_t(victim)]) &&
            !taken(s))
          victim = s;
      if (victim < 0) {
        ++mapped;
        continue;
      }
      moves.push_back({e, victim});
      expert_slot[size_t(e)] = kExpertCacheRoom;
      used[size_t(victim)] = tick;
      ++fills;
    }
  }

  // Layer `cut`'s moves are undone: its round ended before their copies out.
  void settle(int cut = -1) {
    for (const Move m : moves) {
      if (m.expert / per_layer == cut) {
        expert_slot[size_t(m.expert)] = kExpertCacheHost;
        continue;
      }
      const int out = std::exchange(slot_expert[size_t(m.slot)], m.expert);
      expert_slot[size_t(out)] = kExpertCacheHost;
      expert_slot[size_t(m.expert)] = m.slot;
      if (place[size_t(out)] < 0) std::swap(place[size_t(out)], place[size_t(m.expert)]);
    }
    moves.clear();
  }
};

// Of each pair's expert (an invalid id: none), a sum of the words [lo, hi) that tells them and their places apart, read
// as the experts' GEMMs do: wherever expert_group_base finds the part `gt` names.
__global__ void k_expert_sums(ExpertGroupTable gt, const int* ids, int experts, uint32_t lo, uint32_t hi,
                              uint32_t* sums) {
  const int e = ids[blockIdx.x];
  if (unsigned(e) >= unsigned(experts)) return;
  const uint32_t* const words = reinterpret_cast<const uint32_t*>(expert_group_base(gt, e));
  uint32_t sum = 0;
  for (uint32_t i = lo + threadIdx.x; i < hi; i += blockDim.x) sum += words[i] * (2 * i + 1);
  atomicAdd(&sums[blockIdx.x], sum);
}

uint32_t words_sum(const uint32_t* words, uint32_t lo, uint32_t hi) {
  uint32_t sum = 0;
  for (uint32_t i = lo; i < hi; ++i) sum += words[i] * (2 * i + 1);
  return sum;
}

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

  CacheRig(int layers, int E, int S, size_t B, int alone, int room)
      : t(size_t(layers)), experts(layers * E), slots(S), bytes(B), own(size_t(layers * E) * B / 4) {
    const size_t N = size_t(experts);
    CK(cudaHostAlloc(&host, N * B, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&host_dev, host, 0));
    std::uniform_int_distribution<uint32_t> word;
    for (uint32_t& w : own) w = word(rng);
    std::memset(host, 0, N * B);
    pool = put(std::vector<uint8_t>(size_t(S) * B, 0));
    model.per_layer = E;
    model.room = room;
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
    uint32_t* const due = put(std::vector<uint32_t>(N, 0));
    for (int l = 0; l < layers; ++l)
      layer_tables.push_back({expert_slot + l * E, due + l * E, base_at + l * E, host_at + l * E, resident_at + l * E});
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
    all.ahead = std::max<size_t>(16, B / 32 * 16);
    all.room_experts = room;
    all.moves = put(std::vector<ExpertCacheMove>(size_t(room)));
    all.room = put(std::vector<uint8_t>(size_t(room) * B));
    for (int l = 0; l < layers; ++l) {
      all.layer = l;
      all.due = due + l * E;
      all.visit = put(std::vector<ExpertCacheVisit>(1));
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

  // Layer l's table as the GEMMs that read `part` of its experts take it.
  ExpertGroupTable table(int l, uint32_t part) const {
    ExpertGroupTable gt;
    const ExpertCacheLayerTables& at = layer_tables[size_t(l)];
    gt.group_base = at.bases;
    gt.group_experts = 1;
    gt.arrivals = {at.due, &t[size_t(l)].visit->chunks, at.hosts, part};
    return gt;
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
    const auto due = read(layer_tables[0].due, N);
    const auto base = read(layer_tables[0].bases, N), hosts = read(layer_tables[0].hosts, N);
    if (head.slots != slots || head.tick != model.tick || head.moves) return "slots, tick or moves";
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
      if (res[size_t(e)] != (s >= 0) || due[size_t(e)]) return "expert " + std::to_string(e) + "'s flags";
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

// share: the thousandths of its misses a plan leaves to the CPU (expert_cache_plan_split; -1: expert_cache_plan), some
// plans finding the last visit refused and some unanswered.
void cache_trace(const char* what, int E, int S, int P, int held, size_t B, int rows, int top_k, int plans,
                 bool graph, int share = -1, flyx_cold_split policy = {}, bool expect_auto_cpu = false) {
  seed("expert_cache", E, S, P, held, int(B), rows, top_k, int(graph));
  CacheRig rig(E, S, P, B, held);
  const int pairs = rows * std::min(top_k, E);
  const size_t n_ids = size_t(pairs) * size_t(layers);
  int *ids = dev<int>(n_ids), *ids_late = dev<int>(n_ids);
  const size_t n_sums = n_ids * 2;
  uint32_t* sums = dev<uint32_t>(n_sums);
  cudaStream_t st = nullptr, in = nullptr, out = nullptr;
  cudaEvent_t planned = nullptr, landed = nullptr, read = nullptr, left = nullptr;
  CK(cudaStreamCreate(&st));
  ExpertCacheSplit split;
  HybridMailbox* box = nullptr;
  if (share >= 0) {
    void* mapped = nullptr;
    CK(cudaHostAlloc(&mapped, sizeof(HybridMailbox), cudaHostAllocMapped));
    std::memset(mapped, 0, sizeof(HybridMailbox));
    box = static_cast<HybridMailbox*>(mapped);
    split.box = box;
    split.visit = dev<HybridVisit>(1);
    CK(cudaMemset(split.visit, 0, sizeof(HybridVisit)));
    split.handed = dev<uint8_t>(size_t(E));
    split.share_milli = share;
    split.policy = policy;
    split.rows = rows;
  }
  const auto plan = [&] {
    if (share >= 0) expert_cache_plan_split(rig.t, split, ids, pairs, st);
    else expert_cache_plan(rig.t, ids, pairs, st);
  };
  cudaGraph_t g = nullptr;
  cudaGraphExec_t exec = nullptr;
  if (graph) {
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    plan();
    expert_cache_fill(rig.t, st);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&exec, g, 0));
  }
  std::string bad;
  int at = 0;
  for (; at < plans && bad.empty(); ++at) {
    auto r = routes(E, rows, top_k, 3.0);
    // Exercise every slot when routing to all experts, or every miss when starting empty.
    if (at == 0 && (pairs == E || (!held && !P && pairs < E))) std::iota(r.begin(), r.end(), 0);
    if (at % 5 == 4) r[size_t(at) % r.size()] = at % 2 ? -1 : E + 7;  // what an invalid row's router may leave
    CK(cuda_copy(ids, r.data(), r.size() * 4, cudaMemcpyHostToDevice));
    const bool answered = at % 7 != 3;
    if (share >= 0) {
      const uint32_t gen = uint32_t(at) + 1;
      CK(cuda_copy(&split.visit->gen, &gen, sizeof gen, cudaMemcpyHostToDevice));
      box->ticket = !answered ? gen - 1 : at % 7 == 5 ? gen | kHybridRefused : gen;
    }
    if (graph) {
      CK(cudaGraphLaunch(exec, st));
    } else {
      plan();
      const int blocks = at % 3 ? 0 : 7;
      const size_t part = rig.t.bytes / 32 * 16;  // the copies in two parts, as a latent block's go beside it
      if (at % 4 == 1 && part) {
        expert_cache_fill(rig.t, st, blocks, 0, part);
        expert_cache_fill(rig.t, st, blocks, part);
      } else {
        expert_cache_fill(rig.t, st, blocks);
      }
    }
    rig.model.plan(r, share, answered, policy, rows);
    bad = rig.differs(at % 8 == 7 || at + 1 == plans);
    if (share >= 0 && bad.empty()) {
      if (rig.read(split.handed, size_t(E)) != rig.model.handed) bad = "the CPU's experts";
      if (rig.read(split.visit, 1)[0].copied != rig.model.fills) bad = "the visit's copies";
    }
  }
  const CacheModel& m = rig.model;
  const bool expect_cpu = policy.gpu_read_ns ? expect_auto_cpu : share > 0;
  if (bad.empty() && expect_cpu != (m.taken > 0)) bad = "no expert, or one, for the CPU";
  std::printf("  %-4s %-48s %d plans: %llu fixed, %llu found, %llu copied, %llu left (%llu to the CPU)%s%s\n",
              bad.empty() ? "ok" : "FAIL", what, at, (unsigned long long)m.pinned, (unsigned long long)m.hits,
              (unsigned long long)m.fills, (unsigned long long)m.mapped, (unsigned long long)m.taken,
              bad.empty() ? "" : "; plan ", bad.empty() ? "" : bad.c_str());
  if (!bad.empty()) ++g_fail;
  if (exec) cudaGraphExecDestroy(exec);
  if (g) cudaGraphDestroy(g);
  CK(cudaStreamSynchronize(st));
  cudaStreamDestroy(st);
  cudaFree(ids);
  if (box) {
    cudaFree(split.visit);
    cudaFree(split.handed);
    cudaFreeHost(box);
  }
}

}  // namespace

void test_expert_cache() {
  std::printf("expert cache\n");
  cache_trace("a round of one row", 128, 40, 0, 40, 4096, 1, 8, 200, false);
  cache_trace("... from a captured graph", 128, 40, 0, 40, 4096, 1, 8, 200, true);
  cache_trace("512 experts, 16 rows", 512, 260, 0, 260, 2064, 16, 10, 60, true);
  cache_trace("... some fixed, slots empty at first", 512, 200, 57, 120, 4112, 4, 10, 60, false);
  cache_trace("... few slots, none fixed", 512, 100, 0, 100, 1040, 4, 10, 60, false);
  cache_trace("1024 experts, 64 rows", 1024, 700, 20, 700, 1024, 64, 16, 24, true);
  cache_trace("fewer slots than a round's experts", 128, 12, 3, 12, 4096, 8, 8, 60, false);
  cache_trace("33 experts, one slot", 33, 1, 0, 0, 16, 1, 4, 40, false);
  cache_trace("split with the CPU: a round of one row", 512, 200, 0, 200, 4096, 1, 10, 120, false, 500);
  cache_trace("... from a captured graph, 16 rows", 512, 260, 0, 260, 2064, 16, 10, 60, true, 400);
  cache_trace("... every miss, some fixed, slots empty", 512, 100, 57, 60, 1040, 4, 10, 60, false, 1000);
  cache_trace("... fewer slots than a round's experts", 128, 12, 3, 12, 4096, 8, 8, 60, false, 300);
  cache_trace("... no share", 128, 40, 0, 40, 4096, 2, 8, 40, false, 0);
  cache_trace("... 2 per thousand of 256 misses rounds to one", 256, 16, 0, 0, 1024, 16, 16, 1, true, 2);
  flyx_cold_split policy{100, 130, 110, 140, 10, 1, 110, 15, 1, 10};
  cache_trace("auto, all slots hit and four misses", 8, 4, 0, 4, 1024, 2, 4, 1, true, 0, policy);
  cache_trace("fixed share, all slots hit and four misses", 8, 4, 0, 4, 1024, 2, 4, 1, true, 500);
  cache_trace("auto, one row", 512, 64, 0, 0, 4096, 1, 10, 60, false, 0, policy, true);
  cache_trace("auto, captured, repeated routes", 128, 40, 0, 0, 1024, 16, 8, 60, true, 0, policy, true);
  policy.shared_gpu_ns = 0;
  cache_trace("auto, no DDR sample", 512, 64, 0, 0, 4096, 1, 10, 40, true, 1000, policy);
}

}  // namespace flyx::optest
