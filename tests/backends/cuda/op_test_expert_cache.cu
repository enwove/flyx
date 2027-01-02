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
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "flyx/cold_split.h"
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {
namespace {

// The policy on the host: what expert_cache_plan's comment says, a slot at a time.  An expert is its number among those
// of every layer (E a layer).
struct CacheModel {
  struct Move {
    int expert, slot;
  };
  int per_layer = 0, room = 0;
  uint32_t layers = 1, tick = 0;
  uint64_t hits = 0, fills = 0, mapped = 0;
  std::vector<int> slot_expert, expert_slot;  // slot_expert is -1 for a vacant slot
  std::vector<int> place;  // an expert's host place (-1: it is on the device alone)
  std::vector<uint32_t> used;
  std::vector<uint8_t> reused;
  std::vector<Move> moves;

  std::vector<uint8_t> handed;
  std::vector<uint32_t> decode_counts;
  uint64_t taken = 0;

  void plan(int layer, const std::vector<int>& ids, const ExpertCacheSplit* split, bool answered, bool busy) {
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
      if (s >= 0) {
        used[size_t(s)] = tick;
        reused[size_t(s)] = 1;
      }
    }
    const auto available = [&](int s) {
      return (slot_expert[size_t(s)] < 0 || tick - used[size_t(s)] >= layers) &&
             std::none_of(moves.begin(), moves.end(), [&](Move m) { return m.slot == s; });
    };
    const auto age = [&](int s) -> uint64_t {
      if (slot_expert[size_t(s)] < 0) return UINT64_MAX;
      const uint64_t elapsed = tick - used[size_t(s)];
      return reused[size_t(s)] ? (elapsed + 1) / 2 : elapsed;
    };
    const int offset = layer * per_layer;
    if (split) std::fill_n(handed.begin() + offset, per_layer, uint8_t(0));
    if (busy) {
      mapped += misses.size();
      return;
    }
    const int places = room + int(std::count(slot_expert.begin(), slot_expert.end(), -1));
    if (split && answered) {
      std::vector<int> order;
      for (int e : ids)
        if (std::find(misses.begin(), misses.end(), e + offset) != misses.end() &&
            std::find(order.begin(), order.end(), e) == order.end())
          order.push_back(e);
      const auto rows = [&](int e) { return std::count(ids.begin(), ids.end(), e); };
      order.erase(std::remove_if(order.begin(), order.end(), [&](int e) { return rows(e) > kHybridMaxRows; }),
                  order.end());
      std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        if (rows(a) != rows(b)) return rows(a) < rows(b);
        return split->policy.gpu_read_ns && !decode_counts.empty() &&
               decode_counts[size_t(offset + a)] < decode_counts[size_t(offset + b)];
      });
      int most = std::min(int(std::lround(double(misses.size()) * split->share_milli / 1000.0)), kHybridMaxJobs);
      if (split->policy.gpu_read_ns) {
        std::vector<int> jobs;
        for (int e : order) jobs.push_back(int(rows(e)));
        int free = 0;
        for (int s = 0; s < int(used.size()); ++s) free += available(s);
        most = cold_split::choose_cache(split->policy, split->rows, int(misses.size()),
                                        std::min(free, places - int(moves.size())), jobs.data(),
                                        std::min(int(jobs.size()), kHybridMaxJobs)).covered;
      }
      for (int i = 0; i < std::min(most, int(order.size())); ++i) handed[size_t(offset + order[size_t(i)])] = 1;
    }
    for (int e : misses) {
      if (split && handed[size_t(e)]) {
        ++mapped;
        ++taken;
        continue;
      }
      int victim = -1;
      for (int s = 0; s < int(used.size()) && int(moves.size()) < places; ++s)
        if ((victim < 0 || age(s) > age(victim)) && available(s)) victim = s;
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
        if (slot_expert[size_t(m.slot)] < 0) used[size_t(m.slot)] = 0;
        expert_slot[size_t(m.expert)] = kExpertCacheHost;
        continue;
      }
      const int out = std::exchange(slot_expert[size_t(m.slot)], m.expert);
      reused[size_t(m.slot)] = 0;
      expert_slot[size_t(m.expert)] = m.slot;
      if (out < 0) continue;
      expert_slot[size_t(out)] = kExpertCacheHost;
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

// A cache as the backend lays it out: `layers` layers of E experts, S slots of which the last `vacant` are empty,
// and in pinned host memory the copies of all but `alone` of the experts.
struct CacheRig {
  std::vector<ExpertCacheTables> t;  // by layer
  CacheModel model;
  int experts, slots;  // of every layer
  size_t bytes;
  std::vector<uint32_t> own;  // every expert's bytes
  uint8_t *host = nullptr, *host_dev = nullptr, *pool = nullptr;
  std::vector<ExpertCacheLayerTables> layer_tables;
  std::vector<void*> held;

  CacheRig(int layers, int E, int S, size_t B, int alone, int room, int vacant = 0)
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
    model.tick = vacant ? uint32_t(S) : ~0u - 3 * model.layers;  // full: wrap in the fourth round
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
      if (s >= S - vacant) {
        model.slot_expert.push_back(-1);
        model.used.push_back(0);
        names.push_back({UINT16_MAX, 0});
        continue;
      }
      CK(cuda_copy(slot_base.back(), of(e), B, cudaMemcpyHostToDevice));
      bases[size_t(e)] = slot_base.back();
      resident[size_t(e)] = 1;
      model.expert_slot[size_t(e)] = s;
      model.slot_expert.push_back(e);
      model.used.push_back(vacant ? uint32_t(s + 1) : model.tick - uint32_t(s));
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
    head.vacant = vacant;
    head.layers = model.layers;
    head.tick = model.tick;
    ExpertCacheTables all;
    all.head = put(std::vector{head});
    all.slot_expert = put(names, N);
    all.slot_used = put(model.used, (N + 3) / 4 * 4);  // the planner reads four ages per thread
    model.reused.assign(size_t(S), 0);
    all.slot_reused = put(model.reused);
    all.slot_base = put(slot_base, N);
    all.layers = put(layer_tables);
    all.experts = E;
    all.most_slots = experts;
    all.bytes = B;
    all.ahead = std::max<size_t>(16, B / 32 * 16);
    all.room_experts = room;
    all.moves = put(std::vector<ExpertCacheMove>(N));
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
    if (read(t[0].slot_reused, size_t(slots)) != model.reused) return "slot reuse";
    const auto at_slot = read(layer_tables[0].expert_slot, N);
    const auto res = read(layer_tables[0].resident, N);
    const auto due = read(layer_tables[0].due, N);
    const auto base = read(layer_tables[0].bases, N), hosts = read(layer_tables[0].hosts, N);
    if (head.vacant != std::count(model.slot_expert.begin(), model.slot_expert.end(), -1)) return "vacancies";
    if (head.slots != slots || head.tick != model.tick || head.moves) return "slots, tick or moves";
    if (head.hits != model.hits || head.fills != model.fills || head.mapped != model.mapped)
      return "counts: hits " + std::to_string(head.hits) + "/" + std::to_string(model.hits) + " fills " +
             std::to_string(head.fills) + "/" + std::to_string(model.fills) + " mapped " +
             std::to_string(head.mapped) + "/" + std::to_string(model.mapped);
    for (int s = 0; s < slots; ++s) {
      const ExpertCacheName name = names[size_t(s)];
      const int e = name.vacant() ? -1 : name.layer * model.per_layer + name.expert;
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

// Check readiness before settlement clears the flags. A stalled reader could otherwise get the right
// bytes from the host even if the last short batch never published its part.
void partial_batches() {
  seed("expert_cache_partial_batches");
  CacheRig rig(1, 2, 2, 10 * 4096 + 16, /*alone=*/0, /*room=*/2, /*vacant=*/2);
  const auto& t = rig.t[0];
  expert_cache_plan(t, rig.put(std::vector<int>{0}), 1, TL);
  expert_cache_in(t, TL.st);
  CK(cudaStreamSynchronize(TL.st));
  const auto move = rig.read(t.moves, 1)[0];
  if (move.left[0] || move.left[1] || rig.read(t.due, 1)[0] != kExpertInRoom ||
      rig.read(t.visit, 1)[0].chunks != 11) {
    std::printf("  FAIL expert cache: five chunks ahead and five plus a tail down\n");
    ++g_fail;
  }
}

// An older resident with a hit can beat a newer one-off fill, but ages out if the text changes.
void reuse_across_wrap() {
  seed("expert_cache_reuse");
  CacheRig rig(1, 8, 2, 48, /*alone=*/0, /*room=*/1);
  CacheModel& m = rig.model;
  const auto& t = rig.t[0];
  const int hot = m.slot_expert[0];
  std::vector<int> cold;
  for (int e = 0; e < m.per_layer; ++e)
    if (m.expert_slot[size_t(e)] == kExpertCacheHost) cold.push_back(e);
  const auto visit = [&](int e) {
    m.plan(0, {e}, nullptr, false, false);
    expert_cache_plan(t, rig.put(std::vector<int>{e}), 1, TL);
    expert_cache_in(t, TL.st);
    expert_cache_out(t, TL.st);
    expert_cache_settle(t, TL.st);
    m.settle();
  };
  visit(hot);
  visit(cold[0]);
  visit(-1);
  visit(-1);
  visit(cold[1]);  // ages 4 and 3 across clock wrap, effective ages 2 and 3
  const bool kept = m.slot_expert[0] == hot && rig.differs(true).empty();
  visit(cold[2]);  // effective ages 3 and 1
  if (!kept || m.slot_expert[0] != cold[2] || !rig.differs(true).empty()) {
    std::printf("  FAIL expert cache reuse across clock wrap\n");
    ++g_fail;
  }
}

// Fewer slots than layers. Every visit asks for one host expert. Two layers may reserve slots
// before either settles, and a failed visit must leave a vacancy available to the next one.
void vacant_slots() {
  seed("expert_cache_vacant");
  constexpr int E = 33;
  CacheRig rig(5, E, 3, 48, /*alone=*/1, /*room=*/1, /*vacant=*/2);
  CacheModel& m = rig.model;
  enum class Visit { complete, busy, no_in, no_out };
  const auto visit = [&](int layer, Visit how) {
    ExpertCacheTables t = rig.t[size_t(layer)];
    if (how == Visit::busy) t.cpu_busy = rig.put(std::vector<uint32_t>{1});
    int e = 0;
    while (m.expert_slot[size_t(layer * E + e)] != kExpertCacheHost) ++e;
    m.plan(layer, {e}, nullptr, false, how == Visit::busy);
    expert_cache_plan(t, rig.put(std::vector<int>{e}), 1, TL);
    if (how == Visit::no_in) return;
    expert_cache_in(t, TL.st);
    if (how != Visit::no_out) expert_cache_out(t, TL.st);
  };
  const auto settle = [&](const char* what, int cut = -1) {
    m.settle(cut);
    expert_cache_settle(rig.t[0], TL.st);
    const std::string bad = rig.differs(true);
    if (!bad.empty()) {
      std::printf("  FAIL vacant slots: %s: %s\n", what, bad.c_str());
      ++g_fail;
    }
  };
  visit(0, Visit::no_in);  // tick 4: no occupied slot is old enough
  settle("cut before in", 0);
  visit(1, Visit::complete);
  visit(2, Visit::no_out);
  settle("two reservations, cut before out", 2);
  visit(3, Visit::busy);
  settle("CPU still reading");

  // The next tick wraps to zero. Slot 0's age is UINT32_MAX (turn zero), slot 1 is
  // occupied at tick zero, and slot 2 is vacant. Only slot 2 should be filled.
  ExpertCacheHead head = rig.read(rig.t[0].head, 1)[0];
  head.tick = m.tick = UINT32_MAX;
  m.used = {1, 0, 0};
  CK(cuda_copy(rig.t[0].head, &head, sizeof(head), cudaMemcpyHostToDevice));
  CK(cuda_copy(rig.t[0].slot_used, m.used.data(), m.used.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  visit(4, Visit::complete);
  visit(0, Visit::complete);
  settle("vacant before oldest at clock wrap");
}

// How a trace's rounds launch their copies: in line, each layer's settled at once; on streams of their own beside the
// kernels that read the experts; or held back until those are done, which then find every copy stalled.
enum Copies { kInLine, kBeside, kStalled };

// `rounds` rounds of a visit a layer, the layers in order, held to the model after each round.  One in seven of those
// launched kernel by kernel ends halfway through a layer, as a round that fails does, before or after its copies in.
void cache_trace(const char* what, int layers, int E, int S, int alone, size_t B, int rows, int top_k, int rounds,
                 Copies copies, bool graph, int share = -1, flyx_cold_split policy = {}, bool expect_auto_cpu = false,
                 int vacant = 0) {
  seed("expert_cache", layers, E, S, alone, int(B), rows, top_k, int(copies) * 2 + int(graph));
  CacheRig rig(layers, E, S, B, alone, std::max(8, layers * 3 / 2), vacant);
  const int pairs = rows * std::min(top_k, E);
  const size_t n_ids = size_t(pairs) * size_t(layers);
  ExpertCacheSplit split;
  HybridMailbox* box = nullptr;
  uint32_t* busy = nullptr;
  uint32_t *counts = nullptr, *counts_late = nullptr;
  if (share >= 0) {
    CK(cudaHostAlloc(&box, sizeof(HybridMailbox), cudaHostAllocMapped));
    std::memset(box, 0, sizeof(*box));
    CK(cudaHostAlloc(&busy, size_t(layers) * sizeof(uint32_t), cudaHostAllocMapped));
    for (int l = 0; l < layers; ++l) rig.t[size_t(l)].cpu_busy = busy + l;
    rig.model.handed.resize(size_t(rig.experts));
    split = {box, rig.put(std::vector<HybridVisit>(1)), rig.put(rig.model.handed), share, policy, rows};
    if (graph) {
      // Ties and saturated counters. Fixed shares must still ignore these counts.
      for (int e = 0; e < rig.experts; ++e)
        rig.model.decode_counts.push_back(e % 5 ? uint32_t(e % 3) : UINT32_MAX);
      counts_late = rig.put(rig.model.decode_counts);
      counts = rig.put(rig.model.decode_counts);
    }
  }
  int *ids = dev<int>(n_ids), *ids_late = dev<int>(n_ids);
  const size_t n_sums = n_ids * 2;
  uint32_t* sums = dev<uint32_t>(n_sums);
  cudaStream_t st = nullptr, in = nullptr, out = nullptr;
  cudaEvent_t planned = nullptr, landed = nullptr, read = nullptr, left = nullptr;
  CK(cudaStreamCreate(&st));
  CK(cudaStreamCreateWithPriority(&in, cudaStreamNonBlocking, -1));
  CK(cudaStreamCreateWithFlags(&out, cudaStreamNonBlocking));
  for (cudaEvent_t* e : {&planned, &landed, &read, &left}) CK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
  const auto follow = [](cudaStream_t after, cudaEvent_t e, cudaStream_t before) {
    CK(cudaEventRecord(e, before));
    CK(cudaStreamWaitEvent(after, e, 0));
  };
  const bool in_line = copies == kInLine;
  KernelOptions early;
  early.pdl = true;
  Launch on;
  on.st = st;
  on.opt = &early;
  // `wide`: copies of more blocks than chunks, or than a few; `cut`: the round ends here.
  bool split_plan = box != nullptr;
  const auto visit = [&](int l, bool wide, bool cut) {
    const ExpertCacheTables& t = rig.t[size_t(l)];
    int* const mine = ids + l * pairs;
    const uint32_t ahead = uint32_t(t.ahead / 4), words = uint32_t(t.bytes / 4);
    // A plan that starts early must wait for both the router's ids and its decode counts.
    if (graph) {
      LateSpan routed[2]{{mine, ids_late + l * pairs, size_t(pairs) * sizeof(int)}};
      if (counts) routed[1] = {counts + l * E, counts_late + l * E, size_t(E) * sizeof(uint32_t)};
      write_late(routed, counts ? 2 : 1, st, 2000);
    }
    if (split_plan) {
      ExpertCacheSplit layer_split = split;
      layer_split.handed += l * E;
      if (counts) layer_split.decode_counts = counts + l * E;
      expert_cache_plan_split(t, layer_split, mine, pairs, on);
    } else {
      expert_cache_plan(t, mine, pairs, on);
    }
    if (cut && wide) return;
    const auto copy_in = [&](cudaStream_t on) { wide ? expert_cache_in(t, on, 128) : expert_cache_in(t, on); };
    if (in_line) copy_in(st);
    if (copies == kBeside) {
      follow(in, planned, st);
      copy_in(in);
    }
    if (cut) return;
    uint32_t* const at = sums + size_t(l) * size_t(pairs) * 2;
    k_expert_sums<<<pairs, 64, 0, st>>>(rig.table(l, kExpertAheadDue), mine, E, 0, ahead, at);
    k_expert_sums<<<pairs, 64, 0, st>>>(rig.table(l, kExpertAheadDue | kExpertDownDue), mine, E, ahead, words,
                                        at + pairs);
    if (copies == kStalled) {
      follow(in, planned, st);
      copy_in(in);
    }
    if (!in_line) {
      follow(out, read, st);
      follow(out, landed, in);
    }
    expert_cache_out(t, in_line ? st : out, wide ? 128 : 4);
    if (in_line) expert_cache_settle(t, st);
  };
  const auto round = [&](bool wide, int cut) {
    CK(cudaMemsetAsync(sums, 0, n_sums * sizeof(uint32_t), st));
    for (int l = 0; l < (cut < 0 ? layers : cut + 1); ++l) visit(l, wide, l == cut);
    if (in_line) return;
    follow(st, landed, in);
    follow(st, left, out);
    expert_cache_settle(rig.t[0], st);
  };
  cudaGraph_t g = nullptr;
  cudaGraphExec_t exec = nullptr;
  if (graph) {
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    round(false, -1);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&exec, g, 0));
  }
  std::string bad;
  int at = 0;
  for (; at < rounds && bad.empty(); ++at) {
    std::vector<int> all;
    const bool answered = at % 7 != 3;
    if (box) {
      const uint32_t gen = uint32_t(at) + 1;
      CK(cuda_copy(&split.visit->gen, &gen, sizeof gen, cudaMemcpyHostToDevice));
      box->ticket = !answered ? gen - 1 : at % 7 == 5 ? gen | kHybridRefused : gen;
      // A late job on another sequence can still own this layer's host places. Test that a plan with no
      // split also respects that hold, and that the next visit can copy again.
      split_plan = graph || at % 11 != 7;
      for (int l = 0; l < layers; ++l) busy[l] = !split_plan || (at % 11 == 6 && at % layers == l);
    }
    const int cut = copies == kBeside && !graph && at % 7 == 6 ? at % layers : -1;
    for (int l = 0; l < layers; ++l) {
      auto r = routes(E, rows, top_k, l % 3 == 2 ? 1.0 : 3.0);  // (a layer in three routes to all alike)
      if (box && at == 0 && pairs == E) std::iota(r.begin(), r.end(), 0);
      if (at % 5 == 4) r[size_t(at) % r.size()] = at % 2 ? -1 : E + 7;  // what an invalid row's router may leave
      if (cut < 0 || l <= cut) rig.model.plan(l, r, split_plan ? &split : nullptr, answered, busy && busy[l]);
      if (in_line) rig.model.settle();
      all.insert(all.end(), r.begin(), r.end());
    }
    rig.model.settle(cut);
    CK(cuda_copy(graph ? ids_late : ids, all.data(), n_ids * sizeof(int), cudaMemcpyHostToDevice));
    if (graph) CK(cudaGraphLaunch(exec, st));
    else round(at % 3 == 0, cut);
    bad = rig.differs(at % 8 == 7 || at + 1 == rounds);
    if (box && bad.empty()) {
      if (rig.read(split.handed, size_t(rig.experts)) != rig.model.handed) bad = "the CPU's experts";
      if (rig.read(&split.visit->cache.copied, 1)[0] != rig.model.fills) bad = "the visit's copies";
    }
    const auto got = rig.read(sums, n_sums);
    const uint32_t ahead = uint32_t(rig.t[0].ahead / 4), words = uint32_t(B / 4);
    for (size_t p = 0; p < all.size() && bad.empty(); ++p) {
      const size_t l = p / size_t(pairs), first = (p + l * size_t(pairs));
      if (unsigned(all[p]) >= unsigned(E) || (cut >= 0 && int(l) >= cut)) continue;
      const auto* own = reinterpret_cast<const uint32_t*>(rig.of(int(l) * E + all[p]));
      if (got[first] != words_sum(own, 0, ahead) || got[first + size_t(pairs)] != words_sum(own, ahead, words))
        bad = "layer " + std::to_string(l) + " read other bytes of expert " + std::to_string(all[p]);
    }
  }
  const CacheModel& m = rig.model;
  const bool expect_cpu = policy.gpu_read_ns ? expect_auto_cpu : share > 0;
  if (bad.empty() && expect_cpu != (m.taken > 0)) bad = "no expert, or one, for the CPU";
  std::printf("  %-4s %-48s %d rounds: %llu found, %llu copied, %llu left%s%s\n", bad.empty() ? "ok" : "FAIL", what, at,
              (unsigned long long)m.hits, (unsigned long long)m.fills, (unsigned long long)m.mapped,
              bad.empty() ? "" : "; round ", bad.c_str());
  if (!bad.empty()) ++g_fail;
  if (exec) cudaGraphExecDestroy(exec);
  if (g) cudaGraphDestroy(g);
  for (cudaStream_t s : {st, in, out}) {
    CK(cudaStreamSynchronize(s));
    cudaStreamDestroy(s);
  }
  for (cudaEvent_t e : {planned, landed, read, left}) cudaEventDestroy(e);
  for (void* p : std::initializer_list<void*>{ids, ids_late, sums}) cudaFree(p);
  if (box) {
    CK(cudaFreeHost(busy));
    CK(cudaFreeHost(box));
  }
}

void split_timing(flyx_cold_split policy) {
  const auto check = [](bool ok, const char* what) {
    if (ok) return;
    std::printf("  FAIL cache split timing: %s\n", what);
    ++g_fail;
  };
  CacheSplitTiming t;
  const int paired[] = {0, 1, 1, 0, 0, 1, 1, 0};
  for (int expected : paired) {
    const int take = t.begin(1, 1, 0, 1, 100);
    check(take == expected, "paired observations");
    t.finish(take ? 120 : 200, take, false);
  }
  check(t.begin(2, 1, 0, 1, 100) == 0, "independent row counts");
  t.finish(200, 0, false);
  check(t.begin(1, 3, 0, 1, 100) == 0, "independent miss counts");
  t.finish(200, 0, false);
  check(t.begin(1, 3, 1, 2, 100) == 1, "restart the pair when the priced split changes");
  t.finish(200, 1, false);
  check(t.begin(1, 3, 0, 1, 100) == 0, "a small miss count relearns a previous pair");
  t.finish(200, 0, false);
  check(t.begin(1, 1, 0, 1, 100) == 1, "prefer the faster handoff");
  t.finish(101, 0, false);
  check(!t.start && t.samples[0][0].visits == 8 && t.samples[0][0].ns[1] == 20, "ignore an unsent job");
  CacheSplitTiming refused = t;
  check(refused.begin(1, 1, 0, 1, 100) == 1, "retry an unsent job");
  refused.finish(101, 1, true);
  for (int i = 9; i < 32; ++i) {
    check(refused.begin(1, 1, 0, 1, 100) == 0, "a refusal cannot win even when copying slows down");
    refused.finish(2000, 0, false);
  }
  check(refused.begin(1, 1, 0, 1, 100) == 1, "recheck the handoff");
  for (int i = 0; i < 8; ++i) {
    const int take = t.begin(1, 1, 0, 1, 100);
    t.finish(take ? 500 : 200, take, false);
  }
  check(t.begin(1, 1, 0, 1, 100) == 0, "switch back when the handoff slows down");

  // A covered CPU prefix can miss its deadline even without a larger candidate.
  // Retry on completed visits, independently of the layer's miss count.
  {
    CacheSplitTiming busy;
    check(busy.begin(4, 9, 3, 6, 100) == 3, "start at the covered prefix");
    busy.finish(200, 3, true);
    check(busy.begin(1, 9, 3, 6, 100) == 3, "independent row counts during backoff");
    busy.finish(200, 3, false);
    check(busy.begin(4, 16, 8, 8, 100) == 2, "reduce even a full mailbox");
    busy.finish(200, 0, false);
    check(busy.begin(4, 9, 3, 6, 100) == 2, "an unsent job cannot advance recovery");
    busy.finish(200, 2, true);
    check(busy.begin(4, 16, 8, 8, 100) == 1, "reduce a second time");
    const int delays[] = {4, 8, 16, 32, 32};
    for (int delay : delays) {
      busy.finish(200, 1, true);
      for (int i = 0; i < delay; ++i) {
        check(busy.begin(4, 9, 3, 6, 100) == 0, "leave all misses to the GPU while the CPU stalls");
        busy.finish(200, 0, false);
      }
      check(busy.begin(4, 9, 3, 6, 100) == 1, "probe the failed size first after a bounded interval");
    }
    busy.finish(200, 1, false);
    check(busy.begin(4, 9, 3, 6, 100) == 3, "reduced visits leave the original comparison untouched");
    busy.finish(200, 3, false);
    check(busy.begin(4, 14, 5, 5, 100) == 5, "another layer can cover more jobs");
    busy.finish(200, 5, true);
    check(busy.begin(4, 14, 5, 5, 100) == 4, "back off an unopposed prefix");
    busy.finish(200, 4, false);
    check(busy.begin(4, 9, 3, 6, 100) == 5, "retry before a larger trial in another layer");
    busy.finish(200, 5, false);
    check(busy.begin(4, 9, 3, 6, 100) == 6, "resume trials after recovery");
  }

  // Six misses can have different row histograms. A new pair owns the shared bucket only once timed.
  {
    CacheSplitTiming mixed;
    for (int i = 0; i < 8; ++i) {
      const int n = mixed.begin(4, 6, 2, 4, 100);
      mixed.finish(n == 4 ? 120 : 200, n, false);
    }
    check(mixed.begin(4, 6, 2, 3, 100) == 2, "another histogram starts with the covered prefix");
    mixed.finish(200, 0, false);
    check(mixed.begin(4, 6, 2, 4, 100) == 4, "an unsent pair cannot erase the winner");
    mixed.finish(120, 4, false);
    check(mixed.begin(4, 5, 2, 3, 100) == 2, "another layer tries two jobs");
    mixed.finish(200, 2, true);
    check(mixed.begin(4, 6, 2, 3, 100) == 1, "reduce the new pair");
    mixed.finish(200, 1, false);
    check(mixed.begin(4, 6, 2, 3, 100) == 2, "recover with the new pair");
    mixed.finish(200, 2, false);
    check(mixed.begin(4, 6, 2, 4, 100) == 4, "reduced visits and recovery preserve the winner");
  }

  // Alternating layers can cover the same number of CPU jobs but price different prefixes.
  for (int expected : paired) {
    const int take = t.begin(4, 10, 4, 6, 100);
    check(take == (expected ? 6 : 4), "probe the whole priced prefix");
    t.finish(take == 6 ? 125 : 180, take, false);
    const int other = t.begin(4, 11, 4, 7, 100);
    check(other == (expected ? 7 : 4), "alternating wide choices learn independently");
    t.finish(other == 7 ? 210 : 170, other, false);
  }
  check(t.begin(4, 11, 4, 7, 100) == 4, "keep the covered split when the trial is slower");
  t.finish(170, 4, false);
  check(t.begin(4, kHybridPublishPairs, 4, 6, 100) == 6, "reuse the faster wide handoff");
  t.finish(105, 6, true);
  check(t.begin(4, 10, 4, 6, 100) == 4, "a late wide handoff loses its price advantage");
  t.finish(180, 4, false);

  // Every wide pair must reach its second probe, including both ends of the table.
  for (int pass = 0; pass < 2; ++pass)
    for (int trial = 1; trial <= kHybridMaxJobs; ++trial)
      for (int base = 0; base < trial; ++base) {
        const int take = t.begin(kHybridMaxRows, kHybridMaxJobs + 1, base, trial, 100);
        check(take == (pass ? trial : base), "distinct wide pairs retain their samples");
        t.finish(150, take, false);
      }

  // Nine distinct misses fit. Three CPU jobs finish under the copies, but six minimize the shared read time.
  {
    CacheRig wide(1, 9, 9, 64, /*alone=*/0, /*room=*/9, /*vacant=*/9);
    auto& cache = wide.t[0];
    cache.cpu_busy = wide.put(std::vector<uint32_t>{0});
    const auto* ids = wide.put(std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8});
    const flyx_cold_split rates{100, 130, 280, 130, 10, 1, 110, 15, 1, 10};
    HybridVisit warm{};
    warm.timing.begin(1, 9, 3, 6, 100);
    warm.timing.finish(200, 3, false);
    const ExpertCacheSplit split{wide.put(std::vector<HybridMailbox>(1)), wide.put(std::vector{warm}),
                                 wide.put(std::vector<uint8_t>(9)), 0, rates, 1, nullptr};
    expert_cache_plan_split(cache, split, ids, 9, TL);
    CK(cudaStreamSynchronize(TL.st));
    const auto timed = wide.read(split.visit, 1)[0].timing;
    check(timed.start && timed.extra && wide.read(cache.head, 1)[0].fills == 3 &&
              wide.read(split.handed, 9) == std::vector<uint8_t>{1, 1, 1, 1, 1, 1, 0, 0, 0},
          "the GPU tries the full priced prefix above the mailbox capacity");
  }

  // One fill covers a full mailbox. There is no larger trial to time.
  {
    CacheRig full(1, 9, 9, 64, 0, 9, /*vacant=*/9);
    auto& cache = full.t[0];
    cache.cpu_busy = full.put(std::vector<uint32_t>{0});
    const auto* ids = full.put(std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8});
    const flyx_cold_split rates{1000, 100, 1000, 100, 10, 1, 100, 15, 1, 10};
    HybridVisit late{};
    late.timing.begin(1, 9, 8, 8, 100);
    late.timing.finish(200, 8, true);
    const ExpertCacheSplit split{full.put(std::vector<HybridMailbox>(1)), full.put(std::vector{late}),
                                 full.put(std::vector<uint8_t>(9)), 0, rates, 1, nullptr};
    expert_cache_plan_split(cache, split, ids, 9, TL);
    CK(cudaStreamSynchronize(TL.st));
    check(full.read(split.visit, 1)[0].timing.offered == 7 && full.read(cache.head, 1)[0].fills == 2,
          "the GPU reduces an unopposed covered prefix after a timeout");
  }

  // Replay a fill, an unanswered handoff, promotion and a hit. No worker reads the mailbox.
  // Retire the timeout between replays.
  CacheRig rig(1, 2, 2, 64, 0, 2, /*vacant=*/2);
  HybridMailbox layout{}, *box = nullptr;
  const size_t bytes = hybrid_mailbox_layout(32, 2, &layout);
  CK(cudaHostAlloc(&box, bytes, cudaHostAllocMapped));
  std::memcpy(box, &layout, sizeof(layout));
  ExpertCacheSplit split{box, rig.put(std::vector<HybridVisit>(1)), rig.put(std::vector<uint8_t>(2)), 0, policy, 1};
  auto* id = rig.put(std::vector<int>{0});
  auto* busy = rig.put(std::vector<uint32_t>{0});
  auto& cache = rig.t[0];
  cache.cpu_busy = busy;
  HybridPublish a;
  a.slots = id;
  a.rows = a.top_k = 1;
  a.cpu_ok = split.handed;
  a.in.q8_a = rig.put(std::vector<int8_t>(32));
  a.in.q8_d = rig.put(std::vector<float>{1.f});
  a.K = 32;
  a.gate_up.n_experts = a.gate_up.N = 2;
  a.gate_up.blk = {rig.host_dev, reinterpret_cast<const uint16_t*>(rig.host_dev), FLYX_DT_GGML_Q8_0, 4, true};
  a.box = box;
  a.visit = split.visit;
  a.ids_out = rig.put(std::vector<int>{0});
  a.cache_busy = busy;
  cudaGraph_t g = nullptr;
  cudaGraphExec_t exec = nullptr;
  cudaStream_t st = nullptr;
  CK(cudaStreamCreate(&st));
  KernelOptions opts;
  Launch on;
  on.st = st;
  on.opt = &opts;
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  expert_cache_plan_split(cache, split, id, 1, on);
  expert_cache_in(cache, st);
  hybrid_publish(a, st);
  hybrid_wait(box, split.visit, 0, st);
  expert_cache_out(cache, st, 4);
  expert_cache_settle(cache, st);
  CK(cudaStreamEndCapture(st, &g));
  CK(cudaGraphInstantiate(&exec, g, 0));
  uint32_t unanswered = 0;
  for (int i = 0; i < 4; ++i) {
    if (i == 1) {
      const int one = 1;
      CK(cuda_copy(id, &one, sizeof(one), cudaMemcpyHostToDevice));
    }
    if (i == 3) {
      CK(cudaMemset(split.handed, 1, 2));
      CK(cudaMemset(a.ids_out, 0xff, sizeof(int)));
    }
    CK(cudaGraphLaunch(exec, st));
    CK(cudaStreamSynchronize(st));
    HybridVisit v;
    CK(cuda_copy(&v, split.visit, sizeof(v), cudaMemcpyDeviceToHost));
    const auto& p = v.timing.samples[0][0];
    check(!v.timing.start && p.visits == (i ? 2u : 1u) && p.ns[0] && !p.ns[1], "time only completed visits");
    check(v.cache.timeouts == (i ? 1u : 0u) && !v.cache.refusals, "count only the unanswered handoff");
    const auto slots = rig.read(rig.layer_tables[0].expert_slot, 2);
    check(slots[0] == 0 && slots[1] == (i == 0 ? kExpertCacheHost : i == 1 ? kExpertCacheDeferred : 1),
          "promote a repeated lone miss");
    if (i == 1) {
      check(v.count == 1 && v.late, "unanswered handoff");
      unanswered = v.gen;
      box->ticket = v.gen | kHybridRefused;
      CK(cudaMemset(busy, 0, sizeof(*busy)));
    } else if (i >= 2) {
      check(v.count == 0 && v.gen == unanswered && rig.read(a.ids_out, 1)[0] == 1 &&
                rig.read(split.handed, 2) == std::vector<uint8_t>{0, 0} && rig.read(cache.head, 1)[0].fills == 2,
            "promotion and hits keep the GPU route without reusing a stale handoff");
    }
  }
  cudaGraphExecDestroy(exec);
  cudaGraphDestroy(g);
  cudaStreamDestroy(st);
  cudaFreeHost(box);
}

// Both experts start on the host. The hotter one comes first in route order but last in CPU order.
void skip_last_fill(flyx_cold_split policy, uint32_t copy_ns, int deferrals) {
  seed("expert_cache_last_fill");
  CacheRig rig(1, 2, 2, 64, /*alone=*/0, /*room=*/2, /*vacant=*/2);
  auto& t = rig.t[0];
  t.cpu_busy = rig.put(std::vector<uint32_t>{0});
  const auto* ids = rig.put(std::vector<int>{0, 1});
  policy.gpu_read_ns = policy.shared_gpu_ns = copy_ns;
  HybridVisit v{};
  v.timing.begin(1, 2, 1, 2, 100);
  v.timing.finish(200, 1, false);  // The next visit tries one extra job.
  const ExpertCacheSplit split{rig.put(std::vector<HybridMailbox>(1)), rig.put(std::vector{v}),
                               rig.put(std::vector<uint8_t>(2)), 0, policy, 1, rig.put(std::vector<uint32_t>{9, 1})};
  const auto visit = [&] {
    expert_cache_plan_split(t, split, ids, 2, TL);
    expert_cache_in(t, TL.st);
    expert_cache_out(t, TL.st);
    expert_cache_settle(t, TL.st);
    CK(cudaStreamSynchronize(TL.st));
    return rig.read(rig.layer_tables[0].expert_slot, 2);
  };
  // Without a wait to finish the probe, each replay offers the same extra job.
  bool deferred = true;
  for (int i = 0; i < deferrals; ++i) {
    const auto slots = visit();
    deferred &= slots[0] == kExpertCacheDeferred - i && slots[1] == kExpertCacheHost &&
                rig.read(split.handed, 2) == std::vector<uint8_t>{1, 1} && !rig.read(t.head, 1)[0].fills;
  }
  const auto next = visit();
  if (!deferred || next[0] != 0 || next[1] != kExpertCacheHost ||
      rig.read(split.handed, 2) != std::vector<uint8_t>{0, 1} || rig.read(t.head, 1)[0].fills != 1 ||
      std::memcmp(rig.read(rig.pool, rig.bytes).data(), rig.of(0), rig.bytes)) {
    std::printf("  FAIL expert cache: defer only the last fill and promote it on reuse\n");
    ++g_fail;
  }
}

}  // namespace

void test_expert_cache() {
  std::printf("expert cache\n");
  prepare_expert_cache();
  partial_batches();
  vacant_slots();
  reuse_across_wrap();
  cache_trace("one layer, a round of one row", 1, 128, 40, 0, 4096, 1, 8, 200, kInLine, false);
  cache_trace("... experts on the device alone", 1, 128, 40, 40, 4096, 1, 8, 200, kInLine, true);
  cache_trace("... copied beside its reads", 1, 128, 40, 40, 1 << 18, 1, 8, 60, kBeside, true);
  cache_trace("... five full chunks then five and a tail", 1, 128, 40, 40, 10 * 4096 + 16, 2, 8, 12, kBeside, true);
  cache_trace("... no copy under way", 1, 128, 40, 40, 4096, 1, 8, 40, kStalled, false);
  cache_trace("five layers share the slots", 5, 64, 90, 0, 4096, 1, 8, 120, kBeside, false);
  cache_trace("... from a captured graph, half of them alone", 5, 64, 90, 45, 4096, 1, 8, 120, kBeside, true);
  cache_trace("... direct fills and replacements in one graph", 5, 64, 90, 45, 4096, 4, 8, 12, kBeside, true,
              /*share=*/-1, {}, false, /*vacant=*/32);
  cache_trace("... every slot's alone, 4 rows", 5, 64, 160, 160, 1040, 4, 8, 60, kBeside, true);
  cache_trace("... experts of 1 MiB", 5, 64, 160, 160, 1 << 20, 2, 8, 24, kBeside, true);
  cache_trace("... no copy under way", 5, 64, 160, 160, 1040, 4, 8, 12, kStalled, true);
  cache_trace("40 layers of 256, 5,801 slots", 40, 256, 5801, 5801, 48, 4, 8, 12, kBeside, true);
  cache_trace("two layers of 1024, 64 rows", 2, 1024, 1403, 1403, 1024, 64, 16, 12, kInLine, true);
  cache_trace("the most slots a cache has room for", kExpertCacheSlots / 1024, 1024, kExpertCacheSlots - 500,
              kExpertCacheSlots - 500, 48, 4, 16, 4, kBeside, true);
  cache_trace("fewer slots than a round's experts", 3, 128, 12, 6, 4096, 8, 8, 40, kBeside, false);
  cache_trace("33 experts, one slot", 1, 33, 1, 0, 48, 1, 4, 40, kInLine, false);
  // All four slots tie and belong to one thread. It consumes both candidates and must find the next two.
  cache_trace("four vacancies in one plan", 1, 8, 4, 0, 48, 1, 4, 1, kInLine, true,
              /*share=*/-1, {}, false, /*vacant=*/4);
  cache_trace("split with the CPU: a round of one row", 1, 512, 200, 200, 4096, 1, 10, 120, kInLine, false, 500);
  cache_trace("... from a captured graph, 16 rows", 1, 512, 260, 260, 2064, 16, 10, 60, kBeside, true, 400);
  cache_trace("... every miss, multiple layers", 3, 128, 42, 21, 1040, 4, 10, 60, kBeside, false, 1000);
  cache_trace("... fewer slots than a round's experts", 3, 128, 12, 6, 4096, 8, 8, 40, kBeside, false, 300);
  cache_trace("... no share", 1, 128, 40, 40, 4096, 2, 8, 40, kInLine, false, 0);
  cache_trace("... 2 per thousand rounds to one", 1, 256, 1, 1, 1024, 16, 16, 1, kInLine, true, 2);
  flyx_cold_split policy{100, 130, 110, 140, 10, 1, 110, 15, 1, 10};
  split_timing(policy);
  // One CPU job costs 156 ns including wake, input and return.
  skip_last_fill(policy, 250, 1);
  skip_last_fill(policy, 312, 2);
  skip_last_fill(policy, 500, 3);
  cache_trace("auto, all slots hit and four misses", 1, 8, 4, 4, 1024, 2, 4, 1, kInLine, true, 0, policy);
  cache_trace("fixed share, all slots hit and four misses", 1, 8, 4, 4, 1024, 2, 4, 1, kInLine, true, 500);
  auto one_row = policy;
  one_row.cpu_route_ns = 1000;  // The panel rate alone would rule out every handoff.
  cache_trace("auto, one row", 1, 512, 64, 32, 4096, 1, 10, 60, kBeside, false, 0, one_row, true);
  cache_trace("auto, captured, shared room", 4, 128, 80, 80, 1024, 16, 8, 60, kBeside, true, 0, policy, true);
  cache_trace("auto, maximum shared memory", kExpertCacheSlots / 1024, 1024, kExpertCacheSlots / 2,
              kExpertCacheSlots / 2, 48, 4, 16, 4, kBeside, true, 0, policy, true);
  policy.shared_gpu_ns = 0;
  cache_trace("auto, no DDR sample", 1, 512, 64, 0, 4096, 1, 10, 40, kBeside, true, 1000, policy);
}

}  // namespace flyx::optest
