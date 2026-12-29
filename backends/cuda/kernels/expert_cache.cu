// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/kernels/launchers/expert_cache.cuh"

#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"

namespace flyx::cuda {
namespace {

constexpr int kPlanThreads = 256;
constexpr int kMaskWords = kExpertCacheExperts / 32;
constexpr uint32_t kTaken = ~0u;  // the turn of a slot that is no victim
constexpr uint64_t kNoSlot = ~uint64_t(0);

// One block: experts are dealt to threads by id, 32 consecutive ones to a warp, so a warp's ballot is a word of the
// layer's expert mask and a miss's place in the list is the bits before it.  The slots' turns to be
// replaced, the least first, lie in the shared memory the launch asks for, [most_slots].
__global__ void __launch_bounds__(kPlanThreads) k_expert_cache_plan(ExpertCacheTables t, const int* ids, int pairs) {
  extern __shared__ __align__(16) uint32_t s_turn[];
  __shared__ uint8_t s_routed[kExpertCacheExperts];
  __shared__ uint32_t s_hit[kMaskWords], s_miss[kMaskWords];
  __shared__ uint16_t s_list[kExpertCacheExperts], s_victim[kExpertCacheExperts];
  __shared__ uint64_t s_oldest[kPlanThreads / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, E = t.experts;
  const int words = (E + 31) >> 5;

  for (int e = tid; e < E; e += kPlanThreads) s_routed[e] = 0;
  const ExpertCacheLayerTables mine = t.layers[t.layer];
  const uint32_t tick = t.head->tick + 1;
  const uint32_t layers = t.head->layers;
  const int slots = t.head->slots;
  __syncthreads();
  for (int p = tid; p < pairs; p += kPlanThreads)
    if (const int e = ids[p]; unsigned(e) < unsigned(E)) s_routed[e] = 1;  // (a router's invalid id: no expert)
  __syncthreads();

  for (int w = warp; w < words; w += kPlanThreads / 32) {
    const int e = w * 32 + lane;
    const bool routed = e < E && s_routed[e];
    const int32_t slot = routed ? mine.expert_slot[e] : kExpertCacheHost;
    if (slot >= 0) t.slot_used[slot] = tick;
    const uint32_t hit = __ballot_sync(~0u, slot >= 0);
    const uint32_t miss = __ballot_sync(~0u, routed && slot < 0);
    if (lane == 0) {
      s_hit[w] = hit;
      s_miss[w] = miss;
    }
  }
  __syncthreads();

  int misses = 0;
  for (int w = 0; w < words; ++w) misses += __popc(s_miss[w]);
  int fills = 0;
  if (misses > 0) {
    for (int w = warp; w < words; w += kPlanThreads / 32) {
      if (!((s_miss[w] >> lane) & 1u)) continue;
      int at = __popc(s_miss[w] & ((1u << lane) - 1u));
      for (int b = 0; b < w; ++b) at += __popc(s_miss[b]);
      s_list[at] = uint16_t(w * 32 + lane);
    }
    // The slots' turns: the plans since the last that routed to it, the most first (the clock may wrap round), and none
    // for one routed to within the last round.
    for (int s = 4 * tid; s < slots; s += 4 * kPlanThreads) {
      const uint4 used = *reinterpret_cast<const uint4*>(t.slot_used + s);
      const auto turn = [&](int i, uint32_t u) { return s + i < slots && tick - u >= layers ? u - tick - 1 : kTaken; };
      *reinterpret_cast<uint4*>(s_turn + s) =
          make_uint4(turn(0, used.x), turn(1, used.y), turn(2, used.z), turn(3, used.w));
    }
    __syncthreads();
    // Each thread's oldest slot; then, a victim at a time, the oldest of theirs, whose thread looks for its next.
    const auto oldest_of_mine = [&] {
      uint64_t o = kNoSlot;
      for (int s = 4 * tid; s < slots; s += 4 * kPlanThreads) {
        const uint4 turn = *reinterpret_cast<const uint4*>(s_turn + s);
        const auto take = [&](int i, uint32_t a) { if (a != kTaken) o = min(o, uint64_t(a) << 32 | uint32_t(s + i)); };
        take(0, turn.x), take(1, turn.y), take(2, turn.z), take(3, turn.w);
      }
      return o;
    };
    uint64_t own = oldest_of_mine();
    for (; fills < misses; ++fills) {
      uint64_t oldest = own;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) oldest = min(oldest, uint64_t(__shfl_xor_sync(~0u, oldest, o)));
      if (lane == 0) s_oldest[warp] = oldest;
      __syncthreads();
#pragma unroll
      for (int w = 0; w < kPlanThreads / 32; ++w) oldest = min(oldest, s_oldest[w]);
      __syncthreads();
      if (oldest == kNoSlot) break;
      if (own == oldest) {
        s_victim[fills] = uint16_t(oldest);
        s_turn[uint32_t(oldest)] = kTaken;
        own = oldest_of_mine();
      }
    }
    __syncthreads();
    // A victim's expert was not routed to and a miss was: no two threads write one expert's entries.
    for (int i = tid; i < fills; i += kPlanThreads) {
      const int slot = s_victim[i], e = s_list[i];
      const ExpertCacheName name = t.slot_expert[slot];
      const ExpertCacheLayerTables from = t.layers[name.layer];
      const int out = name.expert;
      const uint8_t* const src = mine.hosts[e];
      uint8_t* back = nullptr;
      if (!from.hosts[out]) {
        back = const_cast<uint8_t*>(src);
        from.hosts[out] = src;
        mine.hosts[e] = nullptr;
      }
      from.bases[out] = from.hosts[out];
      from.resident[out] = 0;
      from.expert_slot[out] = kExpertCacheHost;
      t.slot_expert[slot] = {uint16_t(t.layer), uint16_t(e)};
      t.slot_used[slot] = tick;
      mine.expert_slot[e] = slot;
      mine.bases[e] = t.slot_base[slot];
      mine.resident[e] = 1;
      t.copy[i] = {src, t.slot_base[slot], back};
    }
  }
  if (tid == 0) {
    ExpertCacheHead h = *t.head;
    h.tick = tick;
    for (int w = 0; w < words; ++w) h.hits += __popc(s_hit[w]);
    h.fills += fills;
    h.mapped += misses - fills;
    *t.head = h;
    *t.copies = fills;
  }
}

constexpr int kFillThreads = 256;
constexpr int kFillAhead = 4;  // chunks a block has on the bus at once

// The copies' bytes in chunks of 16 a thread, dealt round the blocks across all the copies, so that one expert's copy
// is spread as wide as several: `units` of 16 bytes an expert from its unit `first`.  Each unit is one thread's: it has
// read both of a swap's places before it writes either.
__global__ void __launch_bounds__(kFillThreads)
    k_expert_cache_fill(const int32_t* copies, const ExpertCacheCopy* copy, uint8_t* aside, size_t bytes,
                        uint32_t first, uint32_t units) {
  const int n = *copies;
  if (n <= 0) return;
  const uint32_t chunks = (units + kFillThreads - 1) / kFillThreads, total = uint32_t(n) * chunks;
  bool wrote_host = false;
  for (uint32_t c = blockIdx.x; c < total; c += kFillAhead * gridDim.x) {
    uint4 in[kFillAhead], out[kFillAhead];
    uint4 *dst[kFillAhead], *back[kFillAhead];
#pragma unroll
    for (int a = 0; a < kFillAhead; ++a) {
      const uint32_t at = c + a * gridDim.x, item = at / chunks, unit = (at - item * chunks) * kFillThreads + threadIdx.x;
      dst[a] = back[a] = nullptr;
      if (at >= total || unit >= units) continue;
      const ExpertCacheCopy e = copy[item];
      in[a] = reinterpret_cast<const uint4*>(e.src)[first + unit];
      dst[a] = reinterpret_cast<uint4*>(e.dst) + first + unit;
      if (!e.back) continue;
      out[a] = *dst[a];
      uint8_t* const to = aside && item < kExpertCacheAside ? aside + item * bytes : e.back;
      back[a] = reinterpret_cast<uint4*>(to) + first + unit;
    }
#pragma unroll
    for (int a = 0; a < kFillAhead; ++a) {
      if (dst[a]) *dst[a] = in[a];
      if (back[a]) *back[a] = out[a], wrote_host = true;
    }
  }
  if (wrote_host) host_writes_done();  // host memory a later round's kernels read
}

// The experts a fill set aside, to their host places.
__global__ void __launch_bounds__(kFillThreads)
    k_expert_cache_home(const int32_t* copies, const ExpertCacheCopy* copy, const uint8_t* aside, size_t bytes) {
  const int n = min(*copies, kExpertCacheAside);
  if (n <= 0) return;
  const uint32_t units = uint32_t(bytes / 16), chunks = (units + kFillThreads - 1) / kFillThreads;
  const uint32_t total = uint32_t(n) * chunks;
  for (uint32_t at = blockIdx.x; at < total; at += gridDim.x) {
    const uint32_t item = at / chunks, unit = (at - item * chunks) * kFillThreads + threadIdx.x;
    uint8_t* const back = copy[item].back;
    if (back && unit < units)
      reinterpret_cast<uint4*>(back)[unit] = reinterpret_cast<const uint4*>(aside + item * bytes)[unit];
  }
  host_writes_done();  // host memory a later round's kernels read
}

}  // namespace

void prepare_expert_cache() {
  constexpr size_t kStatic = 8192;  // the kernel's own shared arrays, at most
  constexpr size_t kAges = kExpertCacheSlots * sizeof(uint32_t);
  static_assert(kAges + kStatic <= 96 << 10);
  if (cudaFuncSetAttribute(k_expert_cache_plan, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kAges)) != cudaSuccess)
    throw std::runtime_error("expert_cache_plan: no shared memory for the slots' ages");
}

void expert_cache_plan(const ExpertCacheTables& t, const int* ids, int pairs, cudaStream_t st) {
  if (!t.head || t.experts < 1 || t.experts > kExpertCacheExperts || t.most_slots < 1 ||
      t.most_slots > kExpertCacheSlots)
    throw std::logic_error("expert_cache_plan: no cache tables for the layer");
  if (pairs < 1 || pairs > kExpertCachePairs) throw std::logic_error("expert_cache_plan: pairs out of range");
  const size_t ages = (size_t(t.most_slots) + 3) / 4 * 16;
  k_expert_cache_plan<<<1, kPlanThreads, ages, st>>>(t, ids, pairs);
}

void expert_cache_fill(const ExpertCacheTables& t, cudaStream_t st, int blocks, size_t lo, size_t hi, bool aside) {
  if (!t.copies || !t.bytes || t.bytes % 16 || t.bytes / 16 > UINT32_MAX)
    throw std::logic_error("expert_cache_fill: an expert's bytes are no multiple of 16");
  if (!hi) hi = t.bytes;
  if (lo % 16 || hi % 16 || lo >= hi || hi > t.bytes)
    throw std::logic_error("expert_cache_fill: no range of an expert's 16-byte units");
  k_expert_cache_fill<<<blocks > 0 ? blocks : kExpertCacheFillBlocks, kFillThreads, 0, st>>>(
      t.copies, t.copy, aside ? t.aside : nullptr, t.bytes, uint32_t(lo / 16), uint32_t((hi - lo) / 16));
}

void expert_cache_home(const ExpertCacheTables& t, cudaStream_t st, int blocks) {
  if (!t.aside) throw std::logic_error("expert_cache_home: no room aside");
  k_expert_cache_home<<<blocks > 0 ? blocks : kExpertCacheFillBlocks, kFillThreads, 0, st>>>(t.copies, t.copy, t.aside,
                                                                                            t.bytes);
}

void expert_cache_beside(const ExpertCacheTables& t, const int* ids, int pairs, size_t first, cudaStream_t st,
                         cudaStream_t side, cudaEvent_t fork, cudaEvent_t first_join, cudaEvent_t join, bool aside) {
  const auto ok = [](cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error("expert_cache_beside: the copies' fork and joins");
  };
  if (!first) throw std::logic_error("expert_cache_beside: no planes ahead of the down planes");
  expert_cache_plan(t, ids, pairs, st);
  ok(cudaEventRecord(fork, st));
  ok(cudaStreamWaitEvent(side, fork, 0));
  expert_cache_fill(t, side, kExpertCacheBesideBlocks, 0, first, aside);
  ok(cudaEventRecord(first_join, side));
  expert_cache_fill(t, side, kExpertCacheBesideBlocks, first, t.bytes, aside);
  ok(cudaEventRecord(join, side));
  if (aside) expert_cache_home(t, side, kExpertCacheBesideBlocks);
}

}  // namespace flyx::cuda
