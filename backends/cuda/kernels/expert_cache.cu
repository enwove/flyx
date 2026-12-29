// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/kernels/launchers/expert_cache.cuh"

#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"

namespace flyx::cuda {
namespace {

constexpr int kPlanThreads = 256;
constexpr int kMaskWords = kExpertCacheExperts / 32;
constexpr int kThreadSlots = kExpertCacheExperts / kPlanThreads;
constexpr uint64_t kNoSlot = ~uint64_t(0);

// Bits below a slot's age in a victim key: the slot itself, so that equal ages take the lower slot.
constexpr int kSlotBits = 10;
static_assert((1 << kSlotBits) == kExpertCacheExperts);

// One block: experts are dealt to threads by id, 32 consecutive ones to a warp, so a warp's ballot is a word of the
// layer's expert mask and a miss's place in the list is the bits before it.
__global__ void __launch_bounds__(kPlanThreads) k_expert_cache_plan(ExpertCacheTables t, const int* ids, int pairs) {
  __shared__ uint8_t s_routed[kExpertCacheExperts];
  __shared__ uint32_t s_pinned[kMaskWords], s_hit[kMaskWords], s_miss[kMaskWords];
  __shared__ uint16_t s_list[kExpertCacheExperts], s_victim[kExpertCacheExperts];
  __shared__ uint64_t s_oldest[kPlanThreads / 32];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, E = t.experts;
  const int words = (E + 31) >> 5;

  for (int e = tid; e < E; e += kPlanThreads) s_routed[e] = 0;
  __syncthreads();
  for (int p = tid; p < pairs; p += kPlanThreads)
    if (const int e = ids[p]; unsigned(e) < unsigned(E)) s_routed[e] = 1;  // (a router's invalid id: no expert)
  const uint32_t tick = t.head->tick + 1;
  const int slots = t.head->slots;
  __syncthreads();

  for (int w = warp; w < words; w += kPlanThreads / 32) {
    const int e = w * 32 + lane;
    const bool routed = e < E && s_routed[e];
    const int32_t slot = routed ? t.expert_slot[e] : kExpertCachePinned;
    if (slot >= 0) t.slot_used[slot] = tick;
    const uint32_t pinned = __ballot_sync(~0u, routed && slot == kExpertCachePinned);
    const uint32_t hit = __ballot_sync(~0u, slot >= 0);
    const uint32_t miss = __ballot_sync(~0u, slot == kExpertCacheHost);
    if (lane == 0) {
      s_pinned[w] = pinned;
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
    // The slots' ages: one this plan routes to is no victim, an empty one the first.
    uint64_t key[kThreadSlots];
#pragma unroll
    for (int k = 0; k < kThreadSlots; ++k) {
      const int slot = tid + k * kPlanThreads;
      key[k] = kNoSlot;
      if (slot >= slots) continue;
      const uint32_t used = t.slot_used[slot];
      const int32_t held = t.slot_expert[slot];
      if (held >= 0 && used == tick) continue;
      const uint64_t age = held < 0 ? 0 : uint64_t(used) + t.expert_bonus[held] + 1;
      key[k] = (age << kSlotBits) | uint64_t(slot);
    }
    for (; fills < misses; ++fills) {
      uint64_t oldest = kNoSlot;
#pragma unroll
      for (int k = 0; k < kThreadSlots; ++k) oldest = min(oldest, key[k]);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) oldest = min(oldest, uint64_t(__shfl_xor_sync(~0u, oldest, o)));
      if (lane == 0) s_oldest[warp] = oldest;
      __syncthreads();
#pragma unroll
      for (int w = 0; w < kPlanThreads / 32; ++w) oldest = min(oldest, s_oldest[w]);
      __syncthreads();
      if (oldest == kNoSlot) break;
      const int slot = int(oldest & uint64_t(kExpertCacheExperts - 1));
#pragma unroll
      for (int k = 0; k < kThreadSlots; ++k)
        if (tid + k * kPlanThreads == slot) {
          key[k] = kNoSlot;
          s_victim[fills] = uint16_t(slot);
        }
    }
    __syncthreads();
    // A victim's expert was not routed to and a miss was: no two threads write one expert's entries.
    for (int i = tid; i < fills; i += kPlanThreads) {
      const int slot = s_victim[i], e = s_list[i];
      const int32_t out = t.slot_expert[slot];
      const uint8_t* const src = t.hosts[e];
      uint8_t* back = nullptr;
      if (out >= 0) {
        if (!t.hosts[out]) {
          back = const_cast<uint8_t*>(src);
          t.hosts[out] = src;
          t.hosts[e] = nullptr;
        }
        t.bases[out] = t.hosts[out];
        t.resident[out] = 0;
        t.expert_slot[out] = kExpertCacheHost;
      }
      t.slot_expert[slot] = e;
      t.slot_used[slot] = tick;
      t.expert_slot[e] = slot;
      t.bases[e] = t.slot_base[slot];
      t.resident[e] = 1;
      t.copy[i] = {src, t.slot_base[slot], back};
    }
  }
  if (tid == 0) {
    ExpertCacheHead h = *t.head;
    h.tick = tick;
    for (int w = 0; w < words; ++w) {
      h.pinned += __popc(s_pinned[w]);
      h.hits += __popc(s_hit[w]);
    }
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
    k_expert_cache_fill(const int32_t* copies, const ExpertCacheCopy* copy, uint32_t first, uint32_t units) {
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
      back[a] = reinterpret_cast<uint4*>(e.back) + first + unit;
    }
#pragma unroll
    for (int a = 0; a < kFillAhead; ++a) {
      if (dst[a]) *dst[a] = in[a];
      if (back[a]) *back[a] = out[a], wrote_host = true;
    }
  }
  if (wrote_host) host_writes_done();  // host memory a later round's kernels read
}

}  // namespace

void expert_cache_plan(const ExpertCacheTables& t, const int* ids, int pairs, cudaStream_t st) {
  if (!t.head || t.experts < 1 || t.experts > kExpertCacheExperts)
    throw std::logic_error("expert_cache_plan: no cache tables for the layer");
  if (pairs < 1 || pairs > kExpertCachePairs) throw std::logic_error("expert_cache_plan: pairs out of range");
  k_expert_cache_plan<<<1, kPlanThreads, 0, st>>>(t, ids, pairs);
}

void expert_cache_fill(const ExpertCacheTables& t, cudaStream_t st, int blocks, size_t lo, size_t hi) {
  if (!t.copies || !t.bytes || t.bytes % 16 || t.bytes / 16 > UINT32_MAX)
    throw std::logic_error("expert_cache_fill: an expert's bytes are no multiple of 16");
  if (!hi) hi = t.bytes;
  if (lo % 16 || hi % 16 || lo >= hi || hi > t.bytes)
    throw std::logic_error("expert_cache_fill: no range of an expert's 16-byte units");
  k_expert_cache_fill<<<blocks > 0 ? blocks : kExpertCacheFillBlocks, kFillThreads, 0, st>>>(
      t.copies, t.copy, uint32_t(lo / 16), uint32_t((hi - lo) / 16));
}

void expert_cache_beside(const ExpertCacheTables& t, const int* ids, int pairs, cudaStream_t st, cudaStream_t side,
                         cudaEvent_t fork, cudaEvent_t join, size_t first, cudaEvent_t first_join) {
  if (first && (!first_join || first % 16 || first >= t.bytes))
    throw std::logic_error("expert_cache_beside: a first part of the copies that is none of an expert's");
  expert_cache_plan(t, ids, pairs, st);
  if (cudaEventRecord(fork, st) != cudaSuccess || cudaStreamWaitEvent(side, fork, 0) != cudaSuccess)
    throw std::runtime_error("expert_cache_beside: the copies' fork");
  if (first) {
    expert_cache_fill(t, side, kExpertCacheBesideBlocks, 0, first);
    if (cudaEventRecord(first_join, side) != cudaSuccess)
      throw std::runtime_error("expert_cache_beside: the first copies' join");
    expert_cache_fill(t, side, kExpertCacheBesideBlocks, first, t.bytes);
  } else {
    expert_cache_fill(t, side, kExpertCacheBesideBlocks);
  }
  if (cudaEventRecord(join, side) != cudaSuccess) throw std::runtime_error("expert_cache_beside: the copies' join");
}

}  // namespace flyx::cuda
