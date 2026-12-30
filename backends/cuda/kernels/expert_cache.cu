// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/kernels/launchers/expert_cache.cuh"

#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "flyx/cold_split.h"

namespace flyx::cuda {
namespace {

constexpr int kPlanThreads = 256;
constexpr int kMaskWords = kExpertCacheExperts / 32;
constexpr uint32_t kTaken = ~0u;  // the turn of a slot that is no victim
constexpr uint64_t kNoSlot = ~uint64_t(0);

constexpr int kCopyThreads = 256;
constexpr int kCopyAhead = 4;  // chunks a block has on the bus at once

// The two parts of an expert's bytes, those ahead of its down planes and those, in units of 16 bytes and in chunks of
// one a thread.
struct Parts {
  uint32_t units[2], chunks[2];
  __device__ explicit Parts(const ExpertCacheTables& t)
      : units{uint32_t(t.ahead / 16), uint32_t((t.bytes - t.ahead) / 16)},
        chunks{(units[0] + kCopyThreads - 1) / kCopyThreads, (units[1] + kCopyThreads - 1) / kCopyThreads} {}
};

// The missing experts (miss: a word of the layer's mask each) that ExpertCacheSplit gives the CPU: out of `miss`, into
// split.handed.  Threads take the round's pairs, as k_hybrid_publish's do.
__device__ __forceinline__ void split_misses(const ExpertCacheTables& t, const ExpertCacheSplit& split, const int* ids,
                                             int pairs, uint32_t* miss, int misses, int available_slots) {
  __shared__ int s_id[kHybridPublishPairs], s_rows[kHybridPublishPairs];  // rows: 0 where the pair is no candidate
  __shared__ int s_take, s_jobs[kHybridMaxJobs];
  const bool automatic = split.policy.gpu_read_ns != 0;
  static_assert(kHybridPublishPairs <= kPlanThreads);
  const int p = threadIdx.x;
  for (int e = p; e < t.experts; e += kPlanThreads) split.handed[e] = 0;
  if (p == 0) {
    // A round can miss more experts than the last entry of the hybrid workers' take table.
    int take = min(kHybridMaxJobs, automatic ? max(0, misses - 1) : (misses * split.share_milli + 500) / 1000);
    // The ticket is in host memory. Read it only when there is CPU work.
    if (take > 0 && (split.box->ticket & ~kHybridRefused) != split.visit->gen) take = 0;
    s_take = take;
  }
  if (p < pairs) s_id[p] = ids[p];
  __syncthreads();
  int take = s_take;
  if (!take) return;
  int rows = 0;
  if (p < pairs) {
    const int e = s_id[p];
    if (unsigned(e) < unsigned(t.experts) && ((miss[e >> 5] >> (e & 31)) & 1u) && t.hosts[e]) {
      bool first = true;
      for (int q = 0; q < pairs; ++q) {
        if (s_id[q] != e) continue;
        first &= q >= p;
        ++rows;
      }
      if (!first || rows > kHybridMaxRows) rows = 0;
    }
    s_rows[p] = rows;
  }
  __syncthreads();
  int rank = take;
  if (rows) {
    rank = 0;
    for (int q = 0; q < pairs; ++q) rank += s_rows[q] && (s_rows[q] < rows || (s_rows[q] == rows && q < p));
    if (automatic && rank < take) s_jobs[rank] = rows;
  }
  if (automatic) {
    const int jobs = __syncthreads_count(rank < take);
    if (p == 0) s_take = cold_split::choose_cache(split.policy, split.rows, misses, available_slots, s_jobs, jobs);
    __syncthreads();
    take = s_take;
  }
  if (rank < take) {
    const int e = s_id[p];
    split.handed[e] = 1;
    atomicAnd(&miss[e >> 5], ~(1u << (e & 31)));
  }
  __syncthreads();
}

// One block: experts are dealt to threads by id, 32 consecutive ones to a warp, so a warp's ballot is a word of the
// layer's expert mask and a miss's place in the list is the bits before it.
template <bool kSplit>
__device__ __forceinline__ void plan_experts(const ExpertCacheTables& t, const ExpertCacheSplit* split, const int* ids,
                                             int pairs) {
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
  const int slots = t.head->slots, moves = t.head->moves;
  // The slots' turns: the plans since the last that routed to it, the most first (the clock may wrap round), and none
  // for one routed to within the last round, nor (below) for one this plan routes to or a move has.
  for (int s = 4 * tid; s < slots; s += 4 * kPlanThreads) {
    const uint4 used = *reinterpret_cast<const uint4*>(t.slot_used + s);
    const auto turn = [&](int i, uint32_t u) { return s + i < slots && tick - u >= layers ? u - tick - 1 : kTaken; };
    *reinterpret_cast<uint4*>(s_turn + s) = make_uint4(turn(0, used.x), turn(1, used.y), turn(2, used.z), turn(3, used.w));
  }
  __syncthreads();
  for (int i = tid; i < moves; i += kPlanThreads) s_turn[t.moves[i].slot] = kTaken;
  // The ids, here on.  The tables above are written by kernels with no pdl_trigger alone (this one, the moves' settling):
  // what follows those starts at their end, however early this launch does.
  pdl_wait();
  for (int p = tid; p < pairs; p += kPlanThreads)
    if (const int e = ids[p]; unsigned(e) < unsigned(E)) s_routed[e] = 1;  // (a router's invalid id: no expert)
  __syncthreads();

  for (int w = warp; w < words; w += kPlanThreads / 32) {
    const int e = w * 32 + lane;
    const bool routed = e < E && s_routed[e];
    const int32_t slot = routed ? mine.expert_slot[e] : kExpertCacheHost;
    if (slot >= 0) {
      t.slot_used[slot] = tick;
      s_turn[slot] = kTaken;
    }
    const uint32_t hit = __ballot_sync(~0u, slot != kExpertCacheHost);
    const uint32_t miss = __ballot_sync(~0u, routed && slot == kExpertCacheHost);
    if (lane == 0) {
      s_hit[w] = hit;
      s_miss[w] = miss;
    }
  }
  __syncthreads();

  int misses = 0;
  for (int w = 0; w < words; ++w) misses += __popc(s_miss[w]);
  int handed = 0;
  if constexpr (kSplit) {
    int available = slots;
    for (int w = 0; w < words; ++w) available -= __popc(s_hit[w]);
    split_misses(t, *split, ids, pairs, s_miss, misses, available);
    handed = misses;
    misses = 0;
    for (int w = 0; w < words; ++w) misses += __popc(s_miss[w]);
    handed -= misses;
  }
  int fills = 0;
  if (most > 0) {
    for (int w = warp; w < words; w += kPlanThreads / 32) {
      if (!((s_miss[w] >> lane) & 1u)) continue;
      int at = __popc(s_miss[w] & ((1u << lane) - 1u));
      for (int b = 0; b < w; ++b) at += __popc(s_miss[b]);
      s_list[at] = uint16_t(w * 32 + lane);
    }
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
    for (; fills < most; ++fills) {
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
    const Parts parts(t);
    for (int i = tid; i < fills; i += kPlanThreads) {
      const int slot = s_victim[i], e = s_list[i], at = moves + i;
      const ExpertCacheName out = t.slot_expert[slot];
      const uint8_t* const host = mine.hosts[e];
      uint8_t* const back = t.layers[out.layer].hosts[out.expert] ? nullptr : const_cast<uint8_t*>(host);
      t.moves[at] = {host, back, slot, {uint16_t(t.layer), uint16_t(e)}, {parts.chunks[0], parts.chunks[1]}, false};
      t.slot_used[slot] = tick;
      mine.expert_slot[e] = kExpertCacheRoom;
      t.due[e] = kExpertAheadDue | kExpertDownDue | kExpertInRoom;
      mine.bases[e] = t.room + size_t(at) * t.bytes;
    }
  }
  if (tid == 0) {
    ExpertCacheHead h = *t.head;
    h.tick = tick;
    for (int w = 0; w < words; ++w) h.hits += __popc(s_hit[w]);
    h.fills += fills;
    h.mapped += handed + misses - fills;
    *t.head = h;
    *t.copies = fills;
    if constexpr (kSplit) split->visit->copied += fills;
  }
}

__global__ void __launch_bounds__(kPlanThreads) k_expert_cache_plan(ExpertCacheTables t, const int* ids, int pairs) {
  plan_experts<false>(t, nullptr, ids, pairs);
}
__global__ void __launch_bounds__(kPlanThreads)
    k_expert_cache_plan_split(ExpertCacheTables t, ExpertCacheSplit split, const int* ids, int pairs) {
  plan_experts<true>(t, &split, ids, pairs);
}

constexpr int kFillThreads = 256;
constexpr int kFillAhead = 4;  // chunks a block has on the bus at once

// One step's bytes of its moves (settle: of all, else of the layer's last plan), a chunk at a time, dealt round the
// blocks across the moves, so that one expert's copy is spread as wide as several.
template <Step kStep>
__global__ void __launch_bounds__(kCopyThreads) k_expert_cache_copy(ExpertCacheTables t) {
  const int first = kStep == Step::settle ? 0 : t.visit->first, n = kStep == Step::settle ? t.head->moves : t.visit->n;
  if (n <= 0) return;
  if (kStep == Step::out && blockIdx.x == 0)
    for (int i = threadIdx.x; i < n; i += kCopyThreads) t.moves[first + i].out = true;
  const Parts parts(t);
  const uint32_t aheads = uint32_t(n) * parts.chunks[0], total = aheads + uint32_t(n) * parts.chunks[1];
  // Chunk `at` of the step: the parts ahead of the down planes of every move, then their down planes.
  struct Chunk {
    uint32_t part, move, at;
  };
  const auto chunk = [&](uint32_t at) {
    const uint32_t part = at >= aheads, i = part ? at - aheads : at;
    return Chunk{part, i / parts.chunks[part], i % parts.chunks[part]};
  };
  for (uint32_t c = blockIdx.x; c < total; c += kCopyAhead * gridDim.x) {
    uint4 bytes[kCopyAhead];
    uint4* to[kCopyAhead];
#pragma unroll
    for (int a = 0; a < kCopyAhead; ++a) {
      const uint32_t at = c + a * gridDim.x;
      to[a] = nullptr;
      if (at >= total) continue;
      const Chunk k = chunk(at);
      const uint32_t of_part = k.at * kCopyThreads + threadIdx.x;
      if (of_part >= parts.units[k.part]) continue;
      const uint32_t unit = of_part + (k.part ? parts.units[0] : 0);
      const ExpertCacheMove& move = t.moves[first + k.move];
      uint8_t* const room = t.room + size_t(first + k.move) * t.bytes;
      const uint8_t* const src = kStep == Step::in ? move.host : kStep == Step::out ? t.slot_base[move.slot] : room;
      uint8_t* const dst = kStep == Step::in ? room : kStep == Step::out ? move.back : t.slot_base[move.slot];
      if (!dst || (kStep == Step::settle && !move.out)) continue;
      bytes[a] = reinterpret_cast<const uint4*>(src)[unit];
      to[a] = reinterpret_cast<uint4*>(dst) + unit;
    }
#pragma unroll
    for (int a = 0; a < kCopyAhead; ++a)
      if (to[a]) *to[a] = bytes[a];
    if (kStep != Step::in) continue;
    // A thread of the block for each chunk it landed: the last of a part tells the kernels that wait for it.
    __syncthreads();
    const uint32_t at = c + threadIdx.x * gridDim.x;
    if (threadIdx.x >= kCopyAhead || at >= total) continue;
    const Chunk k = chunk(at);
    ExpertCacheMove& move = t.moves[first + k.move];
    __threadfence();
    if (atomicSub(&move.left[k.part], 1u) == 1u) {
      __threadfence();
      atomicAnd(&t.due[move.name.expert], ~(k.part ? kExpertDownDue : kExpertAheadDue));
    }
    atomicAdd(&t.visit->chunks, 1u);
  }
  if (kStep == Step::out) host_writes_done();  // host memory a later round's kernels read
}

// The tables of every move, the room's experts being in their slots: no two moves have an expert or a slot in common.
__global__ void k_expert_cache_moved(ExpertCacheTables t) {
  const int n = t.head->moves;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const ExpertCacheMove move = t.moves[i];
    const ExpertCacheName in = move.name, out = t.slot_expert[move.slot];
    const ExpertCacheLayerTables to = t.layers[in.layer], from = t.layers[out.layer];
    to.due[in.expert] = 0;
    if (!move.out) {
      to.expert_slot[in.expert] = kExpertCacheHost;
      to.bases[in.expert] = move.host;
      continue;
    }
    if (move.back) {
      from.hosts[out.expert] = move.back;
      to.hosts[in.expert] = nullptr;
    }
    from.bases[out.expert] = from.hosts[out.expert];
    from.resident[out.expert] = 0;
    from.expert_slot[out.expert] = kExpertCacheHost;
    t.slot_expert[move.slot] = in;
    to.expert_slot[in.expert] = move.slot;
    to.bases[in.expert] = t.slot_base[move.slot];
    to.resident[in.expert] = 1;
  }
  __syncthreads();
  if (threadIdx.x == 0) t.head->moves = 0;
}

}  // namespace

void prepare_expert_cache() {
  constexpr size_t kStatic = 8192;  // the kernel's own shared arrays, at most
  constexpr size_t kAges = kExpertCacheSlots * sizeof(uint32_t);
  static_assert(kAges + kStatic <= 96 << 10);
  if (cudaFuncSetAttribute(k_expert_cache_plan, cudaFuncAttributeMaxDynamicSharedMemorySize, int(kAges)) != cudaSuccess)
    throw std::runtime_error("expert_cache_plan: no shared memory for the slots' ages");
}

namespace {

template <Step kStep>
void copy_step(const ExpertCacheTables& t, cudaStream_t st, int blocks) {
  if (!t.moves || !t.room) throw std::logic_error("expert cache: a copy without its room");
  if (!t.ahead || t.ahead % 16 || t.bytes % 16 || t.ahead >= t.bytes || t.bytes / 16 > UINT32_MAX)
    throw std::logic_error("expert cache: an expert whose two parts are no multiples of 16 bytes");
  k_expert_cache_copy<kStep><<<blocks, kCopyThreads, 0, st>>>(t);
}

}  // namespace

void expert_cache_plan(const ExpertCacheTables& t, const int* ids, int pairs, const Launch& L) {
  if (!t.head || t.experts < 1 || t.experts > kExpertCacheExperts || t.most_slots < 1 ||
      t.most_slots > kExpertCacheSlots)
    throw std::logic_error("expert_cache_plan: no cache tables for the layer");
  if (pairs < 1 || pairs > kExpertCachePairs) throw std::logic_error("expert_cache_plan: pairs out of range");
  const size_t ages = (size_t(t.most_slots) + 3) / 4 * 16;
  launch_dependent_smem(k_expert_cache_plan, dim3(1), dim3(kPlanThreads), ages, L, t, ids, pairs);
}

void expert_cache_plan_split(const ExpertCacheTables& t, const ExpertCacheSplit& split, const int* ids, int pairs,
                             cudaStream_t st) {
  if (!t.head || t.experts < 1 || t.experts > kExpertCacheExperts || !split.box || !split.visit || !split.handed)
    throw std::logic_error("expert_cache_plan_split: no cache tables for the layer, or no mailbox for the CPU's experts");
  if (pairs < 1 || pairs > kHybridPublishPairs) throw std::logic_error("expert_cache_plan_split: pairs out of range");
  if (split.share_milli < 0 || split.share_milli > 1000)
    throw std::logic_error("expert_cache_plan_split: CPU share out of range");
  k_expert_cache_plan_split<<<1, kPlanThreads, 0, st>>>(t, split, ids, pairs);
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
                         cudaEvent_t fork, cudaEvent_t join, size_t first, cudaEvent_t first_join,
                         const ExpertCacheSplit* split) {
  if (first && (!first_join || first % 16 || first >= t.bytes))
    throw std::logic_error("expert_cache_beside: a first part of the copies that is none of an expert's");
  if (split) expert_cache_plan_split(t, *split, ids, pairs, st);
  else expert_cache_plan(t, ids, pairs, st);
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
