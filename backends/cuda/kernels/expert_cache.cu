// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/kernels/launchers/expert_cache.cuh"

#include <stdexcept>

#include "backends/cuda/kernels/common/device.cuh"
#include "backends/cuda/kernels/common/launch.h"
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

// When copying one expert costs several CPU visits, let the clock keep comparing the
// two until those visits would cost the copy. The first deferral is always a timed probe.
__device__ __forceinline__ bool promotion_due(int32_t slot, const flyx_cold_split& p) {
  if (slot > kExpertCacheDeferred) return false;
  const uint64_t visit = uint64_t(p.wake_ns) + p.row_transfer_ns + p.cpu_read_ns + p.serial_ns;
  const uint64_t next = uint64_t(kExpertCacheDeferred - slot) + 2;
  return slot == INT32_MIN || visit > UINT32_MAX || next * visit > p.gpu_read_ns;
}

// The missing experts (miss: a word of the layer's mask each) that ExpertCacheSplit gives the CPU: out of `miss`, into
// split.handed.  Threads take the round's pairs, as k_hybrid_publish's do.
__device__ __forceinline__ int split_misses(const ExpertCacheTables& t, const ExpertCacheSplit& split, const int* ids,
                                            int pairs, uint32_t* miss, int misses, const uint32_t* turn, int slots,
                                            int room) {
  __shared__ int s_id[kHybridPublishPairs];
  __shared__ uint8_t s_rows[kHybridPublishPairs];  // 0 where the pair is no candidate
  __shared__ uint32_t s_count[kHybridPublishPairs];
  static_assert(kHybridMaxRows <= UINT8_MAX);
  __shared__ int s_take, s_jobs[kHybridMaxJobs], s_available[kPlanThreads / 32];
  const bool automatic = split.policy.gpu_read_ns != 0;
  static_assert(kHybridPublishPairs <= kPlanThreads);
  const int p = threadIdx.x;
  for (int e = p; e < t.experts; e += kPlanThreads) split.handed[e] = 0;
  if (p == 0) {
    split.visit->timing.start = 0;
    int take = min(kHybridMaxJobs, automatic ? misses : (misses * split.share_milli + 500) / 1000);
    // The ticket is in host memory. Read it only when there is CPU work.
    if (take > 0 && (split.box->ticket & ~kHybridRefused) != split.visit->gen) take = 0;
    s_take = take;
  }
  if (p < pairs) s_id[p] = ids[p];
  __syncthreads();
  int take = s_take;
  if (!take) return 0;
  int rows = 0;
  if (p < pairs) {
    const int e = s_id[p];
    if (unsigned(e) < unsigned(t.experts) && ((miss[e >> 5] >> (e & 31)) & 1u) && t.layers[t.layer].hosts[e] &&
        !(automatic && promotion_due(t.layers[t.layer].expert_slot[e], split.policy))) {
      bool first = true;
      for (int q = 0; q < pairs; ++q) {
        if (s_id[q] != e) continue;
        first &= q >= p;
        ++rows;
      }
      if (!first || rows > kHybridMaxRows) rows = 0;
    }
    s_rows[p] = uint8_t(rows);
    if (rows) s_count[p] = automatic && split.decode_counts ? split.decode_counts[e] : 0;
  }
  __syncthreads();
  int rank = take;
  if (rows) {
    rank = 0;
    // CPU jobs bypass the cache. For equal work, let the more frequent expert fill a slot.
    const uint32_t count = s_count[p];
    for (int q = 0; q < pairs; ++q) {
      if (!s_rows[q]) continue;
      rank += s_rows[q] < rows ||
              (s_rows[q] == rows && (s_count[q] < count || (s_count[q] == count && q < p)));
    }
    if (automatic && rank < take) s_jobs[rank] = rows;
  }
  if (automatic) {
    // Only actual copies overlap CPU work. Earlier layers may own the room or protect slots for this round.
    int available = 0;
    for (int s = p; s < slots; s += kPlanThreads) available += turn[s] != kTaken;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) available += __shfl_down_sync(~0u, available, o);
    if ((p & 31) == 0) s_available[p / 32] = available;
    const int jobs = __syncthreads_count(rank < take);
    if (p == 0) {
      int total = 0;
      for (int w = 0; w < kPlanThreads / 32; ++w) total += s_available[w];
      const int available = min(total, room);
      const auto choice = cold_split::choose_cache(split.policy, split.rows, misses, available, s_jobs, jobs);
      s_take = choice.covered;
      if (cold_split::cache_rates(split.policy) && split.rows > 0 && split.rows <= kHybridMaxRows) {
        // Where the price already favours the covered split, still probe the next
        // single-row job. Only the measured winner may displace the last fill.
        int trial = choice.priced;
        if (available >= misses && trial == s_take && s_take < jobs && misses <= kHybridMaxJobs &&
            s_jobs[s_take] == 1)
          ++trial;
        // Even an unopposed covered split can miss the CPU deadline.
        if (trial)
          s_take = split.visit->timing.begin(split.rows, misses, s_take, trial, global_ns());
      }
    }
    __syncthreads();
    take = s_take;
  }
  if (rank < take) {
    const int e = s_id[p];
    split.handed[e] = 1;
    // Count only the handoff that actually displaced the last fill.
    if (automatic && take == misses && rank + 1 == take) {
      int32_t& slot = t.layers[t.layer].expert_slot[e];
      slot = slot == kExpertCacheHost ? kExpertCacheDeferred : slot - 1;
    }
    atomicAnd(&miss[e >> 5], ~(1u << (e & 31)));
  }
  return __syncthreads_count(rank < take);
}

// One block: experts are dealt to threads by id, 32 consecutive ones to a warp, so a warp's ballot is a word of the
// layer's expert mask and a miss's place in the list is the bits before it.  The slots' turns to be
// replaced, the least first, lie in the shared memory the launch asks for, [most_slots].
template <bool kSplit>
__device__ __forceinline__ void plan_experts(const ExpertCacheTables& t, const ExpertCacheSplit* split, const int* ids,
                                             int pairs) {
  extern __shared__ __align__(16) uint32_t s_turn[];
  __shared__ uint8_t s_routed[kExpertCacheExperts];
  __shared__ int s_busy;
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
  __syncthreads();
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
      t.slot_reused[slot] = 1;
    }
    const bool host = slot == kExpertCacheHost || slot <= kExpertCacheDeferred;
    const uint32_t hit = __ballot_sync(~0u, !host);
    const uint32_t miss = __ballot_sync(~0u, routed && host);
    if (lane == 0) {
      s_hit[w] = hit;
      s_miss[w] = miss;
    }
  }
  __syncthreads();

  int misses = 0;
  for (int w = 0; w < words; ++w) misses += __popc(s_miss[w]);
  // A hit just wrote age zero. Only misses need to check for host readers or rank the slots.
  if (misses) {
    if (tid == 0) s_busy = t.cpu_busy && *t.cpu_busy;
    // Protect the last round by actual age, even across clock wrap. Among eligible slots, age a reused expert
    // half as fast as one seen only at admission. A stream of one-off routes then displaces fewer hot experts.
    for (int s = 4 * tid; s < slots; s += 4 * kPlanThreads) {
      const uint4 used = *reinterpret_cast<const uint4*>(t.slot_used + s);
      const auto turn = [&](int i, uint32_t u) {
        if (s + i >= slots) return kTaken;
        // Even a cache smaller than a round's layer count can fill its vacant slots immediately.
        // Zero is also a valid timestamp after wraparound, so confirm the name.
        if (!u && t.slot_expert[s + i].vacant()) return 0u;
        const uint32_t age = tick - u;
        if (age < layers) return kTaken;
        return ~(t.slot_reused[s + i] ? age - age / 2 : age);
      };
      *reinterpret_cast<uint4*>(s_turn + s) = make_uint4(turn(0, used.x), turn(1, used.y), turn(2, used.z), turn(3, used.w));
    }
    __syncthreads();
    for (int i = tid; i < moves; i += kPlanThreads) s_turn[t.moves[i].slot] = kTaken;
    __syncthreads();
  }
  // The oldest-first selection exhausts vacancies before it names an occupied slot. A vacancy can receive
  // the copy directly, leaving the room available for moves whose victims may still be read this pass.
  const int vacant = t.head->vacant;
  const int room = vacant + t.room_experts - moves;
  // A late CPU job can outlive its round. Another sequence may run the next plan on this same layer.
  // Clear the new publish mask even then, but do not let an outbound copy reuse any of its host places.
  const int pending = misses && !s_busy ? misses : 0;
  int handed = 0;
  if constexpr (kSplit) handed = split_misses(t, *split, ids, pairs, s_miss, pending, s_turn, slots, room);
  const int most = min(pending - handed, room);
  int fills = 0;
  if (most > 0) {
    for (int w = warp; w < words; w += kPlanThreads / 32) {
      if (!((s_miss[w] >> lane) & 1u)) continue;
      int at = __popc(s_miss[w] & ((1u << lane) - 1u));
      for (int b = 0; b < w; ++b) at += __popc(s_miss[b]);
      s_list[at] = uint16_t(w * 32 + lane);
    }
    // Keep a runner-up per thread. The whole block otherwise waits for the winner to rescan its slots
    // after every fill, even when that thread never wins again.
    uint64_t second = kNoSlot;
    const auto oldest_of_mine = [&] {
      uint64_t o = kNoSlot;
      for (int s = 4 * tid; s < slots; s += 4 * kPlanThreads) {
        const uint4 turn = *reinterpret_cast<const uint4*>(s_turn + s);
        const auto take = [&](int i, uint32_t a) {
          if (a == kTaken) return;
          // At age UINT32_MAX an occupied slot also has turn zero. Rank it after every vacant slot.
          const uint32_t rank = !a && t.slot_expert[s + i].vacant() ? 0u : a + 1;
          const uint64_t key = uint64_t(rank) << 32 | uint32_t(s + i);
          second = min(second, max(o, key));
          o = min(o, key);
        };
        take(0, turn.x), take(1, turn.y), take(2, turn.z), take(3, turn.w);
      }
      return o;
    };
    uint64_t own = oldest_of_mine();
    for (; fills < most; ++fills) {
      const uint32_t rank = __reduce_min_sync(~0u, uint32_t(own >> 32));
      const uint32_t slot = __reduce_min_sync(~0u, uint32_t(own >> 32) == rank ? uint32_t(own) : UINT32_MAX);
      uint64_t oldest = uint64_t(rank) << 32 | slot;
      if (lane == 0) s_oldest[warp] = oldest;
      __syncthreads();
#pragma unroll
      for (int w = 0; w < kPlanThreads / 32; ++w) oldest = min(oldest, s_oldest[w]);
      __syncthreads();
      if (oldest == kNoSlot) break;
      if (own == oldest) {
        s_victim[fills] = uint16_t(oldest);
        if (fills + 1 < most) {
          s_turn[uint32_t(oldest)] = kTaken;
          own = second;
          second = kNoSlot;
          if (own == kNoSlot) own = oldest_of_mine();
        }
      }
    }
    __syncthreads();
    const Parts parts(t);
    for (int i = tid; i < fills; i += kPlanThreads) {
      const int slot = s_victim[i], e = s_list[i], at = moves + i;
      const ExpertCacheName out = t.slot_expert[slot];
      const uint8_t* const host = mine.hosts[e];
      uint8_t* const back = out.vacant() || t.layers[out.layer].hosts[out.expert] ? nullptr : const_cast<uint8_t*>(host);
      t.moves[at] = {host, back, slot, {uint16_t(t.layer), uint16_t(e)}, {parts.chunks[0], parts.chunks[1]}, false};
      t.slot_used[slot] = tick;
      mine.expert_slot[e] = kExpertCacheRoom;
      t.due[e] = kExpertAheadDue | kExpertDownDue | kExpertInRoom;
      mine.bases[e] = at < vacant ? t.slot_base[slot] : t.room + size_t(at - vacant) * t.bytes;
    }
  }
  if (tid == 0) {
    // An earlier layer's copy can still be reading vacant. Only settle changes that count.
    ExpertCacheHead& h = *t.head;
    h.tick = tick;
    int hits = 0;
    for (int w = 0; w < words; ++w) hits += __popc(s_hit[w]);
    h.hits += hits;
    h.fills += fills;
    h.mapped += misses - fills;
    h.moves = moves + fills;
    t.visit->first = moves;
    t.visit->n = fills;
    if constexpr (kSplit) split->visit->cache.copied += fills;
  }
}

__global__ void __launch_bounds__(kPlanThreads) k_expert_cache_plan(ExpertCacheTables t, const int* ids, int pairs) {
  plan_experts<false>(t, nullptr, ids, pairs);
}

__global__ void __launch_bounds__(kPlanThreads)
    k_expert_cache_plan_split(ExpertCacheTables t, ExpertCacheSplit split, const int* ids, int pairs) {
  plan_experts<true>(t, &split, ids, pairs);
}

enum class Step { in, out, settle };

// One step's bytes of its moves (settle: of all, else of the layer's last plan), in batches of adjacent chunks.
// Deal the batches round the blocks, all ahead parts first, then all down parts.
template <Step kStep>
__global__ void __launch_bounds__(kCopyThreads) k_expert_cache_copy(ExpertCacheTables t) {
  const int vacant = t.head->vacant;
  const int first = kStep == Step::settle ? vacant : t.visit->first;
  const int n = kStep == Step::settle ? t.head->moves - first : t.visit->n;
  if (n <= 0) return;
  if constexpr (kStep == Step::out) {
    // Even a move with a host mirror must be marked complete for settlement. If every
    // victim has a mirror, there are no chunks to walk or host writes to fence.
    bool write_back = false;
    for (int i = threadIdx.x; i < n; i += kCopyThreads) {
      ExpertCacheMove& move = t.moves[first + i];
      if (blockIdx.x == 0) move.out = true;
      write_back |= move.back != nullptr;
    }
    if (!__syncthreads_or(write_back)) return;
  }
  const Parts parts(t);
  uint32_t block = blockIdx.x;
  for (uint32_t part = 0; part < 2; ++part) {
    const uint32_t batches = (parts.chunks[part] + kCopyAhead - 1) / kCopyAhead;
    const uint32_t total = uint32_t(n) * batches;
    for (; block < total; block += gridDim.x) {
      const uint32_t index = block / batches;
      const uint32_t chunk = (block - index * batches) * kCopyAhead;
      const uint32_t count = min(uint32_t(kCopyAhead), parts.chunks[part] - chunk);
      const int i = first + int(index);
      ExpertCacheMove& move = t.moves[i];
      uint8_t* const room = i < vacant ? t.slot_base[move.slot] : t.room + size_t(i - vacant) * t.bytes;
      const uint8_t* const src = kStep == Step::in ? move.host : kStep == Step::out ? t.slot_base[move.slot] : room;
      uint8_t* const dst = kStep == Step::in ? room : kStep == Step::out ? move.back : t.slot_base[move.slot];
      if (!dst || (kStep == Step::settle && !move.out)) continue;
      const uint32_t at = chunk * kCopyThreads + threadIdx.x;
      const uint32_t unit = at + (part ? parts.units[0] : 0);
      uint4 bytes[kCopyAhead];
#pragma unroll
      for (int a = 0; a < kCopyAhead; ++a)
        if (at + a * kCopyThreads < parts.units[part])
          bytes[a] = reinterpret_cast<const uint4*>(src)[unit + a * kCopyThreads];
#pragma unroll
      for (int a = 0; a < kCopyAhead; ++a)
        if (at + a * kCopyThreads < parts.units[part])
          reinterpret_cast<uint4*>(dst)[unit + a * kCopyThreads] = bytes[a];
      if (kStep != Step::in) continue;
      // A batch never straddles parts. Publish its actual chunk count only after every lane has stored.
      __syncthreads();
      if (threadIdx.x == 0) {
        __threadfence();
        if (atomicSub(&move.left[part], count) == count) {
          __threadfence();
          atomicAnd(&t.due[move.name.expert], ~(part ? kExpertDownDue : kExpertAheadDue));
        }
        atomicAdd(&t.visit->chunks, count);
      }
    }
    block -= total;  // continue dealing batches across the grid, even for parts smaller than a block
  }
  if (kStep == Step::out) host_writes_done();  // host memory a later round's kernels read
}

// The tables of every move, the room's experts being in their slots: no two moves have an expert or a slot in common.
__global__ void k_expert_cache_moved(ExpertCacheTables t) {
  const int n = t.head->moves;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const ExpertCacheMove move = t.moves[i];
    const ExpertCacheName in = move.name, out = t.slot_expert[move.slot];
    const ExpertCacheLayerTables to = t.layers[in.layer];
    to.due[in.expert] = 0;
    if (!move.out) {
      if (out.vacant()) t.slot_used[move.slot] = 0;
      to.expert_slot[in.expert] = kExpertCacheHost;
      to.bases[in.expert] = move.host;
      continue;
    }
    if (out.vacant()) {
      atomicSub(&t.head->vacant, 1);
    } else {
      const ExpertCacheLayerTables from = t.layers[out.layer];
      if (move.back) {
        from.hosts[out.expert] = move.back;
        to.hosts[in.expert] = nullptr;
      }
      from.bases[out.expert] = from.hosts[out.expert];
      from.resident[out.expert] = 0;
      from.expert_slot[out.expert] = kExpertCacheHost;
    }
    t.slot_expert[move.slot] = in;
    // A hit while the move was pending belonged to the outgoing expert.
    t.slot_reused[move.slot] = 0;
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
  if (!set_dynamic_smem(k_expert_cache_plan, kAges) || !set_dynamic_smem(k_expert_cache_plan_split, kAges))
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

size_t plan_bytes(const ExpertCacheTables& t, int pairs) {
  if (!t.head || t.experts < 1 || t.experts > kExpertCacheExperts || t.most_slots < 1 ||
      t.most_slots > kExpertCacheSlots)
    throw std::logic_error("expert_cache_plan: no cache tables for the layer");
  if (pairs < 1 || pairs > kExpertCachePairs) throw std::logic_error("expert_cache_plan: pairs out of range");
  return (size_t(t.most_slots) + 3) / 4 * 16;
}

}  // namespace

void expert_cache_plan(const ExpertCacheTables& t, const int* ids, int pairs, const Launch& L) {
  launch_dependent_smem(k_expert_cache_plan, dim3(1), dim3(kPlanThreads), plan_bytes(t, pairs), L, t, ids, pairs);
}

void expert_cache_plan_split(const ExpertCacheTables& t, const ExpertCacheSplit& split, const int* ids, int pairs,
                             const Launch& L) {
  if (!split.box || !split.visit || !split.handed || !t.cpu_busy)
    throw std::logic_error("expert_cache_plan_split: incomplete CPU handoff");
  if (pairs > kHybridPublishPairs) throw std::logic_error("expert_cache_plan_split: pairs out of range");
  if (split.share_milli < 0 || split.share_milli > 1000)
    throw std::logic_error("expert_cache_plan_split: CPU share out of range");
  launch_dependent_smem(k_expert_cache_plan_split, dim3(1), dim3(kPlanThreads), plan_bytes(t, pairs), L, t, split, ids,
                        pairs);
}

void expert_cache_in(const ExpertCacheTables& t, cudaStream_t st, int blocks) { copy_step<Step::in>(t, st, blocks); }

void expert_cache_out(const ExpertCacheTables& t, cudaStream_t st, int blocks) { copy_step<Step::out>(t, st, blocks); }

void expert_cache_settle(const ExpertCacheTables& t, cudaStream_t st) {
  constexpr int kBlocks = 512;  // (device to device: as many as run at once)
  copy_step<Step::settle>(t, st, kBlocks);
  k_expert_cache_moved<<<1, 64, 0, st>>>(t);
}

}  // namespace flyx::cuda
