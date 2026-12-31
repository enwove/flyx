// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/kv_spill_buffers.h"

#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/kv_cache_rules.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace flyx::cuda {

namespace {

// The pairs a round's gather may miss, at most (once strata_scratch has set the stride).
size_t most_misses(const flyx_seq* s, const KvTierPlan& plan) {
  return size_t(FLYX_MAX_ROWS) * size_t(plan.session_copies.nkv) * size_t(s->strata.sel_stride);
}

// Host memory a layer in tiers takes, pinned or pageable (with its drain).
struct LayerHost {
  size_t pinned = 0, pageable = 0, drain = 0;
};

LayerHost layer_host(const flyx_bmodel* m, const flyx_seq* s, const KvBuf& b, const KvSpec& k) {
  const size_t granule = vmm_granularity();
  const size_t all = vmm::round_up(size_t(s->cap) * b.row, granule);
  const size_t device = vmm::round_up(size_t(b.device_positions) * b.row, granule);
  const size_t rest = size_t(s->cap - b.device_positions);
  const size_t scale_row = k.scaled() ? size_t(k.nkv) * sizeof(float) : 0;
  LayerHost h;
  h.pinned = 2 * (all - device) + 2 * checkpoint_align(size_t(s->cap) * scale_row);
  h.pageable = 2 * rest * b.row + 2 * rest * scale_row;
  h.drain = paged::page_drain_bytes(kRing, m->wide_rows, b.row, k.nkv, k.scaled()).total();
  return h;
}

// Device memory a pinned layer would take on top if it spilled: its tail ring, and its scales' or its hot pairs'.
size_t spill_vram(const flyx_bmodel* m, const KvTierPlan& plan, const KvBuf& b, const KvSpec& k) {
  const size_t granule = vmm_granularity();
  const size_t device = vmm::round_up(size_t(b.device_positions) * b.row, granule);
  const int gap = device > 0 && device % b.row != 0 ? 1 : 0;
  const size_t slots = size_t(plan.spill_ring_rows + gap);
  size_t bytes = 2 * (device == 0 ? checkpoint_align(size_t(plan.spill_ring_rows) * b.row)
                                  : vmm::round_up(slots * b.row, granule));
  const int hot = m->opt.kernels.strata_hot;
  if (k.scaled()) {
    bytes += 2 * checkpoint_align(slots * size_t(k.nkv) * sizeof(float));
  } else if (hot > 0) {
    int bits = 0;
    while ((1 << bits) < hot) ++bits;
    const size_t tags = size_t(k.nkv) << bits;
    bytes += 2 * checkpoint_align(tags * sizeof(int32_t)) + checkpoint_align(tags * 4 * size_t(k.hd) * sizeof(kv16));
  }
  return bytes;
}

}  // namespace

void bind_page_gather(flyx_seq* s, KvBuf& b, int hd, const paged::PageGatherBlock& block, size_t layer, void* host,
                      void* dev, int32_t* miss_map) {
  // The part at `offset` as the host and as the device address it.
  const auto part = [&]<class T>(size_t offset, T*& on_host, T*& on_device) {
    on_host = reinterpret_cast<T*>(static_cast<uint8_t*>(host) + offset);
    on_device = reinterpret_cast<T*>(static_cast<uint8_t*>(dev) + offset);
  };
  PageGatherCtx ctx{};
  ctx.k_page = b.k_page;
  ctx.v_page = b.v_page;
  ctx.ks_page = b.ks_page;
  ctx.vs_page = b.vs_page;
  part(block.head.req, ctx.req_host, ctx.req_dev);
  part(block.head.bounce_kv, ctx.bounce_kv_host, ctx.bounce_kv_dev);
  part(block.head.bounce_scale, ctx.bounce_scale_host, ctx.bounce_scale_dev);
  ctx.miss_count_host = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(host) + block.head.cnt);
  ctx.miss_count_dev = miss_map + block.max_misses;
  ctx.miss_map = miss_map;
  ctx.nkv = b.nkv;
  ctx.hd = hd;
  ctx.fmt = b.fmt;
  ctx.max_misses = int(block.max_misses);
  ctx.cap = s->cap;
  ctx.device_positions = b.device_positions;
  s->page_ctxs.push_back(ctx);
  b.page_ctx = &s->page_ctxs.back();

  const paged::PageGatherBlock::Drain& at = block.drains[layer];
  PageDrainLayer d{};
  d.k = static_cast<const uint8_t*>(b.k);
  d.v = static_cast<const uint8_t*>(b.v);
  d.ks = b.ks;
  d.vs = b.vs;
  part(at.k, d.drain_k_host, d.drain_k);
  part(at.v, d.drain_v_host, d.drain_v);
  if (at.ks) {
    part(at.ks, d.drain_ks_host, d.drain_ks);
    part(at.vs, d.drain_vs_host, d.drain_vs);
  }
  d.row_bytes = b.row;
  d.nkv = b.nkv;
  d.device_positions = b.device_positions;
  d.ring_base = b.page_ring_base;
  d.ring = b.page_ring;
  s->page_drain_host.push_back(d);
}

void alloc_spill_buffers(const flyx_bmodel* m, flyx_seq* s, const KvTierPlan& plan) {
  if (s->page_layers.empty()) return;
  const size_t misses = most_misses(s, plan);
  int32_t* miss_map = s->alloc<int32_t>(misses + 1);  // the final word counts this gather's requests
  s->page_drain_dev = s->alloc<PageDrainLayer>(s->page_layers.size());
  // The budget's split (kv_tier_plan.cpp) and the worst-case reservation below count the same parts.
  paged::PageGatherBlock block(misses, plan.head_bytes);
  for (const int kv : s->page_layers) {
    const KvBuf& b = s->kv[size_t(kv)];
    block.add(paged::page_drain_bytes(kRing, m->wide_rows, b.row, b.nkv, b.ks_page != nullptr));
  }
  if (s->dry) {
    s->dry_host_bytes += block.bytes;
    return;
  }
  CK(cuda_alloc_pinned(&s->page_pinned_host, block.bytes, cudaHostAllocMapped));
  std::memset(s->page_pinned_host, 0, block.bytes);
  CK(cudaHostGetDevicePointer(&s->page_pinned_dev, s->page_pinned_host, 0));
  for (size_t i = 0; i < s->page_layers.size(); ++i) {
    const size_t kv = size_t(s->page_layers[i]);
    bind_page_gather(s, s->kv[kv], m->states.kv[kv].hd, block, i, s->page_pinned_host, s->page_pinned_dev, miss_map);
  }
  CK(cudaMemcpyAsync(s->page_drain_dev, s->page_drain_host.data(), s->page_drain_host.size() * sizeof(PageDrainLayer),
                     cudaMemcpyHostToDevice, s->st));
  CK(cudaStreamSynchronize(s->st));
  if (m->verbose)
    std::fprintf(stderr, "flyx-cuda: K/V in host memory: %d of %d layers pinned, %d in pageable RAM\n",
                 s->copies - int(s->page_layers.size()), s->copies, int(s->page_layers.size()));
}

void reserve_worst_spill(const flyx_bmodel* m, flyx_seq* s, const KvTierPlan& plan) {
  s->page_spill_auto =
      plan.may_spill && m->opt.pageable_kv == PageableKvMode::automatic && s->pinned_budget != UINT64_MAX;
  if (!s->dry || !s->page_spill_auto) return;
  const size_t misses = most_misses(s, plan);
  const size_t gather = paged::page_gather_layout_head(misses, plan.head_bytes).drains_at;
  const bool spills = !s->page_layers.empty();
  size_t vram = 0;
  size_t now = spills ? gather : 0, all_pinned = 0, all_most = 0;  // host bytes: as planned, no layer spilled, the most
  for (size_t i = 0; i < s->kv.size(); ++i) {
    const KvBuf& b = s->kv[i];
    const KvSpec& k = m->states.kv[i];
    if (!b.vk || !tiered_cache(m, k)) continue;
    const LayerHost h = layer_host(m, s, b, k);
    now += b.pageable ? h.pageable + h.drain : h.pinned;
    all_pinned += h.pinned;
    all_most += std::max(h.pinned, h.pageable + h.drain);
    if (!b.pageable) vram += spill_vram(m, plan, b, k);
  }
  if (!spills) vram += checkpoint_align((misses + 1) * sizeof(int32_t));
  // The drains' table, for every layer (an empty one takes nothing).
  const size_t table_now = checkpoint_align(s->page_layers.size() * sizeof(PageDrainLayer));
  const size_t table_most = checkpoint_align(size_t(s->copies) * sizeof(PageDrainLayer));
  s->page_spill_vram = vram + (table_most > table_now ? table_most - table_now : 0);
  const size_t worst = std::max(all_pinned, gather + all_most);
  s->page_spill_host = worst > now ? worst - now : 0;
}

}  // namespace flyx::cuda
