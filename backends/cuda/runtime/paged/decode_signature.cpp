// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a captured decode graph holds of the weights: a publish that changes none of it keeps the graphs, so that
// decode -> prefill -> the same decode costs no capture.
#include "backends/cuda/runtime/paged/weight_publish.h"

#include <cstdio>
#include <variant>

namespace flyx::cuda::paged {

namespace {

// A layer's expert modes in the decode signature (last_decode_expert_gather), a bit each: a change takes new graphs.
enum ExpertGatherBit : uint8_t {
  kGatherR1 = 1u << 0,
  kGatherMulti = 1u << 1,
  kGatherAllResident = 1u << 2,
  kGatherCpuCompute = 1u << 3,
  kGatherPageableCold = 1u << 4,
  kGatherCache = 1u << 5,
  kGatherCacheSplit = 1u << 6,
};

uint8_t expert_modes(const flyx_bmodel* m, const ExpertLayer& el) {
  if (el.moe_blocks.empty()) return 0;
  const auto& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
  uint8_t bits = 0;
  if (moe.paged_gather_r1) bits |= kGatherR1;
  if (moe.paged_gather_multi) bits |= kGatherMulti;
  if (moe.paged_all_resident) bits |= kGatherAllResident;
  if (moe.paged_any_cpu_compute) bits |= kGatherCpuCompute;
  if (moe.paged_any_pageable_cold) bits |= kGatherPageableCold;
  if (moe.paged_cache) bits |= kGatherCache;
  if (moe.paged_cache_handed) bits |= kGatherCacheSplit;
  return bits;
}

// Stores `now` in `last`; whether it was another value.
template <class T>
bool moved_on(T& last, T now) {
  if (last == now) return false;
  last = std::move(now);
  return true;
}

// The graph binds the device tables.  Only bank loops capture the addresses stored in them, so these have an epoch of
// their own (a cached layer runs none).
bool expert_addresses_changed(PagedWeightsState& st) {
  std::vector<const uint8_t*> bases;
  size_t groups = 0;
  for (const ExpertLayer& el : st.expert_layers) groups += el.last_bases.size();
  bases.reserve(groups);
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const ExpertLayer& el = st.expert_layers[li];
    if (expert_cache_live(st, li)) bases.resize(bases.size() + el.last_bases.size());
    else bases.insert(bases.end(), el.last_bases.begin(), el.last_bases.end());
  }
  return moved_on(st.last_decode_expert_bases, std::move(bases));
}

bool expert_modes_changed(const flyx_bmodel* m, PagedWeightsState& st) {
  std::vector<uint8_t> modes;
  modes.reserve(st.expert_layers.size());
  for (const ExpertLayer& el : st.expert_layers) modes.push_back(expert_modes(m, el));
  return moved_on(st.last_decode_expert_gather, std::move(modes));
}

bool dense_changed(PagedWeightsState& st) {
  std::vector<uint8_t*> bases;
  std::vector<uint8_t> on_cpu;
  bases.reserve(st.dense_objs.size());
  on_cpu.reserve(st.dense_objs.size());
  for (const DenseObject& obj : st.dense_objs) {
    bases.push_back(obj.last_bound_base);
    on_cpu.push_back(obj.currently_cpu_mlp ? 1u : 0u);
  }
  const bool moved = moved_on(st.last_decode_dense_bases, std::move(bases));
  return moved_on(st.last_decode_dense_cpu, std::move(on_cpu)) || moved;
}

bool ring_changed(PagedWeightsState& st) {
  const DecodeDenseRing& ring = st.dense_ring;
  std::vector<std::pair<size_t, uint8_t>> objs;
  objs.reserve(ring.objs.size());
  for (size_t idx : ring.objs) objs.emplace_back(idx, st.dense_objs[idx].cpu_split ? uint8_t(1) : uint8_t(0));
  const bool base = moved_on(st.last_decode_ring_base, ring.base);
  const bool slots = moved_on(st.last_decode_ring_slots, std::array<size_t, 2>{ring.slot_bytes[0], ring.slot_bytes[1]});
  return moved_on(st.last_decode_ring_objs, std::move(objs)) || base || slots;
}

void report(const flyx_bmodel* m, const PagedWeightsState& st) {
  int r1 = 0, multi = 0, all_resident = 0, splits = 0;
  for (const uint8_t modes : st.last_decode_expert_gather) {
    r1 += (modes & kGatherR1) != 0;
    multi += (modes & kGatherMulti) != 0;
    all_resident += (modes & kGatherAllResident) != 0;
    splits += (modes & kGatherCacheSplit) != 0;
  }
  const size_t layers = st.expert_layers.size();
  std::fprintf(stderr, "flyx-cuda: paged decode gather: r1=%d/%zu multi=%d/%zu all_resident=%d/%zu\n", r1, layers,
               multi, layers, all_resident, layers);
  if (splits && cache_split_auto(m))
    std::fprintf(stderr, "flyx-cuda: automatic CPU split of cache misses enabled in %d layers\n", splits);
}

}  // namespace

void publish_decode_signature(WeightPublish& pub) {
  flyx_bmodel* const m = pub.m;
  PagedWeightsState& st = pub.st;
  if (expert_addresses_changed(st)) m->expert_base_epoch.fetch_add(1, std::memory_order_relaxed);
  bool changed = pub.splits_changed || !st.has_decode_sig;
  changed |= dense_changed(st);
  changed |= expert_modes_changed(m, st);
  changed |= ring_changed(st);
  if (!changed) return;
  st.has_decode_sig = true;
  m->opened_epoch.fetch_add(1, std::memory_order_relaxed);
  if (m->verbose && !st.expert_layers.empty()) report(m, st);
}

}  // namespace flyx::cuda::paged
