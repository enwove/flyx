// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The memory a load packs into: slots of the shared pool, host slabs, and the page-locked memory opened as it goes.
#include "backends/cuda/runtime/paged/weight_load.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

using Batch = std::vector<std::pair<int, size_t>>;  // table ids and bytes

void back_dense(WeightLoad& load) {
  const size_t room = available_pinned_room(load.m, load.rt);
  const size_t granule = load.st.host_granule;
  Batch pinned, pageable;
  size_t pinned_bytes = 0;
  for (DenseItem& it : load.dense) {
    if (it.slab_bytes == 0) continue;
    if (it.into == PackInto::device) {
      if (!it.in_pool) load.rt.pin_resident_object(it.tid, it.slab_bytes);
      continue;
    }
    // Past the room for page-locked memory an object goes to pageable memory.
    const size_t with = pinned_bytes + align_up_256(it.slab_bytes);
    if (it.into == PackInto::pinned && vmm::round_up(with, granule) > room) it.into = PackInto::pageable;
    if (it.into == PackInto::pageable) {
      pageable.push_back({it.tid, it.slab_bytes});
    } else {
      pinned.push_back({it.tid, it.slab_bytes});
      pinned_bytes = with;
    }
  }
  if (pinned_bytes > 0) check_pinned_room(load.m, load.rt, vmm::round_up(pinned_bytes, granule));
  if (!pinned.empty())
    load.tbl.ensure_host_backing_batch(pinned, HostTier::pinned, &load.host_vmm, &load.dense_to_open);
  if (!pageable.empty()) load.tbl.ensure_host_backing_batch(pageable, HostTier::pageable);
}

// Describes group `gi` and puts it on the list of where it is packed.
void place_group(WeightLoad& load, ExpertItem& it, int gi) {
  PagedRuntime& rt = load.rt;
  const int tid = it.tids[size_t(gi)];
  const auto& rec = load.tbl.get(tid);
  ExpertGroupEntry& g = it.layer.groups[size_t(gi)];
  g.tid = tid;
  g.part = rec.part;
  g.first_expert = int(rec.expert_first);
  g.count = int(rec.expert_count);
  g.layout = g.count == it.layer.group_experts ? it.layer.layout : paged_group_layout(*it.described, g.count);
  g.packed_bytes = g.layout.bytes;
  g.slab_bytes = rec.logical_bytes;
  if (g.packed_bytes > g.slab_bytes) {
    throw std::out_of_range("paged bind_weights: " + rec.name + " packed bytes (" + std::to_string(g.packed_bytes) +
                            ") exceed manifest logical_bytes (" + std::to_string(g.slab_bytes) + ")");
  }
  g.gpu_accessible = false;
  if (rt.is_first_pack_pool_object(tid) && rec.release_host_on_move) {
    if (!rec.is_pool_resident() || rec.resident_pool_bytes < g.slab_bytes || rec.has_host_backing())
      throw std::logic_error("paged bind_weights: first-pack group " + rec.name + " has no pool slot");
    it.pool_groups.push_back(gi);
  } else if (rt.is_session_resident_object(tid)) {
    it.resident_groups.push_back(gi);
  } else if (rec.is_host_pageable()) {
    it.pageable_groups.push_back(gi);
  } else {
    g.gpu_accessible = true;
    it.pinned_groups.push_back(gi);
    if (rt.is_first_pack_pool_object(tid)) it.dual_groups.push_back(gi);
  }
}

void back_layer(WeightLoad& load, ExpertItem& it) {
  std::vector<ExpertGroupEntry>& groups = it.layer.groups;
  for (int gi = 0; gi < int(groups.size()); ++gi) place_group(load, it, gi);
  size_t pinned_bytes = 0;
  for (int gi : it.pinned_groups) pinned_bytes += align_up_256(groups[size_t(gi)].slab_bytes);
  if (pinned_bytes > 0)
    check_pinned_room(load.m, load.rt, vmm::round_up(pinned_bytes, load.st.host_granule));

  const auto back = [&](const std::vector<int>& of, HostTier tier, VmmStats* stats, std::vector<GranuleRange>* closed) {
    if (of.empty()) return;
    Batch batch;
    for (int gi : of) batch.push_back({groups[size_t(gi)].tid, groups[size_t(gi)].slab_bytes});
    load.tbl.ensure_host_backing_batch(batch, tier, stats, closed);
    for (int gi : of) refresh_expert_group_host(groups[size_t(gi)], load.tbl.get(groups[size_t(gi)].tid), false);
  };
  back(it.pinned_groups, HostTier::pinned, &load.host_vmm, &it.to_open);
  back(it.pageable_groups, HostTier::pageable, nullptr, nullptr);

  it.device_at.assign(groups.size(), nullptr);
  for (int gi : it.pool_groups) {
    ExpertGroupEntry& g = groups[size_t(gi)];
    it.device_at[size_t(gi)] = load.tbl.current_device_ptr(g.tid, 0, g.slab_bytes);
    g.host_ptr = nullptr;
  }
  for (int gi : it.resident_groups) {
    ExpertGroupEntry& g = groups[size_t(gi)];
    load.rt.pin_resident_object(g.tid, g.slab_bytes);
    it.device_at[size_t(gi)] = const_cast<uint8_t*>(load.rt.resident_device_ptr(g.tid));
    g.host_ptr = nullptr;
  }
}

}  // namespace

void queue_reads(WeightLoad& load) {
  WeightLoader& loader = load.loader;
  if (!loader.reads_file()) return;
  for (const DenseItem& it : load.dense) {
    const bool to_host = it.into != PackInto::device;
    for (int bi : it.blocks) {
      if (it.dflash2_codebooks) {
        queue_dflash2_codebooks_reads(loader, load.sd, bi, to_host);
      } else {
        queue_block_dense_reads(loader, load.sd, bi, to_host, has_split_codebooks(load.sd, bi));
      }
    }
  }
  for (const ExpertItem& it : load.experts) {
    const PagedExpertLayer& layer = *it.described;
    for (const PagedExpertProjection* pr : {&layer.gate_up, layer.separate ? &layer.up : nullptr, &layer.down}) {
      if (pr) loader.expert_ahead(pr->weights, pr->experts, /*mapped=*/false);
    }
  }
}

void place_first_pack(WeightLoad& load) {
  const Stopwatch watch;
  Batch first;
  for (const DenseItem& it : load.dense) {
    if (it.in_pool) first.push_back({it.tid, it.slab_bytes});
  }
  for (const ExpertItem& it : load.experts) {
    for (int tid : it.tids) {
      if (load.rt.is_first_pack_candidate(tid)) first.push_back({tid, load.tbl.get(tid).logical_bytes});
    }
  }
  if (!first.empty()) {
    const uint8_t* const arena = static_cast<const uint8_t*>(load.tbl.stream_arena_ptr());
    load.rt.place_first_pack_in_pool(first);
    if (arena && load.tbl.stream_arena_ptr() != arena) load.m->opened_epoch.fetch_add(1, std::memory_order_relaxed);
  }
  load.rt.adopt_first_pack_candidates();
  load.pool_s = watch.seconds();
}

void back_objects(WeightLoad& load) {
  const Stopwatch watch;
  back_dense(load);
  for (ExpertItem& it : load.experts) back_layer(load, it);
  load.host_wait_s += watch.seconds();
}

std::vector<GranuleRange> pieces_in_packing_order(WeightLoad& load) {
  const size_t granule = load.rt.host_pool().granule();
  const size_t most = std::max<size_t>(1, (size_t(128) << 20) / granule);
  std::vector<GranuleRange> pieces;
  for (const GranuleRange& run : load.dense_to_open) cut_pieces(run, most, &pieces);
  for (DenseItem& it : load.dense) {
    if (it.into != PackInto::pinned || it.slab_bytes == 0) continue;
    const HostSpan& span = load.tbl.get(it.tid).host_span;
    it.open_pieces =
        pieces_to_open(pieces, {span.offset / granule, (span.offset + span.bytes + granule - 1) / granule});
  }
  for (ExpertItem& it : load.experts) {
    pieces.insert(pieces.end(), it.to_open.begin(), it.to_open.end());
    it.open_pieces = pieces.size();
  }
  return pieces;
}

}  // namespace flyx::cuda::paged
