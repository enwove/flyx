// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The routed experts of a load: each layer's groups packed straight from the file (AVX2 into the host, or copied to
// the device as they are read), and the tables its MoE blocks read them by.
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/deferred_expert_pack.h"
#include "backends/cuda/runtime/paged/weight_load.h"

#include <cstring>
#include <string>
#include <variant>

namespace flyx::cuda::paged {

namespace {

// A group layout's offsets as paged_group_offsets gives them (deferred_layer_destinations checks them against the
// layer's description).
PagedGroupOffsets group_offsets(const PagedGroupLayout& lo) {
  PagedGroupOffsets o;
  o.gu_data = lo.gu_data_off;
  o.gu_scales = lo.gu_scales_off;
  o.gu_rs = lo.gu_rs_off;
  o.up_data = lo.up_data_off;
  o.up_scales = lo.up_scales_off;
  o.up_rs = lo.up_rs_off;
  o.dn_data = lo.dn_data_off;
  o.dn_scales = lo.dn_scales_off;
  o.dn_rs = lo.dn_rs_off;
  o.bytes = lo.group_bytes;
  o.has_rs = lo.has_rs;
  return o;
}

std::vector<DeferredGroupTarget> pack_targets(const ExpertItem& it) {
  std::vector<DeferredGroupTarget> targets;
  for (size_t gi = 0; gi < it.layer.groups.size(); ++gi) {
    const ExpertGroupEntry& g = it.layer.groups[gi];
    DeferredGroupTarget t;
    t.device = g.host_ptr == nullptr;
    t.base = t.device ? it.device_at[gi] : g.host_ptr;
    t.first_expert = g.first_expert;
    t.count = g.count;
    t.slab_bytes = g.slab_bytes;
    t.offsets = group_offsets(g.layout);
    targets.push_back(t);
  }
  return targets;
}

// The bytes of the groups no plane covers, zeroed: whole-object copies are deterministic.
void zero_gaps(WeightLoad& load, const PagedExpertLayer& layer, const std::vector<DeferredGroupTarget>& targets) {
  bool on_device = false;
  for (const DeferredGroupTarget& t : targets) {
    for (const ObjectRange& gap : object_gaps(deferred_group_planes(layer, t.count, t.offsets), t.slab_bytes)) {
      if (t.device) {
        (void)load.lanes.h2d([&](cudaStream_t s) { CK(cudaMemsetAsync(t.base + gap.offset, 0, gap.bytes, s)); });
        on_device = true;
      } else {
        std::memset(t.base + gap.offset, 0, gap.bytes);
      }
    }
  }
  if (on_device) load.lanes.sync(FenceStream::kH2DCritical);  // the loader's own copies land over the zeroed gaps
}

void pack_layer(WeightLoad& load, const ExpertItem& it) {
  const PagedExpertLayer& layer = *it.described;
  const std::vector<ExpertGroupEntry>& groups = it.layer.groups;
  const std::vector<DeferredGroupTarget> targets = pack_targets(it);
  const std::string name = groups.empty() ? std::string("experts") : load.tbl.get(groups.front().tid).name;
  const DeferredLayerDestinations dest = deferred_layer_destinations(layer, targets, name);
  zero_gaps(load, layer, targets);
  WeightLoader& loader = load.loader;
  loader.expert_into(layer.gate_up.weights, dest.gate_up, /*first_scales=*/layer.stacked, /*sync_device=*/false);
  if (dest.separate) loader.expert_into(layer.up.weights, dest.up, /*first_scales=*/false, /*sync_device=*/false);
  loader.expert_into(layer.down.weights, dest.down, /*first_scales=*/false, /*sync_device=*/false);
  loader.trim_read();
  for (size_t gi = 0; gi < groups.size(); ++gi) {
    if (targets[gi].device) {
      load.packed_on_device(groups[gi].tid, groups[gi].slab_bytes);
    } else {
      load.tbl.add_host_valid_range(groups[gi].tid, 0, groups[gi].slab_bytes);
    }
    load.expert_bytes += groups[gi].packed_bytes;
  }
}

// The groups with a slot in the pool besides their host copy, copied there while the next layer is read; neighbours in
// both the host and the device as one copy (WDDM submits each).
void copy_dual_groups(WeightLoad& load, const ExpertItem& it) {
  struct Run {
    uint8_t* to = nullptr;
    const uint8_t* from = nullptr;
    const uint8_t* host_alloc = nullptr;
    size_t bytes = 0;
  } run;
  const auto flush = [&] {
    if (run.bytes == 0) return;
    (void)load.lanes.h2d(
        [&](cudaStream_t s) { copy_on_stream(run.to, run.from, run.bytes, cudaMemcpyHostToDevice, s); });
    run.bytes = 0;
  };
  for (int gi : it.dual_groups) {
    const ExpertGroupEntry& g = it.layer.groups[size_t(gi)];
    uint8_t* const slot = load.tbl.current_device_ptr(g.tid, 0, g.slab_bytes);
    if (!slot || !g.host_ptr || !g.gpu_accessible) continue;
    const uint8_t* const host_alloc = load.tbl.get(g.tid).host_alloc_base();
    if (run.bytes > 0 && run.to + run.bytes == slot && run.from + run.bytes == g.host_ptr &&
        run.host_alloc == host_alloc) {
      run.bytes += g.slab_bytes;
    } else {
      flush();
      run = {slot, g.host_ptr, host_alloc, g.slab_bytes};
    }
    load.packed_on_device(g.tid, g.slab_bytes);
    load.rt.mark_dual_copy_host(g.tid);
  }
  flush();
}

// The layer's device tables: its groups' addresses, what is resident, what the CPU may run, and the routes' counts.
void alloc_tables(WeightLoad& load, ExpertLayer& el) {
  const size_t groups = el.groups.size(), experts = size_t(el.n_experts);
  if (experts > 0) {
    el.route_histogram = load.m->alloc<uint32_t>(2 * experts);
    (void)load.lanes.h2d(
        [&](cudaStream_t s) { CK(cudaMemsetAsync(el.route_histogram, 0, 2 * experts * sizeof(uint32_t), s)); });
  }
  CK(cuda_alloc_device(&el.dev_bases, groups * sizeof(const uint8_t*)));
  CK(cuda_alloc_device(&el.dev_hosts, groups * sizeof(const uint8_t*)));
  CK(cuda_alloc_device(&el.dev_resident, experts * sizeof(uint8_t)));
  CK(cuda_alloc_device(&el.dev_cpu_ok, experts * sizeof(uint8_t)));
  (void)load.lanes.h2d([&](cudaStream_t s) { CK(cudaMemsetAsync(el.dev_cpu_ok, 0, experts * sizeof(uint8_t), s)); });
  (void)upload_layer_dev_hosts(load.lanes, el);
}

void wire_moe(MoeBlock& moe, const ExpertItem& it) {
  const ExpertLayer& el = it.layer;
  const PagedGroupLayout& lo = el.layout;
  moe.described_experts = it.described;
  moe.route_histogram = el.route_histogram;
  moe.paged_group_bases_dev = el.dev_bases;
  moe.paged_group_hosts_dev = el.dev_hosts;
  moe.paged_resident_dev = el.dev_resident;
  moe.paged_gu = {lo.gu_data_off, lo.gu_scales_off, lo.gu_rs_off, lo.gu_data_stride, lo.gu_scales_stride};
  moe.paged_up = {lo.up_data_off, lo.up_scales_off, lo.up_rs_off, lo.up_data_stride, lo.up_scales_stride};
  moe.paged_dn = {lo.dn_data_off, lo.dn_scales_off, lo.dn_rs_off, lo.dn_data_stride, lo.dn_scales_stride};
  moe.paged_group_experts = el.group_experts;
  moe.paged_has_rs = lo.has_rs;
  moe.paged_gather_r1 = false;
  moe.paged_gather_multi = false;
  moe.paged_cpu_ok_dev = el.dev_cpu_ok;
  moe.paged_hybrid_ready = false;
  moe.paged_groups.resize(el.groups.size());
}

void keep_layer(WeightLoad& load, ExpertItem& it) {
  alloc_tables(load, it.layer);
  for (int bi : it.layer.moe_blocks) wire_moe(std::get<MoeBlock>(load.m->blocks[size_t(bi)]), it);
  PagedWeightsState& st = load.st;
  const int p = it.layer.physical_layer;
  st.phys_to_expert[p] = st.expert_layers.size();
  if (p == load.sk.drafter_expert_layer) st.drafter_expert_layer = p;
  st.expert_layers.push_back(std::move(it.layer));
}

}  // namespace

void pack_experts(WeightLoad& load, PinnedOpener& opener) {
  for (ExpertItem& it : load.experts) {
    opener.wait(it.open_pieces);
    const Stopwatch packing;
    pack_layer(load, it);
    copy_dual_groups(load, it);
    load.expert_s += packing.seconds();
    const Stopwatch tables;
    keep_layer(load, it);
    load.tables_s += tables.seconds();
  }
}

}  // namespace flyx::cuda::paged
