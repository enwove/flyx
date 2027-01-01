// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The load of a model's weights into the paged runtime's objects (weight_load.h), from first to last.
#include "backends/cuda/runtime/paged/weight_load.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <cstdio>
#include <stdexcept>

namespace flyx::cuda::paged {

namespace {

// Locks what the working set may hold of the weights in pageable memory, and starts what copies them; the bytes locked.
size_t lock_pageable_weights(WeightLoad& load) {
  const size_t pageable = load.tbl.weight_pageable_host_bytes();
  if (pageable == 0) return 0;
  const size_t pinned = load.tbl.weight_pinned_host_bytes(), peak = load.rt.plan_pinned_peak_bytes();
  const size_t budget =
      pageable_ws_lock_budget(pageable, sample_process_memory(), peak > pinned ? peak - pinned : 0);
  WorkingSetFloorResult floor{};
  const size_t locked = budget > 0 ? load.tbl.lock_pageable_working_set(budget, &floor) : 0;
  load.rt.transfer_engine().ensure_wc_ring();
  load.rt.transfer_engine().ensure_workers();
  return locked;
}

void report(const WeightLoad& load, const LoadTimes& file, bool core_reads, size_t locked, double total_s) {
  const auto mib = [](size_t bytes) { return double(bytes) / double(1 << 20); };
  const VmmStats& vmm = load.host_vmm;
  std::fprintf(stderr,
               "flyx-cuda: unified Disk->Final materialize: %zu dense/embed/head/drafter (%.1f MiB in %.2f s), "
               "%zu expert layers (%.1f MiB in %.2f s), total=%.2f s (from %s: read=%.2f s, pack=%.2f s, "
               "copy=%.2f s, pool=%.2f s, host_wait=%.2f s [create=%llu/%.2fs map=%llu/%.2fs "
               "bg_acc=%llu(g=%llu)/%.2fs], fin=%.2f s, sync=%.2f s, host_pinned=%.1f MiB, "
               "host_pageable=%.1f MiB, ws_locked=%.1f MiB)\n",
               load.st.dense_objs.size(), mib(load.dense_bytes), load.dense_s, load.st.expert_layers.size(),
               mib(load.expert_bytes), load.expert_s, total_s, core_reads ? "the core's reads" : "the mapping",
               file.read_s, file.pack_s, file.copy_s, load.pool_s, load.host_wait_s,
               static_cast<unsigned long long>(vmm.create_calls), vmm.create_ms / 1000.0,
               static_cast<unsigned long long>(vmm.map_calls), vmm.map_ms / 1000.0,
               static_cast<unsigned long long>(vmm.access_calls), static_cast<unsigned long long>(vmm.access_granules),
               vmm.access_ms / 1000.0, load.tables_s, load.sync_s, mib(load.tbl.weight_pinned_host_bytes()),
               mib(load.tbl.weight_pageable_host_bytes()), mib(locked));
}

}  // namespace

void materialize_from_disk(flyx_bmodel* m, PagedWeightsState& st) {
  const Stopwatch total;
  if (!m || !m->skeleton || !m->paged)
    throw std::logic_error("paged bind_weights: materialize_from_disk without skeleton or paged runtime");
  PagedRuntime& rt = *m->paged;
  st.owner_model = m;
  CK(cudaGetDevice(&st.device));
  st.host_granule = vmm::granularity(/*host=*/true, st.device);
  st.copy_lanes = &rt.lanes();

  const WeightObjects found = find_weight_objects(rt.objects());
  if (m->skeleton->expert_layers.empty() && !found.experts.empty())
    rt.set_active_classes_mask(rt.active_classes_mask() & ~object_class_bit(ObjectClass::expert_group));
  std::vector<DenseItem> dense = list_dense_items(m, found);
  WeightLoad load(m, st, std::move(dense), list_expert_items(m, found, &st.profile));
  load.head_has_object = found.head >= 0;
  queue_reads(load);
  place_first_pack(load);
  back_objects(load);
  {
    PinnedOpener opener(
        pieces_in_packing_order(load), [device = rt.host_pool().device()] { CK(cudaSetDevice(device)); },
        [&load](const GranuleRange& piece) { load.tbl.apply_pinned_arena_access(piece, &load.opened_vmm); });
    pack_dense(load, opener);
    pack_experts(load, opener);
    alloc_expert_cache(m, st);
    opener.finish();
    load.host_vmm.add(load.opened_vmm);
    load.host_wait_s += opener.waited_s();
  }

  const Stopwatch sync;
  load.lanes.sync(FenceStream::kH2DCritical);
  load.loader.sync_staging();
  load.sync_s = sync.seconds();
  for (const auto& [tid, bytes] : load.on_device) {
    st.resident_populated[tid] = bytes;
    rt.mark_runtime_populated(tid, bytes);
  }
  const bool core_reads = load.loader.reads_file();
  const LoadTimes file = load.loader.times();
  load.loader.finish();
  pack_sign_heads(load);

  st.migrated = true;
  m->pinned_weight_bytes.store(load.tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
  if (m->release_draft_blocks) {
    m->release_draft_blocks();
    m->release_draft_blocks = nullptr;
  }
  m->skeleton.reset();
  const size_t locked = lock_pageable_weights(load);
  if (m->verbose) report(load, file, core_reads, locked, total.seconds());
}

void size_cpu_mailbox(flyx_bmodel* m) {
  // The first session quote precedes weight placement and worker startup. One expert
  // gives the same projection widths as a whole group, without reading the weights.
  int k = 0, n = 0;
  for (const auto& block : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&block);
    if (!moe || !moe->described_experts) continue;
    const auto layout = paged_group_layout(*moe->described_experts, 1);
    (void)cold_cpu_projection_fit(m, *moe, layout, nullptr, &k, &n);
    if (cache_split_asked(m)) (void)cache_split_fit(*moe, layout, nullptr, &k, &n);
  }
  m->cpu_execution->set_mailbox_shape(k, n);
}

}  // namespace flyx::cuda::paged
