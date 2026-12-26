// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include "backends/cuda/loader/loader.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/loader/weight_layout.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/paged/deferred_expert_pack.h"
#include "backends/cuda/runtime/cuda_alloc.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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
}  // namespace

void materialize_from_disk(flyx_bmodel* m, PagedWeightsState& st) {
  const auto mat_t0 = std::chrono::steady_clock::now();
  if (!m || !m->skeleton || !m->paged)
    throw std::logic_error("paged bind_weights: materialize_from_disk without skeleton or paged runtime");
  PagedRuntime& rt = *m->paged;
  ObjectTable& tbl = rt.objects();
  SkeletonData& sk = *m->skeleton;
  const flyx_model_desc& sd = sk.desc;
  const auto& wlayers = m->weight_layers;
  st.owner_model = m;
  CK(cudaGetDevice(&st.device));
  st.host_granule = vmm::granularity(/*host=*/true, st.device);
  // Every upload and tail save below goes through the runtime's lanes (kH2DCritical, kD2H): no copy stream of its own.
  TransferLanes& lanes = rt.lanes();
  st.copy_lanes = &lanes;

  // Collect manifest weight objects from ObjectTable.
  int embed_tid = -1, head_tid = -1;
  std::map<int, int> drafter_tids;
  std::map<int, int> dense_tids;
  std::map<int, std::vector<int>> expert_tids;
  for (int tid = 0; tid < int(tbl.size()); ++tid) {
    const auto& rec = tbl.get(tid);
    if (!rec.active) continue;
    if (rec.kind == ObjectClass::embed_weights) embed_tid = tid;
    else if (rec.kind == ObjectClass::head_weights) head_tid = tid;
    else if (rec.kind == ObjectClass::drafter_weights) {
      if (!drafter_tids.emplace(rec.part, tid).second)
        throw std::logic_error("paged bind_weights: two drafter_weights objects are part " + std::to_string(rec.part));
    } else if (rec.kind == ObjectClass::dense_weights && rec.owner_kind == 1) {
      dense_tids[rec.owner_index] = tid;
    } else if (rec.kind == ObjectClass::expert_group && rec.owner_kind == 1) {
      expert_tids[rec.owner_index].push_back(tid);
    }
  }
  for (auto& [p, vec] : expert_tids) {
    std::sort(vec.begin(), vec.end(), [&](int a, int b) {
      const auto& ra = tbl.get(a);
      const auto& rb = tbl.get(b);
      if (ra.expert_first != rb.expert_first) return ra.expert_first < rb.expert_first;
      return ra.part < rb.part;
    });
  }

  const bool pack_experts = !sk.expert_layers.empty() && !expert_tids.empty();
  if (!pack_experts && !expert_tids.empty()) {
    rt.set_active_classes_mask(rt.active_classes_mask() & ~object_class_bit(ObjectClass::expert_group));
  }

  // 1. Assemble all dense/embed/head/drafter objects (embed first for tied heads & drafters).
  struct PendingDense {
    int tid = -1;
    ObjectClass kind = ObjectClass::dense_weights;
    int layer_index = -1;
    std::vector<int> wls;
    std::vector<int> blocks;
    size_t slab_bytes = 0;
    bool is_pool = false;
    bool dual_copy = false;
    bool is_device = false;
    bool is_pageable = false;
    bool is_pinned = false;
    bool dflash2_codebooks = false;
    size_t open_pieces = 0;  // the pieces of page-locked memory opened before it may be written (AccessPipeline)
  };
  std::vector<PendingDense> dense_list;
  auto push_dense = [&](int tid, ObjectClass kind, int layer_index, std::span<const int> wls,
                        std::span<const int> raw_blocks, bool dflash2_codebooks = false) {
    if (tid < 0) return;
    PendingDense pd;
    pd.tid = tid;
    pd.kind = kind;
    pd.layer_index = layer_index;
    pd.dflash2_codebooks = dflash2_codebooks;
    pd.wls.assign(wls.begin(), wls.end());
    for (int bi : raw_blocks) {
      if (bi >= 0 && bi < sd.n_blocks && sk.block_is_paged[size_t(bi)]) pd.blocks.push_back(bi);
    }
    if (pd.blocks.empty()) return;
    const auto& rec = tbl.get(tid);
    pd.slab_bytes = rec.logical_bytes;
    const bool first_pack = pd.slab_bytes > 0 && rt.is_first_pack_candidate(tid);
    pd.is_pool = first_pack;
    pd.dual_copy = first_pack && !rec.release_host_on_move;
    pd.is_device = rt.is_session_resident_object(tid) || (first_pack && rec.release_host_on_move);
    pd.is_pageable = !pd.is_device && rec.is_host_pageable();
    pd.is_pinned = !pd.is_device && !rec.is_host_pageable();
    dense_list.push_back(std::move(pd));
  };
  if (embed_tid >= 0 && sk.embed_wl >= 0) {
    const int ew[1] = {sk.embed_wl};
    push_dense(embed_tid, ObjectClass::embed_weights, -1, ew, wlayers[size_t(sk.embed_wl)].blocks);
  }
  for (const auto& [p, tid] : dense_tids) {
    if (p < 0 || size_t(p) >= sk.phys_wls.size())
      throw std::out_of_range("paged bind_weights: dense_weights layer " + std::to_string(p) + " out of range");
    std::vector<int> blks;
    for (int wl : sk.phys_wls[size_t(p)])
      for (int bi : wlayers[size_t(wl)].blocks) blks.push_back(bi);
    push_dense(tid, ObjectClass::dense_weights, p, sk.phys_wls[size_t(p)], blks);
  }
  if (head_tid >= 0 && sk.head_wl >= 0) {
    const int hw[1] = {sk.head_wl};
    push_dense(head_tid, ObjectClass::head_weights, -1, hw, wlayers[size_t(sk.head_wl)].blocks);
  }
  if (!drafter_tids.empty()) {
    const auto part_blocks = drafter_part_blocks(m);
    if (drafter_tids.size() != part_blocks.size() || drafter_tids.begin()->first != 0 ||
        drafter_tids.rbegin()->first != int(part_blocks.size()) - 1) {
      throw std::logic_error("paged bind_weights: manifest drafter_weights parts disagree with drafter_part_blocks");
    }
    for (const auto& [part, tid] : drafter_tids) {
      const auto& spec = part_blocks[size_t(part)];
      push_dense(tid, ObjectClass::drafter_weights, -1, {}, spec.blocks, spec.dflash2_codebooks);
    }
  }

  // 2. Assemble all packable expert layers.
  struct PendingSkelExpert {
    int phys = -1;
    std::shared_ptr<const PagedExpertLayer> layer;
    const std::vector<int>* tids = nullptr;
    ExpertLayer el;
    std::vector<int> pinned_gis, pageable_gis, no_host_gis, pool_gis, dual_pool_gis;
    std::vector<uint8_t*> resident_dst;
    std::vector<ObjectTable::PinnedAccessRange> deferred_access;
    size_t open_pieces = 0;  // as PendingDense's
  };
  std::vector<PendingSkelExpert> exp_list;
  if (pack_experts) {
    exp_list.reserve(expert_tids.size());
    for (const auto& [p, tids] : expert_tids) {
      auto lit = sk.expert_layers.find(p);
      if (lit == sk.expert_layers.end() || !lit->second) continue;
      const bool drafter_layer = p == sk.drafter_expert_layer;
      if (p < 0 || (size_t(p) >= sk.phys_wls.size() && !drafter_layer))
        throw std::out_of_range("paged bind_weights: expert_group layer " + std::to_string(p) + " out of range");
      PendingSkelExpert pe;
      pe.phys = p;
      pe.layer = lit->second;
      pe.tids = &tids;
      pe.el.physical_layer = p;
      if (drafter_layer) {
        pe.el.moe_blocks.push_back(sk.drafter_expert_block);  // the MTP's MoE: in no weight layer
      } else {
        pe.el.weight_layers = sk.phys_wls[size_t(p)];
        for (int wl : sk.phys_wls[size_t(p)]) {
          for (int bi : wlayers[size_t(wl)].blocks) {
            if (sd.blocks[bi].kind == FLYX_BLOCK_MOE) pe.el.moe_blocks.push_back(bi);
          }
        }
      }
      if (pe.el.moe_blocks.empty())
        throw std::logic_error("paged bind_weights: no MoeBlock for skeleton layer " + std::to_string(p));
      const flyx_moe_block& mb0 = sd.blocks[pe.el.moe_blocks.front()].moe;
      pe.el.n_experts = mb0.n_experts;
      pe.el.top_k = mb0.top_k;
      pe.el.biased = pe.layer->biased;
      if (auto pit = sk.expert_priors.find(p); pit != sk.expert_priors.end() && int(pit->second.size()) == mb0.n_experts) {
        pe.el.prior_scores = pit->second;
        double sum = 0.0;
        for (double v : pe.el.prior_scores) sum += std::max(0.0, v);
        if (sum > 0.0) {
          for (double& v : pe.el.prior_scores) v = std::max(0.0, v) / sum;
        }
      }
      if (auto kit = sk.expert_weight_keys.find(p); kit != sk.expert_weight_keys.end()) {
        st.profile.weights_by_phys[p] = kit->second;
      }
      check_deferred_layer_packs(*pe.layer, "layer " + std::to_string(p));
      const int n_groups = int(tids.size());
      pe.el.groups.resize(size_t(n_groups));
      int covered = 0;
      int uniform_g = -1;
      bool uniform = true;
      for (int gi = 0; gi < n_groups; ++gi) {
        const int tid = tids[size_t(gi)];
        const auto& rec = tbl.get(tid);
        const int cnt = int(rec.expert_count);
        if (cnt <= 0) throw std::logic_error("paged bind_weights: non-positive expert_count in " + rec.name);
        if (uniform_g < 0) uniform_g = cnt;
        else if (cnt != uniform_g) uniform = false;
        covered += cnt;
      }
      if (covered != pe.el.n_experts) {
        throw std::logic_error("paged bind_weights: layer " + std::to_string(p) + " expert_group objects cover " +
                               std::to_string(covered) + " of " + std::to_string(pe.el.n_experts) + " experts");
      }
      pe.el.group_experts = uniform ? uniform_g : 0;
      if (uniform) pe.el.layout = paged_group_layout(*pe.layer, uniform_g);
      exp_list.push_back(std::move(pe));
    }
  }

  // 3. Queue ALL sequential file reads upfront BEFORE touching host VMM/slab memory.
  auto dflash2_has_split_codebooks = [&](int bi) -> bool {
    if (bi < 0 || bi >= sd.n_blocks || sd.blocks[bi].kind != FLYX_BLOCK_DFLASH2) return false;
    const auto& df = sd.blocks[bi].dflash2;
    return df.sel_rank > 0 && (df.sel_pred >= 0 || df.sel_succ >= 0);
  };
  WeightLoader L(m, sd);
  if (L.reads_file()) {
    for (const PendingDense& pd : dense_list) {
      for (int bi : pd.blocks) {
        if (pd.dflash2_codebooks) {
          queue_dflash2_codebooks_reads(L, sd, bi, /*to_host=*/!pd.is_device);
        } else {
          queue_block_dense_reads(L, sd, bi, /*to_host=*/!pd.is_device, dflash2_has_split_codebooks(bi));
        }
      }
    }
    for (const PendingSkelExpert& pe : exp_list) {
      const PagedExpertLayer& layer = *pe.layer;
      for (const PagedExpertProjection* pr : {&layer.gate_up, layer.separate ? &layer.up : nullptr, &layer.down}) {
        if (pr) L.expert_ahead(pr->weights, pr->experts, /*mapped=*/false);
      }
    }
  }

  // 4. Place first-pack pool objects, pin session-resident objects, and map ALL host slabs upfront (defer_pinned_access).
  double pool_s = 0.0, host_wait_s = 0.0, dense_s = 0.0, expert_s = 0.0, fin_s = 0.0, sync_s = 0.0;
  VmmStats host_vmm{};
  {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::pair<int, size_t>> first_pack;
    for (const PendingDense& pd : dense_list) {
      if (pd.is_pool && pd.slab_bytes > 0) first_pack.push_back({pd.tid, pd.slab_bytes});
    }
    for (const PendingSkelExpert& pe : exp_list) {
      for (int tid : *pe.tids) {
        if (rt.is_first_pack_candidate(tid)) first_pack.push_back({tid, tbl.get(tid).logical_bytes});
      }
    }
    if (!first_pack.empty()) {
      const uintptr_t arena_va0 = reinterpret_cast<uintptr_t>(tbl.stream_arena_ptr());
      rt.place_first_pack_in_pool(first_pack);
      if (arena_va0 != 0 && reinterpret_cast<uintptr_t>(tbl.stream_arena_ptr()) != arena_va0)
        m->opened_epoch.fetch_add(1, std::memory_order_relaxed);
    }
    rt.adopt_first_pack_candidates();
    pool_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  std::vector<ObjectTable::PinnedAccessRange> dense_deferred_access;
  {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::pair<int, size_t>> dense_pinned_batch, dense_pageable_batch;
    const size_t avail_pinned = available_pinned_room(m, rt);
    size_t total_dense_pinned = 0;
    for (PendingDense& pd : dense_list) {
      if (pd.slab_bytes == 0) continue;
      if (pd.is_device) {
        if (!pd.is_pool) rt.pin_resident_object(pd.tid, pd.slab_bytes);
      } else if (pd.is_pageable) {
        dense_pageable_batch.push_back({pd.tid, pd.slab_bytes});
      } else {
        const size_t aligned = vmm::round_up(pd.slab_bytes, size_t(256));
        if (vmm::round_up(total_dense_pinned + aligned, st.host_granule) > avail_pinned) {
          pd.is_pageable = true;
          pd.is_pinned = false;
          dense_pageable_batch.push_back({pd.tid, pd.slab_bytes});
        } else {
          dense_pinned_batch.push_back({pd.tid, pd.slab_bytes});
          total_dense_pinned += aligned;
        }
      }
    }
    if (total_dense_pinned > 0) check_pinned_room(m, rt, vmm::round_up(total_dense_pinned, st.host_granule));
    if (!dense_pinned_batch.empty())
      tbl.ensure_host_backing_batch(dense_pinned_batch, HostTier::pinned, &host_vmm, &dense_deferred_access);
    if (!dense_pageable_batch.empty()) tbl.ensure_host_backing_batch(dense_pageable_batch, HostTier::pageable);

    for (PendingSkelExpert& pe : exp_list) {
      const int n_groups = int(pe.el.groups.size());
      size_t layer_pinned = 0;
      for (int gi = 0; gi < n_groups; ++gi) {
        const int tid = (*pe.tids)[size_t(gi)];
        const auto& rec = tbl.get(tid);
        const int count = int(rec.expert_count);
        const auto lo = (pe.el.group_experts > 0 && count == pe.el.group_experts) ? pe.el.layout
                                                                                 : paged_group_layout(*pe.layer, count);
        if (lo.group_bytes > rec.logical_bytes) {
          throw std::out_of_range("paged bind_weights: " + rec.name + " packed bytes (" +
                                  std::to_string(lo.group_bytes) + ") exceed manifest logical_bytes (" +
                                  std::to_string(rec.logical_bytes) + ")");
        }
        const size_t slab_bytes = std::max(lo.group_bytes, rec.logical_bytes);
        auto& entry = pe.el.groups[size_t(gi)];
        entry.tid = tid;
        entry.part = rec.part;
        entry.first_expert = int(rec.expert_first);
        entry.count = count;
        entry.layout = lo;
        entry.packed_bytes = lo.group_bytes;
        entry.slab_bytes = slab_bytes;
        if (rt.is_first_pack_pool_object(tid) && rec.release_host_on_move) {
          if (!rec.is_pool_resident() || rec.resident_pool_bytes < slab_bytes || rec.has_host_backing())
            throw std::logic_error("paged bind_weights: first-pack group " + rec.name + " has no pool slot");
          entry.gpu_accessible = false;
          pe.pool_gis.push_back(gi);
        } else if (rt.is_session_resident_object(tid)) {
          entry.gpu_accessible = false;
          pe.no_host_gis.push_back(gi);
        } else if (rec.is_host_pageable()) {
          entry.gpu_accessible = false;
          pe.pageable_gis.push_back(gi);
        } else {
          entry.gpu_accessible = true;
          pe.pinned_gis.push_back(gi);
          if (rt.is_first_pack_pool_object(tid)) pe.dual_pool_gis.push_back(gi);
          layer_pinned += vmm::round_up(slab_bytes, size_t(256));
        }
      }
      if (layer_pinned > 0) check_pinned_room(m, rt, vmm::round_up(layer_pinned, st.host_granule));
      if (!pe.pinned_gis.empty()) {
        std::vector<std::pair<int, size_t>> batch;
        batch.reserve(pe.pinned_gis.size());
        for (int gi : pe.pinned_gis) batch.push_back({pe.el.groups[size_t(gi)].tid, pe.el.groups[size_t(gi)].slab_bytes});
        tbl.ensure_host_backing_batch(batch, HostTier::pinned, &host_vmm, &pe.deferred_access);
        for (int gi : pe.pinned_gis) {
          auto& entry = pe.el.groups[size_t(gi)];
          const auto& rec = tbl.get(entry.tid);
          entry.host_ptr = rec.host_ptr();
          entry.gpu_accessible = rec.is_host_gpu_accessible();
        }
      }
      if (!pe.pageable_gis.empty()) {
        std::vector<std::pair<int, size_t>> batch;
        batch.reserve(pe.pageable_gis.size());
        for (int gi : pe.pageable_gis)
          batch.push_back({pe.el.groups[size_t(gi)].tid, pe.el.groups[size_t(gi)].slab_bytes});
        tbl.ensure_host_backing_batch(batch, HostTier::pageable);
        for (int gi : pe.pageable_gis) {
          auto& entry = pe.el.groups[size_t(gi)];
          entry.host_ptr = tbl.get(entry.tid).host_ptr();
          entry.gpu_accessible = false;
        }
      }
      pe.resident_dst.assign(size_t(n_groups), nullptr);
      for (int gi : pe.pool_gis) {
        auto& entry = pe.el.groups[size_t(gi)];
        pe.resident_dst[size_t(gi)] = tbl.current_device_ptr(entry.tid, 0, entry.slab_bytes);
        entry.host_ptr = nullptr;
      }
      for (int gi : pe.no_host_gis) {
        auto& entry = pe.el.groups[size_t(gi)];
        rt.pin_resident_object(entry.tid, entry.slab_bytes);
        pe.resident_dst[size_t(gi)] = const_cast<uint8_t*>(rt.resident_device_ptr(entry.tid));
        entry.host_ptr = nullptr;
      }
    }
    host_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  // Opening page-locked memory to the CPU and the GPU (cuMemSetAccess) commits and locks its pages, about 3 GB/s on
  // WDDM.  A thread of its own does it, piece by piece in the order the weights are packed below, and the packing waits
  // for the pieces an object lies on alone.
  struct AccessPipeline {
    std::vector<ObjectTable::PinnedAccessRange> pieces;
    std::mutex mu;
    std::condition_variable cv;
    size_t open = 0;  // of `pieces`, the first so many
    bool stop = false;
    std::exception_ptr err;
    VmmStats vmm{};
    double waited_s = 0.0;
    std::thread worker;
    void wait_open(size_t n) {
      const auto t0 = std::chrono::steady_clock::now();
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return open >= n || err != nullptr; });
      if (err) std::rethrow_exception(err);
      waited_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    ~AccessPipeline() {
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
      }
      if (worker.joinable()) worker.join();
    }
  } access_pipe;
  {
    auto& pieces = access_pipe.pieces;
    const size_t gran = rt.host_pool().granule();
    const size_t piece_g = std::max<size_t>(1, (size_t(128) << 20) / gran);
    for (const auto& r : dense_deferred_access)
      for (size_t g = r.first_g; g < r.end_g; g += piece_g) pieces.push_back({g, std::min(r.end_g, g + piece_g)});
    for (PendingDense& pd : dense_list) {
      if (!pd.is_pinned || pd.slab_bytes == 0) continue;
      const HostSpan& span = tbl.get(pd.tid).host_span;
      const size_t first_g = span.offset / gran, end_g = (span.offset + span.bytes + gran - 1) / gran;
      for (size_t i = 0; i < pieces.size(); ++i)
        if (pieces[i].first_g < end_g && pieces[i].end_g > first_g) pd.open_pieces = i + 1;
    }
    for (PendingSkelExpert& pe : exp_list) {
      pieces.insert(pieces.end(), pe.deferred_access.begin(), pe.deferred_access.end());
      pe.open_pieces = pieces.size();
    }
    const int dev = rt.host_pool().device();
    access_pipe.worker = std::thread([&, dev] {
      try {
        CK(cudaSetDevice(dev));
        for (const auto& piece : access_pipe.pieces) {
          {
            std::lock_guard<std::mutex> lk(access_pipe.mu);
            if (access_pipe.stop) return;
          }
          tbl.apply_pinned_arena_access(piece, &access_pipe.vmm);
          {
            std::lock_guard<std::mutex> lk(access_pipe.mu);
            ++access_pipe.open;
          }
          access_pipe.cv.notify_all();
        }
      } catch (...) {
        {
          std::lock_guard<std::mutex> lk(access_pipe.mu);
          access_pipe.err = std::current_exception();
        }
        access_pipe.cv.notify_all();
      }
    });
  }

  // 5. Materialize dense/embed/head/drafter objects directly Disk -> Final Slab.
  std::vector<std::pair<int, size_t>> device_packed_tids;
  std::unordered_map<int, int> embed_block_by_weight;  // table weight index -> materialized FLYX_BLOCK_EMBED block
  std::unordered_map<int, int> tied_head_to_embed;     // tied FLYX_BLOCK_HEAD block -> backing FLYX_BLOCK_EMBED block
  std::unordered_map<int, bool> block_gpu_ok;          // block -> backing slab is GPU-accessible
  int embed_blocks_materialized = 0;
  const uint8_t* embed_slab_base = nullptr;
  size_t embed_slab_bytes = 0;
  bool embed_gpu_ok = false;
  bool dspark_gpu_ok = true;
  int tied_heads = 0;
  size_t dense_bytes_total = 0;
  {
    const auto d0 = std::chrono::steady_clock::now();
    for (const PendingDense& pd : dense_list) {
      access_pipe.wait_open(pd.open_pieces);
      uint8_t* const dst = pd.slab_bytes == 0
                               ? nullptr
                               : (pd.is_device ? tbl.current_device_base_ptr(pd.tid) : tbl.get(pd.tid).host_ptr());
      SlabSink sink{};
      sink.base = dst;
      sink.capacity = pd.slab_bytes;
      sink.cursor = 0;
      sink.device = pd.is_device;
      sink.measure_only = false;
      struct SinkGuard {
        flyx_bmodel* model;
        SlabSink* prev;
        SinkGuard(flyx_bmodel* mm, SlabSink* s) : model(mm), prev(mm->slab_sink) { mm->slab_sink = s; }
        ~SinkGuard() { model->slab_sink = prev; }
      } guard(m, &sink);
      L.clear_dense_cache();

      DenseObject obj;
      obj.tid = pd.tid;
      obj.kind = pd.kind;
      obj.layer_index = pd.layer_index;
      obj.weight_layers = pd.wls;
      obj.blocks = pd.blocks;
      obj.dflash2_codebooks = pd.dflash2_codebooks;
      const bool pd_gpu_ok = pd.is_device || tbl.get(pd.tid).is_host_gpu_accessible();

      for (int bi : pd.blocks) {
        if (pd.dflash2_codebooks) {
          bind_dflash2_codebooks(L, sd, bi, &std::get<DFlashBlock>(m->blocks[size_t(bi)]));
          if (dst && pd.slab_bytes > 0)
            collect_block_slab_fixups(m->blocks[size_t(bi)], dst, pd.slab_bytes, &obj.fixups);
          continue;
        }
        std::shared_ptr<const PagedExpertLayer> def;
        if (sd.blocks[bi].kind == FLYX_BLOCK_MOE) {
          // A layer's MoE, or the MTP's in its layer part, whose experts are an expert layer of their own.
          const int layer = bi == sk.drafter_expert_block ? sk.drafter_expert_layer : pd.layer_index;
          auto it = sk.expert_layers.find(layer);
          if (it != sk.expert_layers.end()) def = it->second;
        }
        const PleBlock* existing_ple =
            sd.blocks[bi].kind == FLYX_BLOCK_PLE ? std::get_if<PleBlock>(&m->blocks[size_t(bi)]) : nullptr;
        const EmbedBlock* tied_src = nullptr;
        int matched_embed_w = -1;
        int matched_embed_bi = -1;
        if (sd.blocks[bi].kind == FLYX_BLOCK_HEAD) {
          if (auto eit = embed_block_by_weight.find(sd.blocks[bi].head.w); eit != embed_block_by_weight.end()) {
            tied_src = std::get_if<EmbedBlock>(&m->blocks[size_t(eit->second)]);
            if (tied_src) {
              matched_embed_w = eit->first;
              matched_embed_bi = eit->second;
            }
          }
        }
        Block bound = bind_single_block(L, sd, bi, sk.sm, sk.dq, sk.hc_dq, sk.is_draft[size_t(bi)] != 0, def,
                                        tied_src, matched_embed_w, existing_ple, dflash2_has_split_codebooks(bi));
        m->blocks[size_t(bi)] = std::move(bound);
        block_gpu_ok[bi] = pd_gpu_ok;
        if (sd.blocks[bi].kind == FLYX_BLOCK_EMBED) {
          embed_block_by_weight.emplace(sd.blocks[bi].embed.table, bi);
          ++embed_blocks_materialized;
          if (pd.kind == ObjectClass::embed_weights) {
            embed_slab_base = dst;
            embed_slab_bytes = pd.slab_bytes;
            embed_gpu_ok = pd_gpu_ok;
          }
          if (st.embed_block < 0) st.embed_block = bi;
        }
        if (sd.blocks[bi].kind == FLYX_BLOCK_HEAD) {
          if (matched_embed_w >= 0 && embed_slab_base && st.embed_obj_idx >= 0) {
            tied_head_to_embed[bi] = matched_embed_bi;
            ++tied_heads;
            collect_block_slab_fixups(m->blocks[size_t(bi)], embed_slab_base, embed_slab_bytes,
                                      &st.dense_objs[size_t(st.embed_obj_idx)].fixups);
          }
        }
        if (sd.blocks[bi].kind == FLYX_BLOCK_DSPARK) {
          dspark_gpu_ok = pd_gpu_ok;
        }
        if (dst && pd.slab_bytes > 0) collect_block_slab_fixups(m->blocks[size_t(bi)], dst, pd.slab_bytes, &obj.fixups);
      }
      if (dst && sink.cursor < pd.slab_bytes) {
        const size_t slack = pd.slab_bytes - sink.cursor;
        if (pd.is_device) {
          (void)lanes.h2d([&](cudaStream_t s) { CK(cudaMemsetAsync(dst + sink.cursor, 0, slack, s)); });
        } else {
          std::memset(dst + sink.cursor, 0, slack);
        }
      }
      obj.packed_bytes = sink.cursor;
      obj.slab_bytes = pd.slab_bytes;
      if (dst && pd.kind == ObjectClass::dense_weights) note_cpu_mlp(m, obj, dst);
      dense_bytes_total += sink.cursor;
      if (pd.is_device) {
        device_packed_tids.push_back({pd.tid, pd.slab_bytes});
      } else if (pd.slab_bytes > 0) {
        tbl.add_host_valid_range(pd.tid, 0, pd.slab_bytes);
        if (pd.dual_copy && !pd.is_pageable && dst) {
          uint8_t* const gpu_dst = tbl.current_device_base_ptr(pd.tid);
          if (gpu_dst && tbl.get(pd.tid).is_host_gpu_accessible()) {
            (void)lanes.h2d(
                [&](cudaStream_t s) { CK(cudaMemcpyAsync(gpu_dst, dst, pd.slab_bytes, cudaMemcpyHostToDevice, s)); });
            device_packed_tids.push_back({pd.tid, pd.slab_bytes});
            rt.mark_dual_copy_host(pd.tid);
          }
        }
      }
      L.trim_read();

      const size_t idx = st.dense_objs.size();
      if (!pd.dflash2_codebooks) {
        for (int bi : obj.blocks) st.block_to_dense[bi] = idx;
      }
      if (pd.kind == ObjectClass::embed_weights) st.embed_obj_idx = int(idx);
      else if (pd.kind == ObjectClass::head_weights) st.head_obj_idx = int(idx);
      else if (pd.kind == ObjectClass::dense_weights) st.phys_to_dense[pd.layer_index] = idx;
      else if (pd.kind == ObjectClass::drafter_weights) st.drafter_obj_idx.push_back(int(idx));
      st.dense_objs.push_back(std::move(obj));
    }
    // Tied head with zero own bytes (manifest omitted head_weights): still bind the FLYX_BLOCK_HEAD block
    // referencing the materialized embed slab and attach its fixups onto the embed DenseObject.
    if (head_tid < 0 && sk.head_wl >= 0 && st.embed_obj_idx >= 0 && embed_slab_base) {
      for (int bi : wlayers[size_t(sk.head_wl)].blocks) {
        if (bi < 0 || bi >= sd.n_blocks || !sk.block_is_paged[size_t(bi)]) continue;
        if (sd.blocks[bi].kind != FLYX_BLOCK_HEAD) continue;
        const EmbedBlock* tied_src = nullptr;
        int matched_embed_w = -1;
        int matched_embed_bi = -1;
        if (auto eit = embed_block_by_weight.find(sd.blocks[bi].head.w); eit != embed_block_by_weight.end()) {
          tied_src = std::get_if<EmbedBlock>(&m->blocks[size_t(eit->second)]);
          if (tied_src) {
            matched_embed_w = eit->first;
            matched_embed_bi = eit->second;
          }
        }
        Block bound = bind_single_block(L, sd, bi, sk.sm, sk.dq, sk.hc_dq, sk.is_draft[size_t(bi)] != 0, nullptr,
                                        tied_src, matched_embed_w, nullptr);
        m->blocks[size_t(bi)] = std::move(bound);
        if (matched_embed_bi >= 0) tied_head_to_embed[bi] = matched_embed_bi;
        block_gpu_ok[bi] = embed_gpu_ok;
        ++tied_heads;
        collect_block_slab_fixups(m->blocks[size_t(bi)], embed_slab_base, embed_slab_bytes,
                                  &st.dense_objs[size_t(st.embed_obj_idx)].fixups);
      }
    }
    // Re-assign disjoint per-row tap offsets across materialized tap-consuming drafters (bind_single_block creates
    // fresh DFlashBlock/DSparkBlock structs with feats_offset=0).
    assign_feature_taps(m->blocks, m->hidden);
    st.head_read_by_context = st.head_obj_idx >= 0 && drafter_context_reads_head(m);
    if (st.embed_obj_idx >= 0) {
      st.embed_tied_heads = tied_heads;
      st.embed_drafters = embed_drafter_readers(m, st.embed_block);
      if (st.embed_tied_heads > 0 || st.embed_drafters.rounds || st.embed_drafters.context ||
          embed_blocks_materialized > 1)
        st.embed_kept = true;
    }
    dense_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count() - access_pipe.waited_s;
  }

  // 6. Materialize all expert layers directly Disk -> Final Slab (AVX2 direct-to-host / async-to-VRAM).
  size_t expert_bytes_total = 0;
  for (size_t li = 0; li < exp_list.size(); ++li) {
    PendingSkelExpert& pe = exp_list[li];
    access_pipe.wait_open(pe.open_pieces);
    const auto e0 = std::chrono::steady_clock::now();

    const PagedExpertLayer& layer = *pe.layer;
    const int n_groups = int(pe.el.groups.size());
    std::vector<DeferredGroupTarget> targets(static_cast<size_t>(n_groups));
    for (int gi = 0; gi < n_groups; ++gi) {
      const auto& entry = pe.el.groups[size_t(gi)];
      DeferredGroupTarget& t = targets[size_t(gi)];
      t.device = entry.host_ptr == nullptr;
      t.base = t.device ? pe.resident_dst[size_t(gi)] : entry.host_ptr;
      t.first_expert = entry.first_expert;
      t.count = entry.count;
      t.slab_bytes = entry.slab_bytes;
      t.offsets = group_offsets(entry.layout);
    }
    const std::string name = n_groups > 0 ? tbl.get(pe.el.groups.front().tid).name : std::string("experts");
    const DeferredLayerDestinations dest = deferred_layer_destinations(layer, targets, name);
    bool any_dev_gap = false;
    for (const DeferredGroupTarget& t : targets) {
      for (const ObjectRange& gap : object_gaps(deferred_group_planes(layer, t.count, t.offsets), t.slab_bytes)) {
        if (t.device) {
          (void)lanes.h2d([&](cudaStream_t s) { CK(cudaMemsetAsync(t.base + gap.offset, 0, gap.bytes, s)); });
          any_dev_gap = true;
        } else {
          std::memset(t.base + gap.offset, 0, gap.bytes);
        }
      }
    }
    if (any_dev_gap) lanes.sync(FenceStream::kH2DCritical);  // the loader's own copies land over the zeroed gaps
    L.expert_into(layer.gate_up.weights, dest.gate_up, /*first_scales=*/layer.stacked, /*sync_device=*/false);
    if (dest.separate) L.expert_into(layer.up.weights, dest.up, /*first_scales=*/false, /*sync_device=*/false);
    L.expert_into(layer.down.weights, dest.down, /*first_scales=*/false, /*sync_device=*/false);
    L.trim_read();
    for (int gi = 0; gi < n_groups; ++gi) {
      const auto& entry = pe.el.groups[size_t(gi)];
      if (targets[size_t(gi)].device) {
        device_packed_tids.push_back({entry.tid, entry.slab_bytes});
      } else {
        tbl.add_host_valid_range(entry.tid, 0, entry.slab_bytes);
      }
      expert_bytes_total += entry.packed_bytes;
    }
    if (!pe.dual_pool_gis.empty()) {
      // Async-H2D dual-copy hot experts from Host Pinned into their monotonic shared-pool slots while NVMe reads the
      // next layer; coalesce contiguous (host, device) runs to minimize WDDM DMA submissions.
      uint8_t* run_dst = nullptr;
      const uint8_t* run_src = nullptr;
      const uint8_t* run_alloc_base = nullptr;
      size_t run_bytes = 0;
      auto flush_run = [&]() {
        if (run_bytes > 0) {
          (void)lanes.h2d(
              [&](cudaStream_t s) { CK(cudaMemcpyAsync(run_dst, run_src, run_bytes, cudaMemcpyHostToDevice, s)); });
          run_bytes = 0;
        }
      };
      for (int gi : pe.dual_pool_gis) {
        const auto& entry = pe.el.groups[size_t(gi)];
        const auto& rec = tbl.get(entry.tid);
        uint8_t* const gpu_dst = tbl.current_device_ptr(entry.tid, 0, entry.slab_bytes);
        if (!gpu_dst || !entry.host_ptr || !entry.gpu_accessible) continue;
        const uint8_t* const abase = rec.host_alloc_base();
        if (run_bytes > 0 && run_dst + run_bytes == gpu_dst && run_src + run_bytes == entry.host_ptr &&
            run_alloc_base == abase) {
          run_bytes += entry.slab_bytes;
        } else {
          flush_run();
          run_dst = gpu_dst;
          run_src = entry.host_ptr;
          run_alloc_base = abase;
          run_bytes = entry.slab_bytes;
        }
        device_packed_tids.push_back({entry.tid, entry.slab_bytes});
        rt.mark_dual_copy_host(entry.tid);
      }
      flush_run();
    }
    const auto f0 = std::chrono::steady_clock::now();
    expert_s += std::chrono::duration<double>(f0 - e0).count();

    // Finalize ExpertLayer tables and wire MoeBlock paged pointers.
    uint32_t* shared_hist = nullptr;
    if (pe.el.n_experts > 0) {
      shared_hist = m->alloc<uint32_t>(2 * size_t(pe.el.n_experts));
      (void)lanes.h2d([&](cudaStream_t s) {
        CK(cudaMemsetAsync(shared_hist, 0, 2 * size_t(pe.el.n_experts) * sizeof(uint32_t), s));
      });
    }
    pe.el.route_histogram = shared_hist;
    CK(cuda_alloc_device(reinterpret_cast<void**>(&pe.el.dev_bases), size_t(n_groups) * sizeof(const uint8_t*)));
    CK(cuda_alloc_device(reinterpret_cast<void**>(&pe.el.dev_hosts), size_t(n_groups) * sizeof(const uint8_t*)));
    CK(cuda_alloc_device(reinterpret_cast<void**>(&pe.el.dev_resident), size_t(pe.el.n_experts) * sizeof(uint8_t)));
    CK(cuda_alloc_device(reinterpret_cast<void**>(&pe.el.dev_cpu_ok), size_t(pe.el.n_experts) * sizeof(uint8_t)));
    (void)lanes.h2d([&](cudaStream_t s) {
      CK(cudaMemsetAsync(pe.el.dev_cpu_ok, 0, size_t(pe.el.n_experts) * sizeof(uint8_t), s));
    });
    pe.el.last_hosts.assign(size_t(n_groups), nullptr);
    for (int gi = 0; gi < n_groups; ++gi) pe.el.last_hosts[size_t(gi)] = pe.el.groups[size_t(gi)].host_ptr;
    (void)lanes.h2d([&](cudaStream_t s) {
      CK(cudaMemcpyAsync(pe.el.dev_hosts, pe.el.last_hosts.data(), size_t(n_groups) * sizeof(const uint8_t*),
                         cudaMemcpyHostToDevice, s));
    });

    for (int bi : pe.el.moe_blocks) {
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(bi)]);
      moe.described_experts = pe.layer;
      moe.route_histogram = shared_hist;
      moe.route_slots = nullptr;
      moe.paged_group_bases_dev = pe.el.dev_bases;
      moe.paged_group_hosts_dev = pe.el.dev_hosts;
      moe.paged_resident_dev = pe.el.dev_resident;
      const auto& lo = pe.el.layout;
      moe.paged_gu = {lo.gu_data_off, lo.gu_scales_off, lo.gu_rs_off, lo.gu_data_stride, lo.gu_scales_stride};
      moe.paged_up = {lo.up_data_off, lo.up_scales_off, lo.up_rs_off, lo.up_data_stride, lo.up_scales_stride};
      moe.paged_dn = {lo.dn_data_off, lo.dn_scales_off, lo.dn_rs_off, lo.dn_data_stride, lo.dn_scales_stride};
      moe.paged_group_experts = pe.el.group_experts;
      moe.paged_has_rs = pe.el.layout.has_rs;
      moe.paged_gather_r1 = false;
      moe.paged_gather_multi = false;
      moe.paged_cpu_ok_dev = pe.el.dev_cpu_ok;
      moe.paged_hybrid_ready = false;
      moe.paged_groups.resize(size_t(n_groups));
    }
    st.phys_to_expert[pe.el.physical_layer] = st.expert_layers.size();
    if (pe.el.physical_layer == sk.drafter_expert_layer) st.drafter_expert_layer = sk.drafter_expert_layer;
    st.expert_layers.push_back(std::move(pe.el));
    fin_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - f0).count();
  }

  alloc_expert_cache(m, st);

  // 7. Single join & sync, build optional 1-bit draft head, lock pageable working set, and free skeleton metadata.
  access_pipe.wait_open(access_pipe.pieces.size());
  access_pipe.worker.join();
  host_vmm.add(access_pipe.vmm);
  host_wait_s += access_pipe.waited_s;
  const auto s0 = std::chrono::steady_clock::now();
  lanes.sync(FenceStream::kH2DCritical);
  L.sync_staging();
  sync_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
  for (const auto& [tid, slab_bytes] : device_packed_tids) {
    st.resident_populated[tid] = slab_bytes;
    rt.mark_runtime_populated(tid, slab_bytes);
  }
  const bool core_reads = L.reads_file();
  const LoadTimes lt = L.times();
  L.finish();

  auto head_weight_gpu_ok = [&](int hid) -> bool {
    if (auto tit = tied_head_to_embed.find(hid); tit != tied_head_to_embed.end()) {
      auto eit = block_gpu_ok.find(tit->second);
      return eit != block_gpu_ok.end() && eit->second;
    }
    auto hit = block_gpu_ok.find(hid);
    return hit != block_gpu_ok.end() && hit->second;
  };
  {
    // Place 1-bit SignHead draft copies into the designated paged drafter_weights object's reserved tail so prefill
    // can evict them with decode-only drafter weights instead of holding ~80 MiB of fixed VRAM.
    const auto part_blocks = drafter_part_blocks(m);
    const int sh_part = paged_sign_head_drafter_part(m, part_blocks);
    const PagedSignHeadPlan sh_plan = plan_paged_sign_heads(m);
    if (sh_part >= 0 && (!sh_plan.head_ids.empty() || sh_plan.dspark_markov)) {
      DenseObject* target_obj = nullptr;
      for (int idx : st.drafter_obj_idx) {
        if (tbl.get(st.dense_objs[size_t(idx)].tid).part == sh_part) {
          target_obj = &st.dense_objs[size_t(idx)];
          break;
        }
      }
      if (target_obj) {
        const auto& rec = tbl.get(target_obj->tid);
        const bool on_device = rt.is_resident_object(target_obj->tid);
        uint8_t* const base = on_device ? tbl.current_device_base_ptr(target_obj->tid) : rec.host_ptr();
        const size_t slab_bytes = rec.logical_bytes;
        const size_t orig_tail = target_obj->packed_bytes;
        const size_t needed_end = advance_paged_sign_head_tail(m, target_obj->packed_bytes, sh_plan);
        if (base && needed_end <= slab_bytes) {
          auto align256 = [](size_t v) -> size_t { return (v + 255) & ~size_t(255); };
          size_t cursor = target_obj->packed_bytes;
          for (int hid : sh_plan.head_ids) {
            if (!head_weight_gpu_ok(hid)) continue;
            auto& h = std::get<HeadBlock>(m->blocks[size_t(hid)]);
            const auto [b_bytes, s_bytes] = sign_head_plane_bytes(h.vocab, h.hidden);
            const size_t bits_off = align256(cursor);
            const size_t scales_off = align256(bits_off + b_bytes);
            if (build_sign_head_into(m, h.wb.data ? nullptr : h.w, h.wb.data ? &h.wb : nullptr, h.vocab, h.hidden,
                                     reinterpret_cast<uint32_t*>(base + bits_off),
                                     reinterpret_cast<bf16*>(base + scales_off), on_device, "paged draft head",
                                     h.wn.q ? &h.wn : nullptr)) {
              h.coarse.bits = reinterpret_cast<uint32_t*>(base + bits_off);
              h.coarse.scales = reinterpret_cast<bf16*>(base + scales_off);
              h.coarse_paged = true;
              HeadBlock* hp = &h;
              target_obj->fixups.push_back(
                  {bits_off, [hp](uint8_t* p) { hp->coarse.bits = reinterpret_cast<uint32_t*>(p); }});
              target_obj->fixups.push_back(
                  {scales_off, [hp](uint8_t* p) { hp->coarse.scales = reinterpret_cast<bf16*>(p); }});
              cursor = scales_off + s_bytes;
              target_obj->packed_bytes = cursor;
              dense_bytes_total += b_bytes + s_bytes;
            }
          }
          if (sh_plan.dspark_markov && dspark_gpu_ok && m->drafters.has(DrafterKind::kDSpark)) {
            auto& ds = std::get<DSparkBlock>(m->blocks[size_t(m->drafters.block_of(DrafterKind::kDSpark))]);
            const auto& h = std::get<HeadBlock>(m->blocks[size_t(ds.head)]);
            const BlockMat* packed =
                ds.markov_w2.packed() && ds.markov_w2.blk.size() == 1 ? &ds.markov_w2.blk[0] : nullptr;
            const auto [b_bytes, s_bytes] = sign_head_plane_bytes(h.vocab, ds.markov_rank);
            const size_t bits_off = align256(cursor);
            const size_t scales_off = align256(bits_off + b_bytes);
            if (h.coarse.bits &&
                build_sign_head_into(m, ds.markov_w2.w, packed, h.vocab, ds.markov_rank,
                                     reinterpret_cast<uint32_t*>(base + bits_off),
                                     reinterpret_cast<bf16*>(base + scales_off), on_device,
                                     "paged DSpark Markov head")) {
              ds.markov_coarse.bits = reinterpret_cast<uint32_t*>(base + bits_off);
              ds.markov_coarse.scales = reinterpret_cast<bf16*>(base + scales_off);
              ds.markov_coarse_paged = true;
              DSparkBlock* dp = &ds;
              target_obj->fixups.push_back(
                  {bits_off, [dp](uint8_t* p) { dp->markov_coarse.bits = reinterpret_cast<uint32_t*>(p); }});
              target_obj->fixups.push_back(
                  {scales_off, [dp](uint8_t* p) { dp->markov_coarse.scales = reinterpret_cast<bf16*>(p); }});
              cursor = scales_off + s_bytes;
              target_obj->packed_bytes = cursor;
              dense_bytes_total += b_bytes + s_bytes;
            }
          }
          if (on_device && rec.has_host_backing() && rec.host_ptr() && target_obj->packed_bytes > orig_tail) {
            (void)lanes.d2h([&](cudaStream_t s) {
              CK(cudaMemcpyAsync(rec.host_ptr() + orig_tail, base + orig_tail, target_obj->packed_bytes - orig_tail,
                                 cudaMemcpyDeviceToHost, s));
            });
            lanes.sync(FenceStream::kD2H);
          }
        }
      }
    }
    // Unified paged loads never allocate unpaged legacy optional head copies (h.draft / h.coarse):
    // 1-bit SignHead screening tables live inside the paged drafter_weights tail built above.
  }

  st.migrated = true;
  m->pinned_weight_bytes.store(tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
  if (m->release_draft_blocks) {
    m->release_draft_blocks();
    m->release_draft_blocks = nullptr;
  }
  m->skeleton.reset();

  const size_t pinned_total = tbl.weight_pinned_host_bytes();
  const size_t pageable_total = tbl.weight_pageable_host_bytes();
  WorkingSetFloorResult ws_floor{};
  size_t ws_locked_total = 0;
  if (pageable_total > 0) {
    const size_t rem_pinned_need =
        rt.plan_pinned_peak_bytes() > pinned_total ? (rt.plan_pinned_peak_bytes() - pinned_total) : 0;
    const size_t lock_budget = pageable_ws_lock_budget(pageable_total, sample_process_memory(), rem_pinned_need);
    if (lock_budget > 0) ws_locked_total = tbl.lock_pageable_working_set(lock_budget, &ws_floor);
    rt.transfer_engine().ensure_wc_ring();
    rt.transfer_engine().ensure_workers();
  }
  if (m->verbose) {
    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - mat_t0).count();
    std::fprintf(stderr,
                 "flyx-cuda: unified Disk->Final materialize: %zu dense/embed/head/drafter (%.1f MiB in %.2f s), "
                 "%zu expert layers (%.1f MiB in %.2f s), total=%.2f s (from %s: read=%.2f s, pack=%.2f s, "
                 "copy=%.2f s, pool=%.2f s, host_wait=%.2f s [create=%llu/%.2fs map=%llu/%.2fs "
                 "bg_acc=%llu(g=%llu)/%.2fs], fin=%.2f s, sync=%.2f s, host_pinned=%.1f MiB, "
                 "host_pageable=%.1f MiB, ws_locked=%.1f MiB)\n",
                 st.dense_objs.size(), double(dense_bytes_total) / double(1 << 20), dense_s, st.expert_layers.size(),
                 double(expert_bytes_total) / double(1 << 20), expert_s, total_s,
                 core_reads ? "the core's reads" : "the mapping", lt.read_s, lt.pack_s, lt.copy_s, pool_s, host_wait_s,
                 static_cast<unsigned long long>(host_vmm.create_calls), host_vmm.create_ms / 1000.0,
                 static_cast<unsigned long long>(host_vmm.map_calls), host_vmm.map_ms / 1000.0,
                 static_cast<unsigned long long>(host_vmm.access_calls),
                 static_cast<unsigned long long>(host_vmm.access_granules), host_vmm.access_ms / 1000.0, fin_s, sync_s,
                 double(pinned_total) / double(1 << 20), double(pageable_total) / double(1 << 20),
                 double(ws_locked_total) / double(1 << 20));
  }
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
  }
  m->cpu_execution->set_mailbox_shape(k, n);
}

void probe_packed_weight_bytes(flyx_bmodel* m, std::vector<flyx_res_object>* objects) {
  if (!m || !objects || objects->empty()) return;
  auto raise_bytes = [](flyx_res_object& fo, uint64_t packed) {
    if (packed > fo.bytes) fo.bytes = packed;
    if (fo.bytes > fo.max_bytes) fo.max_bytes = fo.bytes;
  };
  auto set_exact_bytes = [](flyx_res_object& fo, uint64_t packed) {
    if (packed == 0) return;
    fo.bytes = packed;
    fo.max_bytes = packed;
  };
  if (m->paged_weights && m->paged_weights->migrated) {
    const PagedWeightsState& st = *m->paged_weights;
    // Report slab_bytes (falling back to packed_bytes for synthetic fixtures) rather than packed_bytes:
    // WeightLoader::round_weight over-bounds measure_only to float32 while materialization may pack bf16
    // (packed_bytes < slab_bytes), and a drafter part with a skipped SignHead also has packed_bytes < slab_bytes;
    // keeping slab_bytes preserves pre/post-migration byte identity for settle_weights and pool slots.
    auto dense_slab_bytes = [](const DenseObject& obj) -> uint64_t {
      return obj.slab_bytes ? obj.slab_bytes : obj.packed_bytes;
    };
    for (flyx_res_object& fo : *objects) {
      const auto kind = static_cast<ObjectClass>(fo.kind);
      if (kind == ObjectClass::embed_weights && st.embed_obj_idx >= 0) {
        set_exact_bytes(fo, dense_slab_bytes(st.dense_objs[size_t(st.embed_obj_idx)]));
      } else if (kind == ObjectClass::head_weights && st.head_obj_idx >= 0) {
        set_exact_bytes(fo, dense_slab_bytes(st.dense_objs[size_t(st.head_obj_idx)]));
      } else if (kind == ObjectClass::dense_weights && fo.owner_kind == 1) {
        if (auto it = st.phys_to_dense.find(fo.owner_index); it != st.phys_to_dense.end()) {
          set_exact_bytes(fo, dense_slab_bytes(st.dense_objs[it->second]));
        }
      } else if (kind == ObjectClass::drafter_weights) {
        for (int idx : st.drafter_obj_idx) {
          const DenseObject& obj = st.dense_objs[size_t(idx)];
          if (m->paged->objects().get(obj.tid).part == fo.part) {
            set_exact_bytes(fo, dense_slab_bytes(obj));
            break;
          }
        }
      } else if (kind == ObjectClass::expert_group && fo.owner_kind == 1) {
        if (auto it = st.phys_to_expert.find(fo.owner_index); it != st.phys_to_expert.end()) {
          const auto& el = st.expert_layers[it->second];
          for (const auto& g : el.groups) {
            if (g.first_expert == int(fo.expert_first) && g.count == int(fo.expert_count)) {
              raise_bytes(fo, g.packed_bytes);
              break;
            }
          }
        }
      }
    }
    return;
  }

  if (m->skeleton) {
    const SkeletonData& sk = *m->skeleton;
    const flyx_model_desc& sd = sk.desc;
    WeightLoader L(m, sd);
    std::unordered_map<int, const EmbedBlock*> tied_embeds;
    if (sk.embed_wl >= 0) {
      for (int bi : m->weight_layers[size_t(sk.embed_wl)].blocks) {
        if (sd.blocks[bi].kind == FLYX_BLOCK_EMBED) {
          if (const auto* eb = std::get_if<EmbedBlock>(&m->blocks[size_t(bi)]))
            tied_embeds.emplace(sd.blocks[bi].embed.table, eb);
        }
      }
    }
    auto measure_blocks = [&](std::span<const int> blocks, bool check_tied_embed,
                              bool dflash2_codebooks = false) -> uint64_t {
      SlabSink sink{};
      sink.measure_only = true;
      struct SinkGuard {
        flyx_bmodel* model;
        SlabSink* prev;
        SinkGuard(flyx_bmodel* mm, SlabSink* s) : model(mm), prev(mm->slab_sink) { mm->slab_sink = s; }
        ~SinkGuard() { model->slab_sink = prev; }
      } guard(m, &sink);
      L.clear_dense_cache();
      for (int bi : blocks) {
        if (bi < 0 || bi >= sd.n_blocks || !sk.block_is_paged[size_t(bi)]) continue;
        if (dflash2_codebooks) {
          bind_dflash2_codebooks(L, sd, bi, nullptr);
          continue;
        }
        std::shared_ptr<const PagedExpertLayer> def;
        if (sd.blocks[bi].kind == FLYX_BLOCK_MOE) {
          if (const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(bi)])) def = moe->described_experts;
        }
        const PleBlock* existing_ple =
            sd.blocks[bi].kind == FLYX_BLOCK_PLE ? std::get_if<PleBlock>(&m->blocks[size_t(bi)]) : nullptr;
        const EmbedBlock* tied_src = nullptr;
        int matched_embed_w = -1;
        if (check_tied_embed && sd.blocks[bi].kind == FLYX_BLOCK_HEAD) {
          if (auto eit = tied_embeds.find(sd.blocks[bi].head.w); eit != tied_embeds.end()) {
            tied_src = eit->second;
            matched_embed_w = eit->first;
          }
        }
        const bool skip_sel = sd.blocks[bi].kind == FLYX_BLOCK_DFLASH2 && sd.blocks[bi].dflash2.sel_rank > 0 &&
                              (sd.blocks[bi].dflash2.sel_pred >= 0 || sd.blocks[bi].dflash2.sel_succ >= 0);
        (void)bind_single_block(L, sd, bi, sk.sm, sk.dq, sk.hc_dq, sk.is_draft[size_t(bi)] != 0, def, tied_src,
                                matched_embed_w, existing_ple, skip_sel);
      }
      return sink.cursor;
    };
    std::vector<DrafterPartSpec> drafter_parts;
    int sh_part = -1;
    PagedSignHeadPlan sh_plan;
    // measure_blocks reports exact paged slab bytes excluding AdapterCarve (carved in m->arena) and natively packed
    // layouts; set_exact_bytes leaves fo.bytes untouched if measure_blocks returns 0 (e.g. a tied normless head with
    // only an adapter).
    for (flyx_res_object& fo : *objects) {
      const auto kind = static_cast<ObjectClass>(fo.kind);
      if (kind == ObjectClass::embed_weights && sk.embed_wl >= 0) {
        set_exact_bytes(fo, measure_blocks(m->weight_layers[size_t(sk.embed_wl)].blocks, false));
      } else if (kind == ObjectClass::head_weights && sk.head_wl >= 0) {
        set_exact_bytes(fo, measure_blocks(m->weight_layers[size_t(sk.head_wl)].blocks, true));
      } else if (kind == ObjectClass::dense_weights && fo.owner_kind == 1 && fo.owner_index >= 0 &&
                 size_t(fo.owner_index) < sk.phys_wls.size()) {
        std::vector<int> blks;
        for (int wl : sk.phys_wls[size_t(fo.owner_index)])
          for (int bi : m->weight_layers[size_t(wl)].blocks) blks.push_back(bi);
        set_exact_bytes(fo, measure_blocks(blks, false));
      } else if (kind == ObjectClass::drafter_weights) {
        if (drafter_parts.empty()) {
          drafter_parts = drafter_part_blocks(m);
          sh_part = paged_sign_head_drafter_part(m, drafter_parts);
          if (sh_part >= 0) sh_plan = plan_paged_sign_heads(m);
        }
        if (fo.part >= 0 && size_t(fo.part) < drafter_parts.size()) {
          const auto& part = drafter_parts[size_t(fo.part)];
          uint64_t bytes = measure_blocks(part.blocks, false, part.dflash2_codebooks);
          if (fo.part == sh_part && (!sh_plan.head_ids.empty() || sh_plan.dspark_markov)) {
            bytes = advance_paged_sign_head_tail(m, size_t(bytes), sh_plan);
          }
          set_exact_bytes(fo, bytes);
        }
      } else if (kind == ObjectClass::expert_group && fo.owner_kind == 1 && fo.owner_index >= 0 &&
                 fo.expert_count > 0) {
        if (auto it = sk.expert_layers.find(fo.owner_index); it != sk.expert_layers.end()) {
          raise_bytes(fo, paged_group_layout(*it->second, int(fo.expert_count)).group_bytes);
        }
      }
    }
    return;
  }

}

}  // namespace flyx::cuda::paged
