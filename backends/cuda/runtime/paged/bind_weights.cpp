// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/bind_weights.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/offload/layer_ring.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace flyx::cuda::paged {

namespace {

constexpr uint32_t kWeightClassesMask = object_class_bit(ObjectClass::dense_weights) |
                                        object_class_bit(ObjectClass::expert_group) |
                                        object_class_bit(ObjectClass::embed_weights) |
                                        object_class_bit(ObjectClass::head_weights);

bool is_weight_class(ObjectClass c) {
  return (kWeightClassesMask & object_class_bit(c)) != 0;
}

// Minimum pinned RAM headroom preserved for session allocations when deciding whether a Priority-1
// (decode-resident) weight object takes pinned VMM vs pageable host overflow on tight-RAM Windows WDDM.
constexpr size_t kPinnedOverflowReserve = size_t(1024) << 20;  // 1 GiB

struct HostSlab {
  uintptr_t vmm_va = 0;
  uint64_t vmm_handle = 0;
  size_t vmm_bytes = 0;
  uint8_t* pageable_ptr = nullptr;
  size_t logical_bytes = 0;
  bool gpu_accessible = false;
  flyx_bmodel* owner = nullptr;

  HostSlab() = default;
  HostSlab(const HostSlab&) = delete;
  HostSlab& operator=(const HostSlab&) = delete;
  HostSlab(HostSlab&& o) noexcept
      : vmm_va(std::exchange(o.vmm_va, 0)),
        vmm_handle(std::exchange(o.vmm_handle, 0)),
        vmm_bytes(std::exchange(o.vmm_bytes, 0)),
        pageable_ptr(std::exchange(o.pageable_ptr, nullptr)),
        logical_bytes(std::exchange(o.logical_bytes, 0)),
        gpu_accessible(std::exchange(o.gpu_accessible, false)),
        owner(std::exchange(o.owner, nullptr)) {}
  HostSlab& operator=(HostSlab&& o) noexcept {
    if (this != &o) {
      release();
      vmm_va = std::exchange(o.vmm_va, 0);
      vmm_handle = std::exchange(o.vmm_handle, 0);
      vmm_bytes = std::exchange(o.vmm_bytes, 0);
      pageable_ptr = std::exchange(o.pageable_ptr, nullptr);
      logical_bytes = std::exchange(o.logical_bytes, 0);
      gpu_accessible = std::exchange(o.gpu_accessible, false);
      owner = std::exchange(o.owner, nullptr);
    }
    return *this;
  }
  ~HostSlab() { release(); }

  uint8_t* ptr() const { return vmm_va ? reinterpret_cast<uint8_t*>(vmm_va) : pageable_ptr; }

  void allocate(flyx_bmodel* m, size_t bytes, bool require_pinned, int device, size_t gran) {
    release();
    if (!bytes) return;
    owner = m;
    logical_bytes = bytes;
    const size_t rounded = vmm::round_up(bytes, gran);

    bool use_pinned = require_pinned;
    if (!use_pinned) {
      const uint64_t budget = query_pinned_budget(m->opt);
      const uint64_t used = m->pinned_bytes.load(std::memory_order_relaxed);
      use_pinned = (used + rounded + kPinnedOverflowReserve <= budget) && ensure_commit_headroom(rounded);
    }

    if (use_pinned) {
      try {
        const auto& api = vmm::driver();
        vmm_va = vmm::reserve(rounded);
        vmm_handle = vmm::create(rounded, /*host=*/true, device);
        vmm::check(api.map(vmm_va, rounded, 0, vmm_handle, 0), "mapping paged weight host slab");
        vmm::access(vmm_va, rounded, device, /*cpu=*/true);
        vmm_bytes = rounded;
        gpu_accessible = true;
        m->pinned_bytes.fetch_add(rounded, std::memory_order_relaxed);
        m->host_bytes = size_add(m->host_bytes, rounded);
        return;
      } catch (const OutOfHostMemory&) {
        if (vmm_handle) {
          vmm::driver().unmap(vmm_va, rounded);
          vmm::driver().release(vmm_handle);
          vmm_handle = 0;
        }
        if (vmm_va) {
          vmm::driver().free_va(vmm_va, rounded);
          vmm_va = 0;
        }
        if (require_pinned) throw;
      }
    }

    // Pageable aligned host overflow for decode-resident objects when WDDM pinned quota is full.
    const size_t aligned_bytes = (bytes + 255) & ~size_t(255);
#ifdef _WIN32
    pageable_ptr = static_cast<uint8_t*>(_aligned_malloc(aligned_bytes, 256));
#else
    pageable_ptr = static_cast<uint8_t*>(std::aligned_alloc(256, aligned_bytes));
#endif
    if (!pageable_ptr) throw OutOfHostMemory("pageable host slab for paged weights");
    gpu_accessible = false;
    m->host_bytes = size_add(m->host_bytes, aligned_bytes);
  }

  void release() noexcept {
    if (vmm_va) {
      const auto& api = vmm::driver();
      if (vmm_handle) {
        (void)api.unmap(vmm_va, vmm_bytes);
        (void)api.release(vmm_handle);
        vmm_handle = 0;
      }
      (void)api.free_va(vmm_va, vmm_bytes);
      vmm_va = 0;
      if (owner) {
        const size_t prev = owner->pinned_bytes.load(std::memory_order_relaxed);
        owner->pinned_bytes.store(prev >= vmm_bytes ? prev - vmm_bytes : 0, std::memory_order_relaxed);
        owner->host_bytes = owner->host_bytes >= vmm_bytes ? owner->host_bytes - vmm_bytes : 0;
      }
      vmm_bytes = 0;
    }
    if (pageable_ptr) {
#ifdef _WIN32
      _aligned_free(pageable_ptr);
#else
      std::free(pageable_ptr);
#endif
      pageable_ptr = nullptr;
      if (owner) {
        const size_t aligned_bytes = (logical_bytes + 255) & ~size_t(255);
        owner->host_bytes = owner->host_bytes >= aligned_bytes ? owner->host_bytes - aligned_bytes : 0;
      }
    }
    logical_bytes = 0;
    gpu_accessible = false;
    owner = nullptr;
  }
};

struct DenseObject {
  int tid = -1;
  ObjectClass kind = ObjectClass::dense_weights;
  int layer_index = -1;   // physical layer index for dense_weights (-1 for embed/head)
  int weight_layer = -1;  // index in LayerRing::weight_layers()
  std::vector<int> blocks;
  std::vector<LayerRing::PagedFixup> fixups;
  HostSlab host;
  size_t packed_bytes = 0;
  uint8_t* last_bound_base = nullptr;
  bool currently_resident = false;
};

struct ExpertGroupEntry {
  int tid = -1;
  int part = 0;
  int first_expert = 0;
  int count = 0;
  HostSlab host;
  size_t packed_bytes = 0;
};

struct ExpertLayer {
  int physical_layer = -1;
  int weight_layer = -1;
  int moe_block = -1;
  int n_experts = 0;
  int group_experts = 0;
  ExpertAddressSpace::PagedGroupLayout layout;
  std::vector<ExpertGroupEntry> groups;
  const uint8_t** dev_bases = nullptr;   // device [n_groups]
  const uint8_t** dev_hosts = nullptr;   // device [n_groups]
  uint8_t* dev_resident = nullptr;       // device [n_experts]
  std::vector<const uint8_t*> last_bases;
  std::vector<uint8_t> last_resident;
  int resident_experts = 0;

  ExpertLayer() = default;
  ExpertLayer(const ExpertLayer&) = delete;
  ExpertLayer& operator=(const ExpertLayer&) = delete;
  ExpertLayer(ExpertLayer&& o) noexcept
      : physical_layer(o.physical_layer),
        weight_layer(o.weight_layer),
        moe_block(o.moe_block),
        n_experts(o.n_experts),
        group_experts(o.group_experts),
        layout(std::move(o.layout)),
        groups(std::move(o.groups)),
        dev_bases(std::exchange(o.dev_bases, nullptr)),
        dev_hosts(std::exchange(o.dev_hosts, nullptr)),
        dev_resident(std::exchange(o.dev_resident, nullptr)),
        last_bases(std::move(o.last_bases)),
        last_resident(std::move(o.last_resident)),
        resident_experts(o.resident_experts) {}
  ~ExpertLayer() {
    if (dev_bases) cudaFree(dev_bases);
    if (dev_hosts) cudaFree(dev_hosts);
    if (dev_resident) cudaFree(dev_resident);
  }
};

void bind_expert_mat(ExpertMat& mat, uint8_t* base, size_t data_off, size_t scales_off, size_t rs_off, bool has_rs) {
  if (mat.w) mat.w = reinterpret_cast<bf16*>(base + data_off);
  if (mat.q) mat.q = base + data_off;
  if (mat.blk.data) mat.blk.data = base + data_off;
  if (mat.s) mat.s = base + scales_off;
  if (mat.blk.scales) mat.blk.scales = reinterpret_cast<const uint16_t*>(base + scales_off);
  if (has_rs && mat.rs) mat.rs = reinterpret_cast<float*>(base + rs_off);
}

// Helper for checking whether an object is pinned resident in PagedRuntime.
// Replaced by rt.is_resident_object(tid) once pmzzs/paged-runtime-fixes is merged.
bool is_object_resident(const PagedRuntime& rt, int tid) {
  (void)rt;
  (void)tid;
  return false;
}

void copy_resident_object(PagedRuntime& rt, int tid, const uint8_t* host_src, size_t bytes, cudaStream_t stream) {
  const auto& rec = rt.objects().get(tid);
  if (bytes > rec.mapped_bytes)
    throw std::out_of_range("paged bind_weights: resident object " + rec.name + " mapped bytes < host bytes");
  CK(cudaMemcpyAsync(rec.device_ptr(), host_src, bytes, cudaMemcpyHostToDevice, stream));
}

}  // namespace

struct PagedWeightsState {
  bool migrated = false;
  int device = 0;
  size_t host_granule = 0;
  size_t n_weight_layers = 0;
  cudaStream_t copy_stream = nullptr;
  std::vector<DenseObject> dense_objs;
  std::vector<ExpertLayer> expert_layers;
  std::unordered_map<int, size_t> block_to_dense;  // block index -> dense_objs index
  std::unordered_set<int> resident_populated;      // table ids whose VRAM contents are already copied

  ~PagedWeightsState() {
    if (copy_stream) cudaStreamDestroy(copy_stream);
  }
};

void PagedWeightsDeleter::operator()(PagedWeightsState* p) const noexcept { delete p; }

namespace {

void migrate_weights(flyx_bmodel* m, PagedWeightsState& st) {
  PagedRuntime& rt = *m->paged;
  ObjectTable& tbl = rt.objects();
  auto* ring = m->offload->layers();
  const auto& wlayers = ring->weight_layers();
  st.n_weight_layers = wlayers.size();

  CK(cudaGetDevice(&st.device));
  st.host_granule = vmm::granularity(/*host=*/true, st.device);
  CK(create_stream_flags(&st.copy_stream, cudaStreamNonBlocking));

  // Release the legacy fixed expert prefill staging ring first (~1 GiB VRAM).
  if (m->offload->maps_experts()) {
    m->offload->mapped_experts().release_prefill_ring(m);
  }

  // Classify weight_layers() entries: embed, head, and physical dense layers 0..P-1.
  int embed_wl = -1, head_wl = -1;
  std::vector<int> dense_wl;
  for (int i = 0; i < int(wlayers.size()); ++i) {
    if (wlayers[size_t(i)].kind == FLYX_WEIGHT_EMBED) embed_wl = i;
    else if (wlayers[size_t(i)].kind == FLYX_WEIGHT_HEAD) head_wl = i;
    else if (wlayers[size_t(i)].kind == FLYX_WEIGHT_DENSE_LAYER) dense_wl.push_back(i);
  }

  // Collect manifest weight objects from ObjectTable.
  int embed_tid = -1, head_tid = -1;
  std::map<int, int> dense_tids;                     // physical layer -> tid
  std::map<int, std::vector<std::pair<int, int>>> expert_tids;  // physical layer -> [(part, tid)]
  for (int tid = 0; tid < int(tbl.size()); ++tid) {
    const auto& rec = tbl.get(tid);
    if (!rec.active) continue;
    if (rec.kind == ObjectClass::embed_weights) embed_tid = tid;
    else if (rec.kind == ObjectClass::head_weights) head_tid = tid;
    else if (rec.kind == ObjectClass::dense_weights && rec.owner_kind == 1) dense_tids[rec.owner_index] = tid;
    else if (rec.kind == ObjectClass::expert_group && rec.owner_kind == 1)
      expert_tids[rec.owner_index].emplace_back(rec.part, tid);
  }
  for (auto& [p, vec] : expert_tids) std::sort(vec.begin(), vec.end());

  // Helper to migrate one dense/embed/head object from LayerRing into a HostSlab and immediately free its Band(s).
  auto migrate_dense_obj = [&](int tid, ObjectClass kind, int phys_layer, int wl_idx, bool require_pinned) {
    if (tid < 0 || wl_idx < 0) return;
    const auto& blocks = wlayers[size_t(wl_idx)].blocks;
    if (blocks.empty()) return;
    const auto& rec = tbl.get(tid);

    auto probe = ring->extract_blocks_for_paged(m, blocks, nullptr, 0, st.copy_stream);
    if (probe.total_bytes > rec.logical_bytes) {
      throw std::out_of_range("paged bind_weights: " + rec.name + " packed bytes (" +
                              std::to_string(probe.total_bytes) + ") exceed manifest logical_bytes (" +
                              std::to_string(rec.logical_bytes) + ")");
    }
    const size_t slab_bytes = std::max(probe.total_bytes, rec.logical_bytes);

    DenseObject obj;
    obj.tid = tid;
    obj.kind = kind;
    obj.layer_index = phys_layer;
    obj.weight_layer = wl_idx;
    obj.blocks = blocks;
    obj.packed_bytes = probe.total_bytes;
    obj.host.allocate(m, slab_bytes, require_pinned || probe.host_read, st.device, st.host_granule);
    if (slab_bytes > probe.total_bytes) {
      // Zero-pad slack between packed weights and manifest logical_bytes so whole-object copies are deterministic.
      if (obj.host.gpu_accessible)
        CK(cudaMemsetAsync(obj.host.ptr() + probe.total_bytes, 0, slab_bytes - probe.total_bytes, st.copy_stream));
      else
        std::memset(obj.host.ptr() + probe.total_bytes, 0, slab_bytes - probe.total_bytes);
    }
    auto copied = ring->extract_blocks_for_paged(m, blocks, obj.host.ptr(), slab_bytes, st.copy_stream);
    CK(cudaStreamSynchronize(st.copy_stream));
    obj.fixups = std::move(copied.fixups);

    tbl.bind_external_host(tid, obj.host.ptr(), /*has_copy=*/true, slab_bytes);
    ring->release_paged_blocks(m, blocks);

    const size_t idx = st.dense_objs.size();
    for (int blk : blocks) st.block_to_dense[blk] = idx;
    st.dense_objs.push_back(std::move(obj));
  };

  // Priority 0 first: embed (always host_read on Inkling-2-Mini).
  migrate_dense_obj(embed_tid, ObjectClass::embed_weights, -1, embed_wl, /*require_pinned=*/true);

  // Migrate dense layers 0..P-1 and head one object at a time (freeing each old Band before allocating the next).
  for (const auto& [p, tid] : dense_tids) {
    if (p < 0 || size_t(p) >= dense_wl.size())
      throw std::out_of_range("paged bind_weights: dense_weights layer " + std::to_string(p) + " out of range");
    const int wl = dense_wl[size_t(p)];
    const bool init_resident =
        size_t(wl) < m->opt.layer_residency.size() ? (m->opt.layer_residency[size_t(wl)].dense_on_device != 0) : true;
    migrate_dense_obj(tid, ObjectClass::dense_weights, p, wl, /*require_pinned=*/!init_resident);
  }
  {
    const bool head_resident =
        head_wl >= 0 && size_t(head_wl) < m->opt.layer_residency.size()
            ? (m->opt.layer_residency[size_t(head_wl)].dense_on_device != 0)
            : true;
    migrate_dense_obj(head_tid, ObjectClass::head_weights, -1, head_wl, /*require_pinned=*/!head_resident);
  }

  // Migrate expert_group objects layer-by-layer from ExpertAddressSpace, freeing each layer's old WeightPages
  // immediately after copying its 16 groups so peak extra host/VRAM usage is at most one layer.
  if (m->offload->maps_experts() && !expert_tids.empty()) {
    auto& mapped_exp = m->offload->mapped_experts();
    for (const auto& [p, parts] : expert_tids) {
      if (p < 0 || size_t(p) >= dense_wl.size())
        throw std::out_of_range("paged bind_weights: expert_group layer " + std::to_string(p) + " out of range");
      const int wl = dense_wl[size_t(p)];
      int moe_blk = -1;
      for (int blk : wlayers[size_t(wl)].blocks) {
        if (std::holds_alternative<MoeBlock>(m->blocks[size_t(blk)])) {
          moe_blk = blk;
          break;
        }
      }
      if (moe_blk < 0)
        throw std::logic_error("paged bind_weights: no MoeBlock found for layer " + std::to_string(p));
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(moe_blk)]);
      if (!moe.mapped)
        throw std::logic_error("paged bind_weights: MoeBlock for layer " + std::to_string(p) + " is not mapped");

      const int n_groups = int(parts.size());
      const int E = moe.n_experts;
      const int G = (E + n_groups - 1) / n_groups;
      const int init_res =
          size_t(wl) < m->opt.layer_residency.size() ? m->opt.layer_residency[size_t(wl)].resident_experts : 0;

      ExpertLayer el;
      el.physical_layer = p;
      el.weight_layer = wl;
      el.moe_block = moe_blk;
      el.n_experts = E;
      el.group_experts = G;
      el.layout = mapped_exp.describe_paged_group(*moe.mapped, G);
      el.groups.resize(size_t(n_groups));

      // Allocate cold groups first (Priority 0: MUST be GPU-mapped pinned VMM for decode host_read/gather),
      // then initially-resident groups (Priority 1: pinned VMM if budget allows, else pageable overflow).
      for (int pass = 0; pass < 2; ++pass) {
        for (int gi = 0; gi < n_groups; ++gi) {
          const int part = parts[size_t(gi)].first;
          const int tid = parts[size_t(gi)].second;
          const int first_exp = part * G;
          const int count = std::min(G, E - first_exp);
          const bool is_cold_init = (first_exp >= init_res);
          if ((pass == 0) != is_cold_init) continue;

          const auto& rec = tbl.get(tid);
          const size_t need = el.layout.group_bytes;
          if (need > rec.logical_bytes) {
            throw std::out_of_range("paged bind_weights: " + rec.name + " packed bytes (" + std::to_string(need) +
                                    ") exceed manifest logical_bytes (" + std::to_string(rec.logical_bytes) + ")");
          }
          const size_t slab_bytes = std::max(need, rec.logical_bytes);

          auto& entry = el.groups[size_t(gi)];
          entry.tid = tid;
          entry.part = part;
          entry.first_expert = first_exp;
          entry.count = count;
          entry.packed_bytes = need;
          entry.host.allocate(m, slab_bytes, /*require_pinned=*/is_cold_init, st.device, st.host_granule);
          if (slab_bytes > need) {
            if (entry.host.gpu_accessible)
              CK(cudaMemsetAsync(entry.host.ptr() + need, 0, slab_bytes - need, st.copy_stream));
            else
              std::memset(entry.host.ptr() + need, 0, slab_bytes - need);
          }
          mapped_exp.copy_group_to_host(*moe.mapped, el.layout, first_exp, count, entry.host.ptr(), slab_bytes,
                                        st.copy_stream);
          tbl.bind_external_host(tid, entry.host.ptr(), /*has_copy=*/true, slab_bytes);
        }
      }
      CK(cudaStreamSynchronize(st.copy_stream));

      // Immediately free this layer's old WeightPages (VRAM + old pinned host RAM) before the next layer!
      const MappedExpertPair* old_pair = moe.mapped;
      moe.mapped = nullptr;
      mapped_exp.release_layer_planes(m, *old_pair);

      // Allocate tiny device pointer tables for single-launch grouped decode & gather.
      CK(cudaMalloc(reinterpret_cast<void**>(&el.dev_bases), size_t(n_groups) * sizeof(const uint8_t*)));
      CK(cudaMalloc(reinterpret_cast<void**>(&el.dev_hosts), size_t(n_groups) * sizeof(const uint8_t*)));
      CK(cudaMalloc(reinterpret_cast<void**>(&el.dev_resident), size_t(E) * sizeof(uint8_t)));
      std::vector<const uint8_t*> host_ptrs(static_cast<size_t>(n_groups), nullptr);
      for (int gi = 0; gi < n_groups; ++gi) host_ptrs[size_t(gi)] = el.groups[size_t(gi)].host.ptr();
      CK(cudaMemcpyAsync(el.dev_hosts, host_ptrs.data(), size_t(n_groups) * sizeof(const uint8_t*),
                         cudaMemcpyHostToDevice, st.copy_stream));
      CK(cudaStreamSynchronize(st.copy_stream));

      // Attach static layout fields to MoeBlock.
      moe.paged_group_bases_dev = el.dev_bases;
      moe.paged_group_hosts_dev = el.dev_hosts;
      moe.paged_resident_dev = el.dev_resident;
      moe.paged_gu_data_off = el.layout.gu_data_off;
      moe.paged_gu_scales_off = el.layout.gu_scales_off;
      moe.paged_gu_rs_off = el.layout.gu_rs_off;
      moe.paged_dn_data_off = el.layout.dn_data_off;
      moe.paged_dn_scales_off = el.layout.dn_scales_off;
      moe.paged_dn_rs_off = el.layout.dn_rs_off;
      moe.paged_gu_data_stride = el.layout.gu_data_stride;
      moe.paged_gu_scales_stride = el.layout.gu_scales_stride;
      moe.paged_dn_data_stride = el.layout.dn_data_stride;
      moe.paged_dn_scales_stride = el.layout.dn_scales_stride;
      moe.paged_group_experts = G;
      moe.paged_has_rs = el.layout.has_rs;
      moe.paged_gather_r1 = el.layout.gather_r1;
      moe.paged_gather_multi = el.layout.gather_multi;
      moe.paged_groups.resize(size_t(n_groups));

      st.expert_layers.push_back(std::move(el));
    }
  }

  st.migrated = true;
  if (m->verbose) {
    size_t pinned_total = 0, pageable_total = 0;
    auto tally = [&](const HostSlab& s) {
      if (s.vmm_va) pinned_total += s.vmm_bytes;
      else if (s.pageable_ptr) pageable_total += s.logical_bytes;
    };
    for (const auto& d : st.dense_objs) tally(d.host);
    for (const auto& el : st.expert_layers)
      for (const auto& g : el.groups) tally(g.host);
    std::fprintf(stderr,
                 "flyx-cuda: paged weights migrated: %zu dense/embed/head objects, %zu expert layers, "
                 "host_pinned=%.1f MiB, host_pageable=%.1f MiB, legacy_dev=%.1f MiB\n",
                 st.dense_objs.size(), st.expert_layers.size(), double(pinned_total) / double(1 << 20),
                 double(pageable_total) / double(1 << 20), double(m->bytes) / double(1 << 20));
  }
}

}  // namespace

void bind_paged_weights(flyx_bmodel* m) {
  if (!m || !m->paged || !m->paged->has_plan()) return;
  PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();

  // Check whether this model's manifest declares any weight objects.
  bool any_weight_obj = false;
  for (int tid = 0; tid < int(tbl.size()); ++tid) {
    const auto& rec = tbl.get(tid);
    if (rec.active && is_weight_class(rec.kind)) {
      any_weight_obj = true;
      break;
    }
  }
  if (!any_weight_obj) return;

  // Non-offloaded models (e.g. tiny all-VRAM golden_test models carved in DeviceArena without LayerRing)
  // keep their arena weights and mask weight classes off in PagedRuntime.
  if (!m->offload || !m->offload->layers() || m->offload->layers()->weight_layers().empty()) {
    rt.set_active_classes_mask(rt.active_classes_mask() & ~kWeightClassesMask);
    return;
  }

  if (!m->paged_weights) {
    m->paged_weights.reset(new PagedWeightsState());
  }
  PagedWeightsState& st = *m->paged_weights;
  if (!st.migrated) {
    migrate_weights(m, st);
  }

  // Collect all object ids that the current plan streams via pull_before_first or pull_for_next.
  std::unordered_set<int> streamed_tids;
  const auto& lists = rt.lists();
  for (const auto& p : lists.pull_before_first) {
    if (p.bytes > 0) streamed_tids.insert(p.object);
  }
  for (const auto& step : lists.steps) {
    for (const auto& p : step.pull_for_next) {
      if (p.bytes > 0) streamed_tids.insert(p.object);
    }
  }

  // Drop resident_populated entries for any object that is no longer resident after load_plan.
  for (auto it = st.resident_populated.begin(); it != st.resident_populated.end();) {
    const int tid = *it;
    if (!is_object_resident(rt, tid) || tbl.get(tid).mapped_bytes < tbl.get(tid).logical_bytes)
      it = st.resident_populated.erase(it);
    else
      ++it;
  }

  bool any_copy = false;
  bool any_ptr_changed = false;
  size_t resident_copied_bytes = 0;

  auto populate_if_resident = [&](int tid, const HostSlab& host) -> bool {
    if (!is_object_resident(rt, tid)) return false;
    if (!st.resident_populated.count(tid)) {
      const size_t n = tbl.get(tid).logical_bytes;
      copy_resident_object(rt, tid, host.ptr(), n, st.copy_stream);
      st.resident_populated.insert(tid);
      any_copy = true;
      resident_copied_bytes += n;
    }
    return true;
  };

  // 1. Populate resident dense/embed/head objects and rebind their block pointers.
  for (auto& obj : st.dense_objs) {
    const auto& rec = tbl.get(obj.tid);
    const bool resident = populate_if_resident(obj.tid, obj.host);
    const bool streamed = !resident && streamed_tids.count(obj.tid) != 0;
    uint8_t* target_base = nullptr;
    if (resident || streamed) {
      target_base = rec.device_ptr();
    } else {
      // host_read (or phase-2 reservation before decode plan): point at GPU-accessible host slab if available.
      target_base = obj.host.gpu_accessible ? rec.host_ptr() : rec.device_ptr();
    }
    obj.currently_resident = resident;
    if (target_base != obj.last_bound_base) {
      for (const auto& fix : obj.fixups) fix.set(target_base + fix.offset);
      obj.last_bound_base = target_base;
      any_ptr_changed = true;
    }
  }

  // 2. Populate resident expert_group objects and update MoeBlock paged_groups + device lookup arrays.
  for (auto& el : st.expert_layers) {
    auto& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_block)]);
    const int n_groups = int(el.groups.size());
    std::vector<const uint8_t*> cur_bases(size_t(n_groups), nullptr);
    std::vector<uint8_t> cur_resident(size_t(el.n_experts), 0);
    int res_experts = 0;

    for (int gi = 0; gi < n_groups; ++gi) {
      const auto& ge = el.groups[size_t(gi)];
      const auto& rec = tbl.get(ge.tid);
      const bool resident = populate_if_resident(ge.tid, ge.host);
      const bool streamed = !resident && streamed_tids.count(ge.tid) != 0;
      const bool host_read = !resident && !streamed;
      uint8_t* base = nullptr;
      if (resident || streamed) {
        base = rec.device_ptr();
      } else {
        if (!ge.host.gpu_accessible && !lists.steps.empty()) {
          throw std::logic_error("paged bind_weights: host_read expert_group " + rec.name +
                                 " is not in GPU-accessible pinned memory");
        }
        base = ge.host.gpu_accessible ? rec.host_ptr() : rec.device_ptr();
      }
      cur_bases[size_t(gi)] = base;

      auto& pg = moe.paged_groups[size_t(gi)];
      pg.first_expert = ge.first_expert;
      pg.count = ge.count;
      pg.resident = resident;
      pg.host_read = host_read;
      pg.gate_up = el.layout.gu_template;
      pg.down = el.layout.dn_template;
      pg.gate_up.n_experts = ge.count;
      pg.down.n_experts = ge.count;
      if (pg.gate_up.blk.data) pg.gate_up.blk.rows = ge.count * pg.gate_up.N;
      if (pg.down.blk.data) pg.down.blk.rows = ge.count * pg.down.N;
      bind_expert_mat(pg.gate_up, base, el.layout.gu_data_off, el.layout.gu_scales_off, el.layout.gu_rs_off,
                      el.layout.has_rs);
      bind_expert_mat(pg.down, base, el.layout.dn_data_off, el.layout.dn_scales_off, el.layout.dn_rs_off,
                      el.layout.has_rs);

      if (resident) {
        res_experts += ge.count;
        for (int e = ge.first_expert; e < ge.first_expert + ge.count && e < el.n_experts; ++e)
          cur_resident[size_t(e)] = 1;
      }
    }

    // Keep full-layer metadata on moe.gate_up / moe.down valid for shape/dtype predicates.
    if (!moe.paged_groups.empty()) {
      const auto& g0 = moe.paged_groups[0];
      moe.gate_up = g0.gate_up;
      moe.gate_up.n_experts = el.n_experts;
      if (moe.gate_up.blk.data) moe.gate_up.blk.rows = el.n_experts * moe.gate_up.N;
      moe.down = g0.down;
      moe.down.n_experts = el.n_experts;
      if (moe.down.blk.data) moe.down.blk.rows = el.n_experts * moe.down.N;
    }
    el.resident_experts = res_experts;
    moe.paged_all_resident = (res_experts >= el.n_experts);

    if (cur_bases != el.last_bases) {
      CK(cudaMemcpyAsync(el.dev_bases, cur_bases.data(), size_t(n_groups) * sizeof(const uint8_t*),
                         cudaMemcpyHostToDevice, st.copy_stream));
      el.last_bases = std::move(cur_bases);
      any_copy = true;
      any_ptr_changed = true;
    }
    if (cur_resident != el.last_resident) {
      CK(cudaMemcpyAsync(el.dev_resident, cur_resident.data(), size_t(el.n_experts) * sizeof(uint8_t),
                         cudaMemcpyHostToDevice, st.copy_stream));
      el.last_resident = std::move(cur_resident);
      any_copy = true;
      any_ptr_changed = true;
    }
  }

  if (any_copy) {
    CK(cudaStreamSynchronize(st.copy_stream));
  }
  if (any_ptr_changed) {
    m->opened_epoch.fetch_add(1, std::memory_order_relaxed);
  }
  if (m->verbose && resident_copied_bytes > 0) {
    std::fprintf(stderr, "flyx-cuda: paged weights populated %.1f MiB of newly resident objects\n",
                 double(resident_copied_bytes) / double(1 << 20));
  }
}

bool has_paged_weights(const flyx_bmodel* m) {
  return m && m->paged_weights && m->paged_weights->migrated;
}

bool is_paged_block_dense_resident(const flyx_bmodel* m, int block_index) {
  if (!has_paged_weights(m)) return true;
  const auto& st = *m->paged_weights;
  auto it = st.block_to_dense.find(block_index);
  if (it == st.block_to_dense.end()) return true;
  return st.dense_objs[it->second].currently_resident;
}

std::vector<flyx_layer_residency> read_paged_weight_residency(const flyx_bmodel* m) {
  std::vector<flyx_layer_residency> out;
  if (!has_paged_weights(m)) return out;
  const auto& st = *m->paged_weights;
  out.assign(st.n_weight_layers, flyx_layer_residency{1, 0});
  for (const auto& d : st.dense_objs) {
    if (d.weight_layer >= 0 && size_t(d.weight_layer) < out.size()) {
      out[size_t(d.weight_layer)].dense_on_device = d.currently_resident ? 1 : 0;
    }
  }
  for (const auto& el : st.expert_layers) {
    if (el.weight_layer >= 0 && size_t(el.weight_layer) < out.size()) {
      out[size_t(el.weight_layer)].resident_experts = el.resident_experts;
    }
  }
  return out;
}

void on_paged_plan_cleared(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  m->paged_weights->resident_populated.clear();
}

}  // namespace flyx::cuda::paged
