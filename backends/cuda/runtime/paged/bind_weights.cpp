// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/bind_weights.h"

#include "backends/cuda/backend.h"
#include "backends/cuda/kernels/expert_groups.h"
#include "backends/cuda/kernels/inkling2_paged.h"
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/loader/paged_group_layout.h"
#include "backends/cuda/regions/paged_separate_gather.h"
#include "backends/cuda/runtime/checked_size.h"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/layer_ring.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "backends/cuda/runtime/paged/deferred_expert_pack.h"
#include "backends/cuda/runtime/paged/gather_reserve.h"
#include "backends/cuda/runtime/paged/pageable_stage.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/vmm.h"
#include "backends/cuda/runtime/working_set.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace flyx::cuda::paged {

namespace {

constexpr uint32_t kWeightClassesMask =
    object_class_bit(ObjectClass::dense_weights) | object_class_bit(ObjectClass::expert_group) |
    object_class_bit(ObjectClass::embed_weights) | object_class_bit(ObjectClass::head_weights) |
    object_class_bit(ObjectClass::drafter_weights);

bool is_weight_class(ObjectClass c) {
  return (kWeightClassesMask & object_class_bit(c)) != 0;
}

size_t available_pinned_room(flyx_bmodel* m, const PagedRuntime& rt) {
  if (!m) return 0;
  const size_t pool_free = rt.host_pool().free_bytes();
  uint64_t room = query_pinned_budget(m->opt);
  if (m->opt.pinned_host_mb >= 0) {
    const uint64_t used = m->pinned_bytes.load(std::memory_order_relaxed);
    room = room > used ? (room - used) : 0;
  }
  return pool_free > std::numeric_limits<size_t>::max() - size_t(room)
             ? std::numeric_limits<size_t>::max()
             : (pool_free + size_t(room));
}

void check_pinned_room(flyx_bmodel* m, const PagedRuntime& rt, size_t need_bytes) {
  if (!m || need_bytes == 0) return;
  const size_t pool_free = rt.host_pool().free_bytes();
  const size_t extra = need_bytes > pool_free ? (need_bytes - pool_free) : 0;
  if (extra == 0) return;
  uint64_t room = query_pinned_budget(m->opt);
  if (m->opt.pinned_host_mb >= 0) {
    const uint64_t used = m->pinned_bytes.load(std::memory_order_relaxed);
    room = room > used ? (room - used) : 0;
  }
  if (extra > room) {
    throw OutOfHostMemory("paged weight pinned allocation refused: needed " + std::to_string(extra) +
                          " B, pinned budget room " + std::to_string(room) + " B, shortfall " +
                          std::to_string(extra - room) + " B");
  }
  if (!ensure_commit_headroom(extra)) {
    throw OutOfHostMemory("paged weight pinned allocation refused: insufficient commit headroom for " +
                          std::to_string(extra) + " B");
  }
}

struct DenseObject {
  int tid = -1;
  ObjectClass kind = ObjectClass::dense_weights;
  int layer_index = -1;              // physical layer index for dense_weights (-1 for embed/head)
  std::vector<int> weight_layers;    // all indices in LayerRing::weight_layers() sharing this physical layer
  std::vector<int> blocks;
  std::vector<PagedFixup> fixups;
  size_t packed_bytes = 0;
  uint8_t* baseline_base = nullptr;  // fixed-VA / host_read baseline set by bind_paged_weights
  uint8_t* last_bound_base = nullptr;
  bool currently_resident = false;
  bool test_gpu_accessible = false;  // used only by synthetic from_test fixtures
};

struct ExpertGroupEntry {
  int tid = -1;
  int part = 0;
  int first_expert = 0;
  int count = 0;
  PagedGroupLayout layout;
  uint8_t* host_ptr = nullptr;  // cached mirror of ObjectTable::get(tid).host_ptr() (unified host_pool_/pageable_pool_)
  size_t packed_bytes = 0;
  size_t slab_bytes = 0;
  bool gpu_accessible = false;
};

struct ExpertLayer {
  int physical_layer = -1;
  std::vector<int> weight_layers;  // all visit indices in LayerRing::weight_layers() sharing this physical layer
  std::vector<int> moe_blocks;     // all MoeBlock indices sharing this physical layer
  int n_experts = 0;
  int top_k = 0;
  int group_experts = 0;
  bool biased = false;
  PagedGroupLayout layout;
  std::vector<ExpertGroupEntry> groups;
  static constexpr int kDevBasesSlots = 8;  // pinned host ring for zero-stall async dev_bases updates on compute stream
  const uint8_t** dev_bases = nullptr;   // device [n_groups]
  const uint8_t** dev_hosts = nullptr;   // device [n_groups]
  uint8_t* dev_resident = nullptr;       // device [n_experts]
  uint8_t* dev_cpu_ok = nullptr;         // device [n_experts] 0/1: off-GPU & CPU-readable pinned host slab
  const uint8_t** host_bases_ring = nullptr;       // cudaHostAlloc [kDevBasesSlots * n_groups]
  cudaEvent_t base_slot_done[kDevBasesSlots] = {}; // compute-stream completion fence per ring slot
  uint8_t base_slot_pending[kDevBasesSlots] = {};
  int next_base_slot = 0;
  std::vector<const uint8_t*> baseline_bases;  // fixed-VA / host_read baseline set by bind_paged_weights
  std::vector<const uint8_t*> last_bases;
  std::vector<const uint8_t*> last_hosts;
  std::vector<uint8_t> last_resident;
  std::vector<uint8_t> last_cpu_ok;
  uint32_t* route_histogram = nullptr;  // device [2 * n_experts]: [0..E-1] prefill, [E..2*E-1] decode
  std::vector<double> prior_scores;     // normalized logical expert prior probabilities [n_experts] (empty if uniform)
  int resident_experts = 0;

  ExpertLayer() = default;
  ExpertLayer(const ExpertLayer&) = delete;
  ExpertLayer& operator=(const ExpertLayer&) = delete;
  ExpertLayer(ExpertLayer&& o) noexcept
      : physical_layer(o.physical_layer),
        weight_layers(std::move(o.weight_layers)),
        moe_blocks(std::move(o.moe_blocks)),
        n_experts(o.n_experts),
        top_k(o.top_k),
        group_experts(o.group_experts),
        biased(o.biased),
        layout(std::move(o.layout)),
        groups(std::move(o.groups)),
        dev_bases(std::exchange(o.dev_bases, nullptr)),
        dev_hosts(std::exchange(o.dev_hosts, nullptr)),
        dev_resident(std::exchange(o.dev_resident, nullptr)),
        dev_cpu_ok(std::exchange(o.dev_cpu_ok, nullptr)),
        host_bases_ring(std::exchange(o.host_bases_ring, nullptr)),
        next_base_slot(std::exchange(o.next_base_slot, 0)),
        baseline_bases(std::move(o.baseline_bases)),
        last_bases(std::move(o.last_bases)),
        last_hosts(std::move(o.last_hosts)),
        last_resident(std::move(o.last_resident)),
        last_cpu_ok(std::move(o.last_cpu_ok)),
        route_histogram(std::exchange(o.route_histogram, nullptr)),
        prior_scores(std::move(o.prior_scores)),
        resident_experts(o.resident_experts) {
    for (int s = 0; s < kDevBasesSlots; ++s) {
      base_slot_done[s] = std::exchange(o.base_slot_done[s], nullptr);
      base_slot_pending[s] = std::exchange(o.base_slot_pending[s], 0);
    }
  }
  ~ExpertLayer() {
    for (int s = 0; s < kDevBasesSlots; ++s) {
      if (base_slot_done[s]) cudaEventDestroy(base_slot_done[s]);
    }
    if (host_bases_ring) cudaFreeHost(host_bases_ring);
    if (dev_bases) cudaFree(dev_bases);
    if (dev_hosts) cudaFree(dev_hosts);
    if (dev_resident) cudaFree(dev_resident);
    if (dev_cpu_ok) cudaFree(dev_cpu_ok);
  }
};

// A group's matrices of `count` experts bound to its object at `base` (its layout describe_paged_group's, or
// paged_group_layout's from the model description): gate|up (or a separately stored gate), down, and a separately
// stored up on planes of its own (else none).  Every binding of a group (publish, a step's rebind, restore) goes
// through here, so the up moves with its object like gate and down.
void bind_paged_group_mats(PagedExpertGroup& pg, const PagedGroupLayout& lo, uint8_t* base,
                           int count) {
  lo.bind(pg, base, count);
}

// The layer's whole-layer matrices (every expert, group 0's pointers): the shape and dtype the predicates and the
// grouped kernels' tables read (ExpertGroupTable resolves each expert's group).  A separately stored up's too, so
// moe.up never keeps the migrated MappedExpertPair's pages.
void bind_paged_layer_mats(MoeBlock& moe, int n_experts) {
  if (moe.paged_groups.empty()) return;
  const auto& g0 = moe.paged_groups[0];
  auto whole = [n_experts](ExpertMat& mat, const ExpertMat& group) {
    mat = group;
    mat.n_experts = n_experts;
    if (mat.blk.data) mat.blk.rows = n_experts * mat.N;
  };
  whole(moe.gate_up, g0.gate_up);
  whole(moe.down, g0.down);
  if (moe.separate_gate_up) whole(moe.up, g0.up);
}

#ifdef FLYX_TEST_LEGACY_BIND
// A mapped layer stores its gate and up apart (MappedExpertPair::separate).
bool maps_separate_experts(const flyx_bmodel* m) {
  if (!m->offload || !m->offload->maps_experts()) return false;
  for (const auto& blk : m->blocks)
    if (const auto* moe = std::get_if<MoeBlock>(&blk); moe && moe->mapped && moe->mapped->separate) return true;
  return false;
}

// The plan declares expert_group objects of the model's layers.  Separately stored gate/up layers migrate only with
// them (their groups then carry gate, up and down planes); a plan without them leaves those layers' pages to
// MappedExpertPair, as every such layer was before groups carried an up of their own.
bool declares_expert_groups(const ObjectTable& tbl) {
  for (int tid = 0; tid < int(tbl.size()); ++tid) {
    const auto& rec = tbl.get(tid);
    if (rec.active && rec.kind == ObjectClass::expert_group && rec.owner_kind == 1) return true;
  }
  return false;
}

#endif
bool is_object_resident(const PagedRuntime& rt, int tid) {
  return rt.is_resident_object(tid);
}

struct TailPreloadItem {
  int tid = -1;
  int ready_after_step = -1;
  int wait_compute_step = -1;
  int wait_wb_step = -1;
  size_t bytes = 0;
  size_t gran_bytes = 0;
  size_t pool_offset = ObjectRecord::kNoPoolOffset;  // != kNoPoolOffset: already mapped in shared phase pool
  const uint8_t* host_src = nullptr;
  bool gpu_accessible = false;
  bool low_zone = false;  // true: overlaps a prefill arena slot released after ready_after_step (needs step event wait)
  bool is_expert = false;
};

struct TailCopyJob {
  int tid = -1;
  uint8_t* dev_dst = nullptr;
  const uint8_t* host_src = nullptr;
  size_t bytes = 0;
  size_t pool_offset = ObjectRecord::kNoPoolOffset;
  bool gpu_accessible = false;
  bool low_zone = false;
  cudaEvent_t wait_event = nullptr;
  cudaEvent_t wait_wb_event = nullptr;
};

struct TailCompleted {
  int tid = -1;
  size_t bytes = 0;
  size_t pool_offset = ObjectRecord::kNoPoolOffset;
};

void copy_resident_bytes(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes, bool host_gpu_accessible,
                         HostTransferEngine& xfer, cudaStream_t stream) {
  if (bytes == 0) return;
  if (!dev_dst || !host_src) {
    throw std::logic_error("paged copy_resident_bytes: null device or host pointer");
  }
  if (host_gpu_accessible) {
    CK(cudaMemcpyAsync(dev_dst, host_src, bytes, cudaMemcpyHostToDevice, stream));
    return;
  }
  xfer.copy_pageable_h2d(dev_dst, host_src, bytes, stream, /*parallel=*/true);
}

void copy_resident_object(PagedRuntime& rt, int tid, const uint8_t* host_src, size_t bytes, bool host_gpu_accessible,
                          cudaStream_t stream) {
  if (bytes == 0) return;
  if (host_gpu_accessible) {
    rt.load_resident_contents(tid, host_src, bytes, stream);
    return;
  }
  uint8_t* dev_dst = const_cast<uint8_t*>(rt.resident_device_ptr(tid));
  if (!dev_dst) {
    throw std::logic_error("paged copy_resident_object: null resident device pointer for tid " + std::to_string(tid));
  }
  rt.transfer_engine().copy_pageable_h2d(dev_dst, host_src, bytes, stream, /*parallel=*/true);
}

struct DrafterPlaneCopy {
  void* src = nullptr;
  size_t offset = 0;
  size_t bytes = 0;
};

struct DrafterImageProbe {
  std::vector<int> blocks;
  std::vector<DrafterPlaneCopy> planes;
  std::vector<PagedFixup> fixups;
  size_t total_bytes = 0;
};

// The MTP layer whose weights are drafter_weights parts (models/drafters/drafter_tree.h, mtp_weight_parts_refusal):
// every valid MTP block (HC or non-HC, dense MLP or MoE, shared or own embed/head).  The CUDA bind unpacks the same
// blocks (loader/bind.cpp, mtp_part_blocks_of), and the prefill traversal opens its context as a drafter context step.
int mtp_part_block(const flyx_bmodel* m) {
  if (!m || m->mtp_block < 0 || size_t(m->mtp_block) >= m->blocks.size()) return -1;
  const auto* t = std::get_if<MtpBlock>(&m->blocks[size_t(m->mtp_block)]);
  if (!t) return -1;
  auto is_hc = [&](int j) {
    return j >= 0 && size_t(j) < m->blocks.size() && std::holds_alternative<HcBlock>(m->blocks[size_t(j)]);
  };
  if (t->has_hc && (!is_hc(t->hc_attn) || !is_hc(t->hc_ffn) || !is_hc(t->hc_head))) return -1;
  if (t->attn < 0 || size_t(t->attn) >= m->blocks.size() || !std::holds_alternative<AttnBlock>(m->blocks[size_t(t->attn)]))
    return -1;
  if (t->mlp < 0 || size_t(t->mlp) >= m->blocks.size() ||
      (!std::holds_alternative<MlpBlock>(m->blocks[size_t(t->mlp)]) &&
       !std::holds_alternative<MoeBlock>(m->blocks[size_t(t->mlp)])))
    return -1;
  return m->mtp_block;
}

// The blocks of each drafter_weights part, in the models' binding order (models/drafters/drafter_tree.h,
// drafter_weight_parts): every drafter family (MTP, KV-shared MTP, EAGLE-4, DFlash2, DSpine, DSpark, DV) in block
// order, each one's own header/context part first and then its layer parts.  Part k of the manifest is entry k.
std::vector<std::vector<int>> drafter_part_blocks(const flyx_bmodel* m) {
  int target_embed = -1, target_head = -1;
  for (int j = 0; j < int(m->blocks.size()); ++j) {
    if (target_embed < 0 && std::holds_alternative<EmbedBlock>(m->blocks[size_t(j)])) target_embed = j;
    if (target_head < 0 && std::holds_alternative<HeadBlock>(m->blocks[size_t(j)])) target_head = j;
  }
  std::vector<int> heads;
  if (m->dspark_block >= 0) heads.push_back(m->dspark_block);
  if (m->dflash_block >= 0) heads.push_back(m->dflash_block);
  if (const int mtp = mtp_part_block(m); mtp >= 0) heads.push_back(mtp);
  if (m->kv_shared_mtp_block >= 0) heads.push_back(m->kv_shared_mtp_block);
  if (m->eagle4_block >= 0) heads.push_back(m->eagle4_block);
  if (m->dv_block >= 0) heads.push_back(m->dv_block);
  std::sort(heads.begin(), heads.end());
  std::vector<std::vector<int>> out;
  for (int h : heads) {
    if (const auto* t = std::get_if<MtpBlock>(&m->blocks[size_t(h)])) {
      const bool own_embed = (t->embed >= 0 && t->embed != target_embed);
      const bool own_head = (t->head >= 0 && t->head != target_head);
      std::vector<int> context{h, t->attn};
      std::vector<int> layer{t->mlp};
      if (t->has_hc) {
        context.push_back(t->hc_attn);
        layer.push_back(t->hc_ffn);
        layer.push_back(t->hc_head);
      }
      if (own_embed) context.push_back(t->embed);
      if (own_head) {
        if (t->has_hc) layer.push_back(t->head);
        else context.push_back(t->head);
      }
      std::sort(context.begin(), context.end());
      std::sort(layer.begin(), layer.end());
      out.push_back(std::move(context));
      out.push_back(std::move(layer));
      continue;
    }
    if (const auto* g = std::get_if<KvSharedMtpBlock>(&m->blocks[size_t(h)])) {
      std::vector<int> hdr{h};
      if (g->head >= 0 && g->head != g->target_head) hdr.push_back(g->head);
      std::sort(hdr.begin(), hdr.end());
      out.push_back(std::move(hdr));
      for (int j = 0; j < g->layers; ++j) out.push_back({g->first_layer + 2 * j, g->first_layer + 2 * j + 1});
      continue;
    }
    if (std::holds_alternative<Eagle4Block>(m->blocks[size_t(h)])) {
      out.push_back({h});
      continue;
    }
    out.push_back({h});
    if (const auto* ds = std::get_if<DSparkBlock>(&m->blocks[size_t(h)])) {
      for (int j = 0; j < ds->layers(); ++j) out.push_back({ds->first_layer + j});
    } else if (const auto* df = std::get_if<DFlashBlock>(&m->blocks[size_t(h)])) {
      for (int j = 0; j < df->layers(); ++j) out.push_back({df->first_layer + j});
    } else if (const auto* v = std::get_if<DvBlock>(&m->blocks[size_t(h)])) {
      for (int j = 0; j < v->n_layers; ++j) out.push_back({v->first_layer + j});
    }
  }
  return out;
}

// Which drafter_weights part carries paged 1-bit SignHead draft copies (prefer a decode-only part so prefill evicts
// the 1-bit head with the decode-only drafter layers; fallback to part 0 when all parts are context-read, e.g. DSpark).
int paged_sign_head_drafter_part(const flyx_bmodel* m, const std::vector<std::vector<int>>& part_blocks) {
  if (!m || part_blocks.empty() || m->opt.draft_weights == interfaces::DraftWeightsMode::kExact) return -1;
  for (size_t k = 0; k < part_blocks.size(); ++k) {
    bool has_context_header = false;
    bool has_decode_only = false;
    for (int bi : part_blocks[k]) {
      if (bi < 0 || size_t(bi) >= m->blocks.size()) continue;
      const Block& blk = m->blocks[size_t(bi)];
      if (std::holds_alternative<MtpBlock>(blk) || std::holds_alternative<DFlashBlock>(blk) ||
          std::holds_alternative<DSparkBlock>(blk) || std::holds_alternative<Eagle4Block>(blk)) {
        has_context_header = true;
      }
      if (std::holds_alternative<DFlashLayer>(blk) || std::holds_alternative<KvSharedMtpBlock>(blk) ||
          std::holds_alternative<DvBlock>(blk) || std::holds_alternative<MlpBlock>(blk) ||
          std::holds_alternative<MoeBlock>(blk)) {
        has_decode_only = true;
      }
      if (const auto* hc = std::get_if<HcBlock>(&blk); hc && hc->phase == FLYX_HC_COLLAPSE) {
        has_decode_only = true;
      }
    }
    if (has_decode_only && !has_context_header) return int(k);
  }
  return 0;
}

struct PagedSignHeadPlan {
  std::vector<int> head_ids;
  bool dspark_markov = false;
};

PagedSignHeadPlan plan_paged_sign_heads(const flyx_bmodel* m) {
  PagedSignHeadPlan out;
  if (!m || m->opt.draft_weights == interfaces::DraftWeightsMode::kExact) return out;
  auto add_head = [&](int hid) {
    if (hid < 0 || size_t(hid) >= m->blocks.size()) return;
    if (std::find(out.head_ids.begin(), out.head_ids.end(), hid) != out.head_ids.end()) return;
    if (const auto* h = std::get_if<HeadBlock>(&m->blocks[size_t(hid)]); h && want_sign_head(*h, m->opt))
      out.head_ids.push_back(hid);
  };
  if (const int mtp = mtp_part_block(m); mtp >= 0) add_head(std::get<MtpBlock>(m->blocks[size_t(mtp)]).head);
  if (m->kv_shared_mtp_block >= 0) {
    const auto& g = std::get<KvSharedMtpBlock>(m->blocks[size_t(m->kv_shared_mtp_block)]);
    if (!g.n_centroids) add_head(g.head);
  }
  if (m->dflash_block >= 0) {
    const auto& df = std::get<DFlashBlock>(m->blocks[size_t(m->dflash_block)]);
    add_head(df.head);
  }
  if (m->dspark_block >= 0) {
    const auto& ds = std::get<DSparkBlock>(m->blocks[size_t(m->dspark_block)]);
    if (ds.head >= 0 && size_t(ds.head) < m->blocks.size()) {
      if (const auto* h = std::get_if<HeadBlock>(&m->blocks[size_t(ds.head)]); h && want_sign_head(*h, m->opt)) {
        const bool has_w =
            ds.markov_w2.w != nullptr ||
            (ds.markov_w2.packed() && ds.markov_w2.blk.size() == 1 && ds.markov_w2.blk[0].data != nullptr);
        const bool same_rows = (ds.vocab_out > 0 ? ds.vocab_out : h->vocab) == h->vocab;
        if (has_w && same_rows && h->vocab >= kDraftPickFloats && ds.markov_rank % 128 == 0) {
          add_head(ds.head);
          out.dspark_markov = true;
        }
      }
    }
  }
  return out;
}

std::pair<size_t, size_t> sign_head_plane_bytes(int N, int K) {
  const size_t tiled = size_t(N + 255) / 256 * 256;
  return {tiled * size_t(K) / 32 * sizeof(uint32_t), tiled * size_t(K) / 64 * sizeof(bf16)};
}

size_t advance_paged_sign_head_tail(const flyx_bmodel* m, size_t base_cursor, const PagedSignHeadPlan& plan) {
  auto align256 = [](size_t v) -> size_t { return (v + 255) & ~size_t(255); };
  size_t cursor = base_cursor;
  for (int hid : plan.head_ids) {
    const auto& h = std::get<HeadBlock>(m->blocks[size_t(hid)]);
    const auto [b_bytes, s_bytes] = sign_head_plane_bytes(h.vocab, h.hidden);
    cursor = align256(cursor) + b_bytes;
    cursor = align256(cursor) + s_bytes;
  }
  if (plan.dspark_markov && m->dspark_block >= 0) {
    const auto& ds = std::get<DSparkBlock>(m->blocks[size_t(m->dspark_block)]);
    const auto& h = std::get<HeadBlock>(m->blocks[size_t(ds.head)]);
    const auto [b_bytes, s_bytes] = sign_head_plane_bytes(h.vocab, ds.markov_rank);
    cursor = align256(cursor) + b_bytes;
    cursor = align256(cursor) + s_bytes;
  }
  return cursor;
}

size_t advance_paged_dv_tables_tail(const flyx_bmodel* m, size_t base_cursor) {
  if (!m || m->dv_block < 0 || size_t(m->dv_block) >= m->blocks.size()) return base_cursor;
  const auto* v = std::get_if<DvBlock>(&m->blocks[size_t(m->dv_block)]);
  if (!v || v->vocab <= 0 || v->sel_rank <= 0) return base_cursor;
  auto align256 = [](size_t x) -> size_t { return (x + 255) & ~size_t(255); };
  const size_t one_bytes = size_t(v->vocab) * size_t(v->sel_rank) * sizeof(float);
  size_t cursor = align256(base_cursor) + one_bytes;
  cursor = align256(cursor) + one_bytes;
  return cursor;
}

// Every device allocation of each drafter part (drafter_part_blocks' order), excluding post-bind optional draft-head
// copies such as markov_coarse, which stay separately trimmable via trim_draft_heads.  A part's planes are packed
// back to back at 256-byte offsets in its own object.  An allocation two parts would both point at cannot move with
// either alone: refused.  An MTP part takes only the MTP layer's own allocations (m->mtp_part_allocs): a pointer of
// its blocks into an allocation another block made stays where it is.
std::vector<DrafterImageProbe> probe_drafter_parts(flyx_bmodel* m) {
  const std::vector<std::vector<int>> part_blocks = drafter_part_blocks(m);
  std::vector<DrafterImageProbe> parts(part_blocks.size());
  std::unordered_map<const void*, int> part_of;  // allocation -> the part that holds it
  const int mtp_b = mtp_part_block(m);
  const MtpBlock* mtp_ptr = mtp_b >= 0 ? std::get_if<MtpBlock>(&m->blocks[size_t(mtp_b)]) : nullptr;
  for (size_t k = 0; k < part_blocks.size(); ++k) {
    DrafterImageProbe& out = parts[k];
    std::unordered_map<const void*, size_t> off_of;
    bool own_only = false;  // an MTP part: only m->mtp_part_allocs
    int bi = -1;

    auto track_ptr = [&](const void* p, std::function<void(uint8_t*)> set) {
      if (!p) return;
      if (own_only && !m->mtp_part_allocs.count(p)) return;
      auto oit = off_of.find(p);
      if (oit == off_of.end()) {
        auto ait = m->allocs.find(const_cast<void*>(p));
        if (ait == m->allocs.end()) return;
        if (auto pit = part_of.find(p); pit != part_of.end() && pit->second != int(k)) {
          throw std::logic_error("paged bind_weights: drafter blocks " +
                                 std::to_string(part_blocks[size_t(pit->second)].front()) + " and " +
                                 std::to_string(bi) +
                                 " share one device allocation, so their drafter_weights parts cannot move apart");
        }
        part_of[p] = int(k);
        const size_t off = (out.total_bytes + 255) & ~size_t(255);
        out.total_bytes = off + ait->second;
        off_of[p] = off;
        out.planes.push_back({ait->first, off, ait->second});
        oit = off_of.find(p);
      }
      out.fixups.push_back({oit->second, std::move(set)});
    };
    auto track_norm = [&](Norm& n) {
      track_ptr(n.w, [&n](uint8_t* p) { n.w = reinterpret_cast<float*>(p); });
    };
    auto track_bmat = [&](BlockMat& bm) {
      track_ptr(bm.data, [&bm](uint8_t* p) { bm.data = p; });
      track_ptr(bm.scales, [&bm](uint8_t* p) { bm.scales = reinterpret_cast<const uint16_t*>(p); });
      track_ptr(bm.e8, [&bm](uint8_t* p) { bm.e8 = p; });
    };
    auto track_lin = [&](Lin& lin) {
      track_ptr(lin.w, [&lin](uint8_t* p) { lin.w = reinterpret_cast<bf16*>(p); });
      track_ptr(lin.q, [&lin](uint8_t* p) { lin.q = p; });
      track_ptr(lin.s, [&lin](uint8_t* p) { lin.s = p; });
      track_ptr(lin.rs, [&lin](uint8_t* p) { lin.rs = reinterpret_cast<float*>(p); });
      track_ptr(lin.round.f32, [&lin](uint8_t* p) { lin.round.f32 = reinterpret_cast<const float*>(p); });
      track_ptr(lin.round.b16, [&lin](uint8_t* p) { lin.round.b16 = reinterpret_cast<const bf16*>(p); });
      for (BlockMat& bm : lin.blk) track_bmat(bm);
    };

    own_only = mtp_ptr != nullptr && std::any_of(part_blocks[k].begin(), part_blocks[k].end(), [&](int j) {
      return j == mtp_b || j == mtp_ptr->attn || j == mtp_ptr->mlp ||
             (mtp_ptr->has_hc && (j == mtp_ptr->hc_attn || j == mtp_ptr->hc_ffn || j == mtp_ptr->hc_head));
    });
    for (const int block_index : part_blocks[k]) {
    bi = block_index;
    out.blocks.push_back(bi);
    Block& blk = m->blocks[size_t(bi)];
    if (auto* t = std::get_if<MtpBlock>(&blk)) {
      track_norm(t->norm_emb);
      track_norm(t->norm_hidden);
      track_norm(t->norm);
      track_lin(t->fc);
    } else if (auto* h = std::get_if<HcBlock>(&blk)) {
      track_norm(h->norm);
      track_lin(h->down);
      track_lin(h->up);
      track_lin(h->inject);
      track_lin(h->down_inject);
    } else if (auto* a = std::get_if<AttnBlock>(&blk)) {
      // Its rotary factors (rope) are never its own planes here: a table bind may share between attention blocks.
      track_norm(a->norm);
      track_norm(a->q_norm);
      track_norm(a->k_norm);
      track_norm(a->post_norm);
      track_norm(a->index_q_norm);
      track_norm(a->index_k_norm);
      track_lin(a->w_in);
      track_lin(a->w_out);
      track_lin(a->index_in);
      track_ptr(a->qkv_b, [a](uint8_t* p) { a->qkv_b = reinterpret_cast<float*>(p); });
      track_ptr(a->o_b, [a](uint8_t* p) { a->o_b = reinterpret_cast<float*>(p); });
      track_ptr(a->sinks, [a](uint8_t* p) { a->sinks = reinterpret_cast<float*>(p); });
    } else if (auto* f = std::get_if<MlpBlock>(&blk)) {
      track_norm(f->norm);
      track_norm(f->post_norm);
      track_norm(f->pl_norm);
      track_lin(f->w_gu);
      track_lin(f->w_down);
      track_lin(f->w_pl_gate);
      track_lin(f->w_pl_proj);
      track_ptr(f->out_scale, [f](uint8_t* p) { f->out_scale = reinterpret_cast<const float*>(p); });
    } else if (auto* f = std::get_if<MoeBlock>(&blk)) {
      auto track_expert = [&](ExpertMat& em) {
        track_ptr(em.w, [&em](uint8_t* p) { em.w = reinterpret_cast<const bf16*>(p); });
        track_ptr(em.q, [&em](uint8_t* p) { em.q = p; });
        track_ptr(em.s, [&em](uint8_t* p) { em.s = p; });
        track_ptr(em.rs, [&em](uint8_t* p) { em.rs = reinterpret_cast<const float*>(p); });
        track_bmat(em.blk);
      };
      track_norm(f->norm);
      track_norm(f->post_norm);
      track_norm(f->out_norm);
      track_lin(f->router);
      track_lin(f->shared_gu);
      track_lin(f->shared_down);
      for (Lin* l : {&f->loop_ctrl.down, &f->loop_ctrl.gain, &f->loop_ctrl.forget, &f->loop_ctrl.gain_forget})
        track_lin(*l);
      track_ptr(f->shared_router, [f](uint8_t* p) { f->shared_router = reinterpret_cast<float*>(p); });
      track_ptr(f->router_logit_b, [f](uint8_t* p) { f->router_logit_b = reinterpret_cast<float*>(p); });
      track_ptr(f->router_bias, [f](uint8_t* p) { f->router_bias = reinterpret_cast<float*>(p); });
      track_ptr(f->post_conv, [f](uint8_t* p) { f->post_conv = reinterpret_cast<float*>(p); });
      track_ptr(f->res_query, [f](uint8_t* p) { f->res_query = reinterpret_cast<float*>(p); });
      track_ptr(f->router_in, [f](uint8_t* p) { f->router_in = reinterpret_cast<float*>(p); });
      track_ptr(f->expert_scale, [f](uint8_t* p) { f->expert_scale = reinterpret_cast<float*>(p); });
      track_ptr(f->out_scale, [f](uint8_t* p) { f->out_scale = reinterpret_cast<const float*>(p); });
      track_ptr(f->act.bias, [f](uint8_t* p) { f->act.bias = reinterpret_cast<const float*>(p); });
      track_ptr(f->down_b, [f](uint8_t* p) { f->down_b = reinterpret_cast<float*>(p); });
      track_expert(f->gate_up);
      track_expert(f->up);
      track_expert(f->down);
    } else if (auto* eb = std::get_if<EmbedBlock>(&blk)) {
      track_ptr(eb->table, [eb](uint8_t* p) { eb->table = reinterpret_cast<bf16*>(p); });
      track_bmat(eb->blk);
      track_norm(eb->norm);
    } else if (auto* hb = std::get_if<HeadBlock>(&blk)) {
      track_norm(hb->norm);
      track_ptr(hb->w, [hb](uint8_t* p) { hb->w = reinterpret_cast<bf16*>(p); });
      track_bmat(hb->wb);
    } else if (auto* ds = std::get_if<DSparkBlock>(&blk)) {
      track_norm(ds->tok_norm);
      track_norm(ds->norm);
      track_norm(ds->markov_ctx_norm);
      track_ptr(ds->mask_embd, [ds](uint8_t* p) { ds->mask_embd = reinterpret_cast<float*>(p); });
      track_ptr(ds->markov_ctx_mix, [ds](uint8_t* p) { ds->markov_ctx_mix = reinterpret_cast<float*>(p); });
      track_ptr(ds->markov_w1, [ds](uint8_t* p) { ds->markov_w1 = reinterpret_cast<bf16*>(p); });
      track_bmat(ds->markov_w1_blk);
      track_lin(ds->markov_w2);
      track_ptr(ds->markov_w2_b, [ds](uint8_t* p) { ds->markov_w2_b = reinterpret_cast<float*>(p); });
      track_lin(ds->joint_proj);
      track_ptr(ds->joint_proj_b, [ds](uint8_t* p) { ds->joint_proj_b = reinterpret_cast<float*>(p); });
    } else if (auto* l = std::get_if<DSparkLayer>(&blk)) {
      track_norm(l->norm);
      track_norm(l->post_norm);
      track_norm(l->q_norm);
      track_norm(l->k_norm);
      track_norm(l->k_ctx_norm);
      track_norm(l->ctx_norm);
      track_lin(l->w_qkv);
      track_lin(l->w_q);
      track_lin(l->w_k);
      track_lin(l->w_v);
      track_lin(l->w_o);
      track_lin(l->w_ctx_kv);
      track_lin(l->w_k_ctx);
      track_lin(l->w_v_ctx);
      track_lin(l->w_gu);
      track_lin(l->w_gate);
      track_lin(l->w_up);
      track_lin(l->w_down);
      track_ptr(l->ctx_mix, [l](uint8_t* p) { l->ctx_mix = reinterpret_cast<float*>(p); });
    } else if (auto* df = std::get_if<DFlashBlock>(&blk)) {
      track_lin(df->fc);
      track_lin(df->ctx);
      track_lin(df->sel_hid);
      track_ptr(df->sel_pred, [df](uint8_t* p) { df->sel_pred = reinterpret_cast<bf16*>(p); });
      track_ptr(df->sel_succ, [df](uint8_t* p) { df->sel_succ = reinterpret_cast<bf16*>(p); });
      track_norm(df->hidden_norm);
      track_norm(df->norm);
      track_norm(df->k_norms);
      track_ptr(df->unit_hid, [df](uint8_t* p) { df->unit_hid = reinterpret_cast<float*>(p); });
      track_ptr(df->dspine.codebook, [df](uint8_t* p) { df->dspine.codebook = reinterpret_cast<bf16*>(p); });
      track_lin(df->dspine.packed);
      if (df->dspine.pv.w && df->dspine.packed.w) {
        if (auto pit = off_of.find(df->dspine.packed.w); pit != off_of.end()) {
          const size_t delta = size_t(reinterpret_cast<const uint8_t*>(df->dspine.pv.w) -
                                      reinterpret_cast<const uint8_t*>(df->dspine.packed.w));
          out.fixups.push_back(
              {pit->second + delta, [df](uint8_t* p) { df->dspine.pv.w = reinterpret_cast<bf16*>(p); }});
        }
      }
      track_ptr(df->dspine.gate_bias, [df](uint8_t* p) { df->dspine.gate_bias = reinterpret_cast<float*>(p); });
      track_lin(df->dspine.write_t);
    } else if (auto* fl = std::get_if<DFlashLayer>(&blk)) {
      track_norm(fl->norm);
      track_norm(fl->post_norm);
      track_norm(fl->q_norm);
      track_norm(fl->k_norm);
      track_lin(fl->w_qkv);
      track_lin(fl->w_o);
      track_lin(fl->w_gu);
      track_lin(fl->w_down);
      track_lin(fl->attn_proj);
      track_lin(fl->mlp_proj);
      track_lin(fl->read);
      track_lin(fl->write);
      track_ptr(fl->attn_base, [fl](uint8_t* p) { fl->attn_base = reinterpret_cast<float*>(p); });
      track_ptr(fl->mlp_base, [fl](uint8_t* p) { fl->mlp_base = reinterpret_cast<float*>(p); });
    } else if (auto* e = std::get_if<Eagle4Block>(&blk)) {
      for (int ti = 0; ti < e->n_taps && ti < FLYX_EAGLE4_MAX_TAPS; ++ti) track_norm(e->fc_norm[ti]);
      track_norm(e->in_norm);
      track_norm(e->hidden_norm);
      track_norm(e->norm);
      track_lin(e->fc);
      track_lin(e->cand_down);
      track_lin(e->cand_up);
      track_ptr(e->head, [e](uint8_t* p) { e->head = reinterpret_cast<bf16*>(p); });
      track_lin(e->attn.w_in);
      track_lin(e->attn.w_out);
      track_norm(e->mlp.norm);
      track_lin(e->mlp.w_gu);
      track_lin(e->mlp.w_down);
    } else if (auto* g = std::get_if<KvSharedMtpBlock>(&blk)) {
      track_lin(g->pre_proj);
      track_lin(g->post_proj);
      track_lin(g->centroids);
      track_ptr(g->token_order, [g](uint8_t* p) { g->token_order = reinterpret_cast<int*>(p); });
    } else if (auto* v = std::get_if<DvBlock>(&blk)) {
      track_norm(v->norm);
      track_ptr(v->mask_emb, [v](uint8_t* p) { v->mask_emb = reinterpret_cast<bf16*>(p); });
      track_lin(v->res_in);
      track_lin(v->res_out);
      track_ptr(v->sel_a, [v](uint8_t* p) { v->sel_a = reinterpret_cast<float*>(p); });
      track_ptr(v->sel_h, [v](uint8_t* p) { v->sel_h = reinterpret_cast<float*>(p); });
      track_ptr(v->sel_b, [v](uint8_t* p) { v->sel_b = reinterpret_cast<float*>(p); });
      track_ptr(v->sel_ta, [v](uint8_t* p) { v->sel_ta = reinterpret_cast<float*>(p); });
      if (v->sel_tb) {
        if (v->sel_ta && off_of.count(v->sel_ta) && !m->allocs.count(v->sel_tb)) {
          const size_t delta = size_t(reinterpret_cast<const uint8_t*>(v->sel_tb) -
                                      reinterpret_cast<const uint8_t*>(v->sel_ta));
          out.fixups.push_back(
              {off_of[v->sel_ta] + delta, [v](uint8_t* p) { v->sel_tb = reinterpret_cast<float*>(p); }});
        } else {
          track_ptr(v->sel_tb, [v](uint8_t* p) { v->sel_tb = reinterpret_cast<float*>(p); });
        }
      }
    } else if (auto* vl = std::get_if<DvLayer>(&blk)) {
      track_norm(vl->norm);
      track_norm(vl->post_norm);
      for (Lin* x : {&vl->a_qkv, &vl->a_o, &vl->a_gu, &vl->a_down, &vl->b_q, &vl->b_k, &vl->b_v, &vl->b_o, &vl->b_gate,
                     &vl->b_up, &vl->b_down})
        track_lin(*x);
    } else {
      throw std::logic_error("paged bind_weights: drafter part block " + std::to_string(bi) +
                             " is not a recognized drafter block");
    }
    }
  }
  return parts;
}

// Collect standalone HeadBlock allocations from m->allocs when a drafter kept the head out of LayerRing
// (`keep(b.*.head)` in bind.cpp), excluding separately trimmable draft copies (coarse/draft/w8/w12) and any tied
// EmbedBlock pointers.
DrafterImageProbe probe_head_image(flyx_bmodel* m, std::span<const int> blocks) {
  DrafterImageProbe out;
  std::unordered_set<const void*> tied_embed_ptrs;
  for (const Block& blk : m->blocks) {
    if (const auto* e = std::get_if<EmbedBlock>(&blk)) {
      if (e->table) tied_embed_ptrs.insert(e->table);
      if (e->blk.data) tied_embed_ptrs.insert(e->blk.data);
      if (e->blk.scales) tied_embed_ptrs.insert(e->blk.scales);
      if (e->blk.e8) tied_embed_ptrs.insert(e->blk.e8);
    }
  }
  std::unordered_map<const void*, size_t> off_of;
  auto track_ptr = [&](const void* p, std::function<void(uint8_t*)> set) {
    if (!p || tied_embed_ptrs.count(p) != 0) return;
    auto oit = off_of.find(p);
    if (oit == off_of.end()) {
      auto ait = m->allocs.find(const_cast<void*>(p));
      if (ait == m->allocs.end()) return;
      const size_t off = (out.total_bytes + 255) & ~size_t(255);
      out.total_bytes = off + ait->second;
      off_of[p] = off;
      out.planes.push_back({ait->first, off, ait->second});
      oit = off_of.find(p);
    }
    out.fixups.push_back({oit->second, std::move(set)});
  };
  for (int bi : blocks) {
    if (bi < 0 || size_t(bi) >= m->blocks.size()) continue;
    auto* h = std::get_if<HeadBlock>(&m->blocks[size_t(bi)]);
    if (!h) continue;
    out.blocks.push_back(bi);
    track_ptr(h->norm.w, [h](uint8_t* p) { h->norm.w = reinterpret_cast<float*>(p); });
    track_ptr(h->w, [h](uint8_t* p) { h->w = reinterpret_cast<bf16*>(p); });
    track_ptr(h->wb.data, [h](uint8_t* p) { h->wb.data = p; });
    track_ptr(h->wb.scales, [h](uint8_t* p) { h->wb.scales = reinterpret_cast<const uint16_t*>(p); });
    track_ptr(h->wb.e8, [h](uint8_t* p) { h->wb.e8 = p; });
    track_ptr(h->lora.a_in, [h](uint8_t* p) { h->lora.a_in = reinterpret_cast<bf16*>(p); });
    track_ptr(h->lora.a_out, [h](uint8_t* p) { h->lora.a_out = reinterpret_cast<bf16*>(p); });
    for (bf16*& bp : h->lora.b) {
      track_ptr(bp, [&bp](uint8_t* p) { bp = reinterpret_cast<bf16*>(p); });
    }
  }
  return out;
}

// Where the load left an embedding a drafter keeps out of the layer ring (bind.cpp `keep(embed)`: MTP, DFlash2,
// DSpine, EAGLE4, kv-shared MTP, DV), as the embed_weights object finds its planes.
//   allocs:    every plane in an allocation of its own (m->allocs): the object takes them, as a kept head's.
//   carved:    a plane carved from the load's arena (m->carved).  Carved memory is given back only when the model
//              closes (ModelAllocations::release refuses it), so a copy would leave the arena's beside the object's:
//              the embedding stays where the load put it and the object holds nothing.
//   elsewhere: a plane in neither (host memory, another owner's): it stays too.
enum class KeptEmbedPlace { none, allocs, carved, elsewhere };

const char* kept_embed_place_name(KeptEmbedPlace p) {
  switch (p) {
    case KeptEmbedPlace::allocs: return "its own device allocations";
    case KeptEmbedPlace::carved: return "the load's weight arena (carved, freed only when the model closes)";
    case KeptEmbedPlace::elsewhere: return "memory the model's device allocations do not hold";
    default: return "nowhere";
  }
}

struct KeptEmbedProbe {
  DrafterImageProbe image;  // allocs only: the planes, the EmbedBlocks' fixups and every tied head's
  KeptEmbedPlace place = KeptEmbedPlace::none;
  size_t stays_bytes = 0;   // carved or elsewhere: what the embedding's planes take where they stay (as far as known)
  int tied_heads = 0;       // HeadBlocks that read the moved planes through pointers of their own (a tied head)
};

// The device allocation (m->allocs or m->carved) holding p, as {base, bytes, carved}; {nullptr, 0, false}: none.
struct OwningAllocation {
  void* base = nullptr;
  size_t bytes = 0;
  bool carved = false;
};
OwningAllocation owning_allocation(const flyx_bmodel* m, const void* p) {
  const auto* q = static_cast<const uint8_t*>(p);
  auto within = [q](const void* base, size_t n) {
    const auto* b = static_cast<const uint8_t*>(base);
    return q >= b && q < b + n;
  };
  if (auto it = m->allocs.find(const_cast<void*>(p)); it != m->allocs.end()) return {it->first, it->second, false};
  if (auto it = m->carved.find(const_cast<void*>(p)); it != m->carved.end()) return {it->first, it->second, true};
  for (const auto& [base, n] : m->allocs)
    if (within(base, n)) return {base, n, false};
  for (const auto& [base, n] : m->carved)
    if (within(base, n)) return {base, n, true};
  return {};
}

// The planes of the EmbedBlocks among `blocks` that the layer ring does not hold, and where they are (KeptEmbedPlace).
// Only an embedding whose every plane is in m->allocs moves: one carved or elsewhere plane keeps all of them where they
// are, never half an embedding in the object.  A tied head's pointers into the moved planes (WeightLoader's memo hands
// a head kept beside the embedding the embedding's own matrix: loader.h DenseCache) move with them, so the head reads
// the embedding wherever the object binds it; probe_head_image leaves those pointers out of the head's object.
KeptEmbedProbe probe_kept_embed(flyx_bmodel* m, std::span<const int> blocks) {
  KeptEmbedProbe out;
  struct Ref {
    const void* p;
    std::function<void(uint8_t*)> set;
  };
  std::vector<Ref> refs;
  for (int bi : blocks) {
    if (bi < 0 || size_t(bi) >= m->blocks.size()) continue;
    auto* e = std::get_if<EmbedBlock>(&m->blocks[size_t(bi)]);
    if (!e) continue;
    out.image.blocks.push_back(bi);
    if (e->table) refs.push_back({e->table, [e](uint8_t* p) { e->table = reinterpret_cast<bf16*>(p); }});
    if (e->blk.data) refs.push_back({e->blk.data, [e](uint8_t* p) { e->blk.data = p; }});
    if (e->blk.scales)
      refs.push_back({e->blk.scales, [e](uint8_t* p) { e->blk.scales = reinterpret_cast<const uint16_t*>(p); }});
    if (e->blk.e8) refs.push_back({e->blk.e8, [e](uint8_t* p) { e->blk.e8 = p; }});
    if (e->norm.w) refs.push_back({e->norm.w, [e](uint8_t* p) { e->norm.w = reinterpret_cast<float*>(p); }});
  }
  if (refs.empty()) return out;

  std::vector<OwningAllocation> owners;
  owners.reserve(refs.size());
  bool any_carved = false, any_elsewhere = false;
  std::unordered_set<const void*> counted;
  for (const Ref& r : refs) {
    const OwningAllocation a = owning_allocation(m, r.p);
    owners.push_back(a);
    if (!a.base) {
      any_elsewhere = true;
      continue;
    }
    any_carved = any_carved || a.carved;
    if (counted.insert(a.base).second) out.stays_bytes += a.bytes;
  }
  if (any_carved || any_elsewhere) {
    out.place = any_carved ? KeptEmbedPlace::carved : KeptEmbedPlace::elsewhere;
    out.image = DrafterImageProbe{};
    return out;
  }
  out.place = KeptEmbedPlace::allocs;
  out.stays_bytes = 0;

  std::unordered_map<const void*, size_t> off_of;  // allocation base -> its plane's offset in the image
  auto plane_of = [&](const OwningAllocation& a) {
    auto it = off_of.find(a.base);
    if (it != off_of.end()) return it->second;
    const size_t off = (out.image.total_bytes + 255) & ~size_t(255);
    out.image.total_bytes = off + a.bytes;
    out.image.planes.push_back({a.base, off, a.bytes});
    off_of.emplace(a.base, off);
    return off;
  };
  for (size_t i = 0; i < refs.size(); ++i) {
    const size_t off = plane_of(owners[i]);
    const size_t within = size_t(static_cast<const uint8_t*>(refs[i].p) - static_cast<const uint8_t*>(owners[i].base));
    out.image.fixups.push_back({off + within, std::move(refs[i].set)});
  }

  // A tied head's pointers into those planes (its own norm, adapters and draft copies are its own allocations).
  auto in_planes = [&](const void* p, size_t* image_off) {
    if (!p) return false;
    const auto* q = static_cast<const uint8_t*>(p);
    for (const DrafterPlaneCopy& pl : out.image.planes) {
      const auto* b = static_cast<const uint8_t*>(pl.src);
      if (q >= b && q < b + pl.bytes) {
        *image_off = pl.offset + size_t(q - b);
        return true;
      }
    }
    return false;
  };
  for (Block& blk : m->blocks) {
    auto* h = std::get_if<HeadBlock>(&blk);
    if (!h) continue;
    bool tied = false;
    size_t off = 0;
    if (in_planes(h->w, &off)) {
      out.image.fixups.push_back({off, [h](uint8_t* p) { h->w = reinterpret_cast<bf16*>(p); }});
      tied = true;
    }
    if (in_planes(h->wb.data, &off)) {
      out.image.fixups.push_back({off, [h](uint8_t* p) { h->wb.data = p; }});
      tied = true;
    }
    if (in_planes(h->wb.scales, &off)) {
      out.image.fixups.push_back({off, [h](uint8_t* p) { h->wb.scales = reinterpret_cast<const uint16_t*>(p); }});
      tied = true;
    }
    if (in_planes(h->wb.e8, &off)) {
      out.image.fixups.push_back({off, [h](uint8_t* p) { h->wb.e8 = p; }});
      tied = true;
    }
    out.tied_heads += tied ? 1 : 0;
  }
  // EAGLE-4 scores its candidates with a head matrix of its own pointer (Eagle4Block::head): a tied model's is the
  // embedding's table.
  for (Block& blk : m->blocks) {
    auto* g = std::get_if<Eagle4Block>(&blk);
    size_t off = 0;
    if (g && in_planes(g->head, &off)) {
      out.image.fixups.push_back({off, [g](uint8_t* p) { g->head = reinterpret_cast<const bf16*>(p); }});
      ++out.tied_heads;
    }
  }
  return out;
}

#ifdef FLYX_TEST_LEGACY_BIND
// A dense, embedding or head object's packed image over its weight layers' blocks: what the layer ring holds of them
// at [0, ring.total_bytes), then the planes a drafter kept out of the ring, at [kept_base, total):
//   - the head object's: the standalone HeadBlock allocations a head kept out of the ring (a drafter's `keep(head)`,
//     head_fp8) left in m->allocs.  output_hc's COLLAPSE is the head layer's (weight_layers()) and stays in the ring
//     whoever keeps the head, so a head object may hold both.
//   - the embed object's: a kept embedding's planes (probe_kept_embed), only where the ring holds none of it.  Where
//     they are carved or elsewhere (embed_place) the object holds nothing and the embedding stays.
struct ObjectImage {
  LayerRing::PagedImageCopy ring;
  DrafterImageProbe kept;
  size_t kept_base = 0, total = 0;
  KeptEmbedPlace embed_place = KeptEmbedPlace::none;
  size_t embed_stays_bytes = 0;
  int tied_heads = 0;
};

ObjectImage probe_object_image(flyx_bmodel* m, const LayerRing& ring, ObjectClass kind, std::span<const int> blocks,
                               cudaStream_t stream) {
  ObjectImage out;
  out.ring = ring.extract_blocks_for_paged(m, blocks, nullptr, 0, stream);
  if (kind == ObjectClass::head_weights) out.kept = probe_head_image(m, blocks);
  if (kind == ObjectClass::embed_weights && out.ring.total_bytes == 0) {
    KeptEmbedProbe e = probe_kept_embed(m, blocks);
    out.embed_place = e.place;
    out.embed_stays_bytes = e.stays_bytes;
    out.tied_heads = e.tied_heads;
    out.kept = std::move(e.image);
  }
  out.kept_base = out.kept.total_bytes ? checkpoint_align(out.ring.total_bytes) : out.ring.total_bytes;
  out.total = out.kept_base + out.kept.total_bytes;
  return out;
}

#endif
// Whether a drafter block reads embedding block `embed` (its `embed` names it), and whether in its prefill context too
// (mtp_context, eagle4_context and dv_context gather its rows; the others read it in draft rounds only).
struct EmbedDrafterReaders {
  bool rounds = false, context = false;
};
EmbedDrafterReaders embed_drafter_readers(const flyx_bmodel* m, int embed) {
  EmbedDrafterReaders out;
  if (embed < 0) return out;
  for (const Block& blk : m->blocks) {
    std::visit(
        [&](const auto& b) {
          using B = std::decay_t<decltype(b)>;
          if constexpr (requires { b.embed; }) {
            if constexpr (std::is_same_v<std::decay_t<decltype(b.embed)>, int>) {
              if (b.embed != embed) return;
              out.rounds = true;
              if constexpr (std::is_same_v<B, MtpBlock> || std::is_same_v<B, Eagle4Block> ||
                            std::is_same_v<B, DvBlock>)
                out.context = true;
            }
          }
        },
        blk);
  }
  return out;
}

}  // namespace

int paged_mtp_part_block(const flyx_bmodel* m) { return mtp_part_block(m); }

// A layout class's paged gather rates from the load-time probe (ms; measure_paged_gather): per cold expert saved by
// gathering it rather than reading it in place, and the gather's fixed cost a layer visit, for single-row rounds and
// rounds of multi_rows rows.  Zero saving: not measured, refused (refusal) or not paying, and never enabled.
struct PagedGatherRates {
  double r1_overhead = 0.0, r1_save = 0.0, multi_overhead = 0.0, multi_save = 0.0;
  int multi_rows = 8;
  bool probed = false;
  const char* refusal = nullptr;  // a static string
};

// The decode expert profile's recording once the planes moved here (profile_request_boundary): ExpertAddressSpace's
// request boundaries stop at the migration, and its v2 file goes on taking a user request's decode routes from the
// paged route_histogram's decode half, read in one batch when the first open request begins and when the last ends.
struct PagedProfileRecorder {
  std::unordered_map<int, std::pair<int, int>> weights_by_phys;  // migrated layer -> its histogram's key there
  std::mutex mu;
  std::vector<const void*> open;  // the sequences whose request is open (began after the migration)
  // The window's start: each expert layer's decode half and the counter it was read from (a rebound one starts over).
  std::vector<std::vector<uint32_t>> base;
  std::vector<const uint32_t*> base_hist;
  uint32_t* pinned = nullptr;
  size_t pinned_cap = 0;
  bool failed = false;  // a read failed: no more recording for this model, its requests untouched
  ~PagedProfileRecorder() {
    if (pinned) (void)cudaFreeHost(pinned);
  }
};

struct PagedWeightsState {
  bool migrated = false;
  bool from_test = false;
  bool from_skeleton = false;
  int device = 0;
  size_t host_granule = 0;
  size_t n_weight_layers = 0;
  cudaStream_t copy_stream = nullptr;
  std::vector<DenseObject> dense_objs;
  std::vector<ExpertLayer> expert_layers;
  std::unordered_map<int, size_t> block_to_dense;     // block index -> dense_objs index
  std::unordered_map<int, size_t> phys_to_dense;      // physical layer -> dense_objs index
  std::unordered_map<int, size_t> phys_to_expert;     // physical layer -> expert_layers index
  int embed_obj_idx = -1;
  int head_obj_idx = -1;
  // The embedding a drafter kept out of the layer ring (probe_kept_embed).  Moved (embed_kept): its object holds it,
  // and tied heads (embed_tied_heads) and drafters (embed_drafters) read it outside the embed step through the
  // pointers its fixups set, so a reader step checks the object is readable there (bind_embed_for_reader).  Stayed
  // (embed_in_place_tid >= 0): its planes are where the load put them (embed_in_place_place, embed_in_place_bytes),
  // the object holds none of them, and no plan may stream it (refuse_streamed_in_place_embed).
  bool embed_kept = false;
  int embed_block = -1;
  int embed_tied_heads = 0;
  EmbedDrafterReaders embed_drafters;
  int embed_in_place_tid = -1;
  KeptEmbedPlace embed_in_place_place = KeptEmbedPlace::none;
  size_t embed_in_place_bytes = 0;
  std::vector<int> drafter_obj_idx;  // dense_objs index of each migrated drafter_weights part
  std::unordered_map<int, size_t> resident_populated; // table id -> logical_bytes already populated in VRAM (M4)
  // Last committed decode (phase 1) baseline pointer signature: avoids bumping m->opened_epoch (and re-capturing
  // identical decode CUDA graphs) when bouncing decode -> prefill -> identical decode across requests.
  bool has_decode_sig = false;
  bool initial_high_zone_populated = false;
  std::vector<uint8_t*> last_decode_dense_bases;
  std::vector<std::vector<const uint8_t*>> last_decode_expert_bases;
  std::vector<std::vector<uint8_t>> last_decode_expert_resident;
  std::vector<std::vector<uint8_t>> last_decode_expert_cpu_ok;
  std::vector<uint8_t> last_decode_expert_gather;
  bool paged_gather_measured = false;
  double r1_gather_overhead = 0.0;
  double r1_gather_save_per_cold = 0.0;
  double multi_gather_overhead = 0.0;
  double multi_gather_save_per_cold = 0.0;
  int multi_gather_probe_rows = 8;
  // The separately stored gate/up layers' rates (paged_separate_gather.h); the fields above are gate|up's.
  PagedGatherRates sep_gather;
  // update_paged_gather_flags has priced the layers for a decode plan: their paged_gather_r1/multi flags are the
  // decision a later session's reserve takes (max_paged_gather_rows), not the measured rates again.
  bool gather_flags_published = false;
  // Decode rounds' staging of routed pageable expert groups (pageable_stage.h): sized by the decode publish that
  // binds them (hold_pageable_stage) and given back before every executable publish (release_pageable_stage), so it is
  // held only while a plan that priced it is bound.  flyx_bmodel::pageable_stage_bytes mirrors its size.
  uint8_t* pageable_decode_buf = nullptr;
  size_t pageable_decode_buf_bytes = 0;
  size_t pageable_stage_planned = 0;  // what the bound plan's rounds take: take_pageable_stage holds it
  size_t last_retier_moves = 0;
  size_t last_retier_bytes = 0;
  double last_retier_ms = 0.0;

  // Tail-of-pass async decode-resident weight preload state.
  std::vector<TailPreloadItem> tail_schedule;
  size_t tail_cursor = 0;
  size_t tail_total_decode_only_bytes = 0;
  size_t tail_scheduled_bytes = 0;
  size_t tail_headroom_bytes = 0;
  size_t tail_preloaded_bytes = 0;
  std::vector<int> tail_pinned_tids;
  flyx_bmodel* tail_owner = nullptr;
  flyx_bmodel* owner_model = nullptr;
  HybridPool* workers() const { return owner_model ? owner_model->cpu_workers() : nullptr; }
  // prepare_cpu_cold_experts started the workers before load_plan: the next bind registers the host slabs load_plan
  // left them to read.
  bool hybrid_planes_pending = false;
  PagedProfileRecorder profile;
  std::mutex tail_mu;
  std::condition_variable tail_cv;
  std::condition_variable tail_done_cv;
  std::deque<TailCopyJob> tail_queue;
  std::vector<TailCompleted> tail_completed;
  size_t tail_inflight = 0;
  bool tail_stop = false;
  bool tail_running = false;
  std::atomic<bool> tail_flush{false};
  std::atomic<bool> tail_cancel{false};
  std::atomic<bool> tail_stop_low_zone{false};
  std::vector<cudaEvent_t> tail_step_events;
  std::vector<uint8_t> tail_step_needs_event;
  std::vector<cudaEvent_t> tail_wb_events;
  std::vector<uint8_t> tail_wb_needs_event;
  cudaEvent_t tail_pace_ev[2] = {};
  cudaStream_t hist_stream = nullptr;
  uint32_t* host_hist_pinned = nullptr;
  size_t host_hist_cap = 0;
  std::vector<size_t> hist_offsets;
  std::vector<uint8_t> hist_valid;
  bool hist_cached_for_gather = false;
  std::exception_ptr tail_err;
  std::thread tail_thread;

  void stop_tail_worker() noexcept {
    if (!tail_running) return;
    tail_cancel.store(true, std::memory_order_release);
    tail_flush.store(true, std::memory_order_release);
    {
      std::lock_guard<std::mutex> lk(tail_mu);
      tail_stop = true;
    }
    tail_cv.notify_all();
    if (tail_thread.joinable()) tail_thread.join();
    tail_running = false;
    tail_stop = false;
    tail_queue.clear();
    tail_completed.clear();
    tail_inflight = 0;
    tail_err = nullptr;
  }

  ~PagedWeightsState() {
    stop_tail_worker();
    if (auto* pool = workers()) {
      pool->quiesce();
      pool->clear_planes();
      if (owner_model->cpu_execution) owner_model->cpu_execution->stop();
    }
    if (pageable_decode_buf) {
      (void)cudaFree(pageable_decode_buf);
      pageable_decode_buf = nullptr;
      pageable_decode_buf_bytes = 0;
    }
    if (copy_stream) {
      (void)cudaStreamSynchronize(copy_stream);
      (void)cudaStreamDestroy(copy_stream);
    }
    if (hist_stream) {
      (void)cudaStreamSynchronize(hist_stream);
      (void)cudaStreamDestroy(hist_stream);
    }
    if (host_hist_pinned) {
      (void)cudaFreeHost(host_hist_pinned);
      host_hist_pinned = nullptr;
    }
    for (cudaEvent_t ev : tail_step_events) {
      if (ev) (void)cudaEventDestroy(ev);
    }
    for (cudaEvent_t ev : tail_wb_events) {
      if (ev) (void)cudaEventDestroy(ev);
    }
    for (int i = 0; i < 2; ++i) {
      if (tail_pace_ev[i]) (void)cudaEventDestroy(tail_pace_ev[i]);
    }
  }
};

namespace {
// Holds exactly `bytes` of pageable expert stage (none: 0).  The caller holds residency_mu exclusive (a publish) or,
// for a round's growth, its sequence's stream is synchronized: cudaFree waits for any kernel still reading the old one.
// The old buffer goes first, so a refused allocation leaves none (a round then grows it again or fails as before).
void hold_pageable_stage(flyx_bmodel* m, PagedWeightsState& st, size_t bytes) {
  if (st.pageable_decode_buf_bytes == bytes && (bytes == 0 || st.pageable_decode_buf)) return;
  if (st.pageable_decode_buf) {
    CK(cudaFree(st.pageable_decode_buf));
    st.pageable_decode_buf = nullptr;
  }
  st.pageable_decode_buf_bytes = 0;
  m->pageable_stage_bytes.store(0, std::memory_order_relaxed);
  if (bytes == 0) return;
  // device_malloc: never past the free memory less its floor (on Windows the driver would place it in host memory),
  // a refusal throws OutOfDeviceMemory like any other device allocation the plan did not fit.
  st.pageable_decode_buf = static_cast<uint8_t*>(device_malloc(bytes));
  st.pageable_decode_buf_bytes = bytes;
  m->pageable_stage_bytes.store(bytes, std::memory_order_relaxed);
}

void sync_hybrid_planes_quiesced(PagedWeightsState& st, const ObjectTable& tbl) {
  if (!st.workers()) return;
  st.workers()->clear_planes();
  tbl.for_each_readable_expert_host_run([&](const uint8_t* base, size_t bytes) {
    if (base && bytes > 0) st.workers()->register_readable_slab(base, bytes);
  });
}

// What the CPU can run of expert layer `li`'s cold experts, by shape, dtype and activation alone (no worker, scratch
// or measurement): the one rule the pool's layer slots, cold_layer_caps (ABI 112) and set_resource_plan's check all
// read.  gate_up: the CPU computes their gate|up; whole: also the activation and down; why: the first condition that
// failed.  Where the layer can, adds what its scratch needs to *scratch, *max_K and *max_N (each optional).
struct ColdCpuLayerFit {
  bool gate_up = false;
  bool whole = false;
  const char* why = "";
};
int cold_cpu_mat_dtype(const ExpertMat& mat, ExpertMatPlanes planes, int rounds) {
  if (planes.blk_data) return mat.blk.q8 ? mat.blk.dtype : 0;
  if (planes.q && planes.s)
    return rounds == kNvfp4RoundsQ8 ? FLYX_DT_GGML_NVFP4 : rounds == kNvfp4RoundsVec ? FLYX_DT_NVFP4 : 0;
  return 0;
}
ColdCpuLayerFit cold_cpu_projection_fit(const flyx_bmodel* m, const MoeBlock& moe, const PagedGroupLayout& lo,
                                        HybridScratchShape* scratch, int* max_K, int* max_N) {
  ColdCpuLayerFit fit;
  const int rounds = nvfp4_rounds_of(m->opt.kernels);
  const bool base_act = (moe.act.kind == FLYX_MOE_SWIGLU || moe.act.kind == FLYX_MOE_SITU);
  const auto gu = lo.described ? lo.gu_planes : ExpertMatPlanes::of(lo.gu_template);
  const auto dn = lo.described ? lo.dn_planes : ExpertMatPlanes::of(lo.dn_template);
  const int gu_dt = cold_cpu_mat_dtype(lo.gu_template, gu, rounds);
  const int align = cold_split_block_align(gu_dt);
  if (!base_act || moe.act.bias) {
    fit.why = "its activation is neither SwiGLU nor SiTU without a bias";
    return fit;
  }
  if (!cold_split_dot_type(gu_dt) || align <= 0 || (moe.hidden % align) != 0 || moe.hidden > kColdSplitMaxK) {
    fit.why = "its gate|up dtype or hidden width has no CPU dot";
    return fit;
  }
  int up_dt = 0;
  if (moe.separate_gate_up) {
    if (!lo.separate || lo.gu_template.N != moe.inter || lo.up_template.N != moe.inter) {
      fit.why = "its separate gate and up layout does not match inter width";
      return fit;
    }
    const auto up = lo.described ? lo.up_planes : ExpertMatPlanes::of(lo.up_template);
    up_dt = cold_cpu_mat_dtype(lo.up_template, up, rounds);
    const int up_align = cold_split_block_align(up_dt);
    if (!cold_split_dot_type(up_dt) || up_align <= 0 || (moe.hidden % up_align) != 0 ||
        cold_split_f32_input(up_dt) != cold_split_f32_input(gu_dt)) {
      fit.why = "its separate up dtype has no matching CPU dot";
      return fit;
    }
    // Paged separate rounds run through ExpertGroupTable Q8 dp4a kernels (sep_table): refuse float32-input vec mode.
    if (cold_split_f32_input(gu_dt)) {
      fit.why = "its separate gate and up require 8-bit round staging";
      return fit;
    }
  }
  fit.gate_up = true;
  const int gu_N = moe.separate_gate_up ? 2 * lo.gu_template.N : lo.gu_template.N;
  if (max_K) *max_K = std::max(*max_K, moe.hidden);
  if (max_N) *max_N = std::max(*max_N, gu_N);
  if (scratch) {
    auto track_gu = [&](int dt) {
      if (cold_split_f32_input(dt)) {
        scratch->need_f32 = true;
      } else {
        scratch->need_q8 = true;
        if (dt == FLYX_DT_GGML_Q4_K) scratch->need_f32 = true;
      }
      if (dt != FLYX_DT_GGML_Q8_0 && dt != FLYX_DT_GGML_NVFP4) {
        scratch->worker_K = std::max(scratch->worker_K, moe.hidden);
      }
    };
    scratch->max_K = std::max(scratch->max_K, moe.hidden);
    track_gu(gu_dt);
    if (moe.separate_gate_up) track_gu(up_dt);
  }
  const int dn_dt = cold_cpu_mat_dtype(lo.dn_template, dn, rounds);
  const int dn_align = cold_split_block_align(dn_dt);
  const bool dn_nvfp4 = !dn.blk_data && dn.q && dn.s && rounds == kNvfp4RoundsQ8;
  if (!moe.down_b && !cold_split_f32_input(gu_dt) && (!moe.separate_gate_up || up_dt == gu_dt) &&
      gu_N == 2 * moe.inter && moe.inter > 0 && cold_hybrid_down_type(dn_dt) &&
      (dn_nvfp4 || (dn.blk_data && lo.dn_template.blk.q8)) && dn_align > 0 && (moe.inter % dn_align) == 0 &&
      moe.inter <= kColdSplitMaxK) {
    fit.whole = true;
    if (max_N) *max_N = std::max(*max_N, lo.dn_template.N);
    if (scratch) {
      scratch->max_down_I = std::max(scratch->max_down_I, moe.inter);
      if (dn_dt != FLYX_DT_GGML_Q8_0 && dn_dt != FLYX_DT_GGML_NVFP4) {
        scratch->worker_K = std::max(scratch->worker_K, moe.inter);
      }
    }
  }
  return fit;
}

ColdCpuLayerFit cold_cpu_layer_fit(const flyx_bmodel* m, const PagedWeightsState& st, size_t li,
                                   HybridScratchShape* scratch = nullptr, int* max_K = nullptr, int* max_N = nullptr) {
  ColdCpuLayerFit fit;
  if (!m || !m->cpu_dispatch()) {
    fit.why = "no CPU dispatcher";
    return fit;
  }
  if (li >= st.expert_layers.size() || int(li) >= kHybridSlots / 2) {
    fit.why = "past the CPU workers' layer slots";
    return fit;
  }
  const auto& el = st.expert_layers[li];
  if (el.moe_blocks.empty() || el.group_experts <= 0) {
    fit.why = "no paged expert groups";
    return fit;
  }
  const auto& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
  return cold_cpu_projection_fit(m, moe, el.layout, scratch, max_K, max_N);
}

// The paged CPU cold-expert workers and their scratch, built once for every layer cold_cpu_layer_fit admits.  True
// once a pool is attached (this call's or an earlier one's).  False, with *why, where no layer is admitted or the
// workers or their scratch cannot start: then nothing on `st` or the model changes.
bool ensure_paged_hybrid_pool(flyx_bmodel* m, PagedWeightsState& st, std::string* why = nullptr) {
  if (st.workers()) return true;
  if (!m || !m->cpu_dispatch() || st.expert_layers.empty()) {
    if (why) *why = "no paged expert layer is bound";
    return false;
  }
  HybridScratchShape scratch_shape{};
  int max_K = 0, max_N = 0, eligible = 0;
  bool any_down = false;
  std::vector<uint8_t> layer_ok(st.expert_layers.size(), 0);
  std::vector<uint8_t> layer_down(st.expert_layers.size(), 0);
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const ColdCpuLayerFit fit = cold_cpu_layer_fit(m, st, li, &scratch_shape, &max_K, &max_N);
    if (!fit.gate_up) continue;
    layer_ok[li] = 1;
    ++eligible;
    if (fit.whole) {
      layer_down[li] = 1;
      any_down = true;
    }
  }
  if (eligible == 0) {
    if (why) *why = "no layer's cold experts can run on the CPU";
    return false;
  }

  const CpuIsa widest = cold_fast_isa();
  const CpuIsa isa = m->opt.expert_simd >= 512 ? widest
                     : m->opt.expert_simd >= 256 ? std::min(widest, CpuIsa::avx2)
                                                 : CpuIsa::scalar;
  const int threads =
      m->opt.expert_hybrid_threads > 0 ? m->opt.expert_hybrid_threads : hybrid_pool_threads(m->opt);
  std::unique_ptr<HybridPool> pool;
  try {
    pool = std::make_unique<HybridPool>(threads, isa);
  } catch (const std::exception& e) {
    if (m->verbose) {
      std::fprintf(stderr, "flyx-cuda: paged object-level CPU cold experts could not start (%s)\n", e.what());
    }
    if (why) *why = std::string("the CPU workers could not start (") + e.what() + ")";
    return false;
  }
  if (!pool->reserve_scratch(scratch_shape)) {
    if (why) *why = "the CPU workers' scratch could not be reserved";
    return false;
  }
  st.owner_model = m;
  if (any_down && !pool->reserve_whole(scratch_shape.max_down_I)) {
    any_down = false;
    std::fill(layer_down.begin(), layer_down.end(), uint8_t(0));
  }
  // Deterministic paged CPU cold-expert execution: never run timing-dependent HybridPool::tune() (which varies
  // CPU/GPU split by wall-clock race and violates Gate 4 determinism across runs and batch widths). Pass share=nullptr
  // so the fixed take is the cap. The routed policy can reduce it using this visit's actual row counts.
  if (any_down) {
    pool->set_mode(1, true);
    pool->set_mode(kHybridTakeWideRows, true);
  }
  if (!m->cpu_execution) m->cpu_execution = std::make_unique<CpuExecution>();
  m->cpu_execution->attach(std::move(pool), any_down, max_K, max_N);
  if (m->paged) sync_hybrid_planes_quiesced(st, m->paged->objects());

  const HybridTake full_take = hybrid_share_take(1000);
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    if (!layer_ok[li]) continue;
    for (int blk : st.expert_layers[li].moe_blocks) {
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
      moe.paged_hybrid_ready = true;
      moe.paged_hybrid_down = (layer_down[li] != 0);
      moe.paged_hybrid_take[0] = full_take;
      moe.paged_hybrid_take[1] = full_take;
      moe.paged_hybrid_pays = nullptr;
      moe.paged_hybrid_share = nullptr;
      moe.paged_hybrid_index = int(li);
    }
  }
  if (m->verbose) {
    std::fprintf(stderr,
                 "flyx-cuda: paged object-level CPU cold experts active: %d workers (isa=%d), %d/%zu layers "
                 "(whole_pair=%d)\n",
                 m->cpu_workers()->threads(), int(isa), eligible, st.expert_layers.size(), int(any_down));
  }
  return true;
}

// The layout class of a paged expert layer, as its gather runs (layers.cpp): gate|up stacked (the grouped dp4a
// branch) or stored apart (paged_separate_gather.h).  Each class is probed, priced and enabled on its own rates.
bool layer_separate(const flyx_bmodel* m, const ExpertLayer& el) {
  return !el.moe_blocks.empty() && std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]).separate_gate_up;
}

// A separately stored layer as the probe runs it: the block's own (paged_separate_layer), on the layer's tables.
PagedSeparateLayer probe_separate_layer(const ExpertLayer& el, const MoeBlock& moe) {
  PagedSeparateLayer l = paged_separate_layer(moe);
  l.group_bases = el.dev_bases;
  l.group_hosts = el.dev_hosts;
  l.resident = el.dev_resident;
  l.group_experts = el.group_experts;
  return l;
}

// The rows of gather scratch a layer of either class would read for `pairs` pairs, and the bytes the sequences
// reserve for them (state.cpp alloc_rows: mapped_experts().gather_bytes): a layer whose copies do not fit there is
// refused by the flags as by the round, never enabled to run direct.
bool separate_gather_fits(const flyx_bmodel* m, const PagedSeparateLayer& l, int pairs) {
  const size_t avail = paged_gather_bytes(m, pairs);
  return avail > 0 && paged_separate_gather_bytes(l, pairs) <= avail;
}

void probe_gather_class(flyx_bmodel* m, const ExpertLayer& el, const MoeBlock& moe,
                        const std::vector<int>& dev_ids, const std::vector<int>& host_ids, bool separate,
                        PagedGatherRates* out) {
  *out = {};
  out->probed = true;
  const char* cls = separate ? "separate" : "gate|up";
  const int E = el.n_experts, K = std::max(el.top_k, 1), H = moe.hidden, I = moe.inter;
  int R_multi = std::min(8, std::min(FLYX_MAX_ROWS, std::min(E, kGatherPlanPairs) / K));
  if (R_multi < 2) R_multi = 1;
  const PagedSeparateLayer sep = separate ? probe_separate_layer(el, moe) : PagedSeparateLayer{};

  auto gathered_bytes_for = [&](int pairs) -> size_t {
    if (separate) return paged_separate_gather_bytes(sep, pairs);
    const size_t gu_sz = checkpoint_align(size_mul(el.layout.gu_data_stride, size_t(pairs))) +
                         checkpoint_align(size_mul(el.layout.gu_scales_stride, size_t(pairs))) +
                         (el.layout.has_rs ? checkpoint_align(size_mul(sizeof(float), size_t(pairs))) : 0);
    const size_t dn_sz = checkpoint_align(size_mul(el.layout.dn_data_stride, size_t(pairs))) +
                         checkpoint_align(size_mul(el.layout.dn_scales_stride, size_t(pairs))) +
                         (el.layout.has_rs ? checkpoint_align(size_mul(sizeof(float), size_t(pairs))) : 0);
    return std::max(gu_sz, dn_sz);
  };

  size_t free_vram = 0, total_vram = 0;
  if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
    while (R_multi > 1) {
      const size_t need = gathered_bytes_for(R_multi * K) + (32ull << 20);
      if (free_vram >= need + (128ull << 20)) break;
      R_multi = (R_multi > 4) ? 4 : 1;
    }
    if (free_vram < gathered_bytes_for(R_multi * K) + (96ull << 20)) {
      out->refusal = "free VRAM below the probe's scratch";
      if (m->verbose)
        std::fprintf(stderr, "flyx-cuda: paged gather probe skipped (class=%s L%d: %s)\n", cls, el.physical_layer,
                     out->refusal);
      return;
    }
  }

  const int max_R = std::max(1, R_multi);
  const int max_M = max_R * K;
  uint8_t* slab = nullptr;
  cudaStream_t pst = nullptr;
  SideStream gs{};
  cudaEvent_t gather_gate = nullptr, ev0 = nullptr, ev1 = nullptr;

  try {
    MoeScratch sc{};
    sc.chunk_rows = max_R;
    sc.max_experts = E;
    sc.max_top_k = K;
    const size_t gu_or_down = std::max(size_t(2) * size_t(I), size_t(H));
    sc.stage_elems = size_t(max_M) * size_t(std::max(H, I));
    // Pack all 15 probe buffers into one single 256B-aligned cudaMalloc to avoid ~25 ms WDDM alloc/free churn.
    auto a256 = [](size_t n) { return (std::max<size_t>(n, 16) + 255u) & ~size_t(255u); };
    const size_t sz_pairs = a256(size_t(max_M) * sizeof(int));
    const size_t sz_tasks = a256(size_t(std::max(max_M, 256)) * sizeof(MoeTask));
    const size_t sz_down = a256(size_t(max_M) * gu_or_down * sizeof(float));
    const size_t sz_ntasks = a256(sizeof(int));
    const size_t sz_staged = a256(sc.stage_elems * sizeof(bf16));
    const size_t sz_q8d = a256(((sc.stage_elems + 31) / 32) * sizeof(float));
    const size_t sz_q8s = a256(((sc.stage_elems + 15) / 16) * sizeof(float));
    const size_t sz_x = a256(size_t(max_R) * size_t(H) * sizeof(float));
    const size_t sz_act = a256(size_t(max_M) * size_t(I) * sizeof(float));
    const size_t sz_y = a256(size_t(max_R) * size_t(H) * sizeof(float));
    const size_t sz_ids = a256(size_t(max_M) * sizeof(int));
    const size_t sz_weights = a256(size_t(max_M) * sizeof(float));
    const size_t sz_gids = a256(size_t(max_M) * sizeof(int));
    const size_t sz_gslot = a256(size_t(max_M) * sizeof(int));
    const size_t sz_gath = a256(gathered_bytes_for(max_M));
    const size_t total_slab = sz_pairs + sz_tasks + sz_down + sz_ntasks + sz_staged + sz_q8d + sz_q8s + sz_x +
                              sz_act + sz_y + sz_ids + sz_weights + sz_gids + sz_gslot + sz_gath;
    CK(cudaMalloc(&slab, total_slab));
    size_t off = 0;
    auto take = [&](size_t sz) -> void* {
      uint8_t* p = slab + off;
      off += sz;
      return p;
    };
    sc.pairs = static_cast<int*>(take(sz_pairs));
    sc.tasks = static_cast<MoeTask*>(take(sz_tasks));
    sc.down_buf = static_cast<float*>(take(sz_down));
    sc.n_tasks = static_cast<int*>(take(sz_ntasks));
    auto* staged = static_cast<uint8_t*>(take(sz_staged));
    sc.q8_a = reinterpret_cast<int8_t*>(staged);
    sc.bf16_a = reinterpret_cast<bf16*>(staged);
    sc.q8_d = static_cast<float*>(take(sz_q8d));
    sc.q8_s = static_cast<float*>(take(sz_q8s));

    auto* x = static_cast<float*>(take(sz_x));
    auto* act = static_cast<float*>(take(sz_act));
    auto* y = static_cast<float*>(take(sz_y));
    auto* ids = static_cast<int*>(take(sz_ids));
    auto* weights = static_cast<float*>(take(sz_weights));
    auto* gather_ids = static_cast<int*>(take(sz_gids));
    auto* gather_slot = static_cast<int*>(take(sz_gslot));
    auto* gathered = static_cast<uint8_t*>(take(sz_gath));

    CK(cudaStreamCreateWithFlags(&pst, cudaStreamNonBlocking));
    create_side(&gs);
    CK(cudaEventCreateWithFlags(&gather_gate, cudaEventDisableTiming));
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    Launch L{pst, nullptr, &m->opt.kernels, nullptr, nullptr};

    // The shapes the class's rounds gather (the same predicate as the layer's round): a refused shape is not timed
    // and keeps a zero rate, so no layer of it is ever priced as gathering.
    if (separate) {
      if (const char* why = paged_separate_gather_refusal(sep, 1, &sc, L)) throw std::runtime_error(why);
    } else if (!moe_grouped_dp4a_takes(moe.gate_up, 1, K, H, &sc, L) ||
               !moe_grouped_dp4a_takes(moe.down, 1, K, I, &sc, L)) {
      throw std::runtime_error("not grouped dp4a");
    }

    std::vector<float> xh(size_t(max_R) * size_t(H));
    std::mt19937 rng(17);
    std::normal_distribution<float> dist(0.f, 1.f);
    for (float& v : xh) v = dist(rng);
    const std::vector<float> wh(size_t(max_M), 1.f / float(K));
    CK(cudaMemcpyAsync(x, xh.data(), xh.size() * sizeof(float), cudaMemcpyHostToDevice, pst));
    CK(cudaMemcpyAsync(weights, wh.data(), wh.size() * sizeof(float), cudaMemcpyHostToDevice, pst));

    const ExpertGroupTable gt_gu{el.dev_bases,          el.layout.gu_data_off, el.layout.gu_scales_off,
                                 el.layout.gu_rs_off,   el.group_experts,      int(el.layout.has_rs)};
    const ExpertGroupTable gt_dn{el.dev_bases,          el.layout.dn_data_off, el.layout.dn_scales_off,
                                 el.layout.dn_rs_off,   el.group_experts,      int(el.layout.has_rs)};
    const bool fused = moe_act_base(moe.act);

    auto make_copies = [&](const ExpertMat& tmpl, size_t data_off, size_t scales_off, size_t rs_off,
                           size_t data_stride, size_t scales_stride, int M, GroupedGatherPlanes* out_planes) {
      GroupedGatherPlanes& pl = *out_planes;
      pl = {};
      pl.group_experts = el.group_experts;
      const size_t scale_at = checkpoint_align(size_mul(data_stride, size_t(M)));
      const size_t gains_at = scale_at + checkpoint_align(size_mul(scales_stride, size_t(M)));
      auto add_plane = [&](auto& ptr, size_t g_off, size_t stride, size_t dst_off) {
        if (!ptr || !stride) return;
        const int blocks = int(std::min<size_t>(128, (stride + 2047) / 2048));
        pl.plane[pl.count++] = {el.dev_hosts, g_off, gathered + dst_off, stride, blocks};
        pl.blocks += blocks;
        ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(gathered + dst_off);
      };
      ExpertMat c = tmpl;
      c.n_experts = M;
      if (c.blk.data) c.blk.rows = M * c.N;
      add_plane(c.w, data_off, data_stride, 0);
      add_plane(c.q, data_off, data_stride, 0);
      add_plane(c.blk.data, data_off, data_stride, 0);
      add_plane(c.s, scales_off, scales_stride, scale_at);
      add_plane(c.blk.scales, scales_off, scales_stride, scale_at);
      if (el.layout.has_rs) add_plane(c.rs, rs_off, sizeof(float), gains_at);
      return c;
    };

    auto copy_beside = [&](const GroupedGatherPlanes& planes, int M, cudaEvent_t copied) {
      CK(cudaEventRecord(gs.fork, pst));
      CK(cudaStreamWaitEvent(gs.st, gs.fork, 0));
      gather_copy_grouped(planes, ids, gather_slot, M, gs.st);
      CK(cudaEventRecord(copied, gs.st));
    };

    // The separate class's rounds, direct and gathered, exactly as the layer runs them (paged_separate_gather.h).
    auto separate_round = [&](int R, bool use_gather) {
      PagedSeparateRound r;
      r.x = x;
      r.ids = ids;
      r.weights = weights;
      r.rows = R;
      r.gu = sc.down_buf;
      r.act = act;
      r.out = y;
      r.accumulate = false;
      r.sc = &sc;
      r.L = L;
      r.exact_situ = moe_situ_exact(L, R, moe.gate_up);
      r.gather_ids = gather_ids;
      r.gather_slot = gather_slot;
      r.gathered = gathered;
      r.gathered_bytes = sz_gath;
      r.side = gs;
      r.copied = gather_gate;
      if (use_gather) run_paged_separate_gather(sep, r);
      else run_paged_separate_direct(sep, r);
    };

    auto time_pair = [&](int R, int n_cold, double* d_med, double* g_med, double* diff_med) {
      const int M = R * K;
      GroupedGatherPlanes gate_planes, down_planes;
      const ExpertMat gate_copies = separate ? ExpertMat{}
                                             : make_copies(moe.gate_up, el.layout.gu_data_off,
                                                           el.layout.gu_scales_off, el.layout.gu_rs_off,
                                                           el.layout.gu_data_stride, el.layout.gu_scales_stride, M,
                                                           &gate_planes);
      const ExpertMat down_copies = separate ? ExpertMat{}
                                             : make_copies(moe.down, el.layout.dn_data_off, el.layout.dn_scales_off,
                                                           el.layout.dn_rs_off, el.layout.dn_data_stride,
                                                           el.layout.dn_scales_stride, M, &down_planes);
      auto run_once = [&](bool use_gather) -> double {
        CK(cudaEventRecord(ev0, pst));
        if (separate) {
          separate_round(R, use_gather);
        } else if (use_gather) {
          gather_plan(ids, M, el.dev_resident, E, M, gather_ids, gather_slot, pst);
          MoeStaged gu_staged = MoeStaged::none;
          MoeStaged dn_staged = MoeStaged::none;
          copy_beside(gate_planes, M, gather_gate);
          moe_bank_gate_up_grouped(x, H, moe.gate_up, gt_gu, gather_ids, R, K, I, H, moe.act, fused,
                                   fused ? act : sc.down_buf, fused ? I : 2 * I, &sc, L, false, nullptr,
                                   BankRange{0, E, &gu_staged});
          CK(cudaStreamWaitEvent(pst, gather_gate, 0));
          moe_bank_gate_up(x, H, gate_copies, gather_ids, R, K, I, H, moe.act, fused, fused ? act : sc.down_buf,
                           fused ? I : 2 * I, &sc, L, /*q8_ready=*/true, nullptr, BankRange{E, M, &gu_staged});
          copy_beside(down_planes, M, gs.join);
          if (!fused)
            moe_act_rows(sc.down_buf, 2 * I, I, moe.act, gather_ids, act, I, M, pst,
                         moe_situ_exact(L, R, moe.gate_up));
          moe_bank_down_grouped(act, I, moe.down, gt_dn, gather_ids, weights, R, K, H, I, y, H, false, &sc, L, nullptr,
                                0, {BankRange{0, E, &dn_staged}, true}, false);
          CK(cudaStreamWaitEvent(pst, gs.join, 0));
          moe_bank_down(act, I, down_copies, gather_ids, weights, R, K, H, I, y, H, false, &sc, L, nullptr, 0,
                        {BankRange{E, M, &dn_staged}, true}, nullptr, /*q8_ready=*/true);
          moe_sum_slots(sc.down_buf, weights, R, K, H, y, false, pst);
        } else {
          const int grouped = moe_bank_gate_up_grouped(x, H, moe.gate_up, gt_gu, ids, R, K, I, H, moe.act, fused,
                                                       fused ? act : sc.down_buf, fused ? I : 2 * I, &sc, L, false,
                                                       nullptr, BankRange{});
          if (!fused)
            moe_act_rows(sc.down_buf, 2 * I, I, moe.act, ids, act, I, M, pst, moe_situ_exact(L, R, moe.gate_up));
          moe_bank_down_grouped(act, I, moe.down, gt_dn, ids, weights, R, K, H, I, y, H, false, &sc, L, nullptr,
                                grouped, {BankRange{}, false}, false);
        }
        CK(cudaEventRecord(ev1, pst));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        return double(ms);
      };
      constexpr int kWarmup = 1;
      constexpr int kReps = 3;
      std::vector<double> d_samples, g_samples, diff_samples;
      d_samples.reserve(kReps);
      g_samples.reserve(kReps);
      diff_samples.reserve(kReps);
      std::vector<int> h_ids(size_t(M), 0);
      for (int rep = 0; rep < kWarmup + kReps; ++rep) {
        // Rotate cold & resident expert IDs per rep and alternate direct/gather order on identical routing vectors
        // so transient PCIe/WDDM jitter and L2 cache warmth cancel out symmetrically.
        for (int r = 0; r < R; ++r) {
          for (int k = 0; k < K; ++k) {
            const size_t idx = (size_t(rep) * size_t(K) + size_t(r) * 3u + size_t(k)) % dev_ids.size();
            h_ids[size_t(r * K + k)] = dev_ids[idx];
          }
        }
        if (n_cold > 0) {
          for (int c = 0; c < n_cold; ++c) {
            const int cid = host_ids[(size_t(rep) * size_t(n_cold) + size_t(c)) % host_ids.size()];
            const int row = c % R;
            const int slot = (c / R) % K;
            h_ids[size_t(row * K + slot)] = cid;
            if (R > 1 && c < R) {
              const int row2 = (row + 1) % R;
              const int slot2 = (slot + 1) % K;
              h_ids[size_t(row2 * K + slot2)] = cid;
            }
          }
        }
        CK(cudaMemcpyAsync(ids, h_ids.data(), size_t(M) * sizeof(int), cudaMemcpyHostToDevice, pst));
        double d_ms = 0.0, g_ms = 0.0;
        if ((rep & 1) == 0) {
          d_ms = run_once(false);
          g_ms = run_once(true);
        } else {
          g_ms = run_once(true);
          d_ms = run_once(false);
        }
        if (rep >= kWarmup) {
          d_samples.push_back(d_ms);
          g_samples.push_back(g_ms);
          diff_samples.push_back(d_ms - g_ms);
        }
      }
      auto median = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
      };
      *d_med = median(d_samples);
      *g_med = median(g_samples);
      *diff_med = median(diff_samples);
    };

    const int n1 = std::min<int>(2, std::min<int>(K, int(host_ids.size())));
    double d1_0 = 0.0, g1_0 = 0.0, diff1_0 = 0.0;
    double d1_c = 0.0, g1_c = 0.0, diff1_c = 0.0;
    time_pair(1, 0, &d1_0, &g1_0, &diff1_0);
    time_pair(1, n1, &d1_c, &g1_c, &diff1_c);
    const double floor1 = std::max(0.002, 0.015 * d1_0);
    out->r1_overhead = std::max(floor1, -diff1_0);
    const double slope1 = (diff1_c - diff1_0) / double(n1);
    out->r1_save = (slope1 > floor1) ? slope1 : 0.0;

    double dM_0 = 0.0, dM_c = 0.0, gM_0 = 0.0, gM_c = 0.0, diffM_0 = 0.0, diffM_c = 0.0;
    int cM = 0;
    const char* multi_refusal = nullptr;
    if (R_multi <= 1) {
      multi_refusal = "one row fits";
    } else if (separate) {
      multi_refusal = paged_separate_gather_refusal(sep, R_multi, &sc, L);
    } else if (!moe_grouped_dp4a_takes(moe.gate_up, R_multi, K, H, &sc, L) ||
               !moe_grouped_dp4a_takes(moe.down, R_multi, K, I, &sc, L)) {
      multi_refusal = "not grouped dp4a";
    }
    if (!multi_refusal) {
      cM = std::min<int>(int(host_ids.size()), std::max(2, std::min(K, 8)));
      time_pair(R_multi, 0, &dM_0, &gM_0, &diffM_0);
      time_pair(R_multi, cM, &dM_c, &gM_c, &diffM_c);
      const double floorM = std::max(0.003, 0.015 * dM_0);
      out->multi_overhead = std::max(floorM, -diffM_0);
      const double slopeM = (diffM_c - diffM_0) / double(cM);
      out->multi_save = (slopeM > floorM) ? slopeM : 0.0;
      out->multi_rows = R_multi;
    }

    if (m->verbose) {
      std::fprintf(stderr,
                   "flyx-cuda: paged gather probe (class=%s L%d, R=1/%d, c=%d/%d): r1 direct=%.1f/%.1f us "
                   "gather=%.1f/%.1f us (ovh=%.1f save=%.1f us/cold -> %s); multi direct=%.1f/%.1f us "
                   "gather=%.1f/%.1f us (ovh=%.1f save=%.1f us/cold -> %s%s)\n",
                   cls, el.physical_layer, R_multi, n1, cM, d1_0 * 1e3, d1_c * 1e3, g1_0 * 1e3, g1_c * 1e3,
                   out->r1_overhead * 1e3, out->r1_save * 1e3, out->r1_save > 0.0 ? "saves; priced per layer" : "no saving",
                   dM_0 * 1e3, dM_c * 1e3, gM_0 * 1e3, gM_c * 1e3, out->multi_overhead * 1e3, out->multi_save * 1e3,
                   multi_refusal ? "not probed: " : (out->multi_save > 0.0 ? "saves; priced per layer" : "no saving"),
                   multi_refusal ? multi_refusal : "");
    }
  } catch (const std::exception& e) {
    out->r1_save = 0.0;
    out->multi_save = 0.0;
    out->refusal = "refused or failed";
    if (m->verbose) {
      std::fprintf(stderr, "flyx-cuda: paged gather probe skipped (class=%s L%d: %s)\n", cls, el.physical_layer,
                   e.what());
    }
  }
  if (ev0) cudaEventDestroy(ev0);
  if (ev1) cudaEventDestroy(ev1);
  if (gather_gate) cudaEventDestroy(gather_gate);
  destroy_side(gs);
  if (pst) cudaStreamDestroy(pst);
  if (slab) cudaFree(slab);
  cudaGetLastError();
}

void measure_paged_gather(flyx_bmodel* m, PagedWeightsState& st,
                          const std::unordered_map<int, uint8_t*>* high_zone_dev_ptrs = nullptr) {
  st.paged_gather_measured = true;
  st.r1_gather_overhead = 0.0;
  st.r1_gather_save_per_cold = 0.0;
  st.multi_gather_overhead = 0.0;
  st.multi_gather_save_per_cold = 0.0;
  st.sep_gather = {};
  if (!m || st.from_test || !m->opt.expert_overlap || !m->opt.expert_gather) {
    if (m && m->verbose && !st.from_test)
      std::fprintf(stderr, "flyx-cuda: paged gather probe skipped (%s off)\n",
                   !m->opt.expert_overlap ? "expert_overlap" : "expert_gather");
    return;
  }

  bool any_class_unprobed = false;
  for (const bool separate : {false, true}) {
    const ExpertLayer* probe_el = nullptr;
    const MoeBlock* probe_moe = nullptr;
    std::vector<int> dev_ids;
    std::vector<int> host_ids;
    int class_layers = 0;
    const char* why_none = "no layer with resident and GPU-readable host experts";
    for (const auto& el : st.expert_layers) {
      if (el.moe_blocks.empty() || layer_separate(m, el) != separate) continue;
      ++class_layers;
      if (el.biased || el.group_experts <= 0 || !el.dev_bases || !el.dev_hosts || !el.dev_resident ||
          int(el.last_resident.size()) != el.n_experts) {
        continue;
      }
      const auto& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
      if (moe.act.bias || moe.down_b || moe.lora) continue;
      if (separate) {
        if (const char* why = paged_separate_gather_shape_refusal(probe_separate_layer(el, moe))) {
          why_none = why;
          continue;
        }
      }
      std::vector<int> d_ids, h_ids;
      for (const auto& ge : el.groups) {
        const bool in_hz = high_zone_dev_ptrs && high_zone_dev_ptrs->count(ge.tid) != 0;
        for (int e = ge.first_expert; e < ge.first_expert + ge.count && e < el.n_experts; ++e) {
          if (high_zone_dev_ptrs ? in_hz : (el.last_resident[size_t(e)] != 0)) d_ids.push_back(e);
          else if (ge.host_ptr && ge.gpu_accessible) h_ids.push_back(e);
        }
      }
      if (int(d_ids.size()) >= std::max(el.top_k, 1) && h_ids.size() >= 2) {
        probe_el = &el;
        probe_moe = &moe;
        dev_ids = std::move(d_ids);
        host_ids = std::move(h_ids);
        break;
      }
    }
    if (class_layers == 0) continue;
    if (!probe_el || !probe_moe) {
      any_class_unprobed = true;
      if (m->verbose)
        std::fprintf(stderr, "flyx-cuda: paged gather probe: no probe layer (class=%s, %d layers: %s)%s\n",
                     separate ? "separate" : "gate|up", class_layers, why_none,
                     high_zone_dev_ptrs ? "; retried at the first decode publish" : "");
      continue;
    }

    const ExpertLayer& el = *probe_el;
    bool restore_probe_tables = false;
    if (high_zone_dev_ptrs) {
      std::vector<const uint8_t*> tmp_bases(el.groups.size(), nullptr);
      std::vector<uint8_t> tmp_res(size_t(el.n_experts), 0);
      for (size_t gi = 0; gi < el.groups.size(); ++gi) {
        const auto& ge = el.groups[gi];
        const auto hit = high_zone_dev_ptrs->find(ge.tid);
        if (hit != high_zone_dev_ptrs->end()) {
          tmp_bases[gi] = hit->second;
          for (int e = ge.first_expert; e < ge.first_expert + ge.count && e < el.n_experts; ++e)
            tmp_res[size_t(e)] = 1;
        } else {
          tmp_bases[gi] = ge.host_ptr ? ge.host_ptr : el.last_bases[gi];
        }
      }
      CK(cudaMemcpyAsync(el.dev_bases, tmp_bases.data(), tmp_bases.size() * sizeof(const uint8_t*),
                         cudaMemcpyHostToDevice, st.copy_stream));
      CK(cudaMemcpyAsync(el.dev_resident, tmp_res.data(), tmp_res.size() * sizeof(uint8_t), cudaMemcpyHostToDevice,
                         st.copy_stream));
      CK(cudaStreamSynchronize(st.copy_stream));
      restore_probe_tables = true;
    }
    PagedGatherRates rates;
    probe_gather_class(m, el, *probe_moe, dev_ids, host_ids, separate, &rates);
    if (separate) {
      st.sep_gather = rates;
    } else {
      st.r1_gather_overhead = rates.r1_overhead;
      st.r1_gather_save_per_cold = rates.r1_save;
      st.multi_gather_overhead = rates.multi_overhead;
      st.multi_gather_save_per_cold = rates.multi_save;
      if (rates.multi_save > 0.0 || rates.multi_overhead > 0.0) st.multi_gather_probe_rows = rates.multi_rows;
    }
    if (restore_probe_tables) {
      (void)cudaMemcpyAsync(el.dev_bases, el.last_bases.data(), el.last_bases.size() * sizeof(const uint8_t*),
                            cudaMemcpyHostToDevice, st.copy_stream);
      (void)cudaMemcpyAsync(el.dev_resident, el.last_resident.data(), el.last_resident.size() * sizeof(uint8_t),
                            cudaMemcpyHostToDevice, st.copy_stream);
      (void)cudaStreamSynchronize(st.copy_stream);
    }
  }
  if (high_zone_dev_ptrs && any_class_unprobed) st.paged_gather_measured = false;  // retry on first decode publish
  cudaGetLastError();
}

void update_paged_gather_flags(flyx_bmodel* m, PagedWeightsState& st, bool* any_ptr_changed) {
  if (!m || st.expert_layers.empty()) return;
  // Each layer priced on its class's probe (gate|up stacked, or stored apart): the rates of the rounds it runs.
  PagedGatherRates fused_rates;
  fused_rates.r1_overhead = st.r1_gather_overhead;
  fused_rates.r1_save = st.r1_gather_save_per_cold;
  fused_rates.multi_overhead = st.multi_gather_overhead;
  fused_rates.multi_save = st.multi_gather_save_per_cold;
  fused_rates.multi_rows = st.multi_gather_probe_rows;
  fused_rates.probed = st.paged_gather_measured;
  auto rates_of = [&](bool separate) -> const PagedGatherRates& { return separate ? st.sep_gather : fused_rates; };
  const bool need_hist =
      !st.from_test && (fused_rates.r1_save > 0.0 || fused_rates.multi_save > 0.0 || st.sep_gather.r1_save > 0.0 ||
                        st.sep_gather.multi_save > 0.0);
  // Reuse the pinned histogram buffer freshly fetched by read_paged_router_hits when valid, else batch all
  // per-layer route_histogram D2H copies into ONE non-blocking pinned transfer on hist_stream (avoiding 24x
  // synchronous pageable WDDM D2H stalls after bind_active_class_objects).
  bool hist_ready = false;
  if (need_hist) {
    if (st.hist_cached_for_gather && st.host_hist_pinned && st.hist_offsets.size() == st.expert_layers.size()) {
      hist_ready = true;
    } else {
      if (!st.hist_stream) (void)cudaStreamCreateWithFlags(&st.hist_stream, cudaStreamNonBlocking);
      st.hist_offsets.assign(st.expert_layers.size(), 0);
      size_t total_u32 = 0;
      for (size_t li = 0; li < st.expert_layers.size(); ++li) {
        st.hist_offsets[li] = total_u32;
        if (st.expert_layers[li].route_histogram && st.expert_layers[li].n_experts > 0) {
          total_u32 += size_t(st.expert_layers[li].n_experts) * 2u;
        }
      }
      if (total_u32 > st.host_hist_cap && total_u32 > 0) {
        if (st.host_hist_pinned) {
          (void)cudaFreeHost(st.host_hist_pinned);
          st.host_hist_pinned = nullptr;
          st.host_hist_cap = 0;
        }
        if (cudaMallocHost(&st.host_hist_pinned, total_u32 * sizeof(uint32_t)) == cudaSuccess) {
          st.host_hist_cap = total_u32;
        }
      }
      if (st.hist_stream && st.host_hist_pinned && total_u32 > 0) {
        bool any_enqueued = false;
        bool ok = true;
        for (size_t li = 0; li < st.expert_layers.size(); ++li) {
          const auto& el = st.expert_layers[li];
          if (el.resident_experts >= el.n_experts || el.biased || !el.route_histogram || el.n_experts <= 0) continue;
          if (cudaMemcpyAsync(st.host_hist_pinned + st.hist_offsets[li], el.route_histogram,
                              size_t(2 * el.n_experts) * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                              st.hist_stream) != cudaSuccess) {
            ok = false;
            break;
          }
          any_enqueued = true;
        }
        if (ok && any_enqueued) {
          hist_ready = (cudaStreamSynchronize(st.hist_stream) == cudaSuccess);
        }
      }
    }
  }
  st.hist_cached_for_gather = false;
  std::vector<uint8_t> want_r1_vec(st.expert_layers.size(), 0);
  std::vector<uint8_t> want_multi_vec(st.expert_layers.size(), 0);
  double total_multi_net_ms = 0.0;
  int max_K = 0, max_E = 0, r_multi_wanted = 2;
  size_t total_visits = 0;
  // Evidence for verbose: per class [0] gate|up, [1] separate, the layers that could gather, those enabled, and why
  // the others were not (the last reason seen).
  int class_layers[2] = {0, 0}, class_r1[2] = {0, 0}, class_multi[2] = {0, 0};
  const char* class_refusal[2] = {nullptr, nullptr};
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const auto& el = st.expert_layers[li];
    const int E = el.n_experts;
    const int K = std::max(el.top_k, 1);
    max_K = std::max(max_K, K);
    max_E = std::max(max_E, E);
    total_visits += el.moe_blocks.size();
    const bool want_all_res = (el.resident_experts >= E);
    const bool separate = layer_separate(m, el);
    const PagedGatherRates& rates = rates_of(separate);
    const int r_multi = std::max(rates.multi_rows, 2);
    if (!el.moe_blocks.empty()) ++class_layers[separate];
    // A separately stored layer gathers through paged_separate_gather.h: the layer's own shape, and copies of all
    // three projections within the scratch the sequences reserve (the round checks both again and runs direct when
    // either fails, so a layer failing them here is never enabled and never priced as gathering).
    bool r1_fits = true, multi_fits = true;
    if (separate && !want_all_res && !el.biased && !el.moe_blocks.empty()) {
      const PagedSeparateLayer sl =
          paged_separate_layer(std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]));
      if (const char* why = paged_separate_gather_shape_refusal(sl)) {
        r1_fits = multi_fits = false;
        class_refusal[1] = why;
      } else {
        r1_fits = separate_gather_fits(m, sl, K);
        multi_fits = separate_gather_fits(m, sl, r_multi * K);
        if (!r1_fits || !multi_fits) class_refusal[1] = "copies past the reserved gather scratch";
      }
    }
    bool want_r1 = false;
    bool want_multi = false;
    if (!want_all_res && !el.biased && (r1_fits || multi_fits) && (rates.r1_save > 0.0 || rates.multi_save > 0.0)) {
      std::vector<double> p(size_t(E), 0.0);
      double p_sum = 0.0;
      if (hist_ready && st.host_hist_pinned && li < st.hist_offsets.size() && el.route_histogram &&
          st.hist_offsets[li] + size_t(2 * E) <= st.host_hist_cap) {
        const uint32_t* hist_buf = st.host_hist_pinned + st.hist_offsets[li];
        // Prefer decode counts [E..2E) when available, else prompt counts [0..E).
        double dec_sum = 0.0, pf_sum = 0.0;
        for (int e = 0; e < E; ++e) {
          pf_sum += double(hist_buf[size_t(e)]);
          dec_sum += double(hist_buf[size_t(E + e)]);
        }
        if (dec_sum > 0.0) {
          for (int e = 0; e < E; ++e) p[size_t(e)] = double(hist_buf[size_t(E + e)]) / dec_sum;
          p_sum = 1.0;
        } else if (pf_sum > 0.0) {
          for (int e = 0; e < E; ++e) p[size_t(e)] = double(hist_buf[size_t(e)]) / pf_sum;
          p_sum = 1.0;
        }
      }
      if (!(p_sum > 0.0) && int(el.prior_scores.size()) == E) {
        p = el.prior_scores;
        p_sum = 1.0;
      }
      if (!(p_sum > 0.0) && E > 0) {
        std::fill(p.begin(), p.end(), 1.0 / double(E));
      }
      double p_cold = 0.0;
      double exp_distinct_multi = 0.0;
      for (int e = 0; e < E && e < int(el.last_resident.size()); ++e) {
        if (el.last_resident[size_t(e)]) continue;
        p_cold += p[size_t(e)];
        const double hit1 = std::min(1.0, double(K) * p[size_t(e)]);
        exp_distinct_multi += 1.0 - std::pow(1.0 - hit1, double(r_multi));
      }
      const double exp_cold_r1 = double(K) * p_cold;
      want_r1 = r1_fits && rates.r1_save > 0.0 && exp_cold_r1 * rates.r1_save >= rates.r1_overhead;
      const double multi_net_ms = exp_distinct_multi * rates.multi_save - rates.multi_overhead;
      want_multi = multi_fits && rates.multi_save > 0.0 && multi_net_ms >= 0.0;
      if (want_multi) {
        total_multi_net_ms += multi_net_ms * double(std::max<size_t>(1, el.moe_blocks.size()));
        r_multi_wanted = std::max(r_multi_wanted, r_multi);
      }
      if (!want_r1 && !want_multi && !class_refusal[separate])
        class_refusal[separate] = "expected cold routes below the measured overhead";
    } else if (!want_all_res && !el.biased && !class_refusal[separate]) {
      class_refusal[separate] = rates.probed ? (rates.refusal ? rates.refusal : "no measured saving") : "not probed";
    }
    want_r1_vec[li] = uint8_t(want_r1);
    want_multi_vec[li] = uint8_t(want_multi);
  }
  // Multi-row gather reserves a permanent per-session bounce buffer (r_multi * K experts), displacing resident
  // experts from VRAM. Disable multi-row gather unless its aggregate per-round saving exceeds the conservative
  // PCIe opportunity cost of the experts that bounce buffer displaces.
  const size_t gather_b = (max_K > 0 && r_multi_wanted > 0) ? paged_gather_bytes(m, r_multi_wanted * max_K) : 0;
  if (total_multi_net_ms > 0.0 && gather_b > 0 && max_K > 0 && max_E > 0 && !st.expert_layers.empty()) {
    const int r_multi = r_multi_wanted;
    const double read_ms_b = (m->offload && m->offload->maps_experts())
                                 ? m->offload->mapped_experts().measured_read_ms_per_byte()
                                 : 0.0;
    const double eff_read_ms_b = (read_ms_b > 0.0) ? read_ms_b : (1.0 / (60.0 * 1e6));
    const double avg_visits = double(std::max<size_t>(total_visits, st.expert_layers.size())) /
                              double(st.expert_layers.size());
    const double vram_opp_ms =
        0.25 * (double(gather_b) * eff_read_ms_b) * (double(r_multi * max_K) / double(max_E)) * avg_visits;
    if (total_multi_net_ms < vram_opp_ms) {
      std::fill(want_multi_vec.begin(), want_multi_vec.end(), uint8_t(0));
    }
  }
  bool changed = false;
  st.gather_flags_published = true;
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const auto& el = st.expert_layers[li];
    const bool want_r1 = want_r1_vec[li] != 0;
    const bool want_multi = want_multi_vec[li] != 0;
    const bool separate = layer_separate(m, el);
    class_r1[separate] += int(want_r1);
    class_multi[separate] += int(want_multi);
    for (int blk : el.moe_blocks) {
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
      if (moe.paged_gather_r1 != want_r1) {
        moe.paged_gather_r1 = want_r1;
        changed = true;
        if (any_ptr_changed) *any_ptr_changed = true;
      }
      if (moe.paged_gather_multi != want_multi) {
        moe.paged_gather_multi = want_multi;
        changed = true;
        if (any_ptr_changed) *any_ptr_changed = true;
      }
    }
  }
  if (m->verbose && changed) {
    for (const bool separate : {false, true}) {
      if (!class_layers[separate]) continue;
      const PagedGatherRates& rates = rates_of(separate);
      std::fprintf(stderr,
                   "flyx-cuda: paged gather flags (class=%s): r1 %d/%d layers, multi %d/%d (probe save r1=%.1f "
                   "multi=%.1f us/cold, ovh r1=%.1f multi=%.1f us)%s%s\n",
                   separate ? "separate" : "gate|up", class_r1[separate], class_layers[separate],
                   class_multi[separate], class_layers[separate], rates.r1_save * 1e3, rates.multi_save * 1e3,
                   rates.r1_overhead * 1e3, rates.multi_overhead * 1e3, class_refusal[separate] ? "; not: " : "",
                   class_refusal[separate] ? class_refusal[separate] : "");
    }
  }
}
}  // namespace

void PagedWeightsDeleter::operator()(PagedWeightsState* p) const noexcept { delete p; }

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

// The objects the live plan pulls or stages (pull_before_first, pull_for_next, stage_before_first, stage): what it
// needs a host copy of.
std::unordered_set<int> plan_host_copy_tids(const PagedRuntime& rt) {
  std::unordered_set<int> out;
  const auto& lists = rt.lists();
  auto add = [&](const std::vector<StepPiece>& pieces) {
    for (const auto& p : pieces)
      if (p.bytes > 0) out.insert(p.object);
  };
  add(lists.pull_before_first);
  add(lists.stage_before_first);
  for (const auto& step : lists.steps) {
    add(step.pull_for_next);
    add(step.stage);
  }
  return out;
}

// A kept embedding that stayed where the load put it (probe_kept_embed: carved or elsewhere) has no host copy: a plan
// that pulls or stages it is refused here, before anything moves or binds, not at its pass's first stage (StepExecutor's
// "no host copy to stage").  The pieces stay checked: nothing is filtered out of the plan's lists.
void refuse_streamed_in_place_embed(const PagedRuntime& rt, const std::unordered_set<int>& host_copy_tids, int tid,
                                    KeptEmbedPlace place, size_t bytes) {
  if (tid < 0 || rt.lists().steps.empty() || !host_copy_tids.count(tid)) return;
  throw std::logic_error(
      "paged bind_weights: the plan pulls embed_weights '" + rt.objects().get(tid).name +
      "' from host memory, but the embedding a drafter keeps out of the layer ring (bind.cpp keep(embed)) stays in " +
      kept_embed_place_name(place) + " (" + std::to_string(bytes) +
      " bytes) and has no host copy: a plan must keep it where it is, or the load must bind a kept embedding into "
      "allocations of its own on the paged path, as it does a kept head");
}

#ifdef FLYX_TEST_LEGACY_BIND
void migrate_weights(flyx_bmodel* m, PagedWeightsState& st) {
  const auto migrate_t0 = std::chrono::steady_clock::now();
  PagedRuntime& rt = *m->paged;
  ObjectTable& tbl = rt.objects();
  auto* ring = m->offload->layers();
  const auto& wlayers = ring->weight_layers();
  st.n_weight_layers = wlayers.size();

  CK(cudaGetDevice(&st.device));
  st.host_granule = vmm::granularity(/*host=*/true, st.device);
  CK(create_stream_flags(&st.copy_stream, cudaStreamNonBlocking));

  // Release legacy resident-chunk host caches (~8-9 GiB pinned RAM on legacy WeightPages) only after checking
  // whether all expert layers can migrate.  Separately stored gate/up layers migrate when the plan declares
  // expert_group objects (each group then carries the up's planes beside gate's and down's: describe_paged_group,
  // which refuses a layout it cannot carry); without any they stay on MappedExpertPair as before (M3).
  const bool separate_stay_mapped = maps_separate_experts(m) && !declares_expert_groups(tbl);
  const bool migrate_experts = m->offload->maps_experts() && !separate_stay_mapped;
  const uint64_t legacy_before = ring->paged_migratable_host_bytes() +
                                 (migrate_experts ? m->offload->mapped_experts().paged_migratable_host_bytes() : 0);
  uint64_t peak_host_bytes = legacy_before;
  auto sample_peak_host = [&]() {
    const uint64_t cur = tbl.weight_pinned_host_bytes() + tbl.weight_pageable_host_bytes() +
                         ring->paged_migratable_host_bytes() +
                         (migrate_experts ? m->offload->mapped_experts().paged_migratable_host_bytes() : 0);
    if (cur > peak_host_bytes) peak_host_bytes = cur;
  };
  if (!migrate_experts) {
    // Leave expert_group unpaged when experts are not mapped (e.g. planes < 2 MiB granule staying in DeviceArena,
    // fixed there and counted by the budget) or when separate gate/up layers have no expert_group objects (M3).
    rt.set_active_classes_mask(rt.active_classes_mask() & ~object_class_bit(ObjectClass::expert_group));
    if (m->verbose) {
      std::fprintf(stderr,
                   "flyx-cuda: paged bind_weights: leaving expert_group unpaged (%s)\n",
                   separate_stay_mapped ? "separate gate/up matrices without expert_group objects"
                                        : "unmapped experts");
    }
  }

  // Classify weight_layers() entries: embed, head, and visit-ordered dense layers; then group visits that share
  // the same physical weights (e.g. looped core layers) into physical layers 0..P-1 by shared MoeBlock::mapped
  // pointer or shared LayerRing Band pointer (model-agnostic).
  int embed_wl = -1, head_wl = -1;
  std::vector<int> dense_wl;
  for (int i = 0; i < int(wlayers.size()); ++i) {
    if (wlayers[size_t(i)].kind == FLYX_WEIGHT_EMBED) embed_wl = i;
    else if (wlayers[size_t(i)].kind == FLYX_WEIGHT_HEAD) head_wl = i;
    else if (wlayers[size_t(i)].kind == FLYX_WEIGHT_DENSE_LAYER) dense_wl.push_back(i);
  }

  std::vector<std::vector<int>> phys_wls;
  std::unordered_map<uint64_t, int> owner_key_to_phys;
  for (int wl : dense_wl) {
    uint64_t key = 0;
    for (int blk : wlayers[size_t(wl)].blocks) {
      if (const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(blk)]);
          moe && moe->mapped && moe->mapped->weights.first >= 0) {
        // Group visits sharing the same physical expert weight tensors (e.g. looped core passes share weights.first/second
        // even though each visit holds its own MappedExpertPair entry).
        key = (uint64_t(1u) << 63) | (uint64_t(uint32_t(moe->mapped->weights.first)) << 32) |
              uint64_t(uint32_t(moe->mapped->weights.second));
        break;
      }
    }
    if (!key) {
      for (int blk : wlayers[size_t(wl)].blocks) {
        if (const void* bk = ring->first_band_key(blk)) {
          key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bk)) & ~(uint64_t(1u) << 63);
          break;
        }
      }
    }
    if (key) {
      auto it = owner_key_to_phys.find(key);
      if (it != owner_key_to_phys.end()) {
        phys_wls[size_t(it->second)].push_back(wl);
        continue;
      }
      const int p = int(phys_wls.size());
      owner_key_to_phys.emplace(key, p);
      phys_wls.push_back({wl});
    } else {
      phys_wls.push_back({wl});
    }
  }

  // Collect manifest weight objects from ObjectTable.
  int embed_tid = -1, head_tid = -1;
  std::map<int, int> drafter_tids;             // drafter_weights part -> tid
  std::map<int, int> dense_tids;               // physical layer -> tid
  std::map<int, std::vector<int>> expert_tids; // physical layer -> [tid] sorted by manifest expert_first
  for (int tid = 0; tid < int(tbl.size()); ++tid) {
    const auto& rec = tbl.get(tid);
    if (!rec.active) continue;
    if (rec.kind == ObjectClass::embed_weights) embed_tid = tid;
    else if (rec.kind == ObjectClass::head_weights) head_tid = tid;
    else if (rec.kind == ObjectClass::drafter_weights) {
      if (!drafter_tids.emplace(rec.part, tid).second)
        throw std::logic_error("paged bind_weights: two drafter_weights objects are part " + std::to_string(rec.part));
    } else if (rec.kind == ObjectClass::dense_weights && rec.owner_kind == 1) dense_tids[rec.owner_index] = tid;
    else if (rec.kind == ObjectClass::expert_group && rec.owner_kind == 1)
      expert_tids[rec.owner_index].push_back(tid);
  }
  for (auto& [p, vec] : expert_tids) {
    std::sort(vec.begin(), vec.end(), [&](int a, int b) {
      const auto& ra = tbl.get(a);
      const auto& rb = tbl.get(b);
      if (ra.expert_first != rb.expert_first) return ra.expert_first < rb.expert_first;
      return ra.part < rb.part;
    });
  }

  // 0. Atomic pre-flight validation BEFORE mutating or releasing any LayerRing band, MappedExperts plane, or HybridPool.
  //    If any manifest logical_bytes or host_pageable constraint fails (e.g. blocks=bf16 dequantizing packed experts
  //    beyond raw file size), bind_weights refuses cleanly with zero side effects on `m`.
  auto preflight_dense = [&](int tid, std::span<const int> wl_list) {
    if (tid < 0 || wl_list.empty()) return;
    std::vector<int> blocks;
    for (int wl : wl_list) {
      if (wl < 0 || size_t(wl) >= wlayers.size()) continue;
      for (int blk : wlayers[size_t(wl)].blocks) blocks.push_back(blk);
    }
    if (blocks.empty()) return;
    const auto& rec = tbl.get(tid);
    const ObjectImage probe = probe_object_image(m, *ring, rec.kind, blocks, st.copy_stream);
    const size_t probed_bytes = probe.total;
    if (probed_bytes > rec.logical_bytes) {
      throw std::out_of_range("paged bind_weights: " + rec.name + " packed bytes (" +
                              std::to_string(probed_bytes) + ") exceed manifest logical_bytes (" +
                              std::to_string(rec.logical_bytes) + ")");
    }
    if (probe.ring.host_read && rec.host_pageable) {
      throw std::logic_error("paged bind_weights: object '" + rec.name +
                             "' is read in place by the GPU (host_read) and cannot be placed in pageable memory");
    }
    if (probe.embed_place == KeptEmbedPlace::carved || probe.embed_place == KeptEmbedPlace::elsewhere)
      refuse_streamed_in_place_embed(rt, plan_host_copy_tids(rt), tid, probe.embed_place, probe.embed_stays_bytes);
  };
  if (embed_wl >= 0) {
    const int ew[1] = {embed_wl};
    preflight_dense(embed_tid, ew);
  }
  for (const auto& [p, tid] : dense_tids) {
    if (p < 0 || size_t(p) >= phys_wls.size())
      throw std::out_of_range("paged bind_weights: dense_weights layer " + std::to_string(p) + " out of range");
    preflight_dense(tid, phys_wls[size_t(p)]);
  }
  if (head_wl >= 0) {
    const int hw[1] = {head_wl};
    preflight_dense(head_tid, hw);
  }
  // The drafter's parts (models/drafters/drafter_tree.h, drafter_weight_parts): part k holds drafter_part_blocks(m)[k].
  // Without movable drafter allocations (a packed arena) nothing is probed and the parts stay where bind put them.
  std::vector<DrafterImageProbe> drafter_probes;
  if (!drafter_tids.empty()) {
    drafter_probes = probe_drafter_parts(m);
    size_t probed = 0;
    for (const DrafterImageProbe& pr : drafter_probes) probed += pr.total_bytes;
    if (probed == 0) {
      drafter_probes.clear();
    } else {
      if (drafter_tids.size() != drafter_probes.size() || drafter_tids.begin()->first != 0 ||
          drafter_tids.rbegin()->first != int(drafter_probes.size()) - 1) {
        throw std::logic_error("paged bind_weights: the manifest declares " + std::to_string(drafter_tids.size()) +
                               " drafter_weights parts (0.." + std::to_string(drafter_tids.rbegin()->first) +
                               ") where the drafter's blocks make " + std::to_string(drafter_probes.size()));
      }
      for (const auto& [part, tid] : drafter_tids) {
        const auto& rec = tbl.get(tid);
        const size_t packed = drafter_probes[size_t(part)].total_bytes;
        // A part of nothing movable (an MTP layer bound packed, its planes all another block's) would stay where bind
        // put it while the plan places, streams and budgets it: refused, never a part that only looks movable.
        if (packed == 0) {
          throw std::logic_error("paged bind_weights: drafter_weights part '" + rec.name +
                                 "' holds no allocation of its own to move (bound into the load arena)");
        }
        if (packed > rec.logical_bytes) {
          throw std::logic_error("paged bind_weights: packed drafter weights of '" + rec.name + "' (" +
                                 std::to_string(packed) + ") exceed manifest logical_bytes (" +
                                 std::to_string(rec.logical_bytes) + ")");
        }
      }
    }
  }
  // A kept embedding moving into its object gives its allocations back (migrate_dense_obj): a drafter part holding one
  // of them too would copy and release it after it was gone.  Refused here, before anything moves.
  if (embed_wl >= 0 && embed_tid >= 0 && !drafter_probes.empty()) {
    const ObjectImage embed_image = probe_object_image(m, *ring, ObjectClass::embed_weights,
                                                       wlayers[size_t(embed_wl)].blocks, nullptr);
    std::unordered_set<const void*> embed_planes;
    for (const DrafterPlaneCopy& pl : embed_image.kept.planes) embed_planes.insert(pl.src);
    for (const auto& [part, tid] : drafter_tids) {
      for (const DrafterPlaneCopy& pl : drafter_probes[size_t(part)].planes) {
        if (embed_planes.count(pl.src)) {
          throw std::logic_error("paged bind_weights: drafter_weights part '" + tbl.get(tid).name +
                                 "' and the kept embedding share one device allocation, so neither can move alone");
        }
      }
    }
  }
  // Layers bind registered without loading their experts (expert_pack=publish: MappedExpertPair::deferred, no planes)
  // hold them nowhere but the file until this migration packs them into their expert_group objects: a plan that
  // leaves one of them where it is would leave it without experts, so it is refused here, before anything is released.
  std::set<std::pair<int, int>> deferred_unplanned;  // MappedExpertPair::weights of every deferred layer
  for (const auto& blk : m->blocks) {
    if (const auto* moe = std::get_if<MoeBlock>(&blk); moe && moe->mapped && moe->mapped->deferred)
      deferred_unplanned.insert(moe->mapped->weights);
  }
  const bool any_deferred = !deferred_unplanned.empty();
  if (any_deferred) {
    if (m->deferred_expert_weights.empty())
      throw std::logic_error("paged bind_weights: deferred expert layers without the model's weight descriptions");
    if (!migrate_experts)
      throw std::logic_error(std::string("paged bind_weights: deferred expert layers cannot stay unpaged (") +
                             (separate_stay_mapped ? "separate gate/up matrices without expert_group objects"
                                                   : "unmapped experts") +
                             "): their experts were never loaded");
  }
  if (migrate_experts && !expert_tids.empty()) {
    auto& mapped_exp = m->offload->mapped_experts();
    for (const auto& [p, tids] : expert_tids) {
      if (p < 0 || size_t(p) >= phys_wls.size())
        throw std::out_of_range("paged bind_weights: expert_group layer " + std::to_string(p) + " out of range");
      int moe_blk = -1;
      for (int wl : phys_wls[size_t(p)]) {
        for (int blk : wlayers[size_t(wl)].blocks) {
          if (std::holds_alternative<MoeBlock>(m->blocks[size_t(blk)])) {
            moe_blk = blk;
            break;
          }
        }
        if (moe_blk >= 0) break;
      }
      if (moe_blk < 0)
        throw std::logic_error("paged bind_weights: no MoeBlock found for layer " + std::to_string(p));
      const auto& moe0 = std::get<MoeBlock>(m->blocks[size_t(moe_blk)]);
      if (!moe0.mapped)
        throw std::logic_error("paged bind_weights: MoeBlock for layer " + std::to_string(p) + " is not mapped");
      const int E = moe0.n_experts;
      const PagedExpertLayer* const deferred = moe0.mapped->deferred.get();
      if (deferred) {
        // What the packer reads and writes, refused now rather than half-way: weights the model's descriptions hold,
        // experts in their own order (no profile's load order, no hybrid), projections expert_into packs.
        const std::string layer_name = "layer " + std::to_string(p);
        check_deferred_layer_packs(*deferred, layer_name);
        if (deferred->gate_up.experts != E)
          throw std::logic_error("paged bind_weights: deferred experts of " + layer_name + " differ from its " +
                                 std::to_string(E) + " experts");
        if (moe0.mapped->cpu_ok)
          throw std::logic_error("paged bind_weights: deferred experts of " + layer_name + " under the hybrid");
        for (const PagedExpertProjection* proj : {&deferred->gate_up, &deferred->up, &deferred->down}) {
          if (proj == &deferred->up && !deferred->separate) continue;
          for (const int w : proj->weights) {
            if (w < 0 || size_t(w) >= m->deferred_expert_weights.size() || !m->deferred_expert_weights[size_t(w)].t)
              throw std::logic_error("paged bind_weights: deferred experts of " + layer_name + " name weight " +
                                     std::to_string(w) + ", which the model's descriptions lack");
            const auto order = mapped_exp.load_order(w);
            for (size_t i = 0; i < order.size(); ++i)
              if (order[i] != int(i))
                throw std::logic_error("paged bind_weights: deferred experts of " + layer_name +
                                       " in a load order other than their own");
          }
        }
        deferred_unplanned.erase(moe0.mapped->weights);
      }
      int covered = 0;
      for (int tid : tids) {
        const auto& rec = tbl.get(tid);
        if (rec.expert_count == 0 || int(rec.expert_first) != covered || int(rec.expert_first + rec.expert_count) > E) {
          throw std::logic_error("paged bind_weights: expert_group '" + rec.name + "' range invalid");
        }
        const auto lo = mapped_exp.describe_paged_group(*moe0.mapped, int(rec.expert_count));
        if (deferred) check_deferred_group_offsets(*deferred, int(rec.expert_count), group_offsets(lo), rec.name);
        // A separately stored up runs GEMMs of its own on I columns each (layers.cpp moe_layer): refuse a layer whose
        // flags or widths disagree before anything is released.
        if (lo.separate != moe0.separate_gate_up ||
            (lo.separate && (lo.gu_template.N != moe0.inter || lo.up_template.N != moe0.inter))) {
          throw std::logic_error("paged bind_weights: expert_group '" + rec.name +
                                 "' separately stored gate/up disagree with the MoE block's layout");
        }
        if (lo.group_bytes > rec.logical_bytes) {
          throw std::out_of_range("paged bind_weights: " + rec.name + " packed bytes (" +
                                  std::to_string(lo.group_bytes) + ") exceed manifest logical_bytes (" +
                                  std::to_string(rec.logical_bytes) + ")");
        }
        covered += int(rec.expert_count);
      }
      if (covered != E) {
        throw std::logic_error("paged bind_weights: layer " + std::to_string(p) + " expert_group objects cover " +
                               std::to_string(covered) + " of " + std::to_string(E) + " experts");
      }
    }
  }
  if (!deferred_unplanned.empty()) {
    throw std::logic_error("paged bind_weights: " + std::to_string(deferred_unplanned.size()) +
                           " deferred expert layers (the first of weights " +
                           std::to_string(deferred_unplanned.begin()->first) +
                           ") without expert_group objects in the plan: their experts were never loaded");
  }

  // Pre-flight passed: release legacy resident host caches before allocating paged slabs so they do not overlap.
  if (migrate_experts) {
    m->offload->mapped_experts().release_prefill_ring(m);
    m->offload->mapped_experts().release_resident_host_caches(m);
  }
  ring->release_resident_host_caches(m);

  // Helper to migrate one dense/embed/head object (across all visits sharing physical layer) from LayerRing
  // into a HostSlab (strictly honoring ObjectTable::host_pageable) and immediately free its Band(s).
  auto migrate_dense_obj = [&](int tid, ObjectClass kind, int phys_layer, std::span<const int> wl_list) {
    if (tid < 0 || wl_list.empty()) return;
    std::vector<int> blocks;
    for (int wl : wl_list) {
      if (wl < 0 || size_t(wl) >= wlayers.size()) continue;
      for (int blk : wlayers[size_t(wl)].blocks) blocks.push_back(blk);
    }
    if (blocks.empty()) return;
    const auto& rec = tbl.get(tid);

    ObjectImage image = probe_object_image(m, *ring, kind, blocks, st.copy_stream);
    const bool from_ring = image.ring.total_bytes > 0;
    const size_t kept_base = image.kept_base;
    DrafterImageProbe& head_probe = image.kept;
    const size_t actual_total = image.total;
    if (kind == ObjectClass::embed_weights &&
        (image.embed_place == KeptEmbedPlace::carved || image.embed_place == KeptEmbedPlace::elsewhere)) {
      // A kept embedding that cannot move (probe_kept_embed): it stays, the object holds none of it, and every plan
      // that would pull or stage it is refused (refuse_streamed_in_place_embed).
      st.embed_in_place_tid = tid;
      st.embed_in_place_place = image.embed_place;
      st.embed_in_place_bytes = image.embed_stays_bytes;
      if (m->verbose)
        std::fprintf(stderr,
                     "flyx-cuda: paged weights: '%s' (a kept embedding, %.1f MiB) stays in %s; no plan may pull or "
                     "stage it\n",
                     rec.name.c_str(), double(image.embed_stays_bytes) / double(1 << 20),
                     kept_embed_place_name(image.embed_place));
      return;
    }
    if (actual_total == 0) {
      // Nothing was extracted from LayerRing or standalone m->allocs (e.g., object remains in m->arena): never
      // allocate duplicate zero-filled VRAM or host slabs for it.
      return;
    }
    if (actual_total > rec.logical_bytes) {
      throw std::out_of_range("paged bind_weights: " + rec.name + " packed bytes (" +
                              std::to_string(actual_total) + ") exceed manifest logical_bytes (" +
                              std::to_string(rec.logical_bytes) + ")");
    }
    if (image.ring.host_read && rec.host_pageable) {
      throw std::logic_error("paged bind_weights: object '" + rec.name +
                             "' is read in place by the GPU (host_read) and cannot be placed in pageable memory");
    }
    const size_t slab_bytes = std::max(actual_total, rec.logical_bytes);

    DenseObject obj;
    obj.tid = tid;
    obj.kind = kind;
    obj.layer_index = phys_layer;
    obj.weight_layers.assign(wl_list.begin(), wl_list.end());
    obj.blocks = std::move(blocks);
    obj.packed_bytes = actual_total;
    // Each part's planes at its place in the slab, and the fixups that rebind its pointers there: the ring's first,
    // a kept head's past them (probe_object_image).
    auto copy_parts = [&](uint8_t* dst, cudaMemcpyKind kept_kind) {
      if (from_ring) {
        auto copied = ring->extract_blocks_for_paged(m, obj.blocks, dst, slab_bytes, st.copy_stream);
        obj.fixups = std::move(copied.fixups);
      }
      for (const auto& pl : head_probe.planes)
        CK(cudaMemcpyAsync(dst + kept_base + pl.offset, pl.src, pl.bytes, kept_kind, st.copy_stream));
      CK(cudaStreamSynchronize(st.copy_stream));
      for (const auto& pl : head_probe.planes) m->release(pl.src, pl.bytes);
      for (auto& fix : head_probe.fixups) obj.fixups.push_back({kept_base + fix.offset, std::move(fix.set)});
    };
    if (rt.is_session_resident_object(tid)) {
      // Stays resident in every session plan: migrate directly into fixed-VA VRAM with no HostSlab allocation.
      rt.pin_resident_object(tid, slab_bytes);
      uint8_t* const dev_dst = const_cast<uint8_t*>(rt.resident_device_ptr(tid));
      if (slab_bytes > actual_total) {
        CK(cudaMemsetAsync(dev_dst + actual_total, 0, slab_bytes - actual_total, st.copy_stream));
      }
      copy_parts(dev_dst, cudaMemcpyDeviceToDevice);
      for (const auto& fix : obj.fixups) fix.set(dev_dst + fix.offset);
      st.resident_populated[tid] = slab_bytes;
    } else {
      const HostTier tier = rec.host_pageable ? HostTier::pageable : HostTier::pinned;
      if (tier == HostTier::pinned) {
        check_pinned_room(m, rt, vmm::round_up(slab_bytes, st.host_granule));
      }
      tbl.ensure_host_backing(tid, slab_bytes, tier);
      uint8_t* const host_dst = tbl.get(tid).host_ptr();
      if (slab_bytes > actual_total) {
        // Zero-pad slack between packed weights and manifest logical_bytes so whole-object copies are deterministic.
        // Both host tiers are CPU-writable. A pinned host address need not accept a device memset.
        std::memset(host_dst + actual_total, 0, slab_bytes - actual_total);
      }
      copy_parts(host_dst, cudaMemcpyDeviceToHost);
      sample_peak_host();
      tbl.add_host_valid_range(tid, 0, slab_bytes);
    }
    if (from_ring) ring->release_paged_blocks(m, obj.blocks);
    sample_peak_host();

    if (kind == ObjectClass::embed_weights && image.embed_place == KeptEmbedPlace::allocs) {
      st.embed_kept = true;
      st.embed_tied_heads = image.tied_heads;
      for (int blk : obj.blocks)
        if (std::holds_alternative<EmbedBlock>(m->blocks[size_t(blk)])) st.embed_block = blk;
      st.embed_drafters = embed_drafter_readers(m, st.embed_block);
      if (m->verbose)
        std::fprintf(stderr,
                     "flyx-cuda: paged weights: '%s' (a kept embedding, %.1f MiB, %d tied head pointer(s)) moved into "
                     "its object\n",
                     rec.name.c_str(), double(head_probe.total_bytes) / double(1 << 20), image.tied_heads);
    }
    const size_t idx = st.dense_objs.size();
    for (int blk : obj.blocks) st.block_to_dense[blk] = idx;
    if (kind == ObjectClass::embed_weights) st.embed_obj_idx = int(idx);
    else if (kind == ObjectClass::head_weights) st.head_obj_idx = int(idx);
    else if (kind == ObjectClass::dense_weights && phys_layer >= 0) st.phys_to_dense[phys_layer] = idx;
    st.dense_objs.push_back(std::move(obj));
  };

  // 1. Migrate embed first (matches plan tier: pinned when decode reads in place).
  if (embed_wl >= 0) {
    const int ew[1] = {embed_wl};
    migrate_dense_obj(embed_tid, ObjectClass::embed_weights, -1, ew);
  }

  // 2. Migrate expert_group objects BEFORE dense/head so streamed/cold expert groups get pinned VMM priority:
  //    - Phase A: layers that currently have cold WeightPages (init_res < E), migrating layer-by-layer and
  //      immediately releasing their old cold pinned pages before Phase B starts.
  //    - Phase B: remaining layers (all-resident in VRAM, 0 old pinned RAM left), allocating across all Phase-B
  //      layers from highest `part` index down to 0 so streamed upper parts always get pinned VMM before lower
  //      resident parts spill to pageable host overflow.
  if (migrate_experts && !expert_tids.empty()) {
    auto& mapped_exp = m->offload->mapped_experts();
    st.r1_gather_overhead = mapped_exp.r1_gather_overhead();
    st.r1_gather_save_per_cold = mapped_exp.r1_gather_save_per_cold();
    st.owner_model = m;
    if (st.workers()) {
      st.workers()->quiesce();
      st.workers()->clear_planes();
    }
    struct PendingExpert {
      int p = -1;
      int init_res = 0;
      const MappedExpertPair* old_pair = nullptr;
      // The layer's description where bind deferred its experts (old_pair has no planes): packed from the file.
      std::shared_ptr<const PagedExpertLayer> deferred;
      const std::vector<int>* tids = nullptr;
      ExpertLayer el;
    };
    // deferred: layers packed from the file in ascending physical order (the file's), before phases A and B: no old
    // memory of theirs to free first.
    std::vector<PendingExpert> deferred_layers, phase_a, phase_b;
    for (const auto& [p, tids] : expert_tids) {
      if (p < 0 || size_t(p) >= phys_wls.size())
        throw std::out_of_range("paged bind_weights: expert_group layer " + std::to_string(p) + " out of range");
      PendingExpert pe;
      pe.p = p;
      pe.tids = &tids;
      pe.el.physical_layer = p;
      pe.el.weight_layers = phys_wls[size_t(p)];
      for (int wl : pe.el.weight_layers) {
        for (int blk : wlayers[size_t(wl)].blocks) {
          if (std::holds_alternative<MoeBlock>(m->blocks[size_t(blk)])) {
            pe.el.moe_blocks.push_back(blk);
          }
        }
      }
      if (pe.el.moe_blocks.empty())
        throw std::logic_error("paged bind_weights: no MoeBlock found for layer " + std::to_string(p));
      const auto& moe0 = std::get<MoeBlock>(m->blocks[size_t(pe.el.moe_blocks.front())]);
      if (!moe0.mapped)
        throw std::logic_error("paged bind_weights: MoeBlock for layer " + std::to_string(p) + " is not mapped");
      pe.old_pair = moe0.mapped;
      pe.deferred = moe0.mapped->deferred;
      st.profile.weights_by_phys[p] = pe.old_pair->weights;  // the decode profile's key for the layer
      const int n_groups = int(tids.size());
      const int E = moe0.n_experts;
      pe.init_res = E;
      for (int wl : pe.el.weight_layers) {
        const int r =
            size_t(wl) < m->opt.layer_residency.size() ? m->opt.layer_residency[size_t(wl)].resident_experts : 0;
        if (r < pe.init_res) pe.init_res = r;
      }
      pe.el.n_experts = E;
      pe.el.top_k = moe0.top_k;
      pe.el.biased = pe.old_pair ? pe.old_pair->biased : false;
      if (pe.old_pair) pe.el.prior_scores = mapped_exp.layer_prior_scores(*pe.old_pair);
      pe.el.groups.resize(size_t(n_groups));

      // B2: Read expert_first and expert_count solely from the manifest objects (never part * constant or E / n_groups).
      // Single-launch grouped kernels assume uniform group size G (so g = e / G, local_e = e % G with shared plane
      // offsets); any non-uniform split sets group_experts = 0 and runs the per-group loop using each group's own layout.
      int covered = 0;
      int uniform_g = -1;
      bool uniform = (n_groups > 0);
      for (int gi = 0; gi < n_groups; ++gi) {
        const auto& rec = tbl.get(tids[size_t(gi)]);
        if (rec.expert_count == 0) {
          throw std::logic_error("paged bind_weights: expert_group '" + rec.name +
                                 "' has expert_count == 0 (manifest must declare exact [expert_first, expert_count))");
        }
        if (int(rec.expert_first) != covered || int(rec.expert_first + rec.expert_count) > E) {
          throw std::logic_error("paged bind_weights: expert_group '" + rec.name + "' range [" +
                                 std::to_string(rec.expert_first) + ", " +
                                 std::to_string(rec.expert_first + rec.expert_count) +
                                 ") is not contiguous at expected offset " + std::to_string(covered) + " of " +
                                 std::to_string(E));
        }
        const int cnt = int(rec.expert_count);
        if (uniform_g < 0) uniform_g = cnt;
        else if (cnt != uniform_g) uniform = false;
        covered += cnt;
      }
      if (covered != E) {
        throw std::logic_error("paged bind_weights: layer " + std::to_string(p) + " expert_group objects cover " +
                               std::to_string(covered) + " of " + std::to_string(E) + " experts");
      }
      pe.el.group_experts = uniform ? uniform_g : 0;
      if (uniform) pe.el.layout = mapped_exp.describe_paged_group(*pe.old_pair, uniform_g);
      if (pe.deferred) deferred_layers.push_back(std::move(pe));
      else if (pe.init_res < E) phase_a.push_back(std::move(pe));
      else phase_b.push_back(std::move(pe));
    }
    // Only a layer packed from the file here (deferred) first-packs its phase-2 single_copy resident groups into the
    // shared phase pool; a layer the open laid out keeps the fixed-VA session residency such groups always had.
    for (const auto* layers : {&phase_a, &phase_b}) {
      for (const PendingExpert& pe : *layers)
        for (int tid : *pe.tids) rt.adopt_first_pack_candidate(tid);
    }

    // The deferred layers' packer: one WeightLoader over the model's weight descriptions (bind kept a copy,
    // flyx_bmodel::deferred_expert_weights), reading the file as bind's loader does: through the core's reads where
    // this phase-2 publish was given them (flyx_bmodel::file_reads, ABI 114: valid only while set_resource_plan runs,
    // which this loader, a local of the migration, never outlives; its FileReads ends every ticket begun, thrown or
    // not), else the mapping.
    std::unique_ptr<WeightLoader> deferred_loader;
    size_t deferred_packed_bytes = 0;
    const auto deferred_t0 = std::chrono::steady_clock::now();
    auto deferred_packer = [&]() -> WeightLoader& {
      if (!deferred_loader) {
        flyx_model_desc desc{};
        desc.weights = m->deferred_expert_weights.data();
        desc.n_weights = int(m->deferred_expert_weights.size());
        deferred_loader = std::make_unique<WeightLoader>(m, desc);
      }
      return *deferred_loader;
    };
    // Every deferred layer's file chunks queued for the core's reads in the order packed, as bind queues each block's
    // experts ahead: expert_ahead(ws, E, false) is expert_into's own chunk plan, so each range queued is one it takes.
    auto queue_deferred_reads = [&]() {
      if (deferred_layers.empty() || !m->file_reads) return;
      WeightLoader& L = deferred_packer();
      for (const PendingExpert& pe : deferred_layers) {
        const PagedExpertLayer& layer = *pe.deferred;
        for (const PagedExpertProjection* p : {&layer.gate_up, layer.separate ? &layer.up : nullptr, &layer.down})
          if (p)
            L.expert_ahead(p->weights, int(m->deferred_expert_weights[size_t(p->weights.front())].t->shape[0]),
                           /*mapped=*/false);
      }
    };

    // A deferred layer's experts packed from the file into its groups' objects (host slabs, or resident objects'
    // device memory at resident_dst), every byte of each object written, valid only once every projection is in it.
    std::vector<std::pair<int, size_t>> deferred_device_packed;
    auto pack_deferred_layer = [&](PendingExpert& pe, const std::vector<uint8_t*>& resident_dst) {
      const PagedExpertLayer& layer = *pe.deferred;
      const int n_groups = int(pe.el.groups.size());
      std::vector<DeferredGroupTarget> targets(static_cast<size_t>(n_groups));
      for (int gi = 0; gi < n_groups; ++gi) {
        const auto& entry = pe.el.groups[size_t(gi)];
        DeferredGroupTarget& t = targets[size_t(gi)];
        t.device = entry.host_ptr == nullptr;
        t.base = t.device ? resident_dst[size_t(gi)] : entry.host_ptr;
        t.first_expert = entry.first_expert;
        t.count = entry.count;
        t.slab_bytes = entry.slab_bytes;
        t.offsets = group_offsets(entry.layout);
      }
      const std::string name = n_groups > 0 ? tbl.get(pe.el.groups.front().tid).name : std::string("experts");
      const DeferredLayerDestinations dest = deferred_layer_destinations(layer, targets, name);
      // The objects' bytes outside their planes (alignment gaps, logical bytes past the packed ones) zeroed: the
      // planes themselves expert_into writes whole.
      bool any_dev_gap = false;
      for (const DeferredGroupTarget& t : targets) {
        for (const ObjectRange& gap : object_gaps(deferred_group_planes(layer, t.count, t.offsets), t.slab_bytes)) {
          if (t.device) {
            CK(cudaMemsetAsync(t.base + gap.offset, 0, gap.bytes, st.copy_stream));
            any_dev_gap = true;
          } else {
            std::memset(t.base + gap.offset, 0, gap.bytes);
          }
        }
      }
      // The loader copies to device objects on its own staging stream: the zeros land first.
      if (any_dev_gap) CK(cudaStreamSynchronize(st.copy_stream));
      WeightLoader& L = deferred_packer();
      // A stack of gate and up stored apart takes the gate's per-expert scales (expert_mat's first_scales).
      // Keep device copies async across layers; the loop syncs L.sync_staging() once before marking GPU objects valid.
      L.expert_into(layer.gate_up.weights, dest.gate_up, /*first_scales=*/layer.stacked, /*sync_device=*/false);
      if (dest.separate) L.expert_into(layer.up.weights, dest.up, /*first_scales=*/false, /*sync_device=*/false);
      L.expert_into(layer.down.weights, dest.down, /*first_scales=*/false, /*sync_device=*/false);
      L.trim_read();  // the layer's file pages leave the working set while the next layer reads
      for (int gi = 0; gi < n_groups; ++gi) {
        const auto& entry = pe.el.groups[size_t(gi)];
        if (targets[size_t(gi)].device) {
          deferred_device_packed.push_back({entry.tid, entry.slab_bytes});
        } else {
          tbl.add_host_valid_range(entry.tid, 0, entry.slab_bytes);
        }
        deferred_packed_bytes += entry.packed_bytes;
      }
    };

    // Allocate expert groups inside ObjectTable's unified 256B-packed Pinned/Pageable host arenas, allocating
    // pinned groups in ascending index order first and pageable groups in ascending index order second so adjacent
    // groups within each tier land strictly back-to-back for StepExecutor coalescing. Session-permanent resident
    // groups migrate directly into fixed-VA VRAM with zero host allocation.
    VmmStats deferred_host_vmm{};
    struct PreparedLayerBacking {
      std::vector<int> pinned_gis, pageable_gis, no_host_gis, pool_gis;
      std::vector<uint8_t*> resident_dst;
      std::vector<ObjectTable::PinnedAccessRange> deferred_access;
    };
    auto prepare_layer_backing = [&](PendingExpert& pe, bool defer_pinned_access) -> PreparedLayerBacking {
      PreparedLayerBacking prep;
      const int n_groups = int(pe.el.groups.size());
      size_t total_pinned_bytes = 0;
      for (int gi = 0; gi < n_groups; ++gi) {
        const int tid = (*pe.tids)[size_t(gi)];
        const auto& rec = tbl.get(tid);
        const int first_exp = int(rec.expert_first);
        const int count = int(rec.expert_count);
        const PagedGroupLayout lo =
            (pe.el.group_experts > 0 && count == pe.el.group_experts)
                ? pe.el.layout
                : mapped_exp.describe_paged_group(*pe.old_pair, count);
        const size_t need = lo.group_bytes;
        if (need > rec.logical_bytes) {
          throw std::out_of_range("paged bind_weights: " + rec.name + " packed bytes (" + std::to_string(need) +
                                  ") exceed manifest logical_bytes (" + std::to_string(rec.logical_bytes) + ")");
        }
        const size_t slab_bytes = std::max(need, rec.logical_bytes);
        auto& entry = pe.el.groups[size_t(gi)];
        entry.tid = tid;
        entry.part = rec.part;
        entry.first_expert = first_exp;
        entry.count = count;
        entry.layout = lo;
        entry.packed_bytes = need;
        entry.slab_bytes = slab_bytes;
        if (pe.deferred && rt.is_first_pack_pool_object(tid)) {
          // Placed in the shared phase pool for this pack: written there below, no host slab.
          if (!rec.is_pool_resident() || rec.resident_pool_bytes < slab_bytes || rec.has_host_backing()) {
            throw std::logic_error("paged bind_weights: first-pack group " + rec.name +
                                   " has no pool slot of its " + std::to_string(slab_bytes) + " B");
          }
          entry.gpu_accessible = false;
          prep.pool_gis.push_back(gi);
        } else if (rt.is_session_resident_object(tid)) {
          entry.gpu_accessible = false;
          prep.no_host_gis.push_back(gi);
        } else if (rec.host_pageable) {
          entry.gpu_accessible = false;
          prep.pageable_gis.push_back(gi);
        } else {
          entry.gpu_accessible = true;
          prep.pinned_gis.push_back(gi);
          total_pinned_bytes += vmm::round_up(slab_bytes, size_t(256));
        }
      }

      if (total_pinned_bytes > 0) {
        check_pinned_room(m, rt, vmm::round_up(total_pinned_bytes, st.host_granule));
      }
      if (!prep.pinned_gis.empty()) {
        std::vector<std::pair<int, size_t>> batch;
        batch.reserve(prep.pinned_gis.size());
        for (int gi : prep.pinned_gis) {
          const auto& entry = pe.el.groups[size_t(gi)];
          batch.push_back({entry.tid, entry.slab_bytes});
        }
        tbl.ensure_host_backing_batch(batch, HostTier::pinned, &deferred_host_vmm,
                                      defer_pinned_access ? &prep.deferred_access : nullptr);
        for (int gi : prep.pinned_gis) {
          auto& entry = pe.el.groups[size_t(gi)];
          const auto& rec = tbl.get(entry.tid);
          entry.host_ptr = rec.host_ptr();
          entry.gpu_accessible = rec.is_host_gpu_accessible();
        }
      }
      if (!prep.pageable_gis.empty()) {
        std::vector<std::pair<int, size_t>> batch;
        batch.reserve(prep.pageable_gis.size());
        for (int gi : prep.pageable_gis) {
          const auto& entry = pe.el.groups[size_t(gi)];
          batch.push_back({entry.tid, entry.slab_bytes});
        }
        tbl.ensure_host_backing_batch(batch, HostTier::pageable);
        for (int gi : prep.pageable_gis) {
          auto& entry = pe.el.groups[size_t(gi)];
          entry.host_ptr = tbl.get(entry.tid).host_ptr();
          entry.gpu_accessible = false;
        }
      }
      prep.resident_dst.assign(size_t(n_groups), nullptr);
      for (int gi : prep.pool_gis) {
        auto& entry = pe.el.groups[size_t(gi)];
        prep.resident_dst[size_t(gi)] = tbl.current_device_ptr(entry.tid, 0, entry.slab_bytes);
        entry.host_ptr = nullptr;
      }
      for (int gi : prep.no_host_gis) {
        auto& entry = pe.el.groups[size_t(gi)];
        rt.pin_resident_object(entry.tid, entry.slab_bytes);
        uint8_t* const dev_dst = const_cast<uint8_t*>(rt.resident_device_ptr(entry.tid));
        if (pe.deferred) {
          prep.resident_dst[size_t(gi)] = dev_dst;
          entry.host_ptr = nullptr;
        }
      }
      return prep;
    };

    auto copy_packed_layer = [&](PendingExpert& pe) {
      PreparedLayerBacking prep = prepare_layer_backing(pe, /*defer_pinned_access=*/false);
      if (pe.deferred) {
        pack_deferred_layer(pe, prep.resident_dst);
        return;
      }
      for (int gi : prep.no_host_gis) {
        auto& entry = pe.el.groups[size_t(gi)];
        uint8_t* const dev_dst = const_cast<uint8_t*>(rt.resident_device_ptr(entry.tid));
        if (entry.slab_bytes > entry.packed_bytes) {
          CK(cudaMemsetAsync(dev_dst + entry.packed_bytes, 0, entry.slab_bytes - entry.packed_bytes, st.copy_stream));
        }
        mapped_exp.copy_group_to_host(*pe.old_pair, entry.layout, entry.first_expert, entry.count, dev_dst,
                                      entry.slab_bytes, st.copy_stream);
        st.resident_populated[entry.tid] = entry.slab_bytes;
        entry.host_ptr = nullptr;
      }
      auto copy_host_groups = [&](const std::vector<int>& gis) {
        for (int gi : gis) {
          auto& entry = pe.el.groups[size_t(gi)];
          if (entry.slab_bytes > entry.packed_bytes) {
            std::memset(entry.host_ptr + entry.packed_bytes, 0, entry.slab_bytes - entry.packed_bytes);
          }
          mapped_exp.copy_group_to_host(*pe.old_pair, entry.layout, entry.first_expert, entry.count, entry.host_ptr,
                                        entry.slab_bytes, st.copy_stream);
          tbl.add_host_valid_range(entry.tid, 0, entry.slab_bytes);
        }
      };
      copy_host_groups(prep.pinned_gis);
      copy_host_groups(prep.pageable_gis);
    };

    auto finalize_expert_layer = [&](PendingExpert& pe, bool sync_copy = true) {
      const int n_groups = int(pe.el.groups.size());
      // Preserve HybridPool metadata from MappedExpertPair BEFORE detaching/releasing legacy planes.
      const bool had_hybrid = pe.old_pair && (pe.old_pair->cpu_ok != nullptr);
      const HybridTake htake0 = pe.old_pair ? pe.old_pair->hybrid_take[0] : HybridTake{};
      const HybridTake htake1 = pe.old_pair ? pe.old_pair->hybrid_take[1] : HybridTake{};
      const std::atomic<bool>* hpays = pe.old_pair ? pe.old_pair->hybrid_pays : nullptr;
      const volatile uint8_t* hshare = pe.old_pair ? pe.old_pair->hybrid_share : nullptr;
      const int hidx = pe.old_pair ? pe.old_pair->hybrid_index : 0;
      const bool hdown = pe.old_pair && pe.old_pair->hybrid_down && (pe.old_pair->cpu_ok_down != nullptr);
      for (int blk : pe.el.moe_blocks) {
        auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
        moe.described_experts = pe.old_pair->deferred;
        moe.mapped = nullptr;
      }
      mapped_exp.reset_order_identity(*pe.old_pair);
      mapped_exp.release_layer_planes(m, *pe.old_pair);

      // Paged experts are stored in pure logical ID order [0..E-1]: clear route_slots (zero indirection) and ensure
      // every MoeBlock sharing this physical layer carries a shared device route_histogram[2 * E] for UnifiedPlanner.
      uint32_t* shared_hist = nullptr;
      for (int blk : pe.el.moe_blocks) {
        auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
        if (moe.route_histogram) {
          shared_hist = moe.route_histogram;
          break;
        }
      }
      if (!shared_hist && pe.el.n_experts > 0) {
        shared_hist = m->alloc<uint32_t>(2 * size_t(pe.el.n_experts));
        CK(cudaMemset(shared_hist, 0, 2 * size_t(pe.el.n_experts) * sizeof(uint32_t)));
      }
      pe.el.route_histogram = shared_hist;

      CK(cudaMalloc(reinterpret_cast<void**>(&pe.el.dev_bases), size_t(n_groups) * sizeof(const uint8_t*)));
      CK(cudaMalloc(reinterpret_cast<void**>(&pe.el.dev_hosts), size_t(n_groups) * sizeof(const uint8_t*)));
      CK(cudaMalloc(reinterpret_cast<void**>(&pe.el.dev_resident), size_t(pe.el.n_experts) * sizeof(uint8_t)));
      CK(cudaMalloc(reinterpret_cast<void**>(&pe.el.dev_cpu_ok), size_t(pe.el.n_experts) * sizeof(uint8_t)));
      CK(cudaMemsetAsync(pe.el.dev_cpu_ok, 0, size_t(pe.el.n_experts) * sizeof(uint8_t), st.copy_stream));
      CK(cudaHostAlloc(reinterpret_cast<void**>(&pe.el.host_bases_ring),
                       size_t(ExpertLayer::kDevBasesSlots) * size_t(n_groups) * sizeof(const uint8_t*),
                       cudaHostAllocDefault));
      for (int s = 0; s < ExpertLayer::kDevBasesSlots; ++s) {
        CK(cudaEventCreateWithFlags(&pe.el.base_slot_done[s], cudaEventDisableTiming));
        pe.el.base_slot_pending[s] = 0;
      }
      pe.el.last_hosts.assign(static_cast<size_t>(n_groups), nullptr);
      for (int gi = 0; gi < n_groups; ++gi) pe.el.last_hosts[size_t(gi)] = pe.el.groups[size_t(gi)].host_ptr;
      CK(cudaMemcpyAsync(pe.el.dev_hosts, pe.el.last_hosts.data(), size_t(n_groups) * sizeof(const uint8_t*),
                         cudaMemcpyHostToDevice, st.copy_stream));
      if (sync_copy) CK(cudaStreamSynchronize(st.copy_stream));

      for (int blk : pe.el.moe_blocks) {
        auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
        moe.route_histogram = shared_hist;
        moe.route_slots = nullptr;
        moe.paged_group_bases_dev = pe.el.dev_bases;
        moe.paged_group_hosts_dev = pe.el.dev_hosts;
        moe.paged_resident_dev = pe.el.dev_resident;
        moe.paged_gu_data_off = pe.el.layout.gu_data_off;
        moe.paged_gu_scales_off = pe.el.layout.gu_scales_off;
        moe.paged_gu_rs_off = pe.el.layout.gu_rs_off;
        moe.paged_dn_data_off = pe.el.layout.dn_data_off;
        moe.paged_dn_scales_off = pe.el.layout.dn_scales_off;
        moe.paged_dn_rs_off = pe.el.layout.dn_rs_off;
        moe.paged_gu_data_stride = pe.el.layout.gu_data_stride;
        moe.paged_gu_scales_stride = pe.el.layout.gu_scales_stride;
        moe.paged_dn_data_stride = pe.el.layout.dn_data_stride;
        moe.paged_dn_scales_stride = pe.el.layout.dn_scales_stride;
        moe.paged_up_data_off = pe.el.layout.up_data_off;
        moe.paged_up_scales_off = pe.el.layout.up_scales_off;
        moe.paged_up_rs_off = pe.el.layout.up_rs_off;
        moe.paged_up_data_stride = pe.el.layout.up_data_stride;
        moe.paged_up_scales_stride = pe.el.layout.up_scales_stride;
        moe.paged_group_experts = pe.el.group_experts;
        moe.paged_has_rs = pe.el.layout.has_rs;
        // Do not inherit legacy mapped_experts' unmeasured gather[1]=true before measure_paged_gather() runs;
        // otherwise load-time seq_size reserves up to 326 MiB of unused multi-row gather scratch from decode layout.
        moe.paged_gather_r1 = false;
        moe.paged_gather_multi = false;
        moe.paged_cpu_ok_dev = pe.el.dev_cpu_ok;
        moe.paged_hybrid_take[0] = htake0;
        moe.paged_hybrid_take[1] = htake1;
        moe.paged_hybrid_pays = hpays;
        moe.paged_hybrid_share = hshare;
        moe.paged_hybrid_index = hidx;
        moe.paged_hybrid_down = hdown;
        // The paged hybrid computes a gate|up matrix's experts (ensure_paged_hybrid_pool): a separately stored up's
        // layer keeps every expert on the GPU.
        moe.paged_hybrid_ready = had_hybrid && pe.el.group_experts > 0;
        moe.paged_groups.resize(size_t(n_groups));
      }
      st.phys_to_expert[pe.el.physical_layer] = st.expert_layers.size();
      st.expert_layers.push_back(std::move(pe.el));
    };

    double deferred_alloc_s = 0.0, deferred_fin_s = 0.0, deferred_pool_s = 0.0, deferred_sync_s = 0.0;
    // Start queueing NVMe reads FIRST so disk I/O runs continuously while VMM handles are created, mapped, and
    // cuMemSetAccess-committed on a dedicated background thread (overlapping WDDM ~3s access latency with NVMe!).
    queue_deferred_reads();
    // The deferred layers' first-pack groups: one placement for all of them (their slots packed 256 bytes apart, the
    // granules under them mapped once), before any is written.  Their only copy is the one the packer writes there.
    {
      const auto pool_t0 = std::chrono::steady_clock::now();
      std::vector<std::pair<int, size_t>> first_pack;
      for (const PendingExpert& pe : deferred_layers)
        for (int tid : *pe.tids)
          if (rt.is_first_pack_candidate(tid)) first_pack.push_back({tid, tbl.get(tid).logical_bytes});
      if (!first_pack.empty()) {
        const uintptr_t arena_va0 = reinterpret_cast<uintptr_t>(tbl.stream_arena_ptr());
        rt.place_first_pack_in_pool(first_pack);
        if (arena_va0 != 0 && reinterpret_cast<uintptr_t>(tbl.stream_arena_ptr()) != arena_va0)
          m->opened_epoch.fetch_add(1, std::memory_order_relaxed);  // graphs holding the old pool base are stale
      }
      deferred_pool_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pool_t0).count();
    }
    // Map all deferred layers' pinned/pageable host slabs upfront (~25 ms: cuMemCreate + cuMemMap only) and run the
    // heavy WDDM cuMemSetAccess (~80 ms/layer) on a background thread pipelined ahead of NVMe + AVX2 packing!
    std::vector<PreparedLayerBacking> deferred_preps;
    deferred_preps.reserve(deferred_layers.size());
    {
      const auto prep_t0 = std::chrono::steady_clock::now();
      for (auto& pe : deferred_layers) {
        deferred_preps.push_back(prepare_layer_backing(pe, /*defer_pinned_access=*/true));
      }
      deferred_alloc_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - prep_t0).count();
    }
    struct PinnedAccessPipeline {
      std::mutex mu;
      std::condition_variable cv;
      size_t ready_count = 0;
      bool stop = false;
      std::exception_ptr err;
      VmmStats bg_vmm{};
      std::thread worker;
      void wait_layer(size_t idx) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return ready_count > idx || err != nullptr; });
        if (err) std::rethrow_exception(err);
      }
      ~PinnedAccessPipeline() {
        {
          std::lock_guard<std::mutex> lk(mu);
          stop = true;
        }
        if (worker.joinable()) worker.join();
      }
    } access_pipe;
    if (!deferred_layers.empty()) {
      const int dev = rt.host_pool().device();
      access_pipe.worker = std::thread([&, dev] {
        try {
          CK(cudaSetDevice(dev));
          for (size_t li = 0; li < deferred_preps.size(); ++li) {
            {
              std::lock_guard<std::mutex> lk(access_pipe.mu);
              if (access_pipe.stop) return;
            }
            for (const auto& range : deferred_preps[li].deferred_access) {
              tbl.apply_pinned_arena_access(range, &access_pipe.bg_vmm);
            }
            {
              std::lock_guard<std::mutex> lk(access_pipe.mu);
              access_pipe.ready_count = li + 1;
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
    for (size_t li = 0; li < deferred_layers.size(); ++li) {
      auto& pe = deferred_layers[li];
      const auto a0 = std::chrono::steady_clock::now();
      access_pipe.wait_layer(li);
      const auto a1 = std::chrono::steady_clock::now();
      pack_deferred_layer(pe, deferred_preps[li].resident_dst);
      sample_peak_host();
      const auto a2 = std::chrono::steady_clock::now();
      finalize_expert_layer(pe, /*sync_copy=*/false);
      const auto a3 = std::chrono::steady_clock::now();
      sample_peak_host();
      deferred_alloc_s += std::chrono::duration<double>(a1 - a0).count();
      deferred_fin_s += std::chrono::duration<double>(a3 - a2).count();
    }
    if (access_pipe.worker.joinable()) access_pipe.worker.join();
    deferred_host_vmm.add(access_pipe.bg_vmm);
    const auto sync_t0 = std::chrono::steady_clock::now();
    if (!deferred_layers.empty()) CK(cudaStreamSynchronize(st.copy_stream));
    if (deferred_loader) {
      deferred_loader->sync_staging();
      deferred_sync_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - sync_t0).count();
      for (const auto& [tid, slab_bytes] : deferred_device_packed) {
        st.resident_populated[tid] = slab_bytes;
        if (tbl.get(tid).is_pool_resident()) rt.mark_runtime_populated(tid, slab_bytes);
      }
      deferred_device_packed.clear();
      const bool core_reads = deferred_loader->reads_file();
      const LoadTimes lt = deferred_loader->times();
      deferred_loader->finish();  // staging and workers released, the last file pages out of the working set
      deferred_loader.reset();  // every ticket of the core's reads ended
      const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - deferred_t0).count();
      if (m->verbose) {
        std::fprintf(stderr,
                     "flyx-cuda: paged weights: %zu deferred expert layers packed from the file into their groups, "
                     "%.1f MiB in %.2f s (from %s: read=%.2f s, pack=%.2f s, copy=%.2f s, pool=%.2f s, host_wait=%.2f s "
                     "[create=%llu/%.2fs map=%llu/%.2fs bg_acc=%llu(g=%llu)/%.2fs], fin=%.2f s, sync=%.2f s)\n",
                     deferred_layers.size(), double(deferred_packed_bytes) / double(1 << 20), total_s,
                     core_reads ? "the core's reads" : "the mapping", lt.read_s, lt.pack_s, lt.copy_s,
                     deferred_pool_s, deferred_alloc_s,
                     static_cast<unsigned long long>(deferred_host_vmm.create_calls),
                     deferred_host_vmm.create_ms / 1000.0,
                     static_cast<unsigned long long>(deferred_host_vmm.map_calls),
                     deferred_host_vmm.map_ms / 1000.0,
                     static_cast<unsigned long long>(deferred_host_vmm.access_calls),
                     static_cast<unsigned long long>(deferred_host_vmm.access_granules),
                     deferred_host_vmm.access_ms / 1000.0,
                     deferred_fin_s, deferred_sync_s);
      }
    }

    // Phase A: layers with cold WeightPages first, freeing old cold pinned pages right after each layer so
    // pinned headroom stays high for subsequent layers (tiers strictly obey tbl.get(tid).host_pageable).
    for (auto& pe : phase_a) {
      copy_packed_layer(pe);
      CK(cudaStreamSynchronize(st.copy_stream));
      sample_peak_host();
      finalize_expert_layer(pe);
      sample_peak_host();
    }

    // Phase B: all-resident layers (tiers strictly obey tbl.get(tid).host_pageable); migrate layers needing
    // host copies first so legacy VRAM is freed before session-permanent resident layers pin fixed-VA VRAM directly.
    auto layer_has_session_resident = [&](const PendingExpert& pe) {
      for (int tid : *pe.tids) {
        if (rt.is_session_resident_object(tid)) return true;
      }
      return false;
    };
    for (int pass = 0; pass < 2; ++pass) {
      for (auto& pe : phase_b) {
        if (layer_has_session_resident(pe) != (pass == 1)) continue;
        copy_packed_layer(pe);
        CK(cudaStreamSynchronize(st.copy_stream));
        sample_peak_host();
        finalize_expert_layer(pe);
        sample_peak_host();
      }
    }
    if (st.workers()) {
      sync_hybrid_planes_quiesced(st, tbl);
      st.workers()->resume();
    }
  }

  // A candidate no deferred layer packed (none migrated, or its layer was not in the plan's groups) keeps the
  // fixed-VA session residency it always had.
  rt.adopt_first_pack_candidates();

  // 3. Migrate dense layers 0..P-1 and head (host-backed first, then session-permanent resident).
  for (int pass = 0; pass < 2; ++pass) {
    for (const auto& [p, tid] : dense_tids) {
      if (p < 0 || size_t(p) >= phys_wls.size())
        throw std::out_of_range("paged bind_weights: dense_weights layer " + std::to_string(p) + " out of range");
      if (rt.is_session_resident_object(tid) != (pass == 1)) continue;
      migrate_dense_obj(tid, ObjectClass::dense_weights, p, phys_wls[size_t(p)]);
    }
    if (head_wl >= 0 && rt.is_session_resident_object(head_tid) == (pass == 1)) {
      const int hw[1] = {head_wl};
      migrate_dense_obj(head_tid, ObjectClass::head_weights, -1, hw);
    }
    for (const auto& [part, drafter_tid] : drafter_tids) {
      if (drafter_probes.empty() || rt.is_session_resident_object(drafter_tid) != (pass == 1)) continue;
      DrafterImageProbe& probe = drafter_probes[size_t(part)];
      if (probe.total_bytes > 0) {
        const auto& rec = tbl.get(drafter_tid);
        const size_t slab_bytes = std::max(probe.total_bytes, rec.logical_bytes);
        DenseObject obj;
        obj.tid = drafter_tid;
        obj.kind = ObjectClass::drafter_weights;
        obj.layer_index = -1;
        obj.blocks = std::move(probe.blocks);
        obj.packed_bytes = probe.total_bytes;
        if (rt.is_session_resident_object(drafter_tid)) {
          rt.pin_resident_object(drafter_tid, slab_bytes);
          uint8_t* const dev_dst = const_cast<uint8_t*>(rt.resident_device_ptr(drafter_tid));
          for (const auto& pl : probe.planes) {
            CK(cudaMemcpyAsync(dev_dst + pl.offset, pl.src, pl.bytes, cudaMemcpyDeviceToDevice, st.copy_stream));
          }
          if (slab_bytes > probe.total_bytes) {
            CK(cudaMemsetAsync(dev_dst + probe.total_bytes, 0, slab_bytes - probe.total_bytes, st.copy_stream));
          }
          CK(cudaStreamSynchronize(st.copy_stream));
          for (const auto& pl : probe.planes) m->release(pl.src, pl.bytes);
          obj.fixups = std::move(probe.fixups);
          st.resident_populated[drafter_tid] = slab_bytes;
        } else {
          HostTier tier = rec.host_pageable ? HostTier::pageable : HostTier::pinned;
          if (tier == HostTier::pinned &&
              vmm::round_up(slab_bytes, st.host_granule) > available_pinned_room(m, rt)) {
            tier = HostTier::pageable;
          }
          if (tier == HostTier::pinned) {
            check_pinned_room(m, rt, vmm::round_up(slab_bytes, st.host_granule));
          }
          tbl.ensure_host_backing(drafter_tid, slab_bytes, tier);
          uint8_t* const host_dst = tbl.get(drafter_tid).host_ptr();
          for (const auto& pl : probe.planes) {
            CK(cudaMemcpyAsync(host_dst + pl.offset, pl.src, pl.bytes, cudaMemcpyDeviceToHost, st.copy_stream));
          }
          CK(cudaStreamSynchronize(st.copy_stream));
          if (slab_bytes > probe.total_bytes) {
            std::memset(host_dst + probe.total_bytes, 0, slab_bytes - probe.total_bytes);
          }
          for (const auto& pl : probe.planes) m->release(pl.src, pl.bytes);
          sample_peak_host();
          obj.fixups = std::move(probe.fixups);
          tbl.add_host_valid_range(drafter_tid, 0, slab_bytes);
        }
        sample_peak_host();
        const size_t idx = st.dense_objs.size();
        for (int blk : obj.blocks) st.block_to_dense[blk] = idx;
        st.drafter_obj_idx.push_back(int(idx));
        st.dense_objs.push_back(std::move(obj));
      }
    }
  }

  if (any_deferred) {
    for (const auto& blk : m->blocks) {
      if (const auto* moe = std::get_if<MoeBlock>(&blk); moe && moe->mapped && moe->mapped->deferred)
        throw std::logic_error("paged bind_weights: a deferred expert layer was left unpacked");
    }
  }

  const auto migrated_t = std::chrono::steady_clock::now();
  st.migrated = true;
  m->pinned_weight_bytes.store(tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);

  // Raise Windows' working-set minimum and VirtualLock committed pageable weight ranges (not WDDM GPU pinned memory)
  // so Windows' balance-set trimmer cannot compress (6-7 GB/s) or page out (1.2-4.4 GB/s) late-pass weights while
  // they fit in RAM. Leave at least the plan's pinned host_pool + stage_ring + 1 GiB OS reserve unlocked so
  // cudaHostAlloc / cuMemCreate(HOST) never contend against VirtualLock.
  const size_t pinned_total = tbl.weight_pinned_host_bytes();
  const size_t pageable_total = tbl.weight_pageable_host_bytes();
  size_t no_host_resident_total = 0;
  for (const auto& d : st.dense_objs) {
    if (!tbl.get(d.tid).has_host_backing() && rt.is_session_resident_object(d.tid)) {
      no_host_resident_total += tbl.get(d.tid).logical_bytes;
    }
  }
  for (const auto& el : st.expert_layers) {
    for (const auto& ge : el.groups) {
      if (!ge.host_ptr && (rt.is_session_resident_object(ge.tid) || rt.is_first_pack_pool_object(ge.tid)))
        no_host_resident_total += ge.slab_bytes;
    }
  }
  WorkingSetFloorResult ws_floor{};
  size_t ws_locked_total = 0;
  if (pageable_total > 0) {
    const size_t rem_pinned_need =
        rt.reserved_host_pool_bytes() > pinned_total ? (rt.reserved_host_pool_bytes() - pinned_total) : 0;
    const size_t lock_budget = pageable_ws_lock_budget(pageable_total, sample_process_memory(), rem_pinned_need);
    if (lock_budget > 0) {
      ws_locked_total = tbl.lock_pageable_working_set(lock_budget, &ws_floor);
    }
  }
  const auto ws_lock_t = std::chrono::steady_clock::now();
  if (pageable_total > 0) {
    // Pre-allocate the shared 4 x 16 MiB Write-Combined H2D ring and spawn the unified striped memcpy workers at
    // load so the first post-pass decode populate pays zero cudaHostAlloc or thread-creation latency.
    rt.transfer_engine().ensure_wc_ring();
    rt.transfer_engine().ensure_workers();
  }
  const auto migrate_t1 = std::chrono::steady_clock::now();
  if (m->verbose) {
    sample_peak_host();
    const ProcessMemorySample pm_after = sample_process_memory();
    std::fprintf(stderr,
                 "flyx-cuda: paged weights migrated: %zu dense/embed/head objects, %zu expert layers, "
                 "host_pinned=%.1f MiB, host_pageable=%.1f MiB, session_resident_no_host=%.1f MiB, "
                 "ws_floor=%.1f MiB (hard=%d, err=%u), ws_locked=%.1f MiB, ws=%.1f MiB, avail_phys=%.1f MiB, "
                 "legacy_freed=%.1f MiB, peak_host=%.1f MiB, legacy_dev=%.1f MiB, migrate_total=%.2f s, migrate_build_copy=%.2f s, ws_lock=%.2f s, xfer_prep=%.2f s\n",
                 st.dense_objs.size(), st.expert_layers.size(), double(pinned_total) / double(1 << 20),
                 double(pageable_total) / double(1 << 20), double(no_host_resident_total) / double(1 << 20),
                 double(ws_floor.applied_min_bytes) / double(1 << 20), int(ws_floor.hard_min), ws_floor.os_error,
                 double(ws_locked_total) / double(1 << 20), double(pm_after.working_set_bytes) / double(1 << 20),
                 double(pm_after.avail_phys_bytes) / double(1 << 20), double(legacy_before) / double(1 << 20),
                 double(peak_host_bytes) / double(1 << 20), double(m->bytes) / double(1 << 20),
                  std::chrono::duration<double>(migrate_t1 - migrate_t0).count(),
                  std::chrono::duration<double>(migrated_t - migrate_t0).count(),
                  std::chrono::duration<double>(ws_lock_t - migrated_t).count(),
                  std::chrono::duration<double>(migrate_t1 - ws_lock_t).count());
  }
  // Every deferred layer is in its groups: the weight descriptions bind kept for them are done with.
  if (any_deferred) m->clear_deferred_expert_weights();
}

#endif
void materialize_from_disk(flyx_bmodel* m, PagedWeightsState& st) {
  const auto mat_t0 = std::chrono::steady_clock::now();
  if (!m || !m->skeleton || !m->paged)
    throw std::logic_error("paged bind_weights: materialize_from_disk without skeleton or paged runtime");
  PagedRuntime& rt = *m->paged;
  ObjectTable& tbl = rt.objects();
  SkeletonData& sk = *m->skeleton;
  const flyx_model_desc& sd = sk.desc;
  const auto& wlayers = sk.weight_layers;
  st.owner_model = m;
  st.n_weight_layers = wlayers.size();
  CK(cudaGetDevice(&st.device));
  st.host_granule = vmm::granularity(/*host=*/true, st.device);
  if (!st.copy_stream) CK(create_stream_flags(&st.copy_stream, cudaStreamNonBlocking));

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
    bool is_device = false;
    bool is_pageable = false;
    bool is_pinned = false;
  };
  std::vector<PendingDense> dense_list;
  auto push_dense = [&](int tid, ObjectClass kind, int layer_index, std::span<const int> wls,
                        std::span<const int> raw_blocks) {
    if (tid < 0) return;
    PendingDense pd;
    pd.tid = tid;
    pd.kind = kind;
    pd.layer_index = layer_index;
    pd.wls.assign(wls.begin(), wls.end());
    for (int bi : raw_blocks) {
      if (bi >= 0 && bi < sd.n_blocks && sk.block_is_paged[size_t(bi)]) pd.blocks.push_back(bi);
    }
    if (pd.blocks.empty()) return;
    const auto& rec = tbl.get(tid);
    pd.slab_bytes = rec.logical_bytes;
    pd.is_device = rt.is_session_resident_object(tid);
    pd.is_pageable = !pd.is_device && rec.host_pageable;
    pd.is_pinned = !pd.is_device && !rec.host_pageable;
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
      push_dense(tid, ObjectClass::drafter_weights, -1, {}, part_blocks[size_t(part)]);
    }
  }

  // 2. Assemble all packable expert layers.
  struct PendingSkelExpert {
    int phys = -1;
    std::shared_ptr<const PagedExpertLayer> layer;
    const std::vector<int>* tids = nullptr;
    ExpertLayer el;
    std::vector<int> pinned_gis, pageable_gis, no_host_gis, pool_gis;
    std::vector<uint8_t*> resident_dst;
    std::vector<ObjectTable::PinnedAccessRange> deferred_access;
  };
  std::vector<PendingSkelExpert> exp_list;
  if (pack_experts) {
    exp_list.reserve(expert_tids.size());
    for (const auto& [p, tids] : expert_tids) {
      auto lit = sk.expert_layers.find(p);
      if (lit == sk.expert_layers.end() || !lit->second) continue;
      if (p < 0 || size_t(p) >= sk.phys_wls.size())
        throw std::out_of_range("paged bind_weights: expert_group layer " + std::to_string(p) + " out of range");
      PendingSkelExpert pe;
      pe.phys = p;
      pe.layer = lit->second;
      pe.tids = &tids;
      pe.el.physical_layer = p;
      pe.el.weight_layers = sk.phys_wls[size_t(p)];
      for (int wl : sk.phys_wls[size_t(p)]) {
        for (int bi : wlayers[size_t(wl)].blocks) {
          if (sd.blocks[bi].kind == FLYX_BLOCK_MOE) pe.el.moe_blocks.push_back(bi);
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
  WeightLoader L(m, sd);
  if (L.reads_file()) {
    for (const PendingDense& pd : dense_list) {
      for (int bi : pd.blocks) queue_block_dense_reads(L, sd, bi, /*to_host=*/!pd.is_device);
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
        rt.pin_resident_object(pd.tid, pd.slab_bytes);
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
        if (rt.is_first_pack_pool_object(tid)) {
          if (!rec.is_pool_resident() || rec.resident_pool_bytes < slab_bytes || rec.has_host_backing())
            throw std::logic_error("paged bind_weights: first-pack group " + rec.name + " has no pool slot");
          entry.gpu_accessible = false;
          pe.pool_gis.push_back(gi);
        } else if (rt.is_session_resident_object(tid)) {
          entry.gpu_accessible = false;
          pe.no_host_gis.push_back(gi);
        } else if (rec.host_pageable) {
          entry.gpu_accessible = false;
          pe.pageable_gis.push_back(gi);
        } else {
          entry.gpu_accessible = true;
          pe.pinned_gis.push_back(gi);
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

  // Background WDDM cuMemSetAccess pipeline: item 0 = dense pinned ranges, items 1..E = expert layers 0..E-1.
  struct SkelAccessPipeline {
    std::mutex mu;
    std::condition_variable cv;
    size_t ready_count = 0;
    bool stop = false;
    std::exception_ptr err;
    VmmStats bg_vmm{};
    std::thread worker;
    void wait_item(size_t idx) {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return ready_count > idx || err != nullptr; });
      if (err) std::rethrow_exception(err);
    }
    ~SkelAccessPipeline() {
      {
        std::lock_guard<std::mutex> lk(mu);
        stop = true;
      }
      if (worker.joinable()) worker.join();
    }
  } access_pipe;
  {
    const int dev = rt.host_pool().device();
    access_pipe.worker = std::thread([&, dev] {
      try {
        CK(cudaSetDevice(dev));
        for (const auto& range : dense_deferred_access) tbl.apply_pinned_arena_access(range, &access_pipe.bg_vmm);
        {
          std::lock_guard<std::mutex> lk(access_pipe.mu);
          access_pipe.ready_count = 1;
        }
        access_pipe.cv.notify_all();
        for (size_t li = 0; li < exp_list.size(); ++li) {
          {
            std::lock_guard<std::mutex> lk(access_pipe.mu);
            if (access_pipe.stop) return;
          }
          for (const auto& range : exp_list[li].deferred_access)
            tbl.apply_pinned_arena_access(range, &access_pipe.bg_vmm);
          {
            std::lock_guard<std::mutex> lk(access_pipe.mu);
            access_pipe.ready_count = 2 + li;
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
  bool head_gpu_ok = false;
  bool head_is_tied = false;
  bool dspark_gpu_ok = true;
  int tied_heads = 0;
  size_t dense_bytes_total = 0;
  {
    const auto w0 = std::chrono::steady_clock::now();
    access_pipe.wait_item(0);
    const auto d0 = std::chrono::steady_clock::now();
    host_wait_s += std::chrono::duration<double>(d0 - w0).count();
    for (const PendingDense& pd : dense_list) {
      uint8_t* const dst =
          pd.slab_bytes == 0 ? nullptr
                             : (pd.is_device ? const_cast<uint8_t*>(rt.resident_device_ptr(pd.tid))
                                             : tbl.get(pd.tid).host_ptr());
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
      const bool pd_gpu_ok = pd.is_device || tbl.get(pd.tid).is_host_gpu_accessible();

      for (int bi : pd.blocks) {
        std::shared_ptr<const PagedExpertLayer> def;
        if (sd.blocks[bi].kind == FLYX_BLOCK_MOE) {
          auto it = sk.expert_layers.find(pd.layer_index);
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
                                        tied_src, matched_embed_w, existing_ple);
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
          if (pd.kind == ObjectClass::head_weights) head_gpu_ok = pd_gpu_ok;
          if (matched_embed_w >= 0 && embed_slab_base && st.embed_obj_idx >= 0) {
            tied_head_to_embed[bi] = matched_embed_bi;
            if (pd.kind == ObjectClass::head_weights) head_is_tied = true;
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
        if (pd.is_device) CK(cudaMemsetAsync(dst + sink.cursor, 0, slack, st.copy_stream));
        else std::memset(dst + sink.cursor, 0, slack);
      }
      obj.packed_bytes = sink.cursor;
      dense_bytes_total += sink.cursor;
      if (pd.is_device) {
        device_packed_tids.push_back({pd.tid, pd.slab_bytes});
      } else if (pd.slab_bytes > 0) {
        tbl.add_host_valid_range(pd.tid, 0, pd.slab_bytes);
      }
      L.trim_read();

      const size_t idx = st.dense_objs.size();
      for (int bi : obj.blocks) st.block_to_dense[bi] = idx;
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
        head_is_tied = true;
        head_gpu_ok = embed_gpu_ok;
        ++tied_heads;
        collect_block_slab_fixups(m->blocks[size_t(bi)], embed_slab_base, embed_slab_bytes,
                                  &st.dense_objs[size_t(st.embed_obj_idx)].fixups);
      }
    }
    // Re-assign disjoint per-row tap offsets across materialized tap-consuming drafters (bind_single_block creates
    // fresh DFlashBlock/DSparkBlock structs with feats_offset=0).
    {
      int64_t tap_off = 0;
      for (Block& blk : m->blocks) {
        if (auto* df = std::get_if<DFlashBlock>(&blk)) {
          df->feats_offset = int(tap_off);
          tap_off += int64_t(df->n_taps) * df->target_hidden;
        } else if (auto* ds = std::get_if<DSparkBlock>(&blk)) {
          ds->feats_offset = int(tap_off);
          tap_off += int64_t(ds->n_taps) * m->hidden;
        } else if (auto* e = std::get_if<Eagle4Block>(&blk)) {
          e->feats_offset = int(tap_off);
          tap_off += int64_t(e->n_taps) * e->target_hidden;
        }
      }
    }
    if (st.embed_obj_idx >= 0) {
      st.embed_tied_heads = tied_heads;
      st.embed_drafters = embed_drafter_readers(m, st.embed_block);
      if (st.embed_tied_heads > 0 || st.embed_drafters.rounds || st.embed_drafters.context ||
          embed_blocks_materialized > 1)
        st.embed_kept = true;
    }
    dense_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
  }

  // 6. Materialize all expert layers directly Disk -> Final Slab (AVX2 direct-to-host / async-to-VRAM).
  size_t expert_bytes_total = 0;
  for (size_t li = 0; li < exp_list.size(); ++li) {
    PendingSkelExpert& pe = exp_list[li];
    const auto w0 = std::chrono::steady_clock::now();
    access_pipe.wait_item(1 + li);
    const auto e0 = std::chrono::steady_clock::now();
    host_wait_s += std::chrono::duration<double>(e0 - w0).count();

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
          CK(cudaMemsetAsync(t.base + gap.offset, 0, gap.bytes, st.copy_stream));
          any_dev_gap = true;
        } else {
          std::memset(t.base + gap.offset, 0, gap.bytes);
        }
      }
    }
    if (any_dev_gap) CK(cudaStreamSynchronize(st.copy_stream));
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
    const auto f0 = std::chrono::steady_clock::now();
    expert_s += std::chrono::duration<double>(f0 - e0).count();

    // Finalize ExpertLayer tables and wire MoeBlock paged pointers.
    uint32_t* shared_hist = nullptr;
    if (pe.el.n_experts > 0) {
      shared_hist = m->alloc<uint32_t>(2 * size_t(pe.el.n_experts));
      CK(cudaMemsetAsync(shared_hist, 0, 2 * size_t(pe.el.n_experts) * sizeof(uint32_t), st.copy_stream));
    }
    pe.el.route_histogram = shared_hist;
    CK(cudaMalloc(reinterpret_cast<void**>(&pe.el.dev_bases), size_t(n_groups) * sizeof(const uint8_t*)));
    CK(cudaMalloc(reinterpret_cast<void**>(&pe.el.dev_hosts), size_t(n_groups) * sizeof(const uint8_t*)));
    CK(cudaMalloc(reinterpret_cast<void**>(&pe.el.dev_resident), size_t(pe.el.n_experts) * sizeof(uint8_t)));
    CK(cudaMalloc(reinterpret_cast<void**>(&pe.el.dev_cpu_ok), size_t(pe.el.n_experts) * sizeof(uint8_t)));
    CK(cudaMemsetAsync(pe.el.dev_cpu_ok, 0, size_t(pe.el.n_experts) * sizeof(uint8_t), st.copy_stream));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&pe.el.host_bases_ring),
                     size_t(ExpertLayer::kDevBasesSlots) * size_t(n_groups) * sizeof(const uint8_t*),
                     cudaHostAllocDefault));
    for (int s = 0; s < ExpertLayer::kDevBasesSlots; ++s) {
      CK(cudaEventCreateWithFlags(&pe.el.base_slot_done[s], cudaEventDisableTiming));
      pe.el.base_slot_pending[s] = 0;
    }
    pe.el.last_hosts.assign(size_t(n_groups), nullptr);
    for (int gi = 0; gi < n_groups; ++gi) pe.el.last_hosts[size_t(gi)] = pe.el.groups[size_t(gi)].host_ptr;
    CK(cudaMemcpyAsync(pe.el.dev_hosts, pe.el.last_hosts.data(), size_t(n_groups) * sizeof(const uint8_t*),
                       cudaMemcpyHostToDevice, st.copy_stream));

    for (int bi : pe.el.moe_blocks) {
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(bi)]);
      moe.described_experts = pe.layer;
      moe.mapped = nullptr;
      moe.route_histogram = shared_hist;
      moe.route_slots = nullptr;
      moe.paged_group_bases_dev = pe.el.dev_bases;
      moe.paged_group_hosts_dev = pe.el.dev_hosts;
      moe.paged_resident_dev = pe.el.dev_resident;
      moe.paged_gu_data_off = pe.el.layout.gu_data_off;
      moe.paged_gu_scales_off = pe.el.layout.gu_scales_off;
      moe.paged_gu_rs_off = pe.el.layout.gu_rs_off;
      moe.paged_dn_data_off = pe.el.layout.dn_data_off;
      moe.paged_dn_scales_off = pe.el.layout.dn_scales_off;
      moe.paged_dn_rs_off = pe.el.layout.dn_rs_off;
      moe.paged_gu_data_stride = pe.el.layout.gu_data_stride;
      moe.paged_gu_scales_stride = pe.el.layout.gu_scales_stride;
      moe.paged_dn_data_stride = pe.el.layout.dn_data_stride;
      moe.paged_dn_scales_stride = pe.el.layout.dn_scales_stride;
      moe.paged_up_data_off = pe.el.layout.up_data_off;
      moe.paged_up_scales_off = pe.el.layout.up_scales_off;
      moe.paged_up_rs_off = pe.el.layout.up_rs_off;
      moe.paged_up_data_stride = pe.el.layout.up_data_stride;
      moe.paged_up_scales_stride = pe.el.layout.up_scales_stride;
      moe.paged_group_experts = pe.el.group_experts;
      moe.paged_has_rs = pe.el.layout.has_rs;
      moe.paged_gather_r1 = false;
      moe.paged_gather_multi = false;
      moe.paged_cpu_ok_dev = pe.el.dev_cpu_ok;
      moe.paged_hybrid_ready = false;
      moe.paged_groups.resize(size_t(n_groups));
    }
    st.phys_to_expert[pe.el.physical_layer] = st.expert_layers.size();
    st.expert_layers.push_back(std::move(pe.el));
    fin_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - f0).count();
  }

  // 7. Single join & sync, build optional 1-bit draft head, lock pageable working set, and free skeleton metadata.
  if (access_pipe.worker.joinable()) access_pipe.worker.join();
  host_vmm.add(access_pipe.bg_vmm);
  const auto s0 = std::chrono::steady_clock::now();
  CK(cudaStreamSynchronize(st.copy_stream));
  L.sync_staging();
  sync_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
  for (const auto& [tid, slab_bytes] : device_packed_tids) {
    st.resident_populated[tid] = slab_bytes;
    rt.mark_runtime_populated(tid, slab_bytes);
  }
  const bool core_reads = L.reads_file();
  const LoadTimes lt = L.times();
  L.finish();

  if (m->dv_block >= 0) {
    // Precompute DV selector token tables (sel_ta, sel_tb) directly into DV header drafter_weights tail so they move
    // with the drafter slab instead of allocating fixed VRAM.
    auto& v = std::get<DvBlock>(m->blocks[size_t(m->dv_block)]);
    DenseObject* dv_obj = nullptr;
    if (auto it = st.block_to_dense.find(m->dv_block); it != st.block_to_dense.end())
      dv_obj = &st.dense_objs[it->second];
    if (dv_obj && v.vocab > 0 && v.sel_rank > 0) {
      const auto& rec = tbl.get(dv_obj->tid);
      const bool on_device = rt.is_session_resident_object(dv_obj->tid);
      uint8_t* const base =
          on_device ? const_cast<uint8_t*>(rt.resident_device_ptr(dv_obj->tid)) : rec.host_ptr();
      const size_t slab_bytes = rec.logical_bytes;
      const size_t needed_end = advance_paged_dv_tables_tail(m, dv_obj->packed_bytes);
      if (base && needed_end <= slab_bytes) {
        auto align256 = [](size_t x) -> size_t { return (x + 255) & ~size_t(255); };
        const size_t one_bytes = size_t(v.vocab) * size_t(v.sel_rank) * sizeof(float);
        const size_t ta_off = align256(dv_obj->packed_bytes);
        const size_t tb_off = align256(ta_off + one_bytes);
        if (build_dv_tables_into(m, m->dv_block, reinterpret_cast<float*>(base + ta_off),
                                 reinterpret_cast<float*>(base + tb_off), on_device)) {
          v.sel_ta = reinterpret_cast<float*>(base + ta_off);
          v.sel_tb = reinterpret_cast<float*>(base + tb_off);
          v.sel_tables_paged = true;
          DvBlock* vp = &v;
          dv_obj->fixups.push_back({ta_off, [vp](uint8_t* p) { vp->sel_ta = reinterpret_cast<float*>(p); }});
          dv_obj->fixups.push_back({tb_off, [vp](uint8_t* p) { vp->sel_tb = reinterpret_cast<float*>(p); }});
          dv_obj->packed_bytes = tb_off + one_bytes;
          dense_bytes_total += 2 * one_bytes;
        }
      }
    }
  }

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
        const bool on_device = rt.is_session_resident_object(target_obj->tid);
        uint8_t* const base =
            on_device ? const_cast<uint8_t*>(rt.resident_device_ptr(target_obj->tid)) : rec.host_ptr();
        const size_t slab_bytes = rec.logical_bytes;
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
                                     reinterpret_cast<bf16*>(base + scales_off), on_device, "paged draft head")) {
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
          if (sh_plan.dspark_markov && dspark_gpu_ok && m->dspark_block >= 0) {
            auto& ds = std::get<DSparkBlock>(m->blocks[size_t(m->dspark_block)]);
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
        }
      }
    }
    bool all_draft_heads_gpu_ok = head_gpu_ok && (!head_is_tied || embed_gpu_ok) && dspark_gpu_ok;
    if (m->kv_shared_mtp_block >= 0) {
      const auto& g = std::get<KvSharedMtpBlock>(m->blocks[size_t(m->kv_shared_mtp_block)]);
      if (!g.n_centroids && !head_weight_gpu_ok(g.head)) all_draft_heads_gpu_ok = false;
    }
    if (m->mtp_block >= 0) {
      const auto& t = std::get<MtpBlock>(m->blocks[size_t(m->mtp_block)]);
      if (!head_weight_gpu_ok(t.head)) all_draft_heads_gpu_ok = false;
    }
    if (all_draft_heads_gpu_ok) make_draft_weights(m);
  }

  st.migrated = true;
  st.from_skeleton = true;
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
        rt.reserved_host_pool_bytes() > pinned_total ? (rt.reserved_host_pool_bytes() - pinned_total) : 0;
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

}  // namespace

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
    for (flyx_res_object& fo : *objects) {
      const auto kind = static_cast<ObjectClass>(fo.kind);
      if (kind == ObjectClass::embed_weights && st.embed_obj_idx >= 0) {
        raise_bytes(fo, st.dense_objs[size_t(st.embed_obj_idx)].packed_bytes);
      } else if (kind == ObjectClass::head_weights && st.head_obj_idx >= 0) {
        raise_bytes(fo, st.dense_objs[size_t(st.head_obj_idx)].packed_bytes);
      } else if (kind == ObjectClass::dense_weights && fo.owner_kind == 1) {
        if (auto it = st.phys_to_dense.find(fo.owner_index); it != st.phys_to_dense.end()) {
          raise_bytes(fo, st.dense_objs[it->second].packed_bytes);
        }
      } else if (kind == ObjectClass::drafter_weights) {
        for (int idx : st.drafter_obj_idx) {
          const DenseObject& obj = st.dense_objs[size_t(idx)];
          if (m->paged->objects().get(obj.tid).part == fo.part) {
            set_exact_bytes(fo, obj.packed_bytes);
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
      for (int bi : sk.weight_layers[size_t(sk.embed_wl)].blocks) {
        if (sd.blocks[bi].kind == FLYX_BLOCK_EMBED) {
          if (const auto* eb = std::get_if<EmbedBlock>(&m->blocks[size_t(bi)]))
            tied_embeds.emplace(sd.blocks[bi].embed.table, eb);
        }
      }
    }
    auto measure_blocks = [&](std::span<const int> blocks, bool check_tied_embed) -> uint64_t {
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
        (void)bind_single_block(L, sd, bi, sk.sm, sk.dq, sk.hc_dq, sk.is_draft[size_t(bi)] != 0, def, tied_src,
                                matched_embed_w, existing_ple);
      }
      return sink.cursor;
    };
    std::vector<std::vector<int>> drafter_parts;
    int sh_part = -1;
    PagedSignHeadPlan sh_plan;
    for (flyx_res_object& fo : *objects) {
      const auto kind = static_cast<ObjectClass>(fo.kind);
      if (kind == ObjectClass::embed_weights && sk.embed_wl >= 0) {
        raise_bytes(fo, measure_blocks(sk.weight_layers[size_t(sk.embed_wl)].blocks, false));
      } else if (kind == ObjectClass::head_weights && sk.head_wl >= 0) {
        raise_bytes(fo, measure_blocks(sk.weight_layers[size_t(sk.head_wl)].blocks, true));
      } else if (kind == ObjectClass::dense_weights && fo.owner_kind == 1 && fo.owner_index >= 0 &&
                 size_t(fo.owner_index) < sk.phys_wls.size()) {
        std::vector<int> blks;
        for (int wl : sk.phys_wls[size_t(fo.owner_index)])
          for (int bi : sk.weight_layers[size_t(wl)].blocks) blks.push_back(bi);
        raise_bytes(fo, measure_blocks(blks, false));
      } else if (kind == ObjectClass::drafter_weights) {
        if (drafter_parts.empty()) {
          drafter_parts = drafter_part_blocks(m);
          sh_part = paged_sign_head_drafter_part(m, drafter_parts);
          if (sh_part >= 0) sh_plan = plan_paged_sign_heads(m);
        }
        if (fo.part >= 0 && size_t(fo.part) < drafter_parts.size()) {
          const auto& pblks = drafter_parts[size_t(fo.part)];
          uint64_t bytes = measure_blocks(pblks, false);
          if (m->dv_block >= 0 && std::find(pblks.begin(), pblks.end(), m->dv_block) != pblks.end()) {
            bytes = advance_paged_dv_tables_tail(m, size_t(bytes));
          }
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

#ifdef FLYX_TEST_LEGACY_BIND
  if (!m->offload || !m->offload->layers() || m->offload->layers()->weight_layers().empty()) return;
  auto* ring = m->offload->layers();
  const auto& wlayers = ring->weight_layers();

  int embed_wl = -1, head_wl = -1;
  std::vector<int> dense_wl;
  std::vector<DrafterImageProbe> drafter_parts;  // probed on the first drafter_weights object
  for (int i = 0; i < int(wlayers.size()); ++i) {
    if (wlayers[size_t(i)].kind == FLYX_WEIGHT_EMBED) embed_wl = i;
    else if (wlayers[size_t(i)].kind == FLYX_WEIGHT_HEAD) head_wl = i;
    else if (wlayers[size_t(i)].kind == FLYX_WEIGHT_DENSE_LAYER) dense_wl.push_back(i);
  }

  std::vector<std::vector<int>> phys_wls;
  std::unordered_map<uint64_t, int> owner_key_to_phys;
  for (int wl : dense_wl) {
    uint64_t key = 0;
    for (int blk : wlayers[size_t(wl)].blocks) {
      if (const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(blk)]);
          moe && moe->mapped && moe->mapped->weights.first >= 0) {
        key = (uint64_t(1u) << 63) | (uint64_t(uint32_t(moe->mapped->weights.first)) << 32) |
              uint64_t(uint32_t(moe->mapped->weights.second));
        break;
      }
    }
    if (!key) {
      for (int blk : wlayers[size_t(wl)].blocks) {
        if (const void* bk = ring->first_band_key(blk)) {
          key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bk)) & ~(uint64_t(1u) << 63);
          break;
        }
      }
    }
    if (key) {
      auto it = owner_key_to_phys.find(key);
      if (it != owner_key_to_phys.end()) {
        phys_wls[size_t(it->second)].push_back(wl);
        continue;
      }
      const int p = int(phys_wls.size());
      owner_key_to_phys.emplace(key, p);
      phys_wls.push_back({wl});
    } else {
      phys_wls.push_back({wl});
    }
  }

  auto probe_dense = [&](std::span<const int> wl_list) -> uint64_t {
    std::vector<int> blocks;
    for (int wl : wl_list) {
      if (wl < 0 || size_t(wl) >= wlayers.size()) continue;
      for (int blk : wlayers[size_t(wl)].blocks) blocks.push_back(blk);
    }
    if (blocks.empty()) return 0;
    return ring->extract_blocks_for_paged(m, blocks, nullptr, 0, nullptr).total_bytes;
  };

  // As migrate_weights decides: separately stored gate/up layers migrate with expert_group objects in the plan, and
  // a plan of none raises no expert bytes; describe_paged_group refuses a separate layout its groups cannot carry.
  const bool migrate_experts = m->offload->maps_experts();

  for (flyx_res_object& fo : *objects) {
    const auto kind = static_cast<ObjectClass>(fo.kind);
    if (kind == ObjectClass::embed_weights && embed_wl >= 0) {
      // The ring's part of the embedding's layer, else a kept embedding's own allocations (probe_kept_embed); one
      // that stays carved or elsewhere raises nothing: the object holds none of it.
      const auto& blocks = wlayers[size_t(embed_wl)].blocks;
      raise_bytes(fo, probe_object_image(m, *ring, ObjectClass::embed_weights, blocks, nullptr).total);
    } else if (kind == ObjectClass::head_weights && head_wl >= 0) {
      // The ring's part of the head's layer (output_hc's COLLAPSE, the head unless kept) and a kept head's planes.
      const auto& blocks = wlayers[size_t(head_wl)].blocks;
      raise_bytes(fo, probe_object_image(m, *ring, ObjectClass::head_weights, blocks, nullptr).total);
    } else if (kind == ObjectClass::dense_weights && fo.owner_kind == 1 && fo.owner_index >= 0 &&
               size_t(fo.owner_index) < phys_wls.size()) {
      raise_bytes(fo, probe_dense(phys_wls[size_t(fo.owner_index)]));
    } else if (kind == ObjectClass::drafter_weights) {
      if (drafter_parts.empty()) drafter_parts = probe_drafter_parts(m);
      if (fo.part >= 0 && size_t(fo.part) < drafter_parts.size())
        set_exact_bytes(fo, drafter_parts[size_t(fo.part)].total_bytes);
    } else if (kind == ObjectClass::expert_group && migrate_experts && fo.owner_kind == 1 && fo.owner_index >= 0 &&
               size_t(fo.owner_index) < phys_wls.size() && fo.expert_count > 0) {
      for (int wl : phys_wls[size_t(fo.owner_index)]) {
        bool found = false;
        for (int blk : wlayers[size_t(wl)].blocks) {
          if (const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(blk)]); moe && moe->mapped) {
            const auto lo = m->offload->mapped_experts().describe_paged_group(*moe->mapped, int(fo.expert_count));
            raise_bytes(fo, lo.group_bytes);
            found = true;
            break;
          }
        }
        if (found) break;
      }
    }
  }
#endif
}

#ifdef FLYX_TEST_LEGACY_BIND
void migrate_paged_weights_if_needed(flyx_bmodel* m) {
  if (!m || !m->paged || !m->paged->has_plan()) return;
  PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();
  bool any_weight_obj = false;
  for (int tid = 0; tid < int(tbl.size()); ++tid) {
    const auto& rec = tbl.get(tid);
    if (rec.active && is_weight_class(rec.kind)) {
      any_weight_obj = true;
      break;
    }
  }
  if (!any_weight_obj) return;
  const bool from_skeleton = m->skeleton != nullptr || (m->paged_weights && m->paged_weights->from_skeleton);
  if (!from_skeleton && (!m->offload || !m->offload->layers() || m->offload->layers()->weight_layers().empty())) {
    rt.set_active_classes_mask(rt.active_classes_mask() & ~kWeightClassesMask);
    return;
  }
  if (!m->paged_weights) {
    m->paged_weights.reset(new PagedWeightsState());
  }
  if (!m->paged_weights->migrated) {
    if (m->skeleton) materialize_from_disk(m, *m->paged_weights);
    else migrate_weights(m, *m->paged_weights);
  }
}

#endif
static flyx_cold_split split_for(const flyx_resource_plan* plan, int physical_layer) {
  if (plan && plan->cold_splits && uint32_t(physical_layer) < plan->n_cold_splits)
    return plan->cold_splits[physical_layer];
  return {};
}

void bind_paged_weights(flyx_bmodel* m, const flyx_resource_plan* plan) {
  if (!m || !m->paged || !m->paged->has_plan()) return;
  PagedRuntime& rt = *m->paged;
  ObjectTable& tbl = rt.objects();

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

#ifdef FLYX_TEST_LEGACY_BIND
  // Non-offloaded models (e.g. tiny all-VRAM golden_test models carved in DeviceArena without LayerRing)
  // keep their arena weights and mask weight classes off in PagedRuntime. Synthetic test bindings (from_test)
  // deliberately construct paged_weights without a LayerRing.
  const bool from_test = m->paged_weights && m->paged_weights->from_test;
  const bool from_skeleton = m->skeleton != nullptr || (m->paged_weights && m->paged_weights->from_skeleton);
  if (!from_test && !from_skeleton &&
      (!m->offload || !m->offload->layers() || m->offload->layers()->weight_layers().empty())) {
    rt.set_active_classes_mask(rt.active_classes_mask() & ~kWeightClassesMask);
    return;
  }

#endif
  // Phase 3 (early load VA reservation + VMM cost probe) populates ObjectTable fixed VAs only: defer
  // weight migration until phase 2 (final load publish after startup probes/layer-move measurements) or
  // an executable plan (phase 0/1) so load calibration rounds and measure_layer_move still see WeightPages.
  if (rt.plan_phase() == 3u) return;

  if (!m->paged_weights) {
    m->paged_weights.reset(new PagedWeightsState());
  }
  PagedWeightsState& st = *m->paged_weights;
  if (!st.migrated) {
    if (m->skeleton) materialize_from_disk(m, st);
#ifdef FLYX_TEST_LEGACY_BIND
    else migrate_weights(m, st);
#else
    else throw std::logic_error("paged weights require a skeleton for initial materialization");
#endif
  }
  // Finish any in-flight tail-of-pass decode preload jobs and commit their populated tids before checking
  // resident_populated / copying any remaining non-overlapped decode-resident weights.
  {
    std::vector<TailCompleted> completed;
    std::exception_ptr err;
    if (st.tail_running) {
      st.tail_flush.store(true, std::memory_order_release);
      std::unique_lock<std::mutex> lk(st.tail_mu);
      st.tail_done_cv.wait(lk, [&] { return st.tail_queue.empty() && st.tail_inflight == 0; });
      completed.swap(st.tail_completed);
      err = st.tail_err;
      st.tail_err = nullptr;
    }
    st.tail_schedule.clear();
    st.tail_cursor = 0;
    st.tail_pinned_tids.clear();
    if (err) std::rethrow_exception(err);
    for (const auto& done : completed) {
      if (done.pool_offset != ObjectRecord::kNoPoolOffset) {
        rt.mark_pool_contents_valid(done.tid, done.pool_offset, done.bytes);
      }
      st.resident_populated[done.tid] = done.bytes;
    }
  }
  st.last_retier_moves = 0;
  st.last_retier_bytes = 0;
  st.last_retier_ms = 0.0;

  // Collect all object ids that the current plan streams via pull_before_first or pull_for_next (O(1) lookup).
  std::vector<uint8_t> streamed_by_tid(tbl.size(), 0);
  auto is_streamed = [&](int tid) -> bool {
    return tid >= 0 && size_t(tid) < streamed_by_tid.size() && streamed_by_tid[size_t(tid)] != 0;
  };
  const auto& lists = rt.lists();
  for (const auto& p : lists.pull_before_first) {
    if (p.bytes > 0 && p.object >= 0 && size_t(p.object) < streamed_by_tid.size())
      streamed_by_tid[size_t(p.object)] = 1;
  }
  for (const auto& step : lists.steps) {
    for (const auto& p : step.pull_for_next) {
      if (p.bytes > 0 && p.object >= 0 && size_t(p.object) < streamed_by_tid.size())
        streamed_by_tid[size_t(p.object)] = 1;
    }
  }
  // A kept embedding that stayed where the load put it: no plan pulls or stages it (checked on every publish; the
  // first one's check ran in migrate_weights' pre-flight, before anything moved).
  if (st.embed_in_place_tid >= 0)
    refuse_streamed_in_place_embed(rt, plan_host_copy_tids(rt), st.embed_in_place_tid, st.embed_in_place_place,
                                   st.embed_in_place_bytes);

  // Drop resident_populated entries for any object that is no longer resident, was overwritten in the shared pool,
  // or whose logical size changed (M4).
  for (auto it = st.resident_populated.begin(); it != st.resident_populated.end();) {
    const int tid = it->first;
    const size_t populated_bytes = it->second;
    const auto& rec = tbl.get(tid);
    const bool still_valid =
        is_object_resident(rt, tid) && populated_bytes == rec.logical_bytes &&
        (rec.is_pool_resident() ? rt.is_pool_contents_valid(tid, populated_bytes)
                                : (rec.mapped_bytes >= rec.logical_bytes));
    if (!still_valid)
      it = st.resident_populated.erase(it);
    else
      ++it;
  }

  // Verify tier invariants and execute any required B2 re-tier moves (e.g. a later decode layout makes a
  // pageable object host_read) BEFORE mutating VRAM resident objects or baseline pointers, so a pinned-budget
  // refusal leaves state untouched.
  auto check_tier_invariant = [&](const ObjectRecord& rec, bool resident, bool streamed, bool slab_pageable,
                                  const char* what) {
    if (st.from_test) return;
    if (rec.host_pageable != slab_pageable) {
      throw std::logic_error(std::string("paged bind_weights: ObjectRecord tier diverges from slab for ") + what + " " +
                             rec.name + " (record=" + (rec.host_pageable ? "pageable" : "pinned") +
                             ", host_slab=" + (slab_pageable ? "pageable" : "pinned") + ")");
    }
    if (streamed && !resident && rec.planned_host_pageable >= 0 &&
        ((rec.planned_host_pageable != 0) != slab_pageable)) {
      throw std::logic_error(std::string("paged bind_weights: tier mismatch for streamed ") + what + " " + rec.name +
                             " (plan=" + (rec.planned_host_pageable != 0 ? "pageable" : "pinned") + ", host_slab=" +
                             (slab_pageable ? "pageable" : "pinned") + ")");
    }
  };

  auto dense_gpu_accessible = [&](const DenseObject& obj, const ObjectRecord& rec) -> bool {
    return st.from_test ? obj.test_gpu_accessible : rec.is_host_gpu_accessible();
  };

  for (const auto& obj : st.dense_objs) {
    const auto& rec = tbl.get(obj.tid);
    const bool resident = is_object_resident(rt, obj.tid);
    const bool streamed = !resident && is_streamed(obj.tid);
    const uint8_t* hptr = (st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr;
    if (!hptr) {
      if (!resident && !lists.steps.empty()) {
        throw std::logic_error("paged bind_weights: object " + rec.name +
                               " is session-resident with no host copy and cannot move off GPU");
      }
      continue;
    }
    check_tier_invariant(rec, resident, streamed, !dense_gpu_accessible(obj, rec), "object");
  }
  for (auto& el : st.expert_layers) {
    for (auto& ge : el.groups) {
      const auto& rec = tbl.get(ge.tid);
      if (!st.from_test) {
        ge.host_ptr = rec.has_host_backing() ? rec.host_ptr() : nullptr;
        ge.gpu_accessible = rec.is_host_gpu_accessible();
      }
      const bool resident = is_object_resident(rt, ge.tid);
      const bool streamed = !resident && is_streamed(ge.tid);
      if (!ge.host_ptr) {
        if (!resident && !lists.steps.empty()) {
          throw std::logic_error("paged bind_weights: expert_group " + rec.name +
                                 " is session-resident with no host copy and cannot move off GPU");
        }
        continue;
      }
      check_tier_invariant(rec, resident, streamed, !ge.gpu_accessible, "expert_group");
    }
  }

  bool any_copy = false;
  bool any_ptr_changed = false;
  bool split_changed = false;
  size_t resident_copied_bytes = 0;
  size_t resident_pageable_bytes = 0;
  struct PendingPageableCopy {
    int tid = -1;
    const uint8_t* host_ptr = nullptr;
    size_t bytes = 0;
  };
  std::vector<PendingPageableCopy> pending_pageable_copies;
  std::vector<int> release_host_after_copy;
  const auto pop_t0 = std::chrono::steady_clock::now();

  if (!st.from_test && !lists.steps.empty()) {
    const auto retier_t0 = std::chrono::steady_clock::now();
    // Demote pinned -> pageable FIRST when the incoming plan explicitly places a non-resident, non-streamed weight
    // in PageablePool (768K-1M decode), freeing host_pool_ granules before any pageable -> pinned promotions run!
    for (auto& el : st.expert_layers) {
      bool layer_demoted = false;
      for (auto& ge : el.groups) {
        const auto& rec = tbl.get(ge.tid);
        const bool resident = is_object_resident(rt, ge.tid);
        const bool streamed = !resident && is_streamed(ge.tid);
        if (!resident && !streamed && rec.planned_host_pageable == 1 && rec.host_tier == HostTier::pinned &&
            !rec.external_host) {
          tbl.retier_host_backing(ge.tid, HostTier::pageable);
          const auto& updated = tbl.get(ge.tid);
          ge.host_ptr = updated.host_ptr();
          ge.gpu_accessible = updated.is_host_gpu_accessible();
          st.last_retier_bytes += ge.slab_bytes;
          ++st.last_retier_moves;
          layer_demoted = true;
        }
      }
      if (layer_demoted && el.dev_hosts) {
        std::vector<const uint8_t*> host_ptrs(el.groups.size(), nullptr);
        for (size_t gi = 0; gi < el.groups.size(); ++gi) host_ptrs[gi] = el.groups[gi].host_ptr;
        CK(cudaMemcpyAsync(el.dev_hosts, host_ptrs.data(), el.groups.size() * sizeof(const uint8_t*),
                           cudaMemcpyHostToDevice, st.copy_stream));
        el.last_hosts = std::move(host_ptrs);
        any_copy = true;
        any_ptr_changed = true;
      }
    }
    for (auto& obj : st.dense_objs) {
      const auto& rec = tbl.get(obj.tid);
      const bool resident = is_object_resident(rt, obj.tid);
      const bool streamed = !resident && is_streamed(obj.tid);
      const bool host_read = !resident && !streamed && rt.is_host_read_object(obj.tid);
      if (host_read && !rec.is_host_gpu_accessible()) {
        if (!rec.has_host_backing()) {
          throw std::logic_error("paged bind_weights: object " + rec.name +
                                 " has no host copy and cannot re-tier to pinned host");
        }
        const size_t copy_bytes = rec.logical_bytes;
        check_pinned_room(m, rt, vmm::round_up(copy_bytes, st.host_granule));
        tbl.retier_host_backing(obj.tid, HostTier::pinned);
        st.last_retier_bytes += copy_bytes;
        ++st.last_retier_moves;
      }
    }

    for (auto& el : st.expert_layers) {
      std::vector<int> retier_idxs;
      size_t layer_need_bytes = 0;
      for (int gi = 0; gi < int(el.groups.size()); ++gi) {
        const auto& ge = el.groups[size_t(gi)];
        const auto& rec = tbl.get(ge.tid);
        const bool resident = is_object_resident(rt, ge.tid);
        const bool streamed = !resident && is_streamed(ge.tid);
        const bool host_read = !resident && !streamed && rt.is_host_read_object(ge.tid);
        // Skip promoting expert_groups that the incoming plan explicitly placed in PageablePool (768K-1M decode);
        // they execute via bit-exact on-demand pageable gather (`stage_pageable_decode_experts`).
        if (host_read && !rec.is_host_gpu_accessible() && rec.planned_host_pageable != 1) {
          if (!rec.has_host_backing()) {
            throw std::logic_error("paged bind_weights: expert_group " + rec.name +
                                   " has no host copy and cannot re-tier to pinned host");
          }
          retier_idxs.push_back(gi);
          layer_need_bytes += vmm::round_up(ge.slab_bytes, size_t(256));
        }
      }
      if (retier_idxs.empty()) continue;

      check_pinned_room(m, rt, vmm::round_up(layer_need_bytes, st.host_granule));
      for (int gi : retier_idxs) {
        auto& ge = el.groups[size_t(gi)];
        tbl.retier_host_backing(ge.tid, HostTier::pinned);
        const auto& rec = tbl.get(ge.tid);
        ge.host_ptr = rec.host_ptr();
        ge.gpu_accessible = rec.is_host_gpu_accessible();
        st.last_retier_bytes += ge.slab_bytes;
        ++st.last_retier_moves;
      }

      std::vector<const uint8_t*> host_ptrs(el.groups.size(), nullptr);
      for (size_t gi = 0; gi < el.groups.size(); ++gi) host_ptrs[gi] = el.groups[gi].host_ptr;
      CK(cudaMemcpyAsync(el.dev_hosts, host_ptrs.data(), el.groups.size() * sizeof(const uint8_t*),
                         cudaMemcpyHostToDevice, st.copy_stream));
      el.last_hosts = std::move(host_ptrs);
      any_copy = true;
      any_ptr_changed = true;
    }
    if (st.last_retier_moves > 0) {
      m->pinned_weight_bytes.store(tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
      if (st.workers()) {
        st.workers()->quiesce();
        sync_hybrid_planes_quiesced(st, tbl);
        st.workers()->resume();
      }
      const auto retier_t1 = std::chrono::steady_clock::now();
      st.last_retier_ms = std::chrono::duration<double, std::milli>(retier_t1 - retier_t0).count();
      if (m->verbose) {
        std::fprintf(stderr, "flyx-cuda: paged weights re-tiered %zu object(s) (%.1f MiB) in %.2f ms\n",
                     st.last_retier_moves, double(st.last_retier_bytes) / double(1 << 20), st.last_retier_ms);
      }
    }
  }

  auto populate_if_resident = [&](int tid, const uint8_t* host_ptr, bool host_gpu_accessible) -> bool {
    if (!is_object_resident(rt, tid)) return false;
    const auto& rec = tbl.get(tid);
    const size_t n = rec.logical_bytes;
    bool already_valid = false;
    if (rec.is_pool_resident()) {
      already_valid = rt.is_pool_contents_valid(tid, n);
    } else if (rt.is_runtime_populated(tid, n)) {
      already_valid = true;
      st.resident_populated[tid] = n;
    } else {
      auto it = st.resident_populated.find(tid);
      already_valid = (it != st.resident_populated.end() && it->second == n);
    }
    if (!already_valid) {
      if (!host_ptr) {
        throw std::logic_error("paged bind_weights: resident object " + rec.name +
                               " has no host copy (cannot repopulate after eviction)");
      }
      if (host_gpu_accessible) {
        copy_resident_object(rt, tid, host_ptr, n, true, st.copy_stream);
      } else {
        // Defer pageable WC CPU copies until after all pinned DMA copies are queued on st.copy_stream so the
        // PCIe Gen5 DMA engine saturates immediately without stalling behind synchronous host memcpy.
        pending_pageable_copies.push_back({tid, host_ptr, n});
        resident_pageable_bytes += n;
      }
      if (rec.is_pool_resident()) rt.mark_pool_contents_valid(tid, rec.resident_pool_offset, n);
      else rt.mark_runtime_populated(tid, n);
      st.resident_populated[tid] = n;
      any_copy = true;
      resident_copied_bytes += n;
    }
    // Single-copy ownership (M2/M3): once this resident object is populated on GPU, release its host backing
    // right after st.copy_stream synchronizes (returning host granules to host_pool_ / pageable_pool_).
    if (!st.from_test && rec.release_host_on_move && rec.has_host_backing() && !rec.external_host) {
      release_host_after_copy.push_back(tid);
    }
    return true;
  };

  // 1. Populate resident dense/embed/head objects and rebind their block pointers to fixed-VA / shared-pool /
  //    host_read baselines. Streamed objects stay on their fixed-VA placeholder here and are rebound to streaming-
  //    arena addresses at each prefill step by rebind_step_weight_pointers().
  for (auto& obj : st.dense_objs) {
    const auto& rec = tbl.get(obj.tid);
    const uint8_t* hptr = (st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr;
    const bool gpu_acc = dense_gpu_accessible(obj, rec);
    const bool resident = populate_if_resident(obj.tid, hptr, gpu_acc);
    const bool streamed = !resident && is_streamed(obj.tid);
    uint8_t* target_base = nullptr;
    if (resident) {
      target_base = tbl.current_device_base_ptr(obj.tid);
    } else if (streamed) {
      target_base = rec.fixed_device_ptr();
    } else if (rt.is_host_read_object(obj.tid)) {
      if (!st.from_test && !gpu_acc && !lists.steps.empty()) {
        throw std::logic_error("paged bind_weights: host_read " + rec.name +
                               " is not in GPU-accessible pinned memory");
      }
      target_base = gpu_acc ? rec.host_ptr() : rec.fixed_device_ptr();
    } else {
      // Unused in this phase (e.g., decode-only drafter part during prefill/load, or phase-2 reservation).
      target_base = gpu_acc ? rec.host_ptr() : rec.fixed_device_ptr();
    }
    obj.currently_resident = resident;
    obj.baseline_base = target_base;
    if (target_base != obj.last_bound_base) {
      for (const auto& fix : obj.fixups) fix.set(target_base + fix.offset);
      obj.last_bound_base = target_base;
      any_ptr_changed = true;
    }
  }

  // 2. Populate resident expert_group objects and update every MoeBlock sharing this physical layer.  Workers for
  //    CPU cold experts were prepared, or the plan refused, by prepare_cpu_cold_experts before load_plan.
  if (st.hybrid_planes_pending && st.workers()) {
    st.workers()->quiesce();
    sync_hybrid_planes_quiesced(st, tbl);
    st.workers()->resume();
  }
  st.hybrid_planes_pending = false;
  bool any_pageable_decode_model = false;
  bool any_host_changed = false;
  // The pageable expert stage this plan's rounds take (pageable_stage.h): the largest layer's bound for the widest
  // round a lowered plan runs, as the planner priced it (core/plan/pageable_stage.h).  set_resource_plan holds
  // prefill_mu, which guards round_plan_rows.
  const int widest_round = m->round_plan_rows.empty() ? 0 : *m->round_plan_rows.rbegin();
  const int stage_rows = std::max({rt.plan_rows(), widest_round, 1});
  size_t stage_need = 0;
  for (auto& el : st.expert_layers) {
    const int n_groups = int(el.groups.size());
    std::vector<const uint8_t*> cur_bases(size_t(n_groups), nullptr);
    std::vector<const uint8_t*> cur_hosts(size_t(n_groups), nullptr);
    std::vector<uint8_t> cur_resident(size_t(el.n_experts), 0);
    std::vector<uint8_t> cur_cpu_ok(size_t(el.n_experts), 0);
    std::vector<PagedExpertGroup> new_groups(static_cast<size_t>(n_groups));
    int res_experts = 0;
    bool any_cpu_in_layer = false;
    bool any_pageable_cold_in_layer = false;
    std::vector<uint64_t> pageable_slabs;

    for (int gi = 0; gi < n_groups; ++gi) {
      const auto& ge = el.groups[size_t(gi)];
      const auto& rec = tbl.get(ge.tid);
      const bool resident = populate_if_resident(ge.tid, ge.host_ptr, ge.gpu_accessible);
      const bool streamed = !resident && is_streamed(ge.tid);
      const bool host_read = !resident && !streamed && (st.from_test || rt.is_host_read_object(ge.tid));
      uint8_t* base = nullptr;
      if (resident) {
        base = tbl.current_device_base_ptr(ge.tid);
      } else if (streamed) {
        base = rec.fixed_device_ptr();
      } else if (host_read) {
        if (!ge.gpu_accessible && !lists.steps.empty()) {
          if (rec.planned_host_pageable == 1 && rec.has_host_backing()) {
            any_pageable_cold_in_layer = true;
            any_pageable_decode_model = true;
            if (ge.slab_bytes > 0) pageable_slabs.push_back(ge.slab_bytes);
            base = rec.fixed_device_ptr();  // patched on-demand by stage_pageable_decode_experts before kernel launch
          } else {
            throw std::logic_error("paged bind_weights: host_read expert_group " + rec.name +
                                   " is not in GPU-accessible pinned memory");
          }
        } else {
          base = ge.gpu_accessible ? rec.host_ptr() : rec.fixed_device_ptr();
        }
      } else {
        base = ge.gpu_accessible ? rec.host_ptr() : rec.fixed_device_ptr();
      }
      cur_bases[size_t(gi)] = base;
      cur_hosts[size_t(gi)] = ge.gpu_accessible ? ge.host_ptr : nullptr;

      auto& pg = new_groups[size_t(gi)];
      pg.first_expert = ge.first_expert;
      pg.count = ge.count;
      pg.resident = resident;
      pg.host_read = host_read;
      bind_paged_group_mats(pg, ge.layout, base, ge.count);

      if (resident) {
        res_experts += ge.count;
        for (int e = ge.first_expert; e < ge.first_expert + ge.count && e < el.n_experts; ++e)
          cur_resident[size_t(e)] = 1;
      } else if (!streamed && ge.host_ptr && ge.gpu_accessible && rec.compute_target == FLYX_RES_COMPUTE_CPU) {
        any_cpu_in_layer = true;
        for (int e = ge.first_expert; e < ge.first_expert + ge.count && e < el.n_experts; ++e)
          cur_cpu_ok[size_t(e)] = 1;
      }
    }

    el.resident_experts = res_experts;
    el.baseline_bases = cur_bases;
    if (!pageable_slabs.empty()) {
      int top_k = 0;
      for (int blk : el.moe_blocks) top_k = std::max(top_k, std::get<MoeBlock>(m->blocks[size_t(blk)]).top_k);
      namespace ps = ::flyx::interfaces::pageable_stage;
      const int64_t pairs = top_k > 0 ? ps::round_pairs(stage_rows, top_k) : -1;
      stage_need = std::max<size_t>(stage_need, size_t(ps::bound(std::move(pageable_slabs), pairs)));
    }
    const bool want_all_res = (res_experts >= el.n_experts);
    for (int blk : el.moe_blocks) {
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
      moe.paged_groups = new_groups;
      // Keep full-layer metadata on moe.gate_up / moe.down (and a separately stored up) valid for shape/dtype
      // predicates.
      bind_paged_layer_mats(moe, el.n_experts);
      // A plan handing this layer's cold experts to the CPU passed prepare_cpu_cold_experts, so the layer is ready;
      // never fall back to mapped reads behind the plan's back.
      if (any_cpu_in_layer && !want_all_res && !moe.paged_hybrid_ready) {
        throw std::logic_error("paged bind_weights: layer " + std::to_string(el.physical_layer) +
                               " has CPU cold experts but no CPU workers for them");
      }
      const bool effective_cpu = any_cpu_in_layer && !want_all_res;
      // The graph captures these coefficients by value. Keep them across prefill; a changed
      // decode policy must invalidate the graph even when every weight address stays put.
      if (rt.plan_phase() == 1u) {
        const auto next = effective_cpu ? split_for(plan, el.physical_layer) : flyx_cold_split{};
        if (std::memcmp(&moe.paged_split, &next, sizeof(next)) != 0) {
          moe.paged_split = next;
          split_changed = true;
        }
      }
      if (moe.paged_all_resident != want_all_res) {
        moe.paged_all_resident = want_all_res;
        any_ptr_changed = true;
      }
      if (moe.paged_any_cpu_compute != effective_cpu) {
        moe.paged_any_cpu_compute = effective_cpu;
        any_ptr_changed = true;
      }
      if (moe.paged_any_pageable_cold != any_pageable_cold_in_layer) {
        moe.paged_any_pageable_cold = any_pageable_cold_in_layer;
        any_ptr_changed = true;
      }
      if (m->cpu_dispatch() && !moe.mapped && !moe.cold_gu) {
        ColdWorkExecutor& cexec = *m->cpu_dispatch();
        ColdLayerMechanics mech = cexec.layer_mechanics(&moe);
        mech.has_mapped_pages = true;
        mech.has_hybrid_pool = moe.paged_hybrid_ready && m->cpu_workers() != nullptr;
        cexec.bind_layer_mechanics(&moe, mech);
        if (moe.paged_hybrid_ready && moe.paged_hybrid_index >= 0) {
          cexec.bind_layer_hybrid_index(&moe, moe.paged_hybrid_index);
        }
        const ColdLayerSplit want_policy =
            effective_cpu ? ColdLayerSplit{ColdExpertPath::gpu_and_cpu, uint8_t(255)}
                          : ColdLayerSplit{ColdExpertPath::gpu_reads_ram, uint8_t(0)};
        const ColdLayerSplit cur_policy = cexec.layer_policy(&moe);
        if (cur_policy.path != want_policy.path || cur_policy.cpu_share_of_255 != want_policy.cpu_share_of_255) {
          cexec.set_layer_policy(&moe, want_policy);
          any_ptr_changed = true;
        }
      }
    }

    if (cur_bases != el.last_bases) {
      CK(cudaMemcpyAsync(el.dev_bases, cur_bases.data(), size_t(n_groups) * sizeof(const uint8_t*),
                         cudaMemcpyHostToDevice, st.copy_stream));
      el.last_bases = std::move(cur_bases);
      any_copy = true;
      any_ptr_changed = true;
    }
    if (el.dev_hosts && cur_hosts != el.last_hosts) {
      CK(cudaMemcpyAsync(el.dev_hosts, cur_hosts.data(), size_t(n_groups) * sizeof(const uint8_t*),
                         cudaMemcpyHostToDevice, st.copy_stream));
      el.last_hosts = std::move(cur_hosts);
      any_copy = true;
      any_ptr_changed = true;
      any_host_changed = true;
    }
    if (cur_resident != el.last_resident) {
      CK(cudaMemcpyAsync(el.dev_resident, cur_resident.data(), size_t(el.n_experts) * sizeof(uint8_t),
                         cudaMemcpyHostToDevice, st.copy_stream));
      el.last_resident = std::move(cur_resident);
      any_copy = true;
      any_ptr_changed = true;
    }
    if (el.dev_cpu_ok && cur_cpu_ok != el.last_cpu_ok) {
      CK(cudaMemcpyAsync(el.dev_cpu_ok, cur_cpu_ok.data(), size_t(el.n_experts) * sizeof(uint8_t),
                         cudaMemcpyHostToDevice, st.copy_stream));
      el.last_cpu_ok = std::move(cur_cpu_ok);
      any_copy = true;
      any_ptr_changed = true;
    }
  }

  // 3. When publishing prefill (phase 0) with the shared phase pool active, pre-populate any decode-resident weight
  //    objects in the disjoint high zone (offset >= prefill_pool_end) that are not yet valid in VRAM. On load's
  //    phase=0 publish this populates the high zone ONCE outside request 0's timer; on warm phase=1 -> phase=0
  //    transitions every high-zone object is already valid so 0 bytes are copied and warm passes have 0 tail drain.
  size_t high_zone_copied_bytes = 0;
  std::unordered_map<int, uint8_t*> initial_high_zone_ptrs;
  if (rt.plan_phase() == 0u && rt.has_shared_phase_pool() && tbl.stream_arena_ptr() &&
      !st.initial_high_zone_populated) {
    st.initial_high_zone_populated = true;
    const auto high_zone = rt.high_zone_decode_pool_weights();
    if (!high_zone.empty()) {
      struct HostRef {
        const uint8_t* ptr = nullptr;
        bool gpu_accessible = false;
      };
      std::unordered_map<int, HostRef> host_by_tid;
      host_by_tid.reserve(st.dense_objs.size() + st.expert_layers.size() * 16);
      for (const auto& d : st.dense_objs) {
        const auto& rec = tbl.get(d.tid);
        const uint8_t* ptr = (st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr;
        if (ptr) host_by_tid[d.tid] = {ptr, dense_gpu_accessible(d, rec)};
      }
      for (const auto& el : st.expert_layers) {
        for (const auto& ge : el.groups) {
          const auto& rec = tbl.get(ge.tid);
          const uint8_t* ptr =
              ge.host_ptr ? ge.host_ptr : ((st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr);
          if (ptr) host_by_tid[ge.tid] = {ptr, ge.gpu_accessible};
        }
      }
      for (const auto& slot : high_zone) {
        uint8_t* dev_ptr = tbl.stream_arena_ptr() + slot.offset;
        initial_high_zone_ptrs[slot.tid] = dev_ptr;
        if (rt.is_pool_contents_valid(slot.tid, slot.bytes)) continue;
        const auto hit = host_by_tid.find(slot.tid);
        if (hit == host_by_tid.end() || !hit->second.ptr) continue;
        copy_resident_bytes(dev_ptr, hit->second.ptr, slot.bytes, hit->second.gpu_accessible, rt.transfer_engine(),
                            st.copy_stream);
        rt.mark_pool_contents_valid(slot.tid, slot.offset, slot.bytes);
        any_copy = true;
        high_zone_copied_bytes += slot.bytes;
      }
    }
  }

  for (const auto& pc : pending_pageable_copies) {
    copy_resident_object(rt, pc.tid, pc.host_ptr, pc.bytes, false, st.copy_stream);
  }
  if (any_copy) {
    CK(cudaStreamSynchronize(st.copy_stream));
    rt.transfer_engine().clear_wc_ring_pending();
  }
  // Run the one-time paged gather probe and pre-start the CPU hybrid worker pool during load (phase=0) using the
  // already-populated high-zone decode experts so Request 0's phase=0 -> phase=1 transition never pays ~30 ms of
  // probe + thread-pool creation latency inside prefill wall-clock.
  if (!st.from_test && !initial_high_zone_ptrs.empty() && !st.expert_layers.empty()) {
    if (!st.workers()) {
      std::unordered_set<int> decode_res_tids;
      for (const auto& dp : rt.last_decode_resident_holds()) decode_res_tids.insert(dp.object);
      bool any_decode_cold_cpu = false;
      for (const auto& el : st.expert_layers) {
        for (const auto& ge : el.groups) {
          const auto& rec = tbl.get(ge.tid);
          if (ge.host_ptr && ge.gpu_accessible && decode_res_tids.count(ge.tid) == 0 &&
              rec.compute_target == FLYX_RES_COMPUTE_CPU) {
            any_decode_cold_cpu = true;
            break;
          }
        }
        if (any_decode_cold_cpu) break;
      }
      // The decode plan already chose CPU cold experts: start its workers outside request 0.  A failure here is
      // that plan's to refuse when it is published (prepare_cpu_cold_experts), not this prefill publish's.
      if (any_decode_cold_cpu) (void)ensure_paged_hybrid_pool(m, st);
    }
    if (!st.paged_gather_measured) {
      measure_paged_gather(m, st, &initial_high_zone_ptrs);
    }
  }
  if (!release_host_after_copy.empty()) {
    std::unordered_set<int> released_set(release_host_after_copy.begin(), release_host_after_copy.end());
    for (int tid : released_set) {
      tbl.release_host_backing(tid);
    }
    // Refresh cached host_ptr / dev_hosts on any expert layer whose resident experts released host backing.
    bool any_dev_hosts_updated = false;
    for (auto& el : st.expert_layers) {
      bool layer_touched = false;
      for (auto& ge : el.groups) {
        if (released_set.count(ge.tid) != 0) {
          const auto& rec = tbl.get(ge.tid);
          ge.host_ptr = (st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr;
          ge.gpu_accessible = rec.is_host_gpu_accessible();
          layer_touched = true;
        }
      }
      if (layer_touched && el.dev_hosts) {
        std::vector<const uint8_t*> host_ptrs(el.groups.size(), nullptr);
        for (size_t gi = 0; gi < el.groups.size(); ++gi) host_ptrs[gi] = el.groups[gi].host_ptr;
        CK(cudaMemcpyAsync(el.dev_hosts, host_ptrs.data(), el.groups.size() * sizeof(const uint8_t*),
                           cudaMemcpyHostToDevice, st.copy_stream));
        el.last_hosts = std::move(host_ptrs);
        any_dev_hosts_updated = true;
      }
    }
    if (any_dev_hosts_updated) CK(cudaStreamSynchronize(st.copy_stream));
    any_host_changed = true;
    m->pinned_weight_bytes.store(tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
  }
  if (any_host_changed && st.workers()) {
    st.workers()->quiesce();
    sync_hybrid_planes_quiesced(st, tbl);
    st.workers()->resume();
  }
  // Always keep m->pinned_weight_bytes and paged_any_pageable_decode in sync with active ObjectTable state.
  if (!st.from_test) {
    m->pinned_weight_bytes.store(tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
    m->paged_any_pageable_decode = (rt.plan_phase() == 1u) && any_pageable_decode_model;
    // The decode plan's stage, taken by its publish once the pool gave back the pages the plan does not hold
    // (take_pageable_stage); any other plan holds none.
    st.pageable_stage_planned = rt.plan_phase() == 1u ? stage_need : 0;
    if (st.pageable_stage_planned == 0) hold_pageable_stage(m, st, 0);
    if (m->verbose && st.pageable_stage_planned > 0)
      std::fprintf(stderr, "flyx-cuda: pageable expert stage %.1f MiB (rounds of %d rows)\n",
                   double(stage_need) / double(1 << 20), stage_rows);
  }
  if (rt.plan_phase() == 1u) {
    if (!st.from_test && !st.paged_gather_measured && !st.expert_layers.empty()) {
      measure_paged_gather(m, st);
    }
    update_paged_gather_flags(m, st, &any_ptr_changed);
    std::vector<uint8_t*> cur_dense_sig;
    cur_dense_sig.reserve(st.dense_objs.size());
    for (const auto& obj : st.dense_objs) cur_dense_sig.push_back(obj.last_bound_base);
    std::vector<std::vector<const uint8_t*>> cur_exp_bases;
    std::vector<std::vector<uint8_t>> cur_exp_res;
    std::vector<std::vector<uint8_t>> cur_exp_cpu;
    std::vector<uint8_t> cur_exp_gather;
    cur_exp_bases.reserve(st.expert_layers.size());
    cur_exp_res.reserve(st.expert_layers.size());
    cur_exp_cpu.reserve(st.expert_layers.size());
    cur_exp_gather.reserve(st.expert_layers.size());
    int n_r1 = 0, n_multi = 0, n_all_res = 0;
    for (const auto& el : st.expert_layers) {
      // Indirected grouped MoE layers dereference expert bases/residency/cpu_ok exclusively through fixed device
      // tables (el.dev_bases, el.dev_hosts, el.dev_resident, el.dev_cpu_ok); swapping which experts are resident
      // mutates only table contents and NEVER invalidates captured decode CUDA graphs unless topology flags change.
      bool layer_indirected = (!st.from_test && !el.biased && el.group_experts > 0 && el.dev_bases && el.dev_hosts &&
                               !el.moe_blocks.empty());
      if (layer_indirected) {
        for (int blk : el.moe_blocks) {
          const auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
          const bool mat_grouped = (!moe.act.bias && !moe.down_b && !moe.lora && moe.paged_group_bases_dev &&
                                    moe.paged_group_experts > 0);
          // A separately stored gate and up: each its own table-read GEMM in rounds (paged_separate_table_type)
          const bool gu_ok =
              moe.separate_gate_up
                  ? paged_separate_table_type(moe.gate_up) && paged_separate_table_type(moe.up)
                  : (!moe.gate_up.packed() && moe.gate_up.q) ||
                        (moe.gate_up.packed() && moe.gate_up.blk.q8 && !moe.gate_up.blk.mxfp8 && !moe.gate_up.blk.bf16);
          const bool dn_ok = (!moe.down.packed() && moe.down.q) ||
                             (moe.down.packed() && moe.down.blk.q8 && !moe.down.blk.mxfp8 && !moe.down.blk.bf16);
          if (!mat_grouped || !gu_ok || !dn_ok) {
            layer_indirected = false;
            break;
          }
        }
      }
      if (layer_indirected) {
        cur_exp_bases.emplace_back();
        cur_exp_res.emplace_back();
        cur_exp_cpu.emplace_back();
      } else {
        cur_exp_bases.push_back(el.last_bases);
        cur_exp_res.push_back(el.last_resident);
        cur_exp_cpu.push_back(el.last_cpu_ok);
      }
      uint8_t gbits = layer_indirected ? 32u : 0u;
      if (!el.moe_blocks.empty()) {
        const auto& moe0 = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
        if (moe0.paged_gather_r1) {
          gbits |= 1u;
          ++n_r1;
        }
        if (moe0.paged_gather_multi) {
          gbits |= 2u;
          ++n_multi;
        }
        if (moe0.paged_all_resident) {
          gbits |= 4u;
          ++n_all_res;
        }
        if (moe0.paged_any_cpu_compute) {
          gbits |= 8u;
        }
        if (moe0.paged_any_pageable_cold) {
          gbits |= 16u;
        }
      }
      cur_exp_gather.push_back(gbits);
    }
    const bool decode_sig_changed = split_changed || !st.has_decode_sig || cur_dense_sig != st.last_decode_dense_bases ||
                                    cur_exp_bases != st.last_decode_expert_bases ||
                                    cur_exp_res != st.last_decode_expert_resident ||
                                    cur_exp_cpu != st.last_decode_expert_cpu_ok ||
                                    cur_exp_gather != st.last_decode_expert_gather;
    if (decode_sig_changed) {
      st.has_decode_sig = true;
      st.last_decode_dense_bases = std::move(cur_dense_sig);
      st.last_decode_expert_bases = std::move(cur_exp_bases);
      st.last_decode_expert_resident = std::move(cur_exp_res);
      st.last_decode_expert_cpu_ok = std::move(cur_exp_cpu);
      st.last_decode_expert_gather = std::move(cur_exp_gather);
      m->opened_epoch.fetch_add(1, std::memory_order_relaxed);
      if (m->verbose && !st.expert_layers.empty()) {
        std::fprintf(stderr, "flyx-cuda: paged decode gather: r1=%d/%zu multi=%d/%zu all_resident=%d/%zu\n", n_r1,
                     st.expert_layers.size(), n_multi, st.expert_layers.size(), n_all_res, st.expert_layers.size());
      }
    }
  } else if (any_ptr_changed && rt.plan_phase() != 0u) {
    m->opened_epoch.fetch_add(1, std::memory_order_relaxed);
  }
  if (m->verbose && (resident_copied_bytes > 0 || st.tail_preloaded_bytes > 0 || high_zone_copied_bytes > 0)) {
    const double pop_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - pop_t0).count();
    if (st.tail_preloaded_bytes > 0) {
      std::fprintf(stderr,
                   "flyx-cuda: paged weights populated %.1f MiB (pageable %.1f MiB) in %.2f ms (tail-overlapped %.1f / "
                   "%.1f MiB, headroom %.1f MiB)\n",
                   double(resident_copied_bytes) / double(1 << 20),
                   double(resident_pageable_bytes) / double(1 << 20), pop_ms,
                   double(st.tail_preloaded_bytes) / double(1 << 20),
                   double(st.tail_total_decode_only_bytes) / double(1 << 20),
                   double(st.tail_headroom_bytes) / double(1 << 20));
      st.tail_preloaded_bytes = 0;
      st.tail_total_decode_only_bytes = 0;
      st.tail_scheduled_bytes = 0;
      st.tail_headroom_bytes = 0;
    } else if (high_zone_copied_bytes > 0) {
      std::fprintf(stderr,
                   "flyx-cuda: paged weights populated %.1f MiB newly resident + %.1f MiB high-zone decode in %.2f ms "
                   "(shared_pool=%.1f MiB, prefill_end=%.1f MiB, decode_end=%.1f MiB)\n",
                   double(resident_copied_bytes) / double(1 << 20), double(high_zone_copied_bytes) / double(1 << 20),
                   pop_ms, double(tbl.stream_arena_mapped_bytes()) / double(1 << 20),
                   double(rt.shared_pool_prefill_end_bytes()) / double(1 << 20),
                   double(rt.shared_pool_decode_end_bytes()) / double(1 << 20));
    } else if (resident_copied_bytes > 0) {
      std::fprintf(stderr, "flyx-cuda: paged weights populated %.1f MiB of newly resident objects in %.2f ms\n",
                   double(resident_copied_bytes) / double(1 << 20), pop_ms);
    }
  }
}

bool has_paged_weights(const flyx_bmodel* m) {
  return m && m->paged_weights && m->paged_weights->migrated;
}

namespace {

// One separately stored layer's gather reserve, by its own eligibility and the separate class's measured rates
// (gather_reserve.h).  Neither the moe's enabled flags (false until the first decode publish enables them, after a
// first session's sequence is built) nor its paged_all_resident (the prefill plan's, at that build) decides here:
// both are phase=1 / decode facts the build cannot read yet, and update_paged_gather_flags prices the layer again
// for the decode plan when it publishes.  The structural checks are the round's own (layers.cpp sep_gather, via
// paged_separate_gather_shape_refusal) and update's fits (separate_gather_fits against the sequences' scratch).
int reserve_separate_gather_rows_for(const flyx_bmodel* m, const PagedWeightsState& st, const ExpertLayer& el,
                                     int planned_rows) {
  if (el.moe_blocks.empty() || el.biased || el.top_k <= 0 || !layer_separate(m, el)) return 0;
  if (st.from_test || !m->opt.expert_overlap || !m->opt.expert_gather) return 0;
  const MoeBlock& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
  if (moe.paged_groups.empty()) return 0;
  const PagedSeparateLayer sl = paged_separate_layer(moe);
  if (paged_separate_gather_shape_refusal(sl)) return 0;
  const int K = std::max(el.top_k, 1);
  if (!separate_gather_fits(m, sl, K)) return 0;
  const bool measured = st.sep_gather.probed;
  const int multi_candidate = std::min(planned_rows, std::max(st.sep_gather.multi_rows, 2));
  const bool fits_multi =
      measured && st.sep_gather.multi_save > 0.0 && separate_gather_fits(m, sl, multi_candidate * K);
  return separate_gather_reserve_rows(/*eligible=*/true, measured, st.sep_gather.r1_save > 0.0,
                                      st.sep_gather.multi_save > 0.0, st.sep_gather.multi_rows,
                                      /*fits_r1=*/true, fits_multi, planned_rows);
}

}  // namespace

int max_paged_gather_rows(const flyx_bmodel* m, int planned_rows) {
  if (!has_paged_weights(m) || planned_rows <= 0) return 0;
  const PagedWeightsState& st = *m->paged_weights;
  bool any_r1 = false;
  int best = 0;
  for (const auto& blk : m->blocks) {
    const auto* moe = std::get_if<MoeBlock>(&blk);
    if (!moe || moe->paged_groups.empty()) continue;
    if (moe->separate_gate_up) {
      // Flags already published (a later session): they stay authoritative, whatever the prefill plan now says
      // about residency.  Before the first decode publish they are all false and the reserve below decides.
      best = std::max(best, published_gather_reserve_rows(moe->paged_gather_r1, moe->paged_gather_multi, planned_rows));
      continue;
    }
    if (moe->paged_all_resident) continue;
    if (moe->paged_gather_multi) {
      best = planned_rows;
      break;
    }
    if (moe->paged_gather_r1) any_r1 = true;
  }
  if (any_r1) best = std::max(best, 1);
  // The measured rates decide a separate layer's reserve only until a decode publish priced it (its flags above):
  // after that a layer the flags left off reserves nothing, whatever its class's rates would have reserved.
  if (best < planned_rows && !st.gather_flags_published) {
    for (const auto& el : st.expert_layers) {
      best = std::max(best, reserve_separate_gather_rows_for(m, st, el, planned_rows));
      if (best >= planned_rows) break;
    }
  }
  if (best > 0 && m->verbose && !st.from_test) {
    // Reserved (this sizing) is not enabled (update_paged_gather_flags at the decode publish, printed there) and
    // not run (layers.cpp's round): the three lines are told apart by their wording.
    static std::atomic<bool> told_reserve{false};
    if (!told_reserve.exchange(true))
      std::fprintf(stderr, "flyx-cuda: paged gather scratch reserved rows=%d (flags publish at decode)\n", best);
  }
  return best;
}

bool read_paged_gather_probe(const flyx_bmodel* m, double* r1_ovh_ms, double* r1_save_ms, double* multi_ovh_ms,
                             double* multi_save_ms) {
  if (!m || !m->paged_weights || !m->paged_weights->paged_gather_measured) return false;
  const auto& st = *m->paged_weights;
  int separate_layers = 0;
  for (const auto& el : st.expert_layers) separate_layers += int(layer_separate(m, el));
  if (2 * separate_layers > int(st.expert_layers.size())) {
    if (r1_ovh_ms) *r1_ovh_ms = st.sep_gather.r1_overhead;
    if (r1_save_ms) *r1_save_ms = st.sep_gather.r1_save;
    if (multi_ovh_ms) *multi_ovh_ms = st.sep_gather.multi_overhead;
    if (multi_save_ms) *multi_save_ms = st.sep_gather.multi_save;
    return true;
  }
  if (r1_ovh_ms) *r1_ovh_ms = st.r1_gather_overhead;
  if (r1_save_ms) *r1_save_ms = st.r1_gather_save_per_cold;
  if (multi_ovh_ms) *multi_ovh_ms = st.multi_gather_overhead;
  if (multi_save_ms) *multi_save_ms = st.multi_gather_save_per_cold;
  return true;
}

PagedSeparateLayer paged_separate_layer(const MoeBlock& moe) {
  PagedSeparateLayer l;
  l.gate = moe.gate_up;
  l.up = moe.up;
  l.down = moe.down;
  l.gate_planes = {moe.paged_gu_data_off, moe.paged_gu_scales_off, moe.paged_gu_rs_off, moe.paged_gu_data_stride,
                   moe.paged_gu_scales_stride};
  l.up_planes = {moe.paged_up_data_off, moe.paged_up_scales_off, moe.paged_up_rs_off, moe.paged_up_data_stride,
                 moe.paged_up_scales_stride};
  l.down_planes = {moe.paged_dn_data_off, moe.paged_dn_scales_off, moe.paged_dn_rs_off, moe.paged_dn_data_stride,
                   moe.paged_dn_scales_stride};
  l.group_bases = moe.paged_group_bases_dev;
  l.group_hosts = moe.paged_group_hosts_dev;
  l.resident = moe.paged_resident_dev;
  l.group_experts = moe.paged_group_experts;
  l.has_rs = moe.paged_has_rs;
  l.hidden = moe.hidden;
  l.inter = moe.inter;
  l.n_experts = moe.n_experts;
  l.top_k = moe.top_k;
  l.act = moe.act;
  l.down_bias = moe.down_b != nullptr;
  l.lora = static_cast<bool>(moe.lora);
  return l;
}

bool moe_cold_cpu_bit_exact(const MoeBlock& moe, int rounds) {
  auto mat_bit_exact = [rounds](const ExpertMat& mat, ExpertMatPlanes planes) -> bool {
    if (planes.blk_data) return mat.blk.q8 && mat.blk.dtype == FLYX_DT_GGML_Q8_0;
    return planes.q && planes.s && rounds == kNvfp4RoundsQ8;
  };
  const bool base_act = (moe.act.kind == FLYX_MOE_SWIGLU || moe.act.kind == FLYX_MOE_SITU);
  if (!base_act || moe.act.bias || moe.down_b) return false;
  if (moe.described_experts) {
    const PagedExpertLayer& dl = *moe.described_experts;
    auto proj_exact = [&](const PagedExpertProjection& p) -> bool {
      return mat_bit_exact(expert_mat_at(p.layout, p.dtype, p.activations, 1, p.rows), expert_mat_planes(p.layout));
    };
    if (!proj_exact(dl.gate_up) || !proj_exact(dl.down)) return false;
    if (moe.separate_gate_up) {
      if (!dl.separate || !proj_exact(dl.up)) return false;
      // Whole-expert late fallback (hybrid_land_down) dispatches one template kernel for gate and up.
      if (dl.gate_up.layout.format != dl.up.layout.format ||
          (dl.gate_up.layout.format == ExpertLayout::ggml_blocks && dl.gate_up.dtype != dl.up.dtype))
        return false;
    }
    return true;
  }
  if (!mat_bit_exact(moe.gate_up, ExpertMatPlanes::of(moe.gate_up)) ||
      !mat_bit_exact(moe.down, ExpertMatPlanes::of(moe.down)))
    return false;
  if (moe.separate_gate_up) {
    if (!mat_bit_exact(moe.up, ExpertMatPlanes::of(moe.up))) return false;
    if (moe.gate_up.packed() != moe.up.packed() ||
        (moe.gate_up.packed() && moe.gate_up.blk.dtype != moe.up.blk.dtype))
      return false;
  }
  return true;
}

int read_cold_layer_caps(const flyx_bmodel* m, uint32_t* out_caps, uint32_t capacity, uint32_t* out_n_layers) {
  if (!out_n_layers || (capacity > 0 && !out_caps)) return -1;
  for (uint32_t i = 0; i < capacity; ++i) out_caps[i] = 0;
  *out_n_layers = 0;
  const PagedWeightsState* st = m ? m->paged_weights.get() : nullptr;
  if (!st || !st->migrated) return 0;  // nothing bound yet: no layer is known to run anywhere
  const bool exact_situ = m->opt.kernels.moe_situ == kSituExact;
  const int rounds = nvfp4_rounds_of(m->opt.kernels);
  uint32_t n = 0;
  for (size_t li = 0; li < st->expert_layers.size(); ++li) {
    const ExpertLayer& el = st->expert_layers[li];
    if (el.physical_layer < 0 || el.moe_blocks.empty()) continue;
    const uint32_t p = uint32_t(el.physical_layer);
    n = std::max(n, p + 1u);
    if (p >= capacity) continue;
    bool ready = true, down = true, exact = exact_situ, r1 = true, multi = true, unmapped = true;
    for (int blk : el.moe_blocks) {
      const auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
      ready = ready && moe.paged_hybrid_ready;
      down = down && moe.paged_hybrid_down;
      exact = exact && moe_cold_cpu_bit_exact(moe, rounds);
      r1 = r1 && moe.paged_gather_r1;
      multi = multi && moe.paged_gather_multi;
      unmapped = unmapped && !moe.mapped;
    }
    uint32_t bits = 0;
    // The binder gives every paged expert layer in-place host reads (ColdLayerMechanics::has_mapped_pages).
    if (m->cpu_dispatch() && unmapped && el.group_experts > 0 && !el.groups.empty()) bits |= FLYX_COLD_CAP_GPU_MAPPED;
    // Workers already attached decide what they serve; before any, the rule they will be built by.
    const ColdCpuLayerFit fit = cold_cpu_layer_fit(m, *st, li);
    const bool gate_up = fit.gate_up && (!st->workers() || ready);
    const bool whole = gate_up && (st->workers() ? down : fit.whole);
    if (gate_up) bits |= FLYX_COLD_CAP_CPU_GATE_UP;
    if (whole) bits |= FLYX_COLD_CAP_CPU_WHOLE;
    if (gate_up && exact) bits |= FLYX_COLD_CAP_CPU_EXACT;
    // Gathers only where measured and enabled (update_paged_gather_flags), never assumed.
    if (st->paged_gather_measured && r1) bits |= FLYX_COLD_CAP_GATHER_R1;
    if (st->paged_gather_measured && multi) bits |= FLYX_COLD_CAP_GATHER_MULTI;
    out_caps[p] = bits;
  }
  *out_n_layers = n;
  return 0;
}

void prepare_cpu_cold_experts(flyx_bmodel* m, const flyx_resource_plan* plan) {
  if (!m || !plan || plan->n_objects == 0 || !plan->objects) return;
  std::vector<int> layers;
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& o = plan->objects[i];
    if (o.compute_target != FLYX_RES_COMPUTE_CPU) continue;
    if (o.kind != FLYX_RES_OBJ_EXPERT_GROUP || o.owner_kind != FLYX_RES_OWNER_LAYER || o.owner_index < 0) {
      throw std::invalid_argument(std::string("object ") + (o.name ? o.name : "?") +
                                  " asks for CPU compute, which only a layer's routed experts have");
    }
    layers.push_back(o.owner_index);
  }
  if (layers.empty()) return;
  std::sort(layers.begin(), layers.end());
  layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
  PagedWeightsState* st = m->paged_weights.get();
  if (!st || !st->migrated || st->expert_layers.empty()) {
    throw std::runtime_error("the plan hands cold experts to the CPU before any paged expert layer is bound");
  }
  auto layer_text = [](int p) { return "layer " + std::to_string(p); };
  for (int p : layers) {
    const auto it = st->phys_to_expert.find(p);
    if (it == st->phys_to_expert.end()) {
      throw std::runtime_error("the plan hands " + layer_text(p) + "'s cold experts to the CPU, but no paged expert " +
                               layer_text(p) + " is bound");
    }
    const ColdCpuLayerFit fit = cold_cpu_layer_fit(m, *st, it->second);
    if (!fit.gate_up) {
      throw std::runtime_error("the plan hands " + layer_text(p) + "'s cold experts to the CPU, which cannot run them: " +
                               fit.why);
    }
  }
  if (m->verbose && plan->n_cold_splits)
    std::fprintf(stderr, "flyx-cuda: routed CPU split for %zu cold layers (phase %u)\n", layers.size(), plan->phase);
  const bool started = !st->workers();
  std::string why;
  if (!ensure_paged_hybrid_pool(m, *st, &why)) {
    throw std::runtime_error("the plan hands cold experts to the CPU, but " + why);
  }
  if (started) st->hybrid_planes_pending = true;
  for (int p : layers) {
    for (int blk : st->expert_layers[st->phys_to_expert.at(p)].moe_blocks) {
      if (!std::get<MoeBlock>(m->blocks[size_t(blk)]).paged_hybrid_ready) {
        throw std::runtime_error("the plan hands " + layer_text(p) +
                                 "'s cold experts to the CPU, but the CPU workers attached at load do not serve it");
      }
    }
  }
}

#ifdef FLYX_TEST_LEGACY_BIND
template <class LayerRingFn, class ExpertsFn>
uint64_t sum_legacy_migratable(const flyx_bmodel* m, LayerRingFn&& layer_fn, ExpertsFn&& expert_fn) {
  if (!m || has_paged_weights(m) || !m->offload || !m->offload->layers() ||
      m->offload->layers()->weight_layers().empty()) {
    return 0;
  }
  uint64_t total = layer_fn(*m->offload->layers());
  if (m->offload->maps_experts()) {
    // Separately stored gate/up layers free their pages only where migrate_weights migrates them: a published plan
    // with expert_group objects.  Before one, they count as nothing freed (the RAM fit credits no bytes it may keep).
    const bool separate_migrate = !maps_separate_experts(m) ||
                                  (m->paged && m->paged->has_plan() && declares_expert_groups(m->paged->objects()));
    if (separate_migrate) total += expert_fn(m->offload->mapped_experts());
  }
  return total;
}

uint64_t legacy_migratable_host_bytes(const flyx_bmodel* m) {
  return sum_legacy_migratable(
      m, [](const LayerRing& lr) { return lr.paged_migratable_host_bytes(); },
      [](const ExpertAddressSpace& ex) { return ex.paged_migratable_host_bytes(); });
}

uint64_t legacy_migratable_device_bytes(const flyx_bmodel* m) {
  return sum_legacy_migratable(
      m, [](const LayerRing& lr) { return lr.paged_migratable_device_bytes(); },
      [m](const ExpertAddressSpace& ex) { return ex.paged_migratable_device_bytes(m); });
}

uint64_t legacy_migratable_pinned_bytes(const flyx_bmodel* m) {
  return sum_legacy_migratable(
      m, [](const LayerRing& lr) { return lr.paged_migratable_pinned_bytes(); },
      [](const ExpertAddressSpace& ex) { return ex.paged_migratable_pinned_bytes(); });
}

#endif
bool plan_changes_paged_weights(const flyx_bmodel* m, const flyx_resource_plan* plan) {
  if (!has_paged_weights(m) || !m->paged) return false;
  if (!plan) return true;
  if (plan->phase == 2u || plan->phase == 3u) return false;  // VA reservation only: keeps resident pins and bound bases untouched.
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();
  const PagedWeightsState& st = *m->paged_weights;
  if (!st.tail_pinned_tids.empty() || !st.tail_schedule.empty()) return true;

  std::unordered_map<int, uint64_t> next_resident_bytes;
  std::unordered_map<int, int32_t> next_compute_target;
  std::vector<int> manifest_to_tid(plan->n_objects, -1);
  for (uint32_t i = 0; i < plan->n_objects; ++i) {
    const flyx_res_object& fo = plan->objects[i];
    const uint64_t key = fo.key ? fo.key
                                : ((uint64_t(uint32_t(fo.kind)) << 56) | (uint64_t(uint32_t(fo.owner_kind)) << 48) |
                                   (uint64_t(uint32_t(fo.owner_index) & 0xFFFFFFu) << 24) |
                                   uint64_t(uint32_t(fo.part) & 0xFFFFFFu));
    const int tid = rt.find_object_by_key(key);
    if (fo.id >= 0 && uint32_t(fo.id) < manifest_to_tid.size()) manifest_to_tid[size_t(fo.id)] = tid;
    else manifest_to_tid[i] = tid;
    if (tid >= 0) next_compute_target[tid] = fo.compute_target;
    if (tid >= 0 && fo.resident != 0 && fo.bytes > 0) next_resident_bytes[tid] = fo.bytes;
  }
  std::unordered_set<int> next_streamed;
  auto mark_piece = [&](const flyx_res_piece& fp) {
    if (fp.bytes == 0 || fp.object < 0 || size_t(fp.object) >= manifest_to_tid.size()) return;
    const int tid = manifest_to_tid[size_t(fp.object)];
    if (tid >= 0) next_streamed.insert(tid);
  };
  for (uint32_t i = 0; i < plan->n_pull_before_first; ++i) mark_piece(plan->pull_before_first[i]);
  for (uint32_t i = 0; i < plan->n_steps; ++i) {
    const auto& fs = plan->steps[i];
    for (uint32_t k = 0; k < fs.pull_count && uint64_t(fs.pull_offset) + k < plan->n_pieces; ++k) {
      mark_piece(plan->pieces[fs.pull_offset + k]);
    }
  }

  if (rt.has_shared_phase_pool() && plan->phase != rt.plan_phase()) return true;
  for (const auto& obj : st.dense_objs) {
    const auto& rec = tbl.get(obj.tid);
    const bool gpu_acc = st.from_test ? obj.test_gpu_accessible : rec.is_host_gpu_accessible();
    const auto it = next_resident_bytes.find(obj.tid);
    const bool will_res = (it != next_resident_bytes.end());
    if (will_res != obj.currently_resident) return true;
    if (will_res && it->second != rec.logical_bytes) return true;
    const bool will_stream = !will_res && next_streamed.count(obj.tid) != 0;
    if (!will_res && !will_stream && !gpu_acc) return true;  // B2 re-tier needed
    uint8_t* will_base = (will_res || will_stream) ? rec.fixed_device_ptr()
                                                   : (gpu_acc ? rec.host_ptr() : rec.fixed_device_ptr());
    if (will_base != obj.last_bound_base) return true;
  }
  for (const auto& el : st.expert_layers) {
    if (plan->phase == 1u && !el.moe_blocks.empty()) {
      const auto& moe = std::get<MoeBlock>(m->blocks[size_t(el.moe_blocks.front())]);
      const auto next = split_for(plan, el.physical_layer);
      if (std::memcmp(&moe.paged_split, &next, sizeof(next))) return true;
    }
    const int n_groups = int(el.groups.size());
    if (int(el.last_bases.size()) != n_groups) return true;
    for (int gi = 0; gi < n_groups; ++gi) {
      const auto& ge = el.groups[size_t(gi)];
      const auto& rec = tbl.get(ge.tid);
      const auto it = next_resident_bytes.find(ge.tid);
      const bool will_res = (it != next_resident_bytes.end());
      const bool was_res = is_object_resident(rt, ge.tid);
      if (will_res != was_res) return true;
      if (will_res && it->second != rec.logical_bytes) return true;
      const bool will_stream = !will_res && next_streamed.count(ge.tid) != 0;
      if (!will_res && !will_stream && !ge.gpu_accessible) return true;  // B2 re-tier needed
      uint8_t* will_base = (will_res || will_stream)
                               ? rec.fixed_device_ptr()
                               : (ge.gpu_accessible ? rec.host_ptr() : rec.fixed_device_ptr());
      if (will_base != el.last_bases[size_t(gi)]) return true;
      const auto ct_it = next_compute_target.find(ge.tid);
      if (ct_it != next_compute_target.end() && int8_t(ct_it->second) != rec.compute_target) return true;
    }
  }
  return false;
}

namespace {

void ensure_tail_worker(flyx_bmodel* m, PagedWeightsState& st) {
  if (st.tail_running) return;
  st.tail_owner = m;
  st.tail_stop = false;
  st.tail_cancel.store(false, std::memory_order_release);
  st.tail_flush.store(false, std::memory_order_release);
  st.tail_thread = std::thread([&st] {
    try {
      CK(cudaSetDevice(st.device));
    } catch (...) {
      std::lock_guard<std::mutex> lk(st.tail_mu);
      st.tail_err = std::current_exception();
      return;
    }
    constexpr size_t kLowZoneBurstBytes = size_t(128) << 20;
    size_t low_burst_bytes = 0;
    int pace_slot = 0;
    bool pace_armed[2] = {false, false};
    for (;;) {
      TailCopyJob job;
      {
        std::unique_lock<std::mutex> lk(st.tail_mu);
        st.tail_cv.wait(lk, [&] { return st.tail_stop || !st.tail_queue.empty(); });
        if (st.tail_stop && st.tail_queue.empty()) return;
        job = st.tail_queue.front();
        st.tail_queue.pop_front();
        ++st.tail_inflight;
      }
      try {
        const bool skip_low = job.low_zone && st.tail_stop_low_zone.load(std::memory_order_acquire);
        if (!skip_low && !st.tail_cancel.load(std::memory_order_acquire) && job.bytes > 0 && job.dev_dst &&
            job.host_src) {
          auto wait_until_stage_idle = [&]() -> bool {
            // Only pageable WC copies use CPU memcpy workers and need to yield to StepExecutor's CPU staging thread;
            // pinned GPU DMA copies consume zero CPU cores and overlap cleanly with late-pass compute & staging.
            if (!job.gpu_accessible) {
              while (!st.tail_flush.load(std::memory_order_acquire) &&
                     !st.tail_cancel.load(std::memory_order_acquire) &&
                     !(job.low_zone && st.tail_stop_low_zone.load(std::memory_order_acquire)) &&
                     st.tail_owner && st.tail_owner->paged && st.tail_owner->paged->executor().stage_busy()) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
              }
            }
            return !st.tail_cancel.load(std::memory_order_acquire) &&
                   !(job.low_zone && st.tail_stop_low_zone.load(std::memory_order_acquire));
          };
          if (wait_until_stage_idle()) {
            // Double-buffered 256 MiB pacing on low-zone preload keeps PCIe saturated at full Gen5 bandwidth during
            // late prefill + CPU planning without Windows timer-tick sleep stalls while still capping cancel overshoot.
            if (job.low_zone && low_burst_bytes >= kLowZoneBurstBytes) {
              if (!st.tail_pace_ev[pace_slot]) {
                CK(cudaEventCreateWithFlags(&st.tail_pace_ev[pace_slot],
                                            cudaEventDisableTiming | cudaEventBlockingSync));
              }
              CK(cudaEventRecord(st.tail_pace_ev[pace_slot], st.copy_stream));
              pace_armed[pace_slot] = true;
              pace_slot ^= 1;
              if (pace_armed[pace_slot] && st.tail_pace_ev[pace_slot]) {
                if (!st.tail_cancel.load(std::memory_order_acquire) &&
                    !st.tail_stop_low_zone.load(std::memory_order_acquire)) {
                  CK(cudaEventSynchronize(st.tail_pace_ev[pace_slot]));
                }
                pace_armed[pace_slot] = false;
              }
              low_burst_bytes = 0;
            }
            if (!st.tail_cancel.load(std::memory_order_acquire) &&
                !(job.low_zone && st.tail_stop_low_zone.load(std::memory_order_acquire))) {
              if (job.wait_event) {
                CK(cudaStreamWaitEvent(st.copy_stream, job.wait_event, 0));
              }
              if (job.wait_wb_event) {
                CK(cudaStreamWaitEvent(st.copy_stream, job.wait_wb_event, 0));
              }
              if (job.gpu_accessible) {
                CK(cudaMemcpyAsync(job.dev_dst, job.host_src, job.bytes, cudaMemcpyHostToDevice, st.copy_stream));
              } else {
                // Staging is idle right now (or pass has finished and tail_flush is set); 4-thread striped WC copy on
                // 16 MiB chunks finishes each chunk in ~0.3-0.4 ms and yields to wait_until_stage_idle between chunks.
                if (st.tail_owner && st.tail_owner->paged) {
                  st.tail_owner->paged->transfer_engine().copy_pageable_h2d(
                      job.dev_dst, job.host_src, job.bytes, st.copy_stream, /*parallel=*/true, wait_until_stage_idle);
                }
              }
              if (job.low_zone) low_burst_bytes += job.bytes;
              if (!st.tail_cancel.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(st.tail_mu);
                st.tail_completed.push_back(TailCompleted{job.tid, job.bytes, job.pool_offset});
              }
            }
          }
        }
      } catch (...) {
        std::lock_guard<std::mutex> lk(st.tail_mu);
        if (!st.tail_err) st.tail_err = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(st.tail_mu);
        if (st.tail_inflight > 0) --st.tail_inflight;
        if (st.tail_queue.empty() && st.tail_inflight == 0) {
          low_burst_bytes = 0;
          pace_armed[0] = pace_armed[1] = false;
          st.tail_done_cv.notify_all();
        }
      }
    }
  });
  st.tail_running = true;
}

void drain_tail_preload_locked(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  PagedWeightsState& st = *m->paged_weights;
  std::vector<TailCompleted> completed;
  std::exception_ptr err;
  if (st.tail_running) {
    // Stop queuing any further low-zone speculative copies once phase=1 publish is ready (post-heat resident set
    // is now authoritative), while letting high-zone copies and the already-launched in-flight burst complete.
    st.tail_stop_low_zone.store(true, std::memory_order_release);
    st.tail_flush.store(true, std::memory_order_release);
    std::unique_lock<std::mutex> lk(st.tail_mu);
    st.tail_queue.erase(std::remove_if(st.tail_queue.begin(), st.tail_queue.end(),
                                       [](const TailCopyJob& j) { return j.low_zone; }),
                        st.tail_queue.end());
    st.tail_done_cv.wait(lk, [&] { return st.tail_queue.empty() && st.tail_inflight == 0; });
    completed.swap(st.tail_completed);
    err = st.tail_err;
    st.tail_err = nullptr;
  }
  st.tail_schedule.clear();
  st.tail_cursor = 0;
  st.tail_step_needs_event.clear();
  st.tail_wb_needs_event.clear();
  if (err) std::rethrow_exception(err);
  size_t actual_bytes = 0;
  for (const auto& done : completed) {
    if (done.pool_offset != ObjectRecord::kNoPoolOffset && m->paged) {
      m->paged->mark_pool_contents_valid(done.tid, done.pool_offset, done.bytes);
    } else if (m->paged) {
      m->paged->mark_runtime_populated(done.tid, done.bytes);
    }
    st.resident_populated[done.tid] = done.bytes;
    actual_bytes += done.bytes;
  }
  st.tail_preloaded_bytes = actual_bytes;
}

}  // namespace

void drain_paged_weight_streams(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  drain_tail_preload_locked(m);
  if (m->paged_weights->copy_stream) {
    CK(cudaStreamSynchronize(m->paged_weights->copy_stream));
    if (m->paged) m->paged->transfer_engine().clear_wc_ring_pending();
  }
  for (auto& el : m->paged_weights->expert_layers) {
    for (int s = 0; s < ExpertLayer::kDevBasesSlots; ++s) {
      if (el.base_slot_pending[s]) {
        CK(cudaEventSynchronize(el.base_slot_done[s]));
        el.base_slot_pending[s] = 0;
      }
    }
  }
}

void cancel_tail_decode_preload(flyx_bmodel* m) noexcept {
  if (!m || !m->paged_weights) return;
  PagedWeightsState& st = *m->paged_weights;
  st.tail_cancel.store(true, std::memory_order_release);
  st.tail_stop_low_zone.store(true, std::memory_order_release);
  st.tail_flush.store(true, std::memory_order_release);
  if (st.tail_running) {
    std::unique_lock<std::mutex> lk(st.tail_mu);
    st.tail_queue.clear();
    st.tail_done_cv.wait(lk, [&] { return st.tail_queue.empty() && st.tail_inflight == 0; });
    st.tail_completed.clear();
    st.tail_err = nullptr;
  }
  st.tail_step_needs_event.clear();
  st.tail_wb_needs_event.clear();
  if (st.copy_stream) {
    (void)cudaStreamSynchronize(st.copy_stream);
    if (m->paged) m->paged->transfer_engine().clear_wc_ring_pending();
  }
  st.tail_schedule.clear();
  st.tail_cursor = 0;
  st.tail_preloaded_bytes = 0;
  st.tail_total_decode_only_bytes = 0;
  st.tail_scheduled_bytes = 0;
  st.tail_headroom_bytes = 0;
  if (m->paged) {
    for (int tid : st.tail_pinned_tids) {
      try {
        m->paged->unpin_resident_object(tid);
      } catch (...) {
      }
      st.resident_populated.erase(tid);
    }
  }
  st.tail_pinned_tids.clear();
}

void prepare_tail_decode_preload(flyx_bmodel* m, const StepLists& active_lists) {
  if (!has_paged_weights(m) || !m->paged) return;
  PagedRuntime& rt = *m->paged;
  PagedWeightsState& st = *m->paged_weights;
  // If a prior prefill pass on the same phase-0 plan ran without an intervening decode publish (e.g. multi-pass
  // prompt > 32K), unpin any leftover tail-preloaded fixed VAs before StepExecutor::start_pass binds the arena.
  if (!st.tail_pinned_tids.empty() || !st.tail_schedule.empty()) {
    cancel_tail_decode_preload(m);
  }
  if (rt.plan_phase() != 0u || active_lists.steps.empty() || rt.last_decode_resident_holds().empty()) return;

  // Shared phase pool mode:
  //   1) High-zone decode weights (disjoint from [0, prefill_arena_end) and other active phase-0 pool residents)
  //      start copying at step 0 with zero compute dependency (already empty when pre-populated at load).
  //   2) Low-zone pinned decode weights whose pool slot [offset, offset+bytes) is released after step `last_s`
  //      (and never touched again by any step > last_s) wait on step `last_s`'s compute-stream event and stream back
  //      asynchronously at full PCIe bandwidth during the remaining prefill steps, head, router heat, and decode plan!
  if (rt.has_shared_phase_pool()) {
    const auto all_decode = rt.decode_pool_weights();
    if (all_decode.empty() || !rt.objects().stream_arena_ptr()) return;
    const ObjectTable& tbl = rt.objects();
    struct HostInfo {
      const uint8_t* ptr = nullptr;
      bool gpu_accessible = false;
    };
    std::unordered_map<int, HostInfo> host_by_tid;
    for (const auto& d : st.dense_objs) {
      const auto& rec = tbl.get(d.tid);
      const uint8_t* ptr = (st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr;
      if (ptr) host_by_tid[d.tid] = {ptr, st.from_test ? d.test_gpu_accessible : rec.is_host_gpu_accessible()};
    }
    for (const auto& el : st.expert_layers) {
      for (const auto& ge : el.groups) {
        const auto& rec = tbl.get(ge.tid);
        const uint8_t* ptr =
            ge.host_ptr ? ge.host_ptr : ((st.from_test || rec.has_host_backing()) ? rec.host_ptr() : nullptr);
        if (ptr) host_by_tid[ge.tid] = {ptr, ge.gpu_accessible};
      }
    }

    // Build exact per-interval last-touch step over the active prefill pass's stream_arena uses.
    const int n_steps = int(active_lists.steps.size());
    struct ArenaTouch {
      size_t lo = 0;
      size_t hi = 0;
      int last_step = -1;
    };
    std::vector<ArenaTouch> touches;
    std::vector<ArenaTouch> wb_touches;
    touches.reserve(active_lists.steps.size() * 8);
    wb_touches.reserve(active_lists.steps.size() * 2);
    // Track live arena pieces by (object, offset, bytes, arena_offset) -> release step (default n_steps - 1).
    struct LiveKey {
      int obj;
      size_t off;
      size_t bytes;
      size_t arena_off;
      bool operator==(const LiveKey& o) const noexcept {
        return obj == o.obj && off == o.off && bytes == o.bytes && arena_off == o.arena_off;
      }
    };
    struct LiveHash {
      size_t operator()(const LiveKey& k) const noexcept {
        size_t h = std::hash<int>{}(k.obj);
        h ^= std::hash<size_t>{}(k.arena_off) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h ^= std::hash<size_t>{}(k.bytes) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
      }
    };
    std::unordered_map<LiveKey, int, LiveHash> live_arena;
    auto note_acquire = [&](const StepPiece& p) {
      if (p.bytes == 0 || p.arena_offset == kNoArenaOffset) return;
      live_arena[LiveKey{p.object, p.offset, p.bytes, p.arena_offset}] = n_steps - 1;
    };
    auto note_wb = [&](const StepPiece& p, int step_idx) {
      if (p.bytes == 0) return;
      if (p.arena_offset != kNoArenaOffset) {
        wb_touches.push_back({p.arena_offset, p.arena_offset + p.bytes, step_idx});
        touches.push_back({p.arena_offset, p.arena_offset + p.bytes, step_idx});
        return;
      }
      const size_t plo = p.offset;
      const size_t phi = p.offset + p.bytes;
      for (const auto& [lk, last_s] : live_arena) {
        (void)last_s;
        if (lk.obj != p.object) continue;
        const size_t llo = lk.off;
        const size_t lhi = lk.off + lk.bytes;
        const size_t ov_lo = std::max(plo, llo);
        const size_t ov_hi = std::min(phi, lhi);
        if (ov_hi <= ov_lo) continue;
        const size_t alo = lk.arena_off + (ov_lo - llo);
        const size_t ahi = lk.arena_off + (ov_hi - llo);
        wb_touches.push_back({alo, ahi, step_idx});
        touches.push_back({alo, ahi, step_idx});
      }
    };
    auto note_release = [&](const StepPiece& p, int step_idx) {
      if (p.bytes == 0 || p.arena_offset == kNoArenaOffset) return;
      const LiveKey lk{p.object, p.offset, p.bytes, p.arena_offset};
      touches.push_back({p.arena_offset, p.arena_offset + p.bytes, step_idx});
      live_arena.erase(lk);
    };
    for (const auto& p : active_lists.pull_before_first) note_acquire(p);
    for (int si = 0; si < n_steps; ++si) {
      const auto& step = active_lists.steps[size_t(si)];
      if (step.workspace_bytes > 0 && step.workspace_arena_offset != kNoArenaOffset) {
        touches.push_back({step.workspace_arena_offset, step.workspace_arena_offset + step.workspace_bytes, si});
      }
      for (const auto& p : step.allocate) note_acquire(p);
      for (const auto& p : step.pull_for_next) note_acquire(p);
      for (const auto& p : step.write_back) note_wb(p, si);
      for (const auto& p : step.release) note_release(p, si);
    }
    for (const auto& [lk, last_s] : live_arena) {
      touches.push_back({lk.arena_off, lk.arena_off + lk.bytes, last_s});
    }

    // Active phase-0 pool-resident objects (must never be overwritten by another tid).
    std::vector<PagedRuntime::PoolSlot> phase0_res;
    for (size_t i = 0; i < tbl.size(); ++i) {
      const auto& rec = tbl.get(int(i));
      if (rec.is_pool_resident() && rec.resident_pool_bytes > 0) {
        phase0_res.push_back({int(i), rec.resident_pool_offset, rec.resident_pool_bytes});
      }
    }

    size_t sched_bytes = 0;
    st.tail_schedule.clear();
    st.tail_step_needs_event.assign(size_t(n_steps), 0);
    st.tail_wb_needs_event.assign(size_t(n_steps), 0);
    for (const auto& slot : all_decode) {
      if (rt.is_pool_contents_valid(slot.tid, slot.bytes)) continue;
      auto hit = host_by_tid.find(slot.tid);
      if (hit == host_by_tid.end() || !hit->second.ptr) continue;
      const size_t slo = slot.offset, shi = slot.offset + slot.bytes;
      bool collides_other_res = false;
      for (const auto& pr : phase0_res) {
        if (pr.tid == slot.tid && pr.offset == slot.offset) continue;
        if (slo < pr.offset + pr.bytes && pr.offset < shi) {
          collides_other_res = true;
          break;
        }
      }
      if (collides_other_res) continue;

      int last_touch = -1;
      for (const auto& t : touches) {
        if (slo < t.hi && t.lo < shi && t.last_step > last_touch) last_touch = t.last_step;
      }
      int last_wb = -1;
      for (const auto& w : wb_touches) {
        if (slo < w.hi && w.lo < shi && w.last_step > last_wb) last_wb = w.last_step;
      }
      const bool is_low = (last_touch >= 0 || last_wb >= 0);
      // Only overlap pinned low-zone slots (full PCIe DMA, zero CPU memcpy contention with prefill staging).
      if (is_low && !hit->second.gpu_accessible) continue;

      TailPreloadItem item;
      item.tid = slot.tid;
      item.ready_after_step = is_low ? std::max(last_touch, last_wb) : 0;
      item.wait_compute_step = last_touch;
      item.wait_wb_step = last_wb;
      item.bytes = slot.bytes;
      item.gran_bytes = 0;
      item.pool_offset = slot.offset;
      item.host_src = hit->second.ptr;
      item.gpu_accessible = hit->second.gpu_accessible;
      item.low_zone = is_low;
      item.is_expert = (tbl.get(slot.tid).kind == ObjectClass::expert_group);
      if (last_touch >= 0 && last_touch < n_steps) st.tail_step_needs_event[size_t(last_touch)] = 1;
      if (last_wb >= 0 && last_wb < n_steps) st.tail_wb_needs_event[size_t(last_wb)] = 1;
      st.tail_schedule.push_back(item);
      sched_bytes += slot.bytes;
    }
    if (st.tail_schedule.empty()) return;
    st.hist_cached_for_gather = false;
    std::sort(st.tail_schedule.begin(), st.tail_schedule.end(),
              [](const TailPreloadItem& a, const TailPreloadItem& b) {
                if (a.low_zone != b.low_zone) return !a.low_zone;
                if (a.ready_after_step != b.ready_after_step) return a.ready_after_step < b.ready_after_step;
                // Copy always-resident non-expert weights (dense/head/embed/drafter) before experts so speculative
                // low-zone overlap never spends early step48 bandwidth on experts that prompt heat might evict.
                if (a.is_expert != b.is_expert) return !a.is_expert;
                return a.pool_offset < b.pool_offset;
              });
    st.tail_cursor = 0;
    st.tail_total_decode_only_bytes = sched_bytes;
    st.tail_scheduled_bytes = sched_bytes;
    st.tail_headroom_bytes = rt.objects().stream_arena_mapped_bytes() > rt.shared_pool_prefill_arena_end_bytes()
                                 ? (rt.objects().stream_arena_mapped_bytes() - rt.shared_pool_prefill_arena_end_bytes())
                                 : 0;
    st.tail_preloaded_bytes = 0;
    st.tail_cancel.store(false, std::memory_order_release);
    st.tail_stop_low_zone.store(false, std::memory_order_release);
    st.tail_flush.store(false, std::memory_order_release);
    if (m->verbose) {
      size_t early_b = 0, s_penult_b = 0, s_last_b = 0;
      for (const auto& it : st.tail_schedule) {
        if (!it.low_zone || it.ready_after_step < n_steps - 2) early_b += it.bytes;
        else if (it.ready_after_step == n_steps - 2) s_penult_b += it.bytes;
        else s_last_b += it.bytes;
      }
      std::fprintf(stderr,
                   "flyx-cuda: tail preload schedule (%zu objs, %.1f MiB): early(<%d)=%.1f MiB, step%d=%.1f MiB, "
                   "step%d=%.1f MiB\n",
                   st.tail_schedule.size(), double(sched_bytes) / double(1 << 20), n_steps - 2,
                   double(early_b) / double(1 << 20), n_steps - 2, double(s_penult_b) / double(1 << 20), n_steps - 1,
                   double(s_last_b) / double(1 << 20));
    }
    ensure_tail_worker(m, st);
    return;
  }

  const size_t created = rt.device_pool().created_bytes();
  const size_t sim_peak = rt.simulated_peak_dev_bytes();
  const size_t pool_free = rt.device_pool().free_bytes();
  const size_t headroom = (created > sim_peak) ? std::min(created - sim_peak, pool_free) : 0;
  if (headroom == 0) return;

  const ObjectTable& tbl = rt.objects();
  const size_t gran = tbl.granule();

  // Compute the last prefill step that uses each layer / embed / head and each object tid.
  int last_embed_step = -1;
  int last_head_step = -1;
  int last_drafter_step = -1;
  std::unordered_map<int, int> last_phys_step;
  std::unordered_map<int, int> last_tid_step;
  auto bump = [](std::unordered_map<int, int>& map, int key, int step) {
    auto it = map.find(key);
    if (it == map.end() || step > it->second) map[key] = step;
  };
  for (int si = 0; si < int(active_lists.steps.size()); ++si) {
    const auto& step = active_lists.steps[size_t(si)];
    if (step.kind == FLYX_RES_STEP_EMBED) last_embed_step = si;
    else if (step.kind == FLYX_RES_STEP_HEAD) last_head_step = si;
    else if (step.kind == FLYX_RES_STEP_DRAFTER_CONTEXT || step.kind == FLYX_RES_STEP_DRAFTER_ROUND)
      last_drafter_step = si;
    else if (step.kind == FLYX_RES_STEP_LAYER && step.physical_layer >= 0) bump(last_phys_step, step.physical_layer, si);
    for (const auto& p : step.release) bump(last_tid_step, p.object, si);
    for (const auto& p : step.pull_for_next) bump(last_tid_step, p.object, si);
    for (const auto& p : step.allocate) bump(last_tid_step, p.object, si);
  }

  // Index weight host slabs by table id for O(1) lookup.
  struct HostInfo {
    const uint8_t* ptr = nullptr;
    bool gpu_accessible = false;
  };
  std::unordered_map<int, HostInfo> host_by_tid;
  for (const auto& d : st.dense_objs) {
    const auto& rec = tbl.get(d.tid);
    const uint8_t* ptr = rec.host_ptr();
    if (ptr) host_by_tid[d.tid] = {ptr, st.from_test ? d.test_gpu_accessible : rec.is_host_gpu_accessible()};
  }
  for (const auto& el : st.expert_layers) {
    for (const auto& ge : el.groups) {
      const auto& rec = tbl.get(ge.tid);
      const uint8_t* ptr = ge.host_ptr ? ge.host_ptr : rec.host_ptr();
      if (ptr) host_by_tid[ge.tid] = {ptr, ge.gpu_accessible};
    }
  }

  std::vector<TailPreloadItem> candidates;
  size_t total_decode_only = 0;
  for (const auto& dp : rt.last_decode_resident_holds()) {
    if (dp.object < 0 || dp.bytes == 0) continue;
    if (is_object_resident(rt, dp.object)) continue;
    auto pop_it = st.resident_populated.find(dp.object);
    if (pop_it != st.resident_populated.end() && pop_it->second == dp.bytes) continue;
    auto hit = host_by_tid.find(dp.object);
    if (hit == host_by_tid.end() || !hit->second.ptr) continue;
    const auto& rec = tbl.get(dp.object);
    int ready_step = -1;
    if (rec.kind == ObjectClass::embed_weights) {
      ready_step = last_embed_step;
    } else if (rec.kind == ObjectClass::head_weights) {
      ready_step = last_head_step;
    } else if (rec.kind == ObjectClass::drafter_weights) {
      ready_step = last_drafter_step;
    } else if ((rec.kind == ObjectClass::dense_weights || rec.kind == ObjectClass::expert_group) &&
               rec.owner_kind == FLYX_RES_OWNER_LAYER) {
      if (auto pit = last_phys_step.find(rec.owner_index); pit != last_phys_step.end()) ready_step = pit->second;
    }
    if (auto tit = last_tid_step.find(dp.object); tit != last_tid_step.end()) {
      ready_step = std::max(ready_step, tit->second);
    }
    if (ready_step < 0) continue;
    total_decode_only += dp.bytes;
    TailPreloadItem item;
    item.tid = dp.object;
    item.ready_after_step = ready_step;
    item.bytes = dp.bytes;
    item.gran_bytes = vmm::round_up(dp.bytes, gran);
    item.host_src = hit->second.ptr;
    item.gpu_accessible = hit->second.gpu_accessible;
    candidates.push_back(item);
  }
  if (candidates.empty()) return;

  std::sort(candidates.begin(), candidates.end(), [](const TailPreloadItem& a, const TailPreloadItem& b) {
    if (a.ready_after_step != b.ready_after_step) return a.ready_after_step < b.ready_after_step;
    return a.tid < b.tid;
  });

  size_t rem_budget = headroom;
  size_t sched_bytes = 0;
  st.tail_schedule.clear();
  for (const auto& c : candidates) {
    if (c.gran_bytes <= rem_budget) {
      rem_budget -= c.gran_bytes;
      sched_bytes += c.bytes;
      st.tail_schedule.push_back(c);
    }
  }
  if (st.tail_schedule.empty()) return;

  st.tail_cursor = 0;
  st.tail_total_decode_only_bytes = total_decode_only;
  st.tail_scheduled_bytes = sched_bytes;
  st.tail_headroom_bytes = headroom;
  st.tail_preloaded_bytes = 0;
  st.tail_cancel.store(false, std::memory_order_release);
  st.tail_flush.store(false, std::memory_order_release);
  ensure_tail_worker(m, st);
}

void record_tail_step_event(flyx_bmodel* m, size_t step_idx, cudaStream_t compute_stream,
                            cudaStream_t exec_copy_stream) {
  if (!has_paged_weights(m)) return;
  PagedWeightsState& st = *m->paged_weights;
  if (compute_stream && step_idx < st.tail_step_needs_event.size() && st.tail_step_needs_event[step_idx]) {
    if (st.tail_step_events.size() <= step_idx) st.tail_step_events.resize(step_idx + 1, nullptr);
    if (!st.tail_step_events[step_idx]) {
      CK(cudaEventCreateWithFlags(&st.tail_step_events[step_idx], cudaEventDisableTiming));
    }
    CK(cudaEventRecord(st.tail_step_events[step_idx], compute_stream));
  }
  if (step_idx < st.tail_wb_needs_event.size() && st.tail_wb_needs_event[step_idx]) {
    cudaStream_t wb_st = exec_copy_stream ? exec_copy_stream : compute_stream;
    if (wb_st) {
      if (st.tail_wb_events.size() <= step_idx) st.tail_wb_events.resize(step_idx + 1, nullptr);
      if (!st.tail_wb_events[step_idx]) {
        CK(cudaEventCreateWithFlags(&st.tail_wb_events[step_idx], cudaEventDisableTiming));
      }
      CK(cudaEventRecord(st.tail_wb_events[step_idx], wb_st));
    }
  }
}

void advance_tail_decode_preload(flyx_bmodel* m, size_t completed_step, size_t total_steps, bool is_last_step) {
  if (!has_paged_weights(m) || !m->paged) return;
  PagedWeightsState& st = *m->paged_weights;
  if (st.tail_cursor >= st.tail_schedule.size()) return;
  PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();

  // Spread cuMemMap across the first half of the remaining steps so late-ready looped layers (e.g. L6-L17
  // finishing at step 83) finish mapping well before the pass ends, giving tail_thread time to complete H2D
  // copies while the final layers compute and reducing post-pass drain to ~0 ms.
  constexpr size_t kMinMapPerStep = size_t(512) << 20;
  constexpr size_t kMaxMapPerStep = size_t(2048) << 20;
  size_t map_budget = kMinMapPerStep;
  if (!is_last_step) {
    size_t ready_bytes = 0;
    for (size_t i = st.tail_cursor; i < st.tail_schedule.size(); ++i) {
      if (st.tail_schedule[i].ready_after_step > int(completed_step)) break;
      ready_bytes += st.tail_schedule[i].gran_bytes;
    }
    const size_t rem_steps =
        (total_steps > completed_step + 6) ? (total_steps - completed_step - 6) : size_t(1);
    const size_t target_steps_left = std::max<size_t>(1, rem_steps / 2);
    const size_t pace_bytes = (ready_bytes + target_steps_left - 1) / target_steps_left;
    map_budget = std::clamp(pace_bytes, kMinMapPerStep, kMaxMapPerStep);
  }
  size_t mapped_this_step = 0;
  std::vector<TailCopyJob> batch;
  while (st.tail_cursor < st.tail_schedule.size()) {
    const auto& item = st.tail_schedule[st.tail_cursor];
    if (item.ready_after_step > int(completed_step)) break;
    if (!is_last_step && mapped_this_step >= map_budget) break;
    ++st.tail_cursor;
    if (item.pool_offset != ObjectRecord::kNoPoolOffset) {
      uint8_t* arena_base = tbl.stream_arena_ptr();
      if (!arena_base || item.pool_offset + item.bytes > tbl.stream_arena_mapped_bytes()) continue;
      cudaEvent_t wait_ev = nullptr;
      if (item.wait_compute_step >= 0 && size_t(item.wait_compute_step) < st.tail_step_events.size()) {
        wait_ev = st.tail_step_events[size_t(item.wait_compute_step)];
      }
      cudaEvent_t wait_wb_ev = nullptr;
      if (item.wait_wb_step >= 0 && size_t(item.wait_wb_step) < st.tail_wb_events.size()) {
        wait_wb_ev = st.tail_wb_events[size_t(item.wait_wb_step)];
      }
      if (item.wait_compute_step >= 0 && !wait_ev) continue;  // never write low-zone without its compute-step fence
      if (item.wait_wb_step >= 0 && !wait_wb_ev) continue;    // never overwrite an in-flight write-back D2H span
      st.tail_preloaded_bytes += item.bytes;
      batch.push_back({item.tid, arena_base + item.pool_offset, item.host_src, item.bytes, item.pool_offset,
                       item.gpu_accessible, item.low_zone, wait_ev, wait_wb_ev});
      continue;
    }
    const auto& rec = tbl.get(item.tid);
    if (rec.is_arena_bound() || rec.mapped_bytes > 0 || is_object_resident(rt, item.tid)) continue;
    if (rt.device_pool().free_bytes() < item.gran_bytes) continue;
    rt.pin_resident_object(item.tid, item.bytes);
    uint8_t* dev_dst = const_cast<uint8_t*>(rt.resident_device_ptr(item.tid));
    if (!dev_dst) continue;
    st.tail_pinned_tids.push_back(item.tid);
    st.tail_preloaded_bytes += item.bytes;
    mapped_this_step += item.gran_bytes;
    batch.push_back({item.tid, dev_dst, item.host_src, item.bytes, ObjectRecord::kNoPoolOffset, item.gpu_accessible});
  }
  if (!batch.empty()) {
    {
      std::lock_guard<std::mutex> lk(st.tail_mu);
      for (const auto& job : batch) st.tail_queue.push_back(job);
    }
    st.tail_cv.notify_one();
  }
}

int is_paged_expert_gpu_host_accessible(const flyx_bmodel* m, const MoeBlock* moe, int expert) {
  if (!has_paged_weights(m) || !moe || expert < 0) return -1;
  const auto& st = *m->paged_weights;
  for (const auto& el : st.expert_layers) {
    bool match = false;
    for (int blk : el.moe_blocks) {
      if (&std::get<MoeBlock>(m->blocks[size_t(blk)]) == moe) {
        match = true;
        break;
      }
    }
    if (!match) continue;
    if (el.group_experts > 0) {
      const int gi = expert / el.group_experts;
      if (gi >= 0 && size_t(gi) < el.groups.size()) {
        const auto& ge = el.groups[size_t(gi)];
        if (expert >= ge.first_expert && expert < ge.first_expert + ge.count) {
          return ge.gpu_accessible ? 1 : 0;
        }
      }
    }
    for (const auto& ge : el.groups) {
      if (expert >= ge.first_expert && expert < ge.first_expert + ge.count) {
        return ge.gpu_accessible ? 1 : 0;
      }
    }
    return -1;
  }
  return -1;
}

int read_paged_router_hits(const flyx_bmodel* m, const MoeBlock* moe, uint64_t* out_distinct, uint64_t* out_rows,
                           uint64_t* per_expert, int32_t n_per_expert) {
  if (!has_paged_weights(m) || !moe || !moe->route_histogram || moe->n_experts <= 0) return -1;
  if (n_per_expert < 0 || (n_per_expert > 0 && !per_expert)) return -1;
  auto& st = *m->paged_weights;
  size_t found_idx = st.expert_layers.size();
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const auto& el = st.expert_layers[li];
    for (int blk : el.moe_blocks) {
      if (&std::get<MoeBlock>(m->blocks[size_t(blk)]) == moe) {
        found_idx = li;
        break;
      }
    }
    if (found_idx < st.expert_layers.size()) break;
  }
  if (found_idx >= st.expert_layers.size()) return -1;
  const ExpertLayer* found = &st.expert_layers[found_idx];
  const int E = moe->n_experts;
  // Batch all layers' small (1 KiB) route_histogram D2H copies into ONE non-blocking pinned async transfer so
  // Engine::ingest_router_hits pays 1 async sync instead of N legacy stream-0 stalls against tail_preload.
  if (st.hist_valid.size() != st.expert_layers.size()) {
    st.hist_valid.assign(st.expert_layers.size(), 0);
  }
  if (!st.hist_valid[found_idx]) {
    if (!st.hist_stream) {
      if (cudaStreamCreateWithFlags(&st.hist_stream, cudaStreamNonBlocking) != cudaSuccess) return -1;
    }
    st.hist_offsets.assign(st.expert_layers.size(), 0);
    size_t total_u32 = 0;
    for (size_t li = 0; li < st.expert_layers.size(); ++li) {
      st.hist_offsets[li] = total_u32;
      if (st.expert_layers[li].route_histogram && st.expert_layers[li].n_experts > 0) {
        total_u32 += size_t(st.expert_layers[li].n_experts) * 2u;
      }
    }
    if (total_u32 > st.host_hist_cap) {
      if (st.host_hist_pinned) {
        (void)cudaFreeHost(st.host_hist_pinned);
        st.host_hist_pinned = nullptr;
        st.host_hist_cap = 0;
      }
      if (cudaMallocHost(&st.host_hist_pinned, total_u32 * sizeof(uint32_t)) != cudaSuccess) return -1;
      st.host_hist_cap = total_u32;
    }
    for (size_t li = 0; li < st.expert_layers.size(); ++li) {
      const auto& el = st.expert_layers[li];
      if (!el.route_histogram || el.n_experts <= 0) continue;
      if (cudaMemcpyAsync(st.host_hist_pinned + st.hist_offsets[li], el.route_histogram,
                          size_t(el.n_experts) * 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                          st.hist_stream) != cudaSuccess) {
        return -1;
      }
    }
    if (cudaStreamSynchronize(st.hist_stream) != cudaSuccess) return -1;
    std::fill(st.hist_valid.begin(), st.hist_valid.end(), uint8_t(1));
    st.hist_cached_for_gather = true;
  }
  const uint32_t* live = st.host_hist_pinned + st.hist_offsets[found_idx];
  st.hist_valid[found_idx] = 0;
  uint64_t cold_distinct = 0;
  uint64_t cold_rows = 0;
  for (int e = 0; e < E; ++e) {
    const uint64_t hits = uint64_t(live[size_t(e)]) + uint64_t(live[size_t(E + e)]);
    if (per_expert && e < n_per_expert) per_expert[size_t(e)] = hits;
    const bool is_res = (size_t(e) < found->last_resident.size() && found->last_resident[size_t(e)] != 0);
    if (!is_res && hits > 0) {
      ++cold_distinct;
      cold_rows += hits;
    }
  }
  if (out_distinct) *out_distinct = cold_distinct;
  if (out_rows) *out_rows = cold_rows;
  return 0;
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
    for (int wl : d.weight_layers) {
      if (wl >= 0 && size_t(wl) < out.size()) {
        out[size_t(wl)].dense_on_device = d.currently_resident ? 1 : 0;
      }
    }
  }
  for (const auto& el : st.expert_layers) {
    for (int wl : el.weight_layers) {
      if (wl >= 0 && size_t(wl) < out.size()) {
        out[size_t(wl)].resident_experts = el.resident_experts;
      }
    }
  }
  return out;
}

void release_pageable_stage(flyx_bmodel* m) {
  if (m && m->paged_weights) hold_pageable_stage(m, *m->paged_weights, 0);
}

void take_pageable_stage(flyx_bmodel* m) {
  if (m && m->paged_weights) hold_pageable_stage(m, *m->paged_weights, m->paged_weights->pageable_stage_planned);
}

void on_paged_plan_cleared(flyx_bmodel* m) {
  if (!m || !m->paged_weights) return;
  m->paged_weights->pageable_stage_planned = 0;
  release_pageable_stage(m);
  cancel_tail_decode_preload(m);
  m->paged_any_pageable_decode = false;
  m->paged_weights->resident_populated.clear();
  m->paged_weights->has_decode_sig = false;
  m->paged_weights->initial_high_zone_populated = false;
  m->paged_weights->hist_cached_for_gather = false;
  m->paged_weights->last_decode_dense_bases.clear();
  m->paged_weights->last_decode_expert_bases.clear();
  m->paged_weights->last_decode_expert_resident.clear();
}

void stage_pageable_decode_experts(flyx_bmodel* m, const MoeBlock* moe, const int* moe_idx_dev, int n_pairs,
                                   cudaStream_t st) {
  if (!has_paged_weights(m) || !moe || !moe->paged_any_pageable_cold || !moe_idx_dev || n_pairs <= 0) return;
  auto& wst = *m->paged_weights;
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();

  ExpertLayer* found = nullptr;
  for (auto& el : wst.expert_layers) {
    for (int blk : el.moe_blocks) {
      if (&std::get<MoeBlock>(m->blocks[size_t(blk)]) == moe) {
        found = &el;
        break;
      }
    }
    if (found) break;
  }
  if (!found || found->group_experts <= 0) return;

  // Read routed expert IDs (32-512 bytes) after router completes on `st`.
  std::vector<int> ids(size_t(n_pairs), -1);
  CK(cudaMemcpyAsync(ids.data(), moe_idx_dev, size_t(n_pairs) * sizeof(int), cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));

  // Deduplicate routed expert groups that live in PageablePool (!resident && !gpu_accessible).
  std::vector<int> hit_groups;
  hit_groups.reserve(size_t(n_pairs));
  size_t total_bytes = 0;
  for (int e : ids) {
    if (e < 0 || e >= found->n_experts) continue;
    const int gi = e / found->group_experts;
    if (gi < 0 || size_t(gi) >= found->groups.size()) continue;
    const auto& ge = found->groups[size_t(gi)];
    if (is_object_resident(rt, ge.tid) || ge.gpu_accessible) continue;
    const auto& rec = tbl.get(ge.tid);
    if (!rec.host_ptr() || ge.slab_bytes == 0) continue;
    if (std::find(hit_groups.begin(), hit_groups.end(), gi) == hit_groups.end()) {
      hit_groups.push_back(gi);
      total_bytes = pageable_stage_next(total_bytes, ge.slab_bytes);
    }
  }
  if (hit_groups.empty()) return;

  if (total_bytes > wst.pageable_decode_buf_bytes) {
    // The publish sized the stage for the widest lowered round (hold_pageable_stage), so a round reaches here only
    // past it: a round plan lowered after that publish, or a round under a plan that priced no stage.  It still runs
    // (grown once to the layer's bound for its pairs, never per new routing) and the next publish sizes it again;
    // the routes' read above synchronized `st`, so the previous layers' kernels reading the old buffer are done.
    std::vector<size_t> slabs;
    for (const auto& ge : found->groups) {
      if (ge.slab_bytes == 0 || ge.gpu_accessible || is_object_resident(rt, ge.tid)) continue;
      if (!tbl.get(ge.tid).host_ptr()) continue;
      slabs.push_back(ge.slab_bytes);
    }
    const size_t want = pageable_stage_capacity(wst.pageable_decode_buf_bytes, total_bytes,
                                                pageable_stage_bound(std::move(slabs), n_pairs));
    if (m->verbose)
      std::fprintf(stderr,
                   "flyx-cuda: pageable expert stage grows past its publish: %.1f -> %.1f MiB (a round of %d pairs "
                   "packs %.1f MiB)\n",
                   double(wst.pageable_decode_buf_bytes) / double(1 << 20), double(want) / double(1 << 20), n_pairs,
                   double(total_bytes) / double(1 << 20));
    hold_pageable_stage(m, wst, want);
  }

  std::vector<const uint8_t*> patched_bases = found->baseline_bases;
  size_t off = 0;
  for (int gi : hit_groups) {
    const auto& ge = found->groups[size_t(gi)];
    const auto& rec = tbl.get(ge.tid);
    off = pageable_stage_align(off);
    uint8_t* dst = wst.pageable_decode_buf + off;
    m->paged->transfer_engine().copy_pageable_h2d(dst, rec.host_ptr(), ge.slab_bytes, st, /*parallel=*/true);
    patched_bases[size_t(gi)] = dst;
    off = pageable_stage_next(off, ge.slab_bytes);
  }
  // Upload patched dev_bases table on `st` (same kernel stream, strictly ordered after staged copies).
  write_paged_ptr_table(found->dev_bases, patched_bases.data(), int(patched_bases.size()), st);
  found->last_bases = std::move(patched_bases);
}

namespace {

// Upload a new expert-group base pointer table into el.dev_bases on `stream` via a 1-block compute kernel (constant-
// memory parameters), avoiding any H2D Copy Engine DMA on compute_stream that would serialize compute behind
// concurrent weight pulls or tail decode preload copies.
void upload_expert_bases_async(ExpertLayer& el, const std::vector<const uint8_t*>& bases, cudaStream_t stream) {
  const int n_groups = int(el.groups.size());
  if (n_groups <= 0 || !el.dev_bases) return;
  write_paged_ptr_table(el.dev_bases, bases.data(), n_groups, stream);
}

void apply_expert_bases(flyx_bmodel* m, ExpertLayer& el, const std::vector<const uint8_t*>& bases,
                        cudaStream_t stream) {
  const int n_groups = int(el.groups.size());
  for (int blk : el.moe_blocks) {
    auto& moe = std::get<MoeBlock>(m->blocks[size_t(blk)]);
    for (int gi = 0; gi < n_groups && gi < int(moe.paged_groups.size()); ++gi) {
      const auto& ge = el.groups[size_t(gi)];
      auto& pg = moe.paged_groups[size_t(gi)];
      uint8_t* base = const_cast<uint8_t*>(bases[size_t(gi)]);
      bind_paged_group_mats(pg, ge.layout, base, ge.count);
    }
    bind_paged_layer_mats(moe, el.n_experts);
  }
  upload_expert_bases_async(el, bases, stream);
  el.last_bases = bases;
}

uint8_t* resolve_step_weight_base(const PagedRuntime& rt, const ObjectTable& tbl, int tid, size_t packed_bytes,
                                  bool host_gpu_accessible) {
  const auto& rec = tbl.get(tid);
  if (rec.is_arena_bound()) {
    return tbl.current_device_ptr(tid, 0, packed_bytes);
  }
  if (is_object_resident(rt, tid) || rec.mapped_bytes > 0) {
    return tbl.current_device_base_ptr(tid);
  }
  return host_gpu_accessible ? rec.host_ptr() : rec.fixed_device_ptr();
}

void rebind_dense_obj(DenseObject& obj, const PagedRuntime& rt, const ObjectTable& tbl, bool from_test) {
  const auto& rec = tbl.get(obj.tid);
  const bool gpu_acc = from_test ? obj.test_gpu_accessible : rec.is_host_gpu_accessible();
  uint8_t* target = resolve_step_weight_base(rt, tbl, obj.tid, obj.packed_bytes, gpu_acc);
  if (target != obj.last_bound_base) {
    for (const auto& fix : obj.fixups) fix.set(target + fix.offset);
    obj.last_bound_base = target;
  }
}

// A moved kept embedding (PagedWeightsState::embed_kept) read outside the embed step -- by a tied head at the head step,
// by a drafter at its context or round -- through the pointers its object's fixups set: rebound for the step as the
// embed step binds it, and refused unless the GPU can read it there (resident or mapped on the device, bound in the
// step's streaming arena, or in GPU-readable pinned host memory).  Anything else would leave those pointers on the
// object's unmapped fixed VA (or pageable host memory) while the step's kernels read them.
void bind_embed_for_reader(PagedWeightsState& wst, const PagedRuntime& rt, const ObjectTable& tbl,
                           const char* reader) {
  if (wst.embed_obj_idx < 0) return;
  DenseObject& obj = wst.dense_objs[size_t(wst.embed_obj_idx)];
  rebind_dense_obj(obj, rt, tbl, wst.from_test);
  const auto& rec = tbl.get(obj.tid);
  const bool gpu_acc = wst.from_test ? obj.test_gpu_accessible : rec.is_host_gpu_accessible();
  const bool readable = rec.is_arena_bound() || is_object_resident(rt, obj.tid) ||
                        rec.mapped_bytes >= obj.packed_bytes || (gpu_acc && rec.host_ptr() != nullptr);
  if (!readable) {
    throw std::logic_error("paged weights: " + std::string(reader) + " reads the kept embedding '" + rec.name +
                           "' at a step where the plan neither holds it on the device nor in GPU-readable pinned "
                           "host memory");
  }
}

}  // namespace

void rebind_step_weight_pointers(flyx_bmodel* m, int step_kind, int physical_layer, cudaStream_t st) {
  if (!has_paged_weights(m) || !m->paged) return;
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();
  PagedWeightsState& wst = *m->paged_weights;

  if (step_kind == FLYX_RES_STEP_EMBED) {
    if (wst.embed_obj_idx >= 0) rebind_dense_obj(wst.dense_objs[size_t(wst.embed_obj_idx)], rt, tbl, wst.from_test);
    return;
  }
  if (step_kind == FLYX_RES_STEP_HEAD) {
    if (wst.head_obj_idx >= 0) rebind_dense_obj(wst.dense_objs[size_t(wst.head_obj_idx)], rt, tbl, wst.from_test);
    if (wst.embed_kept && wst.embed_tied_heads > 0) bind_embed_for_reader(wst, rt, tbl, "a head tied to it");
    return;
  }
  if (step_kind == FLYX_RES_STEP_DRAFTER_CONTEXT || step_kind == FLYX_RES_STEP_DRAFTER_ROUND) {
    for (int idx : wst.drafter_obj_idx) rebind_dense_obj(wst.dense_objs[size_t(idx)], rt, tbl, wst.from_test);
    const bool context = step_kind == FLYX_RES_STEP_DRAFTER_CONTEXT;
    if (wst.embed_kept && (context ? wst.embed_drafters.context : wst.embed_drafters.rounds))
      bind_embed_for_reader(wst, rt, tbl, context ? "a drafter's context" : "a drafter's round");
    return;
  }
  if (step_kind != FLYX_RES_STEP_LAYER || physical_layer < 0) return;

  if (auto dit = wst.phys_to_dense.find(physical_layer); dit != wst.phys_to_dense.end()) {
    rebind_dense_obj(wst.dense_objs[dit->second], rt, tbl, wst.from_test);
  }
  if (auto eit = wst.phys_to_expert.find(physical_layer); eit != wst.phys_to_expert.end()) {
    ExpertLayer& el = wst.expert_layers[eit->second];
    const int n_groups = int(el.groups.size());
    std::vector<const uint8_t*> cur_bases(size_t(n_groups), nullptr);
    for (int gi = 0; gi < n_groups; ++gi) {
      const auto& ge = el.groups[size_t(gi)];
      cur_bases[size_t(gi)] =
          resolve_step_weight_base(rt, tbl, ge.tid, ge.packed_bytes, ge.gpu_accessible);
    }
    if (cur_bases != el.last_bases) {
      if (!st) {
        throw std::invalid_argument(
            "paged rebind_step_weight_pointers: null compute stream for expert dev_bases upload");
      }
      apply_expert_bases(m, el, cur_bases, st);
    }
  }
}

void restore_fixed_weight_pointers(flyx_bmodel* m, cudaStream_t st) {
  if (!has_paged_weights(m)) return;
  PagedWeightsState& wst = *m->paged_weights;
  for (auto& obj : wst.dense_objs) {
    if (obj.baseline_base && obj.last_bound_base != obj.baseline_base) {
      for (const auto& fix : obj.fixups) fix.set(obj.baseline_base + fix.offset);
      obj.last_bound_base = obj.baseline_base;
    }
  }
  for (auto& el : wst.expert_layers) {
    if (!el.baseline_bases.empty() && el.last_bases != el.baseline_bases) {
      apply_expert_bases(m, el, el.baseline_bases, st ? st : wst.copy_stream);
    }
  }
}

void install_paged_weight_bindings_for_test(flyx_bmodel* m,
                                            const std::vector<PagedDenseTestBinding>& dense_descs,
                                            const std::vector<PagedExpertLayerTestBinding>& expert_descs) {
  if (!m || !m->paged) throw std::invalid_argument("install_paged_weight_bindings_for_test: null model or paged");
  const PagedRuntime& rt = *m->paged;
  const ObjectTable& tbl = rt.objects();
  m->paged_weights.reset(new PagedWeightsState());
  PagedWeightsState& st = *m->paged_weights;
  st.from_test = true;
  CK(cudaGetDevice(&st.device));
  CK(create_stream_flags(&st.copy_stream, cudaStreamNonBlocking));

  for (const auto& d : dense_descs) {
    DenseObject obj;
    obj.tid = d.tid;
    obj.kind = static_cast<ObjectClass>(d.kind);
    obj.layer_index = d.layer_index;
    obj.packed_bytes = d.packed_bytes;
    obj.test_gpu_accessible = d.gpu_accessible;
    if (d.target_ptr) {
      uint8_t** slot = d.target_ptr;
      obj.fixups.push_back({d.fixup_offset, [slot](uint8_t* p) { *slot = p; }});
    }
    const auto& rec = tbl.get(d.tid);
    const bool resident = is_object_resident(rt, d.tid);
    obj.currently_resident = resident;
    obj.baseline_base = rec.fixed_device_ptr();
    obj.last_bound_base = obj.baseline_base;
    for (const auto& fix : obj.fixups) fix.set(obj.baseline_base + fix.offset);
    const size_t idx = st.dense_objs.size();
    if (obj.kind == ObjectClass::embed_weights) st.embed_obj_idx = int(idx);
    else if (obj.kind == ObjectClass::head_weights) st.head_obj_idx = int(idx);
    else if (obj.kind == ObjectClass::drafter_weights) st.drafter_obj_idx.push_back(int(idx));
    else if (obj.kind == ObjectClass::dense_weights && obj.layer_index >= 0) st.phys_to_dense[obj.layer_index] = idx;
    st.dense_objs.push_back(std::move(obj));
  }

  for (const auto& ed : expert_descs) {
    ExpertLayer el;
    el.physical_layer = ed.physical_layer;
    if (ed.moe_block_index >= 0) el.moe_blocks.push_back(ed.moe_block_index);
    const int n_groups = int(ed.group_tids.size());
    el.groups.resize(size_t(n_groups));
    int total_e = 0;
    for (int gi = 0; gi < n_groups; ++gi) {
      auto& ge = el.groups[size_t(gi)];
      ge.tid = ed.group_tids[size_t(gi)];
      ge.part = gi;
      ge.gpu_accessible = ed.gpu_accessible;
      ge.first_expert = ed.group_first_expert[size_t(gi)];
      ge.count = ed.group_counts[size_t(gi)];
      ge.packed_bytes = ed.group_packed_bytes[size_t(gi)];
      ge.slab_bytes = ge.packed_bytes;
      ge.layout.gu_template.q = reinterpret_cast<uint8_t*>(1);  // legacy template binds its q plane
      ge.layout.dn_template.q = reinterpret_cast<uint8_t*>(1);
      ge.layout.gu_data_off = 0;
      ge.layout.dn_data_off = ge.packed_bytes / 2;
      if (ed.separate_up) {
        ge.layout.separate = true;
        ge.layout.up_template.q = reinterpret_cast<uint8_t*>(1);
        ge.layout.up_data_off = ge.packed_bytes / 4;
      }
      total_e += ge.count;
    }
    el.n_experts = total_e;
    el.group_experts = n_groups > 0 ? el.groups[0].count : 0;

    CK(cudaMalloc(reinterpret_cast<void**>(&el.dev_bases), size_t(n_groups) * sizeof(const uint8_t*)));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&el.host_bases_ring),
                     size_t(ExpertLayer::kDevBasesSlots) * size_t(n_groups) * sizeof(const uint8_t*),
                     cudaHostAllocDefault));
    for (int s = 0; s < ExpertLayer::kDevBasesSlots; ++s) {
      CK(cudaEventCreateWithFlags(&el.base_slot_done[s], cudaEventDisableTiming));
      el.base_slot_pending[s] = 0;
    }
    el.baseline_bases.resize(size_t(n_groups), nullptr);
    for (int gi = 0; gi < n_groups; ++gi) {
      el.baseline_bases[size_t(gi)] = tbl.get(el.groups[size_t(gi)].tid).fixed_device_ptr();
    }
    if (ed.moe_block_index >= 0) {
      auto& moe = std::get<MoeBlock>(m->blocks[size_t(ed.moe_block_index)]);
      moe.paged_group_bases_dev = el.dev_bases;
      moe.paged_groups.resize(size_t(n_groups));
      for (int gi = 0; gi < n_groups; ++gi) {
        moe.paged_groups[size_t(gi)].first_expert = el.groups[size_t(gi)].first_expert;
        moe.paged_groups[size_t(gi)].count = el.groups[size_t(gi)].count;
      }
    }
    apply_expert_bases(m, el, el.baseline_bases, st.copy_stream);
    CK(cudaStreamSynchronize(st.copy_stream));
    st.phys_to_expert[el.physical_layer] = st.expert_layers.size();
    st.expert_layers.push_back(std::move(el));
  }
  st.migrated = true;
  m->pinned_weight_bytes.store(tbl.weight_pinned_host_bytes(), std::memory_order_relaxed);
}

bool paged_layer_profile_weights(const flyx_bmodel* m, int block_index, std::pair<int, int>* out) {
  if (!m || !out) return false;
  if (m->paged_weights) {
    const PagedWeightsState& st = *m->paged_weights;
    for (const auto& el : st.expert_layers) {
      if (std::find(el.moe_blocks.begin(), el.moe_blocks.end(), block_index) == el.moe_blocks.end()) continue;
      const auto it = st.profile.weights_by_phys.find(el.physical_layer);
      if (it == st.profile.weights_by_phys.end()) return false;
      *out = it->second;
      return true;
    }
  }
  // A skeleton load before its planes are paged (the planner's seed, read at the load's resource manifest): the key
  // bind_skeleton gave the block's physical layer, which the binding keeps (weights_by_phys above).
  if (const SkeletonData* sk = m->skeleton.get()) {
    for (size_t p = 0; p < sk->phys_wls.size(); ++p)
      for (int wl : sk->phys_wls[p])
        for (int bi : sk->weight_layers[size_t(wl)].blocks) {
          if (bi != block_index) continue;
          const auto it = sk->expert_weight_keys.find(int(p));
          if (it == sk->expert_weight_keys.end()) return false;
          *out = it->second;
          return true;
        }
  }
  return false;
}

namespace {

// Every expert layer's decode half (route_histogram[E, 2E): the rounds' routes, layers.cpp's ps.round half; the
// prompt passes' half is never read) into out, by expert_layers index, with the counter each was read from: queued
// on `stream` behind its work into the recorder's own pinned buffer (the gather's hist cache is left alone), one fence.
bool read_decode_halves(PagedWeightsState& st, cudaStream_t stream, std::vector<std::vector<uint32_t>>* out,
                        std::vector<const uint32_t*>* hists) {
  PagedProfileRecorder& rec = st.profile;
  size_t total = 0;
  for (const auto& el : st.expert_layers)
    if (el.route_histogram && el.n_experts > 0) total += size_t(el.n_experts);
  if (total > rec.pinned_cap) {
    if (rec.pinned) (void)cudaFreeHost(rec.pinned);
    rec.pinned = nullptr;
    rec.pinned_cap = 0;
    if (cudaMallocHost(&rec.pinned, total * sizeof(uint32_t)) != cudaSuccess) return false;
    rec.pinned_cap = total;
  }
  size_t at = 0;
  for (const auto& el : st.expert_layers) {
    if (!el.route_histogram || el.n_experts <= 0) continue;
    const size_t n = size_t(el.n_experts);
    if (cudaMemcpyAsync(rec.pinned + at, el.route_histogram + n, n * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess)
      return false;
    at += n;
  }
  if (at && cudaStreamSynchronize(stream) != cudaSuccess) return false;
  out->assign(st.expert_layers.size(), {});
  hists->assign(st.expert_layers.size(), nullptr);
  at = 0;
  for (size_t li = 0; li < st.expert_layers.size(); ++li) {
    const auto& el = st.expert_layers[li];
    if (!el.route_histogram || el.n_experts <= 0) continue;
    const size_t n = size_t(el.n_experts);
    (*out)[li].assign(rec.pinned + at, rec.pinned + at + n);
    (*hists)[li] = el.route_histogram;
    at += n;
  }
  return true;
}

}  // namespace

// The window opens when the first request after the migration begins and closes when the last open one ends: what
// ran between windows (load calibration, probes, timing rounds) and every prompt pass stay out, a mid-decode replan
// crosses no boundary, overlapping requests are recorded once, and a request open across the migration is not
// recorded at all.  The counters are cumulative (never cleared after the migration), so the window is their
// difference; ExpertAddressSpace's merge (save_profile) writes it into the same v2 file the legacy placement keeps.
void profile_request_boundary(flyx_bmodel* m, const void* seq, cudaStream_t stream, bool begin) noexcept {
  ExpertAddressSpace* profile = m ? m->expert_profile() : nullptr;
  if (!seq || !has_paged_weights(m) || !profile) return;
  ExpertAddressSpace& mapped_exp = *profile;  // a skeleton load's has no mapped layers
  if (!mapped_exp.profile_recording()) return;
  PagedWeightsState& st = *m->paged_weights;
  PagedProfileRecorder& rec = st.profile;
  uint64_t routes = 0, unmigrated = 0;
  size_t layers = 0;
  try {
    std::lock_guard lock(rec.mu);
    if (rec.failed) return;
    {
      // A sequence freed with its request open (an isolated failure's: no end follows) leaves the window.
      std::lock_guard seqs(m->active_seqs_mu);
      std::erase_if(rec.open, [&](const void* p) {
        return std::find(m->active_seqs.begin(), m->active_seqs.end(), p) == m->active_seqs.end();
      });
    }
    const bool was_open = std::find(rec.open.begin(), rec.open.end(), seq) != rec.open.end();
    if (begin) {
      if (was_open) return;
      if (rec.open.empty()) {
        if (!read_decode_halves(st, stream, &rec.base, &rec.base_hist))
          throw std::runtime_error("reading the decode routes at a request's start failed");
        (void)mapped_exp.record_unmigrated_profile(/*baseline_only=*/true);
      }
      rec.open.push_back(seq);
      return;
    }
    if (!was_open) return;  // began before the migration: not this recorder's
    std::erase(rec.open, seq);
    if (!rec.open.empty()) return;
    // Every round the requests queued has landed, fenced as the request boundary fenced before the migration: the
    // session's stream alone, the device where other sessions live (their speculative work may still be queued).
    size_t live = 0;
    {
      std::lock_guard seqs(m->active_seqs_mu);
      live = m->active_seqs.size();
    }
    if ((live > 1 ? cudaDeviceSynchronize() : cudaStreamSynchronize(stream)) != cudaSuccess)
      throw std::runtime_error("fencing the requests' rounds failed");
    std::vector<std::vector<uint32_t>> cur;
    std::vector<const uint32_t*> hists;
    if (!read_decode_halves(st, stream, &cur, &hists))
      throw std::runtime_error("reading the decode routes at the last request's end failed");
    std::set<std::pair<int, int>> recorded;  // a key once, should two layers ever share one
    for (size_t li = 0; li < cur.size(); ++li) {
      if (!hists[li] || li >= rec.base.size() || rec.base_hist[li] != hists[li] ||
          rec.base[li].size() != cur[li].size())
        continue;  // a counter rebound since the window opened: it starts over below
      const auto key = rec.weights_by_phys.find(st.expert_layers[li].physical_layer);
      if (key == rec.weights_by_phys.end() || !recorded.insert(key->second).second) continue;
      std::vector<uint64_t> delta(cur[li].size());
      const uint64_t window = decode_window_routes(rec.base[li], cur[li], &delta);
      if (window && mapped_exp.add_profile_routes(key->second, delta)) {
        routes += window;
        ++layers;
      }
    }
    rec.base = std::move(cur);
    rec.base_hist = std::move(hists);
    unmigrated = mapped_exp.record_unmigrated_profile(/*baseline_only=*/false);
  } catch (const std::exception& e) {
    (void)cudaGetLastError();  // this recorder's own error, never left for a round's check
    std::lock_guard lock(rec.mu);
    rec.failed = true;
    if (m->verbose) std::fprintf(stderr, "flyx-cuda: expert profile recording stopped: %s\n", e.what());
    return;
  } catch (...) {
    (void)cudaGetLastError();
    std::lock_guard lock(rec.mu);
    rec.failed = true;
    return;
  }
  if (!routes && !unmigrated) return;  // nothing decoded (a prompt-only request): the file is not touched
  bool merged = false;
  try {
    merged = mapped_exp.flush_profile();  // outside the recorder's lock: the file's lock may wait on another engine
  } catch (...) {
  }
  if (m->verbose)
    std::fprintf(stderr, "flyx-cuda: expert profile recorded %llu decode routes in %zu layers (%llu in mapped layers), %s\n",
                 static_cast<unsigned long long>(routes + unmigrated), layers,
                 static_cast<unsigned long long>(unmigrated),
                 merged ? "merged" : "kept for the next request's end (the file was busy or not written)");
}

}  // namespace flyx::cuda::paged
