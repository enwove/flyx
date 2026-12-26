// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/paged_weights_state.h"

#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/vmm.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace flyx::cuda::paged {

namespace {

uint64_t remaining_pinned_budget(const flyx_bmodel* m) {
  uint64_t room = query_pinned_budget(m->opt);
  if (m->opt.pinned_host_mb >= 0) {
    const uint64_t used = m->pinned_bytes.load(std::memory_order_relaxed);
    room = room > used ? (room - used) : 0;
  }
  return room;
}

}  // namespace

bool is_weight_class(ObjectClass c) {
  return (kWeightClassesMask & object_class_bit(c)) != 0;
}

size_t available_pinned_room(flyx_bmodel* m, const PagedRuntime& rt) {
  if (!m) return 0;
  const size_t pool_free = rt.host_pool().free_bytes();
  const uint64_t room = remaining_pinned_budget(m);
  return pool_free > std::numeric_limits<size_t>::max() - size_t(room)
             ? std::numeric_limits<size_t>::max()
             : (pool_free + size_t(room));
}

void check_pinned_room(flyx_bmodel* m, const PagedRuntime& rt, size_t need_bytes) {
  if (!m || need_bytes == 0) return;
  const size_t pool_free = rt.host_pool().free_bytes();
  const size_t extra = need_bytes > pool_free ? (need_bytes - pool_free) : 0;
  if (extra == 0) return;
  const uint64_t room = remaining_pinned_budget(m);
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

bool PinnedU32Buf::ensure(size_t count) noexcept {
  if (count <= cap) return true;
  reset();
  if (cuda_alloc_pinned(&data, count * sizeof(uint32_t)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  cap = count;
  return true;
}

std::unordered_map<int, WeightHostRef> build_weight_host_map(const PagedWeightsState& st, const ObjectTable& tbl) {
  std::unordered_map<int, WeightHostRef> out;
  out.reserve(st.dense_objs.size() + st.expert_layers.size() * 16);
  for (const auto& d : st.dense_objs) {
    const auto& rec = tbl.get(d.tid);
    if (const uint8_t* ptr = dense_host_ptr(rec, st.from_test)) {
      out[d.tid] = {ptr, dense_gpu_accessible(d, rec, st.from_test)};
    }
  }
  for (const auto& el : st.expert_layers) {
    for (const auto& ge : el.groups) {
      const auto& rec = tbl.get(ge.tid);
      const uint8_t* ptr = ge.host_ptr ? ge.host_ptr : dense_host_ptr(rec, st.from_test);
      if (ptr) out[ge.tid] = {ptr, ge.gpu_accessible};
    }
  }
  return out;
}

void wait_evictions_before_copy(PagedRuntime& rt, cudaStream_t stream, int tid, size_t pool_offset, size_t bytes,
                                bool host_gpu_accessible) {
  if (pool_offset != ObjectRecord::kNoPoolOffset) {
    rt.wait_evict_fences_for_range(stream, pool_offset, pool_offset + bytes);
  }
  if (rt.has_pending_eviction_for_object(tid)) {
    rt.wait_evict_for_object(tid, stream, /*host_cpu_read=*/!host_gpu_accessible);
  }
}

bool upload_layer_dev_hosts(TransferLanes& lanes, ExpertLayer& el) {
  if (!el.dev_hosts) return false;
  std::vector<const uint8_t*> host_ptrs(el.groups.size(), nullptr);
  for (size_t gi = 0; gi < el.groups.size(); ++gi) host_ptrs[gi] = el.groups[gi].host_ptr;
  upload_h2d_vec(lanes, el.dev_hosts, host_ptrs);
  el.last_hosts = std::move(host_ptrs);
  return true;
}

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

bool is_object_resident(const PagedRuntime& rt, int tid) {
  return rt.is_resident_object(tid);
}

void copy_on_stream(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
  CK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
}

void copy_resident_bytes(uint8_t* dev_dst, const uint8_t* host_src, size_t bytes, bool host_gpu_accessible,
                         HostTransferEngine& xfer, cudaStream_t stream) {
  if (bytes == 0) return;
  if (!dev_dst || !host_src) {
    throw std::logic_error("paged copy_resident_bytes: null device or host pointer");
  }
  if (host_gpu_accessible) {
    copy_on_stream(dev_dst, host_src, bytes, cudaMemcpyHostToDevice, stream);
    return;
  }
  xfer.copy_pageable_h2d(dev_dst, host_src, bytes, stream, /*parallel=*/true);
}

void copy_resident_object(PagedRuntime& rt, int tid, const uint8_t* host_src, size_t bytes, bool host_gpu_accessible,
                          cudaStream_t stream) {
  if (bytes == 0) return;
  uint8_t* const dev_dst = host_gpu_accessible ? rt.resident_load_target(tid, host_src, bytes)
                                               : const_cast<uint8_t*>(rt.resident_device_ptr(tid));
  if (!dev_dst) {
    throw std::logic_error("paged copy_resident_object: null resident device pointer for tid " + std::to_string(tid));
  }
  copy_resident_bytes(dev_dst, host_src, bytes, host_gpu_accessible, rt.transfer_engine(), stream);
}

// The MTP layer whose weights are drafter_weights parts (models/drafters/drafter_tree.h, mtp_weight_parts_refusal):
// every valid MTP block (HC or non-HC, dense MLP or MoE, shared or own embed/head).  The CUDA bind unpacks the same
// blocks (loader/bind.cpp, mtp_part_blocks_of), and the prefill traversal opens its context as a drafter context step.
int mtp_part_block(const flyx_bmodel* m) {
  const int at = m ? m->drafters.block_of(DrafterKind::kMtp) : -1;
  if (at < 0 || size_t(at) >= m->blocks.size()) return -1;
  const auto* t = std::get_if<MtpBlock>(&m->blocks[size_t(at)]);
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
  return at;
}

// The blocks of each drafter_weights part, in the models' binding order (models/drafters/drafter_tree.h,
// drafter_weight_parts): every drafter family (MTP, KV-shared MTP, EAGLE-4, DFlash2, DSpine, DSpark) in block
// order, each one's own header/context part first, then its layer parts, and (for DFlash2 with selector codebooks)
// its decode-only sparse selector codebook part.  Part k of the manifest is entry k.
std::vector<DrafterPartSpec> drafter_part_blocks(const flyx_bmodel* m) {
  int target_embed = -1, target_head = -1;
  for (int j = 0; j < int(m->blocks.size()); ++j) {
    if (target_embed < 0 && std::holds_alternative<EmbedBlock>(m->blocks[size_t(j)])) target_embed = j;
    if (target_head < 0 && std::holds_alternative<HeadBlock>(m->blocks[size_t(j)])) target_head = j;
  }
  std::vector<int> heads;
  m->drafters.for_each_active([&](const DrafterTraits& t, int at) {
    if (t.kind == DrafterKind::kMtp) at = mtp_part_block(m);  // an MTP layer whose weights are parts, else none
    if (at >= 0) heads.push_back(at);
  });
  std::sort(heads.begin(), heads.end());
  std::vector<DrafterPartSpec> out;
  for (int h : heads) {
    if (const auto* t = std::get_if<MtpBlock>(&m->blocks[size_t(h)])) {
      const bool own_embed = (t->embed >= 0 && t->embed != target_embed);
      const bool own_head = (t->head >= 0 && t->head != target_head);
      std::vector<int> context{h, t->attn};
      std::vector<int> layer{t->mlp};
      // the MLP beside an MoE's experts (MoeBlock::mlp), which the MoE runs on the same rows in the draft step
      if (const auto* e = std::get_if<MoeBlock>(&m->blocks[size_t(t->mlp)]);
          e && e->mlp >= 0 && size_t(e->mlp) < m->blocks.size() &&
          std::holds_alternative<MlpBlock>(m->blocks[size_t(e->mlp)]))
        layer.push_back(e->mlp);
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
      out.push_back({std::move(context), false});
      out.push_back({std::move(layer), false});
      continue;
    }
    if (const auto* g = std::get_if<KvSharedMtpBlock>(&m->blocks[size_t(h)])) {
      std::vector<int> hdr{h};
      if (g->head >= 0 && g->head != g->target_head) hdr.push_back(g->head);
      std::sort(hdr.begin(), hdr.end());
      out.push_back({std::move(hdr), false});
      for (int j = 0; j < g->layers; ++j) out.push_back({{g->first_layer + 2 * j, g->first_layer + 2 * j + 1}, false});
      continue;
    }
    if (std::holds_alternative<Eagle4Block>(m->blocks[size_t(h)])) {
      out.push_back({{h}, false});
      continue;
    }
    out.push_back({{h}, false});
    if (const auto* ds = std::get_if<DSparkBlock>(&m->blocks[size_t(h)])) {
      for (int j = 0; j < ds->layers(); ++j) out.push_back({{ds->first_layer + j}, false});
    } else if (const auto* df = std::get_if<DFlashBlock>(&m->blocks[size_t(h)])) {
      for (int j = 0; j < df->layers(); ++j) out.push_back({{df->first_layer + j}, false});
      if (!df->dspine && df->sel_rank > 0 && (df->sel_pred != nullptr || df->sel_succ != nullptr)) {
        out.push_back({{h}, true});
      }
    }
  }
  return out;
}

// Which drafter_weights part carries paged 1-bit SignHead draft copies (prefer a dense decode-only part so prefill
// evicts the 1-bit head with the decode-only drafter layers, and never bundle dense SignHead tables into a sparse
// host_read selector-codebook part; fallback to part 0 when all non-codebook parts are context-read, e.g. DSpark).
int paged_sign_head_drafter_part(const flyx_bmodel* m, const std::vector<DrafterPartSpec>& part_blocks) {
  if (!m || part_blocks.empty() || m->opt.draft_weights == interfaces::DraftWeightsMode::kExact) return -1;
  for (size_t k = 0; k < part_blocks.size(); ++k) {
    if (part_blocks[k].dflash2_codebooks) continue;
    bool has_context_header = false;
    bool has_decode_only = false;
    for (int bi : part_blocks[k].blocks) {
      if (bi < 0 || size_t(bi) >= m->blocks.size()) continue;
      const Block& blk = m->blocks[size_t(bi)];
      if (std::holds_alternative<MtpBlock>(blk) || std::holds_alternative<DFlashBlock>(blk) ||
          std::holds_alternative<DSparkBlock>(blk) || std::holds_alternative<Eagle4Block>(blk)) {
        has_context_header = true;
      }
      if (std::holds_alternative<DFlashLayer>(blk) || std::holds_alternative<KvSharedMtpBlock>(blk) ||
          std::holds_alternative<MlpBlock>(blk) || std::holds_alternative<MoeBlock>(blk)) {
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
  if (const int at = m->drafters.block_of(DrafterKind::kKvSharedMtp); at >= 0) {
    const auto& g = std::get<KvSharedMtpBlock>(m->blocks[size_t(at)]);
    if (!g.n_centroids) add_head(g.head);
  }
  if (const int at = m->drafters.dflash_block(); at >= 0) {
    const auto& df = std::get<DFlashBlock>(m->blocks[size_t(at)]);
    add_head(df.head);
  }
  if (const int at = m->drafters.block_of(DrafterKind::kDSpark); at >= 0) {
    const auto& ds = std::get<DSparkBlock>(m->blocks[size_t(at)]);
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
  size_t cursor = base_cursor;
  for (int hid : plan.head_ids) {
    const auto& h = std::get<HeadBlock>(m->blocks[size_t(hid)]);
    const auto [b_bytes, s_bytes] = sign_head_plane_bytes(h.vocab, h.hidden);
    cursor = align_up_256(cursor) + b_bytes;
    cursor = align_up_256(cursor) + s_bytes;
  }
  if (const int at = m->drafters.block_of(DrafterKind::kDSpark); plan.dspark_markov && at >= 0) {
    const auto& ds = std::get<DSparkBlock>(m->blocks[size_t(at)]);
    const auto& h = std::get<HeadBlock>(m->blocks[size_t(ds.head)]);
    const auto [b_bytes, s_bytes] = sign_head_plane_bytes(h.vocab, ds.markov_rank);
    cursor = align_up_256(cursor) + b_bytes;
    cursor = align_up_256(cursor) + s_bytes;
  }
  return cursor;
}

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
              if constexpr (std::is_same_v<B, MtpBlock> || std::is_same_v<B, Eagle4Block>) out.context = true;
            }
          }
        },
        blk);
  }
  return out;
}

bool drafter_context_reads_head(const flyx_bmodel* m) {
  int target_head = -1;
  for (size_t j = 0; j < m->blocks.size() && target_head < 0; ++j)
    if (std::holds_alternative<HeadBlock>(m->blocks[j])) target_head = int(j);
  if (target_head < 0) return false;
  for (const Block& blk : m->blocks) {
    if (const auto* g = std::get_if<KvSharedMtpBlock>(&blk); g && g->target_head == target_head) return true;
    if (const auto* t = std::get_if<MtpBlock>(&blk); t && !t->has_hc && t->head == target_head) return true;
  }
  return false;
}

int paged_mtp_part_block(const flyx_bmodel* m) { return mtp_part_block(m); }

void PagedWeightsDeleter::operator()(PagedWeightsState* p) const noexcept { delete p; }

// Holds exactly `bytes` of pageable expert stage (none: 0).  The caller holds residency_mu exclusive (a publish) or,
// for a round's growth, its sequence's stream is synchronized: cudaFree waits for any kernel still reading the old one.
// The old buffer goes first, so a refused allocation leaves none (a round then grows it again or fails as before).
void hold_pageable_stage(flyx_bmodel* m, PagedWeightsState& st, size_t bytes) {
  if (st.pageable_decode_buf_bytes == bytes && (bytes == 0 || st.pageable_decode_buf)) return;
  st.pageable_decode_vmm.release();
  if (st.pageable_decode_raw) {
    CK(cudaFree(st.pageable_decode_raw));
    st.pageable_decode_raw = nullptr;
  }
  st.pageable_decode_buf = nullptr;
  st.pageable_decode_buf_bytes = 0;
  m->pageable_stage_bytes.store(0, std::memory_order_relaxed);
  if (bytes == 0) return;
  if (m->paged && vmm_supported()) {
    st.pageable_decode_vmm.allocate(&m->paged->device_pool(), bytes);
    st.pageable_decode_buf = st.pageable_decode_vmm.bytes_ptr();
    st.pageable_decode_buf_bytes = bytes;
    // Accounted inside m->paged_dev_bytes via PagePool; keep pageable_stage_bytes at 0 to avoid double-counting.
  } else {
    st.pageable_decode_raw = device_malloc(bytes);
    st.pageable_decode_buf = static_cast<uint8_t*>(st.pageable_decode_raw);
    st.pageable_decode_buf_bytes = bytes;
    m->pageable_stage_bytes.store(bytes, std::memory_order_relaxed);
  }
}

}  // namespace flyx::cuda::paged
