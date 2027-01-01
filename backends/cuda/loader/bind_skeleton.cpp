// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A model bound before its paged weights have a place: its description kept, the layers and experts its paged objects
// hold, every block as its binder makes it, and the weights no paged object holds.
#include "backends/cuda/loader/block_binders.h"
#include "backends/cuda/loader/ple_budget.h"
#include "backends/cuda/loader/weight_layout.h"
#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/commit_room.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/bind_weights.h"
#include "backends/cuda/runtime/paged/weight_load.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <thread>

namespace flyx::cuda {

namespace {

// The page reads a PLE store off the device keeps in flight (PackedRows::Options::io_depth): ple_io_depth=N at most N,
// for measurement; else, through read_batch, 0 (the default pool, a batch waking as many of its readers as its pages
// are worth); else every page one decode round's rows can miss read at once.
size_t ple_io_depth(const flyx_ple_block& ple, size_t stride, bool has_read_batch, const BackendOptions& opt) {
  if (opt.ple_io_depth > 0) return size_t(opt.ple_io_depth);
  if (has_read_batch) return 0;
  const size_t pages_per_row = (stride + backends::PackedRows::kPageSize - 1) / backends::PackedRows::kPageSize + 1;
  return size_t(FLYX_MAX_ROWS) * size_t((ple.ngram - 1) * ple.heads_per_order) * pages_per_row;
}

// The reader options of a PLE store read from its file.  Its readers each hold their pages of host memory
// (PackedRows::storage_bytes), which the load and its estimate both count (PackedRows::pool_pages_for).
backends::PackedRows::Options ple_io_options(const flyx_ple_block& ple, size_t stride, bool has_read_batch,
                                             const BackendOptions& opt) {
  backends::PackedRows::Options io;
  io.io_depth = ple_io_depth(ple, stride, has_read_batch, opt);
  if (has_read_batch && opt.ple_io_depth <= 0) {
    // Parallel PrefetchVirtualMemory + mapped page copies scale to ~8 readers on NVMe; a decode round's few pages wake
    // one per kWakePages of them.
    io.io_threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 4, 8);
  }
  if (io.io_depth > 0) io.io_threads = std::min(io.io_threads, io.io_depth);
  return io;
}

// This machine's decode expert profile for a skeleton load's paged expert layers (flyx_bmodel::expert_profile):
// described as a mapped load describes its layers (bind_mapped_moe: the same views, keys and order, so the same file
// where it maps them all), read for the planner's seed (expert_prior_scores) and merged at the paged runtime's request
// boundaries (paged::profile_request_boundary).  Without it the planner places a skeleton load's experts by the model's
// prior alone, and no request adds to the file.
void describe_skeleton_profile(flyx_bmodel* m, const flyx_model_desc& d, const SkeletonData& sk) {
  if (sk.expert_layers.empty()) return;
  m->skeleton_profile = std::make_unique<DecodeExpertProfile>();
  DecodeExpertProfile& profile = *m->skeleton_profile;
  auto t = [&](int w) { return w >= 0 && w < d.n_weights ? d.weights[w].t : nullptr; };
  // The target's layers alone: the drafter's own routed layer (an MTP's experts, SkeletonData::drafter_expert_layer)
  // is not the model's, so a load with or without its drafter, and a mapped load, name the same file; that layer's
  // seed is the model's prior.
  for (size_t p = 0; p < sk.phys_wls.size(); ++p) {
    if (!sk.expert_layers.count(int(p))) continue;
    const flyx_moe_block* moe = nullptr;
    for (int wl : sk.phys_wls[p]) {
      for (int bi : m->weight_layers[size_t(wl)].blocks)
        if (!moe && sk.blocks[size_t(bi)].kind == FLYX_BLOCK_MOE) moe = &sk.blocks[size_t(bi)].moe;
    }
    if (!moe) continue;
    const flyx_moe_block& b = *moe;
    const int gate = b.gate_up < 0 ? b.gate : b.gate_up;
    const std::array views{t(b.router), b.router_bias >= 0 ? t(b.router_bias) : nullptr, t(gate), t(b.down)};
    profile.describe_layer(m->opt.expert_profile, m->verbose != 0, m->opt.profile, gate, b.down,
                           size_t(b.n_experts), views, b.gate_up < 0 ? t(b.up) : nullptr, b.expert_prior);
  }
  profile.load_profile();
}

// Every block of `sk.desc` as its binder makes it, into m->blocks, before any weight has a place: the binders run into
// a sink that only counts, so each weight has the kind, the rows and the inputs it will have, at an address nothing may
// read.  supported(), settle_rows() and the sessions' and passes' sizing go by these blocks.
void bind_unplaced(flyx_bmodel* m, const SkeletonData& sk) {
  const flyx_model_desc& d = sk.desc;
  std::unordered_map<int, std::shared_ptr<const PagedExpertLayer>> paged_experts;  // by MoE block
  for (const auto& [p, layer] : sk.expert_layers) {
    if (p == sk.drafter_expert_layer) paged_experts[sk.drafter_expert_block] = layer;
    else
      for (int bi : paged::layer_blocks(m, sk, p)) paged_experts[bi] = layer;
  }
  SlabSink sink{};
  sink.measure_only = true;
  const SlabSinkGuard guard(m, &sink);
  WeightLoader L(m, d);
  for (int i = 0; i < d.n_blocks; ++i) {
    const int kind = d.blocks[i].kind;
    if (kind == FLYX_BLOCK_VISION_STEM || kind == FLYX_BLOCK_VIT_ATTN || kind == FLYX_BLOCK_VIT_MLP ||
        kind == FLYX_BLOCK_VISION_MERGE)
      continue;  // binding them reads the file: bind_skeleton does, once
    const auto experts = paged_experts.find(i);
    Block& block = m->blocks[size_t(i)];
    block = bind_single_block(L, d, i, sk.sm, sk.dq, sk.hc_dq,
                              experts == paged_experts.end() ? nullptr : experts->second, nullptr, -1, nullptr);
    if (const DrafterTraits* drafter = drafter_of(block)) m->drafters.set(drafter->kind, i);
    if (const auto* hc = std::get_if<HcBlock>(&block))
      m->hc_static |= hc->phase == FLYX_HC_READ || hc->phase == FLYX_HC_WRITE;
  }
}

// The skeleton's own copy of `d` (its views, weights, blocks and states), which outlives the caller's.
void copy_description(SkeletonData& sk, const flyx_model_desc& d) {
  const auto copy_view = [&](const flyx_tensor_view* v) -> const flyx_tensor_view* {
    if (!v) return nullptr;
    auto& [view, name] = sk.views.emplace_back(*v, v->name ? std::string(v->name) : std::string());
    if (v->name) view.name = name.c_str();
    return &view;
  };
  sk.weights.assign(d.weights, d.weights + std::max(0, d.n_weights));
  for (flyx_weight& w : sk.weights) {
    w.t = copy_view(w.t);
    w.scale = copy_view(w.scale);
    w.scale2 = copy_view(w.scale2);
  }
  sk.blocks.assign(d.blocks, d.blocks + d.n_blocks);
  sk.states.assign(d.states, d.states + d.n_states);
  sk.desc = d;
  sk.desc.weights = sk.weights.data();
  sk.desc.blocks = sk.blocks.data();
  sk.desc.states = sk.states.data();
}

// What tells a layer's weights from the other layers': its MoE block's experts, else the first weight of its first
// block that has one, after that block's kind.  Empty: nothing tells them.
std::vector<int> layer_weights_key(const flyx_model_desc& d, const std::vector<int>& blocks) {
  for (int bi : blocks)
    if (const flyx_block& b = d.blocks[bi]; b.kind == FLYX_BLOCK_MOE)
      return {b.kind, b.moe.gate_up >= 0 ? b.moe.gate_up : b.moe.gate, b.moe.down};
  for (int bi : blocks) {
    const flyx_block& b = d.blocks[bi];
    int first = -1;
    if (b.kind == FLYX_BLOCK_ATTN) first = b.attn.q;
    else if (b.kind == FLYX_BLOCK_GDN) first = b.gdn.qkv >= 0 ? b.gdn.qkv : b.gdn.q;
    else if (b.kind == FLYX_BLOCK_REL_ATTN) first = b.rel_attn.q;
    else if (b.kind == FLYX_BLOCK_MLP)
      first = b.mlp.gate >= 0 ? b.mlp.gate : b.mlp.act == FLYX_MOE_RELU2 ? b.mlp.up : -1;  // ungated: its up
    if (first >= 0) return {b.kind, first};
  }
  return {};
}

// The table's, the head's and the dense layers' weight layers; the dense ones that run the same weights (a looped
// model's visits) as one physical layer.
void find_weight_layers(flyx_bmodel* m, SkeletonData& sk) {
  m->weight_layers = weight_layers(sk.desc, m->drafter_blocks);
  std::map<std::vector<int>, size_t> known;  // a physical layer by its weights
  for (size_t i = 0; i < m->weight_layers.size(); ++i) {
    const WeightLayer& layer = m->weight_layers[i];
    if (layer.kind == WeightLayerKind::embed) sk.embed_wl = int(i);
    if (layer.kind == WeightLayerKind::head) sk.head_wl = int(i);
    if (layer.kind != WeightLayerKind::dense_layer) continue;
    if (const std::vector<int> key = layer_weights_key(sk.desc, layer.blocks); !key.empty()) {
      const auto [at, fresh] = known.emplace(key, sk.phys_wls.size());
      if (!fresh) {
        sk.phys_wls[at->second].push_back(int(i));
        continue;
      }
    }
    sk.phys_wls.push_back({int(i)});
  }
}

// A MoE block's routed experts as expert layer `p` where they pack (sk.expert_layers[p] and its keys); false where
// they cannot be paged: expert_into packs every format but E8M0 exponent planes.  Gate and up stored apart
// (gpt-oss's) are stacked expert by expert as they are read (expert_into's parts), and a layer's expert biases stay
// with its MoE block in model memory, in expert order, read by the routed expert (moe_layer's paged groups).
bool page_experts(const flyx_bmodel* m, SkeletonData& sk, int p, const flyx_moe_block& moe) {
  try {
    auto layer = std::make_shared<PagedExpertLayer>(
        paged_expert_layer(sk.desc.weights, sk.desc.n_weights, moe, m->opt.packed_blocks));
    layer->group(1);  // the geometry's refusals: what a group cannot hold
    layer->group(moe.n_experts);
    if (layer->gate_up.shape.e8 || layer->down.shape.e8 || (layer->separate && layer->up.shape.e8)) return false;
    sk.expert_layers[p] = std::move(layer);
    sk.expert_weight_keys[p] = {moe.gate_up >= 0 ? moe.gate_up : moe.gate, moe.down};
    if (moe.expert_prior && moe.n_experts > 0)
      sk.expert_priors[p].assign(moe.expert_prior, moe.expert_prior + moe.n_experts);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

// The target's blocks whose weights the paged objects hold (sk.block_is_paged): the table's, the head's and every
// layer's, but for a MoE block whose experts do not pack (MXFP4 experts with MXFP8 inputs), bound fixed on the GPU.
void page_target(flyx_bmodel* m, SkeletonData& sk) {
  const flyx_model_desc& d = sk.desc;
  for (int wl : {sk.embed_wl, sk.head_wl})
    if (wl >= 0)
      for (int bi : m->weight_layers[size_t(wl)].blocks) sk.block_is_paged[size_t(bi)] = 1;
  for (size_t p = 0; p < sk.phys_wls.size(); ++p) {
    std::optional<bool> packs;  // its MoE block's experts, asked once
    for (int wl : sk.phys_wls[p])
      for (int bi : m->weight_layers[size_t(wl)].blocks) {
        const bool moe = d.blocks[bi].kind == FLYX_BLOCK_MOE;
        if (moe && !packs) packs = page_experts(m, sk, int(p), d.blocks[bi].moe);
        sk.block_is_paged[size_t(bi)] = !moe || *packs;
      }
  }
}

// Every block of every drafter in the model, their layers, children and own tables and heads among them, is of the
// paged drafter_weights: none falls back to fixed VRAM.
void page_drafters(flyx_bmodel* m, SkeletonData& sk) {
  const flyx_model_desc& d = sk.desc;
  // An MTP's routed experts that the manifest groups (the model's choice, flyx_mtp_block::expert_layer): the expert
  // layer past the target's, packed as a target layer's.  The MTP's layer part leaves their bytes out, so they have no
  // other home.  (No draft-only requantization reaches them: the model sets expert_layer only on MXFP4 experts, as few
  // bits as its types.)
  if (const int mb = mtp_routed_moe_block(d); mb >= 0) {
    if (!page_experts(m, sk, int(sk.phys_wls.size()), d.blocks[mb].moe))
      throw std::logic_error("bind_skeleton: the MTP's routed experts (block " + std::to_string(mb) +
                             ") are an expert layer of the manifest but do not pack in expert groups");
    sk.drafter_expert_layer = int(sk.phys_wls.size());
    sk.drafter_expert_block = mb;
  }
  const std::vector<char> mtp_parts = mtp_part_blocks_of(d);
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (mtp_parts[size_t(i)] || is_block_drafter_kind(b.kind)) sk.block_is_paged[size_t(i)] = 1;
    if (b.kind != FLYX_BLOCK_KV_SHARED_MTP) continue;
    const auto& g = b.kv_shared_mtp;
    sk.block_is_paged[size_t(i)] = 1;
    for (int j = 0; j < 2 * g.layers; ++j) sk.block_is_paged[size_t(g.first_layer + j)] = 1;
    if (g.head >= 0 && g.head < d.n_blocks && g.head != g.target_head) sk.block_is_paged[size_t(g.head)] = 1;
  }
  for (int i = 0; i < d.n_blocks; ++i)
    if (m->of_drafter(size_t(i)) && !sk.block_is_paged[size_t(i)])
      throw std::logic_error("bind_skeleton: drafter block " + std::to_string(i) + " (kind " +
                             std::to_string(d.blocks[i].kind) +
                             ") is not covered by paged drafter_weights (all drafters must be objectified)");
}

// The precision the drafters' linears hold: of the first drafter the model holds of KV-shared MTP, EAGLE-4, DFlash2 or
// DSpine, DSpark, MTP (a model drafts with one of them beside an MTP layer).
void note_draft_weights(flyx_bmodel* m) {
  const ModelDrafters& dr = m->drafters;
  const int block = dr.has(DrafterKind::kKvSharedMtp) ? dr.block_of(DrafterKind::kKvSharedMtp)
                    : dr.has(DrafterKind::kEagle4)    ? dr.block_of(DrafterKind::kEagle4)
                    : dr.dflash_block() >= 0          ? dr.dflash_block()
                    : dr.has(DrafterKind::kDSpark)    ? dr.block_of(DrafterKind::kDSpark)
                                                      : dr.block_of(DrafterKind::kMtp);
  if (block >= 0) m->active_draft_weights = held_precision(drafter_lins(m, block));
}

// Room in one allocation for the LoRA adapters of every block, which the binders carve theirs from; null without any.
std::shared_ptr<AdapterCarve> carve_adapters(WeightLoader& L, flyx_bmodel* m, const flyx_model_desc& d) {
  auto carve = std::make_shared<AdapterCarve>();
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    const BlockLinears x = linears(b);
    if (!any_lora(x.lora, x.n)) continue;
    const bool packed = interfaces::adapter_sizing::block_is_packed(d, x.lora, x.n);
    if (b.kind == FLYX_BLOCK_MOE) {
      expect(!packed, "packed LoRA adapters are not supported on sparse MoE expert blocks");
      for (const auto& p : moe_adapters(b.moe)) carve->size(p);
      continue;
    }
    const AdapterOrder order = b.kind == FLYX_BLOCK_ATTN  ? attn_adapter_order(b.attn)
                               : b.kind == FLYX_BLOCK_GDN ? gdn_adapter_order(b.gdn)
                                                          : AdapterOrder{};
    if (!packed) {
      for (const auto& p : block_adapters(L, x, order)) carve->size(p);
      continue;
    }
    const PackedBlockPieces pp = block_adapters_packed(L, x, order);
    for (const PackedCarvePiece* p : {&pp.a_in4, &pp.a_in8, &pp.a_out4, &pp.a_out8}) carve->size_packed(L, *p);
    for (int j = 0; j < x.n; ++j) {
      carve->size_packed(L, pp.b4[j]);
      carve->size_packed(L, pp.b8[j]);
    }
  }
  if (!carve->bytes()) return nullptr;
  carve->give(m->alloc<uint8_t>(carve->bytes()));
  return carve;
}

// An n-gram table's bytes in page-locked host memory, at the address the kernels read its rows in place; null where
// what the process may still pin or commit does not hold them.
const uint8_t* pin_table(flyx_bmodel* m, const flyx_tensor_view& t) {
  if (t.nbytes > ple_pinned_room(query_pinned_budget(m->opt), 0, 0) || !ensure_commit_headroom(size_t(t.nbytes)))
    return nullptr;
  void* host = nullptr;
  if (cuda_alloc_pinned(&host, t.nbytes, cudaHostAllocMapped) != cudaSuccess) {
    cudaGetLastError();
    return nullptr;
  }
  m->host_allocs.push_back(host);
  void* mapped = nullptr;
  CK(cudaHostGetDevicePointer(&mapped, host, 0));
  std::memcpy(host, t.data, t.nbytes);
  m->host_bytes += t.nbytes;
  m->pinned_bytes += t.nbytes;
  return static_cast<const uint8_t*>(mapped);
}

// The table where the open placed it (m->ple_placement): on the GPU, in page-locked host memory, or behind a store of
// rows, copied to pageable memory or read from the file.
void place_table(WeightLoader& L, flyx_bmodel* m, const flyx_ple_block& pb, const flyx_tensor_view& t,
                        PleBlock& p) {
  p.table = nullptr;
  p.store.reset();
  if (m->ple_placement == FLYX_PLE_GPU) {
    auto* data = m->alloc<uint8_t>(t.nbytes);
    L.upload_staged(data, t.data, t.nbytes);
    p.table = data;
    return;
  }
  int placement = m->ple_placement;
  if (placement == FLYX_PLE_HOST) p.table = pin_table(m, t);
  if (!p.table) {
    if ((placement == FLYX_PLE_HOST || placement == FLYX_PLE_AUTO) && m->ple_unpinned_file)
      placement = interfaces::host_ple_placement(t.nbytes, t.read_at != nullptr, UINT64_MAX, m->ple_hot_bytes, 0);
    const backends::PackedRows::Options io = ple_io_options(pb, p.stride, t.read_batch != nullptr, m->opt);
    p.store = std::make_shared<backends::PackedRows>(t, placement, m->ple_hot_bytes, 0, io);
    m->ple_stores.push_back(p.store);
    m->host_bytes += p.store->storage_bytes();
  }
  if (!m->verbose) return;
  const char* where = p.table                          ? "pinned host memory, its rows read in place"
                      : !p.store->is_disk_backed()     ? "a pageable copy in host memory"
                      : p.store->cache_capacity_rows() ? "its file, rows read on demand through a row cache"
                                                       : "its file, rows read on demand";
  std::fprintf(stderr, "flyx-cuda: n-gram table %.2f GB in %s (%.2f GB of host memory)\n", double(t.nbytes) / 1e9,
               where, double(p.table ? t.nbytes : p.store->storage_bytes()) / 1e9);
}

// An n-gram embedding's block: its table, and the constants its rows are hashed with, on the GPU.
void bind_ple(WeightLoader& L, flyx_bmodel* m, const flyx_ple_block& pb, const StateMap& sm, PleBlock& p) {
  p.dims = pb;
  p.state = state_of(sm.sconv, pb.state, "PLE");
  const flyx_tensor_view& t = *L.t(pb.table);
  p.dtype = t.dtype;
  p.scale = t.dtype == FLYX_DT_F8E4M3 ? float(L.scale_of(pb.table)) : 1.f;
  p.stride = size_t(t.nbytes / std::max<int64_t>(1, t.shape[0]));
  const auto upload = [&](const uint64_t* src, int count) {
    auto* dst = m->alloc<uint64_t>(size_t(count));
    L.upload_staged(dst, src, size_t(count) * sizeof(uint64_t));
    return dst;
  };
  p.host_multipliers.assign(pb.multipliers, pb.multipliers + pb.ngram);
  p.host_offsets.assign(pb.offsets, pb.offsets + p.heads());
  p.host_moduli.assign(pb.moduli, pb.moduli + p.heads());
  p.dims.multipliers = upload(pb.multipliers, pb.ngram);
  p.dims.moduli = upload(pb.moduli, p.heads());
  p.dims.offsets = upload(pb.offsets, p.heads());
  place_table(L, m, pb, t, p);
}

// The [hidden] vectors no block binds that FLYX_NODE_RES_MIX reads (Inkling-2's output_res_query).
void bind_mix_vectors(WeightLoader& L, flyx_bmodel* m, const flyx_model_desc& d) {
  const std::vector<char> owned = block_owned_weights(d);
  for (int w = 0; w < d.n_weights; ++w) {
    const flyx_tensor_view* v = d.weights[w].t;
    if (v && v->ndim == 1 && v->shape[0] == d.hidden && WeightLoader::numbers(v) && !L.asked(w) && !owned[size_t(w)])
      m->vec_weights[w] = L.vec(w);
  }
}

// The weights and stores no paged object holds, bound at once so that the free VRAM is exact before a layout is
// solved: the adapters, the n-gram tables, then the vision encoder's blocks, per-layer inputs and MoE blocks whose
// experts do not pack.
void bind_fixed(flyx_bmodel* m, SkeletonData& sk) {
  const flyx_model_desc& d = sk.desc;
  WeightLoader L(m, d);
  struct PackingGuard {
    flyx_bmodel* m;
    ~PackingGuard() { m->packing = false; }
  } packing_guard{m};
  m->packing = true;
  sk.adapter_carve = carve_adapters(L, m, d);
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_PLE)
      bind_ple(L, m, d.blocks[i].ple, sk.sm, std::get<PleBlock>(m->blocks[size_t(i)]));
  for (int i = 0; i < d.n_blocks; ++i) {
    if (sk.block_is_paged[size_t(i)]) continue;
    m->blocks[size_t(i)] = bind_single_block(L, d, i, sk.sm, sk.dq, sk.hc_dq, nullptr, nullptr, -1, nullptr);
    L.trim_read();
  }
  bind_mix_vectors(L, m, d);
  m->vision_disk.flush_clean();
  m->packing = false;
  L.finish();
}

}  // namespace

void SkeletonDataDeleter::operator()(SkeletonData* p) const noexcept { delete p; }

std::vector<char> block_owned_weights(const flyx_model_desc& sd) {
  std::vector<char> owned(size_t(std::max(0, sd.n_weights)), 0);
  auto mark_w = [&](int w) {
    if (w >= 0 && w < sd.n_weights) owned[size_t(w)] = 1;
  };
  for (int i = 0; i < sd.n_blocks; ++i) {
    const flyx_block& b = sd.blocks[i];
    switch (b.kind) {
      case FLYX_BLOCK_EMBED: mark_w(b.embed.table); mark_w(b.embed.norm.w); break;
      case FLYX_BLOCK_HEAD: mark_w(b.head.w); mark_w(b.head.norm.w); break;
      case FLYX_BLOCK_PLE:
        mark_w(b.ple.table); mark_w(b.ple.key); mark_w(b.ple.value);
        mark_w(b.ple.norm_key.w); mark_w(b.ple.norm_query.w); mark_w(b.ple.norm_conv.w); mark_w(b.ple.conv_w);
        break;
      case FLYX_BLOCK_HC:
        mark_w(b.hc.norm.w); mark_w(b.hc.down); mark_w(b.hc.inject); mark_w(b.hc.up);
        if (b.hc.phase == FLYX_HC_READ || b.hc.phase == FLYX_HC_WRITE) {  // bound with their layer's body
          mark_w(b.hc.weights); mark_w(b.hc.retain);
          if (b.hc.has_side) { mark_w(b.hc.side_weights); mark_w(b.hc.side_norm.w); }
        }
        break;
      case FLYX_BLOCK_ATTN:
        mark_w(b.attn.norm.w); mark_w(b.attn.q_norm.w); mark_w(b.attn.k_norm.w); mark_w(b.attn.post_norm.w);
        mark_w(b.attn.q_b); mark_w(b.attn.k_b); mark_w(b.attn.v_b); mark_w(b.attn.o_b); mark_w(b.attn.sinks);
        if (b.attn.has_indexer) { mark_w(b.attn.index_q_norm.w); mark_w(b.attn.index_k_norm.w); }
        if (b.attn.has_indexer && b.attn.index_mode == FLYX_INDEX_DSA) {
          mark_w(b.attn.index_q_in.w); mark_w(b.attn.index_q_in.b);
          mark_w(b.attn.index_k_out.w); mark_w(b.attn.index_k_out.b);
        }
        break;
      case FLYX_BLOCK_GDN:
        mark_w(b.gdn.norm.w); mark_w(b.gdn.out_norm.w); mark_w(b.gdn.conv_w);
        mark_w(b.gdn.A_log); mark_w(b.gdn.dt_bias);
        if (b.gdn.rule == FLYX_GDN_RULE_SSM) { mark_w(b.gdn.conv_b); mark_w(b.gdn.D); }
        break;
      case FLYX_BLOCK_MLP:
        mark_w(b.mlp.norm.w); mark_w(b.mlp.post_norm.w); mark_w(b.mlp.out_scale);
        if (b.mlp.has_per_layer) mark_w(b.mlp.per_layer_norm.w);
        break;
      case FLYX_BLOCK_REL_ATTN:
        mark_w(b.rel_attn.q_norm_in.w); mark_w(b.rel_attn.k_norm_in.w); mark_w(b.rel_attn.v_norm_in.w);
        mark_w(b.rel_attn.rel_bias); mark_w(b.rel_attn.q_clip_w); mark_w(b.rel_attn.rel_clip_w);
        mark_w(b.rel_attn.k_conv); mark_w(b.rel_attn.v_conv); mark_w(b.rel_attn.post_conv);
        mark_w(b.rel_attn.res_query); mark_w(b.rel_attn.loop_msg_query);
        break;
      case FLYX_BLOCK_MOE:
        mark_w(b.moe.norm.w); mark_w(b.moe.post_norm.w); mark_w(b.moe.out_norm.w);
        mark_w(b.moe.router_bias); mark_w(b.moe.router_logit_b); mark_w(b.moe.shared_router);
        mark_w(b.moe.post_conv); mark_w(b.moe.res_query); mark_w(b.moe.out_scale);
        mark_w(b.moe.router_norm.w); mark_w(b.moe.router_in); mark_w(b.moe.expert_scale);
        if (b.moe.latent > 0) mark_w(b.moe.latent_norm.w);
        break;
      case FLYX_BLOCK_MTP:
        mark_w(b.mtp.norm_emb.w); mark_w(b.mtp.norm_hidden.w); mark_w(b.mtp.norm.w);
        if (b.mtp.has_side) mark_w(b.mtp.side_norm.w);
        break;
      case FLYX_BLOCK_DFLASH2:
        mark_w(b.dflash2.hidden_norm.w); mark_w(b.dflash2.norm.w);
        break;
      case FLYX_BLOCK_DFLASH2_LAYER:
        mark_w(b.dflash2_layer.norm.w); mark_w(b.dflash2_layer.post_norm.w);
        mark_w(b.dflash2_layer.q_norm.w); mark_w(b.dflash2_layer.k_norm.w);
        mark_w(b.dflash2_layer.attn_conv_base); mark_w(b.dflash2_layer.mlp_conv_base);
        break;
      case FLYX_BLOCK_DSPARK:
        mark_w(b.dspark.tok_norm.w); mark_w(b.dspark.norm.w); mark_w(b.dspark.markov_ctx_norm.w);
        mark_w(b.dspark.mask_embd); mark_w(b.dspark.markov_ctx_mix);
        mark_w(b.dspark.markov_w2_b); mark_w(b.dspark.joint_proj_b);
        break;
      case FLYX_BLOCK_DSPARK_LAYER:
        mark_w(b.dspark_layer.norm.w); mark_w(b.dspark_layer.post_norm.w);
        mark_w(b.dspark_layer.q_norm.w); mark_w(b.dspark_layer.k_norm.w);
        mark_w(b.dspark_layer.k_ctx_norm.w); mark_w(b.dspark_layer.ctx_norm.w);
        mark_w(b.dspark_layer.ctx_mix);
        break;
      case FLYX_BLOCK_DSPINE:
        mark_w(b.dspine.hidden_norm.w); mark_w(b.dspine.norm.w); mark_w(b.dspine.gate_bias);
        break;
      case FLYX_BLOCK_DSPINE_LAYER:
        mark_w(b.dspine_layer.norm.w); mark_w(b.dspine_layer.post_norm.w);
        mark_w(b.dspine_layer.q_norm.w); mark_w(b.dspine_layer.k_norm.w);
        break;
      case FLYX_BLOCK_EAGLE4:
        for (int t = 0; t < b.eagle4.n_taps && t < FLYX_EAGLE4_MAX_TAPS; ++t) mark_w(b.eagle4.fc_norm[t].w);
        mark_w(b.eagle4.in_norm.w); mark_w(b.eagle4.hidden_norm.w);
        mark_w(b.eagle4.post_norm.w); mark_w(b.eagle4.norm.w);
        break;
      case FLYX_BLOCK_KV_SHARED_MTP:
        mark_w(b.kv_shared_mtp.token_order);
        break;
      default: break;
    }
  }
  return owned;
}

void bind_skeleton(flyx_bmodel* m, const flyx_model_desc& d) {
  m->hidden = d.hidden;
  m->vocab = d.vocab;
  m->blocks.resize(size_t(d.n_blocks));
  m->capture = backends::CaptureRules(d);
  m->skeleton.reset(new SkeletonData());
  SkeletonData& sk = *m->skeleton;
  copy_description(sk, d);
  const flyx_model_desc& sd = sk.desc;
  sk.sm = bind_states(m, sd);
  m->drafter_blocks = drafter_blocks(sd);
  const StackForm tq = target_quant(sd, m->drafter_blocks, m->opt.packed_blocks);
  sk.dq = resolve_draft_quant(sd, m->opt.draft_weights, tq);
  sk.hc_dq = resolve_hc_quant(m->opt, tq);

  find_weight_layers(m, sk);
  sk.block_is_paged.assign(size_t(sd.n_blocks), 0);
  page_target(m, sk);
  page_drafters(m, sk);
  bind_unplaced(m, sk);
  // Initialize GGML block lookup tables before any graph capture if needed.
  if (m->opt.packed_blocks || m->opt.kernels.moe_nvfp4_rounds == kNvfp4RoundsQ8) blocks_init();
  // Assign disjoint per-row tap offsets (pack_dense.cpp assigns them again after it binds the paged drafters).
  assign_feature_taps(m->blocks, m->hidden);
  note_draft_weights(m);
  bind_fixed(m, sk);

  if (std::any_of(sk.blocks.begin(), sk.blocks.end(), [](const flyx_block& b) { return b.kind == FLYX_BLOCK_MOE; })) {
    m->cpu_execution = std::make_unique<CpuExecution>();
    paged::size_cpu_mailbox(m);
    describe_skeleton_profile(m, d, sk);
  }
  m->layer_major_model_refusal = layer_major_refusal(sd);
}

}  // namespace flyx::cuda
