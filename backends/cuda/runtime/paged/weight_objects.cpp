// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a load packs: the manifest's weight objects, the blocks each holds and where its bytes go.
#include "backends/cuda/runtime/paged/deferred_expert_pack.h"
#include "backends/cuda/runtime/paged/weight_load.h"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>

namespace flyx::cuda::paged {

namespace {

DenseItem dense_item(const flyx_bmodel* m, int tid, ObjectClass kind, int layer_index, std::span<const int> blocks) {
  const SkeletonData& sk = *m->skeleton;
  const PagedRuntime& rt = *m->paged;
  const auto& rec = m->paged->objects().get(tid);
  DenseItem it;
  it.tid = tid;
  it.kind = kind;
  it.layer_index = layer_index;
  for (int bi : blocks) {
    if (bi >= 0 && bi < sk.desc.n_blocks && sk.block_is_paged[size_t(bi)]) it.blocks.push_back(bi);
  }
  it.slab_bytes = rec.logical_bytes;
  it.in_pool = it.slab_bytes > 0 && rt.is_first_pack_candidate(tid);
  it.dual_copy = it.in_pool && !rec.release_host_on_move;
  const bool on_device = rt.is_session_resident_object(tid) || (it.in_pool && rec.release_host_on_move);
  it.into = on_device ? PackInto::device : rec.is_host_pageable() ? PackInto::pageable : PackInto::pinned;
  return it;
}

// The layer's expert distribution, scaled to a sum of 1 where it has any weight.
std::vector<double> normalized(std::vector<double> scores) {
  double sum = 0.0;
  for (double v : scores) sum += std::max(0.0, v);
  if (sum > 0.0) {
    for (double& v : scores) v = std::max(0.0, v) / sum;
  }
  return scores;
}

// The experts each of the layer's groups holds.  Refuses groups that differ or do not cover the layer.
int group_experts(const ObjectTable& tbl, const std::vector<int>& tids, int layer, int n_experts) {
  int covered = 0;
  const int each = int(tbl.get(tids.front()).expert_count);
  for (int tid : tids) {
    const auto& rec = tbl.get(tid);
    const int count = int(rec.expert_count);
    if (count <= 0) throw std::logic_error("paged bind_weights: non-positive expert_count in " + rec.name);
    if (count != each)
      throw std::logic_error("paged bind_weights: " + rec.name + " holds " + std::to_string(count) +
                             " experts, its layer's first group " + std::to_string(each));
    covered += count;
  }
  if (covered != n_experts) {
    throw std::logic_error("paged bind_weights: layer " + std::to_string(layer) + " expert_group objects cover " +
                           std::to_string(covered) + " of " + std::to_string(n_experts) + " experts");
  }
  return each;
}

ExpertItem expert_item(const flyx_bmodel* m, int p, const std::vector<int>& tids,
                       const std::shared_ptr<const PagedExpertLayer>& described) {
  const SkeletonData& sk = *m->skeleton;
  ExpertItem it;
  it.described = described;
  it.tids = tids;
  ExpertLayer& el = it.layer;
  el.physical_layer = p;
  if (p == sk.drafter_expert_layer) {
    el.moe_blocks.push_back(sk.drafter_expert_block);  // the MTP's MoE: in no weight layer
  } else {
    el.weight_layers = sk.phys_wls[size_t(p)];
    for (int bi : layer_blocks(m, sk, p)) {
      if (sk.desc.blocks[bi].kind == FLYX_BLOCK_MOE) el.moe_blocks.push_back(bi);
    }
  }
  if (el.moe_blocks.empty())
    throw std::logic_error("paged bind_weights: no MoeBlock for skeleton layer " + std::to_string(p));
  const flyx_moe_block& moe = sk.desc.blocks[el.moe_blocks.front()].moe;
  el.n_experts = moe.n_experts;
  el.top_k = moe.top_k;
  el.biased = described->biased;
  if (const auto prior = sk.expert_priors.find(p);
      prior != sk.expert_priors.end() && int(prior->second.size()) == moe.n_experts) {
    el.prior_scores = normalized(prior->second);
  }
  check_deferred_layer_packs(*described, "layer " + std::to_string(p));
  el.groups.resize(tids.size());
  el.group_experts = group_experts(m->paged->objects(), tids, p, el.n_experts);
  el.layout = paged_group_layout(*described, el.group_experts);
  return it;
}

}  // namespace

std::vector<int> layer_blocks(const flyx_bmodel* m, const SkeletonData& sk, int p) {
  std::vector<int> blocks;
  for (int wl : sk.phys_wls[size_t(p)])
    for (int bi : m->weight_layers[size_t(wl)].blocks) blocks.push_back(bi);
  return blocks;
}

bool has_split_codebooks(const flyx_model_desc& sd, int bi) {
  if (bi < 0 || bi >= sd.n_blocks || sd.blocks[bi].kind != FLYX_BLOCK_DFLASH2) return false;
  const auto& df = sd.blocks[bi].dflash2;
  return df.sel_rank > 0 && (df.sel_pred >= 0 || df.sel_succ >= 0);
}

WeightObjects find_weight_objects(const ObjectTable& tbl) {
  WeightObjects found;
  for (int tid = 0; tid < int(tbl.size()); ++tid) {
    const auto& rec = tbl.get(tid);
    if (!rec.active) continue;
    const bool of_layer = rec.owner_kind == 1;
    if (rec.kind == ObjectClass::embed_weights) {
      found.embed = tid;
    } else if (rec.kind == ObjectClass::head_weights) {
      found.head = tid;
    } else if (rec.kind == ObjectClass::drafter_weights) {
      if (!found.drafter.emplace(rec.part, tid).second)
        throw std::logic_error("paged bind_weights: two drafter_weights objects are part " + std::to_string(rec.part));
    } else if (rec.kind == ObjectClass::dense_weights && of_layer) {
      found.dense[rec.owner_index] = tid;
    } else if (rec.kind == ObjectClass::expert_group && of_layer) {
      found.experts[rec.owner_index].push_back(tid);
    }
  }
  for (auto& [p, tids] : found.experts) {
    std::sort(tids.begin(), tids.end(), [&](int a, int b) {
      const auto& ra = tbl.get(a);
      const auto& rb = tbl.get(b);
      if (ra.expert_first != rb.expert_first) return ra.expert_first < rb.expert_first;
      return ra.part < rb.part;
    });
  }
  return found;
}

// The embedding first: tied heads and drafters bind to its slab.
std::vector<DenseItem> list_dense_items(const flyx_bmodel* m, const WeightObjects& found) {
  const SkeletonData& sk = *m->skeleton;
  std::vector<DenseItem> items;
  const auto take = [&](DenseItem it) {
    if (!it.blocks.empty()) items.push_back(std::move(it));
  };
  const auto take_table = [&](int tid, ObjectClass kind, int weight_layer) {
    if (tid < 0 || weight_layer < 0) return;
    DenseItem it = dense_item(m, tid, kind, -1, m->weight_layers[size_t(weight_layer)].blocks);
    it.weight_layers = {weight_layer};
    take(std::move(it));
  };
  take_table(found.embed, ObjectClass::embed_weights, sk.embed_wl);
  for (const auto& [p, tid] : found.dense) {
    if (p < 0 || size_t(p) >= sk.phys_wls.size())
      throw std::out_of_range("paged bind_weights: dense_weights layer " + std::to_string(p) + " out of range");
    DenseItem it = dense_item(m, tid, ObjectClass::dense_weights, p, layer_blocks(m, sk, p));
    it.weight_layers = sk.phys_wls[size_t(p)];
    take(std::move(it));
  }
  take_table(found.head, ObjectClass::head_weights, sk.head_wl);
  if (found.drafter.empty()) return items;
  const std::vector<DrafterPartSpec> parts = drafter_part_blocks(m);
  if (found.drafter.size() != parts.size() || found.drafter.begin()->first != 0 ||
      found.drafter.rbegin()->first != int(parts.size()) - 1) {
    throw std::logic_error("paged bind_weights: manifest drafter_weights parts disagree with drafter_part_blocks");
  }
  for (const auto& [part, tid] : found.drafter) {
    DenseItem it = dense_item(m, tid, ObjectClass::drafter_weights, -1, parts[size_t(part)].blocks);
    it.dflash2_codebooks = parts[size_t(part)].dflash2_codebooks;
    take(std::move(it));
  }
  return items;
}

std::vector<ExpertItem> list_expert_items(const flyx_bmodel* m, const WeightObjects& found,
                                          PagedProfileRecorder* profile) {
  const SkeletonData& sk = *m->skeleton;
  std::vector<ExpertItem> items;
  for (const auto& [p, tids] : found.experts) {
    const auto described = sk.expert_layers.find(p);
    if (described == sk.expert_layers.end() || !described->second) continue;
    if (p < 0 || (size_t(p) >= sk.phys_wls.size() && p != sk.drafter_expert_layer))
      throw std::out_of_range("paged bind_weights: expert_group layer " + std::to_string(p) + " out of range");
    items.push_back(expert_item(m, p, tids, described->second));
    if (const auto keys = sk.expert_weight_keys.find(p); keys != sk.expert_weight_keys.end())
      profile->weights_by_phys[p] = keys->second;
  }
  return items;
}

}  // namespace flyx::cuda::paged
