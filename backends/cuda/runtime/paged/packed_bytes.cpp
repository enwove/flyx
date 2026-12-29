// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The bytes the backend's packed layouts take of each weight object (bind_weights.h: probe_packed_weight_bytes).
#include "backends/cuda/runtime/paged/weight_load.h"

#include <optional>
#include <span>
#include <variant>

namespace flyx::cuda::paged {

namespace {

// What an object takes: at least so much (a group of quantized experts), or exactly so much (any other; 0: nothing
// known).
void raise_bytes(flyx_res_object& fo, uint64_t packed) {
  if (packed > fo.bytes) fo.bytes = packed;
  if (fo.bytes > fo.max_bytes) fo.max_bytes = fo.bytes;
}
void set_exact_bytes(flyx_res_object& fo, uint64_t packed) {
  if (packed == 0) return;
  fo.bytes = packed;
  fo.max_bytes = packed;
}
// Experts laid as rows of bf16 may come from wider values (F32): their group takes its packed bytes, not the file's.
void set_group_bytes(flyx_res_object& fo, const PagedGroupLayout& lo, uint64_t packed) {
  if (lo.gu_planes.w || lo.up_planes.w || lo.dn_planes.w) set_exact_bytes(fo, packed);
  else raise_bytes(fo, packed);
}

bool of_layer(const flyx_res_object& fo) { return fo.owner_kind == 1; }

// The object as the load packed it; null where none is.
const DenseObject* loaded_object(const flyx_bmodel* m, const flyx_res_object& fo) {
  const PagedWeightsState& st = *m->paged_weights;
  const auto at = [&](int index) { return index >= 0 ? &st.dense_objs[size_t(index)] : nullptr; };
  switch (static_cast<ObjectClass>(fo.kind)) {
    case ObjectClass::embed_weights:
      return at(st.embed_obj_idx);
    case ObjectClass::head_weights:
      return at(st.head_obj_idx);
    case ObjectClass::dense_weights: {
      const auto it = of_layer(fo) ? st.phys_to_dense.find(fo.owner_index) : st.phys_to_dense.end();
      return it == st.phys_to_dense.end() ? nullptr : &st.dense_objs[it->second];
    }
    case ObjectClass::drafter_weights:
      for (int index : st.drafter_obj_idx) {
        const DenseObject& obj = st.dense_objs[size_t(index)];
        if (m->paged->objects().get(obj.tid).part == fo.part) return &obj;
      }
      return nullptr;
    default:
      return nullptr;
  }
}

const ExpertGroupEntry* loaded_group(const flyx_bmodel* m, const flyx_res_object& fo) {
  const PagedWeightsState& st = *m->paged_weights;
  const auto it = st.phys_to_expert.find(fo.owner_index);
  if (it == st.phys_to_expert.end()) return nullptr;
  for (const ExpertGroupEntry& g : st.expert_layers[it->second].groups) {
    if (g.first_expert == int(fo.expert_first) && g.count == int(fo.expert_count)) return &g;
  }
  return nullptr;
}

void probe_loaded(const flyx_bmodel* m, std::vector<flyx_res_object>& objects) {
  for (flyx_res_object& fo : objects) {
    if (static_cast<ObjectClass>(fo.kind) == ObjectClass::expert_group) {
      const ExpertGroupEntry* const g = of_layer(fo) ? loaded_group(m, fo) : nullptr;
      if (g) set_group_bytes(fo, g->layout, g->packed_bytes);
    } else if (const DenseObject* const obj = loaded_object(m, fo)) {
      // Report slab_bytes (falling back to packed_bytes for synthetic fixtures) rather than packed_bytes:
      // WeightLoader::round_weight over-bounds measure_only to float32 while materialization may pack bf16
      // (packed_bytes < slab_bytes), and a drafter part with a skipped SignHead also has packed_bytes < slab_bytes;
      // keeping slab_bytes preserves pre/post-migration byte identity for settle_weights and pool slots.
      set_exact_bytes(fo, obj->slab_bytes ? obj->slab_bytes : obj->packed_bytes);
    }
  }
}

// Binds blocks into a slab that only counts, before a load.  The bytes exclude AdapterCarve (carved in m->arena) and
// natively packed layouts; 0 for blocks that take none (a tied normless head with only an adapter).
class SlabMeasure {
 public:
  explicit SlabMeasure(flyx_bmodel* m) : m_(m), sk_(*m->skeleton), sd_(sk_.desc), loader_(m, sd_) {
    if (sk_.embed_wl < 0) return;
    for (int bi : m->weight_layers[size_t(sk_.embed_wl)].blocks) {
      if (sd_.blocks[bi].kind != FLYX_BLOCK_EMBED) continue;
      if (const auto* embed = std::get_if<EmbedBlock>(&m->blocks[size_t(bi)]))
        embeds_.emplace(sd_.blocks[bi].embed.table, embed);
    }
  }

  uint64_t dense(const flyx_res_object& fo) {
    switch (static_cast<ObjectClass>(fo.kind)) {
      case ObjectClass::embed_weights:
        return sk_.embed_wl < 0 ? 0 : blocks(m_->weight_layers[size_t(sk_.embed_wl)].blocks, false, false);
      case ObjectClass::head_weights:
        return sk_.head_wl < 0 ? 0 : blocks(m_->weight_layers[size_t(sk_.head_wl)].blocks, true, false);
      case ObjectClass::dense_weights:
        if (!of_layer(fo) || fo.owner_index < 0 || size_t(fo.owner_index) >= sk_.phys_wls.size()) return 0;
        return blocks(layer_blocks(m_, sk_, fo.owner_index), false, false);
      case ObjectClass::drafter_weights:
        return drafter(fo.part);
      default:
        return 0;
    }
  }

  std::optional<PagedGroupLayout> group(const flyx_res_object& fo) const {
    if (!of_layer(fo) || fo.owner_index < 0 || fo.expert_count <= 0) return std::nullopt;
    const auto it = sk_.expert_layers.find(fo.owner_index);
    if (it == sk_.expert_layers.end()) return std::nullopt;
    return paged_group_layout(*it->second, int(fo.expert_count));
  }

 private:
  uint64_t blocks(std::span<const int> of, bool tied_heads, bool codebooks) {
    SlabSink sink{};
    sink.measure_only = true;
    const SlabSinkGuard guard(m_, &sink);
    loader_.clear_dense_cache();
    for (int bi : of) {
      if (bi < 0 || bi >= sd_.n_blocks || !sk_.block_is_paged[size_t(bi)]) continue;
      if (codebooks) {
        bind_dflash2_codebooks(loader_, sd_, bi, nullptr);
      } else {
        block(bi, tied_heads);
      }
    }
    return sink.cursor;
  }

  void block(int bi, bool tied_heads) {
    const flyx_block& b = sd_.blocks[bi];
    const Block& bound = m_->blocks[size_t(bi)];
    std::shared_ptr<const PagedExpertLayer> described;
    if (b.kind == FLYX_BLOCK_MOE) {
      if (const auto* moe = std::get_if<MoeBlock>(&bound)) described = moe->described_experts;
    }
    const PleBlock* const ple = b.kind == FLYX_BLOCK_PLE ? std::get_if<PleBlock>(&bound) : nullptr;
    const auto tied = tied_heads && b.kind == FLYX_BLOCK_HEAD ? embeds_.find(b.head.w) : embeds_.end();
    const bool has_embed = tied != embeds_.end();
    (void)bind_single_block(loader_, sd_, bi, sk_.sm, sk_.dq, sk_.hc_dq, sk_.is_draft[size_t(bi)] != 0, described,
                            has_embed ? tied->second : nullptr, has_embed ? tied->first : -1, ple,
                            has_split_codebooks(sd_, bi));
  }

  // A drafter part's bytes, with the sign heads' tail in the part that keeps them.
  uint64_t drafter(int part) {
    if (parts_.empty()) {
      parts_ = drafter_part_blocks(m_);
      sign_head_part_ = paged_sign_head_drafter_part(m_, parts_);
      if (sign_head_part_ >= 0) sign_heads_ = plan_paged_sign_heads(m_);
    }
    if (part < 0 || size_t(part) >= parts_.size()) return 0;
    const DrafterPartSpec& spec = parts_[size_t(part)];
    const uint64_t bytes = blocks(spec.blocks, false, spec.dflash2_codebooks);
    if (part != sign_head_part_ || (sign_heads_.head_ids.empty() && !sign_heads_.dspark_markov)) return bytes;
    return advance_paged_sign_head_tail(m_, size_t(bytes), sign_heads_);
  }

  flyx_bmodel* const m_;
  const SkeletonData& sk_;
  const flyx_model_desc& sd_;
  WeightLoader loader_;
  std::unordered_map<int, const EmbedBlock*> embeds_;  // by the table's weight
  std::vector<DrafterPartSpec> parts_;
  int sign_head_part_ = -1;
  PagedSignHeadPlan sign_heads_;
};

}  // namespace

void probe_packed_weight_bytes(flyx_bmodel* m, std::vector<flyx_res_object>* objects) {
  if (!m || !objects || objects->empty()) return;
  if (m->paged_weights && m->paged_weights->migrated) {
    probe_loaded(m, *objects);
    return;
  }
  if (!m->skeleton) return;
  SlabMeasure measure(m);
  for (flyx_res_object& fo : *objects) {
    if (static_cast<ObjectClass>(fo.kind) == ObjectClass::expert_group) {
      if (const auto lo = measure.group(fo)) set_group_bytes(fo, *lo, lo->group_bytes);
    } else {
      set_exact_bytes(fo, measure.dense(fo));
    }
  }
}

}  // namespace flyx::cuda::paged
