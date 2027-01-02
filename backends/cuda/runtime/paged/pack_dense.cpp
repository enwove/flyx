// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The dense, embedding, head and drafter objects of a load: each block bound straight from the file into its object.
#include "backends/cuda/runtime/paged/weight_load.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <variant>

namespace flyx::cuda::paged {

namespace {

// The packed embedding a head shares its weight with.
struct TiedEmbed {
  const EmbedBlock* block = nullptr;
  int weight = -1;
  int block_index = -1;
};

class DensePacker {
 public:
  explicit DensePacker(WeightLoad& load) : load_(load), m_(load.m), st_(load.st), sk_(load.sk), sd_(load.sd) {}

  void pack(const DenseItem& it);
  // A tied head with no bytes of its own, which the manifest gives no object: bound to the embedding's slab.
  void bind_objectless_head();
  // What the state says of the embedding's and the head's other readers.
  void note_readers();

 private:
  TiedEmbed tied_embed(int bi) const;
  void bind(const DenseItem& it, int bi, uint8_t* slab, bool gpu, DenseObject* obj);
  void bind_codebooks(const DenseItem& it, int bi, uint8_t* slab, DenseObject* obj);
  void attach_to_embed(int head_block);
  void expect_held(const SlabSink& sink, const DenseObject& obj) const;
  void zero_rest(const DenseItem& it, uint8_t* slab, size_t from);
  void settle(const DenseItem& it, uint8_t* slab);
  void keep(const DenseItem& it, DenseObject obj);

  WeightLoad& load_;
  flyx_bmodel* const m_;
  PagedWeightsState& st_;
  SkeletonData& sk_;
  const flyx_model_desc& sd_;
  std::unordered_map<int, int> embed_of_weight_;  // table weight index -> the FLYX_BLOCK_EMBED block bound to it
  int embed_blocks_ = 0;
  int tied_heads_ = 0;
  // The embedding's own object.
  uint8_t* embed_slab_ = nullptr;
  size_t embed_slab_bytes_ = 0;
  bool embed_gpu_ = false;
};

TiedEmbed DensePacker::tied_embed(int bi) const {
  const auto it = embed_of_weight_.find(sd_.blocks[bi].head.w);
  if (it == embed_of_weight_.end()) return {};
  const auto* embed = std::get_if<EmbedBlock>(&m_->blocks[size_t(it->second)]);
  return embed ? TiedEmbed{embed, it->first, it->second} : TiedEmbed{};
}

// The head reads the embedding's slab: its pointers move with that object.
void DensePacker::attach_to_embed(int head_block) {
  ++tied_heads_;
  collect_block_slab_fixups(m_->blocks[size_t(head_block)], embed_slab_, embed_slab_bytes_,
                            &st_.dense_objs[size_t(st_.embed_obj_idx)].fixups);
}

void DensePacker::bind_codebooks(const DenseItem& it, int bi, uint8_t* slab, DenseObject* obj) {
  bind_dflash2_codebooks(load_.loader, sd_, bi, &std::get<DFlashBlock>(m_->blocks[size_t(bi)]));
  if (slab) collect_block_slab_fixups(m_->blocks[size_t(bi)], slab, it.slab_bytes, &obj->fixups);
}

void DensePacker::bind(const DenseItem& it, int bi, uint8_t* slab, bool gpu, DenseObject* obj) {
  const int kind = sd_.blocks[bi].kind;
  std::shared_ptr<const PagedExpertLayer> described;
  if (kind == FLYX_BLOCK_MOE) {
    // A layer's MoE, or the MTP's in its layer part, whose experts are an expert layer of their own.
    const auto layer =
        sk_.expert_layers.find(bi == sk_.drafter_expert_block ? sk_.drafter_expert_layer : it.layer_index);
    if (layer != sk_.expert_layers.end()) described = layer->second;
  }
  Block& block = m_->blocks[size_t(bi)];
  const PleBlock* const ple = kind == FLYX_BLOCK_PLE ? std::get_if<PleBlock>(&block) : nullptr;
  const TiedEmbed tied = kind == FLYX_BLOCK_HEAD ? tied_embed(bi) : TiedEmbed{};
  block = bind_single_block(load_.loader, sd_, bi, sk_.sm, sk_.dq, sk_.hc_dq, described, tied.block, tied.weight, ple,
                            has_split_codebooks(sd_, bi));
  load_.access.gpu[bi] = gpu;
  if (kind == FLYX_BLOCK_EMBED) {
    embed_of_weight_.emplace(sd_.blocks[bi].embed.table, bi);
    ++embed_blocks_;
    if (it.kind == ObjectClass::embed_weights) {
      embed_slab_ = slab;
      embed_slab_bytes_ = it.slab_bytes;
      embed_gpu_ = gpu;
    }
    if (st_.embed_block < 0) st_.embed_block = bi;
  }
  if (tied.weight >= 0 && embed_slab_ && st_.embed_obj_idx >= 0) {
    load_.access.tied_embed[bi] = tied.block_index;
    attach_to_embed(bi);
  }
  if (kind == FLYX_BLOCK_DSPARK) load_.access.dspark = gpu;
  if (slab) collect_block_slab_fixups(block, slab, it.slab_bytes, &obj->fixups);
}

// What binding left of the slab, zeroed: whole-object copies are deterministic.
void DensePacker::zero_rest(const DenseItem& it, uint8_t* slab, size_t from) {
  if (from >= it.slab_bytes) return;
  const size_t rest = it.slab_bytes - from;
  if (it.into == PackInto::device) {
    (void)load_.lanes.h2d([&](cudaStream_t s) { CK(cudaMemsetAsync(slab + from, 0, rest, s)); });
  } else {
    std::memset(slab + from, 0, rest);
  }
}

// The copies of the object that hold its bytes now; a dual copy's slot in the pool gets them from the host.
void DensePacker::settle(const DenseItem& it, uint8_t* slab) {
  if (it.into == PackInto::device) {
    load_.packed_on_device(it.tid, it.slab_bytes);
    return;
  }
  if (it.slab_bytes == 0) return;
  load_.tbl.add_host_valid_range(it.tid, 0, it.slab_bytes);
  if (!it.dual_copy || it.into != PackInto::pinned || !slab) return;
  uint8_t* const slot = load_.tbl.current_device_base_ptr(it.tid);
  if (!slot || !load_.tbl.get(it.tid).is_host_gpu_accessible()) return;
  (void)load_.lanes.h2d([&](cudaStream_t s) { copy_on_stream(slot, slab, it.slab_bytes, cudaMemcpyHostToDevice, s); });
  load_.packed_on_device(it.tid, it.slab_bytes);
  load_.rt.mark_dual_copy_host(it.tid);
}

void DensePacker::keep(const DenseItem& it, DenseObject obj) {
  const size_t index = st_.dense_objs.size();
  if (!it.dflash2_codebooks) {
    for (int bi : obj.blocks) st_.block_to_dense[bi] = index;
  }
  if (it.kind == ObjectClass::embed_weights) st_.embed_obj_idx = int(index);
  else if (it.kind == ObjectClass::head_weights) st_.head_obj_idx = int(index);
  else if (it.kind == ObjectClass::dense_weights) st_.phys_to_dense[it.layer_index] = index;
  else if (it.kind == ObjectClass::drafter_weights) st_.drafter_obj_idx.push_back(int(index));
  st_.dense_objs.push_back(std::move(obj));
}

// A paged object's weights move with it: a block holds the address of every one of them, or a kernel would read where
// one was.
void DensePacker::expect_held(const SlabSink& sink, const DenseObject& obj) const {
  std::unordered_set<size_t> held;
  for (const PagedFixup& f : obj.fixups) held.insert(f.offset);
  for (const size_t at : sink.pieces)
    if (!held.count(at))
      throw std::logic_error("paged bind_weights: the weight at byte " + std::to_string(at) +
                             " of an object is no block's (block_weights.h names a block's weights)");
}

void DensePacker::pack(const DenseItem& it) {
  const bool device = it.into == PackInto::device;
  uint8_t* const slab = it.slab_bytes == 0 ? nullptr
                        : device           ? load_.tbl.current_device_base_ptr(it.tid)
                                           : load_.tbl.get(it.tid).host_ptr();
  SlabSink sink{};
  sink.base = slab;
  sink.capacity = it.slab_bytes;
  sink.device = device;
  const SlabSinkGuard guard(m_, &sink);
  load_.loader.clear_dense_cache();

  DenseObject obj;
  obj.tid = it.tid;
  obj.kind = it.kind;
  obj.layer_index = it.layer_index;
  obj.weight_layers = it.weight_layers;
  obj.blocks = it.blocks;
  obj.dflash2_codebooks = it.dflash2_codebooks;
  const bool gpu = device || load_.tbl.get(it.tid).is_host_gpu_accessible();
  std::vector<BlockStart> first;
  for (int bi : it.blocks) {
    first.push_back({align_up_256(sink.cursor), obj.fixups.size()});
    if (it.dflash2_codebooks) {
      bind_codebooks(it, bi, slab, &obj);
    } else {
      bind(it, bi, slab, gpu, &obj);
    }
  }
  if (slab) {
    expect_held(sink, obj);
    zero_rest(it, slab, sink.cursor);
  }
  obj.packed_bytes = sink.cursor;
  obj.slab_bytes = it.slab_bytes;
  if (slab && it.kind == ObjectClass::dense_weights) {
    note_cpu_mlp(m_, obj, slab);
    note_ring_lead(obj, first);
  }
  load_.dense_bytes += sink.cursor;
  settle(it, slab);
  load_.loader.trim_read();
  keep(it, std::move(obj));
}

void DensePacker::bind_objectless_head() {
  if (sk_.head_wl < 0 || st_.embed_obj_idx < 0 || !embed_slab_) return;
  for (int bi : m_->weight_layers[size_t(sk_.head_wl)].blocks) {
    if (bi < 0 || bi >= sd_.n_blocks || !sk_.block_is_paged[size_t(bi)]) continue;
    if (sd_.blocks[bi].kind != FLYX_BLOCK_HEAD) continue;
    const TiedEmbed tied = tied_embed(bi);
    m_->blocks[size_t(bi)] = bind_single_block(load_.loader, sd_, bi, sk_.sm, sk_.dq, sk_.hc_dq, nullptr, tied.block,
                                               tied.weight, nullptr);
    if (tied.block_index >= 0) load_.access.tied_embed[bi] = tied.block_index;
    load_.access.gpu[bi] = embed_gpu_;
    attach_to_embed(bi);
  }
}

void DensePacker::note_readers() {
  st_.head_read_by_context = st_.head_obj_idx >= 0 && drafter_context_reads_head(m_);
  if (st_.embed_obj_idx < 0) return;
  st_.embed_tied_heads = tied_heads_;
  st_.embed_drafters = embed_drafter_readers(m_, st_.embed_block);
  if (tied_heads_ > 0 || st_.embed_drafters.rounds || st_.embed_drafters.context || embed_blocks_ > 1)
    st_.embed_kept = true;
}

}  // namespace

void pack_dense(WeightLoad& load, PinnedOpener& opener) {
  const Stopwatch watch;
  DensePacker packer(load);
  for (const DenseItem& it : load.dense) {
    opener.wait(it.open_pieces);
    packer.pack(it);
  }
  if (!load.head_has_object) packer.bind_objectless_head();
  // Each tap-consuming drafter's disjoint offsets in a row's taps: bind_single_block made their blocks anew.
  assign_feature_taps(load.m->blocks, load.m->hidden);
  packer.note_readers();
  load.dense_s = watch.seconds() - opener.waited_s();
}

}  // namespace flyx::cuda::paged
