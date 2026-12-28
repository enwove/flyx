// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The load that lays a model's weights from its file straight into the objects of the paged runtime
// (materialize_from_disk), stage by stage.  Included by the stages alone.
#pragma once

#include "backends/cuda/loader/loader.h"
#include "backends/cuda/loader/paged_expert_layout.h"
#include "backends/cuda/runtime/paged/paged_weights_state.h"
#include "backends/cuda/runtime/paged/pinned_opener.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

// The table's weight objects by what they hold (table ids; -1: none).
struct WeightObjects {
  int embed = -1, head = -1;
  std::map<int, int> drafter;               // by part
  std::map<int, int> dense;                 // by physical layer
  std::map<int, std::vector<int>> experts;  // by physical layer, each layer's groups in expert order
};
WeightObjects find_weight_objects(const ObjectTable& tbl);

// What an object's bytes are packed into.
enum class PackInto : uint8_t { device, pinned, pageable };

// A dense, embedding, head or drafter object to pack.
struct DenseItem {
  int tid = -1;
  ObjectClass kind = ObjectClass::dense_weights;
  int layer_index = -1;
  std::vector<int> weight_layers;
  std::vector<int> blocks;
  size_t slab_bytes = 0;
  PackInto into = PackInto::pinned;
  bool in_pool = false;    // the load gives it its slot of the shared pool (PagedRuntime::is_first_pack_candidate)
  bool dual_copy = false;  // and it keeps its host copy
  bool dflash2_codebooks = false;
  size_t open_pieces = 0;  // the pieces of page-locked memory opened before it may be written (PinnedOpener::wait)
};

// A layer of routed experts to pack.
struct ExpertItem {
  std::shared_ptr<const PagedExpertLayer> described;
  std::vector<int> tids;  // its groups
  ExpertLayer layer;      // what the state keeps of it
  // The groups by where they are packed, and of the pinned ones those that are copied to the pool as well.
  std::vector<int> pool_groups, resident_groups, pinned_groups, pageable_groups, dual_groups;
  std::vector<uint8_t*> device_at;    // per group: its device memory (null: packed in the host)
  std::vector<GranuleRange> to_open;  // page-locked memory its backing left closed
  size_t open_pieces = 0;             // as DenseItem's
};

std::vector<DenseItem> list_dense_items(const flyx_bmodel* m, const WeightObjects& found);
std::vector<ExpertItem> list_expert_items(const flyx_bmodel* m, const WeightObjects& found,
                                          PagedProfileRecorder* profile);

// The blocks of physical layer `p`, over the weight layers that share it.
std::vector<int> layer_blocks(const flyx_bmodel* m, const SkeletonData& sk, int p);
// Whether block `bi` is a DFlash2 whose selector codebooks are an object of their own.
bool has_split_codebooks(const flyx_model_desc& sd, int bi);

// WeightLoader binds into `sink` while this lives.
struct SlabSinkGuard {
  flyx_bmodel* model;
  SlabSink* prev;
  SlabSinkGuard(flyx_bmodel* m, SlabSink* s) noexcept : model(m), prev(m->slab_sink) { m->slab_sink = s; }
  ~SlabSinkGuard() noexcept { model->slab_sink = prev; }
  SlabSinkGuard(const SlabSinkGuard&) = delete;
  SlabSinkGuard& operator=(const SlabSinkGuard&) = delete;
};

class Stopwatch {
 public:
  double seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count(); }

 private:
  std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
};

// Whether the GPU reads a bound block's weights where they were packed.
struct BlockAccess {
  std::unordered_map<int, bool> gpu;        // by block
  std::unordered_map<int, int> tied_embed;  // a tied head's block -> the embedding's it reads
  bool dspark = true;

  bool head(int block) const {
    const auto tied = tied_embed.find(block);
    const auto it = gpu.find(tied == tied_embed.end() ? block : tied->second);
    return it != gpu.end() && it->second;
  }
};

// One load: what its stages share.
struct WeightLoad {
  WeightLoad(flyx_bmodel* model, PagedWeightsState& state, std::vector<DenseItem> dense_items,
             std::vector<ExpertItem> expert_items)
      : m(model),
        st(state),
        rt(*model->paged),
        tbl(rt.objects()),
        lanes(rt.lanes()),
        sk(*model->skeleton),
        sd(sk.desc),
        dense(std::move(dense_items)),
        experts(std::move(expert_items)),
        loader(model, sd) {}

  // Object `tid`'s device memory was written; the state and the runtime learn it once the copies are done.
  void packed_on_device(int tid, size_t bytes) { on_device.push_back({tid, bytes}); }

  flyx_bmodel* const m;
  PagedWeightsState& st;
  PagedRuntime& rt;
  ObjectTable& tbl;
  // Every upload and tail save goes through the runtime's lanes (kH2DCritical, kD2H): no copy stream of its own.
  TransferLanes& lanes;
  SkeletonData& sk;
  const flyx_model_desc& sd;
  std::vector<DenseItem> dense;
  std::vector<ExpertItem> experts;
  WeightLoader loader;

  bool head_has_object = false;             // in the manifest (else: a tied head with no bytes of its own)
  std::vector<GranuleRange> dense_to_open;  // page-locked memory the dense items' backing left closed
  std::vector<std::pair<int, size_t>> on_device;
  BlockAccess access;
  size_t dense_bytes = 0, expert_bytes = 0;
  VmmStats host_vmm, opened_vmm;  // of the host's backing, and of the opener's thread
  double pool_s = 0.0, host_wait_s = 0.0, dense_s = 0.0, expert_s = 0.0, tables_s = 0.0, sync_s = 0.0;
};

// Every sequential file read, queued before any host memory is touched.
void queue_reads(WeightLoad& load);
// The slots in the shared pool of what this load alone may put there.
void place_first_pack(WeightLoad& load);
// Every object's memory: host slabs, the pinned ones still closed, and the device memory of session residents.
void back_objects(WeightLoad& load);
// The pieces of page-locked memory back_objects left closed, in packing order, and how many each item waits for.
std::vector<GranuleRange> pieces_in_packing_order(WeightLoad& load);
void pack_dense(WeightLoad& load, PinnedOpener& opener);
void pack_experts(WeightLoad& load, PinnedOpener& opener);
// The 1-bit draft copies of the heads, in the tail the drafter's object keeps for them, so that prefill evicts them
// with the decode-only drafter weights instead of holding ~80 MiB of fixed VRAM.
void pack_sign_heads(WeightLoad& load);

}  // namespace flyx::cuda::paged
