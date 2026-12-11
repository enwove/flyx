// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "backends/cuda/runtime/offload/staging_ring.h"
#include "backends/cuda/runtime/offload/weight_pages.h"

#include <deque>

namespace flyx::cuda {

class WeightLoader;

// Describes staged nodes independently of model architecture or execution width.
struct WeightLayer {
  flyx_weight_kind kind;
  std::vector<int> blocks;
};
std::vector<WeightLayer> weight_layers(const flyx_model_desc& desc, std::span<const char> draft);

// A target attention or GDN mixer starts a dense layer. Its MLP and preceding HC mixes use the same residency policy.
// Companions can refer to their internal blocks directly, so those blocks always stay resident.  Names no block where
// layer streaming does not take the description (stream_refusal(desc), load_layout.h), whatever `resident` asks.
std::vector<char> streamed_blocks(const flyx_model_desc& desc, const std::vector<char>& draft, int resident);

struct StreamEstimate {
  std::vector<char> blocks, host_weight;
  size_t host_bytes = 0, ring_bytes = 0;
};
StreamEstimate estimate_stream(const flyx_model_desc& d, const std::vector<char>& draft, const BackendOptions& options);

struct LayerRing {
  struct FreeDevice { void operator()(uint8_t* p) const noexcept { if (p) cudaFree(p); } };
  struct FreeHost { void operator()(uint8_t* p) const noexcept { if (p) cudaFreeHost(p); } };
  using DeviceBuffer = std::unique_ptr<uint8_t, FreeDevice>;
  using HostBuffer = std::unique_ptr<uint8_t, FreeHost>;
  struct Band {
    WeightPages pages;
    std::vector<int> users;
    flyx_weight_kind kind;
  };
  struct Plane {
    void* loaded;
    size_t offset, bytes;
    Band* band = nullptr;
    size_t band_offset = 0;
  };
  struct Fixup {
    size_t plane, offset;
    std::function<void(uint8_t*)> set;
  };
  struct CopyRun {
    Band* band;
    size_t source, destination, bytes;
  };
  struct Image {
    uint8_t* host = nullptr;
    std::vector<uint8_t> pageable;
    size_t bytes = 0;
    int slot = 0;
    CudaEvent sample_start, sample_end;
    bool sample_pending = false, sample_round = false;
    std::vector<Fixup> fixups;
    std::vector<Plane> planes;
    std::vector<CopyRun> runs;
    HostBuffer pinned;
    bool movable = false;
    bool host_read = false;
    bool initial_host_read = false;
    void bind_image(uint8_t* base) const {
      for (const auto& fix : fixups) fix.set(base + fix.offset);
    }
    void bind_fixed() const {
      for (const auto& fix : fixups) {
        const auto& plane = planes[fix.plane];
        const auto& pages = plane.band->pages;
        const auto base = host_read && host && pages.has_host(0) ? pages.host_data() : pages.data();
        fix.set(base + plane.band_offset + fix.offset - plane.offset);
      }
    }
  };
  struct Buffers {
    std::array<DevicePieces, 2> pieces;
    std::array<uint8_t*, 2> allocate(const std::array<size_t, 2>& capacity);
    size_t bytes() const { return pieces[0].mapped + pieces[1].mapped; }
  };
  struct Move {
    std::vector<int> changes;
    std::vector<WeightPages::Change> pages;
    std::vector<WeightPages*> pinned_donors;
    std::vector<bool> to_host;
    std::vector<int> slots;
    std::array<size_t, 2> capacities{};
    std::unique_ptr<Buffers> buffers;
    std::unique_ptr<StagingRing<2>> ring;
  };
  LayerRing(size_t blocks, bool bounce, OffloadStats& stats) : images(blocks), bounce_(bounce), stats_(stats) {}
  void finish_samples();
  bool host_resident(size_t i) const { return images.at(i).host != nullptr; }
  bool wraps_node(size_t i) const { return host_resident(i) && !images.at(i).host_read; }
  bool active() const { return ring_ != nullptr; }
  bool has_movable_staging() const { return !weight_layers_.empty() && (active() || changed_host_read_); }
  bool movable(size_t i) const { return images.at(i).movable; }
  StagingRing<2>::Lease lease_node(int block, bool round, cudaStream_t compute);
  void archive(flyx_bmodel* m, int block);
  void allocate(flyx_bmodel* m);
  void bind_movable(flyx_bmodel* m, int block, bool resident);
  void bind_host_embed(flyx_bmodel* m, int block, WeightLoader& loader, int weight, int activations);
  Move prepare_move(flyx_bmodel* m, std::span<const WeightLayer> layers,
                    std::span<const flyx_layer_residency> target);
  void copy_move(flyx_bmodel* m, Move& move, flyx_layer_residency_cost& cost);
  void publish_move(flyx_bmodel* m, Move& move) noexcept;
  void measure_move(flyx_bmodel* m, const WeightLayer& layer, flyx_layer_residency_cost& cost) const;
  void set_weight_layers(std::vector<WeightLayer> layers) { weight_layers_ = std::move(layers); }
  const std::vector<WeightLayer>& weight_layers() const { return weight_layers_; }

  // Paged Class 3 migration hooks: extract packed dense/embed/head planes + fixups from LayerRing bands
  // and immediately destroy the old bands and staging ring so paged objects are the sole backing.
  struct PagedFixup {
    size_t offset = 0;
    std::function<void(uint8_t*)> set;
  };
  struct PagedImageCopy {
    std::vector<PagedFixup> fixups;
    size_t total_bytes = 0;
    bool host_read = false;
  };
  // Measure packed image size + fixups across `blocks` (deduplicating shared band planes).
  // `copy_dst` (if non-null) receives the packed bytes asynchronously on `stream`.
  PagedImageCopy extract_blocks_for_paged(flyx_bmodel* m, std::span<const int> blocks, uint8_t* copy_dst,
                                          size_t copy_cap, cudaStream_t stream) const;
  // Release cached pinned host pages backing resident dense/head bands right at migration entry.
  size_t release_resident_host_caches(flyx_bmodel* m);
  // Total legacy host bytes currently held across LayerRing bands and images that migration will free.
  size_t paged_migratable_host_bytes() const;
  // Total legacy device and pinned host bytes currently held across LayerRing that migration will free.
  size_t paged_migratable_device_bytes() const;
  size_t paged_migratable_pinned_bytes() const;
  // Release LayerRing's staging ring and every Band whose users have all been migrated to paged objects.
  void release_paged_blocks(flyx_bmodel* m, std::span<const int> blocks);
  // Stable identity key for grouping visits that share the same physical dense bands (e.g. looped core layers).
  const void* first_band_key(int block) const {
    if (block < 0 || size_t(block) >= images.size() || images[size_t(block)].planes.empty()) return nullptr;
    return images[size_t(block)].planes.front().band;
  }

 private:
  void describe(flyx_bmodel* m, int block, bool whole);
  void place_bands(flyx_bmodel* m);
  std::vector<Image> images;
  std::vector<WeightLayer> weight_layers_;
  std::deque<Band> bands_;
  bool bounce_;
  bool changed_host_read_ = false;
  std::array<size_t, 2> capacities{};
  std::unique_ptr<Buffers> buffers_;
  std::unique_ptr<StagingRing<2>> ring_;
  CudaStream move_stream_;
  std::mutex stats_mutex_;
  size_t next = 0, total = 0;
  OffloadStats& stats_;
  bool collect(Image& image);
};

inline auto OffloadRuntime::lease_node(int block, bool round, cudaStream_t compute) {
  return layers_->lease_node(block, round, compute);
}

}  // namespace flyx::cuda
