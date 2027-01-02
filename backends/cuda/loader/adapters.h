// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A block's own LoRA adapters (ABI 43) uploaded: the pieces core/interfaces/adapter_sizing.h lays them out in, in the
// rows and columns of its linears' weights, each from the one allocation that holds every block's.
#pragma once

#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "backends/cuda/loader/loader.h"
#include "core/interfaces/adapter_sizing.h"

namespace flyx::cuda {

using interfaces::adapter_sizing::BlockLinears;
using interfaces::adapter_sizing::linears;
using interfaces::adapter_sizing::Piece;

// Where an adapter's rows are not its linear's weight's (backend_abi.h lora_gate, lora_head_order): per linear, the
// stored row of each of its b's uploaded rows (empty: the same), and of each of the last linear's a's columns.
struct AdapterOrder {
  std::vector<WeightLoader::RowOrder> b_rows;
  WeightLoader::RowOrder out_cols;

  const WeightLoader::RowOrder& of(const Piece& p) const {
    static const WeightLoader::RowOrder as_stored;
    if (p.at == Piece::At::kOut) return out_cols;
    const size_t linear = size_t(p.parts[0].linear);
    return p.at == Piece::At::kB && linear < b_rows.size() ? b_rows[linear] : as_stored;
  }
};

// Every adapter in one allocation, carved in order (each plane on 256 bytes, as cudaMalloc places them):
// past 1 MiB, Windows' driver gives an allocation whole 2 MiB (adapters of rank 256 of 1.1 to 2.3 MiB each, one
// allocation each, took 190 MiB more than their 0.37 GB on MiniCPM5-1B, which memory() never counted); a V-LoRA's of
// rank 64 are 264 pieces of 32 KiB to 0.6 MiB.
// A piece of the same weights (the blocks of a looped layer's visits share their physical layer's adapters) is
// uploaded once: the first take's.
class AdapterCarve {
 public:
  // Counts a piece in, before the allocation of bytes() is given.
  void size(const Piece& p, const AdapterOrder& order);
  size_t bytes() const { return left_; }
  void give(uint8_t* allocation) { next_ = allocation; }
  // The next piece, uploaded: its codes, its scales after them on 256 bytes.  Null while a loader only measures.
  uint8_t* take(WeightLoader& L, const Piece& p, const AdapterOrder& order);

 private:
  // What names a piece's upload: its weights as uploaded; empty where it is reordered.
  using Key = std::vector<uint64_t>;
  static Key key(const Piece& p, const AdapterOrder& order);

  uint8_t* next_ = nullptr;
  size_t left_ = 0;
  std::set<Key> sized_;
  std::map<Key, uint8_t*> taken_;
};

// A target block's own adapters (x: its linears'), each of its own rank and scale, carved from `carve`.
Adapters block_lora(WeightLoader& L, const BlockLinears& x, AdapterCarve& carve, const AdapterOrder& order = {});

}  // namespace flyx::cuda
