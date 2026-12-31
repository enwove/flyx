// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A block's own LoRA adapters (ABI 43) as uploaded: which pieces they are, dense or packed, in the rows and columns of
// its linears' weights, and the one allocation every block's are carved from.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "backends/cuda/loader/loader.h"
#include "core/interfaces/adapter_sizing.h"

namespace flyx::cuda {

using interfaces::adapter_sizing::BlockLinears;
using interfaces::adapter_sizing::linears;

// One part of an adapter piece: weight w uploaded as bf16, or (w < 0) n zeros, for a linear of an adapted block that
// has no adapter of its own: the block's stacked GEMMs then run it as an adapter whose products are 0.  rows: the
// stored row each uploaded row is (an adapter whose rows are in another layout than its linear's weight); cols: the
// same of its columns (out's a beside a GDN whose value heads the adapter orders otherwise).
struct AdapterPart {
  int w = -1;
  size_t n = 0;  // elements
  WeightLoader::RowOrder rows{}, cols{};
  size_t width = 0;  // a b's columns as uploaded, past its stored rank's (zeros): 0, as stored
  size_t depth = 0;  // an expert stack's a [E, rank, K]: each expert's rows as uploaded, past its stored rank's zeros
};
using AdapterPiece = std::vector<AdapterPart>;

// Where an adapter's rows are not its linear's weight's (backend_abi.h lora_gate, lora_head_order): per linear, the
// stored row of each of its b's uploaded rows (empty: the same), and of each of the last linear's a's columns.
struct AdapterOrder {
  std::vector<WeightLoader::RowOrder> b_rows;
  WeightLoader::RowOrder out_cols;
};

// One part of a packed split-plane piece (codes + scales uploaded separately, 256B aligned).
struct PackedCarvePart {
  int w = -1;
  int32_t dtype = FLYX_DT_LORA_Q4_64;
  int cols = 0;
  WeightLoader::RowOrder col_perm{};
};
using PackedCarvePiece = std::vector<PackedCarvePart>;

struct PackedBlockPieces {
  PackedCarvePiece a_in4, a_in8;
  PackedCarvePiece a_out4, a_out8;
  PackedCarvePiece b4[6], b8[6];
};

// Whether any of a block's `n` linears carries an adapter (refusing negative ranks or rank8 without primary rank).
bool any_lora(const flyx_lora* l, int n);

// A target block's own adapters as uploaded (n linears, the last one's input its own): the active a's of the
// n - 1 linears that read the block's input stacked, the last one's a, then each active b, each active linear padded
// individually to a multiple of 8; rank-0 linears are omitted (empty AdapterPiece, 0 bytes).  None on any linear:
// nothing.
std::vector<AdapterPiece> block_adapters(const WeightLoader& L, const BlockLinears& x, const AdapterOrder& order = {});
PackedBlockPieces block_adapters_packed(const WeightLoader& L, const BlockLinears& x, const AdapterOrder& order = {});

// A sparse MoE's routed experts' adapters (ABI 92) as uploaded, each active linear padded individually to a multiple
// of 8: active gate's and up's a's stacked (the experts share them), down's a (an expert's own, each expert's rows
// widened), then active gate's, up's (an expert's own) and down's b, widened with zero columns; rank-0 linears are
// omitted (empty AdapterPiece).
std::vector<AdapterPiece> moe_adapters(const flyx_moe_block& b);

// Every adapter in one allocation, carved in order (each piece / split plane on 256 bytes, as cudaMalloc places them):
// past 1 MiB, Windows' driver gives an allocation whole 2 MiB (adapters of rank 256 of 1.1 to 2.3 MiB each, one
// allocation each, took 190 MiB more than their 0.37 GB on MiniCPM5-1B, which memory() never counted); a V-LoRA's of
// rank 64 are 264 pieces of 32 KiB to 0.6 MiB.
// A piece of the same weights (the blocks of a looped layer's visits share their physical layer's adapters) is
// uploaded once: the first take's.
class AdapterCarve {
 public:
  // Counts a piece in, before the allocation of bytes() is given.
  void size(const AdapterPiece& parts);
  void size_packed(const WeightLoader& L, const PackedCarvePiece& parts);
  size_t bytes() const { return left_; }
  void give(uint8_t* allocation) { next_ = allocation; }
  // The next piece, uploaded; null for an empty one, and while a loader only measures.
  bf16* take(WeightLoader& L, const AdapterPiece& parts);
  std::pair<uint8_t*, uint16_t*> take_packed(WeightLoader& L, const PackedCarvePiece& parts);  // codes, scales

 private:
  // What names a piece's upload: its weights as uploaded; none (empty) for zeros alone or a piece reordered.
  using Key = std::vector<std::array<size_t, 4>>;
  using PackedKey = std::vector<std::array<size_t, 3>>;
  static Key key(const AdapterPiece& parts);
  static PackedKey packed_key(const PackedCarvePiece& parts);
  uint8_t* carve(size_t bytes);

  uint8_t* next_ = nullptr;
  size_t left_ = 0;
  std::set<Key> sized_;
  std::map<Key, bf16*> taken_;
  std::set<PackedKey> sized_packed_;
  std::map<PackedKey, std::pair<uint8_t*, uint16_t*>> taken_packed_;
};

// A target block's own adapters (dense BF16, or packed 4-bit + optional 8-bit anchor): each adapted
// linear with its own rank and finite float32 scale, rank-0 linears omitted; carved from `carve`.
Adapters block_lora(WeightLoader& L, const BlockLinears& x, AdapterCarve& carve, const AdapterOrder& order = {});
Adapters moe_lora(WeightLoader& L, const flyx_moe_block& b, AdapterCarve& carve);

}  // namespace flyx::cuda
