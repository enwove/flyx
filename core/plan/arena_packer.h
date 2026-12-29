// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Offline static interval packing: gives every block of a pass an address that no other block live beside it uses.
// The packer knows steps, sizes and fixed addresses, nothing of objects or copies: what the blocks are is
// arena_blocks.h's to say, and which packing to keep is stream_arena.cpp's.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/plan/interval_fit.h"

namespace flyx::plan {

// What takes one address range of the arena over the steps [first_live_step, release_step]: a run of lifetimes laid
// back to back (or, sparse, at their offsets within one object), or one step's workspace.
struct ArenaBlock {
  int block_id = 0;  // its index in the list it is packed with
  int first_live_step = 0;
  int release_step = 0;
  bool has_write_back = false;  // true if any member lifetime is written back (D2H) at end of release_step
  int workspace_step = -1;      // >= 0: per-step transient workspace [s, s] packed into the same arena
  bool sparse = false;          // keep object-relative offsets, never coalesce copies across gaps
  uint64_t total_bytes = 0;
  // Its lifetimes: a range of ArenaBlocks::members (arena_blocks.h), empty for a workspace.
  int first_member = 0;
  int member_count = 0;
};

// The order blocks are placed in, each at the lowest offset free beside those placed before it.  Ties fall to the
// earlier first step, then the lower block id, so a packing depends on nothing but its input.
enum class PackOrder {
  size_first,      // bytes, then steps held: wins where workspaces dominate without long shelves
  duration_first,  // steps held, then bytes: long-lived row results become flat shelves at low offsets, and one-step
                   // workspaces drop cleanly atop each step's ceiling
  release_last_first,  // the latest release, then bytes: keeps clear what blocks pinned until the pass's end leave free
};

// A block that must sit at `offset`, and hold it from its first live step to the end of the pass.
struct PinnedBlock {
  int block_id = 0;
  uint64_t offset = 0;
};

struct PackOptions {
  PackOrder order = PackOrder::size_first;
  // Keep a block written back after step s apart from what starts at step s + 1, where that does not pass cap_end: the
  // async D2H reads those bytes during s + 1, and sharing them makes the compute stream wait for it.
  bool avoid_write_backs = false;
  bool count_write_back_overlaps = false;
  bool offsets = false;  // fill Packing::offsets (the two options above fill them too)
  // > 0: a packing that ends past it is of no use to the caller.  The end only grows, so packing stops at the first
  // block that crosses it, and says so by the end it returns; the rest of the Packing is then unfinished.
  uint64_t cap_end = 0;
};

struct Packing {
  uint64_t end = 0;                // the highest byte any block reaches (not aligned)
  size_t write_back_overlaps = 0;  // pairs of a written-back block and one that starts the step after on its bytes
  std::vector<uint64_t> offsets;   // per block
};

// Packs one pass's blocks, as often as asked, reusing its buffers.  Every block has bytes and lives in
// 0 <= first_live_step <= release_step < n_steps.
class ArenaPacker {
 public:
  // `align`: a power of two; every block's offset is a multiple of it.
  ArenaPacker(int n_steps, uint64_t align) : n_steps_(n_steps), align_(align) {}

  Packing pack(const std::vector<ArenaBlock>& blocks, const std::vector<PinnedBlock>& pinned,
               const PackOptions& options);

 private:
  // What placing a block reads of it, small enough to sort.
  struct Item {
    uint64_t total_bytes = 0;
    int first_live_step = 0;
    int release_step = 0;
    int block_id = 0;
    bool has_write_back = false;
  };
  // An Item as two integers whose order is the packing order: comparing them takes no branch a field, and sorting moves
  // 16 bytes.
  struct SortKey {
    uint64_t k0 = 0;
    uint64_t k1 = 0;
  };
  struct PlacedSpan {
    int first_live_step = 0;
    int release_step = 0;
    Interval bytes;
  };

  void begin(const std::vector<ArenaBlock>& blocks, const PackOptions& options);
  bool pin(const std::vector<PinnedBlock>& pinned);
  bool place(const Item& item);
  uint64_t first_fit(const Item& item);
  void gather_write_back_neighbours(const Item& item);
  const std::vector<Interval>* pinned_beside(int release_step) const;
  bool over_cap() const { return options_.cap_end > 0 && packing_.end > options_.cap_end; }

  template <class Visit>
  void for_each_unpinned(Visit visit) const;
  template <PackOrder order>
  void sort_items();
  bool place_size_first();
  bool place_release_last_first();
  bool place_sorted();
  const SortKey* sort_by_size();
  size_t count_overlaps() const;

  const int n_steps_;
  const uint64_t align_;

  // The packing under way.
  const std::vector<ArenaBlock>* blocks_ = nullptr;
  PackOptions options_;
  Packing packing_;
  bool track_starts_ = false;
  std::vector<uint8_t> is_pinned_;  // per block; empty without pinned blocks

  // What is placed, by how first_fit reads it: per step the merged bytes of the short-lived blocks, apart from them the
  // long-lived ones (sorted by begin), and the pinned ones.
  std::vector<IntervalSet> step_occupied_;
  std::vector<PlacedSpan> long_placed_;
  std::vector<std::vector<Interval>> pinned_unions_;
  std::vector<int> pinned_union_at_;  // per step an index into pinned_unions_, or -1; empty without pinned blocks
  // Per step the blocks that start there, and those written back after it.
  std::vector<std::vector<int>> starts_at_;
  std::vector<std::vector<int>> written_back_at_;

  // Scratch, kept for its capacity.
  std::vector<std::vector<Interval>> pinned_from_;
  std::vector<Interval> occupied_, occupied_or_written_, long_beside_;
  std::vector<Item> items_;
  std::vector<SortKey> keys_, keys_tmp_;
  std::vector<uint32_t> bucket_count_, bucket_at_;
};

}  // namespace flyx::plan
