// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The state a sequence keeps from one round to the next, part by part, and the orders a checkpoint's host slot, a
// snapshot's bytes and a snapshot's layout hash lay it out in.  Every walk over that state (checkpoint_slot_bytes,
// ensure_checkpoint_slot, copy_checkpoint_state, layout_hash, snapshot_size, snapshot_parts) goes through
// for_each_state_part, so a new kind of state is one more StatePart that each walk's switch must then handle.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "backends/cuda/backend.h"

namespace flyx::cuda {

enum class StatePart : uint8_t {
  gdn,    // a gated delta net's recurrent state and convolution window (states.gdn; flyx_seq::gdn)
  sconv,  // a ShortConv's window (states.sconv; flyx_seq::sconv)
  index,  // a QSA indexer's groups and the incomplete group's raw rows (states.index; flyx_seq::index_bufs)
  kv,     // a K/V cache: target, drafter or MTP layer's; ring of slots, hosted QSA part, Strata copy (states.kv; flyx_seq::kv)
  ring,   // the hidden ring's row before the position (states.ring_width floats; 0: none)
  head,   // the post-norm hidden vector the head reads at the position (hidden floats)
};

// A checkpoint's host slot: what checkpoint_slot_bytes counts, ensure_checkpoint_slot lays out and
// copy_checkpoint_state moves, in this order.
inline constexpr StatePart kCheckpointOrder[] = {StatePart::gdn, StatePart::sconv, StatePart::index,
                                                 StatePart::kv,  StatePart::ring,  StatePart::head};
// A snapshot's bytes after its header (snapshot_size, snapshot_parts): the snapshot format's order.
inline constexpr StatePart kSnapshotOrder[] = {StatePart::index, StatePart::kv,   StatePart::gdn,
                                               StatePart::sconv, StatePart::ring, StatePart::head};
// layout_hash's walk over the state table's dimensions: a snapshot's header names its layout by that value.
inline constexpr StatePart kLayoutOrder[] = {StatePart::kv, StatePart::gdn, StatePart::sconv, StatePart::index,
                                             StatePart::ring};

// visit(part, i) for every part of m's state, the families in `order`: entry i of each of the state table's families
// (flyx_seq holds one buffer an entry, at the same index), and the ring and the head once each (i = 0) whether or not
// the model has them (ring_width and hidden say).
template <class Visit>
void for_each_state_part(const flyx_bmodel* m, std::span<const StatePart> order, Visit&& visit) {
  const StateTable& t = m->states;
  for (const StatePart part : order) {
    size_t n = 1;
    switch (part) {
      case StatePart::gdn: n = t.gdn.size(); break;
      case StatePart::sconv: n = t.sconv.size(); break;
      case StatePart::index: n = t.index.size(); break;
      case StatePart::kv: n = t.kv.size(); break;
      case StatePart::ring:
      case StatePart::head: break;
    }
    for (size_t i = 0; i < n; ++i) visit(part, i);
  }
}

}  // namespace flyx::cuda
