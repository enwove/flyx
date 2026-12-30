// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The experts of a layer still on their way to the device while its GEMMs run (expert_cache.cuh: a round's moves), as
// those GEMMs find them (kernels/expert_base.cuh): a kernel starts on the experts that are there, and what reads one
// that is not waits for the part it needs, as long as the copies go on, or reads the expert's host copy.
#pragma once

#include <cstdint>

namespace flyx::cuda {

// An expert's state in ExpertArrivals::due, a bit each; none: it lies at its base since an earlier round.
constexpr uint32_t kExpertAheadDue = 1;  // the planes ahead of its down planes (gate, up) are on their way
constexpr uint32_t kExpertDownDue = 2;   // its down planes are
constexpr uint32_t kExpertInRoom = 4;    // it came, or comes, this round: a part that has just landed is read past a fence

struct ExpertArrivals {
  const uint32_t* due = nullptr;          // [experts]; null: nothing is ever on its way
  const uint32_t* chunks = nullptr;       // counts the layer's chunks as they land: its copies are under way
  const uint8_t* const* hosts = nullptr;  // [experts]: the host copies, whole until these GEMMs are done
  uint32_t part = 0;                      // the part a projection reads: kExpertAheadDue or kExpertDownDue
};

}  // namespace flyx::cuda
