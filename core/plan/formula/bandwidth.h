// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Bandwidth: the rate each of several simultaneous copies gets when they share links and buses.
//
// Max-min fair (water-filling): every copy's rate rises together until a link or bus it crosses is full or the copy
// has what it asked for; those copies keep their rate and the rest rise on.  The result is the unique max-min fair
// allocation: no copy can go faster without slowing one that is no faster than it.
#pragma once

#include <vector>

#include "core/plan/formula/topology.h"

namespace flyx::plan::formula {

struct ActiveTransfer {
  LinkId link = 0;
  double demand_bps = 0.0;  // the most this copy can use; <= 0: as much as it gets (saturates its path)
};

// One rate (bytes per second) per transfer, in order.  A transfer on a link the topology lacks, or on a link that moves
// nothing (bandwidth 0, or a bus of bandwidth 0), gets 0.  A transfer limited by nothing (no demand, every cap +inf)
// gets +inf.  Deterministic: the same inputs give the same rates bit for bit.
std::vector<double> allocate_bandwidth(const HardwareTopology& topo, const std::vector<ActiveTransfer>& active);

}  // namespace flyx::plan::formula
