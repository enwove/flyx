// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What reading a dense layer in place from host memory costs a round (the planner's host_read for dense weights,
// flyx_plan_facts::host_read_measured): the model's own round GEMV, timed on host pages mapped into the device's range
// the way the paged weights map theirs (cuMemCreate on the host, a handle a granule).  A coalesced stream over the same
// pages (link_mapped) is no measure of it: the GEMV reads many rows at once, far slower on some machines, so at the
// stream's rate a layer read in place would look cheaper than it runs.
#pragma once

#include <vector>

#include "backends/cuda/backend.h"

namespace flyx::cuda {

// GB/s of the round GEMV of the model's first dense MLP gate|up (one row, 8-bit inputs) with its weights in host
// pages: in memory after the first look this process, else the cache's file beside the expert path rates
// (dense-read-v1-<key>.txt, the key the machine's and the weight's type and shape), else measured and written there.
// 0: not measured (no MLP on packed weights with 8-bit inputs, no VMM, or the probe failed).
double dense_read_rate(const std::vector<Block>& blocks, const BackendOptions& o);

}  // namespace flyx::cuda
