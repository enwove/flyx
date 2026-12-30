// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What reading weights in place from host memory costs: a round reading a dense layer (the planner's host_read for
// dense weights, flyx_plan_facts::host_read_measured) and a prompt pass reading experts it does not copy
// (pass_read_measured).  Each is the model's own kernel, timed on host pages mapped into the device's range the way the
// paged weights map theirs (cuMemCreate on the host, a handle a granule).  A coalesced stream over the same pages
// (link_mapped) is no measure of either: the kernels read many rows at once, far slower on some machines, so at the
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

// GB/s of a prompt pass's expert GEMM reading the experts in place in host pages (flyx_plan_facts::pass_read_measured):
// the down projection of a short pass, on the prompt kernel the layer's passes take (the MMQ one, or a gateless layer's
// MXFP4 pass kernel), over the model's first MoE layer whose prompt passes do not copy their experts to the device
// (paged_pass_gather_layer), its experts in host pages mapped as the paged weights'.
// The MMQ tiles fetch each block of an expert just ahead of its use, so this is far below a copy's rate on some
// machines.  Kept and cached as dense_read_rate's (pass-read-v1-<key>.txt).  0: every paged layer's passes copy their
// experts, none of the others runs such a kernel, no paged weights, no VMM, or the probe failed.
double expert_pass_read_rate(const flyx_bmodel* m);

}  // namespace flyx::cuda
