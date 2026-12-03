// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The host link's measured rate: pinned host memory copied to the device, the copies a prompt pass's cold experts
// and a residency change's pages take.  Measured once a process (the link does not change while it runs), the first
// time anything asks, and kept: one source for whatever prices transfers over the link (the engine's request plans
// through flyx_backend_api::host_copy_rate, ABI 66).  The Strata probe (strata_probe.cpp: copy_gbps, stage_gbps,
// pin_gbps) measures its own staging shapes beside it.
#pragma once

namespace flyx::cuda {

// Bytes a millisecond of a pinned-host-to-device copy (cudaMemcpyAsync of 64 MiB, or 16 where the device has no room
// for 64, the best of three after an untimed one); 0 where it could not be measured (no room, an error).
double host_copy_bytes_per_ms();

struct CopyRingTiming {
  double bytes_per_ms = 0;
  double extra_node_ms = 0;
  double overlap = 0;
};
// Graph DMA throughput, the time added by splitting into copy nodes, and the fraction of device work that the
// copy engine can overlap while a different buffer is in use. Zero throughput means the probe could not run.
CopyRingTiming copy_ring_timing(int chunks);

}  // namespace flyx::cuda
