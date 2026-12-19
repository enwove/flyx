// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NemoChonk's wide residual (ABI 142 HC READ and WRITE) against ops/hc/ref.h: hc_read with and without its side read,
// hc_write, and hc_write_read against the two.  Empty until the wide residual's CUDA commit (the design's U1, C14).
#include "tests/backends/cuda/op_test.cuh"

namespace flyx::optest {

void test_hc_read_write() { std::printf("hc_read_write\n"); }

}  // namespace flyx::optest
