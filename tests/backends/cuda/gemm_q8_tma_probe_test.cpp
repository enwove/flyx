// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for gemm_q8_0_tma_probe_ok: sm_121 (CC 12.x minor != 0) rejection and sticky CUDA error clearing.
#include "backends/cuda/kernels/common/sm120a_probe.h"
#include "tests/common/check.h"

using flyx::cuda::gemm_q8_0_tma_probe_ok;
using flyx::test::check;

int main() {
  // CC 12.1 (sm_121 / GB10): 120a-real SASS is strictly 12.0, so probe must return false without probing kernels or
  // leaving a sticky error.
  {
    int sticky = 0;
    int probed = 0;
    const bool ok = gemm_q8_0_tma_probe_ok(
        12, 1, [] { return true; },
        [&](int) {
          ++probed;
          sticky = 209;  // cudaErrorNoKernelImageForDevice
          return false;
        },
        [&](int) {
          ++probed;
          sticky = 209;
          return false;
        },
        [&] { sticky = 0; });
    check(!ok, "CC 12.1 rejects sm_120a TMA kernel");
    check(probed == 0, "CC 12.1 does not probe kernel attributes");
    check(sticky == 0, "CC 12.1 leaves no sticky CUDA error");
  }

  // CC 12.0 with missing kernel image on cudaFuncGetAttributes: must return false and clear sticky error.
  {
    int sticky = 0;
    int set_calls = 0;
    const bool ok = gemm_q8_0_tma_probe_ok(
        12, 0, [] { return true; },
        [&](int) {
          sticky = 209;
          return false;
        },
        [&](int) {
          ++set_calls;
          return true;
        },
        [&] { sticky = 0; });
    check(!ok, "missing kernel image returns false");
    check(set_calls == 0, "skips cudaFuncSetAttribute when image is absent");
    check(sticky == 0, "clears sticky CUDA error after cudaFuncGetAttributes failure");
  }

  // CC 12.0 with cudaFuncSetAttribute failing on the second variant: must return false and clear sticky error.
  {
    int sticky = 0;
    const bool ok = gemm_q8_0_tma_probe_ok(
        12, 0, [] { return true; }, [](int) { return true; },
        [&](int idx) {
          if (idx == 1) {
            sticky = 1;
            return false;
          }
          return true;
        },
        [&] { sticky = 0; });
    check(!ok, "cudaFuncSetAttribute failure returns false");
    check(sticky == 0, "clears sticky CUDA error after cudaFuncSetAttribute failure");
  }

  // CC 12.0 happy path.
  {
    int sticky = 0;
    int attrs = 0, sets = 0;
    const bool ok = gemm_q8_0_tma_probe_ok(
        12, 0, [] { return true; },
        [&](int) {
          ++attrs;
          return true;
        },
        [&](int) {
          ++sets;
          return true;
        },
        [&] { sticky = 0; });
    check(ok, "CC 12.0 with valid image and shared memory succeeds");
    check(attrs == 2, "probes attributes for both kernel variants");
    check(sets == 2, "sets dynamic shared memory for both kernel variants");
    check(sticky == 0, "happy path leaves no sticky CUDA error");
  }

  return flyx::test::finish("gemm_q8_tma_probe_test");
}
