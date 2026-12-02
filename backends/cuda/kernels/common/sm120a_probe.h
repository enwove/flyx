// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure probe sequence for sm_120a-only TMA Q8_0 GEMM kernels: requires strictly CC 12.0 (120a-real SASS has no
// minor-version forward compatibility) and always clears sticky CUDA errors after probing attributes or setting dynamic
// shared memory.
#pragma once

namespace flyx::cuda {

template <class HasEncode, class GetAttr, class SetSmem, class ClearErr>
inline bool gemm_q8_0_tma_probe_ok(int major, int minor, HasEncode&& has_encode, GetAttr&& get_attr,
                                   SetSmem&& set_smem, ClearErr&& clear_err) {
  if (major != 12 || minor != 0 || !has_encode()) return false;
  auto prep = [&](int idx) {
    const bool image = get_attr(idx);
    clear_err();
    if (!image) return false;
    const bool ok = set_smem(idx);
    if (!ok) clear_err();
    return ok;
  };
  return prep(0) && prep(1);
}

}  // namespace flyx::cuda
