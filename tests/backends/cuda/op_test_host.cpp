// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the kernel tests ask of the host through core/os (a CUDA translation unit includes no core header).
#include "core/os/os.h"

namespace flyx::optest {

// Whether a Linux process's GPU is a Windows host's (WSL2): its work is scheduled under WDDM there, as a Windows
// display device's is.
bool windows_hosts_gpu() { return flyx::os::gpu_memory_paged(); }

}  // namespace flyx::optest
