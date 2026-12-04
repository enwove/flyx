// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/file_fit.h"

#include <algorithm>

#include "core/interfaces/options.h"

namespace flyx::plan {

FileFit fit_file(const FileBytes& file, const FitRoom& room) {
  FileFit out;
  const uint64_t table = std::min(file.table, file.total);
  const uint64_t weights = file.total - table;
  // The weights on the GPU as far as its budget goes, the rest offloaded to host memory (the elastic load's split).
  out.gpu_bytes = std::min(weights, room.gpu);
  const uint64_t offloaded = weights - out.gpu_bytes;
  if (offloaded > room.host) {
    out.host_bytes = offloaded;
    out.kind = FileFitKind::kTooBig;
    return out;
  }
  out.host_bytes = offloaded;
  out.kind = offloaded ? FileFitKind::kHost : FileFitKind::kGpu;
  if (!table) return out;
  if (!offloaded && table <= room.gpu - out.gpu_bytes) {  // the whole file on the GPU
    out.ple_placement = FLYX_PLE_GPU;
    out.gpu_bytes += table;
    return out;
  }
  // The table takes the host memory the offloaded weights leave (the backends' order), else stays mapped from the
  // file; read from the file, it always has the disk.
  out.ple_placement = interfaces::host_ple_placement(table, /*file_backed=*/true, room.host - offloaded,
                                                     room.ple_hot_bytes);
  const uint64_t on_host = interfaces::ple_host_bytes(out.ple_placement, table, room.ple_hot_bytes);
  out.host_bytes += on_host;
  out.disk_bytes = table - on_host;
  return out;
}

const char* fit_name(FileFitKind kind) {
  switch (kind) {
    case FileFitKind::kGpu: return "gpu";
    case FileFitKind::kHost: return "host";
    case FileFitKind::kTooBig: break;
  }
  return "too_big";
}

}  // namespace flyx::plan
