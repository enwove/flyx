// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/file_fit.h"

#include <algorithm>

#include "core/interfaces/options.h"

namespace flyx::plan {

FileFit fit_file(const FileBytes& file, const FitRoom& room) {
  if (file.maybe_table && !file.table) {  // a file holds one table: where a part read holds it, the rest are weights
    FileFit as_weights = fit_file({file.total, 0, 0}, room);
    if (fit_file({file.total, file.maybe_table, 0}, room).kind != as_weights.kind)
      as_weights.kind = FileFitKind::kUnknown;
    return as_weights;
  }
  FileFit out;
  const uint64_t table = std::min(file.table, file.total);
  const uint64_t weights = file.total - table;
  // The weights on the GPU as far as its budget goes beside the least runtime the load keeps there (a floor that grows
  // with the weights: taken at the whole budget's, it holds for any part of it), the rest offloaded to host memory (the
  // elastic load's split).
  const uint64_t gpu_weights = weights <= room.gpu - std::min(room.gpu, interfaces::device_runtime_floor(weights))
                                   ? weights
                                   : room.gpu - std::min(room.gpu, interfaces::device_runtime_floor(room.gpu));
  out.gpu_bytes = std::min(weights, gpu_weights);
  const uint64_t offloaded = weights - out.gpu_bytes;
  if (offloaded > room.host || offloaded > room.pinned) {
    out.host_bytes = offloaded;
    out.kind = FileFitKind::kTooBig;
    out.past_pinned = offloaded <= room.host;
    return out;
  }
  out.host_bytes = offloaded;
  out.kind = offloaded ? FileFitKind::kHost : FileFitKind::kGpu;
  if (!table) return out;
  const uint64_t whole = weights + table;
  if (!offloaded && whole <= room.gpu - std::min(room.gpu, interfaces::device_runtime_floor(whole))) {  // all of it
    out.ple_placement = FLYX_PLE_GPU;
    out.gpu_bytes += table;
    return out;
  }
  // The table takes the host memory and the page-locked memory the offloaded weights leave (the backends' order),
  // else stays mapped from the file; read from the file, it always has the disk.
  const uint64_t pinned_left = room.pinned == UINT64_MAX ? UINT64_MAX : room.pinned - offloaded;
  out.ple_placement = interfaces::host_ple_placement(table, /*file_backed=*/true, room.host - offloaded,
                                                     room.ple_hot_bytes, pinned_left);
  const uint64_t on_host = interfaces::ple_host_bytes(out.ple_placement, table, room.ple_hot_bytes);
  out.host_bytes += on_host;
  out.disk_bytes = table - on_host;
  return out;
}

int auto_table_placement(const FileBytes& file, const FitRoom& room, uint64_t host_kv) {
  if (host_kv == UINT64_MAX) return FLYX_PLE_DISK;
  FitRoom left = room;
  left.gpu = 0;
  left.host = room.host - std::min(room.host, host_kv);
  if (room.pinned != UINT64_MAX) left.pinned = room.pinned - std::min(room.pinned, host_kv);
  return fit_file(file, left).ple_placement == FLYX_PLE_HOST ? FLYX_PLE_HOST : FLYX_PLE_DISK;
}

uint64_t host_room_after_switch(os::HostMemory mem, uint64_t served_host, uint64_t reserved, int64_t ram_reserve,
                                const HostKeepProfile& profile) {
  auto give_back = [served_host](uint64_t* available, uint64_t limit) {
    if (*available != UINT64_MAX) *available = std::min(limit, *available + std::min(served_host, limit));
  };
  give_back(&mem.available, mem.total);
  give_back(&mem.host_available, mem.host_total ? mem.host_total : mem.total);
  if (mem.cgroup.limited()) {
    give_back(&mem.cgroup.available, mem.cgroup.limit);
    give_back(&mem.cgroup.non_file_available, mem.cgroup.limit);
    give_back(&mem.cgroup.pinnable_available, mem.cgroup.limit);
  }
  return ple_host_room(mem, reserved, ram_reserve, profile);
}

const char* fit_name(FileFitKind kind) {
  switch (kind) {
    case FileFitKind::kGpu: return "gpu";
    case FileFitKind::kHost: return "host";
    case FileFitKind::kUnknown: return "unknown";
    case FileFitKind::kTooBig: break;
  }
  return "too_big";
}

}  // namespace flyx::plan
