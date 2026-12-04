// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Whether a model file not yet fetched loads on this machine, from what a listing knows of it: its bytes, and of
// them a table the load reads from the file (a PLE / n-gram table: Qwen4's per_layer_token_embd, found by its split
// file's header).  Each part is counted where a load with default options puts it: the weights on the GPU as far as
// its budget goes and the rest in host memory (the elastic load's split: experts and dense layers stream from there);
// the table in the host memory the split's offloaded weights leave, else mapped from the disk
// (interfaces::host_ple_placement, the backends' own choice).  The context, drafter and projector are sized by the load
// itself; this says only whether the weights have a place.
#pragma once

#include <cstdint>

#include "core/os/os.h"
#include "core/plan/host_keep.h"

namespace flyx::plan {

struct FileBytes {
  uint64_t total = 0;  // every part of the file
  uint64_t table = 0;  // of them, a table the load reads from the file (0: none known)
};

struct FitRoom {
  uint64_t gpu = 0;   // the GPU memory a model may take (the planner's budget; 0: no GPU)
  uint64_t host = 0;  // the host memory a load may take (ResidencyFitter::ple_host_room)
  uint64_t ple_hot_bytes = 0;  // EngineOptions::ple_hot_bytes: a table too large for the host keeps these rows there
};

enum class FileFitKind {
  kGpu,     // the weights fit the GPU (the table there too, or beside them in host memory or on disk)
  kHost,    // the GPU takes what it can, host memory the rest
  kTooBig,  // the weights the GPU leaves do not fit in host memory either
};

struct FileFit {
  FileFitKind kind = FileFitKind::kTooBig;
  uint64_t gpu_bytes = 0, host_bytes = 0, disk_bytes = 0;  // where the file's bytes go
  int ple_placement = 0;                                   // FLYX_PLE_* of the table; FLYX_PLE_AUTO (0) without one
};

FileFit fit_file(const FileBytes& file, const FitRoom& room);

// The host memory the next load may take (ResidencyFitter::ple_host_room on `mem`), with what the model served holds
// there and a switch gives back (`served_host`: its offloaded weights, its table, its sessions' host leases) counted as
// available: a switch retires the served model before the next one opens, as the GPU's ledger budget counts it gone.
uint64_t host_room_after_switch(os::HostMemory mem, uint64_t served_host, uint64_t reserved, int64_t ram_reserve,
                                const HostKeepProfile& profile);
const char* fit_name(FileFitKind kind);  // "gpu", "host", "too_big"

}  // namespace flyx::plan
