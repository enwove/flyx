// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Whether a model file not yet fetched loads on this machine, from what a listing knows of it: its bytes, and of
// them a table the load reads from the file (a PLE / n-gram table: Qwen4's per_layer_token_embd, found by its split
// file's header).  Each part is counted where a load with default options puts it: the weights on the GPU as far as
// its budget goes beside the least runtime the load keeps there (interfaces::device_runtime_floor, the CUDA backend's
// min_runtime_bytes) and the rest in host memory (the elastic load's split: experts and dense layers stream from there);
// the table in the host memory the split's offloaded weights leave, else mapped from the disk
// (interfaces::host_ple_placement, the backends' own choice).  The context, drafter and projector are sized by the load
// itself; this says only whether the weights have a place.
//
// Where page-locked memory is capped (Windows: WDDM lends a process about half the RAM, interfaces::pinned_left), the
// offloaded weights must fit it too: the load maps the cold experts' host pages there (plan_offload), and past it falls
// back to the CPU path, which keeps a second, pageable copy of them beside its planes and so needs about twice those
// bytes, more than its host guard (kCpuPathHostShare of the host room) allows once they pass half the RAM.  So past the
// page-locked room the file does not load (Qwen4-35B-A3B UD-Q6_K and up on 16 GB + 32 GB, as the load fails there),
// and the table gets only what the expert pages leave (bind.cpp's order).  The listing knows a file's bytes, not its
// layers, so it does not model that past the page-locked room a layer the CPU path does not compute (gpt-oss's) keeps
// every expert on the GPU.  The listing's offloaded bytes are a lower bound: the load also keeps its runtime and
// context on the GPU, which moves a few more experts to the host.
#pragma once

#include <cstdint>

#include "core/os/os.h"
#include "core/plan/host_keep.h"

namespace flyx::plan {

struct FileBytes {
  uint64_t total = 0;  // every part of the file
  uint64_t table = 0;  // of them, a table the load reads from the file (0: none known)
  // Of them, the largest part whose header was not read (0: none): the table, where no part read holds it, or weights.
  uint64_t maybe_table = 0;
};

struct FitRoom {
  uint64_t gpu = 0;   // the GPU memory a model may take (the planner's budget; 0: no GPU)
  uint64_t host = 0;  // the host memory a load may take (ple_host_room)
  uint64_t ple_hot_bytes = 0;  // EngineOptions::ple_hot_bytes: a table too large for the host keeps these rows there
  uint64_t pinned = UINT64_MAX;  // the page-locked memory a load may pin (interfaces::pinned_left; UINT64_MAX: no cap)
};

enum class FileFitKind {
  kGpu,     // the weights fit the GPU (the table there too, or beside them in host memory or on disk)
  kHost,    // the GPU takes what it can, host memory the rest
  kTooBig,  // the weights the GPU leaves do not fit in host memory, or past the page-locked memory (`past_pinned`)
  // A part not read decides it: one kind as weights, another as the table (the figures count it as weights).  More
  // of a file as its table never fits it worse, so the largest such part as the table bounds every reading.
  kUnknown,
};

struct FileFit {
  FileFitKind kind = FileFitKind::kTooBig;
  uint64_t gpu_bytes = 0, host_bytes = 0, disk_bytes = 0;  // where the file's bytes go
  int ple_placement = 0;                                   // FLYX_PLE_* of the table; FLYX_PLE_AUTO (0) without one
  bool past_pinned = false;  // too big because the offloaded weights pass the page-locked memory, not the host's
};

FileFit fit_file(const FileBytes& file, const FitRoom& room);

// Where --ple auto keeps a table the load can read from its file, decided before the backend opens: whole in host
// memory (FLYX_PLE_HOST) where `room`'s host memory and page-locked memory both hold it beside every weight and
// `host_kv`, the host memory the K/V may take after the open, else read from its file (FLYX_PLE_DISK), as it always is
// where `host_kv` is UINT64_MAX (K/V that takes what the load leaves).  The open settles how much of the weights the
// GPU keeps, and a context's K/V there moves weights off it, so every weight counts here: fit_file's placement of the
// table with no GPU (`room.gpu` is not read).
int auto_table_placement(const FileBytes& file, const FitRoom& room, uint64_t host_kv);

// The host memory the next load may take (ple_host_room on `mem`), with what the model served holds
// there and a switch gives back (`served_host`: its offloaded weights, its table, its sessions' host leases) counted as
// available: a switch retires the served model before the next one opens, as the GPU's ledger budget counts it gone.
uint64_t host_room_after_switch(os::HostMemory mem, uint64_t served_host, uint64_t reserved, int64_t ram_reserve,
                                const HostKeepProfile& profile);
const char* fit_name(FileFitKind kind);  // "gpu", "host", "too_big", "unknown"

}  // namespace flyx::plan
