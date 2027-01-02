// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the backend's functions in cpu_ref.cpp, vision.cpp and snapshots.cpp share.
#pragma once

#include <cstdint>
#include <string>

#include "backends/cpu_ref/model.h"
#include "flyx/backend_abi.h"

namespace flyx::backends::cpu_ref {

// Keeps `msg` as the thread's last error (flyx_backend_api::last_error); -1.
int fail(const std::string& msg);

// A plan of the vision encoder's blocks, the stem first.
int lower_vision(RefModel* m, const flyx_program& prog, flyx_plan** out);

// The most patches of one image encode_vision encodes: any number (host memory), or the option vision_room's.
int vision_room(flyx_plan* bp, int32_t* out_patches);

int encode_vision(flyx_plan* bp, const flyx_vision_input* in, float* out_embeds, int32_t out_cap_rows,
                  int32_t* out_rows);

int snapshot_bytes(flyx_seq* bs, int32_t c, int32_t begin, uint64_t* out);

int snapshot_save(flyx_seq* bs, int32_t c, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes);

int snapshot_load(flyx_seq* bs, const flyx_host_pieces* src, uint64_t bytes, int32_t anchor);

}  // namespace flyx::backends::cpu_ref
