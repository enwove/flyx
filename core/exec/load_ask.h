// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a load asks of its backend beside EngineOptions' own words: the options that name a mode, parsed, and the
// backend's options without those the engine reads itself (core/exec/engine.cpp, engine_load.cpp).
#pragma once

#include <string>

#include "core/exec/engine.h"
#include "core/interfaces/options.h"

namespace flyx {

struct Engine::LoadAsk {
  interfaces::VisionDeviceMode vision_device = interfaces::VisionDeviceMode::kDisk;
  interfaces::VisionQuantMode vision_quant = interfaces::VisionQuantMode::kQ8;
  interfaces::DraftWeightsMode draft_weights = interfaces::DraftWeightsMode::kAuto;
  interfaces::KvMethodSpec kv_method;
  std::string backend_options;
  bool read_ahead = false;  // the file is read into the OS's page cache while the load runs
  // Every session reads its context through the low-bit copy.
  bool reads_copy() const { return kv_method.kind == interfaces::KvMethodKind::kStrata; }
};

}  // namespace flyx
