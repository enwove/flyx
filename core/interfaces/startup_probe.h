// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

namespace flyx::interfaces {

// Internal ABI-90 startup stage request for one resident greedy graph at
// context_pos. Uses the existing request and timing result layouts.
inline constexpr int startup_decode_graph = -7;

}  // namespace flyx::interfaces
