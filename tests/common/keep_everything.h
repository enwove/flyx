// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The same placement for every object of a manifest, for tests that walk or publish a manifest without a solve.
#pragma once

#include "core/plan/resource_walk.h"

namespace flyx::test {

inline plan::WalkPlan keep_everything(const interfaces::ResourceManifest& m,
                                      plan::Keep how = plan::Keep::resident) {
  plan::WalkPlan p;
  p.keep.assign(m.objects.size(), how);
  return p;
}

// A prompt's manifest as a round states it: its steps run in the session's own buffers.
inline interfaces::ResourceManifest without_workspaces(interfaces::ResourceManifest m) {
  for (auto& s : m.steps) s.workspace_bytes = 0;
  return m;
}

}  // namespace flyx::test
