// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The workspaces an open backend would state for a generated manifest (core/exec/step_workspaces.h), for planner tests
// that have none: every prefill layer step's, `base` bytes and `row` more a row.
#pragma once

#include <cstdint>

#include "core/interfaces/resource_manifest.h"

namespace flyx::test {

inline void state_layer_workspaces(interfaces::ResourceManifest* m, uint64_t base, uint64_t row) {
  for (interfaces::ResourceStep& st : m->steps)
    if (st.phase == interfaces::ManifestPhase::prefill && st.kind == interfaces::StepKind::layer)
      st.workspace_bytes = base + row * uint64_t(st.rows);
}

}  // namespace flyx::test
