// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// flyx dry-run MODEL [options]: metadata-only (zero-GPU, zero-weight-read) ModelTree + UnifiedPlanner JSON export
// consumed by tools/plan_viz.py to render interactive ModelTree & space-time profiling reports.
#pragma once

namespace flyx::dry_run {

// Entry point for `flyx dry-run ...` (argv[1] is "dry-run").
int run(int argc, char** argv);

}  // namespace flyx::dry_run
