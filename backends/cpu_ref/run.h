// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A plan's nodes run in order over a sequence.
#pragma once

#include "backends/cpu_ref/model.h"
#include "backends/cpu_ref/sequence.h"

namespace flyx::backends::cpu_ref {

void run_nodes(RefPlan* p, RefSeq* s);

// Serial oracle for tree verification. Each root-to-node path uses the same committed recurrent slot and
// prefix K/V. Replaying the winner last leaves precisely its K/V and fold inputs available for commit/rewind.
void verify_given_tree(RefPlan* plan, RefSeq* s);

}  // namespace flyx::backends::cpu_ref
