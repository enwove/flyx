// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

namespace flyx::plan {

// Owner policy, also read by tools/plan_calibrate.py for replay.
inline constexpr double kRequestObservationWeight = 0.3;
inline constexpr double kChooserLatencySlack = 0.05;
inline constexpr double kPlanMinimumGain = 0.02;
inline constexpr double kSwitchRepayment = 3.0;

}  // namespace flyx::plan
