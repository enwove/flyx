// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The version this build is of: pure CMake project version ("X.Y.Z") on clean tagged releases or outside git, and
// SemVer build metadata ("X.Y.Z+<shortsha>" or "X.Y.Z+<shortsha>-dirty") on development builds. Generated at build
// time into flyx_version.h as FLYX_BUILD_VERSION; FLYX_VERSION stays pure "X.Y.Z" for Windows resources (flyx.rc).
// `flyx --version` prints kVersion and the server's telemetry carries it, for a bug report to name.
#pragma once

#include "flyx_version.h"

#ifndef FLYX_BUILD_VERSION
#ifdef FLYX_VERSION
#define FLYX_BUILD_VERSION FLYX_VERSION
#else
#define FLYX_BUILD_VERSION "unknown"
#endif
#endif

namespace flyx::apps {

inline constexpr const char* kVersion = FLYX_BUILD_VERSION;

}  // namespace flyx::apps
