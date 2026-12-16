// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Centralized engine logging to stderr so CLI, server, and stderr capture keep identical output.
#pragma once

#include <string_view>

namespace flyx::log {

enum class Level { kInfo, kWarn, kError };

// Emits a single log line (without trailing newline) to stderr.
void write(Level level, std::string_view message);

#if defined(__GNUC__) || defined(__clang__)
#define FLYX_PRINTF_FMT(fmt_idx, arg_idx) __attribute__((format(printf, fmt_idx, arg_idx)))
#else
#define FLYX_PRINTF_FMT(fmt_idx, arg_idx)
#endif

void info(const char* fmt, ...) FLYX_PRINTF_FMT(1, 2);
void warn(const char* fmt, ...) FLYX_PRINTF_FMT(1, 2);
void error(const char* fmt, ...) FLYX_PRINTF_FMT(1, 2);

#undef FLYX_PRINTF_FMT

}  // namespace flyx::log
