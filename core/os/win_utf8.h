// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// UTF-8 <-> UTF-16 conversions shared by the Windows OS, HTTP, and server implementations.
#pragma once

#include <string>
#include <string_view>

namespace flyx::os::win {

std::wstring to_wide(std::string_view s);
std::string to_utf8(std::wstring_view w);

}  // namespace flyx::os::win
