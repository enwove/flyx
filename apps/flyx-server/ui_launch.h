// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Native CPUI console (flyx-ui) selection and launch policy for `flyx serve`.
#pragma once

#include <functional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace flyx::server {

inline constexpr const char* kUiExecutableName = "flyx-ui";

enum class UiMode {
  Auto,
  Native,
  None,
};

// Parses "auto", "native", or "none".
bool parse_ui_mode(std::string_view s, UiMode* out);

enum class UiLaunchOutcome {
  kSkipped,
  kOpenedNative,
  kUnavailable,
};

struct UiLaunchResult {
  UiLaunchOutcome outcome = UiLaunchOutcome::kSkipped;
  std::string notice;

  bool opened() const { return outcome == UiLaunchOutcome::kOpenedNative; }
};

// Injectable OS hooks for unit testing launch_ui() without touching desktop sessions or spawning real processes.
struct UiLaunchDeps {
  std::function<std::string(const std::string& name)> find_executable;
  std::function<bool()> has_desktop_session;
  std::function<bool(const std::string& exe_path, const std::vector<std::string>& args,
                     const std::vector<std::pair<std::string, std::string>>& env_overrides,
                     const std::vector<std::string>& env_unset, std::string* err)>
      spawn_gui_detached;
};

UiLaunchDeps default_ui_launch_deps();

// Launches the native CPUI console (`flyx-ui`) according to `mode`:
// - None: launches nothing.
// - Auto / Native: requires a desktop session and `flyx-ui`; passes `--url <base>` in argv and FLYX_UI_API_KEY only
//   in the environment (stripping auth env vars when `api_key` is empty).
UiLaunchResult launch_ui(UiMode mode, std::string_view base_url, std::string_view api_key,
                         const UiLaunchDeps& deps = default_ui_launch_deps());

}  // namespace flyx::server
