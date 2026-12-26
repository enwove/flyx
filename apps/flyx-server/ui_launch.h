// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Dashboard UI selection and launch policy for `flyx serve`: native CPUI console (flyx-ui) vs browser dashboard.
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
  Web,
  None,
};

// Parses "auto", "native", "web", or "none".
bool parse_ui_mode(std::string_view s, UiMode* out);

enum class UiLaunchOutcome {
  kSkipped,
  kOpenedNative,
  kOpenedWeb,
  kUnavailable,
};

struct UiLaunchResult {
  UiLaunchOutcome outcome = UiLaunchOutcome::kSkipped;
  std::string notice;

  bool opened() const {
    return outcome == UiLaunchOutcome::kOpenedNative || outcome == UiLaunchOutcome::kOpenedWeb;
  }
};

// Injectable OS hooks for unit testing launch_ui() without touching desktop sessions or spawning real processes.
struct UiLaunchDeps {
  std::function<std::string(const std::string& name)> find_executable;
  std::function<bool()> has_desktop_session;
  std::function<bool(const std::string& exe_path, const std::vector<std::string>& args,
                     const std::vector<std::pair<std::string, std::string>>& env_overrides,
                     const std::vector<std::string>& env_unset, std::string* err)>
      spawn_gui_detached;
  std::function<bool(const std::string& url)> open_url;
};

UiLaunchDeps default_ui_launch_deps();

// Constructs the browser dashboard URL (`<base>/`, plus `#key=...` fragment when keyed).
std::string dashboard_browser_url(const std::string& local_url, const std::string& api_key);

// Launches the dashboard UI according to `mode`:
// - None: launches nothing.
// - Web: opens the browser dashboard URL (`#key=...` if keyed).
// - Native: requires a desktop session and `flyx-ui`; passes `--url <base>` in argv and FLYX_UI_API_KEY only in the
//   environment (stripping auth env vars when `api_key` is empty). Never silently opens a browser.
// - Auto: launches native `flyx-ui` when a desktop session and executable are available; otherwise falls back to
//   opening the browser when `has_browser_fallback` is true.
UiLaunchResult launch_ui(UiMode mode, const std::string& local_url, const std::string& api_key,
                         bool has_browser_fallback = true, const UiLaunchDeps* deps = nullptr);

}  // namespace flyx::server
