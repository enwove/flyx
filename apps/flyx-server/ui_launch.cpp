// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/flyx-server/ui_launch.h"

#include <atomic>

#include "core/os/env.h"
#include "core/os/os.h"

namespace flyx::server {

namespace {

std::atomic<bool> g_builtin_ui_enabled{false};

std::string trim_trailing_slash(std::string_view url) {
  while (!url.empty() && url.back() == '/') url.remove_suffix(1);
  return std::string(url);
}

}  // namespace

void set_builtin_ui_enabled(bool enabled) { g_builtin_ui_enabled.store(enabled, std::memory_order_release); }

bool builtin_ui_enabled() { return g_builtin_ui_enabled.load(std::memory_order_acquire); }

bool parse_ui_mode(std::string_view s, UiMode* out) {
  UiMode m{};
  if (s == "auto") m = UiMode::Auto;
  else if (s == "native") m = UiMode::Native;
  else if (s == "none") m = UiMode::None;
  else return false;
  if (out) *out = m;
  return true;
}

UiLaunchDeps default_ui_launch_deps() {
  return UiLaunchDeps{
      [](const std::string& name) { return os::find_executable(name); },
      []() { return os::has_desktop_session(); },
      [](const std::string& exe_path, const std::vector<std::string>& args,
         const std::vector<std::pair<std::string, std::string>>& env_overrides,
         const std::vector<std::string>& env_unset, std::string* err) {
        return os::spawn_gui_detached(exe_path, args, env_overrides, env_unset, err);
      },
      builtin_ui_enabled(),
      []() { return os::executable_path(); },
  };
}

UiLaunchResult launch_ui(UiMode mode, std::string_view base_url, std::string_view api_key, const UiLaunchDeps& deps) {
  if (mode == UiMode::None) return {UiLaunchOutcome::kSkipped, {}};

  const UiLaunchDeps defaults = default_ui_launch_deps();
  const auto& find_exe = deps.find_executable ? deps.find_executable : defaults.find_executable;
  const auto& has_desktop = deps.has_desktop_session ? deps.has_desktop_session : defaults.has_desktop_session;
  const auto& spawn_gui = deps.spawn_gui_detached ? deps.spawn_gui_detached : defaults.spawn_gui_detached;
  const bool use_builtin = deps.builtin_ui.value_or(builtin_ui_enabled());
  const auto& cur_exe = deps.current_executable ? deps.current_executable : defaults.current_executable;

  const std::string base = trim_trailing_slash(base_url);
  if (!has_desktop()) {
    return {UiLaunchOutcome::kUnavailable,
            "no desktop session here to launch " + std::string(kUiExecutableName) +
                " (an SSH session or no display): server listening at " + base};
  }
  std::string exe;
  std::vector<std::string> args;
  if (use_builtin) {
    exe = cur_exe();
    if (!exe.empty()) {
      args = {"ui", "--url", base};
    }
  }
  if (exe.empty()) {
    exe = find_exe(kUiExecutableName);
    if (exe.empty()) {
      return {UiLaunchOutcome::kUnavailable,
              std::string(kUiExecutableName) + " was not found beside flyx or on PATH: server listening at " + base};
    }
    args = {"--url", base};
  }
  std::vector<std::pair<std::string, std::string>> env_overrides;
  std::vector<std::string> env_unset;
  if (!api_key.empty()) {
    env_overrides.emplace_back(env::kUiApiKey, std::string(api_key));
  } else {
    env_unset = {env::kUiApiKey, env::kApiKey, env::kKeyAlias};
  }
  std::string spawn_err;
  if (spawn_gui(exe, args, env_overrides, env_unset, &spawn_err)) {
    return {UiLaunchOutcome::kOpenedNative, "opened " + std::string(kUiExecutableName) + " for " + base};
  }
  return {UiLaunchOutcome::kUnavailable,
          "could not start " + std::string(kUiExecutableName) + " (" +
              (spawn_err.empty() ? "spawn failed" : spawn_err) + "): server listening at " + base};
}

}  // namespace flyx::server
