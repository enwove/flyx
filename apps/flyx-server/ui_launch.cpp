// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "apps/flyx-server/ui_launch.h"

#include "core/os/env.h"
#include "core/os/os.h"
#include "httplib/httplib.h"

namespace flyx::server {

namespace {

std::string trim_trailing_slash(std::string url) {
  while (!url.empty() && url.back() == '/') url.pop_back();
  return url;
}

}  // namespace

bool parse_ui_mode(std::string_view s, UiMode* out) {
  UiMode m{};
  if (s == "auto") m = UiMode::Auto;
  else if (s == "native") m = UiMode::Native;
  else if (s == "web") m = UiMode::Web;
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
      [](const std::string& url) { return os::open_url(url); },
  };
}

std::string dashboard_browser_url(const std::string& local_url, const std::string& api_key) {
  const std::string page = trim_trailing_slash(local_url) + "/";
  if (api_key.empty()) return page;
  return page + "#key=" + httplib::detail::encode_query_param(api_key);
}

UiLaunchResult launch_ui(UiMode mode, const std::string& local_url, const std::string& api_key,
                         bool has_browser_fallback, const UiLaunchDeps* deps) {
  if (mode == UiMode::None) return {UiLaunchOutcome::kSkipped, {}};

  const UiLaunchDeps defaults = default_ui_launch_deps();
  const auto& find_exe = (deps && deps->find_executable) ? deps->find_executable : defaults.find_executable;
  const auto& has_desktop =
      (deps && deps->has_desktop_session) ? deps->has_desktop_session : defaults.has_desktop_session;
  const auto& spawn_gui =
      (deps && deps->spawn_gui_detached) ? deps->spawn_gui_detached : defaults.spawn_gui_detached;
  const auto& open_browser = (deps && deps->open_url) ? deps->open_url : defaults.open_url;

  const std::string base = trim_trailing_slash(local_url);
  const std::string page = base + "/";
  const std::string browser_url = dashboard_browser_url(base, api_key);

  if (mode == UiMode::Web) {
    if (open_browser(browser_url)) return {UiLaunchOutcome::kOpenedWeb, "opened " + page + " in the browser"};
    return {UiLaunchOutcome::kUnavailable, "no browser here: open " + page + " in a browser"};
  }

  auto try_native = [&](std::string* why_not) -> bool {
    if (!has_desktop()) {
      if (why_not) {
        *why_not = "no desktop session here to launch " + std::string(kUiExecutableName) +
                   " (an SSH session or no display): open " + page + " in a browser";
      }
      return false;
    }
    const std::string exe = find_exe(kUiExecutableName);
    if (exe.empty()) {
      if (why_not) {
        *why_not = std::string(kUiExecutableName) +
                   " was not found beside flyx or on PATH (use --ui web to open the browser dashboard at " + page + ")";
      }
      return false;
    }
    const std::vector<std::string> args{"--url", base};
    std::vector<std::pair<std::string, std::string>> env_overrides;
    std::vector<std::string> env_unset;
    if (!api_key.empty()) {
      env_overrides.emplace_back(env::kUiApiKey, api_key);
    } else {
      env_unset = {env::kUiApiKey, env::kApiKey, env::kKeyAlias};
    }
    std::string spawn_err;
    if (spawn_gui(exe, args, env_overrides, env_unset, &spawn_err)) return true;
    if (why_not) {
      *why_not = "could not start " + std::string(kUiExecutableName) + " (" +
                 (spawn_err.empty() ? "spawn failed" : spawn_err) + "): open " + page + " in a browser";
    }
    return false;
  };

  std::string native_err;
  if (try_native(&native_err)) {
    return {UiLaunchOutcome::kOpenedNative, "opened " + std::string(kUiExecutableName) + " for " + base};
  }

  if (mode == UiMode::Native || !has_browser_fallback) {
    return {UiLaunchOutcome::kUnavailable, native_err};
  }

  if (open_browser(browser_url)) {
    return {UiLaunchOutcome::kOpenedWeb, "opened " + page + " in the browser"};
  }
  return {UiLaunchOutcome::kUnavailable, "no desktop here: open " + page + " in a browser"};
}

}  // namespace flyx::server
