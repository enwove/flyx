// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for `flyx serve --ui` mode parsing, native-vs-web launch policy, API key env-only hygiene, and
// sibling-before-PATH executable discovery.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "apps/flyx-server/ui_launch.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "tests/common/check.h"

namespace fs = std::filesystem;

using flyx::server::UiLaunchDeps;
using flyx::server::UiLaunchOutcome;
using flyx::server::UiLaunchResult;
using flyx::server::UiMode;
using flyx::server::dashboard_browser_url;
using flyx::server::kUiExecutableName;
using flyx::server::launch_ui;
using flyx::server::parse_ui_mode;

namespace {

struct MockUiEnv {
  bool desktop = true;
  std::string found_exe;
  bool spawn_ok = true;
  std::string spawn_err;
  bool browser_ok = true;

  int desktop_calls = 0;
  int find_calls = 0;
  std::string last_find_name;
  int spawn_calls = 0;
  std::string spawned_exe;
  std::vector<std::string> spawned_args;
  std::vector<std::pair<std::string, std::string>> spawned_env_set;
  std::vector<std::string> spawned_env_unset;
  int browser_calls = 0;
  std::string opened_url;

  UiLaunchDeps deps() {
    UiLaunchDeps d;
    d.find_executable = [this](const std::string& name) {
      ++find_calls;
      last_find_name = name;
      return found_exe;
    };
    d.has_desktop_session = [this]() {
      ++desktop_calls;
      return desktop;
    };
    d.spawn_gui_detached = [this](const std::string& exe_path, const std::vector<std::string>& args,
                                  const std::vector<std::pair<std::string, std::string>>& env_overrides,
                                  const std::vector<std::string>& env_unset, std::string* err) {
      ++spawn_calls;
      spawned_exe = exe_path;
      spawned_args = args;
      spawned_env_set = env_overrides;
      spawned_env_unset = env_unset;
      if (!spawn_ok && err) *err = spawn_err;
      return spawn_ok;
    };
    d.open_url = [this](const std::string& url) {
      ++browser_calls;
      opened_url = url;
      return browser_ok;
    };
    return d;
  }
};

bool has_string(const std::vector<std::string>& v, const std::string& needle) {
  return std::find(v.begin(), v.end(), needle) != v.end();
}

bool args_contain_substring(const std::vector<std::string>& args, const std::string& needle) {
  for (const auto& a : args) {
    if (a.find(needle) != std::string::npos) return true;
  }
  return false;
}

struct TempDir {
  fs::path path;
  TempDir() {
    std::error_code ec;
    const fs::path base = fs::temp_directory_path(ec);
    path = base / ("flyx_ui_launch_test_" + std::to_string(flyx::os::process_id()));
    fs::remove_all(path, ec);
    fs::create_directories(path, ec);
  }
  ~TempDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
};

void write_fake_exe(const fs::path& file, bool executable) {
  std::error_code ec;
  fs::create_directories(file.parent_path(), ec);
  {
    std::ofstream out(file, std::ios::binary);
    out << "#!/bin/sh\n";
  }
  const fs::perms mode = executable
                             ? (fs::perms::owner_read | fs::perms::owner_write | fs::perms::owner_exec)
                             : (fs::perms::owner_read | fs::perms::owner_write);
  fs::permissions(file, mode, fs::perm_options::replace, ec);
}

void test_parse_ui_mode() {
  UiMode mode = UiMode::None;
  check(parse_ui_mode("auto", &mode) && mode == UiMode::Auto, "parse auto");
  check(parse_ui_mode("native", &mode) && mode == UiMode::Native, "parse native");
  check(parse_ui_mode("web", &mode) && mode == UiMode::Web, "parse web");
  check(parse_ui_mode("none", &mode) && mode == UiMode::None, "parse none");
  check(parse_ui_mode("auto", nullptr), "parse accepts null out");
  check(!parse_ui_mode("invalid", nullptr), "parse rejects invalid with null out");

  mode = UiMode::Web;
  for (const char* bad : {"", "AUTO", "browser", "desktop", "gui", "off", "native "}) {
    check(!parse_ui_mode(bad, &mode), std::string("parse rejects '") + bad + "'");
    check(mode == UiMode::Web, std::string("failed parse preserves *out for '") + bad + "'");
  }
}

void test_browser_url() {
  check(dashboard_browser_url("http://127.0.0.1:8080", "") == "http://127.0.0.1:8080/",
        "browser URL without key appends slash");
  check(dashboard_browser_url("http://127.0.0.1:8080/", "") == "http://127.0.0.1:8080/",
        "browser URL normalizes trailing slash");
  const std::string keyed = dashboard_browser_url("http://127.0.0.1:8080", "k+1/2=3&4 5");
  check(keyed.starts_with("http://127.0.0.1:8080/#key="), "keyed browser URL carries #key= fragment");
  check(keyed.find(' ') == std::string::npos && keyed.find('&') == std::string::npos,
        "keyed browser URL encodes reserved query characters");
}

void test_mode_none() {
  MockUiEnv mock;
  mock.desktop = true;
  mock.found_exe = "/bin/flyx-ui";
  const UiLaunchDeps deps = mock.deps();
  const UiLaunchResult r = launch_ui(UiMode::None, "http://127.0.0.1:8080", "secret", true, &deps);
  check(r.outcome == UiLaunchOutcome::kSkipped && !r.opened() && r.notice.empty(), "none launches nothing");
  check(mock.desktop_calls == 0 && mock.find_calls == 0 && mock.spawn_calls == 0 && mock.browser_calls == 0,
        "none makes zero OS calls");
}

void test_mode_web() {
  {
    MockUiEnv mock;
    mock.found_exe = "/bin/flyx-ui";
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Web, "http://127.0.0.1:8080", "my key", true, &deps);
    check(r.outcome == UiLaunchOutcome::kOpenedWeb && r.opened(), "web opens browser");
    check(mock.find_calls == 0 && mock.spawn_calls == 0, "web ignores flyx-ui");
    check(mock.browser_calls == 1 && mock.opened_url == dashboard_browser_url("http://127.0.0.1:8080", "my key"),
          "web passes #key= URL to browser");
  }
  {
    MockUiEnv mock;
    mock.browser_ok = false;
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Web, "http://127.0.0.1:8080", "", true, &deps);
    check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(), "web reports unavailable when browser fails");
    check(r.notice.find("http://127.0.0.1:8080/") != std::string::npos, "web failure notice names URL");
  }
}

void test_mode_native() {
  // Keyed launch: key ONLY in FLYX_UI_API_KEY env, never in argv.
  {
    MockUiEnv mock;
    mock.desktop = true;
    mock.found_exe = "/opt/flyx/bin/flyx-ui";
    const UiLaunchDeps deps = mock.deps();
    const std::string secret = "super-secret-token-99";
    const UiLaunchResult r = launch_ui(UiMode::Native, "http://127.0.0.1:8080/", secret, true, &deps);
    check(r.outcome == UiLaunchOutcome::kOpenedNative && r.opened(), "native opens flyx-ui");
    check(mock.find_calls == 1 && mock.last_find_name == kUiExecutableName, "native looks up flyx-ui");
    check(mock.spawn_calls == 1 && mock.spawned_exe == "/opt/flyx/bin/flyx-ui", "native spawns resolved path");
    check(mock.browser_calls == 0, "native never calls open_url");
    check(mock.spawned_args == std::vector<std::string>{"--url", "http://127.0.0.1:8080"},
          "native passes normalized --url without trailing slash");
    check(!args_contain_substring(mock.spawned_args, secret), "API key never appears in argv");
    check(mock.spawned_env_set.size() == 1 && mock.spawned_env_set[0].first == flyx::env::kUiApiKey &&
              mock.spawned_env_set[0].second == secret,
          "API key passed via FLYX_UI_API_KEY env override");
    check(mock.spawned_env_unset.empty(), "keyed native launch does not unset FLYX_UI_API_KEY");
  }
  // Unauthenticated launch: strips FLYX_UI_API_KEY, FLYX_API_KEY, and FLYX_KEY from child env.
  {
    MockUiEnv mock;
    mock.desktop = true;
    mock.found_exe = "/opt/flyx/bin/flyx-ui";
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Native, "http://127.0.0.1:8080", "", true, &deps);
    check(r.outcome == UiLaunchOutcome::kOpenedNative, "unauthenticated native opens flyx-ui");
    check(mock.spawned_env_set.empty(), "unauthenticated native sets no env overrides");
    check(has_string(mock.spawned_env_unset, flyx::env::kUiApiKey), "unauthenticated native strips FLYX_UI_API_KEY");
    check(has_string(mock.spawned_env_unset, flyx::env::kApiKey), "unauthenticated native strips FLYX_API_KEY");
    check(has_string(mock.spawned_env_unset, flyx::env::kKeyAlias), "unauthenticated native strips FLYX_KEY");
  }
  // Missing executable: MUST NOT fall back to browser even when has_browser_fallback is true.
  {
    MockUiEnv mock;
    mock.desktop = true;
    mock.found_exe = "";
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Native, "http://127.0.0.1:8080", "", true, &deps);
    check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(), "native unavailable when flyx-ui missing");
    check(mock.spawn_calls == 0 && mock.browser_calls == 0, "native does not silently open browser when missing");
    check(r.notice.find("flyx-ui") != std::string::npos && r.notice.find("--ui web") != std::string::npos,
          "missing flyx-ui notice gives actionable guidance");
  }
  // Headless / SSH: MUST NOT search, spawn, or open browser.
  {
    MockUiEnv mock;
    mock.desktop = false;
    mock.found_exe = "/opt/flyx/bin/flyx-ui";
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Native, "http://127.0.0.1:8080", "", true, &deps);
    check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(), "native unavailable without desktop session");
    check(mock.find_calls == 0 && mock.spawn_calls == 0 && mock.browser_calls == 0,
          "headless native skips find, spawn, and browser");
  }
  // Spawn failure: MUST NOT fall back to browser.
  {
    MockUiEnv mock;
    mock.desktop = true;
    mock.found_exe = "/opt/flyx/bin/flyx-ui";
    mock.spawn_ok = false;
    mock.spawn_err = "permission denied";
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Native, "http://127.0.0.1:8080", "", true, &deps);
    check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(), "native reports spawn failure");
    check(mock.browser_calls == 0, "native spawn failure does not silently open browser");
    check(r.notice.find("permission denied") != std::string::npos, "native spawn failure notice includes OS error");
  }
}

void test_mode_auto() {
  // Desktop + flyx-ui installed -> native (no browser).
  {
    MockUiEnv mock;
    mock.desktop = true;
    mock.found_exe = "/opt/flyx/bin/flyx-ui";
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Auto, "http://127.0.0.1:8080", "k123", true, &deps);
    check(r.outcome == UiLaunchOutcome::kOpenedNative && r.opened(), "auto prefers native when available");
    check(mock.spawn_calls == 1 && mock.browser_calls == 0, "auto skips browser after native succeeds");
    check(!args_contain_substring(mock.spawned_args, "k123"), "auto native launch never leaks key in argv");
    check(mock.spawned_env_set.size() == 1 && mock.spawned_env_set[0].first == flyx::env::kUiApiKey &&
              mock.spawned_env_set[0].second == "k123",
          "auto native launch passes FLYX_UI_API_KEY via env");
  }
  // Desktop + flyx-ui missing + fallback allowed -> browser.
  {
    MockUiEnv mock;
    mock.desktop = true;
    mock.found_exe = "";
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Auto, "http://127.0.0.1:8080", "k123", true, &deps);
    check(r.outcome == UiLaunchOutcome::kOpenedWeb && r.opened(), "auto falls back to browser when flyx-ui missing");
    check(mock.spawn_calls == 0 && mock.browser_calls == 1, "auto calls open_url on fallback");
    check(mock.opened_url == dashboard_browser_url("http://127.0.0.1:8080", "k123"),
          "auto browser fallback passes keyed URL");
  }
  // Desktop + flyx-ui missing + fallback disabled -> unavailable (no browser).
  {
    MockUiEnv mock;
    mock.desktop = true;
    mock.found_exe = "";
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Auto, "http://127.0.0.1:8080", "", false, &deps);
    check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(),
          "auto without browser fallback returns unavailable");
    check(mock.browser_calls == 0, "auto respects has_browser_fallback=false");
  }
  // Desktop + flyx-ui spawn fails -> browser fallback.
  {
    MockUiEnv mock;
    mock.desktop = true;
    mock.found_exe = "/opt/flyx/bin/flyx-ui";
    mock.spawn_ok = false;
    mock.spawn_err = "exec format error";
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Auto, "http://127.0.0.1:8080", "", true, &deps);
    check(r.outcome == UiLaunchOutcome::kOpenedWeb && mock.spawn_calls == 1 && mock.browser_calls == 1,
          "auto falls back to browser when native spawn fails");
  }
  // Headless for native GUI (e.g. WSL without WSLg) where browser opener succeeds (explorer.exe).
  {
    MockUiEnv mock;
    mock.desktop = false;
    mock.found_exe = "/opt/flyx/bin/flyx-ui";
    mock.browser_ok = true;
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Auto, "http://127.0.0.1:8080", "", true, &deps);
    check(r.outcome == UiLaunchOutcome::kOpenedWeb && r.opened(),
          "auto falls back to browser when native desktop session is absent");
    check(mock.find_calls == 0 && mock.spawn_calls == 0 && mock.browser_calls == 1,
          "headless auto skips native spawn and tries open_url");
  }
  // Fully headless (SSH / no display): both native and browser fail cleanly.
  {
    MockUiEnv mock;
    mock.desktop = false;
    mock.browser_ok = false;
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::Auto, "http://127.0.0.1:8080", "", true, &deps);
    check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(), "fully headless auto returns unavailable");
    check(r.notice.find("http://127.0.0.1:8080/") != std::string::npos, "headless notice includes dashboard URL");
  }
}

void test_find_executable_sibling_and_path() {
  TempDir tmp;
  const fs::path sibling_dir = tmp.path / "sibling";
  const fs::path empty_dir = tmp.path / "empty";
  const fs::path dir_collision = tmp.path / "dir_collision";
  const fs::path nonexec_dir = tmp.path / "nonexec";
  const fs::path path1 = tmp.path / "path1";
  const fs::path path2 = tmp.path / "path2";

  std::error_code ec;
  fs::create_directories(empty_dir, ec);
#ifdef _WIN32
  const std::string bin_name = "flyx-ui.exe";
  const char path_sep = ';';
#else
  const std::string bin_name = "flyx-ui";
  const char path_sep = ':';
#endif
  fs::create_directories(dir_collision / bin_name, ec);
  const fs::path sibling_bin = sibling_dir / bin_name;
  const fs::path nonexec_bin = nonexec_dir / bin_name;
  const fs::path path1_bin = path1 / bin_name;
  const fs::path path2_bin = path2 / bin_name;
  write_fake_exe(sibling_bin, true);
  write_fake_exe(nonexec_bin, false);
  write_fake_exe(path1_bin, true);
  write_fake_exe(path2_bin, true);

  auto join_path = [path_sep](const std::vector<std::string>& parts) {
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) {
      if (i > 0) out.push_back(path_sep);
      out += parts[i];
    }
    return out;
  };
  auto same_path = [](const std::string& got, const fs::path& want) {
    if (got.empty()) return false;
    std::error_code eq_ec;
    return fs::equivalent(flyx::os::to_path(got), want, eq_ec) && !eq_ec;
  };

  const std::string sib_str = flyx::os::from_path(sibling_dir);
  const std::string empty_str = flyx::os::from_path(empty_dir);
  const std::string coll_str = flyx::os::from_path(dir_collision);
  const std::string nonexec_str = flyx::os::from_path(nonexec_dir);
  const std::string p1_str = flyx::os::from_path(path1);
  const std::string p2_str = flyx::os::from_path(path2);

  // 1. Sibling takes precedence over PATH.
  {
    const std::string got = flyx::os::find_executable_in("flyx-ui", sib_str, join_path({p1_str, p2_str}));
    check(same_path(got, sibling_bin), "sibling directory wins over PATH");
  }
  // 2. Falls back to PATH in order when sibling does not contain the binary.
  {
    const std::string got = flyx::os::find_executable_in("flyx-ui", empty_str, join_path({p1_str, p2_str}));
    check(same_path(got, path1_bin), "PATH fallback picks first matching entry");
  }
  // 3. Skips directories with the same name as the executable and empty PATH entries.
  {
    const std::string got = flyx::os::find_executable_in("flyx-ui", empty_str, join_path({"", coll_str, p2_str}));
    check(same_path(got, path2_bin), "directory collision and empty PATH segments are skipped");
  }
  // 4. Relative sibling and PATH entries (including ".") are skipped to prevent CWD hijacking.
  {
    check(flyx::os::find_executable_in("flyx-ui", ".", ".").empty(), "relative '.' sibling and PATH are ignored");
    const fs::path rel_p1 = fs::relative(path1, fs::current_path(ec), ec);
    if (!ec && !rel_p1.empty() && !rel_p1.is_absolute()) {
      const std::string got =
          flyx::os::find_executable_in("flyx-ui", empty_str, join_path({flyx::os::from_path(rel_p1), p2_str}));
      check(same_path(got, path2_bin), "relative PATH entry pointing at a real binary is skipped");
    }
  }
#ifndef _WIN32
  // 5. On POSIX, non-executable regular files are skipped.
  {
    const std::string got = flyx::os::find_executable_in("flyx-ui", empty_str, join_path({nonexec_str, p2_str}));
    check(same_path(got, path2_bin), "POSIX skips non-executable regular files");
  }
#else
  // 5. On Windows, explicit .exe / .EXE suffix and quoted PATH entries work.
  {
    check(same_path(flyx::os::find_executable_in("flyx-ui.exe", sib_str, ""), sibling_bin),
          "Windows accepts explicit .exe suffix");
    check(same_path(flyx::os::find_executable_in("flyx-ui.EXE", sib_str, ""), sibling_bin),
          "Windows matches .EXE suffix case-insensitively");
    const std::string got = flyx::os::find_executable_in("flyx-ui", empty_str, "\"" + p1_str + "\"");
    check(same_path(got, path1_bin), "Windows unquotes quoted PATH entries");
  }
  (void)nonexec_str;
#endif
  // 6. Rejects empty or path-like names.
  for (const char* bad_name : {"", ".", "..", "a/b", "../flyx-ui"}) {
    check(flyx::os::find_executable_in(bad_name, sib_str, p1_str).empty(),
          std::string("rejects unsafe executable name '") + bad_name + "'");
  }
#ifdef _WIN32
  for (const char* bad_name : {"a\\b", "C:flyx-ui"}) {
    check(flyx::os::find_executable_in(bad_name, sib_str, p1_str).empty(),
          std::string("Windows rejects unsafe executable name '") + bad_name + "'");
  }
#endif
}

}  // namespace

int main() {
  test_parse_ui_mode();
  test_browser_url();
  test_mode_none();
  test_mode_web();
  test_mode_native();
  test_mode_auto();
  test_find_executable_sibling_and_path();
  return flyx::test::finish("ui_launch_test");
}
