// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit tests for `flyx serve --ui` mode parsing, native flyx-ui launch policy, API key env-only hygiene, and
// sibling-before-PATH executable discovery.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "apps/flyx-server/ui_launch.h"
#include "core/ascii.h"
#include "core/os/env.h"
#include "core/os/os.h"
#include "core/os/path.h"
#include "tests/common/check.h"

namespace fs = std::filesystem;

using flyx::server::UiLaunchDeps;
using flyx::server::UiLaunchOutcome;
using flyx::server::UiLaunchResult;
using flyx::server::UiMode;
using flyx::server::builtin_ui_enabled;
using flyx::server::kUiExecutableName;
using flyx::server::launch_ui;
using flyx::server::parse_ui_mode;
using flyx::server::set_builtin_ui_enabled;

namespace {

struct MockUiEnv {
  bool desktop = true;
  std::string found_exe;
  std::string self_exe;
  std::optional<bool> builtin_ui;
  bool spawn_ok = true;
  std::string spawn_err;

  int desktop_calls = 0;
  int find_calls = 0;
  int self_exe_calls = 0;
  std::string last_find_name;
  int spawn_calls = 0;
  std::string spawned_exe;
  std::vector<std::string> spawned_args;
  std::vector<std::pair<std::string, std::string>> spawned_env_set;
  std::vector<std::string> spawned_env_unset;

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
    d.builtin_ui = builtin_ui;
    d.current_executable = [this]() {
      ++self_exe_calls;
      return self_exe;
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

void check_no_browser_mention(const std::string& notice, const std::string& label) {
  const std::string low = flyx::ascii_lower(notice);
  check(low.find("browser") == std::string::npos && low.find("web") == std::string::npos,
        label + ": notice must not mention browser or web (got: " + notice + ")");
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
  check(parse_ui_mode("none", &mode) && mode == UiMode::None, "parse none");
  check(parse_ui_mode("auto", nullptr), "parse accepts null out");
  check(!parse_ui_mode("web", nullptr), "parse rejects web with null out");
  check(!parse_ui_mode("invalid", nullptr), "parse rejects invalid with null out");

  mode = UiMode::Native;
  for (const char* bad : {"", "web", "WEB", "AUTO", "browser", "desktop", "gui", "off", "native "}) {
    check(!parse_ui_mode(bad, &mode), std::string("parse rejects '") + bad + "'");
    check(mode == UiMode::Native, std::string("failed parse preserves *out for '") + bad + "'");
  }
}

void test_mode_none() {
  MockUiEnv mock;
  mock.desktop = true;
  mock.found_exe = "/bin/flyx-ui";
  const UiLaunchDeps deps = mock.deps();
  const UiLaunchResult r = launch_ui(UiMode::None, "http://127.0.0.1:8080", "secret", deps);
  check(r.outcome == UiLaunchOutcome::kSkipped && !r.opened() && r.notice.empty(), "none launches nothing");
  check(mock.desktop_calls == 0 && mock.find_calls == 0 && mock.spawn_calls == 0, "none makes zero OS calls");
}

void test_native_launch_modes() {
  for (const UiMode mode : {UiMode::Auto, UiMode::Native}) {
    const std::string tag = mode == UiMode::Auto ? "auto" : "native";

    // Keyed launch: key ONLY in FLYX_UI_API_KEY env, never in argv.
    {
      MockUiEnv mock;
      mock.desktop = true;
      mock.found_exe = "/opt/flyx/bin/flyx-ui";
      const UiLaunchDeps deps = mock.deps();
      const std::string secret = "super-secret-token-99";
      const UiLaunchResult r = launch_ui(mode, "http://127.0.0.1:8080/", secret, deps);
      check(r.outcome == UiLaunchOutcome::kOpenedNative && r.opened(), tag + " opens flyx-ui");
      check(mock.desktop_calls == 1 && mock.find_calls == 1 && mock.last_find_name == kUiExecutableName,
            tag + " checks desktop session and looks up flyx-ui");
      check(mock.spawn_calls == 1 && mock.spawned_exe == "/opt/flyx/bin/flyx-ui", tag + " spawns resolved path");
      check(mock.spawned_args == std::vector<std::string>{"--url", "http://127.0.0.1:8080"},
            tag + " passes normalized --url without trailing slash");
      check(!args_contain_substring(mock.spawned_args, secret), tag + " API key never appears in argv");
      check(mock.spawned_env_set.size() == 1 && mock.spawned_env_set[0].first == flyx::env::kUiApiKey &&
                mock.spawned_env_set[0].second == secret,
            tag + " API key passed via FLYX_UI_API_KEY env override");
      check(mock.spawned_env_unset.empty(), tag + " keyed launch does not unset FLYX_UI_API_KEY");
      check(r.notice == "opened flyx-ui for http://127.0.0.1:8080", tag + " opened notice");
      check_no_browser_mention(r.notice, tag + " opened");
    }

    // Unauthenticated launch: strips FLYX_UI_API_KEY, FLYX_API_KEY, and FLYX_KEY from child env.
    {
      MockUiEnv mock;
      mock.desktop = true;
      mock.found_exe = "/opt/flyx/bin/flyx-ui";
      const UiLaunchDeps deps = mock.deps();
      const UiLaunchResult r = launch_ui(mode, "http://127.0.0.1:8080", "", deps);
      check(r.outcome == UiLaunchOutcome::kOpenedNative, tag + " unauthenticated opens flyx-ui");
      check(mock.spawned_env_set.empty(), tag + " unauthenticated sets no env overrides");
      check(has_string(mock.spawned_env_unset, flyx::env::kUiApiKey), tag + " unauthenticated strips FLYX_UI_API_KEY");
      check(has_string(mock.spawned_env_unset, flyx::env::kApiKey), tag + " unauthenticated strips FLYX_API_KEY");
      check(has_string(mock.spawned_env_unset, flyx::env::kKeyAlias), tag + " unauthenticated strips FLYX_KEY");
    }

    // Headless / SSH: skips lookup and spawn, reports clear server listening notice.
    {
      MockUiEnv mock;
      mock.desktop = false;
      mock.found_exe = "/opt/flyx/bin/flyx-ui";
      const UiLaunchDeps deps = mock.deps();
      const UiLaunchResult r = launch_ui(mode, "http://127.0.0.1:8080/", "", deps);
      check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(), tag + " unavailable without desktop session");
      check(mock.desktop_calls == 1 && mock.find_calls == 0 && mock.spawn_calls == 0,
            tag + " headless skips find and spawn");
      check(r.notice == "no desktop session here to launch flyx-ui (an SSH session or no display): server listening at "
                        "http://127.0.0.1:8080",
            tag + " headless notice");
      check_no_browser_mention(r.notice, tag + " headless");
    }

    // Missing executable: reports clear notice with server URL and zero browser/web mention.
    {
      MockUiEnv mock;
      mock.desktop = true;
      mock.found_exe = "";
      const UiLaunchDeps deps = mock.deps();
      const UiLaunchResult r = launch_ui(mode, "http://127.0.0.1:8080", "", deps);
      check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(), tag + " unavailable when flyx-ui missing");
      check(mock.find_calls == 1 && mock.spawn_calls == 0, tag + " does not spawn when binary missing");
      check(r.notice == "flyx-ui was not found beside flyx or on PATH: server listening at http://127.0.0.1:8080",
            tag + " missing binary notice");
      check_no_browser_mention(r.notice, tag + " missing binary");
    }

    // Spawn failure: reports OS error and server URL with zero browser/web mention.
    {
      MockUiEnv mock;
      mock.desktop = true;
      mock.found_exe = "/opt/flyx/bin/flyx-ui";
      mock.spawn_ok = false;
      mock.spawn_err = "permission denied";
      const UiLaunchDeps deps = mock.deps();
      const UiLaunchResult r = launch_ui(mode, "http://127.0.0.1:8080", "", deps);
      check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(), tag + " reports spawn failure");
      check(mock.spawn_calls == 1, tag + " attempted spawn");
      check(r.notice == "could not start flyx-ui (permission denied): server listening at http://127.0.0.1:8080",
            tag + " spawn failure notice");
      check_no_browser_mention(r.notice, tag + " spawn failure");
    }

    // Spawn failure with empty error string falls back to "spawn failed".
    {
      MockUiEnv mock;
      mock.desktop = true;
      mock.found_exe = "/opt/flyx/bin/flyx-ui";
      mock.spawn_ok = false;
      mock.spawn_err = "";
      const UiLaunchDeps deps = mock.deps();
      const UiLaunchResult r = launch_ui(mode, "http://127.0.0.1:8080", "", deps);
      check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(), tag + " reports generic spawn failure");
      check(r.notice == "could not start flyx-ui (spawn failed): server listening at http://127.0.0.1:8080",
            tag + " generic spawn failure notice");
      check_no_browser_mention(r.notice, tag + " generic spawn failure");
    }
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

void test_builtin_ui_launch() {
  for (const UiMode mode : {UiMode::Auto, UiMode::Native}) {
    const std::string tag = mode == UiMode::Auto ? "builtin/auto" : "builtin/native";

    // Keyed builtin launch: spawns current executable with `ui --url <base>`, key in FLYX_UI_API_KEY env only,
    // and never searches PATH / sibling dir when current_executable() succeeds.
    {
      MockUiEnv mock;
      mock.builtin_ui = true;
      mock.desktop = true;
      mock.self_exe = "/opt/flyx/flyx-standalone";
      mock.found_exe = "/opt/flyx/bin/flyx-ui";
      const UiLaunchDeps deps = mock.deps();
      const std::string secret = "builtin-secret-token-42";
      const UiLaunchResult r = launch_ui(mode, "http://127.0.0.1:8080/", secret, deps);
      check(r.outcome == UiLaunchOutcome::kOpenedNative && r.opened(), tag + " opens builtin UI");
      check(mock.desktop_calls == 1 && mock.self_exe_calls == 1 && mock.find_calls == 0,
            tag + " uses current_executable without calling find_executable");
      check(mock.spawn_calls == 1 && mock.spawned_exe == "/opt/flyx/flyx-standalone",
            tag + " spawns current executable");
      check(mock.spawned_args == std::vector<std::string>{"ui", "--url", "http://127.0.0.1:8080"},
            tag + " passes ui --url <base>");
      check(!args_contain_substring(mock.spawned_args, secret), tag + " API key never appears in argv");
      check(mock.spawned_env_set.size() == 1 && mock.spawned_env_set[0].first == flyx::env::kUiApiKey &&
                mock.spawned_env_set[0].second == secret,
            tag + " API key passed via FLYX_UI_API_KEY env override");
      check(mock.spawned_env_unset.empty(), tag + " keyed launch does not unset FLYX_UI_API_KEY");
      check(r.notice == "opened flyx-ui for http://127.0.0.1:8080", tag + " opened notice");
      check_no_browser_mention(r.notice, tag + " opened");
    }

    // Unkeyed builtin launch: strips FLYX_UI_API_KEY, FLYX_API_KEY, and FLYX_KEY from child env.
    {
      MockUiEnv mock;
      mock.builtin_ui = true;
      mock.desktop = true;
      mock.self_exe = "/opt/flyx/flyx-standalone";
      const UiLaunchDeps deps = mock.deps();
      const UiLaunchResult r = launch_ui(mode, "http://127.0.0.1:8080", "", deps);
      check(r.outcome == UiLaunchOutcome::kOpenedNative && r.opened(), tag + " unkeyed opens builtin UI");
      check(mock.self_exe_calls == 1 && mock.find_calls == 0 && mock.spawn_calls == 1,
            tag + " unkeyed skips find_executable");
      check(mock.spawned_args == std::vector<std::string>{"ui", "--url", "http://127.0.0.1:8080"},
            tag + " unkeyed passes ui --url <base>");
      check(mock.spawned_env_set.empty(), tag + " unkeyed sets no env overrides");
      check(has_string(mock.spawned_env_unset, flyx::env::kUiApiKey), tag + " unkeyed strips FLYX_UI_API_KEY");
      check(has_string(mock.spawned_env_unset, flyx::env::kApiKey), tag + " unkeyed strips FLYX_API_KEY");
      check(has_string(mock.spawned_env_unset, flyx::env::kKeyAlias), tag + " unkeyed strips FLYX_KEY");
    }

    // Empty current_executable() falls back gracefully to external flyx-ui without prepending "ui".
    {
      MockUiEnv mock;
      mock.builtin_ui = true;
      mock.desktop = true;
      mock.self_exe = "";
      mock.found_exe = "/opt/flyx/bin/flyx-ui";
      const UiLaunchDeps deps = mock.deps();
      const UiLaunchResult r = launch_ui(mode, "http://127.0.0.1:8080", "", deps);
      check(r.outcome == UiLaunchOutcome::kOpenedNative && r.opened(), tag + " fallback opens external flyx-ui");
      check(mock.self_exe_calls == 1 && mock.find_calls == 1 && mock.last_find_name == kUiExecutableName,
            tag + " fallback queries find_executable after empty current_executable");
      check(mock.spawn_calls == 1 && mock.spawned_exe == "/opt/flyx/bin/flyx-ui",
            tag + " fallback spawns external flyx-ui");
      check(mock.spawned_args == std::vector<std::string>{"--url", "http://127.0.0.1:8080"},
            tag + " fallback omits ui subcommand for external flyx-ui");
    }

    // Empty current_executable() and missing external flyx-ui returns unavailable cleanly.
    {
      MockUiEnv mock;
      mock.builtin_ui = true;
      mock.desktop = true;
      mock.self_exe = "";
      mock.found_exe = "";
      const UiLaunchDeps deps = mock.deps();
      const UiLaunchResult r = launch_ui(mode, "http://127.0.0.1:8080", "", deps);
      check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(),
            tag + " unavailable when both current_executable and flyx-ui are missing");
      check(mock.self_exe_calls == 1 && mock.find_calls == 1 && mock.spawn_calls == 0,
            tag + " does not spawn when both paths empty");
      check(r.notice == "flyx-ui was not found beside flyx or on PATH: server listening at http://127.0.0.1:8080",
            tag + " missing fallback notice");
      check_no_browser_mention(r.notice, tag + " missing fallback");
    }

    // Headless / SSH still gates builtin launch before querying executable path or spawning.
    {
      MockUiEnv mock;
      mock.builtin_ui = true;
      mock.desktop = false;
      mock.self_exe = "/opt/flyx/flyx-standalone";
      const UiLaunchDeps deps = mock.deps();
      const UiLaunchResult r = launch_ui(mode, "http://127.0.0.1:8080/", "", deps);
      check(r.outcome == UiLaunchOutcome::kUnavailable && !r.opened(), tag + " respects headless session");
      check(mock.desktop_calls == 1 && mock.self_exe_calls == 0 && mock.find_calls == 0 && mock.spawn_calls == 0,
            tag + " headless skips current_executable, find, and spawn");
      check_no_browser_mention(r.notice, tag + " headless");
    }
  }

  // UiMode::None still skips everything even when builtin_ui is true.
  {
    MockUiEnv mock;
    mock.builtin_ui = true;
    mock.desktop = true;
    mock.self_exe = "/opt/flyx/flyx-standalone";
    const UiLaunchDeps deps = mock.deps();
    const UiLaunchResult r = launch_ui(UiMode::None, "http://127.0.0.1:8080", "secret", deps);
    check(r.outcome == UiLaunchOutcome::kSkipped && !r.opened() && r.notice.empty(),
          "builtin UiMode::None launches nothing");
    check(mock.desktop_calls == 0 && mock.self_exe_calls == 0 && mock.find_calls == 0 && mock.spawn_calls == 0,
          "builtin UiMode::None makes zero OS calls");
  }

  // Global set_builtin_ui_enabled(true/false) round-trip and default inheritance when deps.builtin_ui is unset.
  {
    struct RestoreGuard {
      ~RestoreGuard() { set_builtin_ui_enabled(false); }
    } restore;
    check(!builtin_ui_enabled(), "builtin_ui_enabled defaults to false");
    set_builtin_ui_enabled(true);
    check(builtin_ui_enabled(), "set_builtin_ui_enabled(true) updates flag");

    MockUiEnv mock;
    mock.desktop = true;
    mock.self_exe = "/opt/flyx/flyx-standalone";
    mock.found_exe = "/opt/flyx/bin/flyx-ui";
    const UiLaunchResult r = launch_ui(UiMode::Auto, "http://127.0.0.1:8080", "", mock.deps());
    check(r.outcome == UiLaunchOutcome::kOpenedNative && mock.spawned_exe == "/opt/flyx/flyx-standalone" &&
              mock.spawned_args == std::vector<std::string>{"ui", "--url", "http://127.0.0.1:8080"} &&
              mock.find_calls == 0,
          "unset deps.builtin_ui inherits global builtin_ui_enabled()");

    set_builtin_ui_enabled(false);
    check(!builtin_ui_enabled(), "set_builtin_ui_enabled(false) restores flag");
  }
}

void test_executable_path() {
  const std::string exe = flyx::os::executable_path();
  check(!exe.empty(), "os::executable_path() returns non-empty path");
  std::error_code ec;
  const fs::path exe_path = flyx::os::to_path(exe);
  check(fs::is_regular_file(exe_path, ec) && !ec, "os::executable_path() points to an existing regular file");
  const fs::path dir_path = flyx::os::to_path(flyx::os::executable_dir());
  check(fs::equivalent(exe_path.parent_path(), dir_path, ec) && !ec,
        "os::executable_dir() matches parent directory of os::executable_path()");
}

}  // namespace

int main() {
  test_parse_ui_mode();
  test_mode_none();
  test_native_launch_modes();
  test_builtin_ui_launch();
  test_executable_path();
  test_find_executable_sibling_and_path();
  return flyx::test::finish("ui_launch_test");
}
