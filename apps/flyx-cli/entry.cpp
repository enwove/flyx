// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <exception>

#ifdef FLYX_HAVE_BUILTIN_UI
#include <cstring>
#include <string>
#include <vector>

#include "apps/flyx-server/ui_launch.h"
#include "core/os/os.h"

extern "C" int flyx_ui_run(int argc, const char* const* argv);
#endif

#ifdef FLYX_STANDALONE_EXE
#include "core/exec/engine.h"

extern "C" const flyx_backend_api* flyx_backend_get_api_cpu_ref();
#ifdef FLYX_HAVE_BUILTIN_CUDA
extern "C" const flyx_backend_api* flyx_backend_get_api_cuda();
#endif
#endif

int run_command(int argc, char** argv);

int main(int argc, char** argv) {
  try {
#ifdef FLYX_HAVE_BUILTIN_UI
    const std::vector<std::string> utf8 = flyx::os::utf8_arguments(argc, argv);
    if (utf8.size() >= 2 && utf8[1] == "ui") {
      std::vector<const char*> ui_argv;
      ui_argv.reserve(utf8.size());
      ui_argv.push_back(utf8[0].c_str());
      for (size_t i = 2; i < utf8.size(); ++i) ui_argv.push_back(utf8[i].c_str());
      const int ui_argc = int(ui_argv.size());
      ui_argv.push_back(nullptr);
      return flyx_ui_run(ui_argc, ui_argv.data());
    }
    flyx::server::set_builtin_ui_enabled(true);
#endif
#ifdef FLYX_HAVE_BUILTIN_CUDA
    flyx::register_builtin_backend("cuda", &flyx_backend_get_api_cuda);
#endif
#ifdef FLYX_STANDALONE_EXE
    flyx::register_builtin_backend("cpu_ref", &flyx_backend_get_api_cpu_ref);
#endif
    return run_command(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
  } catch (...) {
    std::fprintf(stderr, "error: an unexpected failure\n");
  }
  return 1;
}
