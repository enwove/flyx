// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <exception>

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
