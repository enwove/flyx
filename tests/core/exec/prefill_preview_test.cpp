// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt's preview: the passes and the placement it would take, before anything is published.
#include <string>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  EngineOptions options;
  options.backend = "cpu_ref";
  options.max_ctx = 128;
  options.prefill_chunk = 32;
  options.speculative = false;
  Engine engine;
  std::string err;
  if (engine.load(argv[1], options, &err)) {
    exec::PrefillPreview preview;
    const auto step = Generation::preview_prefill(engine, 72, preview);
    check(step.ok && step.passes && step.passes->passes() == 3 && step.plan.manifest && !step.allocated.ok,
          "a preview returns the split and placement before publication: " + step.error);
  } else {
    check(false, "load: " + err);
  }
  return flyx::test::finish("prefill_preview_test");
}
