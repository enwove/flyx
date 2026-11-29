// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The low-bit copies FLYX_KV_AUTO's switch prices (plan::copy_layers, Engine::load's auto_from) against the device
// memory a CUDA session of real models takes for them: seq_size of FLYX_KV_STRATA less FLYX_KV_READ_ALL with every
// position on the GPU (so no host part: no staging pool, no hot-pair cache), at 2, 3 and 4 bits.  The difference also
// holds strata attention's scratch (by the selection's denominator: one at 2 bits, another at 3 and 4) and the
// arena's rounding to the VMM granularity; so the copies are a floor of it at every width, and 4 bits less 3 bits is
// their difference alone, which also says the 3-bit words' padding is the backend's.  And the K/V a position the
// estimate counts (target_kv_bytes_per_position) is the full-attention caches', no sliding window's.
//   strata_copy_bytes_test BACKEND MODEL...   (tiny Qwen3.5 .flyx, tiny Inkling-2 GGUF, tiny Qwen4Exp GGUF)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "core/interfaces/model.h"
#include "core/modelfile/modelfile.h"
#include "core/plan/budget.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

constexpr int kCtx = 262144;
constexpr int64_t kPad = 4ll << 20;  // two sizes' arenas, each rounded to the VMM granularity (2 MiB)

int64_t abs64(int64_t v) { return v < 0 ? -v : v; }

void one_model(const flyx_backend_api* api, const flyx_device_info& info, const std::string& path) {
  ModelFile file;
  std::string err;
  if (!file.open(path, &err)) return check(false, path + ": " + err);
  interfaces::ModelOptions mo;
  mo.drafter = "none";
  mo.speculative = false;
  mo.vision = false;
  mo.fp4_inputs = info.fp4_inputs != 0;
  const auto model = interfaces::open_model(file, mo, &err);
  if (!model) return check(false, path + ": " + err);
  const flyx_model_desc& desc = model->desc();
  flyx_open_options oo{};
  oo.max_ctx = kCtx;
  oo.kv_fp8 = 1;
  oo.options = "";

  // The estimate's K/V a position: every full-attention target cache, FP8 with its scales; no ring of a window.
  flyx_load_estimate est{};
  uint64_t want_kv = 0;
  for (int i = 0; i < desc.n_states; ++i) {
    const flyx_state& st = desc.states[i];
    if (st.kind == FLYX_STATE_INDEXER) want_kv += uint64_t(st.head_dim + 3) * sizeof(float);
    if (st.kind == FLYX_STATE_KV && !st.draft && st.window <= 0)
      want_kv += 2ull * st.layers * st.n_kv * (st.layers == 1 ? st.head_dim + sizeof(float) : 2 * st.head_dim);
  }
  // The estimate first: a message built in the same call could read est before estimate_load fills it (GCC
  // evaluates check()'s arguments right to left).
  const bool estimated = api->estimate_load(&desc, &oo, 0, 0, &est) == 0;
  check(estimated && est.target_kv_bytes_per_position == want_kv,
        path + ": K/V a position by the estimate " + std::to_string(est.target_kv_bytes_per_position) + ", want " +
            std::to_string(want_kv) + " (the full-attention caches', no sliding window's)");

  flyx_bmodel* bm = nullptr;
  if (api->open(&desc, &oo, &bm) != 0) return check(false, path + ": open: " + api->last_error());
  const flyx_seq_layout exact{kCtx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0};
  flyx_seq_size ex{};
  if (api->seq_size(bm, &exact, &ex) != 0) {
    check(false, path + ": exact layout: " + api->last_error());
    api->close(bm);
    return;
  }
  int64_t took[5] = {}, priced[5] = {};
  bool sized[5] = {};
  for (int bits = 2; bits <= 4; ++bits) {
    const flyx_seq_layout strata{kCtx, INT32_MAX, FLYX_KV_STRATA, bits, 0};
    flyx_seq_size s{};
    const std::string at = path + ", " + std::to_string(bits) + " bits";
    if (api->seq_size(bm, &strata, &s) != 0) {  // strata's kernels do not take this attention: auto reads it exactly
      std::printf("skip %s: %s\n", at.c_str(), api->last_error());
      continue;
    }
    uint64_t per = 0;
    for (uint64_t b : plan::copy_layers(desc, bits)) per += b;
    sized[bits] = true;
    took[bits] = int64_t(s.device) - int64_t(ex.device);
    priced[bits] = int64_t(per) * kCtx;
    check(took[bits] + kPad >= priced[bits],
          at + ": the session takes " + std::to_string(took[bits]) + " bytes for its copies and scratch, at least the "
              "priced copies' " + std::to_string(priced[bits]));
    if (per == 0)
      check(abs64(took[bits]) <= kPad, at + ": no cache in tiers, no copy: " + std::to_string(took[bits]) + " bytes");
  }
  if (sized[3] && sized[4]) {
    const int64_t want = priced[4] - priced[3], slack = abs64(want) / kCtx * 1024 + kPad;
    check(abs64(took[4] - took[3] - want) <= slack,
          path + ": 4-bit copies less 3-bit ones take " + std::to_string(took[4] - took[3]) + " bytes, priced " +
              std::to_string(want) + " (copy_words' 3-bit padding is the backend's)");
  }
  api->close(bm);
}

}  // namespace

int main(int argc, char** argv) {
  flyx::test::print_passes = true;
  if (argc < 3) {
    std::fprintf(stderr, "usage: strata_copy_bytes_test BACKEND MODEL...\n");
    return 2;
  }
  EngineOptions eo;
  eo.backend = argv[1];
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  flyx_device_info info{};
  std::string err;
  if (!open_backend(eo, &lib, &api, &info, &err)) {
    std::fprintf(stderr, "cannot open the %s backend: %s\n", argv[1], err.c_str());
    return 1;
  }
  for (int i = 2; i < argc; ++i) one_model(api, info, argv[i]);
  return flyx::test::finish("strata_copy_bytes_test");
}
