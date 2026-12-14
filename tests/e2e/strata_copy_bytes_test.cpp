// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The low-bit copies core prices (plan::copy_position_bytes: a hosted copy's bus traffic, the head's give-back) against
// the device memory a CUDA session of real models takes for them: seq_size of FLYX_KV_STRATA less FLYX_KV_READ_ALL
// with every position on the GPU (so no host part: no staging pool, no hot-pair cache), at 2, 3 and 4 bits.  The
// difference also holds strata attention's scratch (by the selection's denominator: one at 2 bits, another at 3 and
// 4) and the arena's rounding to the VMM granularity; so the copies are a floor of it at every width, and 4 bits less
// 3 bits is their difference alone, which also says the 3-bit words' padding is the backend's.  The K/V a position the
// estimate counts (target_kv_bytes_per_position) is the full-attention caches', the sliding windows' apart.  And
// FLYX_KV_AUTO's switch as the backend resolves it for a layout (ABI 60): each strata_from, the advice, the open's
// lock and a backend option above all of them.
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

// FLYX_KV_AUTO's switch (ABI 60) as take_method resolves it, for seq_size and seq_new_in alike: a layout's
// strata_from (0: the open's lock, else the device's part; a position; -1: 0; FLYX_STRATA_ADVISE: the advice; below
// -2: refused), the advice (the device's part, at least 4,096 positions where it is shorter, no switch where it holds
// every position, no later than the lock), and a backend option above all of them.
void resolved_switch(const flyx_backend_api* api, const flyx_model_desc& desc, flyx_open_options oo,
                     const std::string& path) {
  auto open = [&](int lock, const char* options) {
    oo.lock_auto_from = lock >= 0;
    oo.auto_from = lock;
    const std::string skeleton = std::string("paged_skeleton=1,") + options;
    oo.options = skeleton.c_str();
    flyx_bmodel* bm = nullptr;
    if (api->open(&desc, &oo, &bm) != 0) check(false, path + ": open: " + api->last_error());
    return bm;
  };
  auto at = [&](flyx_bmodel* bm, int dev, int32_t from) {
    const flyx_seq_layout l{kCtx, dev, FLYX_KV_AUTO, 2, 0, from};
    flyx_seq_size s{};
    return api->seq_size(bm, &l, &s) == 0 ? s.strata_from : -100;
  };
  auto bytes = [&](flyx_bmodel* bm, int dev, int32_t from) {
    const flyx_seq_layout l{kCtx, dev, FLYX_KV_AUTO, 2, 0, from};
    flyx_seq_size s{};
    return api->seq_size(bm, &l, &s) == 0 ? s.device : 0;
  };
  if (flyx_bmodel* bm = open(-1, "")) {
    check(at(bm, 10000, FLYX_STRATA_INHERIT) == 10000 && at(bm, 10000, 1000) == 1000 &&
              at(bm, 10000, FLYX_STRATA_AT_ZERO) == 0 && at(bm, 10000, -3) == -100,
          path + ": strata_from 0 (no lock): the device's part; 1,000: 1,000; -1: 0; -3: refused");
    check(at(bm, INT32_MAX, FLYX_STRATA_ADVISE) == kCtx && at(bm, 0, FLYX_STRATA_ADVISE) == 4096 &&
              at(bm, 10000, FLYX_STRATA_ADVISE) == 10000 && at(bm, 2048, FLYX_STRATA_ADVISE) == 4096,
          path + ": the advice: no switch with every position on the device, else the device's part, 4,096 at least");
    check(bytes(bm, 0, FLYX_STRATA_ADVISE) == bytes(bm, 0, 4096) &&
              bytes(bm, 10000, FLYX_STRATA_ADVISE) == bytes(bm, 10000, 10000),
          path + ": an advised layout sized as the literal switch it gives (the same stagings)");
    api->close(bm);
  }
  if (flyx_bmodel* bm = open(5000, "")) {
    check(at(bm, 10000, FLYX_STRATA_INHERIT) == 5000 && at(bm, 10000, FLYX_STRATA_ADVISE) == 5000 &&
              at(bm, 0, FLYX_STRATA_ADVISE) == 4096 && at(bm, INT32_MAX, FLYX_STRATA_ADVISE) == 5000 &&
              at(bm, 10000, 7000) == 7000,
          path + ": the open's 5,000: what 0 inherits, and the latest switch the advice gives; a literal its own");
    api->close(bm);
  }
  if (flyx_bmodel* bm = open(5000, "strata_from=777")) {
    check(at(bm, 10000, FLYX_STRATA_INHERIT) == 777 && at(bm, 10000, 1000) == 777 &&
              at(bm, 10000, FLYX_STRATA_ADVISE) == 777 && at(bm, 10000, FLYX_STRATA_AT_ZERO) == 777,
          path + ": --backend-opt strata_from=777 outranks the layout's and the open's");
    // The engine asks the backend once for a pinned switch too (freeze_auto_switch), with the rounds it timed: the
    // copy's kernels are launched, nothing is measured (no depth, no profile record), and the advice is the option's.
    if (api->prepare_strata_advice) {
      flyx_strata_request req{};
      req.n_widths = 1;
      req.rows[0] = 1;
      req.round_ms[0] = 10.0;
      req.round_at = 64;
      req.plan_id = 1;
      req.cache_dir = "";
      const flyx_seq_layout l{kCtx, 10000, FLYX_KV_AUTO, 2, 0, FLYX_STRATA_INHERIT};
      flyx_strata_report r{};
      const int rc = api->prepare_strata_advice(bm, &l, &req, &r);
      check(rc == 0 && r.source == FLYX_STRATA_PINNED && r.points == 0 && r.strata_from == 777,
            path + ": a pinned switch's advice: the option's, no depth measured (rc " + std::to_string(rc) +
                ", source " + std::to_string(r.source) + ", " + std::to_string(r.points) + " depths, switch " +
                std::to_string(r.strata_from) + ")");
    }
    api->close(bm);
  }
}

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
  oo.options = "paged_skeleton=1";

  // The estimate's K/V a position: every full-attention target cache, FP8 with its scales; a window's apart.
  flyx_load_estimate est{};
  uint64_t want_kv = 0, want_window = 0;
  for (int i = 0; i < desc.n_states; ++i) {
    const flyx_state& st = desc.states[i];
    if (st.kind == FLYX_STATE_INDEXER) want_kv += uint64_t(st.head_dim + 3) * sizeof(float);
    if (st.kind == FLYX_STATE_KV && !st.draft)
      (st.window > 0 ? want_window : want_kv) +=
          2ull * st.layers * st.n_kv * (st.layers == 1 ? st.head_dim + sizeof(float) : 2 * st.head_dim);
  }
  // The estimate first: a message built in the same call could read est before estimate_load fills it (GCC
  // evaluates check()'s arguments right to left).
  const bool estimated = api->estimate_load(&desc, &oo, 0, 0, &est) == 0;
  check(estimated && est.target_kv_bytes_per_position == want_kv && est.window_kv_bytes_per_position == want_window,
        path + ": K/V a position by the estimate " + std::to_string(est.target_kv_bytes_per_position) + ", want " +
            std::to_string(want_kv) + " (the full-attention caches'), the windows' " +
            std::to_string(est.window_kv_bytes_per_position) + ", want " + std::to_string(want_window));

  flyx_bmodel* bm = nullptr;
  if (api->open(&desc, &oo, &bm) != 0) return check(false, path + ": open: " + api->last_error());
  const flyx_seq_layout exact{kCtx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  flyx_seq_size ex{};
  if (api->seq_size(bm, &exact, &ex) != 0) {
    check(false, path + ": exact layout: " + api->last_error());
    api->close(bm);
    return;
  }
  int64_t took[5] = {}, priced[5] = {};
  bool sized[5] = {};
  for (int bits = 2; bits <= 4; ++bits) {
    const flyx_seq_layout strata{kCtx, INT32_MAX, FLYX_KV_STRATA, bits, 0, FLYX_STRATA_INHERIT};
    flyx_seq_size s{};
    const std::string at = path + ", " + std::to_string(bits) + " bits";
    if (api->seq_size(bm, &strata, &s) != 0) {
      // Strata's kernels not compiled for this attention (auto then reads it exactly) is a skip; any other sizing
      // failure is the regression this test is for.
      const std::string why = api->last_error();
      const bool unsupported = why.find("strata attention: not compiled for") != std::string::npos;
      check(unsupported, at + ": sizing failed for a reason other than an unsupported shape: " + why);
      if (unsupported) std::printf("skip %s: %s\n", at.c_str(), why.c_str());
      continue;
    }
    const uint64_t per = uint64_t(s.copies) * plan::copy_position_bytes(desc, bits);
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
  if (!sized[2]) return;  // strata's kernels do not take this attention: no switch to resolve
  resolved_switch(api, desc, oo, path);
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
