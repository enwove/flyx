// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ABI 113 on the float64 reference backend, from its own facts: flyx_seq_layout::paged_kv (LIVE, OFF, OWNER) and
// seq_kv_geometry.  It keeps no paged slots, so every mode sizes and builds the same session: every target K/V cache
// in the sequence's own memory (FLYX_KV_HOME_ARENA), nothing bound (paged 0), max_ctx positions a cache, no ring
// bounding a pass, FLYX_MAX_ROWS rows a round; two OWNER sessions are made side by side.  The homes are copied into the
// caller's array: n = 0 asks the count alone, a longer array keeps its entries past the count, a shorter one gets its
// first entries; a mode past OWNER, n < 0 and a NULL array with
// n > 0 are refused.  The model: one attention block over K/V cache 0, beside it a drafter's cache and a second target
// cache (the target's caches in the ABI 90 order are states 0 and 2).
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "core/exec/engine.h"
#include "tests/common/one_block.h"
#include "tests/common/check.h"

namespace {

using flyx::test::check;
using flyx::test::OneBlock;

struct AttnModel : OneBlock {
  AttnModel() {
    block = make_attn();
    states = {kv_state(false), kv_state(true), kv_state(false)};
    done();
  }
};

const char* mode_name(int mode) {
  return mode == FLYX_PAGED_KV_LIVE ? "LIVE" : mode == FLYX_PAGED_KV_OFF ? "OFF" : "OWNER";
}

}  // namespace

int main() {
  flyx::EngineOptions eo;
  eo.backend = "cpu_ref";
  std::unique_ptr<flyx::os::DynLib> lib;
  const flyx_backend_api* api = nullptr;
  flyx_device_info info{};
  std::string err;
  if (!flyx::open_backend(eo, &lib, &api, &info, &err)) return std::fprintf(stderr, "cpu_ref: %s\n", err.c_str()), 1;
  check(api->abi_version == FLYX_BACKEND_ABI_VERSION && FLYX_BACKEND_ABI_VERSION >= 113u,
        "the reference is built at its core's ABI, 113 or later");
  check(api->seq_kv_geometry != nullptr, "the reference offers seq_kv_geometry");
  // ABI 113's last entry (expert_prior_scores, appended before publication) is in the reference's table and the core's
  // alike, and the reference, keeping no decode expert profile, offers none.
  check(flyx_backend_abi_compatible(api) && api->struct_size == sizeof(flyx_backend_api) &&
            api->expert_prior_scores == nullptr && !flyx_backend_has_expert_prior_scores(api),
        "the reference's table is the core's size and offers no expert_prior_scores");
  if (!api->seq_kv_geometry) return flyx::test::finish("cpu_ref_seq_geometry_test");

  const AttnModel model;
  flyx_open_options opts{};
  flyx_bmodel* bm = nullptr;
  if (api->open(&model.desc, &opts, &bm) != 0) {
    check(false, std::string("the model opens (refused: ") + api->last_error() + ")");
    return flyx::test::finish("cpu_ref_seq_geometry_test");
  }
  constexpr int kCtx = 96;
  for (int mode : {FLYX_PAGED_KV_LIVE, FLYX_PAGED_KV_OFF, FLYX_PAGED_KV_OWNER}) {
    const std::string at = mode_name(mode);
    flyx_seq_layout layout{kCtx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
    layout.paged_kv = mode;
    flyx_seq_size size{};
    check(api->seq_size(bm, &layout, &size) == 0, at + ": seq_size");
    check(size.kv_cap == kCtx && size.rows_cap == INT32_MAX && size.wide_rows == FLYX_MAX_ROWS,
          at + ": its own capacity: max_ctx positions, no ring bounding a pass, FLYX_MAX_ROWS rows a round");
    check(size.paged == 0, at + ": nothing bound to paged slots");
    check(size.n_kv_home == 2, at + ": two target caches (a drafter's is not the target's)");
    check(size.n_draft_kv_home == 0, at + ": the drafter's cache is the sequence's own, no home of its own");
    check(size.device == 0 && size.unpaged_device == 0, at + ": no device bytes");

    flyx_seq_size count{};
    check(api->seq_kv_geometry(bm, &layout, &count, nullptr, 0) == 0 && count.n_kv_home == 2,
          at + ": n = 0 with no array: the count alone");
    int32_t homes[4] = {-7, -7, -7, -7};
    flyx_seq_size geo{};
    check(api->seq_kv_geometry(bm, &layout, &geo, homes, 4) == 0, at + ": seq_kv_geometry");
    check(homes[0] == FLYX_KV_HOME_ARENA && homes[1] == FLYX_KV_HOME_ARENA, at + ": every target cache its own memory");
    check(homes[2] == -7 && homes[3] == -7, at + ": entries past the count left as they were");
    check(geo.kv_cap == size.kv_cap && geo.rows_cap == size.rows_cap && geo.wide_rows == size.wide_rows &&
              geo.paged == size.paged && geo.n_kv_home == size.n_kv_home && geo.device == size.device &&
              geo.device_positions == size.device_positions,
          at + ": seq_kv_geometry's size is seq_size's");
    int32_t one[1] = {-7};
    check(api->seq_kv_geometry(bm, &layout, &geo, one, 1) == 0 && one[0] == FLYX_KV_HOME_ARENA,
          at + ": a shorter array gets its first entries");

    flyx_seq *a = nullptr, *b = nullptr;
    check(api->seq_new_in(bm, &layout, &a) == 0 && a, at + ": a session");
    check(api->seq_new_in(bm, &layout, &b) == 0 && b, at + ": a second beside it");
    if (a) api->seq_free(a);
    if (b) api->seq_free(b);
  }

  flyx_seq_layout bad{kCtx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  int32_t homes[2] = {};
  flyx_seq_size size{};
  for (int mode : {-1, 3}) {
    bad.paged_kv = mode;
    flyx_seq* s = nullptr;
    const std::string at = "paged_kv " + std::to_string(mode);
    check(api->seq_size(bm, &bad, &size) != 0, at + ": seq_size refuses it");
    check(api->seq_kv_geometry(bm, &bad, &size, homes, 2) != 0, at + ": seq_kv_geometry refuses it");
    check(api->seq_new_in(bm, &bad, &s) != 0 && !s, at + ": seq_new_in refuses it");
  }
  bad.paged_kv = FLYX_PAGED_KV_OWNER;
  check(api->seq_kv_geometry(bm, &bad, &size, homes, -1) != 0, "n < 0 refused");
  check(api->seq_kv_geometry(bm, &bad, &size, nullptr, 2) != 0, "a NULL array with n > 0 refused");
  check(api->seq_kv_geometry(bm, nullptr, &size, homes, 2) != 0, "a NULL layout refused");
  check(api->seq_kv_geometry(bm, &bad, nullptr, homes, 2) != 0, "a NULL size refused");
  check(api->seq_kv_geometry(nullptr, &bad, &size, homes, 2) != 0, "a NULL model refused");
  api->close(bm);
  return flyx::test::finish("cpu_ref_seq_geometry_test");
}
