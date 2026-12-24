// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A session's K/V geometry from the backend's dry build (core/exec/seq_geometry.h), against a CPU mock of ABI 113's
// flyx_backend_api::seq_kv_geometry:
//   * separate homes: every FLYX_KV_HOME_* kept for its cache, in order, and the layout's paged_kv passed as the caller
//     set it (OWNER: the slots' caches paged; OFF: every cache in the session's own memory);
//   * errors: a refusal carries the backend's message (or says it gave none) and writes nothing; an answer without a
//     capacity, with a home 0 or unknown, a negative or unstable cache count, or a kv_cap short of max_ctx is refused;
//   * missing: no table, an ABI 112 table, a table too short for the entry, a null entry or no backend model is an
//     explicit error, and the backend is never called;
//   * layout change: the load's snapshot is asked once per (model, layout), again when a scalar, a per-cache entry,
//     paged_kv or the model changes; a snapshot already handed out never changes; a failed ask drops it;
//   * default: a request without a geometry gets the snapshot; an explicit one (an OFF session's) keeps its own;
//   * a hosted QSA cache's ring caps one prefill pass (never the context or a decode round), and only that home:
//     no hosted cache, no geometry, or no stated rows_cap leaves the caller's cap untouched;
//   * the shared tree generator sized from it: K/V objects hold kv_cap positions in every manifest of the session,
//     the load's capacity round is the session's wide_rows (a drafter's load at FLYX_MAX_WIDE_ROWS past it fails with
//     the model's reason), and a cache_home short of the tree's caches fails the load with the model's reason; an
//     explicit OFF geometry (its quote's frozen mode) states no visit K/V at all, while the same homes under an
//     unknown mode publish as before (the mode is never inferred from the homes or size.paged).
// CPU only.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/load_manifests.h"
#include "core/exec/seq_geometry.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "flyx/backend_abi.h"
#include "models/common/model_tree_builder.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;
using interfaces::KvHome;
using interfaces::PagedKvMode;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ManifestRequest;
using interfaces::ModuleKind;
using interfaces::ModuleNode;
using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::SessionKvGeometry;
using interfaces::WeightBlock;

namespace {

// ---- the mock backend ----------------------------------------------------------------------------------------------

struct Mock {
  int calls = 0;
  int rc = 0;                         // what seq_kv_geometry returns
  std::string error;                  // its last_error
  std::vector<int32_t> owner_homes;   // each cache's home under OWNER or LIVE (OFF: every cache FLYX_KV_HOME_ARENA)
  std::vector<int32_t> draft_homes;   // each drafter cache's, written after the target's (OFF: FLYX_KV_HOME_ARENA)
  int64_t kv_headroom = 32;           // kv_cap = max_ctx + kv_headroom
  int32_t rows_cap = INT32_MAX;
  int32_t wide_rows = 16;
  int32_t paged = 0;                        // flyx_seq_size::paged the dry build reports
  int32_t count_override = -1000;     // > -1000: the n_kv_home reported, whatever owner_homes holds
  int32_t second_count = -1;          // >= 0: what every call after the first reports as n_kv_home
  int32_t bad_home_at = -1;           // >= 0: that cache's home written as bad_home
  int32_t bad_home = 0;
  bool write_homes = true;
  std::vector<flyx_seq_layout> asked;  // the layouts asked (scalars only: per-cache pointers are the caller's)
};
Mock g;

int mock_seq_kv_geometry(flyx_bmodel* m, const flyx_seq_layout* layout, flyx_seq_size* out, int32_t* homes,
                         int32_t n) {
  ++g.calls;
  if (!m || !layout || !out || n < 0 || (n > 0 && !homes)) return -1;
  g.asked.push_back(*layout);
  if (g.rc != 0) return g.rc;
  *out = {};
  out->kv_cap = int64_t(layout->max_ctx) + g.kv_headroom;
  out->rows_cap = g.rows_cap;
  out->wide_rows = g.wide_rows;
  out->paged = g.paged;
  int32_t count = int32_t(g.owner_homes.size());
  if (g.count_override > -1000) count = g.count_override;
  if (g.second_count >= 0 && g.calls > 1) count = g.second_count;
  out->n_kv_home = count;
  out->n_draft_kv_home = int32_t(g.draft_homes.size());
  if (!g.write_homes) return 0;
  for (int32_t i = 0; i < std::min(n, count + out->n_draft_kv_home); ++i) {
    int32_t h = 0;
    if (layout->paged_kv == FLYX_PAGED_KV_OFF) {
      h = FLYX_KV_HOME_ARENA;
    } else if (i >= count) {
      h = g.draft_homes[size_t(i - count)];
    } else if (!g.owner_homes.empty()) {
      h = g.owner_homes[size_t(i) % g.owner_homes.size()];
    }
    if (i == g.bad_home_at) h = g.bad_home;
    homes[i] = h;
  }
  return 0;
}

const char* mock_last_error() { return g.error.c_str(); }

flyx_backend_api mock_api() {
  flyx_backend_api api{};
  api.abi_version = FLYX_BACKEND_ABI_VERSION;
  api.struct_size = uint32_t(sizeof(flyx_backend_api));
  api.last_error = mock_last_error;
  api.seq_kv_geometry = mock_seq_kv_geometry;
  return api;
}

void reset(std::vector<int32_t> owner_homes) {
  g = Mock{};
  g.owner_homes = std::move(owner_homes);
}

int model_a = 0, model_b = 0;  // two backend models (opaque handles)
flyx_bmodel* bm_a() { return reinterpret_cast<flyx_bmodel*>(&model_a); }
flyx_bmodel* bm_b() { return reinterpret_cast<flyx_bmodel*>(&model_b); }

flyx_seq_layout layout_of(int max_ctx, int32_t paged_kv) {
  flyx_seq_layout l{};
  l.max_ctx = max_ctx;
  l.device_positions = INT32_MAX;
  l.method = FLYX_KV_READ_ALL;
  l.paged_kv = paged_kv;
  return l;
}

bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

std::shared_ptr<const SessionKvGeometry> geometry_of(int64_t kv_cap, int wide_rows, std::vector<KvHome> homes) {
  auto g = std::make_shared<SessionKvGeometry>();
  g->kv_cap = kv_cap;
  g->rows_cap = INT32_MAX;
  g->wide_rows = wide_rows;
  g->cache_home = std::move(homes);
  return g;
}

// ---- conversion and query ------------------------------------------------------------------------------------------

void test_home_conversion() {
  KvHome h = KvHome::unknown;
  check(kv_home_from_abi(FLYX_KV_HOME_PAGED, &h) && h == KvHome::paged, "home: FLYX_KV_HOME_PAGED is paged");
  check(kv_home_from_abi(FLYX_KV_HOME_ARENA, &h) && h == KvHome::arena, "home: FLYX_KV_HOME_ARENA is arena");
  check(kv_home_from_abi(FLYX_KV_HOME_HOSTED_QSA, &h) && h == KvHome::hosted_qsa,
        "home: FLYX_KV_HOME_HOSTED_QSA is hosted_qsa");
  check(kv_home_from_abi(FLYX_KV_HOME_TIERED, &h) && h == KvHome::tiered, "home: FLYX_KV_HOME_TIERED is tiered");
  for (const int32_t bad : {0, -1, 5, 99}) {
    h = KvHome::paged;
    check(!kv_home_from_abi(bad, &h) && h == KvHome::paged, "home: " + std::to_string(bad) + " is no home, untouched");
  }
  // The count read must be the answer's.
  flyx_seq_size size{};
  size.kv_cap = 100;
  size.rows_cap = 8;
  size.wide_rows = 4;
  size.draft_ring_slots = 48;
  size.n_kv_home = 2;
  const int32_t homes[2] = {FLYX_KV_HOME_PAGED, FLYX_KV_HOME_ARENA};
  SessionKvGeometry out;
  out.kv_cap = 7;
  std::string err;
  check(!session_kv_geometry_from(size, homes, 1, &out, &err) &&
            contains(err, "counts 2 target and 0 drafter caches, 1 homes"),
        "conversion: a home count other than n_kv_home is refused");
  check(out.kv_cap == 7, "conversion: a refused answer writes nothing");
  check(session_kv_geometry_from(size, homes, 2, &out, &err) && out.kv_cap == 100 && out.rows_cap == 8 &&
            out.wide_rows == 4 && out.draft_ring_slots == 48 &&
            out.cache_home == std::vector<KvHome>{KvHome::paged, KvHome::arena},
        "conversion: capacity and homes carried as given");
  check(out.paged_kv_mode == PagedKvMode::unknown && !out.paged_kv_off(),
        "conversion: no mode asked, unknown (compatible), whatever the homes say");

  for (int slots : {-1, 100, 101}) {
    auto bad = size;
    bad.draft_ring_slots = slots;
    check(!session_kv_geometry_from(bad, homes, 2, &out, &err) && contains(err, "draft_ring_slots"),
          "conversion: reject a negative or out-of-range drafter ring");
  }

  // The OFF quote's mode is frozen only when asked, and an OFF answer contradicting it is refused whole.
  const int32_t arena_homes[2] = {FLYX_KV_HOME_ARENA, FLYX_KV_HOME_ARENA};
  flyx_seq_size off_size = size;
  off_size.paged = 0;
  check(session_kv_geometry_from(off_size, arena_homes, 2, &out, &err, PagedKvMode::off) && out.paged_kv_off() &&
            out.cache_home == std::vector<KvHome>{KvHome::arena, KvHome::arena},
        "conversion, OFF: the mode is frozen into the geometry");
  check(session_kv_geometry_from(off_size, arena_homes, 2, &out, &err) && !out.paged_kv_off(),
        "conversion: all-arena homes and paged 0 alone never infer OFF");
  out.kv_cap = 7;
  flyx_seq_size bound = off_size;
  bound.paged = 1;
  check(!session_kv_geometry_from(bound, arena_homes, 2, &out, &err, PagedKvMode::off) &&
            contains(err, "bound the paged slots (paged 1) under FLYX_PAGED_KV_OFF") && out.kv_cap == 7,
        "conversion, OFF: a paged dry build contradicts the quote, refused, nothing written");
  check(!session_kv_geometry_from(off_size, homes, 2, &out, &err, PagedKvMode::off) &&
            contains(err, "is paged, contradicting the FLYX_PAGED_KV_OFF") && out.kv_cap == 7,
        "conversion, OFF: a paged home contradicts the quote, refused, nothing written");

  // The drafters' homes follow the target's, each by its drafter ordinal, into a list of their own.
  flyx_seq_size drafted = size;
  drafted.n_draft_kv_home = 2;
  const int32_t all_homes[4] = {FLYX_KV_HOME_PAGED, FLYX_KV_HOME_ARENA, FLYX_KV_HOME_ARENA, FLYX_KV_HOME_PAGED};
  check(!session_kv_geometry_from(drafted, all_homes, 2, &out, &err) &&
            contains(err, "counts 2 target and 2 drafter caches, 2 homes"),
        "conversion: the drafters' homes must be read too");
  check(session_kv_geometry_from(drafted, all_homes, 4, &out, &err) &&
            out.cache_home == std::vector<KvHome>{KvHome::paged, KvHome::arena} &&
            out.draft_home == std::vector<KvHome>{KvHome::arena, KvHome::paged},
        "conversion: the target's homes, then the drafters' in a list of their own");
  const int32_t bad_draft[4] = {FLYX_KV_HOME_PAGED, FLYX_KV_HOME_ARENA, 0, FLYX_KV_HOME_PAGED};
  check(!session_kv_geometry_from(drafted, bad_draft, 4, &out, &err) &&
            contains(err, "drafter cache 0 has home 0 (the build placed it nowhere)"),
        "conversion: a drafter cache placed nowhere is refused, named as the drafters' own");
  const int32_t off_draft[4] = {FLYX_KV_HOME_ARENA, FLYX_KV_HOME_ARENA, FLYX_KV_HOME_ARENA, FLYX_KV_HOME_PAGED};
  check(!session_kv_geometry_from(drafted, off_draft, 4, &out, &err, PagedKvMode::off) &&
            contains(err, "drafter cache 1 is paged, contradicting the FLYX_PAGED_KV_OFF"),
        "conversion, OFF: a paged drafter home contradicts the quote too");
  auto negative = drafted;
  negative.n_draft_kv_home = -1;
  check(!session_kv_geometry_from(negative, all_homes, 1, &out, &err) && contains(err, "negative cache count"),
        "conversion: a negative drafter cache count is refused");
}

void test_separate_homes() {
  reset({FLYX_KV_HOME_PAGED, FLYX_KV_HOME_ARENA, FLYX_KV_HOME_HOSTED_QSA, FLYX_KV_HOME_TIERED, FLYX_KV_HOME_PAGED});
  const flyx_backend_api api = mock_api();
  flyx_seq_size size{};
  std::shared_ptr<const SessionKvGeometry> geo;
  std::string err;
  check(query_seq_geometry(&api, bm_a(), layout_of(4096, FLYX_PAGED_KV_OWNER), &size, &geo, &err) && err.empty(),
        "homes, OWNER: the query succeeds");
  check(geo && geo->kv_cap == 4096 + 32 && geo->rows_cap == INT32_MAX && geo->wide_rows == 16,
        "homes, OWNER: the dry build's kv_cap, rows_cap and wide_rows");
  check(geo && geo->cache_home == std::vector<KvHome>{KvHome::paged, KvHome::arena, KvHome::hosted_qsa,
                                                       KvHome::tiered, KvHome::paged},
        "homes, OWNER: each cache keeps its own home, in the per-cache order");
  check(size.n_kv_home == 5 && size.kv_cap == 4096 + 32, "homes, OWNER: the flyx_seq_size returned");
  check(g.calls == 1 && g.asked.size() == 1 && g.asked[0].paged_kv == FLYX_PAGED_KV_OWNER,
        "homes, OWNER: one dry build, the caller's paged_kv as given");
  check(geo && geo->paged_kv_mode == PagedKvMode::unknown && !geo->paged_kv_off(),
        "homes, OWNER: no OFF fact frozen (the mode stays unknown, compatible)");

  std::shared_ptr<const SessionKvGeometry> off;
  check(query_seq_geometry(&api, bm_a(), layout_of(4096, FLYX_PAGED_KV_OFF), nullptr, &off, &err),
        "homes, OFF: the query succeeds (no flyx_seq_size asked for)");
  check(off && off->cache_home == std::vector<KvHome>(5, KvHome::arena) && g.asked.back().paged_kv == FLYX_PAGED_KV_OFF,
        "homes, OFF: every cache in the session's own memory, the OFF layout asked");
  check(off && off->paged_kv_mode == PagedKvMode::off && off->paged_kv_off(),
        "homes, OFF: the successful quote freezes the OFF fact into the geometry");
  check(geo->cache_home[0] == KvHome::paged, "homes: the OWNER geometry handed out is unchanged by the OFF query");
  check(geo->draft_home.empty() && off->draft_home.empty(), "homes: no drafter cache, no drafter home");

  g.draft_homes = {FLYX_KV_HOME_PAGED, FLYX_KV_HOME_ARENA};
  std::shared_ptr<const SessionKvGeometry> drafted;
  check(query_seq_geometry(&api, bm_a(), layout_of(4096, FLYX_PAGED_KV_OWNER), &size, &drafted, &err) &&
            drafted && drafted->cache_home == geo->cache_home &&
            drafted->draft_home == std::vector<KvHome>{KvHome::paged, KvHome::arena} && size.n_draft_kv_home == 2,
        "homes, OWNER: the drafters' homes read after the target's, in their own list");
  std::shared_ptr<const SessionKvGeometry> drafted_off;
  check(query_seq_geometry(&api, bm_a(), layout_of(4096, FLYX_PAGED_KV_OFF), nullptr, &drafted_off, &err) &&
            drafted_off && drafted_off->draft_home == std::vector<KvHome>(2, KvHome::arena),
        "homes, OFF: every drafter cache in the session's own memory");

  flyx_seq_size only_size{};
  check(query_seq_geometry(&api, bm_a(), layout_of(2048, FLYX_PAGED_KV_LIVE), &only_size, nullptr, &err) &&
            only_size.kv_cap == 2048 + 32,
        "homes: the size alone may be asked for");
}

void test_errors() {
  const flyx_backend_api good = mock_api();
  const auto sentinel = geometry_of(1, 1, {KvHome::arena});
  const auto refused_untouched = [&](const flyx_backend_api& api, const std::string& tag, const std::string& want) {
    flyx_seq_size size{};
    size.kv_cap = 777;
    std::shared_ptr<const SessionKvGeometry> geo = sentinel;
    std::string err;
    const bool ok = query_seq_geometry(&api, bm_a(), layout_of(4096, FLYX_PAGED_KV_OWNER), &size, &geo, &err);
    check(!ok, tag + ": refused");
    check(contains(err, want), tag + ": the error says why (\"" + err + "\")");
    check(size.kv_cap == 777 && geo == sentinel, tag + ": nothing written");
  };

  reset({FLYX_KV_HOME_PAGED, FLYX_KV_HOME_ARENA});
  g.rc = -1;
  g.error = "seq_size: no such FLYX_PAGED_KV_* mode";
  refused_untouched(good, "backend refusal", "no such FLYX_PAGED_KV_* mode");
  refused_untouched(good, "backend refusal, rc", "rc -1");
  g.error.clear();
  refused_untouched(good, "backend refusal without a message", "seq_kv_geometry refused");
  flyx_backend_api no_last_error = good;
  no_last_error.last_error = nullptr;
  refused_untouched(no_last_error, "backend refusal, no last_error entry", "seq_kv_geometry refused");

  struct Bad {
    std::string tag;
    std::string want;
    void (*set)();
  };
  const Bad bad[] = {
      {"kv_cap 0", "no kv_cap", [] { g.kv_headroom = -4096; }},
      {"rows_cap 0", "no rows_cap", [] { g.rows_cap = 0; }},
      {"wide_rows 0", "no wide_rows", [] { g.wide_rows = 0; }},
      {"a home 0", "placed it nowhere", [] { g.bad_home_at = 1, g.bad_home = 0; }},
      {"a home 9", "no FLYX_KV_HOME_*", [] { g.bad_home_at = 0, g.bad_home = 9; }},
      {"no homes written", "placed it nowhere", [] { g.write_homes = false; }},
      {"a negative cache count", "negative cache count", [] { g.count_override = -1; }},
      {"kv_cap short of max_ctx", "holds fewer positions than the layout's 4096", [] { g.kv_headroom = -1; }},
  };
  for (const Bad& b : bad) {
    reset({FLYX_KV_HOME_PAGED, FLYX_KV_HOME_ARENA});
    b.set();
    refused_untouched(good, "bad answer, " + b.tag, b.want);
  }

  // An OFF quote whose answer bound the slots or paged a home contradicts the mode it was asked under: refused.
  const auto off_refused = [&](const std::string& tag, const std::string& want) {
    flyx_seq_size size{};
    size.kv_cap = 777;
    std::shared_ptr<const SessionKvGeometry> geo = sentinel;
    std::string err;
    const bool ok = query_seq_geometry(&good, bm_a(), layout_of(4096, FLYX_PAGED_KV_OFF), &size, &geo, &err);
    check(!ok && contains(err, want) && size.kv_cap == 777 && geo == sentinel,
          tag + ": refused, nothing written (\"" + err + "\")");
  };
  reset({FLYX_KV_HOME_ARENA, FLYX_KV_HOME_ARENA});
  g.paged = 1;
  off_refused("bad answer, OFF with paged 1", "bound the paged slots (paged 1) under FLYX_PAGED_KV_OFF");
  reset({FLYX_KV_HOME_ARENA, FLYX_KV_HOME_ARENA});
  g.bad_home_at = 0;
  g.bad_home = FLYX_KV_HOME_PAGED;
  off_refused("bad answer, OFF with a paged home", "is paged, contradicting the FLYX_PAGED_KV_OFF");

  // A model of more caches than the first ask holds is asked again; the same layout counting otherwise is refused.
  reset(std::vector<int32_t>(300, FLYX_KV_HOME_ARENA));
  g.second_count = 299;
  refused_untouched(good, "unstable cache count", "counted 300 and 0, then 299 and 0 target and drafter caches");
  check(g.calls == 2, "unstable cache count: two dry builds");
}

void test_many_caches() {
  for (const int caches : {256, 257, 300}) {
    std::vector<int32_t> homes;
    for (int i = 0; i < caches; ++i) homes.push_back(i % 2 ? FLYX_KV_HOME_ARENA : FLYX_KV_HOME_PAGED);
    reset(homes);
    const flyx_backend_api api = mock_api();
    std::shared_ptr<const SessionKvGeometry> geo;
    std::string err;
    const std::string tag = std::to_string(caches) + " caches";
    check(query_seq_geometry(&api, bm_a(), layout_of(1024, FLYX_PAGED_KV_OWNER), nullptr, &geo, &err), tag + ": read");
    check(geo && int(geo->cache_home.size()) == caches && geo->cache_home.back() == (caches % 2 ? KvHome::paged
                                                                                                  : KvHome::arena),
          tag + ": every home read");
    check(g.calls == (caches > 256 ? 2 : 1), tag + ": a second dry build only past the first ask's room");
  }
  // The first ask's room holds the target's homes and the drafters' together.
  reset(std::vector<int32_t>(250, FLYX_KV_HOME_ARENA));
  g.draft_homes.assign(10, FLYX_KV_HOME_ARENA);
  g.draft_homes.back() = FLYX_KV_HOME_PAGED;
  const flyx_backend_api api = mock_api();
  std::shared_ptr<const SessionKvGeometry> geo;
  std::string err;
  check(query_seq_geometry(&api, bm_a(), layout_of(1024, FLYX_PAGED_KV_OWNER), nullptr, &geo, &err) && geo &&
            geo->cache_home.size() == 250 && geo->draft_home.size() == 10 && geo->draft_home.back() == KvHome::paged &&
            g.calls == 2,
        "250 target and 10 drafter caches: asked again with room for every home, each read");
}

void test_missing() {
  reset({FLYX_KV_HOME_PAGED});
  const flyx_backend_api good = mock_api();
  const auto missing = [&](const flyx_backend_api* api, flyx_bmodel* bm, const std::string& tag,
                           const std::string& want) {
    std::shared_ptr<const SessionKvGeometry> geo;
    std::string err;
    const int before = g.calls;
    check(!query_seq_geometry(api, bm, layout_of(4096, FLYX_PAGED_KV_OWNER), nullptr, &geo, &err), tag + ": refused");
    check(contains(err, want), tag + ": the error names what is missing (\"" + err + "\")");
    check(!geo && g.calls == before, tag + ": nothing written, the backend never called");
  };
  missing(nullptr, bm_a(), "no backend table", "flyx_backend_api::seq_kv_geometry, ABI 113");
  flyx_backend_api no_entry = good;
  no_entry.seq_kv_geometry = nullptr;
  missing(&no_entry, bm_a(), "no seq_kv_geometry entry", "flyx_backend_api::seq_kv_geometry, ABI 113");
  flyx_backend_api abi112 = good;
  abi112.abi_version = 112u;
  missing(&abi112, bm_a(), "an ABI 112 table", "ABI 113");
  flyx_backend_api short_table = good;
  short_table.struct_size = uint32_t(offsetof(flyx_backend_api, seq_kv_geometry));
  missing(&short_table, bm_a(), "a table without the entry's room", "ABI 113");
  missing(&good, nullptr, "no backend model", "no backend model");
}

// ---- the load's snapshot -------------------------------------------------------------------------------------------

void test_layout_change() {
  reset({FLYX_KV_HOME_PAGED, FLYX_KV_HOME_ARENA, FLYX_KV_HOME_TIERED});
  const flyx_backend_api api = mock_api();
  LoadKvGeometry snap;
  check(!snap.get(), "snapshot: none before a load asks");

  std::vector<int32_t> dev = {8192, 4096, 8192};
  flyx_seq_layout a = layout_of(8192, FLYX_PAGED_KV_OWNER);
  a.n_device_positions = int32_t(dev.size());
  a.device_positions_per_cache = dev.data();
  bool asked = false;
  std::string err;
  check(snap.refresh(&api, bm_a(), a, &err, &asked) && asked && g.calls == 1, "snapshot: the first layout is asked");
  const auto first = snap.get();
  check(first && first->kv_cap == 8192 + 32 && first->cache_home.size() == 3, "snapshot: the first layout's geometry");

  std::vector<int32_t> dev_copy = dev;
  flyx_seq_layout same = a;
  same.device_positions_per_cache = dev_copy.data();
  check(snap.refresh(&api, bm_a(), same, &err, &asked) && !asked && g.calls == 1 && snap.get() == first,
        "snapshot: the same layout (its per-cache entries in another array) asks nothing");

  // The snapshot keeps the layout by value: the caller's array changes after the ask, and the layout is another one now.
  dev[1] = 1024;
  check(snap.refresh(&api, bm_a(), a, &err, &asked) && asked && g.calls == 2,
        "snapshot: a per-cache change asks again");
  check(g.asked.back().device_positions_per_cache && g.asked.back().device_positions_per_cache[1] == 1024,
        "snapshot: the changed layout is what the backend is asked");

  flyx_seq_layout wider = a;
  wider.max_ctx = 16384;
  check(snap.refresh(&api, bm_a(), wider, &err, &asked) && asked && snap.get()->kv_cap == 16384 + 32,
        "snapshot: a longer context asks again and is sized from it");
  check(first->kv_cap == 8192 + 32 && first->cache_home.size() == 3,
        "snapshot: a geometry handed out before never changes (immutable)");

  flyx_seq_layout off = wider;
  off.paged_kv = FLYX_PAGED_KV_OFF;
  check(snap.refresh(&api, bm_a(), off, &err, &asked) && asked &&
            snap.get()->cache_home == std::vector<KvHome>(3, KvHome::arena) &&
            snap.get()->paged_kv_mode == PagedKvMode::off,
        "snapshot: another paged_kv asks again (OFF: every cache in the session's memory, its mode frozen)");

  check(snap.refresh(&api, bm_b(), off, &err, &asked) && asked, "snapshot: another backend model asks again");
  check(snap.refresh(&api, bm_b(), off, &err, &asked) && !asked, "snapshot: and then keeps its answer");

  // A failed ask on a changed layout drops the snapshot: no geometry of another layout is ever used.
  g.rc = -1;
  g.error = "dry build failed";
  flyx_seq_layout longer = off;
  longer.max_ctx = 32768;
  check(!snap.refresh(&api, bm_b(), longer, &err, &asked) && !asked && contains(err, "dry build failed"),
        "snapshot: a refused layout fails with the backend's reason");
  check(!snap.get() && snap.size().kv_cap == 0, "snapshot: and is dropped");
  g.rc = 0;
  check(snap.refresh(&api, bm_b(), longer, &err, &asked) && asked && snap.get()->kv_cap == 32768 + 32,
        "snapshot: the same layout is asked again once the backend answers");
  snap.clear();
  check(!snap.get(), "snapshot: cleared");

  // Layout equality: a null or empty per-cache array is the scalar broadcast either way.
  flyx_seq_layout x = layout_of(4096, FLYX_PAGED_KV_OWNER);
  flyx_seq_layout y = x;
  y.n_device_positions = 3;  // a count without an array
  check(seq_layouts_equal(x, y), "layouts: a count without an array is the broadcast");
  y.device_positions_per_cache = dev.data();
  check(!seq_layouts_equal(x, y), "layouts: per-cache entries differ from the broadcast");
  y = x;
  y.strata_from = 100;
  check(!seq_layouts_equal(x, y), "layouts: strata_from differs");
}

void test_default_geometry() {
  const auto load = geometry_of(4096 + 32, 16, {KvHome::paged, KvHome::paged});
  const auto off = geometry_of(4096 + 32, 16, {KvHome::arena, KvHome::arena});
  ManifestRequest none;
  check(with_default_kv_geometry(none, load).kv_geometry == load,
        "default: a request without a geometry gets the load's");
  ManifestRequest explicit_off;
  explicit_off.kv_geometry = off;
  check(with_default_kv_geometry(explicit_off, load).kv_geometry == off,
        "default: an explicit OFF geometry is never replaced");
  auto off_mode = std::make_shared<SessionKvGeometry>(*off);
  off_mode->paged_kv_mode = PagedKvMode::off;
  ManifestRequest explicit_off_mode;
  explicit_off_mode.kv_geometry = off_mode;
  check(with_default_kv_geometry(explicit_off_mode, load).kv_geometry == off_mode && off_mode->paged_kv_off() &&
            !load->paged_kv_off(),
        "default: an OFF-mode geometry keeps its own, and a handmade one stays unknown");
  check(!with_default_kv_geometry(none, nullptr).kv_geometry, "default: no snapshot leaves the static sizing");

  check(load_capacity_round_rows(nullptr) == FLYX_MAX_WIDE_ROWS, "capacity: unbound, FLYX_MAX_WIDE_ROWS as before");
  check(load_capacity_round_rows(load.get()) == 16, "capacity: a bound session's wide_rows");
  check(load_capacity_round_rows(geometry_of(1, 1000, {}).get()) == FLYX_MAX_WIDE_ROWS,
        "capacity: never past FLYX_MAX_WIDE_ROWS");
  check(load_capacity_round_rows(geometry_of(1, 0, {}).get()) == FLYX_MAX_WIDE_ROWS,
        "capacity: no wide_rows (refused by the model) keeps FLYX_MAX_WIDE_ROWS");
}

// ---- a hosted QSA ring caps one prefill pass -----------------------------------------------------------------------

void test_hosted_prefill_cap() {
  const auto geo = [](int rows_cap, int wide_rows, std::vector<KvHome> homes) {
    SessionKvGeometry g;
    g.kv_cap = 8192 + 32;
    g.rows_cap = rows_cap;
    g.wide_rows = wide_rows;
    g.cache_home = std::move(homes);
    return g;
  };
  // One hosted cache among others: an 8192-row single pass becomes passes of the ring's 512 rows.
  const SessionKvGeometry mixed = geo(512, 16, {KvHome::paged, KvHome::hosted_qsa, KvHome::arena});
  check(prefill_pass_rows_cap(8192, &mixed) == 512, "hosted pass: 8192 rows over a 512 ring take passes of 512");
  check(prefill_pass_rows_cap(INT32_MAX, &mixed) == 512, "hosted pass: an unbounded backend cap takes the ring");
  check(prefill_pass_rows_cap(256, &mixed) == 256, "hosted pass: a short context's own width stands");
  const SessionKvGeometry wide_ring = geo(8192, 16, {KvHome::hosted_qsa});
  check(prefill_pass_rows_cap(4096, &wide_ring) == 4096, "hosted pass: a ring wider than the cap leaves the cap");
  // The decode round's width is wide_rows, untouched by the pass cap.
  check(load_capacity_round_rows(&mixed) == 16, "hosted pass: the capacity round stays wide_rows");

  // No hosted cache: rows_cap is a sub-pass width, never a pass cap.
  const SessionKvGeometry plain = geo(512, 16, {KvHome::paged, KvHome::arena, KvHome::tiered});
  check(prefill_pass_rows_cap(8192, &plain) == 8192, "hosted pass: no hosted_qsa home, the cap stands");

  // Missing or invalid geometry: nothing is capped and nothing is hidden.
  check(prefill_pass_rows_cap(8192, nullptr) == 8192, "hosted pass: no geometry, the cap stands");
  const SessionKvGeometry no_rows = geo(0, 16, {KvHome::hosted_qsa});
  check(prefill_pass_rows_cap(8192, &no_rows) == 8192, "hosted pass: no stated rows_cap, the cap stands");
  ManifestRequest req;
  req.kv_geometry = std::make_shared<const SessionKvGeometry>(no_rows);
  check(!interfaces::kv_geometry_refusal(req, 1).empty(),
        "hosted pass: a geometry with no rows_cap is still refused where it is bound");
  const SessionKvGeometry no_homes = geo(512, 16, {});
  check(prefill_pass_rows_cap(8192, &no_homes) == 8192, "hosted pass: no homes named, the cap stands");
  check(prefill_pass_rows_cap(0, &mixed) == 0, "hosted pass: a non-positive cap is the caller's sentinel, untouched");

  // As the backend states it: the mock's rows_cap and homes arrive through the same conversion the load uses.
  reset({FLYX_KV_HOME_PAGED, FLYX_KV_HOME_HOSTED_QSA, FLYX_KV_HOME_ARENA});
  g.rows_cap = 512;
  const flyx_backend_api api = mock_api();
  std::shared_ptr<const SessionKvGeometry> asked;
  std::string err;
  check(query_seq_geometry(&api, bm_a(), layout_of(8192, FLYX_PAGED_KV_OWNER), nullptr, &asked, &err) && asked,
        "hosted pass: the hosted geometry is read");
  const int ctx_cap = std::min(8192, 16384);  // the load's min(ctx, backend_max_prefill_rows)
  check(prefill_pass_rows_cap(ctx_cap, asked.get()) == 512,
        "hosted pass: the load's widest single pass is the ring, at the full 8192 context");
}

// ---- the shared generator sized from the snapshot ------------------------------------------------------------------

constexpr int kHidden = 256;
constexpr int kNkv = 2, kHeadDim = 64;

std::vector<interfaces::WorkspaceOp> no_ws(int, bool) { return {}; }

WeightBlock weight(const std::string& name, ObjectKind kind, uint64_t bytes) {
  WeightBlock wb;
  wb.name = name;
  wb.kind = kind;
  wb.bytes = bytes;
  return wb;
}

// embed, two layers (full attention with its K/V + MLP), head and a drafter.
ModuleNode build_tree() {
  models::common::ModelTreeBuilder tb;
  ModuleNode root = tb.make_node("seq_geometry_synth", ModuleKind::model);
  root.dims.hidden = kHidden;
  root.children.push_back(tb.make_embed(kHidden, 1024, 1ull << 20, FLYX_DT_GGML_Q8_0, no_ws));
  ModuleNode body = tb.make_node("layers", ModuleKind::sequence);
  body.dims.hidden = kHidden;
  for (int p = 0; p < 2; ++p) {
    const std::string lp = "L" + std::to_string(p);
    ModuleNode layer = tb.make_node(lp, ModuleKind::layer, p);
    layer.dims.hidden = kHidden;
    ModuleNode a = tb.make_node(lp + ".attn", ModuleKind::attention, p);
    a.dims.hidden = kHidden;
    a.dims.n_heads = 4;
    a.dims.n_kv = kNkv;
    a.dims.head_dim = kHeadDim;
    a.weights.push_back(weight(lp + " attn dense", ObjectKind::dense_weights, 2ull << 20));
    interfaces::KvCache kv{};
    kv.n_kv = kNkv;
    kv.head_dim = kHeadDim;
    models::common::ModelTreeBuilder::add_kv_states(a, kv, /*attach_rebuildable_draft_2bit=*/false);
    a.scratch_fn = no_ws;
    layer.children.push_back(std::move(a));
    ModuleNode mlp = tb.make_node(lp + ".mlp", ModuleKind::mlp, p);
    mlp.dims.hidden = kHidden;
    mlp.dims.inter = 512;
    mlp.weights.push_back(weight(lp + " mlp dense", ObjectKind::dense_weights, 3ull << 20));
    mlp.scratch_fn = no_ws;
    layer.children.push_back(std::move(mlp));
    body.children.push_back(std::move(layer));
  }
  root.children.push_back(std::move(body));
  root.children.push_back(tb.make_head(kHidden, 1024, 1ull << 20, /*tied=*/false, 0, true, FLYX_DT_GGML_Q8_0, no_ws));
  ModuleNode dr = tb.make_node("drafter", ModuleKind::drafter);
  dr.dims.hidden = kHidden;
  dr.dims.n_heads = 4;
  dr.dims.n_kv = kNkv;
  dr.dims.head_dim = kHeadDim;
  dr.dims.inter = 512;
  dr.dims.top_k = 4;
  dr.dims.shared_inter = 1024;
  dr.weights.push_back(weight("drafter", ObjectKind::drafter_weights, 1ull << 20));
  root.children.push_back(std::move(dr));
  return root;
}

ManifestRequest primary_request(int rows, bool speculation) {
  ManifestRequest r;
  r.phase = ManifestPhase::prefill;
  r.order = ManifestOrder::pass_by_pass;
  r.rows = rows;
  r.pass_rows = rows;
  r.context = rows;
  r.speculation = speculation;
  r.kv_format = kv_storage::KvFormat::binary16;
  return r;
}

std::vector<uint64_t> kv_exact_bytes(const ResourceManifest& m) {
  std::vector<uint64_t> out;
  for (const auto& o : m.objects)
    if (o.kind == ObjectKind::kv_exact) out.push_back(o.bytes);
  return out;
}

void test_tree_sized_from_geometry() {
  const ModuleNode tree = build_tree();
  reset({FLYX_KV_HOME_PAGED, FLYX_KV_HOME_PAGED});
  g.kv_headroom = 100;  // the backend's own headroom: not what the static sizing would assume
  const flyx_backend_api api = mock_api();
  LoadKvGeometry snap;
  std::string err;
  check(snap.refresh(&api, bm_a(), layout_of(4096, FLYX_PAGED_KV_OWNER), &err), "tree: the load's geometry asked");
  const auto geo = snap.get();
  const auto build = [&](const ManifestRequest& r) {
    return models::common::generate_tree_manifest(tree, with_default_kv_geometry(r, geo), {})
        .manifest;
  };
  // K and V are one object each a visit (one bf16 plane of kv_cap slots: no FP8 scales with kv_fp8 off).
  const auto plane_of = [](int64_t kv_cap) {
    return uint64_t(kv_cap) * uint64_t(kNkv * kHeadDim) * sizeof(uint16_t);
  };
  const uint64_t want = plane_of(geo->kv_cap);
  for (const bool spec : {false, true}) {
    const std::string tag = spec ? "tree, drafter" : "tree, no drafter";
    ManifestRequest primary = primary_request(4096, spec);
    primary.kv_geometry = geo;
    const exec::LoadManifests lm =
        exec::build_load_manifests(primary, true, 0, load_capacity_round_rows(geo.get()), build);
    check(lm.error.empty() && lm.stated, tag + ": the load's manifests are stated (" + lm.error + ")");
    check(lm.decode_round_rows == 16 && lm.capacity_refusal.empty(),
          tag + ": the capacity round is the session's wide_rows");
    const std::vector<uint64_t> pre = kv_exact_bytes(lm.prefill), dec = kv_exact_bytes(lm.decode);
    check(pre.size() == 4 && pre == dec, tag + ": one K/V size for every manifest of the session");
    check(std::all_of(pre.begin(), pre.end(), [&](uint64_t b) { return b == want; }) && !pre.empty(),
          tag + ": each K/V plane holds the session's kv_cap positions");
  }
  // FLYX_MAX_WIDE_ROWS past the session's widest round: a drafter's load fails with the model's reason (the capacity
  // must follow wide_rows), and without one only a one-row round would be reserved.
  ManifestRequest spec_primary = primary_request(4096, true);
  spec_primary.kv_geometry = geo;
  const exec::LoadManifests wide = exec::build_load_manifests(spec_primary, true, 0, FLYX_MAX_WIDE_ROWS, build);
  check(contains(wide.error, "wider than its wide_rows 16"), "tree, drafter, 64-row capacity: the load fails");
  ManifestRequest plain_primary = primary_request(4096, false);
  plain_primary.kv_geometry = geo;
  const exec::LoadManifests one = exec::build_load_manifests(plain_primary, true, 0, FLYX_MAX_WIDE_ROWS, build);
  check(one.error.empty() && one.decode_round_rows == 1,
        "tree, no drafter, 64-row capacity: only the one-row round would be held (why the capacity is wide_rows)");

  // A geometry naming fewer caches than the tree declares: the load fails with the model's reason.
  reset({FLYX_KV_HOME_PAGED});
  LoadKvGeometry short_snap;
  check(short_snap.refresh(&api, bm_a(), layout_of(4096, FLYX_PAGED_KV_OWNER), &err), "tree: a one-cache geometry");
  const auto short_geo = short_snap.get();
  ManifestRequest short_primary = primary_request(4096, false);
  short_primary.kv_geometry = short_geo;
  const exec::LoadManifests short_lm = exec::build_load_manifests(
      short_primary, true, 0, load_capacity_round_rows(short_geo.get()), [&](const ManifestRequest& r) {
        return models::common::generate_tree_manifest(tree, with_default_kv_geometry(r, short_geo), {})
            .manifest;
      });
  check(contains(short_lm.error, "cache_home names 1 caches; the manifest declares 2") && !short_lm.stated,
        "tree, short cache_home: the load fails with the model's reason, nothing stated");

  // A planner's request without a geometry is sized from the load's; an explicit OFF geometry keeps its own.
  reset({FLYX_KV_HOME_PAGED, FLYX_KV_HOME_PAGED});
  g.kv_headroom = 100;
  std::shared_ptr<const SessionKvGeometry> off;
  check(query_seq_geometry(&api, bm_a(), layout_of(8192, FLYX_PAGED_KV_OFF), nullptr, &off, &err),
        "tree: an OFF session's geometry");
  ManifestRequest planner = primary_request(512, false);
  planner.context = 4096;
  const ResourceManifest defaulted = build(planner);
  ManifestRequest own = planner;
  own.kv_geometry = off;
  const ResourceManifest explicit_m = build(own);
  check(!kv_exact_bytes(defaulted).empty() && kv_exact_bytes(defaulted)[0] == want,
        "tree: a request without a geometry is sized from the load's");
  // The OFF quote froze its mode: the shared generator states no visit K/V for that session (the quote priced the
  // caches in its own memory already), while the same homes under an unknown mode publish as before.
  check(off && off->paged_kv_off() && explicit_m.refusal.empty() && kv_exact_bytes(explicit_m).empty(),
        "tree: an explicit OFF session's geometry states no visit K/V objects");
  bool off_uses_legal = true;
  for (const auto& st : explicit_m.steps)
    for (const auto& u : st.uses)
      off_uses_legal = off_uses_legal && u.object >= 0 && size_t(u.object) < explicit_m.objects.size() &&
                       explicit_m.objects[size_t(u.object)].kind != ObjectKind::kv_exact;
  check(off_uses_legal, "tree, OFF: no step uses a visit K/V object (objects and uses excluded together)");
  ManifestRequest unknown_arena = planner;
  unknown_arena.kv_geometry = geometry_of(off->kv_cap, 16, {KvHome::arena, KvHome::arena});
  const ResourceManifest unknown_m = build(unknown_arena);
  check(!kv_exact_bytes(unknown_m).empty() && kv_exact_bytes(unknown_m)[0] == plane_of(off->kv_cap),
        "tree: all-arena homes under an unknown mode still publish (OFF is never inferred from the homes)");
}

}  // namespace

int main() {
  test_home_conversion();
  test_separate_homes();
  test_errors();
  test_many_caches();
  test_missing();
  test_layout_change();
  test_default_geometry();
  test_hosted_prefill_cap();
  test_tree_sized_from_geometry();
  return flyx::test::finish("seq_geometry_test");
}
