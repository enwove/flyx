// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A session's hosted K/V fetch (KvHome::hosted_qsa: no manifest object, the backend's model-level prompt-row quote) on
// the prefill transfer timeline.  Pure CPU, synthetic manifests:
//   * attribute_hosted_fetch: the quote's bytes for the rows past the native dense prefix, slice by slice on the steps
//     that read by a native selection (a dense prefix crossed inside a pass, sub-batch slices, several visits, the
//     remainder a byte each), exactly the pass's bytes in total; nothing without a geometry, a hosted home, a quote
//     or a row past the prefix; serial (the old rule) without a reader, with a reader stating no rows, or with
//     readers whose slices do not tile the pass; never a Strata (low-bit) step;
//   * price_walk_pass: the same bytes in different windows -- an idle link (the additive price to the bit, whatever
//     the split), a pull wait with spare link (hidden), the same wait on a link the pull fills (not hidden), a pull
//     the next step needs (worse than additive), a D2H write-back (other direction: hidden behind the drain) and the
//     same write-back under a host DDR cap (shared); a Keep::host_read read and the fetch in one step; no fetch (an
//     empty or all-zero vector) is the old price to the bit; a vector of another length is refused;
//   * propose_deeper_prefill_depth replays the fetch as compute;
//   * PrefillPricing: no hosted fetch (no geometry, paged homes, a zero quote, every row inside the prefix) prices
//     every quote to the bit as without one; compute-only passes cost their walk plus bytes / rate; a streaming
//     candidate's passes equal independent price_walk_pass calls on the attributed speeds (each byte once, the last
//     pass's fetch inside its ttft, never added again); a manifest without readers falls back to the old serial
//     block; the fetch's bytes never enter the traffic key.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/interfaces/kv_indexer.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/prefill_passes.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_projection.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::plan;
using flyx::test::check;
using interfaces::Access;
using interfaces::KvHome;
using interfaces::KvIndexerSpec;
using interfaces::ManifestOrder;
using interfaces::ManifestPhase;
using interfaces::ObjectKind;
using interfaces::OwnerKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;
using interfaces::SessionKvGeometry;
using interfaces::StepKind;
using interfaces::StepUse;

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kKvRow = 1024;
constexpr int64_t kCtxCap = 131072;
constexpr uint64_t kWsPerRow = 4096;
constexpr double kH2d = double(10 * kMiB);  // B/ms
constexpr double kFlopsPerMs = 1e6;
constexpr uint64_t kRowQuote = 1000;     // the session's prompt-row quote (every hosted cache together)
constexpr int64_t kDensePrefix = 80;     // the native selection's: 4 blocks of 16 kept, one block past them

bool near(double a, double b) { return std::abs(a - b) <= 1e-9 * std::max(1.0, std::abs(b)); }

KvIndexerSpec native_spec() {
  KvIndexerSpec s;
  s.name = "native-16x4";
  s.bits_per_elem = 0;
  s.block_tokens = 16;
  s.keep_blocks = 4;
  s.native = true;
  return s;
}

KvIndexerSpec strata_spec() {
  KvIndexerSpec s;  // the optional low-bit copy: a ratio budget, never native
  s.name = "strata-2bit";
  return s;
}

std::shared_ptr<const SessionKvGeometry> geometry(uint64_t row_quote, KvHome home = KvHome::hosted_qsa) {
  auto g = std::make_shared<SessionKvGeometry>();
  g->kv_cap = kCtxCap;
  g->rows_cap = 1 << 20;
  g->wide_rows = 64;
  g->cache_home = {home, KvHome::paged};
  g->hosted_round_row_bytes = 3 * row_quote;
  g->hosted_prompt_row_bytes = row_quote;
  return g;
}

// ---------------------------------------------------------------------------------------------------------------
// attribute_hosted_fetch

struct StepSpec {
  StepKind kind = StepKind::layer;
  int visit = 0;
  int64_t pos = 0;
  int rows = 0;
  int indexer = -1;  // into the manifest's kv_indexers
};

ResourceManifest steps_manifest(const std::vector<StepSpec>& specs, std::vector<KvIndexerSpec> indexers) {
  ResourceManifest m;
  m.kv_indexers = std::move(indexers);
  ResourceObject o;
  o.name = "w";
  o.kind = ObjectKind::dense_weights;
  o.owner = {OwnerKind::layer, 0};
  o.bytes = kMiB;
  m.add_object(o);
  for (const StepSpec& sp : specs) {
    ResourceStep s;
    s.kind = sp.kind;
    s.name = "s";
    s.visit = sp.kind == StepKind::layer ? sp.visit : -1;
    s.physical_layer = s.visit;
    s.rows = sp.rows;
    s.pos_begin = sp.pos;
    s.phase = ManifestPhase::prefill;
    s.kv_indexer = sp.indexer;
    s.uses.push_back(StepUse{0, 0, kMiB, Access::read});
    m.steps.push_back(std::move(s));
  }
  m.visits = 4;
  return m;
}

uint64_t sum(const std::vector<uint64_t>& v) { return std::accumulate(v.begin(), v.end(), uint64_t(0)); }

void test_attribution() {
  const auto g = geometry(kRowQuote);
  // embed, two native readers, a Strata step, a dense attention step, head: one pass-major slice.
  auto pass = [](int64_t pos, int rows) {
    return steps_manifest({{StepKind::embed, -1, pos, rows, -1},
                           {StepKind::layer, 0, pos, rows, 0},
                           {StepKind::layer, 1, pos, rows, 0},
                           {StepKind::layer, 2, pos, rows, 1},
                           {StepKind::layer, 3, pos, rows, -1},
                           {StepKind::head, -1, pos, 1, -1}},
                          {native_spec(), strata_spec()});
  };
  check(pass(0, 1).native_sparse_from_tokens() == kDensePrefix, "the fixture's dense prefix is 80 rows");

  {  // [0, 100): 20 rows past the prefix, split over the two native readers only.
    auto mixed = pass(0, 100);
    mixed.kv_indexers.push_back(KvIndexerSpec::grouped_indexer(4, 2));
    mixed.steps[1].indexed_cache = 1;  // paged, its smaller dense prefix must not start the hosted charge
    mixed.steps[1].kv_indexer = int(mixed.kv_indexers.size()) - 1;
    mixed.steps[2].indexed_cache = 0;
    const auto hosted = attribute_hosted_fetch(mixed, g.get(), 0, 100);
    check(mixed.native_sparse_from_tokens() < kDensePrefix && hosted_sparse_prefix(mixed, *g) == kDensePrefix &&
              hosted.reader_steps == 1 && hosted.bytes == 20 * kRowQuote && hosted.step_bytes.size() == 6 &&
              hosted.step_bytes[1] == 0 && hosted.step_bytes[2] == hosted.bytes,
          "mixed homes: only the hosted native cache controls its dense prefix and pays the fetch");
    const HostedFetchAttribution a = attribute_hosted_fetch(pass(0, 100), g.get(), 0, 100);
    check(a.placement == HostedFetchPlacement::steps && a.bytes == 20 * kRowQuote && a.reader_steps == 2 &&
              a.slices == 1,
          "one slice: the rows past the dense prefix, on the native readers");
    check(a.step_bytes.size() == 6 && a.step_bytes[1] == 10 * kRowQuote && a.step_bytes[2] == 10 * kRowQuote &&
              a.step_bytes[0] == 0 && a.step_bytes[3] == 0 && a.step_bytes[4] == 0 && a.step_bytes[5] == 0,
          "embed, head, a Strata step and a dense attention step fetch nothing");
    check(sum(a.step_bytes) == a.bytes &&
              double(a.bytes) == g->hosted_fetch_bytes(kDensePrefix, 0, 100, /*decode=*/false),
          "the steps' bytes are the pass's quote exactly");
  }
  {  // The dense prefix crossed inside a pass, a pass inside it, a pass past it.
    const HostedFetchAttribution cross = attribute_hosted_fetch(pass(70, 30), g.get(), 70, 30);
    const HostedFetchAttribution inside = attribute_hosted_fetch(pass(0, 80), g.get(), 0, 80);
    const HostedFetchAttribution past = attribute_hosted_fetch(pass(100, 32), g.get(), 100, 32);
    check(cross.placement == HostedFetchPlacement::steps && cross.bytes == 20 * kRowQuote,
          "a pass crossing the prefix fetches its 20 rows past it only");
    check(inside.placement == HostedFetchPlacement::none && inside.bytes == 0 && inside.step_bytes.empty(),
          "a pass inside the dense prefix fetches nothing");
    check(past.placement == HostedFetchPlacement::steps && past.bytes == 32 * kRowQuote, "past it, every row");
  }
  {  // Odd bytes over three readers: the remainder a byte each to the first ones.
    auto g7 = geometry(7);
    const ResourceManifest m = steps_manifest({{StepKind::layer, 0, 80, 1, 0},
                                               {StepKind::layer, 1, 80, 1, 0},
                                               {StepKind::layer, 2, 80, 1, 0}},
                                              {native_spec()});
    const HostedFetchAttribution a = attribute_hosted_fetch(m, g7.get(), 80, 1);
    check(a.placement == HostedFetchPlacement::steps && a.step_bytes == std::vector<uint64_t>{3, 2, 2} &&
              a.bytes == 7,
          "7 bytes over 3 readers: 3, 2, 2");
  }
  {  // Layer-major sub-batches: [64, 96) and [96, 128), three visits each, steps interleaved by layer.
    std::vector<StepSpec> specs;
    for (int v = 0; v < 3; ++v) {
      specs.push_back({StepKind::layer, v, 64, 32, 0});
      specs.push_back({StepKind::layer, v, 96, 32, 0});
    }
    const ResourceManifest m = steps_manifest(specs, {native_spec()});
    const HostedFetchAttribution a = attribute_hosted_fetch(m, g.get(), 64, 64);
    check(a.placement == HostedFetchPlacement::steps && a.slices == 2 && a.reader_steps == 6,
          "two slices of three readers");
    // [64, 96): 16 rows past 80 -> 16000 = 5334 + 5333 + 5333; [96, 128): 32000 = 10667 + 10667 + 10666.
    const std::vector<uint64_t> want = {5334, 10667, 5333, 10667, 5333, 10666};
    check(a.step_bytes == want, "each slice's bytes stay on that slice's readers (none moves across slices)");
    check(a.bytes == 48 * kRowQuote && sum(a.step_bytes) == a.bytes, "the slices add up to the pass's 48 rows");
    const HostedFetchAttribution own = attribute_hosted_fetch(m, g.get(), 0, 0);
    check(own.placement == HostedFetchPlacement::steps && own.step_bytes == want,
          "rows <= 0: the readers' own span, the same placement");
  }
  {  // Two native selections (another budget): the dense prefix is the smaller sink; both are readers.
    KvIndexerSpec wide = native_spec();
    wide.keep_blocks = 8;  // sink 144
    const ResourceManifest m =
        steps_manifest({{StepKind::layer, 0, 0, 200, 0}, {StepKind::layer, 1, 0, 200, 1}}, {native_spec(), wide});
    const HostedFetchAttribution a = attribute_hosted_fetch(m, g.get(), 0, 200);
    check(m.native_sparse_from_tokens() == kDensePrefix && a.placement == HostedFetchPlacement::steps &&
              a.bytes == 120 * kRowQuote && a.step_bytes == std::vector<uint64_t>{60 * kRowQuote, 60 * kRowQuote},
          "two selections: the smaller sink, both visits read");
  }

  // Nothing to fetch: no geometry, no hosted home, a zero quote.
  const ResourceManifest m = pass(0, 100);
  const auto paged = geometry(kRowQuote, KvHome::paged);
  const auto zero = geometry(0);
  for (const SessionKvGeometry* none : {static_cast<const SessionKvGeometry*>(nullptr), paged.get(), zero.get()}) {
    const HostedFetchAttribution a = attribute_hosted_fetch(m, none, 0, 100);
    check(a.placement == HostedFetchPlacement::none && a.bytes == 0 && a.step_bytes.empty(),
          "no geometry, no hosted cache or a zero quote: nothing placed");
  }

  // Serial: the whole pass's bytes, one block (the old rule).
  {
    const ResourceManifest no_readers = steps_manifest(
        {{StepKind::layer, 0, 0, 100, -1}, {StepKind::layer, 1, 0, 100, 1}}, {strata_spec()});
    const HostedFetchAttribution a = attribute_hosted_fetch(no_readers, g.get(), 0, 100);
    check(a.placement == HostedFetchPlacement::serial && a.bytes == 100 * kRowQuote && a.step_bytes.empty() &&
              a.reader_steps == 0 && !a.serial_reason.empty(),
          "no native reader (no prefix stated: every row fetches): serial, the whole pass");
  }
  {
    ResourceManifest unstated = pass(0, 100);
    unstated.steps[2].pos_begin = -1;
    const HostedFetchAttribution a = attribute_hosted_fetch(unstated, g.get(), 0, 100);
    check(a.placement == HostedFetchPlacement::serial && a.bytes == 20 * kRowQuote,
          "a reader stating no rows: serial");
  }
  {
    const ResourceManifest gap =
        steps_manifest({{StepKind::layer, 0, 0, 40, 0}, {StepKind::layer, 0, 60, 40, 0}}, {native_spec()});
    const ResourceManifest overlap =
        steps_manifest({{StepKind::layer, 0, 0, 100, 0}, {StepKind::layer, 1, 0, 50, 0}}, {native_spec()});
    const ResourceManifest short_of =
        steps_manifest({{StepKind::layer, 0, 0, 90, 0}, {StepKind::layer, 1, 0, 90, 0}}, {native_spec()});
    for (const ResourceManifest* bad : {&gap, &overlap, &short_of}) {
      const HostedFetchAttribution a = attribute_hosted_fetch(*bad, g.get(), 0, 100);
      check(a.placement == HostedFetchPlacement::serial && a.bytes == 20 * kRowQuote && !a.serial_reason.empty(),
            "readers' slices with a gap, overlapping or short of the pass: serial, the pass's bytes once");
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// price_walk_pass: the same bytes in different windows.  Rates 1000 B/ms; every number below is exact in binary.

struct Lanes {
  ResourceManifest m;
  WalkPlan wp;
  WalkResult wr;
  PrefillStepSpeeds sp;
};

Lanes lanes(std::vector<double> compute, double mapped_rate = 1000.0) {
  Lanes l;
  l.m = steps_manifest(std::vector<StepSpec>(compute.size(), StepSpec{StepKind::layer, 0, 0, 1, -1}), {});
  l.wp.keep.assign(l.m.objects.size(), Keep::streamed);
  l.wp.pull_ahead = 1;
  l.wr.steps.resize(compute.size());
  l.sp.step_compute_ms = std::move(compute);
  l.sp.pcie_h2d_bytes_per_ms = 1000.0;
  l.sp.pcie_d2h_bytes_per_ms = 1000.0;
  l.sp.stage_bytes_per_ms = 1000.0;
  l.sp.pcie_mapped_bytes_per_ms = mapped_rate;
  return l;
}

void pull_at(Lanes* l, size_t step, uint64_t bytes) {
  l->wr.steps[step].pull_for_next.push_back(Piece{0, 0, bytes, 0});
  l->wr.steps[step + 1].h2d_before += bytes;
  l->wr.h2d_total += bytes;
}

void write_back_at(Lanes* l, size_t step, uint64_t bytes) {
  l->wr.steps[step].write_back.push_back(Piece{0, 0, bytes, 0});
  l->wr.steps[step].d2h_after += bytes;
  l->wr.d2h_total += bytes;
}

PassTiming priced(const Lanes& l, std::vector<uint64_t> hosted) {
  PrefillStepSpeeds sp = l.sp;
  sp.hosted_read_bytes = std::move(hosted);
  return price_walk_pass(l.m, l.wp, l.wr, sp);
}

bool same_timing(const PassTiming& a, const PassTiming& b) {
  if (a.valid != b.valid || a.pass_ms != b.pass_ms || a.total_ms != b.total_ms ||
      a.compute_total_ms != b.compute_total_ms || a.exposed_transfer_total_ms != b.exposed_transfer_total_ms ||
      a.h2d_total_ms != b.h2d_total_ms || a.d2h_total_ms != b.d2h_total_ms || a.steps.size() != b.steps.size()) {
    return false;
  }
  for (size_t s = 0; s < a.steps.size(); ++s) {
    const StepTiming& x = a.steps[s];
    const StepTiming& y = b.steps[s];
    if (x.compute_ms != y.compute_ms || x.comp_start_ms != y.comp_start_ms || x.comp_end_ms != y.comp_end_ms ||
        x.pull_end_ms != y.pull_end_ms || x.wb_end_ms != y.wb_end_ms) {
      return false;
    }
  }
  return true;
}

void test_windows() {
  {  // An idle link: the additive price exactly, whatever the split between steps.
    const Lanes l = lanes({1.0, 1.0, 1.0});
    const PassTiming none = priced(l, {});
    const PassTiming one = priced(l, {0, 500, 0});
    const PassTiming split = priced(l, {250, 250, 0});
    check(none.valid && one.valid && split.valid && none.pass_ms == 3.0, "three 1 ms steps");
    check(one.pass_ms == 3.5 && split.pass_ms == 3.5 && one.total_ms == 3.5,
          "idle link: walk + 500 B / 1000 B/ms, the old serial bill, whatever the split");
    check(one.hosted_read_bytes_total == 500 && one.hosted_read_total_ms == 0.5 && one.steps[1].hosted_read_ms == 0.5 &&
              one.compute_total_ms == 3.5 && one.exposed_transfer_total_ms == 0.0,
          "its busy time is compute-stream time, never exposed transfer");
    check(same_timing(none, priced(l, {0, 0, 0})), "an all-zero fetch is no fetch, to the bit");
    const PassTiming wrong = priced(l, {1, 2});
    check(!wrong.valid && !wrong.error.empty(), "a fetch vector of another length is refused");
  }
  {  // A pull wait with spare link (link cap 2000: the mapped path): the fetch hides in the GPU's wait.
    Lanes l = lanes({1.0, 1.0}, /*mapped_rate=*/2000.0);
    pull_at(&l, 0, 3000);  // 3 ms, step 1 waits for it
    const PassTiming none = priced(l, {});
    const PassTiming hosted = priced(l, {1000, 0});
    check(none.pass_ms == 4.0 && hosted.pass_ms == 4.0,
          "spare link: the 1 ms fetch runs beside the pull and the pass still ends at 4 ms (hidden; serial: 5 ms)");
    check(hosted.steps[0].comp_end_ms == 2.0 && hosted.steps[1].comp_start_ms == 3.0 &&
              hosted.steps[0].hosted_read_ms == 1.0,
          "step 0 fetches 0-1, computes 1-2; step 1 waits for the pull at 3");
  }
  {  // The same wait on a link the pull fills (cap 1000): they share it and nothing hides.
    Lanes l = lanes({1.0, 1.0});
    pull_at(&l, 0, 3000);
    const PassTiming hosted = priced(l, {1000, 0});
    check(priced(l, {}).pass_ms == 4.0 && hosted.pass_ms == 5.0,
          "shared link: the fetch and the pull take half each, the pull lands at 4 (= the serial 4 + 1)");
    check(hosted.steps[0].hosted_read_ms == 2.0 && hosted.steps[0].pull_end_ms == 4.0,
          "the fetch took 2 ms at half the link; the pull's last 2000 B ran alone, 2-4");
  }
  {  // A pull the next step needs at once: sharing the link delays both, worse than serial.
    Lanes l = lanes({1.0, 5.0});
    pull_at(&l, 0, 1000);
    const PassTiming none = priced(l, {});
    const PassTiming hosted = priced(l, {1000, 0});
    check(none.pass_ms == 6.0 && hosted.pass_ms == 8.0,
          "contended: both land at 2, step 0 computes 2-3, step 1 3-8 (serial would say 7)");
    check(hosted.steps[0].pull_end_ms == 2.0 && hosted.steps[0].hosted_read_ms == 2.0, "both took 2 ms");
  }
  {  // A D2H write-back runs the other direction: no DDR cap, the fetch hides behind its drain.
    Lanes l = lanes({1.0, 1.0});
    write_back_at(&l, 0, 2000);  // 1-3 ms
    const PassTiming none = priced(l, {});
    const PassTiming hosted = priced(l, {0, 1000});
    check(none.pass_ms == 3.0 && hosted.pass_ms == 3.0 && hosted.steps[1].hosted_read_ms == 1.0,
          "beside a write-back: the fetch 1-2, compute 2-3, the drain ends at 3 (serial: 4)");
    // The same write-back under a host DDR cap of 1000 B/ms: one DDR byte each, they share it.
    l.sp.host_ddr_bytes_per_ms = 1000.0;
    const PassTiming capped_none = priced(l, {});
    const PassTiming capped = priced(l, {0, 1000});
    check(capped_none.pass_ms == 3.0 && capped.pass_ms == 4.0 && capped.steps[1].hosted_read_ms == 2.0,
          "under the DDR cap: half each, the fetch ends at 3, compute 3-4 (nothing hides)");
  }
  {  // A Keep::host_read read and the fetch in one step: in turn, each at its rate, before the kernel.
    Lanes l = lanes({1.0, 1.0}, /*mapped_rate=*/2000.0);
    l.wr.steps[1].host_read_bytes = 1000;  // 0.5 ms at the mapped rate
    l.wr.host_read_total = 1000;
    const PassTiming none = priced(l, {});
    const PassTiming hosted = priced(l, {0, 1000});
    check(none.pass_ms == 2.5 && hosted.pass_ms == 3.5 && hosted.steps[1].compute_ms == 1.0 + 0.5 + 1.0 &&
              hosted.steps[1].hosted_read_ms == 1.0,
          "in-place read 0.5 ms, then the fetch 1 ms, then the kernel 1 ms");
  }
}

// The depth replay sees the fetch as compute: on the step that waits for the deep pull it moves both replays alike.
void test_replay() {
  Lanes l = lanes({1.0, 1.0, 1.0});
  l.wr.steps[1].pull_for_next.push_back(Piece{0, 0, 5000, 0});  // 5 ms, used by step 2
  const auto plain = propose_deeper_prefill_depth(l.m, l.wp, l.wr, l.sp, 3);
  PrefillStepSpeeds sp = l.sp;
  sp.hosted_read_bytes = {0, 0, 1000};
  const auto hosted = propose_deeper_prefill_depth(l.m, l.wp, l.wr, sp, 3);
  check(plain && hosted && plain->pull_ahead == 2 && hosted->pull_ahead == 2, "both propose pulling two ahead");
  check(plain && hosted && plain->source_replay_ms == 7.0 && plain->replay_ms == 6.0 &&
            hosted->source_replay_ms == 8.0 && hosted->replay_ms == 7.0,
        "the fetch adds its 1 ms to the last step's compute in both replays");
  sp.hosted_read_bytes = {0, 1000};
  check(!propose_deeper_prefill_depth(l.m, l.wp, l.wr, sp, 3), "a fetch vector of another length: no proposal");
}

// ---------------------------------------------------------------------------------------------------------------
// PrefillPricing over a work's passes.

struct Ids {
  int embed = -1, head = -1, rows = -1;
  int dense[2] = {-1, -1};
  int exp[2][2] = {{-1, -1}, {-1, -1}};
  int kv[2] = {-1, -1};
};

// prefill_pricing_test's two-layer pass, its layer steps reading by the native selection when `native`.
ResourceManifest pass_manifest(int64_t pos, int rows, bool native, Ids* ids_out = nullptr) {
  ResourceManifest m;
  m.visits = 2;
  if (native) m.kv_indexers = {native_spec()};
  Ids ids;
  auto add = [&](const char* name, ObjectKind kind, interfaces::ObjectOwner owner, uint64_t bytes, int part = 0) {
    ResourceObject o;
    o.name = name;
    o.kind = kind;
    o.owner = owner;
    o.part = part;
    o.bytes = bytes;
    o.persistent = kind == ObjectKind::kv_exact;
    if (kind == ObjectKind::expert_group) {
      o.expert_first = uint32_t(part);
      o.expert_count = 1;
    }
    if (kind == ObjectKind::kv_exact && pos > 0) o.prior_host_valid = {{0, uint64_t(pos) * kKvRow}};
    return m.add_object(std::move(o));
  };
  ids.embed = add("embed", ObjectKind::embed_weights, {OwnerKind::model, 0}, 4 * kMiB);
  for (int l = 0; l < 2; ++l) {
    ids.dense[l] = add("dense", ObjectKind::dense_weights, {OwnerKind::layer, l}, 4 * kMiB);
    for (int e = 0; e < 2; ++e) ids.exp[l][e] = add("exp", ObjectKind::expert_group, {OwnerKind::layer, l}, 8 * kMiB, e);
  }
  ids.head = add("head", ObjectKind::head_weights, {OwnerKind::model, 0}, 4 * kMiB);
  for (int v = 0; v < 2; ++v) ids.kv[v] = add("kv", ObjectKind::kv_exact, {OwnerKind::visit, v}, uint64_t(kCtxCap) * kKvRow);
  ids.rows = add("rows", ObjectKind::row_result, {OwnerKind::region, 0}, uint64_t(rows) * 8192);
  const uint64_t rb = m.objects[size_t(ids.rows)].bytes;
  auto step = [&](StepKind kind, int visit, int step_rows) {
    ResourceStep s;
    s.kind = kind;
    s.name = "step";
    s.visit = visit;
    s.physical_layer = visit;
    s.rows = step_rows;
    s.pos_begin = pos;
    s.phase = ManifestPhase::prefill;
    return s;
  };
  ResourceStep e = step(StepKind::embed, -1, rows);
  e.uses.push_back(StepUse{ids.embed, 0, 4 * kMiB, Access::read});
  e.uses.push_back(StepUse{ids.rows, 0, rb, Access::write, rb});
  m.steps.push_back(std::move(e));
  for (int v = 0; v < 2; ++v) {
    ResourceStep s = step(StepKind::layer, v, rows);
    if (native) s.kv_indexer = 0;
    s.uses.push_back(StepUse{ids.rows, 0, rb, Access::read_write, rb});
    s.uses.push_back(StepUse{ids.dense[v], 0, 4 * kMiB, Access::read});
    for (int x = 0; x < 2; ++x) s.uses.push_back(StepUse{ids.exp[v][x], 0, 8 * kMiB, Access::read});
    StepUse kv{ids.kv[v], 0, uint64_t(pos + rows) * kKvRow, pos > 0 ? Access::read_write : Access::write,
               uint64_t(rows) * kKvRow};
    kv.write_offset = uint64_t(pos) * kKvRow;
    s.uses.push_back(kv);
    s.workspace_carry_bytes = uint64_t(rows) * kWsPerRow;
    m.steps.push_back(std::move(s));
  }
  ResourceStep h = step(StepKind::head, -1, 1);
  h.uses.push_back(StepUse{ids.rows, 0, rb, Access::read});
  h.uses.push_back(StepUse{ids.head, 0, 4 * kMiB, Access::read});
  m.steps.push_back(std::move(h));
  if (ids_out) *ids_out = ids;
  return m;
}

HardwareSpeeds speeds() {
  HardwareSpeeds s;
  s.pcie_h2d_bytes_per_ms = kH2d;
  s.pcie_d2h_bytes_per_ms = kH2d;
  s.stage_bytes_per_ms = double(5 * kMiB);
  s.decode_copy_bytes_per_ms = double(5 * kMiB);
  s.gpu_hbm_bytes_per_ms = 1e15;
  s.gpu_compute_flops_per_ms = kFlopsPerMs;
  s.gemm_anchors = {ComputeAnchor{1, kFlopsPerMs}};
  s.gpu_launch_overhead_ms = 0.0;
  s.prefill_publish_ms = 0.0;  // the later passes' publishes: prefill_pricing_test
  s.prefill_publish_ms_per_granule = 0.0;
  return s;
}

StepWorkEstimate work(const ResourceManifest& m, int s, int rows, int64_t ctx) {
  StepWorkEstimate w;
  w.launch_count = 1;
  switch (m.steps[size_t(s)].kind) {
    case StepKind::embed: w.compute_flops = double(rows) * 100.0; break;
    case StepKind::layer: w.compute_flops = double(rows) * (1000.0 + double(ctx)); break;
    default: w.compute_flops = 1e5; break;
  }
  return w;
}

PrefillPassSplit split_of(int64_t begin, int64_t end, std::vector<int64_t> cuts) {
  PrefillPassInputs in;
  in.begin = begin;
  in.end = end;
  for (int64_t c : cuts) check(in.add_cut(c), "the cut is accepted");
  PrefillPassSplit s;
  std::string err;
  check(PrefillPassSplit::make(in, HandPlanShape{int(end - begin), ManifestOrder::pass_by_pass, 0, 4096},
                               PrefillPassLimitsReader{}, &s, &err) == PrefillSplitStatus::ok,
        "the split is made");
  return s;
}

struct Harness {
  HardwareSpeeds hw = speeds();
  flyx::plan::KeySet decode_keys;
  PrefillPricingInputs in;
  Harness(const PrefillPassSplit& split, bool native, std::shared_ptr<const SessionKvGeometry> g) {
    in.split = &split;
    in.pass_manifest = [native](const PrefillPass& p) {
      return std::make_shared<const ResourceManifest>(pass_manifest(p.pos, p.rows, native));
    };
    in.speeds = &hw;
    in.estimate_step_work = work;
    in.contract.phase = 0;
    in.kv_geometry = std::move(g);
    // Decode resumes with every weight and K/V resident; every weight starts with no device copy.
    const ResourceManifest m = pass_manifest(0, 1, native);
    for (const ResourceObject& o : m.objects) {
      if (o.kind != ObjectKind::row_result) decode_keys.insert(o.key);
    }
    in.decode_resident_keys = &decode_keys;
    in.move_in_source = [](const ResourceManifest& pm) {
      return std::vector<uint8_t>(pm.objects.size(), kMoveInNoDeviceCopy);
    };
  }
};

WalkPlan candidate(const ResourceManifest& m, const Ids& ids, int resident_experts) {
  WalkPlan wp = floor_plan(m);
  wp.keep[size_t(ids.embed)] = Keep::resident;
  wp.keep[size_t(ids.head)] = Keep::resident;
  for (int l = 0; l < 2; ++l) {
    wp.keep[size_t(ids.dense[l])] = Keep::resident;
    for (int e = 0; e < resident_experts; ++e) wp.keep[size_t(ids.exp[l][e])] = Keep::resident;
    wp.keep[size_t(ids.kv[l])] = Keep::resident;
  }
  wp.keep[size_t(ids.rows)] = Keep::lent;
  return wp;
}

WalkSource source_of(const ResourceManifest& m, const WalkPlan& wp) {
  WalkSource s;
  s.phase = 0;
  s.walk_plan = &wp;
  s.manifest = &m;
  return s;
}

PrefillQuote quote_with(bool native, std::shared_ptr<const SessionKvGeometry> g, int resident_experts,
                        const PrefillPassSplit& split) {
  Harness h(split, native, std::move(g));
  PrefillPricing pricing(h.in);
  check(pricing.ok(), "the pricing is built: " + pricing.error());
  Ids ids;
  const ResourceManifest m = pass_manifest(0, 3000, native, &ids);
  const WalkPlan wp = candidate(m, ids, resident_experts);
  return pricing.quote(source_of(m, wp));
}

bool same_quote(const PrefillQuote& a, const PrefillQuote& b) {
  if (a.feasible != b.feasible || a.keys.total_ms != b.keys.total_ms || a.keys.traffic_bytes != b.keys.traffic_bytes ||
      a.pass_ms != b.pass_ms || a.compute_ms != b.compute_ms || a.exposed_transfer_ms != b.exposed_transfer_ms ||
      a.hosted_kv_ms != b.hosted_kv_ms || a.hosted_bytes != b.hosted_bytes || a.passes.size() != b.passes.size()) {
    return false;
  }
  for (size_t k = 0; k < a.passes.size(); ++k) {
    if (a.passes[k].pass_ms != b.passes[k].pass_ms || a.passes[k].hosted_kv_ms != b.passes[k].hosted_kv_ms) {
      return false;
    }
  }
  return true;
}

// [0, 10000) cut at 3000 under 4096-row passes: [0, 3000), [3000, 7096), [7096, 10000).  Past the prefix: 2920, 4096
// and 2904 rows.
constexpr uint64_t kPassRowsPast[3] = {2920, 4096, 2904};

void test_no_hosted_unchanged() {
  const PrefillPassSplit split = split_of(0, 10000, {3000});
  for (int experts : {2, 1}) {
    for (bool native : {true, false}) {
      const PrefillQuote base = quote_with(native, nullptr, experts, split);
      check(base.feasible && base.hosted_bytes == 0 && base.hosted_kv_ms == 0.0, "the base quote fetches nothing");
      for (const auto& g : {geometry(kRowQuote, KvHome::paged), geometry(0)}) {
        check(same_quote(quote_with(native, g, experts, split), base),
              "a paged session or a zero quote: every price to the bit as without a geometry");
      }
    }
    // Every row inside the dense prefix: a 64-row prompt.
    const PrefillPassSplit tiny = split_of(0, 64, {});
    check(same_quote(quote_with(true, geometry(kRowQuote), experts, tiny), quote_with(true, nullptr, experts, tiny)),
          "every row inside the dense prefix: nothing fetched, nothing priced");
  }
}

void test_compute_only_passes() {
  const PrefillPassSplit split = split_of(0, 10000, {3000});
  const PrefillQuote base = quote_with(true, nullptr, 2, split);
  const PrefillQuote q = quote_with(true, geometry(kRowQuote), 2, split);
  check(base.feasible && q.feasible && q.passes.size() == 3, "both priced over three passes");
  double extra = 0.0;
  for (size_t k = 0; k < 3 && k < q.passes.size(); ++k) {
    const double ms = double(kPassRowsPast[k] * kRowQuote) / kH2d;
    extra += ms;
    check(q.passes[k].hosted_placement == HostedFetchPlacement::steps &&
              q.passes[k].hosted_bytes == kPassRowsPast[k] * kRowQuote,
          "each pass places its own rows past the dense prefix on its readers");
    check(near(q.passes[k].pass_ms, base.passes[k].pass_ms + ms) && near(q.passes[k].hosted_kv_ms, ms),
          "nothing in flight: each pass is its walk plus bytes / H2D rate");
  }
  check(q.hosted_bytes == (2920 + 4096 + 2904) * kRowQuote && q.hosted_serial_ms == 0.0,
        "the work's fetch, once, none serial");
  check(near(q.keys.total_ms, base.keys.total_ms + extra) && near(q.hosted_kv_ms, extra),
        "the total moves by the fetch once (the last pass's inside its ttft, never added again)");
  check(q.keys.traffic_bytes == base.keys.traffic_bytes && q.h2d_bytes == base.h2d_bytes,
        "the fetch never enters the traffic key or the pulls");
}

// Streamed experts: every pass pulls while it fetches.  Each pass equals price_walk_pass on its own walk with the
// attributed speeds, and the quote's total adds them as the walk does: every byte once.
void test_streaming_against_independent_passes() {
  const PrefillPassSplit split = split_of(0, 10000, {3000});
  const auto g = geometry(4 * kRowQuote);  // ~1.1 ms a pass's fetch beside its 0.8 ms pulls
  Harness h(split, true, g);
  PrefillPricing pricing(h.in);
  Ids ids;
  const ResourceManifest m = pass_manifest(0, 3000, true, &ids);
  const WalkPlan wp = candidate(m, ids, 1);
  const PrefillQuote q = pricing.quote(source_of(m, wp));
  check(q.feasible && q.passes.size() == 3, "the streaming candidate is priced");

  double before_last = 0.0, last_total = 0.0, move_in = 0.0, hosted_ms = 0.0;
  uint64_t hosted_bytes = 0;
  for (int k = 0; k < 3; ++k) {
    const ResourceManifest& pm = *pricing.manifest(k);
    const WalkResult wr = walk(pm, wp, pricing.walk_options());
    PrefillStepSpeeds sp;
    check(build_step_speeds_from_hardware(
              pm, h.hw, [&](int s, int r, int64_t c) { return work(pm, s, r, c); }, &sp, nullptr),
          "speeds built");
    const HostedFetchAttribution a = attribute_hosted_fetch(pm, g.get(), pricing.pass(k).pos, pricing.pass(k).rows);
    check(a.placement == HostedFetchPlacement::steps && a.bytes == kPassRowsPast[k] * 4 * kRowQuote,
          "the pass's fetch is placed on its two readers");
    sp.hosted_read_bytes = a.step_bytes;
    sp.hosted_read_bytes_per_ms = kH2d;
    std::vector<uint8_t> dec(pm.objects.size(), 0);
    for (size_t i = 0; i < pm.objects.size(); ++i) dec[i] = h.decode_keys.count(pm.objects[i].key) ? 1 : 0;
    DecodeTransitionContext home;
    home.decode_resident_in_other_phase = dec;
    home.held_granule_bytes = pricing.walk_options().held_granule_bytes;
    const PassTiming t = price_walk_pass(pm, wp, wr, sp, k == 2 ? &home : nullptr);
    check(t.valid && t.hosted_read_bytes_total == a.bytes, "the pass prices alone with its fetch");
    check(q.passes[size_t(k)].pass_ms == t.pass_ms && q.passes[size_t(k)].hosted_kv_ms == t.hosted_read_total_ms,
          "the quote's pass is that walk price, the fetch inside it (nothing added after)");
    check(t.hosted_read_total_ms >= double(a.bytes) / kH2d * (1.0 - 1e-12),
          "contended or not, the fetch takes at least its bytes at the H2D rate");
    hosted_ms += t.hosted_read_total_ms;
    hosted_bytes += a.bytes;
    if (k < 2) before_last += t.pass_ms;
    else last_total = t.total_ms;
    if (k == 0) {
      MoveInCost mi = count_move_in(pm, wp, std::vector<uint8_t>(pm.objects.size(), kMoveInNoDeviceCopy), {}, {},
                                    move_in_granule_bytes(sp.vmm, pricing.walk_options().held_granule_bytes),
                                    pricing.walk_options().pack_resident_weights_in_pool);
      move_in = price_move_in_ms(mi, sp);
    }
  }
  check(q.keys.total_ms == before_last + last_total + move_in, "total = independent passes + one move-in, to the bit");
  check(q.hosted_bytes == hosted_bytes && q.hosted_kv_ms == hosted_ms && q.hosted_serial_ms == 0.0,
        "every byte once, every busy ms once");
}

// No reader step: the old rule, one serial block after each pass's walk price, to the bit.
void test_serial_fallback() {
  const PrefillPassSplit split = split_of(0, 10000, {3000});
  for (int experts : {2, 1}) {
    const PrefillQuote base = quote_with(false, nullptr, experts, split);
    const PrefillQuote q = quote_with(false, geometry(kRowQuote), experts, split);
    check(base.feasible && q.feasible && q.passes.size() == 3, "both priced");
    double before_last = 0.0, serial = 0.0;
    for (size_t k = 0; k < 3 && k < q.passes.size(); ++k) {
      // No native selection: no dense prefix, every row fetches.
      const uint64_t bytes = uint64_t(q.passes[k].pass.rows) * kRowQuote;
      const double ms = double(bytes) / kH2d;
      check(q.passes[k].hosted_placement == HostedFetchPlacement::serial && q.passes[k].hosted_bytes == bytes &&
                q.passes[k].pass_ms == base.passes[k].pass_ms + ms && q.passes[k].hosted_kv_ms == ms,
            "serial: the pass's walk price, then its whole fetch");
      if (k < 2) before_last += q.passes[k].pass_ms;
      serial += ms;
    }
    check(q.hosted_serial_ms == serial && q.hosted_kv_ms == serial, "all of it serial");
    // The base's last pass: its ttft = keys.total - the passes before it - the move-in.
    const double base_last = base.keys.total_ms - (base.passes[0].pass_ms + base.passes[1].pass_ms) - base.move_in.ms;
    check(near(q.keys.total_ms, before_last + base_last + q.move_in.ms + double(2904 * kRowQuote) / kH2d),
          "the last pass's block after its ttft, once");
  }
}

}  // namespace

int main() {
  test_attribution();
  test_windows();
  test_replay();
  test_no_hosted_unchanged();
  test_compute_only_passes();
  test_streaming_against_independent_passes();
  test_serial_fallback();
  return flyx::test::finish("hosted_fetch_test");
}
