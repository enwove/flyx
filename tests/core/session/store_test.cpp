// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Store policy with small pieces, including failed writes and missing ancestors. The real backends' serialized
// bytes and model outputs after a restore are checked in tests/e2e/golden_test.cpp.
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "core/os/os.h"
#include "core/os/path.h"
#include "core/plan/hardware_speeds.h"
#include "core/session/snapshot_worth.h"
#include "core/session/store.h"
#include "tests/common/check.h"

struct flyx_seq {
  int pos = 0;
  std::vector<int32_t> rows;
  int sizes = 0, captures = 0;
};

namespace {
struct Header {
  int begin, end;
};

int bytes(flyx_seq* seq, int32_t, int32_t begin, uint64_t* size) {
  ++seq->sizes;
  *size = sizeof(Header) + sizeof(int32_t) * (seq->pos - begin);
  return 0;
}

int save(flyx_seq* seq, int32_t, int32_t begin, const flyx_host_pieces* dst, uint64_t bytes) {
  ++seq->captures;
  Header h{begin, seq->pos};
  std::vector<uint8_t> data(bytes);
  std::memcpy(data.data(), &h, sizeof h);
  std::memcpy(data.data() + sizeof h, seq->rows.data() + begin, bytes - sizeof h);
  for (int i = 0; i < dst->n; ++i) {
    const size_t start = i * dst->piece_bytes;
    if (dst->pieces[i]) std::memcpy(dst->pieces[i], data.data() + start, std::min(dst->piece_bytes, bytes - start));
  }
  return h.end;
}

int load(flyx_seq* seq, const flyx_host_pieces* src, uint64_t bytes, int32_t) {
  Header h;
  std::memcpy(&h, src->pieces[0], sizeof h);
  if (h.begin && seq->pos != h.begin && seq->pos != h.end) return -1;
  seq->rows.resize(h.end);
  for (int i = 0; i < src->n; ++i) {
    if (!src->pieces[i]) continue;
    const size_t start = i * src->piece_bytes;
    const size_t skip = i ? 0 : sizeof h;
    std::memcpy(reinterpret_cast<uint8_t*>(seq->rows.data() + h.begin) + (start + skip - sizeof h),
                static_cast<const uint8_t*>(src->pieces[i]) + skip, std::min(src->piece_bytes, bytes - start) - skip);
  }
  return seq->pos = h.end;
}

int host_allocations = 0, host_frees = 0;

// Conversations at rest leave where the request beside them gains more than their way out and back costs.
void conversations_at_rest_priced() {
  using flyx::conversations_to_park;
  // Three of them; each layer whose room comes free takes 10 ms off each of the request's rounds, and the prompt rows
  // it shares with the one whose session it takes over take `shared` ms.
  int asked = 0;
  auto saved = [&asked](int rounds, std::vector<double> layers, double shared = 0.0) {
    return [&asked, rounds, layers, shared](size_t gone) -> std::optional<double> {
      return ++asked, rounds * 10.0 * layers[gone] + shared;
    };
  };
  const std::vector<double> small{50.0, 50.0, 50.0};
  check(conversations_to_park(small, saved(64, {0, 1, 2, 3})) == 3, "each frees a layer: all of them leave");
  check(conversations_to_park(small, saved(64, {0, 1, 1, 1})) == 1, "one frees all there is: one leaves");
  check(conversations_to_park(small, saved(64, {0, 0, 1, 1})) == 2, "a layer takes the room of two");
  check(conversations_to_park(small, saved(4, {0, 1, 1, 1})) == 0, "a short reply does not pay for one");
  check(conversations_to_park(small, saved(4, {0, 1, 1, 1}, 20.0)) == 1,
        "a short reply that also shares prompt rows with one pays for that one");
  check(conversations_to_park({50.0, 2000.0, 50.0}, saved(64, {0, 1, 2, 3})) == 1,
        "a long history costs more than the layer in its place");
  asked = 0;
  check(conversations_to_park(small, saved(64, {0, 0, 0, 0})) == 0 && asked == 1,
        "no layer comes back with all of them gone: told by one forecast");
  check(conversations_to_park(small, [](size_t) { return std::optional<double>(); }) == 0 &&
            conversations_to_park({}, saved(64, {0})) == 0,
        "no forecast, or none at rest: none leaves");
}

// A checkpoint's snapshot is kept at the floor (one default prompt pass) on any device, and below it only where the
// device measured its rates and the copy out and back costs less than recomputing the tokens.
void snapshot_worth_crossover() {
  using flyx::kSnapshotFloorTokens;
  using flyx::SnapshotRates;
  using flyx::snapshot_worth;
  const SnapshotRates unpriced{};
  check(!snapshot_worth(kSnapshotFloorTokens - 1, 1.0e15, 1, unpriced), "below the floor, unmeasured rates keep none");
  check(snapshot_worth(kSnapshotFloorTokens, 0.0, uint64_t(1) << 40, unpriced), "at the floor, kept on any device");

  // 50 GB/s each way and a snapshot of 64 MiB (a recurrent state's, whatever the tokens): 2.684 ms out and back.
  // Recomputing a token is 2 GFLOP at 100 TFLOP/s, 0.02 ms: the crossover is at 134.2 tokens.
  SnapshotRates rates;
  rates.save_bytes_per_ms = rates.load_bytes_per_ms = 50.0e6;
  rates.recompute_flops_per_ms = 1.0e11;
  auto worth = [&](size_t tokens) { return snapshot_worth(tokens, 2.0e9 * double(tokens), uint64_t(64) << 20, rates); };
  check(!worth(1) && !worth(134) && worth(135) && worth(kSnapshotFloorTokens - 1),
        "measured rates: kept from the copy/recompute crossover (134.2 tokens) on");
  check(!snapshot_worth(0, 0.0, 0, rates), "no tokens: nothing to keep");
  check(!snapshot_worth(200, 0.0, 1, rates), "no recompute price: kept only at the floor");

  // Priced only where the device measured each rate the price reads.
  flyx::plan::HardwareSpeeds hs;  // every rate a prior
  hs.pcie_h2d_bytes_per_ms = 52.0e6;
  hs.pcie_d2h_bytes_per_ms = 48.0e6;
  hs.gpu_compute_flops_per_ms = 1.0e11;
  hs.gemm_anchors = {{1, 1.0e10}, {256, 1.0e11}};
  check(!flyx::measured_snapshot_rates(hs, 256).priced(), "prior rates price no snapshot");
  hs.stamp_probe(flyx::plan::SpeedParam::pcie_h2d);
  hs.stamp_probe(flyx::plan::SpeedParam::pcie_d2h);
  check(!flyx::measured_snapshot_rates(hs, 256).priced(), "a GEMM rate seeded, not yet observed, prices none");
  hs.stamp_observed(flyx::plan::SpeedParam::gpu_compute);
  const SnapshotRates measured = flyx::measured_snapshot_rates(hs, 256);
  check(measured.priced() && measured.save_bytes_per_ms == 48.0e6 && measured.load_bytes_per_ms == 52.0e6 &&
            measured.recompute_flops_per_ms == hs.effective_flops_per_ms(256),
        "measured rates: D2H out, H2D back, the pass width's GEMM rate");
  hs.is_cpu_backend = true;
  check(!flyx::measured_snapshot_rates(hs, 256).priced(), "a backend of fixed rates (cpu_ref) prices none");
}
}  // namespace

int main() {
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("flyx-store-test-" + std::to_string(flyx::os::process_id()));
  flyx_backend_api api{};
  api.snapshot_bytes = bytes;
  api.snapshot_save = save;
  api.snapshot_load = load;
  api.last_error = [] { return "bad test snapshot"; };
  flyx_seq source, restored;
  source.rows.resize(7000);
  for (int i = 0; i < 7000; ++i) source.rows[i] = i * 19 % 997;
  {
    flyx::SnapshotStore store(0, 4096);
    std::string why;
    if (!store.set_disk(flyx::os::from_path(dir), 30000, &why)) return 1;
    uint64_t tip = 0;
    auto put = [&](int pos, bool staging) {
      source.pos = pos;
      const std::vector<int32_t> prefix(source.rows.begin(), source.rows.begin() + pos);
      return store.put(&api, &source, 0, prefix, &why, {.disk_tip = &tip, .staging_only = staging});
    };
    check(put(2500, false), "independent disk checkpoint");
    const uint64_t root = tip;
    check(put(5000, true), "decoded rows captured");
    const auto* first = store.find(source.rows, source.rows.size(), 0);
    check(first && first->disk_id == root, "staging hidden from normal restore");
    check(put(5000, false), "eligible terminal state published over staged rows");
    const auto* terminal = store.find(source.rows, source.rows.size(), 0);
    check(terminal && terminal->bytes == sizeof(Header), "same position captured without rewriting prior rows");
    check(terminal && store.load(&api, &restored, *terminal, 0, &why) == 5000 &&
          std::equal(restored.rows.begin(), restored.rows.end(), source.rows.begin()), "complete chain restored");
    check(store.ancestor(tip, 4999) == root, "rewind removes unproven suffix");
    check(store.disk_bytes() == 5000 * sizeof(int32_t) + 3 * sizeof(Header), "disk charged only for new rows");

    // An independent branch needs 12,008 bytes; this forces eviction starting at the leaf.
    tip = 0;
    source.rows[0] += 1;
    check(put(3000, false), "another branch fits by pruning descendants first");
    check(first && store.ancestor(root, 2500) == root, "shared root outlives its evicted descendants");
    const auto* branch = store.find(source.rows, source.rows.size(), 0);
    if (!branch) return 1;
    fs::resize_file(branch->file, sizeof(Header));
    check(!store.find(source.rows, source.rows.size(), 0), "truncated range is not offered");
    check(store.load(&api, &restored, *branch, 0, &why) < 0 &&
          fs::file_size(branch->file) == sizeof(Header), "failed read never extends damaged file");
    fs::remove(branch->file);
    check(store.load(&api, &restored, *branch, 0, &why) < 0 && !fs::exists(branch->file),
          "failed read never recreates missing file");
  }
  {
    // A state captured behind the lineage's furthest one is a branch: the next range still goes on from the furthest.
    flyx::SnapshotStore store(0, 4096);
    std::string why;
    if (!store.set_disk(flyx::os::from_path(dir), 60000, &why)) return 1;
    uint64_t tip = 0;
    auto put = [&](int pos) {
      source.pos = pos;
      const std::vector<int32_t> prefix(source.rows.begin(), source.rows.begin() + pos);
      return store.put(&api, &source, 0, prefix, &why, {.disk_tip = &tip});
    };
    check(put(2000), "a root");
    check(put(3500), "a range after it");
    const uint64_t furthest = tip;
    check(put(1000) && tip == furthest && store.find(source.rows, 1000, 0), "one behind them is kept beside them");
    check(put(2000) && tip == furthest, "one there already is found again");
    check(put(4000) && tip != furthest &&
              store.disk_bytes() == (4000 + 1000) * sizeof(int32_t) + 4 * sizeof(Header),
          "the next writes only the rows after the furthest");
    const auto* end = store.find(source.rows, source.rows.size(), 0);
    check(end && store.load(&api, &restored, *end, 0, &why) == 4000 &&
              std::equal(restored.rows.begin(), restored.rows.end(), source.rows.begin()),
          "and the whole lineage comes back");
  }
  {
    flyx::SnapshotStore store(8192, 4096);
    source.pos = 256;
    std::string why;
    const std::vector<int32_t> prefix(source.rows.begin(), source.rows.begin() + source.pos);
    if (!store.put(&api, &source, 0, prefix, &why)) return 1;
    const auto* incoming = store.find(prefix, prefix.size(), 0);
    check(incoming && !store.set_budget(0, incoming) && store.budget() == 8192 && store.reserved() == 4096 &&
              store.find(prefix, prefix.size(), 0) == incoming, "a RAM-only shrink cannot discard its protected entry");
    if (!store.set_disk(flyx::os::from_path(dir), 8192, &why)) return 1;
    check(incoming && store.set_budget(0, incoming) && store.reserved() == 0 && store.on_disk() == 1 &&
              store.load(&api, &restored, *incoming, 0, &why) == source.pos && restored.rows == prefix,
          "a protected checkpoint alone can spill and restore when the host lease needs its last piece");
  }
  // More pieces than are ever in flight, so that a capture this long waits for its first writes.
  const int long_end = int(flyx::SnapshotStore::kBounce + 2) * 4096 / int(sizeof(int32_t));
  auto failed_write = [&](int end, bool unlinkable) {
    flyx::SnapshotStore store(0, 4096);
    std::string why;
    if (!store.set_disk(flyx::os::from_path(dir), source.rows.size() * sizeof(int32_t), &why))
      return check(false, "a disk tier for the failed write");
    uint64_t tip = 0;
    auto put = [&](int pos) {
      source.pos = pos;
      const std::vector<int32_t> prefix(source.rows.begin(), source.rows.begin() + pos);
      return store.put(&api, &source, 0, prefix, &why, {.disk_tip = &tip});
    };
    check(put(300), "a committed parent before a disk write failure");
    const auto* parent = store.find(source.rows, 300, 0);
    if (!parent) return check(false, "a readable parent before testing a failed write");
    // Only the child's path fails to open. An empty directory can be removed; a nonempty one retains its charge.
    const auto path = fs::path(parent->file).parent_path() / "2.snapshot";
    fs::create_directory(path);
    if (!unlinkable) fs::create_directory(path / "occupied");
    // The small child fits in one batch; the large one must observe the failure before its last capture.
    check(put(end) == (end == 500), "write failures during capture and after it returns");
    store.settle();
    const uint64_t child_bytes = sizeof(Header) + (end - 300) * sizeof(int32_t);
    check(!store.keeps() && !store.disk_enabled() && store.disk_bytes() == parent->bytes + (unlinkable ? 0 : child_bytes),
          "an I/O failure stops disk capture and only reclaimed space is credited");
    check(store.size() == 1 && store.on_disk() == 1 && !parent->children && store.find(source.rows, 500, 0) == parent &&
          store.load(&api, &restored, *parent, 0, &why) == 300 &&
          std::equal(restored.rows.begin(), restored.rows.end(), source.rows.begin()),
          "the failed child is discarded and its committed parent still restores");
    const int sizes = source.sizes, captures = source.captures;
    check(!put(600) && !put(650) && sizes == source.sizes && captures == source.captures,
          "later requests skip sizing and device capture after the write failure");
  };
  const std::vector<int32_t> rows = source.rows;
  for (int i = int(rows.size()); i < long_end + 400; ++i) source.rows.push_back(i * 19 % 997);
  for (int end : {500, long_end})
    for (bool unlinkable : {true, false}) failed_write(end, unlinkable);
  source.rows = rows;
  {
    // Old processes leave flat directories of numbered snapshot files. Other files in the cache root belong to
    // the user, even if their names resemble a snapshot directory.
    const auto root = dir / "reclaim";
    if (!fs::create_directory(root)) return 1;
    const auto dead = root / "flyx-snapshots-999999999-0123456789abcdef";
    const auto live = root / ("flyx-snapshots-" + std::to_string(flyx::os::process_id()) + "-0123456789abcdef");
    const auto backup = root / "flyx-snapshots-999999999-0123456789abcdef-backup";
    const auto file = root / "flyx-snapshots-999999999-0123456789abcdee";
    const auto link = root / "flyx-snapshots-999999999-0123456789abcded";
    const auto mixed = root / "flyx-snapshots-999999999-0123456789abcdec";
    for (const auto& path : {dead, live, backup, mixed}) fs::create_directory(path);
    std::ofstream(dead / "1.snapshot") << "abc";
    std::ofstream(backup / "1.snapshot") << "backup";
    std::ofstream(mixed / "notes.txt") << "notes";
    std::ofstream(mixed / "0.snapshot") << "unrelated";
    std::ofstream(file) << "regular file";
    std::error_code link_error;
    fs::create_directory_symlink(backup, link, link_error);
    {
      flyx::SnapshotStore store(0, 4096);
      std::string why;
      if (!store.set_disk(flyx::os::from_path(root), 30000, &why)) return 1;
      check(!fs::exists(dead) && store.stale_freed() == 3, "reclaim the dead process's snapshots");
      check(fs::exists(live) && fs::exists(backup / "1.snapshot") && fs::exists(file) &&
            fs::exists(mixed / "notes.txt") && fs::exists(mixed / "0.snapshot"),
            "keep live snapshots, backups and unrelated files");
      check(link_error || fs::is_symlink(fs::symlink_status(link)), "keep directory links and their target");
    }
    fs::remove_all(root);  // the fixture directory created exclusively above
  }
  {
    // This budget holds two whole host pieces. A slightly larger snapshot must use the disk in both directions.
    flyx::SnapshotStore store(10000, 4096);
    std::string why;
    if (!store.set_disk(flyx::os::from_path(dir), 30000, &why)) return 1;
    source.pos = 2300;
    const std::vector<int32_t> prefix(source.rows.begin(), source.rows.begin() + source.pos);
    bool on_disk = false;
    check(store.put(&api, &source, 0, prefix, &why, {.on_disk = &on_disk}) && on_disk, "partial host piece spills to disk");
    const auto* saved = store.find(prefix, prefix.size(), 0);
    check(saved && store.load(&api, &restored, *saved, 0, &why) == source.pos && restored.rows == prefix &&
          store.reserved() == 0, "partial host piece restored directly from disk");
  }
  {
    // A backend may decline an individual allocation. The first piece uses regular RAM; the second is pinned.
    flyx_backend_api mixed = api;
    mixed.host_alloc = [](uint64_t n) -> void* { return ++host_allocations == 1 ? nullptr : new uint8_t[n]; };
    mixed.host_free = [](void* p) { ++host_frees; delete[] static_cast<uint8_t*>(p); };
    flyx::SnapshotStore store(8192, 4096);
    source.pos = 1500;
    const std::vector<int32_t> prefix(source.rows.begin(), source.rows.begin() + source.pos);
    std::string why;
    check(store.put(&mixed, &source, 0, prefix, &why), "snapshot with mixed host allocation");
    const auto* saved = store.find(prefix, prefix.size(), 0);
    if (!saved) return 1;
    check(saved->backend_owned() && host_allocations == 2, "mixed snapshot holds backend memory");
    store.own_memory();
    check(!saved->backend_owned() && host_frees == 1, "unload releases every backend-owned piece");
    check(store.reserved() == 8192 && store.load(&api, &restored, *saved, 0, &why) == source.pos &&
          restored.rows == prefix, "mixed snapshot still restores after unload");
  }
  for (bool disk : {false, true}) {
    flyx::SnapshotStore store(3 * 4096, 4096);
    std::string why;
    if (disk && !store.set_disk(flyx::os::from_path(dir), 65536, &why)) return 1;
    source.pos = 1500;
    const std::vector<int32_t> prefix(source.rows.begin(), source.rows.begin() + source.pos);
    check(store.put(&api, &source, 0, prefix, &why), "checkpoint before the cache budget changes");
    if (!disk)
      check(store.fits_without_eviction(4096) && !store.fits_without_eviction(4097),
            "a marked prefix may use the last free piece without displacing an existing snapshot");
    store.set_budget(4095);  // no whole piece remains
    check(store.reserved() == 0, "a smaller cache budget releases held memory");
    const auto* saved = store.find(prefix, prefix.size(), 0);
    if (disk)
      check(saved && store.load(&api, &restored, *saved, 0, &why) == source.pos && restored.rows == prefix,
            "checkpoint moved to disk still restores after the budget shrinks");
    else check(!saved, "a cache with no disk evicts checkpoints that no longer fit");
    store.set_budget(3 * 4096);
    bool on_disk = true;
    check(store.put(&api, &source, 0, prefix, &why, {.on_disk = &on_disk}) && !on_disk && store.reserved() == 2 * 4096,
          "a larger cache budget can again retain new checkpoints in RAM");
  }
  {
    // Pieces got ahead of the snapshots that go to them: a short conversation's two take four, within the budget.
    flyx::SnapshotStore store(5 * 4096, 4096), small(4096, 4096), none(0, 4096);
    int got = 0;
    while (store.make_ready(&api, 4)) ++got;
    check(got == 4 && store.reserved() == 4 * 4096, "four pieces are got ready");
    std::string why;
    source.pos = 500;
    const std::vector<int32_t> prefix(source.rows.begin(), source.rows.begin() + source.pos);
    check(store.put(&api, &source, 0, prefix, &why) && store.reserved() == 4 * 4096, "a snapshot takes one: " + why);
    check(store.make_ready(&api, 4) && !store.make_ready(&api, 4) && store.reserved() == 5 * 4096,
          "the one taken is got again, the budget's room allowing");
    check(small.make_ready(&api, 4) && !small.make_ready(&api, 4) && !none.make_ready(&api, 4) && none.reserved() == 0,
          "never past the budget");
  }
  {
    flyx::SnapshotStore store(8192, 4096);
    auto history = std::make_shared<const flyx::SnapshotStore::History>(source.rows, "the parked conversation");
    std::weak_ptr<const flyx::SnapshotStore::History> saved = history;
    std::string why;
    for (int pos : {400, 900}) {
      source.pos = pos;
      const std::vector<int32_t> prefix(source.rows.begin(), source.rows.begin() + pos);
      check(store.put(&api, &source, 0, prefix, &why, {.history = history}), "retain a checkpoint with shared history");
    }
    history.reset();
    store.set_budget(4096);
    const auto* kept = store.continued_by("the parked conversation continues");
    check(kept && kept == saved.lock().get() && kept->tokens == source.rows,
          "one remaining checkpoint retains the conversation text and original tokenization");
    store.set_budget(0);
    check(saved.expired(), "the last checkpoint releases the conversation history");
  }
  for (bool disk : {false, true}) {
    flyx::SnapshotStore store(4096, 4096);
    std::string why;
    if (disk) check(store.set_disk(flyx::os::from_path(dir), 4096, &why), "open the spill tier for a conversation swap");
    source.pos = 400;
    const std::vector<int32_t> a(source.rows.begin(), source.rows.begin() + source.pos);
    check(store.put(&api, &source, 0, a, &why), "park the incoming conversation");
    const auto* incoming = store.find(a, a.size(), 0);
    if (!incoming) return 1;
    ++source.rows.front();
    const std::vector<int32_t> b(source.rows.begin(), source.rows.begin() + source.pos);
    bool on_disk = false;
    const bool saved = store.put(&api, &source, 0, b, &why, {.on_disk = &on_disk, .restore = incoming});
    check(saved == disk && on_disk == disk, "park the outgoing conversation on disk when the incoming one fills RAM");
    flyx_seq restored{};
    check(store.find(a, a.size(), 0) == incoming && store.load(&api, &restored, *incoming, 0, &why) == source.pos &&
              restored.rows == a, "the returning conversation still restores its exact rows");
    --source.rows.front();
  }
  {
    // A transient backend snapshot_save error during direct-to-disk capture must not create a junk file or
    // permanently disable the disk tier for later snapshots.
    flyx::SnapshotStore store(0, 4096);
    std::string why;
    if (!store.set_disk(flyx::os::from_path(dir), 30000, &why)) return 1;
    flyx_backend_api flaky = api;
    flaky.snapshot_save = [](flyx_seq*, int, int, const flyx_host_pieces*, uint64_t) -> int { return -1; };
    source.pos = 2300;
    const std::vector<int32_t> prefix(source.rows.begin(), source.rows.begin() + source.pos);
    bool on_disk = false;
    check(!store.put(&flaky, &source, 0, prefix, &why, {.on_disk = &on_disk}) && store.disk_enabled() &&
              store.disk_bytes() == 0,
          "failed direct-to-disk capture leaves disk tier healthy and empty");
    check(store.put(&api, &source, 0, prefix, &why, {.on_disk = &on_disk}) && on_disk,
          "subsequent direct-to-disk capture still succeeds after transient backend error");
    const auto* saved = store.find(prefix, prefix.size(), 0);
    check(saved && store.load(&api, &restored, *saved, 0, &why) == source.pos && restored.rows == prefix,
          "and restores its exact rows");
  }
  {
    // Equal-length tie-break in SnapshotStore::find: a newer equal-length entry (e.g., RAM over an older disk-chain
    // entry) still wins when both lack or both have a prompt-end head, while a head-bearing entry beats a non-head
    // entry of the same length regardless of order.
    flyx::SnapshotStore store(16384, 4096);
    std::string why;
    if (!store.set_disk(flyx::os::from_path(dir), 30000, &why)) return 1;
    source.pos = 400;
    const std::vector<int32_t> p1(source.rows.begin(), source.rows.begin() + source.pos);
    uint64_t tip1 = 0;
    check(store.put(&api, &source, 0, p1, &why, {.disk_tip = &tip1, .has_head = false}),
          "tie-break: older non-head disk-chain entry");
    check(store.put(&api, &source, 0, p1, &why, {.has_head = false}),
          "tie-break: newer non-head RAM entry of equal prefix");
    const auto* f1 = store.find(p1, p1.size(), 0);
    check(f1 && f1->disk_id == 0 && !f1->has_head,
          "tie-break (false/false): newer RAM entry beats older disk-chain entry");

    ++source.rows.front();
    const std::vector<int32_t> p2(source.rows.begin(), source.rows.begin() + source.pos);
    uint64_t tip2 = 0;
    check(store.put(&api, &source, 0, p2, &why, {.disk_tip = &tip2, .has_head = true}),
          "tie-break: older head-bearing disk-chain entry");
    check(store.put(&api, &source, 0, p2, &why, {.has_head = false}),
          "tie-break: newer non-head RAM entry of equal prefix");
    const auto* f2 = store.find(p2, p2.size(), 0, nullptr, false);
    const auto* f2_req = store.find(p2, p2.size(), 0, nullptr, true);
    check(f2 && f2->disk_id == tip2 && f2->has_head && f2_req == f2,
          "tie-break (true/false): head-bearing entry beats newer non-head entry");

    check(store.put(&api, &source, 0, p2, &why, {.has_head = true}),
          "tie-break: newer head-bearing RAM entry upgrades equal prefix");
    const auto* f3 = store.find(p2, p2.size(), 0, nullptr, false);
    const auto* f3_req = store.find(p2, p2.size(), 0, nullptr, true);
    check(f3 && f3->disk_id == 0 && f3->has_head && f3_req == f3,
          "tie-break (true/true): newer head-bearing RAM entry beats older head-bearing disk-chain entry");

    check(store.put(&api, &source, 0, p2, &why, {.has_head = false}),
          "tie-break: later non-head RAM put does not downgrade existing head-bearing RAM entry");
    const auto* f4 = store.find(p2, p2.size(), 0, nullptr, true);
    check(f4 && f4->disk_id == 0 && f4->has_head,
          "tie-break: head-bearing RAM entry preserved after non-head put");
    --source.rows.front();
  }
  {
    // Pinned bounce-buffer reuse across multiple multi-piece disk saves & loads, bounded peak live allocations,
    // and zero leaks after clear(), set_budget(0), own_memory(), and store destruction.
    static std::atomic<int> bounce_allocs{0}, bounce_frees{0}, bounce_peak{0};
    bounce_allocs = 0;
    bounce_frees = 0;
    bounce_peak = 0;
    flyx_backend_api pinned = api;
    pinned.host_alloc = [](uint64_t n) -> void* {
      const int a = ++bounce_allocs;
      const int live = a - bounce_frees.load();
      int prev = bounce_peak.load();
      while (live > prev && !bounce_peak.compare_exchange_weak(prev, live)) {}
      return new uint8_t[n];
    };
    pinned.host_free = [](void* p) {
      ++bounce_frees;
      delete[] static_cast<uint8_t*>(p);
    };
    std::string why;
    {
      flyx::SnapshotStore store(0, 4096);
      if (!store.set_disk(flyx::os::from_path(dir), 512 * 1024, &why)) return 1;
      for (int k = 0; k < 8; ++k) {
        flyx_seq src{}, dst{};
        src.rows.resize(6500);
        for (int i = 0; i < 6500; ++i) src.rows[i] = k * 10000 + i;
        src.pos = 6500;  // 7 pieces per snapshot
        bool on_disk = false;
        check(store.put(&pinned, &src, 0, src.rows, &why, {.on_disk = &on_disk}) && on_disk,
              "bounce pool multi-piece save");
        const auto* e = store.find(src.rows, src.rows.size(), 0);
        check(e && store.load(&pinned, &dst, *e, 0, &why) == 6500 && dst.rows == src.rows,
              "bounce pool multi-piece restore");
      }
      store.settle();
      check(store.reserved() == 0, "bounce pool does not count against RAM snapshot reservation");
      check(bounce_allocs.load() > 0 && bounce_allocs.load() <= int(flyx::SnapshotStore::kBounce + 1) &&
                bounce_peak.load() <= int(flyx::SnapshotStore::kBounce + 1) && bounce_frees.load() == 0,
            "pinned bounce buffers are reused across 8 multi-piece saves & loads without churn");

      // clear() must release every pooled pinned buffer and disk file cleanly.
      store.clear();
      check(store.size() == 0 && store.disk_bytes() == 0 && store.reserved() == 0 &&
                bounce_frees.load() == bounce_allocs.load(),
            "clear() frees all pooled pinned bounce buffers with zero leak");

      // set_budget(0) releases pooled bounce buffers after another save/load cycle.
      {
        flyx_seq src{}, dst{};
        src.rows.assign(5000, 42);
        src.pos = 5000;
        check(store.put(&pinned, &src, 0, src.rows, &why), "post-clear multi-piece save");
        const auto* e = store.find(src.rows, src.rows.size(), 0);
        check(e && store.load(&pinned, &dst, *e, 0, &why) == 5000 && dst.rows == src.rows,
              "post-clear multi-piece restore");
        check(bounce_allocs.load() - bounce_frees.load() > 0, "bounce pool holds live buffers before set_budget(0)");
        check(store.set_budget(0) && bounce_frees.load() == bounce_allocs.load(),
              "set_budget(0) releases all pooled pinned bounce buffers");
      }

      // own_memory() releases backend-owned bounce buffers before backend unload.
      {
        flyx_seq src{}, dst{};
        src.rows.assign(5000, 99);
        src.pos = 5000;
        check(store.put(&pinned, &src, 0, src.rows, &why), "pre-own_memory multi-piece save");
        const auto* e = store.find(src.rows, src.rows.size(), 0);
        check(e && store.load(&pinned, &dst, *e, 0, &why) == 5000 && dst.rows == src.rows,
              "pre-own_memory multi-piece restore");
        check(bounce_allocs.load() - bounce_frees.load() > 0, "bounce pool holds live buffers before own_memory()");
        store.own_memory();
        check(bounce_frees.load() == bounce_allocs.load(),
              "own_memory() releases all backend-owned bounce buffers");
      }

      // Leave pooled buffers live until destructor teardown; check zero leaks once store leaves scope.
      {
        flyx_seq src{};
        src.rows.assign(5000, 123);
        src.pos = 5000;
        check(store.put(&pinned, &src, 0, src.rows, &why), "pre-dtor multi-piece save");
        store.settle();
        check(bounce_allocs.load() - bounce_frees.load() > 0, "bounce pool holds live buffers before destructor");
      }
    }
    check(bounce_frees.load() == bounce_allocs.load(), "destructor releases every pooled pinned bounce buffer");

    // release_ram() evicts RAM snapshots and frees spare + bounce buffers immediately while preserving budget_ and
    // disk-backed snapshots so caching can resume once host memory recovers.
    {
      bounce_allocs = 0;
      bounce_frees = 0;
      flyx::SnapshotStore store(3 * 4096, 4096);
      if (!store.set_disk(flyx::os::from_path(dir), 512 * 1024, &why)) return 1;
      flyx_seq ram_seq{}, disk_seq{}, dst{};
      ram_seq.rows.assign(500, 11);
      ram_seq.pos = 500;
      disk_seq.rows.assign(5000, 22);
      disk_seq.pos = 5000;
      bool ram_on_disk = true, big_on_disk = false;
      check(store.put(&pinned, &ram_seq, 0, ram_seq.rows, &why, {.on_disk = &ram_on_disk}) && !ram_on_disk,
            "release_ram: RAM snapshot stored");
      check(store.make_ready(&pinned, 2), "release_ram: spare piece pre-allocated");
      check(store.put(&pinned, &disk_seq, 0, disk_seq.rows, &why, {.on_disk = &big_on_disk}) && big_on_disk,
            "release_ram: disk snapshot stored alongside RAM snapshot");
      store.settle();
      const uint64_t reserved_before = store.reserved();
      const uint64_t pinned_before = store.pinned_reserved();
      const auto* ram_entry = store.find(ram_seq.rows, ram_seq.rows.size(), 0);
      const int live_before = bounce_allocs.load() - bounce_frees.load();
      check(ram_entry != nullptr && pinned_before == 2 * 4096,
            "pinned_reserved() tracks backend-owned RAM snapshot and spare pieces");
      const uint64_t freed = store.release_ram();
      check(reserved_before == 2 * 4096 && live_before > 2 && freed > reserved_before && store.reserved() == 0 &&
                store.pinned_reserved() == 0 && store.bytes() == 0 && store.budget() == 3 * 4096 &&
                bounce_frees.load() == bounce_allocs.load(),
            "release_ram() frees RAM snapshots, spare pieces, and bounce buffers while preserving configured budget");
      check(!store.set_budget(0, ram_entry) && store.budget() == 3 * 4096,
            "set_budget() safely rejects an evicted restore pointer without dereferencing it");
      check(!store.find(ram_seq.rows, ram_seq.rows.size(), 0) && store.on_disk() == 1,
            "release_ram() evicts RAM snapshots and preserves disk-backed snapshots");
      const auto* on_disk = store.find(disk_seq.rows, disk_seq.rows.size(), 0);
      check(on_disk && store.load(&pinned, &dst, *on_disk, 0, &why) == 5000 && dst.rows == disk_seq.rows,
            "release_ram() leaves disk-backed snapshot restorable");
      ram_on_disk = true;
      check(store.put(&pinned, &ram_seq, 0, ram_seq.rows, &why, {.on_disk = &ram_on_disk}) && !ram_on_disk &&
                store.reserved() == 4096 && store.pinned_reserved() == 4096,
            "RAM caching resumes cleanly after release_ram()");
      store.own_memory();
      check(store.reserved() == 4096 && store.pinned_reserved() == 0,
            "own_memory() converts backend-owned pieces to pageable and zeroes pinned_reserved()");
    }
    check(bounce_frees.load() == bounce_allocs.load(), "release_ram test releases all pinned buffers cleanly");
  }
  {
    // HostBuffer refuses pageable new[] fallback when api->host_alloc fails and live OS headroom is exhausted,
    // and load_in_parts() propagates FLYX_ERR_HOST_OOM when bounce staging allocation fails.
    flyx_backend_api fail_pin = api;
    fail_pin.host_alloc = [](uint64_t) -> void* { return nullptr; };
    fail_pin.host_free = [](void*) {};
    {
      const flyx::os::ScopedHostMemoryForTest low_mem([] {
        flyx::os::HostMemory m;
        m.total = m.host_total = 16ull << 30;
        m.available = m.host_available = 1024;
        m.process_file = 4096;
        return m;
      });
      flyx::HostBuffer refused(&fail_pin, 4096);
      check(refused.get() == nullptr && refused.capacity() == 0,
            "HostBuffer skips pageable fallback when pinning fails under exhausted live host headroom");
    }
    {
      const flyx::os::ScopedHostMemoryForTest roomy_mem([] {
        flyx::os::HostMemory m;
        m.total = m.host_total = 16ull << 30;
        m.available = m.host_available = 1ull << 30;
        return m;
      });
      flyx::HostBuffer fallback(&fail_pin, 4096);
      check(fallback.get() != nullptr && !fallback.backend_owned() && fallback.capacity() == 4096,
            "HostBuffer falls back to pageable RAM when live host headroom is plentiful");
    }
    {
      flyx::SnapshotStore store(0, 4096);
      std::string why;
      if (!store.set_disk(flyx::os::from_path(dir), 512 * 1024, &why)) return 1;
      flyx_seq src{}, dst{};
      src.rows.assign(5000, 77);
      src.pos = 5000;
      check(store.put(&api, &src, 0, src.rows, &why), "load_in_parts host-oom setup: stored on disk");
      store.release_ram();  // empty bounce pool so load_in_parts must allocate fresh bounce buffers
      const auto* on_disk = store.find(src.rows, src.rows.size(), 0);
      const flyx::os::ScopedHostMemoryForTest low_mem([] {
        flyx::os::HostMemory m;
        m.total = m.host_total = 16ull << 30;
        m.available = m.host_available = 0;
        m.watermark_headroom = 4096;
        return m;
      });
      check(on_disk && store.load(&fail_pin, &dst, *on_disk, 0, &why) == FLYX_ERR_HOST_OOM,
            "load_in_parts() returns FLYX_ERR_HOST_OOM when bounce allocation fails under host memory exhaustion");
    }
  }
  {
    // Parent-chain deletion, truncation, and same-size corruption in find(), continued_by(), and load(),
    // plus O(1) by_id_ consistency across deep chains and eviction.
    flyx::SnapshotStore store(0, 4096);
    std::string why;
    if (!store.set_disk(flyx::os::from_path(dir), 512 * 1024, &why)) return 1;
    std::vector<int32_t> full(6000);
    for (int i = 0; i < 6000; ++i) full[i] = i * 13 + 7;
    auto alt_hist = std::make_shared<const flyx::SnapshotStore::History>(
        std::vector<int32_t>(full.begin(), full.begin() + 500), "shared prefix");
    auto main_hist = std::make_shared<const flyx::SnapshotStore::History>(full, "shared prefix extended turn");

    // Independent shorter root with shorter history.
    {
      flyx_seq s{};
      s.rows.assign(full.begin(), full.begin() + 500);
      s.pos = 500;
      uint64_t alt_tip = 0;
      check(store.put(&api, &s, 0, s.rows, &why, {.history = alt_hist, .disk_tip = &alt_tip}), "alt root put");
    }

    // 4-level delta chain: 1000 -> 2000 -> 3000 -> 4000.
    uint64_t tip = 0;
    const flyx::SnapshotStore::Entry* levels[4] = {};
    for (int lvl = 0; lvl < 4; ++lvl) {
      const int pos = (lvl + 1) * 1000;
      flyx_seq s{};
      s.rows.assign(full.begin(), full.begin() + pos);
      s.pos = pos;
      check(store.put(&api, &s, 0, s.rows, &why, {.history = main_hist, .disk_tip = &tip}), "chain level put");
      levels[lvl] = store.find(full, pos, pos - 1);
      check(levels[lvl] != nullptr, "chain level found");
    }
    store.settle();
    check(store.find(full, 4000, 0) == levels[3] && store.continued_by("shared prefix extended turn more") == main_hist.get(),
          "healthy 4-level chain offers deepest leaf in find() and continued_by()");

    // Truncate mid-chain parent (level 1, pos=2000): find() must skip levels 3, 2, 1 and fall back to root (level 0).
    fs::resize_file(flyx::os::to_path(levels[1]->file), sizeof(Header));
    check(store.find(full, 4000, 0) == levels[0],
          "truncated mid-chain parent forces find() to skip damaged descendants and fall back to intact root");
    check(store.continued_by("shared prefix extended turn more") == main_hist.get(),
          "continued_by() falls back to intact root sharing the same history");
    {
      flyx_seq dst{};
      size_t failed_end = 0;
      check(store.load(&api, &dst, *levels[3], 0, &why, &failed_end) < 0 && failed_end == 2000,
            "load() on descendant reports failed_end of the truncated parent");
    }

    // Delete root (level 0, pos=1000): entire chain unavailable, find() & continued_by() must fall back to alt (500).
    fs::remove(flyx::os::to_path(levels[0]->file));
    const auto* fallback = store.find(full, 4000, 0);
    check(fallback && fallback->prefix.size() == 500,
          "deleted chain root forces find() to fall back to independent intact branch");
    check(store.continued_by("shared prefix extended turn more") == alt_hist.get(),
          "deleted chain root forces continued_by() to fall back to independent intact history");

    // Same-size corruption in a parent of a 2-level chain must be caught by piece checksum with exact failed_end.
    std::vector<int32_t> branch2(3000);
    for (int i = 0; i < 3000; ++i) branch2[i] = 90000 + i * 5;
    uint64_t tip2 = 0;
    const flyx::SnapshotStore::Entry* p_root = nullptr;
    const flyx::SnapshotStore::Entry* p_child = nullptr;
    {
      flyx_seq s{};
      s.rows.assign(branch2.begin(), branch2.begin() + 1500);
      s.pos = 1500;
      check(store.put(&api, &s, 0, s.rows, &why, {.disk_tip = &tip2}), "corrupt-parent root put");
      p_root = store.find(branch2, 1500, 0);
      s.rows = branch2;
      s.pos = 3000;
      check(store.put(&api, &s, 0, s.rows, &why, {.disk_tip = &tip2}), "corrupt-parent child put");
      p_child = store.find(branch2, 3000, 0);
    }
    store.settle();
    check(p_root && p_child, "corrupt-parent entries present");
    if (p_root && p_child) {
      {
        std::fstream f(flyx::os::to_path(p_root->file), std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(128);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x3C;
        f.seekp(128);
        f.write(&b, 1);
      }
      flyx_seq dst{};
      size_t failed_end = 0;
      check(store.load(&api, &dst, *p_child, 0, &why, &failed_end) < 0 &&
                why.find("integrity") != std::string::npos && failed_end == 1500,
            "same-size parent corruption caught by checksum with parent's failed_end");
    }
  }
  fs::remove(dir);
  snapshot_worth_crossover();
  conversations_at_rest_priced();
  return flyx::test::finish("snapshot_store_test");
}
