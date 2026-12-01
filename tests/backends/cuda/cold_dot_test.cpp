// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <set>
#include <thread>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif
#include <limits>
#include <random>
#include <tuple>
#include <utility>
#include <stdexcept>
#include "backends/cuda/runtime/row_pool.h"
#include <vector>

#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/cpu_gate_up.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/expert_order.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "ops/activation/ref.h"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"

int main() {
  using namespace flyx;
  // The expert path's choice (expert_path.h) from a machine's rates, GB/s (link, the CPU path's dots, the hybrid's
  // exact gate|up): no link measured keeps the mapped path, and so does a CPU path below kCpuPathRatio of the link
  // (round 2's PCIe 5.0 x16 host); at or past it the CPU path (round 2's x8 host, round 1's); the hybrid only where it
  // beats the mapped path by kHybridPathMargin.  And the rates' file: its text round-trips, another key, version or
  // checksum is not read.
  {
    using cuda::ExpertPath;
    using cuda::PathRates;
    auto pick = [](double link, double cpu, double exact) {
      PathRates r;
      r.link = link, r.cpu = cpu, r.exact = exact;
      return cuda::choose_expert_path(r);
    };
    test::check(pick(0, 60, 40) == ExpertPath::mapped && pick(52.5, 25.1, 29.3) == ExpertPath::mapped &&
                    pick(50, 34, 0) == ExpertPath::mapped,
                "expert path: no link measured, or a CPU path below its ratio of the link, stays mapped");
    test::check(pick(19.2, 27.7, 26.6) == ExpertPath::cpu && pick(28.9, 58, 40) == ExpertPath::cpu &&
                    pick(50, 35, 0) == ExpertPath::cpu,
                "expert path: the CPU path at its ratio of the link or past it");
    test::check(pick(20, 0, 40) == ExpertPath::hybrid && pick(20, 0, 3) == ExpertPath::mapped,
                "expert path: the hybrid where its predicted cold reads beat the link by its margin");
    PathRates r;
    r.link = 27.25, r.cpu = 58.5, r.exact = 41.125, r.cpu_threads = 7, r.hybrid_threads = 6;
    r.cpu_ggml = 58.5, r.cpu_gpu = 52.75, r.exact_vec = 41.125, r.exact_q8 = 47.5;
    const uint64_t key = cuda::expert_path_key("RTX 5070 Ti|0000:01:00|58000|9800X3D|7|6");
    const std::string text = cuda::encode_path_rates(key, r);
    PathRates back, untouched;
    std::string broken = text;
    broken[broken.find("58.5")] = '9';
    test::check(cuda::decode_path_rates(text, key, &back) && back.link == r.link && back.cpu == r.cpu &&
                    back.exact == r.exact && back.cpu_threads == 7 && back.hybrid_threads == 6 &&
                    back.cpu_ggml == r.cpu_ggml && back.cpu_gpu == r.cpu_gpu && back.exact_vec == r.exact_vec &&
                    back.exact_q8 == r.exact_q8 &&
                    !cuda::decode_path_rates(text, key + 1, &untouched) &&
                    !cuda::decode_path_rates(broken, key, &untouched) && untouched.link == 0 &&
                    cuda::expert_path_file("f", key) != cuda::expert_path_file("f", key + 1) &&
                    cuda::expert_path_folder("0").empty(),
                "expert path rates: the file round-trips; another key or a broken checksum is not read");

    // A chooser's view (expert_path.h ExpertChoice): the options that pin a choice, which choices give the same
    // output at every placement, what a choice leaves out, and the predicted cold time from that choice's own rates.
    using cuda::ExpertChoice;
    const ExpertChoice mapped{}, cpu_ggml{ExpertPath::cpu, 0, false, false},
        cpu_gpu{ExpertPath::cpu, 2, true, true}, cpu_half{ExpertPath::cpu, 2, true, false},
        hyb_mma{ExpertPath::hybrid, 0, false, false}, hyb_q8{ExpertPath::hybrid, 2, false, false};
    test::check(cuda::expert_choice_options(cpu_gpu) ==
                        "expert_path=cpu,moe_nvfp4_rounds=q8,expert_cpu_order=gpu,moe_situ=exact" &&
                    cuda::expert_choice_options(mapped) ==
                        "expert_path=mapped,moe_nvfp4_rounds=mma,expert_cpu_order=ggml,moe_situ=fast",
                "expert choice: the options that pin it");
    test::check(cuda::expert_choice_placement_invariant(mapped) && cuda::expert_choice_placement_invariant(hyb_q8) &&
                    cuda::expert_choice_placement_invariant(cpu_gpu) &&
                    !cuda::expert_choice_placement_invariant(cpu_ggml) &&
                    !cuda::expert_choice_placement_invariant(cpu_half),
                "expert choice: placement-invariant output on the mapped path, the hybrid, and the CPU path only in "
                "the GPU's order under q8 rounds and the exact SiTU");
    test::check(cuda::expert_choice_caveat(mapped).empty() && cuda::expert_choice_caveat(cpu_gpu).empty() &&
                    !cuda::expert_choice_caveat(hyb_mma).empty() && !cuda::expert_choice_caveat(cpu_half).empty(),
                "expert choice: what a choice leaves out");
    double m, h, c;
    PathRates own = r;
    own.cpu = r.cpu_ggml, own.exact = r.exact_q8;  // the hybrid under q8: its q8 kernel beside the CPU's reads
    cuda::expert_path_times(own, &m, &h, &c);
    test::check(cuda::expert_choice_seconds_per_byte(r, cpu_gpu) == 1 / r.cpu_gpu &&
                    cuda::expert_choice_seconds_per_byte(r, cpu_ggml) == 1 / r.cpu_ggml &&
                    cuda::expert_choice_seconds_per_byte(r, hyb_q8) == h &&
                    cuda::expert_choice_seconds_per_byte(r, mapped) == 1 / r.link &&
                    cuda::expert_choice_seconds_per_byte(r, hyb_mma) == 1 / r.link,
                "expert choice: predicted cold time from the choice's own rates (the hybrid pairs nothing with mma)");

    // The NVFP4 decode's auto (nvfp4_decode_for; options given as their values, -1 left to auto): q8x on an NVFP4
    // expert file, the tensor cores, fast SiTU and ggml's order elsewhere; a given option keeps its value and the
    // others follow q8x only where it holds (the exact SiTU under q8 rounds, the GPU order under both).
    auto decode = [](bool file, int rounds, int exact, int gpu) {
      const cuda::Nvfp4Decode c = cuda::nvfp4_decode_for(file, rounds, exact, gpu);
      return std::tuple{c.rounds, c.exact_situ, c.cpu_gpu_order};
    };
    test::check(decode(true, -1, -1, -1) == std::tuple{2, true, true} &&
                    decode(false, -1, -1, -1) == std::tuple{0, false, false} &&
                    decode(false, 2, -1, -1) == std::tuple{2, false, false},
                "NVFP4 decode: q8x on an NVFP4 expert file only; given q8 rounds elsewhere keep the fast SiTU");
    test::check(decode(true, 0, -1, -1) == std::tuple{0, false, false} &&
                    decode(true, 1, -1, -1) == std::tuple{1, false, false} &&
                    decode(true, -1, 0, -1) == std::tuple{2, false, false} &&
                    decode(true, -1, -1, 0) == std::tuple{2, true, false} &&
                    decode(true, 0, 1, 1) == std::tuple{0, true, true},
                "NVFP4 decode: a given option keeps its value, the others follow q8x only where it holds");
  }
  {
    cuda::ExpertOrder o(8);
    o.counts = {1, 1, 1, 1, 8, 7, 0, 0};
    o.observe();
    std::vector<std::pair<int, int>> swaps;
    auto exchange = [&](int resident, int cold) { swaps.emplace_back(resident, cold); };
    test::check(o.update(4, o.scores.data(), exchange) == 1 && swaps.front() == std::pair{3, 4},
                "bounded promotion chooses the most frequent challenger and breaks ties by logical ID");
    test::check(o.slot[4] == 3 && o.id[3] == 4 && o.slot[3] == 4, "both sides of an expert exchange");
    o.counts.assign(8, 0);
    o.observe();
    test::check(o.scores[4] == 4 && o.update(4, o.scores.data(), exchange) == 1 && o.slot[5] < 4,
                "decayed counts retain a frequent expert for the next epoch");
    test::check(o.update(0, o.scores.data(), exchange) == 0 && o.update(8, o.scores.data(), exchange) == 0,
                "empty and full resident sets have no swaps");
  }
  {
    cuda::ExpertOrder o(3);
    const auto max = std::numeric_limits<uint64_t>::max();
    const std::vector<uint64_t> heat{max, max, 0};
    o.scores = heat;
    const std::vector<uint32_t> decode{0, 0, 0};
    o.observe_prompt(decode, heat, true);
    test::check(o.scores == heat, "an empty observation preserves load placement");
    o.counts = {0, 0, 40};
    o.observe_prompt(decode, heat, true);
    test::check(o.scores == std::vector<uint64_t>{5, 5, 40}, "live routing outweighs lifetime scores");
    o.counts = {0, 0, 0};
    o.observe_prompt(std::vector<uint32_t>{0, 40, 0}, heat, false);
    test::check(o.scores == std::vector<uint64_t>{7, 47, 20}, "recent demand decays and verify routes contribute");
  }
  // A layer's rows with a host expert (top-4 routes, each on one as often as the host's share of the layer's routes),
  // and the gather they decide: an 87% hit rate still has 43% of its rows read the host, which gathers (the model-wide
  // test against half the rows had turned it off), and 5% of the routes on the host, 19% of the rows, does not.
  {
    auto same = [](double a, double b) { return std::fabs(a - b) < 1e-9; };
    const double hits87 = cuda::host_row_share(100, 13, 4), few = cuda::host_row_share(100, 5, 4);
    test::check(cuda::host_row_share(100, 0, 4) == 0 && cuda::host_row_share(100, 100, 4) == 1 &&
                    cuda::host_row_share(0, 0, 4) == 0 && cuda::host_row_share(100, 150, 4) == 1 &&
                    same(cuda::host_row_share(128, 57, 4), 1 - std::pow(71.0 / 128, 4)) &&
                    same(hits87, 1 - std::pow(0.87, 4)) && hits87 >= cuda::kGatherRowShare && hits87 < 0.5 &&
                    few < cuda::kGatherRowShare,
                "the share of a layer's rows with a host expert, and the gather it decides");
  }
  // The rule the plan's prompt slots, the binding's staging and gather, and the plan's concentration of misses share:
  // a visit is expected to route to a cold expert from top_k * cold >= experts; and the pass that reaches every expert.
  {
    test::check(cuda::expects_cold_route(128, 16, 8) && !cuda::expects_cold_route(128, 15, 8) &&
                    cuda::expects_cold_route(128, 128, 8) && !cuda::expects_cold_route(128, 0, 8),
                "a visit is expected to route to a cold expert from top_k * cold >= experts");
    bool same = true;  // the concentration's old form: a layer takes max(cold, E - (k - 1) cold), skipped at cold
    for (int e = 1; e <= 160; ++e)
      for (int k = 1; k <= std::min(e, 16); ++k)
        for (int c = 1; c <= e; ++c) {
          const int old_take = std::max(c, e - (k - 1) * c);
          same = same && (old_take == c) == cuda::expects_cold_route(e, c, k);
        }
    test::check(same, "the plan's concentration of misses stops where a visit expects a cold route");
    test::check(cuda::rows_per_expert_route(128, 8) == 16 && cuda::rows_per_expert_route(129, 8) == 17 &&
                    cuda::rows_per_expert_route(8, 8) == 1 && cuda::rows_per_expert_route(1, 1) == 1,
                "ceil(experts / top_k) rows route to every expert on average");
  }
  // The trained row binds to a physical router and expert dimension across quantizations.
  {
    constexpr uint64_t router = 0x8ea2955866f6a8f5ull;
    const auto prior = cuda::default_expert_scores(router, 128);
    test::check(prior.size() == 128 && std::any_of(prior.begin(), prior.end(), [](auto n) { return n > 0; }),
                "Inkling-2-Mini router has trained scores");
    test::check(cuda::default_expert_scores(router + 1, 128).empty() &&
                    cuda::default_expert_scores(router, 64).empty(),
                "unrecognized router or expert count has no default");
  }
  // The expert profile: its bytes round-trip, and only a whole file of the same fingerprint and layers is read.
  {
    const std::vector<cuda::ProfileLayer> written{{{3, 4}, {9, 0, 7}}, {{5, 6}, {1, 2, 3, 4}}};
    const uint64_t print = 0x1234abcdull;
    const std::string bytes = cuda::encode_expert_profile(print, written);
    auto empty = [&] {
      std::vector<cuda::ProfileLayer> layers = written;
      for (auto& layer : layers) layer.scores.assign(layer.scores.size(), 0);
      return layers;
    };
    auto layers = empty();
    test::check(cuda::decode_expert_profile(bytes, print, &layers) && layers[0].scores == written[0].scores &&
                    layers[1].scores == written[1].scores,
                "profile round trip");
    auto refused = [&](const std::string& b, uint64_t p, std::vector<cuda::ProfileLayer> l) {
      const auto before = l;
      if (cuda::decode_expert_profile(b, p, &l)) return false;
      for (size_t i = 0; i < l.size(); ++i)
        if (l[i].scores != before[i].scores) return false;
      return true;
    };
    test::check(refused(bytes, print + 1, empty()), "another model's profile");
    test::check(refused(bytes.substr(0, bytes.size() - 1), print, empty()), "a cut profile");
    test::check(refused(bytes + '\0', print, empty()), "a profile with bytes after it");
    test::check(refused(bytes.substr(0, 20), print, empty()), "a damaged header");
    auto old_version = bytes;
    old_version[8] ^= 1;
    test::check(refused(old_version, print, empty()), "incompatible profile version");
    auto other = empty();
    other[1].weights.second = 7;
    test::check(refused(bytes, print, other), "a profile of other projections");
    other = empty();
    other[0].scores.resize(4);
    test::check(refused(bytes, print, other), "a profile of another expert count");
    test::check(refused(bytes, print, {empty()[0]}), "a profile of another layer count");

    const auto folder = std::filesystem::temp_directory_path() /
                        ("flyx-cold-dot-profile-" + std::to_string(std::random_device{}()));
    const auto file = cuda::expert_profile_file(folder, print);
    auto increments = written;
    test::check(!cuda::load_expert_profile(file, print, &increments), "cache miss");
    test::check(cuda::merge_expert_profile(file, print, &increments), "create local profile");
    increments = written;
    test::check(cuda::merge_expert_profile(file, print, &increments), "merge another engine's counts");
    layers = empty();
    test::check(cuda::load_expert_profile(file, print, &layers) && layers[0].scores[0] == 18 &&
                layers[1].scores[3] == 8, "two writers accumulate routes once each");
    auto writer = [&] {
      auto delta = written;
      return cuda::merge_expert_profile(file, print, &delta);
    };
    // The file lock never waits: a writer that meets the other's lock keeps its counts and merges them later.
    bool other_ok = false;
    std::thread another([&] { other_ok = writer(); });
    const bool own_ok = writer();
    another.join();
    test::check(own_ok || other_ok, "concurrent cache merge: one writer at least");
    for (bool ok : {own_ok, other_ok})
      if (!ok) test::check(writer(), "a writer that met the lock merges on its retry");
    test::check(cuda::load_expert_profile(file, print, &layers) && layers[0].scores[0] == 36,
                "overlapping writers preserve both increments");
    {
      // Another process holding the file's lock (suspended, or on a stalled share): the merge returns at once,
      // without its counts in the file, and leaves them with the caller.
      auto lock_path = file;
      lock_path += ".lock";
#ifdef _WIN32
      HANDLE held = CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
      OVERLAPPED range{};
      const bool locked = held != INVALID_HANDLE_VALUE && LockFileEx(held, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &range);
#else
      const int held = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
      const bool locked = held >= 0 && flock(held, LOCK_EX) == 0;
#endif
      auto delta = written;
      const auto t0 = std::chrono::steady_clock::now();
      const bool merged = cuda::merge_expert_profile(file, print, &delta);
      const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      layers = empty();
      test::check(locked && !merged && waited < 5 && delta[0].scores == written[0].scores &&
                      cuda::load_expert_profile(file, print, &layers) && layers[0].scores[0] == 36,
                  "a lock another process holds: no wait, the counts stay with the caller");
#ifdef _WIN32
      if (held != INVALID_HANDLE_VALUE) CloseHandle(held);
#else
      if (held >= 0) ::close(held);
#endif
      test::check(cuda::merge_expert_profile(file, print, &delta) && delta[0].scores[0] == 45,
                  "the kept counts merge once the lock is free");
    }
    std::string corrupt = bytes;
    corrupt[corrupt.size() - 10] ^= 1;
    test::check(refused(corrupt, print, empty()), "checksum rejects modified scores");
    test::check(cuda::add_routes(UINT64_MAX - 2, 9) == UINT64_MAX, "route counts saturate");
    std::error_code ec;
    std::filesystem::remove_all(folder, ec);

    test::check(cuda::expert_profile_folder("0").empty(), "expert_profile=0 names no folder");
    test::check(cuda::expert_profile_folder("D:/p/q") == std::filesystem::path("D:/p/q"), "a folder given");
    const auto cache = cuda::expert_profile_folder("auto");
#ifdef _WIN32
    const auto* root = _wgetenv(L"LOCALAPPDATA");
#else
    const auto* root = std::getenv("XDG_CACHE_HOME");
#endif
    if (root && *root)
      test::check(cache == std::filesystem::path(root) / "flyx" / "expert_profiles", "user-local cache root");
    test::check(file.filename() == "v2-000000001234abcd.bin", "cache key includes the format and model");

    // The fingerprint: a router's every byte, a large projection's ends, every tensor's format and shape.
    std::vector<unsigned char> router(4096, 1), projection(1u << 20, 2);
    flyx_tensor_view r{"r", FLYX_DT_F32, 2, {32, 32}, router.data(), router.size()};
    flyx_tensor_view w{"w", FLYX_DT_GGML_Q8_0, 2, {1024, 1024}, projection.data(), projection.size()};
    auto print_of = [&] {
      return cuda::fingerprint_tensor(cuda::fingerprint_tensor(cuda::kFingerprintSeed, &r, true), &w, false);
    };
    const uint64_t first = print_of();
    router[2000] = 9;
    const uint64_t router_changed = print_of();
    router[2000] = 1;
    projection[projection.size() / 2] = 9;
    const uint64_t middle_changed = print_of();
    projection[projection.size() - 1] = 9;
    const uint64_t end_changed = print_of();
    w.dtype = FLYX_DT_GGML_Q4_K;
    test::check(router_changed != first && middle_changed == first && end_changed != first && print_of() != end_changed,
                "profile fingerprint: router bytes, projection ends, formats");
  }
  for (bool spin : {false, true}) {
    cuda::RowPool pool(4, spin);
    for (int repeat = 0; repeat < 12; ++repeat) {
      std::vector<int> rows(3 + repeat);
      pool.run(rows.size(), [&](size_t a, size_t b) {
        for (; a < b; ++a) ++rows[a];
      });
      test::check(std::all_of(rows.begin(), rows.end(), [](int n) { return n == 1; }), "row pool reuse");
      bool caught = false;
      try {
        pool.run(12, [&](size_t a, size_t) {
          if (a == size_t(repeat % 4) * 3) throw std::runtime_error("row");
        });
      } catch (const std::runtime_error&) {
        caught = true;
      }
      test::check(caught, "caller and worker exceptions reach the submitter");
    }
  }
  // expert_cpu_pool's workers: every task of a batch exactly once, batch after batch (sleeping between some), with any
  // thread count, and a task's exception at the caller.
  for (int threads : {1, 2, 5}) {
    for (int spin : {0, 200}) {
      cuda::ColdPool pool(threads, spin);
      test::check(pool.threads() == threads, "cold pool thread count");
      for (int batch = 0; batch < 40; ++batch) {
        const int n = 1 + batch * 7 % 61;
        std::vector<std::atomic<int>> hits(static_cast<size_t>(n));
        pool.run(n, [&](int task) { hits[size_t(task)].fetch_add(1); });
        bool once = true;
        for (auto& h : hits) once = once && h.load() == 1;
        test::check(once, "cold pool runs every task once");
        if (batch % 13 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      bool caught = false;
      try {
        pool.run(30, [&](int task) {
          if (task == 17) throw std::runtime_error("task");
        });
      } catch (const std::runtime_error&) {
        caught = true;
      }
      test::check(caught, "a cold pool task's exception reaches the caller");
      std::atomic<int> after{0};
      pool.run(9, [&](int) { after.fetch_add(1); });
      test::check(after.load() == 9, "the cold pool runs after an exception");
      const int many = cuda::ColdPool::kMaxBatch * 2 + 17;  // more tasks than a batch claims
      std::vector<std::atomic<int>> each(static_cast<size_t>(many));
      pool.run(many, [&](int task) { each[size_t(task)].fetch_add(1); });
      bool all_once = true;
      for (auto& h : each) all_once = all_once && h.load() == 1;
      test::check(all_once, "the cold pool splits more tasks than a batch claims");
    }
  }
  // The ledger's cap (core/resources/core_ledger.h, BackendOptions::cpu_cap): a batch started under a cap of 2 runs on
  // two threads at most, every task once; the cap raised, on more; none of it moves a task's result.
  {
    volatile int32_t cap = 2;
    cuda::ColdPool pool(6, 200, &cap);
    std::mutex mu;
    std::set<std::thread::id> ran;
    auto batch = [&](int n) {
      ran.clear();
      std::vector<std::atomic<int>> hits(static_cast<size_t>(n));
      pool.run(n, [&](int task) {
        hits[size_t(task)].fetch_add(1);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        std::lock_guard lock(mu);
        ran.insert(std::this_thread::get_id());
      });
      bool once = true;
      for (auto& h : hits) once = once && h.load() == 1;
      return once;
    };
    bool capped = true;
    for (int i = 0; i < 20; ++i) capped = capped && batch(64) && ran.size() <= 2;
    test::check(capped, "a cold pool under a cap of 2 runs a batch on two threads at most, every task once");
    cap = 6;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));  // the parked workers look once a millisecond
    size_t most = 0;
    bool once = true;
    for (int i = 0; i < 20; ++i) once = once && batch(64), most = std::max(most, ran.size());
    test::check(once && most > 2, "the cap raised: the workers take tasks again");
    cap = 1;
    bool alone = true;
    for (int i = 0; i < 5; ++i) alone = alone && batch(32) && ran.size() == 1;
    test::check(alone, "a cap of 1: the caller alone");
  }
  test::check(cuda::cpu_pool_threads(nullptr) >= 1 && [] {
    volatile int32_t c = 3;
    volatile int32_t z = 0;
    return cuda::cpu_pool_threads(&c) == 3 && cuda::cpu_pool_threads(&z) == 1;
  }(), "cpu_pool_threads: the ledger's where there is one (at least one), else the physical cores");
  {
    float values[65]{};
    values[1] = INFINITY;
    values[32] = -INFINITY;
    values[64] = std::numeric_limits<float>::quiet_NaN();
    cuda::ColdQ8 groups[3]{};
    cuda::prepare_cold_q8(values, groups, 65);
    for (const auto& g : groups) test::check(g.d == 0.f && g.q[0] == 0, "non-finite group has a finite zero scale");
    values[1] = std::numeric_limits<float>::quiet_NaN();
    values[2] = -3.f;
    cuda::prepare_cold_q8(values, groups, 32);
    test::check(groups[0].q[1] == 0 && groups[0].q[2] == -127, "NaN and finite values in one Q8 group");
    for (auto dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_MXFP4}) {
      uint8_t w[36]{};
      float x[64]{};
      x[0] = 1.f;
      if (dtype == FLYX_DT_GGML_MXFP4) {
        w[0] = w[17] = 255;
        w[1] = 1;  // half of 2^128 is representable
      } else {
        w[0] = 127;
        w[1] = 255;
        w[4] = w[12] = 0x77;
        x[16] = 1.f;
      }
      const float expected = dtype == FLYX_DT_GGML_MXFP4 ? std::ldexp(1.f, 127) : 0.f;
      for (int bits : {0, 256, 512})
        test::check(cuda::cold_dot_limited(dtype, w, x, 64, cuda::cpu_isa_limit(bits)) == expected,
                    "FP4 extreme scale");
    }
  }
  std::mt19937 rng(91211);
  for (int dtype : {FLYX_DT_BF16, FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_MXFP4, FLYX_DT_GGML_Q2_0, FLYX_DT_GGML_IQ1_S,
                    FLYX_DT_GGML_IQ2_S, FLYX_DT_GGML_IQ2_XS, FLYX_DT_GGML_IQ2_XXS, FLYX_DT_GGML_IQ3_XXS,
                    FLYX_DT_GGML_IQ4_NL, FLYX_DT_GGML_Q2_K, FLYX_DT_GGML_Q4_0, FLYX_DT_GGML_Q5_0, FLYX_DT_GGML_Q3_K,
                    FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q5_K, FLYX_DT_GGML_Q6_K, FLYX_DT_GGML_Q8_0}) {
    int per = dtype == FLYX_DT_BF16 ? 1 : flyx_block_values(dtype);
    int bytes = dtype == FLYX_DT_BF16 ? 2 : flyx_block_bytes(dtype);
    constexpr int cols = 512;
    std::vector<uint8_t> data(cols / per * bytes);
    for (auto& b : data) b = uint8_t(rng());
    for (size_t i = 0; i < data.size(); i += bytes) {
      if (dtype == FLYX_DT_GGML_NVFP4) {
        for (int g = 0; g < 4; ++g) data[i + g] &= 127;
      } else if (dtype == FLYX_DT_GGML_MXFP4)
        data[i] = uint8_t(120 + rng() % 12);
      else {
        const uint8_t sign = uint8_t((i / bytes) % 2) << 7;
        data[i + 1] = uint8_t((dtype == FLYX_DT_BF16 ? 62 : 52) | sign);
        if (dtype == FLYX_DT_GGML_Q4_K || dtype == FLYX_DT_GGML_Q5_K) data[i + 3] = 48;
        if (dtype == FLYX_DT_GGML_Q3_K || dtype == FLYX_DT_GGML_Q6_K) data[i + bytes - 1] = 52;
        if (dtype == FLYX_DT_GGML_Q2_K) {
          data[i + bytes - 3] = 52;
          data[i + bytes - 1] = 48;
        }
      }
    }
    flyx_tensor_view view{};
    view.dtype = dtype;
    view.data = data.data();
    std::vector<float> x(cols);
    double expected = 0, norm = 0;
    for (int k = 0; k < cols; ++k) {
      x[k] = float(int(rng() % 4097) - 2048) / 2048.f;
      const double term = ops::load(&view, k) * x[k];
      expected += term;
      norm += std::fabs(term);
    }
    std::vector<cuda::ColdQ8> quant(cols / 32);
    cuda::prepare_cold_q8(x.data(), quant.data(), cols);
    std::vector<cuda::ColdQ8> scalar(cols / 32);
    cuda::prepare_cold_q8(x.data(), scalar.data(), cols, cuda::CpuIsa::scalar);
    auto rounded = x;
    cuda::round_cold_q8(rounded.data(), cols, cuda::CpuIsa::avx2);
    bool same = true;
    for (int i = 0; i < cols; ++i) {
      const auto& q = scalar[i / 32];
      same =
          same && q.d == quant[i / 32].d && q.q[i % 32] == quant[i / 32].q[i % 32] && rounded[i] == q.d * q.q[i % 32];
    }
    test::check(same, "CPU SIMD and scalar Q8 scales, codes and rounded values agree");
    double expected_q8 = 0, norm_q8 = 0;
    for (int k = 0; k < cols; ++k) {
      const auto& group = quant[k / 32];
      const double term = ops::load(&view, k) * (double(group.d) * group.q[k % 32]);
      expected_q8 += term;
      norm_q8 += std::fabs(term);
    }
    for (int isa : {256, 512})
      if (auto dot = cuda::cold_q8_kernel(dtype, cuda::cpu_isa_limit(isa)))
        test::check(std::fabs(dot(data.data(), quant.data(), cols) - expected_q8) <= 2e-6 * norm_q8,
                    "integer cold dot vs float64 for dtype " + std::to_string(dtype) + " ISA " + std::to_string(isa));
    for (int bits : {256, 512}) {
      const auto isa = cuda::cpu_isa_limit(bits);
      for (bool packed : {false, true}) {
        cuda::ExpertKernel shared = nullptr;
        auto qdot = packed ? cuda::cold_q8_kernel(dtype, isa, &shared) : nullptr;
        auto fdot = cuda::cold_float_kernel(dtype, cols, isa, packed ? nullptr : &shared);
        if (!shared) continue;
        std::vector<float> values(8 * cols);
        std::vector<cuda::ColdQ8> qs(8 * cols / 32);
        int slots[8] = {7, 0, 5, 2, 1, 6, 3, 4};
        for (int i = 0; i < 8; ++i) {
          auto* row = values.data() + i * cols;
          std::rotate_copy(x.begin(), x.begin() + i, x.end(), row);
          cuda::prepare_cold_q8(row, qs.data() + i * (cols / 32), cols, isa);
        }
        for (int n = 1; n <= 8; ++n) {
          cuda::ActRows activations{slots, n, 1, cols, dtype, values.data(), qs.data(), 0.5f, fdot, qdot};
          float result[16]{};
          shared(data.data(), data.size(), 0, 1, activations, result, 2);
          for (int r = 0; r < n; ++r) {
            const float want = packed ? qdot(data.data(), qs.data() + slots[r] * (cols / 32), cols)
                                      : fdot(data.data(), values.data() + slots[r] * cols, cols);
            test::check(result[2 * r] == 0.5f * want && result[2 * r + 1] == 0,
                        "shared expert dot preserves single-row bits");
          }
        }
      }
    }
    for (int n : {31, 47, 64, 96, 288}) {
      double sum = 0, abs_sum = 0;
      for (int i = 0; i < n; ++i) {
        const auto& q = quant[i / 32];
        const double term = ops::load(&view, i) * (double(q.d) * q.q[i % 32]);
        sum += term;
        abs_sum += std::fabs(term);
      }
      for (int bits : {256, 512}) {
        if (auto dot = cuda::cold_q8_kernel(dtype, cuda::cpu_isa_limit(bits)))
          test::check(std::fabs(dot(data.data(), quant.data(), n) - sum) <= 2e-6 * abs_sum, "partial integer dot");
      }
    }
    for (int isa : {0, 256, 512}) {
      test::check(std::fabs(cuda::cold_dot_limited(dtype, data.data(), x.data(), cols, cuda::cpu_isa_limit(isa)) -
                            expected) <= 2e-6 * norm,
                  "compressed CPU GEMV vs float64 for dtype " + std::to_string(dtype));
    }
  }
  // expert_cpu_kernels: the CPU path's NVFP4 and Q8_0 in ggml's CPU arithmetic (cold_q8.cpp).
  {
    using cuda::CpuIsa;
    const CpuIsa isas[] = {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512};
    auto same_q8 = [](const std::vector<cuda::ColdQ8>& a, const std::vector<cuda::ColdQ8>& b) {
      for (size_t g = 0; g < a.size(); ++g)
        if (std::memcmp(&a[g].d, &b[g].d, sizeof(float)) || std::memcmp(a[g].q, b[g].q, 32)) return false;
      return true;
    };
    // The inputs: ggml's Q8_0 groups, d = binary16(m / 127) and q = nearbyint(value * (127 / m)) (ties to even), the
    // same bits on every instruction set; ties (m = 127, so value * 127 / m = value), a scale that is a binary16
    // subnormal, and the non-finite rules (a group with an infinite or no magnitude is zeros; NaN quantizes to 0).
    std::vector<float> row(7 * 32);
    for (auto& v : row) v = float(int(rng() % 4097) - 2048) / 512.f;
    const float ties[] = {127.f, 2.5f, 3.5f, -2.5f, -0.5f, 0.5f, 1.5f, -126.5f};
    std::copy(std::begin(ties), std::end(ties), row.begin() + 32);
    for (int i = 0; i < 32; ++i) row[64 + i] = float(i - 16) * 1e-5f;  // d below binary16's normal range
    std::fill_n(row.begin() + 96, 32, 0.f);
    row[128 + 3] = INFINITY;
    row[160 + 5] = std::nanf("");
    for (int i = 0; i < 32; ++i) row[192 + i] = i % 2 ? 1e30f : -1e-30f;
    std::vector<cuda::ColdQ8> want(row.size() / 32);
    for (size_t g = 0; g < want.size(); ++g) {
      float m = 0;
      for (int i = 0; i < 32; ++i)
        if (std::fabs(row[32 * g + i]) > m) m = std::fabs(row[32 * g + i]);
      want[g] = {};
      if (!(m > 0) || !std::isfinite(m)) continue;
      want[g].d = float(ops::ggml::half(ops::float_to_f16_bits(m / 127.f)));
      for (int i = 0; i < 32; ++i) {
        const float v = row[32 * g + i] * (127.f / m);
        want[g].q[i] = std::isnan(v) ? int8_t(0) : int8_t(std::nearbyint(v));
      }
    }
    test::check(want[1].q[1] == 2 && want[1].q[2] == 4 && want[1].q[3] == -2 && want[1].q[4] == 0 &&
                    want[1].q[7] == -126 && want[2].d > 0 && want[2].d < 6.2e-5f && want[4].d == 0 &&
                    want[5].d > 0 && want[5].q[5] == 0,
                "ggml Q8_0 inputs: ties to even, a subnormal scale, non-finite groups and values");
    for (const auto isa : isas) {
      std::vector<cuda::ColdQ8> got(want.size());
      cuda::quantize_ggml_q8_0(row.data(), got.data(), int(row.size()), isa);
      test::check(same_q8(got, want), "ggml Q8_0 inputs: every instruction set gives ggml's groups (ISA " +
                                          std::to_string(int(isa)) + ")");
    }

    for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0}) {
      const bool nv = dtype == FLYX_DT_GGML_NVFP4;
      for (int cols : nv ? std::vector<int>{64, 128, 1152, 2304, 4160} : std::vector<int>{32, 96, 1152, 2304}) {
        const int per = flyx_block_values(dtype), bytes = flyx_block_bytes(dtype), blocks = cols / per;
        constexpr int kRows = 11, kInputs = 12;  // eleven weight rows; twelve input rows (a tile of 8, then 4)
        std::vector<uint8_t> data(size_t(kRows) * blocks * bytes);
        for (auto& b : data) b = uint8_t(rng());
        for (size_t i = 0; i < data.size(); i += bytes) {
          if (nv) {
            for (int g = 0; g < 4; ++g) data[i + g] = uint8_t(rng() % 3 ? 40 + rng() % 40 : rng());  // 0x7F, 0xFF too
          } else {
            data[i] = uint8_t(rng());
            data[i + 1] = uint8_t(36 | ((i / bytes) % 2) << 7);
            if (i / bytes % 7 == 3) data[i + 2] = 0x80;  // -128
          }
        }
        std::vector<float> x(size_t(kInputs) * cols);
        for (size_t i = 0; i < x.size(); ++i)
          x[i] = float(int(rng() % 4097) - 2048) / 2048.f * (i % 97 == 0 ? 1e-3f : i % 89 == 0 ? 40.f : 1.f);
        std::vector<cuda::ColdQ8> q(x.size() / 32);
        cuda::quantize_ggml_q8_0(x.data(), q.data(), int(x.size()), CpuIsa::scalar);
        const std::string name = std::string(nv ? "NVFP4" : "Q8_0") + " K=" + std::to_string(cols);
        flyx_tensor_view view{};
        view.dtype = dtype;
        // Against float64 of the inputs the kernel reads: the integer sums are exact; each lane's float32 sum rounds once
        // a block and its scale product once, then the reduction tree (4 levels at most).
        bool bounded = true;
        for (int w = 0; w < kRows; ++w)
          for (int r = 0; r < kInputs; ++r) {
            const uint8_t* weights = data.data() + size_t(w) * blocks * bytes;
            view.data = weights;
            double exact = 0, magnitude = 0;
            for (int k = 0; k < cols; ++k) {
              const auto& group = q[size_t(r) * (cols / 32) + k / 32];
              const double term = ops::load(&view, k) * (double(group.d) * group.q[k % 32]);
              exact += term;
              magnitude += std::fabs(term);
            }
            const int lane_terms = nv ? cols / 64 : cols / 32;
            const double u = std::ldexp(1., -24) * (lane_terms + 5), bound = u / (1 - u) * magnitude;
            const float got = cuda::cold_ggml_dot_scalar(dtype, weights, q.data() + size_t(r) * (cols / 32), cols);
            bounded = bounded && std::fabs(double(got) - exact) <= bound;
          }
        test::check(bounded, "ggml cold dot vs float64 of its 8-bit inputs: " + name);
        for (int kind = 0; kind < 4; ++kind) {  // scalar, AVX2, AVX-512 BW, AVX-512 VNNI (the widest this CPU has)
          const auto isa = isas[std::min(kind, 2)];
          cuda::ExpertKernel shared = nullptr;
          const cuda::QuantDot dot = cuda::cold_ggml_kernel(dtype, cols, isa, &shared, kind == 3);
          if (!dot || !shared) {
            test::check(false, "ggml cold dot for every instruction set: " + name);
            continue;
          }
          bool same = true;
          for (int w = 0; w < kRows; ++w)
            for (int r = 0; r < kInputs; ++r) {
              const uint8_t* weights = data.data() + size_t(w) * blocks * bytes;
              const cuda::ColdQ8* input = q.data() + size_t(r) * (cols / 32);
              same = same && dot(weights, input, cols) == cuda::cold_ggml_dot_scalar(dtype, weights, input, cols);
            }
          test::check(same, "ggml cold dot: the scalar form's bits (kernel " + std::to_string(kind) + ") " + name);
          // A tile of n input rows (two tiles past 8; rows picked through slots / divisor) gives each row's own bits.
          const int slots[kInputs * 2] = {22, 3, 14, 0, 9, 17, 6, 20, 1, 12, 19, 4, 7, 15, 10, 23, 2, 8, 11, 5, 21, 13, 16, 18};
          bool tiled = true;
          for (int n = 1; n <= kInputs; ++n) {
            cuda::ActRows rows{slots, n, 2, cols, dtype, nullptr, q.data(), 0.375f, nullptr, dot};
            std::vector<float> out(size_t(n) * kRows, -1.f);
            shared(data.data(), size_t(blocks) * bytes, 1, kRows, rows, out.data(), kRows);
            for (int r = 0; r < n; ++r)
              for (int w = 1; w < kRows; ++w) {
                const float one = dot(data.data() + size_t(w) * blocks * bytes, q.data() + size_t(slots[r] / 2) * (cols / 32),
                                      cols);
                tiled = tiled && out[size_t(r) * kRows + w - 1] == 0.375f * one;
              }
          }
          test::check(tiled, "ggml cold dot tiles keep each row's bits (kernel " + std::to_string(kind) + ") " + name);
        }
      }
      // Exact where float32 holds every partial sum: power-of-two scales (NVFP4 e4m3 0x38 is 1; Q8_0 binary16 0x3C00
      // is 1) and inputs whose largest magnitude is 127 (d = 1), so the dot is the integer sum itself.
      const int cols = 2304, per = flyx_block_values(dtype), bytes = flyx_block_bytes(dtype);
      std::vector<uint8_t> data(size_t(cols / per) * bytes);
      for (auto& b : data) b = uint8_t(rng());
      for (size_t i = 0; i < data.size(); i += bytes) {
        if (nv)
          std::fill_n(data.data() + i, 4, uint8_t(0x38));
        else
          data[i] = 0x00, data[i + 1] = 0x3C;
      }
      std::vector<float> x(cols);
      for (int k = 0; k < cols; ++k) x[k] = k % 32 == 0 ? 127.f : float(int(rng() % 255) - 127);
      std::vector<cuda::ColdQ8> q(cols / 32);
      cuda::quantize_ggml_q8_0(x.data(), q.data(), cols);
      flyx_tensor_view view{};
      view.dtype = dtype;
      view.data = data.data();
      double exact = 0;
      for (int k = 0; k < cols; ++k) exact += ops::load(&view, k) * x[k];
      bool equal = std::fabs(exact) < std::ldexp(1., 24);
      for (int kind = 0; kind < 4; ++kind)
        if (auto dot = cuda::cold_ggml_kernel(dtype, cols, isas[std::min(kind, 2)], nullptr, kind == 3))
          equal = equal && double(dot(data.data(), q.data(), cols)) == exact;
      test::check(equal, std::string("ggml cold dot exact on exact inputs: ") + (nv ? "NVFP4" : "Q8_0"));
    }

    // The GPU's q8 order (expert_cpu_order=gpu): the scalar form against float64 of its inputs (the GPU's 8-bit
    // groups, prepare_cold_q8); every instruction set and tile of input rows its bits; and the bits of cpu_gate_up's
    // kernels for the q8 rounds (FLYX_DT_GGML_NVFP4 on the planes the GPU reads, Q8_0), which op_test_hybrid compares
    // with the GPU's rounds bit for bit: two implementations of moe_dp4a_tile's order on the file's and the planes'
    // layouts.
    for (int dtype : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0}) {
      const bool nv = dtype == FLYX_DT_GGML_NVFP4;
      for (int cols : nv ? std::vector<int>{64, 192, 256, 384, 1152, 1408, 2304, 4352}
                         : std::vector<int>{32, 96, 160, 256, 384, 1152, 1408, 2304}) {
        const int per = flyx_block_values(dtype), bytes = flyx_block_bytes(dtype), blocks = cols / per;
        constexpr int kRows = 11, kInputs = 12;
        std::vector<uint8_t> data(size_t(kRows) * blocks * bytes);
        for (auto& b : data) b = uint8_t(rng());
        for (size_t i = 0; i < data.size(); i += bytes) {
          if (nv) {
            // Scales as the CPU path holds them (ColdMatrix: bit 7 cleared, 0x7F zero): e4m3 normals, subnormals and 0.
            for (int g = 0; g < 4; ++g)
              data[i + g] = uint8_t(rng() % 11 == 0 ? (rng() % 8) : rng() % 3 ? 40 + rng() % 40 : rng() % 0x7F);
          } else {
            data[i] = uint8_t(rng());
            data[i + 1] = uint8_t(36 | ((i / bytes) % 2) << 7);
            if (i / bytes % 7 == 3) data[i + 2] = 0x80;  // -128
          }
        }
        std::vector<float> x(size_t(kInputs) * cols);
        for (size_t i = 0; i < x.size(); ++i)
          x[i] = float(int(rng() % 4097) - 2048) / 2048.f * (i % 97 == 0 ? 1e-3f : i % 89 == 0 ? 40.f : 1.f);
        std::vector<cuda::ColdQ8> q(x.size() / 32);
        cuda::prepare_cold_q8(x.data(), q.data(), int(x.size()), CpuIsa::scalar);
        const std::string name = std::string(nv ? "NVFP4" : "Q8_0") + " K=" + std::to_string(cols);
        flyx_tensor_view view{};
        view.dtype = dtype;
        // Each lane rounds twice a unit (NVFP4: once a 16-value group) and once for each scale product, then 5 levels
        // of the tree: with n = 2 ceil(units / 32) + 5 (NVFP4: 4 ceil(...) + 5), |got - exact| <= gamma(n) magnitude.
        bool bounded = true;
        const int units = cols / 32, per_lane = (units + 31) / 32;
        for (int w = 0; w < kRows; ++w)
          for (int r = 0; r < kInputs; ++r) {
            const uint8_t* weights = data.data() + size_t(w) * blocks * bytes;
            view.data = weights;
            double exact = 0, magnitude = 0;
            for (int k = 0; k < cols; ++k) {
              const auto& group = q[size_t(r) * units + k / 32];
              const double term = ops::load(&view, k) * (double(group.d) * group.q[k % 32]);
              exact += term;
              magnitude += std::fabs(term);
            }
            const double u = std::ldexp(1., -24) * ((nv ? 4 : 2) * per_lane + 5), bound = u / (1 - u) * magnitude;
            const float got = cuda::cold_gpu_q8_dot_scalar(dtype, weights, q.data() + size_t(r) * units, cols);
            bounded = bounded && std::fabs(double(got) - exact) <= bound;
          }
        test::check(bounded, "GPU-order cold dot vs float64 of its 8-bit inputs: " + name);
        const int slots[kInputs * 2] = {22, 3, 14, 0, 9, 17, 6, 20, 1, 12, 19, 4, 7, 15, 10, 23, 2, 8, 11, 5, 21, 13, 16, 18};
        for (int kind = 0; kind < 4; ++kind) {  // scalar, AVX2, AVX-512 BW, AVX-512 VNNI (the widest this CPU has)
          cuda::ExpertKernel shared = nullptr;
          const cuda::QuantDot dot = cuda::cold_gpu_q8_kernel(dtype, cols, isas[std::min(kind, 2)], &shared, kind == 3);
          if (!dot || !shared) {
            test::check(false, "GPU-order cold dot for every instruction set: " + name);
            continue;
          }
          bool same = true, tiled = true;
          for (int w = 0; w < kRows; ++w)
            for (int r = 0; r < kInputs; ++r) {
              const uint8_t* weights = data.data() + size_t(w) * blocks * bytes;
              const cuda::ColdQ8* input = q.data() + size_t(r) * units;
              same = same && dot(weights, input, cols) == cuda::cold_gpu_q8_dot_scalar(dtype, weights, input, cols);
            }
          for (int n = 1; n <= kInputs; ++n) {
            cuda::ActRows rows{slots, n, 2, cols, dtype, nullptr, q.data(), 0.375f, nullptr, dot};
            std::vector<float> out(size_t(n) * kRows, -1.f);
            shared(data.data(), size_t(blocks) * bytes, 1, kRows, rows, out.data(), kRows);
            for (int r = 0; r < n; ++r)
              for (int w = 1; w < kRows; ++w)
                tiled = tiled && out[size_t(r) * kRows + w - 1] ==
                                     0.375f * dot(data.data() + size_t(w) * blocks * bytes,
                                                  q.data() + size_t(slots[r] / 2) * units, cols);
          }
          test::check(same, "GPU-order cold dot: the scalar form's bits (kernel " + std::to_string(kind) + ") " + name);
          test::check(tiled, "GPU-order cold dot tiles keep each row's bits (kernel " + std::to_string(kind) + ") " + name);
        }
        // The planes the GPU reads (the loader's packing): NVFP4 codes two a byte in value order and the scale bytes;
        // Q8_0 the signed bytes and each block's binary16 scale.
        const size_t p_stride = nv ? size_t(cols) / 2 : size_t(cols), s_stride = size_t(cols) / 16;
        std::vector<uint8_t> payload(size_t(kRows) * p_stride), scales(size_t(kRows) * s_stride);
        for (int w = 0; w < kRows; ++w)
          for (int b = 0; b < blocks; ++b) {
            const uint8_t* in = data.data() + (size_t(w) * blocks + b) * bytes;
            if (nv) {
              for (int g = 0; g < 4; ++g) {
                scales[size_t(w) * s_stride + 4 * b + g] = in[g];
                auto code = [&](int l) { return l < 8 ? in[4 + 8 * g + l] & 15 : in[4 + 8 * g + l - 8] >> 4; };
                for (int i = 0; i < 8; ++i)
                  payload[size_t(w) * p_stride + 32 * b + 8 * g + i] = uint8_t(code(2 * i) | code(2 * i + 1) << 4);
              }
            } else {
              std::memcpy(payload.data() + size_t(w) * p_stride + 32 * b, in + 2, 32);
              std::memcpy(scales.data() + size_t(w) * s_stride + 2 * b, in, 2);
            }
          }
        // Plane-reading GPU-order kernels (expert_cpu_planes): scalar, AVX2, AVX-VNNI, AVX-512 BW, AVX-512 VNNI — every
        // bit identical to cold_gpu_q8_dot_scalar on the file blocks, for direct dots and tiled shared projections.
        {
          const std::pair<CpuIsa, bool> variants[] = {{CpuIsa::scalar, false},
                                                      {CpuIsa::avx2, false},
                                                      {CpuIsa::avx2, true},
                                                      {CpuIsa::avx512, false},
                                                      {CpuIsa::avx512, true}};
          for (int v = 0; v < 5; ++v) {
            cuda::PlaneExpertKernel pshared = nullptr;
            const cuda::PlaneQuantDot pdot =
                cuda::cold_gpu_q8_plane_kernel(dtype, cols, variants[v].first, &pshared, variants[v].second);
            if (!pdot || !pshared) {
              test::check(false, "GPU-order plane dot for every instruction set: " + name);
              continue;
            }
            bool same = true, tiled = true;
            for (int w = 0; w < kRows; ++w)
              for (int r = 0; r < kInputs; ++r) {
                const uint8_t* weights = data.data() + size_t(w) * blocks * bytes;
                const uint8_t* pw = payload.data() + size_t(w) * p_stride;
                const uint8_t* sw = scales.data() + size_t(w) * s_stride;
                const cuda::ColdQ8* input = q.data() + size_t(r) * units;
                const float ref = cuda::cold_gpu_q8_dot_scalar(dtype, weights, input, cols);
                same = same && pdot(pw, sw, input, cols) == ref &&
                       cuda::cold_gpu_q8_plane_dot_scalar(dtype, pw, sw, input, cols) == ref;
              }
            for (int end_row : {5, kRows}) {  // exercises both n==1 R1 (<8 rows) and n==1 prep (>=8 rows)
              for (int n = 1; n <= kInputs; ++n) {
                cuda::ActRows rows{slots, n, 2, cols, dtype, nullptr, q.data(), 0.375f, nullptr, nullptr};
                std::vector<float> out(size_t(n) * kRows, -1.f);
                pshared(payload.data(), p_stride, scales.data(), s_stride, 1, end_row, rows, out.data(), kRows);
                for (int r = 0; r < n; ++r)
                  for (int w = 1; w < end_row; ++w)
                    tiled = tiled && out[size_t(r) * kRows + w - 1] ==
                                         0.375f * cuda::cold_gpu_q8_dot_scalar(
                                                      dtype, data.data() + size_t(w) * blocks * bytes,
                                                      q.data() + size_t(slots[r] / 2) * units, cols);
              }
            }
            test::check(same, "GPU-order plane dot == file-block scalar (variant " + std::to_string(v) + ") " + name);
            test::check(tiled,
                        "GPU-order plane dot tiles keep each row's bits (variant " + std::to_string(v) + ") " + name);
          }
        }
        if (cols % 256) continue;  // cpu_gate_up takes whole 256-value spans
        std::vector<int8_t> x8(q.size() * 32);
        std::vector<float> dx(q.size());
        for (size_t g = 0; g < q.size(); ++g) {
          std::memcpy(x8.data() + 32 * g, q[g].q, 32);
          dx[g] = q[g].d;
        }
        cuda::CpuGateUpJob job;
        job.dtype = nv ? FLYX_DT_GGML_NVFP4 : FLYX_DT_GGML_Q8_0;
        job.K = cols;
        job.payload = payload.data();
        job.scales = scales.data();
        job.x = x8.data();
        job.dx = dx.data();
        job.rows = kInputs;
        std::vector<float> gu(size_t(kInputs) * kRows);
        job.out = gu.data();
        job.ld_out = kRows;
        cuda::cpu_gate_up(job, 0, kRows, CpuIsa::scalar);
        bool hybrid = true;
        for (int w = 0; w < kRows; ++w)
          for (int r = 0; r < kInputs; ++r)
            hybrid = hybrid && gu[size_t(r) * kRows + w] ==
                                   cuda::cold_gpu_q8_dot_scalar(dtype, data.data() + size_t(w) * blocks * bytes,
                                                                q.data() + size_t(r) * units, cols);
        test::check(hybrid, "GPU-order cold dot == the hybrid's q8 gate|up kernel on the GPU's planes: " + name);
      }
    }

    // The exact SiTU (moe_situ=exact, situ_exact.h) against float64: within 8 ulp of each value wherever the result is
    // a normal number, and NaN, infinities, signed zeros and SwiGLU (beta 0) as moe_situ takes them.
    {
      double worst = 0;
      for (int i = 0; i < 200000; ++i) {
        const float g = std::ldexp(float(int(rng() % 2000001) - 1000000) / 1e6f, int(rng() % 12) - 6);
        const float u = std::ldexp(float(int(rng() % 2000001) - 1000000) / 1e6f, int(rng() % 12) - 6);
        for (const auto& [beta, lb] : {std::pair{6.f, 8.f}, std::pair{6.f, 0.f}, std::pair{0.f, 0.f}}) {
          float got;
          cuda::cold_situ_exact(&g, &u, 1, beta, lb, &got);
          const double want = beta > 0 ? ops::situ(g, u, beta, lb) : ops::silu(g) * double(u);
          if (std::fabs(want) < 1e-30) continue;
          const double ulp = std::ldexp(1., std::ilogb(want) - 23);
          worst = std::max(worst, std::fabs(double(got) - want) / ulp);
        }
      }
      test::check(worst <= 8, "exact SiTU within 8 ulp of float64 (worst " + std::to_string(worst) + ")");
      const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
      float out[4];
      const float g4[4] = {nan, inf, -inf, 0.f}, u4[4] = {1.f, 1.f, 1.f, -0.f};
      cuda::cold_situ_exact(g4, u4, 4, 6.f, 8.f, out);
      test::check(std::isnan(out[0]) && std::fabs(out[1] - 48. * std::tanh(0.125)) <= 1e-5 && out[2] == 0.f &&
                      out[3] == 0.f,
                  "exact SiTU: NaN, infinities and zeros");
    }
  }
  return test::finish("cold_dot");
}
