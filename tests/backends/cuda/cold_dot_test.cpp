// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <chrono>
#include <cstdlib>
#include <filesystem>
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
#include <stdexcept>
#include "backends/cuda/runtime/row_pool.h"
#include <vector>

#include <atomic>
#include <fstream>
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/expert_order.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "core/interfaces/atomic_file.h"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"

int main() {
  using namespace flyx;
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
  // The prompt-end ranking's weight, fitted to a request's decode: decode routed as its prompt gives 1, as the prior
  // gives 0, as a 30/70 mix of them 0.3 (the likelihood's maximum, to the counts' rounding); an expert neither gives
  // anything says nothing of it; no routes, nothing fitted.
  {
    const std::vector<double> prompt{0.5, 0.3, 0.2, 0.0, 0.0}, prior{0.1, 0.1, 0.2, 0.4, 0.2};
    auto routed = [&](double lambda) {
      std::vector<uint32_t> d(prompt.size());
      for (size_t e = 0; e < d.size(); ++e) d[e] = uint32_t(std::lround(1e6 * (lambda * prompt[e] + (1 - lambda) * prior[e])));
      return d;
    };
    const double mixed = cuda::fit_mixture(prompt, prior, routed(0.3));
    test::check(cuda::fit_mixture(prompt, prior, routed(1)) == 1 && cuda::fit_mixture(prompt, prior, routed(0)) == 0 &&
                    std::fabs(mixed - 0.3) < 1e-4,
                "the mixture weight the decode's routes are most likely under (1, 0, " + std::to_string(mixed) + ")");
    const std::vector<double> none{0.5, 0.5, 0.0}, also{0.5, 0.5, 0.0};
    test::check(cuda::fit_mixture(none, also, std::vector<uint32_t>{0, 0, 7}) == -1 &&
                    cuda::fit_mixture(prompt, prior, std::vector<uint32_t>(5, 0)) == -1,
                "decode only where neither distribution routes, or none at all: nothing to fit");
    // Pooled layers: a layer whose decode followed its prompt and one whose followed the prior weigh by their routes.
    std::vector<double> p2 = prompt, q2 = prior;
    p2.insert(p2.end(), prompt.begin(), prompt.end());
    q2.insert(q2.end(), prior.begin(), prior.end());
    auto d2 = routed(1);
    const auto d0 = routed(0);
    d2.insert(d2.end(), d0.begin(), d0.end());
    const double pooled = cuda::fit_mixture(p2, q2, d2);
    test::check(pooled > 0.2 && pooled < 0.8, "two layers pooled fit between their own fits");
  }
  // Fits learned by prompt length: an octave takes its own, else its nearest neighbour's (the shorter on a tie), else
  // the stand-in; a second fit in an octave halves the first's weight.
  {
    cuda::PromptMixture m;
    test::check(m.at(3000, 0.25) == 0.25, "nothing fitted: the stand-in");
    m.learn(3000, 0.6);
    m.learn(3000, -1);  // no decode: nothing learned
    test::check(m.at(3000, 0.25) == 0.6 && m.at(1 << 20, 0.25) == 0.6, "one octave fitted: every length takes it");
    m.learn(524288, 0.1);
    test::check(m.at(400000, 0.25) == 0.1 && m.at(4096, 0.25) == 0.6 && m.at(2048, 0.25) == 0.6,
                "the nearest fitted octave");
    m.learn(3000, 0.2);
    test::check(std::fabs(m.at(3000, 0.25) - 0.4) < 1e-12, "a later fit halves the earlier's weight");
    cuda::PromptMixture tie;
    tie.learn(1 << 10, 0.7);
    tie.learn(1 << 14, 0.3);
    test::check(tie.at(1 << 12, 0.25) == 0.7, "equally near octaves: the shorter prompts'");
  }
  // What a machine's requests taught, kept between loads: written and read back the same, every octave's weight and
  // the decode rows; anything else (another version, a weight out of range, a stray word, nothing) read as nothing.
  {
    cuda::LearnedPlacement l;
    l.rows = 412.5;
    l.mixture.learn(3000, 0.6);
    l.mixture.learn(524288, 0.125);
    cuda::LearnedPlacement back;
    const bool read = cuda::decode_learned(cuda::encode_learned(l), &back);
    test::check(read && back.rows == 412.5 && back.mixture.at(3000, -1) == 0.6 &&
                    back.mixture.at(400000, -1) == 0.125 && back.mixture.at(64, -1) == 0.6,
                "the learned weights and decode rows read back as written");
    cuda::LearnedPlacement kept;
    kept.rows = 7;
    test::check(!cuda::decode_learned("flyx-expert-learned 2\nrows 5\n", &kept) &&
                    !cuda::decode_learned("flyx-expert-learned 1\noctave 3 1.5\n", &kept) &&
                    !cuda::decode_learned("flyx-expert-learned 1\nrows 5\nmore 1\n", &kept) &&
                    !cuda::decode_learned("", &kept) && kept.rows == 7,
                "another version, a weight out of range, a stray word or nothing: not read, nothing changed");
    cuda::LearnedPlacement none;
    test::check(cuda::decode_learned(cuda::encode_learned(none), &back) && back.rows == -1 &&
                    back.mixture.at(3000, -1) == -1,
                "nothing learned yet reads back as nothing learned");

    // Bounds on decode_learned: accept -1, 0, and values up to max_learned_rows(max_ctx); reject negative values
    // other than -1, non-finite values, and values above the ceiling without modifying *l.
    {
      cuda::LearnedPlacement guard;
      guard.rows = 19;
      const double lim4k = cuda::max_learned_rows(4096);
      test::check(!cuda::decode_learned("flyx-expert-learned 1\nrows 1e300\n", &guard) &&
                      !cuda::decode_learned("flyx-expert-learned 1\nrows " +
                                                std::to_string(cuda::max_learned_rows() * 2.0) + "\n",
                                            &guard) &&
                      !cuda::decode_learned("flyx-expert-learned 1\nrows " + std::to_string(lim4k + 1.0) + "\n",
                                            &guard, lim4k) &&
                      !cuda::decode_learned("flyx-expert-learned 1\nrows -5\n", &guard) &&
                      !cuda::decode_learned("flyx-expert-learned 1\nrows -0.5\n", &guard) &&
                      !cuda::decode_learned("flyx-expert-learned 1\nrows inf\n", &guard) &&
                      !cuda::decode_learned("flyx-expert-learned 1\nrows nan\n", &guard) &&
                      guard.rows == 19,
                  "decode_learned rejects out-of-range, negative (other than -1), and non-finite rows");
      cuda::LearnedPlacement ok_val;
      test::check(cuda::decode_learned("flyx-expert-learned 1\nrows 0\n", &ok_val, lim4k) && ok_val.rows == 0 &&
                      cuda::decode_learned("flyx-expert-learned 1\nrows -1\n", &ok_val, lim4k) && ok_val.rows == -1 &&
                      cuda::decode_learned("flyx-expert-learned 1\nrows " + std::to_string(lim4k) + "\n", &ok_val,
                                           lim4k) &&
                      ok_val.rows == lim4k,
                  "decode_learned accepts -1, 0, and max_learned_rows(max_ctx)");
    }

    // load_learned_file enforces the 4 KiB file-size cap without overwriting *out.
    {
      namespace fs = std::filesystem;
      const fs::path cap_dir = fs::temp_directory_path() / "flyx_learned_cap_test";
      std::error_code ec;
      fs::remove_all(cap_dir, ec);
      fs::create_directories(cap_dir, ec);
      const fs::path ok_file = cap_dir / "ok.txt";
      const fs::path big_file = cap_dir / "big.txt";
      {
        std::ofstream out(ok_file, std::ios::binary);
        out << cuda::encode_learned(l);
      }
      {
        std::ofstream out(big_file, std::ios::binary);
        std::string padded = cuda::encode_learned(l);
        padded.append(cuda::kMaxLearnedBytes + 1 - padded.size(), ' ');
        out.write(padded.data(), std::streamsize(padded.size()));
      }
      cuda::LearnedPlacement loaded;
      test::check(cuda::load_learned_file(ok_file, &loaded) && loaded.rows == 412.5,
                  "load_learned_file loads valid file within 4 KiB cap");
      loaded.rows = 77;
      test::check(!cuda::load_learned_file(big_file, &loaded) && loaded.rows == 77,
                  "load_learned_file rejects file exceeding 4 KiB cap without touching output");
      // Cross-context sharing: a learned file written by a longer-context load (rows > 4096 * FLYX_MAX_WIDE_ROWS,
      // still within INT_MAX * FLYX_MAX_WIDE_ROWS) loads intact under the default ABI ceiling (keeping its octave
      // lambdas), rejects values above max_learned_rows(INT_MAX), and is capped at runtime by a shorter request's
      // remaining context_room.
      const fs::path long_ctx_file = cap_dir / "long_ctx.txt";
      const fs::path over_abi_file = cap_dir / "over_abi.txt";
      {
        cuda::LearnedPlacement long_ctx;
        long_ctx.rows = cuda::max_learned_rows(4096) + 128.0;
        long_ctx.mixture.learn(1024, 0.75);
        std::ofstream out(long_ctx_file, std::ios::binary);
        out << cuda::encode_learned(long_ctx);
      }
      {
        std::ofstream out(over_abi_file, std::ios::binary);
        out << "flyx-expert-learned 1\nrows " << std::to_string(cuda::max_learned_rows() * 2.0) << "\n";
      }
      cuda::LearnedPlacement cross_ctx;
      test::check(cuda::load_learned_file(long_ctx_file, &cross_ctx) &&
                      cross_ctx.rows == cuda::max_learned_rows(4096) + 128.0 &&
                      std::abs(cross_ctx.mixture.at(1024, -1.0) - 0.75) < 1e-6 &&
                      cuda::expected_decode_rows(cross_ctx.rows, 2000.0, -1, 128, 4) == 512.0,
                  "load_learned_file preserves cross-ctx file within INT_MAX * FLYX_MAX_WIDE_ROWS and runtime caps by context_room");
      const double saved_rows = cross_ctx.rows;
      test::check(!cuda::load_learned_file(over_abi_file, &cross_ctx) && cross_ctx.rows == saved_rows,
                  "load_learned_file rejects rows above INT_MAX * FLYX_MAX_WIDE_ROWS without touching output");
      fs::remove_all(cap_dir, ec);
    }

    // expected_decode_rows enforces remaining context_room even when decode_limit is unset (-1, i.e. sample->limit
    // >= max_ctx), on both warm (measured replies) and cold (prompt-length fallback) paths.
    {
      // Warm: measured 500 rows, no explicit decode_limit (-1), only 6 tokens left before max_ctx.
      test::check(cuda::expected_decode_rows(500.0, 4090.0, -1, 6, 1) == 6.0 &&
                      cuda::expected_decode_rows(500.0, 4090.0, -1, 6, 4) == 24.0 &&
                      cuda::expected_decode_rows(500.0, 4096.0, -1, 0, 4) == 0.0,
                  "expected_decode_rows warm path caps replies by remaining context_room");
      // Cold: no reply measured yet (-1), prompt 4090 rows, no explicit decode_limit (-1), only 6 tokens left.
      test::check(cuda::expected_decode_rows(-1.0, 4090.0, -1, 6, 1) == 6.0 &&
                      cuda::expected_decode_rows(-1.0, 4090.0, -1, 6, 4) == 24.0 &&
                      cuda::expected_decode_rows(-1.0, 4096.0, -1, 0, 4) == 0.0,
                  "expected_decode_rows cold path caps prompt fallback by remaining context_room");
      // Tighter explicit decode_limit still wins over larger context_room and replies.
      test::check(cuda::expected_decode_rows(500.0, 4000.0, 10, 100, 1) == 10.0 &&
                      cuda::expected_decode_rows(500.0, 4000.0, 10, 100, 4) == 40.0 &&
                      cuda::expected_decode_rows(-1.0, 4000.0, 10, 100, 4) == 10.0 &&
                      cuda::expected_decode_rows(500.0, 4000.0, -1, -1, 4) == 500.0,
                  "expected_decode_rows honors explicit decode_limit and unbounded (-1, -1)");
    }

    // Shared atomic file writer and bounded reader: creates missing non-ASCII parent directories (wide-path safe on
    // Windows), stages via a unique sibling file (never touching a pre-existing .part), cleans up temp files on
    // failure, handles concurrent writers cleanly, retries transient Windows sharing violations, and bounds reads.
    namespace fs = std::filesystem;
    const fs::path uni_root = fs::temp_directory_path() / std::u8string(u8"flyx_atomic_测试_日本語");
    const fs::path target = uni_root / std::u8string(u8"子目录") / std::u8string(u8"learned-0123456789abcdef.txt");
    std::error_code ec;
    fs::remove_all(uni_root, ec);
    const std::string payload_a = cuda::encode_learned(l);
    cuda::LearnedPlacement l2;
    l2.rows = 1024;
    l2.mixture.learn(8192, 0.25);
    const std::string payload_b = cuda::encode_learned(l2);
    test::check(interfaces::write_file_atomic(target, payload_a),
                "write_file_atomic creates missing nested non-ASCII directories and writes file");
    {
      const auto got = interfaces::read_small_file(target, 4096);
      cuda::LearnedPlacement parsed;
      test::check(got && *got == payload_a && cuda::decode_learned(*got, &parsed) && parsed.rows == 412.5,
                  "write_file_atomic non-ASCII path reads back identical bytes via read_small_file");
      test::check(!interfaces::read_small_file(target, payload_a.size() - 1).has_value(),
                  "read_small_file rejects files exceeding max_bytes");
      // Mid-read I/O failure (`in.bad()`) after partial bytes must return nullopt instead of truncated data.
      struct BadAfterPartialBuf : std::streambuf {
        std::string prefix;
        std::istream* owner = nullptr;
        std::streamsize xsgetn(char* dst, std::streamsize n) override {
          const std::streamsize k = std::min<std::streamsize>(n, std::streamsize(prefix.size()));
          std::copy_n(prefix.data(), size_t(k), dst);
          if (owner) owner->setstate(std::ios::badbit);
          return k;
        }
      };
      BadAfterPartialBuf bad_buf;
      bad_buf.prefix = payload_a;
      std::istream bad_stream(&bad_buf);
      bad_buf.owner = &bad_stream;
      test::check(!interfaces::read_small_stream(bad_stream, 4096).has_value() && bad_stream.bad() &&
                      bad_stream.gcount() == std::streamsize(payload_a.size()),
                  "read_small_stream rejects stream with badbit set even when gcount > 0");
      struct ThrowingUnderflowBuf : std::streambuf {
        int calls = 0;
        char chunk[4] = {'a', 'b', 'c', 'd'};
        int_type underflow() override {
          if (calls++ == 0) {
            setg(chunk, chunk, chunk + sizeof(chunk));
            return traits_type::to_int_type(chunk[0]);
          }
          throw std::runtime_error("simulated I/O failure");
        }
      };
      ThrowingUnderflowBuf throw_buf;
      std::istream throw_stream(&throw_buf);
      test::check(!interfaces::read_small_stream(throw_stream, 4096).has_value() && throw_stream.bad(),
                  "read_small_stream returns nullopt and sets badbit on throwing underflow");
    }
    // Pre-existing read-only .part beside target must not block replacement or be modified.
    fs::path fixed_part = target;
    fixed_part += ".part";
    {
      std::ofstream pf(fixed_part, std::ios::binary | std::ios::trunc);
      pf << "sentinel";
    }
    fs::permissions(fixed_part, fs::perms::owner_read | fs::perms::group_read | fs::perms::others_read,
                    fs::perm_options::replace, ec);
    test::check(interfaces::write_file_atomic(target, payload_b),
                "write_file_atomic overwrites target despite read-only .part");
    {
      std::ifstream pf(fixed_part, std::ios::binary);
      std::string part_text;
      std::getline(pf, part_text);
      const auto got = interfaces::read_small_file(target, 4096);
      test::check(part_text == "sentinel" && got && *got == payload_b,
                  "write_file_atomic leaves .part untouched and replaces target atomically");
    }
    fs::permissions(fixed_part, fs::perms::owner_all, fs::perm_options::replace, ec);
    fs::remove(fixed_part, ec);
    // Failure path: target is an existing directory -> returns false, never throws, removes staging temp file.
    const fs::path dir_target = target.parent_path() / std::u8string(u8"existing_dir_测试");
    fs::create_directories(dir_target, ec);
    test::check(!interfaces::read_small_file(dir_target, 4096).has_value(),
                "read_small_file returns nullopt when path is an existing directory");
    test::check(!interfaces::write_file_atomic(dir_target, payload_a),
                "write_file_atomic returns false when target is an existing directory");
    {
      int entries = 0;
      for (const auto& entry : fs::directory_iterator(target.parent_path(), ec)) {
        (void)entry;
        ++entries;
      }
      test::check(entries == 2, "write_file_atomic cleans up temp file on rename failure");
    }
    fs::remove_all(dir_target, ec);
    // Concurrent writers on the same non-ASCII target: every reader observes a complete valid file and
    // zero temp files remain afterwards.
    {
      std::atomic<int> active{2};
      int corrupt = 0;
      auto writer = [&](const std::string& data) {
        for (int i = 0; i < 30; ++i) interfaces::write_file_atomic(target, data);
        active.fetch_sub(1);
      };
      std::thread w1(writer, payload_a);
      std::thread w2(writer, payload_b);
      while (active.load() > 0) {
        std::ifstream in(target, std::ios::binary);
        if (in) {
          const std::string got((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
          if (!got.empty() && got != payload_a && got != payload_b) ++corrupt;
        }
        std::this_thread::yield();
      }
      w1.join();
      w2.join();
      int entries = 0;
      for (const auto& entry : fs::directory_iterator(target.parent_path(), ec)) {
        (void)entry;
        ++entries;
      }
      const auto final_got = interfaces::read_small_file(target, 4096);
      test::check(corrupt == 0 && entries == 1 && final_got && (*final_got == payload_a || *final_got == payload_b),
                  "write_file_atomic concurrent writers leave one intact record and zero temp files");
    }
#ifdef _WIN32
    // Windows rename retry: a reader holding `target` open without FILE_SHARE_DELETE (standard std::ifstream / fopen)
    // causes MoveFileExW to fail transiently with ERROR_SHARING_VIOLATION / ERROR_ACCESS_DENIED; write_file_atomic
    // must retry boundedly and succeed once the reader closes its handle.
    {
      test::check(interfaces::write_file_atomic(target, payload_a), "seed target before Windows rename retry test");
      std::atomic<bool> held{false};
      std::thread reader([&] {
        HANDLE h = CreateFileW(target.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h != INVALID_HANDLE_VALUE) {
          held.store(true);
          std::this_thread::sleep_for(std::chrono::milliseconds(15));
          CloseHandle(h);
        } else {
          held.store(true);
        }
      });
      while (!held.load()) std::this_thread::yield();
      const bool ok_retry = interfaces::write_file_atomic(target, payload_b);
      reader.join();
      int entries = 0;
      for (const auto& entry : fs::directory_iterator(target.parent_path(), ec)) {
        (void)entry;
        ++entries;
      }
      const auto got = interfaces::read_small_file(target, 4096);
      test::check(ok_retry && entries == 1 && got && *got == payload_b,
                  "write_file_atomic retries transient Windows sharing violation while a reader holds target");
    }
#endif
    fs::remove_all(uni_root, ec);
  }
  // The moves that pay: in the order of their gain, each saving gain ms a row over the rows expected against its cost.
  {
    const std::vector<double> gains{5, 3, 1, 0.5, 0.25};
    test::check(cuda::moves_that_pay(gains, 10, 10) == 3 && cuda::moves_that_pay(gains, 0, 10) == 0 &&
                    cuda::moves_that_pay(gains, 1e9, 10) == 5 && cuda::moves_that_pay(gains, 10, 0) == 5 &&
                    cuda::moves_that_pay(std::vector<double>{2, 0}, 1e9, 0) == 1,
                "moves go ahead while their gain over the expected rows covers their cost (none that gains nothing)");
  }
  // Swaps by the slots' host shares: the best expert in a slot of a larger share for the worst in one of a smaller,
  // largest saving first, while it saves enough; a partly resident slot holds the next best.
  {
    cuda::ExpertOrder o(6);
    o.scores = {10, 1, 5, 9, 2, 0};
    const std::vector<double> share{0, 0, 0, 1, 1, 1};
    std::vector<std::pair<int, int>> swaps;
    auto exchange = [&](int out, int in) { swaps.emplace_back(out, in); };
    test::check(o.exchange_by_share(share, o.scores.data(), exchange, 9) == 0 && swaps.empty(),
                "a swap saving less than its least saving does not happen");
    test::check(o.exchange_by_share(share, o.scores.data(), exchange) == 1 && swaps.front() == std::pair{1, 3} &&
                    o.slot[3] == 1 && o.slot[1] == 3 && o.id[1] == 3 && o.id[3] == 1,
                "the host slots' best expert comes in for the device slots' worst, once (then 5 > 2)");
    cuda::ExpertOrder p(4);
    p.scores = {1, 2, 3, 4};  // slots 0..3 hold experts 0..3; slot 2 half on the host
    const std::vector<double> split{0, 0, 0.5, 1};
    swaps.clear();
    p.exchange_by_share(split, p.scores.data(), exchange);
    test::check(p.slot[3] == 0 && p.slot[2] == 1 && p.slot[1] == 2 && p.slot[0] == 3,
                "experts end in score order over the slots' shares: the half resident slot holds the third");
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
  return test::finish("cold_dot");
}
