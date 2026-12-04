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
#include <atomic>
#include <fstream>
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/expert_order.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "core/interfaces/atomic_file.h"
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
    // The CPU path refused (its host bytes past kCpuPathHostShare of the host room): the faster of the other two.
    auto pick_without_cpu = [](double link, double cpu, double exact) {
      PathRates r;
      r.link = link, r.cpu = cpu, r.exact = exact;
      return cuda::choose_expert_path(r, false);
    };
    test::check(pick_without_cpu(19.2, 27.7, 26.6) == ExpertPath::hybrid &&
                    pick_without_cpu(50, 35, 0) == ExpertPath::mapped &&
                    pick_without_cpu(0, 60, 40) == ExpertPath::mapped,
                "expert path: without the CPU path, the hybrid where it beats the link by its margin, else mapped");
    const uint64_t gib = 1ull << 30;
    test::check(cuda::cpu_path_fits_host(25 * gib, 0) && cuda::cpu_path_fits_host(18 * gib, 24 * gib) &&
                    !cuda::cpu_path_fits_host(18 * gib + 1, 24 * gib) &&
                    !cuda::cpu_path_fits_host(UINT64_MAX, 24 * gib),
                "expert path: the CPU path's host bytes within kCpuPathHostShare of the room (none given: no limit)");
    test::check(cuda::cpu_path_fits_commit(13 * gib, 15 * gib, 0) &&
                    cuda::cpu_path_fits_commit(9 * gib, 15 * gib, 32 * gib) &&
                    !cuda::cpu_path_fits_commit(9 * gib + 1, 15 * gib, 32 * gib),
                "expert path: on Windows the CPU path's host bytes and the device's within kCpuPathHostShare of the "
                "commit headroom (none measured: no limit)");
    PathRates r;
    r.link = 27.25, r.cpu = 58.5, r.exact = 41.125, r.cpu_threads = 7, r.hybrid_threads = 6;
    r.cpu_ggml = 58.5, r.cpu_gpu = 52.75, r.exact_vec = 41.125, r.exact_q8 = 47.5;
    r.cpu_ggml_r1 = 42.5, r.cpu_ggml_r4 = 55.25, r.cpu_gpu_r1 = 38.0, r.cpu_gpu_r4 = 49.5;
    r.link_mapped = 26.5, r.hybrid_link_vec = 21.0, r.hybrid_exact_vec = 31.5;
    r.hybrid_link_q8 = 22.5, r.hybrid_exact_q8 = 35.0;
    const uint64_t key = cuda::expert_path_key("RTX 5070 Ti|0000:01:00|58000|9800X3D|7|6");
    const std::string text = cuda::encode_path_rates(key, r);
    PathRates back, untouched;
    std::string broken = text;
    broken[broken.find("58.5")] = '9';
    test::check(cuda::decode_path_rates(text, key, &back) && back.link == r.link && back.cpu == r.cpu &&
                    back.exact == r.exact && back.cpu_threads == 7 && back.hybrid_threads == 6 &&
                    back.cpu_ggml == r.cpu_ggml && back.cpu_gpu == r.cpu_gpu && back.exact_vec == r.exact_vec &&
                    back.exact_q8 == r.exact_q8 && back.cpu_ggml_r1 == r.cpu_ggml_r1 &&
                    back.cpu_ggml_r4 == r.cpu_ggml_r4 && back.cpu_gpu_r1 == r.cpu_gpu_r1 &&
                    back.cpu_gpu_r4 == r.cpu_gpu_r4 && back.link_mapped == r.link_mapped &&
                    back.hybrid_link_vec == r.hybrid_link_vec && back.hybrid_exact_vec == r.hybrid_exact_vec &&
                    back.hybrid_link_q8 == r.hybrid_link_q8 && back.hybrid_exact_q8 == r.hybrid_exact_q8 &&
                    !cuda::decode_path_rates(text, key + 1, &untouched) &&
                    !cuda::decode_path_rates(broken, key, &untouched) && untouched.link == 0 &&
                    cuda::expert_path_file("f", key) != cuda::expert_path_file("f", key + 1) &&
                    cuda::expert_path_folder("0").empty(),
                "expert path rates: the v4 file round-trips; another key or a broken checksum is not read");
    // The hash every key and checksum file of the offload caches is named by: FNV-1a over the bytes' little-endian
    // 8-byte words, the last one zero-padded, from any address; one value pinned so files written before still match.
    {
      unsigned char bytes[48];
      for (int i = 0; i < 48; ++i) bytes[i] = static_cast<unsigned char>(i * 37 + 11);
      bool same = true;
      for (size_t at = 0; at < 8; ++at)
        for (size_t n = 0; n <= 40; ++n) {
          uint64_t want = cuda::kFingerprintSeed;
          for (size_t i = 0; i < n; i += 8) {
            uint64_t word = 0;
            for (size_t k = 0; k < 8 && i + k < n; ++k) word |= uint64_t(bytes[at + i + k]) << (8 * k);
            want = (want ^ word) * 1099511628211ull;
          }
          same = same && cuda::fingerprint_bytes(cuda::kFingerprintSeed, bytes + at, n) == want;
        }
      const std::string pinned = "flyx expert profile: 27 bytes";
      test::check(same && cuda::fingerprint_bytes(cuda::kFingerprintSeed, pinned.data(), pinned.size()) ==
                              0xcd49682674cba3dfull,
                  "fingerprint_bytes: FNV-1a over zero-padded little-endian words at any address and length");
    }
    // M7: plan calibration machine ID stays pinned to v3 hash seed independent of rates cache version bumps, and
    // returns 0 on empty identity strings.
    {
      const std::string id = "RTX 5070 Ti|0000:01:00|58000|9800X3D|7|6";
      const uint64_t want_v3 = cuda::fingerprint_bytes(cuda::kFingerprintSeed ^ 3u, id.data(), id.size());
      const uint64_t got_v3 = cuda::expert_path_machine_id_from_string(id);
      test::check(got_v3 == want_v3 && got_v3 != key && cuda::expert_path_machine_id_from_string("") == 0,
                  "M7: machine ID hash stays pinned to v3 seed (decoupled from v4 rates key) and maps empty to 0");
    }
    // L1: v4 decoder rejects trailing junk, extra fields, invalid versions/threads, and implausible extreme rates
    // (even with a matching checksum), without mutating *out; encoder rejects invalid/out-of-range inputs; arithmetic
    // degrades cleanly on extreme finite values.
    {
      auto with_sum = [](const std::string& body) {
        char sum[40];
        std::snprintf(sum, sizeof(sum), "sum %016llx\n",
                      static_cast<unsigned long long>(
                          cuda::fingerprint_bytes(cuda::kFingerprintSeed, body.data(), body.size())));
        return body + sum;
      };
      char key_hex[32];
      std::snprintf(key_hex, sizeof(key_hex), "%016llx", static_cast<unsigned long long>(key));
      auto make_body = [&](const char* ver, const char* rates, const char* choices, const char* visits,
                           const char* hybrid) {
        return std::string("flyx expert path rates ") + ver + "\nkey " + key_hex + "\nrates " + rates + "\nchoices " +
               choices + "\nvisits " + visits + "\nhybrid " + hybrid + "\n";
      };
      const std::string valid_body =
          make_body("4", "27.25 58.5 41.125 7 6", "58.5 52.75 41.125 47.5", "42.5 55.25 38.0 49.5",
                    "26.5 21.0 31.5 22.5 35.0");
      PathRates sentinel;
      sentinel.link = 123.5;
      auto rejected = [&](const std::string& bad) {
        PathRates dst = sentinel;
        return !cuda::decode_path_rates(bad, key, &dst) && dst.link == sentinel.link;
      };
      test::check(rejected(text + "trailing\n") &&
                      rejected(text.substr(0, text.size() - 1) + " junk\n") &&
                      rejected(with_sum(valid_body + "extra 1\n")) &&
                      rejected(with_sum(make_body("4", "27.25 58.5 41.125 7 6", "58.5 52.75 41.125 47.5",
                                                  "42.5 55.25 38.0 49.5", "26.5 21.0 31.5 22.5 35.0 99.0"))),
                  "L1: v4 decoder rejects trailing data after checksum or inside body without mutating *out");
      test::check(rejected(with_sum(make_body("4", "1e300 58.5 41.125 7 6", "58.5 52.75 41.125 47.5",
                                              "42.5 55.25 38.0 49.5", "26.5 21.0 31.5 22.5 35.0"))) &&
                      rejected(with_sum(make_body("4", "1e9 58.5 41.125 7 6", "58.5 52.75 41.125 47.5",
                                                  "42.5 55.25 38.0 49.5", "26.5 21.0 31.5 22.5 35.0"))) &&
                      rejected(with_sum(make_body("4", "-1.0 58.5 41.125 7 6", "58.5 52.75 41.125 47.5",
                                                  "42.5 55.25 38.0 49.5", "26.5 21.0 31.5 22.5 35.0"))) &&
                      rejected(with_sum(make_body("4", "27.25 58.5 41.125 0 6", "58.5 52.75 41.125 47.5",
                                                  "42.5 55.25 38.0 49.5", "26.5 21.0 31.5 22.5 35.0"))) &&
                      rejected(with_sum(make_body("4", "27.25 58.5 41.125 7 99999", "58.5 52.75 41.125 47.5",
                                                  "42.5 55.25 38.0 49.5", "26.5 21.0 31.5 22.5 35.0"))) &&
                      rejected(with_sum(make_body("40", "27.25 58.5 41.125 7 6", "58.5 52.75 41.125 47.5",
                                                  "42.5 55.25 38.0 49.5", "26.5 21.0 31.5 22.5 35.0"))) &&
                      rejected(with_sum(make_body("4junk", "27.25 58.5 41.125 7 6", "58.5 52.75 41.125 47.5",
                                                  "42.5 55.25 38.0 49.5", "26.5 21.0 31.5 22.5 35.0"))),
                  "L1: v4 decoder rejects implausible rates, invalid thread counts, and bad versions even with valid sum");
      PathRates bad_enc = r;
      bad_enc.link = 1e9;
      PathRates bad_thr = r;
      bad_thr.cpu_threads = 0;
      PathRates extreme{};
      extreme.link = extreme.link_mapped = std::numeric_limits<double>::max();
      extreme.cpu = extreme.cpu_r1 = extreme.cpu_r4 = std::numeric_limits<double>::max();
      extreme.hybrid_link = extreme.hybrid_exact = std::numeric_limits<double>::max();
      double em = 0, eh = 0, ec = 0;
      cuda::expert_path_times(extreme, 4, &em, &eh, &ec);
      test::check(cuda::encode_path_rates(key, bad_enc).empty() && cuda::encode_path_rates(key, bad_thr).empty() &&
                      cuda::cpu_rate_at(extreme, 4) == 0.0 && std::isinf(em) && std::isinf(eh) && std::isinf(ec) &&
                      cuda::choose_expert_path(extreme, 4) == ExpertPath::mapped,
                  "L1: encoder refuses out-of-range inputs and arithmetic degrades safely on DBL_MAX");
    }

    // Round-shape pricing: visit-level CPU rate interpolates linearly in 1/R between R=1 and R=4, bounded by r.cpu.
    // On a PCIe 5.0 x16 Windows host with DDR5 headroom, R=1 picks hybrid while R=4 picks cpu; saturated DDR stays
    // mapped at R=1; on a slower link (PCIe 5.0 x8 / PCIe 4.0 x16), cpu wins at both R=1 and R=4.
    {
      PathRates win5;
      win5.link = 57.8;
      win5.link_mapped = 53.5;
      win5.cpu = 68.9;
      win5.cpu_r1 = 56.8;
      win5.cpu_r4 = 69.4;
      win5.exact = 60.0;
      win5.hybrid_link = 32.4;
      win5.hybrid_exact = 58.2;
      const double r1 = cuda::cpu_rate_at(win5, 1), r2 = cuda::cpu_rate_at(win5, 2),
                   r4 = cuda::cpu_rate_at(win5, 4), r8 = cuda::cpu_rate_at(win5, 8);
      test::check(std::abs(r1 - 56.8) < 1e-9 && std::abs(r4 - 69.4) < 1e-9 && r1 < r2 && r2 < r4 &&
                      r8 <= std::max(win5.cpu, win5.cpu_r4) + 1e-9,
                  "cpu_rate_at: exact endpoints at R=1/R=4 and monotonic 1/R interpolation bounded by streaming rate");
      test::check(cuda::choose_expert_path(win5, 1) == ExpertPath::hybrid &&
                      cuda::choose_expert_path(win5, 4) == ExpertPath::cpu &&
                      cuda::choose_expert_path(win5, 4, false) == ExpertPath::hybrid,
                  "expert path: R=1 picks hybrid on fast link with DDR headroom, R=4 picks cpu, guard falls back to hybrid");
      // Saturated DDR (concurrent GPU+CPU offers no headroom over solo mapped read) with slower R=1 visit rate:
      // stays mapped at R=1 (and on guard fallback), picks cpu at R=4.
      PathRates sat = win5;
      sat.cpu_r1 = 34.0;
      sat.cpu_r4 = 48.0;
      sat.hybrid_link = 32.0;
      sat.hybrid_exact = 22.0;
      test::check(cuda::choose_expert_path(sat, 1) == ExpertPath::mapped &&
                      cuda::choose_expert_path(sat, 4) == ExpertPath::cpu &&
                      cuda::choose_expert_path(sat, 4, false) == ExpertPath::mapped,
                  "expert path: saturated DDR stays mapped at R=1 (and on guard fallback) while R=4 picks cpu");
      // Slower link (PCIe 5.0 x8 / PCIe 4.0 x16): CPU visit rate beats hybrid at both R=1 and R=4.
      PathRates lin_x8;
      lin_x8.link = 28.9;
      lin_x8.link_mapped = 27.0;
      lin_x8.cpu = 79.8;
      lin_x8.cpu_r1 = 65.0;
      lin_x8.cpu_r4 = 78.0;
      lin_x8.exact = 65.0;
      lin_x8.hybrid_link = 26.9;
      lin_x8.hybrid_exact = 63.2;
      test::check(cuda::choose_expert_path(lin_x8, 1) == ExpertPath::cpu &&
                      cuda::choose_expert_path(lin_x8, 4) == ExpertPath::cpu &&
                      cuda::choose_expert_path(lin_x8, 1, false) == ExpertPath::hybrid,
                  "expert path: CPU wins at both R=1 and R=4 on x8 link, guard falls back to hybrid");
      // M5: partial visit rates (only cpu_r4 populated, or only cpu_r1, or link_mapped without link) degrade cleanly.
      PathRates only_r4;
      only_r4.cpu = 80.0;
      only_r4.cpu_r4 = 64.0;
      test::check(std::abs(cuda::cpu_rate_at(only_r4, 1) - 64.0) < 1e-12 &&
                      std::abs(cuda::cpu_rate_at(only_r4, 4) - 64.0) < 1e-12,
                  "expert path: cpu_rate_at uses cpu_r4 when cpu_r1 is missing");
      PathRates only_r1;
      only_r1.cpu = 80.0;
      only_r1.cpu_r1 = 35.0;
      test::check(std::abs(cuda::cpu_rate_at(only_r1, 1) - 35.0) < 1e-12 &&
                      std::abs(cuda::cpu_rate_at(only_r1, 4) - 35.0) < 1e-12,
                  "expert path: cpu_rate_at uses cpu_r1 when cpu_r4 is missing");
      PathRates mapped_only = lin_x8;
      mapped_only.link = 0;
      test::check(cuda::choose_expert_path(mapped_only, 1) == ExpertPath::cpu &&
                      cuda::choose_expert_path(mapped_only, 1, false) == ExpertPath::hybrid,
                  "expert path: choose_expert_path honors link_mapped even when r.link is 0");
      // M6 + R2-M5: byte-weighted gate|up share across homogeneous, mixed-precision, separate gate/up,
      // hybrid-ineligible, mixed-eligibility, and mapped_cold_split-redistributed MoE layers.
      {
        flyx_tensor_view t_gu{}, t_gate{}, t_up{}, t_down_nvfp4{}, t_down_q8{};
        t_gu.dtype = FLYX_DT_GGML_NVFP4;
        t_gu.ndim = 3;
        t_gu.shape[0] = 8;
        t_gu.shape[1] = 512;
        t_gu.shape[2] = 256;
        t_gu.nbytes = 7200;
        t_gate.dtype = FLYX_DT_GGML_NVFP4;
        t_gate.ndim = 3;
        t_gate.shape[0] = 8;
        t_gate.shape[1] = 256;
        t_gate.shape[2] = 256;
        t_gate.nbytes = 3600;
        t_up = t_gate;
        t_down_nvfp4.dtype = FLYX_DT_GGML_NVFP4;
        t_down_nvfp4.ndim = 3;
        t_down_nvfp4.shape[0] = 8;
        t_down_nvfp4.shape[1] = 256;
        t_down_nvfp4.shape[2] = 256;
        t_down_nvfp4.nbytes = 3600;
        t_down_q8.dtype = FLYX_DT_GGML_Q8_0;
        t_down_q8.ndim = 3;
        t_down_q8.shape[0] = 8;
        t_down_q8.shape[1] = 256;
        t_down_q8.shape[2] = 256;
        t_down_q8.nbytes = 6800;

        flyx_tensor_view t_gu_128 = t_gu;  // hidden=128 fails hidden % 256 == 0 hybrid check
        t_gu_128.shape[2] = 128;
        t_gu_128.nbytes = 7200;
        flyx_tensor_view t_gu_128_big = t_gu_128;  // larger layer evicted first by mapped_cold_split
        t_gu_128_big.shape[0] = 16;
        t_gu_128_big.nbytes = 14400;
        flyx_tensor_view t_gu_256_small = t_gu;
        t_gu_256_small.shape[0] = 16;
        t_gu_256_small.nbytes = 7200;
        flyx_tensor_view t_up_q8 = t_up;
        t_up_q8.dtype = FLYX_DT_GGML_Q8_0;
        flyx_tensor_view t_up_bad_n = t_up;
        t_up_bad_n.shape[1] = 128;

        flyx_weight ws[10]{};
        ws[0].t = &t_gu;
        ws[1].t = &t_down_nvfp4;
        ws[2].t = &t_down_q8;
        ws[3].t = &t_gate;
        ws[4].t = &t_up;
        ws[5].t = &t_gu_128;
        ws[6].t = &t_gu_128_big;
        ws[7].t = &t_gu_256_small;
        ws[8].t = &t_up_q8;
        ws[8].activations = FLYX_ACT_Q8;
        ws[9].t = &t_up_bad_n;

        flyx_block b_hom{};
        b_hom.kind = FLYX_BLOCK_MOE;
        b_hom.moe.hidden = 256;
        b_hom.moe.n_experts = 8;
        b_hom.moe.top_k = 2;
        b_hom.moe.gate_up = 0;
        b_hom.moe.down = 1;
        flyx_model_desc d_hom{};
        d_hom.n_blocks = 1;
        d_hom.blocks = &b_hom;
        d_hom.n_weights = 10;
        d_hom.weights = ws;
        test::check(std::abs(cuda::nvfp4_expert_gu_share(d_hom, 4) - (2.0 / 3.0)) < 1e-12 &&
                        std::abs(cuda::nvfp4_expert_gu_share(d_hom, 8) - (2.0 / 3.0)) < 1e-12,
                    "M6: homogeneous NVFP4 gu_share == 2/3 (and falls back to 2/3 when all resident)");
        flyx_block b_mix = b_hom;
        b_mix.moe.down = 2;  // Q8_0 down: 7200 / (7200 + 6800) = 18 / 35
        flyx_model_desc d_mix = d_hom;
        d_mix.blocks = &b_mix;
        const double want_mix = 7200.0 / (7200.0 + 6800.0);
        test::check(std::abs(cuda::nvfp4_expert_gu_share(d_mix, 4) - want_mix) < 1e-12,
                    "M6: mixed NVFP4 gate|up + Q8_0 down uses byte-weighted gu_share");
        flyx_block b_sep{};
        b_sep.kind = FLYX_BLOCK_MOE;
        b_sep.moe.hidden = 256;
        b_sep.moe.n_experts = 8;
        b_sep.moe.top_k = 2;
        b_sep.moe.separate_gate_up = 1;
        b_sep.moe.gate = 3;
        b_sep.moe.up = 4;
        b_sep.moe.down = 2;
        flyx_model_desc d_sep = d_hom;
        d_sep.blocks = &b_sep;
        test::check(std::abs(cuda::nvfp4_expert_gu_share(d_sep, 4) - want_mix) < 1e-12,
                    "M6: separate gate + up sums both tensors against down");

        // R2-M5 (1): hidden=128 fails hybrid's hidden%256==0 predicate -> gu_share == 0 and stays mapped even when
        // concurrent hybrid rate is 2x link.
        flyx_block b_inelig = b_hom;
        b_inelig.moe.hidden = 128;
        b_inelig.moe.gate_up = 5;
        flyx_model_desc d_inelig = d_hom;
        d_inelig.blocks = &b_inelig;
        test::check(cuda::nvfp4_expert_gu_share(d_inelig, 4) == 0.0,
                    "R2-M5: hidden=128 NVFP4 layer is hybrid-ineligible (gu_share == 0)");
        test::check(cuda::nvfp4_expert_gu_share(d_hom, 4, true, 0) == 0.0,
                    "R2-M5: NVFP4 under MMA rounds (rounds=0) is hybrid-ineligible (gu_share == 0)");

        // R2-M5 (2): separate gate/up with mismatched input precision (vec f32 NVFP4 + q8 Q8_0) or mismatched N.
        flyx_block b_sep_f32_mismatch = b_sep;
        b_sep_f32_mismatch.moe.up = 8;
        flyx_model_desc d_sep_mis = d_hom;
        d_sep_mis.blocks = &b_sep_f32_mismatch;
        test::check(cuda::nvfp4_expert_gu_share(d_sep_mis, 4, true, 1) == 0.0 &&
                        cuda::nvfp4_expert_gu_share(d_sep_mis, 4, true, 2) > 0.0,
                    "R2-M5: separate NVFP4+Q8_0 rejects mismatched f32/q8 inputs under vec (rounds=1) and accepts q8");
        flyx_block b_sep_n_mismatch = b_sep;
        b_sep_n_mismatch.moe.up = 9;
        flyx_model_desc d_sep_nmis = d_hom;
        d_sep_nmis.blocks = &b_sep_n_mismatch;
        test::check(cuda::nvfp4_expert_gu_share(d_sep_nmis, 4) == 0.0,
                    "R2-M5: separate gate/up with mismatched output width N is hybrid-ineligible");

        // R2-M5 (3): mixed-eligibility model charges ineligible layer's gate|up to serial bucket (7200 / 21600 = 1/3).
        flyx_block bs_mixed[2] = {b_hom, b_inelig};
        flyx_model_desc d_mixed_elig = d_hom;
        d_mixed_elig.n_blocks = 2;
        d_mixed_elig.blocks = bs_mixed;
        test::check(std::abs(cuda::nvfp4_expert_gu_share(d_mixed_elig, 4) - (1.0 / 3.0)) < 1e-12,
                    "R2-M5: mixed eligible + ineligible layers weight only eligible gate|up bytes");

        // R2-M5 (4): mapped_cold_split consolidation (16 experts, top_k=2, gpu_experts=15 => total cold=2,
        // rows_per_expert_route=8 => spread=1 => larger ineligible layer takes all 2 cold experts, smaller eligible
        // layer stays all-hot => effective gu_share == 0.0).
        flyx_block bs_redist[2]{};
        bs_redist[0].kind = FLYX_BLOCK_MOE;
        bs_redist[0].moe.hidden = 128;
        bs_redist[0].moe.n_experts = 16;
        bs_redist[0].moe.top_k = 2;
        bs_redist[0].moe.gate_up = 6;  // 14400 bytes -> larger -> evicted first
        bs_redist[0].moe.down = 1;
        bs_redist[1].kind = FLYX_BLOCK_MOE;
        bs_redist[1].moe.hidden = 256;
        bs_redist[1].moe.n_experts = 16;
        bs_redist[1].moe.top_k = 2;
        bs_redist[1].moe.gate_up = 7;  // 7200 bytes -> smaller -> stays all-hot under mapped_cold_split
        bs_redist[1].moe.down = 1;
        flyx_model_desc d_redist = d_hom;
        d_redist.n_blocks = 2;
        d_redist.blocks = bs_redist;
        test::check(cuda::nvfp4_expert_gu_share(d_redist, 15) == 0.0,
                    "R2-M5: mapped_cold_split evicting only the larger ineligible layer yields gu_share == 0");

        // Verify smaller gu_share increases hybrid time (less of the expert benefits from CPU overlap) and can flip
        // hybrid -> mapped when down dominates or no gate|up is hybrid-eligible.
        PathRates hy;
        hy.link = hy.link_mapped = 40.0;
        hy.cpu = hy.cpu_r1 = hy.cpu_r4 = 10.0;  // keep CPU out of contention
        hy.hybrid_link = 40.0;
        hy.hybrid_exact = 40.0;  // 2x aggregate on gate|up => at gu=2/3 speedup is 1 / (1/3 + 1/3) = 1.5x > 1.25x
        double m1, h1, c1, m2, h2, c2;
        cuda::expert_path_times(hy, 1, &m1, &h1, &c1, 2.0 / 3.0);
        cuda::expert_path_times(hy, 1, &m2, &h2, &c2, 0.30);  // at gu=0.30 speedup is 1 / (0.15 + 0.70) = 1.176x < 1.25x
        test::check(h2 > h1 && cuda::choose_expert_path(hy, 1, true, 2.0 / 3.0) == ExpertPath::hybrid &&
                        cuda::choose_expert_path(hy, 1, true, 0.30) == ExpertPath::mapped &&
                        cuda::choose_expert_path(hy, 1, true, cuda::nvfp4_expert_gu_share(d_inelig, 4)) ==
                            ExpertPath::mapped,
                    "M6+R2-M5: ineligible or low gu_share keeps mapped over hybrid");

        // Q4_K hybrid eligibility: stride/scale bytes, stacked, separate, mixed with IQ3_XXS / NVFP4,
        // packed_blocks=false, activations != FLYX_ACT_Q8, and hidden % 256 != 0.
        {
          test::check(cuda::cpu_gate_up_type(FLYX_DT_GGML_Q4_K) &&
                          cuda::cpu_gate_up_stride(FLYX_DT_GGML_Q4_K) == 144 &&
                          cuda::cpu_gate_up_scale_bytes(FLYX_DT_GGML_Q4_K) == 4 &&
                          !cuda::cpu_gate_up_f32(FLYX_DT_GGML_Q4_K),
                      "Q4_K: cpu_gate_up metadata matches FQ4_K (144-byte payload, 4-byte scales, q8 inputs)");
          flyx_tensor_view t_gu_q4k = t_gu;
          t_gu_q4k.dtype = FLYX_DT_GGML_Q4_K;
          t_gu_q4k.nbytes = 14400;
          flyx_tensor_view t_gate_q4k = t_gate;
          t_gate_q4k.dtype = FLYX_DT_GGML_Q4_K;
          t_gate_q4k.nbytes = 7200;
          flyx_tensor_view t_up_q4k = t_gate_q4k;
          flyx_tensor_view t_up_iq3 = t_gate;
          t_up_iq3.dtype = FLYX_DT_GGML_IQ3_XXS;
          t_up_iq3.nbytes = 4800;
          flyx_tensor_view t_down_q4k = t_down_nvfp4;
          t_down_q4k.dtype = FLYX_DT_GGML_Q4_K;
          t_down_q4k.nbytes = 7200;
          flyx_tensor_view t_gu_q4k_128 = t_gu_q4k;
          t_gu_q4k_128.shape[2] = 128;

          flyx_weight qws[8]{};
          qws[0].t = &t_gu_q4k;
          qws[0].activations = FLYX_ACT_Q8;
          qws[1].t = &t_down_q4k;
          qws[1].activations = FLYX_ACT_Q8;
          qws[2].t = &t_gate_q4k;
          qws[2].activations = FLYX_ACT_Q8;
          qws[3].t = &t_up_q4k;
          qws[3].activations = FLYX_ACT_Q8;
          qws[4].t = &t_up_iq3;
          qws[4].activations = FLYX_ACT_Q8;
          qws[5].t = &t_up;  // NVFP4 up
          qws[6].t = &t_gu_q4k;  // activations == 0 (not FLYX_ACT_Q8)
          qws[7].t = &t_gu_q4k_128;
          qws[7].activations = FLYX_ACT_Q8;

          flyx_block b_q4k{};
          b_q4k.kind = FLYX_BLOCK_MOE;
          b_q4k.moe.hidden = 256;
          b_q4k.moe.n_experts = 8;
          b_q4k.moe.top_k = 2;
          b_q4k.moe.gate_up = 0;
          b_q4k.moe.down = 1;
          flyx_model_desc d_q4k{};
          d_q4k.n_blocks = 1;
          d_q4k.blocks = &b_q4k;
          d_q4k.n_weights = 8;
          d_q4k.weights = qws;
          test::check(std::abs(cuda::nvfp4_expert_gu_share(d_q4k, 4, true, 0) - (2.0 / 3.0)) < 1e-12 &&
                          cuda::nvfp4_expert_gu_share(d_q4k, 4, false, 0) == 0.0,
                      "Q4_K: stacked Q4_K layer is hybrid-eligible when packed_blocks=true and ineligible when false");

          flyx_block b_q4k_no_act = b_q4k;
          b_q4k_no_act.moe.gate_up = 6;
          flyx_model_desc d_q4k_no_act = d_q4k;
          d_q4k_no_act.blocks = &b_q4k_no_act;
          test::check(cuda::nvfp4_expert_gu_share(d_q4k_no_act, 4, true, 0) == 0.0,
                      "Q4_K: gate_up without FLYX_ACT_Q8 is hybrid-ineligible");

          flyx_block b_q4k_128 = b_q4k;
          b_q4k_128.moe.hidden = 128;
          b_q4k_128.moe.gate_up = 7;
          flyx_model_desc d_q4k_128 = d_q4k;
          d_q4k_128.blocks = &b_q4k_128;
          test::check(cuda::nvfp4_expert_gu_share(d_q4k_128, 4, true, 0) == 0.0,
                      "Q4_K: hidden=128 (% 256 != 0) is hybrid-ineligible");

          flyx_block b_q4k_sep = b_q4k;
          b_q4k_sep.moe.separate_gate_up = 1;
          b_q4k_sep.moe.gate = 2;
          b_q4k_sep.moe.up = 3;
          flyx_model_desc d_q4k_sep = d_q4k;
          d_q4k_sep.blocks = &b_q4k_sep;
          test::check(std::abs(cuda::nvfp4_expert_gu_share(d_q4k_sep, 4, true, 0) - (2.0 / 3.0)) < 1e-12,
                      "Q4_K: separate Q4_K gate + Q4_K up is hybrid-eligible");

          flyx_block b_q4k_iq3 = b_q4k_sep;
          b_q4k_iq3.moe.up = 4;  // IQ3_XXS up (4800 bytes) -> (7200 + 4800) / (7200 + 4800 + 7200) = 12000 / 19200
          flyx_model_desc d_q4k_iq3 = d_q4k;
          d_q4k_iq3.blocks = &b_q4k_iq3;
          test::check(std::abs(cuda::nvfp4_expert_gu_share(d_q4k_iq3, 4, true, 0) - (12000.0 / 19200.0)) < 1e-12,
                      "Q4_K: separate Q4_K gate + IQ3_XXS up is hybrid-eligible");

          flyx_block b_q4k_nvfp4 = b_q4k_sep;
          b_q4k_nvfp4.moe.up = 5;  // NVFP4 up: rejected under vec (rounds=1), accepted under q8 (rounds=2)
          flyx_model_desc d_q4k_nvfp4 = d_q4k;
          d_q4k_nvfp4.blocks = &b_q4k_nvfp4;
          test::check(cuda::nvfp4_expert_gu_share(d_q4k_nvfp4, 4, true, 1) == 0.0 &&
                          cuda::nvfp4_expert_gu_share(d_q4k_nvfp4, 4, true, 2) > 0.0,
                      "Q4_K: separate Q4_K + NVFP4 rejects vec f32 mismatch and accepts q8 rounds");
        }
      }
      // L3/N1: edge hints (0, negative, INT_MAX), uncapped R=8 ceiling, slow-wide noise guard, strict 1.25x hybrid
      // threshold, and inclusive 0.70/0.85 CPU thresholds.
      {
        PathRates climb;
        climb.cpu = 80.0;
        climb.cpu_r1 = 10.0;
        climb.cpu_r4 = 60.0;
        // Exact analytical reciprocal-rate values: R=1 -> 10, R=2 -> 22.5, R=4 -> 60, R=8 -> capped at 80, INT_MAX -> 80.
        test::check(std::abs(cuda::cpu_rate_at(climb, 0) - 10.0) < 1e-12 &&
                        std::abs(cuda::cpu_rate_at(climb, -5) - 10.0) < 1e-12 &&
                        std::abs(cuda::cpu_rate_at(climb, 2) - 22.5) < 1e-12 &&
                        std::abs(cuda::cpu_rate_at(climb, 4) - 60.0) < 1e-12 &&
                        std::abs(cuda::cpu_rate_at(climb, 8) - 80.0) < 1e-12 &&
                        std::abs(cuda::cpu_rate_at(climb, INT_MAX) - 80.0) < 1e-12,
                    "L3: cpu_rate_at normalizes R<=0 to R=1, matches analytical 1/R curve, and caps R>=8/INT_MAX");
        PathRates slow_wide;
        slow_wide.cpu = 80.0;
        slow_wide.cpu_r1 = 50.0;
        slow_wide.cpu_r4 = 40.0;
        test::check(std::abs(cuda::cpu_rate_at(slow_wide, 4) - 40.0) < 1e-12 &&
                        std::abs(cuda::cpu_rate_at(slow_wide, 8) - 40.0) < 1e-12 &&
                        std::abs(cuda::cpu_rate_at(slow_wide, INT_MAX) - 40.0) < 1e-12,
                    "L3: slow-wide (r4 < r1) noise guard never extrapolates slower past R=4");
        // Strict 1.25x hybrid threshold: at gu=2/3, mapped=1/40, hybrid=1/50 gives mapped/hybrid = 1.25 exactly.
        // Solve (2/3)/agg + (1/3)/40 = 1/50 => (2/3)/agg = 1/50 - 1/120 = 7/600 => agg = 400/7.
        PathRates hy_eq;
        hy_eq.link = hy_eq.link_mapped = 40.0;
        hy_eq.cpu = hy_eq.cpu_r1 = hy_eq.cpu_r4 = 1.0;
        hy_eq.hybrid_link = 200.0 / 7.0;
        hy_eq.hybrid_exact = 200.0 / 7.0;
        PathRates hy_over = hy_eq;
        hy_over.hybrid_exact += 0.01;
        test::check(cuda::choose_expert_path(hy_eq, 1) == ExpertPath::mapped &&
                        cuda::choose_expert_path(hy_over, 1) == ExpertPath::hybrid,
                    "L3: hybrid requires strict >1.25x gain over mapped (exact 1.25x stays mapped)");
        // Inclusive 0.70 CPU vs mapped boundary.
        PathRates cm_eq;
        cm_eq.link = cm_eq.link_mapped = 50.0;
        cm_eq.cpu = cm_eq.cpu_r1 = cm_eq.cpu_r4 = 35.0;  // 0.70 * 50.0
        PathRates cm_below = cm_eq;
        cm_below.cpu = cm_below.cpu_r1 = cm_below.cpu_r4 = 34.999;
        test::check(cuda::choose_expert_path(cm_eq, 1) == ExpertPath::cpu &&
                        cuda::choose_expert_path(cm_below, 1) == ExpertPath::mapped,
                    "L3: CPU vs mapped boundary is inclusive at 0.70x");
        // Inclusive 0.85 CPU vs qualifying hybrid boundary: mapped=40, agg=80 => hybrid time = (2/3)/80 + (1/3)/40 = 1/60,
        // hybrid rate = 60 (> 1.25*40 = 50), so 0.85 * 60 = 51.0 exactly.
        PathRates ch_eq;
        ch_eq.link = ch_eq.link_mapped = 40.0;
        ch_eq.hybrid_link = 40.0;
        ch_eq.hybrid_exact = 40.0;
        ch_eq.cpu = ch_eq.cpu_r1 = ch_eq.cpu_r4 = 51.0;
        PathRates ch_below = ch_eq;
        ch_below.cpu = ch_below.cpu_r1 = ch_below.cpu_r4 = 50.999;
        test::check(cuda::choose_expert_path(ch_eq, 1) == ExpertPath::cpu &&
                        cuda::choose_expert_path(ch_below, 1) == ExpertPath::hybrid,
                    "L3: CPU vs qualifying hybrid boundary is inclusive at 0.85x");
      }
    }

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
    // Independent analytical hybrid formula: (2/3)/(hybrid_link_q8 + hybrid_exact_q8) + (1/3)/link_mapped.
    const double want_hyb_q8 = (2.0 / 3.0) / (r.hybrid_link_q8 + r.hybrid_exact_q8) + (1.0 / 3.0) / r.link_mapped;
    test::check(std::abs(cuda::expert_choice_seconds_per_gb(r, cpu_gpu, 1) - 1 / r.cpu_gpu_r1) < 1e-12 &&
                    std::abs(cuda::expert_choice_seconds_per_gb(r, cpu_gpu, 4) - 1 / r.cpu_gpu_r4) < 1e-12 &&
                    std::abs(cuda::expert_choice_seconds_per_gb(r, cpu_ggml, 1) - 1 / r.cpu_ggml_r1) < 1e-12 &&
                    std::abs(cuda::expert_choice_seconds_per_gb(r, hyb_q8, 1) - want_hyb_q8) < 1e-12 &&
                    std::abs(cuda::expert_choice_seconds_per_gb(r, mapped, 1) - 1 / r.link_mapped) < 1e-12 &&
                    std::abs(cuda::expert_choice_seconds_per_gb(r, hyb_mma, 1) - 1 / r.link_mapped) < 1e-12,
                "expert choice: predicted cold time (s/GB) matches independent analytical formulas per choice and row "
                "count");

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
    const int base_cores = cuda::cpu_static_threads(0);
    test::check(base_cores >= 1 && base_cores <= 64 &&
                    cuda::cpu_static_threads(500) == 1 &&
                    cuda::cpu_static_threads(4000) == std::min(base_cores, 4),
                "cpu_static_threads: bounded by static quota and independent of live CoreLedger leases");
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
    const uint64_t gen0 = cuda::expert_profile_generation();
    test::check(!cuda::load_expert_profile(file, print, &increments), "cache miss");
    test::check(cuda::merge_expert_profile(file, print, &increments) && cuda::expert_profile_generation() == gen0 + 1,
                "create local profile");
    increments = written;
    test::check(cuda::merge_expert_profile(file, print, &increments) && cuda::expert_profile_generation() == gen0 + 2,
                "merge another engine's counts");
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
      const uint64_t gen_before = cuda::expert_profile_generation();
      const auto t0 = std::chrono::steady_clock::now();
      const bool merged = cuda::merge_expert_profile(file, print, &delta);
      const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      layers = empty();
      test::check(locked && !merged && waited < 5 && delta[0].scores == written[0].scores &&
                      cuda::expert_profile_generation() == gen_before &&
                      cuda::load_expert_profile(file, print, &layers) && layers[0].scores[0] == 36,
                  "a lock another process holds: no wait, the counts stay with the caller");
#ifdef _WIN32
      if (held != INVALID_HANDLE_VALUE) CloseHandle(held);
#else
      if (held >= 0) ::close(held);
#endif
      test::check(cuda::merge_expert_profile(file, print, &delta) && delta[0].scores[0] == 45 &&
                      cuda::expert_profile_generation() == gen_before + 1,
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

    // HybridPool::start() with small column counts (half < 32 and down_N < 32): must clamp cleanly without UB and
    // reproduce direct cpu_gate_up() / cpu_situ_exact_stage_q8() outputs bit-for-bit.
    {
      const CpuIsa isa = cuda::cpu_gate_up_isa();
      std::vector<std::unique_ptr<std::vector<uint8_t>>> planes_keep;
      cuda::HybridPool pool(2, isa);
      constexpr int K = 64, R = 2;
      constexpr size_t kPage = 4096;
      auto reg_plane = [&](const void* ptr, size_t bytes) {
        const auto* base = static_cast<const uint8_t*>(ptr);
        const size_t pages = std::max<size_t>(1, (bytes + kPage - 1) / kPage);
        pool.add_plane(base, pages, kPage);
        for (size_t p = 0; p < pages; ++p) pool.set_readable(base, p, true);
      };
      auto make_weights = [&](int dt, int rows, int k) -> std::pair<const uint8_t*, const uint8_t*> {
        const size_t p_bytes = size_t(rows) * size_t(k) * size_t(cuda::cpu_gate_up_stride(dt)) / 256;
        const size_t s_bytes = size_t(rows) * size_t(k) * size_t(cuda::cpu_gate_up_scale_bytes(dt)) / 256;
        auto& payload = *planes_keep.emplace_back(std::make_unique<std::vector<uint8_t>>(std::max<size_t>(p_bytes, kPage), 0));
        auto& scales = *planes_keep.emplace_back(std::make_unique<std::vector<uint8_t>>(std::max<size_t>(s_bytes, kPage), 0));
        for (size_t i = 0; i < p_bytes; ++i) payload[i] = uint8_t(rng() & 0xffu);
        if (dt == FLYX_DT_GGML_Q8_0) {
          for (size_t i = 0; i + 1 < s_bytes; i += 2) {
            const uint16_t h = uint16_t(0x3400u + (rng() % 0x0800u));  // finite positive fp16
            std::memcpy(scales.data() + i, &h, 2);
          }
        } else {
          for (size_t i = 0; i < s_bytes; ++i) scales[i] = uint8_t(0x30u + (rng() % 0x18u));  // finite fp8 e4m3
        }
        reg_plane(payload.data(), p_bytes);
        reg_plane(scales.data(), s_bytes);
        return {payload.data(), scales.data()};
      };
      auto run_visit = [&](cuda::HybridMailbox* box, uint32_t gen) {
        std::atomic_thread_fence(std::memory_order_release);
        box->doorbell = gen;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (box->ticket != gen && box->ticket != (gen | cuda::kHybridRefused)) {
          if (std::chrono::steady_clock::now() > deadline) return false;
          std::this_thread::yield();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        return box->ticket == gen;
      };

      cuda::HybridMailbox layout{};
      const size_t box_bytes = cuda::hybrid_mailbox_layout(K, 64, &layout);
      std::vector<uint8_t> raw_storage(box_bytes + 64, 0);
      const uintptr_t aligned = (reinterpret_cast<uintptr_t>(raw_storage.data()) + 63u) & ~uintptr_t(63u);
      auto* box = reinterpret_cast<cuda::HybridMailbox*>(aligned);
      *box = layout;
      pool.add(box);
      pool.wake();
      for (int r = 0; r < R; ++r) {
        for (int k = 0; k < K; ++k) box->x()[size_t(r) * K + k] = int8_t(int(rng() % 61) - 30);
        for (int u = 0; u < K / 32; ++u) box->dx()[size_t(r) * (K / 32) + u] = 0.0625f * float(1 + (rng() % 8));
      }

      uint32_t gen = 0;
      for (int dt : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0}) {
        // Mode 1 (gate|up only), stacked half = 16 < 32.
        {
          constexpr int N = 16;
          const auto [p, s] = make_weights(dt, N, K);
          box->dtype = dt;
          box->up_dtype = 0;
          box->K = K;
          box->N = N;
          box->jobs = 1;
          box->down_dtype = 0;
          box->down_N = 0;
          box->I = 0;
          box->situ_beta = 0.f;
          box->situ_linear_beta = 0.f;
          cuda::HybridJob& hj = box->job[0];
          hj = {};
          hj.payload = reinterpret_cast<uintptr_t>(p);
          hj.scales = reinterpret_cast<uintptr_t>(s);
          hj.gain = 0.75f;
          hj.rows = R;
          for (int r = 0; r < R; ++r) hj.x_rows[r] = hj.out_rows[r] = r;
          gen = cuda::hybrid_next_gen(gen);
          const bool ok_visit = run_visit(box, gen);

          std::vector<float> want(size_t(R) * N, 0.f);
          cuda::CpuGateUpJob ref;
          ref.dtype = dt;
          ref.K = K;
          ref.payload = p;
          ref.scales = s;
          ref.gain = hj.gain;
          ref.x = box->x();
          ref.dx = box->dx();
          ref.rows = R;
          ref.x_rows = hj.x_rows;
          ref.out_rows = hj.out_rows;
          ref.out = want.data();
          ref.ld_out = N;
          cuda::cpu_gate_up(ref, 0, N, isa);
          bool match = ok_visit;
          for (int r = 0; r < R; ++r)
            for (int c = 0; c < N; ++c)
              match = match && box->out()[size_t(r) * box->ld_out + c] == want[size_t(r) * N + c];
          test::check(match, "HybridPool small stacked shape (half=16 < 32) matches cpu_gate_up");
        }

        // Mode 1 (gate|up only), separate gate/up with I = 16, N = 32 (half = 16 < 32).
        {
          constexpr int I = 16, N = 2 * I;
          const auto [gp, gs] = make_weights(dt, I, K);
          const auto [up, us] = make_weights(dt, I, K);
          box->dtype = dt;
          box->up_dtype = dt;
          box->K = K;
          box->N = N;
          box->jobs = 1;
          box->down_dtype = 0;
          box->down_N = 0;
          box->I = 0;
          box->situ_beta = 0.f;
          box->situ_linear_beta = 0.f;
          cuda::HybridJob& hj = box->job[0];
          hj = {};
          hj.payload = reinterpret_cast<uintptr_t>(gp);
          hj.scales = reinterpret_cast<uintptr_t>(gs);
          hj.up_payload = reinterpret_cast<uintptr_t>(up);
          hj.up_scales = reinterpret_cast<uintptr_t>(us);
          hj.gain = 0.75f;
          hj.up_gain = 1.25f;
          hj.rows = R;
          for (int r = 0; r < R; ++r) hj.x_rows[r] = hj.out_rows[r] = r;
          gen = cuda::hybrid_next_gen(gen);
          const bool ok_visit = run_visit(box, gen);

          std::vector<float> want(size_t(R) * N, 0.f);
          for (int is_up : {0, 1}) {
            cuda::CpuGateUpJob ref;
            ref.dtype = dt;
            ref.K = K;
            ref.payload = is_up ? up : gp;
            ref.scales = is_up ? us : gs;
            ref.gain = is_up ? hj.up_gain : hj.gain;
            ref.x = box->x();
            ref.dx = box->dx();
            ref.rows = R;
            ref.x_rows = hj.x_rows;
            ref.out_rows = hj.out_rows;
            ref.out = want.data() + (is_up ? I : 0);
            ref.ld_out = N;
            cuda::cpu_gate_up(ref, 0, I, isa);
          }
          bool match = ok_visit;
          for (int r = 0; r < R; ++r)
            for (int c = 0; c < N; ++c)
              match = match && box->out()[size_t(r) * box->ld_out + c] == want[size_t(r) * N + c];
          test::check(match, "HybridPool small separate gate/up shape (I=16, N=32, half=16 < 32) matches cpu_gate_up");
        }

        // Mode 2 (whole-expert), separate gate/up + down with I = 32, N = 64, down_N = 16 < 32.
        {
          constexpr int I = 32, N = 2 * I, down_N = 16;
          const auto [gp, gs] = make_weights(dt, I, K);
          const auto [up, us] = make_weights(dt, I, K);
          const auto [dp, ds] = make_weights(dt, down_N, I);
          box->dtype = dt;
          box->up_dtype = dt;
          box->K = K;
          box->N = N;
          box->jobs = 1;
          box->down_dtype = dt;
          box->down_N = down_N;
          box->I = I;
          box->situ_beta = 0.f;
          box->situ_linear_beta = 0.f;
          cuda::HybridJob& hj = box->job[0];
          hj = {};
          hj.payload = reinterpret_cast<uintptr_t>(gp);
          hj.scales = reinterpret_cast<uintptr_t>(gs);
          hj.up_payload = reinterpret_cast<uintptr_t>(up);
          hj.up_scales = reinterpret_cast<uintptr_t>(us);
          hj.down_payload = reinterpret_cast<uintptr_t>(dp);
          hj.down_scales = reinterpret_cast<uintptr_t>(ds);
          hj.gain = 0.75f;
          hj.up_gain = 1.25f;
          hj.down_gain = 0.5f;
          hj.rows = R;
          for (int r = 0; r < R; ++r) hj.x_rows[r] = hj.out_rows[r] = r;
          gen = cuda::hybrid_next_gen(gen);
          const bool ok_visit = run_visit(box, gen);

          std::vector<float> gu_ref(size_t(R) * N, 0.f);
          for (int is_up : {0, 1}) {
            cuda::CpuGateUpJob ref;
            ref.dtype = dt;
            ref.K = K;
            ref.payload = is_up ? up : gp;
            ref.scales = is_up ? us : gs;
            ref.gain = is_up ? hj.up_gain : hj.gain;
            ref.x = box->x();
            ref.dx = box->dx();
            ref.rows = R;
            ref.x_rows = hj.x_rows;
            ref.out_rows = hj.out_rows;
            ref.out = gu_ref.data() + (is_up ? I : 0);
            ref.ld_out = N;
            cuda::cpu_gate_up(ref, 0, I, isa);
          }
          std::vector<int8_t> act_q8(size_t(R) * I);
          std::vector<float> act_dx(size_t(R) * (I / 32));
          for (int r = 0; r < R; ++r)
            cuda::cpu_situ_exact_stage_q8(gu_ref.data() + size_t(r) * N, I, 0.f, 0.f,
                                          act_q8.data() + size_t(r) * I, act_dx.data() + size_t(r) * (I / 32));
          std::vector<float> want(size_t(R) * down_N, 0.f);
          cuda::CpuGateUpJob dref;
          dref.dtype = dt;
          dref.K = I;
          dref.payload = dp;
          dref.scales = ds;
          dref.gain = hj.down_gain;
          dref.x = act_q8.data();
          dref.dx = act_dx.data();
          dref.rows = R;
          dref.x_rows = hj.out_rows;
          dref.out_rows = hj.out_rows;
          dref.out = want.data();
          dref.ld_out = down_N;
          cuda::cpu_gate_up(dref, 0, down_N, isa);
          bool match = ok_visit;
          for (int r = 0; r < R; ++r)
            for (int c = 0; c < down_N; ++c)
              match = match && box->out()[size_t(r) * box->ld_out + c] == want[size_t(r) * down_N + c];
          test::check(match, "HybridPool small whole-expert shape (down_N=16 < 32) matches reference");
        }
      }
      pool.remove(box);
    }

    // HybridPool Q4_K (mode 1 stacked, separate, mixed) and Q4_K / IQ3_XXS whole-expert (mode 2: stacked, separate,
    // cross-dtype, and refusal when I % 256 != 0).
    {
      const CpuIsa isa = cuda::cpu_gate_up_isa();
      std::vector<std::unique_ptr<std::vector<uint8_t>>> planes_keep;
      cuda::HybridPool pool(2, isa);
      constexpr int K = 768, R = 3;
      constexpr size_t kPage = 4096;
      auto reg_plane = [&](const void* ptr, size_t bytes) {
        const auto* base = static_cast<const uint8_t*>(ptr);
        const size_t pages = std::max<size_t>(1, (bytes + kPage - 1) / kPage);
        pool.add_plane(base, pages, kPage);
        for (size_t p = 0; p < pages; ++p) pool.set_readable(base, p, true);
      };
      auto make_weights = [&](int dt, int rows, int k) -> std::pair<const uint8_t*, const uint8_t*> {
        const size_t p_bytes = size_t(rows) * size_t(k / 256) * size_t(cuda::cpu_gate_up_stride(dt));
        const size_t s_bytes = size_t(rows) * size_t(k / 256) * size_t(cuda::cpu_gate_up_scale_bytes(dt));
        const size_t p_alloc = std::max<size_t>(1, (p_bytes + kPage - 1) / kPage) * kPage;
        const size_t s_alloc = std::max<size_t>(1, (s_bytes + kPage - 1) / kPage) * kPage;
        auto& payload = *planes_keep.emplace_back(std::make_unique<std::vector<uint8_t>>(p_alloc, 0));
        auto& scales = *planes_keep.emplace_back(std::make_unique<std::vector<uint8_t>>(s_alloc, 0));
        for (size_t i = 0; i < p_bytes; ++i) payload[i] = uint8_t(rng() & 0xffu);
        for (size_t i = 0; i + 1 < s_bytes; i += 2) {
          const uint16_t h = uint16_t((rng() & 0x8000u) | (0x3000u + (rng() % 0x0c00u)));
          std::memcpy(scales.data() + i, &h, 2);
        }
        reg_plane(payload.data(), p_bytes);
        reg_plane(scales.data(), s_bytes);
        return {payload.data(), scales.data()};
      };
      auto run_visit = [&](cuda::HybridMailbox* box, uint32_t gen) -> uint32_t {
        std::atomic_thread_fence(std::memory_order_release);
        box->doorbell = gen;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (box->ticket != gen && box->ticket != (gen | cuda::kHybridRefused)) {
          if (std::chrono::steady_clock::now() > deadline) return 0u;
          std::this_thread::yield();
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        return box->ticket;
      };

      cuda::HybridMailbox layout{};
      const size_t box_bytes = cuda::hybrid_mailbox_layout(K, 1024, &layout);
      std::vector<uint8_t> raw_storage(box_bytes + 64, 0);
      const uintptr_t aligned = (reinterpret_cast<uintptr_t>(raw_storage.data()) + 63u) & ~uintptr_t(63u);
      auto* box = reinterpret_cast<cuda::HybridMailbox*>(aligned);
      *box = layout;
      pool.add(box);
      pool.wake();
      for (int r = 0; r < R; ++r) {
        for (int k = 0; k < K; ++k) box->x()[size_t(r) * K + k] = int8_t(int(rng() % 255) - 127);
        for (int u = 0; u < K / 32; ++u) box->dx()[size_t(r) * (K / 32) + u] = 0.03125f * float(1 + (rng() % 16));
      }

      uint32_t gen = 0;
      // Mode 1: stacked Q4_K (N = 512).
      {
        constexpr int N = 512;
        const auto [p, s] = make_weights(FLYX_DT_GGML_Q4_K, N, K);
        box->dtype = FLYX_DT_GGML_Q4_K;
        box->up_dtype = 0;
        box->K = K;
        box->N = N;
        box->jobs = 1;
        box->down_dtype = 0;
        box->down_N = 0;
        box->I = 0;
        box->situ_beta = 0.f;
        box->situ_linear_beta = 0.f;
        cuda::HybridJob& hj = box->job[0];
        hj = {};
        hj.payload = reinterpret_cast<uintptr_t>(p);
        hj.scales = reinterpret_cast<uintptr_t>(s);
        hj.gain = -0.875f;
        hj.rows = R;
        for (int r = 0; r < R; ++r) {
          hj.x_rows[r] = (r + 1) % R;
          hj.out_rows[r] = r;
        }
        gen = cuda::hybrid_next_gen(gen);
        const bool ok_visit = run_visit(box, gen) == gen;
        std::vector<float> want(size_t(R) * N, 0.f);
        cuda::CpuGateUpJob ref;
        ref.dtype = FLYX_DT_GGML_Q4_K;
        ref.K = K;
        ref.payload = p;
        ref.scales = s;
        ref.gain = hj.gain;
        ref.x = box->x();
        ref.dx = box->dx();
        ref.rows = R;
        ref.x_rows = hj.x_rows;
        ref.out_rows = hj.out_rows;
        ref.out = want.data();
        ref.ld_out = N;
        cuda::cpu_gate_up(ref, 0, N, CpuIsa::scalar);
        bool match = ok_visit;
        for (int r = 0; r < R; ++r)
          for (int c = 0; c < N; ++c)
            match = match && std::memcmp(&box->out()[size_t(r) * box->ld_out + c], &want[size_t(r) * N + c], 4) == 0;
        test::check(match, "HybridPool Q4_K mode 1 stacked matches scalar bit-for-bit");
      }

      // Mode 1: separate Q4_K + Q4_K and mixed Q4_K + IQ3_XXS.
      for (int up_dt : {FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS}) {
        constexpr int I = 256, N = 2 * I;
        const auto [gp, gs] = make_weights(FLYX_DT_GGML_Q4_K, I, K);
        const auto [up, us] = make_weights(up_dt, I, K);
        box->dtype = FLYX_DT_GGML_Q4_K;
        box->up_dtype = up_dt;
        box->K = K;
        box->N = N;
        box->jobs = 1;
        box->down_dtype = 0;
        box->down_N = 0;
        box->I = 0;
        box->situ_beta = 0.f;
        box->situ_linear_beta = 0.f;
        cuda::HybridJob& hj = box->job[0];
        hj = {};
        hj.payload = reinterpret_cast<uintptr_t>(gp);
        hj.scales = reinterpret_cast<uintptr_t>(gs);
        hj.up_payload = reinterpret_cast<uintptr_t>(up);
        hj.up_scales = reinterpret_cast<uintptr_t>(us);
        hj.gain = 0.625f;
        hj.up_gain = 1.125f;
        hj.rows = R;
        for (int r = 0; r < R; ++r) hj.x_rows[r] = hj.out_rows[r] = r;
        gen = cuda::hybrid_next_gen(gen);
        const bool ok_visit = run_visit(box, gen) == gen;
        std::vector<float> want(size_t(R) * N, 0.f);
        for (int is_up : {0, 1}) {
          cuda::CpuGateUpJob ref;
          ref.dtype = is_up ? up_dt : FLYX_DT_GGML_Q4_K;
          ref.K = K;
          ref.payload = is_up ? up : gp;
          ref.scales = is_up ? us : gs;
          ref.gain = is_up ? hj.up_gain : hj.gain;
          ref.x = box->x();
          ref.dx = box->dx();
          ref.rows = R;
          ref.x_rows = hj.x_rows;
          ref.out_rows = hj.out_rows;
          ref.out = want.data() + (is_up ? I : 0);
          ref.ld_out = N;
          cuda::cpu_gate_up(ref, 0, I, CpuIsa::scalar);
        }
        bool match = ok_visit;
        for (int r = 0; r < R; ++r)
          for (int c = 0; c < N; ++c)
            match = match && std::memcmp(&box->out()[size_t(r) * box->ld_out + c], &want[size_t(r) * N + c], 4) == 0;
        test::check(match, "HybridPool Q4_K mode 1 separate/mixed matches scalar bit-for-bit");
      }

      // Mode 2 (whole-expert): stacked and separate gate/up with Q4_K and IQ3_XXS down.
      struct Mode2Case {
        int gu_dt, up_dt, down_dt, I, down_N;
        float beta, linear_beta;
      };
      const Mode2Case m2_cases[] = {
          {FLYX_DT_GGML_Q4_K, 0, FLYX_DT_GGML_Q4_K, 256, 40, 0.f, 0.f},
          {FLYX_DT_GGML_IQ3_XXS, 0, FLYX_DT_GGML_IQ3_XXS, 256, 40, 6.f, 8.f},
          {FLYX_DT_GGML_Q4_K, 0, FLYX_DT_GGML_IQ3_XXS, 512, 16, 0.f, 0.f},
          {FLYX_DT_GGML_IQ3_XXS, 0, FLYX_DT_GGML_Q4_K, 512, 16, 6.f, 0.f},
          {FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q4_K, 256, 40, 0.f, 0.f},
          {FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_IQ3_XXS, 512, 16, 6.f, 8.f},
      };
      for (const auto& mc : m2_cases) {
        const int N = 2 * mc.I;
        const bool sep = mc.up_dt != 0;
        const auto [gp, gs] = make_weights(mc.gu_dt, sep ? mc.I : N, K);
        const auto [up, us] = sep ? make_weights(mc.up_dt, mc.I, K) : std::pair<const uint8_t*, const uint8_t*>{nullptr, nullptr};
        const auto [dp, ds] = make_weights(mc.down_dt, mc.down_N, mc.I);
        box->dtype = mc.gu_dt;
        box->up_dtype = mc.up_dt;
        box->K = K;
        box->N = N;
        box->jobs = 1;
        box->down_dtype = mc.down_dt;
        box->down_N = mc.down_N;
        box->I = mc.I;
        box->situ_beta = mc.beta;
        box->situ_linear_beta = mc.linear_beta;
        cuda::HybridJob& hj = box->job[0];
        hj = {};
        hj.payload = reinterpret_cast<uintptr_t>(gp);
        hj.scales = reinterpret_cast<uintptr_t>(gs);
        hj.up_payload = reinterpret_cast<uintptr_t>(up);
        hj.up_scales = reinterpret_cast<uintptr_t>(us);
        hj.down_payload = reinterpret_cast<uintptr_t>(dp);
        hj.down_scales = reinterpret_cast<uintptr_t>(ds);
        hj.gain = 0.75f;
        hj.up_gain = 1.25f;
        hj.down_gain = -0.5f;
        hj.rows = R;
        for (int r = 0; r < R; ++r) hj.x_rows[r] = hj.out_rows[r] = r;
        gen = cuda::hybrid_next_gen(gen);
        const bool ok_visit = run_visit(box, gen) == gen;

        std::vector<float> gu_ref(size_t(R) * N, 0.f);
        if (sep) {
          for (int is_up : {0, 1}) {
            cuda::CpuGateUpJob ref;
            ref.dtype = is_up ? mc.up_dt : mc.gu_dt;
            ref.K = K;
            ref.payload = is_up ? up : gp;
            ref.scales = is_up ? us : gs;
            ref.gain = is_up ? hj.up_gain : hj.gain;
            ref.x = box->x();
            ref.dx = box->dx();
            ref.rows = R;
            ref.x_rows = hj.x_rows;
            ref.out_rows = hj.out_rows;
            ref.out = gu_ref.data() + (is_up ? mc.I : 0);
            ref.ld_out = N;
            cuda::cpu_gate_up(ref, 0, mc.I, CpuIsa::scalar);
          }
        } else {
          cuda::CpuGateUpJob ref;
          ref.dtype = mc.gu_dt;
          ref.K = K;
          ref.payload = gp;
          ref.scales = gs;
          ref.gain = hj.gain;
          ref.x = box->x();
          ref.dx = box->dx();
          ref.rows = R;
          ref.x_rows = hj.x_rows;
          ref.out_rows = hj.out_rows;
          ref.out = gu_ref.data();
          ref.ld_out = N;
          cuda::cpu_gate_up(ref, 0, N, CpuIsa::scalar);
        }
        std::vector<int8_t> act_q8(size_t(R) * mc.I);
        std::vector<float> act_dx(size_t(R) * (mc.I / 32));
        for (int r = 0; r < R; ++r)
          cuda::cpu_situ_exact_stage_q8(gu_ref.data() + size_t(r) * N, mc.I, mc.beta, mc.linear_beta,
                                        act_q8.data() + size_t(r) * mc.I, act_dx.data() + size_t(r) * (mc.I / 32));
        std::vector<float> want(size_t(R) * mc.down_N, 0.f);
        cuda::CpuGateUpJob dref;
        dref.dtype = mc.down_dt;
        dref.K = mc.I;
        dref.payload = dp;
        dref.scales = ds;
        dref.gain = hj.down_gain;
        dref.x = act_q8.data();
        dref.dx = act_dx.data();
        dref.rows = R;
        dref.x_rows = hj.out_rows;
        dref.out_rows = hj.out_rows;
        dref.out = want.data();
        dref.ld_out = mc.down_N;
        cuda::cpu_gate_up(dref, 0, mc.down_N, CpuIsa::scalar);
        bool match = ok_visit;
        for (int r = 0; r < R; ++r)
          for (int c = 0; c < mc.down_N; ++c)
            match = match && std::memcmp(&box->out()[size_t(r) * box->ld_out + c], &want[size_t(r) * mc.down_N + c], 4) == 0;
        test::check(match, "HybridPool mode 2 Q4_K/IQ3_XXS whole-expert matches scalar reference bit-for-bit");
      }

      // Mode 2 refusal: Q4_K and IQ3_XXS down require I % 256 == 0.
      for (int bad_down : {FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS}) {
        for (int bad_I : {32, 128}) {
          const int N = 2 * bad_I;
          const auto [gp, gs] = make_weights(FLYX_DT_GGML_Q4_K, N, K);
          const auto [dp, ds] = make_weights(bad_down, 16, 256);
          box->dtype = FLYX_DT_GGML_Q4_K;
          box->up_dtype = 0;
          box->K = K;
          box->N = N;
          box->jobs = 1;
          box->down_dtype = bad_down;
          box->down_N = 16;
          box->I = bad_I;
          box->situ_beta = 0.f;
          box->situ_linear_beta = 0.f;
          cuda::HybridJob& hj = box->job[0];
          hj = {};
          hj.payload = reinterpret_cast<uintptr_t>(gp);
          hj.scales = reinterpret_cast<uintptr_t>(gs);
          hj.down_payload = reinterpret_cast<uintptr_t>(dp);
          hj.down_scales = reinterpret_cast<uintptr_t>(ds);
          hj.gain = 1.f;
          hj.down_gain = 1.f;
          hj.rows = 1;
          hj.x_rows[0] = hj.out_rows[0] = 0;
          gen = cuda::hybrid_next_gen(gen);
          const uint32_t ticket = run_visit(box, gen);
          test::check(ticket == (gen | cuda::kHybridRefused),
                      "HybridPool mode 2 refuses Q4_K/IQ3_XXS down when I % 256 != 0");
        }
      }
      pool.remove(box);

      // Whole-expert scratch estimate, pre-sizing, and allocation-failure handling.
      {
        const size_t est_1024 = cuda::hybrid_whole_scratch_bytes(1024);
        const size_t expect_1024 =
            size_t(2) * size_t(cuda::kHybridMaxPairs) * (2 * 1024 * sizeof(float) + 1024 + (1024 / 32) * sizeof(float));
        test::check(cuda::hybrid_whole_scratch_bytes(0) == 0 && cuda::hybrid_whole_scratch_bytes(-32) == 0 &&
                        est_1024 == expect_1024,
                    "hybrid_whole_scratch_bytes matches both Visit slots' scratch buffers");
      }
      {
        // Unreserved pool: simulated std::bad_alloc during start() refuses the visit cleanly (no std::terminate).
        cuda::HybridPool fresh(2, CpuIsa::scalar);
        constexpr size_t kPage = 4096;
        const auto [gp, gs] = make_weights(FLYX_DT_GGML_Q4_K, 512, K);
        const auto [dp, ds] = make_weights(FLYX_DT_GGML_Q4_K, 16, 256);
        auto reg_fresh = [&](const uint8_t* ptr, size_t bytes) {
          const size_t pages = (bytes + kPage - 1) / kPage;
          fresh.add_plane(ptr, pages, kPage);
          for (size_t p = 0; p < pages; ++p) fresh.set_readable(ptr, p, true);
        };
        reg_fresh(gp, size_t(512) * size_t(K / 256) * 144);
        reg_fresh(gs, size_t(512) * size_t(K / 256) * 4);
        reg_fresh(dp, size_t(16) * size_t(256 / 256) * 144);
        reg_fresh(ds, size_t(16) * size_t(256 / 256) * 4);
        fresh.add(box);
        box->dtype = FLYX_DT_GGML_Q4_K;
        box->up_dtype = 0;
        box->K = K;
        box->N = 512;
        box->jobs = 1;
        box->down_dtype = FLYX_DT_GGML_Q4_K;
        box->down_N = 16;
        box->I = 256;
        box->situ_beta = 0.f;
        box->situ_linear_beta = 0.f;
        cuda::HybridJob& hj = box->job[0];
        hj = {};
        hj.payload = reinterpret_cast<uintptr_t>(gp);
        hj.scales = reinterpret_cast<uintptr_t>(gs);
        hj.down_payload = reinterpret_cast<uintptr_t>(dp);
        hj.down_scales = reinterpret_cast<uintptr_t>(ds);
        hj.gain = 1.f;
        hj.down_gain = 1.f;
        hj.rows = 1;
        hj.x_rows[0] = hj.out_rows[0] = 0;

        cuda::HybridPool::fail_scratch_for_test.store(true, std::memory_order_relaxed);
        test::check(!fresh.reserve_whole(256), "reserve_whole returns false cleanly on allocation failure");
        test::check(!fresh.reserve_whole(0) && !fresh.reserve_whole(100),
                    "reserve_whole rejects non-positive or unaligned intermediate widths");
        gen = cuda::hybrid_next_gen(gen);
        fresh.wake();
        box->doorbell = gen;
        while ((box->ticket & ~cuda::kHybridRefused) != gen) std::this_thread::yield();
        test::check(box->ticket == (gen | cuda::kHybridRefused),
                    "unreserved HybridPool refuses whole-expert visit cleanly on allocation failure");

        // Once reserve_whole(256) succeeds before dispatch, subsequent visits need no allocation and succeed even
        // when fail_scratch_for_test is re-armed.
        cuda::HybridPool::fail_scratch_for_test.store(false, std::memory_order_relaxed);
        test::check(fresh.reserve_whole(256), "reserve_whole pre-sizes both Visit slots before dispatch");
        cuda::HybridPool::fail_scratch_for_test.store(true, std::memory_order_relaxed);
        bool both_slots_ok = true;
        for (int s = 0; s < 3; ++s) {
          gen = cuda::hybrid_next_gen(gen);
          fresh.wake();
          box->doorbell = gen;
          while ((box->ticket & ~cuda::kHybridRefused) != gen) std::this_thread::yield();
          both_slots_ok = both_slots_ok && box->ticket == gen;
        }
        cuda::HybridPool::fail_scratch_for_test.store(false, std::memory_order_relaxed);
        test::check(both_slots_ok, "pre-sized HybridPool dispatches both Visit slots with zero worker allocations");
        fresh.remove(box);
      }
    }
  }
  return test::finish("cold_dot");
}
