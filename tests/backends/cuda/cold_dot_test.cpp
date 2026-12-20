// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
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
#include "backends/cuda/runtime/offload/cold_work_executor.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include <atomic>
#include <fstream>
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/expert_order.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "core/interfaces/atomic_file.h"
#include "core/os/os.h"
#include "ops/activation/ref.h"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"

int main() {
  using namespace flyx;
  // The expert path rates v7 cache file (expert_path.h): its text round-trips, another key, older version,
  // trailing junk, or broken checksum is not read.
  {
    using cuda::PathRates;
    PathRates r;
    r.link = 27.25, r.link_mapped = 26.5, r.cpu_threads = 7, r.hybrid_threads = 6;
    r.cpu_ggml = 58.5, r.cpu_gpu = 0.0, r.exact_vec = 41.125, r.exact_q8 = 47.5;
    r.exact_vec_gflops = 312.5, r.exact_q8_gflops = 640.25;
    const uint64_t key = cuda::expert_path_key("RTX 5070 Ti|0000:01:00|58000|9800X3D|7|6");
    const std::string text = cuda::encode_path_rates(key, r);
    PathRates back, untouched;
    std::string broken = text;
    broken[broken.find("58.5")] = '9';
    test::check(cuda::decode_path_rates(text, key, &back) && back.link == r.link &&
                    back.link_mapped == r.link_mapped && back.cpu_threads == 7 && back.hybrid_threads == 6 &&
                    back.cpu_ggml == r.cpu_ggml && back.cpu_gpu == r.cpu_gpu && back.exact_vec == r.exact_vec &&
                    back.exact_q8 == r.exact_q8 && back.exact_vec_gflops == r.exact_vec_gflops &&
                    back.exact_q8_gflops == r.exact_q8_gflops &&
                    !cuda::decode_path_rates(text, key + 1, &untouched) &&
                    !cuda::decode_path_rates(broken, key, &untouched) && untouched.link == 0 &&
                    cuda::expert_path_file("f", key) != cuda::expert_path_file("f", key + 1) &&
                    cuda::expert_path_folder("0").empty(),
                "expert path rates: the v7 file round-trips; another key or a broken checksum is not read");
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
                  "M7: machine ID hash stays pinned to v3 seed (decoupled from v7 rates key) and maps empty to 0");
    }
    // L1: v7 decoder rejects trailing junk, extra fields, invalid versions/threads, old v6/v5/v4 files, and
    // implausible extreme rates (even with a matching checksum), without mutating *out; encoder rejects invalid/out-of-
    // range inputs.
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
      auto make_body = [&](const char* ver, const char* rates, const char* choices, const char* flops) {
        return std::string("flyx expert path rates ") + ver + "\nkey " + key_hex + "\nrates " + rates + "\nchoices " +
               choices + "\nflops " + flops + "\n";
      };
      const std::string valid_body =
          make_body("7", "27.25 26.5 7 6", "58.5 0.0 41.125 47.5", "312.5 640.25");
      PathRates sentinel;
      sentinel.link = 123.5;
      auto rejected = [&](const std::string& bad) {
        PathRates dst = sentinel;
        return !cuda::decode_path_rates(bad, key, &dst) && dst.link == sentinel.link;
      };
      test::check(rejected(text + "trailing\n") &&
                      rejected(text.substr(0, text.size() - 1) + " junk\n") &&
                      rejected(with_sum(valid_body + "extra 1\n")) &&
                      rejected(with_sum(make_body("7", "27.25 26.5 7 6", "58.5 0.0 41.125 47.5", "312.5 640.25 99.0"))),
                  "L1: v7 decoder rejects trailing data after checksum or inside body without mutating *out");
      test::check(rejected(with_sum(make_body("6", "27.25 26.5 7 6", "58.5 0.0 41.125 47.5", "312.5 640.25"))) &&
                      rejected(with_sum(make_body("5", "27.25 26.5 7 6", "58.5 0.0 41.125 47.5", "312.5 640.25"))) &&
                      rejected(with_sum(make_body("7", "1e300 26.5 7 6", "58.5 0.0 41.125 47.5", "312.5 640.25"))) &&
                      rejected(with_sum(make_body("7", "1e9 26.5 7 6", "58.5 0.0 41.125 47.5", "312.5 640.25"))) &&
                      rejected(with_sum(make_body("7", "-1.0 26.5 7 6", "58.5 0.0 41.125 47.5", "312.5 640.25"))) &&
                      rejected(with_sum(make_body("7", "27.25 26.5 0 6", "58.5 0.0 41.125 47.5", "312.5 640.25"))) &&
                      rejected(with_sum(make_body("7", "27.25 26.5 7 99999", "58.5 0.0 41.125 47.5", "312.5 640.25"))) &&
                      rejected(with_sum(make_body("70", "27.25 26.5 7 6", "58.5 0.0 41.125 47.5", "312.5 640.25"))) &&
                      rejected(with_sum(make_body("7junk", "27.25 26.5 7 6", "58.5 0.0 41.125 47.5", "312.5 640.25"))),
                  "L1: v7 decoder rejects old versions, implausible rates, invalid thread counts, and bad versions");
      PathRates bad_enc = r;
      bad_enc.link = 1e9;
      PathRates bad_thr = r;
      bad_thr.cpu_threads = 0;
      test::check(cuda::encode_path_rates(key, bad_enc).empty() && cuda::encode_path_rates(key, bad_thr).empty(),
                  "L1: encoder refuses out-of-range inputs");
    }

    // Fast-path hybrid eligibility (Gate 4): all 9 hybrid block types (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q4_K,
    // Q8_0, FLYX_DT_NVFP4, FLYX_DT_GGML_NVFP4) with exact split-plane layout alignment.
    {
      for (int dt : {FLYX_DT_GGML_IQ1_S, FLYX_DT_GGML_IQ2_XXS, FLYX_DT_GGML_IQ2_XS, FLYX_DT_GGML_IQ2_S,
                     FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q8_0, FLYX_DT_NVFP4,
                     FLYX_DT_GGML_NVFP4})
        test::check(cuda::cold_split_dot_type(dt), "cold_split_dot_type accepts dtype " + std::to_string(dt));
      test::check(cuda::cold_split_block_align(FLYX_DT_GGML_Q8_0) == 32 &&
                      cuda::cold_split_block_align(FLYX_DT_GGML_NVFP4) == 64 &&
                      cuda::cold_split_block_align(FLYX_DT_NVFP4) == 64 &&
                      cuda::cold_split_block_align(FLYX_DT_GGML_Q4_K) == 256 &&
                      cuda::cold_split_block_align(FLYX_DT_GGML_IQ3_XXS) == 256 &&
                      cuda::cold_hybrid_down_type(FLYX_DT_GGML_NVFP4) &&
                      cuda::cold_hybrid_down_type(FLYX_DT_GGML_Q8_0) &&
                      cuda::cold_hybrid_down_type(FLYX_DT_GGML_Q4_K) &&
                      cuda::cold_hybrid_down_type(FLYX_DT_GGML_IQ3_XXS) &&
                      !cuda::cold_hybrid_down_type(FLYX_DT_GGML_IQ1_S) &&
                      cuda::cold_row_payload_bytes(FLYX_DT_GGML_Q8_0, 256) == 256 &&
                      cuda::cold_row_scale_bytes(FLYX_DT_GGML_Q8_0, 256) == 16 &&
                      cuda::cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, 256) == 144 &&
                      cuda::cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, 256) == 4 &&
                      cuda::cold_row_payload_bytes(FLYX_DT_GGML_IQ3_XXS, 256) == 96 &&
                      cuda::cold_row_scale_bytes(FLYX_DT_GGML_IQ3_XXS, 256) == 2 &&
                      !cuda::cold_split_f32_input(FLYX_DT_GGML_Q8_0) &&
                      cuda::cold_split_dot_type(FLYX_DT_GGML_NVFP4) &&
                      cuda::cold_row_payload_bytes(FLYX_DT_GGML_NVFP4, 256) == 128 &&
                      cuda::cold_row_scale_bytes(FLYX_DT_GGML_NVFP4, 256) == 16 &&
                      !cuda::cold_split_dot_type(FLYX_DT_GGML_Q6_K) &&
                      !cuda::cold_split_dot_type(FLYX_DT_GGML_MXFP4) &&
                      !cuda::cold_split_dot_type(FLYX_DT_BF16) && cuda::cold_split_f32_input(FLYX_DT_NVFP4) &&
                      cuda::kColdSplitMaxK == 32768,
                  "fast path: all 9 hybrid block types, split-plane bytes, non-hybrid refused, 32K bound");
    }

    // The NVFP4 decode's auto (nvfp4_decode_for; options given as their values, -1 left to auto): the q8exact
    // bundle (q8 rounds, exact SiTU) on an NVFP4 expert file, the tensor cores and fast SiTU elsewhere; a given option
    // keeps its value and the others follow the bundle only where it holds (the exact SiTU under q8 rounds).
    auto decode = [](bool file, int rounds, int exact) {
      const cuda::Nvfp4Decode c = cuda::nvfp4_decode_for(file, rounds, exact);
      return std::tuple{c.rounds, c.exact_situ};
    };
    test::check(decode(true, -1, -1) == std::tuple{2, true} &&
                    decode(false, -1, -1) == std::tuple{0, false} &&
                    decode(false, 2, -1) == std::tuple{2, false},
                "NVFP4 decode: q8exact on an NVFP4 expert file only; given q8 rounds elsewhere keep the fast SiTU");
    test::check(decode(true, 0, -1) == std::tuple{0, false} &&
                    decode(true, 1, -1) == std::tuple{1, false} &&
                    decode(true, -1, 0) == std::tuple{2, false} &&
                    decode(true, 0, 1) == std::tuple{0, true},
                "NVFP4 decode: a given option keeps its value, the others follow the bundle only where it holds");
    const int base_cores = cuda::cpu_static_threads(0);
    test::check(base_cores >= 1 && base_cores <= 64 &&
                    cuda::cpu_static_threads(500) == 1 &&
                    cuda::cpu_static_threads(4000) == std::min(base_cores, 4),
                "cpu_static_threads: bounded by static quota and independent of live CoreLedger leases");
    // The hybrid's default workers: every usable core but the lead's, up to the pool's own 64 (a 16-core desktop's 15
    // as before; a 64-core server's 63, not 16), at least one.
    test::check(cuda::HybridPool::default_threads(1) == 1 && cuda::HybridPool::default_threads(2) == 1 &&
                    cuda::HybridPool::default_threads(8) == 7 && cuda::HybridPool::default_threads(16) == 15,
                "HybridPool::default_threads: the cores but one on small and desktop hosts");
    test::check(cuda::HybridPool::default_threads(17) == 16 && cuda::HybridPool::default_threads(64) == 63 &&
                    cuda::HybridPool::default_threads(128) == cuda::HybridPool::kMaxThreads &&
                    cuda::HybridPool::kMaxThreads == 64,
                "HybridPool::default_threads: past 16 cores up to the pool's 64 (no 16-thread cap)");
    test::check(cuda::HybridPool::default_threads(cuda::cpu_static_threads(0)) >= 1 &&
                    cuda::HybridPool::default_threads(cuda::cpu_static_threads(0)) <= cuda::HybridPool::kMaxThreads,
                "HybridPool::default_threads of this host within 1..64");
    // The host copy workers: one for every four logical processors, as before up to 16 of them (2 on 4 to 11, 4 on
    // 16), then on to 16 workers (a 64-core, 128-thread server: 16, not 4); one on a single processor.
    test::check(cuda::host_copy_threads(0) == 1 && cuda::host_copy_threads(1) == 1 &&
                    cuda::host_copy_threads(2) == 2 && cuda::host_copy_threads(4) == 2 &&
                    cuda::host_copy_threads(8) == 2 && cuda::host_copy_threads(12) == 3 &&
                    cuda::host_copy_threads(16) == 4,
                "host_copy_threads: a desktop's 2 to 4 as before, one where the process has one processor");
    test::check(cuda::host_copy_threads(32) == 8 && cuda::host_copy_threads(64) == 16 &&
                    cuda::host_copy_threads(128) == 16 && cuda::host_copy_threads(512) == 16,
                "host_copy_threads: past 16 processors on to 16 workers");
    const int cpus = cuda::process_cpus();
    test::check(cpus >= 1 && cpus >= cuda::cpu_static_threads(0),
                "process_cpus: this process's logical processors, at least its cores");
    const size_t l3 = cuda::last_level_cache_bytes();
    test::check(l3 == 0 || (l3 >= (size_t(1) << 20) && l3 <= (size_t(1) << 40)),
                "last_level_cache_bytes: none reported, or between 1 MiB and 1 TiB");
    std::printf("  this host: %d processors, %d cores, L3 %zu MiB\n", cpus, cuda::cpu_static_threads(0), l3 >> 20);
    // The unified cold-path interface (cold_work_executor.h): one entry point decides a layer visit's mechanics from its
    // per-layer policy, never one global scalar; unset layers keep the placement-driven dispatch; attention dispatches
    // nothing (no kernels yet) while the mailbox stays kind-agnostic.
    {
      using cuda::ColdWorkExecutor;
      using cuda::ColdExpertPath;
      using cuda::ColdLayerSplit;
      using cuda::ColdWorkItem;
      using cuda::CpuWorkKind;
      ColdWorkExecutor exec;
      const int layer_a = 0, layer_b = 0;
      const void* a = &layer_a;
      const void* b = &layer_b;
      ColdWorkItem visit{CpuWorkKind::cold_expert, a, 4};
      auto plan = exec.plan_work(visit);
      test::check(plan.read_mapped_pages && plan.run_cpu_path && plan.hand_to_hybrid,
                  "cold executor: a layer without a policy keeps every mechanic the placement allows");
      exec.set_layer_policy(a, {ColdExpertPath::gpu_reads_ram, 0});
      exec.set_layer_policy(b, {ColdExpertPath::cpu, 255});
      const auto pa = exec.plan_work(visit);
      const auto pb = exec.plan_work({CpuWorkKind::cold_expert, b, 1});
      test::check(pa.read_mapped_pages && !pa.run_cpu_path && !pa.hand_to_hybrid &&
                      pb.run_cpu_path && !pb.read_mapped_pages && !pb.hand_to_hybrid,
                  "cold executor: per-layer policies decide independently (gpu_reads_ram vs cpu)");
      exec.set_layer_policy(a, {ColdExpertPath::gpu_and_cpu, 128});
      const auto ph = exec.plan_work(visit);
      test::check(ph.read_mapped_pages && !ph.run_cpu_path && ph.hand_to_hybrid &&
                      exec.layer_policy(a).cpu_share_of_255 == 128 &&
                      exec.layer_policy(b).cpu_share_of_255 == 255,
                  "cold executor: gpu_and_cpu hands part of the visit to the mailbox; shares stay per layer");
      test::check(!ColdWorkExecutor::supports_cpu_work(CpuWorkKind::attention) &&
                      ColdWorkExecutor::supports_cpu_work(CpuWorkKind::cold_expert),
                  "cold executor: only cold experts dispatch today; attention plugs into the same mailbox later");
      const auto attn = exec.plan_work({CpuWorkKind::attention, b, 4});
      test::check(!attn.supported && attn.refusal != nullptr &&
                      !attn.read_mapped_pages && !attn.run_cpu_path && !attn.hand_to_hybrid,
                  "cold executor: attention dispatches nothing and refuses explicitly (no kernels yet)");
      exec.clear();
      test::check(exec.plan_work(visit).hand_to_hybrid,
                  "cold executor: cleared policies fall back to the placement-driven dispatch");

      // Bound mechanics, mapped_prefill routing, and explicit rejection of unsupported mechanics.
      using cuda::ColdLayerMechanics;
      ColdWorkExecutor mech_exec;
      int mapped_layer = 0, cpu_layer = 0, no_pool_layer = 0;
      mech_exec.bind_layer_mechanics(&mapped_layer, ColdLayerMechanics{true, false, true, 4});
      mech_exec.set_layer_policy(&mapped_layer, {ColdExpertPath::gpu_and_cpu, 128});
      const auto mp_small = mech_exec.plan_work(ColdWorkItem{CpuWorkKind::cold_expert, &mapped_layer, 2, true});
      const auto mp_stage = mech_exec.plan_work(ColdWorkItem{CpuWorkKind::cold_expert, &mapped_layer, 4, true});
      const auto mp_decode = mech_exec.plan_work(ColdWorkItem{CpuWorkKind::cold_expert, &mapped_layer, 4, false});
      test::check(mp_small.supported && mp_small.read_mapped_pages && !mp_small.stage_mapped_prefill &&
                      !mp_small.hand_to_hybrid && mp_stage.supported && mp_stage.read_mapped_pages &&
                      mp_stage.stage_mapped_prefill && !mp_stage.hand_to_hybrid && mp_decode.supported &&
                      mp_decode.read_mapped_pages && !mp_decode.stage_mapped_prefill && mp_decode.hand_to_hybrid,
                  "cold executor: routes mapped_prefill by stage_min_rows and keeps prefill free of hybrid handoff");

      // Unsupported: ColdExpertPath::cpu on mapped-only layer (even for mapped_prefill) must refuse explicitly.
      mech_exec.set_layer_policy(&mapped_layer, {ColdExpertPath::cpu, 255});
      const auto bad_cpu = mech_exec.plan_work(ColdWorkItem{CpuWorkKind::cold_expert, &mapped_layer, 4, true});
      test::check(!bad_cpu.supported && bad_cpu.refusal != nullptr,
                  "cold executor: rejects cpu policy on mapped-only layer without silent fallback");

      // Unsupported: gpu_reads_ram on cpu-only cold layer must refuse explicitly.
      mech_exec.bind_layer_mechanics(&cpu_layer, ColdLayerMechanics{false, true, false, INT_MAX});
      mech_exec.set_layer_policy(&cpu_layer, {ColdExpertPath::gpu_reads_ram, 0});
      const auto bad_map = mech_exec.plan_work(ColdWorkItem{CpuWorkKind::cold_expert, &cpu_layer, 4, true});
      test::check(!bad_map.supported && bad_map.refusal != nullptr,
                  "cold executor: rejects mapped policy on cpu-only cold layer without silent fallback");

      // Unsupported: gpu_and_cpu without hybrid pool support must refuse explicitly.
      mech_exec.bind_layer_mechanics(&no_pool_layer, ColdLayerMechanics{true, false, false, 4});
      mech_exec.set_layer_policy(&no_pool_layer, {ColdExpertPath::gpu_and_cpu, 128});
      const auto bad_pool = mech_exec.plan_work(ColdWorkItem{CpuWorkKind::cold_expert, &no_pool_layer, 2, false});
      test::check(!bad_pool.supported && bad_pool.refusal != nullptr,
                  "cold executor: rejects gpu_and_cpu on layer without hybrid pool support");

      // Flat sorted lookup across 64 out-of-order layers (mechanics-only, policy-only, both, overwrites, missing).
      ColdWorkExecutor flat_exec;
      int layers[64]{};
      for (int step = 0; step < 64; ++step) {
        const int idx = (step * 29 + 7) & 63;
        if (idx % 3 == 0) {
          flat_exec.bind_layer_mechanics(&layers[idx], ColdLayerMechanics{true, false, true, 4});
        } else if (idx % 3 == 1) {
          flat_exec.set_layer_policy(&layers[idx], {ColdExpertPath::gpu_and_cpu, uint8_t(idx + 1)});
        } else {
          flat_exec.set_layer_policy(&layers[idx], {ColdExpertPath::gpu_reads_ram, 0});
          flat_exec.bind_layer_mechanics(&layers[idx], ColdLayerMechanics{true, false, true, 8});
          flat_exec.set_layer_policy(&layers[idx], {ColdExpertPath::gpu_and_cpu, uint8_t(100 + idx)});
        }
      }
      bool flat_ok = true;
      for (int idx = 0; idx < 64; ++idx) {
        const auto p = flat_exec.plan_work(ColdWorkItem{CpuWorkKind::cold_expert, &layers[idx], 4, false});
        if (idx % 3 == 0) {
          flat_ok = flat_ok && p.supported && p.hand_to_hybrid && p.cpu_share_of_255 == 255 &&
                    flat_exec.layer_mechanics(&layers[idx]).mapped_prefill_min_rows == 4;
        } else if (idx % 3 == 1) {
          flat_ok = flat_ok && p.supported && p.hand_to_hybrid && p.cpu_share_of_255 == uint8_t(idx + 1) &&
                    !flat_exec.layer_mechanics(&layers[idx]).has_mapped_pages;
        } else {
          flat_ok = flat_ok && p.supported && p.hand_to_hybrid && p.cpu_share_of_255 == uint8_t(100 + idx) &&
                    flat_exec.layer_mechanics(&layers[idx]).mapped_prefill_min_rows == 8;
        }
      }
      int missing = 0;
      const auto p_miss = flat_exec.plan_work(ColdWorkItem{CpuWorkKind::cold_expert, &missing, 1, false});
      flat_ok = flat_ok && p_miss.supported && p_miss.read_mapped_pages && p_miss.hand_to_hybrid;
      test::check(flat_ok, "cold executor: flat sorted lookup preserves exact per-layer mechanics and policies");
    }
  }
  {
    // Shared atomic file writer and bounded reader: creates missing non-ASCII parent directories (wide-path safe on
    // Windows), stages via a unique sibling file (never touching a pre-existing .part), cleans up temp files on
    // failure, handles concurrent writers cleanly, retries transient Windows sharing violations, and bounds reads.
    // The directory is this process's own: the block starts by deleting it, so a second cold_dot_test running at the
    // same time (another build's suite, another worktree's) would delete it under the first one's writers.
    namespace fs = std::filesystem;
    const auto pid = std::to_string(os::process_id());
    const fs::path uni_root =
        fs::temp_directory_path() / (std::u8string(u8"flyx_atomic_测试_日本語_") + std::u8string(pid.begin(), pid.end()));
    const fs::path target = uni_root / std::u8string(u8"子目录") / std::u8string(u8"learned-0123456789abcdef.txt");
    std::error_code ec;
    fs::remove_all(uni_root, ec);
    const std::string payload_a = "flyx-atomic-test 1\nrows 412.5\noctave 12 0.6\noctave 19 0.125\n";
    const std::string payload_b = "flyx-atomic-test 1\nrows 1024\noctave 13 0.25\n";
    test::check(interfaces::write_file_atomic(target, payload_a),
                "write_file_atomic creates missing nested non-ASCII directories and writes file");
    {
      const auto got = interfaces::read_small_file(target, 4096);
      test::check(got && *got == payload_a,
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
    // Migrated from cpu_gate_up_test.cpp (the subnormal q8 truncation regression): the shared clamped Q8 staging
    // rule (round to nearest, clamp to [-127, 127], int-p sums equal stored-byte sums). Without the clamp, the GPU's
    // staged int p == 128 while stored int8_t(128) == -128 makes its sums differ by 256*dg a group. The CPU path's
    // quantizers (prepare_cold_q8, round_cold_q8) must clamp the same way at every instruction set.
    {
      constexpr int K = 512, R = 4, units = K / 32;
      // Witness that subnormal 128 * 2^-149 reaches 128.f before clamping.
      const float sub = std::ldexp(128.f, -149);
      const float sub_dg = std::fabs(sub) / 127.f;
      test::check(sub_dg > 0.f && std::nearbyintf(sub / sub_dg) == 128.f, "subnormal staging witness");
      std::vector<float> xf(size_t(R) * K, 0.f);
      xf[0] = sub;
      xf[32] = -sub;
      for (int i = 64; i < 96; ++i) xf[size_t(i)] = sub;
      for (int i = 96; i < 128; ++i) xf[size_t(i)] = -sub;
      for (int i = 128; i < 160; ++i) xf[size_t(i)] = std::ldexp(float((i - 127) * ((i & 1) ? -1 : 1)), -149);
      for (int i = 160; i < K; ++i) xf[size_t(i)] = float(int(i * 2654435761u % 2001) - 1000) / 512.f;
      for (int i = 0; i < K; ++i)
        xf[size_t(K) + i] = (i < 32) ? ((i & 1) ? -0.f : 0.f) : std::ldexp((i & 1) ? -1.f : 1.f, -149);
      for (int i = 2 * K; i < R * K; ++i) xf[size_t(i)] = float(int(i * 2654435761u % 2001) - 1000) / 512.f;
      bool clamped = true;
      for (int bits : {0, 256, 512}) {
        const auto isa = cuda::cpu_isa_limit(bits);
        std::vector<cuda::ColdQ8> q(size_t(R) * units);
        cuda::prepare_cold_q8(xf.data(), q.data(), R * K, isa);
        // Row 0's subnormal edges clamp to +/-127 (never the wrapped -128).
        clamped = clamped && q[0].q[0] == 127 && q[1].q[0] == -127;
        for (int g = 2; g < 4; ++g)
          for (int i = 0; i < 32; ++i) clamped = clamped && (q[g].q[i] == 127 || q[g].q[i] == -127);
        // Every group's stored bytes sum to the clamped int-p sums (no wraparound between int and int8).
        for (int r = 0; r < R; ++r)
          for (int u = 0; u < units; ++u) {
            const cuda::ColdQ8& group = q[size_t(r) * units + u];
            float m = 0.f;
            for (int i = 0; i < 32; ++i) {
              const float v = xf[size_t(r) * K + 32 * u + i];
              if (std::isfinite(v)) m = std::fmax(m, std::fabs(v));
            }
            const float dg = m / 127.f;
            int s0 = 0, s1 = 0;
            for (int i = 0; i < 32; ++i) {
              int p = 0;
              const float v = xf[size_t(r) * K + 32 * u + i];
              if (dg > 0.f && dg <= 3.402823466e38f && std::isfinite(v)) {
                const int qq = int(std::nearbyintf(v / dg));
                p = qq < -127 ? -127 : (qq > 127 ? 127 : qq);
              }
              const int8_t b = int8_t(p);
              if (group.q[i] != b) clamped = false;
              if (i < 16)
                s0 += int(b);
              else
                s1 += int(b);
            }
            int t0 = 0, t1 = 0;
            for (int i = 0; i < 32; ++i)
              if (i < 16)
                t0 += int(group.q[i]);
              else
                t1 += int(group.q[i]);
            clamped = clamped && s0 == t0 && s1 == t1 && group.d == dg;
          }
      }
      test::check(clamped, "clamped Q8 staging: subnormal edges clamp to +/-127, int sums match stored bytes, all ISAs");
    }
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
                    FLYX_DT_GGML_IQ4_NL, FLYX_DT_GGML_IQ4_XS, FLYX_DT_GGML_Q2_K, FLYX_DT_GGML_Q4_0, FLYX_DT_GGML_Q5_0, FLYX_DT_GGML_Q3_K,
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

    // The hybrid workers' fast split-plane integer SIMD (cold_split_q8_dot / cold_split_q8_project for Q8_0 and
    // mapped GGML_NVFP4) AND float/IQ split-plane kernels (cold_split_f32_dot / cold_split_project across all 9
    // hybrid block types), matching float64 within accumulation tolerance and identical across SIMD widths.
    for (int dtype : {FLYX_DT_GGML_IQ1_S, FLYX_DT_GGML_IQ2_XXS, FLYX_DT_GGML_IQ2_XS, FLYX_DT_GGML_IQ2_S,
                      FLYX_DT_GGML_IQ3_XXS, FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q8_0, FLYX_DT_NVFP4,
                      FLYX_DT_GGML_NVFP4}) {
      std::mt19937_64 split_rng(0x5A170000ULL + uint64_t(dtype));
      const int align = cuda::cold_split_block_align(dtype);
      const bool is_nvfp4 = dtype == FLYX_DT_NVFP4 || dtype == FLYX_DT_GGML_NVFP4;
      const bool is_q8_split = dtype == FLYX_DT_GGML_Q8_0 || dtype == FLYX_DT_GGML_NVFP4;
      const std::vector<int> col_list = align == 32    ? std::vector<int>{32, 96, 256, 1152}
                                        : align == 64  ? std::vector<int>{64, 192, 256, 1152}
                                                       : std::vector<int>{256, 512, 1024};
      for (int cols : col_list) {
        const int per = is_nvfp4 ? 64 : flyx_block_values(dtype);
        const int bytes = is_nvfp4 ? 36 : flyx_block_bytes(dtype);
        const int blocks = cols / per;
        constexpr int kRows = 11, kInputs = 10;
        std::vector<uint8_t> data(size_t(kRows) * blocks * bytes);
        for (auto& b : data) b = uint8_t(split_rng());
        for (size_t i = 0; i < data.size(); i += size_t(bytes)) {
          if (is_nvfp4) {
            for (int g = 0; g < 4; ++g)
              data[i + size_t(g)] = uint8_t(split_rng() % 11 == 0 ? (split_rng() % 8)
                                            : split_rng() % 3   ? 40 + split_rng() % 40
                                                                : split_rng() % 0x7F);
          } else if (dtype == FLYX_DT_GGML_Q8_0) {
            data[i] = uint8_t(split_rng());
            data[i + 1] = uint8_t(36 | ((i / size_t(bytes)) % 2) << 7);
            if ((i / size_t(bytes)) % 7 == 3) data[i + 2] = 0x80;  // -128
          } else {
            data[i] = uint8_t(split_rng());
            data[i + 1] = uint8_t(0x30 + (split_rng() % 16));
            if (dtype == FLYX_DT_GGML_Q4_K) {
              data[i + 2] = uint8_t(split_rng());
              data[i + 3] = uint8_t(0x30 + (split_rng() % 16));
            }
          }
        }
        const size_t p_row = cuda::cold_row_payload_bytes(dtype, cols);
        const size_t s_row = cuda::cold_row_scale_bytes(dtype, cols);
        std::vector<uint8_t> payload(size_t(kRows) * p_row), scales(size_t(kRows) * s_row);
        if (is_nvfp4) {
          for (size_t k = 0; k < size_t(kRows) * size_t(blocks); ++k) {
            const uint8_t* in_blk = data.data() + k * 36;
            const uint8_t* qs = in_blk + 4;
            for (int g = 0; g < 4; ++g) {
              scales[4 * k + size_t(g)] = in_blk[g] == 0x7F ? 0 : uint8_t(in_blk[g] & 0x7F);
              auto code = [&](int l) { return l < 8 ? qs[8 * g + l] & 15 : qs[8 * g + l - 8] >> 4; };
              for (int i = 0; i < 8; ++i)
                payload[32 * k + 8 * size_t(g) + size_t(i)] = uint8_t(code(2 * i) | (code(2 * i + 1) << 4));
            }
          }
        } else {
          for (int w = 0; w < kRows; ++w) {
            for (int b = 0; b < blocks; ++b) {
              const uint8_t* blk = data.data() + (size_t(w) * size_t(blocks) + size_t(b)) * size_t(bytes);
              if (dtype == FLYX_DT_GGML_Q4_K) {
                std::memcpy(payload.data() + size_t(w) * p_row + size_t(b) * 144, blk, 144);
                std::memcpy(scales.data() + size_t(w) * s_row + size_t(b) * 4, blk, 4);
              } else {
                const size_t p_blk = size_t(bytes) - 2;
                std::memcpy(payload.data() + size_t(w) * p_row + size_t(b) * p_blk, blk + 2, p_blk);
                std::memcpy(scales.data() + size_t(w) * s_row + size_t(b) * 2, blk, 2);
              }
            }
          }
        }
        std::vector<float> x(size_t(kInputs) * cols);
        for (size_t i = 0; i < x.size(); ++i)
          x[i] =
              float(int(split_rng() % 4097) - 2048) / 2048.f * (i % 97 == 0 ? 1e-3f : i % 89 == 0 ? 40.f : 1.f);
        const int units = cols / 32;
        std::vector<cuda::ColdQ8> xq(size_t(kInputs) * units);
        for (int r = 0; r < kInputs; ++r)
          cuda::quantize_ggml_q8_0(x.data() + size_t(r) * cols, xq.data() + size_t(r) * units, cols, CpuIsa::scalar);

        std::vector<uint8_t> tmp(cuda::cold_split_scratch_bytes(cols));
        bool bounded = true, q8_bounded = true, q8_same = true, proj_same = true;
        for (int r = 0; r < kInputs; ++r) {
          const float* in = x.data() + size_t(r) * cols;
          const cuda::ColdQ8* qin = xq.data() + size_t(r) * units;
          for (int w = 0; w < kRows; ++w) {
            const uint8_t* p_col = payload.data() + size_t(w) * p_row;
            const uint8_t* s_col = scales.data() + size_t(w) * s_row;
            double exact = 0, magnitude = 0, exact_q8 = 0, mag_q8 = 0;
            if (is_nvfp4) {
              for (int k = 0; k < cols; ++k) {
                const uint8_t byte = p_col[k / 2];
                const int code = (k & 1) ? (byte >> 4) : (byte & 15);
                const double wt = ops::e2m1_to_double(code) * ops::e4m3_to_double(s_col[k / 16]);
                exact += wt * in[k];
                magnitude += std::fabs(wt * in[k]);
                const double qin_v = double(qin[k / 32].d) * double(qin[k / 32].q[k % 32]);
                exact_q8 += wt * qin_v;
                mag_q8 += std::fabs(wt * qin_v);
              }
            } else {
              const uint8_t* row_blk = data.data() + size_t(w) * size_t(blocks) * size_t(bytes);
              flyx_tensor_view view{};
              view.dtype = dtype;
              view.data = row_blk;
              for (int k = 0; k < cols; ++k) {
                const double wt = ops::load(&view, k);
                exact += wt * in[k];
                magnitude += std::fabs(wt * in[k]);
                const double qin_v = double(qin[k / 32].d) * double(qin[k / 32].q[k % 32]);
                exact_q8 += wt * qin_v;
                mag_q8 += std::fabs(wt * qin_v);
              }
            }
            const double u = std::ldexp(1., -24);
            const double bound = cols * u / (1 - cols * u) * magnitude + 1e-6;
            const double q8_bound = (double(cols / (dtype == FLYX_DT_GGML_NVFP4 ? 64 : 32)) + 5.0) * u * mag_q8 + 1e-6;
            float q8_scalar_v = 0.f;
            for (int bits : {0, 256, 512}) {
              const auto isa = cuda::cpu_isa_limit(bits);
              const float via_planes = cuda::cold_split_f32_dot(dtype, p_col, s_col, in, cols, tmp.data(), isa);
              bounded = bounded && std::fabs(double(via_planes) - exact) <= bound;
              if (is_q8_split) {
                const float split_q8 = cuda::cold_split_q8_dot(dtype, p_col, s_col, qin, cols, isa);
                if (bits == 0) q8_scalar_v = split_q8;
                q8_same = q8_same && split_q8 == q8_scalar_v;
                q8_bounded = q8_bounded && std::fabs(double(split_q8) - exact_q8) <= q8_bound;
              }
            }
          }
        }
        // Tiled multi-row project (n_rows = kInputs = 10 > kMaxTile=8) matches single-row dots.
        for (int bits : {0, 256, 512}) {
          const auto isa = cuda::cpu_isa_limit(bits);
          const float gain = 0.75f;
          std::vector<int> out_rows(kInputs);
          std::vector<const float*> f32_ptrs(kInputs);
          std::vector<const cuda::ColdQ8*> q8_ptrs(kInputs);
          for (int r = 0; r < kInputs; ++r) {
            out_rows[r] = r;
            f32_ptrs[r] = x.data() + size_t(r) * cols;
            q8_ptrs[r] = xq.data() + size_t(r) * units;
          }
          std::vector<float> proj_out(size_t(kInputs) * kRows, -999.f);
          if (is_q8_split) {
            const bool ok = cuda::cold_split_q8_project(dtype, payload.data(), p_row, scales.data(), s_row, 0, kRows,
                                                        cols, q8_ptrs.data(), out_rows.data(), kInputs, gain,
                                                        proj_out.data(), size_t(kRows), isa);
            proj_same = proj_same && ok;
            for (int r = 0; r < kInputs; ++r)
              for (int w = 0; w < kRows; ++w)
                proj_same = proj_same &&
                            proj_out[size_t(r) * kRows + size_t(w)] ==
                                gain * cuda::cold_split_q8_dot(dtype, payload.data() + size_t(w) * p_row,
                                                               scales.data() + size_t(w) * s_row, q8_ptrs[r], cols, isa);
          } else {
            const bool use_f32 = dtype == FLYX_DT_NVFP4 || dtype == FLYX_DT_GGML_Q4_K;
            const bool ok = cuda::cold_split_project(
                dtype, payload.data(), p_row, scales.data(), s_row, 0, kRows, cols, use_f32 ? nullptr : q8_ptrs.data(),
                use_f32 ? f32_ptrs.data() : nullptr, out_rows.data(), kInputs, gain, proj_out.data(), size_t(kRows),
                tmp.data(), isa);
            proj_same = proj_same && ok;
            for (int r = 0; r < kInputs; ++r)
              for (int w = 0; w < kRows; ++w) {
                const float v = proj_out[size_t(r) * kRows + size_t(w)];
                if (use_f32)
                  proj_same = proj_same &&
                              v == gain * cuda::cold_split_f32_dot(dtype, payload.data() + size_t(w) * p_row,
                                                              scales.data() + size_t(w) * s_row, f32_ptrs[r], cols,
                                                              tmp.data(), isa);
                else
                  proj_same = proj_same && std::isfinite(v);
              }
          }
        }
        const std::string name = "dtype=" + std::to_string(dtype) + " K=" + std::to_string(cols);
        test::check(bounded, "fast split-plane dot within float64 tolerance: " + name);
        test::check(q8_same && q8_bounded, "fast split-plane integer SIMD exact across widths & accurate: " + name);
        test::check(proj_same, "fast split-plane tiled project matches single-row dots: " + name);
        test::check(cuda::cold_split_f32_dot(FLYX_DT_GGML_Q6_K, payload.data(), scales.data(), x.data(), cols,
                                        tmp.data()) == 0.f &&
                        cuda::cold_split_f32_dot(dtype, payload.data(), scales.data(), x.data(), cols - 16,
                                            tmp.data()) == 0.f,
                    "fast whole-expert dot refuses non-hybrid dtypes and partial blocks: " + name);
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
    // match the fast whole-expert reference (cold_split_f32_dot + fast SiTU/SwiGLU) bit-for-bit — the pool and the
    // reference run the same dots on the same bytes.
    {
      const CpuIsa isa = cuda::cold_fast_isa();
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
        const size_t p_bytes = size_t(rows) * cuda::cold_row_payload_bytes(dt, k);
        const size_t s_bytes = size_t(rows) * cuda::cold_row_scale_bytes(dt, k);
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
      // Reference for staged q8 mailbox rows using integer SIMD (cold_split_q8_dot).
      auto pack_q8 = [&](cuda::HybridMailbox* box, int width) {
        std::vector<cuda::ColdQ8> q(size_t(R) * size_t(width / 32));
        for (int r = 0; r < R; ++r)
          for (int g = 0; g < width / 32; ++g) {
            cuda::ColdQ8& c = q[size_t(r) * size_t(width / 32) + size_t(g)];
            c.d = box->dx()[size_t(r) * size_t(width / 32) + size_t(g)];
            std::memcpy(c.q, box->x() + size_t(r) * width + size_t(g) * 32, 32);
          }
        return q;
      };
      auto ref_q8_dots = [&](int dt, int width, const uint8_t* p, const uint8_t* s, float gain,
                             const std::vector<cuda::ColdQ8>& qin, int c0, int n_out, float* out, int ld_out) {
        const size_t p_row = cuda::cold_row_payload_bytes(dt, width);
        const size_t s_row = cuda::cold_row_scale_bytes(dt, width);
        for (int r = 0; r < R; ++r)
          for (int c = 0; c < n_out; ++c)
            out[size_t(r) * ld_out + c0 + c] =
                gain * cuda::cold_split_q8_dot(dt, p + size_t(c) * p_row, s + size_t(c) * s_row,
                                               qin.data() + size_t(r) * size_t(width / 32), width, isa);
      };

      cuda::HybridMailbox layout{};
      const size_t box_bytes = cuda::hybrid_mailbox_layout(K, 128, &layout);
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
      const std::vector<cuda::ColdQ8> q_in = pack_q8(box, K);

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
          box->active_rows = R;
          box->work_kind = 0;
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
          ref_q8_dots(dt, K, p, s, hj.gain, q_in, 0, N, want.data(), N);
          bool match = ok_visit;
          for (int r = 0; r < R; ++r)
            for (int c = 0; c < N; ++c)
              match = match && box->out()[size_t(r) * box->ld_out + c] == want[size_t(r) * N + c];
          test::check(match, "HybridPool small stacked shape (half=16 < 32) matches fast integer reference");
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
          box->active_rows = R;
          box->work_kind = 0;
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
          ref_q8_dots(dt, K, gp, gs, hj.gain, q_in, 0, I, want.data(), N);
          ref_q8_dots(dt, K, up, us, hj.up_gain, q_in, I, I, want.data(), N);
          bool match = ok_visit;
          for (int r = 0; r < R; ++r)
            for (int c = 0; c < N; ++c)
              match = match && box->out()[size_t(r) * box->ld_out + c] == want[size_t(r) * N + c];
          test::check(match, "HybridPool small separate gate/up shape (I=16, N=32) matches fast integer reference");
        }

        // Mode 2 (whole-expert), separate gate/up + down (NVFP4 needs whole 64-value blocks: I = 64 there).
        for (float beta : {0.f, 6.f}) {
          const int I = dt == FLYX_DT_GGML_NVFP4 ? 64 : 32, N = 2 * I, down_N = 16;
          const float lb = beta > 0 ? 8.f : 0.f;
          const auto [gp, gs] = make_weights(dt, I, K);
          const auto [up, us] = make_weights(dt, I, K);
          const auto [dp, ds] = make_weights(dt, down_N, I);
          box->dtype = dt;
          box->up_dtype = dt;
          box->K = K;
          box->N = N;
          box->jobs = 1;
          box->active_rows = R;
          box->work_kind = 0;
          box->down_dtype = dt;
          box->down_N = down_N;
          box->I = I;
          box->situ_beta = beta;
          box->situ_linear_beta = lb;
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

          std::vector<float> gu_ref(size_t(R) * N, 0.f), up_ref(size_t(R) * I, 0.f);
          ref_q8_dots(dt, K, gp, gs, hj.gain, q_in, 0, I, gu_ref.data(), N);
          ref_q8_dots(dt, K, up, us, hj.up_gain, q_in, 0, I, up_ref.data(), I);
          std::vector<cuda::ColdQ8> act_q8(size_t(R) * size_t(I / 32));
          for (int r = 0; r < R; ++r) {
            std::vector<float> act(I, 0.f);
            if (beta > 0)
              cuda::cold_situ_exact(&gu_ref[size_t(r) * N], &up_ref[size_t(r) * I], I, beta, lb, act.data());
            else
              for (int i = 0; i < I; ++i)
                act[size_t(i)] = ops::silu(gu_ref[size_t(r) * N + i]) * up_ref[size_t(r) * I + i];
            cuda::prepare_cold_q8(act.data(), act_q8.data() + size_t(r) * size_t(I / 32), I, isa);
          }
          std::vector<float> want(size_t(R) * down_N, 0.f);
          ref_q8_dots(dt, I, dp, ds, hj.down_gain, act_q8, 0, down_N, want.data(), down_N);
          bool match = ok_visit;
          for (int r = 0; r < R; ++r)
            for (int c = 0; c < down_N; ++c)
              match = match && box->out()[size_t(r) * box->ld_out + c] == want[size_t(r) * down_N + c];
          test::check(match,
                      "HybridPool small whole-expert shape (down_N=16 < 32, beta " + std::to_string(beta) +
                          ") matches fast integer reference");
        }
      }
      pool.remove(box);
    }

    // HybridPool refusals (Gate 4): Q4_K, IQ3_XXS and 3D NVFP4 visits stay on the GPU — the fast dots read whole
    // 32/64-value Q8_0/NVFP4 blocks only — as do misaligned shapes. A refused visit computes on the GPU (the mailbox's
    // refusal path); slot-reuse, timeout and preemption-safety tests below still drive real visits.
    {
      const CpuIsa isa = cuda::cold_fast_isa();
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
        const size_t p_bytes = size_t(rows) * cuda::cold_row_payload_bytes(dt, k);
        const size_t s_bytes = size_t(rows) * cuda::cold_row_scale_bytes(dt, k);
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
      // Mode 1: all 7 restored block types succeed (Q4_K, IQ1_S/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS, FLYX_DT_NVFP4)
      // and unsupported dtypes (Q6_K, MXFP4, BF16) + work_kind != 0 are refused cleanly.
      for (int ok_dt : {FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ1_S, FLYX_DT_GGML_IQ2_XXS, FLYX_DT_GGML_IQ2_XS,
                        FLYX_DT_GGML_IQ2_S, FLYX_DT_GGML_IQ3_XXS, FLYX_DT_NVFP4}) {
        constexpr int N = 128;
        const auto [p, s] = make_weights(ok_dt, N, K);
        box->dtype = ok_dt;
        box->up_dtype = 0;
        box->K = K;
        box->N = N;
        box->jobs = 1;
        box->active_rows = R;
        box->work_kind = 0;
        box->down_dtype = 0;
        box->down_N = 0;
        box->I = 0;
        box->situ_beta = 0.f;
        box->situ_linear_beta = 0.f;
        if (ok_dt == FLYX_DT_NVFP4) {
          float* xf = reinterpret_cast<float*>(box->x());
          for (int r = 0; r < R; ++r)
            for (int k = 0; k < K; ++k) xf[size_t(r) * K + k] = 0.125f * float((k % 17) - 8);
        }
        cuda::HybridJob& hj = box->job[0];
        hj = {};
        hj.payload = reinterpret_cast<uintptr_t>(p);
        hj.scales = reinterpret_cast<uintptr_t>(s);
        hj.gain = 0.75f;
        hj.rows = R;
        for (int r = 0; r < R; ++r) hj.x_rows[r] = hj.out_rows[r] = r;
        gen = cuda::hybrid_next_gen(gen);
        const uint32_t ticket = run_visit(box, gen);
        test::check(ticket == gen, "HybridPool accepts restored dtype " + std::to_string(ok_dt));
      }
      // Restore staged q8 rows for subsequent visits.
      for (int r = 0; r < R; ++r) {
        for (int k = 0; k < K; ++k) box->x()[size_t(r) * K + k] = int8_t(int(rng() % 255) - 127);
        for (int u = 0; u < K / 32; ++u) box->dx()[size_t(r) * (K / 32) + u] = 0.03125f * float(1 + (rng() % 16));
      }
      // Whole-expert down accepts Q4_K and IQ3_XXS in addition to Q8_0 and GGML_NVFP4.
      for (int dn_dt : {FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ3_XXS}) {
        constexpr int I = 256, N = 2 * I, down_N = 64;
        const auto [gp, gs] = make_weights(FLYX_DT_GGML_Q4_K, N, K);
        const auto [dp, ds] = make_weights(dn_dt, down_N, I);
        box->dtype = FLYX_DT_GGML_Q4_K;
        box->up_dtype = 0;
        box->K = K;
        box->N = N;
        box->jobs = 1;
        box->active_rows = R;
        box->work_kind = 0;
        box->down_dtype = dn_dt;
        box->down_N = down_N;
        box->I = I;
        box->situ_beta = 6.f;
        box->situ_linear_beta = 8.f;
        cuda::HybridJob& hj = box->job[0];
        hj = {};
        hj.payload = reinterpret_cast<uintptr_t>(gp);
        hj.scales = reinterpret_cast<uintptr_t>(gs);
        hj.down_payload = reinterpret_cast<uintptr_t>(dp);
        hj.down_scales = reinterpret_cast<uintptr_t>(ds);
        hj.gain = 0.5f;
        hj.down_gain = 1.f;
        hj.rows = R;
        for (int r = 0; r < R; ++r) hj.x_rows[r] = hj.out_rows[r] = r;
        gen = cuda::hybrid_next_gen(gen);
        const uint32_t ticket = run_visit(box, gen);
        test::check(ticket == gen, "HybridPool mode 2 whole-expert accepts down dtype " + std::to_string(dn_dt));
      }
      for (int bad_dt : {FLYX_DT_GGML_Q6_K, FLYX_DT_GGML_MXFP4, FLYX_DT_BF16}) {
        constexpr int N = 512;
        const auto [p, s] = make_weights(bad_dt, N, K);
        box->dtype = bad_dt;
        box->up_dtype = 0;
        box->K = K;
        box->N = N;
        box->jobs = 1;
        box->active_rows = R;
        box->work_kind = 0;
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
        const uint32_t ticket = run_visit(box, gen);
        test::check(ticket == (gen | cuda::kHybridRefused),
                    "HybridPool refuses non-hybrid gate|up (dtype " + std::to_string(bad_dt) + ")");
      }
      // work_kind != 0 (attention): refused cleanly.
      {
        const auto [p, s] = make_weights(FLYX_DT_GGML_Q8_0, 64, K);
        box->dtype = FLYX_DT_GGML_Q8_0;
        box->up_dtype = 0;
        box->K = K;
        box->N = 64;
        box->jobs = 1;
        box->active_rows = 1;
        box->work_kind = 1;
        box->down_dtype = 0;
        box->down_N = 0;
        box->I = 0;
        cuda::HybridJob& hj = box->job[0];
        hj = {};
        hj.payload = reinterpret_cast<uintptr_t>(p);
        hj.scales = reinterpret_cast<uintptr_t>(s);
        hj.gain = 1.f;
        hj.rows = 1;
        hj.x_rows[0] = hj.out_rows[0] = 0;
        gen = cuda::hybrid_next_gen(gen);
        const uint32_t ticket = run_visit(box, gen);
        box->work_kind = 0;
        test::check(ticket == (gen | cuda::kHybridRefused), "HybridPool refuses non-cold_expert work_kind");
      }

      // Mode 2: whole-expert down needs whole blocks (Q8_0: I % 32, NVFP4: I % 64).
      for (const auto& [down_dt, bad_I] :
           {std::pair{FLYX_DT_GGML_Q8_0, 48}, std::pair{FLYX_DT_GGML_NVFP4, 32}}) {
        const int N = 2 * bad_I;
        const auto [gp, gs] = make_weights(FLYX_DT_GGML_Q8_0, N, K);
        const auto [dp, ds] = make_weights(down_dt, 16, 256);
        box->dtype = FLYX_DT_GGML_Q8_0;
        box->up_dtype = 0;
        box->K = K;
        box->N = N;
        box->jobs = 1;
        box->active_rows = 1;
        box->down_dtype = down_dt;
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
                    "HybridPool mode 2 refuses misaligned whole-expert down (I=" + std::to_string(bad_I) + ")");
      }
      pool.remove(box);

      // Whole-expert scratch estimate, pre-sizing, and allocation-failure handling.
      {
        const size_t est_1024 = cuda::hybrid_whole_scratch_bytes(1024);
        const size_t expect_1024 =
            size_t(2) * size_t(cuda::kHybridMaxPairs) *
            (2 * 1024 * sizeof(float) + 1024 * sizeof(float) + size_t(1024 / 32) * sizeof(cuda::ColdQ8));
        test::check(cuda::hybrid_whole_scratch_bytes(0) == 0 && cuda::hybrid_whole_scratch_bytes(-32) == 0 &&
                        est_1024 == expect_1024,
                    "hybrid_whole_scratch_bytes matches both Visit slots' scratch buffers");
      }
      // ColdWorkExecutor's per-layer cpu_share_of_255 in its plans.
      {
        cuda::ColdWorkExecutor exec;
        int l0 = 0, l1 = 1, l2 = 2, l3 = 3;
        exec.set_layer_policy(&l0, {cuda::ColdExpertPath::gpu_reads_ram, 0});
        exec.set_layer_policy(&l1, {cuda::ColdExpertPath::cpu, 255});
        exec.set_layer_policy(&l2, {cuda::ColdExpertPath::gpu_and_cpu, 200});
        exec.set_layer_policy(&l3, {cuda::ColdExpertPath::gpu_and_cpu, 32});
        const auto p0 = exec.plan_work({cuda::CpuWorkKind::cold_expert, &l0, 1});
        const auto p1 = exec.plan_work({cuda::CpuWorkKind::cold_expert, &l1, 4});
        const auto p2 = exec.plan_work({cuda::CpuWorkKind::cold_expert, &l2, 1});
        const auto p3 = exec.plan_work({cuda::CpuWorkKind::cold_expert, &l3, 4});
        const auto pa = exec.plan_work({cuda::CpuWorkKind::attention, &l2, 1});
        test::check(p0.read_mapped_pages && !p0.run_cpu_path && !p0.hand_to_hybrid && p0.cpu_share_of_255 == 0 &&
                        !p1.read_mapped_pages && p1.run_cpu_path && !p1.hand_to_hybrid && p1.cpu_share_of_255 == 0 &&
                        p2.read_mapped_pages && !p2.run_cpu_path && p2.hand_to_hybrid && p2.cpu_share_of_255 == 200 &&
                        p3.read_mapped_pages && !p3.run_cpu_path && p3.hand_to_hybrid && p3.cpu_share_of_255 == 32 &&
                        !pa.read_mapped_pages && !pa.run_cpu_path && !pa.hand_to_hybrid && pa.cpu_share_of_255 == 0,
                    "ColdWorkExecutor plans each layer's cpu_share_of_255");
      }
      {
        // Unreserved pool: simulated std::bad_alloc during start() refuses the visit cleanly (no std::terminate).
        cuda::HybridPool fresh(2, CpuIsa::scalar);
        constexpr size_t kPage = 4096;
        const auto [gp, gs] = make_weights(FLYX_DT_GGML_Q8_0, 512, K);
        const auto [dp, ds] = make_weights(FLYX_DT_GGML_Q8_0, 16, 256);
        auto reg_fresh = [&](const uint8_t* ptr, size_t bytes) {
          const size_t pages = (bytes + kPage - 1) / kPage;
          fresh.add_plane(ptr, pages, kPage);
          for (size_t p = 0; p < pages; ++p) fresh.set_readable(ptr, p, true);
        };
        reg_fresh(gp, size_t(512) * size_t(K));
        reg_fresh(gs, size_t(512) * size_t(K / 32) * 2);
        reg_fresh(dp, size_t(16) * size_t(256));
        reg_fresh(ds, size_t(16) * size_t(256 / 32) * 2);
        fresh.add(box);
        box->dtype = FLYX_DT_GGML_Q8_0;
        box->up_dtype = 0;
        box->K = K;
        box->N = 512;
        box->jobs = 1;
        box->active_rows = 1;
        box->down_dtype = FLYX_DT_GGML_Q8_0;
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

        // Once reserve_whole(256) succeeds before dispatch, per-shape start() sizing happens on warmup visits
        // (one per Visit slot); subsequent visits need no allocation and succeed even when fail_scratch_for_test
        // is re-armed.
        cuda::HybridPool::fail_scratch_for_test.store(false, std::memory_order_relaxed);
        test::check(fresh.reserve_whole(256), "reserve_whole pre-sizes both Visit slots before dispatch");
        for (int w = 0; w < 2; ++w) {
          gen = cuda::hybrid_next_gen(gen);
          fresh.wake();
          box->doorbell = gen;
          while ((box->ticket & ~cuda::kHybridRefused) != gen) std::this_thread::yield();
          if (box->ticket != gen) break;
        }
        test::check(box->ticket == gen, "warmup visits size per-shape buffers with allocation allowed");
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

      // Blocking #1: HybridPool real execution at dtype-aligned widths Q8_0 K=288 and NVFP4/GGML_NVFP4 K=320.
      for (const auto& [dt, k_w] :
           {std::pair{FLYX_DT_GGML_Q8_0, 288}, std::pair{FLYX_DT_GGML_NVFP4, 320}, std::pair{FLYX_DT_NVFP4, 320}}) {
        constexpr int N = 32, rows = 2;
        const auto [p, s] = make_weights(dt, N, k_w);
        cuda::HybridMailbox l{};
        const size_t bytes = cuda::hybrid_mailbox_layout(k_w, N, &l);
        std::vector<uint8_t> raw(bytes + 64, 0);
        auto* b = reinterpret_cast<cuda::HybridMailbox*>((reinterpret_cast<uintptr_t>(raw.data()) + 63u) & ~uintptr_t(63u));
        *b = l;
        pool.add(b);
        pool.wake();
        std::vector<float> xf_in(size_t(rows) * k_w, 0.f);
        std::vector<cuda::ColdQ8> q8_in(size_t(rows) * (k_w / 32));
        if (dt == FLYX_DT_NVFP4) {
          float* dst = reinterpret_cast<float*>(b->x());
          for (int r = 0; r < rows; ++r)
            for (int k = 0; k < k_w; ++k) dst[size_t(r) * k_w + k] = xf_in[size_t(r) * k_w + k] = 0.125f * float(((k + r) % 13) - 6);
        } else {
          for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < k_w; ++k) b->x()[size_t(r) * k_w + k] = int8_t(((k + r) % 41) - 20);
            for (int u = 0; u < k_w / 32; ++u) b->dx()[size_t(r) * (k_w / 32) + u] = 0.0625f * float(1 + (u % 5));
            for (int u = 0; u < k_w / 32; ++u) {
              q8_in[size_t(r) * (k_w / 32) + u].d = b->dx()[size_t(r) * (k_w / 32) + u];
              std::memcpy(q8_in[size_t(r) * (k_w / 32) + u].q, b->x() + size_t(r) * k_w + size_t(u) * 32, 32);
            }
          }
        }
        b->dtype = dt;
        b->up_dtype = 0;
        b->K = k_w;
        b->N = N;
        b->jobs = 1;
        b->active_rows = rows;
        b->work_kind = 0;
        b->down_dtype = 0;
        cuda::HybridJob& hj = b->job[0];
        hj = {};
        hj.payload = reinterpret_cast<uintptr_t>(p);
        hj.scales = reinterpret_cast<uintptr_t>(s);
        hj.gain = 0.75f;
        hj.rows = rows;
        for (int r = 0; r < rows; ++r) hj.x_rows[r] = hj.out_rows[r] = r;
        gen = cuda::hybrid_next_gen(gen);
        const uint32_t ticket = run_visit(b, gen);
        bool match = ticket == gen;
        std::vector<uint8_t> tmp(cuda::cold_split_scratch_bytes(k_w));
        const size_t p_row = cuda::cold_row_payload_bytes(dt, k_w), s_row = cuda::cold_row_scale_bytes(dt, k_w);
        for (int r = 0; r < rows && match; ++r)
          for (int c = 0; c < N && match; ++c) {
            const float want = dt == FLYX_DT_NVFP4
                                   ? 0.75f * cuda::cold_split_f32_dot(dt, p + size_t(c) * p_row, s + size_t(c) * s_row,
                                                                 xf_in.data() + size_t(r) * k_w, k_w, tmp.data(), isa)
                                   : 0.75f * cuda::cold_split_q8_dot(dt, p + size_t(c) * p_row, s + size_t(c) * s_row,
                                                                     q8_in.data() + size_t(r) * (k_w / 32), k_w, isa);
            match = b->out()[size_t(r) * b->ld_out + c] == want;
          }
        pool.remove(b);
        test::check(match, "HybridPool executes dtype-aligned K=" + std::to_string(k_w) + " (dtype " +
                               std::to_string(dt) + ")");
      }

      // Blocking #3: active_rows prepares only 1 row, rejects stale x_rows >= active_rows, and pre-sizes input + worker scratch.
      {
        constexpr int kW = 256, N = 32;
        const auto [p, s] = make_weights(FLYX_DT_GGML_Q4_K, N, kW);
        cuda::HybridPool p3(2, isa);
        auto reg_on = [&](cuda::HybridPool& dst, const void* ptr, size_t bytes) {
          const auto* base = static_cast<const uint8_t*>(ptr);
          const size_t pages = std::max<size_t>(1, (bytes + kPage - 1) / kPage);
          dst.add_plane(base, pages, kPage);
          for (size_t pg = 0; pg < pages; ++pg) dst.set_readable(base, pg, true);
        };
        reg_on(p3, p, size_t(N) * cuda::cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, kW));
        reg_on(p3, s, size_t(N) * cuda::cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, kW));
        cuda::HybridScratchShape shape;
        shape.max_K = kW;
        shape.need_q8 = true;
        shape.need_f32 = true;
        shape.max_down_I = 0;
        shape.worker_K = kW;
        const bool reserved = p3.reserve_scratch(shape);
        const size_t want_bytes = cuda::hybrid_scratch_bytes(shape, p3.threads());
        const bool bytes_ok = p3.scratch_bytes() == want_bytes;

        cuda::HybridMailbox l{};
        const size_t bytes = cuda::hybrid_mailbox_layout(kW, N, &l);
        std::vector<uint8_t> raw(bytes + 64, 0);
        auto* b = reinterpret_cast<cuda::HybridMailbox*>((reinterpret_cast<uintptr_t>(raw.data()) + 63u) & ~uintptr_t(63u));
        *b = l;
        p3.add(b);
        p3.wake();
        // Put non-zero valid data in row 0, and NaN scales in rows 1..15 to catch any read past active_rows.
        for (int k = 0; k < kW; ++k) b->x()[k] = int8_t((k % 31) - 15);
        for (int u = 0; u < kW / 32; ++u) b->dx()[u] = 0.0625f;
        for (int r = 1; r < cuda::kHybridMaxRows; ++r)
          for (int u = 0; u < kW / 32; ++u)
            b->dx()[size_t(r) * (kW / 32) + u] = std::numeric_limits<float>::quiet_NaN();

        b->dtype = FLYX_DT_GGML_Q4_K;
        b->up_dtype = 0;
        b->K = kW;
        b->N = N;
        b->jobs = 1;
        b->active_rows = 1;
        b->work_kind = 0;
        b->down_dtype = 0;
        cuda::HybridJob& hj = b->job[0];
        hj = {};
        hj.payload = reinterpret_cast<uintptr_t>(p);
        hj.scales = reinterpret_cast<uintptr_t>(s);
        hj.gain = 1.f;
        hj.rows = 1;
        hj.x_rows[0] = 0;
        hj.out_rows[0] = 0;

        // Pre-sized pool must dispatch both Visit slots and Q4_K worker scratch with zero allocations.
        cuda::HybridPool::fail_scratch_for_test.store(true, std::memory_order_relaxed);
        bool one_row_ok = true;
        for (int step = 0; step < 3; ++step) {
          gen = cuda::hybrid_next_gen(gen);
          p3.wake();
          one_row_ok = one_row_ok && run_visit(b, gen) == gen;
        }
        // Stale x_rows >= active_rows must be refused cleanly.
        hj.x_rows[0] = 1;
        gen = cuda::hybrid_next_gen(gen);
        const uint32_t stale_gen = gen;
        p3.wake();
        const uint32_t stale_ticket = run_visit(b, stale_gen);
        // active_rows = 0 must be refused cleanly.
        hj.x_rows[0] = 0;
        b->active_rows = 0;
        gen = cuda::hybrid_next_gen(gen);
        p3.wake();
        const uint32_t zero_rows_ticket = run_visit(b, gen);
        cuda::HybridPool::fail_scratch_for_test.store(false, std::memory_order_relaxed);
        p3.remove(b);
        test::check(reserved && bytes_ok && one_row_ok && stale_ticket == (stale_gen | cuda::kHybridRefused) &&
                        zero_rows_ticket == (gen | cuda::kHybridRefused),
                    "HybridPool active_rows: prepares only active rows, rejects stale x_rows and 0 active_rows, "
                    "and pre-sizes input + worker scratch");
      }

      // Regression (Gate 5): whole-expert down uses cold_situ_exact + float32-scaled prepare_cold_q8 (not fp16
      // quantize_ggml_q8_0) for FLYX_DT_GGML_NVFP4 and FLYX_DT_GGML_Q8_0, including small activations (~1e-4).
      {
        constexpr int kW = 256, R = 1;
        cuda::HybridPool p4(2, isa);
        auto reg_on = [&](const void* ptr, size_t bytes) {
          const auto* base = static_cast<const uint8_t*>(ptr);
          const size_t pages = std::max<size_t>(1, (bytes + kPage - 1) / kPage);
          p4.add_plane(base, pages, kPage);
          for (size_t pg = 0; pg < pages; ++pg) p4.set_readable(base, pg, true);
        };
        cuda::HybridMailbox l{};
        const size_t bytes = cuda::hybrid_mailbox_layout(kW, 128, &l);
        std::vector<uint8_t> raw(bytes + 64, 0);
        auto* b = reinterpret_cast<cuda::HybridMailbox*>((reinterpret_cast<uintptr_t>(raw.data()) + 63u) & ~uintptr_t(63u));
        *b = l;
        p4.add(b);
        p4.wake();
        for (int k = 0; k < kW; ++k) b->x()[k] = int8_t(((k * 7) % 41) - 20);
        // Tiny scale puts intermediate SiTU activations around ~1e-4 (subnormal in float16, exact in float32).
        for (int u = 0; u < kW / 32; ++u) b->dx()[u] = 1e-4f * float(1 + (u % 3));
        std::vector<cuda::ColdQ8> q_in(size_t(kW / 32));
        for (int u = 0; u < kW / 32; ++u) {
          q_in[size_t(u)].d = b->dx()[u];
          std::memcpy(q_in[size_t(u)].q, b->x() + size_t(u) * 32, 32);
        }
        bool ok_small = true;
        for (int dt : {FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0}) {
          const int I = 64, N = 2 * I, down_N = 16;
          const auto [gp, gs] = make_weights(dt, N, kW);
          const auto [dp, ds] = make_weights(dt, down_N, I);
          reg_on(gp, size_t(N) * cuda::cold_row_payload_bytes(dt, kW));
          reg_on(gs, size_t(N) * cuda::cold_row_scale_bytes(dt, kW));
          reg_on(dp, size_t(down_N) * cuda::cold_row_payload_bytes(dt, I));
          reg_on(ds, size_t(down_N) * cuda::cold_row_scale_bytes(dt, I));
          b->dtype = dt;
          b->up_dtype = 0;
          b->K = kW;
          b->N = N;
          b->jobs = 1;
          b->active_rows = R;
          b->work_kind = 0;
          b->down_dtype = dt;
          b->down_N = down_N;
          b->I = I;
          b->situ_beta = 6.f;
          b->situ_linear_beta = 8.f;
          cuda::HybridJob& hj = b->job[0];
          hj = {};
          hj.payload = reinterpret_cast<uintptr_t>(gp);
          hj.scales = reinterpret_cast<uintptr_t>(gs);
          hj.down_payload = reinterpret_cast<uintptr_t>(dp);
          hj.down_scales = reinterpret_cast<uintptr_t>(ds);
          hj.gain = 0.0625f;
          hj.down_gain = 1.f;
          hj.rows = R;
          hj.x_rows[0] = hj.out_rows[0] = 0;
          gen = cuda::hybrid_next_gen(gen);
          p4.wake();
          const bool ok_v = run_visit(b, gen) == gen;

          std::vector<float> gu_ref(size_t(N), 0.f), act_ref(size_t(I), 0.f), want(size_t(down_N), 0.f),
              fp16_q_out(size_t(down_N), 0.f);
          for (int c = 0; c < N; ++c)
            gu_ref[size_t(c)] =
                hj.gain * cuda::cold_split_q8_dot(dt, gp + size_t(c) * cuda::cold_row_payload_bytes(dt, kW),
                                                  gs + size_t(c) * cuda::cold_row_scale_bytes(dt, kW), q_in.data(),
                                                  kW, isa);
          cuda::cold_situ_exact(gu_ref.data(), gu_ref.data() + I, I, b->situ_beta, b->situ_linear_beta, act_ref.data());
          std::vector<cuda::ColdQ8> act_f32(size_t(I / 32)), act_f16(size_t(I / 32));
          cuda::prepare_cold_q8(act_ref.data(), act_f32.data(), I, isa);
          cuda::quantize_ggml_q8_0(act_ref.data(), act_f16.data(), I, isa);
          for (int c = 0; c < down_N; ++c) {
            const uint8_t* p_col = dp + size_t(c) * cuda::cold_row_payload_bytes(dt, I);
            const uint8_t* s_col = ds + size_t(c) * cuda::cold_row_scale_bytes(dt, I);
            want[size_t(c)] = cuda::cold_split_q8_dot(dt, p_col, s_col, act_f32.data(), I, isa);
            fp16_q_out[size_t(c)] = cuda::cold_split_q8_dot(dt, p_col, s_col, act_f16.data(), I, isa);
          }
          bool same_want = ok_v, same_fp16 = true;
          for (int c = 0; c < down_N; ++c) {
            same_want = same_want && b->out()[c] == want[size_t(c)];
            same_fp16 = same_fp16 && b->out()[c] == fp16_q_out[size_t(c)];
          }
          ok_small = ok_small && same_want && !same_fp16;
        }
        p4.remove(b);
        test::check(ok_small, "HybridPool whole-expert small activations match float32 prepare_cold_q8 bit-for-bit "
                              "(and avoid fp16 quantize_ggml_q8_0 bias)");
      }

      // HybridPool::register_readable_slab() O(1) bounds checking: exact non-4KiB extent, valid sub-ranges,
      // exact end, 1 byte past end, 1 byte before start, overflow-safe `bytes`, null pointer, >8 disjoint slabs
      // (binary search path), and coexistence with add_plane/set_readable.
      {
        cuda::HybridPool slab_pool(2, CpuIsa::scalar);
        // Non-4KiB-aligned slab surrounded by guard bytes so pointer offsets -1 and +size stay within valid object.
        std::vector<uint8_t> backing(16384, 0);
        const uint8_t* slab = backing.data() + 128;
        constexpr size_t kSlabBytes = 5000;  // intentionally not a multiple of 4096
        slab_pool.register_readable_slab(slab, kSlabBytes);

        // Zero-byte check always passes; null with non-zero bytes fails.
        bool bounds_ok = slab_pool.readable(nullptr, 0) && !slab_pool.readable(nullptr, 1) &&
                         slab_pool.readable(slab + kSlabBytes, 0);
        // Valid sub-ranges inside [slab, slab + kSlabBytes).
        bounds_ok = bounds_ok && slab_pool.readable(slab, 1) && slab_pool.readable(slab, kSlabBytes) &&
                    slab_pool.readable(slab + 100, kSlabBytes - 100) &&
                    slab_pool.readable(slab + kSlabBytes - 1, 1);
        // Exact boundary violations: 1 byte past end, at end, 1 byte before start.
        bounds_ok = bounds_ok && !slab_pool.readable(slab, kSlabBytes + 1) &&
                    !slab_pool.readable(slab + 1, kSlabBytes) &&
                    !slab_pool.readable(slab + kSlabBytes - 1, 2) &&
                    !slab_pool.readable(slab + kSlabBytes, 1) &&
                    !slab_pool.readable(slab - 1, 1) && !slab_pool.readable(slab - 1, 2);
        // Overflow-safe `bytes` queries (must never wrap `off + bytes`).
        bounds_ok = bounds_ok && !slab_pool.readable(slab, std::numeric_limits<size_t>::max()) &&
                    !slab_pool.readable(slab + 100, std::numeric_limits<size_t>::max()) &&
                    !slab_pool.readable(slab + 100, std::numeric_limits<size_t>::max() - 50) &&
                    !slab_pool.readable(slab + kSlabBytes - 1, std::numeric_limits<size_t>::max());
        // Calling set_readable on a slab's base must be a safe no-op (slab stays readable).
        slab_pool.set_readable(slab, 0, false);
        bounds_ok = bounds_ok && slab_pool.readable(slab, kSlabBytes);

        // Coexistence with paged add_plane / set_readable AND >8 disjoint slabs (exercises binary search).
        std::vector<uint8_t> paged_buf(4 * kPage, 0);
        slab_pool.add_plane(paged_buf.data(), 4, kPage);
        bounds_ok = bounds_ok && !slab_pool.readable(paged_buf.data(), 1);
        slab_pool.set_readable(paged_buf.data(), 1, true);
        slab_pool.set_readable(paged_buf.data(), 2, true);
        bounds_ok = bounds_ok && !slab_pool.readable(paged_buf.data(), kPage) &&
                    slab_pool.readable(paged_buf.data() + kPage, 2 * kPage) &&
                    !slab_pool.readable(paged_buf.data() + kPage, 2 * kPage + 1) &&
                    !slab_pool.readable(paged_buf.data() + kPage - 1, 2);

        // Register 12 more disjoint slabs inside a single arena to push planes_.size() > 8.
        std::vector<uint8_t> many_arena(12 * 1024, 0);
        for (int i = 11; i >= 0; --i) {  // reverse order to exercise sorted insertion
          slab_pool.register_readable_slab(many_arena.data() + size_t(i) * 1024 + 64, 700);
        }
        for (int i = 0; i < 12; ++i) {
          const uint8_t* s = many_arena.data() + size_t(i) * 1024 + 64;
          bounds_ok = bounds_ok && slab_pool.readable(s, 700) && !slab_pool.readable(s, 701) &&
                      !slab_pool.readable(s - 1, 1) && !slab_pool.readable(s + 700, 1) &&
                      !slab_pool.readable(s + 10, std::numeric_limits<size_t>::max());
        }
        // Original slab and paged plane still work identically past the binary-search threshold.
        bounds_ok = bounds_ok && slab_pool.readable(slab, kSlabBytes) && !slab_pool.readable(slab, kSlabBytes + 1) &&
                    slab_pool.readable(paged_buf.data() + kPage, 2 * kPage) &&
                    !slab_pool.readable(paged_buf.data() + kPage, 2 * kPage + 1);
        slab_pool.clear_planes();
        bounds_ok = bounds_ok && !slab_pool.readable(slab, 1) && !slab_pool.readable(paged_buf.data() + kPage, 1);
        test::check(bounds_ok,
                    "HybridPool::register_readable_slab: O(1) exact bounds, overflow-safe bytes, binary search, "
                    "and add_plane/set_readable interaction");
      }

      // HybridPool lock-free doorbell polling + concurrent add()/remove()/quiesce() + Q4_K panel dispatch.
      {
        const CpuIsa fast_isa = cuda::cold_fast_isa();
        cuda::HybridPool lpool(4, fast_isa);
        constexpr int kK = 256, kN = 32, kR = 2;
        const size_t p_row = cuda::cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, kK);
        const size_t s_row = cuda::cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, kK);
        std::vector<uint8_t> q4_p(size_t(kN) * p_row, 0);
        std::vector<uint8_t> q4_s(size_t(kN) * s_row, 0);
        for (size_t i = 0; i < q4_p.size(); ++i) q4_p[i] = uint8_t(rng() & 0xffu);
        for (int row = 0; row < kN; ++row) {
          const uint16_t hd = uint16_t(0x3400u + (rng() % 0x0600u));
          const uint16_t hmin = uint16_t(0x3000u + (rng() % 0x0400u));
          std::memcpy(q4_p.data() + size_t(row) * p_row, &hd, 2);
          std::memcpy(q4_p.data() + size_t(row) * p_row + 2, &hmin, 2);
          std::memcpy(q4_s.data() + size_t(row) * s_row, &hd, 2);
          std::memcpy(q4_s.data() + size_t(row) * s_row + 2, &hmin, 2);
        }
        lpool.register_readable_slab(q4_p.data(), q4_p.size());
        lpool.register_readable_slab(q4_s.data(), q4_s.size());
        const bool synced = lpool.sync_q4k_panels({{q4_p.data(), q4_s.data(), p_row, s_row, kN, kK, 42}});
        const cuda::Q4KPanelMatrix ref_panel =
            cuda::repack_q4k_panels_split(q4_p.data(), p_row, q4_s.data(), s_row, kN, kK, nullptr);

        auto alloc_box = [&](int k_w, int n_w) {
          cuda::HybridMailbox layout{};
          const size_t b_bytes = cuda::hybrid_mailbox_layout(k_w, n_w, &layout);
          auto storage = std::make_unique<std::vector<uint8_t>>(b_bytes + 64, 0);
          auto* ptr = reinterpret_cast<cuda::HybridMailbox*>(
              (reinterpret_cast<uintptr_t>(storage->data()) + 63u) & ~uintptr_t(63u));
          *ptr = layout;
          return std::pair{std::move(storage), ptr};
        };

        auto [primary_buf, primary] = alloc_box(kK, kN);
        for (int r = 0; r < kR; ++r) {
          for (int k = 0; k < kK; ++k) primary->x()[size_t(r) * kK + k] = int8_t(((k * 13 + r * 7) % 101) - 50);
          for (int u = 0; u < kK / 32; ++u) primary->dx()[size_t(r) * (kK / 32) + u] = 0.03125f * float(1 + (u % 7));
        }
        std::vector<cuda::Q8CudaSB> x_qcu(size_t(kR) * size_t(kK / 256));
        const cuda::Q8CudaSB* x_ptrs[kR]{};
        int out_rows[kR]{0, 1};
        for (int r = 0; r < kR; ++r) {
          cuda::pack_q8_cuda_from_staged(primary->x() + size_t(r) * kK, primary->dx() + size_t(r) * (kK / 32),
                                         x_qcu.data() + size_t(r) * size_t(kK / 256), kK);
          x_ptrs[r] = x_qcu.data() + size_t(r) * size_t(kK / 256);
        }
        std::vector<float> want_q4k(size_t(kR) * kN, 0.f);
        cuda::q4k_panel_project_cuda_exact(ref_panel, x_ptrs, out_rows, kR, 0.75f, want_q4k.data(), size_t(kN), 0, kN);

        auto configure_q4k_visit = [&](cuda::HybridMailbox* mb, const uint8_t* p_ptr, const uint8_t* s_ptr) {
          mb->dtype = FLYX_DT_GGML_Q4_K;
          mb->up_dtype = 0;
          mb->K = kK;
          mb->N = kN;
          mb->jobs = 1;
          mb->active_rows = kR;
          mb->work_kind = 0;
          mb->down_dtype = 0;
          mb->down_N = 0;
          mb->I = 0;
          mb->situ_beta = 0.f;
          mb->situ_linear_beta = 0.f;
          cuda::HybridJob& hj = mb->job[0];
          hj = {};
          hj.payload = reinterpret_cast<uintptr_t>(p_ptr);
          hj.scales = reinterpret_cast<uintptr_t>(s_ptr);
          hj.gain = 0.75f;
          hj.rows = kR;
          for (int r = 0; r < kR; ++r) hj.x_rows[r] = hj.out_rows[r] = r;
        };

        lpool.add(primary);
        lpool.wake();
        configure_q4k_visit(primary, q4_p.data(), q4_s.data());

        // (1) Verify single-lock multi-job validation rejects a visit with 1 job 1 byte past slab end.
        bool past_end_refused = false;
        {
          primary->jobs = 2;
          primary->job[1] = primary->job[0];
          primary->job[1].payload = reinterpret_cast<uintptr_t>(q4_p.data() + 1);  // extends 1 byte past slab end
          gen = cuda::hybrid_next_gen(gen);
          past_end_refused = (run_visit(primary, gen) == (gen | cuda::kHybridRefused));
          primary->jobs = 1;
        }

        // (2) Concurrent add()/remove() churn (including snapshot capacity growth past 4 and immediate buffer poison
        // & deallocation after remove()) while primary dispatches Q4_K panel visits continuously via lock-free polling.
        std::atomic<bool> churn_started{false};
        std::atomic<bool> stop_churn{false};
        std::atomic<int> churn_ops{0};
        std::thread churner([&] {
          churn_started.store(true, std::memory_order_release);
          for (int iter = 0; iter < 60 && (iter < 8 || !stop_churn.load(std::memory_order_relaxed)); ++iter) {
            std::vector<std::pair<std::unique_ptr<std::vector<uint8_t>>, cuda::HybridMailbox*>> temp_boxes;
            const int batch_n = 1 + (iter % 6);  // grows PollSnap capacity past initial 4
            for (int b = 0; b < batch_n; ++b) {
              temp_boxes.push_back(alloc_box(kK, kN));
              lpool.add(temp_boxes.back().second);
            }
            for (int b = batch_n - 1; b >= 0; --b) {
              lpool.remove(temp_boxes[size_t(b)].second);
              // Immediately poison and destroy backing storage right after remove() returns: would crash or corrupt
              // if worker 0 still dereferenced the removed mailbox during lock-free polling.
              std::fill(temp_boxes[size_t(b)].first->begin(), temp_boxes[size_t(b)].first->end(), uint8_t(0xDD));
              temp_boxes[size_t(b)].first.reset();
            }
            churn_ops.fetch_add(1, std::memory_order_relaxed);
          }
        });
        while (!churn_started.load(std::memory_order_acquire)) std::this_thread::yield();

        bool dispatch_ok = true;
        for (int v = 0; v < 80; ++v) {
          lpool.wake();
          std::fill_n(primary->out(), size_t(kR) * primary->ld_out, -123.f);
          gen = cuda::hybrid_next_gen(gen);
          const uint32_t t = run_visit(primary, gen);
          if (t != gen) {
            dispatch_ok = false;
            break;
          }
          for (int r = 0; r < kR && dispatch_ok; ++r)
            for (int c = 0; c < kN && dispatch_ok; ++c)
              dispatch_ok = primary->out()[size_t(r) * primary->ld_out + c] == want_q4k[size_t(r) * kN + c];
        }
        stop_churn.store(true, std::memory_order_relaxed);
        churner.join();

        // (3) Concurrent quiesce()/resume() while visits are rung: every bell must either succeed cleanly or receive
        // kHybridRefused (never hang or lose a generation), and after resume() normal Q4_K visits succeed bit-exact.
        std::atomic<bool> stop_quiesce{false};
        std::thread quiescer([&] {
          for (int q = 0; q < 20 && !stop_quiesce.load(std::memory_order_relaxed); ++q) {
            lpool.quiesce();
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            lpool.resume();
            lpool.wake();
            std::this_thread::sleep_for(std::chrono::microseconds(200));
          }
        });
        bool quiesce_ok = true;
        int answered_n = 0, refused_n = 0;
        for (int v = 0; v < 40; ++v) {
          lpool.wake();
          gen = cuda::hybrid_next_gen(gen);
          const uint32_t t = run_visit(primary, gen);
          if (t == gen) {
            ++answered_n;
            for (int r = 0; r < kR && quiesce_ok; ++r)
              for (int c = 0; c < kN && quiesce_ok; ++c)
                quiesce_ok = primary->out()[size_t(r) * primary->ld_out + c] == want_q4k[size_t(r) * kN + c];
          } else if (t == (gen | cuda::kHybridRefused)) {
            ++refused_n;
          } else {
            quiesce_ok = false;
            break;
          }
        }
        stop_quiesce.store(true, std::memory_order_relaxed);
        quiescer.join();
        lpool.resume();
        lpool.wake();

        // Final post-resume visit must succeed bit-exact.
        gen = cuda::hybrid_next_gen(gen);
        bool post_resume_ok = (run_visit(primary, gen) == gen);
        for (int r = 0; r < kR && post_resume_ok; ++r)
          for (int c = 0; c < kN && post_resume_ok; ++c)
            post_resume_ok = primary->out()[size_t(r) * primary->ld_out + c] == want_q4k[size_t(r) * kN + c];

        // Quiesce closes the workers' awake window at once, so each one waits from its next look on instead of spinning
        // out kAwakeMs (amortized now_ns() or not), and wake() while paused leaves it closed: both read exactly.  That
        // every worker is then in its wait is polled, to a deadline only a stuck worker misses: a wait also ends every
        // 200 ms and starts again, so all_sleeping() reads false for a moment at any time, and under ctest -j a worker
        // between two waits can be kept off a core for longer than a fixed few hundred ms allowed.
        auto all_parked = [&lpool] {
          const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
          for (;;) {
            if (lpool.all_sleeping()) return true;
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::yield();  // (not sleep_for: Windows' 15.6 ms ticks)
          }
        };
        lpool.quiesce();
        const bool closed_at_quiesce = lpool.awake_until_for_test() == 0;
        const bool slept_after_quiesce = all_parked();
        lpool.wake();
        const bool closed_after_wake = lpool.awake_until_for_test() == 0;
        const bool stayed_asleep = all_parked();

        lpool.remove(primary);
        test::check(synced && lpool.panel_count() == 1,
                    "HybridPool lock-free test: Q4_K panel synced");
        test::check(past_end_refused,
                    "HybridPool lock-free test: single-lock multi-job check refuses 1 byte past slab end");
        test::check(dispatch_ok && churn_ops.load() >= 8,
                    "HybridPool lock-free polling + concurrent add/remove churn + Q4_K panel dispatch");
        test::check(quiesce_ok && (answered_n + refused_n == 40) && post_resume_ok,
                    "HybridPool concurrent quiesce/resume + post-resume Q4_K panel dispatch");
        test::check(closed_at_quiesce && slept_after_quiesce,
                    "HybridPool quiesce closes the awake window at once (amortized now_ns()) and every worker waits");
        test::check(closed_after_wake && stayed_asleep,
                    "HybridPool wake() while paused leaves the awake window closed and every worker waiting");
      }
    }
  }
  return test::finish("cold_dot");
}
