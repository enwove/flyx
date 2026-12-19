// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unified loading budgets real free memory. The retired output-head copies cannot fund a session.
#include <algorithm>
#include <cstdio>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/os/os.h"
#include "core/plan/formula/capacity.h"
#include "core/session/session.h"
#include "tests/common/check.h"

using namespace flyx;

extern "C" void flyx_test_delegate(const flyx_backend_api*);

namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kTotal = 8ull << 30, kWeights = 1ull << 30, kFixed = 16 * kMiB, kRow = 64 * 1024;
constexpr int kCtx = 8192;

uint64_t g_room = 0;

// Weights the backend reports (640 MiB of them once optional copies) must not inflate available session VRAM.
int fake_memory(flyx_bmodel*, flyx_memory_info* out) {
  *out = {};
  out->weights = kWeights + 640 * kMiB;
  out->total = kTotal;
  out->free = plan::device_reserve(kTotal, os::gpu_memory_paged()) + g_room;
  return 0;
}

// A position on the GPU takes a row; one in host memory a quarter of one on the GPU (its staging) and a row there.
int fake_size(flyx_bmodel*, const flyx_seq_layout* l, flyx_seq_size* out) {
  const int dev = std::min(l->device_positions, l->max_ctx);
  const uint64_t host = uint64_t(l->max_ctx - dev);
  *out = {};
  out->device = kFixed + uint64_t(dev) * kRow + host * kRow / 4;
  out->host = host * kRow;
  out->device_positions = dev;
  out->strata_from = l->max_ctx;
  return 0;
}

std::vector<int32_t> decode(Engine& e) {
  std::vector<int32_t> tokens;
  std::string err;
  Session s(&e);
  GenerateRequest rq;
  rq.prompt = e.tokenizer().encode("The quick brown fox");
  rq.max_new_tokens = 8;
  rq.ignore_eos = true;
  GenerateResult res;
  TextSink sink = [&](std::string_view, const int32_t* t, int n) {
    tokens.insert(tokens.end(), t, t + n);
    return true;
  };
  const bool ok = s.init(&err) && generate(s, rq, sink, &res, &err) == 0;
  check(ok && tokens.size() == 8, "decode eight tokens: " + err);
  return tokens;
}

void cuda_heads(const std::string& model) {
  EngineOptions o;
  o.backend = "cuda";
  o.max_ctx = 128;
  o.ctx_given = true;
  o.speculative = false;
  {
    Engine e;
    std::string err;
    if (!e.load(model, o, &err)) return check(false, "CUDA load: " + err);
    decode(e);
  }
  for (const char* opts : {"head_cert=0", "head_w12=0"}) {
    o.backend_options = opts;
    Engine e;
    std::string err;
    check(!e.load(model, o, &err) && err.find("unknown option") != std::string::npos,
          std::string("retired ") + opts + " fails as unknown option: " + err);
  }
}

void budget_without_trim(const std::string& model) {
  EngineOptions o;
  o.backend = "cpu_ref";
  std::unique_ptr<os::DynLib> lib;
  const flyx_backend_api* cpu = nullptr;
  flyx_device_info info{};
  std::string err;
  if (!open_backend(o, &lib, &cpu, &info, &err)) return check(false, err);
  flyx_backend_api delegated = *cpu;
  delegated.memory = fake_memory;
  delegated.seq_size = fake_size;
  flyx_test_delegate(&delegated);
  o.backend = "test-host-kv";
  o.max_ctx = kCtx;
  o.ctx_given = true;
  o.speculative = false;
  o.kv_method = "exact";
  o.kv_ram = int64_t(2) << 30;
  Engine e;
  // 528 MiB required, 300 MiB free. The 640 MiB of reported weights beyond the model cannot close this gap.
  g_room = 300 * kMiB;
  const bool loaded = e.load(model, o, &err);
  check(!loaded && !e.bmodel() && err.find("--ctx 8192") != std::string::npos &&
            err.find("session VRAM") != std::string::npos, "reject the shortfall without shrinking: " + err);

  // Include room for the initial placement and workspace alongside the full session.
  g_room = kFixed + kCtx * kRow + 256 * kMiB;
  if (!e.load(model, o, &err)) return check(false, "load with enough room: " + err);
  check(e.kv_layout().max_ctx == kCtx && e.kv_layout().device_positions >= kCtx, "full device context");
  const auto baseline = decode(e);

  g_room = 384 * kMiB;
  o.kv_gpu = 2048;
  Engine limited;
  if (!limited.load(model, o, &err)) return check(false, "load with explicit KV split: " + err);
  check(limited.kv_layout().max_ctx == kCtx && limited.kv_layout().device_positions == o.kv_gpu,
        "respect the explicit GPU limit");
  check(decode(limited) == baseline, "same tokens at both placements");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2) budget_without_trim(argv[1]);
  else if (argc == 3 && std::string_view(argv[2]) == "cuda") cuda_heads(argv[1]);
  else return 2;
  return flyx::test::finish("speed_copies_test");
}
