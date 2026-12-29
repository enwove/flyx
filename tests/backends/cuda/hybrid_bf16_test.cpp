// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cold experts' workers on expert rows held as bfloat16 (hybrid_pool.h, cold_bf16.cpp): a visit's gate|up, stacked
// or stored apart, and its whole pairs through the exact activation, on every instruction set and thread count, bit
// for bit the round kernels' arithmetic written out (bf16_round_ref.h); what the workers refuse; and the scratch and
// rates a load plans with.  No GPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "backends/cuda/kernels/common/situ_exact.h"
#include "backends/cuda/runtime/offload/cold_rates.h"
#include "backends/cuda/runtime/offload/cold_simd.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "tests/backends/cuda/bf16_round_ref.h"
#include "tests/common/check.h"

using namespace flyx;
using cuda::CpuIsa;

namespace {

bool same_bits(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

// A mailbox in this process's memory, rung as a round's kernel rings it.
class Mailbox {
 public:
  Mailbox(int K, int N) {
    cuda::HybridMailbox layout{};
    const size_t bytes = cuda::hybrid_mailbox_layout(K, N, &layout);
    raw_.assign(bytes + 64, 0);
    box_ = reinterpret_cast<cuda::HybridMailbox*>((reinterpret_cast<uintptr_t>(raw_.data()) + 63u) & ~uintptr_t(63u));
    *box_ = layout;
  }
  cuda::HybridMailbox* operator->() const { return box_; }
  cuda::HybridMailbox* get() const { return box_; }
  // Whether the workers computed the visit (false: refused).
  bool ring() {
    gen_ = cuda::hybrid_next_gen(gen_);
    std::atomic_thread_fence(std::memory_order_release);
    box_->doorbell = gen_;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (box_->ticket != gen_ && box_->ticket != (gen_ | cuda::kHybridRefused)) {
      if (std::chrono::steady_clock::now() > deadline) {
        test::check(false, "the workers answer a visit within 30 s");
        return false;
      }
      std::this_thread::yield();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return box_->ticket == gen_;
  }

 private:
  std::vector<uint8_t> raw_;
  cuda::HybridMailbox* box_ = nullptr;
  uint32_t gen_ = 0;
};

// Three experts' rows: gate|up [2 I, K] (gate's rows, then up's) and down [H, I], with gains that are no powers of two.
struct Experts {
  static constexpr int kExperts = 3;
  int K, I, H;
  std::vector<uint16_t> gate_up, down;
  float gain[kExperts] = {0.7f, 1.f, -1.3f}, up_gain[kExperts] = {1.1f, 0.6f, 1.f};
  float down_gain[kExperts] = {0.9f, 1.f, 1.7f};

  Experts(int K_, int I_, int H_, std::mt19937& rng) : K(K_), I(I_), H(H_) {
    std::normal_distribution<float> d(0.f, 1.f);
    gate_up.resize(size_t(kExperts) * 2 * I * K);
    down.resize(size_t(kExperts) * H * I);
    for (auto& v : gate_up) v = test::float_to_bf16_bits(d(rng) / std::sqrt(float(K)));
    for (auto& v : down) v = test::float_to_bf16_bits(d(rng) / std::sqrt(float(I)));
  }
  const uint16_t* gate_row(int e, int c) const { return gate_up.data() + (size_t(e) * 2 * I + c) * K; }
  const uint16_t* down_row(int e, int c) const { return down.data() + (size_t(e) * H + c) * I; }
};

struct Kind {
  bool apart = false;                   // gate and up stored apart, each with its gain
  bool whole = false;                   // down too
  float beta = 0.f, linear_beta = 0.f;  // SiTU's (0: SwiGLU's)
};

// A visit of `rows` round rows whose expert e takes the rows r with (r + e) % 2 == 0 or e == 1, against the reference.
void visit(cuda::HybridPool& pool, Mailbox& box, const Experts& ex, const std::vector<float>& x, int rows,
           const Kind& k, const std::string& what) {
  const int N = 2 * ex.I;
  std::memcpy(box->x(), x.data(), size_t(rows) * ex.K * sizeof(float));
  box->dtype = cuda::kColdBf16Rows;
  box->up_dtype = k.apart ? cuda::kColdBf16Rows : 0;
  box->K = ex.K;
  box->N = N;
  box->active_rows = rows;
  box->work_kind = 0;
  box->down_dtype = k.whole ? cuda::kColdBf16Rows : 0;
  box->down_N = k.whole ? ex.H : 0;
  box->I = k.whole ? ex.I : 0;
  box->situ_beta = k.beta;
  box->situ_linear_beta = k.linear_beta;
  int jobs = 0, pairs = 0;
  std::vector<std::pair<int, int>> pair_of;  // a pair's expert and round row
  for (int e = 0; e < Experts::kExperts; ++e) {
    cuda::HybridJob job{};
    for (int r = 0; r < rows; ++r) {
      if (e != 1 && (r + e) % 2) continue;
      job.x_rows[job.rows] = r;
      job.out_rows[job.rows++] = pairs++;
      pair_of.push_back({e, r});
    }
    if (!job.rows) continue;
    job.payload = reinterpret_cast<uintptr_t>(ex.gate_row(e, 0));
    job.gain = ex.gain[e];
    if (k.apart) {
      job.up_payload = reinterpret_cast<uintptr_t>(ex.gate_row(e, ex.I));
      job.up_gain = ex.up_gain[e];
    }
    if (k.whole) {
      job.down_payload = reinterpret_cast<uintptr_t>(ex.down_row(e, 0));
      job.down_gain = ex.down_gain[e];
    }
    box->job[jobs++] = job;
  }
  box->jobs = jobs;
  std::fill_n(box->out(), size_t(pairs) * box->ld_out, -7.f);
  pool.wake();
  if (!box.ring()) return test::check(false, what + ": taken by the workers");
  bool same = true;
  std::vector<float> gu(2 * size_t(ex.I)), act(gu.size() / 2);
  for (int q = 0; q < pairs; ++q) {
    const auto [e, r] = pair_of[size_t(q)];
    const float* in = x.data() + size_t(r) * ex.K;
    const float* got = box->out() + size_t(q) * box->ld_out;
    for (int c = 0; c < N; ++c)
      gu[size_t(c)] =
          test::bf16_round_dot(ex.gate_row(e, c), in, ex.K, k.apart && c >= ex.I ? ex.up_gain[e] : ex.gain[e]);
    if (!k.whole) {
      for (int c = 0; c < N; ++c) same = same && same_bits(got[c], gu[size_t(c)]);
      continue;
    }
    for (int c = 0; c < ex.I; ++c)
      act[size_t(c)] = cuda::situ_exact::situ(gu[size_t(c)], gu[size_t(ex.I + c)], k.beta, k.linear_beta);
    for (int c = 0; c < ex.H; ++c)
      same = same && same_bits(got[c], test::bf16_round_dot(ex.down_row(e, c), act.data(), ex.I, ex.down_gain[e]));
  }
  test::check(same, what + " = the round kernels' bits");
}

void visits() {
  std::mt19937 rng(2911);
  std::normal_distribution<float> normal(0.f, 1.f);
  struct Shape {
    int K, I, H;
  };
  // Whole blocks of 256, blocks' parts (the packed tail), and widths narrower than a chunk's columns.
  for (const Shape s : {Shape{32, 32, 32}, Shape{96, 160, 96}, Shape{256, 512, 256}, Shape{416, 288, 416},
                        Shape{1024, 768, 1024}}) {
    const Experts ex(s.K, s.I, s.H, rng);
    std::vector<float> x(size_t(cuda::kHybridMaxRows) * s.K);
    for (auto& v : x) v = normal(rng);
    for (const CpuIsa isa : {CpuIsa::scalar, CpuIsa::avx2, CpuIsa::avx512})
      for (const int threads : {1, 3}) {
        cuda::HybridPool pool(threads, isa);
        pool.register_readable_slab(reinterpret_cast<const uint8_t*>(ex.gate_up.data()), ex.gate_up.size() * 2);
        pool.register_readable_slab(reinterpret_cast<const uint8_t*>(ex.down.data()), ex.down.size() * 2);
        Mailbox box(s.K, std::max(2 * s.I, s.H));
        pool.add(box.get());
        const std::string at = "bf16 K=" + std::to_string(s.K) + " I=" + std::to_string(s.I) + " ISA " +
                               std::to_string(int(isa)) + " threads " + std::to_string(threads);
        for (const int rows : {1, 2, 5, 16}) {
          const std::string of = at + " rows " + std::to_string(rows);
          visit(pool, box, ex, x, rows, {}, of + ": gate|up");
          visit(pool, box, ex, x, rows, {true}, of + ": gate and up apart");
          visit(pool, box, ex, x, rows, {false, true}, of + ": whole pairs (SwiGLU)");
          visit(pool, box, ex, x, rows, {true, true, 6.f, 8.f}, of + ": whole pairs, apart (SiTU)");
        }
        pool.remove(box.get());
      }
  }
}

// The visits no kernel of the workers takes: bf16 rows beside another format's, a width of no whole 32, rows the pool
// was not told it may read.
void refusals() {
  std::mt19937 rng(17);
  constexpr int K = 256, I = 256, H = 256;
  const Experts ex(K, I, H, rng);
  cuda::HybridPool pool(2, CpuIsa::avx512);
  pool.register_readable_slab(reinterpret_cast<const uint8_t*>(ex.gate_up.data()), ex.gate_up.size() * 2);
  pool.register_readable_slab(reinterpret_cast<const uint8_t*>(ex.down.data()), ex.down.size() * 2 - 2);
  Mailbox box(K, 2 * I);
  pool.add(box.get());
  const auto ring = [&](int dtype, int up, int down, int width, int e) {
    std::fill_n(reinterpret_cast<float*>(box->x()), K, 0.5f);
    box->dtype = dtype;
    box->up_dtype = up;
    box->K = width;
    box->N = 2 * I;
    box->active_rows = 1;
    box->work_kind = 0;
    box->down_dtype = down;
    box->down_N = down ? H : 0;
    box->I = down ? I : 0;
    box->situ_beta = box->situ_linear_beta = 0.f;
    cuda::HybridJob job{};
    job.payload = reinterpret_cast<uintptr_t>(ex.gate_row(e, 0));
    job.scales = job.payload;
    job.up_payload = up ? reinterpret_cast<uintptr_t>(ex.gate_row(e, I)) : 0;
    job.up_scales = job.up_payload;
    job.down_payload = down ? reinterpret_cast<uintptr_t>(ex.down_row(e, 0)) : 0;
    job.down_scales = job.down_payload;
    job.rows = 1;
    box->job[0] = job;
    box->jobs = 1;
    pool.wake();
    return box.ring();
  };
  constexpr int kBf16 = cuda::kColdBf16Rows, kQ8 = FLYX_DT_GGML_Q8_0, kVec = FLYX_DT_NVFP4;
  test::check(ring(kBf16, 0, kBf16, K, 0), "a whole pair of bf16 rows is taken");
  test::check(!ring(kBf16, 0, kBf16, K, 2), "bf16 down rows past what the pool may read are refused");
  test::check(!ring(kBf16, 0, kQ8, K, 0), "a down of 8-bit blocks after a gate|up of bf16 rows is refused");
  test::check(!ring(kQ8, 0, kBf16, K, 0), "a down of bf16 rows after a gate|up of 8-bit blocks is refused");
  test::check(!ring(kBf16, kQ8, 0, K, 0), "bf16 gate rows beside 8-bit up blocks are refused");
  test::check(!ring(kBf16, kVec, 0, K, 0), "bf16 gate rows beside a vector round's NVFP4 up are refused");
  test::check(!ring(kBf16, 0, 0, 240, 0), "bf16 rows of no whole 32 values are refused");
  pool.remove(box.get());
}

// The scratch a load reserves: as many bytes as it counted, and enough that no visit of those shapes allocates.
void scratch() {
  std::mt19937 rng(5);
  constexpr int K = 416, I = 288, H = 416;  // inputs and activations packed into whole blocks: more than their values
  const Experts ex(K, I, H, rng);
  cuda::HybridPool pool(2, CpuIsa::avx512);
  pool.register_readable_slab(reinterpret_cast<const uint8_t*>(ex.gate_up.data()), ex.gate_up.size() * 2);
  pool.register_readable_slab(reinterpret_cast<const uint8_t*>(ex.down.data()), ex.down.size() * 2);
  cuda::HybridScratchShape shape;
  shape.max_K = K;
  shape.need_f32 = shape.bf16 = true;
  shape.max_down_I = I;
  test::check(pool.reserve_scratch(shape) && pool.scratch_bytes() == cuda::hybrid_scratch_bytes(shape, pool.threads()),
              "bf16 scratch: the bytes the load counts");
  Mailbox box(K, std::max(2 * I, H));
  pool.add(box.get());
  std::vector<float> x(size_t(cuda::kHybridMaxRows) * K, 0.25f);
  cuda::HybridPool::fail_scratch_for_test.store(true, std::memory_order_relaxed);
  visit(pool, box, ex, x, cuda::kHybridMaxRows, {false, true},
        "a reserved pool's widest bf16 visit, allocating nothing");
  cuda::HybridPool::fail_scratch_for_test.store(false, std::memory_order_relaxed);
  pool.remove(box.get());
}

void rates() {
  for (const CpuIsa isa : {CpuIsa::scalar, CpuIsa::avx512}) {
    const cuda::Q4KPanelRates r = cuda::measure_cold_bf16_rates(2, isa, size_t(4) << 20);
    test::check(r.bw_gbs > 0.0 && std::isfinite(r.bw_gbs) && r.gflops > 0.0 && std::isfinite(r.gflops),
                "measure_cold_bf16_rates: a rate with one row and with 8 (ISA " + std::to_string(int(isa)) + ")");
  }
}

}  // namespace

int main() {
  visits();
  refusals();
  scratch();
  rates();
  return test::finish("hybrid_bf16");
}
