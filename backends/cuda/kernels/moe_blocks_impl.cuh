// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The sparse MoE GEMMs of GGML blocks (MoeBlockOps): which kernel a call runs.  Included by the translation units of
// the type groups (moe_blocks_<group>.cu).
//   * moe_blocks_dp4a.cuh: rounds on 8-bit inputs, without tensor cores.
//   * moe_blocks_mma.cuh: wide rounds and prompt passes, with them; moe_blocks_mmq_fast.cuh: passes on four types.
//   * moe_blocks_exact.cuh: 16-bit inputs.
#pragma once

#include <stdexcept>
#include <string>
#include <type_traits>

#include "backends/cuda/kernels/common/launch.h"
#include "backends/cuda/kernels/gemm_blocks_types.cuh"
#include "backends/cuda/kernels/launchers/moe.cuh"
#include "backends/cuda/kernels/launchers/options.cuh"
#include "backends/cuda/kernels/moe_blocks_dp4a.cuh"
#include "backends/cuda/kernels/moe_blocks_exact.cuh"
#include "backends/cuda/kernels/moe_blocks_mma.cuh"
#include "backends/cuda/kernels/moe_blocks_mmq_fast.cuh"
#include "backends/cuda/kernels/moe_blocks_ops.h"

namespace flyx::cuda {
namespace {

// run(std::bool_constant<own>): an expert kernel's launch, own for the instances that read a MoeAct or down biases
// (the clamped SwiGLU and expert biases, gpt-oss's), which MXFP4 blocks alone compile (bind.cpp refuses them on the
// other types).
template <class F, class Run>
void moe_blocks_own(bool own, const char* what, Run&& run) {
  if (!own) return run(std::false_type{});
  if constexpr (std::is_same_v<F, FMXFP4>) run(std::true_type{});
  else throw std::logic_error(std::string(what) + ": the clamped SwiGLU and expert biases on MXFP4 blocks alone");
}

// A projection (DOWN, else gate|up: activated, `fuse`, or raw) of rows staged in 8 bits into `out`.  own: of the
// instances above.
template <class F, bool DOWN>
void launch_q8(MoeQ8Call a, int rows, int top_k, bool fuse, bool own, const MoeBlockRun& run, const Launch& L,
               float* out, int ld_out, bf16* out16 = nullptr) {
  const auto activated = [&](auto&& launch) {  // launch(FUSED, MACT)
    if constexpr (DOWN) {
      launch(std::false_type{}, std::false_type{});
    } else {
      if (fuse) moe_blocks_own<F>(own, "moe_gate_up", [&](auto o) { launch(std::true_type{}, o); });
      else launch(std::false_type{}, std::false_type{});
    }
  };
  if (run.mma == kMmqRows) {  // a prompt pass's chunk, one of a single row too (moe_mma_rows)
    // Raw columns: the matrix's as two halves a warp computes side by side; each column the same sum either way.
    if (!DOWN && !fuse) a.cols = (a.w.N + 1) / 2;
    if constexpr (kMoeFastType<F>) {
      if (!own && moe_mmq_fast_takes<F>(a, L))
        return launch_mmq_fast<F, DOWN ? MoeFastOut::down : MoeFastOut::gate_up>(a, run.max_tiles, fuse, L, out,
                                                                                 ld_out);
    }
    if constexpr (moe_mmq_type(F::kDtype))
      activated([&](auto, auto mact) {
        launch_mmq_q8<F, DOWN, decltype(mact)::value>(a, run.max_tiles, fuse, L.st, out, ld_out);
      });
    else
      throw std::logic_error("moe: no prompt kernel for this block type");
  } else if (rows > 1 && run.mma) {
    activated([&](auto fused, auto mact) {
      launch_mma_q8<F, decltype(fused)::value, decltype(mact)::value>(a, run.mma, run.max_tiles, L.st, out, ld_out);
    });
  } else {
    activated([&](auto fused, auto mact) {
      launch_dp4a_q8<F, decltype(fused)::value, DOWN, decltype(mact)::value>(a, rows, top_k, run, L, out, ld_out,
                                                                            out16);
    });
  }
}

template <class F>
void moe_blocks_gu(const MoeGateUp& p, const MoeScratch* sc, const MoeBlockRun& run, const Launch& L) {
  // The fused activation gpt-oss's (launchers/moe.cuh moe_act_base): the kernels' instances of their own.
  const bool own = p.fuse_act && !moe_act_base(p.act);
  const bool q8 = p.W.blk.q8 && sc && sc->q8_a && sc->q8_capacity() >= size_t(p.rows) * size_t(p.K) &&
                  (p.rows == 1 || (sc->tasks && run.max_tiles > 0));
  // Only the dp4a kernels that apply the activation write it in bf16: a round's, which moe_round_q8 promises.
  if (p.out16 && !(p.fuse_act && q8 && !run.mma))
    throw std::logic_error("moe_gate_up: bf16 activations asked of a kernel that writes float32");
  if (q8)
    return launch_q8<F, false>(moe_call(moe_q8_rows(*sc), p, sc, p.fuse_act && run.exact_situ), p.rows, p.top_k,
                               p.fuse_act, own, run, L, p.out, p.ld_out, p.out16);
  if (p.W.blk.q8) throw std::logic_error("moe_gate_up: Q8 block experts require Q8 staging scratch");
  if (p.up()) throw std::logic_error("moe_gate_up: a separate up on blocks that take 16-bit inputs");
  const MoeExactCall a = moe_call(MoeExactRows{p.x, p.ldx}, p, sc, false);
  if (p.fuse_act)
    moe_blocks_own<F>(own, "moe_gate_up", [&](auto o) {
      launch_exact<F, true, decltype(o)::value>(a, p.rows, p.top_k, run.max_tiles, L.st, p.out, p.ld_out);
    });
  else
    launch_exact<F, false>(a, p.rows, p.top_k, run.max_tiles, L.st, p.out, p.ld_out);
}

template <class F>
bool moe_blocks_down(const MoeDown& p, const MoeScratch* sc, const MoeBlockRun& run, const Launch& L) {
  const bool tasks = sc && sc->tasks && run.max_tiles > 0;
  const bool q8 = p.W.blk.q8 && sc && sc->q8_a && sc->down_buf && (p.rows == 1 || tasks) &&
                  sc->q8_capacity() >= size_t(p.rows) * size_t(p.top_k) * size_t(p.K);
  if (sc && sc->down16) {  // option moe_pairs_f16
    if constexpr (kMoeFastType<F>) {
      const MoeQ8Call a = moe_call(moe_q8_rows(*sc), p, sc);
      if (q8 && tasks && run.mma == kMmqRows && moe_mmq_fast_takes<F>(a, L)) {
        launch_mmq_fast<F, MoeFastOut::down16>(a, run.max_tiles, false, L, reinterpret_cast<float*>(sc->down16), p.H);
        return true;
      }
    }
    throw std::logic_error("moe_pairs_f16: a prompt pass's down GEMM on blocks that cannot write binary16 pairs");
  }
  if (q8) {
    launch_q8<F, true>(moe_call(moe_q8_rows(*sc), p, sc), p.rows, p.top_k, false, false, run, L, sc->down_buf, p.H);
    return true;
  }
  if (p.W.blk.q8) throw std::logic_error("moe_down: Q8 block experts require Q8 staging scratch");
  const MoeExactCall a = moe_call(MoeExactRows{p.act, p.ld_act}, p, sc);
  if (sc && sc->down_buf && (p.defer_reduce || p.bank.first >= 0 || (p.rows > 1 && tasks))) {
    launch_exact<F, false>(a, p.rows, p.top_k, run.max_tiles, L.st, sc->down_buf, p.H);
    return true;
  }
  k_moe_blocks_exact_sum<F><<<dim3(ceil_div(p.H, kMoeExactWarps), p.rows), kMoeExactThreads, 0, L.st>>>(
      a, p.ew, p.top_k, p.bias, p.out, p.ld_out, p.accumulate);
  return false;
}

template <class F>
const MoeBlockOps* moe_block_ops_one() {
  void (*finish)(const HybridFinish&, bool, int, cudaStream_t) = nullptr;
  void (*finish_down)(const HybridFinish&, int, cudaStream_t) = nullptr;
  MoeBlockOps::GateUp *gu_q8out = nullptr, *gu_mmq_q8out = nullptr;
  if constexpr (moe_hybrid_type(F::kDtype)) finish = &moe_blocks_hybrid_finish<F>;
  if constexpr (moe_hybrid_down_type(F::kDtype)) finish_down = &moe_blocks_hybrid_finish_down<F>;
  if constexpr (kMoeQ8OutType<F>) gu_q8out = &launch_dp4a_q8out<F>;
  if constexpr (kMoeFastType<F>) gu_mmq_q8out = &moe_blocks_gu_mmq_q8out<F>;
  static const MoeBlockOps ops{F::kFlatRun != 0, moe_mmq_type(F::kDtype), &moe_blocks_gu<F>, &moe_blocks_down<F>,
                               finish, finish_down, false, &moe_wide_rows<F>, gu_q8out, gu_mmq_q8out};
  return &ops;
}

template <class... Fs>
const MoeBlockOps* moe_block_ops_of(int dtype) {
  const MoeBlockOps* found = nullptr;
  ((found = !found && dtype == Fs::kDtype ? moe_block_ops_one<Fs>() : found), ...);
  return found;
}

}  // namespace
}  // namespace flyx::cuda
