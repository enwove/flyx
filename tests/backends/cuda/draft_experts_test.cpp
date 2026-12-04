// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Draft-only experts (backends/cuda/loader/draft_experts.h) on a description made here, no GPU: an MTP layer's routed
// experts (Q5_K) beside a target MoE layer's.  Only the MTP layer's are chosen, at the asked type and only where it
// is fewer bits; an estimate's views size them (the file's data, the new type's bytes), an open's hold blocks that
// decode near the file's values, filled on worker threads beside the open (join waits for them) with the same bits as
// the serial path and on any number of threads, released after bind with the views kept; auto holds them so only
// where the load sheds experts.
#include <climits>
#include <cmath>
#include <cstring>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

#include "backends/cuda/loader/draft_experts.h"
#include "backends/cuda/runtime/offload/expert_profile.h"
#include "ops/dtype/ggml.h"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::cuda;
using flyx::test::check;

namespace {

constexpr int kE = 4, kH = 256, kI = 256;

// Q5_K blocks of plausible weights: small binary16 scales, random codes and 6-bit group scales.
std::vector<uint8_t> q5k(size_t blocks, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> b(blocks * 176);
  for (auto& v : b) v = uint8_t(rng());
  for (size_t i = 0; i < blocks; ++i) {
    const uint16_t d = ops::float_to_f16_bits(0.0005f), dmin = ops::float_to_f16_bits(0.0004f);
    std::memcpy(&b[i * 176], &d, 2);
    std::memcpy(&b[i * 176 + 2], &dmin, 2);
  }
  return b;
}

struct Desc {
  std::vector<std::vector<uint8_t>> data;
  std::vector<flyx_tensor_view> views;
  std::vector<flyx_weight> weights;
  std::vector<flyx_block> blocks;
  flyx_model_desc d{};
  // weights: 0..2 the target layer's gate, up, down; 3..5 the MTP layer's; 6, 7 the routers
  Desc(int mtp_dtype = FLYX_DT_GGML_Q5_K) {
    views.resize(8);
    data.resize(8);
    for (int w = 0; w < 6; ++w) {
      const bool down = w % 3 == 2;
      const int dtype = w >= 3 ? mtp_dtype : FLYX_DT_GGML_Q5_K;
      const size_t rows = size_t(kE) * (down ? kH : kI), K = down ? kI : kH;
      data[w] = q5k(rows * K / 256, 11 + uint32_t(w));
      if (dtype != FLYX_DT_GGML_Q5_K) data[w].resize(rows * K / 256 * size_t(flyx_block_bytes(dtype)));
      flyx_tensor_view& v = views[w];
      v.name = "experts";
      v.dtype = dtype;
      v.ndim = 3;
      v.shape[0] = kE, v.shape[1] = int64_t(down ? kH : kI), v.shape[2] = int64_t(K);
      v.data = data[w].data();
      v.nbytes = data[w].size();
    }
    for (int w = 6; w < 8; ++w) {
      data[w].assign(size_t(kE) * kH * 4, 0);
      views[w].name = "router";
      views[w].dtype = FLYX_DT_F32;
      views[w].ndim = 2;
      views[w].shape[0] = kE, views[w].shape[1] = kH;
      views[w].data = data[w].data();
      views[w].nbytes = data[w].size();
    }
    for (auto& v : views) weights.push_back(flyx_weight{&v, nullptr, nullptr, FLYX_ACT_Q8, 0});
    auto moe = [&](int first, int router) {
      flyx_block b{};
      b.kind = FLYX_BLOCK_MOE;
      b.moe.hidden = kH, b.moe.inter = kI, b.moe.n_experts = kE, b.moe.top_k = 2;
      b.moe.separate_gate_up = 1;
      b.moe.gate = first, b.moe.up = first + 1, b.moe.down = first + 2, b.moe.gate_up = -1;
      b.moe.router = router;
      return b;
    };
    blocks.push_back(moe(0, 6));  // 0: the target's
    blocks.push_back(moe(3, 7));  // 1: the MTP layer's
    flyx_block mtp{};
    mtp.kind = FLYX_BLOCK_MTP;
    mtp.mtp.embed = mtp.mtp.head = mtp.mtp.attn = -1;
    mtp.mtp.mlp = 1;
    blocks.push_back(mtp);
    d.hidden = kH;
    d.n_weights = int(weights.size());
    d.weights = weights.data();
    d.n_blocks = int(blocks.size());
    d.blocks = blocks.data();
  }
};

BackendOptions with(int draft_experts, int gpu_experts = INT_MAX) {
  BackendOptions o{};
  o.draft_experts = draft_experts;
  o.gpu_experts = gpu_experts;
  return o;
}

}  // namespace

int main() {
  const Desc s;
  const flyx_model_desc& d = s.d;
  check((draft_expert_weights(d, FLYX_DT_GGML_Q4_K) == std::vector<int>{3, 4, 5}),
        "the MTP layer's experts are chosen, the target layer's not");
  check(draft_expert_weights(d, FLYX_DT_GGML_Q5_K).empty(), "a type that is not written: none");

  // auto: as stored where every expert stays on the GPU, the measured type where the load sheds some
  check(draft_expert_dtype(d, with(-1)) == 0, "auto with every expert resident: as stored");
  check(draft_expert_dtype(d, with(-1, 2)) == kDraftExpertsAutoType, "auto beside a split: the measured type");
  check(draft_expert_dtype(d, with(0, 2)) == 0, "exact: as stored");
  DraftExperts none;
  check(!draft_experts(d, with(0, 2), true, &none) && none.tensors == 0, "exact: nothing held");

  for (int dtype : {FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_IQ4_XS}) {
    const std::string name = dtype == FLYX_DT_GGML_Q4_K ? "Q4_K" : "IQ4_XS";
    DraftExperts sized, held, again;
    check(draft_experts(d, with(dtype), false, &sized), name + ": an estimate's views");
    check(sized.tensors == 3 && sized.dtype == dtype && sized.bytes.empty(), name + ": three tensors, sized only");
    check(sized.desc.weights == sized.weights.data() && sized.desc.n_weights == d.n_weights &&
              sized.desc.blocks == d.blocks,
          name + ": the description is the file's but for the weights");
    uint64_t want = 0;
    bool views_ok = true;
    for (int w = 3; w < 6; ++w) {
      const flyx_tensor_view& v = *sized.desc.weights[w].t;
      const size_t blocks = size_t(v.shape[0] * v.shape[1] * v.shape[2]) / 256;
      views_ok = views_ok && v.dtype == dtype && v.nbytes == blocks * size_t(flyx_block_bytes(dtype)) &&
                 v.data == d.weights[w].t->data && !v.read_at && v.ndim == 3;
      want += blocks * size_t(flyx_block_bytes(dtype));
    }
    check(views_ok && sized.held_bytes == want && sized.file_bytes == s.views[3].nbytes * 3,
          name + ": views of the new type and size (" + std::to_string(sized.held_bytes) + " bytes)");
    bool others = true;
    for (int w : {0, 1, 2, 6, 7}) others = others && sized.desc.weights[w].t == d.weights[w].t;
    check(others, name + ": the target's weights and the routers untouched");

    check(draft_experts(d, with(dtype), true, &held) && draft_experts(d, with(dtype), true, &again),
          name + ": an open's blocks (filled beside the open)");
    held.join();  // what bind's Pass 2 does before it reads the blocks
    again.join();
    bool same = held.bytes.size() == 3;
    for (size_t i = 0; same && i < 3; ++i) {
      std::vector<uint8_t> serial(held.bytes[i].size());
      requantize(*d.weights[3 + i].t, dtype, serial.data(), 1);
      same = serial == held.bytes[i] && held.bytes[i] == again.bytes[i];
    }
    check(same, name + ": the same bits as the serial path, and each time (rows on several threads)");
    double err = 0, ref = 0;
    for (int w = 3; w < 6; ++w) {
      const flyx_tensor_view& v = *held.desc.weights[w].t;
      const flyx_tensor_view& f = *d.weights[w].t;
      const size_t n = size_t(v.shape[0] * v.shape[1] * v.shape[2]);
      for (size_t i = 0; i < n; i += 7) {
        const double a = ops::ggml::value(f.dtype, static_cast<const uint8_t*>(f.data), i);
        const double b = ops::ggml::value(v.dtype, static_cast<const uint8_t*>(v.data), i);
        err += (a - b) * (a - b), ref += a * a;
      }
    }
    std::printf("%s: relative RMS error against the file's values %.4f\n", name.c_str(), std::sqrt(err / ref));
    check(std::sqrt(err / ref) < 0.12, name + ": the blocks decode near the file's values");
  }

  // The fingerprints that name a model's expert profiles read the file's views in place of held ones, while those live.
  {
    const flyx_tensor_view* file = d.weights[3].t;
    const uint64_t want = fingerprint_tensor(kFingerprintSeed, file, false);
    DraftExperts sized, held;
    draft_experts(d, with(FLYX_DT_GGML_IQ4_XS), false, &sized);
    draft_experts(d, with(FLYX_DT_GGML_IQ4_XS), true, &held);
    check(fingerprint_tensor(kFingerprintSeed, sized.desc.weights[3].t, false) == want &&
              fingerprint_tensor(kFingerprintSeed, held.desc.weights[3].t, false) == want,
          "an estimate's and an open's views fingerprint as the file's");
    const flyx_tensor_view copy = *held.desc.weights[3].t;
    check(fingerprint_tensor(kFingerprintSeed, &copy, false) != want, "another view of the new type does not");

    // After bind the open releases the blocks (open_model): the views lose their data, keep their type and size,
    // and still fingerprint as the file's.
    held.join();  // release reads no block while a fill writes one
    const uint64_t freed = held.release_blocks();
    bool released = freed == held.held_bytes;
    for (int w = 3; w < 6; ++w) {
      const flyx_tensor_view& v = *held.desc.weights[w].t;
      released = released && !v.data && v.dtype == FLYX_DT_GGML_IQ4_XS && v.nbytes > 0;
    }
    for (const auto& b : held.bytes) released = released && b.empty() && b.capacity() == 0;
    check(released, "release_blocks frees every block (" + std::to_string(freed) + " bytes) and clears the views");
    check(fingerprint_tensor(kFingerprintSeed, held.desc.weights[3].t, false) == want,
          "a released view still fingerprints as the file's");
    check(held.release_blocks() == 0, "a second release frees nothing");
  }

  // The rows on any number of threads (shared out by a counter, so a thread that never starts leaves its rows to the
  // others): the same bits; an error in a row comes back as an exception once every thread has joined.
  {
    const flyx_tensor_view& src = *d.weights[3].t;
    const size_t bytes = size_t(src.shape[0] * src.shape[1] * src.shape[2]) / 256 * 144;
    std::vector<uint8_t> one(bytes), three(bytes), many(bytes);
    requantize(src, FLYX_DT_GGML_Q4_K, one.data(), 1);
    requantize(src, FLYX_DT_GGML_Q4_K, three.data(), 3);
    requantize(src, FLYX_DT_GGML_Q4_K, many.data(), 64);  // 1024 rows: 3 threads split them unevenly, 64 finely
    check(one == three && one == many, "requantize: the same bits on 1, 3 and 64 threads");
    bool threw = false;
    try {
      requantize(src, FLYX_DT_GGML_Q5_K, one.data(), 4);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "requantize: a type it does not write is refused");
    flyx_tensor_view f32 = src;
    f32.dtype = FLYX_DT_F32;
    threw = false;
    try {
      requantize(f32, FLYX_DT_GGML_Q4_K, one.data(), 4);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    check(threw, "requantize: rows not of a GGML block type are refused");
    // Rows too wide for a worker's float buffer (2^50 values): every thread's allocation fails, none reads a byte.
    flyx_tensor_view wide = src;
    wide.shape[0] = 1, wide.shape[1] = 4, wide.shape[2] = int64_t(1) << 50;
    threw = false;
    try {
      requantize(wide, FLYX_DT_GGML_Q4_K, one.data(), 4);
    } catch (const std::bad_alloc&) {
      threw = true;
    } catch (const std::length_error&) {
      threw = true;
    }
    check(threw, "requantize: a worker's error is rethrown after the threads join, not std::terminate");
  }

  // The rows' decode a block at a time is the float64 reference's value rounded once to float.
  for (int dtype : {FLYX_DT_GGML_Q4_K, FLYX_DT_GGML_Q5_K, FLYX_DT_GGML_Q6_K, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_IQ4_XS}) {
    const size_t K = 1024, bytes = K / size_t(flyx_block_values(dtype)) * size_t(flyx_block_bytes(dtype));
    std::mt19937 rng(uint32_t(dtype) * 7919u);
    std::vector<uint8_t> row(bytes);
    for (auto& v : row) v = uint8_t(rng());
    // finite binary16 scales where each type keeps them
    const size_t per = size_t(flyx_block_bytes(dtype));
    for (size_t b = 0; b < bytes / per; ++b) {
      uint8_t* p = row.data() + b * per;
      const uint16_t h = ops::float_to_f16_bits(0.001f * float(1 + b % 5));
      const size_t at = dtype == FLYX_DT_GGML_Q6_K ? 208 : 0;
      std::memcpy(p + at, &h, 2);
      if (dtype == FLYX_DT_GGML_Q4_K || dtype == FLYX_DT_GGML_Q5_K) std::memcpy(p + 2, &h, 2);
    }
    std::vector<float> got(K);
    decode_row(dtype, row.data(), K, got.data());
    bool equal = true;
    for (size_t k = 0; k < K; ++k) equal = equal && got[k] == float(ops::ggml::value(dtype, row.data(), k));
    check(equal, "decode_row of dtype " + std::to_string(dtype) + " == the float64 reference rounded to float");
  }

  // Experts stored in as few bits or fewer keep them.
  const Desc q4(FLYX_DT_GGML_Q4_K);
  check(draft_expert_weights(q4.d, FLYX_DT_GGML_Q4_K).empty(), "Q4_K experts are not held as Q4_K again");
  check(draft_expert_weights(q4.d, FLYX_DT_GGML_IQ4_XS).size() == 3, "Q4_K experts held as IQ4_XS (fewer bits)");
  return flyx::test::finish("draft_experts_test");
}
