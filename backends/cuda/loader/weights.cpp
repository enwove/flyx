// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Weights onto the device, and the NVFP4 and Q8_0 copies drafting reads.
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/loader/paged_group_layout.h"

#include "backends/cuda/runtime/row_pool.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <span>

#include "backends/cuda/loader/exact_bf16.h"
#include "backends/cuda/runtime/offload/layer_ring.h"

namespace flyx::cuda {

uint16_t float_to_bf16(float f) { return ops::bf16_bits(f); }

// ---- weights -------------------------------------------------------------------------------
// Drafts never reach the output (the target verifies each one), so the
// weights only drafting reads are quantized on the fly during bind() via
// WeightLoader::lin_stack_quant (streaming through a 32 MiB device staging
// pair so load peak VRAM stays flat):
// * Draft logits (each MTP step, the DFlash2 block) read the whole head, ~2 ms
//   in bf16 for Qwen3.5's 248K x 2560: a 1-bit SignHead or NVFP4 copy (the
//   target keeps its own).
// * The MTP layer (projections and fc) runs only for drafts and their context.
// * A block drafter (DFlash2's block, DSpine's) defaults to target-matched
//   precision when VRAM allows (NVFP4 beside NVFP4, Q8_0 beside GGUF, beside a
//   float target as the model asks) and drops to NVFP4 when
//   VRAM is tight.
// Option draft_weights=auto|nvfp4|q8|exact selects the policy.
void rows_to_bf16(const float* x, int ldx, int rows, int K, bf16* out, cudaStream_t st);

BlockMat block_mat(const uint8_t* data, const uint16_t* scales, int dtype, int rows, int activations) {
  BlockMat b{data, scales, dtype, rows};
  b.q8 = activations == FLYX_ACT_Q8 || activations == FLYX_ACT_MXFP8_Q8;  // the latter's rounds
  b.bf16 = activations == FLYX_ACT_BF16;
  b.mxfp8 = activations == FLYX_ACT_MXFP8;
  b.mxfp8_q8 = activations == FLYX_ACT_MXFP8_Q8;
  return b;
}

namespace {

// Gives back the certified head's copy (what of it was allocated: null fields were not).  Only the certified head's:
// the copy option head_fp8 reads changes the logits and is the user's choice.
void release_cert(flyx_bmodel* m, HeadBlock* h) {
  if (h->w8) m->release(h->w8, size_t(h->vocab) * h->hidden);
  if (h->rs8) m->release(h->rs8, size_t(h->vocab) * sizeof(float));
  if (h->cert) m->release(h->cert, size_t(h->vocab) * 2 * sizeof(float));
  h->w8 = nullptr, h->rs8 = nullptr, h->cert = nullptr;
}

// What release_cert() gives back.
size_t cert_bytes(const HeadBlock& h) {
  return (h.w8 ? size_t(h.vocab) * h.hidden : 0) + (h.rs8 ? size_t(h.vocab) * sizeof(float) : 0) +
         (h.cert ? size_t(h.vocab) * 2 * sizeof(float) : 0);
}

// What release_w12() gives back.
size_t w12_bytes(const W12& w, size_t N, size_t K, size_t E) {
  return (w.hi ? N * K : 0) + (w.lo ? N * K / 2 : 0) + (w.e0 ? N : 0) + (w.esc_start ? (N + 1) * sizeof(int) : 0) +
         (w.esc_k ? E * sizeof(uint16_t) : 0) + (w.esc_v ? E * sizeof(uint16_t) : 0);
}

// Gives back what of a W12 copy was allocated (null fields were not); E: the escape list's length as allocated.
void release_w12(flyx_bmodel* m, W12* w, size_t N, size_t K, size_t E) {
  if (w->hi) m->release(w->hi, N * K);
  if (w->lo) m->release(w->lo, N * K / 2);
  if (w->e0) m->release(w->e0, N);
  if (w->esc_start) m->release(w->esc_start, (N + 1) * sizeof(int));
  if (w->esc_k) m->release(w->esc_k, E * sizeof(uint16_t));
  if (w->esc_v) m->release(w->esc_v, E * sizeof(uint16_t));
  *w = W12{};
}

// What release_sign_head() gives back.
size_t sign_head_held_bytes(const SignHead& sh, int N, int K) {
  const size_t tiled = size_t(N + 255) / 256 * 256;
  return (sh.bits ? tiled * size_t(K) / 32 * sizeof(uint32_t) : 0) +
         (sh.scales ? tiled * size_t(K) / 64 * sizeof(bf16) : 0);
}

// Gives back a 1-bit SignHead copy (bits and scales; null fields were not allocated).
void release_sign_head(flyx_bmodel* m, SignHead* sh, int N, int K) {
  const size_t tiled = size_t(N + 255) / 256 * 256;
  if (sh->bits) m->release(sh->bits, tiled * size_t(K) / 32 * sizeof(uint32_t));
  if (sh->scales) m->release(sh->scales, tiled * size_t(K) / 64 * sizeof(bf16));
  *sh = SignHead{};
}

}  // namespace

// Option head_fp8: the target's logits from an e4m3 copy of the head (half
// the bytes of bf16; the bf16 stays, it may be the embedding table).  The
// certified head's copy (head_cert) is for speed only: where the GPU has no room
// for it (device_malloc) the whole head chooses, the same tokens.
// A softcapped head (softcap > 0) chooses from cap * tanh(z / cap), and the certificate bounds z: two scores it
// bounds apart can round or saturate to one capped score, where the choice is the lower token id, a column the screen
// may have cut.  Such a head chooses from the whole head (no copy for it); with no head to certify, no session takes
// head_certify's scratch.
namespace {
// A full MTP companion may carry its own lm_head block beside the target's; only target heads run head_logits()
// (head_fp8/head_cert/head_w12), while drafters read draft_head_pick().
bool is_drafter_only_head(const flyx_bmodel* m, size_t idx) {
  if (m->mtp_block < 0 || block<MtpBlock>(m, m->mtp_block).head != int(idx)) return false;
  for (size_t j = 0; j < m->blocks.size(); ++j)
    if (j != idx && std::holds_alternative<HeadBlock>(m->blocks[j])) return true;
  return false;
}

bool movable_head(const flyx_bmodel* m, size_t idx) {
  // A movable head keeps its canonical projection. The optional certified
  // and lossless copies have different storage and independent trim hooks.
  return m->skeleton_mode ||
         (!m->opt.layer_residency.empty() && m->offload && m->offload->layers() && m->offload->layers()->movable(idx));
}
}  // namespace

void make_head_fp8(flyx_bmodel* m) {
  auto& ko = m->opt.kernels;
  if (!ko.head_fp8 && !ko.head_cert) return;
  for (size_t bi = 0; bi < m->blocks.size(); ++bi) {
    if (is_drafter_only_head(m, bi) || movable_head(m, bi)) continue;
    Block& b = m->blocks[bi];
    if (auto* h = std::get_if<HeadBlock>(&b); h && h->w && h->hidden % 32 == 0 && !h->w8) {
      if (h->lora) {  // its scores w's alone, which the adapter moves: the whole head
        if (m->verbose) std::fprintf(stderr, "flyx-cuda: no e4m3 head copy for a head with an adapter; the whole head\n");
        continue;
      }
      if (!ko.head_fp8 && h->softcap > 0.f) {
        if (m->verbose)
          std::fprintf(stderr, "flyx-cuda: no certified head for a softcapped head (softcap %g); the whole head\n",
                       double(h->softcap));
        continue;
      }
      try {
        h->w8 = m->alloc<uint8_t>(size_t(h->vocab) * h->hidden);
        h->rs8 = m->alloc<float>(h->vocab);
        if (ko.head_cert && !ko.head_fp8) h->cert = m->alloc<float>(size_t(h->vocab) * 2);
      } catch (const OutOfDeviceMemory& e) {
        if (ko.head_fp8) throw;
        release_cert(m, h);
        if (m->verbose)
          std::fprintf(stderr, "flyx-cuda: no room for the certified head (%s); the whole head\n", e.what());
        break;
      }
      quantize_fp8_rows(h->w, h->vocab, h->hidden, h->w8, h->rs8, 0);
      if (h->cert) {
        m->has_certified_head = true;
        head_cert_coef(h->w, h->w8, h->rs8, h->vocab, h->hidden, h->cert, 0);
        if (m->verbose)
          std::fprintf(stderr, "flyx-cuda: certified head: an e4m3 copy of %.0f MB screens the %d x %d head\n",
                       double(h->vocab) * h->hidden / 1e6, h->vocab, h->hidden);
      }
    }
  }
  CK(cudaDeviceSynchronize());
}

// The target's logits for 1..16 rows from a W12 copy of the head (SpecPilot's
// lossless 12-bit format, gemm_decode.cu): three quarters of the bytes, the
// same bits (every weight is decoded and compared here; a mismatch keeps the
// bf16 path).  The bf16 stays: it is the embedding table (tied) and the head
// of longer passes.  Option head_w12=0 leaves it out; so does a GPU without room
// for it (device_malloc).
void make_head_w12(flyx_bmodel* m) {
  if (!m->opt.kernels.head_w12) return;
  for (size_t bi = 0; bi < m->blocks.size(); ++bi) {
    if (is_drafter_only_head(m, bi) || movable_head(m, bi)) continue;
    Block& b = m->blocks[bi];
    if (auto* h = std::get_if<HeadBlock>(&b); h && h->w && h->hidden % 64 == 0 && h->hidden < 65536 && !h->w12.hi) {
      const int N = h->vocab, K = h->hidden;
      W12 w;
      int esc = 0;
      try {  // a copy for speed only: no room for it leaves the bf16 path
        w.hi = m->alloc<uint8_t>(size_t(N) * K);
        w.lo = m->alloc<uint8_t>(size_t(N) * K / 2);
        w.e0 = m->alloc<uint8_t>(N);
        w.esc_start = m->alloc<int>(size_t(N) + 1);
        std::vector<int> starts(size_t(N) + 1);
        esc = w12_encode(h->w, N, K, &w, starts.data(), 0);
        if (esc < 0) throw std::runtime_error("W12 encoding of the head failed");
        w.esc_k = m->alloc<uint16_t>(std::max(esc, 1));
        w.esc_v = m->alloc<uint16_t>(std::max(esc, 1));
      } catch (const OutOfDeviceMemory& e) {
        release_w12(m, &w, size_t(N), size_t(K), size_t(std::max(esc, 1)));
        if (m->verbose)  // its parts come one at a time: the one refused may be a small one after the planes
          std::fprintf(stderr, "flyx-cuda: no room for the W12 head's %.0f MiB (%s); the bf16 head\n",
                       (w12_plane_bytes(N, K) + size_t(N) * 5) / 1048576.0, e.what());
        continue;
      }
      const int bad = w12_finish(h->w, N, K, &w, 0);
      if (bad < 0) throw std::runtime_error("W12 check of the head failed");
      if (bad != 0) {
        std::fprintf(stderr, "flyx-cuda: the W12 head decodes %d groups differently; using bf16\n", bad);
        release_w12(m, &w, size_t(N), size_t(K), size_t(std::max(esc, 1)));  // does not happen on a correct build
        continue;
      }
      h->w12 = w;
      h->w12_escapes = std::max(esc, 1);
      if (m->verbose)
        std::fprintf(stderr, "flyx-cuda: head in W12: %.2f GB (bf16 %.2f GB), %d escapes\n",
                     (w12_plane_bytes(N, K) + size_t(N) * 5 + size_t(esc) * 4) / 1e9, size_t(N) * K * 2 / 1e9, esc);
    }
  }
  CK(cudaDeviceSynchronize());
}

// The engine's call when not even one session fits (the ABI's trim), step by
// step until `bytes` are free: first the W12 copies of the head (the bf16 head
// they were made from computes the same bits), then the certified head's e4m3
// copy (the whole head chooses: the same tokens), then an NVFP4 copy drafts read
// (option draft_head=full; drafts from the bf16 head: other drafts, the same
// output, a draft being kept only when it is the target's choice), and finally
// the 1-bit SignHead draft copy (h.coarse; drafts fall back to the full head).
// Nothing that changes a result goes: head_fp8's copy, the user's choice, stays.
uint64_t trim(flyx_bmodel* m, uint64_t bytes) {
  try {
    std::unique_lock residency(m->residency_mu);
    CK(cudaDeviceSynchronize());
    const size_t before = m->bytes;
    auto heads = [&](const std::function<void(HeadBlock&)>& fn) {
      for (Block& b : m->blocks)
        if (auto* h = std::get_if<HeadBlock>(&b)) fn(*h);
    };
    heads([&](HeadBlock& h) {
      if (!h.w12.hi) return;
      release_w12(m, &h.w12, size_t(h.vocab), size_t(h.hidden), size_t(h.w12_escapes));
      h.w12_escapes = 0;
    });
    const size_t w12 = before - m->bytes;
    if (w12 && m->verbose)
      std::fprintf(stderr, "flyx-cuda: the W12 head given back (%.2f GB): the bf16 head, the same bits\n", w12 / 1e9);
    if (w12 >= bytes) return w12;
    if (m->has_certified_head) {
      heads([&](HeadBlock& h) { release_cert(m, &h); });
      m->has_certified_head =
          false;  // and no session takes head_certify's scratch (rounds of several borrow a session's)
      if (m->verbose)
        std::fprintf(stderr, "flyx-cuda: the certified head given back (%.2f GB): the whole head chooses, the same "
                     "tokens\n", (before - m->bytes - w12) / 1e9);
    }
    if (before - m->bytes >= bytes) return before - m->bytes;
    heads([&](HeadBlock& h) {
      if (!h.draft.q) return;
      const size_t VH = size_t(h.vocab) * size_t(h.hidden);
      m->release(h.draft.q, VH / 2);
      m->release(h.draft.s, VH / 16);
      m->release(h.draft.rs, size_t(h.vocab) * sizeof(float));
      h.draft = Lin{};
      if (m->verbose) std::fprintf(stderr, "flyx-cuda: the NVFP4 draft head given back: drafts read the bf16 head\n");
    });
    if (before - m->bytes >= bytes) return before - m->bytes;
    const size_t pre_coarse = m->bytes;
    heads([&](HeadBlock& h) {
      if (!h.coarse_paged && (h.coarse.bits || h.coarse.scales)) release_sign_head(m, &h.coarse, h.vocab, h.hidden);
    });
    if (m->dspark_block >= 0) {  // read only beside the head's, and made only of a Markov head of the head's rows
      auto& d = block<DSparkBlock>(m, m->dspark_block);
      if (!d.markov_coarse_paged && (d.markov_coarse.bits || d.markov_coarse.scales))
        release_sign_head(m, &d.markov_coarse, block<HeadBlock>(m, d.head).vocab, d.markov_rank);
    }
    if (m->verbose && pre_coarse != m->bytes)
      std::fprintf(stderr, "flyx-cuda: 1-bit draft head given back (%.2f GB): drafts read the full head\n",
                   double(pre_coarse - m->bytes) / 1e9);
    return before - m->bytes;
  } catch (const std::exception&) {
    return 0;
  }
}

// trim()'s first two steps: the head's W12 copies, then the certified head's (the target's rounds alone read them).
uint64_t head_speed_bytes(const flyx_bmodel* m) {
  uint64_t n = 0;
  const auto& ko = m->opt.kernels;
  for (const Block& b : m->blocks)
    if (const auto* h = std::get_if<HeadBlock>(&b)) {
      n += w12_bytes(h->w12, size_t(h->vocab), size_t(h->hidden), size_t(h->w12_escapes));
      if (ko.head_cert && !ko.head_fp8) n += cert_bytes(*h);
    }
  return n;
}

// trim()'s steps 3 and 4: optional draft-head copies (NVFP4 h.draft, 1-bit h.coarse, and DSpark's 1-bit markov_coarse).
// Kept separate from head_speed_bytes() (flyx_memory_info::speed, ABI 54) so speed_in_the_way() never trims draft heads.
uint64_t draft_speed_bytes(const flyx_bmodel* m) {
  uint64_t n = 0;
  for (const Block& b : m->blocks)
    if (const auto* h = std::get_if<HeadBlock>(&b)) {
      if (h->draft.q) {
        const size_t VH = size_t(h->vocab) * size_t(h->hidden);
        n += VH / 2 + VH / 16 + size_t(h->vocab) * sizeof(float);
      }
      if (!h->coarse_paged) n += sign_head_held_bytes(h->coarse, h->vocab, h->hidden);
    }
  if (m->dspark_block >= 0) {
    const auto& d = block<DSparkBlock>(m, m->dspark_block);
    if (!d.markov_coarse_paged)
      n += sign_head_held_bytes(d.markov_coarse, block<HeadBlock>(m, d.head).vocab, d.markov_rank);
  }
  return n;
}

// Whether drafts pick their candidates from a 1-bit copy of head h (draft_pick, draft_head=pick): a head of whole
// groups of 128 values and kDraftPickFloats tokens or more, packed or at most 4096 wide.
bool want_sign_head(const HeadBlock& h, const BackendOptions& o) {
  return !o.full_draft_head && (h.w || h.wb.data) && h.hidden % 128 == 0 && h.vocab >= kDraftPickFloats &&
         (h.wb.data || h.hidden <= 4096);
}

// Compute a 1-bit SignHead for either a bf16 matrix (w) or a packed GGML BlockMat (wb) into pre-allocated dst_bits /
// dst_scales (in device memory when to_device is true, else host memory via temporary GPU staging).
bool build_sign_head_into(flyx_bmodel* m, const bf16* w, const BlockMat* wb, int N, int K, uint32_t* dst_bits,
                          bf16* dst_scales, bool to_device, const char* what) {
  if ((!w && !(wb && wb->data)) || N < kDraftPickFloats || K % 128 != 0 || !dst_bits || !dst_scales) return false;
  const size_t tiled = size_t(N + 255) / 256 * 256;  // whole tiles of 256 rows
  const size_t bits_bytes = tiled * size_t(K) / 32 * sizeof(uint32_t);
  const size_t scales_bytes = tiled * size_t(K) / 64 * sizeof(bf16);
  struct DeviceGuard {
    void* p = nullptr;
    ~DeviceGuard() {
      if (p) cudaFree(p);
    }
  } tmp_bits_g, tmp_scales_g;
  SignHead dev_out{dst_bits, dst_scales};
  if (!to_device) {
    if (cudaMalloc(&tmp_bits_g.p, bits_bytes) != cudaSuccess ||
        cudaMalloc(&tmp_scales_g.p, scales_bytes) != cudaSuccess) {
      cudaGetLastError();
      if (m->verbose)
        std::fprintf(stderr, "flyx-cuda: no room to build 1-bit %s (%.0f MiB); reading full matrix\n", what,
                     double(bits_bytes + scales_bytes) / 1048576.0);
      return false;
    }
    dev_out.bits = static_cast<uint32_t*>(tmp_bits_g.p);
    dev_out.scales = static_cast<bf16*>(tmp_scales_g.p);
  }
  if (w) {
    make_sign_head(w, N, K, &dev_out, 0);
  } else {
    constexpr int kRun = 1024;
    std::vector<int> ids(kRun);
    DeviceGuard dids_g, rows_g;
    if (cudaMalloc(&dids_g.p, sizeof(int) * kRun) != cudaSuccess ||
        cudaMalloc(&rows_g.p, sizeof(float) * size_t(kRun) * size_t(K)) != cudaSuccess) {
      cudaGetLastError();
      return false;
    }
    int* dids = static_cast<int*>(dids_g.p);
    float* rows = static_cast<float*>(rows_g.p);
    for (int n0 = 0; n0 < N; n0 += kRun) {  // the default stream throughout: each run after the last
      const int n = std::min(kRun, N - n0);
      for (int i = 0; i < n; ++i) ids[size_t(i)] = n0 + i;
      CK(cudaMemcpy(dids, ids.data(), sizeof(int) * size_t(n), cudaMemcpyHostToDevice));
      embed_blocks(dids, *wb, K, rows, n, 0);
      make_sign_head_rows(rows, n0, n, K, &dev_out, 0);
    }
  }
  if (!to_device) {
    CK(cudaMemcpy(dst_bits, dev_out.bits, bits_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dst_scales, dev_out.scales, scales_bytes, cudaMemcpyDeviceToHost));
  }
  CK(cudaDeviceSynchronize());
  if (m->verbose)
    std::fprintf(stderr, "flyx-cuda: 1-bit %s (%.1f MB) for two-stage draft screening\n", what,
                 sign_head_bytes(N, K) / 1e6);
  return true;
}

namespace {

// Unified 1-bit SignHead builder for either a bf16 matrix (w) or a packed GGML BlockMat (wb).
// Returns false without throwing if the GPU lacks room (caller falls back cleanly to the full matrix).
bool make_sign_head_for(flyx_bmodel* m, const bf16* w, const BlockMat* wb, int N, int K, SignHead* out,
                        const char* what) {
  if ((!w && !(wb && wb->data)) || N < kDraftPickFloats || K % 128 != 0) return false;
  const size_t tiled = size_t(N + 255) / 256 * 256;  // whole tiles of 256 rows
  try {
    out->bits = m->alloc<uint32_t>(tiled * size_t(K) / 32);
    out->scales = m->alloc<bf16>(tiled * size_t(K) / 64);
  } catch (const OutOfDeviceMemory& e) {
    release_sign_head(m, out, N, K);
    if (m->verbose)
      std::fprintf(stderr, "flyx-cuda: no room for 1-bit %s (%.0f MiB: %s); reading full matrix\n", what,
                   sign_head_bytes(N, K) / 1048576.0, e.what());
    return false;
  }
  if (!build_sign_head_into(m, w, wb, N, K, out->bits, out->scales, /*to_device=*/true, what)) {
    release_sign_head(m, out, N, K);
    return false;
  }
  return true;
}

}  // namespace

// Drafter linears were stream-quantized as Pass 2 of bind() uploaded them (WeightLoader::lin_stack_quant); what is
// left here are the head copies drafts pick candidates from: the heads MTP, DFlash2 and DSpark read (the target's, or
// one of their own), and the 1-bit copy of the kv-shared MTP drafter's own head where its drafts score it whole
// (a clustered head scores only its best clusters' tokens, on the head itself: no copy).
void make_draft_weights(flyx_bmodel* m) {
  if (m->opt.draft_weights == interfaces::DraftWeightsMode::kExact) return;
  if (m->kv_shared_mtp_block >= 0) {
    const auto& g = block<KvSharedMtpBlock>(m, m->kv_shared_mtp_block);
    auto& h = block<HeadBlock>(m, g.head);
    if (!g.n_centroids && !h.coarse_paged && !h.coarse.bits && want_sign_head(h, m->opt))
      make_sign_head_for(m, h.wb.data ? nullptr : h.w, h.wb.data ? &h.wb : nullptr, h.vocab, h.hidden, &h.coarse,
                         "kv-shared mtp head");
  }
  if (m->mtp_block < 0 && m->dflash_block < 0 && m->dspark_block < 0) return;

  std::vector<int> head_ids;
  auto add_head = [&](int hid) {
    if (hid >= 0 && std::find(head_ids.begin(), head_ids.end(), hid) == head_ids.end()) head_ids.push_back(hid);
  };
  if (m->mtp_block >= 0) add_head(block<MtpBlock>(m, m->mtp_block).head);
  if (m->dflash_block >= 0) add_head(block<DFlashBlock>(m, m->dflash_block).head);
  if (m->dspark_block >= 0) add_head(block<DSparkBlock>(m, m->dspark_block).head);

  for (int hid : head_ids) {
    auto& h = block<HeadBlock>(m, hid);
    if (h.coarse_paged || h.coarse.bits) continue;
    if (want_sign_head(h, m->opt)) {
      make_sign_head_for(m, h.wb.data ? nullptr : h.w, h.wb.data ? &h.wb : nullptr, h.vocab, h.hidden, &h.coarse,
                         "draft head");
    } else if (!h.wb.data && h.w && h.hidden % 32 == 0) {
      const size_t VH = size_t(h.vocab) * size_t(h.hidden);
      try {
        h.draft.q = m->alloc<uint8_t>(VH / 2);
        h.draft.s = m->alloc<uint8_t>(VH / 16);
        h.draft.rs = m->alloc<float>(h.vocab);
      } catch (const OutOfDeviceMemory& e) {
        if (h.draft.q) m->release(h.draft.q, VH / 2);
        if (h.draft.s) m->release(h.draft.s, VH / 16);
        if (h.draft.rs) m->release(h.draft.rs, size_t(h.vocab) * sizeof(float));
        h.draft = Lin{};
        if (m->verbose)
          std::fprintf(stderr, "flyx-cuda: no room for NVFP4 draft head (%s); reading bf16 head\n", e.what());
        continue;
      }
      quantize_nvfp4(h.w, h.vocab, h.hidden, h.draft.q, h.draft.s, h.draft.rs, 0);
    }
  }
  // DSpark's drafts add its Markov head's logits to the target head's: the candidates are picked from both heads'
  // 1-bit copies together (draft_head_pick_additive_step), so the Markov head gets a copy when the target head has
  // one.  Without it DSpark reads both heads whole, and a copy of the target head no other drafter reads goes back.
  if (m->dspark_block >= 0) {
    auto& d = block<DSparkBlock>(m, m->dspark_block);
    if (!d.markov_coarse_paged && !d.markov_coarse.bits) {
      auto& h = block<HeadBlock>(m, d.head);
      const BlockMat* packed = d.markov_w2.packed() && d.markov_w2.blk.size() == 1 ? &d.markov_w2.blk[0] : nullptr;
      const bool same_rows = (d.vocab_out > 0 ? d.vocab_out : h.vocab) == h.vocab;
      const bool made = h.coarse.bits && same_rows &&
                        make_sign_head_for(m, d.markov_w2.w, packed, h.vocab, d.markov_rank, &d.markov_coarse,
                                           "DSpark Markov head");
      const bool other_uses_h =
          (m->mtp_block >= 0 && block<MtpBlock>(m, m->mtp_block).head == d.head) ||
          (m->dflash_block >= 0 && block<DFlashBlock>(m, m->dflash_block).head == d.head);
      if (!made && !other_uses_h && !h.coarse_paged) release_sign_head(m, &h.coarse, h.vocab, h.hidden);
    }
  }
}

namespace {

void ggml_nvfp4_planes_with(
    const flyx_tensor_view* v, const std::function<size_t(size_t)>& order, uint8_t* q, uint8_t* s,
    const std::function<void(size_t, const std::function<void(size_t, size_t)>&)>& dispatch) {
  const size_t N = size_t(v->shape[0]), per_row = size_t(v->shape[1]) / 64;  // blocks a row
  const auto* data = static_cast<const uint8_t*>(v->data);
  dispatch(N, [&](size_t r_begin, size_t r_end) {
    for (size_t r = r_begin; r < r_end; ++r) {
      const uint8_t* in = data + (order ? order(r) : r) * per_row * 36;
      pack_expert_nvfp4(in, per_row, q + r * per_row * 32, s + r * per_row * 4);
    }
  });
}

}  // namespace

// GGML's NVFP4 as the NVFP4 planes the kernels read: per row the e2m1 codes two a byte in order
// (a GGML block keeps a group of 16 as the low nibbles of 8 bytes, then their high nibbles) and an e4m3 scale per 16,
// read as GGML reads it: the sign bit ignored, 0x7F (e4m3's NaN) zero. 0xFF, which GGML reads as 480, is no e4m3:
// refused (GGML's quantizer writes at most 0x7E). The values are GGML's exactly, with a row scale of 1.
void ggml_nvfp4_planes(const flyx_tensor_view* v, const std::function<size_t(size_t)>& order, uint8_t* q,
                       uint8_t* s) {
  ggml_nvfp4_planes_with(v, order, q, s, parallel_rows);
}

// ---- WeightLoader --------------------------------------------------------------------------
WeightLoader::WeightLoader(flyx_bmodel* model, const flyx_model_desc& desc)
    : m_(model),
      weights_(desc.weights),
      n_weights_(desc.n_weights),
      asked_(size_t(std::max(desc.n_weights, 0))),
      noted_(size_t(std::max(desc.n_weights, 0))) {
  reads_.reset(model->file_reads);
}

WeightLoader::~WeightLoader() = default;

void WeightLoader::parallel_rows(size_t n, const std::function<void(size_t, size_t)>& fn) {
  const size_t threads = RowPool::default_threads();
  if (n <= 1 || threads <= 1) {
    if (n) fn(0, n);
    return;
  }
  if (!pool_) pool_ = std::make_unique<RowPool>(threads);
  pool_->run(n, fn);
}

void WeightLoader::select_resident_cache(bool resident) {
  if (using_resident_cache_ == resident) return;
  // A host image releases the device allocations it used during binding.
  // Resident images may share their allocations with other resident images.
  std::swap(dense_, saved_dense_);
  using_resident_cache_ = resident;
}

void WeightLoader::finish_stream_block(bool private_vectors) {
  if (staging_) CK(cudaStreamSynchronize(staging_->st));
  // The next block gets private planes. Their immutable copies in host RAM may use the same device slot.
  dense_.lins.clear();
  dense_.mats.clear();
  dense_.packs.clear();
  if (private_vectors) {
    dense_.vecs.clear();
    dense_.round_weights.clear();
  }
}

void WeightLoader::clear_dense_cache() {
  dense_.lins.clear();
  dense_.mats.clear();
  dense_.packs.clear();
  dense_.vecs.clear();
  dense_.round_weights.clear();
  experts_.clear();
}

void WeightLoader::copy_to_dst(void* dst, const void* src, size_t bytes) {
  if (bytes == 0 || (m_->slab_sink && m_->slab_sink->measure_only)) return;
  if (m_->slab_sink && !m_->slab_sink->device) {
    std::memcpy(dst, src, bytes);
    return;
  }
  CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void WeightLoader::tensor_ahead(int w, bool to_host) {
  if (!reads_.active() || w < 0 || w >= n_weights_) return;
  const flyx_tensor_view* v = weights_[w].t;
  if (!v || !v->data || v->nbytes == 0) return;
  if (v->ndim == 2 && m_->opt.packed_blocks && blocks_supported(v->dtype, int(v->shape[1]))) {
    const BlockLayout l = blocks_layout(v->dtype);
    const size_t rows = size_t(v->shape[0]);
    const size_t per_row = size_t(v->shape[1]) / size_t(l.values);
    const size_t file_row = per_row * size_t(l.bytes);
    const size_t row_bytes = per_row * size_t(l.stride);
    const size_t scale_bytes = per_row * size_t(l.scales) * sizeof(uint16_t);
    const size_t chunk = to_host
                             ? std::max<size_t>(1, LoadStaging::kBytes / std::max<size_t>(1, file_row))
                             : std::max<size_t>(1, (LoadStaging::kBytes - 16) / std::max<size_t>(1, row_bytes + scale_bytes));
    const auto* file = static_cast<const uint8_t*>(v->data);
    for (size_t r0 = 0; r0 < rows; r0 += chunk)
      reads_.ahead(file, file + r0 * file_row, std::min(chunk, rows - r0) * file_row);
    return;
  }
  if (v->dtype == FLYX_DT_BF16 && scale_of(w) == 1.0 && v->nbytes >= (size_t(1) << 20)) {
    const auto* in = static_cast<const uint8_t*>(v->data);
    for (size_t off = 0; off < v->nbytes; off += LoadStaging::kBytes)
      reads_.ahead(in, in + off, std::min<size_t>(LoadStaging::kBytes, size_t(v->nbytes) - off));
    return;
  }
  if (v->dtype == FLYX_DT_NVFP4 && v->nbytes >= (size_t(1) << 20)) {
    const auto* in = static_cast<const uint8_t*>(v->data);
    for (size_t off = 0; off < v->nbytes; off += LoadStaging::kBytes)
      reads_.ahead(in, in + off, std::min<size_t>(LoadStaging::kBytes, size_t(v->nbytes) - off));
    if (const auto* sc = weights_[w].scale; sc && sc->data && sc->nbytes >= (size_t(1) << 20)) {
      const auto* sin = static_cast<const uint8_t*>(sc->data);
      for (size_t off = 0; off < sc->nbytes; off += LoadStaging::kBytes)
        reads_.ahead(sin, sin + off, std::min<size_t>(LoadStaging::kBytes, size_t(sc->nbytes) - off));
    }
  }
}

void WeightLoader::finish() {
  reads_.clear();  // reads queued ahead and never taken
  if (!mixed_.empty() && m_->verbose)
    std::fprintf(stderr, "flyx-cuda: %zu stacks of several weight formats held in their largest members' (the first, "
                 "%s)\n", mixed_.size(), mixed_.begin()->second.c_str());
  mixed_.clear();
  pool_.reset();  // join workers while the last async staging copies finish on staging_->st
  if (staging_) {
    CK(cudaStreamSynchronize(staging_->st));
    staging_.reset();
  }
  CK(cudaStreamSynchronize(nullptr));  // small (< 1 MiB) H2D uploads run on the default stream
  packed_scratch_.reset();
  trim_read();
  trimmer_.finish();
  const auto trims = trimmer_.totals();
  if (trims.ranges && m_->verbose)
    std::fprintf(stderr, "flyx-cuda: file pages out of the working set as each block was copied: %.2f GB of mapped "
                 "ranges, %.2f s on their own thread, %.2f s waited at the end\n",
                 double(trims.bytes) / 1e9, trims.busy_s, trims.waited_s);
}

void WeightLoader::trim_read() {
  for (const int w : read_) {
    noted_[size_t(w)] = false;
    const flyx_weight& fw = weights_[w];
    for (const flyx_tensor_view* v : {fw.t, fw.scale, fw.scale2})
      if (v && v->data) trimmer_.trim(v->data, size_t(v->nbytes));
  }
  read_.clear();
}

void WeightLoader::forget_read() {
  for (const int w : read_) noted_[size_t(w)] = false;
  read_.clear();
}

const flyx_tensor_view* WeightLoader::t(int w) const {
  if (w < 0 || w >= n_weights_ || !weights_[w].t) throw std::runtime_error("weight " + std::to_string(w) + " missing");
  asked_[size_t(w)] = true;
  if (audit::on()) audit::weight(weights_[w].t->name);  // the allocations that follow are this weight's
  if (!noted_[size_t(w)]) {
    noted_[size_t(w)] = true;
    read_.push_back(w);
  }
  return weights_[w].t;
}

size_t WeightLoader::numel(const flyx_tensor_view* v) {
  size_t n = 1;
  for (int i = 0; i < v->ndim; ++i) n *= size_t(v->shape[i]);
  return n;
}

bool WeightLoader::numbers(const flyx_tensor_view* v) {
  return v->dtype == FLYX_DT_BF16 || v->dtype == FLYX_DT_F16 || v->dtype == FLYX_DT_F32 ||
         v->dtype == FLYX_DT_F64 || v->dtype == FLYX_DT_F8E4M3 || flyx_block_values(v->dtype) != 0;
}

double WeightLoader::scale_of(int w) const {
  const flyx_weight& fw = weights_[w];
  const auto* s2 = fw.scale2;
  if (!s2 || fw.t->dtype == FLYX_DT_NVFP4 || fw.t->ndim != 2 || numel(s2) != 1) return 1;
  return flyx::ops::load(s2, 0);
}

void WeightLoader::upload_staged(void* dst, const void* src, size_t bytes) {
  if (bytes == 0 || (m_->slab_sink && m_->slab_sink->measure_only)) return;
  if (m_->slab_sink && !m_->slab_sink->device) {
    if (bytes < (size_t(1) << 20)) {
      std::memcpy(dst, src, bytes);
      return;
    }
    const auto* in = static_cast<const uint8_t*>(src);
    auto* out = static_cast<uint8_t*>(dst);
    constexpr size_t kStripe = size_t(1) << 20;
    const size_t piece_bytes = reads_.active() ? LoadStaging::kBytes : bytes;
    for (size_t off = 0; off < bytes; off += piece_bytes)
      reads_.ahead(in, in + off, std::min(piece_bytes, bytes - off));
    for (size_t off = 0; off < bytes; off += piece_bytes) {
      const size_t n = std::min(piece_bytes, bytes - off);
      auto piece = reads_.get(in + off, n);
      const uint8_t* from = piece.data();
      const size_t stripes = (n + kStripe - 1) / kStripe;
      parallel_rows(stripes, [&](size_t a, size_t e) {
        const size_t p0 = a * kStripe;
        const size_t p1 = std::min(n, e * kStripe);
        std::memcpy(out + off + p0, from + p0, p1 - p0);
      });
    }
    return;
  }
  if (bytes < (size_t(1) << 20)) {
    CK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    return;
  }
  if (!staging_) staging_ = std::make_unique<LoadStaging>();
  LoadStaging& S = *staging_;
  const auto* in = static_cast<const uint8_t*>(src);
  auto* out = static_cast<uint8_t*>(dst);
  constexpr size_t kStripe = size_t(1) << 20;  // 1 MiB stripes keep page faults and memory channels busy
  for (size_t off = 0; off < bytes; off += LoadStaging::kBytes)
    reads_.ahead(in, in + off, std::min(LoadStaging::kBytes, bytes - off));
  for (size_t off = 0; off < bytes; off += LoadStaging::kBytes) {
    const size_t n = std::min(LoadStaging::kBytes, bytes - off);
    const int b = S.next;
    S.next ^= 1;
    CK(cudaEventSynchronize(S.slots[b].done));
    auto piece = reads_.get(in + off, n);
    const uint8_t* from = piece.data();
    const size_t stripes = (n + kStripe - 1) / kStripe;
    parallel_rows(stripes, [&](size_t a, size_t e) {
      const size_t p0 = a * kStripe;
      const size_t p1 = std::min(n, e * kStripe);
      std::memcpy(S.slots[b].buf + p0, from + p0, p1 - p0);
    });
    CK(cudaMemcpyAsync(out + off, S.slots[b].buf, n, cudaMemcpyHostToDevice, S.st));
    CK(cudaEventRecord(S.slots[b].done, S.st));
  }
}

void WeightLoader::put_bf16(bf16* dst, int w, const RowOrder& order, bool host) {
  const auto* v = t(w);
  const size_t n = numel(v);
  if (n == 0 || (m_->slab_sink && m_->slab_sink->measure_only)) return;
  host = host || (m_->slab_sink && !m_->slab_sink->device);
  const size_t bytes = n * sizeof(uint16_t);
  const double g = scale_of(w);
  if (v->dtype == FLYX_DT_BF16 && !order && g == 1) {
    if (host) {
      const auto* in = static_cast<const uint8_t*>(v->data);
      auto* out = reinterpret_cast<uint8_t*>(dst);
      constexpr size_t kStripe = size_t(1) << 20;
      // In pieces of a staging slot's size where the core reads the file (one read each), whole otherwise.
      const size_t piece_bytes = reads_.active() ? LoadStaging::kBytes : bytes;
      for (size_t off = 0; off < bytes; off += piece_bytes)
        reads_.ahead(in, in + off, std::min(piece_bytes, bytes - off));
      for (size_t off = 0; off < bytes; off += piece_bytes) {
        const size_t n = std::min(piece_bytes, bytes - off);
        auto piece = reads_.get(in + off, n);
        const uint8_t* from = piece.data();
        const size_t stripes = (n + kStripe - 1) / kStripe;
        parallel_rows(stripes, [&](size_t a, size_t e) {
          const size_t p0 = a * kStripe;
          const size_t p1 = std::min(n, e * kStripe);
          std::memcpy(out + off + p0, from + p0, p1 - p0);
        });
      }
    } else {
      upload_staged(dst, v->data, bytes);
    }
    return;
  }
  if (!numbers(v)) throw std::runtime_error(std::string(v->name) + ": a bf16 matrix from this dtype");
  const size_t rows = size_t(v->shape[0]), K = n / rows;
  auto convert_rows = [&](size_t r0, size_t count, uint16_t* out) {
    if (v->dtype == FLYX_DT_BF16 && g == 1) {
      const auto* in = static_cast<const uint16_t*>(v->data);
      for (size_t i = 0; i < count; ++i) {
        const size_t src_r = order ? order(r0 + i) : (r0 + i);
        std::memcpy(out + i * K, in + src_r * K, K * sizeof(uint16_t));
      }
      return;
    }
    for (size_t i = 0; i < count; ++i) {
      const size_t from = (order ? order(r0 + i) : (r0 + i)) * K;
      for (size_t k = 0; k < K; ++k)
        out[i * K + k] = float_to_bf16(static_cast<float>(flyx::ops::load(v, from + k) * g));
    }
  };
  if (host) {
    auto* out = reinterpret_cast<uint16_t*>(dst);
    parallel_rows(rows, [&](size_t a, size_t e) { convert_rows(a, e - a, out + a * K); });
    return;
  }
  const size_t row_bytes = K * sizeof(uint16_t);
  if (bytes < (size_t(1) << 20) || row_bytes > LoadStaging::kBytes) {
    std::vector<uint16_t> h(n);
    parallel_rows(rows, [&](size_t a, size_t e) { convert_rows(a, e - a, h.data() + a * K); });
    CK(cudaMemcpy(dst, h.data(), bytes, cudaMemcpyHostToDevice));
    return;
  }
  if (!staging_) staging_ = std::make_unique<LoadStaging>();
  LoadStaging& S = *staging_;
  const size_t chunk = std::max<size_t>(1, LoadStaging::kBytes / row_bytes);
  for (size_t r0 = 0; r0 < rows; r0 += chunk) {
    const size_t nr = std::min(chunk, rows - r0);
    const int b = S.next;
    S.next ^= 1;
    CK(cudaEventSynchronize(S.slots[b].done));
    auto* hp = reinterpret_cast<uint16_t*>(S.slots[b].buf);
    parallel_rows(nr, [&](size_t a, size_t e) { convert_rows(r0 + a, e - a, hp + a * K); });
    CK(cudaMemcpyAsync(dst + r0 * K, hp, nr * row_bytes, cudaMemcpyHostToDevice, S.st));
    CK(cudaEventRecord(S.slots[b].done, S.st));
  }
}

bf16* WeightLoader::mat(int w) {
  auto it = dense_.mats.find(w);
  if (it != dense_.mats.end()) return it->second;
  bf16* p = m_->alloc<bf16>(numel(t(w)));
  put_bf16(p, w);
  return dense_.mats[w] = p;
}

bf16* WeightLoader::mat_host(int w) {
  bf16* p = m_->host_alloc<bf16>(numel(t(w)));
  put_bf16(p, w, {}, /*host=*/true);
  return p;
}

bf16* WeightLoader::stack(const std::vector<int>& ws, int* rows_out, const std::vector<RowOrder>& orders) {
  size_t total = 0;
  for (int w : ws) total += numel(t(w));
  bf16* p = m_->alloc<bf16>(total);
  size_t off = 0;
  int rows = 0;
  for (size_t i = 0; i < ws.size(); ++i) {
    const int w = ws[i];
    put_bf16(p + off, w, i < orders.size() ? orders[i] : RowOrder{});
    off += numel(t(w));
    rows += int(t(w)->shape[0]);
  }
  if (rows_out) *rows_out = rows;
  return p;
}

bool WeightLoader::packable(int w) const {
  const auto* v = t(w);
  return m_->opt.packed_blocks && v->ndim == 2 && blocks_supported(v->dtype, int(v->shape[1]));
}

bool WeightLoader::can_stack(const std::vector<int>& ws) const {
  if (ws.empty()) return false;
  const int w0 = ws[0];
  t(w0);
  for (int w : ws) {
    t(w);
    if (!linear_stack_compatible(weights_[w0], weights_[w], m_->opt.packed_blocks)) return false;
  }
  return true;
}

Lin WeightLoader::lin_stack(const std::vector<int>& ws, int* rows_out, const std::vector<RowOrder>& orders) {
  if (ws.empty()) throw std::runtime_error("a stacked linear without weights");
  bool any_order = false;
  for (const auto& o : orders)
    if (o) any_order = true;
  if (!any_order) {
    if (auto it = dense_.lins.find(ws); it != dense_.lins.end()) {
      if (rows_out) {
        int r = 0;
        for (int w : ws) r += int(t(w)->shape[0]);
        *rows_out = r;
      }
      return it->second;
    }
  }
  Lin L;
  auto is_fp4 = [&](int w) { return t(w)->dtype == FLYX_DT_NVFP4 || t(w)->dtype == FLYX_DT_GGML_NVFP4; };
  // The form the kernels take a member in.  A stack of several (llama.cpp's quantizers keep a gated delta net's two
  // small gate projections apart: BF16 or NVFP4 beside Q5_K, BF16 beside NVFP4) takes the form of most of its
  // weights, the others quantized into it as they are uploaded: Q8_0 blocks beside GGML blocks, NVFP4 planes beside
  // NVFP4 ones (a bf16 copy of the whole would hold the large ones at 2 bytes a weight).
  enum Form { kBlocks, kFp4, kDense };
  const int64_t K0 = t(ws[0])->shape[1];
  auto form = [&](int w) { return packable(w) && t(w)->shape[1] == K0 ? kBlocks : is_fp4(w) ? kFp4 : kDense; };
  size_t weights_of[3] = {};
  for (int w : ws) weights_of[form(w)] += numel(t(w));
  const StackForm held = stack_majority(weights_of[kBlocks], weights_of[kFp4], weights_of[kDense]);
  const Form major = held == StackForm::blocks ? kBlocks : held == StackForm::fp4 ? kFp4 : kDense;
  const bool mixed = weights_of[major] != [&] {
    size_t all = 0;
    for (size_t n : weights_of) all += n;
    return all;
  }();
  for (int w : ws)  // what is quantized into the stack's form: matrices of its width whose values this reads, their
    if (mixed && major != kDense && form(w) != major) {  // rows within the staging slots (before any allocation)
      if (t(w)->ndim != 2 || t(w)->shape[1] != K0 || !numbers(t(w)))
        throw std::runtime_error(std::string(t(w)->name) + ": a stack member of another width or format");
      quant_row_bytes(size_t(K0), t(w)->name);
    }
  if (mixed)
    mixed_.emplace(ws, std::string(t(ws[0])->name) +
                           (major == kBlocks ? ": the others quantized to Q8_0"
                            : major == kFp4  ? ": the others quantized to NVFP4"
                                             : ": all of it decoded to bf16"));
  if (major == kBlocks) {
    int rows = 0;
    int first = -1;  // the first member kept as stored: how the stack's inputs round
    for (int w : ws)
      if (form(w) == kBlocks) {
        if (first < 0) first = w;
        if (weights_[w].activations != weights_[first].activations)
          throw std::runtime_error(std::string(t(w)->name) + ": a stack of tensors that round their inputs apart");
      }
    const bool q8 = weights_[first].activations == FLYX_ACT_Q8;
    for (size_t i = 0; i < ws.size();) {
      const bool kept = form(ws[i]) == kBlocks;
      const size_t end = stack_run_end(
          i, ws.size(), [&](size_t j) { return form(ws[j]) == kBlocks; }, [&](size_t j) { return t(ws[j])->dtype; });
      std::vector<int> run(ws.begin() + i, ws.begin() + end);
      std::vector<RowOrder> run_orders;
      for (size_t j = i; j < end; ++j) run_orders.push_back(j < orders.size() ? orders[j] : RowOrder{});
      if (kept) {
        L.blk.push_back(run.size() == 1 ? pack(run[0], run_orders[0]) : pack_run(run, run_orders));
      } else {
        if (K0 % 32) throw std::runtime_error(std::string(t(run[0])->name) + ": not whole Q8_0 blocks to stack");
        size_t n = 0;
        for (int w : run) n += size_t(t(w)->shape[0]);
        blocks_init();
        auto* payload = m_->alloc<uint8_t>(n * size_t(K0));
        auto* scales = m_->alloc<uint16_t>(n * size_t(K0) / 32);
        if (!(m_->slab_sink && m_->slab_sink->measure_only))
          quantize_rows(run, run_orders, DraftQuant::kQ8, payload, scales, nullptr, nullptr, nullptr);
        L.blk.push_back(BlockMat{payload, scales, FLYX_DT_GGML_Q8_0, int(n), q8});
      }
      rows += L.blk.back().rows;
      i = end;
    }
    if (rows_out) *rows_out = rows;
    if (!any_order) dense_.lins[ws] = L;
    return L;
  }
  // NVFP4, ModelOpt's or GGML's (repacked: ggml_nvfp4_planes).
  const bool fp4 = major == kFp4;
  if (!fp4) {
    if (K0 <= 0 || K0 % 8 != 0)
      throw std::runtime_error(std::string(t(ws[0])->name) + ": CUDA GEMM requires K (" + std::to_string(K0) +
                               ") to be a positive multiple of 8");
    L.w = (!any_order && ws.size() == 1) ? mat(ws[0]) : stack(ws, rows_out, orders);
    if (rows_out && !any_order && ws.size() == 1) *rows_out = int(t(ws[0])->shape[0]);
    if (!any_order) dense_.lins[ws] = L;
    return L;
  }
  size_t rows = 0;
  const size_t K = size_t(K0);
  for (int w : ws) {
    if (size_t(t(w)->shape[1]) != K || K % 32)
      throw std::runtime_error(std::string(t(w)->name) + ": NVFP4 K must match and be a multiple of 32");
    if (!is_fp4(w) && K % 64)
      throw std::runtime_error(std::string(t(w)->name) + ": NVFP4 planes to stack need K a multiple of 64");
    rows += size_t(t(w)->shape[0]);
  }
  L.q = m_->alloc<uint8_t>(rows * K / 2);
  L.s = m_->alloc<uint8_t>(rows * K / 16);
  L.rs = m_->alloc<float>(rows);
  if (m_->slab_sink && m_->slab_sink->measure_only) {
    if (rows_out) *rows_out = int(rows);
    if (!any_order) dense_.lins[ws] = L;
    return L;
  }
  const bool to_host = (m_->slab_sink && !m_->slab_sink->device);
  size_t r0 = 0;
  for (size_t i = 0; i < ws.size(); ++i) {
    const int w = ws[i];
    const size_t nr = size_t(t(w)->shape[0]);
    const RowOrder none, &order = i < orders.size() ? orders[i] : none;
    if (!is_fp4(w)) {  // another format among NVFP4 ones: quantized to NVFP4 planes of its own rows' scales
      quantize_rows({w}, {order}, DraftQuant::kNvfp4, nullptr, nullptr, L.q + r0 * K / 2, L.s + r0 * K / 16, L.rs + r0);
      r0 += nr;
      continue;
    }
    if (t(w)->dtype == FLYX_DT_GGML_NVFP4) {  // repacked on the host: in the row order the kernels want
      if (K % 64) throw std::runtime_error(std::string(t(w)->name) + ": GGML NVFP4 K must be a multiple of 64");
      if (to_host) {
        ggml_nvfp4_planes_with(t(w), order, L.q + r0 * K / 2, L.s + r0 * K / 16,
                               [&](size_t n, const auto& fn) { parallel_rows(n, fn); });
        std::fill_n(L.rs + r0, nr, static_cast<float>(scale_of(w)));
      } else {
        std::vector<uint8_t> q(nr * K / 2), sc(nr * K / 16);
        ggml_nvfp4_planes_with(t(w), order, q.data(), sc.data(),
                               [&](size_t n, const auto& fn) { parallel_rows(n, fn); });
        upload_staged(L.q + r0 * K / 2, q.data(), q.size());
        upload_staged(L.s + r0 * K / 16, sc.data(), sc.size());
        std::vector<float> one(nr, static_cast<float>(scale_of(w)));
        CK(cudaMemcpy(L.rs + r0, one.data(), nr * 4, cudaMemcpyHostToDevice));
      }
      r0 += nr;
      continue;
    }
    if (order) throw std::runtime_error(std::string(t(w)->name) + ": NVFP4 rows are uploaded as stored");
    const auto* sc = weights_[w].scale;
    const auto* s2 = weights_[w].scale2;
    if (!sc || !s2 || sc->dtype != FLYX_DT_F8E4M3 || s2->dtype != FLYX_DT_F32)
      throw std::runtime_error(std::string(t(w)->name) + ": bad NVFP4 scales");
    upload_staged(L.q + r0 * K / 2, t(w)->data, nr * K / 2);
    upload_staged(L.s + r0 * K / 16, sc->data, nr * K / 16);
    if (to_host) {
      std::fill_n(L.rs + r0, nr, static_cast<const float*>(s2->data)[0]);
    } else {
      std::vector<float> g(nr, static_cast<const float*>(s2->data)[0]);
      CK(cudaMemcpy(L.rs + r0, g.data(), nr * 4, cudaMemcpyHostToDevice));
    }
    r0 += nr;
  }
  if (rows_out) *rows_out = int(rows);
  if (!any_order) dense_.lins[ws] = L;
  return L;
}

void WeightLoader::describe_mapped_expert(int w, int hot, size_t layer_max_stride) {
  const auto* v = t(w);
  const auto layout = expert_layout(weights_[w], m_->opt.packed_blocks);
  m_->offload->mapped_experts().describe_weight(w, size_t(v->shape[0]), size_t(hot), layer_max_stride,
                                               layout.payload_bytes(), layout.scale_bytes(),
                                               size_mul(layout.expert_scales, sizeof(float)));
}

WeightLoader::ExpertCopy WeightLoader::expert_copy(const std::vector<int>& ws, int hot, bool mapped) const {
  const int w = ws.front();
  const flyx_tensor_view* v = weights_[w].t;  // not t(): bind's trims follow what the block reads
  const auto layout = expert_layout(weights_[w], m_->opt.packed_blocks);
  ExpertCopy c;
  c.all = size_t(v->shape[0]);
  c.direct = mapped;
  c.E = c.direct ? c.all : std::min(c.all, size_t(hot));
  c.N = size_t(v->shape[1]);
  c.K = size_t(v->shape[2]);
  if (c.direct) c.order = m_->offload->mapped_experts().load_order(w);
  c.file = static_cast<const uint8_t*>(v->data);
  c.rows = c.E < c.all ? c.E * c.N : layout.rows;
  if (ws.size() > 1) {  // a stack (expert_mat checks that its parts agree): an expert's rows are every part's
    c.N = 0;
    for (const int x : ws) {
      c.parts.push_back({static_cast<const uint8_t*>(weights_[x].t->data), size_t(weights_[x].t->shape[1])});
      c.N += c.parts.back().rows;
    }
    c.rows = c.E * c.N;
  }
  // A staging slot holds a chunk's packed rows and, 16-byte aligned after them, its scales and (MXFP4 blocks that take
  // MXFP8 inputs) its E8M0 exponents (expert_mat's loops).
  if (layout.format == ExpertLayout::nvfp4) {
    c.file_row = c.K / 64 * 36;
    c.chunk = std::max<size_t>(1, (LoadStaging::kBytes - 16) / (layout.payload_row + layout.scales_row));
  } else if (layout.format == ExpertLayout::ggml_blocks) {
    const BlockLayout l = blocks_layout(v->dtype);
    if (!l.values) throw std::runtime_error(std::string(v->name) + ": an expert block type the kernels do not take");
    c.file_row = c.K / size_t(l.values) * size_t(l.bytes);
    const size_t scale_bytes = layout.scales_row / sizeof(uint16_t) * sizeof(uint16_t);
    c.chunk = std::max<size_t>(1, (LoadStaging::kBytes - (layout.e8_row ? 32 : 16)) /
                                      (layout.payload_row + scale_bytes + layout.e8_row));
  }
  return c;
}

std::pair<size_t, size_t> WeightLoader::ExpertCopy::part_run(size_t p, size_t r0, size_t r1) const {
  size_t before = 0;  // the part's first row among an expert's
  for (size_t i = 0; i < p; ++i) before += parts[i].rows;
  const size_t n = parts[p].rows;
  // the part's rows among the stack's rows 0 .. r - 1
  auto upto = [&](size_t r) { return r / N * n + std::min(n, r % N - std::min(r % N, before)); };
  return {upto(r0), upto(r1) - upto(r0)};
}

void WeightLoader::queue_expert_reads(const ExpertCopy& c) {
  if (!reads_.active() || !c.reads()) return;
  for (size_t r0 = 0; r0 < c.rows; r0 += c.chunk) {
    if (c.parts.empty()) {
      reads_.ahead(c.file, c.at(r0), c.rows_at(r0) * c.file_row);
      continue;
    }
    for (size_t p = 0; p < c.parts.size(); ++p) {
      const auto [first, n] = c.part_run(p, r0, r0 + c.rows_at(r0));
      reads_.ahead(c.parts[p].file, c.parts[p].file + first * c.file_row, n * c.file_row);
    }
  }
}

void WeightLoader::expert_ahead(const std::vector<int>& ws, int hot, bool mapped) {
  // expert_mat's chunks of the file, from the plan its loops take (a range it takes otherwise is read when it asks;
  // one queued here and not taken is given back when it takes a later one).
  if (!reads_.active() || ws.empty() || experts_.count(ws)) return;
  for (const int w : ws)
    if (w < 0 || w >= n_weights_ || !weights_[w].t) return;
  queue_expert_reads(expert_copy(ws, hot, mapped));
}

ExpertMat WeightLoader::expert_mat(int w, int hot, bool mapped, std::shared_ptr<ColdMatrix>& cold, bool pinned_archive,
                                   size_t layer_max_stride) {
  return expert_mat(std::vector<int>{w}, hot, mapped, cold, pinned_archive, layer_max_stride);
}

// A 3D weight's per-expert scales, every expert's in the file's order: 1 where it has none.
std::vector<float> WeightLoader::expert_scales(int w) const {
  const size_t E = size_t(t(w)->shape[0]);
  std::vector<float> s(E, 1.f);
  if (const auto* s2 = weights_[w].scale2) {
    const size_t n = numel(s2);
    if (n != E && n != 1) throw std::runtime_error(std::string(t(w)->name) + ": unexpected per-expert scale length");
    for (size_t e = 0; e < E; ++e) s[e] = static_cast<float>(flyx::ops::load(s2, n == 1 ? 0 : e));
  }
  return s;
}

namespace {

// A stack's row r, of N an expert (part_rows: each part's): slot r / N's expert (`order`'s where it has one), its row
// of the part that holds it, and that part.
size_t expert_stack_source(std::span<const int> order, size_t N, const std::vector<size_t>& part_rows, size_t r,
                           size_t* row) {
  const size_t e = order.empty() ? r / N : size_t(order[r / N]);
  size_t j = r % N, i = 0;
  while (j >= part_rows[i]) j -= part_rows[i++];
  *row = e * part_rows[i] + j;
  return i;
}

}  // namespace

// A stack's parts checked against its first (expert_mat's refusals): each part's rows an expert and its view, looked
// up once here (t() records the ask).
void WeightLoader::expert_parts(const std::vector<int>& ws, bool first_scales, std::vector<size_t>& part_rows,
                                std::vector<const flyx_tensor_view*>& part_views) {
  const int w = ws.front();
  const auto* v = t(w);
  const size_t all = size_t(v->shape[0]), K = size_t(v->shape[2]);
  for (int x : ws) {
    const auto* u = t(x);
    if (u->ndim != 3 || u->dtype != v->dtype || size_t(u->shape[0]) != all || size_t(u->shape[2]) != K ||
        bool(weights_[x].scale2) != bool(weights_[w].scale2) || (ws.size() > 1 && weights_[x].scale2 && !first_scales))
      throw std::runtime_error(std::string(u->name) + ": experts stacked with another dtype, shape or scale");
    part_rows.push_back(size_t(u->shape[1]));
    part_views.push_back(u);
  }
}

// The NVFP4 or GGML-block rows of `copy` packed a staging slot at a time (pack_expert_nvfp4, blocks_pack and
// blocks_e8m0), from the core's reads of the file where it reads them (FileReads), each slot handed to sink before
// the slot's event: the only place expert_mat and expert_into pack experts.
void WeightLoader::pack_expert_chunks(const std::vector<int>& ws, const ExpertCopy& copy, const ExpertLayout& layout,
                                      const std::vector<size_t>& part_rows,
                                      const std::vector<const flyx_tensor_view*>& part_views,
                                      const ExpertChunkSink& sink) {
  const size_t N = copy.N, K = copy.K, total_rows = layout.rows, file_row = copy.file_row;
  const auto order = copy.order;
  // A chunk's rows r0 .. r0 + nr - 1 where the loops read them: in the file's order from the core's reads of them
  // (copy.reads(): one run of the file, a stack's one of each part's; the mapping's bytes where the core declined),
  // each the core's until the chunk is packed; in another order from the mapping.
  struct ChunkReads {
    std::vector<FileReads::Range> pieces;
    std::vector<const uint8_t*> at;  // each run's bytes
    std::vector<size_t> first;       // each run's first row of its part
  };
  auto chunk_reads = [&](size_t r0, size_t nr) {
    ChunkReads c;
    if (!copy.reads()) return c;
    for (size_t p = 0; p < std::max<size_t>(1, copy.parts.size()); ++p) {
      const auto [first, n] = copy.parts.empty() ? std::pair{r0, nr} : copy.part_run(p, r0, r0 + nr);
      const uint8_t* file = copy.parts.empty() ? copy.file : copy.parts[p].file;
      c.pieces.push_back(reads_.get(file + first * copy.file_row, n * copy.file_row));
      c.first.push_back(first);
    }
    for (auto& piece : c.pieces) c.at.push_back(piece.data());
    return c;
  };
  // Row r of the copy: in its chunk's reads, else the mapping's.
  auto file_at = [&](const ChunkReads& c, size_t r) -> const uint8_t* {
    size_t row = 0;
    const size_t i = expert_stack_source(order, N, part_rows, r, &row);
    if (!c.at.empty()) return c.at[i] + (row - c.first[i]) * copy.file_row;
    return static_cast<const uint8_t*>(part_views[i]->data) + row * copy.file_row;
  };
  times_.file_bytes += total_rows * file_row;
  if (!staging_) staging_ = std::make_unique<LoadStaging>();
  LoadStaging& S = *staging_;

  if (layout.format == ExpertLayout::nvfp4) {
    const size_t per_row = K / 64;
    const size_t q_row = layout.payload_row, s_row = layout.scales_row;
    queue_expert_reads(copy);
    for (size_t r0 = 0; r0 < total_rows; r0 += copy.chunk) {
      const size_t nr = copy.rows_at(r0);
      const int b = S.next;
      S.next ^= 1;
      const double t0 = load_clock();
      CK(cudaEventSynchronize(S.slots[b].done));
      const double t1 = load_clock();
      const ChunkReads src = chunk_reads(r0, nr);
      const double t2 = load_clock();
      uint8_t* hq = S.slots[b].buf;
      uint8_t* hs = hq + (nr * q_row + 15) / 16 * 16;
      parallel_rows(nr, [&](size_t a, size_t e) {
        for (size_t r = a; r < e; ++r) {
          const uint8_t* in = file_at(src, r0 + r);
          uint8_t* qo = hq + r * q_row;
          uint8_t* so = hs + r * s_row;
          pack_expert_nvfp4(in, per_row, qo, so);
        }
      });
      sink(r0, nr, hq, hs, nullptr, S.st);
      CK(cudaEventRecord(S.slots[b].done, S.st));
      times_.copy_s += t1 - t0;
      times_.read_s += t2 - t1;
      times_.pack_s += load_clock() - t2;
    }
    return;
  }

  if (layout.format != ExpertLayout::ggml_blocks) throw std::logic_error("pack_expert_chunks: an unpacked layout");
  const flyx_tensor_view* v = part_views.front();
  const BlockLayout l = blocks_layout(v->dtype);
  const size_t per_row = K / size_t(l.values);
  const size_t row_bytes = layout.payload_row, row_scales = layout.scales_row / sizeof(uint16_t);
  // MXFP4 blocks that take MXFP8 inputs: their E8M0 exponents, a row of them on a 16-byte stride, beside the scales
  // or in their place (ExpertLayout)
  const size_t e8_row = layout.e8_row;
  const size_t scale_bytes = row_scales * sizeof(uint16_t);
  const int dtype = v->dtype;
  queue_expert_reads(copy);
  for (size_t r0 = 0; r0 < total_rows; r0 += copy.chunk) {
    const size_t nr = copy.rows_at(r0);
    const int b = S.next;
    S.next ^= 1;
    const double t0 = load_clock();
    CK(cudaEventSynchronize(S.slots[b].done));
    const double t1 = load_clock();
    const ChunkReads src = chunk_reads(r0, nr);
    const double t2 = load_clock();
    // the slot: the chunk's payloads, then its scales, then its exponents, each from a 16-byte boundary
    uint8_t* hp = S.slots[b].buf;
    uint8_t* hs = hp + (nr * row_bytes + 15) / 16 * 16;
    uint8_t* he = hs + (nr * scale_bytes + 15) / 16 * 16;
    auto scales_at = [&](size_t r) { return row_scales ? reinterpret_cast<uint16_t*>(hs) + r * row_scales : nullptr; };
    parallel_rows(nr, [&](size_t a, size_t e) {
      if (ws.size() == 1) {  // the rows as stored: one run, or one an expert where the load orders them
        for (size_t r = a; r < e;) {
          const size_t take = order.empty() ? e - r : std::min(e - r, N - (r0 + r) % N);
          blocks_pack(dtype, file_at(src, r0 + r), take * per_row, hp + r * row_bytes, scales_at(r));
          r += take;
        }
      } else {
        for (size_t r = a; r < e; ++r)
          blocks_pack(dtype, file_at(src, r0 + r), per_row, hp + r * row_bytes, scales_at(r));
      }
      for (size_t r = a; e8_row && r < e; ++r) {
        blocks_e8m0(file_at(src, r0 + r), per_row, he + r * e8_row);
        std::memset(he + r * e8_row + per_row, 0, e8_row - per_row);
      }
    });
    sink(r0, nr, hp, row_scales ? hs : nullptr, e8_row ? he : nullptr, S.st);
    CK(cudaEventRecord(S.slots[b].done, S.st));
    times_.copy_s += t1 - t0;
    times_.read_s += t2 - t1;
    times_.pack_s += load_clock() - t2;
  }
}

// Weights [E, N_i, K] of one dtype stacked expert by expert: expert e's rows of the first, then its rows of the
// next (gpt-oss's gate and up, stored apart, as the fused [E, 2 I, K] the kernels read).  The first names the stack's
// mapped planes; only a single weight leaves cold experts to the CPU.  first_scales: parts with per-expert scales of
// their own are stacked under the first's (the caller takes the others' ratios to them elsewhere); refused otherwise.
ExpertMat WeightLoader::expert_mat(const std::vector<int>& ws, int hot, bool mapped, std::shared_ptr<ColdMatrix>& cold,
                                   bool pinned_archive, size_t layer_max_stride, bool first_scales) {
  const int w = ws.front();
  if (auto it = experts_.find(ws); it != experts_.end()) {
    if (auto c = cold_experts_.find(w); ws.size() == 1 && c != cold_experts_.end()) cold = c->second;
    return it->second;
  }
  const auto* v = t(w);
  auto layout = expert_layout(weights_[w], m_->opt.packed_blocks);
  const size_t all = size_t(v->shape[0]), K = size_t(v->shape[2]);
  std::vector<size_t> part_rows;                    // N_i
  std::vector<const flyx_tensor_view*> part_views;  // each part's view
  expert_parts(ws, first_scales, part_rows, part_views);
  const ExpertCopy copy = expert_copy(ws, hot, mapped);
  const size_t E = copy.E, N = copy.N;
  const bool direct = copy.direct;
  const auto order = copy.order;
  auto plane = [&]<class T>(size_t count) -> T* {
    if (!direct) return m_->alloc<T>(count);
    const size_t bytes = size_mul(count, sizeof(T));
    return static_cast<T*>(
        m_->offload->mapped_experts().allocate(m_, w, bytes, all, size_t(hot), layer_max_stride));
  };
  layout.rows = all * N;
  if (E < all) {
    if (ws.size() > 1) throw std::logic_error("experts stacked at load leave no cold expert to the CPU");
    // The bank-plane fast path was removed with the GPU-bits reproduction kernels in Gate 4 (expert_cpu_planes is a
    // deprecated no-op): the CPU path always keeps its own copy of the cold experts.
    auto matrix = std::make_shared<ColdMatrix>(weights_[w], int(E), layout, true);
    matrix->resolve(m_->opt.expert_simd, m_->opt.expert_integer, m_->opt.expert_cpu_kernels,
                    m_->opt.kernels.moe_situ == kSituExact);
    if (m_->opt.keep_expert_archive) {
      uint8_t* pinned = nullptr;
      if (pinned_archive) {
        const auto bank = ExpertBankLayout::from(layout, all, all - E, size_t(m_->opt.expert_bank_experts));
        pinned = m_->host_pinned<uint8_t>(bank.archive_bytes(all - E));
      }
      matrix->pack_banks(weights_[w], layout, all, pinned, size_t(m_->opt.expert_bank_experts));
    }
    cold = cold_experts_[w] = std::move(matrix);
    m_->host_bytes += cold->bytes();
    layout.rows = E * N;
    if (layout.expert_scales) layout.expert_scales = E;
  }
  const size_t total_rows = layout.rows;
  if (copy.chunk && copy.rows != total_rows)
    throw std::logic_error(std::string(v->name) + ": the expert copy's rows differ from the layout's");
  ExpertMat em{};
  em.n_experts = int(E);
  em.N = int(N);
  if (!E) return experts_[ws] = em;

  const bool slab = m_->slab_sink != nullptr;
  const bool measure_only = slab && m_->slab_sink->measure_only;
  const bool host_slab = slab && !m_->slab_sink->device;

  // Optional per-expert F32 scale tensor (present on GGML NVFP4 and on requantized MoE experts in Unsloth GGUFs).
  auto upload_expert_scales = [&]() -> float* {
    if (!layout.expert_scales) return nullptr;
    float* rs_dev = plane.operator()<float>(layout.expert_scales);
    if (measure_only) return rs_dev;
    const std::vector<float> stored = expert_scales(w);
    std::vector<float> rs_host(E);  // slot i's expert's (the load's order, where it has one)
    for (size_t i = 0; i < E; ++i) rs_host[i] = stored[order.empty() ? i : size_t(order[i])];
    copy_to_dst(rs_dev, rs_host.data(), E * sizeof(float));
    return rs_dev;
  };

  if (layout.format == ExpertLayout::nvfp4) {
    const size_t q_row = layout.payload_row, s_row = layout.scales_row;
    uint8_t* q_dev = plane.operator()<uint8_t>(layout.payload_bytes());
    uint8_t* s_dev = plane.operator()<uint8_t>(layout.scale_bytes());
    if (!measure_only) {
      pack_expert_chunks(ws, copy, layout, part_rows, part_views,
                         [&](size_t r0, size_t nr, const uint8_t* hq, const uint8_t* hs, const uint8_t*,
                             cudaStream_t st) {
                           if (host_slab) {
                             std::memcpy(q_dev + r0 * q_row, hq, nr * q_row);
                             std::memcpy(s_dev + r0 * s_row, hs, nr * s_row);
                           } else {
                             CK(cudaMemcpyAsync(q_dev + r0 * q_row, hq, nr * q_row, cudaMemcpyHostToDevice, st));
                             CK(cudaMemcpyAsync(s_dev + r0 * s_row, hs, nr * s_row, cudaMemcpyHostToDevice, st));
                           }
                         });
    }
    auto* gains = upload_expert_scales();
    em = expert_mat_at(layout, v->dtype, weights_[w].activations, int(E), int(N), {q_dev, s_dev, nullptr, gains});
    if (cold) cold->resident = {q_dev, s_dev, gains};
    if (measure_only) return em;
    return experts_[ws] = em;
  }

  if (layout.format == ExpertLayout::ggml_blocks) {
    if (!measure_only) blocks_init();
    const size_t row_bytes = layout.payload_row, row_scales = layout.scales_row / sizeof(uint16_t);
    const size_t e8_row = layout.e8_row;
    uint8_t* data = plane.operator()<uint8_t>(layout.payload_bytes());
    uint16_t* scales = row_scales ? plane.operator()<uint16_t>(layout.scale_bytes() / sizeof(uint16_t)) : nullptr;
    uint8_t* e8 = e8_row ? plane.operator()<uint8_t>(layout.e8_bytes()) : nullptr;
    const size_t scale_bytes = row_scales * sizeof(uint16_t);
    if (!measure_only) {
      pack_expert_chunks(ws, copy, layout, part_rows, part_views,
                         [&](size_t r0, size_t nr, const uint8_t* hp, const uint8_t* hs, const uint8_t* he,
                             cudaStream_t st) {
                           if (host_slab) {
                             std::memcpy(data + r0 * row_bytes, hp, nr * row_bytes);
                             if (scales) std::memcpy(scales + r0 * row_scales, hs, nr * scale_bytes);
                             if (e8) std::memcpy(e8 + r0 * e8_row, he, nr * e8_row);
                           } else {
                             CK(cudaMemcpyAsync(data + r0 * row_bytes, hp, nr * row_bytes, cudaMemcpyHostToDevice, st));
                             if (scales)
                               CK(cudaMemcpyAsync(scales + r0 * row_scales, hs, nr * scale_bytes,
                                                  cudaMemcpyHostToDevice, st));
                             if (e8) CK(cudaMemcpyAsync(e8 + r0 * e8_row, he, nr * e8_row, cudaMemcpyHostToDevice, st));
                           }
                         });
    }
    auto* gains = upload_expert_scales();
    em = expert_mat_at(layout, v->dtype, weights_[w].activations, int(E), int(N),
                       {data, reinterpret_cast<const uint8_t*>(scales), e8, gains});
    if (cold) cold->resident = {data, scales, gains};
    if (measure_only) return em;
    return experts_[ws] = em;
  }

  // Fallback: BF16 on device (handles BF16, F16, F32, or blocks=bf16).
  if (!numbers(v)) throw std::runtime_error(std::string(v->name) + ": unsupported expert dtype");
  const size_t bytes = layout.payload_bytes();
  bf16* dst = plane.operator()<bf16>(bytes / sizeof(bf16));
  if (!measure_only) {
    if (v->dtype == FLYX_DT_BF16 && ws.size() == 1 && order.empty()) {
      if (host_slab) std::memcpy(dst, v->data, bytes);
      else upload_staged(dst, v->data, bytes);
    } else {
      const size_t row_bytes = K * sizeof(uint16_t);
      auto conv_rows = [&](size_t r0, size_t count, uint16_t* out) {
        for (size_t i = 0; i < count; ++i) {
          size_t row = 0;
          const auto* u = part_views[expert_stack_source(order, N, part_rows, r0 + i, &row)];
          const size_t from = row * K;
          if (v->dtype == FLYX_DT_BF16) {
            std::memcpy(out + i * K, static_cast<const uint8_t*>(u->data) + from * sizeof(uint16_t), row_bytes);
            continue;
          }
          for (size_t k = 0; k < K; ++k)
            out[i * K + k] = float_to_bf16(static_cast<float>(flyx::ops::load(u, from + k)));
        }
      };
      if (host_slab) {
        parallel_rows(total_rows,
                      [&](size_t a, size_t e) { conv_rows(a, e - a, reinterpret_cast<uint16_t*>(dst) + a * K); });
      } else if (bytes < (size_t(1) << 20)) {
        std::vector<uint16_t> h(total_rows * K);
        parallel_rows(total_rows, [&](size_t a, size_t e) { conv_rows(a, e - a, h.data() + a * K); });
        CK(cudaMemcpy(dst, h.data(), bytes, cudaMemcpyHostToDevice));
      } else {
        if (!staging_) staging_ = std::make_unique<LoadStaging>();
        LoadStaging& S = *staging_;
        const size_t chunk = std::max<size_t>(1, LoadStaging::kBytes / row_bytes);
        for (size_t r0 = 0; r0 < total_rows; r0 += chunk) {
          const size_t nr = std::min(chunk, total_rows - r0);
          const int b = S.next;
          S.next ^= 1;
          CK(cudaEventSynchronize(S.slots[b].done));
          auto* hp = reinterpret_cast<uint16_t*>(S.slots[b].buf);
          parallel_rows(nr, [&](size_t a, size_t e) { conv_rows(r0 + a, e - a, hp + a * K); });
          CK(cudaMemcpyAsync(dst + r0 * K, hp, nr * row_bytes, cudaMemcpyHostToDevice, S.st));
          CK(cudaEventRecord(S.slots[b].done, S.st));
        }
      }
    }
  }
  auto* gains = upload_expert_scales();
  em = expert_mat_at(layout, v->dtype, weights_[w].activations, int(E), int(N),
                     {reinterpret_cast<const uint8_t*>(dst), nullptr, nullptr, gains});
  if (cold) cold->resident = {dst, nullptr, gains};
  if (measure_only) return em;
  return experts_[ws] = em;
}

void WeightLoader::sync_staging() {
  if (staging_) CK(cudaStreamSynchronize(staging_->st));
}

// The packed experts of ws (expert_mat's stack, every expert of the layer) laid in the group objects of `dest` in
// logical order: host groups are packed directly into their destination slabs inside the worker pool (zero staging
// copy, parallel first-touch); device groups pack into LoadStaging and copy asynchronously on the staging stream.
void WeightLoader::expert_into(const std::vector<int>& ws, const ExpertDestination& dest, bool first_scales,
                               bool sync_device) {
  if (ws.empty()) throw std::invalid_argument("expert_into: no expert weights");
  const int w = ws.front();
  const auto* v = t(w);
  auto refuse = [v](const char* why) {
    throw std::runtime_error(std::string(v->name) + ": experts laid in group objects " + why);
  };
  if (experts_.count(ws)) refuse("after planes of their own were uploaded (expert_mat)");
  auto layout = expert_layout(weights_[w], m_->opt.packed_blocks);
  if (layout.format == ExpertLayout::bf16_rows) refuse("must be NVFP4 or packed GGML blocks (bf16 rows are not)");
  if (layout.e8_row) refuse("cannot carry E8M0 exponent planes (MXFP4 with MXFP8 inputs)");
  std::vector<size_t> part_rows;
  std::vector<const flyx_tensor_view*> part_views;
  expert_parts(ws, first_scales, part_rows, part_views);
  // The groups hold experts in logical order (copy_group_to_host's after reset_order_identity): a load order of a
  // profile (expert_load_order) would lay them in its slots instead.
  if (m_->offload && m_->offload->maps_experts()) {
    const auto order = m_->offload->mapped_experts().load_order(w);
    for (size_t i = 0; i < order.size(); ++i)
      if (order[i] != int(i)) refuse("in a load order other than the experts' own (expert_load_order)");
  }
  const size_t all = size_t(v->shape[0]);
  // Every expert, in the file's order: the chunks and file ranges of expert_ahead(ws, all, false).
  const ExpertCopy copy = expert_copy(ws, int(all), false);
  const size_t N = copy.N, K = copy.K, file_row = copy.file_row;
  layout.rows = all * N;
  if (!copy.chunk || !copy.order.empty() || copy.rows != layout.rows)
    throw std::logic_error(std::string(v->name) + ": the expert copy's rows differ from the layout's");
  const size_t q_row = layout.payload_row, s_row = layout.scales_row;
  check_expert_destination(dest, all, size_mul(N, q_row), size_mul(N, s_row), layout.expert_scales != 0, v->name);
  const bool is_nvfp4 = (layout.format == ExpertLayout::nvfp4);
  if (!is_nvfp4 && layout.format != ExpertLayout::ggml_blocks)
    throw std::logic_error("expert_into: an unpacked layout");
  size_t per_row = 0;
  size_t row_scales = 0;
  int dtype = v->dtype;
  if (is_nvfp4) {
    per_row = K / 64;
  } else {
    blocks_init();
    const BlockLayout bl = blocks_layout(dtype);
    per_row = K / size_t(bl.values);
    row_scales = s_row / sizeof(uint16_t);
  }
  bool any_device_total = false;
  for (const ExpertGroupTarget& g : dest.groups) any_device_total = any_device_total || g.device;

  struct ChunkReads {
    std::vector<FileReads::Range> pieces;
    std::vector<const uint8_t*> at;
    std::vector<size_t> first;
  };
  auto chunk_reads = [&](size_t r0, size_t nr) {
    ChunkReads c;
    if (!copy.reads()) return c;
    for (size_t p = 0; p < std::max<size_t>(1, copy.parts.size()); ++p) {
      const auto [first, n] = copy.parts.empty() ? std::pair{r0, nr} : copy.part_run(p, r0, r0 + nr);
      const uint8_t* file = copy.parts.empty() ? copy.file : copy.parts[p].file;
      c.pieces.push_back(reads_.get(file + first * file_row, n * file_row));
      c.first.push_back(first);
    }
    for (auto& piece : c.pieces) c.at.push_back(piece.data());
    return c;
  };
  auto file_at = [&](const ChunkReads& c, size_t r) -> const uint8_t* {
    size_t row = 0;
    const size_t i = expert_stack_source(copy.order, N, part_rows, r, &row);
    if (!c.at.empty()) return c.at[i] + (row - c.first[i]) * file_row;
    return static_cast<const uint8_t*>(part_views[i]->data) + row * file_row;
  };

  struct Run {
    const ExpertGroupTarget* g = nullptr;
    size_t at = 0;
    size_t from = 0;
    size_t rows = 0;
    size_t dev_from = 0;
  };
  std::vector<Run> runs;
  const size_t total_rows = layout.rows;
  times_.file_bytes += total_rows * file_row;
  queue_expert_reads(copy);

  for (size_t r0 = 0; r0 < total_rows; r0 += copy.chunk) {
    const size_t nr = copy.rows_at(r0);
    runs.clear();
    size_t dev_rows = 0;
    for_each_group_run(dest, N, r0, nr, [&](const ExpertGroupTarget& g, size_t at, size_t from, size_t rows) {
      Run run{&g, at, from, rows, dev_rows};
      if (g.device) dev_rows += rows;
      runs.push_back(run);
    });

    int slot_idx = -1;
    uint8_t* hq = nullptr;
    uint8_t* hs = nullptr;
    const double t0 = load_clock();
    if (dev_rows > 0) {
      if (!staging_) staging_ = std::make_unique<LoadStaging>();
      LoadStaging& S = *staging_;
      slot_idx = S.next;
      S.next ^= 1;
      CK(cudaEventSynchronize(S.slots[slot_idx].done));
      hq = S.slots[slot_idx].buf;
      hs = hq + (dev_rows * q_row + 15) / 16 * 16;
    }
    const double t1 = load_clock();
    const ChunkReads src = chunk_reads(r0, nr);
    const double t2 = load_clock();

    // Single-weight projections in identity order have contiguous rows across the entire chunk: pack each sub-run
    // in one call with zero per-row division or index lookup.
    const uint8_t* flat_in = nullptr;
    if (ws.size() == 1) {
      flat_in = !src.at.empty() ? src.at[0] : (static_cast<const uint8_t*>(part_views[0]->data) + r0 * file_row);
    }

    parallel_rows(nr, [&](size_t a, size_t e) {
      auto it = std::upper_bound(runs.begin(), runs.end(), a,
                                 [](size_t pos, const Run& run) { return pos < run.from + run.rows; });
      for (; it != runs.end() && it->from < e; ++it) {
        const size_t lo = std::max(a, it->from);
        const size_t hi = std::min(e, it->from + it->rows);
        if (hi <= lo) continue;
        const size_t n_sub = hi - lo;
        const size_t delta = lo - it->from;
        uint8_t* dq = nullptr;
        uint8_t* ds = nullptr;
        if (it->g->device) {
          const size_t d_row = it->dev_from + delta;
          dq = hq + d_row * q_row;
          if (s_row) ds = hs + d_row * s_row;
        } else {
          const size_t g_row = it->at + delta;
          dq = it->g->base + it->g->data_off + g_row * q_row;
          if (s_row) ds = it->g->base + it->g->scales_off + g_row * s_row;
        }
        if (is_nvfp4) {
          if (flat_in) {
            pack_expert_nvfp4(flat_in + lo * file_row, n_sub * per_row, dq, ds);
          } else {
            for (size_t r = 0; r < n_sub; ++r) {
              pack_expert_nvfp4(file_at(src, r0 + lo + r), per_row, dq + r * q_row, ds + r * s_row);
            }
          }
        } else {
          auto* ds16 = reinterpret_cast<uint16_t*>(ds);
          if (flat_in) {
            blocks_pack(dtype, flat_in + lo * file_row, n_sub * per_row, dq, ds16);
          } else {
            for (size_t r = 0; r < n_sub; ++r) {
              blocks_pack(dtype, file_at(src, r0 + lo + r), per_row, dq + r * q_row,
                          ds16 ? ds16 + r * row_scales : nullptr);
            }
          }
        }
      }
    });

    if (dev_rows > 0) {
      LoadStaging& S = *staging_;
      for (const Run& run : runs) {
        if (!run.g->device) continue;
        CK(cudaMemcpyAsync(run.g->base + run.g->data_off + run.at * q_row, hq + run.dev_from * q_row,
                           run.rows * q_row, cudaMemcpyHostToDevice, S.st));
        if (s_row) {
          CK(cudaMemcpyAsync(run.g->base + run.g->scales_off + run.at * s_row, hs + run.dev_from * s_row,
                             run.rows * s_row, cudaMemcpyHostToDevice, S.st));
        }
      }
      CK(cudaEventRecord(S.slots[slot_idx].done, S.st));
    }
    times_.copy_s += t1 - t0;
    times_.read_s += t2 - t1;
    times_.pack_s += load_clock() - t2;
  }

  // A float32 scale an expert, as upload_expert_scales gives the whole-layer plane (1 where the file has none).
  if (layout.expert_scales) {
    const std::vector<float> gains = expert_scales(w);
    const float* dev_gains = nullptr;
    if (any_device_total) {
      if (!staging_) staging_ = std::make_unique<LoadStaging>();
      dev_gains = staging_->stage_gains(gains.data(), gains.size());
    }
    for (const ExpertGroupTarget& g : dest.groups) {
      const size_t bytes = size_t(g.count) * sizeof(float);
      if (!bytes) continue;
      if (g.device) {
        CK(cudaMemcpyAsync(g.base + g.rs_off, dev_gains + g.first_expert, bytes, cudaMemcpyHostToDevice,
                           staging_->st));
      } else {
        std::memcpy(g.base + g.rs_off, gains.data() + g.first_expert, bytes);
      }
    }
  }
  if (any_device_total && sync_device && staging_) CK(cudaStreamSynchronize(staging_->st));
}

PackedQuantScratch::~PackedQuantScratch() {
  if (dids) cudaFree(dids);
  if (d_data) cudaFree(d_data);
  if (d_scales) cudaFree(d_scales);
  if (f32) cudaFree(f32);
  if (b16) cudaFree(b16);
}

void PackedQuantScratch::ensure(size_t run, size_t max_row_bytes, size_t max_row_scales, size_t K, cudaStream_t st) {
  auto grow = [&](auto*& ptr, size_t& cap, size_t need) {
    if (need <= cap) return false;
    if (ptr) {
      CK(cudaStreamSynchronize(st));
      cudaFree(ptr);
      ptr = nullptr;
      cap = 0;
    }
    ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(device_malloc(need * sizeof(*ptr)));
    cap = need;
    return true;
  };
  if (grow(dids, cap_ids, run)) {
    std::vector<int> ids(run);
    for (size_t i = 0; i < run; ++i) ids[i] = int(i);
    CK(cudaMemcpyAsync(dids, ids.data(), sizeof(int) * run, cudaMemcpyHostToDevice, st));
    CK(cudaStreamSynchronize(st));
  }
  grow(d_data, cap_data, run * max_row_bytes);
  grow(d_scales, cap_scales, run * max_row_scales);
  grow(f32, cap_f32, run * K);
  grow(b16, cap_b16, run * K);
}

Lin WeightLoader::pack_quantize_nvfp4(const std::vector<int>& ws, int* rows_out, const std::vector<RowOrder>& orders) {
  blocks_init();
  const size_t K = size_t(t(ws[0])->shape[1]);
  size_t rows = 0, max_row_bytes = 0, max_row_scales = 0;
  for (int w : ws) {
    const auto* v = t(w);
    const BlockLayout lo = blocks_layout(v->dtype);
    const size_t per_row = K / size_t(lo.values);
    rows += size_t(v->shape[0]);
    max_row_bytes = std::max(max_row_bytes, per_row * size_t(lo.stride));
    max_row_scales = std::max(max_row_scales, per_row * size_t(lo.scales));
  }
  if (rows_out) *rows_out = int(rows);
  Lin L;
  if (rows == 0) return L;
  L.q = m_->alloc<uint8_t>(rows * K / 2);
  L.s = m_->alloc<uint8_t>(rows * K / 16);
  L.rs = m_->alloc<float>(rows);
  if (m_->slab_sink && m_->slab_sink->measure_only) return L;
  const bool to_host = (m_->slab_sink && !m_->slab_sink->device);

  // Stream each tensor in bounded row chunks (~16 MiB float32 staging) directly into NVFP4 without
  // touching the packed weight cache or allocating full-matrix packed buffers alongside the output.
  if (!staging_) staging_ = std::make_unique<LoadStaging>();
  if (!packed_scratch_) packed_scratch_ = std::make_unique<PackedQuantScratch>();
  cudaStream_t st = staging_->st;
  const size_t kRun = std::max<size_t>(1, std::min<size_t>(1024, (size_t(16) << 20) / (K * sizeof(float))));
  packed_scratch_->ensure(kRun, max_row_bytes, max_row_scales, K, st);
  if (to_host) staging_->ensure_quant_host_out(kRun * K / 2, kRun * K / 16, kRun);
  int* dids = packed_scratch_->dids;
  uint8_t* d_data = packed_scratch_->d_data;
  uint16_t* d_scales = packed_scratch_->d_scales;
  float* f32 = packed_scratch_->f32;
  bf16* b16 = packed_scratch_->b16;

  std::vector<uint8_t> h_data(kRun * max_row_bytes);
  std::vector<uint16_t> h_scales(kRun * max_row_scales);

  size_t dst_row = 0;
  for (size_t i = 0; i < ws.size(); ++i) {
    const int w = ws[i];
    const auto* v = t(w);
    const BlockLayout lo = blocks_layout(v->dtype);
    const size_t nrows = size_t(v->shape[0]);
    const size_t per_row = K / size_t(lo.values);
    const size_t row_bytes = per_row * size_t(lo.stride);
    const size_t row_scales = per_row * size_t(lo.scales);
    const size_t file_row = per_row * size_t(lo.bytes);
    const auto* file = static_cast<const uint8_t*>(v->data);
    const int dtype = v->dtype;
    const RowOrder none, &order = i < orders.size() ? orders[i] : none;
    times_.file_bytes += nrows * file_row;
    for (size_t r0 = 0; r0 < nrows; r0 += kRun) {
      const size_t n = std::min(kRun, nrows - r0);
      const double t0 = load_clock();
      parallel_rows(n, [&](size_t a, size_t e) {
        if (!order) {
          blocks_pack(dtype, file + (r0 + a) * file_row, (e - a) * per_row, h_data.data() + a * row_bytes,
                      h_scales.data() + a * row_scales);
        } else {
          for (size_t r = a; r < e; ++r)
            blocks_pack(dtype, file + order(r0 + r) * file_row, per_row, h_data.data() + r * row_bytes,
                        h_scales.data() + r * row_scales);
        }
      });
      times_.pack_s += load_clock() - t0;
      CK(cudaMemcpyAsync(d_data, h_data.data(), n * row_bytes, cudaMemcpyHostToDevice, st));
      CK(cudaMemcpyAsync(d_scales, h_scales.data(), n * row_scales * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
      const BlockMat chunk_bm{d_data, d_scales, dtype, int(n), false};
      embed_blocks(dids, chunk_bm, int(K), f32, int(n), st);
      rows_to_bf16(f32, int(K), int(n), int(K), b16, st);
      if (to_host) {
        quantize_nvfp4(b16, int(n), int(K), staging_->d_qout_data, staging_->d_qout_scales, staging_->d_qout_rs, st);
        CK(cudaMemcpyAsync(L.q + dst_row * K / 2, staging_->d_qout_data, n * K / 2, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(L.s + dst_row * K / 16, staging_->d_qout_scales, n * K / 16, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(L.rs + dst_row, staging_->d_qout_rs, n * sizeof(float), cudaMemcpyDeviceToHost, st));
      } else {
        quantize_nvfp4(b16, int(n), int(K), L.q + dst_row * K / 2, L.s + dst_row * K / 16, L.rs + dst_row, st);
      }
      CK(cudaStreamSynchronize(st));
      dst_row += n;
    }
  }
  return L;
}

Lin WeightLoader::lin_stack_quant(const std::vector<int>& ws, DraftQuant q, int* rows_out,
                                  const std::vector<RowOrder>& orders) {
  if (ws.empty() || q == DraftQuant::kNone) return lin_stack(ws, rows_out, orders);

  // Pre-quantized GGML block weights: keep packed unless NVFP4 was requested AND streaming into NVFP4
  // meaningfully shrinks the additional GPU bytes needed (never inflating 2-3 bpw or ~4.5-5 bpw Q4_K_M,
  // and never releasing shared packed weight cache entries).
  bool all_packable = true;
  for (int w : ws) all_packable = all_packable && packable(w) && t(w)->shape[1] == t(ws[0])->shape[1];
  if (all_packable) {
    if (q != DraftQuant::kNvfp4 || m_->opt.draft_weights != interfaces::DraftWeightsMode::kNvfp4)
      return lin_stack(ws, rows_out, orders);
    const size_t K = size_t(t(ws[0])->shape[1]);
    size_t rows = 0, added_packed_bytes = 0;
    for (size_t i = 0; i < ws.size();) {
      size_t end = i + 1;
      while (end < ws.size() && t(ws[end])->dtype == t(ws[i])->dtype) ++end;
      const BlockLayout lo = blocks_layout(t(ws[i])->dtype);
      const size_t per_row = K / size_t(lo.values);
      size_t run_rows = 0;
      for (size_t j = i; j < end; ++j) run_rows += size_t(t(ws[j])->shape[0]);
      rows += run_rows;
      const bool has_order = i < orders.size() && bool(orders[i]);
      // A single-tensor run already cached costs 0 extra GPU bytes if kept packed.
      const bool cached = (end - i == 1) && !has_order && dense_.packs.contains(ws[i]);
      if (!cached)
        added_packed_bytes += run_rows * per_row * (size_t(lo.stride) + size_t(lo.scales) * sizeof(uint16_t));
      i = end;
    }
    const size_t new_bytes = rows * K / 2 + rows * K / 16 + rows * sizeof(float);
    if (K % 64 == 0 && added_packed_bytes * 10 >= new_bytes * 11)
      return pack_quantize_nvfp4(ws, rows_out, orders);
    return lin_stack(ws, rows_out, orders);
  }

  // NVFP4 among them: upload its planes directly (lin_stack: the others beside them in their form).
  auto is_fp4 = [&](int w) { return t(w)->dtype == FLYX_DT_NVFP4 || t(w)->dtype == FLYX_DT_GGML_NVFP4; };
  if (std::any_of(ws.begin(), ws.end(), is_fp4)) return lin_stack(ws, rows_out, orders);

  const size_t K = size_t(t(ws[0])->shape[1]);
  size_t rows = 0;
  for (int w : ws) {
    const auto* v = t(w);
    if (!numbers(v)) throw std::runtime_error(std::string(v->name) + ": a bf16 matrix from this dtype");
    if (v->ndim != 2 || size_t(v->shape[1]) != K)
      throw std::runtime_error(std::string(v->name) + ": stacked linear width mismatch");
    rows += size_t(v->shape[0]);
  }
  quant_row_bytes(K, t(ws[0])->name);  // a row wider than the staging slots: refused before anything is allocated
  if ((q == DraftQuant::kNvfp4 && K % 64 != 0) || (q == DraftQuant::kQ8 && K % 32 != 0))
    return lin_stack(ws, rows_out, orders);

  // Allocate ONLY the final quantized output buffers and stream row chunks through a 2 x 16 MiB
  // double-buffered device BF16 staging pair on staging_->st (zero BF16 VRAM spike, no per-matrix sync).
  Lin L;
  uint8_t* q8_payload = nullptr;
  uint16_t* q8_scales = nullptr;
  if (q == DraftQuant::kNvfp4) {
    L.q = m_->alloc<uint8_t>(rows * K / 2);
    L.s = m_->alloc<uint8_t>(rows * K / 16);
    L.rs = m_->alloc<float>(rows);
  } else {
    blocks_init();
    const size_t blocks = rows * (K / 32);
    q8_payload = m_->alloc<uint8_t>(blocks * 32);
    q8_scales = m_->alloc<uint16_t>(blocks);
    L.blk = {BlockMat{q8_payload, q8_scales, FLYX_DT_GGML_Q8_0, int(rows), true}};
  }

  if (!(m_->slab_sink && m_->slab_sink->measure_only))
    quantize_rows(ws, orders, q, q8_payload, q8_scales, L.q, L.s, L.rs);
  if (rows_out) *rows_out = int(rows);
  return L;
}

void WeightLoader::quantize_rows(const std::vector<int>& ws, const std::vector<RowOrder>& orders, DraftQuant q,
                                 uint8_t* q8_payload, uint16_t* q8_scales, uint8_t* fq, uint8_t* fs, float* frs) {
  if (m_->slab_sink && m_->slab_sink->measure_only) return;
  const bool to_host = (m_->slab_sink && !m_->slab_sink->device);
  const size_t K = size_t(t(ws[0])->shape[1]);
  const size_t row_bytes = quant_row_bytes(K, t(ws[0])->name);
  if (!staging_) staging_ = std::make_unique<LoadStaging>();
  LoadStaging& S = *staging_;
  S.ensure_quant_staging(row_bytes);
  const size_t stage_cap = std::min(LoadStaging::kBytes, S.d_quant_bytes);
  const size_t chunk = stage_cap / row_bytes;
  if (to_host) {
    if (q == DraftQuant::kNvfp4) S.ensure_quant_host_out(chunk * K / 2, chunk * K / 16, chunk);
    else S.ensure_quant_host_out(chunk * K, chunk * (K / 32) * sizeof(uint16_t), 0);
  }
  constexpr size_t kStripe = size_t(1) << 20;

  size_t r_out = 0;
  for (size_t i = 0; i < ws.size(); ++i) {
    const auto* v = t(ws[i]);
    const size_t nr_all = size_t(v->shape[0]);
    const RowOrder none, &order = i < orders.size() ? orders[i] : none;
    const double g = scale_of(ws[i]);
    for (size_t r0 = 0; r0 < nr_all; r0 += chunk) {
      const size_t nr = std::min(chunk, nr_all - r0);
      const int b = S.next;
      S.next ^= 1;
      CK(cudaEventSynchronize(S.slots[b].done));
      auto* hp = reinterpret_cast<uint16_t*>(S.slots[b].buf);
      if (v->dtype == FLYX_DT_BF16 && !order && g == 1) {
        const auto* in = static_cast<const uint8_t*>(v->data) + r0 * row_bytes;
        const size_t nbytes = nr * row_bytes;
        const size_t stripes = (nbytes + kStripe - 1) / kStripe;
        parallel_rows(stripes, [&](size_t a, size_t e) {
          const size_t p0 = a * kStripe;
          const size_t p1 = std::min(nbytes, e * kStripe);
          std::memcpy(S.slots[b].buf + p0, in + p0, p1 - p0);
        });
      } else {
        parallel_rows(nr, [&](size_t a, size_t e) {
          if (v->dtype == FLYX_DT_BF16 && g == 1) {
            const auto* in = static_cast<const uint16_t*>(v->data);
            for (size_t r = a; r < e; ++r) {
              const size_t src_r = order ? order(r0 + r) : (r0 + r);
              std::memcpy(hp + r * K, in + src_r * K, row_bytes);
            }
          } else {
            for (size_t r = a; r < e; ++r) {
              const size_t from = (order ? order(r0 + r) : (r0 + r)) * K;
              for (size_t k = 0; k < K; ++k)
                hp[r * K + k] = float_to_bf16(static_cast<float>(flyx::ops::load(v, from + k) * g));
            }
          }
        });
      }
      CK(cudaMemcpyAsync(S.d_quant[b], hp, nr * row_bytes, cudaMemcpyHostToDevice, S.st));
      if (to_host) {
        if (q == DraftQuant::kNvfp4) {
          quantize_nvfp4(S.d_quant[b], int(nr), int(K), S.d_qout_data, S.d_qout_scales, S.d_qout_rs, S.st);
          CK(cudaMemcpyAsync(fq + (r_out + r0) * K / 2, S.d_qout_data, nr * K / 2, cudaMemcpyDeviceToHost, S.st));
          CK(cudaMemcpyAsync(fs + (r_out + r0) * K / 16, S.d_qout_scales, nr * K / 16, cudaMemcpyDeviceToHost, S.st));
          CK(cudaMemcpyAsync(frs + (r_out + r0), S.d_qout_rs, nr * sizeof(float), cudaMemcpyDeviceToHost, S.st));
        } else {
          quantize_q8_0(S.d_quant[b], int(nr), int(K), S.d_qout_data,
                        reinterpret_cast<uint16_t*>(S.d_qout_scales), S.st);
          CK(cudaMemcpyAsync(q8_payload + (r_out + r0) * K, S.d_qout_data, nr * K, cudaMemcpyDeviceToHost, S.st));
          CK(cudaMemcpyAsync(q8_scales + (r_out + r0) * (K / 32), S.d_qout_scales,
                             nr * (K / 32) * sizeof(uint16_t), cudaMemcpyDeviceToHost, S.st));
        }
        CK(cudaStreamSynchronize(S.st));
      } else if (q == DraftQuant::kNvfp4) {
        quantize_nvfp4(S.d_quant[b], int(nr), int(K), fq + (r_out + r0) * K / 2, fs + (r_out + r0) * K / 16,
                       frs + (r_out + r0), S.st);
      } else {
        quantize_q8_0(S.d_quant[b], int(nr), int(K), q8_payload + (r_out + r0) * K,
                      q8_scales + (r_out + r0) * (K / 32), S.st);
      }
      CK(cudaEventRecord(S.slots[b].done, S.st));
    }
    r_out += nr_all;
  }
}

std::vector<float> WeightLoader::host_f32(int w) const {
  const auto* v = t(w);
  if (!numbers(v)) throw std::runtime_error(std::string(v->name) + ": unsupported dtype");
  std::vector<float> out(numel(v));
  const double g = scale_of(w);
  if (v->dtype == FLYX_DT_F32 && g == 1) {  // as they are
    std::memcpy(out.data(), v->data, out.size() * sizeof(float));
    return out;
  }
  for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(flyx::ops::load(v, i) * g);
  return out;
}

RoundWeight WeightLoader::round_weight(int w, const bf16* prefill) {
  if (auto it = dense_.round_weights.find(w); it != dense_.round_weights.end()) return it->second;
  const auto* v = t(w);
  if (v->ndim != 2) throw std::runtime_error(std::string(v->name) + ": not a matrix");
  const size_t n = numel(v);
  if (m_->slab_sink && m_->slab_sink->measure_only) {
    // Upper bound without reading tensor data (round_weight stores float32 unless all values are exact bf16).
    RoundWeight weight;
    weight.f32 = m_->alloc<float>(n);
    return dense_.round_weights[w] = weight;
  }
  std::vector<float> decoded;
  const void* values = v->data;
  if (v->dtype != FLYX_DT_F32) {
    decoded = host_f32(w);
    values = decoded.data();
  }
  RoundWeight weight;
  bool has_nan = false;
  if (!all_exact_bf16(values, n, &has_nan)) {
    float* p = m_->alloc<float>(n);
    copy_to_dst(p, values, n * sizeof(float));
    weight.f32 = p;
  } else if (prefill && !has_nan) {
    weight.b16 = prefill;
  } else {
    // Packed prefill has no bf16 slice. For NaNs, its normal conversion can change the payload or quiet bit.
    std::vector<uint16_t> high(n);
    for (size_t i = 0; i < n; ++i) high[i] = uint16_t(f32_word(values, i) >> 16);
    bf16* p = m_->alloc<bf16>(n);
    upload_staged(p, high.data(), n * sizeof(bf16));
    weight.b16 = p;
  }
  return dense_.round_weights[w] = weight;
}

Lin WeightLoader::lin_f32(int w) {
  Lin l = lin(w);
  const auto* v = t(w);
  if (v->ndim == 2 && (v->dtype == FLYX_DT_F32 || v->dtype == FLYX_DT_F16 || v->dtype == FLYX_DT_F64))
    l.round = round_weight(w, l.w);
  return l;
}

float* WeightLoader::vec(int w) {
  if (auto it = dense_.vecs.find(w); it != dense_.vecs.end()) return it->second;
  if (m_->slab_sink && m_->slab_sink->measure_only) return dense_.vecs[w] = m_->alloc<float>(numel(t(w)));
  return dense_.vecs[w] = put(host_f32(w));
}

float* WeightLoader::vecs(const std::vector<int>& ws) {
  if (m_->slab_sink && m_->slab_sink->measure_only) {
    size_t total = 0;
    for (int w : ws) total += numel(t(w));
    return m_->alloc<float>(total);
  }
  std::vector<float> all;
  for (int w : ws) {
    auto h = host_f32(w);
    all.insert(all.end(), h.begin(), h.end());
  }
  return put(all);
}

float* WeightLoader::put(const std::vector<float>& values) {
  float* p = m_->alloc<float>(values.size());
  copy_to_dst(p, values.data(), values.size() * 4);
  return p;
}

VisionVec WeightLoader::vision_put(const std::vector<float>& values) {
  if (values.empty()) return {};
  const size_t bytes = values.size() * sizeof(float);
  if (m_->opt.vision == FLYX_VISION_DEV_DISK) {
    const uint64_t off = m_->vision_disk.append(values.data(), bytes);
    m_->vision_disk_bytes += bytes;
    return VisionVec{nullptr, values.size(), false, true, off};
  }
  if (m_->opt.vision == FLYX_VISION_DEV_HOST) {
    float* p = m_->host_pinned<float>(values.size());
    std::memcpy(p, values.data(), bytes);
    m_->vision_host_bytes += bytes;
    return VisionVec{p, values.size(), true, false, 0};
  }
  float* p = put(values);
  m_->vision_dev_bytes += bytes;
  return VisionVec{p, values.size(), false, false, 0};
}

VisionLin WeightLoader::vision_lin_stack(const std::vector<int>& ws, int* rows_out) {
  if (ws.empty()) return {};
  const bool disk = m_->opt.vision == FLYX_VISION_DEV_DISK;
  const bool host = m_->opt.vision == FLYX_VISION_DEV_HOST;
  const int vq = m_->opt.vision_quant;
  const size_t K = size_t(t(ws[0])->shape[1]);
  size_t total_rows = 0;
  for (int w : ws) {
    if (t(w)->ndim != 2 || size_t(t(w)->shape[1]) != K)
      throw std::runtime_error(std::string(t(w)->name) + ": vision linear shape mismatch");
    total_rows += size_t(t(w)->shape[0]);
  }
  if (rows_out) *rows_out = int(total_rows);

  VisionLin vl;
  vl.N = int(total_rows);
  vl.K = int(K);
  vl.K_pad = int(K);
  vl.on_host = host;
  vl.on_disk = disk;

  auto align256 = [](size_t b) { return (b + 255) / 256 * 256; };
  auto write_disk_blob = [&](const std::vector<std::pair<const void*, size_t>>& parts, VisionLin::DiskKind kind) {
    size_t total = 0;
    for (const auto& [ptr, nb] : parts) total += align256(nb);
    std::vector<uint8_t> blob(total, 0);
    size_t off = 0;
    for (const auto& [ptr, nb] : parts) {
      if (nb) std::memcpy(blob.data() + off, ptr, nb);
      off += align256(nb);
    }
    vl.disk_kind = kind;
    vl.disk_off = m_->vision_disk.append(blob.data(), blob.size());
    vl.disk_bytes = blob.size();
    m_->vision_disk_bytes += blob.size();
  };
  auto record_bytes = [&](size_t b) {
    if (host) m_->vision_host_bytes += b;
    else if (!disk) m_->vision_dev_bytes += b;
  };

  // 1. Pre-quantized GGML block weights (e.g. mmproj-Q8_0.gguf / Q4_K / Q6_K): keep packed as-is.
  bool all_packable = true;
  for (int w : ws) all_packable = all_packable && packable(w);
  if (all_packable) {
    for (int w : ws)
      if (weights_[w].activations != weights_[ws[0]].activations)
        throw std::runtime_error(std::string(t(w)->name) + ": mixed activation rounding in vision stack");
    std::vector<std::vector<uint8_t>> disk_datas;
    std::vector<std::vector<uint16_t>> disk_scales;
    std::vector<std::pair<const void*, size_t>> disk_parts;
    for (size_t i = 0; i < ws.size();) {
      size_t end = i + 1;
      while (end < ws.size() && t(ws[end])->dtype == t(ws[i])->dtype) ++end;
      std::vector<int> run(ws.begin() + i, ws.begin() + end);
      const BlockLayout lo = blocks_layout(t(run[0])->dtype);
      const size_t per_row = K / size_t(lo.values);
      const size_t row_bytes = per_row * size_t(lo.stride), row_scales = per_row * size_t(lo.scales);
      size_t run_rows = 0;
      for (int w : run) run_rows += size_t(t(w)->shape[0]);
      if (disk) {
        blocks_init();
        disk_datas.emplace_back(run_rows * row_bytes);
        disk_scales.emplace_back(run_rows * row_scales);
        size_t r0 = 0;
        for (int w : run) {
          pack_rows(w, {}, disk_datas.back().data() + r0 * row_bytes, disk_scales.back().data() + r0 * row_scales,
                    /*host=*/true);
          r0 += size_t(t(w)->shape[0]);
        }
        vl.w.blk.push_back(BlockMat{nullptr, nullptr, t(run[0])->dtype, int(run_rows),
                                    weights_[run[0]].activations == FLYX_ACT_Q8});
        disk_parts.emplace_back(disk_datas.back().data(), disk_datas.back().size());
        disk_parts.emplace_back(disk_scales.back().data(), disk_scales.back().size() * sizeof(uint16_t));
      } else if (host) {
        blocks_init();
        uint8_t* data = m_->host_pinned<uint8_t>(run_rows * row_bytes);
        uint16_t* scales = m_->host_pinned<uint16_t>(run_rows * row_scales);
        size_t r0 = 0;
        for (int w : run) {
          pack_rows(w, {}, data + r0 * row_bytes, scales + r0 * row_scales, /*host=*/true);
          r0 += size_t(t(w)->shape[0]);
        }
        vl.w.blk.push_back(BlockMat{data, scales, t(run[0])->dtype, int(run_rows),
                                    weights_[run[0]].activations == FLYX_ACT_Q8});
      } else {
        vl.w.blk.push_back(run.size() == 1 ? pack(run[0]) : pack_run(run, {}));
      }
      record_bytes(run_rows * (row_bytes + row_scales * sizeof(uint16_t)));
      i = end;
    }
    if (disk) write_disk_blob(disk_parts, VisionLin::kDiskPacked);
    return vl;
  }

  // 2. Pre-quantized NVFP4 weights: keep NVFP4 planes as-is.
  auto is_fp4 = [&](int w) { return t(w)->dtype == FLYX_DT_NVFP4 || t(w)->dtype == FLYX_DT_GGML_NVFP4; };
  const bool fp4 = is_fp4(ws[0]);
  for (int w : ws)
    if (is_fp4(w) != fp4) throw std::runtime_error(std::string(t(w)->name) + ": mixed weight formats in vision stack");
  if (fp4) {
    for (int w : ws)
      if (weights_[w].activations != weights_[ws[0]].activations)
        throw std::runtime_error(std::string(t(w)->name) + ": mixed activation rounding in vision stack");
    vl.a4 = weights_[ws[0]].activations == FLYX_ACT_NVFP4_BF16;
    if (!host && !disk) {
      vl.w = lin_stack(ws);
      record_bytes(total_rows * K / 2 + total_rows * K / 16 + total_rows * sizeof(float));
      return vl;
    }
    if (K % 32) throw std::runtime_error(std::string(t(ws[0])->name) + ": NVFP4 K must be a multiple of 32");
    std::vector<uint8_t> q_tmp, s_tmp;
    std::vector<float> rs_tmp;
    uint8_t *q_dst = nullptr, *s_dst = nullptr;
    float* rs_dst = nullptr;
    if (disk) {
      q_tmp.resize(total_rows * K / 2);
      s_tmp.resize(total_rows * K / 16);
      rs_tmp.resize(total_rows);
      q_dst = q_tmp.data();
      s_dst = s_tmp.data();
      rs_dst = rs_tmp.data();
    } else {
      q_dst = vl.w.q = m_->host_pinned<uint8_t>(total_rows * K / 2);
      s_dst = vl.w.s = m_->host_pinned<uint8_t>(total_rows * K / 16);
      rs_dst = vl.w.rs = m_->host_pinned<float>(total_rows);
    }
    size_t r0 = 0;
    for (int w : ws) {
      const size_t nr = size_t(t(w)->shape[0]);
      if (t(w)->dtype == FLYX_DT_GGML_NVFP4) {
        if (K % 64) throw std::runtime_error(std::string(t(w)->name) + ": GGML NVFP4 K must be a multiple of 64");
        ggml_nvfp4_planes_with(t(w), {}, q_dst + r0 * K / 2, s_dst + r0 * K / 16,
                               [&](size_t n, const auto& fn) { parallel_rows(n, fn); });
        std::fill_n(rs_dst + r0, nr, static_cast<float>(scale_of(w)));
      } else {
        const auto* sc = weights_[w].scale;
        const auto* s2 = weights_[w].scale2;
        if (!sc || !s2 || sc->dtype != FLYX_DT_F8E4M3 || s2->dtype != FLYX_DT_F32)
          throw std::runtime_error(std::string(t(w)->name) + ": bad NVFP4 scales");
        std::memcpy(q_dst + r0 * K / 2, t(w)->data, nr * K / 2);
        std::memcpy(s_dst + r0 * K / 16, sc->data, nr * K / 16);
        std::fill_n(rs_dst + r0, nr, static_cast<const float*>(s2->data)[0]);
      }
      r0 += nr;
    }
    if (disk) {
      write_disk_blob({{q_tmp.data(), q_tmp.size()}, {s_tmp.data(), s_tmp.size()},
                       {rs_tmp.data(), rs_tmp.size() * sizeof(float)}},
                      VisionLin::kDiskNvfp4);
    } else {
      record_bytes(total_rows * K / 2 + total_rows * K / 16 + total_rows * sizeof(float));
    }
    return vl;
  }

  // Row `r` of v as float32, times g (its weight's scale_of; fast paths for BF16 and F32 without one). The row
  // workers call it: v and g are resolved on the calling thread, since t() records the weight as asked.
  auto read_row_f32 = [](const flyx_tensor_view* v, double g, size_t r, size_t cols, float* dst) {
    if (v->dtype == FLYX_DT_BF16 && g == 1) {
      const auto* in = static_cast<const uint16_t*>(v->data) + r * cols;
      for (size_t k = 0; k < cols; ++k) {
        const uint32_t u = uint32_t(in[k]) << 16;
        std::memcpy(dst + k, &u, 4);
      }
    } else if (v->dtype == FLYX_DT_F32 && g == 1) {
      const auto* in = static_cast<const float*>(v->data) + r * cols;
      std::memcpy(dst, in, cols * sizeof(float));
    } else {
      for (size_t k = 0; k < cols; ++k) dst[k] = static_cast<float>(flyx::ops::load(v, r * cols + k) * g);
    }
  };

  // 3. On-the-fly Q8_0 quantization (8.5 bpw, ~46% smaller, zero-padded to K % 32 == 0).
  if (vq == FLYX_VISION_QUANT_Q8) {
    blocks_init();
    const auto layout = VisionQuantLayout::q8(total_rows, K);
    const size_t K_pad = layout.width;
    const size_t blocks_per_row = K_pad / 32;
    vl.K_pad = int(K_pad);
    const size_t pay_bytes = layout.payload;
    const size_t sc_elems = layout.scales / sizeof(uint16_t);
    uint8_t* pay_host = nullptr;
    uint16_t* sc_host = nullptr;
    std::vector<uint8_t> pay_tmp;
    std::vector<uint16_t> sc_tmp;
    if (host) {
      pay_host = m_->host_pinned<uint8_t>(pay_bytes);
      sc_host = m_->host_pinned<uint16_t>(sc_elems);
    } else {
      pay_tmp.resize(pay_bytes);
      sc_tmp.resize(sc_elems);
      pay_host = pay_tmp.data();
      sc_host = sc_tmp.data();
    }
    size_t r0 = 0;
    for (int w : ws) {
      const auto* v = t(w);
      if (!numbers(v)) throw std::runtime_error(std::string(v->name) + ": unsupported vision weight dtype");
      const size_t nr = size_t(v->shape[0]);
      const double g = scale_of(w);
      parallel_rows(nr, [&](size_t a, size_t e) {
        std::vector<float> row(K);
        for (size_t r = a; r < e; ++r) {
          read_row_f32(v, g, r, K, row.data());
          flyx::ops::quantize_row_q8_0(row.data(), int(K), int(K_pad), pay_host + (r0 + r) * K_pad,
                                       sc_host + (r0 + r) * blocks_per_row);
        }
      });
      r0 += nr;
    }
    if (disk) {
      vl.w.blk = {BlockMat{nullptr, nullptr, FLYX_DT_GGML_Q8_0, int(total_rows), true}};
      write_disk_blob({{pay_tmp.data(), pay_bytes}, {sc_tmp.data(), sc_elems * sizeof(uint16_t)}},
                      VisionLin::kDiskPacked);
    } else if (host) {
      vl.w.blk = {BlockMat{pay_host, sc_host, FLYX_DT_GGML_Q8_0, int(total_rows), true}};
      record_bytes(pay_bytes + sc_elems * sizeof(uint16_t));
    } else {
      uint8_t* d_pay = m_->alloc<uint8_t>(pay_bytes);
      uint16_t* d_sc = m_->alloc<uint16_t>(sc_elems);
      upload_staged(d_pay, pay_host, pay_bytes);
      upload_staged(d_sc, sc_host, sc_elems * sizeof(uint16_t));
      vl.w.blk = {BlockMat{d_pay, d_sc, FLYX_DT_GGML_Q8_0, int(total_rows), true}};
      record_bytes(pay_bytes + sc_elems * sizeof(uint16_t));
    }
    return vl;
  }

  // 4. On-the-fly NVFP4 quantization (4.5 bpw, ~70% smaller, zero-padded to K % 64 == 0).
  if (vq == FLYX_VISION_QUANT_NVFP4) {
    const auto layout = VisionQuantLayout::nvfp4(total_rows, K);
    const size_t K_pad = layout.width;
    vl.K_pad = int(K_pad);
    const size_t q_bytes = layout.payload;
    const size_t s_bytes = layout.scales;
    uint8_t *q_host = nullptr, *s_host = nullptr;
    float* rs_host = nullptr;
    std::vector<uint8_t> q_tmp, s_tmp;
    std::vector<float> rs_tmp;
    if (host) {
      q_host = m_->host_pinned<uint8_t>(q_bytes);
      s_host = m_->host_pinned<uint8_t>(s_bytes);
      rs_host = m_->host_pinned<float>(total_rows);
    } else {
      q_tmp.resize(q_bytes);
      s_tmp.resize(s_bytes);
      rs_tmp.resize(total_rows);
      q_host = q_tmp.data();
      s_host = s_tmp.data();
      rs_host = rs_tmp.data();
    }
    size_t r0 = 0;
    for (int w : ws) {
      const auto* v = t(w);
      if (!numbers(v)) throw std::runtime_error(std::string(v->name) + ": unsupported vision weight dtype");
      const size_t nr = size_t(v->shape[0]);
      const double g = scale_of(w);
      parallel_rows(nr, [&](size_t a, size_t e) {
        std::vector<float> row(K);
        for (size_t r = a; r < e; ++r) {
          read_row_f32(v, g, r, K, row.data());
          flyx::ops::quantize_row_nvfp4(row.data(), int(K), int(K_pad), q_host + (r0 + r) * (K_pad / 2),
                                        s_host + (r0 + r) * (K_pad / 16), rs_host + (r0 + r));
        }
      });
      r0 += nr;
    }
    if (disk) {
      write_disk_blob({{q_tmp.data(), q_bytes}, {s_tmp.data(), s_bytes}, {rs_tmp.data(), total_rows * sizeof(float)}},
                      VisionLin::kDiskNvfp4);
    } else if (host) {
      vl.w.q = q_host;
      vl.w.s = s_host;
      vl.w.rs = rs_host;
      record_bytes(q_bytes + s_bytes + total_rows * sizeof(float));
    } else {
      vl.w.q = m_->alloc<uint8_t>(q_bytes);
      vl.w.s = m_->alloc<uint8_t>(s_bytes);
      vl.w.rs = m_->alloc<float>(total_rows);
      upload_staged(vl.w.q, q_host, q_bytes);
      upload_staged(vl.w.s, s_host, s_bytes);
      CK(cudaMemcpy(vl.w.rs, rs_host, total_rows * sizeof(float), cudaMemcpyHostToDevice));
      record_bytes(q_bytes + s_bytes + total_rows * sizeof(float));
    }
    return vl;
  }

  // 5. Exact BF16 (disk, host pinned, or GPU resident).
  if (disk) {
    std::vector<bf16> tmp(total_rows * K);
    size_t off = 0;
    for (int w : ws) {
      put_bf16(tmp.data() + off, w, {}, /*host=*/true);
      off += numel(t(w));
    }
    write_disk_blob({{tmp.data(), tmp.size() * sizeof(bf16)}}, VisionLin::kDiskBf16);
  } else if (host) {
    bf16* p = m_->host_pinned<bf16>(total_rows * K);
    size_t off = 0;
    for (int w : ws) {
      put_bf16(p + off, w, {}, /*host=*/true);
      off += numel(t(w));
    }
    vl.w.w = p;
    record_bytes(total_rows * K * sizeof(bf16));
  } else {
    vl.w.w = stack(ws);
    record_bytes(total_rows * K * sizeof(bf16));
  }
  return vl;
}

// ---- GGML block weights, packed ------------------------------------------------------------
// The file's blocks become payloads and scales (blocks_pack) through host
// buffers of a few megabytes, in the row order the kernels want; the device
// then holds the bytes the file has, not the 16 bits a weight of bf16.
BlockMat WeightLoader::pack(int w, const RowOrder& order) {
  if (!order)
    if (auto it = dense_.packs.find(w); it != dense_.packs.end()) return it->second;
  const BlockMat b = pack_run({w}, {order});
  if (!order) dense_.packs[w] = b;
  return b;
}

// Tensors of one block type and width, one after the other in one allocation: one matrix of all their rows
// (host: in host memory, host_alloc).
BlockMat WeightLoader::pack_run(const std::vector<int>& ws, const std::vector<RowOrder>& orders, bool host) {
  blocks_init();  // the decoders' tables, before any round is captured
  const auto* first = t(ws[0]);
  const BlockLayout l = blocks_layout(first->dtype);
  const size_t per_row = size_t(first->shape[1]) / size_t(l.values);
  const size_t row_bytes = per_row * size_t(l.stride), row_scales = per_row * size_t(l.scales);
  size_t total = 0;
  for (int w : ws) {
    if (t(w)->dtype != first->dtype || t(w)->shape[1] != first->shape[1])
      throw std::runtime_error(std::string(t(w)->name) + ": a run of packed tensors differs in block type or width");
    total += size_t(t(w)->shape[0]);
  }
  for (int w : ws)
    if (weights_[w].activations != weights_[ws[0]].activations)
      throw std::runtime_error(std::string(t(w)->name) + ": a run of packed tensors differs in how it rounds inputs");
  const bool use_slab = (m_->slab_sink != nullptr);
  const bool to_host = host || (use_slab && !m_->slab_sink->device);
  auto* data = (host && !use_slab) ? m_->host_alloc<uint8_t>(total * row_bytes) : m_->alloc<uint8_t>(total * row_bytes);
  auto* scales = (host && !use_slab) ? m_->host_alloc<uint16_t>(total * row_scales) : m_->alloc<uint16_t>(total * row_scales);
  size_t r_first = 0;
  for (size_t i = 0; i < ws.size(); ++i) {
    pack_rows(ws[i], i < orders.size() ? orders[i] : RowOrder{}, data + r_first * row_bytes,
              scales + r_first * row_scales, to_host);
    r_first += size_t(t(ws[i])->shape[0]);
  }
  return block_mat(data, scales, first->dtype, int(total), weights_[ws[0]].activations);
}

void parallel_rows(size_t n, const std::function<void(size_t, size_t)>& fn) {
  const size_t parts = std::min(RowPool::default_threads(), n);
  if (parts <= 1) {
    if (n) fn(0, n);
    return;
  }
  RowPool pool(parts);
  pool.run(n, fn);
}

LoadStaging::LoadStaging() {
  for (Slot& slot : slots) {
    CK(cudaHostAlloc(&slot.buf, kBytes, cudaHostAllocDefault));
    CK(create_event_flags(&slot.done, cudaEventDisableTiming));
  }
  CK(create_stream_flags(&st, cudaStreamDefault));  // a blocking stream: work on the legacy stream after waits for its copies
}

LoadStaging::~LoadStaging() {
  if (st) cudaStreamSynchronize(st);
  if (gains_buf) cudaFreeHost(gains_buf);
  if (d_qout_data) cudaFree(d_qout_data);
  if (d_qout_scales) cudaFree(d_qout_scales);
  if (d_qout_rs) cudaFree(d_qout_rs);
  for (int i = 0; i < 2; ++i) {
    if (d_quant[i]) cudaFree(d_quant[i]);
  }
  if (st) cudaStreamDestroy(st);
}

void LoadStaging::ensure_quant_host_out(size_t data_bytes, size_t scales_bytes, size_t rs_elems) {
  auto grow = [&](auto*& ptr, size_t& cap, size_t need) {
    if (need <= cap) return;
    if (st) CK(cudaStreamSynchronize(st));
    if (ptr) {
      cudaFree(ptr);
      ptr = nullptr;
      cap = 0;
    }
    ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(device_malloc(need * sizeof(*ptr)));
    cap = need;
  };
  grow(d_qout_data, d_qout_data_cap, data_bytes);
  grow(d_qout_scales, d_qout_scales_cap, scales_bytes);
  grow(d_qout_rs, d_qout_rs_cap, rs_elems);
}

const float* LoadStaging::stage_gains(const float* src, size_t count) {
  if (count == 0) return nullptr;
  if (!gains_buf || count > gains_cap) {
    if (st) CK(cudaStreamSynchronize(st));
    if (gains_buf) cudaFreeHost(gains_buf);
    gains_buf = nullptr;
    gains_cap = std::max<size_t>(size_t(65536), count);
    gains_off = 0;
    CK(cudaHostAlloc(&gains_buf, gains_cap * sizeof(float), cudaHostAllocDefault));
  } else if (gains_off + count > gains_cap) {
    if (st) CK(cudaStreamSynchronize(st));
    gains_off = 0;
  }
  float* dst = gains_buf + gains_off;
  std::memcpy(dst, src, count * sizeof(float));
  gains_off += count;
  return dst;
}

void LoadStaging::ensure_quant_staging(size_t min_bytes) {
  min_bytes = (min_bytes + 255) / 256 * 256;
  if (d_quant[0] && d_quant_bytes >= min_bytes) return;
  if (d_quant[0] || d_quant[1]) {
    if (st) CK(cudaStreamSynchronize(st));
    for (int i = 0; i < 2; ++i) {
      if (d_quant[i]) cudaFree(d_quant[i]);
      d_quant[i] = nullptr;
    }
    d_quant_bytes = 0;
  }
  const size_t tries[] = {std::max(kQuantBytes, min_bytes), std::max(size_t(4) << 20, min_bytes),
                          std::max(size_t(1) << 20, min_bytes), min_bytes};
  for (size_t idx = 0; idx < 4; ++idx) {
    const size_t sz = tries[idx];
    if (idx > 0 && sz == tries[idx - 1]) continue;
    try {
      d_quant[0] = static_cast<bf16*>(device_malloc(sz));
      d_quant[1] = static_cast<bf16*>(device_malloc(sz));
      d_quant_bytes = sz;
      return;
    } catch (const OutOfDeviceMemory&) {
      for (int i = 0; i < 2; ++i) {
        if (d_quant[i]) cudaFree(d_quant[i]);
        d_quant[i] = nullptr;
      }
      if (idx == 3 || sz == min_bytes) throw;
    }
  }
}

// One tensor's rows packed at data and scales: laid out by parallel_rows, into host memory directly (host) or into a
// staging buffer whose copy to the device runs while the next buffer is laid out.
void WeightLoader::pack_rows(int w, const RowOrder& order, uint8_t* data, uint16_t* scales, bool host) {
  const auto* v = t(w);
  if (m_->slab_sink && m_->slab_sink->measure_only) return;
  const BlockLayout l = blocks_layout(v->dtype);
  const size_t rows = size_t(v->shape[0]), per_row = size_t(v->shape[1]) / size_t(l.values);
  const size_t row_bytes = per_row * size_t(l.stride), row_scales = per_row * size_t(l.scales);
  const auto* file = static_cast<const uint8_t*>(v->data);
  const size_t file_row = per_row * size_t(l.bytes);
  const int dtype = v->dtype;
  // Rows r0 .. r0 + n - 1 of the upload at hp, hs.  In file order they are read from `piece`, the file's rows from
  // row `first` on (the core's read of them, or the mapping); in another order from the mapping.
  auto lay_out = [&](const uint8_t* piece, size_t first, size_t r0, size_t n, uint8_t* hp, uint16_t* hs) {
    if (!order) {
      blocks_pack(dtype, piece + (r0 - first) * file_row, n * per_row, hp, hs);
      return;
    }
    for (size_t r = 0; r < n; ++r)
      blocks_pack(dtype, file + order(r0 + r) * file_row, per_row, hp + r * row_bytes, hs + r * row_scales);
  };
  auto rows_of = [&](size_t r0, size_t n) {
    return order ? FileReads::Range(nullptr, 0, file + r0 * file_row) : reads_.get(file + r0 * file_row, n * file_row);
  };
  times_.file_bytes += rows * file_row;
  if (host) {  // page-locked host memory the kernels read in place: no copy
    const double t0 = load_clock();
    // In pieces of a staging slot's file bytes where the core reads the file (one read each), whole otherwise.
    const size_t piece_rows =
        reads_.active() && !order ? std::max<size_t>(1, LoadStaging::kBytes / std::max<size_t>(1, file_row)) : rows;
    for (size_t r0 = 0; r0 < rows && !order; r0 += piece_rows)
      reads_.ahead(file, file + r0 * file_row, std::min(piece_rows, rows - r0) * file_row);
    for (size_t r0 = 0; r0 < rows; r0 += piece_rows) {
      const size_t n = std::min(piece_rows, rows - r0);
      auto piece = rows_of(r0, n);
      const uint8_t* at = piece.data();
      parallel_rows(n, [&](size_t a, size_t b) {
        lay_out(at, r0, r0 + a, b - a, data + (r0 + a) * row_bytes, scales + (r0 + a) * row_scales);
      });
    }
    times_.pack_s += load_clock() - t0;
    return;
  }
  if (!staging_) staging_ = std::make_unique<LoadStaging>();
  LoadStaging& S = *staging_;
  const size_t scale_bytes = row_scales * sizeof(uint16_t);
  const size_t chunk = std::max<size_t>(1, (LoadStaging::kBytes - 16) / (row_bytes + scale_bytes));
  if (row_bytes + scale_bytes + 16 > LoadStaging::kBytes)
    throw std::runtime_error(std::string(v->name) + ": a row larger than the load's staging buffer");
  for (size_t r0 = 0; r0 < rows && !order; r0 += chunk)
    reads_.ahead(file, file + r0 * file_row, std::min(chunk, rows - r0) * file_row);
  for (size_t r0 = 0; r0 < rows; r0 += chunk) {
    const size_t n = std::min(chunk, rows - r0);
    const int b = S.next;
    S.next ^= 1;
    const double t0 = load_clock();
    CK(cudaEventSynchronize(S.slots[b].done));  // the buffer's last copy is done
    const double t1 = load_clock();
    auto piece = rows_of(r0, n);
    const uint8_t* at = piece.data();
    const double t2 = load_clock();
    uint8_t* hp = S.slots[b].buf;
    auto* hs = reinterpret_cast<uint16_t*>(hp + (n * row_bytes + 15) / 16 * 16);
    parallel_rows(n, [&](size_t a, size_t e) { lay_out(at, r0, r0 + a, e - a, hp + a * row_bytes, hs + a * row_scales); });
    CK(cudaMemcpyAsync(data + r0 * row_bytes, hp, n * row_bytes, cudaMemcpyHostToDevice, S.st));
    CK(cudaMemcpyAsync(scales + r0 * row_scales, hs, n * scale_bytes, cudaMemcpyHostToDevice, S.st));
    CK(cudaEventRecord(S.slots[b].done, S.st));
    times_.copy_s += t1 - t0;
    times_.read_s += t2 - t1;
    times_.pack_s += load_clock() - t2;
  }
}

}  // namespace flyx::cuda
