// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Weights onto the device, and the NVFP4 and Q8_0 copies drafting reads.
#include "backends/cuda/loader/loader.h"
#include "backends/cuda/loader/paged_group_layout.h"

#include "backends/cuda/runtime/row_pool.h"
#include "backends/cuda/runtime/offload/expert_store.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <span>

#include "backends/cuda/loader/exact_bf16.h"
#include "backends/cuda/runtime/cuda_alloc.h"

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

// Whether drafts pick their candidates from a 1-bit copy of head h (draft_pick, draft_head=pick): a head of whole
// groups of 128 values and kDraftPickFloats tokens or more, bf16 or packed (GGML blocks or NVFP4 planes), of any
// width (the 1-bit scans take K a span of 128 at a time, draft_score_bf16 a bf16 candidate row 4096 values at a time).
bool want_sign_head(const HeadBlock& h, const BackendOptions& o) {
  const bool packed = h.wb.data || h.wn.q;
  return !o.full_draft_head && (h.w || packed) && h.hidden % 128 == 0 && h.vocab >= kDraftPickFloats;
}

// Compute a 1-bit SignHead for a bf16 matrix (w), a packed GGML BlockMat (wb) or NVFP4 planes (fp4: q, s, rs) into
// pre-allocated dst_bits / dst_scales (in device memory when to_device is true, else host memory via temporary GPU
// staging).  Packed rows are made float32 a run at a time (embed_blocks, embed_fp4) and signed from those values.
bool build_sign_head_into(flyx_bmodel* m, const bf16* w, const BlockMat* wb, int N, int K, uint32_t* dst_bits,
                          bf16* dst_scales, bool to_device, const char* what, const Lin* fp4) {
  const bool fp4_rows = fp4 && fp4->q && fp4->s && fp4->rs;
  if ((!w && !(wb && wb->data) && !fp4_rows) || N < kDraftPickFloats || K % 128 != 0 || !dst_bits || !dst_scales)
    return false;
  const size_t tiled = size_t(N + 255) / 256 * 256;  // whole tiles of 256 rows
  const size_t bits_bytes = tiled * size_t(K) / 32 * sizeof(uint32_t);
  const size_t scales_bytes = tiled * size_t(K) / 64 * sizeof(bf16);
  // Device allocations and host ids outlive stream_g so unwinding always syncs st before freeing them.
  struct DeviceGuard {
    void* p = nullptr;
    ~DeviceGuard() {
      if (p) cudaFree(p);
    }
  } tmp_bits_g, tmp_scales_g, dids_g, rows_g;
  std::vector<int> ids;
  struct StreamGuard {
    cudaStream_t st = nullptr;
    ~StreamGuard() {
      if (st) {
        (void)cudaStreamSynchronize(st);
        cudaStreamDestroy(st);
      }
    }
  } stream_g;
  if (create_stream_flags(&stream_g.st, cudaStreamDefault) != cudaSuccess) {
    stream_g.st = nullptr;
    (void)cudaGetLastError();
    return false;
  }
  cudaStream_t st = stream_g.st;
  SignHead dev_out{dst_bits, dst_scales};
  if (!to_device) {
    if (cuda_alloc_device(&tmp_bits_g.p, bits_bytes) != cudaSuccess ||
        cuda_alloc_device(&tmp_scales_g.p, scales_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      if (m->verbose)
        std::fprintf(stderr, "flyx-cuda: no room to build 1-bit %s (%.0f MiB); reading full matrix\n", what,
                     double(bits_bytes + scales_bytes) / 1048576.0);
      return false;
    }
    dev_out.bits = static_cast<uint32_t*>(tmp_bits_g.p);
    dev_out.scales = static_cast<bf16*>(tmp_scales_g.p);
  }
  if (w) {
    make_sign_head(w, N, K, &dev_out, st);
  } else {
    constexpr int kRun = 1024;
    const int run_rows = std::min(kRun, N);
    if (cuda_alloc_device(&dids_g.p, sizeof(int) * size_t(N)) != cudaSuccess ||
        cuda_alloc_device(&rows_g.p, sizeof(float) * size_t(run_rows) * size_t(K)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    ids.resize(size_t(N));
    for (int i = 0; i < N; ++i) ids[size_t(i)] = i;
    int* dids = static_cast<int*>(dids_g.p);
    float* rows = static_cast<float*>(rows_g.p);
    CK(cudaMemcpyAsync(dids, ids.data(), sizeof(int) * size_t(N), cudaMemcpyHostToDevice, st));
    for (int n0 = 0; n0 < N; n0 += kRun) {
      const int n = std::min(kRun, N - n0);
      if (wb && wb->data) embed_blocks(dids + n0, *wb, K, rows, n, st);
      else embed_fp4(dids + n0, fp4->q, fp4->s, fp4->rs, K, rows, n, st);
      make_sign_head_rows(rows, n0, n, K, &dev_out, st);
    }
  }
  if (!to_device) {
    CK(cudaMemcpyAsync(dst_bits, dev_out.bits, bits_bytes, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(dst_scales, dev_out.scales, scales_bytes, cudaMemcpyDeviceToHost, st));
  }
  CK(cudaStreamSynchronize(st));
  if (m->verbose)
    std::fprintf(stderr, "flyx-cuda: 1-bit %s (%.1f MB) for two-stage draft screening\n", what,
                 sign_head_bytes(N, K) / 1e6);
  return true;
}

namespace {

inline size_t align16(size_t x) { return (x + 15) & ~size_t(15); }

// Whether `ptr` is registered/page-locked host memory that supports truly asynchronous D2H DMA without driver-side
// host blocking. Unregistered/pageable buffers return false so callers stage D2H through pinned LoadStaging slots.
bool is_pinned_host(const void* ptr) {
  if (!ptr) return true;
  cudaPointerAttributes attr{};
  if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return attr.type == cudaMemoryTypeHost;
}

// Pipelined device-to-host transfer of quantized row chunks (NVFP4: data + scales + rs; Q8_0: data + scales).
// Pinned host destinations receive direct async D2H on staging_->st; pageable destinations bounce through a disjoint
// slice of LoadStaging::slots[b].buf and are copied out on slot reuse + finish() so D2H never stalls the CPU loop.
struct QuantHostPipe {
  LoadStaging& S;
  uint8_t* dst_data = nullptr;
  uint8_t* dst_scales = nullptr;
  float* dst_rs = nullptr;
  size_t data_row = 0;
  size_t scales_row = 0;
  bool has_rs = false;
  bool active = false;
  bool bounce = false;
  bool any_direct = false;
  bool finished = false;
  struct Pending {
    size_t dst_row = 0;
    size_t nr = 0;
    const uint8_t* data = nullptr;
    const uint8_t* scales = nullptr;
    const float* rs = nullptr;
  } pending[2]{};

  QuantHostPipe(LoadStaging& staging, bool to_host, uint8_t* data, uint8_t* scales, float* rs, size_t data_r,
                size_t scales_r, size_t max_in_row)
      : S(staging),
        dst_data(data),
        dst_scales(scales),
        dst_rs(rs),
        data_row(data_r),
        scales_row(scales_r),
        has_rs(rs != nullptr),
        active(to_host) {
    if (!active) return;
    const bool direct = is_pinned_host(dst_data) && is_pinned_host(dst_scales) && is_pinned_host(dst_rs);
    bounce = !direct && (max_in_row + out_row() + 64 <= LoadStaging::kBytes);
  }
  QuantHostPipe(const QuantHostPipe&) = delete;
  QuantHostPipe& operator=(const QuantHostPipe&) = delete;
  ~QuantHostPipe() {
    if (!finished && active) (void)cudaStreamSynchronize(S.st);
  }

  size_t out_row() const { return data_row + scales_row + (has_rs ? sizeof(float) : 0); }

  template <class CopyFn>
  void drain_slot(int b, CopyFn&& copy_fn) {
    CK(cudaEventSynchronize(S.slots[b].done));
    if (!pending[b].nr) return;
    const size_t r = pending[b].dst_row;
    const size_t n = pending[b].nr;
    copy_fn(dst_data + r * data_row, pending[b].data, n * data_row);
    copy_fn(dst_scales + r * scales_row, pending[b].scales, n * scales_row);
    if (has_rs) std::memcpy(dst_rs + r, pending[b].rs, n * sizeof(float));
    pending[b].nr = 0;
  }

  // Queue D2H from S.d_qout_* for `n` rows at `dst_row`, placing bounced planes after `in_end` in slot `b`.
  void issue_d2h(int b, size_t dst_row, size_t n, size_t in_end) {
    if (bounce) {
      uint8_t* base = S.slots[b].buf;
      const size_t off1 = align16(in_end);
      uint8_t* h_data = base + off1;
      const size_t off2 = align16(off1 + n * data_row);
      uint8_t* h_scales = base + off2;
      float* h_rs = nullptr;
      CK(cudaMemcpyAsync(h_data, S.d_qout_data, n * data_row, cudaMemcpyDeviceToHost, S.st));
      CK(cudaMemcpyAsync(h_scales, S.d_qout_scales, n * scales_row, cudaMemcpyDeviceToHost, S.st));
      if (has_rs) {
        const size_t off3 = align16(off2 + n * scales_row);
        h_rs = reinterpret_cast<float*>(base + off3);
        CK(cudaMemcpyAsync(h_rs, S.d_qout_rs, n * sizeof(float), cudaMemcpyDeviceToHost, S.st));
      }
      CK(cudaEventRecord(S.slots[b].done, S.st));
      pending[b] = {dst_row, n, h_data, h_scales, h_rs};
    } else {
      CK(cudaMemcpyAsync(dst_data + dst_row * data_row, S.d_qout_data, n * data_row, cudaMemcpyDeviceToHost, S.st));
      CK(cudaMemcpyAsync(dst_scales + dst_row * scales_row, S.d_qout_scales, n * scales_row, cudaMemcpyDeviceToHost,
                         S.st));
      if (has_rs) {
        CK(cudaMemcpyAsync(dst_rs + dst_row, S.d_qout_rs, n * sizeof(float), cudaMemcpyDeviceToHost, S.st));
      }
      CK(cudaEventRecord(S.slots[b].done, S.st));
      any_direct = true;
    }
  }

  template <class CopyFn>
  void finish(CopyFn&& copy_fn) {
    if (bounce) {
      const int oldest = S.next;
      if (pending[oldest].nr) drain_slot(oldest, copy_fn);
      if (pending[oldest ^ 1].nr) drain_slot(oldest ^ 1, copy_fn);
    } else if (any_direct) {
      CK(cudaStreamSynchronize(S.st));
    }
    finished = true;
  }
};

// Host plane buffer for vision_lin_stack: either pinned host memory (owned by flyx_bmodel) or a temporary vector
// (for disk blobs or CPU-quantized staging prior to device upload). Move-safe: never stores an internal pointer.
template <class T>
struct VisionPlaneBuf {
  std::vector<T> tmp;
  T* pinned = nullptr;
  size_t count = 0;
  T* data() { return pinned ? pinned : tmp.data(); }
  const T* data() const { return pinned ? pinned : tmp.data(); }
  size_t bytes() const { return count * sizeof(T); }
};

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

void WeightLoader::parallel_memcpy(void* dst, const void* src, size_t bytes) {
  if (bytes == 0) return;
  constexpr size_t kStripe = size_t(1) << 20;  // 1 MiB stripes keep page faults and memory channels busy
  if (bytes <= kStripe) {
    std::memcpy(dst, src, bytes);
    return;
  }
  auto* out = static_cast<uint8_t*>(dst);
  const auto* in = static_cast<const uint8_t*>(src);
  const size_t stripes = (bytes + kStripe - 1) / kStripe;
  parallel_rows(stripes, [&](size_t a, size_t e) {
    const size_t p0 = a * kStripe;
    const size_t p1 = std::min(bytes, e * kStripe);
    std::memcpy(out + p0, in + p0, p1 - p0);
  });
}

void WeightLoader::copy_host_from_file(void* dst, const void* src, size_t bytes, bool use_reads) {
  if (bytes == 0) return;
  if (!use_reads || !reads_.active()) {
    parallel_memcpy(dst, src, bytes);
    return;
  }
  const auto* in = static_cast<const uint8_t*>(src);
  auto* out = static_cast<uint8_t*>(dst);
  for (size_t off = 0; off < bytes; off += LoadStaging::kBytes)
    reads_.ahead(in, in + off, std::min(LoadStaging::kBytes, bytes - off));
  for (size_t off = 0; off < bytes; off += LoadStaging::kBytes) {
    const size_t n = std::min(LoadStaging::kBytes, bytes - off);
    auto piece = reads_.get(in + off, n);
    parallel_memcpy(out + off, piece.data(), n);
  }
}

void WeightLoader::upload_f32_fill(float* dst, size_t count, float value, bool to_host) {
  if (count == 0) return;
  if (to_host) {
    std::fill_n(dst, count, value);
    return;
  }
  if (!staging_) {
    std::vector<float> g(count, value);
    CK(cudaMemcpy(dst, g.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    return;
  }
  LoadStaging& S = *staging_;
  const size_t chunk = LoadStaging::kBytes / sizeof(float);
  for (size_t off = 0; off < count; off += chunk) {
    const size_t n = std::min(chunk, count - off);
    const int b = S.next;
    S.next ^= 1;
    CK(cudaEventSynchronize(S.slots[b].done));
    auto* h = reinterpret_cast<float*>(S.slots[b].buf);
    std::fill_n(h, n, value);
    CK(cudaMemcpyAsync(dst + off, h, n * sizeof(float), cudaMemcpyHostToDevice, S.st));
    CK(cudaEventRecord(S.slots[b].done, S.st));
  }
}

void WeightLoader::upload_nvfp4_planes(int w, const RowOrder& order, uint8_t* dst_q, uint8_t* dst_s, float* dst_rs,
                                       bool to_host) {
  const auto* v = t(w);
  const size_t nr = size_t(v->shape[0]);
  const size_t K = size_t(v->shape[1]);
  if (v->dtype == FLYX_DT_GGML_NVFP4) {  // repacked on the host: in the row order the kernels want
    if (K % 64) throw std::runtime_error(std::string(v->name) + ": GGML NVFP4 K must be a multiple of 64");
    const float gain = static_cast<float>(scale_of(w));
    if (to_host) {
      ggml_nvfp4_planes_with(v, order, dst_q, dst_s, [&](size_t n, const auto& fn) { parallel_rows(n, fn); });
      std::fill_n(dst_rs, nr, gain);
      return;
    }
    const size_t per_row = K / 64;
    const size_t q_row = K / 2;
    const size_t s_row = K / 16;
    const size_t file_row = per_row * 36;
    const size_t total_bytes = nr * (q_row + s_row);
    // Keep tiny tensors off LoadStaging when no staging pool exists yet, matching upload_staged().
    if ((!staging_ && total_bytes < (size_t(1) << 20)) || (q_row + s_row + sizeof(float) + 32 > LoadStaging::kBytes)) {
      std::vector<uint8_t> q(nr * q_row), sc(nr * s_row);
      ggml_nvfp4_planes_with(v, order, q.data(), sc.data(), [&](size_t n, const auto& fn) { parallel_rows(n, fn); });
      upload_staged(dst_q, q.data(), q.size());
      upload_staged(dst_s, sc.data(), sc.size());
      upload_f32_fill(dst_rs, nr, gain, /*to_host=*/false);
      return;
    }
    if (!staging_) staging_ = std::make_unique<LoadStaging>();
    LoadStaging& S = *staging_;
    const size_t chunk = std::max<size_t>(1, (LoadStaging::kBytes - 32) / (q_row + s_row + sizeof(float)));
    const auto* file = static_cast<const uint8_t*>(v->data);
    times_.file_bytes += nr * file_row;
    for (size_t r0 = 0; r0 < nr && !order; r0 += chunk)
      reads_.ahead(file, file + r0 * file_row, std::min(chunk, nr - r0) * file_row);
    for (size_t r0 = 0; r0 < nr; r0 += chunk) {
      const size_t n = std::min(chunk, nr - r0);
      const int b = S.next;
      S.next ^= 1;
      const double t0 = load_clock();
      CK(cudaEventSynchronize(S.slots[b].done));
      const double t1 = load_clock();
      auto piece =
          order ? FileReads::Range(nullptr, 0, file + r0 * file_row) : reads_.get(file + r0 * file_row, n * file_row);
      const uint8_t* at = piece.data();
      const double t2 = load_clock();
      uint8_t* hq = S.slots[b].buf;
      uint8_t* hs = hq + align16(n * q_row);
      auto* hrs = reinterpret_cast<float*>(hs + align16(n * s_row));
      parallel_rows(n, [&](size_t a, size_t e) {
        if (!order) {
          pack_expert_nvfp4(at + a * file_row, (e - a) * per_row, hq + a * q_row, hs + a * s_row);
        } else {
          for (size_t r = a; r < e; ++r)
            pack_expert_nvfp4(file + order(r0 + r) * file_row, per_row, hq + r * q_row, hs + r * s_row);
        }
      });
      std::fill_n(hrs, n, gain);
      CK(cudaMemcpyAsync(dst_q + r0 * q_row, hq, n * q_row, cudaMemcpyHostToDevice, S.st));
      CK(cudaMemcpyAsync(dst_s + r0 * s_row, hs, n * s_row, cudaMemcpyHostToDevice, S.st));
      CK(cudaMemcpyAsync(dst_rs + r0, hrs, n * sizeof(float), cudaMemcpyHostToDevice, S.st));
      CK(cudaEventRecord(S.slots[b].done, S.st));
      times_.copy_s += t1 - t0;
      times_.read_s += t2 - t1;
      times_.pack_s += load_clock() - t2;
    }
    return;
  }
  if (order) throw std::runtime_error(std::string(v->name) + ": NVFP4 rows are uploaded as stored");
  const auto* sc = weights_[w].scale;
  const auto* s2 = weights_[w].scale2;
  if (!sc || !s2 || sc->dtype != FLYX_DT_F8E4M3 || s2->dtype != FLYX_DT_F32)
    throw std::runtime_error(std::string(v->name) + ": bad NVFP4 scales");
  const float gain = static_cast<const float*>(s2->data)[0];
  if (to_host) {
    copy_host_from_file(dst_q, v->data, nr * K / 2, /*use_reads=*/nr * K / 2 >= (size_t(1) << 20));
    copy_host_from_file(dst_s, sc->data, nr * K / 16, /*use_reads=*/nr * K / 16 >= (size_t(1) << 20));
    std::fill_n(dst_rs, nr, gain);
  } else {
    upload_staged(dst_q, v->data, nr * K / 2);
    upload_staged(dst_s, sc->data, nr * K / 16);
    upload_f32_fill(dst_rs, nr, gain, /*to_host=*/false);
  }
}

void WeightLoader::upload_staged(void* dst, const void* src, size_t bytes) {
  if (bytes == 0 || (m_->slab_sink && m_->slab_sink->measure_only)) return;
  if (m_->slab_sink && !m_->slab_sink->device) {
    copy_host_from_file(dst, src, bytes, /*use_reads=*/bytes >= (size_t(1) << 20));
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
  for (size_t off = 0; off < bytes; off += LoadStaging::kBytes)
    reads_.ahead(in, in + off, std::min(LoadStaging::kBytes, bytes - off));
  for (size_t off = 0; off < bytes; off += LoadStaging::kBytes) {
    const size_t n = std::min(LoadStaging::kBytes, bytes - off);
    const int b = S.next;
    S.next ^= 1;
    CK(cudaEventSynchronize(S.slots[b].done));
    auto piece = reads_.get(in + off, n);
    parallel_memcpy(S.slots[b].buf, piece.data(), n);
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
      copy_host_from_file(dst, v->data, bytes, /*use_reads=*/true);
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
    } else {
      upload_nvfp4_planes(w, order, L.q + r0 * K / 2, L.s + r0 * K / 16, L.rs + r0, to_host);
    }
    r0 += nr;
  }
  if (rows_out) *rows_out = int(rows);
  if (!any_order) dense_.lins[ws] = L;
  return L;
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

// The NVFP4 or GGML-block rows of `copy` packed a chunk at a time (pack_expert_nvfp4, blocks_pack and blocks_e8m0)
// from the core's reads (or the mapping) into the runs `plan` supplies for each chunk: host runs are packed directly
// into their destination slabs inside the worker pool (zero staging copy, parallel first-touch); device runs pack
// into double-buffered LoadStaging slots and copy asynchronously on staging_->st. Single shared path for both
// expert_mat and expert_into.
void WeightLoader::pack_expert_chunks(const std::vector<int>& ws, const ExpertCopy& copy, const ExpertLayout& layout,
                                      const std::vector<size_t>& part_rows,
                                      const std::vector<const flyx_tensor_view*>& part_views,
                                      const ExpertRunPlan& plan) {
  const bool is_nvfp4 = (layout.format == ExpertLayout::nvfp4);
  if (!is_nvfp4 && layout.format != ExpertLayout::ggml_blocks)
    throw std::logic_error("pack_expert_chunks: an unpacked layout");

  const size_t N = copy.N, K = copy.K, total_rows = layout.rows, file_row = copy.file_row;
  const auto order = copy.order;
  const size_t q_row = layout.payload_row, s_row = layout.scales_row, e8_row = layout.e8_row;
  const flyx_tensor_view* v = part_views.front();
  const int dtype = v->dtype;
  size_t per_row = 0;
  size_t row_scales = 0;
  if (is_nvfp4) {
    per_row = K / 64;
  } else {
    const BlockLayout bl = blocks_layout(dtype);
    per_row = K / size_t(bl.values);
    row_scales = s_row / sizeof(uint16_t);
  }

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
      c.pieces.push_back(reads_.get(file + first * file_row, n * file_row));
      c.first.push_back(first);
    }
    for (auto& piece : c.pieces) c.at.push_back(piece.data());
    return c;
  };
  auto file_at = [&](const ChunkReads& c, size_t r) -> const uint8_t* {
    size_t row = 0;
    const size_t i = expert_stack_source(order, N, part_rows, r, &row);
    if (!c.at.empty()) return c.at[i] + (row - c.first[i]) * file_row;
    return static_cast<const uint8_t*>(part_views[i]->data) + row * file_row;
  };

  times_.file_bytes += total_rows * file_row;
  queue_expert_reads(copy);
  std::vector<ExpertChunkRun> runs;
  std::vector<size_t> dev_from;

  for (size_t r0 = 0; r0 < total_rows; r0 += copy.chunk) {
    const size_t nr = copy.rows_at(r0);
    runs.clear();
    plan(r0, nr, runs);
    dev_from.resize(runs.size());
    size_t dev_rows = 0;
    for (size_t i = 0; i < runs.size(); ++i) {
      dev_from[i] = dev_rows;
      if (runs[i].device) dev_rows += runs[i].rows;
    }

    int slot_idx = -1;
    uint8_t *hq = nullptr, *hs = nullptr, *he = nullptr;
    const double t0 = load_clock();
    if (dev_rows > 0) {
      if (!staging_) staging_ = std::make_unique<LoadStaging>();
      LoadStaging& S = *staging_;
      slot_idx = S.next;
      S.next ^= 1;
      CK(cudaEventSynchronize(S.slots[slot_idx].done));
      // The slot holds the device runs' payloads, scales, and (for MXFP4+MXFP8) E8M0 exponents, 16-byte aligned.
      hq = S.slots[slot_idx].buf;
      hs = hq + align16(dev_rows * q_row);
      he = hs + align16(dev_rows * s_row);
    }
    const double t1 = load_clock();
    const ChunkReads src = chunk_reads(r0, nr);
    const double t2 = load_clock();

    // Single-weight projections in identity order have contiguous rows across the entire chunk: pack each sub-run
    // in one call with zero per-row division or index lookup.
    const uint8_t* flat_in = nullptr;
    if (ws.size() == 1 && order.empty()) {
      flat_in = !src.at.empty() ? src.at[0] : (static_cast<const uint8_t*>(part_views[0]->data) + r0 * file_row);
    }

    parallel_rows(nr, [&](size_t a, size_t e) {
      auto it = std::upper_bound(runs.begin(), runs.end(), a,
                                 [](size_t pos, const ExpertChunkRun& run) { return pos < run.from + run.rows; });
      for (; it != runs.end() && it->from < e; ++it) {
        const size_t lo = std::max(a, it->from);
        const size_t hi = std::min(e, it->from + it->rows);
        if (hi <= lo) continue;
        const size_t n_sub = hi - lo;
        const size_t delta = lo - it->from;
        const size_t ri = size_t(it - runs.begin());
        uint8_t *dq = nullptr, *ds = nullptr, *de = nullptr;
        if (it->device) {
          const size_t d_row = dev_from[ri] + delta;
          dq = hq + d_row * q_row;
          if (s_row) ds = hs + d_row * s_row;
          if (e8_row) de = he + d_row * e8_row;
        } else {
          dq = it->data + delta * q_row;
          if (s_row) ds = it->scales + delta * s_row;
          if (e8_row) de = it->e8 + delta * e8_row;
        }
        if (is_nvfp4) {
          if (flat_in) {
            pack_expert_nvfp4(flat_in + lo * file_row, n_sub * per_row, dq, ds);
          } else {
            for (size_t r = 0; r < n_sub; ++r)
              pack_expert_nvfp4(file_at(src, r0 + lo + r), per_row, dq + r * q_row, ds + r * s_row);
          }
        } else {
          auto* ds16 = reinterpret_cast<uint16_t*>(ds);
          if (flat_in) {
            blocks_pack(dtype, flat_in + lo * file_row, n_sub * per_row, dq, ds16);
          } else if (ws.size() == 1) {
            for (size_t r = 0; r < n_sub;) {
              const size_t take = std::min(n_sub - r, N - (r0 + lo + r) % N);
              blocks_pack(dtype, file_at(src, r0 + lo + r), take * per_row, dq + r * q_row,
                          ds16 ? ds16 + r * row_scales : nullptr);
              r += take;
            }
          } else {
            for (size_t r = 0; r < n_sub; ++r)
              blocks_pack(dtype, file_at(src, r0 + lo + r), per_row, dq + r * q_row,
                          ds16 ? ds16 + r * row_scales : nullptr);
          }
          if (e8_row) {
            for (size_t r = 0; r < n_sub; ++r) {
              const uint8_t* in_row = flat_in ? (flat_in + (lo + r) * file_row) : file_at(src, r0 + lo + r);
              blocks_e8m0(in_row, per_row, de + r * e8_row);
              std::memset(de + r * e8_row + per_row, 0, e8_row - per_row);
            }
          }
        }
      }
    });

    if (dev_rows > 0) {
      LoadStaging& S = *staging_;
      for (size_t i = 0; i < runs.size(); ++i) {
        const ExpertChunkRun& run = runs[i];
        if (!run.device) continue;
        CK(cudaMemcpyAsync(run.data, hq + dev_from[i] * q_row, run.rows * q_row, cudaMemcpyHostToDevice, S.st));
        if (s_row) {
          CK(cudaMemcpyAsync(run.scales, hs + dev_from[i] * s_row, run.rows * s_row, cudaMemcpyHostToDevice, S.st));
        }
        if (e8_row) {
          CK(cudaMemcpyAsync(run.e8, he + dev_from[i] * e8_row, run.rows * e8_row, cudaMemcpyHostToDevice, S.st));
        }
      }
      CK(cudaEventRecord(S.slots[slot_idx].done, S.st));
    }
    times_.copy_s += t1 - t0;
    times_.read_s += t2 - t1;
    times_.pack_s += load_clock() - t2;
  }
}

// Weights [E, N_i, K] of one dtype stacked expert by expert: expert e's rows of the first, then its rows of the
// next (gpt-oss's gate and up, stored apart, as the fused [E, 2 I, K] the kernels read).  Every expert is copied to
// the device.  first_scales: parts with per-expert scales of their own are stacked under the first's (the caller takes
// the others' ratios to them elsewhere); refused otherwise.
ExpertMat WeightLoader::expert_mat(const std::vector<int>& ws, bool first_scales) {
  const int w = ws.front();
  if (auto it = experts_.find(ws); it != experts_.end()) return it->second;
  const auto* v = t(w);
  auto layout = expert_layout(weights_[w], m_->opt.packed_blocks);
  const size_t all = size_t(v->shape[0]), K = size_t(v->shape[2]);
  std::vector<size_t> part_rows;                    // N_i
  std::vector<const flyx_tensor_view*> part_views;  // each part's view
  expert_parts(ws, first_scales, part_rows, part_views);
  const ExpertCopy copy = expert_copy(ws, int(all), false);
  const size_t E = copy.E, N = copy.N;
  const auto order = copy.order;
  auto plane = [&]<class T>(size_t count) -> T* { return m_->alloc<T>(count); };
  layout.rows = all * N;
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
                         [&](size_t r0, size_t nr, std::vector<ExpertChunkRun>& runs) {
                           runs.push_back({0, nr, !host_slab, q_dev + r0 * q_row, s_dev + r0 * s_row, nullptr});
                         });
    }
    auto* gains = upload_expert_scales();
    em = expert_mat_at(layout, v->dtype, weights_[w].activations, int(E), int(N), {q_dev, s_dev, nullptr, gains});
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
    if (!measure_only) {
      pack_expert_chunks(
          ws, copy, layout, part_rows, part_views, [&](size_t r0, size_t nr, std::vector<ExpertChunkRun>& runs) {
            runs.push_back({0, nr, !host_slab, data + r0 * row_bytes,
                            scales ? reinterpret_cast<uint8_t*>(scales + r0 * row_scales) : nullptr,
                            e8 ? e8 + r0 * e8_row : nullptr});
          });
    }
    auto* gains = upload_expert_scales();
    em = expert_mat_at(layout, v->dtype, weights_[w].activations, int(E), int(N),
                       {data, reinterpret_cast<const uint8_t*>(scales), e8, gains});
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
  const size_t all = size_t(v->shape[0]);
  // Every expert, in the file's order: the chunks and file ranges of expert_ahead(ws, all, false).
  const ExpertCopy copy = expert_copy(ws, int(all), false);
  const size_t N = copy.N;
  layout.rows = all * N;
  if (!copy.chunk || !copy.order.empty() || copy.rows != layout.rows)
    throw std::logic_error(std::string(v->name) + ": the expert copy's rows differ from the layout's");
  const size_t q_row = layout.payload_row, s_row = layout.scales_row;
  check_expert_destination(dest, all, size_mul(N, q_row), size_mul(N, s_row), layout.expert_scales != 0, v->name);
  if (layout.format == ExpertLayout::ggml_blocks) blocks_init();

  bool any_device_total = false;
  for (const ExpertGroupTarget& g : dest.groups) any_device_total = any_device_total || g.device;

  pack_expert_chunks(
      ws, copy, layout, part_rows, part_views, [&](size_t r0, size_t nr, std::vector<ExpertChunkRun>& runs) {
        for_each_group_run(dest, N, r0, nr, [&](const ExpertGroupTarget& g, size_t at, size_t from, size_t rows) {
          runs.push_back({from, rows, g.device, g.base + g.data_off + at * q_row,
                          s_row ? g.base + g.scales_off + at * s_row : nullptr, nullptr});
        });
      });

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
  // Double-buffer host packing (and, for pageable host destinations, D2H bounce) through LoadStaging::slots
  // so CPU packing overlaps GPU H2D + dequant + quantize + D2H with zero per-chunk stream syncs.
  if (!staging_) staging_ = std::make_unique<LoadStaging>();
  if (!packed_scratch_) packed_scratch_ = std::make_unique<PackedQuantScratch>();
  LoadStaging& S = *staging_;
  cudaStream_t st = S.st;

  const size_t max_in_row = max_row_bytes + max_row_scales * sizeof(uint16_t);
  if (max_in_row + 16 > LoadStaging::kBytes)
    throw std::runtime_error(std::string(t(ws[0])->name) + ": a row larger than the load's staging buffer");
  QuantHostPipe pipe(S, to_host, L.q, L.s, L.rs, K / 2, K / 16, max_in_row);

  const size_t kRun_f32 = std::max<size_t>(1, (size_t(16) << 20) / std::max<size_t>(1, K * sizeof(float)));
  const size_t kRun_slot = pipe.bounce ? (LoadStaging::kBytes - 64) / std::max<size_t>(1, max_in_row + pipe.out_row())
                                       : (LoadStaging::kBytes - 16) / std::max<size_t>(1, max_in_row);
  const size_t kRun = std::max<size_t>(1, std::min<size_t>({size_t(1024), kRun_f32, kRun_slot}));
  packed_scratch_->ensure(kRun, max_row_bytes, max_row_scales, K, st);
  if (to_host) S.ensure_quant_host_out(kRun * (K / 2), kRun * (K / 16), kRun);

  int* dids = packed_scratch_->dids;
  uint8_t* d_data = packed_scratch_->d_data;
  uint16_t* d_scales = packed_scratch_->d_scales;
  float* f32 = packed_scratch_->f32;
  bf16* b16 = packed_scratch_->b16;
  auto copy_out = [&](void* dst, const void* src, size_t bytes) { parallel_memcpy(dst, src, bytes); };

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
      const int b = S.next;
      S.next ^= 1;
      const double t0 = load_clock();
      pipe.drain_slot(b, copy_out);
      const double t1 = load_clock();

      uint8_t* base = S.slots[b].buf;
      uint8_t* hp = base;
      const size_t off1 = align16(n * row_bytes);
      auto* hs = reinterpret_cast<uint16_t*>(base + off1);
      parallel_rows(n, [&](size_t a, size_t e) {
        if (!order) {
          blocks_pack(dtype, file + (r0 + a) * file_row, (e - a) * per_row, hp + a * row_bytes,
                      row_scales ? hs + a * row_scales : nullptr);
        } else {
          for (size_t r = a; r < e; ++r)
            blocks_pack(dtype, file + order(r0 + r) * file_row, per_row, hp + r * row_bytes,
                        row_scales ? hs + r * row_scales : nullptr);
        }
      });
      times_.copy_s += t1 - t0;
      times_.pack_s += load_clock() - t1;

      CK(cudaMemcpyAsync(d_data, hp, n * row_bytes, cudaMemcpyHostToDevice, st));
      if (row_scales) CK(cudaMemcpyAsync(d_scales, hs, n * row_scales * sizeof(uint16_t), cudaMemcpyHostToDevice, st));
      // For device outputs, S.slots[b].buf is untouched after H2D, so record done before compute to maximize overlap.
      if (!to_host) CK(cudaEventRecord(S.slots[b].done, st));
      const BlockMat chunk_bm{d_data, row_scales ? d_scales : nullptr, dtype, int(n), false};
      embed_blocks(dids, chunk_bm, int(K), f32, int(n), st);
      rows_to_bf16(f32, int(K), int(n), int(K), b16, st);
      if (to_host) {
        quantize_nvfp4(b16, int(n), int(K), S.d_qout_data, S.d_qout_scales, S.d_qout_rs, st);
        pipe.issue_d2h(b, dst_row, n, off1 + n * row_scales * sizeof(uint16_t));
      } else {
        quantize_nvfp4(b16, int(n), int(K), L.q + dst_row * (K / 2), L.s + dst_row * (K / 16), L.rs + dst_row, st);
      }
      dst_row += n;
    }
  }
  pipe.finish(copy_out);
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

  const bool is_nvfp4 = (q == DraftQuant::kNvfp4);
  QuantHostPipe pipe(S, to_host, is_nvfp4 ? fq : q8_payload,
                     is_nvfp4 ? fs : reinterpret_cast<uint8_t*>(q8_scales), is_nvfp4 ? frs : nullptr,
                     is_nvfp4 ? (K / 2) : K, is_nvfp4 ? (K / 16) : (K / 32) * sizeof(uint16_t), row_bytes);

  const size_t dev_chunk = S.d_quant_bytes / row_bytes;
  const size_t host_chunk =
      pipe.bounce ? (LoadStaging::kBytes - 64) / (row_bytes + pipe.out_row()) : LoadStaging::kBytes / row_bytes;
  const size_t chunk = std::max<size_t>(1, std::min(dev_chunk, host_chunk));
  if (to_host) S.ensure_quant_host_out(chunk * pipe.data_row, chunk * pipe.scales_row, pipe.has_rs ? chunk : 0);
  auto copy_out = [&](void* dst, const void* src, size_t bytes) { parallel_memcpy(dst, src, bytes); };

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
      pipe.drain_slot(b, copy_out);
      uint8_t* base = S.slots[b].buf;
      auto* hp = reinterpret_cast<uint16_t*>(base);
      if (v->dtype == FLYX_DT_BF16 && !order && g == 1) {
        const auto* in = static_cast<const uint8_t*>(v->data) + r0 * row_bytes;
        parallel_memcpy(base, in, nr * row_bytes);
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
      const size_t dst_row = r_out + r0;
      if (to_host) {
        if (is_nvfp4) {
          quantize_nvfp4(S.d_quant[b], int(nr), int(K), S.d_qout_data, S.d_qout_scales, S.d_qout_rs, S.st);
        } else {
          quantize_q8_0(S.d_quant[b], int(nr), int(K), S.d_qout_data, reinterpret_cast<uint16_t*>(S.d_qout_scales),
                        S.st);
        }
        pipe.issue_d2h(b, dst_row, nr, nr * row_bytes);
      } else if (is_nvfp4) {
        quantize_nvfp4(S.d_quant[b], int(nr), int(K), fq + dst_row * (K / 2), fs + dst_row * (K / 16), frs + dst_row,
                       S.st);
        CK(cudaEventRecord(S.slots[b].done, S.st));
      } else {
        quantize_q8_0(S.d_quant[b], int(nr), int(K), q8_payload + dst_row * K, q8_scales + dst_row * (K / 32), S.st);
        CK(cudaEventRecord(S.slots[b].done, S.st));
      }
    }
    r_out += nr_all;
  }
  pipe.finish(copy_out);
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
  // FLYX_ACT_F32 (open refuses it on other dtypes): the file's values on float32 inputs in passes of every length
  const bool act_f32 = weights_[w].activations == FLYX_ACT_F32;
  if (v->ndim == 2 && (act_f32 || v->dtype == FLYX_DT_F32 || v->dtype == FLYX_DT_F16 || v->dtype == FLYX_DT_F64)) {
    l.round = round_weight(w, l.w);
    l.f32_inputs = act_f32;
  }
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

VisionLin WeightLoader::vision_lin_stack(const std::vector<int>& ws, int* rows_out, bool exact) {
  if (ws.empty()) return {};
  const bool disk = m_->opt.vision == FLYX_VISION_DEV_DISK;
  const bool host = m_->opt.vision == FLYX_VISION_DEV_HOST;
  const int vq = exact ? FLYX_VISION_QUANT_EXACT : m_->opt.vision_quant;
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

  auto alloc_plane = [&]<class T>(size_t count) -> VisionPlaneBuf<T> {
    VisionPlaneBuf<T> b;
    b.count = count;
    if (count == 0) return b;
    if (host) b.pinned = m_->host_pinned<T>(count);
    else b.tmp.resize(count);
    return b;
  };
  auto commit_nvfp4 = [&](const VisionPlaneBuf<uint8_t>& q, const VisionPlaneBuf<uint8_t>& s,
                          const VisionPlaneBuf<float>& rs) {
    if (disk) {
      write_disk_blob({{q.data(), q.bytes()}, {s.data(), s.bytes()}, {rs.data(), rs.bytes()}},
                      VisionLin::kDiskNvfp4);
    } else if (host) {
      vl.w.q = q.pinned;
      vl.w.s = s.pinned;
      vl.w.rs = rs.pinned;
      record_bytes(q.bytes() + s.bytes() + rs.bytes());
    } else {
      vl.w.q = m_->alloc<uint8_t>(q.count);
      vl.w.s = m_->alloc<uint8_t>(s.count);
      vl.w.rs = m_->alloc<float>(rs.count);
      upload_staged(vl.w.q, q.data(), q.bytes());
      upload_staged(vl.w.s, s.data(), s.bytes());
      upload_staged(vl.w.rs, rs.data(), rs.bytes());
      record_bytes(q.bytes() + s.bytes() + rs.bytes());
    }
  };

  // 1. Pre-quantized GGML block weights (e.g. mmproj-Q8_0.gguf / Q4_K / Q6_K): keep packed as-is.
  bool all_packable = true;
  for (int w : ws) all_packable = all_packable && packable(w);
  if (all_packable) {
    for (int w : ws)
      if (weights_[w].activations != weights_[ws[0]].activations)
        throw std::runtime_error(std::string(t(w)->name) + ": mixed activation rounding in vision stack");
    std::vector<VisionPlaneBuf<uint8_t>> disk_datas;
    std::vector<VisionPlaneBuf<uint16_t>> disk_scales;
    if (disk || host) blocks_init();
    for (size_t i = 0; i < ws.size();) {
      const size_t end = stack_run_end(
          i, ws.size(), [](size_t) { return true; }, [&](size_t j) { return t(ws[j])->dtype; });
      std::vector<int> run(ws.begin() + i, ws.begin() + end);
      const BlockLayout lo = blocks_layout(t(run[0])->dtype);
      const size_t per_row = K / size_t(lo.values);
      const size_t row_bytes = per_row * size_t(lo.stride), row_scales = per_row * size_t(lo.scales);
      size_t run_rows = 0;
      for (int w : run) run_rows += size_t(t(w)->shape[0]);
      if (disk || host) {
        auto data = alloc_plane.operator()<uint8_t>(run_rows * row_bytes);
        auto scales = alloc_plane.operator()<uint16_t>(run_rows * row_scales);
        size_t r0 = 0;
        for (int w : run) {
          pack_rows(w, {}, data.data() + r0 * row_bytes, scales.data() + r0 * row_scales, /*host=*/true);
          r0 += size_t(t(w)->shape[0]);
        }
        vl.w.blk.push_back(BlockMat{disk ? nullptr : data.pinned, disk ? nullptr : scales.pinned, t(run[0])->dtype,
                                    int(run_rows), weights_[run[0]].activations == FLYX_ACT_Q8});
        if (disk) {
          disk_datas.push_back(std::move(data));
          disk_scales.push_back(std::move(scales));
        }
      } else {
        vl.w.blk.push_back(run.size() == 1 ? pack(run[0]) : pack_run(run, {}));
      }
      record_bytes(run_rows * (row_bytes + row_scales * sizeof(uint16_t)));
      i = end;
    }
    if (disk) {
      std::vector<std::pair<const void*, size_t>> disk_parts;
      disk_parts.reserve(disk_datas.size() * 2);
      for (size_t i = 0; i < disk_datas.size(); ++i) {
        disk_parts.emplace_back(disk_datas[i].data(), disk_datas[i].bytes());
        disk_parts.emplace_back(disk_scales[i].data(), disk_scales[i].bytes());
      }
      write_disk_blob(disk_parts, VisionLin::kDiskPacked);
    }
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
    auto q = alloc_plane.operator()<uint8_t>(total_rows * K / 2);
    auto s = alloc_plane.operator()<uint8_t>(total_rows * K / 16);
    auto rs = alloc_plane.operator()<float>(total_rows);
    size_t r0 = 0;
    for (int w : ws) {
      upload_nvfp4_planes(w, {}, q.data() + r0 * K / 2, s.data() + r0 * K / 16, rs.data() + r0, /*to_host=*/true);
      r0 += size_t(t(w)->shape[0]);
    }
    commit_nvfp4(q, s, rs);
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

  // 3 & 4. On-the-fly Q8_0 (8.5 bpw, K % 32) or NVFP4 (4.5 bpw, K % 64) quantization.
  if (vq == FLYX_VISION_QUANT_Q8 || vq == FLYX_VISION_QUANT_NVFP4) {
    const bool is_q8 = (vq == FLYX_VISION_QUANT_Q8);
    if (is_q8) blocks_init();
    const auto layout = is_q8 ? VisionQuantLayout::q8(total_rows, K) : VisionQuantLayout::nvfp4(total_rows, K);
    const size_t K_pad = layout.width;
    vl.K_pad = int(K_pad);
    auto pay = alloc_plane.operator()<uint8_t>(layout.payload);
    auto sc_u16 = alloc_plane.operator()<uint16_t>(is_q8 ? layout.scales / sizeof(uint16_t) : 0);
    auto sc_u8 = alloc_plane.operator()<uint8_t>(is_q8 ? 0 : layout.scales);
    auto rs = alloc_plane.operator()<float>(is_q8 ? 0 : total_rows);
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
          if (is_q8) {
            flyx::ops::quantize_row_q8_0(row.data(), int(K), int(K_pad), pay.data() + (r0 + r) * K_pad,
                                         sc_u16.data() + (r0 + r) * (K_pad / 32));
          } else {
            flyx::ops::quantize_row_nvfp4(row.data(), int(K), int(K_pad), pay.data() + (r0 + r) * (K_pad / 2),
                                          sc_u8.data() + (r0 + r) * (K_pad / 16), rs.data() + (r0 + r));
          }
        }
      });
      r0 += nr;
    }
    if (is_q8) {
      if (disk) {
        vl.w.blk = {BlockMat{nullptr, nullptr, FLYX_DT_GGML_Q8_0, int(total_rows), true}};
        write_disk_blob({{pay.data(), pay.bytes()}, {sc_u16.data(), sc_u16.bytes()}}, VisionLin::kDiskPacked);
      } else if (host) {
        vl.w.blk = {BlockMat{pay.pinned, sc_u16.pinned, FLYX_DT_GGML_Q8_0, int(total_rows), true}};
        record_bytes(pay.bytes() + sc_u16.bytes());
      } else {
        auto* d_pay = m_->alloc<uint8_t>(pay.count);
        auto* d_sc = m_->alloc<uint16_t>(sc_u16.count);
        upload_staged(d_pay, pay.data(), pay.bytes());
        upload_staged(d_sc, sc_u16.data(), sc_u16.bytes());
        vl.w.blk = {BlockMat{d_pay, d_sc, FLYX_DT_GGML_Q8_0, int(total_rows), true}};
        record_bytes(pay.bytes() + sc_u16.bytes());
      }
    } else {
      commit_nvfp4(pay, sc_u8, rs);
    }
    return vl;
  }

  // 5. Exact BF16 (disk, host pinned, or GPU resident).
  if (!disk && !host) {
    vl.w.w = stack(ws);
    record_bytes(total_rows * K * sizeof(bf16));
    return vl;
  }
  auto buf = alloc_plane.operator()<bf16>(total_rows * K);
  size_t off = 0;
  for (int w : ws) {
    put_bf16(buf.data() + off, w, {}, /*host=*/true);
    off += numel(t(w));
  }
  if (disk) {
    write_disk_blob({{buf.data(), buf.bytes()}}, VisionLin::kDiskBf16);
  } else {
    vl.w.w = buf.pinned;
    record_bytes(buf.bytes());
  }
  return vl;
}

// ---- GGML block weights, packed ------------------------------------------------------------
// The file's blocks become payloads and scales (blocks_pack) through host
// buffers of a few megabytes, in the row order the kernels want; the device
// then holds the bytes the file has, not the 16 bits a weight of bf16.
BlockMat WeightLoader::pack(int w, const RowOrder& order) {
  if (dense_.planes.count(w))
    throw std::logic_error(std::string(t(w)->name) + ": a head held as planes, packed again by another reader");
  if (!order)
    if (auto it = dense_.packs.find(w); it != dense_.packs.end()) return it->second;
  const BlockMat b = pack_run({w}, {order});
  if (!order) dense_.packs[w] = b;
  return b;
}

BlockMat WeightLoader::pack_planes(int w, bool* finite) {
  if (auto it = dense_.packs.find(w); it != dense_.packs.end()) {
    const auto p = dense_.planes.find(w);
    *finite = p != dense_.planes.end() && p->second;
    return it->second;
  }
  bool ok = false;
  const BlockMat b = pack_run({w}, {}, false, &ok);
  dense_.packs[w] = b;
  dense_.planes[w] = ok;
  *finite = ok;
  return b;
}

// Tensors of one block type and width, one after the other in one allocation: one matrix of all their rows
// (host: in host memory, host_alloc).
BlockMat WeightLoader::pack_run(const std::vector<int>& ws, const std::vector<RowOrder>& orders, bool host,
                                bool* planes_finite) {
  blocks_init();  // the decoders' tables, before any round is captured
  const auto* first = t(ws[0]);
  if (planes_finite && !head_planes_fit(first->dtype, int(first->shape[1])))
    throw std::runtime_error(std::string(first->name) + ": planes of a weight that is no Q8_0 head of whole runs");
  if (planes_finite) *planes_finite = true;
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
  uint16_t* scales = nullptr;  // the types with a scales plane
  if (row_scales)
    scales = (host && !use_slab) ? m_->host_alloc<uint16_t>(total * row_scales)
                                 : m_->alloc<uint16_t>(total * row_scales);
  size_t r_first = 0;
  for (size_t i = 0; i < ws.size(); ++i) {
    pack_rows(ws[i], i < orders.size() ? orders[i] : RowOrder{}, data + r_first * row_bytes,
              scales + r_first * row_scales, to_host, planes_finite);
    r_first += size_t(t(ws[i])->shape[0]);
  }
  BlockMat b = block_mat(data, scales, first->dtype, int(total), weights_[ws[0]].activations);
  b.planes = planes_finite != nullptr;
  return b;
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
    CK(cuda_alloc_pinned(&slot.buf, kBytes, cudaHostAllocDefault));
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
    CK(cuda_alloc_pinned(&gains_buf, gains_cap * sizeof(float), cudaHostAllocDefault));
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
void WeightLoader::pack_rows(int w, const RowOrder& order, uint8_t* data, uint16_t* scales, bool host,
                             bool* planes_finite) {
  const auto* v = t(w);
  if (m_->slab_sink && m_->slab_sink->measure_only) return;
  const BlockLayout l = blocks_layout(v->dtype);
  const size_t rows = size_t(v->shape[0]), per_row = size_t(v->shape[1]) / size_t(l.values);
  const size_t row_bytes = per_row * size_t(l.stride), row_scales = per_row * size_t(l.scales);
  const auto* file = static_cast<const uint8_t*>(v->data);
  const size_t file_row = per_row * size_t(l.bytes);
  const int dtype = v->dtype;
  // Rows r0 .. r0 + n - 1 of the upload at hp, hs.  In file order they are read from `piece`, the file's rows from
  // row `first` on (the core's read of them, or the mapping); in another order from the mapping.  Planes: the codes
  // as head_planes_pack lays them out, each binary16 scale checked for an infinity or NaN.
  std::atomic<bool> nonfinite{false};
  auto lay_out = [&](const uint8_t* piece, size_t first, size_t r0, size_t n, uint8_t* hp, uint16_t* hs) {
    if (!order) {
      blocks_pack(dtype, piece + (r0 - first) * file_row, n * per_row, hp, hs);
    } else {
      for (size_t r = 0; r < n; ++r)
        blocks_pack(dtype, file + order(r0 + r) * file_row, per_row, hp + r * row_bytes, hs + r * row_scales);
    }
    if (!planes_finite) return;
    head_planes_pack(hp, n, int(per_row));
    for (size_t i = 0; i < n * row_scales; ++i)
      if ((hs[i] & 0x7C00u) == 0x7C00u) nonfinite = true;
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
    if (planes_finite && nonfinite) *planes_finite = false;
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
    if (row_scales) CK(cudaMemcpyAsync(scales + r0 * row_scales, hs, n * scale_bytes, cudaMemcpyHostToDevice, S.st));
    CK(cudaEventRecord(S.slots[b].done, S.st));
    times_.copy_s += t1 - t0;
    times_.read_s += t2 - t1;
    times_.pack_s += load_clock() - t2;
  }
  if (planes_finite && nonfinite) *planes_finite = false;
}

}  // namespace flyx::cuda
