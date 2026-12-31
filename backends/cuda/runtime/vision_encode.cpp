// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The vision encoder: what one encode takes (VisionArena), its rows (VisionRows), its offloaded weights streamed from
// host memory or the disk as they run (StagedLins), and its blocks (VisionPass).
#include <algorithm>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/cuda_handles.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/sequence_launch.h"
#include "ops/vision/ref.h"

namespace flyx::cuda {

namespace {

size_t align256(size_t b) { return (b + 255) / 256 * 256; }

// How wide the rows between a block's kernels are.  A linear reads whole groups of inputs (VisionLin::eff_k), so rows
// that one reads are as wide as the wider of their values and its inputs, the rest zeros (VisionPass::pad).
struct AttnWidths {
  explicit AttnWidths(const VitAttnBlock& a)
      : heads(a.nh * a.hd), in(std::max(a.hidden, a.w_qkv.eff_k())), out(std::max(heads, a.w_o.eff_k())) {}
  int heads;    // q's, k's or v's values
  int in, out;  // the norm's rows (qkv reads them); the attention's (o reads them)
};
struct MlpWidths {
  explicit MlpWidths(const VitMlpBlock& f)
      : in(std::max({f.hidden, f.w_fc1.eff_k(), f.gated ? f.w_gate.eff_k() : 0})),
        inner(std::max(f.inter, f.w_fc2.eff_k())) {}
  int in, inner;  // the norm's rows (fc1 and the gate read them); the activations' (fc2 reads them)
};
struct MergeWidths {
  explicit MergeWidths(const VisionMergeBlock& g) {
    const int m = std::max(1, g.merge_size);
    const bool fc1 = g.w_fc1.present(), fc2 = g.w_fc2.present();
    if (g.merge_mode != FLYX_VMERGE_NONE) group = m * m;
    const bool side_by_side =
        g.merge_mode == FLYX_VMERGE_SPATIAL_CONCAT || g.merge_mode == FLYX_VMERGE_SPATIAL_INTERLEAVE;
    merged = side_by_side ? g.in_hidden * group : g.in_hidden;
    in = std::max(merged, fc1 ? g.w_fc1.eff_k() : fc2 ? g.w_fc2.eff_k() : 0);
    mid = fc1 && fc2 ? std::max(g.merge_hidden, g.w_fc2.eff_k()) : g.merge_hidden;
    mid2 = g.fc2_out > 0 ? std::max(g.fc2_out, g.w_fc3.eff_k()) : 0;
  }
  int group = 1;           // the rows merged into one
  int merged, in;          // a merged row's values; its row, which the first linear reads
  int mid, mid2;           // the first linear's outputs (the second reads them); the second's (0: no third reads them)
};

// What one encode of a vision plan takes for N rows (its patches and a class row for each grid) of `patches` patches:
// the arena's row buffers, the quantized inputs' scratch, the offloaded vectors it stages there, and one staging slot
// for each of its offloaded linears' weights.  encode_vision allocates by it; vision_room asks it what fits.
struct VisionArena {
  VisionArena(const flyx_plan* p, int N, int patches) {
    const auto grow = [](size_t& floats, int rows, int width) {
      floats = std::max(floats, size_t(rows) * size_t(width));
    };
    int merge_rows = patches;  // the rows a merge block reads: the patches, then the rows the merge before it left
    for (const Block* blk : p->block) {
      if (const auto* st = std::get_if<VisionStemBlock>(blk)) {
        grow(x_floats, N, st->hidden), grow(h_floats, N, st->hidden), grow(b1_floats, N, st->in_dim);
        merge_size = std::max(merge_size, st->merge_size);
        add(st->patch_w, st->patch_b, st->pos_w, st->cls_token, st->cls_position, st->pre_norm);
      } else if (const auto* va = std::get_if<VitAttnBlock>(blk)) {
        const AttnWidths w(*va);
        grow(x_floats, N, va->hidden), grow(h_floats, N, w.in), grow(b1_floats, N, 3 * w.heads);
        grow(b2_floats, N, std::max(w.out, va->hidden));
        if (va->window > 0) {  // the rows gathered by window into b2, their attention into h
          if (window && window != va->window)
            throw std::runtime_error("encode_vision: attention windows of more than one size");
          window = va->window;
          grow(b2_floats, N, 3 * w.heads), grow(h_floats, N, w.heads);
        }
        max_k = std::max({max_k, w.in, w.out});
        merge_size = std::max(merge_size, va->merge_size);
        add(va->norm, va->q_norm, va->k_norm, va->qkv_b, va->o_b, va->layer_scale, va->w_qkv, va->w_o);
      } else if (const auto* vf = std::get_if<VitMlpBlock>(blk)) {
        const MlpWidths w(*vf);
        grow(x_floats, N, vf->hidden), grow(h_floats, N, w.in), grow(b1_floats, N, w.inner);
        grow(b2_floats, N, std::max(w.inner, vf->hidden));
        max_k = std::max({max_k, w.in, w.inner});
        add(vf->norm, vf->fc1_b, vf->gate_b, vf->fc2_b, vf->layer_scale, vf->w_fc1);
        if (vf->gated) add(vf->w_gate);
        add(vf->w_fc2);
      } else if (const auto* vm = std::get_if<VisionMergeBlock>(blk)) {
        const MergeWidths w(*vm);
        const int out = merge_rows /= w.group;
        grow(x_floats, N, vm->in_hidden), grow(x_floats, out, vm->out_hidden);
        grow(h_floats, N, vm->in_hidden), grow(h_floats, out, std::max(w.in, vm->out_hidden));
        grow(b1_floats, out, std::max(w.mid, vm->out_hidden));
        grow(b2_floats, out, std::max({w.in, w.mid2, vm->out_hidden}));
        max_k = std::max({max_k, w.in, w.mid, w.mid2});
        add(vm->norm, vm->fc1_b, vm->fc2_b);
        if (w.mid2) add(vm->fc3_b, vm->out_norm);
        add(vm->w_fc1, vm->w_fc2);
        if (w.mid2) add(vm->w_fc3);
      }
    }
    max_k = (max_k + 63) / 64 * 64;
  }

  int merge_size = 1, max_k = 64;
  int window = 0;  // the windowed attention blocks' window (one for the encoder), 0: none
  size_t x_floats = 0, h_floats = 0, b1_floats = 0, b2_floats = 0;
  bool need_q8 = false, need_a4 = false;
  // Offloaded (host or disk) vision vectors and linears in exact execution order, for pipelined streaming.
  std::vector<const VisionVec*> host_vecs;
  size_t host_vec_bytes = 0, disk_vec_bytes = 0;
  std::vector<const VisionLin*> host_lins;
  size_t max_stage_bytes = 0;
  bool any_disk_lins = false;

  // The rows' coordinates and grid dims, the segments' bounds and, windowed, the window order and the windows' bounds
  // (at most a window a row).
  size_t meta_ints(int N, int n_segs) const { return size_t(4 * N + n_segs + 1) + (window ? size_t(2 * N + 1) : 0); }
  size_t scratch(int N) const { return scratch_bytes(N, max_k, need_q8, need_a4, false, need_a4); }
  // The arena, for N rows in n_segs attention segments: whole 256 bytes.
  size_t base_bytes(int N, int n_segs) const {
    return align256(x_floats * sizeof(float)) + align256(h_floats * sizeof(float)) +
           align256(b1_floats * sizeof(float)) + align256(b2_floats * sizeof(float)) +
           align256(meta_ints(N, n_segs) * sizeof(int32_t)) + align256(scratch(N)) + host_vec_bytes;
  }
  size_t slot_stride() const { return align256(max_stage_bytes); }
  // The most rows (patches and class rows) one encode runs on its kernels: GEMMs that launch their blocks of 64 rows
  // down a grid at most 65,535 high (k_gemm_f32's patch embedding, k_gemm_mma and k_gemm_mma_fp4), and the bf16
  // tensor-core GEMM counting its staged inputs' values in an int (rows_to_bf16: rows x K / 2; within rows x K here).
  // Only an encoder its model sets no limit of its own for (VisionAdapter::max_patches: the plan's rows) on a device
  // with the memory those rows take comes near either.
  int kernel_rows() const {
    constexpr int64_t kGridRows = int64_t(65535) * 64;
    return int(std::min(kGridRows, int64_t(INT32_MAX) / std::max(1, max_k)));
  }

 private:
  void note(const VisionVec& v) {
    if (!v.present() || !v.offloaded()) return;
    host_vecs.push_back(&v);
    host_vec_bytes += align256(v.bytes());
    if (v.on_disk) disk_vec_bytes += align256(v.bytes());
  }
  void note(const VNorm& n) { add(n.w, n.b); }
  void note(const VisionLin& l) {
    if (!l.present()) return;
    need_q8 = need_q8 || l.q8_inputs();
    need_a4 = need_a4 || l.a4;
    max_k = std::max(max_k, l.eff_k());
    if (!l.offloaded()) return;
    host_lins.push_back(&l);
    max_stage_bytes = std::max(max_stage_bytes, l.staging_bytes());
    any_disk_lins = any_disk_lins || l.on_disk;
  }
  template <class... W>
  void add(const W&... weights) {
    (note(weights), ...);
  }
};

// One encode's rows: where each one's patch lies, its image's size, and the segments and windows its attention keeps
// to, laid out as the device reads them.
struct VisionRows {
  VisionRows(const flyx_vision_input& in, bool class_rows)
      : images(class_rows ? ops::vision_class_segments(in) : std::vector<int32_t>{}),
        N(images.empty() ? in.n_patches : images.back()) {}

  // In spatial-merge block order.
  void lay_out(const flyx_vision_input& in, int merge_size, int window) {
    int64_t total = images.empty() ? 0 : in.n_grids;
    for (int g = 0; g < in.n_grids; ++g) {
      const int T = in.grid_thw[g * 3 + 0], H = in.grid_thw[g * 3 + 1], W = in.grid_thw[g * 3 + 2];
      if (T <= 0 || H <= 0 || W <= 0 || H % merge_size != 0 || W % merge_size != 0)
        throw std::runtime_error("encode_vision: grid_thw dimensions invalid or not divisible by merge_size");
      const int64_t image = int64_t(H) * W;
      total = image > N ? int64_t(N) + 1 : total + image * T;
      if (total > N) break;
    }
    if (total != N)
      throw std::runtime_error("encode_vision: grid_thw's patches are not the " + std::to_string(N) + " rows given");
    meta.resize(size_t(4) * size_t(N));
    int32_t *y = meta.data(), *x = y + N, *height = x + N, *width = height + N;
    for (int g = 0; g < in.n_grids; ++g) {
      const int T = in.grid_thw[g * 3 + 0], H = in.grid_thw[g * 3 + 1], W = in.grid_thw[g * 3 + 2];
      const auto row = [&](int at_y, int at_x) { *y++ = at_y, *x++ = at_x, *height++ = H, *width++ = W; };
      if (!images.empty()) row(-1, -1);
      for (int t = 0; t < T; ++t)
        for (int by = 0; by < H; by += merge_size)
          for (int bx = 0; bx < W; bx += merge_size)
            for (int dy = 0; dy < merge_size; ++dy)
              for (int dx = 0; dx < merge_size; ++dx) row(by + dy, bx + dx);
    }

    std::vector<int32_t> bounds{0, N};
    if (!images.empty()) {
      bounds = images;
    } else if (in.n_segs > 0) {
      if (!in.cu_seqlens) throw std::runtime_error("encode_vision: n_segs > 0 with null cu_seqlens");
      bounds.assign(in.cu_seqlens, in.cu_seqlens + in.n_segs + 1);
      if (bounds.front() < 0 || bounds.back() > N || !std::is_sorted(bounds.begin(), bounds.end()))
        throw std::runtime_error("encode_vision: cu_seqlens out of range or non-monotonic");
    }
    n_segs = int(bounds.size()) - 1;
    meta.insert(meta.end(), bounds.begin(), bounds.end());

    if (window <= 0) return;
    if (!images.empty()) throw std::runtime_error("encode_vision: attention windows beside class rows");
    std::vector<int32_t> order;  // the rows by window (the same for each windowed block: one window size an encoder)
    ops::vision_window_order(in.grid_thw, in.n_grids, merge_size, window, &order, &bounds);
    if (int(order.size()) != N) throw std::runtime_error("encode_vision: the windows hold other rows");
    n_wins = int(bounds.size()) - 1;
    meta.insert(meta.end(), order.begin(), order.end());
    meta.insert(meta.end(), bounds.begin(), bounds.end());
  }

  std::vector<int32_t> images;  // with class rows, the images' bounds (each one's class row, then its patches)
  int N;
  int n_segs = 1, n_wins = 0;
  // [N] each row's y, x, its image's height and width, then the segments' n_segs + 1 bounds; windowed, then the N rows
  // by window and the windows' n_wins + 1 bounds.
  std::vector<int32_t> meta;
};

// Device memory for one encode.  On a paged model whole pages of its pool, idle ones first and the pool trimmed back
// after: with the device full of its weights, hundreds of MiB may remain above pieces_floor() where device_malloc,
// which keeps kPagedFloor free, finds none.
class EncodeMemory {
 public:
  explicit EncodeMemory(paged::PagePool* pool) : pool_(pool) {}
  EncodeMemory(const EncodeMemory&) = delete;
  ~EncodeMemory() { release(); }

  unsigned char* alloc(size_t bytes) {
    release();
    if (!pool_) return static_cast<unsigned char*>(block_ = device_malloc(bytes));
    const size_t page = pool_->granule(), need = (bytes + page - 1) / page * page, idle = pool_->free_bytes();
    if (need > idle) device_room(need - idle, pieces_floor());
    idle_before_ = idle;
    void* base = pages_.reserve(-1, need, nullptr, "vision_scratch", pool_);
    try {
      pages_.ensure(need);
    } catch (...) {
      release();
      throw;
    }
    return static_cast<unsigned char*>(base);
  }

 private:
  void release() noexcept {
    if (block_) cudaFree(std::exchange(block_, nullptr));
    pages_.release();
    if (!idle_before_) return;
    try {
      pool_->trim(*idle_before_);
    } catch (...) {
    }
    idle_before_.reset();
  }
  paged::PagePool* pool_;
  void* block_ = nullptr;
  VmmDemandBuf pages_;
  std::optional<size_t> idle_before_;
};

// The encoder's offloaded linears in the order they run, each copied to the device ahead of the GEMM that reads it: on
// a stream of its own, into two slots of device memory in turn, or one where there is no room for two.  A linear on the
// disk goes through a small page-locked ring that a thread of its own fills, a chunk at a time.
class StagedLins {
 public:
  StagedLins() = default;
  StagedLins(const StagedLins&) = delete;
  ~StagedLins() {
    {
      std::lock_guard lock(mu_);
      stop_ = true;
    }
    changed_.notify_all();
    if (reader_.joinable()) reader_.join();
    if (copies_) cudaStreamSynchronize(copies_);
  }

  // Starts the first copy.  slots: `n_slots` of `stride` bytes; run: the stream the GEMMs are launched on; after (null:
  // nothing): what the copies wait for.
  void start(flyx_bmodel* m, const VisionArena& sizes, unsigned char* slots, int n_slots, cudaStream_t run,
             cudaEvent_t after) {
    m_ = m, lins_ = &sizes.host_lins, slots_ = slots, n_slots_ = n_slots, stride_ = sizes.slot_stride(), run_ = run;
    copies_.create();
    if (after) CK(cudaStreamWaitEvent(copies_, after, 0));
    for (int i = 0; i < 2; ++i) copied_[i].create(), read_[i].create();
    if (sizes.any_disk_lins) start_reading();
    copy(0);
  }

  // The next linear's weights on the device, for a GEMM launched now; launched() after it.
  const Lin& next(const VisionLin& lin) {
    if (next_ >= lins_->size() || (*lins_)[next_] != &lin)
      throw std::logic_error("encode_vision: an offloaded linear out of its order");
    const int s = slot(next_);
    if (n_slots_ == 1 && next_ > 0) copy(next_);
    CK(cudaStreamWaitEvent(run_, copied_[s], 0));
    if (n_slots_ == 2 && next_ + 1 < lins_->size()) copy(next_ + 1);
    return staged_[s];
  }
  void launched() { CK(cudaEventRecord(read_[slot(next_++)], run_)); }

  // After the run stream's work: every copy done, or what the reader failed at thrown.
  void finish() {
    if (!copies_) return;
    CK(cudaStreamSynchronize(copies_));
    if (!reader_.joinable()) return;
    if (next_ < lins_->size()) throw std::logic_error("encode_vision: an offloaded linear that did not run");
    reader_.join();
    if (failed_) std::rethrow_exception(failed_);
  }

 private:
  static constexpr size_t kChunkBytes = size_t(8) << 20;  // two of them page-locked at most
  struct Chunk {
    uint64_t disk_off;
    size_t at, bytes;  // where in its linear's slot
  };

  int slot(size_t i) const { return n_slots_ == 2 ? int(i & 1) : 0; }

  // The ring's memory, kept by the model from its first encode on (nothing page-locked for a session of text, and no
  // locking an image after that); plain memory where the driver refuses it.
  void start_reading() {
    chunk_ = std::min(stride_, kChunkBytes);
    const size_t need = 2 * chunk_;
    if (m_->vision_disk_stage_bytes < need) {
      if (m_->vision_disk_stage) {
        m_->host_bytes -= std::min(m_->host_bytes, m_->vision_disk_stage_bytes);
        cudaFreeHost(m_->vision_disk_stage);
        m_->vision_disk_stage = nullptr;
        m_->vision_disk_stage_bytes = 0;
      }
      void* locked = nullptr;
      if (cuda_alloc_pinned(&locked, need, cudaHostAllocDefault) == cudaSuccess) {
        m_->vision_disk_stage = locked;
        m_->vision_disk_stage_bytes = need;
        m_->host_bytes += need;
      } else {
        cudaGetLastError();
      }
    }
    if (!m_->vision_disk_stage) plain_.resize(need);
    ring_ = m_->vision_disk_stage ? static_cast<unsigned char*>(m_->vision_disk_stage) : plain_.data();
    for (const VisionLin* l : *lins_) {
      first_chunk_.push_back(chunks_.size());
      if (l->on_disk)
        for (size_t at = 0; at < l->disk_bytes; at += chunk_)
          chunks_.push_back({l->disk_off + at, at, std::min(chunk_, l->disk_bytes - at)});
    }
    first_chunk_.push_back(chunks_.size());
    for (CudaEvent& e : sent_) e.create();
    int device = 0;
    CK(cudaGetDevice(&device));
    reader_ = std::thread([this, device] { read_chunks(device); });
  }

  // The reader's thread: chunk c into half c % 2 of the ring, once the copy of the one there before it is done.
  void read_chunks(int device) {
    try {
      CK(cudaSetDevice(device));
      for (size_t c = 0; c < chunks_.size(); ++c) {
        const size_t half = c & 1;
        if (c >= 2) {
          {
            std::unique_lock lock(mu_);
            changed_.wait(lock, [&] { return stop_ || sending_[half] >= int64_t(c) - 2; });
            if (stop_) return;
          }
          CK(cudaEventSynchronize(sent_[half]));
        }
        m_->vision_disk.read_at(chunks_[c].disk_off, ring_ + half * chunk_, chunks_[c].bytes);
        tell([&] { in_ring_[half] = int64_t(c); });
      }
    } catch (...) {
      tell([&] { failed_ = std::current_exception(); });
    }
  }
  template <class Fn>
  void tell(Fn&& change) {
    {
      std::lock_guard lock(mu_);
      change();
    }
    changed_.notify_all();
  }

  // Linear i's weights into its slot, behind the GEMM that read the slot last.
  void copy(size_t i) {
    const int s = slot(i);
    const VisionLin& l = *(*lins_)[i];
    unsigned char* dst = slots_ + size_t(s) * stride_;
    if (i >= size_t(n_slots_)) CK(cudaStreamWaitEvent(copies_, read_[s], 0));
    if (l.on_disk) {
      for (size_t c = first_chunk_[i]; c < first_chunk_[i + 1]; ++c) {
        const size_t half = c & 1;
        {
          std::unique_lock lock(mu_);
          changed_.wait(lock, [&] { return failed_ || in_ring_[half] == int64_t(c); });
          if (failed_) std::rethrow_exception(failed_);
        }
        CK(cudaMemcpyAsync(dst + chunks_[c].at, ring_ + half * chunk_, chunks_[c].bytes, cudaMemcpyHostToDevice,
                           copies_));
        CK(cudaEventRecord(sent_[half], copies_));
        tell([&] { sending_[half] = int64_t(c); });
      }
    }
    staged_[s] = place(l, dst);
    CK(cudaEventRecord(copied_[s], copies_));
  }

  // A linear's weights at dst, laid out as VisionLin::staging_bytes counts them (a linear's bytes on the disk are laid
  // out so too); one in host memory is copied there part by part.
  Lin place(const VisionLin& l, unsigned char* dst) {
    const auto part = [&](size_t bytes, const void* src) -> void* {
      if (!l.on_disk && bytes) CK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, copies_));
      return std::exchange(dst, dst + align256(bytes));
    };
    const size_t K = size_t(l.eff_k()), N = size_t(l.N);
    Lin out{};
    if (l.on_disk ? l.disk_kind == VisionLin::kDiskPacked : l.w.packed()) {
      out.blk.reserve(l.w.blk.size());
      for (const BlockMat& b : l.w.blk) {
        const BlockLayout lo = blocks_layout(b.dtype);
        const size_t blocks = size_t(b.rows) * (K / size_t(lo.values));
        auto* data = static_cast<uint8_t*>(part(blocks * size_t(lo.stride), b.data));
        auto* scales = static_cast<uint16_t*>(part(blocks * size_t(lo.scales) * sizeof(uint16_t), b.scales));
        out.blk.push_back(BlockMat{data, scales, b.dtype, b.rows, b.q8});
      }
    } else if (l.on_disk ? l.disk_kind == VisionLin::kDiskNvfp4 : l.w.q != nullptr) {
      out.q = static_cast<uint8_t*>(part(N * K / 2, l.w.q));
      out.s = static_cast<uint8_t*>(part(N * K / 16, l.w.s));
      out.rs = static_cast<float*>(part(N * sizeof(float), l.w.rs));
    } else {
      out.w = static_cast<bf16*>(part(N * K * sizeof(bf16), l.w.w));
    }
    return out;
  }

  flyx_bmodel* m_ = nullptr;
  const std::vector<const VisionLin*>* lins_ = nullptr;
  size_t next_ = 0;  // the linear that runs next
  unsigned char* slots_ = nullptr;
  int n_slots_ = 0;
  size_t stride_ = 0;
  Lin staged_[2];
  cudaStream_t run_ = nullptr;
  // The ring: chunk c in half c % 2, linear i's chunks first_chunk_[i] .. first_chunk_[i + 1].
  std::vector<Chunk> chunks_;
  std::vector<size_t> first_chunk_;
  std::vector<unsigned char> plain_;
  unsigned char* ring_ = nullptr;
  size_t chunk_ = 0;
  std::mutex mu_;  // of what follows
  std::condition_variable changed_;
  int64_t in_ring_[2] = {-1, -1}, sending_[2] = {-1, -1};  // the last chunk read into each half; whose copy is queued
  bool stop_ = false;
  std::exception_ptr failed_;
  // Per slot: its copy done, its GEMM done; per half: its copy done.
  CudaEvent copied_[2], read_[2], sent_[2];
  CudaStream copies_;
  std::thread reader_;
};

// One call of encode_vision: run()'s steps in the order they are taken.  Its members are given back in reverse: the
// streams' work done first, then the memory it uses, then the prompt passes' workspace.
struct VisionPass {
  VisionPass(flyx_plan* plan, const flyx_vision_input& input)
      : p(plan), m(plan->m), in(input), stem(std::get<VisionStemBlock>(*plan->block.front())),
        rows(input, stem.cls_token.present()), sizes(plan, rows.N, input.n_patches),
        arena_memory(pool()), slot_memory(pool()) {}
  ~VisionPass() {
    if (st) cudaStreamSynchronize(st);
  }

  void run(float* out, int32_t cap_rows, int32_t* out_rows) {
    check();
    rows.lay_out(in, sizes.merge_size, sizes.window);
    claim_memory();
    carve();
    upload();
    if (!sizes.host_lins.empty()) lins.start(m, sizes, slots, n_slots, st, borrowed ? m->prefill_ev : nullptr);
    for (const Block* blk : p->block) {
      if (const auto* s = std::get_if<VisionStemBlock>(blk)) embed(*s);
      else if (const auto* a = std::get_if<VitAttnBlock>(blk)) attention(*a);
      else if (const auto* f = std::get_if<VitMlpBlock>(blk)) mlp(*f);
      else if (const auto* g = std::get_if<VisionMergeBlock>(blk)) merge(*g);
    }
    if (R > cap_rows)
      throw std::runtime_error("encode_vision: output buffer too small (" + std::to_string(R) + " > " +
                               std::to_string(cap_rows) + ")");
    CK(cudaMemcpyAsync(out, x, size_t(R) * size_t(width) * sizeof(float), cudaMemcpyDeviceToHost, st));
    if (borrowed && m->prefill_ev) CK(cudaEventRecord(m->prefill_ev, st));
    CK(cudaStreamSynchronize(st));
    lins.finish();
    if (out_rows) *out_rows = R;
  }

 private:
  paged::PagePool* pool() const { return m->paged && vmm_supported() ? &m->paged->device_pool() : nullptr; }

  void check() const {
    for (const Block* blk : p->block)
      if (const auto* s = std::get_if<VisionStemBlock>(blk); s && in.patch_dim != s->in_dim)
        throw std::runtime_error("encode_vision: patch_dim mismatch (" + std::to_string(in.patch_dim) + " vs " +
                                 std::to_string(s->in_dim) + ")");
    if (rows.N > sizes.kernel_rows())
      throw std::runtime_error("encode_vision: " + std::to_string(rows.N) + " rows past the " +
                               std::to_string(sizes.kernel_rows()) + " the encoder's kernels run");
  }

  // The arena in the prompt passes' workspace where that holds it, else in memory of its own; the offloaded linears'
  // slots, two or one, behind it, or in memory of their own (vision_room counts the same).
  void claim_memory() {
    workspace = std::unique_lock(m->prefill_mu);
    st.create();
    const size_t base = sizes.base_bytes(rows.N, rows.n_segs), slot = sizes.slot_stride();
    const bool stages = !sizes.host_lins.empty();
    const auto two_or_one = [&](auto&& alloc) {
      try {
        alloc(n_slots = 2);
      } catch (const OutOfDeviceMemory&) {
        alloc(n_slots = 1);
      }
    };
    void* shared = m->prefill_vmm_ptr ? m->prefill_vmm_ptr : m->prefill_allocs.empty() ? nullptr : m->prefill_allocs[0];
    if (shared && m->prefill_bytes >= base) {
      if (m->prefill_ev) CK(cudaStreamWaitEvent(st, m->prefill_ev, 0));
      m->prefill_dirty = true;
      borrowed = true;
      arena = static_cast<unsigned char*>(shared);
      if (stages) n_slots = int(std::min<size_t>(2, (m->prefill_bytes - base) / slot));
      slots = arena + base;
    } else if (stages && pool()) {
      two_or_one([&](int n) { arena = arena_memory.alloc(base + size_t(n) * slot); });
      slots = arena + base;
    } else {
      arena = arena_memory.alloc(base);
    }
    if (stages && n_slots == 0) two_or_one([&](int n) { slots = slot_memory.alloc(size_t(n) * slot); });
  }

  void* take(size_t bytes) { return std::exchange(arena, arena + align256(bytes)); }

  void carve() {
    const int N = rows.N;
    x = static_cast<float*>(take(sizes.x_floats * sizeof(float)));
    h = static_cast<float*>(take(sizes.h_floats * sizeof(float)));
    b1 = static_cast<float*>(take(sizes.b1_floats * sizeof(float)));
    b2 = static_cast<float*>(take(sizes.b2_floats * sizeof(float)));
    y_of = static_cast<int32_t*>(take(sizes.meta_ints(N, rows.n_segs) * sizeof(int32_t)));
    x_of = y_of + N, height_of = x_of + N, width_of = height_of + N, segments = width_of + N;
    by_window = segments + rows.n_segs + 1, windows = by_window + N;
    const size_t bytes = sizes.scratch(N);
    sc = scratch_carve(take(bytes), bytes, N, sizes.max_k, sizes.need_q8, sizes.need_a4, false, sizes.need_a4);
    if (sc.round_count) CK(cudaMemsetAsync(sc.round_count, 0, sc.round_count_cap * sizeof(int), st));
    if (sizes.need_q8) {
      if (sc.q8_count) CK(cudaMemsetAsync(sc.q8_count, 0, kQ8Tiles * sizeof(int), st));
      if (sc.side_count) CK(cudaMemsetAsync(sc.side_count, 0, sc.side_count_cap * sizeof(int), st));
    }
  }

  // The offloaded vectors (patch and position embeddings, norms, biases), all at once; the patches into b1; the rows'
  // layout.
  void upload() {
    from_disk.resize(sizes.disk_vec_bytes);
    unsigned char* read = from_disk.data();
    for (const VisionVec* v : sizes.host_vecs) {
      auto* dst = static_cast<float*>(take(v->bytes()));
      const void* src = v->ptr;
      if (v->on_disk) {
        m->vision_disk.read_at(v->disk_off, read, v->bytes());
        src = std::exchange(read, read + align256(v->bytes()));
      }
      CK(cudaMemcpyAsync(dst, src, v->bytes(), cudaMemcpyHostToDevice, st));
      uploaded.emplace(v, dst);
    }
    CK(cudaMemcpyAsync(b1, in.patches, size_t(in.n_patches) * size_t(in.patch_dim) * sizeof(float),
                       cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(y_of, rows.meta.data(), rows.meta.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st));
  }

  const float* on_device(const VisionVec& v) const {
    return !v.present() ? nullptr : v.offloaded() ? uploaded.at(&v) : v.ptr;
  }

  // ---- what the blocks are made of: n rows, ld_* apart

  void copy(float* dst, int ld_dst, const float* src, int ld_src, int n, int cols) {
    CK(cudaMemcpy2DAsync(dst, size_t(ld_dst) * sizeof(float), src, size_t(ld_src) * sizeof(float),
                         size_t(cols) * sizeof(float), size_t(n), cudaMemcpyDeviceToDevice, st));
  }
  void copy(float* dst, const float* src, int n, int cols) {
    CK(cudaMemcpyAsync(dst, src, size_t(n) * size_t(cols) * sizeof(float), cudaMemcpyDeviceToDevice, st));
  }
  void pad(float* row, int n, int cols, int ld) {
    if (ld > cols) vision_zero_tail(row, n, cols, ld, st);
  }

  void norm(const VNorm& vn, const float* src, int ld_src, float* dst, int ld_dst, int n, int cols) {
    if (!vn.present()) {
      if (dst != src || ld_dst != ld_src) copy(dst, ld_dst, src, ld_src, n, cols);
    } else if (vn.kind == FLYX_NORM_RMS) {
      rmsnorm(src, ld_src, on_device(vn.w), vn.offset, vn.eps, dst, ld_dst, n, cols, st);
      if (vn.b.present()) add_bias(dst, ld_dst, on_device(vn.b), n, cols, st);
    } else {
      layernorm(src, ld_src, on_device(vn.w), on_device(vn.b), vn.eps, dst, ld_dst, n, cols, st);
    }
  }
  // The rows x normed where they are (through h).
  void norm_x(const VNorm& vn, int n, int cols) {
    if (!vn.present()) return;
    norm(vn, x, cols, h, cols, n, cols);
    copy(x, h, n, cols);
  }

  // The linear, then its bias (vl.N values, or none) onto the output as add_bias adds it (gemm: in a Q8_0 pass, in its
  // epilogue).
  void linear(const VisionLin& vl, const VisionVec& bias, const float* src, int ld_src, float* dst, int ld_dst, int n,
              bool accumulate = false) {
    if (bias.present() && bias.count != size_t(vl.N))
      throw std::runtime_error("encode_vision: a linear's bias is not as wide as its outputs");
    Launch on{st, &sc, vl.a4 ? &a4_inputs : &own_inputs, nullptr, nullptr};
    const float* b = on_device(bias);
    if (!vl.offloaded()) return gemm(src, ld_src, vl.w, vl.N, vl.eff_k(), dst, ld_dst, n, accumulate, on, b);
    gemm(src, ld_src, lins.next(vl), vl.N, vl.eff_k(), dst, ld_dst, n, accumulate, on, b);
    lins.launched();
  }
  // A block's last linear, onto the rows x: scaled by its LayerScale where it has one.
  void add_linear(const VisionLin& vl, const VisionVec& bias, const VisionVec& layer_scale, const float* src,
                  int ld_src, int cols) {
    if (!layer_scale.present()) return linear(vl, bias, src, ld_src, x, cols, R, true);
    linear(vl, bias, src, ld_src, h, cols, R);
    vision_residual_add(x, h, on_device(layer_scale), R, cols, st);
  }

  // ---- the blocks, on the R rows x

  void embed(const VisionStemBlock& s) {
    const int H = s.hidden, patches = in.n_patches;
    float* patch_rows = rows.images.empty() ? x : h;
    gemm_f32(b1, s.in_dim, on_device(s.patch_w), H, s.in_dim, patch_rows, H, patches, false, st);
    if (s.patch_b.present()) add_bias(patch_rows, H, on_device(s.patch_b), patches, H, st);
    if (rows.images.empty()) {
      add_positions(s, 0, patches);
    } else {  // each image's class row, then its patches
      for (int g = 0; g < rows.n_segs; ++g) {
        const int first = rows.images[g], count = rows.images[g + 1] - first - 1;
        float* dst = x + size_t(first) * H;
        copy(dst, on_device(s.cls_token), 1, H);
        if (s.cls_position.present()) add_bias(dst, H, on_device(s.cls_position), 1, H, st);
        copy(dst + H, h + size_t(first - g) * H, count, H);
        add_positions(s, first + 1, count);
      }
    }
    norm_x(s.pre_norm, rows.N, H);
    R = rows.N;
    width = H;
  }

  void add_positions(const VisionStemBlock& s, int first, int count) {
    if (!s.pos_w.present()) return;
    float* dst = x + size_t(first) * s.hidden;
    if (s.pos_mode == FLYX_VPOS_ADD_FIXED) {
      vision_pos_embed_add(dst, on_device(s.pos_w), s.pos_rows, s.hidden, count, st);
    } else if (s.pos_mode == FLYX_VPOS_BILINEAR_2D || s.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL ||
               s.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO) {
      vision_pos_embed_bilinear_add(dst, on_device(s.pos_w), s.pos_grid_h, s.pos_grid_w, s.hidden, y_of + first,
                                    x_of + first, height_of + first, width_of + first, count, st,
                                    s.pos_mode != FLYX_VPOS_BILINEAR_2D,
                                    s.pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO);
    }
  }

  void attention(const VitAttnBlock& a) {
    const AttnWidths w(a);
    const int pw = w.heads;
    norm(a.norm, x, a.hidden, h, w.in, R, a.hidden);
    pad(h, R, a.hidden, w.in);
    linear(a.w_qkv, a.qkv_b, h, w.in, b1, 3 * pw, R);
    norm_heads(a, a.q_norm, b1);
    norm_heads(a, a.k_norm, b1 + pw);
    if (a.rope_mode != FLYX_VROPE_NONE)
      vision_rope_2d(b1, 3 * pw, 0, pw, a.nh, a.hd, a.theta, y_of, x_of, R, st, a.rope_mode);
    const float scale = 1.f / std::sqrt(float(a.hd));
    if (a.window > 0) {  // by window: the rows gathered into b2, attended into h, put back in their order in b2
      vision_permute_rows(b1, 3 * pw, by_window, R, 3 * pw, b2, 3 * pw, false, st);
      vision_attention(b2, 3 * pw, 0, pw, 2 * pw, a.nh, a.hd, windows, rows.n_wins, R, scale, h, pw, st);
      vision_permute_rows(h, pw, by_window, R, pw, b2, w.out, true, st);
    } else {
      vision_attention(b1, 3 * pw, 0, pw, 2 * pw, a.nh, a.hd, segments, rows.n_segs, R, scale, b2, w.out, st);
    }
    pad(b2, R, pw, w.out);
    add_linear(a.w_o, a.o_b, a.layer_scale, b2, w.out, a.hidden);
  }
  // The rows' queries or keys (`qk`, 3 nh hd apart), each head normed, through b2.
  void norm_heads(const VitAttnBlock& a, const VNorm& vn, float* qk) {
    if (!vn.present()) return;
    const int pw = a.nh * a.hd;
    copy(b2, pw, qk, 3 * pw, R, pw);
    norm(vn, b2, a.hd, b2, a.hd, R * a.nh, a.hd);
    copy(qk, 3 * pw, b2, pw, R, pw);
  }

  void mlp(const VitMlpBlock& f) {
    const MlpWidths w(f);
    const size_t values = size_t(R) * size_t(w.inner);
    norm(f.norm, x, f.hidden, h, w.in, R, f.hidden);
    pad(h, R, f.hidden, w.in);
    linear(f.w_fc1, f.fc1_b, h, w.in, b1, w.inner, R);
    pad(b1, R, f.inter, w.inner);
    if (f.gated) {
      linear(f.w_gate, f.gate_b, h, w.in, b2, w.inner, R);
      pad(b2, R, f.inter, w.inner);
      vact_gated(b2, b1, b1, values, f.act, st);
    } else {
      vact_apply(b1, values, f.act, st);
    }
    add_linear(f.w_fc2, f.fc2_b, f.layer_scale, b1, w.inner, f.hidden);
  }

  void merge(const VisionMergeBlock& g) {
    const MergeWidths w(g);
    if (!rows.images.empty()) {  // the class rows left out
      for (int i = 0; i < rows.n_segs; ++i) {
        const int first = rows.images[i], count = rows.images[i + 1] - first - 1;
        copy(h + size_t(first - i) * g.in_hidden, x + size_t(first + 1) * g.in_hidden, count, g.in_hidden);
      }
      R = in.n_patches;
      copy(x, h, R, g.in_hidden);
    }
    if (!g.post_norm) norm_x(g.norm, R, g.in_hidden);
    if (R % w.group != 0) throw std::runtime_error("encode_vision: patch count not divisible by merge_size^2");
    R /= w.group;
    const float* merged = x;  // side by side as the rows lie, but for:
    if (g.merge_mode == FLYX_VMERGE_SPATIAL_INTERLEAVE) {
      vision_interleave_blocks(x, R, w.group, g.in_hidden, b2, st);
      merged = b2;
    } else if (g.merge_mode == FLYX_VMERGE_AVG_POOL_2D) {
      vision_avg_pool_blocks(x, R, w.group, g.in_hidden, b2, st);
      merged = b2;
    }
    if ((g.post_norm && g.norm.present()) || w.in > w.merged) {
      if (g.post_norm) norm(g.norm, merged, w.merged, h, w.in, R, w.merged);
      else copy(h, w.in, merged, w.merged, R, w.merged);
      pad(h, R, w.merged, w.in);
      merged = h;
    }
    const bool fc1 = g.w_fc1.present(), fc2 = g.w_fc2.present();
    if (fc1 && fc2) {
      linear(g.w_fc1, g.fc1_b, merged, w.in, b1, w.mid, R);
      pad(b1, R, g.merge_hidden, w.mid);
      vact_apply(b1, size_t(R) * size_t(w.mid), g.act, st);
      if (w.mid2) {  // out = out_norm(fc3(act2(fc2(...)))), fc2's outputs in b2 (merged read)
        linear(g.w_fc2, g.fc2_b, b1, w.mid, b2, w.mid2, R);
        pad(b2, R, g.fc2_out, w.mid2);
        vact_apply(b2, size_t(R) * size_t(w.mid2), g.act2, st);
        linear(g.w_fc3, g.fc3_b, b2, w.mid2, x, g.out_hidden, R);
        norm_x(g.out_norm, R, g.out_hidden);
      } else {
        linear(g.w_fc2, g.fc2_b, b1, w.mid, x, g.out_hidden, R);
      }
    } else if (fc1 || fc2) {
      linear(fc2 ? g.w_fc2 : g.w_fc1, fc2 ? g.fc2_b : g.fc1_b, merged, w.in, b1, g.out_hidden, R);
      copy(x, b1, R, g.out_hidden);
    } else if (merged != x) {
      copy(x, merged, R, w.merged);
    }
    width = g.out_hidden;
  }

  flyx_plan* const p;
  flyx_bmodel* const m;
  const flyx_vision_input& in;
  const VisionStemBlock& stem;
  VisionRows rows;
  const VisionArena sizes;

  std::unique_lock<std::mutex> workspace;
  std::vector<unsigned char> from_disk;  // the vectors on the disk, until their copies are done
  EncodeMemory arena_memory, slot_memory;
  CudaStream st;
  StagedLins lins;

  bool borrowed = false;           // the arena is the prompt passes' workspace
  unsigned char* arena = nullptr;  // what of it is not taken yet
  unsigned char* slots = nullptr;
  int n_slots = 0;
  float *x = nullptr, *h = nullptr, *b1 = nullptr, *b2 = nullptr;
  int32_t *y_of = nullptr, *x_of = nullptr, *height_of = nullptr, *width_of = nullptr;  // rows.meta on the device
  int32_t *segments = nullptr, *by_window = nullptr, *windows = nullptr;
  Scratch sc;
  std::unordered_map<const VisionVec*, const float*> uploaded;
  // A linear's inputs are in NVFP4 where its weights were calibrated for them (VisionLin::a4), whatever the prompt
  // passes' are.
  const KernelOptions a4_inputs = with_fp4_inputs(true), own_inputs = with_fp4_inputs(false);
  KernelOptions with_fp4_inputs(bool on) const {
    KernelOptions o = m->opt.kernels;
    o.prefill_fp4 = on;
    return o;
  }
  int R = 0, width = 0;  // the rows and their values
};

}  // namespace

int encode_vision(flyx_plan* p, const flyx_vision_input* in, float* out_embeds, int32_t out_cap_rows,
                  int32_t* out_rows) {
  if (!p || p->phase != FLYX_PHASE_VISION) return fail("encode_vision: not a vision plan");
  if (!in || !in->patches || !in->grid_thw || !out_embeds || out_cap_rows <= 0)
    return fail("encode_vision: null input or invalid output buffer");
  if (in->n_patches <= 0 || in->n_patches > p->max_rows || in->n_grids <= 0)
    return fail("encode_vision: invalid patch or grid count");
  return guarded([&] {
    VisionPass(p, *in).run(out_embeds, out_cap_rows, out_rows);
    return 0;
  });
}

// The most patches of one image encode_vision encodes now without an allocation the device refuses, up to the plan's
// rows (the model's own most patches, plan::build) and the rows its kernels run (VisionArena::kernel_rows): its arena
// in the prefill workspace where that holds it (as encode_vision borrows it), else in free memory past the paging
// floor, and a staging slot for its offloaded linears in what the workspace leaves past the arena, else in that free
// memory.
// An allocation of its own takes whole pages of the device's allocation granularity (the driver maps no less, and on
// Windows device_malloc's check of the slot sees the free memory the arena's pages left), so free memory is counted in
// those pages.  Every adapter gives an image one attention segment (cu_seqlens {0, n}): one of more segments asks a few
// bytes more, and one refused for them is measured again and encoded smaller (Engine::encode_image).
int vision_room(flyx_plan* p, int32_t* out_patches) {
  if (!p || p->phase != FLYX_PHASE_VISION) return fail("vision_room: not a vision plan");
  if (!out_patches) return fail("vision_room: null output");
  return guarded([&] {
    flyx_bmodel* m = p->m;
    const auto& stem = std::get<VisionStemBlock>(*p->block.front());
    const int class_rows = stem.cls_token.present() ? 1 : 0;
    size_t workspace = 0;
    {
      std::lock_guard lock(m->prefill_mu);
      if (m->prefill_vmm_ptr || !m->prefill_allocs.empty()) workspace = m->prefill_bytes;
    }
    const bool use_paged_vmm = m->paged != nullptr && vmm_supported();
    const size_t gran = use_paged_vmm ? m->paged->device_pool().granule() : vmm_granularity();
    const size_t pooled = use_paged_vmm ? m->paged->device_pool().free_bytes() : 0;
    const size_t spare = device_spare(use_paged_vmm ? pieces_floor() : kPagedFloor) + pooled;
    auto pages = [&](size_t bytes) { return (bytes + gran - 1) / gran * gran; };
    auto fits = [&](int patches) {
      const int N = patches + class_rows;
      const VisionArena arena(p, N, patches);
      const size_t base = arena.base_bytes(N, 1), slot = arena.host_lins.empty() ? 0 : arena.slot_stride();
      if (workspace >= base) return workspace - base >= slot || pages(slot) <= spare;
      return (use_paged_vmm ? pages(base + slot) : pages(base) + pages(slot)) <= spare;
    };
    // fits(lo); 0: none.  An arena's kernel rows do not follow its rows (VisionArena's max_k: its blocks' widths).
    int lo = 0, hi = std::max(0, std::min(p->max_rows, VisionArena(p, 1, 1).kernel_rows() - class_rows));
    while (lo < hi) {
      const int mid = lo + (hi - lo + 1) / 2;
      if (fits(mid)) lo = mid;
      else hi = mid - 1;
    }
    *out_patches = lo;
    return 0;
  });
}

}  // namespace flyx::cuda
