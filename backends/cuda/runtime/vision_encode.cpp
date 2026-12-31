// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The vision encoder: what one encode takes (VisionArena), its blocks on the prompt passes' workspace, and its offloaded
// weights streamed from host memory or the disk as they run.
#include <algorithm>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"
#include "backends/cuda/runtime/paged/pool_buf.h"
#include "backends/cuda/runtime/sequence_launch.h"
#include "ops/vision/ref.h"

namespace flyx::cuda {

namespace {

// What one encode of a vision plan takes for N rows (its patches and a class row for each grid) of `patches` patches:
// the arena's row buffers, the quantized inputs' scratch, the offloaded vectors it stages there, and one staging slot
// for each of its offloaded linears' weights.  encode_vision allocates by it; vision_room asks it what fits.
struct VisionArena {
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
  static size_t align256(size_t b) { return (b + 255) / 256 * 256; }
  // The rows' coordinates and grid dims, the segments' bounds and, windowed, the window order and the windows' bounds
  // (at most a window a row).
  size_t meta_ints(int N, int n_segs) const { return size_t(4 * N + n_segs + 1) + (window ? size_t(2 * N + 1) : 0); }
  // The arena, for N rows in n_segs attention segments.
  size_t base_bytes(int N, int n_segs) const {
    return align256(x_floats * sizeof(float)) + align256(h_floats * sizeof(float)) +
           align256(b1_floats * sizeof(float)) + align256(b2_floats * sizeof(float)) +
           align256(meta_ints(N, n_segs) * sizeof(int32_t)) +
           align256(scratch_bytes(N, max_k, need_q8, need_a4, false, need_a4)) + host_vec_bytes;
  }
  size_t slot_stride() const { return align256(max_stage_bytes); }
};

VisionArena size_vision_arena(const flyx_plan* p, int N, int patches) {
  VisionArena a;
  int& merge_size = a.merge_size;
  int& max_k = a.max_k;
  size_t &x_floats = a.x_floats, &h_floats = a.h_floats, &b1_floats = a.b1_floats, &b2_floats = a.b2_floats;
  bool &need_q8 = a.need_q8, &need_a4 = a.need_a4;
  std::vector<const VisionVec*>& host_vecs = a.host_vecs;
  size_t &host_vec_bytes = a.host_vec_bytes, &disk_vec_bytes = a.disk_vec_bytes;
  std::vector<const VisionLin*>& host_lins = a.host_lins;
  size_t& max_stage_bytes = a.max_stage_bytes;
  bool& any_disk_lins = a.any_disk_lins;
  auto align256 = [](size_t b) { return (b + 255) / 256 * 256; };

  auto note_vec = [&](const VisionVec& v) {
    if (v.present() && v.offloaded()) {
      host_vecs.push_back(&v);
      host_vec_bytes += align256(v.bytes());
      if (v.on_disk) disk_vec_bytes += align256(v.bytes());
    }
  };
  auto note_vnorm = [&](const VNorm& vn) { note_vec(vn.w), note_vec(vn.b); };

  auto note_lin = [&](const VisionLin& vl) {
    if (!vl.present()) return;
    need_q8 = need_q8 || vl.q8_inputs();
    need_a4 = need_a4 || vl.a4;
    max_k = std::max(max_k, vl.eff_k());
    if (vl.offloaded()) {
      host_lins.push_back(&vl);
      max_stage_bytes = std::max(max_stage_bytes, vl.staging_bytes());
      any_disk_lins = any_disk_lins || vl.on_disk;
    }
  };

  int merge_rows = patches;  // the rows a merge block reads: the patches, then the rows the merge before it left
  for (const Block* blk : p->block) {
    if (const auto* st = std::get_if<VisionStemBlock>(blk)) {
      x_floats = std::max(x_floats, size_t(N) * size_t(st->hidden));
      h_floats = std::max(h_floats, size_t(N) * size_t(st->hidden));
      b1_floats = std::max(b1_floats, size_t(N) * size_t(st->in_dim));
      merge_size = std::max(merge_size, st->merge_size);
      note_vec(st->patch_w), note_vec(st->patch_b), note_vec(st->pos_w), note_vec(st->cls_token);
      note_vec(st->cls_position);
      note_vnorm(st->pre_norm);
    } else if (const auto* va = std::get_if<VitAttnBlock>(blk)) {
      const int pw = va->nh * va->hd;
      const int ld_h = std::max(va->hidden, va->w_qkv.eff_k());
      const int ld_o = std::max(pw, va->w_o.eff_k());
      x_floats = std::max(x_floats, size_t(N) * size_t(va->hidden));
      h_floats = std::max(h_floats, size_t(N) * size_t(ld_h));
      b1_floats = std::max(b1_floats, size_t(N) * size_t(3 * pw));
      b2_floats = std::max(b2_floats, size_t(N) * size_t(std::max(ld_o, va->hidden)));
      if (va->window > 0) {  // the rows gathered by window into b2, their attention into h
        if (a.window && a.window != va->window)
          throw std::runtime_error("encode_vision: attention windows of more than one size");
        a.window = va->window;
        b2_floats = std::max(b2_floats, size_t(N) * size_t(3 * pw));
        h_floats = std::max(h_floats, size_t(N) * size_t(pw));
      }
      max_k = std::max({max_k, ld_h, ld_o});
      merge_size = std::max(merge_size, va->merge_size);
      note_vnorm(va->norm), note_vnorm(va->q_norm), note_vnorm(va->k_norm);
      note_vec(va->qkv_b), note_vec(va->o_b), note_vec(va->layer_scale);
      note_lin(va->w_qkv), note_lin(va->w_o);
    } else if (const auto* vf = std::get_if<VitMlpBlock>(blk)) {
      const int ld_h = std::max({vf->hidden, vf->w_fc1.eff_k(), vf->gated ? vf->w_gate.eff_k() : 0});
      const int ld_i = std::max(vf->inter, vf->w_fc2.eff_k());
      x_floats = std::max(x_floats, size_t(N) * size_t(vf->hidden));
      h_floats = std::max(h_floats, size_t(N) * size_t(ld_h));
      b1_floats = std::max(b1_floats, size_t(N) * size_t(ld_i));
      b2_floats = std::max(b2_floats, size_t(N) * size_t(std::max(ld_i, vf->hidden)));
      max_k = std::max({max_k, ld_h, ld_i});
      note_vnorm(vf->norm);
      note_vec(vf->fc1_b), note_vec(vf->gate_b), note_vec(vf->fc2_b), note_vec(vf->layer_scale);
      note_lin(vf->w_fc1);
      if (vf->gated) note_lin(vf->w_gate);
      note_lin(vf->w_fc2);
    } else if (const auto* vm = std::get_if<VisionMergeBlock>(blk)) {
      const int ms = std::max(1, vm->merge_size), grp = ms * ms;
      const int out_r = vm->merge_mode != FLYX_VMERGE_NONE ? (merge_rows / grp) : merge_rows;
      merge_rows = out_r;
      const bool spatial =
          vm->merge_mode == FLYX_VMERGE_SPATIAL_CONCAT || vm->merge_mode == FLYX_VMERGE_SPATIAL_INTERLEAVE;
      const int merged = spatial ? vm->in_hidden * grp : vm->in_hidden;
      const bool has_fc1 = vm->w_fc1.present(), has_fc2 = vm->w_fc2.present(), third = vm->fc2_out > 0;
      const int ld_m1 = std::max(merged, has_fc1 ? vm->w_fc1.eff_k() : (has_fc2 ? vm->w_fc2.eff_k() : 0));
      const int ld_m2 = has_fc1 && has_fc2 ? std::max(vm->merge_hidden, vm->w_fc2.eff_k()) : vm->merge_hidden;
      const int ld_m3 = third ? std::max(vm->fc2_out, vm->w_fc3.eff_k()) : 0;  // fc2's outputs, fc3's inputs (b2)
      x_floats = std::max({x_floats, size_t(N) * size_t(vm->in_hidden), size_t(out_r) * size_t(vm->out_hidden)});
      h_floats = std::max({h_floats, size_t(N) * size_t(vm->in_hidden), size_t(out_r) * size_t(ld_m1),
                           size_t(out_r) * size_t(vm->out_hidden)});
      b1_floats = std::max(b1_floats, size_t(out_r) * size_t(std::max(ld_m2, vm->out_hidden)));
      b2_floats = std::max(b2_floats, size_t(out_r) * size_t(std::max({ld_m1, ld_m3, vm->out_hidden})));
      max_k = std::max({max_k, ld_m1, ld_m2, ld_m3});
      note_vnorm(vm->norm);
      note_vec(vm->fc1_b), note_vec(vm->fc2_b);
      if (third) note_vec(vm->fc3_b), note_vnorm(vm->out_norm);
      if (has_fc1 && has_fc2) note_lin(vm->w_fc1), note_lin(vm->w_fc2);
      else if (has_fc2) note_lin(vm->w_fc2);
      else if (has_fc1) note_lin(vm->w_fc1);
      if (third) note_lin(vm->w_fc3);
    }
  }
  max_k = (max_k + 63) / 64 * 64;
  return a;
}

// The most rows (patches and class rows) one encode runs on its kernels: GEMMs that launch their blocks of 64 rows down
// a grid at most 65,535 high (k_gemm_f32's patch embedding, k_gemm_mma and k_gemm_mma_fp4), and the bf16 tensor-core
// GEMM counting its staged inputs' values in an int (rows_to_bf16: rows x K / 2; within rows x K here).  Only an
// encoder its model sets no limit of its own for (VisionAdapter::max_patches: the plan's rows) on a device with the
// memory those rows take comes near either.
int vision_kernel_rows(const VisionArena& a) {
  constexpr int64_t kGridRows = int64_t(65535) * 64;
  const int64_t value_rows = int64_t(INT32_MAX) / std::max(1, a.max_k);
  return int(std::min(kGridRows, value_rows));
}

}  // namespace

int encode_vision(flyx_plan* p, const flyx_vision_input* in, float* out_embeds, int32_t out_cap_rows,
                  int32_t* out_rows) {
  if (!p || p->phase != FLYX_PHASE_VISION) return fail("encode_vision: not a vision plan");
  if (!in || !in->patches || !in->grid_thw || !out_embeds || out_cap_rows <= 0)
    return fail("encode_vision: null input or invalid output buffer");
  if (in->n_patches <= 0 || in->n_patches > p->max_rows || in->n_grids <= 0)
    return fail("encode_vision: invalid patch or grid count");
  return guarded([&] {
    flyx_bmodel* m = p->m;
    const int patches = in->n_patches;
    const auto& stem = std::get<VisionStemBlock>(*p->block.front());
    const auto class_segments = stem.cls_token.present() ? flyx::ops::vision_class_segments(*in)
                                                          : std::vector<int32_t>{};
    const int N = class_segments.empty() ? patches : class_segments.back();
    for (const Block* blk : p->block)
      if (const auto* st = std::get_if<VisionStemBlock>(blk); st && in->patch_dim != st->in_dim)
        throw std::runtime_error("encode_vision: patch_dim mismatch (" + std::to_string(in->patch_dim) + " vs " +
                                 std::to_string(st->in_dim) + ")");
    const VisionArena sizes = size_vision_arena(p, N, patches);
    if (N > vision_kernel_rows(sizes))
      throw std::runtime_error("encode_vision: " + std::to_string(N) + " rows past the " +
                               std::to_string(vision_kernel_rows(sizes)) + " the encoder's kernels run");
    const int merge_size = sizes.merge_size, max_k = sizes.max_k;
    const size_t x_floats = sizes.x_floats, h_floats = sizes.h_floats, b1_floats = sizes.b1_floats,
                 b2_floats = sizes.b2_floats;
    const bool need_q8 = sizes.need_q8, need_a4 = sizes.need_a4;
    const std::vector<const VisionVec*>& host_vecs = sizes.host_vecs;
    const size_t disk_vec_bytes = sizes.disk_vec_bytes;
    const std::vector<const VisionLin*>& host_lins = sizes.host_lins;
    const bool any_disk_lins = sizes.any_disk_lins;
    auto align256 = [](size_t b) { return VisionArena::align256(b); };

    // Precompute spatial coordinates and per-row grid dims on host (spatial-merge block order).
    std::vector<int32_t> coords_h, coords_w, row_gh, row_gw;
    coords_h.reserve(size_t(N));
    coords_w.reserve(size_t(N));
    row_gh.reserve(size_t(N));
    row_gw.reserve(size_t(N));
    for (int g = 0; g < in->n_grids; ++g) {
      const int T = in->grid_thw[g * 3 + 0];
      const int H = in->grid_thw[g * 3 + 1];
      const int W = in->grid_thw[g * 3 + 2];
      if (T <= 0 || H <= 0 || W <= 0 || (H % merge_size) != 0 || (W % merge_size) != 0)
        throw std::runtime_error("encode_vision: grid_thw dimensions invalid or not divisible by merge_size");
      if (!class_segments.empty()) {
        coords_h.push_back(-1);
        coords_w.push_back(-1);
        row_gh.push_back(H);
        row_gw.push_back(W);
      }
      const int bh_n = H / merge_size, bw_n = W / merge_size;
      for (int t = 0; t < T; ++t)
        for (int bh = 0; bh < bh_n; ++bh)
          for (int bw = 0; bw < bw_n; ++bw)
            for (int mh = 0; mh < merge_size; ++mh)
              for (int mw = 0; mw < merge_size; ++mw) {
                coords_h.push_back(bh * merge_size + mh);
                coords_w.push_back(bw * merge_size + mw);
                row_gh.push_back(H);
                row_gw.push_back(W);
              }
    }
    if (int(coords_h.size()) != N)
      throw std::runtime_error("encode_vision: grid_thw total patches (" + std::to_string(coords_h.size()) +
                               ") != n_patches (" + std::to_string(N) + ")");
    std::vector<int32_t> cu_host;
    int n_segs = 1;
    if (!class_segments.empty()) {
      cu_host = class_segments;
      n_segs = in->n_grids;
    } else if (in->n_segs > 0) {
      if (!in->cu_seqlens) throw std::runtime_error("encode_vision: n_segs > 0 with null cu_seqlens");
      n_segs = in->n_segs;
      cu_host.assign(in->cu_seqlens, in->cu_seqlens + n_segs + 1);
      for (int i = 0; i <= n_segs; ++i) {
        if (cu_host[size_t(i)] < 0 || cu_host[size_t(i)] > N ||
            (i > 0 && cu_host[size_t(i)] < cu_host[size_t(i - 1)]))
          throw std::runtime_error("encode_vision: cu_seqlens out of range or non-monotonic");
      }
    } else {
      cu_host = {0, N};
    }
    // A windowed attention's rows by window (the same for each windowed block: one window size an encoder).
    std::vector<int32_t> win_order, win_bounds;
    if (sizes.window > 0) {
      if (!class_segments.empty()) throw std::runtime_error("encode_vision: attention windows beside class rows");
      flyx::ops::vision_window_order(in->grid_thw, in->n_grids, merge_size, sizes.window, &win_order, &win_bounds);
      if (int(win_order.size()) != N) throw std::runtime_error("encode_vision: the windows hold other rows");
    }
    const int n_wins = win_bounds.empty() ? 0 : int(win_bounds.size()) - 1;

    const size_t sc_bytes = scratch_bytes(N, max_k, need_q8, need_a4, false, need_a4);
    const size_t base_bytes = sizes.base_bytes(N, n_segs);
    const size_t slot_stride = sizes.slot_stride();

    // Acquire prefill_mu FIRST and declare all host/device buffers BEFORE event/stream/thread guards so reverse
    // destruction runs strictly in order on both normal return and exceptions:
    //   1. join disk IO thread -> 2. sync & destroy CUDA streams -> 3. destroy CUDA events ->
    //   4. free disk_chunks / meta_host / disk_vec_buf / fallback / device guards -> 5. release prefill_mu.
    std::lock_guard lock(m->prefill_mu);

    constexpr size_t kDiskChunkBytes = size_t(8) << 20;  // 8 MiB per host ring slot -> <= 16 MiB total pinned ring
    unsigned char* host_ring = nullptr;
    size_t host_ring_stride = 0;
    std::vector<unsigned char> host_ring_fallback;
    std::vector<unsigned char> disk_vec_buf;
    std::vector<int32_t> meta_host;
    struct DiskChunk {
      uint64_t disk_off = 0;
      size_t gpu_off = 0;
      size_t bytes = 0;
    };
    std::vector<DiskChunk> disk_chunks;

    struct AllocGuard {
      void* ptr = nullptr;
      ~AllocGuard() {
        if (ptr) cudaFree(ptr);
      }
    } own_mem, stage_mem;

    // On unified paged models (2 MiB VMM granules at pieces_floor() instead of monolithic cudaMalloc at
    // kPagedFloor), allocate transient vision scratch as VMM granules (reusing idle device_pool() handles
    // and trimming temporary growth back to the driver on exit) so VRAM-filling MoE models never hit a
    // spurious WDDM kPagedFloor OOM when hundreds of MiB remain above pieces_floor().
    struct VmmVisionGuard {
      VmmDemandBuf buf;
      paged::PagePool* pool = nullptr;
      size_t prev_free = 0;
      void* alloc(paged::PagePool* p, size_t bytes) {
        release();
        if (bytes == 0) return nullptr;
        const size_t gran = p ? p->granule() : vmm_granularity();
        const size_t need = (bytes + gran - 1) / gran * gran;
        const size_t pooled = p ? p->free_bytes() : 0;
        const size_t from_driver = need > pooled ? (need - pooled) : 0;
        if (from_driver > 0) device_room(from_driver, pieces_floor());
        pool = p;
        prev_free = pool ? pool->free_bytes() : 0;
        void* base = buf.reserve(-1, need, nullptr, "vision_scratch", pool);
        try {
          buf.ensure(need);
        } catch (...) {
          release();
          throw;
        }
        return base;
      }
      void release() noexcept {
        buf.release();
        if (pool) {
          try {
            pool->trim(prev_free);
          } catch (...) {
          }
          pool = nullptr;
        }
      }
      ~VmmVisionGuard() { release(); }
    } vmm_mem;

    struct EventGuard {
      cudaEvent_t ev = nullptr;
      ~EventGuard() {
        if (ev) cudaEventDestroy(ev);
      }
    } copy_done[2], comp_done[2], chunk_dma_done[2];

    struct StreamGuard {
      cudaStream_t st = nullptr;
      ~StreamGuard() {
        if (st) {
          cudaStreamSynchronize(st);
          cudaStreamDestroy(st);
        }
      }
    } sg, dma_sg;

    struct DiskIoState {
      std::mutex mu;
      std::condition_variable cv;
      int64_t io_done[2] = {-1, -1};
      int64_t dma_recorded[2] = {-1, -1};
      bool stop = false;
      std::exception_ptr err;
      std::thread th;
      ~DiskIoState() {
        {
          std::lock_guard<std::mutex> lk(mu);
          stop = true;
        }
        cv.notify_all();
        if (th.joinable()) th.join();
      }
    } disk_io;

    CK(cudaStreamCreateWithFlags(&sg.st, cudaStreamNonBlocking));
    if (!host_lins.empty()) {
      CK(cudaStreamCreateWithFlags(&dma_sg.st, cudaStreamNonBlocking));
      for (int i = 0; i < 2; ++i) {
        CK(cudaEventCreateWithFlags(&copy_done[i].ev, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&comp_done[i].ev, cudaEventDisableTiming));
        if (any_disk_lins) CK(cudaEventCreateWithFlags(&chunk_dma_done[i].ev, cudaEventDisableTiming));
      }
    }

    unsigned char* arena = nullptr;
    unsigned char* stage_base = nullptr;
    int n_slots = 0;
    bool borrowed = false;
    void* prefill_base = m->prefill_vmm_ptr
                             ? m->prefill_vmm_ptr
                             : (!m->prefill_allocs.empty() ? m->prefill_allocs[0] : nullptr);
    auto claim_prefill = [&]() {
      if (m->prefill_ev) CK(cudaStreamWaitEvent(sg.st, m->prefill_ev, 0));
      if (dma_sg.st && m->prefill_ev) CK(cudaStreamWaitEvent(dma_sg.st, m->prefill_ev, 0));
      m->prefill_dirty = true;
      arena = static_cast<unsigned char*>(prefill_base);
      borrowed = true;
    };

    const bool use_paged_vmm = m->paged != nullptr && vmm_supported();
    const size_t base_aligned = (base_bytes + 255) & ~size_t(255);
    if (prefill_base && m->prefill_bytes >= base_bytes) {
      claim_prefill();
      if (!host_lins.empty()) {
        if (m->prefill_bytes >= base_bytes + 2 * slot_stride) {
          stage_base = arena + base_bytes;
          n_slots = 2;
        } else if (m->prefill_bytes >= base_bytes + slot_stride) {
          stage_base = arena + base_bytes;
          n_slots = 1;
        }
      }
    } else if (use_paged_vmm) {
      paged::PagePool* pool = &m->paged->device_pool();
      if (!host_lins.empty()) {
        try {
          arena = static_cast<unsigned char*>(vmm_mem.alloc(pool, base_aligned + 2 * slot_stride));
          stage_base = arena + base_aligned;
          n_slots = 2;
        } catch (const OutOfDeviceMemory&) {
          arena = static_cast<unsigned char*>(vmm_mem.alloc(pool, base_aligned + slot_stride));
          stage_base = arena + base_aligned;
          n_slots = 1;
        }
      } else {
        arena = static_cast<unsigned char*>(vmm_mem.alloc(pool, base_bytes));
      }
    } else {
      own_mem.ptr = device_malloc(base_bytes);
      arena = static_cast<unsigned char*>(own_mem.ptr);
    }

    if (!host_lins.empty() && n_slots == 0) {
      if (use_paged_vmm) {
        paged::PagePool* pool = &m->paged->device_pool();
        try {
          stage_base = static_cast<unsigned char*>(vmm_mem.alloc(pool, 2 * slot_stride));
          n_slots = 2;
        } catch (const OutOfDeviceMemory&) {
          stage_base = static_cast<unsigned char*>(vmm_mem.alloc(pool, slot_stride));
          n_slots = 1;
        }
      } else {
        try {
          stage_mem.ptr = device_malloc(2 * slot_stride);
          stage_base = static_cast<unsigned char*>(stage_mem.ptr);
          n_slots = 2;
        } catch (const OutOfDeviceMemory&) {
          stage_mem.ptr = device_malloc(slot_stride);
          stage_base = static_cast<unsigned char*>(stage_mem.ptr);
          n_slots = 1;
        }
      }
    }

    // Lazily allocate a compact 2-slot pinned host ring (<= 16 MiB total) on first disk encode_vision().
    // 0 bytes locked at load / plan_memory / pure-text time; avoids per-image WDDM pin/unpin overhead.
    if (any_disk_lins && n_slots > 0 && slot_stride > 0) {
      host_ring_stride = std::min(slot_stride, kDiskChunkBytes);
      const size_t need_host = 2 * host_ring_stride;
      if (m->vision_disk_stage_bytes < need_host) {
        if (m->vision_disk_stage) {
          m->host_bytes -= std::min(m->host_bytes, m->vision_disk_stage_bytes);
          cudaFreeHost(m->vision_disk_stage);
          m->vision_disk_stage = nullptr;
          m->vision_disk_stage_bytes = 0;
        }
        void* hp = nullptr;
        if (cuda_alloc_pinned(&hp, need_host, cudaHostAllocDefault) == cudaSuccess) {
          m->vision_disk_stage = hp;
          m->vision_disk_stage_bytes = need_host;
          m->host_bytes += need_host;
        } else {
          cudaGetLastError();
        }
      }
      if (m->vision_disk_stage && m->vision_disk_stage_bytes >= need_host) {
        host_ring = static_cast<unsigned char*>(m->vision_disk_stage);
      } else {
        host_ring_fallback.resize(need_host);
        host_ring = host_ring_fallback.data();
      }
    }

    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
      void* ptr = arena + off;
      off += align256(bytes);
      return ptr;
    };
    float* x = static_cast<float*>(take(x_floats * sizeof(float)));
    float* h = static_cast<float*>(take(h_floats * sizeof(float)));
    float* b1 = static_cast<float*>(take(b1_floats * sizeof(float)));
    float* b2 = static_cast<float*>(take(b2_floats * sizeof(float)));
    int32_t* meta = static_cast<int32_t*>(take(sizes.meta_ints(N, n_segs) * sizeof(int32_t)));
    int32_t* d_ch = meta;
    int32_t* d_cw = d_ch + N;
    int32_t* d_gh = d_cw + N;
    int32_t* d_gw = d_gh + N;
    int32_t* d_cu = d_gw + N;
    int32_t* d_win_order = d_cu + n_segs + 1;  // windowed: N rows, then the windows' n_wins + 1 bounds
    int32_t* d_win_bounds = d_win_order + N;
    void* sc_mem = take(sc_bytes);
    Scratch sc = scratch_carve(sc_mem, sc_bytes, N, max_k, need_q8, need_a4, false, need_a4);
    if (sc.round_count) CK(cudaMemsetAsync(sc.round_count, 0, sc.round_count_cap * sizeof(int), sg.st));
    if (need_q8) {
      if (sc.q8_count) CK(cudaMemsetAsync(sc.q8_count, 0, kQ8Tiles * sizeof(int), sg.st));
      if (sc.side_count) CK(cudaMemsetAsync(sc.side_count, 0, sc.side_count_cap * sizeof(int), sg.st));
    }

    // Upload all offloaded float32 vision vectors (patch_w, pos_w, norms, biases) once at pass start.
    std::unordered_map<const VisionVec*, float*> vec_dev;
    if (!host_vecs.empty()) {
      if (disk_vec_bytes > 0) disk_vec_buf.resize(disk_vec_bytes);
      size_t disk_off_cur = 0;
      vec_dev.reserve(host_vecs.size());
      for (const VisionVec* v : host_vecs) {
        auto* dst = static_cast<float*>(take(v->bytes()));
        if (v->on_disk) {
          unsigned char* src = disk_vec_buf.data() + disk_off_cur;
          disk_off_cur += align256(v->bytes());
          m->vision_disk.read_at(v->disk_off, src, v->bytes());
          CK(cudaMemcpyAsync(dst, src, v->bytes(), cudaMemcpyHostToDevice, sg.st));
        } else {
          CK(cudaMemcpyAsync(dst, v->ptr, v->bytes(), cudaMemcpyHostToDevice, sg.st));
        }
        vec_dev.emplace(v, dst);
      }
    }
    auto dev_vec = [&](const VisionVec& v) -> const float* {
      if (!v.present()) return nullptr;
      if (!v.offloaded()) return v.ptr;
      return vec_dev.at(&v);
    };

    Launch L{sg.st, &sc, &m->opt.kernels, nullptr, nullptr};

    // Upload patches and metadata to device.
    CK(cudaMemcpyAsync(b1, in->patches, size_t(patches) * size_t(in->patch_dim) * sizeof(float), cudaMemcpyHostToDevice,
                       sg.st));
    meta_host.resize(size_t(4 * N + n_segs + 1) + win_order.size() + win_bounds.size());
    std::memcpy(meta_host.data(), coords_h.data(), size_t(N) * sizeof(int32_t));
    std::memcpy(meta_host.data() + N, coords_w.data(), size_t(N) * sizeof(int32_t));
    std::memcpy(meta_host.data() + 2 * N, row_gh.data(), size_t(N) * sizeof(int32_t));
    std::memcpy(meta_host.data() + 3 * N, row_gw.data(), size_t(N) * sizeof(int32_t));
    std::memcpy(meta_host.data() + 4 * N, cu_host.data(), size_t(n_segs + 1) * sizeof(int32_t));
    std::copy(win_order.begin(), win_order.end(), meta_host.begin() + (4 * N + n_segs + 1));
    std::copy(win_bounds.begin(), win_bounds.end(), meta_host.begin() + (5 * N + n_segs + 1));
    CK(cudaMemcpyAsync(meta, meta_host.data(), meta_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice, sg.st));

    // Carve device Lin pointers inside GPU staging slot `dst`, optionally queueing async H2D copies from pinned host.
    auto bind_staged_lin = [&](const VisionLin& vl, unsigned char* dst, bool copy_host) -> Lin {
      size_t off_s = 0;
      auto carve = [&](size_t bytes, const void* src) -> void* {
        void* q = dst + off_s;
        off_s += align256(bytes);
        if (copy_host && bytes) CK(cudaMemcpyAsync(q, src, bytes, cudaMemcpyHostToDevice, dma_sg.st));
        return q;
      };
      const size_t ke = size_t(vl.eff_k());
      Lin out{};
      const bool is_packed = copy_host ? vl.w.packed() : (vl.disk_kind == VisionLin::kDiskPacked);
      const bool is_nvfp4 = copy_host ? (vl.w.q != nullptr) : (vl.disk_kind == VisionLin::kDiskNvfp4);
      const bool is_bf16 = copy_host ? (vl.w.w != nullptr) : (vl.disk_kind == VisionLin::kDiskBf16);
      if (is_packed) {
        out.blk.reserve(vl.w.blk.size());
        for (const BlockMat& bm : vl.w.blk) {
          const BlockLayout lo = blocks_layout(bm.dtype);
          const size_t per_row = ke / size_t(lo.values);
          const size_t db = size_t(bm.rows) * per_row * size_t(lo.stride);
          const size_t sb = size_t(bm.rows) * per_row * size_t(lo.scales) * sizeof(uint16_t);
          auto* d_data = static_cast<uint8_t*>(carve(db, bm.data));
          auto* d_scales = static_cast<uint16_t*>(carve(sb, bm.scales));
          out.blk.push_back(BlockMat{d_data, d_scales, bm.dtype, bm.rows, bm.q8});
        }
      } else if (is_nvfp4) {
        out.q = static_cast<uint8_t*>(carve(size_t(vl.N) * ke / 2, vl.w.q));
        out.s = static_cast<uint8_t*>(carve(size_t(vl.N) * ke / 16, vl.w.s));
        out.rs = static_cast<float*>(carve(size_t(vl.N) * sizeof(float), vl.w.rs));
      } else if (is_bf16) {
        out.w = static_cast<bf16*>(carve(size_t(vl.N) * ke * sizeof(bf16), vl.w.w));
      }
      return out;
    };

    // Flatten disk linears into <= 8 MiB chunks so the pinned host ring stays <= 16 MiB regardless of linear size.
    std::vector<std::pair<size_t, size_t>> lin_chunk_range;  // [begin, end) in disk_chunks per host_lins entry
    if (any_disk_lins) {
      lin_chunk_range.resize(host_lins.size());
      for (size_t i = 0; i < host_lins.size(); ++i) {
        const size_t b = disk_chunks.size();
        const VisionLin& vl = *host_lins[i];
        if (vl.on_disk) {
          for (size_t pos = 0; pos < vl.disk_bytes; pos += host_ring_stride) {
            const size_t nb = std::min(host_ring_stride, vl.disk_bytes - pos);
            disk_chunks.push_back(DiskChunk{vl.disk_off + pos, pos, nb});
          }
        }
        lin_chunk_range[i] = {b, disk_chunks.size()};
      }
      int cur_dev = 0;
      CK(cudaGetDevice(&cur_dev));
      disk_io.th = std::thread([&, cur_dev]() {
        try {
          CK(cudaSetDevice(cur_dev));
          for (size_t c = 0; c < disk_chunks.size(); ++c) {
            const int hs = int(c & 1);
            if (c >= 2) {
              const int64_t prev = int64_t(c) - 2;
              {
                std::unique_lock<std::mutex> lk(disk_io.mu);
                disk_io.cv.wait(lk, [&]() { return disk_io.stop || disk_io.dma_recorded[hs] >= prev; });
                if (disk_io.stop) return;
              }
              CK(cudaEventSynchronize(chunk_dma_done[hs].ev));
            }
            const DiskChunk& ch = disk_chunks[c];
            m->vision_disk.read_at(ch.disk_off, host_ring + size_t(hs) * host_ring_stride, ch.bytes);
            {
              std::lock_guard<std::mutex> lk(disk_io.mu);
              disk_io.io_done[hs] = int64_t(c);
            }
            disk_io.cv.notify_all();
          }
        } catch (...) {
          {
            std::lock_guard<std::mutex> lk(disk_io.mu);
            disk_io.err = std::current_exception();
          }
          disk_io.cv.notify_all();
        }
      });
    }

    Lin staged[2];
    auto kick_dma = [&](size_t idx) {
      const int s = n_slots == 2 ? int(idx & 1) : 0;
      const VisionLin& vl = *host_lins[idx];
      if (int64_t(idx) >= n_slots) CK(cudaStreamWaitEvent(dma_sg.st, comp_done[s].ev, 0));
      unsigned char* gpu_dst = stage_base + size_t(s) * slot_stride;
      if (vl.on_disk) {
        const auto [cb, ce] = lin_chunk_range[idx];
        for (size_t c = cb; c < ce; ++c) {
          const int hs = int(c & 1);
          {
            std::unique_lock<std::mutex> lk(disk_io.mu);
            disk_io.cv.wait(lk, [&]() { return disk_io.err != nullptr || disk_io.io_done[hs] == int64_t(c); });
            if (disk_io.err) std::rethrow_exception(disk_io.err);
          }
          const DiskChunk& ch = disk_chunks[c];
          unsigned char* host_src = host_ring + size_t(hs) * host_ring_stride;
          CK(cudaMemcpyAsync(gpu_dst + ch.gpu_off, host_src, ch.bytes, cudaMemcpyHostToDevice, dma_sg.st));
          CK(cudaEventRecord(chunk_dma_done[hs].ev, dma_sg.st));
          {
            std::lock_guard<std::mutex> lk(disk_io.mu);
            disk_io.dma_recorded[hs] = int64_t(c);
          }
          disk_io.cv.notify_all();
        }
      }
      staged[s] = bind_staged_lin(vl, gpu_dst, /*copy_host=*/!vl.on_disk);
      CK(cudaEventRecord(copy_done[s].ev, dma_sg.st));
    };

    size_t h_idx = 0;
    if (!host_lins.empty()) kick_dma(0);

    KernelOptions vopt_no_a4 = m->opt.kernels;
    vopt_no_a4.prefill_fp4 = false;
    KernelOptions vopt_a4 = m->opt.kernels;
    vopt_a4.prefill_fp4 = true;
    // the linear, then its bias (b: vl.N values, or none) onto the output as add_bias adds it (gemm: in a Q8_0 pass,
    // in its epilogue)
    auto run_vlin = [&](const VisionLin& vl, const float* inp, int ldi, float* outp, int ldo, int rows,
                        bool accumulate, const VisionVec& b) {
      if (b.present() && b.count != size_t(vl.N))
        throw std::runtime_error("encode_vision: a linear's bias is not as wide as its outputs");
      const float* bias = dev_vec(b);
      const int ke = vl.eff_k();
      Launch Lv = L;
      Lv.opt = vl.a4 ? &vopt_a4 : &vopt_no_a4;
      if (!vl.offloaded()) {
        gemm(inp, ldi, vl.w, vl.N, ke, outp, ldo, rows, accumulate, Lv, bias);
        return;
      }
      const int slot = n_slots == 2 ? int(h_idx & 1) : 0;
      if (n_slots == 1 && h_idx > 0) kick_dma(h_idx);
      CK(cudaStreamWaitEvent(sg.st, copy_done[slot].ev, 0));
      if (n_slots == 2 && h_idx + 1 < host_lins.size()) kick_dma(h_idx + 1);
      gemm(inp, ldi, staged[slot], vl.N, ke, outp, ldo, rows, accumulate, Lv, bias);
      CK(cudaEventRecord(comp_done[slot].ev, sg.st));
      ++h_idx;
    };

    auto run_vnorm = [&](const VNorm& vn, const float* src, int lds, float* dst, int ldd, int rows, int dim) {
      if (!vn.present()) {
        if (dst != src || ldd != lds)
          CK(cudaMemcpy2DAsync(dst, size_t(ldd) * sizeof(float), src, size_t(lds) * sizeof(float),
                               size_t(dim) * sizeof(float), size_t(rows), cudaMemcpyDeviceToDevice, sg.st));
        return;
      }
      if (vn.kind == FLYX_NORM_RMS) {
        rmsnorm(src, lds, dev_vec(vn.w), vn.offset, vn.eps, dst, ldd, rows, dim, sg.st);
        if (vn.b.present()) add_bias(dst, ldd, dev_vec(vn.b), rows, dim, sg.st);
      } else {
        layernorm(src, lds, dev_vec(vn.w), dev_vec(vn.b), vn.eps, dst, ldd, rows, dim, sg.st);
      }
    };

    int cur_rows = N, cur_width = 0;
    for (const Block* blk : p->block) {
      if (const auto* st = std::get_if<VisionStemBlock>(blk)) {
        float* patch_rows = class_segments.empty() ? x : h;
        gemm_f32(b1, st->in_dim, dev_vec(st->patch_w), st->hidden, st->in_dim, patch_rows, st->hidden, patches, false, sg.st);
        if (st->patch_b.present()) add_bias(patch_rows, st->hidden, dev_vec(st->patch_b), patches, st->hidden, sg.st);
        auto add_positions = [&](int start, int count) {
          float* dst = x + size_t(start) * st->hidden;
          if (st->pos_mode == FLYX_VPOS_ADD_FIXED && st->pos_w.present())
            vision_pos_embed_add(dst, dev_vec(st->pos_w), st->pos_rows, st->hidden, count, sg.st);
          else if ((st->pos_mode == FLYX_VPOS_BILINEAR_2D || st->pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL ||
                    st->pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO) &&
                   st->pos_w.present())
            vision_pos_embed_bilinear_add(dst, dev_vec(st->pos_w), st->pos_grid_h, st->pos_grid_w, st->hidden,
                                          d_ch + start, d_cw + start, d_gh + start, d_gw + start, count, sg.st,
                                          st->pos_mode != FLYX_VPOS_BILINEAR_2D,
                                          st->pos_mode == FLYX_VPOS_BILINEAR_HALF_PIXEL_ZERO);
        };
        if (class_segments.empty()) {
          add_positions(0, patches);
        } else {
          const size_t row_bytes = size_t(st->hidden) * sizeof(float);
          for (int g = 0; g < n_segs; ++g) {
            const int start = class_segments[g], count = class_segments[g + 1] - start - 1;
            float* dst = x + size_t(start) * st->hidden;
            CK(cudaMemcpyAsync(dst, dev_vec(st->cls_token), row_bytes, cudaMemcpyDeviceToDevice, sg.st));
            if (st->cls_position.present()) add_bias(dst, st->hidden, dev_vec(st->cls_position), 1, st->hidden, sg.st);
            CK(cudaMemcpyAsync(dst + st->hidden, h + size_t(start - g) * st->hidden, count * row_bytes,
                               cudaMemcpyDeviceToDevice, sg.st));
            add_positions(start + 1, count);
          }
        }
        if (st->pre_norm.present()) {
          run_vnorm(st->pre_norm, x, st->hidden, h, st->hidden, N, st->hidden);
          CK(cudaMemcpyAsync(x, h, size_t(N) * size_t(st->hidden) * sizeof(float), cudaMemcpyDeviceToDevice, sg.st));
        }
        cur_rows = N;
        cur_width = st->hidden;
      } else if (const auto* va = std::get_if<VitAttnBlock>(blk)) {
        const int pw = va->nh * va->hd;
        const int ld_h = std::max(va->hidden, va->w_qkv.eff_k());
        const int ld_o = std::max(pw, va->w_o.eff_k());
        run_vnorm(va->norm, x, va->hidden, h, ld_h, cur_rows, va->hidden);
        if (ld_h > va->hidden) vision_zero_tail(h, cur_rows, va->hidden, ld_h, sg.st);
        run_vlin(va->w_qkv, h, ld_h, b1, 3 * pw, cur_rows, false, va->qkv_b);
        auto head_norm = [&](const VNorm& qkn, int off_cols) {
          if (!qkn.present()) return;
          CK(cudaMemcpy2DAsync(b2, size_t(pw) * sizeof(float), b1 + off_cols, size_t(3 * pw) * sizeof(float),
                               size_t(pw) * sizeof(float), size_t(cur_rows), cudaMemcpyDeviceToDevice, sg.st));
          run_vnorm(qkn, b2, va->hd, b2, va->hd, cur_rows * va->nh, va->hd);
          CK(cudaMemcpy2DAsync(b1 + off_cols, size_t(3 * pw) * sizeof(float), b2, size_t(pw) * sizeof(float),
                               size_t(pw) * sizeof(float), size_t(cur_rows), cudaMemcpyDeviceToDevice, sg.st));
        };
        head_norm(va->q_norm, 0);
        head_norm(va->k_norm, pw);
        if (va->rope_mode != FLYX_VROPE_NONE)
          vision_rope_2d(b1, 3 * pw, 0, pw, va->nh, va->hd, va->theta, d_ch, d_cw, cur_rows, sg.st, va->rope_mode);
        const float scale = 1.f / std::sqrt(float(va->hd));
        if (va->window > 0) {  // by window: the rows gathered into b2, attended into h, put back in their order in b2
          vision_permute_rows(b1, 3 * pw, d_win_order, cur_rows, 3 * pw, b2, 3 * pw, false, sg.st);
          vision_attention(b2, 3 * pw, 0, pw, 2 * pw, va->nh, va->hd, d_win_bounds, n_wins, cur_rows, scale, h, pw,
                           sg.st);
          vision_permute_rows(h, pw, d_win_order, cur_rows, pw, b2, ld_o, true, sg.st);
        } else {
          vision_attention(b1, 3 * pw, 0, pw, 2 * pw, va->nh, va->hd, d_cu, n_segs, cur_rows, scale, b2, ld_o, sg.st);
        }
        if (ld_o > pw) vision_zero_tail(b2, cur_rows, pw, ld_o, sg.st);
        if (va->layer_scale.present()) {
          run_vlin(va->w_o, b2, ld_o, h, va->hidden, cur_rows, false, va->o_b);
          vision_residual_add(x, h, dev_vec(va->layer_scale), cur_rows, va->hidden, sg.st);
        } else {
          run_vlin(va->w_o, b2, ld_o, x, va->hidden, cur_rows, true, va->o_b);
        }
      } else if (const auto* vf = std::get_if<VitMlpBlock>(blk)) {
        const int ld_h = std::max({vf->hidden, vf->w_fc1.eff_k(), vf->gated ? vf->w_gate.eff_k() : 0});
        const int ld_i = std::max(vf->inter, vf->w_fc2.eff_k());
        run_vnorm(vf->norm, x, vf->hidden, h, ld_h, cur_rows, vf->hidden);
        if (ld_h > vf->hidden) vision_zero_tail(h, cur_rows, vf->hidden, ld_h, sg.st);
        run_vlin(vf->w_fc1, h, ld_h, b1, ld_i, cur_rows, false, vf->fc1_b);
        if (ld_i > vf->inter) vision_zero_tail(b1, cur_rows, vf->inter, ld_i, sg.st);
        if (vf->gated) {
          run_vlin(vf->w_gate, h, ld_h, b2, ld_i, cur_rows, false, vf->gate_b);
          if (ld_i > vf->inter) vision_zero_tail(b2, cur_rows, vf->inter, ld_i, sg.st);
          vact_gated(b2, b1, b1, size_t(cur_rows) * size_t(ld_i), vf->act, sg.st);
        } else {
          vact_apply(b1, size_t(cur_rows) * size_t(ld_i), vf->act, sg.st);
        }
        if (vf->layer_scale.present()) {
          run_vlin(vf->w_fc2, b1, ld_i, h, vf->hidden, cur_rows, false, vf->fc2_b);
          vision_residual_add(x, h, dev_vec(vf->layer_scale), cur_rows, vf->hidden, sg.st);
        } else {
          run_vlin(vf->w_fc2, b1, ld_i, x, vf->hidden, cur_rows, true, vf->fc2_b);
        }
      } else if (const auto* vm = std::get_if<VisionMergeBlock>(blk)) {
        const int ms = std::max(1, vm->merge_size), grp = ms * ms;
        if (!class_segments.empty()) {
          const size_t row_bytes = size_t(vm->in_hidden) * sizeof(float);
          for (int g = 0; g < n_segs; ++g) {
            const int start = class_segments[g], count = class_segments[g + 1] - start - 1;
            CK(cudaMemcpyAsync(h + size_t(start - g) * vm->in_hidden, x + size_t(start + 1) * vm->in_hidden,
                               count * row_bytes, cudaMemcpyDeviceToDevice, sg.st));
          }
          CK(cudaMemcpyAsync(x, h, patches * row_bytes, cudaMemcpyDeviceToDevice, sg.st));
          cur_rows = patches;
        }
        if (!vm->post_norm && vm->norm.present()) {
          run_vnorm(vm->norm, x, vm->in_hidden, h, vm->in_hidden, cur_rows, vm->in_hidden);
          CK(cudaMemcpyAsync(x, h, size_t(cur_rows) * size_t(vm->in_hidden) * sizeof(float), cudaMemcpyDeviceToDevice,
                             sg.st));
        }
        int out_r = cur_rows, merged_dim = vm->in_hidden;
        float* merged_ptr = x;
        if (vm->merge_mode == FLYX_VMERGE_SPATIAL_CONCAT) {
          if (cur_rows % grp != 0) throw std::runtime_error("encode_vision: patch count not divisible by merge_size^2");
          out_r = cur_rows / grp;
          merged_dim = vm->in_hidden * grp;
          merged_ptr = x;
        } else if (vm->merge_mode == FLYX_VMERGE_SPATIAL_INTERLEAVE) {
          if (cur_rows % grp != 0) throw std::runtime_error("encode_vision: patch count not divisible by merge_size^2");
          out_r = cur_rows / grp;
          merged_dim = vm->in_hidden * grp;
          vision_interleave_blocks(x, out_r, grp, vm->in_hidden, b2, sg.st);
          merged_ptr = b2;
        } else if (vm->merge_mode == FLYX_VMERGE_AVG_POOL_2D) {
          if (cur_rows % grp != 0) throw std::runtime_error("encode_vision: patch count not divisible by merge_size^2");
          out_r = cur_rows / grp;
          merged_dim = vm->in_hidden;
          vision_avg_pool_blocks(x, out_r, grp, vm->in_hidden, b2, sg.st);
          merged_ptr = b2;
        }
        const bool has_fc1 = vm->w_fc1.present(), has_fc2 = vm->w_fc2.present();
        const int ld_m1 = std::max(merged_dim, has_fc1 ? vm->w_fc1.eff_k() : (has_fc2 ? vm->w_fc2.eff_k() : 0));
        if (vm->post_norm && vm->norm.present()) {
          run_vnorm(vm->norm, merged_ptr, merged_dim, h, ld_m1, out_r, merged_dim);
          if (ld_m1 > merged_dim) vision_zero_tail(h, out_r, merged_dim, ld_m1, sg.st);
          merged_ptr = h;
        } else if (ld_m1 > merged_dim) {
          CK(cudaMemcpy2DAsync(h, size_t(ld_m1) * sizeof(float), merged_ptr, size_t(merged_dim) * sizeof(float),
                               size_t(merged_dim) * sizeof(float), size_t(out_r), cudaMemcpyDeviceToDevice, sg.st));
          vision_zero_tail(h, out_r, merged_dim, ld_m1, sg.st);
          merged_ptr = h;
        }
        if (has_fc1 && has_fc2) {
          const int ld_m2 = std::max(vm->merge_hidden, vm->w_fc2.eff_k());
          run_vlin(vm->w_fc1, merged_ptr, ld_m1, b1, ld_m2, out_r, false, vm->fc1_b);
          if (ld_m2 > vm->merge_hidden) vision_zero_tail(b1, out_r, vm->merge_hidden, ld_m2, sg.st);
          vact_apply(b1, size_t(out_r) * size_t(ld_m2), vm->act, sg.st);
          if (vm->fc2_out > 0) {  // out = out_norm(fc3(act2(fc2(...)))), fc2's outputs in b2 (merged_ptr read)
            const int ld_m3 = std::max(vm->fc2_out, vm->w_fc3.eff_k());
            run_vlin(vm->w_fc2, b1, ld_m2, b2, ld_m3, out_r, false, vm->fc2_b);
            if (ld_m3 > vm->fc2_out) vision_zero_tail(b2, out_r, vm->fc2_out, ld_m3, sg.st);
            vact_apply(b2, size_t(out_r) * size_t(ld_m3), vm->act2, sg.st);
            run_vlin(vm->w_fc3, b2, ld_m3, x, vm->out_hidden, out_r, false, vm->fc3_b);
            if (vm->out_norm.present()) {
              run_vnorm(vm->out_norm, x, vm->out_hidden, h, vm->out_hidden, out_r, vm->out_hidden);
              CK(cudaMemcpyAsync(x, h, size_t(out_r) * size_t(vm->out_hidden) * sizeof(float),
                                 cudaMemcpyDeviceToDevice, sg.st));
            }
          } else {
            run_vlin(vm->w_fc2, b1, ld_m2, x, vm->out_hidden, out_r, false, vm->fc2_b);
          }
        } else if (has_fc2) {
          run_vlin(vm->w_fc2, merged_ptr, ld_m1, b1, vm->out_hidden, out_r, false, vm->fc2_b);
          CK(cudaMemcpyAsync(x, b1, size_t(out_r) * size_t(vm->out_hidden) * sizeof(float), cudaMemcpyDeviceToDevice,
                             sg.st));
        } else if (has_fc1) {
          run_vlin(vm->w_fc1, merged_ptr, ld_m1, b1, vm->out_hidden, out_r, false, vm->fc1_b);
          CK(cudaMemcpyAsync(x, b1, size_t(out_r) * size_t(vm->out_hidden) * sizeof(float), cudaMemcpyDeviceToDevice,
                             sg.st));
        } else if (merged_ptr != x) {
          CK(cudaMemcpyAsync(x, merged_ptr, size_t(out_r) * size_t(merged_dim) * sizeof(float), cudaMemcpyDeviceToDevice,
                             sg.st));
        }
        cur_rows = out_r;
        cur_width = vm->out_hidden;
      }
    }

    if (cur_rows > out_cap_rows)
      throw std::runtime_error("encode_vision: output buffer too small (" + std::to_string(cur_rows) + " > " +
                               std::to_string(out_cap_rows) + ")");
    CK(cudaMemcpyAsync(out_embeds, x, size_t(cur_rows) * size_t(cur_width) * sizeof(float), cudaMemcpyDeviceToHost,
                       sg.st));
    if (borrowed && m->prefill_ev) CK(cudaEventRecord(m->prefill_ev, sg.st));
    CK(cudaStreamSynchronize(sg.st));
    if (dma_sg.st) CK(cudaStreamSynchronize(dma_sg.st));
    if (disk_io.th.joinable()) disk_io.th.join();
    if (disk_io.err) std::rethrow_exception(disk_io.err);
    if (out_rows) *out_rows = cur_rows;
    return 0;
  });
}

// The most patches of one image encode_vision encodes now without an allocation the device refuses, up to the plan's
// rows (the model's own most patches, plan::build) and the rows its kernels run (vision_kernel_rows): its arena in the
// prefill workspace where that holds it (as encode_vision borrows it), else in free memory past the paging floor, and a
// staging slot for its offloaded linears in what the workspace leaves past the arena, else in that free memory.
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
      const VisionArena arena = size_vision_arena(p, N, patches);
      const size_t base = arena.base_bytes(N, 1), slot = arena.host_lins.empty() ? 0 : arena.slot_stride();
      if (workspace >= base) return workspace - base >= slot || pages(slot) <= spare;
      if (use_paged_vmm) {
        const size_t total = slot > 0 ? (((base + 255) & ~size_t(255)) + slot) : base;
        return pages(total) <= spare;
      }
      return pages(base) + pages(slot) <= spare;
    };
    // fits(lo); 0: none.  An arena's kernel rows do not follow its rows (size_vision_arena's max_k: its blocks' widths).
    int lo = 0, hi = std::max(0, std::min(p->max_rows, vision_kernel_rows(size_vision_arena(p, 1, 1)) - class_rows));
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
