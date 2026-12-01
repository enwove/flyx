// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Link the production binder and runtime with a backend.cpp whose device allocator can refuse a small request (or
// fail its room check otherwise).
#include <algorithm>
#include <array>
#include <numeric>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <cuda.h>

#include "backends/cuda/loader/loader.h"
#include "backends/cuda/runtime/offload/expert_path.h"
#include "backends/cuda/runtime/offload/expert_placement.h"
#include "backends/cuda/runtime/offload/host_handoff.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "core/plan/budget.h"

namespace flyx::cuda {
namespace {
bool refuse_room = false;
bool room_error = false;  // the room check fails otherwise than for want of memory
cudaError_t allocation_error = cudaSuccess;

void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string(what) + ": " + g_error);
}

// A refused expert page names the memory that is short: a host page's refusal is the machine's memory (the elastic load
// must not keep fewer experts on the GPU for it, which would ask more of it), a device page's the GPU's.
void expert_page_refusals() {
  const auto thrown = [](int result, bool host) {
    try {
      expert_page_check(result, host, 64ull << 20, "allocating expert page");
    } catch (const OutOfHostMemory& e) {
      return std::string("host: ") + e.what();
    } catch (const OutOfDeviceMemory&) {
      return std::string("device");
    } catch (const std::exception&) {
      return std::string("other");
    }
    return std::string("none");
  };
  const std::string host = thrown(CUDA_ERROR_OUT_OF_MEMORY, true);
  require(host.rfind("host: out of host memory: 64 MiB", 0) == 0, "a refused host page: OutOfHostMemory");
  require(thrown(CUDA_ERROR_OUT_OF_MEMORY, false) == "device", "a refused device page: OutOfDeviceMemory");
  require(thrown(CUDA_ERROR_INVALID_VALUE, true) == "other", "another error on a host page: neither");
  require(thrown(CUDA_SUCCESS, true) == "none", "a page made: nothing thrown");
}

void certified_head_capability() {
  flyx_bmodel m;
  HeadBlock h{};
  h.hidden = 32;
  h.vocab = 64;
  auto* w = m.alloc<bf16>(size_t(h.hidden) * h.vocab);
  CK(cudaMemset(w, 0, size_t(h.hidden) * h.vocab * sizeof(bf16)));
  h.w = w;
  h.softcap = 1.f;
  m.blocks.emplace_back(h);
  make_head_fp8(&m);
  require(m.opt.kernels.head_cert && !m.has_certified_head, "softcapped head preserves its requested option");
  std::get<HeadBlock>(m.blocks.front()).softcap = 0.f;
  const size_t base = m.bytes;
  make_head_fp8(&m);
  require(m.has_certified_head && m.bytes > base, "certified head is available after binding its planes");
  require(trim(&m, 1) > 0 && m.bytes == base && !m.has_certified_head && m.opt.kernels.head_cert,
          "trimming the certificate preserves the requested option");
}

void oom_paths() {
  flyx_seq dry;
  dry.dry = true;
  for (int which = 0; which < 3; ++which) {
    bool rejected = false;
    try {
      if (which == 0) dry.alloc<float>(SIZE_MAX);
      if (which == 1) dry.host_alloc<float>(SIZE_MAX);
      if (which == 2) dry.pinned_alloc<float>(SIZE_MAX);
    } catch (const std::overflow_error&) {
      rejected = true;
    }
    require(rejected && !dry.arena_dev_bytes && !dry.arena_host_bytes, "overflow leaves sequence arenas empty");
  }
  flyx_bmodel m;
  m.hidden = m.vocab = m.need.k_max = 64;
  flyx_node node{FLYX_NODE_COMMIT, 0, 0};
  flyx_program prefill{FLYX_PHASE_PREFILL, 0, 32, 1, &node};
  flyx_plan* plan = nullptr;
  refuse_room = true;
  require(lower(&m, &prefill, &plan) == FLYX_ERR_OOM && !plan, "prefill slab OOM through lower");
  refuse_room = false;

  // A session's device arena, in pieces where the driver maps memory (device_pieces) or else one allocation, and the
  // counting sequence's single piece (device_alias): each asks device_room first.
  const flyx_seq_layout layout{64, INT32_MAX, FLYX_KV_READ_ALL, 0, 0, FLYX_STRATA_INHERIT};
  flyx_seq* seq = nullptr;
  refuse_room = true;
  allocation_error = cudaErrorMemoryAllocation;
  require(seq_new_in(&m, &layout, &seq) == FLYX_ERR_OOM && !seq, "device arena OOM through seq_new_in");
  flyx_plan round{};
  plan_lowered(&m, &round);  // graph_room must create its counting sequence
  flyx_seq_size size{};
  require(seq_size(&m, &layout, &size) == FLYX_ERR_OOM &&
              g_error.find("sizing the round graphs") != std::string::npos,
          "counting sequence arena OOM through seq_size");
  refuse_room = false;
  allocation_error = cudaSuccess;
  room_error = true;
  require(seq_size(&m, &layout, &size) == -1, "other arena errors retain their status");
  room_error = false;
}

// NVML's figures as gpu_memory makes them the device's free and total memory on Windows: the total less what the
// driver reserves of the device for itself where nvmlDeviceGetMemoryInfo_v2 tells it, the used memory nvidia-smi
// shows plus the free memory (RTX 5070 Ti, driver 610.88: 16,303 MiB, 308 reserved).  Without v2, the free memory
// alone; with figures that do not add up, cudaMemGetInfo's.
void memory_figures() {
  constexpr uint64_t kMiB = 1ull << 20;
  auto made = [](const NvmlFigures& n, size_t* free, size_t* total) {
    *free = 1, *total = 16303 * kMiB;  // cudaMemGetInfo's
    memory_of(n, free, total);
  };
  size_t free = 0, total = 0;
  NvmlFigures v2;
  v2.v2 = true, v2.total = 16303 * kMiB, v2.reserved = 308 * kMiB, v2.free = 10326 * kMiB;
  made(v2, &free, &total);
  require(free == 10326 * kMiB && total == 15995 * kMiB, "the reserved memory is no program's: out of the total");
  NvmlFigures v1;
  v1.v1 = true, v1.total = 16303 * kMiB, v1.free = 10326 * kMiB;
  made(v1, &free, &total);
  require(free == 10326 * kMiB && total == 16303 * kMiB, "without v2 the free memory alone");
  NvmlFigures odd = v2;
  odd.reserved = 16303 * kMiB;
  made(odd, &free, &total);
  require(free == 1 && total == 16303 * kMiB, "a reserve as large as the device: cudaMemGetInfo's figures");
  odd = v2;
  odd.free = 16000 * kMiB;
  made(odd, &free, &total);
  require(free == 1 && total == 16303 * kMiB, "more free than the device less its reserve: cudaMemGetInfo's");
  made(NvmlFigures{}, &free, &total);
  require(free == 1 && total == 16303 * kMiB, "no NVML: cudaMemGetInfo's figures");
}

// What this process holds of the device as Windows counts it (DXGI, the adapter of device 0); 0 where the system
// does not tell a process's share, and the checks of what the memory took are skipped: the device's free memory is
// every program's, and the GPU tests run beside each other.
int64_t held_now() {
  CK(cudaDeviceSynchronize());
  return int64_t(gpu_process_memory());
}

// device_pieces: device memory in pieces of kPieceBytes (or of the granularity, where it is larger) that hold what is
// written to each, and take what they map; device_alias: a range as long over one piece, where a byte written shows at
// the same offset in every other piece; both give their memory back when released (a session's arena and the counting
// sequence's: build_seq).
void pieces_and_alias() {
  constexpr size_t kMiB = 1ull << 20, kBytes = 64 * kMiB + 12345;
  CK(cudaSetDevice(0));
  remember_device(0);  // the adapter gpu_process_memory reads
  const size_t gran = vmm_granularity(), piece = std::max(gran, kPieceBytes / gran * gran);
  const int64_t before = held_now();
  const bool counted = before > 0;
  if (!counted) std::printf("  device_pieces, device_alias: no process memory figure, what they take not checked\n");
  {
    DevicePieces pieces;
    unsigned char* p = static_cast<unsigned char*>(device_pieces(kBytes, &pieces));
    if (!p) {
      std::printf("  skip device_pieces: the driver maps no memory\n");
      return;
    }
    require(pieces.bytes >= kBytes && pieces.bytes % gran == 0 && pieces.mapped == pieces.bytes &&
                pieces.handles.size() == (pieces.bytes + piece - 1) / piece,
            "device_pieces: the range in pieces");
    for (size_t i = 0; i < pieces.handles.size(); ++i) CK(cudaMemset(p + i * piece, int(i + 1), 16));
    std::vector<unsigned char> got(pieces.handles.size());
    for (size_t i = 0; i < got.size(); ++i) CK(cudaMemcpy(&got[i], p + i * piece, 1, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got.size(); ++i) require(got[i] == (i + 1) % 256, "device_pieces: each piece its own");
    const int64_t took = held_now() - before;
    require(!counted || (took >= int64_t(64 * kMiB) && took <= int64_t(pieces.bytes + 4 * kMiB)),
            "device_pieces: what it maps");
  }
  require(!counted || held_now() <= before + int64_t(2 * kMiB), "device_pieces: the memory back when released");
  {
    DevicePieces alias;
    unsigned char* p = static_cast<unsigned char*>(device_alias(kBytes, &alias));
    require(p && alias.granule_mappings && alias.handles.size() == 1 && alias.bytes >= kBytes &&
                alias.mapped == alias.bytes,
            "device_alias: one piece");
    const int64_t took = held_now() - before;
    require(!counted || took <= int64_t(gran + 2 * kMiB), "device_alias: one piece of memory under the range");
    CK(cudaMemset(p + 5, 0x5a, 1));
    unsigned char at[2] = {};
    CK(cudaMemcpy(&at[0], p + gran + 5, 1, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&at[1], p + alias.bytes - gran + 5, 1, cudaMemcpyDeviceToHost));
    require(at[0] == 0x5a && at[1] == 0x5a, "device_alias: every piece the same memory");
  }
  require(!counted || held_now() <= before + int64_t(2 * kMiB), "device_alias: the memory back when released");
  {
    DevicePieces first, second;
    auto* a = static_cast<uint8_t*>(expert_pages(2 * gran, gran, &first));
    auto* b = static_cast<uint8_t*>(expert_pages(2 * gran, gran, &second));
    if (!a || !b) return;
    uint8_t* scratch = nullptr;
    CK(cudaMalloc(&scratch, gran));
    CK(cudaMemset(a, 0x45, gran));
    CK(cudaMemset(b + gran, 0x98, gran));
    DevicePieces slot;
    auto* staging = static_cast<uint8_t*>(expert_pages(2 * gran, 2 * gran, &slot));
    require(staging != nullptr, "device prompt slot");
    std::vector<uint8_t> hot{1, 0};
    MappedExpertPair::PromptPlane prompt;
    prompt.hot = &hot;
    prompt.source = a;
    prompt.bytes = gran + 13;  // the final granule is padded in VMM, but only 13 bytes belong to the plane
    prompt.dest = static_cast<uint8_t*>(expert_page_view({first.handles[0], slot.handles[1]}, &prompt.view));
    require(prompt.dest != nullptr, "contiguous prompt plane");
    CK(cudaMemset(staging, 0xaa, 2 * gran));
    CK(cudaMemset(a + gran, 0x72, gran));
    prompt.upload(nullptr);
    std::array<uint8_t, 15> edge{};
    CK(cudaMemcpy(edge.data(), prompt.dest + gran - 1, edge.size(), cudaMemcpyDeviceToHost));
    require(edge.front() == 0x45 && edge[1] == 0x72 && edge[13] == 0x72 && edge.back() == 0xaa,
            "resident and staged host pages preserve the tail of the slot");
    const auto resident = first.handles[0], host = second.handles[1];
    copy_expert_pages(first, 0, second, 1, scratch);
    CK(cudaStreamSynchronize(nullptr));
    exchange_expert_backing(first, 0, second, 1);
    replace_expert_view_page(prompt.view, 0, slot.handles[0]);
    hot[0] = 0;
    prompt.upload(nullptr);
    CK(cudaMemcpy(edge.data(), prompt.dest + gran - 1, edge.size(), cudaMemcpyDeviceToHost));
    require(edge.front() == 0x45 && edge[1] == 0x72 && edge.back() == 0xaa,
            "a demoted resident page is staged at the same prompt address");
    require(first.handles[0] == host && second.handles[1] == resident, "global page exchange preserves device quota");
    std::vector<uint8_t> bytes(gran);
    for (const auto [src, expected] : {std::pair{a, 0x45}, std::pair{b + gran, 0x98}}) {
      CK(cudaMemcpy(bytes.data(), src, gran, cudaMemcpyDeviceToHost));
      require(std::all_of(bytes.begin(), bytes.end(), [&](uint8_t v) { return v == expected; }),
              "each projection keeps its bytes and device address after promotion");
    }
    CK(cudaFree(scratch));
  }
  require(!counted || held_now() <= before + int64_t(2 * kMiB), "expert pages released after cross-layer exchange");
}

void residual_query_extent() {
  RelAttnBlock a;
  a.hidden = 2304;
  a.window = 1024;
  require(a.res_query_bytes() == 2304 * sizeof(float), "SWA warms one residual query");
  a.window = 0;
  require(a.res_query_bytes() == 3 * 2304 * sizeof(float), "full attention warms three residual queries");
}

void drafter_dimensions() {
  flyx_bmodel m;
  DFlashBlock b;
  m.hidden = b.hidden = b.target_hidden = b.hd = 64;
  b.n_taps = b.nh = b.nkv = 1;
  b.block = b.sel_topk = 2;
  b.dspine.code = 256;
  b.dspine.rank = kDSpineMaxRank;
  std::string why;
  require(supported(&m, b, &why), "the widest portable DSpine rank opens");
  b.dspine.rank += 8;
  require(!supported(&m, b, &why), "a rank beyond portable shared memory is refused");
  b.dspine.rank = 128;
  DFlashLayer l;
  l.attn_proj.blk = {BlockMat{nullptr, nullptr, FLYX_DT_GGML_Q8_0, 1, true}};
  m.blocks = {b, l};
  require(row_needs(&m).k_max == 256 && row_needs(&m).q8, "scratch covers the code and Q8 convolution");
  std::swap(b.dspine.rank, b.dspine.code);
  m.blocks[0] = b;
  require(row_needs(&m).k_max == 256, "scratch covers the rank");

  flyx_block block{};
  block.kind = FLYX_BLOCK_DSPINE;
  block.dspine.n_taps = 1;
  flyx_model_desc desc{};
  desc.blocks = &block;
  desc.n_blocks = 1;
  desc.hidden = INT32_MAX - 63;
  require(kernel_limits(desc, &why), "largest padded DSpine tap row");
  ++desc.hidden;
  require(!kernel_limits(desc, &why), "DSpine tap padding would overflow");
}

void staging_width() {
  const size_t limit = kLoadSlotBytes / sizeof(uint16_t);
  require(quant_row_bytes(limit, "matrix") == kLoadSlotBytes, "a BF16 row fits at the limit");
  flyx_bmodel m;
  flyx_tensor_view view{"matrix", FLYX_DT_BF16, 2, {1, int64_t(limit + 1)}};
  flyx_weight weight{&view};
  flyx_model_desc desc{};
  desc.n_weights = 1;
  desc.weights = &weight;
  WeightLoader loader(&m, desc);
  refuse_room = true;  // an accidental allocation fails before any input could be read
  for (int type : {FLYX_DT_BF16, FLYX_DT_F16, FLYX_DT_F32, FLYX_DT_F64}) {
    view.dtype = type;
    for (auto quant : {DraftQuant::kNvfp4, DraftQuant::kQ8}) {
      for (bool reorder : {false, true}) {
        std::vector<WeightLoader::RowOrder> orders;
        if (reorder) orders.emplace_back([](size_t i) { return i; });
        for (int extra : {1, 64}) {
          view.shape[1] = int64_t(limit + extra);
          bool refused = false;
          try {
            loader.lin_stack_quant({0}, quant, nullptr, orders);
          } catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("64 MiB") != std::string::npos;
          }
          require(refused && m.bytes == 0, "wide quantized row refused before output allocation");
        }
      }
    }
  }
  refuse_room = false;
}

// A session's strata scratch keeps log-sum-exps for every row it holds: rows x query heads x half the context in
// binary16.  Inkling-2's 24 heads at 1M positions take 403 MB for FLYX_MAX_ROWS rows, 201 MB for DSpark's widest
// round of 8, so the session holds the widest lowered round's rows (flyx_bmodel::round_rows), not FLYX_MAX_ROWS.
void strata_scratch_rows() {
  flyx_bmodel m;
  auto lse = [&](int rows) {
    flyx_seq s;
    s.dry = true;
    s.cap = 1 << 20;
    s.strata.how = {16, 32, 0, 256};
    strata_scratch(&m, &s, s.strata, rows, 24, 8, 128);
    return s.strata_lse_bytes;
  };
  require(lse(16) == size_t(16) * 24 * 524288 * 2 && lse(8) * 2 == lse(16),
          "strata log-sum-exps sized by the rows the scratch holds");
  require(m.round_rows == 1, "a model with no round lowered holds one row");
}

// The copy ring's chunks (flyx_seq::plan_copy_chunks): each holds every key its splits read for rows at every total a
// launch made at its anchor reaches (kCopyPlanReach), whole 32-key tiles, within the ring's buffers
// (copy_chunk_positions); at the full context no more chunks than asked; at 1M positions a sixteenth of a copy each.
void copy_chunk_plans() {
  for (const int cap : {3000, 20000, 131072, 400000, 1 << 20}) {
    for (const int splits : {64, 32}) {
      for (const int asked : {1, 4, 16, 64}) {
        const int positions = copy_chunk_positions(cap, splits, asked);
        require(positions % 32 == 0 && positions <= strata_positions(cap), "a copy ring buffer of whole tiles");
        const int last = std::max(0, cap - kCopyPlanReach) / 16 * 16;
        for (const int anchor : {0, 16, 4096, 8000, 8064, 8192, cap / 3 / 16 * 16, last, (cap - 17) / 16 * 16}) {
          if (anchor >= cap) continue;
          const flyx_seq::CopyPlan p = flyx_seq::plan_copy_chunks(cap, splits, positions, anchor);
          require(p.n >= 1 && p.n <= splits && p.split[0] == 0 && p.split[p.n] == splits && p.anchor == anchor,
                  "a copy's chunks cover the scan's splits");
          require(anchor != last || p.n <= std::max(1, std::min(asked, splits)), "no more chunks than asked");
          const int t1 = int(std::min<long long>(cap, (long long)anchor + kCopyPlanReach));
          for (int c = 0; c < p.n; ++c) {
            require(p.lo[c] % 32 == 0 && p.hi[c] >= p.lo[c] && (p.hi[c] + 31) / 32 * 32 - p.lo[c] <= positions,
                    "a chunk in a ring buffer");
            for (int t = std::min(cap, anchor + 1); t <= t1; ++t)
              for (int sp = p.split[c]; sp < p.split[c + 1]; ++sp) {
                int ks = 0, ke = 0;
                attn_split_range(t, sp, splits, &ks, &ke);
                require(ks >= ke || (ks >= p.lo[c] && ke <= p.hi[c]), "a chunk holds every key its splits read");
              }
          }
        }
      }
    }
  }
  require(copy_chunk_positions(1 << 20, 64, 16) * 8 < (1 << 20) && copy_chunk_positions(1 << 20, 64, 1) == 1 << 20,
          "at 1M positions a chunk of 16 holds under an eighth of a copy");
}

// A cache in tiers of Inkling-2's shape (8 KV heads of 128, fp8: 2,112 bytes a position with its scales) with a 2-bit
// copy (576 bytes a position: 604 MB at 1M), its first `device_positions` on the GPU, its copy in host memory or there.
KvBuf strata_cache(int cap, int device_positions, bool hosted) {
  KvBuf b;
  b.cap = cap;
  b.nkv = 8;
  b.row = 8 * 128;
  b.vk = b.vv = reinterpret_cast<void*>(uintptr_t(256));
  b.ks_host = b.vs_host = reinterpret_cast<float*>(uintptr_t(256));
  b.device_positions = device_positions;
  b.bits = 2;
  b.words = strata_words(128, 2);
  b.q_group = size_t(b.nkv) * 16 * size_t(b.words) * sizeof(uint32_t);
  b.q_bytes = size_t(strata_positions(cap)) * size_t(b.nkv) * size_t(b.words) * sizeof(uint32_t);
  b.copy_hosted = hosted;
  return b;
}

// A session of 8 such caches at `cap` positions, the first `device_positions` of each on the GPU, the copies of
// `hosted` of them in host memory and the others' codes in the pool (copy_bytes), stagings of 64 MiB.
void strata_session(flyx_seq* s, int cap, int device_positions, int hosted) {
  s->dry = true;
  s->cap = cap;
  s->kv.clear();
  s->copy_bytes = 0;
  s->staging_bytes = size_t(64) << 20;
  for (int i = 0; i < 8; ++i) {
    s->kv.push_back(strata_cache(cap, device_positions, i < hosted));
    if (i >= hosted) s->copy_bytes += 2 * s->kv.back().q_span();
  }
}

// The copy ring a session with copies in host memory makes (copy_ring_geometry), asked for 16 chunks: at 1M positions
// buffers of a sixteenth of a copy, four of them (two layers' worth staged ahead); where a wide round plan is lowered,
// whole copies in two buffers, which every plan reads in one chunk (each copied once for all of a wide round's rows),
// one with one copy in host memory; one buffer without stage_ahead.
void copy_ring_shapes() {
  const int cap = (1 << 20) + 64;
  BackendOptions chunks;
  chunks.strata_copy_chunks = 16;
  flyx_bmodel m(chunks);
  flyx_seq s;
  strata_session(&s, cap, 0, 4);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 16 && s.copy_ring == 4 && s.copy_chunk_positions == copy_chunk_positions(cap, 64, 16) &&
              s.copy_chunk_positions * 8 < cap,
          "a copy ring of chunks at 1M positions");
  strata_session(&s, cap, 700000, 4);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 16 && s.copy_ring == 4, "16 chunks asked for: chunks whatever the layout");
  m.wide_round = true;
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 1 && s.copy_ring == 2 && s.copy_chunk_positions == strata_positions(cap),
          "a model with a wide round: whole copies in the ring");
  for (const int anchor : {0, 4096, cap / 2 / 16 * 16, (cap - 17) / 16 * 16})
    require(flyx_seq::plan_copy_chunks(cap, 64, s.copy_chunk_positions, anchor).n == 1,
            "a whole copy read in one chunk at every anchor");
  strata_session(&s, cap, 0, 1);
  copy_ring_geometry(&m, &s);
  require(s.copy_ring == 1, "whole copies, one in host memory: one buffer");
  BackendOptions unstaged = chunks;
  unstaged.kernels.stage_ahead = false;
  flyx_bmodel n(unstaged);
  n.wide_round = true;
  strata_session(&s, cap, 0, 4);
  copy_ring_geometry(&n, &s);
  require(s.copy_ring == 1, "without stage_ahead one buffer, copied by the attention's stream");
  n.wide_round = false;
  copy_ring_geometry(&n, &s);
  require(s.copy_chunks_cap == 16 && s.copy_ring == 1, "chunks without stage_ahead: one buffer");
  require(copy_chunk_positions(1 << 20, 32, 64) == copy_chunk_positions(1 << 20, 32, 32),
          "no more chunks than the scan's splits");
}

// strata_copy_chunks=0 (the default): the ring only where it is what keeps copies on the GPU (copy_ring_buys).  At 1M
// positions with 4 of 8 copies in host memory and 12,288 positions on the GPU (an RTX 5070 Ti's, 207 MB of them), the
// ring's 4 buffers take 1.05 GB less than whole copies' 2 and the GPU's positions less than a copy (604 MB): chunks.
// With 65,536 positions there (1.11 GB), the count asked for: whole copies, as many buffers as copies in host memory.
// Whole copies where the ring takes no less (at 32K positions its buffers hold a copy's every position twice).
void copy_ring_auto() {
  const size_t mb = 1000 * 1000;
  require(copy_ring_buys(207 * mb, 1050 * mb, 604 * mb) && !copy_ring_buys(604 * mb, 1050 * mb, 604 * mb) &&
              !copy_ring_buys(500 * mb, 400 * mb, 604 * mb) && !copy_ring_buys(0, 0, 604 * mb),
          "the ring where the GPU's positions take less than a copy and than whole copies' buffers past its own");
  require(pool_owned(10 * mb, 64 * mb, 0, 2 << 20) == 64 * mb && pool_owned(100 * mb, 64 * mb, 0, 1) == 100 * mb &&
              pool_owned(100 * mb, 64 * mb, 20 * mb, 1) == 80 * mb &&
              pool_owned(100 * mb, 64 * mb, 50 * mb, 1) == 64 * mb,
          "a pool's own bytes past its stagings and the prefill slab it overlays");
  const int cap = (1 << 20) + 64;
  flyx_bmodel m;
  flyx_seq s;
  strata_session(&s, cap, 12288, 4);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == kCopyChunksAuto && s.copy_ring == 4, "1M positions, 12,288 on the GPU: the ring");
  strata_session(&s, cap, 0, 8);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == kCopyChunksAuto, "every copy in host memory, no position on the GPU: the ring");
  strata_session(&s, cap, 65536, 4);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 1 && s.copy_ring == 2 && s.copy_chunk_positions == strata_positions(cap),
          "1M positions, 65,536 on the GPU: whole copies");
  strata_session(&s, cap, 700000, 1);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 1 && s.copy_ring == 1, "one copy in host memory, whole: one buffer");
  strata_session(&s, 32768, 0, 8);
  copy_ring_geometry(&m, &s);
  require(s.copy_chunks_cap == 1 && s.copy_ring == 2,
          "32K positions: the ring's 4 buffers of 16,384 take what 2 whole copies do, whole copies");
}

// The room a session's graphs keep for a copy in host memory read through the ring (graph_keep), past what the plan
// was counted at: 2 kernels a chunk past the first and, staged ahead, 2 branches a chunk (the graph's first 128 KiB,
// each other 6 KiB); a stage kernel a chunk more without DMA; its DMA's copies from host memory nothing.
void graph_room_hosted() {
  // The room for a session of 8 copies, `host` of them in host memory, on a model of `options` with one counted plan.
  auto keep = [](BackendOptions options, int host) {
    options.graphs = true;
    flyx_bmodel m(options);
    m.graph_prices = graph_prices(120);
    flyx_plan round{};
    plan_lowered(&m, &round);
    plan_counted(&m, &round, size_t(1) << 20);
    flyx_seq s;
    s.dry = true;
    s.m = &m;
    s.kv_method = FLYX_KV_STRATA;
    s.copies = 8;
    s.copy_chunks_cap = 16;
    s.copy_host = host;
    const size_t bytes = graph_keep(s);
    forget_graphs(&m, &round);
    return bytes;
  };
  const BackendOptions staged;
  const size_t resident = keep(staged, 0), kernel = graph_prices(120).kernel;
  require(resident == (size_t(1) << 20) + (kGraphHeadNodes + kStrataNodes * 8) * kernel,
          "copies on the GPU: the plan's count, other heads and the copies' scans");
  const size_t forks = 2 * 8 * 16;
  const size_t hosted = keep(staged, 8);
  require(hosted - resident == 2 * 8 * 15 * kernel + kGraphForkBytes + (forks - 1) * kGraphForkMoreBytes,
          "8 copies in host memory, 16 chunks each: their scans and copies, and their branches");
  BackendOptions no_dma = staged;
  no_dma.stage_dma = false;
  require(keep(no_dma, 8) - hosted == 8 * 16 * kernel, "without DMA a stage kernel a chunk");
  BackendOptions unstaged = staged;
  unstaged.stage_dma = true;
  unstaged.kernels.stage_ahead = false;
  require(hosted - keep(unstaged, 8) == kGraphForkBytes + (forks - 1) * kGraphForkMoreBytes,
          "nothing staged ahead: no branches");
}

// A graph's copies priced by where they copy (graph_size): between device buffers GraphPrices::copy, to or from
// page-locked host memory nothing (by their kind, or by the pointer where the kind is cudaMemcpyDefault).
void graph_host_copies() {
  constexpr size_t kBytes = 4096;
  void *device = nullptr, *host = nullptr;
  CK(cudaMalloc(&device, 2 * kBytes));
  CK(cudaHostAlloc(&host, kBytes, cudaHostAllocMapped));
  cudaStream_t st = nullptr;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  CK(cudaMemcpyAsync(device, host, kBytes, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(host, device, kBytes, cudaMemcpyDeviceToHost, st));
  CK(cudaMemcpyAsync(device, host, kBytes, cudaMemcpyDefault, st));
  CK(cudaMemcpyAsync(static_cast<char*>(device) + kBytes, device, kBytes, cudaMemcpyDeviceToDevice, st));
  cudaGraph_t g = nullptr;
  CK(cudaStreamEndCapture(st, &g));
  const GraphPrices price = graph_prices(120);
  const GraphSize size = graph_size(g, price);
  require(size.copies == 4 && size.host_copies == 3 && size.bytes == kGraphBytes + price.copy,
          "copies to and from host memory priced at nothing, one between device buffers at its price");
  CK(cudaGraphDestroy(g));
  CK(cudaStreamDestroy(st));
  CK(cudaFreeHost(host));
  CK(cudaFree(device));
}

template <class T>
bool on_device(const T* ptr, const std::vector<T>& expected) {
  std::vector<T> actual(expected.size());
  CK(cudaMemcpy(actual.data(), ptr, actual.size() * sizeof(T), cudaMemcpyDeviceToHost));
  return actual == expected;
}

void quantized_bytes(DraftQuant quant) {
  constexpr int rows = 3, cols = 64;
  std::vector<float> values(rows * cols);
  for (int i = 0; i < rows * cols; ++i) values[i] = float(i % 31 - 15) * float(i / cols + 1);
  flyx_tensor_view view{"matrix", FLYX_DT_F32, 2, {rows, cols}, values.data(), values.size() * sizeof(float)};
  flyx_weight weight{&view};
  flyx_model_desc desc{};
  desc.n_weights = 1;
  desc.weights = &weight;
  flyx_bmodel m;
  WeightLoader loader(&m, desc);
  const auto reverse = [](size_t r) { return rows - 1 - r; };
  const Lin lin = loader.lin_stack_quant({0}, quant, nullptr, {reverse});
  loader.finish();
  if (quant == DraftQuant::kQ8) {
    std::vector<uint8_t> payload(rows * cols);
    std::vector<uint16_t> scales(rows * cols / 32);
    for (int r = 0; r < rows; ++r)
      ops::quantize_row_q8_0(values.data() + reverse(r) * cols, cols, cols, payload.data() + r * cols,
                             scales.data() + r * cols / 32);
    require(on_device(lin.blk.at(0).data, payload) && on_device(lin.blk[0].scales, scales), "Q8 loader planes");
  } else {
    std::vector<uint8_t> payload(rows * cols / 2), scales(rows * cols / 16);
    std::vector<float> rs(rows);
    for (int r = 0; r < rows; ++r)
      ops::quantize_row_nvfp4(values.data() + reverse(r) * cols, cols, cols, payload.data() + r * cols / 2,
                              scales.data() + r * cols / 16, rs.data() + r);
    require(on_device(lin.q, payload) && on_device(lin.s, scales) && on_device(lin.rs, rs), "NVFP4 loader planes");
  }
}

void vision_estimates() {
  flyx_tensor_view view{"vision", FLYX_DT_F32, 2, {3, 64}};
  flyx_weight weight{&view};
  flyx_block block{};
  block.kind = FLYX_BLOCK_VISION_MERGE;
  block.vision_merge.fc1 = 0;
  block.vision_merge.fc2 = block.vision_merge.fc1_b = block.vision_merge.fc2_b = -1;
  block.vision_merge.norm.w = block.vision_merge.norm.b = -1;
  flyx_model_desc desc{};
  desc.weights = &weight;
  desc.n_weights = 1;
  desc.blocks = &block;
  desc.n_blocks = 1;
  flyx_open_options opts{};
  opts.vision_device = FLYX_VISION_DEV_GPU;
  for (int cols : {64, 65}) {
    view.shape[1] = cols;
    view.nbytes = 3 * cols * sizeof(float);
    for (int quant : {FLYX_VISION_QUANT_Q8, FLYX_VISION_QUANT_NVFP4}) {
      opts.vision_quant = quant;
      flyx_load_estimate e{};
      require(estimate_load(&desc, &opts, 0, 0, &e) == 0, "estimate vision weights");
      const size_t row = quant == FLYX_VISION_QUANT_Q8 ? (cols == 64 ? 68 : 102) : (cols == 64 ? 40 : 76);
      require(e.weights_bytes == 3 * row, "F32 vision projection padded bytes");
    }
  }
  // A separate Q/K/V stack containing float and file blocks is quantized as a whole.
  view.shape[1] = 64;
  view.nbytes = 3 * 64 * sizeof(float);
  auto packed = view;
  packed.dtype = FLYX_DT_GGML_Q4_0;
  packed.nbytes = 3 * 2 * 18;
  flyx_weight qkv[3] = {{&packed}, {&view}, {&view}};
  block = {};
  block.kind = FLYX_BLOCK_VIT_ATTN;
  block.vit_attn.qkv = block.vit_attn.o = -1;
  block.vit_attn.q = 0;
  block.vit_attn.k = 1;
  block.vit_attn.v = 2;
  desc.weights = qkv;
  desc.n_weights = 3;
  opts.vision_quant = FLYX_VISION_QUANT_Q8;
  flyx_load_estimate e{};
  require(estimate_load(&desc, &opts, 0, 0, &e) == 0 && e.weights_bytes == 9 * 68,
          "mixed-format Q/K/V estimate uses the upload format of the stack");
}

// Three distinct floating projections: the target's MLP, DSpine's fc and a co-loaded DSpark layer's q.
// The K/V a position the estimate counts (target_kv_bytes_per_position, which places FLYX_KV_AUTO's switch): the
// target's full-attention caches, FP8 with their scales or binary16; not a sliding window's ring (Inkling-2's 40
// window visits: fixed state once the context passes the window), nor a drafter's cache.
void kv_estimates() {
  flyx_state st[4]{};
  st[0].kind = FLYX_STATE_KV, st[0].layers = 1, st[0].n_kv = 8, st[0].head_dim = 128;
  st[1] = st[0], st[1].window = 1024;
  st[2] = st[0], st[2].draft = 1;
  st[3].kind = FLYX_STATE_SHORTCONV, st[3].conv = 4, st[3].channels = 64;
  flyx_model_desc desc{};
  desc.n_states = 4;
  desc.states = st;
  flyx_open_options opts{};
  opts.kv_fp8 = 1;
  flyx_load_estimate e{};
  require(estimate_load(&desc, &opts, 0, 0, &e) == 0 && e.target_kv_bytes_per_position == 2 * 8 * (128 + 4) &&
              e.window_kv_bytes_per_position == 2 * 8 * (128 + 4),
          "FP8 K/V a position: the full-attention cache's codes and scales, the sliding window's apart, no drafter's");
  opts.kv_fp8 = 0;
  require(estimate_load(&desc, &opts, 0, 0, &e) == 0 && e.target_kv_bytes_per_position == 2 * 8 * 128 * 2 &&
              e.window_kv_bytes_per_position == 2 * 8 * 128 * 2,
          "binary16 K/V a position: the full-attention cache's, the sliding window's apart");
}

// The low-bit copy's layout core prices (plan::copy_words, copy_position_bytes) is the one sessions
// allocate (strata_words: K's and V's codes of each KV head, kq and vq; and a binary16 pair of each, kqs and vqs).
void copy_layout() {
  for (int hd : {32, 64, 128, 256})
    for (int bits : {2, 3, 4}) {
      const std::string at = "head dim " + std::to_string(hd) + ", " + std::to_string(bits) + " bits";
      require(flyx::plan::copy_words(hd, bits) == strata_words(hd, bits), ("copy words, " + at).c_str());
      flyx_state st[2]{};
      st[0].kind = st[1].kind = FLYX_STATE_KV;
      st[0].layers = st[1].layers = 1;
      st[0].n_kv = st[1].n_kv = 2;
      st[0].head_dim = st[1].head_dim = hd;
      flyx_model_desc desc{};
      desc.n_states = 2;
      desc.states = st;
      const uint64_t layer = 2 * (2 * uint64_t(strata_words(hd, bits)) * sizeof(uint32_t) + 2 * sizeof(__half2));
      require(flyx::plan::copy_position_bytes(desc, bits) == layer, ("a copy's bytes a position, " + at).c_str());
    }
}

void companion_estimates() {
  const flyx_tensor_view matrix{"matrix", FLYX_DT_BF16, 2, {3, 64}, nullptr, 3 * 128};
  const flyx_weight weights[] = {{}, {&matrix}, {&matrix}, {&matrix}};
  flyx_block blocks[4]{};
  blocks[0].kind = FLYX_BLOCK_MLP;
  blocks[0].mlp.gate = blocks[0].mlp.up = blocks[0].mlp.down = 1;
  blocks[1].kind = FLYX_BLOCK_DSPINE;
  auto& spine = blocks[1].dspine;
  spine.fc = 2;
  spine.hidden = 64;
  spine.rank = 16;
  spine.layers = 3;
  spine.head_dim = 32;
  blocks[2].kind = FLYX_BLOCK_DSPARK;
  blocks[3].kind = FLYX_BLOCK_DSPARK_LAYER;
  blocks[3].dspark_layer.q = 3;
  flyx_model_desc desc{};
  desc.blocks = blocks;
  desc.n_blocks = 4;
  desc.weights = weights;
  desc.n_weights = 4;
  flyx_open_options opts{};
  flyx_load_estimate est{};
  const size_t copies = 2 * spine.hidden * spine.rank + 4 * spine.layers * spine.head_dim;
  const size_t bf16 = 3 * 128, nvfp4 = 3 * 40;
  require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.draft_weights_bytes == nvfp4 + bf16 + copies &&
              est.weights_bytes == bf16 + est.draft_weights_bytes && est.draft_compact_savings == bf16 - nvfp4,
          "AUTO beside a float target: DSpine in NVFP4 and DSpark in BF16, including DSpine's fixed copies");
  opts.draft_weights = FLYX_DRAFT_WEIGHTS_NVFP4;
  require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.draft_weights_bytes == 2 * nvfp4 + copies &&
              est.draft_compact_savings == 0,
          "explicit NVFP4 applies to both companions");

  blocks[0] = {};
  blocks[0].kind = FLYX_BLOCK_EAGLE4;
  auto& eagle = blocks[0].eagle4;
  eagle.head = 1;
  eagle.cand_down = 2;
  eagle.cand_up = 3;
  desc.n_blocks = 1;
  for (auto mode : {FLYX_DRAFT_WEIGHTS_AUTO, FLYX_DRAFT_WEIGHTS_NVFP4}) {
    opts.draft_weights = mode;
    require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.draft_weights_bytes == 3 * bf16 &&
                est.draft_compact_savings == 0, "EAGLE-4 heads stay BF16 in both load estimates");
  }
}

void route_budget_and_ticket() {
  constexpr int experts = 32, layers = 4, h = 256;
  std::vector<uint16_t> data(experts * 2 * h * h);
  flyx_tensor_view gate{"gate", FLYX_DT_BF16, 3, {experts, 2 * h, h}, data.data(), data.size() * 2};
  flyx_tensor_view down{"down", FLYX_DT_BF16, 3, {experts, h, h}, data.data(), data.size()};
  flyx_tensor_view router{"router", FLYX_DT_BF16, 2, {experts, h}, data.data(), experts * h * 2};
  std::vector<flyx_weight> weights{{&router}};
  std::array<flyx_block, layers> blocks{};
  for (auto& blk : blocks) {
    blk.kind = FLYX_BLOCK_MOE;
    auto& b = blk.moe;
    b.hidden = b.inter = h;
    b.n_experts = experts;
    b.top_k = 4;
    b.router_bias = -1;
    b.gate_up = int(weights.size());
    weights.push_back({&gate});
    b.down = int(weights.size());
    weights.push_back({&down});
  }
  flyx_model_desc desc{};
  desc.blocks = blocks.data();
  desc.n_blocks = layers;
  desc.weights = weights.data();
  desc.n_weights = int(weights.size());
  BackendOptions options;
  options.expert_direct = false;
  for (int cap : {0, experts / 2, experts - 1, experts}) {
    options.gpu_experts = cap;
    const auto plan = plan_offload(desc, options);
    int slots = 0, full = 0;
    for (const auto& blk : blocks) {
      const int hot = plan.hot[blk.moe.gate_up];
      require(hot == plan.hot[blk.moe.down], "both projections must share residency");
      slots += hot;
      full += hot == experts;
    }
    require(slots == layers * cap && (cap != experts - 1 || full == layers - 1),
            "concentrating rare misses conserves the requested expert count");
  }

  options.expert_direct = true;
  options.gpu_experts = experts - 2;
  const auto concentrated = plan_offload(desc, options);
  if (concentrated.direct)
    require(concentrated.prefill_slots[0] && concentrated.prefill_slots[1],
            "stage the concentrated layer when its expected host routes reach one per row");
  // Mapped experts: the misses spread evenly over as many layers as can each still stage their host experts for a
  // prompt pass (experts / top_k = 8 cold a layer here), never fewer than that in a layer that has any (the old rule
  // put 16 in one layer at 28 of 32, and 128 - 7 * 8 = 72 of Inkling-2's 128 at 120).
  for (int cap : {experts - 2, experts - 4, experts - 6, experts - 7}) {
    options.gpu_experts = cap;
    const auto plan = plan_offload(desc, options);
    if (!plan.direct) continue;
    const int total = layers * (experts - cap), stage = experts / 4;
    int sum = 0, used = 0, least = experts, most = 0;
    for (const auto& blk : blocks) {
      const int cold = experts - plan.hot[blk.moe.gate_up];
      require(plan.hot[blk.moe.down] == plan.hot[blk.moe.gate_up], "both projections share a mapped layer's split");
      sum += cold;
      if (!cold) continue;
      ++used;
      least = std::min(least, cold);
      most = std::max(most, cold);
    }
    require(sum == total, "spreading mapped misses conserves the requested expert count");
    require(used == std::max(1, total / stage) && least >= stage && most - least <= 1,
            "mapped misses spread evenly over as many layers as stage their host experts");
    require(plan.prefill_slots[0] && plan.prefill_slots[1], "every layer with mapped misses stages them for prompts");
    // The groups a residency change splits by (set_resident): every mapped layer in one, the same split again.
    size_t grouped = 0;
    for (const auto& g : plan.groups) {
      const auto split = mapped_cold_split(g.experts, g.routed, g.layers.size(), cap);
      for (size_t i = 0; i < g.layers.size(); ++i)
        require(plan.hot[g.layers[i].first] == g.experts - split[i] && plan.hot[g.layers[i].second] == g.experts - split[i],
                "a residency change's split is the load's");
      grouped += g.layers.size();
    }
    require(grouped == blocks.size(), "every mapped layer in a group a residency change splits");
  }

  // Windows lends a process a pinned (non-local) budget that does not follow the RAM free; pinned_host_mb stands in
  // for it here.  Mapped experts whose host pages do not fit it take the CPU path, its cold experts in pageable
  // memory and only its staging pinned, rather than fail the open; a budget that holds them keeps the mapped path.
  options.gpu_experts = experts / 2;
  options.pinned_host_mb = -1;
  const auto mapped = plan_offload(desc, options);
  options.expert_direct = false;
  const auto cpu = plan_offload(desc, options);
  options.expert_direct = true;
  if (mapped.direct && cpu.pinned_bytes < mapped.pinned_bytes) {
    options.pinned_host_mb = int((cpu.pinned_bytes + mapped.pinned_bytes) / 2 >> 20);
    const auto tight = plan_offload(desc, options);
    require(!tight.direct && tight.pinned_bytes <= (uint64_t(options.pinned_host_mb) << 20),
            "mapped experts past the pinned budget take the CPU path within it");
    require(tight.cpu_why.find("pinned host memory budget") != std::string::npos,
            ("the CPU path past the pinned budget says so: " + tight.cpu_why).c_str());
    options.pinned_host_mb = int((mapped.pinned_bytes >> 20) + 1);
    require(plan_offload(desc, options).direct, "a pinned budget that holds the host pages keeps the mapped path");
    options.pinned_host_mb = -1;
  }
  // No expert resident stays mapped: every page in host memory, read by the GPU's kernels (every split the same
  // tokens).  The CPU path, whose arithmetic makes the tokens depend on the split, is expert_direct=0's, or where the
  // driver maps no pages (VMM off for the process), and the plan says why.
  options.gpu_experts = 0;
  if (expert_pages_supported()) {
    const auto none = plan_offload(desc, options);
    require(none.direct && !none.cold.pairs && none.cpu_why.empty() && !none.resident_expert_bytes,
            "no expert resident stays on mapped pages");
    vmm_fallback_for_test(true);
    const auto no_vmm = plan_offload(desc, options);
    vmm_fallback_for_test(false);
    require(!no_vmm.direct && no_vmm.cold.pairs && no_vmm.cpu_why.find("virtual memory management is off") !=
                                                      std::string::npos,
            ("where VMM is off the CPU path takes them, saying why: " + no_vmm.cpu_why).c_str());
    require(expert_pages_supported(), "VMM back for the rest of the tests");
  }
  options.expert_direct = false;
  const auto asked = plan_offload(desc, options);
  require(!asked.direct && asked.cold.pairs && asked.cpu_why == "expert_direct=0 asks for it",
          ("expert_direct=0 takes the CPU path: " + asked.cpu_why).c_str());
  options.expert_direct = true;
  options.gpu_experts = experts / 2;
  require(pinned_left(16ull << 30, 0) == (16ull << 30) - (1ull << 30), "pinned budget: a sixteenth reserved");
  require(pinned_left(4ull << 30, 1ull << 30) == (3ull << 30) - (512ull << 20), "pinned budget: at least 512 MiB");
  require(pinned_left(4ull << 30, 4ull << 30) == 0 && pinned_left(1ull << 30, UINT64_MAX) == 0,
          "pinned budget: none past the usage, no wrap");

  CudaStream stream;
  CudaEvent fallback;
  stream.create();
  fallback.create();
  flyx_bmodel model(options);
  uint32_t* published = nullptr;
  auto* ticket = model.host_pinned<uint32_t>(1, &published);
  *ticket = 7;
  // A stale generation that never arrives must take a checked event wait and return.
  HostHandoff missing(stream, fallback, nullptr, nullptr, 0, nullptr, nullptr, 0, true, ticket, 8);
  missing.wait();
  constexpr int count = 257;
  std::vector<int> routes(count);
  for (int k = 0; k < count; ++k) routes[k] = k % 3;
  int* host_ids = nullptr;
  auto* host = model.host_pinned<int>(count, &host_ids);
  auto* ids = model.alloc<int>(count);
  CK(cudaMemcpy(ids, routes.data(), count * sizeof(int), cudaMemcpyHostToDevice));
  moe_place_ids(ids, count, 3, nullptr, nullptr, nullptr, stream,
                {nullptr, 3, host_ids, nullptr, nullptr, 0, published, 0});
  HostHandoff packet(stream, fallback, nullptr, nullptr, 0, nullptr, nullptr, 0, true, ticket, 0);
  packet.wait();
  require(*ticket == 0 && std::equal(routes.begin(), routes.end(), host),
          "wrapped route ticket publishes every resident slot including a second CTA-sized group");
}

void expert_estimates() {
  constexpr int e = 2, k = 256;
  struct Case { int dtype, file_row, device_row; bool packed, scale; };
  for (const auto& c : {
           Case{FLYX_DT_GGML_Q4_K, 144, 148, true, false}, Case{FLYX_DT_GGML_Q4_K, 144, 148, true, true},
           Case{FLYX_DT_GGML_Q4_K, 144, 512, false, true}, Case{FLYX_DT_GGML_Q8_0, 272, 272, true, false},
           Case{FLYX_DT_GGML_NVFP4, 144, 144, true, false}, Case{FLYX_DT_GGML_NVFP4, 144, 144, false, true},
           Case{FLYX_DT_F32, 1024, 512, true, true}, Case{FLYX_DT_BF16, 512, 512, true, false}}) {
    std::vector<uint8_t> data(e * 2 * k * c.file_row);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i % 31);
    float scales[e] = {1.f, 2.f};
    flyx_tensor_view gu{"gate_up", c.dtype, 3, {e, 2 * k, k}, data.data(), data.size()};
    flyx_tensor_view down{"down", c.dtype, 3, {e, k, k}, data.data(), data.size() / 2};
    flyx_tensor_view router{"router", FLYX_DT_BF16, 2, {e, k}, data.data(), e * k * 2};
    flyx_tensor_view s{"scales", FLYX_DT_F32, 1, {e}, scales, sizeof(scales)};
    flyx_weight weights[] = {
        {&gu, nullptr, c.scale ? &s : nullptr}, {&down, nullptr, c.scale ? &s : nullptr}, {&router}};
    if (c.dtype == FLYX_DT_GGML_Q8_0) weights[0].activations = weights[1].activations = FLYX_ACT_Q8;
    flyx_block b{};
    b.kind = FLYX_BLOCK_MOE;
    b.moe.hidden = b.moe.inter = k;
    b.moe.n_experts = e;
    b.moe.top_k = 2;
    b.moe.router = 2;
    b.moe.router_bias = -1;
    b.moe.down = 1;
    flyx_model_desc d{};
    d.weights = weights;
    d.n_weights = 3;
    d.blocks = &b;
    d.n_blocks = 1;
    flyx_open_options opts{};
    opts.options = c.packed ? "blocks=packed,expert_path_cache=0" : "blocks=bf16,expert_path_cache=0";
    opts.gpu_experts_plus_one = flyx_encode_cap(0);
    auto rejected = [&](auto& field, auto bad) {
      auto original = field;
      field = bad;
      flyx_load_estimate invalid{};
      require(estimate_load(&d, &opts, 0, 0, &invalid) != 0, "malformed all-cold descriptor must fail estimation");
      field = original;
    };
    rejected(b.moe.top_k, e + 1);
    rejected(b.moe.down, -1);
    rejected(gu.shape[1], int64_t(k));
    rejected(down.shape[2], int64_t(k - 1));
    rejected(router.shape[0], int64_t(e + 1));
    rejected(gu.dtype, -123);
    rejected(gu.nbytes, gu.nbytes - 1);
    rejected(gu.data, nullptr);
    if (c.scale) rejected(s.ndim, 5);
    for (int hot : {e, 1, 0}) {
      opts.gpu_experts_plus_one = flyx_encode_cap(hot);
      flyx_load_estimate est{};
      require(estimate_load(&d, &opts, 0, 0, &est) == 0, "estimate complete expert pair");
      BackendOptions options;
      options.packed_blocks = c.packed;
      options.gpu_experts = hot;
      options.expert_path_cache = "0";
      resolve_nvfp4_decode(d, &options);
      resolve_expert_path(d, &options);  // as the load does (expert_path=auto: NVFP4 experts on this machine's path)
      flyx_bmodel m(options);
      auto plan = plan_offload(d, m.opt);
      WeightLoader loader(&m, d);
      MoeBlock f{};
      f.hidden = f.inter = k;
      f.n_experts = e;
      f.top_k = 2;
      f.gate_up = loader.expert_mat(0, plan.hot[0], plan.direct, f.cold_gu, !plan.cold.bounce);
      f.down = loader.expert_mat(1, plan.hot[1], plan.direct, f.cold_down, !plan.cold.bounce);
      std::shared_ptr<ColdMatrix> shared;
      loader.expert_mat(0, plan.hot[0], plan.direct, shared, !plan.cold.bounce);
      require(shared == f.cold_gu, "same weight has a single archive");
      loader.lin(2);
      loader.finish();
      m.blocks.emplace_back(f);
      if (plan.cold.pairs) {
        m.offload = std::make_unique<OffloadRuntime>();
        m.offload->init_experts(&m, plan);
      }
      require(m.bytes == est.weights_bytes && m.pinned_bytes == est.offload_pinned_bytes &&
                  m.host_bytes - m.pinned_bytes == est.offload_pageable_bytes,
              "resident planes, adaptive placement and split host scratch match estimate");
      if (hot == 1) {
        if (shared->q8) {
          std::vector<float> row(k, -1.f);
          row[0] = INFINITY;
          row[32] = -INFINITY;
          row[64] = std::nanf("");
          shared->prepare(row.data(), false);
          require(std::all_of(row.begin(), row.begin() + 65, [](float x) { return x == 0.f; }) &&
                      std::isfinite(row[65]) && row[65] < 0.f,
                  "prepared nonfinite Q8 groups and elements");
        }
        for (const auto& matrix : {f.cold_gu, f.cold_down}) {
          const auto raw = matrix->data;
          const std::vector<uint8_t> packed(matrix->archive_data(), matrix->archive_data() + matrix->archive_bytes());
          const auto gains = matrix->scales;
          const auto& bank = matrix->bank;
          auto resident = [&] {
            std::vector<uint8_t> image(bank.bytes(1));
            auto copy = [&](const void* plane, size_t bytes, size_t offset) {
              if (bytes) CK(cudaMemcpy(image.data() + offset, plane, bytes, cudaMemcpyDeviceToHost));
            };
            copy(matrix->resident.payload, bank.payload, 0);
            copy(matrix->resident.scale, bank.scale, bank.scale_offset(1));
            copy(matrix->resident.gains, bank.gains, bank.gain_offset(1));
            return image;
          };
          const auto gpu = resident();
          matrix->exchange(0, 1, e, nullptr);
          matrix->exchange(0, 1, e, nullptr);
          const std::vector<uint8_t> after_packed(matrix->archive_data(),
                                                  matrix->archive_data() + matrix->archive_bytes());
          require(raw == matrix->data && packed == after_packed && gains == matrix->scales && gpu == resident(),
                  "exchanging the same expert twice restores the CPU rows, archive and device planes");
        }
        auto& ws = *m.offload->experts();
        auto& place = ws.placements.at(shared.get());
        const uint32_t hits[e] = {0, 256};
        // Routes counted before any request (the load's calibration passes) move no expert: they are dropped.
        CK(cudaMemcpy(place.counts, hits, sizeof(hits), cudaMemcpyHostToDevice));
        ws.pending_counts = true;
        m.offload->maintain(&m);
        {
          uint32_t dropped[e];
          CK(cudaMemcpy(dropped, place.counts, sizeof(dropped), cudaMemcpyDeviceToHost));
          require(place.order.slot[1] == 1 && !ws.pending_counts && !dropped[1],
                  "routes counted before any request move no expert");
        }
        m.offload->request_boundary(true, nullptr);  // a user's request: its passes' routes move experts
        m.offload->on_session_open(&m);
        m.offload->on_session_open(&m);
        CK(cudaMemcpy(place.counts, hits, sizeof(hits), cudaMemcpyHostToDevice));
        ws.pending_counts = true;
        m.offload->maintain(&m);
        m.offload->on_session_close(&m);
        m.offload->maintain(&m);
        require(place.order.slot[1] == 1 && ws.pending_counts, "active session defers promotion");
        m.offload->on_session_close(&m);
        m.offload->on_session_open(&m);
        int slots[e];
        uint32_t counts[e];
        CudaStream consumer;
        consumer.create();
        CK(cudaStreamWaitEvent(consumer, ws.ready, 0));
        CK(cudaMemcpyAsync(slots, place.slots, sizeof(slots), cudaMemcpyDeviceToHost, consumer));
        CK(cudaMemcpyAsync(counts, place.counts, sizeof(counts), cudaMemcpyDeviceToHost, consumer));
        CK(cudaStreamSynchronize(consumer));
        require(slots[1] == 0 && !counts[0] && !counts[1] && !ws.pending_counts,
                "independent stream observes published slots and cleared histogram");
        m.offload->on_session_close(&m);
      }
    }
  }
}

void cold_archive_bounce() {
  constexpr int layers = 3, e = 2, k = 256;
  std::vector<uint8_t> data(e * 2 * k * 272);
  std::vector<flyx_tensor_view> views;
  views.reserve(layers * 3);
  for (int l = 0; l < layers; ++l) {
    views.push_back({"gate_up", FLYX_DT_GGML_Q8_0, 3, {e, 2 * k, k}, data.data(), data.size()});
    views.push_back({"down", FLYX_DT_GGML_Q8_0, 3, {e, k, k}, data.data(), data.size() / 2});
    views.push_back({"router", FLYX_DT_BF16, 2, {e, k}, data.data(), e * k * 2});
  }
  std::vector<flyx_weight> weights;
  weights.reserve(views.size());
  for (int l = 0; l < layers; ++l) {
    flyx_weight gu{&views[3 * l]};
    flyx_weight dn{&views[3 * l + 1]};
    gu.activations = dn.activations = FLYX_ACT_Q8;
    weights.push_back(gu);
    weights.push_back(dn);
    weights.push_back({&views[3 * l + 2]});
  }
  std::vector<flyx_block> blocks(layers);
  for (int l = 0; l < layers; ++l) {
    auto& b = blocks[l];
    b.kind = FLYX_BLOCK_MOE;
    b.moe.hidden = b.moe.inter = k;
    b.moe.n_experts = e;
    b.moe.top_k = 2;
    b.moe.gate_up = 3 * l;
    b.moe.down = 3 * l + 1;
    b.moe.router = 3 * l + 2;
    b.moe.router_bias = -1;
  }
  flyx_model_desc d{};
  d.weights = weights.data();
  d.n_weights = int(weights.size());
  d.blocks = blocks.data();
  d.n_blocks = int(blocks.size());
  for (bool bounce : {false, true}) {
    BackendOptions options;
    options.packed_blocks = true;
    options.gpu_experts = 0;
    options.expert_direct = false;
    options.expert_path_cache = "0";
    flyx_bmodel m(options);
    auto plan = plan_offload(d, m.opt);
    require(!plan.cold.bounce && plan.cold.archive_bytes > 2 * plan.cold.bank_bytes,
            "multi-layer cold archive starts pinned and exceeds two staging banks");
    if (bounce) {
      plan.fit_pinned(plan.pinned_bytes - 1);
      require(plan.cold.bounce, "tight pinned budget falls back to pageable cold archive with bounce buffers");
    }
    WeightLoader loader(&m, d);
    size_t router_bytes = 0;
    for (int l = 0; l < layers; ++l) {
      MoeBlock f{};
      f.hidden = f.inter = k;
      f.n_experts = e;
      f.top_k = 2;
      f.gate_up = loader.expert_mat(3 * l, plan.hot[3 * l], plan.direct, f.cold_gu, !plan.cold.bounce);
      f.down = loader.expert_mat(3 * l + 1, plan.hot[3 * l + 1], plan.direct, f.cold_down, !plan.cold.bounce);
      require(bool(f.cold_gu->archive_pinned) == !bounce && f.cold_gu->archive.empty() == !bounce,
              "cold archive placement follows bounce flag");
      const size_t before = m.bytes;
      loader.lin(3 * l + 2);
      router_bytes += m.bytes - before;
      m.blocks.emplace_back(f);
    }
    loader.finish();
    m.offload = std::make_unique<OffloadRuntime>();
    m.offload->init_experts(&m, plan);
    require(m.bytes == plan.resident_expert_bytes + plan.workspace_bytes + router_bytes &&
                m.pinned_bytes == plan.pinned_bytes && m.host_bytes - m.pinned_bytes == plan.pageable_bytes,
            "cold archive pinned and bounce allocation parity");
  }
}

// A PLE table beside cold experts: on the host it takes the room the experts' host storage leaves, and it counts in
// the host storage the estimate reports (the caller's host check sees both).
void ple_beside_offload() {
  constexpr int e = 2, k = 256, rows = 64, row_bytes = 34;
  std::vector<uint8_t> data(e * 2 * k * 272), table(rows * row_bytes);
  flyx_tensor_view gu{"gate_up", FLYX_DT_GGML_Q8_0, 3, {e, 2 * k, k}, data.data(), data.size()};
  flyx_tensor_view down{"down", FLYX_DT_GGML_Q8_0, 3, {e, k, k}, data.data(), data.size() / 2};
  flyx_tensor_view router{"router", FLYX_DT_BF16, 2, {e, k}, data.data(), e * k * 2};
  flyx_tensor_view ple{"ple", FLYX_DT_GGML_Q8_0, 2, {rows, row_bytes}, table.data(), table.size()};
  ple.read_at = [](const void*, uint64_t, void*, size_t) { return 0; };
  flyx_weight weights[] = {{&gu}, {&down}, {&router}, {&ple}};
  weights[0].activations = weights[1].activations = FLYX_ACT_Q8;
  flyx_block blocks[2]{};
  blocks[0].kind = FLYX_BLOCK_PLE;
  blocks[0].ple.hidden = k;
  blocks[0].ple.ngram = 2;
  blocks[0].ple.heads_per_order = 1;
  blocks[0].ple.table = 3;
  auto& b = blocks[1];
  b.kind = FLYX_BLOCK_MOE;
  b.moe.hidden = b.moe.inter = k;
  b.moe.n_experts = e;
  b.moe.top_k = 2;
  b.moe.router = 2;
  b.moe.router_bias = -1;
  b.moe.down = 1;
  flyx_model_desc d{};
  d.weights = weights;
  d.n_weights = 4;
  d.blocks = blocks;
  d.n_blocks = 2;
  flyx_open_options opts{};
  opts.options = "blocks=packed";
  opts.gpu_experts_plus_one = flyx_encode_cap(0);
  flyx_load_estimate cold{};
  opts.ple_placement = FLYX_PLE_DISK;
  require(estimate_load(&d, &opts, 0, 0, &cold) == 0 && cold.ple_placement == FLYX_PLE_DISK,
          "estimate cold experts beside a PLE table on disk");
  const uint64_t offloaded = cold.offload_pinned_bytes + cold.offload_pageable_bytes;
  require(offloaded > 0, "cold experts take host storage");
  opts.ple_placement = FLYX_PLE_AUTO;
  for (const auto& [room, placement] : {std::pair{offloaded + table.size(), int(FLYX_PLE_HOST)},
                                        std::pair{offloaded + table.size() - 1, int(FLYX_PLE_DISK)},
                                        std::pair{uint64_t(table.size()), int(FLYX_PLE_DISK)}}) {
    opts.ple_host_room = room;
    flyx_load_estimate est{};
    require(estimate_load(&d, &opts, 0, 0, &est) == 0 && est.ple_placement == placement,
            "a PLE table on the host takes the room the cold experts leave");
    require(est.offload_pinned_bytes == cold.offload_pinned_bytes &&
                est.offload_pageable_bytes == cold.offload_pageable_bytes +
                                                  (placement == FLYX_PLE_HOST ? table.size() : 0),
            "a PLE table on the host counts in the host storage the load needs");
  }
  opts.ple_host_room = table.size();
  opts.ple_hot_bytes = 1000;
  flyx_load_estimate hybrid{};
  require(estimate_load(&d, &opts, 0, 0, &hybrid) == 0 && hybrid.ple_placement == FLYX_PLE_HYBRID &&
              hybrid.offload_pageable_bytes == cold.offload_pageable_bytes + 1000,
          "a hybrid PLE table counts its row cache in the host storage");
}

void staging_rollover() {
  constexpr int passes = 5, width = (1 << 20) + 17;
  for (bool bounce : {false, true}) {
    flyx_bmodel m;
    RowPool pool(3);
    StagingRing<2> ring;
    ring.allocate(&m, {width, width}, bounce, &pool);
    std::array<CudaStream, 2> readers;
    for (auto& stream : readers) stream.create();
    auto* output = m.alloc<uint8_t>(passes * width);
    std::vector<uint8_t> expected(passes * width);
    std::iota(expected.begin(), expected.end(), uint8_t(0));
    const uint8_t* source = expected.data();
    if (!bounce) {
      auto* pinned = m.host_pinned<uint8_t>(expected.size());
      std::copy(expected.begin(), expected.end(), pinned);
      source = pinned;
    }
    for (int pass = 0; pass < passes; ++pass) {
      auto& stream = readers[(pass / 2) % 2];
      const size_t offset = size_t(pass) * width;
      StagingRing<2>::Lease lease(ring, pass % 2, source + offset, width, stream);
      lease.wait();
      CK(cudaMemcpyAsync(output + offset, lease.device(), width, cudaMemcpyDeviceToDevice, stream));
      lease.release();
    }
    for (auto& stream : readers) CK(cudaStreamSynchronize(stream));
    std::vector<uint8_t> actual(expected.size());
    CK(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost));
    require(actual == expected, "two staging slots preserve five images across independent sequence streams");

    CK(cudaMemset(output, 0, expected.size()));
    {
      StagingRing<2>::Pipeline pipe(ring, readers[0]);
      uint8_t* cur = pipe.enqueue(0, source, width);
      for (int pass = 0; pass < passes; ++pass) {
        uint8_t* next = pass + 1 < passes
                            ? pipe.enqueue((pass + 1) % 2, source + size_t(pass + 1) * width, width)
                            : nullptr;
        pipe.wait(pass % 2);
        CK(cudaMemcpyAsync(output + size_t(pass) * width, cur, width, cudaMemcpyDeviceToDevice, readers[0]));
        pipe.release(pass % 2);
        cur = next;
      }
    }
    CK(cudaStreamSynchronize(readers[0]));
    CK(cudaMemcpy(actual.data(), output, actual.size(), cudaMemcpyDeviceToHost));
    require(actual == expected, "pipelined staging ring preserves overlapping uploads");
  }
}

void layer_estimates() {
  constexpr int h = 64;
  std::vector<uint16_t> values(h * h, 0x3f80);
  const flyx_tensor_view view{"dense", FLYX_DT_BF16, 2, {h, h}, values.data(), values.size() * 2};
  std::vector<uint8_t> quant(h * (h / 32) * 34);
  flyx_tensor_view q8{"packed", FLYX_DT_GGML_Q8_0, 2, {h, h}, quant.data(), quant.size()};
  std::vector<flyx_weight> weights(14, flyx_weight{&view});
  weights[0].t = &q8;   // mixed linear stack, mostly BF16: all of it in BF16
  weights[7].t = weights[8].t = &q8;  // mostly packed: q|k as stored, v quantized into a Q8_0 run (lin_stack, #96)
  weights[10].t = &q8;  // homogeneous single projection retains its packed planes
  std::vector<flyx_block> blocks(4);
  for (int i = 0; i < 2; ++i) {
    const int w = 7 * i;
    auto& a = blocks[2 * i];
    a.kind = FLYX_BLOCK_ATTN;
    a.attn.q = w;
    a.attn.k = w + 1;
    a.attn.v = w + 2;
    a.attn.o = w + 3;
    a.attn.hidden = a.attn.head_dim = h;
    a.attn.n_heads = a.attn.n_kv = 1;
    auto& f = blocks[2 * i + 1];
    f.kind = FLYX_BLOCK_MLP;
    f.mlp.gate = w + 4;
    f.mlp.up = w + 5;
    f.mlp.down = w + 6;
    f.mlp.hidden = f.mlp.inter = h;
  }
  flyx_model_desc d{};
  d.blocks = blocks.data();
  d.n_blocks = int(blocks.size());
  d.weights = weights.data();
  d.n_weights = int(weights.size());
  for (bool bounce : {false, true}) {
    BackendOptions options;
    options.gpu_layers = 0;
    flyx_bmodel m(options);
    auto plan = plan_offload(d, m.opt);
    plan.fit_pinned(bounce ? plan.stream.ring_bytes : UINT64_MAX);
    require(plan.bounce_layers == bounce && plan.stream.ring_bytes > 0, "dense archive pinned budget fallback");
    m.offload = std::make_unique<OffloadRuntime>();
    auto& ring = m.offload->init_layers(blocks.size(), bounce);
    m.blocks.reserve(blocks.size());
    WeightLoader loader(&m, d);
    for (size_t i = 0; i < blocks.size(); ++i) {
      if (i % 2 == 0) {
        AttnBlock a;
        a.hidden = a.hd = h;
        a.nh = a.nkv = 1;
        const auto& b = blocks[i].attn;
        a.w_in = loader.lin_stack({b.q, b.k, b.v});
        a.w_out = loader.lin(b.o);
        m.blocks.emplace_back(a);
      } else {
        MlpBlock f;
        f.hidden = f.inter = h;
        const auto& b = blocks[i].mlp;
        f.w_gu = loader.lin_stack({b.gate, b.up});
        f.w_down = loader.lin(b.down);
        m.blocks.emplace_back(f);
      }
      loader.finish_stream_block();
      ring.archive(&m, int(i));
    }
    ring.allocate(&m);
    require(m.bytes == plan.workspace_bytes && m.pinned_bytes == plan.pinned_bytes &&
                m.host_bytes - m.pinned_bytes == plan.pageable_bytes,
            "dense device and host allocation parity");
  }
  flyx_block dv{};
  dv.kind = FLYX_BLOCK_DV_LAYER;
  dv.dv_layer.attn = 2;
  dv.dv_layer.mlp = 3;
  blocks.push_back(dv);
  d.blocks = blocks.data();
  ++d.n_blocks;
  BackendOptions options;
  options.gpu_layers = 0;
  auto plan = plan_offload(d, options);
  require(plan.stream.blocks == std::vector<char>({1, 1, 0, 0, 0}), "DV context projections stay resident");
}

void packed_drafter(bool compact) {
  constexpr int cols = 64;
  std::vector<uint8_t> data(68);  // two zero Q8_0 blocks
  flyx_tensor_view view{"matrix", FLYX_DT_GGML_Q8_0, 2, {1, cols}, data.data(), data.size()};
  flyx_weight weight{&view};
  flyx_model_desc desc{};
  desc.n_weights = 1;
  desc.weights = &weight;
  BackendOptions options;
  options.draft_weights = compact ? interfaces::DraftWeightsMode::kNvfp4 : interfaces::DraftWeightsMode::kAuto;
  flyx_bmodel m(options);
  WeightLoader loader(&m, desc);
  const Lin lin = loader.lin_quant(0, DraftQuant::kNvfp4);  // DFlash2 beside an NVFP4 target
  loader.finish();
  require(compact ? lin.q && m.bytes == 40 : lin.packed() && m.bytes == 68, "packed drafter policy and bytes");
  // What is reported is what the drafter holds: a Q8_0 file kept packed under auto is q8, not the nvfp4 asked.
  require(std::string(held_precision({&lin})) == (compact ? "nvfp4" : "q8"), "a drafter's precision as it is held");
}

void held_labels() {
  Lin dense, fp4, q8, q4k, unbound;
  dense.w = reinterpret_cast<bf16*>(uintptr_t(16));  // only the pointers' presence is read
  fp4.q = reinterpret_cast<uint8_t*>(uintptr_t(16));
  q8.blk = {BlockMat{nullptr, nullptr, FLYX_DT_GGML_Q8_0, 1, true}};
  q4k.blk = {BlockMat{nullptr, nullptr, FLYX_DT_GGML_Q4_K, 1, true}};
  require(std::string(held_precision({})).empty() && std::string(held_precision({&unbound})).empty(),
          "no drafter linear");
  require(std::string(held_precision({&dense, &dense, &fp4})) == "exact", "mostly the file's bf16");
  require(std::string(held_precision({&q4k, &q4k})) == "exact", "GGML blocks of another type kept as they are");
  require(std::string(held_precision({&q8, &q8, &fp4})) == "q8", "mostly Q8_0 blocks");
  require(std::string(held_precision({&fp4, &q8})) == "nvfp4", "NVFP4 planes on a tie");
}
// The environment apply_env_aliases reads in env_aliases: these names and values, every other name unset.
std::vector<std::pair<const char*, const char*>> g_env;
const char* fake_env(const char* name) {
  for (const auto& [key, value] : g_env)
    if (std::strcmp(key, name) == 0) return value;
  return nullptr;
}

const char* const kAliasNames[] = {"FLYX_SC_CLUSTER", "FLYX_MOE_VEC", "FLYX_WARM", "FLYX_EXPERT_PREFETCH", "FLYX_GUESS",
                                   "FLYX_GUESS_K", "FLYX_SIDE_LOOP_MSG", "FLYX_SIDE_COMPANION", "FLYX_SIDE_KV"};

// The options a load gets from the legacy environment spellings and its options text (resolve_options).
BackendOptions resolved(const char* text, std::vector<std::pair<const char*, const char*>> env) {
  g_env = std::move(env);
  BackendOptions o;
  std::string err;
  const bool ok = resolve_options(text, &o, &err, fake_env);
  require(ok, err.c_str());
  return o;
}

bool kernel_defaults(const KernelOptions& k) {
  const KernelOptions def;
  return k.sc_cluster == 8 && def.sc_cluster == 8 && !k.moe_vec && k.warm == 23 && def.warm == 23 &&
         k.expert_prefetch == 2 && def.expert_prefetch == 2 && k.guess == 5 && def.guess == 5 && k.guess_k == 4 &&
         def.guess_k == 4 && k.side_loop_msg && k.side_companion && k.side_kv;
}

// The nine options' environment spellings: unset, empty or not an integer leave the defaults (an empty value read as 0
// turned warming, the expert guesses and the side streams off before); an integer keeps its old meaning; the options
// given (FLYX_BACKEND_OPTIONS, --backend-opt) override them; and a load reads them again, not once for the process.
void env_aliases() {
  require(kernel_defaults(resolved(nullptr, {}).kernels), "no variables: the defaults");
  std::vector<std::pair<const char*, const char*>> empty, junk, spaced;
  for (const char* name : kAliasNames) {
    empty.push_back({name, ""});
    junk.push_back({name, "on"});
    spaced.push_back({name, " 3"});
  }
  require(kernel_defaults(resolved(nullptr, empty).kernels), "empty variables: the defaults");
  require(kernel_defaults(resolved(nullptr, junk).kernels), "variables that are no integer: the defaults");
  require(kernel_defaults(resolved(nullptr, spaced).kernels), "an integer with a space before it: the defaults");
  require(kernel_defaults(resolved(nullptr, {{"FLYX_WARM", "7x"}, {"FLYX_GUESS", "0x5"}}).kernels),
          "a number followed by more: the defaults");
  require(describe(resolved(nullptr, empty)) == "defaults", "empty variables describe as the defaults");

  const KernelOptions set = resolved(nullptr, {{"FLYX_SC_CLUSTER", "4"}, {"FLYX_MOE_VEC", "1"}, {"FLYX_WARM", "0"},
                                               {"FLYX_EXPERT_PREFETCH", "0"}, {"FLYX_GUESS", "0"},
                                               {"FLYX_GUESS_K", "0"}, {"FLYX_SIDE_LOOP_MSG", "0"},
                                               {"FLYX_SIDE_COMPANION", "0"}, {"FLYX_SIDE_KV", "0"}})
                                .kernels;
  require(set.sc_cluster == 4 && set.moe_vec && set.warm == 0 && set.expert_prefetch == 0 && set.guess == 0 &&
              set.guess_k == 0 && !set.side_loop_msg && !set.side_companion && !set.side_kv,
          "every variable read");
  // The integers' old meanings, in the options' values.
  const KernelOptions old = resolved(nullptr, {{"FLYX_SC_CLUSTER", "2"}, {"FLYX_MOE_VEC", "-3"}, {"FLYX_WARM", "-1"},
                                               {"FLYX_EXPERT_PREFETCH", "5"}, {"FLYX_GUESS", "21"},
                                               {"FLYX_GUESS_K", "-2"}, {"FLYX_SIDE_LOOP_MSG", "2"}})
                                .kernels;
  require(old.sc_cluster == 1 && old.moe_vec && old.warm == kWarmAll && old.expert_prefetch == 1 && old.guess == 5 &&
              old.guess_k == 0 && old.side_loop_msg,
          "integers keep their old meanings");
  require(resolved(nullptr, {{"FLYX_SC_CLUSTER", "8"}, {"FLYX_GUESS", "-4"}}).kernels.guess == 0, "a negative guess");

  // The options given override the variables, whichever way.
  const BackendOptions over =
      resolved("sc_cluster=8,moe_vec=0,warm=16,expert_prefetch=2,guess=9,guess_k=3,side_kv=1",
               {{"FLYX_SC_CLUSTER", "1"}, {"FLYX_MOE_VEC", "1"}, {"FLYX_WARM", "0"}, {"FLYX_EXPERT_PREFETCH", "0"},
                {"FLYX_GUESS", "0"}, {"FLYX_GUESS_K", "0"}, {"FLYX_SIDE_KV", "0"}});
  const KernelOptions& k = over.kernels;
  require(k.sc_cluster == 8 && !k.moe_vec && k.warm == 16 && k.expert_prefetch == 2 && k.guess == 9 &&
              k.guess_k == 3 && k.side_kv,
          "options override the variables");
  require(describe(over) == "warm=16,guess=9,guess_k=3", "the options describe what differs from the defaults");
  const KernelOptions given = resolved("sc_cluster=1,warm=0,side_companion=0", empty).kernels;
  require(given.sc_cluster == 1 && given.warm == 0 && !given.side_companion, "options beside empty variables");

  // expert_hybrid_share as docs/server.md has it: -1 (the online share, the default), -2 (the measured take),
  // -3 (time per committed token) or a percent from 0 to 100.
  for (const auto& [text, want] : {std::pair{"expert_hybrid_share=-1", -1}, std::pair{"expert_hybrid_share=-2", -2},
                                   std::pair{"expert_hybrid_share=-3", -3}, std::pair{"expert_hybrid_share=0", 0},
                                   std::pair{"expert_hybrid_share=100", 100}}) {
    BackendOptions o;
    o.expert_hybrid_share = 7;
    std::string err;
    require(parse_options(text, &o, &err) && o.expert_hybrid_share == want, text);
  }

  // moe_nvfp4_rounds names the NVFP4 rounds' kernels, moe_vec_rounds its older spelling (1 vec, 0 mma); auto, the
  // default, leaves them to the load (resolve_nvfp4_decode), the tensor cores until then.  A name given pins it, and the
  // description says so; auto again unpins it.
  require(KernelOptions{}.moe_nvfp4_rounds == kNvfp4RoundsMma && !BackendOptions{}.nvfp4_rounds_given &&
              !BackendOptions{}.moe_situ_given && !BackendOptions{}.expert_cpu_order_given,
          "NVFP4 decode options left to the load by default");
  for (const auto& [text, want, says] :
       {std::tuple{"moe_nvfp4_rounds=vec", kNvfp4RoundsVec, "moe_nvfp4_rounds=vec"},
        std::tuple{"moe_nvfp4_rounds=mma", kNvfp4RoundsMma, "moe_nvfp4_rounds=mma"},
        std::tuple{"moe_vec_rounds=1", kNvfp4RoundsVec, "moe_nvfp4_rounds=vec"},
        std::tuple{"moe_nvfp4_rounds=vec,moe_vec_rounds=0", kNvfp4RoundsMma, "moe_nvfp4_rounds=mma"},
        std::tuple{"moe_nvfp4_rounds=q8,moe_nvfp4_rounds=auto", kNvfp4RoundsMma, "defaults"},
        std::tuple{"moe_nvfp4_rounds=auto", kNvfp4RoundsMma, "defaults"}}) {
    const BackendOptions o = resolved(text, {});
    require(o.kernels.moe_nvfp4_rounds == want && o.nvfp4_rounds_given == (std::strcmp(says, "defaults") != 0) &&
                describe(o) == says,
            text);
  }
  for (const auto& [text, exact, gpu, says] :
       {std::tuple{"moe_situ=exact,expert_cpu_order=gpu", true, true, "expert_cpu_order=gpu,moe_situ=exact"},
        std::tuple{"moe_situ=fast,expert_cpu_order=ggml", false, false, "expert_cpu_order=ggml,moe_situ=fast"},
        std::tuple{"moe_situ=exact,moe_situ=auto,expert_cpu_order=gpu,expert_cpu_order=auto", false, false,
                   "defaults"}}) {
    const BackendOptions o = resolved(text, {});
    require((o.kernels.moe_situ == kSituExact) == exact && o.expert_cpu_gpu_order == gpu && describe(o) == says, text);
  }

  // The load's NVFP4 decode (resolve_nvfp4_decode): q8x on an NVFP4 expert file (GGUF NVFP4 experts, Q8_0 beside
  // them), the defaults before it on a file of other GGML experts (UD-Q2_K_XL's Q2_K gate|up beside NVFP4 down); a
  // given option keeps its value and the rest follow q8x where it still holds; moe_vec counts as the rounds given.
  {
    flyx_tensor_view views[4] = {};
    flyx_weight weights[4] = {};
    for (int i = 0; i < 4; ++i) weights[i].t = &views[i];
    flyx_block blocks[2];
    std::memset(blocks, 0, sizeof(blocks));
    for (int i = 0; i < 2; ++i) {
      blocks[i].kind = FLYX_BLOCK_MOE;
      blocks[i].moe.gate_up = 2 * i, blocks[i].moe.down = 2 * i + 1, blocks[i].moe.gate = blocks[i].moe.up = -1;
    }
    flyx_model_desc desc{};
    desc.n_weights = 4, desc.weights = weights, desc.n_blocks = 2, desc.blocks = blocks;
    auto layers = [&](int gu0, int dn0, int gu1, int dn1) {
      const int dt[4] = {gu0, dn0, gu1, dn1};
      for (int i = 0; i < 4; ++i)
        views[i].dtype = dt[i], views[i].nbytes = (i % 2 ? 1 : 2) * (dt[i] == FLYX_DT_GGML_NVFP4 ? 3600 : 68);
    };
    auto load = [&](const char* text) {
      BackendOptions o = resolved(text, {});
      std::string why;
      resolve_nvfp4_decode(desc, &o, &why);
      return std::tuple{o.kernels.moe_nvfp4_rounds, o.kernels.moe_situ == kSituExact, o.expert_cpu_gpu_order, why};
    };
    using Want = std::tuple<int, bool, bool>;
    auto is = [](const auto& got, Want want) {
      return std::get<0>(got) == std::get<0>(want) && std::get<1>(got) == std::get<1>(want) &&
             std::get<2>(got) == std::get<2>(want);
    };
    const Want q8x{kNvfp4RoundsQ8, true, true}, before{kNvfp4RoundsMma, false, false};
    layers(FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_NVFP4, FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q8_0);
    require(is(load(""), q8x) && std::get<3>(load("")).rfind("q8x", 0) == 0,
            "NVFP4 decode: an NVFP4 expert file (NVFP4 and Q8_0 experts) takes q8x by default");
    require(is(load("moe_nvfp4_rounds=mma"), before) && is(load("moe_vec=1"), {kNvfp4RoundsMma, false, false}) &&
                is(load("moe_situ=fast"), {kNvfp4RoundsQ8, false, false}) &&
                is(load("expert_cpu_order=ggml"), {kNvfp4RoundsQ8, true, false}) &&
                is(load("moe_nvfp4_rounds=vec"), {kNvfp4RoundsVec, false, false}),
            "NVFP4 decode: a given option keeps its value; the rest follow q8x only where it holds");
    for (const auto& [gu, dn, what] :
         {std::tuple{FLYX_DT_GGML_Q2_K, FLYX_DT_GGML_NVFP4, "Q2_K gate|up beside NVFP4 down"},
          std::tuple{FLYX_DT_GGML_Q8_0, FLYX_DT_GGML_Q8_0, "Q8_0 experts alone"},
          std::tuple{FLYX_DT_NVFP4, FLYX_DT_NVFP4, "flyx NVFP4 planes"}}) {
      layers(gu, dn, gu, dn);
      require(is(load(""), before) && std::get<3>(load("")).empty() &&
                  is(load("moe_nvfp4_rounds=q8"), {kNvfp4RoundsQ8, false, false}),
              (std::string("NVFP4 decode: the defaults before q8x, and no exact SiTU under given q8 rounds: ") + what)
                  .c_str());
    }
  }

  // The options' own values: strict.
  for (const char* bad : {"sc_cluster=2", "moe_vec=2", "warm=8", "warm=-1", "expert_prefetch=3", "guess=16",
                          "guess_k=-1", "side_kv=yes", "warm=", "expert_hybrid_share=101",
                          "expert_hybrid_share=-4", "expert_hybrid_share=", "moe_nvfp4_rounds=1",
                          "moe_nvfp4_rounds=", "moe_vec_rounds=vec"}) {
    BackendOptions o;
    std::string err;
    require(!parse_options(bad, &o, &err) && !err.empty(), bad);
  }
  // An ablation taken out keeps no key: the CPU path's scores pooled across layers (expert_global, 57.99% decode hits
  // against 74.85% for each layer's own, weight-offload.md).
  {
    BackendOptions o;
    std::string err;
    require(!parse_options("expert_global=1", &o, &err) && !err.empty(), "expert_global is no longer an option");
  }

  // The process environment (no lookup given: std::getenv), read again at each load.
  auto put = [](const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value);  // "" removes the variable
#else
    setenv(name, value, 1);  // "" keeps it, empty
#endif
  };
  for (const char* value : {"7", "", "19"}) {
    put("FLYX_WARM", value);
    BackendOptions o;
    std::string err;
    const bool ok = resolve_options("guess=3", &o, &err);
    require(ok, err.c_str());
    const int want = *value ? std::atoi(value) : 23;
    require(o.kernels.warm == want && o.kernels.guess == 3, "FLYX_WARM from the process at each load");
  }
  put("FLYX_WARM", "");
}

void cold_planes_drop_copy() {
  constexpr int layers = 3, e = 2, k = 256;
  struct Case {
    int dtype;
    size_t file_row;
    bool scale;
  };
  for (const auto& c : {Case{FLYX_DT_GGML_NVFP4, 144, true}, Case{FLYX_DT_GGML_Q8_0, 272, false}}) {
    std::vector<uint8_t> data(e * 2 * k * c.file_row);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i % 31);
    float scales[e] = {1.f, 2.f};
    flyx_tensor_view s{"scales", FLYX_DT_F32, 1, {e}, scales, sizeof(scales)};
    std::vector<flyx_tensor_view> views;
    views.reserve(layers * 3);
    for (int l = 0; l < layers; ++l) {
      views.push_back({"gate_up", c.dtype, 3, {e, 2 * k, k}, data.data(), data.size()});
      views.push_back({"down", c.dtype, 3, {e, k, k}, data.data(), data.size() / 2});
      views.push_back({"router", FLYX_DT_BF16, 2, {e, k}, data.data(), e * k * 2});
    }
    std::vector<flyx_weight> weights;
    weights.reserve(views.size());
    for (int l = 0; l < layers; ++l) {
      flyx_weight gu{&views[3 * l], nullptr, c.scale ? &s : nullptr};
      flyx_weight dn{&views[3 * l + 1], nullptr, c.scale ? &s : nullptr};
      if (c.dtype == FLYX_DT_GGML_Q8_0) gu.activations = dn.activations = FLYX_ACT_Q8;
      weights.push_back(gu);
      weights.push_back(dn);
      weights.push_back({&views[3 * l + 2]});
    }
    std::vector<flyx_block> blocks(layers);
    for (int l = 0; l < layers; ++l) {
      auto& b = blocks[l];
      b.kind = FLYX_BLOCK_MOE;
      b.moe.hidden = b.moe.inter = k;
      b.moe.n_experts = e;
      b.moe.top_k = 2;
      b.moe.gate_up = 3 * l;
      b.moe.down = 3 * l + 1;
      b.moe.router = 3 * l + 2;
      b.moe.router_bias = -1;
    }
    flyx_model_desc d{};
    d.weights = weights.data();
    d.n_weights = int(weights.size());
    d.blocks = blocks.data();
    d.n_blocks = int(blocks.size());

    auto run = [&](const char* opt_str, bool want_planes, bool want_pinned, bool force_bounce = false)
        -> flyx_load_estimate {
      flyx_open_options opts{};
      opts.options = opt_str;
      opts.gpu_experts_plus_one = flyx_encode_cap(1);
      flyx_load_estimate est{};
      require(estimate_load(&d, &opts, 0, 0, &est) == 0, "estimate_load for cold_planes_drop_copy");
      BackendOptions options;
      std::string err;
      require(resolve_options(opt_str, &options, &err), err.c_str());
      options.gpu_experts = 1;
      options.keep_expert_archive = options.expert_prefill_min != 0;
      resolve_nvfp4_decode(d, &options);
      resolve_expert_path(d, &options);
      flyx_bmodel m(options);
      auto plan = plan_offload(d, m.opt);
      require(!plan.direct, "CPU path must not be direct");
      if (force_bounce) {
        plan.fit_pinned(plan.pinned_bytes - 1);
        require(plan.cold.bounce, "tight pinned budget switches cold archive to bounce");
      }
      WeightLoader loader(&m, d);
      for (int l = 0; l < layers; ++l) {
        MoeBlock f{};
        f.hidden = f.inter = k;
        f.n_experts = e;
        f.top_k = 2;
        f.gate_up = loader.expert_mat(3 * l, plan.hot[3 * l], plan.direct, f.cold_gu, !plan.cold.bounce);
        f.down = loader.expert_mat(3 * l + 1, plan.hot[3 * l + 1], plan.direct, f.cold_down, !plan.cold.bounce);
        loader.lin(3 * l + 2);
        m.blocks.emplace_back(f);
      }
      loader.finish();
      if (plan.cold.pairs) {
        m.offload = std::make_unique<OffloadRuntime>();
        m.offload->init_experts(&m, plan);
      }
      if (!force_bounce) {
        require(m.bytes == est.weights_bytes && m.pinned_bytes == est.offload_pinned_bytes &&
                    m.host_bytes - m.pinned_bytes == est.offload_pageable_bytes,
                "plane-reading CPU path host/pinned estimates match loaded bytes");
      } else {
        require(m.pinned_bytes == plan.pinned_bytes && m.host_bytes - m.pinned_bytes == plan.pageable_bytes,
                "plane-reading CPU path bounce host/pinned bytes match plan");
      }
      const auto& f0 = std::get<MoeBlock>(m.blocks.front());
      for (const auto& mat : {f0.cold_gu, f0.cold_down}) {
        require(mat->uses_planes == want_planes, "uses_planes matches expected mode");
        require(mat->data.empty() == want_planes && mat->scales.empty() == (want_planes || !c.scale),
                "ColdMatrix::data and scales dropped iff uses_planes");
        if (want_planes) {
          require(mat->uses_quant() && mat->plane_quant_dot && mat->plane_shared_kernel && !mat->quant_dot,
                  "plane-reading ColdMatrix resolves plane kernels");
          require(bool(mat->archive_pinned) == want_pinned && mat->archive.empty() == want_pinned,
                  "plane-reading ColdMatrix respects pinned vs bounce archive");
          const std::vector<uint8_t> packed(mat->archive_data(), mat->archive_data() + mat->archive_bytes());
          mat->exchange(0, 1, e, nullptr);
          mat->exchange(0, 1, e, nullptr);
          const std::vector<uint8_t> after(mat->archive_data(), mat->archive_data() + mat->archive_bytes());
          require(packed == after && mat->data.empty(),
                  "exchange round-trips bank planes without ColdMatrix::data");
        }
      }
      return est;
    };

    const auto with_copy =
        run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=0,expert_path_cache=0", false, true);
    const auto with_planes =
        run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=1,expert_path_cache=0", true, true);
    const size_t dropped = size_t(layers) * ((views[0].nbytes + views[1].nbytes) / e + (c.scale ? 2 * sizeof(float) : 0));
    require(with_copy.offload_pageable_bytes - with_planes.offload_pageable_bytes == dropped &&
                with_copy.offload_pinned_bytes == with_planes.offload_pinned_bytes,
            "expert_cpu_planes=1 drops exact ColdMatrix::data + scales from pageable estimate");
    run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=1,expert_path_cache=0", true, false, true);
    run("expert_path=cpu,expert_cpu_order=ggml,expert_cpu_planes=1,expert_path_cache=0", false, true);
    run("expert_path=cpu,expert_cpu_order=gpu,expert_cpu_planes=1,expert_prefill_min=0,expert_path_cache=0", false,
        false);
  }
}
}  // namespace

void test_device_room(size_t) {
  if (refuse_room) throw OutOfDeviceMemory("injected device reservation refusal");
  if (room_error) throw std::runtime_error("injected device reservation error");
}

cudaError_t test_cuda_malloc(void** ptr, size_t bytes) {
  return allocation_error == cudaSuccess ? cudaMalloc(ptr, bytes) : allocation_error;
}
}  // namespace flyx::cuda

int main() {
  using namespace flyx::cuda;
  try {
    expert_page_refusals();
    vision_estimates();
    companion_estimates();
    route_budget_and_ticket();
    kv_estimates();
    copy_layout();
    expert_estimates();
    cold_archive_bounce();
    cold_planes_drop_copy();
    ple_beside_offload();
    layer_estimates();
    staging_rollover();
    residual_query_extent();
    drafter_dimensions();
    staging_width();
    certified_head_capability();
    strata_scratch_rows();
    copy_chunk_plans();
    copy_ring_shapes();
    copy_ring_auto();
    graph_room_hosted();
    graph_host_copies();
    oom_paths();
    memory_figures();
    pieces_and_alias();
    quantized_bytes(DraftQuant::kQ8);
    quantized_bytes(DraftQuant::kNvfp4);
    packed_drafter(false);
    packed_drafter(true);
    held_labels();
    env_aliases();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
