// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Link the production binder and runtime with a backend.cpp whose device allocator can refuse a small request (or
// fail its room check otherwise).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "backends/cuda/loader/loader.h"
#include "core/plan/budget.h"

namespace flyx::cuda {
namespace {
bool refuse_room = false;
bool room_error = false;  // the room check fails otherwise than for want of memory
cudaError_t allocation_error = cudaSuccess;

void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string(what) + ": " + g_error);
}

void oom_paths() {
  flyx_bmodel m;
  m.hidden = m.vocab = m.need.k_max = 64;
  m.opt.graphs = true;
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
    require(p && alias.alias && alias.handles.size() == 1 && alias.bytes >= kBytes && alias.mapped == alias.bytes,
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
}

// plane_gap: room for 16 rows of K values, never less for a wider K, and 16 rows of each of the three planes in a
// round set's first 2 MiB page up to K = 16384; the spacings measured (launch.cu) at the K of the shapes they were
// measured on.  lay_out: a round set's 1..16-row GEMMs' planes first, planes_at into it (0, or an NVFP4 stack's on
// its GPU: gemm_tuning_nvfp4_planes_at, a table's nvfp4_planes_kib, which the RTX PRO 6000's sets), each
// plane_gap(K) past the last for rows of K values, before anything else of the scratch; another scratch's one after
// the other, min(rows, 16) rows of k_max values apart, between its 8-bit staging and its pairs (in the union with its
// prefill rows); every plane of up to 16 rows of up to k_max values in the room sized for them, as carved from any
// 256-byte boundary.
void scratch_planes() {
  constexpr size_t kPage = size_t(2) << 20;
  auto addr = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  size_t most_at = 0;  // the farthest offset any table gives
  const std::string names = gemm_tuning_names();
  for (size_t at = 0; at < names.size();) {
    const size_t end = std::min(names.find(", ", at), names.size());
    const int tuning = gemm_tuning_named(names.substr(at, end - at).c_str());
    most_at = std::max(most_at, gemm_tuning_nvfp4_planes_at(tuning));
    at = end + 2;
  }
  require(most_at == gemm_tuning_nvfp4_planes_at(gemm_tuning_named("rtxpro6000")), "the tables' offsets listed");
  size_t last = 0;
  for (int K = 32; K <= 32768; K += 32) {
    const size_t gap = plane_gap(K);
    require(gap >= size_t(16) * K && gap >= last, "plane_gap: room for 16 rows, no less for a wider K");
    require(K > 16384 || most_at + (2 * gap + size_t(16) * K) * sizeof(bf16) <= kPage,
            "plane_gap: 16 rows of each plane in a round set's first page");
    last = gap;
  }
  const std::pair<int, int> measured[] = {{1536, 512},  {2880, 512},  {4096, 512},   {5120, 512},
                                          {6144, 512},  {12288, 512}, {15360, 512},  {17408, 768},
                                          {20480, 768}, {25600, 1024}, {28672, 1024}};  // K, KiB
  for (const auto& [K, kib] : measured)
    require(plane_gap(K) * sizeof(bf16) == size_t(kib) << 10, "plane_gap: the spacings measured");
  // an NVFP4 stack's planes 192 KiB into its round set on the RTX PRO 6000 (its table and the Workstation Edition's,
  // which inherits it), none on the L40S, H100 and A100 (measured: the RTX PRO 6000's table) or without a table
  require(gemm_tuning_nvfp4_planes_at(gemm_tuning_named("rtxpro6000")) == size_t(192) << 10 &&
              gemm_tuning_nvfp4_planes_at(gemm_tuning_named("rtxpro6000ws")) == size_t(192) << 10 &&
              gemm_tuning_nvfp4_planes_at(gemm_tuning_named("l40s")) == 0 &&
              gemm_tuning_nvfp4_planes_at(gemm_tuning_named("h100sxm")) == 0 && gemm_tuning_nvfp4_planes_at(-1) == 0,
          "the tables' NVFP4 planes offsets");
  for (int k_max : {64, 1536, 2880, 5760, 12288, 16384, 17408, 20480, 24576, 25600, 28672})
    for (int rows : {1, 8, 16, 64, 1024})
      for (bool q8 : {false, true})
        for (size_t where : {kPlanesStaged, size_t(0), size_t(192) << 10})
          for (size_t at : {size_t(0), size_t(256), size_t(77) * 256}) {
            const bool first = where != kPlanesStaged;
            const size_t bytes = scratch_bytes(rows, k_max, q8, false, true, true, where);
            unsigned char* base = reinterpret_cast<unsigned char*>(uintptr_t(1) << 40) + at;
            // aborts where the sizing falls short
            const Scratch s = scratch_carve(base, bytes, rows, k_max, q8, false, true, true, where);
            const int r16 = std::min(rows, 16);
            const size_t fixed = size_t(r16) * k_max;
            const uintptr_t end = addr(s.planes) + (2 * (first ? plane_gap(k_max) : fixed) + fixed) * sizeof(bf16);
            require(s.planes_rows == r16 && s.planes_k == k_max && s.planes_gap == (first ? 0 : fixed),
                    "the planes' rows, K and spacing");
            for (int K : {32, std::max(32, k_max / 64 * 32), k_max})
              for (int r : {1, r16}) {
                const size_t gap = first ? plane_gap(K) : fixed;
                for (int i = 0; i < 3; ++i)
                  require(addr(s.plane(i, r, K, "the test")) == addr(s.planes) + i * gap * sizeof(bf16) &&
                              addr(s.plane(i, r, K, "the test")) + size_t(r) * K * sizeof(bf16) <= end,
                          "plane(): each the spacing past the last, in the planes' room");
              }
            if (first)
              require(addr(s.planes) == addr(base) + where &&
                          end <= addr(s.row_scale) && end <= addr(s.q8) && (!s.abuf || end <= addr(s.abuf)),
                      "a round set's planes first, nothing else among them");
            else
              require(addr(s.planes) >= addr(s.q8_scale) + size_t(std::max(rows, 16)) * k_max / 32 * sizeof(float) &&
                          end <= addr(s.pairs),
                      "another scratch's planes between its 8-bit staging and its pairs");
          }
}

// A session's round set starts its device arena and its scratch starts the round set (build_seq, alloc_rows): its
// planes at the arena's start (for an NVFP4 stack its table's offset on), plane_gap(K) apart, whatever the context, the
// prefill passes and the rest the arena holds (a K/V cache as long as the context, 8-bit staging, a wide round set's
// rows); the arena from a boundary of the mapping's granularity where the driver maps memory in pieces; what the
// arena holds the dry run's count.
void round_planes_placement() {
  CK(cudaSetDevice(0));
  auto addr = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  for (int k_max : {5760, 17408, 25600})
    for (bool q8 : {false, true})
      for (int wide : {FLYX_MAX_ROWS, FLYX_MAX_WIDE_ROWS})
        for (int ctx : {64, 8205, 32768})
          for (int pass : {0, 8192})
            for (bool fp4 : {false, true}) {  // an NVFP4 stack on the RTX PRO 6000's table, or not
              flyx_bmodel m;
              if (fp4) m.opt.kernels.tuning = gemm_tuning_named("rtxpro6000");
              m.hidden = 64;
              m.vocab = 4096;
              m.need.k_max = k_max;
              m.need.q8 = q8;
              m.need.fp4 = fp4;
              m.wide_rows = wide;
              m.prefill_rows = pass;
              m.states.kv = {KvSpec{1, 2, 64}};
              const flyx_seq_layout layout{ctx, INT32_MAX, FLYX_KV_READ_ALL, 0, 0};
              flyx_seq* seq = nullptr;
              require(seq_new_in(&m, &layout, &seq) == 0 && seq, "a session");
              const Scratch& sc = seq->own.scratch;
              const uintptr_t planes =
                  addr(seq->dev_arena) + (fp4 ? gemm_tuning_nvfp4_planes_at(m.opt.kernels.tuning) : 0);
              for (int K : {64, 5120, k_max})
                for (int i = 0; i < 3; ++i)
                  require(addr(sc.plane(i, 16, K, "the test")) == planes + i * plane_gap(K) * sizeof(bf16),
                          "the round set's planes from the start of the session's arena, or the table's offset on");
              const uintptr_t end = planes + (2 * plane_gap(k_max) + size_t(16) * k_max) * sizeof(bf16);
              require(end <= addr(sc.row_scale) && end <= addr(sc.q8) &&
                          (wide > FLYX_MAX_ROWS) == (sc.abuf != nullptr) && (!sc.abuf || end <= addr(sc.abuf)) &&
                          end <= addr(seq->kv.at(0).k) && end <= addr(seq->kv.at(0).v),
                      "nothing else among the planes");
              require(!seq->arena_pieces.va || addr(seq->dev_arena) % vmm_granularity() == 0,
                      "the arena from a boundary of the granularity");
              require(seq->dev_arena_off == seq->dev_arena_cap &&
                          seq->allocs.size() == (seq->arena_pieces.va ? 0u : 1u),
                      "the arena as the dry run sized it");
              seq_free(seq);
            }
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

// A clustered assistant head is refused at load unless cluster_head_pick can score it: its bf16 rows, no softcap.
void clustered_assistant_head() {
  flyx_bmodel m;
  m.hidden = m.states.ring_width = 64;
  HeadBlock h;
  h.hidden = 32;
  h.vocab = 512;
  h.w = reinterpret_cast<bf16*>(uintptr_t(16));  // only the pointers' presence is read
  KvSharedMtpBlock g;
  g.target_hidden = 64;
  g.head = 0;
  g.n_centroids = 16;
  m.blocks = {h, g};
  std::string why;
  require(supported(&m, g, &why), "a clustered assistant head of bf16 rows");
  h.softcap = 30.f;
  m.blocks[0] = h;
  require(!supported(&m, g, &why), "a clustered assistant head with a softcap is refused");
  h.softcap = 0.f;
  h.w = nullptr;
  h.wb.data = reinterpret_cast<const uint8_t*>(uintptr_t(16));
  m.blocks[0] = h;
  require(!supported(&m, g, &why), "a clustered assistant head of GGML blocks is refused");
  g.n_centroids = 0;
  require(supported(&m, g, &why), "an assistant head scored whole, of GGML blocks");
}

// An FP8 cache is refused at load where its kernels do not take the attention's shape, head dim 512 (Gemma 4's global
// layers) among them, with the shapes an FP8 cache takes.
void fp8_cache_shapes() {
  flyx_bmodel m;
  KvSpec k;
  k.nkv = 4;
  k.hd = 512;
  k.fp8 = true;
  m.states.kv = {k};
  AttnBlock a;
  a.hd = 512;
  a.rot = 128;
  a.nh = 16;
  a.nkv = 4;
  a.kv = 0;
  std::string why;
  require(!supported(&m, a, &why) && why.find("head dim 256 or less") != std::string::npos,
          "an FP8 cache at head dim 512 is refused with the head dims FP8 caches take");
  a.hd = m.states.kv[0].hd = 256;
  a.rot = 64;
  require(supported(&m, a, &why), "an FP8 cache at head dim 256, 4 query heads a KV head");
}

// An attention block with a norm after o (Gemma's) takes no adapters (its out projection's adapter adds to the
// residual past the norm): refused at load, not at its first pass.
void post_norm_adapters() {
  flyx_bmodel m;
  m.states.kv = {KvSpec{}};
  AttnBlock a;
  a.hidden = a.hd = 64;
  a.nh = a.nkv = 1;
  a.kv = 0;
  a.lora.rank = 8;
  std::string why;
  require(supported(&m, a, &why), "an attention block's adapters without a norm after o");
  a.post_norm.w = reinterpret_cast<float*>(uintptr_t(16));  // only the pointer's presence is read
  require(!supported(&m, a, &why) && why.find("norm after o") != std::string::npos,
          "adapters on an attention block with a norm after o are refused");
  a.lora.rank = 0;
  require(supported(&m, a, &why), "a norm after o without adapters");
}

// MTP's, EAGLE-4's and DV's drafts gather the target's embedding rows as stored: each is refused beside an embedding
// with a scale (Gemma's), and opens beside one without.
void drafters_beside_scaled_embedding() {
  flyx_bmodel m;
  m.hidden = m.states.ring_width = 64;
  m.states.kv = {KvSpec{}};
  EmbedBlock e;
  e.hidden = 64;
  AttnBlock a;
  a.hidden = a.hd = 64;
  a.nh = a.nkv = 1;
  a.kv = 0;
  MtpBlock t;
  t.embed = 0;
  t.attn = 1;
  Eagle4Block g;
  g.hidden = g.target_hidden = 64;
  g.vocab = 512;
  g.n_cands = 64;
  g.embed = 0;
  g.attn = a;
  DvBlock v;
  v.hidden = 64;
  v.topk = v.res_k = 16;
  v.embed = 0;
  std::string why;
  for (const bool with_scale : {false, true}) {
    e.scale = with_scale ? 8.f : 1.f;
    m.blocks = {e, a};
    require(supported(&m, t, &why) != with_scale, with_scale ? "an MTP layer beside a scaled embedding is refused"
                                                             : "an MTP layer beside an embedding as stored opens");
    require(supported(&m, g, &why) != with_scale, with_scale ? "EAGLE-4 beside a scaled embedding is refused"
                                                             : "EAGLE-4 beside an embedding as stored opens");
    require(supported(&m, v, &why) != with_scale, with_scale ? "DV beside a scaled embedding is refused"
                                                             : "DV beside an embedding as stored opens");
  }
}

// Sessions' rounds launch together only on the attention attn_rows runs: a plain block's, not one that reads
// another block's K/V (kv_shared), whose w_in holds q alone.
void batched_attention() {
  AttnBlock a;
  a.hd = 64;
  a.scale = 0.125f;  // 1 / sqrt(hd)
  Block blk = a;
  flyx_plan p{};
  p.nodes = {flyx_node{FLYX_NODE_RUN, 0, 0}};
  p.block = {&blk};
  require(batch_takes(&p), "a plain attention block's rounds are batched");
  a.kv_shared = true;
  blk = a;
  require(!batch_takes(&p), "an attention block reading another's K/V is not batched");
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
  flyx_bmodel m;
  m.opt.strata_copy_chunks = 16;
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
  m.opt.kernels.stage_ahead = false;
  strata_session(&s, cap, 0, 4);
  copy_ring_geometry(&m, &s);
  require(s.copy_ring == 1, "without stage_ahead one buffer, copied by the attention's stream");
  m.wide_round = false;
  copy_ring_geometry(&m, &s);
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
  flyx_bmodel m;
  m.opt.graphs = true;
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
  const size_t resident = graph_keep(s);
  require(resident == (size_t(1) << 20) + (kGraphHeadNodes + kStrataNodes * 8) * m.graph_prices.kernel,
          "copies on the GPU: the plan's count, other heads and the copies' scans");
  s.copy_host = 8;
  const size_t forks = 2 * 8 * 16, kernel = m.graph_prices.kernel;
  const size_t hosted = graph_keep(s);
  require(hosted - resident == 2 * 8 * 15 * kernel + kGraphForkBytes + (forks - 1) * kGraphForkMoreBytes,
          "8 copies in host memory, 16 chunks each: their scans and copies, and their branches");
  m.opt.stage_dma = false;
  require(graph_keep(s) - hosted == 8 * 16 * kernel, "without DMA a stage kernel a chunk");
  m.opt.stage_dma = true;
  m.opt.kernels.stage_ahead = false;
  require(hosted - graph_keep(s) == kGraphForkBytes + (forks - 1) * kGraphForkMoreBytes,
          "nothing staged ahead: no branches");
  forget_graphs(&m, &round);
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

// A table whose rows a pass gathers by token (an embedding's, Gemma 4's per-layer inputs') is counted where bind()
// puts it: in host memory under embed=host (and auto without the room) unless a head reads it, else on the GPU.
void token_table_estimates() {
  const flyx_tensor_view table{"table", FLYX_DT_BF16, 2, {8, 64}, nullptr, 8 * 64 * 2};
  const flyx_weight weights[] = {{&table}, {&table}};
  flyx_block blocks[3]{};
  blocks[0].kind = FLYX_BLOCK_EMBED;
  blocks[0].embed.table = 0;
  blocks[1].kind = FLYX_BLOCK_PER_LAYER_INPUT;
  blocks[1].per_layer_input.table = 1;
  blocks[2].kind = FLYX_BLOCK_HEAD;  // tied to the embedding, from n_blocks 3
  blocks[2].head.w = 0;
  flyx_model_desc desc{};
  desc.blocks = blocks;
  desc.n_blocks = 2;
  desc.weights = weights;
  desc.n_weights = 2;
  flyx_open_options opts{};
  flyx_load_estimate est{};
  const uint64_t bytes = 8 * 64 * 2;
  for (const char* embed : {"embed=host", "embed=auto"}) {  // auto: host, no 32 GB to spare (free_vram 0)
    opts.options = embed;
    require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.weights_bytes == 0,
            "the embedding and the per-layer input table in host memory");
  }
  opts.options = "embed=gpu";
  require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.weights_bytes == 2 * bytes, "both tables on the GPU");
  desc.n_blocks = 3;
  opts.options = "embed=host";
  require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.weights_bytes == bytes,
          "an embedding a head reads on the GPU under embed=host");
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

// Gemma 4's assistant counted as the drafter bind() binds: its layers' linears and projections at MTP's precision
// (NVFP4 under auto, a wide one's), its own head, clusters and token order as stored, its layers' norms beside them.
struct AssistantDesc {
  flyx_tensor_view matrix{"matrix", FLYX_DT_BF16, 2, {3, 64}, nullptr, 3 * 128};
  flyx_tensor_view vec{"vec", FLYX_DT_F32, 1, {64}, nullptr, 64 * 4};
  flyx_tensor_view scalar{"scalar", FLYX_DT_F32, 1, {1}, nullptr, 4};
  flyx_tensor_view order{"order", FLYX_DT_I32, 1, {8}, nullptr, 8 * 4};
  // 0: none (what a field left 0 names); 1..7 the linears, 8 the head, 9 the centroids, 10 the token order, 11..13
  // the norms and the layer scalar
  flyx_weight weights[14] = {{},        {&matrix}, {&matrix}, {&matrix}, {&matrix}, {&matrix}, {&matrix},
                             {&matrix}, {&matrix}, {&matrix}, {&order},  {&vec},    {&vec},    {&scalar}};
  flyx_block blocks[4]{};
  flyx_model_desc desc{};
  static constexpr uint64_t kLinears = 7, kBf16 = 3 * 128, kNvfp4 = 3 * 40, kQ8 = 3 * 64 + 3 * 2 * 2;
  static constexpr uint64_t kFixed = 3 * 128 + 3 * 128 + 8 * 4 + 64 * 4 + 64 * 4 + 4;  // head, centroids, order, ...

  AssistantDesc() {
    flyx_attn_block& a = blocks[0].attn;  // its layer: q only (the target's K/V), o, its norm, its norm after o
    blocks[0].kind = FLYX_BLOCK_ATTN;
    a.kv_shared = 1;
    a.q = 1, a.o = 2, a.k = a.v = -1;
    a.norm.w = 11, a.q_norm.w = a.k_norm.w = -1;
    a.has_post_norm = 1, a.post_norm.w = 12;
    flyx_mlp_block& f = blocks[1].mlp;
    blocks[1].kind = FLYX_BLOCK_MLP;
    f.gate = 3, f.up = 4, f.down = 5;
    f.norm.w = -1;
    f.has_out_scale = 1, f.out_scale = 13;
    blocks[2].kind = FLYX_BLOCK_HEAD;  // its own
    blocks[2].head.w = 8;
    blocks[2].head.norm.w = -1;
    flyx_kv_shared_mtp_block& g = blocks[3].kv_shared_mtp;
    blocks[3].kind = FLYX_BLOCK_KV_SHARED_MTP;
    g.hidden = 1024;  // a wide one's
    g.first_layer = 0, g.layers = 1;
    g.head = 2, g.target_head = -1, g.embed = -1;
    g.pre_proj = 6, g.post_proj = 7;
    g.centroids = 9, g.token_order = 10;
    desc.blocks = blocks;
    desc.n_blocks = 4;
    desc.weights = weights;
    desc.n_weights = 14;
  }
  // its draft weights' bytes as estimated under draft_weights (the open options') and their savings in NVFP4
  std::pair<uint64_t, uint64_t> estimate(int32_t draft_weights) {
    flyx_open_options opts{};
    opts.draft_weights = draft_weights;
    flyx_load_estimate est{};
    require(estimate_load(&desc, &opts, 0, 0, &est) == 0 && est.weights_bytes == est.draft_weights_bytes,
            "the assistant's weights, all a drafter's");
    return {est.draft_weights_bytes, est.draft_compact_savings};
  }
};

void assistant_estimates() {
  AssistantDesc a;
  using A = AssistantDesc;
  const auto nvfp4 = std::make_pair(A::kLinears * A::kNvfp4 + A::kFixed, uint64_t(0));
  require(a.estimate(FLYX_DRAFT_WEIGHTS_AUTO) == nvfp4, "a wide assistant's linears in NVFP4 under auto");
  const auto stored = std::make_pair(A::kLinears * A::kBf16 + A::kFixed, A::kLinears * (A::kBf16 - A::kNvfp4));
  require(a.estimate(FLYX_DRAFT_WEIGHTS_EXACT) == stored, "the assistant's linears as stored under exact");
  // Under auto a narrow one (512 wide or less: E2B's and E4B's, 256) keeps them as stored; its block's request
  // (float_weights) decides over its width, an explicit draft_weights over both.
  flyx_kv_shared_mtp_block& g = a.blocks[3].kv_shared_mtp;
  for (const int narrow : {256, 512}) {
    g.hidden = narrow;
    require(a.estimate(FLYX_DRAFT_WEIGHTS_AUTO) == stored, "a narrow assistant's linears as stored under auto");
    require(a.estimate(FLYX_DRAFT_WEIGHTS_NVFP4) == nvfp4, "an explicit nvfp4 over its width");
  }
  g.float_weights = FLYX_DRAFT_WEIGHTS_NVFP4;
  require(a.estimate(FLYX_DRAFT_WEIGHTS_AUTO) == nvfp4, "a narrow assistant asking for NVFP4");
  g.hidden = 1024;
  g.float_weights = FLYX_DRAFT_WEIGHTS_EXACT;
  require(a.estimate(FLYX_DRAFT_WEIGHTS_AUTO) == stored, "a wide assistant asking for its linears as stored");
  require(a.estimate(FLYX_DRAFT_WEIGHTS_NVFP4) == nvfp4, "an explicit nvfp4 over its request");
  require(a.estimate(FLYX_DRAFT_WEIGHTS_Q8).first == A::kLinears * A::kQ8 + A::kFixed, "an explicit q8 over it");
  g.float_weights = FLYX_DRAFT_WEIGHTS_Q8;
  require(a.estimate(FLYX_DRAFT_WEIGHTS_AUTO).first == A::kLinears * A::kQ8 + A::kFixed,
          "an assistant asking for Q8_0");
  require(a.estimate(FLYX_DRAFT_WEIGHTS_EXACT) == stored, "an explicit exact over it");
}

void expert_estimates() {
  constexpr int e = 2, n = 3, k = 256;
  // MXFP4: 8 blocks a row, 16 bytes of codes and a binary16 scale each; with MXFP8 inputs their E8M0 exponents on a
  // 16-byte stride, in place of the scales (every pass MXFP8) or beside them (8-bit rounds)
  struct Case { int dtype, file_row, device_row; bool packed, scale; int act = FLYX_ACT_FORMAT; };
  for (const auto& c : {
           Case{FLYX_DT_GGML_Q4_K, 144, 148, true, false}, Case{FLYX_DT_GGML_Q4_K, 144, 148, true, true},
           Case{FLYX_DT_GGML_Q4_K, 144, 512, false, true}, Case{FLYX_DT_GGML_Q8_0, 272, 272, true, false},
           Case{FLYX_DT_GGML_NVFP4, 144, 144, true, false}, Case{FLYX_DT_GGML_NVFP4, 144, 144, false, true},
           Case{FLYX_DT_F32, 1024, 512, true, true}, Case{FLYX_DT_BF16, 512, 512, true, false},
           Case{FLYX_DT_GGML_MXFP4, 136, 144, true, false},
           Case{FLYX_DT_GGML_MXFP4, 136, 144, true, false, FLYX_ACT_MXFP8},
           Case{FLYX_DT_GGML_MXFP4, 136, 160, true, false, FLYX_ACT_MXFP8_Q8}}) {
    std::vector<uint8_t> data(e * n * c.file_row);
    float scales[e] = {1.f, 2.f};
    flyx_tensor_view v{"experts", c.dtype, 3, {e, n, k}, data.data(), data.size()};
    flyx_tensor_view s{"scales", FLYX_DT_F32, 1, {e}, scales, sizeof(scales)};
    flyx_weight w{&v, nullptr, c.scale ? &s : nullptr, c.act};
    flyx_block b{};
    b.kind = FLYX_BLOCK_MOE;
    b.moe.gate_up = b.moe.down = 0;
    b.moe.router = -1;
    b.moe.gate = b.moe.up = b.moe.gate_b = b.moe.up_b = b.moe.down_b = b.moe.router_logit_b = -1;
    flyx_model_desc d{};
    d.weights = &w;
    d.n_weights = 1;
    d.blocks = &b;
    d.n_blocks = 1;
    flyx_open_options opts{};
    opts.options = c.packed ? "blocks=packed" : "blocks=bf16";
    flyx_load_estimate est{};
    const size_t expected = e * n * c.device_row + (c.scale || c.dtype == FLYX_DT_GGML_NVFP4 ? e * sizeof(float) : 0);
    require(estimate_load(&d, &opts, 0, 0, &est) == 0 && est.weights_bytes == expected, "exact expert estimate");
    flyx_bmodel m;
    m.opt.packed_blocks = c.packed;
    WeightLoader loader(&m, d);
    loader.expert_mat(0);
    loader.finish();
    require(m.bytes == expected, "actual expert upload matches estimate");
  }
}

// The planes WeightLoader::expert_mat stages for MXFP4 experts with MXFP8 or 8-bit inputs, as the host packs them:
// gpt-oss's gate and up stacked expert by expert, random blocks (every exponent), K 2880 (90 units: E8M0 rows of 96
// bytes, 6 of them zeros), more rows than a staging slot holds in every mode (chunks starting inside an expert, the
// last one short).  Every pass MXFP8: no scales; 8-bit rounds: the scales beside the exponents; q8: no exponents.
void expert_staging() {
  constexpr size_t E = 4, N = 11000, K = 2880, units = K / 32, pitch = 96, file_row = units * 17, rows = E * 2 * N;
  require(mxfp4_e8_pitch(int(K)) == int(pitch), "E8M0 rows of 90 units on 96 bytes");
  std::vector<uint8_t> gate(E * N * file_row), up(gate.size());
  uint32_t h = 2166136261u;
  for (auto* v : {&gate, &up})
    for (uint8_t& b : *v) b = uint8_t((h = h * 1664525u + 1013904223u) >> 24);
  // the stack's rows as the host packs them: expert e's gate rows, then its up rows
  std::vector<uint8_t> codes(rows * units * 16), e8(rows * pitch, 0);
  std::vector<uint16_t> scales(rows * units);
  for (size_t r = 0; r < rows; ++r) {
    const size_t e = r / (2 * N), j = r % (2 * N);
    const uint8_t* src = (j < N ? gate : up).data() + (e * N + j % N) * file_row;
    blocks_pack(FLYX_DT_GGML_MXFP4, src, units, codes.data() + r * units * 16, scales.data() + r * units);
    blocks_e8m0(src, units, e8.data() + r * pitch);
  }
  for (int act : {FLYX_ACT_MXFP8, FLYX_ACT_MXFP8_Q8, FLYX_ACT_Q8}) {
    const int64_t shape[3] = {int64_t(E), int64_t(N), int64_t(K)};
    flyx_tensor_view vg{"gate", FLYX_DT_GGML_MXFP4, 3, {shape[0], shape[1], shape[2]}, gate.data(), gate.size()};
    flyx_tensor_view vu{"up", FLYX_DT_GGML_MXFP4, 3, {shape[0], shape[1], shape[2]}, up.data(), up.size()};
    flyx_weight ws[2] = {{&vg, nullptr, nullptr, act}, {&vu, nullptr, nullptr, act}};
    flyx_model_desc d{};
    d.weights = ws;
    d.n_weights = 2;
    flyx_bmodel m;
    WeightLoader loader(&m, d);
    const ExpertMat em = loader.expert_mat(std::vector<int>{0, 1});
    loader.finish();
    const size_t slot_rows = (kLoadSlotBytes - 32) / (units * 16 + (act == FLYX_ACT_MXFP8 ? 0 : units * 2) +
                                                      (act == FLYX_ACT_Q8 ? 0 : pitch));
    require(rows > 2 * slot_rows && rows % slot_rows && (slot_rows % (2 * N)) % N, "chunks inside the experts");
    auto plane = [](const void* dev_ptr, size_t bytes) {
      std::vector<uint8_t> v(bytes);
      CK(cudaMemcpy(v.data(), dev_ptr, bytes, cudaMemcpyDeviceToHost));
      return v;
    };
    const auto* sb = reinterpret_cast<const uint8_t*>(scales.data());
    const std::vector<uint8_t> scale_bytes(sb, sb + scales.size() * sizeof(uint16_t));
    require(size_t(em.n_experts) == E && size_t(em.N) == 2 * N && plane(em.blk.data, codes.size()) == codes,
            "the staged codes");
    require(act == FLYX_ACT_MXFP8 ? !em.blk.scales : plane(em.blk.scales, scale_bytes.size()) == scale_bytes,
            "the staged scales, where rounds read them");
    require(act == FLYX_ACT_Q8 ? !em.blk.e8 : plane(em.blk.e8, e8.size()) == e8,
            "the staged E8M0 exponents, rows of 96 bytes ending in zeros");
  }
}

// The MXFP8 pass kernels' offsets in 32 bits (kernel_limits, before a load allocates): the experts' codes and a
// prefill pass's staged rows under 4 GiB; and bf16 or MXFP8 inputs on MXFP4 experts kept packed alone (mxfp4_inputs).
// Shapes alone: nothing is read or allocated.
void mxfp8_limits() {
  flyx_tensor_view gu{"gate_up", FLYX_DT_GGML_MXFP4, 3, {128, 2 * 2880, 2880}};
  flyx_tensor_view dn{"down", FLYX_DT_GGML_MXFP4, 3, {128, 2880, 2880}};
  flyx_weight ws[2] = {{&gu, nullptr, nullptr, FLYX_ACT_MXFP8}, {&dn, nullptr, nullptr, FLYX_ACT_MXFP8}};
  flyx_block b{};
  b.kind = FLYX_BLOCK_MOE;
  b.moe.hidden = b.moe.inter = 2880;
  b.moe.n_experts = 128;
  b.moe.top_k = 4;
  b.moe.gate_up = 0, b.moe.down = 1;
  b.moe.gate = b.moe.up = b.moe.post_conv = -1;
  flyx_model_desc d{};
  d.weights = ws;
  d.n_weights = 2;
  d.blocks = &b;
  d.n_blocks = 1;
  std::string why;
  require(kernel_limits(d, &why), "gpt-oss-120b's experts with MXFP8 inputs (1.06 GB of codes a matrix)");
  b.moe.n_experts = 1024;  // 8.5 GB of codes
  require(!kernel_limits(d, &why) && why.find("32-bit") != std::string::npos, "experts' codes past 4 GiB");
  for (auto& w : ws) w.activations = FLYX_ACT_MXFP8_Q8;
  require(!kernel_limits(d, &why), "... with MXFP8 inputs in passes alone");
  for (auto& w : ws) w.activations = FLYX_ACT_Q8;
  require(kernel_limits(d, &why), "... with 8-bit inputs: no 32-bit offsets");
  for (auto& w : ws) w.activations = FLYX_ACT_MXFP8;
  b.moe.n_experts = 64;
  b.moe.top_k = 64;
  b.moe.inter = 8192;  // 16384 rows x 64 x 8192: 8.6 GB staged for the down pass
  require(!kernel_limits(d, &why) && why.find("32-bit") != std::string::npos, "a pass's staged rows past 4 GiB");
  b.moe.inter = 2048;  // 2.1 GB
  require(kernel_limits(d, &why), "a pass's staged rows under 4 GiB");

  for (int act : {FLYX_ACT_BF16, FLYX_ACT_MXFP8, FLYX_ACT_MXFP8_Q8}) {
    for (auto& w : ws) w.activations = act;
    require(!mxfp4_inputs(d, false, &why) && why.find("blocks=bf16") != std::string::npos,
            "bf16 and MXFP8 inputs on MXFP4 experts decoded at load (blocks=bf16): refused");
    require(mxfp4_inputs(d, true, &why) == (act == FLYX_ACT_BF16 || moe_mxfp4_mxfp8_supported()),
            "bf16 and MXFP8 inputs on MXFP4 experts kept packed");
  }
}

void packed_drafter(bool compact) {
  constexpr int cols = 64;
  std::vector<uint8_t> data(68);  // two zero Q8_0 blocks
  flyx_tensor_view view{"matrix", FLYX_DT_GGML_Q8_0, 2, {1, cols}, data.data(), data.size()};
  flyx_weight weight{&view};
  flyx_model_desc desc{};
  desc.n_weights = 1;
  desc.weights = &weight;
  flyx_bmodel m;
  m.opt.draft_weights = compact ? interfaces::DraftWeightsMode::kNvfp4 : interfaces::DraftWeightsMode::kAuto;
  WeightLoader loader(&m, desc);
  const Lin lin = loader.lin_quant(0, DraftQuant::kNvfp4);  // DFlash2 beside an NVFP4 target
  loader.finish();
  require(compact ? lin.q && m.bytes == 40 : lin.packed() && m.bytes == 68, "packed drafter policy and bytes");
  // What is reported is what the drafter holds: a Q8_0 file kept packed under auto is q8, not the nvfp4 asked.
  require(std::string(held_precision({&lin})) == (compact ? "nvfp4" : "q8"), "a drafter's precision as it is held");
}

// Gemma 4's assistant's own head gets a 1-bit copy where its drafts score it whole, none where it is clustered (its
// drafts score its best clusters' tokens on the head itself).
void assistant_head_copy() {
  for (const int clusters : {0, 16}) {
    flyx_bmodel m;
    HeadBlock h;
    h.hidden = 128;
    h.vocab = kDraftPickFloats;
    const size_t n = size_t(h.vocab) * size_t(h.hidden);
    h.w = m.alloc<bf16>(n);
    CK(cudaMemset(h.w, 0, n * sizeof(bf16)));
    KvSharedMtpBlock g;
    g.head = 0;
    g.n_centroids = clusters;
    m.blocks = {h, g};
    m.kv_shared_mtp_block = 1;
    make_draft_weights(&m);
    const bool copied = block<HeadBlock>(&m, 0).coarse.bits != nullptr;
    require(copied == !clusters, clusters ? "no 1-bit copy of a clustered assistant head"
                                          : "a 1-bit copy of an assistant head scored whole");
  }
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

  // The options' own values: strict.
  for (const char* bad : {"sc_cluster=2", "moe_vec=2", "warm=8", "warm=-1", "expert_prefetch=3", "guess=16",
                          "guess_k=-1", "side_kv=yes", "warm="}) {
    BackendOptions o;
    std::string err;
    require(!parse_options(bad, &o, &err) && !err.empty(), bad);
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
    vision_estimates();
    token_table_estimates();
    companion_estimates();
    kv_estimates();
    copy_layout();
    assistant_estimates();
    expert_estimates();
    expert_staging();
    mxfp8_limits();
    residual_query_extent();
    scratch_planes();
    drafter_dimensions();
    clustered_assistant_head();
    fp8_cache_shapes();
    post_norm_adapters();
    drafters_beside_scaled_embedding();
    batched_attention();
    staging_width();
    strata_scratch_rows();
    copy_chunk_plans();
    copy_ring_shapes();
    copy_ring_auto();
    graph_room_hosted();
    graph_host_copies();
    oom_paths();
    memory_figures();
    pieces_and_alias();
    round_planes_placement();
    quantized_bytes(DraftQuant::kQ8);
    quantized_bytes(DraftQuant::kNvfp4);
    packed_drafter(false);
    packed_drafter(true);
    assistant_head_copy();
    held_labels();
    env_aliases();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
