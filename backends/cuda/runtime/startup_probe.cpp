// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Section 11b startup measurement probes for the CUDA backend (ABI 90).
#include "backends/cuda/backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fstream>
#include <sstream>
#endif

#include "backends/cuda/regions/layers.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/expert_placement.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/mapped_experts.h"
#include "backends/cuda/runtime/offload/offload_runtime.h"
#include "backends/cuda/runtime/probe_routes.h"
#include "backends/cuda/runtime/startup_clock.h"
#include "flyx/gemm_tables.inc"

namespace flyx::cuda {

namespace {

void copy_err(char (&dst)[192], const std::string& msg) {
  std::snprintf(dst, sizeof(dst), "%s", msg.c_str());
}

int query_moe_switch_rows(const flyx_bmodel* m) {
  int sw = 0;
  for (const Block& b : m->blocks) {
    if (const auto* f = std::get_if<MoeBlock>(&b)) {
      if (f->mapped && f->mapped->stage_min_rows > 0) {
        sw = (sw == 0) ? f->mapped->stage_min_rows : std::min(sw, f->mapped->stage_min_rows);
      }
    }
  }
  return sw;
}

int default_cpu_moe_threads(const flyx_bmodel* m) {
  if (m && m->opt.expert_threads > 0) {
    return std::min(64, m->opt.expert_threads);
  }
  const int hw = int(std::thread::hardware_concurrency());
  return std::clamp(hw > 1 ? hw / 2 : 1, 1, 64);
}

uint64_t query_cpu_l3_cache_bytes() {
#ifdef _WIN32
  DWORD len = 0;
  if (!GetLogicalProcessorInformationEx(RelationCache, nullptr, &len) &&
      GetLastError() == ERROR_INSUFFICIENT_BUFFER && len > 0) {
    std::vector<uint8_t> buf(len);
    if (GetLogicalProcessorInformationEx(RelationCache,
                                         reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
      uint64_t max_l3 = 0;
      size_t off = 0;
      while (off < len) {
        auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
        if (info->Size == 0) break;
        if (info->Relationship == RelationCache && info->Cache.Level == 3) {
          max_l3 = std::max(max_l3, uint64_t(info->Cache.CacheSize));
        }
        off += info->Size;
      }
      return max_l3;
    }
  }
  return 0;
#elif defined(__linux__)
  uint64_t max_l3 = 0;
  for (int idx = 0; idx < 16; ++idx) {
    std::ifstream lf("/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx) + "/level");
    int lvl = 0;
    if (!(lf >> lvl) || lvl != 3) continue;
    std::ifstream sf("/sys/devices/system/cpu/cpu0/cache/index" + std::to_string(idx) + "/size");
    std::string val;
    if (!(sf >> val) || val.empty()) continue;
    uint64_t mult = 1;
    char suf = val.back();
    if (suf == 'K' || suf == 'k') {
      mult = 1024ull;
      val.pop_back();
    } else if (suf == 'M' || suf == 'm') {
      mult = 1024ull * 1024ull;
      val.pop_back();
    } else if (suf == 'G' || suf == 'g') {
      mult = 1024ull * 1024ull * 1024ull;
      val.pop_back();
    }
    uint64_t n = 0;
    std::istringstream iss(val);
    if (iss >> n) max_l3 = std::max(max_l3, n * mult);
  }
  return max_l3;
#else
  return 0;
#endif
}

struct GateHandle {
  void* raw = nullptr;
  volatile int* host = nullptr;
  const int* dev = nullptr;
  void alloc() {
    CK(cudaHostAlloc(&raw, 256, cudaHostAllocMapped));
    void* d = nullptr;
    CK(cudaHostGetDevicePointer(&d, raw, 0));
    host = static_cast<volatile int*>(raw);
    dev = static_cast<const int*>(d);
    *host = 1;
  }
  ~GateHandle() {
    if (host) *host = 1;
    if (raw) cudaFreeHost(raw);
  }
};

struct GateOpen {
  volatile int* host = nullptr;
  ~GateOpen() {
    if (host) *host = 1;
  }
};

struct StageCollector {
  struct Transition {
    std::string stage_id;
    cudaEvent_t ev = nullptr;
  };
  std::vector<Transition> trans;
  std::vector<cudaEvent_t> pool;
  size_t used = 0;
  bool capturing = false;

  ~StageCollector() {
    for (cudaEvent_t e : pool) {
      if (e) cudaEventDestroy(e);
    }
  }

  void preallocate(size_t count) {
    while (pool.size() < count) {
      cudaEvent_t e = nullptr;
      CK(create_event_flags(&e, cudaEventDefault));
      pool.push_back(e);
    }
  }

  void reset() {
    trans.clear();
    used = 0;
  }

  cudaEvent_t acquire_event() {
    if (used >= pool.size()) {
      cudaEvent_t e = nullptr;
      CK(create_event_flags(&e, cudaEventDefault));
      pool.push_back(e);
    }
    return pool[used++];
  }

  static void on_enter(void* ctx, const char* stage_id, cudaStream_t st) {
    auto* self = static_cast<StageCollector*>(ctx);
    cudaEvent_t e = self->acquire_event();
    self->record(e, st);
    self->trans.push_back({stage_id ? stage_id : "", e});
  }

  void record(cudaEvent_t event, cudaStream_t stream) const {
    if (capturing) CK(cudaEventRecordWithFlags(event, stream, cudaEventRecordExternal));
    else CK(cudaEventRecord(event, stream));
  }
};

std::string remap_stage_id(const std::string& raw, const flyx_startup_stage_req&, int) {
  return raw;
}

bool alloc_probe_kv(flyx_seq& s, const flyx_bmodel* m, int kv_idx, int positions) {
  if (kv_idx < 0 || size_t(kv_idx) >= m->states.kv.size()) return true;
  const KvSpec& k = m->states.kv[size_t(kv_idx)];
  const size_t row = size_t(k.nkv) * size_t(k.hd) * (k.fp8 ? 1 : sizeof(kv16));
  const size_t plane = size_mul(size_mul(size_t(k.layers), size_t(positions)), row);
  const size_t scale_plane = k.fp8 ? size_mul(size_mul(size_t(k.layers), size_t(positions)), size_t(k.nkv) * sizeof(float)) : 0;
  const size_t total_bytes = size_mul(2, size_add(plane, scale_plane));
  device_room(total_bytes, device_reserve_floor());

  KvBuf& kb = s.kv[size_t(kv_idx)];
  kb.nkv = k.nkv;
  kb.layer_stride = size_mul(size_t(positions), size_mul(size_t(k.nkv), size_t(k.hd)));
  kb.device_positions = positions;
  kb.cap = positions;
  kb.row = row;
  kb.k = s.alloc<uint8_t>(plane);
  kb.v = s.alloc<uint8_t>(plane);
  if (plane > 0 && s.st) {
    CK(cudaMemsetAsync(kb.k, 0, plane, s.st));
    CK(cudaMemsetAsync(kb.v, 0, plane, s.st));
  }
  if (k.fp8) {
    const size_t scales = size_t(k.layers) * size_t(positions) * size_t(k.nkv);
    kb.ks = s.alloc<float>(scales);
    kb.vs = s.alloc<float>(scales);
    if (scales > 0 && s.st) {
      CK(cudaMemsetAsync(kb.ks, 0, scales * sizeof(float), s.st));
      CK(cudaMemsetAsync(kb.vs, 0, scales * sizeof(float), s.st));
    }
  }
  return true;
}

void alloc_probe_sconv(flyx_seq& s, const flyx_bmodel* m, int sc_idx) {
  if (sc_idx < 0 || size_t(sc_idx) >= m->states.sconv.size()) return;
  const ShortConvSpec& sc = m->states.sconv[size_t(sc_idx)];
  ShortConvBuf& b = s.sconv[size_t(sc_idx)];
  b.conv = sc.conv;
  b.channels = sc.channels;
  b.w_stride = size_t(std::max(0, sc.conv - 1)) * size_t(sc.channels);
  b.r_stride = size_t(std::max(1, m->wide_rows)) * size_t(sc.channels);
  b.win = s.alloc<float>(FLYX_ROUND_SLOTS * std::max<size_t>(1, b.w_stride));
  b.replay = s.alloc<float>(kGdnReplaySlots * std::max<size_t>(1, b.r_stride));
}

void alloc_probe_gdn(flyx_seq& s, const flyx_bmodel* m, int gdn_idx) {
  if (gdn_idx < 0 || size_t(gdn_idx) >= m->states.gdn.size()) return;
  const GdnDims& gd = m->states.gdn[size_t(gdn_idx)];
  const size_t qn_floats = size_t(std::max(1, m->wide_rows)) * gd.nk * gd.dk;
  if (qn_floats && !s.gdn_qn) s.gdn_qn = s.alloc<float>(qn_floats);
  GdnBuf& b = s.gdn[size_t(gdn_idx)];
  b.s_stride = size_t(gd.nv) * gd.dv * gd.dk;
  b.w_stride = size_t(std::max(0, gd.ck - 1)) * gd.C();
  b.S = s.alloc<float>(FLYX_ROUND_SLOTS * b.s_stride);
  b.win = s.alloc<float>(FLYX_ROUND_SLOTS * std::max<size_t>(1, b.w_stride));
  b.replay = GdnBufs::round(std::max(1, m->wide_rows), gd);
  b.replay.base = s.alloc<float>(kGdnReplaySlots * b.replay.slot_stride);
  b.replay.qn = s.gdn_qn;
}

void alloc_probe_index(flyx_seq& s, const flyx_bmodel* m, const AttnBlock& a, int positions) {
  if (a.index_state < 0 || size_t(a.index_state) >= m->states.index.size()) return;
  const IndexSpec& ix = m->states.index[size_t(a.index_state)];
  IndexBuf& ib = s.index_bufs[size_t(a.index_state)];
  ib.dim = ix.dim;
  ib.group = std::max(1, ix.group);
  ib.prec = m->opt.kernels.index_prec;
  ib.max_groups = positions / ib.group + 1;
  const int round_rows = std::max(m->wide_rows, FLYX_MAX_ROWS);
  const int need_raw = FLYX_ROUND_SLOTS * round_rows + std::max(s.rows_cap, round_rows) + 2 * ib.group;
  ib.raw_ring = ((need_raw + ib.group - 1) / ib.group) * ib.group;
  if (ib.prec == kIndexFp8) {
    const size_t gb = size_t(ib.max_groups) * ib.dim;
    ib.groups = s.alloc<uint8_t>(gb);
    ib.group_scales = s.alloc<float>(size_t(ib.max_groups));
    if (s.st && gb > 0) CK(cudaMemsetAsync(ib.groups, 0, gb, s.st));
    if (s.st && ib.max_groups > 0) CK(cudaMemsetAsync(ib.group_scales, 0, size_t(ib.max_groups) * sizeof(float), s.st));
  } else if (ib.prec == kIndexFp16) {
    const size_t ge = size_t(ib.max_groups) * ib.dim;
    ib.groups = s.alloc<kv16>(ge);
    if (s.st && ge > 0) CK(cudaMemsetAsync(ib.groups, 0, ge * sizeof(kv16), s.st));
  } else {
    const size_t ge = size_t(ib.max_groups) * ib.dim;
    ib.groups = s.alloc<float>(ge);
    if (s.st && ge > 0) CK(cudaMemsetAsync(ib.groups, 0, ge * sizeof(float), s.st));
  }
  const size_t raw_elems = size_t(ib.raw_ring) * (ib.dim + 3);
  ib.raw = s.alloc<float>(raw_elems);
  if (s.st && raw_elems > 0) CK(cudaMemsetAsync(ib.raw, 0, raw_elems * sizeof(float), s.st));

  const int stride = positions / std::max(1, m->need.index_group) + 1;
  constexpr size_t kScoreBudget = 32ull << 20;
  int tile = kIndexTileMax;
  while (tile > 16 && size_t(tile) * size_t(stride) * sizeof(float) > kScoreBudget) tile >>= 1;
  s.index_tile = tile;
  s.index_scores_bytes = size_t(tile) * size_t(stride) * sizeof(float);
  s.index_scores = s.alloc<float>(size_t(tile) * size_t(stride));
  s.index_selected = s.alloc<int>(size_t(tile) * size_t(std::max(1, m->need.index_keep)));
  if (s.st && s.index_scores_bytes > 0) CK(cudaMemsetAsync(s.index_scores, 0, s.index_scores_bytes, s.st));
  if (s.st && tile > 0) {
    CK(cudaMemsetAsync(s.index_selected, 0, size_t(tile) * size_t(std::max(1, m->need.index_keep)) * sizeof(int), s.st));
  }
  if (stride > kQsaSelectSplitMin) {
    s.index_select_scratch_bytes =
        qsa_select_scratch_bytes(std::max(FLYX_MAX_ROWS, tile), std::max(1, m->need.index_keep));
    s.index_select_scratch = s.alloc<uint8_t>(s.index_select_scratch_bytes);
  }
}

void alloc_probe_ple(flyx_seq& s, const flyx_bmodel* m, const PleBlock& p) {
  alloc_probe_sconv(s, m, p.state);
  if (!p.store) return;
  if (s.ple_stages.empty()) s.ple_stages.resize(m->states.sconv.size());
  auto& slot = s.ple_stages.at(size_t(p.state));
  const size_t count = size_t(flyx::cuda::kPleStage) * size_t(std::max(1, p.heads()));
  for (int bi = 0; bi < flyx_seq::kPleBufs; ++bi) {
    auto& buf = slot.bufs[bi];
    buf.ids = s.host_alloc<int>(count);
    buf.host = s.host_alloc<uint8_t>(count * std::max<size_t>(1, p.stride));
    buf.device = s.alloc<uint8_t>(count * std::max<size_t>(1, p.stride));
    CK(cudaEventCreateWithFlags(&buf.ready_ev, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&buf.free_ev, cudaEventDisableTiming));
    for (int n = 1; n <= flyx::cuda::kPleStage; ++n) {
      buf.ops[n] = {p.store.get(), buf.ids, buf.host, size_t(n) * size_t(p.heads()), &buf.pending, &s.ple_failed};
    }
  }
  create_side(&s.ple_side);
}

const MoeBlock* find_moe_block(const flyx_bmodel* m, int32_t block_index) {
  if (!m) return nullptr;
  if (block_index >= 0 && size_t(block_index) < m->blocks.size()) {
    return std::get_if<MoeBlock>(&m->blocks[size_t(block_index)]);
  }
  for (const Block& b : m->blocks) {
    if (const auto* f = std::get_if<MoeBlock>(&b)) return f;
  }
  return nullptr;
}

std::vector<flyx_node> build_full_round_nodes_from_blocks(const flyx_bmodel* m) {
  std::vector<char> skip(m->blocks.size(), 0);
  for (size_t i = 0; i < m->blocks.size(); ++i) {
    const Block& b = m->blocks[i];
    if (const auto* t = std::get_if<MtpBlock>(&b)) {
      skip[i] = 1;
      for (int dep : {t->attn, t->mlp, t->hc_attn, t->hc_ffn, t->hc_head}) {
        if (dep >= 0 && size_t(dep) < skip.size()) skip[size_t(dep)] = 1;
      }
    } else if (std::holds_alternative<DFlashBlock>(b) || std::holds_alternative<DFlashLayer>(b) ||
               std::holds_alternative<DvBlock>(b) || std::holds_alternative<DvLayer>(b) ||
               std::holds_alternative<DSparkBlock>(b) || std::holds_alternative<DSparkLayer>(b) ||
               std::holds_alternative<Eagle4Block>(b) || std::holds_alternative<VisionStemBlock>(b) ||
               std::holds_alternative<VitAttnBlock>(b) || std::holds_alternative<VitMlpBlock>(b) ||
               std::holds_alternative<VisionMergeBlock>(b)) {
      skip[i] = 1;
    }
  }
  std::vector<flyx_node> nodes;
  if (m->need.max_bank > 0) nodes.push_back({FLYX_NODE_RES_RESET, -1, m->need.max_bank, 0});
  for (size_t i = 0; i < m->blocks.size(); ++i) {
    if (skip[i]) continue;
    if (std::holds_alternative<HeadBlock>(m->blocks[i])) continue;
    nodes.push_back({FLYX_NODE_RUN, static_cast<int32_t>(i), 0, 0});
  }
  if (m->head_block >= 0) nodes.push_back({FLYX_NODE_RUN, m->head_block, 0, 0});
  nodes.push_back({FLYX_NODE_ACCEPT, -1, 0, 0});
  return nodes;
}

}  // namespace

int loaded_cold_path(const flyx_bmodel* m) {
  const OffloadRuntime* o = m->offload.get();
  if (!o) return FLYX_PROGRAM_COLD_AUTO;
  if (o->maps_experts()) return o->hybrid() ? FLYX_PROGRAM_COLD_GPU_AND_CPU : FLYX_PROGRAM_COLD_GPU_READS_RAM;
  return o->experts() ? FLYX_PROGRAM_COLD_CPU : FLYX_PROGRAM_COLD_AUTO;
}

namespace {

void report_stage_ranges(flyx_bmodel* m, flyx_startup_switch_info* out);

void report_graph_widths(flyx_bmodel* m, flyx_backend_abilities& out) {
  // A streamed or CPU-expert round can capture a split graph even when it cannot capture one whole graph.
  if (!m->opt.graphs) return;
  bool eligible[FLYX_MAX_WIDE_ROWS + 1]{};
  bool captured[FLYX_MAX_WIDE_ROWS + 1]{};
  std::lock_guard lock(m->graph_mu);
  for (const auto& [plan, graph] : m->round_graphs) {
    if (plan->phase != FLYX_PHASE_ROUND) continue;
    const int rows = plan->width + 1;
    if (rows < 1 || rows > FLYX_MAX_WIDE_ROWS) continue;
    eligible[rows] = true;
    if (graph.counted && graph.bytes > 0) captured[rows] = true;
  }
  for (int rows = 1; rows <= FLYX_MAX_WIDE_ROWS; ++rows) {
    if (eligible[rows]) out.graph_widths[out.n_graph_widths++] = rows;
    if (captured[rows]) out.captured_graph_widths[out.n_captured_graph_widths++] = rows;
  }
}

void report_measurement_widths(flyx_bmodel* m, flyx_backend_abilities& out) {
  const int limit = out.prefill_launch_rows;
  if (limit <= 0) return;
  flyx_startup_switch_info switches{};
  report_stage_ranges(m, &switches);
  auto* end = out.prefill_widths;
  auto add = [&](int rows) {
    if (rows > 0 && rows <= limit && end != std::end(out.prefill_widths) &&
        std::find(out.prefill_widths, end, rows) == end) *end++ = rows;
  };
  add(limit);
  for (int64_t rows = 1; rows <= limit; rows *= 2) add(int(rows));
  // Short passes can use a round kernel even if no graph was lowered for that width.
  for (int rows = 1; rows <= FLYX_MAX_ROWS; ++rows) add(rows);
  for (int i = 0; i < switches.n_stage_ranges; ++i) {
    const auto& range = switches.stage_ranges[i];
    add(range.row_lo);
    add(range.row_hi);
  }
  for (int i = 0; i < out.n_graph_widths; ++i) add(out.graph_widths[i]);
  std::sort(out.prefill_widths, end);
  out.n_prefill_widths = int32_t(end - out.prefill_widths);
}

}  // namespace

int backend_abilities(flyx_bmodel* m, flyx_backend_abilities* out) try {
  if (!m || !out) return fail("backend_abilities: null argument");
  *out = {};
  if (m->can_place_dense_layers)
    out->dense_layer = {1, FLYX_PLACEMENT_LAYER_SUFFIX, 0, FLYX_PLACEMENT_NONE, FLYX_PATH_LAYER_RING};
  if (m->can_place_experts)
    out->routed_expert = {1, FLYX_PLACEMENT_EXPERT, 0, FLYX_PLACEMENT_NONE, 0};
  if (m->can_place_embed)
    out->embed = {1, FLYX_PLACEMENT_TABLE, 0, FLYX_PLACEMENT_NONE, FLYX_PATH_GPU_READS_RAM};
  const int cold = loaded_cold_path(m);
  if (cold == FLYX_PROGRAM_COLD_GPU_READS_RAM) out->routed_expert.nonresident_paths = FLYX_PATH_GPU_READS_RAM;
  if (cold == FLYX_PROGRAM_COLD_GPU_AND_CPU) out->routed_expert.nonresident_paths = FLYX_PATH_GPU_AND_CPU;
  if (cold == FLYX_PROGRAM_COLD_CPU) out->routed_expert.nonresident_paths = FLYX_PATH_CPU;
  if (m->offload && m->offload->maps_experts()) {
    flyx_residency_cost cost{};
    // A busy request can defer the change (1), while 2 means this load can never make it.
    const int rc = m->offload->set_expert_residency(m, -1, &cost);
    if (rc == 0 || rc == 1) {
      out->routed_expert.can_move_at_runtime = 1;
      out->routed_expert.move_granularity = FLYX_PLACEMENT_EXPERT_PAGE;
      out->routed_expert_page_bytes = vmm_granularity();
      out->per_layer_expert_counts = 1;  // set_expert_residency_layers: each layer's own count
      for (const auto& layer : collect_target_layers(m)) {
        for (int block : layer) {
          const auto* moe = std::get_if<MoeBlock>(&m->blocks[size_t(block)]);
          if (moe && !moe->mapped) out->whole_layer_experts_fixed = 1;
        }
      }
    }
  }
  report_prefill_widths(m, *out);
  report_graph_widths(m, *out);
  report_measurement_widths(m, *out);
  return 0;
} catch (const std::exception& e) {
  return fail(e.what());
}

namespace {

void report_stage_ranges(flyx_bmodel* m, flyx_startup_switch_info* out) {
  out->attn_decode_max_rows = FLYX_MAX_ROWS;
  out->moe_prefill_min_rows = query_moe_switch_rows(m);
  auto push_range = [&](const char* sid, const char* kname, int32_t lo, int32_t hi) {
    hi = std::min(hi, m->prefill_launch_rows);
    if (lo > hi) return;
    if (size_t(out->n_stage_ranges) >= std::size(out->stage_ranges)) return;
    for (int32_t i = 0; i < out->n_stage_ranges; ++i) {
      if (std::strcmp(out->stage_ranges[i].stage_id, sid) == 0 &&
          std::strcmp(out->stage_ranges[i].kernel_name, kname) == 0 &&
          out->stage_ranges[i].row_lo == lo && out->stage_ranges[i].row_hi == hi) {
        return;
      }
    }
    auto& sr = out->stage_ranges[out->n_stage_ranges++];
    std::snprintf(sr.stage_id, sizeof(sr.stage_id), "%s", sid);
    std::snprintf(sr.kernel_name, sizeof(sr.kernel_name), "%s", kname);
    sr.row_lo = lo;
    sr.row_hi = hi;
  };
  const int32_t kInf = std::numeric_limits<int32_t>::max();
  bool has_gdn = false;
  for (const Block& b : m->blocks) {
    if (const auto* g = std::get_if<GdnBlock>(&b)) {
      has_gdn = true;
      int round_max = 0;
      if (m->opt.fusion) {
        const auto& dims = g->gd;
        const size_t stride = size_t(dims.nv) * dims.dv * dims.dk;
        const Launch launch{nullptr, nullptr, &m->opt.kernels};
        for (int rows = 1; rows <= FLYX_MAX_ROWS; ++rows)
          if (gdn_round_fits(dims, rows, nullptr, stride, launch, g->w_out.q8_inputs())) round_max = rows;
      }
      out->gdn_round_max_rows = std::max(out->gdn_round_max_rows, round_max);
      push_range("gdn_qkv", "cuda_gdn_qkv", 1, FLYX_MAX_ROWS);
      push_range("gdn_qkv", "cuda_gdn_qkv_prefill", FLYX_MAX_ROWS + 1, kInf);
      if (round_max > 0) {
        push_range("gdn_round", "cuda_gdn_round", 1, round_max);
        push_range("gdn_conv", "cuda_gdn_conv", round_max + 1, kInf);
        push_range("gdn_recur", "cuda_gdn_recur", round_max + 1, 27);
        push_range("gdn_recur", "cuda_gdn_recur_step2", 28, kInf);
      } else {
        push_range("gdn_conv", "cuda_gdn_conv", 1, kInf);
        push_range("gdn_recur", "cuda_gdn_recur", 1, 27);
        push_range("gdn_recur", "cuda_gdn_recur_step2", 28, kInf);
      }
      push_range("gdn_o", "cuda_gdn_o", 1, 11);
      push_range("gdn_o", "cuda_gdn_o_step2", 12, kInf);
    } else if (const auto* a = std::get_if<AttnBlock>(&b)) {
      push_range("attn_qkv", "cuda_attn_qkv", 1, FLYX_MAX_ROWS);
      push_range("attn_qkv", "cuda_attn_qkv_prefill", FLYX_MAX_ROWS + 1, kInf);
      auto push_attn_gpu = [&](const char* kdec, const char* kpre) {
        const bool is_fp8 =
            a->kv >= 0 && size_t(a->kv) < m->states.kv.size() && m->states.kv[a->kv].fp8;
        if (is_fp8 && a->nkv > 0 && (a->nh / a->nkv) <= 8 && out->attn_decode_max_rows >= 13) {
          push_range("attn_gpu", kdec, 1, 4);
          push_range("attn_gpu", "cuda_attn_gpu_decode_w6_2", 5, 6);
          push_range("attn_gpu", "cuda_attn_gpu_decode_lb2", 7, 8);
          push_range("attn_gpu", "cuda_attn_gpu_decode_mid", 9, 12);
          push_range("attn_gpu", "cuda_attn_gpu_decode_hi", 13, out->attn_decode_max_rows);
        } else {
          push_range("attn_gpu", kdec, 1, out->attn_decode_max_rows);
        }
        bool pushed_flash_gqa = false;
        if (is_fp8 && !a->sinks) {
          const int sku = m->opt.kernels.tuning;
          for (const auto& r : tables::kFlashGqa) {
            if (r.sku == sku && r.nh == a->nh && r.nkv == a->nkv && r.hd == a->hd) {
              const int32_t lo = (std::max)(int32_t(out->attn_decode_max_rows + 1), int32_t(r.row_min));
              const int32_t hi = r.row_max >= 1000000 ? kInf : int32_t(r.row_max);
              if (lo <= hi) {
                push_range("attn_gpu", kpre, lo, hi);
                pushed_flash_gqa = true;
              }
            }
          }
        }
        if (!pushed_flash_gqa) push_range("attn_gpu", kpre, out->attn_decode_max_rows + 1, kInf);
      };
      if (a->index_state >= 0) {
        push_range("qsa_index", "cuda_qsa_index", 1, kInf);
        push_attn_gpu("cuda_attn_gpu_decode", "cuda_attn_gpu_prefill");
        push_attn_gpu("cuda_qsa_attn_gpu_decode", "cuda_qsa_attn_gpu_prefill");
      } else {
        push_attn_gpu("cuda_attn_gpu_decode", "cuda_attn_gpu_prefill");
      }
      push_range("attn_o", "cuda_attn_o", 1, kInf);
    } else if (std::holds_alternative<RelAttnBlock>(b)) {
      push_range("attn_qkv", "cuda_attn_qkv", 1, kInf);
      push_range("attn_gpu", "cuda_attn_gpu_decode", 1, out->attn_decode_max_rows);
      push_range("attn_gpu", "cuda_attn_gpu_prefill", out->attn_decode_max_rows + 1, kInf);
      push_range("attn_o", "cuda_attn_o", 1, kInf);
    } else if (const auto* f = std::get_if<MoeBlock>(&b)) {
      const int32_t msw = out->moe_prefill_min_rows > 1 ? out->moe_prefill_min_rows : (FLYX_MAX_ROWS + 1);
      push_range("moe_router", "cuda_moe_router_decode", 1, msw - 1);
      push_range("moe_router", "cuda_moe_router_prefill", msw, kInf);
      push_range("moe_gpu", "cuda_moe_gpu_decode", 1, msw - 1);
      push_range("moe_gpu", "cuda_moe_gpu_prefill", msw, kInf);
      push_range("moe_gpu_act", "cuda_moe_gpu_act", 1, kInf);
      if (f->shared_inter > 0) push_range("moe_shared", "cuda_moe_shared", 1, kInf);
      push_range("moe_merge", "cuda_moe_merge", 1, kInf);
    } else if (std::holds_alternative<MlpBlock>(b)) {
      push_range("ffn", "cuda_ffn_glu", 1, 1);
      push_range("ffn", "cuda_ffn_round8", 2, 8);
      push_range("ffn", "cuda_ffn_round16", 9, FLYX_MAX_ROWS);
      push_range("ffn", "cuda_ffn", FLYX_MAX_ROWS + 1, kInf);
    } else if (std::holds_alternative<HcBlock>(b)) {
      push_range("hc_mix", "cuda_hc_mix", 1, kInf);
      push_range("hc_scatter", "cuda_hc_scatter", 1, kInf);
    } else if (std::holds_alternative<PleBlock>(b)) {
      push_range("ple", "cuda_ple", 1, kInf);
    }
  }
  if (!has_gdn) out->gdn_round_max_rows = sm90_or_newer() ? 3 : 0;
}

}  // namespace

int startup_query_switches(flyx_bmodel* m, flyx_startup_switch_info* out) {
  if (!m || !out) return fail("startup_query_switches: null argument");
  *out = {};
  report_stage_ranges(m, out);
  // The ABI's legacy switch field also describes the device on models with no GDN layers. Stage ranges above
  // are restricted to the kernels that the opened model can use.
  if (m->states.gdn.empty()) out->gdn_round_max_rows = sm90_or_newer() ? 8 : 0;
  int dev = 0;
  cudaDeviceProp prop{};
  if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
      prop.l2CacheSize > 0) {
    out->gpu_l2_cache_bytes = uint64_t(prop.l2CacheSize);
  }
  out->cpu_l3_cache_bytes = query_cpu_l3_cache_bytes();

  // The legacy probe result has a smaller graph array than the abilities query.
  flyx_backend_abilities abilities{};
  report_graph_widths(m, abilities);
  out->n_graph_widths = std::min<int32_t>(abilities.n_graph_widths, int32_t(std::size(out->graph_widths)));
  std::copy_n(abilities.graph_widths, out->n_graph_widths, out->graph_widths);
  return 0;
}

int startup_measure_event_overhead(int32_t repeats, flyx_startup_point_result* out) {
  if (!out) return fail("startup_measure_event_overhead: null output");
  *out = {};
  if (device_lost()) return fail_device_lost();
  const int n = std::max<int>(50, repeats);
  cudaStream_t st = nullptr;
  cudaEvent_t t0 = nullptr, t1 = nullptr;
  struct Guard {
    cudaStream_t& st;
    cudaEvent_t& t0;
    cudaEvent_t& t1;
    ~Guard() {
      if (st && !device_lost()) (void)cudaStreamSynchronize(st);
      if (t0) cudaEventDestroy(t0);
      if (t1) cudaEventDestroy(t1);
      if (st) cudaStreamDestroy(st);
    }
  } guard{st, t0, t1};
  try {
    CK(create_stream_flags(&st, cudaStreamNonBlocking));
    CK(create_event_flags(&t0, cudaEventDefault));
    CK(create_event_flags(&t1, cudaEventDefault));
    for (int w = 0; w < 4; ++w) {
      CK(cudaEventRecord(t0, st));
      CK(cudaEventRecord(t1, st));
      CK(cudaEventSynchronize(t1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, t0, t1));
    }
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0.0;
    for (int i = 0; i < n; ++i) {
      CK(cudaEventRecord(t0, st));
      CK(cudaEventRecord(t1, st));
      CK(cudaEventSynchronize(t1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, t0, t1));
      const double dt = std::max(0.0, double(ms));
      min_ms = std::min(min_ms, dt);
      max_ms = std::max(max_ms, dt);
    }
    out->ok = 1;
    out->min_ms = min_ms;
    out->max_ms = max_ms;
    out->sample_count = n;
    return 0;
  } catch (const std::exception& e) {
    copy_err(out->error, e.what());
    return fail_exception(e, "startup_measure_event_overhead: ");
  }
}

int startup_measure_pcie(int32_t direction, int32_t pinned, uint64_t bytes, int32_t repeats,
                         flyx_startup_point_result* out) {
  if (!out) return fail("startup_measure_pcie: null output");
  *out = {};
  if (bytes == 0 || (direction != 0 && direction != 1) || (pinned != 0 && pinned != 1)) {
    copy_err(out->error, "startup_measure_pcie: invalid argument");
    return fail(out->error);
  }
  if (device_lost()) return fail_device_lost();
  const int n = std::max<int>(3, repeats);

  void* dev = nullptr;
  void* pin_host = nullptr;
  cudaStream_t st = nullptr;
  cudaEvent_t t0 = nullptr, t1 = nullptr;
  struct Guard {
    void*& dev;
    void*& pin_host;
    cudaStream_t& st;
    cudaEvent_t& t0;
    cudaEvent_t& t1;
    ~Guard() {
      if (st && !device_lost()) (void)cudaStreamSynchronize(st);
      if (t0) cudaEventDestroy(t0);
      if (t1) cudaEventDestroy(t1);
      if (st) cudaStreamDestroy(st);
      if (dev) cudaFree(dev);
      if (pin_host) cudaFreeHost(pin_host);
    }
  } guard{dev, pin_host, st, t0, t1};

  try {
    device_room(size_t(bytes), device_reserve_floor());
    dev = device_malloc(size_t(bytes));
    CK(create_stream_flags(&st, cudaStreamNonBlocking));
    CK(create_event_flags(&t0, cudaEventDefault));
    CK(create_event_flags(&t1, cudaEventDefault));
    CK(cudaMemsetAsync(dev, 0x3c, size_t(bytes), st));

    std::vector<uint8_t> page_host;
    void* host_ptr = nullptr;
    std::unique_ptr<GateHandle> gate;
    if (pinned) {
      CK(cudaHostAlloc(&pin_host, size_t(bytes), cudaHostAllocDefault));
      std::memset(pin_host, 0x5a, size_t(bytes));
      host_ptr = pin_host;
      gate = std::make_unique<GateHandle>();
      gate->alloc();
    } else {
      page_host.assign(size_t(bytes), 0x5a);
      host_ptr = page_host.data();
    }

    const cudaMemcpyKind kind = (direction == 0) ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
    void* dst = (direction == 0) ? dev : host_ptr;
    const void* src = (direction == 0) ? host_ptr : dev;
    CK(cudaStreamSynchronize(st));

    auto run_once = [&]() -> double {
      if (pinned) {
        // Host-gated timing isolates DMA duration from host launch latency. Pageable transfers cannot use a
        // stream-spinning gate because CUDA's driver synchronizes on the CPU inside cudaMemcpyAsync.
        GateOpen opener{gate->host};
        *gate->host = 0;
        strata_probe_gate(gate->dev, st);
        CK(cudaGetLastError());
        CK(cudaEventRecord(t0, st));
        CK(cudaMemcpyAsync(dst, src, size_t(bytes), kind, st));
        CK(cudaEventRecord(t1, st));
        *gate->host = 1;
        CK(cudaEventSynchronize(t1));
      } else {
        CK(cudaStreamSynchronize(st));
        CK(cudaEventRecord(t0, st));
        CK(cudaMemcpyAsync(dst, src, size_t(bytes), kind, st));
        CK(cudaEventRecord(t1, st));
        CK(cudaEventSynchronize(t1));
      }
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, t0, t1));
      return std::max(1e-5, double(ms));
    };

    (void)run_once();  // 1 warmup pass
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0.0;
    for (int i = 0; i < n; ++i) {
      const double dt = run_once();
      min_ms = std::min(min_ms, dt);
      max_ms = std::max(max_ms, dt);
    }
    out->ok = 1;
    out->min_ms = min_ms;
    out->max_ms = max_ms;
    out->sample_count = n;
    return 0;
  } catch (const OutOfDeviceMemory& e) {
    out->vram_skipped = 1;
    copy_err(out->error, e.what());
    return 0;
  } catch (const std::exception& e) {
    copy_err(out->error, e.what());
    return fail_exception(e, "startup_measure_pcie: ");
  }
}

namespace {

// Item (e): a decode GPU expert scope must time compute on device-resident operands. When a mapped MoE layer keeps
// no expert on the device, the probe stages top_k experts' exact-format operands into a temporary device buffer and
// swaps the block's ExpertMats to it for its samples, then restores the block and frees the buffer. The staged
// copies come from the layer's own mapped planes: slot-major planes keep slots [0, staged) contiguous, so plain
// device-to-device copies stage every format the backend serves (packed GGML blocks, NVFP4 planes, bf16 rows,
// per-expert gains) with its exact shape. No magic constants, no model names, no host-operand fallback: geometry
// the staging does not understand is refused, and a genuinely failed allocation throws OutOfDeviceMemory (the
// probe's vram_skipped path reports it).
struct AllColdDecodeStaging {
  MoeBlock* block = nullptr;
  ExpertMat saved_gate{};
  ExpertMat saved_up{};
  ExpertMat saved_down{};
  void* scratch = nullptr;
  AllColdDecodeStaging() = default;
  AllColdDecodeStaging(const AllColdDecodeStaging&) = delete;
  AllColdDecodeStaging& operator=(const AllColdDecodeStaging&) = delete;
  ~AllColdDecodeStaging() {
    if (block) {
      block->gate_up = saved_gate;
      block->up = saved_up;
      block->down = saved_down;
    }
    if (scratch) cudaFree(scratch);
  }
};

// Stage `staged` experts' operands of an all-cold mapped MoE layer into one temporary device buffer, point the
// block's ExpertMats at the staged copies, and arm `out` to restore the block and free the buffer at scope exit.
// The probe routes the caller builds over [0, staged) then index only the staged device buffer: no kernel the probe
// runs can reach the layer's mapped (host) pages. Returns false (nothing staged, nothing swapped) where the layer
// is not a fully mapped MoE layer of one consistent expert count; throws OutOfDeviceMemory where the scratch
// genuinely does not fit. Staging copies run on `stream` ahead of the timed kernels, so PCIe time is not measured;
// PCIe bytes stay billed exactly once, in moe_cold_h2d.
bool stage_all_cold_decode_operands(MoeBlock& block, int staged, cudaStream_t stream, AllColdDecodeStaging& out) {
  const MappedExpertPair* mapped = block.mapped;
  if (!mapped || !mapped->resident || staged <= 0 || staged > block.n_experts) return false;
  if (mapped->gate.mat.n_experts != block.n_experts || mapped->down.mat.n_experts != block.n_experts) return false;
  if (mapped->separate && mapped->up.mat.n_experts != block.n_experts) return false;
  // Make lazily mapped host pages readable before the staging copies.
  mapped->owner->read_in_place(*mapped);
  const size_t gate_bytes = mapped->gate.gather_bytes(staged);
  const size_t up_bytes = mapped->separate ? mapped->up.gather_bytes(staged) : 0;
  const size_t down_bytes = mapped->down.gather_bytes(staged);
  size_t bytes = size_add(gate_bytes, size_add(up_bytes, down_bytes));
  device_room(bytes, device_reserve_floor());
  uint8_t* const scratch = static_cast<uint8_t*>(device_malloc(bytes));
  out.scratch = scratch;  // the guard frees the buffer even if a copy below throws
  // Stage one projection's first `staged` experts contiguously: slot-major planes keep slots [0, staged) in one
  // run, so plain device-to-device copies stage the exact format and shape with no gather kernel. Mirrors
  // MappedExpertPair::Projection::copies' plane layout (payload, scales, E8M0 exponents, per-expert gains), whose
  // gather_bytes sizes this buffer.
  auto stage_projection = [&](const MappedExpertPair::Projection& proto, const ExpertMat& src, uint8_t* buf,
                              ExpertMat& dst) -> bool {
    const int n = src.n_experts;
    if (n <= 0) return false;
    const int payload_planes = (src.w != nullptr) + (src.q != nullptr) + (src.blk.data != nullptr);
    if (payload_planes != 1 || proto.payload == 0 || proto.payload % size_t(n) != 0) return false;
    const int scale_planes = (src.s != nullptr) + (src.blk.scales != nullptr);
    if (scale_planes > 1 || (scale_planes == 0 && proto.scales != 0) ||
        (scale_planes == 1 && (proto.scales == 0 || proto.scales % size_t(n) != 0)))
      return false;
    if ((src.blk.e8 != nullptr) != (proto.e8 != 0)) return false;
    if (src.blk.e8 && proto.e8 % size_t(n) != 0) return false;
    const void* payload_src = src.w ? (const void*)src.w : src.q ? (const void*)src.q : (const void*)src.blk.data;
    const void* scales_src = src.s ? (const void*)src.s : (const void*)src.blk.scales;
    const size_t payload_per = proto.payload / size_t(n);
    const size_t scales_per = scale_planes ? proto.scales / size_t(n) : 0;
    const size_t e8_per = src.blk.e8 ? proto.e8 / size_t(n) : 0;
    const size_t scales_at = checkpoint_align(size_mul(size_t(staged), payload_per));
    const size_t e8_at = scales_at + checkpoint_align(size_mul(size_t(staged), scales_per));
    const size_t gains_at = e8_at + checkpoint_align(size_mul(size_t(staged), e8_per));
    CK(cudaMemcpyAsync(buf, payload_src, size_mul(size_t(staged), payload_per), cudaMemcpyDeviceToDevice, stream));
    if (scales_src)
      CK(cudaMemcpyAsync(buf + scales_at, scales_src, size_mul(size_t(staged), scales_per),
                         cudaMemcpyDeviceToDevice, stream));
    if (src.blk.e8)
      CK(cudaMemcpyAsync(buf + e8_at, src.blk.e8, size_mul(size_t(staged), e8_per), cudaMemcpyDeviceToDevice,
                         stream));
    if (src.rs)
      CK(cudaMemcpyAsync(buf + gains_at, src.rs, size_mul(size_t(staged), sizeof(float)), cudaMemcpyDeviceToDevice,
                         stream));
    dst = src;
    dst.n_experts = staged;
    if (dst.w) dst.w = reinterpret_cast<const bf16*>(buf);
    if (dst.q) dst.q = buf;
    if (dst.blk.data) {
      dst.blk.data = buf;
      dst.blk.rows = staged * dst.N;
    }
    if (dst.s) dst.s = buf + scales_at;
    if (dst.blk.scales) dst.blk.scales = reinterpret_cast<const uint16_t*>(buf + scales_at);
    if (dst.blk.e8) dst.blk.e8 = buf + e8_at;
    if (dst.rs) dst.rs = reinterpret_cast<const float*>(buf + gains_at);
    return true;
  };
  // Arm the guard before swapping: a throw below still restores the block.
  out.block = &block;
  out.saved_gate = block.gate_up;
  out.saved_up = block.up;
  out.saved_down = block.down;
  uint8_t* cursor = scratch;
  ExpertMat staged_gate{}, staged_up{}, staged_down{};
  if (!stage_projection(mapped->gate, block.gate_up, cursor, staged_gate)) return false;
  cursor += gate_bytes;
  if (mapped->separate) {
    if (!stage_projection(mapped->up, block.up, cursor, staged_up)) return false;
    cursor += up_bytes;
  }
  if (!stage_projection(mapped->down, block.down, cursor, staged_down)) return false;
  block.gate_up = staged_gate;
  if (mapped->separate) block.up = staged_up;
  block.down = staged_down;
  return true;
}

}  // namespace

int startup_measure_clocked_stages(flyx_bmodel* m, const flyx_startup_stage_req* req, flyx_startup_stages_result* out,
                                   flyx_startup_clock_report* clocks, flyx_startup_clock_sample_fn record,
                                   void* clock_context) {
  if (!m || !req || !out) return fail("startup_measure_stages: null argument");
  if (clocks) *clocks = {clocks->steady, 0, 0};
  if (req->force_round < 0) return startup_measure_pass_work(m, *req, *out, record, clock_context);
  *out = {};
  if (device_lost()) return fail_device_lost();
  if (req->block_index < 0 || size_t(req->block_index) >= m->blocks.size() || req->rows <= 0 ||
      req->context_pos < 0) {
    copy_err(out->error, "startup_measure_stages: invalid block_index/rows/context_pos");
    return fail(out->error);
  }
  const int R = req->rows;
  const int ctx = req->context_pos;
  const int n = std::max<int>(3, req->repeats);
  const bool is_fused_batch = (req->force_round == 2) && (R <= FLYX_MAX_ROWS);
  const bool is_round = (req->force_round != 0) && (R <= FLYX_MAX_ROWS);
  if ((!is_round && R > m->prefill_launch_rows) || int64_t(ctx) + R + FLYX_MAX_ROWS > INT_MAX) {
    copy_err(out->error, "startup_measure_stages: rows or context exceed CUDA launch limits");
    return fail(out->error);
  }
  const int moe_switch = query_moe_switch_rows(m);
  const Block& blk = m->blocks[size_t(req->block_index)];
  const int probe_ctx = std::max({1, req->probe_max_ctx, ctx + R + FLYX_MAX_ROWS});

  try {
    flyx_seq s{};
    s.m = m;
    CK(create_stream_flags(&s.st, cudaStreamNonBlocking));
    flyx_plan dummy_plan{};
    dummy_plan.m = m;
    dummy_plan.phase = is_round ? FLYX_PHASE_ROUND : FLYX_PHASE_PREFILL;
    dummy_plan.max_rows = R;
    struct PrefillScratch {
      flyx_seq& seq;
      flyx_plan& plan;
      std::unique_lock<std::mutex> shared;
      ~PrefillScratch() {
        if (shared.owns_lock() || plan.owned_prefill_alloc) cudaStreamSynchronize(seq.st);
        if (plan.owned_prefill_alloc) free_prefill_buffers(plan.m, &plan);
      }
    } prefill_scratch{s, dummy_plan, std::unique_lock<std::mutex>(m->prefill_mu, std::defer_lock)};
    s.max_ctx = probe_ctx;
    s.cap = probe_ctx;
    s.position = ctx;
    s.rows_cap = R;
    s.pass_cap = R;
    s.device_positions = probe_ctx;
    s.ld_proj = m->need.proj;
    s.ld_act = m->need.act;
    s.ld_feats = m->need.feats;
    s.ld_ckv = m->need.ckv;
    s.P = s.alloc<DevParams>(1);
    s.P_shift = s.alloc<DevParams>(1);
    if (m->offload && m->offload->experts()) s.route_error = s.alloc<int>(1);
    DevParams hp{};
    hp.position = ctx;
    hp.anchor = 0;
    hp.round = is_round ? 1 : 0;
    CK(cudaMemcpyAsync(s.P, &hp, sizeof(DevParams), cudaMemcpyHostToDevice, s.st));

    s.gdn.resize(m->states.gdn.size());
    s.sconv.resize(m->states.sconv.size());
    s.index_bufs.resize(m->states.index.size());
    s.kv.resize(m->states.kv.size());

    if (const auto* g = std::get_if<GdnBlock>(&blk)) {
      alloc_probe_gdn(s, m, g->state);
    } else if (const auto* a = std::get_if<AttnBlock>(&blk)) {
      alloc_probe_kv(s, m, a->kv, probe_ctx);
      alloc_probe_index(s, m, *a, probe_ctx);
    } else if (const auto* r = std::get_if<RelAttnBlock>(&blk)) {
      alloc_probe_kv(s, m, r->kv, probe_ctx);
      alloc_probe_sconv(s, m, r->sconv);
      if (is_round && m->opt.kernels.side_kv) create_side(&s.side);
    } else if (const auto* f = std::get_if<MoeBlock>(&blk)) {
      if (f->sconv >= 0) alloc_probe_sconv(s, m, f->sconv);
    } else if (const auto* p = std::get_if<PleBlock>(&blk)) {
      alloc_probe_ple(s, m, *p);
    }
    if (m->startup_cold_probes && is_round && !s.side.st) create_side(&s.side);
    out->crossed_kv_boundary = 0;

    RowBufs round_bufs{};
    RowBufs* use_bufs = nullptr;
    auto& shared_prefill = prefill_scratch.shared;
    if (is_round) {
      round_bufs = alloc_probe_round_rows(m, R, &s);
      round_bufs.post_out = nullptr;  // flush shortconv inline inside the timed block
      use_bufs = &round_bufs;
    } else {
      {
        std::lock_guard<std::mutex> lock(m->lent_pages.mu);
        if (m->lent_pages.on) {
          copy_err(out->error, "startup_measure_stages: prefill loan in progress");
          return fail(out->error);
        }
      }
      shared_prefill.lock();
      if (m->prefill_rows >= R && !m->prefill_lm_active && !m->prefill_owner && !m->prefill_dirty) {
        if (m->prefill_ev) CK(cudaStreamWaitEvent(s.st, m->prefill_ev, 0));
        use_bufs = &m->prefill_bufs;
      } else {
        shared_prefill.unlock();
        // Never resize the live slab: a sequence can own its backing pages.
        const int rc = alloc_prefill_buffers(m, &dummy_plan, R);
        if (rc != 0) {
          out->vram_skipped = rc == FLYX_ERR_OOM;
          copy_err(out->error, g_error);
          return out->vram_skipped ? 0 : rc;
        }
        use_bufs = &dummy_plan.owned_prefill_bufs;
      }
    }

    RowView rv = rows_of(&s, use_bufs);
    rv.L.st = s.st;
    rv.L.side = s.side.st ? &s.side : nullptr;
    rv.L.round_rows = m->startup_cold_probes && is_round;
    {
      // Initialize probe inputs directly on the device to avoid multi-hundred-MB
      // host allocations and PCIe transfers per wide startup probe.
      // 0x3d3d3d3d is ~0.0462f (normal finite float32).
      if (rv.b.tokens) CK(cudaMemsetAsync(rv.b.tokens, 0, size_t(R) * sizeof(int), s.st));
      if (rv.b.x && m->hidden > 0) {
        CK(cudaMemsetAsync(rv.b.x, 0x3d, size_t(R) * size_t(m->hidden) * sizeof(float), s.st));
      }
      if (rv.b.hc_wide && m->need.hc_streams > 0 && m->hidden > 0) {
        CK(cudaMemsetAsync(rv.b.hc_wide, 0x3d,
                           size_t(R) * size_t(m->need.hc_streams) * size_t(m->hidden) * sizeof(float), s.st));
      }
      CK(cudaStreamSynchronize(s.st));
    }

    const flyx_node node{FLYX_NODE_RUN, req->block_index, 0, 0};
    const bool wide = is_round && R > FLYX_MAX_ROWS;
    const bool wide_hc = wide && std::holds_alternative<HcBlock>(blk);
    const RegionImpl* resolved = (wide && !wide_hc) ? &kGeneric : resolve(m, node, &blk, R);
    const RegionImpl* impl = req->fused ? resolved : &kGeneric;
    if (!impl || !impl->fn) {
      copy_err(out->error, "startup_measure_stages: block not resolved");
      return fail(out->error);
    }

    std::optional<flyx_seq> s2_opt;
    struct S2Guard {
      std::optional<flyx_seq>& s2;
      ~S2Guard() {
        if (s2.has_value()) s2->st = nullptr;
      }
    } s2_guard{s2_opt};
    const bool use_batch_block =
        is_fused_batch && m->need.hc_streams == 0 && R >= 2 && req->bypass_cold_cpu != 2 && req->bypass_cold_cpu != 3 &&
        req->bypass_cold_cpu < 10 &&
        (std::holds_alternative<GdnBlock>(blk) ||
         (std::holds_alternative<AttnBlock>(blk) && std::get<AttnBlock>(blk).index_state < 0 &&
          !std::get<AttnBlock>(blk).sinks && !std::get<AttnBlock>(blk).window));
    if (use_batch_block) {
      s2_opt.emplace();
      flyx_seq& s2 = *s2_opt;
      s2.m = m;
      s2.st = s.st;
      s2.max_ctx = probe_ctx;
      s2.cap = probe_ctx;
      s2.position = ctx;
      s2.rows_cap = R;
      s2.pass_cap = R;
      s2.device_positions = probe_ctx;
      s2.ld_proj = m->need.proj;
      s2.ld_act = m->need.act;
      s2.ld_feats = m->need.feats;
      s2.ld_ckv = m->need.ckv;
      s2.P = s2.alloc<DevParams>(1);
      CK(cudaMemcpyAsync(s2.P, &hp, sizeof(DevParams), cudaMemcpyHostToDevice, s.st));
      s2.gdn.resize(m->states.gdn.size());
      s2.sconv.resize(m->states.sconv.size());
      s2.index_bufs.resize(m->states.index.size());
      s2.kv.resize(m->states.kv.size());
      if (const auto* g = std::get_if<GdnBlock>(&blk)) {
        alloc_probe_gdn(s2, m, g->state);
      } else if (const auto* a = std::get_if<AttnBlock>(&blk)) {
        alloc_probe_kv(s2, m, a->kv, probe_ctx);
      }
    }

    StageCollector collector;
    GateHandle gate;
    gate.alloc();
    cudaEvent_t block_begin = nullptr, stage_end = nullptr, block_end = nullptr;
    struct EvGuard {
      cudaEvent_t& a;
      cudaEvent_t& b;
      cudaEvent_t& c;
      ~EvGuard() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
        if (c) cudaEventDestroy(c);
      }
    } ev_guard{block_begin, stage_end, block_end};
    CK(create_event_flags(&block_begin, cudaEventDefault));
    CK(create_event_flags(&stage_end, cudaEventDefault));
    CK(create_event_flags(&block_end, cudaEventDefault));

    struct HeldProbeProjections {
      ExpertAddressSpace* owner = nullptr;
      ~HeldProbeProjections() {
        try {
          if (owner) owner->release_prefill();
        } catch (...) {
        }
      }
    } held_probe;
    // A staged prompt copies each host plane into device slots once. Keep those same slots across the probe's
    // samples so the GPU stage measures the prompt's staged GEMMs. The plan bills the copies independently.
    // Item (e): an all-cold decode scope's staged device operands below live until the function returns, so every
    // timed sample measures device-resident GEMMs; the guard restores the block and frees the buffer at scope exit.
    AllColdDecodeStaging all_cold_staging;
    const int* device_routes = nullptr;
    const int probe_k = req->bypass_cold_cpu >= 10 ? req->bypass_cold_cpu - 10 : 0;
    if (req->bypass_cold_cpu == 1 || probe_k > 0) {
      const auto* mf = std::get_if<MoeBlock>(&blk);
      if (mf && mf->mapped && mf->mapped->resident && mf->top_k > 0 && mf->n_experts > 0) {
        std::vector<uint8_t> on_device(size_t(mf->n_experts));
        CK(cudaMemcpy(on_device.data(), mf->mapped->resident, on_device.size(), cudaMemcpyDeviceToHost));
        const bool no_resident = std::none_of(on_device.begin(), on_device.end(), [](uint8_t hot) { return hot; });
        if (!is_round && probe_k == 0 && mf->mapped->stage_min_rows < INT_MAX &&
            (R >= mf->mapped->stage_min_rows || no_resident) && m->offload) {
          const int staged_rows = std::max(R, mf->mapped->stage_min_rows);
          const auto plan = m->offload->cold_executor().plan_work({CpuWorkKind::cold_expert, mf, staged_rows, true});
          if (plan.supported && plan.read_mapped_pages && plan.stage_mapped_prefill &&
              mf->mapped->owner->hold_prefill(*mf, s.st)) {
            held_probe.owner = mf->mapped->owner;
          }
        }
        const int top_k = probe_k > 0 ? std::min(probe_k, mf->top_k) : mf->top_k;
        std::vector<int> routes;
        if (is_round && no_resident) {
          // Item (e): every expert of this layer/format is cold on host. Time the decode GEMMs on staged
          // device-resident operands of this exact format and shape, never on host pages in place over PCIe (whose
          // bytes moe_cold_h2d already bills once). Refuse the scope when staging genuinely fails.
          MoeBlock* staged_block = std::get_if<MoeBlock>(&m->blocks[size_t(req->block_index)]);
          const int staged = std::min(top_k, mf->n_experts);
          if (!staged_block || staged_block != mf ||
              !stage_all_cold_decode_operands(*staged_block, staged, s.st, all_cold_staging)) {
            copy_err(out->error, "startup_measure_stages: all-cold decode probe cannot stage device operands");
            return 0;
          }
          const std::vector<uint8_t> staged_hot(size_t(staged), uint8_t(1));
          routes = probe_routes(staged_hot, R, top_k, true);
          if (routes.empty()) {
            copy_err(out->error, "startup_measure_stages: all-cold decode probe staged no device routes");
            return 0;
          }
        } else {
          routes = probe_routes(on_device, R, top_k, held_probe.owner != nullptr);
          if (routes.empty() && !is_round && probe_k == 0) {
            copy_err(out->error, "startup_measure_stages: no device-backed expert operands for the GPU probe");
            return 0;
          }
        }
        if (!routes.empty()) {
          int* dev_routes = s.alloc<int>(routes.size());
          CK(cudaMemcpyAsync(dev_routes, routes.data(), routes.size() * sizeof(int), cudaMemcpyHostToDevice, s.st));
          CK(cudaStreamSynchronize(s.st));
          device_routes = dev_routes;
        }
      }
    }

    auto run_block = [&](bool with_probe) {
      if (req->bypass_cold_cpu == 2) {
        const auto* mf = std::get_if<MoeBlock>(&blk);
        if (!mf || !rv.b.moe_sc.down_buf || !rv.b.moe_w || !rv.b.x) {
          throw std::runtime_error("startup_measure_stages: moe_merge requested on invalid block or buffers");
        }
        const int probe_k = (req->context_pos > 0 && req->context_pos < mf->top_k) ? req->context_pos : mf->top_k;
        if (with_probe) collector.record(block_begin, s.st);
        if (with_probe) StageCollector::on_enter(&collector, "moe_merge", s.st);
        // The pass's own sum: binary16 pairs where its layer writes them, and the float4 form moe_down launches
        // (option moe_q8_fast), not the float32 pairs' scalar kernel
        MoeScratch pairs16_store;
        const MoeScratch* msc = rv.b.moe_sc.pairs ? &rv.b.moe_sc : nullptr;
        const MoeScratch* view = moe_pairs16_view(*mf, msc, is_round, R, rv.L, pairs16_store);
        moe_sum_slots(rv.b.moe_sc.down_buf, rv.b.moe_w, R, probe_k, mf->hidden, rv.b.x,
                      !mf->post_conv && !mf->body_only, s.st, opts(rv.L).moe_q8_fast && !rv.L.round_rows,
                      view ? view->down16 : nullptr);
        if (with_probe) {
          collector.record(stage_end, s.st);
          collector.record(block_end, s.st);
        }
        return;
      }
      if (req->bypass_cold_cpu == 3) {
        const auto* mf = std::get_if<MoeBlock>(&blk);
        if (!mf || !rv.b.moe_idx || !rv.b.h || !rv.b.x) {
          throw std::runtime_error("startup_measure_stages: moe_gpu_act requested on invalid block or buffers");
        }
        if (with_probe) collector.record(block_begin, s.st);
        if (with_probe) StageCollector::on_enter(&collector, "moe_gpu_act", s.st);
        moe_place_ids(rv.b.moe_idx, R * mf->top_k, mf->n_experts, nullptr, nullptr, nullptr, s.st,
                      ResidentRoutes{nullptr, 0, nullptr, rv.b.h, rv.b.x, R * mf->hidden, nullptr, 0});
        if (with_probe) {
          collector.record(stage_end, s.st);
          collector.record(block_end, s.st);
        }
        return;
      }
      ResState res_state{};
      res_state.x_cur = rv.b.x;
      res_state.res_n = std::clamp(req->residual_bank_depth, 0, m->need.max_bank);
      res_state.loop_n = std::max(0, req->loop_bank_depth);
      if (use_batch_block && s2_opt.has_value()) {
        const int gdn_max = sm90_or_newer() ? 3 : 0;
        const bool gdn_single_seq_non_round =
            std::holds_alternative<GdnBlock>(blk) && gdn_max > 0 && R == gdn_max + 1;
        const bool gdn_non_round =
            std::holds_alternative<GdnBlock>(blk) && gdn_max > 0 && R > gdn_max + 1;
        const int r0 = gdn_single_seq_non_round ? R : (gdn_non_round ? (R - 1) : (R / 2));
        const int r1 = R - r0;
        Pass ps0{};
        ps0.p = &dummy_plan;
        ps0.s = &s;
        ps0.rows = r0;
        ps0.round = true;
        ps0.v = rv;
        ps0.res = &res_state;
        if (with_probe) ps0.stage_probe = {&StageCollector::on_enter, &collector};
        BatchPass bp;
        if (r1 > 0) {
          Pass ps1 = ps0;
          ps1.s = &(*s2_opt);
          ps1.rows = r1;
          ps1.stage_probe = {};
          bp.seq = {ps0, ps1};
          bp.first = {0, r0};
        } else {
          bp.seq = {ps0};
          bp.first = {0};
        }
        bp.v = rv;
        bp.rows = R;
        if (with_probe) collector.record(block_begin, s.st);
        if (!run_batch_block(bp, &blk, req->fused != 0)) {
          throw std::runtime_error("startup_measure_stages: run_batch_block refused");
        }
        if (with_probe) {
          collector.record(stage_end, s.st);
          collector.record(block_end, s.st);
        }
        return;
      }
      Pass ps{};
      ps.p = &dummy_plan;
      ps.s = &s;
      ps.rows = R;
      ps.round = is_round;
      ps.v = rv;
      ps.res = &res_state;
      ps.bypass_cold_cpu = (req->bypass_cold_cpu != 0) && !held_probe.owner;
      ps.probe_moe_router_only = req->bypass_cold_cpu == 4;
      if (held_probe.owner) {
        ps.sub = 0;
        ps.subs = 2;  // hold the view until the probe object releases it
      }
      ps.moe_probe_k = probe_k;
      ps.probe_routes = device_routes;
      if (with_probe) ps.stage_probe = {&StageCollector::on_enter, &collector};

      const bool wrapped = m->offload && m->offload->wraps_node(size_t(req->block_index));
      if (wrapped) {
        auto lease = m->offload->lease_node(req->block_index, is_round, s.st);
        lease.wait();
        if (with_probe) collector.record(block_begin, s.st);
        impl->fn(ps, node, &blk);
        flush_pending_hc_scatter(ps);
        flush_pending_post_conv(ps, false);
        if (with_probe) {
          collector.record(stage_end, s.st);
          collector.record(block_end, s.st);
        }
        lease.release();
      } else {
        if (with_probe) collector.record(block_begin, s.st);
        impl->fn(ps, node, &blk);
        flush_pending_hc_scatter(ps);
        flush_pending_post_conv(ps, false);
        if (with_probe) {
          collector.record(stage_end, s.st);
          collector.record(block_end, s.st);
        }
      }
    };

    collector.preallocate(16);
    float* scrub = nullptr;
    float* scrub_vals = nullptr;
    int* scrub_ids = nullptr;
    int* scrub_out = nullptr;
    int scrub_rows = 0;
    if (m->startup_cold_probes) {
      int device = 0, l2 = 0;
      CK(cudaGetDevice(&device));
      CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
      if (l2 > 0 && m->vocab > 0) {
        const size_t row_bytes = size_t(m->vocab) * sizeof(float);
        scrub_rows = int((2 * size_t(l2) + row_bytes - 1) / row_bytes);
        const size_t parts = size_t(scrub_rows) * ((m->vocab + 4095) / 4096);  // argmax's partials
        scrub = s.alloc<float>(size_t(scrub_rows) * m->vocab);
        scrub_vals = s.alloc<float>(parts);
        scrub_ids = s.alloc<int>(parts);
        scrub_out = s.alloc<int>(size_t(scrub_rows));
      }
    }
    const auto read_clocks = [&] { return record ? device_clocks() : flyx_startup_gpu_clocks{-1, -1}; };
    const auto read_stage_times = [&] {
      std::vector<std::pair<std::string, double>> times;
      for (size_t ti = 0; ti < collector.trans.size(); ++ti) {
        const auto& transition = collector.trans[ti];
        const cudaEvent_t end = ti + 1 < collector.trans.size() ? collector.trans[ti + 1].ev : stage_end;
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, transition.ev, end));
        const std::string id = remap_stage_id(transition.stage_id, *req, moe_switch);
        auto same = std::find_if(times.begin(), times.end(), [&](const auto& point) { return point.first == id; });
        if (same == times.end()) times.emplace_back(id, std::max(0.0, double(ms)));
        else same->second += std::max(0.0, double(ms));
      }
      return times;
    };
    const auto record_sample = [&](std::string_view stage, double stage_ms, double block_ms,
                                   flyx_startup_gpu_clocks before, flyx_startup_gpu_clocks after, int accepted) {
      if (!record) return;
      flyx_startup_clock_sample sample{before, after, block_ms, stage_ms, {}, accepted};
      std::snprintf(sample.stage_id, sizeof(sample.stage_id), "%.*s", int(stage.size()), stage.data());
      record(clock_context, &sample);
    };
    const auto prepare_clocks = [&] {
      using Clock = std::chrono::steady_clock;
      auto current = read_clocks();
      if (!clocks || !observed_clocks(current)) return current;
      const bool has_reference = observed_clocks(clocks->steady);
      if (has_reference && at_working_clocks(clocks->steady, current)) return current;

      const auto initial = current;
      const auto start = Clock::now();
      const auto limits = has_reference ? flyx_startup_gpu_clocks{-1, -1} : device_working_clock_limits();
      WorkingClockPlateau plateau(limits);
      bool ready = false;
      do {
        // Use this probe's private scratch to keep compute and memory busy without changing the loaded weights
        // or retaining device memory across probes. Read the clocks while the queued work is running.
        for (int i = 0; i < 16; ++i) {
          if (scrub) argmax_rows(scrub, m->vocab, m->vocab, scrub_out, scrub_rows, scrub_vals, scrub_ids, s.st);
          else run_block(false);
        }
        current = read_clocks();
        CK(cudaStreamSynchronize(s.st));
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        ready = has_reference ? at_working_clocks(clocks->steady, current) : plateau.observe(current, elapsed);
        if (elapsed >= kClockRampLimitMs) break;
      } while (!ready);
      const double ramp_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      clocks->warmup_ms += ramp_ms;
      record_sample("clock_ramp", ramp_ms, ramp_ms, initial, current, -1);
      if (!ready) {
        throw std::runtime_error("startup clocks did not reach the working band at " +
            std::to_string(current.sm_clock_mhz) + " MHz SM and " + std::to_string(current.mem_clock_mhz) +
            " MHz memory");
      }
      if (!has_reference) clocks->steady = current;
      return current;
    };
    const int n_warm = (R <= 64 || held_probe.owner) ? 2 : 1;
    for (int w = 0; w < n_warm; ++w) {
      if (w + 1 == n_warm || (record && R <= FLYX_MAX_ROWS)) {
        const auto before = read_clocks();
        collector.reset();
        GateOpen opener{gate.host};
        *gate.host = 0;
        strata_probe_gate(gate.dev, s.st);
        CK(cudaGetLastError());
        run_block(true);
        *gate.host = 1;
        CK(cudaEventSynchronize(block_end));
        if (record) {
          const auto after = read_clocks();
          float block_ms = 0;
          CK(cudaEventElapsedTime(&block_ms, block_begin, block_end));
          for (const auto& [stage, ms] : read_stage_times()) record_sample(stage, ms, block_ms, before, after, -1);
        }
        collector.reset();
      } else {
        run_block(false);
      }
    }
    CK(cudaStreamSynchronize(s.st));

    struct ProbeGraph {
      cudaGraphExec_t exec = nullptr;
      ~ProbeGraph() { if (exec) cudaGraphExecDestroy(exec); }
    } graph;
    // Use the round's graph launch path when measuring a resident block. Stage
    // events are external nodes, so replay updates the same timing markers
    // without host launch gaps between the block's kernels.
    if (m->startup_cold_probes && req->force_round == 1 &&
        (!m->offload || !m->offload->wraps_node(size_t(req->block_index)))) {
      collector.reset();
      if (cudaStreamBeginCapture(s.st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        collector.capturing = true;
        bool recorded = true;
        try {
          run_block(true);
        } catch (const std::exception&) {
          recorded = false;
        }
        collector.capturing = false;
        cudaGraph_t captured = nullptr;
        const auto ended = cudaStreamEndCapture(s.st, &captured);
        if (recorded && ended == cudaSuccess && captured)
          (void)cudaGraphInstantiate(&graph.exec, captured, 0);
        if (captured) cudaGraphDestroy(captured);
        if (graph.exec) {
          CK(cudaGraphLaunch(graph.exec, s.st));
          CK(cudaStreamSynchronize(s.st));
        }
      }
      if (!graph.exec) cudaGetLastError();
    }

    struct StageAccum {
      std::string id;
      double min_ms = std::numeric_limits<double>::infinity();
      double max_ms = 0.0;
    };
    std::vector<StageAccum> accums;
    out->block_min_ms = std::numeric_limits<double>::infinity();
    out->block_max_ms = 0.0;
    out->sum_min_ms = std::numeric_limits<double>::infinity();
    out->sum_max_ms = 0.0;

    int accepted = 0;
    for (int attempt = 0; accepted < n && attempt < 2 * n + 4; ++attempt) {
      const auto before = prepare_clocks();
      // Evict using reads, like the preceding model blocks. Writing a buffer
      // here would leave dirty cache lines for the measured block to evict.
      if (scrub) argmax_rows(scrub, m->vocab, m->vocab, scrub_out, scrub_rows, scrub_vals, scrub_ids, s.st);
      if (graph.exec) {
        CK(cudaGraphLaunch(graph.exec, s.st));
        CK(cudaStreamSynchronize(s.st));
      } else {
        collector.reset();
        GateOpen opener{gate.host};
        *gate.host = 0;
        strata_probe_gate(gate.dev, s.st);
        CK(cudaGetLastError());
        run_block(true);
        *gate.host = 1;
        CK(cudaEventSynchronize(block_end));
      }

      float blk_ms_f = 0.0f;
      CK(cudaEventElapsedTime(&blk_ms_f, block_begin, block_end));
      const double blk_ms = std::max(1e-5, double(blk_ms_f));
      const auto after = read_clocks();
      const auto iter_stages = read_stage_times();
      const bool admitted = !clocks || clock_sample_admitted(clocks->steady, before, after);
      for (const auto& [stage, ms] : iter_stages) record_sample(stage, ms, blk_ms, before, after, admitted ? 1 : 0);
      if (!admitted) {
        ++clocks->rejected_samples;
        continue;
      }

      ++accepted;
      double sum_ms = 0.0;
      for (const auto& [sid, dt] : iter_stages) {
        sum_ms += dt;
        const double clamped_dt = std::max(1e-5, dt);
        auto it = std::find_if(accums.begin(), accums.end(), [&](const StageAccum& a) { return a.id == sid; });
        if (it == accums.end()) {
          accums.push_back({sid, clamped_dt, clamped_dt});
        } else {
          it->min_ms = std::min(it->min_ms, clamped_dt);
          it->max_ms = std::max(it->max_ms, clamped_dt);
        }
      }
      out->block_min_ms = std::min(out->block_min_ms, blk_ms);
      out->block_max_ms = std::max(out->block_max_ms, blk_ms);
      out->sum_min_ms = std::min(out->sum_min_ms, sum_ms);
      out->sum_max_ms = std::max(out->sum_max_ms, sum_ms);
      out->max_sum_diff_ms = std::max(out->max_sum_diff_ms, std::abs(sum_ms - blk_ms));
    }
    if (accepted != n) throw std::runtime_error("startup clock drops prevented enough steady timing samples");

    const int32_t limit = std::min<int32_t>(int32_t(accums.size()), 16);
    out->n_stages = limit;
    const bool is_qsa_sparse =
        std::holds_alternative<AttnBlock>(blk) && std::get<AttnBlock>(blk).index_state >= 0 &&
        std::get<AttnBlock>(blk).budget > 0 && ctx > std::get<AttnBlock>(blk).budget;
    const int moe_sw_eff = (moe_switch > 0) ? std::max(FLYX_MAX_ROWS + 1, moe_switch) : (FLYX_MAX_ROWS + 1);
    auto executed_kernel_for = [&](const std::string& sid) -> const char* {
      if (sid == "gdn_qkv") return "cuda_gdn_qkv";
      if (sid == "gdn_round") return "cuda_gdn_round";
      if (sid == "gdn_conv") return "cuda_gdn_conv";
      if (sid == "gdn_recur") return "cuda_gdn_recur";
      if (sid == "gdn_o") return "cuda_gdn_o";
      if (sid == "attn_qkv") return "cuda_attn_qkv";
      if (sid == "qsa_index") return "cuda_qsa_index";
      if (sid == "attn_o") return "cuda_attn_o";
      if (sid == "attn_gpu") {
        if (is_qsa_sparse) return is_round ? "cuda_qsa_attn_gpu_decode" : "cuda_qsa_attn_gpu_prefill";
        return is_round ? "cuda_attn_gpu_decode" : "cuda_attn_gpu_prefill";
      }
      if (sid == "moe_router") {
        return (R < moe_sw_eff) ? "cuda_moe_router_decode" : "cuda_moe_router_prefill";
      }
      if (sid == "moe_gpu") {
        return (R < moe_sw_eff) ? "cuda_moe_gpu_decode" : "cuda_moe_gpu_prefill";
      }
      if (sid == "moe_gpu_act") return "cuda_moe_gpu_act";
      if (sid == "moe_shared") return "cuda_moe_shared";
      if (sid == "moe_merge") return "cuda_moe_merge";
      if (sid == "ffn") return "cuda_ffn";
      if (sid == "hc_mix" || sid == "hc_attn_mix" || sid == "hc_ffn_mix") return "cuda_hc_mix";
      if (sid == "hc_scatter" || sid == "hc_attn_scatter" || sid == "hc_ffn_scatter") return "cuda_hc_scatter";
      if (sid == "ple") return "cuda_ple";
      return "";
    };
    for (int32_t i = 0; i < limit; ++i) {
      std::snprintf(out->stages[i].stage_id, sizeof(out->stages[i].stage_id), "%s", accums[size_t(i)].id.c_str());
      std::snprintf(out->stages[i].executed_kernel, sizeof(out->stages[i].executed_kernel), "%s",
                    executed_kernel_for(accums[size_t(i)].id));
      out->stages[i].min_ms = accums[size_t(i)].min_ms;
      out->stages[i].max_ms = accums[size_t(i)].max_ms;
      out->stages[i].sample_count = n;
    }
    out->sample_count = n;
    out->ok = 1;
    return 0;
  } catch (const OutOfDeviceMemory& e) {
    out->vram_skipped = 1;
    if (std::holds_alternative<AttnBlock>(blk) || std::holds_alternative<RelAttnBlock>(blk)) {
      out->crossed_kv_boundary = 1;
    }
    copy_err(out->error, e.what());
    return 0;
  } catch (const std::exception& e) {
    copy_err(out->error, e.what());
    return fail_exception(e, "startup_measure_stages: ");
  }
}

int startup_measure_stages(flyx_bmodel* m, const flyx_startup_stage_req* req, flyx_startup_stages_result* out) {
  return startup_measure_clocked_stages(m, req, out, nullptr, nullptr, nullptr);
}

int startup_measure_cpu_moe(flyx_bmodel* m, int32_t block_index, int32_t rows, int32_t cpu_threads, int32_t repeats,
                            flyx_startup_point_result* out) {
  if (!m || !out) return fail("startup_measure_cpu_moe: null argument");
  *out = {};
  if (rows == 0) {
    copy_err(out->error, "startup_measure_cpu_moe: rows == 0");
    return fail(out->error);
  }
  const MoeBlock* f = find_moe_block(m, block_index);
  if (!f) {
    copy_err(out->error, "startup_measure_cpu_moe: no MoeBlock in model");
    return fail(out->error);
  }
  const int thr = std::clamp(cpu_threads > 0 ? cpu_threads : default_cpu_moe_threads(m), 1, 64);
  const int n = std::max<int>(3, repeats);
  const CpuIsa isa = cold_fast_isa();

  try {
    ColdPool pool(thr, std::max(0, m->opt.expert_cpu_spin_us), m->opt.cpu_cap);
    const int H = f->hidden, I = f->inter, K = std::max(1, f->top_k);
    // Positive rows runs rows * top_k routed pairs; negative rows runs exact -rows pairs
    // directly so startup can measure real partial-share ColdPool latency (e.g. gpu_and_cpu at r=1).
    const int n_slots = (rows < 0) ? (-rows) : (rows * K);
    const int eff_rows = (rows < 0) ? std::max(1, (n_slots + K - 1) / K) : rows;
    const int eff_k = (rows < 0) ? std::min(K, n_slots) : K;
    const float beta = moe_situ_beta(f->act);
    const float linear_beta = moe_situ_linear_beta(f->act);

    // Real model ColdMatrix path (used directly when CPU offload is open, or via a dtype-exact
    // temporary ColdMatrix when ColdPool split-plane kernels don't cover e.g. IQ4_XS).
    const ColdMatrix* gu_ptr = (f->cold_gu && f->cold_down && f->cold_gu->cold_count > 0) ? f->cold_gu.get() : nullptr;
    const ColdMatrix* dn_ptr = (gu_ptr && f->cold_down) ? f->cold_down.get() : nullptr;
    const ColdMatrix* up_ptr = (gu_ptr && f->separate_gate_up) ? f->cold_up.get() : nullptr;

    const bool vec_rounds = (m->opt.kernels.moe_nvfp4_rounds == kNvfp4RoundsVec);
    const int gu_dtype = f->gate_up.packed() ? f->gate_up.blk.dtype
                         : (vec_rounds ? FLYX_DT_NVFP4 : FLYX_DT_GGML_NVFP4);
    const int up_dtype = f->separate_gate_up ? (f->up.packed() ? f->up.blk.dtype : gu_dtype) : gu_dtype;
    const int down_dtype = f->down.packed() ? f->down.blk.dtype
                           : (vec_rounds ? FLYX_DT_NVFP4 : FLYX_DT_GGML_NVFP4);

    std::unique_ptr<ColdMatrix> synth_gu, synth_up, synth_dn;
    const bool use_split_plane = !gu_ptr && cold_split_dot_type(gu_dtype) && cold_split_dot_type(down_dtype);
    if (!gu_ptr && !use_split_plane) {
      const int n_active = std::min(n_slots, std::max(1, f->n_experts));
      auto make_synth_cm = [&](int dt, int r_dim, int c_dim) -> std::unique_ptr<ColdMatrix> {
        const size_t bv = (dt == FLYX_DT_BF16) ? 1u : size_t(flyx_block_values(dt));
        const size_t bb = (dt == FLYX_DT_BF16) ? 2u : size_t(flyx_block_bytes(dt));
        if (bv == 0 || bb == 0 || (size_t(c_dim) % bv) != 0) return nullptr;
        const size_t row_stride = (size_t(c_dim) / bv) * bb;
        const size_t total_rows = size_t(n_active) * size_t(r_dim);
        flyx_tensor_view tv{};
        tv.ndim = 3;
        tv.shape[0] = n_active;
        tv.shape[1] = r_dim;
        tv.shape[2] = c_dim;
        tv.dtype = dt;
        tv.nbytes = total_rows * row_stride;
        flyx_weight fw{};
        fw.t = &tv;
        fw.activations = FLYX_ACT_Q8;
        ExpertLayout lay{};
        lay.format = (dt == FLYX_DT_BF16) ? ExpertLayout::bf16_rows : ExpertLayout::ggml_blocks;
        lay.rows = total_rows;
        auto cm = std::make_unique<ColdMatrix>(fw, 0, lay, /*keep_data=*/false);
        cm->data.assign(tv.nbytes, 0x3c);
        cm->resolve(m->opt.expert_simd, m->opt.expert_integer, m->opt.expert_cpu_kernels,
                    m->opt.kernels.moe_situ == kSituExact);
        return cm;
      };
      const int gu_r = f->separate_gate_up ? I : 2 * I;
      synth_gu = make_synth_cm(gu_dtype, gu_r, H);
      synth_dn = make_synth_cm(down_dtype, H, I);
      if (f->separate_gate_up) synth_up = make_synth_cm(up_dtype, I, H);
      if (!synth_gu || !synth_dn || (f->separate_gate_up && !synth_up)) {
        copy_err(out->error, "startup_measure_cpu_moe: expert dtype unsupported by ColdMatrix/ColdPool kernels");
        return fail(out->error);
      }
      gu_ptr = synth_gu.get();
      dn_ptr = synth_dn.get();
      up_ptr = f->separate_gate_up ? synth_up.get() : nullptr;
    }

    if (gu_ptr && dn_ptr) {
      const int n_exp = gu_ptr->cold_count;
      const int first = gu_ptr->first;
      const int n_active = std::min(n_slots, n_exp);
      std::vector<int> group_ids(static_cast<size_t>(n_active));
      std::vector<int> slots(static_cast<size_t>(n_slots));
      std::vector<int> offsets(static_cast<size_t>(n_active) + 1, 0);
      for (int e = 0; e < n_active; ++e) group_ids[size_t(e)] = first + e;
      std::vector<std::vector<int>> by_e(static_cast<size_t>(n_active));
      for (int sl = 0; sl < n_slots; ++sl) by_e[size_t(sl % n_active)].push_back(sl);
      int cursor = 0;
      for (int e = 0; e < n_active; ++e) {
        offsets[size_t(e)] = cursor;
        for (int sl : by_e[size_t(e)]) slots[size_t(cursor++)] = sl;
      }
      offsets[size_t(n_active)] = cursor;
      const ColdMatrix::Groups groups{group_ids.data(), slots.data(), offsets.data(), n_active, eff_k};

      std::vector<float> values(static_cast<size_t>(eff_rows) * size_t(H), 0.125f);
      std::vector<ColdQ8> quant(static_cast<size_t>(eff_rows) * size_t((H + 31) / 32));
      std::vector<float> act(static_cast<size_t>(n_slots) * size_t(I), 0.0f);
      std::vector<ColdQ8> down_quant(static_cast<size_t>(n_slots) * size_t((I + 31) / 32));
      std::vector<float> output(static_cast<size_t>(n_slots) * size_t(H), 0.0f);

      auto run_one = [&]() {
        if (gu_ptr->uses_quant()) {
          for (int r = 0; r < eff_rows; ++r) {
            gu_ptr->quantize(values.data() + size_t(r) * H, quant.data() + size_t(r) * ((H + 31) / 32));
          }
        }
        const ColdVisit visit{gu_ptr,
                              dn_ptr,
                              groups,
                              beta,
                              linear_beta,
                              values.data(),
                              quant.data(),
                              act.data(),
                              down_quant.data(),
                              output.data(),
                              [&](int slot) {
                                if (dn_ptr->uses_quant()) {
                                  dn_ptr->quantize(act.data() + size_t(slot) * I,
                                                   down_quant.data() + size_t(slot) * ((I + 31) / 32));
                                }
                              },
                              up_ptr,
                              nullptr,
                              nullptr};
        cold_visit(pool, visit);
      };

      run_one();  // 1 warmup
      double min_ms = std::numeric_limits<double>::infinity();
      double max_ms = 0.0;
      for (int rep = 0; rep < n; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        run_one();
        const double dt =
            std::max(1e-4, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        min_ms = std::min(min_ms, dt);
        max_ms = std::max(max_ms, dt);
      }
      out->ok = 1;
      out->min_ms = min_ms;
      out->max_ms = max_ms;
      out->sample_count = n;
      return 0;
    }

    // Mapped/resident model path: run the real split-plane ColdPool kernels at exact dtype & dims.
    if (!cold_split_dot_type(gu_dtype) || !cold_split_dot_type(down_dtype)) {
      copy_err(out->error, "startup_measure_cpu_moe: expert dtype unsupported by ColdPool kernels");
      return fail(out->error);
    }

    const int n_active = std::min(n_slots, std::max(1, f->n_experts));
    const int gu_rows = f->separate_gate_up ? I : 2 * I;
    const size_t gu_p_row = cold_row_payload_bytes(gu_dtype, H);
    const size_t gu_s_row = cold_row_scale_bytes(gu_dtype, H);
    const size_t dn_p_row = cold_row_payload_bytes(down_dtype, I);
    const size_t dn_s_row = cold_row_scale_bytes(down_dtype, I);

    const size_t gu_exp_p = size_t(gu_rows) * gu_p_row;
    const size_t gu_exp_s = size_t(gu_rows) * gu_s_row;
    const size_t dn_exp_p = size_t(H) * dn_p_row;
    const size_t dn_exp_s = size_t(H) * dn_s_row;

    std::vector<uint8_t> gu_payload(static_cast<size_t>(n_active) * gu_exp_p, 0x3c);
    std::vector<uint8_t> gu_scales(std::max<size_t>(1, static_cast<size_t>(n_active) * gu_exp_s), 0x11);
    std::vector<uint8_t> up_payload(f->separate_gate_up ? static_cast<size_t>(n_active) * gu_exp_p : 0, 0x3c);
    std::vector<uint8_t> up_scales(f->separate_gate_up ? std::max<size_t>(1, static_cast<size_t>(n_active) * gu_exp_s) : 0, 0x11);
    std::vector<uint8_t> dn_payload(static_cast<size_t>(n_active) * dn_exp_p, 0x3c);
    std::vector<uint8_t> dn_scales(std::max<size_t>(1, static_cast<size_t>(n_active) * dn_exp_s), 0x11);

    std::vector<float> in_f32(static_cast<size_t>(eff_rows) * H, 0.125f);
    const int h_q8_units = (H + 31) / 32;
    const int i_q8_units = (I + 31) / 32;
    std::vector<ColdQ8> in_q8(static_cast<size_t>(eff_rows) * h_q8_units);
    std::vector<float> gu_out(static_cast<size_t>(n_slots) * (2 * size_t(I)), 0.0f);
    std::vector<float> act_f32(static_cast<size_t>(n_slots) * I, 0.0f);
    std::vector<ColdQ8> act_q8(static_cast<size_t>(n_slots) * i_q8_units);
    std::vector<float> dn_out(static_cast<size_t>(n_slots) * H, 0.0f);

    std::vector<std::vector<int>> exp_slots(static_cast<size_t>(n_active));
    std::vector<std::vector<int>> exp_xrows(static_cast<size_t>(n_active));
    for (int sl = 0; sl < n_slots; ++sl) {
      const int e = sl % n_active;
      exp_slots[size_t(e)].push_back(sl);
      exp_xrows[size_t(e)].push_back(sl / K);
    }

    constexpr int kGateChunk = 32;
    constexpr int kDownChunk = 64;
    const int gate_chunks = (I + kGateChunk - 1) / kGateChunk;
    const int down_chunks = (H + kDownChunk - 1) / kDownChunk;
    const bool gu_f32 = cold_split_f32_input(gu_dtype) || gu_dtype == FLYX_DT_GGML_Q4_K;
    const bool dn_f32 = cold_split_f32_input(down_dtype) || down_dtype == FLYX_DT_GGML_Q4_K;
    const size_t tmp_need = std::max(cold_split_scratch_bytes(H), cold_split_scratch_bytes(I));
    std::vector<std::vector<uint8_t>> thr_scratch(size_t(thr) + 1, std::vector<uint8_t>(tmp_need));
    std::atomic<int> scratch_rr{0};

    auto run_split_visit = [&]() {
      if (!cold_split_f32_input(gu_dtype)) {
        for (int r = 0; r < eff_rows; ++r) {
          if (gu_dtype == FLYX_DT_GGML_NVFP4 || gu_dtype == FLYX_DT_GGML_Q8_0) {
            quantize_ggml_q8_0(in_f32.data() + size_t(r) * H, in_q8.data() + size_t(r) * h_q8_units, H, isa);
          } else {
            prepare_cold_q8(in_f32.data() + size_t(r) * H, in_q8.data() + size_t(r) * h_q8_units, H, isa);
          }
        }
      }
      std::vector<std::atomic<int>> gate_left(static_cast<size_t>(n_active));
      std::vector<std::atomic<int>> ready(static_cast<size_t>(n_active));
      for (int e = 0; e < n_active; ++e) {
        gate_left[size_t(e)].store(gate_chunks, std::memory_order_relaxed);
        ready[size_t(e)].store(0, std::memory_order_relaxed);
      }
      const int total_tasks = n_active * (gate_chunks + down_chunks);
      auto run_gu_proj = [&](const uint8_t* p, const uint8_t* s, int r0, int r1, const ColdQ8* const* qin_p,
                             const float* const* fin_p, const int* out_rows_p, int nr, uint8_t* tmp, float* out_p) {
        if (gu_dtype == FLYX_DT_GGML_Q8_0 || gu_dtype == FLYX_DT_GGML_NVFP4) {
          cold_split_q8_project(gu_dtype, p, gu_p_row, s, gu_s_row, r0, r1, H, qin_p, out_rows_p, nr, 1.0f, out_p,
                                size_t(2 * I), isa);
        } else {
          cold_split_project(gu_dtype, p, gu_p_row, s, gu_s_row, r0, r1, H, gu_f32 ? nullptr : qin_p,
                             gu_f32 ? fin_p : nullptr, out_rows_p, nr, 1.0f, out_p, size_t(2 * I), tmp, isa);
        }
      };
      pool.run(total_tasks, [&](int task) {
        const size_t wid = size_t(scratch_rr.fetch_add(1, std::memory_order_relaxed)) % thr_scratch.size();
        uint8_t* tmp = thr_scratch[wid].data();
        if (task < n_active * gate_chunks) {
          const int e = task / gate_chunks;
          const int part = task % gate_chunks;
          const int c0 = part * kGateChunk;
          const int c1 = std::min(I, c0 + kGateChunk);
          const int nr = int(exp_slots[size_t(e)].size());
          std::vector<const ColdQ8*> qin(static_cast<size_t>(nr));
          std::vector<const float*> fin(static_cast<size_t>(nr));
          for (int r = 0; r < nr; ++r) {
            const int xr = exp_xrows[size_t(e)][size_t(r)];
            qin[size_t(r)] = in_q8.data() + size_t(xr) * h_q8_units;
            fin[size_t(r)] = in_f32.data() + size_t(xr) * H;
          }
          const uint8_t* gp = gu_payload.data() + size_t(e) * gu_exp_p;
          const uint8_t* gs = gu_scales.data() + size_t(e) * gu_exp_s;
          if (f->separate_gate_up) {
            run_gu_proj(gp, gs, c0, c1, qin.data(), fin.data(), exp_slots[size_t(e)].data(), nr, tmp, gu_out.data());
            const uint8_t* up = up_payload.data() + size_t(e) * gu_exp_p;
            const uint8_t* us = up_scales.data() + size_t(e) * gu_exp_s;
            run_gu_proj(up, us, c0, c1, qin.data(), fin.data(), exp_slots[size_t(e)].data(), nr, tmp,
                        gu_out.data() + I);
          } else {
            run_gu_proj(gp, gs, c0, c1, qin.data(), fin.data(), exp_slots[size_t(e)].data(), nr, tmp, gu_out.data());
            run_gu_proj(gp, gs, I + c0, I + c1, qin.data(), fin.data(), exp_slots[size_t(e)].data(), nr, tmp,
                        gu_out.data());
          }
          if (gate_left[size_t(e)].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            for (int sl : exp_slots[size_t(e)]) {
              const float* row_gu = gu_out.data() + size_t(sl) * (2 * size_t(I));
              float* row_act = act_f32.data() + size_t(sl) * I;
              if (beta > 0.0f) {
                cold_situ_exact(row_gu, row_gu + I, I, beta, linear_beta, row_act);
              } else {
                for (int j = 0; j < I; ++j) {
                  const float g = row_gu[j];
                  row_act[j] = (g / (1.0f + std::exp(-g))) * row_gu[I + j];
                }
              }
              if (!cold_split_f32_input(down_dtype)) {
                if (down_dtype == FLYX_DT_GGML_NVFP4 || down_dtype == FLYX_DT_GGML_Q8_0) {
                  quantize_ggml_q8_0(row_act, act_q8.data() + size_t(sl) * i_q8_units, I, isa);
                } else {
                  prepare_cold_q8(row_act, act_q8.data() + size_t(sl) * i_q8_units, I, isa);
                }
              }
            }
            ready[size_t(e)].store(1, std::memory_order_release);
          }
        } else {
          const int dt = task - n_active * gate_chunks;
          const int e = dt / down_chunks;
          const int part = dt % down_chunks;
          const int c0 = part * kDownChunk;
          const int c1 = std::min(H, c0 + kDownChunk);
          while (ready[size_t(e)].load(std::memory_order_acquire) == 0) {}
          const int nr = int(exp_slots[size_t(e)].size());
          std::vector<const ColdQ8*> qin(static_cast<size_t>(nr));
          std::vector<const float*> fin(static_cast<size_t>(nr));
          for (int r = 0; r < nr; ++r) {
            const int sl = exp_slots[size_t(e)][size_t(r)];
            qin[size_t(r)] = act_q8.data() + size_t(sl) * i_q8_units;
            fin[size_t(r)] = act_f32.data() + size_t(sl) * I;
          }
          const uint8_t* dp = dn_payload.data() + size_t(e) * dn_exp_p;
          const uint8_t* ds = dn_scales.data() + size_t(e) * dn_exp_s;
          if (down_dtype == FLYX_DT_GGML_Q8_0 || down_dtype == FLYX_DT_GGML_NVFP4) {
            cold_split_q8_project(down_dtype, dp, dn_p_row, ds, dn_s_row, c0, c1, I, qin.data(),
                                  exp_slots[size_t(e)].data(), nr, 1.0f, dn_out.data(), size_t(H), isa);
          } else {
            cold_split_project(down_dtype, dp, dn_p_row, ds, dn_s_row, c0, c1, I, dn_f32 ? nullptr : qin.data(),
                               dn_f32 ? fin.data() : nullptr, exp_slots[size_t(e)].data(), nr, 1.0f, dn_out.data(),
                               size_t(H), tmp, isa);
          }
        }
      });
    };

    run_split_visit();  // 1 warmup
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0.0;
    for (int rep = 0; rep < n; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      run_split_visit();
      const double dt =
          std::max(1e-4, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      min_ms = std::min(min_ms, dt);
      max_ms = std::max(max_ms, dt);
    }
    out->ok = 1;
    out->min_ms = min_ms;
    out->max_ms = max_ms;
    out->sample_count = n;
    return 0;
  } catch (const std::exception& e) {
    copy_err(out->error, e.what());
    return fail_exception(e, "startup_measure_cpu_moe: ");
  }
}

int startup_measure_graph_capture(flyx_bmodel* m, int32_t repeats, flyx_startup_point_result* out) {
  if (!m || !out) return fail("startup_measure_graph_capture: null argument");
  *out = {};
  if (device_lost()) return fail_device_lost();
  if (!m->opt.graphs) {
    copy_err(out->error, "startup_measure_graph_capture: CUDA graphs disabled or unsupported on this load");
    return 0;
  }
  const int n = std::max<int>(3, repeats);

  try {
    std::vector<flyx_node> nodes;
    {
      std::lock_guard<std::mutex> lock(m->graph_mu);
      const flyx_plan* best = nullptr;
      for (const auto& [pl, pg] : m->round_graphs) {
        (void)pg;
        if (!pl || pl->phase != FLYX_PHASE_ROUND || pl->tree) continue;
        if (!best || std::make_pair(pl->width == 0 ? 1 : 0, pl->nodes.size()) >
                         std::make_pair(best->width == 0 ? 1 : 0, best->nodes.size())) {
          best = pl;
        }
      }
      if (best) nodes = best->nodes;
    }
    if (nodes.empty()) nodes = build_full_round_nodes_from_blocks(m);
    if (nodes.empty()) {
      copy_err(out->error, "startup_measure_graph_capture: no full-model round nodes");
      return fail(out->error);
    }

    // Clone full-model target nodes at width=0 (1-row decode round, no drafting) to capture on a clean sequence.
    std::vector<flyx_node> plain_nodes;
    plain_nodes.reserve(nodes.size());
    for (const flyx_node& nd : nodes) {
      if (nd.kind == FLYX_NODE_DRAFT || nd.kind == FLYX_NODE_GIVEN) continue;
      plain_nodes.push_back(nd);
    }
    flyx_program prog{};
    prog.phase = FLYX_PHASE_ROUND;
    prog.width = 0;
    prog.max_rows = 1;
    prog.n_nodes = static_cast<int32_t>(plain_nodes.size());
    prog.nodes = plain_nodes.data();
    flyx_plan* plan = nullptr;
    if (lower(m, &prog, &plan) != 0 || !plan) {
      copy_err(out->error, g_error);
      return fail(out->error);
    }
    struct PlanGuard {
      flyx_plan* p;
      ~PlanGuard() {
        if (p) plan_free(p);
      }
    } plan_guard{plan};

    // Include the backend's KV slots past max_ctx. A finite boundary at
    // max_ctx introduces a host tier and measures the larger staging graph.
    constexpr int probe_ctx = 64;
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0.0;
    flyx_gen_params gp{};
    gp.temperature = 0.0f;

    for (int rep = 0; rep < n; ++rep) {
      flyx_seq* seq = nullptr;
      const int rc = seq_new(m, probe_ctx, &seq);
      if (rc == FLYX_ERR_OOM || !seq) {
        out->vram_skipped = 1;
        copy_err(out->error, g_error.empty() ? "seq_new_in OOM for graph capture probe" : g_error);
        return 0;
      }
      struct SeqGuard {
        flyx_seq* s;
        ~SeqGuard() {
          if (s) seq_free(s);
        }
      } seq_guard{seq};

      const uint64_t cap_before = m->graph_captures.load(std::memory_order_relaxed);
      const uint64_t ns_before = m->graph_capture_ns.load(std::memory_order_relaxed);
      const int launch_rc = launch(plan, seq, &gp);
      const uint64_t captures = m->graph_captures.load(std::memory_order_relaxed) - cap_before;
      const uint64_t capture_ns = m->graph_capture_ns.load(std::memory_order_relaxed) - ns_before;
      // Startup owns the model while it probes. Do not bill these captures to
      // the live planner's graph counters.
      m->graph_captures.fetch_sub(captures, std::memory_order_relaxed);
      m->graph_capture_ns.fetch_sub(capture_ns, std::memory_order_relaxed);
      if (launch_rc != 0) {
        copy_err(out->error, g_error);
        return fail(out->error);
      }
      flyx_round_result result{};
      if (read_result(seq, &result) != 0) {
        copy_err(out->error, g_error);
        return fail(out->error);
      }
      if (seq->graph_stats.captured != 1 || captures != 1 || capture_ns == 0) {
        copy_err(out->error, "startup_measure_graph_capture: repeat replayed or skipped capture");
        return fail(out->error);
      }
      const double dt_ms = std::max(1e-4, double(capture_ns) * 1e-6);
      min_ms = std::min(min_ms, dt_ms);
      max_ms = std::max(max_ms, dt_ms);
    }
    out->ok = 1;
    out->min_ms = min_ms;
    out->max_ms = max_ms;
    out->sample_count = n;
    return 0;
  } catch (const OutOfDeviceMemory& e) {
    out->vram_skipped = 1;
    copy_err(out->error, e.what());
    return 0;
  } catch (const std::exception& e) {
    copy_err(out->error, e.what());
    return fail_exception(e, "startup_measure_graph_capture: ");
  }
}

int startup_measure_concurrent_ram(int32_t pinned, uint64_t bytes, int32_t cpu_threads, int32_t repeats,
                                   flyx_startup_concurrent_ram_result* out) {
  if (!out) return fail("startup_measure_concurrent_ram: null output");
  *out = {};
  if (bytes < 4096 || (pinned != 0 && pinned != 1)) {
    copy_err(out->error, "startup_measure_concurrent_ram: invalid argument");
    return fail(out->error);
  }
  if (device_lost()) return fail_device_lost();
  const int n = std::max<int>(3, repeats);
  const int thr = std::clamp(cpu_threads > 0 ? cpu_threads : 1, 1, 64);

  void* dev_h2d = nullptr;
  void* dev_d2h = nullptr;
  void* pin_h2d = nullptr;
  void* pin_d2h = nullptr;
  cudaStream_t st_h2d = nullptr;
  cudaStream_t st_d2h = nullptr;
  cudaEvent_t ev0 = nullptr;
  cudaEvent_t ev1 = nullptr;
  struct Guard {
    void*& dev_h2d;
    void*& dev_d2h;
    void*& pin_h2d;
    void*& pin_d2h;
    cudaStream_t& st_h2d;
    cudaStream_t& st_d2h;
    cudaEvent_t& ev0;
    cudaEvent_t& ev1;
    ~Guard() {
      if (st_h2d && !device_lost()) (void)cudaStreamSynchronize(st_h2d);
      if (st_d2h && !device_lost()) (void)cudaStreamSynchronize(st_d2h);
      if (ev0) cudaEventDestroy(ev0);
      if (ev1) cudaEventDestroy(ev1);
      if (st_h2d) cudaStreamDestroy(st_h2d);
      if (st_d2h) cudaStreamDestroy(st_d2h);
      if (dev_h2d) cudaFree(dev_h2d);
      if (dev_d2h) cudaFree(dev_d2h);
      if (pin_h2d) cudaFreeHost(pin_h2d);
      if (pin_d2h) cudaFreeHost(pin_d2h);
    }
  } guard{dev_h2d, dev_d2h, pin_h2d, pin_d2h, st_h2d, st_d2h, ev0, ev1};

  try {
    device_room(size_t(bytes) * 2u, device_reserve_floor());
    dev_h2d = device_malloc(size_t(bytes));
    dev_d2h = device_malloc(size_t(bytes));
    CK(create_stream_flags(&st_h2d, cudaStreamNonBlocking));
    CK(create_stream_flags(&st_d2h, cudaStreamNonBlocking));
    CK(create_event_flags(&ev0, cudaEventDefault));
    CK(create_event_flags(&ev1, cudaEventDefault));
    CK(cudaMemsetAsync(dev_h2d, 0x3c, size_t(bytes), st_h2d));
    CK(cudaMemsetAsync(dev_d2h, 0x5a, size_t(bytes), st_d2h));

    std::vector<uint8_t> page_h2d;
    std::vector<uint8_t> page_d2h;
    void* host_h2d = nullptr;
    void* host_d2h = nullptr;
    if (pinned) {
      CK(cudaHostAlloc(&pin_h2d, size_t(bytes), cudaHostAllocDefault));
      CK(cudaHostAlloc(&pin_d2h, size_t(bytes), cudaHostAllocDefault));
      std::memset(pin_h2d, 0x2b, size_t(bytes));
      std::memset(pin_d2h, 0x4d, size_t(bytes));
      host_h2d = pin_h2d;
      host_d2h = pin_d2h;
    } else {
      page_h2d.assign(size_t(bytes), 0x2b);
      page_d2h.assign(size_t(bytes), 0x4d);
      host_h2d = page_h2d.data();
      host_d2h = page_d2h.data();
    }
    CK(cudaStreamSynchronize(st_h2d));
    CK(cudaStreamSynchronize(st_d2h));

    // Matched-size host RAM read buffer streamed across `thr` worker threads.
    const size_t n_u64 = size_t(bytes / sizeof(uint64_t));
    std::vector<uint64_t> cpu_buf(n_u64, 0x9e3779b97f4a7c15ull);
    std::atomic<uint64_t> cpu_sink{0};

    // Persistent worker pool for the probe duration so thread-spawn overhead is excluded.
    std::atomic<int> job_epoch{0};
    std::atomic<int> done_count{0};
    std::atomic<bool> pool_stop{false};
    std::vector<std::thread> workers;
    workers.reserve(size_t(thr > 1 ? thr - 1 : 0));
    auto worker_slice = [&](int tid) {
      const size_t begin = (n_u64 * size_t(tid)) / size_t(thr);
      const size_t end = (n_u64 * size_t(tid + 1)) / size_t(thr);
      uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
      size_t i = begin;
      for (; i + 4 <= end; i += 4) {
        acc0 += cpu_buf[i];
        acc1 += cpu_buf[i + 1];
        acc2 += cpu_buf[i + 2];
        acc3 += cpu_buf[i + 3];
      }
      for (; i < end; ++i) acc0 += cpu_buf[i];
      cpu_sink.fetch_xor(acc0 ^ acc1 ^ acc2 ^ acc3, std::memory_order_relaxed);
    };
    for (int t = 1; t < thr; ++t) {
      workers.emplace_back([&, t]() {
        int seen = 0;
        while (true) {
          int cur = job_epoch.load(std::memory_order_acquire);
          while (cur == seen) {
            if (pool_stop.load(std::memory_order_acquire)) return;
            std::this_thread::yield();
            cur = job_epoch.load(std::memory_order_acquire);
          }
          seen = cur;
          worker_slice(t);
          done_count.fetch_add(1, std::memory_order_release);
        }
      });
    }
    struct PoolGuard {
      std::atomic<bool>& stop;
      std::vector<std::thread>& ws;
      ~PoolGuard() {
        stop.store(true, std::memory_order_release);
        for (auto& w : ws) {
          if (w.joinable()) w.join();
        }
      }
    } pool_guard{pool_stop, workers};

    auto run_cpu_once = [&]() -> double {
      const auto t0 = std::chrono::steady_clock::now();
      done_count.store(0, std::memory_order_relaxed);
      job_epoch.fetch_add(1, std::memory_order_release);
      worker_slice(0);
      while (done_count.load(std::memory_order_acquire) < thr - 1) {
        std::this_thread::yield();
      }
      return std::max(1e-4, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    };

    auto run_dma_once = [&](bool is_d2h) -> double {
      cudaStream_t st = is_d2h ? st_d2h : st_h2d;
      void* dst = is_d2h ? host_d2h : dev_h2d;
      const void* src = is_d2h ? dev_d2h : host_h2d;
      const cudaMemcpyKind kind = is_d2h ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
      CK(cudaStreamSynchronize(st));
      CK(cudaEventRecord(ev0, st));
      CK(cudaMemcpyAsync(dst, src, size_t(bytes), kind, st));
      CK(cudaEventRecord(ev1, st));
      CK(cudaEventSynchronize(ev1));
      float ms = 0.0f;
      CK(cudaEventElapsedTime(&ms, ev0, ev1));
      return std::max(1e-4, double(ms));
    };

    // Warmup each branch once.
    (void)run_cpu_once();
    (void)run_dma_once(false);
    (void)run_dma_once(true);

    auto measure_max = [&](auto&& fn) -> double {
      double worst = 0.0;
      for (int i = 0; i < n; ++i) worst = std::max(worst, fn());
      return worst;
    };

    // 1. Solo baselines.
    const double cpu_solo_ms = measure_max([&]() { return run_cpu_once(); });
    const double dma_h2d_solo_ms = measure_max([&]() { return run_dma_once(false); });
    const double dma_d2h_solo_ms = measure_max([&]() { return run_dma_once(true); });

    // Helper: run a background contender loop until stop is set, guaranteeing active overlap.
    auto with_bg = [&](auto&& bg_step, auto&& fg_measure) -> double {
      std::atomic<bool> bg_started{false};
      std::atomic<bool> bg_stop{false};
      std::atomic<bool> bg_failed{false};
      std::thread bg([&]() {
        try {
          bg_step();
          bg_started.store(true, std::memory_order_release);
          while (!bg_stop.load(std::memory_order_acquire)) {
            bg_step();
          }
        } catch (...) {
          bg_failed.store(true, std::memory_order_release);
          bg_started.store(true, std::memory_order_release);
        }
      });
      while (!bg_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      double res = 0.0;
      try {
        res = fg_measure();
      } catch (...) {
        bg_stop.store(true, std::memory_order_release);
        bg.join();
        throw;
      }
      bg_stop.store(true, std::memory_order_release);
      bg.join();
      if (bg_failed.load(std::memory_order_acquire)) {
        throw std::runtime_error("background contender failed during concurrent RAM probe");
      }
      return res;
    };

    auto bg_h2d_step = [&]() {
      CK(cudaMemcpyAsync(dev_h2d, host_h2d, size_t(bytes), cudaMemcpyHostToDevice, st_h2d));
      CK(cudaStreamSynchronize(st_h2d));
    };
    auto bg_d2h_step = [&]() {
      CK(cudaMemcpyAsync(host_d2h, dev_d2h, size_t(bytes), cudaMemcpyDeviceToHost, st_d2h));
      CK(cudaStreamSynchronize(st_d2h));
    };

    // 2. Concurrent CPU + H2D.
    const double conc_cpu_h2d_cpu = with_bg(bg_h2d_step, [&]() { return measure_max(run_cpu_once); });
    const double conc_cpu_h2d_dma = with_bg([&]() { (void)run_cpu_once(); }, [&]() {
      return measure_max([&]() { return run_dma_once(false); });
    });

    // 3. Concurrent CPU + D2H.
    const double conc_cpu_d2h_cpu = with_bg(bg_d2h_step, [&]() { return measure_max(run_cpu_once); });
    const double conc_cpu_d2h_dma = with_bg([&]() { (void)run_cpu_once(); }, [&]() {
      return measure_max([&]() { return run_dma_once(true); });
    });

    // 4. Concurrent bidirectional H2D + D2H.
    const double conc_h2d_d2h_h2d = with_bg(bg_d2h_step, [&]() {
      return measure_max([&]() { return run_dma_once(false); });
    });
    const double conc_h2d_d2h_d2h = with_bg(bg_h2d_step, [&]() {
      return measure_max([&]() { return run_dma_once(true); });
    });

    out->ok = 1;
    out->sample_count = n;
    out->cpu_threads = thr;
    out->probe_bytes = bytes;
    out->cpu_solo_ms = cpu_solo_ms;
    out->dma_h2d_solo_ms = dma_h2d_solo_ms;
    out->dma_d2h_solo_ms = dma_d2h_solo_ms;
    out->concurrent_cpu_h2d_cpu_ms = conc_cpu_h2d_cpu;
    out->concurrent_cpu_h2d_dma_ms = conc_cpu_h2d_dma;
    out->concurrent_cpu_d2h_cpu_ms = conc_cpu_d2h_cpu;
    out->concurrent_cpu_d2h_dma_ms = conc_cpu_d2h_dma;
    out->concurrent_h2d_d2h_h2d_ms = conc_h2d_d2h_h2d;
    out->concurrent_h2d_d2h_d2h_ms = conc_h2d_d2h_d2h;
    return 0;
  } catch (const OutOfDeviceMemory& e) {
    out->vram_skipped = 1;
    copy_err(out->error, e.what());
    return 0;
  } catch (const std::exception& e) {
    copy_err(out->error, e.what());
    return fail_exception(e, "startup_measure_concurrent_ram: ");
  }
}

}  // namespace flyx::cuda
