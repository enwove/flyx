// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The one-layer eager probe (strata_probe.h).
#include "backends/cuda/runtime/strata_probe.h"

#include <cuda.h>

#include <tuple>

#include "backends/cuda/backend.h"
#include "backends/cuda/runtime/checked_size.h"

namespace flyx::cuda {
namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check_deadline(Clock::time_point deadline) {
  if (Clock::now() >= deadline) throw std::runtime_error("Strata probe deadline");
}

void touch_pages(void* buffer, size_t bytes, Clock::time_point deadline) {
  auto* p = static_cast<volatile uint8_t*>(buffer);
  for (size_t i = 0; i < bytes; i += 4096) {
    if ((i & ((1u << 20) - 1)) == 0) check_deadline(deadline);
    p[i] = 0;
  }
}

// The backend links only the runtime. As in tiered_alloc, resolve the VMM calls on demand.
template <typename Fn>
Fn probe_driver_fn(const char* name) {
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult status{};
  CK(cudaGetDriverEntryPointByVersion(name, &fn, 12000, cudaEnableDefault, &status));
  if (!fn || status != cudaDriverEntryPointSuccess) throw std::runtime_error(std::string("missing ") + name);
  return reinterpret_cast<Fn>(fn);
}

struct ProbeVmm {
  decltype(&cuMemAddressReserve) reserve = probe_driver_fn<decltype(reserve)>("cuMemAddressReserve");
  decltype(&cuMemAddressFree) free_va = probe_driver_fn<decltype(free_va)>("cuMemAddressFree");
  decltype(&cuMemCreate) create = probe_driver_fn<decltype(create)>("cuMemCreate");
  decltype(&cuMemRelease) release = probe_driver_fn<decltype(release)>("cuMemRelease");
  decltype(&cuMemMap) map = probe_driver_fn<decltype(map)>("cuMemMap");
  decltype(&cuMemUnmap) unmap = probe_driver_fn<decltype(unmap)>("cuMemUnmap");
  decltype(&cuMemSetAccess) access = probe_driver_fn<decltype(access)>("cuMemSetAccess");
};

void probe_vmm_check(CUresult r, const char* op) {
  if (r != CUDA_SUCCESS) throw std::runtime_error(std::string(op) + " failed (" + std::to_string(int(r)) + ")");
}

// KvRef indexes the K/V bytes by absolute position. Only the scales have a second pointer.
// A mixed plane therefore needs one address range backed by both kinds of physical memory.
class MixedHistory {
 public:
  MixedHistory() = default;
  MixedHistory(const MixedHistory&) = delete;
  MixedHistory& operator=(const MixedHistory&) = delete;
  ~MixedHistory() { release(); }

  void create(size_t prefix, size_t tail, const unsigned long long* slab_pieces, Clock::time_point deadline) {
    check_deadline(deadline);
    static const ProbeVmm driver;
    vmm_ = &driver;
    const size_t gran = vmm_granularity();
    size_[0] = (prefix + gran - 1) / gran * gran;
    size_[1] = (tail + gran - 1) / gran * gran;
    // Front padding keeps the physical boundary at exactly D positions for every row size.
    offset_ = size_[0] - prefix;
    if (!slab_pieces) device_room(size_[0], std::max<size_t>(device_reserve_floor(), pieces_floor()));
    int device = 0;
    CK(cudaGetDevice(&device));
    const CUmemLocation gpu{CU_MEM_LOCATION_TYPE_DEVICE, device}, cpu{CU_MEM_LOCATION_TYPE_HOST, 0};
    const CUmemAccessDesc access[] = {{gpu, CU_MEM_ACCESS_FLAGS_PROT_READWRITE},
                                      {cpu, CU_MEM_ACCESS_FLAGS_PROT_READWRITE}};
    probe_vmm_check(driver.reserve(&va_, size_[0] + size_[1], gran, 0, 0), "reserving probe history");
    for (int i = 0; i < 2; ++i) {
      check_deadline(deadline);
      const auto at = va_ + (i ? size_[0] : 0);
      const bool shared = !i && slab_pieces;
      piece_[i] = shared ? gran : size_[i];
      if (!shared) {
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location = i ? cpu : gpu;
        probe_vmm_check(driver.create(&handle_[i], size_[i], &prop, 0), "allocating probe history");
      }
      while (mapped_[i] < size_[i]) {
        check_deadline(deadline);
        const auto handle = shared ? slab_pieces[mapped_[i] / gran] : handle_[i];
        probe_vmm_check(driver.map(at + mapped_[i], piece_[i], 0, handle, 0), "mapping probe history");
        mapped_[i] += piece_[i];
      }
      probe_vmm_check(driver.access(at, size_[i], access, i ? 2 : 1), "granting probe history access");
    }
    touch_pages(reinterpret_cast<void*>(va_ + size_[0]), size_[1], deadline);
  }

  uint8_t* data() const { return va_ ? reinterpret_cast<uint8_t*>(va_ + offset_) : nullptr; }
  void close() { probe_vmm_check(release(), "freeing probe history"); }

 private:
  CUresult release() noexcept {
    CUresult first = CUDA_SUCCESS;
    auto done = [&](CUresult r) {
      if (first == CUDA_SUCCESS) first = r;
      return r == CUDA_SUCCESS;
    };
    for (int i = 0; i < 2; ++i) {
      while (mapped_[i] && done(vmm_->unmap(va_ + (i ? size_[0] : 0) + mapped_[i] - piece_[i], piece_[i])))
        mapped_[i] -= piece_[i];
      if (handle_[i] && done(vmm_->release(handle_[i]))) handle_[i] = 0;
    }
    if (va_ && !mapped_[0] && !mapped_[1] && done(vmm_->free_va(va_, size_[0] + size_[1]))) va_ = 0;
    return first;
  }
  const ProbeVmm* vmm_ = nullptr;
  CUdeviceptr va_ = 0;
  size_t size_[2]{}, piece_[2]{}, mapped_[2]{}, offset_ = 0;
  CUmemGenericAllocationHandle handle_[2]{};
};

struct Shape {
  int nh = 0, nkv = 0, hd = 0, bits = 0, words = 0;
  bool fp8 = false, gate = false, hot = false;
  int dr = 0, extent = 0, visits = 0;
  const float* rel_bias = nullptr;

  auto key() const { return std::tie(nh, nkv, hd, bits, words, fp8, gate, hot, dr, extent); }
  size_t row_bytes() const { return size_t(nkv) * hd * (fp8 ? 1 : sizeof(kv16)); }
  size_t code_bytes() const { return size_t(nkv) * words * sizeof(uint32_t); }
};

StrataSel probe_selector(const KernelOptions& o, int bits) {
  return {o.strata_denom >= 0 ? o.strata_denom : bits == 2 ? 16 : 64, o.strata_least, o.strata_recent, o.strata_most};
}

// The attention blocks that read a cache keeping a copy, one Shape for each distinct one, its visits a target round's
// (the narrowest lowered round's nodes); the evidence's visits and bytes a position from the same, each cache's own:
// its exact K and V (and scales) where the stagings copy them, its codes and grids where its copy is in host memory.
std::vector<Shape> probe_shapes(flyx_bmodel* m, const flyx_seq_layout& l, const ResolvedPlacement& placed,
                                strata_profile::Evidence& e) {
  const auto& kv = m->states.kv;
  std::vector<const ResolvedPlacement::Cache*> copy_of(kv.size(), nullptr);
  for (const auto& c : placed.caches)
    if (c.kv >= 0 && size_t(c.kv) < kv.size()) copy_of[size_t(c.kv)] = &c;
  std::vector<int> visits(m->blocks.size());
  {
    std::lock_guard<std::mutex> lock(m->graph_mu);
    const flyx_plan* plan = nullptr;
    for (const auto& it : m->round_graphs) {
      const flyx_plan* p = it.first;
      if (!plan || std::tie(p->tree, p->width) < std::tie(plan->tree, plan->width)) plan = p;
    }
    if (!plan) throw std::runtime_error("no lowered target round");
    for (const auto& n : plan->nodes)
      if (n.kind == FLYX_NODE_RUN) ++visits[size_t(n.block)];
  }
  std::vector<Shape> shapes;
  for (size_t i = 0; i < m->blocks.size(); ++i) {
    Shape s;
    int id = -1;
    if (const auto* a = std::get_if<AttnBlock>(&m->blocks[i])) {
      id = a->kv;
      s.nh = a->nh, s.nkv = a->nkv, s.hd = a->hd, s.gate = a->gate;
    } else if (const auto* r = std::get_if<RelAttnBlock>(&m->blocks[i])) {
      id = r->kv;
      s.nh = r->nh, s.nkv = r->nkv, s.hd = r->hd, s.gate = true;
      s.dr = r->d_rel, s.extent = r->rel_extent, s.rel_bias = r->rel_bias;
    }
    if (id < 0 || size_t(id) >= kv.size() || !copy_of[size_t(id)] || !visits[i]) continue;
    const auto& c = *copy_of[size_t(id)];
    if (!strata_supported(s.nh, s.nkv, s.hd, c.bits)) throw std::runtime_error("a shape strata attention does not take");
    s.fp8 = kv[size_t(id)].fp8, s.bits = c.bits, s.words = c.words, s.hot = c.hot, s.visits = visits[i];
    const double scales = s.fp8 ? double(s.nkv) * sizeof(float) : 0;
    e.visits += s.visits;
    e.exact_bytes += 2.0 * s.visits * (double(s.row_bytes()) + scales);
    if (c.hosted) e.hosted_bytes += 2.0 * s.visits * double(s.nkv) * (double(s.words) * sizeof(uint32_t) + sizeof(__half2));
    auto same = std::find_if(shapes.begin(), shapes.end(), [&](const Shape& a) { return a.key() == s.key(); });
    if (same != shapes.end()) same->visits += s.visits;
    else shapes.push_back(s);
  }
  (void)l;
  return shapes;
}

struct ProbeRates {
  double device_gbps = 0, pin_gbps = 0;
};

struct Timing {
  cudaStream_t stream = nullptr;
  cudaEvent_t begin = nullptr, end = nullptr;
  volatile int* gate = nullptr;  // mapped host memory the host opens (strata_probe_gate); null: no gate
  const int* gate_dev = nullptr;

  // A sample's work (a graph launch: capture_sample) queued behind a gate the host opens once all of it is queued:
  // the GPU then runs it with no host delay in the timed interval (another thread's CUDA calls, a busy CPU, the
  // launch's own latency).
  template <class Run> double sample(Run&& run) const {
    struct Open {
      volatile int* gate;
      ~Open() {
        if (gate) *gate = 1;  // on every way out: a gate left shut would hold the stream
      }
    } open{gate};
    if (gate) {
      *gate = 0;
      strata_probe_gate(gate_dev, stream);
      CK(cudaGetLastError());
    }
    CK(cudaEventRecord(begin, stream));
    run();
    CK(cudaEventRecord(end, stream));
    if (gate) *gate = 1;
    CK(cudaEventSynchronize(end));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, begin, end));
    if (!(ms > 0)) throw std::runtime_error("empty Strata probe timing sample");
    return double(ms);
  }
};

ProbeRates probe_bandwidth(const flyx_bmodel* m, const Shape& shape, size_t bytes, void* device, DevParams* P,
                           const Timing& timing, strata_profile::Evidence& e, Clock::time_point deadline) {
  const cudaStream_t st = timing.stream;
  ProbeRates rates;
  auto measure = [&](uint8_t* cpu, uint8_t* mapped, bool copy) {
    // The scan stages codes a whole group of 16 positions at a time. FP8 scales and copy grids
    // travel in two further planes. Keep the source and destination laid out like one layer.
    const size_t row = copy ? shape.code_bytes() : shape.row_bytes();
    const size_t scales = copy || shape.fp8 ? size_t(shape.nkv) * sizeof(float) : 0;
    const int positions = int(bytes / (2 * (row + scales)) / 16 * 16);
    if (!positions) throw std::runtime_error("host bandwidth sample does not fit");
    const size_t plane = positions * row, scale_plane = positions * scales;
    auto* dst = static_cast<uint8_t*>(device);
    const bool ahead = m->opt.kernels.stage_ahead;
    const bool dma = copy && ahead && m->opt.stage_dma;
    const int blocks = ahead ? m->opt.kernels.stage_blocks : 256;  // tiers.cpp's kStageBlocksAll
    auto transfer = [&](int count) {
      if (dma) {
        for (int i = 0; i < 2; ++i) {
          CK(cudaMemcpyAsync(dst + i * plane, cpu + i * plane, count * row, cudaMemcpyHostToDevice, st));
        }
        if (scales) {
          for (int i = 0; i < 2; ++i) {
            const size_t off = 2 * plane + i * scale_plane;
            CK(cudaMemcpyAsync(dst + off, cpu + off, count * scales, cudaMemcpyHostToDevice, st));
          }
        }
      } else {
        KvStageScales sc;
        if (scales) {
          sc = {reinterpret_cast<float*>(mapped + 2 * plane), reinterpret_cast<float*>(mapped + 2 * plane + scale_plane),
                reinterpret_cast<float*>(dst + 2 * plane), reinterpret_cast<float*>(dst + 2 * plane + scale_plane),
                shape.nkv};
        }
        const int per_row = copy ? 16 : 1;  // KvBuf::copy_stage and KvBuf::stage
        kv_stage(mapped, dst, mapped + plane, dst + plane, row * per_row, 0, count, P, count, 0,
                 ahead ? kStageBefore : kStageAll, blocks, st, per_row, sc);
        CK(cudaGetLastError());
      }
    };
    check_deadline(deadline);
    transfer(16);  // Keep lazy loading and the driver's first DMA setup out of the sample.
    CK(cudaStreamSynchronize(st));
    check_deadline(deadline);
    const double event_ms = timing.sample([&] { transfer(positions); });
    return 2.0 * double(plane + scale_plane) / (event_ms * 1e6);
  };

  check_deadline(deadline);
  CK(cudaMemsetAsync(P, 0, sizeof(*P), st));  // kv_stage's position plus pos_add is the end of the sample.
  uint8_t *host = nullptr, *mapped = nullptr;
  const auto pin_start = Clock::now();
  CK(cudaHostAlloc(&host, bytes, cudaHostAllocMapped));
  try {
    touch_pages(host, bytes, deadline);
    const double pin_ms = since(pin_start);
    if (!(pin_ms > 0)) throw std::runtime_error("empty pinned setup sample");
    rates.pin_gbps = double(bytes) / (pin_ms * 1e6);
    constexpr size_t chunk = 1u << 20;
    for (size_t at = 0; at < bytes; at += chunk) {
      check_deadline(deadline);
      std::memset(host + at, 0x36, std::min(chunk, bytes - at));
    }
    CK(cudaHostGetDevicePointer(&mapped, host, 0));
    e.copy_gbps = measure(host, mapped, true);
    e.stage_gbps = measure(host, mapped, false);
  } catch (...) {
    cudaStreamSynchronize(st);
    cudaFreeHost(host);
    throw;
  }
  CK(cudaFreeHost(host));
  // Use an initialized source and a disjoint destination in the same allocation for the on-device estimate.
  check_deadline(deadline);
  const size_t half = bytes / 2;
  const double device_ms = timing.sample([&] {
    CK(cudaMemcpyAsync(static_cast<uint8_t*>(device) + half, device, half, cudaMemcpyDeviceToDevice, st));
  });
  rates.device_gbps = double(half) / (device_ms * 1e6);
  return rates;
}

// The same layout walk prices a candidate prefix and binds its buffers. Planes start on cache-line boundaries
// even when a shorter prefix ends in the middle of a Strata tile.
struct Arena {
  uint8_t* base = nullptr;
  size_t bytes = 0;
  template <class T> T* take(size_t n) {
    const size_t off = bytes;
    bytes = size_add(bytes, checkpoint_align(size_mul(n, sizeof(T))));
    return base && n ? reinterpret_cast<T*>(base + off) : nullptr;
  }
};

StrataScratch make_scratch(Arena& arena, const KernelOptions& opt, int cap, int held, int rows,
                           const std::vector<Shape>& shapes) {
  int nh = 0, nkv = 0, hd = 0, group_dim = 0;
  for (const Shape& s : shapes) {
    nh = std::max(nh, s.nh);
    nkv = std::max(nkv, s.nkv);
    hd = std::max(hd, s.hd);
    group_dim = std::max(group_dim, s.nh / s.nkv * s.hd);
  }
  StrataScratch sc;
  sc.how = probe_selector(opt, shapes.front().bits);
  auto stride = [](int n) { return (StrataSel::pairs(n) + 7) / 8 * 8; };
  sc.lse_stride = stride(held);
  sc.sel_stride = std::max(1, sc.how.groups(held));
  // Even if only a prefix fits, the selector launches the fitted context's grid at every depth.
  sc.chunks = std::clamp(1 + (stride(cap) - 1) / opt.strata_chunk, 1, kStrataSelChunks);
  if (stride(cap) > sc.chunks * kStrataSelChunk) throw std::runtime_error("context exceeds Strata selector capacity");
  const size_t heads = size_t(rows) * nkv, selected = heads * sc.sel_stride;
  sc.sel = arena.take<int>(selected);
  sc.sel_n = arena.take<int>(heads);
  size_t lse = 0;
  if (!sc.how.recent_only()) {
    lse = size_t(rows) * nh * sc.lse_stride;
    sc.lse = arena.take<__half>(lse);
    const size_t candidates = size_mul(selected, sc.chunks);
    sc.cand = arena.take<int>(candidates);
    sc.cand_key = arena.take<uint32_t>(candidates);
    sc.cand_n = arena.take<int>(heads * sc.chunks);
    sc.gathered = arena.take<int>(candidates);
    sc.gathered_key = arena.take<uint32_t>(candidates);
  }
  sc.qr = arena.take<float>(size_t(rows) * nh * hd);
  const size_t delta = heads * kStrataSlices * (2 * size_t(group_dim) + 8);
  sc.delta = lse / 2 >= delta ? reinterpret_cast<float*>(sc.lse) : arena.take<float>(delta);
  return sc;
}

struct Layer {
  KvRef exact, strata;
  MixedHistory mixed_k, mixed_v;
  float *q = nullptr, *gate = nullptr, *out = nullptr, *part = nullptr;
  float *rel_q = nullptr, *bias = nullptr, *sink = nullptr, *btab = nullptr;
  Scratch scratch{};
};

struct ProbeMemory {
  Arena device, host;
  size_t mixed_device = 0, mixed_host = 0;
  const unsigned long long* slab_pieces = nullptr;
};

void layer_buffers(Layer& b, const Shape& s, ProbeMemory& mem, int positions, int split, int rows,
                   const flyx_bmodel* m, size_t gran, Clock::time_point deadline) {
  auto& dev = mem.device;
  const size_t heads = size_t(positions) * s.nkv, qcols = size_t(s.nh) * s.hd;
  const size_t row = s.row_bytes();
  KvBuf kv;
  kv.nkv = s.nkv;
  kv.device_positions = split;
  kv.k = dev.take<uint8_t>(positions * row);
  kv.v = dev.take<uint8_t>(positions * row);
  if (split != INT32_MAX) kv.vk = kv.k, kv.vv = kv.v;
  if (s.fp8) {
    kv.ks = dev.take<float>(heads);
    kv.vs = dev.take<float>(heads);
  }
  if (split < positions) {
    const size_t prefix = size_t(split) * row, tail = (positions - split) * row;
    if (split) {
      mem.mixed_device += 2 * ((prefix + gran - 1) / gran * gran);
      mem.mixed_host += 2 * ((tail + gran - 1) / gran * gran);
      if (dev.base) {
        for (auto* plane : {&b.mixed_k, &b.mixed_v}) {
          plane->create(prefix, tail, mem.slab_pieces, deadline);
          if (mem.slab_pieces) mem.slab_pieces += (prefix + gran - 1) / gran;
        }
        kv.k = b.mixed_k.data();
        kv.v = b.mixed_v.data();
      }
    } else {
      kv.k = mem.host.take<uint8_t>(tail);
      kv.v = mem.host.take<uint8_t>(tail);
    }
    if (s.fp8) {
      // ref() and staged() both index the far scales by absolute position.
      const size_t before = size_t(split) * s.nkv;
      kv.ks_host = kv.scales_from(mem.host.take<float>(heads - before), split);
      kv.vs_host = kv.scales_from(mem.host.take<float>(heads - before), split);
      if (dev.base) kv.vks = kv.ks + before, kv.vvs = kv.vs + before;
    }
  }
  if (split != INT32_MAX && s.hot) {
    while ((1u << kv.hot_bits) < unsigned(m->opt.kernels.strata_hot)) ++kv.hot_bits;
    const size_t tags = size_t(s.nkv) << kv.hot_bits;
    kv.hot_tag = dev.take<int32_t>(tags);
    kv.hot_claim = dev.take<int32_t>(tags);
    kv.hot = dev.take<uint8_t>(tags * 4 * s.hd);
    kv.hot_scale = dev.take<float>(tags * 4);
  }
  const size_t codes = size_t(strata_positions(positions)) * s.nkv * s.words;
  kv.kq = dev.take<uint32_t>(codes);
  kv.vq = dev.take<uint32_t>(codes);
  kv.kqs = dev.take<__half2>(heads);
  kv.vqs = dev.take<__half2>(heads);
  kv.bits = s.bits;
  kv.words = s.words;
  kv.grid = m->opt.kernels.strata_grid;
  b.exact = kv.staged();
  b.strata = kv.ref();
  b.q = dev.take<float>(rows * qcols);
  if (s.gate) b.gate = dev.take<float>(size_t(rows) * m->need.proj);
  b.out = dev.take<float>(rows * qcols);
  b.part = dev.take<float>(attention_partial_floats(rows, s.nh, s.hd, kRoundSplits));
  if (s.dr) {
    b.rel_q = dev.take<float>(size_t(rows) * s.nh * s.dr);
    b.bias = dev.take<float>(size_t(s.extent) * s.dr);
    b.sink = dev.take<float>(size_t(rows) * s.nh);
    b.btab = dev.take<float>(size_t(rows) * s.nh * s.extent);
    // The fused relative combine uses the round counters. Its generic output needs no GEMM input staging.
    const size_t bytes = scratch_bytes(rows, 0, false);
    void* base = dev.take<uint8_t>(bytes);
    if (base) b.scratch = scratch_carve(base, bytes, rows, 0, false);
  }
}

// Grow an initialized prefix only when the schedule can afford to measure it. Fill whole scan tiles, including
// the masked end, and use the same exact K/V and scales in both physical views.
void fill_layer(Layer& b, const Shape& s, int first, int end, int rows, int ld_gate, cudaStream_t st) {
  if (end <= first) return;
  auto fill = [&](void* plane, size_t offset, size_t n, size_t elem, ProbeValues type, uint32_t seed) {
    strata_probe_fill(static_cast<uint8_t*>(plane) + offset * elem, n, type, seed, offset, st, s.bits);
  };
  const size_t at = size_t(first) * s.nkv, n = size_t(end - first) * s.nkv;
  const size_t elem = s.fp8 ? 1 : sizeof(kv16);
  for (int v = 0; v < 2; ++v) {
    void* exact = v ? b.exact.v : b.exact.k;
    void* refinement = v ? b.strata.v : b.strata.k;
    const auto dtype = s.fp8 ? ProbeValues::e4m3 : ProbeValues::f16;
    fill(exact, at * s.hd, n * s.hd, elem, dtype, 1 + v);
    if (refinement != exact)
      fill(refinement, at * s.hd, n * s.hd, elem, dtype, 1 + v);
    if (s.fp8) {
      float* scale = v ? b.exact.vs : b.exact.ks;
      fill(scale, at, n, sizeof(float), ProbeValues::scale, 3 + v);
      if (end > b.strata.scale_split) {
        const size_t past = size_t(std::max(first, b.strata.scale_split)) * s.nkv;
        auto far = reinterpret_cast<uintptr_t>(v ? b.strata.vs_far : b.strata.ks_far) + past * sizeof(float);
        strata_probe_fill(reinterpret_cast<void*>(far), at + n - past, ProbeValues::scale, 3 + v, past, st);
      }
    }
    const size_t word = size_t(strata_positions(first)) * s.nkv * s.words;
    fill(v ? b.strata.vq : b.strata.kq, word, size_t(strata_positions(end)) * s.nkv * s.words - word,
         sizeof(uint32_t), ProbeValues::codes, 5 + v);
    fill(v ? b.strata.vqs : b.strata.kqs, at, n, sizeof(__half2), ProbeValues::grid, 7 + v);
  }
  if (first == 0) {
    const size_t heads = size_t(rows) * s.nh;
    fill(b.q, 0, heads * s.hd, sizeof(float), ProbeValues::f32, 9);
    if (s.gate) fill(b.gate, 0, size_t(rows) * ld_gate, sizeof(float), ProbeValues::f32, 10);
    if (s.dr) {
      CK(cudaMemcpyAsync(b.bias, s.rel_bias, size_t(s.extent) * s.dr * sizeof(float), cudaMemcpyDeviceToDevice, st));
      fill(b.rel_q, 0, heads * s.dr, sizeof(float), ProbeValues::f32, 11);
      fill(b.sink, 0, heads, sizeof(float), ProbeValues::f32, 12);
      if (b.scratch.round_count)
        CK(cudaMemsetAsync(b.scratch.round_count, 0, b.scratch.round_count_cap * sizeof(int), st));
    }
  }
  CK(cudaGetLastError());
}

void launch_attention(const flyx_bmodel* m, const Shape& s, const Layer& b, const StrataScratch& sc,
                      DevParams* p, cudaStream_t st, int rows, bool copy) {
  const Launch launch{st, &b.scratch, &m->opt.kernels, nullptr, nullptr, true};
  const int width = s.nh * s.hd, ld_gate = m->need.proj;
  const float scale = 1.f / std::sqrt(float(s.hd));
  if (copy) {
    RelStrata rel{};
    if (s.dr) {
      rel_bias_table(b.rel_q, b.bias, s.nh, s.dr, s.extent, rows, b.btab, st);
      rel = {b.btab, s.extent, b.sink, s.nh};
    }
    attention_strata(b.q, b.strata, sc, s.nh, s.nkv, s.hd, rows, scale, p, b.gate, ld_gate, b.out, width,
                     b.part, kRoundSplits, launch, 0, nullptr, nullptr, rel);
  } else if (s.dr) {
    rel_attention(b.q, b.rel_q, b.exact, b.bias, b.sink, s.nh, b.gate, ld_gate, s.nh, s.nkv, s.hd,
                  s.dr, s.extent, 0, rows, p, b.out, width, b.part, kRoundSplits, launch);
  } else {
    attention(b.q, b.exact, s.nh, s.nkv, s.hd, rows, true, 0, scale, p, b.gate, ld_gate, b.out, width, b.part,
              kRoundSplits, launch);
  }
  CK(cudaGetLastError());
}

// One attention launch sequence captured, not instantiated (the caller's to destroy).
cudaGraph_t capture_attention(const flyx_bmodel* m, const Shape& s, const Layer& b, const StrataScratch& sc,
                              DevParams* p, cudaStream_t st, int rows, bool copy) {
  cudaGraph_t graph = nullptr;
  CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
  try {
    launch_attention(m, s, b, sc, p, st, rows, copy);
  } catch (...) {
    cudaStreamEndCapture(st, &graph);
    if (graph) cudaGraphDestroy(graph);
    cudaGetLastError();
    throw;
  }
  CK(cudaStreamEndCapture(st, &graph));
  return graph;
}

// One attention launch sequence as a graph, as a round's graph holds it: the kernels read the position from `p`, so
// the graph serves every depth.  Launched eagerly once first (run_sample's warm-up), so its kernels are loaded and
// their one-time attributes set before the capture.
cudaGraphExec_t capture_sample(const flyx_bmodel* m, const Shape& s, const Layer& b, const StrataScratch& sc,
                               DevParams* p, cudaStream_t st, int rows, bool copy) {
  cudaGraph_t graph = capture_attention(m, s, b, sc, p, st, rows, copy);
  cudaGraphExec_t exec = nullptr;
  const cudaError_t err = cudaGraphInstantiate(&exec, graph, 0);
  cudaGraphDestroy(graph);
  CK(err);
  return exec;
}

// A sample (`graph`, capture_sample's, as the measurement times it), or the eager warm-up launch (`graph` null).
double run_sample(const flyx_bmodel* m, const Shape& s, const Layer& b, const StrataScratch& sc,
                  DevParams* p, const Timing& timing, int rows, bool copy, cudaGraphExec_t graph) {
  if (copy && b.strata.hot_tag) {
    // Both repetitions start cold. An identical preceding query would otherwise hit on nearly every host pair.
    const size_t n = (size_t(s.nkv) << b.strata.hot_bits) * sizeof(int32_t);
    CK(cudaMemsetAsync(b.strata.hot_tag, 0xff, n, timing.stream));
    CK(cudaMemsetAsync(b.strata.hot_claim, 0x7f, n, timing.stream));
  }
  if (graph) return timing.sample([&] { CK(cudaGraphLaunch(graph, timing.stream)); });
  launch_attention(m, s, b, sc, p, timing.stream, rows, copy);
  CK(cudaStreamSynchronize(timing.stream));
  return 0;
}

struct Workspace {
  explicit Workspace(flyx_bmodel* m, size_t n) : lock(m->prefill_mu, std::try_to_lock), layers(n) {}
  std::unique_lock<std::mutex> lock;
  std::vector<Layer> layers;
  Timing timing;
  void *allocation = nullptr, *pinned = nullptr, *gate = nullptr;
  std::vector<cudaGraphExec_t> graphs;  // capture_sample's, one a width, shape and method

  // Finish all readers, including launches queued before an exception, while every buffer and the lease still live.
  cudaError_t release() noexcept {
    cudaError_t first = cudaSuccess;
    auto drop = [&](auto& resource, auto destroy) {
      if (resource) {
        const cudaError_t err = destroy(resource);
        if (err == cudaSuccess) resource = nullptr;
        else if (first == cudaSuccess) first = err;
      }
    };
    if (timing.gate) *timing.gate = 1;  // a gate still shut holds nothing the stream is synchronized on
    if (timing.stream) first = cudaStreamSynchronize(timing.stream);
    for (auto& g : graphs) drop(g, cudaGraphExecDestroy);
    graphs.clear();
    drop(timing.begin, cudaEventDestroy);
    drop(timing.end, cudaEventDestroy);
    drop(allocation, cudaFree);
    drop(pinned, cudaFreeHost);
    timing.gate = nullptr, timing.gate_dev = nullptr;
    drop(gate, cudaFreeHost);
    drop(timing.stream, cudaStreamDestroy);
    return first;
  }
  ~Workspace() { release(); }
};

bool measure_probe(flyx_bmodel* m, const flyx_seq_layout& layout, const ResolvedPlacement& placed,
                   const StrataProbe& probe, strata_profile::Evidence& e, Clock::time_point start, double& warm_ms) {
  // Bound to the layout's placement as given (FLYX_STRATA_ADVISE answers for it alone); priced at the device part
  // as placed.
  e.ctx = layout.max_ctx;
  e.device_positions = layout.device_positions;
  e.hosted_copies = std::max(0, layout.copy_host);
  e.staged_from = std::clamp(placed.device_positions, 0, std::max(0, e.ctx));
  e.round_at = probe.round_at;
  e.widths = probe.widths;
  if (placed.pageable()) throw std::runtime_error("a pageable placement");  // its host gathers are not run here
  const auto shapes = probe_shapes(m, layout, placed, e);
  if (shapes.empty()) throw std::runtime_error("no attention keeps a copy");
  const int rows = std::clamp(m->round_rows, 1, FLYX_MAX_ROWS);
  int widest = 0;
  for (const auto& w : e.widths) {
    if (w.rows <= 0 || w.rows > rows) throw std::runtime_error("width exceeds round scratch");
    widest = std::max(widest, w.rows);
  }
  // A probe that only loads the kernels' modules (warm_only) measures nothing and has no deadline: a load owes its
  // rounds those modules however long a busy host takes to reach them.
  const bool timed = !probe.warm_only;
  if (!widest || probe.depths.empty() || probe.depths.front() != e.round_at || e.round_at <= 0 ||
      e.round_at > e.ctx - widest || (timed && (!(probe.budget_ms > 0) || !std::isfinite(probe.budget_ms))))
    throw std::runtime_error("invalid Strata probe schedule");
  // The budget is the probe's own time: since `start`, less its kernels' first launches (warm_ms, the warm-up below),
  // which move the deadline as late as they took.
  const auto deadline_after = [&](double ms) {
    const auto limit = std::chrono::duration<double, std::milli>(ms);
    return limit >= Clock::time_point::max() - start ? Clock::time_point::max()
                                                     : start + std::chrono::duration_cast<Clock::duration>(limit);
  };
  warm_ms = 0;
  auto deadline = timed ? deadline_after(probe.budget_ms) : Clock::time_point::max();
  auto measuring = [&] { return since(start) - warm_ms; };
  auto room = [&](double ms = 0) { return !timed || measuring() + ms < probe.budget_ms; };
  check_deadline(deadline);

  Workspace work(m, shapes.size());
  Timing& timing = work.timing;
  const size_t slab = work.lock.owns_lock() && !m->prefill_owner && m->prefill_slab && m->prefill_va
                          ? m->prefill_va_bytes : 0;
  if (!slab && work.lock.owns_lock()) work.lock.unlock();
  size_t free = 0, total = 0;
  CK(cudaMemGetInfo(&free, &total));
#if defined(_WIN32)
  size_t local = 0;
  if (!gpu_memory(&local, &total)) throw std::runtime_error("cannot price local GPU memory");
  free = std::min(free, local);  // WDDM can back an otherwise successful allocation with host memory
#endif
  const size_t floor = std::max<size_t>({kPagedFloor, pieces_floor(), size_t(device_reserve_floor())});
  const size_t available = free - std::min(free, floor), gran = vmm_granularity();
  CK(cudaStreamCreateWithFlags(&timing.stream, cudaStreamNonBlocking));
  CK(cudaEventCreate(&timing.begin));
  CK(cudaEventCreate(&timing.end));
  CK(cudaHostAlloc(&work.gate, sizeof(int), cudaHostAllocMapped));
  timing.gate = static_cast<volatile int*>(work.gate);
  *timing.gate = 1;
  void* gate_dev = nullptr;
  CK(cudaHostGetDevicePointer(&gate_dev, work.gate, 0));
  timing.gate_dev = static_cast<const int*>(gate_dev);
  auto claim_slab = [&] {
    if (m->prefill_ev) CK(cudaStreamWaitEvent(timing.stream, m->prefill_ev, 0));
    m->prefill_dirty = true;  // the next prefill restores prefill_zero_ptr under the mutex
  };
  auto workspace = [&](size_t bytes) {
    check_deadline(deadline);
    if (bytes <= slab) {
      claim_slab();
      return reinterpret_cast<uint8_t*>(m->prefill_va);
    }
    if (bytes > available) throw std::runtime_error("insufficient free memory for the Strata probe");
    device_room(bytes, floor);
    CK(cudaMalloc(&work.allocation, bytes));
    return static_cast<uint8_t*>(work.allocation);
  };
  const size_t offset = checkpoint_align(sizeof(DevParams));
  const size_t room_bytes = std::max(slab, available);
  if (room_bytes < offset + (1u << 20)) throw std::runtime_error("no room for Strata bandwidth calibration");
  const size_t bandwidth_bytes = std::min<size_t>(16u << 20, room_bytes - offset) / 256 * 256;
  auto* tmp = workspace(offset + bandwidth_bytes);
  const auto rates = probe_bandwidth(m, shapes.front(), bandwidth_bytes, tmp + offset,
                                     reinterpret_cast<DevParams*>(tmp), timing, e, deadline);
  if (work.allocation) {
    CK(cudaFree(work.allocation));
    work.allocation = nullptr;
  }
  // The capacity and the device part as the session's allocation has them: tiers wherever its device part ends
  // before its capacity (padded past the context), as alloc_state splits them.
  const int cap = placed.cap;
  if (cap < e.ctx) throw std::runtime_error("a placement shorter than its context");
  const int split = placed.device_positions < cap ? std::max(0, placed.device_positions) : INT32_MAX;
  DevParams* p = nullptr;
  StrataScratch sc;
  auto arrange = [&](ProbeMemory& mem, int positions, int held) {
    p = mem.device.take<DevParams>(1);
    sc = make_scratch(mem.device, m->opt.kernels, cap, held, rows, shapes);
    for (size_t i = 0; i < shapes.size(); ++i)
      layer_buffers(work.layers[i], shapes[i], mem, positions, split, rows, m, gran, deadline);
  };
  int capacity = 0, scratch_positions = 0;
  ProbeMemory sized;
  // A mixed K/V plane can map spare whole slab pieces after the arena into its contiguous device/host view.
  auto share_prefix = [&](const ProbeMemory& need) {
    return need.mixed_device && need.mixed_device <= slab - (need.device.bytes <= slab ? need.device.bytes : 0);
  };
  for (int depth : probe.depths) {
    if (depth <= 0 || depth > e.ctx - widest || depth + widest <= capacity) continue;
    const int reach = depth + widest;
    for (int held : {cap, reach}) {
      ProbeMemory need;
      arrange(need, reach, held);
      const size_t temporary = need.device.bytes <= slab ? 0 : need.device.bytes;
      const size_t host = size_add(need.mixed_host, need.host.bytes);
      if (host > (256u << 20) || !room(double(host) / (rates.pin_gbps * 1e6) + 1)) break;
      if (temporary > available || (!share_prefix(need) && need.mixed_device > available - temporary)) continue;
      capacity = reach;
      scratch_positions = held;
      sized = need;
      break;
    }
  }
  if (capacity < e.round_at + widest) throw std::runtime_error("short Strata depth exceeds memory or time budget");
  ProbeMemory mem;
  mem.device.base = workspace(sized.device.bytes);
  if (share_prefix(sized)) {
    claim_slab();
    mem.slab_pieces = m->prefill_slab->handles.data() + (slab - sized.mixed_device) / gran;
  } else if (work.allocation && work.lock.owns_lock()) {
    work.lock.unlock();
  }
  check_deadline(deadline);
  if (sized.host.bytes) {
    CK(cudaHostAlloc(&work.pinned, sized.host.bytes, cudaHostAllocMapped));
    touch_pages(work.pinned, sized.host.bytes, deadline);
    CK(cudaHostGetDevicePointer(&mem.host.base, work.pinned, 0));
  }
  arrange(mem, capacity, scratch_positions);
  DevParams params{};
  int initialized = 0, previous_depth = 0;
  double short_ms = 0, previous_ms = 0;
  double bytes_per_pos = 0, exact_bytes = 0;  // one invocation per shape, independent of its model visit count
  for (const Shape& shape : shapes) {
    exact_bytes += 2.0 * double(shape.row_bytes() + (shape.fp8 ? shape.nkv * sizeof(float) : 0));
    bytes_per_pos += 2.0 * double(shape.code_bytes() + shape.nkv * sizeof(__half2));
  }
  bytes_per_pos += exact_bytes;
  const double teardown_ms = 1 + double(sized.host.bytes + sized.mixed_host) / (rates.pin_gbps * 1e6);
  size_t measured = 0;
  for (int depth : probe.depths) {
    if (depth <= 0 || depth > capacity - widest) continue;
    const bool warm = !measured;
    // The paired passes a depth is timed in (exact, the copy, the copy, exact each).  The short depth prices the rest
    // of every round and its launches last tens of microseconds, a GPU's clocks still waking among them: one pass
    // discarded, then kShortPasses.  A deep depth: kDeepPasses, so that plain decoding's ratio (the copy 9-10% slower
    // at 16K-32K on an RTX 5090, a hair from the rule's line) does not cross the line on one pair's noise.
    constexpr int kShortPasses = 5, kDeepPasses = 3;
    const int passes = warm ? 1 + kShortPasses : kDeepPasses;
    const int reach = depth + widest;
    const double traffic_ms = bytes_per_pos * reach / (rates.device_gbps * 1e6);
    // Use the short launch time as an intercept. Multiplying its fixed launch costs by deep/64 would rule out
    // the very first deep measurement. Subsequent depths also have an observed slope.
    double estimate = short_ms * passes;
    for (const auto& w : e.widths) estimate += traffic_ms * w.rows * (2 * passes + int(warm));
    if (previous_depth > e.round_at)
      estimate = short_ms * passes + std::max(0.0, previous_ms - short_ms * passes) * reach / (previous_depth + widest);
    estimate += bytes_per_pos * std::max(0, reach - initialized) / (rates.device_gbps * 1e6);
    // The incremental fill of the host suffix, and selected exact pairs read back across the link.
    const double host_bytes = std::max(0, reach - std::max(initialized, split)) * exact_bytes;
    double gather_bytes = 0;
    if (reach > split) {
      const double host_share = double(reach - split) / reach;
      for (const auto& w : e.widths)
        gather_bytes += (2 + int(warm)) * double(w.rows) * 2 * sc.how.groups(reach) * host_share * exact_bytes;
    }
    estimate += (host_bytes + gather_bytes) / (std::min(e.copy_gbps, e.stage_gbps) * 1e6);
    if (!room(estimate + teardown_ms) || (measured > 1 && measuring() >= probe.target_ms)) {
      if (warm) break;
      continue;
    }
    params.position = depth;
    CK(cudaMemcpyAsync(p, &params, sizeof(params), cudaMemcpyHostToDevice, timing.stream));
    for (size_t i = 0; i < shapes.size(); ++i) {
      if (!room()) break;
      fill_layer(work.layers[i], shapes[i], initialized, depth + widest, rows, m->need.proj, timing.stream);
    }
    initialized = std::max(initialized, depth + widest);
    CK(cudaStreamSynchronize(timing.stream));
    if (warm) {
      // The first launch of each kernel measured, eagerly, with nothing else of the device's in flight: it loads the
      // kernel's module (CUDA's lazy loading: attention_strata's took 481-489 ms on an RTX 5090, driver 620.70.10, a
      // probe's whole budget twice over) and no part of the measurement, so outside the budget, the deadline moved by
      // as long.  A launch at the short depth: no position from host memory, so a slow link cannot stretch it.
      // Then each sample's launches captured once as a graph, timed as a round's graph runs them: launched eagerly
      // after lazy loading, the copy's kernels ran 25-40% slower and their pairs up to 40% apart (RTX 5090), where
      // the same kernels after eager loading, or in a round's graph, do not.
      const auto warm_start = Clock::now();
      CK(cudaDeviceSynchronize());
      if (probe.warm_only) {
        // Nothing to measure: each sample's launches captured, their kernels' modules loaded, nothing run.
        for (const auto& w : e.widths)
          for (size_t i = 0; i < shapes.size(); ++i)
            for (bool copy : {false, true}) {
              cudaGraph_t graph = capture_attention(m, shapes[i], work.layers[i], sc, p, timing.stream, w.rows, copy);
              load_graph_kernels(graph);
              cudaGraphDestroy(graph);
            }
        warm_ms = since(warm_start);
        return false;
      }
      for (const auto& w : e.widths)
        for (size_t i = 0; i < shapes.size(); ++i)
          for (bool copy : {false, true}) {
            run_sample(m, shapes[i], work.layers[i], sc, p, timing, w.rows, copy, nullptr);
            work.graphs.push_back(capture_sample(m, shapes[i], work.layers[i], sc, p, timing.stream, w.rows, copy));
          }
      warm_ms = since(warm_start);
      deadline = deadline_after(probe.budget_ms + warm_ms);
    }
    if (!room(teardown_ms + (warm ? estimate : 0))) break;
    const auto timed_start = Clock::now();
    std::vector<strata_profile::Point> points;
    // Each method's median of the passes; the spread, at the short depth the middle passes' range over the median, at a
    // deep one the median pass's pair disagreement.
    auto spread = [](double a, double b) { return std::abs(a - b) / std::min(a, b); };
    for (size_t wi = 0; wi < e.widths.size(); ++wi) {
      const auto& w = e.widths[wi];
      std::vector<double> exact, copy, paired;
      bool cut = false;
      for (int pass = 0; pass < passes && !cut; ++pass) {
        double sums[4]{};
        for (size_t i = 0; i < shapes.size() && !cut; ++i)
          for (int j = 0; j < 4 && !cut; ++j) {
            if (!room()) {
              cut = true;
              break;
            }
            const bool through_copy = j == 1 || j == 2;
            const cudaGraphExec_t graph = work.graphs[(wi * shapes.size() + i) * 2 + (through_copy ? 1 : 0)];
            sums[j] += shapes[i].visits * run_sample(m, shapes[i], work.layers[i], sc, p, timing, w.rows, through_copy,
                                                     graph);
          }
        if (cut || (warm && pass == 0)) continue;
        exact.push_back((sums[0] + sums[3]) / 2);
        copy.push_back((sums[1] + sums[2]) / 2);
        paired.push_back(std::max(spread(sums[0], sums[3]), spread(sums[1], sums[2])));
      }
      if (cut) break;
      std::sort(exact.begin(), exact.end());
      std::sort(copy.begin(), copy.end());
      std::sort(paired.begin(), paired.end());
      const size_t mid = exact.size() / 2;
      const auto middle = [&](const std::vector<double>& v) { return (v[mid + 1] - v[mid - 1]) / v[mid]; };
      const double noise = warm ? std::max(middle(exact), middle(copy)) : paired[mid];
      points.push_back({depth, w.rows, exact[mid], copy[mid], noise});
    }
    if (points.size() != e.widths.size()) break;
    e.points.insert(e.points.end(), points.begin(), points.end());
    if (warm) short_ms = since(timed_start) / passes;  // one pass's: a deep depth's intercept
    previous_ms = since(timed_start);
    previous_depth = depth;
    ++measured;
  }
  if (work.lock.owns_lock() && m->prefill_ev) CK(cudaEventRecord(m->prefill_ev, timing.stream));
  CK(work.release());
  for (auto& b : work.layers) {
    b.mixed_k.close();
    b.mixed_v.close();
  }
  if (!measured) throw std::runtime_error("deadline before first Strata measurement");
  e.complete = measured == probe.depths.size();
  return true;
}

}  // namespace

bool probe_strata(flyx_bmodel* m, const flyx_seq_layout& layout, const ResolvedPlacement& placed,
                  const StrataProbe& probe, strata_profile::Evidence* out, double* warm_ms, std::string* why) {
  const auto start = Clock::now();
  bool ok = false;
  double warm = 0;
  auto failed = [&](const char* reason) noexcept {
    cudaGetLastError();
    if (out) {
      out->points.clear();
      out->complete = false;
    }
    try {
      if (why) *why = reason;
    } catch (...) {}  // reporting a host allocation failure may itself need memory
  };
  try {
    if (why) why->clear();
    if (!m || !out) throw std::invalid_argument("missing model or Strata evidence");
    *out = {};
    ok = measure_probe(m, layout, placed, probe, *out, start, warm);
  } catch (const std::exception& ex) {
    failed(ex.what());
  } catch (...) {
    failed("Strata probe failed");
  }
  if (warm_ms) *warm_ms = warm;
  if (out) out->wall_ms = std::max(0.0, since(start) - warm);
  return ok;
}

}  // namespace flyx::cuda
