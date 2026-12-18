// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// TransferEngine on the device: CudaTransferBackend's three copy streams, pooled events and host workers running
// random passes (fence_program.h's PassDescription) end to end.  Every pass moves real bytes: pinned, pageable
// (a CPU stage through the pinned ring) and disk-sourced (a read, a stage) pulls into a reused arena, allocations and
// write-backs the compute produces, resident reads, external offers, evictions of the pool slots the pass clobbers
// (pinned straight to the host copy; pageable through a bounce and a drain), tail restores of those slots from the
// evicted host copies (chunked on the background stream, a pageable one after its host phase), a critical run_now and
// a bounced device-to-device move mid-pass.  The compute checks every byte it reads against the plan's sequential
// meaning after a delay, so an unordered copy shows as a wrong word; at the end the write-backs, the evicted host
// copies and the restored slots are checked.  A program with its pull-after-compute waits dropped must be caught.
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/cuda_transfer_backend.h"
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace flyx::cuda::transfer_test {
cudaError_t launch_region(uint32_t* words, size_t n, uint32_t seed, bool write, unsigned* errors,
                          unsigned long long delay_cycles, cudaStream_t stream);
}  // namespace flyx::cuda::transfer_test

namespace {

using namespace flyx::cuda::paged;
using flyx::cuda::transfer_test::launch_region;

int g_failed = 0;

#define EXPECT(cond)                                                          \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
      ++g_failed;                                                             \
    }                                                                         \
  } while (0)

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CKT(x) ck((x), #x)

uint32_t pattern_word(uint32_t seed, size_t i) {
  return seed * 0x9E3779B1u + uint32_t(i) * 0x85EBCA77u + uint32_t(i >> 7);
}
void fill(void* p, size_t bytes, uint32_t seed) {
  auto* w = static_cast<uint32_t*>(p);
  for (size_t i = 0; i < bytes / 4; ++i) w[i] = pattern_word(seed, i);
}
size_t count_bad(const void* p, size_t bytes, uint32_t seed) {
  const auto* w = static_cast<const uint32_t*>(p);
  size_t bad = 0;
  for (size_t i = 0; i < bytes / 4; ++i) bad += w[i] != pattern_word(seed, i);
  return bad;
}

// Seeds of the patterns: a pull's source, what a compute produces, a workspace, a resident range, a pool slot's decode
// data (its object), run_now's source.
constexpr uint32_t kPullSeed = 1000, kWorkspaceSeed = 3000, kProducedSeed = 5000, kResidentSeed = 7000;
constexpr uint32_t kRunNowSeed = 8000, kObjectSeed = 9000;
constexpr size_t kAlign = 256;

// One device block and one pinned block for every pass (bump-allocated, reset per pass): no allocation per pass.
struct Memory {
  uint8_t* dev = nullptr;
  size_t dev_bytes = 0;
  uint8_t* pinned = nullptr;
  size_t pinned_bytes = 0, pinned_used = 0;
  unsigned* errors = nullptr;

  Memory(size_t device_bytes, size_t host_bytes) : dev_bytes(device_bytes), pinned_bytes(host_bytes) {
    CKT(flyx::cuda::cuda_alloc_device(&dev, dev_bytes));
    CKT(flyx::cuda::cuda_alloc_device(&errors, sizeof(unsigned)));
    CKT(flyx::cuda::cuda_alloc_pinned(&pinned, pinned_bytes));
  }
  ~Memory() {
    (void)cudaDeviceSynchronize();
    (void)cudaFree(dev);
    (void)cudaFree(errors);
    (void)cudaFreeHost(pinned);
  }
  Memory(const Memory&) = delete;
  Memory& operator=(const Memory&) = delete;
  uint8_t* pin(size_t bytes) {
    const size_t at = (pinned_used + kAlign - 1) / kAlign * kAlign;
    if (at + bytes > pinned_bytes) throw std::runtime_error("test pinned block exhausted");
    pinned_used = at + bytes;
    return pinned + at;
  }
};

// A pass with its device layout and the bytes behind each host-side name the program uses.
struct Plan {
  PassDescription pass;
  size_t slot_bytes = 0;
  int slots = 0, residents = 0;
  size_t resident_off = 0, workspace_off = 0, offer_off = 0, run_now_off = 0, bounced_off = 0, device_bytes = 0;
  std::vector<int> resident_of_piece;  // kResident pieces: which resident range
  std::vector<int> offer_register_step;
  std::vector<int> object_pageable;    // per slot (its object): -1 not clobbered
  std::vector<int> restored;           // per slot: a tail restore brings its decode data back
  int custom_step = -1;                // run_now and the bounced move happen before compute(custom_step)
  unsigned long long delay_cycles = 20000;
};

struct Buffers {
  std::vector<uint8_t*> pinned_src;                  // per piece
  std::vector<std::vector<uint8_t>> pageable_src;    // per piece (pageable)
  std::vector<std::vector<uint8_t>> file, disk_buf;  // per piece (disk)
  std::vector<uint8_t*> ring;
  std::vector<uint8_t*> wb_host;      // per piece
  std::vector<uint8_t*> obj_pinned;   // per object (slot)
  std::vector<std::vector<uint8_t>> obj_pageable;
  std::vector<uint8_t*> evict_bounce;  // per clobber
  std::vector<uint8_t*> tail_bounce;   // per tail restore
  uint8_t* run_now_src = nullptr;
  uint8_t* d2d_bounce = nullptr;
};

Buffers make_buffers(const Plan& plan, Memory& mem) {
  const PassDescription& d = plan.pass;
  Buffers b;
  const size_t np = d.pieces.size();
  b.pinned_src.assign(np, nullptr);
  b.pageable_src.resize(np);
  b.file.resize(np);
  b.disk_buf.resize(np);
  b.wb_host.assign(np, nullptr);
  size_t staged = 0;
  for (size_t i = 0; i < np; ++i) {
    const PassPiece& pc = d.pieces[i];
    if (pc.kind == PassPieceKind::kPull) {
      switch (pc.source) {
        case PullSource::kPinned:
          b.pinned_src[i] = mem.pin(pc.bytes);
          fill(b.pinned_src[i], pc.bytes, kPullSeed + uint32_t(i));
          break;
        case PullSource::kPageable:
          b.pageable_src[i].resize(pc.bytes);
          fill(b.pageable_src[i].data(), pc.bytes, kPullSeed + uint32_t(i));
          ++staged;
          break;
        case PullSource::kDisk:
          b.file[i].resize(pc.bytes);
          fill(b.file[i].data(), pc.bytes, kPullSeed + uint32_t(i));
          b.disk_buf[i].assign(pc.bytes, 0xEE);
          ++staged;
          break;
        case PullSource::kExternalOffer: break;
      }
    }
    if (pc.kind == PassPieceKind::kWriteBack) {
      b.wb_host[i] = mem.pin(pc.bytes);
      std::memset(b.wb_host[i], 0xAB, pc.bytes);
    }
  }
  const size_t ring_count = d.ring_slots > 0 ? size_t(d.ring_slots) : staged;
  for (size_t r = 0; r < ring_count; ++r) b.ring.push_back(mem.pin(plan.slot_bytes));
  b.obj_pinned.assign(size_t(plan.slots), nullptr);
  b.obj_pageable.resize(size_t(plan.slots));
  for (int k = 0; k < plan.slots; ++k) {
    // The host copy starts as garbage: only the eviction gives it the slot's decode data.
    if (plan.object_pageable[size_t(k)] == 0) {
      b.obj_pinned[size_t(k)] = mem.pin(plan.slot_bytes);
      std::memset(b.obj_pinned[size_t(k)], 0xCD, plan.slot_bytes);
    } else if (plan.object_pageable[size_t(k)] == 1) {
      b.obj_pageable[size_t(k)].assign(plan.slot_bytes, 0xCD);
    }
  }
  for (const PassClobber& c : d.clobbers) b.evict_bounce.push_back(c.pageable ? mem.pin(c.bytes) : nullptr);
  for (const PassTailRestore& t : d.tails) b.tail_bounce.push_back(t.pageable ? mem.pin(t.bytes) : nullptr);
  b.run_now_src = mem.pin(plan.slot_bytes);
  fill(b.run_now_src, plan.slot_bytes, kRunNowSeed);
  b.d2d_bounce = mem.pin(plan.slot_bytes);
  return b;
}

CudaTransferBackend::Hooks make_hooks(const Plan& plan, Buffers& b, uint8_t* dev) {
  const PassDescription& d = plan.pass;
  CudaTransferBackend::Hooks h;
  h.enqueue_copy = [&d, &b, dev](const FenceOp& op, size_t lo, size_t bytes, cudaStream_t stream) {
    const size_t i = size_t(op.source);
    switch (op.kind) {
      case FenceOpKind::kPull: {
        const PassPiece& pc = d.pieces[i];
        const uint8_t* src = op.ring_slot >= 0 ? b.ring.at(size_t(op.ring_slot)) : b.pinned_src[i];
        CKT(cudaMemcpyAsync(dev + pc.offset + lo, src + lo, bytes, cudaMemcpyHostToDevice, stream));
        break;
      }
      case FenceOpKind::kWriteBack: {
        const PassPiece& pc = d.pieces[i];
        CKT(cudaMemcpyAsync(b.wb_host[i] + lo, dev + pc.offset + lo, bytes, cudaMemcpyDeviceToHost, stream));
        break;
      }
      case FenceOpKind::kEvict: {
        const PassClobber& c = d.clobbers[i];
        uint8_t* dst = c.pageable ? b.evict_bounce[i] : b.obj_pinned[size_t(c.object)];
        CKT(cudaMemcpyAsync(dst + lo, dev + c.offset + lo, bytes, cudaMemcpyDeviceToHost, stream));
        break;
      }
      case FenceOpKind::kTailRestore: {
        const PassTailRestore& t = d.tails[i];
        const uint8_t* src = t.pageable ? b.tail_bounce[i] : b.obj_pinned[size_t(t.object)];
        CKT(cudaMemcpyAsync(dev + t.offset + lo, src + lo, bytes, cudaMemcpyHostToDevice, stream));
        break;
      }
      default: throw std::logic_error(std::string("enqueue_copy: unexpected op ") + op_kind_name(op.kind));
    }
  };
  h.run_host = [&d, &b](const FenceOp& op, bool host_phase) {
    const size_t i = size_t(op.source);
    if (host_phase) {
      const PassTailRestore& t = d.tails[i];
      std::memcpy(b.tail_bounce[i], b.obj_pageable[size_t(t.object)].data(), t.bytes);
      return;
    }
    switch (op.kind) {
      case FenceOpKind::kDiskRead: std::memcpy(b.disk_buf[i].data(), b.file[i].data(), b.file[i].size()); break;
      case FenceOpKind::kStage: {
        const PassPiece& pc = d.pieces[i];
        const uint8_t* from = pc.source == PullSource::kDisk ? b.disk_buf[i].data() : b.pageable_src[i].data();
        std::memcpy(b.ring.at(size_t(op.ring_slot)), from, pc.bytes);
        break;
      }
      case FenceOpKind::kDrain: {
        const PassClobber& c = d.clobbers[i];
        std::memcpy(b.obj_pageable[size_t(c.object)].data(), b.evict_bounce[i], c.bytes);
        break;
      }
      default: throw std::logic_error(std::string("run_host: unexpected op ") + op_kind_name(op.kind));
    }
  };
  return h;
}

// Random passes whose byte ranges have one meaning in plan order: an arena of `slots` slots, each holding one piece
// at a time (a slot is reused once its last reader is earlier than the new piece's step), the pool slots' decode data
// clobbered at their first write and restored after their last read.
Plan random_plan(std::mt19937_64& rng) {
  auto pick = [&](int lo, int hi) { return int(std::uniform_int_distribution<int>(lo, hi)(rng)); };
  auto chance = [&](double p) { return std::uniform_real_distribution<double>(0, 1)(rng) < p; };
  Plan plan;
  PassDescription& d = plan.pass;
  d.num_steps = pick(3, 20);
  d.pull_ahead = pick(1, 3);
  d.stage_ahead = pick(0, 2);
  d.ring_slots = chance(0.3) ? 0 : pick(1, 4);
  plan.slot_bytes = size_t(pick(1, 16)) * 16 * 1024;
  plan.slots = pick(3, 12);
  plan.residents = pick(1, 3);
  const int n = d.num_steps;
  const size_t S = plan.slot_bytes;
  std::vector<int> free_after(size_t(plan.slots), -1), first_write(size_t(plan.slots), -1);
  auto piece_bytes = [&] { return size_t(pick(1, int(S / kAlign))) * kAlign; };
  auto take_slot = [&](int step) -> int {
    std::vector<int> free;
    for (int k = 0; k < plan.slots; ++k)
      if (free_after[size_t(k)] < step) free.push_back(k);
    if (free.empty()) return -1;
    return free[size_t(pick(0, int(free.size()) - 1))];
  };
  auto occupy = [&](int k, int step, int last) {
    free_after[size_t(k)] = last;
    if (first_write[size_t(k)] < 0) first_write[size_t(k)] = step;
  };
  plan.resident_off = size_t(plan.slots) * S;
  plan.workspace_off = plan.resident_off + size_t(plan.residents) * S;
  plan.offer_off = plan.workspace_off + S;
  const int max_offers = 3;
  plan.run_now_off = plan.offer_off + size_t(max_offers) * S;
  plan.bounced_off = plan.run_now_off + S;
  plan.device_bytes = plan.bounced_off + S;
  for (int s = 0; s < n; ++s) {
    const int pulls = pick(0, 2);
    for (int k = 0; k < pulls; ++k) {
      const int slot = take_slot(s);
      if (slot < 0) break;
      PassPiece pc;
      pc.kind = PassPieceKind::kPull;
      pc.step = s;
      pc.last_use = std::min(n - 1, s + pick(0, 2));
      pc.offset = size_t(slot) * S;
      pc.bytes = piece_bytes();
      const int src = pick(0, 2);
      pc.source = src == 0 ? PullSource::kPinned : src == 1 ? PullSource::kPageable : PullSource::kDisk;
      occupy(slot, s, pc.last_use);
      d.pieces.push_back(pc);
    }
    if (chance(0.4)) {
      const int slot = take_slot(s);
      if (slot >= 0) {
        PassPiece pc;
        pc.kind = PassPieceKind::kAllocate;
        pc.step = s;
        pc.last_use = std::min(n - 1, s + pick(0, 2));
        pc.offset = size_t(slot) * S;
        pc.bytes = piece_bytes();
        occupy(slot, s, pc.last_use);
        d.pieces.push_back(pc);
      }
    }
    if (chance(0.3)) {
      const int slot = take_slot(s);
      if (slot >= 0) {
        PassPiece pc;
        pc.kind = PassPieceKind::kWriteBack;
        pc.step = s;
        pc.offset = size_t(slot) * S;
        pc.bytes = piece_bytes();
        occupy(slot, s, s);
        d.pieces.push_back(pc);
      }
    }
    if (chance(0.5)) {
      PassPiece pc;
      pc.kind = PassPieceKind::kResident;
      pc.step = s;
      const int r = pick(0, plan.residents - 1);
      pc.offset = plan.resident_off + size_t(r) * S;
      pc.bytes = S;
      plan.resident_of_piece.resize(d.pieces.size() + 1, -1);
      plan.resident_of_piece.back() = r;
      d.pieces.push_back(pc);
    }
    if (chance(0.5)) {
      PassPiece pc;
      pc.kind = PassPieceKind::kWorkspace;
      pc.step = s;
      pc.offset = plan.workspace_off;
      pc.bytes = piece_bytes();
      d.pieces.push_back(pc);
    }
  }
  // External offers: ranges nothing else touches, registered at or before their step.
  d.num_offers = pick(0, max_offers);
  for (int o = 0; o < d.num_offers; ++o) {
    PassPiece pc;
    pc.kind = PassPieceKind::kPull;
    pc.source = PullSource::kExternalOffer;
    pc.offer = o;
    pc.step = pick(0, n - 1);
    pc.last_use = pc.step;
    pc.offset = plan.offer_off + size_t(o) * S;
    pc.bytes = piece_bytes();
    plan.offer_register_step.push_back(pick(0, pc.step));
    d.pieces.push_back(pc);
  }
  plan.resident_of_piece.resize(d.pieces.size(), -1);
  // Pool slots: each slot first written in the pass held decode data (its object) the pass evicts at the first write
  // and, for most, restores after its last read.
  plan.object_pageable.assign(size_t(plan.slots), -1);
  plan.restored.assign(size_t(plan.slots), 0);
  for (int k = 0; k < plan.slots; ++k) {
    if (first_write[size_t(k)] < 0 || !chance(0.7)) continue;
    PassClobber c;
    c.object = k;
    c.first_write_step = first_write[size_t(k)];
    c.offset = size_t(k) * S;
    c.bytes = S;
    c.evict = true;
    c.pageable = chance(0.5);
    plan.object_pageable[size_t(k)] = c.pageable ? 1 : 0;
    d.clobbers.push_back(c);
    if (chance(0.7)) {
      PassTailRestore t;
      t.object = k;
      t.release_step = free_after[size_t(k)];
      t.offset = c.offset;
      t.bytes = S;
      t.pageable = c.pageable;
      d.tails.push_back(t);
      plan.restored[size_t(k)] = 1;
    }
  }
  plan.custom_step = pick(0, n - 1);
  return plan;
}

struct RunResult {
  bool compiled = false;
  std::string error;
  unsigned device_errors = 0;
  size_t host_errors = 0;
  TransferEngineStats engine;
  ArbiterStats arbiter;
  size_t ops = 0;
};

// Runs `plan` (or `program`, when given: a program compiled elsewhere, possibly mutated) on the device.
RunResult run_plan(const Plan& plan, Memory& mem, cudaStream_t compute, const ArbiterConfig& cfg,
                   const FenceProgram* program = nullptr) {
  RunResult res;
  if (plan.device_bytes > mem.dev_bytes) throw std::runtime_error("test device block too small");
  mem.pinned_used = 0;
  Buffers b = make_buffers(plan, mem);
  const PassDescription& d = plan.pass;
  const size_t S = plan.slot_bytes;
  // The device: garbage everywhere, the pool slots' decode data, the resident ranges.
  CKT(cudaMemset(mem.dev, 0x5A, plan.device_bytes));
  {
    std::vector<uint8_t> host(S);
    for (const PassClobber& c : d.clobbers) {
      fill(host.data(), S, kObjectSeed + uint32_t(c.object));
      CKT(cudaMemcpy(mem.dev + c.offset, host.data(), S, cudaMemcpyHostToDevice));
    }
    for (int r = 0; r < plan.residents; ++r) {
      fill(host.data(), S, kResidentSeed + uint32_t(r));
      CKT(cudaMemcpy(mem.dev + plan.resident_off + size_t(r) * S, host.data(), S, cudaMemcpyHostToDevice));
    }
    // The external offers' owner copies their bytes ahead (registered at their step below, as a finished offer is).
    for (size_t i = 0; i < d.pieces.size(); ++i) {
      const PassPiece& pc = d.pieces[i];
      if (pc.kind != PassPieceKind::kPull || pc.source != PullSource::kExternalOffer || !pc.bytes) continue;
      fill(host.data(), pc.bytes, kPullSeed + uint32_t(i));
      CKT(cudaMemcpy(mem.dev + pc.offset, host.data(), pc.bytes, cudaMemcpyHostToDevice));
    }
  }
  CKT(cudaMemset(mem.errors, 0, sizeof(unsigned)));
  CKT(cudaDeviceSynchronize());

  CudaTransferBackend backend(compute, make_hooks(plan, b, mem.dev));
  TransferEngine engine(backend, cfg);
  const bool ok = program ? engine.load_program(*program) : engine.compile_pass(d);
  if (!ok) {
    res.error = engine.error();
    return res;
  }
  res.compiled = true;
  res.ops = engine.program().ops.size();
  auto region = [&](size_t off, size_t bytes, uint32_t seed, bool write) {
    CKT(launch_region(reinterpret_cast<uint32_t*>(mem.dev + off), bytes / 4, seed, write, mem.errors,
                      write ? 0 : plan.delay_cycles, compute));
  };
  for (int s = 0; s < d.num_steps; ++s) {
    for (size_t o = 0; o < plan.offer_register_step.size(); ++o)
      if (plan.offer_register_step[o] == s) engine.register_external_offer(int(o));
    engine.on_step_begin(s);
    if (s == plan.custom_step) {
      // A critical copy outside the program, after the previous step's compute, and a bounced device-to-device move
      // of resident range 0; this step's compute waits for both.
      std::vector<FenceRef> after;
      if (s > 0) after.push_back(engine.token_of(engine.program().compute_op[size_t(s - 1)]));
      const TransferToken now = engine.run_now(after, [&](void* st) {
        CKT(cudaMemcpyAsync(mem.dev + plan.run_now_off, b.run_now_src, S, cudaMemcpyHostToDevice,
                            static_cast<cudaStream_t>(st)));
      });
      backend.stream_wait(FenceStream::kCompute, fence_ref(now));
      const TransferToken moved = engine.submit_bounced_d2d(
          {},
          [&](void* st) {
            CKT(cudaMemcpyAsync(b.d2d_bounce, mem.dev + plan.resident_off, S, cudaMemcpyDeviceToHost,
                                static_cast<cudaStream_t>(st)));
          },
          [&](void* st) {
            CKT(cudaMemcpyAsync(mem.dev + plan.bounced_off, b.d2d_bounce, S, cudaMemcpyHostToDevice,
                                static_cast<cudaStream_t>(st)));
          });
      backend.stream_wait(FenceStream::kCompute, fence_ref(moved));
    }
    engine.wait_critical_for_compute(s);
    for (size_t i = 0; i < d.pieces.size(); ++i) {
      const PassPiece& pc = d.pieces[i];
      if (!pc.bytes) continue;
      const int last = pc.last_use < 0 ? pc.step : pc.last_use;
      switch (pc.kind) {
        case PassPieceKind::kPull:
          if (pc.step <= s && s <= last) region(pc.offset, pc.bytes, kPullSeed + uint32_t(i), false);
          break;
        case PassPieceKind::kAllocate:
          if (pc.step == s) region(pc.offset, pc.bytes, kProducedSeed + uint32_t(i), true);
          else if (pc.step < s && s <= last) region(pc.offset, pc.bytes, kProducedSeed + uint32_t(i), false);
          break;
        case PassPieceKind::kWriteBack:
          if (pc.step == s) region(pc.offset, pc.bytes, kProducedSeed + uint32_t(i), true);
          break;
        case PassPieceKind::kWorkspace:
          if (pc.step == s) region(pc.offset, pc.bytes, kWorkspaceSeed + uint32_t(s), true);
          break;
        case PassPieceKind::kResident:
          if (pc.step == s)
            region(pc.offset, pc.bytes, kResidentSeed + uint32_t(plan.resident_of_piece[i]), false);
          break;
      }
    }
    if (s == plan.custom_step) {
      region(plan.run_now_off, S, kRunNowSeed, false);
      region(plan.bounced_off, S, kResidentSeed, false);
    }
    engine.on_step_end(s);
  }
  engine.finish_pass();
  CKT(cudaStreamSynchronize(compute));
  CKT(cudaDeviceSynchronize());
  CKT(cudaMemcpy(&res.device_errors, mem.errors, sizeof(unsigned), cudaMemcpyDeviceToHost));
  // Write-backs reached the host; the evictions saved each slot's decode data; restored slots hold it again.
  for (size_t i = 0; i < d.pieces.size(); ++i) {
    const PassPiece& pc = d.pieces[i];
    if (pc.kind == PassPieceKind::kWriteBack && pc.bytes)
      res.host_errors += count_bad(b.wb_host[i], pc.bytes, kProducedSeed + uint32_t(i));
  }
  std::vector<uint8_t> slot(S);
  for (int k = 0; k < plan.slots; ++k) {
    const int pageable = plan.object_pageable[size_t(k)];
    if (pageable < 0) continue;
    const uint8_t* host = pageable ? b.obj_pageable[size_t(k)].data() : b.obj_pinned[size_t(k)];
    res.host_errors += count_bad(host, S, kObjectSeed + uint32_t(k));
    if (plan.restored[size_t(k)]) {
      CKT(cudaMemcpy(slot.data(), mem.dev + size_t(k) * S, S, cudaMemcpyDeviceToHost));
      res.host_errors += count_bad(slot.data(), S, kObjectSeed + uint32_t(k));
    }
  }
  res.engine = engine.stats();
  res.arbiter = engine.arbiter().stats();
  return res;
}

uint64_t test_seed() {
  const char* s = std::getenv("FLYX_OPS_SEED");
  return s && *s ? std::strtoull(s, nullptr, 10) : 20261218ull;
}

void test_random_passes(Memory& mem, cudaStream_t compute) {
  const uint64_t seed = test_seed();
  std::mt19937_64 rng(seed);
  const int runs = 300;
  int compiled = 0;
  uint64_t ops = 0, waits = 0, chunks = 0, beside = 0, offers = 0, clobbers = 0, tails = 0, staged = 0, disk = 0;
  uint64_t custom = 0;
  int max_bg = 0;
  for (int r = 0; r < runs; ++r) {
    const Plan plan = random_plan(rng);
    ArbiterConfig cfg;
    cfg.max_background_chunks = 2;
    cfg.background_chunk_bytes = size_t(1 + r % 4) * 16 * 1024;
    const RunResult res = run_plan(plan, mem, compute, cfg);
    if (!res.compiled) {
      std::fprintf(stderr, "run %d: the pass did not compile: %s\n", r, res.error.c_str());
      ++g_failed;
      continue;
    }
    ++compiled;
    if (res.device_errors || res.host_errors) {
      std::fprintf(stderr, "run %d (seed %llu): %u wrong words read by compute, %zu wrong words after the pass\n", r,
                   (unsigned long long)seed, res.device_errors, res.host_errors);
      ++g_failed;
    }
    ops += res.ops;
    waits += res.engine.stream_waits;
    custom += res.engine.custom_ops;
    chunks += res.arbiter.background_chunks;
    beside += res.arbiter.background_beside_critical;
    max_bg = std::max(max_bg, res.arbiter.max_background_in_flight);
    offers += uint64_t(plan.pass.num_offers);
    clobbers += plan.pass.clobbers.size();
    tails += plan.pass.tails.size();
    for (const PassPiece& pc : plan.pass.pieces) {
      if (pc.kind != PassPieceKind::kPull) continue;
      staged += pc.source == PullSource::kPageable || pc.source == PullSource::kDisk;
      disk += pc.source == PullSource::kDisk;
    }
  }
  EXPECT(compiled == runs);
  EXPECT(max_bg <= 2);
  // No restore here is one a later pull overwrites, so none inherits criticality: none goes beside a critical pull.
  EXPECT(beside == 0);
  EXPECT(chunks > tails);
  EXPECT(waits > 0);
  std::printf(
      "cuda_transfer_backend: %d random passes on the device (seed %llu): %llu ops, %llu GPU event waits, %llu staged "
      "pulls (%llu from disk), %llu external offers, %llu evictions, %llu tail restores in %llu background chunks "
      "(at most %d in flight, %llu beside a critical pull), %llu custom copies; 0 wrong words\n",
      compiled, (unsigned long long)seed, (unsigned long long)ops, (unsigned long long)waits,
      (unsigned long long)staged, (unsigned long long)disk, (unsigned long long)offers, (unsigned long long)clobbers,
      (unsigned long long)tails, (unsigned long long)chunks, max_bg, (unsigned long long)beside,
      (unsigned long long)custom);
}

// A tight ring (two slots, pull_ahead 1, one pinned pull a step): each pull overwrites the slot compute(s - 1) reads.
// The compiled program runs clean; with its pull-after-compute waits dropped, the slow compute reads the next pull's
// bytes and the test sees it.
void test_dropped_waits_are_caught(Memory& mem, cudaStream_t compute) {
  Plan plan;
  PassDescription& d = plan.pass;
  d.num_steps = 32;
  d.pull_ahead = 1;
  plan.slot_bytes = 256 * 1024;
  plan.slots = 2;
  plan.residents = 1;
  plan.resident_off = 2 * plan.slot_bytes;
  plan.workspace_off = plan.resident_off + plan.slot_bytes;
  plan.offer_off = plan.workspace_off + plan.slot_bytes;
  plan.run_now_off = plan.offer_off;
  plan.bounced_off = plan.run_now_off + plan.slot_bytes;
  plan.device_bytes = plan.bounced_off + plan.slot_bytes;
  plan.object_pageable.assign(2, -1);
  plan.restored.assign(2, 0);
  plan.delay_cycles = 2000000;  // about a millisecond a step: the host runs far ahead of the device
  for (int s = 0; s < d.num_steps; ++s) {
    PassPiece pc;
    pc.kind = PassPieceKind::kPull;
    pc.step = s;
    pc.last_use = s;
    pc.offset = size_t(s % 2) * plan.slot_bytes;
    pc.bytes = plan.slot_bytes;
    pc.source = PullSource::kPinned;
    d.pieces.push_back(pc);
  }
  plan.resident_of_piece.assign(d.pieces.size(), -1);
  const FenceCompileResult compiled = compile_fence_program(d);
  EXPECT(compiled.ok);
  if (!compiled.ok) return;
  const RunResult clean = run_plan(plan, mem, compute, {});
  EXPECT(clean.compiled && clean.device_errors == 0 && clean.host_errors == 0);
  FenceProgram broken = compiled.program;
  size_t dropped = 0;
  for (FenceOp& op : broken.ops) {
    if (op.kind != FenceOpKind::kPull) continue;
    const size_t before = op.waits.size();
    op.waits.erase(std::remove_if(op.waits.begin(), op.waits.end(),
                                  [](const FenceRef& w) { return w.stream == FenceStream::kCompute; }),
                   op.waits.end());
    dropped += before - op.waits.size();
  }
  EXPECT(dropped > 0);
  const RunResult bad = run_plan(plan, mem, compute, {}, &broken);
  EXPECT(bad.compiled);
  EXPECT(bad.device_errors > 0);
  std::printf("cuda_transfer_backend: tight ring: compiled program 0 wrong words; %zu pull-after-compute waits dropped: "
              "%u wrong words caught\n",
              dropped, bad.device_errors);
}

// The backend refuses what it cannot do, and a host op's failure reaches the thread driving the pass.
void test_backend_errors(Memory& mem, cudaStream_t compute) {
  CudaTransferBackend::Hooks hooks;
  bool threw = false;
  try {
    CudaTransferBackend missing(compute, hooks);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT(threw);

  hooks.enqueue_copy = [](const FenceOp&, size_t, size_t, cudaStream_t) {};
  hooks.run_host = [](const FenceOp& op, bool) {
    if (op.kind == FenceOpKind::kStage) throw std::runtime_error("stage failed");
  };
  {
    CudaTransferBackend backend(compute, hooks);
    threw = false;
    try {
      backend.stream_wait(FenceStream::kCompute, {FenceStream::kH2DCritical, 7});
    } catch (const std::logic_error&) {
      threw = true;
    }
    EXPECT(threw);
    threw = false;
    try {
      (void)backend.stream(FenceStream::kDisk);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    EXPECT(threw);

    PassDescription d;
    d.num_steps = 2;
    PassPiece pc;
    pc.kind = PassPieceKind::kPull;
    pc.step = 1;
    pc.bytes = 4096;
    pc.source = PullSource::kPageable;
    d.pieces.push_back(pc);
    TransferEngine engine(backend, {});
    EXPECT(engine.compile_pass(d));
    threw = false;
    try {
      for (int s = 0; s < d.num_steps; ++s) {
        engine.on_step_begin(s);
        engine.wait_critical_for_compute(s);
        engine.on_step_end(s);
      }
      engine.finish_pass();
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()) == "stage failed";
    }
    EXPECT(threw);
  }
  (void)mem;
  CKT(cudaStreamSynchronize(compute));
}

}  // namespace

int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    std::printf("cuda_transfer_backend_test: no CUDA device, skipping\n");
    return 77;
  }
  const auto t0 = std::chrono::steady_clock::now();
  try {
    cudaStream_t compute = nullptr;
    CKT(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    {
      Memory mem(64u << 20, 128u << 20);
      test_backend_errors(mem, compute);
      test_dropped_waits_are_caught(mem, compute);
      test_random_passes(mem, compute);
    }
    CKT(cudaStreamDestroy(compute));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "UNCAUGHT: %s\n", e.what());
    ++g_failed;
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (g_failed) {
    std::fprintf(stderr, "cuda_transfer_backend_test: %d checks failed (%.1f s)\n", g_failed, s);
    return 1;
  }
  std::printf("cuda_transfer_backend_test: all checks passed (%.1f s)\n", s);
  return 0;
}
