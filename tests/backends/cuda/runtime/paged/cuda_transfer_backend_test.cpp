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
// Then the phase switch's swaps as online batches on one TransferLanes (overlapping restores, evictions, bounced and
// staged moves under delay kernels, deferred publishing, recover after a failure; 0 wrong words, and wrong words
// without order_batch on a device whose copies can overtake each other across streams), and the background lane's tail restores after compute marks beside critical copies, a
// low-zone stop and a cancel.
#include "backends/cuda/runtime/cuda_alloc.h"
#include "backends/cuda/runtime/paged/cuda_transfer_backend.h"
#include "backends/cuda/runtime/paged/transfer_engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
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
  hooks.enqueue_copy = [](const FenceOp&, size_t, size_t, cudaStream_t) {};
  bool threw = false;
  try {
    CudaTransferBackend half(compute, hooks);  // a program's hooks come in pairs (none: no program)
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  EXPECT(threw);
  {
    CudaTransferBackend none(compute);
    threw = false;
    try {
      PassDescription d;
      d.num_steps = 1;
      PassPiece pc;
      pc.kind = PassPieceKind::kPull;
      pc.step = 0;
      pc.bytes = 4;
      pc.source = PullSource::kPageable;
      d.pieces.push_back(pc);
      TransferEngine engine(none);
      if (engine.compile_pass(d)) {
        engine.on_step_begin(0);
        engine.wait_critical_for_compute(0);
        engine.on_step_end(0);
        engine.finish_pass();
      }
    } catch (const std::logic_error&) {
      threw = true;
    }
    EXPECT(threw);  // a host op without run_host is refused when it is issued
  }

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

// ---- Phase-switch swaps on the device ------------------------------------------------------------------------------
// One TransferLanes (the paged runtime's): random online batches on its critical and d2h streams over 64 blocks of a
// device arena: restores (pinned host to blocks), evictions (blocks to fresh pinned copies, published by deferred work
// that checks every word), bounced moves on the critical stream (a block through a pinned bounce to another block),
// moves staged through the d2h stream (the host waits before their H2D half).  Before each batch's copies a delay
// kernel (0x..10x of 20k cycles) holds its stream, so an unordered copy lands inside the other stream's batch; after
// every write a delayed check kernel reads the block on the writing stream.  A block holds pattern_word(seed, i) of
// its seed; the model gives each block its seed in issue order.  `fail`: an exception part-way, the streams drained
// and recover(), then more batches.  `drop_order`: no order_batch (the mutation: wrong words where the device lets
// copies overtake each other across streams).
struct SwapStats {
  uint64_t batches = 0, copies = 0, waits = 0, deferred = 0, recovered = 0;
  size_t host_bad = 0, device_bad = 0, order_bad = 0, lost = 0;
};

constexpr size_t kSwapBlockWords = 4096;  // 16 KiB
constexpr int kSwapBlocks = 64;

void swap_round(TransferLanes& tl, Memory& mem, std::mt19937_64& rng, bool fail, bool drop_order, SwapStats& st) {
  TransferEngine& lanes = tl.engine;
  const FenceStream kH2d = FenceStream::kH2DCritical, kD2h = FenceStream::kD2H;
  cudaStream_t h2d = tl.backend.stream(kH2d), d2h = tl.backend.stream(kD2h);
  const size_t block_bytes = kSwapBlockWords * 4;
  auto* arena = reinterpret_cast<uint32_t*>(mem.dev);
  uint32_t* scratch = arena + kSwapBlocks * kSwapBlockWords;  // words for the delay kernels (one a stream, a gate)
  auto block = [&](int b) { return arena + size_t(b) * kSwapBlockWords; };
  auto pick = [&](int lo, int hi) { return lo + int(rng() % uint64_t(hi - lo + 1)); };
  mem.pinned_used = 0;
  // The arena's starting contents: block b holds seed 100 + b.
  std::vector<uint32_t> seed(kSwapBlocks);
  for (int b = 0; b < kSwapBlocks; ++b) {
    seed[size_t(b)] = 100 + uint32_t(b);
    uint8_t* h = mem.pin(block_bytes);
    fill(h, block_bytes, seed[size_t(b)]);
    CKT(cudaMemcpy(block(b), h, block_bytes, cudaMemcpyHostToDevice));
  }
  mem.pinned_used = 0;
  CKT(cudaMemset(mem.errors, 0, sizeof(unsigned)));
  uint32_t next_seed = 10000 + uint32_t(rng() % 1000000) * 64;
  // One stream starts behind a long kernel (about a millisecond), so the other's batches run ahead of it: every
  // cross-lane hazard of the round becomes a real overlap unless order_batch orders it.
  CKT(launch_region(scratch + 2 + (rng() % 2), 1, 1, true, mem.errors, 2'000'000ull + rng() % 2'000'000ull,
                    rng() % 2 ? h2d : d2h));
  auto delay = [&](cudaStream_t s, uint32_t* word) {
    const unsigned long long cycles = rng() % 4 == 0 ? 0ull : 20000ull * (1 + rng() % 10);
    CKT(launch_region(word, 1, 1, true, mem.errors, cycles, s));
  };
  auto check_block = [&](int b, cudaStream_t s) {
    CKT(launch_region(block(b), kSwapBlockWords, seed[size_t(b)], false, mem.errors, 20000ull * (rng() % 3), s));
  };
  auto order = [&](FenceStream s, const std::vector<ArenaAccess>& acc) {
    if (!drop_order) lanes.order_batch(s, acc);
  };
  auto access = [&](int b, int n, bool write) { return ArenaAccess{size_t(b) * block_bytes, size_t(n) * block_bytes, write}; };
  std::array<std::vector<uint32_t>, 2> ran;
  std::map<std::pair<int, uint32_t>, int> expected;
  auto defer = [&](FenceRef batch, std::function<void()> fn, bool on_recover) {
    const int l = batch.stream == kH2d ? 0 : 1;
    ++expected[{l, batch.seq}];
    lanes.defer(batch, [&ran, &st, l, s = batch.seq, fn] {
      ran[size_t(l)].push_back(s);
      ++st.deferred;
      if (fn) fn();
    }, on_recover);
  };
  // Half the rounds (every mutated one) work on 8 blocks: batches of the two streams collide often.
  const int nb = drop_order || rng() % 2 ? 8 : kSwapBlocks;
  const int ops = pick(4, 30);
  const int fail_at = fail ? pick(1, ops) : -1;
  for (int op = 0; op < ops; ++op) {
    if (op == fail_at) {
      // A host error part-way (phase_switch's catch): the streams drained, recover() publishes what completed.
      CKT(cudaStreamSynchronize(h2d));
      CKT(cudaStreamSynchronize(d2h));
      const uint64_t before = st.deferred;
      lanes.recover();
      st.recovered += st.deferred - before;
      if (lanes.deferred_count() != 0) ++st.lost;
      for (auto& r : ran) r.clear();
      expected.clear();
    }
    const int kind = pick(0, 99);
    if (kind < 35) {  // restore: 1..3 blocks from one pinned source
      const int n = pick(1, 3), b = pick(0, nb - n);
      const uint32_t s0 = next_seed;
      next_seed += uint32_t(n);
      uint8_t* src = mem.pin(size_t(n) * block_bytes);
      for (int k = 0; k < n; ++k) fill(src + size_t(k) * block_bytes, block_bytes, s0 + uint32_t(k));
      const std::vector<ArenaAccess> acc = {access(b, n, true)};
      order(kH2d, acc);
      delay(h2d, scratch);
      CKT(cudaMemcpyAsync(block(b), src, size_t(n) * block_bytes, cudaMemcpyHostToDevice, h2d));
      for (int k = 0; k < n; ++k) {
        seed[size_t(b + k)] = s0 + uint32_t(k);
        check_block(b + k, h2d);
      }
      const FenceRef batch = lanes.close_batch(kH2d, acc);
      ++st.copies;
      if (rng() % 2) defer(batch, nullptr, false);
    } else if (kind < 70) {  // eviction: 1..2 blocks to a fresh pinned copy, checked when published
      const int n = pick(1, 2), b = pick(0, nb - n);
      uint8_t* dst = mem.pin(size_t(n) * block_bytes);
      std::memset(dst, 0, size_t(n) * block_bytes);
      const std::vector<ArenaAccess> acc = {access(b, n, false)};
      order(kD2h, acc);
      delay(d2h, scratch + 1);
      CKT(cudaMemcpyAsync(dst, block(b), size_t(n) * block_bytes, cudaMemcpyDeviceToHost, d2h));
      const FenceRef batch = lanes.close_batch(kD2h, acc);
      ++st.copies;
      std::vector<uint32_t> want(seed.begin() + b, seed.begin() + b + n);
      defer(batch, [&st, dst, want, block_bytes] {
        for (size_t k = 0; k < want.size(); ++k) st.host_bad += count_bad(dst + k * block_bytes, block_bytes, want[k]);
      }, true);
    } else if (kind < 85) {  // bounced move on the critical stream
      const int a = pick(0, nb - 1), b = pick(0, nb - 1);
      if (a == b) continue;
      uint8_t* bounce = mem.pin(block_bytes);
      const std::vector<ArenaAccess> acc = {access(a, 1, false), access(b, 1, true)};
      order(kH2d, acc);
      delay(h2d, scratch);
      CKT(cudaMemcpyAsync(bounce, block(a), block_bytes, cudaMemcpyDeviceToHost, h2d));
      CKT(cudaMemcpyAsync(block(b), bounce, block_bytes, cudaMemcpyHostToDevice, h2d));
      seed[size_t(b)] = seed[size_t(a)];
      check_block(b, h2d);
      (void)lanes.close_batch(kH2d, acc);
      st.copies += 2;
    } else {  // a move staged through the d2h stream
      const int a = pick(0, nb - 1), b = pick(0, nb - 1);
      if (a == b) continue;
      uint8_t* bounce = mem.pin(block_bytes);
      const std::vector<ArenaAccess> out_acc = {access(a, 1, false)};
      order(kD2h, out_acc);
      delay(d2h, scratch + 1);
      CKT(cudaMemcpyAsync(bounce, block(a), block_bytes, cudaMemcpyDeviceToHost, d2h));
      const FenceRef staged = lanes.close_batch(kD2h, out_acc);
      if (rng() % 2) lanes.wait(staged);
      else lanes.sync(kD2h);
      ++st.waits;
      const std::vector<ArenaAccess> in_acc = {access(b, 1, true)};
      order(kH2d, in_acc);
      delay(h2d, scratch);
      CKT(cudaMemcpyAsync(block(b), bounce, block_bytes, cudaMemcpyHostToDevice, h2d));
      seed[size_t(b)] = seed[size_t(a)];
      check_block(b, h2d);
      (void)lanes.close_batch(kH2d, in_acc);
      st.copies += 2;
    }
    ++st.batches;
    const int poke = pick(0, 99);
    if (poke < 30) {
      lanes.pump();
    } else if (poke < 40) {
      lanes.wait(lanes.deferred_through(kH2d, lanes.last_batch(kH2d)));
      ++st.waits;
    } else if (poke < 45) {
      lanes.sync(rng() % 2 ? kH2d : kD2h);
      ++st.waits;
    }
  }
  lanes.settle();
  if (lanes.deferred_count() != 0) ++st.lost;
  for (int l = 0; l < 2; ++l) {
    if (!std::is_sorted(ran[size_t(l)].begin(), ran[size_t(l)].end())) ++st.order_bad;
    std::map<uint32_t, int> seen;
    for (uint32_t s : ran[size_t(l)]) ++seen[s];
    for (const auto& [k, v] : expected)
      if (k.first == l && seen[k.second] != v) ++st.lost;
  }
  // The arena as the issue order leaves it.
  for (int b = 0; b < kSwapBlocks; ++b) check_block(b, h2d);
  CKT(cudaStreamSynchronize(h2d));
  unsigned errors = 0;
  CKT(cudaMemcpy(&errors, mem.errors, sizeof(unsigned), cudaMemcpyDeviceToHost));
  st.device_bad += errors;
}

// Whether the device lets a copy on one stream overtake a copy on another stream held behind a kernel (in either
// direction).  WDDM runs a process's host-to-device and device-to-host copies in issue order across streams: there a
// missing cross-lane wait cannot corrupt a word, and only fence_program_test's model shows the mutation.
bool copies_reorder_across_streams(TransferLanes& tl, Memory& mem) {
  cudaStream_t h2d = tl.backend.stream(FenceStream::kH2DCritical), d2h = tl.backend.stream(FenceStream::kD2H);
  const size_t bytes = 64 << 10;
  mem.pinned_used = 0;
  uint8_t* old_h = mem.pin(bytes);
  uint8_t* new_h = mem.pin(bytes);
  uint8_t* out = mem.pin(bytes);
  auto* gate = reinterpret_cast<uint32_t*>(mem.dev + bytes);
  bool reorders = false;
  for (int gated_d2h = 0; gated_d2h < 2; ++gated_d2h) {
    std::memset(old_h, 1, bytes);
    std::memset(new_h, 2, bytes);
    std::memset(out, 0, bytes);
    CKT(cudaMemcpy(mem.dev, old_h, bytes, cudaMemcpyHostToDevice));
    if (gated_d2h) {  // the read issued first, held back: a later write overtaking it shows as the new bytes
      CKT(launch_region(gate, 1, 1, true, mem.errors, 5'000'000ull, d2h));
      CKT(cudaMemcpyAsync(out, mem.dev, bytes, cudaMemcpyDeviceToHost, d2h));
      CKT(cudaMemcpyAsync(mem.dev, new_h, bytes, cudaMemcpyHostToDevice, h2d));
    } else {  // the write issued first, held back: a later read overtaking it shows as the old bytes
      CKT(launch_region(gate, 1, 1, true, mem.errors, 5'000'000ull, h2d));
      CKT(cudaMemcpyAsync(mem.dev, new_h, bytes, cudaMemcpyHostToDevice, h2d));
      CKT(cudaMemcpyAsync(out, mem.dev, bytes, cudaMemcpyDeviceToHost, d2h));
    }
    CKT(cudaDeviceSynchronize());
    reorders = reorders || out[0] != (gated_d2h ? 1 : 2);
  }
  mem.pinned_used = 0;
  return reorders;
}

void test_swaps(Memory& mem) {
  const uint64_t seed = test_seed();
  std::mt19937_64 rng(seed ^ 0x5A9Bull);
  TransferLanes tl;
  const bool reorders = copies_reorder_across_streams(tl, mem);
  SwapStats clean, failed, mutated;
  for (int r = 0; r < 150; ++r) swap_round(tl, mem, rng, false, false, clean);
  for (int r = 0; r < 100; ++r) swap_round(tl, mem, rng, true, false, failed);
  for (int r = 0; r < 60; ++r) swap_round(tl, mem, rng, false, true, mutated);
  std::printf("cuda_transfer_backend: swaps (seed %llu): %llu batches, %llu copies, %llu host waits, %llu deferred "
              "items (%llu by recover after a failure in 100 rounds), %llu cross-lane waits: %zu wrong device words, "
              "%zu wrong published host words, %zu order errors, %zu lost; without order_batch: %zu + %zu wrong "
              "words (%s)\n",
              (unsigned long long)seed, (unsigned long long)(clean.batches + failed.batches),
              (unsigned long long)(clean.copies + failed.copies), (unsigned long long)(clean.waits + failed.waits),
              (unsigned long long)(clean.deferred + failed.deferred), (unsigned long long)failed.recovered,
              (unsigned long long)tl.engine.stats().batch_waits, clean.device_bad + failed.device_bad,
              clean.host_bad + failed.host_bad, clean.order_bad + failed.order_bad, clean.lost + failed.lost,
              mutated.device_bad, mutated.host_bad,
              reorders ? "must be caught" : "this device runs H2D and D2H copies in issue order across streams");
  EXPECT(clean.device_bad == 0 && clean.host_bad == 0 && clean.order_bad == 0 && clean.lost == 0);
  EXPECT(failed.device_bad == 0 && failed.host_bad == 0 && failed.order_bad == 0 && failed.lost == 0);
  EXPECT(failed.recovered > 0);
  EXPECT(tl.engine.stats().batch_waits > 0);
  if (reorders) EXPECT(mutated.device_bad + mutated.host_bad > 0);
}

// ---- Tail restores on the background lane ---------------------------------------------------------------------------
// The lane on the device: restores into blocks a delayed compute kernel writes first (each restore follows its compute
// mark), chunked at a 64 KiB granule, while critical copies are issued through run_now on the same lanes; drain, then
// bg_sync, and every restored block holds its restore's bytes.  Then a low-zone stop and a cancel.
void test_background_lane(Memory& mem, cudaStream_t compute) {
  std::mt19937_64 rng(test_seed() ^ 0xBAC4ull);
  CudaTransferBackend::BackgroundHooks hooks;
  hooks.granule = [] { return size_t(64) << 10; };
  hooks.host_busy = [] { return false; };
  hooks.copy_pageable = [](uint8_t* dst, const uint8_t* src, size_t bytes, cudaStream_t stream,
                           const std::function<bool()>& before_chunk) {
    for (size_t off = 0; off < bytes; off += size_t(64) << 10) {
      if (!before_chunk()) return;
      CKT(cudaMemcpyAsync(dst + off, src + off, std::min(bytes - off, size_t(64) << 10), cudaMemcpyHostToDevice,
                          stream));
    }
    CKT(cudaStreamSynchronize(stream));  // the pageable source may go once the call returns
  };
  TransferLanes tl(hooks);
  tl.backend.set_compute_stream(compute);
  BackgroundLane& lane = tl.engine.background();
  const size_t block_bytes = size_t(1) << 20;  // 16 granules
  const int blocks = 40;
  mem.pinned_used = 0;
  CKT(cudaMemset(mem.errors, 0, sizeof(unsigned)));
  std::vector<uint8_t*> src(static_cast<size_t>(blocks));
  std::vector<std::vector<uint8_t>> pageable(static_cast<size_t>(blocks));
  std::vector<RestoreJob> jobs;
  std::vector<void*> half_marks;
  for (int b = 0; b < blocks; ++b) {
    auto* words = reinterpret_cast<uint32_t*>(mem.dev + size_t(b) * block_bytes);
    // The compute writes the block (seed 1), slowly; its restore must land after it.  Two marks, one after each
    // half's writes: the first job of each half waits for its half's mark, the jobs after it follow it in the
    // lane's order (and time their chunks).
    CKT(launch_region(words, block_bytes / 4, 1, true, mem.errors, 20000ull * (1 + rng() % 10), compute));
    if (b == blocks / 2 - 1 || b == blocks - 1)
      half_marks.push_back(tl.backend.mark(PassMark::kCompute, half_marks.size(), compute));
    RestoreJob j;
    j.tid = b;
    j.dst = mem.dev + size_t(b) * block_bytes;
    j.bytes = block_bytes;
    j.pool_offset = size_t(b);
    j.pinned = b % 5 != 4;
    if (j.pinned) {
      src[size_t(b)] = mem.pin(block_bytes);
      fill(src[size_t(b)], block_bytes, 500 + uint32_t(b));
      j.src = src[size_t(b)];
    } else {
      pageable[size_t(b)].resize(block_bytes);
      fill(pageable[size_t(b)].data(), block_bytes, 500 + uint32_t(b));
      j.src = pageable[size_t(b)].data();
    }
    j.ticket.deadline_step = b;
    jobs.push_back(std::move(j));
  }
  jobs[0].after = {half_marks[0]};
  jobs[size_t(blocks / 2)].after = {half_marks[1]};
  lane.arm();
  lane.reset_telemetry();
  lane.submit(jobs);
  // Critical copies while the lane runs: each is issued under a hold.
  uint8_t* crit_src = mem.pin(block_bytes);
  fill(crit_src, block_bytes, 77);
  uint8_t* crit_dst = mem.dev + size_t(blocks + 1) * block_bytes;
  for (int i = 0; i < 16; ++i) {
    (void)tl.engine.run_now({}, [&](void* stream) {
      CKT(cudaMemcpyAsync(crit_dst, crit_src, block_bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    });
  }
  tl.engine.settle();
  std::vector<RestoreDone> done;
  const std::exception_ptr err = lane.drain(false, &done);
  tl.backend.bg_sync();
  EXPECT(!err);
  EXPECT(done.size() == size_t(blocks));
  CKT(cudaStreamSynchronize(compute));
  std::vector<uint8_t> back(block_bytes);
  size_t bad = 0;
  for (int b = 0; b < blocks; ++b) {
    CKT(cudaMemcpy(back.data(), mem.dev + size_t(b) * block_bytes, block_bytes, cudaMemcpyDeviceToHost));
    bad += count_bad(back.data(), block_bytes, 500 + uint32_t(b));
  }
  CKT(cudaMemcpy(back.data(), crit_dst, block_bytes, cudaMemcpyDeviceToHost));
  bad += count_bad(back.data(), block_bytes, 77);
  const RestoreTelemetry& tel = lane.telemetry();
  std::printf("cuda_transfer_backend: background lane: %d restores (%d pageable) after the compute's marks, %llu "
              "chunks of %.0f KiB (link %.2f GB/s), %llu waits behind critical copies, 16 critical copies: %zu wrong "
              "words\n",
              blocks, (blocks + 1) / 5, (unsigned long long)tel.chunks.load(), double(tel.chunk_bytes.load()) / 1024.0,
              double(tel.link_bytes_per_ms.load()) / 1e6, (unsigned long long)tel.critical_waits.load(), bad);
  EXPECT(bad == 0);
  size_t pinned_bytes = 0;
  for (const RestoreJob& j : jobs) pinned_bytes += j.pinned ? j.bytes : 0;
  EXPECT(tel.bytes.load() == pinned_bytes && tel.chunks.load() > 0 && tel.link_bytes_per_ms.load() > 0);

  // Low-zone stop under a hold: the queued low-zone restores copy nothing.
  CKT(cudaMemset(mem.dev, 0, size_t(blocks) * block_bytes));
  CKT(cudaDeviceSynchronize());
  lane.arm();
  for (RestoreJob& j : jobs) j.low_zone = j.tid % 2 == 1;
  {
    std::unique_ptr<BackgroundLane::CriticalHold> hold = std::make_unique<BackgroundLane::CriticalHold>(&lane);
    lane.submit(jobs);
    done.clear();
    std::exception_ptr e2;
    std::thread drainer([&] { e2 = lane.drain(true, &done); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    hold.reset();
    drainer.join();
    EXPECT(!e2);
  }
  tl.backend.bg_sync();
  size_t high_bad = 0, low_touched = 0;
  for (int b = 0; b < blocks; ++b) {
    CKT(cudaMemcpy(back.data(), mem.dev + size_t(b) * block_bytes, block_bytes, cudaMemcpyDeviceToHost));
    if (b % 2 == 0) {
      high_bad += count_bad(back.data(), block_bytes, 500 + uint32_t(b));
    } else if (b != 1) {  // job 1 may have been begun when the stop came (it then completes, unreported)
      for (uint8_t x : back) low_touched += x != 0;
    }
  }
  size_t high_done = 0;
  for (const RestoreDone& d : done) high_done += d.tid % 2 == 0;
  EXPECT(high_bad == 0 && high_done == done.size() && high_done == size_t(blocks / 2));
  EXPECT(low_touched == 0);

  // Cancel part-way: returns once the lane is idle; the lane works again after arm().
  lane.arm();
  for (RestoreJob& j : jobs) j.low_zone = false;
  lane.submit(jobs);
  lane.cancel();
  tl.backend.bg_sync();
  EXPECT(lane.idle());
  lane.arm();
  lane.submit(std::vector<RestoreJob>(jobs.begin(), jobs.begin() + 4));
  done.clear();
  EXPECT(!lane.drain(false, &done) && done.size() == 4);
  tl.backend.bg_sync();
  std::printf("cuda_transfer_backend: background lane: low-zone stop kept %zu of %d, cancel and re-arm ok\n",
              high_done, blocks);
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
      test_swaps(mem);
      test_background_lane(mem, compute);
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
