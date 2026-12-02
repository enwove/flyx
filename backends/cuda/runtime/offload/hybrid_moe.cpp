// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/offload/expert_placement.h"
#include "backends/cuda/runtime/offload/host_handoff.h"
#include "backends/cuda/runtime/offload/split_round.h"

#include <array>
#include <optional>

namespace flyx::cuda {
namespace {
void streamed_prefill(ColdWorkspace& ws, const Pass& ps, const MoeBlock& f, const MoeScratch& scratch, float* out,
                      bool accumulate, bool fused) {
  const auto& b = ps.v.b;
  // The calls below split the pass; its kernels follow the whole pass (Launch::pass_rows, numerics class K).
  Launch L = ps.v.L;
  L.pass_rows = ps.rows;
  const int H = f.hidden, K = f.top_k, I = f.inter;
  // A bank takes the whole pass (up to the rows the scratch groups), as the mapped path's whole-layer calls do: the
  // dispatcher groups and stages it in its own chunks, its down pairs each at its place for the one sum below.  In
  // calls of chunk_rows (256) a 4,096-row pass read each routed expert's weights 16 times, its inputs staged and its
  // routes grouped as often.
  const int whole = std::max(scratch.chunk_rows, scratch.group_rows);
  // Option moe_stage_once: every call of one projection (the resident experts' and each bank's) reads the same rows,
  // so the first that stages them whole leaves them for the rest (BankRange::staged).  Only the dispatcher's staging
  // writes the stage buffer here, and every gate|up call comes before the first down call (begin_down resets this).
  MoeStaged staged = MoeStaged::none;
  MoeStaged* const stage_record = opts(L).moe_stage_once ? &staged : nullptr;
  auto launch = [&](bool down, const ExpertMat& mat, int first) {
    const int capacity = mat.q && moe_nvfp4_vec(L, ps.rows) ? std::min(whole, FLYX_MAX_ROWS) : whole;
    for (int base = 0; base < ps.rows;) {
      int rows = std::min(ps.rows - base, capacity);
      // Filtered grouping needs at least two rows. Give the final tile two when the tail would be a singleton.
      if (ps.rows - base - rows == 1) --rows;
      auto sc = scratch;
      sc.down_buf += size_t(base) * K * H;
      if (sc.down16) sc.down16 += size_t(base) * K * H;
      const int* ids = b.moe_idx + size_t(base) * K;
      float* act = b.moe_act + size_t(base) * K * I;
      // A call over part of the pass (vec kernels' 16 rows) has other rows: it neither reuses nor leaves a staging.
      if (rows != ps.rows) staged = MoeStaged::none;
      const BankRange bank{first, mat.n_experts, rows == ps.rows ? stage_record : nullptr};
      if (down) {
        moe_bank_down(act, I, mat, ids, b.moe_w + size_t(base) * K, rows, K, H, I, out + size_t(base) * H, H,
                      accumulate, &sc, L, nullptr, 0, {bank, true});
      } else {
        float* gu = b.moe_gu + size_t(base) * K * 2 * I;
        moe_bank_gate_up(b.h + size_t(base) * H, H, mat, ids, rows, K, I, H, f.situ_beta, f.situ_linear_beta, fused,
                         fused ? act : gu, fused ? I : 2 * I, &sc, L, false, nullptr, bank);
      }
      base += rows;
    }
  };
  struct BankJob {
    bool down;
    int first, count;
    const uint8_t* src;
    size_t bytes;
  };
  std::vector<BankJob> jobs;
  for (bool down : {false, true}) {
    const ColdMatrix& cold = down ? *f.cold_down : *f.cold_gu;
    const auto& bank = cold.bank;
    size_t offset = 0;
    for (int first = cold.first; first < f.n_experts;) {
      const int n = std::min<int>(int(bank.count), f.n_experts - first);
      const size_t bytes = bank.bytes(n);
      jobs.push_back({down, first, n, cold.archive_data() + offset, bytes});
      offset += bytes;
      first += n;
    }
  }
  auto make_mat = [&](const BankJob& job, uint8_t* dev) {
    const ColdMatrix& cold = job.down ? *f.cold_down : *f.cold_gu;
    const auto& bank = cold.bank;
    ExpertMat mat{};
    mat.N = cold.rows;
    mat.n_experts = job.count;
    auto* scales = dev + bank.scale_offset(job.count);
    if (cold.nvfp4) {
      mat.q = dev;
      mat.s = scales;
    } else if (cold.q8 || cold.a16h) {
      mat.blk = {dev, reinterpret_cast<uint16_t*>(scales), cold.dtype, job.count * cold.rows, cold.q8};
    } else {
      mat.w = reinterpret_cast<bf16*>(dev);
    }
    if (bank.gains) mat.rs = reinterpret_cast<float*>(dev + bank.gain_offset(job.count));
    return mat;
  };
  ExpertMat gu_format = f.gate_up;
  if (!gu_format.n_experts && f.cold_gu) {
    static uint8_t kFormatTag = 0;
    if (f.cold_gu->nvfp4) {
      gu_format.q = &kFormatTag;
    } else if (f.cold_gu->q8 || f.cold_gu->a16h) {
      gu_format.blk = {&kFormatTag, nullptr, f.cold_gu->dtype, 0, f.cold_gu->q8};
    }
  }
  const bool exact_situ = moe_situ_exact(L, ps.rows, gu_format);
  // A layer-major pass's sub-pass (hybrid_hold_prefill): each projection's cold experts already in its slot as one
  // bank, launched once in the order staging them a bank at a time takes.
  if (auto& hold = ws.layer_hold; hold.f == &f && hold.pipe && ps.sub >= 0) {
    const bool last = ps.sub + 1 == ps.subs;
    auto held = [&](bool down) {
      const int i = down ? 1 : 0;
      if (!hold.waited[i]) hold.pipe->wait(size_t(i));
      hold.waited[i] = true;
      const ColdMatrix& cold = down ? *f.cold_down : *f.cold_gu;
      const BankJob every{down, cold.first, f.n_experts - cold.first, nullptr, 0};
      launch(down, make_mat(every, hold.dev[i]), cold.first);
      if (last && hold.pipe->pending(size_t(i))) hold.pipe->release(size_t(i));
    };
    if (f.gate_up.n_experts) launch(false, f.gate_up, 0);
    held(false);
    staged = MoeStaged::none;  // down reads the activations, not the normed rows (as begin_down below)
    if (!fused)
      situ_rows(b.moe_gu, 2 * I, I, f.situ_beta, f.situ_linear_beta, b.moe_act, I, ps.rows * K, L.st, exact_situ);
    if (f.down.n_experts) launch(true, f.down, 0);
    held(true);
    moe_sum_slots(scratch.down_buf, b.moe_w, ps.rows, K, H, out, accumulate, L.st, opts(L).moe_q8_fast,
                  scratch.down16);
    return;
  }
  // Produce all gate/up rows before touching down_buf. Generic gate/up and down_buf share the same allocation.
  StagingRing<2>::Pipeline pipe(ws.staging, L.st);
  const bool bounce = ws.staging.bounce(0) != nullptr;
  size_t cur_slot = 0;
  uint8_t* cur_dev = nullptr;
  if (!bounce && !jobs.empty()) {
    cur_slot = ws.next_slot++ % 2;
    cur_dev = pipe.enqueue(cur_slot, jobs[0].src, jobs[0].bytes);
  }
  if (f.gate_up.n_experts) launch(false, f.gate_up, 0);
  if (bounce && !jobs.empty()) {
    cur_slot = ws.next_slot++ % 2;
    cur_dev = pipe.enqueue(cur_slot, jobs[0].src, jobs[0].bytes);
  }
  bool started_down = false;
  auto begin_down = [&] {
    if (started_down) return;
    started_down = true;
    staged = MoeStaged::none;  // down reads the activations, not the normed rows
    if (!fused)
      situ_rows(b.moe_gu, 2 * I, I, f.situ_beta, f.situ_linear_beta, b.moe_act, I, ps.rows * K, L.st, exact_situ);
    if (f.down.n_experts) launch(true, f.down, 0);
  };
  for (size_t i = 0; i < jobs.size(); ++i) {
    const auto& job = jobs[i];
    if (job.down) begin_down();
    pipe.wait(cur_slot);
    launch(job.down, make_mat(job, cur_dev), job.first);
    pipe.release(cur_slot);
    if (i + 1 < jobs.size()) {
      cur_slot = ws.next_slot++ % 2;
      cur_dev = pipe.enqueue(cur_slot, jobs[i + 1].src, jobs[i + 1].bytes);
    }
  }
  begin_down();
  moe_sum_slots(scratch.down_buf, b.moe_w, ps.rows, K, H, out, accumulate, L.st, opts(L).moe_q8_fast,
                scratch.down16);
}
// The host side of one chunk of a visit once its routes and inputs are in host memory (ws.ids, ws.input): the cold
// pairs' rows into ws.cpu_slots, and the counters.  The launching thread runs it for the visits it waits on itself, the
// driver (cold_driver.h) for a split round's, in the same order and arithmetic.  Under ws.mutex.
void cold_rows(ColdWorkspace& ws, const MoeBlock& f, int rows, bool vec, bool round, ExpertTimes* t) {
  const int H = f.hidden, I = f.inter, K = f.top_k;
  ws.cold.clear();
  for (int slot = 0; slot < rows * K; ++slot) {
    const int e = ws.ids[slot];
    if (e < 0 || e >= f.n_experts) throw std::runtime_error("invalid MoE router expert ID");
    if (e >= f.cold_gu->first) ws.cold.push_back(slot);
  }
  if (t) {
    t->pairs += rows * K;
    t->cold += ws.cold.size();
    t->bytes += ws.cold.size() * (f.cold_gu->stride * f.cold_gu->rows + f.cold_down->stride * f.cold_down->rows);
  }
  // A round's routed and cold pairs, counted always: the plan chooser reads them (plan_facts).
  if (round) {
    ws.stats.decode_slots += rows * K;
    ws.stats.decode_cold += ws.cold.size();
  }
  if (ws.stats.verbose) {
    ++ws.stats.chunks;
    ws.stats.slots += size_t(rows) * K;
    ws.stats.cpu_pairs += ws.cold.size();
  }
  if (ws.cold.empty()) return;
  auto start = ws.stats.verbose || t || round ? std::chrono::steady_clock::now()
                                              : std::chrono::steady_clock::time_point{};
  int last_row = -1;
  for (int slot : ws.cold) {
    const int row = slot / K;
    if (row != last_row) {
      if (f.cold_gu->uses_quant())
        f.cold_gu->quantize(ws.input + size_t(row) * H, ws.gu_q8.data() + size_t(row) * (H / 32));
      else
        f.cold_gu->prepare(ws.input + size_t(row) * H, vec);
    }
    last_row = row;
  }
  // Group identical weight reads while preserving the router's slot order in the output.
  if (rows > 1) std::sort(ws.cold.begin(), ws.cold.end(), [&](int a, int b) { return ws.ids[a] < ws.ids[b]; });
  std::array<int, ColdShape::chunk * kMoeRouteMaxTopK + 1> starts;
  int groups = 0;
  for (int i = 0; i < int(ws.cold.size()); ++i)
    if (!i || ws.ids[ws.cold[i]] != ws.ids[ws.cold[i - 1]]) starts[groups++] = i;
  starts[groups] = int(ws.cold.size());
  const ColdMatrix::Groups group{ws.ids, ws.cold.data(), starts.data(), groups, K};
  auto prepare_down = [&](int slot) {
    float* x = ws.act.data() + size_t(slot) * I;
    if (f.cold_down->uses_quant())
      f.cold_down->quantize(x, ws.down_q8.data() + size_t(slot) * (I / 32));
    else
      f.cold_down->prepare(x, vec);
  };
  if (ws.cold_pool) {
    cold_visit(*ws.cold_pool, {f.cold_gu.get(), f.cold_down.get(), group, f.situ_beta, f.situ_linear_beta, ws.input,
                               ws.gu_q8.data(), ws.act.data(), ws.down_q8.data(), ws.cpu_slots, prepare_down});
  } else {
    f.cold_gu->project(ws.pool, group, true, f.situ_beta, f.situ_linear_beta, ws.input, ws.gu_q8.data(),
                       ws.act.data());
    for (int slot : ws.cold) prepare_down(slot);
    f.cold_down->project(ws.pool, group, false, 0.f, 0.f, ws.act.data(), ws.down_q8.data(), ws.cpu_slots);
  }
  if (rows > 1) std::sort(ws.cold.begin(), ws.cold.end());
  if (ws.stats.verbose || t || round) {  // a round's always (the plan chooser's cold milliseconds)
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    ws.stats.cpu_seconds += dt;
    if (round) {
      ws.stats.decode_cpu += dt;
      ws.stats.decode_bytes +=
          ws.cold.size() * (f.cold_gu->stride * f.cold_gu->rows + f.cold_down->stride * f.cold_down->rows);
    }
    if (t) t->cpu += dt * 1e6;
  }
}
}  // namespace

bool hybrid_hold_prefill(const Pass& ps, const MoeBlock& f) {
  auto* ws = ps.s->m->offload ? ps.s->m->offload->experts() : nullptr;
  if (!ws || ps.round || !ws->staging.stream() || ws->staging.bounce(0) || !f.cold_gu || !f.cold_down) return false;
  const ColdMatrix* cold[2] = {f.cold_gu.get(), f.cold_down.get()};
  for (int i = 0; i < 2; ++i) {
    const size_t n = size_t(f.n_experts - cold[i]->first);
    if (!n || cold[i]->bank.bytes(n) > ws->staging.capacity(size_t(i))) return false;
  }
  hybrid_release_prefill(ps, f);
  auto& hold = ws->layer_hold;
  hold.pipe = std::make_unique<StagingRing<2>::Pipeline>(ws->staging, ps.v.L.st);
  hold.f = &f;
  for (int i = 0; i < 2; ++i) {
    // The archive's banks (ExpertBankLayout: a bank's payloads, scales and gains) as one bank of every cold expert.
    const ColdMatrix& c = *cold[i];
    const ExpertBankLayout& bank = c.bank;
    const size_t n = size_t(f.n_experts - c.first);
    hold.dev[i] = hold.pipe->enqueue_with(size_t(i), [&](uint8_t* dev, size_t, cudaStream_t copy) {
      const uint8_t* src = c.archive_data();
      for (size_t e = 0; e < n; e += bank.count) {
        const size_t k = std::min(bank.count, n - e);
        CK(cudaMemcpyAsync(dev + e * bank.payload, src, k * bank.payload, cudaMemcpyHostToDevice, copy));
        if (bank.scale)
          CK(cudaMemcpyAsync(dev + bank.scale_offset(n) + e * bank.scale, src + bank.scale_offset(k), k * bank.scale,
                             cudaMemcpyHostToDevice, copy));
        if (bank.gains)
          CK(cudaMemcpyAsync(dev + bank.gain_offset(n) + e * bank.gains, src + bank.gain_offset(k), k * bank.gains,
                             cudaMemcpyHostToDevice, copy));
        src += bank.bytes(k);
      }
    });
  }
  return true;
}

void hybrid_release_prefill(const Pass& ps, const MoeBlock&) {
  auto* ws = ps.s->m->offload ? ps.s->m->offload->experts() : nullptr;
  if (!ws) return;
  auto& hold = ws->layer_hold;
  if (hold.pipe)
    for (size_t i = 0; i < 2; ++i)
      if (hold.pipe->pending(i)) hold.pipe->release(i);
  hold = {};
}

void cold_visit_host(ColdWorkspace& ws, const ColdDriver::Visit& v, double waited) {
  std::lock_guard lock(ws.mutex);
  ++ws.stats.visits;
  if (ws.stats.verbose) {
    ++ws.stats.decode_visits;
    ws.stats.route_seconds += waited;
    ws.stats.decode_handoff += waited;
  }
  cold_rows(ws, *v.block, v.rows, v.vec, true, nullptr);
}

void hybrid_experts(const Pass& ps, const MoeBlock& f, const MoeScratch* sc, float* out, bool accumulate, bool fused) {
  if (ps.split) {
    ps.split->defer_experts(ps, f, out, accumulate, fused);
    return;
  }
  auto& ws = *ps.s->m->offload->experts();
  const Launch& L = ps.v.L;
  const auto& b = ps.v.b;
  int H = f.hidden, I = f.inter, K = f.top_k;
  if (ps.rows > INT_MAX / K) throw std::runtime_error("MoE pass exceeds routed pair index range");
  // With expert_cpu_kernels=0, the cold NVFP4 dots' inputs rounded as the GPU's rounds round them: float32 where those
  // take the vector kernels (moe_nvfp4_rounds=vec; moe_vec), else bf16 as the tensor cores take them (by default
  // they are ggml's Q8_0 blocks: ColdMatrix::quantize).  The CPU computes only rounds and the passes that compute as
  // rounds; longer prompt passes stage their cold experts to the GPU.
  const bool vec = nvfp4_rounds_of(opts(L)) == kNvfp4RoundsVec;
  // Every prompt pass of more than FLYX_MAX_ROWS rows stages its cold experts to the GPU's prompt kernels, so its
  // rows have the bits they have in any other such pass (numerics class K: the CPU's own arithmetic would be another
  // pass's); expert_prefill_min only chooses for the passes of fewer rows, which give no row K's bits anyway.
  const int configured = ps.s->m->opt.expert_prefill_min;
  const int min_rows =
      std::min(configured < 0 ? rows_per_expert_route(f.n_experts, K) : configured, FLYX_MAX_ROWS + 1);
  const bool stage = !ps.round && ws.staging.stream() && sc && sc->chunk_rows >= 3 && ps.rows >= std::max(2, min_rows);
  // Option moe_pairs_f16 covers the staged pass's pairs only (every one from the GPU's prompt kernels); a pass the
  // CPU's experts take a part of keeps float32 pairs.
  MoeScratch plain;
  if (sc && sc->down16 && !stage) {
    plain = *sc;
    plain.down16 = nullptr;
    sc = &plain;
  }
  const auto placement = ws.placements.find(f.cold_gu.get());
  const bool mapped_chunk = placement != ws.placements.end() && !stage && ps.rows <= ColdShape::chunk;
  const bool direct = mapped_chunk && ws.mapped_ids && ws.mapped_input && ps.rows * K <= 128;
  const bool ticketed = direct && ws.mapped_ticket;
  // expert_cpu_handoff: the sum is queued now and waits on the GPU for the host's word (not with profile timing,
  // whose events sit between the parts).
  const bool handoff_sum = ticketed && ws.mapped_published && ws.mapped_output && !ws.stats.profile;
  // A decode round's visit with its sum queued, from a split round's launch or an eager one (a session whose K/V pages
  // in host memory: page_exact): its host side goes to the driver, and the launch goes on.
  const bool deferred = ps.round && handoff_sum && ws.driver;
  // The GPU side of visits (the owner's fence, the tickets, the shared host-mapped buffers they fill), in queue order;
  // a visit this thread computes itself first waits for the driver's (the host buffers are one set).
  std::unique_lock submit(ws.submit_mutex);
  std::unique_lock<std::mutex> lock;
  if (!deferred) {
    if (ws.driver) ws.driver->drain();
    lock = std::unique_lock(ws.mutex);
  }
  // One sequence orders successive visits on its own stream. Fence the former owner when ownership changes.
  if (ws.owner_sequence != ps.s || ws.owner != L.st) {
    if (ws.owner_sequence) CK(cudaEventRecord(ws.ready, ws.owner));
    CK(cudaStreamWaitEvent(L.st, ws.ready));
    ws.owner = L.st;
    ws.owner_sequence = ps.s;
  }
  auto* t = ws.stats.profile ? &ws.stats.times[{&f, ps.round}] : nullptr;
  try {
    const auto generation = ticketed ? ++ws.next_ticket : 0;
    const bool queued = handoff_sum;
    if (placement != ws.placements.end() || stage) {
      auto* map = placement == ws.placements.end() ? nullptr : &placement->second;
      moe_place_ids(b.moe_idx, ps.rows * K, f.n_experts, map ? map->slots : nullptr,
                    map && !ps.round ? map->counts : nullptr, stage ? ps.s->route_error : nullptr, L.st,
                    {mapped_chunk ? ws.resident_ids : nullptr, f.gate_up.n_experts, direct ? ws.mapped_ids : nullptr,
                     b.h, ws.mapped_input, direct ? ps.rows * H : 0, ticketed ? ws.mapped_ticket : nullptr, generation});
      if (map && !ps.round) ws.pending_counts = true;
    }
    if (stage) {
      streamed_prefill(ws, ps, f, *sc, out, accumulate, fused);
      return;
    }
    if (t) {
      ++t->visits;
      t->rows += ps.rows;
    }
    if (!deferred) {  // the driver counts its own visits
      ++ws.stats.visits;
      if (ws.stats.verbose && ps.round) ++ws.stats.decode_visits;
    }
    for (int base = 0; base < ps.rows; base += ColdShape::chunk) {
      int rows = std::min(ColdShape::chunk, ps.rows - base);
      auto* ids = b.moe_idx + size_t(base) * K;
      float* input = b.h + size_t(base) * H;
      auto start = ws.stats.verbose || t ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
      std::optional<HostHandoff> handoff;
      if (!deferred)
        handoff.emplace(L.st, ws.handoff, ids, ws.ids, size_t(rows) * K, input, ws.input, size_t(rows) * H, direct,
                        ticketed ? ws.ticket : nullptr, generation, queued);
      if (t) CK(cudaEventRecord(ws.timer[0], L.st));
      if (f.gate_up.n_experts) {
        if (!mapped_chunk) moe_resident_ids(ids, ws.resident_ids, rows * K, f.gate_up.n_experts, L.st);
        moe_gate_up(input, H, f.gate_up, ws.resident_ids, rows, K, I, H, f.situ_beta, f.situ_linear_beta, fused,
                    fused ? b.moe_act : b.moe_gu, fused ? I : 2 * I, sc, L);
        if (!fused)
          situ_rows(b.moe_gu, 2 * I, I, f.situ_beta, f.situ_linear_beta, b.moe_act, I, rows * K, L.st,
                    moe_situ_exact(L, ps.rows, f.gate_up));
        // One down projection per pair. The scratch holds chunk_rows * max_top_k pairs and all their input rows.
        MoeScratch pairs{};
        if (sc) {
          pairs = *sc;
          pairs.chunk_rows *= pairs.max_top_k;
          pairs.max_top_k = 1;
        }
        // Its rows are pairs: the pass's own rows pick the kernel (a pass of 16 rows or fewer, the rounds').
        Launch by_pass = L;
        by_pass.pass_rows = ps.rows;
        moe_down(b.moe_act, I, f.down, ws.resident_ids, ws.ones, rows * K, 1, H, I, ws.gpu_slots, H, false,
                 sc ? &pairs : nullptr, by_pass);
      }
      // With no cold pair the mapped sum reads every slot from the device: moe_sum_slots' FMAs in its order.
      if (queued)
        moe_sum_mapped(ws.gpu_slots, ws.mapped_output, ids, f.cold_gu->first, b.moe_w + size_t(base) * K, rows, K, H,
                       out + size_t(base) * H, accumulate, L.st, ws.mapped_published, generation);
      if (deferred) {
        // The visit's GPU side is queued (a round's rows are one chunk): submit WDDM's buffered work, and hand the
        // host side to the driver, which writes the word its sum waits for.
        const auto status = cudaStreamQuery(L.st);
        if (status != cudaErrorNotReady) CK(status);
        ws.driver->post({&f, ps.s, L.st, rows, generation, vec});
        continue;
      }
      if (t) CK(cudaEventRecord(ws.timer[1], L.st));
      handoff->wait();
      if (ws.stats.verbose || t) {
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        ws.stats.route_seconds += dt;
        if (ps.round) ws.stats.decode_handoff += dt;
        if (t) t->handoff += dt * 1e6;
      }
      cold_rows(ws, f, rows, vec, ps.round, t);
      if (t && !ws.cold.empty()) CK(cudaEventRecord(ws.timer[2], L.st));
      for (size_t i = 0; !ws.mapped_output && i < ws.cold.size();) {
        int slot = ws.cold[i++];
        size_t count = 1;
        while (i < ws.cold.size() && size_t(ws.cold[i]) == slot + count) {
          ++i;
          ++count;
        }
        const size_t offset = size_t(slot) * H;
        CK(cudaMemcpyAsync(ws.gpu_slots + offset, ws.cpu_slots + offset, count * H * sizeof(float),
                           cudaMemcpyHostToDevice, L.st));
      }
      if (t) CK(cudaEventRecord(ws.timer[3], L.st));
      if (queued)
        std::atomic_ref<uint32_t>(*ws.published).store(generation, std::memory_order_release);
      else if (ws.mapped_output && !ws.cold.empty())
        moe_sum_mapped(ws.gpu_slots, ws.mapped_output, ids, f.cold_gu->first, b.moe_w + size_t(base) * K, rows, K, H,
                       out + size_t(base) * H, accumulate, L.st);
      else
        moe_sum_slots(ws.gpu_slots, b.moe_w + size_t(base) * K, rows, K, H, out + size_t(base) * H, accumulate, L.st);
      if (t) {
        CK(cudaEventRecord(ws.timer[4], L.st));
        CK(cudaEventSynchronize(ws.timer[4]));
        auto us = [&](int a, int b) {
          float ms = 0;
          CK(cudaEventElapsedTime(&ms, ws.timer[a], ws.timer[b]));
          return double(ms) * 1000;
        };
        t->hot_gpu += us(0, 1);
        if (!ws.cold.empty()) t->upload += us(2, 3);
        t->reduce += us(3, 4);
      }
    }
  } catch (...) {
    // The driver's visits first (their words in order), then this visit's: a queued sum waits for its word (its
    // values no longer matter) before the stream can be waited for.
    if (deferred && ws.driver) ws.driver->drain();
    if (ws.published) std::atomic_ref<uint32_t>(*ws.published).store(ws.next_ticket, std::memory_order_release);
    if (ws.staging.stream()) cudaStreamSynchronize(ws.staging.stream());
    cudaStreamSynchronize(L.st);  // any queued DMA must end before a second session can own the staging buffers
    throw;
  }
}

}  // namespace flyx::cuda
