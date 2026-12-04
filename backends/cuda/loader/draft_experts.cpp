// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/loader/draft_experts.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <exception>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>

#include "backends/cuda/runtime/offload/expert_profile.h"
#include "backends/cuda/runtime/row_pool.h"
#include "backends/cuda/runtime/working_set.h"
#include "ops/dtype/ggml.h"
#include "ops/dtype/quantize.h"

namespace flyx::cuda {

namespace {

std::vector<int> experts_of(const flyx_moe_block& f) {
  return f.separate_gate_up ? std::vector<int>{f.gate, f.up, f.down} : std::vector<int>{f.gate_up, f.down};
}

bool ggml_blocks(int dtype) {
  return flyx_block_values(dtype) > 0 && dtype != FLYX_DT_GGML_NVFP4 && dtype != FLYX_DT_GGML_MXFP4;
}

// Bits a value of a GGML block type takes.
double bits_of(int dtype) { return 8.0 * flyx_block_bytes(dtype) / flyx_block_values(dtype); }

float f16(uint16_t bits) { return float(ops::ggml::half(bits)); }

}  // namespace

// One tensor's re-quantize: src's rows as blocks of dtype at out.
struct RequantJob {
  const flyx_tensor_view* src = nullptr;
  int dtype = 0;
  uint8_t* out = nullptr;
  size_t rows = 0, per_row = 0, src_row = 0, row_bytes = 0;
};

RequantJob requant_job(const flyx_tensor_view& src, int dtype, uint8_t* out) {
  if (!ops::quantize_supported(dtype)) throw std::invalid_argument("requantize: not a type quantize_block writes");
  const size_t K = size_t(src.shape[2]);
  const int per_src = flyx_block_values(src.dtype);
  if (per_src <= 0 || K % size_t(per_src) || K % ops::kQuantBlockValues || !src.data)
    throw std::invalid_argument("requantize: rows of a GGML block type, a multiple of 256 values each");
  RequantJob job;
  job.src = &src;
  job.dtype = dtype;
  job.out = out;
  job.rows = size_t(src.shape[0]) * size_t(src.shape[1]);
  job.per_row = K / ops::kQuantBlockValues;
  job.row_bytes = job.per_row * size_t(flyx_block_bytes(dtype));
  job.src_row = K / size_t(flyx_block_values(src.dtype)) * size_t(flyx_block_bytes(src.dtype));
  return job;
}

// One fill's rows: every job's rows through one counter, so each row's blocks depend on its values alone and the bits
// are the same on any number of threads.  A thread that fails stops the others at their next row and its exception is
// rethrown after every thread has joined.
struct RequantPool {
  std::vector<RequantJob> jobs;
  std::vector<size_t> first_row;  // job i's first row in the counter, then the total
  std::atomic<size_t> next{0};
  std::atomic<size_t> rows_done{0};
  std::mutex failed_mu;
  std::exception_ptr failed;
  std::vector<std::thread> threads;
  bool joined = false, trimmed = false;
  // The line the serial re-quantize printed, when the fill's last row is done (verbose only): its time is the fill's,
  // not bind's wait.
  bool report = false;
  int tensors = 0, dtype = 0;
  uint64_t file_bytes = 0, held_bytes = 0;
  double started = 0, ended = 0;  // load_clock() when the fill started and at its last row

  ~RequantPool() { join_threads(); }
  void join_threads() {
    for (auto& t : threads)
      if (t.joinable()) t.join();
    threads.clear();
    joined = true;
  }
  // The file's pages of the tensors it read leave this process's working set, once, after the last row (bind reads
  // the new blocks, not these: runtime/working_set.h).
  void trim_sources() {
    if (trimmed) return;
    trimmed = true;
    for (const RequantJob& j : jobs) trim_mapped_pages(j.src->data, size_t(j.src->nbytes));
  }
  void report_line() {
    std::fprintf(stderr,
                 "flyx-cuda: draft-only experts: %d tensors, %.0f MiB as stored -> %.0f MiB as %s (%.2f s)\n", tensors,
                 double(file_bytes) / (1 << 20), double(held_bytes) / (1 << 20),
                 dtype == FLYX_DT_GGML_Q4_K ? "Q4_K" : "IQ4_XS", ended - started);
  }
  void run();
};

void RequantPool::run() {
  try {
    std::vector<float> x;
    for (size_t i; (i = next.fetch_add(1)) < first_row.back();) {
      const size_t j = size_t(std::upper_bound(first_row.begin(), first_row.end(), i) - first_row.begin()) - 1;
      const RequantJob& job = jobs[j];
      const size_t K = size_t(job.src->shape[2]), row = i - first_row[j];
      if (x.size() < K) x.resize(K);
      decode_row(job.src->dtype, static_cast<const uint8_t*>(job.src->data) + row * job.src_row, K, x.data());
      for (size_t b = 0; b < job.per_row; ++b)
        ops::quantize_block(job.dtype, x.data() + b * ops::kQuantBlockValues,
                            job.out + row * job.row_bytes + b * size_t(flyx_block_bytes(job.dtype)));
      if (rows_done.fetch_add(1, std::memory_order_relaxed) + 1 == first_row.back()) {
        // This thread finished the last row: the fill's time is now (the open's thread may not join it for seconds).
        std::lock_guard lock(failed_mu);
        ended = load_clock();
        if (report && !failed) report_line();
      }
    }
  } catch (...) {
    next.store(first_row.back());  // the others stop at their next row
    std::lock_guard lock(failed_mu);
    if (!failed) failed = std::current_exception();
  }
}

namespace {

// Starts `threads` workers; the calling thread runs rows too when `caller`.  A thread that fails to start leaves its
// share to the others, and when none starts the calling thread runs them.
void start_pool(RequantPool& p, size_t threads, bool caller) {
  const size_t workers = caller ? (threads > 0 ? threads - 1 : 0) : threads;
  try {
    p.threads.reserve(workers);
    for (size_t t = 0; t < workers; ++t) p.threads.emplace_back([&p] { p.run(); });
  } catch (...) {
    // No more threads (std::system_error under resource pressure): those started share the rest.
  }
  if (caller || p.threads.empty()) p.run();
}

}  // namespace

void decode_row(int dtype, const uint8_t* row, size_t K, float* out) {
  namespace g = ops::ggml;
  // The K-quants and Q8_0 a block at a time in float: every product below is exact in float (a binary16 scale's 11
  // bits times a 6- or 8-bit scale and a code of at most 6), so the one rounding left, the last, is the float64
  // reference's value rounded once to float.  Other types go through that reference value by value.
  const size_t blocks = K / size_t(flyx_block_values(dtype));
  if (dtype == FLYX_DT_GGML_Q4_K || dtype == FLYX_DT_GGML_Q5_K) {
    const bool five = dtype == FLYX_DT_GGML_Q5_K;
    for (size_t b = 0; b < blocks; ++b, out += 256) {
      const uint8_t* p = row + b * size_t(flyx_block_bytes(dtype));
      uint16_t d16, m16;
      std::memcpy(&d16, p, 2), std::memcpy(&m16, p + 2, 2);
      const float d = f16(d16), dmin = f16(m16);
      const uint8_t* scales = p + 4;
      const uint8_t* qh = five ? p + 16 : nullptr;
      const uint8_t* qs = five ? p + 48 : p + 16;
      for (int grp = 0; grp < 8; ++grp) {
        int sc, mn;
        g::k_scale_min(scales, grp, &sc, &mn);
        const float a = d * float(sc), m = dmin * float(mn);
        for (int l = 0; l < 32; ++l) {
          int code = (qs[grp / 2 * 32 + l] >> (4 * (grp % 2))) & 15;
          if (five) code |= ((qh[l] >> grp) & 1) << 4;
          out[32 * grp + l] = a * float(code) - m;
        }
      }
    }
    return;
  }
  if (dtype == FLYX_DT_GGML_Q6_K) {
    for (size_t b = 0; b < blocks; ++b, out += 256) {
      const uint8_t* p = row + b * 210;
      const uint8_t *ql = p, *qh = p + 128;
      const auto* sc = reinterpret_cast<const int8_t*>(p + 192);
      uint16_t d16;
      std::memcpy(&d16, p + 208, 2);
      const float d = f16(d16);
      for (int j = 0; j < 256; ++j) {
        const int part = j / 128, grp = j % 128 / 32, l = j % 32;
        const int low = (ql[part * 64 + grp % 2 * 32 + l] >> (grp / 2 * 4)) & 15;
        const int high = (qh[part * 32 + l] >> (grp * 2)) & 3;
        out[j] = d * float(sc[j / 16]) * float((low | high << 4) - 32);
      }
    }
    return;
  }
  if (dtype == FLYX_DT_GGML_Q8_0) {
    for (size_t b = 0; b < blocks; ++b, out += 32) {
      const uint8_t* p = row + b * 34;
      uint16_t d16;
      std::memcpy(&d16, p, 2);
      const float d = f16(d16);
      for (int j = 0; j < 32; ++j) out[j] = d * float(int8_t(p[2 + j]));
    }
    return;
  }
  for (size_t k = 0; k < K; ++k) out[k] = float(g::value(dtype, row, k));
}

DraftExperts::~DraftExperts() {
  if (requant) {
    requant->join_threads();  // no exception: a failed or cancelled open still waits for its threads
    requant->trim_sources();
  }
  for (int i = 0; i < tensors; ++i) hold_view_source(&views[size_t(i)], nullptr);
}

void DraftExperts::join() {
  if (!requant) return;
  const bool first = !requant->joined;
  requant->join_threads();
  if (first) {
    requant->trim_sources();  // #203's trim: the fill read these pages, bind reads the new blocks
    if (verbose && !requant->failed && requant->ended == 0) {  // a fill of no rows never reported
      requant->ended = load_clock();
      requant->report_line();
    }
  }
  if (!requant->failed) return;
  try {
    std::rethrow_exception(requant->failed);
  } catch (const std::exception& e) {
    throw DraftRequantError(e.what());
  }
}

uint64_t DraftExperts::release_blocks() {
  uint64_t freed = 0;
  for (size_t i = 0; i < bytes.size(); ++i) {
    freed += bytes[i].size();
    std::vector<uint8_t>().swap(bytes[i]);
    views[i].data = nullptr;
  }
  return freed;
}

void requantize(const flyx_tensor_view& src, int dtype, uint8_t* out, size_t threads) {
  RequantPool p;
  p.jobs.push_back(requant_job(src, dtype, out));
  p.first_row = {0, p.jobs[0].rows};
  start_pool(p, threads, true);
  p.join_threads();
  if (p.failed) std::rethrow_exception(p.failed);
}

int draft_expert_dtype(const flyx_model_desc& d, const BackendOptions& o) {
  if (o.draft_experts >= 0) return o.draft_experts;
  // auto: only a load that sheds target experts for the drafter gains from a smaller one; where every expert stays on
  // the GPU the file's bits draft best.
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_MOE && o.gpu_experts < d.blocks[i].moe.n_experts) return kDraftExpertsAutoType;
  return 0;
}

std::vector<int> draft_expert_weights(const flyx_model_desc& d, int dtype) {
  std::vector<int> out;
  if (!ops::quantize_supported(dtype)) return out;
  std::set<int> draft_moe;
  for (int i = 0; i < d.n_blocks; ++i) {
    const flyx_block& b = d.blocks[i];
    if (b.kind == FLYX_BLOCK_MTP && b.mtp.mlp >= 0 && b.mtp.mlp < d.n_blocks &&
        d.blocks[b.mtp.mlp].kind == FLYX_BLOCK_MOE)
      draft_moe.insert(b.mtp.mlp);
  }
  std::set<int> target_read;  // a weight a target block reads too keeps its bits
  for (int i = 0; i < d.n_blocks; ++i)
    if (d.blocks[i].kind == FLYX_BLOCK_MOE && !draft_moe.count(i))
      for (int w : experts_of(d.blocks[i].moe)) target_read.insert(w);
  for (int i : draft_moe)
    for (int w : experts_of(d.blocks[i].moe)) {
      if (w < 0 || w >= d.n_weights || target_read.count(w)) continue;
      const flyx_weight& fw = d.weights[w];
      const flyx_tensor_view* v = fw.t;
      if (!v || !v->data || fw.scale || fw.scale2 || v->ndim != 3 || !ggml_blocks(v->dtype) ||
          v->shape[2] % ops::kQuantBlockValues || bits_of(v->dtype) <= bits_of(dtype))
        continue;
      if (std::find(out.begin(), out.end(), w) == out.end()) out.push_back(w);
    }
  return out;
}

bool draft_experts(const flyx_model_desc& d, const BackendOptions& o, bool fill, DraftExperts* out, bool verbose) {
  const int dtype = draft_expert_dtype(d, o);
  const std::vector<int> ws = draft_expert_weights(d, dtype);
  if (ws.empty()) return false;
  DraftExperts& de = *out;
  if (de.tensors) throw std::logic_error("draft_experts: a DraftExperts filled before");
  de.dtype = dtype;
  de.weights.assign(d.weights, d.weights + d.n_weights);
  de.views.resize(ws.size());  // sized once: weights[w].t points into it
  if (fill) de.bytes.resize(ws.size());
  std::vector<RequantJob> jobs;
  if (fill) jobs.reserve(ws.size());
  for (size_t i = 0; i < ws.size(); ++i) {
    const flyx_tensor_view& src = *d.weights[ws[i]].t;
    const size_t rows = size_t(src.shape[0]) * size_t(src.shape[1]), K = size_t(src.shape[2]);
    const size_t row_bytes = K / ops::kQuantBlockValues * size_t(flyx_block_bytes(dtype));
    flyx_tensor_view& v = de.views[i];
    v = src;
    v.dtype = dtype;
    v.nbytes = rows * row_bytes;
    v.file = nullptr;  // no longer the file's bytes
    v.file_offset = 0;
    v.read_at = nullptr;
    de.file_bytes += src.nbytes;
    de.held_bytes += v.nbytes;
    if (fill) {
      auto& held = de.bytes[i];
      held.resize(v.nbytes);
      v.data = held.data();
      jobs.push_back(requant_job(src, dtype, held.data()));  // every tensor checked before any thread starts
    }
    de.weights[size_t(ws[i])].t = &v;
    hold_view_source(&v, &src);
    ++de.tensors;
  }
  de.desc = d;
  de.desc.weights = de.weights.data();
  if (fill) {
    // The fill runs beside the open (DraftExperts::join waits before the blocks are read): the same rows, the same
    // function, on the loader's own pool size.  No row's bits depend on how many threads run them.
    de.verbose = verbose;
    de.requant = std::make_shared<RequantPool>();
    de.requant->jobs = std::move(jobs);
    de.requant->first_row.assign(1, 0);
    for (const RequantJob& j : de.requant->jobs)
      de.requant->first_row.push_back(de.requant->first_row.back() + j.rows);
    de.requant->report = verbose;
    de.requant->tensors = de.tensors;
    de.requant->dtype = dtype;
    de.requant->file_bytes = de.file_bytes;
    de.requant->held_bytes = de.held_bytes;
    de.requant->started = load_clock();
    start_pool(*de.requant, RowPool::default_threads(), false);
  }
  return true;
}

}  // namespace flyx::cuda
