// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rows of the file onto the device or into host memory, packed as the kernels read them, or quantized on the way.
#include <numeric>

#include "backends/cuda/loader/loader.h"
#include "backends/cuda/runtime/row_pool.h"
#include "backends/cuda/runtime/stopwatch.h"

namespace flyx::cuda {

void rows_to_bf16(const float* x, int ldx, int rows, int K, bf16* out, cudaStream_t st);  // kernels/common/launch.cu

namespace {

const RowOrder& order_of(const std::vector<RowOrder>& orders, size_t i) {
  static const RowOrder none;
  return i < orders.size() ? orders[i] : none;
}

size_t align256(size_t n) { return (n + 255) / 256 * 256; }

}  // namespace

void WeightLoader::parallel_rows(size_t n, const std::function<void(size_t, size_t)>& fn) {
  const size_t threads = RowPool::default_threads();
  if (n <= 1 || threads <= 1) {
    if (n) fn(0, n);
    return;
  }
  if (!pool_) pool_ = std::make_unique<RowPool>(threads);
  pool_->run(n, fn);
}

void WeightLoader::pack_rows(const RowChunk& chunk, const RowFormat& format, std::span<const RowRun> runs) {
  const Stopwatch watch;
  const auto pack = [&](size_t from, size_t to) {
    for (const RowRun& run : runs) {
      const size_t lo = std::max(from, run.from), hi = std::min(to, run.from + run.rows);
      if (lo >= hi) continue;
      chunk.each_run(lo, hi, [&](size_t row, size_t rows, const uint8_t* in) {
        format.pack(in, rows, run.to.past(format.row, row - run.from));
      });
    }
  };
  constexpr size_t kOneThread = size_t(256) << 10;  // bytes packed sooner than the pool wakes
  if (chunk.rows() * format.file_row <= kOneThread) pack(0, chunk.rows());
  else parallel_rows(chunk.rows(), pack);
  times_.pack_s += watch.seconds();
}

RowChunk WeightLoader::read_rows(const RowSource& source, const RowFormat& format, size_t first, size_t rows) {
  const Stopwatch watch;
  RowChunk chunk(reads_, source, format.file_row, first, rows);
  times_.read_s += watch.seconds();
  return chunk;
}

void WeightLoader::lay_rows(const RowSource& source, const RowFormat& format, const RunPlan& plan) {
  if (measuring() || !source.rows) return;
  const size_t slot_rows = format.slot_rows();
  if (!source.mapped) times_.file_bytes += source.rows * format.file_row;
  source.read_ahead(reads_, format);
  std::vector<RowRun> runs, packed;
  for (size_t first = 0; first < source.rows; first += slot_rows) {
    const size_t rows = std::min(slot_rows, source.rows - first);
    runs.clear();
    plan(first, rows, runs);
    size_t staged = 0;
    for (const RowRun& run : runs) staged += run.device ? run.rows : 0;
    LoadStaging::Room room;
    if (staged) {
      const Stopwatch watch;
      room = staging().room(RowPlanes::bytes(format.row, staged));
      times_.copy_s += watch.seconds();
    }
    // The runs for the device one after the other in the room, those for the host where they stay.
    const RowPlanes in_room = RowPlanes::in(room.at, format.row, staged);
    packed = runs;
    size_t before = 0;
    for (RowRun& run : packed)
      if (run.device) run.to = in_room.past(format.row, std::exchange(before, before + run.rows));
    pack_rows(read_rows(source, format, first, rows), format, packed);
    for (size_t i = 0; i < runs.size(); ++i)
      for (size_t p = 0; p < kRowPlanes && runs[i].device; ++p)
        if (format.row[p]) staging().send(runs[i].to.at[p], packed[i].to.at[p], runs[i].rows * format.row[p]);
    if (staged) staging().sent(room);
  }
}

void WeightLoader::lay_rows(const RowSource& source, const RowFormat& format, const RowPlanes& to, bool host) {
  lay_rows(source, format, [&](size_t first, size_t rows, std::vector<RowRun>& runs) {
    runs.push_back({0, rows, !host, to.past(format.row, first)});
  });
}

void WeightLoader::upload(void* dst, const void* src, size_t bytes, bool host) {
  // A short one is not worth a read of its own.
  const RowSource source = bytes < (size_t(1) << 20) ? RowSource::memory(src, bytes) : RowSource::of(src, bytes);
  lay_rows(source, plain_rows(1), {{static_cast<uint8_t*>(dst)}}, host);
}

// ---- one weight ----------------------------------------------------------------------------
const flyx_tensor_view& WeightLoader::view(int w) const {
  if (w < 0 || w >= desc_.n_weights || !desc_.weights[w].t)
    throw std::runtime_error("weight " + std::to_string(w) + " missing");
  return *desc_.weights[w].t;
}

StackForm WeightLoader::form_of(int w, int64_t K) const {
  const StackForm f = flyx::backends::weight_form(desc_.weights[w]);
  return f == StackForm::blocks && !(packable(w) && view(w).shape[1] == K) ? StackForm::dense : f;
}

std::vector<WeightLoader::PlaneRows> WeightLoader::rows_of(int w, StackForm form, const RowOrder& order) const {
  const flyx_tensor_view& v = view(w);
  const size_t rows = size_t(v.shape[0]), K = numel(&v) / rows;
  const RowSource source = RowSource::of(v.data, rows, order);
  if (form == StackForm::blocks) return {{0, source, block_rows(v.dtype, K)}};
  if (form == StackForm::dense) {
    if (!numbers(&v)) throw std::runtime_error(std::string(v.name) + ": a bf16 matrix from this dtype");
    return {{0, source, bf16_rows(v, K, scale_of(w))}};
  }
  if (v.dtype == FLYX_DT_GGML_NVFP4) {
    if (K % 64) throw std::runtime_error(std::string(v.name) + ": GGML NVFP4 K must be a multiple of 64");
    return {{0, source, nvfp4_rows(K, float(scale_of(w)))}};
  }
  // ModelOpt's: a tensor of codes, one of scales, and one gain (lay_weight's).
  if (order) throw std::runtime_error(std::string(v.name) + ": NVFP4 rows are uploaded as stored");
  const flyx_tensor_view *scales = desc_.weights[w].scale, *gain = desc_.weights[w].scale2;
  if (!scales || !gain || scales->dtype != FLYX_DT_F8E4M3 || gain->dtype != FLYX_DT_F32)
    throw std::runtime_error(std::string(v.name) + ": bad NVFP4 scales");
  return {{0, source, plain_rows(K / 2)}, {1, RowSource::of(scales->data, rows), plain_rows(K / 16)}};
}

void WeightLoader::lay_weight(int w, StackForm form, const RowOrder& order, const RowPlanes& to, bool host) {
  const flyx_tensor_view& v = *t(w);
  if (measuring() || !numel(&v)) return;
  for (const PlaneRows& p : rows_of(w, form, order)) {
    RowPlanes at = to;
    if (p.plane) at = {{to.at[p.plane]}};
    lay_rows(p.source, p.format, at, host);
  }
  if (form != StackForm::fp4 || v.dtype != FLYX_DT_NVFP4) return;
  const std::vector<float> gains(size_t(v.shape[0]), static_cast<const float*>(desc_.weights[w].scale2->data)[0]);
  upload(to.at[2], gains.data(), gains.size() * sizeof(float), host);
}

void WeightLoader::tensor_ahead(int w) {
  if (!reads_.active() || w < 0 || w >= desc_.n_weights) return;
  const flyx_tensor_view* const v = desc_.weights[w].t;
  if (!v || !v->data || !v->nbytes || v->ndim != 2) return;
  for (const PlaneRows& p : rows_of(w, form_of(w, v->shape[1]), {})) p.source.read_ahead(reads_, p.format);
}

// ---- quantized on the way ------------------------------------------------------------------
// A chunk of rows at a time: packed into a slot as they are held otherwise (bf16, or GGML blocks, which the device
// decodes), copied to the device, quantized there, and left at `to` or fetched into the slot and from it to host
// memory when its turn comes again.
void WeightLoader::quantize_rows(const std::vector<int>& ws, const std::vector<RowOrder>& orders, DraftQuant q,
                                 const RowPlanes& to) {
  if (measuring()) return;
  struct Input {
    PlaneRows rows;
    int dtype;
    bool blocks;
  };
  const size_t K = size_t(t(ws[0])->shape[1]);
  std::vector<Input> inputs;
  RowBytes sent{};  // the most a row takes as it is sent
  bool blocks = false;
  for (size_t i = 0; i < ws.size(); ++i) {
    const flyx_tensor_view& v = *t(ws[i]);
    const bool packed = packable(ws[i]);
    inputs.push_back({rows_of(ws[i], packed ? StackForm::blocks : StackForm::dense, order_of(orders, i))[0], v.dtype,
                      packed});
    for (size_t p = 0; p < kRowPlanes; ++p) sent[p] = std::max(sent[p], inputs.back().rows.format.row[p]);
    blocks = blocks || packed;
  }
  if (blocks) blocks_init();
  const bool host = to_host();
  const RowBytes made = quant_row_planes(q, K), returned = host ? made : RowBytes{};

  LoadStaging& S = staging();
  const size_t decoded = blocks ? sizeof(int) + K * (sizeof(float) + sizeof(bf16)) : 0;
  size_t chunk = (kLoadSlotBytes - 2 * 16 * kRowPlanes) / (total(sent) + total(returned));
  if (!chunk) throw std::runtime_error(std::string(t(ws[0])->name) + ": a row larger than the load's staging buffer");
  uint8_t* device = S.device_rows(total(sent) + decoded + total(returned), &chunk);
  const auto part = [&](size_t row) { return std::exchange(device, device + align256(chunk * row)); };
  RowPlanes on_device, quantized;
  for (size_t p = 0; p < kRowPlanes; ++p) on_device.at[p] = part(sent[p]);
  for (size_t p = 0; p < kRowPlanes; ++p) quantized.at[p] = part(returned[p]);
  int* index = nullptr;
  float* values = nullptr;
  auto* rounded = reinterpret_cast<bf16*>(on_device.at[0]);
  if (blocks) {
    index = reinterpret_cast<int*>(part(sizeof(int)));
    values = reinterpret_cast<float*>(part(K * sizeof(float)));
    rounded = reinterpret_cast<bf16*>(part(K * sizeof(bf16)));
    std::vector<int> all(chunk);
    std::iota(all.begin(), all.end(), 0);
    upload(index, all.data(), all.size() * sizeof(int), /*host=*/false);
  }

  size_t first = 0;  // the input's first row among them all
  for (const Input& in : inputs) {
    const auto& [plane, source, format] = in.rows;
    times_.file_bytes += source.rows * format.file_row;
    source.read_ahead(reads_, format);
    const size_t slot_rows = format.slot_rows();
    for (size_t r0 = 0; r0 < source.rows; r0 += slot_rows) {
      const RowChunk read = read_rows(source, format, r0, std::min(slot_rows, source.rows - r0));
      for (size_t r = 0; r < read.rows(); r += chunk) {
        const size_t n = std::min(chunk, read.rows() - r);
        const Stopwatch wait;
        LoadStaging::Slot& slot = S.take();
        times_.copy_s += wait.seconds();
        size_t used = 0;
        const RowPlanes laid = RowPlanes::in(slot.buf, format.row, n, &used);
        const RowRun whole{r, n, true, laid};
        pack_rows(read, format, {&whole, 1});
        for (size_t p = 0; p < kRowPlanes; ++p)
          if (format.row[p]) S.send(on_device.at[p], laid.at[p], n * format.row[p]);
        if (!host) S.sent(slot);
        const bf16* rows = reinterpret_cast<const bf16*>(on_device.at[0]);
        if (in.blocks) {
          const auto* scales = format.row[1] ? reinterpret_cast<const uint16_t*>(on_device.at[1]) : nullptr;
          embed_blocks(index, BlockMat{on_device.at[0], scales, in.dtype, int(n)}, int(K), values, int(n), S.stream());
          rows_to_bf16(values, int(K), int(n), int(K), rounded, S.stream());
          rows = rounded;
        }
        const RowPlanes final = to.past(made, first + r0 + r), out = host ? quantized : final;
        if (q == DraftQuant::kNvfp4)
          quantize_nvfp4(rows, int(n), int(K), out.at[0], out.at[1], reinterpret_cast<float*>(out.at[2]), S.stream());
        else quantize_q8_0(rows, int(n), int(K), out.at[0], reinterpret_cast<uint16_t*>(out.at[1]), S.stream());
        if (!host) continue;
        const RowPlanes back = RowPlanes::in(slot.buf + (used + 15) / 16 * 16, made, n);
        for (size_t p = 0; p < kRowPlanes; ++p)
          if (made[p]) S.fetch(back.at[p], quantized.at[p], n * made[p]);
        S.sent(slot);
        slot.then = [this, back, final, made, n] {
          for (size_t p = 0; p < kRowPlanes; ++p)
            if (made[p])
              lay_rows(RowSource::memory(back.at[p], n), plain_rows(made[p]), {{final.at[p]}}, /*host=*/true);
        };
      }
    }
    first += source.rows;
  }
  if (host) S.settle();
}

}  // namespace flyx::cuda
