// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/loader/row_format.h"

#include <cstring>
#include <stdexcept>

#include "backends/cuda/backend.h"
#include "backends/cuda/loader/expert_planes.h"

namespace flyx::cuda {

size_t RowFormat::slot_rows() const {
  const size_t rows = std::min(load_slot_payload(row[1], row[2]) / total(row), kLoadSlotBytes / file_row);
  if (!rows) throw std::runtime_error("a row larger than the load's staging buffer");
  return rows;
}

RowFormat plain_rows(size_t row_bytes) {
  return {row_bytes, {row_bytes}, [row_bytes](const uint8_t* in, size_t rows, const RowPlanes& out) {
            std::memcpy(out.at[0], in, rows * row_bytes);
          }};
}

RowFormat bf16_rows(const flyx_tensor_view& v, size_t K, double gain) {
  const size_t row = K * sizeof(uint16_t);
  if (v.dtype == FLYX_DT_BF16 && gain == 1) return plain_rows(row);
  const int span = std::max(1, flyx_block_values(v.dtype));
  size_t values = 1;
  for (int i = 0; i < v.ndim; ++i) values *= size_t(v.shape[i]);
  const size_t file_row = size_t(v.nbytes) / (values / size_t(span)) * (K / size_t(span));
  return {file_row, {row}, [v, K, gain](const uint8_t* in, size_t rows, const RowPlanes& out) {
            flyx_tensor_view from = v;
            from.data = in;
            auto* to = reinterpret_cast<uint16_t*>(out.at[0]);
            for (size_t i = 0; i < rows * K; ++i) to[i] = float_to_bf16(float(ops::load(&from, i) * gain));
          }};
}

RowFormat nvfp4_rows(size_t K, std::optional<float> gain) {
  const size_t blocks = K / 64;
  return {blocks * 36,
          {K / 2, K / 16, gain ? sizeof(float) : 0},
          [blocks, gain](const uint8_t* in, size_t rows, const RowPlanes& out) {
            pack_expert_nvfp4(in, rows * blocks, out.at[0], out.at[1]);
            if (gain) std::fill_n(reinterpret_cast<float*>(out.at[2]), rows, *gain);
          }};
}

RowFormat block_rows(int dtype, size_t K) {
  const BlockLayout l = blocks_layout(dtype);
  if (!l.values) throw std::runtime_error("a block type the kernels do not take");
  const size_t blocks = K / size_t(l.values);
  return {blocks * size_t(l.bytes),
          {blocks * size_t(l.stride), blocks * size_t(l.scales) * sizeof(uint16_t)},
          [dtype, blocks](const uint8_t* in, size_t rows, const RowPlanes& out) {
            blocks_pack(dtype, in, rows * blocks, out.at[0], reinterpret_cast<uint16_t*>(out.at[1]));
          }};
}

RowFormat head_plane_rows(int dtype, size_t K, std::atomic<bool>* finite) {
  RowFormat f = block_rows(dtype, K);
  const size_t units = K / size_t(blocks_layout(dtype).values), scales = f.row[1] / sizeof(uint16_t);
  f.pack = [blocks = f.pack, units, scales, finite](const uint8_t* in, size_t rows, const RowPlanes& out) {
    blocks(in, rows, out);
    head_planes_pack(out.at[0], rows, int(units));
    const auto* s = reinterpret_cast<const uint16_t*>(out.at[1]);
    for (size_t i = 0; i < rows * scales; ++i)
      if ((s[i] & 0x7C00u) == 0x7C00u) *finite = false;  // binary16's infinities and NaNs
  };
  return f;
}

RowFormat expert_rows(const flyx_tensor_view& v, const ExpertLayout& layout) {
  const size_t K = size_t(v.shape[2]);
  if (layout.format == ExpertLayout::nvfp4) return nvfp4_rows(K, std::nullopt);
  if (layout.format == ExpertLayout::bf16_rows) return bf16_rows(v, K, 1);
  const BlockLayout l = blocks_layout(v.dtype);
  const size_t units = K / size_t(l.values), file_row = units * size_t(l.bytes), pitch = layout.e8_row;
  return {file_row,
          {layout.payload_row, layout.scales_row, pitch},
          [dtype = v.dtype, units, file_row, pitch, payload = layout.payload_row](const uint8_t* in, size_t rows,
                                                                                const RowPlanes& out) {
            if (!pitch) return expert_blocks_pack(dtype, in, rows * units, out.at[0], out.at[1]);
            // Extract the exponents once. Mixed inputs also need the same bytes without the row padding.
            for (size_t r = 0; r < rows; ++r) {
              uint8_t* const e8 = out.at[2] + r * pitch;
              expert_blocks_pack(dtype, in + r * file_row, units, out.at[0] + r * payload, e8);
              if (out.at[1]) std::memcpy(out.at[1] + r * units, e8, units);
              std::memset(e8 + units, 0, pitch - units);
            }
          }};
}

size_t RowSource::rows_before(size_t p, size_t r) const {
  size_t before = 0, each = turn();  // the turn's rows before the part's
  for (size_t i = 0; i < p; ++i) before += parts[i].rows;
  const size_t left = r % each;
  return r / each * parts[p].rows + std::min(parts[p].rows, left - std::min(left, before));
}

void RowSource::read_ahead(FileReads& reads, const RowFormat& f) const {
  if (!reads.active() || order || mapped) return;
  const size_t chunk = f.slot_rows();
  for (size_t r = 0; r < rows; r += chunk)
    for (size_t p = 0; p < parts.size(); ++p) {
      const size_t from = rows_before(p, r), to = rows_before(p, std::min(rows, r + chunk));
      reads.ahead(parts[p].file, parts[p].file + from * f.file_row, (to - from) * f.file_row);
    }
}

RowChunk::RowChunk(FileReads& reads, const RowSource& source, size_t file_row, size_t first, size_t rows)
    : source_(source), file_row_(file_row), first_(first), rows_(rows) {
  if (source.order) return;  // from the mapping, a row at a time
  for (size_t p = 0; p < source.parts.size(); ++p) {
    const size_t from = source.rows_before(p, first), to = source.rows_before(p, first + rows);
    const uint8_t* const file = source.parts[p].file + from * file_row;
    read_.push_back({from, file});
    if (!source.mapped) ranges_.push_back(reads.get(file, (to - from) * file_row));
  }
  for (size_t p = 0; p < ranges_.size(); ++p) read_[p].bytes = ranges_[p].data();
}

}  // namespace flyx::cuda
