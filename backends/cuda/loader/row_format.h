// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What an upload is made of: the rows of the file it reads, in which order, and how each is packed for the kernels.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "backends/cuda/loader/file_reads.h"
#include "backends/cuda/loader/layout.h"
#include "flyx/backend_abi.h"

namespace flyx::cuda {

// The planes a matrix's packed rows lie in: the values' codes, then the blocks' scales, then what a format keeps beside
// them (NVFP4's float32 gain a row, MXFP4's E8M0 exponents).
inline constexpr size_t kRowPlanes = 3;
using RowBytes = std::array<size_t, kRowPlanes>;  // a row's bytes in each, 0 where there is no such plane

inline size_t total(const RowBytes& row) { return std::accumulate(row.begin(), row.end(), size_t(0)); }

// Where a row's bytes of each plane are.
struct RowPlanes {
  std::array<uint8_t*, kRowPlanes> at{};
  // Those of the row `rows` rows further on.
  RowPlanes past(const RowBytes& row, size_t rows) const {
    RowPlanes p;
    for (size_t i = 0; i < kRowPlanes; ++i) p.at[i] = at[i] ? at[i] + rows * row[i] : nullptr;
    return p;
  }
  // The planes of `rows` rows in one buffer, each from a 16-byte boundary; *end: where they end.
  static RowPlanes in(uint8_t* buffer, const RowBytes& row, size_t rows, size_t* end = nullptr) {
    RowPlanes p;
    size_t used = 0;
    for (size_t i = 0; i < kRowPlanes; ++i) {
      if (!row[i]) continue;
      used = (used + 15) / 16 * 16;
      if (buffer) p.at[i] = buffer + used;
      used += rows * row[i];
    }
    if (end) *end = used;
    return p;
  }
  static size_t bytes(const RowBytes& row, size_t rows) {
    size_t end = 0;
    (void)in(nullptr, row, rows, &end);
    return end;
  }
};

// How a row of the file becomes a row of the planes.
struct RowFormat {
  size_t file_row = 0;
  RowBytes row{};
  // `rows` rows that lie end to end in the file, from `in` on.
  std::function<void(const uint8_t* in, size_t rows, const RowPlanes& out)> pack;

  // The rows a staging slot holds, packed and as the core's longest read of the file brings them.
  size_t slot_rows() const;
};

RowFormat plain_rows(size_t row_bytes);  // as they are
// Values of any type decoded and rounded once to bf16, times `gain`.
RowFormat bf16_rows(const flyx_tensor_view& v, size_t K, double gain);
// GGML's NVFP4 blocks as the kernels' planes; gain: the third plane, each row's.
RowFormat nvfp4_rows(size_t K, std::optional<float> gain);
// Packed GGML blocks: their payload and their scales.
RowFormat block_rows(int dtype, size_t K);
// A Q8_0 head's with its codes as head_planes.cuh lays them; *finite turns false at a scale that is no finite number.
RowFormat head_plane_rows(int dtype, size_t K, std::atomic<bool>* finite);
// The experts of a layer's projection, in the planes `layout` gives a row.
RowFormat expert_rows(const flyx_tensor_view& v, const ExpertLayout& layout);

// The stored row that row r of an upload is, for a weight whose file keeps its rows in another order than the kernels
// (empty: the same order).
using RowOrder = std::function<size_t(size_t)>;

// The rows of an upload in the file's mapping.  Several weights are stacked a turn at a time: a turn is some rows of
// each, one weight after the other (an expert's gate rows, then its up rows), and each weight's own lie end to end.
struct RowSource {
  struct Part {
    const uint8_t* file;
    size_t rows;  // a turn's
  };
  std::vector<Part> parts;
  size_t rows = 0;
  RowOrder order;       // one weight's only
  bool mapped = false;  // never asked of the core

  static RowSource of(const void* file, size_t rows, RowOrder order = {}) {
    return {{{static_cast<const uint8_t*>(file), rows}}, rows, std::move(order)};
  }
  // Bytes that are there as they are: no read of the core's.
  static RowSource memory(const void* bytes, size_t rows) {
    RowSource s = of(bytes, rows);
    s.mapped = true;
    return s;
  }
  size_t turn() const {
    size_t n = 0;
    for (const Part& p : parts) n += p.rows;
    return n;
  }
  // Part p's rows among the upload's first r.
  size_t rows_before(size_t p, size_t r) const;
  // Asks the core for the bytes of every chunk of `f.slot_rows()` rows, for a RowChunk of the same rows later.
  void read_ahead(FileReads& reads, const RowFormat& f) const;
};

// Rows first .. first + rows - 1 of a source, in memory while this lives: as the core read them, or in the mapping.
class RowChunk {
 public:
  RowChunk(FileReads& reads, const RowSource& source, size_t file_row, size_t first, size_t rows);
  size_t rows() const { return rows_; }
  // fn(row, n, in) for each run of the chunk's rows [from, to) that lies end to end in memory.
  template <class Fn>
  void each_run(size_t from, size_t to, Fn&& fn) const {
    if (source_.order) {
      const uint8_t* const file = source_.parts[0].file;
      for (size_t r = from; r < to; ++r) fn(r, size_t(1), file + source_.order(first_ + r) * file_row_);
      return;
    }
    const size_t turn = source_.turn();
    for (size_t r = from; r < to;) {
      size_t p = 0, in_part = (first_ + r) % turn;
      while (in_part >= source_.parts[p].rows) in_part -= source_.parts[p++].rows;
      const size_t n = std::min(to - r, source_.parts[p].rows - in_part);
      const size_t own = (first_ + r) / turn * source_.parts[p].rows + in_part;  // the row of the part's own
      fn(r, n, read_[p].bytes + (own - read_[p].first) * file_row_);
      r += n;
    }
  }

 private:
  struct Read {
    size_t first;  // the part's own row the bytes begin at
    const uint8_t* bytes;
  };
  const RowSource& source_;
  size_t file_row_, first_, rows_;
  std::vector<FileReads::Range> ranges_;
  std::vector<Read> read_;  // a part each
};

}  // namespace flyx::cuda
