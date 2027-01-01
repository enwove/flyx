// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/pdf_filters.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace flyx::document::pdf {

void ascii_hex(std::string_view in, std::string* out) {
  decode_hex_bytes(reinterpret_cast<const uint8_t*>(in.data()), std::min(in.find('>'), in.size()), out);
}

bool ascii85(std::string_view in, std::string* out) {
  in = in.substr(0, in.find('~'));
  const auto* p = reinterpret_cast<const uint8_t*>(in.data());
  const size_t n = in.size(), start = out->size();
  // Five characters give four bytes, a z alone as many.
  out->resize(start + (n / 5 + 1 + size_t(std::count(in.begin(), in.end(), 'z'))) * 4);
  char* to = out->data() + start;
  auto put = [&](uint32_t v, int bytes) {
    for (int b = 0; b < bytes; ++b) *to++ = char((v >> (24 - 8 * b)) & 0xff);
  };
  uint32_t group = 0;
  int k = 0;
  bool ok = true;
  for (size_t i = 0; ok && i < n; ++i) {
    const uint8_t c = p[i];
    if (c >= '!' && c <= 'u') {
      group = group * 85u + uint32_t(c - '!');
      if (++k < 5) continue;
      put(group, 4);
      group = 0;
      k = 0;
    } else if (c == 'z' && k == 0) {
      put(0, 4);
    } else {
      ok = ws(c);
    }
  }
  if (ok && k > 1) {
    for (int pad = k; pad < 5; ++pad) group = group * 85u + 84u;
    put(group, k - 1);
  }
  out->resize(size_t(to - out->data()));
  return ok;
}

bool run_length(std::string_view in, std::string* out, size_t limit) {
  for (size_t i = 0; i < in.size();) {
    const uint8_t len = uint8_t(in[i++]);
    if (len == 128) break;
    if (len < 128) {
      const size_t take = std::min<size_t>(len + 1, in.size() - i);
      if (out->size() + take > limit) return false;
      out->append(in.substr(i, take));
      i += take;
    } else {
      if (i >= in.size()) break;
      if (out->size() + (257 - len) > limit) return false;
      out->append(size_t(257 - len), in[i++]);
    }
  }
  return true;
}

bool lzw(std::string_view in, bool early, std::string* out, size_t limit) {
  // A code above 257 stands for a string that is in the output already: what an earlier code gave and the byte after
  // it.  That byte can be the first this very code gives, so a string is copied from its front.
  struct Text {
    size_t at = 0, len = 0;
  };
  std::array<Text, 4096> table{};
  int codes = 258, width = 9;
  Text last;  // what the code before gave; none after a clear
  const auto* p = reinterpret_cast<const uint8_t*>(in.data());
  size_t at = out->size(), i = 0;
  uint64_t window = 0;
  int bits = 0;
  auto finish = [&](bool ok) {
    out->resize(at);
    return ok;
  };
  for (;;) {
    for (; bits < width && i < in.size(); bits += 8) window = (window << 8) | p[i++];
    if (bits < width) return finish(true);
    bits -= width;
    const int code = int((window >> bits) & ((1u << width) - 1));
    if (code == 257) return finish(true);
    if (code == 256) {
      codes = 258;
      width = 9;
      last = {};
      continue;
    }
    if (last.len && codes < 4096) table[size_t(codes++)] = {last.at, last.len + 1};
    if (code >= codes) return finish(at > 0);  // a code not given yet: what was read so far
    const size_t len = code < 256 ? 1 : table[size_t(code)].len;
    if (at + len > limit) return finish(false);
    if (at + len > out->size()) out->resize(std::min(limit, std::max(at + len, out->size() * 2 + in.size())));
    char* const to = out->data() + at;
    const char* const from = out->data() + table[size_t(code)].at;
    if (code < 256) *to = char(code);
    else for (size_t k = 0; k < len; ++k) to[k] = from[k];
    last = {at, len};
    at += len;
    const int next = codes + (early ? 1 : 0);
    width = next >= 2048 ? 12 : next >= 1024 ? 11 : next >= 512 ? 10 : 9;
  }
}

void unpredict(const Obj* parms, std::string* data) {
  if (!parms || !parms->dict()) return;
  const Obj* pred = parms->find("Predictor");
  const int predictor = pred ? int(whole(*pred, 1, 0, 100)) : 1;
  if (predictor < 2) return;
  const Obj* c = parms->find("Colors");
  const Obj* b = parms->find("BitsPerComponent");
  const Obj* w = parms->find("Columns");
  const int colors = c ? int(whole(*c, 1, 1, 32)) : 1;
  const int bpc = b ? int(whole(*b, 8, 1, 16)) : 8;
  const int columns = w ? int(whole(*w, 1, 1, 1 << 20)) : 1;
  const size_t row = (size_t(colors) * bpc * columns + 7) / 8;
  if (row + 1 > data->size()) return;  // not one whole row
  const size_t bpp = std::max<size_t>(1, size_t(colors) * bpc / 8);
  if (predictor == 2) {
    if (bpc != 8) return;
    for (size_t r = 0; r + row <= data->size(); r += row)
      for (size_t x = bpp; x < row; ++x)
        (*data)[r + x] = char(uint8_t((*data)[r + x]) + uint8_t((*data)[r + x - bpp]));
    return;
  }
  const size_t head = std::min(bpp, row);
  const size_t rows = data->size() / (1 + row);
  std::string out(rows * row, '\0');
  const std::vector<uint8_t> none(row);  // what is above the first row
  const auto* src = reinterpret_cast<const uint8_t*>(data->data());
  auto* dst = reinterpret_cast<uint8_t*>(out.data());
  const uint8_t* above = none.data();
  for (size_t r = 0; r < rows; ++r, above = dst, dst += row, src += row) {
    const uint8_t type = *src++;
    // Each byte and what `guess` makes of the one before it, the one above and the one above that; 0 left of the row.
    auto add = [=](auto guess) {
      for (size_t x = 0; x < head; ++x) dst[x] = uint8_t(src[x] + guess(0, above[x], 0));
      for (size_t x = head; x < row; ++x) dst[x] = uint8_t(src[x] + guess(dst[x - bpp], above[x], above[x - bpp]));
    };
    switch (type) {
      case 1: add([](int left, int, int) { return left; }); break;
      case 2: add([](int, int up, int) { return up; }); break;
      case 3: add([](int left, int up, int) { return (left + up) >> 1; }); break;
      case 4:
        add([](int left, int up, int corner) {
          const int pa = std::abs(up - corner), pb = std::abs(left - corner), pc = std::abs(left + up - 2 * corner);
          return pa <= pb && pa <= pc ? left : pb <= pc ? up : corner;
        });
        break;
      default: std::memcpy(dst, src, row);
    }
  }
  *data = std::move(out);
}

}  // namespace flyx::document::pdf
