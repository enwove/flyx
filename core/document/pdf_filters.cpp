// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/pdf_filters.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

namespace flyx::document::pdf {

void ascii_hex(std::string_view in, std::string* out) {
  const auto* p = reinterpret_cast<const uint8_t*>(in.data());
  const auto* end_ptr = static_cast<const uint8_t*>(std::memchr(p, '>', in.size()));
  const size_t end = end_ptr ? size_t(end_ptr - p) : in.size();
  decode_hex_bytes(p, end, out);
}

bool ascii85(std::string_view in, std::string* out) {
  const auto* p = reinterpret_cast<const uint8_t*>(in.data());
  const auto* end_ptr = static_cast<const uint8_t*>(std::memchr(p, '~', in.size()));
  const size_t n = end_ptr ? size_t(end_ptr - p) : in.size();
  if (n >= 32) out->reserve(out->size() + std::min<size_t>((n / 5) * 4 + 4, 65536));
  constexpr size_t kBuf = 1024;
  char buf[kBuf];
  size_t bn = 0;
  auto flush = [&]() {
    if (bn) {
      out->append(buf, bn);
      bn = 0;
    }
  };
  auto put4 = [&](uint32_t v) {
    if (bn + 4 > kBuf) flush();
    buf[bn] = char(v >> 24);
    buf[bn + 1] = char((v >> 16) & 0xff);
    buf[bn + 2] = char((v >> 8) & 0xff);
    buf[bn + 3] = char(v & 0xff);
    bn += 4;
  };
  uint32_t group = 0;
  int k = 0;
  size_t i = 0;
  while (i < n) {
    if (k == 0) {
      while (i + 5 <= n) {
        const uint32_t c0 = uint32_t(p[i]) - '!';
        const uint32_t c1 = uint32_t(p[i + 1]) - '!';
        const uint32_t c2 = uint32_t(p[i + 2]) - '!';
        const uint32_t c3 = uint32_t(p[i + 3]) - '!';
        const uint32_t c4 = uint32_t(p[i + 4]) - '!';
        if (c0 >= 85u || c1 >= 85u || c2 >= 85u || c3 >= 85u || c4 >= 85u) break;
        put4((((c0 * 85u + c1) * 85u + c2) * 85u + c3) * 85u + c4);
        i += 5;
      }
      if (i >= n) break;
    }
    const uint8_t c = p[i++];
    if (ws(c)) continue;
    if (c == 'z' && k == 0) {
      put4(0);
      continue;
    }
    if (c < '!' || c > 'u') {
      flush();
      return false;
    }
    group = group * 85u + uint32_t(c - '!');
    if (++k == 5) {
      put4(group);
      group = 0;
      k = 0;
    }
  }
  if (k > 1) {
    for (int pad = k; pad < 5; ++pad) group = group * 85u + 84u;
    if (bn + 4 > kBuf) flush();
    for (int b = 0; b < k - 1; ++b) buf[bn++] = char((group >> (24 - 8 * b)) & 0xff);
  }
  flush();
  return true;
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
  int16_t prefix[4096];
  uint8_t suffix[4096];
  char rev[4098];
  for (int c = 0; c < 258; ++c) {
    prefix[c] = -1;
    suffix[c] = uint8_t(c);
  }
  int tbl_size = 258;
  const auto* p = reinterpret_cast<const uint8_t*>(in.data());
  const size_t n = in.size();
  const size_t cap_left = limit - std::min(out->size(), limit);
  out->reserve(out->size() + std::min<size_t>(n * 2, std::min<size_t>(cap_left, 65536)));
  char obuf[1024];
  size_t obn = 0;
  size_t total = out->size();
  auto flush = [&]() {
    if (obn) {
      out->append(obuf, obn);
      obn = 0;
    }
  };
  uint64_t buf = 0;
  int bits = 0, width = 9, last = -1;
  size_t i = 0;
  for (;;) {
    if (bits < width) {
      if (i + 4 <= n && bits <= 32) {
        const uint32_t w = (uint32_t(p[i]) << 24) | (uint32_t(p[i + 1]) << 16) | (uint32_t(p[i + 2]) << 8) | p[i + 3];
        buf = (buf << 32) | w;
        bits += 32;
        i += 4;
      } else {
        while (bits < width && i < n) {
          buf = (buf << 8) | p[i++];
          bits += 8;
        }
      }
      if (bits < width) break;
    }
    const int code = int((buf >> (bits - width)) & ((uint64_t(1) << width) - 1));
    bits -= width;
    if (code == 256) {
      tbl_size = 258;
      width = 9;
      last = -1;
      continue;
    }
    if (code == 257) break;
    if (code < 256) {
      if (total + 1 > limit) {
        flush();
        return false;
      }
      if (obn == sizeof(obuf)) flush();
      obuf[obn++] = char(code);
      ++total;
      if (last >= 0 && tbl_size < 4096) {
        prefix[tbl_size] = int16_t(last);
        suffix[tbl_size] = uint8_t(code);
        ++tbl_size;
      }
    } else {
      const bool kw = (code == tbl_size && last >= 0);
      if (code > tbl_size || (code == tbl_size && last < 0)) {
        flush();
        return total > 0;
      }
      char* end_r = rev + 4097;
      char* cur = end_r;
      int c = kw ? last : code;
      while (c >= 0 && cur > rev) {
        *--cur = char(suffix[c]);
        c = prefix[c];
      }
      const uint8_t first_ch = uint8_t(*cur);
      if (kw) *end_r++ = char(first_ch);
      const size_t elen = size_t(end_r - cur);
      if (last >= 0 && tbl_size < 4096) {
        prefix[tbl_size] = int16_t(last);
        suffix[tbl_size] = first_ch;
        ++tbl_size;
      }
      if (total + elen > limit) {
        flush();
        return false;
      }
      total += elen;
      if (elen <= sizeof(obuf) - obn) {
        std::memcpy(obuf + obn, cur, elen);
        obn += elen;
      } else {
        flush();
        if (elen <= sizeof(obuf)) {
          std::memcpy(obuf, cur, elen);
          obn = elen;
        } else {
          out->append(cur, elen);
        }
      }
    }
    last = code;
    const int next = tbl_size + (early ? 1 : 0);
    width = next >= 2048 ? 12 : next >= 1024 ? 11 : next >= 512 ? 10 : 9;
  }
  flush();
  return true;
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
  const size_t nrows = data->size() / (1 + row);
  std::string out(nrows * row, '\0');
  const auto* raw_bytes = reinterpret_cast<const uint8_t*>(data->data());
  auto* out_bytes = reinterpret_cast<uint8_t*>(out.data());
  for (size_t r = 0; r < nrows; ++r) {
    const uint8_t type = raw_bytes[r * (1 + row)];
    const uint8_t* src = raw_bytes + r * (1 + row) + 1;
    uint8_t* dst = out_bytes + r * row;
    if (r == 0) {
      // Prior row is all zeros: Up(2) is identity, Paeth(4) always selects left (pa=0 <= pb,pc).
      switch (type) {
        case 1:
        case 4:
          std::memcpy(dst, src, head);
          for (size_t x = head; x < row; ++x) dst[x] = uint8_t(src[x] + dst[x - bpp]);
          break;
        case 3:
          std::memcpy(dst, src, head);
          for (size_t x = head; x < row; ++x) dst[x] = uint8_t(src[x] + (dst[x - bpp] >> 1));
          break;
        default:
          std::memcpy(dst, src, row);
          break;
      }
      continue;
    }
    const uint8_t* up_row = dst - row;
    switch (type) {
      case 1:
        std::memcpy(dst, src, head);
        for (size_t x = head; x < row; ++x) dst[x] = uint8_t(src[x] + dst[x - bpp]);
        break;
      case 2:
        for (size_t x = 0; x < row; ++x) dst[x] = uint8_t(src[x] + up_row[x]);
        break;
      case 3:
        for (size_t x = 0; x < head; ++x) dst[x] = uint8_t(src[x] + (up_row[x] >> 1));
        for (size_t x = head; x < row; ++x) dst[x] = uint8_t(src[x] + ((int(dst[x - bpp]) + int(up_row[x])) >> 1));
        break;
      case 4:
        for (size_t x = 0; x < head; ++x) dst[x] = uint8_t(src[x] + up_row[x]);
        for (size_t x = head; x < row; ++x) {
          const int left = dst[x - bpp], up = up_row[x], corner = up_row[x - bpp];
          const int pa = std::abs(up - corner), pb = std::abs(left - corner), pc = std::abs(left + up - 2 * corner);
          dst[x] = uint8_t(src[x] + (pa <= pb && pa <= pc ? left : pb <= pc ? up : corner));
        }
        break;
      default:
        std::memcpy(dst, src, row);
        break;
    }
  }
  *data = std::move(out);
}

}  // namespace flyx::document::pdf
