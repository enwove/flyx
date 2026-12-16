// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/inflate.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>

namespace flyx::document {
namespace {

constexpr int kMaxBits = 15;   // the longest DEFLATE code
constexpr int kFastBits = 10;  // codes this short are read with one table lookup
constexpr uint32_t kFastMask = (1u << kFastBits) - 1;

constexpr std::array<uint8_t, 256> kRev8 = [] {
  std::array<uint8_t, 256> t{};
  for (int i = 0; i < 256; ++i) {
    uint8_t r = 0;
    for (int b = 0; b < 8; ++b) r = uint8_t((r << 1) | ((i >> b) & 1));
    t[size_t(i)] = r;
  }
  return t;
}();

// A canonical Huffman code (RFC 1951 3.2.2), read either way: a table for the short codes, the counts per length
// for the rest (one bit at a time).
struct Huffman {
  uint16_t fast[1 << kFastBits];  // by the next kFastBits input bits: (length << 9) | symbol; 0: a longer code
  uint16_t count[kMaxBits + 1];   // codes of each length
  uint16_t symbol[320];           // symbols ordered by code

  // From the code length of each symbol (0: unused).  False where the lengths over-subscribe the code; an incomplete
  // code is kept (reading one of its missing codes is then an error).
  bool build(const uint8_t* lengths, int n) {
    std::memset(count, 0, sizeof count);
    for (int i = 0; i < n; ++i) ++count[lengths[i]];
    count[0] = 0;
    int left = 1;
    for (int len = 1; len <= kMaxBits; ++len) {
      left = left * 2 - count[len];
      if (left < 0) return false;
    }
    uint16_t offset[kMaxBits + 2] = {};
    for (int len = 1; len <= kMaxBits; ++len) offset[len + 1] = uint16_t(offset[len] + count[len]);
    for (int i = 0; i < n; ++i)
      if (lengths[i]) symbol[offset[lengths[i]]++] = uint16_t(i);
    std::memset(fast, 0, sizeof fast);
    uint16_t next[kMaxBits + 2] = {};
    int code = 0;
    for (int len = 1; len <= kMaxBits; ++len) {
      code = (code + count[len - 1]) << 1;
      next[len] = uint16_t(code);
    }
    for (int i = 0; i < n; ++i) {
      const int len = lengths[i];
      if (!len) continue;
      const int c = next[len]++;
      if (len > kFastBits) continue;
      const uint32_t r16 = (uint32_t(kRev8[c & 0xff]) << 8) | kRev8[(c >> 8) & 0xff];
      const int reversed = int(r16 >> (16 - len));
      const uint16_t entry = uint16_t((len << 9) | i);
      const int step = 1 << len;
      for (int j = reversed; j < (1 << kFastBits); j += step) fast[j] = entry;
    }
    return true;
  }
};

// The input, least significant bit first, as DEFLATE packs it.
struct Bits {
  const uint8_t* in;
  size_t n, pos = 0;
  uint64_t buf = 0;
  int count = 0;
  bool ended = false;  // a read asked for bits past the end of the input

  void fill() {
    if constexpr (std::endian::native == std::endian::little) {
      if (count <= 56 && pos + 8 <= n) {
        uint64_t w = 0;
        std::memcpy(&w, in + pos, sizeof w);
        const int bytes = (64 - count) >> 3;
        const uint64_t mask = bytes == 8 ? ~uint64_t(0) : ((uint64_t(1) << (bytes * 8)) - 1);
        buf |= (w & mask) << count;
        pos += size_t(bytes);
        count += bytes * 8;
        return;
      }
    }
    while (count <= 56 && pos < n) {
      buf |= uint64_t(in[pos++]) << count;
      count += 8;
    }
  }
  bool get(int k, uint32_t* v) {
    if (count < k) fill();
    if (count < k) return ended = true, false;
    *v = uint32_t(buf & ((uint64_t(1) << k) - 1));
    buf >>= k;
    count -= k;
    return true;
  }
  // The next symbol of `h`; -1 where the input ended, -2 for a code `h` does not have.
  int decode(const Huffman& h) {
    if (count < kFastBits) fill();
    if (const uint16_t e = h.fast[buf & kFastMask]) {
      const int len = e >> 9;
      if (len <= count) {
        buf >>= len;
        count -= len;
        return e & 511;
      }
    }
    return decode_slow(h);
  }
  int decode_slow(const Huffman& h) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= kMaxBits; ++len) {
      if (count < 1) fill();
      if (count < 1) return ended = true, -1;
      code |= int(buf & 1);
      buf >>= 1;
      --count;
      const int c = h.count[len];
      if (code - c < first) return h.symbol[index + (code - first)];
      index += c;
      first = (first + c) << 1;
      code <<= 1;
    }
    return -2;
  }
  // To the next byte boundary, the bytes read ahead given back (a stored block is read bytewise).
  void align() {
    const int partial = count & 7;
    buf >>= partial;
    count -= partial;
    pos -= size_t(count / 8);
    buf = 0;
    count = 0;
  }
};

constexpr uint16_t kLengthBase[29] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27,
    31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr uint8_t kLengthExtra[29] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
    2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr uint16_t kDistBase[30] = {
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129,
    193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr uint8_t kDistExtra[30] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
    6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

struct Fixed {
  Huffman literal, distance;
  Fixed() {
    uint8_t len[288];
    std::fill(len, len + 144, uint8_t(8));
    std::fill(len + 144, len + 256, uint8_t(9));
    std::fill(len + 256, len + 280, uint8_t(7));
    std::fill(len + 280, len + 288, uint8_t(8));
    literal.build(len, 288);
    std::fill(len, len + 30, uint8_t(5));
    distance.build(len, 30);
  }
};

}  // namespace

Inflated inflate(const uint8_t* in, size_t n, bool zlib, size_t limit, std::vector<uint8_t>* out, uint64_t* work) {
  if (zlib) {
    if (n < 2) return Inflated::kTruncated;
    const unsigned cmf = in[0], flg = in[1];
    if ((cmf & 15) != 8 || (cmf >> 4) > 7 || (cmf * 256 + flg) % 31 != 0 || (flg & 32)) return Inflated::kCorrupt;
    in += 2;
    n -= 2;
  }
  static const Fixed fixed;
  const size_t base = out->size();
  out->reserve(base + std::min(limit, std::max<size_t>(n * 4, 1 << 16)));
  auto room = [&](size_t k) { return out->size() - base <= limit && k <= limit - (out->size() - base); };
  Bits bits{in, n};
  Huffman literal_code, distance_code;
  auto stopped = [&] { return bits.ended ? Inflated::kTruncated : Inflated::kCorrupt; };
  for (;;) {
    uint32_t last = 0, type = 0;
    if (!bits.get(1, &last) || !bits.get(2, &type)) return Inflated::kTruncated;
    if (work) {
      const uint64_t cost = type == 2 ? kDynamicBlockSteps : 1;
      if (*work < cost) return Inflated::kWork;
      *work -= cost;
    }
    if (type == 0) {
      bits.align();
      if (n - bits.pos < 4) return Inflated::kTruncated;
      const uint32_t len = in[bits.pos] | uint32_t(in[bits.pos + 1]) << 8;
      const uint32_t nlen = in[bits.pos + 2] | uint32_t(in[bits.pos + 3]) << 8;
      if ((len ^ 0xffffu) != nlen) return Inflated::kCorrupt;
      bits.pos += 4;
      const size_t have = std::min<size_t>(len, n - bits.pos);
      const size_t take = room(have) ? have : limit - (out->size() - base);
      out->insert(out->end(), in + bits.pos, in + bits.pos + take);
      bits.pos += take;
      if (take < have) return Inflated::kLimit;
      if (have < len) return Inflated::kTruncated;
    } else if (type == 1 || type == 2) {
      const Huffman* lit = &fixed.literal;
      const Huffman* dist = &fixed.distance;
      if (type == 2) {
        uint32_t hlit = 0, hdist = 0, hclen = 0;
        if (!bits.get(5, &hlit) || !bits.get(5, &hdist) || !bits.get(4, &hclen)) return Inflated::kTruncated;
        hlit += 257;
        hdist += 1;
        hclen += 4;
        if (hlit > 286 || hdist > 30) return Inflated::kCorrupt;
        static constexpr uint8_t kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
        uint8_t lengths[320] = {};
        for (uint32_t i = 0; i < hclen; ++i) {
          uint32_t v = 0;
          if (!bits.get(3, &v)) return Inflated::kTruncated;
          lengths[kOrder[i]] = uint8_t(v);
        }
        Huffman lengths_code;
        if (!lengths_code.build(lengths, 19)) return Inflated::kCorrupt;
        std::memset(lengths, 0, sizeof lengths);
        for (uint32_t i = 0; i < hlit + hdist;) {
          const int sym = bits.decode(lengths_code);
          if (sym < 0) return stopped();
          if (sym < 16) {
            lengths[i++] = uint8_t(sym);
            continue;
          }
          uint32_t repeat = 0, extra = 0;
          uint8_t value = 0;
          if (sym == 16) {
            if (i == 0) return Inflated::kCorrupt;
            value = lengths[i - 1];
            if (!bits.get(2, &extra)) return Inflated::kTruncated;
            repeat = 3 + extra;
          } else if (sym == 17) {
            if (!bits.get(3, &extra)) return Inflated::kTruncated;
            repeat = 3 + extra;
          } else {
            if (!bits.get(7, &extra)) return Inflated::kTruncated;
            repeat = 11 + extra;
          }
          if (i + repeat > hlit + hdist) return Inflated::kCorrupt;
          while (repeat--) lengths[i++] = value;
        }
        if (!lengths[256]) return Inflated::kCorrupt;  // no end-of-block code
        if (!literal_code.build(lengths, int(hlit)) || !distance_code.build(lengths + hlit, int(hdist)))
          return Inflated::kCorrupt;
        lit = &literal_code;
        dist = &distance_code;
      }
      // Fast path: keep bitbuffer and direct output pointer in registers while >= 8 input bytes and >= 274 output
      // bytes of headroom remain (max match 258 + 16-byte wild-copy slack). Zero-overhead literal & SIMD-friendly LZ77
      // copies, with L2-sized chunks so std::vector::resize zero-fill never streams cold memory or overshoots output.
      bool block_done = false;
      if constexpr (std::endian::native == std::endian::little) {
        constexpr size_t kFastSlack = 258 + 16;
        constexpr size_t kFastChunk = 65536;
        while (!block_done && bits.pos + 8 <= n && (out->size() - base) + kFastSlack <= limit) {
          const size_t written0 = out->size() - base;
          const size_t rem_limit = limit - written0;
          if (out->capacity() - out->size() < kFastSlack) {
            const size_t want_total = std::min(limit, std::max<size_t>(written0 * 2, written0 + kFastChunk));
            out->reserve(base + want_total);
          }
          const size_t cap_left = out->capacity() - out->size();
          const size_t grow = std::min({cap_left, rem_limit, kFastChunk});
          if (grow < kFastSlack) break;
          out->resize(base + written0 + grow);
          uint8_t* const out_base = out->data() + base;
          uint8_t* op = out_base + written0;
          uint8_t* const op_fast_end = out_base + written0 + grow - kFastSlack;
          const uint8_t* ip = in + bits.pos;
          const uint8_t* const ip_fast_end = in + n - 8;
          uint64_t b = bits.buf;
          int c = bits.count;
          const uint16_t* const lit_fast = lit->fast;
          const uint16_t* const dist_fast = dist->fast;

          auto sync_bits = [&]() {
            bits.buf = c < 64 ? (b & ((uint64_t(1) << c) - 1)) : b;
            bits.count = c;
            bits.pos = size_t(ip - in);
          };
          auto sync_out = [&]() {
            sync_bits();
            out->resize(size_t(op - out->data()));
          };
          // Branchless refill (c < 40 => 0 <= c <= 39, advances (63 - c) >> 3 bytes in 3..7, new c = c | 56 in 56..63).
          // Upper bits >= c may hold stale bytes from w and are cleared on the next refill or sync_bits().
          auto refill = [&]() {
            if (c < 40) {
              uint64_t w;
              std::memcpy(&w, ip, 8);
              b = (b & ((uint64_t(1) << c) - 1)) | (w << c);
              ip += size_t((63 - c) >> 3);
              c |= 56;
            }
          };

          while (ip <= ip_fast_end && op <= op_fast_end) {
            refill();
            uint16_t e = lit_fast[b & kFastMask];
            int sym;
            if (e != 0) {
              const int lbits = e >> 9;
              sym = e & 511;
              b >>= lbits;
              c -= lbits;
              if (sym < 256) {
                *op++ = uint8_t(sym);
                // Decode a second fast literal immediately without refilling (c >= 56 - 10 = 46 >= kFastBits).
                const uint16_t e2 = lit_fast[b & kFastMask];
                if (e2 != 0) {
                  const int sym2 = e2 & 511;
                  if (sym2 < 256) {
                    const int lbits2 = e2 >> 9;
                    b >>= lbits2;
                    c -= lbits2;
                    *op++ = uint8_t(sym2);
                  }
                }
                continue;
              }
            } else {
              sync_bits();
              sym = bits.decode_slow(*lit);
              b = bits.buf;
              c = bits.count;
              ip = in + bits.pos;
              if (sym < 0) {
                out->resize(size_t(op - out->data()));
                return stopped();
              }
              if (sym < 256) {
                *op++ = uint8_t(sym);
                continue;
              }
              if (ip <= ip_fast_end) refill();
              if (c < 33) {  // near EOF after slow code: let scalar tail finish cleanly
                if (sym == 256) {
                  block_done = true;
                  break;
                }
                sync_out();
                sym -= 257;
                if (sym >= 29) return Inflated::kCorrupt;
                uint32_t extra = 0;
                if (!bits.get(kLengthExtra[sym], &extra)) return Inflated::kTruncated;
                const size_t len = kLengthBase[sym] + extra;
                const int dsym = bits.decode(*dist);
                if (dsym < 0) return stopped();
                if (dsym >= 30) return Inflated::kCorrupt;
                if (!bits.get(kDistExtra[dsym], &extra)) return Inflated::kTruncated;
                const size_t distance = kDistBase[dsym] + extra;
                if (distance > out->size() - base) return Inflated::kCorrupt;
                const size_t take = room(len) ? len : limit - (out->size() - base);
                const size_t pos = out->size();
                out->resize(pos + take);
                uint8_t* dst = out->data() + pos;
                const uint8_t* src = dst - distance;
                if (distance >= take) std::memcpy(dst, src, take);
                else if (distance == 1) std::memset(dst, src[0], take);
                else for (size_t k = 0; k < take; ++k) dst[k] = src[k];
                if (take < len) return Inflated::kLimit;
                goto next_fast_chunk;
              }
            }
            if (sym == 256) {
              block_done = true;
              break;
            }
            sym -= 257;
            if (sym >= 29) {
              sync_out();
              return Inflated::kCorrupt;
            }
            const int lextra = kLengthExtra[sym];
            const size_t len = kLengthBase[sym] + size_t(b & ((uint64_t(1) << lextra) - 1));
            b >>= lextra;
            c -= lextra;
            const uint16_t de = dist_fast[b & kFastMask];
            int dsym;
            if (de != 0) {
              const int dbits = de >> 9;
              dsym = de & 511;
              b >>= dbits;
              c -= dbits;
            } else {
              sync_bits();
              dsym = bits.decode_slow(*dist);
              b = bits.buf;
              c = bits.count;
              ip = in + bits.pos;
              if (dsym < 0) {
                out->resize(size_t(op - out->data()));
                return stopped();
              }
              if (c < 13 && ip <= ip_fast_end) refill();
            }
            if (dsym >= 30) {
              sync_out();
              return Inflated::kCorrupt;
            }
            const int dextra = kDistExtra[dsym];
            uint32_t dist_ex = 0;
            if (c < dextra) {
              sync_bits();
              if (!bits.get(dextra, &dist_ex)) {
                out->resize(size_t(op - out->data()));
                return Inflated::kTruncated;
              }
              b = bits.buf;
              c = bits.count;
              ip = in + bits.pos;
            } else {
              dist_ex = uint32_t(b & ((uint64_t(1) << dextra) - 1));
              b >>= dextra;
              c -= dextra;
            }
            const size_t distance = kDistBase[dsym] + size_t(dist_ex);
            if (distance > size_t(op - out_base)) {
              sync_out();
              return Inflated::kCorrupt;
            }
            const uint8_t* src = op - distance;
            if (distance >= 16) {
              if (distance >= len && len > 32) {
                std::memcpy(op, src, len);
                op += len;
              } else {
                uint8_t* d = op;
                uint8_t* const d_end = op + len;
                do {
                  std::memcpy(d, src, 16);
                  d += 16;
                  src += 16;
                } while (d < d_end);
                op = d_end;
              }
            } else if (distance == 1) {
              std::memset(op, src[0], len);
              op += len;
            } else if (distance >= 8) {
              uint8_t* d = op;
              uint8_t* const d_end = op + len;
              do {
                std::memcpy(d, src, 8);
                d += 8;
                src += 8;
              } while (d < d_end);
              op = d_end;
            } else {
              // distance in 2..7: double pattern until step >= 8 (a multiple of distance), then 8-byte wild-copy.
              uint8_t* d = op;
              uint8_t* const d_end = op + len;
              size_t step = distance;
              std::memcpy(d, src, step);
              d += step;
              while (d < d_end && step < 8) {
                std::memcpy(d, op, step);
                d += step;
                step *= 2;
              }
              while (d < d_end) {
                std::memcpy(d, d - step, 8);
                d += 8;
              }
              op = d_end;
            }
          }
          sync_out();
        next_fast_chunk:;
        }
      }
      while (!block_done) {
        int sym = bits.decode(*lit);
        if (sym < 0) return stopped();
        if (sym < 256) {
          if (!room(1)) return Inflated::kLimit;
          out->push_back(uint8_t(sym));
          continue;
        }
        if (sym == 256) break;
        sym -= 257;
        if (sym >= 29) return Inflated::kCorrupt;
        uint32_t extra = 0;
        if (!bits.get(kLengthExtra[sym], &extra)) return Inflated::kTruncated;
        const size_t len = kLengthBase[sym] + extra;
        const int dsym = bits.decode(*dist);
        if (dsym < 0) return stopped();
        if (dsym >= 30) return Inflated::kCorrupt;
        if (!bits.get(kDistExtra[dsym], &extra)) return Inflated::kTruncated;
        const size_t distance = kDistBase[dsym] + extra;
        if (distance > out->size() - base) return Inflated::kCorrupt;
        const size_t take = room(len) ? len : limit - (out->size() - base);
        const size_t pos = out->size();
        out->resize(pos + take);
        uint8_t* dst = out->data() + pos;
        const uint8_t* src = dst - distance;
        if (distance >= take) {
          std::memcpy(dst, src, take);
        } else if (distance == 1) {
          std::memset(dst, src[0], take);
        } else {
          for (size_t k = 0; k < take; ++k) dst[k] = src[k];
        }
        if (take < len) return Inflated::kLimit;
      }
    } else {
      return Inflated::kCorrupt;
    }
    if (last) return Inflated::kOk;
  }
}

uint32_t crc32(const uint8_t* p, size_t n) {
  static const std::array<std::array<uint32_t, 256>, 8> table = [] {
    std::array<std::array<uint32_t, 256>, 8> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
      t[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; ++i) {
      for (size_t s = 1; s < 8; ++s) t[s][i] = (t[s - 1][i] >> 8) ^ t[0][t[s - 1][i] & 0xff];
    }
    return t;
  }();
  uint32_t c = 0xffffffffu;
  size_t i = 0;
  if constexpr (std::endian::native == std::endian::little) {
    for (; i + 8 <= n; i += 8) {
      uint32_t lo = 0, hi = 0;
      std::memcpy(&lo, p + i, 4);
      std::memcpy(&hi, p + i + 4, 4);
      c ^= lo;
      c = table[7][c & 0xff] ^ table[6][(c >> 8) & 0xff] ^ table[5][(c >> 16) & 0xff] ^ table[4][c >> 24] ^
          table[3][hi & 0xff] ^ table[2][(hi >> 8) & 0xff] ^ table[1][(hi >> 16) & 0xff] ^ table[0][hi >> 24];
    }
    for (; i + 4 <= n; i += 4) {
      uint32_t w = 0;
      std::memcpy(&w, p + i, 4);
      c ^= w;
      c = table[3][c & 0xff] ^ table[2][(c >> 8) & 0xff] ^ table[1][(c >> 16) & 0xff] ^ table[0][c >> 24];
    }
  }
  for (; i < n; ++i) c = table[0][(c ^ p[i]) & 0xff] ^ (c >> 8);
  return c ^ 0xffffffffu;
}

}  // namespace flyx::document
