// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/document/inflate.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <type_traits>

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

constexpr int kEndOfBlock = 256;
constexpr int kFirstLength = 257;  // the literal code's symbols from here on are lengths of matches
constexpr int kLengths = 29, kDistances = 30;
constexpr uint16_t kLengthBase[kLengths] = {
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27,
    31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr uint8_t kLengthExtra[kLengths] = {
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
    2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr uint16_t kDistBase[kDistances] = {
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129,
    193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr uint8_t kDistExtra[kDistances] = {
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

constexpr uint64_t low_bits(uint64_t v, int k) { return k < 64 ? v & ((uint64_t(1) << k) - 1) : v; }

// The bytes written after those `out` came with, into room that is made ahead of them in chunks (so that the zeros a
// vector fills new room with stay in the cache until they are written over).
class Output {
 public:
  Output(std::vector<uint8_t>* out, size_t limit) : out_(*out), base_(out->size()), limit_(limit) {}
  ~Output() { out_.resize(base_ + size_); }

  size_t left() const { return limit_ - size_; }  // of the limit
  uint8_t* begin() { return out_.data() + base_; }
  uint8_t* end() { return begin() + size_; }
  uint8_t* room_end() { return out_.data() + out_.size(); }
  // Room for `n` <= left() more bytes.
  void make_room(size_t n) {
    if (out_.size() - base_ - size_ >= n) return;
    const size_t want = size_ + std::min(left(), std::max(n, kChunk));
    if (base_ + want > out_.capacity()) out_.reserve(base_ + std::max(want, std::min(limit_, 2 * size_)));
    out_.resize(base_ + want);
  }
  void wrote_to(const uint8_t* end) { size_ = size_t(end - begin()); }
  // Appends as many of p's `n` bytes as the limit leaves; whether that was all.
  bool append(const uint8_t* p, size_t n) {
    const size_t take = std::min(n, left());
    make_room(take);
    if (take) std::memcpy(end(), p, take);
    size_ += take;
    return take == n;
  }
  // The same for n bytes from `distance` back, which may be among those it appends.
  bool repeat(size_t distance, size_t n) {
    const size_t take = std::min(n, left());
    make_room(take);
    uint8_t* const to = end();
    const uint8_t* const from = to - distance;
    for (size_t k = 0; k < take; ++k) to[k] = from[k];
    size_ += take;
    return take == n;
  }
  size_t size() const { return size_; }

 private:
  static constexpr size_t kChunk = 65536;
  std::vector<uint8_t>& out_;
  const size_t base_, limit_;
  size_t size_ = 0;
};

// Copies the `len` bytes `distance` back to `to`, in steps that may write up to kCopySlack bytes past them.
constexpr size_t kCopySlack = 16;
inline uint8_t* copy_match(uint8_t* to, size_t distance, size_t len) {
  const uint8_t* from = to - distance;
  uint8_t* const end = to + len;
  const auto copy_by = [&](auto step) {
    do {
      std::memcpy(to, from, step);
      to += step;
      from += step;
    } while (to < end);
  };
  if (distance == 1) {
    std::memset(to, from[0], len);
  } else if (distance >= len && len > 32) {
    std::memcpy(to, from, len);
  } else if (distance >= 16) {
    copy_by(std::integral_constant<size_t, 16>{});
  } else {
    // A short pattern is doubled until 8 bytes of it can be copied at a time, from a whole number of patterns back.
    size_t period = distance;
    for (; period < 8 && to < end; period *= 2) {
      std::memcpy(to, from, period);
      to += period;
    }
    from = to - period;
    if (to < end) copy_by(std::integral_constant<size_t, 8>{});
  }
  return end;
}

class Inflater {
 public:
  Inflater(const uint8_t* in, size_t n, size_t limit, std::vector<uint8_t>* out, uint64_t* work)
      : bits_{in, n}, out_(out, limit), work_(work) {}

  Inflated run() {
    for (;;) {
      uint32_t last = 0, type = 0;
      if (!bits_.get(1, &last) || !bits_.get(2, &type)) return Inflated::kTruncated;
      if (!spend(type == 2 ? kDynamicBlockSteps : 1)) return Inflated::kWork;
      const Inflated block = type == 0   ? stored_block()
                             : type == 1 ? fixed_block()
                             : type == 2 ? dynamic_block()
                                         : Inflated::kCorrupt;
      if (block != Inflated::kOk || last) return block;
    }
  }

 private:
  // The output a turn of the fast loop may write: two literals, or the longest match.
  static constexpr size_t kFastRoom = 258 + kCopySlack;

  bool spend(uint64_t steps) {
    if (!work_) return true;
    if (*work_ < steps) return false;
    *work_ -= steps;
    return true;
  }
  Inflated stopped() const { return bits_.ended ? Inflated::kTruncated : Inflated::kCorrupt; }

  Inflated stored_block() {
    bits_.align();
    const uint8_t* const p = bits_.in + bits_.pos;
    const size_t left = bits_.n - bits_.pos;
    if (left < 4) return Inflated::kTruncated;
    const uint32_t len = p[0] | uint32_t(p[1]) << 8;
    const uint32_t check = p[2] | uint32_t(p[3]) << 8;
    if ((len ^ 0xffffu) != check) return Inflated::kCorrupt;
    const size_t have = std::min<size_t>(len, left - 4);
    bits_.pos += 4 + have;
    if (!out_.append(p + 4, have)) return Inflated::kLimit;
    return have < len ? Inflated::kTruncated : Inflated::kOk;
  }

  Inflated fixed_block() {
    static const Fixed fixed;
    return coded_block(fixed.literal, fixed.distance);
  }

  Inflated dynamic_block() {
    uint32_t literals = 0, distances = 0;
    uint8_t lengths[320] = {};
    if (const Inflated read = code_lengths(lengths, &literals, &distances); read != Inflated::kOk) return read;
    if (!lengths[kEndOfBlock]) return Inflated::kCorrupt;
    if (!literal_.build(lengths, int(literals)) || !distance_.build(lengths + literals, int(distances)))
      return Inflated::kCorrupt;
    return coded_block(literal_, distance_);
  }

  // The lengths of a dynamic block's two codes, themselves coded.
  Inflated code_lengths(uint8_t* lengths, uint32_t* literals, uint32_t* distances) {
    uint32_t given = 0;
    if (!bits_.get(5, literals) || !bits_.get(5, distances) || !bits_.get(4, &given)) return Inflated::kTruncated;
    *literals += 257;
    *distances += 1;
    given += 4;
    if (*literals > 286 || *distances > kDistances) return Inflated::kCorrupt;
    static constexpr uint8_t kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    uint8_t own[19] = {};
    for (uint32_t i = 0; i < given; ++i) {
      uint32_t v = 0;
      if (!bits_.get(3, &v)) return Inflated::kTruncated;
      own[kOrder[i]] = uint8_t(v);
    }
    Huffman code;
    if (!code.build(own, 19)) return Inflated::kCorrupt;
    const uint32_t n = *literals + *distances;
    for (uint32_t i = 0; i < n;) {
      const int sym = bits_.decode(code);
      if (sym < 0) return stopped();
      if (sym < 16) {
        lengths[i++] = uint8_t(sym);
        continue;
      }
      // 16: the length before, 3 to 6 times; 17 and 18: 0, 3 to 10 and 11 to 138 times.
      if (sym == 16 && i == 0) return Inflated::kCorrupt;
      const uint8_t value = sym == 16 ? lengths[i - 1] : 0;
      uint32_t repeat = 0;
      if (!bits_.get(sym == 16 ? 2 : sym == 17 ? 3 : 7, &repeat)) return Inflated::kTruncated;
      repeat += sym == 18 ? 11 : 3;
      if (i + repeat > n) return Inflated::kCorrupt;
      while (repeat--) lengths[i++] = value;
    }
    return Inflated::kOk;
  }

  Inflated coded_block(const Huffman& literal, const Huffman& distance) {
    for (;;) {
      fast_symbols(literal, distance);
      const int sym = bits_.decode(literal);
      if (sym < 0) return stopped();
      if (sym == kEndOfBlock) return Inflated::kOk;
      if (sym > kEndOfBlock) {
        if (const Inflated done = match(sym - kFirstLength, distance); done != Inflated::kOk) return done;
      } else if (const uint8_t byte = uint8_t(sym); !out_.append(&byte, 1)) {
        return Inflated::kLimit;
      }
    }
  }

  Inflated match(int length, const Huffman& code) {
    if (length >= kLengths) return Inflated::kCorrupt;
    uint32_t more = 0, further = 0;
    if (!bits_.get(kLengthExtra[length], &more)) return Inflated::kTruncated;
    const int sym = bits_.decode(code);
    if (sym < 0) return stopped();
    if (sym >= kDistances) return Inflated::kCorrupt;
    if (!bits_.get(kDistExtra[sym], &further)) return Inflated::kTruncated;
    const size_t distance = kDistBase[sym] + further;
    if (distance > out_.size()) return Inflated::kCorrupt;
    return out_.repeat(distance, kLengthBase[length] + more) ? Inflated::kOk : Inflated::kLimit;
  }

  // Decodes as long as the codes are short ones and neither end is near, and stops before a symbol that needs more
  // care: a long code, the block's end, an error.  The input's bits and the output's end stay in registers.
  void fast_symbols(const Huffman& literal, const Huffman& distance) {
    if constexpr (std::endian::native != std::endian::little) return;
    if (bits_.n < 8 || out_.left() < kFastRoom) return;
    out_.make_room(kFastRoom);
    uint8_t* const begin = out_.begin();
    uint8_t* to = out_.end();
    const uint8_t* const last_to = out_.room_end() - kFastRoom;
    const uint8_t* from = bits_.in + bits_.pos;
    const uint8_t* const last_from = bits_.in + bits_.n - 8;
    uint64_t buf = bits_.buf;  // above `count` bits it may hold stale ones, which a refill clears
    int count = bits_.count;
    while (from <= last_from && to <= last_to) {
      if (count < 40) {  // to 56 bits or more: a match takes 38 at most, two literals 20
        uint64_t word;
        std::memcpy(&word, from, 8);
        buf = low_bits(buf, count) | word << count;
        from += (63 - count) >> 3;
        count |= 56;
      }
      const uint16_t e = literal.fast[buf & kFastMask];
      const int sym = e & 511;
      if (e != 0 && sym < 256) {
        *to++ = uint8_t(sym);
        buf >>= e >> 9;
        count -= e >> 9;
        const uint16_t second = literal.fast[buf & kFastMask];
        if (second != 0 && (second & 511) < 256) {
          *to++ = uint8_t(second & 511);
          buf >>= second >> 9;
          count -= second >> 9;
        }
        continue;
      }
      const int length = sym - kFirstLength;
      if (e == 0 || length < 0 || length >= kLengths) break;
      uint64_t rest = buf >> (e >> 9);
      const size_t len = kLengthBase[length] + low_bits(rest, kLengthExtra[length]);
      rest >>= kLengthExtra[length];
      const uint16_t d = distance.fast[rest & kFastMask];
      const int dsym = d & 511;
      if (d == 0 || dsym >= kDistances) break;
      rest >>= d >> 9;
      const size_t back = kDistBase[dsym] + low_bits(rest, kDistExtra[dsym]);
      if (back > size_t(to - begin)) break;
      to = copy_match(to, back, len);
      buf = rest >> kDistExtra[dsym];
      count -= (e >> 9) + kLengthExtra[length] + (d >> 9) + kDistExtra[dsym];
    }
    bits_.buf = low_bits(buf, count);
    bits_.count = count;
    bits_.pos = size_t(from - bits_.in);
    out_.wrote_to(to);
  }

  Bits bits_;
  Output out_;
  uint64_t* const work_;
  Huffman literal_, distance_;  // a dynamic block's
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
  out->reserve(out->size() + std::min(limit, std::max<size_t>(n * 4, 1 << 16)));
  return Inflater(in, n, limit, out, work).run();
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
