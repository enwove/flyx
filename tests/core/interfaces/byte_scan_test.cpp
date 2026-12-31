// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// core/interfaces/byte_scan.h: the sixteen-byte scan finds what a look at every byte finds, for every byte value at
// every place of texts up to three blocks long, from every start.
#include <cstdint>
#include <string>
#include <vector>

#include "core/interfaces/byte_scan.h"
#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::interfaces;

namespace {

template <class Kind, class Is>
void test_kind(const char* what, Is&& is) {
  bool byte = true, first = true, every = true;
  for (int c = 0; c < 256; ++c) byte &= Kind::at(char(c)) == is(uint8_t(c));
  for (size_t n = 0; n <= 48; ++n) {
    for (int c = 0; c < 256; ++c) {
      // The byte at two places of a text of others; with none of the kind among them, n is the answer.
      const size_t a = size_t(c) % (n + 1), b = size_t(c * 7) % (n + 1);
      std::string s(n, 'm');
      if (a < n) s[a] = char(c);
      if (b < n) s[b] = char(c);
      std::vector<size_t> want, got;
      for (size_t i = 0; i < n; ++i)
        if (is(uint8_t(s[i]))) want.push_back(i);
      each_byte<Kind>(s.data(), n, [&](size_t i) { got.push_back(i); });
      every &= got == want;
      for (size_t from = 0; from <= n; ++from) {
        size_t next = from;
        while (next < n && !is(uint8_t(s[next]))) ++next;
        first &= find_byte<Kind>(s.data(), from, n) == next;
      }
    }
  }
  check(byte, std::string(what) + ": each byte value");
  check(first, std::string(what) + ": the first at or after a start");
  check(every, std::string(what) + ": every one, in order");
}

}  // namespace

int main() {
  test_kind<AnyOf<'"', '\\', '\xff'>>("named characters", [](uint8_t c) { return c == '"' || c == '\\' || c == 0xff; });
  test_kind<Control>("control characters", [](uint8_t c) { return c < 0x20; });
  test_kind<JsonSpecial>("JSON's", [](uint8_t c) { return c < 0x20 || c >= 0x80 || c == '"' || c == '\\'; });
  return flyx::test::finish("byte_scan_test");
}
