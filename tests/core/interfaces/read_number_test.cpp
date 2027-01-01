// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// core/interfaces/read_number.h: a number is all of its text or none of it.
#include <cstdint>
#include <string>

#include "core/interfaces/read_number.h"
#include "tests/common/check.h"

using flyx::test::check;
using flyx::interfaces::read_number;

namespace {

template <class T>
void reads(const char* text, T want) {
  T v{};
  check(read_number(text, &v) && v == want, std::string("\"") + text + "\" is read");
}

template <class T>
void refuses(const char* text) {
  T v = T(77);
  check(!read_number(text, &v) && v == T(77), std::string("\"") + text + "\" is refused, the value left as it was");
}

}  // namespace

int main() {
  reads<int>("0", 0);
  reads<int>("007", 7);
  reads<int>("-2147483648", INT32_MIN);
  reads<uint64_t>("18446744073709551615", UINT64_MAX);
  reads<double>("-2.5e3", -2500.0);
  for (const char* text : {"", " ", " 1", "1 ", "+1", "1x", "0x10", "1.5", "--1", "2147483648"}) refuses<int>(text);
  refuses<uint64_t>("-1");
  refuses<uint64_t>("18446744073709551616");
  for (const char* text : {"", ".", "1e", "1e999", "+1.0", "1.0 "}) refuses<double>(text);
  return flyx::test::finish("read_number_test");
}
