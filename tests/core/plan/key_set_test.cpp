// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// plan::KeySet and plan::KeyMap (core/plan/key_set.h) against the standard containers over random operations: what each
// holds, copies that stay as they were when the original changes, equality and the order-free hash.
#include "core/plan/key_set.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "tests/common/check.h"

using flyx::plan::KeyMap;
using flyx::plan::KeySet;
using flyx::test::check;

namespace {

bool same(const KeySet& a, const std::unordered_set<uint64_t>& b) {
  if (a.size() != b.size() || a.empty() != b.empty()) return false;
  size_t seen = 0;
  for (uint64_t k : a) seen += b.count(k);
  if (seen != b.size()) return false;
  for (uint64_t k : b)
    if (!a.contains(k) || a.count(k) != 1 || a.find(k) == a.end() || *a.find(k) != k) return false;
  return true;
}

// Inserts and erases drawn from few keys (so both hit and miss), keys that differ only in their high bits (as object
// keys do), and a copy taken now and then that must keep what it held.
void random_operations() {
  std::mt19937_64 rng(7);
  for (int shift : {0, 32, 56}) {
    KeySet s;
    std::unordered_set<uint64_t> want;
    KeySet copy;
    std::unordered_set<uint64_t> copy_want;
    bool ok = true;
    for (int i = 0; i < 20000 && ok; ++i) {
      const uint64_t k = (rng() % 200) << shift;
      if (rng() % 5 < 3) {
        const auto got = s.insert(k);
        ok = got.second == want.insert(k).second && *got.first == k;
      } else {
        ok = s.erase(k) == want.erase(k);
      }
      if (i % 1000 == 0) {
        copy = s;
        copy_want = want;
        ok = ok && copy == s;
      }
      if (i % 97 == 0) ok = ok && same(s, want) && same(copy, copy_want);
    }
    check(ok && same(s, want) && same(copy, copy_want),
          "a set holds what std::unordered_set holds, keys shifted by " + std::to_string(shift));
  }
}

void equality_and_hash() {
  KeySet a, b;
  for (uint64_t k = 0; k < 1000; ++k) a.insert(k * 3);
  for (uint64_t k = 1000; k-- > 0;) b.insert(k * 3);
  check(a == b && a.hash() == b.hash(), "sets of the same keys are equal whatever the order they were added in");
  b.erase(300);
  check(!(a == b) && a.hash() != b.hash(), "a set without one of the keys differs");
  b.insert(301);
  check(a.size() == b.size() && !(a == b) && a.hash() != b.hash(), "a set with another key in its place differs");
  b.erase(301);
  b.insert(300);
  check(a == b && a.hash() == b.hash(), "the key put back makes them equal again");
  KeySet none;
  a.clear();
  check(a == none && a.empty() && a.hash() == none.hash() && none.begin() == none.end() && !none.contains(0) &&
            none.find(0) == none.end() && none.erase(0) == 0,
        "a cleared set equals an empty one, which holds no key");
  check(KeySet{4, 5, 4}.size() == 2, "a key listed twice is held once");
}

void maps() {
  std::mt19937_64 rng(11);
  KeyMap<int> m;
  std::unordered_map<uint64_t, int> want;
  for (int i = 0; i < 5000; ++i) {
    const uint64_t k = rng() % 500;
    if (rng() % 4 == 0) {
      m.erase(k);
      want.erase(k);
    } else {
      m[k] = i;
      want[k] = i;
    }
  }
  bool ok = m.size() == want.size();
  for (const auto& [k, v] : m) ok = ok && want.count(k) && want.at(k) == v && m.at(k) == v && m.find(k)->second == v;
  check(ok, "a map holds what std::unordered_map holds");

  std::vector<uint64_t> asked;  // the keys in the map's order, some skipped, with keys it lacks between them
  for (const auto& [k, v] : m) {
    if (rng() % 3 != 0) asked.push_back(k);
    if (rng() % 5 == 0) asked.push_back(k + 1000);
  }
  for (const bool in_order : {true, false}) {
    if (!in_order) std::shuffle(asked.begin(), asked.end(), rng);
    auto next = m.begin();
    ok = std::all_of(asked.begin(), asked.end(), [&](uint64_t k) { return m.find_next(k, &next) == m.find(k); });
    check(ok, std::string("find_next finds what find does, asked ") + (in_order ? "in order" : "out of order"));
  }

  const KeyMap<int> before = m;
  KeyMap<int> other;
  for (const auto& [k, v] : want) other[k] = v;
  check(m == before && m == other, "a copy, and a map filled in another order, are equal");
  const uint64_t k = m.begin()->first;
  m[k] += 1;
  check(!(m == before) && before.at(k) + 1 == m.at(k), "a changed value makes them differ, and the copy keeps its own");
  bool threw = false;
  try {
    (void)m.at(1u << 20);
  } catch (const std::out_of_range&) {
    threw = true;
  }
  check(threw, "at() refuses a key the map lacks");
}

}  // namespace

int main() {
  random_operations();
  equality_and_hash();
  maps();
  return flyx::test::finish("key_set_test");
}
