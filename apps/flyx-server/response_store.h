// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The Responses API's stored input and output items, linked by previous_response_id.
#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/tokenizer/utf8.h"
#include "nlohmann/json.hpp"

namespace flyx::server {

class ResponseStore {
 public:
  using Json = nlohmann::ordered_json;
  struct Entry {
    Json response;         // the response returned to the client, including its output items
    Json input;            // this request's own input items, with ids
    std::string previous;  // the response it continued
    size_t bytes = 0;
  };
  using Stored = std::shared_ptr<const Entry>;

  explicit ResponseStore(size_t budget) : budget_(budget) {}

  void put(Entry e) {
    e.bytes = normalize_and_size(e.response) + normalize_and_size(e.input);
    if (e.bytes > budget_) return;  // this response cannot fit, even with all the older entries evicted
    // Allocate the list node and index it before changing which responses are kept.
    std::list<Stored> fresh;
    auto item = fresh.insert(fresh.end(), std::make_shared<const Entry>(std::move(e)));
    const auto& id = (*item)->response.at("id").get_ref<const std::string&>();
    std::lock_guard<std::mutex> lock(mu_);
    auto [index, inserted] = by_id_.try_emplace(id, item);
    if (!inserted) {
      bytes_ -= (*index->second)->bytes;
      oldest_.erase(index->second);
      index->second = item;
    }
    oldest_.splice(oldest_.end(), fresh);
    bytes_ += (*item)->bytes;
    while (bytes_ > budget_) {
      const Entry& oldest = *oldest_.front();
      bytes_ -= oldest.bytes;
      by_id_.erase(oldest.response.at("id").get_ref<const std::string&>());
      oldest_.pop_front();
    }
  }

  Stored get(const std::string& id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = by_id_.find(id);
    return it == by_id_.end() ? nullptr : *it->second;
  }

  bool erase(const std::string& id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = by_id_.find(id);
    if (it == by_id_.end()) return false;
    bytes_ -= (*it->second)->bytes;
    oldest_.erase(it->second);
    by_id_.erase(it);
    return true;
  }

  size_t size() {
    std::lock_guard<std::mutex> lock(mu_);
    return oldest_.size();
  }

  // The input and output items of the response and its ancestors, oldest first. A missing link is reported.
  bool conversation(const std::string& id, Json* items, std::string* missing) {
    std::vector<Stored> chain;
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (std::string r = id; !r.empty();) {
        if (chain.size() >= by_id_.size()) {
          *missing = r;
          return false;
        }
        auto it = by_id_.find(r);
        if (it == by_id_.end()) {
          *missing = r;
          return false;
        }
        chain.push_back(*it->second);
        r = chain.back()->previous;
      }
    }
    *items = Json::array();
    size_t total = 0;
    for (const auto& entry : chain) {
      total += entry->input.size();
      if (const auto out = entry->response.find("output"); out != entry->response.end() && out->is_array())
        total += out->size();
    }
    auto& dst = items->get_ref<Json::array_t&>();
    dst.reserve(total);
    for (auto c = chain.rbegin(); c != chain.rend(); ++c) {
      for (const auto& i : (*c)->input) dst.push_back(i);
      for (const auto& o : (*c)->response["output"]) dst.push_back(o);
    }
    return true;
  }

  // Fast recursive in-memory compact JSON byte-size estimator (zero string allocations on valid UTF-8).
  // Sets *valid_utf8 = false (when non-null) and returns 0 if any string value or object key has invalid UTF-8.
  static size_t estimate_json_bytes(const Json& j, bool* valid_utf8 = nullptr) {
    bool ok = true;
    const size_t bytes = estimate_json_bytes_impl(j, &ok);
    if (valid_utf8) *valid_utf8 = ok;
    return ok ? bytes : 0;
  }

 private:
  static size_t estimate_string_bytes(const std::string& s, bool* valid_utf8) noexcept {
    const auto* p = reinterpret_cast<const uint8_t*>(s.data());
    const size_t n = s.size();
    size_t extra = 2;  // opening and closing quotes
    size_t i = 0;
    while (i < n) {
      const uint8_t b = p[i];
      if (b < 0x80) {
        if (b >= 0x20) {
          if (b == '"' || b == '\\') ++extra;
        } else if (b == '\b' || b == '\f' || b == '\n' || b == '\r' || b == '\t') {
          ++extra;
        } else {
          extra += 5;  // 1 byte -> \u00xx (6 bytes)
        }
        ++i;
      } else {
        const size_t len = flyx::decode_utf8_char(p + i, n - i);
        if (!len) {
          *valid_utf8 = false;
          return 0;
        }
        i += len;
      }
    }
    return n + extra;
  }

  static size_t estimate_float_bytes(double d) noexcept {
    if (!std::isfinite(d)) return 4;  // serialized as null
    char buf[64];
    auto count_with_decimal = [](const char* start, size_t len) noexcept -> size_t {
      for (size_t k = 0; k < len; ++k)
        if (start[k] == '.' || start[k] == 'e' || start[k] == 'E') return len;
      return len + 2;  // nlohmann appends ".0" to integral-valued floats
    };
#if defined(_MSC_VER) || (defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L)
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), d);
    if (ec == std::errc{}) return count_with_decimal(buf, static_cast<size_t>(ptr - buf));
#endif
    const int n = std::snprintf(buf, sizeof(buf), "%.17g", d);
    if (n <= 0) return 24;
    const size_t len = static_cast<size_t>(n) < sizeof(buf) ? static_cast<size_t>(n) : sizeof(buf) - 1;
    return count_with_decimal(buf, len);
  }

  static size_t estimate_json_bytes_impl(const Json& j, bool* valid_utf8) {
    using V = Json::value_t;
    switch (j.type()) {
      case V::null:
        return 4;
      case V::boolean:
        return j.get<bool>() ? 4 : 5;
      case V::number_integer: {
        char buf[32];
        const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), j.get<int64_t>());
        return ec == std::errc{} ? static_cast<size_t>(ptr - buf) : 20;
      }
      case V::number_unsigned: {
        char buf[32];
        const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), j.get<uint64_t>());
        return ec == std::errc{} ? static_cast<size_t>(ptr - buf) : 20;
      }
      case V::number_float:
        return estimate_float_bytes(j.get<double>());
      case V::string:
        return estimate_string_bytes(j.get_ref<const std::string&>(), valid_utf8);
      case V::array: {
        size_t bytes = 2;  // []
        const size_t count = j.size();
        for (const auto& elem : j) {
          bytes += estimate_json_bytes_impl(elem, valid_utf8);
          if (!*valid_utf8) return 0;
        }
        if (count > 1) bytes += count - 1;  // commas
        return bytes;
      }
      case V::object: {
        size_t bytes = 2;  // {}
        const size_t count = j.size();
        for (auto it = j.begin(); it != j.end(); ++it) {
          bytes += estimate_string_bytes(it.key(), valid_utf8);
          if (!*valid_utf8) return 0;
          bytes += 1;  // ':'
          bytes += estimate_json_bytes_impl(it.value(), valid_utf8);
          if (!*valid_utf8) return 0;
        }
        if (count > 1) bytes += count - 1;  // commas
        return bytes;
      }
      case V::binary:
        return j.get_binary().size() * 4 + 32;
      case V::discarded:
        return 11;
    }
    return 0;
  }

  // A byte-level model can end on an incomplete UTF-8 sequence. A continuation must see the
  // same replacement characters as a client replaying the JSON response it received.
  static size_t normalize_and_size(Json& j) {
    bool valid_utf8 = true;
    const size_t bytes = estimate_json_bytes_impl(j, &valid_utf8);
    if (valid_utf8) return bytes;
    const std::string wire = j.dump(-1, ' ', false, Json::error_handler_t::replace);
    j = Json::parse(wire);
    return wire.size();
  }

  size_t budget_, bytes_ = 0;
  std::mutex mu_;
  std::list<Stored> oldest_;  // each id indexes its one place in eviction order
  std::unordered_map<std::string, std::list<Stored>::iterator> by_id_;
};

}  // namespace flyx::server
