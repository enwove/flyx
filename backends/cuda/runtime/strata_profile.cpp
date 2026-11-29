// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// FLYX_KV_AUTO's measured switch: the rule, the probe's schedule and the record (strata_profile.h).  Host only.
#include "backends/cuda/runtime/strata_profile.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <thread>

namespace flyx::cuda::strata_profile {

namespace fs = std::filesystem;

bool parse_mode(std::string_view text, Mode* out) {
  if (text == "auto") return *out = Mode::automatic, true;
  if (text == "off") return *out = Mode::off, true;
  if (text == "nocache") return *out = Mode::nocache, true;
  return false;
}

const char* mode_name(Mode m) {
  return m == Mode::off ? "off" : m == Mode::nocache ? "nocache" : "auto";
}

namespace {

// A round at one depth and width, priced at both ends of what its DMA may overlap.
struct Round {
  double exact_lo = 0, exact_hi = 0;    // exact attention: its stagings fully overlapped, serial
  double strata_lo = 0, strata_hi = 0;  // through the copy: the hosted copies' DMA fully overlapped, serial
};

// Of a round's `rows` rows at `depth` positions: the rest of the round (the round timed at round_at less its attention
// there) plus this depth's attention, and the bytes its stagings and hosted copies cross the bus with.
bool price(const Evidence& e, const Placement& p, const Width& w, const Point& at_short, const Point& at, Round* out) {
  const double rest = w.round_ms - at_short.exact_ms;
  if (!(w.round_ms > 0) || !(rest >= 0)) return false;  // no calibration, or attention timed above its round
  const double reach = double(at.depth) + at.rows;      // the positions the round's rows read
  const double staged = std::max(0.0, reach - std::max(0, p.device_positions));
  const int hosted = std::clamp(p.hosted_copies, 0, std::max(0, e.visits));
  double stage_ms = 0, copy_ms = 0;
  if (staged > 0 && e.exact_bytes > 0) {
    if (!(e.stage_gbps > 0)) return false;
    stage_ms = staged * e.exact_bytes / (e.stage_gbps * 1e6);
  }
  if (hosted > 0 && e.copy_bytes > 0) {
    if (!(e.copy_gbps > 0)) return false;
    copy_ms = reach * e.copy_bytes * hosted / (e.copy_gbps * 1e6);
  }
  const double exact = rest + at.exact_ms, strata = rest + at.strata_ms;
  if (!(exact > 0) || !(strata > 0)) return false;
  *out = {std::max(exact, stage_ms), exact + stage_ms, std::max(strata, copy_ms), strata + copy_ms};
  return true;
}

const Point* find(const Evidence& e, int depth, int rows) {
  for (const Point& q : e.points)
    if (q.depth == depth && q.rows == rows) return &q;
  return nullptr;
}

std::string ms(double v) {
  char b[32];
  std::snprintf(b, sizeof(b), "%.2f", v);
  return b;
}

}  // namespace

Decision decide(const Evidence& e, const Placement& p, int fallback) {
  Decision d;
  const int ctx = std::max(0, p.ctx);
  if (e.ctx != ctx || e.widths.empty() || e.round_at <= 0 || e.visits <= 0) {
    d.why = "no evidence for this placement";
    return d;
  }
  const size_t primary = e.widths.size() > 1 ? 1 : 0;
  std::vector<int> depths;
  for (const Point& q : e.points)
    if (q.depth >= kExactFloor && q.depth + q.rows <= ctx) depths.push_back(q.depth);
  std::sort(depths.begin(), depths.end());
  depths.erase(std::unique(depths.begin(), depths.end()), depths.end());
  // Each depth: the copy wins, exact holds, or neither (the measurements do not tell).
  enum class Says { copy, exact, unsure };
  std::vector<Says> says;
  std::string detail;
  for (const int depth : depths) {
    double worst_primary = 0, best_primary = 0, worst_any = std::numeric_limits<double>::infinity();
    bool priced = true;
    for (size_t i = 0; i < e.widths.size() && priced; ++i) {
      const Width& w = e.widths[i];
      const Point* s = find(e, e.round_at, w.rows);
      const Point* q = find(e, depth, w.rows);
      Round r;
      if (!s || !q || !price(e, p, w, *s, *q, &r)) {
        priced = false;
        break;
      }
      const double spread = 1 + std::max({0.0, q->spread, s->spread});
      const double worst = r.exact_lo / r.strata_hi / spread, best = r.exact_hi / r.strata_lo * spread;
      worst_any = std::min(worst_any, worst);
      if (i == primary) worst_primary = worst, best_primary = best;
    }
    if (!priced) {
      d.why = "a width unmeasured at " + std::to_string(depth);
      return d;
    }
    const bool copy = worst_primary > kPreferExact && worst_any >= 1 / kPreferExact;
    says.push_back(copy ? Says::copy : best_primary <= kPreferExact ? Says::exact : Says::unsure);
    detail += (detail.empty() ? "" : ", ") + std::to_string(depth / 1024) + "K " + ms(worst_primary) + "-" +
              ms(best_primary) + (copy ? " copy" : says.back() == Says::exact ? " exact" : " unsure");
  }
  if (depths.empty()) {
    d.why = "no depth measured";
    return d;
  }
  const int floor = std::min(ctx, kExactFloor);
  // The bracket: the deepest depth exact holds at with every shallower one holding too, and the first the copy wins at.
  int held = floor, wins = -1;
  bool holding = true;
  for (size_t i = 0; i < depths.size(); ++i) {
    if (says[i] == Says::copy) {
      wins = depths[i];
      break;
    }
    holding = holding && says[i] == Says::exact;
    if (holding) held = std::max(held, depths[i]);
  }
  int at = std::max(fallback, floor);
  if (wins >= 0) {
    at = std::clamp(at, std::min(held, wins), wins);
    d.why = "the copy measured faster from " + std::to_string(wins);
  } else if (holding && e.complete) {
    at = std::max(at, held);
    d.why = "exact measured as fast to " + std::to_string(held);
  } else {
    d.why = "the measurements do not decide";
    return d;
  }
  d.strata_from = std::max(floor, std::min(at, ctx));
  d.why += " (" + detail + ")";
  return d;
}

std::vector<int> schedule(const Placement& p, int fallback, int rows, int round_at) {
  const int ctx = std::max(0, p.ctx), deepest = ctx - std::max(1, rows);
  if (round_at <= 0 || fallback <= kExactFloor || ctx <= kExactFloor || deepest < 8192) return {};
  std::vector<int> deep;
  for (long long l = 8192; l < deepest; l *= 2) deep.push_back(int(l));
  if (const int last = deepest / 1024 * 1024; last >= 8192 && (deep.empty() || last > deep.back()))
    deep.push_back(last);
  // Nearest the fallback first, then nearest the device part: where a measurement can move the switch.
  const auto gap = [](int a, int b) { return std::abs(std::log2(double(std::max(a, 1))) - std::log2(double(std::max(b, 1)))); };
  const int dev = std::clamp(p.device_positions, 1, ctx);
  std::stable_sort(deep.begin(), deep.end(), [&](int a, int b) {
    const double ga = gap(a, fallback), gb = gap(b, fallback);
    if (ga != gb) return ga < gb;
    return gap(a, dev) < gap(b, dev);
  });
  if (deep.size() > size_t(kMaxDepths)) deep.resize(size_t(kMaxDepths));
  std::vector<int> out{round_at};
  out.insert(out.end(), deep.begin(), deep.end());
  return out;
}

Key& Key::add(std::string name, std::string value) {
  for (char& c : value)
    if (c == ';' || c == '\n' || c == '\r' || c == '=') c = '_';  // the separators stay separators
  fields.emplace_back(std::move(name), std::move(value));
  return *this;
}

Key& Key::add(std::string name, long long value) { return add(std::move(name), std::to_string(value)); }

std::string Key::text() const {
  std::string t = "version=" + std::to_string(kVersion) + ";";
  for (const auto& [n, v] : fields) t += n + "=" + v + ";";
  return t;
}

uint64_t Key::hash() const {
  uint64_t h = 1469598103934665603ull;  // FNV-1a
  for (const char c : text()) h = (h ^ uint8_t(c)) * 1099511628211ull;
  return h;
}

std::string record_path(const std::string& dir, const Key& key) {
  char name[32];
  std::snprintf(name, sizeof(name), "%016llx.strata", static_cast<unsigned long long>(key.hash()));
  return (fs::path(dir) / name).string();
}

namespace {

std::string num(double v) {
  char b[64];
  const auto r = std::to_chars(b, b + sizeof(b), v);
  return std::string(b, r.ptr);
}

bool read_num(std::string_view t, double* out) {
  const auto r = std::from_chars(t.data(), t.data() + t.size(), *out);
  return r.ec == std::errc{} && r.ptr == t.data() + t.size() && std::isfinite(*out);
}

bool read_int(std::string_view t, int* out) {
  const auto r = std::from_chars(t.data(), t.data() + t.size(), *out);
  return r.ec == std::errc{} && r.ptr == t.data() + t.size();
}

std::vector<std::string_view> words(std::string_view line) {
  std::vector<std::string_view> w;
  size_t i = 0;
  while (i < line.size()) {
    while (i < line.size() && line[i] == ' ') ++i;
    const size_t j = line.find(' ', i);
    const size_t end = j == std::string_view::npos ? line.size() : j;
    if (end > i) w.push_back(line.substr(i, end - i));
    i = end;
  }
  return w;
}

constexpr std::string_view kMagic = "flyx-strata-profile";

}  // namespace

std::string serialize(const Key& key, const Evidence& e) {
  std::string t;
  t += std::string(kMagic) + " " + std::to_string(kVersion) + "\n";
  t += "key " + key.text() + "\n";
  t += "placement " + std::to_string(e.ctx) + " " + std::to_string(e.device_positions) + " " +
       std::to_string(e.hosted_copies) + " " + std::to_string(e.visits) + "\n";
  t += "bytes " + num(e.exact_bytes) + " " + num(e.copy_bytes) + "\n";
  t += "gbps " + num(e.stage_gbps) + " " + num(e.copy_gbps) + "\n";
  t += "round_at " + std::to_string(e.round_at) + "\n";
  for (const Width& w : e.widths) t += "width " + std::to_string(w.rows) + " " + num(w.round_ms) + "\n";
  for (const Point& q : e.points)
    t += "point " + std::to_string(q.depth) + " " + std::to_string(q.rows) + " " + num(q.exact_ms) + " " +
         num(q.strata_ms) + " " + num(q.spread) + "\n";
  t += "complete " + std::to_string(e.complete ? 1 : 0) + "\n";
  t += "wall " + num(e.wall_ms) + "\n";
  t += "end\n";
  return t;
}

bool parse(std::string_view text, const Key& key, Evidence* out) {
  Evidence e;
  std::vector<std::string_view> lines;
  for (size_t i = 0; i < text.size();) {
    const size_t j = text.find('\n', i);
    if (j == std::string_view::npos) return false;  // a record ends with a whole "end" line
    lines.push_back(text.substr(i, j - i));
    i = j + 1;
  }
  if (lines.size() < 9 || lines.back() != "end") return false;
  if (lines[0] != std::string(kMagic) + " " + std::to_string(kVersion)) return false;
  if (lines[1] != "key " + key.text()) return false;
  bool placement = false, bytes = false, gbps = false, round_at = false, complete = false, wall = false;
  for (size_t i = 2; i + 1 < lines.size(); ++i) {
    const auto w = words(lines[i]);
    if (w.empty()) return false;
    const std::string_view tag = w[0];
    if (tag == "placement" && w.size() == 5 && !placement) {
      placement = read_int(w[1], &e.ctx) && read_int(w[2], &e.device_positions) &&
                  read_int(w[3], &e.hosted_copies) && read_int(w[4], &e.visits);
      if (!placement || e.ctx <= 0 || e.device_positions < 0 || e.hosted_copies < 0 || e.visits <= 0) return false;
    } else if (tag == "bytes" && w.size() == 3 && !bytes) {
      bytes = read_num(w[1], &e.exact_bytes) && read_num(w[2], &e.copy_bytes);
      if (!bytes || e.exact_bytes < 0 || e.copy_bytes < 0) return false;
    } else if (tag == "gbps" && w.size() == 3 && !gbps) {
      gbps = read_num(w[1], &e.stage_gbps) && read_num(w[2], &e.copy_gbps);
      if (!gbps || e.stage_gbps < 0 || e.copy_gbps < 0) return false;
    } else if (tag == "round_at" && w.size() == 2 && !round_at) {
      round_at = read_int(w[1], &e.round_at);
      if (!round_at || e.round_at <= 0) return false;
    } else if (tag == "width" && w.size() == 3) {
      Width x;
      if (!read_int(w[1], &x.rows) || !read_num(w[2], &x.round_ms) || x.rows <= 0 || x.round_ms < 0) return false;
      e.widths.push_back(x);
    } else if (tag == "point" && w.size() == 6) {
      Point q;
      if (!read_int(w[1], &q.depth) || !read_int(w[2], &q.rows) || !read_num(w[3], &q.exact_ms) ||
          !read_num(w[4], &q.strata_ms) || !read_num(w[5], &q.spread) || q.depth <= 0 || q.rows <= 0 ||
          q.exact_ms < 0 || q.strata_ms < 0 || q.spread < 0)
        return false;
      e.points.push_back(q);
    } else if (tag == "complete" && w.size() == 2 && !complete) {
      int c = 0;
      complete = read_int(w[1], &c) && (c == 0 || c == 1);
      if (!complete) return false;
      e.complete = c == 1;
    } else if (tag == "wall" && w.size() == 2 && !wall) {
      wall = read_num(w[1], &e.wall_ms) && e.wall_ms >= 0;
      if (!wall) return false;
    } else {
      return false;
    }
  }
  if (!placement || !bytes || !gbps || !round_at || !complete || !wall || e.widths.empty() || e.points.empty())
    return false;
  *out = std::move(e);
  return true;
}

bool load(const std::string& dir, const Key& key, Evidence* out) {
  if (dir.empty()) return false;
  std::ifstream f(fs::path(record_path(dir, key)), std::ios::binary);
  if (!f) return false;
  constexpr std::streamsize kMaxBytes = 1 << 16;  // a record is a few hundred bytes: a larger file is not one
  std::string text(size_t(kMaxBytes) + 1, '\0');
  f.read(text.data(), kMaxBytes + 1);
  const std::streamsize got = f.gcount();
  if (got <= 0 || got > kMaxBytes) return false;
  text.resize(size_t(got));
  return parse(text, key, out);
}

bool store(const std::string& dir, const Key& key, const Evidence& e) {
  if (dir.empty()) return false;
  std::error_code ec;
  fs::create_directories(fs::path(dir), ec);
  const fs::path to(record_path(dir, key));
  // A name no other writer takes: this thread's, the time and a count (two loads of one machine may store at once).
  static std::atomic<unsigned> count{0};
  const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
  fs::path tmp = to;
  tmp += ".tmp." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + "." +
         std::to_string(now) + "." + std::to_string(count++);
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f << serialize(key, e);
    f.close();
    if (!f) {
      fs::remove(tmp, ec);
      return false;
    }
  }
  fs::rename(tmp, to, ec);
  if (ec) {
    fs::remove(tmp, ec);
    return false;
  }
  return true;
}

}  // namespace flyx::cuda::strata_profile
