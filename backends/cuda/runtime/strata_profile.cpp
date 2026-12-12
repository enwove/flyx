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
#include <initializer_list>
#include <limits>
#include <set>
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
// there, moved by `rest_shift` ms) plus this depth's attention, and the bytes its stagings and hosted copies cross the
// bus with.
bool price(const Evidence& e, const Width& w, const Point& at_short, const Point& at, double rest_shift, Round* out) {
  const double timed_rest = w.round_ms - at_short.exact_ms;
  if (!(w.round_ms > 0) || !(timed_rest >= 0)) return false;  // no calibration, or attention timed above its round
  const double rest = std::max(0.0, timed_rest + rest_shift);
  const double reach = double(at.depth) + at.rows;      // the positions the round's rows read
  const double staged = std::max(0.0, reach - std::max(0, e.staged_from));
  double stage_ms = 0, copy_ms = 0;
  if (staged > 0 && e.exact_bytes > 0) {
    if (!(e.stage_gbps > 0)) return false;
    stage_ms = staged * e.exact_bytes / (e.stage_gbps * 1e6);
  }
  if (e.hosted_bytes > 0) {
    if (!(e.copy_gbps > 0)) return false;
    copy_ms = reach * e.hosted_bytes / (e.copy_gbps * 1e6);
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

int reach(const Evidence& e) {
  long long r = 0;
  for (const Point& q : e.points) r = std::max(r, (long long)q.depth + q.rows);
  return int(std::min<long long>(r, INT32_MAX));
}

int reach(const std::vector<int>& depths, int rows) {
  long long r = 0;
  for (const int d : depths) r = std::max(r, (long long)d + std::max(1, rows));
  return int(std::min<long long>(r, INT32_MAX));
}

int keyed_device(int device_positions, int reach) { return std::clamp(device_positions, 0, std::max(0, reach)); }

Decision decide(const Evidence& e, const Placement& p, int fallback) {
  Decision d;
  const int ctx = std::max(0, p.ctx), measured = reach(e);
  if (e.ctx != ctx || e.hosted_copies != std::max(0, p.hosted_copies) ||
      keyed_device(e.device_positions, measured) != keyed_device(p.device_positions, measured)) {
    d.why = "evidence of another placement";
    return d;
  }
  if (e.widths.empty() || e.round_at <= 0 || e.visits <= 0 || !e.complete) {
    d.why = "no complete evidence";
    return d;
  }
  for (const Width& w : e.widths)
    if (!(w.round_ms > 0)) {
      d.why = "a round of " + std::to_string(w.rows) + " rows not timed at load";
      return d;
    }
  // Every width past plain decoding's is primary; plain decoding alone is its own.
  const size_t first_primary = e.widths.size() > 1 ? 1 : 0;
  const int upper = std::min(fallback, ctx);  // the switch never moves later
  const int floor = std::min(ctx, kExactFloor);
  std::vector<int> depths;
  for (const Point& q : e.points)
    if (q.depth >= kExactFloor && q.depth < upper && int64_t(q.depth) + q.rows <= ctx) depths.push_back(q.depth);
  std::sort(depths.begin(), depths.end());
  depths.erase(std::unique(depths.begin(), depths.end()), depths.end());
  if (depths.empty()) {
    d.why = "no depth measured before the switch";
    return d;
  }
  // Each depth: the copy wins (and is safe), or is only safe (no width more than 10% slower), or neither.
  std::vector<bool> wins, safe;
  std::string detail;
  for (const int depth : depths) {
    double primary = std::numeric_limits<double>::infinity(), any = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < e.widths.size(); ++i) {
      const Width& w = e.widths[i];
      const Point* s = find(e, e.round_at, w.rows);
      const Point* q = find(e, depth, w.rows);
      // round_at's spread is time: its attention there (a few launches of tens of microseconds, a GPU waking from
      // idle) prices the rest of every round, so it moves that rest by as many milliseconds at every depth, either
      // way, never the ratio of two deep rounds by its own ratio.  The depth's own spread stays a ratio against the
      // copy: a deep timing that is itself noisy keeps the rule conservative.
      const double jitter = s ? std::max(0.0, s->spread) * std::max(s->exact_ms, s->strata_ms) : 0;
      Round more, less;
      if (!s || !q || !price(e, w, *s, *q, jitter, &more) || !price(e, w, *s, *q, -jitter, &less)) {
        d.why = "a width unmeasured or unpriced at " + std::to_string(depth);
        return d;
      }
      const double worst = std::min(more.exact_lo / more.strata_hi, less.exact_lo / less.strata_hi) /
                           (1 + std::max(0.0, q->spread));
      any = std::min(any, worst);
      if (i >= first_primary) primary = std::min(primary, worst);
    }
    safe.push_back(any >= 1 / kPreferExact);
    wins.push_back(safe.back() && primary > kPreferExact);
    detail += (detail.empty() ? "" : ", ") + std::to_string(depth / 1024) + "K " + ms(primary) + "/" + ms(any) +
              (wins.back() ? " copy" : safe.back() ? " safe" : " slower");
  }
  // The shallowest win from which every depth measured before the fallback is safe: rows from it on read the copy.
  for (size_t i = 0; i < depths.size(); ++i) {
    if (!wins[i]) continue;
    if (!std::all_of(safe.begin() + std::ptrdiff_t(i), safe.end(), [](bool b) { return b; })) continue;
    d.strata_from = std::clamp(depths[i], floor, upper);
    d.why = "the copy measured faster from " + std::to_string(depths[i]) + ", no round slower to " +
            std::to_string(upper) + " (" + detail + ")";
    return d;
  }
  d.why = "the copy measured no faster before " + std::to_string(upper) + " (" + detail + ")";
  return d;
}

std::vector<int> schedule(const Placement& p, int fallback, int rows, int round_at) {
  const int ctx = std::max(0, p.ctx), upper = std::min(fallback, ctx);
  const int deepest = upper - std::max(1, rows);
  if (round_at <= 0 || fallback <= kExactFloor || ctx <= kExactFloor || deepest < 8192) return {};
  // The deepest powers of two a round's rows fit before the fallback, the deepest first: nearest the switch a
  // measurement can move, and each a depth no small move of the fallback takes away.
  int top = 8192;
  while (top <= deepest / 2) top *= 2;
  std::vector<int> out{round_at};
  for (int l = top; l >= 8192 && int(out.size()) <= kMaxDepths; l /= 2) out.push_back(l);
  return out;
}

bool valid(const Evidence& e, const std::vector<int>& rows, const std::vector<int>& depths, std::string* why) {
  auto no = [&](const std::string& w) {
    if (why) *why = w;
    return false;
  };
  if (e.ctx <= 0 || e.device_positions < 0 || e.hosted_copies < 0 || e.staged_from < 0 || e.visits <= 0)
    return no("a placement out of range");
  for (const double v : {e.exact_bytes, e.hosted_bytes, e.stage_gbps, e.copy_gbps, e.wall_ms})
    if (!std::isfinite(v) || v < 0) return no("a value not finite or negative");
  if (e.round_at <= 0 || depths.empty() || depths.front() != e.round_at) return no("another schedule");
  if (e.widths.size() != rows.size()) return no("another set of widths");
  for (size_t i = 0; i < rows.size(); ++i)
    if (e.widths[i].rows != rows[i] || !std::isfinite(e.widths[i].round_ms) || e.widths[i].round_ms < 0)
      return no("another set of widths");
  if (std::set<int>(rows.begin(), rows.end()).size() != rows.size() || std::set<int>(depths.begin(), depths.end()).size() != depths.size())
    return no("a width or depth twice");
  if (e.points.size() != rows.size() * depths.size()) return no("points of another schedule");
  std::set<std::pair<int, int>> seen;
  for (const Point& q : e.points) {
    if (std::find(depths.begin(), depths.end(), q.depth) == depths.end() ||
        std::find(rows.begin(), rows.end(), q.rows) == rows.end() || !seen.insert({q.depth, q.rows}).second)
      return no("a point of another schedule, or twice");
    if (q.depth <= 0 || q.rows <= 0 || int64_t(q.depth) + q.rows > int64_t(e.ctx)) return no("a point past the context");
    // A timing is a device's: never zero (the probe refuses an empty event), nor negative or infinite.
    if (!std::isfinite(q.exact_ms) || !(q.exact_ms > 0) || !std::isfinite(q.strata_ms) || !(q.strata_ms > 0))
      return no("a time not measured");
    if (!std::isfinite(q.spread) || q.spread < 0) return no("a value not finite or negative");
  }
  return true;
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

void add_options(Key* key, const Options& o) {
  auto list = [](std::initializer_list<long long> v) {
    std::string t;
    for (const long long x : v) t += std::to_string(x) + ",";
    return t;
  };
  key->add("strata", list({o.strata_denom, o.strata_least, o.strata_recent, o.strata_most, o.strata_hot,
                           o.strata_chunk, o.strata_grid, o.strata_mma, o.strata_cta2}));
  key->add("rows_attention", list({o.rows_attention, o.rows_attention_from, o.rows_attention_parts,
                                   o.rows_attention_q8}));
  key->add("attn_round", list({o.attn_round_lean, o.attn_round_ctas, o.attn_round_far, o.pdl}));
  key->add("kernels", list({o.attention, o.tuning, o.fusion}));
  key->add("stage", list({o.stage_ahead, o.stage_dma, o.stage_blocks, o.stage_window, o.copy_slots, o.copy_chunks,
                          o.compact, o.pageable_kv, o.pinned_host_mb}));
}

void add_schedule(Key* key, const Placement& p, const std::string& resolved, const std::vector<int>& rows,
                  int round_at, const std::vector<int>& depths) {
  int widest = 1;
  std::string r, at;
  for (const int x : rows) widest = std::max(widest, x), r += std::to_string(x) + ",";
  for (const int d : depths) at += std::to_string(d) + ",";
  key->add("ctx", p.ctx).add("device", keyed_device(p.device_positions, reach(depths, widest)));
  key->add("hosted", std::max(0, p.hosted_copies)).add("placed", resolved);
  key->add("rows", r).add("round_at", round_at).add("depths", at);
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
       std::to_string(e.hosted_copies) + " " + std::to_string(e.staged_from) + " " + std::to_string(e.visits) + "\n";
  t += "bytes " + num(e.exact_bytes) + " " + num(e.hosted_bytes) + "\n";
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

bool parse(std::string_view text, const Key& key, const std::vector<int>& rows, const std::vector<int>& depths,
           Evidence* out) {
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
    if (tag == "placement" && w.size() == 6 && !placement) {
      placement = read_int(w[1], &e.ctx) && read_int(w[2], &e.device_positions) &&
                  read_int(w[3], &e.hosted_copies) && read_int(w[4], &e.staged_from) && read_int(w[5], &e.visits);
      if (!placement) return false;
    } else if (tag == "bytes" && w.size() == 3 && !bytes) {
      bytes = read_num(w[1], &e.exact_bytes) && read_num(w[2], &e.hosted_bytes);
      if (!bytes) return false;
    } else if (tag == "gbps" && w.size() == 3 && !gbps) {
      gbps = read_num(w[1], &e.stage_gbps) && read_num(w[2], &e.copy_gbps);
      if (!gbps) return false;
    } else if (tag == "round_at" && w.size() == 2 && !round_at) {
      round_at = read_int(w[1], &e.round_at);
      if (!round_at) return false;
    } else if (tag == "width" && w.size() == 3) {
      Width x;
      if (!read_int(w[1], &x.rows) || !read_num(w[2], &x.round_ms)) return false;
      e.widths.push_back(x);
    } else if (tag == "point" && w.size() == 6) {
      Point q;
      if (!read_int(w[1], &q.depth) || !read_int(w[2], &q.rows) || !read_num(w[3], &q.exact_ms) ||
          !read_num(w[4], &q.strata_ms) || !read_num(w[5], &q.spread))
        return false;
      e.points.push_back(q);
    } else if (tag == "complete" && w.size() == 2 && !complete) {
      int c = 0;
      complete = read_int(w[1], &c) && (c == 0 || c == 1);
      if (!complete) return false;
      e.complete = c == 1;
    } else if (tag == "wall" && w.size() == 2 && !wall) {
      wall = read_num(w[1], &e.wall_ms);
      if (!wall) return false;
    } else {
      return false;
    }
  }
  if (!placement || !bytes || !gbps || !round_at || !complete || !wall || !e.complete) return false;
  if (!valid(e, rows, depths, nullptr)) return false;
  *out = std::move(e);
  return true;
}

bool load(const std::string& dir, const Key& key, const std::vector<int>& rows, const std::vector<int>& depths,
          Evidence* out) {
  if (dir.empty()) return false;
  std::ifstream f(fs::path(record_path(dir, key)), std::ios::binary);
  if (!f) return false;
  constexpr std::streamsize kMaxBytes = 1 << 16;  // a record is a few hundred bytes: a larger file is not one
  std::string text(size_t(kMaxBytes) + 1, '\0');
  f.read(text.data(), kMaxBytes + 1);
  const std::streamsize got = f.gcount();
  if (got <= 0 || got > kMaxBytes) return false;
  text.resize(size_t(got));
  return parse(text, key, rows, depths, out);
}

bool store(const std::string& dir, const Key& key, const Evidence& e, std::chrono::steady_clock::time_point deadline) {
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
  if (std::chrono::steady_clock::now() > deadline) {  // too late to commit: the record is not written
    fs::remove(tmp, ec);
    return false;
  }
  fs::rename(tmp, to, ec);
  if (ec) {
    fs::remove(tmp, ec);
    return false;
  }
  return true;
}

Prepared prepare(Mode mode, const std::string& dir, const Key& key, const std::vector<Width>& widths,
                 const std::vector<int>& depths, double left_ms, const ProbeFn& probe) noexcept {
  Prepared p;
  const auto start = std::chrono::steady_clock::now();
  const auto spent = [&] {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  };
  try {
    if (!(left_ms > 0)) {
      p.why = "the load's probe time spent";
      return p;
    }
    std::vector<int> rows;
    for (const Width& w : widths) rows.push_back(w.rows);
    const bool records = mode == Mode::automatic && !dir.empty();
    Evidence e;
    if (records && load(dir, key, rows, depths, &e)) {
      if (!(spent() <= left_ms)) {
        p.why = "the record's lookup took the load's probe time";
        return p;
      }
      for (size_t i = 0; i < widths.size(); ++i) e.widths[i].round_ms = widths[i].round_ms;  // rows checked equal
      p.evidence = std::make_shared<const Evidence>(std::move(e));
      p.cached = true;
      p.why = "a record of an earlier load";
      return p;
    }
    // What the lookup left: a slow disk takes from the probe's time, not past it.
    const double remaining = left_ms - spent();
    if (!(remaining > 0)) {
      p.why = "the record's lookup took the load's probe time";
      return p;
    }
    std::string why;
    e = Evidence{};
    double warm = 0;
    const bool measured = probe(remaining, &e, &warm, &why);
    // The probe's kernels' first launches are no part of the deadline (a value it could not have spent counts as
    // none): every check below takes the call's time less them.
    p.warm_ms = std::isfinite(warm) ? std::clamp(warm, 0.0, spent()) : 0.0;
    const auto measuring = [&] { return spent() - p.warm_ms; };
    if (!measured) {
      p.why = "nothing measured: " + why;
      return p;
    }
    if (!e.complete || !(e.wall_ms <= remaining) || !(measuring() <= left_ms)) {
      p.why = "the probe did not finish within " + ms(remaining) + " ms (" + ms(measuring()) + " ms)";
      return p;
    }
    if (!valid(e, rows, depths, &why)) {
      p.why = "the probe's evidence: " + why;
      return p;
    }
    // The deadline holds to the commit: the record's rename (its last step) and the evidence's use.  A record that
    // could not be written is no reason to drop evidence measured in time; one too late to commit is.
    const auto deadline = start + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                      std::chrono::duration<double, std::milli>(left_ms + p.warm_ms));
    double noisiest = 0;
    for (const Point& q : e.points)
      if (q.depth != e.round_at) noisiest = std::max(noisiest, q.spread);
    const bool quiet = noisiest <= kMaxKeptSpread;
    const bool stored = records && quiet && store(dir, key, e, deadline);
    if (!stored && std::chrono::steady_clock::now() > deadline) {
      p.why = "the probe's evidence ready past the load's probe time (" + ms(measuring()) + " ms)";
      return p;
    }
    p.evidence = std::make_shared<const Evidence>(std::move(e));
    p.why = quiet ? "measured" : "measured, not kept (pairs " + std::to_string(int(noisiest * 100 + 0.5)) + "% apart)";
  } catch (const std::exception& ex) {
    p = Prepared{};
    try {
      p.why = std::string("no evidence: ") + ex.what();
    } catch (...) {
    }
  } catch (...) {
    p = Prepared{};
  }
  return p;
}

}  // namespace flyx::cuda::strata_profile
