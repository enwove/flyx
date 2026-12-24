// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/render/chat.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FLYX_CHAT_SSE2 1
#else
#define FLYX_CHAT_SSE2 0
#endif

#include "core/modelfile/modelfile.h"
#include "core/tokenizer/utf8.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"

namespace flyx {
namespace {

constexpr uint64_t kFnvOffset = 1469598103934665603ull, kFnvPrime = 1099511628211ull;

// Replace invalid byte sequences identically to nlohmann::json::error_handler_t::replace.
std::string sanitize_utf8_slow(const std::string& s) {
  const std::string dumped = ojson(s).dump(-1, ' ', false, ojson::error_handler_t::replace);
  return ojson::parse(dumped).get<std::string>();
}

jinja::value make_jinja_string(const std::string& s, bool mark_input) {
  auto str = valid_utf8(s) ? jinja::mk_val<jinja::value_string>(s)
                           : jinja::mk_val<jinja::value_string>(sanitize_utf8_slow(s));
  if (mark_input) str->mark_input();
  return str;
}

void insert_input_lit(const jinja::value_object& obj, const char* key, jinja::value val) {
  auto k = jinja::mk_val<jinja::value_string>(std::string(key));
  k->mark_input();
  obj->insert(std::move(k), std::move(val));
}

// Direct in-memory ojson -> jinja::value conversion, preserving object key order, input provenance,
// UTF-8 replacement, and depth limits without JSON stringify/parse or intermediate common_json copies.
jinja::value to_jinja_value(const ojson& j, bool mark_input, int depth = 0) {
  if (j.is_null()) return jinja::mk_val<jinja::value_none>();
  if (j.is_boolean()) return jinja::mk_val<jinja::value_bool>(j.get<bool>());
  // An unsigned id past INT64_MAX keeps its digits (a 64-bit int would render it negative): as Python's int does.
  if (j.is_number_unsigned() && j.get<uint64_t>() > uint64_t(INT64_MAX))
    return jinja::mk_val<jinja::value_uint>(j.get<uint64_t>());
  if (j.is_number_integer()) return jinja::mk_val<jinja::value_int>(j.get<int64_t>());
  if (j.is_number_float()) {
    const double d = j.get<double>();
    return std::isfinite(d) ? jinja::value(jinja::mk_val<jinja::value_float>(d))
                            : jinja::value(jinja::mk_val<jinja::value_none>());
  }
  if (j.is_string()) return make_jinja_string(j.get_ref<const std::string&>(), mark_input);
  if ((j.is_array() || j.is_object()) && depth >= JINJA_RECURSIVE_LIMIT)
    throw std::invalid_argument("JSON is nested more than " + std::to_string(JINJA_RECURSIVE_LIMIT) + " levels deep");
  if (j.is_array()) {
    auto arr = jinja::mk_val<jinja::value_array>();
    arr->val_arr.reserve(j.size());
    for (const auto& el : j) arr->push_back(to_jinja_value(el, mark_input, depth + 1));
    return arr;
  }
  if (j.is_object()) {
    auto obj = jinja::mk_val<jinja::value_object>();
    obj->val_obj.reserve(j.size());
    obj->unordered.reserve(j.size());
    for (auto it = j.begin(); it != j.end(); ++it)
      obj->insert(make_jinja_string(it.key(), mark_input), to_jinja_value(it.value(), mark_input, depth + 1));
    return obj;
  }
  return jinja::mk_val<jinja::value_none>();
}

// Thinking a client gave as blocks (ChatMessage::reasoning_json), as the text of a template that joins them itself
// (Qwen4's render_reasoning): a string as it is, a block whose type is "text", null or absent its text where that is
// a string, any other item as tojson writes it; a value that is no list as tojson writes it.
std::string blocks_text(const ojson& blocks) {
  // What tojson writes for a value `depth` levels into the messages, where the nesting limit counts from
  // (reasoning_content itself is at 2: message_to_jinja).
  const auto json_text = [](const ojson& j, int depth) { return jinja::value_to_json(to_jinja_value(j, true, depth)); };
  if (blocks.is_string()) return blocks.get<std::string>();
  if (!blocks.is_array()) return json_text(blocks, 2);
  std::string text;
  for (const auto& item : blocks) {
    const auto type = item.is_object() ? item.find("type") : item.end();
    if (item.is_string()) {
      text += item.get_ref<const std::string&>();
    } else if (!item.is_object() || (type != item.end() && !type->is_null() && *type != "text")) {
      text += json_text(item, 3);
    } else if (const auto t = item.find("text"); t != item.end() && t->is_string()) {
      text += t->get_ref<const std::string&>();
    }
  }
  return text;
}

// The message as transformers hands it to a template, built directly as a marked jinja::value_object.  thinking_key:
// the template's own name for an assistant turn's thinking (interfaces::Chat::thinking_key), given beside
// reasoning_content; a turn with tool calls and thinking then goes without its content, which such a template refuses
// beside it.  thinking_as_text (interfaces::Chat::thinking_as_text): thinking that came as blocks is given as their
// text, to a template that takes a turn's thinking for a string.
jinja::value message_to_jinja(const ChatMessage& m, const char* thinking_key, bool thinking_as_text) {
  auto obj = jinja::mk_val<jinja::value_object>();
  obj->val_obj.reserve(6);
  obj->unordered.reserve(6);
  insert_input_lit(obj, "role", make_jinja_string(m.role, true));
  const bool thinking = thinking_key && m.role == "assistant" && m.reasoning;
  if (thinking && !m.tool_calls.empty()) {
    // no content: the thinking is the turn's analysis message
  } else if (!m.parts.empty()) {
    auto parts = jinja::mk_val<jinja::value_array>();
    parts->val_arr.reserve(m.parts.size());
    for (const auto& p : m.parts) {
      auto item = jinja::mk_val<jinja::value_object>();
      if (p.kind == ContentPart::kImage) {
        insert_input_lit(item, "type", make_jinja_string("image", true));
      } else {
        insert_input_lit(item, "type", make_jinja_string("text", true));
        insert_input_lit(item, "text", make_jinja_string(p.text, true));
      }
      parts->push_back(std::move(item));
    }
    insert_input_lit(obj, "content", std::move(parts));
  } else {
    insert_input_lit(obj, "content", make_jinja_string(m.content, true));
  }
  if (m.reasoning) insert_input_lit(obj, "reasoning_content", make_jinja_string(*m.reasoning, true));
  if (thinking) insert_input_lit(obj, thinking_key, make_jinja_string(*m.reasoning, true));
  if (!m.reasoning && !m.reasoning_json.is_null())
    insert_input_lit(obj, "reasoning_content",
                     thinking_as_text ? make_jinja_string(blocks_text(m.reasoning_json), true)
                                      : to_jinja_value(m.reasoning_json, true, 2));
  if (!m.tool_calls.empty()) {
    auto calls = jinja::mk_val<jinja::value_array>();
    calls->val_arr.reserve(m.tool_calls.size());
    for (const auto& c : m.tool_calls) {
      auto call = jinja::mk_val<jinja::value_object>();
      call->val_obj.reserve(3);
      call->unordered.reserve(3);
      if (!c.id.empty()) insert_input_lit(call, "id", make_jinja_string(c.id, true));
      auto fn_type = jinja::mk_val<jinja::value_string>(std::string("function"));
      fn_type->mark_input();
      insert_input_lit(call, "type", std::move(fn_type));
      auto fn = jinja::mk_val<jinja::value_object>();
      fn->val_obj.reserve(2);
      fn->unordered.reserve(2);
      insert_input_lit(fn, "name", make_jinja_string(c.name, true));
      insert_input_lit(fn, "arguments", to_jinja_value(c.arguments, true, 5));
      insert_input_lit(call, "function", std::move(fn));
      calls->push_back(std::move(call));
    }
    insert_input_lit(obj, "tool_calls", std::move(calls));
  }
  if (!m.tool_call_id.empty()) insert_input_lit(obj, "tool_call_id", make_jinja_string(m.tool_call_id, true));
  if (!m.name.empty()) insert_input_lit(obj, "name", make_jinja_string(m.name, true));
  return obj;
}

inline void hash_u64(uint64_t& h, uint64_t v) { h = (h ^ v) * kFnvPrime; }

constexpr uint64_t kHashLaneSeed1 = 0x9e3779b97f4a7c15ull;
constexpr uint64_t kHashLaneSeed2 = 0xbf58476d1ce4e5b9ull;
constexpr uint64_t kHashLaneSeed3 = 0x94d049bb133111ebull;

inline void mix_hash_lanes_32(const unsigned char* p, size_t blocks, uint64_t& a, uint64_t& b, uint64_t& c,
                              uint64_t& d) noexcept {
  for (size_t k = 0; k < blocks; ++k, p += 32) {
    uint64_t w0, w1, w2, w3;
    std::memcpy(&w0, p, 8);
    std::memcpy(&w1, p + 8, 8);
    std::memcpy(&w2, p + 16, 8);
    std::memcpy(&w3, p + 24, 8);
    a = (a ^ w0) * kFnvPrime;
    b = (b ^ w1) * kFnvPrime;
    c = (c ^ w2) * kFnvPrime;
    d = (d ^ w3) * kFnvPrime;
  }
}

constexpr uint64_t fold_hash_lanes(uint64_t a, uint64_t b, uint64_t c, uint64_t d) noexcept {
  return (((((a ^ b) * kFnvPrime) ^ c) * kFnvPrime) ^ d) * kFnvPrime;
}

void hash_bytes(uint64_t& h, const void* data, size_t n) {
  const auto* p = static_cast<const unsigned char*>(data);
  size_t i = 0;
  if (n >= 32) {
    const size_t blocks = n >> 5;
    uint64_t a = h, b = h ^ kHashLaneSeed1, c = h ^ kHashLaneSeed2, d = h ^ kHashLaneSeed3;
    mix_hash_lanes_32(p, blocks, a, b, c, d);
    h = fold_hash_lanes(a, b, c, d);
    i = blocks << 5;
  }
  for (; i + 8 <= n; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ w) * kFnvPrime;
  }
  if (i + 4 <= n) {
    uint32_t w;
    std::memcpy(&w, p + i, 4);
    h = (h ^ w) * kFnvPrime;
    i += 4;
  }
  for (; i < n; ++i) h = (h ^ p[i]) * kFnvPrime;
}

void hash_str(uint64_t& h, const std::string& s) {
  hash_u64(h, s.size());
  hash_bytes(h, s.data(), s.size());
}

void hash_ojson(uint64_t& h, const ojson& j) {
  const auto tag = static_cast<uint64_t>(j.type());
  hash_u64(h, tag);
  if (j.is_boolean()) {
    hash_u64(h, j.get<bool>() ? 1u : 0u);
  } else if (j.is_number_unsigned()) {
    hash_u64(h, j.get<uint64_t>());
  } else if (j.is_number_integer()) {
    hash_u64(h, static_cast<uint64_t>(j.get<int64_t>()));
  } else if (j.is_number_float()) {
    const double d = j.get<double>();
    uint64_t bits = 0;
    if (std::isfinite(d)) std::memcpy(&bits, &d, sizeof(bits));
    else bits = 0x7FF8000000000000ull;  // non-finite values all map to null
    hash_u64(h, bits);
  } else if (j.is_string()) {
    hash_str(h, j.get_ref<const std::string&>());
  } else if (j.is_array()) {
    hash_u64(h, j.size());
    for (const auto& el : j) hash_ojson(h, el);
  } else if (j.is_object()) {
    hash_u64(h, j.size());
    for (auto it = j.begin(); it != j.end(); ++it) {
      hash_str(h, it.key());
      hash_ojson(h, it.value());
    }
  }
}

// Strict value + key-order + numeric-type equality so templates that iterate keys or format
// 1 vs 1.0 or -0.0 vs 0.0 never hit a stale cache entry.
bool same_ojson(const ojson& a, const ojson& b) {
  if (a.type() != b.type()) return false;
  if (a.is_null()) return true;
  if (a.is_boolean()) return a.get<bool>() == b.get<bool>();
  if (a.is_number_unsigned()) return a.get<uint64_t>() == b.get<uint64_t>();
  if (a.is_number_integer()) return a.get<int64_t>() == b.get<int64_t>();
  if (a.is_number_float()) {
    const double da = a.get<double>(), db = b.get<double>();
    if (!std::isfinite(da) && !std::isfinite(db)) return true;
    return std::memcmp(&da, &db, sizeof(double)) == 0;
  }
  if (a.is_string()) return a.get_ref<const std::string&>() == b.get_ref<const std::string&>();
  if (a.is_array()) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
      if (!same_ojson(a[i], b[i])) return false;
    return true;
  }
  if (a.is_object()) {
    if (a.size() != b.size()) return false;
    auto ia = a.begin(), ib = b.begin();
    for (; ia != a.end(); ++ia, ++ib)
      if (ia.key() != ib.key() || !same_ojson(ia.value(), ib.value())) return false;
    return true;
  }
  return true;
}

bool same_ojson_vec(const std::vector<ojson>& a, const std::vector<ojson>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (!same_ojson(a[i], b[i])) return false;
  return true;
}

void hash_chat_message(uint64_t& h, const ChatMessage& m) {
  hash_str(h, m.role);
  hash_str(h, m.content);
  hash_u64(h, m.reasoning ? 1u : 0u);
  if (m.reasoning) hash_str(h, *m.reasoning);
  hash_ojson(h, m.reasoning_json);
  hash_u64(h, m.tool_calls.size());
  for (const auto& c : m.tool_calls) {
    hash_str(h, c.id);
    hash_str(h, c.name);
    hash_ojson(h, c.arguments);
  }
  hash_str(h, m.tool_call_id);
  hash_str(h, m.name);
  hash_u64(h, m.parts.size());
  for (const auto& p : m.parts) {
    hash_u64(h, static_cast<uint64_t>(p.kind));
    if (p.kind == ContentPart::kImage && p.image) {
      hash_bytes(h, p.image->sha256.data(), p.image->sha256.size());
      hash_str(h, p.image->detail);
    } else {
      hash_str(h, p.text);
    }
  }
}

bool same_chat_message(const ChatMessage& a, const ChatMessage& b) {
  if (a.role != b.role || a.content != b.content || a.reasoning != b.reasoning || a.tool_call_id != b.tool_call_id ||
      a.name != b.name || a.tool_calls.size() != b.tool_calls.size() || a.parts.size() != b.parts.size() ||
      !same_ojson(a.reasoning_json, b.reasoning_json))
    return false;
  for (size_t i = 0; i < a.tool_calls.size(); ++i)
    if (a.tool_calls[i].id != b.tool_calls[i].id || a.tool_calls[i].name != b.tool_calls[i].name ||
        !same_ojson(a.tool_calls[i].arguments, b.tool_calls[i].arguments))
      return false;
  for (size_t i = 0; i < a.parts.size(); ++i) {
    const auto &pa = a.parts[i], &pb = b.parts[i];
    if (pa.kind != pb.kind) return false;
    if (pa.kind == ContentPart::kImage) {
      if (!pa.image != !pb.image) return false;
      if (pa.image && (pa.image->sha256 != pb.image->sha256 || pa.image->detail != pb.image->detail)) return false;
    } else if (pa.text != pb.text) {
      return false;
    }
  }
  return true;
}

bool same_chat_messages(std::span<const ChatMessage> a, std::span<const ChatMessage> b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (!same_chat_message(a[i], b[i])) return false;
  return true;
}

uint64_t hash_base_key(bool enable_thinking, const ojson& kwargs, const std::vector<ojson>& tools) {
  uint64_t h = kFnvOffset;
  hash_u64(h, enable_thinking ? 1u : 0u);
  hash_ojson(h, kwargs);
  hash_u64(h, tools.size());
  for (const auto& t : tools) hash_ojson(h, t);
  return h;
}

// Whether two results of one run of tool messages (parallel calls') hold images: what a template may write in another
// order than the messages' (NemoChonk's writes a run in the order of the calls it answers).
bool image_results_in_one_run(std::span<const ChatMessage> msgs) {
  int with_images = 0;
  for (const auto& m : msgs) {
    if (m.role != "tool") with_images = 0;
    else if (std::any_of(m.parts.begin(), m.parts.end(), [](const auto& p) { return p.kind == ContentPart::kImage; }))
      ++with_images;
    if (with_images > 1) return true;
  }
  return false;
}

// The template's own words for an error (raise_exception's message) without the
// engine's source excerpt.
std::string short_error(const std::string& what) {
  size_t k = what.rfind("Error: ");
  std::string s = k == std::string::npos ? what : what.substr(k + 7);
  while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
  while (!s.empty() && (s.front() == '\n' || s.front() == ' ')) s.erase(0, 1);
  constexpr std::string_view kRaised = "Jinja Exception: ";  // raise_exception's prefix
  if (s.starts_with(kRaised)) s.erase(0, kRaised.size());
  return s;
}

}  // namespace

struct ChatTemplate::Impl {
  std::unique_ptr<interfaces::Chat> chat;
  jinja::program program;
  ojson own_tokens;       // chat->template_tokens(), read once at load
  bool native = false;    // the chat format's own renderer instead of the engine

  struct EffortCaps {
    bool strict = false;
    bool allows_omitted_off = false;
    bool conflicts_when_off = false;
    bool conflicts_when_on = false;
    std::vector<std::string> accepted_on;
    std::vector<std::string> accepted_off;
  } effort_caps;

  struct Conversation {
    std::span<const ChatMessage> msgs;
    const std::vector<ojson>& tools;
    const ChatOptions& opt;
    std::time_t now;  // what strftime_now() reads: one clock for a request's renderings
  };

  // Map standard OpenAI/Anthropic reasoning_effort synonyms onto the levels accepted by a template that strictly
  // validates reasoning_effort (e.g. Qwen4's ('xhigh', 'high', 'low', 'off')), avoiding conflicts with enable_thinking.
  // Returns false to omit reasoning_effort; permissive templates and unknown kwargs strings pass through unchanged.
  bool normalize_effort(bool enable_thinking, const ojson& val, ojson* out) const {
    if (!effort_caps.strict || !val.is_string()) {
      *out = val;
      return true;
    }
    static constexpr std::array<const char*, 6> kOnLevels = {"minimal", "low", "medium", "high", "xhigh", "max"};
    const std::string& s = val.get_ref<const std::string&>();
    const bool is_off = (s == "none" || s == "off");
    int idx = -1;
    for (int i = 0; i < static_cast<int>(kOnLevels.size()); ++i)
      if (s == kOnLevels[size_t(i)]) {
        idx = i;
        break;
      }
    if (!is_off && idx < 0) {
      *out = val;
      return true;
    }
    auto has = [](const std::vector<std::string>& v, const std::string& x) {
      return std::find(v.begin(), v.end(), x) != v.end();
    };
    if (!enable_thinking) {
      if (has(effort_caps.accepted_off, s)) {
        *out = s;
        return true;
      }
      if (is_off || effort_caps.conflicts_when_off) {
        if (!effort_caps.accepted_off.empty()) {
          *out = effort_caps.accepted_off.front();
          return true;
        }
        if (effort_caps.allows_omitted_off) return false;
      }
      *out = val;
      return true;
    }
    if (has(effort_caps.accepted_on, s)) {
      *out = s;
      return true;
    }
    if (is_off) {
      if (effort_caps.conflicts_when_on) return false;
      *out = val;
      return true;
    }
    if (!effort_caps.accepted_on.empty()) {
      int best_dist = 100;
      int best_rank = -1;
      std::string best;
      for (const std::string& cand : effort_caps.accepted_on) {
        int r = -1;
        for (int i = 0; i < static_cast<int>(kOnLevels.size()); ++i)
          if (cand == kOnLevels[size_t(i)]) {
            r = i;
            break;
          }
        if (r < 0) continue;
        const int d = std::abs(r - idx);
        if (d < best_dist || (d == best_dist && r > best_rank)) {
          best_dist = d;
          best_rank = r;
          best = cand;
        }
      }
      if (!best.empty()) {
        *out = std::move(best);
        return true;
      }
    }
    return false;
  }

  void probe_capabilities() {
    if (native) return;
    ChatMessage probe_msg;
    probe_msg.role = "user";
    probe_msg.content = "x";
    const std::vector<ChatMessage> msgs{std::move(probe_msg)};
    const std::vector<ojson> no_tools;
    const std::time_t now = std::time(nullptr);
    auto try_render = [&](const ChatOptions& o, bool gen, RenderedChat* out) {
      try {
        engine_render({msgs, no_tools, o, now}, 1, gen, out);
        return true;
      } catch (const std::exception&) {
        return false;
      }
    };

    ChatOptions off;
    off.enable_thinking = false;
    RenderedChat with, without;
    const bool off_with_ok = try_render(off, true, &with);
    if (off_with_ok && try_render(off, false, &without) && with.text.starts_with(without.text))
      chat->observe_no_think_prompt(std::string_view(with.text).substr(without.text.size()));

    ChatOptions probe_on;
    probe_on.enable_thinking = true;
    RenderedChat dummy;
    if (!try_render(probe_on, true, &dummy)) return;
    probe_on.kwargs["reasoning_effort"] = "__flyx_probe_unknown__";
    if (try_render(probe_on, true, &dummy)) return;

    EffortCaps caps;
    caps.strict = true;
    caps.allows_omitted_off = off_with_ok;
    for (const char* lvl : {"minimal", "low", "medium", "high", "xhigh", "max"}) {
      probe_on.kwargs["reasoning_effort"] = lvl;
      if (try_render(probe_on, true, &dummy)) caps.accepted_on.emplace_back(lvl);
    }
    for (const char* lvl : {"off", "none"}) {
      off.kwargs["reasoning_effort"] = lvl;
      if (try_render(off, true, &dummy)) caps.accepted_off.emplace_back(lvl);
    }
    if (!caps.accepted_on.empty()) {
      off.kwargs["reasoning_effort"] = caps.accepted_on.front();
      caps.conflicts_when_off = !try_render(off, true, &dummy);
    }
    if (!caps.accepted_off.empty()) {
      probe_on.kwargs["reasoning_effort"] = caps.accepted_off.front();
      caps.conflicts_when_on = !try_render(probe_on, true, &dummy);
    }
    effort_caps = std::move(caps);
  }

  // The first `count` messages rendered (the generation prompt if asked):
  // text and literal spans.  false with *err where the template raises.
  bool render(const Conversation& c, size_t count, bool gen, RenderedChat* out, std::string* err) const {
    if (native) return chat->render(c.msgs.first(count), c.tools, c.opt, gen, out, err);
    try {
      engine_render(c, count, gen, out);
      return true;
    } catch (const std::exception& e) {
      *err = short_error(e.what());
      return false;
    }
  }

  void engine_render(const Conversation& c, size_t count, bool gen, RenderedChat* out) const {
    const auto& [msgs, tools, opt, now] = c;
    jinja::context ctx(chat->template_source());
    ctx.current_time = now;
    ctx.set_val("strftime_now", jinja::mk_val<jinja::value_func>("strftime_now", [this](const jinja::func_args& args) {
                  args.ensure_vals<jinja::value_string>();
                  const std::string format = args.get_pos(0)->as_string().str();
                  std::string formatted;
                  if (!format_local_time(args.ctx.current_time, format, &formatted))
                    throw jinja::raised_exception("strftime_now: failed to format time");
                  read_clock(format);
                  return jinja::mk_val<jinja::value_string>(std::move(formatted));
                }));
    bool effective_thinking = opt.enable_thinking;
    bool has_enable_thinking = false;
    if (opt.kwargs.is_object()) {
      if (const auto it = opt.kwargs.find("enable_thinking"); it != opt.kwargs.end()) {
        has_enable_thinking = true;
        if (it->is_boolean()) effective_thinking = it->get<bool>();
      }
    }
    // What the client sent is input (marked, so its special-token text stays text) ...
    bool effort_dropped = false;  // a reasoning_effort the template takes none of here: as if the request named none
    if (opt.kwargs.is_object()) {
      for (auto it = opt.kwargs.begin(); it != opt.kwargs.end(); ++it) {
        if (it.key() == "messages" || it.key() == "tools" || it.key() == "add_generation_prompt") continue;
        const std::string& k = it.key();
        if (k == "reasoning_effort") {
          ojson normalized;
          if (!normalize_effort(effective_thinking, it.value(), &normalized)) {
            effort_dropped = true;
            continue;
          }
          ctx.set_val(k, to_jinja_value(normalized, true, 0));
          continue;
        }
        ctx.set_val(valid_utf8(k) ? k : sanitize_utf8_slow(k), to_jinja_value(it.value(), true, 0));
      }
    }
    auto messages_val = jinja::mk_val<jinja::value_array>();
    messages_val->val_arr.reserve(count);
    const char* thinking_key = chat->thinking_key();
    const bool thinking_as_text = chat->thinking_as_text();
    for (size_t i = 0; i < count; ++i)
      messages_val->push_back(message_to_jinja(msgs[i], thinking_key, thinking_as_text));
    ctx.set_val("messages", std::move(messages_val));
    if (!tools.empty()) {
      auto tools_val = jinja::mk_val<jinja::value_array>();
      tools_val->val_arr.reserve(tools.size());
      for (const auto& t : tools) tools_val->push_back(to_jinja_value(t, true, 1));
      ctx.set_val("tools", std::move(tools_val));
    }
    // ... what the engine and the model supply is not.
    if (own_tokens.is_object()) {
      for (auto it = own_tokens.begin(); it != own_tokens.end(); ++it) {
        const std::string& k = it.key();
        ctx.set_val(valid_utf8(k) ? k : sanitize_utf8_slow(k), to_jinja_value(it.value(), false, 0));
      }
    }
    ctx.set_val("add_generation_prompt", jinja::mk_val<jinja::value_bool>(gen));
    if (!has_enable_thinking) ctx.set_val("enable_thinking", jinja::mk_val<jinja::value_bool>(opt.enable_thinking));
    // The same options under the names this template reads them by, unless the request set those itself.
    ChatOptions eff_opt = opt;
    eff_opt.enable_thinking = effective_thinking;
    const ojson named = chat->option_variables(eff_opt);
    for (auto it = named.begin(); it != named.end(); ++it)
      if (!opt.kwargs.is_object() || !opt.kwargs.contains(it.key()) ||
          (effort_dropped && it.key() == "reasoning_effort"))
        ctx.set_val(it.key(), to_jinja_value(it.value(), false, 0));

    jinja::runtime runtime(ctx);
    const jinja::value result = runtime.execute(program);
    auto parts = jinja::runtime::gather_string_parts(result);
    out->text.clear();
    out->literal.clear();
    out->images.clear();
    size_t total = 0;
    for (const auto& part : parts->val_str.parts) total += part.val.size();
    out->text.reserve(total);
    for (const auto& part : parts->val_str.parts) {
      const size_t b = out->text.size();
      out->text += part.val;
      if (part.is_input || part.val.empty()) continue;
      if (!out->literal.empty() && out->literal.back().end == b) out->literal.back().end = out->text.size();
      else out->literal.push_back({b, out->text.size()});
    }
    // Non-native Jinja path: the images in the messages' order (order_images: the template's, where that may differ),
    // with sentinel offsets; request preparation resolves them against the vision adapter's literal placeholder token
    // IDs, the k-th placeholder the k-th image.
    for (size_t i = 0; i < count; ++i)
      for (const auto& p : msgs[i].parts)
        if (p.kind == ContentPart::kImage && p.image)
          out->images.push_back({std::string::npos, std::string::npos, p.image});
  }

  // The images of `out` (the conversation as the engine rendered it) in the order the template writes them.  Its
  // placeholders all read alike, so a second rendering tells: there a text part stands before each image, its number
  // between marks that nothing in the prompt spells.  The images stay in it, for a template may order a run's results
  // by whether one holds any (Qwen4's sorts text alone).  false with *err where that does not show every image once (a
  // template that leaves a result's text out): an image is never given to another result by a guess.
  bool order_images(const Conversation& c, RenderedChat* out, std::string* err) const {
    std::string mark = "flyx-image-";
    while (out->text.find(mark) != std::string::npos) mark += '-';
    std::vector<ChatMessage> msgs(c.msgs.begin(), c.msgs.end());
    size_t n = 0;
    for (auto& m : msgs) {
      std::vector<ContentPart> parts;
      for (auto& p : m.parts) {
        if (p.kind == ContentPart::kImage && p.image)
          parts.push_back(ContentPart::make_text(mark + std::to_string(n++) + "-"));
        parts.push_back(std::move(p));
      }
      m.parts = std::move(parts);
    }
    RenderedChat marked;
    std::string ignored;
    std::vector<RenderedImage> written;
    std::vector<bool> seen(n, false);
    bool once = render({msgs, c.tools, c.opt, c.now}, msgs.size(), c.opt.add_generation_prompt, &marked, &ignored);
    const std::string& text = marked.text;
    for (size_t at = 0; once && (at = text.find(mark, at)) != std::string::npos;) {
      at += mark.size();
      size_t k = n;
      std::from_chars(text.data() + at, text.data() + text.size(), k);
      once = k < n && !seen[k];
      if (once) seen[k] = true, written.push_back(out->images[k]);
    }
    if (!once || written.size() != n)
      return *err = "it does not write each image and text of the tool results once, so which result an image belongs "
                    "to is not known",
             false;
    out->images = std::move(written);
    return true;
  }

  // Where recent conversations ended (their text up to the generation
  // prompt), as length and hash: a later request that continues one of them
  // branches there.  Newest last.
  struct Ending {
    size_t len;
    uint64_t hash;
  };

  // Cut-point-invariant incremental prefix hasher: full 32-byte blocks accumulate in four
  // independent lanes and the trailing <32 bytes fold on demand, so extending through any
  // sequence of intermediate boundaries matches hashing the final prefix directly.
  struct EndingHasher {
    size_t len = 0;
    uint64_t h0 = kFnvOffset;
    uint64_t h1 = kFnvOffset ^ kHashLaneSeed1;
    uint64_t h2 = kFnvOffset ^ kHashLaneSeed2;
    uint64_t h3 = kFnvOffset ^ kHashLaneSeed3;
    uint64_t hash = fold_hash_lanes(kFnvOffset, kFnvOffset ^ kHashLaneSeed1, kFnvOffset ^ kHashLaneSeed2,
                                    kFnvOffset ^ kHashLaneSeed3);

    void extend(const std::string& text, size_t end) {
      if (end <= len) return;
      const auto* p = reinterpret_cast<const unsigned char*>(text.data());
      const size_t done_blocks = len >> 5;
      const size_t target_blocks = end >> 5;
      if (target_blocks > done_blocks)
        mix_hash_lanes_32(p + (done_blocks << 5), target_blocks - done_blocks, h0, h1, h2, h3);
      uint64_t h = fold_hash_lanes(h0, h1, h2, h3);
      size_t pos = target_blocks << 5;
      for (; pos + 8 <= end; pos += 8) {
        uint64_t w;
        std::memcpy(&w, p + pos, 8);
        h = (h ^ w) * kFnvPrime;
      }
      const size_t rem = end - pos;
      if (rem != 0) {
        uint64_t tail = 0;
        std::memcpy(&tail, p + pos, rem);
        h = (h ^ tail) * kFnvPrime;
      }
      hash = h;
      len = end;
    }

    Ending ending() const { return {len, hash}; }
  };
  static constexpr size_t kEndings = 64;
  static constexpr size_t kGenCache = 8;
  static constexpr size_t kPrefixCache = 16;
  static constexpr size_t kMaxCachedPrefixBytes = 256u << 10;

  // Pure-function probe caches for Jinja-rendered templates (!native).
  // Both avoid re-executing the interpreter on repeated generation-prompt and stable-prefix probes
  // across multi-turn agent loops with large tool lists.  mu is never held across render().
  // A template that reads the clock (Muse's dates its preamble) is as pure given what it read: `clock` is what every
  // format it gave strftime_now() so far writes at the rendering's time.
  struct GenPromptEntry {
    uint64_t hash = 0;
    std::string clock;
    bool enable_thinking = true;
    ojson kwargs;
    std::vector<ojson> tools;
    std::optional<std::string> gen;
  };
  struct PrefixEntry {
    uint64_t hash = 0;
    std::string clock;
    bool enable_thinking = true;
    ojson kwargs;
    std::vector<ojson> tools;
    std::vector<ChatMessage> msgs;
    bool ok = false;
    std::string text;
  };

  mutable std::mutex mu;
  std::vector<Ending> endings;
  mutable std::vector<GenPromptEntry> gen_cache;
  mutable std::vector<PrefixEntry> prefix_cache;
  mutable std::vector<std::string> clock_formats;
  mutable std::once_flag opening_bos_once;
  mutable std::string opening_bos_cached;

  void read_clock(const std::string& format) const {
    std::lock_guard<std::mutex> lock(mu);
    if (std::find(clock_formats.begin(), clock_formats.end(), format) == clock_formats.end())
      clock_formats.push_back(format);
  }

  static bool format_local_time(std::time_t now, const std::string& format, std::string* out) {
    std::tm tm{};
#if defined(_WIN32)
    if (localtime_s(&tm, &now) != 0) return false;
#else
    if (!localtime_r(&now, &tm)) return false;
#endif
    if (format.empty()) {
      out->clear();
      return true;
    }
    char buf[100];
    const size_t n = std::strftime(buf, sizeof(buf), format.c_str(), &tm);
    if (n == 0) return false;
    out->assign(buf, n);
    return true;
  }

  // What the formats read so far write at `now` (the caller holds mu).
  std::string clock_at(std::time_t now) const {
    std::string text, piece;
    for (const auto& format : clock_formats) {
      if (format_local_time(now, format, &piece)) text += piece;
      text += '\0';
    }
    return text;
  }

  // The ends of remembered conversations that `text` continues, before `limit`.
  std::vector<size_t> continued(const std::string& text, size_t limit, EndingHasher& prefix) {
    std::vector<Ending> e;
    {
      std::lock_guard<std::mutex> lock(mu);
      for (const auto& x : endings)
        if (x.len < limit) e.push_back(x);
    }
    std::sort(e.begin(), e.end(), [](const Ending& a, const Ending& b) { return a.len < b.len; });
    std::vector<size_t> out;
    for (const auto& x : e) {
      prefix.extend(text, x.len);
      if (prefix.hash == x.hash && (out.empty() || out.back() != x.len)) out.push_back(x.len);
    }
    return out;
  }

  void remember(Ending ending) {
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& x : endings)
      if (x.len == ending.len && x.hash == ending.hash) return;
    if (endings.size() == kEndings) endings.erase(endings.begin());
    endings.push_back(ending);
  }

  // The generation prompt, from a one-message conversation rendered with and without it: what the template appends
  // to open the reply.  The conversation ends where `text` ends with it.  After tool results a template may open the
  // reply otherwise (Gemma 4: the reply goes on in the model's turn, its thought reopened or nothing written at all):
  // there the conversation ends where it does rendered without one, if the rest (if any) is the template's own text.
  std::optional<size_t> probe_conversation_end(const Conversation& conv, const RenderedChat& rendered,
                                               bool* in_reasoning) const {
    const std::vector<ojson>& tools = conv.tools;
    const ChatOptions& opt = conv.opt;
    const std::string& text = rendered.text;
    if (!opt.add_generation_prompt) return text.size();
    std::optional<std::string> gen;
    bool hit = false;
    const bool cacheable = !native;
    const uint64_t h = cacheable ? hash_base_key(opt.enable_thinking, opt.kwargs, tools) : 0;
    if (cacheable) {
      std::lock_guard<std::mutex> lock(mu);
      const std::string clock = clock_at(conv.now);
      for (size_t i = gen_cache.size(); i-- > 0;) {
        const auto& e = gen_cache[i];
        if (e.hash == h && e.clock == clock && e.enable_thinking == opt.enable_thinking &&
            same_ojson(e.kwargs, opt.kwargs) && same_ojson_vec(e.tools, tools)) {
          gen = e.gen;
          if (i + 1 != gen_cache.size()) std::rotate(gen_cache.begin() + i, gen_cache.begin() + i + 1, gen_cache.end());
          hit = true;
          break;
        }
      }
    }
    if (!hit) {
      const std::vector<ChatMessage> probe_msgs{{"user", "x", std::nullopt, {}, ""}};
      const Conversation probe{probe_msgs, tools, opt, conv.now};
      RenderedChat with, without;
      std::string ignored;
      if (render(probe, 1, true, &with, &ignored) && render(probe, 1, false, &without, &ignored) &&
          with.text.starts_with(without.text))
        gen = with.text.substr(without.text.size());
      if (cacheable) {
        std::lock_guard<std::mutex> lock(mu);
        const std::string clock = clock_at(conv.now);
        bool exists = false;
        for (const auto& e : gen_cache) {
          if (e.hash == h && e.clock == clock && e.enable_thinking == opt.enable_thinking &&
              same_ojson(e.kwargs, opt.kwargs) && same_ojson_vec(e.tools, tools)) {
            exists = true;
            break;
          }
        }
        if (!exists) {
          if (gen_cache.size() >= kGenCache) gen_cache.erase(gen_cache.begin());
          gen_cache.push_back({h, clock, opt.enable_thinking, opt.kwargs, tools, gen});
        }
      }
    }
    std::optional<size_t> end;
    if (gen && text.ends_with(*gen)) end = text.size() - gen->size();
    const auto& lit = rendered.literal;
    const bool literal_tail = !lit.empty() && lit.back().end == text.size();
    if (!end && literal_tail && !conv.msgs.empty() && conv.msgs.back().role == "tool") {
      RenderedChat without;
      std::string ignored;
      if (render(conv, conv.msgs.size(), false, &without, &ignored) && text.starts_with(without.text) &&
          lit.back().begin <= without.text.size())
        end = without.text.size();
    }
    // Never scan untrusted message text if no probe matched: only check a trailing template literal.
    std::string_view tail;
    if (end) {
      tail = std::string_view(text).substr(*end);
    } else if (literal_tail) {
      tail = std::string_view(text).substr(lit.back().begin);
    }
    *in_reasoning = chat->opens_reasoning(tail);
    return end;
  }

  // Render a prefix without the generation prompt, reusing cached Jinja outputs when pure.
  bool render_prefix_text(const Conversation& prefix, std::string* out_text) const {
    const auto& [part, definitions, opt, now] = prefix;
    const bool cacheable = !native;
    uint64_t h = 0;
    if (cacheable) {
      h = hash_base_key(opt.enable_thinking, opt.kwargs, definitions);
      hash_u64(h, part.size());
      for (const auto& m : part) hash_chat_message(h, m);
      std::lock_guard<std::mutex> lock(mu);
      const std::string clock = clock_at(now);
      for (size_t i = prefix_cache.size(); i-- > 0;) {
        const auto& e = prefix_cache[i];
        if (e.hash == h && e.clock == clock && e.enable_thinking == opt.enable_thinking &&
            same_ojson(e.kwargs, opt.kwargs) && same_ojson_vec(e.tools, definitions) &&
            same_chat_messages(e.msgs, part)) {
          const bool ok = e.ok;
          if (ok) *out_text = e.text;
          if (i + 1 != prefix_cache.size())
            std::rotate(prefix_cache.begin() + i, prefix_cache.begin() + i + 1, prefix_cache.end());
          return ok;
        }
      }
    }
    RenderedChat r;
    std::string ignored;
    const bool ok = render(prefix, part.size(), false, &r, &ignored);
    if (cacheable && (!ok || r.text.size() <= kMaxCachedPrefixBytes)) {
      std::lock_guard<std::mutex> lock(mu);
      const std::string clock = clock_at(now);
      bool exists = false;
      for (const auto& e : prefix_cache) {
        if (e.hash == h && e.clock == clock && e.enable_thinking == opt.enable_thinking &&
            same_ojson(e.kwargs, opt.kwargs) && same_ojson_vec(e.tools, definitions) &&
            same_chat_messages(e.msgs, part)) {
          exists = true;
          break;
        }
      }
      if (!exists) {
        if (prefix_cache.size() >= kPrefixCache) prefix_cache.erase(prefix_cache.begin());
        prefix_cache.push_back(
            {h, clock, opt.enable_thinking, opt.kwargs, definitions, {part.begin(), part.end()}, ok, ok ? r.text : ""});
      }
    }
    if (ok) *out_text = std::move(r.text);
    return ok;
  }

  // A template can trim or rearrange fields, or reject a conversation without a user turn. Use only the
  // leading bytes shared with the real rendering; offsets of strings in the input JSON are not prompt offsets.
  size_t probe_cache_prefix(const std::string& text, const Conversation& prefix) const {
    const auto& [part, definitions, opt, now] = prefix;
    std::string rendered;
    if (part.empty() || part.back().role == "system") {
      std::vector<ChatMessage> padded(part.begin(), part.end());
      padded.push_back({"user", "", std::nullopt, {}, ""});
      if (!render_prefix_text({padded, definitions, opt, now}, &rendered)) return 0;
    } else {
      if (!render_prefix_text(prefix, &rendered)) return 0;
    }
    const auto common = std::mismatch(text.begin(), text.end(), rendered.begin(), rendered.end());
    return static_cast<size_t>(common.first - text.begin());
  }

  void resolve_cache_points(const Conversation& conv, std::optional<size_t> end,
                            const std::vector<ChatCachePoint>& cache_points, RenderedChat* out) {
    const auto msgs = conv.msgs;
    const auto& tools = conv.tools;
    const auto& opt = conv.opt;
    const std::string& text = out->text;
    const size_t n = msgs.size();
    size_t instructions = 0;
    while (instructions < n && msgs[instructions].role == "system") ++instructions;
    // Without instructions or tools too: a template's own preamble (Muse's: 149 tokens) is shared by every conversation.
    out->system_end = probe_cache_prefix(text, {msgs.first(instructions), tools, opt, conv.now});
    for (const auto& h : cache_points) {
      size_t at = 0;
      if (!h.messages && h.tool_count && h.tool_count <= tools.size()) {
        at = out->system_end;
        if (h.tool_count < tools.size()) {
          const std::vector<ojson> some(tools.begin(), tools.begin() + h.tool_count);
          at = probe_cache_prefix(text, {msgs.first(instructions), some, opt, conv.now});
        }
      } else if (h.messages && h.messages <= n) {
        const auto& m = msgs[h.messages - 1];
        const bool parts_whole = m.parts.empty() || h.parts >= m.parts.size();
        const bool whole = h.content_bytes == m.content.size() && h.calls == m.tool_calls.size() &&
                           h.reasoning_bytes == (m.reasoning ? m.reasoning->size() : 0) && parts_whole;
        if (whole && h.messages == n && end) {
          at = *end;
        } else if (whole && m.role != "system") {
          at = probe_cache_prefix(text, {msgs.first(h.messages), tools, opt, conv.now});
        } else {
          std::vector<ChatMessage> part(msgs.begin(), msgs.begin() + h.messages);
          auto& last = part.back();
          last.content.resize(std::min(last.content.size(), h.content_bytes));
          if (!last.parts.empty()) last.parts.resize(std::min(last.parts.size(), h.parts));
          // Some templates render tools after the system text. For a mark on that text, discover where
          // it ends before any following tool definitions, independently of the combined system/tool root.
          if (last.role == "system") last.content += '\x01';
          if (last.reasoning) last.reasoning->resize(std::min(last.reasoning->size(), h.reasoning_bytes));
          last.tool_calls.resize(std::min(last.tool_calls.size(), h.calls));
          at = probe_cache_prefix(text, {part, tools, opt, conv.now});
        }
      }
      if (at) out->cache_prefixes.push_back(at);
    }
    auto& prefixes = out->cache_prefixes;
    std::sort(prefixes.begin(), prefixes.end());
    prefixes.erase(std::unique(prefixes.begin(), prefixes.end()), prefixes.end());
  }

  void resolve_branch_points(const Conversation& conv, const std::vector<ChatCachePoint>& cache_points,
                             RenderedChat* out) {
    const auto& msgs = conv.msgs;
    const std::string& text = out->text;
    const size_t n = msgs.size();
    const std::optional<size_t> end = probe_conversation_end(conv, *out, &out->in_reasoning);
    if (end) out->conversation_end = *end;

    // Branch points, where a later request is likely to continue or diverge:
    // this conversation's end, and the ends of earlier requests it continues (a
    // checkpoint is restored only on an exact token match, so a point is a
    // placement, not a promise).  On a first request, nothing earlier is known:
    // the nearest earlier end of a user message or tool results whose prefix
    // renders the same (at most two renders) stands in.
    auto candidate = [&](size_t k) {
      const std::string& role = msgs[k - 1].role;
      return role == "user" || (role == "tool" && (k == n || msgs[k].role != "tool"));
    };
    EndingHasher hashed;
    std::vector<size_t> points = continued(text, end.value_or(text.size()), hashed);
    if (points.empty()) {
      int tried = 0;
      for (size_t k = n - 1; k >= 1 && tried < 2; --k) {
        if (!candidate(k)) continue;
        ++tried;
        RenderedChat r;
        std::string ignored;
        if (!render(conv, k, false, &r, &ignored)) continue;  // the template rejects this prefix
        if (text.starts_with(r.text)) {
          points.push_back(r.text.size());
          break;
        }
      }
    }
    if (end && candidate(n)) points.push_back(*end);
    if (points.size() > 3) points.erase(points.begin(), points.end() - 3);
    out->boundaries = std::move(points);
    resolve_cache_points(conv, end, cache_points, out);
    // Where the first user message ends (one render of the conversation up to it).
    for (size_t k = 1; k <= n; ++k) {
      if (msgs[k - 1].role != "user") continue;
      if (k == n && end) {
        out->first_user_end = *end;
      } else if (!native) {
        std::string rendered;
        if (render_prefix_text({msgs.first(k), conv.tools, conv.opt, conv.now}, &rendered) &&
            text.starts_with(rendered))
          out->first_user_end = rendered.size();
      } else {
        RenderedChat r;
        std::string ignored;
        if (render(conv, k, false, &r, &ignored) && text.starts_with(r.text))
          out->first_user_end = r.text.size();
      }
      break;
    }
    if (end) {
      hashed.extend(text, *end);
      remember(hashed.ending());
    }
  }
};

ChatTemplate::ChatTemplate() = default;
ChatTemplate::~ChatTemplate() = default;

bool ChatTemplate::load(const ModelFile& file, const std::string& template_override, std::string* err, bool native) {
  impl_.reset();
  auto chat = interfaces::open_chat(file, template_override, &error_);
  if (!chat) return *err = error_, false;
  auto impl = std::make_unique<Impl>();
  impl->own_tokens = chat->template_tokens();
  impl->native = native && chat->native();
  if (!impl->native) {
    try {
      jinja::lexer lexer;
      impl->program = jinja::parse_from_tokens(lexer.tokenize(chat->template_source()));
    } catch (const std::exception& e) {
      error_ = "the chat template does not parse: " + short_error(e.what());
      return *err = error_, false;
    }
  }
  impl->chat = std::move(chat);
  impl->probe_capabilities();
  impl_ = std::move(impl);
  error_.clear();
  return true;
}

bool ChatTemplate::ok() const { return impl_ != nullptr; }

const char* ChatTemplate::format() const { return impl_ ? impl_->chat->format() : "none"; }

bool ChatTemplate::native() const { return impl_ && impl_->native; }

bool ChatTemplate::render(const std::vector<ChatMessage>& msgs, const std::vector<ojson>& tools,
                          const ChatOptions& opt, RenderedChat* out, std::string* err, bool branch_points,
                          const std::vector<ChatCachePoint>& cache_points) const {
  *out = {};
  if (!impl_) return *err = error_, false;
  if (msgs.empty()) return *err = "no messages provided", false;
  if (!tools.empty() && !impl_->chat->reads_tool_calls())
    return *err = std::string("tools: this model's chat template has no tool-call format this build reads (") +
                  impl_->chat->format() + ")",
           false;
  const Impl::Conversation conv{msgs, tools, opt, std::time(nullptr)};
  if (!impl_->render(conv, msgs.size(), opt.add_generation_prompt, out, err) ||
      (!impl_->native && image_results_in_one_run(conv.msgs) && !impl_->order_images(conv, out, err))) {
    *err = "chat template: " + *err;
    return false;
  }
  if (branch_points) impl_->resolve_branch_points(conv, cache_points, out);
  return true;
}

std::string ChatTemplate::reply_grammar(const std::vector<ojson>& tools, const ReplyRules& rules,
                                        const RenderedChat& r) const {
  return impl_ ? impl_->chat->reply_grammar(tools, rules, r.in_reasoning) : std::string();
}

bool ChatTemplate::writes_reply_grammars() const { return impl_ && impl_->chat->writes_reply_grammars(); }

std::string ChatTemplate::opening_bos() const {
  if (!impl_) return "";
  std::call_once(impl_->opening_bos_once, [&] {
    const auto it = impl_->own_tokens.is_object() ? impl_->own_tokens.find("bos_token") : impl_->own_tokens.end();
    if (it == impl_->own_tokens.end() || !it->is_string()) return;
    const std::string& bos = it->get_ref<const std::string&>();
    if (bos.empty()) return;
    RenderedChat r;
    std::string err;
    ChatMessage user;
    user.role = "user";
    user.content = "x";
    if (render({user}, {}, ChatOptions{}, &r, &err, /*branch_points=*/false) && r.text.starts_with(bos) &&
        !r.literal.empty() && r.literal.front().begin == 0)
      impl_->opening_bos_cached = bos;
  });
  return impl_->opening_bos_cached;
}

std::vector<int32_t> document_tokens(const Tokenizer& tok, const ChatTemplate& chat, std::string_view text) {
  std::vector<int32_t> ids = tok.encode_prompt(text);
  if (!tok.prefix().empty()) return ids;
  const std::string bos = chat.opening_bos();
  const int32_t id = bos.empty() ? -1 : tok.added_id(bos);
  if (id >= 0 && (ids.empty() || ids.front() != id)) ids.insert(ids.begin(), id);
  return ids;
}

std::vector<std::string> ChatTemplate::reply_tokens() const {
  return impl_ ? impl_->chat->reply_tokens() : std::vector<std::string>();
}

std::vector<std::string> ChatTemplate::stop_tokens() const {
  return impl_ ? impl_->chat->stop_tokens() : std::vector<std::string>();
}

bool ChatTemplate::thinking_markers(std::string* open, std::string* close) const {
  return impl_ && impl_->chat->thinking_markers(open, close);
}

const interfaces::SpentBudget* ChatTemplate::spent_budget(bool calls) const {
  return impl_ ? impl_->chat->spent_budget(calls) : nullptr;
}

std::unique_ptr<OutputParser> ChatTemplate::parser(const RenderedChat& r, const std::vector<ojson>* tools) const {
  if (!impl_) return nullptr;
  return impl_->chat->parser(r.in_reasoning, tools);
}

namespace interfaces {

namespace {

constexpr char kJsonHex[] = "0123456789abcdef";

inline bool json_needs_special(uint8_t c) noexcept {
  return static_cast<int8_t>(c) < 0x20 || c == '"' || c == '\\';
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void append_json_slow(std::string* out, const char* data, size_t n, bool quotes, bool* replaced) {
  const size_t orig = out->size();
  const auto* p = reinterpret_cast<const uint8_t*>(data);
  out->reserve(orig + n + (quotes ? 2 : 0));
  if (quotes) out->push_back('"');
#if FLYX_CHAT_SSE2
  const __m128i v_sp = _mm_set1_epi8(0x20);
  const __m128i v_quote = _mm_set1_epi8('"');
  const __m128i v_slash = _mm_set1_epi8('\\');
#endif
  size_t i = 0;
  size_t run = 0;
  while (i < n) {
#if FLYX_CHAT_SSE2
    while (i + 16 <= n) {
      const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
      // Signed int8: 0x00..0x1F (0..31) and 0x80..0xFF (-128..-1) are all strictly < 0x20 (32).
      const __m128i m =
          _mm_or_si128(_mm_cmpgt_epi8(v_sp, v), _mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_slash)));
      const int mask = _mm_movemask_epi8(m);
      if (mask != 0) {
        i += size_t(std::countr_zero(unsigned(mask)));
        goto handle_special;
      }
      i += 16;
    }
#endif
    while (i < n && !json_needs_special(p[i])) ++i;
#if FLYX_CHAT_SSE2
  handle_special:
#endif
    if (i >= n) break;
    const uint8_t c = p[i];
    if (c < 0x80) {
      if (i > run) out->append(data + run, i - run);
      switch (c) {
        case '"': out->append("\\\"", 2); break;
        case '\\': out->append("\\\\", 2); break;
        case '\b': out->append("\\b", 2); break;
        case '\f': out->append("\\f", 2); break;
        case '\n': out->append("\\n", 2); break;
        case '\r': out->append("\\r", 2); break;
        case '\t': out->append("\\t", 2); break;
        default: {
          const char esc[6] = {'\\', 'u', '0', '0', kJsonHex[c >> 4], kJsonHex[c & 0x0f]};
          out->append(esc, 6);
          break;
        }
      }
      run = ++i;
    } else {
      // Valid UTF-8 runs copy verbatim without splitting `run`.
      while (i < n && p[i] >= 0x80) {
        const size_t len = decode_utf8_char(p + i, n - i);
        if (!len) {
          if (replaced) *replaced = true;
          out->resize(orig);
          const std::string dumped = ojson(std::string(data, n)).dump(-1, ' ', false, ojson::error_handler_t::replace);
          if (quotes) out->append(dumped);
          else if (dumped.size() >= 2) out->append(dumped.data() + 1, dumped.size() - 2);
          return;
        }
        i += len;
      }
    }
  }
  if (n > run) out->append(data + run, n - run);
  if (quotes) out->push_back('"');
}

}  // namespace

void append_json_string(std::string* out, std::string_view s) {
  const size_t n = s.size();
  const char* data = s.data();
  if (n < 16) {
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    size_t i = 0;
    while (i < n && !json_needs_special(p[i])) ++i;
    if (i == n) {
      char buf[18];
      buf[0] = '"';
      if (n) std::memcpy(buf + 1, data, n);
      buf[n + 1] = '"';
      out->append(buf, n + 2);
      return;
    }
  }
  append_json_slow(out, data, n, /*quotes=*/true, nullptr);
}

void append_json_escaped(std::string* out, std::string_view s, bool* replaced) {
  const size_t n = s.size();
  const char* data = s.data();
  if (n < 16) {
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    size_t i = 0;
    while (i < n && !json_needs_special(p[i])) ++i;
    if (i == n) {
      if (n) out->append(data, n);
      return;
    }
  }
  append_json_slow(out, data, n, /*quotes=*/false, replaced);
}

}  // namespace interfaces

}  // namespace flyx
