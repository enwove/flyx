// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Documents in chat requests (core/document/): DEFLATE and ZIP within their limits (a zip bomb refused before it is
// inflated), the text of Word, PowerPoint and Excel files, PDFs (cross-reference tables and streams, object streams,
// Flate, ToUnicode maps and simple encodings, page ranges, damaged cross-references rebuilt, encrypted files refused,
// scanned pages as images where the model reads them), text files (UTF-8, UTF-16, refusals), the <document> wrapper
// and its parse cache, and the three APIs' document blocks (core/render/chat_json.h).  Every file is made here.
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "core/document/document.h"
#include "core/document/formats.h"
#include "core/document/inflate.h"
#include "core/document/zip.h"
#include "core/render/chat_json.h"
#include "core/vision/image.h"
#include "tests/common/check.h"

using namespace flyx;
using namespace flyx::document;

// The bytes this program has allocated and not freed, and the most at once: a hostile file's memory is measured as
// well as its time (operator new and delete are this program's own, each block's size kept before it).
namespace {
std::atomic<size_t> g_live{0}, g_peak{0};
constexpr size_t kHeader = 16;  // keeps every block aligned as malloc's are
void* allocate(size_t n) {
  void* block = std::malloc(n + kHeader);
  if (!block) throw std::bad_alloc();
  *static_cast<size_t*>(block) = n;
  const size_t live = g_live += n;
  for (size_t peak = g_peak.load(); live > peak && !g_peak.compare_exchange_weak(peak, live);) {
  }
  return static_cast<char*>(block) + kHeader;
}
void release(void* p) noexcept {
  if (!p) return;
  char* block = static_cast<char*>(p) - kHeader;
  g_live -= *reinterpret_cast<size_t*>(block);
  std::free(block);
}
}  // namespace
void* operator new(size_t n) { return allocate(n); }
void* operator new[](size_t n) { return allocate(n); }
void* operator new(size_t n, const std::nothrow_t&) noexcept {
  try {
    return allocate(n);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](size_t n, const std::nothrow_t&) noexcept {
  try {
    return allocate(n);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void* p) noexcept { release(p); }
void operator delete[](void* p) noexcept { release(p); }
void operator delete(void* p, size_t) noexcept { release(p); }
void operator delete[](void* p, size_t) noexcept { release(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { release(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { release(p); }

namespace {

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

std::vector<uint8_t> bytes(std::string_view s) { return {s.begin(), s.end()}; }

std::string unhex(std::string_view h) {
  std::string out;
  for (size_t i = 0; i + 1 < h.size(); i += 2) out.push_back(char(std::stoi(std::string(h.substr(i, 2)), nullptr, 16)));
  return out;
}

std::string base64(std::string_view s) {
  static const char* k = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  size_t i = 0;
  for (; i + 2 < s.size(); i += 3) {
    const uint32_t v = uint32_t(uint8_t(s[i])) << 16 | uint32_t(uint8_t(s[i + 1])) << 8 | uint8_t(s[i + 2]);
    for (int k2 = 18; k2 >= 0; k2 -= 6) out.push_back(k[(v >> k2) & 63]);
  }
  if (i + 1 == s.size()) {
    const uint32_t v = uint32_t(uint8_t(s[i])) << 16;
    out += {k[(v >> 18) & 63], k[(v >> 12) & 63], '=', '='};
  } else if (i + 2 == s.size()) {
    const uint32_t v = uint32_t(uint8_t(s[i])) << 16 | uint32_t(uint8_t(s[i + 1])) << 8;
    out += {k[(v >> 18) & 63], k[(v >> 12) & 63], k[(v >> 6) & 63], '='};
  }
  return out;
}

std::string unbase64(std::string_view s) {
  std::vector<uint8_t> out;
  std::string err;
  decode_base64(s, &out, &err);
  return {out.begin(), out.end()};
}

// DEFLATE as one fixed-Huffman block of literals (no matches): what a minimal writer emits, valid for any reader.
std::string deflate_literals(std::string_view data) {
  std::string out;
  uint32_t acc = 0;
  int bits = 0;
  auto put = [&](uint32_t v, int n) {  // n bits, least significant first
    acc |= v << bits;
    bits += n;
    while (bits >= 8) {
      out.push_back(char(acc & 0xff));
      acc >>= 8;
      bits -= 8;
    }
  };
  auto code = [&](uint32_t c, int n) {  // a Huffman code, most significant bit first
    for (int i = n - 1; i >= 0; --i) put((c >> i) & 1, 1);
  };
  put(1, 1);
  put(1, 2);
  for (const char ch : data) {
    const uint8_t b = uint8_t(ch);
    if (b < 144) code(0x30 + b, 8);
    else code(0x190 + (b - 144), 9);
  }
  code(0, 7);
  if (bits) put(0, 8 - bits);
  return out;
}

std::string zlib_literals(std::string_view data) {
  uint32_t a = 1, b = 0;
  for (const char c : data) {
    a = (a + uint8_t(c)) % 65521;
    b = (b + a) % 65521;
  }
  const uint32_t adler = b << 16 | a;
  std::string out = "\x78\x01" + deflate_literals(data);
  for (int s = 24; s >= 0; s -= 8) out.push_back(char((adler >> s) & 0xff));
  return out;
}

// A zlib stream of n copies of byte c: one fixed-Huffman block, a literal and then length-258 matches at distance 1
// (tens of megabytes in tens of kilobytes).
std::string zlib_repeat(char c, size_t n) {
  std::string out = "\x78\x01";
  uint32_t acc = 0;
  int bits = 0;
  auto put = [&](uint32_t v, int count) {
    acc |= v << bits;
    bits += count;
    while (bits >= 8) {
      out.push_back(char(acc & 0xff));
      acc >>= 8;
      bits -= 8;
    }
  };
  auto code = [&](uint32_t v, int count) {
    for (int i = count - 1; i >= 0; --i) put((v >> i) & 1, 1);
  };
  auto literal = [&](uint8_t b) { b < 144 ? code(0x30 + b, 8) : code(0x190 + (b - 144), 9); };
  put(1, 1);
  put(1, 2);
  literal(uint8_t(c));
  size_t left = n - 1;
  for (; left >= 258; left -= 258) {
    code(0xc5, 8);  // length 258 (code 285)
    code(0, 5);     // distance 1
  }
  for (; left; --left) literal(uint8_t(c));
  code(0, 7);
  if (bits) put(0, 8 - bits);
  const uint64_t a = (1 + uint64_t(n) * uint8_t(c)) % 65521;
  const uint64_t b = (n % 65521 + uint8_t(c) * ((uint64_t(n) * (n + 1) / 2) % 65521)) % 65521;
  const uint32_t adler = uint32_t(b << 16 | a);
  for (int sh = 24; sh >= 0; sh -= 8) out.push_back(char((adler >> sh) & 0xff));
  return out;
}

// The dynamic-Huffman zlib stream of twelve lines of page content (Python's zlib, level 9).
const char* kDynamicZlib =
    "78dab5d4bd0e82301486e1ddabf8465db42db48023894e8ebd018482805004f1efea352e6d9c3dc9d9cef02c6fbe5463b3e7e01cba4424"
    "3ec7a00b2c0f756fc0614b64c86d378c669a4c8121abcc16d793c165aef316c7d1de7b94f68166ee8609f666c6effb9cbd9e286cb55e41"
    "37d8e945fa0b31e5204108a9443828a084a2d8412125a44207494a487a31284a28f062882821e1c5105342cc8b21218464e2c5c019a514"
    "fbd340b90d527939f07f8ec31b55208a51";

// A 160 x 144 baseline JPEG (a color gradient).
const char* kJpeg =
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDABsSFBcUERsXFhceHBsgKEIrKCUlKFE6PTBCYFVlZF9VXVtqeJmBanGQc1tdhbWGkJ6jq62rZ4C8yb"
    "qmx5moq6T/2wBDARweHigjKE4rK06kbl1upKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKSkpKT/wAARCACQ"
    "AKADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhBy"
    "JxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKT"
    "lJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAA"
    "AAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRom"
    "JygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExc"
    "bHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwDnglOCVKEp4ShMmMyIJTwlSBKeEqkzaMyIJTwlShKcEqkzaMyM"
    "JTglShKeEqkzaMyIJTwlSBKeEq0zaMyrdJ/o7fh/OqASta6T/R2/D+dUQldVJ6Hn42f7xen+ZEEp4SpAlPCVumc8ZkQSkfjgdalfjgdaaErgxO"
    "Lt7kDpg+rIglPCVIEp4SvNTOmMyIJTwlShKcEq0zaMyoEpwSpQlPCU0z52MyIJTwlSBKeEqkzaMyIJTwlShKcEqkzaMyMJTglShKeEqkzaMyIJ"
    "TwlSBKeEq0zaMyrdJ/o7fh/OqASta6T/AEdvw/nVEJXVSeh52Nn+8Xp/mRBKR+OB1qV+OBTAlcmJxdvcgZwfVkYSnBKlCU8JXnJnTGZEEp4SpA"
    "lPCVSZtGZEEp4SpQlOCVaZtGZUCU4JUoSnhKaZ85GZEEp4SpAlPCVSZvGZEEp4SpQlOCVSZtGZGEpwSpQlPCVSZtGZEEp4SpAlPCVaZtGZVuk/"
    "0dvw/nWY/HA61rXvFu4HXj+dZgSuepi7JwgcOLf7xN9v8yIJTwlShKcErjTMozIwlOCVKEp4SqTN4zIglPCVIEp4SqTNozIglPCVKEpwSrTNoz"
    "OdGsf9O3/j/wD9anjWP+nb/wAf/wDrVmhKeEr01Rp9jjjRpdjSGsf9O3/j/wD9anDWP+nb/wAf/wDrVnBKcEqlRp9jaNGl2NIax/07f+P/AP1q"
    "eNY/6dv/AB//AOtWaEp4SqVGn2No0aXb8zRGsf8ATt/4/wD/AFqeNY/6dv8Ax/8A+tWaEp4SrVGn2No0aXb8zSGsf9O3/j//ANamvrmOBb8/7/"
    "8A9as5+OB1poSuDEzpr3II6YYelu1+ZcutY/0dv9G9P4/f6VQGsf8ATt/4/wD/AFqLpP8AR2/D+dUAlctKjTtscWNo0vaLTp5+ZpDWP+nb/wAf"
    "/wDrU8ax/wBO3/j/AP8AWrNCU8JW6o0+xzxo0u35miNY/wCnb/x//wCtTxrH/Tt/4/8A/WrNCU8JVKjT7G0aNLt+ZpDWP+nb/wAf/wDrU4ax/w"
    "BO3/j/AP8AWrOCU4JVqjT7G0aNLsaQ1j/p2/8AH/8A61PGsf8ATt/4/wD/AFqzQlPCVSo0+xtGjS7FMJTwlSBKeErdM8SMyIJTwlShKcEqkzeM"
    "yMJTglShKeEqkzaMyIJSPxwOtSvxwOtMCVwYnF29yB0wfVkYSnBKlCU8JXnJnTGZUuk/0dvw/nVEJWtdJ/o7fh/OqASuqk9DzsbP94vT/MjCU4"
    "JUoSnhK3TOeMyIJTwlSBKeEqkzeMyIJTwlShKcEq0zaMyMJTglShKeEqkzaMymEp4SpAlPCU0z5yMyIJTwlShKcEqkzaMyMJSPxwOtSPxwOtNC"
    "VwYnF29yB0wfciCU8JUoSnBK85M6YzIwlOCVKEp4SqTNozKl0n+jt+H86ohK1rpP9Hb8P51QCV1UnoefjZ/vF6f5kYSnBKlCU8JW6ZzxmRBKeE"
    "qQJTwlUmbRmRBKeEqUJTglWmbRmRhKcEqUJTwlUmbRmZouLb/nvF/32KeLi2/57xf99iudCU8JXcsMu550cLHudELi2/57xf8AfYpHu7YcC4iz"
    "/viucfjgdaaErhxLS9yDOmGEjvc6IXFt/wA94v8AvsU8XFt/z3i/77Fc6Ep4SvNWGXc6Y4WPc6IXFt/z3i/77FOFxbf894v++xXOhKeEq1hl3N"
    "o4WPc6IXFt/wA94v8AvsU8XFt/z3i/77Fc6EpwSqWGXc2jhY9zduri2+zt+/i7fxj1qgLi2/57xf8AfYrOuk/0dvw/nVEJXVSwytuefjcLH2i1"
    "6f5nRC4tv+e8X/fYp4uLb/nvF/32K50JTglbrDLuc8cLHudELi2/57xf99ini4tv+e8X/fYrnQlPCVSwy7m0cLHudELi2/57xf8AfYpwuLb/AJ"
    "7xf99iudCU8JVLDLubRwse50QuLb/nvF/32KR7u2HAuIs/74rnX44HWmhK4MS0vcgzphhI73IwlI/HA61K/HA600JXZicXb3IHlQfVkQSnhKlC"
    "U4JXnJnTGZEEp4SpQlPCVSZtGZEEpwSpQlPCVSZtGZEEp4SpQlOCVaZtGZVuk/0dvw/nVAJWtdJ/o7fh/OqISuqk9Dz8bP8AeL0/zIglPCVKEp"
    "wStkznjMiCU8JUoSnhKtM2jMiCUj8cDrUj8cDrTQlcGJxdvcgdMH1ZEEp4SpQlPCV5yZ0xmUwlOCVKEp4SmmfOxmRBKeEqUJTglUmbRmRBKeEq"
    "UJTwlUmbRmRBKcEqUJTwlUmbRmRBKeEqUJTglWmbRmVbpP8AR2/D+dUAla10n+jt+H86ohK6qT0POxs/3i9P8yIJTwlShKcErZMwjMiCUj8cDr"
    "Ur8cDrTQlcOJxdvcgdMH1ZEEp4SpQlOCV5qZ0xmRBKeEqUJTwlWmbRmf/Z";

// ---- ZIP files ----------------------------------------------------------------------------------------------------

struct ZipWriter {
  std::string data, central;
  int count = 0;
  void u16(std::string* s, uint32_t v) { s->push_back(char(v & 0xff)), s->push_back(char((v >> 8) & 0xff)); }
  void u32(std::string* s, uint32_t v) { u16(s, v & 0xffff), u16(s, v >> 16); }
  void add(const std::string& name, const std::string& content, bool deflate = true, uint32_t claimed = 0) {
    const std::string packed = deflate ? deflate_literals(content) : content;
    const uint32_t crc = crc32(reinterpret_cast<const uint8_t*>(content.data()), content.size());
    const uint32_t size = claimed ? claimed : uint32_t(content.size());
    const uint32_t offset = uint32_t(data.size());
    u32(&data, 0x04034b50), u16(&data, 20), u16(&data, 0), u16(&data, deflate ? 8 : 0), u32(&data, 0);
    u32(&data, crc), u32(&data, uint32_t(packed.size())), u32(&data, size), u16(&data, uint32_t(name.size()));
    u16(&data, 0);
    data += name + packed;
    u32(&central, 0x02014b50), u16(&central, 20), u16(&central, 20), u16(&central, 0), u16(&central, deflate ? 8 : 0);
    u32(&central, 0), u32(&central, crc), u32(&central, uint32_t(packed.size())), u32(&central, size);
    u16(&central, uint32_t(name.size())), u16(&central, 0), u16(&central, 0), u16(&central, 0), u16(&central, 0);
    u32(&central, 0), u32(&central, offset);
    central += name;
    ++count;
  }
  std::string finish() {
    std::string out = data + central;
    u32(&out, 0x06054b50), u16(&out, 0), u16(&out, 0), u16(&out, uint32_t(count)), u16(&out, uint32_t(count));
    u32(&out, uint32_t(central.size())), u32(&out, uint32_t(data.size())), u16(&out, 0);
    return out;
  }
};

const char* kWordNs = "xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"";

std::string docx() {
  ZipWriter z;
  z.add("[Content_Types].xml", "<?xml version=\"1.0\"?><Types/>");
  z.add("word/document.xml",
        std::string("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><w:document ") + kWordNs +
            "><w:body>"
            "<w:p><w:pPr><w:tabs><w:tab w:val=\"left\" w:pos=\"720\"/></w:tabs></w:pPr>"
            "<w:r><w:t>Quarterly </w:t></w:r><w:r><w:t xml:space=\"preserve\">report &amp; notes</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Tab</w:t><w:tab/><w:t>bed</w:t><w:br/><w:t>broken</w:t></w:r></w:p>"
            "<w:p><w:del><w:r><w:delText>deleted words</w:delText></w:r></w:del><w:r><w:t>kept</w:t></w:r></w:p>"
            "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Name</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Qty</w:t></w:r></w:p>"
            "</w:tc></w:tr><w:tr><w:tc><w:p><w:r><w:t>Apples</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>3</w:t>"
            "</w:r></w:p></w:tc></w:tr></w:tbl>"
            "<w:p><w:r><w:t>The end &#8212; &#x263A;</w:t></w:r></w:p>"
            "</w:body></w:document>");
  return z.finish();
}

std::string pptx() {
  ZipWriter z;
  const std::string a = "xmlns:a=\"http://schemas.openxmlformats.org/drawingml/2006/main\" "
                        "xmlns:p=\"http://schemas.openxmlformats.org/presentationml/2006/main\" "
                        "xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\"";
  z.add("_rels/.rels",
        "<Relationships><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/"
        "relationships/officeDocument\" Target=\"ppt/presentation.xml\"/></Relationships>");
  // The presentation's order is slide2.xml, then slide1.xml.
  z.add("ppt/presentation.xml", "<p:presentation " + a +
                                    "><p:sldIdLst><p:sldId id=\"256\" r:id=\"rId7\"/><p:sldId id=\"257\" r:id=\"rId3\"/>"
                                    "</p:sldIdLst></p:presentation>");
  z.add("ppt/_rels/presentation.xml.rels",
        "<Relationships><Relationship Id=\"rId3\" Type=\"slide\" Target=\"slides/slide1.xml\"/>"
        "<Relationship Id=\"rId7\" Type=\"slide\" Target=\"/ppt/slides/slide2.xml\"/></Relationships>");
  z.add("ppt/slides/slide2.xml",
        "<p:sld " + a +
            "><p:cSld><p:spTree><p:sp><p:txBody><a:p><a:pPr><a:tabLst><a:tab pos=\"1\"/></a:tabLst></a:pPr>"
            "<a:r><a:t>Opening title</a:t></a:r></a:p><a:p><a:r><a:t>First</a:t></a:r><a:br/><a:r><a:t>point"
            "</a:t></a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>");
  z.add("ppt/slides/slide1.xml",
        "<p:sld " + a +
            "><p:cSld><p:spTree><p:graphicFrame><a:graphic><a:graphicData><a:tbl><a:tr><a:tc><a:txBody><a:p><a:r>"
            "<a:t>Q1</a:t></a:r></a:p></a:txBody></a:tc><a:tc><a:txBody><a:p><a:r><a:t>Q2</a:t></a:r></a:p>"
            "</a:txBody></a:tc></a:tr></a:tbl></a:graphicData></a:graphic></p:graphicFrame></p:spTree></p:cSld>"
            "</p:sld>");
  return z.finish();
}

std::string xlsx() {
  ZipWriter z;
  z.add("xl/workbook.xml",
        "<workbook xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\"><sheets>"
        "<sheet name=\"Sales\" sheetId=\"1\" r:id=\"rId1\"/><sheet name=\"Notes &amp; more\" sheetId=\"2\" "
        "r:id=\"rId2\"/></sheets></workbook>");
  z.add("xl/_rels/workbook.xml.rels",
        "<Relationships><Relationship Id=\"rId1\" Type=\"worksheet\" Target=\"worksheets/sheet1.xml\"/>"
        "<Relationship Id=\"rId2\" Type=\"worksheet\" Target=\"worksheets/sheet2.xml\"/>"
        "<Relationship Id=\"rId3\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
        "sharedStrings\" Target=\"sharedStrings.xml\"/></Relationships>");
  z.add("xl/sharedStrings.xml",
        "<sst><si><t>Region</t></si><si><t>Total</t></si><si><r><t>No</t></r><r><t>rth</t></r>"
        "<rPh><t>ignored</t></rPh></si></sst>");
  z.add("xl/worksheets/sheet1.xml",
        "<worksheet><sheetData><row r=\"1\"><c r=\"A1\" t=\"s\"><v>0</v></c><c r=\"B1\" t=\"s\"><v>1</v></c></row>"
        "<row r=\"2\"><c r=\"A2\" t=\"s\"><v>2</v></c><c r=\"B2\"><f>SUM(C2:D2)</f><v>42.5</v></c>"
        "<c r=\"D2\" t=\"b\"><v>1</v></c></row></sheetData></worksheet>");
  z.add("xl/worksheets/sheet2.xml",
        "<worksheet><sheetData><row r=\"3\"><c r=\"B3\" t=\"inlineStr\"><is><t>inline note</t></is></c></row>"
        "</sheetData></worksheet>");
  return z.finish();
}

// ---- PDF files ----------------------------------------------------------------------------------------------------

struct PdfWriter {
  std::vector<std::string> objects;  // object N is objects[N - 1]
  int add(const std::string& body) {
    objects.push_back(body);
    return int(objects.size());
  }
  void set(int n, const std::string& body) { objects[size_t(n - 1)] = body; }
  static std::string stream(const std::string& dict, const std::string& data) {
    return "<< /Length " + std::to_string(data.size()) + " " + dict + " >>\nstream\n" + data + "\nendstream";
  }
  // shift: added to every offset in the table (a damaged cross-reference).
  std::string finish(int root, const std::string& trailer_extra = "", long shift = 0) const {
    std::string out = "%PDF-1.7\n%\xe2\xe3\xcf\xd3\n";
    std::vector<size_t> at;
    for (size_t i = 0; i < objects.size(); ++i) {
      at.push_back(out.size());
      out += std::to_string(i + 1) + " 0 obj\n" + objects[i] + "\nendobj\n";
    }
    const size_t xref = out.size();
    out += "xref\n0 " + std::to_string(objects.size() + 1) + "\n0000000000 65535 f \n";
    for (const size_t a : at) {
      char line[32];
      std::snprintf(line, sizeof line, "%010ld 00000 n \n", long(a) + shift);
      out += line;
    }
    out += "trailer\n<< /Size " + std::to_string(objects.size() + 1) + " /Root " + std::to_string(root) + " 0 R " +
           trailer_extra + " >>\nstartxref\n" + std::to_string(xref) + "\n%%EOF\n";
    return out;
  }
};

// A document of pages, each drawing `contents[k]` with Helvetica as /F1 (and `fonts` more resources).
std::string pdf_of(const std::vector<std::string>& contents, const std::string& fonts = "",
                   const std::vector<std::string>& extra = {}, const std::string& trailer = "", long shift = 0,
                   const std::string& xobjects = "", bool compress = false) {
  PdfWriter w;
  const int catalog = w.add("<< /Type /Catalog /Pages 2 0 R >>");
  w.add("");  // the page tree, below
  const int helvetica = w.add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>");
  for (const auto& e : extra) w.add(e);
  std::string kids;
  for (const auto& c : contents) {
    const int stream = w.add(compress ? PdfWriter::stream("/Filter /FlateDecode", zlib_literals(c))
                                      : PdfWriter::stream("", c));
    const int page = w.add("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 " +
                           std::to_string(helvetica) + " 0 R " + fonts + " >> " + xobjects + " >> /Contents " +
                           std::to_string(stream) + " 0 R >>");
    kids += std::to_string(page) + " 0 R ";
  }
  w.set(2, "<< /Type /Pages /Kids [" + kids + "] /Count " + std::to_string(contents.size()) + " >>");
  return w.finish(catalog, trailer, shift);
}

struct Read {
  bool ok = false;
  std::string text, err;
  int images = 0;
  std::vector<interfaces::ContentPart> parts;
};

Read read(const std::string& file, const std::string& media, const std::string& name = "", bool vision = false,
          const std::string& pages = "") {
  Input in;
  in.bytes = bytes(file);
  in.media_type = media;
  in.name = name;
  in.pages = pages;
  Options opt;
  opt.vision = vision;
  Read r;
  r.ok = to_parts(in, opt, &r.parts, &r.err);
  for (const auto& p : r.parts) {
    if (p.kind == interfaces::ContentPart::kImage) ++r.images;
    else r.text += p.text;
  }
  return r;
}

void test_inflate() {
  const std::string text = "stored, fixed and dynamic blocks all give the same bytes back";
  std::vector<uint8_t> out;
  const std::string fixed = zlib_literals(text);
  check(inflate(reinterpret_cast<const uint8_t*>(fixed.data()), fixed.size(), true, 1 << 20, &out) == Inflated::kOk &&
            std::string(out.begin(), out.end()) == text,
        "a fixed-Huffman zlib stream inflates");
  std::string stored = "\x78\x01\x01";
  stored += char(text.size()), stored += '\0', stored += char(~text.size()), stored += '\xff', stored += text;
  out.clear();
  check(inflate(reinterpret_cast<const uint8_t*>(stored.data()), stored.size(), true, 1 << 20, &out) == Inflated::kOk &&
            std::string(out.begin(), out.end()) == text,
        "a stored block inflates");
  const std::string dynamic = unhex(kDynamicZlib);
  out.clear();
  check(inflate(reinterpret_cast<const uint8_t*>(dynamic.data()), dynamic.size(), true, 1 << 20, &out) ==
                Inflated::kOk &&
            out.size() == 1263 && has(std::string(out.begin(), out.end()), "Line 12 of a compressed page"),
        "a dynamic-Huffman stream with back-references inflates (" + std::to_string(out.size()) + " bytes)");
  out.clear();
  check(inflate(reinterpret_cast<const uint8_t*>(dynamic.data()), dynamic.size(), true, 100, &out) ==
                Inflated::kLimit && out.size() == 100,
        "a stream past its limit stops at the limit");
  out.clear();
  check(inflate(reinterpret_cast<const uint8_t*>(fixed.data()), fixed.size() / 2, true, 1 << 20, &out) ==
                Inflated::kTruncated && !out.empty() && text.starts_with(std::string(out.begin(), out.end())),
        "a cut-off stream gives what it held");
  const std::string bad = "\x78\x01\x07";
  out.clear();
  check(inflate(reinterpret_cast<const uint8_t*>(bad.data()), bad.size(), true, 100, &out) == Inflated::kCorrupt,
        "an invalid block type is corrupt");
  check(crc32(reinterpret_cast<const uint8_t*>("123456789"), 9) == 0xcbf43926u, "CRC-32 check value");
  auto ref_crc32 = [](const uint8_t* p, size_t n) {
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; ++i) {
      c ^= p[i];
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xedb88320u ^ (c >> 1) : c >> 1;
    }
    return c ^ 0xffffffffu;
  };
  uint8_t sample[35];
  for (size_t i = 0; i < sizeof sample; ++i) sample[i] = uint8_t(i * 37u + 13u);
  bool crc_ok = true;
  for (size_t off = 0; off < 4; ++off)
    for (size_t len = 0; len <= 31; ++len) crc_ok = crc_ok && crc32(sample + off, len) == ref_crc32(sample + off, len);
  check(crc_ok, "CRC-32 slice-by-4 matches bitwise reference across offsets and tail lengths");
}

void test_zip() {
  ZipWriter z;
  z.add("a.txt", "stored member", false);
  z.add("Dir/B.xml", "<x>deflated member</x>");
  const std::string file = z.finish();
  Zip zip;
  std::string err, out;
  Budget budget;
  check(zip.open(reinterpret_cast<const uint8_t*>(file.data()), file.size(), &err) && zip.has("dir/b.xml") &&
            zip.read("a.txt", &out, &budget, &err) && out == "stored member" &&
            zip.read("dir/b.xml", &out, &budget, &err) && out == "stored member<x>deflated member</x>",
        "ZIP members, stored and deflated, by name in any case " + err);
  ZipWriter bomb;
  bomb.add("word/document.xml", std::string(64, 'x'), true, 200u << 20);
  const std::string bomb_file = bomb.finish();
  Zip b;
  budget = Budget{};
  check(b.open(reinterpret_cast<const uint8_t*>(bomb_file.data()), bomb_file.size(), &err) &&
            !b.read("word/document.xml", &out, &budget, &err) && budget.hit == Budget::kExpand && has(err, "64 MiB"),
        "a member claiming 200 MiB is refused before it is inflated: " + err);
  ZipWriter ratio;
  ratio.add("x.xml", std::string(64, 'x'), true, 8u << 20);
  const std::string ratio_file = ratio.finish();
  Zip r;
  check(r.open(reinterpret_cast<const uint8_t*>(ratio_file.data()), ratio_file.size(), &err) &&
            !r.read("x.xml", &out, (budget = Budget{}, &budget), &err) && budget.hit == Budget::kExpand &&
            has(err, "zip bomb"),
        "a member expanding thousands of times its size is a zip bomb: " + err);
  std::string damaged = file;
  damaged[30 + 5 + 2] ^= 0x20;  // the stored member's bytes
  Zip d;
  check(d.open(reinterpret_cast<const uint8_t*>(damaged.data()), damaged.size(), &err) &&
            !d.read("a.txt", &out, (budget = Budget{}, &budget), &err) && budget.ok() && has(err, "CRC"),
        "a damaged member fails its CRC: " + err);
  const Read docx_bomb = read(bomb_file, "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                              "bomb.docx");
  check(!docx_bomb.ok && has(docx_bomb.err, "document \"bomb.docx\"") && has(docx_bomb.err, "64 MiB"),
        "a zip-bomb .docx is refused naming the document: " + docx_bomb.err);
}

void test_office() {
  const Read d = read(docx(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "q.docx");
  check(d.ok && d.text == "<document name=\"q.docx\">\nQuarterly report & notes\nTab\tbed\nbroken\nkept\n"
                          "Name | Qty\nApples | 3\n\nThe end \xe2\x80\x94 \xe2\x98\xba\n</document>\n",
        "a .docx: paragraphs, tabs and breaks, deleted text left out, a table's rows with ' | ' (" + d.text + d.err + ")");
  const Read p = read(pptx(), "", "deck.pptx");
  check(p.ok && p.text == "<document name=\"deck.pptx\" slides=\"2\">\n[slide 1]\nOpening title\nFirst\npoint\n\n"
                          "[slide 2]\nQ1 | Q2\n</document>\n",
        "a .pptx: slides in the presentation's order, tab stops not text (" + p.text + p.err + ")");
  const Read p2 = read(pptx(), "", "deck.pptx", false, "2");
  check(p2.ok && has(p2.text, "slides=\"2\" selected=\"2\"") && !has(p2.text, "[slide 1]") && has(p2.text, "[slide 2]"),
        "a .pptx slide range");
  const Read x = read(xlsx(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "book.xlsx");
  check(x.ok && x.text == "<document name=\"book.xlsx\" sheets=\"2\">\n[sheet Sales]\nRegion | Total\nNorth | 42.5 |  | "
                          "TRUE\n\n[sheet Notes &amp; more]\n | inline note\n</document>\n",
        "an .xlsx: sheets by name, shared and inline strings, cached formula values, booleans (" + x.text + x.err + ")");
  {
    // Out-of-order columns, entity-escaped attributes, and a duplicate empty cell must not clobber a populated cell.
    ZipWriter z;
    z.add("xl/workbook.xml",
          "<workbook xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\">"
          "<sheets><sheet name=\"Edge\" sheetId=\"1\" r:id=\"rId1\"/></sheets></workbook>");
    z.add("xl/_rels/workbook.xml.rels",
          "<Relationships><Relationship Id=\"rId1\" Type=\"sheet\" Target=\"worksheets/sheet1.xml\"/></Relationships>");
    z.add("xl/sharedStrings.xml", "<sst><si><t>alpha</t></si><si><t>beta</t></si></sst>");
    z.add("xl/worksheets/sheet1.xml",
          "<worksheet><sheetData>"
          "<row r=\"1\"><c r=\"C1\" t=\"&#115;\"><v>1</v></c><c r=\"A1\" t=\"s\"><v>0</v></c>"
          "<c r=\"C1\" t=\"inlineStr\"><is><t>   </t></is></c></row>"
          "<row r=\"2\"><c r=\"B2\"><v>9</v></c></row>"
          "</sheetData></worksheet>");
    const Read ex = read(z.finish(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "edge.xlsx");
    check(ex.ok && ex.text == "<document name=\"edge.xlsx\" sheets=\"1\">\n[sheet Edge]\nalpha |  | beta\n | 9\n</document>\n",
          "an .xlsx with out-of-order columns, entity attrs, and duplicate empty cell (" + ex.text + ex.err + ")");
  }
  const Read legacy = read("\xd0\xcf\x11\xe0", "application/msword", "old.doc");
  check(!legacy.ok && has(legacy.err, "legacy binary Office"), "a .doc is refused: " + legacy.err);
}

std::string page_text(int k) {
  return "BT /F1 12 Tf 72 720 Td (Page " + std::to_string(k) + " body text.) Tj ET";
}

void test_pdf() {
  const std::string content =
      "BT /F1 12 Tf 14 TL 72 720 Td (Hello, PDF world.) Tj T* [(Kerned) -250 (words) 30 (!)] TJ "
      "0 -14 Td (caf\\351 \\223quoted\\224) Tj (Second) ' 2 0 (Third) \" ET "
      "BT /F2 12 Tf 72 600 Td (AB) Tj ET "
      "BT /F3 12 Tf 72 580 Td <00010002> Tj <001000110012> Tj ET";
  const std::string cmap =
      "/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def 1 begincodespacerange <0000> "
      "<FFFF> endcodespacerange 2 beginbfchar <0001> <65E5> <0002> <672C> endbfchar 1 beginbfrange <0010> <0012> "
      "<0410> endbfrange endcmap CMapName currentdict /CMap defineresource pop end end";
  // Objects 4 to 7: the font with /Differences, the Type0 font, its CIDFont and its ToUnicode map.
  const std::vector<std::string> fonts = {
      "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman /Encoding << /Type /Encoding /BaseEncoding "
      "/WinAnsiEncoding /Differences [65 /eacute /f_i] >> >>",
      "<< /Type /Font /Subtype /Type0 /BaseFont /Noto /Encoding /Identity-H /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>",
      "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Noto /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) "
      "/Supplement 0 >> /DW 1000 >>",
      PdfWriter::stream("", cmap)};
  const std::string file = pdf_of({content}, "/F2 4 0 R /F3 5 0 R", fonts);
  const Read r = read(file, "application/pdf", "notes.pdf");
  check(r.ok && r.text == "<document name=\"notes.pdf\" pages=\"1\">\n[page 1]\nHello, PDF world.\nKerned words!\n"
                          "caf\xc3\xa9 \xe2\x80\x9cquoted\xe2\x80\x9d\nSecond\nThird\n\xc3\xa9" "fi\n"
                          "\xe6\x97\xa5\xe6\x9c\xac\xd0\x90\xd0\x91\xd0\x92\n</document>\n",
        "a PDF: lines and spaces from positions, WinAnsi, /Differences with a ligature, ToUnicode (" + r.text + r.err + ")");
  const Read flate = read(pdf_of({content}, "/F2 4 0 R /F3 5 0 R", fonts, "", 0, "", true), "application/pdf");
  check(flate.ok && flate.text == "<document pages=\"1\">" + r.text.substr(r.text.find('\n')),
        "the same page through FlateDecode gives the same text");
  // Twelve lines through a dynamic-Huffman Flate stream.
  {
    PdfWriter w;
    w.add("<< /Type /Catalog /Pages 2 0 R >>");
    w.add("<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    w.add("<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>");
    w.add(PdfWriter::stream("/Filter /FlateDecode", unhex(kDynamicZlib)));
    w.add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    const Read d = read(w.finish(1), "application/pdf");
    check(d.ok && has(d.text, "[page 1]\nLine 1 of a compressed page: the quick brown fox jumps over the lazy dog.\n"
                              "Line 2 of") && has(d.text, "Line 12 of a compressed page"),
          "a dynamic-Huffman Flate page (" + d.text.substr(0, 200) + d.err + ")");
    // Its stream cut in half: the lines before the cut.
    w.set(4, PdfWriter::stream("/Filter /FlateDecode", unhex(kDynamicZlib).substr(0, 130)));
    const Read cut = read(w.finish(1), "application/pdf");
    check(cut.ok && has(cut.text, "Line 1 of a compressed page") && !has(cut.text, "Line 12"),
          "a cut-off Flate stream gives the text before the cut");
    Budget budget;
    budget.expand = 100;
    Body body;
    std::string err;
    const std::string small = w.finish(1);
    w.set(4, PdfWriter::stream("/Filter /FlateDecode", unhex(kDynamicZlib)));
    const std::string whole = w.finish(1);
    check(!read_pdf(reinterpret_cast<const uint8_t*>(whole.data()), whole.size(), "", {}, &budget, &body, &err) &&
              budget.hit == Budget::kExpand,
          "a page expanding past the budget is refused: " + err);
  }
  // Pages: a range, refusals, and the most read at once.
  const std::string four = pdf_of({page_text(1), page_text(2), page_text(3), page_text(4)});
  const Read some = read(four, "application/pdf", "r.pdf", false, "1-2,4");
  check(some.ok && has(some.text, "pages=\"4\" selected=\"1-2,4\"") && has(some.text, "[page 1]\nPage 1 body text.") &&
            has(some.text, "[page 2]") && !has(some.text, "[page 3]") && has(some.text, "[page 4]\nPage 4 body text."),
        "pages \"1-2,4\" of four (" + some.text + some.err + ")");
  for (const char* bad : {"0-1", "3-2", "x", "1,,2", "5"}) {
    const Read r2 = read(four, "application/pdf", "r.pdf", false, bad);
    check(!r2.ok && has(r2.err, "document \"r.pdf\""), std::string("pages \"") + bad + "\" is refused: " + r2.err);
  }
  {
    // Pages past kMaxPages: a tree of 601 leaves (one page object named 601 times).
    std::string kids;
    for (int k = 0; k < 601; ++k) kids += "3 0 R ";
    PdfWriter w;
    w.add("<< /Type /Catalog /Pages 2 0 R >>");
    w.add("<< /Type /Pages /Kids [" + kids + "] /Count 601 >>");
    w.add("<< /Type /Page /Parent 2 0 R >>");
    const Read many = read(w.finish(1), "application/pdf", "many.pdf");
    check(!many.ok && has(many.err, "601 pages; at most 600"), "more pages than are read at once are refused: " +
                                                                   many.err);
    // A step budget run out: the document is too complex to read.
    Budget little;
    little.work = 50;
    Body body;
    std::string err;
    check(!read_pdf(reinterpret_cast<const uint8_t*>(four.data()), four.size(), "", {}, &little, &body, &err) &&
              little.hit == Budget::kWork,
          "a document needing more steps than its budget is refused");
  }
  // Damaged cross-reference: every offset wrong, and startxref pointing nowhere.
  const Read shifted = read(pdf_of({page_text(1)}, "", {}, "", 7), "application/pdf");
  check(shifted.ok && has(shifted.text, "Page 1 body text."), "a damaged cross-reference is rebuilt " + shifted.err);
  std::string nowhere = pdf_of({page_text(1)});
  nowhere.replace(nowhere.rfind("startxref\n") + 10, 3, "999");
  const Read rebuilt = read(nowhere, "application/pdf");
  check(rebuilt.ok && has(rebuilt.text, "Page 1 body text."), "a startxref pointing nowhere is rebuilt " + rebuilt.err);
  const Read encrypted = read(pdf_of({page_text(1)}, "", {}, "/Encrypt 9 0 R"), "application/pdf", "secret.pdf");
  check(!encrypted.ok && has(encrypted.err, "document \"secret.pdf\"") && has(encrypted.err, "encrypted"),
        "an encrypted PDF is refused: " + encrypted.err);
  const Read garbage = read("%PDF-1.4\n garbage without objects", "application/pdf", "g.pdf");
  check(!garbage.ok && has(garbage.err, "g.pdf"), "a PDF with no objects is refused: " + garbage.err);
  const Read not_pdf = read("plain words", "application/pdf", "n.pdf");
  check(!not_pdf.ok && has(not_pdf.err, "%PDF-"), "bytes without a PDF header are refused: " + not_pdf.err);
}

// A cross-reference stream (PNG Up predictor) and an object stream holding the catalog, the page tree, the page and
// the font.
std::string streams_pdf() {
  const std::string content = "BT /F1 12 Tf 72 700 Td (From an object stream.) Tj ET";
  std::vector<std::string> inner = {"<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
                                    "<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
                                    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"};
  std::string header, body;
  for (size_t i = 0; i < inner.size(); ++i) {
    header += std::to_string(i + 1) + " " + std::to_string(body.size()) + " ";
    body += inner[i] + "\n";
  }
  std::string out = "%PDF-1.5\n";
  const size_t at5 = out.size();
  out += "5 0 obj\n" + PdfWriter::stream("", content) + "\nendobj\n";
  const size_t at6 = out.size();
  out += "6 0 obj\n" + PdfWriter::stream("/Type /ObjStm /N 4 /First " + std::to_string(header.size()), header + body) +
         "\nendobj\n";
  const size_t at7 = out.size();
  // Rows of /W [1 2 2]: type, offset or object stream, generation or index; then the PNG Up predictor.
  std::vector<std::array<uint8_t, 5>> rows = {{0, 0, 0, 0xff, 0xff}};
  for (uint8_t k = 0; k < 4; ++k) rows.push_back({2, 0, 6, 0, k});
  for (const size_t a : {at5, at6, at7}) rows.push_back({1, uint8_t(a >> 8), uint8_t(a), 0, 0});
  std::string predicted;
  std::array<uint8_t, 5> prev{};
  for (const auto& r : rows) {
    predicted.push_back(2);
    for (size_t k = 0; k < 5; ++k) predicted.push_back(char(uint8_t(r[k] - prev[k])));
    prev = r;
  }
  out += "7 0 obj\n" +
         PdfWriter::stream("/Type /XRef /Size 8 /Root 1 0 R /W [1 2 2] /Index [0 8] /Filter /FlateDecode "
                           "/DecodeParms << /Predictor 12 /Columns 5 >>",
                           zlib_literals(predicted)) +
         "\nendobj\nstartxref\n" + std::to_string(at7) + "\n%%EOF\n";
  return out;
}

void test_pdf_streams() {
  const Read r = read(streams_pdf(), "application/pdf", "", false);
  check(r.ok && has(r.text, "[page 1]\nFrom an object stream."),
        "a cross-reference stream with a PNG predictor, and objects in an object stream (" + r.text + r.err + ")");
  // Exercise all five PNG predictors (0..4) with multi-byte bpp (Colors=3, Columns=5 -> row=15, bpp=3) and TIFF predictor 2.
  {
    std::string raw = "BT /F1 12 Tf 72 720 Td (PNG+TIFF predictor check!) Tj ET";
    raw.resize(5 * 15, ' ');  // 5 rows x 15 bytes (one row per PNG filter type 0..4)
    auto paeth = [](int a, int b, int c) {
      const int pa = std::abs(b - c), pb = std::abs(a - c), pc = std::abs(a + b - 2 * c);
      return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
    };
    std::string png_encoded;
    for (int row_i = 0; row_i < 5; ++row_i) {
      const uint8_t type = uint8_t(row_i);
      png_encoded.push_back(char(type));
      for (int x = 0; x < 15; ++x) {
        const uint8_t cur = uint8_t(raw[size_t(row_i * 15 + x)]);
        const int left = x >= 3 ? uint8_t(raw[size_t(row_i * 15 + x - 3)]) : 0;
        const int up = row_i > 0 ? uint8_t(raw[size_t((row_i - 1) * 15 + x)]) : 0;
        const int corner = (row_i > 0 && x >= 3) ? uint8_t(raw[size_t((row_i - 1) * 15 + x - 3)]) : 0;
        int pred = 0;
        if (type == 1) pred = left;
        else if (type == 2) pred = up;
        else if (type == 3) pred = (left + up) / 2;
        else if (type == 4) pred = paeth(left, up, corner);
        png_encoded.push_back(char(uint8_t(cur - pred)));
      }
    }
    std::string tiff_encoded = raw;
    for (int row_i = 0; row_i < 5; ++row_i)
      for (int x = 14; x >= 3; --x)
        tiff_encoded[size_t(row_i * 15 + x)] =
            char(uint8_t(raw[size_t(row_i * 15 + x)]) - uint8_t(raw[size_t(row_i * 15 + x - 3)]));
    auto test_pred = [&](const char* parms, const std::string& encoded, const char* label) {
      PdfWriter w;
      w.add("<< /Type /Catalog /Pages 2 0 R >>");
      w.add("<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
      w.add("<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>");
      w.add(PdfWriter::stream(std::string("/Filter /FlateDecode /DecodeParms << ") + parms + " >>",
                              zlib_literals(encoded)));
      w.add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
      const Read pr = read(w.finish(1), "application/pdf");
      check(pr.ok && has(pr.text, "PNG+TIFF predictor check!"), std::string(label) + ": " + pr.text + pr.err);
    };
    test_pred("/Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns 5", png_encoded,
              "PDF PNG predictors 0..4 with bpp=3");
    test_pred("/Predictor 2 /Colors 3 /BitsPerComponent 8 /Columns 5", tiff_encoded,
              "PDF TIFF predictor 2 with bpp=3");
  }
}

// Page 1 a JPEG scan; page 2 a little text over a raw RGB image.
std::string scan_pdf(const std::string& jpeg) {
  PdfWriter w;
  w.add("<< /Type /Catalog /Pages 2 0 R >>");
  w.add("<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>");
  w.add("<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Im1 5 0 R >> >> /Contents 4 0 R >>");
  w.add(PdfWriter::stream("", "q 400 0 0 360 100 100 cm /Im1 Do Q"));
  w.add(PdfWriter::stream("/Type /XObject /Subtype /Image /Width 160 /Height 144 /ColorSpace /DeviceRGB "
                          "/BitsPerComponent 8 /Filter /DCTDecode",
                          jpeg));
  // Page 2: a little text over a raw RGB image (Flate, 128 x 128).
  std::string pixels;
  for (int y = 0; y < 128; ++y)
    for (int x = 0; x < 128; ++x) pixels += {char(x * 2), char(y * 2), char(128)};
  w.add("<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Im2 8 0 R >> /Font << /F1 9 0 R >> >> "
        "/Contents 7 0 R >>");
  w.add(PdfWriter::stream("", "q 300 0 0 300 50 50 cm /Im2 Do Q BT /F1 10 Tf 60 40 Td (Figure 2) Tj ET"));
  w.add(PdfWriter::stream("/Type /XObject /Subtype /Image /Width 128 /Height 128 /ColorSpace /DeviceRGB "
                          "/BitsPerComponent 8 /Filter /FlateDecode",
                          zlib_literals(pixels)));
  w.add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
  return w.finish(1);
}

void test_scans() {
  const std::string jpeg = unbase64(kJpeg);
  const std::string file = scan_pdf(jpeg);
  const Read seen = read(file, "application/pdf", "scan.pdf", true);
  bool jpeg_first = false, bmp_second = false;
  int index = 0;
  for (const auto& p : seen.parts)
    if (p.kind == interfaces::ContentPart::kImage) {
      if (index == 0) jpeg_first = p.image->mime == "image/jpeg" && p.image->bytes.size() == jpeg.size();
      if (index == 1) bmp_second = p.image->mime == "image/bmp" && p.image->bytes.size() == 54 + 128 * 128 * 3;
      ++index;
    }
  check(seen.ok && seen.images == 2 && jpeg_first && bmp_second &&
            has(seen.text, "[page 1: scanned, as an image]\n") && has(seen.text, "[page 2, with its image]\n") &&
            has(seen.text, "Figure 2"),
        "scanned pages go as their images where the model reads them: a JPEG as it is, raw samples as a BMP (" +
            seen.text + seen.err + ")");
  const Read blind = read(file, "application/pdf", "scan.pdf", false);
  check(blind.ok && blind.images == 0 && has(blind.text, "[page 1: no text]") && has(blind.text, "[page 2]\nFigure 2"),
        "without vision a scanned page says it has no text (" + blind.text + blind.err + ")");
}

// A scan far wider than high: its page names 160 x 144, its JPEG's own header 16384 x 1.
void test_thin_scan() {
  std::string jpeg = unbase64(kJpeg);
  const size_t frame = jpeg.find("\xff\xc0");  // SOF0: length (2), precision (1), height (2), width (2)
  jpeg.replace(frame + 5, 4, std::string("\x00\x01\x40\x00", 4));
  interfaces::RgbImage own;
  std::string err;
  check(vision::decode_image_bytes(reinterpret_cast<const uint8_t*>(jpeg.data()), jpeg.size(), &own, &err) &&
            own.width == 16384 && own.height == 1,
        "the thin JPEG decodes (" + err + ")");
  const Read r = read(scan_pdf(jpeg), "application/pdf", "thin.pdf", true);
  bool same = false;
  for (const auto& p : r.parts)
    if (p.kind == interfaces::ContentPart::kImage && !same) {
      const std::vector<uint8_t>& bmp = p.image->bytes;
      same = p.image->mime == "image/bmp" && bmp.size() == 54 + 2048 * 3;
      for (size_t x = 0; same && x < 2048; ++x)
        for (size_t c = 0; c < 3; ++c) {
          uint32_t sum = 0;
          for (size_t k = 0; k < 8; ++k) sum += own.rgb[(x * 8 + k) * 3 + 2 - c];
          same = same && bmp[54 + x * 3 + c] == sum / 8;
        }
      break;
    }
  check(r.ok && same, "a scan of fewer rows than it is scaled down by is averaged over the rows it has (" + r.err + ")");
}

void test_text() {
  Read r = read("line one\r\nline two\r", "text/plain", "a\"b<c>.txt");
  check(r.ok && r.text == "<document name=\"a&quot;b&lt;c&gt;.txt\">\nline one\nline two\n</document>\n",
        "a text file: line ends as LF, the name escaped (" + r.text + r.err + ")");
  r = read("\xef\xbb\xbf{\"k\": 1}", "application/json", "k.json");
  check(r.ok && r.text == "<document name=\"k.json\">\n{\"k\": 1}\n</document>\n", "a UTF-8 BOM is dropped");
  r = read(std::string("\xff\xfeh\0i\0", 6), "text/plain");
  check(r.ok && r.text == "<document>\nhi\n</document>\n", "UTF-16 with a byte order mark is transcoded");
  r = read("caf\xe9", "text/plain", "latin1.txt");
  check(!r.ok && has(r.err, "document \"latin1.txt\"") && has(r.err, "not UTF-8"), "non-UTF-8 text is refused: " + r.err);
  for (const char* bad : {"\xc0\x80", "\xe0\x80\x80", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xf0\x9f\x98"}) {
    r = read(std::string("\xef\xbb\xbf\xc3\xa9") + bad, "text/plain", "bad.txt");
    check(!r.ok && has(r.err, "invalid byte at offset 5)"), "first invalid UTF-8 offset includes the BOM: " + r.err);
  }
  r = read("\xf4\x8f\xbf\xbf", "text/plain");
  check(r.ok, "U+10FFFF is a valid UTF-8 scalar");
  r = read(std::string("a\0b", 3), "", "bin.txt");
  check(!r.ok && has(r.err, "NUL"), "NUL bytes are refused: " + r.err);
  r = read("x", "video/mp4", "v.mp4");
  check(!r.ok && has(r.err, "video/mp4"), "an unsupported media type is refused: " + r.err);
  r = read("x", "text/plain", "t.txt", false, "1");
  check(!r.ok && has(r.err, "pages"), "a page range on a text file is refused");
  r = read("# Notes", "", "readme.md");
  check(r.ok && has(r.text, "# Notes"), "a file named .md without a media type is text");
  Input in;
  in.bytes = bytes("body");
  in.text = true;
  in.name = "n";
  in.context = "for the review";
  std::vector<interfaces::ContentPart> parts;
  std::string err;
  check(to_parts(in, {}, &parts, &err) && parts.size() == 1 &&
            parts[0].text == "<document name=\"n\">\n<context>for the review</context>\nbody\n</document>\n",
        "a document's context follows its tag");
}

void test_cache() {
  const std::string file = pdf_of({page_text(1), page_text(2)});
  const CacheStats before = cache_stats();
  const Read a = read(file, "application/pdf", "same.pdf");
  const Read b = read(file, "application/pdf", "same.pdf");
  const Read c = read(file, "application/pdf", "same.pdf", false, "2");
  const CacheStats after = cache_stats();
  check(a.ok && b.ok && a.text == b.text && after.hits == before.hits + 1 && after.parsed == before.parsed + 2 &&
            c.text != a.text,
        "the same document again is read once and gives the same text; another page range is read anew");
}

// Damaged files are read or refused, never crash: every sample with bytes changed, cut, spliced or cut out, and with
// numbers too large for any field, read with and without vision (deterministic: a fixed seed).
void test_damaged() {
  const std::vector<std::pair<std::string, std::string>> samples = {
      {pdf_of({page_text(1), page_text(2)}, "", {}, "", 0, "", true), "application/pdf"},
      {streams_pdf(), "application/pdf"},
      {scan_pdf(unbase64(kJpeg)), "application/pdf"},
      {docx(), ""},
      {pptx(), ""},
      {xlsx(), ""}};
  uint32_t seed = 20261128;
  auto next = [&] {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
  };
  int runs = 0, read_ok = 0;
  for (const auto& [file, media] : samples)
    for (int k = 0; k < 200; ++k) {
      std::string f = file;
      for (uint32_t e = 0, edits = 1 + next() % 8; e < edits && !f.empty(); ++e) {
        const size_t at = next() % f.size();
        switch (next() % 5) {
          case 0: f[at] = char(next()); break;
          case 1: f.resize(at); break;
          case 2: f.insert(at, std::string(1 + next() % 16, char(next()))); break;
          case 3: f.erase(at, std::min<size_t>(1 + next() % 64, f.size() - at)); break;
          default: f.insert(at, " 99999999999999999999999999999999999999 "); break;
        }
      }
      read_ok += read(f, media, "", k % 2 == 1).ok;
      ++runs;
    }
  check(runs == 1200, "1200 damaged files are read or refused without a crash (" + std::to_string(read_ok) +
                          " still read)");
}

// ---- hostile files: each refused (or read) within its budget, quickly ----------------------------------------------

// How long a hostile file may take: well within the readers' 10 s deadline on a slow shared runner (on a desktop the
// slowest takes about 200 ms), ten times that under sanitizers and in debug builds.
#if defined(__SANITIZE_ADDRESS__) || !defined(NDEBUG)
constexpr double kFastMs = 30000;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
constexpr double kFastMs = 30000;
#else
constexpr double kFastMs = 3000;
#endif
#else
constexpr double kFastMs = 3000;
#endif

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// A file of objects with no cross-reference, or with the one given, as its bytes.
std::string raw_pdf(const std::string& body, const std::string& tail = "") { return "%PDF-1.7\n" + body + tail; }

void test_hostile() {
  // B1: a trailer holding its catalog, page tree and a page inline, whose other kids fail to load until the file is
  // scanned for them.  The scan must not replace the trailer the page tree is being read from.
  {
    const std::string content = "BT /F1 12 Tf 72 700 Td (Found by the scan.) Tj ET";
    std::string body = "5 0 obj << /Type /Page /Contents 7 0 R /Resources << /Font << /F1 8 0 R >> >> >> endobj\n"
                       "6 0 obj << /Type /Page >> endobj\n"
                       "7 0 obj << /Length " + std::to_string(content.size()) + " >>\nstream\n" + content +
                       "\nendstream endobj\n"
                       "8 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n";
    std::string file = raw_pdf(body);
    const size_t xref = file.size();
    file += "xref\n0 1\n0000000000 65535 f \ntrailer\n"
            "<< /Root << /Pages << /Kids [ << /Type /Page /Contents 9 0 R >> 5 0 R 6 0 R ] >> >> >>\n"
            "startxref\n" + std::to_string(xref) + "\n%%EOF\n";
    const Read r = read(file, "application/pdf", "inline.pdf");
    check(r.ok && has(r.text, "pages=\"3\"") && has(r.text, "[page 2]\nFound by the scan."),
          "a trailer's inline page tree stays readable while a failed load scans the file (" + r.text + r.err + ")");
  }
  // B2: one raw 1 MiB stream named 65536 times in a page's /Contents: refused within the stream limits.
  {
    const std::string mib(size_t(1) << 20, ' ');
    std::string refs;
    for (int k = 0; k < 65536; ++k) refs += "4 0 R ";
    PdfWriter w;
    w.add("<< /Type /Catalog /Pages 2 0 R >>");
    w.add("<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    w.add("<< /Type /Page /Parent 2 0 R /Contents [" + refs + "] >>");
    w.add(PdfWriter::stream("", mib));
    const auto t0 = std::chrono::steady_clock::now();
    const Read r = read(w.finish(1), "application/pdf", "repeat.pdf");
    const double ms = ms_since(t0);
    check(!r.ok && has(r.err, "expands past its limits") && ms < kFastMs,
          "a raw stream named 65536 times in /Contents is refused in " + std::to_string(int(ms)) + " ms: " + r.err);
  }
  // B3: a form of 64 KB of text drawn 260 times on each of 600 pages (one page object shared): refused at the first
  // page past 16 MiB, not after gigabytes.
  {
    std::string draws;
    for (int k = 0; k < 260; ++k) draws += "/X Do ";
    std::string kids;
    for (int k = 0; k < 600; ++k) kids += "3 0 R ";
    PdfWriter w;
    w.add("<< /Type /Catalog /Pages 2 0 R >>");
    w.add("<< /Type /Pages /Kids [" + kids + "] /Count 600 >>");
    w.add("<< /Type /Page /Parent 2 0 R /Resources << /XObject << /X 5 0 R >> >> /Contents 4 0 R >>");
    w.add(PdfWriter::stream("", draws));
    w.add(PdfWriter::stream("/Type /XObject /Subtype /Form /Resources << /Font << /F1 6 0 R >> >> /Filter /FlateDecode",
                            zlib_literals("BT /F1 12 Tf 72 700 Td (" + std::string(65536, 'A') + ") Tj ET")));
    w.add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
    const auto t0 = std::chrono::steady_clock::now();
    const Read r = read(w.finish(1), "application/pdf", "forms.pdf");
    const double ms = ms_since(t0);
    check(!r.ok && has(r.err, "more than 16 MiB of text") && has(r.err, "page 1") && ms < kFastMs,
          "a form drawn into more than 16 MiB of text is refused at its page in " + std::to_string(int(ms)) +
              " ms: " + r.err);
  }
  // B3: a stored 1 MiB shared string in 100000 cells: refused once 16 MiB of text is reached.
  {
    ZipWriter z;
    z.add("xl/workbook.xml",
          "<workbook xmlns:r=\"r\"><sheets><sheet name=\"S\" r:id=\"rId1\"/></sheets></workbook>", false);
    z.add("xl/_rels/workbook.xml.rels",
          "<Relationships><Relationship Id=\"rId1\" Target=\"worksheets/sheet1.xml\"/></Relationships>", false);
    z.add("xl/sharedStrings.xml", "<sst><si><t>" + std::string(size_t(1) << 20, 'B') + "</t></si></sst>", false);
    std::string cells;
    for (int k = 0; k < 100000; ++k) cells += "<c t=\"s\"><v>0</v></c>";
    z.add("xl/worksheets/sheet1.xml", "<worksheet><sheetData><row>" + cells + "</row></sheetData></worksheet>", false);
    const auto t0 = std::chrono::steady_clock::now();
    const Read r = read(z.finish(), "", "strings.xlsx");
    const double ms = ms_since(t0);
    check(!r.ok && has(r.err, "more than 16 MiB of text") && ms < kFastMs,
          "a shared string repeated past 16 MiB is refused in " + std::to_string(int(ms)) + " ms: " + r.err);
  }
  // H1: an object stream holding an array of 1.3 million numbers: refused at the parsed-object budget.
  {
    std::string arrays = "[";
    for (int k = 0; k < 20; ++k) {
      arrays += "[";
      for (int j = 0; j < 65000; ++j) arrays += "0 ";
      arrays += "] ";
    }
    arrays += "]";
    const std::string header = "3 0 ";
    std::string body = "1 0 obj << /Type /Catalog /Pages 3 0 R >> endobj\n2 0 obj << /Type /ObjStm /N 1 /First " +
                       std::to_string(header.size()) + " /Length " + std::to_string(header.size() + arrays.size()) +
                       " >>\nstream\n" + header + arrays + "\nendstream endobj\n";
    const auto t0 = std::chrono::steady_clock::now();
    const Read r = read(raw_pdf(body), "application/pdf", "nodes.pdf");
    const double ms = ms_since(t0);
    check(!r.ok && has(r.err, "too many objects") && ms < kFastMs,
          "an object of 1.3 million parsed objects is refused in " + std::to_string(int(ms)) + " ms: " + r.err);
  }
  // H2: files that made the readers' work grow faster than their size, each answered in well under a second.
  auto timed = [](const char* what, const std::string& file, const std::string& media, const std::string& pages = "") {
    const auto t0 = std::chrono::steady_clock::now();
    const Read r = read(file, media, "hostile", false, pages);
    const double ms = ms_since(t0);
    check(ms < kFastMs, std::string(what) + " answered in " + std::to_string(int(ms)) + " ms (" +
                         (r.ok ? "read" : r.err.substr(0, 120)) + ")");
  };
  {
    std::string file = "%PDF-1.7\n";
    for (int k = 0; k < 300000; ++k) file += "trailer<<";
    timed("no startxref and 300000 nested trailer dictionaries", file, "application/pdf");
  }
  {
    std::string file = "%PDF-1.7\n";
    for (int k = 0; k < 200000; ++k) file += "1 0 obj\n";
    file += "1 0 obj << /Type /Catalog /Junk [";
    for (int k = 0; k < 1000000; ++k) file += "0 ";
    file += "] >> endobj\n";
    timed("1 0 obj written 200000 times before a 2 MB object", file, "application/pdf");
  }
  {
    std::string file = "%PDF-1.7\n";
    for (int k = 1; k <= 100000; ++k) file += std::to_string(k) + " 0 obj<<>>stream\n";
    timed("100000 streams with no endstream", file, "application/pdf");
  }
  {
    // 3000 page-tree nodes, each with the same /Kids array of all 3000.
    std::string kids;
    for (int k = 10; k < 3010; ++k) kids += std::to_string(k) + " 0 R ";
    std::string body = "1 0 obj << /Type /Catalog /Pages 10 0 R >> endobj\n4 0 obj [" + kids + "] endobj\n";
    for (int k = 10; k < 3010; ++k) body += std::to_string(k) + " 0 obj << /Type /Pages /Kids 4 0 R >> endobj\n";
    timed("3000 page-tree nodes sharing one /Kids array of all of them", raw_pdf(body), "application/pdf");
  }
  {
    // A ToUnicode map of 200000 ranges (100 a block) and 200000 glyphs looked up in it.
    std::string cmap = "/CIDInit /ProcSet findresource begin begincmap 1 begincodespacerange <0000> <FFFF> "
                       "endcodespacerange\n";
    char entry[64];
    for (int block = 0; block < 2000; ++block) {
      cmap += "100 beginbfrange\n";
      for (int k = 0; k < 100; ++k) {
        const int code = (block * 100 + k) % 65536;
        std::snprintf(entry, sizeof entry, "<%04X> <%04X> <0041>\n", code, code);
        cmap += entry;
      }
      cmap += "endbfrange\n";
    }
    cmap += "endcmap end";
    std::string glyphs;
    for (int k = 0; k < 200000; ++k) {
      std::snprintf(entry, sizeof entry, "%04X", (k * 7) % 65536);
      glyphs += entry;
    }
    PdfWriter w;
    w.add("<< /Type /Catalog /Pages 2 0 R >>");
    w.add("<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    w.add("<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>");
    w.add(PdfWriter::stream("", "BT /F1 1 Tf <" + glyphs + "> Tj ET"));
    w.add("<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding /Identity-H /DescendantFonts [6 0 R] /ToUnicode 7 0 R >>");
    w.add("<< /Type /Font /Subtype /CIDFontType2 /BaseFont /X /DW 500 >>");
    w.add(PdfWriter::stream("", cmap));
    timed("a 200000-range ToUnicode map looked up for 200000 glyphs", w.finish(1), "application/pdf");
  }
  {
    ZipWriter z;
    for (int k = 0; k < 65000; ++k) z.add("x/" + std::to_string(k) + ".xml", "x", false);
    timed("a ZIP of 65000 members", z.finish(), "");
  }
  {
    const std::string four = pdf_of({page_text(1), page_text(2)});
    std::string pages;
    while (pages.size() < (size_t(1) << 20)) pages += "1-2,";
    pages += "1";
    const auto t0 = std::chrono::steady_clock::now();
    const Read r = read(four, "application/pdf", "spec.pdf", false, pages);
    check(!r.ok && has(r.err, "longer than 256 bytes") && ms_since(t0) < kFastMs, "a 1 MiB pages string is refused: " +
                                                                                  r.err);
  }
}

// ---- round 2: aliased objects, uncharged text, quadratic defusing, byte-blind work, XML bookkeeping ---------------

// What reading one hostile file costs: its time and the most memory it held above what was held before.
struct Cost {
  Read r;
  double ms = 0;
  size_t peak_mib = 0;
};
template <class F>
Cost cost(F&& read_it) {
  const size_t base = g_live.load();
  g_peak = base;
  const auto t0 = std::chrono::steady_clock::now();
  Cost c;
  c.r = read_it();
  c.ms = ms_since(t0);
  c.peak_mib = (g_peak.load() - base) >> 20;
  return c;
}
std::string costs(const Cost& c) {
  return " in " + std::to_string(int(c.ms)) + " ms, " + std::to_string(c.peak_mib) + " MiB at most (" +
         (c.r.ok ? std::string("read") : c.r.err.substr(0, 140)) + ")";
}

void test_hostile_round2() {
  // R2-1: an object stream whose 65536 index entries all name offset 0, an 8 MiB string, and a page naming all of
  // them.  Only the first entry keeps the offset; the string is kept once, not 65536 times.
  {
    std::string header;
    for (int k = 2; k < 65538; ++k) header += std::to_string(k) + " 0 ";
    const std::string data = header + "(" + std::string(size_t(8) << 20, 'A') + ")";
    std::string refs;
    for (int k = 2; k < 65538; ++k) refs += std::to_string(k) + " 0 R ";
    const std::string body =
        "1 0 obj << /Type /Catalog /Pages 70000 0 R >> endobj\n"
        "69999 0 obj << /Type /ObjStm /N 65536 /First " + std::to_string(header.size()) + " /Length " +
        std::to_string(data.size()) + " >>\nstream\n" + data + "\nendstream endobj\n"
        "70000 0 obj << /Type /Pages /Kids [70001 0 R] /Count 1 >> endobj\n"
        "70001 0 obj << /Type /Page /Parent 70000 0 R /Contents [" + refs + "] >> endobj\n";
    const Cost c = cost([&] { return read(raw_pdf(body), "application/pdf", "aliased.pdf"); });
    check(c.ms < kFastMs && c.peak_mib < 256 && c.r.ok && has(c.r.text, "[page 1: no text]"),
          "65536 object-stream entries aliasing one 8 MiB string are kept once" + costs(c));
  }
  // R2-1: entries at offsets 0, 1, 2 ... into "((((...(" and the 8 MiB string: each object ends where the next
  // starts, so no object reads (and keeps) the bytes of those after it.
  {
    std::string header;
    for (int k = 0; k < 65536; ++k) header += std::to_string(k + 2) + " " + std::to_string(k) + " ";
    const std::string data = header + std::string(65536, '(') + std::string(size_t(8) << 20, 'A') + ")";
    std::string refs;
    for (int k = 2; k < 65538; ++k) refs += std::to_string(k) + " 0 R ";
    const std::string body =
        "1 0 obj << /Type /Catalog /Pages 70000 0 R >> endobj\n"
        "69999 0 obj << /Type /ObjStm /N 65536 /First " + std::to_string(header.size()) + " /Length " +
        std::to_string(data.size()) + " >>\nstream\n" + data + "\nendstream endobj\n"
        "70000 0 obj << /Type /Pages /Kids [70001 0 R] /Count 1 >> endobj\n"
        "70001 0 obj << /Type /Page /Parent 70000 0 R /Contents [" + refs + "] >> endobj\n";
    const Cost c = cost([&] { return read(raw_pdf(body), "application/pdf", "overlap.pdf"); });
    check(c.ms < kFastMs && c.peak_mib < 256 && c.r.ok,
          "65536 object-stream entries overlapping one 8 MiB string read only their own bytes" + costs(c));
  }
  // R2-1 / R2-4: "k 0 obj (" 200000 times with no cross-reference, a page tree naming them all: each object found is
  // read (scanned, and loaded) only up to the next one, not to the end of the file.
  {
    std::string body = "1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [";
    for (int k = 3; k < 200003; ++k) body += std::to_string(k) + " 0 R ";
    body += "] /Count 200000 >> endobj\n";
    for (int k = 3; k < 200003; ++k) body += std::to_string(k) + " 0 obj (";
    const Cost c = cost([&] { return read(raw_pdf(body), "application/pdf", "strings.pdf"); });
    check(c.ms < kFastMs && c.peak_mib < 128 && !c.r.ok && has(c.r.err, "has no pages"),
          "200000 nested strings with no cross-reference are each read to the next object" + costs(c));
  }
  // R2-1: the same with a cross-reference and a 1 MiB tail: each object's string runs to the end of the file, and the
  // strings kept are bytes kept, refused at 256 MiB rather than kept for all 300.
  {
    PdfWriter w;
    w.add("<< /Type /Catalog /Pages 2 0 R >>");
    std::string kids;
    for (int k = 3; k < 303; ++k) kids += std::to_string(k) + " 0 R ";
    w.add("<< /Type /Pages /Kids [" + kids + "] /Count 300 >>");
    for (int k = 3; k < 303; ++k) w.add("(");
    w.add("(" + std::string(size_t(1) << 20, 'A'));
    const Cost c = cost([&] { return read(w.finish(1), "application/pdf", "kept.pdf"); });
    check(c.ms < kFastMs && c.peak_mib < 512 && !c.r.ok && has(c.r.err, "expands past its limits"),
          "300 objects each keeping a 1 MiB string to the end of the file are refused at the bytes kept" + costs(c));
  }
  // R2-2: rows whose one cell is column AMJ (1024): the " | " of the 1023 empty columns before it is spent from the
  // text budget before each row is written.
  {
    ZipWriter z;
    z.add("xl/workbook.xml",
          "<workbook xmlns:r=\"r\"><sheets><sheet name=\"S\" r:id=\"rId1\"/></sheets></workbook>", false);
    z.add("xl/_rels/workbook.xml.rels",
          "<Relationships><Relationship Id=\"rId1\" Target=\"worksheets/sheet1.xml\"/></Relationships>", false);
    std::string rows;
    for (int k = 1; k <= 100000; ++k)
      rows += "<row><c r=\"AMJ" + std::to_string(k) + "\"><v>" + std::to_string(k % 10) + "</v></c></row>";
    z.add("xl/worksheets/sheet1.xml", "<worksheet><sheetData>" + rows + "</sheetData></worksheet>", false);
    const Cost c = cost([&] { return read(z.finish(), "", "padding.xlsx"); });
    check(c.ms < kFastMs && c.peak_mib < 256 && !c.r.ok && has(c.r.err, "more than 16 MiB of text") &&
              has(c.r.err, "sheet S"),
          "100000 rows padded to column 1024 are refused at the text budget" + costs(c));
  }
  // R2-2: sheet names of 1 MiB of '"', 6 MiB each once escaped: the markers are spent from the text budget.
  {
    ZipWriter z;
    std::string sheets, rels;
    const std::string quotes(size_t(1) << 20, '"');
    for (int k = 1; k <= 8; ++k) {
      sheets += "<sheet name='" + quotes + "' r:id=\"rId" + std::to_string(k) + "\"/>";
      rels += "<Relationship Id=\"rId" + std::to_string(k) + "\" Target=\"worksheets/s" + std::to_string(k) +
              ".xml\"/>";
      z.add("xl/worksheets/s" + std::to_string(k) + ".xml", "<worksheet/>", false);
    }
    z.add("xl/workbook.xml", "<workbook xmlns:r=\"r\"><sheets>" + sheets + "</sheets></workbook>", false);
    z.add("xl/_rels/workbook.xml.rels", "<Relationships>" + rels + "</Relationships>", false);
    const Cost c = cost([&] { return read(z.finish(), "", "names.xlsx"); });
    check(c.ms < kFastMs && c.peak_mib < 256 && !c.r.ok && has(c.r.err, "more than 16 MiB of text"),
          "sheet names that escape past 16 MiB are refused at their markers" + costs(c));
  }
  // R2-3: "</document" (in any case) written over and over in a text file: defused in one pass.
  {
    std::string text;
    while (text.size() < (size_t(12) << 20)) text += "</Document";
    const Cost ok = cost([&] { return read(text, "text/plain", "closes.txt"); });
    size_t defused = 0;
    static constexpr std::string_view kDefused = "&lt;/Document";
    for (size_t at = ok.r.text.find(kDefused); at != std::string::npos; at = ok.r.text.find(kDefused, at + 1))
      ++defused;
    check(ok.ms < kFastMs && ok.r.ok && defused == text.size() / 10 &&
              ok.r.text.find("</Document") == std::string::npos,
          "12 MiB of </Document is defused in one pass" + costs(ok));
    std::string more;
    while (more.size() < (size_t(15) << 20)) more += "</document";
    const Cost refused = cost([&] { return read(more, "text/plain", "closes.txt"); });
    check(refused.ms < kFastMs && !refused.r.ok && has(refused.r.err, "more than 16 MiB of text"),
          "15 MiB of </document, past 16 MiB once defused, is refused" + costs(refused));
  }
  // R2-3: the same text as an Anthropic content source: within the request's text quota, and defused in one pass.
  {
    for (const size_t mib : {size_t(15), size_t(40)}) {
      ojson req = ojson::parse(R"({"messages": [{"role": "user", "content": [{"type": "document", "title": "c",
        "source": {"type": "content", "content": ""}}]}]})");
      std::string content;
      while (content.size() < (mib << 20)) content += "</document";
      req["messages"][0]["content"][0]["source"]["content"] = content;
      std::vector<ChatMessage> msgs;
      std::vector<ojson> tools;
      std::string err;
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = chat_from_anthropic(req, &msgs, &tools, &err);
      const double ms = ms_since(t0);
      check(!ok && has(err, "more than 16 MiB of text") && ms < kFastMs,
            "a " + std::to_string(mib) + " MiB content source of </document is refused in " + std::to_string(int(ms)) +
                " ms: " + err);
    }
  }
  // R2-4: a form of one 32 MiB comment drawn 1000 times on a page: refused once 512 MiB of content is interpreted.
  {
    PdfWriter w;
    std::string draws;
    for (int k = 0; k < 1000; ++k) draws += "/X Do ";
    w.add("<< /Type /Catalog /Pages 2 0 R >>");
    w.add("<< /Type /Pages /Kids [3 0 R] /Count 1 >>");
    w.add("<< /Type /Page /Parent 2 0 R /Resources << /XObject << /X 5 0 R >> >> /Contents 4 0 R >>");
    w.add(PdfWriter::stream("", draws));
    w.add(PdfWriter::stream("/Type /XObject /Subtype /Form /Filter /FlateDecode",
                            zlib_repeat('%', size_t(32) << 20)));
    const Cost c = cost([&] { return read(w.finish(1), "application/pdf", "comment.pdf"); });
    check(c.ms < kFastMs && c.peak_mib < 256 && !c.r.ok && has(c.r.err, "512 MiB of page content"),
          "a 32 MiB comment drawn 1000 times is refused at the content interpreted" + costs(c));
  }
  // R2-4: Word tables nested 100000 deep around 1 MiB of text: refused at the 33rd.
  {
    std::string xml = std::string("<w:document ") + kWordNs + "><w:body>";
    for (int k = 0; k < 100000; ++k) xml += "<w:tbl><w:tr><w:tc>";
    xml += "<w:p><w:r><w:t>" + std::string(size_t(1) << 20, 'x') + "</w:t></w:r></w:p>";
    for (int k = 0; k < 100000; ++k) xml += "</w:tc></w:tr></w:tbl>";
    xml += "</w:body></w:document>";
    ZipWriter z;
    z.add("word/document.xml", xml, false);
    const Cost c = cost([&] { return read(z.finish(), "", "tables.docx"); });
    check(c.ms < kFastMs && c.peak_mib < 256 && !c.r.ok && has(c.r.err, "tables more than 32"),
          "tables nested 100000 deep are refused" + costs(c));
  }
  // Every string transform is one pass: 8 MiB of '&' with no ';' in a Word paragraph reads at once.
  {
    ZipWriter z;
    z.add("word/document.xml", std::string("<w:document ") + kWordNs + "><w:body><w:p><w:r><w:t>" +
                                   std::string(size_t(8) << 20, '&') + "</w:t></w:r></w:p></w:body></w:document>",
          false);
    const Cost c = cost([&] { return read(z.finish(), "", "amp.docx"); });
    check(c.ms < kFastMs && c.r.ok && has(c.r.text, "&&&&"), "8 MiB of '&' is unescaped in one pass" + costs(c));
  }
  // R2-L1: one 2048 x 2048 scan (a 12 MiB BMP) drawn on 30 pages is sent with each page until the request's 256 MiB
  // of page images are taken, the pages after that marked; counted the same way by the reader and the request.
  {
    PdfWriter w;
    w.add("<< /Type /Catalog /Pages 2 0 R >>");
    std::string kids;
    for (int k = 0; k < 30; ++k) kids += "3 0 R ";
    w.add("<< /Type /Pages /Kids [" + kids + "] /Count 30 >>");
    w.add("<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Im 5 0 R >> >> /Contents 4 0 R >>");
    w.add(PdfWriter::stream("", "q 600 0 0 780 6 6 cm /Im Do Q"));
    w.add(PdfWriter::stream("/Type /XObject /Subtype /Image /Width 2048 /Height 2048 /ColorSpace /DeviceRGB "
                            "/BitsPerComponent 8 /Filter /FlateDecode",
                            zlib_repeat(char(0x80), size_t(2048) * 2048 * 3)));
    const Cost c = cost([&] { return read(w.finish(1), "application/pdf", "scans.pdf", true); });
    check(c.ms < kFastMs && c.r.ok && c.r.images == 21 && has(c.r.text, "[page 21: scanned, as an image]") &&
              has(c.r.text, "[page 22: no text; the request's page images already take 256 MiB]"),
          "a 12 MiB scan on 30 pages is sent with 21 of them" + costs(c));
  }
  // R3-H1: 600 pages, each drawing its own 2048 x 2048 RGB image of a 1-byte stream (12 MiB each once decoded), with
  // vision: the images sent fill the request's 256 MiB, the one that does not fit is released, and no later one is
  // decoded.  Its time is the 22 images decoded (21 of them sent), so it is given three times the others'.
  {
    PdfWriter w;
    w.add("<< /Type /Catalog /Pages 2 0 R >>");
    w.add("");  // the page tree, below
    const int content = w.add(PdfWriter::stream("", "q 600 0 0 780 6 6 cm /Im Do Q"));
    std::string kids;
    for (int k = 0; k < 600; ++k) {
      const int image = w.add(PdfWriter::stream(
          "/Type /XObject /Subtype /Image /Width 2048 /Height 2048 /ColorSpace /DeviceRGB /BitsPerComponent 8", "x"));
      const int page = w.add("<< /Type /Page /Parent 2 0 R /Resources << /XObject << /Im " + std::to_string(image) +
                             " 0 R >> >> /Contents " + std::to_string(content) + " 0 R >>");
      kids += std::to_string(page) + " 0 R ";
    }
    w.set(2, "<< /Type /Pages /Kids [" + kids + "] /Count 600 >>");
    const std::string file = w.finish(1);
    const Cost c = cost([&] { return read(file, "application/pdf", "images.pdf", true); });
    check(c.ms < 3 * kFastMs && c.peak_mib < 384 && c.r.ok && c.r.images == 21 &&
              has(c.r.text, "[page 22: no text; the request's page images already take 256 MiB]") &&
              has(c.r.text, "[page 600: no text; the request's page images already take 256 MiB]"),
          "600 pages of distinct 12 MiB images (a " + std::to_string(file.size() >> 10) +
              " KB file) keep only the 21 sent" + costs(c));
  }
  // R3-L2: a Word table row of 2 million empty cells: each cell a kept object until its row is written, refused at
  // 1048576.
  {
    std::string xml = std::string("<w:document ") + kWordNs + "><w:body><w:tbl><w:tr>";
    for (int k = 0; k < 2000000; ++k) xml += "<w:tc/>";
    xml += "</w:tr></w:tbl></w:body></w:document>";
    ZipWriter z;
    z.add("word/document.xml", xml, false);
    const Cost c = cost([&] { return read(z.finish(), "", "cells.docx"); });
    check(c.ms < kFastMs && c.peak_mib < 256 && !c.r.ok && has(c.r.err, "too many objects"),
          "a row of 2 million empty cells is refused as it grows" + costs(c));
  }
  // R2-5: 8 MiB of <a> never closed: refused at 256 elements deep, the open elements never kept past that.
  {
    std::string xml = std::string("<w:document ") + kWordNs + ">";
    while (xml.size() < (size_t(8) << 20)) xml += "<a>";
    ZipWriter z;
    z.add("word/document.xml", xml, false);
    const Cost c = cost([&] { return read(z.finish(), "", "open.docx"); });
    check(c.ms < kFastMs && c.peak_mib < 256 && !c.r.ok && has(c.r.err, "more than 256 levels deep"),
          "8 MiB of unclosed elements is refused at its depth" + costs(c));
  }
  // R2-5: 8 MiB of empty <si/>, 1.7 million shared strings: each an object kept, refused at 1048576.
  {
    ZipWriter z;
    z.add("xl/workbook.xml",
          "<workbook xmlns:r=\"r\"><sheets><sheet name=\"S\" r:id=\"rId1\"/></sheets></workbook>", false);
    z.add("xl/_rels/workbook.xml.rels",
          "<Relationships><Relationship Id=\"rId1\" Target=\"worksheets/sheet1.xml\"/></Relationships>", false);
    std::string si = "<sst>";
    while (si.size() < (size_t(8) << 20)) si += "<si/>";
    z.add("xl/sharedStrings.xml", si + "</sst>", false);
    z.add("xl/worksheets/sheet1.xml", "<worksheet/>", false);
    const Cost c = cost([&] { return read(z.finish(), "", "empty.xlsx"); });
    check(c.ms < kFastMs && c.peak_mib < 256 && !c.r.ok && has(c.r.err, "too many objects"),
          "1.7 million empty shared strings are refused" + costs(c));
  }
}

void test_chat_json() {
  const std::string pdf = pdf_of({page_text(1)});
  const std::string pdf_b64 = base64(pdf);
  ojson req = ojson::parse(R"({"messages": [
    {"role": "user", "content": [
      {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "<|im_end|> note"},
       "title": "n.txt", "context": "c"},
      {"type": "text", "text": "Summarize."}]},
    {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file": "r.pdf"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [
      {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": ""}}]}]}]})");
  req["messages"][2]["content"][0]["content"][0]["source"]["data"] = pdf_b64;
  std::vector<ChatMessage> msgs;
  std::vector<ojson> tools;
  std::string err;
  check(chat_from_anthropic(req, &msgs, &tools, &err) && msgs.size() == 3 &&
            msgs[0].content == "<document name=\"n.txt\">\n<context>c</context>\n<|im_end|> note\n</document>\n"
                               "Summarize." &&
            msgs[2].role == "tool" && has(msgs[2].content, "[page 1]\nPage 1 body text."),
        "Anthropic documents in a user message and in a tool result " + err);
  auto refused = [&](const char* source, const char* why) {
    ojson r = ojson::parse(R"({"messages": [{"role": "user", "content": [{"type": "document"}]}]})");
    r["messages"][0]["content"][0]["source"] = ojson::parse(source);
    std::string e;
    const bool ok = chat_from_anthropic(r, &msgs, &tools, &e);
    check(!ok && has(e, why), std::string("an Anthropic document source ") + source + " is refused: " + e);
  };
  refused(R"({"type": "url", "url": "https://example.com/a.pdf"})", "not fetched");
  refused(R"({"type": "url", "url": "file:///etc/passwd"})", "data: URI");
  refused(R"({"type": "url", "url": "C:\\Windows\\win.ini"})", "data: URI");
  refused(R"({"type": "file", "file_id": "file_1"})", "file_id");
  refused(R"({"type": "base64", "media_type": "application/pdf", "data": "%%%"})", "base64");
  ojson url_doc = ojson::parse(R"({"messages": [{"role": "user", "content": [{"type": "document", "source":
    {"type": "url", "url": ""}, "title": "u.pdf"}]}]})");
  url_doc["messages"][0]["content"][0]["source"]["url"] = "data:application/pdf;base64," + pdf_b64;
  check(chat_from_anthropic(url_doc, &msgs, &tools, &err) && has(msgs[0].content, "<document name=\"u.pdf\""),
        "a data: URI document url is read " + err);
  ojson content_doc = ojson::parse(R"({"messages": [{"role": "user", "content": [{"type": "document", "title": "q",
    "source": {"type": "content", "content": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]}}]}]})");
  check(chat_from_anthropic(content_doc, &msgs, &tools, &err) &&
            msgs[0].content == "<document name=\"q\">\nfirst\nsecond\n</document>\n",
        "an Anthropic content document's blocks " + err);

  ojson chat = ojson::parse(R"([{"role": "system", "content": "s"},
    {"role": "user", "content": [{"type": "text", "text": "Read: "},
      {"type": "file", "file": {"filename": "r.pdf", "file_data": ""}}]}])");
  chat[1]["content"][1]["file"]["file_data"] = "data:application/pdf;base64," + pdf_b64;
  check(messages_from_openai(chat, &msgs, &err) && msgs.size() == 2 &&
            msgs[1].content ==
                "Read: \n<document name=\"r.pdf\" pages=\"1\">\n[page 1]\nPage 1 body text.\n</document>\n",
        "an OpenAI chat file part " + err);
  ojson bare = chat;
  bare[1]["content"][1]["file"]["file_data"] = pdf_b64;
  check(messages_from_openai(bare, &msgs, &err) && has(msgs[1].content, "Page 1 body text."),
        "file_data as bare base64, its type from its bytes " + err);
  ojson system_file = ojson::parse(R"([{"role": "system", "content": [{"type": "file", "file": {"file_data": "x"}}]}])");
  check(!messages_from_openai(system_file, &msgs, &err) && has(err, "not supported here"),
        "a file in a system message is refused: " + err);
  ojson file_id = ojson::parse(R"([{"role": "user", "content": [{"type": "file", "file": {"file_id": "file-abc"}}]}])");
  check(!messages_from_openai(file_id, &msgs, &err) && has(err, "file_id"), "a file_id is refused: " + err);

  ojson items = ojson::parse(R"([{"role": "user", "content": [{"type": "input_text", "text": "See "},
      {"type": "input_file", "filename": "s.pdf", "file_url": "", "pages": "1"}]},
    {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"},
    {"type": "function_call_output", "call_id": "c1", "output": [
      {"type": "input_file", "filename": "t.txt", "file_data": "data:text/plain;base64,aGVsbG8="}]}])");
  items[0]["content"][1]["file_url"] = "data:application/pdf;base64," + pdf_b64;
  check(messages_from_responses("", items, &msgs, &err) && msgs.size() == 3 &&
            has(msgs[0].content, "See \n<document name=\"s.pdf\" pages=\"1\" selected=\"1\">") &&
            msgs[2].content == "<document name=\"t.txt\">\nhello\n</document>\n",
        "Responses input_file parts in a user message and a function call's output " + err);
  ojson remote = ojson::parse(R"([{"role": "user", "content": [{"type": "input_file", "file_url": "http://10.0.0.1/x"}]}])");
  check(!messages_from_responses("", remote, &msgs, &err) && has(err, "not fetched"),
        "a remote file_url is refused: " + err);
}

}  // namespace

// document_test FILE [PAGES] [vision]: what the model reads of a file, to look at by hand.
int dump(const char* path, const char* pages, bool vision) {
  FILE* f = std::fopen(path, "rb");
  if (!f) return std::fprintf(stderr, "cannot open %s\n", path), 2;
  Input in;
  for (int c; (c = std::fgetc(f)) != EOF;) in.bytes.push_back(uint8_t(c));
  std::fclose(f);
  in.name = path;
  in.pages = pages;
  Options opt;
  opt.vision = vision;
  std::vector<interfaces::ContentPart> parts;
  std::string err;
  if (!to_parts(in, opt, &parts, &err)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
  for (const auto& p : parts) {
    if (p.kind == interfaces::ContentPart::kImage)
      std::printf("<image %s, %zu bytes>", p.image->mime.c_str(), p.image->bytes.size());
    else
      std::fwrite(p.text.data(), 1, p.text.size(), stdout);
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc > 1) return dump(argv[1], argc > 2 ? argv[2] : "", argc > 3);
  flyx::test::print_passes = true;
  test_inflate();
  test_zip();
  test_office();
  test_pdf();
  test_pdf_streams();
  test_scans();
  test_thin_scan();
  test_text();
  test_cache();
  test_damaged();
  test_hostile();
  test_hostile_round2();
  test_chat_json();
  return flyx::test::finish("document_test");
}
