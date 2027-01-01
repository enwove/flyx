// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/image_prompt.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

#include "core/exec/request.h"

namespace flyx {
namespace {

using interfaces::ImageInput;
using interfaces::MediaSpan;
using interfaces::RenderedImage;

bool same_image(const RenderedImage& a, const RenderedImage& b) {
  return a.image && b.image && a.image->sha256 == b.image->sha256 && a.image->detail == b.image->detail;
}

size_t end_of(const MediaSpan& span) { return size_t(span.token_pos) + size_t(span.n_tokens); }

// The spans of `literal` inside [begin, end), counted from `begin`.
std::vector<TextSpan> clip_literal(const std::vector<TextSpan>& literal, size_t begin, size_t end) {
  std::vector<TextSpan> out;
  for (const TextSpan& span : literal) {
    if (span.end <= begin) continue;
    if (span.begin >= end) break;
    out.push_back({std::max(span.begin, begin) - begin, std::min(span.end, end) - begin});
  }
  return out;
}

class ImagePrompt {
 public:
  ImagePrompt(const Engine& e, const Session& s, const interfaces::RenderedChat& rc, PreparedRequest* out,
              std::string* err)
      : e_(e), s_(s), rc_(rc), tok_(e.tokenizer()), out_(out), gen_(out->gen), err_(err) {}

  bool prepare() {
    if (!take_images()) return false;
    hold_images();
    for (Image& image : images_)
      if (!image.held && !encode(&image)) return false;
    if (!write_prompt()) return false;
    count_rows();
    place();
    gen_.rendered_text = rc_.text;
    gen_.rendered_images = rc_.images;
    return true;
  }

 private:
  struct Image {
    const RenderedImage* in_text = nullptr;
    int budget = 0;  // the most tokens it may take
    std::shared_ptr<const vision::CachedVision> seen;
    bool held = false;  // the session's state holds it: not encoded
  };
  // A stretch of the text, or an image in it, and the tokens it is in the prompt.  Each starts where the last ended.
  struct Piece {
    size_t byte_begin = 0, byte_end = 0;
    int32_t token_begin = 0, token_end = 0;
    bool image = false;
  };

  bool refuse(const std::string& why) {
    out_->invalid = true;
    *err_ = why;
    return false;
  }

  bool take_images() {
    if (!e_.has_vision()) return refuse("this model has no vision encoder loaded (pass --mmproj <mmproj.gguf>)");
    for (const RenderedImage& in_text : rc_.images) {
      if (!in_text.image) return refuse("missing image data in multimodal message");
      images_.push_back({&in_text, e_.image_token_budget(in_text.image->detail, rc_.images.size()), nullptr, false});
    }
    return true;
  }

  // An image the session's state holds (its history's, as far as the state reaches; the same bytes and detail) is not
  // encoded: it stands in the prompt as the history has it (its tokens, rows and grid), its embeddings encoded only
  // where a prefill reaches it (GenerateRequest::held_images, Generation).  So a conversation whose images outgrow the
  // vision cache is not encoded again at every turn, whatever its template renders.
  void hold_images() {
    const std::vector<MediaSpan>& spans = s_.history_media();
    const std::vector<RenderedImage>& history = s_.history_images();
    if (history.size() != spans.size()) return;
    const size_t live = s_.common_prefix(s_.history(), &spans);
    for (Image& image : images_)
      for (size_t k = 0; k < spans.size() && end_of(spans[k]) <= live && !image.held; ++k)
        if (same_image(history[k], *image.in_text)) hold(&image, spans[k]);
  }

  void hold(Image* image, const MediaSpan& span) {
    auto seen = std::make_shared<vision::CachedVision>();
    const auto tokens = s_.history().begin() + span.token_pos;
    seen->tokens.assign(tokens, tokens + span.n_tokens);
    seen->embed_offsets = span.embed_offsets;
    seen->n_embeds = span.n_embeds;
    seen->full_embeds = e_.image_full_embeds(*image->in_text->image, image->budget, span.n_embeds);
    seen->grid_thw.assign(span.grid_thw, span.grid_thw + 3);
    image->seen = std::move(seen);
    image->held = true;
  }

  bool encode(Image* image) {
    bool client_error = true;
    image->held = false;
    if (e_.encode_image(*image->in_text->image, image->budget, &image->seen, err_, &client_error)) return true;
    out_->invalid = client_error;
    return false;
  }

  // Writes the prompt with the images as they stand.  A held image the session's state does not hold in its place in
  // this prompt (text before it that changed) is encoded, and the prompt written again: after this a prefill reaches a
  // held image only where the state is gone.
  bool write_prompt() {
    for (bool again = true; again;) {
      if (!write_once()) return false;
      again = false;
      const size_t reach = s_.common_prefix(gen_.prompt, &gen_.media_spans);
      for (const GenerateRequest::HeldImage& h : gen_.held_images) {  // the spans follow the images
        if (end_of(gen_.media_spans[h.span]) <= reach) continue;
        if (!encode(&images_[h.span])) return false;
        again = true;
      }
    }
    return true;
  }

  bool write_once() {
    gen_.prompt.clear();
    gen_.media_spans.clear();
    gen_.prompt_embeds.clear();
    gen_.prompt_embed_rows.clear();
    gen_.held_images.clear();
    out_->tokenized.clear();
    pieces_.clear();
    const bool placed = std::all_of(rc_.images.begin(), rc_.images.end(), [&](const RenderedImage& i) {
      return i.byte_offset <= i.byte_end && i.byte_end <= rc_.text.size();  // npos: the template did not say where
    });
    return placed ? write_by_offsets() : write_by_placeholders();
  }

  bool write_by_offsets() {
    size_t next = 0;  // the first image not written yet
    if (continues_history()) {
      gen_.prompt = s_.history();
      out_->tokenized = "history kept its tokens";
      for (const MediaSpan& span : s_.history_media()) {
        end_piece(rc_.images[next].byte_offset, size_t(span.token_pos), false);
        end_piece(rc_.images[next].byte_end, end_of(span), true);
        add_rows(images_[next++], span.token_pos);
      }
      end_piece(s_.history_text().size(), gen_.prompt.size(), false);
    } else if (!s_.history_text().empty()) {
      out_->tokenized = "history text changed: re-encoded";
    }
    for (; next < images_.size(); ++next) {
      const RenderedImage& in_text = *images_[next].in_text;
      if (in_text.byte_offset < written()) return refuse("overlapping image placeholder offsets");
      add_text(in_text.byte_offset);
      add_image(images_[next], in_text.byte_end);
    }
    add_text(rc_.text.size());
    return true;
  }

  // Whether the text goes on from the session's history with the history's images in their places.
  bool continues_history() const {
    const std::string& text = s_.history_text();
    const std::vector<RenderedImage>& history = s_.history_images();
    const std::vector<MediaSpan>& spans = s_.history_media();
    if (text.empty() || !rc_.text.starts_with(text) || history.size() > images_.size() ||
        spans.size() != history.size())
      return false;
    if (history.size() < images_.size() && rc_.images[history.size()].byte_offset < text.size()) return false;
    for (size_t k = 0; k < history.size(); ++k) {
      const RenderedImage& now = rc_.images[k];
      const vision::CachedVision& seen = *images_[k].seen;
      if (!same_image(history[k], now) || history[k].byte_offset != now.byte_offset ||
          history[k].byte_end != now.byte_end || size_t(spans[k].n_tokens) != seen.tokens.size() ||
          spans[k].n_embeds != seen.n_embeds)
        return false;
    }
    return true;
  }

  // A template that does not say where its images are: each is where the adapter's placeholder token stands.
  bool write_by_placeholders() {
    const int32_t placeholder = e_.model().vision()->placeholder_token();
    const std::vector<int32_t> ids = tok_.encode(rc_.text, &rc_.literal);
    const size_t found = size_t(std::count(ids.begin(), ids.end(), placeholder));
    if (found != images_.size())
      return refuse("chat template emitted " + std::to_string(found) + " image placeholders for " +
                    std::to_string(images_.size()) + " images");
    size_t byte = 0, next = 0;
    for (const int32_t id : ids) {
      const size_t end = byte + tok_.token_bytes(id).size();
      if (id == placeholder) {
        end_piece(byte, gen_.prompt.size(), false);
        add_image(images_[next++], end);
      } else {
        gen_.prompt.push_back(id);
      }
      byte = end;
    }
    end_piece(byte, gen_.prompt.size(), false);
    return true;
  }

  size_t written() const { return pieces_.empty() ? 0 : pieces_.back().byte_end; }

  // The piece from where the last one ended; nothing where it holds neither text nor tokens.
  void end_piece(size_t byte_end, size_t token_end, bool image) {
    const Piece last = pieces_.empty() ? Piece{} : pieces_.back();
    if (byte_end > last.byte_end || int32_t(token_end) > last.token_end)
      pieces_.push_back({last.byte_end, byte_end, last.token_end, int32_t(token_end), image});
  }

  void add_text(size_t end) {
    const size_t begin = written();
    if (begin == end) return;
    const std::vector<TextSpan> literal = clip_literal(rc_.literal, begin, end);
    const auto ids = tok_.encode(std::string_view(rc_.text).substr(begin, end - begin), &literal);
    gen_.prompt.insert(gen_.prompt.end(), ids.begin(), ids.end());
    end_piece(end, gen_.prompt.size(), false);
  }

  void add_image(const Image& image, size_t byte_end) {
    add_rows(image, int32_t(gen_.prompt.size()));
    gen_.prompt.insert(gen_.prompt.end(), image.seen->tokens.begin(), image.seen->tokens.end());
    end_piece(byte_end, gen_.prompt.size(), true);
  }

  // The image's span at token `at`, and its rows unless the session holds them.
  void add_rows(const Image& image, int32_t at) {
    const vision::CachedVision& seen = *image.seen;
    MediaSpan span;
    span.token_pos = at;
    span.n_tokens = int32_t(seen.tokens.size());
    span.sha256 = image.in_text->image->sha256;
    std::copy_n(seen.grid_thw.begin(), std::min<size_t>(seen.grid_thw.size(), 3), span.grid_thw);
    span.n_embeds = seen.n_embeds;
    span.embed_offsets = seen.embed_offsets;
    gen_.media_spans.push_back(std::move(span));
    if (image.held) {
      gen_.held_images.push_back({gen_.media_spans.size() - 1, image.in_text->image, image.budget});
      return;
    }
    gen_.prompt_embeds.insert(gen_.prompt_embeds.end(), seen.embeds.begin(), seen.embeds.end());
    if (seen.embed_offsets.empty())
      for (int32_t row = 0; row < seen.n_embeds; ++row) gen_.prompt_embed_rows.push_back(at + row);
    for (const int32_t offset : seen.embed_offsets) gen_.prompt_embed_rows.push_back(at + offset);
  }

  void count_rows() {
    for (const Image& image : images_) {
      ++out_->images.images;
      out_->images.rows += image.seen->n_embeds;
      out_->images.full_rows += std::max(image.seen->full_embeds, image.seen->n_embeds);
      out_->images.capped += image.seen->n_embeds < image.seen->full_embeds;
    }
  }

  // The prompt's checkpoints and its tokens' positions.
  void place() {
    gen_.checkpoints = tokens_at(rc_.boundaries);
    gen_.cache_prefixes = tokens_at(rc_.cache_prefixes);
    if (rc_.system_end) gen_.system_end = token_at(rc_.system_end);
    auto positions = e_.model().vision()->build_positions(gen_.prompt, gen_.media_spans);
    gen_.has_mrope = positions.is_3d;
    gen_.pos_3d = std::move(positions.pos_3d);
    gen_.pos_rope_deltas = std::move(positions.pos_rope_deltas);
    gen_.rope_delta = positions.rope_delta;
  }

  std::vector<int32_t> tokens_at(const std::vector<size_t>& bytes) const {
    std::vector<int32_t> out;
    for (const size_t byte : bytes) out.push_back(token_at(byte));
    return out;
  }

  // The first token that starts at a byte of the text or past it; inside an image, the one after the image.
  int32_t token_at(size_t byte) const {
    const auto piece = std::find_if(pieces_.begin(), pieces_.end(), [&](const Piece& p) { return byte < p.byte_end; });
    if (piece == pieces_.end()) return int32_t(gen_.prompt.size());
    if (piece->image) return byte == piece->byte_begin ? piece->token_begin : piece->token_end;
    size_t at = piece->byte_begin;
    int32_t t = piece->token_begin;
    for (; t < piece->token_end && at < byte; ++t) at += tok_.token_bytes(gen_.prompt[size_t(t)]).size();
    return t;
  }

  const Engine& e_;
  const Session& s_;
  const interfaces::RenderedChat& rc_;
  const Tokenizer& tok_;
  PreparedRequest* const out_;
  GenerateRequest& gen_;
  std::string* const err_;
  std::vector<Image> images_;
  std::vector<Piece> pieces_;
};

}  // namespace

bool prepare_image_prompt(const Engine& e, const Session& s, const interfaces::RenderedChat& rc, PreparedRequest* out,
                          std::string* err) {
  return ImagePrompt(e, s, rc, out, err).prepare();
}

}  // namespace flyx
