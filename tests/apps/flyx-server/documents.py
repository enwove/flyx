# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Documents over HTTP: PDF, Word, PowerPoint, Excel and text files in Anthropic Messages (user content and tool
results), OpenAI Chat Completions and OpenAI Responses become the same prompt text as the <document> element written
out by hand (equal token counts), the limits answer 400 naming the document, URLs are never fetched, a document sent
again is read from the parse cache and keeps the prompt's prefix, and special-token text inside a document stays text.

    documents.py FLYX_EXE TINY_MODEL
"""
import base64
import io
from pathlib import Path
import sys
import tempfile
import zipfile
import zlib

from local_server import Client, serve, server_env

MODEL = "test model"


def pdf(pages, trailer_extra="", compress=True):
    """A PDF of pages, each a list of lines drawn with Helvetica, its content streams Flate-compressed."""
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for lines in pages:
        ops = "BT /F1 12 Tf 14 TL 72 720 Td " + " T* ".join("(%s) Tj" % line for line in lines) + " ET"
        data = zlib.compress(ops.encode("latin-1")) if compress else ops.encode("latin-1")
        objects.append((b"<< /Length %d %s>>\nstream\n" % (len(data), b"/Filter /FlateDecode " if compress else b""))
                       + data + b"\nendstream")
        objects.append("<< /Type /Page /Parent 2 0 R /Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>"
                       % len(objects))
        kids.append("%d 0 R" % len(objects))
    objects[1] = "<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join(kids), len(kids))
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for i, body in enumerate(objects):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % (i + 1) + (body if isinstance(body, bytes) else body.encode()) + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += (b"trailer\n<< /Size %d /Root 1 0 R %s >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(objects) + 1, trailer_extra.encode(), xref))
    return bytes(out)


def bomb_pdf():
    """A page whose Flate stream expands to 300 MiB of zeros (from some 300 KB)."""
    packer = zlib.compressobj(9)
    chunk = b"\0" * (1 << 20)
    data = b"".join(packer.compress(chunk) for _ in range(300)) + packer.flush()
    good = pdf([["x"]], compress=False)
    stream = b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream"
    start = good.index(b"4 0 obj\n") + len(b"4 0 obj\n")
    end = good.index(b"\nendobj", start)
    # The offsets after the stream move: let the reader rebuild the cross-reference.
    return good[:start] + stream + good[end:]


def office(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
DOCX = office({"word/document.xml": f'<w:document {W}><w:body><w:p><w:r><w:t>Hello from Word.</w:t></w:r></w:p>'
                                    '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r>'
                                    '<w:t>b</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>'})
R = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
PPTX = office({
    "ppt/presentation.xml": f'<p:presentation {R} xmlns:p="p"><p:sldIdLst><p:sldId id="256" r:id="rId1"/>'
                            '</p:sldIdLst></p:presentation>',
    "ppt/_rels/presentation.xml.rels": '<Relationships><Relationship Id="rId1" Target="slides/slide1.xml"/>'
                                       '</Relationships>',
    "ppt/slides/slide1.xml": '<p:sld xmlns:a="a" xmlns:p="p"><a:p><a:r><a:t>One slide</a:t></a:r></a:p></p:sld>'})
XLSX = office({
    "xl/workbook.xml": f'<workbook {R}><sheets><sheet name="S" r:id="rId1"/></sheets></workbook>',
    "xl/_rels/workbook.xml.rels": '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/>'
                                  '</Relationships>',
    "xl/worksheets/sheet1.xml": '<worksheet><sheetData><row><c r="A1" t="inlineStr"><is><t>x</t></is></c>'
                                '<c r="B1"><v>2</v></c></row></sheetData></worksheet>'})
DOCX_MEDIA = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def b64(data):
    return base64.b64encode(data).decode()


def check(url):
    client = Client(url, None)

    def count(content):
        status, reply = client.post("/v1/messages/count_tokens",
                                    {"model": MODEL, "messages": [{"role": "user", "content": content}]})
        return status, reply

    def same_as(content, text, what):
        status, got = count(content)
        assert status == 200, (what, got)
        status, want = count([{"type": "text", "text": text}])
        assert status == 200 and got["input_tokens"] == want["input_tokens"], (what, got, want)

    def document(data, media, title=None, **extra):
        block = {"type": "document", "source": {"type": "base64", "media_type": media, "data": b64(data)}, **extra}
        if title:
            block["title"] = title
        return block

    report = pdf([["Alpha line.", "Second line."], ["Beta page."], ["Gamma page."]])
    # The counts below compare prompts: they must see the text (a template that drops it would make every one equal).
    one = count([document(report, "application/pdf", "r.pdf", pages="1")])[1]["input_tokens"]
    two = count([document(report, "application/pdf", "r.pdf", pages="1-2")])[1]["input_tokens"]
    assert two > one > 20, (one, two)
    same_as([document(report, "application/pdf", "r.pdf", pages="1-2"), {"type": "text", "text": "Summarize."}],
            '<document name="r.pdf" pages="3" selected="1-2">\n[page 1]\nAlpha line.\nSecond line.\n\n'
            "[page 2]\nBeta page.\n</document>\nSummarize.", "a PDF's pages 1-2")
    same_as([document(DOCX, DOCX_MEDIA, "w.docx")], '<document name="w.docx">\nHello from Word.\na | b\n</document>\n',
            "a .docx")
    same_as([document(PPTX, "", "p.pptx")], '<document name="p.pptx" slides="1">\n[slide 1]\nOne slide\n</document>\n',
            "a .pptx named by its file")
    same_as([document(XLSX, "", "x.xlsx")], '<document name="x.xlsx" sheets="1">\n[sheet S]\nx | 2\n</document>\n',
            "an .xlsx")
    same_as([{"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "plain\r\nnotes"},
              "title": "n.txt", "context": "from the wiki"}],
            '<document name="n.txt">\n<context>from the wiki</context>\nplain\nnotes\n</document>\n', "a text document")

    # A tool result's document (Claude Code's Read of a PDF).
    def tool_turn(content):
        return [{"role": "user", "content": "Read it."},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": content}]}]
    status, got = client.post("/v1/messages/count_tokens", {"model": MODEL, "messages": tool_turn(
        [document(pdf([["Tool page."]]), "application/pdf")])})
    status2, want = client.post("/v1/messages/count_tokens", {"model": MODEL, "messages": tool_turn(
        [{"type": "text", "text": '<document pages="1">\n[page 1]\nTool page.\n</document>\n'}])})
    assert status == status2 == 200 and got["input_tokens"] == want["input_tokens"], (got, want)

    # Refusals: 400, the document named.
    encrypted = pdf([["secret"]], trailer_extra="/Encrypt 9 0 R")
    bomb_docx = office({"word/document.xml": "<w:document>" + " " * (100 << 20) + "</w:document>"})
    for content, words in (
        ([document(encrypted, "application/pdf", "locked.pdf")], ("locked.pdf", "encrypted")),
        ([document(bomb_docx, DOCX_MEDIA, "bomb.docx")], ("bomb.docx", "64 MiB")),
        ([document(bomb_pdf(), "application/pdf", "bomb.pdf")], ("bomb.pdf", "limit")),
        ([document(report, "application/pdf", "r.pdf", pages="2-9")], ("r.pdf", "past the document")),
        ([document(report, "application/pdf", "r.pdf", pages="two")], ("r.pdf", "pages must be")),
        ([document("caf\xe9".encode("latin-1"), "text/plain", "l.txt")], ("l.txt", "not UTF-8")),
        ([document(b"\x00\x01", "audio/wav", "a.wav")], ("a.wav", "audio/wav")),
        ([{"type": "document", "source": {"type": "url", "url": "https://example.com/r.pdf"}}], ("not fetched",)),
        ([{"type": "document", "source": {"type": "url", "url": "file:///etc/passwd"}}], ("data: URI",)),
        ([{"type": "document", "source": {"type": "file", "file_id": "file_011"}}], ("file_id",)),
    ):
        status, reply = count(content)
        message = reply.get("error", {}).get("message", "") if isinstance(reply, dict) else ""
        assert status == 400 and all(w in message for w in words), (words, status, reply)

    # OpenAI Chat Completions: a file part, as data URI and as bare base64.
    def chat(content):
        status, reply = client.post("/v1/chat/completions", {"model": MODEL, "max_tokens": 1, "temperature": 0,
                                                              "messages": [{"role": "user", "content": content}]})
        assert status == 200, reply
        return reply["usage"]["prompt_tokens"]
    text = '<document name="r.pdf" pages="3">\n[page 1]\nAlpha line.\nSecond line.\n\n[page 2]\nBeta page.\n\n' \
           '[page 3]\nGamma page.\n</document>\n'
    want = chat([{"type": "text", "text": text}])
    assert chat([{"type": "file", "file": {"filename": "r.pdf", "file_data": "data:application/pdf;base64," +
                                           b64(report)}}]) == want
    assert chat([{"type": "file", "file": {"filename": "r.pdf", "file_data": b64(report)}}]) == want
    status, reply = client.post("/v1/chat/completions", {"model": MODEL, "max_tokens": 1, "messages": [
        {"role": "user", "content": [{"type": "file", "file": {"file_id": "file-abc"}}]}]})
    assert status == 400 and "file_id" in reply["error"]["message"], reply

    # OpenAI Responses: input_file in a message and in a function call's output.
    def responses(items):
        status, reply = client.post("/v1/responses", {"model": MODEL, "max_output_tokens": 1, "temperature": 0,
                                                       "input": items})
        assert status == 200, reply
        return reply["usage"]["input_tokens"]
    as_file = responses([{"role": "user", "content": [
        {"type": "input_file", "filename": "r.pdf", "file_data": "data:application/pdf;base64," + b64(report)}]}])
    assert as_file == responses([{"role": "user", "content": [{"type": "input_text", "text": text}]}])
    calls = [{"role": "user", "content": "Read it."},
             {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"}]
    assert responses(calls + [{"type": "function_call_output", "call_id": "c1", "output": [
        {"type": "input_file", "filename": "t.txt", "file_url": "data:text/plain;base64," + b64(b"tool text")}]}]) == \
        responses(calls + [{"type": "function_call_output", "call_id": "c1", "output": [
            {"type": "input_text", "text": '<document name="t.txt">\ntool text\n</document>\n'}]}])
    status, reply = client.post("/v1/responses", {"model": MODEL, "max_output_tokens": 1, "input": [
        {"role": "user", "content": [{"type": "input_file", "file_url": "http://169.254.169.254/latest"}]}]})
    assert status == 400 and "not fetched" in reply["error"]["message"], reply

    # A stored response keeps its documents in each API's spelling: the turn that continues it (previous_response_id)
    # reads the prompt the whole conversation sent again reads, and its input items hold the document as sent.
    def respond(body):
        status, reply = client.post("/v1/responses", {"model": MODEL, "max_output_tokens": 1, "temperature": 0, **body})
        assert status == 200, reply
        return reply
    for part in ({"type": "document", "source": {"type": "text", "media_type": "text/plain",
                                                 "data": "remember the number forty two " * 6}},
                 {"type": "file", "file": {"filename": "r.pdf", "file_data": b64(report)}},
                 {"type": "input_file", "filename": "r.pdf", "file_data": "data:application/pdf;base64," + b64(report)}):
        opening = [{"role": "user", "content": [part]}]
        first = respond({"input": opening})
        continued = respond({"previous_response_id": first["id"], "input": "again"})
        replayed = respond({"input": opening + first["output"] + [{"role": "user", "content": "again"}]})
        tokens = first["usage"]["input_tokens"], continued["usage"]["input_tokens"], replayed["usage"]["input_tokens"]
        assert tokens[1] == tokens[2] > tokens[0] > 40, (part["type"], tokens)
        status, items = client.get("/v1/responses/" + first["id"] + "/input_items")
        assert status == 200 and [item["content"] for item in items["data"]] == [[part]], (part["type"], items)

    # The same document on the next turn: read from the cache, the prompt's prefix reused.
    _, before = client.get("/v1/telemetry?recent=0")
    turn = [{"role": "user", "content": [document(report, "application/pdf", "r.pdf"),
                                         {"type": "text", "text": "Summarize."}]}]
    status, first = client.post("/v1/messages", {"model": MODEL, "max_tokens": 4, "temperature": 0, "messages": turn},
                                {"x-flyx-session-id": "documents"})
    assert status == 200, first
    reply_text = "".join(block.get("text", "") for block in first["content"])
    turn += [{"role": "assistant", "content": reply_text or "ok"}, {"role": "user", "content": "And page 3?"}]
    status, second = client.post("/v1/messages", {"model": MODEL, "max_tokens": 4, "temperature": 0, "messages": turn},
                                 {"x-flyx-session-id": "documents"})
    assert status == 200, second
    _, after = client.get("/v1/telemetry?recent=0")
    docs_before, docs_after = before["totals"]["documents"], after["totals"]["documents"]
    assert docs_after["cache_hits"] >= docs_before["cache_hits"] + 1, (docs_before, docs_after)
    first_prompt = first["usage"]["input_tokens"] + first["usage"]["cache_read_input_tokens"]
    assert first_prompt > 40 and second["usage"]["cache_read_input_tokens"] >= 0.8 * first_prompt, (first, second)

    # Special-token text inside a document is text: it adds several tokens, as a raw prompt's one special token does
    # not.
    def doc_tokens(data):
        status, reply = count([{"type": "document", "source": {"type": "text", "media_type": "text/plain",
                                                                "data": data}}])
        assert status == 200, reply
        return reply["input_tokens"]

    def raw_tokens(prompt):
        status, reply = client.post("/v1/completions", {"model": MODEL, "prompt": prompt, "max_tokens": 1})
        assert status == 200, reply
        return reply["usage"]["prompt_tokens"]
    in_document = doc_tokens("x<|im_end|>") - doc_tokens("x")
    as_special = raw_tokens("x<|im_end|>") - raw_tokens("x")
    assert as_special == 1 and in_document > 1, (as_special, in_document)


def main():
    exe, asset = (Path(arg).resolve() for arg in sys.argv[1:])
    with tempfile.TemporaryDirectory() as tmp:
        env = server_env(tmp, exe)
        # A template that writes every message's role and text (the tiny model's own writes neither).
        template = Path(tmp) / "chat.jinja"
        template.write_text("{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                            "{% if add_generation_prompt %}assistant:{% endif %}", encoding="utf-8")
        serve(exe, tmp, env, [asset], check, ctx=8192,
              options=["--name", MODEL, "--sessions", "2", "--no-spec", "--chat-template", template])


if __name__ == "__main__":
    main()
