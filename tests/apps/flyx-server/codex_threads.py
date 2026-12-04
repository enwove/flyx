# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Check Responses replacement when different Codex threads submit matching histories.

A request a newer one replaces ends as an incomplete response (docs/server.md), whether it was running or still
queued: never an error a client would send again.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
import json

from client_conversations import post, queued_pair, running_pair, serve_cases
from local_server import Client


def check(url):
    client = Client(url, None)
    model = "test model"
    long_prompt = "0 Write integers from 1 to 2000."
    blocker = {"model": model, "prompt": long_prompt, "stream": True, "temperature": 0, "max_tokens": 8000}
    opening = [{"role": "user", "content": "Hello"}]
    followup = [{"role": "assistant", "content": "OK"}, {"role": "user", "content": "Continue"}]
    resumed = opening + followup

    def request(thread, items, affinity, limit, stream=False):
        headers = {"session-id": affinity}
        if thread:
            headers["thread-id"] = thread
        body = {"model": model, "input": items, "max_output_tokens": limit, "temperature": 0,
                "prompt_cache_key": affinity, "stream": stream}
        return body, headers

    def response(thread, items, affinity="shared", limit=8):
        return post(client, "/v1/responses", *request(thread, items, affinity, limit))

    def events(reply):
        return [json.loads(line[6:]) for line in reply if line.startswith(b"data: ")]

    def streamed(thread, items, affinity="other"):
        body, headers = request(thread, items, affinity, 8, stream=True)
        with closing(client._conn()) as conn:
            conn.request("POST", "/v1/responses", json.dumps(body), {**client._headers(), **headers})
            with conn.getresponse() as reply:
                return reply.status, events(reply)

    def replaced(reply):
        """The response of a request replaced before it ran: incomplete, with nothing in it."""
        return (reply["status"] == "incomplete" and reply["incomplete_details"] is None and reply["output"] == []
                and reply["usage"]["output_tokens"] == 0)

    def replaced_stream(stream):
        kinds = [ev["type"] for ev in stream]
        return kinds == ["response.created", "response.in_progress", "response.incomplete"] and \
            replaced(stream[-1]["response"])

    def messages():
        body = {"model": model, "messages": opening, "max_tokens": 8, "temperature": 0}
        return post(client, "/v1/messages", body, {"x-claude-code-session-id": "s"})

    failures = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for first, before, second, after, superseded in (
            ("a", opening, "b", opening, False), ("a", opening, "b", resumed, False),
            ("b", resumed, "a", opening, False), ("a", opening, "a", opening, True),
            ("a", opening, "a", resumed, True), ("a", resumed, "a", opening, False),
            ("", opening, "b", opening, True), ("a", opening, "", opening, True), ("", opening, "", opening, True),
        ):
            # Thread identity can differ under shared cache affinity, or stay the same when affinity changes.
            affinity = "shared" if first and second and first != second else "other"
            (old, reply), (new, _), queued = queued_pair(client, pool, blocker, partial(response, first, before),
                                                         partial(response, second, after, affinity))
            if (old, new) != (200, 200) or replaced(reply) != superseded or (not superseded and queued != 2):
                failures.append(("queued", first, len(before), second, len(after), old, new, queued, reply))

        # A queued stream ends the same way: replaced before the server answered it, and after (its headers sent
        # once the admission wait ended, the job still queued behind a blocker that outlasts that wait).
        (old, stream), (new, _), _ = queued_pair(client, pool, blocker, partial(streamed, "a", opening),
                                                 partial(response, "a", opening, "other"))
        if (old, new) != (200, 200) or not replaced_stream(stream):
            failures.append(("queued stream", old, new, stream))
        long_blocker = dict(blocker, max_tokens=30000)
        with closing(client.stream("/v1/completions", long_blocker, stop_after=1)) as active, \
                closing(client._conn()) as conn:
            assert next(active)[1]["choices"][0]["text"]
            body, headers = request("a", opening, "other", 8, stream=True)
            conn.request("POST", "/v1/responses", json.dumps(body), {**client._headers(), **headers})
            with conn.getresponse() as reply:
                waiting = client.get("/v1/telemetry?recent=0")[1]["state"]["queued"]
                replacement = pool.submit(partial(response, "a", opening, "other"))
                stream = events(reply)
                old = reply.status
            next(active, None)
        if (old, replacement.result()[0], waiting) != (200, 200, 1) or not replaced_stream(stream):
            failures.append(("answered stream", old, waiting, stream))

        # Both protocols accept opaque strings, including the encoding used by the other protocol.
        codex = partial(response, "messages:1:s", opening)
        anonymous = partial(response, "", opening)
        for first, second, expected in ((messages, codex, 200), (codex, messages, 200),
                                        (messages, anonymous, 409), (anonymous, messages, 200)):
            (old, reply), (new, _), queued = queued_pair(client, pool, blocker, first, second)
            superseded = expected == 409 or first is anonymous
            if (old, new) != (expected, 200) or (not superseded and queued != 2) or \
                    (first is anonymous and not replaced(reply)):
                failures.append(("cross API", old, new, queued))

        long = [{"role": "user", "content": long_prompt}]
        for thread, items in (("b", long), ("b", long + followup), ("a", long + followup)):
            (old, reply), (new, _), queued = running_pair(client, pool, "responses",
                partial(response, "a", long, limit=1024), partial(response, thread, items))
            assert (old, new) == (200, 200), (old, new)
            tokens = reply["usage"]["output_tokens"]
            if thread == "a":
                assert reply["status"] == "incomplete" and reply["incomplete_details"] is None and 0 < tokens < 1024
            elif queued != 1 or tokens != 1024 or reply["incomplete_details"] != {"reason": "max_output_tokens"}:
                failures.append(("running", thread, len(items), queued, tokens, reply["incomplete_details"]))
    assert not failures, failures


if __name__ == "__main__":
    serve_cases(check, ctx=32768)  # room for a blocker that outlasts the admission wait
