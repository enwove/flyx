# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Where should a request end?  Placement policies compared on request traces, from measure.py's costs.

A placement is an expert split and a prefill pass width (a state).  A request (prompt L tokens, reply N tokens)
starting in state x prefills in state p and decodes in state d, and the next request starts in d:

    cost = move(x -> p) + prefill_p(L) + move(p -> d) + N * decode_d(L)

move() charges every expert a layer that leaves the GPU at the measured down cost and every one that comes back at
the up cost, plus --width-ms when the pass width changes.  This is a metrical task system: the policies differ in
what they know and where they let a request end.

    stay        every request prefills and decodes at the load's split R0 (no moves)
    return      the 2D offload planner's rule: start and end at R0, prefill wherever the round trip pays
    myopic      free end, the request's own reply length known, the future ignored
    ski         prefill as `return`, decode where it prefilled and go back mid-reply once the reply has lost
                what the way back costs (needs a switch point inside decode); no reply length, no forecast
    forecast    free end, this request's reply length known (max_tokens); the next requests forecast by which
                request followed which among the last 16 (a Markov chain), each placed knowing itself: a
                stochastic dynamic program over 8 requests, its first step taken, planned again every request
    optimum     the whole trace known in advance (dynamic programming): the bound no policy beats

    python bench/placement/simulate.py results/local/costs.json [more costs.json ...]
"""
import argparse, json, random, sys


class Model:
    def __init__(self, costs, width_ms=50.0, move_scale=1.0):
        self.S = [s for s in costs["states"] if not s["refused"]]
        r0 = costs["r0"]
        self.down = r0["down_ms_per_expert"] or 0.0
        self.up = r0["up_ms_per_expert"] or 0.0
        self.wid, self.k = width_ms, move_scale
        match = [i for i, s in enumerate(self.S) if s["experts"] == r0["experts"] and s["width"] == r0["width"]]
        self.r0 = match[0] if match else max(range(len(self.S)), key=lambda i: self.S[i]["experts"])
        self._C = {}

    def move(self, a, b):
        if a == b:
            return 0.0
        A, B = self.S[a], self.S[b]
        d = A["experts"] - B["experts"]
        return self.k * ((self.down * d if d > 0 else self.up * -d) + (self.wid if A["width"] != B["width"] else 0))

    def prefill(self, s, L):  # linear through the measured short and long prompts
        st = self.S[s]
        x0, y0, x1, y1 = st["chat_L"], st["chat_prefill_ms"], st["doc_L"], st["doc_prefill_ms"]
        return y0 + (y1 - y0) * (L - x0) / (x1 - x0)

    def dec(self, s, L):  # a token's decode time, between the short and the long prompt's
        st = self.S[s]
        w = min(1.0, max(0.0, (L - st["chat_L"]) / (st["doc_L"] - st["chat_L"])))
        return st["dec_short_ms"] + w * (st["dec_long_ms"] - st["dec_short_ms"])

    def req(self, x, p, d, r):
        return self.move(x, p) + self.prefill(p, r[0]) + self.move(p, d) + r[1] * self.dec(d, r[0])

    def C(self, r):
        """C[x][d]: request r's least cost from state x when it ends in d (its prefill state chosen best)."""
        if r not in self._C:
            n = len(self.S)
            self._C[r] = [[min(self.req(x, p, d, r) for p in range(n)) for d in range(n)] for x in range(n)]
        return self._C[r]


def stay(m, tr):
    return sum(m.req(m.r0, m.r0, m.r0, r) for r in tr)


def go_and_return(m, tr):
    n = len(m.S)
    return sum(min(m.req(m.r0, p, m.r0, r) for p in range(n)) for r in tr)


def myopic(m, tr):
    x, tot = m.r0, 0.0
    for r in tr:
        c, x = min((c, d) for d, c in enumerate(m.C(r)[x]))
        tot += c
    return tot


def ski(m, tr):
    n, x, tot = len(m.S), m.r0, 0.0
    for L, N in tr:
        p = min(range(n), key=lambda q: m.move(x, q) + m.prefill(q, L) + m.move(q, m.r0))
        tot += m.move(x, p) + m.prefill(p, L)
        extra, back = m.dec(p, L) - m.dec(m.r0, L), m.move(p, m.r0)
        t = N if p == m.r0 or extra <= 0 else min(N, int(back // extra) + 1)  # tokens decoded at p
        tot += t * m.dec(p, L)
        if t < N:
            tot, x = tot + back + (N - t) * m.dec(m.r0, L), m.r0
        else:
            x = p
    return tot


def forecast(m, tr, history=16, horizon=8):
    """Online, free end.  The next requests are forecast by which request followed which among the last `history`
    (a first-order Markov chain over the requests seen: bursts and alternation are what it learns); each is placed
    knowing itself.  A stochastic dynamic program over `horizon` requests gives the end state's expected future,
    and this request ends where its own cost plus that is least.  Planned again at every request."""
    n, x, tot, past = len(m.S), m.r0, 0.0, []
    for r in tr:
        recent = past[-history:]
        follows = {}
        for prev, nxt in zip(recent, recent[1:] + [r]):
            follows.setdefault(prev, []).append(nxt)
        kinds = set(recent) | {r}
        nexts = {k: follows.get(k) or recent or [r] for k in kinds}  # unseen successors: the recent mix
        J = {k: [0.0] * n for k in kinds}  # J[k][s]: expected cost of what follows a request k that ends in s
        for _ in range(horizon):
            J = {k: [sum(min(c + j for c, j in zip(m.C(q)[s], J[q])) for q in nexts[k]) / len(nexts[k])
                     for s in range(n)] for k in kinds}
        row = m.C(r)[x]
        d = min(range(n), key=lambda d: row[d] + J[r][d])
        tot += row[d]
        x = d
        past.append(r)
    return tot


def optimum(m, tr):
    n, INF = len(m.S), float("inf")
    V = [0.0 if s == m.r0 else INF for s in range(n)]
    for r in tr:
        C = m.C(r)
        V = [min(V[x] + C[x][d] for x in range(n) if V[x] < INF) for d in range(n)]
    return min(V)


POLICIES = [("stay", stay), ("return", go_and_return), ("myopic", myopic), ("ski", ski), ("forecast", forecast),
            ("optimum", optimum)]
TRACES = ["docs only", "bursts of 16", "bursts of 4", "alternating", "80% docs", "50% docs", "20% docs"]


def trace(kind, rng, doc, chat, n=64):
    if kind == "docs only":
        return [doc] * n
    if kind.startswith("bursts of "):
        k = int(kind.split()[2])
        return [doc if (i // k) % 2 == 0 else chat for i in range(n)]
    if kind == "alternating":
        return [doc if i % 2 == 0 else chat for i in range(n)]
    p = int(kind.split("%")[0]) / 100
    return [doc if rng.random() < p else chat for _ in range(n)]


def compare(m, doc, chat, seeds=5):
    rows = []
    for kind in TRACES:
        tot = {name: 0.0 for name, _ in POLICIES}
        for s in range(seeds if "%" in kind else 1):
            tr = trace(kind, random.Random(s), doc, chat)
            for name, f in POLICIES:
                tot[name] += f(m, tr)
        rows.append((kind, tot))
    return rows


def table(m, rows, title):
    out = [f"\n**{title}** (total time against `return`; negative is faster)\n",
           "| trace | " + " | ".join(n for n, _ in POLICIES) + " |", "|---" * (len(POLICIES) + 1) + "|"]
    for kind, tot in rows:
        out.append(f"| {kind} | " + " | ".join(f"{tot[n] / tot['return'] * 100 - 100:+.1f}%" for n, _ in POLICIES)
                   + " |")
    return "\n".join(out)


def report(costs, width_ms):
    m = Model(costs, width_ms)
    r0 = m.S[m.r0]
    lines = [f"### {costs['device']} ({costs['platform']}), {costs['model']}, budget "
             f"{costs['budget_gb'] or 'the card'} GB",
             f"\nR0 {r0['experts']} of {costs['r0']['n_experts']} experts a layer, {r0['width']}-row passes. "
             f"Moves: {m.down:.1f} ms an expert a layer down, {m.up:.1f} ms back.\n",
             "| experts | width | prefill (ms) | decode long / short (ms a token) |", "|---|---|---|---|"]
    for s in costs["states"]:
        lines.append(f"| {s['experts']} | {s['width']} | " + ("refused |  |" if s["refused"] else
                     f"{s['doc_prefill_ms']:.0f} ({s['doc_L']:.0f} tok) | {s['dec_long_ms']:.1f} / "
                     f"{s['dec_short_ms']:.1f} |"))
    L = round(r0["doc_L"])
    for n_doc in (16, 64, 256):
        lines.append(table(m, compare(m, (L, n_doc), (27, 512)),
                           f"doc {L}-token prompt, {n_doc}-token reply; chat 27-token prompt, 512-token reply"))
    mm = Model(costs, width_ms, move_scale=2.0)
    lines.append(table(mm, compare(mm, (L, 64), (27, 512)), "moves twice as dear, doc reply 64"))
    lines.append(table(m, compare(m, (8000, 64), (27, 512)), "doc 8000-token prompt (interpolated), reply 64"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("costs", nargs="+")
    ap.add_argument("--width-ms", type=float, default=50.0, help="a pass width change's cost (not measured)")
    a = ap.parse_args()
    for path in a.costs:
        print(report(json.load(open(path)), a.width_ms) + "\n")


if __name__ == "__main__":
    main()
