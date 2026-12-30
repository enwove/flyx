# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Exercise the reference on the tiny EAGLE-4 drafters (tests/e2e/make_tiny.py make_eagle4)."""
import sys
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "python" / "reference"))
from flyx_ref import greedy_plain, greedy_spec  # noqa: E402
from flyx_ref.load import load  # noqa: E402


def check_reference(assets):
    prompts = [[5, 17, 33, 9], [7, 3, 99, 12, 1, 2]]
    for name in ("tiny_eagle4.flyx", "tiny_eagle4_window.flyx"):
        target, draft, _, _ = load(str(assets / name))
        for pr in prompts:
            plain, _ = greedy_plain(target, pr, 40)
            for width in (1, 3, 7, 15):
                spec, rounds = greedy_spec(target, draft, pr, 40, width=width)
                assert spec == plain and all(len(r["drafts"]) == width for r in rounds), (name, width)
            # drafts from the true continuation, wrong at every fifth position: rounds accept 0..width drafts
            arr = list(pr) + plain
            arr = [t if i < len(pr) or i % 5 != 2 else (t + 1) % target.cfg.vocab for i, t in enumerate(arr)]
            oracle = lambda pos, d, arr=arr: arr[pos] if pos < len(arr) else 0  # noqa: E731
            spec, rounds = greedy_spec(target, draft, pr, 40, width=7, oracle=oracle)
            assert spec == plain and max(r["n"] for r in rounds) >= 3, [r["n"] for r in rounds]


def check_candidates(assets):
    """The draft is the head's best of the candidates: the full head's best when it is among them, else not."""
    target, draft, _, _ = load(str(assets / "tiny_eagle4.flyx"))
    st = draft.new_state()
    pr = [5, 17, 33, 9, 300, 301, 302, 303]
    _, tapped, _ = target.forward(pr, target.new_state(), taps=draft.cfg.taps)
    draft.context(st, torch.cat([tapped[t] for t in draft.cfg.taps], dim=-1), pr)
    among = missed = 0
    h, tok = st.pending, 42
    for i in range(32):
        d, h, logits, cand = draft.step(st, h, tok, st.pos - 1 + i)
        best = int(torch.argmax(logits))
        assert d in cand.tolist() and logits[d] == logits[cand].max()
        among += best in cand.tolist()
        missed += best not in cand.tolist()
        assert (best == d) == (best in cand.tolist())
        tok = d
    assert among > 0 and missed > 0, f"the head's best among the candidates at {among} steps, not at {missed}"
    # every rough score tied: the candidates are the lowest ids
    draft.W["cand_up"] = torch.zeros_like(draft.W["cand_up"])
    _, _, _, cand = draft.step(st, h, tok, st.pos - 1 + 32)
    assert cand.tolist() == list(range(draft.cfg.n_cands))
    return among, missed


def check_window(assets):
    """A window wider than the sequence is no window; a narrower one changes the drafts past it."""
    target, draft, _, _ = load(str(assets / "tiny_eagle4_window.flyx"))
    pr = [5, 17, 33, 9]
    plain, _ = greedy_plain(target, pr, 40)

    def drafts(window):
        draft.cfg.window = window
        return [r["drafts"] for r in greedy_spec(target, draft, pr, 40, width=3)[1]]

    full, wide, narrow = drafts(0), drafts(1000), drafts(24)
    assert full == wide
    assert narrow[:5] == full[:5] and narrow != full  # the first rounds' positions sit inside the window


def main(assets):
    check_reference(assets)
    among, missed = check_candidates(assets)
    check_window(assets)
    print(f"eagle4 reference: ok (the head's best among the candidates at {among} of {among + missed} steps)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
