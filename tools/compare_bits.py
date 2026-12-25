# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Two runs of cuda_op_test --bits: the kernels' outputs bit for bit.

    python tools/compare_bits.py BASE NEW [--again BASE2] [--skip-test REGEX ...] [--partial]

BASE and NEW are the files `cuda_op_test --bits FILE` writes, on one GPU and one build configuration, from the tree
before a change and after it.  Each line is "<seed key> #<n> <hash>": the FNV-1a 64 hash of the n-th buffer a test
copied back from the device since its seed() (docs/testing.md).  A line is named by its key, its copy number and
how many times the same key and number came before it in the file, so a test run twice keeps both runs apart.

Every line BASE has must be in NEW with the same hash; lines only NEW has are new tests (counted, not compared).
--again BASE2, a second run of the base tree, names the tests whose copies differ from run to run (an atomic's
order, an unwritten pad, a test that races a CPU thread and takes another path when it loses): every copy of such a
test (its seed key) is listed and not compared.  --skip-test REGEX leaves out the tests whose seed key it matches
(re.search), for tests whose copies depend on timing even where two base runs happened to agree (the hybrid pool's
"in time" rounds under a loaded CPU).  --partial: NEW is a run of some shards or filters only, so a test NEW never
ran is not missing (a test it ran must still have every copy).  Exit 0 when the bits are equal, 1 when they are not,
2 on a file that is not such a file.
"""
from __future__ import annotations

import argparse
import re
import sys


def read_bits(path: str) -> dict[tuple[str, int], str]:
    """{(key #n, occurrence): hash} in the file's order."""
    lines: dict[tuple[str, int], str] = {}
    seen: dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line:
                continue
            name, _, digest = line.rpartition(" ")
            if not name or " #" not in name or len(digest) != 16:
                raise ValueError(f"{path}:{number}: not a --bits line: {line!r}")
            occurrence = seen.get(name, 0)
            seen[name] = occurrence + 1
            lines[(name, occurrence)] = digest
    return lines


def test_of(entry: tuple[str, int]) -> str:
    """The seed key a copy was made under (its name without the copy number)."""
    return entry[0].rpartition(" #")[0]


def label(entry: tuple[str, int]) -> str:
    name, occurrence = entry
    return name if occurrence == 0 else f"{name} (run {occurrence + 1})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base")
    parser.add_argument("new")
    parser.add_argument("--again", metavar="BASE2",
                        help="a second run of the base tree (tests whose copies vary run to run)")
    parser.add_argument("--skip-test", action="append", default=[], metavar="REGEX",
                        help="leave out the tests whose seed key matches (may repeat)")
    parser.add_argument("--partial", action="store_true", help="NEW ran some shards or filters only")
    parser.add_argument("--show", type=int, default=40, help="differences listed (default 40)")
    args = parser.parse_args(argv)
    try:
        base, new = read_bits(args.base), read_bits(args.new)
        again = read_bits(args.again) if args.again else {}
    except (OSError, ValueError) as error:
        print(f"compare_bits: {error}", file=sys.stderr)
        return 2
    varying_tests = {test_of(entry) for entry in set(base) | set(again)
                     if again and base.get(entry) != again.get(entry)}
    skips = [re.compile(pattern) for pattern in args.skip_test]
    skipped = {test_of(entry) for entry in set(base) | set(new) if any(p.search(test_of(entry)) for p in skips)}
    if args.partial:  # the tests NEW did not run are left out like skipped ones
        ran = {test_of(entry) for entry in new}
        skipped |= {test_of(entry) for entry in base if test_of(entry) not in ran}
    unstable = {entry for entry in set(base) | set(new) if test_of(entry) in varying_tests | skipped}
    changed = [entry for entry, digest in base.items() if entry not in unstable and new.get(entry, digest) != digest]
    missing = [entry for entry in base if entry not in new and entry not in unstable]
    added = sum(1 for entry in new if entry not in base and entry not in unstable)
    compared = sum(1 for entry in base if entry not in unstable) - len(missing)
    for test in sorted(varying_tests):
        print(f"varies run to run (not compared): {test}")
    for entry in changed[: args.show]:
        print(f"DIFFERENT: {label(entry)}: {base[entry]} -> {new[entry]}")
    for entry in missing[: args.show]:
        print(f"MISSING in {args.new}: {label(entry)}")
    hidden = max(0, len(changed) - args.show) + max(0, len(missing) - args.show)
    if hidden:
        print(f"... and {hidden} more")
    print(f"{compared - len(changed)} of {compared} copies equal, {len(changed)} different, {len(missing)} missing, "
          f"{len(varying_tests)} tests varying run to run and {len(skipped)} skipped ({len(unstable)} copies), "
          f"{added} new")
    return 1 if changed or missing else 0


if __name__ == "__main__":
    sys.exit(main())
