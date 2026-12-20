# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""No register of a CUDA build's PTX is read before its function computes it.

    python tools/check_ptx.py BUILD [--nvcc NVCC] [--arch 80,89,90,100,120] [--units REGEX] [-j N] [--keep DIR]
    python tools/check_ptx.py --ptx FILE.ptx [FILE.ptx ...] [-j N]

Why.  CUDA 13.4's NVVM (its straight-line strength reduction) based a staging loop's shared memory destination
&S.rows[r] (a stride of 544 bytes) on &sm.rids[r] (the same r, a stride of 4) and put the sum ahead of the
instruction that computes &sm.rids[r]: the destination read a register nothing had written yet, and
k_moe_mxfp4_mxfp8_mma's cp.async wrote outside its tiles (compute-sanitizer: misaligned and out-of-bounds shared
writes; then Xid 13).  The MoE and flash kernels' staging loops index their destinations through opaque()
(backends/cuda/kernels/common/device.cuh) against it; this scan looks for such reads in every unit's PTX (what it finds
and what it cannot tell: below).

BUILD: a configured CMake build tree of the CUDA backend (Ninja; nothing need be built: the generated headers the
units include are made first).  Each CUDA translation unit's compile command (`ninja -t commands`, without a launcher
such as ccache) runs with -ptx in place of -c, once for each architecture it is built for (that architecture's PTX,
compute_XX), into a temporary directory or DIR (--keep).  --nvcc runs NVCC in the command's compiler's place (a
toolkit other than the one the tree was configured with); --arch gives architectures in place of each unit's own (a
unit built for an architecture-specific target, sm_120a's, keeps its own); --units keeps the units whose object path
(with / on every system) matches REGEX.  --ptx scans PTX files made otherwise (nvcc -keep, or --keep's).

The scan: each .entry and .func in basic blocks (a label starts one; bra, brx.idx with its .branchtargets, ret, exit
and trap end one), then two forward data flows of the registers some path from the entry has written: over every
path, and over the paths that take no loop round (a depth-first search's back edges left out: a loop's first
iteration).  A finding is a read of a register the function writes somewhere, at a point
- no path has written it (13.4's sum, ahead of the staging loop), or
- only a loop's earlier iteration has, where an address is made of it (the register in a memory operand, or read by
  an instruction an address is computed from; not a predicate): the same misorder in a loop's body, which gives its
  first iteration a garbage address and every other the iteration before's.
A register the function never writes (NVVM's undefined values, read where any value serves) is none.  So is a read of
anything but an address that only a loop's earlier iteration has written: NVVM leaves values undefined on a loop's
first iteration that the program uses from the second alone (the GGML block GEMMs' float32 accumulators, thousands of
such reads), and the scan cannot tell those from a misorder.  Nor can it tell a misordered read of a register that a
path taking no loop round has written (ahead of the loop, say): that read takes the earlier value, as a value carried
round the loop does.  Each finding on a line (the file and line, the function, the register, the instruction, a line
that writes it), then a summary.  Exit status: 0 none, 1 findings, 2 a unit that did not compile.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile

FUNC = re.compile(r"^\s*(?:\.visible\s+|\.weak\s+|\.extern\s+)*\.(entry|func)\s+(?:\([^)]*\)\s*)?([$\w]+)")
LABEL = re.compile(r"^([$\w.]+):(?!:)\s*(.*)$", re.S)  # not an opcode's state space (ld.shared::cta)
PRED = re.compile(r"^@!?([%$\w]+)\s+(.*)$", re.S)  # a register (%p1), or inline asm's own predicate (p)
REG_DECL = re.compile(r"\.reg\s+\.(\w+)\s+%([A-Za-z_]+)<\d+>")  # (type, prefix)
OPERAND = re.compile(r"(?:\{[^}]*\}|\[[^\]]*\]|\([^)]*\)|[^,{\[(])+")
# Instructions whose first operand is a register they read: brx.idx's index, nanosleep's time, stackrestore's pointer,
# tcgen05.dealloc's address, a barrier's id (bar and barrier; bar.red and barrier.red write theirs).  Any other
# instruction writes a first operand that holds registers but a memory operand (a store's, cp.async's address); one
# that holds none (a label, an immediate, a sink) is neither.
READS_FIRST = ("brx", "nanosleep", "stackrestore", "tcgen05.dealloc")
LINE_DIRECTIVES = (".loc", ".file")  # directives of a line, without a semicolon
UNWRITTEN, EARLIER = "unwritten", "earlier"  # a finding's kind


def operands(text: str) -> list[str]:
    """An instruction's operands: commas inside {}, [] and () do not split."""
    return [o.strip() for o in OPERAND.findall(text) if o.strip()]


def has_destination(op: str, first: str) -> bool:
    """Whether an instruction's first operand is a register it writes."""
    if first.startswith("["):
        return False
    if op.split(".", 1)[0] in ("bar", "barrier"):
        return ".red" in op
    return not op.startswith(READS_FIRST)


def functions(lines: list[str]):
    """(name, [(line number, text without its comment)]) of each function with a body."""
    i = 0
    while i < len(lines):
        m = FUNC.match(lines[i])
        if not m:
            i += 1
            continue
        name, j = m.group(2), i
        while j < len(lines) and "{" not in lines[j].split("//", 1)[0]:
            if lines[j].split("//", 1)[0].rstrip().endswith(";"):
                break  # a declaration
            j += 1
        if j >= len(lines) or "{" not in lines[j].split("//", 1)[0]:
            i = j + 1
            continue
        depth, k, body = 0, j, []
        while k < len(lines):
            s = lines[k].split("//", 1)[0]
            depth += s.count("{") - s.count("}")
            body.append((k + 1, s))
            if depth <= 0:
                break
            k += 1
        yield name, body
        i = k + 1


def statements(body: list[tuple[int, str]]):
    """(line, ("label", name)) and (line, ("stmt", text)) of a function body in order: its own braces and scope braces
    (inline asm's) dropped, line directives (.loc) dropped, a statement of several lines (a call's) joined."""
    pending, start = "", 0
    for idx, (ln, s) in enumerate(body):
        if idx == 0:
            s = s.split("{", 1)[1]
        while True:
            s = s.strip()
            if not s or s.startswith(LINE_DIRECTIVES):
                break
            if not pending:
                if s[0] in "{}":
                    s = s[1:]
                    continue
                m = LABEL.match(s)
                if m:
                    yield ln, ("label", m.group(1))
                    s = m.group(2)
                    continue
            cut = s.find(";")
            if cut < 0:
                if not pending:
                    start = ln
                pending += " " + s
                break
            yield (start if pending else ln), ("stmt", (pending + " " + s[:cut]).strip())
            pending, s = "", s[cut + 1:]


def analyze(path: str, text: str) -> list[tuple]:
    """The findings of PTX text: (path, function, register, line, instruction, a line that writes it, its kind:
    UNWRITTEN or EARLIER)."""
    findings = []
    for name, body in functions(text.split("\n")):
        decls = [d for _, s in body for d in REG_DECL.findall(s)]
        prefixes = {p for _, p in decls}
        if not prefixes:
            continue
        rx = re.compile(r"%(?:" + "|".join(sorted(prefixes, key=len, reverse=True)) + r")\d+\b")
        pred_prefixes = {p for t, p in decls if t == "pred"}

        def predicate(reg):
            return reg[1:].rstrip("0123456789") in pred_prefixes

        bit: dict[str, int] = {}  # a bit for each register the function writes

        def mask(regs):
            m = 0
            for r in regs:
                m |= 1 << bit.setdefault(r, len(bit))
            return m

        def block():
            return {"ins": [], "to": [], "tables": [], "falls": True}

        blocks, labels, tables, last_label = [block()], {}, {}, None
        for ln, (kind, item) in statements(body):
            if kind == "label":  # labels one after another name one block
                if blocks[-1]["ins"]:
                    blocks.append(block())
                labels[item], last_label = len(blocks) - 1, item
                continue
            if item.startswith("."):
                if item.startswith(".branchtargets") and last_label is not None:
                    tables[last_label] = [t.strip() for t in item[len(".branchtargets"):].split(",") if t.strip()]
                continue
            pred, st = None, item
            m = PRED.match(item)
            if m:
                pred, st = m.group(1), m.group(2).strip()
            parts = st.split(None, 1)
            op, ops = parts[0], operands(parts[1]) if len(parts) > 1 else []
            uses, defs = ([pred] if pred else []), []
            if op.startswith("call"):  # call (results), function, (arguments)[, prototype]
                for k, o in enumerate(ops):
                    (defs if k == 0 and o.startswith("(") and len(ops) > 1 else uses).extend(rx.findall(o))
            elif ops and has_destination(op, ops[0]):
                defs += rx.findall(ops[0])
                for o in ops[1:]:
                    uses += rx.findall(o)
            else:
                for o in ops:
                    uses += rx.findall(o)
            mem = [r for o in ops if o.startswith("[") for r in rx.findall(o)]  # read as addresses
            cur = blocks[-1]
            cur["ins"].append((ln, item, uses, mask(defs), defs, mem))
            ends = op.startswith("bra") or op.startswith("brx") or op.split(".", 1)[0] in ("ret", "exit", "trap")
            if op.startswith("bra"):
                cur["to"].append(ops[0] if ops else "")
            elif op.startswith("brx"):
                cur["tables"].append(ops[1] if len(ops) > 1 else "")
            if ends:
                cur["falls"] = pred is not None
                blocks.append(block())
        n = len(blocks)
        succ = [[] for _ in range(n)]
        for bi, b in enumerate(blocks):
            succ[bi] += [labels[t] for t in b["to"] if t in labels]
            for table in b["tables"]:
                succ[bi] += [labels[t] for t in tables.get(table, ()) if t in labels]
            if b["falls"] and bi + 1 < n:
                succ[bi].append(bi + 1)
        written = [0] * n
        for bi, b in enumerate(blocks):
            for ins in b["ins"]:
                written[bi] |= ins[3]
        # A depth-first search from the entry: the blocks it reaches, and the edges but those back to a block on its
        # path (a loop's back edges), the blocks in an order that puts each after those such edges come from
        state, forward, order = [0] * n, [[] for _ in range(n)], []  # state 0: unseen, 1: on the path, 2: done
        stack = [(0, iter(succ[0]))]
        state[0] = 1
        while stack:
            v, it = stack[-1]
            w = next(it, None)
            if w is None:
                state[v] = 2
                order.append(v)
                stack.pop()
            elif state[w] != 1:
                forward[v].append(w)
                if state[w] == 0:
                    state[w] = 1
                    stack.append((w, iter(succ[w])))
        reach = [s == 2 for s in state]
        preds = [[] for _ in range(n)]
        for bi in range(n):
            if reach[bi]:
                for s2 in succ[bi]:
                    preds[s2].append(bi)
        may = [0] * n  # the registers some path from the entry has written at a block's start
        changed = True
        while changed:
            changed = False
            for bi in range(n):  # the entry's too: a loop's head may be the first block
                if reach[bi]:
                    m = 0
                    for p in preds[bi]:
                        m |= may[p] | written[p]
                    if m != may[bi]:
                        may[bi], changed = m, True
        first = [0] * n  # ... some path that takes no loop round has (a loop's first iteration)
        for v in reversed(order):
            out = first[v] | written[v]
            for w in forward[v]:
                first[w] |= out
        # The registers an address is computed from: those a memory operand holds, and those each such register is
        # written from, but predicates (which choose)
        addr: set[str] = set()
        sources: dict[str, list] = {}  # a register's writers' reads
        for b in blocks:
            for _, _, uses, _, defs, mem in b["ins"]:
                addr.update(mem)
                for d in defs:
                    sources.setdefault(d, []).append(uses)
        work = list(addr)
        while work:
            for uses in sources.get(work.pop(), ()):
                for u in uses:
                    if u not in addr and not predicate(u):
                        addr.add(u)
                        work.append(u)
        for bi, b in enumerate(blocks):
            if not reach[bi]:
                continue
            have, have_first = may[bi], first[bi]
            for idx, (ln, item, uses, dm, defs, mem) in enumerate(b["ins"]):
                into_address = any(d in addr for d in defs)
                for u in uses:
                    ub = 1 << bit[u] if u in bit else 0  # 0: a register the function never writes
                    if not ub or have_first & ub:
                        continue
                    if not have & ub:
                        kind = UNWRITTEN
                    elif (u in mem or into_address) and not predicate(u):
                        kind = EARLIER  # a loop's earlier iteration alone has written it, and an address is made of it
                    else:
                        continue
                    later = next((l2 for l2, _, _, d2, _, _ in b["ins"][idx + 1:] if d2 & ub), None)
                    if later is None:
                        later = next((l2 for b2 in blocks for l2, _, _, d2, _, _ in b2["ins"] if d2 & ub), None)
                    findings.append((path, name, u, ln, " ".join(item.split()), later, kind))
                have |= dm
                have_first |= dm
    return findings


def describe(finding: tuple) -> str:
    """A finding's line: the file and line, the function, the register, the instruction, a line that writes it."""
    path, func, reg, ln, insn, later, kind = finding
    what = ("where no path has written it" if kind == UNWRITTEN
            else "into an address where only a loop's earlier iteration has written it")
    return f"{path}:{ln}: {func}: {reg} read {what}: {insn}" + (f" (written at line {later})" if later else "")


def analyze_file(path: str) -> list[tuple]:
    with open(path, encoding="utf-8", errors="replace") as f:
        return analyze(path, f.read())


GENCODE = re.compile(r"""["']?(?:--generate-code|-gencode)[= ]arch=compute_(\w+),code=(?:\[[^\]]*\]|[\w,]+)["']?""")
NVCC = re.compile(r"(?:(?<=\s)|^)(\S*?nvcc(?:\.exe)?)(?=\s)")


def ptx_commands(command: str, out_stem: str, archs=None, nvcc=None) -> list[tuple[str, str, str]]:
    """A unit's compile command made into PTX commands: (architecture, command, PTX path) for each architecture it is
    built for, `archs` in place of its own unless its own name an architecture-specific target (sm_120a)."""
    own = list(dict.fromkeys(GENCODE.findall(command)))
    if not own:
        raise ValueError("no --generate-code in the command: " + command[:300])
    if archs and not any(a[-1:] in ("a", "f") for a in own):
        own = list(dict.fromkeys(archs))
    base = GENCODE.sub("", command)
    base = re.sub(r"\s-MD\s+-MT\s+\S+\s+-MF\s+\S+", "", base)
    base = re.sub(r"\s-MM?D(?=\s)|\s-M[FT]\s+\S+", "", base + " ").rstrip()
    if not re.search(r"\s-c\s", base + " "):
        raise ValueError("no -c in the command: " + command[:300])
    compiler = NVCC.search(base)
    if compiler:
        base = base[compiler.start(1):]  # a launcher before it (ccache) left out
    if nvcc:
        if not compiler:
            raise ValueError("no nvcc in the command: " + command[:300])
        base = NVCC.sub(lambda _: nvcc, base, count=1)
    out = []
    for arch in own:
        ptx = f"{out_stem}.compute_{arch}.ptx"
        flag = f' "--generate-code=arch=compute_{arch},code=[compute_{arch}]" -ptx'
        cmd = re.sub(r"\s-c(?=\s)", lambda _: flag, base + " ", count=1).rstrip()
        cmd, n = re.subn(r"(\s-o\s+)\S+", lambda m: m.group(1) + f'"{ptx}"', cmd, count=1)
        if not n:
            raise ValueError("no -o in the command: " + command[:300])
        out.append((arch, cmd, ptx))
    return out


def unit_stem(obj: str) -> str:
    """A unit's name from its object's path: .../CMakeFiles/<target>.dir/<path>.cu.o: <target>__<path, _ for />."""
    name = slashes(obj).split("CMakeFiles/", 1)[-1]
    return re.sub(r"\.cu\.(o|obj)$", "", name).replace(".dir/", "__").replace("/", "_")


def slashes(path: str) -> str:
    """A path with / for each \\: ninja prints a node's path with / (`-t targets`, canonical) but a command's $out as
    the build file wrote it (`-t commands`: \\ on Windows), so the two compare only so."""
    return path.replace("\\", "/")


def cuda_objects(targets: str) -> list[str]:
    """The CUDA units' objects of `ninja -t targets all`'s output, with / (slashes)."""
    return sorted({slashes(line.split(": ", 1)[0]) for line in targets.splitlines()
                   if re.search(r"\.cu\.(o|obj):", line)})


def unit_commands(commands: str, objs) -> tuple[dict[str, str], list[str]]:
    """`ninja -t commands`'s output for the objects `objs` (with /): ({each object: its compile command, by its -o},
    [the other commands, in order: what the units need first, the generated tables])."""
    wanted, by_obj, before = set(objs), {}, []
    for c in commands.splitlines():
        m = re.search(r"\s-o\s+(\S+)", c)
        o = slashes(m.group(1).strip("\"'")) if m else None
        if o in wanted and o not in by_obj:
            by_obj[o] = c
        elif c.strip():
            before.append(c)
    missing = sorted(wanted - by_obj.keys())
    if missing:
        raise SystemExit(f"check_ptx: no compile command writes {missing[0]}" +
                         (f" (and {len(missing) - 1} more units)" if len(missing) > 1 else ""))
    return by_obj, before


def ninja(build: str, *args: str) -> str:
    return subprocess.run(["ninja", "-C", build, *args], capture_output=True, text=True, check=True).stdout


def build_ptx(build: str, out_dir: str, archs, nvcc, units, jobs: int) -> tuple[list[str], int, int]:
    """Every CUDA unit's PTX of the build tree `build`: (the PTX files, the units, the compiles that failed)."""
    objs = cuda_objects(ninja(build, "-t", "targets", "all"))
    if units:
        objs = [o for o in objs if re.search(units, o)]
    if not objs:
        raise SystemExit(f"check_ptx: no CUDA units in {build}")
    # The units' compile commands, and before them what they need (the generated tables): ninja's commands for all,
    # each unit's by its object (-o)
    by_obj, before = unit_commands(ninja(build, "-t", "commands", *objs), objs)
    for c in before:
        r = subprocess.run(c, shell=True, cwd=build, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"check_ptx: a command the units need failed: {c[:300]}\n{(r.stdout + r.stderr)[-2000:]}")
    work = []
    for obj in objs:
        src = re.search(r"\s-c\s+(\S+)", by_obj[obj])
        path = os.path.join(build, src.group(1).strip("\"'")) if src else ""
        size = os.path.getsize(path) if path and os.path.exists(path) else 0
        for arch, cmd, ptx in ptx_commands(by_obj[obj], os.path.join(out_dir, unit_stem(obj)), archs, nvcc):
            work.append((size, obj, arch, cmd, ptx))
    work.sort(key=lambda w: -w[0])  # the largest sources first

    def run(w):
        _, obj, arch, cmd, ptx = w
        r = subprocess.run(cmd, shell=True, cwd=build, capture_output=True, text=True)
        return obj, arch, ptx, r.returncode, (r.stdout + r.stderr)[-2000:]

    ptxs, failed = [], 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for obj, arch, ptx, rc, log in pool.map(run, work):
            if rc:
                failed += 1
                print(f"check_ptx: {obj} (compute_{arch}) did not compile:\n{log}", file=sys.stderr)
            else:
                ptxs.append(ptx)
    return sorted(ptxs), len(objs), failed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("build", nargs="?", help="a configured CMake build tree (Ninja) of the CUDA backend")
    ap.add_argument("--ptx", nargs="+", default=[], help="PTX files to scan in place of a build tree's units")
    ap.add_argument("--nvcc", help="the nvcc to compile with in place of the build tree's")
    ap.add_argument("--arch", help="architectures in place of each unit's own, e.g. 80,89,90,100,120")
    ap.add_argument("--units", help="the units whose object path matches this regular expression, alone")
    ap.add_argument("--keep", help="a directory to keep the PTX in (default: a temporary one)")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    if bool(a.build) == bool(a.ptx):
        ap.error("a build tree or --ptx files, one of them")
    failed, units = 0, 0
    with tempfile.TemporaryDirectory() as tmp:
        if a.build:
            if not shutil.which("ninja") or not os.path.exists(os.path.join(a.build, "build.ninja")):
                raise SystemExit(f"check_ptx: {a.build} is no Ninja build tree, or ninja is not on PATH")
            out_dir = os.path.abspath(a.keep or tmp)
            os.makedirs(out_dir, exist_ok=True)
            archs = [x.strip() for x in a.arch.split(",") if x.strip()] if a.arch else None
            paths, units, failed = build_ptx(os.path.abspath(a.build), out_dir, archs, a.nvcc, a.units, a.jobs)
        else:
            paths = a.ptx
        with multiprocessing.Pool(max(1, min(a.jobs, len(paths) or 1))) as pool:
            results = pool.map(analyze_file, paths, chunksize=1)
    total = 0
    for findings in results:
        for finding in findings:
            total += 1
            print(describe(finding))
    print(f"check_ptx: {total} findings in {len(paths)} PTX files" + (f" of {units} units" if a.build else "")
          + (f"; {failed} compiles failed" if failed else ""))
    return 2 if failed else 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
