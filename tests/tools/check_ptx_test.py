# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""tools/check_ptx.py on PTX written here: a read no path from the entry has written is found (CUDA 13.4's
miscompile of a staging destination), and a read an address is made of that only a loop's earlier iteration has
written (the same misorder in a loop's body); the other reads some path has written are not, whatever the
instructions' forms; and a build tree's compile command made into one PTX command an architecture.  No toolkit needed.

    python tests/tools/check_ptx_test.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
from check import check, finish  # noqa: E402
import check_ptx  # noqa: E402

REGS = """	.reg .pred 	%p<8>;
	.reg .b32 	%r<80>;
	.reg .b64 	%rd<16>;
	.reg .f32 	%f<16>;
"""


def ptx(body: str, name: str = "k") -> str:
    return f"""//
.version 8.7
.target sm_120
.address_size 64

.extern .func  (.param .b32 func_retval0) vprintf
(
	.param .b64 vprintf_param_0,
	.param .b64 vprintf_param_1
)
;
.visible .entry {name}(
	.param .u64 {name}_param_0
)
.maxntid 128, 1, 1
{{
{REGS}
	ld.param.u64 	%rd1, [{name}_param_0];
{body}
	ret;

}}
"""


def found(body: str) -> list:
    """(register, instruction) of each finding in a kernel of this body."""
    return [(reg, insn) for _, _, reg, _, insn, *_ in check_ptx.analyze("t.ptx", ptx(body))]


def kinds(body: str) -> list:
    """The kind of each finding in a kernel of this body."""
    return [f[6] for f in check_ptx.analyze("t.ptx", ptx(body))]


# CUDA 13.4's NVVM on k_moe_mxfp4_mxfp8_mma: the staging destination's sum uses the shared base before it is computed
miscompiled = """	mov.u32 	%r8, %tid.x;
	mad.lo.s32 	%r71, %r8, 540, %r15;
	mov.u32 	%r14, _ZZ1kE2sm;
	add.s32 	%r15, %r14, 16;
	cp.async.ca.shared.global [%r71], [%rd1], 16;"""
check(found(miscompiled) == [("%r15", "mad.lo.s32 %r71, %r8, 540, %r15")] and kinds(miscompiled) == ["unwritten"],
      "a staging destination read before its base is computed: found", found(miscompiled))
fixed = miscompiled.replace("\tmad.lo.s32 \t%r71, %r8, 540, %r15;\n", "").replace(
    "\tcp.async", "\tmad.lo.s32 \t%r71, %r8, 540, %r15;\n\tcp.async")
check(found(fixed) == [], "the same once its base comes first: none", found(fixed))
lines = check_ptx.analyze("t.ptx", ptx(miscompiled))
check(len(lines) == 1 and lines[0][5] is not None and lines[0][5] > lines[0][3],
      "a finding names the line that writes the register, after the read", lines)
line = check_ptx.describe(lines[0])
check(line == f"t.ptx:{lines[0][3]}: k: %r15 read where no path has written it: mad.lo.s32 %r71, %r8, 540, %r15 "
      f"(written at line {lines[0][5]})", "... on a line of its own: the file and line, the function, the register",
      line)

# Paths: a write on a path that reaches the read (a branch's either side, a loop's earlier iteration, a predicated
# write) is enough; a write on a path that does not reach it is none.
branches = """	mov.u32 	%r1, %tid.x;
	setp.eq.s32 	%p1, %r1, 0;
	@%p1 bra 	$L__BB0_2;
	mov.u32 	%r5, 1;
	bra.uni 	$L__BB0_3;
$L__BB0_2:
	mov.u32 	%r5, 2;
$L__BB0_3:
	add.s32 	%r6, %r5, 1;"""
check(found(branches) == [], "written on both sides of a branch: none", found(branches))
one_side = """	mov.u32 	%r1, %tid.x;
	setp.eq.s32 	%p1, %r1, 0;
	@%p1 bra 	$L__BB0_2;
	mov.u32 	%r5, 1;
	bra.uni 	$L__BB0_3;
$L__BB0_2:
	add.s32 	%r6, %r5, 1;
$L__BB0_3:
	st.global.u32 	[%rd1], %r5;"""
check(found(one_side) == [("%r5", "add.s32 %r6, %r5, 1")],
      "written on the other side of a branch alone: found there, not after the join", found(one_side))
loop = """	mov.u32 	%r1, 0;
$L__BB0_1:
	add.s32 	%r1, %r1, 1;
	setp.lt.s32 	%p1, %r1, 10;
	@%p1 bra 	$L__BB0_1;"""
check(found(loop) == [], "a loop's counter written before it: none", found(loop))
carried = """$L__BB0_1:
	add.s32 	%r2, %r3, 1;
	mov.u32 	%r3, %r2;
	setp.lt.s32 	%p1, %r2, 10;
	@%p1 bra 	$L__BB0_1;"""
check(found(carried) == [], "a value but an address an earlier iteration writes (some path has): none", found(carried))
entry_loop = ptx("""$L__BB0_1:
	add.s32 	%r2, %r3, 1;
	mov.u32 	%r3, %r2;
	setp.lt.s32 	%p1, %r2, 10;
	@%p1 bra 	$L__BB0_1;""").replace("\tld.param.u64 \t%rd1, [k_param_0];\n", "")
got = check_ptx.analyze("t.ptx", entry_loop)
check(got == [], "... with the loop's head the function's first block: none", got)

# A loop's earlier iteration alone: a read an address is made of is found (the misorder in a loop's body: the first
# iteration's address garbage, every other the iteration before's); a value but an address (NVVM leaves accumulators
# undefined on a first iteration that discards them), a predicate, and a register a path that takes no loop round
# writes (an address carried round the loop) not.
in_loop = """	mov.u32 	%r1, %tid.x;
	mov.u32 	%r14, _ZZ1kE2sm;
$L__BB0_1:
	mad.lo.s32 	%r71, %r1, 540, %r15;
	add.s32 	%r72, %r71, 16;
	shl.b32 	%r16, %r1, 2;
	add.s32 	%r15, %r14, %r16;
	ld.shared.u32 	%r17, [%r15];
	cp.async.ca.shared.global [%r72], [%rd1], 16;
	add.s32 	%r1, %r1, 128;
	setp.lt.s32 	%p1, %r1, 1024;
	@%p1 bra 	$L__BB0_1;"""
check(found(in_loop) == [("%r15", "mad.lo.s32 %r71, %r1, 540, %r15")] and kinds(in_loop) == ["earlier"],
      "a staging destination read in a loop's body before its base is computed (an address two steps on): found",
      found(in_loop))
got = check_ptx.analyze("t.ptx", ptx(in_loop))
line = check_ptx.describe(got[0])
check(line.endswith(": k: %r15 read into an address where only a loop's earlier iteration has written it: "
                    f"mad.lo.s32 %r71, %r1, 540, %r15 (written at line {got[0][3] + 3})"),
      "... its line: the register read into an address, the line that writes it after the read", line)
in_loop_fixed = in_loop.replace("\tmad.lo.s32 \t%r71, %r1, 540, %r15;\n\tadd.s32 \t%r72, %r71, 16;\n", "").replace(
    "\tld.shared.u32", "\tmad.lo.s32 \t%r71, %r1, 540, %r15;\n\tadd.s32 \t%r72, %r71, 16;\n\tld.shared.u32")
check(found(in_loop_fixed) == [], "the same once its base comes first: none", found(in_loop_fixed))
direct = """$L__BB0_1:
	ld.shared.u32 	%r17, [%r20+4];
	mov.u32 	%r20, _ZZ1kE2sm;
	setp.lt.s32 	%p1, %r17, 10;
	@%p1 bra 	$L__BB0_1;"""
check(found(direct) == [("%r20", "ld.shared.u32 %r17, [%r20+4]")] and kinds(direct) == ["earlier"],
      "a memory operand's register an earlier iteration alone writes: found", found(direct))
head_first = ptx(direct).replace("\tld.param.u64 \t%rd1, [k_param_0];\n", "")
got = [(f[2], f[6]) for f in check_ptx.analyze("t.ptx", head_first)]
check(got == [("%r20", "earlier")], "... with the loop's head the function's first block", got)
nested = """	mov.u32 	%r1, 0;
$L__BB0_1:
	mov.u32 	%r2, 0;
$L__BB0_2:
	ld.shared.u32 	%r3, [%r30];
	add.s32 	%r2, %r2, %r3;
	setp.lt.s32 	%p1, %r2, 10;
	@%p1 bra 	$L__BB0_2;
	mov.u32 	%r30, _ZZ1kE2sm;
	add.s32 	%r1, %r1, 1;
	setp.lt.s32 	%p2, %r1, 10;
	@%p2 bra 	$L__BB0_1;"""
check(found(nested) == [("%r30", "ld.shared.u32 %r3, [%r30]")] and kinds(nested) == ["earlier"],
      "an inner loop's address the outer loop writes after it: found", found(nested))
accumulator = """	mov.u32 	%r1, 0;
	mov.f32 	%f2, 0f3F800000;
$L__BB0_1:
	setp.eq.s32 	%p2, %r1, 0;
	selp.f32 	%f1, 0f00000000, %f1, %p2;
	add.f32 	%f1, %f1, %f2;
	add.s32 	%r1, %r1, 1;
	setp.lt.s32 	%p1, %r1, 10;
	@%p1 bra 	$L__BB0_1;
	st.global.f32 	[%rd1], %f1;"""
check(found(accumulator) == [], "an accumulator undefined on the first iteration, which discards it: none",
      found(accumulator))
chooser = """	mov.u32 	%r1, 0;
	mov.u32 	%r14, _ZZ1kE2sm;
$L__BB0_1:
	selp.b32 	%r20, %r14, %r1, %p3;
	st.shared.u32 	[%r20], %r1;
	setp.eq.s32 	%p3, %r1, 5;
	setp.eq.s32 	%p4, %r40, 5;
	selp.b32 	%r21, %r14, %r1, %p4;
	st.shared.u32 	[%r21], %r1;
	add.s32 	%r40, %r1, 3;
	add.s32 	%r1, %r1, 1;
	setp.lt.s32 	%p1, %r1, 10;
	@%p1 bra 	$L__BB0_1;"""
check(found(chooser) == [],
      "a predicate choosing an address, one an earlier iteration alone writes or one of a value it does: none",
      found(chooser))
pointer = """	mov.u32 	%r14, _ZZ1kE2sm;
	mov.u32 	%r1, 0;
$L__BB0_1:
	st.shared.u32 	[%r14], %r1;
	add.s32 	%r14, %r14, 4;
	add.s32 	%r1, %r1, 1;
	setp.lt.s32 	%p1, %r1, 10;
	@%p1 bra 	$L__BB0_1;"""
check(found(pointer) == [], "an address written ahead of the loop and carried round it: none", found(pointer))
join = """	mov.u32 	%r1, %tid.x;
	setp.eq.s32 	%p1, %r1, 0;
	@%p1 bra 	$L__BB0_2;
	mov.u32 	%r5, _ZZ1kE2sm;
$L__BB0_2:
	ld.shared.u32 	%r6, [%r5];"""
check(found(join) == [], "an address one side of a branch writes, read after the join: none", found(join))

predicated = """	@%p7 mov.u32 	%r24, 1;
	setp.eq.s32 	%p1, %r1, 0;
	@%p1 mov.u32 	%r2, 1;
	add.s32 	%r3, %r2, 1;
	mov.u32 	%r1, 5;
	setp.eq.s32 	%p7, %r1, 0;"""
check(found(predicated) == [("%p7", "@%p7 mov.u32 %r24, 1"), ("%r1", "setp.eq.s32 %p1, %r1, 0")],
      "a predicated write is a write; a predicate and a register read first are found", found(predicated))
never = """	add.s32 	%r3, %r60, 1;
	st.global.u32 	[%rd1], %r3;"""
check(found(never) == [], "a register no instruction writes (an undefined value): none", found(never))
unreached = """	bra.uni 	$L__BB0_2;
	add.s32 	%r3, %r4, 1;
$L__BB0_2:
	mov.u32 	%r4, 1;"""
check(found(unreached) == [], "a read no path reaches: none", found(unreached))

# Instructions' forms: destinations in braces and in pairs, writes by bar.red, redux, mbarrier.arrive and atom, no
# destination in a memory operand, a sink or a barrier's operand, an accumulator read and written in place, a call
# over several lines, inline asm's scope and registers, state spaces that look like labels, line directives.
forms = """	ld.global.v4.u32 	{%r1, %r2, %r3, %r4}, [%rd1];
	setp.lt.s32 	%p1|%p2, %r1, %r2;
	shfl.sync.bfly.b32 	%r5|%p3, %r3, 1, 31, -1;
	bar.red.popc.u32 	%r6, 0, %p1;
	redux.sync.add.s32 	%r7, %r6, -1;
	mbarrier.arrive.shared::cta.b64 	%rd2, [%r4];
	mbarrier.arrive.shared::cluster.b64 	_, [%r4];
	mbarrier.try_wait.parity.shared::cta.b64 	%p4, [%r4], %r7;
	atom.global.add.u32 	%r8, [%rd1], 1;
	ld.shared::cta.u32 	%r9, [%r8];
	.loc	1 25 0
	bar.sync 	%r9;
	nanosleep.u32 	%r9;
	mov.f32 	%f1, 0f00000000;
	mov.f32 	%f2, 0f00000000;
	mov.f32 	%f3, 0f00000000;
	mov.f32 	%f4, 0f00000000;
	mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f1, %f2, %f3, %f4},
		{%r1, %r2, %r3, %r4}, {%r5, %r6}, {%f1, %f2, %f3, %f4};
	// begin inline asm
	{
	.reg .pred %q<2>;
	setp.ne.b32 %q0, %r7, 0;
	selp.u32 %r10, 1, 0, %q0;
	}
	// end inline asm
	{ // callseq 0, 0
	.param .b64 param0;
	st.param.b64 	[param0], %rd2;
	.param .b32 retval0;
	call.uni (retval0),
	vprintf,
	(
	param0
	);
	ld.param.b32 	%r11, [retval0];
	} // callseq 0
	cp.async.ca.shared.global [%r10], [%rd1], 16;
	red.global.add.u32 	[%rd1], %r11;
	st.global.v4.f32 	[%rd1], {%f1, %f2, %f3, %f4};
	mov.u32 	%r5, 7;
	mov.u32 	%r6, 7;
	mov.u32 	%r7, 7;
	mov.u32 	%r8, 7;
	mov.u32 	%r9, 7;
	mov.u32 	%r10, 7;
	mov.u32 	%r11, 7;
	mov.u64 	%rd2, 7;
	setp.eq.s32 	%p2, %r1, 0;
	setp.eq.s32 	%p3, %r1, 0;
	setp.eq.s32 	%p4, %r1, 0;"""
# (each register its forms write written again at the end: a write taken for a read would be found)
check(found(forms) == [], "the instructions' forms read and write as they do: none", found(forms))
late = forms.replace("\tld.global.v4.u32 \t{%r1, %r2, %r3, %r4}, [%rd1];\n", "") + \
    "\n\tld.global.v4.u32 \t{%r1, %r2, %r3, %r4}, [%rd1];"
got = sorted({reg for reg, _ in found(late)})
check(got == ["%r1", "%r2", "%r3", "%r4"], "... the vector's registers written last: their reads found", got)
# A scope's brace before an instruction on its line, a line directive before one, a state space in an opcode
# (tcgen05.dealloc's cta_group::1, an instruction without a destination): each instruction read as it is.
one_line = """	{ st.shared.u32 	[%r15], %r16; }
	tcgen05.dealloc.cta_group::1.sync.aligned.b32 	%r17, 32;
	.loc	1 30 0
	mov.u32 	%r18, 1;
	add.s32 	%r19, %r18, 1;
	mov.u32 	%r15, 2;
	mov.u32 	%r16, 2;
	mov.u32 	%r17, 2;
	mov.u32 	%r18, 2;"""
check(found(one_line) == [("%r15", "st.shared.u32 [%r15], %r16"), ("%r16", "st.shared.u32 [%r15], %r16"),
                          ("%r17", "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %r17, 32")],
      "an instruction after a scope's brace, after a line directive, with :: in its opcode: its reads found",
      found(one_line))
written_late = """	st.global.u32 	[%rd1], %r12;
	bar.red.popc.u32 	%r12, 0, %p1;
	setp.eq.s32 	%p1, %r12, 0;"""
check([r for r, _ in found(written_late)] == ["%r12", "%p1"],
      "a store's value and bar.red's predicate are reads (bar.red's first operand a write)", found(written_late))

# Inline asm's wait loop on a predicate of its own (no %): the branch back is a branch, the loop's value carried.
asm_loop = """	mov.u32 	%r40, 0;
	// begin inline asm
	{
	.reg .pred p;
	W12:
	add.s32 	%r41, %r42, 1;
	mov.u32 	%r42, %r41;
	mbarrier.try_wait.parity.shared::cta.b64 p, [%r40], 0;
	@!p bra W12;
	}
	// end inline asm"""
check(found(asm_loop) == [], "an inline asm loop on its own predicate: the branch back taken, none", found(asm_loop))

# Instructions whose first operand they read: nanosleep, stackrestore, a barrier, brx.idx.
reads_first = """	nanosleep.u32 	%r25;
	stackrestore.u32 	%r26;
	bar.sync 	%r27, %r28;
	barrier.sync.aligned 	%r29;
	$L_brx_1: .branchtargets
		$L__BB0_5;
	brx.idx 	%r30, $L_brx_1;
$L__BB0_5:
	mov.u32 	%r25, 1;
	mov.u32 	%r26, 1;
	mov.u32 	%r27, 1;
	mov.u32 	%r28, 1;
	mov.u32 	%r29, 1;
	mov.u32 	%r30, 1;"""
got = [r for r, _ in found(reads_first)]
check(got == ["%r25", "%r26", "%r27", "%r28", "%r29", "%r30"],
      "nanosleep's, stackrestore's, a barrier's and brx.idx's first operands are reads", got)

# A call's results are writes, its arguments reads; an indirect call's address a read, without results too.
call_regs = """	call.uni (%r31), f, (%r32);
	add.s32 	%r33, %r31, 1;
	mov.u32 	%r31, 2;
	mov.u32 	%r32, 2;"""
check(found(call_regs) == [("%r32", "call.uni (%r31), f, (%r32)")], "a call's result written, its argument read",
      found(call_regs))
# An indirect call without results: its first operand is the address it calls, a read.
indirect = """	{ // callseq 1, 0
	.param .b64 param0;
	st.param.b64 	[param0], %rd1;
	prototype_1 : .callprototype ()_ (.param .b64 _);
	call 
	%rd3, 
	(
	param0
	)
	, prototype_1;
	} // callseq 1
	mov.u64 	%rd3, 0;"""
check(found(indirect) == [("%rd3", "call %rd3, ( param0 ) , prototype_1")],
      "the address an indirect call calls is a read", found(indirect))

# brx.idx's targets are the blocks of its .branchtargets: a read in one is found only as they are reached.
brx = """	mov.u32 	%r1, %tid.x;
	and.b32 	%r2, %r1, 1;
	$L_brx_0: .branchtargets
		$L__BB0_2,
		$L__BB0_3;
	brx.idx 	%r2, $L_brx_0;
$L__BB0_2:
	mov.u32 	%r5, 1;
	bra.uni 	$L__BB0_4;
$L__BB0_3:
	add.s32 	%r6, %r20, 1;
$L__BB0_4:
	mov.u32 	%r20, 2;"""
check(found(brx) == [("%r20", "add.s32 %r6, %r20, 1")], "a read in a block brx.idx alone reaches: found", found(brx))

# Two functions: one's writes are not the other's.
two = ptx("\tmov.u32 \t%r3, 1;", "a") + ptx("\tadd.s32 \t%r4, %r3, 1;\n\tmov.u32 \t%r3, 2;", "b")
got = [(f, r) for _, f, r, *_ in check_ptx.analyze("t.ptx", two)]
check(got == [("b", "%r3")], "each function its own registers; a declaration without a body skipped", got)

# A compile command of a build tree (CMake's, Ninja) made into one PTX command an architecture.
cmd = ('/usr/local/cuda/bin/nvcc -forward-unknown-to-host-compiler -I/src -O3 -DNDEBUG -std=c++17 '
       '"--generate-code=arch=compute_80,code=[sm_80]" "--generate-code=arch=compute_120,code=[sm_120]" '
       '-Xcompiler=-fPIC -lineinfo -MD -MT backends/cuda/CMakeFiles/k.dir/kernels/moe.cu.o '
       '-MF backends/cuda/CMakeFiles/k.dir/kernels/moe.cu.o.d -x cu -c /src/backends/cuda/kernels/moe.cu '
       '-o backends/cuda/CMakeFiles/k.dir/kernels/moe.cu.o')
out = check_ptx.ptx_commands(cmd, "/tmp/p/k__kernels_moe")
check([a for a, _, _ in out] == ["80", "120"], "one PTX command for each architecture the unit is built for", out)
c80 = out[0][1]
check('"--generate-code=arch=compute_80,code=[compute_80]" -ptx /src/backends/cuda/kernels/moe.cu' in c80
      and "sm_80" not in c80 and "compute_120" not in c80 and " -MD" not in c80 and " -MF" not in c80
      and c80.endswith('-o "/tmp/p/k__kernels_moe.compute_80.ptx"'),
      "the command's -c, -o, dependency file and other architectures replaced", c80)
out = check_ptx.ptx_commands(cmd, "/tmp/p/u", archs=["89", "90"], nvcc="/opt/cuda-13.4/bin/nvcc")
check([a for a, _, _ in out] == ["89", "90"] and all(c.startswith("/opt/cuda-13.4/bin/nvcc ") for _, c, _ in out),
      "--arch's architectures, --nvcc's compiler", out)
out = check_ptx.ptx_commands("/usr/bin/ccache " + cmd, "/tmp/p/c")
check(out[0][1].startswith("/usr/local/cuda/bin/nvcc -forward-unknown-to-host-compiler "),
      "a compiler launcher before nvcc (ccache) left out", out[0][1][:80])
a_cmd = cmd.replace('"--generate-code=arch=compute_80,code=[sm_80]" "--generate-code=arch=compute_120,code=[sm_120]"',
                    '"--generate-code=arch=compute_120a,code=[sm_120a]"')
out = check_ptx.ptx_commands(a_cmd, "/tmp/p/a", archs=["80"])
check([a for a, _, _ in out] == ["120a"], "a unit built for sm_120a keeps it under --arch", out)
for what, bad in (("no architecture", cmd.split('"--gen')[0] + "-c x.cu -o x.o"),
                  ("no -c", cmd.replace(" -c ", " ")), ("no -o", cmd.replace(" -o ", " "))):
    try:
        check_ptx.ptx_commands(bad, "/tmp/p/x")
        check(False, "refused: a command with " + what)
    except ValueError:
        check(True, "refused: a command with " + what)
check(check_ptx.unit_stem("backends/cuda/CMakeFiles/flyx_cuda_sm120a.dir/kernels/moe_mxfp4_mxfp8.cu.o")
      == "flyx_cuda_sm120a__kernels_moe_mxfp4_mxfp8", "a unit's name from its object's path")
check(check_ptx.unit_stem("backends\\cuda\\CMakeFiles\\flyx-cuda.dir\\kernels\\moe.cu.obj") == "flyx-cuda__kernels_moe",
      "... from a Windows object's path")

# A build tree's units and their compile commands from ninja's output.  `ninja -t targets all` prints each node's path
# with / on every system (ninja's canonical path), while `ninja -t commands` prints a command's $out as the build file
# wrote it: with \ where CMake writes Windows paths.  Each unit's command is found by its -o either way (before, every
# Windows unit's command went to the commands run first, and its object's lookup raised KeyError).
targets = ("backends/cuda/CMakeFiles/flyx-cuda.dir/kernels/moe.cu.obj: CUDA_COMPILER__flyx-cuda_unscanned_Release\n"
           "backends/cuda/CMakeFiles/flyx-cuda.dir/kernels/attn.cu.obj: CUDA_COMPILER__flyx-cuda_unscanned_Release\n"
           "backends/cuda/CMakeFiles/flyx-cuda.dir/host/backend.cpp.obj: CXX_COMPILER__flyx-cuda_unscanned_Release\n"
           "backends/cuda/gemm_table.h: CUSTOM_COMMAND\n"
           "bin/libflyx-cuda.dll: CXX_SHARED_LIBRARY_LINKER__flyx-cuda_Release\n")
objs = check_ptx.cuda_objects(targets)
check(objs == ["backends/cuda/CMakeFiles/flyx-cuda.dir/kernels/attn.cu.obj",
               "backends/cuda/CMakeFiles/flyx-cuda.dir/kernels/moe.cu.obj"],
      "the CUDA units' objects of ninja's targets, and nothing else", objs)
check(check_ptx.cuda_objects(targets.replace("/", "\\")) == objs, "... with / whatever the targets' slashes", objs)
gen = 'cmd.exe /C "cd /D D:\\b\\backends\\cuda && python gen_table.py -o D:\\b\\backends\\cuda\\gemm_table.h"'
win_nvcc = ('C:\\cuda\\bin\\nvcc.exe -forward-unknown-to-host-compiler -ID:\\src -O3 '
            '"--generate-code=arch=compute_120,code=[sm_120]" -MD -MT {o} -MF {o}.d -x cu -c D:\\src\\{s} -o {o} '
            '-Xcompiler=-Fdbackends\\cuda\\CMakeFiles\\flyx-cuda.dir\\,-FS')
posix_nvcc = ('/usr/local/cuda/bin/nvcc -forward-unknown-to-host-compiler -I/src -O3 '
              '"--generate-code=arch=compute_120,code=[sm_120]" -MD -MT {o} -MF {o}.d -x cu -c /src/{s} -o {o}')
for system, sep, nvcc in (("Windows", "\\", win_nvcc), ("POSIX", "/", posix_nvcc)):
    lines = [gen]
    for o in reversed(objs):
        native = o.replace("/", sep)
        lines.append(nvcc.format(o=native, s="backends" + sep + "cuda" + sep + "kernels" + sep +
                                 native.rsplit(sep, 1)[1].replace(".obj", "")))
    by_obj, before = check_ptx.unit_commands("\n".join(lines) + "\n", objs)
    check(sorted(by_obj) == objs and all(o.replace("/", sep) in c for o, c in by_obj.items()),
          f"{system}: each unit's compile command by its object (-o with {sep})", by_obj)
    check(before == [gen], f"{system}: the other commands (the generated table) run first, alone", before)
    for o in objs:
        out = check_ptx.ptx_commands(by_obj[o], "D:/p/" + check_ptx.unit_stem(o))
        check(len(out) == 1 and out[0][1].count(" -ptx ") == 1 and '-o "D:/p/flyx-cuda__kernels_' in out[0][1],
              f"{system}: a unit's command made into its PTX command", out)
    quoted = "\n".join(lines).replace(" -o " + objs[0].replace("/", sep), ' -o "' + objs[0].replace("/", sep) + '"')
    check(sorted(check_ptx.unit_commands(quoted, objs)[0]) == objs, f"{system}: a quoted -o", quoted)
try:
    check_ptx.unit_commands(gen + "\n", objs)
    check(False, "a unit no command writes: refused by name")
except SystemExit as e:
    check("no compile command writes " + objs[0] in str(e) and "1 more" in str(e),
          "a unit no command writes: refused by name (not a KeyError)", str(e))

sys.exit(finish("check_ptx_test"))
