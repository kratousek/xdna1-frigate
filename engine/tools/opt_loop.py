#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Peano `opt` wrapper used by scripts/build_engine.sh: rewrites the core loop that iree-amd-aie generates for the
tile engine (core loop "v8", used by engine xopt_v9), then runs the real Peano opt (XDNAC_PEANO_OPT).

A tile is: B chunk 0 = the parameter block (magic, PLAN, epilog constants) -> copied to a stash in the core's own
memory; then `na` (>= 1) activation chunks, each used with `taps` weight chunks (1 = plain product, 3 = sliding window:
tap t reads the activations shifted by t positions); then the epilog; then, if the plan says so, one more activation
chunk with the other operand of a fused ADD. The first product of a tile starts from zero accumulators; the epilog
microkernel gets the core's copy of the parameter block (row-mask vectors at its bytes 3392..3519).
  plan (int32 in the parameter block): byte 16 na | 20 taps | 24 period | 28 nk_tail
  activation chunk number ia uses 32 K-groups, except every `period`-th one (the last of a period): nk_tail groups
The activation buffers are 66 positions x 128 int16 in the v6 layout (17 blocks per K-group); they and the stash
are addressed relative to the accumulator buffer (see tools/mkdev.py, edit a66):
  accumulator 0xC000 | A0 0x3800 | A1 0x7C00 | stash 0x2400
"""
import os, re, subprocess, sys

REAL_OPT = os.environ.get("XDNAC_PEANO_OPT", "")      # set by the wrapper that scripts/build_engine.sh writes


def rewrite_core_fn(fn_text: str) -> str:
    # Extract core name
    m_hdr = re.match(r"define void (@core_\d+_\d+)\(\) \{", fn_text)
    if not m_hdr:
        return fn_text
    core_name = m_hdr.group(1)

    # Extract acc buffer from zero_fill_i32_64x32(ptr @buff_X, i64 0)
    m_zf = re.search(r"call void @(zero_fill_\w+)\(ptr (@buff_\d+), i64 0\)", fn_text)
    if not m_zf:
        return fn_text
    zf_name, buf_acc = m_zf.group(1), m_zf.group(2)

    # Extract matmul calls to find (A0, B0) and (A1, B1)
    mm_calls = re.findall(
        r"call void @(matmul_\w+)\(ptr (@buff_\d+), i64 0, ptr (@buff_\d+), i64 0, ptr " + re.escape(buf_acc) + r", i64 0\)",
        fn_text,
    )
    if len(mm_calls) < 2:
        return fn_text
    mm_name = mm_calls[0][0]
    buf_a0, buf_b0 = mm_calls[0][1], mm_calls[0][2]
    buf_a1 = next((a for _, a, b in mm_calls if a != buf_a0), buf_a0)
    buf_b1 = next((b for _, a, b in mm_calls if b != buf_b0), buf_b0)

    # Extract trunci calls to find C0, C1
    tr_calls = re.findall(
        r"call void @(trunci_\w+)\(ptr " + re.escape(buf_acc) + r", i64 0, i32 \d+, ptr (@buff_\d+), i64 0\)",
        fn_text,
    )
    if len(tr_calls) < 2:
        return fn_text
    tr_name = tr_calls[0][0]
    buf_c0 = tr_calls[0][1]
    buf_c1 = next((c for _, c in tr_calls if c != buf_c0), buf_c0)

    # Extract lock IDs from first iteration:
    # zero_fill -> acquire(acq_A) -> acquire(acq_B) -> matmul -> release(rel_A) -> release(rel_B)
    m_ab = re.search(
        r"call void @" + re.escape(zf_name) + r".*?\n"
        r"\s*call void @llvm\.aie2\.acquire\(i32 (\d+), i32 -1\)\n"
        r"\s*call void @llvm\.aie2\.acquire\(i32 (\d+), i32 -1\)\n"
        r"\s*call void @" + re.escape(mm_name) + r".*?\n"
        r"\s*call void @llvm\.aie2\.release\(i32 (\d+), i32 1\)\n"
        r"\s*call void @llvm\.aie2\.release\(i32 (\d+), i32 1\)",
        fn_text,
    )
    # Extract C locks around first trunci: acquire(acq_C) -> trunci -> release(rel_A) -> release(rel_B) -> release(rel_C)
    m_c = re.search(
        r"call void @llvm\.aie2\.acquire\(i32 (\d+), i32 -1\)\n"
        r"\s*call void @" + re.escape(tr_name) + r".*?\n"
        r"\s*call void @llvm\.aie2\.release\(i32 \d+, i32 1\)\n"
        r"\s*call void @llvm\.aie2\.release\(i32 \d+, i32 1\)\n"
        r"\s*call void @llvm\.aie2\.release\(i32 (\d+), i32 1\)",
        fn_text,
    )
    if not m_ab or not m_c:
        return fn_text

    acq_a, acq_b, rel_a, rel_b = m_ab.group(1), m_ab.group(2), m_ab.group(3), m_ab.group(4)
    acq_c, rel_c = m_c.group(1), m_c.group(2)

    mcr = re.match(r"@core_(\d+)_(\d+)", core_name)
    row = int(mcr.group(2)) - 2                                 # core row = 64-row M slice
    col = int(mcr.group(1))                                     # core column = 32-channel N slice
    A0 = f"getelementptr (i8, ptr {buf_acc}, i32 -34816)"       # 0x3800
    A1 = f"getelementptr (i8, ptr {buf_acc}, i32 -17408)"       # 0x7C00
    ST = lambda off: f"getelementptr (i8, ptr {buf_acc}, i32 {-39936 + off})"   # stash 0x2400
    return f"""define void {core_name}() {{
entry:
  call void @llvm.assume(i1 true) [ "align"(ptr {buf_acc}, i64 32) ]
  call void @llvm.assume(i1 true) [ "align"(ptr {buf_b0}, i64 32) ]
  call void @llvm.assume(i1 true) [ "align"(ptr {buf_b1}, i64 32) ]
  call void @llvm.assume(i1 true) [ "align"(ptr {buf_c0}, i64 32) ]
  call void @llvm.assume(i1 true) [ "align"(ptr {buf_c1}, i64 32) ]
  br label %outer

outer:
  %a_pp0 = phi i1 [ false, %entry ], [ %a_fin, %tail ]
  %b_pp0 = phi i1 [ false, %entry ], [ %b_next, %tail ]
  %c_pp = phi i1 [ false, %entry ], [ %c_next, %tail ]
  %st = phi i32 [ 0, %entry ], [ %st_next, %tail ]
  call void @llvm.aie2.acquire(i32 {acq_b}, i32 -1)
  %h_ptr = select i1 %b_pp0, ptr {buf_b1}, ptr {buf_b0}
  call void @xdna_stash(ptr %h_ptr, ptr {ST(0)})
  call void @llvm.aie2.release(i32 {rel_b}, i32 1)
  %b_pp1 = xor i1 %b_pp0, true
  %na = load i32, ptr {ST(16)}, align 4
  %taps = load i32, ptr {ST(20)}, align 4
  %per = load i32, ptr {ST(24)}, align 4
  %nkt = load i32, ptr {ST(28)}, align 4
  br label %aloop

aloop:
  %ia = phi i32 [ 0, %outer ], [ %ia_next, %aend ]
  %ip = phi i32 [ 1, %outer ], [ %ip_next, %aend ]
  %a_pp = phi i1 [ %a_pp0, %outer ], [ %a_next, %aend ]
  %b_ppa = phi i1 [ %b_pp1, %outer ], [ %b_next, %aend ]
  call void @llvm.aie2.acquire(i32 {acq_a}, i32 -1)
  %a_ptr = select i1 %a_pp, ptr {A1}, ptr {A0}
  %is_tail = icmp eq i32 %ip, %per
  %nk = select i1 %is_tail, i32 %nkt, i32 32
  %ia_0 = icmp eq i32 %ia, 0
  br label %tloop

tloop:
  %t = phi i32 [ 0, %aloop ], [ %t_next, %tloop ]
  %b_pp = phi i1 [ %b_ppa, %aloop ], [ %b_next, %tloop ]
  call void @llvm.aie2.acquire(i32 {acq_b}, i32 -1)
  %b_ptr = select i1 %b_pp, ptr {buf_b1}, ptr {buf_b0}
  %sh = shl i32 %t, 3
  %t_0 = icmp eq i32 %t, 0
  %first_b = and i1 %ia_0, %t_0
  %first = zext i1 %first_b to i32
  call void @xdna_mac(ptr %a_ptr, ptr %b_ptr, ptr {buf_acc}, i32 %nk, i32 %sh, i32 %first)
  call void @llvm.aie2.release(i32 {rel_b}, i32 1)
  %b_next = xor i1 %b_pp, true
  %t_next = add i32 %t, 1
  %t_more = icmp slt i32 %t_next, %taps
  br i1 %t_more, label %tloop, label %aend

aend:
  call void @llvm.aie2.release(i32 {rel_a}, i32 1)
  %a_next = xor i1 %a_pp, true
  %ia_next = add i32 %ia, 1
  %ip_inc = add i32 %ip, 1
  %ip_next = select i1 %is_tail, i32 1, i32 %ip_inc
  %a_more = icmp slt i32 %ia_next, %na
  br i1 %a_more, label %aloop, label %finish

finish:
  call void @xdna_epilog_stage1(ptr {buf_acc}, ptr {ST(0)})
  %rf_p = getelementptr inbounds i32, ptr {buf_acc}, i32 1292
  %rf = load i32, ptr %rf_p, align 4
  %has_res = icmp ne i32 %rf, 0
  call void @llvm.aie2.acquire(i32 {acq_c}, i32 -1)
  %c_ptr = select i1 %c_pp, ptr {buf_c1}, ptr {buf_c0}
  %st_next = call i32 @{tr_name}(ptr {buf_acc}, i64 {row}, i32 %st, ptr %c_ptr, i64 0, ptr {ST(0)})
  br i1 %has_res, label %res, label %tail

res:
  call void @llvm.aie2.acquire(i32 {acq_a}, i32 -1)
  %r_ptr = select i1 %a_next, ptr {A1}, ptr {A0}
  call void @xdna_residual_pass(ptr %c_ptr, ptr %r_ptr, i64 {col}, ptr {buf_acc})
  call void @llvm.aie2.release(i32 {rel_a}, i32 1)
  %a_flip = xor i1 %a_next, true
  br label %tail

tail:
  %a_fin = phi i1 [ %a_next, %finish ], [ %a_flip, %res ]
  call void @llvm.aie2.release(i32 {rel_c}, i32 1)
  %c_next = xor i1 %c_pp, true
  br label %outer
}}"""


def main():
    if not REAL_OPT:
        sys.exit("opt_loop.py: XDNAC_PEANO_OPT (the real Peano opt) is not set")
    args = sys.argv[1:]
    for a in args:
        if a.endswith(".ll") and os.path.isfile(a):
            with open(a, "r") as f:
                src = f.read()
            src = src.replace(" nocreateundeforpoison", "")
            # the epilog ukernel now returns the per-run tile state (row-mask bookkeeping)
            src = re.sub(r"declare void @(trunci_\w+)\(", r"declare i32 @\1(", src)
            if "@xdna_residual_pass" not in src:
                src += "\ndeclare void @xdna_residual_pass(ptr, ptr, i64, ptr)\n"
            if "@xdna_mac" not in src:
                src += ("declare void @xdna_mac(ptr, ptr, ptr, i32, i32, i32)\ndeclare void @xdna_stash(ptr, ptr)\n"
                        "declare void @xdna_epilog_stage1(ptr, ptr)\n")
            if os.environ.get("XDNAC_DYNK", "1") == "1":
                src = re.sub(
                    r"define void @core_\d+_\d+\(\) \{.*?\n\}",
                    lambda m: rewrite_core_fn(m.group(0)),
                    src,
                    flags=re.DOTALL,
                )
            with open(a, "w") as f:
                f.write(src)
    os.execv(REAL_OPT, [REAL_OPT] + args)


if __name__ == "__main__":
    main()
