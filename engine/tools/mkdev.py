#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""[xopt] Device description (aie.device MLIR) of a private engine = the stock iree-amd-aie one + edits.

The stock description (dev/stock_256x128x128.mlir) is the final aie.device op of the 256x128x128 W8A16 tile engine,
cut out of `iree-compile --mlir-print-ir-after-all`; `aie_cdo_gen_test` + bootgen turn it back into the very same
PDI. Edits are named and applied in order:   mkdev.py <stock.mlir> <out.mlir> <edit> [<edit> ...]

  a_direct   activations go from the shim DMA straight to the core DMAs: the memtile switch forwards SOUTH -> NORTH
             instead of SOUTH -> memtile S2MM 0 ... memtile MM2S 1 -> NORTH (no store-and-forward of every chunk)
  b_direct   the same for the weight stream (memtile S2MM 1 / MM2S 0)
  a66        core activation buffers of 66 positions (sliding window, see a66 below)
"""
import re, sys


def switchbox(s: str, col: int, row: int):
    m = re.search(r"(%%switchbox_%d_%d = aie\.switchbox\(%%tile_%d_%d\) \{\n)(.*?)(\n  \})" % (col, row, col, row), s, flags=re.S)
    assert m, (col, row)
    return m


def reroute_memtile(s: str, dma_s2mm: int, dma_mm2s: int) -> str:
    """The memtile switch only forwards SOUTH n -> NORTH n, so the stream is moved (in the shim switch below) to the
    port number the cores already listen on; whatever used that port number takes the freed one."""
    for col in range(4):
        m = switchbox(s, col, 1)
        body = m.group(2)
        a = re.search(r"aie\.connect<SOUTH : (\d+), DMA : %d>" % dma_s2mm, body)
        b = re.search(r"aie\.connect<DMA : %d, NORTH : (\d+)>" % dma_mm2s, body)
        assert a and b, (col, body)
        old, new = a.group(1), b.group(1)
        body = "\n".join(l for l in body.split("\n") if b.group(0) not in l)
        body = body.replace(a.group(0), "aie.connect<SOUTH : %s, NORTH : %s>" % (new, new))
        other = re.search(r"aie\.connect<SOUTH : %s, (\w+ : \d+)>" % new, body.replace("SOUTH : %s, NORTH : %s" % (new, new), ""))
        if other:                                   # the port number was taken on the south side: swap
            body = body.replace(other.group(0), "aie.connect<SOUTH : %s, %s>" % (old, other.group(1)))
        s = s[:m.start(2)] + body + s[m.end(2):]
        m = switchbox(s, col, 0)                    # shim switch: ... -> NORTH old  becomes  ... -> NORTH new
        body = m.group(2)
        x = re.search(r"aie\.connect<(\w+ : \d+), NORTH : %s>" % old, body)
        y = re.search(r"aie\.connect<(\w+ : \d+), NORTH : %s>" % new, body)
        assert x, (col, body)
        body = body.replace(x.group(0), "aie.connect<%s, NORTH : #>" % x.group(1))
        if y:
            assert other
            body = body.replace(y.group(0), "aie.connect<%s, NORTH : %s>" % (y.group(1), old))
        body = body.replace("NORTH : #>", "NORTH : %s>" % new)
        s = s[:m.start(2)] + body + s[m.end(2):]
    return s


def a66(s: str) -> str:
    """Core activation buffers: 66 positions x 128 int16 per transfer, K-group major with 17 blocks per group
    (17408 bytes each, memref<8704xi16>). A0 moves to 0x3800, A1 to 0x7C00 (the 7 KB that were free below the old
    A0 are used)."""
    n = 0
    for col in range(4):
        for row in range(2, 6):
            t = "%d_%d" % (col, row)
            bufs = re.findall(r"(%%buffer_%s(?:_\d+)?) = aie\.buffer\(%%tile_%s\) \{address = (\d+) : i32, ([^}]*)\} : memref<(\w+)>" % (t, t), s)
            lay = sorted((int(a), ty) for _, a, _, ty in bufs)
            assert lay == [(1024, "2048xi16"), (5120, "4096xi8"), (16384, "8192xi16"), (32768, "8192xi16"),
                           (49152, "2048xi32"), (57344, "2048xi16"), (61440, "4096xi8")], (t, lay)
            mem = re.search(r"%%mem_%s = aie\.mem\(%%tile_%s\) \{\n(.*?)\n  \}\n" % (t, t), s, flags=re.S)
            body = mem.group(1)
            for name, addr, rest, ty in bufs:
                if ty != "8192xi16":
                    continue
                new = {16384: 14336, 32768: 31744}[int(addr)]
                first = {16384: 2, 32768: 3}[int(addr)]          # the DMA ring starts with the lower buffer
                decl = "%s = aie.buffer(%%tile_%s) {address = %s : i32, %s} : memref<8192xi16>" % (name, t, addr, rest)
                assert s.count(decl) == 1
                s = s.replace(decl, "%s = aie.buffer(%%tile_%s) {address = %d : i32, %s} : memref<8704xi16>" % (name, t, new, rest))
                old_bd = re.search(r"aie\.dma_bd\(%s : memref<8192xi16>\) \{bd_id = (\d+) : i32, dimensions = #aie<bd_dim_layout_array\[<size = 64, stride = 4>, <size = 32, stride = 256>, <size = 4, stride = 1>\]>, len = 8192 : i32" % re.escape(name), body)
                assert old_bd and int(old_bd.group(1)) == first, (t, name)
                new_bd = old_bd.group(0).replace("<size = 64, stride = 4>, <size = 32, stride = 256>", "<size = 66, stride = 4>, <size = 32, stride = 272>").replace("len = 8192", "len = 8448").replace("memref<8192xi16>", "memref<8704xi16>")
                assert s.count(old_bd.group(0)) == 1
                s = s.replace(old_bd.group(0), new_bd)
                # other uses of the buffer (the core's body, unused once the ELF exists) must agree on the type
                s = re.sub(r"(%s : )memref<8192xi16>" % re.escape(name), r"\1memref<8704xi16>", s)
                n += 1
    assert n == 32
    return s


EDITS = {
    "a_direct": lambda s: reroute_memtile(s, 0, 1),
    "b_direct": lambda s: reroute_memtile(s, 1, 0),
    "a66": a66,
}

if __name__ == "__main__":
    src, dst, edits = sys.argv[1], sys.argv[2], sys.argv[3:]
    s = open(src).read()
    for e in edits:
        s = EDITS[e](s)
    open(dst, "w").write(s)
