# SPDX-License-Identifier: Apache-2.0
"""Parser / pretty-printer / builder for XAie TXN control code (npu_inst.txt) of an iree-amd-aie npu1 design.

Only the op kinds that occur in these designs are handled:
  0x00 write32, 0x01 blockwrite (shim DMA BD = 8 words), 0x80 TCT sync, 0x81 DDR address patch.
Shim DMA BD register layout is taken from aie-rt xaiemlgbl_params.h (NOC_MODULE_DMA_BD*).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Optional

OP_WRITE32, OP_BLOCKWRITE, OP_TCT_SYNC, OP_DDR_PATCH = 0x00, 0x01, 0x80, 0x81
SHIM_BD_BASE, SHIM_BD_STRIDE, SHIM_NUM_BDS = 0x1D000, 0x20, 16
QUEUE_REGS = {0x1D204: "S2MM0", 0x1D20C: "S2MM1", 0x1D214: "MM2S0", 0x1D21C: "MM2S1"}


def col_of(reg: int) -> int:
    return (reg >> 25) & 0x7F


def local(reg: int) -> int:
    return reg & 0xFFFFF


@dataclass
class Bd:
    """Decoded shim DMA buffer descriptor. Sizes/steps are in 32-bit words, steps are real strides."""
    length: int = 0
    d0_wrap: int = 0
    d0_step: int = 1
    d1_wrap: int = 0
    d1_step: int = 1
    d2_step: int = 1
    iter_wrap: int = 1
    iter_step: int = 1
    burst: int = 0
    next_bd: Optional[int] = None
    tlast_suppress: bool = False
    w2: int = 0          # packet / out-of-order fields, kept verbatim
    w5_hi: int = 0       # SMID / AxCache / AxQoS, kept verbatim
    w7_lo: int = 0       # lock fields, kept verbatim

    @staticmethod
    def decode(w: List[int]) -> "Bd":
        b = Bd()
        b.length = w[0]
        b.w2 = w[2]
        b.d0_wrap = (w[3] >> 20) & 0x3FF
        b.d0_step = (w[3] & 0xFFFFF) + 1
        b.burst = (w[4] >> 30) & 0x3
        b.d1_wrap = (w[4] >> 20) & 0x3FF
        b.d1_step = (w[4] & 0xFFFFF) + 1
        b.w5_hi = w[5] & 0xFFF00000
        b.d2_step = (w[5] & 0xFFFFF) + 1
        b.iter_wrap = ((w[6] >> 20) & 0x3F) + 1
        b.iter_step = (w[6] & 0xFFFFF) + 1
        b.tlast_suppress = bool(w[7] >> 31)
        b.next_bd = ((w[7] >> 27) & 0xF) if (w[7] >> 26) & 1 else None
        b.w7_lo = w[7] & 0x01FFFFFF
        assert (w[7] >> 25) & 1, "BD not valid"
        return b

    def encode(self) -> List[int]:
        w = [0] * 8
        w[0] = self.length
        w[1] = 0
        w[2] = self.w2
        w[3] = ((self.d0_wrap & 0x3FF) << 20) | ((self.d0_step - 1) & 0xFFFFF)
        w[4] = (self.burst << 30) | ((self.d1_wrap & 0x3FF) << 20) | ((self.d1_step - 1) & 0xFFFFF)
        w[5] = self.w5_hi | ((self.d2_step - 1) & 0xFFFFF)
        w[6] = (((self.iter_wrap - 1) & 0x3F) << 20) | ((self.iter_step - 1) & 0xFFFFF)
        w[7] = (self.w7_lo & 0x01FFFFFF) | (1 << 25)
        if self.next_bd is not None:
            w[7] |= (1 << 26) | ((self.next_bd & 0xF) << 27)
        if self.tlast_suppress:
            w[7] |= 1 << 31
        return w

    def __str__(self) -> str:
        s = f"len={self.length}w d0={self.d0_wrap}x{self.d0_step} d1={self.d1_wrap}x{self.d1_step} d2=*x{self.d2_step}"
        if self.iter_wrap > 1 or self.iter_step > 1:
            s += f" iter={self.iter_wrap}x{self.iter_step}"
        if self.next_bd is not None:
            s += f" next=BD{self.next_bd}"
        if self.tlast_suppress:
            s += " tlast_suppress"
        return s


@dataclass
class Op:
    kind: int
    raw: bytes
    reg: int = 0
    value: int = 0
    words: List[int] = field(default_factory=list)   # blockwrite payload
    arg_idx: int = 0
    arg_plus: int = 0

    def describe(self) -> str:
        if self.kind == OP_WRITE32:
            q = QUEUE_REGS.get(local(self.reg))
            if q:
                return (f"write32  col{col_of(self.reg)} {q}_TASK_QUEUE <- bd={self.value & 0xF} "
                        f"repeat={(self.value >> 16) & 0xFF} token={self.value >> 31}")
            return f"write32  reg=0x{self.reg:08X} val=0x{self.value:08X}"
        if self.kind == OP_BLOCKWRITE:
            l = local(self.reg)
            if SHIM_BD_BASE <= l < SHIM_BD_BASE + SHIM_BD_STRIDE * SHIM_NUM_BDS and len(self.words) == 8:
                return f"shim BD  col{col_of(self.reg)} BD{(l - SHIM_BD_BASE) // SHIM_BD_STRIDE}: {Bd.decode(self.words)}"
            return f"blockwr  reg=0x{self.reg:08X} n={len(self.words)}"
        if self.kind == OP_DDR_PATCH:
            l = local(self.reg)
            return (f"ddrpatch col{col_of(self.reg)} BD{(l - SHIM_BD_BASE) // SHIM_BD_STRIDE} "
                    f"arg{self.arg_idx} +{self.arg_plus} bytes")
        if self.kind == OP_TCT_SYNC:
            w = struct.unpack("<4I", self.raw)
            return f"tctsync  w2=0x{w[2]:08X} w3=0x{w[3]:08X}"
        return f"op 0x{self.kind:02X} ({len(self.raw)} bytes)"


def load_words(path: str) -> List[int]:
    with open(path) as f:
        return [int(l.strip(), 16) for l in f if l.strip()]


def parse(words: List[int]):
    raw = struct.pack(f"<{len(words)}I", *words)
    header, num_ops, total = raw[:16], words[2], words[3]
    assert total == len(raw), (total, len(raw))
    ops: List[Op] = []
    p = 16
    for _ in range(num_ops):
        kind = raw[p]
        if kind == OP_WRITE32:
            sz = struct.unpack_from("<I", raw, p + 20)[0]
            reg = struct.unpack_from("<Q", raw, p + 8)[0]
            val = struct.unpack_from("<I", raw, p + 16)[0]
            ops.append(Op(kind, raw[p:p + sz], reg=reg, value=val))
        elif kind == OP_BLOCKWRITE:
            sz = struct.unpack_from("<I", raw, p + 12)[0]
            reg = struct.unpack_from("<I", raw, p + 8)[0]
            payload = list(struct.unpack_from(f"<{(sz - 16) // 4}I", raw, p + 16))
            ops.append(Op(kind, raw[p:p + sz], reg=reg, words=payload))
        elif kind == OP_DDR_PATCH:
            sz = struct.unpack_from("<I", raw, p + 4)[0]
            reg = struct.unpack_from("<Q", raw, p + 24)[0]
            ai, ap = struct.unpack_from("<QQ", raw, p + 32)
            ops.append(Op(kind, raw[p:p + sz], reg=reg, arg_idx=ai, arg_plus=ap))
        elif kind >= 0x80:
            sz = struct.unpack_from("<I", raw, p + 4)[0]
            ops.append(Op(kind, raw[p:p + sz]))
        else:
            raise ValueError(f"unknown op 0x{kind:02X} at byte {p}")
        p += sz
    assert p == len(raw)
    return header, ops


# ---- builders -------------------------------------------------------------------------------

def mk_write32(reg: int, value: int) -> bytes:
    # byte 2 of the header mirrors the low reg byte in compiler output; keep streams identical
    return struct.pack("<IIQII", OP_WRITE32 | ((reg & 0xFF) << 16), 0, reg, value, 24)


def mk_blockwrite(reg: int, payload: List[int]) -> bytes:
    return struct.pack("<IIII", OP_BLOCKWRITE | ((reg & 0xFF) << 16), 0, reg, 16 + 4 * len(payload)) + struct.pack(f"<{len(payload)}I", *payload)


def mk_ddr_patch(reg: int, arg_idx: int, arg_plus: int) -> bytes:
    return struct.pack("<IIQQQQQ", OP_DDR_PATCH, 48, 0, 0, reg, arg_idx, arg_plus)


def bd_reg(col: int, bd: int) -> int:
    return (col << 25) | (SHIM_BD_BASE + SHIM_BD_STRIDE * bd)


def mk_bd(col: int, bd_id: int, bd: Bd, arg_idx: int, byte_off: int) -> bytes:
    """Program one shim BD and patch its base address to (arg BO address + byte_off)."""
    assert byte_off % 4 == 0 and byte_off >= 0
    return mk_blockwrite(bd_reg(col, bd_id), bd.encode()) + mk_ddr_patch(bd_reg(col, bd_id) + 4, arg_idx, byte_off)


def assemble(header: bytes, chunks: List[bytes], num_ops: int) -> bytes:
    body = b"".join(chunks)
    h = bytearray(header)
    struct.pack_into("<II", h, 8, num_ops, 16 + len(body))
    return bytes(h) + body


if __name__ == "__main__":
    import sys
    hdr, ops = parse(load_words(sys.argv[1]))
    print("header:", struct.unpack("<4I", hdr), "ops:", len(ops))
    for i, o in enumerate(ops):
        print(f"{i:3d} {o.describe()}")
