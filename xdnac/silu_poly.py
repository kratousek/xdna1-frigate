# SPDX-License-Identifier: Apache-2.0
"""[xopt] SiLU without a table (engine v9): 32-lane vector arithmetic instead of 2048 scalar table reads per tile.

    SiLU(x) = x * sigmoid(x) = relu(x) - d(|x|),      d(a) = a / (1 + e^a)

relu is exact and carries all large values; d is a small bump (0 at 0, max 0.2785 at a = 1.28, ~a * e^-a beyond),
approximated by ONE polynomial of degree n on [0, A] (Horner in v = 2a/A - 1, 16-bit fixed point). Everything is
integer arithmetic that the cores do with abs / mul / mac / srs (8 + 2n vector operations per 32 values):

    a  = |q|                                                q = requantised pre-activation (scale s_pre)
    V  = sat16(srs((a - amid) * kf, sf))                    v = V / 32768
    h  = C[n];  h = sat16(srs(h * V + C[k] * 2^15, 15))     k = n-1 .. 0;   h = d * L
    y  = sat16(srs(max(q, 0) * Rm - h * Pm, sR))

srs(x, s) = floor((x + 2^(s-1)) / 2^s)  (rnd_pos_inf), sat16 = saturation to int16; all sums fit 32 bits and y never
reaches -32768 (both checked for every one of the 65536 inputs when the layer is compiled).

The layer's domain is A = min(its pre-activation range, A_MAX); the range is at least 8, so the polynomial of a
narrow layer only spans what the layer can produce. A wide layer has A = A_MAX and a polynomial that is exactly 0
at V = 32767 (V saturates there): SiLU(x) = relu(x) for x >= A_MAX. Every polynomial is exactly 0 at V = -32768
(a = 0): SiLU(0) = 0. The coefficients use the whole int16 range (scale L = 32767 / largest Horner value).

Parameter vector of a layer (int32): [n, kf, sf, amid, Rm, Pm, sR, 0, C[0], .., C[n]]  (Rm < 2^16, the rest int16).
"""
from __future__ import annotations

import functools

import numpy as np
from numpy.polynomial import chebyshev as _ch
from numpy.polynomial import polynomial as _pl

DEG = 10
A_BY_DEG = {5: 8.0, 6: 9.0, 7: 9.0, 8: 10.0, 9: 11.0, 10: 11.0, 11: 12.0, 12: 12.0}   # best domain end per degree
A_MAX = A_BY_DEG[DEG]
NPRM = 8          # scalars before the coefficients
# |q| of q = -32768 as the cores compute it: "wrap" = 32768 (abs and the subtraction wrap around, the difference
# is exact), "sat" = 32767 (abs saturates)
ABS_MODE = __import__("os").environ.get("XO_SILU_ABS", "wrap")     # (the switch exists for the silicon check only)


def _absq(q: np.ndarray) -> np.ndarray:
    a = np.abs(q)
    return np.minimum(a, 32767) if ABS_MODE == "sat" else a


def bump(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    return a / (1.0 + np.exp(np.minimum(a, 700.0)))


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / (1.0 + np.exp(-np.clip(x, -700.0, 700.0)))


def _srs(x: np.ndarray, s: int) -> np.ndarray:
    return (x + (1 << (s - 1))) >> s if s > 0 else x


def _sat16(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -32768, 32767)


def _horner(V: np.ndarray, C) -> tuple:
    """Integer Horner scheme; also returns the largest |value| before saturation (must stay within int16)."""
    h = np.full(np.shape(V), int(C[-1]), dtype=np.int64)
    peak = abs(int(C[-1]))
    for k in range(len(C) - 2, -1, -1):
        h = _srs(h * V + (int(C[k]) << 15), 15)
        peak = max(peak, int(np.abs(h).max()))
        h = _sat16(h)
    return h, peak


_VALL = np.arange(-32768, 32768, dtype=np.int64)


@functools.lru_cache(maxsize=None)
def coefficients(A: float, deg: int, zero_top: bool):
    """(C, L): integer coefficients (monomials in v) of a near-minimax polynomial for L * d((v + 1) A / 2) on
    [-1, 1] that is 0 at v = -1 (and at v = 1 if zero_top). Lawson iteration on a weighted least-squares fit."""
    v = np.cos(np.pi * (np.arange(2001) + 0.5) / 2001)
    f = bump((v + 1.0) * A / 2.0)
    fac = np.array([1.0, 0.0, -1.0]) if zero_top else np.array([1.0, 1.0])        # (1 - v^2) or (1 + v)
    nb = deg + 1 - (len(fac) - 1)
    mono_b = [_pl.polymul(fac, _ch.cheb2poly(np.eye(nb)[k][: k + 1])) for k in range(nb)]
    B = np.stack([_pl.polyval(v, m) for m in mono_b], axis=1)
    w = np.ones_like(v)
    best, best_err = None, np.inf
    for _ in range(60):
        sw = np.sqrt(w)
        c, *_ = np.linalg.lstsq(B * sw[:, None], f * sw, rcond=None)
        e = np.abs(B @ c - f)
        if e.max() < best_err:
            best, best_err = c, e.max()
        w = np.maximum(w * e, 1e-300)
        w /= w.sum()
    mono = np.zeros(deg + 1)
    for k in range(nb):
        mono[: len(mono_b[k])] += best[k] * mono_b[k]
    # real Horner values -> the largest scale whose integer scheme stays inside int16
    vv = np.linspace(-1.0, 1.0, 4001)
    h, peak = np.full_like(vv, mono[-1]), abs(mono[-1])
    for k in range(deg - 1, -1, -1):
        h = h * vv + mono[k]
        peak = max(peak, float(np.abs(h).max()))
    L = 32700.0 / peak
    ends = np.array([-32768, 32767], dtype=np.int64)
    for _ in range(200):
        C = np.round(mono * L).astype(np.int64)
        found = None
        for d1 in sorted(range(-12, 13), key=abs) if zero_top else [0]:
            for d2 in sorted(range(-3, 4), key=abs) if zero_top else [0]:
                Ct = C.copy()
                Ct[1] += d1
                Ct[2] += d2
                Ct[0] = sum(int(Ct[k]) * (1 if k % 2 else -1) for k in range(1, deg + 1))   # exact 0 at V = -32768
                he, _ = _horner(ends, Ct)
                if he[0] == 0 and (not zero_top or he[1] == 0):
                    found = Ct
                    break
            if found is not None:
                break
        if found is not None and np.abs(found).max() <= 32767 and _horner(_VALL, found)[1] <= 32767:
            return tuple(int(x) for x in found), float(L)
        L *= 0.995
    raise ValueError(f"no int16 Horner scheme for A = {A}, degree {deg}")


def fit(s_pre: float, s_out: float, deg: int = DEG, a_max: float = None) -> np.ndarray:
    """Integer parameters of the layer's activation (see the module docstring)."""
    s_pre, s_out = float(s_pre), float(s_out)
    a_max = A_BY_DEG[int(deg)] if a_max is None else float(a_max)
    full = 32768.0 * s_pre                                  # real value of the largest |q|
    zero_top = full >= a_max
    A = float(a_max) if zero_top else float(np.ceil(full * 32.0) / 32.0)
    C, L = coefficients(A, int(deg), bool(zero_top))
    F = 65536.0 * s_pre / A                                 # V units per q unit
    sf = max(s for s in range(1, 16) if round(F * (1 << s)) <= 32767)
    kf = int(round(F * (1 << sf)))
    amid = -((-32768 * (1 << sf)) // kf)                    # ceil: a = 0 saturates V at -32768
    assert kf >= 1 and 1 <= amid <= 32767, (s_pre, kf, amid)
    q = np.arange(-32768, 32768, dtype=np.int64)
    r = np.maximum(q, 0)
    a = _absq(q)
    assert (a - amid).min() >= -32768 and (a - amid).max() <= 32767
    V = _sat16(_srs((a - amid) * kf, sf))
    h, peak = _horner(V, C)
    assert peak <= 32767
    R = s_pre / s_out
    for sR in range(24, 0, -1):
        Rm, Pm = int(round(R * (1 << sR))), int(round((2.0 ** sR) / (L * s_out)))
        if Rm > 65535 or Pm > 32767:
            continue
        while True:                                         # the deepest point of the bump must not saturate
            acc = r * Rm - h * Pm
            if _srs(acc, sR).min() >= -32767 or Pm <= 1:
                break
            Pm -= 1
        if Rm >= 1 and Pm >= 1 and acc.max() < 2 ** 31 and acc.min() >= -2 ** 31 and (r * Rm).max() < 2 ** 31:
            return np.array([deg, kf, sf, amid, Rm, Pm, sR, 0, *C], dtype=np.int64).astype(np.int32)
    raise ValueError(f"SiLU scales out of range (s_pre {s_pre}, s_out {s_out})")


def apply(q: np.ndarray, prm: np.ndarray) -> np.ndarray:
    """Bit-exact model of the engine v9 activation: int16 pre-activation -> int16 output."""
    n, kf, sf, amid, Rm, Pm, sR = (int(x) for x in prm[:7])
    C = [int(x) for x in prm[NPRM: NPRM + n + 1]]
    q = np.asarray(q).astype(np.int64)
    r = np.maximum(q, 0)
    V = _sat16(_srs((_absq(q) - amid) * kf, sf))
    h, _ = _horner(V, C)
    return _sat16(_srs(r * Rm - h * Pm, sR)).astype(np.int16)


def attach(g, w, deg: int = DEG, a_max: float = None) -> int:
    """Give every int16 SiLU convolution of a quantised graph the polynomial activation (the reference simulator and
    the generator then use it instead of the table). Returns the number of layers."""
    cnt = 0
    for n in g.nodes:
        if n.attrs.get("activation") != "SILU_LUT" or n.quant is None or n.quant.dtype != "int16":
            continue
        key = f"spoly_{n.id}"
        w[key] = fit(n.quant.act_lut_scale, n.quant.scale, deg, a_max)
        n.attrs["act_poly_key"] = key
        cnt += 1
    return cnt


def detach(g) -> None:
    for n in g.nodes:
        n.attrs.pop("act_poly_key", None)


if __name__ == "__main__":
    import sys
    import time
    from .quantizer import build_silu_lut_i16_pwl
    from .ref_sim import _apply_silu_lut_i16_pwl

    q = np.arange(-32768, 32768, dtype=np.int64)
    combos = [(8.0, 1.0), (8.0, 3.0), (8.0, 8.0), (10.0, 10.0), (12.0, 12.0), (16.0, 16.0), (24.0, 24.0), (40.0, 40.0), (12.0, 30.0)]
    print("max / rms error in output steps over every int16 input (layers: pre-activation range / output range)")
    print("    degree   | " + " | ".join(f"{p:g}/{o:g}".center(12) for p, o in combos) + " | worst real | fit s")
    for a_max, deg in [(0, 0)] + [(float(x), int(y)) for x, y in (s.split(":") for s in sys.argv[1:])]:
        cells, worst, t0 = [], 0.0, time.time()
        for pre, out in combos:
            s_pre, s_out = pre / 32767.0, out / 32767.0
            ref = silu(q * s_pre) / s_out
            ok = np.abs(ref) < 32000
            if deg:
                y = apply(q, fit(s_pre, s_out, deg, a_max)).astype(np.float64)
                assert y.min() >= -32767 and y[32768] == 0
            else:
                y = _apply_silu_lut_i16_pwl(q.astype(np.int16), build_silu_lut_i16_pwl(s_pre, s_out)).astype(np.float64)
            e = np.abs(y - ref)[ok]
            cells.append(f"{e.max():5.1f} / {np.sqrt((e ** 2).mean()):4.2f}")
            worst = max(worst, e.max() * s_out)
        tag = f"A {a_max:4.1f} n {deg:2d}" if deg else "table today"
        print(f"{tag:12s}| " + " | ".join(cells) + f" |  {worst:.1e}   | {time.time() - t0:.1f}")
