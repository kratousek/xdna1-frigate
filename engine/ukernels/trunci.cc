// SPDX-License-Identifier: Apache-2.0
// [xopt] On-chip epilog, stage 2, engine v9 (v8 + table-free SiLU): activation / clamp, ROW MASK, fused ADD.
//
// Direct-DMA convolutions address the activation tensors by a flat pixel index over the padded layout
// [(H+2) x (W+2)], so some rows of every tile are not real output pixels (they land on the padding pixels of the
// output record, which must hold zeros for a following 3x3 convolution). The mask zeroes them here:
//     row j (flat, counted from the first tile of the convolution) is valid  <=>  (j mod Wp) < Wv  and  j < rows
// Parameter block (parked by stage 1 at int32 index 1280..):
//   1280 mode | 1281 qmin | 1282 qmax | 1283 q6
//   1284 mask enable | 1285 Wp | 1286 Wv | 1287 x0 | 1288 rows | 1289 256 mod Wp | 1290 64 mod Wp | 1291 tiles
// (v8: with q pixels per tile row the generator sends Wp, the per-column x0 and count, and (256 q) mod Wp /
// (64 q) mod Wp in the same fields - the core only sees positions.)
// `row` (0..3) is this core's 64-row slice of the tile, `state` = (tile index << 16) | (x phase of the tile's row 0);
// the next state is returned and carried by the core's main loop (0 after the last tile / without mask).
//
// Stage 1 (matmul.cc: xdna_epilog_stage1) left in `in`:
//   int16 q[2048]        requantized values, packed in output-tile order [j = n/8][z = m/4][r][t]
//   int32 index 1280..1471: the parameter block bytes 2624..3391 (mode, mask, residual); 1472.. = the lane masks
//   (written here); 1536..2047 is scratch.

// v9: SiLU WITHOUT A TABLE. The 2048 scalar table reads of a tile (4530 cycles + 580 of interpolation) are replaced
// by 32-lane arithmetic, exactly as xdnac/silu_poly.py computes it (srs = shift, round half up, saturate to int16):
//     V = srs((|q| - amid) * kf, sf)                  |q| mapped to the polynomial's variable, saturated at the ends
//     h = C[n];  h = srs(h * V + C[k] * 2^15, 15)     k = n-1 .. 0  (Horner; the constant rides in the accumulator)
//     y = srs(max(q, 0) * Rm - h * Pm, sR)            SiLU(x) = relu(x) - d(|x|),  d(a) = a / (1 + e^a)
// Activation parameters (int32) at the parameter block byte 1600 (`pb` = the core's copy of the block):
//     0 n | 1 kf | 2 sf | 3 amid | 4 Rm (u16) | 5 Pm | 6 sR | 8.. C[0..n]
// A Horner step is a multiply-accumulate (5 cycles until its result can be shifted) and a shift (4 cycles until the
// next multiply): 9 cycles, whatever else happens. The loop therefore runs SIX vectors side by side - one step of all
// six takes the same 9 cycles - which is what the 12 vector registers allow (6 x V, the h in flight). Everything else
// is reloaded from memory when needed (volatile: the compiler would otherwise keep 15 constants in registers and
// spill them to the 1 KB stack): the constants are broadcast once per tile into the free upper part of the
// accumulator buffer (in + 1536..), a constant is loaded straight into an accumulator with the up-shift.
// 64 vectors = 11 trips of six; the last trip starts at vector 58 and recomputes two vectors.
#ifndef XDNA_DEG
#define XDNA_DEG 10
#endif
#define XDNA_UNR _Pragma("clang loop unroll(full)")
#define XDNA_VL(p) (*(volatile v32int16 *)(p))
#define XDNA_P 6

extern "C" {
// v8: the mask of the 64 rows is computed with two vector compares instead of a scalar loop over the rows.
// Row i of this core's slice sits at  x_i = (x + i * step) mod Wp  (x = position of row 0, step = pixels per tile
// row); the generator sends IS[i] = (i * step) mod Wp for i = 0..63 as 64 int16 at the parameter block bytes
// 3392..3519 (`pb` = the core's copy of the block), so x + IS[i] < 2 Wp needs one conditional subtraction.
// Bit i of inv0 / inv1 = row i / 32 + i is not a real output pixel; each nibble becomes the 32-bit lane mask of one
// output vector (4 rows x 8 channels, 0xFF per row) by a multiply:  n * 0x00204081 puts bit k of n at bit 8k.
int trunci_i32_i16_64x32(int *in, long long row_arg, int state, short *out, long long offsetOut,
                         const signed char *pb) {
  const int mode = in[1280];
  unsigned *msk = (unsigned *)(in + 1472);          // v9: kept in the accumulator buffer (the residual pass reads it there)
  int next = 0;
  if (in[1284] & 1) {
    const unsigned Wp = (unsigned)in[1285], Wv = (unsigned)in[1286], ntiles = (unsigned)in[1291];
    const unsigned row = (unsigned)row_arg;
    unsigned t = (unsigned)state >> 16, xt = (unsigned)state & 0xFFFFu;
    if (t == 0 || t >= ntiles) { t = 0; xt = (unsigned)in[1287]; }
    unsigned x = xt + row * (unsigned)in[1290];          // < 4 Wp
    x = (x >= Wp) ? x - Wp : x;
    x = (x >= Wp) ? x - Wp : x;
    x = (x >= Wp) ? x - Wp : x;
    const int left = in[1288] - (int)(t * 256u + row * 64u);
    const v32int16 *is = (const v32int16 *)(pb + 3392);
    const v32int16 vx = broadcast_to_v32int16((short)x);
    const v32int16 vwp = broadcast_to_v32int16((short)Wp);
    const v32int16 vwv = broadcast_to_v32int16((short)Wv);
    v32int16 x0 = add(vx, is[0]), x1 = add(vx, is[1]);
    x0 = sel(x0, sub(x0, vwp), ge(x0, vwp));
    x1 = sel(x1, sub(x1, vwp), ge(x1, vwp));
    unsigned inv0 = ge(x0, vwv), inv1 = ge(x1, vwv);
    if (left < 64) {                                     // the last tile: rows >= left do not exist
      if (left <= 0) {
        inv0 = inv1 = 0xFFFFFFFFu;
      } else if (left < 32) {
        inv0 |= 0xFFFFFFFFu << left;
        inv1 = 0xFFFFFFFFu;
      } else if (left > 32) {
        inv1 |= 0xFFFFFFFFu << (left - 32);
      } else {
        inv1 = 0xFFFFFFFFu;
      }
    }
    for (unsigned z = 0; z < 8; ++z) {
      msk[z] = ((((inv0 >> (4 * z)) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
      msk[z + 8] = ((((inv1 >> (4 * z)) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
    }
    xt += (unsigned)in[1289];
    if (xt >= Wp) xt -= Wp;
    next = (t + 1 < ntiles) ? (int)(((t + 1) << 16) | xt) : 0;
  } else {
    for (unsigned z = 0; z < 16; ++z) msk[z] = 0;
  }
  const v32int16 zero = broadcast_zero_to_v32int16();

  if (mode != 0) {
    // mode 1 = NONE (clamp qmin..qmax), mode 2 = RELU (0..qmax), mode 3 = RELU6 (0..q6)
    const short qmin_s = (short)((mode == 1) ? in[1281] : 0);
    const short qmax_s = (short)((mode == 3) ? in[1283] : in[1282]);
    const v32int16 vlo = broadcast_to_v32int16(qmin_s);
    const v32int16 vhi = broadcast_to_v32int16(qmax_s);
    const v32int16 *__restrict s = (const v32int16 *)in;
    v32int16 *__restrict d = (v32int16 *)out;
    for (unsigned i = 0; i < 64; ++i) {
      d[i] = sel(min(max(s[i], vlo), vhi), zero, msk[i & 15]);
    }
    return next;
  }

  // mode 0 = SiLU, table-free (bit-exact with xdnac/silu_poly.py)
  const int *__restrict ap = (const int *)(pb + 1600);
  const int sf = ap[2], sr = ap[6];
  v32int16 *cv = (v32int16 *)(in + 1536);             // C[0..n], kf, amid, Rm, Pm
  for (unsigned k = 0; k <= XDNA_DEG; ++k) cv[k] = broadcast_to_v32int16((short)ap[8 + k]);
  cv[XDNA_DEG + 1] = broadcast_to_v32int16((short)ap[1]);
  cv[XDNA_DEG + 2] = broadcast_to_v32int16((short)ap[3]);
  cv[XDNA_DEG + 3] = broadcast_to_v32int16((short)ap[4]);
  cv[XDNA_DEG + 4] = broadcast_to_v32int16((short)ap[5]);
  {                                                   // the 16 lane masks, once per quarter of the tile
    const v16int32 mv = *(const v16int32 *)(in + 1472);
    v16int32 *md = (v16int32 *)(in + 1984);
    md[0] = mv; md[1] = mv; md[2] = mv; md[3] = mv;
  }
  const unsigned *m64 = (const unsigned *)(in + 1984);
  const unsigned prev_sat = get_sat();
  const unsigned prev_rnd = get_rnd();
  set_satmode(1);
  set_rnd(rnd_pos_inf);
  const v32int16 *qb = (const v32int16 *)in;
  v32int16 *__restrict ob = (v32int16 *)out;
  unsigned cur = 0;
  for (unsigned t = 0; t < (64 + XDNA_P - 1) / XDNA_P; ++t) {
    const v32int16 *pq = qb + cur;
    v32int16 *__restrict po = ob + cur;
    const unsigned *pm_ = m64 + cur;
    v32int16 V[XDNA_P], h[XDNA_P], y[XDNA_P];
    {
      const v32int16 kf = XDNA_VL(cv + XDNA_DEG + 1), amid = XDNA_VL(cv + XDNA_DEG + 2);
      XDNA_UNR for (unsigned j = 0; j < XDNA_P; ++j)
        V[j] = lsrs(mul_elem_32(sub(abs(XDNA_VL(pq + j)), amid), kf), sf);
    }
    {
      const v32int16 cn = XDNA_VL(cv + XDNA_DEG);
      const v32acc32 c = sups(XDNA_VL(cv + XDNA_DEG - 1), 15);
      XDNA_UNR for (unsigned j = 0; j < XDNA_P; ++j) h[j] = lsrs(mac_elem_32(cn, V[j], c), 15);
    }
    XDNA_UNR for (int k = XDNA_DEG - 2; k >= 0; --k) {
      const v32acc32 c = sups(XDNA_VL(cv + k), 15);
      XDNA_UNR for (unsigned j = 0; j < XDNA_P; ++j) h[j] = lsrs(mac_elem_32(h[j], V[j], c), 15);
    }
    {
      const v32uint16 rm = (v32uint16)XDNA_VL(cv + XDNA_DEG + 3);
      const v32int16 pm = XDNA_VL(cv + XDNA_DEG + 4);
      XDNA_UNR for (unsigned j = 0; j < XDNA_P; ++j) {
        const v32int16 rr = max(XDNA_VL(pq + j), zero);
        y[j] = sel(lsrs(msc_elem_32(h[j], pm, mul_elem_32(rr, rm)), sr), zero, pm_[j]);
      }
    }
    XDNA_UNR for (unsigned j = 0; j < XDNA_P; ++j) po[j] = y[j];
    cur = (cur + XDNA_P > 64 - XDNA_P) ? 64 - XDNA_P : cur + XDNA_P;
  }
  set_satmode(prev_sat);
  set_rnd(prev_rnd);
  return next;
}

// RESIDUAL (an ADD fused into this convolution), exactly as xdna-ref-sim computes the ADD:
//     out = clamp( srs(a * m_a, s_a) + srs(b * m_b, s_b), qmin, qmax ),   srs = round half away from zero
// b = this tile (already activated, in `out`), a = the other operand, streamed as one more A chunk (64 rows x 128 ch;
// this core's channels are 32*col .. 32*col+31). The multipliers have 30 bits: a * m = (a * mH) * 2^16 + a * mL in
// 64-bit accumulators. mul_elem_16_2 pairs the elements i and i+16; the multiplier vectors hold the limb in the
// elements 0..15 and zeros above, so each call multiplies the lower 16 elements of its first operand.
// Parked parameters: 1292 enable | 1293 s_a | 1294 s_b | 1328.. 4 x v32uint16: mHa mLa mHb mLb | 1456 qmin | 1457 qmax
// The row mask of this tile is at 1472.. (left there by the epilog above).
// The A buffer holds the chunk in the engine v6 layout: 4x4 blocks [i = k/4][zz = position/4] (17 blocks per i),
// each [r][s] (16 int16).
// An output vector (j, z) = rows 4z..4z+3 x channels 8j..8j+7 needs the blocks i0 = 8*col + 2j (t = 0..3) and
// i0 + 1 (t = 4..7); interleaving their rows (64-bit elements) gives the output lane order r*8 + t.
void xdna_residual_pass(short *__restrict out, const short *__restrict res, long long col_arg, int *__restrict in) {
  const unsigned col = (unsigned)col_arg;
  const int sa = in[1293], sb = in[1294];
  const v32uint16 *__restrict mv = (const v32uint16 *)(in + 1328);
  const v32uint16 mHa = mv[0], mLa = mv[1], mHb = mv[2], mLb = mv[3];
  const v16int32 qlo = broadcast_to_v16int32(in[1456]);
  const v16int32 qhi = broadcast_to_v16int32(in[1457]);
  const v32int16 zero = broadcast_zero_to_v32int16();
  const unsigned *__restrict msk = (const unsigned *)(in + 1472);
  const unsigned prev_sat = get_sat();
  const unsigned prev_rnd = get_rnd();
  set_satmode(1);
  set_rnd(rnd_sym_inf);
  for (unsigned j = 0; j < 4; ++j) {
    const v16int16 *__restrict px = (const v16int16 *)(res + (8 * col + 2 * j) * 272);     // 17 blocks per K-group
    const v16int16 *__restrict py = px + 17;
    v32int16 *__restrict o = (v32int16 *)(out + 512 * j);
    for (unsigned z = 0; z < 16; ++z) {
      const v32int16 a0 = shuffle(set_v32int16(0, px[z]), set_v32int16(0, py[z]), T64_2x8_lo);
      const v32int16 b0 = o[z];
      const v32int16 a1 = set_v32int16(0, extract_v16int16(a0, 1));
      const v32int16 b1 = set_v32int16(0, extract_v16int16(b0, 1));
      v16acc64 p = mul_elem_16_2_conf(a0, __SIGN_SIGNED, mHa, __SIGN_UNSIGNED, 0);
      p = mac_elem_16_2_conf(a0, __SIGN_SIGNED, mLa, __SIGN_UNSIGNED, p, 0, 1, 0, 0);
      v16int32 s0 = lsrs(p, sa, 1);
      p = mul_elem_16_2_conf(b0, __SIGN_SIGNED, mHb, __SIGN_UNSIGNED, 0);
      p = mac_elem_16_2_conf(b0, __SIGN_SIGNED, mLb, __SIGN_UNSIGNED, p, 0, 1, 0, 0);
      s0 = add(s0, lsrs(p, sb, 1));
      p = mul_elem_16_2_conf(a1, __SIGN_SIGNED, mHa, __SIGN_UNSIGNED, 0);
      p = mac_elem_16_2_conf(a1, __SIGN_SIGNED, mLa, __SIGN_UNSIGNED, p, 0, 1, 0, 0);
      v16int32 s1 = lsrs(p, sa, 1);
      p = mul_elem_16_2_conf(b1, __SIGN_SIGNED, mHb, __SIGN_UNSIGNED, 0);
      p = mac_elem_16_2_conf(b1, __SIGN_SIGNED, mLb, __SIGN_UNSIGNED, p, 0, 1, 0, 0);
      s1 = add(s1, lsrs(p, sb, 1));
      s0 = min(max(s0, qlo), qhi);
      s1 = min(max(s1, qlo), qhi);
      o[z] = sel((v32int16)shuffle(s0, s1, T16_32x2_lo), zero, msk[z]);
    }
  }
  set_satmode(prev_sat);
  set_rnd(prev_rnd);
}
}  // extern "C"
