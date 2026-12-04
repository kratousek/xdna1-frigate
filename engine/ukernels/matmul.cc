// SPDX-License-Identifier: Apache-2.0
// [xopt] Engine v6 / v7 / v8 micro-kernels (Peano, AIE2 / npu1): W8A16 tile engine with a SLIDING WINDOW along the M axis.
//
// A chunk in the core (written by the core's S2MM DMA, 66 positions x 128 int16 per transfer):
//     K-group major: group i (4 K values) holds 17 blocks of 4 positions x 4 K = 16 int16 each ([r][s]);
//     block (i, zz) at int16 offset (i*17 + zz)*16; positions 0..65 are sent, 66/67 are never read as data.
// B chunk: [j = n/8][i = k/4][s][t], 32 bytes per (j, i).   Accumulators: [j][z = m/4], 32 x int32 each.
//
// One call adds  A(shifted by sh/8 positions) x B  over nk K-groups:  output row m uses position m + sh/8.
// The two 4x4 blocks of an output row pair (z, z+1) come from ONE register pair {zz, zz+1 | zz+2} by two byte
// shifts (sh and sh + 32): no extract, no register move - the loop keeps 1 MAC per cycle, like the plain matmul.
// sh = 0 is the plain (unshifted) product, so 1x1 convolutions use the same kernel.

// Engine v7 = v6 without the accumulator set-up of a tile: `first` != 0 marks the first product of a tile, whose
// accumulators start from zero in the registers (no zero_fill pass over the buffer, no load).
// (Taking two weight chunks per call - one accumulator load / store for two taps - was measured SLOWER: the core then
// holds both weight buffers and the weight stream cannot run ahead.)
extern "C" void xdna_mac(const short *__restrict pA, const signed char *__restrict pB, int *__restrict pC,
                         unsigned nk, unsigned sh, unsigned first) {
  const unsigned sh2 = sh + 32;
  for (unsigned z = 0; z < 16; z += 2) {
    v32acc32 *__restrict pC0 = (v32acc32 *)(pC + z * 32);
    v32acc32 *__restrict pC1 = (v32acc32 *)(pC + (z + 1) * 32);
    for (unsigned j = 0; j < 4; j += 2) {
      const v32int16 *__restrict a0 = (const v32int16 *)(pA + z * 16);
      const v16int16 *__restrict q0 = (const v16int16 *)(pA + (z + 2) * 16);
      const v32int8 *__restrict pB0 = (const v32int8 *)(pB + j * 32 * 32);
      const v32int8 *__restrict pB1 = (const v32int8 *)(pB + (j + 1) * 32 * 32);
      v32acc32 c00, c01, c10, c11;
      if (first) {
        c00 = c01 = c10 = c11 = broadcast_zero_to_v32acc32();
      } else {
        c00 = *pC0; c01 = *(pC0 + 16); c10 = *pC1; c11 = *(pC1 + 16);
      }
#pragma clang loop min_iteration_count(4)
#pragma clang loop max_iteration_count(32)
      for (unsigned i = 0; i < nk; ++i) {
        const v32int16 X = *a0, Y = set_v32int16(0, *q0);
        a0 = (const v32int16 *)((const short *)a0 + 272);
        q0 += 17;
        const v32int16 A0 = shift_bytes(X, Y, sh);
        const v32int16 A1 = shift_bytes(X, Y, sh2);
        const v64int8 B0 = set_v64int8(0, *pB0++), B1 = set_v64int8(0, *pB1++);
        c00 = mac_4x4_4x8(A0, B0, c00);
        c01 = mac_4x4_4x8(A0, B1, c01);
        c10 = mac_4x4_4x8(A1, B0, c10);
        c11 = mac_4x4_4x8(A1, B1, c11);
      }
      *pC0 = c00; *(pC0 + 16) = c01; *pC1 = c10; *(pC1 + 16) = c11;
      pC0 += 32; pC1 += 32;
    }
  }
}

// The parameter block is the first B chunk of a tile; the B buffers are reused by the weight chunks that follow,
// so the core keeps a copy (bytes 0..3391: plan, epilog constants, SiLU table, mask, residual parameters).
extern "C" void xdna_stash(const signed char *__restrict src, signed char *__restrict dst) {
  // v9: 41 x 64 bytes - the block's bytes 0..1727 (plan, requantisation, activation parameters) and 2624..3519 (mode,
  // mask, residual, row-mask vectors); 1728..2623 (the SiLU table of v8) are not used any more. Eight vectors are
  // loaded before they are stored, so loads and stores share cycles.
  const v64int8 *__restrict s = (const v64int8 *)src;
  v64int8 *__restrict d = (v64int8 *)dst;
  for (unsigned i = 0; i < 24; i += 8) {
    const v64int8 a0 = s[i], a1 = s[i + 1], a2 = s[i + 2], a3 = s[i + 3];
    const v64int8 a4 = s[i + 4], a5 = s[i + 5], a6 = s[i + 6], a7 = s[i + 7];
    d[i] = a0; d[i + 1] = a1; d[i + 2] = a2; d[i + 3] = a3;
    d[i + 4] = a4; d[i + 5] = a5; d[i + 6] = a6; d[i + 7] = a7;
  }
  {
    const v64int8 a0 = s[24], a1 = s[25], a2 = s[26], a3 = s[41], a4 = s[42], a5 = s[43], a6 = s[44], a7 = s[45];
    d[24] = a0; d[25] = a1; d[26] = a2; d[41] = a3; d[42] = a4; d[43] = a5; d[44] = a6; d[45] = a7;
  }
  const v64int8 b0 = s[46], b1 = s[47], b2 = s[48], b3 = s[49], b4 = s[50], b5 = s[51], b6 = s[52], b7 = s[53], b8 = s[54];
  d[46] = b0; d[47] = b1; d[48] = b2; d[49] = b3; d[50] = b4; d[51] = b5; d[52] = b6; d[53] = b7; d[54] = b8;
}

// clang-format off
// --- conv3x3-test addition: on-chip epilog, stage 1 ---------------------------------------------
// A weight tile that starts with XDNA_EPI_MAGIC is not weights but the per-layer epilog parameter block,
// sent in-band (engine v6: as the FIRST chunk of every tile; the core keeps a copy). The finished int32 accumulator tile
// (2048 values, layout [j = n/8][z = m/4][r][t]) is requantised IN PLACE to 2048 packed int16:
//     q = sat16( round_half_away_from_zero( (acc + bias[n]) * mult[n] / 2^shift[n] ) )      (== xdna-ref-sim)
// The per-channel shift is folded into the multiplier, M'[n] = mult[n] << (S - shift[n]) (< 2^48, limbs
// M2:M1:M0), so one uniform shift-round-saturate by S finishes it. a = acc + bias is split into its 16-bit
// halves (aH signed, aL unsigned) and multiplied limb by limb, Horner style, in 64-bit accumulators:
//     a*M' = ((aH*M2 * 2^16 + aH*M1 + aL*M2) * 2^16 + aH*M0 + aL*M1) * 2^16 + aL*M0
// AIE2 has no 32x32 element multiply: mul_elem_16_2 gives lane i = x[i]*y[i] + x[i+16]*y[i+16] over 16-bit
// elements, so the halves are de-interleaved into x[0..15] and the limb vectors carry zeros in y[16..31].
// Cores have no data section, hence no globals/tables: everything comes from the parameter block.
// a is first clamped to +-A[n], the magnitude beyond which the result saturates anyway, so that a*M' can
// never leave 64 bits whatever the accumulators hold.
//   block bytes: 0 magic | 8 int32 S
//                64 + 384*j, j = 0..3, 64 B each: bias | +A | -A (16 x i32) | M2 | M1 | M0 (16 x u16, 16 zeros)
//                1600: activation parameters of engine v9 (int32, see trunci.cc) | 2624: int32 mode ...
// The second half of the accumulator buffer is free afterwards; bytes 1600..2815 of the block are parked
// there for stage 2 (the trunci ukernel): int32 index 1024 = lut32, 1280 = mode, 1296 / 1312 = constants.
#define XDNA_EPI_MAGIC0 0x414E4458u /* bytes 'X','D','N','A' */
#define XDNA_EPI_MAGIC1 0x32454941u /* bytes 'A','I','E','2' */

// v8: four vectors per trip, all loaded before the first is stored, and restrict pointers. The requantisation is
// done in place (dst[v] = bytes 32v.. of the j-th quarter, src[v] = bytes 64v.. of the j-th half): a store only ever
// lands on values that were loaded long before, so the compiler may overlap the trips - which it cannot know by
// itself, the plain loop ran strictly load -> 6 MACs -> store (30 cycles per vector, now 12).
#define XDNA_RQ(a, p)                                                                \
  {                                                                                  \
    const v32uint16 xl = (v32uint16)shuffle(a, T16_32x2_lo);  /* aL in 0..15 */      \
    const v32int16 xh = shuffle(a, T16_32x2_hi);              /* aH in 0..15 */      \
    p = mul_elem_16_2_conf(xh, __SIGN_SIGNED, m2, __SIGN_UNSIGNED, 0);               \
    p = mac_elem_16_2_conf(xh, __SIGN_SIGNED, m1, __SIGN_UNSIGNED, p, 0, 1, 0, 0);   \
    p = mac_elem_16_2_conf(xl, __SIGN_UNSIGNED, m2, __SIGN_UNSIGNED, p, 0, 0, 0, 0); \
    p = mac_elem_16_2_conf(xh, __SIGN_SIGNED, m0, __SIGN_UNSIGNED, p, 0, 1, 0, 0);   \
    p = mac_elem_16_2_conf(xl, __SIGN_UNSIGNED, m1, __SIGN_UNSIGNED, p, 0, 0, 0, 0); \
    p = mac_elem_16_2_conf(xl, __SIGN_UNSIGNED, m0, __SIGN_UNSIGNED, p, 0, 1, 0, 0); \
  }

extern "C" void xdna_epilog_stage1(int *__restrict acc, const signed char *__restrict pb) {
  const int S = *(const int *)(pb + 8);
  const unsigned prev_sat = get_sat();
  const unsigned prev_rnd = get_rnd();
  set_satmode(1);
  set_rnd(rnd_sym_inf);
  for (unsigned j = 0; j < 4; ++j) {
    const v16int32 *__restrict cv = (const v16int32 *)(pb + 64 + 384 * j);
    const v16int32 bias = cv[0], hi = cv[1], lo = cv[2];
    const v32uint16 m2 = (v32uint16)cv[3], m1 = (v32uint16)cv[4], m0 = (v32uint16)cv[5];
    const v16int32 *__restrict src = (const v16int32 *)(acc + 512 * j);
    v16int16 *__restrict dst = (v16int16 *)((short *)acc + 512 * j);
    for (unsigned v = 0; v < 32; v += 4) {
      const v32int16 a0 = (v32int16)max(min(src[v] + bias, hi), lo);
      const v32int16 a1 = (v32int16)max(min(src[v + 1] + bias, hi), lo);
      const v32int16 a2 = (v32int16)max(min(src[v + 2] + bias, hi), lo);
      const v32int16 a3 = (v32int16)max(min(src[v + 3] + bias, hi), lo);
      v16acc64 p0, p1, p2, p3;
      XDNA_RQ(a0, p0) XDNA_RQ(a1, p1) XDNA_RQ(a2, p2) XDNA_RQ(a3, p3)
      dst[v] = ssrs(p0, S); dst[v + 1] = ssrs(p1, S); dst[v + 2] = ssrs(p2, S); dst[v + 3] = ssrs(p3, S);
    }
  }
  set_satmode(prev_sat);
  set_rnd(prev_rnd);
  // v9: only the mode word, the mask and the residual parameters are parked (block bytes 2624..3391 -> int32 index
  // 1280..1471, as before); the activation parameters are read from the core's copy of the block.
  const v16int32 *__restrict ls = (const v16int32 *)(pb + 2624);
  v16int32 *__restrict ld = (v16int32 *)(acc + 1280);
  const v16int32 l0 = ls[0], l1 = ls[1], l2 = ls[2], l3 = ls[3], l4 = ls[4], l5 = ls[5];
  const v16int32 l6 = ls[6], l7 = ls[7], l8 = ls[8], l9 = ls[9], l10 = ls[10], l11 = ls[11];
  ld[0] = l0; ld[1] = l1; ld[2] = l2; ld[3] = l3; ld[4] = l4; ld[5] = l5;
  ld[6] = l6; ld[7] = l7; ld[8] = l8; ld[9] = l9; ld[10] = l10; ld[11] = l11;
}
