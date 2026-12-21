/* SPDX-License-Identifier: MIT */
/* Included by tcg-op-vec.c. All register offsets are relative to tcg_env. */
#include "tcg/sinapis-neon.h"

#ifdef SINAPIS_X64_NEON
bool sinapis_neon_available(SinapisNeonLevel required)
{
    static __thread SinapisNeonLevel mode;
    static __thread bool pixels;

    if (!mode) {
        const char *opt = g_getenv("SINAPIS_TCG_NEON");

        /* The structure helper needs only SSE2, independently of the
         * AVX2 vector emitter. Explicit feature levels still isolate it. */
        pixels = !opt || !g_strcmp0(opt, "pixels") || !g_strcmp0(opt, "narrow");
        if (!g_strcmp0(opt, "0")) {
            mode = SINAPIS_NEON_OFF;
        } else if (!have_avx1 || !have_avx2) {
            mode = SINAPIS_NEON_INTEGER;
        } else if (!g_strcmp0(opt, "table")) {
            /* Keep TBL/TBX and EXT while isolating ZIP/UZP/TRN regressions. */
            mode = SINAPIS_NEON_TABLE;
        } else if (!g_strcmp0(opt, "pixels")) {
            mode = SINAPIS_NEON_PIXELS;
        } else if (!g_strcmp0(opt, "narrow")) {
            mode = SINAPIS_NEON_NARROW;
        } else if (!g_strcmp0(opt, "1")) {
            mode = SINAPIS_NEON_ALL;
        } else {
            mode = SINAPIS_NEON_PERMUTE;
        }
    }
    return required == SINAPIS_NEON_PIXELS ? pixels : mode >= required;
}

static void neon_abd(unsigned esz, TCGv_vec d, TCGv_vec a, TCGv_vec b,
                     bool sign)
{
    TCGv_vec lo = tcg_temp_new_vec_matching(d);

    /* Even INT_MAX - INT_MIN fits in an unsigned lane of the same size. */
    if (sign) {
        tcg_gen_smin_vec(esz, lo, a, b);
        tcg_gen_smax_vec(esz, d, a, b);
    } else {
        tcg_gen_umin_vec(esz, lo, a, b);
        tcg_gen_umax_vec(esz, d, a, b);
    }
    tcg_gen_sub_vec(esz, d, d, lo);
    tcg_temp_free_vec(lo);
}

static void neon_halve(SinapisNeonBinary op, unsigned esz, bool sign,
                       TCGv_vec d, TCGv_vec a, TCGv_vec b)
{
    if (esz == MO_8 || (esz == MO_16 && op != SINAPIS_NEON_HADD)) {
        TCGType type = tcgv_vec_temp(d)->base_type;
        unsigned bias = sign ? 1u << ((8 << esz) - 1) : 0;
        TCGv_vec mask = NULL;

        /* PAVG rounds up. Complement both inputs and the result to round
         * down for HADD.B, merging the complements with the sign bias. */
        if (op == SINAPIS_NEON_HADD) {
            bias ^= 0xff;
        }
        if (bias) {
            mask = tcg_constant_vec(type, esz, bias);
            tcg_gen_xor_vec(esz, a, a, mask);
            tcg_gen_xor_vec(esz, b, b, mask);
        }
        vec_gen_4(INDEX_op_x86_blend_vec, type, esz, tcgv_vec_arg(d),
                  tcgv_vec_arg(a), tcgv_vec_arg(b), SINAPIS_BLEND_AVG);
        if (op == SINAPIS_NEON_HSUB) {
            /* a - ceil((a + b) / 2) = floor((a - b) / 2).
             * The common sign bias cancels in the subtraction. */
            tcg_gen_sub_vec(esz, d, a, d);
        } else if (mask) {
            tcg_gen_xor_vec(esz, d, d, mask);
        }
        return;
    }

    /* Shift the XOR once. Arithmetic shift accounts for the sign bit
     * directly when the two inputs have opposite signs. */
    tcg_gen_xor_vec(esz, d, a, b);
    if (sign) {
        tcg_gen_sari_vec(esz, d, d, 1);
    } else {
        tcg_gen_shri_vec(esz, d, d, 1);
    }
    if (op == SINAPIS_NEON_HSUB) {
        /* a - b = (a ^ b) - 2 * (~a & b). */
        tcg_gen_andc_vec(esz, a, b, a);
        tcg_gen_sub_vec(esz, d, d, a);
    } else if (op == SINAPIS_NEON_RHADD) {
        tcg_gen_or_vec(esz, a, a, b);
        tcg_gen_sub_vec(esz, d, a, d);
    } else {
        tcg_gen_and_vec(esz, a, a, b);
        tcg_gen_add_vec(esz, d, a, d);
    }
}

void sinapis_neon_binary(SinapisNeonBinary op, TCGArg rd, TCGArg rn, TCGArg rm,
                         unsigned esz, bool sign, bool q)
{
    TCGType type = q ? TCG_TYPE_V128 : TCG_TYPE_V64;
    TCGv_vec d, a, b;

    tcg_debug_assert(esz <= MO_32);
    if (rn == rm) {
        /* ABA preserves the active lanes when the difference is zero. */
        if (op == SINAPIS_NEON_ABD || op == SINAPIS_NEON_HSUB) {
            tcg_gen_st_vec(tcg_constant_vec(type, esz, 0), tcg_env, rd);
        } else if (op != SINAPIS_NEON_ABA && rd != rn) {
            d = tcg_temp_new_vec(type);
            tcg_gen_ld_vec(d, tcg_env, rn);
            tcg_gen_st_vec(d, tcg_env, rd);
            tcg_temp_free_vec(d);
        }
        return;
    }

    a = tcg_temp_new_vec(type);
    b = tcg_temp_new_vec(type);
    d = tcg_temp_new_vec(type);
    tcg_gen_ld_vec(a, tcg_env, rn);
    tcg_gen_ld_vec(b, tcg_env, rm);
    if (op == SINAPIS_NEON_ABD || op == SINAPIS_NEON_ABA) {
        neon_abd(esz, d, a, b, sign);
        if (op == SINAPIS_NEON_ABA) {
            /* Reuse the original source when it is also the accumulator. */
            if (rd != rn && rd != rm) {
                tcg_gen_ld_vec(a, tcg_env, rd);
            }
            tcg_gen_add_vec(esz, d, d, rd == rm ? b : a);
        }
    } else {
        neon_halve(op, esz, sign, d, a, b);
    }
    tcg_gen_st_vec(d, tcg_env, rd);
    tcg_temp_free_vec(d);
    tcg_temp_free_vec(b);
    tcg_temp_free_vec(a);
}

void sinapis_neon_reduce(SinapisNeonBinaryFn *fn, TCGArg rd, TCGArg rn,
                         unsigned esz, bool q, bool widen, bool sign)
{
    TCGv_vec v = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec t = tcg_temp_new_vec(TCG_TYPE_V128);
    unsigned bytes = q ? 16 : 8;

    tcg_debug_assert(esz <= (q ? MO_32 : MO_16));
    tcg_gen_ld_vec(v, tcg_env, rn);
    if (widen) {
        TCGv_vec fill;

        /* Extend before adding. Build the sign in the original lanes so
         * that SADDLV.4S needs no arithmetic right shift of a qword. */
        tcg_debug_assert(esz >= MO_16 && fn == tcg_gen_add_vec);
        if (sign) {
            fill = tcg_temp_new_vec(TCG_TYPE_V128);
            tcg_gen_sari_vec(esz, fill, v, (8 << esz) - 1);
        } else {
            fill = tcg_constant_vec(TCG_TYPE_V128, esz, 0);
        }
        if (q) {
            vec_gen_op3(INDEX_op_x86_punpckh_vec, esz, t, v, fill);
        }
        vec_gen_op3(INDEX_op_x86_punpckl_vec, esz, v, v, fill);
        if (sign) {
            tcg_temp_free_vec(fill);
        }
        esz++;
        if (q) {
            tcg_gen_add_vec(esz, v, v, t);
        }
        bytes = 16;
    }

    /* Only the low half of the active bytes contributes to the next step. */
    while (bytes > (1u << esz)) {
        bytes >>= 1;
        vec_gen_3(INDEX_op_x86_psrldq_vec, TCG_TYPE_V128, MO_8,
                  tcgv_vec_arg(t), tcgv_vec_arg(v), bytes);
        fn(esz, v, v, t);
    }

    /* Even signed reductions zero-extend lane 0 into Dd. */
    if (esz < MO_64) {
        TCGv_vec mask = tcg_constant_vec(TCG_TYPE_V128, MO_64,
                                         MAKE_64BIT_MASK(0, 8 << esz));
        tcg_gen_and_vec(MO_64, v, v, mask);
    }
    tcg_gen_stl_vec(v, tcg_env, rd, TCG_TYPE_V64);
    tcg_temp_free_vec(t);
    tcg_temp_free_vec(v);
}

static void neon_reverse_lanes(TCGv_vec v, unsigned block, unsigned esz)
{
    /* Within a block, invert just the lane number in each byte index. */
#define REV_MASK(x) { 0 ^ (x), 1 ^ (x), 2 ^ (x), 3 ^ (x), \
                      4 ^ (x), 5 ^ (x), 6 ^ (x), 7 ^ (x), \
                      8 ^ (x), 9 ^ (x), 10 ^ (x), 11 ^ (x), \
                      12 ^ (x), 13 ^ (x), 14 ^ (x), 15 ^ (x) }
    static const uint8_t masks[8][16] QEMU_ALIGNED(16) = {
        [1] = REV_MASK(1), [2] = REV_MASK(2), [3] = REV_MASK(3),
        [4] = REV_MASK(4), [6] = REV_MASK(6), [7] = REV_MASK(7),
    };
#undef REV_MASK
    TCGv_vec control = tcg_temp_new_vec(TCG_TYPE_V128);
    unsigned index = (1u << block) - (1u << esz);

    tcg_debug_assert(esz < block && block <= MO_64);
    tcg_gen_ld_vec(control, tcg_constant_ptr(masks[index]), 0);
    vec_gen_op3(INDEX_op_x86_pshufb_vec, MO_8, v, v, control);
    tcg_temp_free_vec(control);
}

static void neon_nibbles(TCGv_vec v, SinapisNeonUnary op)
{
    static const uint8_t pop[16] QEMU_ALIGNED(16) = {
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    };
    static const uint8_t rev[16] QEMU_ALIGNED(16) = {
        0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15,
    };
    static const uint8_t clz_lo[16] QEMU_ALIGNED(16) = {
        8, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4,
    };
    static const uint8_t clz_hi[16] QEMU_ALIGNED(16) = {
        8, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
    };
    const uint8_t *table = op == SINAPIS_NEON_CNT ? pop :
                           op == SINAPIS_NEON_RBIT ? rev : clz_lo;
    TCGv_vec mask = tcg_constant_vec(TCG_TYPE_V128, MO_8, 15);
    TCGv_vec lookup = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec hi = tcg_temp_new_vec(TCG_TYPE_V128);

    /* Mask after the word shift to remove bits from the adjacent byte. */
    tcg_gen_shri_vec(MO_16, hi, v, 4);
    tcg_gen_and_vec(MO_8, hi, hi, mask);
    tcg_gen_and_vec(MO_8, v, v, mask);
    tcg_gen_ld_vec(lookup, tcg_constant_ptr(table), 0);
    vec_gen_op3(INDEX_op_x86_pshufb_vec, MO_8, v, lookup, v);
    if (op == SINAPIS_NEON_CLZ) {
        tcg_gen_ld_vec(lookup, tcg_constant_ptr(clz_hi), 0);
    }
    vec_gen_op3(INDEX_op_x86_pshufb_vec, MO_8, hi, lookup, hi);
    if (op == SINAPIS_NEON_CLZ) {
        /* A zero high nibble defers to the low one, including CLZ(0)=8. */
        tcg_gen_umin_vec(MO_8, v, v, hi);
    } else if (op == SINAPIS_NEON_CNT) {
        tcg_gen_add_vec(MO_8, v, v, hi);
    } else {
        /* Each table result is <= 15, so no bit crosses a byte boundary. */
        tcg_gen_shli_vec(MO_16, v, v, 4);
        tcg_gen_or_vec(MO_8, v, v, hi);
    }
    tcg_temp_free_vec(hi);
    tcg_temp_free_vec(lookup);
}

void sinapis_neon_unary(SinapisNeonUnary op, TCGArg rd, TCGArg rn,
                        unsigned esz, bool q)
{
    TCGv_vec v = tcg_temp_new_vec(TCG_TYPE_V128);

    tcg_gen_ld_vec(v, tcg_env, rn);
    if (op == SINAPIS_NEON_REV16 || op == SINAPIS_NEON_REV32 ||
        op == SINAPIS_NEON_REV64) {
        unsigned block = op == SINAPIS_NEON_REV16 ? MO_16 :
                         op == SINAPIS_NEON_REV32 ? MO_32 : MO_64;

        neon_reverse_lanes(v, block, esz);
    } else if (op == SINAPIS_NEON_RBIT && (cpuinfo & CPUINFO_GFNI)) {
        /* GFNI computes output bit i from matrix byte 7-i. */
        TCGv_vec matrix = tcg_constant_vec(TCG_TYPE_V128, MO_64,
                                           0x8040201008040201ull);
        vec_gen_4(INDEX_op_x86_vgf2p8affineqb_vec, TCG_TYPE_V128, MO_8,
                  tcgv_vec_arg(v), tcgv_vec_arg(v), tcgv_vec_arg(matrix), 0);
    } else {
        tcg_debug_assert(esz == MO_8);
        neon_nibbles(v, op);
    }
    tcg_gen_stl_vec(v, tcg_env, rd, q ? TCG_TYPE_V128 : TCG_TYPE_V64);
    tcg_temp_free_vec(v);
}

void sinapis_neon_narrow(SinapisNeonNarrow op, TCGArg dst, TCGArg src,
                         TCGArg qc, unsigned esz, unsigned shift, bool round)
{
    unsigned wide = esz + 1;
    unsigned bits = 8 << esz;
    int mask = (1 << bits) - 1;
    TCGv_vec v = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec tmp = tcg_temp_new_vec(TCG_TYPE_V128);

    tcg_debug_assert(esz <= MO_16 && shift <= bits && (!round || shift));
    tcg_gen_ld_vec(v, tcg_env, src);
    if (round) {
        /* 先提取进位再相加，避免最大正数加舍入偏置时在宽元素内溢出。 */
        tcg_gen_shri_vec(wide, tmp, v, shift - 1);
        tcg_gen_and_vec(wide, tmp, tmp, tcg_constant_vec(TCG_TYPE_V128, wide, 1));
    }
    if (op == SINAPIS_NARROW_SIGNED || op == SINAPIS_NARROW_SIGNED_TO_UNSIGNED) {
        tcg_gen_sari_vec(wide, v, v, shift);
    } else {
        tcg_gen_shri_vec(wide, v, v, shift);
    }
    if (round) {
        tcg_gen_add_vec(wide, v, v, tmp);
    }

    if (op == SINAPIS_NARROW_TRUNC) {
        /* PACKUS 将输入视为有符号数，截断前先去掉高位。 */
        tcg_gen_and_vec(wide, v, v, tcg_constant_vec(TCG_TYPE_V128, wide, mask));
    } else {
        TCGv_vec old_qc = tcg_temp_new_vec(TCG_TYPE_V128);
        if (op == SINAPIS_NARROW_UNSIGNED) {
            tcg_gen_umin_vec(wide, tmp, v, tcg_constant_vec(TCG_TYPE_V128, wide, mask));
        } else {
            int hi = op == SINAPIS_NARROW_SIGNED ? mask >> 1 : mask;
            int lo = op == SINAPIS_NARROW_SIGNED ? -hi - 1 : 0;
            tcg_gen_smax_vec(wide, tmp, v, tcg_constant_vec(TCG_TYPE_V128, wide, lo));
            tcg_gen_smin_vec(wide, tmp, tmp, tcg_constant_vec(TCG_TYPE_V128, wide, hi));
        }
        /* FPSR.QC 取整个 qc 数组的非零性；保留此前指令置位的饱和状态。 */
        tcg_gen_ld_vec(old_qc, tcg_env, qc);
        tcg_gen_xor_vec(wide, v, v, tmp);
        tcg_gen_or_vec(wide, old_qc, old_qc, v);
        tcg_gen_st_vec(old_qc, tcg_env, qc);
        tcg_temp_free_vec(old_qc);
        tcg_gen_mov_vec(v, tmp);
    }
    vec_gen_op3(op == SINAPIS_NARROW_SIGNED ? INDEX_op_x86_packss_vec
                                            : INDEX_op_x86_packus_vec,
                esz, v, v, v);
    tcg_gen_stl_vec(v, tcg_env, dst, TCG_TYPE_V64);
    tcg_temp_free_vec(tmp);
    tcg_temp_free_vec(v);
}

void sinapis_neon_tbl(TCGArg rd, TCGArg rm, const TCGArg *regs,
                      unsigned count, bool tbx, bool q)
{
    TCGv_vec index = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec out = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec control = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec row = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec bias = tcg_constant_vec(TCG_TYPE_V128, MO_8, 0x70);

    tcg_debug_assert(count >= 1 && count <= 4);
    tcg_gen_ld_vec(index, tcg_env, rm);
    for (unsigned i = 0; i < count; i++) {
        TCGv_vec local = index;

        /* Wrapped subtraction rejects indices below this row. Unsigned
         * saturation sets the PSHUFB zero bit for every local index >= 16
         * and keeps the low nibble intact for the sixteen valid bytes. */
        if (i) {
            tcg_gen_sub_vec(MO_8, control, index,
                            tcg_constant_vec(TCG_TYPE_V128, MO_8, 16 * i));
            local = control;
        }
        tcg_gen_usadd_vec(MO_8, control, local, bias);
        tcg_gen_ld_vec(row, tcg_env, regs[i]);
        vec_gen_op3(INDEX_op_x86_pshufb_vec, MO_8, i ? row : out, row, control);
        if (i) {
            tcg_gen_or_vec(MO_8, out, out, row);
        }
    }
    if (tbx) {
        /* Only out-of-range indices retain the old destination byte. */
        tcg_gen_cmp_vec(TCG_COND_GEU, MO_8, control, index,
                        tcg_constant_vec(TCG_TYPE_V128, MO_8, 16 * count));
        tcg_gen_ld_vec(row, tcg_env, rd);
        tcg_gen_and_vec(MO_8, row, row, control);
        tcg_gen_or_vec(MO_8, out, out, row);
    }
    tcg_gen_stl_vec(out, tcg_env, rd, q ? TCG_TYPE_V128 : TCG_TYPE_V64);
    tcg_temp_free_vec(row);
    tcg_temp_free_vec(control);
    tcg_temp_free_vec(out);
    tcg_temp_free_vec(index);
}

void sinapis_neon_ext(TCGArg rd, TCGArg rn, TCGArg rm, unsigned bytes)
{
    TCGv_vec lo = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec hi = tcg_temp_new_vec(TCG_TYPE_V128);

    tcg_debug_assert(bytes < 16);
    tcg_gen_ld_vec(lo, tcg_env, rn);
    if (bytes) {
        tcg_gen_ld_vec(hi, tcg_env, rm);
        vec_gen_4(INDEX_op_x86_palignr_vec, TCG_TYPE_V128, MO_8,
                  tcgv_vec_arg(lo), tcgv_vec_arg(hi), tcgv_vec_arg(lo), bytes);
    }
    tcg_gen_st_vec(lo, tcg_env, rd);
    tcg_temp_free_vec(hi);
    tcg_temp_free_vec(lo);
}

/* All three permutations coincide when each source has only two lanes. */
static void neon_zip(TCGv_vec a, TCGv_vec b, unsigned esz, bool high, bool q)
{
    TCGOpcode opc = high && q ? INDEX_op_x86_punpckh_vec
                             : INDEX_op_x86_punpckl_vec;

    vec_gen_op3(opc, esz, a, a, b);
    if (high && !q) {
        /* ZIP2.8B takes bytes 4..7 from each source, not bytes 8..15. */
        vec_gen_3(INDEX_op_x86_psrldq_vec, TCG_TYPE_V128, MO_8,
                  tcgv_vec_arg(a), tcgv_vec_arg(a), 8);
    }
}

static void neon_uzp_s(TCGv_vec d, TCGv_vec a, TCGv_vec b, bool odd)
{
    vec_gen_4(INDEX_op_x86_shufps_vec, TCG_TYPE_V128, MO_32,
              tcgv_vec_arg(d), tcgv_vec_arg(a), tcgv_vec_arg(b),
              odd ? 0xdd : 0x88);
}

void sinapis_neon_pairwise(SinapisNeonBinaryFn *fn, TCGArg rd, TCGArg rn,
                           TCGArg rm, unsigned esz, bool q)
{
    /* One shuffle per source places even lanes below odd lanes. */
    static const uint8_t masks[2][16] QEMU_ALIGNED(16) = {
        { 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 },
        { 0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15 },
    };
    TCGv_vec a = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec b = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec odd = tcg_temp_new_vec(TCG_TYPE_V128);

    tcg_debug_assert(esz <= MO_32 || (q && esz == MO_64 &&
                                      fn == tcg_gen_add_vec));
    tcg_gen_ld_vec(a, tcg_env, rn);
    tcg_gen_ld_vec(b, tcg_env, rm);
    if (!q) {
        /* Join only the low halves. For 2S the unpack also splits parity. */
        vec_gen_op3(INDEX_op_x86_punpckl_vec, esz == MO_32 ? MO_32 : MO_64,
                    a, a, b);
    }
    if (esz < MO_32) {
        tcg_gen_ld_vec(odd, tcg_constant_ptr(masks[esz]), 0);
        vec_gen_op3(INDEX_op_x86_pshufb_vec, MO_8, a, a, odd);
        if (q) {
            vec_gen_op3(INDEX_op_x86_pshufb_vec, MO_8, b, b, odd);
        }
    }
    if (!q) {
        vec_gen_3(INDEX_op_x86_psrldq_vec, TCG_TYPE_V128, MO_8,
                  tcgv_vec_arg(odd), tcgv_vec_arg(a), 8);
    } else if (esz == MO_32) {
        neon_uzp_s(odd, a, b, true);
        neon_uzp_s(a, a, b, false);
    } else {
        vec_gen_op3(INDEX_op_x86_punpckh_vec, MO_64, odd, a, b);
        vec_gen_op3(INDEX_op_x86_punpckl_vec, MO_64, a, a, b);
    }
    fn(esz, a, a, odd);
    tcg_gen_stl_vec(a, tcg_env, rd, q ? TCG_TYPE_V128 : TCG_TYPE_V64);
    tcg_temp_free_vec(odd);
    tcg_temp_free_vec(b);
    tcg_temp_free_vec(a);
}

static void neon_uzp(TCGv_vec a, TCGv_vec b, unsigned esz, bool odd, bool q)
{
    if (esz == MO_32) {
        neon_uzp_s(a, a, b, odd);
        return;
    }

    /* Isolate the selected half of every pair before PACKUS. The source
     * lies in [0, 255] or [0, 65535], so saturation cannot change it. */
    if (!q) {
        vec_gen_op3(INDEX_op_x86_punpckl_vec, MO_64, a, a, b);
    }
    if (odd) {
        tcg_gen_shri_vec(esz + 1, a, a, 8 << esz);
        if (q) {
            tcg_gen_shri_vec(esz + 1, b, b, 8 << esz);
        }
    } else {
        TCGv_vec mask = tcg_constant_vec(TCG_TYPE_V128, esz + 1,
                                         esz == MO_8 ? 0xff : 0xffff);
        tcg_gen_and_vec(esz + 1, a, a, mask);
        if (q) {
            tcg_gen_and_vec(esz + 1, b, b, mask);
        }
    }
    vec_gen_op3(INDEX_op_x86_packus_vec, esz, a, a, q ? b : a);
}

static void neon_trn(TCGv_vec a, TCGv_vec b, unsigned esz, bool odd)
{
    /* Put the two selected elements in opposite halves of each pair. */
    if (odd) {
        tcg_gen_shri_vec(esz + 1, a, a, 8 << esz);
    } else {
        tcg_gen_shli_vec(esz + 1, b, b, 8 << esz);
    }
    if (esz == MO_8) {
        TCGv_vec keep = odd ? b : a;
        tcg_gen_and_vec(MO_16, keep, keep,
                        tcg_constant_vec(TCG_TYPE_V128, MO_16,
                                         odd ? 0xff00 : 0x00ff));
        tcg_gen_or_vec(MO_8, a, a, b);
    } else {
        vec_gen_4(INDEX_op_x86_blend_vec, TCG_TYPE_V128, esz,
                  tcgv_vec_arg(a), tcgv_vec_arg(a), tcgv_vec_arg(b),
                  esz == MO_16 ? 0xaa : 0x0a);
    }
}

void sinapis_neon_permute(SinapisNeonPermute op, TCGArg rd, TCGArg rn,
                          TCGArg rm, unsigned esz, bool high, bool q)
{
    TCGv_vec a = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec b = tcg_temp_new_vec(TCG_TYPE_V128);

    tcg_debug_assert(esz <= (q ? MO_64 : MO_32));
    tcg_gen_ld_vec(a, tcg_env, rn);
    tcg_gen_ld_vec(b, tcg_env, rm);
    if (op == SINAPIS_NEON_ZIP || esz == (q ? MO_64 : MO_32)) {
        neon_zip(a, b, esz, high, q);
    } else if (op == SINAPIS_NEON_UZP) {
        neon_uzp(a, b, esz, high, q);
    } else {
        neon_trn(a, b, esz, high);
    }
    tcg_gen_stl_vec(a, tcg_env, rd, q ? TCG_TYPE_V128 : TCG_TYPE_V64);
    tcg_temp_free_vec(b);
    tcg_temp_free_vec(a);
}

/* Interleaving with zero widens unsigned lanes. Duplicating a signed
 * lane into both halves then shifting arithmetically propagates its sign. */
static void neon_widen_half(TCGv_vec v, unsigned esz, bool sign, bool top)
{
    TCGv_vec fill = sign ? v : tcg_constant_vec(TCG_TYPE_V128, esz, 0);

    vec_gen_op3(top ? INDEX_op_x86_punpckh_vec : INDEX_op_x86_punpckl_vec,
                esz, v, v, fill);
    if (sign) {
        tcg_gen_sari_vec(esz + 1, v, v, 8 << esz);
    }
}

void sinapis_neon_widen(SinapisNeonWide op, TCGArg rd, TCGArg rn, TCGArg rm,
                        unsigned esz, bool sign, bool top, int idx)
{
    unsigned wide = esz + 1;
    TCGv_vec a = tcg_temp_new_vec(TCG_TYPE_V128);
    TCGv_vec b = tcg_temp_new_vec(TCG_TYPE_V128);

    tcg_debug_assert(esz <= MO_16);
    /* All inputs, including a broadcast lane in Rd, precede the only store. */
    tcg_gen_ld_vec(a, tcg_env, rn);
    if (op != SINAPIS_WIDE_ADDW && op != SINAPIS_WIDE_SUBW) {
        neon_widen_half(a, esz, sign, top);
    }
    if (idx >= 0) {
        tcg_debug_assert(esz == MO_16 && idx < 8);
        tcg_gen_dup_mem_vec(esz, b, tcg_env, rm + (idx << esz));
    } else {
        tcg_gen_ld_vec(b, tcg_env, rm);
    }
    neon_widen_half(b, esz, sign, top);

    switch (op) {
    case SINAPIS_WIDE_ADD:
    case SINAPIS_WIDE_ADDW:
        tcg_gen_add_vec(wide, a, a, b);
        break;
    case SINAPIS_WIDE_SUB:
    case SINAPIS_WIDE_SUBW:
        tcg_gen_sub_vec(wide, a, a, b);
        break;
    case SINAPIS_WIDE_ABD:
    case SINAPIS_WIDE_ABA:
        /* A difference of two narrow inputs fits in a signed wide lane. */
        tcg_gen_sub_vec(wide, a, a, b);
        tcg_gen_abs_vec(wide, a, a);
        break;
    case SINAPIS_WIDE_MUL:
    case SINAPIS_WIDE_MLA:
    case SINAPIS_WIDE_MLS:
        tcg_gen_mul_vec(wide, a, a, b);
        break;
    default:
        g_assert_not_reached();
    }
    if (op == SINAPIS_WIDE_MLA || op == SINAPIS_WIDE_ABA) {
        tcg_gen_ld_vec(b, tcg_env, rd);
        tcg_gen_add_vec(wide, a, b, a);
    } else if (op == SINAPIS_WIDE_MLS) {
        tcg_gen_ld_vec(b, tcg_env, rd);
        tcg_gen_sub_vec(wide, a, b, a);
    }
    tcg_gen_st_vec(a, tcg_env, rd);
    tcg_temp_free_vec(b);
    tcg_temp_free_vec(a);
}
#endif
