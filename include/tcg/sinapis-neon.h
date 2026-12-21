/* SPDX-License-Identifier: MIT */
#ifndef TCG_SINAPIS_NEON_H
#define TCG_SINAPIS_NEON_H

#include "tcg/tcg.h"

typedef void SinapisNeonBinaryFn(unsigned, TCGv_vec, TCGv_vec, TCGv_vec);

typedef enum SinapisNeonPermute {
    SINAPIS_NEON_ZIP,
    SINAPIS_NEON_UZP,
    SINAPIS_NEON_TRN,
} SinapisNeonPermute;

typedef enum SinapisNeonBinary {
    SINAPIS_NEON_ABD,
    SINAPIS_NEON_ABA,
    SINAPIS_NEON_HADD,
    SINAPIS_NEON_RHADD,
    SINAPIS_NEON_HSUB,
} SinapisNeonBinary;

typedef enum SinapisNeonUnary {
    SINAPIS_NEON_CNT,
    SINAPIS_NEON_RBIT,
    SINAPIS_NEON_CLZ,
    SINAPIS_NEON_REV16,
    SINAPIS_NEON_REV32,
    SINAPIS_NEON_REV64,
} SinapisNeonUnary;

typedef enum SinapisNeonWide {
    SINAPIS_WIDE_SCALAR,
    SINAPIS_WIDE_ADD,
    SINAPIS_WIDE_SUB,
    SINAPIS_WIDE_ADDW,
    SINAPIS_WIDE_SUBW,
    SINAPIS_WIDE_MUL,
    SINAPIS_WIDE_MLA,
    SINAPIS_WIDE_MLS,
    SINAPIS_WIDE_ABD,
    SINAPIS_WIDE_ABA,
} SinapisNeonWide;

typedef enum SinapisNeonNarrow {
    SINAPIS_NARROW_TRUNC,
    SINAPIS_NARROW_SIGNED,
    SINAPIS_NARROW_UNSIGNED,
    SINAPIS_NARROW_SIGNED_TO_UNSIGNED,
} SinapisNeonNarrow;

#if defined(__x86_64__) && !defined(__ILP32__) && !defined(CONFIG_TCG_INTERPRETER)
#define SINAPIS_X64_NEON
typedef enum SinapisNeonLevel {
    SINAPIS_NEON_OFF = 1,
    SINAPIS_NEON_INTEGER,
    SINAPIS_NEON_TABLE,
    SINAPIS_NEON_PERMUTE,
    SINAPIS_NEON_ALL,
    SINAPIS_NEON_PIXELS,
    SINAPIS_NEON_NARROW,
} SinapisNeonLevel;

/* x86_blend_vec controls 0..255 select lanes. This extra control requests
 * a rounded equal-weight blend of unsigned bytes or words. */
#define SINAPIS_BLEND_AVG 0x100

void sinapis_neon_binary(SinapisNeonBinary op, TCGArg rd, TCGArg rn, TCGArg rm,
                         unsigned esz, bool sign, bool q);
void sinapis_neon_pairwise(SinapisNeonBinaryFn *fn, TCGArg rd, TCGArg rn,
                           TCGArg rm, unsigned esz, bool q);
void sinapis_neon_reduce(SinapisNeonBinaryFn *fn, TCGArg rd, TCGArg rn,
                         unsigned esz, bool q, bool widen, bool sign);
void sinapis_neon_unary(SinapisNeonUnary op, TCGArg rd, TCGArg rn,
                        unsigned esz, bool q);
bool sinapis_neon_available(SinapisNeonLevel required);
void sinapis_neon_narrow(SinapisNeonNarrow op, TCGArg dst, TCGArg src,
                         TCGArg qc, unsigned esz, unsigned shift, bool round);
void sinapis_neon_widen(SinapisNeonWide op, TCGArg rd, TCGArg rn, TCGArg rm,
                        unsigned esz, bool sign, bool top, int idx);
void sinapis_neon_tbl(TCGArg rd, TCGArg rm, const TCGArg *regs,
                      unsigned count, bool tbx, bool q);
void sinapis_neon_ext(TCGArg rd, TCGArg rn, TCGArg rm, unsigned bytes);
void sinapis_neon_permute(SinapisNeonPermute op, TCGArg rd, TCGArg rn,
                          TCGArg rm, unsigned esz, bool high, bool q);
#endif
#endif
