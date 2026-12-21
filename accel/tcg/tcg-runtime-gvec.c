/*
 * Generic vectorized operation runtime
 *
 * Copyright (c) 2018 Linaro
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, see <http://www.gnu.org/licenses/>.
 */

#include "qemu/osdep.h"
#include "qemu/host-utils.h"
#include "exec/helper-proto-common.h"
#include "tcg/tcg-gvec-desc.h"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__x86_64__) && defined(__SSE2__)
#include <immintrin.h>
#endif

static inline void clear_high(void *d, intptr_t oprsz, uint32_t desc)
{
    intptr_t maxsz = simd_maxsz(desc);
    intptr_t i;

    if (unlikely(maxsz > oprsz)) {
        for (i = oprsz; i < maxsz; i += sizeof(uint64_t)) {
            *(uint64_t *)(d + i) = 0;
        }
    }
}

/*
 * gvec normally passes identical or disjoint operands.  A forward loop
 * also works for partial overlaps unless a store feeds a later lane
 * within the same block.  In that case retain the original lane order.
 */
#ifdef __AVX2__
#define BLOCK_SIZE 32
#else
#define BLOCK_SIZE 16
#endif

static inline bool feeds_lane(const void *d, const void *a)
{
    return (uintptr_t)d - (uintptr_t)a - 1 < BLOCK_SIZE - 1;
}

/*
 * Use unsigned vector arithmetic for wrapping operations, including
 * negation of INT_MIN.  Fixed-size memcpy allows unaligned operands and
 * keeps the final 8-byte access within bounds.  Load all inputs before
 * writing a block, and clear high bytes only after the last input.
 * Load 8 bytes via a scalar to avoid a vector spill for a partial copy.
 */
#define LOAD(v, src) do {                                               \
    if (n == 8) {                                                       \
        typedef uint64_t Q __attribute__((vector_size(sizeof(V))));     \
        uint64_t lo;                                                    \
        memcpy(&lo, src + i, 8);                                        \
        v = (V)((Q){ lo });                                             \
    } else {                                                            \
        memcpy(&v, src + i, n);                                         \
    }                                                                   \
} while (0)
#define LOAD_A          LOAD(x, a)
#define LOAD_AB         LOAD_A; LOAD(y, b)
#define LOAD_SCALAR     LOAD_A; y += (E)b
#define LOAD_IMM        LOAD_A; y += (E)shift
#define LOAD_DUP        x += (E)b

#define BLOCK(B, W, N, LOAD, OP) do {                                   \
    typedef uint##B##_t E;                                              \
    typedef E V __attribute__((vector_size(W)));                        \
    typedef int##B##_t S __attribute__((vector_size(W), unused));       \
    const size_t n = (N);                                               \
    V x = { 0 }, y G_GNUC_UNUSED = { 0 };                               \
    V r;                                                                \
    LOAD;                                                               \
    r = (V)(OP(B, W));                                                  \
    memcpy(d + i, &r, n);                                               \
    i += n;                                                             \
} while (0)

#ifdef __AVX2__
#define WIDE_BLOCKS(B, LOAD, OP)                                        \
    while (i + 32 <= oprsz) {                                           \
        BLOCK(B, 32, 32, LOAD, OP);                                     \
    }
#else
#define WIDE_BLOCKS(B, LOAD, OP)
#endif

/* Handle D and Q registers without entering the variable-length loop. */
#define RUN(B, OVERLAP, LOAD, OP) do {                                  \
    intptr_t oprsz = simd_oprsz(desc);                                  \
    intptr_t i = 0;                                                     \
    if (unlikely(OVERLAP)) {                                            \
        do {                                                            \
            BLOCK(B, 16, B / 8, LOAD, OP);                              \
        } while (i < oprsz);                                            \
    } else if (oprsz == 8) {                                            \
        BLOCK(B, 16, 8, LOAD, OP);                                      \
        if (simd_maxsz(desc) == 16) {                                   \
            memset(d + 8, 0, 8);                                        \
            return;                                                     \
        }                                                               \
    } else if (likely(oprsz == 16)) {                                   \
        BLOCK(B, 16, 16, LOAD, OP);                                     \
    } else {                                                            \
        WIDE_BLOCKS(B, LOAD, OP)                                        \
        while (i + 16 <= oprsz) {                                       \
            BLOCK(B, 16, 16, LOAD, OP);                                 \
        }                                                               \
        if (i < oprsz) {                                                \
            BLOCK(B, 16, 8, LOAD, OP);                                  \
        }                                                               \
    }                                                                   \
    clear_high(d, oprsz, desc);                                         \
} while (0)

#define BINARY(NAME, B, OP)                                             \
void HELPER(gvec_##NAME)(void *d, void *a, void *b, uint32_t desc)      \
{                                                                       \
    RUN(B, feeds_lane(d, a) || feeds_lane(d, b), LOAD_AB, OP);          \
}

#define UNARY(NAME, B, OP)                                              \
void HELPER(gvec_##NAME)(void *d, void *a, uint32_t desc)               \
{                                                                       \
    RUN(B, feeds_lane(d, a), LOAD_A, OP);                               \
}

#define SCALAR(NAME, B, OP)                                             \
void HELPER(gvec_##NAME)(void *d, void *a, uint64_t b, uint32_t desc)   \
{                                                                       \
    RUN(B, feeds_lane(d, a), LOAD_SCALAR, OP);                          \
}

#define DUP(B)                                                          \
void HELPER(gvec_dup##B)(void *d, uint32_t desc, uint32_t b)            \
{                                                                       \
    if ((uint##B##_t)b == 0) {                                          \
        clear_high(d, 0, desc);                                         \
        return;                                                         \
    }                                                                   \
    RUN(B, false, LOAD_DUP, COPY);                                      \
}

#define COPY(B, W)     x
#define ADD(B, W)      (x + y)
#define SUB(B, W)      (x - y)
#define MUL(B, W)      (x * y)
#define NEG(B, W)      (-x)
#define SELECT(m, t, f) (((m) & (t)) | (~(m) & (f)))
#define ABSV(B, W)     SELECT((V)((S)x < 0), -x, x)

DUP(8)
DUP(16)

#define EQ(B, W)    ((V)(x == y))
#define NE(B, W)    ((V)(x != y))
#define LT(B, W)    ((V)((S)x < (S)y))
#define LE(B, W)    ((V)((S)x <= (S)y))
#define LTU(B, W)   ((V)(x < y))
#define LEU(B, W)   ((V)(x <= y))
#define SMIN(B, W)  SELECT(LT(B, W), x, y)
#define SMAX(B, W)  SELECT(LT(B, W), y, x)
#define UMIN(B, W)  SELECT(LTU(B, W), x, y)
#define UMAX(B, W)  SELECT(LTU(B, W), y, x)

/* Scalar comparisons optionally invert the predicate before negation. */
#define CMP_INV(mask)  (-((-(mask)) ^ (E)simd_data(desc)))
#define EQS(B, W)      CMP_INV(EQ(B, W))
#define LTS(B, W)      CMP_INV(LT(B, W))
#define LES(B, W)      CMP_INV(LE(B, W))
#define LTUS(B, W)     CMP_INV(LTU(B, W))
#define LEUS(B, W)     CMP_INV(LEU(B, W))

#define ARITHMETIC(B)                                                   \
    BINARY(add##B, B, ADD)                                              \
    BINARY(sub##B, B, SUB)                                              \
    BINARY(mul##B, B, MUL)                                              \
    SCALAR(adds##B, B, ADD)                                             \
    SCALAR(subs##B, B, SUB)                                             \
    SCALAR(muls##B, B, MUL)                                             \
    UNARY(neg##B, B, NEG)                                               \
    UNARY(abs##B, B, ABSV)                                              \
    BINARY(eq##B, B, EQ)                                                \
    BINARY(ne##B, B, NE)                                                \
    BINARY(lt##B, B, LT)                                                \
    BINARY(le##B, B, LE)                                                \
    BINARY(ltu##B, B, LTU)                                              \
    BINARY(leu##B, B, LEU)                                              \
    SCALAR(eqs##B, B, EQS)                                              \
    SCALAR(lts##B, B, LTS)                                              \
    SCALAR(les##B, B, LES)                                              \
    SCALAR(ltus##B, B, LTUS)                                            \
    SCALAR(leus##B, B, LEUS)                                            \
    BINARY(smin##B, B, SMIN)                                            \
    BINARY(smax##B, B, SMAX)                                            \
    BINARY(umin##B, B, UMIN)                                            \
    BINARY(umax##B, B, UMAX)

ARITHMETIC(8)
ARITHMETIC(16)
ARITHMETIC(32)

#define SATURATE(B)                                                     \
    BINARY(ssadd##B, B, SSADD)                                          \
    BINARY(sssub##B, B, SSSUB)                                          \
    BINARY(usadd##B, B, USADD)                                          \
    BINARY(ussub##B, B, USSUB)

#if defined(__aarch64__) && defined(__ARM_NEON)
#define SSADD(B, W) vqaddq_s##B((S)x, (S)y)
#define SSSUB(B, W) vqsubq_s##B((S)x, (S)y)
#define USADD(B, W) vqaddq_u##B(x, y)
#define USSUB(B, W) vqsubq_u##B(x, y)
SATURATE(8)
SATURATE(16)
#else
#if defined(__x86_64__) && defined(__SSE2__)
#define PACKED_16(op) _mm_##op((__m128i)x, (__m128i)y)
#define PACKED_32(op) _mm256_##op((__m256i)x, (__m256i)y)
#define SSADD(B, W) PACKED_##W(adds_epi##B)
#define SSSUB(B, W) PACKED_##W(subs_epi##B)
#define USADD(B, W) PACKED_##W(adds_epu##B)
#define USSUB(B, W) PACKED_##W(subs_epu##B)
SATURATE(8)
SATURATE(16)
#undef SSADD
#undef SSSUB
#undef USADD
#undef USSUB
#endif

/*
 * A signed overflow changes the sign of x when the inputs have equal
 * signs for add, opposite signs for sub.  The sign of x selects the
 * clamp endpoint.  Compute the wrapped result in unsigned lanes.
 */
#define SAT_CLAMP(B, r, ov)                                             \
    SELECT((V)((S)(ov) < 0), (V)((S)x < 0) ^ INT##B##_MAX, (r))
#define SSADD(B, W) SAT_CLAMP(B, x + y, ~(x ^ y) & (x ^ (x + y)))
#define SSSUB(B, W) SAT_CLAMP(B, x - y, (x ^ y) & (x ^ (x - y)))
#define USADD(B, W) ((x + y) | (V)(x + y < x))
#define USSUB(B, W) ((x - y) & (V)(x >= y))
#if !defined(__x86_64__) || !defined(__SSE2__)
SATURATE(8)
SATURATE(16)
#endif
#endif
SATURATE(32)

#define IMMEDIATE(NAME, B, OP)                                          \
void HELPER(gvec_##NAME)(void *d, void *a, uint32_t desc)               \
{                                                                       \
    unsigned shift = simd_data(desc) & (B - 1);                         \
    RUN(B, feeds_lane(d, a), LOAD_IMM, OP);                             \
}

#if defined(__aarch64__) && defined(__ARM_NEON)
/* SSHL and USHL use negative counts for right shifts. */
#define COUNT(B)       (y & (B - 1))
#define SHLV(B, W)     vshlq_u##B(x, (S)COUNT(B))
#define SHRV(B, W)     vshlq_u##B(x, (S)-COUNT(B))
#define SARV(B, W)     vshlq_s##B((S)x, (S)-COUNT(B))
#define ROTLV(B, W)    (SHLV(B, W) | vshlq_u##B(x, (S)(COUNT(B) - B)))
#define ROTRV(B, W)    (SHRV(B, W) | vshlq_u##B(x, (S)(B - COUNT(B))))
#define SHLI SHLV
#define SHRI SHRV
#define SARI SARV
#define ROTLI ROTLV
#else
#define SHL_N(x, n, B)   ((x) << (n))
#define SHR_N(x, n, B)   ((x) >> (n))
#define SAR_N(x, n, B)   ((V)((S)(x) >> (n)))
#define ROTL_N(x, n, B)  (((x) << (n)) | ((x) >> ((-(n)) & (B - 1))))
#define ROTR_N(x, n, B)  (((x) >> (n)) | ((x) << ((-(n)) & (B - 1))))
#define SHLI(B, W)       SHL_N(x, shift, B)
#define SHRI(B, W)       SHR_N(x, shift, B)
#define SARI(B, W)       SAR_N(x, shift, B)
#define ROTLI(B, W)      ROTL_N(x, shift, B)

#if defined(__x86_64__) && defined(__SSE2__)
/*
 * Byte and halfword lanes have no variable shift on SSE2 or AVX2.
 * Compose shifts by powers of two, selecting lanes with each count bit.
 */
#define STEP(OP, B, k) do {                                             \
    V mask = (V)((y & (k)) != 0);                                       \
    t = SELECT(mask, OP(t, k, B), t);                                   \
} while (0)
#define VARIABLE(OP, B) ({                                              \
    V t = x;                                                            \
    STEP(OP, B, 1);                                                     \
    STEP(OP, B, 2);                                                     \
    STEP(OP, B, 4);                                                     \
    if (B == 16) {                                                      \
        STEP(OP, B, 8 % B);                                             \
    }                                                                   \
    t;                                                                  \
})
#else
#define VARIABLE(OP, B) OP(x, y & (B - 1), B)
#endif
#define SHLV(B, W) VARIABLE(SHL_N, B)
#define SHRV(B, W) VARIABLE(SHR_N, B)
#define SARV(B, W) VARIABLE(SAR_N, B)
#define ROTLV(B, W) VARIABLE(ROTL_N, B)
#define ROTRV(B, W) VARIABLE(ROTR_N, B)
#endif

#define SHIFTS(B)                                                       \
    IMMEDIATE(shl##B##i, B, SHLI)                                       \
    IMMEDIATE(shr##B##i, B, SHRI)                                       \
    IMMEDIATE(sar##B##i, B, SARI)                                       \
    IMMEDIATE(rotl##B##i, B, ROTLI)

SHIFTS(8)
SHIFTS(16)
SHIFTS(32)

BINARY(shl8v, 8, SHLV)
BINARY(shr8v, 8, SHRV)
BINARY(sar8v, 8, SARV)
BINARY(shl16v, 16, SHLV)
BINARY(shr16v, 16, SHRV)
BINARY(sar16v, 16, SARV)
BINARY(rotl8v, 8, ROTLV)
BINARY(rotr8v, 8, ROTRV)

void HELPER(gvec_add64)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) + *(uint64_t *)(b + i);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_adds64)(void *d, void *a, uint64_t b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) + b;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_sub64)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) - *(uint64_t *)(b + i);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_subs64)(void *d, void *a, uint64_t b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) - b;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_mul64)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) * *(uint64_t *)(b + i);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_muls64)(void *d, void *a, uint64_t b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) * b;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_neg64)(void *d, void *a, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = -*(uint64_t *)(a + i);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_abs64)(void *d, void *a, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(int64_t)) {
        int64_t aa = *(int64_t *)(a + i);
        *(int64_t *)(d + i) = aa < 0 ? -aa : aa;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_mov)(void *d, void *a, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);

    memcpy(d, a, oprsz);
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_dup64)(void *d, uint32_t desc, uint64_t c)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    if (c == 0) {
        oprsz = 0;
    } else {
        for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
            *(uint64_t *)(d + i) = c;
        }
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_dup32)(void *d, uint32_t desc, uint32_t c)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    if (c == 0) {
        oprsz = 0;
    } else {
        for (i = 0; i < oprsz; i += sizeof(uint32_t)) {
            *(uint32_t *)(d + i) = c;
        }
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_not)(void *d, void *a, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = ~*(uint64_t *)(a + i);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_and)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) & *(uint64_t *)(b + i);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_or)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) | *(uint64_t *)(b + i);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_xor)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) ^ *(uint64_t *)(b + i);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_andc)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) &~ *(uint64_t *)(b + i);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_orc)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) |~ *(uint64_t *)(b + i);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_nand)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = ~(*(uint64_t *)(a + i) & *(uint64_t *)(b + i));
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_nor)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = ~(*(uint64_t *)(a + i) | *(uint64_t *)(b + i));
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_eqv)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = ~(*(uint64_t *)(a + i) ^ *(uint64_t *)(b + i));
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_ands)(void *d, void *a, uint64_t b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) & b;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_andcs)(void *d, void *a, uint64_t b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) & ~b;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_xors)(void *d, void *a, uint64_t b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) ^ b;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_ors)(void *d, void *a, uint64_t b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) | b;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_shl64i)(void *d, void *a, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    int shift = simd_data(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) << shift;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_shr64i)(void *d, void *a, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    int shift = simd_data(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) >> shift;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_sar64i)(void *d, void *a, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    int shift = simd_data(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(int64_t *)(d + i) = *(int64_t *)(a + i) >> shift;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_rotl64i)(void *d, void *a, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    int shift = simd_data(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        *(uint64_t *)(d + i) = rol64(*(uint64_t *)(a + i), shift);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_shl32v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint32_t)) {
        uint8_t sh = *(uint32_t *)(b + i) & 31;
        *(uint32_t *)(d + i) = *(uint32_t *)(a + i) << sh;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_shl64v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        uint8_t sh = *(uint64_t *)(b + i) & 63;
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) << sh;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_shr32v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint32_t)) {
        uint8_t sh = *(uint32_t *)(b + i) & 31;
        *(uint32_t *)(d + i) = *(uint32_t *)(a + i) >> sh;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_shr64v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        uint8_t sh = *(uint64_t *)(b + i) & 63;
        *(uint64_t *)(d + i) = *(uint64_t *)(a + i) >> sh;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_sar32v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(int32_t)) {
        uint8_t sh = *(uint32_t *)(b + i) & 31;
        *(int32_t *)(d + i) = *(int32_t *)(a + i) >> sh;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_sar64v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(int64_t)) {
        uint8_t sh = *(uint64_t *)(b + i) & 63;
        *(int64_t *)(d + i) = *(int64_t *)(a + i) >> sh;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_rotl16v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint16_t)) {
        uint8_t sh = *(uint16_t *)(b + i) & 15;
        *(uint16_t *)(d + i) = rol16(*(uint16_t *)(a + i), sh);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_rotl32v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint32_t)) {
        uint8_t sh = *(uint32_t *)(b + i) & 31;
        *(uint32_t *)(d + i) = rol32(*(uint32_t *)(a + i), sh);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_rotl64v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        uint8_t sh = *(uint64_t *)(b + i) & 63;
        *(uint64_t *)(d + i) = rol64(*(uint64_t *)(a + i), sh);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_rotr16v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint16_t)) {
        uint8_t sh = *(uint16_t *)(b + i) & 15;
        *(uint16_t *)(d + i) = ror16(*(uint16_t *)(a + i), sh);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_rotr32v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint32_t)) {
        uint8_t sh = *(uint32_t *)(b + i) & 31;
        *(uint32_t *)(d + i) = ror32(*(uint32_t *)(a + i), sh);
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_rotr64v)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        uint8_t sh = *(uint64_t *)(b + i) & 63;
        *(uint64_t *)(d + i) = ror64(*(uint64_t *)(a + i), sh);
    }
    clear_high(d, oprsz, desc);
}

#define DO_CMP1(NAME, TYPE, OP)                                         \
void HELPER(NAME)(void *d, void *a, void *b, uint32_t desc)             \
{                                                                       \
    intptr_t oprsz = simd_oprsz(desc);                                  \
    intptr_t i;                                                         \
    for (i = 0; i < oprsz; i += sizeof(TYPE)) {                         \
        *(TYPE *)(d + i) = -(*(TYPE *)(a + i) OP *(TYPE *)(b + i));     \
    }                                                                   \
    clear_high(d, oprsz, desc);                                         \
}

#define DO_CMP2(SZ)                                                     \
    DO_CMP1(gvec_eq##SZ, uint##SZ##_t, ==)                              \
    DO_CMP1(gvec_ne##SZ, uint##SZ##_t, !=)                              \
    DO_CMP1(gvec_lt##SZ, int##SZ##_t, <)                                \
    DO_CMP1(gvec_le##SZ, int##SZ##_t, <=)                               \
    DO_CMP1(gvec_ltu##SZ, uint##SZ##_t, <)                              \
    DO_CMP1(gvec_leu##SZ, uint##SZ##_t, <=)

DO_CMP2(64)

#undef DO_CMP1
#undef DO_CMP2

#define DO_CMP1(NAME, TYPE, OP)                                         \
void HELPER(NAME)(void *d, void *a, uint64_t b64, uint32_t desc)        \
{                                                                       \
    intptr_t oprsz = simd_oprsz(desc);                                  \
    TYPE inv = simd_data(desc), b = b64;                                \
    for (intptr_t i = 0; i < oprsz; i += sizeof(TYPE)) {                \
        *(TYPE *)(d + i) = -((*(TYPE *)(a + i) OP b) ^ inv);            \
    }                                                                   \
    clear_high(d, oprsz, desc);                                         \
}

#define DO_CMP2(SZ)                                                     \
    DO_CMP1(gvec_eqs##SZ, uint##SZ##_t, ==)                             \
    DO_CMP1(gvec_lts##SZ, int##SZ##_t, <)                               \
    DO_CMP1(gvec_les##SZ, int##SZ##_t, <=)                              \
    DO_CMP1(gvec_ltus##SZ, uint##SZ##_t, <)                             \
    DO_CMP1(gvec_leus##SZ, uint##SZ##_t, <=)

DO_CMP2(64)

#undef DO_CMP1
#undef DO_CMP2

void HELPER(gvec_ssadd64)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(int64_t)) {
        int64_t ai = *(int64_t *)(a + i);
        int64_t bi = *(int64_t *)(b + i);
        int64_t di;
        if (sadd64_overflow(ai, bi, &di)) {
            di = (di < 0 ? INT64_MAX : INT64_MIN);
        }
        *(int64_t *)(d + i) = di;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_sssub64)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(int64_t)) {
        int64_t ai = *(int64_t *)(a + i);
        int64_t bi = *(int64_t *)(b + i);
        int64_t di;
        if (ssub64_overflow(ai, bi, &di)) {
            di = (di < 0 ? INT64_MAX : INT64_MIN);
        }
        *(int64_t *)(d + i) = di;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_usadd64)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        uint64_t ai = *(uint64_t *)(a + i);
        uint64_t bi = *(uint64_t *)(b + i);
        uint64_t di;
        if (uadd64_overflow(ai, bi, &di)) {
            di = UINT64_MAX;
        }
        *(uint64_t *)(d + i) = di;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_ussub64)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        uint64_t ai = *(uint64_t *)(a + i);
        uint64_t bi = *(uint64_t *)(b + i);
        uint64_t di;
        if (usub64_overflow(ai, bi, &di)) {
            di = 0;
        }
        *(uint64_t *)(d + i) = di;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_smin64)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(int64_t)) {
        int64_t aa = *(int64_t *)(a + i);
        int64_t bb = *(int64_t *)(b + i);
        int64_t dd = aa < bb ? aa : bb;
        *(int64_t *)(d + i) = dd;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_smax64)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(int64_t)) {
        int64_t aa = *(int64_t *)(a + i);
        int64_t bb = *(int64_t *)(b + i);
        int64_t dd = aa > bb ? aa : bb;
        *(int64_t *)(d + i) = dd;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_umin64)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        uint64_t aa = *(uint64_t *)(a + i);
        uint64_t bb = *(uint64_t *)(b + i);
        uint64_t dd = aa < bb ? aa : bb;
        *(uint64_t *)(d + i) = dd;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_umax64)(void *d, void *a, void *b, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        uint64_t aa = *(uint64_t *)(a + i);
        uint64_t bb = *(uint64_t *)(b + i);
        uint64_t dd = aa > bb ? aa : bb;
        *(uint64_t *)(d + i) = dd;
    }
    clear_high(d, oprsz, desc);
}

void HELPER(gvec_bitsel)(void *d, void *a, void *b, void *c, uint32_t desc)
{
    intptr_t oprsz = simd_oprsz(desc);
    intptr_t i;

    for (i = 0; i < oprsz; i += sizeof(uint64_t)) {
        uint64_t aa = *(uint64_t *)(a + i);
        uint64_t bb = *(uint64_t *)(b + i);
        uint64_t cc = *(uint64_t *)(c + i);
        *(uint64_t *)(d + i) = (bb & aa) | (cc & ~aa);
    }
    clear_high(d, oprsz, desc);
}
