/*
 * ARM NEON vector operations.
 *
 * Copyright (c) 2007, 2008 CodeSourcery.
 * Written by Paul Brook
 *
 * This code is licensed under the GNU GPL v2.
 */

#include "qemu/osdep.h"
#include "cpu.h"
#include "tcg/tcg-gvec-desc.h"
#include "fpu/softfloat.h"
#include "vec_internal.h"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define HAVE_A64_NEON
#elif defined(__x86_64__) && defined(__SSE2__)
#include "host/cpuinfo.h"
#include <immintrin.h>
#define HAVE_X86_SSE2
#endif

#define HELPER_H "tcg/helper.h"
#include "exec/helper-proto.h.inc"

#define SIGNBIT (uint32_t)0x80000000
#define SIGNBIT64 ((uint64_t)1 << 63)

#define SET_QC() env->vfp.qc[0] = 1

#define NEON_TYPE1(name, type) \
typedef struct \
{ \
    type v1; \
} neon_##name;
#if HOST_BIG_ENDIAN
#define NEON_TYPE2(name, type) \
typedef struct \
{ \
    type v2; \
    type v1; \
} neon_##name;
#define NEON_TYPE4(name, type) \
typedef struct \
{ \
    type v4; \
    type v3; \
    type v2; \
    type v1; \
} neon_##name;
#else
#define NEON_TYPE2(name, type) \
typedef struct \
{ \
    type v1; \
    type v2; \
} neon_##name;
#define NEON_TYPE4(name, type) \
typedef struct \
{ \
    type v1; \
    type v2; \
    type v3; \
    type v4; \
} neon_##name;
#endif

NEON_TYPE4(s8, int8_t)
NEON_TYPE4(u8, uint8_t)
NEON_TYPE2(s16, int16_t)
NEON_TYPE2(u16, uint16_t)
NEON_TYPE1(s32, int32_t)
NEON_TYPE1(u32, uint32_t)
#undef NEON_TYPE4
#undef NEON_TYPE2
#undef NEON_TYPE1

/* Copy from a uint32_t to a vector structure type.  */
#define NEON_UNPACK(vtype, dest, val) do { \
    union { \
        vtype v; \
        uint32_t i; \
    } conv_u; \
    conv_u.i = (val); \
    dest = conv_u.v; \
    } while(0)

/* Copy from a vector structure type to a uint32_t.  */
#define NEON_PACK(vtype, dest, val) do { \
    union { \
        vtype v; \
        uint32_t i; \
    } conv_u; \
    conv_u.v = (val); \
    dest = conv_u.i; \
    } while(0)

#define NEON_DO1 \
    NEON_FN(vdest.v1, vsrc1.v1, vsrc2.v1);
#define NEON_DO2 \
    NEON_FN(vdest.v1, vsrc1.v1, vsrc2.v1); \
    NEON_FN(vdest.v2, vsrc1.v2, vsrc2.v2);
#define NEON_DO4 \
    NEON_FN(vdest.v1, vsrc1.v1, vsrc2.v1); \
    NEON_FN(vdest.v2, vsrc1.v2, vsrc2.v2); \
    NEON_FN(vdest.v3, vsrc1.v3, vsrc2.v3); \
    NEON_FN(vdest.v4, vsrc1.v4, vsrc2.v4);

#define NEON_VOP_BODY(vtype, n) \
{ \
    uint32_t res; \
    vtype vsrc1; \
    vtype vsrc2; \
    vtype vdest; \
    NEON_UNPACK(vtype, vsrc1, arg1); \
    NEON_UNPACK(vtype, vsrc2, arg2); \
    NEON_DO##n; \
    NEON_PACK(vtype, res, vdest); \
    return res; \
}

#define NEON_VOP(name, vtype, n) \
uint32_t HELPER(glue(neon_,name))(uint32_t arg1, uint32_t arg2) \
NEON_VOP_BODY(vtype, n)

#define NEON_VOP_ENV(name, vtype, n) \
uint32_t HELPER(glue(neon_,name))(CPUARMState *env, uint32_t arg1, uint32_t arg2) \
NEON_VOP_BODY(vtype, n)

#define NEON_GVEC_VOP2(name, vtype) \
void HELPER(name)(void *vd, void *vn, void *vm, uint32_t desc) \
{                                                               \
    intptr_t i, opr_sz = simd_oprsz(desc);                      \
    vtype *d = vd, *n = vn, *m = vm;                            \
    for (i = 0; i < opr_sz / sizeof(vtype); i++) {              \
        NEON_FN(d[i], n[i], m[i]);                              \
    }                                                           \
    clear_tail(d, opr_sz, simd_maxsz(desc));                    \
}

#define NEON_GVEC_VOP2_ENV(name, vtype) \
void HELPER(name)(void *vd, void *vn, void *vm, CPUARMState *env, uint32_t desc) \
{                                                               \
    intptr_t i, opr_sz = simd_oprsz(desc);                      \
    vtype *d = vd, *n = vn, *m = vm;                            \
    for (i = 0; i < opr_sz / sizeof(vtype); i++) {              \
        NEON_FN(d[i], n[i], m[i]);                              \
    }                                                           \
    clear_tail(d, opr_sz, simd_maxsz(desc));                    \
}

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
#ifdef HAVE_X86_SSE2
typedef __m128i NeonBlock;

static inline NeonBlock qshli_overflow(NeonBlock x, int bits)
{
    __m128i z = _mm_setzero_si128();

    switch (bits) {
    case 8:
        return ~_mm_cmpeq_epi8(x, z);
    case 16:
        return ~_mm_cmpeq_epi16(x, z);
    case 32:
        return ~_mm_cmpeq_epi32(x, z);
    default:
        x = _mm_cmpeq_epi32(x, z);
        return ~(x & _mm_shuffle_epi32(x, _MM_SHUFFLE(2, 3, 0, 1)));
    }
}

#define QSHLI_SAT(X, B) ((Vec)qshli_overflow((NeonBlock)(X), B))
#else
typedef uint8x16_t NeonBlock;
#define QSHLI_SAT(X, B) ((Vec)((X) != 0))
#endif

/*
 * For signed saturation count the redundant sign bits by testing the
 * discarded bits after complementing negative inputs. A saturated shift
 * can equal the wrapped result (e.g. -3 << 7 in a byte), so comparing
 * the two outputs would miss QC. Signed-to-unsigned clamps negatives to 0.
 */
#define NEON_GVEC_VOP2i_ENV(name, vtype, B, DST_SIGNED)                    \
void HELPER(name)(void *vd, void *vn, CPUARMState *env, uint32_t desc)     \
{                                                                          \
    typedef uint##B##_t Vec __attribute__((vector_size(16)));              \
    intptr_t size = simd_oprsz(desc);                                      \
    int imm = simd_data(desc);                                             \
    NeonBlock qc = { 0 };                                                  \
    uint##B##_t limit = DST_SIGNED ? INT##B##_MAX : UINT##B##_MAX;         \
    uint##B##_t mask = imm == B ? UINT##B##_MAX : ~(limit >> imm);         \
    for (intptr_t i = 0; i < size; i += 16) {                              \
        Vec x = { 0 }, neg = { 0 }, r, sat;                                \
        if (size == 8) {                                                   \
            memcpy(&x, vn + i, 8);                                         \
        } else {                                                           \
            memcpy(&x, vn + i, 16);                                        \
        }                                                                  \
        if (TYPE_SIGNED(vtype)) {                                          \
            neg = -(x >> (B - 1));                                         \
        }                                                                  \
        sat = QSHLI_SAT((imm == B ? x : x ^ neg) & mask, B);               \
        if (!DST_SIGNED) {                                                 \
            sat |= neg;                                                    \
        }                                                                  \
        qc |= (NeonBlock)sat;                                              \
        r = ((x << (imm & (B - 1))) & ~sat) | ((neg ^ limit) & sat);       \
        if (size == 8) {                                                   \
            memcpy(vd + i, &r, 8);                                         \
        } else {                                                           \
            memcpy(vd + i, &r, 16);                                        \
        }                                                                  \
    }                                                                      \
    if (QSHLI_ANY(qc)) {                                                   \
        SET_QC();                                                          \
    }                                                                      \
    clear_tail(vd, size, simd_maxsz(desc));                                \
}
#ifdef HAVE_X86_SSE2
#define QSHLI_ANY(Q) _mm_movemask_epi8(Q)
#else
#define QSHLI_ANY(Q) vmaxvq_u8(Q)
#endif
#else
#define NEON_GVEC_VOP2i_ENV(name, vtype, B, DST_SIGNED) \
void HELPER(name)(void *vd, void *vn, CPUARMState *env, uint32_t desc) \
{                                                               \
    intptr_t i, opr_sz = simd_oprsz(desc);                      \
    int imm = simd_data(desc);                                  \
    vtype *d = vd, *n = vn;                                     \
    for (i = 0; i < opr_sz / sizeof(vtype); i++) {              \
        NEON_FN(d[i], n[i], imm);                               \
    }                                                           \
    clear_tail(d, opr_sz, simd_maxsz(desc));                    \
}
#endif

/* Pairwise operations.  */
/* For 32-bit elements each segment only contains a single element, so
   the elementwise and pairwise operations are the same.  */
#define NEON_PDO2 \
    NEON_FN(vdest.v1, vsrc1.v1, vsrc1.v2); \
    NEON_FN(vdest.v2, vsrc2.v1, vsrc2.v2);
#define NEON_PDO4 \
    NEON_FN(vdest.v1, vsrc1.v1, vsrc1.v2); \
    NEON_FN(vdest.v2, vsrc1.v3, vsrc1.v4); \
    NEON_FN(vdest.v3, vsrc2.v1, vsrc2.v2); \
    NEON_FN(vdest.v4, vsrc2.v3, vsrc2.v4); \

#define NEON_POP(name, vtype, n) \
uint32_t HELPER(glue(neon_,name))(uint32_t arg1, uint32_t arg2) \
{ \
    uint32_t res; \
    vtype vsrc1; \
    vtype vsrc2; \
    vtype vdest; \
    NEON_UNPACK(vtype, vsrc1, arg1); \
    NEON_UNPACK(vtype, vsrc2, arg2); \
    NEON_PDO##n; \
    NEON_PACK(vtype, res, vdest); \
    return res; \
}

/* Unary operators.  */
#define NEON_VOP1(name, vtype, n) \
uint32_t HELPER(glue(neon_,name))(uint32_t arg) \
{ \
    vtype vsrc1; \
    vtype vdest; \
    NEON_UNPACK(vtype, vsrc1, arg); \
    NEON_DO##n; \
    NEON_PACK(vtype, arg, vdest); \
    return arg; \
}

#define NEON_FN(dest, src1, src2) dest = (src1 < src2) ? src1 : src2
NEON_POP(pmin_s8, neon_s8, 4)
NEON_POP(pmin_u8, neon_u8, 4)
NEON_POP(pmin_s16, neon_s16, 2)
NEON_POP(pmin_u16, neon_u16, 2)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) dest = (src1 > src2) ? src1 : src2
NEON_POP(pmax_s8, neon_s8, 4)
NEON_POP(pmax_u8, neon_u8, 4)
NEON_POP(pmax_s16, neon_s16, 2)
NEON_POP(pmax_u16, neon_u16, 2)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 16, false, NULL))
NEON_VOP(shl_u16, neon_u16, 2)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 16, false, NULL))
NEON_VOP(shl_s16, neon_s16, 2)
#undef NEON_FN

#ifdef HAVE_X86_SSE2
/*
 * SSE2 has per-vector shifts but no variable shift per lane. Multiply by
 * 2^(s mod 16). The low word is the left shift, the high word is the
 * right shift. Build exact negative powers of two in binary32 so even
 * -32768 fits PACKSSDW. The conversions are exact in every rounding mode.
 */
static inline __m128i shift_factor(__m128i s)
{
    __m128i z = _mm_setzero_si128();
    __m128i e = _mm_and_si128(s, _mm_set1_epi16(15));
    __m128i lo, hi;

    e = _mm_slli_epi16(_mm_add_epi16(e, _mm_set1_epi16(256 + 127)), 7);
    lo = _mm_cvttps_epi32(_mm_castsi128_ps(_mm_unpacklo_epi16(z, e)));
    hi = _mm_cvttps_epi32(_mm_castsi128_ps(_mm_unpackhi_epi16(z, e)));
    return _mm_sub_epi16(z, _mm_packs_epi32(lo, hi));
}

static inline __m128i QEMU_ALWAYS_INLINE
shift_words(__m128i x, __m128i s, int bits, bool sign, bool round,
            bool saturate, __m128i *qc)
{
    __m128i z = _mm_setzero_si128();
    __m128i right = _mm_cmpgt_epi16(z, s);
    __m128i f, lo, hi, carry;

    if (sign) {
        s = _mm_max_epi16(s, _mm_set1_epi16(-16));
    }
    if (saturate && bits == 8) {
        s = _mm_min_epi16(s, _mm_set1_epi16(8));
    }
    f = shift_factor(s);
    if (!sign) {
        f = _mm_and_si128(f, _mm_cmpgt_epi16(s, _mm_set1_epi16(-17)));
    }
    lo = _mm_mullo_epi16(x, f);
    hi = _mm_mulhi_epu16(x, f);
    if (sign) {
        hi = _mm_sub_epi16(hi, _mm_and_si128(_mm_srai_epi16(x, 15), f));
    }
    carry = _mm_srli_epi16(lo, 15);
    if (saturate) {
        __m128i fits, limit, sat;

        if (bits == 8) {
            __m128i ext = sign ? _mm_srai_epi16(_mm_slli_epi16(lo, 8), 8)
                               : _mm_and_si128(lo, _mm_set1_epi16(255));
            fits = _mm_cmpeq_epi16(lo, ext);
        } else {
            fits = _mm_cmpeq_epi16(hi, sign ? _mm_srai_epi16(lo, 15) : z);
            fits &= _mm_cmpgt_epi16(_mm_set1_epi16(16), s);
            fits |= _mm_cmpeq_epi16(x, z);
        }
        sat = _mm_andnot_si128(fits | right, _mm_set1_epi16(-1));
        limit = _mm_set1_epi16(-1);
        if (sign) {
            limit = _mm_srai_epi16(x, 15) ^
                    _mm_set1_epi16((1 << (bits - 1)) - 1);
        }
        *qc |= sat;
        lo = (sat & limit) | _mm_andnot_si128(sat, lo);
    } else {
        lo &= _mm_cmpgt_epi16(_mm_set1_epi16(bits), s);
    }
    if (round) {
        hi = _mm_add_epi16(hi, carry);
    }
    return (right & hi) | _mm_andnot_si128(right, lo);
}

static inline void QEMU_ALWAYS_INLINE
shift_sse2(void *vd, void *vn, void *vm, CPUARMState *env, intptr_t size,
           int bits, bool sign, bool round, bool saturate)
{
    __m128i qc = _mm_setzero_si128();

    for (intptr_t i = 0; i < size; i += 16) {
        bool half = size - i == 8;
        __m128i n = half ? _mm_loadl_epi64(vn + i) : _mm_loadu_si128(vn + i);
        __m128i m = half ? _mm_loadl_epi64(vm + i) : _mm_loadu_si128(vm + i);
        __m128i s = _mm_srai_epi16(_mm_slli_epi16(m, 8), 8);
        __m128i r;

        if (bits == 8 && half) {
            __m128i ext = sign ? _mm_cmpgt_epi8(_mm_setzero_si128(), n)
                               : _mm_setzero_si128();
            __m128i x = _mm_unpacklo_epi8(n, ext);

            s = _mm_srai_epi16(_mm_unpacklo_epi8(m, m), 8);
            r = shift_words(x, s, bits, sign, round, saturate, &qc);
            r = _mm_packus_epi16(r & _mm_set1_epi16(255), r);
        } else if (bits == 8) {
            __m128i mask = _mm_set1_epi16(255);
            __m128i x = sign ? _mm_srai_epi16(_mm_slli_epi16(n, 8), 8)
                             : _mm_and_si128(n, mask);
            __m128i y = sign ? _mm_srai_epi16(n, 8) : _mm_srli_epi16(n, 8);
            __m128i t = _mm_srai_epi16(m, 8);

            x = shift_words(x, s, bits, sign, round, saturate, &qc);
            y = shift_words(y, t, bits, sign, round, saturate, &qc);
            r = (x & mask) | _mm_slli_epi16(y, 8);
        } else {
            r = shift_words(n, s, bits, sign, round, saturate, &qc);
        }
        if (half) {
            _mm_storel_epi64(vd + i, r);
        } else {
            _mm_storeu_si128(vd + i, r);
        }
    }
    if (saturate && _mm_movemask_epi8(qc)) {
        SET_QC();
    }
}

#define AVX2_FN __attribute__((target("avx2")))

/*
 * Widen B/H to eight dwords. Clamping a positive count to the original
 * width keeps the exact product in a dword even for the saturation test.
 * For S, shift back to detect bits lost by the left shift.
 */
static inline __m256i AVX2_FN QEMU_ALWAYS_INLINE
shift_dwords(__m256i x, __m256i s, int bits, bool sign, bool round,
             bool saturate, __m256i *qc)
{
    __m256i z = _mm256_setzero_si256();
    __m256i neg = _mm256_cmpgt_epi32(z, s);
    __m256i k = _mm256_sub_epi32(z, s);
    __m256i right = sign ? _mm256_srav_epi32(x, k) : _mm256_srlv_epi32(x, k);
    __m256i left;

    if (round) {
        __m256i one = _mm256_set1_epi32(1);
        __m256i last = _mm256_sub_epi32(k, one);

        last = sign ? _mm256_srav_epi32(x, last) : _mm256_srlv_epi32(x, last);
        right = _mm256_add_epi32(right, last & one);
    }
    if (saturate && bits < 32) {
        s = _mm256_min_epi32(s, _mm256_set1_epi32(bits));
    }
    left = _mm256_sllv_epi32(x, s);
    if (saturate) {
        __m256i sat;

        if (bits < 32) {
            __m256i clipped;

            if (sign) {
                int top = 1 << (bits - 1);

                clipped = _mm256_max_epi32(left, _mm256_set1_epi32(-top));
                clipped = _mm256_min_epi32(clipped, _mm256_set1_epi32(top - 1));
            } else {
                __m256i max = _mm256_set1_epi32((1 << bits) - 1);

                clipped = _mm256_min_epu32(left, max);
            }
            sat = ~_mm256_cmpeq_epi32(left, clipped);
            left = clipped;
        } else {
            __m256i back = sign ? _mm256_srav_epi32(left, s)
                                : _mm256_srlv_epi32(left, s);
            __m256i limit = _mm256_set1_epi32(-1);

            if (sign) {
                limit = _mm256_srai_epi32(x, 31) ^ _mm256_set1_epi32(INT32_MAX);
            }
            sat = ~(neg | _mm256_cmpeq_epi32(x, back));
            left = _mm256_blendv_epi8(left, limit, sat);
        }
        *qc |= sat;
    }
    return _mm256_blendv_epi8(left, right, neg);
}

static inline __m128i AVX2_FN QEMU_ALWAYS_INLINE
shift_small(__m128i n, __m128i m, int bits, bool sign, bool round,
            bool saturate, __m256i *qc)
{
    __m256i x, s, r;

    if (bits == 8) {
        x = sign ? _mm256_cvtepi8_epi32(n) : _mm256_cvtepu8_epi32(n);
        s = _mm256_cvtepi8_epi32(m);
    } else {
        x = sign ? _mm256_cvtepi16_epi32(n) : _mm256_cvtepu16_epi32(n);
        s = _mm256_cvtepi16_epi32(_mm_slli_epi16(m, 8));
        s = _mm256_srai_epi32(s, 8);
    }
    r = shift_dwords(x, s, bits, sign, round, saturate, qc);
    r &= _mm256_set1_epi32((1 << bits) - 1);
    return _mm_packus_epi32(_mm256_castsi256_si128(r),
                            _mm256_extracti128_si256(r, 1));
}

static inline __m128i AVX2_FN QEMU_ALWAYS_INLINE
shift_qwords(__m128i x, __m128i m, bool sign, bool round, bool saturate,
             __m128i *qc)
{
    __m128i z = _mm_setzero_si128();
    __m128i one = _mm_set1_epi64x(1);
    __m128i s = _mm_srai_epi32(_mm_slli_epi32(m, 24), 24);
    __m128i mask = sign ? _mm_cmpgt_epi64(z, x) : z;
    __m128i k, left, right, neg;

    s = _mm_cvtepi32_epi64(_mm_shuffle_epi32(s, _MM_SHUFFLE(2, 0, 2, 0)));
    neg = _mm_cmpgt_epi64(z, s);
    k = _mm_sub_epi64(z, s);
    left = _mm_sllv_epi64(x, s);
    /* AVX2 lacks VPSRAVQ. Complement negative inputs before and after. */
    right = _mm_srlv_epi64(x ^ mask, k) ^ mask;
    if (round) {
        __m128i last = _mm_srlv_epi64(x ^ mask, _mm_sub_epi64(k, one)) ^ mask;

        right = _mm_add_epi64(right, last & one);
    }
    if (saturate) {
        __m128i high = sign ? _mm_cmpgt_epi64(z, left) : z;
        __m128i back = _mm_srlv_epi64(left ^ high, s) ^ high;
        __m128i sat = ~(neg | _mm_cmpeq_epi64(x, back));
        __m128i limit = sign ? _mm_xor_si128(mask, _mm_set1_epi64x(INT64_MAX))
                             : _mm_set1_epi64x(-1);

        *qc |= sat;
        left = _mm_blendv_epi8(left, limit, sat);
    }
    return _mm_blendv_epi8(left, right, neg);
}

static inline void AVX2_FN QEMU_ALWAYS_INLINE
shift_avx2(void *vd, void *vn, void *vm, CPUARMState *env, intptr_t size,
           int bits, bool sign, bool round, bool saturate)
{
    __m256i qc = _mm256_setzero_si256();
    __m128i qc64 = _mm_setzero_si128();

    for (intptr_t i = 0; i < size; i += 16) {
        bool half = size - i == 8;
        __m128i n = half ? _mm_loadl_epi64(vn + i) : _mm_loadu_si128(vn + i);
        __m128i m = half ? _mm_loadl_epi64(vm + i) : _mm_loadu_si128(vm + i);
        __m128i r;

        if (bits == 64) {
            r = shift_qwords(n, m, sign, round, saturate, &qc64);
        } else if (bits == 32) {
            __m128i s = _mm_srai_epi32(_mm_slli_epi32(m, 24), 24);
            __m256i y = shift_dwords(_mm256_zextsi128_si256(n),
                                     _mm256_zextsi128_si256(s), bits,
                                     sign, round, saturate, &qc);
            r = _mm256_castsi256_si128(y);
        } else {
            r = shift_small(n, m, bits, sign, round, saturate, &qc);
            if (bits == 8) {
                __m128i hi = _mm_setzero_si128();

                if (!half) {
                    hi = shift_small(_mm_srli_si128(n, 8), _mm_srli_si128(m, 8),
                                     bits, sign, round, saturate, &qc);
                }
                r = _mm_packus_epi16(r, hi);
            }
        }
        if (half) {
            _mm_storel_epi64(vd + i, r);
        } else {
            _mm_storeu_si128(vd + i, r);
        }
    }
    if (saturate && (_mm256_movemask_epi8(qc) || _mm_movemask_epi8(qc64))) {
        SET_QC();
    }
}

/*
 * Dispatch once per vector. The common equal-length descriptors encode
 * OPRSZ as 2. For one D or two S lanes the scalar path is shorter.
 */
#define X86_SHIFT(name, type, bits, sign, round, sat)                     \
static void AVX2_FN name##_avx2(void *vd, void *vn, void *vm,             \
                                 CPUARMState *env, intptr_t size)         \
{                                                                         \
    if (likely(size == 16)) {                                             \
        shift_avx2(vd, vn, vm, env, 16, bits, sign, round, sat);         \
    } else if (bits <= 16 && size == 8) {                                 \
        shift_avx2(vd, vn, vm, env, 8, bits, sign, round, sat);          \
    } else {                                                              \
        shift_avx2(vd, vn, vm, env, size, bits, sign, round, sat);       \
    }                                                                     \
}                                                                         \
static void __attribute__((noinline, flatten))                             \
name##_base(void *vd, void *vn, void *vm, CPUARMState *env, intptr_t size) \
{                                                                         \
    type *d = vd, *n = vn, *m = vm;                                      \
    if (bits <= 16) {                                                     \
        if (size == 16) {                                                 \
            shift_sse2(vd, vn, vm, env, 16, bits, sign, round, sat);     \
        } else if (size == 8) {                                           \
            shift_sse2(vd, vn, vm, env, 8, bits, sign, round, sat);      \
        } else {                                                          \
            shift_sse2(vd, vn, vm, env, size, bits, sign, round, sat);   \
        }                                                                 \
    } else if (size == 16) {                                             \
        for (int i = 0; i < 16 / sizeof(type); i++) {                    \
            NEON_FN(d[i], n[i], m[i]);                                   \
        }                                                                 \
    } else {                                                              \
        for (intptr_t i = 0; i < size / sizeof(type); i++) {             \
            NEON_FN(d[i], n[i], m[i]);                                   \
        }                                                                 \
    }                                                                     \
}                                                                         \
static inline void QEMU_ALWAYS_INLINE                                     \
name##_shift(void *vd, void *vn, void *vm, CPUARMState *env, uint32_t desc) \
{                                                                         \
    intptr_t size;                                                        \
    if (desc == (2 << SIMD_OPRSZ_SHIFT)) {                                \
        if (bits >= 32) {                                                 \
            type *d = vd, *n = vn, *m = vm;                              \
            for (int i = 0; i < 8 / sizeof(type); i++) {                 \
                NEON_FN(d[i], n[i], m[i]);                               \
            }                                                             \
            return;                                                       \
        }                                                                 \
        if (likely(cpuinfo & CPUINFO_AVX2)) {                             \
            name##_avx2(vd, vn, vm, env, 8);                             \
        } else {                                                          \
            name##_base(vd, vn, vm, env, 8);                             \
        }                                                                 \
        return;                                                           \
    }                                                                     \
    if (likely(desc == (2 << SIMD_OPRSZ_SHIFT) + 1)) {                    \
        if (likely(cpuinfo & CPUINFO_AVX2)) {                             \
            name##_avx2(vd, vn, vm, env, 16);                            \
        } else {                                                          \
            name##_base(vd, vn, vm, env, 16);                            \
        }                                                                 \
        return;                                                           \
    }                                                                     \
    size = simd_oprsz(desc);                                              \
    if (bits >= 32 && size == 8) {                                        \
        type *d = vd, *n = vn, *m = vm;                                  \
        for (int i = 0; i < 8 / sizeof(type); i++) {                     \
            NEON_FN(d[i], n[i], m[i]);                                   \
        }                                                                 \
    } else if (likely(cpuinfo & CPUINFO_AVX2)) {                          \
        name##_avx2(vd, vn, vm, env, size);                              \
    } else {                                                              \
        name##_base(vd, vn, vm, env, size);                              \
    }                                                                     \
    clear_tail(vd, size, simd_maxsz(desc));                               \
}
#endif

#ifdef HAVE_A64_NEON
/* VSHL and VRSHL read the low signed byte even for D lanes. */
#define NEON_GVEC_SHL(name, type, suffix, bits, sign, round, op)           \
void HELPER(name)(void *vd, void *vn, void *vm, uint32_t desc)             \
{                                                                          \
    intptr_t i, opr_sz = simd_oprsz(desc);                                 \
                                                                           \
    for (i = 0; i + 16 <= opr_sz; i += 16) {                               \
        vst1q_##suffix(vd + i, op##q_##suffix(vld1q_##suffix(vn + i),      \
                                               vld1q_s##bits(vm + i)));    \
    }                                                                      \
    if (i < opr_sz) {                                                      \
        vst1_##suffix(vd + i, op##_##suffix(vld1_##suffix(vn + i),         \
                                             vld1_s##bits(vm + i)));       \
    }                                                                      \
    clear_tail(vd, opr_sz, simd_maxsz(desc));                              \
}
#elif defined(HAVE_X86_SSE2)
#define NEON_GVEC_SHL(name, type, suffix, bits, sign, round, op)           \
X86_SHIFT(name, type, bits, sign, round, false)                            \
void HELPER(name)(void *vd, void *vn, void *vm, uint32_t desc)             \
{                                                                          \
    name##_shift(vd, vn, vm, NULL, desc);                                  \
}
#else
#define NEON_GVEC_SHL(name, type, suffix, bits, sign, round, op)           \
    NEON_GVEC_VOP2(name, type)
#endif

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 8, false, NULL))
NEON_GVEC_SHL(gvec_sshl_b, int8_t, s8, 8, true, false, vshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 16, false, NULL))
NEON_GVEC_SHL(gvec_sshl_h, int16_t, s16, 16, true, false, vshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 8, false, NULL))
NEON_GVEC_SHL(gvec_ushl_b, uint8_t, u8, 8, false, false, vshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 16, false, NULL))
NEON_GVEC_SHL(gvec_ushl_h, uint16_t, u16, 16, false, false, vshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 8, true, NULL))
NEON_VOP(rshl_s8, neon_s8, 4)
NEON_GVEC_SHL(gvec_srshl_b, int8_t, s8, 8, true, true, vrshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 16, true, NULL))
NEON_VOP(rshl_s16, neon_s16, 2)
NEON_GVEC_SHL(gvec_srshl_h, int16_t, s16, 16, true, true, vrshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, src2, 16, true, NULL))
NEON_GVEC_VOP2(sme2_srshl_h, int16_t)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 32, true, NULL))
NEON_GVEC_SHL(gvec_srshl_s, int32_t, s32, 32, true, true, vrshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, src2, 32, true, NULL))
NEON_GVEC_VOP2(sme2_srshl_s, int32_t)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_d(src1, (int8_t)src2, true, NULL))
NEON_GVEC_SHL(gvec_srshl_d, int64_t, s64, 64, true, true, vrshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_d(src1, src2, true, NULL))
NEON_GVEC_VOP2(sme2_srshl_d, int64_t)
#undef NEON_FN

uint32_t HELPER(neon_rshl_s32)(uint32_t val, uint32_t shift)
{
    return do_sqrshl_bhs(val, (int8_t)shift, 32, true, NULL);
}

uint64_t HELPER(neon_rshl_s64)(uint64_t val, uint64_t shift)
{
    return do_sqrshl_d(val, (int8_t)shift, true, NULL);
}

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 8, true, NULL))
NEON_VOP(rshl_u8, neon_u8, 4)
NEON_GVEC_SHL(gvec_urshl_b, uint8_t, u8, 8, false, true, vrshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 16, true, NULL))
NEON_VOP(rshl_u16, neon_u16, 2)
NEON_GVEC_SHL(gvec_urshl_h, uint16_t, u16, 16, false, true, vrshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int16_t)src2, 16, true, NULL))
NEON_GVEC_VOP2(sme2_urshl_h, uint16_t)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 32, true, NULL))
NEON_GVEC_SHL(gvec_urshl_s, uint32_t, u32, 32, false, true, vrshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, src2, 32, true, NULL))
NEON_GVEC_VOP2(sme2_urshl_s, int32_t)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_d(src1, (int8_t)src2, true, NULL))
NEON_GVEC_SHL(gvec_urshl_d, uint64_t, u64, 64, false, true, vrshl)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_d(src1, src2, true, NULL))
NEON_GVEC_VOP2(sme2_urshl_d, int64_t)
#undef NEON_FN

uint32_t HELPER(neon_rshl_u32)(uint32_t val, uint32_t shift)
{
    return do_uqrshl_bhs(val, (int8_t)shift, 32, true, NULL);
}

uint64_t HELPER(neon_rshl_u64)(uint64_t val, uint64_t shift)
{
    return do_uqrshl_d(val, (int8_t)shift, true, NULL);
}

#undef NEON_GVEC_SHL

#ifdef HAVE_A64_NEON
/*
 * Detect overflow without using saturating instructions, which would set
 * the host FPSR.QC. A nonzero signed byte can shift left by CLS bits,
 * an unsigned byte by CLZ bits. Negative shifts never saturate.
 */
static inline void QEMU_ALWAYS_INLINE
neon_qshl_b(void *vd, void *vn, void *vm, CPUARMState *env, uint32_t desc,
            bool sign, bool round)
{
    intptr_t opr_sz = simd_oprsz(desc);
    uint8x16_t qc = vdupq_n_u8(0);

    for (intptr_t i = 0; i < opr_sz; i += 16) {
        bool half = opr_sz - i == 8;
        uint8x16_t x, y, limit, sat;
        int8x16_t shift;

        if (half) {
            x = vcombine_u8(vld1_u8(vn + i), vdup_n_u8(0));
            shift = vcombine_s8(vld1_s8(vm + i), vdup_n_s8(0));
        } else {
            x = vld1q_u8(vn + i);
            shift = vld1q_s8(vm + i);
        }
        if (sign) {
            int8x16_t s = vreinterpretq_s8_u8(x);

            sat = vcgtq_s8(shift, vclsq_s8(s));
            limit = veorq_u8(vcltzq_s8(s), vdupq_n_u8(0x7f));
            y = vreinterpretq_u8_s8(round ? vrshlq_s8(s, shift)
                                         : vshlq_s8(s, shift));
        } else {
            sat = vcgtq_s8(shift, vreinterpretq_s8_u8(vclzq_u8(x)));
            limit = vdupq_n_u8(0xff);
            y = round ? vrshlq_u8(x, shift) : vshlq_u8(x, shift);
        }
        sat = vbicq_u8(sat, vceqzq_u8(x));
        qc = vorrq_u8(qc, sat);
        y = vbslq_u8(sat, limit, y);
        if (half) {
            vst1_u8(vd + i, vget_low_u8(y));
        } else {
            vst1q_u8(vd + i, y);
        }
    }
    if (vmaxvq_u8(qc)) {
        SET_QC();
    }
    clear_tail(vd, opr_sz, simd_maxsz(desc));
}

#define NEON_GVEC_QSHL_B(name, type, sign, round)                          \
void HELPER(name)(void *vd, void *vn, void *vm, CPUARMState *env,          \
                  uint32_t desc)                                           \
{                                                                          \
    neon_qshl_b(vd, vn, vm, env, desc, sign, round);                       \
}

/*
 * On wider lanes compare a reversed left shift with the input. SSHL and
 * USHL use only the low byte of the count. Move that byte to the sign
 * position for the direction test, including on a shift of -128.
 */
#define NEON_GVEC_QSHL(name, type, suffix, bits, sign, round)              \
void HELPER(name)(void *vd, void *vn, void *vm, CPUARMState *env,          \
                  uint32_t desc)                                           \
{                                                                          \
    intptr_t size = simd_oprsz(desc);                                      \
    uint8x16_t qc = vdupq_n_u8(0);                                         \
    if (bits == 64 && size == 8) {                                         \
        NEON_FN(*(type *)vd, *(type *)vn, *(type *)vm);                    \
        clear_tail(vd, 8, simd_maxsz(desc));                               \
        return;                                                            \
    }                                                                      \
    for (intptr_t i = 0; i < size; i += 16) {                              \
        bool half = size - i == 8;                                         \
        __typeof__(vdupq_n_##suffix(0)) x, y, limit;                       \
        __typeof__(vdupq_n_s##bits(0)) s;                                  \
        __typeof__(vdupq_n_u##bits(0)) sat;                                \
        if (half) {                                                        \
            x = vcombine_##suffix(vld1_##suffix(vn + i),                   \
                                  vdup_n_##suffix(0));                     \
            s = vcombine_s##bits(vld1_s##bits(vm + i), vdup_n_s##bits(0)); \
        } else {                                                           \
            x = vld1q_##suffix(vn + i);                                    \
            s = vld1q_s##bits(vm + i);                                     \
        }                                                                  \
        y = round ? vrshlq_##suffix(x, s) : vshlq_##suffix(x, s);          \
        sat = vcgtzq_s##bits(vshlq_n_s##bits(s, bits - 8));                \
        sat &= ~vceqq_##suffix(x, vshlq_##suffix(y, vnegq_s##bits(s)));    \
        limit = vdupq_n_##suffix(sign ? INT##bits##_MAX : -1);             \
        if (sign) {                                                        \
            limit ^= vshrq_n_##suffix(x, bits - 1);                        \
        }                                                                  \
        y = vbslq_##suffix(sat, limit, y);                                 \
        qc |= vreinterpretq_u8_u##bits(sat);                               \
        if (half) {                                                        \
            vst1_##suffix(vd + i, vget_low_##suffix(y));                   \
        } else {                                                           \
            vst1q_##suffix(vd + i, y);                                     \
        }                                                                  \
    }                                                                      \
    if (vmaxvq_u8(qc)) {                                                   \
        SET_QC();                                                          \
    }                                                                      \
    clear_tail(vd, size, simd_maxsz(desc));                                \
}
#elif defined(HAVE_X86_SSE2)
#define NEON_GVEC_QSHL(name, type, suffix, bits, sign, round)              \
X86_SHIFT(name, type, bits, sign, round, true)                             \
__attribute__((flatten))                                                   \
void HELPER(name)(void *vd, void *vn, void *vm, CPUARMState *env,          \
                  uint32_t desc)                                           \
{                                                                          \
    name##_shift(vd, vn, vm, env, desc);                                   \
}
#define NEON_GVEC_QSHL_B(name, type, sign, round)                          \
    NEON_GVEC_QSHL(name, type, unused, 8, sign, round)
#else
#define NEON_GVEC_QSHL(name, type, suffix, bits, sign, round)              \
    NEON_GVEC_VOP2_ENV(name, type)
#define NEON_GVEC_QSHL_B(name, type, sign, round) NEON_GVEC_VOP2_ENV(name, type)
#endif

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 8, false, env->vfp.qc))
NEON_VOP_ENV(qshl_u8, neon_u8, 4)
NEON_GVEC_QSHL_B(neon_uqshl_b, uint8_t, false, false)
NEON_GVEC_VOP2i_ENV(neon_uqshli_b, uint8_t, 8, false)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 16, false, env->vfp.qc))
NEON_VOP_ENV(qshl_u16, neon_u16, 2)
NEON_GVEC_QSHL(neon_uqshl_h, uint16_t, u16, 16, false, false)
NEON_GVEC_VOP2i_ENV(neon_uqshli_h, uint16_t, 16, false)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 32, false, env->vfp.qc))
NEON_GVEC_QSHL(neon_uqshl_s, uint32_t, u32, 32, false, false)
NEON_GVEC_VOP2i_ENV(neon_uqshli_s, uint32_t, 32, false)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_d(src1, (int8_t)src2, false, env->vfp.qc))
NEON_GVEC_QSHL(neon_uqshl_d, uint64_t, u64, 64, false, false)
NEON_GVEC_VOP2i_ENV(neon_uqshli_d, uint64_t, 64, false)
#undef NEON_FN

uint32_t HELPER(neon_qshl_u32)(CPUARMState *env, uint32_t val, uint32_t shift)
{
    return do_uqrshl_bhs(val, (int8_t)shift, 32, false, env->vfp.qc);
}

uint64_t HELPER(neon_qshl_u64)(CPUARMState *env, uint64_t val, uint64_t shift)
{
    return do_uqrshl_d(val, (int8_t)shift, false, env->vfp.qc);
}

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 8, false, env->vfp.qc))
NEON_VOP_ENV(qshl_s8, neon_s8, 4)
NEON_GVEC_QSHL_B(neon_sqshl_b, int8_t, true, false)
NEON_GVEC_VOP2i_ENV(neon_sqshli_b, int8_t, 8, true)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 16, false, env->vfp.qc))
NEON_VOP_ENV(qshl_s16, neon_s16, 2)
NEON_GVEC_QSHL(neon_sqshl_h, int16_t, s16, 16, true, false)
NEON_GVEC_VOP2i_ENV(neon_sqshli_h, int16_t, 16, true)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 32, false, env->vfp.qc))
NEON_GVEC_QSHL(neon_sqshl_s, int32_t, s32, 32, true, false)
NEON_GVEC_VOP2i_ENV(neon_sqshli_s, int32_t, 32, true)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_d(src1, (int8_t)src2, false, env->vfp.qc))
NEON_GVEC_QSHL(neon_sqshl_d, int64_t, s64, 64, true, false)
NEON_GVEC_VOP2i_ENV(neon_sqshli_d, int64_t, 64, true)
#undef NEON_FN

uint32_t HELPER(neon_qshl_s32)(CPUARMState *env, uint32_t val, uint32_t shift)
{
    return do_sqrshl_bhs(val, (int8_t)shift, 32, false, env->vfp.qc);
}

uint64_t HELPER(neon_qshl_s64)(CPUARMState *env, uint64_t val, uint64_t shift)
{
    return do_sqrshl_d(val, (int8_t)shift, false, env->vfp.qc);
}

#define NEON_FN(dest, src1, src2) \
    (dest = do_suqrshl_bhs(src1, (int8_t)src2, 8, false, env->vfp.qc))
NEON_VOP_ENV(qshlu_s8, neon_s8, 4)
NEON_GVEC_VOP2i_ENV(neon_sqshlui_b, int8_t, 8, false)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_suqrshl_bhs(src1, (int8_t)src2, 16, false, env->vfp.qc))
NEON_VOP_ENV(qshlu_s16, neon_s16, 2)
NEON_GVEC_VOP2i_ENV(neon_sqshlui_h, int16_t, 16, false)
#undef NEON_FN

uint32_t HELPER(neon_qshlu_s32)(CPUARMState *env, uint32_t val, uint32_t shift)
{
    return do_suqrshl_bhs(val, (int8_t)shift, 32, false, env->vfp.qc);
}

uint64_t HELPER(neon_qshlu_s64)(CPUARMState *env, uint64_t val, uint64_t shift)
{
    return do_suqrshl_d(val, (int8_t)shift, false, env->vfp.qc);
}

#define NEON_FN(dest, src1, src2) \
    (dest = do_suqrshl_bhs(src1, (int8_t)src2, 32, false, env->vfp.qc))
NEON_GVEC_VOP2i_ENV(neon_sqshlui_s, int32_t, 32, false)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_suqrshl_d(src1, (int8_t)src2, false, env->vfp.qc))
NEON_GVEC_VOP2i_ENV(neon_sqshlui_d, int64_t, 64, false)
#undef NEON_FN
#undef NEON_GVEC_VOP2i_ENV
#undef QSHLI_SAT
#undef QSHLI_ANY

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 8, true, env->vfp.qc))
NEON_VOP_ENV(qrshl_u8, neon_u8, 4)
NEON_GVEC_QSHL_B(neon_uqrshl_b, uint8_t, false, true)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 16, true, env->vfp.qc))
NEON_VOP_ENV(qrshl_u16, neon_u16, 2)
NEON_GVEC_QSHL(neon_uqrshl_h, uint16_t, u16, 16, false, true)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_bhs(src1, (int8_t)src2, 32, true, env->vfp.qc))
NEON_GVEC_QSHL(neon_uqrshl_s, uint32_t, u32, 32, false, true)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_uqrshl_d(src1, (int8_t)src2, true, env->vfp.qc))
NEON_GVEC_QSHL(neon_uqrshl_d, uint64_t, u64, 64, false, true)
#undef NEON_FN

uint32_t HELPER(neon_qrshl_u32)(CPUARMState *env, uint32_t val, uint32_t shift)
{
    return do_uqrshl_bhs(val, (int8_t)shift, 32, true, env->vfp.qc);
}

uint64_t HELPER(neon_qrshl_u64)(CPUARMState *env, uint64_t val, uint64_t shift)
{
    return do_uqrshl_d(val, (int8_t)shift, true, env->vfp.qc);
}

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 8, true, env->vfp.qc))
NEON_VOP_ENV(qrshl_s8, neon_s8, 4)
NEON_GVEC_QSHL_B(neon_sqrshl_b, int8_t, true, true)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 16, true, env->vfp.qc))
NEON_VOP_ENV(qrshl_s16, neon_s16, 2)
NEON_GVEC_QSHL(neon_sqrshl_h, int16_t, s16, 16, true, true)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_bhs(src1, (int8_t)src2, 32, true, env->vfp.qc))
NEON_GVEC_QSHL(neon_sqrshl_s, int32_t, s32, 32, true, true)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) \
    (dest = do_sqrshl_d(src1, (int8_t)src2, true, env->vfp.qc))
NEON_GVEC_QSHL(neon_sqrshl_d, int64_t, s64, 64, true, true)
#undef NEON_FN

uint32_t HELPER(neon_qrshl_s32)(CPUARMState *env, uint32_t val, uint32_t shift)
{
    return do_sqrshl_bhs(val, (int8_t)shift, 32, true, env->vfp.qc);
}

uint64_t HELPER(neon_qrshl_s64)(CPUARMState *env, uint64_t val, uint64_t shift)
{
    return do_sqrshl_d(val, (int8_t)shift, true, env->vfp.qc);
}

#undef NEON_GVEC_QSHL_B
#undef NEON_GVEC_QSHL
#undef X86_SHIFT
#undef AVX2_FN

uint32_t HELPER(neon_add_u8)(uint32_t a, uint32_t b)
{
    uint32_t mask;
    mask = (a ^ b) & 0x80808080u;
    a &= ~0x80808080u;
    b &= ~0x80808080u;
    return (a + b) ^ mask;
}

uint32_t HELPER(neon_add_u16)(uint32_t a, uint32_t b)
{
    uint32_t mask;
    mask = (a ^ b) & 0x80008000u;
    a &= ~0x80008000u;
    b &= ~0x80008000u;
    return (a + b) ^ mask;
}

#define NEON_FN(dest, src1, src2) dest = src1 - src2
NEON_VOP(sub_u8, neon_u8, 4)
NEON_VOP(sub_u16, neon_u16, 2)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) dest = src1 * src2
NEON_VOP(mul_u8, neon_u8, 4)
NEON_VOP(mul_u16, neon_u16, 2)
#undef NEON_FN

#define NEON_FN(dest, src1, src2) dest = (src1 & src2) ? -1 : 0
NEON_VOP(tst_u8, neon_u8, 4)
NEON_VOP(tst_u16, neon_u16, 2)
NEON_VOP(tst_u32, neon_u32, 1)
#undef NEON_FN

/* Count Leading Sign/Zero Bits.  */
#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline uint32_t QEMU_ALWAYS_INLINE
neon_count_leading(uint32_t x, int bits, bool sign)
{
#ifdef HAVE_A64_NEON
    if (bits == 8) {
        uint8x8_t n = vcreate_u8(x);
        uint8x8_t r = sign ? (uint8x8_t)vcls_s8((int8x8_t)n) : vclz_u8(n);

        return vget_lane_u32((uint32x2_t)r, 0);
    } else {
        uint16x4_t n = vcreate_u16(x);
        uint16x4_t r = sign ? (uint16x4_t)vcls_s16((int16x4_t)n) : vclz_u16(n);

        return vget_lane_u32((uint32x2_t)r, 0);
    }
#else
    __m128i n = _mm_cvtsi32_si128(x);
    __m128i z = _mm_setzero_si128();

    if (sign) {
        n ^= bits == 8 ? _mm_cmpgt_epi8(z, n) : _mm_srai_epi16(n, 15);
    }
    if (bits == 8) {
        n = _mm_unpacklo_epi8(n, z);
    }
    /*
     * Convert the exactly representable integer
     * 2*n + 1: its unbiased exponent is floor(log2(n)) + 1, or 0 for n=0.
     */
    n = _mm_unpacklo_epi16(n, z);
    n = _mm_add_epi32(_mm_slli_epi32(n, 1), _mm_set1_epi32(1));
    n = _mm_srli_epi32(_mm_castps_si128(_mm_cvtepi32_ps(n)), 23);
    n = _mm_sub_epi32(_mm_set1_epi32(127 + bits - sign), n);
    n = _mm_packs_epi32(n, n);
    if (bits == 8) {
        n = _mm_packus_epi16(n, n);
    }
    return _mm_cvtsi128_si32(n);
#endif
}

#define NEON_COUNT(NAME, BITS, SIGN)                                       \
uint32_t HELPER(NAME)(uint32_t x)                                          \
{                                                                          \
    return neon_count_leading(x, BITS, SIGN);                              \
}

NEON_COUNT(neon_clz_u8, 8, false)
NEON_COUNT(neon_cls_s8, 8, true)
NEON_COUNT(neon_clz_u16, 16, false)
NEON_COUNT(neon_cls_s16, 16, true)
#undef NEON_COUNT
#else
static inline int do_clz8(uint8_t x)
{
    int n;
    for (n = 8; x; n--)
        x >>= 1;
    return n;
}

static inline int do_clz16(uint16_t x)
{
    int n;
    for (n = 16; x; n--)
        x >>= 1;
    return n;
}

#define NEON_FN(dest, src, dummy) dest = do_clz8(src)
NEON_VOP1(clz_u8, neon_u8, 4)
#undef NEON_FN

#define NEON_FN(dest, src, dummy) dest = do_clz16(src)
NEON_VOP1(clz_u16, neon_u16, 2)
#undef NEON_FN

#define NEON_FN(dest, src, dummy) dest = do_clz8((src < 0) ? ~src : src) - 1
NEON_VOP1(cls_s8, neon_s8, 4)
#undef NEON_FN

#define NEON_FN(dest, src, dummy) dest = do_clz16((src < 0) ? ~src : src) - 1
NEON_VOP1(cls_s16, neon_s16, 2)
#undef NEON_FN
#endif

uint32_t HELPER(neon_cls_s32)(uint32_t x)
{
    return clrsb32(x);
}

#define NEON_QDMULH16(dest, src1, src2, round) do { \
    uint32_t tmp = (int32_t)(int16_t) src1 * (int16_t) src2; \
    if ((tmp ^ (tmp << 1)) & SIGNBIT) { \
        SET_QC(); \
        tmp = (tmp >> 31) ^ ~SIGNBIT; \
    } else { \
        tmp <<= 1; \
    } \
    if (round) { \
        int32_t old = tmp; \
        tmp += 1 << 15; \
        if ((int32_t)tmp < old) { \
            SET_QC(); \
            tmp = SIGNBIT - 1; \
        } \
    } \
    dest = tmp >> 16; \
    } while(0)
#define NEON_FN(dest, src1, src2) NEON_QDMULH16(dest, src1, src2, 0)
NEON_VOP_ENV(qdmulh_s16, neon_s16, 2)
#undef NEON_FN
#define NEON_FN(dest, src1, src2) NEON_QDMULH16(dest, src1, src2, 1)
NEON_VOP_ENV(qrdmulh_s16, neon_s16, 2)
#undef NEON_FN
#undef NEON_QDMULH16

#define NEON_QDMULH32(dest, src1, src2, round) do { \
    uint64_t tmp = (int64_t)(int32_t) src1 * (int32_t) src2; \
    if ((tmp ^ (tmp << 1)) & SIGNBIT64) { \
        SET_QC(); \
        tmp = (tmp >> 63) ^ ~SIGNBIT64; \
    } else { \
        tmp <<= 1; \
    } \
    if (round) { \
        int64_t old = tmp; \
        tmp += (int64_t)1 << 31; \
        if ((int64_t)tmp < old) { \
            SET_QC(); \
            tmp = SIGNBIT64 - 1; \
        } \
    } \
    dest = tmp >> 32; \
    } while(0)
#define NEON_FN(dest, src1, src2) NEON_QDMULH32(dest, src1, src2, 0)
NEON_VOP_ENV(qdmulh_s32, neon_s32, 1)
#undef NEON_FN
#define NEON_FN(dest, src1, src2) NEON_QDMULH32(dest, src1, src2, 1)
NEON_VOP_ENV(qrdmulh_s32, neon_s32, 1)
#undef NEON_FN
#undef NEON_QDMULH32

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline uint32_t QEMU_ALWAYS_INLINE
neon_pack_high(uint64_t x, int bits, bool high, bool round)
{
#ifdef HAVE_A64_NEON
    uint32x2_t r;

    if (bits == 8) {
        uint16x8_t n = vcombine_u16(vcreate_u16(x), vdup_n_u16(0));

        r = (uint32x2_t)(round ? vrshrn_n_u16(n, 8) :
                         high ? vshrn_n_u16(n, 8) : vmovn_u16(n));
    } else {
        uint32x4_t n = vcombine_u32(vcreate_u32(x), vdup_n_u32(0));

        r = (uint32x2_t)(round ? vrshrn_n_u32(n, 16) :
                         high ? vshrn_n_u32(n, 16) : vmovn_u32(n));
    }
    return vget_lane_u32(r, 0);
#else
    __m128i n = _mm_cvtsi64_si128(x);

    if (bits == 8) {
        if (round) {
            n = _mm_add_epi16(n, _mm_set1_epi16(128));
        }
        n = high ? _mm_srli_epi16(n, 8) : _mm_and_si128(n, _mm_set1_epi16(255));
        n = _mm_packus_epi16(n, n);
    } else {
        if (round) {
            n = _mm_add_epi32(n, _mm_set1_epi32(32768));
        }
        n = high ? _mm_shufflelo_epi16(n, _MM_SHUFFLE(0, 0, 3, 1))
                 : _mm_shufflelo_epi16(n, _MM_SHUFFLE(0, 0, 2, 0));
    }
    return _mm_cvtsi128_si32(n);
#endif
}

#define NEON_NARROW(NAME, TYPE, BITS, HIGH, ROUND)                           \
TYPE HELPER(NAME)(uint64_t x)                                              \
{                                                                          \
    return neon_pack_high(x, BITS, HIGH, ROUND);                           \
}

NEON_NARROW(neon_narrow_u8, uint64_t, 8, false, false)
NEON_NARROW(neon_narrow_u16, uint64_t, 16, false, false)
NEON_NARROW(neon_narrow_high_u8, uint32_t, 8, true, false)
NEON_NARROW(neon_narrow_high_u16, uint32_t, 16, true, false)
NEON_NARROW(neon_narrow_round_high_u8, uint32_t, 8, true, true)
NEON_NARROW(neon_narrow_round_high_u16, uint32_t, 16, true, true)
#undef NEON_NARROW
#else
/* Only the low 32-bits of output are significant. */
uint64_t HELPER(neon_narrow_u8)(uint64_t x)
{
    return (x & 0xffu) | ((x >> 8) & 0xff00u) | ((x >> 16) & 0xff0000u)
           | ((x >> 24) & 0xff000000u);
}

/* Only the low 32-bits of output are significant. */
uint64_t HELPER(neon_narrow_u16)(uint64_t x)
{
    return (x & 0xffffu) | ((x >> 16) & 0xffff0000u);
}

uint32_t HELPER(neon_narrow_high_u8)(uint64_t x)
{
    return ((x >> 8) & 0xff) | ((x >> 16) & 0xff00)
            | ((x >> 24) & 0xff0000) | ((x >> 32) & 0xff000000);
}

uint32_t HELPER(neon_narrow_high_u16)(uint64_t x)
{
    return ((x >> 16) & 0xffff) | ((x >> 32) & 0xffff0000);
}

uint32_t HELPER(neon_narrow_round_high_u8)(uint64_t x)
{
    x &= 0xff80ff80ff80ff80ull;
    x += 0x0080008000800080ull;
    return ((x >> 8) & 0xff) | ((x >> 16) & 0xff00)
            | ((x >> 24) & 0xff0000) | ((x >> 32) & 0xff000000);
}

uint32_t HELPER(neon_narrow_round_high_u16)(uint64_t x)
{
    x &= 0xffff8000ffff8000ull;
    x += 0x0000800000008000ull;
    return ((x >> 16) & 0xffff) | ((x >> 32) & 0xffff0000);
}
#endif

/* Only the low 32 bits of the result are significant. */
static inline uint64_t QEMU_ALWAYS_INLINE
neon_narrow_sat8(CPUARMState *env, uint64_t x, bool src_signed, bool dst_signed)
{
    /*
     * For unsigned output, bits 15:8 must be zero even for signed input.
     * For signed output, bits 15:8 must all be copies of bit 7.
     */
    uint64_t overflow = dst_signed ? x ^ (x << 1) : x;

    if (overflow & 0xff00ff00ff00ff00ull) {
        SET_QC();
    }

#if defined(__x86_64__) && defined(__SSE2__)
    __m128i v = _mm_cvtsi64_si128(x);

    if (!src_signed) {
        /* PACKUSWB interprets its input as signed. Clamp before packing. */
        v = _mm_sub_epi16(v, _mm_subs_epu16(v, _mm_set1_epi16(255)));
    }
    v = dst_signed ? _mm_packs_epi16(v, v) : _mm_packus_epi16(v, v);
    return (uint32_t)_mm_cvtsi128_si32(v);
#elif defined(HAVE_A64_NEON)
    uint16x4_t v = vcreate_u16(x);
    uint8x8_t bytes;

    if (src_signed) {
        int16x4_t s = vreinterpret_s16_u16(v);

        s = vmax_s16(s, vdup_n_s16(dst_signed ? INT8_MIN : 0));
        s = vmin_s16(s, vdup_n_s16(dst_signed ? INT8_MAX : UINT8_MAX));
        v = vreinterpret_u16_s16(s);
    } else {
        v = vmin_u16(v, vdup_n_u16(UINT8_MAX));
    }
    bytes = vreinterpret_u8_u16(v);
    return vget_lane_u32(vreinterpret_u32_u8(vuzp1_u8(bytes, bytes)), 0);
#else
    uint32_t result = 0;

    for (int i = 0; i < 4; i++) {
        int v = src_signed ? (int16_t)x : (uint16_t)x;
        uint8_t byte = dst_signed ? do_ssat_b(v) : do_usat_b(v);

        result |= (uint32_t)byte << (i * 8);
        x >>= 16;
    }
    return result;
#endif
}

uint64_t HELPER(neon_unarrow_sat8)(CPUARMState *env, uint64_t x)
{
    return neon_narrow_sat8(env, x, true, false);
}

uint64_t HELPER(neon_narrow_sat_u8)(CPUARMState *env, uint64_t x)
{
    return neon_narrow_sat8(env, x, false, false);
}

uint64_t HELPER(neon_narrow_sat_s8)(CPUARMState *env, uint64_t x)
{
    return neon_narrow_sat8(env, x, true, true);
}

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline uint64_t QEMU_ALWAYS_INLINE
neon_narrow_sat16(CPUARMState *env, uint64_t x, bool src_signed, bool dst_signed)
{
    uint64_t overflow = dst_signed ? x ^ (x << 1) : x;

    if (overflow & 0xffff0000ffff0000ull) {
        SET_QC();
    }

#ifdef HAVE_A64_NEON
    uint32x4_t v = vcombine_u32(vcreate_u32(x), vdup_n_u32(0));
    uint16x4_t r;

    if (src_signed) {
        r = dst_signed ? (uint16x4_t)vqmovn_s32((int32x4_t)v)
                       : vqmovun_s32((int32x4_t)v);
    } else {
        r = vqmovn_u32(v);
    }
    return vget_lane_u32((uint32x2_t)r, 0);
#else
    __m128i v = _mm_cvtsi64_si128(x);

    if (dst_signed) {
        v = _mm_packs_epi32(v, v);
    } else {
#ifdef __SSE4_1__
        if (!src_signed) {
            v = _mm_min_epu32(v, _mm_set1_epi32(UINT16_MAX));
        }
        v = _mm_packus_epi32(v, v);
#else
        /* Clamp before selecting the low word of each dword. */
        __m128i neg = _mm_srai_epi32(v, 31);
        __m128i high = _mm_cmpgt_epi32(v, _mm_set1_epi32(UINT16_MAX));

        v |= high;
        v = src_signed ? _mm_andnot_si128(neg, v) : _mm_or_si128(v, neg);
        v = _mm_shufflelo_epi16(v, _MM_SHUFFLE(0, 0, 2, 0));
#endif
    }
    return (uint32_t)_mm_cvtsi128_si32(v);
#endif
}

uint64_t HELPER(neon_unarrow_sat16)(CPUARMState *env, uint64_t x)
{
    return neon_narrow_sat16(env, x, true, false);
}

uint64_t HELPER(neon_narrow_sat_u16)(CPUARMState *env, uint64_t x)
{
    return neon_narrow_sat16(env, x, false, false);
}

uint64_t HELPER(neon_narrow_sat_s16)(CPUARMState *env, uint64_t x)
{
    return neon_narrow_sat16(env, x, true, true);
}
#else
/* Only the low 32-bits of output are significant. */
uint64_t HELPER(neon_unarrow_sat16)(CPUARMState *env, uint64_t x)
{
    uint32_t high;
    uint32_t low;
    low = x;
    if (low & 0x80000000) {
        low = 0;
        SET_QC();
    } else if (low > 0xffff) {
        low = 0xffff;
        SET_QC();
    }
    high = x >> 32;
    if (high & 0x80000000) {
        high = 0;
        SET_QC();
    } else if (high > 0xffff) {
        high = 0xffff;
        SET_QC();
    }
    return deposit32(low, 16, 16, high);
}

/* Only the low 32-bits of output are significant. */
uint64_t HELPER(neon_narrow_sat_u16)(CPUARMState *env, uint64_t x)
{
    uint32_t high;
    uint32_t low;
    low = x;
    if (low > 0xffff) {
        low = 0xffff;
        SET_QC();
    }
    high = x >> 32;
    if (high > 0xffff) {
        high = 0xffff;
        SET_QC();
    }
    return deposit32(low, 16, 16, high);
}

/* Only the low 32-bits of output are significant. */
uint64_t HELPER(neon_narrow_sat_s16)(CPUARMState *env, uint64_t x)
{
    int32_t low;
    int32_t high;
    low = x;
    if (low != (int16_t)low) {
        low = (low >> 31) ^ 0x7fff;
        SET_QC();
    }
    high = x >> 32;
    if (high != (int16_t)high) {
        high = (high >> 31) ^ 0x7fff;
        SET_QC();
    }
    return deposit32(low, 16, 16, high);
}
#endif

/*
 * The 64-to-32 helpers receive a single lane. Signed output fits iff
 * sign-extending bit 31 reproduces x. Both unsigned destinations require
 * zero in the upper word, including for signed-to-unsigned conversion.
 */
static inline uint32_t QEMU_ALWAYS_INLINE
neon_narrow_sat32(CPUARMState *env, uint64_t x, bool src_signed, bool dst_signed)
{
    bool sat = dst_signed ? (int64_t)x != (int32_t)x : x > UINT32_MAX;

    if (sat) {
        SET_QC();
#ifndef HAVE_A64_NEON
        uint32_t sign = src_signed ? (int64_t)x >> 63 : 0;

        return sign ^ (dst_signed ? INT32_MAX : UINT32_MAX);
#endif
    }
#ifdef HAVE_A64_NEON
    if (dst_signed) {
        return vqmovnd_s64(x);
    }
    return src_signed ? vqmovund_s64(x) : vqmovnd_u64(x);
#else
    return x;
#endif
}

uint64_t HELPER(neon_unarrow_sat32)(CPUARMState *env, uint64_t x)
{
    return neon_narrow_sat32(env, x, true, false);
}

uint64_t HELPER(neon_narrow_sat_u32)(CPUARMState *env, uint64_t x)
{
    return neon_narrow_sat32(env, x, false, false);
}

uint64_t HELPER(neon_narrow_sat_s32)(CPUARMState *env, uint64_t x)
{
    return neon_narrow_sat32(env, x, true, true);
}

uint64_t HELPER(neon_widen_u8)(uint32_t x)
{
    uint64_t tmp;
    uint64_t ret;
    ret = (uint8_t)x;
    tmp = (uint8_t)(x >> 8);
    ret |= tmp << 16;
    tmp = (uint8_t)(x >> 16);
    ret |= tmp << 32;
    tmp = (uint8_t)(x >> 24);
    ret |= tmp << 48;
    return ret;
}

uint64_t HELPER(neon_widen_s8)(uint32_t x)
{
    uint64_t tmp;
    uint64_t ret;
    ret = (uint16_t)(int8_t)x;
    tmp = (uint16_t)(int8_t)(x >> 8);
    ret |= tmp << 16;
    tmp = (uint16_t)(int8_t)(x >> 16);
    ret |= tmp << 32;
    tmp = (uint16_t)(int8_t)(x >> 24);
    ret |= tmp << 48;
    return ret;
}

uint64_t HELPER(neon_widen_u16)(uint32_t x)
{
    uint64_t high = (uint16_t)(x >> 16);
    return ((uint16_t)x) | (high << 32);
}

uint64_t HELPER(neon_widen_s16)(uint32_t x)
{
    uint64_t high = (int16_t)(x >> 16);
    return ((uint32_t)(int16_t)x) | (high << 32);
}

/* Pairwise long add: add pairs of adjacent elements into
 * double-width elements in the result (eg _s8 is an 8x8->16 op)
 */
uint64_t HELPER(neon_addlp_s8)(uint64_t a)
{
#ifdef HAVE_A64_NEON
    return vget_lane_u64((uint64x1_t)vpaddl_s8(vcreate_s8(a)), 0);
#elif defined(HAVE_X86_SSE2)
    __m128i n = _mm_cvtsi64_si128(a);
    __m128i lo = _mm_srai_epi16(_mm_slli_epi16(n, 8), 8);

    return _mm_cvtsi128_si64(_mm_add_epi16(lo, _mm_srai_epi16(n, 8)));
#else
    uint64_t nsignmask = 0x0080008000800080ULL;
    uint64_t wsignmask = 0x8000800080008000ULL;
    uint64_t elementmask = 0x00ff00ff00ff00ffULL;
    uint64_t tmp1, tmp2;
    uint64_t res, signres;

    /* Extract odd elements, sign extend each to a 16 bit field */
    tmp1 = a & elementmask;
    tmp1 ^= nsignmask;
    tmp1 |= wsignmask;
    tmp1 = (tmp1 - nsignmask) ^ wsignmask;
    /* Ditto for the even elements */
    tmp2 = (a >> 8) & elementmask;
    tmp2 ^= nsignmask;
    tmp2 |= wsignmask;
    tmp2 = (tmp2 - nsignmask) ^ wsignmask;

    /* calculate the result by summing bits 0..14, 16..22, etc,
     * and then adjusting the sign bits 15, 23, etc manually.
     * This ensures the addition can't overflow the 16 bit field.
     */
    signres = (tmp1 ^ tmp2) & wsignmask;
    res = (tmp1 & ~wsignmask) + (tmp2 & ~wsignmask);
    res ^= signres;

    return res;
#endif
}

uint64_t HELPER(neon_addlp_s16)(uint64_t a)
{
#ifdef HAVE_A64_NEON
    return vget_lane_u64((uint64x1_t)vpaddl_s16(vcreate_s16(a)), 0);
#elif defined(HAVE_X86_SSE2)
    __m128i n = _mm_cvtsi64_si128(a);

    return _mm_cvtsi128_si64(_mm_madd_epi16(n, _mm_set1_epi16(1)));
#else
    int32_t reslo, reshi;

    reslo = (int32_t)(int16_t)a + (int32_t)(int16_t)(a >> 16);
    reshi = (int32_t)(int16_t)(a >> 32) + (int32_t)(int16_t)(a >> 48);

    return (uint32_t)reslo | (((uint64_t)reshi) << 32);
#endif
}

uint64_t HELPER(neon_addl_saturate_s32)(CPUARMState *env, uint64_t a, uint64_t b)
{
#ifdef HAVE_A64_NEON
    const uint64_t mask = 0x7fffffff7fffffffULL;
    uint64_t sum = (a & mask) + (b & mask);

    /* Equal sign bits cancel in the sum. Mask them before adding so
     * carry from the low word cannot propagate to the high word. */
    uint64_t sat = (a ^ sum) & ~(a ^ b) & ~mask;

    env->vfp.qc[0] = sat ? 1 : env->vfp.qc[0];
    return vget_lane_u64((uint64x1_t)vqadd_s32(vcreate_s32(a),
                                               vcreate_s32(b)), 0);
#elif defined(HAVE_X86_SSE2)
    __m128i x = _mm_cvtsi64_si128(a);
    __m128i y = _mm_cvtsi64_si128(b);
    __m128i r = _mm_add_epi32(x, y);
    __m128i sat = _mm_srai_epi32((x ^ r) & (y ^ r), 31);
    __m128i limit = _mm_srai_epi32(x, 31) ^ _mm_set1_epi32(INT32_MAX);

    if (_mm_movemask_epi8(sat)) {
        SET_QC();
    }
    return _mm_cvtsi128_si64((limit & sat) | _mm_andnot_si128(sat, r));
#else
    uint32_t x, y;
    uint32_t low, high;

    x = a;
    y = b;
    low = x + y;
    if (((low ^ x) & SIGNBIT) && !((x ^ y) & SIGNBIT)) {
        SET_QC();
        low = ((int32_t)x >> 31) ^ ~SIGNBIT;
    }
    x = a >> 32;
    y = b >> 32;
    high = x + y;
    if (((high ^ x) & SIGNBIT) && !((x ^ y) & SIGNBIT)) {
        SET_QC();
        high = ((int32_t)x >> 31) ^ ~SIGNBIT;
    }
    return low | ((uint64_t)high << 32);
#endif
}

uint64_t HELPER(neon_addl_saturate_s64)(CPUARMState *env, uint64_t a, uint64_t b)
{
    uint64_t result;

    result = a + b;
    if (((result ^ a) & SIGNBIT64) && !((a ^ b) & SIGNBIT64)) {
        SET_QC();
        result = ((int64_t)a >> 63) ^ ~SIGNBIT64;
    }
    return result;
}

/* We have to do the arithmetic in a larger type than
 * the input type, because for example with a signed 32 bit
 * op the absolute difference can overflow a signed 32 bit value.
 */
#define DO_ABD(dest, x, y, intype, arithtype) do {            \
    arithtype tmp_x = (intype)(x);                            \
    arithtype tmp_y = (intype)(y);                            \
    dest = ((tmp_x > tmp_y) ? tmp_x - tmp_y : tmp_y - tmp_x); \
    } while(0)

uint64_t HELPER(neon_abdl_u16)(uint32_t a, uint32_t b)
{
    uint64_t tmp;
    uint64_t result;
    DO_ABD(result, a, b, uint8_t, uint32_t);
    DO_ABD(tmp, a >> 8, b >> 8, uint8_t, uint32_t);
    result |= tmp << 16;
    DO_ABD(tmp, a >> 16, b >> 16, uint8_t, uint32_t);
    result |= tmp << 32;
    DO_ABD(tmp, a >> 24, b >> 24, uint8_t, uint32_t);
    result |= tmp << 48;
    return result;
}

uint64_t HELPER(neon_abdl_s16)(uint32_t a, uint32_t b)
{
    uint64_t tmp;
    uint64_t result;
    DO_ABD(result, a, b, int8_t, int32_t);
    DO_ABD(tmp, a >> 8, b >> 8, int8_t, int32_t);
    result |= tmp << 16;
    DO_ABD(tmp, a >> 16, b >> 16, int8_t, int32_t);
    result |= tmp << 32;
    DO_ABD(tmp, a >> 24, b >> 24, int8_t, int32_t);
    result |= tmp << 48;
    return result;
}

uint64_t HELPER(neon_abdl_u32)(uint32_t a, uint32_t b)
{
    uint64_t tmp;
    uint64_t result;
    DO_ABD(result, a, b, uint16_t, uint32_t);
    DO_ABD(tmp, a >> 16, b >> 16, uint16_t, uint32_t);
    return result | (tmp << 32);
}

uint64_t HELPER(neon_abdl_s32)(uint32_t a, uint32_t b)
{
    uint64_t tmp;
    uint64_t result;
    DO_ABD(result, a, b, int16_t, int32_t);
    DO_ABD(tmp, a >> 16, b >> 16, int16_t, int32_t);
    return result | (tmp << 32);
}

uint64_t HELPER(neon_abdl_u64)(uint32_t a, uint32_t b)
{
    uint64_t result;
    DO_ABD(result, a, b, uint32_t, uint64_t);
    return result;
}

uint64_t HELPER(neon_abdl_s64)(uint32_t a, uint32_t b)
{
    uint64_t result;
    DO_ABD(result, a, b, int32_t, int64_t);
    return result;
}
#undef DO_ABD

/* Widening multiply. Named type is the source type.  */
#define DO_MULL(dest, x, y, type1, type2) do { \
    type1 tmp_x = x; \
    type1 tmp_y = y; \
    dest = (type2)((type2)tmp_x * (type2)tmp_y); \
    } while(0)

uint64_t HELPER(neon_mull_u8)(uint32_t a, uint32_t b)
{
    uint64_t tmp;
    uint64_t result;

    DO_MULL(result, a, b, uint8_t, uint16_t);
    DO_MULL(tmp, a >> 8, b >> 8, uint8_t, uint16_t);
    result |= tmp << 16;
    DO_MULL(tmp, a >> 16, b >> 16, uint8_t, uint16_t);
    result |= tmp << 32;
    DO_MULL(tmp, a >> 24, b >> 24, uint8_t, uint16_t);
    result |= tmp << 48;
    return result;
}

uint64_t HELPER(neon_mull_s8)(uint32_t a, uint32_t b)
{
    uint64_t tmp;
    uint64_t result;

    DO_MULL(result, a, b, int8_t, uint16_t);
    DO_MULL(tmp, a >> 8, b >> 8, int8_t, uint16_t);
    result |= tmp << 16;
    DO_MULL(tmp, a >> 16, b >> 16, int8_t, uint16_t);
    result |= tmp << 32;
    DO_MULL(tmp, a >> 24, b >> 24, int8_t, uint16_t);
    result |= tmp << 48;
    return result;
}

uint64_t HELPER(neon_mull_u16)(uint32_t a, uint32_t b)
{
    uint64_t tmp;
    uint64_t result;

    DO_MULL(result, a, b, uint16_t, uint32_t);
    DO_MULL(tmp, a >> 16, b >> 16, uint16_t, uint32_t);
    return result | (tmp << 32);
}

uint64_t HELPER(neon_mull_s16)(uint32_t a, uint32_t b)
{
    uint64_t tmp;
    uint64_t result;

    DO_MULL(result, a, b, int16_t, uint32_t);
    DO_MULL(tmp, a >> 16, b >> 16, int16_t, uint32_t);
    return result | (tmp << 32);
}

uint64_t HELPER(neon_negl_u16)(uint64_t x)
{
    uint16_t tmp;
    uint64_t result;
    result = (uint16_t)-x;
    tmp = -(x >> 16);
    result |= (uint64_t)tmp << 16;
    tmp = -(x >> 32);
    result |= (uint64_t)tmp << 32;
    tmp = -(x >> 48);
    result |= (uint64_t)tmp << 48;
    return result;
}

uint64_t HELPER(neon_negl_u32)(uint64_t x)
{
    uint32_t low = -x;
    uint32_t high = -(x >> 32);
    return low | ((uint64_t)high << 32);
}

/* Saturating sign manipulation.  */
#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline uint32_t QEMU_ALWAYS_INLINE
neon_qsign(CPUARMState *env, uint32_t x, int bits, bool abs)
{
#ifdef HAVE_A64_NEON
    uint32x2_t sat, r;

    if (bits == 8) {
        int8x8_t v = vcreate_s8(x);

        sat = (uint32x2_t)vceq_s8(v, vdup_n_s8(INT8_MIN));
        r = (uint32x2_t)(abs ? vabs_s8(v) : vneg_s8(v));
    } else {
        int16x4_t v = vcreate_s16(x);

        sat = (uint32x2_t)vceq_s16(v, vdup_n_s16(INT16_MIN));
        r = (uint32x2_t)(abs ? vabs_s16(v) : vneg_s16(v));
    }
    if (vget_lane_u32(sat, 0)) {
        SET_QC();
    }
    return vget_lane_u32(r ^ sat, 0);
#else
    __m128i v = _mm_cvtsi32_si128(x);
    __m128i z = _mm_setzero_si128();
    __m128i sat, r;

    if (bits == 8) {
        sat = _mm_cmpeq_epi8(v, _mm_set1_epi8(INT8_MIN));
        r = _mm_subs_epi8(z, v);
        if (abs) {
            __m128i neg = _mm_cmpgt_epi8(z, v);

            r = (r & neg) | _mm_andnot_si128(neg, v);
        }
    } else {
        sat = _mm_cmpeq_epi16(v, _mm_set1_epi16(INT16_MIN));
        r = _mm_subs_epi16(z, v);
        if (abs) {
            r = _mm_max_epi16(r, v);
        }
    }
    if (_mm_movemask_epi8(sat)) {
        SET_QC();
    }
    return _mm_cvtsi128_si32(r);
#endif
}

#define NEON_QSIGN(NAME, BITS, ABS)                                        \
uint32_t HELPER(NAME)(CPUARMState *env, uint32_t x)                        \
{                                                                          \
    return neon_qsign(env, x, BITS, ABS);                                  \
}

NEON_QSIGN(neon_qabs_s8, 8, true)
NEON_QSIGN(neon_qabs_s16, 16, true)
NEON_QSIGN(neon_qneg_s8, 8, false)
NEON_QSIGN(neon_qneg_s16, 16, false)
#undef NEON_QSIGN
#else
/* ??? Make these use NEON_VOP1 */
#define DO_QABS8(x) do { \
    if (x == (int8_t)0x80) { \
        x = 0x7f; \
        SET_QC(); \
    } else if (x < 0) { \
        x = -x; \
    }} while (0)
uint32_t HELPER(neon_qabs_s8)(CPUARMState *env, uint32_t x)
{
    neon_s8 vec;
    NEON_UNPACK(neon_s8, vec, x);
    DO_QABS8(vec.v1);
    DO_QABS8(vec.v2);
    DO_QABS8(vec.v3);
    DO_QABS8(vec.v4);
    NEON_PACK(neon_s8, x, vec);
    return x;
}
#undef DO_QABS8

#define DO_QNEG8(x) do { \
    if (x == (int8_t)0x80) { \
        x = 0x7f; \
        SET_QC(); \
    } else { \
        x = -x; \
    }} while (0)
uint32_t HELPER(neon_qneg_s8)(CPUARMState *env, uint32_t x)
{
    neon_s8 vec;
    NEON_UNPACK(neon_s8, vec, x);
    DO_QNEG8(vec.v1);
    DO_QNEG8(vec.v2);
    DO_QNEG8(vec.v3);
    DO_QNEG8(vec.v4);
    NEON_PACK(neon_s8, x, vec);
    return x;
}
#undef DO_QNEG8

#define DO_QABS16(x) do { \
    if (x == (int16_t)0x8000) { \
        x = 0x7fff; \
        SET_QC(); \
    } else if (x < 0) { \
        x = -x; \
    }} while (0)
uint32_t HELPER(neon_qabs_s16)(CPUARMState *env, uint32_t x)
{
    neon_s16 vec;
    NEON_UNPACK(neon_s16, vec, x);
    DO_QABS16(vec.v1);
    DO_QABS16(vec.v2);
    NEON_PACK(neon_s16, x, vec);
    return x;
}
#undef DO_QABS16

#define DO_QNEG16(x) do { \
    if (x == (int16_t)0x8000) { \
        x = 0x7fff; \
        SET_QC(); \
    } else { \
        x = -x; \
    }} while (0)
uint32_t HELPER(neon_qneg_s16)(CPUARMState *env, uint32_t x)
{
    neon_s16 vec;
    NEON_UNPACK(neon_s16, vec, x);
    DO_QNEG16(vec.v1);
    DO_QNEG16(vec.v2);
    NEON_PACK(neon_s16, x, vec);
    return x;
}
#undef DO_QNEG16
#endif

uint32_t HELPER(neon_qabs_s32)(CPUARMState *env, uint32_t x)
{
    if (x == SIGNBIT) {
        SET_QC();
        x = ~SIGNBIT;
    } else if ((int32_t)x < 0) {
        x = -x;
    }
    return x;
}

uint32_t HELPER(neon_qneg_s32)(CPUARMState *env, uint32_t x)
{
    if (x == SIGNBIT) {
        SET_QC();
        x = ~SIGNBIT;
    } else {
        x = -x;
    }
    return x;
}

uint64_t HELPER(neon_qabs_s64)(CPUARMState *env, uint64_t x)
{
    if (x == SIGNBIT64) {
        SET_QC();
        x = ~SIGNBIT64;
    } else if ((int64_t)x < 0) {
        x = -x;
    }
    return x;
}

uint64_t HELPER(neon_qneg_s64)(CPUARMState *env, uint64_t x)
{
    if (x == SIGNBIT64) {
        SET_QC();
        x = ~SIGNBIT64;
    } else {
        x = -x;
    }
    return x;
}

/* NEON Float helpers.  */

/* Floating point comparisons produce an integer result.
 * Note that EQ doesn't signal InvalidOp for QNaNs but GE and GT do.
 * Softfloat routines return 0/1, which we convert to the 0/-1 Neon requires.
 */
uint32_t HELPER(neon_ceq_f32)(uint32_t a, uint32_t b, float_status *fpst)
{
    return -float32_eq_quiet(make_float32(a), make_float32(b), fpst);
}

uint32_t HELPER(neon_cge_f32)(uint32_t a, uint32_t b, float_status *fpst)
{
    return -float32_le(make_float32(b), make_float32(a), fpst);
}

uint32_t HELPER(neon_cgt_f32)(uint32_t a, uint32_t b, float_status *fpst)
{
    return -float32_lt(make_float32(b), make_float32(a), fpst);
}

uint32_t HELPER(neon_acge_f32)(uint32_t a, uint32_t b, float_status *fpst)
{
    float32 f0 = float32_abs(make_float32(a));
    float32 f1 = float32_abs(make_float32(b));
    return -float32_le(f1, f0, fpst);
}

uint32_t HELPER(neon_acgt_f32)(uint32_t a, uint32_t b, float_status *fpst)
{
    float32 f0 = float32_abs(make_float32(a));
    float32 f1 = float32_abs(make_float32(b));
    return -float32_lt(f1, f0, fpst);
}

uint64_t HELPER(neon_acge_f64)(uint64_t a, uint64_t b, float_status *fpst)
{
    float64 f0 = float64_abs(make_float64(a));
    float64 f1 = float64_abs(make_float64(b));
    return -float64_le(f1, f0, fpst);
}

uint64_t HELPER(neon_acgt_f64)(uint64_t a, uint64_t b, float_status *fpst)
{
    float64 f0 = float64_abs(make_float64(a));
    float64 f1 = float64_abs(make_float64(b));
    return -float64_lt(f1, f0, fpst);
}

#define ELEM(V, N, SIZE) (((V) >> ((N) * (SIZE))) & ((1ull << (SIZE)) - 1))

void HELPER(neon_qunzip8)(void *vd, void *vm)
{
    uint64_t *rd = vd, *rm = vm;
    uint64_t zd0 = rd[0], zd1 = rd[1];
    uint64_t zm0 = rm[0], zm1 = rm[1];

    uint64_t d0 = ELEM(zd0, 0, 8) | (ELEM(zd0, 2, 8) << 8)
        | (ELEM(zd0, 4, 8) << 16) | (ELEM(zd0, 6, 8) << 24)
        | (ELEM(zd1, 0, 8) << 32) | (ELEM(zd1, 2, 8) << 40)
        | (ELEM(zd1, 4, 8) << 48) | (ELEM(zd1, 6, 8) << 56);
    uint64_t d1 = ELEM(zm0, 0, 8) | (ELEM(zm0, 2, 8) << 8)
        | (ELEM(zm0, 4, 8) << 16) | (ELEM(zm0, 6, 8) << 24)
        | (ELEM(zm1, 0, 8) << 32) | (ELEM(zm1, 2, 8) << 40)
        | (ELEM(zm1, 4, 8) << 48) | (ELEM(zm1, 6, 8) << 56);
    uint64_t m0 = ELEM(zd0, 1, 8) | (ELEM(zd0, 3, 8) << 8)
        | (ELEM(zd0, 5, 8) << 16) | (ELEM(zd0, 7, 8) << 24)
        | (ELEM(zd1, 1, 8) << 32) | (ELEM(zd1, 3, 8) << 40)
        | (ELEM(zd1, 5, 8) << 48) | (ELEM(zd1, 7, 8) << 56);
    uint64_t m1 = ELEM(zm0, 1, 8) | (ELEM(zm0, 3, 8) << 8)
        | (ELEM(zm0, 5, 8) << 16) | (ELEM(zm0, 7, 8) << 24)
        | (ELEM(zm1, 1, 8) << 32) | (ELEM(zm1, 3, 8) << 40)
        | (ELEM(zm1, 5, 8) << 48) | (ELEM(zm1, 7, 8) << 56);

    rm[0] = m0;
    rm[1] = m1;
    rd[0] = d0;
    rd[1] = d1;
}

void HELPER(neon_qunzip16)(void *vd, void *vm)
{
    uint64_t *rd = vd, *rm = vm;
    uint64_t zd0 = rd[0], zd1 = rd[1];
    uint64_t zm0 = rm[0], zm1 = rm[1];

    uint64_t d0 = ELEM(zd0, 0, 16) | (ELEM(zd0, 2, 16) << 16)
        | (ELEM(zd1, 0, 16) << 32) | (ELEM(zd1, 2, 16) << 48);
    uint64_t d1 = ELEM(zm0, 0, 16) | (ELEM(zm0, 2, 16) << 16)
        | (ELEM(zm1, 0, 16) << 32) | (ELEM(zm1, 2, 16) << 48);
    uint64_t m0 = ELEM(zd0, 1, 16) | (ELEM(zd0, 3, 16) << 16)
        | (ELEM(zd1, 1, 16) << 32) | (ELEM(zd1, 3, 16) << 48);
    uint64_t m1 = ELEM(zm0, 1, 16) | (ELEM(zm0, 3, 16) << 16)
        | (ELEM(zm1, 1, 16) << 32) | (ELEM(zm1, 3, 16) << 48);

    rm[0] = m0;
    rm[1] = m1;
    rd[0] = d0;
    rd[1] = d1;
}

void HELPER(neon_qunzip32)(void *vd, void *vm)
{
    uint64_t *rd = vd, *rm = vm;
    uint64_t zd0 = rd[0], zd1 = rd[1];
    uint64_t zm0 = rm[0], zm1 = rm[1];

    uint64_t d0 = ELEM(zd0, 0, 32) | (ELEM(zd1, 0, 32) << 32);
    uint64_t d1 = ELEM(zm0, 0, 32) | (ELEM(zm1, 0, 32) << 32);
    uint64_t m0 = ELEM(zd0, 1, 32) | (ELEM(zd1, 1, 32) << 32);
    uint64_t m1 = ELEM(zm0, 1, 32) | (ELEM(zm1, 1, 32) << 32);

    rm[0] = m0;
    rm[1] = m1;
    rd[0] = d0;
    rd[1] = d1;
}

void HELPER(neon_unzip8)(void *vd, void *vm)
{
    uint64_t *rd = vd, *rm = vm;
    uint64_t zd = rd[0], zm = rm[0];

    uint64_t d0 = ELEM(zd, 0, 8) | (ELEM(zd, 2, 8) << 8)
        | (ELEM(zd, 4, 8) << 16) | (ELEM(zd, 6, 8) << 24)
        | (ELEM(zm, 0, 8) << 32) | (ELEM(zm, 2, 8) << 40)
        | (ELEM(zm, 4, 8) << 48) | (ELEM(zm, 6, 8) << 56);
    uint64_t m0 = ELEM(zd, 1, 8) | (ELEM(zd, 3, 8) << 8)
        | (ELEM(zd, 5, 8) << 16) | (ELEM(zd, 7, 8) << 24)
        | (ELEM(zm, 1, 8) << 32) | (ELEM(zm, 3, 8) << 40)
        | (ELEM(zm, 5, 8) << 48) | (ELEM(zm, 7, 8) << 56);

    rm[0] = m0;
    rd[0] = d0;
}

void HELPER(neon_unzip16)(void *vd, void *vm)
{
    uint64_t *rd = vd, *rm = vm;
    uint64_t zd = rd[0], zm = rm[0];

    uint64_t d0 = ELEM(zd, 0, 16) | (ELEM(zd, 2, 16) << 16)
        | (ELEM(zm, 0, 16) << 32) | (ELEM(zm, 2, 16) << 48);
    uint64_t m0 = ELEM(zd, 1, 16) | (ELEM(zd, 3, 16) << 16)
        | (ELEM(zm, 1, 16) << 32) | (ELEM(zm, 3, 16) << 48);

    rm[0] = m0;
    rd[0] = d0;
}

void HELPER(neon_qzip8)(void *vd, void *vm)
{
    uint64_t *rd = vd, *rm = vm;
    uint64_t zd0 = rd[0], zd1 = rd[1];
    uint64_t zm0 = rm[0], zm1 = rm[1];

    uint64_t d0 = ELEM(zd0, 0, 8) | (ELEM(zm0, 0, 8) << 8)
        | (ELEM(zd0, 1, 8) << 16) | (ELEM(zm0, 1, 8) << 24)
        | (ELEM(zd0, 2, 8) << 32) | (ELEM(zm0, 2, 8) << 40)
        | (ELEM(zd0, 3, 8) << 48) | (ELEM(zm0, 3, 8) << 56);
    uint64_t d1 = ELEM(zd0, 4, 8) | (ELEM(zm0, 4, 8) << 8)
        | (ELEM(zd0, 5, 8) << 16) | (ELEM(zm0, 5, 8) << 24)
        | (ELEM(zd0, 6, 8) << 32) | (ELEM(zm0, 6, 8) << 40)
        | (ELEM(zd0, 7, 8) << 48) | (ELEM(zm0, 7, 8) << 56);
    uint64_t m0 = ELEM(zd1, 0, 8) | (ELEM(zm1, 0, 8) << 8)
        | (ELEM(zd1, 1, 8) << 16) | (ELEM(zm1, 1, 8) << 24)
        | (ELEM(zd1, 2, 8) << 32) | (ELEM(zm1, 2, 8) << 40)
        | (ELEM(zd1, 3, 8) << 48) | (ELEM(zm1, 3, 8) << 56);
    uint64_t m1 = ELEM(zd1, 4, 8) | (ELEM(zm1, 4, 8) << 8)
        | (ELEM(zd1, 5, 8) << 16) | (ELEM(zm1, 5, 8) << 24)
        | (ELEM(zd1, 6, 8) << 32) | (ELEM(zm1, 6, 8) << 40)
        | (ELEM(zd1, 7, 8) << 48) | (ELEM(zm1, 7, 8) << 56);

    rm[0] = m0;
    rm[1] = m1;
    rd[0] = d0;
    rd[1] = d1;
}

void HELPER(neon_qzip16)(void *vd, void *vm)
{
    uint64_t *rd = vd, *rm = vm;
    uint64_t zd0 = rd[0], zd1 = rd[1];
    uint64_t zm0 = rm[0], zm1 = rm[1];

    uint64_t d0 = ELEM(zd0, 0, 16) | (ELEM(zm0, 0, 16) << 16)
        | (ELEM(zd0, 1, 16) << 32) | (ELEM(zm0, 1, 16) << 48);
    uint64_t d1 = ELEM(zd0, 2, 16) | (ELEM(zm0, 2, 16) << 16)
        | (ELEM(zd0, 3, 16) << 32) | (ELEM(zm0, 3, 16) << 48);
    uint64_t m0 = ELEM(zd1, 0, 16) | (ELEM(zm1, 0, 16) << 16)
        | (ELEM(zd1, 1, 16) << 32) | (ELEM(zm1, 1, 16) << 48);
    uint64_t m1 = ELEM(zd1, 2, 16) | (ELEM(zm1, 2, 16) << 16)
        | (ELEM(zd1, 3, 16) << 32) | (ELEM(zm1, 3, 16) << 48);

    rm[0] = m0;
    rm[1] = m1;
    rd[0] = d0;
    rd[1] = d1;
}

void HELPER(neon_qzip32)(void *vd, void *vm)
{
    uint64_t *rd = vd, *rm = vm;
    uint64_t zd0 = rd[0], zd1 = rd[1];
    uint64_t zm0 = rm[0], zm1 = rm[1];

    uint64_t d0 = ELEM(zd0, 0, 32) | (ELEM(zm0, 0, 32) << 32);
    uint64_t d1 = ELEM(zd0, 1, 32) | (ELEM(zm0, 1, 32) << 32);
    uint64_t m0 = ELEM(zd1, 0, 32) | (ELEM(zm1, 0, 32) << 32);
    uint64_t m1 = ELEM(zd1, 1, 32) | (ELEM(zm1, 1, 32) << 32);

    rm[0] = m0;
    rm[1] = m1;
    rd[0] = d0;
    rd[1] = d1;
}

void HELPER(neon_zip8)(void *vd, void *vm)
{
    uint64_t *rd = vd, *rm = vm;
    uint64_t zd = rd[0], zm = rm[0];

    uint64_t d0 = ELEM(zd, 0, 8) | (ELEM(zm, 0, 8) << 8)
        | (ELEM(zd, 1, 8) << 16) | (ELEM(zm, 1, 8) << 24)
        | (ELEM(zd, 2, 8) << 32) | (ELEM(zm, 2, 8) << 40)
        | (ELEM(zd, 3, 8) << 48) | (ELEM(zm, 3, 8) << 56);
    uint64_t m0 = ELEM(zd, 4, 8) | (ELEM(zm, 4, 8) << 8)
        | (ELEM(zd, 5, 8) << 16) | (ELEM(zm, 5, 8) << 24)
        | (ELEM(zd, 6, 8) << 32) | (ELEM(zm, 6, 8) << 40)
        | (ELEM(zd, 7, 8) << 48) | (ELEM(zm, 7, 8) << 56);

    rm[0] = m0;
    rd[0] = d0;
}

void HELPER(neon_zip16)(void *vd, void *vm)
{
    uint64_t *rd = vd, *rm = vm;
    uint64_t zd = rd[0], zm = rm[0];

    uint64_t d0 = ELEM(zd, 0, 16) | (ELEM(zm, 0, 16) << 16)
        | (ELEM(zd, 1, 16) << 32) | (ELEM(zm, 1, 16) << 48);
    uint64_t m0 = ELEM(zd, 2, 16) | (ELEM(zm, 2, 16) << 16)
        | (ELEM(zd, 3, 16) << 32) | (ELEM(zm, 3, 16) << 48);

    rm[0] = m0;
    rd[0] = d0;
}
