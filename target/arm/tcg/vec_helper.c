/*
 * ARM AdvSIMD / SVE Vector Operations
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
#include "cpu.h"
#include "exec/helper-proto.h"
#include "tcg/tcg-gvec-desc.h"
#include "fpu/softfloat.h"
#include "qemu/int128.h"
#include "crypto/clmul.h"
#include "vec_internal.h"

#include "vec-f32-fast.h"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#if defined(CONFIG_LINUX) && defined(CONFIG_GETAUXVAL)
#include <sys/auxv.h>
#endif
#elif defined(__x86_64__)
#include "host/cpuinfo.h"
#include "internals.h"
#include "host-fpcr.h"
#include <immintrin.h>
#endif

/*
 * Data for expanding active predicate bits to bytes, for byte elements.
 *
 *  for (i = 0; i < 256; ++i) {
 *      unsigned long m = 0;
 *      for (j = 0; j < 8; j++) {
 *          if ((i >> j) & 1) {
 *              m |= 0xfful << (j << 3);
 *          }
 *      }
 *      printf("0x%016lx,\n", m);
 *  }
 */
const uint64_t expand_pred_b_data[256] = {
    0x0000000000000000, 0x00000000000000ff, 0x000000000000ff00,
    0x000000000000ffff, 0x0000000000ff0000, 0x0000000000ff00ff,
    0x0000000000ffff00, 0x0000000000ffffff, 0x00000000ff000000,
    0x00000000ff0000ff, 0x00000000ff00ff00, 0x00000000ff00ffff,
    0x00000000ffff0000, 0x00000000ffff00ff, 0x00000000ffffff00,
    0x00000000ffffffff, 0x000000ff00000000, 0x000000ff000000ff,
    0x000000ff0000ff00, 0x000000ff0000ffff, 0x000000ff00ff0000,
    0x000000ff00ff00ff, 0x000000ff00ffff00, 0x000000ff00ffffff,
    0x000000ffff000000, 0x000000ffff0000ff, 0x000000ffff00ff00,
    0x000000ffff00ffff, 0x000000ffffff0000, 0x000000ffffff00ff,
    0x000000ffffffff00, 0x000000ffffffffff, 0x0000ff0000000000,
    0x0000ff00000000ff, 0x0000ff000000ff00, 0x0000ff000000ffff,
    0x0000ff0000ff0000, 0x0000ff0000ff00ff, 0x0000ff0000ffff00,
    0x0000ff0000ffffff, 0x0000ff00ff000000, 0x0000ff00ff0000ff,
    0x0000ff00ff00ff00, 0x0000ff00ff00ffff, 0x0000ff00ffff0000,
    0x0000ff00ffff00ff, 0x0000ff00ffffff00, 0x0000ff00ffffffff,
    0x0000ffff00000000, 0x0000ffff000000ff, 0x0000ffff0000ff00,
    0x0000ffff0000ffff, 0x0000ffff00ff0000, 0x0000ffff00ff00ff,
    0x0000ffff00ffff00, 0x0000ffff00ffffff, 0x0000ffffff000000,
    0x0000ffffff0000ff, 0x0000ffffff00ff00, 0x0000ffffff00ffff,
    0x0000ffffffff0000, 0x0000ffffffff00ff, 0x0000ffffffffff00,
    0x0000ffffffffffff, 0x00ff000000000000, 0x00ff0000000000ff,
    0x00ff00000000ff00, 0x00ff00000000ffff, 0x00ff000000ff0000,
    0x00ff000000ff00ff, 0x00ff000000ffff00, 0x00ff000000ffffff,
    0x00ff0000ff000000, 0x00ff0000ff0000ff, 0x00ff0000ff00ff00,
    0x00ff0000ff00ffff, 0x00ff0000ffff0000, 0x00ff0000ffff00ff,
    0x00ff0000ffffff00, 0x00ff0000ffffffff, 0x00ff00ff00000000,
    0x00ff00ff000000ff, 0x00ff00ff0000ff00, 0x00ff00ff0000ffff,
    0x00ff00ff00ff0000, 0x00ff00ff00ff00ff, 0x00ff00ff00ffff00,
    0x00ff00ff00ffffff, 0x00ff00ffff000000, 0x00ff00ffff0000ff,
    0x00ff00ffff00ff00, 0x00ff00ffff00ffff, 0x00ff00ffffff0000,
    0x00ff00ffffff00ff, 0x00ff00ffffffff00, 0x00ff00ffffffffff,
    0x00ffff0000000000, 0x00ffff00000000ff, 0x00ffff000000ff00,
    0x00ffff000000ffff, 0x00ffff0000ff0000, 0x00ffff0000ff00ff,
    0x00ffff0000ffff00, 0x00ffff0000ffffff, 0x00ffff00ff000000,
    0x00ffff00ff0000ff, 0x00ffff00ff00ff00, 0x00ffff00ff00ffff,
    0x00ffff00ffff0000, 0x00ffff00ffff00ff, 0x00ffff00ffffff00,
    0x00ffff00ffffffff, 0x00ffffff00000000, 0x00ffffff000000ff,
    0x00ffffff0000ff00, 0x00ffffff0000ffff, 0x00ffffff00ff0000,
    0x00ffffff00ff00ff, 0x00ffffff00ffff00, 0x00ffffff00ffffff,
    0x00ffffffff000000, 0x00ffffffff0000ff, 0x00ffffffff00ff00,
    0x00ffffffff00ffff, 0x00ffffffffff0000, 0x00ffffffffff00ff,
    0x00ffffffffffff00, 0x00ffffffffffffff, 0xff00000000000000,
    0xff000000000000ff, 0xff0000000000ff00, 0xff0000000000ffff,
    0xff00000000ff0000, 0xff00000000ff00ff, 0xff00000000ffff00,
    0xff00000000ffffff, 0xff000000ff000000, 0xff000000ff0000ff,
    0xff000000ff00ff00, 0xff000000ff00ffff, 0xff000000ffff0000,
    0xff000000ffff00ff, 0xff000000ffffff00, 0xff000000ffffffff,
    0xff0000ff00000000, 0xff0000ff000000ff, 0xff0000ff0000ff00,
    0xff0000ff0000ffff, 0xff0000ff00ff0000, 0xff0000ff00ff00ff,
    0xff0000ff00ffff00, 0xff0000ff00ffffff, 0xff0000ffff000000,
    0xff0000ffff0000ff, 0xff0000ffff00ff00, 0xff0000ffff00ffff,
    0xff0000ffffff0000, 0xff0000ffffff00ff, 0xff0000ffffffff00,
    0xff0000ffffffffff, 0xff00ff0000000000, 0xff00ff00000000ff,
    0xff00ff000000ff00, 0xff00ff000000ffff, 0xff00ff0000ff0000,
    0xff00ff0000ff00ff, 0xff00ff0000ffff00, 0xff00ff0000ffffff,
    0xff00ff00ff000000, 0xff00ff00ff0000ff, 0xff00ff00ff00ff00,
    0xff00ff00ff00ffff, 0xff00ff00ffff0000, 0xff00ff00ffff00ff,
    0xff00ff00ffffff00, 0xff00ff00ffffffff, 0xff00ffff00000000,
    0xff00ffff000000ff, 0xff00ffff0000ff00, 0xff00ffff0000ffff,
    0xff00ffff00ff0000, 0xff00ffff00ff00ff, 0xff00ffff00ffff00,
    0xff00ffff00ffffff, 0xff00ffffff000000, 0xff00ffffff0000ff,
    0xff00ffffff00ff00, 0xff00ffffff00ffff, 0xff00ffffffff0000,
    0xff00ffffffff00ff, 0xff00ffffffffff00, 0xff00ffffffffffff,
    0xffff000000000000, 0xffff0000000000ff, 0xffff00000000ff00,
    0xffff00000000ffff, 0xffff000000ff0000, 0xffff000000ff00ff,
    0xffff000000ffff00, 0xffff000000ffffff, 0xffff0000ff000000,
    0xffff0000ff0000ff, 0xffff0000ff00ff00, 0xffff0000ff00ffff,
    0xffff0000ffff0000, 0xffff0000ffff00ff, 0xffff0000ffffff00,
    0xffff0000ffffffff, 0xffff00ff00000000, 0xffff00ff000000ff,
    0xffff00ff0000ff00, 0xffff00ff0000ffff, 0xffff00ff00ff0000,
    0xffff00ff00ff00ff, 0xffff00ff00ffff00, 0xffff00ff00ffffff,
    0xffff00ffff000000, 0xffff00ffff0000ff, 0xffff00ffff00ff00,
    0xffff00ffff00ffff, 0xffff00ffffff0000, 0xffff00ffffff00ff,
    0xffff00ffffffff00, 0xffff00ffffffffff, 0xffffff0000000000,
    0xffffff00000000ff, 0xffffff000000ff00, 0xffffff000000ffff,
    0xffffff0000ff0000, 0xffffff0000ff00ff, 0xffffff0000ffff00,
    0xffffff0000ffffff, 0xffffff00ff000000, 0xffffff00ff0000ff,
    0xffffff00ff00ff00, 0xffffff00ff00ffff, 0xffffff00ffff0000,
    0xffffff00ffff00ff, 0xffffff00ffffff00, 0xffffff00ffffffff,
    0xffffffff00000000, 0xffffffff000000ff, 0xffffffff0000ff00,
    0xffffffff0000ffff, 0xffffffff00ff0000, 0xffffffff00ff00ff,
    0xffffffff00ffff00, 0xffffffff00ffffff, 0xffffffffff000000,
    0xffffffffff0000ff, 0xffffffffff00ff00, 0xffffffffff00ffff,
    0xffffffffffff0000, 0xffffffffffff00ff, 0xffffffffffffff00,
    0xffffffffffffffff,
};

/*
 * Similarly for half-word elements.
 *  for (i = 0; i < 256; ++i) {
 *      unsigned long m = 0;
 *      if (i & 0xaa) {
 *          continue;
 *      }
 *      for (j = 0; j < 8; j += 2) {
 *          if ((i >> j) & 1) {
 *              m |= 0xfffful << (j << 3);
 *          }
 *      }
 *      printf("[0x%x] = 0x%016lx,\n", i, m);
 *  }
 */
const uint64_t expand_pred_h_data[0x55 + 1] = {
    [0x01] = 0x000000000000ffff, [0x04] = 0x00000000ffff0000,
    [0x05] = 0x00000000ffffffff, [0x10] = 0x0000ffff00000000,
    [0x11] = 0x0000ffff0000ffff, [0x14] = 0x0000ffffffff0000,
    [0x15] = 0x0000ffffffffffff, [0x40] = 0xffff000000000000,
    [0x41] = 0xffff00000000ffff, [0x44] = 0xffff0000ffff0000,
    [0x45] = 0xffff0000ffffffff, [0x50] = 0xffffffff00000000,
    [0x51] = 0xffffffff0000ffff, [0x54] = 0xffffffffffff0000,
    [0x55] = 0xffffffffffffffff,
};

/* Signed saturating rounding doubling multiply-accumulate high half, 8-bit */
int8_t do_sqrdmlah_b(int8_t src1, int8_t src2, int8_t src3,
                     bool neg, bool round)
{
    /*
     * Simplify:
     * = ((a3 << 8) + ((e1 * e2) << 1) + (round << 7)) >> 8
     * = ((a3 << 7) + (e1 * e2) + (round << 6)) >> 7
     */
    int32_t ret = (int32_t)src1 * src2;
    if (neg) {
        ret = -ret;
    }
    ret += ((int32_t)src3 << 7) + (round << 6);
    ret >>= 7;

    if (ret != (int8_t)ret) {
        ret = (ret < 0 ? INT8_MIN : INT8_MAX);
    }
    return ret;
}

void HELPER(sve2_sqrdmlah_b)(void *vd, void *vn, void *vm,
                             void *va, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    int8_t *d = vd, *n = vn, *m = vm, *a = va;

    for (i = 0; i < opr_sz; ++i) {
        d[i] = do_sqrdmlah_b(n[i], m[i], a[i], false, true);
    }
}

void HELPER(sve2_sqrdmlsh_b)(void *vd, void *vn, void *vm,
                             void *va, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    int8_t *d = vd, *n = vn, *m = vm, *a = va;

    for (i = 0; i < opr_sz; ++i) {
        d[i] = do_sqrdmlah_b(n[i], m[i], a[i], true, true);
    }
}

void HELPER(sve2_sqdmulh_b)(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    int8_t *d = vd, *n = vn, *m = vm;

    for (i = 0; i < opr_sz; ++i) {
        d[i] = do_sqrdmlah_b(n[i], m[i], 0, false, false);
    }
}

void HELPER(sve2_sqrdmulh_b)(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    int8_t *d = vd, *n = vn, *m = vm;

    for (i = 0; i < opr_sz; ++i) {
        d[i] = do_sqrdmlah_b(n[i], m[i], 0, false, true);
    }
}

/* Signed saturating rounding doubling multiply-accumulate high half, 16-bit */
int16_t do_sqrdmlah_h(int16_t src1, int16_t src2, int16_t src3,
                      bool neg, bool round, uint32_t *sat)
{
    /* Simplify similarly to do_sqrdmlah_b above.  */
    int32_t ret = (int32_t)src1 * src2;
    if (neg) {
        ret = -ret;
    }
    ret += ((int32_t)src3 << 15) + (round << 14);
    ret >>= 15;

    if (ret != (int16_t)ret) {
        *sat = 1;
        ret = (ret < 0 ? INT16_MIN : INT16_MAX);
    }
    return ret;
}

uint32_t HELPER(neon_qrdmlah_s16)(CPUARMState *env, uint32_t src1,
                                  uint32_t src2, uint32_t src3)
{
    uint32_t *sat = &env->vfp.qc[0];
    uint16_t e1 = do_sqrdmlah_h(src1, src2, src3, false, true, sat);
    uint16_t e2 = do_sqrdmlah_h(src1 >> 16, src2 >> 16, src3 >> 16,
                                false, true, sat);
    return deposit32(e1, 16, 16, e2);
}

uint32_t HELPER(neon_qrdmlsh_s16)(CPUARMState *env, uint32_t src1,
                                  uint32_t src2, uint32_t src3)
{
    uint32_t *sat = &env->vfp.qc[0];
    uint16_t e1 = do_sqrdmlah_h(src1, src2, src3, true, true, sat);
    uint16_t e2 = do_sqrdmlah_h(src1 >> 16, src2 >> 16, src3 >> 16,
                                true, true, sat);
    return deposit32(e1, 16, 16, e2);
}

/* Signed saturating rounding doubling multiply-accumulate high half, 32-bit */
int32_t do_sqrdmlah_s(int32_t src1, int32_t src2, int32_t src3,
                      bool neg, bool round, uint32_t *sat)
{
    /* Simplify similarly to do_sqrdmlah_b above.  */
    int64_t ret = (int64_t)src1 * src2;
    if (neg) {
        ret = -ret;
    }
    ret += ((int64_t)src3 << 31) + (round << 30);
    ret >>= 31;

    if (ret != (int32_t)ret) {
        *sat = 1;
        ret = (ret < 0 ? INT32_MIN : INT32_MAX);
    }
    return ret;
}

uint32_t HELPER(neon_qrdmlah_s32)(CPUARMState *env, int32_t src1,
                                  int32_t src2, int32_t src3)
{
    uint32_t *sat = &env->vfp.qc[0];
    return do_sqrdmlah_s(src1, src2, src3, false, true, sat);
}

uint32_t HELPER(neon_qrdmlsh_s32)(CPUARMState *env, int32_t src1,
                                  int32_t src2, int32_t src3)
{
    uint32_t *sat = &env->vfp.qc[0];
    return do_sqrdmlah_s(src1, src2, src3, true, true, sat);
}

/*
 * Doubling multiply high, with optional accumulation. Keep the full product
 * until after adding the accumulator and rounding bias. In particular,
 * MIN * MIN can be cancelled by a negative accumulator without setting QC.
 */
#if defined(__aarch64__) && defined(__ARM_NEON) && !HOST_BIG_ENDIAN
#define HAVE_A64_NEON
typedef uint8x16_t HostVector;

static inline HostVector load_vec(const void *p, bool half)
{
    return half ? vcombine_u8(vld1_u8(p), vdup_n_u8(0)) : vld1q_u8(p);
}

static inline void store_vec(void *p, HostVector v, bool half)
{
    if (half) {
        vst1_u8(p, vget_low_u8(v));
    } else {
        vst1q_u8(p, v);
    }
}

static inline bool any_sat(HostVector v)
{
    return vmaxvq_u8(v) != 0;
}

static inline HostVector QEMU_ALWAYS_INLINE
sqdmulh_vec(HostVector n, HostVector m, HostVector a, int bits,
            bool acc, bool sub, bool round, HostVector *qc)
{
    if (bits == 16) {
        int16x8_t x = vreinterpretq_s16_u8(n);
        int16x8_t y = vreinterpretq_s16_u8(m);
        int16x8_t r;
        uint16x8_t sat;

        if (acc) {
            int16x8_t z = vreinterpretq_s16_u8(a);
            int32x4_t lo = vshll_n_s16(vget_low_s16(z), 15);
            int32x4_t hi = vshll_high_n_s16(z, 15);

            if (sub) {
                lo = vmlsl_s16(lo, vget_low_s16(x), vget_low_s16(y));
                hi = vmlsl_high_s16(hi, x, y);
            } else {
                lo = vmlal_s16(lo, vget_low_s16(x), vget_low_s16(y));
                hi = vmlal_high_s16(hi, x, y);
            }
            r = vqrshrn_high_n_s32(vqrshrn_n_s32(lo, 15), hi, 15);
            /* A saturated value always differs from the wrapping result. */
            int16x8_t t = vrshrn_high_n_s32(vrshrn_n_s32(lo, 15), hi, 15);

            sat = veorq_u16(vreinterpretq_u16_s16(t), vreinterpretq_u16_s16(r));
        } else {
            r = round ? vqrdmulhq_s16(x, y) : vqdmulhq_s16(x, y);
            sat = vceqq_s16(vmaxq_s16(x, y), vdupq_n_s16(INT16_MIN));
        }
        *qc |= vreinterpretq_u8_u16(sat);
        return vreinterpretq_u8_s16(r);
    } else {
        int32x4_t x = vreinterpretq_s32_u8(n);
        int32x4_t y = vreinterpretq_s32_u8(m);
        int32x4_t r;
        uint32x4_t sat;

        if (acc) {
            int32x4_t z = vreinterpretq_s32_u8(a);
            int64x2_t lo = vshll_n_s32(vget_low_s32(z), 31);
            int64x2_t hi = vshll_high_n_s32(z, 31);

            if (sub) {
                lo = vmlsl_s32(lo, vget_low_s32(x), vget_low_s32(y));
                hi = vmlsl_high_s32(hi, x, y);
            } else {
                lo = vmlal_s32(lo, vget_low_s32(x), vget_low_s32(y));
                hi = vmlal_high_s32(hi, x, y);
            }
            r = vqrshrn_high_n_s64(vqrshrn_n_s64(lo, 31), hi, 31);
            int32x4_t t = vrshrn_high_n_s64(vrshrn_n_s64(lo, 31), hi, 31);

            sat = veorq_u32(vreinterpretq_u32_s32(t), vreinterpretq_u32_s32(r));
        } else {
            r = round ? vqrdmulhq_s32(x, y) : vqdmulhq_s32(x, y);
            sat = vceqq_s32(vmaxq_s32(x, y), vdupq_n_s32(INT32_MIN));
        }
        *qc |= vreinterpretq_u8_u32(sat);
        return vreinterpretq_u8_s32(r);
    }
}
#elif defined(__x86_64__) && defined(__SSE2__)
#define HAVE_X86_SSE2
typedef __m128i HostVector;

static inline HostVector load_vec(const void *p, bool half)
{
    return half ? _mm_loadl_epi64(p) : _mm_loadu_si128(p);
}

static inline void store_vec(void *p, HostVector v, bool half)
{
    if (half) {
        _mm_storel_epi64(p, v);
    } else {
        _mm_storeu_si128(p, v);
    }
}

static inline bool any_sat(HostVector v)
{
    return _mm_movemask_epi8(v) != 0;
}

static inline __m128i __attribute__((target("ssse3")))
mulhrs_h(__m128i x, __m128i y)
{
    return _mm_mulhrs_epi16(x, y);
}

static inline __m128i QEMU_ALWAYS_INLINE
sqdmulh_h(__m128i x, __m128i y, __m128i a, bool acc, bool sub, bool round,
          bool ssse3, __m128i *qc)
{
    __m128i r, sat;

    if (acc) {
        __m128i l = _mm_mullo_epi16(x, y);
        __m128i h = _mm_mulhi_epi16(x, y);
        __m128i lo = _mm_unpacklo_epi16(l, h);
        __m128i hi = _mm_unpackhi_epi16(l, h);
        __m128i bias = _mm_set1_epi16(INT16_MIN);
        __m128i al = _mm_srai_epi32(_mm_unpacklo_epi16(bias, a), 1);
        __m128i ah = _mm_srai_epi32(_mm_unpackhi_epi16(bias, a), 1);

        lo = sub ? _mm_sub_epi32(al, lo) : _mm_add_epi32(al, lo);
        hi = sub ? _mm_sub_epi32(ah, hi) : _mm_add_epi32(ah, hi);
        /* Overflow iff the two top bits of the wide sum differ. */
        *qc |= _mm_xor_si128(lo, _mm_slli_epi32(lo, 1)) &
               _mm_set1_epi32(INT32_MIN);
        *qc |= _mm_xor_si128(hi, _mm_slli_epi32(hi, 1)) &
               _mm_set1_epi32(INT32_MIN);
        return _mm_packs_epi32(_mm_srai_epi32(lo, 15), _mm_srai_epi32(hi, 15));
    }
    if (round && ssse3) {
        r = mulhrs_h(x, y);
    } else {
        __m128i hi = _mm_mulhi_epi16(x, y);
        __m128i lo = _mm_mullo_epi16(x, y);

        /* (lo + 0x4000) >> 15 without overflowing a halfword. */
        lo = round ? _mm_avg_epu16(_mm_srli_epi16(lo, 14), _mm_setzero_si128())
                   : _mm_srli_epi16(lo, 15);
        r = _mm_add_epi16(_mm_add_epi16(hi, hi), lo);
    }
    /* The most negative representable product is MIN * MAX >> 15
     * = -32767. Only the wrapped positive overflow can produce MIN. */
    sat = _mm_cmpeq_epi16(r, _mm_set1_epi16(INT16_MIN));
    *qc |= sat;
    return _mm_xor_si128(r, sat);
}

/* Extract bits [62:31] of the even and odd doublewords in lane order. */
static inline __m128i zip_high_s(__m128i e, __m128i o)
{
    return _mm_or_si128(_mm_srli_epi64(_mm_slli_epi64(e, 1), 32),
                         _mm_slli_epi64(_mm_srli_epi64(o, 31), 32));
}

static inline __m128i __attribute__((target("sse4.1")))
mul_even_s(__m128i x, __m128i y)
{
    return _mm_mul_epi32(x, y);
}

/* PMULUDQ needs a correction in the high word for each negative operand. */
static inline void QEMU_ALWAYS_INLINE
widen_mul_s(__m128i x, __m128i y, bool sse41, __m128i *even, __m128i *odd)
{
    __m128i xo = _mm_srli_epi64(x, 32);
    __m128i yo = _mm_srli_epi64(y, 32);

    if (sse41) {
        *even = mul_even_s(x, y);
        *odd = mul_even_s(xo, yo);
    } else {
        __m128i corr = _mm_add_epi32(_mm_srai_epi32(x, 31) & y,
                                     _mm_srai_epi32(y, 31) & x);

        *even = _mm_sub_epi64(_mm_mul_epu32(x, y), _mm_slli_epi64(corr, 32));
        *odd = _mm_sub_epi64(_mm_mul_epu32(xo, yo),
                             corr & _mm_set1_epi64x(-INT64_C(4294967296)));
    }
}

static inline __m128i QEMU_ALWAYS_INLINE
sqdmulh_s(__m128i x, __m128i y, __m128i a, bool acc, bool sub, bool round,
          bool sse41, __m128i *qc)
{
    __m128i bias = _mm_set1_epi64x(1 << 30);
    __m128i e, o, r, sat;

    widen_mul_s(x, y, sse41, &e, &o);
    if (acc) {
        /* Split a << 31 between the high word and bit 31. */
        __m128i high = _mm_srai_epi32(a, 1);
        __m128i low = _mm_slli_epi32(a, 31) | _mm_set1_epi32(1 << 30);
        __m128i ae = _mm_unpacklo_epi32(low, high);
        __m128i ao = _mm_unpackhi_epi32(low, high);
        __m128i tmp = _mm_unpacklo_epi64(ae, ao);

        ao = _mm_unpackhi_epi64(ae, ao);
        ae = tmp;
        e = sub ? _mm_sub_epi64(ae, e) : _mm_add_epi64(ae, e);
        o = sub ? _mm_sub_epi64(ao, o) : _mm_add_epi64(ao, o);
    } else if (round) {
        e = _mm_add_epi64(e, bias);
        o = _mm_add_epi64(o, bias);
    }
    r = zip_high_s(e, o);
    if (acc) {
        __m128i high = _mm_srli_epi64(e, 32) |
                       (o & _mm_set1_epi64x(-INT64_C(4294967296)));
        __m128i limit = _mm_xor_si128(_mm_srai_epi32(high, 31),
                                      _mm_set1_epi32(INT32_MAX));

        sat = _mm_srai_epi32(_mm_xor_si128(high, r), 31);
        r = (limit & sat) | _mm_andnot_si128(sat, r);
    } else {
        sat = _mm_cmpeq_epi32(r, _mm_set1_epi32(INT32_MIN));
        r = _mm_xor_si128(r, sat);
    }
    *qc |= sat;
    return r;
}
#endif

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline void QEMU_ALWAYS_INLINE
sqdmulh_blocks(void *vd, void *vn, void *vm, void *va, uint32_t *vq,
               intptr_t size, int bits, int idx, bool indexed,
               bool acc, bool sub, bool round, bool advanced)
{
    HostVector qc = { 0 };

    for (intptr_t i = 0; i < size; i += 16) {
        bool half = size - i == 8;
        HostVector n = load_vec(vn + i, half);
        HostVector m, a = { 0 }, r;

        if (!indexed) {
            m = load_vec(vm + i, half);
        } else if (bits == 16) {
            int16_t v = ((int16_t *)(vm + i))[H2(idx)];
#ifdef HAVE_A64_NEON
            m = vreinterpretq_u8_s16(vdupq_n_s16(v));
#else
            m = _mm_set1_epi16(v);
#endif
        } else {
            int32_t v = ((int32_t *)(vm + i))[H4(idx)];
#ifdef HAVE_A64_NEON
            m = vreinterpretq_u8_s32(vdupq_n_s32(v));
#else
            m = _mm_set1_epi32(v);
#endif
        }
        if (acc) {
            a = load_vec(va + i, half);
        }
#ifdef HAVE_A64_NEON
        r = sqdmulh_vec(n, m, a, bits, acc, sub, round, &qc);
#else
        if (bits == 16) {
            r = sqdmulh_h(n, m, a, acc, sub, round, advanced, &qc);
        } else {
            r = sqdmulh_s(n, m, a, acc, sub, round, advanced, &qc);
        }
#endif
        store_vec(vd + i, r, half);
    }
    if (vq && any_sat(qc)) {
        *vq = 1;
    }
}
#endif

static inline void QEMU_ALWAYS_INLINE
do_sqdmulh(void *vd, void *vn, void *vm, void *va, uint32_t *vq,
           uint32_t desc, int bits, bool indexed, bool sub, bool round,
           bool acc, bool simd)
{
    intptr_t size;
    int idx = indexed ? simd_data(desc) : 0;

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
    /* simd_desc(16, 16, idx) encodes OPRSZ == MAXSZ as 2. */
    if (likely(extract32(desc, 0, SIMD_DATA_SHIFT) ==
               (2 << SIMD_OPRSZ_SHIFT) + 1)) {
        sqdmulh_blocks(vd, vn, vm, va, vq, 16, bits, idx, indexed,
                       acc, sub, round, simd);
        return;
    }
    if (!vq && extract32(desc, 0, SIMD_DATA_SHIFT) ==
               (2 << SIMD_OPRSZ_SHIFT) + 3) {
        sqdmulh_blocks(vd, vn, vm, va, NULL, 32, bits, idx, indexed,
                       acc, sub, round, simd);
        return;
    }
    /* OPRSZ is either 0 for a short operation or 2 for MAXSZ == 8. */
    if (vq && (extract32(desc, 0, SIMD_DATA_SHIFT) == (2 << SIMD_OPRSZ_SHIFT) ||
               extract32(desc, SIMD_OPRSZ_SHIFT, SIMD_OPRSZ_BITS) == 0)) {
        if (bits == 32) {
            int32_t *d = vd, *n = vn, *m = vm;
            int32_t mm = indexed ? m[H4(idx)] : 0;

            /* Two lanes need only two scalar products. */
            for (int i = 0; i < 2; i++) {
                d[i] = do_sqrdmlah_s(n[i], indexed ? mm : m[i],
                                      acc ? d[i] : 0, sub, round, vq);
            }
        } else {
            sqdmulh_blocks(vd, vn, vm, va, vq, 8, bits, idx, indexed,
                           acc, sub, round, simd);
        }
        clear_tail(vd, 8, simd_maxsz(desc));
        return;
    }
    size = simd_oprsz(desc);
    sqdmulh_blocks(vd, vn, vm, va, vq, size, bits, idx, indexed,
                   acc, sub, round, simd);
#else
    uint32_t discard;
    int step;

    size = simd_oprsz(desc);
    step = indexed ? 16 : size;

    for (intptr_t i = 0; i < size; i += step) {
        int count = MIN(size - i, step) / (bits / 8);

        if (bits == 16) {
            int16_t *d = vd + i, *n = vn + i, *m = vm + i;
            int16_t mm = indexed ? m[H2(idx)] : 0;
            int16_t *a = acc ? va + i : NULL;

            for (int j = 0; j < count; j++) {
                d[j] = do_sqrdmlah_h(n[j], indexed ? mm : m[j], acc ? a[j] : 0,
                                      sub, round, vq ? vq : &discard);
            }
        } else {
            int32_t *d = vd + i, *n = vn + i, *m = vm + i;
            int32_t mm = indexed ? m[H4(idx)] : 0;
            int32_t *a = acc ? va + i : NULL;

            for (int j = 0; j < count; j++) {
                d[j] = do_sqrdmlah_s(n[j], indexed ? mm : m[j], acc ? a[j] : 0,
                                      sub, round, vq ? vq : &discard);
            }
        }
    }
#endif
    if (vq) {
        clear_tail(vd, size, simd_maxsz(desc));
    }
}

/*
 * Specialize the entire loop so a target change never crosses a vector
 * boundary. SSE2 uses split products for both element widths.
 */
#ifdef HAVE_X86_SSE2
#define MULH_TARGET_16 __attribute__((target("ssse3")))
#define MULH_TARGET_32 __attribute__((target("sse4.1"), flatten))
#define MULH_IMPL(NAME, BITS, A, Q, ACC, IDX, SUB, ROUND)                 \
static void MULH_TARGET_##BITS NAME##_simd(void *vd, void *vn, void *vm,  \
                                          void *va, void *vq, uint32_t d) \
{                                                                         \
    do_sqdmulh(vd, vn, vm, A, Q, d, BITS, IDX, SUB, ROUND, ACC, true);    \
}                                                                         \
static void __attribute__((noinline))                                     \
NAME##_base(void *vd, void *vn, void *vm, void *va, void *vq, uint32_t d) \
{                                                                         \
    do_sqdmulh(vd, vn, vm, A, Q, d, BITS, IDX, SUB, ROUND, ACC, false);   \
}                                                                         \
static inline void QEMU_ALWAYS_INLINE                                     \
NAME##_impl(void *vd, void *vn, void *vm, void *va, void *vq, uint32_t d) \
{                                                                         \
    if (BITS == 32 ? (cpuinfo & CPUINFO_SSE41)                            \
                   : ROUND && !ACC && __builtin_cpu_supports("ssse3")) {  \
        NAME##_simd(vd, vn, vm, va, vq, d);                               \
    } else {                                                              \
        NAME##_base(vd, vn, vm, va, vq, d);                               \
    }                                                                     \
}
#else
#define MULH_IMPL(NAME, BITS, A, Q, ACC, IDX, SUB, ROUND)                 \
static inline void QEMU_ALWAYS_INLINE                                     \
NAME##_impl(void *vd, void *vn, void *vm, void *va, void *vq, uint32_t d) \
{                                                                         \
    do_sqdmulh(vd, vn, vm, A, Q, d, BITS, IDX, SUB, ROUND, ACC, true);    \
}
#endif

#define DO_NEON_MULH(NAME, BITS, ACC, IDX, SUB, ROUND)                    \
MULH_IMPL(NAME, BITS, (ACC ? vd : NULL), vq, ACC, IDX, SUB, ROUND)        \
void HELPER(NAME)(void *vd, void *vn, void *vm, void *vq, uint32_t desc)  \
{                                                                         \
    NAME##_impl(vd, vn, vm, NULL, vq, desc);                              \
}

#define DO_SVE_MULH(NAME, BITS, IDX, ROUND)                               \
MULH_IMPL(NAME, BITS, NULL, NULL, false, IDX, false, ROUND)               \
void HELPER(NAME)(void *vd, void *vn, void *vm, uint32_t desc)            \
{                                                                         \
    NAME##_impl(vd, vn, vm, NULL, NULL, desc);                            \
}

#define DO_SVE_MLAH(NAME, BITS, SUB)                                      \
MULH_IMPL(NAME, BITS, va, NULL, true, false, SUB, true)                   \
void HELPER(NAME)(void *vd, void *vn, void *vm, void *va, uint32_t desc)  \
{                                                                         \
    NAME##_impl(vd, vn, vm, va, NULL, desc);                              \
}

DO_NEON_MULH(neon_sqdmulh_h, 16, false, false, false, false)
DO_NEON_MULH(neon_sqrdmulh_h, 16, false, false, false, true)
DO_NEON_MULH(neon_sqdmulh_idx_h, 16, false, true, false, false)
DO_NEON_MULH(neon_sqrdmulh_idx_h, 16, false, true, false, true)
DO_NEON_MULH(gvec_qrdmlah_s16, 16, true, false, false, true)
DO_NEON_MULH(gvec_qrdmlsh_s16, 16, true, false, true, true)
DO_NEON_MULH(neon_sqrdmlah_idx_h, 16, true, true, false, true)
DO_NEON_MULH(neon_sqrdmlsh_idx_h, 16, true, true, true, true)
DO_SVE_MULH(sve2_sqdmulh_h, 16, false, false)
DO_SVE_MULH(sve2_sqrdmulh_h, 16, false, true)
DO_SVE_MULH(sve2_sqdmulh_idx_h, 16, true, false)
DO_SVE_MULH(sve2_sqrdmulh_idx_h, 16, true, true)
DO_SVE_MLAH(sve2_sqrdmlah_h, 16, false)
DO_SVE_MLAH(sve2_sqrdmlsh_h, 16, true)

DO_NEON_MULH(neon_sqdmulh_s, 32, false, false, false, false)
DO_NEON_MULH(neon_sqrdmulh_s, 32, false, false, false, true)
DO_NEON_MULH(neon_sqdmulh_idx_s, 32, false, true, false, false)
DO_NEON_MULH(neon_sqrdmulh_idx_s, 32, false, true, false, true)
DO_NEON_MULH(gvec_qrdmlah_s32, 32, true, false, false, true)
DO_NEON_MULH(gvec_qrdmlsh_s32, 32, true, false, true, true)
DO_NEON_MULH(neon_sqrdmlah_idx_s, 32, true, true, false, true)
DO_NEON_MULH(neon_sqrdmlsh_idx_s, 32, true, true, true, true)
DO_SVE_MULH(sve2_sqdmulh_s, 32, false, false)
DO_SVE_MULH(sve2_sqrdmulh_s, 32, false, true)
DO_SVE_MULH(sve2_sqdmulh_idx_s, 32, true, false)
DO_SVE_MULH(sve2_sqrdmulh_idx_s, 32, true, true)
DO_SVE_MLAH(sve2_sqrdmlah_s, 32, false)
DO_SVE_MLAH(sve2_sqrdmlsh_s, 32, true)

#undef DO_NEON_MULH
#undef MULH_IMPL
#undef MULH_TARGET_16
#undef MULH_TARGET_32
#undef DO_SVE_MULH
#undef DO_SVE_MLAH

/* Signed saturating rounding doubling multiply-accumulate high half, 64-bit */
static int64_t do_sat128_d(Int128 r)
{
    int64_t ls = int128_getlo(r);
    int64_t hs = int128_gethi(r);

    if (unlikely(hs != (ls >> 63))) {
        return hs < 0 ? INT64_MIN : INT64_MAX;
    }
    return ls;
}

int64_t do_sqrdmlah_d(int64_t n, int64_t m, int64_t a, bool neg, bool round)
{
    uint64_t l, h;
    Int128 r, t;

    /* As in do_sqrdmlah_b, but with 128-bit arithmetic. */
    muls64(&l, &h, m, n);
    r = int128_make128(l, h);
    if (neg) {
        r = int128_neg(r);
    }
    if (a) {
        t = int128_exts64(a);
        t = int128_lshift(t, 63);
        r = int128_add(r, t);
    }
    if (round) {
        t = int128_exts64(1ll << 62);
        r = int128_add(r, t);
    }
    r = int128_rshift(r, 63);

    return do_sat128_d(r);
}

void HELPER(sve2_sqrdmlah_d)(void *vd, void *vn, void *vm,
                             void *va, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    int64_t *d = vd, *n = vn, *m = vm, *a = va;

    for (i = 0; i < opr_sz / 8; ++i) {
        d[i] = do_sqrdmlah_d(n[i], m[i], a[i], false, true);
    }
}

void HELPER(sve2_sqrdmlsh_d)(void *vd, void *vn, void *vm,
                             void *va, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    int64_t *d = vd, *n = vn, *m = vm, *a = va;

    for (i = 0; i < opr_sz / 8; ++i) {
        d[i] = do_sqrdmlah_d(n[i], m[i], a[i], true, true);
    }
}

void HELPER(sve2_sqdmulh_d)(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    int64_t *d = vd, *n = vn, *m = vm;

    for (i = 0; i < opr_sz / 8; ++i) {
        d[i] = do_sqrdmlah_d(n[i], m[i], 0, false, false);
    }
}

void HELPER(sve2_sqrdmulh_d)(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    int64_t *d = vd, *n = vn, *m = vm;

    for (i = 0; i < opr_sz / 8; ++i) {
        d[i] = do_sqrdmlah_d(n[i], m[i], 0, false, true);
    }
}

void HELPER(sve2_sqdmulh_idx_d)(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t i, j, opr_sz = simd_oprsz(desc);
    int idx = simd_data(desc);
    int64_t *d = vd, *n = vn, *m = (int64_t *)vm + idx;

    for (i = 0; i < opr_sz / 8; i += 16 / 8) {
        int64_t mm = m[i];
        for (j = 0; j < 16 / 8; ++j) {
            d[i + j] = do_sqrdmlah_d(n[i + j], mm, 0, false, false);
        }
    }
}

void HELPER(sve2_sqrdmulh_idx_d)(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t i, j, opr_sz = simd_oprsz(desc);
    int idx = simd_data(desc);
    int64_t *d = vd, *n = vn, *m = (int64_t *)vm + idx;

    for (i = 0; i < opr_sz / 8; i += 16 / 8) {
        int64_t mm = m[i];
        for (j = 0; j < 16 / 8; ++j) {
            d[i + j] = do_sqrdmlah_d(n[i + j], mm, 0, false, true);
        }
    }
}

/* Integer 8 and 16-bit dot-product.
 *
 * Note that for the loops herein, host endianness does not matter
 * with respect to the ordering of data within the quad-width lanes.
 * All elements are treated equally, no matter where they are.
 */

#ifdef HAVE_A64_NEON
#if defined(__ARM_FEATURE_DOTPROD)
#define have_dotprod true
#elif defined(CONFIG_LINUX) && defined(CONFIG_GETAUXVAL) && defined(HWCAP_ASIMDDP)
static bool have_dotprod;

static void __attribute__((constructor)) init_dotprod(void)
{
    have_dotprod = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
}
#else
#define have_dotprod false
#endif

static HostVector __attribute__((target("+dotprod")))
sdot_4b(HostVector a, HostVector n, HostVector m)
{
    return vreinterpretq_u8_s32(vdotq_s32(vreinterpretq_s32_u8(a),
                                          vreinterpretq_s8_u8(n),
                                          vreinterpretq_s8_u8(m)));
}

static HostVector __attribute__((target("+dotprod")))
udot_4b(HostVector a, HostVector n, HostVector m)
{
    return vreinterpretq_u8_u32(vdotq_u32(vreinterpretq_u32_u8(a), n, m));
}

static inline HostVector dot_4b(HostVector a, HostVector n, HostVector m,
                                bool ns, bool ms)
{
    uint32x4_t sum;
    int16x8_t lo, hi;

    if (ns && !ms) {
        /* SUDOT is USDOT with exchanged operands, after broadcasting. */
        HostVector tmp = n;

        n = m;
        m = tmp;
        ns = false;
        ms = true;
    }
    if (!ms) {
        if (have_dotprod) {
            return udot_4b(a, n, m);
        }
        sum = vpaddq_u32(vpaddlq_u16(vmull_u8(vget_low_u8(n), vget_low_u8(m))),
                         vpaddlq_u16(vmull_high_u8(n, m)));
    } else {
        int8x16_t x = vreinterpretq_s8_u8(n), y = vreinterpretq_s8_u8(m);

        if (ns) {
            if (have_dotprod) {
                return sdot_4b(a, n, m);
            }
            lo = vmull_s8(vget_low_s8(x), vget_low_s8(y));
            hi = vmull_high_s8(x, y);
        } else {
            /* Each unsigned by signed byte product fits in int16_t. */
            lo = vmulq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(n))),
                           vmovl_s8(vget_low_s8(y)));
            hi = vmulq_s16(vreinterpretq_s16_u16(vmovl_high_u8(n)),
                           vmovl_high_s8(y));
        }
        sum = vreinterpretq_u32_s32(vpaddq_s32(vpaddlq_s16(lo),
                                               vpaddlq_s16(hi)));
    }
    return vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(a), sum));
}

static inline HostVector dot_h(HostVector a, HostVector n, HostVector m,
                               bool sign, bool four)
{
    uint32x4_t lo, hi;

    if (sign) {
        int16x8_t x = vreinterpretq_s16_u8(n), y = vreinterpretq_s16_u8(m);

        lo = vreinterpretq_u32_s32(vmull_s16(vget_low_s16(x), vget_low_s16(y)));
        hi = vreinterpretq_u32_s32(vmull_high_s16(x, y));
    } else {
        uint16x8_t x = vreinterpretq_u16_u8(n), y = vreinterpretq_u16_u8(m);

        lo = vmull_u16(vget_low_u16(x), vget_low_u16(y));
        hi = vmull_high_u16(x, y);
    }
    if (four) {
        uint64x2_t sum;

        if (sign) {
            int64x2_t l = vpaddlq_s32(vreinterpretq_s32_u32(lo));
            int64x2_t h = vpaddlq_s32(vreinterpretq_s32_u32(hi));

            sum = vreinterpretq_u64_s64(vpaddq_s64(l, h));
        } else {
            sum = vpaddq_u64(vpaddlq_u32(lo), vpaddlq_u32(hi));
        }
        return vreinterpretq_u8_u64(vaddq_u64(vreinterpretq_u64_u8(a), sum));
    }
    return vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(a),
                                          vpaddq_u32(lo, hi)));
}

static inline HostVector dot_mmla(HostVector a, HostVector n, HostVector m,
                                  bool ns, bool ms)
{
    uint64x2_t rows = vreinterpretq_u64_u8(n);
    HostVector r0 = vreinterpretq_u8_u64(vdupq_laneq_u64(rows, 0));
    HostVector r1 = vreinterpretq_u8_u64(vdupq_laneq_u64(rows, 1));
    HostVector x = dot_4b(vdupq_n_u8(0), r0, m, ns, ms);
    HostVector y = dot_4b(vdupq_n_u8(0), r1, m, ns, ms);
    uint32x4_t sum = vpaddq_u32(vreinterpretq_u32_u8(x),
                                vreinterpretq_u32_u8(y));

    return vreinterpretq_u8_u32(vaddq_u32(vreinterpretq_u32_u8(a), sum));
}
#elif defined(HAVE_X86_SSE2)
/*
 * Split even and odd bytes before PMADDWD. PMADDUBSW would saturate
 * pairs such as 255 * 127 + 255 * 127 before the 32-bit reduction.
 */
static inline __m128i dot_4b(__m128i a, __m128i n, __m128i m, bool ns, bool ms)
{
    __m128i mask = _mm_set1_epi16(255);
    __m128i ne = ns ? _mm_srai_epi16(_mm_slli_epi16(n, 8), 8)
                    : _mm_and_si128(n, mask);
    __m128i me = ms ? _mm_srai_epi16(_mm_slli_epi16(m, 8), 8)
                    : _mm_and_si128(m, mask);
    __m128i no = ns ? _mm_srai_epi16(n, 8) : _mm_srli_epi16(n, 8);
    __m128i mo = ms ? _mm_srai_epi16(m, 8) : _mm_srli_epi16(m, 8);

    return _mm_add_epi32(_mm_add_epi32(a, _mm_madd_epi16(ne, me)),
                         _mm_madd_epi16(no, mo));
}

static inline void QEMU_ALWAYS_INLINE __attribute__((target("avx2")))
dot_4b_avx2(void *vd, const void *vn, const void *vm, const void *va,
            intptr_t size, int idx, bool ns, bool ms)
{
    __m256i mask = _mm256_set1_epi16(255);

    for (intptr_t i = 0; i < size; i += 32) {
        __m256i n = _mm256_loadu_si256(vn + i);
        __m256i m = _mm256_loadu_si256(vm + i);
        __m256i a = _mm256_loadu_si256(va + i);
        __m256i ne, me, no, mo;

        if (idx >= 0) {
            /* VPSHUFB broadcasts independently in each 128-bit segment. */
            __m256i sel = _mm256_set1_epi32(0x03020100 + idx * 0x04040404);

            m = _mm256_shuffle_epi8(m, sel);
        }
        ne = ns ? _mm256_srai_epi16(_mm256_slli_epi16(n, 8), 8)
                : _mm256_and_si256(n, mask);
        me = ms ? _mm256_srai_epi16(_mm256_slli_epi16(m, 8), 8)
                : _mm256_and_si256(m, mask);
        no = ns ? _mm256_srai_epi16(n, 8) : _mm256_srli_epi16(n, 8);
        mo = ms ? _mm256_srai_epi16(m, 8) : _mm256_srli_epi16(m, 8);
        a = _mm256_add_epi32(a, _mm256_madd_epi16(ne, me));
        a = _mm256_add_epi32(a, _mm256_madd_epi16(no, mo));
        _mm256_storeu_si256(vd + i, a);
    }
}

static inline __m128i pair_add_s(__m128i lo, __m128i hi)
{
    __m128 x = _mm_castsi128_ps(lo), y = _mm_castsi128_ps(hi);

    return _mm_add_epi32(_mm_castps_si128(_mm_shuffle_ps(x, y, 0x88)),
                         _mm_castps_si128(_mm_shuffle_ps(x, y, 0xdd)));
}

static inline __m128i sum_4s(__m128i v, bool sign)
{
    __m128i ext = sign ? _mm_srai_epi32(v, 31) : _mm_setzero_si128();

    return _mm_add_epi64(_mm_unpacklo_epi32(v, ext),
                         _mm_unpackhi_epi32(v, ext));
}

static inline __m128i dot_h(__m128i a, __m128i n, __m128i m,
                            bool sign, bool four)
{
    __m128i lo, hi, x, y;

    if (sign && !four) {
        return _mm_add_epi32(a, _mm_madd_epi16(n, m));
    }
    lo = _mm_mullo_epi16(n, m);
    hi = sign ? _mm_mulhi_epi16(n, m) : _mm_mulhi_epu16(n, m);
    x = _mm_unpacklo_epi16(lo, hi);
    y = _mm_unpackhi_epi16(lo, hi);
    if (four) {
        /* Widen before adding, even two INT16_MIN squared need 33 bits. */
        x = sum_4s(x, sign);
        y = sum_4s(y, sign);
        return _mm_add_epi64(a, _mm_add_epi64(_mm_unpacklo_epi64(x, y),
                                              _mm_unpackhi_epi64(x, y)));
    }
    return _mm_add_epi32(a, pair_add_s(x, y));
}

static inline __m128i dot_mmla(__m128i a, __m128i n, __m128i m, bool ns, bool ms)
{
    __m128i zero = _mm_setzero_si128();
    __m128i x = dot_4b(zero, _mm_unpacklo_epi64(n, n), m, ns, ms);
    __m128i y = dot_4b(zero, _mm_unpackhi_epi64(n, n), m, ns, ms);

    return _mm_add_epi32(a, pair_add_s(x, y));
}
#endif

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline HostVector dot_index(const void *p, bool wide, int idx)
{
#ifdef HAVE_A64_NEON
    if (wide) {
        return vreinterpretq_u8_u64(vld1q_dup_u64((const uint64_t *)p + idx));
    }
    return vreinterpretq_u8_u32(vld1q_dup_u32((const uint32_t *)p + idx));
#else
    return wide ? _mm_set1_epi64x(((const uint64_t *)p)[idx])
                : _mm_set1_epi32(((const uint32_t *)p)[idx]);
#endif
}

static inline void QEMU_ALWAYS_INLINE
dot_blocks(void *vd, void *vn, void *vm, void *va, uint32_t desc,
           bool ns, bool ms, int bits, int count, bool indexed)
{
    intptr_t size = simd_oprsz(desc);
    int idx = indexed ? simd_data(desc) : -1;

    for (intptr_t i = 0; i < size; i += 16) {
        bool half = count != 8 && size - i == 8;
        HostVector n = load_vec(vn + i, half);
        HostVector m = indexed ? dot_index(vm + i, bits * count == 64, idx)
                               : load_vec(vm + i, half);
        HostVector a = load_vec(va + i, half);
        HostVector r;

        if (count == 8) {
            r = dot_mmla(a, n, m, ns, ms);
        } else if (bits == 8) {
            r = dot_4b(a, n, m, ns, ms);
        } else {
            r = dot_h(a, n, m, ns, count == 4);
        }
        store_vec(vd + i, r, half);
    }
    clear_tail(vd, size, simd_maxsz(desc));
}

#define DO_DOT(NAME, NS, MS, BITS, COUNT, IDX)                             \
void HELPER(NAME)(void *vd, void *vn, void *vm, void *va, uint32_t desc)  \
{                                                                         \
    dot_blocks(vd, vn, vm, va, desc, NS, MS, BITS, COUNT, IDX);           \
}

#ifdef HAVE_X86_SSE2
/*
 * Keep the common 16/16 descriptor out of the variable-length loop.
 * Specialize the AVX2 kernels so signedness and indexing are constants
 * and the caller can tail-call them without stack arguments.
 */
static inline void dot_4b_full(void *vd, void *vn, void *vm, void *va,
                              int idx, bool ns, bool ms)
{
    __m128i m = idx < 0 ? load_vec(vm, false) : dot_index(vm, false, idx);
    __m128i n = load_vec(vn, false);
    __m128i a = load_vec(va, false);

    store_vec(vd, dot_4b(a, n, m, ns, ms), false);
}

#define DO_DOT_4B(NAME, NS, MS, IDX)                                      \
static void __attribute__((target("avx2")))                               \
NAME##_avx2(void *vd, void *vn, void *vm, void *va,                       \
            uint32_t desc, intptr_t size)                                 \
{                                                                         \
    dot_4b_avx2(vd, vn, vm, va, size, IDX ? simd_data(desc) : -1, NS, MS);\
    clear_tail(vd, size, simd_maxsz(desc));                               \
}                                                                         \
void HELPER(NAME)(void *vd, void *vn, void *vm, void *va, uint32_t desc)  \
{                                                                         \
    unsigned shape = extract32(desc, 0, SIMD_DATA_SHIFT);                 \
    int idx = IDX ? simd_data(desc) : -1;                                 \
    if (likely(shape == (2 << SIMD_OPRSZ_SHIFT) + 1)) {                   \
        dot_4b_full(vd, vn, vm, va, idx, NS, MS);                         \
    } else if (!(simd_oprsz(desc) & 31) && (cpuinfo & CPUINFO_AVX2)) {    \
        NAME##_avx2(vd, vn, vm, va, desc, simd_oprsz(desc));              \
    } else if (shape == (2 << SIMD_OPRSZ_SHIFT) + 3) {                    \
        dot_4b_full(vd, vn, vm, va, idx, NS, MS);                         \
        dot_4b_full(vd + 16, vn + 16, vm + 16, va + 16, idx, NS, MS);     \
    } else {                                                              \
        dot_blocks(vd, vn, vm, va, desc, NS, MS, 8, 4, IDX);              \
    }                                                                     \
}
#else
#define DO_DOT_4B(NAME, NS, MS, IDX) DO_DOT(NAME, NS, MS, 8, 4, IDX)
#endif

DO_DOT_4B(gvec_sdot_4b, true, true, false)
DO_DOT_4B(gvec_udot_4b, false, false, false)
DO_DOT_4B(gvec_usdot_4b, false, true, false)
DO_DOT_4B(gvec_sdot_idx_4b, true, true, true)
DO_DOT_4B(gvec_udot_idx_4b, false, false, true)
DO_DOT_4B(gvec_sudot_idx_4b, true, false, true)
DO_DOT_4B(gvec_usdot_idx_4b, false, true, true)

#undef DO_DOT_4B

DO_DOT(gvec_sdot_4h, true, true, 16, 4, false)
DO_DOT(gvec_udot_4h, false, false, 16, 4, false)
DO_DOT(gvec_sdot_idx_4h, true, true, 16, 4, true)
DO_DOT(gvec_udot_idx_4h, false, false, 16, 4, true)
DO_DOT(gvec_sdot_2h, true, true, 16, 2, false)
DO_DOT(gvec_udot_2h, false, false, 16, 2, false)
DO_DOT(gvec_sdot_idx_2h, true, true, 16, 2, true)
DO_DOT(gvec_udot_idx_2h, false, false, 16, 2, true)
DO_DOT(gvec_smmla_b, true, true, 8, 8, false)
DO_DOT(gvec_ummla_b, false, false, 8, 8, false)
DO_DOT(gvec_usmmla_b, false, true, 8, 8, false)

#undef DO_DOT
#else
#define DO_DOT(NAME, TYPED, TYPEN, TYPEM) \
void HELPER(NAME)(void *vd, void *vn, void *vm, void *va, uint32_t desc)  \
{                                                                         \
    intptr_t i, opr_sz = simd_oprsz(desc);                                \
    TYPED *d = vd, *a = va;                                               \
    TYPEN *n = vn;                                                        \
    TYPEM *m = vm;                                                        \
    for (i = 0; i < opr_sz / sizeof(TYPED); ++i) {                        \
        d[i] = (a[i] +                                                    \
                (TYPED)n[i * 4 + 0] * m[i * 4 + 0] +                      \
                (TYPED)n[i * 4 + 1] * m[i * 4 + 1] +                      \
                (TYPED)n[i * 4 + 2] * m[i * 4 + 2] +                      \
                (TYPED)n[i * 4 + 3] * m[i * 4 + 3]);                      \
    }                                                                     \
    clear_tail(d, opr_sz, simd_maxsz(desc));                              \
}

DO_DOT(gvec_sdot_4b, int32_t, int8_t, int8_t)
DO_DOT(gvec_udot_4b, uint32_t, uint8_t, uint8_t)
DO_DOT(gvec_usdot_4b, uint32_t, uint8_t, int8_t)
DO_DOT(gvec_sdot_4h, int64_t, int16_t, int16_t)
DO_DOT(gvec_udot_4h, uint64_t, uint16_t, uint16_t)

#define DO_DOT_IDX(NAME, TYPED, TYPEN, TYPEM, HD) \
void HELPER(NAME)(void *vd, void *vn, void *vm, void *va, uint32_t desc)  \
{                                                                         \
    intptr_t i = 0, opr_sz = simd_oprsz(desc);                            \
    intptr_t opr_sz_n = opr_sz / sizeof(TYPED);                           \
    /*                                                                    \
     * Special case: opr_sz == 8 from AA64/AA32 advsimd means the         \
     * first iteration might not be a full 16 byte segment. But           \
     * for vector lengths beyond that this must be SVE and we know        \
     * opr_sz is a multiple of 16, so we need not clamp segend            \
     * to opr_sz_n when we advance it at the end of the loop.             \
     */                                                                   \
    intptr_t segend = MIN(16 / sizeof(TYPED), opr_sz_n);                  \
    intptr_t index = simd_data(desc);                                     \
    TYPED *d = vd, *a = va;                                               \
    TYPEN *n = vn;                                                        \
    TYPEM *m_indexed = (TYPEM *)vm + HD(index) * 4;                       \
    do {                                                                  \
        TYPED m0 = m_indexed[i * 4 + 0];                                  \
        TYPED m1 = m_indexed[i * 4 + 1];                                  \
        TYPED m2 = m_indexed[i * 4 + 2];                                  \
        TYPED m3 = m_indexed[i * 4 + 3];                                  \
        do {                                                              \
            d[i] = (a[i] +                                                \
                    n[i * 4 + 0] * m0 +                                   \
                    n[i * 4 + 1] * m1 +                                   \
                    n[i * 4 + 2] * m2 +                                   \
                    n[i * 4 + 3] * m3);                                   \
        } while (++i < segend);                                           \
        segend = i + (16 / sizeof(TYPED));                                \
    } while (i < opr_sz_n);                                               \
    clear_tail(d, opr_sz, simd_maxsz(desc));                              \
}

DO_DOT_IDX(gvec_sdot_idx_4b, int32_t, int8_t, int8_t, H4)
DO_DOT_IDX(gvec_udot_idx_4b, uint32_t, uint8_t, uint8_t, H4)
DO_DOT_IDX(gvec_sudot_idx_4b, int32_t, int8_t, uint8_t, H4)
DO_DOT_IDX(gvec_usdot_idx_4b, int32_t, uint8_t, int8_t, H4)
DO_DOT_IDX(gvec_sdot_idx_4h, int64_t, int16_t, int16_t, H8)
DO_DOT_IDX(gvec_udot_idx_4h, uint64_t, uint16_t, uint16_t, H8)

#undef DO_DOT
#undef DO_DOT_IDX

/* Similar for 2-way dot product */
#define DO_DOT(NAME, TYPED, TYPEN, TYPEM) \
void HELPER(NAME)(void *vd, void *vn, void *vm, void *va, uint32_t desc)  \
{                                                                         \
    intptr_t i, opr_sz = simd_oprsz(desc);                                \
    TYPED *d = vd, *a = va;                                               \
    TYPEN *n = vn;                                                        \
    TYPEM *m = vm;                                                        \
    for (i = 0; i < opr_sz / sizeof(TYPED); ++i) {                        \
        d[i] = (a[i] +                                                    \
                (TYPED)n[i * 2 + 0] * m[i * 2 + 0] +                      \
                (TYPED)n[i * 2 + 1] * m[i * 2 + 1]);                      \
    }                                                                     \
    clear_tail(d, opr_sz, simd_maxsz(desc));                              \
}

#define DO_DOT_IDX(NAME, TYPED, TYPEN, TYPEM, HD) \
void HELPER(NAME)(void *vd, void *vn, void *vm, void *va, uint32_t desc)  \
{                                                                         \
    intptr_t i = 0, opr_sz = simd_oprsz(desc);                            \
    intptr_t opr_sz_n = opr_sz / sizeof(TYPED);                           \
    intptr_t segend = MIN(16 / sizeof(TYPED), opr_sz_n);                  \
    intptr_t index = simd_data(desc);                                     \
    TYPED *d = vd, *a = va;                                               \
    TYPEN *n = vn;                                                        \
    TYPEM *m_indexed = (TYPEM *)vm + HD(index) * 2;                       \
    do {                                                                  \
        TYPED m0 = m_indexed[i * 2 + 0];                                  \
        TYPED m1 = m_indexed[i * 2 + 1];                                  \
        do {                                                              \
            d[i] = (a[i] +                                                \
                    n[i * 2 + 0] * m0 +                                   \
                    n[i * 2 + 1] * m1);                                   \
        } while (++i < segend);                                           \
        segend = i + (16 / sizeof(TYPED));                                \
    } while (i < opr_sz_n);                                               \
    clear_tail(d, opr_sz, simd_maxsz(desc));                              \
}

DO_DOT(gvec_sdot_2h, int32_t, int16_t, int16_t)
DO_DOT(gvec_udot_2h, uint32_t, uint16_t, uint16_t)

DO_DOT_IDX(gvec_sdot_idx_2h, int32_t, int16_t, int16_t, H4)
DO_DOT_IDX(gvec_udot_idx_2h, uint32_t, uint16_t, uint16_t, H4)

#undef DO_DOT
#undef DO_DOT_IDX

/*
 * Integer matrix-multiply accumulate
 */

static uint32_t do_smmla_b(uint32_t sum, void *vn, void *vm)
{
    int8_t *n = vn, *m = vm;

    for (intptr_t k = 0; k < 8; ++k) {
        sum += n[H1(k)] * m[H1(k)];
    }
    return sum;
}

static uint32_t do_ummla_b(uint32_t sum, void *vn, void *vm)
{
    uint8_t *n = vn, *m = vm;

    for (intptr_t k = 0; k < 8; ++k) {
        sum += n[H1(k)] * m[H1(k)];
    }
    return sum;
}

static uint32_t do_usmmla_b(uint32_t sum, void *vn, void *vm)
{
    uint8_t *n = vn;
    int8_t *m = vm;

    for (intptr_t k = 0; k < 8; ++k) {
        sum += n[H1(k)] * m[H1(k)];
    }
    return sum;
}

static void do_mmla_b(void *vd, void *vn, void *vm, void *va, uint32_t desc,
                      uint32_t (*inner_loop)(uint32_t, void *, void *))
{
    intptr_t seg, opr_sz = simd_oprsz(desc);

    for (seg = 0; seg < opr_sz; seg += 16) {
        uint32_t *d = vd + seg;
        uint32_t *a = va + seg;
        uint32_t sum0, sum1, sum2, sum3;

        /*
         * Process the entire segment at once, writing back the
         * results only after we've consumed all of the inputs.
         *
         * Key to indices by column:
         *          i   j                  i             j
         */
        sum0 = a[H4(0 + 0)];
        sum0 = inner_loop(sum0, vn + seg + 0, vm + seg + 0);
        sum1 = a[H4(0 + 1)];
        sum1 = inner_loop(sum1, vn + seg + 0, vm + seg + 8);
        sum2 = a[H4(2 + 0)];
        sum2 = inner_loop(sum2, vn + seg + 8, vm + seg + 0);
        sum3 = a[H4(2 + 1)];
        sum3 = inner_loop(sum3, vn + seg + 8, vm + seg + 8);

        d[H4(0)] = sum0;
        d[H4(1)] = sum1;
        d[H4(2)] = sum2;
        d[H4(3)] = sum3;
    }
    clear_tail(vd, opr_sz, simd_maxsz(desc));
}

#define DO_MMLA_B(NAME, INNER) \
    void HELPER(NAME)(void *vd, void *vn, void *vm, void *va, uint32_t desc) \
    { do_mmla_b(vd, vn, vm, va, desc, INNER); }

DO_MMLA_B(gvec_smmla_b, do_smmla_b)
DO_MMLA_B(gvec_ummla_b, do_ummla_b)
DO_MMLA_B(gvec_usmmla_b, do_usmmla_b)

#undef DO_MMLA_B
#endif

#ifdef HAVE_A64_NEON
static bool native_vec_fp;

static void __attribute__((constructor)) init_native_vec_fp(void)
{
    const char *native = getenv("VPHONE_NATIVE_FP");
    const char *fast = getenv("VPHONE_FAST_F32");

    native_vec_fp = !(native && *native == '0') && !(fast && *fast == '0');
}

/*
 * Admit zero and magnitudes in [2^-32, 2^32) for binary32, or
 * [2^-256, 2^256) for binary64. Products are multiples of 2^-110
 * or 2^-616 respectively. Even cancellation in a fused add cannot
 * produce a nonzero subnormal. Sums fit below 2^65 or 2^513.
 */
static inline HostVector fp_in_range(HostVector x, bool wide)
{
    if (wide) {
        uint64x2_t mag = vandq_u64((uint64x2_t)x, vdupq_n_u64(INT64_MAX));
        uint64x2_t low = vdupq_n_u64(UINT64_C(767) << 52);
        uint64x2_t span = vdupq_n_u64(UINT64_C(512) << 52);

        return (HostVector)vorrq_u64(vceqzq_u64(mag),
                                     vcltq_u64(vsubq_u64(mag, low), span));
    } else {
        uint32x4_t mag = vandq_u32((uint32x4_t)x, vdupq_n_u32(INT32_MAX));
        uint32x4_t low = vdupq_n_u32(95 << 23);
        uint32x4_t span = vdupq_n_u32(64 << 23);

        return (HostVector)vorrq_u32(vceqzq_u32(mag),
                                     vcltq_u32(vsubq_u32(mag, low), span));
    }
}
#endif

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline bool fp_short_ok(float_status *s, intptr_t size, bool wide, int op)
{
    if (size != 16 && (wide || size != 8)) {
        return false;
    }
#ifdef HAVE_X86_SSE2
    return arm_native_fp_enabled;
#else
    uint64_t fpcr;

    if (!native_vec_fp || softfloat_hardfloat_disabled ||
        ((op == VF32_ADD || op == VF32_FMA) &&
         (!(s->float_exception_flags & float_flag_inexact) ||
          s->float_rounding_mode != float_round_nearest_even))) {
        return false;
    }
    /* Require nearest-even, masked exceptions and ordinary IEEE handling. */
    asm volatile("mrs %0, fpcr" : "=r"(fpcr) :: "memory");
    return fpcr == 0;
#endif
}

static inline bool QEMU_ALWAYS_INLINE
fp_short(void *vd, HostVector x, HostVector y, void *va, float_status *s,
         intptr_t size, bool wide, int op)
{
#ifdef HAVE_X86_SSE2
    if (op == VF_MAX || op == VF_MIN) {
        return vf_compare(vd, &x, &y, size, op, wide);
    }
    return wide ? vf64_fast(vd, &x, &y, va, s, size, op, -1)
                : vf32_fast(vd, &x, &y, va, s, size, op, -1);
#else
    HostVector ok = vandq_u8(fp_in_range(x, wide), fp_in_range(y, wide));
    HostVector a = { 0 }, r;

    if (op == VF32_FMA) {
        a = load_vec(va, size == 8);
        ok = vandq_u8(ok, fp_in_range(a, wide));
    }
    if (unlikely(vminvq_u8(ok) != 255)) {
        return false;
    }
    /* Keep speculative FP operations on rejected lanes out of FPSR. */
    asm volatile("" : "+w"(x));
    if (wide) {
        float64x2_t n = (float64x2_t)x, m = (float64x2_t)y;

        switch (op) {
        case VF_MAX:
            r = (HostVector)vmaxq_f64(n, m);
            break;
        case VF_MIN:
            r = (HostVector)vminq_f64(n, m);
            break;
        case VF32_FMA:
            r = (HostVector)vfmaq_f64((float64x2_t)a, n, m);
            break;
        default:
            r = (HostVector)vaddq_f64(n, m);
            break;
        }
    } else {
        float32x4_t n = (float32x4_t)x, m = (float32x4_t)y;

        switch (op) {
        case VF_MAX:
            r = (HostVector)vmaxq_f32(n, m);
            break;
        case VF_MIN:
            r = (HostVector)vminq_f32(n, m);
            break;
        case VF32_FMA:
            r = (HostVector)vfmaq_f32((float32x4_t)a, n, m);
            break;
        default:
            r = (HostVector)vaddq_f32(n, m);
            break;
        }
    }
    store_vec(vd, r, size == 8);
    return true;
#endif
}

static inline bool QEMU_ALWAYS_INLINE
complex_fast(void *vd, void *vn, void *vm, void *va, float_status *s,
             intptr_t size, bool wide, bool flip, bool neg_real, bool neg_imag,
             int idx)
{
    int op = va ? VF32_FMA : VF32_ADD;
    HostVector n, m, signs;
    uint64_t re = (uint64_t)neg_real << (wide ? 63 : 31);
    uint64_t im = (uint64_t)neg_imag << 63;

    if (!fp_short_ok(s, size, wide, op)) {
        return false;
    }
    n = load_vec(vn, size == 8);
    m = idx < 0 ? load_vec(vm, size == 8) : dot_index(vm, true, idx);
#ifdef HAVE_A64_NEON
    if (va) {
        if (wide) {
            n = flip ? (HostVector)vdupq_laneq_u64((uint64x2_t)n, 1)
                     : (HostVector)vdupq_laneq_u64((uint64x2_t)n, 0);
        } else {
            uint32x4_t x = (uint32x4_t)n;

            n = (HostVector)(flip ? vtrn2q_u32(x, x) : vtrn1q_u32(x, x));
        }
    }
    if (flip) {
        m = wide ? vextq_u8(m, m, 8) : (HostVector)vrev64q_u32((uint32x4_t)m);
    }
    signs = wide ? (HostVector)(uint64x2_t){ re, im }
                 : (HostVector)vdupq_n_u64(re | im);
    m = veorq_u8(m, signs);
#else
    if (va) {
        if (wide) {
            n = flip ? _mm_unpackhi_epi64(n, n) : _mm_unpacklo_epi64(n, n);
        } else {
            n = flip ? _mm_shuffle_epi32(n, 0xf5) : _mm_shuffle_epi32(n, 0xa0);
        }
    }
    if (flip) {
        m = wide ? _mm_shuffle_epi32(m, 0x4e) : _mm_shuffle_epi32(m, 0xb1);
    }
    signs = wide ? _mm_set_epi64x(im, re) : _mm_set1_epi64x(re | im);
    m = _mm_xor_si128(m, signs);
#endif
    return fp_short(vd, n, m, va, s, size, wide, op);
}
#else
#define complex_fast(...) false
#endif

void HELPER(gvec_fcaddh)(void *vd, void *vn, void *vm,
                         float_status *fpst, uint32_t desc)
{
    uintptr_t opr_sz = simd_oprsz(desc);
    float16 *d = vd;
    float16 *n = vn;
    float16 *m = vm;
    bool rot = extract32(desc, SIMD_DATA_SHIFT, 1);
    bool fpcr_ah = extract64(desc, SIMD_DATA_SHIFT + 1, 1);
    uintptr_t i;

    for (i = 0; i < opr_sz / 2; i += 2) {
        float16 e0 = n[H2(i)];
        float16 e1 = m[H2(i + 1)];
        float16 e2 = n[H2(i + 1)];
        float16 e3 = m[H2(i)];

        if (rot) {
            e3 = float16_maybe_ah_chs(e3, fpcr_ah);
        } else {
            e1 = float16_maybe_ah_chs(e1, fpcr_ah);
        }

        d[H2(i)] = float16_add(e0, e1, fpst);
        d[H2(i + 1)] = float16_add(e2, e3, fpst);
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_fcadds)(void *vd, void *vn, void *vm,
                         float_status *fpst, uint32_t desc)
{
    uintptr_t opr_sz = simd_oprsz(desc);
    float32 *d = vd;
    float32 *n = vn;
    float32 *m = vm;
    bool rot = extract32(desc, SIMD_DATA_SHIFT, 1);
    bool fpcr_ah = extract64(desc, SIMD_DATA_SHIFT + 1, 1);
    uintptr_t i;

    if (!fpcr_ah && complex_fast(vd, vn, vm, NULL, fpst, opr_sz, false,
                                 true, !rot, rot, -1)) {
        clear_tail(vd, opr_sz, simd_maxsz(desc));
        return;
    }

    for (i = 0; i < opr_sz / 4; i += 2) {
        float32 e0 = n[H4(i)];
        float32 e1 = m[H4(i + 1)];
        float32 e2 = n[H4(i + 1)];
        float32 e3 = m[H4(i)];

        if (rot) {
            e3 = float32_maybe_ah_chs(e3, fpcr_ah);
        } else {
            e1 = float32_maybe_ah_chs(e1, fpcr_ah);
        }

        d[H4(i)] = float32_add(e0, e1, fpst);
        d[H4(i + 1)] = float32_add(e2, e3, fpst);
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_fcaddd)(void *vd, void *vn, void *vm,
                         float_status *fpst, uint32_t desc)
{
    uintptr_t opr_sz = simd_oprsz(desc);
    float64 *d = vd;
    float64 *n = vn;
    float64 *m = vm;
    bool rot = extract32(desc, SIMD_DATA_SHIFT, 1);
    bool fpcr_ah = extract64(desc, SIMD_DATA_SHIFT + 1, 1);
    uintptr_t i;

    if (!fpcr_ah && complex_fast(vd, vn, vm, NULL, fpst, opr_sz, true,
                                 true, !rot, rot, -1)) {
        clear_tail(vd, opr_sz, simd_maxsz(desc));
        return;
    }

    for (i = 0; i < opr_sz / 8; i += 2) {
        float64 e0 = n[i];
        float64 e1 = m[i + 1];
        float64 e2 = n[i + 1];
        float64 e3 = m[i];

        if (rot) {
            e3 = float64_maybe_ah_chs(e3, fpcr_ah);
        } else {
            e1 = float64_maybe_ah_chs(e1, fpcr_ah);
        }

        d[i] = float64_add(e0, e1, fpst);
        d[i + 1] = float64_add(e2, e3, fpst);
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_fcmlah)(void *vd, void *vn, void *vm, void *va,
                         float_status *fpst, uint32_t desc)
{
    uintptr_t opr_sz = simd_oprsz(desc);
    float16 *d = vd, *n = vn, *m = vm, *a = va;
    intptr_t flip = extract32(desc, SIMD_DATA_SHIFT, 1);
    uint32_t fpcr_ah = extract32(desc, SIMD_DATA_SHIFT + 2, 1);
    uint32_t negf_imag = extract32(desc, SIMD_DATA_SHIFT + 1, 1);
    uint32_t negf_real = flip ^ negf_imag;
    float16 negx_imag, negx_real;
    uintptr_t i;

    /* With AH=0, use negx; with AH=1 use negf. */
    negx_real = (negf_real & ~fpcr_ah) << 15;
    negx_imag = (negf_imag & ~fpcr_ah) << 15;
    negf_real = (negf_real & fpcr_ah ? float_muladd_negate_product : 0);
    negf_imag = (negf_imag & fpcr_ah ? float_muladd_negate_product : 0);

    for (i = 0; i < opr_sz / 2; i += 2) {
        float16 e2 = n[H2(i + flip)];
        float16 e1 = m[H2(i + flip)] ^ negx_real;
        float16 e4 = e2;
        float16 e3 = m[H2(i + 1 - flip)] ^ negx_imag;

        d[H2(i)] = float16_muladd(e2, e1, a[H2(i)], negf_real, fpst);
        d[H2(i + 1)] = float16_muladd(e4, e3, a[H2(i + 1)], negf_imag, fpst);
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_fcmlah_idx)(void *vd, void *vn, void *vm, void *va,
                             float_status *fpst, uint32_t desc)
{
    uintptr_t opr_sz = simd_oprsz(desc);
    float16 *d = vd, *n = vn, *m = vm, *a = va;
    intptr_t flip = extract32(desc, SIMD_DATA_SHIFT, 1);
    uint32_t negf_imag = extract32(desc, SIMD_DATA_SHIFT + 1, 1);
    intptr_t index = extract32(desc, SIMD_DATA_SHIFT + 2, 2);
    uint32_t fpcr_ah = extract32(desc, SIMD_DATA_SHIFT + 4, 1);
    uint32_t negf_real = flip ^ negf_imag;
    intptr_t elements = opr_sz / sizeof(float16);
    intptr_t eltspersegment = MIN(16 / sizeof(float16), elements);
    float16 negx_imag, negx_real;
    intptr_t i, j;

    /* With AH=0, use negx; with AH=1 use negf. */
    negx_real = (negf_real & ~fpcr_ah) << 15;
    negx_imag = (negf_imag & ~fpcr_ah) << 15;
    negf_real = (negf_real & fpcr_ah ? float_muladd_negate_product : 0);
    negf_imag = (negf_imag & fpcr_ah ? float_muladd_negate_product : 0);

    for (i = 0; i < elements; i += eltspersegment) {
        float16 mr = m[H2(i + 2 * index + 0)];
        float16 mi = m[H2(i + 2 * index + 1)];
        float16 e1 = negx_real ^ (flip ? mi : mr);
        float16 e3 = negx_imag ^ (flip ? mr : mi);

        for (j = i; j < i + eltspersegment; j += 2) {
            float16 e2 = n[H2(j + flip)];
            float16 e4 = e2;

            d[H2(j)] = float16_muladd(e2, e1, a[H2(j)], negf_real, fpst);
            d[H2(j + 1)] = float16_muladd(e4, e3, a[H2(j + 1)], negf_imag, fpst);
        }
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_fcmlas)(void *vd, void *vn, void *vm, void *va,
                         float_status *fpst, uint32_t desc)
{
    uintptr_t opr_sz = simd_oprsz(desc);
    float32 *d = vd, *n = vn, *m = vm, *a = va;
    intptr_t flip = extract32(desc, SIMD_DATA_SHIFT, 1);
    uint32_t fpcr_ah = extract32(desc, SIMD_DATA_SHIFT + 2, 1);
    uint32_t negf_imag = extract32(desc, SIMD_DATA_SHIFT + 1, 1);
    uint32_t negf_real = flip ^ negf_imag;
    float32 negx_imag, negx_real;
    uintptr_t i;

    if (!fpcr_ah && complex_fast(vd, vn, vm, va, fpst, opr_sz, false,
                                 flip, negf_real, negf_imag, -1)) {
        clear_tail(vd, opr_sz, simd_maxsz(desc));
        return;
    }

    /* With AH=0, use negx; with AH=1 use negf. */
    negx_real = (negf_real & ~fpcr_ah) << 31;
    negx_imag = (negf_imag & ~fpcr_ah) << 31;
    negf_real = (negf_real & fpcr_ah ? float_muladd_negate_product : 0);
    negf_imag = (negf_imag & fpcr_ah ? float_muladd_negate_product : 0);

    for (i = 0; i < opr_sz / 4; i += 2) {
        float32 e2 = n[H4(i + flip)];
        float32 e1 = m[H4(i + flip)] ^ negx_real;
        float32 e4 = e2;
        float32 e3 = m[H4(i + 1 - flip)] ^ negx_imag;

        d[H4(i)] = float32_muladd(e2, e1, a[H4(i)], negf_real, fpst);
        d[H4(i + 1)] = float32_muladd(e4, e3, a[H4(i + 1)], negf_imag, fpst);
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_fcmlas_idx)(void *vd, void *vn, void *vm, void *va,
                             float_status *fpst, uint32_t desc)
{
    uintptr_t opr_sz = simd_oprsz(desc);
    float32 *d = vd, *n = vn, *m = vm, *a = va;
    intptr_t flip = extract32(desc, SIMD_DATA_SHIFT, 1);
    uint32_t negf_imag = extract32(desc, SIMD_DATA_SHIFT + 1, 1);
    intptr_t index = extract32(desc, SIMD_DATA_SHIFT + 2, 2);
    uint32_t fpcr_ah = extract32(desc, SIMD_DATA_SHIFT + 4, 1);
    uint32_t negf_real = flip ^ negf_imag;
    intptr_t elements = opr_sz / sizeof(float32);
    intptr_t eltspersegment = MIN(16 / sizeof(float32), elements);
    float32 negx_imag, negx_real;
    intptr_t i, j;

    if (!fpcr_ah && complex_fast(vd, vn, vm, va, fpst, opr_sz, false,
                                 flip, negf_real, negf_imag, index)) {
        clear_tail(vd, opr_sz, simd_maxsz(desc));
        return;
    }

    /* With AH=0, use negx; with AH=1 use negf. */
    negx_real = (negf_real & ~fpcr_ah) << 31;
    negx_imag = (negf_imag & ~fpcr_ah) << 31;
    negf_real = (negf_real & fpcr_ah ? float_muladd_negate_product : 0);
    negf_imag = (negf_imag & fpcr_ah ? float_muladd_negate_product : 0);

    for (i = 0; i < elements; i += eltspersegment) {
        float32 mr = m[H4(i + 2 * index + 0)];
        float32 mi = m[H4(i + 2 * index + 1)];
        float32 e1 = negx_real ^ (flip ? mi : mr);
        float32 e3 = negx_imag ^ (flip ? mr : mi);

        for (j = i; j < i + eltspersegment; j += 2) {
            float32 e2 = n[H4(j + flip)];
            float32 e4 = e2;

            d[H4(j)] = float32_muladd(e2, e1, a[H4(j)], negf_real, fpst);
            d[H4(j + 1)] = float32_muladd(e4, e3, a[H4(j + 1)], negf_imag, fpst);
        }
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_fcmlad)(void *vd, void *vn, void *vm, void *va,
                         float_status *fpst, uint32_t desc)
{
    uintptr_t opr_sz = simd_oprsz(desc);
    float64 *d = vd, *n = vn, *m = vm, *a = va;
    intptr_t flip = extract32(desc, SIMD_DATA_SHIFT, 1);
    uint32_t fpcr_ah = extract32(desc, SIMD_DATA_SHIFT + 2, 1);
    uint32_t negf_imag = extract32(desc, SIMD_DATA_SHIFT + 1, 1);
    uint32_t negf_real = flip ^ negf_imag;
    float64 negx_real, negx_imag;
    uintptr_t i;

    if (!fpcr_ah && complex_fast(vd, vn, vm, va, fpst, opr_sz, true,
                                 flip, negf_real, negf_imag, -1)) {
        clear_tail(vd, opr_sz, simd_maxsz(desc));
        return;
    }

    /* With AH=0, use negx; with AH=1 use negf. */
    negx_real = (uint64_t)(negf_real & ~fpcr_ah) << 63;
    negx_imag = (uint64_t)(negf_imag & ~fpcr_ah) << 63;
    negf_real = (negf_real & fpcr_ah ? float_muladd_negate_product : 0);
    negf_imag = (negf_imag & fpcr_ah ? float_muladd_negate_product : 0);

    for (i = 0; i < opr_sz / 8; i += 2) {
        float64 e2 = n[i + flip];
        float64 e1 = m[i + flip] ^ negx_real;
        float64 e4 = e2;
        float64 e3 = m[i + 1 - flip] ^ negx_imag;

        d[i] = float64_muladd(e2, e1, a[i], negf_real, fpst);
        d[i + 1] = float64_muladd(e4, e3, a[i + 1], negf_imag, fpst);
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

/*
 * Floating point comparisons producing an integer result (all 1s or all 0s).
 * Note that EQ doesn't signal InvalidOp for QNaNs but GE and GT do.
 * Softfloat routines return 0/1, which we convert to the 0/-1 Neon requires.
 */
static uint16_t float16_ceq(float16 op1, float16 op2, float_status *stat)
{
    return -float16_eq_quiet(op1, op2, stat);
}

static uint32_t float32_ceq(float32 op1, float32 op2, float_status *stat)
{
    return -float32_eq_quiet(op1, op2, stat);
}

static uint64_t float64_ceq(float64 op1, float64 op2, float_status *stat)
{
    return -float64_eq_quiet(op1, op2, stat);
}

static uint16_t float16_cge(float16 op1, float16 op2, float_status *stat)
{
    return -float16_le(op2, op1, stat);
}

static uint32_t float32_cge(float32 op1, float32 op2, float_status *stat)
{
    return -float32_le(op2, op1, stat);
}

static uint64_t float64_cge(float64 op1, float64 op2, float_status *stat)
{
    return -float64_le(op2, op1, stat);
}

static uint16_t float16_cgt(float16 op1, float16 op2, float_status *stat)
{
    return -float16_lt(op2, op1, stat);
}

static uint32_t float32_cgt(float32 op1, float32 op2, float_status *stat)
{
    return -float32_lt(op2, op1, stat);
}

static uint64_t float64_cgt(float64 op1, float64 op2, float_status *stat)
{
    return -float64_lt(op2, op1, stat);
}

static uint16_t float16_acge(float16 op1, float16 op2, float_status *stat)
{
    return -float16_le(float16_abs(op2), float16_abs(op1), stat);
}

static uint32_t float32_acge(float32 op1, float32 op2, float_status *stat)
{
    return -float32_le(float32_abs(op2), float32_abs(op1), stat);
}

static uint64_t float64_acge(float64 op1, float64 op2, float_status *stat)
{
    return -float64_le(float64_abs(op2), float64_abs(op1), stat);
}

static uint16_t float16_acgt(float16 op1, float16 op2, float_status *stat)
{
    return -float16_lt(float16_abs(op2), float16_abs(op1), stat);
}

static uint32_t float32_acgt(float32 op1, float32 op2, float_status *stat)
{
    return -float32_lt(float32_abs(op2), float32_abs(op1), stat);
}

static uint64_t float64_acgt(float64 op1, float64 op2, float_status *stat)
{
    return -float64_lt(float64_abs(op2), float64_abs(op1), stat);
}

static int16_t vfp_tosszh(float16 x, float_status *fpst)
{
    if (float16_is_any_nan(x)) {
        float_raise(float_flag_invalid, fpst);
        return 0;
    }
    return float16_to_int16_round_to_zero(x, fpst);
}

static uint16_t vfp_touszh(float16 x, float_status *fpst)
{
    if (float16_is_any_nan(x)) {
        float_raise(float_flag_invalid, fpst);
        return 0;
    }
    return float16_to_uint16_round_to_zero(x, fpst);
}

enum {
    HALF_STOH = VF_MIN + 1, HALF_UTOH, HALF_TOS, HALF_TOU
};

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
typedef uint16_t HalfVec __attribute__((vector_size(16)));
typedef int16_t SignedHalfVec __attribute__((vector_size(16)));
typedef uint32_t WordVec __attribute__((vector_size(16)));
typedef int32_t SignedWordVec __attribute__((vector_size(16)));
typedef float FloatVec __attribute__((vector_size(16)));

/* Convert four nonnegative integers exactly to binary32, then round the
 * significand to eleven bits. The caller handles zero and overflow. */
static inline WordVec int_to_half(WordVec x, WordVec *lost)
{
    WordVec f = (WordVec)__builtin_convertvector((SignedWordVec)x, FloatVec);

    *lost |= f & 0x1fff;
    f += 0xfff + ((f >> 13) & 1);
    return (f >> 13) - (112 << 10);
}

static inline HalfVec half_from_int(HalfVec x, bool sign, float_status *s,
                                    unsigned scale)
{
    HalfVec neg = sign ? (HalfVec)((SignedHalfVec)x < 0) : (HalfVec){ 0 };
    HalfVec mag = (x ^ neg) - neg;
    WordVec lo, hi, lost = { 0 };
    HalfVec r;

#ifdef HAVE_A64_NEON
    lo = vmovl_u16(vget_low_u16(mag));
    hi = vmovl_high_u16(mag);
#else
    lo = (WordVec)_mm_unpacklo_epi16((__m128i)mag, _mm_setzero_si128());
    hi = (WordVec)_mm_unpackhi_epi16((__m128i)mag, _mm_setzero_si128());
#endif
    lo = int_to_half(lo, &lost);
    hi = int_to_half(hi, &lost);
    lo &= 0x7fff;
    hi &= 0x7fff;
#ifdef HAVE_A64_NEON
    r = vmovn_high_u32(vmovn_u32(lo), hi);
#else
    r = (HalfVec)_mm_packs_epi32((__m128i)lo, (__m128i)hi);
#endif
    if (any_sat((HostVector)(lost != 0))) {
        float_raise(float_flag_inexact, s);
    }
    if (!sign && !scale && any_sat((HostVector)(mag >= 65520))) {
        float_raise(float_flag_overflow | float_flag_inexact, s);
    }
    r -= (uint16_t)(scale << 10);
    return (r & (HalfVec)(mag != 0)) | (neg & 0x8000);
}

/*
 * Shift the eleven-bit significand by E - 25, where E includes the
 * fixed-point scale. Keep the fraction in units of 2^-16. Below 1/2,
 * a single sticky bit suffices for all five rounding modes.
 */
static inline HalfVec QEMU_ALWAYS_INLINE
half_to_int(HalfVec x, bool sign, float_status *s, unsigned scale, int mode)
{
    HalfVec mag = x & 0x7fff;
    HalfVec neg = (HalfVec)((SignedHalfVec)x < 0);
    HalfVec frac = (mag & 1023) | 1024;
    HalfVec r, tail, lost, invalid, over = { 0 };

    if (scale) {
        uint16_t delta = scale << 10;
        uint16_t bound = 0x7c00 - delta;

        over = (HalfVec)(mag >= bound);
        mag += (HalfVec)(mag != 0) & delta;
        mag = (over & 0x7bff) | (~over & mag);
    }

#ifdef HAVE_A64_NEON
    int16x8_t shift = (int16x8_t)(mag >> 10) - 25;

    r = vshlq_u16(frac, shift);
    tail = vshlq_u16(frac, shift + 16);
#else
    /* Generate -2^((E-25) mod 16) exactly so PACKSSDW can represent
     * -32768. Right shifts use the high word of the unsigned product. */
    __m128i e = (__m128i)(((((mag >> 10) + 7) & 15) + 383) << 7);
    __m128i z = _mm_setzero_si128();
    __m128i lo = _mm_cvttps_epi32(_mm_castsi128_ps(_mm_unpacklo_epi16(z, e)));
    __m128i hi = _mm_cvttps_epi32(_mm_castsi128_ps(_mm_unpackhi_epi16(z, e)));
    __m128i factor = _mm_sub_epi16(z, _mm_packs_epi32(lo, hi));
    HalfVec l = (HalfVec)_mm_mullo_epi16((__m128i)frac, factor);
    HalfVec h = (HalfVec)_mm_mulhi_epu16((__m128i)frac, factor);
    HalfVec small = (HalfVec)(mag < 0x3c00);
    HalfVec right = (HalfVec)(mag < 0x6400);

    r = ((right & h) | (~right & l)) & ~small;
    tail = right & l;
#endif
    lost = ((HalfVec)(mag < 0x3800) | (HalfVec)(tail != 0)) &
           (HalfVec)(mag != 0);
    switch (mode) {
    case float_round_nearest_even:
    case float_round_ties_away: {
        HalfVec above = (HalfVec)(tail > 0x8000);
        HalfVec tie = (HalfVec)(tail == 0x8000);

        if (mode == float_round_nearest_even) {
            tie &= (HalfVec)((r & 1) != 0);
        }
        r -= (above | tie) & (HalfVec)(mag >= 0x3800);
        break;
    }
    case float_round_up:
        r -= lost & ~neg;
        break;
    case float_round_down:
        r -= lost & neg;
        break;
    default: /* toward zero */
        break;
    }
    if (sign) {
        invalid = (HalfVec)(mag > (0x77ff - neg));
        r = ((r ^ neg) - neg);
        r = (r & ~invalid) | ((neg ^ 0x7fff) & invalid);
    } else {
        invalid = over | (neg & (HalfVec)(r != 0));
        r = (r | over) & ~neg;
    }
    if (any_sat((HostVector)invalid)) {
        float_raise(float_flag_invalid | float_flag_invalid_cvti, s);
    }
    if (any_sat((HostVector)(lost & ~invalid))) {
        float_raise(float_flag_inexact, s);
    }
    return r;
}

static inline HalfVec half_special(HalfVec x)
{
    HalfVec mag = x & 0x7fff;

    return (HalfVec)((mag > 0x7c00) | ((mag < 0x400) & (mag != 0)));
}

static inline bool QEMU_ALWAYS_INLINE
half_block(void *vd, void *vn, void *vm, bool half, float_status *s, int op,
           unsigned scale, int mode)
{
    HalfVec x = (HalfVec)load_vec(vn, half);
    HalfVec y = vm ? (HalfVec)load_vec(vm, half) : (HalfVec){ 0 };
    HalfVec r;

    if (op == HALF_STOH || op == HALF_UTOH) {
        if (s->float_rounding_mode != float_round_nearest_even ||
            s->rebias_overflow || scale > 16) {
            return false;
        }
        if (scale > 14) {
            HalfVec neg = op == HALF_STOH ? (HalfVec)((SignedHalfVec)x < 0)
                                          : (HalfVec){ 0 };
            HalfVec mag = (x ^ neg) - neg;
            uint16_t min = 1u << (scale - 14);

            if (any_sat((HostVector)((mag != 0) & (mag < min)))) {
                return false; /* Possible subnormal output and FZ16. */
            }
        }
        r = half_from_int(x, op == HALF_STOH, s, scale);
    } else if (op == HALF_TOS || op == HALF_TOU) {
        if (scale > 16 || (unsigned)mode > float_round_ties_away ||
            any_sat((HostVector)(half_special(x) |
                                 (HalfVec)((x & 0x7fff) == 0x7c00)))) {
            return false;
        }
        r = half_to_int(x, op == HALF_TOS, s, scale, mode);
    } else {
        SignedHalfVec a, b;

        if (any_sat((HostVector)(half_special(x) | half_special(y)))) {
            return false;
        }
        if (op == VF_ACGT || op == VF_ACGE) {
            a = (SignedHalfVec)(x & 0x7fff);
            b = (SignedHalfVec)(y & 0x7fff);
        } else {
            /* Signed magnitude to two's complement, merging +/- zero. */
            HalfVec nx = (HalfVec)((SignedHalfVec)x < 0);
            HalfVec ny = (HalfVec)((SignedHalfVec)y < 0);

            a = (SignedHalfVec)(((x & 0x7fff) ^ nx) - nx);
            b = (SignedHalfVec)(((y & 0x7fff) ^ ny) - ny);
        }
        switch (op) {
        case VF_CEQ:
            r = (HalfVec)(a == b);
            break;
        case VF_CGT:
        case VF_ACGT:
            r = (HalfVec)(a > b);
            break;
        case VF_CGE:
        case VF_ACGE:
            r = (HalfVec)(a >= b);
            break;
        case VF_CLT:
            r = (HalfVec)(a < b);
            break;
        case VF_CLE:
            r = (HalfVec)(a <= b);
            break;
        case VF_MAX:
            r = (x & (HalfVec)(a > b)) | (y & (HalfVec)(b > a)) | (x & y);
            break;
        case VF_MIN:
            r = (x & (HalfVec)(a <= b)) | (y & (HalfVec)(b <= a));
            break;
        default:
            g_assert_not_reached();
        }
    }
    store_vec(vd, (HostVector)r, half);
    return true;
}
#else
#define half_block(D, N, M, HALF, S, OP, SCALE, MODE) ((void)(M), false)
#endif

#define HALF_LOOP(M, OP, SCALE, MODE, EXPR)                                \
    intptr_t size = simd_oprsz(desc);                                      \
    uint16_t *d = vd, *n = vn, *m = M;                                     \
    for (intptr_t i = 0; i < size / 2; i += 8) {                            \
        if (!half_block(d + i, n + i, m ? m + i : NULL, size == 8,         \
                        stat, OP, SCALE, MODE)) {                          \
            for (intptr_t j = i; j < i + (size == 8 ? 4 : 8); j++) {       \
                d[j] = EXPR;                                               \
            }                                                              \
        }                                                                  \
    }                                                                      \
    clear_tail(vd, size, simd_maxsz(desc))

#define DO_HALF_2(NAME, FUNC, OP)                                          \
void HELPER(NAME)(void *vd, void *vn, float_status *stat, uint32_t desc)   \
{                                                                          \
    HALF_LOOP(NULL, OP, 0, float_round_to_zero, FUNC(n[j], stat));         \
}

#define DO_HALF_3(NAME, FUNC, OP)                                          \
void HELPER(NAME)(void *vd, void *vn, void *vm,                            \
                  float_status *stat, uint32_t desc)                       \
{                                                                          \
    HALF_LOOP(vm, OP, 0, float_round_to_zero, FUNC(n[j], m[j], stat));     \
}

#define DO_2OP_FAST(NAME, FUNC, TYPE, FAST)                                \
void HELPER(NAME)(void *vd, void *vn, float_status *stat, uint32_t desc)   \
{                                                                          \
    intptr_t i, oprsz = simd_oprsz(desc);                                  \
    TYPE *d = vd, *n = vn;                                                 \
    if (!(FAST)) {                                                         \
        for (i = 0; i < oprsz / sizeof(TYPE); i++) {                       \
            d[i] = FUNC(n[i], stat);                                       \
        }                                                                  \
    }                                                                      \
    clear_tail(d, oprsz, simd_maxsz(desc));                                \
}

#define DO_2OP(NAME, FUNC, TYPE)                                           \
    DO_2OP_FAST(NAME, FUNC, TYPE, false)

DO_2OP(gvec_frecpe_h, helper_recpe_f16, float16)
DO_2OP(gvec_frecpe_s, helper_recpe_f32, float32)
DO_2OP(gvec_frecpe_rpres_s, helper_recpe_rpres_f32, float32)
DO_2OP(gvec_frecpe_d, helper_recpe_f64, float64)

DO_2OP(gvec_frsqrte_h, helper_rsqrte_f16, float16)
DO_2OP(gvec_frsqrte_s, helper_rsqrte_f32, float32)
DO_2OP(gvec_frsqrte_rpres_s, helper_rsqrte_rpres_f32, float32)
DO_2OP(gvec_frsqrte_d, helper_rsqrte_f64, float64)

DO_2OP(gvec_vrintx_h, float16_round_to_int, float16)
DO_2OP(gvec_vrintx_s, float32_round_to_int, float32)

DO_2OP_FAST(gvec_sitos, helper_vfp_sitos, int32_t,
            vf32_convert(vd, vn, stat, oprsz, false))
DO_2OP(gvec_uitos, helper_vfp_uitos, uint32_t)
DO_2OP_FAST(gvec_tosizs, helper_vfp_tosizs, float32,
            vf32_convert(vd, vn, stat, oprsz, true))
DO_2OP(gvec_touizs, helper_vfp_touizs, float32)
DO_HALF_2(gvec_sstoh, int16_to_float16, HALF_STOH)
DO_HALF_2(gvec_ustoh, uint16_to_float16, HALF_UTOH)
DO_HALF_2(gvec_tosszh, vfp_tosszh, HALF_TOS)
DO_HALF_2(gvec_touszh, vfp_touszh, HALF_TOU)

#define WRAP_CMP0_FWD(FN, CMPOP, TYPE)                          \
    static TYPE TYPE##_##FN##0(TYPE op, float_status *stat)     \
    {                                                           \
        return TYPE##_##CMPOP(op, TYPE##_zero, stat);           \
    }

#define WRAP_CMP0_REV(FN, CMPOP, TYPE)                          \
    static TYPE TYPE##_##FN##0(TYPE op, float_status *stat)    \
    {                                                           \
        return TYPE##_##CMPOP(TYPE##_zero, op, stat);           \
    }

#define DO_2OP_CMP0(FN, CMPOP, DIRN, OP)                                   \
    WRAP_CMP0_##DIRN(FN, CMPOP, float16)                                   \
    WRAP_CMP0_##DIRN(FN, CMPOP, float32)                                   \
    WRAP_CMP0_##DIRN(FN, CMPOP, float64)                                   \
    DO_HALF_2(gvec_f##FN##0_h, float16_##FN##0, OP)                        \
    DO_2OP_FAST(gvec_f##FN##0_s, float32_##FN##0, float32,                 \
                vf_compare(vd, vn, NULL, oprsz, OP, false))                \
    DO_2OP_FAST(gvec_f##FN##0_d, float64_##FN##0, float64,                 \
                vf_compare(vd, vn, NULL, oprsz, OP, true))

DO_2OP_CMP0(cgt, cgt, FWD, VF_CGT)
DO_2OP_CMP0(cge, cge, FWD, VF_CGE)
DO_2OP_CMP0(ceq, ceq, FWD, VF_CEQ)
DO_2OP_CMP0(clt, cgt, REV, VF_CLT)
DO_2OP_CMP0(cle, cge, REV, VF_CLE)

#undef DO_2OP_FAST
#undef DO_2OP
#undef DO_2OP_CMP0

/* Floating-point trigonometric starting value.
 * See the ARM ARM pseudocode function FPTrigSMul.
 */
static float16 float16_ftsmul(float16 op1, uint16_t op2, float_status *stat)
{
    float16 result = float16_mul(op1, op1, stat);
    if (!float16_is_any_nan(result)) {
        result = float16_set_sign(result, op2 & 1);
    }
    return result;
}

static float32 float32_ftsmul(float32 op1, uint32_t op2, float_status *stat)
{
    float32 result = float32_mul(op1, op1, stat);
    if (!float32_is_any_nan(result)) {
        result = float32_set_sign(result, op2 & 1);
    }
    return result;
}

static float64 float64_ftsmul(float64 op1, uint64_t op2, float_status *stat)
{
    float64 result = float64_mul(op1, op1, stat);
    if (!float64_is_any_nan(result)) {
        result = float64_set_sign(result, op2 & 1);
    }
    return result;
}

static float16 float16_abd(float16 op1, float16 op2, float_status *stat)
{
    return float16_abs(float16_sub(op1, op2, stat));
}

static float32 float32_abd(float32 op1, float32 op2, float_status *stat)
{
    return float32_abs(float32_sub(op1, op2, stat));
}

static float64 float64_abd(float64 op1, float64 op2, float_status *stat)
{
    return float64_abs(float64_sub(op1, op2, stat));
}

/* ABD when FPCR.AH = 1: avoid flipping sign bit of a NaN result */
static float16 float16_ah_abd(float16 op1, float16 op2, float_status *stat)
{
    float16 r = float16_sub(op1, op2, stat);
    return float16_is_any_nan(r) ? r : float16_abs(r);
}

static float32 float32_ah_abd(float32 op1, float32 op2, float_status *stat)
{
    float32 r = float32_sub(op1, op2, stat);
    return float32_is_any_nan(r) ? r : float32_abs(r);
}

static float64 float64_ah_abd(float64 op1, float64 op2, float_status *stat)
{
    float64 r = float64_sub(op1, op2, stat);
    return float64_is_any_nan(r) ? r : float64_abs(r);
}

/*
 * Reciprocal step. These are the AArch32 version which uses a
 * non-fused multiply-and-subtract.
 */
static float16 float16_recps_nf(float16 op1, float16 op2, float_status *stat)
{
    op1 = float16_squash_input_denormal(op1, stat);
    op2 = float16_squash_input_denormal(op2, stat);

    if ((float16_is_infinity(op1) && float16_is_zero(op2)) ||
        (float16_is_infinity(op2) && float16_is_zero(op1))) {
        return float16_two;
    }
    return float16_sub(float16_two, float16_mul(op1, op2, stat), stat);
}

static float32 float32_recps_nf(float32 op1, float32 op2, float_status *stat)
{
    op1 = float32_squash_input_denormal(op1, stat);
    op2 = float32_squash_input_denormal(op2, stat);

    if ((float32_is_infinity(op1) && float32_is_zero(op2)) ||
        (float32_is_infinity(op2) && float32_is_zero(op1))) {
        return float32_two;
    }
    return float32_sub(float32_two, float32_mul(op1, op2, stat), stat);
}

/* Reciprocal square-root step. AArch32 non-fused semantics. */
static float16 float16_rsqrts_nf(float16 op1, float16 op2, float_status *stat)
{
    op1 = float16_squash_input_denormal(op1, stat);
    op2 = float16_squash_input_denormal(op2, stat);

    if ((float16_is_infinity(op1) && float16_is_zero(op2)) ||
        (float16_is_infinity(op2) && float16_is_zero(op1))) {
        return float16_one_point_five;
    }
    op1 = float16_sub(float16_three, float16_mul(op1, op2, stat), stat);
    return float16_div(op1, float16_two, stat);
}

static float32 float32_rsqrts_nf(float32 op1, float32 op2, float_status *stat)
{
    op1 = float32_squash_input_denormal(op1, stat);
    op2 = float32_squash_input_denormal(op2, stat);

    if ((float32_is_infinity(op1) && float32_is_zero(op2)) ||
        (float32_is_infinity(op2) && float32_is_zero(op1))) {
        return float32_one_point_five;
    }
    op1 = float32_sub(float32_three, float32_mul(op1, op2, stat), stat);
    return float32_div(op1, float32_two, stat);
}

#define DO_3OP_FAST(NAME, FUNC, TYPE, FAST)                                \
void HELPER(NAME)(void *vd, void *vn, void *vm,                            \
                  float_status *stat, uint32_t desc)                       \
{                                                                          \
    intptr_t i, oprsz = simd_oprsz(desc);                                  \
    TYPE *d = vd, *n = vn, *m = vm;                                        \
    if (!(FAST)) {                                                         \
        for (i = 0; i < oprsz / sizeof(TYPE); i++) {                       \
            d[i] = FUNC(n[i], m[i], stat);                                 \
        }                                                                  \
    }                                                                      \
    clear_tail(d, oprsz, simd_maxsz(desc));                                \
}

#define DO_3OP(NAME, FUNC, TYPE)                                           \
    DO_3OP_FAST(NAME, FUNC, TYPE, false)
#define DO_3OP_FP(NAME, FUNC, BITS, OP)                                    \
    DO_3OP_FAST(NAME, FUNC, float##BITS,                                   \
        vf##BITS##_fast(vd, vn, vm, NULL, stat, oprsz, VF##BITS##_##OP, -1))

#define DO_3OP_CMP(NAME, FUNC, BITS, OP)                                   \
    DO_3OP_FAST(NAME, FUNC, float##BITS,                                   \
                vf_compare(vd, vn, vm, oprsz, OP, BITS == 64))

DO_3OP(gvec_fadd_b16, bfloat16_add, float16)
DO_3OP(gvec_fadd_h, float16_add, float16)
DO_3OP_FP(gvec_fadd_s, float32_add, 32, ADD)
DO_3OP_FP(gvec_fadd_d, float64_add, 64, ADD)
DO_3OP(gvec_bfadd, bfloat16_add, bfloat16)

DO_3OP(gvec_fsub_b16, bfloat16_sub, float16)
DO_3OP(gvec_fsub_h, float16_sub, float16)
DO_3OP_FP(gvec_fsub_s, float32_sub, 32, SUB)
DO_3OP_FP(gvec_fsub_d, float64_sub, 64, SUB)
DO_3OP(gvec_bfsub, bfloat16_sub, bfloat16)

DO_3OP(gvec_fmul_b16, bfloat16_mul, float16)
DO_3OP(gvec_fmul_h, float16_mul, float16)
DO_3OP_FP(gvec_fmul_s, float32_mul, 32, MUL)
DO_3OP_FP(gvec_fmul_d, float64_mul, 64, MUL)

DO_3OP(gvec_ftsmul_h, float16_ftsmul, float16)
DO_3OP(gvec_ftsmul_s, float32_ftsmul, float32)
DO_3OP(gvec_ftsmul_d, float64_ftsmul, float64)

DO_3OP(gvec_fabd_h, float16_abd, float16)
DO_3OP_FP(gvec_fabd_s, float32_abd, 32, ABD)
DO_3OP_FP(gvec_fabd_d, float64_abd, 64, ABD)

DO_3OP(gvec_ah_fabd_h, float16_ah_abd, float16)
DO_3OP_FP(gvec_ah_fabd_s, float32_ah_abd, 32, ABD)
DO_3OP_FP(gvec_ah_fabd_d, float64_ah_abd, 64, ABD)

DO_HALF_3(gvec_fceq_h, float16_ceq, VF_CEQ)
DO_3OP_CMP(gvec_fceq_s, float32_ceq, 32, VF_CEQ)
DO_3OP_CMP(gvec_fceq_d, float64_ceq, 64, VF_CEQ)

DO_HALF_3(gvec_fcge_h, float16_cge, VF_CGE)
DO_3OP_CMP(gvec_fcge_s, float32_cge, 32, VF_CGE)
DO_3OP_CMP(gvec_fcge_d, float64_cge, 64, VF_CGE)

DO_HALF_3(gvec_fcgt_h, float16_cgt, VF_CGT)
DO_3OP_CMP(gvec_fcgt_s, float32_cgt, 32, VF_CGT)
DO_3OP_CMP(gvec_fcgt_d, float64_cgt, 64, VF_CGT)

DO_HALF_3(gvec_facge_h, float16_acge, VF_ACGE)
DO_3OP_CMP(gvec_facge_s, float32_acge, 32, VF_ACGE)
DO_3OP_CMP(gvec_facge_d, float64_acge, 64, VF_ACGE)

DO_HALF_3(gvec_facgt_h, float16_acgt, VF_ACGT)
DO_3OP_CMP(gvec_facgt_s, float32_acgt, 32, VF_ACGT)
DO_3OP_CMP(gvec_facgt_d, float64_acgt, 64, VF_ACGT)

DO_HALF_3(gvec_fmax_h, float16_max, VF_MAX)
DO_3OP_CMP(gvec_fmax_s, float32_max, 32, VF_MAX)
DO_3OP_CMP(gvec_fmax_d, float64_max, 64, VF_MAX)

DO_HALF_3(gvec_fmin_h, float16_min, VF_MIN)
DO_3OP_CMP(gvec_fmin_s, float32_min, 32, VF_MIN)
DO_3OP_CMP(gvec_fmin_d, float64_min, 64, VF_MIN)

DO_HALF_3(gvec_fmaxnum_h, float16_maxnum, VF_MAX)
DO_3OP_CMP(gvec_fmaxnum_s, float32_maxnum, 32, VF_MAX)
DO_3OP_CMP(gvec_fmaxnum_d, float64_maxnum, 64, VF_MAX)

DO_HALF_3(gvec_fminnum_h, float16_minnum, VF_MIN)
DO_3OP_CMP(gvec_fminnum_s, float32_minnum, 32, VF_MIN)
DO_3OP_CMP(gvec_fminnum_d, float64_minnum, 64, VF_MIN)

#undef DO_HALF_2
#undef DO_HALF_3

DO_3OP(gvec_recps_nf_h, float16_recps_nf, float16)
DO_3OP(gvec_recps_nf_s, float32_recps_nf, float32)

DO_3OP(gvec_rsqrts_nf_h, float16_rsqrts_nf, float16)
DO_3OP(gvec_rsqrts_nf_s, float32_rsqrts_nf, float32)

#ifdef TARGET_AARCH64
DO_3OP(gvec_fdiv_h, float16_div, float16)
DO_3OP_FP(gvec_fdiv_s, float32_div, 32, DIV)
DO_3OP_FP(gvec_fdiv_d, float64_div, 64, DIV)

DO_3OP(gvec_fmulx_h, helper_advsimd_mulxh, float16)
DO_3OP(gvec_fmulx_s, helper_vfp_mulxs, float32)
DO_3OP(gvec_fmulx_d, helper_vfp_mulxd, float64)

DO_3OP(gvec_recps_h, helper_recpsf_f16, float16)
DO_3OP(gvec_recps_s, helper_recpsf_f32, float32)
DO_3OP(gvec_recps_d, helper_recpsf_f64, float64)

DO_3OP(gvec_rsqrts_h, helper_rsqrtsf_f16, float16)
DO_3OP(gvec_rsqrts_s, helper_rsqrtsf_f32, float32)
DO_3OP(gvec_rsqrts_d, helper_rsqrtsf_f64, float64)

DO_3OP(gvec_ah_recps_h, helper_recpsf_ah_f16, float16)
DO_3OP(gvec_ah_recps_s, helper_recpsf_ah_f32, float32)
DO_3OP(gvec_ah_recps_d, helper_recpsf_ah_f64, float64)

DO_3OP(gvec_ah_rsqrts_h, helper_rsqrtsf_ah_f16, float16)
DO_3OP(gvec_ah_rsqrts_s, helper_rsqrtsf_ah_f32, float32)
DO_3OP(gvec_ah_rsqrts_d, helper_rsqrtsf_ah_f64, float64)

DO_3OP(gvec_ah_fmax_h, helper_vfp_ah_maxh, float16)
DO_3OP(gvec_ah_fmax_s, helper_vfp_ah_maxs, float32)
DO_3OP(gvec_ah_fmax_d, helper_vfp_ah_maxd, float64)

DO_3OP(gvec_ah_fmin_h, helper_vfp_ah_minh, float16)
DO_3OP(gvec_ah_fmin_s, helper_vfp_ah_mins, float32)
DO_3OP(gvec_ah_fmin_d, helper_vfp_ah_mind, float64)

DO_3OP(gvec_fmax_b16, bfloat16_max, bfloat16)
DO_3OP(gvec_fmin_b16, bfloat16_min, bfloat16)
DO_3OP(gvec_fmaxnum_b16, bfloat16_maxnum, bfloat16)
DO_3OP(gvec_fminnum_b16, bfloat16_minnum, bfloat16)
DO_3OP(gvec_ah_fmax_b16, helper_sme2_ah_fmax_b16, bfloat16)
DO_3OP(gvec_ah_fmin_b16, helper_sme2_ah_fmin_b16, bfloat16)

#endif
#undef DO_3OP_CMP
#undef DO_3OP_FP
#undef DO_3OP_FAST
#undef DO_3OP

/* Non-fused multiply-add (unlike float16_muladd etc, which are fused) */
static float16 float16_muladd_nf(float16 dest, float16 op1, float16 op2,
                                 float_status *stat)
{
    return float16_add(dest, float16_mul(op1, op2, stat), stat);
}

static float32 float32_muladd_nf(float32 dest, float32 op1, float32 op2,
                                 float_status *stat)
{
    return float32_add(dest, float32_mul(op1, op2, stat), stat);
}

static float16 float16_mulsub_nf(float16 dest, float16 op1, float16 op2,
                                 float_status *stat)
{
    return float16_sub(dest, float16_mul(op1, op2, stat), stat);
}

static float32 float32_mulsub_nf(float32 dest, float32 op1, float32 op2,
                                 float_status *stat)
{
    return float32_sub(dest, float32_mul(op1, op2, stat), stat);
}

/* Fused versions; these have the semantics Neon VFMA/VFMS want */
static float16 float16_muladd_f(float16 dest, float16 op1, float16 op2,
                                float_status *stat)
{
    return float16_muladd(op1, op2, dest, 0, stat);
}

static bfloat16 bfloat16_muladd_f(bfloat16 dest, bfloat16 op1, bfloat16 op2,
                                  float_status *stat)
{
    return bfloat16_muladd(op1, op2, dest, 0, stat);
}

static float32 float32_muladd_f(float32 dest, float32 op1, float32 op2,
                                 float_status *stat)
{
    return float32_muladd(op1, op2, dest, 0, stat);
}

static float64 float64_muladd_f(float64 dest, float64 op1, float64 op2,
                                 float_status *stat)
{
    return float64_muladd(op1, op2, dest, 0, stat);
}

static float16 float16_mulsub_f(float16 dest, float16 op1, float16 op2,
                                 float_status *stat)
{
    return float16_muladd(float16_chs(op1), op2, dest, 0, stat);
}

static bfloat16 bfloat16_mulsub_f(bfloat16 dest, bfloat16 op1, bfloat16 op2,
                                  float_status *stat)
{
    return bfloat16_muladd(bfloat16_chs(op1), op2, dest, 0, stat);
}

static float32 float32_mulsub_f(float32 dest, float32 op1, float32 op2,
                                 float_status *stat)
{
    return float32_muladd(float32_chs(op1), op2, dest, 0, stat);
}

static float64 float64_mulsub_f(float64 dest, float64 op1, float64 op2,
                                 float_status *stat)
{
    return float64_muladd(float64_chs(op1), op2, dest, 0, stat);
}

static float16 float16_ah_mulsub_f(float16 dest, float16 op1, float16 op2,
                                 float_status *stat)
{
    return float16_muladd(op1, op2, dest, float_muladd_negate_product, stat);
}

static bfloat16 bfloat16_ah_mulsub_f(bfloat16 dest, bfloat16 op1, bfloat16 op2,
                                     float_status *stat)
{
    return bfloat16_muladd(op1, op2, dest, float_muladd_negate_product, stat);
}

static float32 float32_ah_mulsub_f(float32 dest, float32 op1, float32 op2,
                                 float_status *stat)
{
    return float32_muladd(op1, op2, dest, float_muladd_negate_product, stat);
}

static float64 float64_ah_mulsub_f(float64 dest, float64 op1, float64 op2,
                                 float_status *stat)
{
    return float64_muladd(op1, op2, dest, float_muladd_negate_product, stat);
}

#define DO_MULADD_FAST(NAME, FUNC, TYPE, FAST)                             \
void HELPER(NAME)(void *vd, void *vn, void *vm,                            \
                  float_status *stat, uint32_t desc)                       \
{                                                                          \
    intptr_t i, oprsz = simd_oprsz(desc);                                  \
    TYPE *d = vd, *n = vn, *m = vm;                                        \
    if (!(FAST)) {                                                         \
        for (i = 0; i < oprsz / sizeof(TYPE); i++) {                       \
            d[i] = FUNC(d[i], n[i], m[i], stat);                           \
        }                                                                  \
    }                                                                      \
    clear_tail(d, oprsz, simd_maxsz(desc));                                \
}

#define DO_MULADD(NAME, FUNC, TYPE)                                        \
    DO_MULADD_FAST(NAME, FUNC, TYPE, false)
#define DO_MULADD_FP(NAME, FUNC, BITS, OP)                                 \
    DO_MULADD_FAST(NAME, FUNC, float##BITS,                                \
        vf##BITS##_fast(vd, vn, vm, vd, stat, oprsz, VF##BITS##_##OP, -1))

DO_MULADD(gvec_fmla_nf_h, float16_muladd_nf, float16)
DO_MULADD(gvec_fmla_nf_s, float32_muladd_nf, float32)

DO_MULADD(gvec_fmls_nf_h, float16_mulsub_nf, float16)
DO_MULADD(gvec_fmls_nf_s, float32_mulsub_nf, float32)

DO_MULADD(gvec_vfma_h, float16_muladd_f, float16)
DO_MULADD_FP(gvec_vfma_s, float32_muladd_f, 32, FMA)
DO_MULADD_FP(gvec_vfma_d, float64_muladd_f, 64, FMA)
DO_MULADD(gvec_bfmla, bfloat16_muladd_f, bfloat16)

DO_MULADD(gvec_vfms_h, float16_mulsub_f, float16)
DO_MULADD_FP(gvec_vfms_s, float32_mulsub_f, 32, FMS)
DO_MULADD_FP(gvec_vfms_d, float64_mulsub_f, 64, FMS)
DO_MULADD(gvec_bfmls, bfloat16_mulsub_f, bfloat16)

DO_MULADD(gvec_ah_vfms_h, float16_ah_mulsub_f, float16)
DO_MULADD(gvec_ah_vfms_s, float32_ah_mulsub_f, float32)
DO_MULADD(gvec_ah_vfms_d, float64_ah_mulsub_f, float64)
DO_MULADD(gvec_ah_bfmls, bfloat16_ah_mulsub_f, bfloat16)

#undef DO_MULADD_FP
#undef DO_MULADD_FAST
#undef DO_MULADD

/*
 * SVE indexes each 128-bit segment separately. AdvSIMD can select the
 * high half of Vm even for a 64-bit result. Read mm before writing vd,
 * which may alias vm. Unsigned vectors wrap at the element width.
 */
#define IDX_MUL(A, P) (P)
#define IDX_MLA(A, P) ((A) + (P))
#define IDX_MLS(A, P) ((A) - (P))
#define IDX_PRODUCT(N, M) ((N) * (M))

#if defined(__x86_64__) && !defined(__SSE4_1__)
/* GCC otherwise scalarizes the two 32-bit products on SSE2. */
typedef uint32_t Vec2S __attribute__((vector_size(8)));

static inline Vec2S mul_idx_2s(Vec2S n, uint32_t m)
{
    __m128i x = _mm_cvtsi64_si128((uint64_t)n);
    __m128i p = _mm_mul_epu32(_mm_unpacklo_epi32(x, x), _mm_set1_epi32(m));

    return (Vec2S)_mm_cvtsi128_si64(_mm_shuffle_epi32(p, 0x08));
}
#else
#define mul_idx_2s IDX_PRODUCT
#endif

#define MUL_IDX_SEGMENT(TYPE, H, SIZE, OP, MUL) do {                        \
    typedef TYPE Vec __attribute__((vector_size(SIZE), aligned(1),          \
                                    may_alias));                            \
    TYPE mm = ((TYPE *)(vm + i))[H(idx)];                                   \
    Vec product = MUL(*(Vec *)(vn + i), mm);                                \
    *(Vec *)(vd + i) = OP(*(Vec *)(va + i), product);                       \
} while (0)

#define MUL_IDX_BODY(TYPE, H, OP, MUL8)                                     \
    intptr_t i = 0, oprsz = simd_oprsz(desc);                               \
    intptr_t idx = simd_data(desc);                                         \
    if (oprsz == 8) {                                                       \
        MUL_IDX_SEGMENT(TYPE, H, 8, OP, MUL8);                              \
    } else {                                                                \
        for (; i < oprsz; i += 16) {                                        \
            MUL_IDX_SEGMENT(TYPE, H, 16, OP, IDX_PRODUCT);                  \
        }                                                                   \
    }                                                                       \
    clear_tail(vd, oprsz, simd_maxsz(desc))

#define DO_MUL_IDX(SUFFIX, TYPE, H, MUL8)                                   \
void HELPER(gvec_mul_idx_##SUFFIX)(void *vd, void *vn, void *vm,            \
                                   uint32_t desc)                           \
{                                                                           \
    MUL_IDX_BODY(TYPE, H, IDX_MUL, MUL8);                                   \
}                                                                           \
void HELPER(gvec_mla_idx_##SUFFIX)(void *vd, void *vn, void *vm, void *va,  \
                                   uint32_t desc)                           \
{                                                                           \
    MUL_IDX_BODY(TYPE, H, IDX_MLA, MUL8);                                   \
}                                                                           \
void HELPER(gvec_mls_idx_##SUFFIX)(void *vd, void *vn, void *vm, void *va,  \
                                   uint32_t desc)                           \
{                                                                           \
    MUL_IDX_BODY(TYPE, H, IDX_MLS, MUL8);                                   \
}

DO_MUL_IDX(h, uint16_t, H2, IDX_PRODUCT)
DO_MUL_IDX(s, uint32_t, H4, mul_idx_2s)
DO_MUL_IDX(d, uint64_t, H8, IDX_PRODUCT)

#undef DO_MUL_IDX
#undef MUL_IDX_BODY
#undef MUL_IDX_SEGMENT
#undef mul_idx_2s
#undef IDX_PRODUCT
#undef IDX_MUL
#undef IDX_MLA
#undef IDX_MLS

#define DO_FMUL_IDX_FAST(NAME, ADD, MUL, TYPE, H, FAST)                    \
void HELPER(NAME)(void *vd, void *vn, void *vm,                            \
                  float_status *stat, uint32_t desc)                       \
{                                                                          \
    intptr_t i, j, oprsz = simd_oprsz(desc);                               \
    intptr_t segment = MIN(16, oprsz) / sizeof(TYPE);                      \
    intptr_t idx = simd_data(desc);                                        \
    TYPE *d = vd, *n = vn, *m = vm;                                        \
    if (!(FAST)) {                                                         \
        for (i = 0; i < oprsz / sizeof(TYPE); i += segment) {              \
            TYPE mm = m[H(i + idx)];                                       \
            for (j = 0; j < segment; j++) {                                \
                d[i + j] = ADD(d[i + j], MUL(n[i + j], mm, stat), stat);   \
            }                                                              \
        }                                                                  \
    }                                                                      \
    clear_tail(d, oprsz, simd_maxsz(desc));                                \
}

#define DO_FMUL_IDX(NAME, ADD, MUL, TYPE, H)                               \
    DO_FMUL_IDX_FAST(NAME, ADD, MUL, TYPE, H, false)

#define nop(N, M, S) (M)

DO_FMUL_IDX(gvec_fmul_idx_b16, nop, bfloat16_mul, float16, H2)
DO_FMUL_IDX(gvec_fmul_idx_h, nop, float16_mul, float16, H2)
DO_FMUL_IDX_FAST(gvec_fmul_idx_s, nop, float32_mul, float32, H4,
    vf32_fast(vd, vn, vm, NULL, stat, oprsz, VF32_MUL, idx))
DO_FMUL_IDX_FAST(gvec_fmul_idx_d, nop, float64_mul, float64, H8,
    vf64_fast(vd, vn, vm, NULL, stat, oprsz, VF64_MUL, idx))

#ifdef TARGET_AARCH64

DO_FMUL_IDX(gvec_fmulx_idx_h, nop, helper_advsimd_mulxh, float16, H2)
DO_FMUL_IDX(gvec_fmulx_idx_s, nop, helper_vfp_mulxs, float32, H4)
DO_FMUL_IDX(gvec_fmulx_idx_d, nop, helper_vfp_mulxd, float64, H8)

#endif

#undef nop

/*
 * Non-fused multiply-accumulate operations, for Neon. NB that unlike
 * the fused ops below they assume accumulate both from and into Vd.
 */
DO_FMUL_IDX(gvec_fmla_nf_idx_h, float16_add, float16_mul, float16, H2)
DO_FMUL_IDX(gvec_fmla_nf_idx_s, float32_add, float32_mul, float32, H4)
DO_FMUL_IDX(gvec_fmls_nf_idx_h, float16_sub, float16_mul, float16, H2)
DO_FMUL_IDX(gvec_fmls_nf_idx_s, float32_sub, float32_mul, float32, H4)

#undef DO_FMUL_IDX_FAST
#undef DO_FMUL_IDX

#define DO_FMLA_IDX_FAST(NAME, TYPE, H, NEGX, NEGF, FAST)                  \
void HELPER(NAME)(void *vd, void *vn, void *vm, void *va,                  \
                  float_status *stat, uint32_t desc)                       \
{                                                                          \
    intptr_t i, j, oprsz = simd_oprsz(desc);                               \
    intptr_t segment = MIN(16, oprsz) / sizeof(TYPE);                      \
    intptr_t idx = simd_data(desc);                                        \
    TYPE *d = vd, *n = vn, *m = vm, *a = va;                               \
    if (!(FAST)) {                                                         \
        for (i = 0; i < oprsz / sizeof(TYPE); i += segment) {              \
            TYPE mm = m[H(i + idx)];                                       \
            for (j = 0; j < segment; j++) {                                \
                d[i + j] = TYPE##_muladd(n[i + j] ^ NEGX, mm,              \
                                         a[i + j], NEGF, stat);            \
            }                                                              \
        }                                                                  \
    }                                                                      \
    clear_tail(d, oprsz, simd_maxsz(desc));                                \
}

#define DO_FMLA_IDX(NAME, TYPE, H, NEGX, NEGF)                             \
    DO_FMLA_IDX_FAST(NAME, TYPE, H, NEGX, NEGF, false)

DO_FMLA_IDX(gvec_fmla_idx_h, float16, H2, 0, 0)
DO_FMLA_IDX_FAST(gvec_fmla_idx_s, float32, H4, 0, 0,
    vf32_fast(vd, vn, vm, va, stat, oprsz, VF32_FMA, idx))
DO_FMLA_IDX_FAST(gvec_fmla_idx_d, float64, H8, 0, 0,
    vf64_fast(vd, vn, vm, va, stat, oprsz, VF64_FMA, idx))
DO_FMLA_IDX(gvec_bfmla_idx, bfloat16, H2, 0, 0)

DO_FMLA_IDX(gvec_fmls_idx_h, float16, H2, INT16_MIN, 0)
DO_FMLA_IDX_FAST(gvec_fmls_idx_s, float32, H4, INT32_MIN, 0,
    vf32_fast(vd, vn, vm, va, stat, oprsz, VF32_FMS, idx))
DO_FMLA_IDX_FAST(gvec_fmls_idx_d, float64, H8, INT64_MIN, 0,
    vf64_fast(vd, vn, vm, va, stat, oprsz, VF64_FMS, idx))
DO_FMLA_IDX(gvec_bfmls_idx, bfloat16, H2, INT16_MIN, 0)

DO_FMLA_IDX(gvec_ah_fmls_idx_h, float16, H2, 0, float_muladd_negate_product)
DO_FMLA_IDX(gvec_ah_fmls_idx_s, float32, H4, 0, float_muladd_negate_product)
DO_FMLA_IDX(gvec_ah_fmls_idx_d, float64, H8, 0, float_muladd_negate_product)
DO_FMLA_IDX(gvec_ah_bfmls_idx, bfloat16, H2, 0, float_muladd_negate_product)

#undef DO_FMLA_IDX_FAST
#undef DO_FMLA_IDX

/* Saturating doubleword add/sub with explicit guest overflow detection. */
#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline HostVector QEMU_ALWAYS_INLINE
sat64_vec(HostVector n, HostVector m, bool sign, bool sub, HostVector *qc)
{
#ifdef HAVE_A64_NEON
    uint64x2_t x = vreinterpretq_u64_u8(n);
    uint64x2_t y = vreinterpretq_u64_u8(m);
    uint64x2_t wrapped = sub ? x - y : x + y;
    uint64x2_t d;

    if (sign) {
        int64x2_t a = vreinterpretq_s64_u64(x);
        int64x2_t b = vreinterpretq_s64_u64(y);

        d = vreinterpretq_u64_s64(sub ? vqsubq_s64(a, b) : vqaddq_s64(a, b));
    } else {
        d = sub ? vqsubq_u64(x, y) : vqaddq_u64(x, y);
    }
    /* Saturating add/sub differs from wrapping exactly on overflow. */
    *qc |= vreinterpretq_u8_u64(d ^ wrapped);
    return vreinterpretq_u8_u64(d);
#else
    __m128i d = sub ? _mm_sub_epi64(n, m) : _mm_add_epi64(n, m);
    __m128i ov, sat;

    if (sign) {
        ov = (n ^ d) & (sub ? n ^ m : ~(n ^ m));
    } else if (sub) {
        ov = (~n & m) | (~(n ^ m) & d);
    } else {
        ov = (n & m) | ((n | m) & ~d);
    }
    sat = _mm_srai_epi32(_mm_shuffle_epi32(ov, _MM_SHUFFLE(3, 3, 1, 1)), 31);
    *qc |= sat;
    if (sign) {
        __m128i neg = _mm_shuffle_epi32(n, _MM_SHUFFLE(3, 3, 1, 1));
        __m128i limit = _mm_srai_epi32(neg, 31) ^ _mm_set1_epi64x(INT64_MAX);

        return (limit & sat) | _mm_andnot_si128(sat, d);
    }
    return sub ? _mm_andnot_si128(sat, d) : _mm_or_si128(d, sat);
#endif
}
#endif

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline HostVector QEMU_ALWAYS_INLINE
sat_vec(HostVector n, HostVector m, int bits, bool sn, bool sm, bool sub,
        HostVector *qc)
{
#ifdef HAVE_A64_NEON
#define SAT_CASE(B, N)                                                     \
    case B: {                                                              \
        typedef uint##B##x##N##_t U;                                       \
        typedef int##B##x##N##_t S;                                        \
        U wrap = sub ? (U)n - (U)m : (U)n + (U)m;                          \
        U r;                                                               \
        if (sn != sm) {                                                    \
            r = sn ? (U)vuqaddq_s##B((S)n, (U)m)                          \
                   : vsqaddq_u##B((U)n, (S)m);                             \
        } else if (sn) {                                                   \
            r = sub ? (U)vqsubq_s##B((S)n, (S)m)                          \
                    : (U)vqaddq_s##B((S)n, (S)m);                         \
        } else {                                                           \
            r = sub ? vqsubq_u##B((U)n, (U)m) : vqaddq_u##B((U)n, (U)m);  \
        }                                                                  \
        *qc |= (HostVector)(r ^ wrap);                                     \
        return (HostVector)r;                                              \
    }
    switch (bits) {
    SAT_CASE(8, 16)
    SAT_CASE(16, 8)
    SAT_CASE(32, 4)
    SAT_CASE(64, 2)
    default:
        g_assert_not_reached();
    }
#undef SAT_CASE
#else
    __m128i bias = _mm_setzero_si128();
    __m128i r, wrap;

    /*
     * Translate the accumulator into the second operand's signedness.
     * XOR with the sign bit shifts both clamp bounds by half the range.
     */
    if (sn != sm) {
        switch (bits) {
        case 8:
            bias = _mm_set1_epi8(INT8_MIN);
            break;
        case 16:
            bias = _mm_set1_epi16(INT16_MIN);
            break;
        case 32:
            bias = _mm_set1_epi32(INT32_MIN);
            break;
        default:
            bias = _mm_set1_epi64x(INT64_MIN);
            break;
        }
        n ^= bias;
    }
    if (bits == 8) {
        wrap = sub ? _mm_sub_epi8(n, m) : _mm_add_epi8(n, m);
        if (sm) {
            r = sub ? _mm_subs_epi8(n, m) : _mm_adds_epi8(n, m);
        } else {
            r = sub ? _mm_subs_epu8(n, m) : _mm_adds_epu8(n, m);
        }
        *qc |= ~_mm_cmpeq_epi8(r, wrap);
    } else if (bits == 16) {
        wrap = sub ? _mm_sub_epi16(n, m) : _mm_add_epi16(n, m);
        if (sm) {
            r = sub ? _mm_subs_epi16(n, m) : _mm_adds_epi16(n, m);
        } else {
            r = sub ? _mm_subs_epu16(n, m) : _mm_adds_epu16(n, m);
        }
        *qc |= ~_mm_cmpeq_epi16(r, wrap);
    } else if (bits == 32) {
        __m128i sat, limit;

        wrap = sub ? _mm_sub_epi32(n, m) : _mm_add_epi32(n, m);
        if (sm) {
            sat = _mm_srai_epi32((n ^ wrap) & (sub ? n ^ m : ~(n ^ m)), 31);
            limit = _mm_srai_epi32(n, 31) ^ _mm_set1_epi32(INT32_MAX);
        } else {
            __m128i top = _mm_set1_epi32(INT32_MIN);

            sat = _mm_cmpgt_epi32((sub ? m : n) ^ top,
                                  (sub ? n : wrap) ^ top);
            limit = _mm_set1_epi32(sub ? 0 : -1);
        }
        *qc |= sat;
        r = (limit & sat) | _mm_andnot_si128(sat, wrap);
    } else {
        r = sat64_vec(n, m, sm, sub, qc);
    }
    return r ^ bias;
#endif
}

#define DO_SAT(NAME, WTYPE, TYPEN, TYPEM, OP, MIN, MAX)                    \
void HELPER(NAME)(void *vd, void *vq, void *vn, void *vm, uint32_t desc)   \
{                                                                          \
    intptr_t size = simd_oprsz(desc);                                      \
    HostVector qc = { 0 };                                                 \
    if (sizeof(TYPEN) == 8 && likely(desc == (2 << SIMD_OPRSZ_SHIFT) + 1)) {\
        HostVector r = sat_vec(load_vec(vn, false), load_vec(vm, false),   \
                               64, TYPE_SIGNED(TYPEN), TYPE_SIGNED(TYPEM), \
                               false, &qc);                                \
        store_vec(vd, r, false);                                           \
        if (any_sat(qc)) {                                                 \
            *(uint32_t *)vq = 1;                                           \
        }                                                                  \
        return;                                                            \
    }                                                                      \
    for (intptr_t i = 0; i < size; i += 16) {                              \
        bool half = size == 8;                                             \
        HostVector n = load_vec(vn + i, half);                             \
        HostVector m = load_vec(vm + i, half);                             \
        HostVector r = sat_vec(n, m, sizeof(TYPEN) * 8, TYPE_SIGNED(TYPEN),\
                               TYPE_SIGNED(TYPEM), (0 OP 1) < 0, &qc);     \
        store_vec(vd + i, r, half);                                        \
    }                                                                      \
    if (any_sat(qc)) {                                                     \
        *(uint32_t *)vq = 1;                                               \
    }                                                                      \
    clear_tail(vd, size, simd_maxsz(desc));                                \
}
#else
#define DO_SAT(NAME, WTYPE, TYPEN, TYPEM, OP, MIN, MAX) \
void HELPER(NAME)(void *vd, void *vq, void *vn, void *vm, uint32_t desc)   \
{                                                                          \
    intptr_t i, oprsz = simd_oprsz(desc);                                  \
    TYPEN *d = vd, *n = vn; TYPEM *m = vm;                                 \
    bool q = false;                                                        \
    for (i = 0; i < oprsz / sizeof(TYPEN); i++) {                          \
        WTYPE dd = (WTYPE)n[i] OP m[i];                                    \
        if (dd < MIN) {                                                    \
            dd = MIN;                                                      \
            q = true;                                                      \
        } else if (dd > MAX) {                                             \
            dd = MAX;                                                      \
            q = true;                                                      \
        }                                                                  \
        d[i] = dd;                                                         \
    }                                                                      \
    if (q) {                                                               \
        uint32_t *qc = vq;                                                 \
        qc[0] = 1;                                                         \
    }                                                                      \
    clear_tail(d, oprsz, simd_maxsz(desc));                                \
}

#endif

DO_SAT(gvec_uqadd_b, int, uint8_t, uint8_t, +, 0, UINT8_MAX)
DO_SAT(gvec_uqadd_h, int, uint16_t, uint16_t, +, 0, UINT16_MAX)
DO_SAT(gvec_uqadd_s, int64_t, uint32_t, uint32_t, +, 0, UINT32_MAX)

DO_SAT(gvec_sqadd_b, int, int8_t, int8_t, +, INT8_MIN, INT8_MAX)
DO_SAT(gvec_sqadd_h, int, int16_t, int16_t, +, INT16_MIN, INT16_MAX)
DO_SAT(gvec_sqadd_s, int64_t, int32_t, int32_t, +, INT32_MIN, INT32_MAX)

DO_SAT(gvec_uqsub_b, int, uint8_t, uint8_t, -, 0, UINT8_MAX)
DO_SAT(gvec_uqsub_h, int, uint16_t, uint16_t, -, 0, UINT16_MAX)
DO_SAT(gvec_uqsub_s, int64_t, uint32_t, uint32_t, -, 0, UINT32_MAX)

DO_SAT(gvec_sqsub_b, int, int8_t, int8_t, -, INT8_MIN, INT8_MAX)
DO_SAT(gvec_sqsub_h, int, int16_t, int16_t, -, INT16_MIN, INT16_MAX)
DO_SAT(gvec_sqsub_s, int64_t, int32_t, int32_t, -, INT32_MIN, INT32_MAX)

DO_SAT(gvec_usqadd_b, int, uint8_t, int8_t, +, 0, UINT8_MAX)
DO_SAT(gvec_usqadd_h, int, uint16_t, int16_t, +, 0, UINT16_MAX)
DO_SAT(gvec_usqadd_s, int64_t, uint32_t, int32_t, +, 0, UINT32_MAX)

DO_SAT(gvec_suqadd_b, int, int8_t, uint8_t, +, INT8_MIN, INT8_MAX)
DO_SAT(gvec_suqadd_h, int, int16_t, uint16_t, +, INT16_MIN, INT16_MAX)
DO_SAT(gvec_suqadd_s, int64_t, int32_t, uint32_t, +, INT32_MIN, INT32_MAX)

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
DO_SAT(gvec_usqadd_d, void, uint64_t, int64_t, +, 0, UINT64_MAX)
DO_SAT(gvec_suqadd_d, void, int64_t, uint64_t, +, INT64_MIN, INT64_MAX)
#endif

#undef DO_SAT

static inline bool QEMU_ALWAYS_INLINE
sat64_lane(void *vd, void *vn, void *vm, bool sign, bool sub)
{
    bool sat = false;
    uint64_t n = *(uint64_t *)vn;
    uint64_t m = *(uint64_t *)vm;
    uint64_t d = sub ? n - m : n + m;

    if (sign) {
        if (((n ^ d) & (sub ? n ^ m : ~(n ^ m))) >> 63) {
            d = (n >> 63) + INT64_MAX;
            sat = true;
        }
    } else if (sub ? n < m : d < n) {
        d = sub ? 0 : UINT64_MAX;
        sat = true;
    }
    *(uint64_t *)vd = d;
    return sat;
}

static inline void QEMU_ALWAYS_INLINE
sat64(void *vd, uint32_t *vq, void *vn, void *vm, uint32_t desc,
      bool sign, bool sub)
{
    intptr_t i = 0, size;
    bool sat = false;

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
    HostVector qc = { 0 };

    if (likely(desc == (2 << SIMD_OPRSZ_SHIFT) + 1)) {
        HostVector r = sat64_vec(load_vec(vn, false), load_vec(vm, false),
                                 sign, sub, &qc);

        store_vec(vd, r, false);
        if (any_sat(qc)) {
            *vq = 1;
        }
        return;
    }
    if (desc == (2 << SIMD_OPRSZ_SHIFT)) {
        if (sat64_lane(vd, vn, vm, sign, sub)) {
            *vq = 1;
        }
        return;
    }
    size = simd_oprsz(desc);
    for (; i + 16 <= size; i += 16) {
        HostVector n = load_vec(vn + i, false);
        HostVector m = load_vec(vm + i, false);

        store_vec(vd + i, sat64_vec(n, m, sign, sub, &qc), false);
    }
    sat = any_sat(qc);
#else
    size = simd_oprsz(desc);
#endif
    for (; i < size; i += 8) {
        sat |= sat64_lane(vd + i, vn + i, vm + i, sign, sub);
    }
    if (sat) {
        *vq = 1;
    }
    clear_tail(vd, size, simd_maxsz(desc));
}

#define DO_SAT64(NAME, SIGN, SUB)                                         \
void HELPER(NAME)(void *vd, void *vq, void *vn, void *vm, uint32_t desc)  \
{                                                                         \
    sat64(vd, vq, vn, vm, desc, SIGN, SUB);                               \
}

DO_SAT64(gvec_uqadd_d, false, false)
DO_SAT64(gvec_uqsub_d, false, true)
DO_SAT64(gvec_sqadd_d, true, false)
DO_SAT64(gvec_sqsub_d, true, true)

#undef DO_SAT64

#if !defined(HAVE_A64_NEON) && !defined(HAVE_X86_SSE2)
void HELPER(gvec_usqadd_d)(void *vd, void *vq, void *vn,
                           void *vm, uint32_t desc)
{
    intptr_t i, oprsz = simd_oprsz(desc);
    uint64_t *d = vd, *n = vn, *m = vm;
    bool q = false;

    for (i = 0; i < oprsz / 8; i++) {
        uint64_t nn = n[i];
        int64_t mm = m[i];
        uint64_t dd = nn + mm;

        if (mm < 0) {
            if (nn < -(uint64_t)mm) {
                dd = 0;
                q = true;
            }
        } else {
            if (dd < nn) {
                dd = UINT64_MAX;
                q = true;
            }
        }
        d[i] = dd;
    }
    if (q) {
        uint32_t *qc = vq;
        qc[0] = 1;
    }
    clear_tail(d, oprsz, simd_maxsz(desc));
}

void HELPER(gvec_suqadd_d)(void *vd, void *vq, void *vn,
                           void *vm, uint32_t desc)
{
    intptr_t i, oprsz = simd_oprsz(desc);
    uint64_t *d = vd, *n = vn, *m = vm;
    bool q = false;

    for (i = 0; i < oprsz / 8; i++) {
        int64_t nn = n[i];
        uint64_t mm = m[i];
        int64_t dd = nn + mm;

        if (mm > (uint64_t)INT64_MAX - nn) {
            dd = INT64_MAX;
            q = true;
        }
        d[i] = dd;
    }
    if (q) {
        uint32_t *qc = vq;
        qc[0] = 1;
    }
    clear_tail(d, oprsz, simd_maxsz(desc));
}

#endif

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline HostVector QEMU_ALWAYS_INLINE
shr_vec(HostVector n, HostVector a, int shift, int bits, bool sign, bool round)
{
#ifdef HAVE_A64_NEON
#define SHR_CASE(B, N)                                                      \
    case B: {                                                               \
        int##B##x##N##_t s = vdupq_n_s##B(-shift);                          \
        uint##B##x##N##_t x = (uint##B##x##N##_t)n;                         \
        int##B##x##N##_t y = (int##B##x##N##_t)n;                           \
        if (sign) {                                                         \
            y = round ? vrshlq_s##B(y, s) : vshlq_s##B(y, s);              \
            x = (uint##B##x##N##_t)y;                                       \
        } else {                                                            \
            x = round ? vrshlq_u##B(x, s) : vshlq_u##B(x, s);              \
        }                                                                   \
        return (HostVector)(x + (uint##B##x##N##_t)a);                      \
    }
    switch (bits) {
    SHR_CASE(8, 16)
    SHR_CASE(16, 8)
    SHR_CASE(32, 4)
    SHR_CASE(64, 2)
    default:
        g_assert_not_reached();
    }
#undef SHR_CASE
#else
    __m128i s = _mm_cvtsi32_si128(shift);
    __m128i t = _mm_cvtsi32_si128(shift - 1);
    __m128i r;

    /* Take the rounding bit from the original value, even at full width. */
    switch (bits) {
    case 8: {
        __m128i mask = _mm_set1_epi8(255 >> shift);

        r = _mm_srl_epi16(n, s) & mask;
        if (sign) {
            r |= _mm_andnot_si128(mask, _mm_cmpgt_epi8(_mm_setzero_si128(), n));
        }
        if (round) {
            a = _mm_add_epi8(a, _mm_srl_epi16(n, t) & _mm_set1_epi8(1));
        }
        return _mm_add_epi8(a, r);
    }
    case 16:
        r = sign ? _mm_sra_epi16(n, s) : _mm_srl_epi16(n, s);
        if (round) {
            a = _mm_add_epi16(a, _mm_srl_epi16(n, t) & _mm_set1_epi16(1));
        }
        return _mm_add_epi16(a, r);
    case 32:
        r = sign ? _mm_sra_epi32(n, s) : _mm_srl_epi32(n, s);
        if (round) {
            a = _mm_add_epi32(a, _mm_srl_epi32(n, t) & _mm_set1_epi32(1));
        }
        return _mm_add_epi32(a, r);
    default:
        r = _mm_srl_epi64(n, s);
        if (sign) {
            __m128i hi = _mm_shuffle_epi32(n, _MM_SHUFFLE(3, 3, 1, 1));
            __m128i mask = _mm_srl_epi64(_mm_set1_epi32(-1), s);

            r |= _mm_andnot_si128(mask, _mm_srai_epi32(hi, 31));
        }
        if (round) {
            a = _mm_add_epi64(a, _mm_srl_epi64(n, t) & _mm_set1_epi64x(1));
        }
        return _mm_add_epi64(a, r);
    }
#endif
}

#define SHR_LOOP(TYPE, SIGN, ROUND, ACC)                                   \
    for (intptr_t i = 0; i < size; i += 16) {                               \
        bool half = size == 8;                                             \
        HostVector a = ACC ? load_vec(vd + i, half) : (HostVector){ 0 };   \
        HostVector n = load_vec(vn + i, half);                             \
        HostVector r = shr_vec(n, a, shift, sizeof(TYPE) * 8, SIGN, ROUND);\
        store_vec(vd + i, r, half);                                        \
    }
#else
#define SHR_LOOP(TYPE, SIGN, ROUND, ACC)                                   \
    TYPE *d = vd, *n = vn;                                                 \
    for (intptr_t i = 0; i < size / sizeof(TYPE); i++) {                    \
        TYPE t = n[i] >> (shift - ROUND);                                  \
        TYPE r = ROUND ? (t >> 1) + (t & 1) : t;                           \
        d[i] = ACC ? d[i] + r : r;                                         \
    }
#endif

#define DO_SHR(NAME, TYPE, SIGN, ROUND, ACC)                               \
void HELPER(NAME)(void *vd, void *vn, uint32_t desc)                       \
{                                                                          \
    intptr_t size = simd_oprsz(desc);                                      \
    int shift = simd_data(desc);                                           \
    SHR_LOOP(TYPE, SIGN, ROUND, ACC)                                       \
    clear_tail(vd, size, simd_maxsz(desc));                                \
}

#define DO_SHR_ALL(SUFFIX, BITS)                                           \
    DO_SHR(gvec_ssra_##SUFFIX, int##BITS##_t, true, false, true)           \
    DO_SHR(gvec_usra_##SUFFIX, uint##BITS##_t, false, false, true)         \
    DO_SHR(gvec_srshr_##SUFFIX, int##BITS##_t, true, true, false)          \
    DO_SHR(gvec_urshr_##SUFFIX, uint##BITS##_t, false, true, false)        \
    DO_SHR(gvec_srsra_##SUFFIX, int##BITS##_t, true, true, true)           \
    DO_SHR(gvec_ursra_##SUFFIX, uint##BITS##_t, false, true, true)

DO_SHR_ALL(b, 8)
DO_SHR_ALL(h, 16)
DO_SHR_ALL(s, 32)
DO_SHR_ALL(d, 64)

#undef DO_SHR_ALL
#undef DO_SHR
#undef SHR_LOOP

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
/* Shift whole 64-bit chunks. A repeated lane mask discards all bits
 * crossing element boundaries and preserves the unaffected bits of Vd. */
#define DO_SHIFT_INSERT(NAME, TYPE, OP)                                    \
void HELPER(NAME)(void *vd, void *vn, uint32_t desc)                       \
{                                                                          \
    typedef TYPE Vec __attribute__((vector_size(16)));                     \
    typedef uint64_t Chunks __attribute__((vector_size(16)));              \
    intptr_t size = simd_oprsz(desc);                                      \
    int shift = simd_data(desc);                                           \
    TYPE bits = (uint64_t)TYPE_MAXIMUM(TYPE) OP shift;                     \
    Vec mask = (Vec){ 0 } + bits;                                          \
    for (intptr_t i = 0; i < size; i += 16) {                              \
        bool half = size == 8;                                             \
        Chunks x = (Chunks)load_vec(vn + i, half);                         \
        Vec a = (Vec)load_vec(vd + i, half);                               \
        Vec r = (a & ~mask) | ((Vec)(x OP shift) & mask);                  \
        store_vec(vd + i, (HostVector)r, half);                            \
    }                                                                      \
    clear_tail(vd, size, simd_maxsz(desc));                                \
}

#define DO_SRI(NAME, TYPE) DO_SHIFT_INSERT(NAME, TYPE, >>)
#define DO_SLI(NAME, TYPE) DO_SHIFT_INSERT(NAME, TYPE, <<)
#else
#define DO_SRI(NAME, TYPE)                              \
void HELPER(NAME)(void *vd, void *vn, uint32_t desc)    \
{                                                       \
    intptr_t i, oprsz = simd_oprsz(desc);               \
    int shift = simd_data(desc);                        \
    TYPE *d = vd, *n = vn;                              \
    for (i = 0; i < oprsz / sizeof(TYPE); i++) {        \
        d[i] = deposit64(d[i], 0, sizeof(TYPE) * 8 - shift, n[i] >> shift); \
    }                                                   \
    clear_tail(d, oprsz, simd_maxsz(desc));             \
}

#define DO_SLI(NAME, TYPE)                              \
void HELPER(NAME)(void *vd, void *vn, uint32_t desc)    \
{                                                       \
    intptr_t i, oprsz = simd_oprsz(desc);               \
    int shift = simd_data(desc);                        \
    TYPE *d = vd, *n = vn;                              \
    for (i = 0; i < oprsz / sizeof(TYPE); i++) {        \
        d[i] = deposit64(d[i], shift, sizeof(TYPE) * 8 - shift, n[i]); \
    }                                                   \
    clear_tail(d, oprsz, simd_maxsz(desc));             \
}
#endif

DO_SRI(gvec_sri_b, uint8_t)
DO_SRI(gvec_sri_h, uint16_t)
DO_SRI(gvec_sri_s, uint32_t)
DO_SRI(gvec_sri_d, uint64_t)

DO_SLI(gvec_sli_b, uint8_t)
DO_SLI(gvec_sli_h, uint16_t)
DO_SLI(gvec_sli_s, uint32_t)
DO_SLI(gvec_sli_d, uint64_t)

#undef DO_SRI
#undef DO_SLI
#undef DO_SHIFT_INSERT

/*
 * Convert float16 to float32, raising no exceptions and
 * preserving exceptional values, including SNaN.
 * This is effectively an unpack+repack operation.
 */
static float32 float16_to_float32_by_bits(uint32_t f16, bool fz16)
{
    const int f16_bias = 15;
    const int f32_bias = 127;
    uint32_t sign = extract32(f16, 15, 1);
    uint32_t exp = extract32(f16, 10, 5);
    uint32_t frac = extract32(f16, 0, 10);

    if (exp == 0x1f) {
        /* Inf or NaN */
        exp = 0xff;
    } else if (exp == 0) {
        /* Zero or denormal.  */
        if (frac != 0) {
            if (fz16) {
                frac = 0;
            } else {
                /*
                 * Denormal; these are all normal float32.
                 * Shift the fraction so that the msb is at bit 11,
                 * then remove bit 11 as the implicit bit of the
                 * normalized float32.  Note that we still go through
                 * the shift for normal numbers below, to put the
                 * float32 fraction at the right place.
                 */
                int shift = clz32(frac) - 21;
                frac = (frac << shift) & 0x3ff;
                exp = f32_bias - f16_bias - shift + 1;
            }
        }
    } else {
        /* Normal number; adjust the bias.  */
        exp += f32_bias - f16_bias;
    }
    sign <<= 31;
    exp <<= 23;
    frac <<= 23 - 10;

    return sign | exp | frac;
}

static uint64_t load4_f16(uint64_t *ptr, int is_q, int is_2)
{
    /*
     * Branchless load of u32[0], u64[0], u32[1], or u64[1].
     * Load the 2nd qword iff is_q & is_2.
     * Shift to the 2nd dword iff !is_q & is_2.
     * For !is_q & !is_2, the upper bits of the result are garbage.
     */
    return ptr[is_q & is_2] >> ((is_2 & ~is_q) << 5);
}

/*
 * Note that FMLAL requires oprsz == 8 or oprsz == 16,
 * as there is not yet SVE versions that might use blocking.
 */

static void do_fmlal(float32 *d, void *vn, void *vm,
                     CPUARMState *env, uint32_t desc,
                     ARMFPStatusFlavour fpst_idx,
                     uint64_t negx, int negf)
{
    float_status *fpst = &env->vfp.fp_status[fpst_idx];
    bool fz16 = env->vfp.fpcr & FPCR_FZ16;
    intptr_t i, oprsz = simd_oprsz(desc);
    int is_2 = extract32(desc, SIMD_DATA_SHIFT + 1, 1);
    int is_q = oprsz == 16;
    uint64_t n_4, m_4;

    /*
     * Pre-load all of the f16 data, avoiding overlap issues.
     * Negate all inputs for AH=0 FMLSL at once.
     */
    n_4 = load4_f16(vn, is_q, is_2) ^ negx;
    m_4 = load4_f16(vm, is_q, is_2);

    for (i = 0; i < oprsz / 4; i++) {
        float32 n_1 = float16_to_float32_by_bits(n_4 >> (i * 16), fz16);
        float32 m_1 = float16_to_float32_by_bits(m_4 >> (i * 16), fz16);
        d[H4(i)] = float32_muladd(n_1, m_1, d[H4(i)], negf, fpst);
    }
    clear_tail(d, oprsz, simd_maxsz(desc));
}

void HELPER(gvec_fmlal_a32)(void *vd, void *vn, void *vm,
                            CPUARMState *env, uint32_t desc)
{
    bool is_s = extract32(desc, SIMD_DATA_SHIFT, 1);
    uint64_t negx = is_s ? 0x8000800080008000ull : 0;

    do_fmlal(vd, vn, vm, env, desc, FPST_STD, negx, 0);
}

void HELPER(gvec_fmlal_a64)(void *vd, void *vn, void *vm,
                            CPUARMState *env, uint32_t desc)
{
    bool is_s = extract32(desc, SIMD_DATA_SHIFT, 1);
    uint64_t negx = 0;
    int negf = 0;

    if (is_s) {
        if (env->vfp.fpcr & FPCR_AH) {
            negf = float_muladd_negate_product;
        } else {
            negx = 0x8000800080008000ull;
        }
    }
    do_fmlal(vd, vn, vm, env, desc, FPST_A64, negx, negf);
}

void HELPER(sve2_fmlal_zzzw_s)(void *vd, void *vn, void *vm, void *va,
                               CPUARMState *env, uint32_t desc)
{
    intptr_t i, oprsz = simd_oprsz(desc);
    bool is_s = extract32(desc, SIMD_DATA_SHIFT, 1);
    intptr_t sel = extract32(desc, SIMD_DATA_SHIFT + 1, 1) * sizeof(float16);
    bool za = extract32(desc, SIMD_DATA_SHIFT + 2, 1);
    float_status *status = &env->vfp.fp_status[za ? FPST_ZA : FPST_A64];
    bool fz16 = env->vfp.fpcr & FPCR_FZ16;
    int negx = 0, negf = 0;

    if (is_s) {
        if (env->vfp.fpcr & FPCR_AH) {
            negf = float_muladd_negate_product;
        } else {
            negx = 0x8000;
        }
    }

    for (i = 0; i < oprsz; i += sizeof(float32)) {
        float16 nn_16 = *(float16 *)(vn + H1_2(i + sel)) ^ negx;
        float16 mm_16 = *(float16 *)(vm + H1_2(i + sel));
        float32 nn = float16_to_float32_by_bits(nn_16, fz16);
        float32 mm = float16_to_float32_by_bits(mm_16, fz16);
        float32 aa = *(float32 *)(va + H1_4(i));

        *(float32 *)(vd + H1_4(i)) = float32_muladd(nn, mm, aa, negf, status);
    }
}

static void do_fmlal_idx(float32 *d, void *vn, void *vm,
                         CPUARMState *env, uint32_t desc,
                         ARMFPStatusFlavour fpst_idx,
                         uint64_t negx, int negf)
{
    float_status *fpst = &env->vfp.fp_status[fpst_idx];
    bool fz16 = env->vfp.fpcr & FPCR_FZ16;
    intptr_t i, oprsz = simd_oprsz(desc);
    int is_2 = extract32(desc, SIMD_DATA_SHIFT + 1, 1);
    int index = extract32(desc, SIMD_DATA_SHIFT + 2, 3);
    int is_q = oprsz == 16;
    uint64_t n_4;
    float32 m_1;

    /*
     * Pre-load all of the f16 data, avoiding overlap issues.
     * Negate all inputs for AH=0 FMLSL at once.
     */
    n_4 = load4_f16(vn, is_q, is_2) ^ negx;
    m_1 = float16_to_float32_by_bits(((float16 *)vm)[H2(index)], fz16);

    for (i = 0; i < oprsz / 4; i++) {
        float32 n_1 = float16_to_float32_by_bits(n_4 >> (i * 16), fz16);
        d[H4(i)] = float32_muladd(n_1, m_1, d[H4(i)], negf, fpst);
    }
    clear_tail(d, oprsz, simd_maxsz(desc));
}

void HELPER(gvec_fmlal_idx_a32)(void *vd, void *vn, void *vm,
                                CPUARMState *env, uint32_t desc)
{
    bool is_s = extract32(desc, SIMD_DATA_SHIFT, 1);
    uint64_t negx = is_s ? 0x8000800080008000ull : 0;

    do_fmlal_idx(vd, vn, vm, env, desc, FPST_STD, negx, 0);
}

void HELPER(gvec_fmlal_idx_a64)(void *vd, void *vn, void *vm,
                                CPUARMState *env, uint32_t desc)
{
    bool is_s = extract32(desc, SIMD_DATA_SHIFT, 1);
    uint64_t negx = 0;
    int negf = 0;

    if (is_s) {
        if (env->vfp.fpcr & FPCR_AH) {
            negf = float_muladd_negate_product;
        } else {
            negx = 0x8000800080008000ull;
        }
    }
    do_fmlal_idx(vd, vn, vm, env, desc, FPST_A64, negx, negf);
}

void HELPER(sve2_fmlal_zzxw_s)(void *vd, void *vn, void *vm, void *va,
                               CPUARMState *env, uint32_t desc)
{
    intptr_t i, j, oprsz = simd_oprsz(desc);
    bool is_s = extract32(desc, SIMD_DATA_SHIFT, 1);
    intptr_t sel = extract32(desc, SIMD_DATA_SHIFT + 1, 1) * sizeof(float16);
    bool za = extract32(desc, SIMD_DATA_SHIFT + 2, 1);
    intptr_t idx = extract32(desc, SIMD_DATA_SHIFT + 3, 3) * sizeof(float16);
    float_status *status = &env->vfp.fp_status[za ? FPST_ZA : FPST_A64];
    bool fz16 = env->vfp.fpcr & FPCR_FZ16;
    int negx = 0, negf = 0;

    if (is_s) {
        if (env->vfp.fpcr & FPCR_AH) {
            negf = float_muladd_negate_product;
        } else {
            negx = 0x8000;
        }
    }
    for (i = 0; i < oprsz; i += 16) {
        float16 mm_16 = *(float16 *)(vm + i + idx);
        float32 mm = float16_to_float32_by_bits(mm_16, fz16);

        for (j = 0; j < 16; j += sizeof(float32)) {
            float16 nn_16 = *(float16 *)(vn + H1_2(i + j + sel)) ^ negx;
            float32 nn = float16_to_float32_by_bits(nn_16, fz16);
            float32 aa = *(float32 *)(va + H1_4(i + j));

            *(float32 *)(vd + H1_4(i + j)) =
                float32_muladd(nn, mm, aa, negf, status);
        }
    }
}

/*
 * 8x8->8 polynomial multiply.
 *
 * Polynomial multiplication is like integer multiplication except the
 * partial products are XORed, not added.
 *
 * TODO: expose this as a generic vector operation, as it is a common
 * crypto building block.
 */
#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline HostVector pmul_bytes(HostVector n, HostVector m)
{
#ifdef HAVE_A64_NEON
    return vreinterpretq_u8_p8(vmulq_p8(vreinterpretq_p8_u8(n),
                                         vreinterpretq_p8_u8(m)));
#else
    /* Horner's rule in GF(2)[x] modulo x^8. PADDB isolates each byte. */
    __m128i r = _mm_setzero_si128();

#pragma GCC unroll 8
    for (int i = 0; i < 8; i++) {
        __m128i top = _mm_cmpgt_epi8(_mm_setzero_si128(), n);

        r = _mm_add_epi8(r, r) ^ (top & m);
        n = _mm_add_epi8(n, n);
    }
    return r;
#endif
}
#endif

void HELPER(gvec_pmul_b)(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t size = simd_oprsz(desc);

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
    for (intptr_t i = 0; i < size; i += 16) {
        bool half = size - i == 8;
        HostVector n = load_vec(vn + i, half);
        HostVector m = load_vec(vm + i, half);

        store_vec(vd + i, pmul_bytes(n, m), half);
    }
#else
    uint64_t *d = vd, *n = vn, *m = vm;

    for (intptr_t i = 0; i < size / 8; i++) {
        d[i] = clmul_8x8_low(n[i], m[i]);
    }
#endif
    clear_tail(vd, size, simd_maxsz(desc));
}

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
/* Keep both halves of the product in a SIMD register through the store. */
static void ATTR_CLMUL_ACCEL
pmull_blocks(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t hi = simd_data(desc);
    uint64_t *n = (uint64_t *)vn + hi;
    uint64_t *m = (uint64_t *)vm + hi;
    intptr_t size;

    if (likely(extract32(desc, 0, SIMD_DATA_SHIFT) ==
               (2 << SIMD_OPRSZ_SHIFT) + 1)) {
        Int128 p = clmul_64_accel(n[0], m[0]);

        memcpy(vd, &p, sizeof(p));
        return;
    }
    size = simd_oprsz(desc);
    for (intptr_t i = 0; i < size; i += 16) {
        Int128 p = clmul_64_accel(n[i / 8], m[i / 8]);

        memcpy(vd + i, &p, sizeof(p));
    }
    clear_tail(vd, size, simd_maxsz(desc));
}
#endif

#ifdef HAVE_X86_SSE2
/*
 * Without PCLMULQDQ, form the four 32x32 carry-less products in parallel.
 * The two cross products contribute only to bits 32 through 94.
 */
static inline Int128 pmull_sse2(uint64_t n, uint64_t m)
{
    __m128i x = _mm_cvtsi64_si128(n);
    __m128i y = _mm_unpacklo_epi32(_mm_cvtsi64_si128(m), _mm_setzero_si128());
    __m128i swapped = _mm_shuffle_epi32(y, _MM_SHUFFLE(1, 0, 3, 2));
    __m128i direct = _mm_setzero_si128();
    __m128i cross = _mm_setzero_si128();
    union { __m128i v; Int128 i; } result;

    x = _mm_unpacklo_epi32(x, x);
#pragma GCC unroll 4
    for (int i = 0; i < 32; i++) {
        __m128i mask = _mm_srai_epi32(x, 31);

        direct = _mm_add_epi64(direct, direct) ^ (mask & y);
        cross = _mm_add_epi64(cross, cross) ^ (mask & swapped);
        x = _mm_add_epi32(x, x);
    }
    cross ^= _mm_srli_si128(cross, 8);
    cross = _mm_unpacklo_epi64(cross, _mm_setzero_si128());
    result.v = direct ^ _mm_slli_si128(cross, 4);
    return result.i;
}
#endif

/* Keep the software loop's register saves off the accelerated path. */
static void __attribute__((noinline))
pmull_fallback(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t size = simd_oprsz(desc);
    intptr_t hi = simd_data(desc);
    uint64_t *d = vd, *n = vn, *m = vm;

    for (intptr_t i = 0; i < size / 8; i += 2) {
#ifdef HAVE_X86_SSE2
        Int128 r = pmull_sse2(n[i + hi], m[i + hi]);
#elif defined(HAVE_A64_NEON)
        Int128 r = clmul_64_gen(n[i + hi], m[i + hi]);
#else
        Int128 r = clmul_64(n[i + hi], m[i + hi]);
#endif
        d[i] = int128_getlo(r);
        d[i + 1] = int128_gethi(r);
    }
    clear_tail(d, size, simd_maxsz(desc));
}

/* 64x64->128 polynomial multiply, selecting one lane per 128-bit block. */
void HELPER(gvec_pmull_q)(void *vd, void *vn, void *vm, uint32_t desc)
{
#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
    if (HAVE_CLMUL_ACCEL) {
        pmull_blocks(vd, vn, vm, desc);
        return;
    }
#endif
    pmull_fallback(vd, vn, vm, desc);
}

void HELPER(neon_pmull_h)(void *vd, void *vn, void *vm, uint32_t desc)
{
    int hi = simd_data(desc);
    uint64_t *d = vd, *n = vn, *m = vm;
    uint64_t nn = n[hi], mm = m[hi];

    d[0] = clmul_8x4_packed(nn, mm);
    nn >>= 32;
    mm >>= 32;
    d[1] = clmul_8x4_packed(nn, mm);

    clear_tail(d, 16, simd_maxsz(desc));
}

#ifdef TARGET_AARCH64
void HELPER(sve2_pmull_h)(void *vd, void *vn, void *vm, uint32_t desc)
{
    int shift = simd_data(desc) * 8;
    intptr_t i, opr_sz = simd_oprsz(desc);
    uint64_t *d = vd, *n = vn, *m = vm;

    for (i = 0; i < opr_sz / 8; ++i) {
        d[i] = clmul_8x4_even(n[i] >> shift, m[i] >> shift);
    }
}

void HELPER(sve2_pmull_d)(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t sel = H4(simd_data(desc));
    intptr_t i, opr_sz = simd_oprsz(desc);
    uint32_t *n = vn, *m = vm;
    uint64_t *d = vd;

    for (i = 0; i < opr_sz / 8; ++i) {
        d[i] = clmul_32(n[2 * i + sel], m[2 * i + sel]);
    }
}
#endif

#define DO_CMP0(NAME, TYPE, OP)                         \
void HELPER(NAME)(void *vd, void *vn, uint32_t desc)    \
{                                                       \
    intptr_t i, opr_sz = simd_oprsz(desc);              \
    for (i = 0; i < opr_sz; i += sizeof(TYPE)) {        \
        TYPE nn = *(TYPE *)(vn + i);                    \
        *(TYPE *)(vd + i) = -(nn OP 0);                 \
    }                                                   \
    clear_tail(vd, opr_sz, simd_maxsz(desc));           \
}

DO_CMP0(gvec_ceq0_b, int8_t, ==)
DO_CMP0(gvec_clt0_b, int8_t, <)
DO_CMP0(gvec_cle0_b, int8_t, <=)
DO_CMP0(gvec_cgt0_b, int8_t, >)
DO_CMP0(gvec_cge0_b, int8_t, >=)

DO_CMP0(gvec_ceq0_h, int16_t, ==)
DO_CMP0(gvec_clt0_h, int16_t, <)
DO_CMP0(gvec_cle0_h, int16_t, <=)
DO_CMP0(gvec_cgt0_h, int16_t, >)
DO_CMP0(gvec_cge0_h, int16_t, >=)

#undef DO_CMP0

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline HostVector abd_vec(HostVector n, HostVector m, HostVector a,
                                 int bits, bool sign)
{
#ifdef HAVE_A64_NEON
    switch (bits) {
    case 8:
        return sign ? (HostVector)vabaq_s8((int8x16_t)a, (int8x16_t)n,
                                           (int8x16_t)m)
                    : vabaq_u8(a, n, m);
    case 16:
        return sign ? (HostVector)vabaq_s16((int16x8_t)a, (int16x8_t)n,
                                            (int16x8_t)m)
                    : (HostVector)vabaq_u16((uint16x8_t)a, (uint16x8_t)n,
                                            (uint16x8_t)m);
    default:
        return sign ? (HostVector)vabaq_s32((int32x4_t)a, (int32x4_t)n,
                                            (int32x4_t)m)
                    : (HostVector)vabaq_u32((uint32x4_t)a, (uint32x4_t)n,
                                            (uint32x4_t)m);
    }
#else
    __m128i diff, neg;

    /* Bias both inputs into the domain of the host comparison. */
    if (bits == 8) {
        if (sign) {
            n = _mm_xor_si128(n, _mm_set1_epi8(INT8_MIN));
            m = _mm_xor_si128(m, _mm_set1_epi8(INT8_MIN));
        }
        diff = _mm_sub_epi8(_mm_max_epu8(n, m), _mm_min_epu8(n, m));
        return _mm_add_epi8(a, diff);
    }
    if (bits == 16) {
        if (!sign) {
            n = _mm_xor_si128(n, _mm_set1_epi16(INT16_MIN));
            m = _mm_xor_si128(m, _mm_set1_epi16(INT16_MIN));
        }
        diff = _mm_sub_epi16(_mm_max_epi16(n, m), _mm_min_epi16(n, m));
        return _mm_add_epi16(a, diff);
    }
    if (!sign) {
        n = _mm_xor_si128(n, _mm_set1_epi32(INT32_MIN));
        m = _mm_xor_si128(m, _mm_set1_epi32(INT32_MIN));
    }
    neg = _mm_cmpgt_epi32(m, n);
    diff = _mm_xor_si128(_mm_sub_epi32(n, m), neg);
    return _mm_add_epi32(a, _mm_sub_epi32(diff, neg));
#endif
}

static inline bool QEMU_ALWAYS_INLINE
abd_blocks(void *vd, void *vn, void *vm, intptr_t size,
           int bits, bool sign, bool acc)
{
    if (bits == 64) {
        return false;
    }
    for (intptr_t i = 0; i < size; i += 16) {
        bool half = size - i == 8;
        HostVector n = load_vec(vn + i, half);
        HostVector m = load_vec(vm + i, half);
        HostVector a = acc ? load_vec(vd + i, half) : (HostVector){ 0 };

        store_vec(vd + i, abd_vec(n, m, a, bits, sign), half);
    }
    return true;
}
#else
#define abd_blocks(...) false
#endif

#define DO_ABD(NAME, TYPE, ACC)                                            \
void HELPER(NAME)(void *vd, void *vn, void *vm, uint32_t desc)             \
{                                                                          \
    intptr_t size = simd_oprsz(desc);                                      \
    TYPE *d = vd, *n = vn, *m = vm;                                        \
                                                                           \
    if (!abd_blocks(vd, vn, vm, size, sizeof(TYPE) * 8,                    \
                    TYPE_SIGNED(TYPE), ACC)) {                             \
        for (intptr_t i = 0; i < size / sizeof(TYPE); ++i) {               \
            TYPE diff = n[i] < m[i] ? m[i] - n[i] : n[i] - m[i];           \
            d[i] = ACC ? d[i] + diff : diff;                               \
        }                                                                  \
    }                                                                      \
    clear_tail(d, size, simd_maxsz(desc));                                 \
}

DO_ABD(gvec_sabd_b, int8_t, false)
DO_ABD(gvec_sabd_h, int16_t, false)
DO_ABD(gvec_sabd_s, int32_t, false)
DO_ABD(gvec_sabd_d, int64_t, false)
DO_ABD(gvec_uabd_b, uint8_t, false)
DO_ABD(gvec_uabd_h, uint16_t, false)
DO_ABD(gvec_uabd_s, uint32_t, false)
DO_ABD(gvec_uabd_d, uint64_t, false)
DO_ABD(gvec_saba_b, int8_t, true)
DO_ABD(gvec_saba_h, int16_t, true)
DO_ABD(gvec_saba_s, int32_t, true)
DO_ABD(gvec_saba_d, int64_t, true)
DO_ABD(gvec_uaba_b, uint8_t, true)
DO_ABD(gvec_uaba_h, uint16_t, true)
DO_ABD(gvec_uaba_s, uint32_t, true)
DO_ABD(gvec_uaba_d, uint64_t, true)

#undef DO_ABD

/* Pairwise results concatenate all pairs of N, then all pairs of M. */
#ifdef HAVE_X86_SSE2
static inline void pair_split(__m128i n, __m128i m, int bits,
                              __m128i *even, __m128i *odd)
{
    switch (bits) {
    case 8:
        *even = _mm_packus_epi16(_mm_and_si128(n, _mm_set1_epi16(255)),
                                 _mm_and_si128(m, _mm_set1_epi16(255)));
        *odd = _mm_packus_epi16(_mm_srli_epi16(n, 8), _mm_srli_epi16(m, 8));
        break;
    case 16:
        *even = _mm_packs_epi32(_mm_srai_epi32(_mm_slli_epi32(n, 16), 16),
                                _mm_srai_epi32(_mm_slli_epi32(m, 16), 16));
        *odd = _mm_packs_epi32(_mm_srai_epi32(n, 16), _mm_srai_epi32(m, 16));
        break;
    case 32:
        *even = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(n),
                                                _mm_castsi128_ps(m), 0x88));
        *odd = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(n),
                                               _mm_castsi128_ps(m), 0xdd));
        break;
    default:
        *even = _mm_unpacklo_epi64(n, m);
        *odd = _mm_unpackhi_epi64(n, m);
        break;
    }
}

static inline __m128i __attribute__((target("sse4.1")))
pair_minmax_s(__m128i x, __m128i y, bool sign, bool max)
{
    if (sign) {
        return max ? _mm_max_epi32(x, y) : _mm_min_epi32(x, y);
    }
    return max ? _mm_max_epu32(x, y) : _mm_min_epu32(x, y);
}

enum PairOp { PAIR_ADD, PAIR_MAX, PAIR_MIN };

static inline __m128i QEMU_ALWAYS_INLINE
pair_sse2(__m128i n, __m128i m, int bits, bool sign, enum PairOp op)
{
    __m128i x, y, bias, r;
    bool max = op == PAIR_MAX;

    pair_split(n, m, bits, &x, &y);
    if (op == PAIR_ADD) {
        switch (bits) {
        case 8:
            return _mm_add_epi8(x, y);
        case 16:
            return _mm_add_epi16(x, y);
        case 32:
            return _mm_add_epi32(x, y);
        default:
            return _mm_add_epi64(x, y);
        }
    }
    if (bits == 32 && (cpuinfo & CPUINFO_SSE41)) {
        return pair_minmax_s(x, y, sign, max);
    }
    if (bits == 8) {
        bias = _mm_set1_epi8(sign ? INT8_MIN : 0);
    } else if (bits == 16) {
        bias = _mm_set1_epi16(sign ? 0 : INT16_MIN);
    } else {
        bias = _mm_set1_epi32(sign ? 0 : INT32_MIN);
    }
    x = _mm_xor_si128(x, bias);
    y = _mm_xor_si128(y, bias);
    if (bits == 8) {
        r = max ? _mm_max_epu8(x, y) : _mm_min_epu8(x, y);
    } else if (bits == 16) {
        r = max ? _mm_max_epi16(x, y) : _mm_min_epi16(x, y);
    } else {
        __m128i take_x = max ? _mm_cmpgt_epi32(x, y) : _mm_cmpgt_epi32(y, x);

        r = _mm_or_si128(_mm_and_si128(take_x, x), _mm_andnot_si128(take_x, y));
    }
    return _mm_xor_si128(r, bias);
}
#define PAIR_VEC(N, M, TYPE, VTYPE, OP, SUFFIX)                            \
    pair_sse2(N, M, sizeof(TYPE) * 8, TYPE_SIGNED(TYPE), PAIR_##OP)
#elif defined(HAVE_A64_NEON)
#define PAIR_ADD vpaddq
#define PAIR_MAX vpmaxq
#define PAIR_MIN vpminq
#define PAIR_NEON(FN, SUFFIX) glue(FN, SUFFIX)
#define PAIR_VEC(N, M, TYPE, VTYPE, OP, SUFFIX)                            \
    (HostVector)PAIR_NEON(PAIR_##OP, SUFFIX)((VTYPE)N, (VTYPE)M)
#endif

#ifdef PAIR_VEC
/* For 8 bytes, concatenate the sources before pairing the low half. */
static inline HostVector pair_join(HostVector n, HostVector m)
{
#ifdef HAVE_A64_NEON
    return vcombine_u8(vget_low_u8(n), vget_low_u8(m));
#else
    return _mm_unpacklo_epi64(n, m);
#endif
}

#endif

static inline bool QEMU_ALWAYS_INLINE
fp_pair_fast(void *vd, void *vn, void *vm, float_status *s,
             intptr_t size, bool wide, int op)
{
#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
    HostVector n, m, x, y;

    if (!fp_short_ok(s, size, wide, op)) {
        return false;
    }
    n = load_vec(vn, size == 8);
    m = load_vec(vm, size == 8);
    if (size == 8) {
        n = pair_join(n, m);
    }
#ifdef HAVE_A64_NEON
    if (wide) {
        x = (HostVector)vuzp1q_u64((uint64x2_t)n, (uint64x2_t)m);
        y = (HostVector)vuzp2q_u64((uint64x2_t)n, (uint64x2_t)m);
    } else {
        x = (HostVector)vuzp1q_u32((uint32x4_t)n, (uint32x4_t)m);
        y = (HostVector)vuzp2q_u32((uint32x4_t)n, (uint32x4_t)m);
    }
#else
    pair_split(n, m, wide ? 64 : 32, &x, &y);
#endif
    return fp_short(vd, x, y, NULL, s, size, wide, op);
#else
    return false;
#endif
}

#define DO_3OP_PAIR_FAST(NAME, FUNC, TYPE, H, OP)                           \
void HELPER(NAME)(void *vd, void *vn, void *vm,                            \
                  float_status *stat, uint32_t desc)                       \
{                                                                          \
    ARMVectorReg scratch;                                                  \
    intptr_t oprsz = simd_oprsz(desc);                                     \
    intptr_t half = oprsz / sizeof(TYPE) / 2;                              \
    TYPE *d = vd, *n = vn, *m = vm;                                        \
    if ((OP) >= 0 && fp_pair_fast(vd, vn, vm, stat, oprsz,                \
                                  sizeof(TYPE) == 8, OP)) {                \
        clear_tail(vd, oprsz, simd_maxsz(desc));                           \
        return;                                                            \
    }                                                                      \
    if (unlikely(d == m)) {                                                \
        m = memcpy(&scratch, m, oprsz);                                    \
    }                                                                      \
    for (intptr_t i = 0; i < half; ++i) {                                  \
        d[H(i)] = FUNC(n[H(i * 2)], n[H(i * 2 + 1)], stat);                \
    }                                                                      \
    for (intptr_t i = 0; i < half; ++i) {                                  \
        d[H(i + half)] = FUNC(m[H(i * 2)], m[H(i * 2 + 1)], stat);         \
    }                                                                      \
    clear_tail(d, oprsz, simd_maxsz(desc));                                \
}

#define DO_3OP_PAIR(NAME, FUNC, TYPE, H) \
    DO_3OP_PAIR_FAST(NAME, FUNC, TYPE, H, -1)

DO_3OP_PAIR(gvec_faddp_h, float16_add, float16, H2)
DO_3OP_PAIR_FAST(gvec_faddp_s, float32_add, float32, H4, VF32_ADD)
DO_3OP_PAIR_FAST(gvec_faddp_d, float64_add, float64, , VF32_ADD)

DO_3OP_PAIR(gvec_fmaxp_h, float16_max, float16, H2)
DO_3OP_PAIR_FAST(gvec_fmaxp_s, float32_max, float32, H4, VF_MAX)
DO_3OP_PAIR_FAST(gvec_fmaxp_d, float64_max, float64, , VF_MAX)

DO_3OP_PAIR(gvec_fminp_h, float16_min, float16, H2)
DO_3OP_PAIR_FAST(gvec_fminp_s, float32_min, float32, H4, VF_MIN)
DO_3OP_PAIR_FAST(gvec_fminp_d, float64_min, float64, , VF_MIN)

DO_3OP_PAIR(gvec_fmaxnump_h, float16_maxnum, float16, H2)
DO_3OP_PAIR_FAST(gvec_fmaxnump_s, float32_maxnum, float32, H4, VF_MAX)
DO_3OP_PAIR_FAST(gvec_fmaxnump_d, float64_maxnum, float64, , VF_MAX)

DO_3OP_PAIR(gvec_fminnump_h, float16_minnum, float16, H2)
DO_3OP_PAIR_FAST(gvec_fminnump_s, float32_minnum, float32, H4, VF_MIN)
DO_3OP_PAIR_FAST(gvec_fminnump_d, float64_minnum, float64, , VF_MIN)

#ifdef TARGET_AARCH64
DO_3OP_PAIR(gvec_ah_fmaxp_h, helper_vfp_ah_maxh, float16, H2)
DO_3OP_PAIR(gvec_ah_fmaxp_s, helper_vfp_ah_maxs, float32, H4)
DO_3OP_PAIR(gvec_ah_fmaxp_d, helper_vfp_ah_maxd, float64, )

DO_3OP_PAIR(gvec_ah_fminp_h, helper_vfp_ah_minh, float16, H2)
DO_3OP_PAIR(gvec_ah_fminp_s, helper_vfp_ah_mins, float32, H4)
DO_3OP_PAIR(gvec_ah_fminp_d, helper_vfp_ah_mind, float64, )
#endif

#undef DO_3OP_PAIR_FAST
#undef DO_3OP_PAIR

#ifdef PAIR_VEC
#define PAIR_SHORT(TYPE, VTYPE, OP, SUFFIX) do {                           \
    if (oprsz == 16 || (oprsz == 8 && sizeof(TYPE) < 8)) {                \
        bool small = oprsz == 8;                                          \
        HostVector x = load_vec(vn, small);                               \
        HostVector y = load_vec(vm, small);                               \
        if (small) {                                                      \
            x = pair_join(x, y);                                          \
        }                                                                 \
        store_vec(vd, PAIR_VEC(x, y, TYPE, VTYPE, OP, SUFFIX), small);    \
        clear_tail(vd, oprsz, simd_maxsz(desc));                           \
        return;                                                           \
    }                                                                     \
} while (0)
#else
#define PAIR_SHORT(TYPE, VTYPE, OP, SUFFIX)
#endif

#define DO_3OP_PAIR(NAME, FUNC, TYPE, H, VTYPE, SUFFIX) \
void HELPER(NAME)(void *vd, void *vn, void *vm, uint32_t desc)  \
{                                                               \
    ARMVectorReg scratch;                                       \
    intptr_t oprsz = simd_oprsz(desc);                          \
    intptr_t half = oprsz / sizeof(TYPE) / 2;                   \
    TYPE *d = vd, *n = vn, *m = vm;                             \
    PAIR_SHORT(TYPE, VTYPE, FUNC, SUFFIX);                      \
    if (unlikely(d == m)) {                                     \
        m = memcpy(&scratch, m, oprsz);                         \
    }                                                           \
    for (intptr_t i = 0; i < half; ++i) {                       \
        d[H(i)] = FUNC(n[H(i * 2)], n[H(i * 2 + 1)]);           \
    }                                                           \
    for (intptr_t i = 0; i < half; ++i) {                       \
        d[H(i + half)] = FUNC(m[H(i * 2)], m[H(i * 2 + 1)]);    \
    }                                                           \
    clear_tail(d, oprsz, simd_maxsz(desc));                     \
}

#define ADD(A, B) (A + B)
DO_3OP_PAIR(gvec_addp_b, ADD, uint8_t, H1, uint8x16_t, _u8)
DO_3OP_PAIR(gvec_addp_h, ADD, uint16_t, H2, uint16x8_t, _u16)
DO_3OP_PAIR(gvec_addp_s, ADD, uint32_t, H4, uint32x4_t, _u32)
DO_3OP_PAIR(gvec_addp_d, ADD, uint64_t, , uint64x2_t, _u64)
#undef  ADD

DO_3OP_PAIR(gvec_smaxp_b, MAX, int8_t, H1, int8x16_t, _s8)
DO_3OP_PAIR(gvec_smaxp_h, MAX, int16_t, H2, int16x8_t, _s16)
DO_3OP_PAIR(gvec_smaxp_s, MAX, int32_t, H4, int32x4_t, _s32)

DO_3OP_PAIR(gvec_umaxp_b, MAX, uint8_t, H1, uint8x16_t, _u8)
DO_3OP_PAIR(gvec_umaxp_h, MAX, uint16_t, H2, uint16x8_t, _u16)
DO_3OP_PAIR(gvec_umaxp_s, MAX, uint32_t, H4, uint32x4_t, _u32)

DO_3OP_PAIR(gvec_sminp_b, MIN, int8_t, H1, int8x16_t, _s8)
DO_3OP_PAIR(gvec_sminp_h, MIN, int16_t, H2, int16x8_t, _s16)
DO_3OP_PAIR(gvec_sminp_s, MIN, int32_t, H4, int32x4_t, _s32)

DO_3OP_PAIR(gvec_uminp_b, MIN, uint8_t, H1, uint8x16_t, _u8)
DO_3OP_PAIR(gvec_uminp_h, MIN, uint16_t, H2, uint16x8_t, _u16)
DO_3OP_PAIR(gvec_uminp_s, MIN, uint32_t, H4, uint32x4_t, _u32)

#undef PAIR_SHORT
#undef PAIR_VEC
#undef PAIR_NEON
#undef PAIR_ADD
#undef PAIR_MIN
#undef PAIR_MAX
#undef DO_3OP_PAIR

#define DO_HALF_FIXED(NAME, FUNC, OP)                                      \
void HELPER(NAME)(void *vd, void *vn, float_status *stat, uint32_t desc)   \
{                                                                          \
    int scale = simd_data(desc);                                           \
    HALF_LOOP(NULL, OP, scale, float_round_to_zero,                        \
              FUNC(n[j], scale, stat));                                    \
}

#define DO_HALF_RMODE(NAME, FUNC, OP)                                      \
void HELPER(NAME)(void *vd, void *vn, float_status *stat, uint32_t desc)   \
{                                                                          \
    int mode = simd_data(desc);                                            \
    FloatRoundMode prev = get_float_rounding_mode(stat);                   \
    set_float_rounding_mode(mode, stat);                                   \
    HALF_LOOP(NULL, OP, 0, mode, FUNC(n[j], 0, stat));                     \
    set_float_rounding_mode(prev, stat);                                   \
}

#define DO_VCVT_FIXED_FAST(NAME, FUNC, TYPE, FAST)                          \
    void HELPER(NAME)(void *vd, void *vn, float_status *stat, uint32_t desc)\
    {                                                                       \
        intptr_t i, oprsz = simd_oprsz(desc);                               \
        int shift = simd_data(desc);                                        \
        TYPE *d = vd, *n = vn;                                              \
        float_status *fpst = stat;                                          \
        if (!(FAST)) {                                                      \
            for (i = 0; i < oprsz / sizeof(TYPE); i++) {                    \
                d[i] = FUNC(n[i], shift, fpst);                             \
            }                                                               \
        }                                                                   \
        clear_tail(d, oprsz, simd_maxsz(desc));                             \
    }

#define DO_VCVT_FIXED(NAME, FUNC, TYPE)                                     \
    DO_VCVT_FIXED_FAST(NAME, FUNC, TYPE, false)

DO_VCVT_FIXED(gvec_vcvt_sd, helper_vfp_sqtod, uint64_t)
DO_VCVT_FIXED(gvec_vcvt_ud, helper_vfp_uqtod, uint64_t)
DO_VCVT_FIXED_FAST(gvec_vcvt_sf, helper_vfp_sltos, uint32_t,
                   !shift && vf32_convert(vd, vn, fpst, oprsz, false))
DO_VCVT_FIXED(gvec_vcvt_uf, helper_vfp_ultos, uint32_t)
DO_HALF_FIXED(gvec_vcvt_sh, helper_vfp_shtoh, HALF_STOH)
DO_HALF_FIXED(gvec_vcvt_uh, helper_vfp_uhtoh, HALF_UTOH)

DO_VCVT_FIXED(gvec_vcvt_rz_ds, helper_vfp_tosqd_round_to_zero, uint64_t)
DO_VCVT_FIXED(gvec_vcvt_rz_du, helper_vfp_touqd_round_to_zero, uint64_t)
DO_VCVT_FIXED_FAST(gvec_vcvt_rz_fs, helper_vfp_tosls_round_to_zero, uint32_t,
                   !shift && vf32_convert(vd, vn, fpst, oprsz, true))
DO_VCVT_FIXED(gvec_vcvt_rz_fu, helper_vfp_touls_round_to_zero, uint32_t)
DO_HALF_FIXED(gvec_vcvt_rz_hs, helper_vfp_toshh_round_to_zero, HALF_TOS)
DO_HALF_FIXED(gvec_vcvt_rz_hu, helper_vfp_touhh_round_to_zero, HALF_TOU)

#undef DO_VCVT_FIXED_FAST
#undef DO_VCVT_FIXED

#define DO_VCVT_RMODE_FAST(NAME, FUNC, TYPE, FAST)                          \
    void HELPER(NAME)(void *vd, void *vn, float_status *fpst, uint32_t desc)\
    {                                                                       \
        intptr_t i, oprsz = simd_oprsz(desc);                               \
        uint32_t rmode = simd_data(desc);                                   \
        uint32_t prev_rmode = get_float_rounding_mode(fpst);                \
        TYPE *d = vd, *n = vn;                                              \
        if (!(FAST)) {                                                      \
            set_float_rounding_mode(rmode, fpst);                           \
            for (i = 0; i < oprsz / sizeof(TYPE); i++) {                    \
                d[i] = FUNC(n[i], 0, fpst);                                 \
            }                                                               \
            set_float_rounding_mode(prev_rmode, fpst);                      \
        }                                                                   \
        clear_tail(d, oprsz, simd_maxsz(desc));                             \
    }

#define DO_VCVT_RMODE(NAME, FUNC, TYPE)                                     \
    DO_VCVT_RMODE_FAST(NAME, FUNC, TYPE, false)

DO_VCVT_RMODE(gvec_vcvt_rm_sd, helper_vfp_tosqd, uint64_t)
DO_VCVT_RMODE(gvec_vcvt_rm_ud, helper_vfp_touqd, uint64_t)
DO_VCVT_RMODE_FAST(gvec_vcvt_rm_ss, helper_vfp_tosls, uint32_t,
                   rmode == float_round_to_zero &&
                   vf32_convert(vd, vn, fpst, oprsz, true))
DO_VCVT_RMODE(gvec_vcvt_rm_us, helper_vfp_touls, uint32_t)
DO_HALF_RMODE(gvec_vcvt_rm_sh, helper_vfp_toshh, HALF_TOS)
DO_HALF_RMODE(gvec_vcvt_rm_uh, helper_vfp_touhh, HALF_TOU)

#undef DO_VCVT_RMODE_FAST
#undef DO_VCVT_RMODE
#undef DO_HALF_FIXED
#undef DO_HALF_RMODE
#undef HALF_LOOP

#define DO_VRINT_RMODE(NAME, FUNC, TYPE)                                \
    void HELPER(NAME)(void *vd, void *vn, float_status *fpst, uint32_t desc) \
    {                                                                   \
        intptr_t i, oprsz = simd_oprsz(desc);                           \
        uint32_t rmode = simd_data(desc);                               \
        uint32_t prev_rmode = get_float_rounding_mode(fpst);            \
        TYPE *d = vd, *n = vn;                                          \
        set_float_rounding_mode(rmode, fpst);                           \
        for (i = 0; i < oprsz / sizeof(TYPE); i++) {                    \
            d[i] = FUNC(n[i], fpst);                                    \
        }                                                               \
        set_float_rounding_mode(prev_rmode, fpst);                      \
        clear_tail(d, oprsz, simd_maxsz(desc));                         \
    }

DO_VRINT_RMODE(gvec_vrint_rm_h, helper_rinth, uint16_t)
DO_VRINT_RMODE(gvec_vrint_rm_s, helper_rints, uint32_t)

#undef DO_VRINT_RMODE

#ifdef TARGET_AARCH64
#ifdef HAVE_A64_NEON
static inline HostVector tblx_neon(CPUARMState *env, unsigned rn,
                                   unsigned len, HostVector idx,
                                   HostVector dest, bool tbx)
{
    /* Z registers have a larger stride than the 16-byte table chunks. */
    uint8x16x4_t t;

    t.val[0] = vld1q_u8((const uint8_t *)aa64_vfp_qreg(env, rn));
    if (len == 16) {
        return tbx ? vqtbx1q_u8(dest, t.val[0], idx)
                   : vqtbl1q_u8(t.val[0], idx);
    }
    t.val[1] = vld1q_u8((const uint8_t *)aa64_vfp_qreg(env, (rn + 1) & 31));
    if (len == 32) {
        uint8x16x2_t pair = { { t.val[0], t.val[1] } };

        return tbx ? vqtbx2q_u8(dest, pair, idx) : vqtbl2q_u8(pair, idx);
    }
    t.val[2] = vld1q_u8((const uint8_t *)aa64_vfp_qreg(env, (rn + 2) & 31));
    if (len == 48) {
        uint8x16x3_t triple = { { t.val[0], t.val[1], t.val[2] } };

        return tbx ? vqtbx3q_u8(dest, triple, idx) : vqtbl3q_u8(triple, idx);
    }
    t.val[3] = vld1q_u8((const uint8_t *)aa64_vfp_qreg(env, (rn + 3) & 31));
    return tbx ? vqtbx4q_u8(dest, t, idx) : vqtbl4q_u8(t, idx);
}
#elif defined(HAVE_X86_SSE2)
static inline __m128i __attribute__((target("ssse3")))
tbl_part(CPUARMState *env, unsigned rn, unsigned part, __m128i idx)
{
    __m128i table = load_vec(aa64_vfp_qreg(env, (rn + part) & 31), false);
    /*
     * Wrap subtraction maps this register to 0..15. Saturating
     * addition preserves the low nibble there and sets bit 7 for
     * every other index, including 128..255 and wrapped negatives.
     */
    __m128i local = _mm_sub_epi8(idx, _mm_set1_epi8(part * 16));
    __m128i ctrl = _mm_adds_epu8(local, _mm_set1_epi8(0x70));

    return _mm_shuffle_epi8(table, ctrl);
}

static void __attribute__((target("ssse3")))
tblx_ssse3(void *vd, void *vm, CPUARMState *env, uint32_t desc)
{
    unsigned rn = extract32(desc, SIMD_DATA_SHIFT, 5);
    unsigned len = desc >> (SIMD_DATA_SHIFT + 6);
    intptr_t size = simd_oprsz(desc);
    bool half = size == 8;
    __m128i idx = load_vec(vm, half);
    __m128i result = tbl_part(env, rn, 0, idx);

    /* Constant offsets avoid a second PSHUFB to broadcast each offset. */
    if (len >= 32) {
        result = _mm_or_si128(result, tbl_part(env, rn, 1, idx));
    }
    if (len >= 48) {
        result = _mm_or_si128(result, tbl_part(env, rn, 2, idx));
    }
    if (len == 64) {
        result = _mm_or_si128(result, tbl_part(env, rn, 3, idx));
    }
    if (extract32(desc, SIMD_DATA_SHIFT + 5, 1)) {
        __m128i excess = _mm_subs_epu8(idx, _mm_set1_epi8(len - 1));
        __m128i valid = _mm_cmpeq_epi8(excess, _mm_setzero_si128());
        __m128i keep = _mm_andnot_si128(valid, load_vec(vd, half));

        result = _mm_or_si128(result, keep);
    }
    store_vec(vd, result, half);
    clear_tail(vd, size, simd_maxsz(desc));
}
#endif

void HELPER(simd_tblx)(void *vd, void *vm, CPUARMState *env, uint32_t desc)
{
#ifdef HAVE_X86_SSE2
    if (__builtin_cpu_supports("ssse3")) {
        tblx_ssse3(vd, vm, env, desc);
        return;
    }
#endif
    size_t oprsz = simd_oprsz(desc);
    uint32_t rn = extract32(desc, SIMD_DATA_SHIFT, 5);
    bool is_tbx = extract32(desc, SIMD_DATA_SHIFT + 5, 1);
    uint32_t table_len = desc >> (SIMD_DATA_SHIFT + 6);

#ifdef HAVE_A64_NEON
    bool half = oprsz == 8;
    HostVector idx = load_vec(vm, half);
    HostVector dest = is_tbx ? load_vec(vd, half) : (HostVector){ 0 };
    HostVector r = tblx_neon(env, rn, table_len, idx, dest, is_tbx);

    store_vec(vd, r, half);
    clear_tail(vd, oprsz, simd_maxsz(desc));
#else
    const uint8_t *indices = vm;
    union {
        uint8_t b[16];
        uint64_t d[2];
    } result;

    /*
     * We must construct the final result in a temp, lest the output
     * overlaps the input table.  For TBL, begin with zero; for TBX,
     * begin with the original register contents.  Note that we always
     * copy 16 bytes here to avoid an extra branch; clearing the high
     * bits of the register for oprsz == 8 is handled below.
     */
    if (is_tbx) {
        memcpy(&result, vd, 16);
    } else {
        memset(&result, 0, 16);
    }

    for (size_t i = 0; i < oprsz; ++i) {
        uint32_t index = indices[H1(i)];

        if (index < table_len) {
            /*
             * Convert index (a byte offset into the virtual table
             * which is a series of 128-bit vectors concatenated)
             * into the correct register element, bearing in mind
             * that the table can wrap around from V31 to V0.
             */
            const uint8_t *table = (const uint8_t *)
                aa64_vfp_qreg(env, (rn + (index >> 4)) % 32);
            result.b[H1(i)] = table[H1(index % 16)];
        }
    }

    memcpy(vd, &result, 16);
    clear_tail(vd, oprsz, simd_maxsz(desc));
#endif
}
#endif

/*
 * NxN -> N highpart multiply
 *
 * TODO: expose this as a generic vector operation.
 */

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
static inline HostVector QEMU_ALWAYS_INLINE
mul_high_vec(HostVector n, HostVector m, int bits, bool sign)
{
#ifdef HAVE_A64_NEON
    /* Select the high half of each widening product in lane order. */
#define MUL_HIGH(N, M, SUF, WIDE, SHIFT)                                  \
    do {                                                                  \
        __typeof__(vdupq_n_##SUF(0)) x = (N), y = (M);                    \
        __typeof__(vdupq_n_##WIDE(0)) lo, hi;                            \
        lo = vmull_##SUF(vget_low_##SUF(x), vget_low_##SUF(y));           \
        hi = vmull_high_##SUF(x, y);                                      \
        return (HostVector)vshrn_high_n_##WIDE(                           \
            vshrn_n_##WIDE(lo, SHIFT), hi, SHIFT);                        \
    } while (0)
    if (bits == 8) {
        if (sign) {
            MUL_HIGH((int8x16_t)n, (int8x16_t)m, s8, s16, 8);
        }
        MUL_HIGH(n, m, u8, u16, 8);
    } else if (bits == 16) {
        if (sign) {
            MUL_HIGH((int16x8_t)n, (int16x8_t)m, s16, s32, 16);
        }
        MUL_HIGH((uint16x8_t)n, (uint16x8_t)m, u16, u32, 16);
    } else {
        if (sign) {
            MUL_HIGH((int32x4_t)n, (int32x4_t)m, s32, s64, 32);
        }
        MUL_HIGH((uint32x4_t)n, (uint32x4_t)m, u32, u64, 32);
    }
#undef MUL_HIGH
#else
    if (bits == 8) {
        /* Align each byte pair at bit 8, so PMULHW gives the full product. */
        __m128i mask = _mm_set1_epi16(-256);
        __m128i x = _mm_slli_epi16(n, 8);
        __m128i y = _mm_slli_epi16(m, 8);
        __m128i e = sign ? _mm_mulhi_epi16(x, y) : _mm_mulhi_epu16(x, y);
        __m128i o = sign ? _mm_mulhi_epi16(n & mask, m & mask)
                         : _mm_mulhi_epu16(n & mask, m & mask);

        return _mm_srli_epi16(e, 8) | (o & mask);
    } else if (bits == 16) {
        return sign ? _mm_mulhi_epi16(n, m) : _mm_mulhi_epu16(n, m);
    } else {
        __m128i e, o;

        if (sign) {
            widen_mul_s(n, m, false, &e, &o);
        } else {
            e = _mm_mul_epu32(n, m);
            o = _mm_mul_epu32(_mm_srli_epi64(n, 32), _mm_srli_epi64(m, 32));
        }
        return _mm_srli_epi64(e, 32) |
               (o & _mm_set1_epi64x(-INT64_C(4294967296)));
    }
#endif
}

static inline void QEMU_ALWAYS_INLINE
mul_high(void *vd, void *vn, void *vm, uint32_t desc, int bits, bool sign)
{
    intptr_t size;

    if (likely(desc == (2 << SIMD_OPRSZ_SHIFT) + 1)) {
        HostVector r = mul_high_vec(load_vec(vn, false), load_vec(vm, false),
                                    bits, sign);
        store_vec(vd, r, false);
        return;
    }
    if (desc == (2 << SIMD_OPRSZ_SHIFT)) {
        HostVector r = mul_high_vec(load_vec(vn, true), load_vec(vm, true),
                                    bits, sign);

        store_vec(vd, r, true);
        return;
    }
    if (desc == (2 << SIMD_OPRSZ_SHIFT) + 3) {
        for (int i = 0; i < 32; i += 16) {
            HostVector n = load_vec(vn + i, false);
            HostVector m = load_vec(vm + i, false);

            store_vec(vd + i, mul_high_vec(n, m, bits, sign), false);
        }
        return;
    }
    size = simd_oprsz(desc);
    for (intptr_t i = 0; i < size; i += 16) {
        bool half = size - i == 8;
        HostVector n = load_vec(vn + i, half);
        HostVector m = load_vec(vm + i, half);

        store_vec(vd + i, mul_high_vec(n, m, bits, sign), half);
    }
    clear_tail(vd, size, simd_maxsz(desc));
}

#define DO_MUL_HIGH(NAME, TYPE, WIDE, BITS, SIGN)                         \
void HELPER(NAME)(void *vd, void *vn, void *vm, uint32_t desc)            \
{                                                                         \
    mul_high(vd, vn, vm, desc, BITS, SIGN);                               \
}
#else
#define DO_MUL_HIGH(NAME, TYPE, WIDE, BITS, SIGN)                         \
void HELPER(NAME)(void *vd, void *vn, void *vm, uint32_t desc)            \
{                                                                         \
    intptr_t size = simd_oprsz(desc);                                     \
    TYPE *d = vd, *n = vn, *m = vm;                                      \
    for (intptr_t i = 0; i < size / sizeof(TYPE); i++) {                 \
        d[i] = ((WIDE)n[i] * m[i]) >> BITS;                               \
    }                                                                     \
    clear_tail(vd, size, simd_maxsz(desc));                               \
}
#endif

DO_MUL_HIGH(gvec_smulh_b, int8_t, int32_t, 8, true)
DO_MUL_HIGH(gvec_smulh_h, int16_t, int32_t, 16, true)
DO_MUL_HIGH(gvec_smulh_s, int32_t, int64_t, 32, true)
DO_MUL_HIGH(gvec_umulh_b, uint8_t, uint32_t, 8, false)
DO_MUL_HIGH(gvec_umulh_h, uint16_t, uint32_t, 16, false)
DO_MUL_HIGH(gvec_umulh_s, uint32_t, uint64_t, 32, false)

#undef DO_MUL_HIGH

/*
 * Neither NEON nor AVX2 has a packed 64x64 multiply high. Unroll the
 * common lengths so the compiler can issue independent native products.
 */
static inline uint64_t mul_high_lane_d(uint64_t n, uint64_t m, bool sign)
{
    uint64_t lo, hi;

    if (sign) {
        muls64(&lo, &hi, n, m);
    } else {
        mulu64(&lo, &hi, n, m);
    }
    return hi;
}

static inline void QEMU_ALWAYS_INLINE
mul_high_d(void *vd, void *vn, void *vm, uint32_t desc, bool sign)
{
    uint64_t *d = vd, *n = vn, *m = vm;
    intptr_t size;

    if (likely(desc == (2 << SIMD_OPRSZ_SHIFT) + 1)) {
        uint64_t a = mul_high_lane_d(n[0], m[0], sign);
        uint64_t b = mul_high_lane_d(n[1], m[1], sign);

        d[0] = a;
        d[1] = b;
        return;
    }
    if (desc == (2 << SIMD_OPRSZ_SHIFT)) {
        d[0] = mul_high_lane_d(n[0], m[0], sign);
        return;
    }
    if (desc == (2 << SIMD_OPRSZ_SHIFT) + 3) {
#pragma GCC unroll 4
        for (int i = 0; i < 4; i++) {
            d[i] = mul_high_lane_d(n[i], m[i], sign);
        }
        return;
    }
    size = simd_oprsz(desc);
    for (intptr_t i = 0; i < size / 8; ++i) {
        d[i] = mul_high_lane_d(n[i], m[i], sign);
    }
    clear_tail(vd, size, simd_maxsz(desc));
}

void HELPER(gvec_smulh_d)(void *vd, void *vn, void *vm, uint32_t desc)
{
    mul_high_d(vd, vn, vm, desc, true);
}

void HELPER(gvec_umulh_d)(void *vd, void *vn, void *vm, uint32_t desc)
{
    mul_high_d(vd, vn, vm, desc, false);
}

void HELPER(gvec_xar_d)(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc) / 8;
    int shr = simd_data(desc);
    uint64_t *d = vd, *n = vn, *m = vm;

    for (i = 0; i < opr_sz; ++i) {
        d[i] = ror64(n[i] ^ m[i], shr);
    }
    clear_tail(d, opr_sz * 8, simd_maxsz(desc));
}

/*
 * BFloat16 Dot Product
 */

bool is_ebf(CPUARMState *env, float_status *statusp, float_status *oddstatusp)
{
    /*
     * For BFDOT, BFMMLA, etc, the behaviour depends on FPCR.EBF.
     * For EBF = 0, we ignore the FPCR bits which determine rounding
     * mode and denormal-flushing, and we do unfused multiplies and
     * additions with intermediate rounding of all products and sums.
     * For EBF = 1, we honour FPCR rounding mode and denormal-flushing bits,
     * and we perform a fused two-way sum-of-products without intermediate
     * rounding of the products.
     * In either case, we don't set fp exception flags.
     *
     * EBF is AArch64 only, so even if it's set in the FPCR it has
     * no effect on AArch32 instructions.
     */
    bool ebf = is_a64(env) && env->vfp.fpcr & FPCR_EBF;

    *statusp = env->vfp.fp_status[is_a64(env) ? FPST_A64 : FPST_A32];
    set_default_nan_mode(true, statusp);

    if (ebf) {
        /* EBF=1 needs to do a step with round-to-odd semantics */
        *oddstatusp = *statusp;
        set_float_rounding_mode(float_round_to_odd, oddstatusp);
    } else {
        set_flush_to_zero(true, statusp);
        set_flush_inputs_to_zero(true, statusp);
        set_float_rounding_mode(float_round_to_odd_inf, statusp);
    }
    return ebf;
}

float32 bfdotadd(float32 sum, uint32_t e1, uint32_t e2, float_status *fpst)
{
    float32 t1, t2;

    /*
     * Extract each BFloat16 from the element pair, and shift
     * them such that they become float32.
     */
    t1 = float32_mul(e1 << 16, e2 << 16, fpst);
    t2 = float32_mul(e1 & 0xffff0000u, e2 & 0xffff0000u, fpst);
    t1 = float32_add(t1, t2, fpst);
    t1 = float32_add(sum, t1, fpst);

    return t1;
}

float32 bfdotadd_ebf(float32 sum, uint32_t e1, uint32_t e2,
                     float_status *fpst, float_status *fpst_odd)
{
    float32 s1r = e1 << 16;
    float32 s1c = e1 & 0xffff0000u;
    float32 s2r = e2 << 16;
    float32 s2c = e2 & 0xffff0000u;
    float32 t32;

    /* C.f. FPProcessNaNs4 */
    if (float32_is_any_nan(s1r) || float32_is_any_nan(s1c) ||
        float32_is_any_nan(s2r) || float32_is_any_nan(s2c)) {
        if (float32_is_signaling_nan(s1r, fpst)) {
            t32 = s1r;
        } else if (float32_is_signaling_nan(s1c, fpst)) {
            t32 = s1c;
        } else if (float32_is_signaling_nan(s2r, fpst)) {
            t32 = s2r;
        } else if (float32_is_signaling_nan(s2c, fpst)) {
            t32 = s2c;
        } else if (float32_is_any_nan(s1r)) {
            t32 = s1r;
        } else if (float32_is_any_nan(s1c)) {
            t32 = s1c;
        } else if (float32_is_any_nan(s2r)) {
            t32 = s2r;
        } else {
            t32 = s2c;
        }
        /*
         * FPConvertNaN(FPProcessNaN(t32)) will be done as part
         * of the final addition below.
         */
    } else {
        /*
         * Compare f16_dotadd() in sme_helper.c, but here we have
         * bfloat16 inputs. In particular that means that we do not
         * want the FPCR.FZ16 flush semantics, so we use the normal
         * float_status for the input handling here.
         */
        float64 e1r = float32_to_float64(s1r, fpst);
        float64 e1c = float32_to_float64(s1c, fpst);
        float64 e2r = float32_to_float64(s2r, fpst);
        float64 e2c = float32_to_float64(s2c, fpst);
        float64 t64;

        /*
         * The ARM pseudocode function FPDot performs both multiplies
         * and the add with a single rounding operation.  Emulate this
         * by performing the first multiply in round-to-odd, then doing
         * the second multiply as fused multiply-add, and rounding to
         * float32 all in one step.
         */
        t64 = float64_mul(e1r, e2r, fpst_odd);
        t64 = float64r32_muladd(e1c, e2c, t64, 0, fpst);

        /* This conversion is exact, because we've already rounded. */
        t32 = float64_to_float32(t64, fpst);
    }

    /* The final accumulation step is not fused. */
    return float32_add(sum, t32, fpst);
}

enum BFOperation { BF_DOT, BF_MMLA, BF_MLAL };

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
/*
 * FastTwoSum recovers the exact residual of a nearest-even sum if the
 * larger magnitude is subtracted first. For round-to-odd, leave exact
 * and odd results alone. Otherwise move one encoding towards the exact
 * sum, decreasing the magnitude when the residual has the opposite sign.
 */
static inline FloatVec bf_add(FloatVec x, FloatVec y, float_status *s)
{
    FloatVec sum = x + y;
    WordVec bits = (WordVec)sum;
    WordVec a = (WordVec)x, b = (WordVec)y;
    WordVec swap = (WordVec)((a & INT32_MAX) < (b & INT32_MAX));
    WordVec both = (a ^ b) & swap;
    FloatVec large = (FloatVec)(a ^ both);
    FloatVec small = (FloatVec)(b ^ both);
    FloatVec err = small - (sum - large);
    WordVec lost = (WordVec)(err != 0);

    if (s) {
        if (any_sat((HostVector)lost)) {
            float_raise(float_flag_inexact, s);
        }
        return sum;
    } else {
        WordVec down = (WordVec)((SignedWordVec)(bits ^ (WordVec)err) < 0);

        return (FloatVec)(bits + ((down | 1) & lost &
                                   (WordVec)((bits & 1) == 0)));
    }
}

static inline WordVec bf_widen(WordVec x, bool high)
{
    return high ? x & 0xffff0000u : x << 16;
}

static inline FloatVec bf_dot_vec(WordVec n, WordVec m, FloatVec a)
{
    FloatVec lo = (FloatVec)bf_widen(n, false) * (FloatVec)bf_widen(m, false);
    FloatVec hi = (FloatVec)bf_widen(n, true) * (FloatVec)bf_widen(m, true);

    return bf_add(a, bf_add(lo, hi, NULL), NULL);
}

static inline WordVec bf_invalid(WordVec x)
{
    WordVec mag = x & INT32_MAX;

    return (WordVec)((mag != 0) & ((mag - (95u << 23)) >= (64u << 23)));
}

static inline WordVec bf_pair_invalid(WordVec x)
{
    HalfVec mag = (HalfVec)x & 0x7fff;

    return (WordVec)((mag != 0) & ((mag - (95 << 7)) >= (64 << 7)));
}

/*
 * Accept zero and magnitudes in [2^-32, 2^32). A BF16 product has at
 * most 16 significant bits and is a multiple of 2^-78. All intermediate
 * sums and residuals stay normal or zero. Thus both the separate products
 * and the product in a fused BFMLAL are exact, even without host FMA.
 *
 * Return the number of complete FP32 lanes committed. On a rejected
 * segment the original loop resumes before any of its inputs are changed.
 */
static inline intptr_t QEMU_ALWAYS_INLINE
bf_prefix(void *vd, void *vn, void *vm, void *va, intptr_t size,
          enum BFOperation op, int index, bool high, bool neg, float_status *s)
{
    intptr_t i = 0;
    bool half = size == 8;
    FloatVec result = { 0 };

    if (op == BF_MLAL && s->float_rounding_mode != float_round_nearest_even) {
        return 0;
    }
#ifdef HAVE_A64_NEON
    uint64_t fpcr, fpsr;

    asm volatile("mrs %0, fpcr" : "=r"(fpcr) :: "memory");
    if (!native_vec_fp || softfloat_hardfloat_disabled || fpcr != 0) {
        return 0;
    }
    asm volatile("mrs %0, fpsr" : "=r"(fpsr) :: "memory");
#else
    unsigned csr = vf_csr();

    if (!arm_native_fp_enabled || !vf_mode() || (csr & ~0x3f) != 0x1f80) {
        return 0;
    }
#endif
    for (; i < size; i += half ? 8 : 16) {
        WordVec n = (WordVec)load_vec(vn + i, half);
        WordVec a = (WordVec)load_vec(va + i, half);
        WordVec m, bad = bf_invalid(a);

        if (index < 0) {
            m = (WordVec)load_vec(vm + i, half);
        } else {
            uint32_t v = op == BF_MLAL
                ? (uint32_t)((uint16_t *)(vm + i))[index] << 16
                : ((uint32_t *)(vm + i))[index];

            m = (WordVec){ v, v, v, v };
        }
        if (op == BF_MLAL) {
            n = bf_widen(n, high);
            m = bf_widen(m, index >= 0 || high);
            bad |= bf_invalid(n) | bf_invalid(m);
        } else {
            bad |= bf_pair_invalid(n) | bf_pair_invalid(m);
        }
        if (unlikely(any_sat((HostVector)bad))) {
            break;
        }
        if (op == BF_MMLA) {
            /* Duplicate each row of N and each column of M in output order. */
#ifdef HAVE_A64_NEON
            result = bf_dot_vec(vtrn1q_u32(n, n), vuzp1q_u32(m, m),
                                (FloatVec)a);
            result = bf_dot_vec(vtrn2q_u32(n, n), vuzp2q_u32(m, m), result);
#else
#define BF_PERM(V, A, B, C, D) \
    (WordVec)_mm_shuffle_epi32((__m128i)(V), _MM_SHUFFLE(D, C, B, A))
            result = bf_dot_vec(BF_PERM(n, 0, 0, 2, 2), BF_PERM(m, 0, 2, 0, 2),
                                (FloatVec)a);
            result = bf_dot_vec(BF_PERM(n, 1, 1, 3, 3), BF_PERM(m, 1, 3, 1, 3),
                                result);
#undef BF_PERM
#endif
        } else if (op == BF_DOT) {
            result = bf_dot_vec(n, m, (FloatVec)a);
        } else {
            FloatVec p;

            if (neg) {
                n ^= 0x80000000u;
            }
            p = (FloatVec)n * (FloatVec)m;
            result = s->float_exception_flags & float_flag_inexact
                ? p + (FloatVec)a : bf_add(p, (FloatVec)a, s);
        }
        store_vec(vd + i, (HostVector)result, half);
    }
    /* BF dot operations must not contribute exceptions to the guest. */
#ifdef HAVE_A64_NEON
    asm volatile("msr fpsr, %0" :: "r"(fpsr), "w"(result) : "memory");
#else
    vf_restore(csr, (__m128i)result);
#endif
    return i / 4;
}
#else
#define bf_prefix(D, N, M, A, SZ, OP, IDX, HI, NEG, S) 0
#endif

void HELPER(gvec_bfdot)(void *vd, void *vn, void *vm, void *va,
                        CPUARMState *env, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    float32 *d = vd, *a = va;
    uint32_t *n = vn, *m = vm;
    float_status fpst, fpst_odd;

    if (is_ebf(env, &fpst, &fpst_odd)) {
        for (i = 0; i < opr_sz / 4; ++i) {
            d[i] = bfdotadd_ebf(a[i], n[i], m[i], &fpst, &fpst_odd);
        }
    } else {
        i = bf_prefix(vd, vn, vm, va, opr_sz, BF_DOT, -1, false,
                      false, NULL);
        for (; i < opr_sz / 4; ++i) {
            d[i] = bfdotadd(a[i], n[i], m[i], &fpst);
        }
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_bfdot_idx)(void *vd, void *vn, void *vm,
                            void *va, CPUARMState *env, uint32_t desc)
{
    intptr_t i, j, opr_sz = simd_oprsz(desc);
    intptr_t index = simd_data(desc);
    intptr_t elements = opr_sz / 4;
    intptr_t eltspersegment = MIN(16 / 4, elements);
    float32 *d = vd, *a = va;
    uint32_t *n = vn, *m = vm;
    float_status fpst, fpst_odd;

    if (is_ebf(env, &fpst, &fpst_odd)) {
        for (i = 0; i < elements; i += eltspersegment) {
            uint32_t m_idx = m[i + H4(index)];

            for (j = i; j < i + eltspersegment; j++) {
                d[j] = bfdotadd_ebf(a[j], n[j], m_idx, &fpst, &fpst_odd);
            }
        }
    } else {
        i = bf_prefix(vd, vn, vm, va, opr_sz, BF_DOT, index, false,
                      false, NULL);
        for (; i < elements; i += eltspersegment) {
            uint32_t m_idx = m[i + H4(index)];

            for (j = i; j < i + eltspersegment; j++) {
                d[j] = bfdotadd(a[j], n[j], m_idx, &fpst);
            }
        }
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(sme2_bfvdot_idx)(void *vd, void *vn, void *vm,
                             void *va, CPUARMState *env, uint32_t desc)
{
    intptr_t i, j, opr_sz = simd_oprsz(desc);
    intptr_t idx = extract32(desc, SIMD_DATA_SHIFT, 2);
    intptr_t sel = extract32(desc, SIMD_DATA_SHIFT + 2, 1);
    intptr_t elements = opr_sz / 4;
    intptr_t eltspersegment = MIN(16 / 4, elements);
    float32 *d = vd, *a = va;
    uint16_t *n0 = vn;
    uint16_t *n1 = vn + sizeof(ARMVectorReg);
    uint32_t *m = vm;
    float_status fpst, fpst_odd;

    if (is_ebf(env, &fpst, &fpst_odd)) {
        for (i = 0; i < elements; i += eltspersegment) {
            uint32_t m_idx = m[i + H4(idx)];

            for (j = 0; j < eltspersegment; j++) {
                uint32_t nn = (n0[H2(2 * (i + j) + sel)])
                            | (n1[H2(2 * (i + j) + sel)] << 16);
                d[i + H4(j)] = bfdotadd_ebf(a[i + H4(j)], nn, m_idx,
                                            &fpst, &fpst_odd);
            }
        }
    } else {
        for (i = 0; i < elements; i += eltspersegment) {
            uint32_t m_idx = m[i + H4(idx)];

            for (j = 0; j < eltspersegment; j++) {
                uint32_t nn = (n0[H2(2 * (i + j) + sel)])
                            | (n1[H2(2 * (i + j) + sel)] << 16);
                d[i + H4(j)] = bfdotadd(a[i + H4(j)], nn, m_idx, &fpst);
            }
        }
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_bfmmla)(void *vd, void *vn, void *vm, void *va,
                         CPUARMState *env, uint32_t desc)
{
    intptr_t s, opr_sz = simd_oprsz(desc);
    float32 *d = vd, *a = va;
    uint32_t *n = vn, *m = vm;
    float_status fpst, fpst_odd;

    if (is_ebf(env, &fpst, &fpst_odd)) {
        for (s = 0; s < opr_sz / 4; s += 4) {
            float32 sum00, sum01, sum10, sum11;

            /*
             * Process the entire segment at once, writing back the
             * results only after we've consumed all of the inputs.
             *
             * Key to indices by column:
             *               i   j               i   k             j   k
             */
            sum00 = a[s + H4(0 + 0)];
            sum00 = bfdotadd_ebf(sum00, n[s + H4(0 + 0)], m[s + H4(0 + 0)], &fpst, &fpst_odd);
            sum00 = bfdotadd_ebf(sum00, n[s + H4(0 + 1)], m[s + H4(0 + 1)], &fpst, &fpst_odd);

            sum01 = a[s + H4(0 + 1)];
            sum01 = bfdotadd_ebf(sum01, n[s + H4(0 + 0)], m[s + H4(2 + 0)], &fpst, &fpst_odd);
            sum01 = bfdotadd_ebf(sum01, n[s + H4(0 + 1)], m[s + H4(2 + 1)], &fpst, &fpst_odd);

            sum10 = a[s + H4(2 + 0)];
            sum10 = bfdotadd_ebf(sum10, n[s + H4(2 + 0)], m[s + H4(0 + 0)], &fpst, &fpst_odd);
            sum10 = bfdotadd_ebf(sum10, n[s + H4(2 + 1)], m[s + H4(0 + 1)], &fpst, &fpst_odd);

            sum11 = a[s + H4(2 + 1)];
            sum11 = bfdotadd_ebf(sum11, n[s + H4(2 + 0)], m[s + H4(2 + 0)], &fpst, &fpst_odd);
            sum11 = bfdotadd_ebf(sum11, n[s + H4(2 + 1)], m[s + H4(2 + 1)], &fpst, &fpst_odd);

            d[s + H4(0 + 0)] = sum00;
            d[s + H4(0 + 1)] = sum01;
            d[s + H4(2 + 0)] = sum10;
            d[s + H4(2 + 1)] = sum11;
        }
    } else {
        s = bf_prefix(vd, vn, vm, va, opr_sz, BF_MMLA, -1, false,
                      false, NULL);
        for (; s < opr_sz / 4; s += 4) {
            float32 sum00, sum01, sum10, sum11;

            /*
             * Process the entire segment at once, writing back the
             * results only after we've consumed all of the inputs.
             *
             * Key to indices by column:
             *               i   j           i   k             j   k
             */
            sum00 = a[s + H4(0 + 0)];
            sum00 = bfdotadd(sum00, n[s + H4(0 + 0)], m[s + H4(0 + 0)], &fpst);
            sum00 = bfdotadd(sum00, n[s + H4(0 + 1)], m[s + H4(0 + 1)], &fpst);

            sum01 = a[s + H4(0 + 1)];
            sum01 = bfdotadd(sum01, n[s + H4(0 + 0)], m[s + H4(2 + 0)], &fpst);
            sum01 = bfdotadd(sum01, n[s + H4(0 + 1)], m[s + H4(2 + 1)], &fpst);

            sum10 = a[s + H4(2 + 0)];
            sum10 = bfdotadd(sum10, n[s + H4(2 + 0)], m[s + H4(0 + 0)], &fpst);
            sum10 = bfdotadd(sum10, n[s + H4(2 + 1)], m[s + H4(0 + 1)], &fpst);

            sum11 = a[s + H4(2 + 1)];
            sum11 = bfdotadd(sum11, n[s + H4(2 + 0)], m[s + H4(2 + 0)], &fpst);
            sum11 = bfdotadd(sum11, n[s + H4(2 + 1)], m[s + H4(2 + 1)], &fpst);

            d[s + H4(0 + 0)] = sum00;
            d[s + H4(0 + 1)] = sum01;
            d[s + H4(2 + 0)] = sum10;
            d[s + H4(2 + 1)] = sum11;
        }
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

static void do_bfmlal(float32 *d, bfloat16 *n, bfloat16 *m, float32 *a,
                      float_status *stat, uint32_t desc, int negx, int negf)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    intptr_t sel = extract32(desc, SIMD_DATA_SHIFT, 1);

    i = bf_prefix(d, n, m, a, opr_sz, BF_MLAL, -1, sel, negx || negf, stat);
    for (; i < opr_sz / 4; ++i) {
        float32 nn = (negx ^ n[H2(i * 2 + sel)]) << 16;
        float32 mm = m[H2(i * 2 + sel)] << 16;
        d[H4(i)] = float32_muladd(nn, mm, a[H4(i)], negf, stat);
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_bfmlal)(void *vd, void *vn, void *vm, void *va,
                         float_status *stat, uint32_t desc)
{
    do_bfmlal(vd, vn, vm, va, stat, desc, 0, 0);
}

void HELPER(gvec_bfmlsl)(void *vd, void *vn, void *vm, void *va,
                         float_status *stat, uint32_t desc)
{
    do_bfmlal(vd, vn, vm, va, stat, desc, 0x8000, 0);
}

void HELPER(gvec_ah_bfmlsl)(void *vd, void *vn, void *vm, void *va,
                            float_status *stat, uint32_t desc)
{
    do_bfmlal(vd, vn, vm, va, stat, desc, 0, float_muladd_negate_product);
}

static void do_bfmlal_idx(float32 *d, bfloat16 *n, bfloat16 *m, float32 *a,
                          float_status *stat, uint32_t desc, int negx, int negf)
{
    intptr_t i, j, opr_sz = simd_oprsz(desc);
    intptr_t sel = extract32(desc, SIMD_DATA_SHIFT, 1);
    intptr_t index = extract32(desc, SIMD_DATA_SHIFT + 1, 3);
    intptr_t elements = opr_sz / 4;
    intptr_t eltspersegment = MIN(16 / 4, elements);

    i = bf_prefix(d, n, m, a, opr_sz, BF_MLAL, index, sel, negx || negf, stat);
    for (; i < elements; i += eltspersegment) {
        float32 m_idx = m[H2(2 * i + index)] << 16;

        for (j = i; j < i + eltspersegment; j++) {
            float32 n_j = (negx ^ n[H2(2 * j + sel)]) << 16;
            d[H4(j)] = float32_muladd(n_j, m_idx, a[H4(j)], negf, stat);
        }
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_bfmlal_idx)(void *vd, void *vn, void *vm, void *va,
                             float_status *stat, uint32_t desc)
{
    do_bfmlal_idx(vd, vn, vm, va, stat, desc, 0, 0);
}

void HELPER(gvec_bfmlsl_idx)(void *vd, void *vn, void *vm, void *va,
                             float_status *stat, uint32_t desc)
{
    do_bfmlal_idx(vd, vn, vm, va, stat, desc, 0x8000, 0);
}

void HELPER(gvec_ah_bfmlsl_idx)(void *vd, void *vn, void *vm, void *va,
                                float_status *stat, uint32_t desc)
{
    do_bfmlal_idx(vd, vn, vm, va, stat, desc, 0, float_muladd_negate_product);
}

#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
#ifdef HAVE_X86_SSE2
/* The top bit of the borrow gives an unsigned 64-bit comparison on SSE2. */
static inline __m128i clamp_lt64(__m128i x, __m128i y, bool sign)
{
    __m128i bias = _mm_set1_epi64x(sign ? INT64_MIN : 0);
    __m128i borrow = (~(x ^ bias) & (y ^ bias)) |
                     (~(x ^ y) & _mm_sub_epi64(x, y));

    return _mm_srai_epi32(_mm_shuffle_epi32(borrow, _MM_SHUFFLE(3, 3, 1, 1)), 31);
}
#define CLAMP_LT(X, Y, TYPE)                                               \
    (sizeof(TYPE) == 8 ? clamp_lt64((HostVector)(X), (HostVector)(Y),      \
                                   TYPE_SIGNED(TYPE))                     \
                       : (HostVector)((X) < (Y)))
#else
#define CLAMP_LT(X, Y, TYPE) ((HostVector)((X) < (Y)))
#endif
#define DO_CLAMP(NAME, TYPE)                                               \
void HELPER(NAME)(void *d, void *n, void *m, void *a, uint32_t desc)       \
{                                                                          \
    typedef TYPE Vec __attribute__((vector_size(16)));                     \
    intptr_t size = simd_oprsz(desc);                                      \
    for (intptr_t i = 0; i < size; i += 16) {                              \
        bool half = size == 8;                                             \
        Vec x = (Vec)load_vec(a + i, half);                                \
        Vec lo = (Vec)load_vec(n + i, half);                               \
        Vec hi = (Vec)load_vec(m + i, half);                               \
        Vec mask = (Vec)CLAMP_LT(x, lo, TYPE);                             \
        x = (mask & lo) | (~mask & x);                                     \
        mask = (Vec)CLAMP_LT(hi, x, TYPE);                                 \
        x = (mask & hi) | (~mask & x);                                     \
        store_vec(d + i, (HostVector)x, half);                             \
    }                                                                      \
    clear_tail(d, size, simd_maxsz(desc));                                 \
}
#else
#define DO_CLAMP(NAME, TYPE) \
void HELPER(NAME)(void *d, void *n, void *m, void *a, uint32_t desc)    \
{                                                                       \
    intptr_t i, opr_sz = simd_oprsz(desc);                              \
    for (i = 0; i < opr_sz; i += sizeof(TYPE)) {                        \
        TYPE aa = *(TYPE *)(a + i);                                     \
        TYPE nn = *(TYPE *)(n + i);                                     \
        TYPE mm = *(TYPE *)(m + i);                                     \
        TYPE dd = MIN(MAX(aa, nn), mm);                                 \
        *(TYPE *)(d + i) = dd;                                          \
    }                                                                   \
    clear_tail(d, opr_sz, simd_maxsz(desc));                            \
}

#endif

DO_CLAMP(gvec_sclamp_b, int8_t)
DO_CLAMP(gvec_sclamp_h, int16_t)
DO_CLAMP(gvec_sclamp_s, int32_t)
DO_CLAMP(gvec_sclamp_d, int64_t)

DO_CLAMP(gvec_uclamp_b, uint8_t)
DO_CLAMP(gvec_uclamp_h, uint16_t)
DO_CLAMP(gvec_uclamp_s, uint32_t)
DO_CLAMP(gvec_uclamp_d, uint64_t)

#undef DO_CLAMP
#undef CLAMP_LT

#ifdef HAVE_X86_SSE2
static void __attribute__((target("ssse3")))
cnt_ssse3(void *vd, const void *vn, intptr_t size)
{
    const __m128i counts = _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3,
                                         1, 2, 2, 3, 2, 3, 3, 4);
    const __m128i mask = _mm_set1_epi8(15);

    for (intptr_t i = 0; i < size; i += 16) {
        bool half = size - i == 8;
        __m128i v = load_vec(vn + i, half);
        __m128i lo = _mm_and_si128(v, mask);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);

        store_vec(vd + i, _mm_add_epi8(_mm_shuffle_epi8(counts, lo),
                                       _mm_shuffle_epi8(counts, hi)), half);
    }
}

static inline HostVector cnt_sse2(HostVector v)
{
    __m128i m1 = _mm_set1_epi8(0x55);
    __m128i m2 = _mm_set1_epi8(0x33);

    v = _mm_sub_epi8(v, _mm_and_si128(_mm_srli_epi16(v, 1), m1));
    v = _mm_add_epi8(_mm_and_si128(v, m2),
                     _mm_and_si128(_mm_srli_epi16(v, 2), m2));
    return _mm_and_si128(_mm_add_epi8(v, _mm_srli_epi16(v, 4)),
                         _mm_set1_epi8(15));
}
#endif

/* Bit count in each 8-bit word. */
void HELPER(gvec_cnt_b)(void *vd, void *vn, uint32_t desc)
{
    intptr_t size = simd_oprsz(desc);

#ifdef HAVE_X86_SSE2
    if (__builtin_cpu_supports("ssse3")) {
        cnt_ssse3(vd, vn, size);
        clear_tail(vd, size, simd_maxsz(desc));
        return;
    }
#endif
#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
    for (intptr_t i = 0; i < size; i += 16) {
        bool half = size - i == 8;
        HostVector v = load_vec(vn + i, half);

#ifdef HAVE_A64_NEON
        v = vcntq_u8(v);
#else
        v = cnt_sse2(v);
#endif
        store_vec(vd + i, v, half);
    }
#else
    uint8_t *d = vd, *n = vn;

    for (intptr_t i = 0; i < size; ++i) {
        d[i] = ctpop8(n[i]);
    }
#endif
    clear_tail(vd, size, simd_maxsz(desc));
}

#ifdef HAVE_X86_SSE2
static void __attribute__((target("ssse3")))
rbit_ssse3(void *vd, const void *vn, intptr_t size)
{
    const __m128i rev = _mm_setr_epi8(0, 8, 4, 12, 2, 10, 6, 14,
                                      1, 9, 5, 13, 3, 11, 7, 15);
    const __m128i mask = _mm_set1_epi8(15);
    intptr_t i = 0;

#ifdef __AVX2__
    for (; i + 32 <= size; i += 32) {
        __m256i v = _mm256_loadu_si256(vn + i);
        __m256i tab = _mm256_broadcastsi128_si256(rev);
        __m256i lo = v & _mm256_set1_epi8(15);
        __m256i hi = _mm256_srli_epi16(v, 4) & _mm256_set1_epi8(15);

        _mm256_storeu_si256(vd + i, _mm256_shuffle_epi8(tab, hi) |
                            _mm256_shuffle_epi8(_mm256_slli_epi16(tab, 4), lo));
    }
#endif
    for (; i < size; i += 16) {
        bool half = size == 8;
        __m128i v = load_vec(vn + i, half);
        __m128i lo = v & mask;
        __m128i hi = _mm_srli_epi16(v, 4) & mask;

        store_vec(vd + i, _mm_shuffle_epi8(rev, hi) |
                  _mm_shuffle_epi8(_mm_slli_epi16(rev, 4), lo), half);
    }
}

static inline __m128i rbit_sse2(__m128i v)
{
#define SWAP_BITS(N, M)                                                     \
    v = _mm_slli_epi16(v & _mm_set1_epi8(M), N) |                         \
        (_mm_srli_epi16(v, N) & _mm_set1_epi8(M))
    SWAP_BITS(1, 0x55);
    SWAP_BITS(2, 0x33);
    SWAP_BITS(4, 0x0f);
#undef SWAP_BITS
    return v;
}
#endif

/* Reverse bits in each 8 bit word */
void HELPER(gvec_rbit_b)(void *vd, void *vn, uint32_t desc)
{
    intptr_t size = simd_oprsz(desc);

#ifdef HAVE_X86_SSE2
    if (__builtin_cpu_supports("ssse3")) {
        rbit_ssse3(vd, vn, size);
        clear_tail(vd, size, simd_maxsz(desc));
        return;
    }
#endif
#if defined(HAVE_A64_NEON) || defined(HAVE_X86_SSE2)
    for (intptr_t i = 0; i < size; i += 16) {
        bool half = size == 8;
        HostVector v = load_vec(vn + i, half);

#ifdef HAVE_A64_NEON
        v = vrbitq_u8(v);
#else
        v = rbit_sse2(v);
#endif
        store_vec(vd + i, v, half);
    }
#else
    uint64_t *d = vd, *n = vn;

    for (intptr_t i = 0; i < size / 8; ++i) {
        d[i] = revbit64(bswap64(n[i]));
    }
#endif
    clear_tail(vd, size, simd_maxsz(desc));
}

void HELPER(gvec_urecpe_s)(void *vd, void *vn, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    uint32_t *d = vd, *n = vn;

    for (i = 0; i < opr_sz / 4; ++i) {
        d[i] = helper_recpe_u32(n[i]);
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

void HELPER(gvec_ursqrte_s)(void *vd, void *vn, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    uint32_t *d = vd, *n = vn;

    for (i = 0; i < opr_sz / 4; ++i) {
        d[i] = helper_rsqrte_u32(n[i]);
    }
    clear_tail(d, opr_sz, simd_maxsz(desc));
}

static inline void do_lut_b(void *zd, uint64_t *indexes, uint64_t *table,
                            unsigned elements, unsigned segbase,
                            unsigned dstride, unsigned isize,
                            unsigned tsize, unsigned nreg)
{
    for (unsigned r = 0; r < nreg; ++r) {
        uint8_t *dst = zd + dstride * r;
        unsigned base = segbase + r * elements;

        for (unsigned e = 0; e < elements; ++e) {
            unsigned index = extractn(indexes, (base + e) * isize, isize);
            dst[H1(e)] = extractn(table, index * tsize, 8);
        }
    }
}

static inline void do_lut_h(void *zd, uint64_t *indexes, uint64_t *table,
                            unsigned elements, unsigned segbase,
                            unsigned dstride, unsigned isize,
                            unsigned tsize, unsigned nreg)
{
    for (unsigned r = 0; r < nreg; ++r) {
        uint16_t *dst = zd + dstride * r;
        unsigned base = segbase + r * elements;

        for (unsigned e = 0; e < elements; ++e) {
            unsigned index = extractn(indexes, (base + e) * isize, isize);
            dst[H2(e)] = extractn(table, index * tsize, 16);
        }
    }
}

static inline void do_lut_s(void *zd, uint64_t *indexes, uint32_t *table,
                            unsigned elements, unsigned segbase,
                            unsigned dstride, unsigned isize,
                            unsigned tsize, unsigned nreg)
{
    for (unsigned r = 0; r < nreg; ++r) {
        uint32_t *dst = zd + dstride * r;
        unsigned base = segbase + r * elements;

        for (unsigned e = 0; e < elements; ++e) {
            unsigned index = extractn(indexes, (base + e) * isize, isize);
            dst[H4(e)] = table[H4(index)];
        }
    }
}

#define DO_SME2_LUT(ISIZE, NREG, SUFF, ESIZE) \
void helper_sme2_luti##ISIZE##_##NREG##SUFF                             \
    (void *zd, void *zn, CPUARMState *env, uint32_t desc)               \
{                                                                       \
    unsigned vl = simd_oprsz(desc);                                     \
    unsigned strided = extract32(desc, SIMD_DATA_SHIFT, 1);             \
    unsigned idx = extract32(desc, SIMD_DATA_SHIFT + 1, 4);             \
    unsigned elements = vl / ESIZE;                                     \
    unsigned dstride = (!strided ? 1 : NREG == 4 ? 4 : 8);              \
    unsigned segments = (ESIZE * 8) / (ISIZE * NREG);                   \
    unsigned segment = idx & (segments - 1);                            \
    ARMVectorReg indexes;                                               \
    memcpy(&indexes, zn, vl);                                           \
    do_lut_##SUFF(zd, indexes.d, (void *)env->za_state.zt0, elements,   \
                  segment * NREG * elements,                            \
                  dstride * sizeof(ARMVectorReg), ISIZE, 32, NREG);     \
}

DO_SME2_LUT(2,1,b, 1)
DO_SME2_LUT(2,1,h, 2)
DO_SME2_LUT(2,1,s, 4)
DO_SME2_LUT(2,2,b, 1)
DO_SME2_LUT(2,2,h, 2)
DO_SME2_LUT(2,2,s, 4)
DO_SME2_LUT(2,4,b, 1)
DO_SME2_LUT(2,4,h, 2)
DO_SME2_LUT(2,4,s, 4)

DO_SME2_LUT(4,1,b, 1)
DO_SME2_LUT(4,1,h, 2)
DO_SME2_LUT(4,1,s, 4)
DO_SME2_LUT(4,2,b, 1)
DO_SME2_LUT(4,2,h, 2)
DO_SME2_LUT(4,2,s, 4)
DO_SME2_LUT(4,4,h, 2)
DO_SME2_LUT(4,4,s, 4)

#undef DO_SME2_LUT
