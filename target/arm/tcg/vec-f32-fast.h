/*
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * Host SIMD for the ARM vector helpers. Also included by vphone-f32-fast.c.
 */
#ifndef TARGET_ARM_VEC_F32_FAST_H
#define TARGET_ARM_VEC_F32_FAST_H

#include "fpu/softfloat.h"

enum {
    VF32_ADD, VF32_SUB, VF32_MUL, VF32_FMA, VF32_FMS, VF32_DIV, VF32_ABD,
    VF64_ADD = VF32_ADD, VF64_SUB = VF32_SUB, VF64_MUL = VF32_MUL,
    VF64_FMA = VF32_FMA, VF64_FMS = VF32_FMS, VF64_DIV = VF32_DIV,
    VF64_ABD = VF32_ABD,

    VF_CEQ, VF_CGE, VF_CGT, VF_CLE, VF_CLT, VF_ACGE, VF_ACGT, VF_MAX, VF_MIN,
};

#if defined(__x86_64__)
#include <immintrin.h>

static int vf32_mode = -1;  /* unknown, off, SSE2, SSE2 + FMA */

static __attribute__((cold, noinline)) int vf32_init(void)
{
    const char *e = getenv("VPHONE_FAST_F32");
    int mode = 0;

    if (!(e && *e == '0')) {
        mode = __builtin_cpu_supports("fma") ? 2 : 1;
    }
    qatomic_set(&vf32_mode, mode);
    return mode;
}

static inline int vf_mode(void)
{
    int mode = qatomic_read(&vf32_mode);

    return unlikely(mode < 0) ? vf32_init() : mode;
}

static inline __m128i vf_load(const void *p, bool half)
{
    return half ? _mm_loadl_epi64(p) : _mm_loadu_si128(p);
}

static inline void vf_store(void *p, __m128i v, bool half)
{
    if (half) {
        _mm_storel_epi64(p, v);
    } else {
        _mm_storeu_si128(p, v);
    }
}

/*
 * In double precision only the high dword of each mask is consumed.
 * Include all 64 bits for equality, including the low fraction bits.
 */
static inline bool vf_all(__m128i mask, bool wide)
{
    return wide ? _mm_movemask_pd(_mm_castsi128_pd(mask)) == 3
                : _mm_movemask_ps(_mm_castsi128_ps(mask)) == 15;
}

static inline __m128i vf_abs(__m128i v, bool wide)
{
    return _mm_and_si128(v, wide ? _mm_set1_epi64x(INT64_MAX)
                                 : _mm_set1_epi32(INT32_MAX));
}

static inline __m128i vf_zero(__m128i mag, bool wide)
{
    if (wide) {
        mag = _mm_or_si128(mag, _mm_slli_epi64(mag, 32));
    }
    return _mm_cmpeq_epi32(mag, _mm_setzero_si128());
}

/*
 * Add one exponent unit to the magnitude. Inf and NaN become negative
 * signed dwords. Zero and subnormals stay below two exponent units.
 */
static inline __m128i vf_normal(__m128i mag, bool wide)
{
    int unit = wide ? 1 << 20 : 1 << 23;

    return _mm_cmpgt_epi32(_mm_add_epi32(mag, _mm_set1_epi32(unit)),
                           _mm_set1_epi32(2 * unit - 1));
}

static inline __m128i vf_zon(__m128i mag, bool wide)
{
    return _mm_or_si128(vf_normal(mag, wide), vf_zero(mag, wide));
}

/*
 * Ordered comparisons also accept infinities. At either extreme exponent
 * a zero fraction distinguishes zero/Inf from a subnormal/NaN.
 */
static inline __m128i vf_comparable(__m128i v, bool wide)
{
    __m128i frac = wide ? _mm_set1_epi64x((1ULL << 52) - 1)
                        : _mm_set1_epi32((1 << 23) - 1);

    return _mm_or_si128(vf_normal(vf_abs(v, wide), wide),
                        vf_zero(_mm_and_si128(v, frac), wide));
}

/* Rounding a tiny inexact result up to the minimum normal may underflow. */
static inline __m128i vf_result_ok(__m128i mag, __m128i exact_zero, bool wide)
{
    __m128i big;

    if (wide) {
        __m128i min = _mm_set1_epi64x(1ULL << 52);
        __m128i at_min = vf_zero(_mm_xor_si128(mag, min), true);

        big = _mm_andnot_si128(at_min, vf_normal(mag, true));
    } else {
        big = _mm_cmpgt_epi32(_mm_add_epi32(mag, _mm_set1_epi32(1 << 23)),
                              _mm_set1_epi32(2 << 23));
    }
    return _mm_or_si128(big, _mm_and_si128(vf_zero(mag, wide), exact_zero));
}

/*
 * Native FP accumulates guest exceptions in MXCSR (host-fpcr.h). Require
 * masked traps, gradual underflow and nearest-even. The memory clobber
 * orders input loads and the register dependency orders the status read
 * after a rejected result, even under inlining.
 */
static inline unsigned vf_csr(void)
{
    unsigned csr;

    __asm__ volatile("stmxcsr %0" : "=m"(csr) :: "memory");
    return csr;
}

static inline void vf_restore(unsigned csr, __m128i checked)
{
    unsigned now;

    __asm__ volatile("stmxcsr %0" : "=m"(now) : "x"(checked) : "memory");
    if (now != csr) {
        __asm__ volatile("ldmxcsr %0" :: "m"(csr) : "memory");
    }
}

__attribute__((target("fma")))
static __m128 vf32_fmadd(__m128 n, __m128 m, __m128 a)
{
    return _mm_fmadd_ps(n, m, a);
}

__attribute__((target("fma")))
static __m128d vf64_fmadd(__m128d n, __m128d m, __m128d a)
{
    return _mm_fmadd_pd(n, m, a);
}

static inline __m128 vf32_math(__m128 n, __m128 m, __m128 a, int op)
{
    switch (op) {
    case VF32_ADD:
        return _mm_add_ps(n, m);
    case VF32_SUB:
        return _mm_sub_ps(n, m);
    case VF32_MUL:
        return _mm_mul_ps(n, m);
    case VF32_DIV:
        return _mm_div_ps(n, m);
    case VF32_ABD:
        return _mm_and_ps(_mm_sub_ps(n, m),
                          _mm_castsi128_ps(_mm_set1_epi32(INT32_MAX)));
    case VF32_FMS:
        n = _mm_xor_ps(n, _mm_set1_ps(-0.0f));
        /* fall through */
    case VF32_FMA:
        return vf32_fmadd(n, m, a);
    default:
        g_assert_not_reached();
    }
}

static inline __m128d vf64_math(__m128d n, __m128d m, __m128d a, int op)
{
    switch (op) {
    case VF64_ADD:
        return _mm_add_pd(n, m);
    case VF64_SUB:
        return _mm_sub_pd(n, m);
    case VF64_MUL:
        return _mm_mul_pd(n, m);
    case VF64_DIV:
        return _mm_div_pd(n, m);
    case VF64_ABD:
        return _mm_and_pd(_mm_sub_pd(n, m),
                          _mm_castsi128_pd(_mm_set1_epi64x(INT64_MAX)));
    case VF64_FMS:
        n = _mm_xor_pd(n, _mm_set1_pd(-0.0));
        /* fall through */
    case VF64_FMA:
        return vf64_fmadd(n, m, a);
    default:
        g_assert_not_reached();
    }
}

/*
 * Validate all inputs with integer operations before issuing any FP op.
 * For a short division duplicate the two divisors to avoid inactive 0/0.
 * Write once, after checking the result, as vd may alias any source.
 */
static inline QEMU_ALWAYS_INLINE bool
vf_segment(void *vd, const void *vn, const void *vm, const void *va,
           bool half, int op, intptr_t idx, bool wide, unsigned csr,
           bool prior)
{
    bool fused = op == VF32_FMA || op == VF32_FMS;
    __m128i n = vf_load(vn, half), m, a = _mm_setzero_si128();
    __m128i an = vf_abs(n, wide), am, ok, r, exact_zero;

    if (idx >= 0) {
        m = wide ? _mm_set1_epi64x(((const uint64_t *)vm)[idx])
                 : _mm_set1_epi32(((const uint32_t *)vm)[idx]);
    } else {
        m = vf_load(vm, half);
        if (half && op == VF32_DIV) {
            m = _mm_unpacklo_epi64(m, m);
        }
    }
    am = vf_abs(m, wide);
    ok = _mm_and_si128(vf_zon(an, wide), op == VF32_DIV
                       ? vf_normal(am, wide) : vf_zon(am, wide));
    if (fused) {
        a = vf_load(va, half);
        ok = _mm_and_si128(ok, vf_zon(vf_abs(a, wide), wide));
    }
    if (unlikely(!vf_all(ok, wide))) {
        if (prior) {
            vf_restore(csr, ok);
        }
        return false;
    }

    /* Do not hoist FP arithmetic across the integer input checks. */
    __asm__ volatile("" : "+x"(n));
    if (wide) {
        r = _mm_castpd_si128(vf64_math(_mm_castsi128_pd(n),
                                        _mm_castsi128_pd(m),
                                        _mm_castsi128_pd(a), op));
    } else {
        r = _mm_castps_si128(vf32_math(_mm_castsi128_ps(n),
                                        _mm_castsi128_ps(m),
                                        _mm_castsi128_ps(a), op));
    }

    /*
     * A zero sum/difference is exact. Products and quotients can round
     * to zero. For fused operations conservatively reject cancellation
     * unless the product is known to be zero.
     */
    if (op == VF32_MUL || fused) {
        exact_zero = _mm_or_si128(vf_zero(an, wide), vf_zero(am, wide));
    } else if (op == VF32_DIV) {
        exact_zero = vf_zero(an, wide);
    } else {
        exact_zero = _mm_set1_epi32(-1);
    }
    ok = vf_result_ok(vf_abs(r, wide), exact_zero, wide);
    if (unlikely(!vf_all(ok, wide))) {
        vf_restore(csr, ok);
        return false;
    }
    vf_store(vd, r, half);
    return true;
}

/* Keep SVE scratch space and the commit copy out of the NEON helpers. */
static __attribute__((noinline)) bool
vf_long(void *vd, const void *vn, const void *vm, const void *va,
        intptr_t oprsz, int op, intptr_t idx, bool wide, unsigned csr)
{
    __m128i out[16];

    if (oprsz > sizeof(out)) {
        return false;
    }
    for (intptr_t i = 0; i < oprsz; i += 16) {
        if (!vf_segment(out + i / 16, vn + i, vm + i, va ? va + i : NULL,
                        oprsz - i == 8, op, idx, wide, csr, i != 0)) {
            return false;
        }
    }
    memcpy(vd, out, oprsz);
    return true;
}
#endif

static inline QEMU_ALWAYS_INLINE bool
vf_arith(void *vd, const void *vn, const void *vm, const void *va,
         float_status *s, intptr_t oprsz, int op, intptr_t idx, bool wide)
{
#if defined(__x86_64__)
    int mode = vf_mode();
    unsigned csr;

    if (!mode || ((op == VF32_FMA || op == VF32_FMS) && mode < 2) ||
        !(s->float_exception_flags & float_flag_inexact) ||
        s->float_rounding_mode != float_round_nearest_even ||
        oprsz <= 0 || (oprsz & (wide ? 15 : 7))) {
        return false;
    }
    csr = vf_csr();
    if ((csr & ~0x3f) != 0x1f80) {
        return false;
    }
    if (unlikely(oprsz > 16)) {
        return vf_long(vd, vn, vm, va, oprsz, op, idx, wide, csr);
    }
    return vf_segment(vd, vn, vm, va, oprsz == 8, op, idx, wide, csr, false);
#else
    return false;
#endif
}

static inline QEMU_ALWAYS_INLINE bool
vf32_fast(void *vd, const void *vn, const void *vm, const void *va,
          float_status *s, intptr_t oprsz, int op, intptr_t idx)
{
    return vf_arith(vd, vn, vm, va, s, oprsz, op, idx, false);
}

static inline QEMU_ALWAYS_INLINE bool
vf64_fast(void *vd, const void *vn, const void *vm, const void *va,
          float_status *s, intptr_t oprsz, int op, intptr_t idx)
{
    return vf_arith(vd, vn, vm, va, s, oprsz, op, idx, true);
}

/*
 * No rounding or exception state is involved after the integer checks.
 * A null second operand selects a compare against zero.
 */
static inline QEMU_ALWAYS_INLINE bool
vf_compare(void *vd, const void *vn, const void *vm, intptr_t oprsz,
           int op, bool wide)
{
#if defined(__x86_64__)
    bool half = oprsz == 8;
    __m128i n, m = _mm_setzero_si128(), ok, r;

    if ((oprsz != 16 && (wide || !half)) || !vf_mode()) {
        return false;
    }
    n = vf_load(vn, half);
    ok = vf_comparable(n, wide);
    if (vm) {
        m = vf_load(vm, half);
        ok = _mm_and_si128(ok, vf_comparable(m, wide));
    }
    if (unlikely(!vf_all(ok, wide))) {
        return false;
    }

    /* Even a speculative comparison with an SNaN would pollute MXCSR. */
    __asm__ volatile("" : "+x"(n));
    if (op == VF_ACGE || op == VF_ACGT) {
        n = vf_abs(n, wide);
        m = vf_abs(m, wide);
    }

#define VF_CMP(fn, x, y) (wide ?                                           \
    _mm_castpd_si128(_mm_##fn##_pd(_mm_castsi128_pd(x),                    \
                                    _mm_castsi128_pd(y))) :                 \
    _mm_castps_si128(_mm_##fn##_ps(_mm_castsi128_ps(x),                    \
                                    _mm_castsi128_ps(y))))
    switch (op) {
    case VF_CEQ:
        r = VF_CMP(cmpeq, n, m);
        break;
    case VF_ACGE:
    case VF_CGE:
        r = VF_CMP(cmpge, n, m);
        break;
    case VF_ACGT:
    case VF_CGT:
        r = VF_CMP(cmpgt, n, m);
        break;
    case VF_CLE:
        r = VF_CMP(cmple, n, m);
        break;
    case VF_CLT:
        r = VF_CMP(cmplt, n, m);
        break;
    /*
     * SSE picks the second operand on equality. Only opposite zeros
     * can differ in bits. AND chooses +0 for max, OR chooses -0 for min.
     */
    case VF_MAX:
        r = _mm_and_si128(VF_CMP(max, n, m), VF_CMP(max, m, n));
        break;
    case VF_MIN:
        r = _mm_or_si128(VF_CMP(min, n, m), VF_CMP(min, m, n));
        break;
    default:
        g_assert_not_reached();
    }
#undef VF_CMP
    vf_store(vd, r, half);
    return true;
#else
    return false;
#endif
}

/*
 * SCVTF rounds to the current mode. FCVTZS always truncates. Both can
 * raise inexact, but neither can produce a tiny result.
 */
static inline QEMU_ALWAYS_INLINE bool
vf32_convert(void *vd, const void *vn, float_status *s, intptr_t oprsz,
             bool to_int)
{
#if defined(__x86_64__)
    bool half = oprsz == 8;
    unsigned csr;
    __m128i n, r;

    if ((!half && oprsz != 16) || !vf_mode() ||
        !(s->float_exception_flags & float_flag_inexact) ||
        (!to_int && s->float_rounding_mode != float_round_nearest_even)) {
        return false;
    }
    csr = vf_csr();
    if (!(csr & _MM_MASK_INEXACT) || (!to_int && (csr & _MM_ROUND_MASK))) {
        return false;
    }
    n = vf_load(vn, half);
    if (to_int) {
        /* |x| < 2^31, plus the one representable endpoint -2^31. */
        __m128i mag = vf_abs(n, false);
        __m128i range = _mm_or_si128(
            _mm_cmplt_epi32(mag, _mm_set1_epi32(0x4f000000)),
            _mm_cmpeq_epi32(n, _mm_set1_epi32(0xcf000000)));

        if (unlikely(!vf_all(_mm_and_si128(range, vf_zon(mag, false)),
                             false))) {
            return false;
        }
        __asm__ volatile("" : "+x"(n));
        r = _mm_cvttps_epi32(_mm_castsi128_ps(n));
    } else {
        __asm__ volatile("" : "+x"(n));
        r = _mm_castps_si128(_mm_cvtepi32_ps(n));
    }
    vf_store(vd, r, half);
    return true;
#else
    return false;
#endif
}

#endif
