/*
 * ARM v8.3-PAuth Operations
 *
 * Copyright (c) 2019 Linaro, Ltd.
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
#include "internals.h"
#include "cpu-features.h"
#include "accel/tcg/cpu-ldst.h"
#include "exec/helper-proto.h"
#include "tcg/tcg-gvec-desc.h"
#include "qemu/xxhash.h"

#if defined(__aarch64__) && defined(__ARM_NEON) && !HOST_BIG_ENDIAN
#include <arm_neon.h>
#define PAC_SIMD
#define PAC_TARGET
#elif defined(__x86_64__)
#include <tmmintrin.h>
#define PAC_SIMD
#define PAC_TARGET __attribute__((target("ssse3")))
#endif

static const uint64_t pac_rc[] = {
    0x0000000000000000ull, 0x13198A2E03707344ull, 0xA4093822299F31D0ull,
    0x082EFA98EC4E6C89ull, 0x452821E638D01377ull,
};
static const uint64_t pac_alpha = 0xC0AC29B7C97C50DDull;

#ifdef PAC_SIMD
/* Keep one cell per byte throughout the permutation, low cell first. */
typedef uint8_t PACCells __attribute__((vector_size(16)));

static inline PAC_TARGET PACCells pac_unpack(uint64_t x)
{
#ifdef __aarch64__
    uint8x16_t bytes = vreinterpretq_u8_u64(vdupq_n_u64(x));

    return vzip1q_u8(vandq_u8(bytes, vdupq_n_u8(15)), vshrq_n_u8(bytes, 4));
#else
    __m128i bytes = _mm_cvtsi64_si128(x);
    __m128i cells = _mm_unpacklo_epi8(bytes, _mm_srli_epi16(bytes, 4));

    return (PACCells)_mm_and_si128(cells, _mm_set1_epi8(15));
#endif
}

static inline PAC_TARGET uint64_t pac_pack(PACCells x)
{
#ifdef __aarch64__
    uint16x8_t pairs = vreinterpretq_u16_u8(x);

    return vget_lane_u64(vreinterpret_u64_u8(
        vmovn_u16(vorrq_u16(pairs, vshrq_n_u16(pairs, 4)))), 0);
#else
    __m128i pairs = _mm_maddubs_epi16((__m128i)x, _mm_set1_epi16(0x1001));

    return _mm_cvtsi128_si64(_mm_packus_epi16(pairs, pairs));
#endif
}

static inline PAC_TARGET PACCells pac_tbl(PACCells table, PACCells index)
{
#ifdef __aarch64__
    return vqtbl1q_u8(table, index);
#else
    return (PACCells)_mm_shuffle_epi8((__m128i)table, (__m128i)index);
#endif
}

static inline PAC_TARGET PACCells pac_mix(PACCells x, bool inverse)
{
    static const PACCells rol1 = {
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15
    };
    static const PACCells rol2 = {
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15
    };

    /*
     * Combine the cell permutation with the three row rotations.
     * Forward indices are Shuffle[(i + offset) % 16], inverse indices
     * are (InvShuffle[i] + offset) % 16, for offsets 4, 8 and 12.
     */
    static const PACCells rows[2][3] = {
        {
            { 7, 12, 1, 10, 8, 3, 14, 5, 2, 9, 4, 15, 13, 6, 11, 0 },
            { 8, 3, 14, 5, 2, 9, 4, 15, 13, 6, 11, 0, 7, 12, 1, 10 },
            { 2, 9, 4, 15, 13, 6, 11, 0, 7, 12, 1, 10, 8, 3, 14, 5 },
        },
        {
            { 7, 10, 0, 13, 2, 15, 5, 8, 12, 1, 11, 6, 9, 4, 14, 3 },
            { 11, 14, 4, 1, 6, 3, 9, 12, 0, 5, 15, 10, 13, 8, 2, 7 },
            { 15, 2, 8, 5, 10, 7, 13, 0, 4, 9, 3, 14, 1, 12, 6, 11 },
        },
    };

    PACCells a = pac_tbl(rol1, x);
    PACCells b = pac_tbl(rol2, x);

    return pac_tbl(a, rows[inverse][0]) ^ pac_tbl(b, rows[inverse][1]) ^
           pac_tbl(a, rows[inverse][2]);
}

static inline PAC_TARGET PACCells pac_tweak(PACCells x)
{
    static const PACCells perm = {
        4, 5, 6, 7, 11, 2, 3, 8, 12, 13, 14, 15, 0, 1, 10, 9
    };
    static const PACCells rot = {
        0, 8, 9, 1, 2, 10, 11, 3, 4, 12, 13, 5, 6, 14, 15, 7
    };
    static const PACCells mask = {
        0, 0, 15, 0, 15, 0, 0, 15, 0, 0, 0, 15, 15, 0, 15, 15
    };

    x = pac_tbl(x, perm);
    return (x & ~mask) | (pac_tbl(rot, x) & mask);
}

static PAC_TARGET uint64_t pac_simd(uint64_t data, uint64_t modifier,
                                    ARMPACKey key, bool isqarma3)
{
    static const PACCells inverse = {
        3, 6, 12, 9, 14, 11, 1, 4, 8, 13, 7, 2, 5, 0, 10, 15
    };
    static const PACCells sub = {
        11, 6, 8, 15, 12, 0, 9, 14, 3, 7, 4, 5, 13, 2, 1, 10
    };
    static const PACCells inv = {
        5, 14, 13, 8, 10, 11, 1, 9, 2, 6, 15, 0, 4, 12, 7, 3
    };
    static const PACCells sub1 = {
        10, 13, 14, 6, 15, 7, 3, 5, 9, 8, 0, 12, 11, 1, 2, 4
    };
    PACCells s = isqarma3 ? sub1 : sub;
    PACCells r = isqarma3 ? sub1 : inv;
    PACCells k0 = pac_unpack(key.hi);
    PACCells k1 = pac_unpack(key.lo);
    PACCells modk0 = pac_unpack(ror64(key.hi, 1) ^ (key.hi >> 63));
    PACCells t = pac_unpack(modifier);
    PACCells x = pac_unpack(data ^ key.hi);
    PACCells rk[ARRAY_SIZE(pac_rc)];
    int rounds = isqarma3 ? 3 : 5;
    int i;

    /* The reverse half reuses the forward round keys, with Alpha added. */
    for (i = 0; i < rounds; i++) {
        rk[i] = t ^ k1 ^ pac_unpack(pac_rc[i]);
        t = pac_tweak(t);
        x ^= rk[i];
        if (i != 0) {
            x = pac_mix(x, false);
        }
        x = pac_tbl(s, x);
    }

    x = pac_tbl(s, pac_mix(x ^ modk0 ^ t, false));
    x = pac_tbl(pac_mix(x, false) ^ k1, inverse);
    x = pac_mix(pac_tbl(r, x), true) ^ k0 ^ t;

    for (i = rounds - 1; i >= 0; i--) {
        x = pac_tbl(r, x);
        if (i != 0) {
            x = pac_mix(x, true);
        }
        x ^= rk[i] ^ pac_unpack(pac_alpha);
    }
    return pac_pack(x ^ modk0);
}
#endif

#if !defined(PAC_SIMD) || defined(__x86_64__)
static uint64_t pac_cell_shuffle(uint64_t i)
{
    uint64_t o = 0;

    o |= extract64(i, 52, 4);
    o |= extract64(i, 24, 4) << 4;
    o |= extract64(i, 44, 4) << 8;
    o |= extract64(i,  0, 4) << 12;

    o |= extract64(i, 28, 4) << 16;
    o |= extract64(i, 48, 4) << 20;
    o |= extract64(i,  4, 4) << 24;
    o |= extract64(i, 40, 4) << 28;

    o |= extract64(i, 32, 4) << 32;
    o |= extract64(i, 12, 4) << 36;
    o |= extract64(i, 56, 4) << 40;
    o |= extract64(i, 20, 4) << 44;

    o |= extract64(i,  8, 4) << 48;
    o |= extract64(i, 36, 4) << 52;
    o |= extract64(i, 16, 4) << 56;
    o |= extract64(i, 60, 4) << 60;

    return o;
}

static uint64_t pac_cell_inv_shuffle(uint64_t i)
{
    uint64_t o = 0;

    o |= extract64(i, 12, 4);
    o |= extract64(i, 24, 4) << 4;
    o |= extract64(i, 48, 4) << 8;
    o |= extract64(i, 36, 4) << 12;

    o |= extract64(i, 56, 4) << 16;
    o |= extract64(i, 44, 4) << 20;
    o |= extract64(i,  4, 4) << 24;
    o |= extract64(i, 16, 4) << 28;

    o |= i & MAKE_64BIT_MASK(32, 4);
    o |= extract64(i, 52, 4) << 36;
    o |= extract64(i, 28, 4) << 40;
    o |= extract64(i,  8, 4) << 44;

    o |= extract64(i, 20, 4) << 48;
    o |= extract64(i,  0, 4) << 52;
    o |= extract64(i, 40, 4) << 56;
    o |= i & MAKE_64BIT_MASK(60, 4);

    return o;
}

/*
 * Algebraic normal form of PACSub1, PACInvSub and PACSub, respectively.
 * a..d are the input bits from low to high. Each product is the AND of
 * its named planes. For each output plane, the coefficient of monomial k
 * is the XOR of that output bit over all subsets of k.
 */
static uint64_t pac_sub(uint64_t x, bool qarma3, bool inverse)
{
    const uint64_t one = 0x1111111111111111ull;
    uint64_t a = x & one, b = (x >> 1) & one;
    uint64_t c = (x >> 2) & one, d = (x >> 3) & one;
    uint64_t ab = a & b, ac = a & c, ad = a & d;
    uint64_t bc = b & c, bd = b & d, cd = c & d;
    uint64_t abc = ab & c, abd = ab & d, acd = ac & d, bcd = bc & d;
    uint64_t p, q, r, t;

    if (qarma3) {
        p = a ^ ab ^ c ^ ac ^ abc ^ d ^ bd ^ cd;
        q = one ^ a ^ ab ^ ac ^ d ^ ad ^ abd ^ cd;
        r = a ^ b ^ ab ^ c ^ ac ^ ad ^ bd ^ cd ^ acd;
        t = one ^ ab ^ ac ^ bc ^ bd ^ bcd;
    } else if (inverse) {
        p = one ^ a ^ c ^ bc ^ abc ^ d ^ ad ^ bd ^ abd ^ cd ^ bcd;
        q = a ^ ab ^ c ^ ac ^ bc ^ abc ^ d ^ ad ^ acd;
        r = one ^ ab ^ c ^ abc ^ d ^ ad ^ bd ^ abd ^ acd ^ bcd;
        t = a ^ b ^ ab ^ c ^ ac ^ ad ^ cd ^ bcd;
    } else {
        p = one ^ a ^ b ^ c ^ ac ^ abc ^ ad ^ abd ^ cd ^ bcd;
        q = one ^ b ^ ab ^ c ^ bc ^ abd ^ acd;
        r = a ^ c ^ bc ^ bd ^ abd ^ bcd;
        t = one ^ a ^ ab ^ d ^ ad ^ abd ^ cd ^ acd ^ bcd;
    }
    return p | (q << 1) | (r << 2) | (t << 3);
}

static uint64_t pac_mult(uint64_t i)
{
    /* Rotate all sixteen 4-bit cells in parallel, then mix 16-bit rows. */
    uint64_t r1 = ((i & 0x7777777777777777ull) << 1) |
                  ((i >> 3) & 0x1111111111111111ull);
    uint64_t r2 = ((i & 0x3333333333333333ull) << 2) |
                  ((i >> 2) & 0x3333333333333333ull);

    return rol64(r1, 16) ^ rol64(r1, 48) ^ rol64(r2, 32);
}

static uint64_t tweak_shuffle(uint64_t i)
{
    /* Rotate cells 2, 4, 7, 11, 12, 14 and 15 after the permutation. */
    const uint64_t mask = 0xff0ff000f00f0f00ull;
    uint64_t x = ((i >> 16) & 0x0000ffff0000ffffull)
               | (extract64(i, 44, 4) << 16)
               | (extract64(i, 8, 8) << 20)
               | (extract64(i, 32, 4) << 28)
               | (i << 48 & 0x00ff000000000000ull)
               | (extract64(i, 40, 4) << 56)
               | (extract64(i, 36, 4) << 60);
    uint64_t rot = ((x >> 1) & 0x7777777777777777ull) |
                   (((x ^ (x >> 1)) << 3) & 0x8888888888888888ull);

    return (x & ~mask) | (rot & mask);
}

static uint64_t pac_scalar(uint64_t data, uint64_t modifier,
                           ARMPACKey key, bool isqarma3)
{
    int iterations = isqarma3 ? 2 : 4;
    /*
     * Note that in the ARM pseudocode, key0 contains bits <127:64>
     * and key1 contains bits <63:0> of the 128-bit key.
     */
    uint64_t key0 = key.hi, key1 = key.lo;
    uint64_t workingval, runningmod, roundkey, modk0;
    uint64_t tweaks[ARRAY_SIZE(pac_rc)];
    int i;

    modk0 = (key0 << 63) | ((key0 >> 1) ^ (key0 >> 63));
    runningmod = modifier;
    workingval = data ^ key0;

    for (i = 0; i <= iterations; ++i) {
        roundkey = key1 ^ runningmod;
        workingval ^= roundkey;
        workingval ^= pac_rc[i];
        if (i > 0) {
            workingval = pac_cell_shuffle(workingval);
            workingval = pac_mult(workingval);
        }
        workingval = pac_sub(workingval, isqarma3, false);
        /* The inverse rounds consume these same tweaks in reverse order. */
        tweaks[i] = runningmod;
        runningmod = tweak_shuffle(runningmod);
    }
    roundkey = modk0 ^ runningmod;
    workingval ^= roundkey;
    workingval = pac_cell_shuffle(workingval);
    workingval = pac_mult(workingval);
    workingval = pac_sub(workingval, isqarma3, false);
    workingval = pac_cell_shuffle(workingval);
    workingval = pac_mult(workingval);
    workingval ^= key1;
    workingval = pac_cell_inv_shuffle(workingval);
    workingval = pac_sub(workingval, isqarma3, true);
    workingval = pac_mult(workingval);
    workingval = pac_cell_inv_shuffle(workingval);
    workingval ^= key0;
    workingval ^= runningmod;
    for (i = 0; i <= iterations; ++i) {
        workingval = pac_sub(workingval, isqarma3, true);
        if (i < iterations) {
            workingval = pac_mult(workingval);
            workingval = pac_cell_inv_shuffle(workingval);
        }
        runningmod = tweaks[iterations - i];
        roundkey = key1 ^ runningmod;
        workingval ^= pac_rc[iterations - i];
        workingval ^= roundkey;
        workingval ^= pac_alpha;
    }
    workingval ^= modk0;

    return workingval;
}
#endif

static uint64_t pauth_computepac_architected(uint64_t data, uint64_t modifier,
                                             ARMPACKey key, bool isqarma3)
{
#if defined(__x86_64__)
    if (__builtin_cpu_supports("ssse3")) {
        return pac_simd(data, modifier, key, isqarma3);
    }
#elif defined(PAC_SIMD)
    return pac_simd(data, modifier, key, isqarma3);
#endif
#if !defined(PAC_SIMD) || defined(__x86_64__)
    return pac_scalar(data, modifier, key, isqarma3);
#endif
}

static uint64_t pauth_computepac_impdef(uint64_t data, uint64_t modifier,
                                        ARMPACKey key)
{
    return qemu_xxhash64_4(data, modifier, key.lo, key.hi);
}

static uint64_t pauth_computepac(CPUARMState *env, uint64_t data,
                                 uint64_t modifier, ARMPACKey key)
{
    if ((env->cp15.apctl_el1 & APCTL_KernKeyEn) && arm_current_el(env)) {
        key.lo ^= env->keys.kernel.lo;
        key.hi ^= env->keys.kernel.hi;
    }

    if (cpu_isar_feature(aa64_pauth_qarma5, env_archcpu(env))) {
        return pauth_computepac_architected(data, modifier, key, false);
    } else if (cpu_isar_feature(aa64_pauth_qarma3, env_archcpu(env))) {
        return pauth_computepac_architected(data, modifier, key, true);
    } else {
        return pauth_computepac_impdef(data, modifier, key);
    }
}

static uint64_t pauth_addpac(CPUARMState *env, uint64_t ptr, uint64_t modifier,
                             ARMPACKey *key, bool data)
{
    ARMCPU *cpu = env_archcpu(env);
    ARMMMUIdx mmu_idx = arm_stage1_mmu_idx(env);
    ARMVAParameters param = aa64_va_parameters(env, ptr, mmu_idx, data, false);
    ARMPauthFeature pauth_feature = cpu_isar_feature(pauth_feature, cpu);
    uint64_t mask = pauth_ptr_mask(param);
    uint64_t ext = sextract64(ptr, param.tbi ? 55 : 63, 1);
    uint64_t ext_ptr = (ptr & ~mask) | (ext & mask);
    uint64_t pac = pauth_computepac(env, ext_ptr, modifier, *key);

    if (pauth_feature >= PauthFeat_2) {
        pac ^= ptr;
    } else if (unlikely(ptr != ext_ptr)) {
        /* Corrupt the PAC for a non-canonical extension. */
        if (pauth_feature == PauthFeat_EPAC) {
            pac = 0;
        } else {
            pac ^= 1ull << (param.tbi ? 54 : 62);
        }
    }

    /* Preserve the range selector even when the top byte is not ignored. */
    return ext_ptr ^ ((ext_ptr ^ pac) & mask & ~(1ull << 55));
}

static uint64_t pauth_original_ptr(uint64_t ptr, uint64_t mask)
{
    /* Bit 55 is used even in a regime with only one range. */
    return (ptr & ~mask) | (sextract64(ptr, 55, 1) & mask);
}

static G_NORETURN
void pauth_fail_exception(CPUARMState *env, bool data,
                          int keynumber, uintptr_t ra)
{
    raise_exception_ra(env, EXCP_UDEF, syn_pacfail(data, keynumber),
                       exception_target_el(env), ra);
}

static uint64_t pauth_auth(CPUARMState *env, uint64_t ptr, uint64_t modifier,
                           ARMPACKey *key, bool data, int keynumber,
                           uintptr_t ra, bool is_combined)
{
    ARMCPU *cpu = env_archcpu(env);
    ARMMMUIdx mmu_idx = arm_stage1_mmu_idx(env);
    ARMVAParameters param = aa64_va_parameters(env, ptr, mmu_idx, data, false);
    ARMPauthFeature pauth_feature = cpu_isar_feature(pauth_feature, cpu);
    uint64_t mask = pauth_ptr_mask(param);
    uint64_t orig_ptr = pauth_original_ptr(ptr, mask);
    uint64_t pac = pauth_computepac(env, orig_ptr, modifier, *key);
    uint64_t cmp_mask = mask & ~(1ull << 55);

    if (pauth_feature >= PauthFeat_2) {
        ARMPauthFeature fault_feature =
            is_combined ? PauthFeat_FPACCOMBINED : PauthFeat_FPAC;
        uint64_t result = ptr ^ (pac & cmp_mask);

        /* Outside cmp_mask both pointers still agree, including bit 55. */
        if (pauth_feature >= fault_feature && result != orig_ptr) {
            pauth_fail_exception(env, data, keynumber, ra);
        }
        return result;
    }

    if ((pac ^ ptr) & cmp_mask) {
        int error_code = (keynumber << 1) | (keynumber ^ 1);
        if (param.tbi) {
            return deposit64(orig_ptr, 53, 2, error_code);
        } else {
            return deposit64(orig_ptr, 61, 2, error_code);
        }
    }
    return orig_ptr;
}

static uint64_t pauth_strip(CPUARMState *env, uint64_t ptr, bool data)
{
    ARMMMUIdx mmu_idx = arm_stage1_mmu_idx(env);
    ARMVAParameters param = aa64_va_parameters(env, ptr, mmu_idx, data, false);

    return pauth_original_ptr(ptr, pauth_ptr_mask(param));
}

static G_NORETURN
void pauth_trap(CPUARMState *env, int target_el, uintptr_t ra)
{
    raise_exception_ra(env, EXCP_UDEF, syn_pactrap(), target_el, ra);
}

static void pauth_check_trap(CPUARMState *env, int el, uintptr_t ra)
{
    if (el < 2 && arm_is_el2_enabled(env)) {
        uint64_t hcr = arm_hcr_el2_eff(env);
        bool trap = !(hcr & HCR_API);
        if (el == 0) {
            /* Trap only applies to EL1&0 regime.  */
            trap &= (hcr & (HCR_E2H | HCR_TGE)) != (HCR_E2H | HCR_TGE);
        }
        /* FIXME: ARMv8.3-NV: HCR_NV trap takes precedence for ERETA[AB].  */
        if (trap) {
            pauth_trap(env, 2, ra);
        }
    }
    if (el < 3 && arm_feature(env, ARM_FEATURE_EL3)) {
        if (!(env->cp15.scr_el3 & SCR_API)) {
            pauth_trap(env, 3, ra);
        }
    }
}

static bool pauth_key_enabled(CPUARMState *env, int el, uint32_t bit)
{
    if (el > 0 && (env->cp15.apctl_el1 & APCTL_AppleMode)) {
        return true;
    }
    return (arm_sctlr(env, el) & bit) != 0;
}

uint64_t HELPER(pacia)(CPUARMState *env, uint64_t x, uint64_t y)
{
    int el = arm_current_el(env);
    if (!pauth_key_enabled(env, el, SCTLR_EnIA)) {
        return x;
    }
    pauth_check_trap(env, el, GETPC());
    return pauth_addpac(env, x, y, &env->keys.apia, false);
}

uint64_t HELPER(pacib)(CPUARMState *env, uint64_t x, uint64_t y)
{
    int el = arm_current_el(env);
    if (!pauth_key_enabled(env, el, SCTLR_EnIB)) {
        return x;
    }
    pauth_check_trap(env, el, GETPC());
    return pauth_addpac(env, x, y, &env->keys.apib, false);
}

uint64_t HELPER(pacda)(CPUARMState *env, uint64_t x, uint64_t y)
{
    int el = arm_current_el(env);
    if (!pauth_key_enabled(env, el, SCTLR_EnDA)) {
        return x;
    }
    pauth_check_trap(env, el, GETPC());
    return pauth_addpac(env, x, y, &env->keys.apda, true);
}

uint64_t HELPER(pacdb)(CPUARMState *env, uint64_t x, uint64_t y)
{
    int el = arm_current_el(env);
    if (!pauth_key_enabled(env, el, SCTLR_EnDB)) {
        return x;
    }
    pauth_check_trap(env, el, GETPC());
    return pauth_addpac(env, x, y, &env->keys.apdb, true);
}

uint64_t HELPER(pacga)(CPUARMState *env, uint64_t x, uint64_t y)
{
    uint64_t pac;

    pauth_check_trap(env, arm_current_el(env), GETPC());
    pac = pauth_computepac(env, x, y, env->keys.apga);

    return pac & 0xffffffff00000000ull;
}

static uint64_t pauth_autia(CPUARMState *env, uint64_t x, uint64_t y,
                            uintptr_t ra, bool is_combined)
{
    int el = arm_current_el(env);
    if (!pauth_key_enabled(env, el, SCTLR_EnIA)) {
        return x;
    }
    pauth_check_trap(env, el, ra);
    return pauth_auth(env, x, y, &env->keys.apia, false, 0, ra, is_combined);
}

uint64_t HELPER(autia)(CPUARMState *env, uint64_t x, uint64_t y)
{
    return pauth_autia(env, x, y, GETPC(), false);
}

uint64_t HELPER(autia_combined)(CPUARMState *env, uint64_t x, uint64_t y)
{
    return pauth_autia(env, x, y, GETPC(), true);
}

static uint64_t pauth_autib(CPUARMState *env, uint64_t x, uint64_t y,
                            uintptr_t ra, bool is_combined)
{
    int el = arm_current_el(env);
    if (!pauth_key_enabled(env, el, SCTLR_EnIB)) {
        return x;
    }
    pauth_check_trap(env, el, ra);
    return pauth_auth(env, x, y, &env->keys.apib, false, 1, ra, is_combined);
}

uint64_t HELPER(autib)(CPUARMState *env, uint64_t x, uint64_t y)
{
    return pauth_autib(env, x, y, GETPC(), false);
}

uint64_t HELPER(autib_combined)(CPUARMState *env, uint64_t x, uint64_t y)
{
    return pauth_autib(env, x, y, GETPC(), true);
}

static uint64_t pauth_autda(CPUARMState *env, uint64_t x, uint64_t y,
                            uintptr_t ra, bool is_combined)
{
    int el = arm_current_el(env);
    if (!pauth_key_enabled(env, el, SCTLR_EnDA)) {
        return x;
    }
    pauth_check_trap(env, el, ra);
    return pauth_auth(env, x, y, &env->keys.apda, true, 0, ra, is_combined);
}

uint64_t HELPER(autda)(CPUARMState *env, uint64_t x, uint64_t y)
{
    return pauth_autda(env, x, y, GETPC(), false);
}

uint64_t HELPER(autda_combined)(CPUARMState *env, uint64_t x, uint64_t y)
{
    return pauth_autda(env, x, y, GETPC(), true);
}

static uint64_t pauth_autdb(CPUARMState *env, uint64_t x, uint64_t y,
                            uintptr_t ra, bool is_combined)
{
    int el = arm_current_el(env);
    if (!pauth_key_enabled(env, el, SCTLR_EnDB)) {
        return x;
    }
    pauth_check_trap(env, el, ra);
    return pauth_auth(env, x, y, &env->keys.apdb, true, 1, ra, is_combined);
}

uint64_t HELPER(autdb)(CPUARMState *env, uint64_t x, uint64_t y)
{
    return pauth_autdb(env, x, y, GETPC(), false);
}

uint64_t HELPER(autdb_combined)(CPUARMState *env, uint64_t x, uint64_t y)
{
    return pauth_autdb(env, x, y, GETPC(), true);
}

uint64_t HELPER(xpaci)(CPUARMState *env, uint64_t a)
{
    return pauth_strip(env, a, false);
}

uint64_t HELPER(xpacd)(CPUARMState *env, uint64_t a)
{
    return pauth_strip(env, a, true);
}
