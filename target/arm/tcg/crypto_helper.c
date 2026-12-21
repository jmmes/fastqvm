/*
 * crypto_helper.c - emulate v8 Crypto Extensions instructions
 *
 * Copyright (C) 2013 - 2018 Linaro Ltd <ard.biesheuvel@linaro.org>
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */

#include "qemu/osdep.h"
#include "qemu/bitops.h"

#include "tcg/tcg-gvec-desc.h"
#include "crypto/aes-round.h"
#include "crypto/sm4.h"
#include "vec_internal.h"
#ifdef __x86_64__
#include "host/cpuinfo.h"
#include <immintrin.h>
#elif defined(__aarch64__) && !HOST_BIG_ENDIAN && defined(CONFIG_LINUX)
#include <asm/hwcap.h>
#include <elf.h>
#include <arm_neon.h>
#define HAVE_ARM_SHA
#ifndef HWCAP_SHA512
#define HWCAP_SHA512 (1UL << 21)
#endif
#endif

#define HELPER_H "tcg/helper.h"
#include "exec/helper-proto.h.inc"

/* simd_desc(16, 16, 0) encodes oprsz == maxsz as 2 and maxsz / 8 - 1 as 1. */
static inline bool crypto_single_block(uint32_t desc)
{
    return desc == ((2u << SIMD_OPRSZ_SHIFT) | (1u << SIMD_MAXSZ_SHIFT));
}

/* These instructions only modify the low 16 bytes of the register. */
static inline void clear_tail_16(void *vd, uint32_t desc)
{
    if (unlikely(!crypto_single_block(desc))) {
        assert(simd_oprsz(desc) == 16);
        clear_tail(vd, 16, simd_maxsz(desc));
    }
}

static const AESState aes_zero = { };

typedef void AESRoundFn(AESState *, const AESState *, const AESState *, bool);
typedef void AESMixFn(AESState *, const AESState *, bool);

/* Arm adds the key before SubBytes. The round API adds it at the end. */
static inline void QEMU_ALWAYS_INLINE
aes_round(AESState *d, const AESState *n, const AESState *m, AESRoundFn *fn)
{
    AESState t;

    if (HOST_BIG_ENDIAN) {
        /* Arm vectors store the low 64-bit word first on either host. */
        t.d[0] = n->d[1] ^ m->d[1];
        t.d[1] = n->d[0] ^ m->d[0];
        fn(&t, &t, &aes_zero, false);
        d->d[0] = t.d[1];
        d->d[1] = t.d[0];
    } else {
        t.v = n->v ^ m->v;
        fn(d, &t, &aes_zero, false);
    }
}

static inline void QEMU_ALWAYS_INLINE
do_aes_round(void *vd, void *vn, void *vm, uint32_t desc, AESRoundFn *fn)
{
    intptr_t opr_sz;

    if (likely(crypto_single_block(desc))) {
        aes_round(vd, vn, vm, fn);
        return;
    }
    opr_sz = simd_oprsz(desc);
    for (intptr_t i = 0; i < opr_sz; i += 16) {
        aes_round(vd + i, vn + i, vm + i, fn);
    }
    clear_tail(vd, opr_sz, simd_maxsz(desc));
}

void HELPER(crypto_aese)(void *vd, void *vn, void *vm, uint32_t desc)
{
    do_aes_round(vd, vn, vm, desc, aesenc_SB_SR_AK);
}

void HELPER(crypto_aesd)(void *vd, void *vn, void *vm, uint32_t desc)
{
    do_aes_round(vd, vn, vm, desc, aesdec_ISB_ISR_AK);
}

void HELPER(crypto_aese_mc)(void *vd, void *vn, void *vm, uint32_t desc)
{
    aes_round(vd, vn, vm, aesenc_SB_SR_MC_AK);
    clear_tail_16(vd, desc);
}

void HELPER(crypto_aesd_imc)(void *vd, void *vn, void *vm, uint32_t desc)
{
    aes_round(vd, vn, vm, aesdec_ISB_ISR_IMC_AK);
    clear_tail_16(vd, desc);
}

static inline void QEMU_ALWAYS_INLINE
aes_mix(AESState *d, const AESState *m, AESMixFn *fn)
{
    if (HOST_BIG_ENDIAN) {
        AESState t = { .d = { m->d[1], m->d[0] } };

        fn(&t, &t, false);
        d->d[0] = t.d[1];
        d->d[1] = t.d[0];
    } else {
        fn(d, m, false);
    }
}

static inline void QEMU_ALWAYS_INLINE
do_aes_mix(void *vd, void *vm, uint32_t desc, AESMixFn *fn)
{
    intptr_t opr_sz;

    if (likely(crypto_single_block(desc))) {
        aes_mix(vd, vm, fn);
        return;
    }
    opr_sz = simd_oprsz(desc);
    for (intptr_t i = 0; i < opr_sz; i += 16) {
        aes_mix(vd + i, vm + i, fn);
    }
    clear_tail(vd, opr_sz, simd_maxsz(desc));
}

void HELPER(crypto_aesmc)(void *vd, void *vm, uint32_t desc)
{
    do_aes_mix(vd, vm, desc, aesenc_MC);
}

void HELPER(crypto_aesimc)(void *vd, void *vm, uint32_t desc)
{
    do_aes_mix(vd, vm, desc, aesdec_IMC);
}

#ifdef HAVE_ARM_SHA
/* cpuinfo on AArch64 does not expose the three independent SHA bits. */
static unsigned long sha_hwcap;

static void __attribute__((constructor)) init_sha_hwcap(void)
{
    sha_hwcap = qemu_getauxval(AT_HWCAP);
}

/*
 * On little-endian hosts the register image is already in Arm lane order.
 * Load the complete inputs before the store, including for D == N or M.
 * SHA512 uses the SHA3 assembler extension but its own Linux HWCAP bit.
 */
#define ARM_SHA_3(CAP, EXT, INSN) do {                                      \
    if (sha_hwcap & HWCAP_##CAP) {                                          \
        uint8x16_t d = vld1q_u8(vd);                                        \
        uint8x16_t n = vld1q_u8(vn);                                        \
        uint8x16_t m = vld1q_u8(vm);                                        \
        asm(".arch_extension " EXT "\n\t" INSN                              \
            : "+w"(d) : "w"(n), "w"(m));                                    \
        vst1q_u8(vd, d);                                                    \
        clear_tail_16(vd, desc);                                            \
        return;                                                             \
    }                                                                       \
} while (0)

#define ARM_SHA_2(CAP, EXT, INSN, SRC) do {                                 \
    if (sha_hwcap & HWCAP_##CAP) {                                          \
        uint8x16_t d = vld1q_u8(vd);                                        \
        uint8x16_t m = vld1q_u8(SRC);                                       \
        asm(".arch_extension " EXT "\n\t" INSN : "+w"(d) : "w"(m));         \
        vst1q_u8(vd, d);                                                    \
        clear_tail_16(vd, desc);                                            \
        return;                                                             \
    }                                                                       \
} while (0)
#else
#define ARM_SHA_3(CAP, EXT, INSN) ((void)0)
#define ARM_SHA_2(CAP, EXT, INSN, SRC) ((void)0)
#endif

/*
 * SHA-1 logical functions
 */

static uint32_t cho(uint32_t x, uint32_t y, uint32_t z)
{
    return (x & (y ^ z)) ^ z;
}

static uint32_t par(uint32_t x, uint32_t y, uint32_t z)
{
    return x ^ y ^ z;
}

static uint32_t maj(uint32_t x, uint32_t y, uint32_t z)
{
    return (x & y) | ((x | y) & z);
}

#ifdef __x86_64__
/*
 * CPUINFO_SHA256 covers both SHA-1 and SHA-256 on x86. SHA1RNDS4
 * numbers words from the high end, adds K itself and expects E in
 * the first message word. Arm supplies W + K and a separate E.
 * Cancel the immediate's K even for SHA1P in the last 20 rounds.
 */
#define SHA1_ROUNDS_X86(NAME, IMM, K)                                       \
__attribute__((target("sha,ssse3")))                                        \
static void NAME(void *vd, const void *vn, const void *vm, uint32_t desc)   \
{                                                                           \
    __m128i d = _mm_loadu_si128(vd);                                        \
    __m128i e = _mm_cvtsi32_si128(*(const uint32_t *)vn);                   \
    __m128i wk = _mm_loadu_si128(vm);                                       \
                                                                            \
    wk = _mm_sub_epi32(_mm_add_epi32(wk, e), _mm_set1_epi32(K));            \
    d = _mm_sha1rnds4_epu32(_mm_shuffle_epi32(d, 0x1b),                     \
                            _mm_shuffle_epi32(wk, 0x1b), IMM);              \
    _mm_storeu_si128(vd, _mm_shuffle_epi32(d, 0x1b));                       \
    clear_tail_16(vd, desc);                                                \
}

SHA1_ROUNDS_X86(sha1c_x86, 0, 0x5a827999)
SHA1_ROUNDS_X86(sha1p_x86, 1, 0x6ed9eba1)
SHA1_ROUNDS_X86(sha1m_x86, 2, 0x8f1bbcdc)
#undef SHA1_ROUNDS_X86

__attribute__((target("sha,ssse3")))
static void sha1su0_x86(void *vd, const void *vn, const void *vm, uint32_t desc)
{
    __m128i d = _mm_shuffle_epi32(_mm_loadu_si128(vd), 0x1b);
    __m128i n = _mm_shuffle_epi32(_mm_loadu_si128(vn), 0x1b);
    __m128i m = _mm_loadu_si128(vm);

    /* SHA1MSG1 accounts for W[t-16] and W[t-14]. Arm also XORs W[t-8]. */
    d = _mm_shuffle_epi32(_mm_sha1msg1_epu32(d, n), 0x1b);
    _mm_storeu_si128(vd, _mm_xor_si128(d, m));
    clear_tail_16(vd, desc);
}

__attribute__((target("sha,ssse3")))
static void sha1su1_x86(void *vd, const void *vm, uint32_t desc)
{
    __m128i d = _mm_shuffle_epi32(_mm_loadu_si128(vd), 0x1b);
    __m128i m = _mm_shuffle_epi32(_mm_loadu_si128(vm), 0x1b);

    d = _mm_sha1msg2_epu32(d, m);
    _mm_storeu_si128(vd, _mm_shuffle_epi32(d, 0x1b));
    clear_tail_16(vd, desc);
}
#endif

void HELPER(crypto_sha1su0)(void *vd, void *vn, void *vm, uint32_t desc)
{
    ARM_SHA_3(SHA1, "sha2", "sha1su0 %0.4s, %1.4s, %2.4s");
#ifdef __x86_64__
    if (likely(cpuinfo & CPUINFO_SHA256)) {
        sha1su0_x86(vd, vn, vm, desc);
        return;
    }
#endif
    uint64_t *d = vd, *n = vn, *m = vm;
    uint64_t d0, d1;

    d0 = d[1] ^ d[0] ^ m[0];
    d1 = n[0] ^ d[1] ^ m[1];
    d[0] = d0;
    d[1] = d1;

    clear_tail_16(vd, desc);
}

static inline void QEMU_ALWAYS_INLINE
crypto_sha1_3reg(uint32_t *d, const uint32_t *n, const uint32_t *m,
                 uint32_t desc, uint32_t (*fn)(uint32_t, uint32_t, uint32_t))
{
    uint32_t a = d[H4(0)], b = d[H4(1)], c = d[H4(2)], t = d[H4(3)];
    uint32_t e = n[H4(0)];

    /* Rotate the role of the five registers, writing only E and B. */
#define SHA1_STEP(A, B, C, D, E, I) do {                                    \
    E += rol32(A, 5) + fn(B, C, D) + m[H4(I)];                              \
    B = ror32(B, 2);                                                        \
} while (0)
    SHA1_STEP(a, b, c, t, e, 0);
    SHA1_STEP(e, a, b, c, t, 1);
    SHA1_STEP(t, e, a, b, c, 2);
    SHA1_STEP(c, t, e, a, b, 3);
#undef SHA1_STEP

    d[H4(0)] = b;
    d[H4(1)] = c;
    d[H4(2)] = t;
    d[H4(3)] = e;
    clear_tail_16(d, desc);
}

void HELPER(crypto_sha1c)(void *vd, void *vn, void *vm, uint32_t desc)
{
    ARM_SHA_3(SHA1, "sha2", "sha1c %q0, %s1, %2.4s");
#ifdef __x86_64__
    if (likely(cpuinfo & CPUINFO_SHA256)) {
        sha1c_x86(vd, vn, vm, desc);
        return;
    }
#endif
    crypto_sha1_3reg(vd, vn, vm, desc, cho);
}

void HELPER(crypto_sha1p)(void *vd, void *vn, void *vm, uint32_t desc)
{
    ARM_SHA_3(SHA1, "sha2", "sha1p %q0, %s1, %2.4s");
#ifdef __x86_64__
    if (likely(cpuinfo & CPUINFO_SHA256)) {
        sha1p_x86(vd, vn, vm, desc);
        return;
    }
#endif
    crypto_sha1_3reg(vd, vn, vm, desc, par);
}

void HELPER(crypto_sha1m)(void *vd, void *vn, void *vm, uint32_t desc)
{
    ARM_SHA_3(SHA1, "sha2", "sha1m %q0, %s1, %2.4s");
#ifdef __x86_64__
    if (likely(cpuinfo & CPUINFO_SHA256)) {
        sha1m_x86(vd, vn, vm, desc);
        return;
    }
#endif
    crypto_sha1_3reg(vd, vn, vm, desc, maj);
}

void HELPER(crypto_sha1h)(void *vd, void *vm, uint32_t desc)
{
    uint64_t *rd = vd;
    const uint32_t *m = vm;

    rd[0] = ror32(m[H4(0)], 2);
    rd[1] = 0;

    clear_tail_16(vd, desc);
}

void HELPER(crypto_sha1su1)(void *vd, void *vm, uint32_t desc)
{
    ARM_SHA_2(SHA1, "sha2", "sha1su1 %0.4s, %1.4s", vm);
#ifdef __x86_64__
    if (likely(cpuinfo & CPUINFO_SHA256)) {
        sha1su1_x86(vd, vm, desc);
        return;
    }
#endif
    uint32_t *d = vd;
    const uint32_t *m = vm;
    uint32_t d0 = rol32(d[H4(0)] ^ m[H4(1)], 1);
    uint32_t d1 = rol32(d[H4(1)] ^ m[H4(2)], 1);
    uint32_t d2 = rol32(d[H4(2)] ^ m[H4(3)], 1);
    uint32_t d3 = rol32(d[H4(3)] ^ d0, 1);

    d[H4(0)] = d0;
    d[H4(1)] = d1;
    d[H4(2)] = d2;
    d[H4(3)] = d3;

    clear_tail_16(vd, desc);
}

/*
 * The SHA-256 logical functions, according to
 * http://csrc.nist.gov/groups/STM/cavp/documents/shs/sha256-384-512.pdf
 */

static uint32_t S0(uint32_t x)
{
    return ror32(x, 2) ^ ror32(x, 13) ^ ror32(x, 22);
}

static uint32_t S1(uint32_t x)
{
    return ror32(x, 6) ^ ror32(x, 11) ^ ror32(x, 25);
}

static uint32_t s0(uint32_t x)
{
    return ror32(x, 7) ^ ror32(x, 18) ^ (x >> 3);
}

static uint32_t s1(uint32_t x)
{
    return ror32(x, 17) ^ ror32(x, 19) ^ (x >> 10);
}

#ifdef __x86_64__
/* SHA256RNDS2 updates ABEF and leaves the previous ABEF as CDGH.
 * Pack the two ARM halves in high-to-low x86 word order. Read every
 * input before writing the result, including when vd aliases vm. */
__attribute__((target("sha,ssse3")))
static inline void QEMU_ALWAYS_INLINE
sha256_rounds_x86(void *vd, const void *vn, const void *vm, bool h2)
{
    __m128i abcd = _mm_loadu_si128(h2 ? vn : vd);
    __m128i efgh = _mm_loadu_si128(h2 ? vd : vn);
    __m128i wk = _mm_loadu_si128(vm);
    __m128 lo = _mm_shuffle_ps(_mm_castsi128_ps(efgh), _mm_castsi128_ps(abcd),
                               _MM_SHUFFLE(0, 1, 0, 1));
    __m128 hi = _mm_shuffle_ps(_mm_castsi128_ps(efgh), _mm_castsi128_ps(abcd),
                               _MM_SHUFFLE(2, 3, 2, 3));
    __m128i abef = _mm_castps_si128(lo);
    __m128i cdgh = _mm_castps_si128(hi);
    __m128 result;

    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_srli_si128(wk, 8));
    if (h2) {
        result = _mm_shuffle_ps(_mm_castsi128_ps(abef), _mm_castsi128_ps(cdgh),
                                _MM_SHUFFLE(0, 1, 0, 1));
    } else {
        result = _mm_shuffle_ps(_mm_castsi128_ps(abef), _mm_castsi128_ps(cdgh),
                                _MM_SHUFFLE(2, 3, 2, 3));
    }
    _mm_storeu_si128(vd, _mm_castps_si128(result));
}

__attribute__((target("sha,ssse3")))
static void sha256h_x86(void *vd, const void *vn, const void *vm, uint32_t desc)
{
    sha256_rounds_x86(vd, vn, vm, false);
    clear_tail_16(vd, desc);
}

__attribute__((target("sha,ssse3")))
static void sha256h2_x86(void *vd, const void *vn, const void *vm,
                         uint32_t desc)
{
    sha256_rounds_x86(vd, vn, vm, true);
    clear_tail_16(vd, desc);
}

__attribute__((target("sha,ssse3")))
static void sha256su0_x86(void *vd, const void *vm, uint32_t desc)
{
    __m128i d = _mm_loadu_si128(vd);
    __m128i m = _mm_loadu_si128(vm);

    _mm_storeu_si128(vd, _mm_sha256msg1_epu32(d, m));
    clear_tail_16(vd, desc);
}

__attribute__((target("sha,ssse3")))
static void sha256su1_x86(void *vd, const void *vn, const void *vm,
                          uint32_t desc)
{
    __m128i d = _mm_loadu_si128(vd);
    __m128i n = _mm_loadu_si128(vn);
    __m128i m = _mm_loadu_si128(vm);

    d = _mm_add_epi32(d, _mm_alignr_epi8(m, n, 4));
    _mm_storeu_si128(vd, _mm_sha256msg2_epu32(d, m));
    clear_tail_16(vd, desc);
}
#endif

void HELPER(crypto_sha256h)(void *vd, void *vn, void *vm, uint32_t desc)
{
    ARM_SHA_3(SHA2, "sha2", "sha256h %q0, %q1, %2.4s");
#ifdef __x86_64__
    if (likely(cpuinfo & CPUINFO_SHA256)) {
        sha256h_x86(vd, vn, vm, desc);
        return;
    }
#endif
    uint32_t *out = vd;
    const uint32_t *n = vn, *m = vm;
    uint32_t a = out[H4(0)], b = out[H4(1)], c = out[H4(2)], d = out[H4(3)];
    uint32_t e = n[H4(0)], f = n[H4(1)], g = n[H4(2)], h = n[H4(3)];

#define SHA256_STEP(A, B, C, D, E, F, G, H, I) do {                         \
    uint32_t t = H + S1(E) + cho(E, F, G) + m[H4(I)];                       \
    D += t;                                                                 \
    H = t + S0(A) + maj(A, B, C);                                           \
} while (0)
    SHA256_STEP(a, b, c, d, e, f, g, h, 0);
    SHA256_STEP(h, a, b, c, d, e, f, g, 1);
    SHA256_STEP(g, h, a, b, c, d, e, f, 2);
    SHA256_STEP(f, g, h, a, b, c, d, e, 3);
#undef SHA256_STEP

    out[H4(0)] = e;
    out[H4(1)] = f;
    out[H4(2)] = g;
    out[H4(3)] = h;
    clear_tail_16(vd, desc);
}

void HELPER(crypto_sha256h2)(void *vd, void *vn, void *vm, uint32_t desc)
{
    ARM_SHA_3(SHA2, "sha2", "sha256h2 %q0, %q1, %2.4s");
#ifdef __x86_64__
    if (likely(cpuinfo & CPUINFO_SHA256)) {
        sha256h2_x86(vd, vn, vm, desc);
        return;
    }
#endif
    uint32_t *out = vd;
    const uint32_t *n = vn, *m = vm;
    uint32_t e = out[H4(0)], f = out[H4(1)], g = out[H4(2)], h = out[H4(3)];

    /* H2 needs only E..H and consumes D..A from the original state. */
    h += S1(e) + cho(e, f, g) + m[H4(0)] + n[H4(3)];
    g += S1(h) + cho(h, e, f) + m[H4(1)] + n[H4(2)];
    f += S1(g) + cho(g, h, e) + m[H4(2)] + n[H4(1)];
    e += S1(f) + cho(f, g, h) + m[H4(3)] + n[H4(0)];

    out[H4(0)] = e;
    out[H4(1)] = f;
    out[H4(2)] = g;
    out[H4(3)] = h;
    clear_tail_16(vd, desc);
}

void HELPER(crypto_sha256su0)(void *vd, void *vm, uint32_t desc)
{
    ARM_SHA_2(SHA2, "sha2", "sha256su0 %0.4s, %1.4s", vm);
#ifdef __x86_64__
    if (likely(cpuinfo & CPUINFO_SHA256)) {
        sha256su0_x86(vd, vm, desc);
        return;
    }
#endif
    uint32_t *d = vd;
    const uint32_t *m = vm;
    uint32_t d0 = d[H4(0)] + s0(d[H4(1)]);
    uint32_t d1 = d[H4(1)] + s0(d[H4(2)]);
    uint32_t d2 = d[H4(2)] + s0(d[H4(3)]);
    uint32_t d3 = d[H4(3)] + s0(m[H4(0)]);

    d[H4(0)] = d0;
    d[H4(1)] = d1;
    d[H4(2)] = d2;
    d[H4(3)] = d3;

    clear_tail_16(vd, desc);
}

void HELPER(crypto_sha256su1)(void *vd, void *vn, void *vm, uint32_t desc)
{
    ARM_SHA_3(SHA2, "sha2", "sha256su1 %0.4s, %1.4s, %2.4s");
#ifdef __x86_64__
    if (likely(cpuinfo & CPUINFO_SHA256)) {
        sha256su1_x86(vd, vn, vm, desc);
        return;
    }
#endif
    uint32_t *d = vd;
    const uint32_t *n = vn, *m = vm;
    uint32_t m0 = m[H4(0)];
    uint32_t d0 = d[H4(0)] + s1(m[H4(2)]) + n[H4(1)];
    uint32_t d1 = d[H4(1)] + s1(m[H4(3)]) + n[H4(2)];

    d[H4(0)] = d0;
    d[H4(1)] = d1;
    d[H4(2)] += s1(d0) + n[H4(3)];
    d[H4(3)] += s1(d1) + m0;

    clear_tail_16(vd, desc);
}

/*
 * The SHA-512 logical functions (same as above but using 64-bit operands)
 */

static uint64_t cho512(uint64_t x, uint64_t y, uint64_t z)
{
    return (x & (y ^ z)) ^ z;
}

static uint64_t S0_512(uint64_t x)
{
    return ror64(x, 28) ^ ror64(x, 34) ^ ror64(x, 39);
}

static uint64_t S1_512(uint64_t x)
{
    return ror64(x, 14) ^ ror64(x, 18) ^ ror64(x, 41);
}

static uint64_t s0_512(uint64_t x)
{
    return ror64(x, 1) ^ ror64(x, 8) ^ (x >> 7);
}

static uint64_t s1_512(uint64_t x)
{
    return ror64(x, 19) ^ ror64(x, 61) ^ (x >> 6);
}

void HELPER(crypto_sha512h)(void *vd, void *vn, void *vm, uint32_t desc)
{
    ARM_SHA_3(SHA512, "sha3", "sha512h %q0, %q1, %2.2d");
    uint64_t *rd = vd;
    uint64_t *rn = vn;
    uint64_t *rm = vm;
    uint64_t d0 = rd[0];
    uint64_t d1 = rd[1];

    d1 += S1_512(rm[1]) + cho512(rm[1], rn[0], rn[1]);
    d0 += S1_512(d1 + rm[0]) + cho512(d1 + rm[0], rm[1], rn[0]);

    rd[0] = d0;
    rd[1] = d1;

    clear_tail_16(vd, desc);
}

void HELPER(crypto_sha512h2)(void *vd, void *vn, void *vm, uint32_t desc)
{
    ARM_SHA_3(SHA512, "sha3", "sha512h2 %q0, %q1, %2.2d");
    uint64_t *rd = vd;
    uint64_t *rn = vn;
    uint64_t *rm = vm;
    uint64_t d0 = rd[0];
    uint64_t d1 = rd[1];

    /* Both majorities share two operands. */
    uint64_t both = rm[0] & rm[1];
    uint64_t either = rm[0] | rm[1];

    d1 += S0_512(rm[0]) + (both | (either & rn[0]));
    d0 += S0_512(d1) + (both | (either & d1));

    rd[0] = d0;
    rd[1] = d1;

    clear_tail_16(vd, desc);
}

void HELPER(crypto_sha512su0)(void *vd, void *vn, uint32_t desc)
{
    ARM_SHA_2(SHA512, "sha3", "sha512su0 %0.2d, %1.2d", vn);
    uint64_t *rd = vd;
    uint64_t *rn = vn;
    uint64_t d0 = rd[0];
    uint64_t d1 = rd[1];

    d0 += s0_512(rd[1]);
    d1 += s0_512(rn[0]);

    rd[0] = d0;
    rd[1] = d1;

    clear_tail_16(vd, desc);
}

void HELPER(crypto_sha512su1)(void *vd, void *vn, void *vm, uint32_t desc)
{
    ARM_SHA_3(SHA512, "sha3", "sha512su1 %0.2d, %1.2d, %2.2d");
    uint64_t *rd = vd;
    uint64_t *rn = vn;
    uint64_t *rm = vm;

    rd[0] += s1_512(rn[0]) + rm[0];
    rd[1] += s1_512(rn[1]) + rm[1];

    clear_tail_16(vd, desc);
}

#undef ARM_SHA_2
#undef ARM_SHA_3

static inline uint32_t sm3_p1(uint32_t t)
{
    return t ^ rol32(t, 15) ^ rol32(t, 23);
}

void HELPER(crypto_sm3partw1)(void *vd, void *vn, void *vm, uint32_t desc)
{
    uint32_t *d = vd;
    const uint32_t *n = vn, *m = vm;
    uint32_t d0 = sm3_p1(d[H4(0)] ^ n[H4(0)] ^ rol32(m[H4(1)], 15));

    /* Each subsequent step reads only higher lanes of the inputs. */
    d[H4(0)] = d0;
    d[H4(1)] = sm3_p1(d[H4(1)] ^ n[H4(1)] ^ rol32(m[H4(2)], 15));
    d[H4(2)] = sm3_p1(d[H4(2)] ^ n[H4(2)] ^ rol32(m[H4(3)], 15));
    d[H4(3)] = sm3_p1(d[H4(3)] ^ n[H4(3)] ^ rol32(d0, 15));
    clear_tail_16(vd, desc);
}

void HELPER(crypto_sm3partw2)(void *vd, void *vn, void *vm, uint32_t desc)
{
    uint32_t *d = vd;
    const uint32_t *n = vn, *m = vm;
    uint32_t t = n[H4(0)] ^ rol32(m[H4(0)], 7);
    uint32_t d0 = d[H4(0)] ^ t;
    uint32_t d1 = d[H4(1)] ^ n[H4(1)] ^ rol32(m[H4(1)], 7);
    uint32_t d2 = d[H4(2)] ^ n[H4(2)] ^ rol32(m[H4(2)], 7);
    uint32_t d3 = d[H4(3)] ^ n[H4(3)] ^ rol32(m[H4(3)], 7) ^
                  rol32(sm3_p1(t), 15);

    d[H4(0)] = d0;
    d[H4(1)] = d1;
    d[H4(2)] = d2;
    d[H4(3)] = d3;
    clear_tail_16(vd, desc);
}

static inline void QEMU_ALWAYS_INLINE
crypto_sm3tt(uint32_t *rd, const uint32_t *rn, const uint32_t *rm,
             uint32_t desc, uint32_t opcode)
{
    uint32_t a = rd[H4(3)], b = rd[H4(2)], c = rd[H4(1)];
    uint32_t imm2 = simd_data(desc);
    uint32_t t;

    assert(imm2 < 4);

    if (opcode == 0 || opcode == 2) {
        /* SM3TT1A, SM3TT2A */
        t = par(a, b, c);
    } else if (opcode == 1) {
        /* SM3TT1B */
        t = maj(a, b, c);
    } else if (opcode == 3) {
        /* SM3TT2B */
        t = cho(a, b, c);
    } else {
        qemu_build_not_reached();
    }

    t += rd[H4(0)] + rm[H4(imm2)];

    if (opcode < 2) {
        /* SM3TT1A, SM3TT1B */
        t += rn[H4(3)] ^ ror32(a, 20);
        rd[H4(1)] = ror32(b, 23);
    } else {
        /* SM3TT2A, SM3TT2B */
        t += rn[H4(3)];
        t ^= rol32(t, 9) ^ rol32(t, 17);
        rd[H4(1)] = ror32(b, 13);
    }

    rd[H4(0)] = c;
    rd[H4(2)] = a;
    rd[H4(3)] = t;
    clear_tail_16(rd, desc);
}

#define DO_SM3TT(NAME, OPCODE) \
    void HELPER(NAME)(void *vd, void *vn, void *vm, uint32_t desc) \
    { crypto_sm3tt(vd, vn, vm, desc, OPCODE); }

DO_SM3TT(crypto_sm3tt1a, 0)
DO_SM3TT(crypto_sm3tt1b, 1)
DO_SM3TT(crypto_sm3tt2a, 2)
DO_SM3TT(crypto_sm3tt2b, 3)

#undef DO_SM3TT

static inline void QEMU_ALWAYS_INLINE
sm4_rounds(uint32_t *out, const uint32_t *n, const uint32_t *m, bool key)
{
    uint32_t a = n[H4(0)], b = n[H4(1)], c = n[H4(2)], d = n[H4(3)];

#define SM4_STEP(A, B, C, D, I) do {                                        \
    uint32_t t = sm4_subword(B ^ C ^ D ^ m[H4(I)]);                         \
    if (key) {                                                              \
        A ^= t ^ rol32(t, 13) ^ rol32(t, 23);                               \
    } else {                                                                \
        A ^= t ^ rol32(t, 2) ^ rol32(t, 10) ^ rol32(t, 18) ^ rol32(t, 24);  \
    }                                                                       \
} while (0)
    SM4_STEP(a, b, c, d, 0);
    SM4_STEP(b, c, d, a, 1);
    SM4_STEP(c, d, a, b, 2);
    SM4_STEP(d, a, b, c, 3);
#undef SM4_STEP

    out[H4(0)] = a;
    out[H4(1)] = b;
    out[H4(2)] = c;
    out[H4(3)] = d;
}

static inline void QEMU_ALWAYS_INLINE
do_sm4(void *vd, void *vn, void *vm, uint32_t desc, bool key)
{
    intptr_t opr_sz = simd_oprsz(desc);

    for (intptr_t i = 0; i < opr_sz; i += 16) {
        sm4_rounds(vd + i, vn + i, vm + i, key);
    }
    clear_tail(vd, opr_sz, simd_maxsz(desc));
}

void HELPER(crypto_sm4e)(void *vd, void *vn, void *vm, uint32_t desc)
{
    do_sm4(vd, vn, vm, desc, false);
}

void HELPER(crypto_sm4ekey)(void *vd, void *vn, void *vm, uint32_t desc)
{
    do_sm4(vd, vn, vm, desc, true);
}

void HELPER(crypto_rax1)(void *vd, void *vn, void *vm, uint32_t desc)
{
    intptr_t i, opr_sz = simd_oprsz(desc);
    uint64_t *d = vd, *n = vn, *m = vm;

    for (i = 0; i < opr_sz / 8; ++i) {
        d[i] = n[i] ^ rol64(m[i], 1);
    }
    clear_tail(vd, opr_sz, simd_maxsz(desc));
}
