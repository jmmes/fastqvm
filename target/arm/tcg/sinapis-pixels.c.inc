/* SPDX-License-Identifier: LGPL-2.1-or-later */
/* AArch64 multiple-structure loads and stores, included by helper-a64.c. */
#include "exec/translation-block.h"

static G_GNUC_NO_INLINE
uint8_t *struct_linear(CPUARMState *env, uint64_t addr, int midx,
                       MMUAccessType access, unsigned bytes)
{
    CPUState *cpu = env_cpu(env);
    CPUTLBDescFast *fast = cpu_tlb_fast(cpu, midx);
    CPUTLBLinearPhysmap *m = &fast->linear;
    uintptr_t *gate = access == MMU_DATA_STORE ? &m->w_limit : &m->r_limit;
    uintptr_t limit;
    uint64_t off;
    void *host;

    if (!fast->linear_enabled || !QTAILQ_EMPTY(&cpu->watchpoints) ||
        cpu->singlestep_enabled || (cpu->tcg_cflags & CF_NOIRQ)) {
        return NULL;
    }
    limit = qatomic_load_acquire(gate);
    off = addr - m->va_base;
    if (off >= limit || bytes > limit - off) {
        return NULL;
    }

    /*
     * Delegate the pinned FlatView and dispatch checks to physmap_host.
     * The probe can refill on a stale view. Never use a one-byte refill
     * as proof of an entire span, or race a remote dirty revocation.
     */
    host = tlb_vaddr_to_host(env, addr, access, midx);
    limit = qatomic_load_acquire(gate);
    off = addr - m->va_base;
    if (off >= limit || bytes > limit - off ||
        host != (void *)(addr + m->addend)) {
        return NULL;
    }
    return host;
}

static uint8_t *struct_ram(CPUARMState *env, uint64_t addr, int midx,
                           bool store, unsigned bytes)
{
    CPUState *cpu = env_cpu(env);
    CPUTLBDescFast *fast = cpu_tlb_fast(cpu, midx);
    MMUAccessType access = store ? MMU_DATA_STORE : MMU_DATA_LOAD;
    uintptr_t index = (addr >> TARGET_PAGE_BITS) &
                      (fast->mask >> CPU_TLB_ENTRY_BITS);
    CPUTLBEntry *entry = &fast->table[index];
    uintptr_t tag;

    if (unlikely((addr & ~TARGET_PAGE_MASK) > TARGET_PAGE_SIZE - bytes)) {
        return NULL;
    }
    tag = qatomic_read(&entry->addr_idx[access]);
    if (likely(tag == (addr & TARGET_PAGE_MASK))) {
        return (uint8_t *)(entry->addend + addr);
    }
    /* Never override a matching page with any slow flag set. */
    if ((tag & TARGET_PAGE_MASK) == (addr & TARGET_PAGE_MASK)) {
        return NULL;
    }
    return struct_linear(env, addr, midx, access, bytes);
}

static inline uint8_t *struct_reg(CPUARMState *env, unsigned rt, unsigned c)
{
    return (uint8_t *)aa64_vfp_qreg(env, (rt + c) % 32);
}

#if defined(__x86_64__) && !defined(__ILP32__)
#include <emmintrin.h>
#include <tmmintrin.h>

static inline __m128i struct_load(const void *p)
{
    return _mm_loadu_si128(p);
}

static inline void struct_store(void *p, __m128i v)
{
    _mm_storeu_si128(p, v);
}

#define SHUF_S(a, b, i, j, k, l) \
    _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(a), _mm_castsi128_ps(b), \
                                    _MM_SHUFFLE(l, k, j, i)))

static inline void unzip2(__m128i a, __m128i b, unsigned size,
                          __m128i *even, __m128i *odd)
{
    switch (size) {
    case MO_8: {
        __m128i mask = _mm_set1_epi16(255);

        *even = _mm_packus_epi16(_mm_and_si128(a, mask), _mm_and_si128(b, mask));
        *odd = _mm_packus_epi16(_mm_srli_epi16(a, 8), _mm_srli_epi16(b, 8));
        break;
    }
    case MO_16:
        /* Sign extension makes PACKSSDW exact for every bit pattern. */
        *even = _mm_packs_epi32(_mm_srai_epi32(_mm_slli_epi32(a, 16), 16),
                               _mm_srai_epi32(_mm_slli_epi32(b, 16), 16));
        *odd = _mm_packs_epi32(_mm_srai_epi32(a, 16), _mm_srai_epi32(b, 16));
        break;
    case MO_32:
        *even = SHUF_S(a, b, 0, 2, 0, 2);
        *odd = SHUF_S(a, b, 1, 3, 1, 3);
        break;
    case MO_64:
        *even = _mm_unpacklo_epi64(a, b);
        *odd = _mm_unpackhi_epi64(a, b);
        break;
    default:
        g_assert_not_reached();
    }
}

static inline void zip2(__m128i a, __m128i b, unsigned size,
                        __m128i *lo, __m128i *hi)
{
    switch (size) {
    case MO_8:
        *lo = _mm_unpacklo_epi8(a, b);
        *hi = _mm_unpackhi_epi8(a, b);
        break;
    case MO_16:
        *lo = _mm_unpacklo_epi16(a, b);
        *hi = _mm_unpackhi_epi16(a, b);
        break;
    case MO_32:
        *lo = _mm_unpacklo_epi32(a, b);
        *hi = _mm_unpackhi_epi32(a, b);
        break;
    case MO_64:
        *lo = _mm_unpacklo_epi64(a, b);
        *hi = _mm_unpackhi_epi64(a, b);
        break;
    default:
        g_assert_not_reached();
    }
}

/*
 * Interleaving the halves of a stream of 3*N lanes moves lane i to
 * 2*i mod (3*N-1), leaving the last lane fixed. After log2(N) rounds
 * lane 3*i+c is at i+c*N. Stores use the inverse permutation.
 */
static inline void transpose3_sse2(__m128i *x, __m128i *y, __m128i *z,
                                   unsigned size, bool store)
{
    __m128i a = *x, b = *y, c = *z;

    if (size == MO_32) {
        if (store) {
            __m128i ab = SHUF_S(a, b, 0, 2, 0, 2);
            __m128i ca = SHUF_S(c, a, 0, 2, 1, 3);
            __m128i bc = SHUF_S(b, c, 1, 3, 1, 3);

            *x = SHUF_S(ab, ca, 0, 2, 0, 2);
            *y = SHUF_S(bc, ab, 0, 2, 1, 3);
            *z = SHUF_S(ca, bc, 1, 3, 1, 3);
        } else {
            __m128i ab = SHUF_S(a, b, 1, 2, 0, 1);
            __m128i bc = SHUF_S(b, c, 2, 3, 1, 2);

            *x = SHUF_S(a, bc, 0, 3, 0, 2);
            *y = SHUF_S(ab, bc, 0, 2, 1, 3);
            *z = SHUF_S(ab, c, 1, 3, 0, 3);
        }
        return;
    }
    for (unsigned i = size; i < MO_128; i++) {
        __m128i u, v, w;

        if (store) {
            __m128i hi, lo;

            unzip2(a, b, size, &u, &hi);
            unzip2(b, c, size, &lo, &w);
            v = _mm_unpacklo_epi64(_mm_srli_si128(lo, 8), hi);
        } else {
            __m128i bh = _mm_srli_si128(b, 8);
            __m128i ah = _mm_srli_si128(a, 8);
            __m128i ch = _mm_srli_si128(c, 8);
            __m128i unused;

            zip2(a, bh, size, &u, &unused);
            zip2(ah, c, size, &v, &unused);
            zip2(b, ch, size, &w, &unused);
        }
        a = u;
        b = v;
        c = w;
    }
    *x = a;
    *y = b;
    *z = c;
}
#undef SHUF_S

#ifdef CONFIG_CPUID_H
static bool struct_ssse3;

static void __attribute__((constructor)) struct_init_x86(void)
{
    unsigned a, b, c, d;

    struct_ssse3 = __get_cpuid(1, &a, &b, &c, &d) && (c & bit_SSSE3);
}

/*
 * Pack two channels at opposite ends of each input, leaving a zero gap.
 * PALIGNR joins adjacent fragments. The other shuffle fills the gap.
 * Halfwords use the same six shuffles with different byte boundaries.
 */
static void __attribute__((target("ssse3")))
transpose3_ssse3(__m128i *x, __m128i *y, __m128i *z, bool half, bool store)
{
    static const int8_t masks[2][2][6][16] = {
        { {
            {  2,  5,  8, 11, 14, -1, -1, -1, -1, -1,  0,  3,  6,  9, 12, 15 },
            {  2,  5,  8, 11, 14, -1, -1, -1, -1, -1,  0,  3,  6,  9, 12, 15 },
            {  2,  5,  8, 11, 14, -1, -1, -1, -1, -1,  0,  3,  6,  9, 12, 15 },
            { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  1,  4,  7, 10, 13 },
            {  1,  4,  7, 10, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 },
            { -1, -1, -1, -1, -1,  1,  4,  7, 10, 13, -1, -1, -1, -1, -1, -1 },
        }, {
            { 10, -1,  0, 11, -1,  1, 12, -1,  2, 13, -1,  3, 14, -1,  4, 15 },
            { -1,  0, -1, -1,  1, -1, -1,  2, -1, -1,  3, -1, -1,  4, -1, -1 },
            { 10, -1,  0, 11, -1,  1, 12, -1,  2, 13, -1,  3, 14, -1,  4, 15 },
            { -1,  5, -1, -1,  6, -1, -1,  7, -1, -1,  8, -1, -1,  9, -1, -1 },
            { 10, -1,  0, 11, -1,  1, 12, -1,  2, 13, -1,  3, 14, -1,  4, 15 },
            { -1, 11, -1, -1, 12, -1, -1, 13, -1, -1, 14, -1, -1, 15, -1, -1 },
        } },
        { {
            {  4,  5, 10, 11, -1, -1, -1, -1, -1, -1,  0,  1,  6,  7, 12, 13 },
            {  2,  3,  8,  9, 14, 15, -1, -1, -1, -1, -1, -1,  4,  5, 10, 11 },
            {  0,  1,  6,  7, 12, 13, -1, -1, -1, -1,  2,  3,  8,  9, 14, 15 },
            { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  4,  5, 10, 11 },
            {  2,  3,  8,  9, 14, 15, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 },
            { -1, -1, -1, -1,  0,  1,  6,  7, 12, 13, -1, -1, -1, -1, -1, -1 },
        }, {
            { 10, 11, -1, -1,  0,  1, 12, 13, -1, -1,  2,  3, 14, 15, -1, -1 },
            { -1, -1,  0,  1, -1, -1, -1, -1,  2,  3, -1, -1, -1, -1,  4,  5 },
            { -1, -1,  0,  1, 12, 13, -1, -1,  2,  3, 14, 15, -1, -1,  4,  5 },
            {  4,  5, -1, -1, -1, -1,  6,  7, -1, -1, -1, -1,  8,  9, -1, -1 },
            {  0,  1, 10, 11, -1, -1,  2,  3, 12, 13, -1, -1,  4,  5, 14, 15 },
            { -1, -1, -1, -1, 12, 13, -1, -1, -1, -1, 14, 15, -1, -1, -1, -1 },
        } },
    };
    const int8_t (*m)[16] = masks[half][store];
    __m128i a = *x, b = *y, c = *z;
    __m128i u, v, w;

#define PERM(v, i) _mm_shuffle_epi8(v, struct_load(m[i]))
    if (store) {
        v = half ? _mm_alignr_epi8(b, b, 4) : _mm_alignr_epi8(b, b, 5);
        w = _mm_alignr_epi8(c, c, 10);
        *x = _mm_or_si128(PERM(_mm_alignr_epi8(a, w, 6), 0), PERM(b, 1));
        *y = _mm_or_si128(PERM(_mm_alignr_epi8(v, a, 6), 2), PERM(c, 3));
        *z = _mm_or_si128(PERM(_mm_alignr_epi8(w, v, 6), 4), PERM(a, 5));
    } else {
        u = PERM(a, 0);
        v = PERM(b, 1);
        w = PERM(c, 2);
        *x = _mm_or_si128(_mm_alignr_epi8(v, u, 10), PERM(c, 3));
        *y = _mm_or_si128(half ? _mm_alignr_epi8(w, v, 6)
                               : _mm_alignr_epi8(w, v, 5), PERM(a, 4));
        u = _mm_alignr_epi8(u, w, 10);
        *z = _mm_or_si128(_mm_alignr_epi8(u, u, 6), PERM(b, 5));
    }
#undef PERM
}
#endif

static inline void transpose4(__m128i *x, __m128i *y, __m128i *z, __m128i *w,
                              unsigned size, bool store)
{
    __m128i a = *x, b = *y, c = *z, d = *w;
    __m128i u, v, p, r;

    if (size == MO_64) {
        if (store) {
            zip2(a, b, MO_64, x, z);
            zip2(c, d, MO_64, y, w);
        } else {
            unzip2(a, c, MO_64, x, y);
            unzip2(b, d, MO_64, z, w);
        }
    } else if (store || size == MO_32) {
        /* For 4S this is the self-inverse 4x4 transpose. */
        zip2(a, b, size, &u, &v);
        zip2(c, d, size, &p, &r);
        zip2(u, p, size + 1, x, y);
        zip2(v, r, size + 1, z, w);
    } else if (size == MO_16) {
        zip2(a, c, MO_16, &u, &v);
        zip2(b, d, MO_16, &p, &r);
        zip2(u, p, MO_16, &a, &b);
        zip2(v, r, MO_16, &c, &d);
        zip2(a, c, MO_16, x, y);
        zip2(b, d, MO_16, z, w);
    } else {
        unzip2(a, b, MO_8, &u, &v);
        unzip2(c, d, MO_8, &p, &r);
        unzip2(u, p, MO_8, x, z);
        unzip2(v, r, MO_8, y, w);
    }
}

static inline QEMU_ALWAYS_INLINE
void struct_transfer(uint8_t *ram, CPUARMState *env, unsigned rt, unsigned n,
                     unsigned size, bool q, bool store)
{
    __m128i a, b, c = _mm_setzero_si128(), d = c;

    if (n == 3 && size == MO_64) {
        /* Two triples, 24 bytes apart. Each MOVQ touches exactly one D. */
        for (unsigned i = 0; i < 3; i++) {
            __m128i *lo = (__m128i *)(ram + 8 * i);
            __m128i *hi = (__m128i *)(ram + 8 * i + 24);

            if (store) {
                a = struct_load(struct_reg(env, rt, i));
                _mm_storel_epi64(lo, a);
                _mm_storel_epi64(hi, _mm_srli_si128(a, 8));
            } else {
                a = _mm_loadl_epi64(lo);
                b = _mm_loadl_epi64(hi);
                struct_store(struct_reg(env, rt, i), _mm_unpacklo_epi64(a, b));
            }
        }
        return;
    }

    if (store) {
        a = struct_load(struct_reg(env, rt, 0));
        b = struct_load(struct_reg(env, rt, 1));
        if (n >= 3) {
            c = struct_load(struct_reg(env, rt, 2));
        }
        if (n == 4) {
            d = struct_load(struct_reg(env, rt, 3));
        }
    } else {
        a = struct_load(ram);
        b = _mm_setzero_si128();
        if (q || n == 4) {
            b = struct_load(ram + 16);
        } else if (n == 3) {
            b = _mm_loadl_epi64((const __m128i *)(ram + 16));
        }
        if (q && n >= 3) {
            c = struct_load(ram + 32);
        }
        if (q && n == 4) {
            d = struct_load(ram + 48);
        }
    }

    if (n == 2) {
        if (store) {
            zip2(a, b, size, &a, &b);
        } else {
            unzip2(a, b, size, &a, &b);
        }
    } else if (n == 3) {
#ifdef CONFIG_CPUID_H
        if (size <= MO_16 && struct_ssse3) {
            transpose3_ssse3(&a, &b, &c, size == MO_16, store);
        } else
#endif
        {
            transpose3_sse2(&a, &b, &c, size, store);
        }
    } else {
        transpose4(&a, &b, &c, &d, size, store);
    }

    if (store) {
        struct_store(ram, a);
        if (q || n == 4) {
            struct_store(ram + 16, b);
        } else if (n == 3) {
            _mm_storel_epi64((__m128i *)(ram + 16), b);
        }
        if (q && n >= 3) {
            struct_store(ram + 32, c);
        }
        if (q && n == 4) {
            struct_store(ram + 48, d);
        }
    } else {
        struct_store(struct_reg(env, rt, 0), a);
        struct_store(struct_reg(env, rt, 1), b);
        if (n >= 3) {
            struct_store(struct_reg(env, rt, 2), c);
        }
        if (n == 4) {
            struct_store(struct_reg(env, rt, 3), d);
        }
    }
}
#elif defined(__aarch64__) && defined(__ARM_NEON) && !HOST_BIG_ENDIAN
#include <arm_neon.h>

static inline QEMU_ALWAYS_INLINE
void struct_transfer(uint8_t *ram, CPUARMState *env, unsigned rt, unsigned n,
                     unsigned size, bool q, bool store)
{
    /* Constant tuple indices keep the NEON values in registers. */
#define READ_REG(I) memcpy(&v.val[I], struct_reg(env, rt, I), sizeof(v.val[I]))
#define WRITE_REG(I) memcpy(struct_reg(env, rt, I), &v.val[I], sizeof(v.val[I]))
#define REGS_2(F) F(0); F(1)
#define REGS_3(F) REGS_2(F); F(2)
#define REGS_4(F) REGS_3(F); F(3)
#define TRANSFER(N, B, L, Q) do {                                         \
        uint##B##x##L##x##N##_t v;                                        \
        if (store) {                                                      \
            REGS_##N(READ_REG);                                          \
            vst##N##Q##_u##B((void *)ram, v);                             \
        } else {                                                          \
            v = vld##N##Q##_u##B((const void *)ram);                      \
            REGS_##N(WRITE_REG);                                         \
        }                                                                 \
    } while (0)
#define CHANNELS(N)                                                       \
    case N:                                                               \
        switch (size + 4 * q) {                                           \
        case MO_8:      TRANSFER(N, 8, 8, );   break;                     \
        case MO_16:     TRANSFER(N, 16, 4, );  break;                     \
        case MO_32:     TRANSFER(N, 32, 2, );  break;                     \
        case MO_8 + 4:  TRANSFER(N, 8, 16, q); break;                     \
        case MO_16 + 4: TRANSFER(N, 16, 8, q); break;                     \
        case MO_32 + 4: TRANSFER(N, 32, 4, q); break;                     \
        case MO_64 + 4: TRANSFER(N, 64, 2, q); break;                     \
        default: g_assert_not_reached();                                  \
        }                                                                 \
        break
    switch (n) {
    CHANNELS(2);
    CHANNELS(3);
    CHANNELS(4);
    }
#undef CHANNELS
#undef TRANSFER
#undef REGS_4
#undef REGS_3
#undef REGS_2
#undef WRITE_REG
#undef READ_REG
}
#else
static inline QEMU_ALWAYS_INLINE
void struct_transfer(uint8_t *ram, CPUARMState *env, unsigned rt, unsigned n,
                     unsigned size, bool q, bool store)
{
    unsigned bytes = 1u << size;

    for (unsigned i = 0; i < (q ? 16 : 8); i += bytes) {
        for (unsigned c = 0; c < n; c++, ram += bytes) {
            for (unsigned j = 0; j < bytes; j++) {
                if (store) {
                    ram[j] = struct_reg(env, rt, c)[H1(i + j)];
                } else {
                    struct_reg(env, rt, c)[H1(i + j)] = ram[j];
                }
            }
        }
    }
}
#endif

static G_GNUC_NO_INLINE
void struct_slow(CPUARMState *env, uint64_t addr, int midx, uintptr_t ra,
                 unsigned rt, unsigned n, unsigned size, unsigned flags)
{
    bool store = flags & 2;
    unsigned lanes = ((flags & 1) ? 16 : 8) >> size;

    for (unsigned i = 0; i < lanes; i++) {
        for (unsigned c = 0; c < n; c++, addr += 1u << size) {
            uint8_t *p = struct_reg(env, rt, c);

            switch (size) {
            case MO_8:
                if (store) {
                    cpu_stb_mmuidx_ra(env, addr, p[H1(i)], midx, ra);
                } else {
                    p[H1(i)] = cpu_ldub_mmuidx_ra(env, addr, midx, ra);
                }
                break;
            case MO_16:
                p += H2(i) * 2;
                if (store) {
                    cpu_stw_le_mmuidx_ra(env, addr, lduw_he_p(p), midx, ra);
                } else {
                    stw_he_p(p, cpu_lduw_le_mmuidx_ra(env, addr, midx, ra));
                }
                break;
            case MO_32:
                p += H4(i) * 4;
                if (store) {
                    cpu_stl_le_mmuidx_ra(env, addr, ldl_he_p(p), midx, ra);
                } else {
                    stl_he_p(p, cpu_ldl_le_mmuidx_ra(env, addr, midx, ra));
                }
                break;
            case MO_64:
                p += i * 8;
                if (store) {
                    cpu_stq_le_mmuidx_ra(env, addr, ldq_he_p(p), midx, ra);
                } else {
                    stq_he_p(p, cpu_ldq_le_mmuidx_ra(env, addr, midx, ra));
                }
                break;
            }
        }
    }
}

void HELPER(sinapis_pixels)(CPUARMState *env, uint64_t addr,
                             uint32_t rt, uint32_t midx, uint32_t flags)
{
    bool q = flags & 1;
    bool store = flags & 2;
    unsigned size = extract32(flags, 2, 2);
    unsigned n = flags >> 4;
    uint8_t *ram = struct_ram(env, addr, midx, store, n * (q ? 16 : 8));

    if (unlikely(!ram)) {
        /*
         * Commit each lane before the next potentially faulting access.
         * The translator clears tails only on normal return.
         */
        struct_slow(env, addr, midx, GETPC(), rt, n, size, flags);
    } else {
        struct_transfer(ram, env, rt, n, size, q, store);
    }
}
