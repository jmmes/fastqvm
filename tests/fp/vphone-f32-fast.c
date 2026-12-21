/*
 * Differential test of the ARM helper fast paths against integer softfloat.
 * Build for baseline x86-64 and run with and without CPU FMA support.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include "qemu/osdep.h"
#include "../../target/arm/tcg/vec-f32-fast.h"

typedef union {
    uint32_t s[68];
    uint64_t d[34];
} Vec;

enum {
    T_CEQ0 = VF_MIN + 1, T_CGE0, T_CGT0, T_MAXNUM, T_MINNUM, T_SCVTF, T_FCVTZS,
};

static const char *const names[] = {
    "add", "sub", "mul", "fma", "fms", "div", "abd",
    "ceq", "cge", "cgt", "cle0", "clt0", "acge", "acgt", "max", "min",
    "ceq0", "cge0", "cgt0", "maxnum", "minnum", "scvtf", "fcvtzs",
};

static uint64_t rng = 0x9e3779b97f4a7c15ULL;
static long run[2][ARRAY_SIZE(names)], taken[2][ARRAY_SIZE(names)];
static int failures;
static bool enabled, fma_available;

static uint64_t random_bits(void)
{
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
}

static uint64_t lane(const Vec *v, bool wide, int i)
{
    return wide ? v->d[i] : v->s[i];
}

static void put(Vec *v, bool wide, int i, uint64_t x)
{
    if (wide) {
        v->d[i] = x;
    } else {
        v->s[i] = x;
    }
}

static uint64_t sign_bit(bool wide)
{
    return 1ULL << (wide ? 63 : 31);
}

static uint64_t magnitude(uint64_t x, bool wide)
{
    return x & (sign_bit(wide) - 1);
}

/* Both signs of each entry are used, including the two kinds of NaN. */
static const uint64_t edges[][2] = {
    { 0, 0 },
    { 1, 1 },
    { 0x007fffff, 0x000fffffffffffff },
    { 0x00800000, 0x0010000000000000 },
    { 0x00800001, 0x0010000000000001 },
    { 0x3f000000, 0x3fe0000000000000 },
    { 0x3f7fffff, 0x3fefffffffffffff },
    { 0x3f800000, 0x3ff0000000000000 },
    { 0x3f800001, 0x3ff0000000000001 },
    { 0x40000000, 0x4000000000000000 },
    { 0x40400000, 0x4008000000000000 },
    { 0x4effffff, 0x41dfffffe0000000 }, /* 2147483520 */
    { 0x4f000000, 0x41e0000000000000 }, /* 2^31 */
    { 0x4f000001, 0x41e0000020000000 },
    { 0x7f7fffff, 0x7fefffffffffffff },
    { 0x7f800000, 0x7ff0000000000000 },
    { 0x7f800001, 0x7ff0000000000001 },
    { 0x7fc00001, 0x7ff8000000000001 },
};

static uint64_t edge(unsigned i, bool wide)
{
    return edges[i / 2][wide] | (i & 1 ? sign_bit(wide) : 0);
}

static uint64_t pick(bool wide)
{
    uint64_t x = random_bits();
    int shift = wide ? 52 : 23;

    switch (x & 7) {
    case 0:
    case 1:
        return edge(random_bits() % (2 * ARRAY_SIZE(edges)), wide);
    case 2:
    case 3:
        return random_bits();
    default:
        /* Concentrate the remaining exponents around 1. */
        return (random_bits() & (sign_bit(wide) | ((1ULL << shift) - 1))) |
               (((wide ? 992 : 96) + ((x >> 3) & 63)) << shift);
    }
}

static bool fused(int op)
{
    return op == VF32_FMA || op == VF32_FMS;
}

static bool comparison(int op)
{
    return op >= VF_CEQ && op <= T_MINNUM;
}

static bool compare_zero(int op)
{
    return op == VF_CLE || op == VF_CLT || (op >= T_CEQ0 && op <= T_CGT0);
}

static int compare_op(int op)
{
    switch (op) {
    case T_CEQ0:
    case T_CGE0:
    case T_CGT0:
        return VF_CEQ + op - T_CEQ0;
    case T_MAXNUM:
        return VF_MAX;
    case T_MINNUM:
        return VF_MIN;
    default:
        return op;
    }
}

static uint64_t reference(int op, bool wide, uint64_t n, uint64_t m,
                          uint64_t a, float_status *s)
{
#define SOFT(fn, ...) (wide ? float64_##fn(__VA_ARGS__, s) \
                            : float32_##fn(__VA_ARGS__, s))
    switch (op) {
    case VF32_ADD:
        return SOFT(add, n, m);
    case VF32_SUB:
        return SOFT(sub, n, m);
    case VF32_MUL:
        return SOFT(mul, n, m);
    case VF32_FMS:
        n ^= sign_bit(wide);
        /* fall through */
    case VF32_FMA:
        return SOFT(muladd, n, m, a, 0);
    case VF32_DIV:
        return SOFT(div, n, m);
    case VF32_ABD:
        return magnitude(SOFT(sub, n, m), wide);
    case VF_CEQ:
    case T_CEQ0:
        return -SOFT(eq_quiet, n, m);
    case VF_CGE:
    case T_CGE0:
        return -SOFT(le, m, n);
    case VF_CGT:
    case T_CGT0:
        return -SOFT(lt, m, n);
    case VF_CLE:
        return -SOFT(le, n, m);
    case VF_CLT:
        return -SOFT(lt, n, m);
    case VF_ACGE:
        return -SOFT(le, magnitude(m, wide), magnitude(n, wide));
    case VF_ACGT:
        return -SOFT(lt, magnitude(m, wide), magnitude(n, wide));
    case VF_MAX:
        return SOFT(max, n, m);
    case VF_MIN:
        return SOFT(min, n, m);
    case T_MAXNUM:
        return SOFT(maxnum, n, m);
    case T_MINNUM:
        return SOFT(minnum, n, m);
    case T_SCVTF:
        return int32_to_float32((int32_t)n, s);
    case T_FCVTZS:
        if (float32_is_any_nan(n)) {
            float_raise(float_flag_invalid, s);
            return 0;
        }
        return (uint32_t)float32_to_int32_round_to_zero(n, s);
    default:
        abort();
    }
#undef SOFT
}

/* Scalar acceptance oracle, independent of the packed exponent tests. */
static bool accept_lane(int op, bool wide, uint64_t n, uint64_t m,
                        uint64_t a, uint64_t r)
{
    uint64_t min = wide ? 0x0010000000000000 : 0x00800000;
    uint64_t inf = wide ? 0x7ff0000000000000 : 0x7f800000;

    if (op == T_SCVTF) {
        return true;
    }
    if (op == T_FCVTZS) {
        uint32_t mag = magnitude(n, false);

        return !mag || (mag >= min && mag < 0x4f000000) || n == 0xcf000000;
    }
    n = magnitude(n, wide);
    m = magnitude(m, wide);
    a = magnitude(a, wide);
    r = magnitude(r, wide);
    if (comparison(op)) {
        return (!n || (n >= min && n <= inf)) &&
               (!m || (m >= min && m <= inf));
    }
    if ((n && n < min) || n >= inf || (m && m < min) || m >= inf ||
        (fused(op) && ((a && a < min) || a >= inf)) ||
        (op == VF32_DIV && !m)) {
        return false;
    }
    if (r) {
        return r > min && r < inf;
    }
    if (fused(op) || op == VF32_MUL) {
        return !n || !m;
    }
    return op != VF32_DIV || !n;
}

static void check(int op, bool wide, int bytes, int idx, int alias,
                  Vec *n, Vec *m, Vec *a, unsigned csr, unsigned options)
{
    Vec dest, before, ref;
    Vec *d = (Vec *[]){ &dest, n, m, a }[alias];
    int size = wide ? 8 : 4;
    int segment = 16 / size;
    float_status s = { 0 };
    bool ok, expect;
    unsigned now;

    set_default_nan_mode(true, &s);
    set_float_default_nan_pattern(0x40, &s);
    set_float_2nan_prop_rule(float_2nan_prop_s_ab, &s);
    set_float_3nan_prop_rule(float_3nan_prop_s_cab, &s);
    set_float_infzeronan_rule(float_infzeronan_dnan_never, &s);
    set_float_rounding_mode(options & 1 ? float_round_to_zero
                                        : float_round_nearest_even, &s);
    set_float_exception_flags(options & 2 ? 0 : float_flag_inexact, &s);
    set_flush_to_zero(options & 4, &s);
    set_flush_inputs_to_zero(options & 8, &s);
    set_float_detect_tininess(options & 16, &s);

    float_status fs = s, rs = s;
    if (op == T_SCVTF || op == T_FCVTZS) {
        expect = enabled && bytes <= 16 && !(options & 2) &&
                 (op == T_FCVTZS || (!(options & 1) && !(csr & 0x6000)));
    } else if (comparison(op)) {
        expect = enabled && bytes <= 16;
    } else {
        expect = enabled && !(options & 3) && (csr & ~63) == 0x1f80 &&
                 (!fused(op) || fma_available);
    }
    memset(&dest, 0x5a, bytes + 16);
    memcpy(&before, d, bytes + 16);
    memcpy(&ref, d, bytes + 16);
    for (int i = 0; i < bytes / size; i++) {
        int j = idx < 0 ? i : i / segment * segment + idx;
        uint64_t x = lane(n, wide, i);
        uint64_t y = compare_zero(op) ? 0 : lane(m, wide, j);
        uint64_t z = lane(a, wide, i);
        uint64_t r = reference(op, wide, x, y, z, &rs);

        put(&ref, wide, i, r);
        expect &= accept_lane(op, wide, x, y, z, r);
    }
    expect &= get_float_exception_flags(&rs) == get_float_exception_flags(&s);

    _mm_setcsr(csr);
    if (op == T_SCVTF || op == T_FCVTZS) {
        ok = vf32_convert(d, n, &fs, bytes, op == T_FCVTZS);
    } else if (comparison(op)) {
        ok = vf_compare(d, n, compare_zero(op) ? NULL : m, bytes,
                        compare_op(op), wide);
    } else {
        const Vec *acc = fused(op) ? a : NULL;

        ok = wide ? vf64_fast(d, n, m, acc, &fs, bytes, op, idx)
                  : vf32_fast(d, n, m, acc, &fs, bytes, op, idx);
    }
    now = vf_csr();
    _mm_setcsr(0x1f80);
    run[wide][op]++;
    taken[wide][op] += ok;
    if (ok != expect || memcmp(d, ok ? &ref : &before, bytes + 16) ||
        memcmp(&s, &fs, sizeof(s)) ||
        (now != csr && (!ok || comparison(op) ||
                        now != (csr | _MM_EXCEPT_INEXACT)))) {
        if (failures++ < 8) {
            printf("%s%u bytes=%d idx=%d alias=%d opts=%#x MXCSR=%#x->%#x "
                   "taken=%d expected=%d flags=%#x->%#x\n",
                   names[op], size * 8, bytes, idx, alias, options, csr, now,
                   ok, expect, get_float_exception_flags(&s),
                   get_float_exception_flags(&rs));
            for (int i = 0; i < bytes / size; i++) {
                printf("  lane %d got=%016" PRIx64 " soft=%016" PRIx64 "\n",
                       i, lane(d, wide, i), lane(&ref, wide, i));
            }
        }
    }
}

static void boundaries(bool wide)
{
    unsigned count = 2 * ARRAY_SIZE(edges);
    Vec n = { 0 }, m = { 0 }, a = { 0 };

    for (int op = 0; op < ARRAY_SIZE(names); op++) {
        if (wide && op >= T_SCVTF) {
            continue;
        }
        for (int i = 0; i < count; i++) {
            for (int j = 0; j < count; j++) {
                for (int k = 0; k < (fused(op) ? count : 1); k++) {
                    for (int l = 0; l < (wide ? 2 : 4); l++) {
                        put(&n, wide, l, edge(i, wide));
                        put(&m, wide, l, edge(j, wide));
                        put(&a, wide, l, edge(k, wide));
                    }
                    check(op, wide, 16, -1, (i + j + k) % 4,
                          &n, &m, &a, comparison(op) ? 0x7f80 : 0x1f85,
                          comparison(op) ? 3 : 0);
                }
            }
        }
    }
    if (!wide) {
        static const int32_t integers[] = {
            INT32_MIN, INT32_MAX, -16777217, 16777217, -1, 0, 1,
        };

        for (int i = 0; i < ARRAY_SIZE(integers); i++) {
            n.s[0] = integers[i];
            n.s[1] = 0;
            check(T_SCVTF, false, 8, -1, 1, &n, &m, &a, 0x1f80, 0);
        }
    }
    /* The first segment raises inexact, the last has an SNaN. */
    for (int i = 0; i < (wide ? 32 : 64); i++) {
        put(&n, wide, i, wide ? 0x3ff0000000000000 : 0x3f800000);
        put(&m, wide, i, wide ? 0x4008000000000000 : 0x40400000);
    }
    put(&m, wide, wide ? 31 : 63, wide ? 0x7ff0000000000001 : 0x7f800001);
    check(VF32_DIV, wide, 256, -1, 2, &n, &m, &a, 0x1f89, 0);
}

int main(int argc, char **argv)
{
    long trials = argc > 1 ? atol(argv[1]) : 5000000;
    const char *e = getenv("VPHONE_FAST_F32");
    Vec n = { 0 }, m = { 0 }, a = { 0 };

    enabled = !e || *e != '0';
    fma_available = __builtin_cpu_supports("fma");
    softfloat_hardfloat_disabled = true;
    boundaries(false);
    boundaries(true);
    for (long t = 0; t < trials; t++) {
        bool wide = random_bits() & 1;
        int op = random_bits() % (wide ? T_SCVTF : ARRAY_SIZE(names));
        int bytes = (int[]){ wide ? 16 : 8, 16, 16, 32 }[random_bits() % 4];
        int lanes = MAX(bytes, 16) / (wide ? 8 : 4);
        int idx = -1;
        unsigned options = random_bits() & 31;
        unsigned csr = 0x1f80 | (random_bits() & 63);

        if (random_bits() % 4) {
            options &= ~3;
        }
        if (random_bits() % 8 == 0) {
            csr |= (1 + random_bits() % 3) << 13;
        }
        if (random_bits() % 32 == 0) {
            csr |= random_bits() & 1 ? _MM_FLUSH_ZERO_ON : _MM_DENORMALS_ZERO_ON;
        }
        if ((op == VF32_MUL || fused(op)) && random_bits() % 2) {
            idx = random_bits() % (wide ? 2 : 4);
        }
        for (int i = 0; i < lanes; i++) {
            put(&n, wide, i, pick(wide));
            put(&m, wide, i, pick(wide));
            put(&a, wide, i, pick(wide));
        }
        check(op, wide, bytes, idx, random_bits() % 4, &n, &m, &a,
              csr, options);
    }
    printf("enabled=%d FMA=%d random=%ld\n", enabled, fma_available, trials);
    for (int op = 0; op < ARRAY_SIZE(names); op++) {
        printf("%s 32=%ld/%ld", names[op], taken[0][op], run[0][op]);
        if (run[1][op]) {
            printf(" 64=%ld/%ld", taken[1][op], run[1][op]);
        }
        printf("\n");
    }
    printf("%s %d mismatch(es)\n", failures ? "FAIL" : "OK", failures);
    return failures != 0;
}
