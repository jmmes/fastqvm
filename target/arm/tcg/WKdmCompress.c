#include "WKdm_internal.h"

#ifdef WK_SSE2
/* Merge pairs of lanes from two vectors into one, preserving byte order. */
static inline __m128i wk_merge(__m128i a, __m128i b, int shift)
{
    __m128 x = _mm_castsi128_ps(a);
    __m128 y = _mm_castsi128_ps(b);
    __m128i even = _mm_castps_si128(_mm_shuffle_ps(x, y, 0x88));
    __m128i odd = _mm_castps_si128(_mm_shuffle_ps(x, y, 0xdd));

    return _mm_or_si128(even, _mm_slli_epi32(odd, shift));
}
#endif

/* All supported page sizes have a multiple of 64 tags. */
static void WK_pack_2bits(const uint32_t *src, WK_word *dst, unsigned words)
{
    for (unsigned i = 0; i < words; i += 4, src += 16) {
#ifdef WK_NEON
        uint32x4x4_t v = vld4q_u32(src);
        uint32x4_t a = vorrq_u32(v.val[0], vshlq_n_u32(v.val[1], 2));
        uint32x4_t b = vorrq_u32(v.val[2], vshlq_n_u32(v.val[3], 2));

        vst1q_u32(dst + i, vorrq_u32(a, vshlq_n_u32(b, 4)));
#elif defined(WK_SSE2)
        const __m128i *v = (const __m128i *)src;
        __m128i a = wk_merge(v[0], v[1], 2);
        __m128i b = wk_merge(v[2], v[3], 2);

        _mm_storeu_si128((__m128i *)(dst + i), wk_merge(a, b, 4));
#else
        for (unsigned j = 0; j < 4; j++) {
            const uint32_t *s = src + j * 4;
            dst[i + j] = s[0] | (s[1] << 2) | (s[2] << 4) | (s[3] << 6);
        }
#endif
    }
}

static void WK_pack_4bits(const uint32_t *src, WK_word *dst, unsigned words)
{
#if defined(WK_NEON) || defined(WK_SSE2)
    for (; words >= 4; words -= 4, dst += 4, src += 8) {
#ifdef WK_NEON
        uint32x4x2_t v = vld2q_u32(src);

        vst1q_u32(dst, vorrq_u32(v.val[0], vshlq_n_u32(v.val[1], 4)));
#else
        const __m128i *v = (const __m128i *)src;

        _mm_storeu_si128((__m128i *)dst, wk_merge(v[0], v[1], 4));
#endif
    }
#endif
    for (; words; words--, src += 2) {
        *dst++ = src[0] | (src[1] << 4);
    }
}

static void WK_pack_3_tenbits(const uint16_t *src, WK_word *dst, unsigned words)
{
    for (; words >= 4; words -= 4, dst += 4, src += 12) {
#ifdef WK_NEON
        uint16x4x3_t v = vld3_u16(src);
        uint32x4_t a = vorrq_u32(vmovl_u16(v.val[0]), vshll_n_u16(v.val[1], 10));

        vst1q_u32(dst, vorrq_u32(a, vshlq_n_u32(vmovl_u16(v.val[2]), 20)));
#else
        for (unsigned j = 0; j < 4; j++) {
            const uint16_t *s = src + j * 3;
            dst[j] = s[0] | (s[1] << 10) | (s[2] << 20);
        }
#endif
    }
    for (; words; words--, src += 3) {
        *dst++ = src[0] | (src[1] << 10) | (src[2] << 20);
    }
}

/* One bit for each nonzero word, in input order. */
static inline unsigned wk_nonzero_mask(const WK_word *src)
{
#ifdef WK_NEON
    static const uint16_t bits[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    uint32x4_t a = vceqzq_u32(vld1q_u32(src));
    uint32x4_t b = vceqzq_u32(vld1q_u32(src + 4));
    uint16x8_t zero = vmovn_high_u32(vmovn_u32(a), b);

    return vaddvq_u16(vbicq_u16(vld1q_u16(bits), zero));
#elif defined(__AVX2__)
    __m256i v = _mm256_loadu_si256((const __m256i *)src);
    __m256i z = _mm256_cmpeq_epi32(v, _mm256_setzero_si256());

    return _mm256_movemask_ps(_mm256_castsi256_ps(z)) ^ 0xff;
#elif defined(WK_SSE2)
    __m128i a = _mm_loadu_si128((const __m128i *)src);
    __m128i b = _mm_loadu_si128((const __m128i *)(src + 4));
    __m128i z = _mm_setzero_si128();
    unsigned lo = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(a, z)));
    unsigned hi = _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(b, z)));

    return (lo | (hi << 4)) ^ 0xff;
#else
    unsigned mask = 0;

    for (unsigned i = 0; i < 8; i++) {
        mask |= (src[i] != 0) << i;
    }
    return mask;
#endif
}

static void wk_write_mzv(const WK_word *src, WK_word *dst, unsigned n,
                         unsigned size)
{
    uint8_t *out = (uint8_t *)dst;
    unsigned pos = 8;

    /*
     * Preserve the original pre-increment and overlapping stores. Bytes
     * 4..7 stay untouched. Clip the final store if the two bytes beyond
     * the reported length would cross the end of the output buffer.
     */
    dst[0] = MZV_MAGIC;
    for (unsigned i = 0; i < n; i += 8) {
        unsigned mask = wk_nonzero_mask(src + i);

        while (mask) {
            unsigned j = i + __builtin_ctz(mask);
            uint16_t offset = j * 4;

            memcpy(out + pos, src + j, MIN(size - pos, 4u));
            memcpy(out + pos, &offset, 2);
            pos += 6;
            mask &= mask - 1;
        }
    }
}

unsigned int WKdm_compress(void *src, void *dest, unsigned int size)
{
    const WK_word *src_buf = src;
    WK_word *dest_buf = dest;
    unsigned remaining;
    unsigned n = PAGE_SIZE_IN_WORDS;
    unsigned header = HEADER_SIZE_IN_WORDS + n / 16;
    WK_word dictionary[DICTIONARY_SIZE] = { [0 ... DICTIONARY_SIZE - 1] = 1 };
    WKdmScratch tmp QEMU_UNINITIALIZED;
    uint8_t *tags = (uint8_t *)tmp.tags;
    uint8_t *qp = (uint8_t *)tmp.qpos;
    unsigned hits = 0, partial = 0, miss = 0;
    unsigned qp_words, low_words, sparse_size, normal_size;
    WK_word *full;

    if (size > INT_MAX || size <= header * 4) {
        return -1;
    }
    remaining = size - header * 4;
    full = dest_buf + header;

    /* A page of ones matches the preloaded dictionary without a miss. */
    if (src_buf[0] == src_buf[1] &&
        !memcmp(src_buf, src_buf + 1, (n - 1) * sizeof(WK_word))) {
        if (src_buf[0] == 1) {
            if (n / 2 > remaining) {
                return -1;
            }
            dest_buf[0] = header;
            dest_buf[1] = dest_buf[2] = header + n / 8;
            memset(dest_buf + HEADER_SIZE_IN_WORDS, 0xff, n / 4);
            memset(full, 0, n / 2);
            return dest_buf[2] * 4;
        }
        if (src_buf[0] > LOW_BITS_MASK) {
            if (remaining < 4) {
                return -1;
            }
            full[0] = src_buf[0];
        }
        return SV_RETURN;
    }

    for (unsigned i = 0; i < n; ) {
        WK_word word = src_buf[i];
        unsigned slot;
        WK_word diff;

        /* Slots start at one and only nonzero words ever replace them. */
        if (word == 0) {
            if (i + 8 <= n && !wk_nonzero_mask(src_buf + i)) {
                memset(tags + i, ZERO_TAG, 8);
                i += 8;
            } else {
                tags[i++] = ZERO_TAG;
            }
            continue;
        }

        slot = wk_slot(word);
        diff = dictionary[slot] ^ word;
        if (diff == 0) {
            qp[hits++] = slot;
            tags[i++] = EXACT_TAG;
        } else if (diff > LOW_BITS_MASK) {
            if (remaining < 4) {
                return -1;
            }
            remaining -= 4;
            full[miss++] = word;
            dictionary[slot] = word;
            tags[i++] = MISS_TAG;
        } else {
            qp[hits++] = slot;
            tmp.low[partial++] = word & LOW_BITS_MASK;
            dictionary[slot] = word;
            tags[i++] = PARTIAL_TAG;
        }
    }

    if ((miss == 0 && hits == 0) ||
        (partial == 0 && hits == n - 1 && miss == 1 &&
         (tmp.tags[0] & 0xff) == MISS_TAG) ||
        (partial == 1 && hits == n && (tmp.tags[0] & 0xff) == PARTIAL_TAG)) {
        return SV_RETURN;
    }

    /* The format selection uses estimates, not the padded sizes below. */
    sparse_size = (miss + hits) * 6 + 4;
    normal_size = 2 * partial / 3 + miss * 4 + hits / 2 + header * 4;
    if (sparse_size < normal_size) {
        if (sparse_size > size) {
            return -1;
        }
        wk_write_mzv(src_buf, dest_buf, n, size);
        return sparse_size;
    }

    qp_words = (hits + 7) / 8;
    low_words = (partial + 2) / 3;
    if ((qp_words + low_words) * 4 > remaining) {
        return -1;
    }
    memset(qp + hits, 0, qp_words * 8 - hits);
    memset(tmp.low + partial, 0, (low_words * 3 - partial) * sizeof(uint16_t));

    dest_buf[0] = header + miss;
    dest_buf[1] = dest_buf[0] + qp_words;
    dest_buf[2] = dest_buf[1] + low_words;
    WK_pack_2bits(tmp.tags, dest_buf + HEADER_SIZE_IN_WORDS, n / 16);
    WK_pack_4bits(tmp.qpos, dest_buf + dest_buf[0], qp_words);
    WK_pack_3_tenbits(tmp.low, dest_buf + dest_buf[1], low_words);
    return dest_buf[2] * 4;
}
