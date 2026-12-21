#include "WKdm_internal.h"

const char hashLookupTable[] = HASH_LOOKUP_TABLE_CONTENTS;

static void WK_unpack_2bits(const WK_word *src, uint32_t *dst, unsigned words)
{
    for (unsigned i = 0; i < words; i += 4, dst += 16) {
#ifdef WK_NEON
        uint32x4_t x = vld1q_u32(src + i);
        uint32x4_t mask = vdupq_n_u32(TWO_BITS_PACKING_MASK);
        uint32x4x4_t v;

        v.val[0] = vandq_u32(x, mask);
        v.val[1] = vandq_u32(vshrq_n_u32(x, 2), mask);
        v.val[2] = vandq_u32(vshrq_n_u32(x, 4), mask);
        v.val[3] = vandq_u32(vshrq_n_u32(x, 6), mask);
        vst4q_u32(dst, v);
#elif defined(WK_SSE2)
        __m128i x = _mm_loadu_si128((const __m128i *)(src + i));
        __m128i mask = _mm_set1_epi32(TWO_BITS_PACKING_MASK);
        __m128i a = _mm_and_si128(x, mask);
        __m128i b = _mm_and_si128(_mm_srli_epi32(x, 2), mask);
        __m128i c = _mm_and_si128(_mm_srli_epi32(x, 4), mask);
        __m128i d = _mm_and_si128(_mm_srli_epi32(x, 6), mask);
        __m128i lo = _mm_unpacklo_epi32(a, b);
        __m128i hi = _mm_unpacklo_epi32(c, d);
        __m128i *v = (__m128i *)dst;

        v[0] = _mm_unpacklo_epi64(lo, hi);
        v[1] = _mm_unpackhi_epi64(lo, hi);
        lo = _mm_unpackhi_epi32(a, b);
        hi = _mm_unpackhi_epi32(c, d);
        v[2] = _mm_unpacklo_epi64(lo, hi);
        v[3] = _mm_unpackhi_epi64(lo, hi);
#else
        for (unsigned j = 0; j < 4; j++) {
            WK_word x = src[i + j];

            for (unsigned k = 0; k < 4; k++) {
                dst[4 * j + k] = (x >> (k * 2)) & TWO_BITS_PACKING_MASK;
            }
        }
#endif
    }
}

static void WK_unpack_4bits(const WK_word *src, uint32_t *dst, unsigned words)
{
#if defined(WK_NEON) || defined(WK_SSE2)
    for (; words >= 4; words -= 4, src += 4, dst += 8) {
#ifdef WK_NEON
        uint32x4_t x = vld1q_u32(src);
        uint32x4_t mask = vdupq_n_u32(FOUR_BITS_PACKING_MASK);
        uint32x4x2_t v;

        v.val[0] = vandq_u32(x, mask);
        v.val[1] = vandq_u32(vshrq_n_u32(x, 4), mask);
        vst2q_u32(dst, v);
#else
        __m128i x = _mm_loadu_si128((const __m128i *)src);
        __m128i mask = _mm_set1_epi32(FOUR_BITS_PACKING_MASK);
        __m128i a = _mm_and_si128(x, mask);
        __m128i b = _mm_and_si128(_mm_srli_epi32(x, 4), mask);
        __m128i *v = (__m128i *)dst;

        v[0] = _mm_unpacklo_epi32(a, b);
        v[1] = _mm_unpackhi_epi32(a, b);
#endif
    }
#endif
    for (; words; words--, src++, dst += 2) {
        dst[0] = *src & FOUR_BITS_PACKING_MASK;
        dst[1] = (*src >> 4) & FOUR_BITS_PACKING_MASK;
    }
}

static void WK_unpack_3_tenbits(const WK_word *src, uint16_t *dst, unsigned words)
{
    /* The third field includes bits 30 and 31 even on damaged input. */
    for (; words >= 4; words -= 4, src += 4, dst += 12) {
#ifdef WK_NEON
        uint32x4_t x = vld1q_u32(src);
        uint16x4_t mask = vdup_n_u16(LOW_BITS_MASK);
        uint16x4x3_t v;

        v.val[0] = vand_u16(vmovn_u32(x), mask);
        v.val[1] = vand_u16(vshrn_n_u32(x, 10), mask);
        v.val[2] = vmovn_u32(vshrq_n_u32(x, 20));
        vst3_u16(dst, v);
#else
        for (unsigned j = 0; j < 4; j++) {
            dst[j * 3] = src[j] & LOW_BITS_MASK;
            dst[j * 3 + 1] = (src[j] >> 10) & LOW_BITS_MASK;
            dst[j * 3 + 2] = src[j] >> 20;
        }
#endif
    }
    for (; words; words--, src++, dst += 3) {
        dst[0] = *src & LOW_BITS_MASK;
        dst[1] = (*src >> 10) & LOW_BITS_MASK;
        dst[2] = *src >> 20;
    }
}

bool WKdm_decompress(void *src, void *dest, unsigned int size)
{
    const WK_word *src_buf = src;
    WK_word *dest_buf = dest;
    unsigned n = PAGE_SIZE_IN_WORDS;
    unsigned words = size / 4;
    unsigned header = HEADER_SIZE_IN_WORDS + n / 16;
    WK_word dictionary[DICTIONARY_SIZE] = { [0 ... DICTIONARY_SIZE - 1] = 1 };
    WKdmScratch tmp QEMU_UNINITIALIZED;
    const uint8_t *tags = (const uint8_t *)tmp.tags;
    const uint8_t *qp = (const uint8_t *)tmp.qpos;
    const uint8_t *qp_end;
    const uint16_t *low = tmp.low;
    const uint16_t *low_end;
    unsigned q, l, end, qp_words, low_words, miss;

    if (!words) {
        return false;
    }
    if (src_buf[0] == MZV_MAGIC) {
        uint16_t offset;

        if (size < 10 || src_buf == dest_buf) {
            return false;
        }
        /* The legacy reader consumes only the first value and byte offset. */
        memcpy(&offset, src_buf + 2, sizeof(offset));
        if (offset > (n - 1) * 4) {
            return false;
        }
        memset(dest_buf, 0, n * 4);
        memcpy((uint8_t *)dest_buf + offset, src_buf + 1, 4);
        return true;
    }

    if (words <= header) {
        return false;
    }
    q = src_buf[0];
    l = src_buf[1];
    end = src_buf[2];
    if (q >= words || l >= words || end >= words) {
        return false;
    }

    /*
     * Preserve the original strict end check and zero-filled behavior for
     * short or reversed sections without paying a 12 KiB memset on every
     * valid page. Never expand more than a page can consume.
     */
    qp_words = l > q ? MIN(l - q, n / 8) : 0;
    low_words = end > l ? MIN(end - l, (n + 2) / 3) : 0;
    WK_unpack_2bits(src_buf + HEADER_SIZE_IN_WORDS, tmp.tags, n / 16);
    WK_unpack_4bits(src_buf + q, tmp.qpos, qp_words);
    WK_unpack_3_tenbits(src_buf + l, tmp.low, low_words);
    qp_end = qp + qp_words * 8;
    low_end = low + low_words * 3;

    miss = header;
    for (unsigned i = 0; i < n; ) {
        uint8_t tag = tags[i];

        switch (tag) {
        case ZERO_TAG:
            if ((i & 3) == 0 && tmp.tags[i >> 2] == 0) {
                unsigned start = i;
                do {
                    i += 4;
                } while (i < n && tmp.tags[i >> 2] == 0);
                memset(dest_buf + start, 0, (i - start) * 4);
                continue;
            }
            dest_buf[i++] = 0;
            break;
        case EXACT_TAG: {
            unsigned slot = likely(qp < qp_end) ? *qp++ : 0;
            dest_buf[i++] = dictionary[slot];
            break;
        }
        case PARTIAL_TAG: {
            unsigned slot = likely(qp < qp_end) ? *qp++ : 0;
            uint16_t lo = likely(low < low_end) ? *low++ : 0;
            WK_word word = (dictionary[slot] & ~LOW_BITS_MASK) | lo;
            dictionary[slot] = word;
            dest_buf[i++] = word;
            break;
        }
        case MISS_TAG: {
            if (unlikely(miss == words)) {
                return false;
            }
            WK_word word = src_buf[miss++];
            dictionary[wk_slot(word)] = word;
            dest_buf[i++] = word;
            break;
        }
        }
    }
    return true;
}
