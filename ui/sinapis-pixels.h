/* SPDX-License-Identifier: Apache-2.0 */
#ifndef SINAPIS_PIXELS_H
#define SINAPIS_PIXELS_H

#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#if !defined(SINAPIS_SCALAR) && defined(__AVX2__)
#include <immintrin.h>
#elif !defined(SINAPIS_SCALAR) && defined(__SSE2__)
#include <emmintrin.h>
#elif !defined(SINAPIS_SCALAR) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static inline uint32_t load_pixel(const uint8_t *src)
{
    uint32_t v;
    memcpy(&v, src, sizeof(v));
    return v;
}

static inline void opaque_row(uint8_t *dst, const uint8_t *src, unsigned width)
{
    unsigned x = 0;
#if !defined(SINAPIS_SCALAR) && defined(__AVX2__)
    const __m256i mask = _mm256_set1_epi32(0xff000000u);
    for (; x + 8 <= width; x += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(src + 4 * x));
        _mm256_storeu_si256((__m256i *)(dst + 4 * x), _mm256_or_si256(v, mask));
    }
#elif !defined(SINAPIS_SCALAR) && defined(__SSE2__)
    const __m128i mask = _mm_set1_epi32(0xff000000u);
    for (; x + 4 <= width; x += 4) {
        __m128i v = _mm_loadu_si128((const __m128i *)(src + 4 * x));
        _mm_storeu_si128((__m128i *)(dst + 4 * x), _mm_or_si128(v, mask));
    }
#elif !defined(SINAPIS_SCALAR) && defined(__ARM_NEON)
    const uint8x16_t mask = vreinterpretq_u8_u32(vdupq_n_u32(0xff000000u));
    for (; x + 4 <= width; x += 4) {
        vst1q_u8(dst + 4 * x, vorrq_u8(vld1q_u8(src + 4 * x), mask));
    }
#endif
    for (; x < width; x++) {
        uint32_t v = load_pixel(src + 4 * x) | 0xff000000u;
        memcpy(dst + 4 * x, &v, 4);
    }
}

/* Sum B, R and G in separate 16-bit lanes. Sixteen samples and the
 * rounding bias fit each lane, even for white pixels. */
static inline uint64_t channels(const uint8_t *p)
{
    uint32_t v = load_pixel(p);
    return (v & 0xff00ffu) | ((uint64_t)(v & 0xff00u) << 24);
}

static inline uint64_t four_pixels(const uint8_t *p)
{
    return channels(p) + channels(p + 4) + channels(p + 8) + channels(p + 12);
}

static inline void store_average(uint8_t *dst, uint64_t avg)
{
    uint32_t v = 0xff000000u | (avg & 0xff00ffu) | ((avg >> 24) & 0xff00u);
    memcpy(dst, &v, 4);
}

#if !defined(SINAPIS_SCALAR) && defined(__aarch64__) && defined(__ARM_NEON)
/* Each 64-bit lane holds one widened BGRA pixel. Round only after both
 * dimensions have been summed, including for alternating odd samples. */
static inline uint16x8_t sum_two_boxes(const uint8_t *row, size_t stride)
{
    uint8x16_t a = vld1q_u8(row);
    uint8x16_t b = vld1q_u8(row + stride);
    uint64x2_t lo = vreinterpretq_u64_u16(vaddl_u8(vget_low_u8(a), vget_low_u8(b)));
    uint64x2_t hi = vreinterpretq_u64_u16(vaddl_high_u8(a, b));
    return vaddq_u16(vreinterpretq_u16_u64(vuzp1q_u64(lo, hi)),
                     vreinterpretq_u16_u64(vuzp2q_u64(lo, hi)));
}

static inline uint16x4_t sum_box4(const uint8_t *row, size_t stride)
{
    uint8x16_t a = vld1q_u8(row);
    uint8x16_t b = vld1q_u8(row + stride);
    uint8x16_t c = vld1q_u8(row + 2 * stride);
    uint8x16_t d = vld1q_u8(row + 3 * stride);
    uint16x8_t ab = vaddl_u8(vget_low_u8(a), vget_low_u8(b));
    uint16x8_t cd = vaddl_u8(vget_low_u8(c), vget_low_u8(d));
    ab = vaddw_high_u8(vaddw_high_u8(ab, a), b);
    cd = vaddw_high_u8(vaddw_high_u8(cd, c), d);
    uint16x8_t pairs = vaddq_u16(ab, cd);
    return vadd_u16(vget_low_u16(pairs), vget_high_u16(pairs));
}
#endif

static inline void box_row(uint8_t *dst, const uint8_t *row, size_t stride,
                           unsigned width, unsigned ny, unsigned scale)
{
    unsigned x = 0;
    if (scale == 2 && ny == 2) {
#if !defined(SINAPIS_SCALAR) && defined(__aarch64__) && defined(__ARM_NEON)
        const uint8x16_t alpha = vreinterpretq_u8_u32(vdupq_n_u32(0xff000000u));
        for (; x + 8 <= width; x += 8, dst += 16, row += 32) {
            uint16x8_t lo = sum_two_boxes(row, stride);
            uint16x8_t hi = sum_two_boxes(row + 16, stride);
            uint8x16_t avg = vrshrn_high_n_u16(vrshrn_n_u16(lo, 2), hi, 2);
            vst1q_u8(dst, vorrq_u8(avg, alpha));
        }
#endif
        for (; x + 2 <= width; x += 2, dst += 4, row += 8) {
            uint64_t sum = channels(row) + channels(row + 4) +
                           channels(row + stride) + channels(row + stride + 4);
            store_average(dst, (sum + UINT64_C(0x200020002)) >> 2);
        }
    } else if (scale == 4 && ny == 4) {
#if !defined(SINAPIS_SCALAR) && defined(__aarch64__) && defined(__ARM_NEON)
        const uint8x8_t alpha = vreinterpret_u8_u32(vdup_n_u32(0xff000000u));
        for (; x + 8 <= width; x += 8, dst += 8, row += 32) {
            uint16x8_t sum = vcombine_u16(sum_box4(row, stride), sum_box4(row + 16, stride));
            vst1_u8(dst, vorr_u8(vrshrn_n_u16(sum, 4), alpha));
        }
#endif
        for (; x + 4 <= width; x += 4, dst += 4, row += 16) {
            uint64_t sum = four_pixels(row) + four_pixels(row + stride) +
                           four_pixels(row + stride * 2) + four_pixels(row + stride * 3);
            store_average(dst, (sum + UINT64_C(0x800080008)) >> 4);
        }
    }
    /* For a clipped edge, round first and multiply by ceil(65536 / n).
     * The numerator is at most 4088, so the upward error is < 1/16,
     * smaller than the gap between adjacent fractions for every n <= 16. */
    static const unsigned reciprocal[] = {
        0, 65536, 32768, 21846, 16384, 13108, 10923, 9363, 8192,
        7282, 6554, 5958, 5462, 5042, 4682, 4370, 4096,
    };
    for (; x < width; x += scale, dst += 4) {
        unsigned nx = width - x < scale ? width - x : scale;
        unsigned n = nx * ny;
        for (unsigned c = 0; c < 3; c++) {
            unsigned sum = 0;
            for (unsigned j = 0; j < ny; j++) {
                for (unsigned i = 0; i < nx; i++) {
                    sum += row[j * stride + i * 4 + c];
                }
            }
            dst[c] = ((sum + n / 2) * reciprocal[n]) >> 16;
        }
        dst[3] = 255;
        row += nx * 4;
    }
}

static inline bool same_rgb(const uint8_t *src, const uint8_t *last, unsigned width)
{
    unsigned x = 0;
#if !defined(SINAPIS_SCALAR) && defined(__AVX2__)
    const __m256i rgb = _mm256_set1_epi32(0xffffffu);
    for (; x + 8 <= width; x += 8) {
        __m256i a = _mm256_loadu_si256((const __m256i *)(src + 4 * x));
        __m256i b = _mm256_loadu_si256((const __m256i *)(last + 4 * x));
        if (!_mm256_testz_si256(_mm256_xor_si256(a, b), rgb)) {
            return false;
        }
    }
#elif !defined(SINAPIS_SCALAR) && defined(__SSE2__)
    /* Frequently changing rows can exit without a full cache-line load. */
    if (width && ((load_pixel(src) ^ load_pixel(last)) & 0xffffffu)) {
        return false;
    }
    /* Reduce four vectors to one RGB mask; alpha lanes never participate. */
    for (; x + 16 <= width; x += 16) {
        const uint8_t *a = src + 4 * x, *b = last + 4 * x;
        __m128i m0 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)a),
                                     _mm_loadu_si128((const __m128i *)b));
        __m128i m1 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(a + 16)),
                                     _mm_loadu_si128((const __m128i *)(b + 16)));
        __m128i m2 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(a + 32)),
                                     _mm_loadu_si128((const __m128i *)(b + 32)));
        __m128i m3 = _mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(a + 48)),
                                     _mm_loadu_si128((const __m128i *)(b + 48)));
        __m128i equal = _mm_and_si128(_mm_and_si128(m0, m1), _mm_and_si128(m2, m3));
        if ((_mm_movemask_epi8(equal) & 0x7777) != 0x7777) {
            return false;
        }
    }
    for (; x + 4 <= width; x += 4) {
        __m128i a = _mm_loadu_si128((const __m128i *)(src + 4 * x));
        __m128i b = _mm_loadu_si128((const __m128i *)(last + 4 * x));
        if ((_mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) & 0x7777) != 0x7777) {
            return false;
        }
    }
#elif !defined(SINAPIS_SCALAR) && defined(__aarch64__) && defined(__ARM_NEON)
    /* Reduce once per cache line. OR preserves channel positions, so alpha
     * differences still cannot make a static frame dirty. */
    for (; x + 16 <= width; x += 16) {
        const uint8_t *a = src + x * 4, *b = last + x * 4;
        uint8x16_t d0 = veorq_u8(vld1q_u8(a), vld1q_u8(b));
        uint8x16_t d1 = veorq_u8(vld1q_u8(a + 16), vld1q_u8(b + 16));
        uint8x16_t d2 = veorq_u8(vld1q_u8(a + 32), vld1q_u8(b + 32));
        uint8x16_t d3 = veorq_u8(vld1q_u8(a + 48), vld1q_u8(b + 48));
        uint8x16_t diff = vorrq_u8(vorrq_u8(d0, d1), vorrq_u8(d2, d3));
        if (vmaxvq_u32(vandq_u32(vreinterpretq_u32_u8(diff), vdupq_n_u32(0xffffffu)))) {
            return false;
        }
    }
    for (; x + 4 <= width; x += 4) {
        uint8x16_t different = veorq_u8(vld1q_u8(src + 4 * x), vld1q_u8(last + 4 * x));
        if (vmaxvq_u32(vandq_u32(vreinterpretq_u32_u8(different), vdupq_n_u32(0xffffffu)))) {
            return false;
        }
    }
#endif
    for (; x < width; x++) {
        if ((load_pixel(src + x * 4) ^ load_pixel(last + x * 4)) & 0xffffffu) {
            return false;
        }
    }
    return true;
}
#endif
