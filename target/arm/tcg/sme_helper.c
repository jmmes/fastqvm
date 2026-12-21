/*
 * ARM SME Operations
 *
 * Copyright (c) 2022 Linaro, Ltd.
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
#include "tcg/tcg-gvec-desc.h"
#include "exec/helper-proto.h"
#include "accel/tcg/cpu-ldst.h"
#include "qemu/int128.h"
#include "fpu/softfloat.h"
#include "vec_internal.h"
#include "sve_ldst_internal.h"

#if defined(__aarch64__) && defined(__ARM_NEON) && !HOST_BIG_ENDIAN
#include <arm_neon.h>
#if defined(CONFIG_LINUX) && defined(CONFIG_GETAUXVAL)
#include <sys/auxv.h>
#endif
#define SME_NEON

static bool sme_dotprod;
static bool sme_native_fp;

static void __attribute__((constructor)) sme_init_accel(void)
{
    const char *native = getenv("VPHONE_NATIVE_FP");
    const char *fast = getenv("VPHONE_FAST_F32");

    sme_native_fp = !(native && *native == '0') && !(fast && *fast == '0');
#if defined(__ARM_FEATURE_DOTPROD)
    sme_dotprod = true;
#elif defined(CONFIG_LINUX) && defined(CONFIG_GETAUXVAL) && defined(HWCAP_ASIMDDP)
    sme_dotprod = (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#endif
}
#endif

static bool vectors_overlap(ARMVectorReg *x, unsigned nx,
                            ARMVectorReg *y, unsigned ny)
{
    return !(x + nx <= y || y + ny <= x);
}

void helper_set_svcr(CPUARMState *env, uint32_t val, uint32_t mask)
{
    aarch64_set_svcr(env, val, mask);
}

void helper_sme_zero(CPUARMState *env, uint32_t imm, uint32_t svl)
{
    uint32_t i;

    /*
     * Special case clearing the entire ZArray.
     * This falls into the CONSTRAINED UNPREDICTABLE zeroing of any
     * parts of the ZA storage outside of SVL.
     */
    if (imm == 0xff) {
        memset(env->za_state.za, 0, sizeof(env->za_state.za));
        return;
    }

    /*
     * Recall that ZAnH.D[m] is spread across ZA[n+8*m],
     * so each row is discontiguous within ZA[].
     */
    for (i = 0; i < svl; i += 8) {
        unsigned rows = imm & 0xff;

        while (rows) {
            memset(&env->za_state.za[i + ctz32(rows)], 0, svl);
            rows &= rows - 1;
        }
    }
}


/*
 * When considering the ZA storage as an array of elements of
 * type T, the index within that array of the Nth element of
 * a vertical slice of a tile can be calculated like this,
 * regardless of the size of type T. This is because the tiles
 * are interleaved, so if type T is size N bytes then row 1 of
 * the tile is N rows away from row 0. The division by N to
 * convert a byte offset into an array index and the multiplication
 * by N to convert from vslice-index-within-the-tile to
 * the index within the ZA storage cancel out.
 */
#define tile_vslice_index(i) ((i) * sizeof(ARMVectorReg))

/*
 * When doing byte arithmetic on the ZA storage, the element
 * byteoff bytes away in a tile vertical slice is always this
 * many bytes away in the ZA storage, regardless of the
 * size of the tile element, assuming that byteoff is a multiple
 * of the element size. Again this is because of the interleaving
 * of the tiles. For instance if we have 1 byte per element then
 * each row of the ZA storage has one byte of the vslice data,
 * and (counting from 0) byte 8 goes in row 8 of the storage
 * at offset (8 * row-size-in-bytes).
 * If we have 8 bytes per element then each row of the ZA storage
 * has 8 bytes of the data, but there are 8 interleaved tiles and
 * so byte 8 of the data goes into row 1 of the tile,
 * which is again row 8 of the storage, so the offset is still
 * (8 * row-size-in-bytes). Similarly for other element sizes.
 */
#define tile_vslice_offset(byteoff) ((byteoff) * sizeof(ARMVectorReg))


/*
 * One MOVA transfers one column.  For a full 128-bit segment the trip
 * count is constant, so the host can pack/unpack the strided elements
 * without tests between lanes.  A partial segment touches set bits only.
 */
#define DO_MOVA_C(S, TYPE, H, MASK)                                         \
static inline void mova_##S(void *za, void *z, uint16_t *pg,                \
                            uint32_t desc, bool to_vec)                     \
{                                                                           \
    int size = simd_oprsz(desc);                                            \
    for (int i = 0; i < size; i += 16) {                                   \
        unsigned p = pg[H2(i / 16)] & MASK;                                 \
        if (p == MASK) {                                                    \
            _Pragma("GCC unroll 16")                                        \
            for (int j = 0; j < 16; j += sizeof(TYPE)) {                   \
                TYPE *a = za + tile_vslice_offset(i + j);                   \
                TYPE *v = z + H(i + j);                                     \
                if (to_vec) {                                               \
                    *v = *a;                                                \
                } else {                                                    \
                    *a = *v;                                                \
                }                                                           \
            }                                                               \
        } else {                                                            \
            while (p) {                                                     \
                int off = i + ctz32(p);                                     \
                TYPE *a = za + tile_vslice_offset(off);                     \
                TYPE *v = z + H(off);                                       \
                if (to_vec) {                                               \
                    *v = *a;                                                \
                } else {                                                    \
                    *a = *v;                                                \
                }                                                           \
                p &= p - 1;                                                 \
            }                                                               \
        }                                                                   \
    }                                                                       \
}                                                                           \
void HELPER(sme_mova_cz_##S)(void *za, void *vn, void *vg, uint32_t desc)   \
{                                                                           \
    mova_##S(za, vn, vg, desc, false);                                      \
}                                                                           \
void HELPER(sme_mova_zc_##S)(void *vd, void *za, void *vg, uint32_t desc)   \
{                                                                           \
    mova_##S(za, vd, vg, desc, true);                                       \
}

DO_MOVA_C(b, uint8_t, H1, 0xffff)
DO_MOVA_C(h, uint16_t, H1_2, 0x5555)
DO_MOVA_C(s, uint32_t, H1_4, 0x1111)

#undef DO_MOVA_C

void HELPER(sme_mova_cz_d)(void *za, void *vn, void *vg, uint32_t desc)
{
    int i, oprsz = simd_oprsz(desc) / 8;
    uint8_t *pg = vg;
    uint64_t *n = vn;
    uint64_t *a = za;

    for (i = 0; i < oprsz; i++) {
        if (pg[H1(i)] & 1) {
            a[tile_vslice_index(i)] = n[i];
        }
    }
}

void HELPER(sme_mova_cz_q)(void *za, void *vn, void *vg, uint32_t desc)
{
    int i, oprsz = simd_oprsz(desc) / 16;
    uint16_t *pg = vg;
    Int128 *n = vn;
    Int128 *a = za;

    /*
     * Int128 is used here simply to copy 16 bytes, and to simplify
     * the address arithmetic.
     */
    for (i = 0; i < oprsz; i++) {
        if (pg[H2(i)] & 1) {
            a[tile_vslice_index(i)] = n[i];
        }
    }
}

void HELPER(sme_mova_zc_d)(void *vd, void *za, void *vg, uint32_t desc)
{
    int i, oprsz = simd_oprsz(desc) / 8;
    uint8_t *pg = vg;
    uint64_t *d = vd;
    uint64_t *a = za;

    for (i = 0; i < oprsz; i++) {
        if (pg[H1(i)] & 1) {
            d[i] = a[tile_vslice_index(i)];
        }
    }
}

void HELPER(sme_mova_zc_q)(void *vd, void *za, void *vg, uint32_t desc)
{
    int i, oprsz = simd_oprsz(desc) / 16;
    uint16_t *pg = vg;
    Int128 *d = vd;
    Int128 *a = za;

    /*
     * Int128 is used here simply to copy 16 bytes, and to simplify
     * the address arithmetic.
     */
    for (i = 0; i < oprsz; i++, za += sizeof(ARMVectorReg)) {
        if (pg[H2(i)] & 1) {
            d[i] = a[tile_vslice_index(i)];
        }
    }
}

void HELPER(sme2_mova_zc_b)(void *vdst, void *vsrc, uint32_t desc)
{
    const uint8_t *src = vsrc;
    uint8_t *dst = vdst;
    size_t i, n = simd_oprsz(desc);

    for (i = 0; i < n; ++i) {
        dst[i] = src[tile_vslice_index(i)];
    }
}

void HELPER(sme2_mova_zc_h)(void *vdst, void *vsrc, uint32_t desc)
{
    const uint16_t *src = vsrc;
    uint16_t *dst = vdst;
    size_t i, n = simd_oprsz(desc) / 2;

    for (i = 0; i < n; ++i) {
        dst[i] = src[tile_vslice_index(i)];
    }
}

void HELPER(sme2_mova_zc_s)(void *vdst, void *vsrc, uint32_t desc)
{
    const uint32_t *src = vsrc;
    uint32_t *dst = vdst;
    size_t i, n = simd_oprsz(desc) / 4;

    for (i = 0; i < n; ++i) {
        dst[i] = src[tile_vslice_index(i)];
    }
}

void HELPER(sme2_mova_zc_d)(void *vdst, void *vsrc, uint32_t desc)
{
    const uint64_t *src = vsrc;
    uint64_t *dst = vdst;
    size_t i, n = simd_oprsz(desc) / 8;

    for (i = 0; i < n; ++i) {
        dst[i] = src[tile_vslice_index(i)];
    }
}

void HELPER(sme2p1_movaz_zc_b)(void *vdst, void *vsrc, uint32_t desc)
{
    uint8_t *src = vsrc;
    uint8_t *dst = vdst;
    size_t i, n = simd_oprsz(desc);

    for (i = 0; i < n; ++i) {
        dst[i] = src[tile_vslice_index(i)];
        src[tile_vslice_index(i)] = 0;
    }
}

void HELPER(sme2p1_movaz_zc_h)(void *vdst, void *vsrc, uint32_t desc)
{
    uint16_t *src = vsrc;
    uint16_t *dst = vdst;
    size_t i, n = simd_oprsz(desc) / 2;

    for (i = 0; i < n; ++i) {
        dst[i] = src[tile_vslice_index(i)];
        src[tile_vslice_index(i)] = 0;
    }
}

void HELPER(sme2p1_movaz_zc_s)(void *vdst, void *vsrc, uint32_t desc)
{
    uint32_t *src = vsrc;
    uint32_t *dst = vdst;
    size_t i, n = simd_oprsz(desc) / 4;

    for (i = 0; i < n; ++i) {
        dst[i] = src[tile_vslice_index(i)];
        src[tile_vslice_index(i)] = 0;
    }
}

void HELPER(sme2p1_movaz_zc_d)(void *vdst, void *vsrc, uint32_t desc)
{
    uint64_t *src = vsrc;
    uint64_t *dst = vdst;
    size_t i, n = simd_oprsz(desc) / 8;

    for (i = 0; i < n; ++i) {
        dst[i] = src[tile_vslice_index(i)];
        src[tile_vslice_index(i)] = 0;
    }
}

void HELPER(sme2p1_movaz_zc_q)(void *vdst, void *vsrc, uint32_t desc)
{
    Int128 *src = vsrc;
    Int128 *dst = vdst;
    size_t i, n = simd_oprsz(desc) / 16;

    for (i = 0; i < n; ++i) {
        dst[i] = src[tile_vslice_index(i)];
        memset(&src[tile_vslice_index(i)], 0, 16);
    }
}

/*
 * Clear elements in a tile slice comprising len bytes.
 */

typedef void ClearFn(void *ptr, size_t off, size_t len);

static void clear_horizontal(void *ptr, size_t off, size_t len)
{
    memset(ptr + off, 0, len);
}

static void clear_vertical_b(void *vptr, size_t off, size_t len)
{
    for (size_t i = 0; i < len; ++i) {
        *(uint8_t *)(vptr + tile_vslice_offset(i + off)) = 0;
    }
}

static void clear_vertical_h(void *vptr, size_t off, size_t len)
{
    for (size_t i = 0; i < len; i += 2) {
        *(uint16_t *)(vptr + tile_vslice_offset(i + off)) = 0;
    }
}

static void clear_vertical_s(void *vptr, size_t off, size_t len)
{
    for (size_t i = 0; i < len; i += 4) {
        *(uint32_t *)(vptr + tile_vslice_offset(i + off)) = 0;
    }
}

static void clear_vertical_d(void *vptr, size_t off, size_t len)
{
    for (size_t i = 0; i < len; i += 8) {
        *(uint64_t *)(vptr + tile_vslice_offset(i + off)) = 0;
    }
}

static void clear_vertical_q(void *vptr, size_t off, size_t len)
{
    for (size_t i = 0; i < len; i += 16) {
        memset(vptr + tile_vslice_offset(i + off), 0, 16);
    }
}

/*
 * Copy elements from an array into a tile slice comprising len bytes.
 */

typedef void CopyFn(void *dst, const void *src, size_t len);

static void copy_horizontal(void *dst, const void *src, size_t len)
{
    memcpy(dst, src, len);
}

static void copy_vertical_b(void *vdst, const void *vsrc, size_t len)
{
    const uint8_t *src = vsrc;
    uint8_t *dst = vdst;
    size_t i;

    for (i = 0; i < len; ++i) {
        dst[tile_vslice_index(i)] = src[i];
    }
}

static void copy_vertical_h(void *vdst, const void *vsrc, size_t len)
{
    const uint16_t *src = vsrc;
    uint16_t *dst = vdst;
    size_t i;

    for (i = 0; i < len / 2; ++i) {
        dst[tile_vslice_index(i)] = src[i];
    }
}

static void copy_vertical_s(void *vdst, const void *vsrc, size_t len)
{
    const uint32_t *src = vsrc;
    uint32_t *dst = vdst;
    size_t i;

    for (i = 0; i < len / 4; ++i) {
        dst[tile_vslice_index(i)] = src[i];
    }
}

static void copy_vertical_d(void *vdst, const void *vsrc, size_t len)
{
    const uint64_t *src = vsrc;
    uint64_t *dst = vdst;
    size_t i;

    for (i = 0; i < len / 8; ++i) {
        dst[tile_vslice_index(i)] = src[i];
    }
}

static void copy_vertical_q(void *vdst, const void *vsrc, size_t len)
{
    for (size_t i = 0; i < len; i += 16) {
        memcpy(vdst + tile_vslice_offset(i), vsrc + i, 16);
    }
}

void HELPER(sme2_mova_cz_b)(void *vdst, void *vsrc, uint32_t desc)
{
    copy_vertical_b(vdst, vsrc, simd_oprsz(desc));
}

void HELPER(sme2_mova_cz_h)(void *vdst, void *vsrc, uint32_t desc)
{
    copy_vertical_h(vdst, vsrc, simd_oprsz(desc));
}

void HELPER(sme2_mova_cz_s)(void *vdst, void *vsrc, uint32_t desc)
{
    copy_vertical_s(vdst, vsrc, simd_oprsz(desc));
}

void HELPER(sme2_mova_cz_d)(void *vdst, void *vsrc, uint32_t desc)
{
    copy_vertical_d(vdst, vsrc, simd_oprsz(desc));
}

/*
 * Host and TLB primitives for vertical tile slice addressing.
 */

#define DO_LD(NAME, TYPE, HOST, TLB)                                        \
static inline void sme_##NAME##_v_host(void *za, intptr_t off, void *host)  \
{                                                                           \
    TYPE val = HOST(host);                                                  \
    *(TYPE *)(za + tile_vslice_offset(off)) = val;                          \
}                                                                           \
static inline void sme_##NAME##_v_tlb(CPUARMState *env, void *za,           \
                        intptr_t off, target_ulong addr, uintptr_t ra)      \
{                                                                           \
    TYPE val = TLB(env, addr, ra);                                          \
    *(TYPE *)(za + tile_vslice_offset(off)) = val;                          \
}

#define DO_ST(NAME, TYPE, HOST, TLB)                                        \
static inline void sme_##NAME##_v_host(void *za, intptr_t off, void *host)  \
{                                                                           \
    TYPE val = *(TYPE *)(za + tile_vslice_offset(off));                     \
    HOST(host, val);                                                        \
}                                                                           \
static inline void sme_##NAME##_v_tlb(CPUARMState *env, void *za,           \
                        intptr_t off, target_ulong addr, uintptr_t ra)      \
{                                                                           \
    TYPE val = *(TYPE *)(za + tile_vslice_offset(off));                     \
    TLB(env, addr, val, ra);                                                \
}

#define DO_LDQ(HNAME, VNAME) \
static inline void VNAME##_v_host(void *za, intptr_t off, void *host)       \
{                                                                           \
    HNAME##_host(za, tile_vslice_offset(off), host);                        \
}                                                                           \
static inline void VNAME##_v_tlb(CPUARMState *env, void *za, intptr_t off,  \
                               target_ulong addr, uintptr_t ra)             \
{                                                                           \
    HNAME##_tlb(env, za, tile_vslice_offset(off), addr, ra);                \
}

#define DO_STQ(HNAME, VNAME) \
static inline void VNAME##_v_host(void *za, intptr_t off, void *host)       \
{                                                                           \
    HNAME##_host(za, tile_vslice_offset(off), host);                        \
}                                                                           \
static inline void VNAME##_v_tlb(CPUARMState *env, void *za, intptr_t off,  \
                               target_ulong addr, uintptr_t ra)             \
{                                                                           \
    HNAME##_tlb(env, za, tile_vslice_offset(off), addr, ra);                \
}

DO_LD(ld1b, uint8_t, ldub_p, cpu_ldub_data_ra)
DO_LD(ld1h_be, uint16_t, lduw_be_p, cpu_lduw_be_data_ra)
DO_LD(ld1h_le, uint16_t, lduw_le_p, cpu_lduw_le_data_ra)
DO_LD(ld1s_be, uint32_t, ldl_be_p, cpu_ldl_be_data_ra)
DO_LD(ld1s_le, uint32_t, ldl_le_p, cpu_ldl_le_data_ra)
DO_LD(ld1d_be, uint64_t, ldq_be_p, cpu_ldq_be_data_ra)
DO_LD(ld1d_le, uint64_t, ldq_le_p, cpu_ldq_le_data_ra)

DO_LDQ(sve_ld1qq_be, sme_ld1q_be)
DO_LDQ(sve_ld1qq_le, sme_ld1q_le)

DO_ST(st1b, uint8_t, stb_p, cpu_stb_data_ra)
DO_ST(st1h_be, uint16_t, stw_be_p, cpu_stw_be_data_ra)
DO_ST(st1h_le, uint16_t, stw_le_p, cpu_stw_le_data_ra)
DO_ST(st1s_be, uint32_t, stl_be_p, cpu_stl_be_data_ra)
DO_ST(st1s_le, uint32_t, stl_le_p, cpu_stl_le_data_ra)
DO_ST(st1d_be, uint64_t, stq_be_p, cpu_stq_be_data_ra)
DO_ST(st1d_le, uint64_t, stq_le_p, cpu_stq_le_data_ra)

DO_STQ(sve_st1qq_be, sme_st1q_be)
DO_STQ(sve_st1qq_le, sme_st1q_le)

#undef DO_LD
#undef DO_ST
#undef DO_LDQ
#undef DO_STQ

/*
 * Common helper for all contiguous predicated loads.
 */

static inline QEMU_ALWAYS_INLINE
void sme_ld1(CPUARMState *env, void *za, uint64_t *vg,
             const target_ulong addr, uint32_t desc, const uintptr_t ra,
             const int esz, uint32_t mtedesc, bool vertical,
             sve_ldst1_host_fn *host_fn,
             sve_ldst1_tlb_fn *tlb_fn,
             ClearFn *clr_fn,
             CopyFn *cpy_fn)
{
    const intptr_t reg_max = simd_oprsz(desc);
    const intptr_t esize = 1 << esz;
    intptr_t reg_off, reg_last;
    SVEContLdSt info;
    void *host;
    int flags;

    /* Find the active elements.  */
    if (!sve_cont_ldst_elements(&info, addr, vg, reg_max, esz, esize)) {
        /* The entire predicate was false; no load occurs.  */
        clr_fn(za, 0, reg_max);
        return;
    }

    /* Probe the page(s).  Exit with exception for any invalid page. */
    sve_cont_ldst_pages(&info, FAULT_ALL, env, addr, MMU_DATA_LOAD, ra);

    /* Handle watchpoints for all active elements. */
    sve_cont_ldst_watchpoints(&info, env, vg, addr, esize, esize,
                              BP_MEM_READ, ra);

    /*
     * Handle mte checks for all active elements.
     * Since TBI must be set for MTE, !mtedesc => !mte_active.
     */
    if (mtedesc) {
        sve_cont_ldst_mte_check(&info, env, vg, addr, esize, esize,
                                mtedesc, ra);
    }

    flags = info.page[0].flags | info.page[1].flags;
    if (unlikely(flags != 0)) {
        /*
         * At least one page includes MMIO.
         * Any bus operation can fail with cpu_transaction_failed,
         * which for ARM will raise SyncExternal.  Perform the load
         * into scratch memory to preserve register state until the end.
         */
        ARMVectorReg scratch = { };

        reg_off = info.reg_off_first[0];
        reg_last = info.reg_off_last[1];
        if (reg_last < 0) {
            reg_last = info.reg_off_split;
            if (reg_last < 0) {
                reg_last = info.reg_off_last[0];
            }
        }

        do {
            uint64_t pg = vg[reg_off >> 6];
            do {
                if ((pg >> (reg_off & 63)) & 1) {
                    tlb_fn(env, &scratch, reg_off, addr + reg_off, ra);
                }
                reg_off += esize;
            } while (reg_off & 63);
        } while (reg_off <= reg_last);

        cpy_fn(za, &scratch, reg_max);
        return;
    }

    /* The entire operation is in RAM, on valid pages. */

    reg_off = info.reg_off_first[0];
    reg_last = info.reg_off_last[0];
    host = info.page[0].host;

    if (!vertical) {
        memset(za, 0, reg_max);
    } else if (reg_off) {
        clr_fn(za, 0, reg_off);
    }

    while (reg_off <= reg_last) {
        uint64_t pg = vg[reg_off >> 6];
        do {
            if ((pg >> (reg_off & 63)) & 1) {
                host_fn(za, reg_off, host + reg_off);
            } else if (vertical) {
                clr_fn(za, reg_off, esize);
            }
            reg_off += esize;
        } while (reg_off <= reg_last && (reg_off & 63));
    }

    /*
     * Use the slow path to manage the cross-page misalignment.
     * But we know this is RAM and cannot trap.
     */
    reg_off = info.reg_off_split;
    if (unlikely(reg_off >= 0)) {
        tlb_fn(env, za, reg_off, addr + reg_off, ra);
    }

    reg_off = info.reg_off_first[1];
    if (unlikely(reg_off >= 0)) {
        reg_last = info.reg_off_last[1];
        host = info.page[1].host;

        do {
            uint64_t pg = vg[reg_off >> 6];
            do {
                if ((pg >> (reg_off & 63)) & 1) {
                    host_fn(za, reg_off, host + reg_off);
                } else if (vertical) {
                    clr_fn(za, reg_off, esize);
                }
                reg_off += esize;
            } while (reg_off & 63);
        } while (reg_off <= reg_last);
    }
}

static inline QEMU_ALWAYS_INLINE
void sme_ld1_mte(CPUARMState *env, void *za, uint64_t *vg,
                 target_ulong addr, uint64_t desc, uintptr_t ra,
                 const int esz, bool vertical,
                 sve_ldst1_host_fn *host_fn,
                 sve_ldst1_tlb_fn *tlb_fn,
                 ClearFn *clr_fn,
                 CopyFn *cpy_fn)
{
    uint32_t mtedesc = desc >> 32;
    int bit55 = extract64(addr, 55, 1);

    /* Perform gross MTE suppression early. */
    if (!tbi_check(mtedesc, bit55) ||
        tcma_check(mtedesc, bit55, allocation_tag_from_addr(addr))) {
        mtedesc = 0;
    }

    sme_ld1(env, za, vg, addr, desc, ra, esz, mtedesc, vertical,
            host_fn, tlb_fn, clr_fn, cpy_fn);
}

#define DO_LD(L, END, ESZ)                                                 \
void HELPER(sme_ld1##L##END##_h)(CPUARMState *env, void *za, void *vg,     \
                                 target_ulong addr, uint64_t desc)         \
{                                                                          \
    sme_ld1(env, za, vg, addr, desc, GETPC(), ESZ, 0, false,               \
            sve_ld1##L##L##END##_host, sve_ld1##L##L##END##_tlb,           \
            clear_horizontal, copy_horizontal);                            \
}                                                                          \
void HELPER(sme_ld1##L##END##_v)(CPUARMState *env, void *za, void *vg,     \
                                 target_ulong addr, uint64_t desc)         \
{                                                                          \
    sme_ld1(env, za, vg, addr, desc, GETPC(), ESZ, 0, true,                \
            sme_ld1##L##END##_v_host, sme_ld1##L##END##_v_tlb,             \
            clear_vertical_##L, copy_vertical_##L);                        \
}                                                                          \
void HELPER(sme_ld1##L##END##_h_mte)(CPUARMState *env, void *za, void *vg, \
                                     target_ulong addr, uint64_t desc)     \
{                                                                          \
    sme_ld1_mte(env, za, vg, addr, desc, GETPC(), ESZ, false,              \
                sve_ld1##L##L##END##_host, sve_ld1##L##L##END##_tlb,       \
                clear_horizontal, copy_horizontal);                        \
}                                                                          \
void HELPER(sme_ld1##L##END##_v_mte)(CPUARMState *env, void *za, void *vg, \
                                     target_ulong addr, uint64_t desc)     \
{                                                                          \
    sme_ld1_mte(env, za, vg, addr, desc, GETPC(), ESZ, true,               \
                sme_ld1##L##END##_v_host, sme_ld1##L##END##_v_tlb,         \
                clear_vertical_##L, copy_vertical_##L);                    \
}

DO_LD(b, , MO_8)
DO_LD(h, _be, MO_16)
DO_LD(h, _le, MO_16)
DO_LD(s, _be, MO_32)
DO_LD(s, _le, MO_32)
DO_LD(d, _be, MO_64)
DO_LD(d, _le, MO_64)
DO_LD(q, _be, MO_128)
DO_LD(q, _le, MO_128)

#undef DO_LD

/*
 * Common helper for all contiguous predicated stores.
 */

static inline QEMU_ALWAYS_INLINE
void sme_st1(CPUARMState *env, void *za, uint64_t *vg,
             const target_ulong addr, uint32_t desc, const uintptr_t ra,
             const int esz, uint32_t mtedesc, bool vertical,
             sve_ldst1_host_fn *host_fn,
             sve_ldst1_tlb_fn *tlb_fn)
{
    const intptr_t reg_max = simd_oprsz(desc);
    const intptr_t esize = 1 << esz;
    intptr_t reg_off, reg_last;
    SVEContLdSt info;
    void *host;
    int flags;

    /* Find the active elements.  */
    if (!sve_cont_ldst_elements(&info, addr, vg, reg_max, esz, esize)) {
        /* The entire predicate was false; no store occurs.  */
        return;
    }

    /* Probe the page(s).  Exit with exception for any invalid page. */
    sve_cont_ldst_pages(&info, FAULT_ALL, env, addr, MMU_DATA_STORE, ra);

    /* Handle watchpoints for all active elements. */
    sve_cont_ldst_watchpoints(&info, env, vg, addr, esize, esize,
                              BP_MEM_WRITE, ra);

    /*
     * Handle mte checks for all active elements.
     * Since TBI must be set for MTE, !mtedesc => !mte_active.
     */
    if (mtedesc) {
        sve_cont_ldst_mte_check(&info, env, vg, addr, esize, esize,
                                mtedesc, ra);
    }

    flags = info.page[0].flags | info.page[1].flags;
    if (unlikely(flags != 0)) {
        /*
         * At least one page includes MMIO.
         * Any bus operation can fail with cpu_transaction_failed,
         * which for ARM will raise SyncExternal.  We cannot avoid
         * this fault and will leave with the store incomplete.
         */
        reg_off = info.reg_off_first[0];
        reg_last = info.reg_off_last[1];
        if (reg_last < 0) {
            reg_last = info.reg_off_split;
            if (reg_last < 0) {
                reg_last = info.reg_off_last[0];
            }
        }

        do {
            uint64_t pg = vg[reg_off >> 6];
            do {
                if ((pg >> (reg_off & 63)) & 1) {
                    tlb_fn(env, za, reg_off, addr + reg_off, ra);
                }
                reg_off += esize;
            } while (reg_off & 63);
        } while (reg_off <= reg_last);
        return;
    }

    reg_off = info.reg_off_first[0];
    reg_last = info.reg_off_last[0];
    host = info.page[0].host;

    while (reg_off <= reg_last) {
        uint64_t pg = vg[reg_off >> 6];
        do {
            if ((pg >> (reg_off & 63)) & 1) {
                host_fn(za, reg_off, host + reg_off);
            }
            reg_off += 1 << esz;
        } while (reg_off <= reg_last && (reg_off & 63));
    }

    /*
     * Use the slow path to manage the cross-page misalignment.
     * But we know this is RAM and cannot trap.
     */
    reg_off = info.reg_off_split;
    if (unlikely(reg_off >= 0)) {
        tlb_fn(env, za, reg_off, addr + reg_off, ra);
    }

    reg_off = info.reg_off_first[1];
    if (unlikely(reg_off >= 0)) {
        reg_last = info.reg_off_last[1];
        host = info.page[1].host;

        do {
            uint64_t pg = vg[reg_off >> 6];
            do {
                if ((pg >> (reg_off & 63)) & 1) {
                    host_fn(za, reg_off, host + reg_off);
                }
                reg_off += 1 << esz;
            } while (reg_off & 63);
        } while (reg_off <= reg_last);
    }
}

static inline QEMU_ALWAYS_INLINE
void sme_st1_mte(CPUARMState *env, void *za, uint64_t *vg, target_ulong addr,
                 uint64_t desc, uintptr_t ra, int esz, bool vertical,
                 sve_ldst1_host_fn *host_fn,
                 sve_ldst1_tlb_fn *tlb_fn)
{
    uint32_t mtedesc = desc >> 32;
    int bit55 = extract64(addr, 55, 1);

    /* Perform gross MTE suppression early. */
    if (!tbi_check(mtedesc, bit55) ||
        tcma_check(mtedesc, bit55, allocation_tag_from_addr(addr))) {
        mtedesc = 0;
    }

    sme_st1(env, za, vg, addr, desc, ra, esz, mtedesc,
            vertical, host_fn, tlb_fn);
}

#define DO_ST(L, END, ESZ)                                                 \
void HELPER(sme_st1##L##END##_h)(CPUARMState *env, void *za, void *vg,     \
                                 target_ulong addr, uint64_t desc)         \
{                                                                          \
    sme_st1(env, za, vg, addr, desc, GETPC(), ESZ, 0, false,               \
            sve_st1##L##L##END##_host, sve_st1##L##L##END##_tlb);          \
}                                                                          \
void HELPER(sme_st1##L##END##_v)(CPUARMState *env, void *za, void *vg,     \
                                 target_ulong addr, uint64_t desc)         \
{                                                                          \
    sme_st1(env, za, vg, addr, desc, GETPC(), ESZ, 0, true,                \
            sme_st1##L##END##_v_host, sme_st1##L##END##_v_tlb);            \
}                                                                          \
void HELPER(sme_st1##L##END##_h_mte)(CPUARMState *env, void *za, void *vg, \
                                     target_ulong addr, uint64_t desc)     \
{                                                                          \
    sme_st1_mte(env, za, vg, addr, desc, GETPC(), ESZ, false,              \
                sve_st1##L##L##END##_host, sve_st1##L##L##END##_tlb);      \
}                                                                          \
void HELPER(sme_st1##L##END##_v_mte)(CPUARMState *env, void *za, void *vg, \
                                     target_ulong addr, uint64_t desc)     \
{                                                                          \
    sme_st1_mte(env, za, vg, addr, desc, GETPC(), ESZ, true,               \
                sme_st1##L##END##_v_host, sme_st1##L##END##_v_tlb);        \
}

DO_ST(b, , MO_8)
DO_ST(h, _be, MO_16)
DO_ST(h, _le, MO_16)
DO_ST(s, _be, MO_32)
DO_ST(s, _le, MO_32)
DO_ST(d, _be, MO_64)
DO_ST(d, _le, MO_64)
DO_ST(q, _be, MO_128)
DO_ST(q, _le, MO_128)

#undef DO_ST

/*
 * Each predicate word covers 64 bytes in guest order. Ignore unused bits
 * in the last word and select only the first bit of each element.
 */
static inline uint64_t sme_pred_mask(int size, unsigned mask)
{
    return (mask * UINT64_C(0x0001000100010001)) >> (64 - MIN(size, 64));
}

#define DO_ADDA(S, TYPE, H, MASK)                                           \
static inline void do_adda_##S(void *vza, void *vzn, uint64_t *pn,          \
                               uint64_t *pm, uint32_t desc, bool vert)      \
{                                                                           \
    typedef TYPE Vec __attribute__((vector_size(16)));                      \
    int size = simd_oprsz(desc);                                            \
    for (int j = 0; j < size; j += 64) {                                    \
        uint64_t mask = sme_pred_mask(size - j, MASK);                      \
        uint64_t cols = pm[j / 64] & mask;                                  \
        int len = MIN(size - j, 64);                                        \
        if (!cols) {                                                        \
            continue;                                                       \
        }                                                                   \
        for (int i = 0; i < size; i += 64) {                                \
            uint64_t rows = pn[i / 64] & sme_pred_mask(size - i, MASK);     \
            while (rows) {                                                  \
                int row = i + ctz64(rows);                                  \
                void *a = vza + tile_vslice_offset(row) + j;                \
                TYPE n = *(TYPE *)(vzn + H(row));                           \
                if (cols == mask) {                                         \
                    for (int k = 0; k < len; k += 16) {                     \
                        Vec *dst = a + k;                                   \
                        Vec *src = vzn + j + k;                             \
                        if (vert) {                                         \
                            *dst += n;                                      \
                        } else {                                            \
                            *dst += *src;                                   \
                        }                                                   \
                    }                                                       \
                } else {                                                    \
                    for (uint64_t c = cols; c; c &= c - 1) {                \
                        int k = H(ctz64(c));                                \
                        TYPE *src = vzn + j + k;                            \
                        *(TYPE *)(a + k) += vert ? n : *src;                \
                    }                                                       \
                }                                                           \
                rows &= rows - 1;                                           \
            }                                                               \
        }                                                                   \
    }                                                                       \
}                                                                           \
void HELPER(sme_addha_##S)(void *za, void *zn, void *pn, void *pm,          \
                           uint32_t desc)                                   \
{                                                                           \
    do_adda_##S(za, zn, pn, pm, desc, false);                               \
}                                                                           \
void HELPER(sme_addva_##S)(void *za, void *zn, void *pn, void *pm,          \
                           uint32_t desc)                                   \
{                                                                           \
    do_adda_##S(za, zn, pn, pm, desc, true);                                \
}

DO_ADDA(s, uint32_t, H1_4, 0x1111)
DO_ADDA(d, uint64_t, H1_8, 0x0101)

#undef DO_ADDA

static inline bool sme_full_columns(const uint64_t *pm, int size, unsigned mask)
{
    for (int i = 0; i < size; i += 64) {
        uint64_t bits = sme_pred_mask(size - i, mask);

        if ((pm[i / 64] & bits) != bits) {
            return false;
        }
    }
    return true;
}

/* Reuse the column list across rows. Offsets fit in a byte up to SVL 2048. */
static inline int sme_columns(uint8_t *cols, const uint64_t *pm,
                              int size, unsigned mask)
{
    int n = 0, i;

    if (sme_full_columns(pm, size, mask)) {
        return -1;
    }
    for (i = 0; i < size; i += 64) {
        uint64_t p = pm[i / 64] & sme_pred_mask(size - i, mask);

        while (p) {
            cols[n++] = i + ctz64(p);
            p &= p - 1;
        }
    }
    return n;
}

static inline bool sme_fma_ok(const float_status *s)
{
#if defined(SME_NEON) && !defined(__FAST_MATH__)
    uint64_t fpcr;

    if (!sme_native_fp || softfloat_hardfloat_disabled ||
        !(s->float_exception_flags & float_flag_inexact) ||
        s->float_rounding_mode != float_round_nearest_even) {
        return false;
    }
    asm volatile("mrs %0, fpcr" : "=r"(fpcr) :: "memory");
    return fpcr == 0;
#else
    return false;
#endif
}

#ifdef SME_NEON
/*
 * Admit zero and magnitudes in [2^-32, 2^32) or [2^-256, 2^256).
 * Even after cancellation a non-zero fused result is a multiple of
 * 2^-110 (binary32) or 2^-616 (binary64).  Overflow and underflow are
 * impossible, and the only possible flag, inexact, is already sticky.
 */
static inline uint32x4_t sme_f32_ok(uint32x4_t x)
{
    uint32x4_t mag = vbicq_u32(x, vdupq_n_u32(1u << 31));

    return vorrq_u32(vceqzq_u32(mag),
                     vcltq_u32(vsubq_u32(mag, vdupq_n_u32(95u << 23)),
                               vdupq_n_u32(64u << 23)));
}

static inline uint64x2_t sme_f64_ok(uint64x2_t x)
{
    uint64x2_t mag = vbicq_u64(x, vdupq_n_u64(1ull << 63));

    return vorrq_u64(vceqzq_u64(mag),
                     vcltq_u64(vsubq_u64(mag, vdupq_n_u64(767ull << 52)),
                               vdupq_n_u64(512ull << 52)));
}
#endif

/* Stop before the first unsafe group in this block of columns. */
static inline int sme_fma_row(void *a, const void *m, uint64_t n, int negf,
                              int size, int esize)
{
    int i = 0;

#ifdef SME_NEON
    if (negf) {
        n ^= 1ull << (8 * esize - 1);
    }
    if (esize == 4) {
        uint32x4_t x = vdupq_n_u32(n);
        uint32x4_t ok = sme_f32_ok(x);

        for (; i < size; i += 16) {
            uint32x4_t y = vld1q_u32(m + i), z = vld1q_u32(a + i);
            uint32x4_t valid = vandq_u32(sme_f32_ok(y), sme_f32_ok(z));

            if (!vminvq_u32(vandq_u32(valid, ok))) {
                break;
            }
            vst1q_f32(a + i, vfmaq_f32((float32x4_t)z, (float32x4_t)x,
                                       (float32x4_t)y));
        }
    } else {
        uint64x2_t x = vdupq_n_u64(n);
        uint64x2_t ok = sme_f64_ok(x);

        for (; i < size; i += 16) {
            uint64x2_t y = vld1q_u64(m + i), z = vld1q_u64(a + i);
            uint64x2_t valid = vandq_u64(sme_f64_ok(y), sme_f64_ok(z));

            if (!vminvq_u32(vreinterpretq_u32_u64(vandq_u64(valid, ok)))) {
                break;
            }
            vst1q_f64(a + i, vfmaq_f64((float64x2_t)z, (float64x2_t)x,
                                       (float64x2_t)y));
        }
    }
#endif
    return i / esize;
}

/*
 * Use the same SoftFloat operation and operand order for every active
 * element.  In particular, FPCR.AH changes how FMOPS negates the product.
 */
#define DO_FMOPA(NAME, TYPE, H, MASK, MULADD, SIZE, FAST)                   \
static void NAME(void *vza, void *vzn, void *vzm, uint64_t *pn,             \
                 uint64_t *pm, float_status *fpst, uint32_t desc,           \
                 TYPE negx, int negf)                                       \
{                                                                           \
    int size = SIZE(desc);                                                  \
    const TYPE *zm = vzm;                                                   \
    bool full = sme_full_columns(pm, size, MASK);                           \
    bool fast = full && FAST && sme_fma_ok(fpst);                           \
    for (int i = 0; i < size; i += 64) {                                    \
        uint64_t rows = pn[i / 64] & sme_pred_mask(size - i, MASK);         \
        while (rows) {                                                      \
            int row = i + ctz64(rows);                                      \
            TYPE *a = vza + tile_vslice_offset(row);                        \
            TYPE n = *(TYPE *)(vzn + H(row)) ^ negx;                        \
            if (full) {                                                     \
                int j = fast ? sme_fma_row(a, zm, n, negf, size,            \
                                           sizeof(TYPE)) : 0;               \
                for (; j < size / sizeof(TYPE); ++j) {                      \
                    int c = H(j * sizeof(TYPE)) / sizeof(TYPE);             \
                    a[c] = MULADD(n, zm[c], a[c], negf, fpst);              \
                }                                                           \
            } else {                                                        \
                for (int j = 0; j < size; j += 64) {                        \
                    uint64_t mask = sme_pred_mask(size - j, MASK);          \
                    uint64_t cols = pm[j / 64] & mask;                      \
                    while (cols) {                                          \
                        int c = H(j + ctz64(cols)) / sizeof(TYPE);          \
                        a[c] = MULADD(n, zm[c], a[c], negf, fpst);          \
                        cols &= cols - 1;                                   \
                    }                                                       \
                }                                                           \
            }                                                               \
            rows &= rows - 1;                                               \
        }                                                                   \
    }                                                                       \
}

DO_FMOPA(do_fmopa_h, uint16_t, H1_2, 0x5555, float16_muladd, simd_maxsz, false)
DO_FMOPA(do_bfmopa, uint16_t, H1_2, 0x5555, bfloat16_muladd, simd_maxsz, false)
DO_FMOPA(do_fmopa_s, uint32_t, H1_4, 0x1111, float32_muladd, simd_maxsz, true)
DO_FMOPA(do_fmopa_d, uint64_t, H1_8, 0x0101, float64_muladd, simd_oprsz, true)

#undef DO_FMOPA

void HELPER(sme_fmopa_h)(void *vza, void *vzn, void *vzm, void *vpn,
                         void *vpm, float_status *fpst, uint32_t desc)
{
    do_fmopa_h(vza, vzn, vzm, vpn, vpm, fpst, desc, 0, 0);
}

void HELPER(sme_fmops_h)(void *vza, void *vzn, void *vzm, void *vpn,
                         void *vpm, float_status *fpst, uint32_t desc)
{
    do_fmopa_h(vza, vzn, vzm, vpn, vpm, fpst, desc, 1u << 15, 0);
}

void HELPER(sme_ah_fmops_h)(void *vza, void *vzn, void *vzm, void *vpn,
                            void *vpm, float_status *fpst, uint32_t desc)
{
    do_fmopa_h(vza, vzn, vzm, vpn, vpm, fpst, desc, 0,
               float_muladd_negate_product);
}

void HELPER(sme_fmopa_s)(void *vza, void *vzn, void *vzm, void *vpn,
                         void *vpm, float_status *fpst, uint32_t desc)
{
    do_fmopa_s(vza, vzn, vzm, vpn, vpm, fpst, desc, 0, 0);
}

void HELPER(sme_fmops_s)(void *vza, void *vzn, void *vzm, void *vpn,
                         void *vpm, float_status *fpst, uint32_t desc)
{
    do_fmopa_s(vza, vzn, vzm, vpn, vpm, fpst, desc, 1u << 31, 0);
}

void HELPER(sme_ah_fmops_s)(void *vza, void *vzn, void *vzm, void *vpn,
                            void *vpm, float_status *fpst, uint32_t desc)
{
    do_fmopa_s(vza, vzn, vzm, vpn, vpm, fpst, desc, 0,
               float_muladd_negate_product);
}

void HELPER(sme_fmopa_d)(void *vza, void *vzn, void *vzm, void *vpn,
                         void *vpm, float_status *fpst, uint32_t desc)
{
    do_fmopa_d(vza, vzn, vzm, vpn, vpm, fpst, desc, 0, 0);
}

void HELPER(sme_fmops_d)(void *vza, void *vzn, void *vzm, void *vpn,
                         void *vpm, float_status *fpst, uint32_t desc)
{
    do_fmopa_d(vza, vzn, vzm, vpn, vpm, fpst, desc, 1ull << 63, 0);
}

void HELPER(sme_ah_fmops_d)(void *vza, void *vzn, void *vzm, void *vpn,
                            void *vpm, float_status *fpst, uint32_t desc)
{
    do_fmopa_d(vza, vzn, vzm, vpn, vpm, fpst, desc, 0,
               float_muladd_negate_product);
}

void HELPER(sme_bfmopa)(void *vza, void *vzn, void *vzm, void *vpn,
                        void *vpm, float_status *fpst, uint32_t desc)
{
    do_bfmopa(vza, vzn, vzm, vpn, vpm, fpst, desc, 0, 0);
}

void HELPER(sme_bfmops)(void *vza, void *vzn, void *vzm, void *vpn,
                        void *vpm, float_status *fpst, uint32_t desc)
{
    do_bfmopa(vza, vzn, vzm, vpn, vpm, fpst, desc, 1u << 15, 0);
}

void HELPER(sme_ah_bfmops)(void *vza, void *vzn, void *vzm, void *vpn,
                           void *vpm, float_status *fpst, uint32_t desc)
{
    do_bfmopa(vza, vzn, vzm, vpn, vpm, fpst, desc, 0,
              float_muladd_negate_product);
}

/*
 * Alter PAIR as needed for controlling predicates being false,
 * and for NEG on an enabled row element.
 */
static inline uint32_t f16mop_adj_pair(uint32_t pair, uint32_t pg, uint32_t neg)
{
    /*
     * The pseudocode uses a conditional negate after the conditional zero.
     * It is simpler here to unconditionally negate before conditional zero.
     */
    pair ^= neg;
    if (!(pg & 1)) {
        pair &= 0xffff0000u;
    }
    if (!(pg & 4)) {
        pair &= 0x0000ffffu;
    }
    return pair;
}

static inline uint32_t f16mop_ah_neg_adj_pair(uint32_t pair, uint32_t pg)
{
    uint32_t l = pg & 1 ? float16_ah_chs(pair) : 0;
    uint32_t h = pg & 4 ? float16_ah_chs(pair >> 16) : 0;
    return l | (h << 16);
}

static inline uint32_t bf16mop_ah_neg_adj_pair(uint32_t pair, uint32_t pg)
{
    uint32_t l = pg & 1 ? bfloat16_ah_chs(pair) : 0;
    uint32_t h = pg & 4 ? bfloat16_ah_chs(pair >> 16) : 0;
    return l | (h << 16);
}

static float32 f16_dotadd(float32 sum, uint32_t e1, uint32_t e2,
                          float_status *s_f16, float_status *s_std,
                          float_status *s_odd)
{
    /*
     * We need three different float_status for different parts of this
     * operation:
     *  - the input conversion of the float16 values must use the
     *    f16-specific float_status, so that the FPCR.FZ16 control is applied
     *  - operations on float32 including the final accumulation must use
     *    the normal float_status, so that FPCR.FZ is applied
     *  - we have pre-set-up copy of s_std which is set to round-to-odd,
     *    for the multiply (see below)
     */
    float16 h1r = e1 & 0xffff;
    float16 h1c = e1 >> 16;
    float16 h2r = e2 & 0xffff;
    float16 h2c = e2 >> 16;
    float32 t32;

    /* C.f. FPProcessNaNs4 */
    if (float16_is_any_nan(h1r) || float16_is_any_nan(h1c) ||
        float16_is_any_nan(h2r) || float16_is_any_nan(h2c)) {
        float16 t16;

        if (float16_is_signaling_nan(h1r, s_f16)) {
            t16 = h1r;
        } else if (float16_is_signaling_nan(h1c, s_f16)) {
            t16 = h1c;
        } else if (float16_is_signaling_nan(h2r, s_f16)) {
            t16 = h2r;
        } else if (float16_is_signaling_nan(h2c, s_f16)) {
            t16 = h2c;
        } else if (float16_is_any_nan(h1r)) {
            t16 = h1r;
        } else if (float16_is_any_nan(h1c)) {
            t16 = h1c;
        } else if (float16_is_any_nan(h2r)) {
            t16 = h2r;
        } else {
            t16 = h2c;
        }
        t32 = float16_to_float32(t16, true, s_f16);
    } else {
        float64 e1r = float16_to_float64(h1r, true, s_f16);
        float64 e1c = float16_to_float64(h1c, true, s_f16);
        float64 e2r = float16_to_float64(h2r, true, s_f16);
        float64 e2c = float16_to_float64(h2c, true, s_f16);
        float64 t64;

        /*
         * The ARM pseudocode function FPDot performs both multiplies
         * and the add with a single rounding operation.  Emulate this
         * by performing the first multiply in round-to-odd, then doing
         * the second multiply as fused multiply-add, and rounding to
         * float32 all in one step.
         */
        t64 = float64_mul(e1r, e2r, s_odd);
        t64 = float64r32_muladd(e1c, e2c, t64, 0, s_std);

        /* This conversion is exact, because we've already rounded. */
        t32 = float64_to_float32(t64, s_std);
    }

    /* The final accumulation step is not fused. */
    return float32_add(sum, t32, s_std);
}

/*
 * A widening FP dot product is active if the predicates intersect in
 * either half.  Zero the two inputs independently: the other half can
 * still contribute a NaN, an exception, or the sign of a zero.
 */
static inline QEMU_ALWAYS_INLINE
void do_fmopa_pair(void *vza, uint32_t *zn, uint32_t *zm, uint8_t *pn,
                   uint8_t *pm, CPUARMState *env, uint32_t desc,
                   uint32_t negx, bool ah_neg, bool bf)
{
    struct {
        uint32_t m;
        uint8_t col, bits;
    } cols[sizeof(ARMVectorReg) / 4] QEMU_UNINITIALIZED;
    int count = simd_maxsz(desc) / 4, nc = 0;
    float_status std, odd;
    bool ebf = false;

    for (int i = 0; i < count; ++i) {
        int bits = (pm[H1(i / 2)] >> (4 * (i & 1))) & 5;

        if (bits) {
            cols[nc].m = f16mop_adj_pair(zm[H4(i)], bits, 0);
            cols[nc].col = H4(i);
            cols[nc++].bits = bits;
        }
    }
    if (!nc) {
        return;
    }
    if (bf) {
        ebf = is_ebf(env, &std, &odd);
    } else {
        odd = env->vfp.fp_status[FPST_ZA];
        set_float_rounding_mode(float_round_to_odd, &odd);
    }
    for (int row = 0; row < count; ++row) {
        int bits = (pn[H1(row / 2)] >> (4 * (row & 1))) & 5;
        uint32_t *a = vza + tile_vslice_offset(4 * row);
        uint32_t n;

        if (!bits) {
            continue;
        }
        n = zn[H4(row)];
        if (ah_neg) {
            n = bf ? bf16mop_ah_neg_adj_pair(n, bits)
                   : f16mop_ah_neg_adj_pair(n, bits);
        } else {
            n = f16mop_adj_pair(n, bits, negx);
        }
        for (int j = 0; j < nc; ++j) {
            uint32_t *d = &a[cols[j].col];
            uint32_t m = cols[j].m;

            if (!(bits & cols[j].bits)) {
                continue;
            }
            if (!bf) {
                *d = f16_dotadd(*d, n, m, &env->vfp.fp_status[FPST_ZA_F16],
                                &env->vfp.fp_status[FPST_ZA], &odd);
            } else if (ebf) {
                *d = bfdotadd_ebf(*d, n, m, &std, &odd);
            } else {
                *d = bfdotadd(*d, n, m, &std);
            }
        }
    }
}

void HELPER(sme_fmopa_w_h)(void *vza, void *vzn, void *vzm, void *vpn,
                           void *vpm, CPUARMState *env, uint32_t desc)
{
    do_fmopa_pair(vza, vzn, vzm, vpn, vpm, env, desc, 0, false, false);
}

void HELPER(sme_fmops_w_h)(void *vza, void *vzn, void *vzm, void *vpn,
                           void *vpm, CPUARMState *env, uint32_t desc)
{
    do_fmopa_pair(vza, vzn, vzm, vpn, vpm, env, desc,
                  0x80008000u, false, false);
}

void HELPER(sme_ah_fmops_w_h)(void *vza, void *vzn, void *vzm, void *vpn,
                              void *vpm, CPUARMState *env, uint32_t desc)
{
    do_fmopa_pair(vza, vzn, vzm, vpn, vpm, env, desc, 0, true, false);
}

void HELPER(sme2_fdot_h)(void *vd, void *vn, void *vm, void *va,
                         CPUARMState *env, uint32_t desc)
{
    intptr_t i, oprsz = simd_maxsz(desc);
    bool za = extract32(desc, SIMD_DATA_SHIFT, 1);
    float_status *fpst_std = &env->vfp.fp_status[za ? FPST_ZA : FPST_A64];
    float_status *fpst_f16 = &env->vfp.fp_status[za ? FPST_ZA_F16 : FPST_A64_F16];
    float_status fpst_odd = *fpst_std;
    float32 *d = vd, *a = va;
    uint32_t *n = vn, *m = vm;

    set_float_rounding_mode(float_round_to_odd, &fpst_odd);

    for (i = 0; i < oprsz / sizeof(float32); ++i) {
        d[H4(i)] = f16_dotadd(a[H4(i)], n[H4(i)], m[H4(i)],
                              fpst_f16, fpst_std, &fpst_odd);
    }
}

void HELPER(sme2_fdot_idx_h)(void *vd, void *vn, void *vm, void *va,
                             CPUARMState *env, uint32_t desc)
{
    intptr_t i, j, oprsz = simd_maxsz(desc);
    intptr_t elements = oprsz / sizeof(float32);
    intptr_t eltspersegment = MIN(4, elements);
    int idx = extract32(desc, SIMD_DATA_SHIFT, 2);
    bool za = extract32(desc, SIMD_DATA_SHIFT + 2, 1);
    float_status *fpst_std = &env->vfp.fp_status[za ? FPST_ZA : FPST_A64];
    float_status *fpst_f16 = &env->vfp.fp_status[za ? FPST_ZA_F16 : FPST_A64_F16];
    float_status fpst_odd = *fpst_std;
    float32 *d = vd, *a = va;
    uint32_t *n = vn, *m = (uint32_t *)vm + H4(idx);

    set_float_rounding_mode(float_round_to_odd, &fpst_odd);

    for (i = 0; i < elements; i += eltspersegment) {
        uint32_t mm = m[i];
        for (j = 0; j < eltspersegment; ++j) {
            d[H4(i + j)] = f16_dotadd(a[H4(i + j)], n[H4(i + j)], mm,
                                      fpst_f16, fpst_std, &fpst_odd);
        }
    }
}

void HELPER(sme2_fvdot_idx_h)(void *vd, void *vn, void *vm, void *va,
                              CPUARMState *env, uint32_t desc)
{
    intptr_t i, j, oprsz = simd_maxsz(desc);
    intptr_t elements = oprsz / sizeof(float32);
    intptr_t eltspersegment = MIN(4, elements);
    int idx = extract32(desc, SIMD_DATA_SHIFT, 2);
    int sel = extract32(desc, SIMD_DATA_SHIFT + 2, 1);
    float_status fpst_odd, *fpst_std, *fpst_f16;
    float32 *d = vd, *a = va;
    uint16_t *n0 = vn;
    uint16_t *n1 = vn + sizeof(ARMVectorReg);
    uint32_t *m = (uint32_t *)vm + H4(idx);

    fpst_std = &env->vfp.fp_status[FPST_ZA];
    fpst_f16 = &env->vfp.fp_status[FPST_ZA_F16];
    fpst_odd = *fpst_std;
    set_float_rounding_mode(float_round_to_odd, &fpst_odd);

    for (i = 0; i < elements; i += eltspersegment) {
        uint32_t mm = m[i];
        for (j = 0; j < eltspersegment; ++j) {
            uint32_t nn = (n0[H2(2 * (i + j) + sel)])
                        | (n1[H2(2 * (i + j) + sel)] << 16);
            d[i + H4(j)] = f16_dotadd(a[i + H4(j)], nn, mm,
                                      fpst_f16, fpst_std, &fpst_odd);
        }
    }
}

void HELPER(sme_bfmopa_w)(void *vza, void *vzn, void *vzm, void *vpn,
                          void *vpm, CPUARMState *env, uint32_t desc)
{
    do_fmopa_pair(vza, vzn, vzm, vpn, vpm, env, desc, 0, false, true);
}

void HELPER(sme_bfmops_w)(void *vza, void *vzn, void *vzm, void *vpn,
                          void *vpm, CPUARMState *env, uint32_t desc)
{
    do_fmopa_pair(vza, vzn, vzm, vpn, vpm, env, desc, 0x80008000u, false, true);
}

void HELPER(sme_ah_bfmops_w)(void *vza, void *vzn, void *vzm, void *vpn,
                             void *vpm, CPUARMState *env, uint32_t desc)
{
    do_fmopa_pair(vza, vzn, vzm, vpn, vpm, env, desc, 0, true, true);
}

#ifdef SME_NEON
/* N and M have already been zeroed in inactive lanes. */
static void __attribute__((target("+dotprod")))
sme_dot_row(uint32_t *a, uint32_t n, const uint32_t *m, int count,
            bool ns, bool ms, bool neg)
{
    uint8x16_t bias = vdupq_n_u8(0x80);
    uint8x16_t x = vreinterpretq_u8_u32(vdupq_n_u32(n));

    /*
     * For mixed signedness, convert N to the signedness of M by flipping
     * its sign bits.  Subtract the dot product of the resulting bias
     * (+128 for unsigned, -128 for signed) with M.
     */
    if (ns != ms) {
        x = veorq_u8(x, bias);
    }
    for (int i = 0; i < count; i += 4) {
        uint8x16_t y = vreinterpretq_u8_u32(vld1q_u32(m + i));
        uint32x4_t acc = vld1q_u32(a + i);
        uint32x4_t sum = neg ? vdupq_n_u32(0) : acc;

        if (ms) {
            sum = (uint32x4_t)vdotq_s32((int32x4_t)sum, (int8x16_t)x,
                                        (int8x16_t)y);
            if (!ns) {
                int32x4_t adj = vdotq_s32(vdupq_n_s32(0), (int8x16_t)bias,
                                          (int8x16_t)y);
                sum = vsubq_u32(sum, (uint32x4_t)adj);
            }
        } else {
            sum = vdotq_u32(sum, x, y);
            if (ns) {
                uint32x4_t adj = vdotq_u32(vdupq_n_u32(0), bias, y);
                sum = vsubq_u32(sum, adj);
            }
        }
        vst1q_u32(a + i, neg ? vsubq_u32(acc, sum) : sum);
    }
}
#endif

/*
 * Integer dot products distribute over the two independent predicates:
 * inactive factors become zero before multiplication.  Mask M once for
 * all rows. Use a compact list of active columns for 32-bit results.
 */
static inline uint32_t imop_mask_s(const uint8_t *pg, int i, bool half)
{
    uint8_t bits = (pg[H1(i / 2)] >> ((i & 1) * 4)) & 15;

    return half ? expand_pred_h(bits) : expand_pred_b(bits);
}

typedef uint32_t IMOPFn32(uint32_t, uint32_t);
static inline QEMU_ALWAYS_INLINE
void do_imopa_s(uint32_t *za, uint32_t *zn, uint32_t *zm, uint8_t *pn,
                uint8_t *pm, uint32_t desc, IMOPFn32 *dot,
                bool half, bool ns, bool ms)
{
    uint32_t m[sizeof(ARMVectorReg) / 4] QEMU_UNINITIALIZED;
    uint8_t cols[sizeof(ARMVectorReg) / 4] QEMU_UNINITIALIZED;
    int count = simd_oprsz(desc) / 4, nc = 0;
    bool neg = simd_data(desc);

    for (int i = 0; i < count; ++i) {
        uint32_t mask = imop_mask_s(pm, i, half);

        if (mask) {
            cols[nc] = H4(i);
            m[nc++] = zm[H4(i)] & mask;
        }
    }
    if (!nc) {
        return;
    }
    for (int row = 0; row < count; ++row) {
        uint32_t n = zn[H4(row)] & imop_mask_s(pn, row, half);
        uint32_t *a = za + tile_vslice_index(row);

        if (!n) {
            continue;
        }
#ifdef SME_NEON
        if (!half && sme_dotprod && nc == count) {
            sme_dot_row(a, n, m, count, ns, ms, neg);
            continue;
        }
#endif
        for (int i = 0; i < nc; ++i) {
            uint32_t sum = dot(n, m[i]);
            int col = cols[i];

            a[col] = neg ? a[col] - sum : a[col] + sum;
        }
    }
}

/*
 * Each halfword product fits in 32 bits. Only the unsigned x unsigned
 * case needs an unsigned widening reduction.
 */
static inline uint64_t sme_dot_d(uint64_t n, uint64_t m, bool ns, bool ms)
{
#ifdef SME_NEON
    uint16x4_t x = vreinterpret_u16_u64(vcreate_u64(n));
    uint16x4_t y = vreinterpret_u16_u64(vcreate_u64(m));
    int32x4_t nx, my;

    if (!ns && !ms) {
        return vaddlvq_u32(vmull_u16(x, y));
    }
    nx = ns ? vmovl_s16((int16x4_t)x) : (int32x4_t)vmovl_u16(x);
    my = ms ? vmovl_s16((int16x4_t)y) : (int32x4_t)vmovl_u16(y);
    return vaddlvq_s32(vmulq_s32(nx, my));
#else
    uint64_t sum = 0;

#pragma GCC unroll 4
    for (int i = 0; i < 64; i += 16) {
        int64_t x = ns ? (int16_t)(n >> i) : (uint16_t)(n >> i);
        int64_t y = ms ? (int16_t)(m >> i) : (uint16_t)(m >> i);

        sum += x * y;
    }
    return sum;
#endif
}

static inline QEMU_ALWAYS_INLINE
void do_imopa_d(uint64_t *za, uint64_t *zn, uint64_t *zm, uint8_t *pn,
                uint8_t *pm, uint32_t desc, bool ns, bool ms)
{
    uint64_t m[sizeof(ARMVectorReg) / 8] QEMU_UNINITIALIZED;
    int count = simd_oprsz(desc) / 8;
    bool neg = simd_data(desc);

    for (int i = 0; i < count; ++i) {
        m[i] = zm[i] & expand_pred_h(pm[H1(i)]);
    }
    for (int row = 0; row < count; ++row) {
        uint64_t n = zn[row] & expand_pred_h(pn[H1(row)]);
        uint64_t *a = za + tile_vslice_index(row);

        if (!n) {
            continue;
        }
        for (int i = 0; i < count; ++i) {
            uint64_t sum = sme_dot_d(n, m[i], ns, ms);

            a[i] = neg ? a[i] - sum : a[i] + sum;
        }
    }
}

#define DEF_IMOP_32(P, NAME, NTYPE, MTYPE)                                 \
static uint32_t NAME##_s(uint32_t n, uint32_t m)                            \
{                                                                           \
    uint32_t sum = 0;                                                       \
    sum += (uint32_t)(NTYPE)n * (MTYPE)m;                                   \
    sum += (uint32_t)(NTYPE)(n >> 16) * (MTYPE)(m >> 16);                   \
    if (sizeof(NTYPE) == 1) {                                               \
        sum += (NTYPE)(n >> 8) * (MTYPE)(m >> 8);                           \
        sum += (NTYPE)(n >> 24) * (MTYPE)(m >> 24);                         \
    }                                                                       \
    return sum;                                                             \
}                                                                           \
void HELPER(P##_##NAME##_s)(void *za, void *zn, void *zm, void *pn,         \
                            void *pm, uint32_t desc)                        \
{                                                                           \
    do_imopa_s(za, zn, zm, pn, pm, desc, NAME##_s, sizeof(NTYPE) == 2,     \
               (NTYPE)-1 < 0, (MTYPE)-1 < 0);                              \
}

#define DEF_IMOP_64(NAME, NS, MS)                                           \
void HELPER(sme_##NAME##_d)(void *za, void *zn, void *zm, void *pn,         \
                             void *pm, uint32_t desc)                       \
{                                                                           \
    do_imopa_d(za, zn, zm, pn, pm, desc, NS, MS);                           \
}

DEF_IMOP_32(sme, smopa, int8_t, int8_t)
DEF_IMOP_32(sme, umopa, uint8_t, uint8_t)
DEF_IMOP_32(sme, sumopa, int8_t, uint8_t)
DEF_IMOP_32(sme, usmopa, uint8_t, int8_t)
DEF_IMOP_32(sme2, smopa2, int16_t, int16_t)
DEF_IMOP_32(sme2, umopa2, uint16_t, uint16_t)

DEF_IMOP_64(smopa, true, true)
DEF_IMOP_64(umopa, false, false)
DEF_IMOP_64(sumopa, true, false)
DEF_IMOP_64(usmopa, false, true)

#undef DEF_IMOP_32
#undef DEF_IMOP_64

void HELPER(sme2_bmopa_s)(void *vza, void *vzn, void *vzm, void *vpn,
                          void *vpm, uint32_t desc)
{
    uint8_t cols[sizeof(ARMVectorReg) / 4] QEMU_UNINITIALIZED;
    int size = simd_oprsz(desc);
    int nc = sme_columns(cols, vpm, size, 0x1111);
    bool neg = simd_data(desc);
    uint32_t *zn = vzn, *zm = vzm;
    uint64_t *pn = vpn;

    if (!nc) {
        return;
    }
    for (int i = 0; i < size; i += 64) {
        uint64_t p = pn[i / 64] & sme_pred_mask(size - i, 0x1111);

        while (p) {
            int row = i + ctz64(p);
            uint32_t *a = vza + tile_vslice_offset(row);
            uint32_t n = ~zn[H4(row / 4)];

#ifdef SME_NEON
            if (nc < 0) {
                uint8x16_t x = vreinterpretq_u8_u32(vdupq_n_u32(n));

                for (int j = 0; j < size / 4; j += 4) {
                    uint8x16_t y = vreinterpretq_u8_u32(vld1q_u32(zm + j));
                    uint8x16_t b = vcntq_u8(veorq_u8(x, y));
                    uint32x4_t sum = vpaddlq_u16(vpaddlq_u8(b));
                    uint32x4_t acc = vld1q_u32(a + j);

                    vst1q_u32(a + j, neg ? vsubq_u32(acc, sum)
                                         : vaddq_u32(acc, sum));
                }
                p &= p - 1;
                continue;
            }
#endif
            for (int j = 0; j < (nc < 0 ? size / 4 : nc); j++) {
                int c = nc < 0 ? j : H4(cols[j] / 4);
                uint32_t sum = ctpop32(n ^ zm[c]);

                a[c] = neg ? a[c] - sum : a[c] + sum;
            }
            p &= p - 1;
        }
    }
}

#define DO_VDOT_IDX(NAME, TYPED, TYPEN, TYPEM, HD, HN) \
void HELPER(NAME)(void *vd, void *vn, void *vm, uint32_t desc)            \
{                                                                         \
    intptr_t svl = simd_oprsz(desc);                                      \
    intptr_t elements = svl / sizeof(TYPED);                              \
    intptr_t eltperseg = 16 / sizeof(TYPED);                              \
    intptr_t nreg = sizeof(TYPED) / sizeof(TYPEN);                        \
    intptr_t vstride = (svl / nreg) * sizeof(ARMVectorReg);               \
    intptr_t zstride = sizeof(ARMVectorReg) / sizeof(TYPEN);              \
    intptr_t idx = extract32(desc, SIMD_DATA_SHIFT, 2);                   \
    TYPEN *n = vn;                                                        \
    TYPEM *m = vm;                                                        \
    for (intptr_t r = 0; r < nreg; r++) {                                 \
        TYPED *d = vd + r * vstride;                                      \
        for (intptr_t seg = 0; seg < elements; seg += eltperseg) {        \
            intptr_t s = seg + idx;                                       \
            for (intptr_t e = seg; e < seg + eltperseg; e++) {            \
                TYPED sum = d[HD(e)];                                     \
                for (intptr_t i = 0; i < nreg; i++) {                     \
                    TYPED nn = n[i * zstride + HN(nreg * e + r)];         \
                    TYPED mm = m[HN(nreg * s + i)];                       \
                    sum += nn * mm;                                       \
                }                                                         \
                d[HD(e)] = sum;                                           \
            }                                                             \
        }                                                                 \
    }                                                                     \
}

DO_VDOT_IDX(sme2_svdot_idx_4b, int32_t, int8_t, int8_t, H4, H1)
DO_VDOT_IDX(sme2_uvdot_idx_4b, uint32_t, uint8_t, uint8_t, H4, H1)
DO_VDOT_IDX(sme2_suvdot_idx_4b, int32_t, int8_t, uint8_t, H4, H1)
DO_VDOT_IDX(sme2_usvdot_idx_4b, int32_t, uint8_t, int8_t, H4, H1)

DO_VDOT_IDX(sme2_svdot_idx_4h, int64_t, int16_t, int16_t, H8, H2)
DO_VDOT_IDX(sme2_uvdot_idx_4h, uint64_t, uint16_t, uint16_t, H8, H2)

DO_VDOT_IDX(sme2_svdot_idx_2h, int32_t, int16_t, int16_t, H4, H2)
DO_VDOT_IDX(sme2_uvdot_idx_2h, uint32_t, uint16_t, uint16_t, H4, H2)

#undef DO_VDOT_IDX

#define DO_MLALL(NAME, TYPEW, TYPEN, TYPEM, HW, HN, OP) \
void HELPER(NAME)(void *vd, void *vn, void *vm, void *va, uint32_t desc) \
{                                                               \
    intptr_t elements = simd_oprsz(desc) / sizeof(TYPEW);       \
    intptr_t sel = extract32(desc, SIMD_DATA_SHIFT, 2);         \
    TYPEW *d = vd, *a = va; TYPEN *n = vn; TYPEM *m = vm;       \
    for (intptr_t i = 0; i < elements; ++i) {                   \
        TYPEW nn = n[HN(i * 4 + sel)];                          \
        TYPEM mm = m[HN(i * 4 + sel)];                          \
        d[HW(i)] = a[HW(i)] OP (nn * mm);                       \
    }                                                           \
}

DO_MLALL(sme2_smlall_s, int32_t, int8_t, int8_t, H4, H1, +)
DO_MLALL(sme2_smlall_d, int64_t, int16_t, int16_t, H8, H2, +)
DO_MLALL(sme2_smlsll_s, int32_t, int8_t, int8_t, H4, H1, -)
DO_MLALL(sme2_smlsll_d, int64_t, int16_t, int16_t, H8, H2, -)

DO_MLALL(sme2_umlall_s, uint32_t, uint8_t, uint8_t, H4, H1, +)
DO_MLALL(sme2_umlall_d, uint64_t, uint16_t, uint16_t, H8, H2, +)
DO_MLALL(sme2_umlsll_s, uint32_t, uint8_t, uint8_t, H4, H1, -)
DO_MLALL(sme2_umlsll_d, uint64_t, uint16_t, uint16_t, H8, H2, -)

DO_MLALL(sme2_usmlall_s, uint32_t, uint8_t, int8_t, H4, H1, +)

#undef DO_MLALL

#define DO_MLALL_IDX(NAME, TYPEW, TYPEN, TYPEM, HW, HN, OP) \
void HELPER(NAME)(void *vd, void *vn, void *vm, void *va, uint32_t desc) \
{                                                               \
    intptr_t elements = simd_oprsz(desc) / sizeof(TYPEW);       \
    intptr_t eltspersegment = 16 / sizeof(TYPEW);               \
    intptr_t sel = extract32(desc, SIMD_DATA_SHIFT, 2);         \
    intptr_t idx = extract32(desc, SIMD_DATA_SHIFT + 2, 4);     \
    TYPEW *d = vd, *a = va; TYPEN *n = vn; TYPEM *m = vm;       \
    for (intptr_t i = 0; i < elements; i += eltspersegment) {   \
        TYPEW mm = m[HN(i * 4 + idx)];                          \
        for (intptr_t j = 0; j < eltspersegment; ++j) {         \
            TYPEN nn = n[HN((i + j) * 4 + sel)];                \
            d[HW(i + j)] = a[HW(i + j)] OP (nn * mm);           \
        }                                                       \
    }                                                           \
}

DO_MLALL_IDX(sme2_smlall_idx_s, int32_t, int8_t, int8_t, H4, H1, +)
DO_MLALL_IDX(sme2_smlall_idx_d, int64_t, int16_t, int16_t, H8, H2, +)
DO_MLALL_IDX(sme2_smlsll_idx_s, int32_t, int8_t, int8_t, H4, H1, -)
DO_MLALL_IDX(sme2_smlsll_idx_d, int64_t, int16_t, int16_t, H8, H2, -)

DO_MLALL_IDX(sme2_umlall_idx_s, uint32_t, uint8_t, uint8_t, H4, H1, +)
DO_MLALL_IDX(sme2_umlall_idx_d, uint64_t, uint16_t, uint16_t, H8, H2, +)
DO_MLALL_IDX(sme2_umlsll_idx_s, uint32_t, uint8_t, uint8_t, H4, H1, -)
DO_MLALL_IDX(sme2_umlsll_idx_d, uint64_t, uint16_t, uint16_t, H8, H2, -)

DO_MLALL_IDX(sme2_usmlall_idx_s, uint32_t, uint8_t, int8_t, H4, H1, +)
DO_MLALL_IDX(sme2_sumlall_idx_s, uint32_t, int8_t, uint8_t, H4, H1, +)

#undef DO_MLALL_IDX

/* Convert and compress */
void HELPER(sme2_bfcvt)(void *vd, void *vs, float_status *fpst, uint32_t desc)
{
    ARMVectorReg scratch;
    size_t oprsz = simd_oprsz(desc);
    size_t i, n = oprsz / 4;
    float32 *s0 = vs;
    float32 *s1 = vs + sizeof(ARMVectorReg);
    bfloat16 *d = vd;

    if (vd == s1) {
        s1 = memcpy(&scratch, s1, oprsz);
    }

    for (i = 0; i < n; ++i) {
        d[H2(i)] = float32_to_bfloat16(s0[H4(i)], fpst);
    }
    for (i = 0; i < n; ++i) {
        d[H2(i) + n] = float32_to_bfloat16(s1[H4(i)], fpst);
    }
}

void HELPER(sme2_fcvt_n)(void *vd, void *vs, float_status *fpst, uint32_t desc)
{
    ARMVectorReg scratch;
    size_t oprsz = simd_oprsz(desc);
    size_t i, n = oprsz / 4;
    float32 *s0 = vs;
    float32 *s1 = vs + sizeof(ARMVectorReg);
    float16 *d = vd;

    if (vd == s1) {
        s1 = memcpy(&scratch, s1, oprsz);
    }

    for (i = 0; i < n; ++i) {
        d[H2(i)] = sve_f32_to_f16(s0[H4(i)], fpst);
    }
    for (i = 0; i < n; ++i) {
        d[H2(i) + n] = sve_f32_to_f16(s1[H4(i)], fpst);
    }
}

#define SQCVT2(NAME, TW, TN, HW, HN, SAT)                       \
void HELPER(NAME)(void *vd, void *vs, uint32_t desc)            \
{                                                               \
    ARMVectorReg scratch;                                       \
    size_t oprsz = simd_oprsz(desc), n = oprsz / sizeof(TW);    \
    TW *s0 = vs, *s1 = vs + sizeof(ARMVectorReg);               \
    TN *d = vd;                                                 \
    if (vectors_overlap(vd, 1, vs, 2)) {                        \
        d = (TN *)&scratch;                                     \
    }                                                           \
    for (size_t i = 0; i < n; ++i) {                            \
        d[HN(i)] = SAT(s0[HW(i)]);                              \
        d[HN(i + n)] = SAT(s1[HW(i)]);                          \
    }                                                           \
    if (d != vd) {                                              \
        memcpy(vd, d, oprsz);                                   \
    }                                                           \
}

SQCVT2(sme2_sqcvt_sh, int32_t, int16_t, H4, H2, do_ssat_h)
SQCVT2(sme2_uqcvt_sh, uint32_t, uint16_t, H4, H2, do_usat_h)
SQCVT2(sme2_sqcvtu_sh, int32_t, uint16_t, H4, H2, do_usat_h)

#undef SQCVT2

#define SQCVT4(NAME, TW, TN, HW, HN, SAT)                       \
void HELPER(NAME)(void *vd, void *vs, uint32_t desc)            \
{                                                               \
    ARMVectorReg scratch;                                       \
    size_t oprsz = simd_oprsz(desc), n = oprsz / sizeof(TW);    \
    TW *s0 = vs, *s1 = vs + sizeof(ARMVectorReg);               \
    TW *s2 = vs + 2 * sizeof(ARMVectorReg);                     \
    TW *s3 = vs + 3 * sizeof(ARMVectorReg);                     \
    TN *d = vd;                                                 \
    if (vectors_overlap(vd, 1, vs, 4)) {                        \
        d = (TN *)&scratch;                                     \
    }                                                           \
    for (size_t i = 0; i < n; ++i) {                            \
        d[HN(i)] = SAT(s0[HW(i)]);                              \
        d[HN(i + n)] = SAT(s1[HW(i)]);                          \
        d[HN(i + 2 * n)] = SAT(s2[HW(i)]);                      \
        d[HN(i + 3 * n)] = SAT(s3[HW(i)]);                      \
    }                                                           \
    if (d != vd) {                                              \
        memcpy(vd, d, oprsz);                                   \
    }                                                           \
}

SQCVT4(sme2_sqcvt_sb, int32_t, int8_t, H4, H2, do_ssat_b)
SQCVT4(sme2_uqcvt_sb, uint32_t, uint8_t, H4, H2, do_usat_b)
SQCVT4(sme2_sqcvtu_sb, int32_t, uint8_t, H4, H2, do_usat_b)

SQCVT4(sme2_sqcvt_dh, int64_t, int16_t, H8, H2, do_ssat_h)
SQCVT4(sme2_uqcvt_dh, uint64_t, uint16_t, H8, H2, do_usat_h)
SQCVT4(sme2_sqcvtu_dh, int64_t, uint16_t, H8, H2, do_usat_h)

#undef SQCVT4

#define SQRSHR2(NAME, TW, TN, HW, HN, RSHR, SAT)                \
void HELPER(NAME)(void *vd, void *vs, uint32_t desc)            \
{                                                               \
    ARMVectorReg scratch;                                       \
    size_t oprsz = simd_oprsz(desc), n = oprsz / sizeof(TW);    \
    int shift = simd_data(desc);                                \
    TW *s0 = vs, *s1 = vs + sizeof(ARMVectorReg);               \
    TN *d = vd;                                                 \
    if (vectors_overlap(vd, 1, vs, 2)) {                        \
        d = (TN *)&scratch;                                     \
    }                                                           \
    for (size_t i = 0; i < n; ++i) {                            \
        d[HN(i)] = SAT(RSHR(s0[HW(i)], shift));                 \
        d[HN(i + n)] = SAT(RSHR(s1[HW(i)], shift));             \
    }                                                           \
    if (d != vd) {                                              \
        memcpy(vd, d, oprsz);                                   \
    }                                                           \
}

SQRSHR2(sme2_sqrshr_sh, int32_t, int16_t, H4, H2, do_srshr, do_ssat_h)
SQRSHR2(sme2_uqrshr_sh, uint32_t, uint16_t, H4, H2, do_urshr, do_usat_h)
SQRSHR2(sme2_sqrshru_sh, int32_t, uint16_t, H4, H2, do_srshr, do_usat_h)

#undef SQRSHR2

#define SQRSHR4(NAME, TW, TN, HW, HN, RSHR, SAT)                \
void HELPER(NAME)(void *vd, void *vs, uint32_t desc)            \
{                                                               \
    ARMVectorReg scratch;                                       \
    size_t oprsz = simd_oprsz(desc), n = oprsz / sizeof(TW);    \
    int shift = simd_data(desc);                                \
    TW *s0 = vs, *s1 = vs + sizeof(ARMVectorReg);               \
    TW *s2 = vs + 2 * sizeof(ARMVectorReg);                     \
    TW *s3 = vs + 3 * sizeof(ARMVectorReg);                     \
    TN *d = vd;                                                 \
    if (vectors_overlap(vd, 1, vs, 4)) {                        \
        d = (TN *)&scratch;                                     \
    }                                                           \
    for (size_t i = 0; i < n; ++i) {                            \
        d[HN(i)] = SAT(RSHR(s0[HW(i)], shift));                 \
        d[HN(i + n)] = SAT(RSHR(s1[HW(i)], shift));             \
        d[HN(i + 2 * n)] = SAT(RSHR(s2[HW(i)], shift));         \
        d[HN(i + 3 * n)] = SAT(RSHR(s3[HW(i)], shift));         \
    }                                                           \
    if (d != vd) {                                              \
        memcpy(vd, d, oprsz);                                   \
    }                                                           \
}

SQRSHR4(sme2_sqrshr_sb, int32_t, int8_t, H4, H2, do_srshr, do_ssat_b)
SQRSHR4(sme2_uqrshr_sb, uint32_t, uint8_t, H4, H2, do_urshr, do_usat_b)
SQRSHR4(sme2_sqrshru_sb, int32_t, uint8_t, H4, H2, do_srshr, do_usat_b)

SQRSHR4(sme2_sqrshr_dh, int64_t, int16_t, H8, H2, do_srshr, do_ssat_h)
SQRSHR4(sme2_uqrshr_dh, uint64_t, uint16_t, H8, H2, do_urshr, do_usat_h)
SQRSHR4(sme2_sqrshru_dh, int64_t, uint16_t, H8, H2, do_srshr, do_usat_h)

#undef SQRSHR4

/* Convert and interleave */
void HELPER(sme2_bfcvtn)(void *vd, void *vs, float_status *fpst, uint32_t desc)
{
    size_t i, n = simd_oprsz(desc) / 4;
    float32 *s0 = vs;
    float32 *s1 = vs + sizeof(ARMVectorReg);
    bfloat16 *d = vd;

    for (i = 0; i < n; ++i) {
        bfloat16 d0 = float32_to_bfloat16(s0[H4(i)], fpst);
        bfloat16 d1 = float32_to_bfloat16(s1[H4(i)], fpst);
        d[H2(i * 2 + 0)] = d0;
        d[H2(i * 2 + 1)] = d1;
    }
}

void HELPER(sme2_fcvtn)(void *vd, void *vs, float_status *fpst, uint32_t desc)
{
    size_t i, n = simd_oprsz(desc) / 4;
    float32 *s0 = vs;
    float32 *s1 = vs + sizeof(ARMVectorReg);
    bfloat16 *d = vd;

    for (i = 0; i < n; ++i) {
        bfloat16 d0 = sve_f32_to_f16(s0[H4(i)], fpst);
        bfloat16 d1 = sve_f32_to_f16(s1[H4(i)], fpst);
        d[H2(i * 2 + 0)] = d0;
        d[H2(i * 2 + 1)] = d1;
    }
}

#define SQCVTN2(NAME, TW, TN, HW, HN, SAT)                      \
void HELPER(NAME)(void *vd, void *vs, uint32_t desc)            \
{                                                               \
    ARMVectorReg scratch;                                       \
    size_t oprsz = simd_oprsz(desc), n = oprsz / sizeof(TW);    \
    TW *s0 = vs, *s1 = vs + sizeof(ARMVectorReg);               \
    TN *d = vd;                                                 \
    if (vectors_overlap(vd, 1, vs, 2)) {                        \
        d = (TN *)&scratch;                                     \
    }                                                           \
    for (size_t i = 0; i < n; ++i) {                            \
        d[HN(2 * i + 0)] = SAT(s0[HW(i)]);                      \
        d[HN(2 * i + 1)] = SAT(s1[HW(i)]);                      \
    }                                                           \
    if (d != vd) {                                              \
        memcpy(vd, d, oprsz);                                   \
    }                                                           \
}

SQCVTN2(sme2_sqcvtn_sh, int32_t, int16_t, H4, H2, do_ssat_h)
SQCVTN2(sme2_uqcvtn_sh, uint32_t, uint16_t, H4, H2, do_usat_h)
SQCVTN2(sme2_sqcvtun_sh, int32_t, uint16_t, H4, H2, do_usat_h)

#undef SQCVTN2

#define SQCVTN4(NAME, TW, TN, HW, HN, SAT)                      \
void HELPER(NAME)(void *vd, void *vs, uint32_t desc)            \
{                                                               \
    ARMVectorReg scratch;                                       \
    size_t oprsz = simd_oprsz(desc), n = oprsz / sizeof(TW);    \
    TW *s0 = vs, *s1 = vs + sizeof(ARMVectorReg);               \
    TW *s2 = vs + 2 * sizeof(ARMVectorReg);                     \
    TW *s3 = vs + 3 * sizeof(ARMVectorReg);                     \
    TN *d = vd;                                                 \
    if (vectors_overlap(vd, 1, vs, 4)) {                        \
        d = (TN *)&scratch;                                     \
    }                                                           \
    for (size_t i = 0; i < n; ++i) {                            \
        d[HN(4 * i + 0)] = SAT(s0[HW(i)]);                      \
        d[HN(4 * i + 1)] = SAT(s1[HW(i)]);                      \
        d[HN(4 * i + 2)] = SAT(s2[HW(i)]);                      \
        d[HN(4 * i + 3)] = SAT(s3[HW(i)]);                      \
    }                                                           \
    if (d != vd) {                                              \
        memcpy(vd, d, oprsz);                                   \
    }                                                           \
}

SQCVTN4(sme2_sqcvtn_sb, int32_t, int8_t, H4, H1, do_ssat_b)
SQCVTN4(sme2_uqcvtn_sb, uint32_t, uint8_t, H4, H1, do_usat_b)
SQCVTN4(sme2_sqcvtun_sb, int32_t, uint8_t, H4, H1, do_usat_b)

SQCVTN4(sme2_sqcvtn_dh, int64_t, int16_t, H8, H2, do_ssat_h)
SQCVTN4(sme2_uqcvtn_dh, uint64_t, uint16_t, H8, H2, do_usat_h)
SQCVTN4(sme2_sqcvtun_dh, int64_t, uint16_t, H8, H2, do_usat_h)

#undef SQCVTN4

#define SQRSHRN2(NAME, TW, TN, HW, HN, RSHR, SAT)               \
void HELPER(NAME)(void *vd, void *vs, uint32_t desc)            \
{                                                               \
    ARMVectorReg scratch;                                       \
    size_t oprsz = simd_oprsz(desc), n = oprsz / sizeof(TW);    \
    int shift = simd_data(desc);                                \
    TW *s0 = vs, *s1 = vs + sizeof(ARMVectorReg);               \
    TN *d = vd;                                                 \
    if (vectors_overlap(vd, 1, vs, 2)) {                        \
        d = (TN *)&scratch;                                     \
    }                                                           \
    for (size_t i = 0; i < n; ++i) {                            \
        d[HN(2 * i + 0)] = SAT(RSHR(s0[HW(i)], shift));         \
        d[HN(2 * i + 1)] = SAT(RSHR(s1[HW(i)], shift));         \
    }                                                           \
    if (d != vd) {                                              \
        memcpy(vd, d, oprsz);                                   \
    }                                                           \
}

SQRSHRN2(sme2_sqrshrn_sh, int32_t, int16_t, H4, H2, do_srshr, do_ssat_h)
SQRSHRN2(sme2_uqrshrn_sh, uint32_t, uint16_t, H4, H2, do_urshr, do_usat_h)
SQRSHRN2(sme2_sqrshrun_sh, int32_t, uint16_t, H4, H2, do_srshr, do_usat_h)

#undef SQRSHRN2

#define SQRSHRN4(NAME, TW, TN, HW, HN, RSHR, SAT)               \
void HELPER(NAME)(void *vd, void *vs, uint32_t desc)            \
{                                                               \
    ARMVectorReg scratch;                                       \
    size_t oprsz = simd_oprsz(desc), n = oprsz / sizeof(TW);    \
    int shift = simd_data(desc);                                \
    TW *s0 = vs, *s1 = vs + sizeof(ARMVectorReg);               \
    TW *s2 = vs + 2 * sizeof(ARMVectorReg);                     \
    TW *s3 = vs + 3 * sizeof(ARMVectorReg);                     \
    TN *d = vd;                                                 \
    if (vectors_overlap(vd, 1, vs, 4)) {                        \
        d = (TN *)&scratch;                                     \
    }                                                           \
    for (size_t i = 0; i < n; ++i) {                            \
        d[HN(4 * i + 0)] = SAT(RSHR(s0[HW(i)], shift));         \
        d[HN(4 * i + 1)] = SAT(RSHR(s1[HW(i)], shift));         \
        d[HN(4 * i + 2)] = SAT(RSHR(s2[HW(i)], shift));         \
        d[HN(4 * i + 3)] = SAT(RSHR(s3[HW(i)], shift));         \
    }                                                           \
    if (d != vd) {                                              \
        memcpy(vd, d, oprsz);                                   \
    }                                                           \
}

SQRSHRN4(sme2_sqrshrn_sb, int32_t, int8_t, H4, H1, do_srshr, do_ssat_b)
SQRSHRN4(sme2_uqrshrn_sb, uint32_t, uint8_t, H4, H1, do_urshr, do_usat_b)
SQRSHRN4(sme2_sqrshrun_sb, int32_t, uint8_t, H4, H1, do_srshr, do_usat_b)

SQRSHRN4(sme2_sqrshrn_dh, int64_t, int16_t, H8, H2, do_srshr, do_ssat_h)
SQRSHRN4(sme2_uqrshrn_dh, uint64_t, uint16_t, H8, H2, do_urshr, do_usat_h)
SQRSHRN4(sme2_sqrshrun_dh, int64_t, uint16_t, H8, H2, do_srshr, do_usat_h)

#undef SQRSHRN4

/* Expand and convert */
void HELPER(sme2_fcvt_w)(void *vd, void *vs, float_status *fpst, uint32_t desc)
{
    ARMVectorReg scratch;
    size_t oprsz = simd_oprsz(desc);
    size_t i, n = oprsz / 4;
    float16 *s = vs;
    float32 *d0 = vd;
    float32 *d1 = vd + sizeof(ARMVectorReg);

    if (vectors_overlap(vd, 1, vs, 2)) {
        s = memcpy(&scratch, s, oprsz);
    }

    for (i = 0; i < n; ++i) {
        d0[H4(i)] = sve_f16_to_f32(s[H2(i)], fpst);
    }
    for (i = 0; i < n; ++i) {
        d1[H4(i)] = sve_f16_to_f32(s[H2(n + i)], fpst);
    }
}

#define UNPK(NAME, SREG, TW, TN, HW, HN)                        \
void HELPER(NAME)(void *vd, void *vs, uint32_t desc)            \
{                                                               \
    ARMVectorReg scratch[SREG];                                 \
    size_t oprsz = simd_oprsz(desc);                            \
    size_t n = oprsz / sizeof(TW);                              \
    if (vectors_overlap(vd, 2 * SREG, vs, SREG)) {              \
        vs = memcpy(scratch, vs, sizeof(scratch));              \
    }                                                           \
    for (size_t r = 0; r < SREG; ++r) {                         \
        TN *s = vs + r * sizeof(ARMVectorReg);                  \
        for (size_t i = 0; i < 2; ++i) {                        \
            TW *d = vd + (2 * r + i) * sizeof(ARMVectorReg);    \
            for (size_t e = 0; e < n; ++e) {                    \
                d[HW(e)] = s[HN(i * n + e)];                    \
            }                                                   \
        }                                                       \
    }                                                           \
}

UNPK(sme2_sunpk2_bh, 1, int16_t, int8_t, H2, H1)
UNPK(sme2_sunpk2_hs, 1, int32_t, int16_t, H4, H2)
UNPK(sme2_sunpk2_sd, 1, int64_t, int32_t, H8, H4)

UNPK(sme2_sunpk4_bh, 2, int16_t, int8_t, H2, H1)
UNPK(sme2_sunpk4_hs, 2, int32_t, int16_t, H4, H2)
UNPK(sme2_sunpk4_sd, 2, int64_t, int32_t, H8, H4)

UNPK(sme2_uunpk2_bh, 1, uint16_t, uint8_t, H2, H1)
UNPK(sme2_uunpk2_hs, 1, uint32_t, uint16_t, H4, H2)
UNPK(sme2_uunpk2_sd, 1, uint64_t, uint32_t, H8, H4)

UNPK(sme2_uunpk4_bh, 2, uint16_t, uint8_t, H2, H1)
UNPK(sme2_uunpk4_hs, 2, uint32_t, uint16_t, H4, H2)
UNPK(sme2_uunpk4_sd, 2, uint64_t, uint32_t, H8, H4)

#undef UNPK

/* Deinterleave and convert. */
void HELPER(sme2_fcvtl)(void *vd, void *vs, float_status *fpst, uint32_t desc)
{
    size_t i, n = simd_oprsz(desc) / 4;
    float16 *s = vs;
    float32 *d0 = vd;
    float32 *d1 = vd + sizeof(ARMVectorReg);

    for (i = 0; i < n; ++i) {
        float32 v0 = sve_f16_to_f32(s[H2(i * 2 + 0)], fpst);
        float32 v1 = sve_f16_to_f32(s[H2(i * 2 + 1)], fpst);
        d0[H4(i)] = v0;
        d1[H4(i)] = v1;
    }
}

void HELPER(sme2_scvtf)(void *vd, void *vs, float_status *fpst, uint32_t desc)
{
    size_t i, n = simd_oprsz(desc) / 4;
    int32_t *d = vd;
    float32 *s = vs;

    for (i = 0; i < n; ++i) {
        d[i] = int32_to_float32(s[i], fpst);
    }
}

void HELPER(sme2_ucvtf)(void *vd, void *vs, float_status *fpst, uint32_t desc)
{
    size_t i, n = simd_oprsz(desc) / 4;
    uint32_t *d = vd;
    float32 *s = vs;

    for (i = 0; i < n; ++i) {
        d[i] = uint32_to_float32(s[i], fpst);
    }
}

#define ZIP2(NAME, TYPE, H)                                     \
void HELPER(NAME)(void *vd, void *vn, void *vm, uint32_t desc)  \
{                                                               \
    ARMVectorReg scratch[2];                                    \
    size_t oprsz = simd_oprsz(desc);                            \
    size_t pairs = oprsz / (sizeof(TYPE) * 2);                  \
    TYPE *n = vn, *m = vm;                                      \
    if (vectors_overlap(vd, 2, vn, 1)) {                        \
        n = memcpy(&scratch[0], vn, oprsz);                     \
    }                                                           \
    if (vectors_overlap(vd, 2, vm, 1)) {                        \
        m = memcpy(&scratch[1], vm, oprsz);                     \
    }                                                           \
    for (size_t r = 0; r < 2; ++r) {                            \
        TYPE *d = vd + r * sizeof(ARMVectorReg);                \
        size_t base = r * pairs;                                \
        for (size_t p = 0; p < pairs; ++p) {                    \
            d[H(2 * p + 0)] = n[base + H(p)];                   \
            d[H(2 * p + 1)] = m[base + H(p)];                   \
        }                                                       \
    }                                                           \
}

ZIP2(sme2_zip2_b, uint8_t, H1)
ZIP2(sme2_zip2_h, uint16_t, H2)
ZIP2(sme2_zip2_s, uint32_t, H4)
ZIP2(sme2_zip2_d, uint64_t, )
ZIP2(sme2_zip2_q, Int128, )

#undef ZIP2

#define ZIP4(NAME, TYPE, H)                                     \
void HELPER(NAME)(void *vd, void *vs, uint32_t desc)            \
{                                                               \
    ARMVectorReg scratch[4];                                    \
    size_t oprsz = simd_oprsz(desc);                            \
    size_t quads = oprsz / (sizeof(TYPE) * 4);                  \
    TYPE *s0, *s1, *s2, *s3;                                    \
    if (vs == vd) {                                             \
        vs = memcpy(scratch, vs, sizeof(scratch));              \
    }                                                           \
    s0 = vs;                                                    \
    s1 = vs + sizeof(ARMVectorReg);                             \
    s2 = vs + 2 * sizeof(ARMVectorReg);                         \
    s3 = vs + 3 * sizeof(ARMVectorReg);                         \
    for (size_t r = 0; r < 4; ++r) {                            \
        TYPE *d = vd + r * sizeof(ARMVectorReg);                \
        size_t base = r * quads;                                \
        for (size_t q = 0; q < quads; ++q) {                    \
            d[H(4 * q + 0)] = s0[base + H(q)];                  \
            d[H(4 * q + 1)] = s1[base + H(q)];                  \
            d[H(4 * q + 2)] = s2[base + H(q)];                  \
            d[H(4 * q + 3)] = s3[base + H(q)];                  \
        }                                                       \
    }                                                           \
}

ZIP4(sme2_zip4_b, uint8_t, H1)
ZIP4(sme2_zip4_h, uint16_t, H2)
ZIP4(sme2_zip4_s, uint32_t, H4)
ZIP4(sme2_zip4_d, uint64_t, )
ZIP4(sme2_zip4_q, Int128, )

#undef ZIP4

#define UZP2(NAME, TYPE, H)                                     \
void HELPER(NAME)(void *vd, void *vn, void *vm, uint32_t desc)  \
{                                                               \
    ARMVectorReg scratch[2];                                    \
    size_t oprsz = simd_oprsz(desc);                            \
    size_t pairs = oprsz / (sizeof(TYPE) * 2);                  \
    TYPE *d0 = vd, *d1 = vd + sizeof(ARMVectorReg);             \
    if (vectors_overlap(vd, 2, vn, 1)) {                        \
        vn = memcpy(&scratch[0], vn, oprsz);                    \
    }                                                           \
    if (vectors_overlap(vd, 2, vm, 1)) {                        \
        vm = memcpy(&scratch[1], vm, oprsz);                    \
    }                                                           \
    for (size_t r = 0; r < 2; ++r) {                            \
        TYPE *s = r ? vm : vn;                                  \
        size_t base = r * pairs;                                \
        for (size_t p = 0; p < pairs; ++p) {                    \
            d0[base + H(p)] = s[H(2 * p + 0)];                  \
            d1[base + H(p)] = s[H(2 * p + 1)];                  \
        }                                                       \
    }                                                           \
}

UZP2(sme2_uzp2_b, uint8_t, H1)
UZP2(sme2_uzp2_h, uint16_t, H2)
UZP2(sme2_uzp2_s, uint32_t, H4)
UZP2(sme2_uzp2_d, uint64_t, )
UZP2(sme2_uzp2_q, Int128, )

#undef UZP2

#define UZP4(NAME, TYPE, H)                                     \
void HELPER(NAME)(void *vd, void *vs, uint32_t desc)            \
{                                                               \
    ARMVectorReg scratch[4];                                    \
    size_t oprsz = simd_oprsz(desc);                            \
    size_t quads = oprsz / (sizeof(TYPE) * 4);                  \
    TYPE *d0, *d1, *d2, *d3;                                    \
    if (vs == vd) {                                             \
        vs = memcpy(scratch, vs, sizeof(scratch));              \
    }                                                           \
    d0 = vd;                                                    \
    d1 = vd + sizeof(ARMVectorReg);                             \
    d2 = vd + 2 * sizeof(ARMVectorReg);                         \
    d3 = vd + 3 * sizeof(ARMVectorReg);                         \
    for (size_t r = 0; r < 4; ++r) {                            \
        TYPE *s = vs + r * sizeof(ARMVectorReg);                \
        size_t base = r * quads;                                \
        for (size_t q = 0; q < quads; ++q) {                    \
            d0[base + H(q)] = s[H(4 * q + 0)];                  \
            d1[base + H(q)] = s[H(4 * q + 1)];                  \
            d2[base + H(q)] = s[H(4 * q + 2)];                  \
            d3[base + H(q)] = s[H(4 * q + 3)];                  \
        }                                                       \
    }                                                           \
}

UZP4(sme2_uzp4_b, uint8_t, H1)
UZP4(sme2_uzp4_h, uint16_t, H2)
UZP4(sme2_uzp4_s, uint32_t, H4)
UZP4(sme2_uzp4_d, uint64_t, )
UZP4(sme2_uzp4_q, Int128, )

#undef UZP4

#define ICLAMP(NAME, TYPE, H) \
void HELPER(NAME)(void *vd, void *vn, void *vm, uint32_t desc)  \
{                                                               \
    size_t stride = sizeof(ARMVectorReg) / sizeof(TYPE);        \
    size_t elements = simd_oprsz(desc) / sizeof(TYPE);          \
    size_t nreg = simd_data(desc);                              \
    TYPE *d = vd, *n = vn, *m = vm;                             \
    for (size_t e = 0; e < elements; e++) {                     \
        TYPE nn = n[H(e)], mm = m[H(e)];                        \
        for (size_t r = 0; r < nreg; r++) {                     \
            TYPE *dd = &d[r * stride + H(e)];                   \
            *dd = MIN(MAX(*dd, nn), mm);                        \
        }                                                       \
    }                                                           \
}

ICLAMP(sme2_sclamp_b, int8_t, H1)
ICLAMP(sme2_sclamp_h, int16_t, H2)
ICLAMP(sme2_sclamp_s, int32_t, H4)
ICLAMP(sme2_sclamp_d, int64_t, H8)

ICLAMP(sme2_uclamp_b, uint8_t, H1)
ICLAMP(sme2_uclamp_h, uint16_t, H2)
ICLAMP(sme2_uclamp_s, uint32_t, H4)
ICLAMP(sme2_uclamp_d, uint64_t, H8)

#undef ICLAMP

/*
 * Note the argument ordering to minnum and maxnum must match
 * the ARM pseudocode so that NaNs are propagated properly.
 */
#define FCLAMP(NAME, TYPE, H) \
void HELPER(NAME)(void *vd, void *vn, void *vm,                 \
                  float_status *fpst, uint32_t desc)            \
{                                                               \
    size_t stride = sizeof(ARMVectorReg) / sizeof(TYPE);        \
    size_t elements = simd_oprsz(desc) / sizeof(TYPE);          \
    size_t nreg = simd_data(desc);                              \
    TYPE *d = vd, *n = vn, *m = vm;                             \
    for (size_t e = 0; e < elements; e++) {                     \
        TYPE nn = n[H(e)], mm = m[H(e)];                        \
        for (size_t r = 0; r < nreg; r++) {                     \
            TYPE *dd = &d[r * stride + H(e)];                   \
            *dd = TYPE##_minnum(TYPE##_maxnum(nn, *dd, fpst), mm, fpst); \
        }                                                       \
    }                                                           \
}

FCLAMP(sme2_fclamp_h, float16, H2)
FCLAMP(sme2_fclamp_s, float32, H4)
FCLAMP(sme2_fclamp_d, float64, H8)
FCLAMP(sme2_bfclamp, bfloat16, H2)

#undef FCLAMP

void HELPER(sme2_sel_b)(void *vd, void *vn, void *vm,
                        uint32_t png, uint32_t desc)
{
    int vl = simd_oprsz(desc);
    int nreg = simd_data(desc);
    int elements = vl / sizeof(uint8_t);
    DecodeCounter p = decode_counter(png, vl, MO_8);

    if (p.lg2_stride == 0) {
        if (p.invert) {
            for (int r = 0; r < nreg; r++) {
                uint8_t *d = vd + r * sizeof(ARMVectorReg);
                uint8_t *n = vn + r * sizeof(ARMVectorReg);
                uint8_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;

                if (split <= 0) {
                    memcpy(d, n, vl);  /* all true */
                } else if (elements <= split) {
                    memcpy(d, m, vl);  /* all false */
                } else {
                    for (int e = 0; e < split; e++) {
                        d[H1(e)] = m[H1(e)];
                    }
                    for (int e = split; e < elements; e++) {
                        d[H1(e)] = n[H1(e)];
                    }
                }
            }
        } else {
            for (int r = 0; r < nreg; r++) {
                uint8_t *d = vd + r * sizeof(ARMVectorReg);
                uint8_t *n = vn + r * sizeof(ARMVectorReg);
                uint8_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;

                if (split <= 0) {
                    memcpy(d, m, vl);  /* all false */
                } else if (elements <= split) {
                    memcpy(d, n, vl);  /* all true */
                } else {
                    for (int e = 0; e < split; e++) {
                        d[H1(e)] = n[H1(e)];
                    }
                    for (int e = split; e < elements; e++) {
                        d[H1(e)] = m[H1(e)];
                    }
                }
            }
        }
    } else {
        int estride = 1 << p.lg2_stride;
        if (p.invert) {
            for (int r = 0; r < nreg; r++) {
                uint8_t *d = vd + r * sizeof(ARMVectorReg);
                uint8_t *n = vn + r * sizeof(ARMVectorReg);
                uint8_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;
                int e = 0;

                for (; e < MIN(split, elements); e++) {
                    d[H1(e)] = m[H1(e)];
                }
                for (; e < elements; e += estride) {
                    d[H1(e)] = n[H1(e)];
                    for (int i = 1; i < estride; i++) {
                        d[H1(e + i)] = m[H1(e + i)];
                    }
                }
            }
        } else {
            for (int r = 0; r < nreg; r++) {
                uint8_t *d = vd + r * sizeof(ARMVectorReg);
                uint8_t *n = vn + r * sizeof(ARMVectorReg);
                uint8_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;
                int e = 0;

                for (; e < MIN(split, elements); e += estride) {
                    d[H1(e)] = n[H1(e)];
                    for (int i = 1; i < estride; i++) {
                        d[H1(e + i)] = m[H1(e + i)];
                    }
                }
                for (; e < elements; e++) {
                    d[H1(e)] = m[H1(e)];
                }
            }
        }
    }
}

void HELPER(sme2_sel_h)(void *vd, void *vn, void *vm,
                        uint32_t png, uint32_t desc)
{
    int vl = simd_oprsz(desc);
    int nreg = simd_data(desc);
    int elements = vl / sizeof(uint16_t);
    DecodeCounter p = decode_counter(png, vl, MO_16);

    if (p.lg2_stride == 0) {
        if (p.invert) {
            for (int r = 0; r < nreg; r++) {
                uint16_t *d = vd + r * sizeof(ARMVectorReg);
                uint16_t *n = vn + r * sizeof(ARMVectorReg);
                uint16_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;

                if (split <= 0) {
                    memcpy(d, n, vl);  /* all true */
                } else if (elements <= split) {
                    memcpy(d, m, vl);  /* all false */
                } else {
                    for (int e = 0; e < split; e++) {
                        d[H2(e)] = m[H2(e)];
                    }
                    for (int e = split; e < elements; e++) {
                        d[H2(e)] = n[H2(e)];
                    }
                }
            }
        } else {
            for (int r = 0; r < nreg; r++) {
                uint16_t *d = vd + r * sizeof(ARMVectorReg);
                uint16_t *n = vn + r * sizeof(ARMVectorReg);
                uint16_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;

                if (split <= 0) {
                    memcpy(d, m, vl);  /* all false */
                } else if (elements <= split) {
                    memcpy(d, n, vl);  /* all true */
                } else {
                    for (int e = 0; e < split; e++) {
                        d[H2(e)] = n[H2(e)];
                    }
                    for (int e = split; e < elements; e++) {
                        d[H2(e)] = m[H2(e)];
                    }
                }
            }
        }
    } else {
        int estride = 1 << p.lg2_stride;
        if (p.invert) {
            for (int r = 0; r < nreg; r++) {
                uint16_t *d = vd + r * sizeof(ARMVectorReg);
                uint16_t *n = vn + r * sizeof(ARMVectorReg);
                uint16_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;
                int e = 0;

                for (; e < MIN(split, elements); e++) {
                    d[H2(e)] = m[H2(e)];
                }
                for (; e < elements; e += estride) {
                    d[H2(e)] = n[H2(e)];
                    for (int i = 1; i < estride; i++) {
                        d[H2(e + i)] = m[H2(e + i)];
                    }
                }
            }
        } else {
            for (int r = 0; r < nreg; r++) {
                uint16_t *d = vd + r * sizeof(ARMVectorReg);
                uint16_t *n = vn + r * sizeof(ARMVectorReg);
                uint16_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;
                int e = 0;

                for (; e < MIN(split, elements); e += estride) {
                    d[H2(e)] = n[H2(e)];
                    for (int i = 1; i < estride; i++) {
                        d[H2(e + i)] = m[H2(e + i)];
                    }
                }
                for (; e < elements; e++) {
                    d[H2(e)] = m[H2(e)];
                }
            }
        }
    }
}

void HELPER(sme2_sel_s)(void *vd, void *vn, void *vm,
                        uint32_t png, uint32_t desc)
{
    int vl = simd_oprsz(desc);
    int nreg = simd_data(desc);
    int elements = vl / sizeof(uint32_t);
    DecodeCounter p = decode_counter(png, vl, MO_32);

    if (p.lg2_stride == 0) {
        if (p.invert) {
            for (int r = 0; r < nreg; r++) {
                uint32_t *d = vd + r * sizeof(ARMVectorReg);
                uint32_t *n = vn + r * sizeof(ARMVectorReg);
                uint32_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;

                if (split <= 0) {
                    memcpy(d, n, vl);  /* all true */
                } else if (elements <= split) {
                    memcpy(d, m, vl);  /* all false */
                } else {
                    for (int e = 0; e < split; e++) {
                        d[H4(e)] = m[H4(e)];
                    }
                    for (int e = split; e < elements; e++) {
                        d[H4(e)] = n[H4(e)];
                    }
                }
            }
        } else {
            for (int r = 0; r < nreg; r++) {
                uint32_t *d = vd + r * sizeof(ARMVectorReg);
                uint32_t *n = vn + r * sizeof(ARMVectorReg);
                uint32_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;

                if (split <= 0) {
                    memcpy(d, m, vl);  /* all false */
                } else if (elements <= split) {
                    memcpy(d, n, vl);  /* all true */
                } else {
                    for (int e = 0; e < split; e++) {
                        d[H4(e)] = n[H4(e)];
                    }
                    for (int e = split; e < elements; e++) {
                        d[H4(e)] = m[H4(e)];
                    }
                }
            }
        }
    } else {
        /* p.esz must be MO_64, so stride must be 2. */
        if (p.invert) {
            for (int r = 0; r < nreg; r++) {
                uint32_t *d = vd + r * sizeof(ARMVectorReg);
                uint32_t *n = vn + r * sizeof(ARMVectorReg);
                uint32_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;
                int e = 0;

                for (; e < MIN(split, elements); e++) {
                    d[H4(e)] = m[H4(e)];
                }
                for (; e < elements; e += 2) {
                    d[H4(e)] = n[H4(e)];
                    d[H4(e + 1)] = m[H4(e + 1)];
                }
            }
        } else {
            for (int r = 0; r < nreg; r++) {
                uint32_t *d = vd + r * sizeof(ARMVectorReg);
                uint32_t *n = vn + r * sizeof(ARMVectorReg);
                uint32_t *m = vm + r * sizeof(ARMVectorReg);
                int split = p.count - r * elements;
                int e = 0;

                for (; e < MIN(split, elements); e += 2) {
                    d[H4(e)] = n[H4(e)];
                    d[H4(e + 1)] = m[H4(e + 1)];
                }
                for (; e < elements; e++) {
                    d[H4(e)] = m[H4(e)];
                }
            }
        }
    }
}

void HELPER(sme2_sel_d)(void *vd, void *vn, void *vm,
                        uint32_t png, uint32_t desc)
{
    int vl = simd_oprsz(desc);
    int nreg = simd_data(desc);
    int elements = vl / sizeof(uint64_t);
    DecodeCounter p = decode_counter(png, vl, MO_64);

    if (p.invert) {
        for (int r = 0; r < nreg; r++) {
            uint64_t *d = vd + r * sizeof(ARMVectorReg);
            uint64_t *n = vn + r * sizeof(ARMVectorReg);
            uint64_t *m = vm + r * sizeof(ARMVectorReg);
            int split = p.count - r * elements;

            if (split <= 0) {
                memcpy(d, n, vl);  /* all true */
            } else if (elements <= split) {
                memcpy(d, m, vl);  /* all false */
            } else {
                memcpy(d, m, split * sizeof(uint64_t));
                memcpy(d + split, n + split,
                       (elements - split) * sizeof(uint64_t));
            }
        }
    } else {
        for (int r = 0; r < nreg; r++) {
            uint64_t *d = vd + r * sizeof(ARMVectorReg);
            uint64_t *n = vn + r * sizeof(ARMVectorReg);
            uint64_t *m = vm + r * sizeof(ARMVectorReg);
            int split = p.count - r * elements;

            if (split <= 0) {
                memcpy(d, m, vl);  /* all false */
            } else if (elements <= split) {
                memcpy(d, n, vl);  /* all true */
            } else {
                memcpy(d, n, split * sizeof(uint64_t));
                memcpy(d + split, m + split,
                       (elements - split) * sizeof(uint64_t));
            }
        }
    }
}
