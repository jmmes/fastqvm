/*
 * Common definitions for the softmmu tlb
 *
 * Copyright (c) 2003 Fabrice Bellard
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
#ifndef EXEC_TLB_COMMON_H
#define EXEC_TLB_COMMON_H 1

#include "qemu/atomic.h"

/* The x86 JIT forms the byte index from this many low VA bits. */
#define CPU_TLB_INDEX_ADDR_BITS 32
#define CPU_TLB_ENTRY_BITS (HOST_LONG_BITS == 32 ? 4 : 5)

/* Minimalized TLB entry for use by TCG fast path. */
typedef union CPUTLBEntry {
    struct {
        uintptr_t addr_read;
        uintptr_t addr_write;
        uintptr_t addr_code;
        /*
         * Addend to virtual address to get host address.  IO accesses
         * use the corresponding iotlb value.
         */
        uintptr_t addend;
    };
    /*
     * Padding to get a power of two size, as well as index
     * access to addr_{read,write,code}.
     */
    uintptr_t addr_idx[(1 << CPU_TLB_ENTRY_BITS) / sizeof(uintptr_t)];
} CPUTLBEntry;

QEMU_BUILD_BUG_ON(sizeof(CPUTLBEntry) != (1 << CPU_TLB_ENTRY_BITS));

/* Input-only bit in CPUTLBEntryFull.tlb_fill_flags, consumed on refill. */
#define TLB_FILL_TTBR1_GLOBAL (1u << 5)

/* Guest VA and host address are both 64 bits on supported hosts.
 * A zero length disables the corresponding access. */
typedef struct CPUTLBLinearPhysmap {
    uintptr_t va_base;
    uintptr_t r_limit;
    uintptr_t w_limit;
    uintptr_t addend;
} CPUTLBLinearPhysmap;

QEMU_BUILD_BUG_ON(sizeof(CPUTLBLinearPhysmap) != 4 * sizeof(uintptr_t));

/*
 * Data elements that are per MMU mode, accessed by the fast path.
 * The structure is aligned to aid loading the pair with one insn.
 */
typedef struct CPUTLBDescFast {
#if defined(SINAPIS_TCG_SHADOW) && defined(__x86_64__) && !defined(__ILP32__)
#define SINAPIS_SHADOW_INLINE
    /* Derived translations. Never shared across CPUs or MMU modes. */
    uintptr_t shadow_base, shadow_addend;
    uint64_t shadow_write[8];
    uintptr_t shadow_checks, shadow_hits, shadow_st_checks, shadow_st_hits;
    bool shadow_group64 QEMU_ALIGNED(2 * sizeof(void *));
    /* Only the owner publishes an aligned 8 MiB VA prefix. Bit 3 is
     * always zero in the JIT's scalar prefix and alignment mask. Set
     * it to request one refill. All ones disables even that request. */
#define SINAPIS_SHADOW_RECHECK 8
    uintptr_t shadow_range;
    /* Direct-indexed by guest page number, not offset from the window.
     * Low bits of a valid tag are zero. All ones can never compare equal
     * even for a misaligned access or the topmost virtual page. */
    uint64_t shadow_read_tag[512] QEMU_ALIGNED(2 * sizeof(void *));
    /* The JIT compares a complete write tag, never just a permission bit.
     * shadow_write tracks which tags may need revocation on a dirty reset. */
    uint64_t shadow_write_tag[512];
    /* Both tag arrays validate the same indexed RAM addend. */
    uintptr_t shadow_page_addend[512];
    /* Keep the empty-window check next to mask/table, away from tags.
     * One bit per eight touched or potentially stale hardware views. */
    uint64_t shadow_retire, shadow_lines;
#endif
    /* ARM loads the pair at offset zero. On x86 keep it within disp8
     * of env for MMU 0, including with the optional inline arrays. */
    uintptr_t mask QEMU_ALIGNED(2 * sizeof(void *));
    CPUTLBEntry *table;
    /* One owner-local cache shared across this CPU's modes. */
    struct CPUTLBRamCache *ram_cache;
    bool linear_enabled, linear_seed, seed_write;
    CPUTLBLinearPhysmap linear QEMU_ALIGNED(2 * sizeof(void *));
} CPUTLBDescFast QEMU_ALIGNED(2 * sizeof(void *));

#ifndef SINAPIS_SHADOW_INLINE
QEMU_BUILD_BUG_ON(offsetof(CPUTLBDescFast, mask) != 0);
#endif
QEMU_BUILD_BUG_ON(offsetof(CPUTLBDescFast, table) !=
                  offsetof(CPUTLBDescFast, mask) + sizeof(void *));
QEMU_BUILD_BUG_ON(__alignof__(CPUTLBDescFast) < 2 * sizeof(void *));

/* Grants run on the owner under the TLB lock, excluding both local
 * invalidation and remote dirty reset. Two revokers may overlap. Clear
 * tags before dropping the corresponding bits, so seeing a cleared bit
 * never permits a revoker to skip a live tag. */
static inline void sinapis_shadow_reset_write(CPUTLBDescFast *fast)
{
#ifdef SINAPIS_SHADOW_INLINE
    for (int i = 0; i < 8; i++) {
        uint64_t bits = qatomic_read(&fast->shadow_write[i]);
        if (bits) {
            do {
                unsigned index = i * 64 + __builtin_ctzll(bits);
                qatomic_set(&fast->shadow_write_tag[index], UINT64_MAX);
                bits &= bits - 1;
            } while (bits);
            qatomic_set(&fast->shadow_write[i], 0);
        }
    }
#endif
}

static inline void sinapis_shadow_invalidate(CPUTLBDescFast *fast)
{
#ifdef SINAPIS_SHADOW_INLINE
    uint64_t lines = fast->shadow_lines;

    if (!lines) {
        return;
    }
    fast->shadow_range = UINTPTR_MAX;
    /* A sparse flush need only visit groups of eight touched tags. */
    fast->shadow_retire |= lines;
    if (lines == UINT64_MAX) {
        memset(fast->shadow_read_tag, -1, sizeof(fast->shadow_read_tag));
    } else {
        while (lines) {
            unsigned line = __builtin_ctzll(lines);
            memset(&fast->shadow_read_tag[line * 8], -1, 8 * sizeof(uint64_t));
            lines &= lines - 1;
        }
    }
    sinapis_shadow_reset_write(fast);
    qatomic_set(&fast->shadow_lines, 0);
#endif
}

static inline void sinapis_shadow_forget(CPUTLBDescFast *fast, uint64_t va)
{
#ifdef SINAPIS_SHADOW_INLINE
    if (fast->shadow_lines && ((va - fast->shadow_base) >> 14) < 512) {
        /* A 64 KiB host view is authorized as one unit. Any leaf
         * invalidation removes all four grants before remapping. */
        unsigned index = (va >> 14) & 511;
        /* A fill also forgets the incoming VA. Only a live grant has
         * a view to retire. Close the gate before clearing its tag. */
        if (fast->shadow_read_tag[index] != UINT64_MAX) {
            fast->shadow_range |= SINAPIS_SHADOW_RECHECK;
            /* Accumulate while closed. A batch of TLBIs may touch
             * several lines before the next eligible refill. */
            fast->shadow_retire |= UINT64_C(1) << (index >> 3);
        }
        uint64_t bit = fast->shadow_group64 ? UINT64_C(15) << (index & 60) :
                       UINT64_C(1) << (index & 63);
        if (fast->shadow_group64) {
            memset(&fast->shadow_read_tag[index & ~3u], -1, 4 * sizeof(uint64_t));
        } else {
            fast->shadow_read_tag[index] = UINT64_MAX;
        }
        if (qatomic_read(&fast->shadow_write[index / 64]) & bit) {
            unsigned first = fast->shadow_group64 ? index & ~3u : index;
            unsigned count = fast->shadow_group64 ? 4 : 1;
            for (unsigned i = 0; i < count; i++) {
                qatomic_set(&fast->shadow_write_tag[first + i], UINT64_MAX);
            }
            qatomic_and(&fast->shadow_write[index / 64], ~bit);
        }
    }
#endif
}

#endif /* EXEC_TLB_COMMON_H */
