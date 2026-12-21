/*
 *  Common CPU TLB handling
 *
 *  Copyright (c) 2003 Fabrice Bellard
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
#include "qemu/main-loop.h"
#include "qemu/target-info.h"
#include "accel/tcg/cpu-ops.h"
#include "accel/tcg/iommu.h"
#include "accel/tcg/probe.h"
#include "accel/tcg/vphone.h"
#include "exec/icount.h"
#include "exec/page-protection.h"
#include "system/memory.h"
#include "accel/tcg/cpu-ldst-common.h"
#include "accel/tcg/cpu-mmu-index.h"
#include "exec/cputlb.h"
#include "exec/tb-flush.h"
#include "system/ram_addr.h"
#include "exec/mmu-access-type.h"
#include "exec/tlb-common.h"
#include "exec/vaddr.h"
#include "tcg/tcg.h"
#include "qemu/error-report.h"
#include "exec/log.h"
#include "exec/helper-proto-common.h"
#include "exec/tlb-flags.h"
#include "qemu/atomic.h"
#include "qemu/atomic128.h"
#include "qemu/rcu.h"
#include "tb-internal.h"
#include "trace.h"
#include "tb-hash.h"
#include "tb-internal.h"
#include "tlb-bounds.h"
#include "internal-common.h"
#include "tcg/tcg-ldst.h"
#include "backend-ldst.h"


/* DEBUG defines, enable DEBUG_TLB_LOG to log to the CPU_LOG_MMU target */
/* #define DEBUG_TLB */
/* #define DEBUG_TLB_LOG */

#ifdef DEBUG_TLB
# define DEBUG_TLB_GATE 1
# ifdef DEBUG_TLB_LOG
#  define DEBUG_TLB_LOG_GATE 1
# else
#  define DEBUG_TLB_LOG_GATE 0
# endif
#else
# define DEBUG_TLB_GATE 0
# define DEBUG_TLB_LOG_GATE 0
#endif

#define tlb_debug(fmt, ...) do { \
    if (DEBUG_TLB_LOG_GATE) { \
        qemu_log_mask(CPU_LOG_MMU, "%s: " fmt, __func__, \
                      ## __VA_ARGS__); \
    } else if (DEBUG_TLB_GATE) { \
        fprintf(stderr, "%s: " fmt, __func__, ## __VA_ARGS__); \
    } \
} while (0)

#define assert_cpu_is_self(cpu) do {                              \
        if (DEBUG_TLB_GATE) {                                     \
            assert(!(cpu)->created || qemu_cpu_is_self(cpu));   \
        }                                                         \
    } while (0)

/* run_on_cpu_data.target_ptr should always be big enough for a
 * vaddr even on 32 bit builds
 */
QEMU_BUILD_BUG_ON(sizeof(vaddr) > sizeof(run_on_cpu_data));

QEMU_BUILD_BUG_ON(TLB_FILL_TTBR1_GLOBAL & (TLB_FLAGS_MASK | TLB_SLOW_FLAGS_MASK));
QEMU_BUILD_BUG_ON(sizeof(CPUNegativeOffsetState) -
                  offsetof(CPUNegativeOffsetState,
                           tlb.f[NB_MMU_MODES - 1].mask) > 128);
QEMU_BUILD_BUG_ON(sizeof(CPUNegativeOffsetState) -
                  offsetof(CPUNegativeOffsetState,
                           tlb.f[NB_MMU_MODES - 1].table) > 128);

#define ALL_MMUIDX_BITS ((1ULL << NB_MMU_MODES) - 1)

/* Shared by the MMU modes of one vCPU. Only the owner replaces slots.
 * Keep the dispatch section itself for fulltlb, never &pin.mrs: entries
 * can outlive replacement of a cache slot. */
typedef struct TLBSection {
    MemoryRegionCache pin;
    MemoryRegionSection *section;
    ram_addr_t ram_base;
} TLBSection;

typedef struct CPUTLBRamCache {
    TLBSection slots[2];
    AddressSpaceDispatch *dispatch;
    unsigned next;
    MemoryRegion *main_ram;
    bool stats;
    uintptr_t peak;
    uint64_t samples, probes, reads, writes, invalidations;
    /* Remote resetters serialize under c.lock. Reports run unlocked. */
    aligned_uint64_t revokes;
} CPUTLBRamCache;

/* The owner changes the interval only under c.lock. A remote dirty reset
 * can revoke writes under the same lock, even after all the matching TLB
 * entries have been evicted. Readers sample w_limit atomically. */
static void physmap_invalidate(CPUTLBDescFast *fast)
{
    if (fast->linear.r_limit || fast->linear_seed) {
        if (unlikely(fast->ram_cache->stats)) {
            fast->ram_cache->invalidations++;
        }
        qatomic_set(&fast->linear.w_limit, 0);
        fast->linear.r_limit = 0;
        fast->linear_seed = false;
        fast->seed_write = false;
    }
}

/* Interval intersection modulo 2^bits, including a TBI alias or wrap.
 * An unpublished first page must participate in all revocations too. */
static inline bool physmap_overlaps(CPUTLBDescFast *fast, uintptr_t addr,
                                     uintptr_t len, uintptr_t mask)
{
    CPUTLBLinearPhysmap *m = &fast->linear;
    uintptr_t span = fast->linear_seed ? TARGET_PAGE_SIZE : m->r_limit;

    return span && len && (((addr - m->va_base) & mask) < span ||
                           ((m->va_base - addr) & mask) < len);
}

static inline void physmap_reset_dirty(CPUTLBDescFast *fast, uintptr_t start,
                                        uintptr_t length)
{
    CPUTLBLinearPhysmap *m = &fast->linear;

    if ((m->w_limit || fast->seed_write) &&
        physmap_overlaps(fast, start - m->addend, length, UINTPTR_MAX)) {
        fast->seed_write = false;
        /* An x86 JIT store that observes zero can immediately retry the
         * main table. Publish its NOTDIRTY tags before closing this gate. */
        qatomic_store_release(&m->w_limit, 0);
        if (unlikely(fast->ram_cache->stats)) {
            CPUTLBRamCache *cache = fast->ram_cache;

            qatomic_set_u64(&cache->revokes, cache->revokes + 1);
        }
    }
}

/* The target vouches for the final global TTBR1 leaf. Only bare SoftMMU
 * tags grant access. Never interpolate an unobserved page, even within
 * one block descriptor. Writes form a prefix and cannot skip a hole. */
static void physmap_record(CPUTLBDescFast *fast, uintptr_t page,
                            const CPUTLBEntry *tn, bool eligible)
{
    CPUTLBLinearPhysmap *m = &fast->linear;
    CPUTLBRamCache *cache = fast->ram_cache;
    uintptr_t size = TARGET_PAGE_SIZE;
    uintptr_t off = page - m->va_base;
    bool write = tn->addr_write == page;

    if (!eligible || tn->addr_read != page || m->addend != tn->addend) {
        if (physmap_overlaps(fast, page, size, UINTPTR_MAX)) {
            physmap_invalidate(fast);
        }
        if (!eligible || tn->addr_read != page || m->r_limit) {
            return;
        }
    }
    if (unlikely(cache->stats)) {
        cache->samples++;
    }
    if (!m->r_limit) {
        if (!fast->linear_seed || m->addend != tn->addend ||
            (off != size && off != -size)) {
            m->va_base = page;
            m->addend = tn->addend;
            fast->linear_seed = true;
            fast->seed_write = write;
            return;
        }
        m->r_limit = size;
        m->w_limit = fast->seed_write ? size : 0;
        fast->linear_seed = fast->seed_write = false;
    }
    if (off == -size) {
        m->va_base = page;
        m->r_limit += size;
        m->w_limit = write ? m->w_limit + size : 0;
    } else if (off <= m->r_limit) {
        if (off == m->r_limit) {
            m->r_limit += size;
        }
        if (write && off == m->w_limit) {
            m->w_limit += size;
        } else if (!write && off < m->w_limit) {
            m->w_limit = off;
        }
    }
    if (unlikely(cache->stats)) {
        cache->peak = MAX(cache->peak, m->r_limit);
    }
}

static void physmap_report(CPUState *cpu, CPUTLBRamCache *cache)
{
    info_report("physmap cpu=%d samples=%" PRIu64 " peak_bytes=%" PRIuPTR
                " probes=%" PRIu64 " reads=%" PRIu64 " writes=%" PRIu64
                " invalidations=%" PRIu64 " revokes=%" PRIu64,
                cpu->cpu_index, cache->samples, cache->peak, cache->probes,
                cache->reads, cache->writes, cache->invalidations,
                qatomic_read_u64(&cache->revokes));
}

static inline void *physmap_host(CPUState *cpu, int idx, vaddr addr,
                                  MMUAccessType type, unsigned size)
{
    CPUTLBDescFast *fast = cpu_tlb_fast(cpu, idx);
    CPUTLBLinearPhysmap *m = &fast->linear;
    uintptr_t off = addr - m->va_base;
    uintptr_t limit;
    CPUTLBRamCache *cache;

    if (!m->r_limit || type == MMU_INST_FETCH) {
        return NULL;
    }
    cache = fast->ram_cache;
    if (unlikely(cache->stats)) {
        if ((++cache->probes & 0xfffff) == 0) {
            physmap_report(cpu, cache);
        }
    }
    limit = type == MMU_DATA_STORE ? qatomic_read(&m->w_limit) : m->r_limit;
    if (off >= limit || size > limit - off ||
        size > -(addr | TARGET_PAGE_MASK) ||
        !QTAILQ_EMPTY(&cpu->watchpoints) || cpu->singlestep_enabled ||
        (cpu->tcg_cflags & CF_NOIRQ) ||
        cache->slots[0].pin.fv != address_space_to_flatview(cpu->as) ||
        cache->dispatch != cache->slots[0].pin.fv->dispatch) {
        return NULL;
    }
    if (unlikely(cache->stats)) {
        if (type == MMU_DATA_STORE) {
            cache->writes++;
        } else {
            cache->reads++;
        }
    }
    return (void *)((uintptr_t)addr + m->addend);
}

static void tlb_ram_clear(CPUTLBRamCache *cache)
{
    for (unsigned i = 0; i < ARRAY_SIZE(cache->slots); i++) {
        address_space_cache_destroy(&cache->slots[i].pin);
    }
    cache->next = 0;
    cache->dispatch = NULL;
}

/* address_space_translate_for_iotlb starts at the published FlatView.
 * Its dispatch sections are immutable after publication. Pinning the view
 * prevents ABA across cpu_exec RCU epochs. Never dereference a borrowed
 * section until the current view and dispatch have both matched. */
static inline TLBSection *tlb_ram_lookup(CPUTLBRamCache *cache,
                                         CPUState *cpu, hwaddr pa)
{
    FlatView *fv = address_space_to_flatview(cpu->as);

    if (unlikely(cache->slots[0].pin.fv != fv ||
                 cache->dispatch != fv->dispatch)) {
        if (cache->slots[0].pin.fv) {
            qemu_spin_lock(&cpu->neg.tlb.c.lock);
            for (MMUIdxMap work = cpu->neg.tlb.c.dirty; work; work &= work - 1) {
                physmap_invalidate(cpu_tlb_fast(cpu, ctz32(work)));
            }
            qemu_spin_unlock(&cpu->neg.tlb.c.lock);
            tlb_ram_clear(cache);
        }
        return NULL;
    }
    for (unsigned i = 0; i < ARRAY_SIZE(cache->slots); i++) {
        TLBSection *slot = &cache->slots[i];

        if (slot->pin.fv &&
            pa - slot->pin.mrs.offset_within_address_space < slot->pin.len) {
            return slot;
        }
    }
    return NULL;
}

/* Keep the temporary pin and retranslation off the cache-hit path. */
static __attribute__((noinline))
TLBSection *tlb_ram_insert(CPUTLBRamCache *cache, AddressSpace *as,
                           MemoryRegionSection *s, hwaddr pa,
                           hwaddr xlat, uintptr_t host, ram_addr_t ram)
{
    MemoryRegion *mr = s->mr;
    hwaddr base = s->offset_within_address_space;
    hwaddr len = int128_getlo(s->size);
    hwaddr off = pa - base;
    MemoryRegionCache pin = {};
    TLBSection *slot;

    /* Re-translate the original range in the source view. In particular
     * an IOMMU's target section alone cannot authorize direct PA hits. */
    if (!s->fv || s->fv != address_space_to_flatview(as) ||
        (cache->slots[0].pin.fv && cache->slots[0].pin.fv != s->fv) ||
        int128_gethi(s->size) || len > INT64_MAX || len > SIZE_MAX ||
        off >= len || xlat != s->offset_within_region + off ||
        ((base | len | s->offset_within_region) & ~TARGET_PAGE_MASK) ||
        !mr->ram_block || memory_region_is_ram_device(mr) || mr->rom_device ||
        mr->subpage || memory_region_is_iommu(mr) ||
        memory_region_is_protected(mr) || memory_region_has_guest_memfd(mr) ||
        memory_region_has_ram_discard_manager(mr) ||
        qemu_ram_get_used_length(mr->ram_block) !=
        qemu_ram_get_max_length(mr->ram_block)) {
        return NULL;
    }
    if (address_space_cache_init(&pin, as, base, len, false) != (int64_t)len ||
        !pin.ptr || pin.fv != s->fv || !MemoryRegionSection_eq(&pin.mrs, s) ||
        (uintptr_t)pin.ptr + off != host) {
        address_space_cache_destroy(&pin);
        return NULL;
    }
    slot = &cache->slots[cache->next];
    address_space_cache_destroy(&slot->pin);
    slot->pin = pin;
    slot->section = s;
    slot->ram_base = ram - off;
    cache->dispatch = pin.fv->dispatch;
    cache->next ^= 1;
    return slot;
}

static inline size_t tlb_n_entries(CPUTLBDescFast *fast)
{
    return (fast->mask >> CPU_TLB_ENTRY_BITS) + 1;
}

static inline size_t sizeof_tlb(CPUTLBDescFast *fast)
{
    return fast->mask + (1 << CPU_TLB_ENTRY_BITS);
}

static inline uint64_t tlb_read_idx(const CPUTLBEntry *entry,
                                    MMUAccessType access_type)
{
    /* Do not rearrange the CPUTLBEntry structure members. */
    QEMU_BUILD_BUG_ON(offsetof(CPUTLBEntry, addr_read) !=
                      MMU_DATA_LOAD * sizeof(uintptr_t));
    QEMU_BUILD_BUG_ON(offsetof(CPUTLBEntry, addr_write) !=
                      MMU_DATA_STORE * sizeof(uintptr_t));
    QEMU_BUILD_BUG_ON(offsetof(CPUTLBEntry, addr_code) !=
                      MMU_INST_FETCH * sizeof(uintptr_t));

    const uintptr_t *ptr = &entry->addr_idx[access_type];
    /* ofs might correspond to .addr_write, so use qatomic_read */
    return qatomic_read(ptr);
}

static inline uint64_t tlb_addr_write(const CPUTLBEntry *entry)
{
    return tlb_read_idx(entry, MMU_DATA_STORE);
}

/* Find the TLB index corresponding to the mmu_idx + address pair.  */
static inline uintptr_t tlb_index(CPUState *cpu, uintptr_t mmu_idx,
                                  vaddr addr)
{
    uintptr_t size_mask = cpu_tlb_fast(cpu, mmu_idx)->mask >> CPU_TLB_ENTRY_BITS;

    return (addr >> TARGET_PAGE_BITS) & size_mask;
}

/* Find the TLB entry corresponding to the mmu_idx + address pair.  */
static inline CPUTLBEntry *tlb_entry(CPUState *cpu, uintptr_t mmu_idx,
                                     vaddr addr)
{
    return &cpu_tlb_fast(cpu, mmu_idx)->table[tlb_index(cpu, mmu_idx, addr)];
}

static void tlb_window_reset(CPUTLBDesc *desc, int64_t ns,
                             size_t max_entries)
{
    desc->window_begin_ns = ns;
    desc->window_max_entries = max_entries;
}

static inline void tb_jmp_cache_clear_pages(CPUState *cpu, vaddr page_addr,
                                            vaddr npages)
{
    CPUJumpCache *jc = cpu->tb_jmp_cache;
    int i, i0;

    if (unlikely(!jc)) {
        return;
    }

    /*
     * vphone-linux: mark the page's entries stale (an older generation)
     * rather than emptying them. tb_lookup() rechecks a stale entry against
     * the current mapping, one TLB lookup, where an empty slot went to the
     * TB hash table (that lookup plus a hash and a table walk); an iOS
     * guest flushes single pages often enough that 5-11% of its lookups
     * found their slot emptied. Called on @cpu itself, like the generation.
     */
    tb_jmp_cache_ras_stale(jc);
    for (vaddr n = 0; n < npages; n++, page_addr += TARGET_PAGE_SIZE) {
        i0 = tb_jmp_cache_hash_page(page_addr);
        /* A new generation of the page's bucket (tb-jmp-cache.h). */
        if (unlikely(++jc->bgen[i0 >> TB_JMP_BUCKET_SHIFT] == 0)) {
            /* Wrapped: an entry of the bucket could pass for current again. */
            for (i = 0; i < TB_JMP_PAGE_SIZE; i++) {
                qatomic_set(&jc->array[i0 + i].tb, NULL);
            }
        }
    }
}

/**
 * tlb_mmu_resize_locked() - perform TLB resize bookkeeping; resize if necessary
 * @desc: The CPUTLBDesc portion of the TLB
 * @fast: The CPUTLBDescFast portion of the same TLB
 *
 * Called with tlb_lock_held.
 *
 * The normal policy has two main constraints: (1) we resize on a TLB
 * flush (apart from sustained conflicts on 16 KiB guests), so we do not
 * control its timing; (2) we don't have access to the guest's
 * future scheduling decisions, and therefore have to decide the magnitude of
 * the resize based on past observations.
 *
 * In general, a memory-hungry process can benefit greatly from an appropriately
 * sized TLB, since a guest TLB miss is very expensive. This doesn't mean that
 * we just have to make the TLB as large as possible; while an oversized TLB
 * results in minimal TLB miss rates, it also takes longer to be flushed
 * (flushes can be _very_ frequent), and the reduced locality can also hurt
 * performance.
 *
 * To achieve near-optimal performance for all kinds of workloads, we:
 *
 * 1. Aggressively increase the size of the TLB when the use rate of the
 * TLB being flushed is high, since it is likely that in the near future this
 * memory-hungry process will execute again, and its memory hungriness will
 * probably be similar.
 *
 * 2. Slowly reduce the size of the TLB as the use rate declines over a
 * reasonably large time window. The rationale is that if in such a time window
 * we have not observed a high TLB use rate, it is likely that we won't observe
 * it in the near future. In that case, once a time window expires we downsize
 * the TLB to match the maximum use rate observed in the window.
 *
 * 3. Try to keep the maximum use rate in a time window in the 30-70% range,
 * since in that range performance is likely near-optimal. Recall that the TLB
 * is direct mapped, so we want the use rate to be low (or at least not too
 * high), since otherwise we are likely to have a significant amount of
 * conflict misses.
 */
static unsigned tlb_min_bits(void)
{
    static __thread int bits = -1;

    if (unlikely(bits < 0)) {
        const char *e = getenv("FASTQVM_TLB_MIN_BITS");
        if (!e || !*e) {
            bits = vphone_tcg_defaults() ? 10 : CPU_TLB_DYN_MIN_BITS;
        } else {
            long v = strtol(e, NULL, 0);
            if (v <= 0) {
                bits = CPU_TLB_DYN_MIN_BITS;
            } else if (v < CPU_TLB_DYN_MIN_BITS) {
                bits = CPU_TLB_DYN_MIN_BITS;
            } else if (v > CPU_TLB_DYN_MAX_BITS) {
                bits = CPU_TLB_DYN_MAX_BITS;
            } else {
                bits = (int)v;
            }
        }
    }
    return (unsigned)bits;
}

static unsigned tlb_default_bits(void)
{
    unsigned min_b = tlb_min_bits();
    return min_b > CPU_TLB_DYN_DEFAULT_BITS ? min_b : CPU_TLB_DYN_DEFAULT_BITS;
}

static void tlb_mmu_resize_locked(CPUTLBDesc *desc, CPUTLBDescFast *fast,
                                  int64_t now)
{
    size_t min_size = (size_t)1 << tlb_min_bits();
    size_t old_size = tlb_n_entries(fast);
    size_t rate;
    size_t new_size = old_size;
    int64_t window_len_ms = 100;
    int64_t window_len_ns = window_len_ms * 1000 * 1000;
    bool window_expired = now > desc->window_begin_ns + window_len_ns;

    if (desc->n_used_entries > desc->window_max_entries) {
        desc->window_max_entries = desc->n_used_entries;
    }
    /* Sparse conflict workloads can have low occupancy even after
     * thousands of replacements. Hold the size for one more window. */
    if (fast->ram_cache && desc->vindex >= old_size) {
        desc->window_max_entries = MAX(desc->window_max_entries, old_size / 2);
    }
    rate = desc->window_max_entries * 100 / old_size;

    if (rate > 70) {
        new_size = MIN(old_size << 1, 1 << CPU_TLB_DYN_MAX_BITS);
    } else if (rate < 30 && window_expired) {
        size_t ceil = pow2ceil(desc->window_max_entries);
        size_t expected_rate = desc->window_max_entries * 100 / ceil;

        /*
         * Avoid undersizing when the max number of entries seen is just below
         * a pow2. For instance, if max_entries == 1025, the expected use rate
         * would be 1025/2048==50%. However, if max_entries == 1023, we'd get
         * 1023/1024==99.9% use rate, so we'd likely end up doubling the size
         * later. Thus, make sure that the expected use rate remains below 70%.
         * (and since we double the size, that means the lowest rate we'd
         * expect to get is 35%, which is still in the 30-70% range where
         * we consider that the size is appropriate.)
         */
        if (expected_rate > 70) {
            ceil *= 2;
        }
        new_size = MAX(ceil, min_size);
    }

    if (new_size < min_size) {
        new_size = min_size;
    }

    if (new_size == old_size) {
        if (window_expired) {
            tlb_window_reset(desc, now, desc->n_used_entries);
        }
        return;
    }

    g_free(fast->table);
    g_free(desc->fulltlb);

    desc->filled_count = UINT_MAX;
    tlb_window_reset(desc, now, 0);
    /* desc->n_used_entries is cleared by the caller */
    fast->mask = (new_size - 1) << CPU_TLB_ENTRY_BITS;
    fast->table = g_try_new(CPUTLBEntry, new_size);
    desc->fulltlb = g_try_new(CPUTLBEntryFull, new_size);

    /*
     * If the allocations fail, try smaller sizes. We just freed some
     * memory, so going back to half of new_size has a good chance of working.
     * Increased memory pressure elsewhere in the system might cause the
     * allocations to fail though, so we progressively reduce the allocation
     * size, aborting if we cannot even allocate the smallest TLB we support.
     */
    while (fast->table == NULL || desc->fulltlb == NULL) {
        if (new_size == (1 << CPU_TLB_DYN_MIN_BITS)) {
            error_report("%s: %s", __func__, strerror(errno));
            abort();
        }
        new_size = MAX(new_size >> 1, 1 << CPU_TLB_DYN_MIN_BITS);
        fast->mask = (new_size - 1) << CPU_TLB_ENTRY_BITS;

        g_free(fast->table);
        g_free(desc->fulltlb);
        fast->table = g_try_new(CPUTLBEntry, new_size);
        desc->fulltlb = g_try_new(CPUTLBEntryFull, new_size);
    }
}

/* Record only empty-to-occupied transitions. Page invalidations may
 * leave duplicates, but never remove an index from this conservative
 * list. Replacements keep the same index, including victim swaps. */
static inline void tlb_record_fill(CPUTLBDesc *desc, unsigned int index)
{
    unsigned int count = desc->filled_count;

    if (count < ARRAY_SIZE(desc->filled)) {
        desc->filled[count] = index;
        desc->filled_count = count + 1;
    } else if (count == ARRAY_SIZE(desc->filled)) {
        desc->filled_count = UINT_MAX;
    }
}

static void tlb_mmu_flush_locked(CPUTLBDesc *desc, CPUTLBDescFast *fast)
{
    bool clear_vtable = desc->vindex != 0 || desc->filled_count == UINT_MAX;

    sinapis_shadow_invalidate(fast);
    physmap_invalidate(fast);
    desc->n_used_entries = 0;
    desc->large_page_addr = -1;
    desc->large_page_mask = -1;
    desc->vindex = 0;
    memset(desc->split_hits, 0, sizeof(desc->split_hits));
    if (desc->filled_count == UINT_MAX) {
        memset(fast->table, -1, sizeof_tlb(fast));
    } else {
        for (unsigned int i = 0; i < desc->filled_count; i++) {
            memset(&fast->table[desc->filled[i]], -1, sizeof(CPUTLBEntry));
        }
    }
    desc->filled_count = 0;
    if (clear_vtable) {
        memset(desc->vtable, -1, sizeof(desc->vtable));
    }
}

static void tlb_flush_one_mmuidx_locked(CPUState *cpu, int mmu_idx,
                                        int64_t now)
{
    CPUTLBDesc *desc = &cpu->neg.tlb.d[mmu_idx];
    CPUTLBDescFast *fast = cpu_tlb_fast(cpu, mmu_idx);

    tlb_mmu_resize_locked(desc, fast, now);
    tlb_mmu_flush_locked(desc, fast);
    /* A page/range flush may also have escalated to a full flush. */
    cpu->neg.tlb.c.dirty &= ~((MMUIdxMap)1 << mmu_idx);
}

static void tlb_mmu_init(CPUTLBDesc *desc, CPUTLBDescFast *fast, int64_t now)
{
    size_t n_entries = (size_t)1 << tlb_default_bits();

    tlb_window_reset(desc, now, 0);
    desc->n_used_entries = 0;
    fast->mask = (n_entries - 1) << CPU_TLB_ENTRY_BITS;
    fast->table = g_new(CPUTLBEntry, n_entries);
    desc->fulltlb = g_new(CPUTLBEntryFull, n_entries);
#ifdef SINAPIS_SHADOW_INLINE
    /* Initialize even dormant MMU modes. Zero is a valid guest page. */
    fast->shadow_lines = UINT64_MAX;
    memset(fast->shadow_write_tag, -1, sizeof(fast->shadow_write_tag));
#endif
    desc->filled_count = UINT_MAX;
    tlb_mmu_flush_locked(desc, fast);
}

static inline void tlb_n_used_entries_inc(CPUState *cpu, uintptr_t mmu_idx)
{
    cpu->neg.tlb.d[mmu_idx].n_used_entries++;
}

static inline void tlb_n_used_entries_dec(CPUState *cpu, uintptr_t mmu_idx)
{
    cpu->neg.tlb.d[mmu_idx].n_used_entries--;
}

/*
 * Per-ASID SoftMMU TLB banking for a single EL0 mmu_idx (e.g. ARMMMUIdx_E10_0).
 * Controlled by FASTQVM_ASID_TLB_BANKS=0|4|8|16 (default 8 on vphone TCG).
 * All slot mutations and live<->dormant swaps hold cpu->neg.tlb.c.lock so
 * cross-vCPU tlb_reset_dirty() sees a consistent snapshot.
 */
#define CPU_TLB_ASID_MAX_BANKS      16
#define CPU_TLB_ASID_NONE           UINT32_MAX
#define CPU_TLB_ASID_PENDING_JC_MAX 16

typedef struct CPUTLBAsidSlot {
    uint32_t asid;
    uint32_t lru_tick;
    bool valid;
    bool dirty;
    CPUTLBDesc desc;
    uintptr_t mask;
    CPUTLBEntry *table;
} CPUTLBAsidSlot;

typedef struct CPUTLBAsidState {
    int banked_idx;
    uint32_t active_asid;
    uint32_t lru_clock;
    unsigned nbanks;
    size_t hits;
    size_t misses;
    size_t evicts;
    size_t invals;
    size_t remote_elided;
    unsigned pending_jc_count;
    bool pending_jc_all;
    uint32_t pending_jc_asids[CPU_TLB_ASID_PENDING_JC_MAX];
    CPUTLBAsidSlot slots[CPU_TLB_ASID_MAX_BANKS];
} CPUTLBAsidState;

static void tlb_asid_queue_jc_inval_locked(CPUTLBAsidState *st, uint32_t asid)
{
    if (st->pending_jc_all) {
        return;
    }
    for (unsigned i = 0; i < st->pending_jc_count; i++) {
        if (st->pending_jc_asids[i] == asid) {
            return;
        }
    }
    if (st->pending_jc_count < CPU_TLB_ASID_PENDING_JC_MAX) {
        st->pending_jc_asids[st->pending_jc_count++] = asid;
    } else {
        st->pending_jc_all = true;
    }
}

static unsigned tlb_asid_nbanks(void)
{
    static __thread int nbanks = -1;

    if (unlikely(nbanks < 0)) {
        const char *e = getenv("FASTQVM_ASID_TLB_BANKS");
        if (!e || !*e) {
            nbanks = vphone_tcg_defaults() ? 8 : 0;
        } else {
            long v = strtol(e, NULL, 0);
            if (v < 2) {
                nbanks = 0;
            } else if (v > CPU_TLB_ASID_MAX_BANKS) {
                nbanks = CPU_TLB_ASID_MAX_BANKS;
            } else {
                nbanks = (int)v;
            }
        }
    }
    return (unsigned)nbanks;
}

static void tlb_asid_slot_init(CPUTLBAsidSlot *slot, int64_t now)
{
    size_t n_entries = (size_t)1 << tlb_default_bits();

    slot->asid = CPU_TLB_ASID_NONE;
    slot->lru_tick = 0;
    slot->valid = false;
    slot->dirty = false;
    memset(&slot->desc, 0, sizeof(slot->desc));
    tlb_window_reset(&slot->desc, now, 0);
    slot->desc.large_page_addr = -1;
    slot->desc.large_page_mask = -1;
    slot->desc.filled_count = 0;
    slot->mask = (n_entries - 1) << CPU_TLB_ENTRY_BITS;
    slot->table = g_new(CPUTLBEntry, n_entries);
    slot->desc.fulltlb = g_new(CPUTLBEntryFull, n_entries);
    memset(slot->table, -1, n_entries * sizeof(CPUTLBEntry));
    memset(slot->desc.vtable, -1, sizeof(slot->desc.vtable));
}

static CPUTLBAsidState *tlb_asid_alloc(int banked_idx, unsigned nbanks)
{
    int64_t now = get_clock_realtime();
    CPUTLBAsidState *st = g_new0(CPUTLBAsidState, 1);

    st->banked_idx = banked_idx;
    st->active_asid = CPU_TLB_ASID_NONE;
    st->nbanks = nbanks;
    for (unsigned i = 0; i < nbanks; i++) {
        tlb_asid_slot_init(&st->slots[i], now);
    }
    return st;
}

static void tlb_asid_invalidate_all_dormant_locked(CPUTLBAsidState *st)
{
    st->active_asid = CPU_TLB_ASID_NONE;
    st->pending_jc_all = false;
    st->pending_jc_count = 0;
    for (unsigned i = 0; i < st->nbanks; i++) {
        CPUTLBAsidSlot *slot = &st->slots[i];
        if (slot->valid) {
            slot->valid = false;
            slot->asid = CPU_TLB_ASID_NONE;
            qatomic_set(&st->invals, st->invals + 1);
        }
    }
}

static void tlb_asid_swap_live_locked(CPUState *cpu, int idx,
                                      CPUTLBAsidSlot *slot)
{
    CPUTLBDesc *live_desc = &cpu->neg.tlb.d[idx];
    CPUTLBDescFast *live_fast = cpu_tlb_fast(cpu, idx);
    CPUTLBDesc tmp_desc = *live_desc;
    uintptr_t tmp_mask = live_fast->mask;
    CPUTLBEntry *tmp_table = live_fast->table;

    *live_desc = slot->desc;
    live_fast->mask = slot->mask;
    live_fast->table = slot->table;

    slot->desc = tmp_desc;
    slot->mask = tmp_mask;
    slot->table = tmp_table;
}

void tlb_asid_bank_counts(size_t *hits, size_t *misses,
                          size_t *evicts, size_t *invals)
{
    CPUState *cpu;
    size_t h = 0, m = 0, e = 0, inv = 0;

    RCU_READ_LOCK_GUARD();
    CPU_FOREACH(cpu) {
        CPUTLBAsidState *st = qatomic_load_acquire(&cpu->tlb_asid);
        if (st) {
            h += qatomic_read(&st->hits);
            m += qatomic_read(&st->misses);
            e += qatomic_read(&st->evicts);
            inv += qatomic_read(&st->invals);
        }
    }
    *hits = h;
    *misses = m;
    *evicts = e;
    *invals = inv;
}

static void tlb_asid_maybe_log_stats(void)
{
    static __thread int on = -1;
    static uint32_t last_sec;

    if (unlikely(on < 0)) {
        const char *e = getenv("FASTQVM_ASID_TLB_STATS");
        on = e && *e == '1';
    }
    if (!on) {
        return;
    }
    uint32_t now = (uint32_t)(get_clock_realtime() / 1000000000);
    uint32_t last = qatomic_read(&last_sec);
    if (now - last >= 10 && qatomic_cmpxchg(&last_sec, last, now) == last) {
        size_t hits, misses, evicts, invals, elided = 0;
        CPUState *c;
        tlb_asid_bank_counts(&hits, &misses, &evicts, &invals);
        RCU_READ_LOCK_GUARD();
        CPU_FOREACH(c) {
            CPUTLBAsidState *st = qatomic_load_acquire(&c->tlb_asid);
            if (st) {
                elided += qatomic_read(&st->remote_elided);
            }
        }
        size_t total = hits + misses;
        fprintf(stderr,
                "asidtlb hit=%zu miss=%zu (%.1f%%) evict=%zu inval=%zu remote_elided=%zu\n",
                hits, misses,
                total ? (double)hits * 100.0 / total : 0.0,
                evicts, invals, elided);
    }
}

void tlb_init(CPUState *cpu)
{
    int64_t now = get_clock_realtime();
    int i;
    CPUTLBRamCache *cache = vphone_tcg_defaults()
                            ? g_new0(CPUTLBRamCache, 1) : NULL;

    if (cache) {
#if HOST_LONG_BITS == 64 && !defined(CONFIG_PLUGIN)
        if (g_strcmp0(getenv("FASTQVM_LINEAR_PHYSMAP"), "0") &&
            g_strcmp0(getenv("QEMU_TLB_UNSYNCED"), "1")) {
            cache->main_ram = current_machine->ram;
        }
#endif
        cache->stats = !g_strcmp0(getenv("FASTQVM_PHYSMAP_STATS"), "1");
    }
    qemu_spin_init(&cpu->neg.tlb.c.lock);

    /* All tlbs are initialized flushed. */
    cpu->neg.tlb.c.dirty = 0;
    cpu->tlb_asid = NULL;
    cpu->tlb_ng_dirty = 0;

    for (i = 0; i < NB_MMU_MODES; i++) {
        CPUTLBDescFast *fast = cpu_tlb_fast(cpu, i);

        fast->ram_cache = cache;
        fast->linear_enabled = cache && cache->main_ram;
        fast->linear_seed = fast->seed_write = false;
        fast->linear = (CPUTLBLinearPhysmap) {};
        tlb_mmu_init(&cpu->neg.tlb.d[i], fast, now);
    }
}

void tlb_destroy(CPUState *cpu)
{
    int i;
    CPUTLBRamCache *cache = cpu_tlb_fast(cpu, 0)->ram_cache;

    if (cache) {
        if (cache->stats) {
            physmap_report(cpu, cache);
        }
        tlb_ram_clear(cache);
        g_free(cache);
    }
    qemu_spin_destroy(&cpu->neg.tlb.c.lock);
    if (cpu->tlb_asid) {
        CPUTLBAsidState *st = cpu->tlb_asid;
        for (unsigned s = 0; s < st->nbanks; s++) {
            g_free(st->slots[s].table);
            g_free(st->slots[s].desc.fulltlb);
        }
        g_free(st);
        cpu->tlb_asid = NULL;
    }
    for (i = 0; i < NB_MMU_MODES; i++) {
        CPUTLBDesc *desc = &cpu->neg.tlb.d[i];
        CPUTLBDescFast *fast = cpu_tlb_fast(cpu, i);

        g_free(fast->table);
        g_free(desc->fulltlb);
    }
}

/* Non-barrier modes queue the original callbacks directly. */
static void flush_all_helper(CPUState *src, run_on_cpu_func fn,
                             run_on_cpu_data d)
{
    CPUState *cpu;

    CPU_FOREACH(cpu) {
        if (cpu != src) {
            async_run_on_cpu(cpu, fn, d);
        }
    }
}

/*
 * Flush @asked's TLBs of @cpu, by @cpu. @asid >= 0: the flush only switches
 * the address space to ASID @asid, so the jump cache takes that address
 * space's generation (tcg_switch_jmp_cache()) instead of a new epoch.
 */
static void tlb_flush_mmuidx_work(CPUState *cpu, MMUIdxMap asked, int64_t asid)
{
    MMUIdxMap work, to_clean;
    CPUTLBAsidState *st = cpu->tlb_asid;

    assert_cpu_is_self(cpu);

    tlb_debug("mmu_idx:0x%04" PRIx32 "\n", asked);

    qemu_spin_lock(&cpu->neg.tlb.c.lock);

    if (st && st->banked_idx >= 0 &&
        (asked & ((MMUIdxMap)1 << st->banked_idx))) {
        tlb_asid_invalidate_all_dormant_locked(st);
    }

    to_clean = asked & cpu->neg.tlb.c.dirty;
    int64_t now = to_clean ? get_clock_realtime() : 0;

    for (work = to_clean; work != 0; work &= work - 1) {
        int mmu_idx = ctz32(work);
        tlb_flush_one_mmuidx_locked(cpu, mmu_idx, now);
    }
    cpu->tlb_ng_dirty &= ~asked;

    qemu_spin_unlock(&cpu->neg.tlb.c.lock);

    if (asid >= 0) {
        tcg_switch_jmp_cache(cpu, asid);
    } else {
        tcg_stale_jmp_cache(cpu);
    }

    if (to_clean == ALL_MMUIDX_BITS) {
        qatomic_set(&cpu->neg.tlb.c.full_flush_count,
                    cpu->neg.tlb.c.full_flush_count + 1);
    } else {
        qatomic_set(&cpu->neg.tlb.c.part_flush_count,
                    cpu->neg.tlb.c.part_flush_count + ctpop32(to_clean));
        if (to_clean != asked) {
            qatomic_set(&cpu->neg.tlb.c.elide_flush_count,
                        cpu->neg.tlb.c.elide_flush_count +
                        ctpop32(asked & ~to_clean));
        }
    }
}

static void tlb_flush_by_mmuidx_async_work(CPUState *cpu, run_on_cpu_data data)
{
    tlb_flush_mmuidx_work(cpu, data.host_int, -1);
}

/*
 * vphone-linux: tlb_flush() for a change of address space alone, to ASID
 * @asid (tb-jmp-cache.h). Keep @keep (global-only EL1 modes), swap @bankable
 * (EL0 mode) via per-ASID SoftMMU TLB banks when enabled, flush any remaining
 * non-@keep modes, and always switch the jump-cache generation.
 */
void tlb_flush_asid_switch(CPUState *cpu, uint32_t asid,
                           MMUIdxMap keep, MMUIdxMap bankable)
{
    unsigned nbanks;
    int banked_idx;
    CPUTLBAsidState *st;
    CPUTLBAsidState *new_st = NULL;
    MMUIdxMap banked_bit, non_banked, to_clean, work;
    bool flushed_banked = false;

    assert_cpu_is_self(cpu);
#ifdef SINAPIS_SHADOW_INLINE
    /* The global-only TTBR1 optimisation does not extend to the alias. */
    for (int i = 0; i < NB_MMU_MODES; i++) {
        sinapis_shadow_invalidate(cpu_tlb_fast(cpu, i));
    }
#endif

    nbanks = tlb_asid_nbanks();
    if (!nbanks || !bankable || !is_power_of_2(bankable)) {
        tlb_flush_mmuidx_work(cpu, ALL_MMUIDX_BITS & ~keep, asid);
        return;
    }

    banked_idx = ctz32(bankable);
    st = cpu->tlb_asid;
    if (unlikely(!st)) {
        new_st = tlb_asid_alloc(banked_idx, nbanks);
    } else if (unlikely(st->banked_idx != banked_idx)) {
        tlb_flush_mmuidx_work(cpu, ALL_MMUIDX_BITS & ~keep, asid);
        return;
    }

    banked_bit = (MMUIdxMap)1 << banked_idx;
    non_banked = (ALL_MMUIDX_BITS & ~keep) & ~banked_bit;

    qemu_spin_lock(&cpu->neg.tlb.c.lock);
    if (unlikely(new_st)) {
        qatomic_store_release(&cpu->tlb_asid, new_st);
        st = new_st;
    }

    bool live_dirty = (cpu->neg.tlb.c.dirty & banked_bit) != 0;
    int64_t now = 0;

    if (st->active_asid == asid) {
        /*
         * Same ASID written again (e.g. TTBR0 BADDR changed without ASID
         * change): flush live table conservatively.
         */
        if (live_dirty) {
            now = get_clock_realtime();
            tlb_flush_one_mmuidx_locked(cpu, banked_idx, now);
            flushed_banked = true;
        }
        for (unsigned i = 0; i < st->nbanks; i++) {
            if (st->slots[i].valid && st->slots[i].asid == asid) {
                st->slots[i].valid = false;
                st->slots[i].asid = CPU_TLB_ASID_NONE;
                qatomic_set(&st->invals, st->invals + 1);
            }
        }
    } else {
        int hit = -1;
        for (unsigned i = 0; i < st->nbanks; i++) {
            if (st->slots[i].valid && st->slots[i].asid == asid) {
                hit = (int)i;
                break;
            }
        }

        if (hit >= 0) {
            /* Bank hit: O(1) swap, no memset, no tlb_mmu_resize_locked. */
            CPUTLBAsidSlot *slot = &st->slots[hit];
            uint32_t old_asid = st->active_asid;
            bool hit_dirty = slot->dirty;

            qatomic_set(&st->hits, st->hits + 1);
            tlb_asid_swap_live_locked(cpu, banked_idx, slot);
            if (old_asid != CPU_TLB_ASID_NONE && live_dirty) {
                slot->asid = old_asid;
                slot->valid = true;
                slot->dirty = true;
                slot->lru_tick = ++st->lru_clock;
            } else {
                slot->asid = CPU_TLB_ASID_NONE;
                slot->valid = false;
                slot->dirty = live_dirty;
                slot->lru_tick = 0;
            }
            if (hit_dirty) {
                cpu->neg.tlb.c.dirty |= banked_bit;
            } else {
                cpu->neg.tlb.c.dirty &= ~banked_bit;
            }
            st->active_asid = asid;
        } else {
            /* Bank miss. */
            uint32_t old_asid = st->active_asid;

            qatomic_set(&st->misses, st->misses + 1);
            if (old_asid == CPU_TLB_ASID_NONE || !live_dirty) {
                /* Nothing worth saving in live; flush in place if dirty. */
                if (live_dirty) {
                    now = get_clock_realtime();
                    tlb_flush_one_mmuidx_locked(cpu, banked_idx, now);
                    flushed_banked = true;
                }
                st->active_asid = asid;
            } else {
                /* Pick victim: invalid+clean > invalid > LRU valid. */
                unsigned vic = 0;
                int found = -1;

                for (unsigned i = 0; i < st->nbanks; i++) {
                    if (!st->slots[i].valid && !st->slots[i].dirty) {
                        found = (int)i;
                        break;
                    }
                }
                if (found < 0) {
                    for (unsigned i = 0; i < st->nbanks; i++) {
                        if (!st->slots[i].valid) {
                            found = (int)i;
                            break;
                        }
                    }
                }
                if (found >= 0) {
                    vic = (unsigned)found;
                } else {
                    uint32_t max_age = 0;
                    for (unsigned i = 0; i < st->nbanks; i++) {
                        uint32_t age = st->lru_clock - st->slots[i].lru_tick;
                        if (i == 0 || age > max_age) {
                            max_age = age;
                            vic = i;
                        }
                    }
                    qatomic_set(&st->evicts, st->evicts + 1);
                }

                CPUTLBAsidSlot *slot = &st->slots[vic];
                bool vic_dirty = slot->dirty;

                tlb_asid_swap_live_locked(cpu, banked_idx, slot);
                slot->asid = old_asid;
                slot->valid = true;
                slot->dirty = true;
                slot->lru_tick = ++st->lru_clock;

                if (vic_dirty) {
                    now = get_clock_realtime();
                    tlb_flush_one_mmuidx_locked(cpu, banked_idx, now);
                    flushed_banked = true;
                } else {
                    cpu->neg.tlb.c.dirty &= ~banked_bit;
                }
                st->active_asid = asid;
            }
        }
    }

    to_clean = non_banked & cpu->neg.tlb.c.dirty;
    if (to_clean && !now) {
        now = get_clock_realtime();
    }
    for (work = to_clean; work != 0; work &= work - 1) {
        int mmu_idx = ctz32(work);
        tlb_flush_one_mmuidx_locked(cpu, mmu_idx, now);
    }
    cpu->tlb_ng_dirty &= ~non_banked;

    bool drain_jc_all = st->pending_jc_all;
    unsigned drain_jc_count = st->pending_jc_count;
    uint32_t drain_jc_asids[CPU_TLB_ASID_PENDING_JC_MAX];
    if (unlikely(drain_jc_all || drain_jc_count > 0)) {
        if (!drain_jc_all) {
            memcpy(drain_jc_asids, st->pending_jc_asids,
                   drain_jc_count * sizeof(drain_jc_asids[0]));
        }
        st->pending_jc_all = false;
        st->pending_jc_count = 0;
    }

    qemu_spin_unlock(&cpu->neg.tlb.c.lock);

    if (unlikely(drain_jc_all)) {
        tcg_stale_jmp_cache(cpu);
    } else if (unlikely(drain_jc_count > 0)) {
        for (unsigned i = 0; i < drain_jc_count; i++) {
            tcg_inval_jmp_cache_asid(cpu, drain_jc_asids[i]);
        }
    }

    tcg_switch_jmp_cache(cpu, asid);

    MMUIdxMap asked_non_keep = ALL_MMUIDX_BITS & ~keep;
    MMUIdxMap cleaned = to_clean | (flushed_banked ? banked_bit : 0);
    if (cleaned == ALL_MMUIDX_BITS) {
        qatomic_set(&cpu->neg.tlb.c.full_flush_count,
                    cpu->neg.tlb.c.full_flush_count + 1);
    } else {
        qatomic_set(&cpu->neg.tlb.c.part_flush_count,
                    cpu->neg.tlb.c.part_flush_count + ctpop32(cleaned));
        if (cleaned != asked_non_keep) {
            qatomic_set(&cpu->neg.tlb.c.elide_flush_count,
                        cpu->neg.tlb.c.elide_flush_count +
                        ctpop32(asked_non_keep & ~cleaned));
        }
    }
    tlb_asid_maybe_log_stats();
}

void tlb_flush_by_mmuidx(CPUState *cpu, MMUIdxMap idxmap)
{
    tlb_debug("mmu_idx: 0x%" PRIx32 "\n", idxmap);

    assert_cpu_is_self(cpu);

    tlb_flush_by_mmuidx_async_work(cpu, RUN_ON_CPU_HOST_INT(idxmap));
}

void tlb_flush(CPUState *cpu)
{
    tlb_flush_by_mmuidx(cpu, ALL_MMUIDX_BITS);
}

/*
 * vphone-linux: how a broadcast TLB flush (the ARM TLBI ...IS family) synchronizes, by
 * QEMU_TLB_UNSYNCED:
 *   0           QEMU's: the source CPU's part runs in an exclusive section, which stops every
 *               vCPU, so no CPU runs past the flush with a stale entry;
 *   1           every part is ordinary queued work: no stop, but another vCPU may use a stale
 *               entry for the moment its part waits in its queue;
 *   2           a barrier: the other parts are queued, the source flushes at once and then waits
 *               until every other part ran (running its own queued work meanwhile, so two
 *               flushing CPUs cannot wait on each other), with no global stop. Where a part has
 *               not run after VPHONE_TLB_BARRIER_US (default 1000), or an exclusive section is
 *               pending (which the wait would deadlock against), it falls back on mode 0's
 *               exclusive section, so a CPU never runs guest code past the flush unflushed.
 * XNU broadcasts TLB invalidations so often that the exclusive sections of mode 0 serialize the
 * vCPUs.
 */
static int tlb_flush_mode(void)
{
    static __thread int mode = -1;

    if (mode < 0) {
        const char *v = getenv("QEMU_TLB_UNSYNCED");
        /* Never opt into the unbarriered mode without an explicit request. */
        mode = !v || !*v ? (vphone_tcg_defaults() ? 2 : 0) :
               !strcmp(v, "2") ? 2 : !strcmp(v, "1") ? 1 : 0;
    }
    return mode;
}

typedef struct {
    vaddr addr;
    vaddr len;
    MMUIdxMap idxmap;
    MMUIdxMap ng_idxmap;
    uint32_t asid;
    unsigned bits;
} TLBFlushRangeData;

typedef void (*TLBFlushFunc)(CPUState *cpu, TLBFlushRangeData data);

/*
 * vphone-linux: @counted[i] is set while vCPU i's part is counted in @pending. A part queued on a
 * vCPU that is not running guest code is not waited for (tlb_barrier_queue()): such a vCPU runs its
 * queued work before it runs guest code again. Whoever clears the flag first (the source, or the
 * part as it runs) takes the part out of @pending.
 */
#define TLB_BARRIER_CPUS 64
typedef struct TLBFlushBarrier {
    int pending;
    int refs;
    uint8_t counted[TLB_BARRIER_CPUS];
    /* All CPUs receive the same immutable payload. The source and every
     * queued callback hold references, even when not counted in pending. */
    TLBFlushFunc fn;
    TLBFlushRangeData data;
} TLBFlushBarrier;

static void tlb_barrier_unref(TLBFlushBarrier *b)
{
    if (qatomic_fetch_dec(&b->refs) == 1) {
        g_free(b);
    }
}

static void tlb_barrier_work(CPUState *cpu, run_on_cpu_data d)
{
    TLBFlushBarrier *b = d.host_ptr;

    b->fn(cpu, b->data);
    if ((unsigned)cpu->cpu_index >= TLB_BARRIER_CPUS ||
        qatomic_xchg(&b->counted[cpu->cpu_index], 0)) {
        qatomic_dec(&b->pending);
    }
    tlb_barrier_unref(b);
}

static void tlb_barrier_queue(TLBFlushBarrier *b, CPUState **targets,
                              unsigned count, bool first)
{
    if (first) {
        /* No worker can see the counters until the first enqueue. */
        b->pending = count;
        b->refs = count + 1;
    } else {
        qatomic_add(&b->pending, count);
        qatomic_add(&b->refs, count);
    }
    for (unsigned i = 0; i < count; i++) {
        unsigned index = targets[i]->cpu_index;
        if (index < TLB_BARRIER_CPUS) {
            qatomic_set(&b->counted[index], 1);
        }
        async_run_on_cpu(targets[i], tlb_barrier_work, RUN_ON_CPU_HOST_PTR(b));
    }
    /* All exit requests precede this fence. For each target it pairs with
     * cpu_exec_start(): we see it running or it must service its queue. */
    smp_mb();
    unsigned idle = 0;
    for (unsigned i = 0; i < count; i++) {
        unsigned index = targets[i]->cpu_index;
        if (index < TLB_BARRIER_CPUS && !qatomic_read(&targets[i]->running)) {
            idle += qatomic_xchg(&b->counted[index], 0);
        }
    }
    if (idle) {
        qatomic_sub(&b->pending, idle);
    }
}

/*
 * diag/tunable for mode 2: the barrier's wait limit (VPHONE_TLB_BARRIER_US, default 1000) and
 * how its waits ended (VPHONE_TLB_BARRIER_STATS=1: every 10 s on stderr).
 */
static uint64_t tbw_done, tbw_timeout, tbw_excl, tbw_work;
static int64_t tbw_last;

static int64_t tlb_barrier_limit_ns(void)
{
    static __thread int64_t ns = -1;

    if (ns < 0) {
        const char *e = getenv("VPHONE_TLB_BARRIER_US");
        ns = (e && *e ? strtoll(e, NULL, 0) : 1000) * 1000;
    }
    return ns;
}

static void tlb_barrier_note(uint64_t *what)
{
    static __thread int on = -1;

    if (on < 0) {
        const char *e = getenv("VPHONE_TLB_BARRIER_STATS");
        on = e && *e == '1';
    }
    if (!on) {
        return;
    }
    qatomic_inc(what);
    int64_t now = get_clock_realtime() / 1000000000;
    int64_t last = qatomic_read(&tbw_last);
    if (now >= last + 10 && qatomic_cmpxchg(&tbw_last, last, now) == last) {
        fprintf(stderr, "barrierstat done=%" PRIu64 " timeout=%" PRIu64 " exclusive=%" PRIu64
                " exclusive_work=%" PRIu64 "\n", qatomic_read(&tbw_done),
                qatomic_read(&tbw_timeout), qatomic_read(&tbw_excl), qatomic_read(&tbw_work));
    }
}

/* The exclusive section a barrier falls back on: it does nothing but stop every vCPU. */
static void tlb_barrier_fallback(CPUState *cpu, run_on_cpu_data d)
{
}

typedef bool (*TLBRemoteElideFunc)(CPUState *dst, const TLBFlushRangeData *d);

static bool tlb_asid_try_remote_elide_asid_cb(CPUState *dst,
                                              const TLBFlushRangeData *d);
static bool tlb_asid_try_remote_elide_range_cb(CPUState *dst,
                                               const TLBFlushRangeData *d);

static void tlb_barrier_broadcast_filtered(CPUState *src_cpu, TLBFlushFunc fn,
                                           TLBFlushRangeData data,
                                           TLBRemoteElideFunc elide_fn)
{
    TLBFlushBarrier *b = NULL;
    CPUState *dst, *targets[16];
    unsigned count = 0;
    bool first = true;

    CPU_FOREACH(dst) {
        if (dst != src_cpu) {
            if (elide_fn && elide_fn(dst, &data)) {
                continue;
            }
            if (!b) {
                b = g_new0(TLBFlushBarrier, 1);
                b->fn = fn;
                b->data = data;
            }
            targets[count++] = dst;
            if (count == ARRAY_SIZE(targets)) {
                tlb_barrier_queue(b, targets, count, first);
                count = 0;
                first = false;
            }
        }
    }
    if (count) {
        tlb_barrier_queue(b, targets, count, first);
    }
    fn(src_cpu, data);
    if (!b) {
        return;
    }
    if (qatomic_read(&b->pending) > 0) {
        int64_t deadline = get_clock() + tlb_barrier_limit_ns();
        while (qatomic_read(&b->pending) > 0) {
            if (cpu_exclusive_pending()) {
                tlb_barrier_note(&tbw_excl);
                break;
            }
            if (get_clock() > deadline) {
                tlb_barrier_note(&tbw_timeout);
                break;
            }
            if (!QSIMPLEQ_EMPTY_ATOMIC(&src_cpu->work_list) &&
                !process_queued_cpu_work_nonexclusive(src_cpu)) {
                tlb_barrier_note(&tbw_work);
                break;
            }
            cpu_relax();
        }
    }
    if (qatomic_load_acquire(&b->pending) == 0) {
        tlb_barrier_note(&tbw_done);
    } else {
        /* Stop all vCPUs; each must drain its queue before running again. */
        async_safe_run_on_cpu(src_cpu, tlb_barrier_fallback, RUN_ON_CPU_NULL);
    }
    tlb_barrier_unref(b);
}

static void tlb_barrier_broadcast(CPUState *src_cpu, TLBFlushFunc fn,
                                  TLBFlushRangeData data)
{
    tlb_barrier_broadcast_filtered(src_cpu, fn, data, NULL);
}

static void tlb_flush_on_src(CPUState *src_cpu, run_on_cpu_func fn,
                             run_on_cpu_data data)
{
    if (tlb_flush_mode() == 1) {
        async_run_on_cpu(src_cpu, fn, data);
    } else {
        async_safe_run_on_cpu(src_cpu, fn, data);
    }
}

static void tlb_barrier_mmuidx(CPUState *cpu, TLBFlushRangeData d)
{
    tlb_flush_mmuidx_work(cpu, d.idxmap, -1);
}

void tlb_flush_by_mmuidx_all_cpus_synced(CPUState *src_cpu, MMUIdxMap idxmap)
{
    const run_on_cpu_func fn = tlb_flush_by_mmuidx_async_work;

    tlb_debug("mmu_idx: 0x%"PRIx32"\n", idxmap);

    if (tlb_flush_mode() == 2) {
        tlb_barrier_broadcast(src_cpu, tlb_barrier_mmuidx,
                              (TLBFlushRangeData){ .idxmap = idxmap });
        return;
    }
    flush_all_helper(src_cpu, fn, RUN_ON_CPU_HOST_INT(idxmap));
    tlb_flush_on_src(src_cpu, fn, RUN_ON_CPU_HOST_INT(idxmap));
}

void tlb_flush_all_cpus_synced(CPUState *src_cpu)
{
    tlb_flush_by_mmuidx_all_cpus_synced(src_cpu, ALL_MMUIDX_BITS);
}

static void tlb_flush_asid_by_mmuidx_work(CPUState *cpu,
                                          MMUIdxMap asid_idxmap,
                                          MMUIdxMap ng_idxmap,
                                          uint32_t asid)
{
    CPUTLBAsidState *st = cpu->tlb_asid;
    MMUIdxMap requested = asid_idxmap | ng_idxmap;
    MMUIdxMap to_flush, to_clean, work;
    bool precise_asid_only = false;

    assert_cpu_is_self(cpu);

    qemu_spin_lock(&cpu->neg.tlb.c.lock);

    to_flush = ng_idxmap & cpu->tlb_ng_dirty;
    if (st && st->banked_idx >= 0) {
        MMUIdxMap banked_bit = (MMUIdxMap)1 << st->banked_idx;
        if (asid_idxmap & banked_bit) {
            asid_idxmap &= ~banked_bit;
            bool active_known = st->active_asid != CPU_TLB_ASID_NONE;
            if (st->active_asid == asid || !active_known) {
                to_flush |= banked_bit;
                if (st->active_asid == asid) {
                    qatomic_set(&st->invals, st->invals + 1);
                }
            }
            for (unsigned i = 0; i < st->nbanks; i++) {
                CPUTLBAsidSlot *slot = &st->slots[i];
                if (slot->valid && slot->asid == asid) {
                    slot->valid = false;
                    slot->asid = CPU_TLB_ASID_NONE;
                    qatomic_set(&st->invals, st->invals + 1);
                }
            }
            if (active_known && asid_idxmap == 0 &&
                (to_flush & ~banked_bit) == 0) {
                precise_asid_only = true;
            }
        }
    }
    to_flush |= asid_idxmap;

    to_clean = to_flush & cpu->neg.tlb.c.dirty;
    int64_t now = to_clean ? get_clock_realtime() : 0;

    for (work = to_clean; work != 0; work &= work - 1) {
        int mmu_idx = ctz32(work);
        tlb_flush_one_mmuidx_locked(cpu, mmu_idx, now);
    }
    cpu->tlb_ng_dirty &= ~to_flush;

    qemu_spin_unlock(&cpu->neg.tlb.c.lock);

    if (precise_asid_only) {
        tcg_inval_jmp_cache_asid(cpu, asid);
    } else {
        tcg_stale_jmp_cache(cpu);
    }

    if (to_clean == ALL_MMUIDX_BITS) {
        qatomic_set(&cpu->neg.tlb.c.full_flush_count,
                    cpu->neg.tlb.c.full_flush_count + 1);
    } else {
        qatomic_set(&cpu->neg.tlb.c.part_flush_count,
                    cpu->neg.tlb.c.part_flush_count + ctpop32(to_clean));
        if (to_clean != requested) {
            qatomic_set(&cpu->neg.tlb.c.elide_flush_count,
                        cpu->neg.tlb.c.elide_flush_count +
                        ctpop32(requested & ~to_clean));
        }
    }
}

static void tlb_barrier_asid(CPUState *cpu, TLBFlushRangeData d)
{
    tlb_flush_asid_by_mmuidx_work(cpu, d.idxmap, d.ng_idxmap, d.asid);
}

static void tlb_flush_asid_async_1(CPUState *cpu, run_on_cpu_data data)
{
    TLBFlushRangeData *d = data.host_ptr;

    tlb_flush_asid_by_mmuidx_work(cpu, d->idxmap, d->ng_idxmap, d->asid);
    g_free(d);
}

void tlb_flush_asid_by_mmuidx(CPUState *cpu, MMUIdxMap asid_idxmap,
                              MMUIdxMap ng_idxmap, uint32_t asid)
{
    assert_cpu_is_self(cpu);
    tlb_flush_asid_by_mmuidx_work(cpu, asid_idxmap, ng_idxmap, asid);
}

void tlb_flush_asid_by_mmuidx_all_cpus_synced(CPUState *src_cpu,
                                              MMUIdxMap asid_idxmap,
                                              MMUIdxMap ng_idxmap,
                                              uint32_t asid)
{
    TLBFlushRangeData d = {
        .idxmap = asid_idxmap,
        .ng_idxmap = ng_idxmap,
        .asid = asid,
    };
    CPUState *dst_cpu;
    TLBFlushRangeData *p;

    if (tlb_flush_mode() == 2) {
        tlb_barrier_broadcast_filtered(src_cpu, tlb_barrier_asid, d,
                                       tlb_asid_try_remote_elide_asid_cb);
        return;
    }

    CPU_FOREACH(dst_cpu) {
        if (dst_cpu != src_cpu) {
            if (tlb_asid_try_remote_elide_asid_cb(dst_cpu, &d)) {
                continue;
            }
            p = g_memdup(&d, sizeof(d));
            async_run_on_cpu(dst_cpu, tlb_flush_asid_async_1,
                             RUN_ON_CPU_HOST_PTR(p));
        }
    }

    p = g_memdup(&d, sizeof(d));
    tlb_flush_on_src(src_cpu, tlb_flush_asid_async_1, RUN_ON_CPU_HOST_PTR(p));
}

static inline bool tlb_hit_page_mask_anyprot(CPUTLBEntry *tlb_entry,
                                             vaddr page, vaddr mask)
{
    page &= mask;
    mask &= TARGET_PAGE_MASK | TLB_INVALID_MASK;

    /* All three tags have the same page bits or are all ones. A page
     * is valid if any of the tags has its invalid bit clear. */
    return page == ((tlb_entry->addr_read & tlb_addr_write(tlb_entry) &
                     tlb_entry->addr_code) & mask);
}

static inline bool tlb_hit_page_anyprot(CPUTLBEntry *tlb_entry, vaddr page)
{
    return tlb_hit_page_mask_anyprot(tlb_entry, page, -1);
}

/**
 * tlb_entry_is_empty - return true if the entry is not in use
 * @te: pointer to CPUTLBEntry
 */
static inline bool tlb_entry_is_empty(const CPUTLBEntry *te)
{
    return te->addr_read == -1 && te->addr_write == -1 && te->addr_code == -1;
}

/* Run on the owning vCPU after leaving translated code. A fill can be
 * nested inside a page walk or split access holding a fulltlb pointer.
 * Queue only the index, never a pointer borrowed from a previous fill. */
static void tlb_grow_index(CPUState *cpu, int idx, size_t target)
{
    CPUTLBDescFast *f = cpu_tlb_fast(cpu, idx);
    CPUTLBDesc *d = &cpu->neg.tlb.d[idx];
    size_t size = tlb_n_entries(f);
    CPUTLBEntry *table, *old;
    CPUTLBEntryFull *full, *old_full;
    size_t used = 0;

    assert_cpu_is_self(cpu);
    if (target <= size || target > 8192 ||
        target > (1u << CPU_TLB_DYN_MAX_BITS)) {
        return;
    }
    table = g_try_new(CPUTLBEntry, target);
    full = g_try_new0(CPUTLBEntryFull, target);
    if (!table || !full) {
        g_free(table);
        g_free(full);
        return;
    }
    memset(table, -1, target * sizeof(*table));

    /* The remote dirty reset is the only other writer. Preserve the
     * fast tags and full metadata as a pair, including NOTDIRTY flags.
     * Power-of-two growth preserves the old index bits. Victims are fully
     * associative and still belong to the same MMU mode. */
    qemu_spin_lock(&cpu->neg.tlb.c.lock);
    old = f->table;
    old_full = d->fulltlb;
    d->filled_count = 0;
    for (size_t i = 0; i < size; i++) {
        CPUTLBEntry *te = &old[i];
        /* All present tags have identical page bits. Absent tags are -1. */
        uintptr_t va = te->addr_read & te->addr_write & te->addr_code;
        if (va != UINTPTR_MAX) {
            size_t j = (va >> TARGET_PAGE_BITS) & (target - 1);
            table[j] = *te;
            full[j] = old_full[i];
            if (d->filled_count != UINT_MAX) {
                tlb_record_fill(d, j);
            }
            used++;
        }
    }
    if (DEBUG_TLB_GATE) {
        assert(used == d->n_used_entries);
    }
    f->table = table;
    d->fulltlb = full;
    memset(d->split_hits, 0, sizeof(d->split_hits));
    f->mask = (target - 1) << CPU_TLB_ENTRY_BITS;
    tlb_window_reset(d, get_clock_realtime(), used);
    qemu_spin_unlock(&cpu->neg.tlb.c.lock);
    g_free(old);
    g_free(old_full);
    if (!g_strcmp0(getenv("VPHONE_TLB_GROW_STATS"), "1")) {
        info_report("TLB live grow cpu=%d idx=%d entries=%zu->%zu used=%zu",
                    cpu->cpu_index, idx, size, target, used);
    }
}

static void tlb_grow_busy_index(CPUState *cpu, run_on_cpu_data data)
{
    int idx = data.host_int;
    CPUTLBDesc *d = &cpu->neg.tlb.d[idx];
    size_t size = tlb_n_entries(cpu_tlb_fast(cpu, idx));

    if (d->vindex >= 2 * size && d->n_used_entries * 10 > size * 7) {
        tlb_grow_index(cpu, idx, 2 * size);
    }
}

static void tlb_grow_conflicts(CPUState *cpu, run_on_cpu_data data)
{
    int idx = data.host_int;
    CPUTLBDesc *d = &cpu->neg.tlb.d[idx];

    /* A flush or another resize between scheduling and execution clears
     * the evidence. Recheck before allocating anything. */
    for (unsigned i = 0; i < ARRAY_SIZE(d->split_hits); i++) {
        unsigned target = 2048u << i;
        if (d->split_hits[i] == target) {
            tlb_grow_index(cpu, idx, target);
            return;
        }
    }
}

/* Count only repeated use of a displaced translation. A cold walk over
 * unrelated pages or an empty main slot is not a conflict. */
static inline bool tlb_note_conflict(CPUTLBDesc *d, CPUTLBEntry *te,
                                     vaddr page, size_t size)
{
    if (TARGET_PAGE_BITS != 14 || size >= 8192) {
        return false;
    }
    uintptr_t old = te->addr_read & tlb_addr_write(te) & te->addr_code;
    unsigned diff = ((old ^ page) >> 14) & (8192 - 1);
    /* The lowest differing page bit gives the smallest useful table.
     * An index beyond 8K cannot be separated within the live budget. */
    if (!diff || (diff & (size - 1))) {
        return false;
    }
    unsigned bin = ctz32(diff) - 10;
    if (bin >= ARRAY_SIZE(d->split_hits)) {
        return false;
    }
    uint16_t *hits = &d->split_hits[bin];
    unsigned target = 2048u << bin;
    return *hits < target && ++*hits == target;
}

static bool tlb_live_growth_enabled(void)
{
    const char *v = getenv("VPHONE_TLB_LIVE_GROW");
    return TARGET_PAGE_BITS == 14 &&
           (v && *v ? !strcmp(v, "1") : vphone_tcg_defaults());
}

/* Called with tlb_c.lock held */
static inline bool tlb_flush_entry_mask_locked(CPUTLBEntry *tlb_entry,
                                               vaddr page,
                                               vaddr mask)
{
    if (tlb_hit_page_mask_anyprot(tlb_entry, page, mask)) {
        memset(tlb_entry, -1, sizeof(*tlb_entry));
        return true;
    }
    return false;
}

static inline bool tlb_flush_entry_locked(CPUTLBEntry *tlb_entry, vaddr page)
{
    return tlb_flush_entry_mask_locked(tlb_entry, page, -1);
}

/* Leave dormant shadow tag arrays cold on refills and victim swaps. */
static inline void tlb_shadow_replace(CPUTLBDescFast *fast, uintptr_t old,
                                      vaddr page)
{
#ifdef SINAPIS_SHADOW_INLINE
    if (unlikely(fast->shadow_lines)) {
        sinapis_shadow_forget(fast, old);
        sinapis_shadow_forget(fast, page);
    }
#endif
}

/* Occupancy counts direct slots only. Victims can outlive the last
 * direct entry. All callers hold tlb_c.lock. */
static inline void tlb_flush_vtlb_page_locked(CPUTLBDesc *d, vaddr page)
{
    size_t vlimit = MIN(d->vindex, (size_t)CPU_VTLB_SIZE);

    for (size_t k = 0; k < vlimit; k++) {
        tlb_flush_entry_locked(&d->vtable[k], page);
    }
}

/* The start is page aligned. The distance modulo the significant VA
 * bits is the first matching page offset, including TBI aliases and
 * wraparound. Reject invalid tags before stripping the low bits. */
static inline void tlb_flush_vtlb_range_locked(CPUTLBDesc *d, vaddr addr,
                                               vaddr len, vaddr mask)
{
    size_t vlimit = MIN(d->vindex, (size_t)CPU_VTLB_SIZE);

    for (size_t k = 0; k < vlimit; k++) {
        CPUTLBEntry *te = &d->vtable[k];
        vaddr tag = te->addr_read & tlb_addr_write(te) & te->addr_code;

        if (!(tag & TLB_INVALID_MASK) &&
            (((tag & TARGET_PAGE_MASK) - addr) & mask) < len) {
            memset(te, -1, sizeof(*te));
        }
    }
}

static void tlb_flush_page_locked(CPUState *cpu, int midx, vaddr page)
{
    vaddr lp_addr = cpu->neg.tlb.d[midx].large_page_addr;
    vaddr lp_mask = cpu->neg.tlb.d[midx].large_page_mask;
    CPUTLBDescFast *fast = cpu_tlb_fast(cpu, midx);

    if (!QTAILQ_EMPTY(&cpu->watchpoints) ||
        physmap_overlaps(fast, page, TARGET_PAGE_SIZE, UINTPTR_MAX)) {
        physmap_invalidate(fast);
    }
    sinapis_shadow_forget(fast, page);
    /* Check if we need to flush due to large pages.  */
    if ((page & lp_mask) == lp_addr) {
        tlb_debug("forcing full flush midx %d (%016"
                  VADDR_PRIx "/%016" VADDR_PRIx ")\n",
                  midx, lp_addr, lp_mask);
        tlb_flush_one_mmuidx_locked(cpu, midx, get_clock_realtime());
    } else {
        if (tlb_flush_entry_locked(tlb_entry(cpu, midx, page), page)) {
            tlb_n_used_entries_dec(cpu, midx);
        }
        tlb_flush_vtlb_page_locked(&cpu->neg.tlb.d[midx], page);
    }
}

static void tlb_asid_flush_page_dormant_locked(CPUTLBAsidState *st, vaddr page)
{
    for (unsigned s = 0; s < st->nbanks; s++) {
        CPUTLBAsidSlot *slot = &st->slots[s];
        if (!slot->valid || !slot->dirty) {
            continue;
        }
        if ((page & slot->desc.large_page_mask) == slot->desc.large_page_addr) {
            slot->valid = false;
            slot->asid = CPU_TLB_ASID_NONE;
            qatomic_set(&st->invals, st->invals + 1);
            continue;
        }
        uintptr_t idx = (page >> TARGET_PAGE_BITS) &
                        (slot->mask >> CPU_TLB_ENTRY_BITS);
        if (tlb_flush_entry_locked(&slot->table[idx], page)) {
            slot->desc.n_used_entries--;
        }
        tlb_flush_vtlb_page_locked(&slot->desc, page);
    }
}

/**
 * tlb_flush_page_by_mmuidx_async_0:
 * @cpu: cpu on which to flush
 * @addr: page of virtual address to flush
 * @idxmap: set of mmu_idx to flush
 *
 * Helper for tlb_flush_page_by_mmuidx and friends, flush one page
 * at @addr from the tlbs indicated by @idxmap from @cpu.
 */
static void tlb_flush_page_by_mmuidx_async_0(CPUState *cpu,
                                             vaddr addr,
                                             MMUIdxMap idxmap)
{
    CPUTLBAsidState *st = cpu->tlb_asid;

    assert_cpu_is_self(cpu);

    tlb_debug("page addr: %016" VADDR_PRIx " mmu_map:0x%x\n", addr, idxmap);

    qemu_spin_lock(&cpu->neg.tlb.c.lock);
    /* No translation (including victim slots) survives a clear dirty bit.
     * The jump cache below must still be invalidated on an empty TLB. */
    for (MMUIdxMap work = idxmap & cpu->neg.tlb.c.dirty; work; work &= work - 1) {
        tlb_flush_page_locked(cpu, ctz32(work), addr);
    }
    if (st && st->banked_idx >= 0 &&
        (idxmap & ((MMUIdxMap)1 << st->banked_idx))) {
        tlb_asid_flush_page_dormant_locked(st, addr);
    }
    qemu_spin_unlock(&cpu->neg.tlb.c.lock);

    /*
     * Discard jump cache entries for any tb which might potentially
     * overlap the flushed page, which includes the previous.
     */
    tb_jmp_cache_clear_pages(cpu, addr - TARGET_PAGE_SIZE, 2);
}

/**
 * tlb_flush_page_by_mmuidx_async_1:
 * @cpu: cpu on which to flush
 * @data: encoded addr + idxmap
 *
 * Helper for tlb_flush_page_by_mmuidx and friends, called through
 * async_run_on_cpu.  The idxmap parameter is encoded in the page
 * offset of the target_ptr field.  This limits the set of mmu_idx
 * that can be passed via this method.
 */
static void tlb_flush_page_by_mmuidx_async_1(CPUState *cpu,
                                             run_on_cpu_data data)
{
    vaddr addr_and_idxmap = data.target_ptr;
    vaddr addr = addr_and_idxmap & TARGET_PAGE_MASK;
    MMUIdxMap idxmap = addr_and_idxmap & ~TARGET_PAGE_MASK;

    tlb_flush_page_by_mmuidx_async_0(cpu, addr, idxmap);
}

typedef struct {
    vaddr addr;
    MMUIdxMap idxmap;
} TLBFlushPageByMMUIdxData;

/**
 * tlb_flush_page_by_mmuidx_async_2:
 * @cpu: cpu on which to flush
 * @data: allocated addr + idxmap
 *
 * Helper for tlb_flush_page_by_mmuidx and friends, called through
 * async_run_on_cpu.  The addr+idxmap parameters are stored in a
 * TLBFlushPageByMMUIdxData structure that has been allocated
 * specifically for this helper.  Free the structure when done.
 */
static void tlb_flush_page_by_mmuidx_async_2(CPUState *cpu,
                                             run_on_cpu_data data)
{
    TLBFlushPageByMMUIdxData *d = data.host_ptr;

    tlb_flush_page_by_mmuidx_async_0(cpu, d->addr, d->idxmap);
    g_free(d);
}

void tlb_flush_page_by_mmuidx(CPUState *cpu, vaddr addr, MMUIdxMap idxmap)
{
    tlb_debug("addr: %016" VADDR_PRIx " mmu_idx:%" PRIx32 "\n", addr, idxmap);

    assert_cpu_is_self(cpu);

    /* This should already be page aligned */
    addr &= TARGET_PAGE_MASK;

    tlb_flush_page_by_mmuidx_async_0(cpu, addr, idxmap);
}

void tlb_flush_page(CPUState *cpu, vaddr addr)
{
    tlb_flush_page_by_mmuidx(cpu, addr, ALL_MMUIDX_BITS);
}

static void tlb_barrier_page(CPUState *cpu, TLBFlushRangeData d)
{
    tlb_flush_page_by_mmuidx_async_0(cpu, d.addr, d.idxmap);
}

void tlb_flush_page_by_mmuidx_all_cpus_synced(CPUState *src_cpu,
                                              vaddr addr,
                                              MMUIdxMap idxmap)
{
    tlb_debug("addr: %016" VADDR_PRIx " mmu_idx:%"PRIx32"\n", addr, idxmap);

    /* This should already be page aligned */
    addr &= TARGET_PAGE_MASK;
    if (tlb_flush_mode() == 2) {
        tlb_barrier_broadcast(src_cpu, tlb_barrier_page,
                              (TLBFlushRangeData){ .addr = addr, .idxmap = idxmap });
        return;
    }

    /*
     * Allocate memory to hold addr+idxmap only when needed.
     * See tlb_flush_page_by_mmuidx for details.
     */
    if (idxmap < TARGET_PAGE_SIZE) {
        flush_all_helper(src_cpu, tlb_flush_page_by_mmuidx_async_1,
                         RUN_ON_CPU_TARGET_PTR(addr | idxmap));
        tlb_flush_on_src(src_cpu, tlb_flush_page_by_mmuidx_async_1,
                              RUN_ON_CPU_TARGET_PTR(addr | idxmap));
    } else {
        CPUState *dst_cpu;
        TLBFlushPageByMMUIdxData *d;

        /* Allocate a separate data block for each destination cpu.  */
        CPU_FOREACH(dst_cpu) {
            if (dst_cpu != src_cpu) {
                d = g_new(TLBFlushPageByMMUIdxData, 1);
                d->addr = addr;
                d->idxmap = idxmap;
                async_run_on_cpu(dst_cpu, tlb_flush_page_by_mmuidx_async_2,
                                 RUN_ON_CPU_HOST_PTR(d));
            }
        }

        d = g_new(TLBFlushPageByMMUIdxData, 1);
        d->addr = addr;
        d->idxmap = idxmap;
        tlb_flush_on_src(src_cpu, tlb_flush_page_by_mmuidx_async_2,
                              RUN_ON_CPU_HOST_PTR(d));
    }
}

void tlb_flush_page_all_cpus_synced(CPUState *src, vaddr addr)
{
    tlb_flush_page_by_mmuidx_all_cpus_synced(src, addr, ALL_MMUIDX_BITS);
}

static void tlb_flush_range_locked(CPUState *cpu, int midx,
                                   vaddr addr, vaddr len,
                                   unsigned bits)
{
    CPUTLBDesc *d = &cpu->neg.tlb.d[midx];
    CPUTLBDescFast *f = cpu_tlb_fast(cpu, midx);
    vaddr mask = MAKE_64BIT_MASK(0, bits);

    if (physmap_overlaps(f, addr, len, mask)) {
        physmap_invalidate(f);
    }

    /*
     * If @bits is smaller than the tlb size, there may be multiple entries
     * within the TLB; otherwise all addresses that match under @mask hit
     * the same TLB entry.
     * TODO: Perhaps allow bits to be a few bits less than the size.
     * For now, just flush the entire TLB.
     *
     * If @len is larger than the tlb size, then it will take longer to
     * test all of the entries in the TLB than it will to flush it all.
     */
    /*
     * vphone (VPHONE_TLB_RANGE_PAGES=1): compare the range's page count with
     * the TLB's entry count. Upstream compares the byte length with the
     * table's byte size (entries * 32), so a range of only a few target
     * pages (XNU's TLBI RVAE1IS on any multi-page unmap) flushes the whole
     * mmu_idx, and the refills dominate. Pays off with 16 KiB target pages
     * (VPHONE_TARGET_PAGE_BITS=14); at 4 KiB, 16 KiB guest pages count as
     * large pages and escalate to full flushes anyway.
     */
    static __thread int range_pages = -1;
    if (unlikely(range_pages < 0)) {
        const char *e = getenv("VPHONE_TLB_RANGE_PAGES");
        range_pages = e && *e ? *e != '0' : vphone_tcg_defaults();
    }
    if (mask < f->mask ||
        (range_pages ? (len >> TARGET_PAGE_BITS) >
                       (f->mask >> CPU_TLB_ENTRY_BITS)
                     : len > f->mask)) {
        tlb_debug("forcing full flush midx %d ("
                  "%016" VADDR_PRIx "/%016" VADDR_PRIx "+%016" VADDR_PRIx ")\n",
                  midx, addr, mask, len);
        tlb_flush_one_mmuidx_locked(cpu, midx, get_clock_realtime());
        return;
    }

    /*
     * Check if we need to flush due to large pages.
     * Because large_page_mask contains all 1's from the msb,
     * we only need to test the end of the range.
     */
    if (((addr + len - 1) & d->large_page_mask) == d->large_page_addr) {
        tlb_debug("forcing full flush midx %d ("
                  "%016" VADDR_PRIx "/%016" VADDR_PRIx ")\n",
                  midx, d->large_page_addr, d->large_page_mask);
        tlb_flush_one_mmuidx_locked(cpu, midx, get_clock_realtime());
        return;
    }

    tlb_flush_vtlb_range_locked(d, addr, len, mask);
    /* Shadow invalidation below still needs the old direct tags. */
#ifndef SINAPIS_SHADOW_INLINE
    if (!d->n_used_entries) {
        return;
    }
#endif
    for (vaddr i = 0; i < len; i += TARGET_PAGE_SIZE) {
        vaddr page = addr + i;
        CPUTLBEntry *entry = tlb_entry(cpu, midx, page);

        /* A partial VA mask may match a different high-address alias. */
        sinapis_shadow_forget(f, entry->addr_read);
        if (tlb_flush_entry_mask_locked(entry, page, mask)) {
            tlb_n_used_entries_dec(cpu, midx);
        }
    }
}

static bool tlb_range_hits_large_page(const CPUTLBDesc *desc,
                                      vaddr addr, vaddr len, unsigned bits)
{
    if (desc->large_page_addr == (vaddr)-1) {
        return false;
    }
    if (bits >= 64) {
        vaddr end = addr + len - 1;
        if (end < addr) {
            return true;
        }
        vaddr lp_start = desc->large_page_addr;
        vaddr lp_end = desc->large_page_addr | ~desc->large_page_mask;
        return addr <= lp_end && end >= lp_start;
    }

    /*
     * When TBI is enabled (e.g. bits == 56 on iOS), compare strictly within
     * the significant low @bits window rather than unconditionally invalidating
     * every dormant bank that happens to contain a large page.
     */
    vaddr sig_mask = MAKE_64BIT_MASK(0, bits);
    if (len == 0 || len > sig_mask) {
        return true;
    }
    /* If the large page envelope spans bits above @bits, flush conservatively. */
    if ((~desc->large_page_mask) & ~sig_mask) {
        return true;
    }
    vaddr m_start = addr & sig_mask;
    vaddr m_end = m_start + len - 1;
    if (m_end < m_start || m_end > sig_mask) {
        return true;
    }
    vaddr lp_start = (desc->large_page_addr & desc->large_page_mask) & sig_mask;
    vaddr lp_end = lp_start | (~desc->large_page_mask & sig_mask);
    return m_start <= lp_end && m_end >= lp_start;
}

static void tlb_asid_flush_range_dormant_locked(CPUTLBAsidState *st,
                                                vaddr addr, vaddr len,
                                                unsigned bits, uint32_t asid)
{
    vaddr mask = MAKE_64BIT_MASK(0, bits);
    vaddr npages = len >> TARGET_PAGE_BITS;

    if (len == 0) {
        return;
    }

    for (unsigned s = 0; s < st->nbanks; s++) {
        CPUTLBAsidSlot *slot = &st->slots[s];
        if (!slot->valid || !slot->dirty) {
            continue;
        }
        if (asid != CPU_TLB_ASID_NONE && slot->asid != asid) {
            continue;
        }
        uintptr_t size_mask = slot->mask >> CPU_TLB_ENTRY_BITS;
        if (mask < slot->mask || npages > size_mask ||
            tlb_range_hits_large_page(&slot->desc, addr, len, bits)) {
            slot->valid = false;
            slot->asid = CPU_TLB_ASID_NONE;
            qatomic_set(&st->invals, st->invals + 1);
            continue;
        }
        tlb_flush_vtlb_range_locked(&slot->desc, addr, len, mask);
        for (vaddr i = 0; i < len; i += TARGET_PAGE_SIZE) {
            vaddr page = addr + i;
            CPUTLBEntry *entry =
                &slot->table[(page >> TARGET_PAGE_BITS) & size_mask];
            if (tlb_flush_entry_mask_locked(entry, page, mask)) {
                slot->desc.n_used_entries--;
            }
        }
    }
}

/*
 * Fast-path remote invalidation for a pure banked-EL0 ASID-scoped flush when
 * @dst is currently executing a different ASID. Because @dst cannot switch to
 * @asid without acquiring dst->neg.tlb.c.lock, clearing any matching dormant
 * slot and queueing a deferred jump-cache invalidation for @asid under the
 * lock is strictly ordered and eliminates an expensive cross-vCPU STW IPI.
 */
static bool tlb_asid_try_remote_elide_asid(CPUState *dst,
                                           MMUIdxMap asid_idxmap,
                                           MMUIdxMap ng_idxmap,
                                           uint32_t asid)
{
    CPUTLBAsidState *st = qatomic_load_acquire(&dst->tlb_asid);
    if (!st || st->banked_idx < 0 || asid == CPU_TLB_ASID_NONE) {
        return false;
    }
    MMUIdxMap banked_bit = (MMUIdxMap)1 << st->banked_idx;
    if (asid_idxmap != banked_bit) {
        return false;
    }

    qemu_spin_lock(&dst->neg.tlb.c.lock);
    if ((qatomic_read(&dst->tlb_ng_dirty) & ng_idxmap) != 0 ||
        st->active_asid == CPU_TLB_ASID_NONE ||
        st->active_asid == asid) {
        qemu_spin_unlock(&dst->neg.tlb.c.lock);
        return false;
    }
    for (unsigned i = 0; i < st->nbanks; i++) {
        CPUTLBAsidSlot *slot = &st->slots[i];
        if (slot->valid && slot->asid == asid) {
            slot->valid = false;
            slot->asid = CPU_TLB_ASID_NONE;
            qatomic_set(&st->invals, st->invals + 1);
        }
    }
    tlb_asid_queue_jc_inval_locked(st, asid);
    qatomic_set(&st->remote_elided, st->remote_elided + 1);
    qemu_spin_unlock(&dst->neg.tlb.c.lock);
    return true;
}

static bool tlb_asid_try_remote_elide_range(CPUState *dst,
                                            const TLBFlushRangeData *d)
{
    CPUTLBAsidState *st = qatomic_load_acquire(&dst->tlb_asid);
    if (!st || st->banked_idx < 0 || d->asid == CPU_TLB_ASID_NONE) {
        return false;
    }
    MMUIdxMap banked_bit = (MMUIdxMap)1 << st->banked_idx;
    if (d->idxmap != banked_bit) {
        return false;
    }

    qemu_spin_lock(&dst->neg.tlb.c.lock);
    if ((qatomic_read(&dst->tlb_ng_dirty) & d->ng_idxmap) != 0 ||
        st->active_asid == CPU_TLB_ASID_NONE ||
        st->active_asid == d->asid) {
        qemu_spin_unlock(&dst->neg.tlb.c.lock);
        return false;
    }
    tlb_asid_flush_range_dormant_locked(st, d->addr, d->len, d->bits, d->asid);
    tlb_asid_queue_jc_inval_locked(st, d->asid);
    qatomic_set(&st->remote_elided, st->remote_elided + 1);
    qemu_spin_unlock(&dst->neg.tlb.c.lock);
    return true;
}

static bool tlb_asid_try_remote_elide_asid_cb(CPUState *dst,
                                              const TLBFlushRangeData *d)
{
    return tlb_asid_try_remote_elide_asid(dst, d->idxmap, d->ng_idxmap,
                                          d->asid);
}

static bool tlb_asid_try_remote_elide_range_cb(CPUState *dst,
                                               const TLBFlushRangeData *d)
{
    return tlb_asid_try_remote_elide_range(dst, d);
}

static void tlb_flush_range_by_mmuidx_async_0(CPUState *cpu,
                                              TLBFlushRangeData d)
{
    CPUTLBAsidState *st = cpu->tlb_asid;
    MMUIdxMap live_idxmap = d.idxmap | (d.ng_idxmap & qatomic_read(&cpu->tlb_ng_dirty));
    bool skip_active_jc = false;

    assert_cpu_is_self(cpu);

    tlb_debug("range: %016" VADDR_PRIx "/%u+%016" VADDR_PRIx " mmu_map:0x%x\n",
              d.addr, d.bits, d.len, d.idxmap);

    qemu_spin_lock(&cpu->neg.tlb.c.lock);
    if (st && st->banked_idx >= 0 &&
        (d.idxmap & ((MMUIdxMap)1 << st->banked_idx))) {
        MMUIdxMap banked_bit = (MMUIdxMap)1 << st->banked_idx;
        if (d.asid != CPU_TLB_ASID_NONE &&
            st->active_asid != CPU_TLB_ASID_NONE &&
            st->active_asid != d.asid) {
            live_idxmap &= ~banked_bit;
            if (live_idxmap == 0) {
                skip_active_jc = true;
            }
        }
    }
    for (MMUIdxMap work = live_idxmap & cpu->neg.tlb.c.dirty; work; work &= work - 1) {
        tlb_flush_range_locked(cpu, ctz32(work), d.addr, d.len, d.bits);
    }
    if (st && st->banked_idx >= 0 &&
        (d.idxmap & ((MMUIdxMap)1 << st->banked_idx))) {
        tlb_asid_flush_range_dormant_locked(st, d.addr, d.len, d.bits, d.asid);
    }
    qemu_spin_unlock(&cpu->neg.tlb.c.lock);

    if (skip_active_jc) {
        tcg_inval_jmp_cache_asid(cpu, d.asid);
        return;
    }

    /*
     * For more than a few pages it takes longer to clear each page's
     * entries than to put the whole cache in doubt.
     * vphone-linux: clearing a page is one store, a new generation of its
     * bucket (tb-jmp-cache.h), so "a few" is a page a bucket, 512 pages
     * (VPHONE_JC_RANGE_PAGES sets fewer). It had been 4, when clearing marked
     * 256 entries a page: an iOS guest's range flushes then started nearly
     * half the jump cache's epochs, each of which costs a TLB lookup per
     * entry at its next use.
     */
    static __thread uint64_t range_pages;
    if (unlikely(!range_pages)) {
        const char *e = getenv("VPHONE_JC_RANGE_PAGES");
        range_pages = e && *e ? MAX(strtoull(e, NULL, 0), 1) : TB_JMP_BUCKETS;
    }
    if (d.len >= TARGET_PAGE_SIZE * MIN(range_pages, 2 * TB_JMP_PAGE_SIZE)) {
        tcg_stale_jmp_cache(cpu);
        return;
    }

    /*
     * Discard jump cache entries for any tb which might potentially
     * overlap the flushed pages, which includes the previous.
     */
    tb_jmp_cache_clear_pages(cpu, d.addr - TARGET_PAGE_SIZE,
                             d.len / TARGET_PAGE_SIZE + 1);
}

static void tlb_flush_range_by_mmuidx_async_1(CPUState *cpu,
                                              run_on_cpu_data data)
{
    TLBFlushRangeData *d = data.host_ptr;
    tlb_flush_range_by_mmuidx_async_0(cpu, *d);
    g_free(d);
}

void tlb_flush_range_by_mmuidx(CPUState *cpu, vaddr addr,
                               vaddr len, MMUIdxMap idxmap,
                               unsigned bits)
{
    TLBFlushRangeData d;

    assert_cpu_is_self(cpu);

    /* If no page bits are significant, this devolves to tlb_flush. */
    if (bits < TARGET_PAGE_BITS) {
        tlb_flush_by_mmuidx(cpu, idxmap);
        return;
    }
    /*
     * If all bits are significant, and len is small,
     * this devolves to tlb_flush_page.
     */
    if (len <= TARGET_PAGE_SIZE && bits >= target_long_bits()) {
        tlb_flush_page_by_mmuidx(cpu, addr, idxmap);
        return;
    }

    /* This should already be page aligned */
    d.addr = addr & TARGET_PAGE_MASK;
    d.len = len;
    d.idxmap = idxmap;
    d.ng_idxmap = 0;
    d.bits = bits;
    d.asid = CPU_TLB_ASID_NONE;

    tlb_flush_range_by_mmuidx_async_0(cpu, d);
}

void tlb_flush_page_bits_by_mmuidx(CPUState *cpu, vaddr addr,
                                   MMUIdxMap idxmap, unsigned bits)
{
    tlb_flush_range_by_mmuidx(cpu, addr, TARGET_PAGE_SIZE, idxmap, bits);
}

/* ARM VAE1 and RVAE1 include global translations at the specified
 * VA. Only the lower TTBR0 range can elide global-only TTBR1 modes.
 * Include upper VAs before deciding whether a remote callback is needed. */
static inline MMUIdxMap tlb_asid_global_range(vaddr addr, vaddr len,
                                              unsigned bits, MMUIdxMap modes)
{
    vaddr upper = UINT64_C(1) << 55;

    return bits <= 55 || (addr & upper) || len > upper - (addr & (upper - 1))
           ? modes : 0;
}

void tlb_flush_range_asid_by_mmuidx(CPUState *cpu, vaddr addr,
                                    vaddr len, MMUIdxMap idxmap,
                                    MMUIdxMap ng_idxmap,
                                    unsigned bits, uint32_t asid)
{
    TLBFlushRangeData d;

    assert_cpu_is_self(cpu);

    if (bits < TARGET_PAGE_BITS) {
        tlb_flush_by_mmuidx(cpu, idxmap | ng_idxmap);
        return;
    }

    d.addr = addr & TARGET_PAGE_MASK;
    d.len = len;
    d.idxmap = idxmap | tlb_asid_global_range(addr, len, bits, ng_idxmap);
    d.ng_idxmap = ng_idxmap;
    d.bits = bits;
    d.asid = asid;

    tlb_flush_range_by_mmuidx_async_0(cpu, d);
}

void tlb_flush_page_bits_asid_by_mmuidx(CPUState *cpu, vaddr addr,
                                        MMUIdxMap idxmap,
                                        MMUIdxMap ng_idxmap, unsigned bits,
                                        uint32_t asid)
{
    tlb_flush_range_asid_by_mmuidx(cpu, addr, TARGET_PAGE_SIZE, idxmap,
                                   ng_idxmap, bits, asid);
}

void tlb_flush_range_by_mmuidx_all_cpus_synced(CPUState *src_cpu,
                                               vaddr addr,
                                               vaddr len,
                                               MMUIdxMap idxmap,
                                               unsigned bits)
{
    TLBFlushRangeData d, *p;
    CPUState *dst_cpu;

    /* If no page bits are significant, this devolves to tlb_flush. */
    if (bits < TARGET_PAGE_BITS) {
        tlb_flush_by_mmuidx_all_cpus_synced(src_cpu, idxmap);
        return;
    }
    /*
     * If all bits are significant, and len is small,
     * this devolves to tlb_flush_page.
     */
    if (len <= TARGET_PAGE_SIZE && bits >= target_long_bits()) {
        tlb_flush_page_by_mmuidx_all_cpus_synced(src_cpu, addr, idxmap);
        return;
    }

    /* This should already be page aligned */
    d.addr = addr & TARGET_PAGE_MASK;
    d.len = len;
    d.idxmap = idxmap;
    d.ng_idxmap = 0;
    d.bits = bits;
    d.asid = CPU_TLB_ASID_NONE;

    if (tlb_flush_mode() == 2) {
        tlb_barrier_broadcast(src_cpu, tlb_flush_range_by_mmuidx_async_0, d);
        return;
    }

    /* Allocate a separate data block for each destination cpu.  */
    CPU_FOREACH(dst_cpu) {
        if (dst_cpu != src_cpu) {
            p = g_memdup(&d, sizeof(d));
            async_run_on_cpu(dst_cpu, tlb_flush_range_by_mmuidx_async_1,
                             RUN_ON_CPU_HOST_PTR(p));
        }
    }

    p = g_memdup(&d, sizeof(d));
    tlb_flush_on_src(src_cpu, tlb_flush_range_by_mmuidx_async_1,
                          RUN_ON_CPU_HOST_PTR(p));
}

void tlb_flush_page_bits_by_mmuidx_all_cpus_synced(CPUState *src_cpu,
                                                   vaddr addr,
                                                   MMUIdxMap idxmap,
                                                   unsigned bits)
{
    tlb_flush_range_by_mmuidx_all_cpus_synced(src_cpu, addr, TARGET_PAGE_SIZE,
                                              idxmap, bits);
}

void tlb_flush_range_asid_by_mmuidx_all_cpus_synced(CPUState *src_cpu,
                                                    vaddr addr,
                                                    vaddr len,
                                                    MMUIdxMap idxmap,
                                                    MMUIdxMap ng_idxmap,
                                                    unsigned bits,
                                                    uint32_t asid)
{
    TLBFlushRangeData d, *p;
    CPUState *dst_cpu;

    if (bits < TARGET_PAGE_BITS) {
        tlb_flush_by_mmuidx_all_cpus_synced(src_cpu, idxmap | ng_idxmap);
        return;
    }

    d.addr = addr & TARGET_PAGE_MASK;
    d.len = len;
    d.idxmap = idxmap | tlb_asid_global_range(addr, len, bits, ng_idxmap);
    d.ng_idxmap = ng_idxmap;
    d.bits = bits;
    d.asid = asid;

    if (tlb_flush_mode() == 2) {
        tlb_barrier_broadcast_filtered(src_cpu,
                                       tlb_flush_range_by_mmuidx_async_0, d,
                                       tlb_asid_try_remote_elide_range_cb);
        return;
    }

    CPU_FOREACH(dst_cpu) {
        if (dst_cpu != src_cpu) {
            if (tlb_asid_try_remote_elide_range_cb(dst_cpu, &d)) {
                continue;
            }
            p = g_memdup(&d, sizeof(d));
            async_run_on_cpu(dst_cpu, tlb_flush_range_by_mmuidx_async_1,
                             RUN_ON_CPU_HOST_PTR(p));
        }
    }

    p = g_memdup(&d, sizeof(d));
    tlb_flush_on_src(src_cpu, tlb_flush_range_by_mmuidx_async_1,
                     RUN_ON_CPU_HOST_PTR(p));
}

void tlb_flush_page_bits_asid_by_mmuidx_all_cpus_synced(CPUState *src_cpu,
                                                        vaddr addr,
                                                        MMUIdxMap idxmap,
                                                        MMUIdxMap ng_idxmap,
                                                        unsigned bits,
                                                        uint32_t asid)
{
    tlb_flush_range_asid_by_mmuidx_all_cpus_synced(src_cpu, addr,
                                                   TARGET_PAGE_SIZE, idxmap,
                                                   ng_idxmap, bits, asid);
}

/* update the TLBs so that writes to code in the virtual page 'addr'
   can be detected */
void tlb_protect_code(ram_addr_t ram_addr)
{
    cpu_physical_memory_test_and_clear_dirty(ram_addr & TARGET_PAGE_MASK,
                                             TARGET_PAGE_SIZE,
                                             DIRTY_MEMORY_CODE);
}

/* update the TLB so that writes in physical page 'phys_addr' are no longer
   tested for self modifying code */
void tlb_unprotect_code(ram_addr_t ram_addr)
{
    cpu_physical_memory_set_dirty_flag(ram_addr, DIRTY_MEMORY_CODE);
}


#ifdef SINAPIS_SHADOW_INLINE
/* Walk the same physical aliases as tlb_reset_dirty. The remote vCPU can
 * clear grants concurrently, but a new grant needs the lock held here.
 * A tag comparison excludes unrelated windows sharing the slot. */
static inline void sinapis_shadow_reset_dirty_page(CPUTLBDescFast *fast,
                                                   uintptr_t page)
{
    unsigned index = (page >> 14) & 511;
    if (qatomic_read(&fast->shadow_write_tag[index]) == page) {
        unsigned count = qatomic_read(&fast->shadow_group64) ? 4 : 1;
        unsigned first = index & ~(count - 1);
        uint64_t mask = ((UINT64_C(1) << count) - 1) << (first & 63);
        for (unsigned i = 0; i < count; i++) {
            qatomic_set(&fast->shadow_write_tag[first + i], UINT64_MAX);
        }
        qatomic_and(&fast->shadow_write[first / 64], ~mask);
    }
}
#endif

/*
 * Dirty write flag handling
 *
 * When the TCG code writes to a location it looks up the address in
 * the TLB and uses that data to compute the final address. If any of
 * the lower bits of the address are set then the slow path is forced.
 * There are a number of reasons to do this but for normal RAM the
 * most usual is detecting writes to code regions which may invalidate
 * generated code.
 *
 * Other vCPUs might be reading their TLBs during guest execution, so we update
 * te->addr_write with qatomic_set. We don't need to worry about this for
 * oversized guests as MTTCG is disabled for them.
 *
 * Called with tlb_c.lock held.
 */
static void tlb_reset_dirty_range_locked(CPUTLBDescFast *fast,
                                         CPUTLBEntryFull *full, CPUTLBEntry *ent,
                                         uintptr_t start, uintptr_t length)
{
    const uintptr_t addr = ent->addr_write;
    int flags = addr | full->slow_flags[MMU_DATA_STORE];

    flags &= TLB_INVALID_MASK | TLB_MMIO | TLB_DISCARD_WRITE | TLB_NOTDIRTY;
    if (flags == 0) {
        uintptr_t host = (addr & TARGET_PAGE_MASK) + ent->addend;
        if ((host - start) < length) {
#ifdef SINAPIS_SHADOW_INLINE
            if (fast && qatomic_read(&fast->shadow_lines)) {
                sinapis_shadow_reset_dirty_page(fast, addr & TARGET_PAGE_MASK);
            }
#endif
            qatomic_set(&ent->addr_write, addr | TLB_NOTDIRTY);
        }
    }
}

/*
 * Called with tlb_c.lock held.
 * Called only from the vCPU context, i.e. the TLB's owner thread.
 */
static inline void copy_tlb_helper_locked(CPUTLBEntry *d, const CPUTLBEntry *s)
{
    *d = *s;
}

/* This is a cross vCPU call (i.e. another vCPU resetting the flags of
 * the target vCPU). Serialize TLB write flags and derived write grants
 * with the owning vCPU.
 */
void tlb_reset_dirty(CPUState *cpu, uintptr_t start, uintptr_t length)
{
    qemu_spin_lock(&cpu->neg.tlb.c.lock);
    /* Clean modes have neither TLB entries nor derived write grants. */
    for (MMUIdxMap work = cpu->neg.tlb.c.dirty; work; work &= work - 1) {
        int mmu_idx = ctz32(work);
        CPUTLBDesc *desc = &cpu->neg.tlb.d[mmu_idx];
        CPUTLBDescFast *fast = cpu_tlb_fast(cpu, mmu_idx);
        unsigned int i;

        if (desc->filled_count == UINT_MAX) {
            unsigned int n = tlb_n_entries(fast);
            for (i = 0; i < n; i++) {
                tlb_reset_dirty_range_locked(fast, &desc->fulltlb[i],
                                             &fast->table[i], start, length);
            }
        } else {
            for (i = 0; i < desc->filled_count; i++) {
                unsigned int j = desc->filled[i];
                tlb_reset_dirty_range_locked(fast, &desc->fulltlb[j],
                                             &fast->table[j], start, length);
            }
        }

        size_t vlimit = MIN(desc->vindex, (size_t)CPU_VTLB_SIZE);
        for (i = 0; i < vlimit; i++) {
            tlb_reset_dirty_range_locked(fast, &desc->vfulltlb[i],
                                         &desc->vtable[i], start, length);
        }
        physmap_reset_dirty(fast, start, length);
    }
    if (cpu->tlb_asid) {
        CPUTLBAsidState *st = cpu->tlb_asid;
        for (unsigned s = 0; s < st->nbanks; s++) {
            CPUTLBAsidSlot *slot = &st->slots[s];
            if (!slot->valid || !slot->dirty) {
                continue;
            }
            CPUTLBDesc *desc = &slot->desc;
            unsigned int i;

            if (desc->filled_count == UINT_MAX) {
                unsigned int n = (slot->mask >> CPU_TLB_ENTRY_BITS) + 1;
                for (i = 0; i < n; i++) {
                    tlb_reset_dirty_range_locked(NULL, &desc->fulltlb[i],
                                                 &slot->table[i], start, length);
                }
            } else {
                for (i = 0; i < desc->filled_count; i++) {
                    unsigned int j = desc->filled[i];
                    tlb_reset_dirty_range_locked(NULL, &desc->fulltlb[j],
                                                 &slot->table[j], start, length);
                }
            }
            size_t vlimit = MIN(desc->vindex, (size_t)CPU_VTLB_SIZE);
            for (i = 0; i < vlimit; i++) {
                tlb_reset_dirty_range_locked(NULL, &desc->vfulltlb[i],
                                             &desc->vtable[i], start, length);
            }
        }
    }
    qemu_spin_unlock(&cpu->neg.tlb.c.lock);
}

/* Called with tlb_c.lock held */
static inline void tlb_set_dirty1_locked(CPUTLBEntry *tlb_entry,
                                         vaddr addr)
{
    if (tlb_entry->addr_write == (addr | TLB_NOTDIRTY)) {
        tlb_entry->addr_write = addr;
    }
}

/* update the TLB corresponding to virtual page vaddr
   so that it is no longer dirty */
static void tlb_set_dirty(CPUState *cpu, vaddr addr)
{
    assert_cpu_is_self(cpu);

    addr &= TARGET_PAGE_MASK;
    qemu_spin_lock(&cpu->neg.tlb.c.lock);
    /* As in tlb_reset_dirty, a clean mode has no live tags. A victim
     * may still match even when the direct table is empty. */
    for (MMUIdxMap work = cpu->neg.tlb.c.dirty; work; work &= work - 1) {
        int mmu_idx = ctz32(work);
        CPUTLBDesc *d = &cpu->neg.tlb.d[mmu_idx];
        size_t vlimit = MIN(d->vindex, (size_t)CPU_VTLB_SIZE);

        tlb_set_dirty1_locked(tlb_entry(cpu, mmu_idx, addr), addr);
        for (size_t k = 0; k < vlimit; k++) {
            tlb_set_dirty1_locked(&d->vtable[k], addr);
        }
    }
    qemu_spin_unlock(&cpu->neg.tlb.c.lock);
}

/* Our TLB does not support large pages, so remember the area covered by
   large pages and trigger a full TLB flush if these are invalidated.  */
static void tlb_add_large_page(CPUState *cpu, int mmu_idx,
                               vaddr addr, uint64_t size)
{
    vaddr lp_addr = cpu->neg.tlb.d[mmu_idx].large_page_addr;
    vaddr lp_mask = ~(size - 1);

    if (lp_addr == (vaddr)-1) {
        /* No previous large page.  */
        lp_addr = addr;
    } else {
        /* Extend the existing region to include the new page.
           This is a compromise between unnecessary flushes and
           the cost of maintaining a full variable size TLB.  */
        lp_mask &= cpu->neg.tlb.d[mmu_idx].large_page_mask;
        while (((lp_addr ^ addr) & lp_mask) != 0) {
            lp_mask <<= 1;
        }
    }
    cpu->neg.tlb.d[mmu_idx].large_page_addr = lp_addr & lp_mask;
    cpu->neg.tlb.d[mmu_idx].large_page_mask = lp_mask;
}

static inline void tlb_set_compare(CPUTLBEntryFull *full, CPUTLBEntry *ent,
                                   vaddr address, int flags,
                                   MMUAccessType access_type, bool enable)
{
    if (enable) {
        address |= flags & TLB_FLAGS_MASK;
        flags &= TLB_SLOW_FLAGS_MASK;
        if (flags) {
            address |= TLB_FORCE_SLOW;
        }
    } else {
        address = -1;
        flags = 0;
    }
    ent->addr_idx[access_type] = address;
    full->slow_flags[access_type] = flags;
}

/* One aligned page, already under RCU. Test the same three bits as
 * cpu_physical_memory_is_clean without three range scans. Serialization
 * with tlb_reset_dirty covers both this test and publication of the tag. */
static inline bool tlb_page_is_clean(ram_addr_t addr)
{
    unsigned long page = addr >> TARGET_PAGE_BITS;
    unsigned long block = page / DIRTY_MEMORY_BLOCK_SIZE;
    unsigned long word = BIT_WORD(page % DIRTY_MEMORY_BLOCK_SIZE);
    unsigned long dirty = BIT_MASK(page);

    QEMU_BUILD_BUG_ON(DIRTY_MEMORY_NUM != 3);
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__) && __GNUC__ >= 8
#pragma GCC unroll 3
#endif
    for (unsigned i = 0; i < DIRTY_MEMORY_NUM; i++) {
        DirtyMemoryBlocks *blocks = qatomic_rcu_read(&ram_list.dirty_memory[i]);

        dirty &= qatomic_read(&blocks->blocks[block][word]);
    }
    return dirty == 0;
}

/*
 * Add a new TLB entry. At most one entry for a given virtual address
 * is permitted. Only a single TARGET_PAGE_SIZE region is mapped, the
 * supplied size is only used by tlb_flush_page.
 *
 * Called from TCG-generated code, which is under an RCU read-side
 * critical section.
 */
void tlb_set_page_full(CPUState *cpu, int mmu_idx,
                       vaddr addr, CPUTLBEntryFull *full)
{
    CPUTLB *tlb = &cpu->neg.tlb;
    CPUTLBDesc *desc = &tlb->d[mmu_idx];
    CPUTLBDescFast *fast = cpu_tlb_fast(cpu, mmu_idx);
    CPUTLBRamCache *cache = fast->ram_cache;
    TLBSection *slot;
    MemoryRegionSection *section;
    unsigned int index, read_flags, write_flags;
    uintptr_t addend;
    CPUTLBEntry *te, tn;
    hwaddr iotlb, xlat, sz, paddr_page;
    vaddr addr_page;
    int asidx, wp_flags, prot;
    bool is_ram, is_romd = false, check_growth = false;

    assert_cpu_is_self(cpu);

    if (full->lg_page_size <= TARGET_PAGE_BITS) {
        sz = TARGET_PAGE_SIZE;
    } else {
        sz = (hwaddr)1 << full->lg_page_size;
        tlb_add_large_page(cpu, mmu_idx, addr, sz);
    }
    addr_page = addr & TARGET_PAGE_MASK;
    paddr_page = full->phys_addr & TARGET_PAGE_MASK;

    prot = full->prot;
    asidx = cpu_asidx_from_attrs(cpu, full->attrs);
    if (asidx != 0 || !cpu->as) {
        cache = NULL;
    }
    slot = cache ? tlb_ram_lookup(cache, cpu, paddr_page) : NULL;
    if (slot) {
        hwaddr off = paddr_page - slot->pin.mrs.offset_within_address_space;

        section = slot->section;
        addend = (uintptr_t)slot->pin.ptr + off;
        iotlb = slot->ram_base + off;
        is_ram = true;
    } else {
        section = address_space_translate_for_iotlb(cpu, asidx, paddr_page,
                                                    &xlat, &sz, full->attrs,
                                                    &prot);
        assert(sz >= TARGET_PAGE_SIZE);
        is_ram = memory_region_is_ram(section->mr);
        if (likely(is_ram)) {
            addend = (uintptr_t)memory_region_get_ram_ptr(section->mr) + xlat;
            iotlb = memory_region_get_ram_addr(section->mr) + xlat;
            assert(!(iotlb & ~TARGET_PAGE_MASK));
            if (cache) {
                slot = tlb_ram_insert(cache, cpu->as, section, paddr_page,
                                      xlat, addend, iotlb);
            }
        } else {
            iotlb = xlat;
            is_romd = memory_region_is_romd(section->mr);
            addend = is_romd ?
                     (uintptr_t)memory_region_get_ram_ptr(section->mr) + xlat : 0;
        }
    }

    tlb_debug("vaddr=%016" VADDR_PRIx " paddr=0x" HWADDR_FMT_plx
              " prot=%x idx=%d\n",
              addr, full->phys_addr, prot, mmu_idx);

    bool global = full->tlb_fill_flags & TLB_FILL_TTBR1_GLOBAL;
    read_flags = full->tlb_fill_flags & ~TLB_FILL_TTBR1_GLOBAL;
    if (full->lg_page_size < TARGET_PAGE_BITS) {
        /* Repeat the MMU check and TLB fill on every access.  */
        read_flags |= TLB_INVALID_MASK;
    }

    write_flags = read_flags;
    if (unlikely(!is_ram)) {
        write_flags |= TLB_MMIO;
        if (!is_romd) {
            read_flags = write_flags;
        }
    } else if (section->readonly) {
        write_flags |= TLB_DISCARD_WRITE;
    }

    wp_flags = 0;
    if (unlikely(!QTAILQ_EMPTY(&cpu->watchpoints))) {
        wp_flags = cpu_watchpoint_address_matches(cpu, addr_page,
                                                  TARGET_PAGE_SIZE);
    }

    index = tlb_index(cpu, mmu_idx, addr_page);
    te = &fast->table[index];
    tlb_shadow_replace(fast, te->addr_read, addr_page);

    /*
     * Hold the TLB lock for the rest of the function. We could acquire/release
     * the lock several times in the function, but it is faster to amortize the
     * acquisition cost by acquiring it just once. Note that this leads to
     * a longer critical section, but this is not a concern since the TLB lock
     * is unlikely to be contended.
     */
    qemu_spin_lock(&tlb->c.lock);

    if ((prot & PAGE_WRITE) && is_ram && !section->readonly &&
        tlb_page_is_clean(iotlb)) {
        write_flags |= TLB_NOTDIRTY;
    }

    /* Note that the tlb is no longer clean.  */
    tlb->c.dirty |= (MMUIdxMap)1 << mmu_idx;

    /* Make sure there's no cached translation for the new page.  */
    if (desc->vindex) {
        tlb_flush_vtlb_page_locked(desc, addr_page);
    }

    /*
     * Only evict the old entry to the victim tlb if it's for a
     * different page; otherwise just overwrite the stale data.
     */
    bool was_empty = tlb_entry_is_empty(te);
    if (!was_empty && !tlb_hit_page_anyprot(te, addr_page)) {
        unsigned vidx = desc->vindex++ % CPU_VTLB_SIZE;
        if (unlikely(desc->vindex == 0)) {
            desc->vindex = CPU_VTLB_SIZE;
        }
        CPUTLBEntry *tv = &desc->vtable[vidx];

        /* Evict the old entry into the victim tlb.  */
        copy_tlb_helper_locked(tv, te);
        desc->vfulltlb[vidx] = desc->fulltlb[index];
        /* One opportunity per size between flushes. */
        size_t n = tlb_n_entries(cpu_tlb_fast(cpu, mmu_idx));
        check_growth = n < 8192 && desc->vindex == 2 * n;
    }

    /* refill the tlb */
    /*
     * When memory region is ram, iotlb contains a TARGET_PAGE_BITS
     * aligned ram_addr_t of the page base of the target RAM.
     * Otherwise, iotlb contains a TARGET_PAGE_BITS aligned
     * offset within section->mr of the page base (I/O, ROMD)
     *
     * We subtract addr_page (which is page aligned and thus won't
     * disturb the low bits) to give an offset which can be added to the
     * (non-page-aligned) vaddr of the eventual memory access to get
     * the MemoryRegion offset for the access. Note that the vaddr we
     * subtract here is that of the page base, and not the same as the
     * vaddr we add back in io_prepare()/get_page_addr_code().
     */
    CPUTLBEntryFull *dst = &desc->fulltlb[index];
    *dst = (CPUTLBEntryFull) {
        .xlat_offset = iotlb - addr_page,
        .section = section,
        .phys_addr = paddr_page,
        .attrs = full->attrs,
        .prot = full->prot,
        .lg_page_size = full->lg_page_size,
        .tlb_fill_flags = full->tlb_fill_flags & ~TLB_FILL_TTBR1_GLOBAL,
        .extra = full->extra,
    };

    tn.addend = addend - addr_page;

    /* write_flags includes every read flag, even on ROMD. The initializer
     * above has already cleared all three slow_flags. */
    if (likely(!(write_flags | wp_flags | (prot & PAGE_WRITE_INV)))) {
        tn.addr_read = prot & PAGE_READ ? addr_page : -1;
        tn.addr_write = prot & PAGE_WRITE ? addr_page : -1;
        tn.addr_code = prot & PAGE_EXEC ? addr_page : -1;
    } else {
        tlb_set_compare(dst, &tn, addr_page, read_flags,
                        MMU_INST_FETCH, prot & PAGE_EXEC);

        if (wp_flags & BP_MEM_READ) {
            read_flags |= TLB_WATCHPOINT;
        }
        tlb_set_compare(dst, &tn, addr_page, read_flags,
                        MMU_DATA_LOAD, prot & PAGE_READ);

        if (prot & PAGE_WRITE_INV) {
            write_flags |= TLB_INVALID_MASK;
        }
        if (wp_flags & BP_MEM_WRITE) {
            write_flags |= TLB_WATCHPOINT;
        }
        tlb_set_compare(dst, &tn, addr_page, write_flags,
                        MMU_DATA_STORE, prot & PAGE_WRITE);
    }

    if (global || fast->linear_seed || fast->linear.r_limit) {
        bool eligible = global && fast->linear_enabled && slot &&
                        section->mr == cache->main_ram &&
                        QTAILQ_EMPTY(&cpu->watchpoints) &&
                        !cpu->singlestep_enabled &&
                        !(cpu->tcg_cflags & CF_NOIRQ);

        physmap_record(fast, addr_page, &tn, eligible);
    }
    copy_tlb_helper_locked(te, &tn);
    if (was_empty) {
        tlb_record_fill(desc, index);
        desc->n_used_entries++;
    }
    desc->n_used_entries -= tlb_entry_is_empty(&tn);
    qemu_spin_unlock(&tlb->c.lock);
    if (unlikely(check_growth) && current_cpu == cpu &&
        tlb_live_growth_enabled()) {
        async_run_on_cpu(cpu, tlb_grow_busy_index, RUN_ON_CPU_HOST_INT(mmu_idx));
    }
}

void tlb_set_page_with_attrs(CPUState *cpu, vaddr addr,
                             hwaddr paddr, MemTxAttrs attrs, int prot,
                             int mmu_idx, vaddr size)
{
    CPUTLBEntryFull full = {
        .phys_addr = paddr,
        .attrs = attrs,
        .prot = prot,
        .lg_page_size = ctz64(size)
    };

    assert(is_power_of_2(size));
    tlb_set_page_full(cpu, mmu_idx, addr, &full);
}

void tlb_set_page(CPUState *cpu, vaddr addr,
                  hwaddr paddr, int prot,
                  int mmu_idx, vaddr size)
{
    tlb_set_page_with_attrs(cpu, addr, paddr, MEMTXATTRS_UNSPECIFIED,
                            prot, mmu_idx, size);
}

/**
 * tlb_hit_page: return true if page aligned @addr is a hit against the
 * TLB entry @tlb_addr
 *
 * @addr: virtual address to test (must be page aligned)
 * @tlb_addr: TLB entry address (a CPUTLBEntry addr_read/write/code value)
 */
static inline bool tlb_hit_page(uint64_t tlb_addr, vaddr addr)
{
    return addr == (tlb_addr & (TARGET_PAGE_MASK | TLB_INVALID_MASK));
}

/**
 * tlb_hit: return true if @addr is a hit against the TLB entry @tlb_addr
 *
 * @addr: virtual address to test (need not be page aligned)
 * @tlb_addr: TLB entry address (a CPUTLBEntry addr_read/write/code value)
 */
static inline bool tlb_hit(uint64_t tlb_addr, vaddr addr)
{
    return tlb_hit_page(tlb_addr, addr & TARGET_PAGE_MASK);
}

/*
 * Note: tlb_fill_align() can trigger a resize of the TLB.
 * This means that all of the caller's prior references to the TLB table
 * (e.g. CPUTLBEntry pointers) must be discarded and looked up again
 * (e.g. via tlb_entry()).
 */
static bool tlb_fill_align(CPUState *cpu, vaddr addr, MMUAccessType type,
                           int mmu_idx, MemOp memop, int size,
                           bool probe, uintptr_t ra)
{
    const TCGCPUOps *ops = cpu->cc->tcg_ops;
    CPUTLBEntryFull full;

    if (ops->tlb_fill_align) {
        if (ops->tlb_fill_align(cpu, &full, addr, type, mmu_idx,
                                memop, size, probe, ra)) {
            tlb_set_page_full(cpu, mmu_idx, addr, &full);
            return true;
        }
    } else {
        /* Legacy behaviour is alignment before paging. */
        if (addr & ((1u << memop_alignment_bits(memop)) - 1)) {
            ops->do_unaligned_access(cpu, addr, type, mmu_idx, ra);
        }
        if (ops->tlb_fill(cpu, addr, size, type, mmu_idx, probe, ra)) {
            return true;
        }
    }
    assert(probe);
    return false;
}

static inline void cpu_unaligned_access(CPUState *cpu, vaddr addr,
                                        MMUAccessType access_type,
                                        int mmu_idx, uintptr_t retaddr)
{
    cpu->cc->tcg_ops->do_unaligned_access(cpu, addr, access_type,
                                          mmu_idx, retaddr);
}

static MemoryRegionSection *
io_prepare(hwaddr *out_offset, CPUState *cpu, CPUTLBEntryFull *full,
           vaddr addr, uintptr_t retaddr)
{
    MemoryRegionSection *section;
    hwaddr mr_offset;

    section = full->section;
    mr_offset = full->xlat_offset + addr;
    cpu->mem_io_pc = retaddr;
    if (!cpu->neg.can_do_io) {
        cpu_io_recompile(cpu, retaddr);
    }

    *out_offset = mr_offset;
    return section;
}

static void io_failed(CPUState *cpu, CPUTLBEntryFull *full, vaddr addr,
                      unsigned size, MMUAccessType access_type, int mmu_idx,
                      MemTxResult response, uintptr_t retaddr)
{
    if (!cpu->ignore_memory_transaction_failures
        && cpu->cc->tcg_ops->do_transaction_failed) {
        hwaddr physaddr = full->phys_addr | (addr & ~TARGET_PAGE_MASK);

        cpu->cc->tcg_ops->do_transaction_failed(cpu, physaddr, addr, size,
                                                access_type, mmu_idx,
                                                full->attrs, response, retaddr);
    }
}

/* A hint only: never retain a translation, permission or CPU pointer.
 * Four consecutive swaps in the same pair of slots indicate ping-pong.
 * Promote every eighth subsequent hit so a new hot page reaches the JIT
 * direct table even if the old page is never used again. */
static bool tlb_defer_promotion(CPUState *cpu, size_t mmu_idx, size_t index,
                                size_t vidx, size_t generation)
{
    static __thread struct {
        int mode, cpu_index;
        size_t mmu_idx, index, vidx, generation;
        unsigned hits;
        bool report;
    } hint;

    if (unlikely(!hint.mode)) {
        const char *v = getenv("VPHONE_TLB_VICTIM_REUSE");
        bool enable = v && *v ? !strcmp(v, "1") : vphone_tcg_defaults();
        hint.mode = enable ? 1 : -1;
        hint.report = !g_strcmp0(getenv("VPHONE_TLB_GROW_STATS"), "1");
    }
    if (hint.mode < 0) {
        return false;
    }
    if (hint.cpu_index != cpu->cpu_index || hint.mmu_idx != mmu_idx ||
        hint.index != index || hint.vidx != vidx ||
        hint.generation != generation) {
        hint.cpu_index = cpu->cpu_index;
        hint.mmu_idx = mmu_idx;
        hint.index = index;
        hint.vidx = vidx;
        hint.generation = generation;
        hint.hits = 0;
    }
    if (++hint.hits <= 4) {
        return false;
    }
    if (hint.hits == 12) {
        hint.hits = 4;
        return false;
    }
    if (unlikely(hint.report)) {
        hint.report = false;
        info_report("TLB victim reuse cpu=%d idx=%zu slot=%zu victim=%zu",
                    cpu->cpu_index, mmu_idx, index, vidx);
    }
    return true;
}

/* Optimize the saturated ring without probing unused slots on a cold TLB. */
static inline unsigned tlb_victim_index(CPUTLBDesc *d, MMUAccessType type,
                                         vaddr page)
{
    if (d->vindex >= CPU_VTLB_SIZE) {
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__) && __GNUC__ >= 8
#pragma GCC unroll 8
#endif
        for (unsigned i = 0; i < CPU_VTLB_SIZE; i++) {
            if (tlb_read_idx(&d->vtable[i], type) == page) {
                return i;
            }
        }
    } else {
        for (unsigned i = 0; i < d->vindex; i++) {
            if (tlb_read_idx(&d->vtable[i], type) == page) {
                return i;
            }
        }
    }
    return CPU_VTLB_SIZE;
}

/* Return the matching entry. Probes, split accesses and atomic helpers
 * require the translation to be promoted into the direct table. */
static CPUTLBEntry *victim_tlb_lookup(CPUState *cpu, size_t mmu_idx, size_t index,
                                      MMUAccessType access_type, vaddr page,
                                      bool allow_reuse)
{
    CPUTLBDesc *d = &cpu->neg.tlb.d[mmu_idx];
    unsigned vidx = tlb_victim_index(d, access_type, page);

    assert_cpu_is_self(cpu);
    if (vidx == CPU_VTLB_SIZE) {
        return NULL;
    }
    CPUTLBEntry *vtlb = &d->vtable[vidx];
    CPUTLBDescFast *fast = cpu_tlb_fast(cpu, mmu_idx);
    CPUTLBEntry tmptlb, *tlb = &fast->table[index];
    bool split = false;

    /* Only this CPU moves entries. Remote dirty reset updates
     * addr_write atomically in both tables. The bare tag above
     * excludes MMIO, watchpoints, slow flags and NOTDIRTY. */
    if (allow_reuse && TARGET_PAGE_BITS == 14 &&
        tlb->addr_read != UINTPTR_MAX &&
        !d->vfulltlb[vidx].slow_flags[access_type] &&
        tlb_defer_promotion(cpu, mmu_idx, index, vidx, d->vindex)) {
        if (!tlb_note_conflict(d, tlb, page, tlb_n_entries(fast))) {
            return vtlb;
        }
        /* The threshold hit must still schedule live growth. */
        split = true;
    }

    qemu_spin_lock(&cpu->neg.tlb.c.lock);
    tlb_shadow_replace(fast, tlb->addr_read, page);
    CPUTLBEntryFull *f1 = &d->fulltlb[index];
    CPUTLBEntryFull *f2 = &d->vfulltlb[vidx];
    if (tlb_entry_is_empty(tlb)) {
        tlb_record_fill(&cpu->neg.tlb.d[mmu_idx], index);
        tlb_n_used_entries_inc(cpu, mmu_idx);
        *f1 = *f2;
    } else {
        if (!split) {
            split = tlb_note_conflict(d, tlb, page, tlb_n_entries(fast));
        }
        CPUTLBEntryFull tmpf = *f1;
        *f1 = *f2;
        *f2 = tmpf;
    }
    tmptlb = *tlb;
    *tlb = *vtlb;
    *vtlb = tmptlb;
    qemu_spin_unlock(&cpu->neg.tlb.c.lock);
    if (unlikely(split) && current_cpu == cpu &&
        tlb_live_growth_enabled() &&
        g_strcmp0(getenv("VPHONE_TLB_CONFLICT_GROW"), "0")) {
        async_run_on_cpu(cpu, tlb_grow_conflicts,
                         RUN_ON_CPU_HOST_INT(mmu_idx));
    }
    return tlb;
}

static bool victim_tlb_hit(CPUState *cpu, size_t mmu_idx, size_t index,
                           MMUAccessType access_type, vaddr page)
{
    return victim_tlb_lookup(cpu, mmu_idx, index, access_type,
                             page, false) != NULL;
}

static void notdirty_write(CPUState *cpu, vaddr mem_vaddr, unsigned size,
                           CPUTLBEntryFull *full, uintptr_t retaddr)
{
    ram_addr_t ram_addr = mem_vaddr + full->xlat_offset;

    trace_memory_notdirty_write_access(mem_vaddr, ram_addr, size);

    if (!cpu_physical_memory_get_dirty_flag(ram_addr, DIRTY_MEMORY_CODE)) {
        tb_invalidate_phys_range_fast(cpu, ram_addr, size, retaddr);
    }

    /*
     * Set both VGA and migration bits for simplicity and to remove
     * the notdirty callback faster.
     */
    cpu_physical_memory_set_dirty_range(ram_addr, size, DIRTY_CLIENTS_NOCODE);

    /* We remove the notdirty callback only if the code has been flushed. */
    if (!cpu_physical_memory_is_clean(ram_addr)) {
        trace_memory_notdirty_set_dirty(mem_vaddr);
        tlb_set_dirty(cpu, mem_vaddr);
    }
}

static int probe_access_internal(CPUState *cpu, vaddr addr,
                                 int fault_size, MMUAccessType access_type,
                                 int mmu_idx, bool nonfault,
                                 void **phost, CPUTLBEntryFull **pfull,
                                 uintptr_t retaddr, bool need_full)
{
    /* Metadata consumers (notably PTW and instruction fetch) must still
     * get the actual full entry. Flag-only callers need it on slow hits. */
    if (!need_full && cpu_tlb_fast(cpu, mmu_idx)->linear.r_limit) {
        void *ptr = physmap_host(cpu, mmu_idx, addr, access_type, fault_size);

        if (ptr) {
            *phost = ptr;
            *pfull = NULL;
            return 0;
        }
    }

    uintptr_t index = tlb_index(cpu, mmu_idx, addr);
    CPUTLBEntry *entry = &cpu_tlb_fast(cpu, mmu_idx)->table[index];
    uint64_t tlb_addr = tlb_read_idx(entry, access_type);
    vaddr page_addr = addr & TARGET_PAGE_MASK;
    int flags = TLB_FLAGS_MASK & ~TLB_FORCE_SLOW;
    CPUTLBEntryFull *full;

    if (unlikely(!tlb_hit_page(tlb_addr, page_addr))) {
        if (!victim_tlb_hit(cpu, mmu_idx, index, access_type, page_addr)) {
            if (!tlb_fill_align(cpu, addr, access_type, mmu_idx,
                                0, fault_size, nonfault, retaddr)) {
                /* Non-faulting page table read failed.  */
                *phost = NULL;
                *pfull = NULL;
                return TLB_INVALID_MASK;
            }

            /* TLB resize via tlb_fill_align may have moved the entry.  */
            index = tlb_index(cpu, mmu_idx, addr);
            entry = &cpu_tlb_fast(cpu, mmu_idx)->table[index];

            /*
             * With PAGE_WRITE_INV, we set TLB_INVALID_MASK immediately,
             * to force the next access through tlb_fill_align.  We've just
             * called tlb_fill_align, so we know that this entry *is* valid.
             */
            flags &= ~TLB_INVALID_MASK;
        }
        tlb_addr = tlb_read_idx(entry, access_type);
    }
    flags &= tlb_addr;

    *pfull = full = &cpu->neg.tlb.d[mmu_idx].fulltlb[index];
    if (unlikely(tlb_addr & TLB_FORCE_SLOW)) {
        flags |= full->slow_flags[access_type];
    }

    /* Fold all "mmio-like" bits into TLB_MMIO.  This is not RAM.  */
    if (unlikely(flags & ~(TLB_WATCHPOINT | TLB_NOTDIRTY | TLB_CHECK_ALIGNED))) {
        *phost = NULL;
        return TLB_MMIO;
    }

    /* Everything else is RAM. */
    *phost = (void *)((uintptr_t)addr + entry->addend);
    return flags;
}

int probe_access_full(CPUArchState *env, vaddr addr, int size,
                      MMUAccessType access_type, int mmu_idx,
                      bool nonfault, void **phost, CPUTLBEntryFull **pfull,
                      uintptr_t retaddr)
{
    int flags = probe_access_internal(env_cpu(env), addr, size, access_type,
                                      mmu_idx, nonfault, phost, pfull,
                                      retaddr, true);

    /* Handle clean RAM pages.  */
    if (unlikely(flags & TLB_NOTDIRTY)) {
        int dirtysize = size == 0 ? 1 : size;
        notdirty_write(env_cpu(env), addr, dirtysize, *pfull, retaddr);
        flags &= ~TLB_NOTDIRTY;
    }

    return flags;
}

int probe_access_full_mmu(CPUArchState *env, vaddr addr, int size,
                          MMUAccessType access_type, int mmu_idx,
                          void **phost, CPUTLBEntryFull **pfull)
{
    void *discard_phost;
    CPUTLBEntryFull *discard_tlb;

    /* privately handle users that don't need full results */
    phost = phost ? phost : &discard_phost;
    pfull = pfull ? pfull : &discard_tlb;

    int flags = probe_access_internal(env_cpu(env), addr, size, access_type,
                                      mmu_idx, true, phost, pfull, 0, true);

    /* Handle clean RAM pages.  */
    if (unlikely(flags & TLB_NOTDIRTY)) {
        int dirtysize = size == 0 ? 1 : size;
        notdirty_write(env_cpu(env), addr, dirtysize, *pfull, 0);
        flags &= ~TLB_NOTDIRTY;
    }

    return flags;
}

int probe_access_flags(CPUArchState *env, vaddr addr, int size,
                       MMUAccessType access_type, int mmu_idx,
                       bool nonfault, void **phost, uintptr_t retaddr)
{
    CPUTLBEntryFull *full;
    int flags;

    assert(-(addr | TARGET_PAGE_MASK) >= size);

    flags = probe_access_internal(env_cpu(env), addr, size, access_type,
                                  mmu_idx, nonfault, phost, &full,
                                  retaddr, false);

    /* Handle clean RAM pages. */
    if (unlikely(flags & TLB_NOTDIRTY)) {
        int dirtysize = size == 0 ? 1 : size;
        notdirty_write(env_cpu(env), addr, dirtysize, full, retaddr);
        flags &= ~TLB_NOTDIRTY;
    }

    return flags;
}

void *probe_access(CPUArchState *env, vaddr addr, int size,
                   MMUAccessType access_type, int mmu_idx, uintptr_t retaddr)
{
    CPUTLBEntryFull *full;
    void *host;
    int flags;

    assert(-(addr | TARGET_PAGE_MASK) >= size);

    flags = probe_access_internal(env_cpu(env), addr, size, access_type,
                                  mmu_idx, false, &host, &full, retaddr, false);

    /* Per the interface, size == 0 merely faults the access. */
    if (size == 0) {
        return NULL;
    }

    if (unlikely(flags & (TLB_NOTDIRTY | TLB_WATCHPOINT))) {
        /* Handle watchpoints.  */
        if (flags & TLB_WATCHPOINT) {
            int wp_access = (access_type == MMU_DATA_STORE
                             ? BP_MEM_WRITE : BP_MEM_READ);
            cpu_check_watchpoint(env_cpu(env), addr, size,
                                 full->attrs, wp_access, retaddr);
        }

        /* Handle clean RAM pages.  */
        if (flags & TLB_NOTDIRTY) {
            notdirty_write(env_cpu(env), addr, size, full, retaddr);
        }
    }

    return host;
}

void *tlb_vaddr_to_host(CPUArchState *env, vaddr addr,
                        MMUAccessType access_type, int mmu_idx)
{
    CPUTLBEntryFull *full;
    void *host;
    int flags;

    flags = probe_access_internal(env_cpu(env), addr, 0, access_type,
                                  mmu_idx, true, &host, &full, 0, false);

    /* No combination of flags are expected by the caller. */
    return flags ? NULL : host;
}

/*
 * Return a ram_addr_t for the virtual address for execution.
 *
 * Return -1 if we can't translate and execute from an entire page
 * of RAM.  This will force us to execute by loading and translating
 * one insn at a time, without caching.
 *
 * NOTE: This function will trigger an exception if the page is
 * not executable.
 */
tb_page_addr_t get_page_addr_code_hostp(CPUArchState *env, vaddr addr,
                                        void **hostp)
{
    CPUTLBEntryFull *full;
    void *p;

    (void)probe_access_internal(env_cpu(env), addr, 1, MMU_INST_FETCH,
                                cpu_mmu_index(env_cpu(env), true), false,
                                hostp, &full, 0, true);

    p = *hostp;
    if (p == NULL) {
        return -1;
    }

    if (full->lg_page_size < TARGET_PAGE_BITS) {
        *hostp = NULL;
        return -1;
    }

    return qemu_ram_addr_from_host_nofail(p);
}

/*
 * vphone-linux: make sure @cpu's softmmu TLB, in its current code MMU index,
 * holds a plain code entry for @addr's page (no fault is raised: a page that
 * cannot be executed is left alone). A checked cross-page link (translate-a64.c) tests this entry;
 * TB lookups that hit the jump cache never fill it, so after a TLB flush
 * (every address space switch) such a link would otherwise keep taking the
 * slow way until something else filled the entry.
 */
void vphone_tlb_fill_code(CPUState *cpu, vaddr addr)
{
    int mmu_idx = cpu_mmu_index(cpu, true);
    CPUTLBEntry *entry = tlb_entry(cpu, mmu_idx, addr);
    CPUTLBEntryFull *full;
    void *host;

    if (likely(tlb_read_idx(entry, MMU_INST_FETCH) == (addr & TARGET_PAGE_MASK))) {
        return;
    }
    (void)probe_access_internal(cpu, addr, 0, MMU_INST_FETCH, mmu_idx, true,
                                &host, &full, 0, true);
}

/* Load/store with atomicity primitives. */
#include "ldst_atomicity.c.inc"

/*
 * Probe for a load/store operation.
 * Return the host address and into @flags.
 */

typedef struct MMULookupPageData {
    CPUTLBEntryFull *full;
    void *haddr;
    vaddr addr;
    int flags;
    int size;
} MMULookupPageData;

typedef struct MMULookupLocals {
    MMULookupPageData page[2];
    MemOp memop;
    int mmu_idx;
} MMULookupLocals;

#include "qemu/sinapis-shadow-tcg.h"
#ifdef SINAPIS_SHADOW_PROBE
#include "sinapis-shadow.c.inc"
#endif

/**
 * mmu_lookup1: translate one page
 * @cpu: generic cpu state
 * @data: lookup parameters
 * @memop: memory operation for the access, or 0
 * @mmu_idx: virtual address context
 * @access_type: load/store/code
 * @ra: return address into tcg generated code, or 0
 * @first: first page of the access, with the original size and MemOp
 *
 * Resolve the translation for the one page at @data.addr, filling in
 * the rest of @data with the results.  If the translation fails,
 * tlb_fill_align will longjmp out.  Return true if the softmmu tlb for
 * @mmu_idx may have resized.
 */
static inline QEMU_ALWAYS_INLINE
bool mmu_lookup1(CPUState *cpu, MMULookupPageData *data, MemOp memop,
                 int mmu_idx, MMUAccessType access_type, uintptr_t ra,
                 bool first)
{
    vaddr addr = data->addr;
    uintptr_t index = tlb_index(cpu, mmu_idx, addr);
    CPUTLBEntry *entry = &cpu_tlb_fast(cpu, mmu_idx)->table[index];
    uint64_t tlb_addr = tlb_read_idx(entry, access_type);
    bool maybe_resized = false;
    CPUTLBEntryFull *full;
    int flags;

    /* If the TLB entry is for a different page, reload and try again.  */
    if (unlikely(!tlb_hit(tlb_addr, addr))) {
        bool reuse = first && access_type != MMU_INST_FETCH &&
                     !(addr & (data->size - 1));
#ifdef SINAPIS_SHADOW_PROBE
        /* Shadow fills require a direct entry for this VA. */
        reuse &= !sinapis_shadow.probes;
#endif
        if (reuse && cpu_tlb_fast(cpu, mmu_idx)->linear.r_limit &&
            !(addr & ((1u << memop_alignment_bits(memop)) - 1))) {
            void *ptr = physmap_host(cpu, mmu_idx, addr, access_type,
                                     data->size);
            if (ptr) {
                data->full = NULL;
                data->flags = 0;
                data->haddr = ptr;
                return false;
            }
        }
        CPUTLBEntry *hit = victim_tlb_lookup(cpu, mmu_idx, index, access_type,
                                             addr & TARGET_PAGE_MASK, reuse);
        if (!hit) {
            tlb_fill_align(cpu, addr, access_type, mmu_idx,
                           memop, data->size, false, ra);
            maybe_resized = true;
            index = tlb_index(cpu, mmu_idx, addr);
            entry = &cpu_tlb_fast(cpu, mmu_idx)->table[index];
        } else if (hit != entry) {
            CPUTLBDesc *d = &cpu->neg.tlb.d[mmu_idx];
            full = &d->vfulltlb[hit - d->vtable];
            entry = hit;
            /* Recheck remote dirty protection like a direct hit. */
            tlb_addr = tlb_read_idx(entry, access_type);
            goto check_flags;
        }
        tlb_addr = tlb_read_idx(entry, access_type) & ~TLB_INVALID_MASK;
    }

    full = &cpu->neg.tlb.d[mmu_idx].fulltlb[index];
 check_flags:
    /* Test the final tag, including the reload after a victim hit. */
    if (likely(!(tlb_addr & TLB_FLAGS_MASK)) && !(memop & MO_AMASK)) {
        flags = 0;
        goto done;
    }
    flags = tlb_addr & (TLB_FLAGS_MASK & ~TLB_FORCE_SLOW);
    if (unlikely(tlb_addr & TLB_FORCE_SLOW)) {
        flags |= full->slow_flags[access_type];
    }

    if (likely(!maybe_resized)) {
        /* Alignment has not been checked by tlb_fill_align. */
        int a_bits = memop_alignment_bits(memop);

        /*
         * This alignment check differs from the one above, in that this is
         * based on the atomicity of the operation. The intended use case is
         * the ARM memory type field of each PTE, where access to pages with
         * Device memory type require alignment.
         */
        if (unlikely(flags & TLB_CHECK_ALIGNED)) {
            int at_bits = memop_atomicity_bits(memop);
            a_bits = MAX(a_bits, at_bits);
        }
        if (unlikely(addr & ((1 << a_bits) - 1))) {
            cpu_unaligned_access(cpu, addr, access_type, mmu_idx, ra);
        }
    }

 done:
    data->full = full;
    data->flags = flags;
    /* Compute haddr speculatively; depending on flags it might be invalid. */
    data->haddr = (void *)((uintptr_t)addr + entry->addend);

    return maybe_resized;
}

/**
 * mmu_watch_or_dirty
 * @cpu: generic cpu state
 * @data: lookup parameters
 * @access_type: load/store/code
 * @ra: return address into tcg generated code, or 0
 *
 * Trigger watchpoints for @data.addr:@data.size;
 * record writes to protected clean pages.
 */
static void mmu_watch_or_dirty(CPUState *cpu, MMULookupPageData *data,
                               MMUAccessType access_type, uintptr_t ra)
{
    CPUTLBEntryFull *full = data->full;
    vaddr addr = data->addr;
    int flags = data->flags;
    int size = data->size;

    /* On watchpoint hit, this will longjmp out.  */
    if (flags & TLB_WATCHPOINT) {
        int wp = access_type == MMU_DATA_STORE ? BP_MEM_WRITE : BP_MEM_READ;
        cpu_check_watchpoint(cpu, addr, size, full->attrs, wp, ra);
        flags &= ~TLB_WATCHPOINT;
    }

    /* Note that notdirty is only set for writes. */
    if (flags & TLB_NOTDIRTY) {
        notdirty_write(cpu, addr, size, full, ra);
        flags &= ~TLB_NOTDIRTY;
    }
    data->flags = flags;
}

/**
 * mmu_lookup: translate page(s)
 * @cpu: generic cpu state
 * @addr: virtual address
 * @oi: combined mmu_idx and MemOp
 * @ra: return address into tcg generated code, or 0
 * @access_type: load/store/code
 * @l: output result
 *
 * Resolve the translation for the page(s) beginning at @addr, for MemOp.size
 * bytes.  Return true if the lookup crosses a page boundary.
 */
static bool mmu_lookup(CPUState *cpu, vaddr addr, MemOpIdx oi,
                       uintptr_t ra, MMUAccessType type, MMULookupLocals *l)
{
    bool crosspage;
    vaddr last;
    int flags;

    l->memop = get_memop(oi);
    l->mmu_idx = get_mmuidx(oi);

    tcg_debug_assert(l->mmu_idx < NB_MMU_MODES);

    l->page[0].addr = addr;
    l->page[0].size = memop_size(l->memop);
    l->page[1].addr = 0;
    l->page[1].size = 0;

    /* Lookup and recognize exceptions from the first page. */
    mmu_lookup1(cpu, &l->page[0], l->memop, l->mmu_idx, type, ra, true);

    last = addr + l->page[0].size - 1;
    crosspage = (addr ^ last) & TARGET_PAGE_MASK;
    if (likely(!crosspage)) {
        flags = l->page[0].flags;
        if (unlikely(flags & (TLB_WATCHPOINT | TLB_NOTDIRTY))) {
            mmu_watch_or_dirty(cpu, &l->page[0], type, ra);
        }
        if (unlikely(flags & TLB_BSWAP)) {
            l->memop ^= MO_BSWAP;
        }
#ifdef SINAPIS_SHADOW_PROBE
        /* Keep the original flags. In particular, a first dirty or
         * code-protected write must not authorize the following stores. */
        if (unlikely(sinapis_shadow.probes) && !flags && l->page[0].size <= 16 &&
            (type == MMU_DATA_LOAD ||
             (type == MMU_DATA_STORE && sinapis_shadow.rw))) {
            sinapis_shadow_lookup(cpu, l, type);
        }
#endif
    } else {
        /* Finish compute of page crossing. */
        vaddr addr1 = last & TARGET_PAGE_MASK;
        int size0 = addr1 - addr;
        l->page[1].size = l->page[0].size - size0;
        l->page[0].size = size0;
        l->page[1].addr = cpu->cc->tcg_ops->pointer_wrap(cpu, l->mmu_idx,
                                                         addr1, addr);

        /*
         * Lookup and recognize exceptions from the second page.
         * If the lookup potentially resized the table, refresh the
         * first CPUTLBEntryFull pointer.
         */
        if (mmu_lookup1(cpu, &l->page[1], 0, l->mmu_idx, type, ra, false)) {
            uintptr_t index = tlb_index(cpu, l->mmu_idx, addr);
            l->page[0].full = &cpu->neg.tlb.d[l->mmu_idx].fulltlb[index];
        }

        flags = l->page[0].flags | l->page[1].flags;
        if (unlikely(flags & (TLB_WATCHPOINT | TLB_NOTDIRTY))) {
            mmu_watch_or_dirty(cpu, &l->page[0], type, ra);
            mmu_watch_or_dirty(cpu, &l->page[1], type, ra);
        }

        /*
         * Since target/sparc is the only user of TLB_BSWAP, and all
         * Sparc accesses are aligned, any treatment across two pages
         * would be arbitrary.  Refuse it until there's a use.
         */
        tcg_debug_assert((flags & TLB_BSWAP) == 0);
    }

    return crosspage;
}

/*
 * Probe for an atomic operation.  Do not allow unaligned operations,
 * or io operations to proceed.  Return the host address.
 */
static void *atomic_mmu_lookup(CPUState *cpu, vaddr addr, MemOpIdx oi,
                               int size, uintptr_t retaddr)
{
    uintptr_t mmu_idx = get_mmuidx(oi);
    MemOp mop = get_memop(oi);
    uintptr_t index;
    CPUTLBEntry *tlbe;
    vaddr tlb_addr;
    void *hostaddr;
    CPUTLBEntryFull *full;
    bool did_tlb_fill = false;

    tcg_debug_assert(mmu_idx < NB_MMU_MODES);

    /* Adjust the given return address.  */
    retaddr -= GETPC_ADJ;

    index = tlb_index(cpu, mmu_idx, addr);
    tlbe = tlb_entry(cpu, mmu_idx, addr);

    /* Check TLB entry and enforce page permissions.  */
    tlb_addr = tlb_addr_write(tlbe);
    if (unlikely(!tlb_hit(tlb_addr, addr))) {
        if (!victim_tlb_hit(cpu, mmu_idx, index, MMU_DATA_STORE,
                            addr & TARGET_PAGE_MASK)) {
            tlb_fill_align(cpu, addr, MMU_DATA_STORE, mmu_idx,
                           mop, size, false, retaddr);
            did_tlb_fill = true;
            index = tlb_index(cpu, mmu_idx, addr);
            tlbe = tlb_entry(cpu, mmu_idx, addr);
        }
        tlb_addr = tlb_addr_write(tlbe) & ~TLB_INVALID_MASK;
    }

    /*
     * Let the guest notice RMW on a write-only page.
     * We have just verified that the page is writable.
     * Subpage lookups may have left TLB_INVALID_MASK set,
     * but addr_read will only be -1 if PAGE_READ was unset.
     */
    if (unlikely(tlbe->addr_read == -1)) {
        tlb_fill_align(cpu, addr, MMU_DATA_LOAD, mmu_idx,
                       0, size, false, retaddr);
        /*
         * Since we don't support reads and writes to different
         * addresses, and we do have the proper page loaded for
         * write, this shouldn't ever return.
         */
        assert_not_reached();
    }

    /* Enforce guest required alignment, if not handled by tlb_fill_align. */
    if (!did_tlb_fill && (addr & ((1 << memop_alignment_bits(mop)) - 1))) {
        cpu_unaligned_access(cpu, addr, MMU_DATA_STORE, mmu_idx, retaddr);
    }

    /* Enforce qemu required alignment.  */
    if (unlikely(addr & (size - 1))) {
        /*
         * We get here if guest alignment was not requested, or was not
         * enforced by cpu_unaligned_access or tlb_fill_align above.
         * We might widen the access and emulate, but for now
         * mark an exception and exit the cpu loop.
         */
        goto stop_the_world;
    }

    /* Finish collecting tlb flags for both read and write. */
    full = &cpu->neg.tlb.d[mmu_idx].fulltlb[index];
    tlb_addr |= tlbe->addr_read;
    tlb_addr &= TLB_FLAGS_MASK & ~TLB_FORCE_SLOW;
    tlb_addr |= full->slow_flags[MMU_DATA_STORE];
    tlb_addr |= full->slow_flags[MMU_DATA_LOAD];

    /* Notice an IO access or a needs-MMU-lookup access */
    if (unlikely(tlb_addr & (TLB_MMIO | TLB_DISCARD_WRITE))) {
        /* There's really nothing that can be done to
           support this apart from stop-the-world.  */
        goto stop_the_world;
    }

    hostaddr = (void *)((uintptr_t)addr + tlbe->addend);

    if (unlikely(tlb_addr & TLB_NOTDIRTY)) {
        notdirty_write(cpu, addr, size, full, retaddr);
    }

    if (unlikely(tlb_addr & TLB_WATCHPOINT)) {
        int wp_flags = 0;

        if (full->slow_flags[MMU_DATA_STORE] & TLB_WATCHPOINT) {
            wp_flags |= BP_MEM_WRITE;
        }
        if (full->slow_flags[MMU_DATA_LOAD] & TLB_WATCHPOINT) {
            wp_flags |= BP_MEM_READ;
        }
        cpu_check_watchpoint(cpu, addr, size,
                             full->attrs, wp_flags, retaddr);
    }

    return hostaddr;

 stop_the_world:
    cpu_loop_exit_atomic(cpu, retaddr);
}

/*
 * Load Helpers
 *
 * We support two different access types. SOFTMMU_CODE_ACCESS is
 * specifically for reading instructions from system memory. It is
 * called by the translation loop and in some helpers where the code
 * is disassembled. It shouldn't be called directly by guest code.
 *
 * For the benefit of TCG generated code, we want to avoid the
 * complication of ABI-specific return type promotion and always
 * return a value extended to the register size of the host. This is
 * tcg_target_long, except in the case of a 32-bit host and 64-bit
 * data, and for that we always have uint64_t.
 *
 * We don't bother with this widened value for SOFTMMU_CODE_ACCESS.
 */

/*
 * On vresearch101 only Apple-PV advertises lockless I/O. A FIFO doorbell
 * can synchronously wait for the renderer. Do not hold the BQL over that
 * wait: USB input, timers and the GPU interrupt BH need it to make progress.
 * As in address_space_rw, the device handles its own locking. Keep split
 * accesses serialized and leave any lock held by the caller alone.
 */
static bool vphone_lockless_mmio(MemoryRegion *mr, hwaddr offset,
                                 vaddr addr, int size)
{
    static __thread int enabled;

    if (!mr->lockless_io || size != 4 || ((offset | addr) & 3) ||
        mr->flush_coalesced_mmio || icount_enabled()) {
        return false;
    }
    if (unlikely(!enabled)) {
        enabled = vphone_tcg_defaults() &&
                  g_strcmp0(g_getenv("SINAPIS_APPLE_GFX_BQL"), "1") ? 1 : -1;
    }
    return enabled > 0;
}

/**
 * do_ld_mmio_beN:
 * @cpu: generic cpu state
 * @full: page parameters
 * @ret_be: accumulated data
 * @addr: virtual address
 * @size: number of bytes
 * @mmu_idx: virtual address context
 * @ra: return address into tcg generated code, or 0
 * Context: BQL held or a single lockless device access
 *
 * Load @size bytes from @addr, which is memory-mapped i/o.
 * The bytes are concatenated in big-endian order with @ret_be.
 */
static uint64_t int_ld_mmio_beN(CPUState *cpu, CPUTLBEntryFull *full,
                                uint64_t ret_be, vaddr addr, int size,
                                int mmu_idx, MMUAccessType type, uintptr_t ra,
                                MemoryRegion *mr, hwaddr mr_offset)
{
    do {
        MemOp this_mop;
        unsigned this_size;
        uint64_t val;
        MemTxResult r;

        /* Read aligned pieces up to 8 bytes. */
        this_mop = ctz32(size | (int)addr | 8);
        this_size = 1 << this_mop;
        this_mop |= MO_BE;

        r = memory_region_dispatch_read(mr, mr_offset, &val,
                                        this_mop, full->attrs);
        if (unlikely(r != MEMTX_OK)) {
            BQL_LOCK_GUARD();
            io_failed(cpu, full, addr, this_size, type, mmu_idx, r, ra);
        }
        if (this_size == 8) {
            return val;
        }

        ret_be = (ret_be << (this_size * 8)) | val;
        addr += this_size;
        mr_offset += this_size;
        size -= this_size;
    } while (size);

    return ret_be;
}

static uint64_t do_ld_mmio_beN(CPUState *cpu, CPUTLBEntryFull *full,
                               uint64_t ret_be, vaddr addr, int size,
                               int mmu_idx, MMUAccessType type, uintptr_t ra)
{
    MemoryRegionSection *section;
    MemoryRegion *mr;
    hwaddr mr_offset;

    tcg_debug_assert(size > 0 && size <= 8);

    section = io_prepare(&mr_offset, cpu, full, addr, ra);
    mr = section->mr;

    if (vphone_lockless_mmio(mr, mr_offset, addr, size)) {
        return int_ld_mmio_beN(cpu, full, ret_be, addr, size, mmu_idx,
                               type, ra, mr, mr_offset);
    }
    BQL_LOCK_GUARD();
    return int_ld_mmio_beN(cpu, full, ret_be, addr, size, mmu_idx,
                           type, ra, mr, mr_offset);
}

static Int128 do_ld16_mmio_beN(CPUState *cpu, CPUTLBEntryFull *full,
                               uint64_t ret_be, vaddr addr, int size,
                               int mmu_idx, uintptr_t ra)
{
    MemoryRegionSection *section;
    MemoryRegion *mr;
    hwaddr mr_offset;
    uint64_t a, b;

    tcg_debug_assert(size > 8 && size <= 16);

    section = io_prepare(&mr_offset, cpu, full, addr, ra);
    mr = section->mr;

    BQL_LOCK_GUARD();
    a = int_ld_mmio_beN(cpu, full, ret_be, addr, size - 8, mmu_idx,
                        MMU_DATA_LOAD, ra, mr, mr_offset);
    b = int_ld_mmio_beN(cpu, full, ret_be, addr + size - 8, 8, mmu_idx,
                        MMU_DATA_LOAD, ra, mr, mr_offset + size - 8);
    return int128_make128(b, a);
}

/**
 * do_ld_bytes_beN
 * @p: translation parameters
 * @ret_be: accumulated data
 *
 * Load @p->size bytes from @p->haddr, which is RAM.
 * Concatenate 1..7 bytes in big-endian order with @ret_be. Larger
 * fragments are split by do_ld16_beN. Each byte is touched once.
 */
static uint64_t do_ld_bytes_beN(MMULookupPageData *p, uint64_t ret_be)
{
    uint8_t *haddr = p->haddr;
    int size = p->size;

    tcg_debug_assert(size > 0 && size < 8);
    if (size & 4) {
        /* ldl_be_p returns int. Keep the previous bytes intact. */
        ret_be = (ret_be << 32) | (uint32_t)ldl_be_p(haddr);
        haddr += 4;
    }
    if (size & 2) {
        ret_be = (ret_be << 16) | lduw_be_p(haddr);
        haddr += 2;
    }
    if (size & 1) {
        ret_be = (ret_be << 8) | *haddr;
    }
    return ret_be;
}

/**
 * do_ld_parts_beN
 * @p: translation parameters
 * @ret_be: accumulated data
 *
 * As do_ld_bytes_beN, but atomically on each aligned part.
 */
static uint64_t do_ld_parts_beN(MMULookupPageData *p, uint64_t ret_be)
{
    void *haddr = p->haddr;
    int size = p->size;

    do {
        uint64_t x;
        int n;

        /*
         * Find minimum of alignment and size.
         * This is slightly stronger than required by MO_ATOM_SUBALIGN, which
         * would have only checked the low bits of addr|size once at the start,
         * but is just as easy.
         */
        switch (((uintptr_t)haddr | size) & 7) {
        case 4:
            x = cpu_to_be32(load_atomic4(haddr));
            ret_be = (ret_be << 32) | x;
            n = 4;
            break;
        case 2:
        case 6:
            x = cpu_to_be16(load_atomic2(haddr));
            ret_be = (ret_be << 16) | x;
            n = 2;
            break;
        default:
            x = *(uint8_t *)haddr;
            ret_be = (ret_be << 8) | x;
            n = 1;
            break;
        case 0:
            assert_not_reached();
        }
        haddr += n;
        size -= n;
    } while (size != 0);
    return ret_be;
}

/**
 * do_ld_parts_be4
 * @p: translation parameters
 * @ret_be: accumulated data
 *
 * As do_ld_bytes_beN, but with one atomic load.
 * Four aligned bytes are guaranteed to cover the load.
 */
static uint64_t do_ld_whole_be4(MMULookupPageData *p, uint64_t ret_be)
{
    int o = p->addr & 3;
    uint32_t x = load_atomic4(p->haddr - o);

    x = cpu_to_be32(x);
    x <<= o * 8;
    x >>= (4 - p->size) * 8;
    return (ret_be << (p->size * 8)) | x;
}

/**
 * do_ld_parts_be8
 * @p: translation parameters
 * @ret_be: accumulated data
 *
 * As do_ld_bytes_beN, but with one atomic load.
 * Eight aligned bytes are guaranteed to cover the load.
 */
static uint64_t do_ld_whole_be8(CPUState *cpu, uintptr_t ra,
                                MMULookupPageData *p, uint64_t ret_be)
{
    int o = p->addr & 7;
    uint64_t x = load_atomic8_or_exit(cpu, ra, p->haddr - o);

    x = cpu_to_be64(x);
    x <<= o * 8;
    x >>= (8 - p->size) * 8;
    return (ret_be << (p->size * 8)) | x;
}

/**
 * do_ld_parts_be16
 * @p: translation parameters
 * @ret_be: accumulated data
 *
 * As do_ld_bytes_beN, but with one atomic load.
 * 16 aligned bytes are guaranteed to cover the load.
 */
static Int128 do_ld_whole_be16(CPUState *cpu, uintptr_t ra,
                               MMULookupPageData *p, uint64_t ret_be)
{
    int o = p->addr & 15;
    Int128 x, y = load_atomic16_or_exit(cpu, ra, p->haddr - o);
    int size = p->size;

    if (!HOST_BIG_ENDIAN) {
        y = bswap128(y);
    }
    y = int128_lshift(y, o * 8);
    y = int128_urshift(y, (16 - size) * 8);
    x = int128_make64(ret_be);
    x = int128_lshift(x, size * 8);
    return int128_or(x, y);
}

/*
 * Wrapper for the above.
 */
static uint64_t do_ld_beN(CPUState *cpu, MMULookupPageData *p,
                          uint64_t ret_be, int mmu_idx, MMUAccessType type,
                          MemOp mop, uintptr_t ra)
{
    MemOp atom;
    unsigned tmp, half_size;

    if (unlikely(p->flags & TLB_MMIO)) {
        return do_ld_mmio_beN(cpu, p->full, ret_be, p->addr, p->size,
                              mmu_idx, type, ra);
    }

    /*
     * It is a given that we cross a page and therefore there is no
     * atomicity for the load as a whole, but subobjects may need attention.
     */
    atom = mop & MO_ATOM_MASK;
    switch (atom) {
    case MO_ATOM_SUBALIGN:
        return do_ld_parts_beN(p, ret_be);

    case MO_ATOM_IFALIGN_PAIR:
    case MO_ATOM_WITHIN16_PAIR:
        tmp = mop & MO_SIZE;
        tmp = tmp ? tmp - 1 : 0;
        half_size = 1 << tmp;
        if (atom == MO_ATOM_IFALIGN_PAIR
            ? p->size == half_size
            : p->size >= half_size) {
            if (!HAVE_al8_fast && p->size < 4) {
                return do_ld_whole_be4(p, ret_be);
            } else {
                return do_ld_whole_be8(cpu, ra, p, ret_be);
            }
        }
        /* fall through */

    case MO_ATOM_IFALIGN:
    case MO_ATOM_WITHIN16:
    case MO_ATOM_NONE:
        return do_ld_bytes_beN(p, ret_be);

    default:
        assert_not_reached();
    }
}

/*
 * Wrapper for the above, for 8 < size < 16.
 */
static Int128 do_ld16_beN(CPUState *cpu, MMULookupPageData *p,
                          uint64_t a, int mmu_idx, MemOp mop, uintptr_t ra)
{
    int size = p->size;
    uint64_t b;
    MemOp atom;

    if (unlikely(p->flags & TLB_MMIO)) {
        return do_ld16_mmio_beN(cpu, p->full, a, p->addr, size, mmu_idx, ra);
    }

    /*
     * It is a given that we cross a page and therefore there is no
     * atomicity for the load as a whole, but subobjects may need attention.
     */
    atom = mop & MO_ATOM_MASK;
    switch (atom) {
    case MO_ATOM_SUBALIGN:
        p->size = size - 8;
        a = do_ld_parts_beN(p, a);
        p->haddr += size - 8;
        p->size = 8;
        b = do_ld_parts_beN(p, 0);
        break;

    case MO_ATOM_WITHIN16_PAIR:
        /* Since size > 8, this is the half that must be atomic. */
        return do_ld_whole_be16(cpu, ra, p, a);

    case MO_ATOM_IFALIGN_PAIR:
        /*
         * Since size > 8, both halves are misaligned,
         * and so neither is atomic.
         */
    case MO_ATOM_IFALIGN:
    case MO_ATOM_WITHIN16:
    case MO_ATOM_NONE:
        p->size = size - 8;
        a = do_ld_bytes_beN(p, a);
        b = ldq_be_p(p->haddr + size - 8);
        break;

    default:
        assert_not_reached();
    }

    return int128_make128(b, a);
}

static uint8_t do_ld_1(CPUState *cpu, MMULookupPageData *p, int mmu_idx,
                       MMUAccessType type, uintptr_t ra)
{
    if (unlikely(p->flags & TLB_MMIO)) {
        return do_ld_mmio_beN(cpu, p->full, 0, p->addr, 1, mmu_idx, type, ra);
    } else {
        return *(uint8_t *)p->haddr;
    }
}

static uint16_t do_ld_2(CPUState *cpu, MMULookupPageData *p, int mmu_idx,
                        MMUAccessType type, MemOp memop, uintptr_t ra)
{
    uint16_t ret;

    if (unlikely(p->flags & TLB_MMIO)) {
        ret = do_ld_mmio_beN(cpu, p->full, 0, p->addr, 2, mmu_idx, type, ra);
        if ((memop & MO_BSWAP) == MO_LE) {
            ret = bswap16(ret);
        }
    } else {
        /* Perform the load host endian, then swap if necessary. */
        ret = load_atom_2(cpu, ra, p->haddr, memop);
        if (memop & MO_BSWAP) {
            ret = bswap16(ret);
        }
    }
    return ret;
}

static uint32_t do_ld_4(CPUState *cpu, MMULookupPageData *p, int mmu_idx,
                        MMUAccessType type, MemOp memop, uintptr_t ra)
{
    uint32_t ret;

    if (unlikely(p->flags & TLB_MMIO)) {
        ret = do_ld_mmio_beN(cpu, p->full, 0, p->addr, 4, mmu_idx, type, ra);
        if ((memop & MO_BSWAP) == MO_LE) {
            ret = bswap32(ret);
        }
    } else {
        /* Perform the load host endian. */
        ret = load_atom_4(cpu, ra, p->haddr, memop);
        if (memop & MO_BSWAP) {
            ret = bswap32(ret);
        }
    }
    return ret;
}

static uint64_t do_ld_8(CPUState *cpu, MMULookupPageData *p, int mmu_idx,
                        MMUAccessType type, MemOp memop, uintptr_t ra)
{
    uint64_t ret;

    if (unlikely(p->flags & TLB_MMIO)) {
        ret = do_ld_mmio_beN(cpu, p->full, 0, p->addr, 8, mmu_idx, type, ra);
        if ((memop & MO_BSWAP) == MO_LE) {
            ret = bswap64(ret);
        }
    } else {
        /* Perform the load host endian. */
        ret = load_atom_8(cpu, ra, p->haddr, memop);
        if (memop & MO_BSWAP) {
            ret = bswap64(ret);
        }
    }
    return ret;
}

static uint8_t do_ld1_mmu(CPUState *cpu, vaddr addr, MemOpIdx oi,
                          uintptr_t ra, MMUAccessType access_type)
{
    MMULookupLocals l;
    bool crosspage G_GNUC_UNUSED;

    cpu_req_mo(cpu, TCG_MO_LD_LD | TCG_MO_ST_LD);
    crosspage = mmu_lookup(cpu, addr, oi, ra, access_type, &l);
    tcg_debug_assert(!crosspage);

    return do_ld_1(cpu, &l.page[0], l.mmu_idx, access_type, ra);
}

static uint16_t do_ld2_mmu(CPUState *cpu, vaddr addr, MemOpIdx oi,
                           uintptr_t ra, MMUAccessType access_type)
{
    MMULookupLocals l;
    bool crosspage;
    uint16_t ret;
    uint8_t a, b;

    cpu_req_mo(cpu, TCG_MO_LD_LD | TCG_MO_ST_LD);
    crosspage = mmu_lookup(cpu, addr, oi, ra, access_type, &l);
    if (likely(!crosspage)) {
        return do_ld_2(cpu, &l.page[0], l.mmu_idx, access_type, l.memop, ra);
    }

    a = do_ld_1(cpu, &l.page[0], l.mmu_idx, access_type, ra);
    b = do_ld_1(cpu, &l.page[1], l.mmu_idx, access_type, ra);

    if ((l.memop & MO_BSWAP) == MO_LE) {
        ret = a | (b << 8);
    } else {
        ret = b | (a << 8);
    }
    return ret;
}

static uint32_t do_ld4_mmu(CPUState *cpu, vaddr addr, MemOpIdx oi,
                           uintptr_t ra, MMUAccessType access_type)
{
    MMULookupLocals l;
    bool crosspage;
    uint32_t ret;

    cpu_req_mo(cpu, TCG_MO_LD_LD | TCG_MO_ST_LD);
    crosspage = mmu_lookup(cpu, addr, oi, ra, access_type, &l);
    if (likely(!crosspage)) {
        return do_ld_4(cpu, &l.page[0], l.mmu_idx, access_type, l.memop, ra);
    }

    ret = do_ld_beN(cpu, &l.page[0], 0, l.mmu_idx, access_type, l.memop, ra);
    ret = do_ld_beN(cpu, &l.page[1], ret, l.mmu_idx, access_type, l.memop, ra);
    if ((l.memop & MO_BSWAP) == MO_LE) {
        ret = bswap32(ret);
    }
    return ret;
}

static uint64_t do_ld8_mmu(CPUState *cpu, vaddr addr, MemOpIdx oi,
                           uintptr_t ra, MMUAccessType access_type)
{
    MMULookupLocals l;
    bool crosspage;
    uint64_t ret;

    cpu_req_mo(cpu, TCG_MO_LD_LD | TCG_MO_ST_LD);
    crosspage = mmu_lookup(cpu, addr, oi, ra, access_type, &l);
    if (likely(!crosspage)) {
        return do_ld_8(cpu, &l.page[0], l.mmu_idx, access_type, l.memop, ra);
    }

    ret = do_ld_beN(cpu, &l.page[0], 0, l.mmu_idx, access_type, l.memop, ra);
    ret = do_ld_beN(cpu, &l.page[1], ret, l.mmu_idx, access_type, l.memop, ra);
    if ((l.memop & MO_BSWAP) == MO_LE) {
        ret = bswap64(ret);
    }
    return ret;
}

static Int128 do_ld16_mmu(CPUState *cpu, vaddr addr,
                          MemOpIdx oi, uintptr_t ra)
{
    MMULookupLocals l;
    bool crosspage;
    uint64_t a, b;
    Int128 ret;
    int first;

    cpu_req_mo(cpu, TCG_MO_LD_LD | TCG_MO_ST_LD);
    crosspage = mmu_lookup(cpu, addr, oi, ra, MMU_DATA_LOAD, &l);
    if (likely(!crosspage)) {
        if (unlikely(l.page[0].flags & TLB_MMIO)) {
            ret = do_ld16_mmio_beN(cpu, l.page[0].full, 0, addr, 16,
                                   l.mmu_idx, ra);
            if ((l.memop & MO_BSWAP) == MO_LE) {
                ret = bswap128(ret);
            }
        } else {
            /* Perform the load host endian. */
            ret = load_atom_16(cpu, ra, l.page[0].haddr, l.memop);
            if (l.memop & MO_BSWAP) {
                ret = bswap128(ret);
            }
        }
        return ret;
    }

    first = l.page[0].size;
    if (first == 8) {
        MemOp mop8 = (l.memop & ~MO_SIZE) | MO_64;

        a = do_ld_8(cpu, &l.page[0], l.mmu_idx, MMU_DATA_LOAD, mop8, ra);
        b = do_ld_8(cpu, &l.page[1], l.mmu_idx, MMU_DATA_LOAD, mop8, ra);
        if ((mop8 & MO_BSWAP) == MO_LE) {
            ret = int128_make128(a, b);
        } else {
            ret = int128_make128(b, a);
        }
        return ret;
    }

    if (first < 8) {
        a = do_ld_beN(cpu, &l.page[0], 0, l.mmu_idx,
                      MMU_DATA_LOAD, l.memop, ra);
        ret = do_ld16_beN(cpu, &l.page[1], a, l.mmu_idx, l.memop, ra);
    } else {
        ret = do_ld16_beN(cpu, &l.page[0], 0, l.mmu_idx, l.memop, ra);
        b = int128_getlo(ret);
        ret = int128_lshift(ret, l.page[1].size * 8);
        a = int128_gethi(ret);
        b = do_ld_beN(cpu, &l.page[1], b, l.mmu_idx,
                      MMU_DATA_LOAD, l.memop, ra);
        ret = int128_make128(b, a);
    }
    if ((l.memop & MO_BSWAP) == MO_LE) {
        ret = bswap128(ret);
    }
    return ret;
}

/*
 * Store Helpers
 */

/**
 * do_st_mmio_leN:
 * @cpu: generic cpu state
 * @full: page parameters
 * @val_le: data to store
 * @addr: virtual address
 * @size: number of bytes
 * @mmu_idx: virtual address context
 * @ra: return address into tcg generated code, or 0
 * Context: BQL held or a single lockless device access
 *
 * Store @size bytes at @addr, which is memory-mapped i/o.
 * The bytes to store are extracted in little-endian order from @val_le;
 * return the bytes of @val_le beyond @p->size that have not been stored.
 */
static uint64_t int_st_mmio_leN(CPUState *cpu, CPUTLBEntryFull *full,
                                uint64_t val_le, vaddr addr, int size,
                                int mmu_idx, uintptr_t ra,
                                MemoryRegion *mr, hwaddr mr_offset)
{
    do {
        MemOp this_mop;
        unsigned this_size;
        MemTxResult r;

        /* Store aligned pieces up to 8 bytes. */
        this_mop = ctz32(size | (int)addr | 8);
        this_size = 1 << this_mop;
        this_mop |= MO_LE;

        r = memory_region_dispatch_write(mr, mr_offset, val_le,
                                         this_mop, full->attrs);
        if (unlikely(r != MEMTX_OK)) {
            BQL_LOCK_GUARD();
            io_failed(cpu, full, addr, this_size, MMU_DATA_STORE,
                      mmu_idx, r, ra);
        }
        if (this_size == 8) {
            return 0;
        }

        val_le >>= this_size * 8;
        addr += this_size;
        mr_offset += this_size;
        size -= this_size;
    } while (size);

    return val_le;
}

static uint64_t do_st_mmio_leN(CPUState *cpu, CPUTLBEntryFull *full,
                               uint64_t val_le, vaddr addr, int size,
                               int mmu_idx, uintptr_t ra)
{
    MemoryRegionSection *section;
    hwaddr mr_offset;
    MemoryRegion *mr;

    tcg_debug_assert(size > 0 && size <= 8);

    section = io_prepare(&mr_offset, cpu, full, addr, ra);
    mr = section->mr;

    if (vphone_lockless_mmio(mr, mr_offset, addr, size)) {
        return int_st_mmio_leN(cpu, full, val_le, addr, size, mmu_idx,
                               ra, mr, mr_offset);
    }
    BQL_LOCK_GUARD();
    return int_st_mmio_leN(cpu, full, val_le, addr, size, mmu_idx,
                           ra, mr, mr_offset);
}

static uint64_t do_st16_mmio_leN(CPUState *cpu, CPUTLBEntryFull *full,
                                 Int128 val_le, vaddr addr, int size,
                                 int mmu_idx, uintptr_t ra)
{
    MemoryRegionSection *section;
    MemoryRegion *mr;
    hwaddr mr_offset;

    tcg_debug_assert(size > 8 && size <= 16);

    section = io_prepare(&mr_offset, cpu, full, addr, ra);
    mr = section->mr;

    BQL_LOCK_GUARD();
    int_st_mmio_leN(cpu, full, int128_getlo(val_le), addr, 8,
                    mmu_idx, ra, mr, mr_offset);
    return int_st_mmio_leN(cpu, full, int128_gethi(val_le), addr + 8,
                           size - 8, mmu_idx, ra, mr, mr_offset + 8);
}

/* Store the low 1..7 bytes without overlapping stores or touching the
 * adjacent page. Paired and subaligned atomic pieces are handled separately. */
static inline uint64_t do_st_bytes_leN(uint8_t *p, int size, uint64_t val)
{
    tcg_debug_assert(size > 0 && size < 8);
    if (size & 4) {
        stl_le_p(p, val);
        val >>= 32;
        p += 4;
    }
    if (size & 2) {
        stw_le_p(p, val);
        val >>= 16;
        p += 2;
    }
    if (size & 1) {
        *p = val;
        val >>= 8;
    }
    return val;
}

static uint64_t do_st_leN(CPUState *cpu, MMULookupPageData *p,
                          uint64_t val_le, int mmu_idx,
                          MemOp mop, uintptr_t ra)
{
    MemOp atom;
    unsigned tmp, half_size;

    if (unlikely(p->flags & TLB_MMIO)) {
        return do_st_mmio_leN(cpu, p->full, val_le, p->addr,
                              p->size, mmu_idx, ra);
    } else if (unlikely(p->flags & TLB_DISCARD_WRITE)) {
        return val_le >> (p->size * 8);
    }

    /*
     * It is a given that we cross a page and therefore there is no atomicity
     * for the store as a whole, but subobjects may need attention.
     */
    atom = mop & MO_ATOM_MASK;
    switch (atom) {
    case MO_ATOM_SUBALIGN:
        return store_parts_leN(p->haddr, p->size, val_le);

    case MO_ATOM_IFALIGN_PAIR:
    case MO_ATOM_WITHIN16_PAIR:
        tmp = mop & MO_SIZE;
        tmp = tmp ? tmp - 1 : 0;
        half_size = 1 << tmp;
        if (atom == MO_ATOM_IFALIGN_PAIR
            ? p->size == half_size
            : p->size >= half_size) {
            if (!HAVE_al8_fast && p->size <= 4) {
                return store_whole_le4(p->haddr, p->size, val_le);
            } else if (HAVE_al8) {
                return store_whole_le8(p->haddr, p->size, val_le);
            } else {
                cpu_loop_exit_atomic(cpu, ra);
            }
        }
        /* fall through */

    case MO_ATOM_IFALIGN:
    case MO_ATOM_WITHIN16:
    case MO_ATOM_NONE:
        return do_st_bytes_leN(p->haddr, p->size, val_le);

    default:
        assert_not_reached();
    }
}

/*
 * Wrapper for the above, for 8 < size < 16.
 */
static uint64_t do_st16_leN(CPUState *cpu, MMULookupPageData *p,
                            Int128 val_le, int mmu_idx,
                            MemOp mop, uintptr_t ra)
{
    int size = p->size;
    MemOp atom;

    if (unlikely(p->flags & TLB_MMIO)) {
        return do_st16_mmio_leN(cpu, p->full, val_le, p->addr,
                                size, mmu_idx, ra);
    } else if (unlikely(p->flags & TLB_DISCARD_WRITE)) {
        return int128_gethi(val_le) >> ((size - 8) * 8);
    }

    /*
     * It is a given that we cross a page and therefore there is no atomicity
     * for the store as a whole, but subobjects may need attention.
     */
    atom = mop & MO_ATOM_MASK;
    switch (atom) {
    case MO_ATOM_SUBALIGN:
        store_parts_leN(p->haddr, 8, int128_getlo(val_le));
        return store_parts_leN(p->haddr + 8, p->size - 8,
                               int128_gethi(val_le));

    case MO_ATOM_WITHIN16_PAIR:
        /* Since size > 8, this is the half that must be atomic. */
        if (!HAVE_CMPXCHG128) {
            cpu_loop_exit_atomic(cpu, ra);
        }
        return store_whole_le16(p->haddr, p->size, val_le);

    case MO_ATOM_IFALIGN_PAIR:
        /*
         * Since size > 8, both halves are misaligned,
         * and so neither is atomic.
         */
    case MO_ATOM_IFALIGN:
    case MO_ATOM_WITHIN16:
    case MO_ATOM_NONE:
        stq_le_p(p->haddr, int128_getlo(val_le));
        return do_st_bytes_leN(p->haddr + 8, p->size - 8,
                               int128_gethi(val_le));

    default:
        assert_not_reached();
    }
}

static void do_st_1(CPUState *cpu, MMULookupPageData *p, uint8_t val,
                    int mmu_idx, uintptr_t ra)
{
    if (unlikely(p->flags & TLB_MMIO)) {
        do_st_mmio_leN(cpu, p->full, val, p->addr, 1, mmu_idx, ra);
    } else if (unlikely(p->flags & TLB_DISCARD_WRITE)) {
        /* nothing */
    } else {
        *(uint8_t *)p->haddr = val;
    }
}

static void do_st_2(CPUState *cpu, MMULookupPageData *p, uint16_t val,
                    int mmu_idx, MemOp memop, uintptr_t ra)
{
    if (unlikely(p->flags & TLB_MMIO)) {
        if ((memop & MO_BSWAP) != MO_LE) {
            val = bswap16(val);
        }
        do_st_mmio_leN(cpu, p->full, val, p->addr, 2, mmu_idx, ra);
    } else if (unlikely(p->flags & TLB_DISCARD_WRITE)) {
        /* nothing */
    } else {
        /* Swap to host endian if necessary, then store. */
        if (memop & MO_BSWAP) {
            val = bswap16(val);
        }
        store_atom_2(cpu, ra, p->haddr, memop, val);
    }
}

static void do_st_4(CPUState *cpu, MMULookupPageData *p, uint32_t val,
                    int mmu_idx, MemOp memop, uintptr_t ra)
{
    if (unlikely(p->flags & TLB_MMIO)) {
        if ((memop & MO_BSWAP) != MO_LE) {
            val = bswap32(val);
        }
        do_st_mmio_leN(cpu, p->full, val, p->addr, 4, mmu_idx, ra);
    } else if (unlikely(p->flags & TLB_DISCARD_WRITE)) {
        /* nothing */
    } else {
        /* Swap to host endian if necessary, then store. */
        if (memop & MO_BSWAP) {
            val = bswap32(val);
        }
        store_atom_4(cpu, ra, p->haddr, memop, val);
    }
}

static void do_st_8(CPUState *cpu, MMULookupPageData *p, uint64_t val,
                    int mmu_idx, MemOp memop, uintptr_t ra)
{
    if (unlikely(p->flags & TLB_MMIO)) {
        if ((memop & MO_BSWAP) != MO_LE) {
            val = bswap64(val);
        }
        do_st_mmio_leN(cpu, p->full, val, p->addr, 8, mmu_idx, ra);
    } else if (unlikely(p->flags & TLB_DISCARD_WRITE)) {
        /* nothing */
    } else {
        /* Swap to host endian if necessary, then store. */
        if (memop & MO_BSWAP) {
            val = bswap64(val);
        }
        store_atom_8(cpu, ra, p->haddr, memop, val);
    }
}

static void do_st1_mmu(CPUState *cpu, vaddr addr, uint8_t val,
                       MemOpIdx oi, uintptr_t ra)
{
    MMULookupLocals l;
    bool crosspage G_GNUC_UNUSED;

    cpu_req_mo(cpu, TCG_MO_LD_ST | TCG_MO_ST_ST);
    crosspage = mmu_lookup(cpu, addr, oi, ra, MMU_DATA_STORE, &l);
    tcg_debug_assert(!crosspage);

    do_st_1(cpu, &l.page[0], val, l.mmu_idx, ra);
}

static void do_st2_mmu(CPUState *cpu, vaddr addr, uint16_t val,
                       MemOpIdx oi, uintptr_t ra)
{
    MMULookupLocals l;
    bool crosspage;
    uint8_t a, b;

    cpu_req_mo(cpu, TCG_MO_LD_ST | TCG_MO_ST_ST);
    crosspage = mmu_lookup(cpu, addr, oi, ra, MMU_DATA_STORE, &l);
    if (likely(!crosspage)) {
        do_st_2(cpu, &l.page[0], val, l.mmu_idx, l.memop, ra);
        return;
    }

    if ((l.memop & MO_BSWAP) == MO_LE) {
        a = val, b = val >> 8;
    } else {
        b = val, a = val >> 8;
    }
    do_st_1(cpu, &l.page[0], a, l.mmu_idx, ra);
    do_st_1(cpu, &l.page[1], b, l.mmu_idx, ra);
}

static void do_st4_mmu(CPUState *cpu, vaddr addr, uint32_t val,
                       MemOpIdx oi, uintptr_t ra)
{
    MMULookupLocals l;
    bool crosspage;

    cpu_req_mo(cpu, TCG_MO_LD_ST | TCG_MO_ST_ST);
    crosspage = mmu_lookup(cpu, addr, oi, ra, MMU_DATA_STORE, &l);
    if (likely(!crosspage)) {
        do_st_4(cpu, &l.page[0], val, l.mmu_idx, l.memop, ra);
        return;
    }

    /* The page fragments consume the low bytes first. */
    if ((l.memop & MO_BSWAP) != MO_LE) {
        val = bswap32(val);
    }
    val = do_st_leN(cpu, &l.page[0], val, l.mmu_idx, l.memop, ra);
    (void) do_st_leN(cpu, &l.page[1], val, l.mmu_idx, l.memop, ra);
}

static void do_st8_mmu(CPUState *cpu, vaddr addr, uint64_t val,
                       MemOpIdx oi, uintptr_t ra)
{
    MMULookupLocals l;
    bool crosspage;

    cpu_req_mo(cpu, TCG_MO_LD_ST | TCG_MO_ST_ST);
    crosspage = mmu_lookup(cpu, addr, oi, ra, MMU_DATA_STORE, &l);
    if (likely(!crosspage)) {
        do_st_8(cpu, &l.page[0], val, l.mmu_idx, l.memop, ra);
        return;
    }

    /* The page fragments consume the low bytes first. */
    if ((l.memop & MO_BSWAP) != MO_LE) {
        val = bswap64(val);
    }
    val = do_st_leN(cpu, &l.page[0], val, l.mmu_idx, l.memop, ra);
    (void) do_st_leN(cpu, &l.page[1], val, l.mmu_idx, l.memop, ra);
}

static void do_st16_mmu(CPUState *cpu, vaddr addr, Int128 val,
                        MemOpIdx oi, uintptr_t ra)
{
    MMULookupLocals l;
    bool crosspage;
    uint64_t a, b;
    int first;

    cpu_req_mo(cpu, TCG_MO_LD_ST | TCG_MO_ST_ST);
    crosspage = mmu_lookup(cpu, addr, oi, ra, MMU_DATA_STORE, &l);
    if (likely(!crosspage)) {
        if (unlikely(l.page[0].flags & TLB_MMIO)) {
            if ((l.memop & MO_BSWAP) != MO_LE) {
                val = bswap128(val);
            }
            do_st16_mmio_leN(cpu, l.page[0].full, val, addr, 16, l.mmu_idx, ra);
        } else if (unlikely(l.page[0].flags & TLB_DISCARD_WRITE)) {
            /* nothing */
        } else {
            /* Swap to host endian if necessary, then store. */
            if (l.memop & MO_BSWAP) {
                val = bswap128(val);
            }
            store_atom_16(cpu, ra, l.page[0].haddr, l.memop, val);
        }
        return;
    }

    first = l.page[0].size;
    if (first == 8) {
        MemOp mop8 = (l.memop & ~(MO_SIZE | MO_BSWAP)) | MO_64;

        if (l.memop & MO_BSWAP) {
            val = bswap128(val);
        }
        if (HOST_BIG_ENDIAN) {
            b = int128_getlo(val), a = int128_gethi(val);
        } else {
            a = int128_getlo(val), b = int128_gethi(val);
        }
        do_st_8(cpu, &l.page[0], a, l.mmu_idx, mop8, ra);
        do_st_8(cpu, &l.page[1], b, l.mmu_idx, mop8, ra);
        return;
    }

    if ((l.memop & MO_BSWAP) != MO_LE) {
        val = bswap128(val);
    }
    if (first < 8) {
        do_st_leN(cpu, &l.page[0], int128_getlo(val), l.mmu_idx, l.memop, ra);
        val = int128_urshift(val, first * 8);
        do_st16_leN(cpu, &l.page[1], val, l.mmu_idx, l.memop, ra);
    } else {
        b = do_st16_leN(cpu, &l.page[0], val, l.mmu_idx, l.memop, ra);
        do_st_leN(cpu, &l.page[1], b, l.mmu_idx, l.memop, ra);
    }
}

#include "ldst_common.c.inc"

/*
 * First set of functions passes in OI and RETADDR.
 * This makes them callable from other helpers.
 */

#define ATOMIC_NAME(X) \
    glue(glue(glue(cpu_atomic_ ## X, SUFFIX), END), _mmu)

#define ATOMIC_MMU_CLEANUP

#include "atomic_common.c.inc"

#define DATA_SIZE 1
#include "atomic_template.h"

#define DATA_SIZE 2
#include "atomic_template.h"

#define DATA_SIZE 4
#include "atomic_template.h"

#ifdef CONFIG_ATOMIC64
#define DATA_SIZE 8
#include "atomic_template.h"
#endif

#if defined(CONFIG_ATOMIC128) || HAVE_CMPXCHG128
#define DATA_SIZE 16
#include "atomic_template.h"
#endif

/* Code access functions.  */

uint8_t cpu_ldb_code_mmu(CPUArchState *env, vaddr addr,
                         MemOpIdx oi, uintptr_t retaddr)
{
    return do_ld1_mmu(env_cpu(env), addr, oi, retaddr, MMU_INST_FETCH);
}

uint16_t cpu_ldw_code_mmu(CPUArchState *env, vaddr addr,
                          MemOpIdx oi, uintptr_t retaddr)
{
    return do_ld2_mmu(env_cpu(env), addr, oi, retaddr, MMU_INST_FETCH);
}

uint32_t cpu_ldl_code_mmu(CPUArchState *env, vaddr addr,
                          MemOpIdx oi, uintptr_t retaddr)
{
    return do_ld4_mmu(env_cpu(env), addr, oi, retaddr, MMU_INST_FETCH);
}

uint64_t cpu_ldq_code_mmu(CPUArchState *env, vaddr addr,
                          MemOpIdx oi, uintptr_t retaddr)
{
    return do_ld8_mmu(env_cpu(env), addr, oi, retaddr, MMU_INST_FETCH);
}

/*
 * Common pointer_wrap implementations.
 */

/*
 * To be used for strict alignment targets.
 * Because no accesses are unaligned, no accesses wrap either.
 */
vaddr cpu_pointer_wrap_notreached(CPUState *cs, int idx, vaddr res, vaddr base)
{
    assert_not_reached();
}

/* To be used for strict 32-bit targets. */
vaddr cpu_pointer_wrap_uint32(CPUState *cs, int idx, vaddr res, vaddr base)
{
    return (uint32_t)res;
}
