/*
 *  emulator main execution loop
 *
 *  Copyright (c) 2003-2005 Fabrice Bellard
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
#include "qemu/qemu-print.h"
#include "qapi/error.h"
#include "qapi/type-helpers.h"
#include "hw/core/cpu.h"
#include "accel/tcg/cpu-ops.h"
#include "accel/tcg/cpu-mmu-index.h"
#include "system/memory.h"
#include "trace.h"
#include "exec/cpu-common.h"
#include "exec/cpu-interrupt.h"
#include "exec/page-protection.h"
#include "exec/translation-block.h"
#include "tcg/tcg.h"
#include "qemu/atomic.h"
#include "qemu/memalign.h"
#include "qemu/rcu.h"
#include "exec/log.h"
#include "qemu/main-loop.h"
#include "exec/icount.h"
#include "exec/replay-core.h"
#include "system/tcg.h"
#include "exec/helper-proto-common.h"
#include "tcg-accel-ops.h"
#include "tcg-accel-ops-mttcg.h"
#include "tb-jmp-cache.h"
#include "tb-hash.h"
#include "tb-context.h"
#include "tb-internal.h"
#include "internal-common.h"

/* -icount align implementation. */

typedef struct SyncClocks {
    int64_t diff_clk;
    int64_t last_cpu_icount;
    int64_t realtime_clock;
} SyncClocks;

/* Allow the guest to have a max 3ms advance.
 * The difference between the 2 clocks could therefore
 * oscillate around 0.
 */
#define VM_CLOCK_ADVANCE 3000000
#define THRESHOLD_REDUCE 1.5
#define MAX_DELAY_PRINT_RATE 2000000000LL
#define MAX_NB_PRINTS 100

int64_t max_delay;
int64_t max_advance;

static void align_clocks(SyncClocks *sc, CPUState *cpu)
{
    int64_t cpu_icount;

    if (!icount_align_option) {
        return;
    }

    cpu_icount = cpu->icount_extra + cpu->neg.icount_decr.u16.low;
    sc->diff_clk += icount_to_ns(sc->last_cpu_icount - cpu_icount);
    sc->last_cpu_icount = cpu_icount;

    if (sc->diff_clk > VM_CLOCK_ADVANCE) {
#ifndef _WIN32
        struct timespec sleep_delay, rem_delay;
        sleep_delay.tv_sec = sc->diff_clk / 1000000000LL;
        sleep_delay.tv_nsec = sc->diff_clk % 1000000000LL;
        if (nanosleep(&sleep_delay, &rem_delay) < 0) {
            sc->diff_clk = rem_delay.tv_sec * 1000000000LL + rem_delay.tv_nsec;
        } else {
            sc->diff_clk = 0;
        }
#else
        Sleep(sc->diff_clk / SCALE_MS);
        sc->diff_clk = 0;
#endif
    }
}

static void print_delay(const SyncClocks *sc)
{
    static float threshold_delay;
    static int64_t last_realtime_clock;
    static int nb_prints;

    if (icount_align_option &&
        sc->realtime_clock - last_realtime_clock >= MAX_DELAY_PRINT_RATE &&
        nb_prints < MAX_NB_PRINTS) {
        if ((-sc->diff_clk / (float)1000000000LL > threshold_delay) ||
            (-sc->diff_clk / (float)1000000000LL <
             (threshold_delay - THRESHOLD_REDUCE))) {
            threshold_delay = (-sc->diff_clk / 1000000000LL) + 1;
            qemu_printf("Warning: The guest is now late by %.1f to %.1f seconds\n",
                        threshold_delay - 1,
                        threshold_delay);
            nb_prints++;
            last_realtime_clock = sc->realtime_clock;
        }
    }
}

static void init_delay_params(SyncClocks *sc, CPUState *cpu)
{
    if (!icount_align_option) {
        return;
    }
    sc->realtime_clock = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL_RT);
    sc->diff_clk = qemu_clock_get_ns(QEMU_CLOCK_VIRTUAL) - sc->realtime_clock;
    sc->last_cpu_icount
        = cpu->icount_extra + cpu->neg.icount_decr.u16.low;
    if (sc->diff_clk < max_delay) {
        max_delay = sc->diff_clk;
    }
    if (sc->diff_clk > max_advance) {
        max_advance = sc->diff_clk;
    }

    /* Print every 2s max if the guest is late. We limit the number
       of printed messages to NB_PRINT_MAX(currently 100) */
    print_delay(sc);
}

struct tb_desc {
    const TCGTBCPUState *s;
    CPUArchState *env;
    tb_page_addr_t page_addr0;
};

static inline bool tb_matches(const TranslationBlock *tb,
                              const TCGTBCPUState *s)
{
    /* Keep the live cflags load atomic even when combining both tests. */
    uint32_t diff = (tb->flags ^ s->flags) | (tb_cflags(tb) ^ s->cflags);

    return diff == 0 && ((s->cflags & CF_PCREL) || tb->pc == s->pc) &&
           tb->cs_base == s->cs_base;
}

static bool tb_lookup_cmp(const void *p, const void *d)
{
    const TranslationBlock *tb = p;
    const struct tb_desc *desc = d;
    tb_page_addr_t phys_page1;

    if (unlikely(!tb_matches(tb, desc->s) ||
                 tb_page_addr0(tb) != desc->page_addr0)) {
        return false;
    }

    phys_page1 = tb_page_addr1(tb);
    if (likely(phys_page1 == -1)) {
        return true;
    }

    /*
     * We know that the first page matched, and an otherwise valid TB
     * encountered an incomplete instruction at the end of that page,
     * therefore we know that generating a new TB from the current PC
     * must also require reading from the next page -- even if the
     * second pages do not match, and therefore the resulting insn
     * is different for the new TB.  Therefore any exception raised
     * here by the faulting lookup is not premature.
     */
    return phys_page1 == get_page_addr_code(desc->env,
                                            TARGET_PAGE_ALIGN(desc->s->pc));
}

static TranslationBlock *tb_htable_lookup(CPUState *cpu,
                                          const TCGTBCPUState *s,
                                          tb_page_addr_t phys_pc)
{
    struct tb_desc desc = { s, cpu_env(cpu), phys_pc };
    uint32_t h;

    /* Fold the two constant PC words out of the PC-relative hash. */
    if (likely(s->cflags & CF_PCREL)) {
        h = tb_hash_func(phys_pc, 0, s->flags, s->cs_base, s->cflags);
    } else {
        h = tb_hash_func(phys_pc, s->pc, s->flags, s->cs_base, s->cflags);
    }

    return qht_lookup_custom(&tb_ctx.htable, &desc, h, tb_lookup_cmp);
}

#ifdef VPHONE_IBC_HAS_VICTIM
static bool vphone_victim_enabled(void)
{
    static __thread int enabled = -1;

    if (unlikely(enabled < 0)) {
        const char *v = getenv("VPHONE_IBC_VICTIM");

        enabled = !v || !*v || !strcmp(v, "1");
    }
    return enabled;
}
#endif

/* The primary has already been probed. Only a key match can be renewed. */
static inline QEMU_ALWAYS_INLINE
TranslationBlock *tb_lookup_slow(CPUState *cpu, const TCGTBCPUState *s,
                                 uint32_t h, TranslationBlock *stale)
{
    CPUJumpCache *jc = cpu->tb_jmp_cache;
    int mmu_idx = cpu_mmu_index(cpu, true);
    CPUTLBDescFast *f = cpu_tlb_fast(cpu, mmu_idx);
    uintptr_t index = (s->pc >> TARGET_PAGE_BITS) &
                      (f->mask >> CPU_TLB_ENTRY_BITS);
    CPUTLBEntry *entry = &f->table[index];
    tb_page_addr_t phys_pc;
    TranslationBlock *tb;

    if (likely(qatomic_read(&entry->addr_code) == (s->pc & TARGET_PAGE_MASK))) {
        CPUTLBEntryFull *full = &cpu->neg.tlb.d[mmu_idx].fulltlb[index];

#ifdef VPHONE_IBC_HAS_VICTIM
        /* A victim carries no generation. The fetch translation and live
         * keys must agree, just as for the inline IBC. Leave both ways
         * in place so alternating targets do not rewrite the line. */
        tb = qatomic_read(&jc->array[h].victim);
        if (tb && tb->vphone_host && tb->vphone_host == entry->addend + s->pc &&
            tb_matches(tb, s) && vphone_victim_enabled()) {
            return tb;
        }
#endif
        /* tlb_set_page_full stores a RAM offset only for RAM. ROMD can
         * also have a plain fetch tag, but its offset is region-relative. */
        if (likely(full->lg_page_size >= TARGET_PAGE_BITS &&
                   memory_region_is_ram(full->section->mr))) {
            phys_pc = full->xlat_offset + s->pc;
            goto translated;
        }
    }

    phys_pc = get_page_addr_code(cpu_env(cpu), s->pc);
    if (unlikely(phys_pc == -1)) {
        return NULL;
    }

 translated:
    if (unlikely(stale) && tb_page_addr1(stale) == -1 &&
        tb_page_addr0(stale) == phys_pc && tb_cflags(stale) == s->cflags) {
        tb_jmp_cache_renew(jc, h);
        return stale;
    }

    tb = tb_htable_lookup(cpu, s, phys_pc);
    if (tb) {
        tb_jmp_cache_fill(jc, h, s->pc, tb);
    }
    return tb;
}

/*
 * Inline the mapping checks into vphone_lookup_miss, which has the keys
 * in registers. Keep them out of the generic primary probe and exec loop.
 */
static __attribute__((noinline))
TranslationBlock *tb_lookup_fallback(CPUState *cpu, const TCGTBCPUState *s,
                                     uint32_t h, TranslationBlock *stale)
{
    return tb_lookup_slow(cpu, s, h, stale);
}

/* Only the owner writes keys. Other CPUs may clear the pointer. */
static inline TranslationBlock *tb_jmp_cache_probe(CPUJumpCache *jc,
                                                   const TCGTBCPUState *s,
                                                   uint32_t h)
{
    TranslationBlock *tb;

    tcg_debug_assert(!(s->cflags & CF_INVALID));
    tb = qatomic_read(&jc->array[h].tb);
    if (likely(tb && jc->array[h].pc == s->pc &&
               jc->array[h].cs_base == s->cs_base &&
               jc->array[h].flags == s->flags &&
               jc->array[h].cflags == s->cflags)) {
        /* A targeted clear can race a fill. Only PC-relative TBs have
         * the per-CPU invalidation counter to cover that race. */
        if (unlikely(!(s->cflags & CF_PCREL)) &&
            unlikely(tb_cflags(tb) & CF_INVALID)) {
            return NULL;
        }
        return tb;
    }
    return NULL;
}

/* Pass the state by pointer to avoid a wide load after scalar stores. */
static inline TranslationBlock *tb_lookup_ptr(CPUState *cpu,
                                              const TCGTBCPUState *s,
                                              uint32_t h, const void **tc_ptr)
{
    CPUJumpCache *jc = cpu->tb_jmp_cache;
    TranslationBlock *tb;

    tb_jmp_cache_check_inval(cpu, jc);
    tb = tb_jmp_cache_probe(jc, s, h);

    if (likely(tb && tb_jmp_cache_current(jc, h))) {
        *tc_ptr = jc->array[h].tc_ptr;
    } else {
        tb = tb_lookup_fallback(cpu, s, h, tb);
        if (tb) {
            *tc_ptr = tb->tc.ptr;
        }
    }
    return tb;
}

static inline TranslationBlock *tb_lookup(CPUState *cpu,
                                          const TCGTBCPUState *s, uint32_t h)
{
    const void *tc_ptr;

    return tb_lookup_ptr(cpu, s, h, &tc_ptr);
}

/*
 * vphone-linux: bring the jump cache entry for @pc towards the cache, for a
 * call's return address: by the time the callee returns, its lookup finds the
 * entry without a miss (returns were ~58% of an iOS guest's TB lookups, and
 * the entry load half of their cost). Each slot is one aligned cache line.
 */
void vphone_tb_jmp_cache_prefetch(CPUState *cpu, vaddr pc)
{
    CPUJumpCache *jc = cpu->tb_jmp_cache;
    const char *e = (const char *)&jc->array[tb_jmp_cache_hash_func(pc)];

    __builtin_prefetch(e, 0, 3);
}

static void log_cpu_exec(vaddr pc, CPUState *cpu,
                         const TranslationBlock *tb)
{
    if (qemu_log_in_addr_range(pc)) {
        qemu_log_mask(CPU_LOG_EXEC,
                      "Trace %d: %p [%08" PRIx64
                      "/%016" VADDR_PRIx "/%08x/%08x]\n",
                      cpu->cpu_index, tb->tc.ptr, tb->cs_base, pc,
                      tb->flags, tb->cflags);

        if (qemu_loglevel_mask(CPU_LOG_TB_CPU)) {
            FILE *logfile = qemu_log_trylock();
            if (logfile) {
                int flags = CPU_DUMP_CCOP;

                if (qemu_loglevel_mask(CPU_LOG_TB_FPU)) {
                    flags |= CPU_DUMP_FPU;
                }
                if (qemu_loglevel_mask(CPU_LOG_TB_VPU)) {
                    flags |= CPU_DUMP_VPU;
                }
                cpu_dump_state(cpu, logfile, flags);
                qemu_log_unlock(logfile);
            }
        }
    }
}

static bool check_for_breakpoints_slow(CPUState *cpu, vaddr pc,
                                       uint32_t *cflags)
{
    CPUBreakpoint *bp;
    bool match_page = false;

    /*
     * Singlestep overrides breakpoints.
     * This requirement is visible in the record-replay tests, where
     * we would fail to make forward progress in reverse-continue.
     *
     * TODO: gdb singlestep should only override gdb breakpoints,
     * so that one could (gdb) singlestep into the guest kernel's
     * architectural breakpoint handler.
     */
    if (cpu->singlestep_enabled) {
        return false;
    }

    QTAILQ_FOREACH(bp, &cpu->breakpoints, entry) {
        /*
         * If we have an exact pc match, trigger the breakpoint.
         * Otherwise, note matches within the page.
         */
        if (pc == bp->pc) {
            bool match_bp = false;

            if (bp->flags & BP_GDB) {
                match_bp = true;
            } else if (bp->flags & BP_CPU) {
                const TCGCPUOps *tcg_ops = cpu->cc->tcg_ops;
                assert(tcg_ops->debug_check_breakpoint);
                match_bp = tcg_ops->debug_check_breakpoint(cpu);
            }

            if (match_bp) {
                cpu->exception_index = EXCP_DEBUG;
                return true;
            }
        } else if (((pc ^ bp->pc) & TARGET_PAGE_MASK) == 0) {
            match_page = true;
        }
    }

    /*
     * Within the same page as a breakpoint, single-step,
     * returning to helper_lookup_tb_ptr after each insn looking
     * for the actual breakpoint.
     *
     * TODO: Perhaps better to record all of the TBs associated
     * with a given virtual page that contains a breakpoint, and
     * then invalidate them when a new overlapping breakpoint is
     * set on the page.  Non-overlapping TBs would not be
     * invalidated, nor would any TB need to be invalidated as
     * breakpoints are removed.
     */
    if (match_page) {
        *cflags = (*cflags & ~CF_COUNT_MASK) | CF_NO_GOTO_TB | CF_BP_PAGE | 1;
    }
    return false;
}

static inline bool check_for_breakpoints(CPUState *cpu, vaddr pc,
                                         uint32_t *cflags)
{
    return unlikely(!QTAILQ_EMPTY(&cpu->breakpoints)) &&
        check_for_breakpoints_slow(cpu, pc, cflags);
}

/**
 * lookup_tb_ptr: quick check for next tb
 * @env: current cpu state
 * @pc: PC used in a preceding probe
 * @hash: its index, or TB_JMP_CACHE_SIZE for a fresh lookup
 * @target: optional destination for predictor training at @pc
 *
 * Look for an existing TB matching the current cpu state.
 * If found, return the code pointer.  If not found, return
 * the tcg epilogue so that we return into cpu_tb_exec.
 */
static const void *lookup_tb_ptr(CPUArchState *env, vaddr pc, uint32_t hash,
                                 TranslationBlock **target)
{
    CPUState *cpu = env_cpu(env);
    TranslationBlock *tb;

    /*
     * By definition we've just finished a TB, so I/O is OK.
     * Avoid the possibility of calling cpu_io_recompile() if
     * a page table walk triggered by tb_lookup() calling
     * probe_access_internal() happens to touch an MMIO device.
     * The next TB, if we chain to it, will clear the flag again.
     */
    cpu->neg.can_do_io = true;

    TCGTBCPUState s = cpu->cc->tcg_ops->get_tb_cpu_state(cpu);
    s.cflags = curr_cflags(cpu);

    if (check_for_breakpoints(cpu, s.pc, &s.cflags)) {
        cpu_loop_exit(cpu);
    }

    const void *tc_ptr;

    /* Reuse the failed fast probe's index only for the same runtime PC. */
    if (hash == TB_JMP_CACHE_SIZE || s.pc != pc) {
        hash = tb_jmp_cache_hash_func(s.pc);
    }
    tb = tb_lookup_ptr(cpu, &s, hash, &tc_ptr);
    if (target) {
        *target = s.pc == pc ? tb : NULL;
    }
    if (unlikely(!tb)) {
        return tcg_code_gen_epilogue;
    }

    if (unlikely(qemu_loglevel_mask(CPU_LOG_TB_CPU | CPU_LOG_EXEC))) {
        log_cpu_exec(s.pc, cpu, tb);
    }

    return tc_ptr;
}

const void *HELPER(lookup_tb_ptr)(CPUArchState *env)
{
    return lookup_tb_ptr(env, 0, TB_JMP_CACHE_SIZE, NULL);
}

/*
 * tcg_cflags contains the persistent flags only. CF_BP_PAGE, CF_SINGLE_STEP,
 * count limits and other one-shot overrides all fail the equality test.
 * Let the generic lookup advance the epoch on a pending invalidation.
 */
static inline bool vphone_lookup_ready(CPUState *cpu, CPUJumpCache *jc,
                                       uint32_t cflags)
{
    return likely(qatomic_read(&jc->inval) == jc->inval_seen) &&
           QTAILQ_EMPTY(&cpu->breakpoints) && !cpu->singlestep_enabled &&
           cpu->exception_index < 0 && cflags == qatomic_read(&cpu->tcg_cflags);
}

/*
 * Return the training target alongside the code pointer. Only the generic
 * fallback needs its address, so a primary hit can keep both in registers.
 */
typedef struct VphoneLookup {
    const void *tc_ptr;
    TranslationBlock *target;
} VphoneLookup;

static VphoneLookup __attribute__((noinline))
vphone_lookup_miss(CPUArchState *env, vaddr pc, uint64_t cs_base,
                   uint32_t flags, uint32_t cflags, uint32_t h,
                   TranslationBlock *stale)
{
    CPUState *cpu = env_cpu(env);
    TCGTBCPUState s = { .pc = pc, .cs_base = cs_base, .flags = flags,
                        .cflags = cflags };
    TranslationBlock *tb;

    if (unlikely(h == TB_JMP_CACHE_SIZE || cpu_loop_exit_requested(cpu) ||
                 cpu->cc->get_pc(cpu) != pc ||
                 qatomic_read(&one_insn_per_tb) ||
                 qemu_loglevel_mask(CPU_LOG_TB_NOCHAIN | CPU_LOG_TB_CPU |
                                    CPU_LOG_EXEC))) {
        const void *ptr = lookup_tb_ptr(env, pc, h, &tb);

        return (VphoneLookup){ ptr, tb };
    }
    tb = tb_lookup_slow(cpu, &s, h, stale);
    return (VphoneLookup){ tb ? tb->tc.ptr : tcg_code_gen_epilogue, tb };
}

/*
 * A64 supplies cpu_pc and unchanged translation keys for indirect branches
 * without BTI. Checked direct branches also exclude an incoming BTYPE.
 * One-shot TBs and runtime debug settings need the generic lookup.
 */
static inline QEMU_ALWAYS_INLINE
VphoneLookup vphone_lookup_slot(CPUArchState *env, uint64_t pc,
                                uint64_t cs_base, uint32_t flags,
                                uint32_t cflags)
{
    CPUState *cpu = env_cpu(env);
    CPUJumpCache *jc = cpu->tb_jmp_cache;
    uint32_t h = tb_jmp_cache_hash_func(pc);
    TranslationBlock *tb = NULL;
    bool ready;

    cpu->neg.can_do_io = true;
    ready = vphone_lookup_ready(cpu, jc, cflags);
    if (likely(ready)) {
        TCGTBCPUState s = { .pc = pc, .cs_base = cs_base, .flags = flags,
                            .cflags = cflags };

        tb = tb_jmp_cache_probe(jc, &s, h);
        if (likely(tb && tb_jmp_cache_current(jc, h))) {
            return (VphoneLookup){ jc->array[h].tc_ptr, tb };
        }
    }
    /* No fast probe means the generic lookup must start with current keys. */
    return vphone_lookup_miss(env, pc, cs_base, flags, cflags,
                              ready ? h : TB_JMP_CACHE_SIZE, tb);
}

const void *HELPER(vphone_lookup_fast)(CPUArchState *env, uint64_t pc,
                                       uint64_t cs_base, uint32_t flags,
                                       uint32_t cflags)
{
    return vphone_lookup_slot(env, pc, cs_base, flags, cflags).tc_ptr;
}

void vphone_tlb_fill_code(CPUState *cpu, vaddr addr);

/*
 * vphone-linux: the slow way of a checked cross-page link (VPHONE_XPAGE_LINKS,
 * translate-a64.c gen_goto_tb_checked) with VPHONE_XPAGE_REFILL: the jump
 * cache is a second prediction if a shared caller branches into a private
 * mapping. Validate the exact code translation, including all tag bits,
 * and the live TB keys. A stale generation can only hit for the same code.
 * Keep this path shared instead of expanding every direct branch.
 */
const void *HELPER(vphone_xpage_slow)(CPUArchState *env, uint64_t pc,
                                      void *opaque, uint32_t fi)
{
    CPUState *cpu = env_cpu(env);
    TranslationBlock *src = opaque;
    uint32_t cflags = tb_cflags(src) & ~CF_INVALID;
    CPUJumpCache *jc = cpu->tb_jmp_cache;
    uint32_t h = tb_jmp_cache_hash_func(pc);
    TCGTBCPUState s = { .pc = pc, .cs_base = src->cs_base,
                        .flags = src->flags, .cflags = cflags };
    TranslationBlock *dst;

    cpu->neg.can_do_io = true;
    if (unlikely(!vphone_lookup_ready(cpu, jc, cflags))) {
        return lookup_tb_ptr(env, pc, h, NULL);
    }

    dst = qatomic_read(&jc->array[h].tb);
    if (dst && dst->vphone_host && tb_matches(dst, &s)) {
        CPUTLBDescFast *f = &cpu->neg.tlb.f[fi];
        uintptr_t index = (pc >> TARGET_PAGE_BITS) &
                          (f->mask >> CPU_TLB_ENTRY_BITS);
        CPUTLBEntry *entry = &f->table[index];

        if (qatomic_read(&entry->addr_code) == (pc & TARGET_PAGE_MASK)) {
            if (dst->vphone_host == entry->addend + pc) {
                return dst->tc.ptr;
            }
        } else if (jc->array[h].pc == pc && tb_jmp_cache_current(jc, h)) {
            /* Only a generation hit can bypass the fetch probe below. */
            vphone_tlb_fill_code(cpu, pc);
            return dst->tc.ptr;
        }
    }
    return vphone_lookup_miss(env, pc, src->cs_base, src->flags, cflags,
                              h, NULL).tc_ptr;
}

/*
 * vphone-linux diagnostic (VPHONE_IBC_STATS=1): per vCPU thread, how indirect
 * branches fared on their site cache, logged (LOG_GUEST_ERROR) every 2^24
 * counts of a thread (VPHONE_IBC_STATS=10..40: every 2^value). Hits are counted in the generated code only with the
 * statistics on (helper_vphone_ibc_hit). Misses: no TB cached yet; the
 * target's code TLB entry absent or of another page ('tlb'); its host address
 * not the cached TB's (another target: 'host'); the keys differ or the TB is
 * invalid ('keys'). 'uncached' counts lookups without a trainable TB.
 * 'way2' and 'jcache' are subsets of 'hit'. 'fill' counts slot updates.
 */
enum {
    IBC_HIT, IBC_EMPTY, IBC_TLB, IBC_HOST, IBC_KEYS, IBC_FILL,
    IBC_WAY2, IBC_JCACHE, IBC_UNCACHED, IBC_N,
};
static const char *const vphone_ibc_names[IBC_N] = {
    "hit", "empty", "tlb", "host", "keys", "fill", "way2", "jcache", "uncached",
};
static __thread uint64_t vphone_ibc_counts[IBC_N];
static __thread uint64_t vphone_ibc_events;
static __thread int vphone_ibc_stats_shift = -1;

static int __attribute__((noinline)) vphone_stats_init(const char *name)
{
    const char *e = getenv(name);
    int v = e && *e ? atoi(e) : 0;

    return v <= 0 ? 0 : v >= 10 && v <= 40 ? v : 24;
}

static inline int vphone_ibc_stats(void)
{
    if (unlikely(vphone_ibc_stats_shift < 0)) {
        vphone_ibc_stats_shift = vphone_stats_init("VPHONE_IBC_STATS");
    }
    return vphone_ibc_stats_shift;
}

static void vphone_ibc_count(int what)
{
    vphone_ibc_counts[what]++;
    if (what == IBC_FILL ||
        (++vphone_ibc_events & ((1ull << vphone_ibc_stats()) - 1))) {
        return;
    }
    g_autoptr(GString) line = g_string_new("ibcstat");

    g_string_append_printf(line, " cpu=%d",
                           current_cpu ? current_cpu->cpu_index : -1);
    for (int i = 0; i < IBC_N; i++) {
        g_string_append_printf(line, " %s=%" PRIu64, vphone_ibc_names[i],
                               vphone_ibc_counts[i]);
    }
    qemu_log_mask(LOG_GUEST_ERROR, "%s\n", line->str);
}

static __thread uint32_t vphone_ibc_other;
static __thread uint32_t vphone_ibc_replace_n;

/* VPHONE_IBC_REPLACE: a power of two, 1..1024 (default 8) */
static uint32_t __attribute__((noinline)) vphone_ibc_replace_init(void)
{
    const char *e = getenv("VPHONE_IBC_REPLACE");
    int v = e && *e ? atoi(e) : 8;

    v = v < 1 ? 1 : v > 1024 ? 1024 : v;
    return 1u << (31 - __builtin_clz(v));
}

static inline bool vphone_ibc_skip_replace(void)
{
    if (unlikely(!vphone_ibc_replace_n)) {
        vphone_ibc_replace_n = vphone_ibc_replace_init();
    }
    return ++vphone_ibc_other & (vphone_ibc_replace_n - 1);
}

void HELPER(vphone_ibc_hit)(void)
{
    vphone_ibc_count(IBC_HIT);
}

void HELPER(vphone_ibc_alt_hit)(uint32_t jcache)
{
    vphone_ibc_counts[jcache ? IBC_JCACHE : IBC_WAY2]++;
    vphone_ibc_count(IBC_HIT);
}

/*
 * Site predictions carry TB pointers only. A valid code TLB entry and live
 * TB keys are required on every inline use. The last direct-exit slot is
 * available only when the translator emitted no side exit there.
 */
static inline QEMU_ALWAYS_INLINE
const void *vphone_ibc_miss(CPUArchState *env, uint64_t pc,
                            TranslationBlock *src, bool two_way)
{
    static __thread bool replace_second;
    uintptr_t *second = &src->vphone_jmp_host[TB_JMP_SLOTS - 1];
    uint32_t cflags = tb_cflags(src) & ~CF_INVALID;
    TranslationBlock *t, *first, *other, *old;
    VphoneLookup result;
    bool stats, use_second = false;

    tcg_debug_assert(src->jmp_reset_offset[0] == TB_JMP_OFFSET_INVALID);
    tcg_debug_assert(!two_way ||
                     src->jmp_reset_offset[TB_JMP_SLOTS - 1] ==
                     TB_JMP_OFFSET_INVALID);
    result = vphone_lookup_slot(env, pc, src->cs_base, src->flags, cflags);
    t = result.target;
    stats = vphone_ibc_stats();
    if (unlikely(!t)) {
        if (unlikely(stats)) {
            vphone_ibc_count(IBC_UNCACHED);
        }
        return result.tc_ptr;
    }

    first = qatomic_load_acquire(&src->vphone_ibr_tb);
    other = NULL;
    if (two_way && first != t) {
        other = (TranslationBlock *)qatomic_load_acquire(second);
    }
    if (first == t || other == t) {
        /* Same TB, typically a code TLB eviction. Never evict its peer. */
        if (unlikely(stats)) {
            vphone_ibc_count(IBC_TLB);
        }
        vphone_tlb_fill_code(env_cpu(env), pc);
        return result.tc_ptr;
    }
    if (first && !(tb_cflags(first) & CF_INVALID)) {
        if (two_way && (!other || (tb_cflags(other) & CF_INVALID))) {
            use_second = true;
        } else {
            /* Sample only when all ways are occupied by live predictions. */
            if (vphone_ibc_skip_replace()) {
                if (unlikely(stats)) {
                    vphone_ibc_count(IBC_HOST);
                }
                return result.tc_ptr;
            }
            if (two_way) {
                replace_second = !replace_second;
                use_second = replace_second;
            }
        }
    }
    if (unlikely(!t->vphone_host || tb_cflags(t) != cflags ||
                 t->cs_base != src->cs_base || t->flags != src->flags)) {
        if (unlikely(stats)) {
            vphone_ibc_count(IBC_UNCACHED);
        }
        return result.tc_ptr;
    }
    vphone_tlb_fill_code(env_cpu(env), pc);
    if (unlikely(stats)) {
        old = use_second ? other : first;
        vphone_ibc_count(!old ? IBC_EMPTY :
                         (tb_cflags(old) != cflags || old->flags != src->flags ||
                          old->cs_base != src->cs_base) ? IBC_KEYS : IBC_HOST);
        vphone_ibc_count(IBC_FILL);
    }
    if (use_second) {
        qatomic_store_release(second, (uintptr_t)t);
    } else {
        qatomic_store_release(&src->vphone_ibr_tb, t);
    }
    return result.tc_ptr;
}

const void *HELPER(vphone_ibc_miss)(CPUArchState *env, uint64_t pc, void *opaque)
{
    return vphone_ibc_miss(env, pc, opaque, false);
}

const void *HELPER(vphone_ibc_miss2)(CPUArchState *env, uint64_t pc, void *opaque)
{
    return vphone_ibc_miss(env, pc, opaque, true);
}

/*
 * vphone-linux diagnostic (VPHONE_RAS_STATS=1): per vCPU thread, how returns
 * fared on the return-address stack (tb-jmp-cache.h), logged (LOG_GUEST_ERROR)
 * every 2^24 returns of a thread. hit: straight to the TB; the misses: target
 * not the pushed address, exhausted stack (including mapping changes), no TB
 * known for the call site (first return, or a call at a page's end), TB keys
 * differ or TB invalidated. fill: a call site's TB recorded.
 */
enum { RAS_HIT, RAS_PC, RAS_EXHAUSTED, RAS_EMPTY, RAS_NOSLOT, RAS_KEYS, RAS_FILL, RAS_N };
static const char *const vphone_ras_names[RAS_N] = {
    "hit", "pc", "exhausted", "empty", "noslot", "keys", "fill",
};
static __thread uint64_t vphone_ras_counts[RAS_N];
static __thread uint64_t vphone_ras_rets;

/* VPHONE_RAS_STATS: 1 logs every 2^24 returns, a value from 10 to 40 every 2^value */
static __thread int vphone_ras_stats_shift = -1;

static inline int vphone_ras_stats(void)
{
    if (unlikely(vphone_ras_stats_shift < 0)) {
        vphone_ras_stats_shift = vphone_stats_init("VPHONE_RAS_STATS");
    }
    return vphone_ras_stats_shift;
}

static void vphone_ras_count(int what)
{
    vphone_ras_counts[what]++;
    if (what == RAS_FILL) {
        return;
    }
    if (!(++vphone_ras_rets & ((1ull << vphone_ras_stats()) - 1))) {
        g_autoptr(GString) line = g_string_new("rasstat");
        g_string_append_printf(line, " cpu=%d",
                               current_cpu ? current_cpu->cpu_index : -1);
        for (int i = 0; i < RAS_N; i++) {
            g_string_append_printf(line, " %s=%" PRIu64, vphone_ras_names[i],
                                   vphone_ras_counts[i]);
        }
        qemu_log_mask(LOG_GUEST_ERROR, "%s\n", line->str);
    }
}

void HELPER(vphone_ras_hit)(void)
{
    vphone_ras_count(RAS_HIT);
}

/*
 * vphone-linux: a return whose return-stack entry did not pass the inline
 * check (translate-a64.c vphone_gen_ras_ret; the entry is still on top):
 * the ordinary lookup (helper_vphone_lookup_fast), then, when the entry was
 * pushed for this very return address and no mapping can have changed since
 * the push, the TB found is recorded as its call site's return TB, which the
 * call pushes from then on. That TB lies in the call's page at the next
 * instruction, so it is the right TB for that call site wherever the calling
 * TB runs, as long as it is valid and its keys match (both checked at each
 * use).
 */
const void *HELPER(vphone_ras_miss)(CPUArchState *env, uint64_t pc, void *opaque)
{
    CPUState *cpu = env_cpu(env);
    TranslationBlock *src = opaque;
    uint32_t cflags = tb_cflags(src) & ~CF_INVALID;
    CPUJumpCache *jc = cpu->tb_jmp_cache;
    uint64_t top = qatomic_read(&jc->ras_top);
    VphoneRasEntry *e = &jc->ras[top / sizeof(*e)];
    TranslationBlock *t;
    VphoneLookup result;
    bool stats = vphone_ras_stats();

    if (unlikely(stats)) {
        int why = !top ? RAS_EXHAUSTED : e->pc != pc ? RAS_PC :
                  !e->slot ? RAS_NOSLOT : !e->tb ? RAS_EMPTY : RAS_KEYS;

        vphone_ras_count(why);
    }

    result = vphone_lookup_slot(env, pc, src->cs_base, src->flags, cflags);
    t = result.target;

    /* A lookup can invalidate the stack. Never resurrect an older prefix. */
    if (!top || top != qatomic_read(&jc->ras_top)) {
        return result.tc_ptr;
    }
    qatomic_set(&jc->ras_top, top - sizeof(*e));
    if (e->pc == pc && e->slot && t) {
        TranslationBlock *caller = container_of(e->slot, TranslationBlock,
                                                 vphone_ret_tb);

        tcg_debug_assert(caller->jmp_reset_offset[1] == TB_JMP_OFFSET_INVALID);
        /* The saved mapping belongs to the caller's translation regime. */
        if (caller->flags == src->flags && caller->cs_base == src->cs_base &&
            t->cs_base == src->cs_base && t->flags == src->flags &&
            tb_cflags(t) == cflags && caller->vphone_host && t->vphone_host &&
            caller->vphone_host + caller->size == t->vphone_host) {
            qatomic_store_release(e->slot, t);
            if (unlikely(stats)) {
                vphone_ras_count(RAS_FILL);
            }
        }
    }
    return result.tc_ptr;
}

/* Return the current PC from CPU, which may be cached in TB. */
static vaddr log_pc(CPUState *cpu, const TranslationBlock *tb)
{
    if (tb_cflags(tb) & CF_PCREL) {
        return cpu->cc->get_pc(cpu);
    } else {
        return tb->pc;
    }
}

static void __attribute__((noinline))
cpu_tb_exec_restore(CPUState *cpu, TranslationBlock *tb)
{
    /* We didn't start executing this TB (eg because the instruction
     * counter hit zero); we must restore the guest PC to the address
     * of the start of the TB.
     */
    CPUClass *cc = cpu->cc;
    const TCGCPUOps *tcg_ops = cc->tcg_ops;

    if (tcg_ops->synchronize_from_tb) {
        tcg_ops->synchronize_from_tb(cpu, tb);
    } else {
        tcg_debug_assert(!(tb_cflags(tb) & CF_PCREL));
        assert(cc->set_pc);
        cc->set_pc(cpu, tb->pc);
    }
    if (qemu_loglevel_mask(CPU_LOG_EXEC)) {
        vaddr pc = log_pc(cpu, tb);
        if (qemu_log_in_addr_range(pc)) {
            qemu_log("Stopped execution of TB chain before %p [%016"
                     VADDR_PRIx "]\n",
                     tb->tc.ptr, pc);
        }
    }
}

/* Execute a TB, and fix up the CPU state afterwards if necessary */
/*
 * Disable CFI checks.
 * TCG creates binary blobs at runtime, with the transformed code.
 * A TB is a blob of binary code, created at runtime and called with an
 * indirect function call. Since such function did not exist at compile time,
 * the CFI runtime has no way to verify its signature and would fail.
 * TCG is not considered a security-sensitive part of QEMU so this does not
 * affect the impact of CFI in environment with high security requirements
 */
static inline TranslationBlock * QEMU_DISABLE_CFI
cpu_tb_exec(CPUState *cpu, TranslationBlock *itb, const void *tb_ptr,
            int *tb_exit)
{
    uintptr_t ret;
    TranslationBlock *last_tb;

    if (unlikely(qemu_loglevel_mask(CPU_LOG_TB_CPU | CPU_LOG_EXEC))) {
        log_cpu_exec(log_pc(cpu, itb), cpu, itb);
    }

    qemu_thread_jit_execute();
    ret = tcg_qemu_tb_exec(cpu_env(cpu), tb_ptr);
    cpu->neg.can_do_io = true;
    /*
     * TODO: Delay swapping back to the read-write region of the TB
     * until we actually need to modify the TB.  The read-only copy,
     * coming from the rx region, shares the same host TLB entry as
     * the code that executed the exit_tb opcode that arrived here.
     * If we insist on touching both the RX and the RW pages, we
     * double the host TLB pressure.
     */
    last_tb = (TranslationBlock *)(ret & ~TB_EXIT_MASK);
    /* Zero displacement works for both layouts. Keep debug range checks. */
    if ((IS_ENABLED(CONFIG_DEBUG_TCG) || unlikely(tcg_splitwx_diff)) &&
        !tcg_tb_arena_enabled()) {
        last_tb = tcg_splitwx_to_rw(last_tb);
    }
    *tb_exit = ret & TB_EXIT_MASK;

#ifdef CONFIG_DEBUG_TCG
    trace_exec_tb_exit(last_tb, *tb_exit);
#endif

    if (unlikely(*tb_exit > TB_EXIT_IDXMAX)) {
        cpu_tb_exec_restore(cpu, last_tb);
    }

    /*
     * If gdb single-step, and we haven't raised another exception,
     * raise a debug exception.  Single-step with another exception
     * is handled in cpu_handle_exception.
     */
    if (unlikely(cpu->singlestep_enabled) && cpu->exception_index == -1) {
        cpu->exception_index = EXCP_DEBUG;
        cpu_loop_exit(cpu);
    }

    return last_tb;
}


static void cpu_exec_enter(CPUState *cpu)
{
    const TCGCPUOps *tcg_ops = cpu->cc->tcg_ops;

    if (tcg_ops->cpu_exec_enter) {
        tcg_ops->cpu_exec_enter(cpu);
    }
}

static void cpu_exec_exit(CPUState *cpu)
{
    const TCGCPUOps *tcg_ops = cpu->cc->tcg_ops;

    if (tcg_ops->cpu_exec_exit) {
        tcg_ops->cpu_exec_exit(cpu);
    }
}

static void cpu_exec_longjmp_cleanup(CPUState *cpu)
{
    /* Non-buggy compilers preserve this; assert the correct value. */
    assert(cpu == current_cpu);

    /*
     * For softmmu, a tlb_fill fault during translation will land here,
     * and we need to release any page locks held.  In system mode we
     * have one tcg_ctx per thread, so we know it was this cpu doing
     * the translation.
     *
     * Alternative 1: Install a cleanup to be called via an exception
     * handling safe longjmp.  It seems plausible that all our hosts
     * support such a thing.  We'd have to properly register unwind info
     * for the JIT for EH, rather that just for GDB.
     *
     * Alternative 2: Set and restore cpu->jmp_env in tb_gen_code to
     * capture the cpu_loop_exit longjmp, perform the cleanup, and
     * jump again to arrive here.
     */
    if (tcg_ctx->gen_tb) {
        tb_unlock_pages(tcg_ctx->gen_tb);
        tcg_ctx->gen_tb = NULL;
    }

    if (bql_locked()) {
        bql_unlock();
    }
    assert_no_pages_locked();
}

/* 只给翻译慢路径计时，已链接的翻译块无需添加指令或读取时钟。 */
static inline TranslationBlock *generate_tb(CPUState *cpu, TCGTBCPUState s)
{
#ifdef _WIN32
    FastQVMProfile *p = fastqvm_profile;
    if (unlikely(p)) {
        int64_t start = get_clock();
        TranslationBlock *tb = tb_gen_code(cpu, s);

        p->translate_ns += get_clock() - start;
        p->translations++;
        p->code_bytes += tb->tc.size;
        p->temporary += tb_page_addr0(tb) == -1;
        return tb;
    }
#endif
    return tb_gen_code(cpu, s);
}

extern uint64_t vphone_excl_atomic_steps;
void cpu_exec_step_atomic(CPUState *cpu)
{
    qatomic_inc(&vphone_excl_atomic_steps);
    TranslationBlock *tb;
    int tb_exit;
    volatile bool entered = false;

    if (sigsetjmp(cpu->jmp_env, 0) == 0) {
        start_exclusive();
        assert(cpu == current_cpu);
        assert(!cpu->running);
        cpu->running = true;

        TCGTBCPUState s = cpu->cc->tcg_ops->get_tb_cpu_state(cpu);
        s.cflags = curr_cflags(cpu);

        /* Execute in a serial context. */
        s.cflags &= ~CF_PARALLEL;
        /* After 1 insn, return and release the exclusive lock. */
        s.cflags |= CF_NO_GOTO_TB | CF_NO_GOTO_PTR | 1;
        /*
         * No need to check_for_breakpoints here.
         * We only arrive in cpu_exec_step_atomic after beginning execution
         * of an insn that includes an atomic operation we can't handle.
         * Any breakpoint for this insn will have been recognized earlier.
         */

        tb = tb_lookup(cpu, &s, tb_jmp_cache_hash_func(s.pc));
        if (tb == NULL) {
            tb = generate_tb(cpu, s);
        }

        cpu_exec_enter(cpu);
        entered = true;
        /* execute the generated code */
#ifdef CONFIG_DEBUG_TCG
        trace_exec_tb(tb, s.pc);
#endif
        cpu_tb_exec(cpu, tb, tb->tc.ptr, &tb_exit);
        cpu_exec_exit(cpu);
    } else {
        /*
         * An exception out of the generated code skipped the exit above;
         * the target may hold host state (host FP control) until it runs.
         * Unlike cpu_exec, which stays entered across its longjmps.
         */
        if (entered) {
            cpu_exec_exit(cpu);
        }
        cpu_exec_longjmp_cleanup(cpu);
    }

    /*
     * As we start the exclusive region before codegen we must still
     * be in the region if we longjump out of either the codegen or
     * the execution.
     */
    assert(cpu_in_exclusive_context(cpu));
    cpu->running = false;
    end_exclusive();
}

void tb_set_jmp_target(TranslationBlock *tb, int n, uintptr_t addr)
{
    uintptr_t offset = tb->jmp_insn_offset[n];
    uintptr_t jmp_rx = (uintptr_t)tb->tc.ptr + offset;
    uintptr_t jmp_rw = jmp_rx - tcg_splitwx_diff;

#ifdef SINAPIS_X64_COMPACT_TB
    /* x64 always patches an aligned rel32 within the 2 GiB code buffer.
     * There is no indirect jump reading a saved destination afterwards. */
    qatomic_set((int32_t *)jmp_rw, addr - (jmp_rx + 4));
#else
    const TranslationBlock *c_tb =
        tcg_tb_arena_enabled() ? tb : tcg_splitwx_to_rx(tb);

    tb->jmp_target_addr[n] = addr;
    tb_target_set_jmp_target(c_tb, n, jmp_rx, jmp_rw);
#endif
}

static inline void tb_add_jump(TranslationBlock *tb, int n,
                               TranslationBlock *tb_next)
{
    uintptr_t old, host = tb_next->vphone_host;

#ifdef SINAPIS_SHADOW_INLINE
    /* A one-shot cflags override may still select a pre-switch block. */
    if ((tb_cflags(tb) ^ tb_cflags(tb_next)) & CF_SINAPIS_WINDOW) {
        return;
    }
#endif
    assert(n < ARRAY_SIZE(tb->jmp_list_next));
    /* Temporary and two-page TBs have no host address. A claimed exit
     * or a different fixed mapping cannot benefit from the target lock. */
    if (!host || qatomic_read(&tb->jmp_dest[n])) {
        return;
    }
    old = qatomic_read(&tb->vphone_jmp_host[n]);
    if (old && old != host) {
        return;
    }

    qemu_thread_jit_write();
    qemu_spin_lock(&tb_next->jmp_lock);
    if (tb_next->cflags & CF_INVALID) {
        goto out_unlock_next;
    }
    /*
     * A vCPU that passed the host check can still be approaching the
     * patched jump while a different vCPU unlinks it. Keep the physical
     * destination fixed across relinks. A different mapping uses the
     * per-CPU lookup, even if it raced the very first link.
     */
    if (!old) {
        old = qatomic_cmpxchg(&tb->vphone_jmp_host[n], 0, host);
        if (old && old != host) {
            goto out_unlock_next;
        }
    }
    /* Atomically claim the jump destination slot only if it was NULL */
    old = qatomic_cmpxchg(&tb->jmp_dest[n], 0, tb_link_ref(tb_next));
    if (old) {
        goto out_unlock_next;
    }

    /* patch the native jump address */
    tb_set_jmp_target(tb, n, (uintptr_t)tb_next->tc.ptr);

    /* add in TB jmp list */
    tb->jmp_list_next[n] = tb_next->jmp_list_head;
    tb_next->jmp_list_head = tb_link_ref(tb) | n;

    qemu_spin_unlock(&tb_next->jmp_lock);

    qemu_log_mask(CPU_LOG_EXEC, "Linking TBs %p index %d -> %p\n",
                  tb->tc.ptr, n, tb_next->tc.ptr);
    return;

 out_unlock_next:
    qemu_spin_unlock(&tb_next->jmp_lock);
}

static inline bool cpu_handle_halt(CPUState *cpu)
{
    if (cpu->halted) {
        const TCGCPUOps *tcg_ops = cpu->cc->tcg_ops;
        bool leave_halt = tcg_ops->cpu_exec_halt(cpu);

        if (!leave_halt) {
            return true;
        }

        cpu->halted = 0;
    }

    return false;
}

static inline void cpu_handle_debug_exception(CPUState *cpu)
{
    const TCGCPUOps *tcg_ops = cpu->cc->tcg_ops;
    CPUWatchpoint *wp;

    if (!cpu->watchpoint_hit) {
        QTAILQ_FOREACH(wp, &cpu->watchpoints, entry) {
            wp->flags &= ~BP_WATCHPOINT_HIT;
        }
    }

    if (tcg_ops->debug_excp_handler) {
        tcg_ops->debug_excp_handler(cpu);
    }
}

static inline bool cpu_handle_exception(CPUState *cpu, int *ret)
{
    if (cpu->exception_index < 0) {
        if (replay_has_exception()
            && cpu->neg.icount_decr.u16.low + cpu->icount_extra == 0) {
            /* Execute just one insn to trigger exception pending in the log */
            cpu->cflags_next_tb = (curr_cflags(cpu) & ~CF_USE_ICOUNT)
                | CF_NOIRQ | 1;
        }

        return false;
    }

    if (cpu->exception_index >= EXCP_INTERRUPT) {
        /* exit request from the cpu execution loop */
        *ret = cpu->exception_index;
        if (*ret == EXCP_DEBUG) {
            cpu_handle_debug_exception(cpu);
        }
        cpu->exception_index = -1;
        return true;
    }

    if (replay_exception()) {
        const TCGCPUOps *tcg_ops = cpu->cc->tcg_ops;

        bql_lock();
        tcg_ops->do_interrupt(cpu);
        bql_unlock();
        cpu->exception_index = -1;

        if (unlikely(cpu->singlestep_enabled)) {
            /*
             * After processing the exception, ensure an EXCP_DEBUG is
             * raised when single-stepping so that GDB doesn't miss the
             * next instruction.
             */
            *ret = EXCP_DEBUG;
            cpu_handle_debug_exception(cpu);
            return true;
        }
    } else if (!replay_has_interrupt()) {
        /* give a chance to iothread in replay mode */
        *ret = EXCP_INTERRUPT;
        return true;
    }

    return false;
}

void tcg_kick_vcpu_thread(CPUState *cpu)
{
    /*
     * Ensure cpu_exec will see the reason why the exit request was set.
     * FIXME: this is not always needed.  Other accelerators instead
     * read interrupt_request and set exit_request on demand from the
     * CPU thread; see kvm_arch_pre_run() for example.
     */
    qatomic_store_release(&cpu->exit_request, true);

    /* Ensure cpu_exec will see the exit request after TCG has exited.  */
    qatomic_store_release(&cpu->neg.icount_decr.u16.high, -1);
}

static inline bool icount_exit_request(CPUState *cpu)
{
    if (!icount_enabled()) {
        return false;
    }
    if (cpu->cflags_next_tb != -1 && !(cpu->cflags_next_tb & CF_USE_ICOUNT)) {
        return false;
    }
    return cpu->neg.icount_decr.u16.low + cpu->icount_extra == 0;
}

static inline bool cpu_handle_interrupt(CPUState *cpu,
                                        TranslationBlock **last_tb)
{
    /*
     * If we have requested custom cflags with CF_NOIRQ we should
     * skip checking here. Any pending interrupts will get picked up
     * by the next TB we execute under normal cflags.
     */
    if (cpu->cflags_next_tb != -1 && cpu->cflags_next_tb & CF_NOIRQ) {
        return false;
    }

    /* Clear the interrupt flag now since we're processing
     * cpu->interrupt_request and cpu->exit_request.
     * Ensure zeroing happens before reading cpu->exit_request or
     * cpu->interrupt_request (see also store-release in
     * tcg_kick_vcpu_thread())
     */
    qatomic_set_mb(&cpu->neg.icount_decr.u16.high, 0);

    if (unlikely(cpu_test_interrupt(cpu, ~0))) {
        bql_lock();
        if (cpu_test_interrupt(cpu, CPU_INTERRUPT_DEBUG)) {
            cpu_reset_interrupt(cpu, CPU_INTERRUPT_DEBUG);
            cpu->exception_index = EXCP_DEBUG;
            bql_unlock();
            return true;
        }
        if (replay_mode == REPLAY_MODE_PLAY && !replay_has_interrupt()) {
            /* Do nothing */
        } else if (cpu_test_interrupt(cpu, CPU_INTERRUPT_HALT)) {
            replay_interrupt();
            cpu_reset_interrupt(cpu, CPU_INTERRUPT_HALT);
            cpu->halted = 1;
            cpu->exception_index = EXCP_HLT;
            bql_unlock();
            return true;
        } else {
            const TCGCPUOps *tcg_ops = cpu->cc->tcg_ops;
            int interrupt_request = cpu->interrupt_request;

            if (cpu_test_interrupt(cpu, CPU_INTERRUPT_RESET)) {
                replay_interrupt();
                tcg_ops->cpu_exec_reset(cpu);
                bql_unlock();
                return true;
            }

            if (unlikely(cpu->singlestep_enabled & SSTEP_NOIRQ)) {
                /* Mask out external interrupts for this step. */
                interrupt_request &= ~CPU_INTERRUPT_SSTEP_MASK;
            }

            /*
             * The target hook has 3 exit conditions:
             * False when the interrupt isn't processed,
             * True when it is, and we should restart on a new TB,
             * and via longjmp via cpu_loop_exit.
             */
            if (tcg_ops->cpu_exec_interrupt(cpu, interrupt_request)) {
                if (!tcg_ops->need_replay_interrupt ||
                    tcg_ops->need_replay_interrupt(interrupt_request)) {
                    replay_interrupt();
                }
                /*
                 * After processing the interrupt, ensure an EXCP_DEBUG is
                 * raised when single-stepping so that GDB doesn't miss the
                 * next instruction.
                 */
                if (unlikely(cpu->singlestep_enabled)) {
                    cpu->exception_index = EXCP_DEBUG;
                    bql_unlock();
                    return true;
                }
                cpu->exception_index = -1;
                *last_tb = NULL;
            }
        }
        if (cpu_test_interrupt(cpu, CPU_INTERRUPT_EXITTB)) {
            cpu_reset_interrupt(cpu, CPU_INTERRUPT_EXITTB);
            /* ensure that no TB jump will be modified as
               the program flow was changed */
            *last_tb = NULL;
        }

        /* If we exit via cpu_loop_exit/longjmp it is reset in cpu_exec */
        bql_unlock();
    }

    /*
     * Finally, check if we need to exit to the main loop.
     * The corresponding store-release is in cpu_exit.
     */
    if (unlikely(qatomic_load_acquire(&cpu->exit_request)) || icount_exit_request(cpu)) {
        if (cpu->exception_index == -1) {
            cpu->exception_index = EXCP_INTERRUPT;
        }
        return true;
    }

    return false;
}

static inline void cpu_loop_exec_tb(CPUState *cpu, TranslationBlock *tb,
                                    const void *tc_ptr, vaddr pc,
                                    TranslationBlock **last_tb,
                                    int *tb_exit)
{
#ifdef CONFIG_DEBUG_TCG
    trace_exec_tb(tb, pc);
#endif
    tb = cpu_tb_exec(cpu, tb, tc_ptr, tb_exit);
    if (*tb_exit != TB_EXIT_REQUESTED) {
        *last_tb = tb;
        return;
    }

    *last_tb = NULL;
    if (cpu_loop_exit_requested(cpu)) {
        /* Something asked us to stop executing chained TBs; just
         * continue round the main loop. Whatever requested the exit
         * will also have set something else (eg exit_request or
         * interrupt_request) which will be handled by
         * cpu_handle_interrupt.  cpu_handle_interrupt will also
         * clear cpu->icount_decr.u16.high.
         */
        return;
    }

    /* Instruction counter expired.  */
    assert(icount_enabled());

    /* Ensure global icount has gone forward */
    icount_update(cpu);
    /* Refill decrementer and continue execution.  */
    int32_t insns_left = MIN(0xffff, cpu->icount_budget);
    cpu->neg.icount_decr.u16.low = insns_left;
    cpu->icount_extra = cpu->icount_budget - insns_left;

    /*
     * If the next tb has more instructions than we have left to
     * execute we need to ensure we find/generate a TB with exactly
     * insns_left instructions in it.
     */
    if (insns_left > 0 && insns_left < tb->icount)  {
        assert(insns_left <= CF_COUNT_MASK);
        assert(cpu->icount_extra == 0);
        cpu->cflags_next_tb = (tb->cflags & ~CF_COUNT_MASK) | insns_left;
    }
}

/* main execution loop */

static int __attribute__((noinline))
cpu_exec_loop(CPUState *cpu, SyncClocks *sc)
{
    int ret;

    /* if an exception is pending, we execute it here */
    while (!cpu_handle_exception(cpu, &ret)) {
        TranslationBlock *last_tb = NULL;
        int tb_exit = 0;

        while (!cpu_handle_interrupt(cpu, &last_tb)) {
            TranslationBlock *tb;
            TCGTBCPUState s = cpu->cc->tcg_ops->get_tb_cpu_state(cpu);
            s.cflags = cpu->cflags_next_tb;

            /*
             * When requested, use an exact setting for cflags for the next
             * execution.  This is used for icount, precise smc, and stop-
             * after-access watchpoints.  Since this request should never
             * have CF_INVALID set, -1 is a convenient invalid value that
             * does not require tcg headers for cpu_common_reset.
             */
            if (likely(s.cflags == -1)) {
                s.cflags = curr_cflags(cpu);
            } else {
                cpu->cflags_next_tb = -1;
            }

            if (check_for_breakpoints(cpu, s.pc, &s.cflags)) {
                break;
            }

            uint32_t h = tb_jmp_cache_hash_func(s.pc);
            const void *tc_ptr;
            tb = tb_lookup_ptr(cpu, &s, h, &tc_ptr);
            if (unlikely(!tb)) {
                tb = generate_tb(cpu, s);
                tc_ptr = tb->tc.ptr;
                /* MMIO translations are valid for one execution only. */
                if (likely(tb_page_addr0(tb) != -1)) {
                    tb_jmp_cache_fill(cpu->tb_jmp_cache, h, s.pc, tb);
                }
            }

            if (last_tb) {
                tb_add_jump(last_tb, tb_exit, tb);
            }

            cpu_loop_exec_tb(cpu, tb, tc_ptr, s.pc, &last_tb, &tb_exit);

            /* Try to align the host and virtual clocks
               if the guest is in advance */
            align_clocks(sc, cpu);
        }
    }
    return ret;
}

static int cpu_exec_setjmp(CPUState *cpu, SyncClocks *sc)
{
    /* Prepare setjmp context for exception handling. */
    if (unlikely(sigsetjmp(cpu->jmp_env, 0) != 0)) {
        cpu_exec_longjmp_cleanup(cpu);
    }

    return cpu_exec_loop(cpu, sc);
}

int cpu_exec(CPUState *cpu)
{
    int ret;
    SyncClocks sc = { 0 };

    /* replay_interrupt may need current_cpu */
    current_cpu = cpu;

    if (cpu_handle_halt(cpu)) {
        return EXCP_HALTED;
    }

    RCU_READ_LOCK_GUARD();
    cpu_exec_enter(cpu);

    /*
     * Calculate difference between guest clock and host clock.
     * This delay includes the delay of the last cycle, so
     * what we have to do is sleep until it is 0. As for the
     * advance/delay we gain here, we try to fix it next time.
     */
    init_delay_params(&sc, cpu);

    ret = cpu_exec_setjmp(cpu, &sc);

    cpu_exec_exit(cpu);
    return ret;
}

bool tcg_exec_realizefn(CPUState *cpu, Error **errp)
{
    static bool tcg_target_initialized;

    if (!tcg_target_initialized) {
        /* Check mandatory TCGCPUOps handlers */
        const TCGCPUOps *tcg_ops = cpu->cc->tcg_ops;
        assert(tcg_ops->cpu_exec_halt);
        assert(tcg_ops->cpu_exec_interrupt);
        assert(tcg_ops->cpu_exec_reset);
        assert(tcg_ops->pointer_wrap);
        assert(tcg_ops->translate_code);
        assert(tcg_ops->get_tb_cpu_state);
        assert(tcg_ops->mmu_index);
        tcg_ops->initialize();
        tcg_target_initialized = true;
    }

    cpu->tb_jmp_cache = qemu_memalign(_Alignof(CPUJumpCache),
                                      sizeof(CPUJumpCache));
    memset(cpu->tb_jmp_cache, 0, sizeof(CPUJumpCache));
    /* generation 0 is never current (tb-jmp-cache.h) */
    cpu->tb_jmp_cache->gen = cpu->tb_jmp_cache->last_gen = 1;
    tlb_init(cpu);
    tcg_iommu_init_notifier_list(cpu);

    return true;
}

static void free_jmp_cache(CPUJumpCache *jc)
{
    qemu_vfree(jc);
}

/* undo the initializations in reverse order */
void tcg_exec_unrealizefn(CPUState *cpu)
{
    tcg_iommu_free_notifier_list(cpu);

    tlb_destroy(cpu);
    call_rcu(cpu->tb_jmp_cache, free_jmp_cache, rcu);
}
