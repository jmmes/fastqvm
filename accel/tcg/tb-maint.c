/*
 * Translation Block Maintenance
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
#include "qemu/error-report.h"
#include "qemu/interval-tree.h"
#include "qemu/qtree.h"
#include "exec/cputlb.h"
#include "exec/log.h"
#include "exec/page-protection.h"
#include "exec/tb-flush.h"
#include "exec/target_page.h"
#include "accel/tcg/cpu-ops.h"
#include "tb-internal.h"
#include "system/tcg.h"
#include "tcg/tcg.h"
#include "tb-hash.h"
#include "tb-context.h"
#include "tb-internal.h"
#include "internal-common.h"
#include "system/runstate.h"

#ifdef _WIN32
#include "qemu/rcu.h"
#include "tcg-accel-ops-mttcg.h"
/* 只在诊断时保留本轮已失效的键。复用 TB 自身，避免复制整个翻译缓存。 */
static struct qht invalidated_tbs;
static bool track_invalidations;
#endif

/* List iterators for lists of tagged pointers in TranslationBlock. */
#define TB_FOR_EACH_TAGGED(head, tb, n, field)                          \
    for (tb = tb_link_ptr((head), &(n)); tb;                             \
         tb = tb_link_ptr(tb->field[n], &(n)))

#define TB_FOR_EACH_JMP(head_tb, tb, n)                                 \
    TB_FOR_EACH_TAGGED((head_tb)->jmp_list_head, tb, n, jmp_list_next)

static bool tb_cmp(const void *ap, const void *bp)
{
    const TranslationBlock *a = ap;
    const TranslationBlock *b = bp;

    return ((tb_cflags(a) & CF_PCREL || a->pc == b->pc) &&
            a->cs_base == b->cs_base &&
            a->flags == b->flags &&
            (tb_cflags(a) & ~CF_INVALID) == (tb_cflags(b) & ~CF_INVALID) &&
            tb_page_addr0(a) == tb_page_addr0(b) &&
            tb_page_addr1(a) == tb_page_addr1(b));
}

static bool lazy_jmp_inval;

void tb_htable_init(void)
{
    unsigned int mode = QHT_MODE_AUTO_RESIZE;
    const char *e = getenv("VPHONE_JC_LAZY_INVAL");

    lazy_jmp_inval = !(e && *e == '0');
    qht_init(&tb_ctx.htable, tb_cmp, CODE_GEN_HTABLE_SIZE, mode);
#ifdef _WIN32
    track_invalidations = !g_strcmp0(g_getenv("FASTQVM_CPU_PROFILE"), "1");
    if (track_invalidations) {
        qht_init(&invalidated_tbs, tb_cmp, 256, mode);
    }
#endif
}

typedef struct PageDesc PageDesc;

/*
 * In system mode we want L1_MAP to be based on ram offsets.
 */
#define L1_MAP_ADDR_SPACE_BITS  HOST_LONG_BITS

/* Size of the L2 (and L3, etc) page tables.  */
#define V_L2_BITS 10
#define V_L2_SIZE (1 << V_L2_BITS)

/*
 * L1 Mapping properties
 */
static int v_l1_size;
static int v_l1_shift;
static int v_l2_levels;

/*
 * The bottom level has pointers to PageDesc, and is indexed by
 * anything from 4 to (V_L2_BITS + 3) bits, depending on target page size.
 */
#define V_L1_MIN_BITS 4
#define V_L1_MAX_BITS (V_L2_BITS + 3)
#define V_L1_MAX_SIZE (1 << V_L1_MAX_BITS)

static void *l1_map[V_L1_MAX_SIZE];

struct PageDesc {
    QemuSpin lock;
    /* list of TBs intersecting this ram page */
    TBLink first_tb;
};

void page_table_config_init(void)
{
    uint32_t v_l1_bits;

    assert(TARGET_PAGE_BITS);
    /* The bits remaining after N lower levels of page tables.  */
    v_l1_bits = (L1_MAP_ADDR_SPACE_BITS - TARGET_PAGE_BITS) % V_L2_BITS;
    if (v_l1_bits < V_L1_MIN_BITS) {
        v_l1_bits += V_L2_BITS;
    }

    v_l1_size = 1 << v_l1_bits;
    v_l1_shift = L1_MAP_ADDR_SPACE_BITS - TARGET_PAGE_BITS - v_l1_bits;
    v_l2_levels = v_l1_shift / V_L2_BITS - 1;

    assert(v_l1_bits <= V_L1_MAX_BITS);
    assert(v_l1_shift % V_L2_BITS == 0);
    assert(v_l2_levels >= 0);
}

static PageDesc *page_find_leaf(tb_page_addr_t index, bool alloc)
{
    PageDesc *pd;
    void **lp;

    /* Level 1.  Always allocated.  */
    lp = l1_map + ((index >> v_l1_shift) & (v_l1_size - 1));

    /* Level 2..N-1.  */
    for (int i = v_l2_levels; i > 0; i--) {
        void **p = qatomic_rcu_read(lp);

        if (p == NULL) {
            void *existing;

            if (!alloc) {
                return NULL;
            }
            p = g_new0(void *, V_L2_SIZE);
            existing = qatomic_cmpxchg(lp, NULL, p);
            if (unlikely(existing)) {
                g_free(p);
                p = existing;
            }
        }

        lp = p + ((index >> (i * V_L2_BITS)) & (V_L2_SIZE - 1));
    }

    pd = qatomic_rcu_read(lp);
    if (pd == NULL) {
        void *existing;

        if (!alloc) {
            return NULL;
        }

        pd = g_new0(PageDesc, V_L2_SIZE);
        for (int i = 0; i < V_L2_SIZE; i++) {
            qemu_spin_init(&pd[i].lock);
        }

        existing = qatomic_cmpxchg(lp, NULL, pd);
        if (unlikely(existing)) {
            for (int i = 0; i < V_L2_SIZE; i++) {
                qemu_spin_destroy(&pd[i].lock);
            }
            g_free(pd);
            pd = existing;
        }
    }

    return pd;
}

/*
 * Published leaves live for the process lifetime. Even a full TB flush
 * clears the lists in place. Cache only the address, never a miss, lock
 * state or first_tb. A miss still walks the RCU-published radix tree.
 */
static inline PageDesc *page_find_alloc(tb_page_addr_t index, bool alloc)
{
    static __thread tb_page_addr_t cached_index = -1;
    static __thread PageDesc *cached_leaf;
    tb_page_addr_t leaf = index >> V_L2_BITS;

    if (unlikely(leaf != cached_index)) {
        PageDesc *pd = page_find_leaf(index, alloc);

        if (!pd) {
            return NULL;
        }
        cached_leaf = pd;
        cached_index = leaf;
    }
    return cached_leaf + (index & (V_L2_SIZE - 1));
}

static inline PageDesc *page_find(tb_page_addr_t index)
{
    return page_find_alloc(index, false);
}

/**
 * struct page_entry - page descriptor entry
 * @pd:     pointer to the &struct PageDesc of the page this entry represents
 * @index:  page index of the page
 * @locked: whether the page is locked
 *
 * This struct helps us keep track of the locked state of a page, without
 * bloating &struct PageDesc.
 *
 * A page lock protects accesses to all fields of &struct PageDesc.
 *
 * See also: &struct page_collection.
 */
struct page_entry {
    PageDesc *pd;
    tb_page_addr_t index;
    bool locked;
};

/**
 * struct page_collection - tracks a set of pages (i.e. &struct page_entry's)
 * @tree: ordered lock set on overflow or retry
 * @max: highest page index already added
 * @count: number of entries in @small
 * @small: insertion-order storage for short, uncontended ranges
 *
 * Blocking acquisitions must be in ascending physical page order. An
 * out-of-order trylock failure promotes the entire set (including the
 * failed entry) to the tree before dropping locks and retrying in order.
 */
struct page_collection {
    QTree *tree;
    tb_page_addr_t max;
    unsigned count;
    struct page_entry small[16];
};

typedef int PageForEachNext;
#define PAGE_FOR_EACH_TB(start, last, pagedesc, tb, n) \
    TB_FOR_EACH_TAGGED((pagedesc)->first_tb, tb, n, page_next)

#ifdef CONFIG_DEBUG_TCG

static GHashTable *locked_pages(void)
{
    static GPrivate tables = G_PRIVATE_INIT((GDestroyNotify)g_hash_table_unref);
    GHashTable *pages = g_private_get(&tables);

    if (!pages) {
        pages = g_hash_table_new(NULL, NULL);
        g_private_set(&tables, pages);
    }
    return pages;
}

static void page_lock__debug(PageDesc *pd)
{
    bool added = g_hash_table_add(locked_pages(), pd);

    assert(added);
}

static void page_unlock__debug(const PageDesc *pd)
{
    bool removed = g_hash_table_remove(locked_pages(), pd);

    assert(removed);
}

static void do_assert_page_locked(const PageDesc *pd,
                                  const char *file, int line)
{
    if (unlikely(!g_hash_table_contains(locked_pages(), pd))) {
        error_report("assert_page_lock: PageDesc %p not locked @ %s:%d",
                     pd, file, line);
        abort();
    }
}
#define assert_page_locked(pd) do_assert_page_locked(pd, __FILE__, __LINE__)

void assert_no_pages_locked(void)
{
    assert(g_hash_table_size(locked_pages()) == 0);
}

#else /* !CONFIG_DEBUG_TCG */

static inline void page_lock__debug(const PageDesc *pd) { }
static inline void page_unlock__debug(const PageDesc *pd) { }
static inline void assert_page_locked(const PageDesc *pd) { }

#endif /* CONFIG_DEBUG_TCG */

static void page_lock(PageDesc *pd)
{
    page_lock__debug(pd);
    qemu_spin_lock(&pd->lock);
}

/* Like qemu_spin_trylock, returns false on success */
static bool page_trylock(PageDesc *pd)
{
    bool busy = qemu_spin_trylock(&pd->lock);
    if (!busy) {
        page_lock__debug(pd);
    }
    return busy;
}

static void page_unlock(PageDesc *pd)
{
    qemu_spin_unlock(&pd->lock);
    page_unlock__debug(pd);
}

void tb_lock_page0(tb_page_addr_t paddr)
{
    page_lock(page_find_alloc(paddr >> TARGET_PAGE_BITS, true));
}

void tb_lock_page1(tb_page_addr_t paddr0, tb_page_addr_t paddr1)
{
    tb_page_addr_t pindex0 = paddr0 >> TARGET_PAGE_BITS;
    tb_page_addr_t pindex1 = paddr1 >> TARGET_PAGE_BITS;
    PageDesc *pd0, *pd1;

    if (pindex0 == pindex1) {
        /* Identical pages, and the first page is already locked. */
        return;
    }

    pd1 = page_find_alloc(pindex1, true);
    if (pindex0 < pindex1) {
        /* Correct locking order, we may block. */
        page_lock(pd1);
        return;
    }

    /* Incorrect locking order, we cannot block lest we deadlock. */
    if (!page_trylock(pd1)) {
        return;
    }

    /*
     * Drop the lock on page0 and get both page locks in the right order.
     * Restart translation via longjmp.
     */
    pd0 = page_find_alloc(pindex0, false);
    page_unlock(pd0);
    page_lock(pd1);
    page_lock(pd0);
    siglongjmp(tcg_ctx->jmp_trans, -3);
}

void tb_unlock_page1(tb_page_addr_t paddr0, tb_page_addr_t paddr1)
{
    tb_page_addr_t pindex0 = paddr0 >> TARGET_PAGE_BITS;
    tb_page_addr_t pindex1 = paddr1 >> TARGET_PAGE_BITS;

    if (pindex0 != pindex1) {
        page_unlock(page_find_alloc(pindex1, false));
    }
}

static void tb_lock_pages(TranslationBlock *tb)
{
    tb_page_addr_t paddr0 = tb_page_addr0(tb);
    tb_page_addr_t paddr1 = tb_page_addr1(tb);
    tb_page_addr_t pindex0 = paddr0 >> TARGET_PAGE_BITS;
    tb_page_addr_t pindex1 = paddr1 >> TARGET_PAGE_BITS;

    if (unlikely(paddr0 == -1)) {
        return;
    }
    if (unlikely(paddr1 != -1) && pindex0 != pindex1) {
        if (pindex0 < pindex1) {
            page_lock(page_find_alloc(pindex0, true));
            page_lock(page_find_alloc(pindex1, true));
            return;
        }
        page_lock(page_find_alloc(pindex1, true));
    }
    page_lock(page_find_alloc(pindex0, true));
}

void tb_unlock_pages(TranslationBlock *tb)
{
    tb_page_addr_t paddr0 = tb_page_addr0(tb);
    tb_page_addr_t paddr1 = tb_page_addr1(tb);
    tb_page_addr_t pindex0 = paddr0 >> TARGET_PAGE_BITS;
    tb_page_addr_t pindex1 = paddr1 >> TARGET_PAGE_BITS;

    if (unlikely(paddr0 == -1)) {
        return;
    }
    if (unlikely(paddr1 != -1) && pindex0 != pindex1) {
        page_unlock(page_find_alloc(pindex1, false));
    }
    page_unlock(page_find_alloc(pindex0, false));
}

static void page_entry_destroy(gpointer p)
{
    struct page_entry *pe = p;

    assert(pe->locked);
    page_unlock(pe->pd);
    g_free(pe);
}

/* returns false on success */
static bool page_entry_trylock(struct page_entry *pe)
{
    bool busy = page_trylock(pe->pd);
    if (!busy) {
        assert(!pe->locked);
        pe->locked = true;
    }
    return busy;
}

static void do_page_entry_lock(struct page_entry *pe)
{
    page_lock(pe->pd);
    assert(!pe->locked);
    pe->locked = true;
}

static gboolean page_entry_lock(gpointer key, gpointer value, gpointer data)
{
    struct page_entry *pe = value;

    do_page_entry_lock(pe);
    return FALSE;
}

static gboolean page_entry_unlock(gpointer key, gpointer value, gpointer data)
{
    struct page_entry *pe = value;

    if (pe->locked) {
        pe->locked = false;
        page_unlock(pe->pd);
    }
    return FALSE;
}

static gint tb_page_addr_cmp(gconstpointer ap, gconstpointer bp, gpointer udata)
{
    tb_page_addr_t a = *(const tb_page_addr_t *)ap;
    tb_page_addr_t b = *(const tb_page_addr_t *)bp;

    if (a == b) {
        return 0;
    } else if (a < b) {
        return -1;
    }
    return 1;
}

static struct page_entry *page_collection_lookup(struct page_collection *set,
                                                  tb_page_addr_t index)
{
    if (set->tree) {
        return q_tree_lookup(set->tree, &index);
    }
    if (set->count) {
        tb_page_addr_t offset = index - set->small[0].index;

        /* Contiguous ranges usually have no holes or extra pages. */
        if (offset < set->count && set->small[offset].index == index) {
            return &set->small[offset];
        }
    }
    for (unsigned i = 0; i < set->count; i++) {
        if (set->small[i].index == index) {
            return &set->small[i];
        }
    }
    return NULL;
}

static void page_collection_promote(struct page_collection *set)
{
    if (!set->tree) {
        set->tree = q_tree_new_full(tb_page_addr_cmp, NULL, NULL,
                                    page_entry_destroy);
        for (unsigned i = 0; i < set->count; i++) {
            struct page_entry *pe = g_new(struct page_entry, 1);

            *pe = set->small[i];
            q_tree_insert(set->tree, &pe->index, pe);
        }
    }
}

/* Return true if an out-of-order acquisition would block. */
static bool page_trylock_add(struct page_collection *set, tb_page_addr_t index,
                             PageDesc *pd)
{
    struct page_entry *pe;

    if (index <= set->max && page_collection_lookup(set, index)) {
        return false;
    }
    if (!pd) {
        /* The other page of a linked TB is necessarily allocated. */
        pd = page_find(index);
        assert(pd);
    }
    if (!set->tree && set->count < ARRAY_SIZE(set->small)) {
        pe = &set->small[set->count++];
    } else {
        page_collection_promote(set);
        pe = g_new(struct page_entry, 1);
    }
    *pe = (struct page_entry) { .pd = pd, .index = index };
    if (set->tree) {
        q_tree_insert(set->tree, &pe->index, pe);
    }
    if (index >= set->max) {
        set->max = index;
        do_page_entry_lock(pe);
        return false;
    }
    return page_entry_trylock(pe);
}

/* The interval is clipped to the page whose list we are walking. A TB
 * mapping both virtual pages to this page has only its first list entry. */
static inline bool tb_page_overlaps(const TranslationBlock *tb, int n,
                                    tb_page_addr_t start, tb_page_addr_t last)
{
    tb_page_addr_t first = tb_page_addr0(tb);
    tb_page_addr_t end = first + tb->size - 1;

    if (n == 0) {
        if (first <= last) {
            return end >= start;
        }
        if (likely(tb_page_addr1(tb) == -1)) {
            return false;
        }
    }
    return tb_page_addr1(tb) == (start & TARGET_PAGE_MASK) &&
           (start & ~TARGET_PAGE_MASK) <= (end & ~TARGET_PAGE_MASK);
}

/*
 * Lock a range of pages ([@start,@last]) as well as the pages of all
 * intersecting TBs.
 * Locking order: acquire locks in ascending order of page index.
 */
static void page_collection_lock(struct page_collection *set,
                                 tb_page_addr_t start, tb_page_addr_t last)
{
    tb_page_addr_t index, index_last = last >> TARGET_PAGE_BITS;
    PageDesc *pd;

    assert(start <= last);

    set->tree = NULL;
    set->max = 0;
    set->count = 0;
    assert_no_pages_locked();

 retry:
    for (index = start >> TARGET_PAGE_BITS; index <= index_last; index++) {
        tb_page_addr_t base = index << TARGET_PAGE_BITS;
        TranslationBlock *tb;
        PageForEachNext n;

        pd = page_find(index);
        if (pd == NULL) {
            continue;
        }
        if (page_trylock_add(set, index, pd)) {
            goto busy;
        }
        assert_page_locked(pd);
        PAGE_FOR_EACH_TB(unused, unused, pd, tb, n) {
            /* This page is already locked. Only an intersecting TB can
             * require removal from a second page list. */
            if (tb_page_addr1(tb) != -1 &&
                tb_page_overlaps(tb, n, MAX(base, start),
                                 MIN(base | ~TARGET_PAGE_MASK, last)) &&
                page_trylock_add(set, tb->page_addr[n ^ 1] >> TARGET_PAGE_BITS,
                                 NULL)) {
                goto busy;
            }
        }
    }
    return;

 busy:
    page_collection_promote(set);
    q_tree_foreach(set->tree, page_entry_unlock, NULL);
    q_tree_foreach(set->tree, page_entry_lock, NULL);
    goto retry;
}

static void page_collection_unlock(struct page_collection *set)
{
    if (set->tree) {
        /* Entries are unlocked and freed by page_entry_destroy. */
        q_tree_destroy(set->tree);
    } else {
        for (unsigned i = 0; i < set->count; i++) {
            page_unlock(set->small[i].pd);
        }
    }
}

/* Set to NULL all the 'first_tb' fields in all PageDescs. */
static void tb_remove_all_1(int level, void **lp)
{
    int i;

    if (*lp == NULL) {
        return;
    }
    if (level == 0) {
        PageDesc *pd = *lp;

        for (i = 0; i < V_L2_SIZE; ++i) {
            page_lock(&pd[i]);
            pd[i].first_tb = 0;
            page_unlock(&pd[i]);
        }
    } else {
        void **pp = *lp;

        for (i = 0; i < V_L2_SIZE; ++i) {
            tb_remove_all_1(level - 1, pp + i);
        }
    }
}

static void tb_remove_all(void)
{
    int i, l1_sz = v_l1_size;

    for (i = 0; i < l1_sz; i++) {
        tb_remove_all_1(v_l2_levels, l1_map + i);
    }
}

/*
 * Add the tb in the target page and protect it if necessary.
 * Called with @p->lock held.
 */
static void tb_page_add(PageDesc *p, TranslationBlock *tb, unsigned int n)
{
    bool page_already_protected;

    assert_page_locked(p);

    tb->page_next[n] = p->first_tb;
    page_already_protected = p->first_tb != 0;
    p->first_tb = tb_link_ref(tb) | n;

    /*
     * If some code is already present, then the pages are already
     * protected. So we handle the case where only the first TB is
     * allocated in a physical page.
     */
    if (!page_already_protected) {
        tlb_protect_code(tb->page_addr[n] & TARGET_PAGE_MASK);
    }
}

static void tb_page_remove(PageDesc *pd, TranslationBlock *tb)
{
    TranslationBlock *tb1;
    TBLink *pprev;
    PageForEachNext n1;

    assert_page_locked(pd);
    pprev = &pd->first_tb;
    PAGE_FOR_EACH_TB(unused, unused, pd, tb1, n1) {
        if (tb1 == tb) {
            *pprev = tb1->page_next[n1];
            return;
        }
        pprev = &tb1->page_next[n1];
    }
    assert_not_reached();
}

static void tb_remove(TranslationBlock *tb, TBLink *link, int n)
{
    tb_page_addr_t first = tb_page_addr0(tb);
    tb_page_addr_t second = tb_page_addr1(tb);

    assert(first != -1);
    if (link) {
        *link = tb->page_next[n];
    } else {
        tb_page_remove(page_find(first >> TARGET_PAGE_BITS), tb);
    }
    if (unlikely(second != -1) && ((first ^ second) & TARGET_PAGE_MASK)) {
        /* Only the opposite list needs a search. Direct invalidation
         * passes n == 0 and has already removed the first entry. */
        tb_page_remove(page_find(tb->page_addr[n ^ 1] >> TARGET_PAGE_BITS), tb);
    }
}

/*
 * Flush all the translation blocks.
 * Must be called from a context in which no cpus are running,
 * e.g. start_exclusive() or vm_stop().
 */
void tb_flush__exclusive_or_serial(void)
{
    CPUState *cpu;

    assert(tcg_enabled());
    /* Note that cpu_in_serial_context checks cpu_in_exclusive_context. */
    assert(!runstate_is_running() ||
           (current_cpu && cpu_in_serial_context(current_cpu)));

    CPU_FOREACH(cpu) {
        tcg_flush_jmp_cache(cpu);
    }

    qht_reset_size(&tb_ctx.htable, CODE_GEN_HTABLE_SIZE);
#ifdef _WIN32
    /* 全量清空后描述符可被覆盖或归还宿主，须先丢弃所有诊断引用。 */
    if (track_invalidations) {
        qht_reset_size(&invalidated_tbs, 256);
    }
#endif
    tb_remove_all();

    tcg_region_reset_all();
    /* XXX: flush processor icache at this point if cache flush is expensive */
    qatomic_inc(&tb_ctx.tb_flush_count);
}

static void do_tb_flush(CPUState *cpu, run_on_cpu_data tb_flush_count)
{
    /* If it is already been done on request of another CPU, just retry. */
    if (tb_ctx.tb_flush_count == tb_flush_count.host_int) {
        tb_flush__exclusive_or_serial();
    }
}

void queue_tb_flush(CPUState *cs)
{
    if (tcg_enabled()) {
        unsigned tb_flush_count = qatomic_read(&tb_ctx.tb_flush_count);
        async_safe_run_on_cpu(cs, do_tb_flush,
                              RUN_ON_CPU_HOST_INT(tb_flush_count));
    }
}

/* remove @orig from its @n_orig-th jump list */
static void __attribute__((noinline))
tb_remove_from_jmp_list(TranslationBlock *orig, int n_orig, TBLink ptr,
                        TranslationBlock *dest)
{
    TBLink ptr_locked;
    TranslationBlock *tb;
    TBLink *pprev;
    int n;

    qemu_spin_lock(&dest->jmp_lock);
    /*
     * While acquiring the lock, the jump might have been removed if the
     * destination TB was invalidated; check again.
     */
    ptr_locked = qatomic_read(&orig->jmp_dest[n_orig]);
    if (ptr_locked != ptr) {
        qemu_spin_unlock(&dest->jmp_lock);
        /*
         * The only possibility is that the jump was unlinked via
         * tb_jump_unlink(dest). Seeing here another destination would be a bug,
         * because we set the LSB above.
         */
        assert(ptr_locked == 1 && (tb_cflags(dest) & CF_INVALID));
        return;
    }
    /*
     * We first acquired the lock, and since the destination pointer matches,
     * we know for sure that @orig is in the jmp list.
     */
    if (dest == orig) {
        /*
         * In the case of a TB that links to itself, removing the entry
         * from the list means that it won't be present later during
         * tb_jmp_unlink -- unlink now.
         */
        tb_reset_jump(orig, n_orig);
    }
    pprev = &dest->jmp_list_head;
    TB_FOR_EACH_JMP(dest, tb, n) {
        if (tb == orig && n == n_orig) {
            *pprev = tb->jmp_list_next[n];
            /* no need to set orig->jmp_dest[n]; setting the LSB was enough */
            qemu_spin_unlock(&dest->jmp_lock);
            return;
        }
        pprev = &tb->jmp_list_next[n];
    }
    assert_not_reached();
}

/*
 * Reset the jump entry 'n' of a TB so that it is not chained to another TB.
 */
void tb_reset_jump(TranslationBlock *tb, int n)
{
    uintptr_t addr = (uintptr_t)(tb->tc.ptr + tb->jmp_reset_offset[n]);
    tb_set_jmp_target(tb, n, addr);
}

/* remove any jumps to the TB */
static inline void tb_jmp_unlink(TranslationBlock *dest)
{
    TranslationBlock *tb;
    int n;

    qemu_spin_lock(&dest->jmp_lock);

    TB_FOR_EACH_JMP(dest, tb, n) {
        tb_reset_jump(tb, n);
        qatomic_and(&tb->jmp_dest[n], 1);
        /* No need to clear the list entry; setting the dest ptr is enough */
    }
    dest->jmp_list_head = 0;

    qemu_spin_unlock(&dest->jmp_lock);
}

static void tb_jmp_cache_inval_tb(TranslationBlock *tb, uint32_t cflags)
{
    CPUState *cpu;

    if (likely(cflags & CF_PCREL)) {
        /* Any virtual address can name this TB. Pair CF_INVALID with the
         * reader's barrier even if an eager flush races an owner fill. */
        smp_wmb();
        CPU_FOREACH(cpu) {
            CPUJumpCache *jc = cpu->tb_jmp_cache;

            if (jc) {
                qatomic_inc(&jc->inval);
                if (unlikely(!lazy_jmp_inval)) {
                    tcg_flush_jmp_cache(cpu);
                }
            }
        }
    } else {
        uint32_t h = tb_jmp_cache_hash_func(tb->pc);

        CPU_FOREACH(cpu) {
            CPUJumpCache *jc = cpu->tb_jmp_cache;

            if (!jc) {
                continue;
            }
            /* Do not evict a replacement published by the owner. */
            if (qatomic_read(&jc->array[h].tb) == tb) {
                qatomic_cmpxchg(&jc->array[h].tb, tb, NULL);
            }
#ifdef VPHONE_IBC_HAS_VICTIM
            if (qatomic_read(&jc->array[h].victim) == tb) {
                qatomic_cmpxchg(&jc->array[h].victim, tb, NULL);
            }
#endif
        }
    }
}

/* Hold the page locks when removing from page lists. @link is the
 * iterator's current link on @page, if available. */
static void do_tb_phys_invalidate(TranslationBlock *tb, bool rm_from_page_list,
                                  TBLink *link, int page)
{
    uint32_t h, orig_cflags;
    tb_page_addr_t phys_pc;
    bool incoming;

    qemu_spin_lock(&tb->jmp_lock);
    orig_cflags = tb_cflags(tb);
    if (unlikely(orig_cflags & CF_INVALID)) {
        qemu_spin_unlock(&tb->jmp_lock);
        return;
    }
    qatomic_set(&tb->cflags, orig_cflags | CF_INVALID);
    /* No new incoming jumps can be added after CF_INVALID is visible. */
    incoming = tb->jmp_list_head != 0;
    qemu_spin_unlock(&tb->jmp_lock);

    /* remove the TB from the hash list */
    phys_pc = tb_page_addr0(tb);
    h = tb_hash_func(phys_pc, (orig_cflags & CF_PCREL ? 0 : tb->pc),
                     tb->flags, tb->cs_base, orig_cflags);
    if (!qht_remove(&tb_ctx.htable, tb, h)) {
        return;
    }
#ifdef _WIN32
    if (unlikely(track_invalidations)) {
        qht_insert(&invalidated_tbs, tb, h, NULL);
    }
#endif

    /* remove the TB from the page list */
    if (rm_from_page_list) {
        tb_remove(tb, link, page);
    }

    tb_jmp_cache_inval_tb(tb, orig_cflags);

    /* Close each generated exit even if it has no destination. A concurrent
     * linker must lose its CAS or publish a link for us to remove. */
#pragma GCC unroll 5
    for (int n = 0; n < TB_JMP_SLOTS; n++) {
        if (tb->jmp_reset_offset[n] != TB_JMP_OFFSET_INVALID) {
            TBLink ptr = qatomic_or_fetch(&tb->jmp_dest[n], 1);
            TranslationBlock *dest = tb_link_ptr(ptr, NULL);

            if (dest) {
                tb_remove_from_jmp_list(tb, n, ptr, dest);
            }
        }
    }

    /* suppress any remaining jumps to this TB */
    if (incoming) {
        tb_jmp_unlink(tb);
    }

    qatomic_inc(&tb_ctx.tb_phys_invalidate_count);
}

static void tb_phys_invalidate__locked(TranslationBlock *tb, TBLink *link, int n)
{
    qemu_thread_jit_write();
    do_tb_phys_invalidate(tb, true, link, n);
    qemu_thread_jit_execute();
}

/*
 * Invalidate one TB.
 */
void tb_phys_invalidate(TranslationBlock *tb, tb_page_addr_t page_addr)
{
    if (page_addr == -1 && tb_page_addr0(tb) != -1) {
        tb_lock_pages(tb);
        do_tb_phys_invalidate(tb, true, NULL, 0);
        tb_unlock_pages(tb);
    } else {
        do_tb_phys_invalidate(tb, false, NULL, 0);
    }
}

/*
 * Add a new TB and link it to the physical page tables.
 *
 * Returns a pointer @tb, or a pointer to an existing TB that matches @tb.
 * Note that in !user-mode, another thread might have already added a TB
 * for the same block of guest code that @tb corresponds to. In that case,
 * the caller should discard the original @tb, and use instead the returned TB.
 */
TranslationBlock *tb_link_page(TranslationBlock *tb)
{
    void *existing_tb = NULL;
    tb_page_addr_t first = tb_page_addr0(tb) >> TARGET_PAGE_BITS;
    tb_page_addr_t second = tb_page_addr1(tb) >> TARGET_PAGE_BITS;
    PageDesc *p0 = page_find(first), *p1 = NULL;
    uint32_t h;

    tcg_debug_assert(!(tb->cflags & CF_INVALID));

    assert(tb_page_addr0(tb) != -1);
    if (unlikely(tb_page_addr1(tb) != -1) && first != second) {
        p1 = page_find(second);
        tb_page_add(p1, tb, 1);
    }
    tb_page_add(p0, tb, 0);

    /* add in the hash table */
    h = tb_hash_func(tb_page_addr0(tb), (tb->cflags & CF_PCREL ? 0 : tb->pc),
                     tb->flags, tb->cs_base, tb->cflags);
    qht_insert(&tb_ctx.htable, tb, h, &existing_tb);
#ifdef _WIN32
    if (unlikely(fastqvm_profile && track_invalidations)) {
        /* 页锁仍在，完整比较物理页和执行上下文。重复插入优先计入并发竞争。 */
        if (existing_tb) {
            fastqvm_profile->duplicates++;
        } else {
            RCU_READ_LOCK_GUARD();
            if (qht_lookup(&invalidated_tbs, tb, h)) {
                fastqvm_profile->rebuilt++;
            }
        }
    }
#endif

    /* Both list heads are still ours under the translation page locks. */
    if (unlikely(existing_tb)) {
        p0->first_tb = tb->page_next[0];
        if (p1) {
            p1->first_tb = tb->page_next[1];
        }
        tb = existing_tb;
    }
    if (p1) {
        page_unlock(p1);
    }
    page_unlock(p0);
    return tb;
}

/*
 * Return false if removing an intersecting TB would require another lock.
 * The caller retries with ordered locks. Already removed TBs stay removed,
 * so preserve precise SMC state across the retry.
 */
static bool tb_invalidate_phys_page_range__locked(CPUState *cpu, PageDesc *p,
                                                  tb_page_addr_t start,
                                                  tb_page_addr_t last,
                                                  uintptr_t retaddr,
                                                  bool single_lock,
                                                  bool *current_tb_modified)
{
    TranslationBlock *tb;
    PageForEachNext n;
    TBLink *link = &p->first_tb;
    TranslationBlock *current_tb = NULL;

    assert_page_locked(p);
    tcg_debug_assert(((start ^ last) & TARGET_PAGE_MASK) == 0);

    PAGE_FOR_EACH_TB(start, last, p, tb, n) {
        if (!tb_page_overlaps(tb, n, start, last)) {
            link = &tb->page_next[n];
            continue;
        }
        if (unlikely(single_lock && tb_page_addr1(tb) != -1 &&
                     ((tb_page_addr0(tb) ^ tb_page_addr1(tb)) &
                      TARGET_PAGE_MASK))) {
            return false;
        }
        if (retaddr && !current_tb && cpu && cpu->cc->tcg_ops->precise_smc) {
            current_tb = tcg_tb_lookup(retaddr);
        }
        if (unlikely(current_tb == tb) &&
            (tb_cflags(tb) & CF_COUNT_MASK) != 1) {
            *current_tb_modified = true;
            cpu_restore_state_from_tb(cpu, tb, retaddr);
        }
        tb_phys_invalidate__locked(tb, link, n);
    }

    if (!p->first_tb) {
        tlb_unprotect_code(start);
    }
    return true;
}

/* Keep the lock set off the single-page caller's stack. */
static void __attribute__((noinline))
tb_invalidate_pages(CPUState *cpu, tb_page_addr_t start, tb_page_addr_t last,
                    uintptr_t retaddr, bool *modified)
{
    struct page_collection pages;
    tb_page_addr_t index = start >> TARGET_PAGE_BITS;
    tb_page_addr_t index_last = last >> TARGET_PAGE_BITS;

    page_collection_lock(&pages, start, last);
    for (; index <= index_last; index++) {
        struct page_entry *pe = page_collection_lookup(&pages, index);
        tb_page_addr_t base = index << TARGET_PAGE_BITS;

        if (pe) {
            tb_page_addr_t end = MIN(base | ~TARGET_PAGE_MASK, last);

            tb_invalidate_phys_page_range__locked(cpu, pe->pd, MAX(base, start),
                                                 end, retaddr, false, modified);
        }
    }
    page_collection_unlock(&pages);
}

/* Invalidate the inclusive range. A CPU store supplies a return address
 * for precise SMC. DMA and watchpoint invalidations pass zero. */
static void tb_invalidate_range(CPUState *cpu, tb_page_addr_t start,
                                tb_page_addr_t last, uintptr_t retaddr)
{
    tb_page_addr_t index = start >> TARGET_PAGE_BITS;
    tb_page_addr_t index_last = last >> TARGET_PAGE_BITS;
    bool modified = false;

    if (likely(index == index_last)) {
        PageDesc *p = page_find(index);
        bool done;

        if (!p) {
            return;
        }
        /* Serialize even an empty list with tb_page_add and code protection. */
        page_lock(p);
        if (!p->first_tb) {
            tlb_unprotect_code(start);
            page_unlock(p);
            return;
        }
        done = tb_invalidate_phys_page_range__locked(cpu, p, start, last,
                                                     retaddr, true, &modified);
        page_unlock(p);
        if (likely(done)) {
            goto out;
        }
    }

    tb_invalidate_pages(cpu, start, last, retaddr, &modified);

 out:
    if (unlikely(modified)) {
        cpu->cflags_next_tb = 1 | CF_NOIRQ | curr_cflags(cpu);
        cpu_loop_exit_noexc(cpu);
    }
}

void tb_invalidate_phys_range(CPUState *cpu, tb_page_addr_t start,
                              tb_page_addr_t last)
{
    tb_invalidate_range(cpu, start, last, 0);
}

void tb_invalidate_phys_range_fast(CPUState *cpu, ram_addr_t start,
                                   unsigned len, uintptr_t ra)
{
    tb_invalidate_range(cpu, start, start + len - 1, ra);
}
