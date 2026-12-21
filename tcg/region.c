/*
 * Memory region management for Tiny Code Generator for QEMU
 *
 * Copyright (c) 2008 Fabrice Bellard
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "qemu/osdep.h"
#include "qemu/units.h"
#include "qemu/madvise.h"
#include "qemu/mprotect.h"
#include "qemu/memalign.h"
#include "qemu/cacheinfo.h"
#include "qemu/error-report.h"
#include "qemu/timer.h"
#include "qapi/error.h"
#include "tcg/tcg.h"
#include "exec/translation-block.h"
#include "tcg-internal.h"
#include "qemu/sinapis-shadow-tcg.h"
#include "host/cpuinfo.h"


/*
 * Local source-level compatibility with Unix.
 * Used by tcg_region_init below.
 */
#if defined(_WIN32)
#define PROT_READ   1
#define PROT_WRITE  2
#define PROT_EXEC   4
#ifdef CONFIG_TCG_INTERPRETER
#define TCG_WIN_PROTECT PAGE_READWRITE
#else
#define TCG_WIN_PROTECT PAGE_EXECUTE_READWRITE
#endif
#endif

/*
 * D01/D02/D03/D04/D10: TCG region flush policy, memory-pressure hysteresis,
 * committed-prefix accounting, fine-grained flush diagnostics, and opt-in
 * bounded-overhead hotspot sampling.
 *
 * All public diagnostic symbols are declared below so no shared header needs
 * to be modified (preserving ABI isolation for untouched objects).
 */

typedef enum TcgFlushPolicy {
    TCG_FLUSH_POLICY_DECOMMIT = 0,
    TCG_FLUSH_POLICY_RETAIN = 1,
    TCG_FLUSH_POLICY_BOUNDED = 2,
} TcgFlushPolicy;

typedef enum TcgFlushReason {
    TCG_FLUSH_REASON_UNKNOWN = 0,
    TCG_FLUSH_REASON_REGION_FULL = 1,
    TCG_FLUSH_REASON_EXPLICIT = 2,
    TCG_FLUSH_REASON_REMAP = 3,
    TCG_FLUSH_REASON_CODE_INVAL = 4,
    TCG_FLUSH_REASON_COMMIT_OOM = 5,
} TcgFlushReason;

typedef struct TcgHostMemInfo {
    bool valid;
    uint64_t avail_phys_bytes;
    uint64_t avail_commit_bytes;
} TcgHostMemInfo;

#define TCG_REGION_DIAG_VERSION 2U

typedef struct TcgRegionDiagSnapshot {
    uint32_t version;
    uint32_t struct_size;
    uint32_t policy;
    uint32_t pressure_active;
    uint32_t last_flush_reason;
    uint32_t reserved0;
    uint64_t flush_seq;
    uint64_t flush_region_full;
    uint64_t flush_explicit;
    uint64_t flush_remap;
    uint64_t flush_code_inval;
    uint64_t flush_commit_oom;
    uint64_t flush_unknown;
    uint64_t code_capacity_bytes;
    uint64_t code_used_before_bytes;
    uint64_t code_used_after_bytes;
    uint64_t committed_prefix_bytes;
    uint64_t min_active_retain_bytes;
    uint64_t retain_limit_bytes;
    uint64_t actual_decommitted_bytes_total;
    uint64_t last_decommitted_bytes;
    uint64_t last_flush_duration_ns;
    uint64_t last_flush_mono_ns;
    uint64_t last_first_retrans_ns;
    uint64_t commit_fail_count;
    uint64_t decommit_fail_count;
    uint64_t current_region_idx;
    uint64_t committed_regions;
    uint64_t total_regions;
    uint64_t last_avail_phys_bytes;
    uint64_t last_avail_commit_bytes;
    uint64_t pressure_transitions;
    uint64_t last_tbs_before_flush;
} TcgRegionDiagSnapshot;

/* External diagnostic entry points (prototypes to satisfy -Wmissing-prototypes) */
void tcg_region_note_flush_reason(uint32_t reason);
bool tcg_region_get_diag_snapshot(TcgRegionDiagSnapshot *out, size_t out_size);
const char *tcg_region_flush_policy_name(uint32_t policy);
const char *tcg_region_flush_reason_name(uint32_t reason);
void tcg_hotspot_maybe_dump(bool force);

#define TCG_DEFAULT_BOUNDED_RETAIN_MB   512ULL
#define TCG_DEFAULT_MEM_LOW_MB         1024ULL
#define TCG_DEFAULT_MEM_HIGH_MB        1536ULL
#define TCG_DEFAULT_MEM_HYST_MIN_MB     128ULL
#define TCG_DEFAULT_MEM_COOLDOWN_MS     500ULL

/* D10: fixed-size open-addressing hotspot table (default OFF, zero hot-path malloc) */
#define TCG_HOTSPOT_BUCKETS 4096U
#define TCG_HOTSPOT_MASK    (TCG_HOTSPOT_BUCKETS - 1U)
#define TCG_HOTSPOT_MAX_PROBE 8U
#define TCG_HOTSPOT_MAX_TOP   64U

typedef enum TcgHotspotSortMode {
    TCG_HOTSPOT_SORT_TRANSLATIONS = 0,
    TCG_HOTSPOT_SORT_REGENERATIONS = 1,
    TCG_HOTSPOT_SORT_CODE_BYTES = 2,
    TCG_HOTSPOT_SORT_INVAL = 3,
} TcgHotspotSortMode;

typedef struct TcgHotspotEntry {
    uint64_t pc;
    uint64_t translations;
    uint64_t regenerations;
    uint64_t code_bytes_total;
    uint32_t code_bytes_max;
    uint32_t guest_bytes_last;
    uint32_t last_flush_epoch;
    uint32_t src_region_full;
    uint32_t src_commit_oom;
    uint32_t src_explicit;
    uint32_t src_remap;
    uint32_t src_code_inval;
    uint32_t src_dup_race;
    uint32_t src_temp_io;
    uint32_t occupied;
} TcgHotspotEntry;

typedef struct TcgHotspotState {
    bool enabled;
    bool initialized;
    bool atexit_registered;
    uint32_t sample_n;
    uint32_t top_n;
    uint64_t interval_ns;
    TcgHotspotSortMode sort_mode;
    QemuMutex lock;
    TcgHotspotEntry *table;
    uint64_t samples_recorded;
    uint64_t lock_contended_skips;
    uint64_t table_overflow_skips;
    uint64_t dup_remove_events;
    uint64_t last_dump_mono_ns;
    uint64_t dump_seq;
} TcgHotspotState;

static TcgHotspotState hotspot_state;
static __thread uint32_t hotspot_tls_counter;

struct tcg_region_tree {
    QemuMutex lock;
    TranslationBlock **blocks;
    size_t count, capacity;
    /* padding to avoid false sharing is computed at run-time */
};

/*
 * We divide code_gen_buffer into equally-sized "regions" that TCG threads
 * dynamically allocate from as demand dictates. Given appropriate region
 * sizing, this minimizes flushes even when some TCG threads generate a lot
 * more code than others.
 */
struct tcg_region_state {
    QemuMutex lock;

    /* fields set at init time */
    void *start_aligned;
    void *after_prologue;
    size_t n;
    size_t size; /* size of one region */
    size_t stride; /* .size + guard size */
    size_t total_size; /* size of entire buffer, >= n * stride */

    /* D01/D02 policy configuration (set at init time) */
    TcgFlushPolicy policy;
    uint64_t retain_limit_bytes;
    uint64_t mem_low_bytes;
    uint64_t mem_high_bytes;
    uint64_t mem_cooldown_ns;
    bool flush_log_enabled;

    /* fields protected by the lock */
    size_t current; /* current region index (active allocation cursor) */
    size_t agg_size_full; /* aggregate size of full regions */

    /* D03: explicit committed-prefix & decommit accounting (protected by lock) */
    size_t committed; /* count of committed prefix regions [0, committed) */
    uint64_t committed_prefix_bytes;
    uint64_t min_active_retain_bytes;
    uint64_t actual_decommitted_bytes;
    uint64_t last_decommitted_bytes;
    bool commit_failed; /* commit failed since last flush */
    bool region_exhausted; /* reached region.current == region.n since last flush */
    uint64_t commit_fail_count;
    uint64_t decommit_fail_count;

    /* D02: host memory pressure hysteresis (protected by lock) */
    bool pressure_active;
    uint64_t last_mem_query_ns;
    TcgHostMemInfo last_mem_info;
    uint64_t pressure_transitions;

    /* D04: fine-grained flush diagnostics (protected by lock) */
    uint64_t flush_seq;
    uint64_t flush_region_full;
    uint64_t flush_explicit;
    uint64_t flush_remap;
    uint64_t flush_code_inval;
    uint64_t flush_commit_oom;
    uint64_t flush_unknown;
    uint32_t last_flush_reason;
    uint64_t code_used_before_bytes;
    uint64_t code_used_after_bytes;
    uint64_t last_flush_duration_ns;
    uint64_t last_flush_mono_ns;
    uint64_t last_tbs_before_flush;
};

static struct tcg_region_state region;

/* Lock-free atomic state for D04 pending reason & first re-translation window */
static uint32_t region_pending_reason;
static uint32_t region_retrans_pending;
static uint64_t region_flush_end_mono_ns;
static uint64_t region_last_first_retrans_ns;
static uint32_t region_flush_epoch;
static uint32_t region_last_reason_atomic;

#ifdef SINAPIS_X64_COMPACT_TB
uintptr_t tcg_tb_base;
#endif

#define VTA_CHUNK (256 * KiB)

struct tcg_tb_arena_state {
    QemuMutex lock;
    bool enabled;
    void *base;
    size_t size;
    size_t stride;
    size_t next_offset;
    size_t committed_bytes;
    size_t peak_committed;
    uint64_t gen;
    bool commit_failed;
    bool exhausted;
    uint64_t commit_fail_count;
    uint64_t decommit_count;
    uint64_t decommit_bytes;
};

static struct tcg_tb_arena_state tb_arena;

static __thread char *vta_cur;
static __thread char *vta_end;
static __thread uint64_t vta_tgen;
static __thread TranslationBlock *vta_last_tb;
static __thread void *vta_last_code;
static __thread bool vta_overflow;

bool tcg_tb_arena_enabled(void)
{
    return tb_arena.enabled;
}

/*
 * This is an array of struct tcg_region_tree's, with padding.
 * We use void * to simplify the computation of region_trees[i]; each
 * struct is found every tree_size bytes.
 */
static void *region_trees;
static size_t tree_size;

bool in_code_gen_buffer(const void *p)
{
    /*
     * Much like it is valid to have a pointer to the byte past the
     * end of an array (so long as you don't dereference it), allow
     * a pointer to the byte past the end of the code gen buffer.
     */
    return (size_t)(p - region.start_aligned) <= region.total_size;
}

#ifndef CONFIG_TCG_INTERPRETER
static int host_prot_read_exec(void)
{
#if defined(CONFIG_LINUX) && defined(HOST_AARCH64) && defined(PROT_BTI)
    if (cpuinfo & CPUINFO_BTI) {
        return PROT_READ | PROT_EXEC | PROT_BTI;
    }
#endif
    return PROT_READ | PROT_EXEC;
}
#endif

#ifdef CONFIG_DEBUG_TCG
const void *tcg_splitwx_to_rx(void *rw)
{
    /* Pass NULL pointers unchanged. */
    if (rw) {
        assert(in_code_gen_buffer(rw));
        rw += tcg_splitwx_diff;
    }
    return rw;
}

void *tcg_splitwx_to_rw(const void *rx)
{
    /* Pass NULL pointers unchanged. */
    if (rx) {
        rx -= tcg_splitwx_diff;
        /* Assert that we end with a pointer in the rw region. */
        assert(in_code_gen_buffer(rx));
    }
    return (void *)rx;
}
#endif /* CONFIG_DEBUG_TCG */

/* compare a pointer @ptr and a tb_tc @s */
static int ptr_cmp_tb_tc(const void *ptr, const struct tb_tc *s)
{
    if (ptr >= s->ptr + s->size) {
        return 1;
    } else if (ptr < s->ptr) {
        return -1;
    }
    return 0;
}

/* Each region has one translator allocating forward. A sorted pointer vector
 * makes insertion an append and keeps exact host-PC recovery logarithmic.
 * Keep a lower bound for rollback, out-of-order insertion and address reuse. */
static size_t tb_lower_bound(const struct tcg_region_tree *rt, const void *pc)
{
    size_t lo = 0, hi = rt->count;

    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (rt->blocks[mid]->tc.ptr < pc) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static void tb_destroy(gpointer value)
{
    TranslationBlock *tb = value;
    qemu_spin_destroy(&tb->jmp_lock);
}

static void tcg_region_trees_init(void)
{
    size_t i;

    tree_size = ROUND_UP(sizeof(struct tcg_region_tree), qemu_dcache_linesize);
    region_trees = qemu_memalign(qemu_dcache_linesize, region.n * tree_size);
    for (i = 0; i < region.n; i++) {
        struct tcg_region_tree *rt = region_trees + i * tree_size;

        qemu_mutex_init(&rt->lock);
        rt->blocks = NULL;
        rt->count = rt->capacity = 0;
    }
}

/*
 * D01/D02/D03/D04/D10 helper functions.
 */

static uint64_t tcg_region_mono_ns(void)
{
    int64_t now = get_clock();
    return now > 0 ? (uint64_t)now : 0ULL;
}

static uint64_t tcg_parse_env_u64(const char *name, uint64_t def_val,
                                  uint64_t min_val, uint64_t max_val,
                                  bool *was_set)
{
    const char *s = g_getenv(name);
    char *end = NULL;
    unsigned long long parsed;

    if (was_set) {
        *was_set = false;
    }
    if (!s || !*s) {
        return def_val;
    }
    while (*s == ' ' || *s == '\t') {
        s++;
    }
    if (*s == '-' || *s == '\0') {
        return def_val;
    }
    errno = 0;
    parsed = strtoull(s, &end, 10);
    if (errno != 0 || end == s) {
        return def_val;
    }
    while (*end == ' ' || *end == '\t') {
        end++;
    }
    if (*end != '\0') {
        return def_val;
    }
    if (was_set) {
        *was_set = true;
    }
    if ((uint64_t)parsed < min_val) {
        return min_val;
    }
    if ((uint64_t)parsed > max_val) {
        return max_val;
    }
    return (uint64_t)parsed;
}

const char *tcg_region_flush_policy_name(uint32_t policy)
{
    switch ((TcgFlushPolicy)policy) {
    case TCG_FLUSH_POLICY_DECOMMIT:
        return "decommit";
    case TCG_FLUSH_POLICY_RETAIN:
        return "retain";
    case TCG_FLUSH_POLICY_BOUNDED:
        return "bounded";
    default:
        return "unknown";
    }
}

const char *tcg_region_flush_reason_name(uint32_t reason)
{
    switch ((TcgFlushReason)reason) {
    case TCG_FLUSH_REASON_REGION_FULL:
        return "region_full";
    case TCG_FLUSH_REASON_EXPLICIT:
        return "explicit_flush";
    case TCG_FLUSH_REASON_REMAP:
        return "remap";
    case TCG_FLUSH_REASON_CODE_INVAL:
        return "code_invalidation";
    case TCG_FLUSH_REASON_COMMIT_OOM:
        return "commit_oom";
    case TCG_FLUSH_REASON_UNKNOWN:
    default:
        return "unknown";
    }
}

/*
 * D01: Resolve flush policy with explicit rollback compatibility.
 *
 * Precedence:
 *   1. SINAPIS_TCG_FLUSH_POLICY = decommit | retain | bounded
 *   2. SINAPIS_TCG_KEEP_TB      = 0 (decommit) | 1 (retain) | bounded
 *   3. FASTQVM_TCG_DECOMMIT_ON_FLUSH = 1 (decommit) | 0 (retain)
 *   4. Default: decommit (conservative upstream default; never flips all
 *      machines implicitly).
 */
static TcgFlushPolicy tcg_resolve_flush_policy(const char **source_out)
{
    const char *v;

    v = g_getenv("SINAPIS_TCG_FLUSH_POLICY");
    if (v && *v) {
        if (!g_ascii_strcasecmp(v, "decommit") || !g_strcmp0(v, "0")) {
            *source_out = "SINAPIS_TCG_FLUSH_POLICY";
            return TCG_FLUSH_POLICY_DECOMMIT;
        }
        if (!g_ascii_strcasecmp(v, "retain") || !g_strcmp0(v, "1")) {
            *source_out = "SINAPIS_TCG_FLUSH_POLICY";
            return TCG_FLUSH_POLICY_RETAIN;
        }
        if (!g_ascii_strcasecmp(v, "bounded") || !g_strcmp0(v, "2")) {
            *source_out = "SINAPIS_TCG_FLUSH_POLICY";
            return TCG_FLUSH_POLICY_BOUNDED;
        }
        warn_report("invalid SINAPIS_TCG_FLUSH_POLICY='%s', falling back to decommit",
                    v);
        *source_out = "SINAPIS_TCG_FLUSH_POLICY(invalid->default)";
        return TCG_FLUSH_POLICY_DECOMMIT;
    }

    v = g_getenv("SINAPIS_TCG_KEEP_TB");
    if (v && *v) {
        if (!g_ascii_strcasecmp(v, "bounded")) {
            *source_out = "SINAPIS_TCG_KEEP_TB";
            return TCG_FLUSH_POLICY_BOUNDED;
        }
        if (!g_strcmp0(v, "1") || !g_ascii_strcasecmp(v, "true") ||
            !g_ascii_strcasecmp(v, "retain")) {
            *source_out = "SINAPIS_TCG_KEEP_TB";
            return TCG_FLUSH_POLICY_RETAIN;
        }
        if (!g_strcmp0(v, "0") || !g_ascii_strcasecmp(v, "false") ||
            !g_ascii_strcasecmp(v, "decommit")) {
            *source_out = "SINAPIS_TCG_KEEP_TB";
            return TCG_FLUSH_POLICY_DECOMMIT;
        }
        warn_report("invalid SINAPIS_TCG_KEEP_TB='%s', falling back to decommit",
                    v);
        *source_out = "SINAPIS_TCG_KEEP_TB(invalid->default)";
        return TCG_FLUSH_POLICY_DECOMMIT;
    }

    v = g_getenv("FASTQVM_TCG_DECOMMIT_ON_FLUSH");
    if (v && *v) {
        if (!g_strcmp0(v, "0") || !g_ascii_strcasecmp(v, "false")) {
            *source_out = "FASTQVM_TCG_DECOMMIT_ON_FLUSH";
            return TCG_FLUSH_POLICY_RETAIN;
        }
        *source_out = "FASTQVM_TCG_DECOMMIT_ON_FLUSH";
        return TCG_FLUSH_POLICY_DECOMMIT;
    }

    *source_out = "default";
    return TCG_FLUSH_POLICY_DECOMMIT;
}

static bool tcg_resolve_tb_arena_enabled(const char **source_out)
{
    const char *v;

    v = g_getenv("SINAPIS_TCG_TB_ARENA");
    if (v && *v) {
        if (!g_strcmp0(v, "0") || !g_ascii_strcasecmp(v, "false") ||
            !g_ascii_strcasecmp(v, "off")) {
            *source_out = "SINAPIS_TCG_TB_ARENA";
            return false;
        }
        if (!g_strcmp0(v, "1") || !g_ascii_strcasecmp(v, "true") ||
            !g_ascii_strcasecmp(v, "on")) {
            *source_out = "SINAPIS_TCG_TB_ARENA";
            return true;
        }
        warn_report("invalid SINAPIS_TCG_TB_ARENA='%s', falling back to enabled",
                    v);
        *source_out = "SINAPIS_TCG_TB_ARENA(invalid->default)";
        return true;
    }

    v = g_getenv("VPHONE_TB_ARENA");
    if (v && *v) {
        if (!g_strcmp0(v, "0") || !g_ascii_strcasecmp(v, "false") ||
            !g_ascii_strcasecmp(v, "off")) {
            *source_out = "VPHONE_TB_ARENA";
            return false;
        }
        *source_out = "VPHONE_TB_ARENA";
        return true;
    }

    *source_out = "default";
    return true;
}

static void tcg_tb_arena_init(const char **source_out, unsigned max_threads)
{
    const char *src = "default";
    bool want_enable;
    size_t align;
    size_t stride;
    uint64_t cap;
    uint64_t min_reserve_u64;
    uint64_t reserve_u64;
    uint64_t max_mb;
    size_t reserve;
    void *base;

    qemu_mutex_init(&tb_arena.lock);
    tb_arena.enabled = false;
    tb_arena.base = NULL;
    tb_arena.size = 0;
    tb_arena.stride = 0;
    tb_arena.next_offset = 0;
    tb_arena.committed_bytes = 0;
    tb_arena.peak_committed = 0;
    tb_arena.gen = 1;
    tb_arena.commit_failed = false;
    tb_arena.exhausted = false;
    tb_arena.commit_fail_count = 0;
    tb_arena.decommit_count = 0;
    tb_arena.decommit_bytes = 0;

    want_enable = tcg_resolve_tb_arena_enabled(&src);
    if (!want_enable) {
        *source_out = src;
        return;
    }

#if !defined(__x86_64__) && !defined(_M_X64)
    /* Non-x86-64 backends address jmp_target_addr via short PC-relative loads. */
    *source_out = "host_arch(forced-off)";
    return;
#endif

    if (tcg_splitwx_diff != 0) {
        warn_report("tcg tb_arena disabled because split-wx is active");
        *source_out = "splitwx(forced-off)";
        return;
    }

    align = MAX((size_t)CODE_GEN_ALIGN,
                MAX((size_t)qemu_dcache_linesize, (size_t)64));
    stride = ROUND_UP(sizeof(TranslationBlock), align);
    assert(stride >= 64 && (stride & 63) == 0 && stride <= VTA_CHUNK / 2);

    min_reserve_u64 = MAX((uint64_t)MAX(max_threads, 1u) * 2ULL, 16ULL) *
                      (uint64_t)VTA_CHUNK;
    cap = (uint64_t)tcg_code_capacity();
    /* Virtual reserve is cheap on 64-bit; reserve for >=128B avg TB code size
     * so tb_arena never exhausts ahead of code_gen_buffer on short-TB loads. */
    reserve_u64 = (cap / 128ULL) * (uint64_t)stride;
    reserve_u64 = ROUND_UP(reserve_u64, (uint64_t)VTA_CHUNK);
    if (reserve_u64 < min_reserve_u64) {
        reserve_u64 = min_reserve_u64;
    }

    max_mb = tcg_parse_env_u64("SINAPIS_TCG_TB_ARENA_MAX_MB",
                               0ULL, 0ULL, 3840ULL, NULL);
    if (max_mb > 0) {
        uint64_t cap_max = QEMU_ALIGN_DOWN(max_mb * (uint64_t)MiB,
                                           (uint64_t)VTA_CHUNK);
        if (cap_max < min_reserve_u64) {
            warn_report("SINAPIS_TCG_TB_ARENA_MAX_MB=%" PRIu64 " too small for "
                        "%u threads (need >= %" PRIu64 " MiB); disabling tb_arena",
                        max_mb, max_threads,
                        (min_reserve_u64 + (uint64_t)MiB - 1) / (uint64_t)MiB);
            *source_out = "max_mb_too_small(forced-off)";
            return;
        }
        if (reserve_u64 > cap_max) {
            reserve_u64 = cap_max;
        }
    }

#ifdef SINAPIS_X64_COMPACT_TB
    {
        uint64_t compact_max = QEMU_ALIGN_DOWN((uint64_t)UINT32_MAX,
                                               (uint64_t)VTA_CHUNK);
        if (reserve_u64 > compact_max) {
            reserve_u64 = compact_max;
        }
    }
#endif

    reserve = (size_t)reserve_u64;

#ifdef _WIN32
    base = VirtualAlloc(NULL, reserve, MEM_RESERVE, PAGE_READWRITE);
    if (!base) {
        warn_report("tcg tb_arena VirtualAlloc(MEM_RESERVE, %zu) failed "
                    "(Windows error %lu); falling back to inline TB descriptors",
                    reserve, GetLastError());
        *source_out = "reserve_failed";
        return;
    }
#else
    base = mmap(NULL, reserve, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        warn_report("tcg tb_arena mmap(%zu) failed (errno %d); "
                    "falling back to inline TB descriptors",
                    reserve, errno);
        *source_out = "reserve_failed";
        return;
    }
#endif

    tb_arena.base = base;
    tb_arena.size = reserve;
    tb_arena.stride = stride;
    tb_arena.enabled = true;
#ifdef SINAPIS_X64_COMPACT_TB
    tcg_tb_base = (uintptr_t)tb_arena.base;
#endif
    *source_out = src;
}

/*
 * D02: Query host available physical memory and commit headroom.
 * Only ever invoked from tcg_region_reset_all() with cooldown throttling;
 * never called on the TB translation hot path.
 */
static TcgHostMemInfo tcg_query_host_memory(void)
{
    TcgHostMemInfo info = { 0 };
#ifdef _WIN32
    MEMORYSTATUSEX st;
    memset(&st, 0, sizeof(st));
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        info.valid = true;
        info.avail_phys_bytes = (uint64_t)st.ullAvailPhys;
        info.avail_commit_bytes = (uint64_t)st.ullAvailPageFile;
    }
#elif defined(__linux__)
    FILE *fp = fopen("/proc/meminfo", "r");
    if (fp) {
        char line[128];
        uint64_t mem_avail_kb = 0;
        uint64_t mem_free_kb = 0;
        uint64_t commit_limit_kb = 0;
        uint64_t committed_as_kb = 0;
        bool has_avail = false;
        bool has_free = false;
        bool has_climit = false;
        bool has_cas = false;

        while (fgets(line, sizeof(line), fp)) {
            unsigned long long val_kb = 0;
            if (sscanf(line, "MemAvailable: %llu kB", &val_kb) == 1) {
                mem_avail_kb = (uint64_t)val_kb;
                has_avail = true;
            } else if (sscanf(line, "MemFree: %llu kB", &val_kb) == 1) {
                mem_free_kb = (uint64_t)val_kb;
                has_free = true;
            } else if (sscanf(line, "CommitLimit: %llu kB", &val_kb) == 1) {
                commit_limit_kb = (uint64_t)val_kb;
                has_climit = true;
            } else if (sscanf(line, "Committed_AS: %llu kB", &val_kb) == 1) {
                committed_as_kb = (uint64_t)val_kb;
                has_cas = true;
            }
        }
        fclose(fp);
        if (has_avail || has_free) {
            uint64_t phys_kb = has_avail ? mem_avail_kb : mem_free_kb;
            info.valid = true;
            info.avail_phys_bytes = phys_kb * 1024ULL;
            if (has_climit && has_cas) {
                info.avail_commit_bytes = (commit_limit_kb > committed_as_kb)
                    ? (commit_limit_kb - committed_as_kb) * 1024ULL
                    : 0ULL;
            } else {
                info.avail_commit_bytes = info.avail_phys_bytes;
            }
        }
    }
#endif
    return info;
}

static void tcg_update_pressure_state__locked(uint64_t now_ns)
{
    bool need_query;

    if (region.mem_low_bytes == 0) {
        region.pressure_active = false;
        return;
    }

    need_query = !region.last_mem_info.valid ||
                 now_ns < region.last_mem_query_ns ||
                 (now_ns - region.last_mem_query_ns) >= region.mem_cooldown_ns;
    if (need_query) {
        TcgHostMemInfo fresh = tcg_query_host_memory();
        region.last_mem_query_ns = now_ns;
        if (fresh.valid) {
            region.last_mem_info = fresh;
        }
    }

    if (!region.last_mem_info.valid) {
        return;
    }

    /* Hysteresis: enter pressure below low watermark, exit only above high. */
    if (!region.pressure_active) {
        if (region.last_mem_info.avail_phys_bytes < region.mem_low_bytes ||
            region.last_mem_info.avail_commit_bytes < region.mem_low_bytes) {
            region.pressure_active = true;
            region.pressure_transitions++;
        }
    } else {
        if (region.last_mem_info.avail_phys_bytes >= region.mem_high_bytes &&
            region.last_mem_info.avail_commit_bytes >= region.mem_high_bytes) {
            region.pressure_active = false;
            region.pressure_transitions++;
        }
    }
}

/*
 * D10: Bounded-overhead hotspot sampling (default OFF).
 * Uses a fixed-size open-addressing table allocated once at tcg_region_init().
 * Zero heap allocations on the TB hot path; trylock avoids contention stalls.
 */
static uint32_t tcg_hotspot_hash_pc(uint64_t pc)
{
    uint64_t x = pc ^ (pc >> 30);
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (uint32_t)x & TCG_HOTSPOT_MASK;
}

static uint64_t tcg_hotspot_entry_score(const TcgHotspotEntry *e,
                                        TcgHotspotSortMode mode)
{
    switch (mode) {
    case TCG_HOTSPOT_SORT_REGENERATIONS:
        return e->regenerations;
    case TCG_HOTSPOT_SORT_CODE_BYTES:
        return e->code_bytes_total;
    case TCG_HOTSPOT_SORT_INVAL:
        return (uint64_t)e->src_region_full + (uint64_t)e->src_commit_oom +
               (uint64_t)e->src_explicit + (uint64_t)e->src_remap +
               (uint64_t)e->src_code_inval + (uint64_t)e->src_dup_race +
               (uint64_t)e->src_temp_io;
    case TCG_HOTSPOT_SORT_TRANSLATIONS:
    default:
        return e->translations;
    }
}

static const char *tcg_hotspot_sort_name(TcgHotspotSortMode mode)
{
    switch (mode) {
    case TCG_HOTSPOT_SORT_REGENERATIONS:
        return "regenerations";
    case TCG_HOTSPOT_SORT_CODE_BYTES:
        return "code_bytes";
    case TCG_HOTSPOT_SORT_INVAL:
        return "inval";
    case TCG_HOTSPOT_SORT_TRANSLATIONS:
    default:
        return "translations";
    }
}

static void tcg_hotspot_record_insert(const TranslationBlock *tb)
{
    uint32_t sample_n;
    uint32_t tick;
    uint64_t pc;
    uint32_t code_sz;
    uint32_t guest_sz;
    bool is_temp;
    uint32_t cur_epoch;
    uint32_t last_reason;
    uint32_t idx;
    uint32_t p;

    if (likely(!hotspot_state.enabled)) {
        return;
    }
    sample_n = hotspot_state.sample_n;
    tick = ++hotspot_tls_counter;
    if (sample_n > 1U && (tick % sample_n) != 0U) {
        return;
    }
    if (!hotspot_state.table) {
        return;
    }

    pc = (uint64_t)tb->pc;
    if (pc == 0 && (tb_cflags(tb) & CF_PCREL)) {
        pc = (uint64_t)tb_page_addr0(tb);
    }
    code_sz = tb->tc.size > UINT32_MAX ? UINT32_MAX : (uint32_t)tb->tc.size;
    guest_sz = (uint32_t)tb->size;
    is_temp = (tb_page_addr0(tb) == (tb_page_addr_t)-1);
    cur_epoch = qatomic_read(&region_flush_epoch);
    last_reason = qatomic_read(&region_last_reason_atomic);

    if (qemu_mutex_trylock(&hotspot_state.lock) != 0) {
        qatomic_inc(&hotspot_state.lock_contended_skips);
        return;
    }

    idx = tcg_hotspot_hash_pc(pc);
    for (p = 0; p < TCG_HOTSPOT_MAX_PROBE; p++) {
        TcgHotspotEntry *e = &hotspot_state.table[(idx + p) & TCG_HOTSPOT_MASK];
        if (!e->occupied) {
            memset(e, 0, sizeof(*e));
            e->occupied = 1U;
            e->pc = pc;
            e->translations = 1ULL;
            e->code_bytes_total = code_sz;
            e->code_bytes_max = code_sz;
            e->guest_bytes_last = guest_sz;
            e->last_flush_epoch = cur_epoch;
            if (is_temp) {
                e->src_temp_io = 1U;
            }
            hotspot_state.samples_recorded++;
            qemu_mutex_unlock(&hotspot_state.lock);
            return;
        }
        if (e->pc == pc) {
            e->translations++;
            e->regenerations++;
            e->code_bytes_total += code_sz;
            if (code_sz > e->code_bytes_max) {
                e->code_bytes_max = code_sz;
            }
            e->guest_bytes_last = guest_sz;
            if (is_temp) {
                e->src_temp_io++;
            } else if (cur_epoch != e->last_flush_epoch) {
                switch ((TcgFlushReason)last_reason) {
                case TCG_FLUSH_REASON_REGION_FULL:
                    e->src_region_full++;
                    break;
                case TCG_FLUSH_REASON_COMMIT_OOM:
                    e->src_commit_oom++;
                    break;
                case TCG_FLUSH_REASON_REMAP:
                    e->src_remap++;
                    break;
                case TCG_FLUSH_REASON_CODE_INVAL:
                    e->src_code_inval++;
                    break;
                case TCG_FLUSH_REASON_EXPLICIT:
                case TCG_FLUSH_REASON_UNKNOWN:
                default:
                    e->src_explicit++;
                    break;
                }
            } else {
                e->src_code_inval++;
            }
            e->last_flush_epoch = cur_epoch;
            hotspot_state.samples_recorded++;
            qemu_mutex_unlock(&hotspot_state.lock);
            return;
        }
    }

    hotspot_state.table_overflow_skips++;
    qemu_mutex_unlock(&hotspot_state.lock);
}

static void tcg_hotspot_record_dup_remove(const TranslationBlock *tb)
{
    uint64_t pc;
    uint32_t idx;
    uint32_t p;

    if (likely(!hotspot_state.enabled) || !hotspot_state.table) {
        return;
    }

    pc = (uint64_t)tb->pc;
    if (pc == 0 && (tb_cflags(tb) & CF_PCREL)) {
        pc = (uint64_t)tb_page_addr0(tb);
    }

    if (qemu_mutex_trylock(&hotspot_state.lock) != 0) {
        return;
    }
    hotspot_state.dup_remove_events++;
    idx = tcg_hotspot_hash_pc(pc);
    for (p = 0; p < TCG_HOTSPOT_MAX_PROBE; p++) {
        TcgHotspotEntry *e = &hotspot_state.table[(idx + p) & TCG_HOTSPOT_MASK];
        if (!e->occupied) {
            break;
        }
        if (e->pc == pc) {
            e->src_dup_race++;
            break;
        }
    }
    qemu_mutex_unlock(&hotspot_state.lock);
}

void tcg_hotspot_maybe_dump(bool force)
{
    TcgHotspotEntry top[TCG_HOTSPOT_MAX_TOP];
    uint32_t top_count = 0;
    uint32_t limit;
    uint64_t now_ns;
    uint64_t samples_recorded;
    uint64_t lock_skips;
    uint64_t overflow_skips;
    uint64_t dup_events;
    uint64_t dump_seq;
    uint32_t occupied_buckets = 0;
    uint32_t i;

    if (likely(!hotspot_state.enabled) || !hotspot_state.table) {
        return;
    }

    now_ns = tcg_region_mono_ns();
    if (!force) {
        uint64_t prev = qatomic_read(&hotspot_state.last_dump_mono_ns);
        if (now_ns >= prev && (now_ns - prev) < hotspot_state.interval_ns) {
            return;
        }
    }

    limit = hotspot_state.top_n;
    if (limit == 0 || limit > TCG_HOTSPOT_MAX_TOP) {
        limit = 20U;
    }

    qemu_mutex_lock(&hotspot_state.lock);
    if (!force) {
        if (now_ns >= hotspot_state.last_dump_mono_ns &&
            (now_ns - hotspot_state.last_dump_mono_ns) < hotspot_state.interval_ns) {
            qemu_mutex_unlock(&hotspot_state.lock);
            return;
        }
    }
    qatomic_set(&hotspot_state.last_dump_mono_ns, now_ns);
    dump_seq = ++hotspot_state.dump_seq;
    samples_recorded = hotspot_state.samples_recorded;
    lock_skips = qatomic_read(&hotspot_state.lock_contended_skips);
    overflow_skips = hotspot_state.table_overflow_skips;
    dup_events = hotspot_state.dup_remove_events;

    for (i = 0; i < TCG_HOTSPOT_BUCKETS; i++) {
        const TcgHotspotEntry *e = &hotspot_state.table[i];
        uint64_t score;
        uint32_t pos;

        if (!e->occupied) {
            continue;
        }
        occupied_buckets++;
        score = tcg_hotspot_entry_score(e, hotspot_state.sort_mode);

        if (top_count < limit) {
            pos = top_count++;
            top[pos] = *e;
        } else {
            uint64_t worst = tcg_hotspot_entry_score(&top[top_count - 1U],
                                                     hotspot_state.sort_mode);
            if (score <= worst) {
                continue;
            }
            pos = top_count - 1U;
            top[pos] = *e;
        }

        while (pos > 0) {
            uint64_t prev_score = tcg_hotspot_entry_score(&top[pos - 1U],
                                                          hotspot_state.sort_mode);
            if (score <= prev_score) {
                break;
            }
            TcgHotspotEntry tmp = top[pos - 1U];
            top[pos - 1U] = top[pos];
            top[pos] = tmp;
            pos--;
        }
    }
    qemu_mutex_unlock(&hotspot_state.lock);

    if (top_count == 0 && !force) {
        return;
    }

    fprintf(stderr,
            "tcg_hotspot_hdr ver=1 seq=%" PRIu64 " mono_ns=%" PRIu64
            " final=%d sample_n=%u sort=%s top_n=%u occupied=%u/%u"
            " samples=%" PRIu64 " lock_skips=%" PRIu64
            " overflow_skips=%" PRIu64 " dup_removes=%" PRIu64 "\n",
            dump_seq, now_ns, force ? 1 : 0, hotspot_state.sample_n,
            tcg_hotspot_sort_name(hotspot_state.sort_mode), top_count,
            occupied_buckets, TCG_HOTSPOT_BUCKETS, samples_recorded,
            lock_skips, overflow_skips, dup_events);

    for (i = 0; i < top_count; i++) {
        const TcgHotspotEntry *e = &top[i];
        uint64_t avg_code = e->translations ? (e->code_bytes_total / e->translations) : 0ULL;
        fprintf(stderr,
                "tcg_hotspot seq=%" PRIu64 " rank=%u pc=0x%" PRIx64
                " translations=%" PRIu64 " regenerations=%" PRIu64
                " code_bytes_total=%" PRIu64 " code_bytes_avg=%" PRIu64
                " code_bytes_max=%u guest_bytes=%u"
                " src_region_full=%u src_commit_oom=%u src_explicit=%u"
                " src_remap=%u src_code_inval=%u src_dup_race=%u src_temp_io=%u\n",
                dump_seq, i + 1U, e->pc, e->translations, e->regenerations,
                e->code_bytes_total, avg_code, e->code_bytes_max,
                e->guest_bytes_last, e->src_region_full, e->src_commit_oom,
                e->src_explicit, e->src_remap, e->src_code_inval,
                e->src_dup_race, e->src_temp_io);
    }
}

static void tcg_hotspot_atexit_cb(void)
{
    tcg_hotspot_maybe_dump(true);
}

static void tcg_hotspot_init(void)
{
    const char *en;
    const char *sort_env;
    uint64_t sample_n;
    uint64_t top_n;
    uint64_t interval_ms;

    if (hotspot_state.initialized) {
        return;
    }
    hotspot_state.initialized = true;
    qemu_mutex_init(&hotspot_state.lock);

    en = g_getenv("SINAPIS_TCG_HOTSPOT_STATS");
    if (!en || g_strcmp0(en, "1") != 0) {
        hotspot_state.enabled = false;
        return;
    }

    sample_n = tcg_parse_env_u64("SINAPIS_TCG_HOTSPOT_SAMPLE_N", 16ULL,
                                 1ULL, 65536ULL, NULL);
    top_n = tcg_parse_env_u64("SINAPIS_TCG_HOTSPOT_TOP_N", 20ULL,
                              1ULL, TCG_HOTSPOT_MAX_TOP, NULL);
    interval_ms = tcg_parse_env_u64("SINAPIS_TCG_HOTSPOT_INTERVAL_MS", 10000ULL,
                                    500ULL, 600000ULL, NULL);

    hotspot_state.sort_mode = TCG_HOTSPOT_SORT_TRANSLATIONS;
    sort_env = g_getenv("SINAPIS_TCG_HOTSPOT_SORT");
    if (sort_env && *sort_env) {
        if (!g_ascii_strcasecmp(sort_env, "regenerations")) {
            hotspot_state.sort_mode = TCG_HOTSPOT_SORT_REGENERATIONS;
        } else if (!g_ascii_strcasecmp(sort_env, "code_bytes")) {
            hotspot_state.sort_mode = TCG_HOTSPOT_SORT_CODE_BYTES;
        } else if (!g_ascii_strcasecmp(sort_env, "inval")) {
            hotspot_state.sort_mode = TCG_HOTSPOT_SORT_INVAL;
        }
    }

    hotspot_state.table = g_new0(TcgHotspotEntry, TCG_HOTSPOT_BUCKETS);
    hotspot_state.sample_n = (uint32_t)sample_n;
    hotspot_state.top_n = (uint32_t)top_n;
    hotspot_state.interval_ns = interval_ms * 1000000ULL;
    hotspot_state.last_dump_mono_ns = tcg_region_mono_ns();
    hotspot_state.enabled = true;

    if (!hotspot_state.atexit_registered) {
        hotspot_state.atexit_registered = true;
        atexit(tcg_hotspot_atexit_cb);
    }

    fprintf(stderr,
            "tcg_hotspot_cfg enabled=1 buckets=%u sample_n=%u top_n=%u"
            " interval_ms=%" PRIu64 " sort=%s\n",
            TCG_HOTSPOT_BUCKETS, hotspot_state.sample_n, hotspot_state.top_n,
            interval_ms, tcg_hotspot_sort_name(hotspot_state.sort_mode));
}

void tcg_region_note_flush_reason(uint32_t reason)
{
    if (reason > TCG_FLUSH_REASON_COMMIT_OOM) {
        reason = TCG_FLUSH_REASON_UNKNOWN;
    }
    qatomic_set(&region_pending_reason, reason);
}

static struct tcg_region_tree *tc_ptr_to_region_tree(const void *p)
{
    size_t region_idx;

    /*
     * Like tcg_splitwx_to_rw, with no assert.  The pc may come from
     * a signal handler over which the caller has no control.
     */
    if (!in_code_gen_buffer(p)) {
        p -= tcg_splitwx_diff;
        if (!in_code_gen_buffer(p)) {
            return NULL;
        }
    }

    if (p < region.start_aligned) {
        region_idx = 0;
    } else {
        ptrdiff_t offset = p - region.start_aligned;

        if (offset > region.stride * (region.n - 1)) {
            region_idx = region.n - 1;
        } else {
            region_idx = offset / region.stride;
        }
    }
    return region_trees + region_idx * tree_size;
}

void tcg_tb_insert(TranslationBlock *tb)
{
    struct tcg_region_tree *rt = tc_ptr_to_region_tree(tb->tc.ptr);

    assert(rt != NULL);
    qemu_mutex_lock(&rt->lock);
    size_t pos = rt->count;
    if (unlikely(pos && rt->blocks[pos - 1]->tc.ptr >= tb->tc.ptr)) {
        pos = tb_lower_bound(rt, tb->tc.ptr);
        if (rt->blocks[pos]->tc.ptr == tb->tc.ptr) {
            assert(rt->blocks[pos]->tc.size == tb->tc.size);
            tb_destroy(rt->blocks[pos]);
            rt->blocks[pos] = tb;
            qemu_mutex_unlock(&rt->lock);
            goto out_diag;
        }
    }
    if (unlikely(rt->count == rt->capacity)) {
        rt->capacity = rt->capacity ? rt->capacity * 2 : 256;
        rt->blocks = g_renew(TranslationBlock *, rt->blocks, rt->capacity);
    }
    if (unlikely(pos < rt->count)) {
        memmove(rt->blocks + pos + 1, rt->blocks + pos,
                (rt->count - pos) * sizeof(*rt->blocks));
    }
    rt->blocks[pos] = tb;
    rt->count++;
    qemu_mutex_unlock(&rt->lock);

 out_diag:
    /* D04: close the first re-translation latency window after a full flush. */
    if (unlikely(qatomic_read(&region_retrans_pending) != 0U)) {
        if (qatomic_xchg(&region_retrans_pending, 0U) != 0U) {
            uint64_t end_ns = qatomic_read(&region_flush_end_mono_ns);
            uint64_t now_ns = tcg_region_mono_ns();
            uint64_t dt = (now_ns >= end_ns) ? (now_ns - end_ns) : 0ULL;
            qatomic_set(&region_last_first_retrans_ns, dt);
        }
    }
    /* D10: opt-in hotspot sampling (single branch when disabled). */
    if (unlikely(hotspot_state.enabled)) {
        tcg_hotspot_record_insert(tb);
    }
}

void tcg_tb_remove(TranslationBlock *tb)
{
    struct tcg_region_tree *rt = tc_ptr_to_region_tree(tb->tc.ptr);

    assert(rt != NULL);
    qemu_mutex_lock(&rt->lock);
    size_t pos = tb_lower_bound(rt, tb->tc.ptr);
    if (pos < rt->count && rt->blocks[pos]->tc.ptr == tb->tc.ptr) {
        tb_destroy(rt->blocks[pos]);
        rt->count--;
        memmove(rt->blocks + pos, rt->blocks + pos + 1,
                (rt->count - pos) * sizeof(*rt->blocks));
    }
    qemu_mutex_unlock(&rt->lock);

    if (unlikely(hotspot_state.enabled)) {
        tcg_hotspot_record_dup_remove(tb);
    }
}

/*
 * Find the TB 'tb' such that
 * tb->tc.ptr <= tc_ptr < tb->tc.ptr + tb->tc.size
 * Return NULL if not found.
 */
TranslationBlock *tcg_tb_lookup(uintptr_t tc_ptr)
{
    struct tcg_region_tree *rt = tc_ptr_to_region_tree((void *)tc_ptr);
    const void *pc = (void *)tc_ptr;
    TranslationBlock *tb = NULL;

    if (rt == NULL) {
        return NULL;
    }

    qemu_mutex_lock(&rt->lock);
    size_t pos = tb_lower_bound(rt, pc);
    if (pos < rt->count && rt->blocks[pos]->tc.ptr == pc) {
        tb = rt->blocks[pos];
    } else if (pos && !ptr_cmp_tb_tc(pc, &rt->blocks[pos - 1]->tc)) {
        tb = rt->blocks[pos - 1];
    }
    qemu_mutex_unlock(&rt->lock);
    return tb;
}

static void tcg_region_tree_lock_all(void)
{
    size_t i;

    for (i = 0; i < region.n; i++) {
        struct tcg_region_tree *rt = region_trees + i * tree_size;

        qemu_mutex_lock(&rt->lock);
    }
}

static void tcg_region_tree_unlock_all(void)
{
    size_t i;

    for (i = 0; i < region.n; i++) {
        struct tcg_region_tree *rt = region_trees + i * tree_size;

        qemu_mutex_unlock(&rt->lock);
    }
}

void tcg_tb_foreach(GTraverseFunc func, gpointer user_data)
{
    size_t i;

    tcg_region_tree_lock_all();
    for (i = 0; i < region.n; i++) {
        struct tcg_region_tree *rt = region_trees + i * tree_size;

        for (size_t j = 0; j < rt->count; j++) {
            TranslationBlock *tb = rt->blocks[j];
            if (func(&tb->tc, tb, user_data)) {
                break;
            }
        }
    }
    tcg_region_tree_unlock_all();
}

size_t tcg_nb_tbs(void)
{
    size_t nb_tbs = 0;
    size_t i;

    tcg_region_tree_lock_all();
    for (i = 0; i < region.n; i++) {
        struct tcg_region_tree *rt = region_trees + i * tree_size;

        nb_tbs += rt->count;
    }
    tcg_region_tree_unlock_all();
    return nb_tbs;
}

static size_t tcg_region_tree_reset_all(void)
{
    size_t i;
    size_t removed_tbs = 0;

    tcg_region_tree_lock_all();
    for (i = 0; i < region.n; i++) {
        struct tcg_region_tree *rt = region_trees + i * tree_size;

        /* Retain storage across flushes. Spin destruction is a no-op outside
         * TSAN builds, so a normal flush only resets the live prefix. */
        removed_tbs += rt->count;
        for (size_t j = 0; j < rt->count; j++) {
            tb_destroy(rt->blocks[j]);
        }
        rt->count = 0;
    }
    tcg_region_tree_unlock_all();
    return removed_tbs;
}

static void tcg_region_bounds(size_t curr_region, void **pstart, void **pend)
{
    void *start, *end;

    start = region.start_aligned + curr_region * region.stride;
    end = start + region.size;

    if (curr_region == 0) {
        start = region.after_prologue;
    }
    /* The final region may have a few extra pages due to earlier rounding. */
    if (curr_region == region.n - 1) {
        end = region.start_aligned + region.total_size;
    }

    *pstart = start;
    *pend = end;
}

/*
 * Full page-aligned backing range for a region (excludes the trailing guard
 * page). Region 0 starts at start_aligned (including prologue); all regions
 * > 0 start at start_aligned + idx * stride.
 */
static void tcg_region_commit_bounds(size_t idx, void **pstart, void **pend)
{
    void *start = region.start_aligned + idx * region.stride;
    void *end = (idx + 1 == region.n)
        ? (region.start_aligned + region.total_size)
        : (start + region.size);

    *pstart = start;
    *pend = end;
}

static uint64_t tcg_region_span_bytes(size_t idx)
{
    void *start, *end;

    tcg_region_commit_bounds(idx, &start, &end);
    return (uint64_t)((uintptr_t)end - (uintptr_t)start);
}

static uint64_t tcg_region_prefix_bytes(size_t count)
{
    uint64_t total = 0;
    size_t i;

    if (count > region.n) {
        count = region.n;
    }
    for (i = 0; i < count; i++) {
        total += tcg_region_span_bytes(i);
    }
    return total;
}

static size_t tcg_region_code_size__locked(unsigned int n_ctxs)
{
    unsigned int i;
    size_t total = region.agg_size_full;

    for (i = 0; i < n_ctxs; i++) {
        const TCGContext *s = qatomic_read(&tcg_ctxs[i]);
        size_t size;

        if (!s || !s->code_gen_buffer) {
            continue;
        }
        size = qatomic_read(&s->code_gen_ptr) - s->code_gen_buffer;
#ifdef SINAPIS_X64_COMPACT_TB
        if (!tcg_tb_arena_enabled()) {
            /* Include descriptors even though the code cursor no longer does. */
            size += s->code_gen_buffer_size - TCG_HIGHWATER -
                    (qatomic_read(&s->code_gen_highwater) - s->code_gen_buffer);
        }
#endif
        if (size <= s->code_gen_buffer_size) {
            total += size;
        }
    }
    return total;
}

/*
 * D03: Compute target committed prefix count after a flush, respecting:
 *   - minimum active retention (>= MAX(n_ctxs, 1), never touching region 0
 *     prologue or active vCPU regions),
 *   - policy (decommit / retain / bounded),
 *   - commit_failed or host memory pressure hysteresis (D02),
 *   - retain_limit_bytes (D02), shared with tb_arena when enabled.
 */
static size_t tcg_region_target_keep__locked(size_t min_keep,
                                             bool force_decommit,
                                             bool has_limit,
                                             uint64_t code_limit_bytes)
{
    size_t keep;

    if (min_keep < 1) {
        min_keep = 1;
    }
    if (min_keep > region.n) {
        min_keep = region.n;
    }

    if (region.commit_failed || force_decommit || region.pressure_active ||
        region.policy == TCG_FLUSH_POLICY_DECOMMIT) {
        return min_keep;
    }

    if (!has_limit) {
        return region.committed;
    }

    /*
     * Bounded (or retain with explicit retain_limit_bytes): keep the longest
     * prefix whose committed bytes do not exceed code_limit_bytes, always
     * honoring min_keep.
     */
    keep = min_keep;
    uint64_t acc = tcg_region_prefix_bytes(keep);
    while (keep < region.committed && keep < region.n) {
        uint64_t next_sz = tcg_region_span_bytes(keep);
        if (acc + next_sz > code_limit_bytes) {
            break;
        }
        acc += next_sz;
        keep++;
    }
    return keep;
}

/*
 * D03: Decommit idle tail regions [target_keep, region.committed) one region
 * at a time from the tail downward.
 *
 * Guarantees:
 *   - Guard pages are never passed to VirtualFree / madvise.
 *   - Region 0 (prologue) and [0, min_keep) are never touched.
 *   - Partial failure stops immediately so [0, region.committed) remains a
 *     contiguous committed prefix and committed_prefix_bytes stays exact.
 *   - actual_decommitted_bytes is incremented ONLY on verified OS success.
 *   - Repeated consecutive resets with target_keep >= region.committed are
 *     strictly idempotent (0 bytes decommitted, no underflow).
 */
static uint64_t tcg_region_decommit_tail__locked(size_t target_keep)
{
    uint64_t decommitted_now = 0;

    if (target_keep < 1) {
        target_keep = 1;
    }
    if (target_keep > region.n) {
        target_keep = region.n;
    }
    if (region.committed <= target_keep) {
        return 0;
    }

    while (region.committed > target_keep) {
        size_t idx = region.committed - 1;
        void *start, *end;
        size_t bytes;
        bool ok = false;

        tcg_region_commit_bounds(idx, &start, &end);
        bytes = (size_t)((uintptr_t)end - (uintptr_t)start);

#ifdef _WIN32
        if (VirtualFree(start, bytes, MEM_DECOMMIT)) {
            ok = true;
        } else {
            region.decommit_fail_count++;
            warn_report_once("TCG region %zu decommit failed (Windows error %lu)",
                             idx, GetLastError());
        }
#else
        if (QEMU_MADV_DONTNEED != QEMU_MADV_INVALID) {
            if (qemu_madvise(start, bytes, QEMU_MADV_DONTNEED) == 0) {
                ok = true;
            } else {
                region.decommit_fail_count++;
                warn_report_once("TCG region %zu madvise(DONTNEED) failed (errno %d)",
                                 idx, errno);
            }
        } else {
            /* Platform lacks MADV_DONTNEED; cannot verify reclaim. */
            break;
        }
#endif
        if (!ok) {
            /* Stop shrinking so [0, region.committed) stays contiguous. */
            break;
        }

        region.committed--;
        if (region.committed_prefix_bytes >= (uint64_t)bytes) {
            region.committed_prefix_bytes -= (uint64_t)bytes;
        } else {
            region.committed_prefix_bytes = tcg_region_prefix_bytes(region.committed);
        }
        decommitted_now += (uint64_t)bytes;
        region.actual_decommitted_bytes += (uint64_t)bytes;
    }

    return decommitted_now;
}

static void tcg_region_assign(TCGContext *s, size_t curr_region)
{
    void *start, *end;

    tcg_region_bounds(curr_region, &start, &end);

    s->code_gen_buffer = start;
    s->code_gen_ptr = start;
    s->code_gen_buffer_size = end - start;
    s->code_gen_highwater = end - TCG_HIGHWATER;
}

static bool tcg_region_alloc__locked(TCGContext *s)
{
    if (region.current == region.n) {
        region.region_exhausted = true;
        return true;
    }
    if (region.current >= region.committed) {
        void *start, *end;
        size_t bytes;

        tcg_region_commit_bounds(region.current, &start, &end);
        bytes = (size_t)((uintptr_t)end - (uintptr_t)start);
#ifdef _WIN32
        /*
         * x64 的代码和 TB 描述符从区域两端相向增长。仅首次触及未提交区域时提交两端，
         * 避免在每个 TB 的生成路径上插入检查，并保留相邻的未提交保护页。
         */
        if (!VirtualAlloc(start, bytes, MEM_COMMIT, TCG_WIN_PROTECT)) {
            /* 新区域提交失败时复用现有的缓存耗尽处理，并在随后的全清中归还尾区。 */
            region.commit_failed = true;
            region.commit_fail_count++;
            return true;
        }
#endif
        region.committed = region.current + 1;
        region.committed_prefix_bytes += (uint64_t)bytes;
    }
    tcg_region_assign(s, region.current);
    region.current++;
    return false;
}

/*
 * Request a new region once the one in use has filled up.
 * Returns true on error.
 */
bool tcg_region_alloc(TCGContext *s)
{
    bool err;
    /* read the region size now; alloc__locked will overwrite it on success */
    size_t size_full = s->code_gen_buffer_size;

    qemu_mutex_lock(&region.lock);
    err = tcg_region_alloc__locked(s);
    if (!err) {
        region.agg_size_full += size_full - TCG_HIGHWATER;
    }
    qemu_mutex_unlock(&region.lock);
    return err;
}

/*
 * Perform a context's first region allocation.
 * This function does _not_ increment region.agg_size_full.
 */
static void tcg_region_initial_alloc__locked(TCGContext *s)
{
    bool err = tcg_region_alloc__locked(s);
#ifdef _WIN32
    if (err) {
        error_setg_win32(&error_fatal, GetLastError(),
                         "commit initial TCG region %zu", region.current);
    }
#endif
    assert(!err);
    /* Keep min_active_retain_bytes aligned with active context floor. */
    uint64_t floor_bytes = tcg_region_prefix_bytes(MAX(region.current, (size_t)1));
    if (floor_bytes > region.min_active_retain_bytes) {
        region.min_active_retain_bytes = floor_bytes;
    }
}

void tcg_region_initial_alloc(TCGContext *s)
{
    qemu_mutex_lock(&region.lock);
    tcg_region_initial_alloc__locked(s);
    qemu_mutex_unlock(&region.lock);
}

TranslationBlock *tcg_tb_arena_alloc(TCGContext *s)
{
    TranslationBlock *tb;
    uint64_t gen;

    assert(tb_arena.enabled);

    gen = qatomic_read(&tb_arena.gen);
    if (unlikely(vta_tgen != gen)) {
        vta_cur = NULL;
        vta_end = NULL;
        vta_last_tb = NULL;
        vta_last_code = NULL;
        vta_overflow = false;
        vta_tgen = gen;
    }

    if (unlikely(vta_overflow)) {
        vta_overflow = false;
        if (tcg_region_alloc(s)) {
            return NULL;
        }
        if (vta_last_tb) {
            vta_last_code = s->code_gen_ptr;
        }
    } else if (unlikely(s->code_gen_ptr >= s->code_gen_highwater)) {
        if (tcg_region_alloc(s)) {
            return NULL;
        }
    }

    if (vta_last_tb && vta_last_code == s->code_gen_ptr) {
        tb = vta_last_tb;
        tb->tc.ptr = s->code_gen_ptr;
        tb->pc = 0;
        return tb;
    }

    if (likely(vta_cur && (size_t)(vta_end - vta_cur) >= tb_arena.stride)) {
        tb = (TranslationBlock *)vta_cur;
        vta_cur += tb_arena.stride;
    } else {
        size_t off;

        qemu_mutex_lock(&tb_arena.lock);
        gen = qatomic_read(&tb_arena.gen);
        if (unlikely(vta_tgen != gen)) {
            vta_cur = NULL;
            vta_end = NULL;
            vta_last_tb = NULL;
            vta_last_code = NULL;
            vta_overflow = false;
            vta_tgen = gen;
        }
        if (unlikely(tb_arena.next_offset + VTA_CHUNK > tb_arena.size)) {
            tb_arena.exhausted = true;
            qemu_mutex_unlock(&tb_arena.lock);
            return NULL;
        }
        off = tb_arena.next_offset;
        if (off + VTA_CHUNK > tb_arena.committed_bytes) {
            const size_t batch_bytes = 4 * VTA_CHUNK;
            size_t min_target = off + VTA_CHUNK;
            size_t batch_target = MIN(tb_arena.size,
                                      ROUND_UP(min_target, batch_bytes));
            size_t target = batch_target;
#ifdef _WIN32
            size_t grow = target - tb_arena.committed_bytes;
            if (!VirtualAlloc((char *)tb_arena.base + tb_arena.committed_bytes,
                              grow, MEM_COMMIT, PAGE_READWRITE)) {
                if (target > min_target) {
                    target = min_target;
                    grow = target - tb_arena.committed_bytes;
                    if (!VirtualAlloc((char *)tb_arena.base +
                                      tb_arena.committed_bytes,
                                      grow, MEM_COMMIT, PAGE_READWRITE)) {
                        tb_arena.commit_failed = true;
                        tb_arena.commit_fail_count++;
                        qemu_mutex_unlock(&tb_arena.lock);
                        return NULL;
                    }
                } else {
                    tb_arena.commit_failed = true;
                    tb_arena.commit_fail_count++;
                    qemu_mutex_unlock(&tb_arena.lock);
                    return NULL;
                }
            }
#endif
            tb_arena.committed_bytes = target;
            if (tb_arena.committed_bytes > tb_arena.peak_committed) {
                tb_arena.peak_committed = tb_arena.committed_bytes;
            }
        }
        tb_arena.next_offset = off + VTA_CHUNK;
        qemu_mutex_unlock(&tb_arena.lock);

        vta_cur = (char *)tb_arena.base + off + (off == 0 ? tb_arena.stride : 0);
        vta_end = (char *)tb_arena.base + off + VTA_CHUNK;
        assert((size_t)(vta_end - vta_cur) >= tb_arena.stride);
        tb = (TranslationBlock *)vta_cur;
        vta_cur += tb_arena.stride;
    }

    tb->tc.ptr = s->code_gen_ptr;
    tb->pc = 0;
    vta_last_tb = tb;
    vta_last_code = s->code_gen_ptr;
    return tb;
}

void tcg_tb_arena_note_overflow(void)
{
    vta_overflow = true;
}

void tcg_tb_arena_undo(TCGContext *s, TranslationBlock *tb, void *code)
{
    vta_last_tb = tb;
    vta_last_code = code;
    qatomic_set(&s->code_gen_ptr, code);
}

/* Call from a safe-work context */
void tcg_region_reset_all(void)
{
    unsigned int n_ctxs = qatomic_read(&tcg_cur_ctxs);
    unsigned int i;
    uint64_t start_ns = tcg_region_mono_ns();
    uint64_t end_ns;
    size_t tbs_before;
    uint32_t explicit_reason;
    TcgFlushReason reason;
    uint64_t code_before;
    uint64_t code_after;
    uint64_t committed_before;
    uint64_t committed_after;
    uint64_t decommitted_now;
    uint64_t min_retain_bytes;
    uint64_t cap_bytes;
    size_t min_keep;
    size_t target_keep;
    uint64_t flush_seq;
    bool pressure_active;
    bool log_flush;
    uint64_t avail_phys;
    uint64_t avail_commit;
    bool arena_commit_failed = false;
    bool arena_exhausted = false;
    size_t arena_committed_before = 0;
    size_t arena_committed_after = 0;
    uint64_t arena_decommitted_now = 0;
    bool has_retain_limit;
    uint64_t code_retain_limit;

    /* 销毁树节点仍需读取旧区域内的跳转锁，必须在归还页面前完成。 */
    tbs_before = tcg_region_tree_reset_all();
    explicit_reason = qatomic_xchg(&region_pending_reason,
                                   (uint32_t)TCG_FLUSH_REASON_UNKNOWN);

    qemu_mutex_lock(&region.lock);
#if defined(SINAPIS_SHADOW_PROBE) && !defined(CONFIG_PLUGIN)
    sinapis_fault_sites_reset();
#endif

    code_before = (uint64_t)tcg_region_code_size__locked(n_ctxs);
    committed_before = region.committed_prefix_bytes;
    cap_bytes = (uint64_t)tcg_code_capacity();

    if (tb_arena.enabled) {
        qemu_mutex_lock(&tb_arena.lock);
        arena_commit_failed = tb_arena.commit_failed;
        arena_exhausted = tb_arena.exhausted;
        qemu_mutex_unlock(&tb_arena.lock);
    }

    /*
     * D04: Classify full flush reason.
     * Note: Local TLB invalidations (tlb_flush_*) never enter
     * tcg_region_reset_all(), so they are strictly excluded from these counts.
     */
    if (region.commit_failed || arena_commit_failed) {
        reason = TCG_FLUSH_REASON_COMMIT_OOM;
    } else if (explicit_reason != (uint32_t)TCG_FLUSH_REASON_UNKNOWN &&
               explicit_reason <= (uint32_t)TCG_FLUSH_REASON_COMMIT_OOM) {
        reason = (TcgFlushReason)explicit_reason;
    } else if (region.region_exhausted || region.current >= region.n ||
               arena_exhausted) {
        reason = TCG_FLUSH_REASON_REGION_FULL;
    } else {
        reason = TCG_FLUSH_REASON_EXPLICIT;
    }

    switch (reason) {
    case TCG_FLUSH_REASON_REGION_FULL:
        region.flush_region_full++;
        break;
    case TCG_FLUSH_REASON_EXPLICIT:
        region.flush_explicit++;
        break;
    case TCG_FLUSH_REASON_REMAP:
        region.flush_remap++;
        break;
    case TCG_FLUSH_REASON_CODE_INVAL:
        region.flush_code_inval++;
        break;
    case TCG_FLUSH_REASON_COMMIT_OOM:
        region.flush_commit_oom++;
        break;
    case TCG_FLUSH_REASON_UNKNOWN:
    default:
        region.flush_unknown++;
        break;
    }

    /* D02: Update host memory pressure state (slow path only, cooldown-gated). */
    tcg_update_pressure_state__locked(start_ns);

    if (tb_arena.enabled) {
        size_t arena_target_keep;
        size_t arena_min_keep;

        qemu_mutex_lock(&tb_arena.lock);
        arena_committed_before = tb_arena.committed_bytes;
        arena_min_keep = MIN(tb_arena.committed_bytes,
                             (size_t)MAX(n_ctxs, 1u) * 2 * VTA_CHUNK);

        if (region.commit_failed || tb_arena.commit_failed ||
            region.pressure_active) {
            arena_target_keep = 0;
        } else if (region.policy == TCG_FLUSH_POLICY_DECOMMIT) {
            arena_target_keep = arena_min_keep;
        } else if (region.retain_limit_bytes == 0) {
            arena_target_keep = tb_arena.committed_bytes;
        } else {
            uint64_t arena_budget =
                QEMU_ALIGN_DOWN(region.retain_limit_bytes / 4,
                                (uint64_t)VTA_CHUNK);
            arena_target_keep = (size_t)MIN((uint64_t)tb_arena.committed_bytes,
                                            MAX((uint64_t)arena_min_keep,
                                                arena_budget));
        }

        if (tb_arena.committed_bytes > arena_target_keep) {
            void *decommit_ptr = (char *)tb_arena.base + arena_target_keep;
            size_t decommit_len = tb_arena.committed_bytes - arena_target_keep;
            bool ok = false;

#ifdef _WIN32
            if (VirtualFree(decommit_ptr, decommit_len, MEM_DECOMMIT)) {
                ok = true;
            } else {
                warn_report_once("TCG tb_arena decommit failed (Windows error %lu)",
                                 GetLastError());
            }
#else
            if (QEMU_MADV_DONTNEED != QEMU_MADV_INVALID) {
                if (qemu_madvise(decommit_ptr, decommit_len,
                                 QEMU_MADV_DONTNEED) == 0) {
                    ok = true;
                } else {
                    warn_report_once("TCG tb_arena madvise(DONTNEED) failed (errno %d)",
                                     errno);
                }
            }
#endif
            if (ok) {
                tb_arena.committed_bytes = arena_target_keep;
                tb_arena.decommit_count++;
                tb_arena.decommit_bytes += (uint64_t)decommit_len;
                arena_decommitted_now = (uint64_t)decommit_len;
            }
        }

        arena_committed_after = tb_arena.committed_bytes;
        tb_arena.next_offset = 0;
        tb_arena.commit_failed = false;
        tb_arena.exhausted = false;
        qatomic_set(&tb_arena.gen, tb_arena.gen + 1);
        qemu_mutex_unlock(&tb_arena.lock);
    }

    /* D03: Compute minimum active retention floor and decommit idle tail. */
    min_keep = MIN(region.n, (size_t)MAX(n_ctxs, 1u));
    region.min_active_retain_bytes = tcg_region_prefix_bytes(min_keep);
    has_retain_limit = (region.retain_limit_bytes > 0);
    if (has_retain_limit) {
        code_retain_limit = ((uint64_t)arena_committed_after >=
                             region.retain_limit_bytes)
            ? 0ULL
            : (region.retain_limit_bytes - (uint64_t)arena_committed_after);
    } else {
        code_retain_limit = 0ULL;
    }
    target_keep = tcg_region_target_keep__locked(min_keep, arena_commit_failed,
                                                 has_retain_limit,
                                                 code_retain_limit);
    decommitted_now = tcg_region_decommit_tail__locked(target_keep);

    /* Clear transient exhaustion/OOM flags after acting on them. */
    region.commit_failed = false;
    region.region_exhausted = false;
    region.current = 0;
    region.agg_size_full = 0;

    for (i = 0; i < n_ctxs; i++) {
        TCGContext *s = qatomic_read(&tcg_ctxs[i]);
        tcg_region_initial_alloc__locked(s);
    }

    /* Reconcile prefix accounting invariants after initial allocations. */
    region.committed_prefix_bytes = tcg_region_prefix_bytes(region.committed);
    committed_after = region.committed_prefix_bytes;
    code_after = (uint64_t)tcg_region_code_size__locked(n_ctxs);

    end_ns = tcg_region_mono_ns();
    region.flush_seq++;
    flush_seq = region.flush_seq;
    region.last_flush_reason = (uint32_t)reason;
    region.code_used_before_bytes = code_before;
    region.code_used_after_bytes = code_after;
    region.last_decommitted_bytes = decommitted_now;
    region.last_flush_duration_ns = (end_ns >= start_ns) ? (end_ns - start_ns) : 0ULL;
    region.last_flush_mono_ns = end_ns;
    region.last_tbs_before_flush = (uint64_t)tbs_before;

    pressure_active = region.pressure_active;
    log_flush = region.flush_log_enabled;
    min_retain_bytes = region.min_active_retain_bytes;
    avail_phys = region.last_mem_info.valid ? region.last_mem_info.avail_phys_bytes : 0ULL;
    avail_commit = region.last_mem_info.valid ? region.last_mem_info.avail_commit_bytes : 0ULL;

    /* Arm lock-free first re-translation latency marker and hotspot epoch. */
    qatomic_set(&region_last_reason_atomic, (uint32_t)reason);
    qatomic_set(&region_flush_epoch, (uint32_t)flush_seq);
    qatomic_set(&region_flush_end_mono_ns, end_ns);
    qatomic_set(&region_last_first_retrans_ns, 0ULL);
    qatomic_set(&region_retrans_pending, 1U);

    qemu_mutex_unlock(&region.lock);

    if (log_flush) {
        fprintf(stderr,
                "tcg_flush seq=%" PRIu64 " reason=%s policy=%s pressure=%d"
                " cap_bytes=%" PRIu64 " used_before_bytes=%" PRIu64
                " used_after_bytes=%" PRIu64 " tbs_before=%" PRIu64
                " committed_before_bytes=%" PRIu64 " committed_after_bytes=%" PRIu64
                " decommitted_bytes=%" PRIu64 " min_retain_bytes=%" PRIu64
                " duration_ns=%" PRIu64 " mono_ns=%" PRIu64
                " avail_phys_bytes=%" PRIu64 " avail_commit_bytes=%" PRIu64
                " tb_arena_committed_before_bytes=%zu"
                " tb_arena_committed_after_bytes=%zu"
                " tb_arena_decommitted_bytes=%" PRIu64 "\n",
                flush_seq, tcg_region_flush_reason_name((uint32_t)reason),
                tcg_region_flush_policy_name((uint32_t)region.policy),
                pressure_active ? 1 : 0, cap_bytes, code_before, code_after,
                (uint64_t)tbs_before, committed_before, committed_after,
                decommitted_now, min_retain_bytes,
                (end_ns >= start_ns) ? (end_ns - start_ns) : 0ULL, end_ns,
                avail_phys, avail_commit,
                arena_committed_before, arena_committed_after,
                arena_decommitted_now);
    }

    if (unlikely(hotspot_state.enabled)) {
        tcg_hotspot_maybe_dump(false);
    }
}

/*
 * D04: Read-only diagnostic snapshot exported for accel/tcg/tcg-accel-ops-mttcg.c.
 * Never acquires rt->lock or BQL; only takes region.lock briefly.
 */
bool tcg_region_get_diag_snapshot(TcgRegionDiagSnapshot *out, size_t out_size)
{
    if (!out || out_size != sizeof(*out)) {
        return false;
    }

    memset(out, 0, sizeof(*out));
    out->version = TCG_REGION_DIAG_VERSION;
    out->struct_size = (uint32_t)sizeof(*out);

    if (!region.start_aligned) {
        return false;
    }

    qemu_mutex_lock(&region.lock);
    out->policy = (uint32_t)region.policy;
    out->pressure_active = region.pressure_active ? 1U : 0U;
    out->last_flush_reason = region.last_flush_reason;
    out->flush_seq = region.flush_seq;
    out->flush_region_full = region.flush_region_full;
    out->flush_explicit = region.flush_explicit;
    out->flush_remap = region.flush_remap;
    out->flush_code_inval = region.flush_code_inval;
    out->flush_commit_oom = region.flush_commit_oom;
    out->flush_unknown = region.flush_unknown;
    out->code_capacity_bytes = (uint64_t)tcg_code_capacity();
    out->code_used_before_bytes = region.code_used_before_bytes;
    out->code_used_after_bytes = region.code_used_after_bytes;
    out->committed_prefix_bytes = region.committed_prefix_bytes;
    out->min_active_retain_bytes = region.min_active_retain_bytes;
    out->retain_limit_bytes = region.retain_limit_bytes;
    out->actual_decommitted_bytes_total = region.actual_decommitted_bytes;
    out->last_decommitted_bytes = region.last_decommitted_bytes;
    out->last_flush_duration_ns = region.last_flush_duration_ns;
    out->last_flush_mono_ns = region.last_flush_mono_ns;
    out->last_first_retrans_ns = qatomic_read(&region_last_first_retrans_ns);
    out->commit_fail_count = region.commit_fail_count;
    out->decommit_fail_count = region.decommit_fail_count;
    out->current_region_idx = (uint64_t)region.current;
    out->committed_regions = (uint64_t)region.committed;
    out->total_regions = (uint64_t)region.n;
    out->last_avail_phys_bytes = region.last_mem_info.valid
        ? region.last_mem_info.avail_phys_bytes : 0ULL;
    out->last_avail_commit_bytes = region.last_mem_info.valid
        ? region.last_mem_info.avail_commit_bytes : 0ULL;
    out->pressure_transitions = region.pressure_transitions;
    out->last_tbs_before_flush = region.last_tbs_before_flush;
    if (tb_arena.enabled) {
        qemu_mutex_lock(&tb_arena.lock);
        out->committed_prefix_bytes += tb_arena.committed_bytes;
        out->commit_fail_count += tb_arena.commit_fail_count;
        out->actual_decommitted_bytes_total += tb_arena.decommit_bytes;
        qemu_mutex_unlock(&tb_arena.lock);
    }
    qemu_mutex_unlock(&region.lock);

    return true;
}

static size_t tcg_n_regions(size_t tb_size, unsigned max_threads)
{
    size_t n_regions;

    /*
     * It is likely that some vCPUs will translate more code than others,
     * so we first try to set more regions than threads, with those regions
     * being of reasonable size. If that's not possible we make do by evenly
     * dividing the code_gen_buffer among the vCPUs.
     *
     * Use a single region if all we have is one vCPU thread.
     */
    if (max_threads == 1) {
        return 1;
    }

    /*
     * Try to have more regions than threads, with each region being >= 2 MB.
     * If we can't, then just allocate one region per vCPU thread.
     */
    n_regions = tb_size / (2 * MiB);
    if (n_regions <= max_threads) {
        return max_threads;
    }
    return MIN(n_regions, max_threads * 8);
}

/*
 * Minimum size of the code gen buffer.  This number is randomly chosen,
 * but not so small that we can't have a fair number of TB's live.
 *
 * Maximum size, MAX_CODE_GEN_BUFFER_SIZE, is defined in tcg-target.h.
 * Unless otherwise indicated, this is constrained by the range of
 * direct branches on the host cpu, as used by the TCG implementation
 * of goto_tb.
 */
#define MIN_CODE_GEN_BUFFER_SIZE     (1 * MiB)

#if TCG_TARGET_REG_BITS == 32
#define DEFAULT_CODE_GEN_BUFFER_SIZE_1 (32 * MiB)
#else /* TCG_TARGET_REG_BITS == 64 */
/*
 * We expect most system emulation to run one or two guests per host.
 * Users running large scale system emulation may want to tweak their
 * runtime setup via the tb-size control on the command line.
 */
#define DEFAULT_CODE_GEN_BUFFER_SIZE_1 (1 * GiB)
#endif

#define DEFAULT_CODE_GEN_BUFFER_SIZE \
  (DEFAULT_CODE_GEN_BUFFER_SIZE_1 < MAX_CODE_GEN_BUFFER_SIZE \
   ? DEFAULT_CODE_GEN_BUFFER_SIZE_1 : MAX_CODE_GEN_BUFFER_SIZE)

#if defined(_WIN32)
static int alloc_code_gen_buffer(size_t size, int splitwx, Error **errp)
{
    void *buf;

    if (splitwx > 0) {
        error_setg(errp, "jit split-wx not supported");
        return -1;
    }

    /* 保留连续地址以满足直接跳转的距离约束，未使用的区域不占提交额度。 */
    buf = VirtualAlloc(NULL, size, MEM_RESERVE, PAGE_NOACCESS);
    if (buf == NULL) {
        error_setg_win32(errp, GetLastError(),
                         "allocate %zu bytes for jit buffer", size);
        return -1;
    }

    region.start_aligned = buf;
    region.total_size = size;

    return TCG_WIN_PROTECT == PAGE_READWRITE ? PROT_READ | PROT_WRITE :
           PROT_READ | PROT_WRITE | PROT_EXEC;
}
#else
static int alloc_code_gen_buffer_anon(size_t size, int prot,
                                      int flags, Error **errp)
{
    void *buf;

    buf = mmap(NULL, size, prot, flags, -1, 0);
    if (buf == MAP_FAILED) {
        error_setg_errno(errp, errno,
                         "allocate %zu bytes for jit buffer", size);
        return -1;
    }

    region.start_aligned = buf;
    region.total_size = size;
    return prot;
}

#ifndef CONFIG_TCG_INTERPRETER
#ifdef CONFIG_POSIX
#include "qemu/memfd.h"

static int alloc_code_gen_buffer_splitwx_memfd(size_t size, Error **errp)
{
    void *buf_rw = NULL, *buf_rx = MAP_FAILED;
    int fd = -1;

    buf_rw = qemu_memfd_alloc("tcg-jit", size, 0, &fd, errp);
    if (buf_rw == NULL) {
        goto fail;
    }

    buf_rx = mmap(NULL, size, host_prot_read_exec(), MAP_SHARED, fd, 0);
    if (buf_rx == MAP_FAILED) {
        error_setg_errno(errp, errno,
                         "failed to map shared memory for execute");
        goto fail;
    }

    close(fd);
    region.start_aligned = buf_rw;
    region.total_size = size;
    tcg_splitwx_diff = buf_rx - buf_rw;

    return PROT_READ | PROT_WRITE;

 fail:
    /* buf_rx is always equal to MAP_FAILED here and does not require cleanup */
    if (buf_rw) {
        munmap(buf_rw, size);
    }
    if (fd >= 0) {
        close(fd);
    }
    return -1;
}
#endif /* CONFIG_POSIX */

#ifdef CONFIG_DARWIN
#include <mach/mach.h>

extern kern_return_t mach_vm_remap(vm_map_t target_task,
                                   mach_vm_address_t *target_address,
                                   mach_vm_size_t size,
                                   mach_vm_offset_t mask,
                                   int flags,
                                   vm_map_t src_task,
                                   mach_vm_address_t src_address,
                                   boolean_t copy,
                                   vm_prot_t *cur_protection,
                                   vm_prot_t *max_protection,
                                   vm_inherit_t inheritance);

static int alloc_code_gen_buffer_splitwx_vmremap(size_t size, Error **errp)
{
    kern_return_t ret;
    mach_vm_address_t buf_rw, buf_rx;
    vm_prot_t cur_prot, max_prot;

    /* Map the read-write portion via normal anon memory. */
    if (!alloc_code_gen_buffer_anon(size, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANONYMOUS, errp)) {
        return -1;
    }

    buf_rw = (mach_vm_address_t)region.start_aligned;
    buf_rx = 0;
    ret = mach_vm_remap(mach_task_self(),
                        &buf_rx,
                        size,
                        0,
                        VM_FLAGS_ANYWHERE,
                        mach_task_self(),
                        buf_rw,
                        false,
                        &cur_prot,
                        &max_prot,
                        VM_INHERIT_NONE);
    if (ret != KERN_SUCCESS) {
        /* TODO: Convert "ret" to a human readable error message. */
        error_setg(errp, "vm_remap for jit splitwx failed");
        munmap((void *)buf_rw, size);
        return -1;
    }

    if (mprotect((void *)buf_rx, size, host_prot_read_exec()) != 0) {
        error_setg_errno(errp, errno, "mprotect for jit splitwx");
        munmap((void *)buf_rx, size);
        munmap((void *)buf_rw, size);
        return -1;
    }

    tcg_splitwx_diff = buf_rx - buf_rw;
    return PROT_READ | PROT_WRITE;
}
#endif /* CONFIG_DARWIN */
#endif /* CONFIG_TCG_INTERPRETER */

static int alloc_code_gen_buffer_splitwx(size_t size, Error **errp)
{
#ifndef CONFIG_TCG_INTERPRETER
# ifdef CONFIG_DARWIN
    return alloc_code_gen_buffer_splitwx_vmremap(size, errp);
# endif
# ifdef CONFIG_POSIX
    return alloc_code_gen_buffer_splitwx_memfd(size, errp);
# endif
#endif
    error_setg(errp, "jit split-wx not supported");
    return -1;
}

static int alloc_code_gen_buffer(size_t size, int splitwx, Error **errp)
{
    ERRP_GUARD();
    int prot, flags;

    if (splitwx) {
        prot = alloc_code_gen_buffer_splitwx(size, errp);
        if (prot >= 0) {
            return prot;
        }
        /*
         * If splitwx force-on (1), fail;
         * if splitwx default-on (-1), fall through to splitwx off.
         */
        if (splitwx > 0) {
            return -1;
        }
        error_free_or_abort(errp);
    }

    /*
     * macOS 11.2 has a bug (Apple Feedback FB8994773) in which mprotect
     * rejects a permission change from RWX -> NONE when reserving the
     * guard pages later.  We can go the other way with the same number
     * of syscalls, so always begin with PROT_NONE.
     */
    prot = PROT_NONE;
    flags = MAP_PRIVATE | MAP_ANONYMOUS;
#ifdef CONFIG_DARWIN
    /* Applicable to both iOS and macOS (Apple Silicon). */
    if (!splitwx) {
        flags |= MAP_JIT;
    }
#endif

    return alloc_code_gen_buffer_anon(size, prot, flags, errp);
}
#endif /* WIN32 */

/*
 * Initializes region partitioning.
 *
 * Called at init time from the parent thread (i.e. the one calling
 * tcg_context_init), after the target's TCG globals have been set.
 *
 * Region partitioning works by splitting code_gen_buffer into separate regions,
 * and then assigning regions to TCG threads so that the threads can translate
 * code in parallel without synchronization.
 *
 * In system-mode the number of TCG threads is bounded by max_threads,
 *
 * In user-mode we use a single region.  Having multiple regions in user-mode
 * is not supported, because the number of vCPU threads (recall that each thread
 * spawned by the guest corresponds to a vCPU thread) is only bounded by the
 * OS, and usually this number is huge (tens of thousands is not uncommon).
 * Thus, given this large bound on the number of vCPU threads and the fact
 * that code_gen_buffer is allocated at compile-time, we cannot guarantee
 * that the availability of at least one region per vCPU thread.
 *
 * However, this user-mode limitation is unlikely to be a significant problem
 * in practice. Multi-threaded guests share most if not all of their translated
 * code, which makes parallel code generation less appealing than in system-mode
 */
void tcg_region_init(size_t tb_size, int splitwx, unsigned max_threads)
{
    const size_t page_size = qemu_real_host_page_size();
    size_t region_size;
    int have_prot, need_prot;

    /* Size the buffer.  */
    if (tb_size == 0) {
        size_t phys_mem = qemu_get_host_physmem();
        if (phys_mem == 0) {
            tb_size = DEFAULT_CODE_GEN_BUFFER_SIZE;
        } else {
            tb_size = QEMU_ALIGN_DOWN(phys_mem / 8, page_size);
            tb_size = MIN(DEFAULT_CODE_GEN_BUFFER_SIZE, tb_size);
        }
    }
    if (tb_size < MIN_CODE_GEN_BUFFER_SIZE) {
        tb_size = MIN_CODE_GEN_BUFFER_SIZE;
    }
    if (tb_size > MAX_CODE_GEN_BUFFER_SIZE) {
        tb_size = MAX_CODE_GEN_BUFFER_SIZE;
    }

    have_prot = alloc_code_gen_buffer(tb_size, splitwx, &error_fatal);
    assert(have_prot >= 0);
#ifdef SINAPIS_X64_COMPACT_TB
    QEMU_BUILD_BUG_ON(MAX_CODE_GEN_BUFFER_SIZE > UINT32_MAX);
    tcg_tb_base = (uintptr_t)region.start_aligned;
#endif

    /* Request large pages for the buffer and the splitwx.  */
    qemu_madvise(region.start_aligned, region.total_size, QEMU_MADV_HUGEPAGE);
    if (tcg_splitwx_diff) {
        qemu_madvise(region.start_aligned + tcg_splitwx_diff,
                     region.total_size, QEMU_MADV_HUGEPAGE);
    }

    /*
     * Make region_size a multiple of page_size, using aligned as the start.
     * As a result of this we might end up with a few extra pages at the end of
     * the buffer; we will assign those to the last region.
     */
    region.n = tcg_n_regions(tb_size, max_threads);
    region_size = tb_size / region.n;
    region_size = QEMU_ALIGN_DOWN(region_size, page_size);

    /* A region must have at least 2 pages; one code, one guard */
    assert(region_size >= 2 * page_size);
    region.stride = region_size;

    /* Reserve space for guard pages. */
    region.size = region_size - page_size;
    region.total_size -= page_size;

    /*
     * The first region will be smaller than the others, via the prologue,
     * which has yet to be allocated.  For now, the first region begins at
     * the page boundary.
     */
    region.after_prologue = region.start_aligned;

    /* init the region struct */
    qemu_mutex_init(&region.lock);
    {
        const char *policy_src = "default";
        uint64_t retain_mb;
        uint64_t low_mb;
        uint64_t high_mb;
        uint64_t cooldown_ms;
        const char *flush_log_env;
        const char *cpu_prof_env;

        region.policy = tcg_resolve_flush_policy(&policy_src);

        /*
         * D02: Retain limit and host memory pressure watermarks.
         * Under `bounded`, default retain limit is 512 MiB; under `retain`
         * or `decommit`, default retain limit is 0 (no extra cap unless
         * explicitly set via SINAPIS_TCG_RETAIN_LIMIT_MB).
         */
        retain_mb = tcg_parse_env_u64("SINAPIS_TCG_RETAIN_LIMIT_MB",
                                      region.policy == TCG_FLUSH_POLICY_BOUNDED
                                          ? TCG_DEFAULT_BOUNDED_RETAIN_MB : 0ULL,
                                      0ULL, 1048576ULL, NULL);
        region.retain_limit_bytes = retain_mb * MiB;

        low_mb = tcg_parse_env_u64("SINAPIS_TCG_MEM_LOW_MB",
                                   TCG_DEFAULT_MEM_LOW_MB,
                                   0ULL, 1048576ULL, NULL);
        high_mb = tcg_parse_env_u64("SINAPIS_TCG_MEM_HIGH_MB",
                                    TCG_DEFAULT_MEM_HIGH_MB,
                                    0ULL, 1048576ULL, NULL);
        if (low_mb > 0 && high_mb < low_mb + TCG_DEFAULT_MEM_HYST_MIN_MB) {
            high_mb = low_mb + TCG_DEFAULT_MEM_HYST_MIN_MB;
        }
        region.mem_low_bytes = low_mb * MiB;
        region.mem_high_bytes = high_mb * MiB;

        cooldown_ms = tcg_parse_env_u64("SINAPIS_TCG_MEM_COOLDOWN_MS",
                                        TCG_DEFAULT_MEM_COOLDOWN_MS,
                                        TCG_DEFAULT_MEM_COOLDOWN_MS,
                                        60000ULL, NULL);
        region.mem_cooldown_ns = cooldown_ms * 1000000ULL;

        flush_log_env = g_getenv("SINAPIS_TCG_FLUSH_LOG");
        cpu_prof_env = g_getenv("FASTQVM_CPU_PROFILE");
        if (flush_log_env && *flush_log_env) {
            region.flush_log_enabled = (g_strcmp0(flush_log_env, "1") == 0);
        } else {
            region.flush_log_enabled = (cpu_prof_env && g_strcmp0(cpu_prof_env, "1") == 0);
        }

        region.committed = 0;
        region.committed_prefix_bytes = 0;
        region.min_active_retain_bytes = 0;
        region.actual_decommitted_bytes = 0;
        region.last_decommitted_bytes = 0;
        region.commit_failed = false;
        region.region_exhausted = false;
        region.commit_fail_count = 0;
        region.decommit_fail_count = 0;
        region.pressure_active = false;
        region.last_mem_query_ns = 0;
        memset(&region.last_mem_info, 0, sizeof(region.last_mem_info));
        region.pressure_transitions = 0;

        {
            const char *arena_src = "default";
            tcg_tb_arena_init(&arena_src, max_threads);

            fprintf(stderr,
                    "tcg_region_cfg ver=%u policy=%s source=%s regions=%zu"
                    " region_bytes=%zu total_bytes=%zu retain_limit_mb=%" PRIu64
                    " mem_low_mb=%" PRIu64 " mem_high_mb=%" PRIu64
                    " mem_cooldown_ms=%" PRIu64 " flush_log=%d"
                    " tb_arena=%d tb_arena_source=%s tb_arena_bytes=%zu"
                    " tb_arena_stride=%zu\n",
                    TCG_REGION_DIAG_VERSION,
                    tcg_region_flush_policy_name((uint32_t)region.policy),
                    policy_src, region.n, region.size, region.total_size,
                    retain_mb, low_mb, high_mb, cooldown_ms,
                    region.flush_log_enabled ? 1 : 0,
                    tb_arena.enabled ? 1 : 0, arena_src,
                    tb_arena.size, tb_arena.stride);
        }
    }

    tcg_hotspot_init();

    /*
     * Set guard pages in the rw buffer, as that's the one into which
     * buffer overruns could occur.  Do not set guard pages in the rx
     * buffer -- let that one use hugepages throughout.
     * Work with the page protections set up with the initial mapping.
     */
    need_prot = PROT_READ | PROT_WRITE;
#ifndef CONFIG_TCG_INTERPRETER
    if (tcg_splitwx_diff == 0) {
        need_prot |= host_prot_read_exec();
    }
#endif
    for (size_t i = 0, n = region.n; i < n; i++) {
        void *start, *end;

        tcg_region_bounds(i, &start, &end);
        if (have_prot != need_prot) {
            int rc;

            if (need_prot == (PROT_READ | PROT_WRITE | PROT_EXEC)) {
                rc = qemu_mprotect_rwx(start, end - start);
            } else if (need_prot == (PROT_READ | PROT_WRITE)) {
                rc = qemu_mprotect_rw(start, end - start);
            } else {
#ifdef CONFIG_POSIX
                rc = mprotect(start, end - start, need_prot);
#else
                assert_not_reached();
#endif
            }
            if (rc) {
                error_setg_errno(&error_fatal, errno,
                                 "mprotect of jit buffer");
            }
        }
#ifndef _WIN32
        if (have_prot != 0) {
            /* Guard pages are nice for bug detection but are not essential. */
            (void)qemu_mprotect_none(end, page_size);
        }
#endif
    }

    tcg_region_trees_init();

    /*
     * Leave the initial context initialized to the first region.
     * This will be the context into which we generate the prologue.
     */
    tcg_region_initial_alloc__locked(&tcg_init_ctx);
}

void tcg_region_prologue_set(TCGContext *s)
{
    /* Deduct the prologue from the first region.  */
    assert(region.start_aligned == s->code_gen_buffer);
    region.after_prologue = QEMU_ALIGN_PTR_UP(s->code_ptr, CODE_GEN_ALIGN);

    /* Recompute boundaries of the first region. */
    tcg_region_assign(s, 0);

    /* Register the balance of the buffer with gdb. */
    tcg_register_jit(tcg_splitwx_to_rx(region.after_prologue),
                     region.start_aligned + region.total_size -
                     region.after_prologue);
}

/*
 * Returns the size (in bytes) of all translated code (i.e. from all regions)
 * currently in the cache.
 * See also: tcg_code_capacity()
 * Do not confuse with tcg_current_code_size(); that one applies to a single
 * TCG context.
 */
size_t tcg_code_size(void)
{
    unsigned int n_ctxs = qatomic_read(&tcg_cur_ctxs);
    unsigned int i;
    size_t total;

    qemu_mutex_lock(&region.lock);
    total = region.agg_size_full;
    for (i = 0; i < n_ctxs; i++) {
        const TCGContext *s = qatomic_read(&tcg_ctxs[i]);
        size_t size;

        size = qatomic_read(&s->code_gen_ptr) - s->code_gen_buffer;
#ifdef SINAPIS_X64_COMPACT_TB
        if (!tcg_tb_arena_enabled()) {
            /* Include descriptors even though the code cursor no longer does. */
            size += s->code_gen_buffer_size - TCG_HIGHWATER -
                    (qatomic_read(&s->code_gen_highwater) - s->code_gen_buffer);
        }
#endif
        assert(size <= s->code_gen_buffer_size);
        total += size;
    }
    qemu_mutex_unlock(&region.lock);
    return total;
}

/*
 * Returns the code capacity (in bytes) of the entire cache, i.e. including all
 * regions.
 * See also: tcg_code_size()
 */
size_t tcg_code_capacity(void)
{
    size_t guard_size, capacity;

    /* no need for synchronization; these variables are set at init time */
    guard_size = region.stride - region.size;
    capacity = region.total_size;
    capacity -= (region.n - 1) * guard_size;
    capacity -= region.n * TCG_HIGHWATER;

    return capacity;
}
