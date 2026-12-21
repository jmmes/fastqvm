/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Included by cputlb.c after MMULookupLocals. APs only, VM lifetime RAM.
 * SoftMMU authorizes each alias. The optional JIT path borrows each
 * translation until its owning TLB entry changes or the view is revoked.
 * Translated code never embeds a host address.
 */
#include "qemu/cutils.h"
#include "qemu/sinapis-shadow.h"
#include "system/runstate.h"
#ifdef CONFIG_WIN32
#include "qemu/sinapis-shared-memory.h"
#endif

enum { SINAPIS_SHADOW_WARM = 16, SINAPIS_SHADOW_SAMPLE_COUNT = 512 };

typedef struct SinapisProbe {
    SinapisShadow window;
    uint64_t offsets[SINAPIS_SHADOW_SLOTS];
    bool writable[SINAPIS_SHADOW_SLOTS];
    uint64_t base, challenger, samples, selections;
    unsigned votes;
    unsigned locality, recent, inside;
    unsigned activations, deactivations;
    unsigned fault_mmu, fault_run;
    bool active, pending, indexed;
    uint64_t candidates, mapped, replaced, reprotected, reads, failed;
    uint64_t direct, bypass, sparse, stores, deferred;
    /* Addresses only. No pointer or permission survives a refill. */
    uint64_t warm_pages[2 * SINAPIS_SHADOW_WARM], warm_count, seeded;
    uintptr_t bias, next_bias;
    uint64_t seen[8];
    unsigned consecutive, misses, covered;
    bool anchored, scattered;
    bool ready;
} SinapisProbe;

typedef struct SinapisShadowConfig {
    MemoryRegion *ram;
    intptr_t file;
    uint64_t base, file_start;
    unsigned ap_count;
    bool observe, verify, fast, automatic, rw, adaptive, group64;
    bool auto_layout, indexed, fault, fault64;
    SinapisProbe *probes;
} SinapisShadowConfig;

static SinapisShadowConfig sinapis_shadow;

QEMU_BUILD_BUG_ON(SINAPIS_SHADOW_SLOTS != 512 || SINAPIS_SHADOW_PAGE != 16384);
QEMU_BUILD_BUG_ON(SINAPIS_SHADOW_GROUP != 4);
QEMU_BUILD_BUG_ON(SINAPIS_SHADOW_SIZE != (1 << 23));

#ifndef CONFIG_PLUGIN
#include "sinapis-fault.c.inc"
#endif

static void sinapis_drop_aliases(CPUState *cpu)
{
    for (int i = 0; i < NB_MMU_MODES; i++) {
        sinapis_shadow_invalidate(cpu_tlb_fast(cpu, i));
    }
}

/* Change the TB key only after leaving translated code. A queued request
 * holds no pointer to a window that may be released on VM stop. */
static void sinapis_shadow_switch(CPUState *cpu, run_on_cpu_data unused)
{
    SinapisShadowConfig *cfg = &sinapis_shadow;
    unsigned ap = cpu->cpu_index;
    if (!cfg->probes || ap >= cfg->ap_count) {
        return;
    }
    SinapisProbe *p = &cfg->probes[ap];
    if (!p->pending) {
        return;
    }
    p->pending = false;
    p->recent = p->inside = p->locality = 0;
    if (p->active) {
        qatomic_and(&cpu->tcg_cflags, ~CF_SINAPIS_WINDOW);
        p->active = false;
        p->deactivations++;
    } else if (!p->failed) {
        qatomic_or(&cpu->tcg_cflags, CF_SINAPIS_WINDOW);
        p->active = true;
        p->activations++;
    }
}

static void sinapis_shadow_request_switch(CPUState *cpu, SinapisProbe *p)
{
    if (!p->pending) {
        p->pending = true;
        async_run_on_cpu(cpu, sinapis_shadow_switch, RUN_ON_CPU_NULL);
    }
}

static void sinapis_shadow_fail(CPUState *cpu, SinapisProbe *p)
{
    p->failed++;
    if (sinapis_shadow.fast) {
        sinapis_drop_aliases(cpu);
        if (p->active) {
            sinapis_shadow_request_switch(cpu, p);
        }
    }
}

/* VM change callbacks run before resume and after pausing all vCPUs. */
static void sinapis_shadow_vm_changed(void *opaque, bool running, RunState state)
{
    SinapisShadowConfig *cfg = opaque;
    CPUState *cpu;

    if (running == (cfg->probes != NULL)) {
        return;
    }
    if (running) {
#ifdef CONFIG_WIN32
        if (!cfg->observe && !cfg->indexed) {
            HANDLE proc = GetCurrentProcess(), section;
            HANDLE src = (HANDLE)sinapis_memory_section(cfg->ram);
            DWORD access = SECTION_MAP_READ | (cfg->rw ? SECTION_MAP_WRITE : 0);
            if (!src || !DuplicateHandle(proc, src, proc, &section,
                                         access, FALSE, 0)) {
                warn_report("shadow: cannot duplicate RAM section");
                return;
            }
            cfg->file = (intptr_t)section;
        }
#endif
        if (cfg->adaptive || cfg->auto_layout || cfg->fault) {
            unsigned size;
            if (cfg->fault64) {
                size = sinapis_shadow_probe_views(cfg->file, cfg->file_start,
                                                  cfg->rw, true) ?
                       SINAPIS_SHADOW_GUARD : 0;
            } else {
                size = sinapis_shadow_view_size(
                    cfg->file, cfg->file_start,
                    qemu_ram_get_used_length(cfg->ram->ram_block),
                    cfg->base, cfg->rw);
            }
            if (cfg->auto_layout && size != SINAPIS_SHADOW_PAGE) {
                warn_report("shadow: auto requires 16 KiB views (got %u KiB), "
                            "using SoftMMU. Set SINAPIS_SHADOW_MODE=indexed "
                            "to opt in to indexed RAM", size / 1024);
                size = 0;
            }
            if (!size) {
#ifdef CONFIG_WIN32
                CloseHandle((HANDLE)cfg->file);
#endif
                if (!cfg->auto_layout) {
                    warn_report("shadow: no compatible views, using SoftMMU");
                }
                return;
            } else {
                cfg->group64 = size == SINAPIS_SHADOW_GUARD;
                info_report("shadow: view_kib=%u", size / 1024);
            }
        }
#ifndef CONFIG_PLUGIN
        if (cfg->fault && !sinapis_fault_install()) {
#ifdef CONFIG_WIN32
            CloseHandle((HANDLE)cfg->file);
#endif
            warn_report("shadow: no exclusive fault handler, using SoftMMU");
            return;
        }
#endif
        memory_region_ref(cfg->ram);
        cfg->probes = g_new0(SinapisProbe, cfg->ap_count);
        for (unsigned i = 0; i < cfg->ap_count; i++) {
            cfg->probes[i].base = cfg->base;
            cfg->probes[i].indexed = cfg->indexed;
        }
        return;
    }

    CPU_FOREACH(cpu) {
        unsigned ap = cpu->cpu_index;
        if (ap >= cfg->ap_count) {
            continue;
        }
        SinapisProbe *p = &cfg->probes[ap];
        uint64_t checks = 0, hits = 0;
        uint64_t st_checks = 0, st_hits = 0;
        if (cfg->fast) {
            if (p->active) {
                qatomic_and(&cpu->tcg_cflags, ~CF_SINAPIS_WINDOW);
            }
            sinapis_drop_aliases(cpu);
            for (int i = 0; i < NB_MMU_MODES; i++) {
                CPUTLBDescFast *f = cpu_tlb_fast(cpu, i);
                checks += f->shadow_checks;
                hits += f->shadow_hits;
                st_checks += f->shadow_st_checks;
                st_hits += f->shadow_st_hits;
                f->shadow_checks = f->shadow_hits = 0;
                f->shadow_st_checks = f->shadow_st_hits = 0;
            }
        }
        info_report("shadow: ap=%u checks=%" PRIu64 " hits=%" PRIu64
                    " candidates=%" PRIu64 " mapped=%" PRIu64
                    " replaced=%" PRIu64 " reads=%" PRIu64 " faults=%" PRIu64
                    " failed=%" PRIu64 " samples=%" PRIu64
                    " selections=%" PRIu64 " base=%" PRIu64
                    " st_checks=%" PRIu64 " st_hits=%" PRIu64
                    " direct=%" PRIu64 " bypass=%" PRIu64 " sparse=%" PRIu64
                    " stores=%" PRIu64 " active=%u enables=%u disables=%u"
                    " deferred=%" PRIu64 " seeded=%" PRIu64
                    " reprotected=%" PRIu64 " indexed=%u",
                    ap, checks, hits, p->candidates, p->mapped, p->replaced,
                    p->reads, p->window.faults, p->failed, p->samples,
                    p->selections, p->base, st_checks, st_hits,
                    p->direct, p->bypass, p->sparse, p->stores, p->active,
                    p->activations, p->deactivations, p->deferred, p->seeded,
                    p->reprotected, p->indexed);
#ifndef CONFIG_PLUGIN
        if (cfg->fault) {
            qatomic_store_release(&sinapis_owners[ap].thread, 0);
        }
#endif
        if (p->ready) {
            if (cfg->verify) {
                sinapis_shadow_destroy(&p->window);
            } else {
                sinapis_shadow_release(&p->window);
            }
        }
    }
#ifndef CONFIG_PLUGIN
    if (cfg->fault) {
        sinapis_fault_remove();
    }
#endif
    g_clear_pointer(&cfg->probes, g_free);
#ifdef CONFIG_WIN32
    if (!cfg->observe && !cfg->indexed) {
        CloseHandle((HANDLE)cfg->file);
    }
#endif
    memory_region_unref(cfg->ram);
}

void sinapis_tcg_shadow_register(MemoryRegion *ram, unsigned ap_count)
{
    SinapisShadowConfig *cfg = &sinapis_shadow;
    const char *mode = g_getenv("SINAPIS_TCG_SHADOW");
    const char *addr = g_getenv("SINAPIS_TCG_SHADOW_BASE");
    RAMBlock *rb = ram->ram_block;

    if (!mode) {
        return;
    }
    cfg->rw = !strcmp(mode, "fastrw") || !strcmp(mode, "fastrwverify");
    cfg->fast = cfg->rw || !strcmp(mode, "fastread") || !strcmp(mode, "fastverify");
    const char *layout = g_getenv("SINAPIS_TCG_SHADOW_LAYOUT");
    cfg->adaptive = cfg->fast && !g_strcmp0(layout, "adaptive");
    /* The existing JIT uses a per-slot addend for auto and indexed only. */
    cfg->indexed = cfg->fast &&
        !g_strcmp0(g_getenv("SINAPIS_SHADOW_MODE"), "indexed");
    if (cfg->fast && !g_strcmp0(layout, "indexed") && !cfg->indexed) {
        warn_report("shadow: indexed requires SINAPIS_SHADOW_MODE=indexed, "
                    "using SoftMMU");
        return;
    }
    if (cfg->indexed && !sinapis_shadow_auto_layout(layout) &&
        g_strcmp0(layout, "indexed")) {
        warn_report("shadow: indexed requires auto or indexed JIT layout, "
                    "using SoftMMU");
        return;
    }
    cfg->group64 = cfg->fast && !g_strcmp0(layout, "group64");
    cfg->auto_layout = cfg->fast && !cfg->indexed &&
                       sinapis_shadow_auto_layout(layout);
    if (cfg->fast && sinapis_shadow_fault_layout(layout)) {
#ifdef CONFIG_PLUGIN
        return;
#else
        if (ap_count > SINAPIS_FAULT_APS) {
            warn_report("shadow: fault layout requires at most 8 APs");
            return;
        }
        cfg->fault = true;
        cfg->fault64 = !g_strcmp0(layout, "fault64");
#endif
    }
    cfg->observe = !strcmp(mode, "observe");
    cfg->verify = !strcmp(mode, "verify");
    if (!cfg->fast && !cfg->observe && !cfg->verify && strcmp(mode, "read")) {
        return;
    }
    if (!ap_count || (cfg->verify && ap_count != 1) ||
        (ap_count > 1 && tlb_flush_mode() == 1)) {
        warn_report("shadow: require synchronized TLBs and single AP for verify");
        return;
    }
    cfg->automatic = addr && !strcmp(addr, "auto");
    unsigned alignment = SINAPIS_SHADOW_PAGE *
                         (cfg->group64 ? SINAPIS_SHADOW_GROUP : 1);
    if (cfg->fault) {
        alignment = SINAPIS_SHADOW_SIZE;
    }
    if (!addr || (cfg->automatic ? cfg->verify :
                  qemu_strtou64(addr, NULL, 0, &cfg->base)) ||
        cfg->base % alignment || cfg->base >= (1ULL << 48) ||
        TARGET_PAGE_BITS != 14 || !rb || !memory_region_is_ram(ram) ||
        memory_region_is_ram_device(ram) || memory_region_has_guest_memfd(ram) ||
        qemu_ram_get_used_length(rb) != qemu_ram_get_max_length(rb)) {
        warn_report("shadow: require a %u KiB aligned base (or auto outside "
                    "verify) and fixed AP RAM", alignment >> 10);
        return;
    }
    if (!cfg->observe) {
#ifdef CONFIG_WIN32
        if (!sinapis_memory_section(ram)) {
            warn_report("shadow: require a Sinapis RAM section");
            return;
        }
        if (ram->align != SINAPIS_SHADOW_GUARD) {
            /* The Windows backend sets mr.align to the actual large page
             * size only after mapping RAM and testing renderer coherence.
             * Indexed grants borrow that view. Never split a large section
             * into 16 or 64 KiB replacement views. */
            size_t large = GetLargePageMinimum();
            if (!cfg->indexed ||
                large <= SINAPIS_SHADOW_GUARD ||
                ram->align != large || qemu_ram_get_used_length(rb) % large ||
                (uintptr_t)qemu_ram_get_host_addr(rb) % large) {
                warn_report("shadow: large RAM requires explicit "
                            "SINAPIS_SHADOW_MODE=indexed and aligned pages, "
                            "using SoftMMU");
                return;
            }
            info_report("shadow: indexed_large_kib=%zu", large / 1024);
        }
#else
        int fd = qemu_ram_get_fd(rb);
        int seals = fd < 0 ? -1 : fcntl(fd, F_GET_SEALS);
        if (!qemu_ram_is_shared(rb) || seals < 0 || !(seals & F_SEAL_SHRINK)) {
            warn_report("shadow: require shared memfd sealed against shrinking");
            return;
        }
        cfg->file = fd;
        cfg->file_start = qemu_ram_get_fd_offset(rb);
#endif
    }
    cfg->ap_count = ap_count;
    cfg->ram = ram;
    qemu_add_vm_change_state_handler(sinapis_shadow_vm_changed, cfg);
}

/* Sample eligible SoftMMU refills, not JIT hits. Cancel competing votes
 * in pairs; require stronger evidence to move an established window. */
static void sinapis_shadow_sample(CPUState *cpu, SinapisProbe *p, uint64_t addr)
{
    uint64_t region = addr & ~(uint64_t)(SINAPIS_SHADOW_SIZE - 1);
    p->samples++;
    if ((p->selections && p->base == region) ||
        (p->votes && p->challenger != region)) {
        if (p->votes) {
            p->votes--;
        }
        return;
    }
    p->challenger = region;
    unsigned threshold = p->selections ? 128 : 16;
    /* JIT hits do not vote. A cold scan of an alias should not evict
     * a densely populated indexed window after just one quarter of it. */
    if (p->indexed) {
        threshold = MAX(threshold, p->covered / 2);
    }
    if (++p->votes < threshold) {
        return;
    }
    /* Physical views can survive a move. No virtual permission can. */
    if (p->selections && sinapis_shadow.fast) {
        sinapis_drop_aliases(cpu);
    }
    p->base = region;
    p->fault_mmu = 0;
    p->locality = 0;
    if (p->indexed) {
        memset(p->seen, 0, sizeof(p->seen));
        p->covered = 0;
    }
    p->anchored = p->scattered = false;
    p->misses = p->consecutive = 0;
    p->selections++;
    p->votes = 0;
}

static void sinapis_shadow_note_slot(SinapisProbe *p, unsigned slot)
{
    uint64_t bit = UINT64_C(1) << (slot & 63);
    uint64_t *word = &p->seen[slot / 64];
    if (!(*word & bit)) {
        *word |= bit;
        p->covered++;
    }
}

/* Only the TLB grants access. The seen set survives TLBI so a
 * remap can be distinguished from a short run at the end of a window. */
static bool sinapis_shadow_linear(CPUState *cpu, SinapisProbe *p, unsigned slot,
                                  uintptr_t bias)
{
    uint64_t bit = UINT64_C(1) << (slot & 63);
    uint64_t *word = &p->seen[slot / 64];
    if (p->anchored && p->bias != bias) {
        if (!p->consecutive || p->next_bias != bias) {
            p->consecutive = 0;
            p->next_bias = bias;
            if (++p->misses >= 16) {
                sinapis_drop_aliases(cpu);
                p->scattered = true;
                p->sparse++;
                return false;
            }
        }
        if (++p->consecutive < 4 ||
            (!(*word & bit) && p->consecutive <= p->covered)) {
            return false;
        }
        sinapis_drop_aliases(cpu);
        p->anchored = false;
    }
    if (!p->anchored) {
        memset(p->seen, 0, sizeof(p->seen));
        p->covered = 0;
        p->bias = bias;
        p->anchored = true;
    }
    p->consecutive = 0;
    if (p->misses) {
        p->misses--;
    }
    sinapis_shadow_note_slot(p, slot);
    return true;
}

/* Never walk a neighbour or update its access flag. Only coalesce four
 * existing plain translations for the same section, with the exact same
 * host bias and permissions. The owner alone changes read translations. */
static bool sinapis_shadow_group_ready(CPUState *cpu, MMULookupLocals *l,
                                      uintptr_t first, uintptr_t bias,
                                      bool writable)
{
    CPUTLBEntryFull *ref = l->page[0].full;
    CPUTLBDesc *d = &cpu->neg.tlb.d[l->mmu_idx];
    for (unsigned i = 0; i < SINAPIS_SHADOW_GROUP; i++) {
        uintptr_t va = first + i * SINAPIS_SHADOW_PAGE;
        CPUTLBEntry *te = tlb_entry(cpu, l->mmu_idx, va);
        CPUTLBEntryFull *full = &d->fulltlb[tlb_index(cpu, l->mmu_idx, va)];
        if (te->addr_read != va || te->addend != bias ||
            full->section != ref->section || full->tlb_fill_flags ||
            full->lg_page_size < 14 || full->prot != ref->prot ||
            memcmp(&full->attrs, &ref->attrs, sizeof(ref->attrs)) ||
            full->extra.arm.pte_attrs != ref->extra.arm.pte_attrs ||
            full->extra.arm.shareability != ref->extra.arm.shareability ||
            full->extra.arm.guarded != ref->extra.arm.guarded ||
            (sinapis_shadow.rw && (tlb_addr_write(te) == va) != writable)) {
            return false;
        }
    }
    return true;
}

/* A hardware view pays for page faults, map calls and a second TB
 * variant. Short clusters of refills during boot are poor candidates. */
static unsigned sinapis_shadow_warm_threshold(void)
{
    return sinapis_shadow.fault ? 128 : SINAPIS_SHADOW_WARM;
}

/* Keep the decision out of the generated memory access. Only eligible
 * SoftMMU refills vote. Give each active variant a full window of samples
 * before retiring it, so a short cold scan cannot cause repeated switches. */
static void sinapis_shadow_locality(CPUState *cpu, SinapisProbe *p, bool inside)
{
    if (p->pending) {
        return;
    }
    if (p->active) {
        p->inside += inside;
        if (++p->recent == SINAPIS_SHADOW_SAMPLE_COUNT) {
            if (p->inside < SINAPIS_SHADOW_SAMPLE_COUNT / 8) {
                sinapis_shadow_request_switch(cpu, p);
            }
            p->recent = p->inside = 0;
        }
    } else if (inside) {
        p->locality = MIN(p->locality + 1, sinapis_shadow_warm_threshold());
    } else {
        p->locality -= MIN(p->locality, 3u);
    }
}

static void sinapis_shadow_grant(CPUState *cpu, int mmu_idx, uintptr_t tag,
                                 uintptr_t addend, bool writable, bool grouped)
{
    CPUTLBDescFast *f = cpu_tlb_fast(cpu, mmu_idx);
    SinapisProbe *p = &sinapis_shadow.probes[cpu->cpu_index];
    unsigned count = grouped ? SINAPIS_SHADOW_GROUP : 1;
    /* Read tags, write bits and per-page addends share the VA index. */
    unsigned index = (tag >> 14) & (SINAPIS_SHADOW_SLOTS - 1);
    uint64_t bits = ((UINT64_C(1) << count) - 1) << (index & 63);
    f->shadow_base = p->base;
    f->shadow_addend = addend;
    qatomic_set(&f->shadow_group64, grouped);
    /* A four-page grant starts at an aligned index and fits one line. */
    if (sinapis_shadow.indexed || sinapis_shadow.auto_layout) {
        /* Auto uses the same JIT addressing form for both kinds of RAM.
         * A 16 KiB section view contributes its window bias to each slot. */
        assert(count == 1);
        f->shadow_page_addend[index] = addend;
    }
    /* Only the owner adds lines. Remote dirty resets sample this word
     * under the same lock used below to publish write tags. */
    qatomic_set(&f->shadow_lines,
                f->shadow_lines | (UINT64_C(1) << (index >> 3)));
    for (unsigned i = 0; i < count; i++) {
        f->shadow_read_tag[index + i] = tag + i * SINAPIS_SHADOW_PAGE;
    }
    if (writable) {
        /* A remote dirty reset can revoke addr_write while the host maps
         * a view. Recheck under the resetter's lock. */
        qemu_spin_lock(&cpu->neg.tlb.c.lock);
        for (unsigned i = 0; i < count; i++) {
            uintptr_t va = tag + i * SINAPIS_SHADOW_PAGE;
            if (tlb_addr_write(tlb_entry(cpu, mmu_idx, va)) != va) {
                writable = false;
                break;
            }
        }
        if (writable) {
            qatomic_or(&f->shadow_write[index / 64], bits);
            for (unsigned i = 0; i < count; i++) {
                qatomic_set(&f->shadow_write_tag[index + i],
                            tag + i * SINAPIS_SHADOW_PAGE);
            }
        }
        qemu_spin_unlock(&cpu->neg.tlb.c.lock);
    }
    if (!p->active && p->locality == sinapis_shadow_warm_threshold()) {
        sinapis_shadow_request_switch(cpu, p);
    }
}

/* Only untagged Normal memory may seed a window or a grant. */
static inline bool sinapis_shadow_ram_page(const CPUTLBEntryFull *full,
                                           const SinapisShadowConfig *cfg)
{
    return full->lg_page_size >= 14 && !full->tlb_fill_flags &&
           (full->extra.arm.pte_attrs & 0xf0) &&
           full->extra.arm.pte_attrs != 0xf0 &&
           full->section->mr == cfg->ram && !full->section->readonly;
}

static inline bool sinapis_shadow_valid_offset(uint64_t offset, uint64_t length,
                                               uint64_t start)
{
    return length >= SINAPIS_SHADOW_PAGE &&
           offset <= length - SINAPIS_SHADOW_PAGE &&
           !(offset % SINAPIS_SHADOW_PAGE) && offset <= UINT64_MAX - start;
}

/* A hot page touched during selection may never miss the SoftMMU again.
 * Recheck recent VAs in this MMU's current direct table on activation.
 * Never walk the guest tables or use a saved addend. */
static void sinapis_shadow_seed_index(CPUState *cpu, SinapisProbe *p,
                                      int mmu_idx, uint64_t current)
{
    SinapisShadowConfig *cfg = &sinapis_shadow;
    CPUTLBDescFast *f = cpu_tlb_fast(cpu, mmu_idx);
    CPUTLBDesc *d = &cpu->neg.tlb.d[mmu_idx];
    RAMBlock *rb = cfg->ram->ram_block;
    uintptr_t host = (uintptr_t)qemu_ram_get_host_addr(rb);
    uint64_t length = qemu_ram_get_used_length(rb);
    unsigned n = MIN(p->warm_count, ARRAY_SIZE(p->warm_pages));

    p->warm_count = 0;
    for (unsigned i = 0; i < n; i++) {
        uint64_t tag = p->warm_pages[i];
        uint64_t delta = tag - p->base;
        if (delta >= SINAPIS_SHADOW_SIZE || tag == current) {
            continue;
        }
        unsigned slot = delta / SINAPIS_SHADOW_PAGE;
        /* Automatic windows are aligned to the full 512-page span. */
        if (f->shadow_read_tag[slot] == tag) {
            continue;
        }
        uintptr_t index = tlb_index(cpu, mmu_idx, tag);
        CPUTLBEntry *entry = &f->table[index];
        if (entry->addr_read != tag ||
            !sinapis_shadow_ram_page(&d->fulltlb[index], cfg) ||
            !sinapis_shadow_valid_offset(tag + entry->addend - host,
                                         length, cfg->file_start)) {
            continue;
        }
        bool writable = cfg->rw && tlb_addr_write(entry) == tag;
        sinapis_shadow_grant(cpu, mmu_idx, tag, entry->addend, writable, false);
        sinapis_shadow_note_slot(p, slot);
        p->seeded++;
    }
}

static void sinapis_shadow_lookup(CPUState *cpu, MMULookupLocals *l,
                                 MMUAccessType type)
{
    SinapisShadowConfig *cfg = &sinapis_shadow;
    unsigned ap = cpu->cpu_index;
    MMULookupPageData *page = &l->page[0];
    unsigned within = page->addr % SINAPIS_SHADOW_PAGE;
    unsigned width = page->size;

    if (!cfg->probes || ap >= cfg->ap_count || current_cpu != cpu ||
        !qemu_cpu_is_self(cpu) ||
        (cfg->automatic ? page->addr >= (1ULL << 48) :
         page->addr - cfg->base > SINAPIS_SHADOW_SIZE - width) ||
        (within & (width - 1)) || (l->memop & MO_BSWAP) ||
        !sinapis_shadow_ram_page(page->full, cfg) ||
        cpu->singlestep_enabled || !QTAILQ_EMPTY(&cpu->watchpoints) ||
        /* Code protection uses TLB_NOTDIRTY and tlb_reset_dirty. */
        (memory_region_get_dirty_log_mask(cfg->ram) & DIRTY_CLIENTS_NOCODE)) {
        return;
    }
    SinapisProbe *p = &cfg->probes[ap];
    if (p->failed) {
        return;
    }
#ifndef CONFIG_PLUGIN
    if (cfg->fault && p->fault_run >= SINAPIS_FAULT_RETRIES) {
        sinapis_shadow_fail(cpu, p);
        return;
    }
#endif
    RAMBlock *rb = cfg->ram->ram_block;
    uint64_t length = qemu_ram_get_used_length(rb);
    uint64_t offset = (uintptr_t)page->haddr -
                      (uintptr_t)qemu_ram_get_host_addr(rb) - within;
    if (!sinapis_shadow_valid_offset(offset, length, cfg->file_start)) {
        return;
    }
    if (cfg->automatic) {
        if (p->indexed && !p->active && !p->pending) {
            unsigned i = p->warm_count++ % ARRAY_SIZE(p->warm_pages);
            p->warm_pages[i] = page->addr - within;
        }
        sinapis_shadow_sample(cpu, p, page->addr);
        bool inside = p->selections &&
                      page->addr - p->base <= SINAPIS_SHADOW_SIZE - width;
        if (cfg->fast) {
            sinapis_shadow_locality(cpu, p, inside);
        }
        if (!inside) {
            return;
        }
    }
    p->candidates++;
    /* A candidate in a cold window cannot use an inline grant yet. Avoid
     * taking the dirty lock or replacing a section view until enough
     * refills agree. The threshold-crossing access still seeds the TB. */
    if (cfg->automatic && cfg->fast && !p->active &&
        p->locality < sinapis_shadow_warm_threshold()) {
        p->deferred++;
        p->bypass++;
        return;
    }
    if (cfg->observe) {
        return;
    }
    uint64_t delta = page->addr - p->base;
    unsigned slot = delta / SINAPIS_SHADOW_PAGE;
    CPUTLBEntry *entry = tlb_entry(cpu, l->mmu_idx, page->addr);
    uintptr_t tag = page->addr - within;
    /* A helper-only lookup cannot authorize an inline access. */
    bool eligible = cfg->fast && entry->addr_read == tag &&
                    entry->addend + page->addr == (uintptr_t)page->haddr;
    bool writable = eligible && cfg->rw && tlb_addr_write(entry) == tag;
    /* A hardware window has one permission domain. Do not map even
     * a helper-only page into an accessible range for a different MMU. */
    if (cfg->fault && (!eligible || (p->fault_mmu &&
                                     p->fault_mmu != l->mmu_idx + 1))) {
        p->bypass++;
        return;
    }
    if (type == MMU_DATA_STORE && !writable) {
        p->bypass++;
        return;
    }
    if (p->indexed) {
        goto indexed;
    }
    if (cfg->adaptive && !p->scattered) {
        /* Section granularity constrains views only. A direct grant
         * always describes just the leaf checked by this lookup. */
        if (eligible && sinapis_shadow_linear(cpu, p, slot, entry->addend)) {
            sinapis_shadow_grant(cpu, l->mmu_idx, tag, p->bias,
                                 writable, false);
            p->direct++;
            return;
        }
        if (!p->scattered) {
            p->bypass++;
            return;
        }
    }
    if (cfg->group64) {
        unsigned span = SINAPIS_SHADOW_PAGE * SINAPIS_SHADOW_GROUP;
        unsigned back = (slot % SINAPIS_SHADOW_GROUP) * SINAPIS_SHADOW_PAGE;
        if (!eligible || offset < back || length < span ||
            offset - back > length - span ||
            (cfg->file_start + offset - back) % span ||
            !sinapis_shadow_group_ready(cpu, l, tag - back, entry->addend,
                                        writable)) {
            p->bypass++;
            return;
        }
        offset -= back;
        tag -= back;
        slot -= back / SINAPIS_SHADOW_PAGE;
    }
    if (!p->ready) {
        /* Cold APs do not allocate placeholders. The JIT fault handler
         * is shared by all APs and was installed before VM resume. */
        p->ready = cfg->verify ? sinapis_shadow_init(&p->window) :
                   sinapis_shadow_platform_init(&p->window, false);
        if (!p->ready) {
            goto view_failed;
        }
        p->window.group64 = cfg->group64;
        memset(p->offsets, 0xff, sizeof(p->offsets));
    }
    if (p->offsets[slot] != offset || p->writable[slot] != writable) {
        bool replace = p->offsets[slot] != UINT64_MAX;
        if (replace && cfg->fast) {
            /* This AP's MMU modes share a slot, but not permissions. */
            for (int i = 0; i < NB_MMU_MODES; i++) {
                sinapis_shadow_forget(cpu_tlb_fast(cpu, i), page->addr);
            }
        }
        if (replace && cfg->verify) {
            /* Only the fault-injection run touches a revoked placeholder. */
            uint64_t ignored;
            uint64_t before = p->window.faults;
            if (!sinapis_shadow_unmap(&p->window, slot) ||
                sinapis_shadow_read(&p->window, slot, within & ~7u, &ignored) ||
                p->window.faults != before + 1) {
                sinapis_shadow_fail(cpu, p);
                return;
            }
        }
        /* A permission-only change on a private writable section view
         * needs no placeholder churn. A failed protection change falls
         * back to the same revoke-and-replace path as a new offset. */
        if (cfg->rw && p->offsets[slot] == offset &&
            sinapis_shadow_protect_view(&p->window, slot, writable)) {
            p->reprotected++;
        } else {
            uint64_t pos = cfg->file_start + offset;
            bool ok = cfg->verify ?
                      sinapis_shadow_map(&p->window, slot, cfg->file, pos) :
                      sinapis_shadow_map_view(&p->window, slot, cfg->file, pos,
                                              writable);
            if (!ok) {
                goto view_failed;
            }
            p->mapped++;
            p->replaced += replace;
        }
        p->offsets[slot] = offset;
        p->writable[slot] = writable;
        if (replace && cfg->verify) {
            return;
        }
    }
    if (eligible) {
        sinapis_shadow_grant(cpu, l->mmu_idx, tag,
                             (uintptr_t)p->window.base - p->base, writable,
                             cfg->group64);
#ifndef CONFIG_PLUGIN
        if (cfg->fault && !sinapis_fault_arm(cpu, p, l->mmu_idx)) {
            sinapis_shadow_fail(cpu, p);
            return;
        }
#endif
    }
    if (type == MMU_DATA_STORE) {
        /* Only later instructions can use a write grant. Leave the
         * original pointer and dirty tracking to this SoftMMU store. */
        p->stores++;
    } else {
        page->haddr = p->window.base + delta;
        p->reads++;
    }
    return;

view_failed:
    if (cfg->auto_layout) {
        warn_report("shadow: AP %u view replacement failed, using SoftMMU", ap);
    }
    sinapis_shadow_fail(cpu, p);
    return;

indexed:
    /* Only a plain SoftMMU entry may authorize a leaf. On a store miss
     * the first write still goes through the original SoftMMU pointer. */
    if (!eligible) {
        p->bypass++;
        return;
    }
    sinapis_shadow_grant(cpu, l->mmu_idx, tag, entry->addend, writable, false);
    if (cfg->automatic) {
        sinapis_shadow_note_slot(p, slot);
        if (p->warm_count && p->pending) {
            sinapis_shadow_seed_index(cpu, p, l->mmu_idx, tag);
        }
    }
    p->direct++;
}
