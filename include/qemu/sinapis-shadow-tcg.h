/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef QEMU_SINAPIS_SHADOW_TCG_H
#define QEMU_SINAPIS_SHADOW_TCG_H

#include "qemu/typedefs.h"

/* The JIT and the VM state handler must agree even before the first probe.
 * An automatic layout may use a different backing view after resume. */
static inline bool sinapis_shadow_auto_layout(const char *layout)
{
#ifdef CONFIG_WIN32
    if (!layout || !*layout) {
        return true;
    }
#endif
    return !g_strcmp0(layout, "auto");
}

static inline bool sinapis_shadow_fault_layout(const char *layout)
{
    return !g_strcmp0(layout, "fault") || !g_strcmp0(layout, "fault64");
}

/* Experimental system emulator builds only. No code in production builds. */
#if defined(SINAPIS_TCG_SHADOW) && defined(CONFIG_TCG) && \
    defined(__x86_64__) && !defined(__ILP32__) && \
    (defined(CONFIG_WIN32) || defined(CONFIG_LINUX))
#define SINAPIS_SHADOW_PROBE
#ifndef CONFIG_PLUGIN
typedef struct SinapisFaultSite {
    uintptr_t pc;
    uint32_t slow_delta;
    uint8_t addr_reg, mmu_idx, width;
} SinapisFaultSite;

const SinapisFaultSite *sinapis_fault_find(uintptr_t pc);
void sinapis_fault_sites_reset(void);
#endif
void sinapis_tcg_shadow_register(MemoryRegion *ram, unsigned ap_count);
#endif
#endif
