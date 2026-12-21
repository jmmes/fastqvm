/*
 * ARM Generic Interrupt Controller v3 (emulation)
 *
 * Copyright (c) 2015 Huawei.
 * Copyright (c) 2016 Linaro Limited
 * Written by Shlomo Pongratz, Peter Maydell
 *
 * This code is licensed under the GPL, version 2 or (at your option)
 * any later version.
 */

/* This file contains implementation code for an interrupt controller
 * which implements the GICv3 architecture. Specifically this is where
 * the device class itself and the functions for handling interrupts
 * coming in and going out live.
 */

#include "qemu/osdep.h"
#include "qapi/error.h"
#include "qemu/module.h"
#include "hw/intc/arm_gicv3.h"
#include "gicv3_internal.h"

static bool irqbetter(GICv3CPUState *cs, int irq, uint8_t prio, bool nmi)
{
    /* Return true if this IRQ at this priority should take
     * precedence over the current recorded highest priority
     * pending interrupt for this CPU. We also return true if
     * the current recorded highest priority pending interrupt
     * is the same as this one (a property which the calling code
     * relies on).
     */
    if (prio != cs->hppi.prio) {
        return prio < cs->hppi.prio;
    }

    /*
     * The same priority IRQ with non-maskable property should signal to
     * the CPU as it have the priority higher than the labelled 0x80 or 0x00.
     */
    if (nmi != cs->hppi.nmi) {
        return nmi;
    }

    /* If multiple pending interrupts have the same priority then it is an
     * IMPDEF choice which of them to signal to the CPU. We choose to
     * signal the one with the lowest interrupt number.
     */
    if (irq <= cs->hppi.irq) {
        return true;
    }
    return false;
}

static uint32_t gicd_int_pending(GICv3State *s, int irq)
{
    /* Recalculate which distributor interrupts are actually pending
     * in the group of 32 interrupts starting at irq (which should be a multiple
     * of 32), and return a 32-bit integer which has a bit set for each
     * interrupt that is eligible to be signaled to the CPU interface.
     *
     * An interrupt is pending if:
     *  + the PENDING latch is set OR it is level triggered and the input is 1
     *  + its ENABLE bit is set
     *  + the GICD enable bit for its group is set
     *  + its ACTIVE bit is not set (otherwise it would be Active+Pending)
     * Conveniently we can bulk-calculate this with bitwise operations.
     */
    uint32_t pend, grpmask;
    uint32_t pending = *gic_bmp_ptr32(s->pending, irq);
    uint32_t edge_trigger = *gic_bmp_ptr32(s->edge_trigger, irq);
    uint32_t level = *gic_bmp_ptr32(s->level, irq);
    uint32_t group = *gic_bmp_ptr32(s->group, irq);
    uint32_t grpmod = *gic_bmp_ptr32(s->grpmod, irq);
    uint32_t enable = *gic_bmp_ptr32(s->enabled, irq);
    uint32_t active = *gic_bmp_ptr32(s->active, irq);

    pend = pending | (~edge_trigger & level);
    pend &= enable;
    pend &= ~active;

    if (!pend) {
        return 0;
    }

    if (s->gicd_ctlr & GICD_CTLR_DS) {
        grpmod = 0;
    }

    grpmask = 0;
    if (s->gicd_ctlr & GICD_CTLR_EN_GRP1NS) {
        grpmask |= group;
    }
    if (s->gicd_ctlr & GICD_CTLR_EN_GRP1S) {
        grpmask |= (~group & grpmod);
    }
    if (s->gicd_ctlr & GICD_CTLR_EN_GRP0) {
        grpmask |= (~group & ~grpmod);
    }
    pend &= grpmask;

    return pend;
}

static uint32_t gicr_int_pending(GICv3CPUState *cs)
{
    /* Recalculate which redistributor interrupts are actually pending,
     * and return a 32-bit integer which has a bit set for each interrupt
     * that is eligible to be signaled to the CPU interface.
     *
     * An interrupt is pending if:
     *  + the PENDING latch is set OR it is level triggered and the input is 1
     *  + its ENABLE bit is set
     *  + the GICD enable bit for its group is set
     *  + its ACTIVE bit is not set (otherwise it would be Active+Pending)
     * Conveniently we can bulk-calculate this with bitwise operations.
     */
    uint32_t pend, grpmask, grpmod;

    pend = cs->gicr_ipendr0 | (~cs->edge_trigger & cs->level);
    pend &= cs->gicr_ienabler0;
    pend &= ~cs->gicr_iactiver0;

    if (!pend) {
        return 0;
    }

    if (cs->gic->gicd_ctlr & GICD_CTLR_DS) {
        grpmod = 0;
    } else {
        grpmod = cs->gicr_igrpmodr0;
    }

    grpmask = 0;
    if (cs->gic->gicd_ctlr & GICD_CTLR_EN_GRP1NS) {
        grpmask |= cs->gicr_igroupr0;
    }
    if (cs->gic->gicd_ctlr & GICD_CTLR_EN_GRP1S) {
        grpmask |= (~cs->gicr_igroupr0 & grpmod);
    }
    if (cs->gic->gicd_ctlr & GICD_CTLR_EN_GRP0) {
        grpmask |= (~cs->gicr_igroupr0 & ~grpmod);
    }
    pend &= grpmask;

    return pend;
}

/* Consider an eligible SGI, PPI or SPI. */
static inline bool gicv3_update_hppi(GICv3CPUState *cs, int irq,
                                     uint8_t prio, bool nmi)
{
    if (nmi) {
        /* Only non-secure NMIs with two security states use priority 0x80. */
        prio = !(cs->gic->gicd_ctlr & GICD_CTLR_DS) &&
               gicv3_irq_group(cs->gic, cs, irq) == GICV3_G1NS ? 0x80 : 0;
    }

    if (!irqbetter(cs, irq, prio, nmi)) {
        return false;
    }
    cs->hppi.irq = irq;
    cs->hppi.prio = prio;
    cs->hppi.nmi = nmi;
    cs->hppi.grp = gicv3_irq_group(cs->gic, cs, irq);
    return true;
}

/* Merge SGIs, PPIs and the cached best LPI into the current HPPI. */
static bool gicv3_scan_redist(GICv3CPUState *cs)
{
    uint32_t pend = gicr_int_pending(cs);
    bool seenbetter = false;

    while (pend) {
        int irq = ctz32(pend);

        seenbetter |= gicv3_update_hppi(cs, irq, cs->gicr_ipriorityr[irq],
                                        cs->gicr_inmir0 & BIT32_MASK(irq));
        pend &= pend - 1;
    }

    if ((cs->gicr_ctlr & GICR_CTLR_ENABLE_LPIS) && cs->gic->lpi_enable &&
        (cs->gic->gicd_ctlr & GICD_CTLR_EN_GRP1NS) &&
        cs->hpplpi.prio != 0xff &&
        irqbetter(cs, cs->hpplpi.irq, cs->hpplpi.prio, cs->hpplpi.nmi)) {
        cs->hppi = cs->hpplpi;
        return true;
    }
    return seenbetter;
}

/* Specialize the target filter for single-CPU and shared SPI scans. */
static inline QEMU_ALWAYS_INLINE
void gicv3_scan_spis(GICv3State *s, int start, int end,
                     GICv3CPUState *only, bool marked_only)
{
    for (int base = start & ~31; base < end; base += 32) {
        uint32_t pend = gicd_int_pending(s, base);
        uint32_t nmis;

        if (!pend) {
            continue;
        }
        nmis = *gic_bmp_ptr32(s->nmi, base);
        if (base < start) {
            pend &= UINT32_MAX << (start - base);
        }
        if (base + 32 > end) {
            pend &= UINT32_MAX >> (base + 32 - end);
        }
        while (pend) {
            int irq = base + ctz32(pend);
            GICv3CPUState *cs = s->gicd_irouter_target[irq];

            pend &= pend - 1;
            if (cs && (!only || cs == only) &&
                (!marked_only || cs->seenbetter)) {
                gicv3_update_hppi(cs, irq, s->gicd_ipriority[irq],
                                  nmis & BIT32_MASK(irq));
            }
        }
    }
}

static void gicv3_full_update_cpu_noirqset(GICv3CPUState *cs)
{
    GICv3State *s = cs->gic;

    cs->hppi.prio = 0xff;
    cs->hppi.nmi = false;
    gicv3_scan_spis(s, GIC_INTERNAL, s->num_irq, cs, false);
    gicv3_scan_redist(cs);
}

/*
 * At least one CPU lost its previous HPPI. Share a single SPI scan if
 * several CPUs need new winners, for instance after a bitmap write.
 */
static void gicv3_rescan_marked(GICv3State *s)
{
    GICv3CPUState *single = NULL;
    unsigned int count = 0;

    for (int i = 0; i < s->num_cpu; i++) {
        GICv3CPUState *cs = &s->cpu[i];

        if (cs->seenbetter) {
            single = cs;
            count++;
        }
    }
    if (count == 1) {
        gicv3_full_update_cpu_noirqset(single);
        return;
    }

    for (int i = 0; i < s->num_cpu; i++) {
        GICv3CPUState *cs = &s->cpu[i];

        if (cs->seenbetter) {
            cs->hppi.prio = 0xff;
            cs->hppi.nmi = false;
        }
    }
    gicv3_scan_spis(s, GIC_INTERNAL, s->num_irq, NULL, count < s->num_cpu);
    for (int i = 0; i < s->num_cpu; i++) {
        if (s->cpu[i].seenbetter) {
            gicv3_scan_redist(&s->cpu[i]);
        }
    }
}

static void gicv3_redist_update_noirqset(GICv3CPUState *cs)
{
    /* Only a previous winner from this redistributor can have gone stale. */
    if (!gicv3_scan_redist(cs) && cs->hppi.prio != 0xff &&
        (cs->hppi.irq < GIC_INTERNAL ||
         cs->hppi.irq >= GICV3_LPI_INTID_START)) {
        GICv3State *s = cs->gic;

        cs->seenbetter = true;
        gicv3_rescan_marked(s);
        /* Other marked CPUs still need a line refresh. */
        cs->seenbetter = false;
        if (!(s->gicd_ctlr & GICD_CTLR_DS)) {
            /*
             * A CPU without EL3 maps G1S to G0 in gicv3_cpuif_update().
             * Restore the distributor group as a global rescan would.
             */
            for (int i = 0; i < s->num_cpu; i++) {
                GICv3CPUState *other = &s->cpu[i];

                if (other != cs && other->hppi.prio != 0xff &&
                    other->hppi.grp == GICV3_G0) {
                    other->hppi.grp = gicv3_irq_group(s, other,
                                                      other->hppi.irq);
                }
            }
        }
    }
}

/* Update the GIC status after state in a redistributor or
 * CPU interface has changed, and inform the CPU i/f of
 * its new highest priority pending interrupt.
 */
void gicv3_redist_update(GICv3CPUState *cs)
{
    gicv3_redist_update_noirqset(cs);
    gicv3_cpuif_update(cs);
}

/* Revalidate one SPI against the cached HPPI, including its routing. */
static bool gicv3_update_spi(GICv3State *s, GICv3CPUState *cs, int irq)
{
    return s->gicd_irouter_target[irq] == cs &&
           (gicd_int_pending(s, irq & ~31) & BIT32_MASK(irq)) &&
           gicv3_update_hppi(cs, irq, s->gicd_ipriority[irq],
                             gicv3_gicd_nmi_test(s, irq));
}

/*
 * seenbetter marks CPUs which need a rescan and line refresh. This includes
 * deferred ICFGR changes, which take effect when an HPPI is invalidated.
 */
static bool gicv3_update_noirqset(GICv3State *s, int start, int len)
{
    int end = MIN(start + len, s->num_irq);
    GICv3CPUState *winner = NULL;
    bool invalidated = false;

    assert(start >= GIC_INTERNAL);
    assert(len > 0);

    if (start >= end) {
        return false;
    }
    if (len == 1) {
        GICv3CPUState *cs = s->gicd_irouter_target[start];

        if (cs && gicv3_update_spi(s, cs, start)) {
            winner = cs;
        }
    } else {
        gicv3_scan_spis(s, start, end, NULL, false);
    }

    for (int i = 0; i < s->num_cpu; i++) {
        GICv3CPUState *cs = &s->cpu[i];
        int irq = cs->hppi.irq;

        if (cs->hppi.prio == 0xff || irq < start || irq >= end) {
            continue;
        }
        /* An IRQ which still wins against itself is up to date. */
        if (len == 1 ? cs != winner : !gicv3_update_spi(s, cs, irq)) {
            cs->seenbetter = true;
            invalidated = true;
        }
    }

    if (invalidated) {
        gicv3_rescan_marked(s);
    }
    return invalidated;
}

void gicv3_update(GICv3State *s, int start, int len)
{
    bool rescanned = gicv3_update_noirqset(s, start, len);

    for (int i = 0; i < s->num_cpu; i++) {
        GICv3CPUState *cs = &s->cpu[i];

        /*
         * Include the previous target on reroute, even if it now has no
         * HPPI. G1S may still need mapping to G0 on a CPU without EL3.
         */
        if (cs->seenbetter || cs->hppi.grp == GICV3_G1 ||
            (cs->hppi.irq >= start && cs->hppi.irq < start + len)) {
            if (rescanned) {
                cs->seenbetter = false;
            }
            gicv3_cpuif_update(cs);
        }
    }
}

void gicv3_full_update_noirqset(GICv3State *s)
{
    /* An incoming migration also refreshes the routing cache later. */
    for (int i = 0; i < s->num_cpu; i++) {
        s->cpu[i].seenbetter = true;
    }
    gicv3_rescan_marked(s);
}

void gicv3_full_update(GICv3State *s)
{
    /* Completely recalculate the GIC status from scratch, including
     * updating outbound IRQ lines.
     */
    int i;

    gicv3_full_update_noirqset(s);
    for (i = 0; i < s->num_cpu; i++) {
        s->cpu[i].seenbetter = false;
        gicv3_cpuif_update(&s->cpu[i]);
    }
}

/* Process a change in an external IRQ input. */
static void gicv3_set_irq(void *opaque, int irq, int level)
{
    /* Meaning of the 'irq' parameter:
     *  [0..N-1] : external interrupts
     *  [N..N+31] : PPI (internal) interrupts for CPU 0
     *  [N+32..N+63] : PPI (internal interrupts for CPU 1
     *  ...
     */
    GICv3State *s = opaque;

    if (irq < (s->num_irq - GIC_INTERNAL)) {
        /* external interrupt (SPI) */
        gicv3_dist_set_irq(s, irq + GIC_INTERNAL, level);
    } else {
        /* per-cpu interrupt (PPI) */
        int cpu;

        irq -= (s->num_irq - GIC_INTERNAL);
        cpu = irq / GIC_INTERNAL;
        irq %= GIC_INTERNAL;
        assert(cpu < s->num_cpu);
        /* Raising SGIs via this function would be a bug in how the board
         * model wires up interrupts.
         */
        assert(irq >= GIC_NR_SGIS);
        gicv3_redist_set_irq(&s->cpu[cpu], irq, level);
    }
}

static void arm_gicv3_post_load(GICv3State *s)
{
    int i;
    /* Recalculate our cached idea of the current highest priority
     * pending interrupt, but don't set IRQ or FIQ lines.
     */
    for (i = 0; i < s->num_cpu; i++) {
        gicv3_redist_update_lpi_only(&s->cpu[i]);
    }
    gicv3_full_update_noirqset(s);
    /* Repopulate the cache of GICv3CPUState pointers for target CPUs */
    gicv3_cache_all_target_cpustates(s);
}

static const MemoryRegionOps gic_ops[] = {
    {
        .read_with_attrs = gicv3_dist_read,
        .write_with_attrs = gicv3_dist_write,
        .endianness = DEVICE_NATIVE_ENDIAN,
        .valid.min_access_size = 1,
        .valid.max_access_size = 8,
        .impl.min_access_size = 1,
        .impl.max_access_size = 8,
    },
    {
        .read_with_attrs = gicv3_redist_read,
        .write_with_attrs = gicv3_redist_write,
        .endianness = DEVICE_NATIVE_ENDIAN,
        .valid.min_access_size = 1,
        .valid.max_access_size = 8,
        .impl.min_access_size = 1,
        .impl.max_access_size = 8,
    }
};

static void arm_gic_realize(DeviceState *dev, Error **errp)
{
    /* Device instance realize function for the GIC sysbus device */
    GICv3State *s = ARM_GICV3(dev);
    ARMGICv3Class *agc = ARM_GICV3_GET_CLASS(s);
    Error *local_err = NULL;

    agc->parent_realize(dev, &local_err);
    if (local_err) {
        error_propagate(errp, local_err);
        return;
    }

    gicv3_init_irqs_and_mmio(s, gicv3_set_irq, gic_ops);

    gicv3_init_cpuif(s);
}

static void arm_gicv3_class_init(ObjectClass *klass, const void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);
    ARMGICv3CommonClass *agcc = ARM_GICV3_COMMON_CLASS(klass);
    ARMGICv3Class *agc = ARM_GICV3_CLASS(klass);

    agcc->post_load = arm_gicv3_post_load;
    device_class_set_parent_realize(dc, arm_gic_realize, &agc->parent_realize);
}

static const TypeInfo arm_gicv3_info = {
    .name = TYPE_ARM_GICV3,
    .parent = TYPE_ARM_GICV3_COMMON,
    .instance_size = sizeof(GICv3State),
    .class_init = arm_gicv3_class_init,
    .class_size = sizeof(ARMGICv3Class),
};

static void arm_gicv3_register_types(void)
{
    type_register_static(&arm_gicv3_info);
}

type_init(arm_gicv3_register_types)
