/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef ACCEL_TCG_VPHONE_H
#define ACCEL_TCG_VPHONE_H

#ifdef CONFIG_SOFTMMU
#include "hw/boards.h"
#endif

/* Consult the selected machine, not merely the compiled-in device set. */
static inline bool vphone_tcg_defaults(void)
{
#ifndef CONFIG_SOFTMMU
    return false;
#else
    return current_machine &&
           !strcmp(MACHINE_GET_CLASS(current_machine)->name, "vresearch101");
#endif
}

#endif
