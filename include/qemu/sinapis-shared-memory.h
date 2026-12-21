/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef QEMU_SINAPIS_SHARED_MEMORY_H
#define QEMU_SINAPIS_SHARED_MEMORY_H

#include "system/memory.h"

/* Windows pagefile section backing an explicitly selected Sinapis memory
 * backend. The renderer duplicates it while holding the MemoryRegion owner. */
uintptr_t sinapis_memory_section(const MemoryRegion *mr);

#endif
