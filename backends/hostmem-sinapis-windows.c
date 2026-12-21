/*
 * Sinapis pagefile-section guest memory for the native Windows PV renderer.
 * Copyright (c) 2026 Sinapis contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include "qemu/osdep.h"
#include "qapi/error.h"
#include "qemu/module.h"
#include "qemu/units.h"
#include "qemu/sinapis-shared-memory.h"
#include "system/hostmem.h"
#include "sinapis-windows-pages.h"

#define TYPE_MEMORY_BACKEND_SINAPIS "memory-backend-sinapis"
OBJECT_DECLARE_SIMPLE_TYPE(SinapisMemory, MEMORY_BACKEND_SINAPIS)

struct SinapisMemory {
    HostMemoryBackend parent_obj;
    HANDLE section;
    void *view;
    GThread *prefetch;
};

static gpointer prefetch_startup(gpointer opaque)
{
    SinapisMemory *s = opaque;
    typedef BOOL (WINAPI *Prefetch)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
    HMODULE kernel = GetModuleHandleW(L"kernel32.dll");
    Prefetch prefetch = (Prefetch)(void *)GetProcAddress(kernel, "PrefetchVirtualMemory");
    if (prefetch) {
        WIN32_MEMORY_RANGE_ENTRY range = {
            .VirtualAddress = s->view,
            .NumberOfBytes = MIN(s->parent_obj.size, 16 * MiB),
        };
        prefetch(GetCurrentProcess(), 1, &range, 0);
    }
    return NULL;
}

static bool allocate(HostMemoryBackend *backend, Error **errp)
{
    SinapisMemory *s = MEMORY_BACKEND_SINAPIS(backend);
    SYSTEM_INFO info;
    g_autofree char *name = host_memory_backend_get_name(backend);

    GetSystemInfo(&info);
    if (!backend->size || backend->size > SIZE_MAX ||
        backend->size % info.dwPageSize) {
        error_setg(errp, "Sinapis guest RAM must be a nonzero multiple of %lu bytes",
                   (unsigned long)info.dwPageSize);
        return false;
    }
    if (!backend->share || !backend->reserve || backend->guest_memfd) {
        error_setg(errp, "Sinapis Windows RAM requires share=on,reserve=on,guest-memfd=off");
        return false;
    }
    /* An unnamed, non-inheritable section. A GPU consumer must explicitly
     * duplicate its handle while retaining this MemoryRegion's owner. */
    const char *mode = g_getenv("SINAPIS_LARGE_PAGES");
#ifdef SINAPIS_TCG_SHADOW
    /* Keep ordinary pages for shadow comparisons by default. Indexed
     * grants can reuse an explicitly requested large mapping directly. */
    const char *shadow = g_getenv("SINAPIS_TCG_SHADOW");
    if (!mode && shadow && (!strcmp(shadow, "read") || !strcmp(shadow, "verify") ||
                            !strcmp(shadow, "fastread") || !strcmp(shadow, "fastverify") ||
                            !strcmp(shadow, "fastrw") || !strcmp(shadow, "fastrwverify"))) {
        mode = "off";
    }
#endif
    bool large = (!mode || (strcmp(mode, "0") && g_ascii_strcasecmp(mode, "off"))) &&
                 sinapis_try_large_pages(backend->size, info.dwPageSize, &s->section, &s->view);
    if (!large) {
        s->section = sinapis_section(backend->size, 0);
        if (!s->section) {
            error_setg_win32(errp, GetLastError(), "CreateFileMappingW for guest RAM failed");
            return false;
        }
        s->view = MapViewOfFile(s->section, FILE_MAP_READ | FILE_MAP_WRITE,
                                0, 0, (SIZE_T)backend->size);
        if (!s->view) {
            DWORD code = GetLastError();
            CloseHandle(s->section);
            s->section = NULL;
            error_setg_win32(errp, code, "MapViewOfFile for guest RAM failed");
            return false;
        }
        s->prefetch = g_thread_try_new("sinapis-prefetch", prefetch_startup, s, NULL);
    }
    memory_region_init_ram_ptr(&backend->mr, OBJECT(backend), name,
                               backend->size, s->view);
    backend->mr.align = large ? GetLargePageMinimum() : info.dwAllocationGranularity;
    return true;
}

/* Borrowed section handle: the caller holds the region/owner until it has
 * duplicated the handle; exporting the number alone conveys no ownership. */
uintptr_t sinapis_memory_section(const MemoryRegion *mr)
{
    Object *owner = memory_region_owner(mr);
    if (!owner || !object_dynamic_cast(owner, TYPE_MEMORY_BACKEND_SINAPIS)) {
        return 0;
    }
    return (uintptr_t)MEMORY_BACKEND_SINAPIS(owner)->section;
}

static void initialize(Object *obj)
{
    HostMemoryBackend *backend = MEMORY_BACKEND(obj);
    backend->share = true;
    backend->reserve = true;
    backend->aligned = true;
}

static void finalize(Object *obj)
{
    SinapisMemory *s = MEMORY_BACKEND_SINAPIS(obj);
    /* QOM removes the child MemoryRegion before the owner's finalizer. The
     * backend cannot be deleted while mapped into a running machine. */
    if (s->prefetch) {
        g_thread_join(s->prefetch);
    }
    if (s->view) {
        UnmapViewOfFile(s->view);
    }
    if (s->section) {
        CloseHandle(s->section);
    }
}

static void class_init(ObjectClass *klass, const void *data)
{
    MEMORY_BACKEND_CLASS(klass)->alloc = allocate;
}

static const TypeInfo type_info = {
    .name = TYPE_MEMORY_BACKEND_SINAPIS,
    .parent = TYPE_MEMORY_BACKEND,
    .instance_size = sizeof(SinapisMemory),
    .instance_init = initialize,
    .instance_finalize = finalize,
    .class_init = class_init,
};

static void register_types(void)
{
    type_register_static(&type_info);
}
type_init(register_types)
