/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef SINAPIS_WINDOWS_PAGES_H
#define SINAPIS_WINDOWS_PAGES_H

#include <windows.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

static inline HANDLE sinapis_section(uint64_t bytes, DWORD flags)
{
    return CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE | SEC_COMMIT | flags,
                              (DWORD)(bytes >> 32), (DWORD)bytes, NULL);
}

static HANDLE sinapis_large_section(uint64_t bytes)
{
    HANDLE token = NULL, section = NULL;
    TOKEN_PRIVILEGES privilege = { .PrivilegeCount = 1 };
    if (OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, TRUE, &token)) {
        /* Respect an existing impersonation context and its enabled privileges. */
        CloseHandle(token);
        return sinapis_section(bytes, SEC_LARGE_PAGES);
    }
    if (GetLastError() != ERROR_NO_TOKEN || !ImpersonateSelf(SecurityImpersonation)) {
        return NULL;
    }
    privilege.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    if (OpenThreadToken(GetCurrentThread(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, TRUE, &token)) {
        if (LookupPrivilegeValueW(NULL, L"SeLockMemoryPrivilege", &privilege.Privileges[0].Luid) &&
            AdjustTokenPrivileges(token, FALSE, &privilege, 0, NULL, NULL) &&
            GetLastError() == ERROR_SUCCESS) {
            section = sinapis_section(bytes, SEC_LARGE_PAGES);
        }
        CloseHandle(token);
    }
    if (!RevertToSelf()) {
        abort();
    }
    return section;
}

/* The Apple-PV renderer maps individual host pages of this same section
 * into placeholders. Check a non-large-page-aligned offset before exposing
 * a section to either QEMU or the renderer. */
static bool sinapis_page_alias(HANDLE section, uint8_t *base, SIZE_T page)
{
    HMODULE kernel = GetModuleHandleW(L"kernelbase.dll");
    typedef void *(WINAPI *Alloc2)(HANDLE, void *, SIZE_T, ULONG, ULONG, void *, ULONG);
    typedef void *(WINAPI *Map3)(HANDLE, HANDLE, void *, ULONG64, SIZE_T, ULONG, ULONG, void *, ULONG);
    Alloc2 alloc2 = kernel ? (Alloc2)(void *)GetProcAddress(kernel, "VirtualAlloc2") : NULL;
    Map3 map3 = kernel ? (Map3)(void *)GetProcAddress(kernel, "MapViewOfFile3") : NULL;
    if (!alloc2 || !map3) {
        return false;
    }
    HANDLE process = GetCurrentProcess();
    void *reserved = alloc2(process, NULL, page, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                            PAGE_NOACCESS, NULL, 0);
    if (!reserved) {
        return false;
    }
    volatile uint8_t *alias = map3(section, process, reserved, page, page, MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE, NULL, 0);
    if (!alias) {
        VirtualFree(reserved, 0, MEM_RELEASE);
        return false;
    }
    *alias = 0x5a;
    bool coherent = ((volatile uint8_t *)base)[page] == 0x5a;
    *alias = 0;
    UnmapViewOfFile((void *)alias);
    return coherent;
}

static bool sinapis_try_large_pages(uint64_t bytes, SIZE_T page, HANDLE *result, void **base)
{
    SIZE_T large = GetLargePageMinimum();
    if (!large || bytes % large || bytes <= page) {
        return false;
    }
    HANDLE section = sinapis_large_section(bytes);
    if (!section) {
        return false;
    }
    void *view = MapViewOfFile(section, FILE_MAP_WRITE | FILE_MAP_LARGE_PAGES, 0, 0, (SIZE_T)bytes);
    if (view && sinapis_page_alias(section, view, page)) {
        *result = section;
        *base = view;
        return true;
    }
    if (view) {
        UnmapViewOfFile(view);
    }
    CloseHandle(section);
    return false;
}
#endif
