/* SPDX-License-Identifier: GPL-2.0-or-later */
#ifndef QEMU_SINAPIS_SHADOW_H
#define QEMU_SINAPIS_SHADOW_H

/*
 * Include in one translation unit. The caller owns
 * the backing object and must keep it stable (in particular, never truncate
 * it) while mapped. No handler or address space is acquired before init.
 */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) && !defined(__ILP32__) && \
    (defined(__linux__) || defined(CONFIG_WIN32) || defined(_WIN32))
#if defined(CONFIG_WIN32) || defined(_WIN32)
#define SINAPIS_SHADOW_WINDOWS
#include <windows.h>
#else
#include <limits.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <ucontext.h>
#include <unistd.h>
#endif

enum {
    SINAPIS_SHADOW_SLOTS = 512,
    SINAPIS_SHADOW_PAGE = 16384,
    SINAPIS_SHADOW_GUARD = 65536,
    SINAPIS_SHADOW_GROUP = 4,
    SINAPIS_SHADOW_SIZE = SINAPIS_SHADOW_SLOTS * SINAPIS_SHADOW_PAGE,
};

enum {
    SINAPIS_SHADOW_EMPTY, SINAPIS_SHADOW_LIVE, SINAPIS_SHADOW_REVOKED,
};

/* Windows splits placeholders at any of the 513 page boundaries, including
 * both guards. Keep the predecessor lookup bounded for reverse-order fills.
 * Only the window owner updates these bits, after a successful split. */
typedef struct SinapisShadowBoundaries {
    uint64_t bits[1 + SINAPIS_SHADOW_SLOTS / 64];
    uint16_t words;
} SinapisShadowBoundaries;

static inline void sinapis_shadow_mark(SinapisShadowBoundaries *b, unsigned at)
{
    unsigned word = at / 64;
    b->bits[word] |= UINT64_C(1) << (at & 63);
    b->words |= 1u << word;
}

/* Return the greatest split <= at, or -1 for the reservation start. */
static inline int sinapis_shadow_floor(const SinapisShadowBoundaries *b,
                                       unsigned at)
{
    unsigned word = at / 64;
    uint64_t bits = b->bits[word] & (UINT64_MAX >> (63 - (at & 63)));
    if (!bits) {
        unsigned earlier = b->words & ((1u << word) - 1);
        if (!earlier) {
            return -1;
        }
        word = 31 - __builtin_clz(earlier);
        bits = b->bits[word];
    }
    return word * 64 + 63 - __builtin_clzll(bits);
}

typedef struct SinapisShadow {
    uint8_t *reservation;
    uint8_t *base;
    uint8_t state[SINAPIS_SHADOW_SLOTS];
    /* Maximum access of the original mapping, independent of a temporary
     * downgrade. A read-only section view can only be upgraded by remap. */
    uint64_t write_views[SINAPIS_SHADOW_SLOTS / 64];
    /* Set once before mapping a private window. Only the first slot of
     * each aligned group owns a view and can replace or revoke it. */
    bool group64;
    bool disabled;
    uint64_t faults;
#ifdef SINAPIS_SHADOW_WINDOWS
    void *veh;
    SinapisShadowBoundaries boundaries;
    void *(WINAPI *map3)(HANDLE, HANDLE, void *, ULONG64, SIZE_T,
                         ULONG, ULONG, void *, ULONG);
    BOOL (WINAPI *unmap2)(HANDLE, void *, ULONG);
#else
    struct sigaction previous;
#endif
} SinapisShadow;

/* Reject concurrent or recursive operations rather than waiting in a fault.
 * The handler never dereferences the instance or takes the entry guard. */
static SinapisShadow *sinapis_shadow_instance;
static unsigned char sinapis_shadow_busy;
static uintptr_t sinapis_shadow_armed;
static uintptr_t sinapis_shadow_reader;

static inline bool sinapis_shadow_enter(SinapisShadow *s, bool init)
{
    if (!s || __atomic_test_and_set(&sinapis_shadow_busy, __ATOMIC_ACQUIRE)) {
        return false;
    }
    if (sinapis_shadow_instance != (init ? NULL : s)) {
        __atomic_clear(&sinapis_shadow_busy, __ATOMIC_RELEASE);
        return false;
    }
    return true;
}

static inline void sinapis_shadow_leave(void)
{
    __atomic_clear(&sinapis_shadow_busy, __ATOMIC_RELEASE);
}

/* RCX holds the operand on both ABIs. Only the first MOV may be redirected;
 * the store to the caller's output must never be treated as an alias miss. */
#ifdef __clang__
__attribute__((noinline, used))
#else
__attribute__((noinline, noclone, used))
#endif
static int sinapis_shadow_load64(const void *ptr, uint64_t *out)
{
    int ok;
    __asm__ volatile (
        ".Lsinapis_shadow_load:\n\t"
        "movq (%%rcx), %%rax\n\t"
        "movq %%rax, (%%rdx)\n\t"
        "movl $1, %%eax\n\t"
        "jmp 1f\n\t"
        ".Lsinapis_shadow_miss:\n\t"
        "xorl %%eax, %%eax\n"
        "1:"
        : "=a"(ok) : "c"(ptr), "d"(out) : "memory", "cc");
    return ok;
}

static inline uintptr_t sinapis_shadow_load_pc(void)
{
    uintptr_t pc;
    __asm__("leaq .Lsinapis_shadow_load(%%rip), %0" : "=r"(pc));
    return pc;
}

static inline uintptr_t sinapis_shadow_miss_pc(void)
{
    uintptr_t pc;
    __asm__("leaq .Lsinapis_shadow_miss(%%rip), %0" : "=r"(pc));
    return pc;
}

static inline uintptr_t sinapis_shadow_thread(void)
{
#ifdef SINAPIS_SHADOW_WINDOWS
    /* NT_TIB.Self, without MinGW's null-relative C memory operand. */
    uintptr_t teb;
    __asm__("movq %%gs:%c1, %0" : "=r"(teb) : "i"(offsetof(NT_TIB, Self)));
    return teb;
#else
    return (uintptr_t)__builtin_thread_pointer();
#endif
}

static inline bool sinapis_shadow_claim(uintptr_t pc, uintptr_t operand,
                                        uintptr_t address)
{
    return pc == sinapis_shadow_load_pc() && address && operand == address &&
           __atomic_load_n(&sinapis_shadow_armed, __ATOMIC_ACQUIRE) == address &&
           __atomic_load_n(&sinapis_shadow_reader, __ATOMIC_RELAXED) ==
               sinapis_shadow_thread() &&
           __atomic_compare_exchange_n(&sinapis_shadow_armed, &address, 0, false,
                                       __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
}

#ifdef SINAPIS_SHADOW_WINDOWS
static LONG CALLBACK sinapis_shadow_exception(EXCEPTION_POINTERS *ep)
{
    EXCEPTION_RECORD *record = ep->ExceptionRecord;
    CONTEXT *ctx = ep->ContextRecord;
    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION ||
        record->ExceptionFlags || record->NumberParameters != 2 ||
        record->ExceptionInformation[0] != 0 ||
        (uintptr_t)record->ExceptionAddress != ctx->Rip ||
        !sinapis_shadow_claim(ctx->Rip, ctx->Rcx,
                              record->ExceptionInformation[1])) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    ctx->Rip = sinapis_shadow_miss_pc();
    return EXCEPTION_CONTINUE_EXECUTION;
}

/* Split only the placeholder containing this boundary. Keeping the two
 * guards in the reservation makes every split strictly interior. */
static bool sinapis_shadow_split(SinapisShadow *s, unsigned at)
{
    int prior = sinapis_shadow_floor(&s->boundaries, at);
    if (prior == (int)at) {
        return true;
    }
    uint8_t *part = prior < 0 ? s->reservation :
                    s->base + prior * SINAPIS_SHADOW_PAGE;
    uint8_t *end = s->base + at * SINAPIS_SHADOW_PAGE;
    if (!VirtualFree(part, end - part, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)) {
        return false;
    }
    sinapis_shadow_mark(&s->boundaries, at);
    return true;
}

static void sinapis_shadow_release(SinapisShadow *s)
{
    /* A failed second split or MapViewOfFile3 still owns every successful
     * split. Release just those distinct ranges, including the left guard. */
    VirtualFree(s->reservation, 0, MEM_RELEASE);
    int i = sinapis_shadow_floor(&s->boundaries, SINAPIS_SHADOW_SLOTS);
    while (i >= 0) {
        uint8_t *part = s->base + i * SINAPIS_SHADOW_PAGE;
        if (i < SINAPIS_SHADOW_SLOTS && s->state[i] == SINAPIS_SHADOW_LIVE) {
            UnmapViewOfFile(part);
        } else {
            VirtualFree(part, 0, MEM_RELEASE);
        }
        i = i ? sinapis_shadow_floor(&s->boundaries, i - 1) : -1;
    }
}

static bool sinapis_shadow_platform_init(SinapisShadow *s, bool trap)
{
    typedef void *(WINAPI *Alloc2)(HANDLE, void *, SIZE_T, ULONG, ULONG,
                                    void *, ULONG);
    HMODULE kernel = GetModuleHandleW(L"kernelbase.dll");
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    if (!kernel || info.dwPageSize != 4096 ||
        info.dwAllocationGranularity != SINAPIS_SHADOW_GUARD) {
        return false;
    }
    Alloc2 alloc2 = (Alloc2)(void *)GetProcAddress(kernel, "VirtualAlloc2");
    s->map3 = (void *)GetProcAddress(kernel, "MapViewOfFile3");
    s->unmap2 = (void *)GetProcAddress(kernel, "UnmapViewOfFile2");
    if (!alloc2 || !s->map3 || !s->unmap2) {
        return false;
    }
    s->reservation = alloc2(GetCurrentProcess(), NULL,
                            SINAPIS_SHADOW_SIZE + 2 * SINAPIS_SHADOW_GUARD,
                            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                            PAGE_NOACCESS, NULL, 0);
    if (!s->reservation) {
        return false;
    }
    s->base = s->reservation + SINAPIS_SHADOW_GUARD;
    if (!trap) {
        return true;
    }
    /* VEH has no public enumeration API. Never precede existing handlers. */
    s->veh = AddVectoredExceptionHandler(0, sinapis_shadow_exception);
    if (!s->veh) {
        sinapis_shadow_release(s);
        return false;
    }
    return true;
}
#else
enum { SINAPIS_SHADOW_RESERVE = SINAPIS_SHADOW_SIZE + 3 * SINAPIS_SHADOW_GUARD };

static bool sinapis_shadow_redirect(int sig, const siginfo_t *info,
                                    ucontext_t *ctx)
{
    greg_t *reg = ctx->uc_mcontext.gregs;
    /* linux-user reports trap -1 instead of #PF. In both cases require
     * a user-mode data read; only the page-present bit may vary. */
    if (sig != SIGSEGV || info->si_code != SEGV_ACCERR ||
        (reg[REG_TRAPNO] != 14 && reg[REG_TRAPNO] != -1) ||
        (reg[REG_ERR] & ~1) != 4 ||
        !sinapis_shadow_claim(reg[REG_RIP], reg[REG_RCX],
                              (uintptr_t)info->si_addr)) {
        return false;
    }
    reg[REG_RIP] = sinapis_shadow_miss_pc();
    return true;
}

static void sinapis_shadow_exception(int sig, siginfo_t *info, void *opaque)
{
    if (!sinapis_shadow_redirect(sig, info, opaque)) {
        /* Only SIG_DFL is admitted at entry. Deliver to the same thread. */
        struct sigaction action = { .sa_handler = SIG_DFL };
        sigemptyset(&action.sa_mask);
        if (sigaction(sig, &action, NULL) || raise(sig)) {
            _exit(128 + sig);
        }
    }
}

static bool sinapis_shadow_handler_active(void)
{
    struct sigaction current;
    return !sigaction(SIGSEGV, NULL, &current) &&
           (current.sa_flags & SA_SIGINFO) &&
           current.sa_sigaction == sinapis_shadow_exception;
}

static void sinapis_shadow_release(SinapisShadow *s)
{
    munmap(s->reservation, SINAPIS_SHADOW_RESERVE);
}

static bool sinapis_shadow_platform_init(SinapisShadow *s, bool trap)
{
    struct sigaction action = { .sa_sigaction = sinapis_shadow_exception,
                                .sa_flags = SA_SIGINFO };
    if (sysconf(_SC_PAGESIZE) != 4096 ||
        (trap && (sigaction(SIGSEGV, NULL, &s->previous) ||
                  s->previous.sa_handler != SIG_DFL))) {
        return false;
    }
    s->reservation = mmap(NULL, SINAPIS_SHADOW_RESERVE, PROT_NONE,
                          MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    if (s->reservation == MAP_FAILED) {
        return false;
    }
    uintptr_t start = (uintptr_t)s->reservation + SINAPIS_SHADOW_GUARD;
    s->base = (uint8_t *)((start + SINAPIS_SHADOW_GUARD - 1) &
                          ~(uintptr_t)(SINAPIS_SHADOW_GUARD - 1));
    if (!trap) {
        return true;
    }
    sigemptyset(&action.sa_mask);
    if (sigaction(SIGSEGV, &action, &s->previous) == 0) {
        if (s->previous.sa_handler == SIG_DFL) {
            return true;
        }
        sigaction(SIGSEGV, &s->previous, NULL);
    }
    sinapis_shadow_release(s);
    return false;
}
#endif

static inline bool sinapis_shadow_init(SinapisShadow *s)
{
    if (!sinapis_shadow_enter(s, true)) {
        return false;
    }
    memset(s, 0, sizeof(*s));
    bool ok = sinapis_shadow_platform_init(s, true);
    if (ok) {
        sinapis_shadow_instance = s;
    } else {
        memset(s, 0, sizeof(*s));
    }
    sinapis_shadow_leave();
    return ok;
}

static bool sinapis_shadow_revoke(SinapisShadow *s, unsigned slot)
{
    if (s->disabled || slot >= SINAPIS_SHADOW_SLOTS ||
        (s->group64 && slot % SINAPIS_SHADOW_GROUP)) {
        return false;
    }
    if (s->state[slot] == SINAPIS_SHADOW_LIVE) {
        void *p = s->base + slot * SINAPIS_SHADOW_PAGE;
#ifdef SINAPIS_SHADOW_WINDOWS
        bool ok = s->unmap2(GetCurrentProcess(), p, MEM_PRESERVE_PLACEHOLDER);
#else
        size_t size = SINAPIS_SHADOW_PAGE * (s->group64 ? SINAPIS_SHADOW_GROUP : 1);
        bool ok = mmap(p, size, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == p;
#endif
        if (!ok) {
            s->disabled = true;
            return false;
        }
        s->state[slot] = SINAPIS_SHADOW_REVOKED;
    }
    return true;
}

static inline bool sinapis_shadow_unmap(SinapisShadow *s, unsigned slot)
{
    if (slot >= SINAPIS_SHADOW_SLOTS || !sinapis_shadow_enter(s, false)) {
        return false;
    }
    bool ok = sinapis_shadow_revoke(s, slot);
    sinapis_shadow_leave();
    return ok;
}

/* A private window is owned by one stopped or currently executing vCPU.
 * No exception handler is armed and no other CPU can change these views. */
static inline bool sinapis_shadow_map_view(SinapisShadow *s, unsigned slot,
                                           intptr_t file, uint64_t offset,
                                           bool writable)
{
    bool ok = false;
    if (slot >= SINAPIS_SHADOW_SLOTS || !sinapis_shadow_revoke(s, slot)) {
        return false;
    }
    /* A failed replacement must not leave the old translation readable. */
    s->state[slot] = SINAPIS_SHADOW_EMPTY;
    unsigned count = s->group64 ? SINAPIS_SHADOW_GROUP : 1;
    size_t size = count * SINAPIS_SHADOW_PAGE;
    if (offset % size || offset > INT64_MAX - size) {
        return false;
    }
    void *p = s->base + slot * SINAPIS_SHADOW_PAGE;
#ifdef SINAPIS_SHADOW_WINDOWS
    if (file && (HANDLE)file != INVALID_HANDLE_VALUE &&
        sinapis_shadow_split(s, slot) && sinapis_shadow_split(s, slot + count)) {
        ok = s->map3((HANDLE)file, GetCurrentProcess(), p, offset,
                     size, MEM_REPLACE_PLACEHOLDER,
                     writable ? PAGE_READWRITE : PAGE_READONLY, NULL, 0) == p;
    }
#else
    struct stat st;
    if (file >= 0 && file <= INT_MAX && !fstat((int)file, &st) &&
        S_ISREG(st.st_mode) && st.st_size >= 0 &&
        (uint64_t)st.st_size >= offset + size) {
        int prot = PROT_READ | (writable ? PROT_WRITE : 0);
        ok = mmap(p, size, prot, MAP_SHARED | MAP_FIXED,
                  (int)file, (off_t)offset) == p;
    }
#endif
    if (ok) {
        s->state[slot] = SINAPIS_SHADOW_LIVE;
        uint64_t bit = UINT64_C(1) << (slot & 63);
        uint64_t *word = &s->write_views[slot / 64];
        *word = (*word & ~bit) | (writable ? bit : 0);
    }
    return ok;
}

/* The owner has invalidated all grants for this slot and verified that
 * the backing section and offset are unchanged. On failure the caller
 * must replace the view or disable the window before publishing a tag. */
static inline bool sinapis_shadow_protect_view(SinapisShadow *s, unsigned slot,
                                               bool writable)
{
    unsigned count = s->group64 ? SINAPIS_SHADOW_GROUP : 1;
    if (s->disabled || slot >= SINAPIS_SHADOW_SLOTS || slot % count ||
        s->state[slot] != SINAPIS_SHADOW_LIVE ||
        !(s->write_views[slot / 64] & (UINT64_C(1) << (slot & 63)))) {
        return false;
    }
    uint8_t *view = s->base + slot * SINAPIS_SHADOW_PAGE;
    size_t size = count * SINAPIS_SHADOW_PAGE;
#ifdef SINAPIS_SHADOW_WINDOWS
    DWORD previous;
    return VirtualProtect(view, size, writable ? PAGE_READWRITE : PAGE_READONLY,
                          &previous) != 0;
#else
    return !mprotect(view, size, writable ? PROT_READ | PROT_WRITE : PROT_READ);
#endif
}

/* Probe the real backing handle without touching guest data. Test every
 * slot/offset residue in a 64 KiB allocation unit, including replacement
 * and revocation. Each attempt owns a fresh reservation: a failed split
 * must never constrain the next layout. */
static inline bool sinapis_shadow_probe_views(intptr_t file, uint64_t start,
                                              bool writable, bool grouped)
{
    SinapisShadow s = { .group64 = grouped };
    unsigned step = grouped ? SINAPIS_SHADOW_GROUP : 1;
    unsigned size = step * SINAPIS_SHADOW_PAGE;
    if (start % size || start > INT64_MAX - SINAPIS_SHADOW_GUARD ||
        !sinapis_shadow_platform_init(&s, false)) {
        return false;
    }
    bool ok = false;
    for (unsigned slot = 0; slot < SINAPIS_SHADOW_GROUP; slot += step) {
        for (unsigned i = 0; i < SINAPIS_SHADOW_GROUP; i += step) {
            uint64_t off = start + i * SINAPIS_SHADOW_PAGE;
            if (!sinapis_shadow_map_view(&s, slot, file, off, false) ||
                !sinapis_shadow_map_view(&s, slot, file, off, writable) ||
                !sinapis_shadow_revoke(&s, slot)) {
                goto out;
            }
        }
    }
    ok = true;
out:
    sinapis_shadow_release(&s);
    return ok;
}

/* A fixed, unaligned guest window cannot safely share four-leaf views. */
static inline unsigned sinapis_shadow_view_size(intptr_t file, uint64_t start,
                                                uint64_t length, uint64_t base,
                                                bool writable)
{
    if (length >= SINAPIS_SHADOW_GUARD) {
        if (sinapis_shadow_probe_views(file, start, writable, false)) {
            return SINAPIS_SHADOW_PAGE;
        }
        if (!(base % SINAPIS_SHADOW_GUARD) &&
            sinapis_shadow_probe_views(file, start, writable, true)) {
            return SINAPIS_SHADOW_GUARD;
        }
    }
    return 0;
}

static inline bool sinapis_shadow_map(SinapisShadow *s, unsigned slot,
                                      intptr_t file, uint64_t offset)
{
    if (!sinapis_shadow_enter(s, false)) {
        return false;
    }
    bool ok = sinapis_shadow_map_view(s, slot, file, offset, false);
    sinapis_shadow_leave();
    return ok;
}

static inline bool sinapis_shadow_read(SinapisShadow *s, unsigned slot,
                                       unsigned in_page, uint64_t *out)
{
    if (!out || slot >= SINAPIS_SHADOW_SLOTS || (in_page & 7) ||
        in_page > SINAPIS_SHADOW_PAGE - 8 || !sinapis_shadow_enter(s, false)) {
        return false;
    }
    bool ok = false;
    uint8_t *ptr = s->base + slot * SINAPIS_SHADOW_PAGE + in_page;
    if (!s->disabled && s->state[slot] == SINAPIS_SHADOW_LIVE) {
        ok = sinapis_shadow_load64(ptr, out);
    } else if (!s->disabled && s->state[slot] == SINAPIS_SHADOW_REVOKED) {
        /* At most one deliberate miss per revocation. A live alias is
         * never armed, even if it faults at exactly the same MOV. */
        uint64_t scratch;
        s->state[slot] = SINAPIS_SHADOW_EMPTY;
#ifndef SINAPIS_SHADOW_WINDOWS
        sigset_t blocked;
        if (!sinapis_shadow_handler_active() ||
            sigprocmask(SIG_SETMASK, NULL, &blocked) ||
            sigismember(&blocked, SIGSEGV)) {
            s->disabled = true;
            sinapis_shadow_leave();
            return false;
        }
#endif
        __atomic_store_n(&sinapis_shadow_reader, sinapis_shadow_thread(),
                         __ATOMIC_RELAXED);
        __atomic_store_n(&sinapis_shadow_armed, (uintptr_t)ptr, __ATOMIC_RELEASE);
        int loaded = sinapis_shadow_load64(ptr, &scratch);
        if (loaded || __atomic_load_n(&sinapis_shadow_armed, __ATOMIC_ACQUIRE)) {
            s->disabled = true;
        } else {
            s->faults++;
        }
        __atomic_store_n(&sinapis_shadow_armed, 0, __ATOMIC_RELEASE);
    }
    sinapis_shadow_leave();
    return ok;
}

static inline void sinapis_shadow_destroy(SinapisShadow *s)
{
    if (!sinapis_shadow_enter(s, false)) {
        return;
    }
    s->disabled = true;
#ifdef SINAPIS_SHADOW_WINDOWS
    if (!RemoveVectoredExceptionHandler(s->veh)) {
        sinapis_shadow_leave();
        return;
    }
#else
    if (sinapis_shadow_handler_active()) {
        sigaction(SIGSEGV, &s->previous, NULL);
    }
#endif
    sinapis_shadow_release(s);
    sinapis_shadow_instance = NULL;
    memset(s, 0, sizeof(*s));
    sinapis_shadow_leave();
}
#else
typedef struct SinapisShadow {
    uint64_t faults;
} SinapisShadow;

static inline bool sinapis_shadow_init(SinapisShadow *s)
{
    (void)s;
    return false;
}
static inline bool sinapis_shadow_map(SinapisShadow *s, unsigned slot,
                                      intptr_t file, uint64_t offset)
{
    (void)s;
    (void)slot;
    (void)file;
    (void)offset;
    return false;
}
static inline bool sinapis_shadow_unmap(SinapisShadow *s, unsigned slot)
{
    (void)s;
    (void)slot;
    return false;
}
static inline bool sinapis_shadow_read(SinapisShadow *s, unsigned slot,
                                       unsigned in_page, uint64_t *out)
{
    (void)s;
    (void)slot;
    (void)in_page;
    (void)out;
    return false;
}
static inline void sinapis_shadow_destroy(SinapisShadow *s)
{
    (void)s;
}
#endif
#endif
