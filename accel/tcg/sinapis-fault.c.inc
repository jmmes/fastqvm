/* SPDX-License-Identifier: GPL-2.0-or-later */
/* Included by sinapis-shadow.c.inc. Only the owning AP can fault in its
 * window. Keep thread identifiers in static storage so unrelated threads
 * never have to dereference a probe during VM teardown. */
enum { SINAPIS_FAULT_APS = 8, SINAPIS_FAULT_RETRIES = 8 };
typedef struct SinapisFaultOwner {
    uintptr_t thread;
    CPUState *cpu;
    SinapisProbe *probe;
} SinapisFaultOwner;

static SinapisFaultOwner sinapis_owners[SINAPIS_FAULT_APS];

#ifdef SINAPIS_SHADOW_WINDOWS
typedef CONTEXT SinapisRegisters;
static uintptr_t sinapis_fault_reg(const SinapisRegisters *ctx, unsigned reg)
{
    /* Win64 CONTEXT keeps the integer registers in ModRM order. */
    QEMU_BUILD_BUG_ON(offsetof(CONTEXT, R15) != offsetof(CONTEXT, Rax) + 15 * 8);
    uintptr_t value;
    memcpy(&value, (const char *)ctx + offsetof(CONTEXT, Rax) + reg * 8, 8);
    return value;
}
#else
typedef mcontext_t SinapisRegisters;
static uintptr_t sinapis_fault_reg(const SinapisRegisters *ctx, unsigned reg)
{
    static const uint8_t names[16] = {
        REG_RAX, REG_RCX, REG_RDX, REG_RBX, REG_RSP, REG_RBP, REG_RSI, REG_RDI,
        REG_R8, REG_R9, REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15,
    };
    return ctx->gregs[names[reg]];
}
#endif

/* Do not walk the TB tree, allocate, take locks or call a guest helper in
 * a host fault. A fault on a granted page is a real host failure. */
static uintptr_t sinapis_fault_target(uintptr_t pc, uintptr_t address,
                                      const SinapisRegisters *ctx)
{
    uintptr_t thread = sinapis_shadow_thread();
    for (unsigned i = 0; i < SINAPIS_FAULT_APS; i++) {
        SinapisFaultOwner *owner = &sinapis_owners[i];
        if (qatomic_load_acquire(&owner->thread) != thread || !thread) {
            continue;
        }
        const SinapisFaultSite *site = sinapis_fault_find(pc);
        if (!site || site->addr_reg >= 16 || site->mmu_idx >= NB_MMU_MODES) {
            return 0;
        }
        SinapisProbe *p = owner->probe;
        CPUState *cpu = owner->cpu;
        uintptr_t va = sinapis_fault_reg(ctx, site->addr_reg);
        uintptr_t delta = va - p->base;
        /* TCG_AREG0 is RBP. The x64 emitter keeps its addend and
         * masked VA in the first two argument registers until MOV. */
#ifdef SINAPIS_SHADOW_WINDOWS
        enum { addend_reg = 1, prefix_reg = 2 }; /* RCX, RDX */
#else
        enum { addend_reg = 7, prefix_reg = 6 }; /* RDI, RSI */
#endif
        if (p->fault_mmu != site->mmu_idx + 1 ||
            sinapis_fault_reg(ctx, 5) != (uintptr_t)cpu_env(cpu) ||
            sinapis_fault_reg(ctx, prefix_reg) != p->base ||
            sinapis_fault_reg(ctx, addend_reg) + va != address ||
            delta >= SINAPIS_SHADOW_SIZE || (va & (site->width - 1)) ||
            address != (uintptr_t)p->window.base + delta) {
            return 0;
        }
        CPUTLBDescFast *f = cpu_tlb_fast(cpu, site->mmu_idx);
        unsigned slot = delta / SINAPIS_SHADOW_PAGE;
        if (p->window.group64) {
            slot &= ~(SINAPIS_SHADOW_GROUP - 1);
        }
        if (f->shadow_range != p->base ||
            p->window.state[slot] == SINAPIS_SHADOW_LIVE) {
            return 0;
        }
        p->window.faults++;
        /* A 64 KiB hole needs four independent fills. Keep the gate
         * closed until the group is ready instead of trapping on every
         * read of the first three leaves. Bound repeated device faults. */
        if (++p->fault_run >= SINAPIS_FAULT_RETRIES || p->window.group64) {
            f->shadow_range = UINTPTR_MAX;
        }
        return pc + site->slow_delta;
    }
    return 0;
}

#ifdef SINAPIS_SHADOW_WINDOWS
static void *sinapis_fault_veh;

static LONG CALLBACK sinapis_fault_handler(EXCEPTION_POINTERS *ep)
{
    EXCEPTION_RECORD *r = ep->ExceptionRecord;
    CONTEXT *ctx = ep->ContextRecord;
    if (r->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || r->ExceptionFlags ||
        r->NumberParameters != 2 || r->ExceptionInformation[0] != 0 ||
        (uintptr_t)r->ExceptionAddress != ctx->Rip) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    uintptr_t slow = sinapis_fault_target(ctx->Rip, r->ExceptionInformation[1], ctx);
    if (!slow) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    ctx->Rip = slow;
    return EXCEPTION_CONTINUE_EXECUTION;
}

static bool sinapis_fault_install(void)
{
    if (!sinapis_fault_veh) {
        sinapis_fault_veh = AddVectoredExceptionHandler(0, sinapis_fault_handler);
    }
    return sinapis_fault_veh != NULL;
}

static void sinapis_fault_remove(void)
{
    if (RemoveVectoredExceptionHandler(sinapis_fault_veh)) {
        sinapis_fault_veh = NULL;
    }
}
#else
static struct sigaction sinapis_fault_previous;

static void sinapis_fault_handler(int sig, siginfo_t *info, void *opaque)
{
    ucontext_t *ctx = opaque;
    greg_t *reg = ctx->uc_mcontext.gregs;
    if (sig == SIGSEGV && info->si_code == SEGV_ACCERR &&
        reg[REG_TRAPNO] == 14 && (reg[REG_ERR] & ~1) == 4) {
        uintptr_t slow = sinapis_fault_target(reg[REG_RIP],
                                             (uintptr_t)info->si_addr,
                                             &ctx->uc_mcontext);
        if (slow) {
            reg[REG_RIP] = slow;
            return;
        }
    }
    /* Installation accepts SIG_DFL only. Redeliver on this thread. */
    if (sigaction(SIGSEGV, &sinapis_fault_previous, NULL) || raise(sig)) {
        _exit(128 + sig);
    }
}

static bool sinapis_fault_active(void)
{
    struct sigaction a;
    return !sigaction(SIGSEGV, NULL, &a) && (a.sa_flags & SA_SIGINFO) &&
           a.sa_sigaction == sinapis_fault_handler;
}

static bool sinapis_fault_install(void)
{
    struct sigaction a = { .sa_sigaction = sinapis_fault_handler,
                           .sa_flags = SA_SIGINFO };
    sigemptyset(&a.sa_mask);
    if (sigaction(SIGSEGV, NULL, &sinapis_fault_previous) ||
        sinapis_fault_previous.sa_handler != SIG_DFL ||
        sigaction(SIGSEGV, &a, &sinapis_fault_previous)) {
        return false;
    }
    if (sinapis_fault_previous.sa_handler != SIG_DFL) {
        sigaction(SIGSEGV, &sinapis_fault_previous, NULL);
        return false;
    }
    return true;
}

static void sinapis_fault_remove(void)
{
    if (sinapis_fault_active()) {
        sigaction(SIGSEGV, &sinapis_fault_previous, NULL);
    }
}
#endif

/* A TLB invalidation immediately closes the range gate in generated code.
 * Only on the next fill, outside the TLB lock, retire stale views before
 * reopening. Unchanged physical mappings can be reused after a fresh grant. */
static bool sinapis_fault_arm(CPUState *cpu, SinapisProbe *p, int mmu_idx)
{
    CPUTLBDescFast *f = cpu_tlb_fast(cpu, mmu_idx);
    if (f->shadow_range != p->base) {
        unsigned n = p->window.group64 ? SINAPIS_SHADOW_GROUP : 1;
        /* A new window may inherit views from a different MMU. Within
         * the same window only lines invalidated since reopening can
         * contain stale views. A 64 KiB group never straddles a line. */
        uint64_t lines = p->fault_mmu ? f->shadow_retire : UINT64_MAX;
        while (lines) {
            unsigned first = __builtin_ctzll(lines) * 8;
            lines &= lines - 1;
            for (unsigned i = first; i < first + 8; i += n) {
                if (p->window.state[i] == SINAPIS_SHADOW_LIVE &&
                    f->shadow_read_tag[i] != p->base + i * SINAPIS_SHADOW_PAGE) {
                    if (!sinapis_shadow_revoke(&p->window, i)) {
                        return false;
                    }
                    p->offsets[i] = UINT64_MAX;
                }
            }
        }
        f->shadow_retire = 0;
#ifndef SINAPIS_SHADOW_WINDOWS
        sigset_t blocked;
        if (!sinapis_fault_active() || sigprocmask(SIG_SETMASK, NULL, &blocked) ||
            sigismember(&blocked, SIGSEGV)) {
            return false;
        }
#endif
        SinapisFaultOwner *owner = &sinapis_owners[cpu->cpu_index];
        owner->cpu = cpu;
        owner->probe = p;
        qatomic_store_release(&owner->thread, sinapis_shadow_thread());
        p->fault_mmu = mmu_idx + 1;
        f->shadow_range = p->base;
    }
    p->fault_run = 0;
    return true;
}
