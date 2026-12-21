/*
 * QEMU TCG Multi Threaded vCPUs implementation
 *
 * Copyright (c) 2003-2008 Fabrice Bellard
 * Copyright (c) 2014 Red Hat Inc.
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
#include "system/tcg.h"
#include "system/replay.h"
#include "exec/icount.h"
#include "qemu/main-loop.h"
#include "qemu/notify.h"
#include "qemu/guest-random.h"
#include "hw/boards.h"
#include "tcg/startup.h"
#include "tcg-accel-ops.h"
#include "tcg-accel-ops-mttcg.h"

#ifdef _WIN32
#include "qemu/timer.h"
#include "tb-context.h"

/*
 * D04/D05: Read-only diagnostic snapshot exported by tcg/region.c.
 * Kept local (validated via struct_size/version) so no shared header changes.
 */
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

extern bool tcg_region_get_diag_snapshot(TcgRegionDiagSnapshot *out,
                                         size_t out_size);
extern const char *tcg_region_flush_policy_name(uint32_t policy);
extern const char *tcg_region_flush_reason_name(uint32_t reason);
extern void tcg_hotspot_maybe_dump(bool force);

#define FQCPU_V2_VERSION           2U
#define FQCPU_SAMPLE_INTERVAL_MS  23U

#define FQCPU_WRAP_CPU_NS          (1U << 0)
#define FQCPU_WRAP_TRANSLATIONS    (1U << 1)
#define FQCPU_WRAP_TRANSLATE_NS    (1U << 2)
#define FQCPU_WRAP_CODE_BYTES      (1U << 3)
#define FQCPU_WRAP_TB_FLUSH        (1U << 4)
#define FQCPU_WRAP_TB_PHYS_INVAL   (1U << 5)
#define FQCPU_WRAP_FLUSH_SEQ       (1U << 6)

typedef struct FastQVMProfileV2 {
    bool has_prev;
    uint64_t cpu_seq;
    uint64_t prev_mono_ns;
    uint64_t prev_cpu_ns;
    uint64_t prev_translations;
    uint64_t prev_translate_ns;
    uint64_t prev_code_bytes;
    uint64_t prev_tb_flush;
    uint64_t prev_tb_phys_inval;
    uint64_t prev_flush_seq;
} FastQVMProfileV2;

static bool fqcpu_v2_inited;
static bool fqcpu_v2_enabled;
static uint64_t fqcpu_v2_run_id;
static QemuMutex fqcpu_v2_lock;
static bool fqcpu_v2_hdr_emitted;
static uint64_t fqcpu_v2_global_seq;
static uint64_t fqcpu_v2_last_emitted_flush_seq;

__thread FastQVMProfile *fastqvm_profile;

/* Called under BQL once when FASTQVM_CPU_PROFILE=1 is active. */
static void fqcpu_v2_init_once__bql(void)
{
    const char *v2_env;
    uint64_t unix_us;
    uint64_t mono_ns;
    uint64_t pid;
    uint64_t seed;

    if (fqcpu_v2_inited) {
        return;
    }
    fqcpu_v2_inited = true;
    qemu_mutex_init(&fqcpu_v2_lock);

    v2_env = g_getenv("SINAPIS_FQCPU_V2");
    if (v2_env && *v2_env) {
        fqcpu_v2_enabled = (g_strcmp0(v2_env, "0") != 0 &&
                            g_ascii_strcasecmp(v2_env, "false") != 0);
    } else {
        fqcpu_v2_enabled = true;
    }

    unix_us = (uint64_t)g_get_real_time();
    mono_ns = (uint64_t)get_clock();
    pid = (uint64_t)GetCurrentProcessId();
    seed = unix_us ^ (mono_ns * 0x9e3779b97f4a7c15ULL) ^ (pid << 20);
    seed ^= seed >> 30;
    seed *= 0xbf58476d1ce4e5b9ULL;
    seed ^= seed >> 27;
    seed *= 0x94d049bb133111ebULL;
    seed ^= seed >> 31;
    fqcpu_v2_run_id = seed ? seed : 1ULL;
}

static void schedule_probe(FastQVMProfile *probe)
{
    /* 23 ms 避免始终与 60 Hz 的同一帧相位重合。 */
    timer_mod(probe->timer,
              qemu_clock_get_ms(QEMU_CLOCK_REALTIME) + FQCPU_SAMPLE_INTERVAL_MS);
}

static void sample_vcpu(FastQVMProfile *p, FastQVMProfileV2 *v2)
{
    CPUState *cpu = p->cpu;
    CPUState *iter;
    FILETIME born, exited, kernel, user;
    int64_t stamp = g_get_real_time();
    int64_t mono_raw = get_clock();
    int index = cpu->cpu_index;
    uint64_t pc = cpu->cc->get_pc(cpu);
    unsigned flush = qatomic_read(&tb_ctx.tb_flush_count);
    unsigned invalid = qatomic_read(&tb_ctx.tb_phys_invalidate_count);
    size_t tlb_full = qatomic_read(&cpu->neg.tlb.c.full_flush_count);
    size_t tlb_part = qatomic_read(&cpu->neg.tlb.c.part_flush_count);
    size_t tlb_elide = qatomic_read(&cpu->neg.tlb.c.elide_flush_count);
    uint32_t active_cpus = 0;
    uint32_t total_cpus = 0;
    uint64_t cpu_us;
    uint64_t cpu_ns;

    rcu_read_lock();
    CPU_FOREACH(iter) {
        total_cpus++;
        if (!iter->unplug && qatomic_read(&iter->running)) {
            active_cpus++;
        }
    }
    rcu_read_unlock();

    /* 在安全点记录 PC，释放全局锁后再写日志，避免慢设备拖住其他核。 */
    p->pending = false;
    bql_unlock();
    if (GetThreadTimes(GetCurrentThread(), &born, &exited, &kernel, &user)) {
        DWORD pid_dw = GetCurrentProcessId();
        uint64_t ticks_100ns =
            (((uint64_t)kernel.dwHighDateTime << 32) | kernel.dwLowDateTime) +
            (((uint64_t)user.dwHighDateTime << 32) | user.dwLowDateTime);
        cpu_us = ticks_100ns / 10ULL;
        cpu_ns = ticks_100ns * 100ULL;

        /* Preserve exact 17-column v1 format for existing analyzers. */
        fprintf(stderr, "fqcpu %" PRId64 " %lu %d %" PRIx64 " %" PRIu64
                " %" PRIu64 " %" PRIu64 " %" PRIu64 " %u %u"
                " %" PRIu64 " %" PRIu64 " %" PRIu64 " %zu %zu %zu\n",
                stamp, pid_dw, index, pc, cpu_us, p->translations,
                p->translate_ns, p->code_bytes, flush, invalid,
                p->duplicates, p->rebuilt, p->temporary,
                tlb_full, tlb_part, tlb_elide);

        if (fqcpu_v2_enabled) {
            TcgRegionDiagSnapshot diag;
            bool has_diag = tcg_region_get_diag_snapshot(&diag, sizeof(diag));
            uint64_t ts_unix_ns = stamp > 0 ? (uint64_t)stamp * 1000ULL : 0ULL;
            uint64_t ts_mono_ns = mono_raw > 0 ? (uint64_t)mono_raw : 0ULL;
            uint64_t window_ns = 0ULL;
            uint32_t wrap_flags = 0U;
            char reason_buf[64];
            const char *reset_reason = "none";
            bool emit_hdr = false;
            bool emit_global = false;
            uint64_t vcpu_seq = 0ULL;
            uint64_t global_seq = 0ULL;

            v2->cpu_seq++;
            if (!v2->has_prev) {
                reset_reason = "startup";
            } else {
                if (ts_mono_ns >= v2->prev_mono_ns) {
                    window_ns = ts_mono_ns - v2->prev_mono_ns;
                }
                if (cpu_ns < v2->prev_cpu_ns) {
                    wrap_flags |= FQCPU_WRAP_CPU_NS;
                }
                if (p->translations < v2->prev_translations) {
                    wrap_flags |= FQCPU_WRAP_TRANSLATIONS;
                }
                if (p->translate_ns < v2->prev_translate_ns) {
                    wrap_flags |= FQCPU_WRAP_TRANSLATE_NS;
                }
                if (p->code_bytes < v2->prev_code_bytes) {
                    wrap_flags |= FQCPU_WRAP_CODE_BYTES;
                }
                if ((uint64_t)flush < v2->prev_tb_flush) {
                    wrap_flags |= FQCPU_WRAP_TB_FLUSH;
                }
                if ((uint64_t)invalid < v2->prev_tb_phys_inval) {
                    wrap_flags |= FQCPU_WRAP_TB_PHYS_INVAL;
                }
                if (has_diag && diag.flush_seq < v2->prev_flush_seq) {
                    wrap_flags |= FQCPU_WRAP_FLUSH_SEQ;
                }

                if (wrap_flags != 0U) {
                    reset_reason = "counter_wrap";
                } else if (has_diag && diag.flush_seq != v2->prev_flush_seq) {
                    snprintf(reason_buf, sizeof(reason_buf), "tb_flush:%s",
                             tcg_region_flush_reason_name(diag.last_flush_reason));
                    reset_reason = reason_buf;
                } else if ((uint64_t)flush != v2->prev_tb_flush) {
                    reset_reason = "tb_flush";
                }
            }

            v2->has_prev = true;
            v2->prev_mono_ns = ts_mono_ns;
            v2->prev_cpu_ns = cpu_ns;
            v2->prev_translations = p->translations;
            v2->prev_translate_ns = p->translate_ns;
            v2->prev_code_bytes = p->code_bytes;
            v2->prev_tb_flush = (uint64_t)flush;
            v2->prev_tb_phys_inval = (uint64_t)invalid;
            if (has_diag) {
                v2->prev_flush_seq = diag.flush_seq;
            }

            qemu_mutex_lock(&fqcpu_v2_lock);
            if (!fqcpu_v2_hdr_emitted) {
                fqcpu_v2_hdr_emitted = true;
                emit_hdr = true;
            }
            vcpu_seq = ++fqcpu_v2_global_seq;
            if (has_diag && diag.flush_seq > fqcpu_v2_last_emitted_flush_seq) {
                fqcpu_v2_last_emitted_flush_seq = diag.flush_seq;
                emit_global = true;
                global_seq = ++fqcpu_v2_global_seq;
            }
            qemu_mutex_unlock(&fqcpu_v2_lock);

            if (emit_hdr) {
                fprintf(stderr,
                        "fqcpu_v2_hdr ver=%u pid=%lu run_id=%016" PRIx64
                        " units=ns,bytes,count sample_interval_ms=%u"
                        " policy=%s cap_bytes=%" PRIu64
                        " retain_limit_bytes=%" PRIu64 "\n",
                        FQCPU_V2_VERSION, pid_dw, fqcpu_v2_run_id,
                        FQCPU_SAMPLE_INTERVAL_MS,
                        has_diag ? tcg_region_flush_policy_name(diag.policy)
                                 : "unknown",
                        has_diag ? diag.code_capacity_bytes : 0ULL,
                        has_diag ? diag.retain_limit_bytes : 0ULL);
            }

            fprintf(stderr,
                    "fqcpu_v2 ver=%u scope=vcpu pid=%lu run_id=%016" PRIx64
                    " seq=%" PRIu64 " cpu_seq=%" PRIu64
                    " ts_unix_ns=%" PRIu64 " ts_mono_ns=%" PRIu64
                    " window_ns=%" PRIu64 " vcpu=%d pc=0x%" PRIx64
                    " active_cpus=%u total_cpus=%u"
                    " reset_reason=%s wrap_flags=0x%x"
                    " v_cpu_ns=%" PRIu64 " v_translations=%" PRIu64
                    " v_translate_ns=%" PRIu64 " v_code_bytes=%" PRIu64
                    " v_duplicates=%" PRIu64 " v_rebuilt=%" PRIu64
                    " v_temporary=%" PRIu64 " v_tlb_full=%" PRIu64
                    " v_tlb_part=%" PRIu64 " v_tlb_elide=%" PRIu64
                    " g_tb_flush=%u g_tb_phys_inval=%u"
                    " g_flush_seq=%" PRIu64 " g_policy=%s g_pressure=%u"
                    " g_committed_bytes=%" PRIu64 " g_cap_bytes=%" PRIu64
                    " g_decommit_total_bytes=%" PRIu64
                    " g_last_flush_ns=%" PRIu64
                    " g_first_retrans_ns=%" PRIu64 "\n",
                    FQCPU_V2_VERSION, pid_dw, fqcpu_v2_run_id,
                    vcpu_seq, v2->cpu_seq, ts_unix_ns, ts_mono_ns,
                    window_ns, index, pc, active_cpus, total_cpus,
                    reset_reason, wrap_flags,
                    cpu_ns, p->translations, p->translate_ns, p->code_bytes,
                    p->duplicates, p->rebuilt, p->temporary,
                    (uint64_t)tlb_full, (uint64_t)tlb_part, (uint64_t)tlb_elide,
                    flush, invalid,
                    has_diag ? diag.flush_seq : 0ULL,
                    has_diag ? tcg_region_flush_policy_name(diag.policy)
                             : "unknown",
                    has_diag ? diag.pressure_active : 0U,
                    has_diag ? diag.committed_prefix_bytes : 0ULL,
                    has_diag ? diag.code_capacity_bytes : 0ULL,
                    has_diag ? diag.actual_decommitted_bytes_total : 0ULL,
                    has_diag ? diag.last_flush_duration_ns : 0ULL,
                    has_diag ? diag.last_first_retrans_ns : 0ULL);

            if (emit_global) {
                fprintf(stderr,
                        "fqcpu_v2 ver=%u scope=global pid=%lu run_id=%016" PRIx64
                        " seq=%" PRIu64 " ts_unix_ns=%" PRIu64
                        " ts_mono_ns=%" PRIu64 " active_cpus=%u total_cpus=%u"
                        " reset_reason=%s g_tb_flush=%u g_tb_phys_inval=%u"
                        " g_flush_seq=%" PRIu64 " g_policy=%s g_pressure=%u"
                        " g_flush_region_full=%" PRIu64
                        " g_flush_explicit=%" PRIu64
                        " g_flush_remap=%" PRIu64
                        " g_flush_code_inval=%" PRIu64
                        " g_flush_commit_oom=%" PRIu64
                        " g_flush_unknown=%" PRIu64
                        " g_cap_bytes=%" PRIu64
                        " g_code_used_before_bytes=%" PRIu64
                        " g_code_used_after_bytes=%" PRIu64
                        " g_tbs_before=%" PRIu64
                        " g_committed_bytes=%" PRIu64
                        " g_min_retain_bytes=%" PRIu64
                        " g_retain_limit_bytes=%" PRIu64
                        " g_last_decommit_bytes=%" PRIu64
                        " g_decommit_total_bytes=%" PRIu64
                        " g_last_flush_ns=%" PRIu64
                        " g_last_flush_mono_ns=%" PRIu64
                        " g_first_retrans_ns=%" PRIu64
                        " g_commit_fail=%" PRIu64 " g_decommit_fail=%" PRIu64
                        " g_cur_region=%" PRIu64 " g_committed_regions=%" PRIu64
                        " g_total_regions=%" PRIu64
                        " g_avail_phys_bytes=%" PRIu64
                        " g_avail_commit_bytes=%" PRIu64
                        " g_pressure_transitions=%" PRIu64 "\n",
                        FQCPU_V2_VERSION, pid_dw, fqcpu_v2_run_id,
                        global_seq, ts_unix_ns, ts_mono_ns,
                        active_cpus, total_cpus,
                        tcg_region_flush_reason_name(diag.last_flush_reason),
                        flush, invalid, diag.flush_seq,
                        tcg_region_flush_policy_name(diag.policy),
                        diag.pressure_active,
                        diag.flush_region_full, diag.flush_explicit,
                        diag.flush_remap, diag.flush_code_inval,
                        diag.flush_commit_oom, diag.flush_unknown,
                        diag.code_capacity_bytes,
                        diag.code_used_before_bytes,
                        diag.code_used_after_bytes,
                        diag.last_tbs_before_flush,
                        diag.committed_prefix_bytes,
                        diag.min_active_retain_bytes,
                        diag.retain_limit_bytes,
                        diag.last_decommitted_bytes,
                        diag.actual_decommitted_bytes_total,
                        diag.last_flush_duration_ns,
                        diag.last_flush_mono_ns,
                        diag.last_first_retrans_ns,
                        diag.commit_fail_count, diag.decommit_fail_count,
                        diag.current_region_idx, diag.committed_regions,
                        diag.total_regions,
                        diag.last_avail_phys_bytes,
                        diag.last_avail_commit_bytes,
                        diag.pressure_transitions);
            }
        }
    }

    tcg_hotspot_maybe_dump(false);
    bql_lock();
    schedule_probe(p);
}

static void request_probe(void *opaque)
{
    FastQVMProfile *probe = opaque;
    CPUState *cpu = probe->cpu;

    /* 只请求活跃核退出当前执行链。pending 与定时器均由全局锁保护。 */
    if (!cpu->unplug && qatomic_read(&cpu->running)) {
        probe->pending = true;
        cpu_exit(cpu);
    } else {
        schedule_probe(probe);
    }
}
#endif

typedef struct MttcgForceRcuNotifier {
    Notifier notifier;
    CPUState *cpu;
} MttcgForceRcuNotifier;

static void do_nothing(CPUState *cpu, run_on_cpu_data d)
{
}

static void mttcg_force_rcu(Notifier *notify, void *data)
{
    CPUState *cpu = container_of(notify, MttcgForceRcuNotifier, notifier)->cpu;

    /*
     * Called with rcu_registry_lock held, using async_run_on_cpu() ensures
     * that there are no deadlocks.
     */
    async_run_on_cpu(cpu, do_nothing, RUN_ON_CPU_NULL);
}

/*
 * In the multi-threaded case each vCPU has its own thread. The TLS
 * variable current_cpu can be used deep in the code to find the
 * current CPUState for a given thread.
 */

static void *mttcg_cpu_thread_fn(void *arg)
{
    MttcgForceRcuNotifier force_rcu;
    CPUState *cpu = arg;

    assert(tcg_enabled());
    assert(!icount_enabled());

    rcu_register_thread();
    force_rcu.notifier.notify = mttcg_force_rcu;
    force_rcu.cpu = cpu;
    rcu_add_force_rcu_notifier(&force_rcu.notifier);
    tcg_register_thread();

    bql_lock();
    qemu_thread_get_self(cpu->thread);

    cpu->thread_id = qemu_get_thread_id();
    cpu->neg.can_do_io = true;
    current_cpu = cpu;
    cpu_thread_signal_created(cpu);
    qemu_guest_random_seed_thread_part2(cpu->random_seed);

#ifdef _WIN32
    FastQVMProfile probe = { .cpu = cpu };
    FastQVMProfileV2 probe_v2 = { 0 };
    if (cpu->cc->get_pc && !g_strcmp0(g_getenv("FASTQVM_CPU_PROFILE"), "1")) {
        fqcpu_v2_init_once__bql();
        fastqvm_profile = &probe;
        probe.timer = timer_new_ms(QEMU_CLOCK_REALTIME, request_probe, &probe);
        schedule_probe(&probe);
    }
#endif

    do {
        qemu_process_cpu_events(cpu);

        if (cpu_can_run(cpu)) {
            int r;
            bql_unlock();
            r = tcg_cpu_exec(cpu);
            bql_lock();
            switch (r) {
            case EXCP_DEBUG:
                cpu_handle_guest_debug(cpu);
                break;
            case EXCP_HALTED:
                /*
                 * Usually cpu->halted is set, but may have already been
                 * reset by another thread by the time we arrive here.
                 */
                break;
            case EXCP_ATOMIC:
                bql_unlock();
                cpu_exec_step_atomic(cpu);
                bql_lock();
            default:
                /* Ignore everything else? */
                break;
            }
#ifdef _WIN32
            if (unlikely(probe.pending) && !cpu->unplug) {
                sample_vcpu(&probe, &probe_v2);
            }
#endif
        }
    } while (!cpu->unplug || cpu_can_run(cpu));

#ifdef _WIN32
    timer_free(probe.timer);
    fastqvm_profile = NULL;
#endif
    tcg_cpu_destroy(cpu);
    bql_unlock();
    rcu_remove_force_rcu_notifier(&force_rcu.notifier);
    rcu_unregister_thread();
    return NULL;
}

void mttcg_start_vcpu_thread(CPUState *cpu)
{
    char thread_name[VCPU_THREAD_NAME_SIZE];

    assert(tcg_enabled());
    tcg_cpu_init_cflags(cpu, current_machine->smp.max_cpus > 1);

    /* create a thread per vCPU with TCG (MTTCG) */
    snprintf(thread_name, VCPU_THREAD_NAME_SIZE, "CPU %d/TCG",
             cpu->cpu_index);

    qemu_thread_create(cpu->thread, thread_name, mttcg_cpu_thread_fn,
                       cpu, QEMU_THREAD_JOINABLE);
}
