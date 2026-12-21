/*
 * QEMU TCG Multi Threaded vCPUs implementation
 *
 * Copyright 2021 SUSE LLC
 *
 * This work is licensed under the terms of the GNU GPL, version 2 or later.
 * See the COPYING file in the top-level directory.
 */

#ifndef TCG_ACCEL_OPS_MTTCG_H
#define TCG_ACCEL_OPS_MTTCG_H

/* start an mttcg vCPU thread */
void mttcg_start_vcpu_thread(CPUState *cpu);

#ifdef _WIN32
typedef struct FastQVMProfile {
    CPUState *cpu;
    QEMUTimer *timer;
    bool pending;
    uint64_t translations;
    uint64_t translate_ns;
    uint64_t code_bytes;
    uint64_t duplicates;
    uint64_t rebuilt;
    uint64_t temporary;
} FastQVMProfile;

extern __thread FastQVMProfile *fastqvm_profile;
#endif

#endif /* TCG_ACCEL_OPS_MTTCG_H */
