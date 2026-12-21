/*
 * Pure ring-buffer clear planning helpers for DirectSound output.
 *
 * Zero QEMU / DirectSound / Windows dependencies so the ring arithmetic
 * can be compiled and unit-tested standalone with any C99/C11 compiler.
 */

#ifndef DSOUNDAUDIO_RING_H
#define DSOUNDAUDIO_RING_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct DSoundRingState {
    uint32_t buffer_size;
    uint32_t bytes_per_frame;
    uint32_t clear_pos;
    bool need_full_clear;
} DSoundRingState;

typedef struct DSoundClearRange {
    uint32_t offset;
    uint32_t len;
} DSoundClearRange;

typedef struct DSoundClearPlan {
    DSoundClearRange seg[2];
    uint32_t seg_count;
    uint32_t total_bytes;
    uint32_t next_clear_pos;
    bool next_need_full_clear;
} DSoundClearPlan;

static inline uint32_t dsound_ring_dist(uint32_t dst, uint32_t src,
                                        uint32_t size)
{
    if (size == 0) {
        return 0;
    }
    dst %= size;
    src %= size;
    return (dst >= src) ? (dst - src) : (size - src + dst);
}

static inline void dsound_ring_init(DSoundRingState *st,
                                    uint32_t buffer_size,
                                    uint32_t bytes_per_frame,
                                    uint32_t clear_pos,
                                    bool need_full_clear)
{
    if (!st) {
        return;
    }
    st->buffer_size = buffer_size;
    st->bytes_per_frame = bytes_per_frame;
    st->clear_pos = buffer_size ? (clear_pos % buffer_size) : 0;
    st->need_full_clear = need_full_clear;
}

static inline void dsound_ring_fill_plan(DSoundClearPlan *plan,
                                         uint32_t start,
                                         uint32_t len,
                                         uint32_t size,
                                         uint32_t bpf,
                                         bool next_need_full_clear)
{
    uint32_t rem;
    uint32_t tail_room;

    if (!plan || size == 0 || bpf == 0 || len == 0) {
        return;
    }

    start %= size;
    if (len > size) {
        len = size;
    }

    rem = start % bpf;
    if (rem != 0) {
        uint32_t pad = bpf - rem;
        if (len <= pad) {
            return;
        }
        start = (uint32_t)(((uint64_t)start + pad) % size);
        len -= pad;
    }

    len -= len % bpf;
    if (len == 0) {
        return;
    }

    tail_room = size - start;
    if (len <= tail_room) {
        plan->seg[0].offset = start;
        plan->seg[0].len = len;
        plan->seg_count = 1;
        plan->total_bytes = len;
        plan->next_clear_pos = (uint32_t)(((uint64_t)start + len) % size);
        plan->next_need_full_clear = next_need_full_clear;
        return;
    }

    {
        uint32_t first_len = tail_room - (tail_room % bpf);
        uint32_t second_raw = len - tail_room;
        uint32_t second_len = second_raw - (second_raw % bpf);
        uint32_t idx = 0;

        if (first_len > 0) {
            plan->seg[idx].offset = start;
            plan->seg[idx].len = first_len;
            idx++;
        }
        if (second_len > 0) {
            plan->seg[idx].offset = 0;
            plan->seg[idx].len = second_len;
            idx++;
        }
        if (idx == 0) {
            return;
        }

        plan->seg_count = idx;
        plan->total_bytes = first_len + second_len;
        plan->next_clear_pos =
            (uint32_t)(((uint64_t)plan->seg[idx - 1].offset +
                        plan->seg[idx - 1].len) % size);
        plan->next_need_full_clear = next_need_full_clear;
    }
}

/*
 * Compute safe, frame-aligned clear segments for a circular playback buffer.
 *
 * Protected regions that are never cleared:
 *   1. Hardware in-flight guard window: [play_pos, write_pos)
 *   2. Queued live audio ahead of write_pos: [write_pos, write_pos + live_bytes)
 *
 * Therefore only bytes strictly inside [write_pos + live_bytes, play_pos)
 * (shrunk inward to frame boundaries) can ever appear in the returned plan.
 */
static inline DSoundClearPlan dsound_ring_compute_clear(
    const DSoundRingState *st,
    uint32_t play_pos,
    uint32_t write_pos,
    uint32_t live_bytes)
{
    DSoundClearPlan plan;
    uint32_t size;
    uint32_t bpf;
    uint32_t ppos;
    uint32_t wpos;
    uint32_t cpos;
    uint32_t safe;
    uint32_t live_clamped;
    uint32_t avail_safe;
    uint32_t safe_start;
    uint32_t s_start;
    uint32_t s_len;
    uint32_t rem;
    uint32_t s_end;

    plan.seg[0].offset = 0;
    plan.seg[0].len = 0;
    plan.seg[1].offset = 0;
    plan.seg[1].len = 0;
    plan.seg_count = 0;
    plan.total_bytes = 0;
    plan.next_clear_pos = 0;
    plan.next_need_full_clear = false;

    if (!st || st->buffer_size == 0 || st->bytes_per_frame == 0 ||
        st->buffer_size < st->bytes_per_frame) {
        if (st) {
            plan.next_need_full_clear = st->need_full_clear;
        }
        return plan;
    }

    size = st->buffer_size;
    bpf = st->bytes_per_frame;
    ppos = play_pos % size;
    wpos = write_pos % size;
    cpos = st->clear_pos % size;

    plan.next_clear_pos = cpos;
    plan.next_need_full_clear = st->need_full_clear;

    safe = dsound_ring_dist(ppos, wpos, size);
    if (safe == 0) {
        return plan;
    }

    live_clamped = (live_bytes < safe) ? live_bytes : safe;
    avail_safe = safe - live_clamped;
    if (avail_safe < bpf) {
        return plan;
    }

    safe_start = (uint32_t)(((uint64_t)wpos + live_clamped) % size);
    s_start = safe_start;
    s_len = avail_safe;

    rem = s_start % bpf;
    if (rem != 0) {
        uint32_t pad = bpf - rem;
        if (s_len <= pad) {
            return plan;
        }
        s_start = (uint32_t)(((uint64_t)s_start + pad) % size);
        s_len -= pad;
    }
    s_len -= s_len % bpf;
    if (s_len == 0) {
        return plan;
    }

    if (st->need_full_clear) {
        dsound_ring_fill_plan(&plan, s_start, s_len, size, bpf, false);
        return plan;
    }

    s_end = (uint32_t)(((uint64_t)s_start + s_len) % size);
    {
        uint32_t c_rel = dsound_ring_dist(cpos, s_start, size);

        if (c_rel == s_len) {
            /* Already caught up to s_end. */
            return plan;
        }

        if (c_rel < s_len) {
            /* Incremental catch-up inside [s_start, s_end). */
            uint32_t want_len = s_len - c_rel;
            dsound_ring_fill_plan(&plan, cpos, want_len, size, bpf, false);
            return plan;
        }

        /*
         * cpos lies outside [s_start, s_end), i.e. inside (s_end, s_start).
         * If cpos is within the unaligned tail [s_end, ppos], play_pos has not
         * advanced by a full frame since clear_pos, so do nothing.
         */
        {
            uint32_t tail_to_ppos = dsound_ring_dist(ppos, s_end, size);
            uint32_t c_from_end = dsound_ring_dist(cpos, s_end, size);
            if (c_from_end <= tail_to_ppos) {
                return plan;
            }
        }

        /*
         * clear_pos fell behind safe_start (e.g. after a transient lock fail):
         * clear only the safe already-played slice [s_start, s_end).
         */
        dsound_ring_fill_plan(&plan, s_start, s_len, size, bpf, false);
        return plan;
    }
}

/*
 * Update pending clear state when new audio is written to [write_off, +write_len).
 *
 * - If a full clear was pending (e.g. after safe == 0 or buffer lost), advance
 *   clear_pos past the freshly written region and drop need_full_clear so the
 *   newly written samples are protected and only the remaining tail is cleared.
 * - If clear_pos falls inside [write_off, write_off + write_len), advance
 *   clear_pos to write_end to shrink the pending clear range past new samples.
 */
static inline void dsound_ring_on_write(DSoundRingState *st,
                                        uint32_t write_off,
                                        uint32_t write_len)
{
    uint32_t size;
    uint32_t off;
    uint32_t cpos;
    uint32_t write_end;

    if (!st || st->buffer_size == 0 || write_len == 0) {
        return;
    }

    size = st->buffer_size;
    off = write_off % size;
    cpos = st->clear_pos % size;

    if (write_len >= size) {
        st->clear_pos = off;
        st->need_full_clear = false;
        return;
    }

    write_end = (uint32_t)(((uint64_t)off + write_len) % size);

    if (st->need_full_clear) {
        st->clear_pos = write_end;
        st->need_full_clear = false;
        return;
    }

    if (dsound_ring_dist(cpos, off, size) < write_len) {
        st->clear_pos = write_end;
    }
}

/*
 * Advance clear_pos after a partial or failed clear operation.
 *
 * - cleared_bytes == 0: preserves clear_pos and need_full_clear unchanged.
 * - cleared_bytes >= buffer_size: full ring cleared, clears need_full_clear.
 * - 0 < cleared_bytes < buffer_size: advances clear_pos by frame-aligned
 *   cleared bytes and preserves any remaining need_full_clear / pending tail.
 */
static inline void dsound_ring_on_partial_clear(DSoundRingState *st,
                                                uint32_t cleared_bytes)
{
    uint32_t size;
    uint32_t bpf;
    uint32_t aligned;

    if (!st || st->buffer_size == 0 || cleared_bytes == 0) {
        return;
    }

    size = st->buffer_size;
    bpf = st->bytes_per_frame;
    aligned = bpf ? (cleared_bytes - (cleared_bytes % bpf)) : cleared_bytes;
    if (aligned == 0) {
        return;
    }

    st->clear_pos = (uint32_t)(((uint64_t)(st->clear_pos % size) + aligned) % size);
    if (aligned >= size) {
        st->need_full_clear = false;
    }
}

#endif /* DSOUNDAUDIO_RING_H */
