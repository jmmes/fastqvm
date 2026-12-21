/* SPDX-License-Identifier: Apache-2.0
 * Event-driven Apple-PV and VirtIO scanout into the versioned Sinapis frame bus.
 * GPU readback and pixel conversion run together on the render worker.
 */
#include "qemu/osdep.h"
#include <stdatomic.h>
#include "qemu/error-report.h"
#include "qemu/timer.h"
#include "qapi/error.h"
#include "qapi/qapi-commands-ui.h"
#include "qapi/qapi-events-ui.h"
#include "ui/sinapis-display.h"
#ifdef CONFIG_PIXMAN
#include "ui/console.h"
#endif
#include "ui/sinapis_frames.h"
#include "sinapis-pixels.h"
#ifdef _WIN32
#include "qemu/main-loop.h"
#include <io.h>
#include <windows.h>
#include "sinapis-d3d11.h"
#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x2
#endif
#else
#include <sys/mman.h>
#endif

#define DISPLAY_LIMIT 16
#define SINAPIS_TIMING_BUF_BYTES 65536u
#define SINAPIS_TIMING_FLUSH_INTERVAL_NS (500 * 1000 * 1000LL)

typedef struct SinapisDisplay {
    void *opaque;
    SinapisDisplayRequest request;
    QEMUTimer *timer;
#ifdef _WIN32
    HANDLE wake_timer;
    int64_t armed_ns;
#endif
    uint32_t width, height, fps;
    int64_t next_ns;
    bool waiting_for_slot;
    SinapisPublishReason last_begin_reason;
    SinapisFrameWrite *binding;
} SinapisDisplay;
/* At most one AppleGFX render per binding. Unbind drops the owner reference;
 * a pending job retains the mapped file until its completion BH. Both
 * references and the pending slot are managed on the main loop. */
struct SinapisFrameWrite {
    struct sinapis_frames *frames;
    size_t bytes, slot_bytes;
    uint32_t width, height, scale, out_width, out_height, stride;
    int refs, slot, previous;
    uint32_t preferred_slots;
    unsigned first, end, left, right;
    uint64_t bind_gen;
    uint64_t generation;
    bool pending_invalidate;
    uint64_t *row_versions;
    uint8_t *scratch;
#ifdef _WIN32
    SinapisD3D11 *shared;
#endif
    SinapisDisplayTiming timing;
};

static SinapisDisplay displays[DISPLAY_LIMIT];
static uint64_t next_bind_gen;

/* Bounded timing output buffer (C10). Zero initialization and zero syscalls
 * when SINAPIS_DISPLAY_TIMING != 1. */
static GMutex timing_lock;
static char timing_buf[SINAPIS_TIMING_BUF_BYTES];
static size_t timing_used;
static FILE *timing_fp;
static bool timing_opened;
static bool timing_header_written;
static bool timing_atexit_registered;
static int64_t timing_last_flush_ns;
static const char *timing_pending_header;
static size_t timing_pending_header_len;
static _Atomic uint64_t timing_write_errs;

bool sinapis_display_timing_enabled(void)
{
    static int cached = -1;
    int v = qatomic_read(&cached);
    if (G_UNLIKELY(v < 0)) {
        v = g_strcmp0(g_getenv("SINAPIS_DISPLAY_TIMING"), "1") == 0 ? 1 : 0;
        qatomic_set(&cached, v);
    }
    return v != 0;
}

static void timing_flush_locked(bool force_fflush, bool close_file)
{
    if (!timing_opened) {
        timing_opened = true;
        const char *path = g_getenv("SINAPIS_DISPLAY_TIMING_FILE");
        timing_fp = (path && *path) ? fopen(path, "w") : stderr;
        if (!timing_fp) {
            atomic_fetch_add_explicit(&timing_write_errs, 1, memory_order_relaxed);
            timing_used = 0;
            return;
        }
        if (timing_pending_header && timing_pending_header_len && !timing_header_written) {
            if (fwrite(timing_pending_header, 1, timing_pending_header_len,
                       timing_fp) != timing_pending_header_len) {
                atomic_fetch_add_explicit(&timing_write_errs, 1, memory_order_relaxed);
            }
            timing_header_written = true;
        }
    }
    if (timing_used > 0) {
        if (!timing_fp || fwrite(timing_buf, 1, timing_used, timing_fp) != timing_used) {
            atomic_fetch_add_explicit(&timing_write_errs, 1, memory_order_relaxed);
        }
        timing_used = 0;
    }
    if (timing_fp && (force_fflush || close_file || timing_fp == stderr)) {
        if (fflush(timing_fp) != 0) {
            atomic_fetch_add_explicit(&timing_write_errs, 1, memory_order_relaxed);
        }
    }
    if (close_file && timing_fp && timing_fp != stderr) {
        if (fclose(timing_fp) != 0) {
            atomic_fetch_add_explicit(&timing_write_errs, 1, memory_order_relaxed);
        }
        timing_fp = NULL;
    }
    timing_last_flush_ns = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
}

static void sinapis_display_timing_atexit(void)
{
    g_mutex_lock(&timing_lock);
    if (timing_used > 0 || timing_opened) {
        timing_flush_locked(true, true);
    }
    g_mutex_unlock(&timing_lock);
}

void sinapis_display_timing_init_header(const char *header, size_t len)
{
    if (!header || !len || !sinapis_display_timing_enabled()) {
        return;
    }
    g_mutex_lock(&timing_lock);
    if (!timing_pending_header) {
        timing_pending_header = header;
        timing_pending_header_len = len;
    }
    g_mutex_unlock(&timing_lock);
}

void sinapis_display_timing_write(const char *line, size_t len, bool force_flush)
{
    if (!line || !len || !sinapis_display_timing_enabled()) {
        return;
    }
    g_mutex_lock(&timing_lock);
    if (G_UNLIKELY(!timing_atexit_registered)) {
        atexit(sinapis_display_timing_atexit);
        timing_atexit_registered = true;
    }
    if (len > SINAPIS_TIMING_BUF_BYTES) {
        timing_flush_locked(false, false);
        if (!timing_fp || fwrite(line, 1, len, timing_fp) != len) {
            atomic_fetch_add_explicit(&timing_write_errs, 1, memory_order_relaxed);
        } else if (force_flush && fflush(timing_fp) != 0) {
            atomic_fetch_add_explicit(&timing_write_errs, 1, memory_order_relaxed);
        }
        g_mutex_unlock(&timing_lock);
        return;
    }
    if (timing_used + len > SINAPIS_TIMING_BUF_BYTES) {
        timing_flush_locked(false, false);
    }
    memcpy(timing_buf + timing_used, line, len);
    timing_used += len;
    if (force_flush) {
        timing_flush_locked(true, false);
    } else if (timing_used >= 8192) {
        int64_t now = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
        if (!timing_last_flush_ns ||
            now - timing_last_flush_ns >= SINAPIS_TIMING_FLUSH_INTERVAL_NS) {
            timing_flush_locked(false, false);
        }
    }
    g_mutex_unlock(&timing_lock);
}

void sinapis_display_timing_flush(void)
{
    if (!sinapis_display_timing_enabled()) {
        return;
    }
    g_mutex_lock(&timing_lock);
    if (timing_used > 0 || timing_opened) {
        timing_flush_locked(true, false);
    }
    g_mutex_unlock(&timing_lock);
}

uint64_t sinapis_display_timing_write_errors(void)
{
    return atomic_load_explicit(&timing_write_errs, memory_order_relaxed);
}

bool sinapis_display_last_timing(const SinapisFrameWrite *w, SinapisDisplayTiming *out)
{
    if (!w || !out) {
        return false;
    }
    *out = w->timing;
    return true;
}

SinapisPublishReason sinapis_display_last_begin_reason(int id)
{
    if (id < 0 || id >= DISPLAY_LIMIT) {
        return SINAPIS_PUB_UNWATCHED;
    }
    return displays[id].last_begin_reason;
}

static bool sinapis_packed_readback_enabled(void)
{
    static int cached = -1;
    int v = qatomic_read(&cached);
    if (G_UNLIKELY(v < 0)) {
        v = g_strcmp0(g_getenv("SINAPIS_PACKED_READBACK"), "1") == 0 ? 1 : 0;
        qatomic_set(&cached, v);
    }
    return v != 0;
}

static SinapisDisplay *selected(uint32_t id, Error **errp)
{
    if (id >= DISPLAY_LIMIT || !displays[id].request) {
        error_setg(errp, "Sinapis display %u is unavailable", id);
        return NULL;
    }
    return &displays[id];
}

static void request_frame(void *opaque)
{
    SinapisDisplay *d = opaque;
    if (d->binding && d->request &&
        atomic_load_explicit(&d->binding->frames->subscribers, memory_order_acquire)) {
        d->request(d->opaque);
    }
}

static void binding_unref(SinapisFrameWrite *w)
{
    if (w && --w->refs == 0) {
#ifdef _WIN32
        sinapis_d3d11_retire(w->shared);
        UnmapViewOfFile(w->frames);
#else
        munmap(w->frames, w->bytes);
#endif
        g_free(w->row_versions);
        g_free(w->scratch);
        g_free(w);
    }
}

static void schedule_frame(SinapisDisplay *d, int64_t deadline, int64_t now)
{
    /* 连续提交不能推迟已排队的最后一帧。QEMU 定时器负责派发。 */
    timer_mod_anticipate_ns(d->timer, deadline);
#ifdef _WIN32
    deadline = timer_expire_time_ns(d->timer);
    if (d->wake_timer && deadline > now && d->armed_ns != deadline) {
        LARGE_INTEGER due;
        due.QuadPart = -((deadline - now + 99) / 100);
        if (SetWaitableTimerEx(d->wake_timer, &due, 0, NULL, NULL, NULL, 0)) {
            d->armed_ns = deadline;
        }
    }
#endif
}

#ifdef _WIN32
static void wake_main_loop(void *opaque)
{
    SinapisDisplay *d = opaque;
    d->armed_ns = 0;
    /* 仅在 Windows 提前唤醒时补足余量，已取消的定时器不能触发新读回。 */
    if (d->binding && timer_pending(d->timer)) {
        int64_t now = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
        int64_t deadline = timer_expire_time_ns(d->timer);
        if (now < deadline) {
            schedule_frame(d, deadline, now);
        }
    }
}
#endif

static void unbind(SinapisDisplay *d)
{
    if (d->timer) {
        timer_del(d->timer);
    }
#ifdef _WIN32
    if (d->wake_timer) {
        qemu_del_wait_object(d->wake_timer, wake_main_loop, d);
        CloseHandle(d->wake_timer);
        d->wake_timer = NULL;
        d->armed_ns = 0;
    }
    if (d->binding && d->binding->shared) {
        sinapis_d3d11_cancel(d->binding->shared);
    }
#endif
    binding_unref(d->binding);
    d->binding = NULL;
    d->waiting_for_slot = false;
    d->next_ns = 0;
    d->last_begin_reason = SINAPIS_PUB_UNWATCHED;
}

int sinapis_display_register(void *opaque, SinapisDisplayRequest request)
{
    for (int id = 0; id < DISPLAY_LIMIT; id++) {
        SinapisDisplay *d = &displays[id];
        if (!d->request) {
            d->opaque = opaque;
            d->request = request;
            d->timer = timer_new_ns(QEMU_CLOCK_REALTIME, request_frame, d);
            d->last_begin_reason = SINAPIS_PUB_UNWATCHED;
            return id;
        }
    }
    return -1;
}

void sinapis_display_unregister(int id)
{
    if (id < 0 || id >= DISPLAY_LIMIT) {
        return;
    }
    SinapisDisplay *d = &displays[id];
    if (!d->request) {
        return;
    }
    unbind(d);
    timer_free(d->timer);
    memset(d, 0, sizeof(*d));
    if (G_UNLIKELY(sinapis_display_timing_enabled())) {
        sinapis_display_timing_flush();
    }
}

void sinapis_display_mode(int id, uint32_t width, uint32_t height)
{
    if (id < 0 || id >= DISPLAY_LIMIT) {
        return;
    }
    SinapisDisplay *d = &displays[id];
    if (!d->request) {
        return;
    }
    if (d->width == width && d->height == height) {
        return;
    }
    unbind(d);
    d->width = width;
    d->height = height;
    qapi_event_send_sinapis_display_mode(id, width, height);
}

void sinapis_display_invalidate(int id)
{
    if (id < 0 || id >= DISPLAY_LIMIT || !displays[id].binding) {
        return;
    }
    SinapisDisplay *display = &displays[id];
    SinapisFrameWrite *w = display->binding;
    if (w->slot < 0) {
        w->previous = -1;
        w->pending_invalidate = false;
        memset(w->row_versions, 0,
               (size_t)SINAPIS_FRAME_SLOTS * w->out_height * sizeof(*w->row_versions));
#ifdef _WIN32
        if (w->shared) {
            sinapis_d3d11_invalidate_all(w->shared);
        }
#endif
    } else {
        /* Defer until finish completes so in-flight worker state stays intact. */
        w->pending_invalidate = true;
    }
    display->waiting_for_slot = false;
    display->next_ns = 0;
    timer_del(display->timer);
}

bool sinapis_display_watched(int id)
{
    return id >= 0 && id < DISPLAY_LIMIT && displays[id].binding != NULL &&
           atomic_load_explicit(&displays[id].binding->frames->subscribers, memory_order_acquire);
}

SinapisFrameWrite *sinapis_display_begin(int id, uint32_t width, uint32_t height)
{
    if (id < 0 || id >= DISPLAY_LIMIT) {
        return NULL;
    }
    SinapisDisplay *d = &displays[id];
    if (!sinapis_display_watched(id)) {
        d->last_begin_reason = SINAPIS_PUB_UNWATCHED;
        return NULL;
    }
    SinapisFrameWrite *w = d->binding;
    if (width != w->width || height != w->height) {
        d->last_begin_reason = SINAPIS_PUB_STALE_GEN;
        return NULL;
    }
    if (w->slot >= 0) {
        d->last_begin_reason = SINAPIS_PUB_LEASE_FULL;
        return NULL;
    }
    int64_t now = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    if (now < d->next_ns) {
        d->last_begin_reason = SINAPIS_PUB_LEASE_FULL;
        schedule_frame(d, d->next_ns, now);
        return NULL;
    }
    int64_t period = 1000000000 / d->fps;
    w->slot = sinapis_frame_begin_preferred(w->frames, w->preferred_slots);
    if (w->slot < 0) {
        if (!atomic_load_explicit(&w->frames->subscribers, memory_order_acquire)) {
            d->waiting_for_slot = false;
            d->last_begin_reason = SINAPIS_PUB_UNWATCHED;
            return NULL;
        }
        /* 首次满槽尽早补交，持续背压时恢复帧周期，避免高频唤醒。 */
        int64_t delay = d->waiting_for_slot ? period : period / 4;
        d->waiting_for_slot = true;
        d->last_begin_reason = SINAPIS_PUB_LEASE_FULL;
        schedule_frame(d, now + delay, now);
        return NULL;
    }
    d->waiting_for_slot = false;
    d->last_begin_reason = SINAPIS_PUB_NONE;
    /* Retain phase across late callbacks, skip missed ticks, and re-anchor
     * after a long stall. Never issue a burst of catch-up requests. */
    if (!d->next_ns || now - d->next_ns > 2 * period) {
        d->next_ns = now + period;
    } else {
        d->next_ns += ((now - d->next_ns) / period + 1) * period;
    }
    timer_del(d->timer);
    w->refs++;
    w->generation++;
    w->first = w->out_height;
    w->end = 0;
    w->timing = (SinapisDisplayTiming){ 0 };
    return w;
}

static uint8_t *slot_pixels(SinapisFrameWrite *w, int slot)
{
    /* Only the bind-time validated layout may address the mapping. */
    return (uint8_t *)w->frames + SINAPIS_FRAME_HEADER_BYTES + (size_t)slot * w->slot_bytes;
}

uint8_t *sinapis_display_readback(SinapisFrameWrite *w, size_t *stride)
{
    if (!w || !stride || w->scale != 1 || w->slot < 0 ||
        (unsigned)w->slot >= SINAPIS_FRAME_SLOTS) {
        return NULL;
    }
    if (!w->out_width || !w->out_height ||
        w->out_width > 8192 || w->out_height > 8192) {
        return NULL;
    }
    size_t packed_stride = (size_t)w->out_width * 4;
    if ((size_t)w->stride < packed_stride ||
        (size_t)w->stride > SIZE_MAX / w->out_height ||
        (size_t)w->stride * w->out_height > w->slot_bytes) {
        return NULL;
    }
    /* When F7 row stride is padded (e.g. 3200 != 786*4=3144), metal2vulkan
     * takes the unpacked fallback and allocates a temporary 5.36 MiB buffer
     * per frame. Returning NULL lets apple-gfx reuse its packed readback
     * buffer (stride == width*4) and convert_bgra skips unchanged rows. */
    if (sinapis_packed_readback_enabled() && w->stride != packed_stride) {
        return NULL;
    }
    /* A failed readback can leave any subset of the old rows overwritten. */
    memset(w->row_versions + (size_t)w->slot * w->out_height, 0,
           (size_t)w->out_height * sizeof(*w->row_versions));
    *stride = w->stride;
    return slot_pixels(w, w->slot);
}

static void convert_bgra(SinapisFrameWrite *w, const uint8_t *pixels, size_t stride)
{
    if (!w || !pixels || w->slot < 0 || (unsigned)w->slot >= SINAPIS_FRAME_SLOTS ||
        !w->out_width || !w->out_height) {
        return;
    }
    uint8_t *out = slot_pixels(w, w->slot);
    uint8_t *previous = w->previous >= 0 ? slot_pixels(w, w->previous) : NULL;
    uint64_t *versions = w->row_versions + (size_t)w->slot * w->out_height;
    size_t row_bytes = (size_t)w->out_width * 4;
    if (pixels == out) {
        if (stride != w->stride) {
            return;
        }
        unsigned first = 0, end = w->out_height;
        unsigned normalize = 0;
        if (previous) {
            /* The last publication is opaque. Byte-identical rows need
             * neither an RGB comparison nor another write to the slot. */
            while (first < end && !memcmp(out + (size_t)first * stride,
                                          previous + (size_t)first * stride, row_bytes)) {
                first++;
            }
            normalize = first;
            while (first < end && same_rgb(out + (size_t)first * stride,
                                           previous + (size_t)first * stride, w->out_width)) {
                first++;
            }
            if (first == end) {
                return;
            }
            while (end > first + 1 && !memcmp(out + (size_t)(end - 1) * stride,
                                               previous + (size_t)(end - 1) * stride, row_bytes)) {
                end--;
            }
            /* A visible change is certain now. Repair alpha-only rows
             * while still in cache, keeping them out of the dirty bounds. */
            while (end > first + 1 && same_rgb(out + (size_t)(end - 1) * stride,
                                               previous + (size_t)(end - 1) * stride, w->out_width)) {
                end--;
                uint8_t *row = out + (size_t)end * stride;
                opaque_row(row, row, w->out_width);
            }
        }
        for (unsigned y = normalize; y < end; y++) {
            uint8_t *row = out + (size_t)y * stride;
            opaque_row(row, row, w->out_width);
        }
        for (unsigned y = 0; y < w->out_height; y++) {
            versions[y] = w->generation;
        }
        w->first = first;
        w->end = end;
        return;
    }
    if (stride < (size_t)w->width * 4) {
        return;
    }
    for (unsigned y = 0; y < w->out_height; y++) {
        const uint8_t *row = pixels + (size_t)y * w->scale * stride;
        uint8_t *dst = out + (size_t)y * w->stride;
        const uint8_t *last = previous ? previous + (size_t)y * w->stride : NULL;
        bool same;
        if (w->scale == 1) {
            same = last && same_rgb(row, last, w->width);
            if (!same) {
                opaque_row(dst, row, w->width);
            }
        } else {
            unsigned ny = MIN(w->scale, w->height - y * w->scale);
            box_row(w->scratch, row, stride, w->width, ny, w->scale);
            same = last && !memcmp(w->scratch, last, row_bytes);
            if (!same) {
                memcpy(dst, w->scratch, row_bytes);
            }
        }
        if (same) {
            uint64_t version = w->row_versions[(size_t)w->previous * w->out_height + y];
            if (versions[y] != version) {
                memcpy(dst, last, row_bytes);
                versions[y] = version;
            }
        } else {
            versions[y] = w->generation;
            w->first = MIN(w->first, y);
            w->end = y + 1;
        }
    }
}

/* Both images now have opaque alpha. Only compare columns outside the
 * current bounds; a full-width change stops the search immediately. */
static void bound_columns(SinapisFrameWrite *w)
{
    unsigned width = w->out_width;
    if (w->previous < 0) {
        w->left = 0;
        w->right = width;
        return;
    }
    const uint8_t *out = slot_pixels(w, w->slot);
    const uint8_t *last = slot_pixels(w, w->previous);
    unsigned left = width, right = 0;
    for (unsigned y = w->first; y < w->end && (left || right < width); y++) {
        const uint8_t *a = out + (size_t)y * w->stride;
        const uint8_t *b = last + (size_t)y * w->stride;
        if (left && memcmp(a, b, (size_t)4 * left)) {
            unsigned x = 0;
            while (x < left && load_pixel(a + (size_t)x * 4) == load_pixel(b + (size_t)x * 4)) {
                x++;
            }
            left = x;
        }
        if (right < width && memcmp(a + (size_t)4 * right, b + (size_t)4 * right,
                                    (size_t)4 * (width - right))) {
            unsigned x = width;
            while (x > right && load_pixel(a + (size_t)(x - 1) * 4) == load_pixel(b + (size_t)(x - 1) * 4)) {
                x--;
            }
            right = x;
        }
    }
    w->left = left;
    w->right = right;
}

void sinapis_display_convert(SinapisFrameWrite *w, const uint8_t *pixels, size_t stride)
{
    bool timed = w && G_UNLIKELY(sinapis_display_timing_enabled());
    int64_t t0 = timed ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;
    if (timed) {
        w->timing = (SinapisDisplayTiming){ 0 };
    }
    convert_bgra(w, pixels, stride);
    int64_t t1 = timed ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;
    if (timed) {
        w->timing.convert_ns = t1 - t0;
    }
    if (!w || !w->end) {
#ifdef _WIN32
        if (timed && w && w->shared) {
            SinapisD3D11 *d = w->shared;
            w->timing.d3d11_state = sinapis_d3d11_state(d);
            w->timing.d3d11_device_ns = atomic_load_explicit(&d->init_device_ns, memory_order_relaxed);
            w->timing.d3d11_tex_ns = atomic_load_explicit(&d->create_tex_ns, memory_order_relaxed);
        }
#endif
        return;
    }
    bound_columns(w);
    int64_t t2 = timed ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;
    if (timed) {
        w->timing.bound_ns = t2 - t1;
        w->timing.dirty_w = w->right > w->left ? w->right - w->left : 0;
        w->timing.dirty_h = w->end > w->first ? w->end - w->first : 0;
    }
#ifdef _WIN32
    if (!w->shared) {
        return;
    }
    SinapisD3D11 *d = w->shared;
    int st = sinapis_d3d11_state(d);
    if (st == SINAPIS_D3D11_IDLE && d->sync_init) {
        /* Explicit fallback (SINAPIS_D3D11_SYNC_INIT=1): synchronous init. */
        sinapis_d3d11_prepare_sync(d);
        st = sinapis_d3d11_state(d);
    }
    /* Always track dirty bounds across all slots, even while async prepare is
     * still in flight and this frame delivers immediately via CPU shared mem. */
    sinapis_d3d11_damage(d, w->left, w->first, w->right, w->end);
    bool uploaded = false;
    int64_t tu0 = timed ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;
    if (st == SINAPIS_D3D11_READY && (unsigned)w->slot < d->texture_count) {
        /* F7 is single-producer. Unchanged and cancelled jobs advance generation
         * but not seq. Predict exactly the value sinapis_frame_commit will use. */
        uint64_t seq = atomic_load_explicit(&w->frames->seq, memory_order_relaxed) + 1;
        uint8_t *out = slot_pixels(w, w->slot);
        uploaded = sinapis_d3d11_upload(d, (unsigned)w->slot, seq, out, w->stride);
        if (uploaded) {
            w->frames->slots[w->slot].reserved2 = SINAPIS_FRAME_D3D11;
        }
        st = sinapis_d3d11_state(d);
    }
    if (timed) {
        int64_t now_ns = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
        w->timing.d3d11_ns = now_ns - t2;
        w->timing.d3d11_upload_ns = now_ns - tu0;
        w->timing.d3d11_device_ns = atomic_load_explicit(&d->init_device_ns, memory_order_relaxed);
        w->timing.d3d11_tex_ns = atomic_load_explicit(&d->create_tex_ns, memory_order_relaxed);
        w->timing.d3d11_state = st;
        w->timing.d3d11_ok = uploaded;
    }
#endif
}

uint64_t sinapis_display_finish_ex(int id, SinapisFrameWrite *w, bool present,
                                   SinapisDisplayTiming *timing_out)
{
    if (!w) {
        if (timing_out) {
            memset(timing_out, 0, sizeof(*timing_out));
            timing_out->pub_reason = present ? sinapis_display_last_begin_reason(id)
                                             : SINAPIS_PUB_CANCELLED;
        }
        return 0;
    }
    bool timed = G_UNLIKELY(sinapis_display_timing_enabled());
    int64_t t0 = timed ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;
    struct sinapis_frames *f = w->frames;
    int slot = w->slot;
    uint64_t published_seq = 0;
    SinapisPublishReason reason = SINAPIS_PUB_NONE;

    if (!present) {
        reason = SINAPIS_PUB_CANCELLED;
    } else if (id < 0 || id >= DISPLAY_LIMIT || displays[id].binding != w) {
        reason = SINAPIS_PUB_STALE_GEN;
    } else if (!sinapis_display_watched(id)) {
        reason = SINAPIS_PUB_UNWATCHED;
    } else if (!w->end) {
        reason = SINAPIS_PUB_UNCHANGED;
    } else if (slot < 0 || (unsigned)slot >= SINAPIS_FRAME_SLOTS) {
        reason = SINAPIS_PUB_CANCELLED;
    } else {
        uint64_t now = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
        f->slots[slot].dirty_count = 1;
        f->slots[slot].dirty[0] = (struct sinapis_dirty_rect){
            w->left, w->first, w->right - w->left, w->end - w->first
        };
        sinapis_frame_commit(f, (unsigned)slot, now);
        published_seq = atomic_load_explicit(&f->seq, memory_order_acquire);
        w->previous = slot;
        qapi_event_send_sinapis_frame(id, published_seq, now);
        reason = SINAPIS_PUB_PUBLISHED;
    }

    if (published_seq == 0 && slot >= 0 && (unsigned)slot < SINAPIS_FRAME_SLOTS) {
        /* Conversion or readback may have partially overwritten this slot.
         * Reset row_versions on failure/cancel so stale rows are never reused. */
        if (!present) {
            memset(w->row_versions + (size_t)slot * w->out_height, 0,
                   (size_t)w->out_height * sizeof(*w->row_versions));
        }
#ifdef _WIN32
        if (w->shared && w->end) {
            /* The next dirty range is relative to the last publication,
             * not to the image already submitted by the cancelled job.
             * d->keys[slot] stays at the key actually passed to ReleaseSync
             * so the next AcquireSync succeeds without deadlock/timeout. */
            sinapis_d3d11_invalidate(w->shared, (unsigned)slot);
        }
#endif
        f->slots[slot].reserved2 = 0;
        f->slots[slot].seq = 0;
        atomic_store_explicit(&f->slots[slot].state, 0, memory_order_release);
    }

    if (w->pending_invalidate) {
        w->pending_invalidate = false;
        w->previous = -1;
        memset(w->row_versions, 0,
               (size_t)SINAPIS_FRAME_SLOTS * w->out_height * sizeof(*w->row_versions));
#ifdef _WIN32
        if (w->shared) {
            sinapis_d3d11_invalidate_all(w->shared);
        }
#endif
    }

    w->timing.pub_reason = reason;
    w->timing.published_seq = published_seq;
    if (timed) {
        w->timing.publish_wait_ns = qemu_clock_get_ns(QEMU_CLOCK_REALTIME) - t0;
    }
    if (timing_out) {
        *timing_out = w->timing;
    }
    w->slot = -1;
    binding_unref(w);
    return published_seq;
}

uint64_t sinapis_display_finish(int id, SinapisFrameWrite *w, bool present)
{
    return sinapis_display_finish_ex(id, w, present, NULL);
}

#ifdef CONFIG_PIXMAN
/* The software VirtIO GPU already owns a CPU surface. Borrow it only inside
 * the main-loop callback. Never retain a pointer across a surface switch. */
static DisplayChangeListener desktop_listener;

static void desktop_present(void *opaque)
{
    DisplayChangeListener *dcl = opaque;
    DisplaySurface *s = qemu_console_surface(dcl->con);
    if (!s || surface_is_placeholder(s)) {
        return;
    }
    int width = surface_width(s), height = surface_height(s);
    SinapisFrameWrite *w = sinapis_display_begin(0, width, height);
    if (!w) {
        return;
    }
    pixman_format_code_t format = surface_format(s);
    if (format == PIXMAN_x8r8g8b8 || format == PIXMAN_a8r8g8b8) {
        sinapis_display_convert(w, surface_data(s), surface_stride(s));
    } else {
        /* Convert unusual channel layouts directly into the leased slot at
         * 1:1. Box filtering needs at most four temporary source rows. */
        size_t pitch = 0;
        uint8_t *dst = sinapis_display_readback(w, &pitch);
        pixman_image_t *image = pixman_image_create_bits(PIXMAN_x8r8g8b8,
                                    width, dst ? height : w->scale, (uint32_t *)dst, pitch);
        if (!image) {
            sinapis_display_finish(0, w, false);
            return;
        }
        if (dst) {
            pixman_image_composite32(PIXMAN_OP_SRC, s->image, NULL, image,
                                     0, 0, 0, 0, 0, 0, width, height);
        } else {
            dst = slot_pixels(w, w->slot);
            pitch = w->stride;
            memset(w->row_versions + (size_t)w->slot * w->out_height, 0,
                   (size_t)w->out_height * sizeof(*w->row_versions));
            for (unsigned y = 0; y < w->out_height; y++) {
                unsigned src_y = y * w->scale;
                unsigned n = MIN(w->scale, w->height - src_y);
                pixman_image_composite32(PIXMAN_OP_SRC, s->image, NULL, image,
                                         0, src_y, 0, 0, 0, 0, width, n);
                box_row(dst + (size_t)y * pitch, (uint8_t *)pixman_image_get_data(image),
                        pixman_image_get_stride(image), width, n, w->scale);
            }
        }
        sinapis_display_convert(w, dst, pitch);
        pixman_image_unref(image);
    }
    sinapis_display_finish(0, w, true);
}

static void desktop_switch(DisplayChangeListener *dcl, DisplaySurface *s)
{
    bool active = s && !surface_is_placeholder(s);
    sinapis_display_mode(0, active ? surface_width(s) : 0,
                            active ? surface_height(s) : 0);
    if (active) {
        sinapis_display_invalidate(0);
        desktop_present(dcl);
    }
}

static void desktop_update(DisplayChangeListener *dcl, int x, int y, int w, int h)
{
    if (sinapis_display_watched(0)) {
        desktop_present(dcl);
    }
}

static const DisplayChangeListenerOps desktop_ops = {
    .dpy_name = "sinapis-virtio",
    .dpy_gfx_switch = desktop_switch,
    .dpy_gfx_update = desktop_update,
};

static void desktop_attach(void)
{
    QemuConsole *con = qemu_console_lookup_by_index(0);
    if (!con || !qemu_console_is_graphic(con) || desktop_listener.ops) {
        return;
    }
    desktop_listener.ops = &desktop_ops;
    desktop_listener.con = con;
    sinapis_display_register(&desktop_listener, desktop_present);
    register_displaychangelistener(&desktop_listener);
}
#endif

SinapisDisplayInfo *qmp_x_sinapis_display_info(uint32_t display, Error **errp)
{
#ifdef CONFIG_PIXMAN
    if (!display && !displays[0].request &&
        g_strcmp0(g_getenv("SINAPIS_VIRTIO_SCANOUT"), "1") == 0) {
        desktop_attach();
    }
#endif
    SinapisDisplay *d = selected(display, errp);
    if (!d) {
        return NULL;
    }
    SinapisDisplayInfo *info = g_new0(SinapisDisplayInfo, 1);
    info->width = d->width;
    info->height = d->height;
    return info;
}

void qmp_x_sinapis_display_unbind(uint32_t display, Error **errp)
{
    SinapisDisplay *d = selected(display, errp);
    if (d) {
        unbind(d);
    }
}

void qmp_x_sinapis_display_bind(uint32_t display, const char *path,
                              uint32_t fps, uint32_t scale, Error **errp)
{
    SinapisDisplay *d = selected(display, errp);
    if (!d) {
        return;
    }
    if (!g_path_is_absolute(path) || !fps || fps > 240 ||
        (scale != 1 && scale != 2 && scale != 4) ||
        !d->width || !d->height || d->width > 8192 || d->height > 8192) {
        error_setg(errp, "Invalid Sinapis display mode, FPS or scale");
        return;
    }
    uint32_t width = (d->width + scale - 1) / scale;
    uint32_t height = (d->height + scale - 1) / scale;
    uint32_t stride = (width * 4 + 63) & ~63u;
    if (!stride || !height || (size_t)height > SIZE_MAX / stride) {
        error_setg(errp, "Sinapis frame dimensions overflow");
        return;
    }
    size_t slot_bytes = (size_t)stride * height;
    if (slot_bytes > (SIZE_MAX - SINAPIS_FRAME_HEADER_BYTES) / SINAPIS_FRAME_SLOTS) {
        error_setg(errp, "Sinapis frame mapping size overflow");
        return;
    }
    size_t bytes = SINAPIS_FRAME_HEADER_BYTES +
                   (size_t)SINAPIS_FRAME_SLOTS * slot_bytes;
    struct sinapis_frames *frames;
#ifdef _WIN32
    g_autofree gunichar2 *wide = g_utf8_to_utf16(path, -1, NULL, NULL, NULL);
    HANDLE file = wide ? CreateFileW((LPCWSTR)wide, GENERIC_READ | GENERIC_WRITE,
                                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    NULL, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, NULL)
                       : INVALID_HANDLE_VALUE;
    if (file == INVALID_HANDLE_VALUE) {
        error_setg(errp, "Could not open Sinapis frame file");
        return;
    }
    BY_HANDLE_FILE_INFORMATION info;
    LARGE_INTEGER size;
    if (GetFileType(file) != FILE_TYPE_DISK ||
        !GetFileInformationByHandle(file, &info) ||
        (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ||
        !GetFileSizeEx(file, &size) || size.QuadPart != bytes) {
        CloseHandle(file);
        error_setg(errp, "Invalid Sinapis frame mapping size or file type");
        return;
    }
    HANDLE mapping = CreateFileMappingW(file, NULL, PAGE_READWRITE, 0, 0, NULL);
    frames = mapping ? MapViewOfFile(mapping, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, bytes) : NULL;
    if (mapping) {
        CloseHandle(mapping);
    }
    CloseHandle(file);
#else
    int fd = qemu_open(path, O_RDWR | O_BINARY | O_NOFOLLOW | O_NONBLOCK, errp);
    if (fd < 0) {
        return;
    }
    struct stat st;
    if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size != bytes) {
        error_setg(errp, "Invalid Sinapis frame mapping size or file type");
        close(fd);
        return;
    }
    frames = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (frames == MAP_FAILED) {
        frames = NULL;
    }
    close(fd);
#endif
    if (!frames) {
        error_setg(errp, "Could not map Sinapis frame file");
        return;
    }
    if (frames->magic != SINAPIS_FRAME_MAGIC || frames->version != SINAPIS_FRAME_VERSION ||
        frames->header_bytes != SINAPIS_FRAME_HEADER_BYTES || frames->format != SINAPIS_FRAME_BGRA8 ||
        frames->width != width || frames->height != height || frames->stride != stride ||
        frames->slot_bytes != (uint64_t)stride * height) {
#ifdef _WIN32
        UnmapViewOfFile(frames);
#else
        munmap(frames, bytes);
#endif
        error_setg(errp, "Sinapis frame header does not match the display");
        return;
    }
    unbind(d);
    SinapisFrameWrite *w = g_new0(SinapisFrameWrite, 1);
    w->refs = 1;
    w->bind_gen = ++next_bind_gen;
    w->frames = frames;
    w->bytes = bytes;
    w->width = d->width;
    w->height = d->height;
    w->out_width = width;
    w->out_height = height;
    w->scale = scale;
    w->stride = stride;
    w->slot_bytes = (size_t)stride * height;
    w->slot = w->previous = -1;
    w->preferred_slots = g_strcmp0(g_getenv("SINAPIS_FRAME_TEXTURES"), "2") == 0
                         ? 2 : SINAPIS_FRAME_SLOTS;
    w->row_versions = g_new0(uint64_t, (size_t)SINAPIS_FRAME_SLOTS * height);
    w->scratch = scale > 1 ? g_malloc((size_t)width * 4) : NULL;
    d->fps = fps;
    d->binding = w;
    d->last_begin_reason = SINAPIS_PUB_NONE;
#ifdef _WIN32
    w->shared = sinapis_d3d11_new(path, w->bind_gen, width, height,
                                  w->preferred_slots);
    if (w->shared) {
        /* Kick off D3D11 device + shared texture creation off-thread so the
         * first frame publishes immediately over CPU shared memory. */
        sinapis_d3d11_start_async(w->shared);
    }
    d->wake_timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                           TIMER_MODIFY_STATE | SYNCHRONIZE);
    if (d->wake_timer && qemu_add_wait_object(d->wake_timer, wake_main_loop, d) < 0) {
        CloseHandle(d->wake_timer);
        d->wake_timer = NULL;
    }
#endif
    request_frame(d);
}
