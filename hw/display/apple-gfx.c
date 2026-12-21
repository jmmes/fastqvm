/*
 * QEMU Apple paravirtualized graphics device
 *
 * Copyright © 2023 Amazon.com, Inc. or its affiliates. All Rights Reserved.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * macOS guests drive a paravirtualized GPU, the device of Apple's
 * ParavirtualizedGraphics.framework, which implements 3d graphics passthrough
 * to the host as well as a proprietary guest communication channel. This
 * device model drives reims-vgpu, a library that implements the host side of
 * that device, from within QEMU.
 */

#include "qemu/osdep.h"
#include "qemu/cutils.h"
#include "qemu/error-report.h"
#include "qemu/lockable.h"
#include "qemu/log.h"
#include "qemu/units.h"
#include "qemu/main-loop.h"
#include "qemu/timer.h"
#include "qapi/visitor.h"
#include "qapi/error.h"
#include "qapi/qapi-commands-ui.h"
#include "system/address-spaces.h"
#include "migration/vmstate.h"
#include "migration/misc.h"
#include "block/aio-wait.h"
#include "system/memory.h"
#include "system/ramblock.h"
#include "system/runstate.h"
#include "system/runstate-action.h"
#include "ui/console.h"
#include "ui/input.h"
#include "ui/sinapis-display.h"
#ifdef _WIN32
#include "qemu/sinapis-shared-memory.h"
#endif
#include "apple-gfx.h"
#include "apple-gfx-density.h"
#include "trace.h"

static const AppleGFXDisplayMode apple_gfx_default_modes[] = {
    { 1920, 1080, 60 },
    { 1440, 1080, 60 },
    { 1280, 1024, 60 },
};

static uint32_t next_pgdisplay_serial_num = 1;

/* ------ Rendering and frame management ------ */

/*
 * One frame: the display's current frame drawn into the frame target the
 * surface had when the render started. Read directly into the leased native
 * slot at full resolution; only a console listener needs a surface copy.
 */
typedef struct AppleGFXRenderJob {
    AppleGFXDisplay *d;
    RvgFrameTarget *target;
    int target_idx;
    /* The surface's size and mode generation when the render started. */
    uint32_t width;
    uint32_t height;
    uint64_t mode_gen;
    /* Borrowed from write, or backed by owned for scaling/console only. */
    uint8_t *pixels;
    uint8_t *owned;
    size_t stride;
    /* The frame was encoded and its pixels read */
    bool encoded;
    bool stale_gen;
    SinapisFrameWrite *write;
    AppleGFXReadyTiming timing;
    int64_t read_ns;
    int64_t t_worker_done_ns;
} AppleGFXRenderJob;

static const char apple_gfx_timing_header[] =
    "tag,idx,pub_ms,pub_gap_us,cb_interval_us,cb_to_begin_us,"
    "queue_to_worker_us,rvg_encode_us,rvg_commit_us,rvg_wait_us,"
    "read_pixels_us,convert_bgra_us,bound_columns_us,d3d11_upload_us,"
    "bh_delay_us,total_frame_us,dirty_w,dirty_h,d3d11_ok,attempts,packed\n";

static bool apple_gfx_pingpong_enabled(void)
{
    static int enabled = -1;
    if (G_UNLIKELY(enabled < 0)) {
        const char *v = g_getenv("SINAPIS_DISPLAY_PINGPONG");
        enabled = (v && strcmp(v, "1") == 0) ? 1 : 0;
    }
    return enabled != 0;
}

static uint64_t apple_gfx_mode_gen_load(const AppleGFXDisplay *d)
{
    return atomic_load_explicit(&d->mode_gen, memory_order_acquire);
}

static uint64_t apple_gfx_mode_gen_bump(AppleGFXDisplay *d)
{
    assert(bql_locked());
    return atomic_fetch_add_explicit(&d->mode_gen, 1, memory_order_acq_rel) + 1;
}

static bool apple_gfx_dims_valid(uint32_t width, uint32_t height)
{
    return width > 0 && height > 0 && width <= 8192 && height <= 8192;
}

static bool apple_gfx_buffer_bytes(size_t stride, uint32_t height, size_t *out)
{
    if (!stride || !height || (size_t)height > SIZE_MAX / stride) {
        return false;
    }
    *out = stride * (size_t)height;
    return true;
}

static void apple_gfx_target_set_state(AppleGFXDisplay *d, int idx,
                                       RvgFrameTarget *target,
                                       AppleGFXTargetState expected,
                                       AppleGFXTargetState next)
{
    assert(bql_locked());
    if (idx >= 0 && (uint32_t)idx < d->target_count &&
        d->targets[idx] == target) {
        assert(d->target_states[idx] == expected);
        d->target_states[idx] = next;
    }
}

static void apple_gfx_clear_ready(AppleGFXDisplay *d)
{
    assert(bql_locked());
    if (d->ready_target) {
        apple_gfx_target_set_state(d, d->ready_target_idx, d->ready_target,
                                   RVG_TARGET_READY, RVG_TARGET_IDLE);
        rvg_frame_target_release(d->ready_target);
        d->ready_target = NULL;
    }
    d->ready_target_idx = -1;
    d->ready_width = 0;
    d->ready_height = 0;
    d->ready_mode_gen = 0;
    memset(&d->ready_timing, 0, sizeof(d->ready_timing));
}

static void apple_gfx_release_targets(AppleGFXDisplay *d)
{
    assert(bql_locked());
    apple_gfx_clear_ready(d);
    for (uint32_t i = 0; i < APPLE_GFX_MAX_TARGETS; i++) {
        rvg_frame_target_release(d->targets[i]);
        d->targets[i] = NULL;
        d->target_states[i] = RVG_TARGET_IDLE;
    }
    d->target = NULL;
    d->target_count = 0;
    d->pingpong_degraded = false;
}

static int apple_gfx_pick_free_target_idx(AppleGFXDisplay *d)
{
    assert(bql_locked());
    for (uint32_t i = 0; i < d->target_count; i++) {
        if (d->targets[i] && d->target_states[i] == RVG_TARGET_IDLE) {
            assert(d->targets[i] != d->encoding_target);
            assert(d->targets[i] != d->publishing_target);
            assert(d->targets[i] != d->ready_target);
            return (int)i;
        }
    }
    return -1;
}

/* Shared Stage 1 worker: encode + commit + wait with one GPU-error retry. */
static bool apple_gfx_encode_target(AppleGFXDisplay *d, RvgFrameTarget *target,
                                    uint64_t mode_gen, bool timed,
                                    AppleGFXReadyTiming *timing,
                                    bool *stale_out)
{
    RvgFrame *frame;
    RvgStatus status = RVG_ERR_GPU;

    for (unsigned attempt = 0; attempt < 2; attempt++) {
        if (apple_gfx_mode_gen_load(d) != mode_gen) {
            if (stale_out) {
                *stale_out = true;
            }
            return false;
        }
        const char *step = "rvg_display_encode_frame";
        int64_t t0 = G_UNLIKELY(timed) ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;
        timing->attempts = attempt + 1;

        status = rvg_display_encode_frame(d->pgdisp, target, NULL, &frame);
        int64_t t1 = G_UNLIKELY(timed) ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;
        if (G_UNLIKELY(timed)) {
            timing->encode_ns += t1 - t0;
        }
        if (status == RVG_OK) {
            step = "rvg_frame_commit";
            status = rvg_frame_commit(frame);
            int64_t t2 = G_UNLIKELY(timed) ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;
            if (G_UNLIKELY(timed)) {
                timing->commit_ns += t2 - t1;
            }
            if (status == RVG_OK) {
                step = "rvg_frame_wait";
                status = rvg_frame_wait(frame);
                if (G_UNLIKELY(timed)) {
                    timing->wait_ns += qemu_clock_get_ns(QEMU_CLOCK_REALTIME) - t2;
                }
            }
            rvg_frame_release(frame);
        }
        if (status == RVG_OK) {
            return true;
        }
        qemu_log_mask(LOG_GUEST_ERROR, "%s: %s: %s\n", __func__, step,
                      rvg_status_message(status));
        /*
         * A failed GPU completion leaves the target undefined. An idle
         * guest may never present again. Try one fresh command buffer,
         * never resubmit the failed one or read back stale pixels.
         */
        if (status != RVG_ERR_GPU) {
            break;
        }
    }
    return false;
}

/* Shared BQL helper: borrow direct F7 slot or reuse cached compact readback buffer. */
static bool apple_gfx_acquire_readback(AppleGFXDisplay *d,
                                       SinapisFrameWrite *write,
                                       uint32_t width, uint32_t height,
                                       uint8_t **pixels_out,
                                       uint8_t **owned_out,
                                       size_t *stride_out)
{
    assert(bql_locked());
    if (!apple_gfx_dims_valid(width, height)) {
        return false;
    }
    size_t stride = (size_t)width * 4;
    uint8_t *pixels = sinapis_display_readback(write, &stride);
    size_t need = 0;
    if (!apple_gfx_buffer_bytes(stride, height, &need)) {
        return false;
    }
    uint8_t *owned = NULL;
    if (!pixels) {
        if (d->readback && d->readback_bytes == need) {
            owned = g_steal_pointer(&d->readback);
            d->readback_bytes = 0;
            pixels = owned;
        } else {
            g_clear_pointer(&d->readback, g_free);
            d->readback_bytes = 0;
        }
    } else if (d->readback && d->readback_bytes != (size_t)width * 4 * (size_t)height) {
        g_clear_pointer(&d->readback, g_free);
        d->readback_bytes = 0;
    }
    *pixels_out = pixels;
    *owned_out = owned;
    *stride_out = stride;
    return true;
}

/* Shared BQL helper: recycle compact readback buffer only on valid readback. */
static void apple_gfx_recycle_readback(AppleGFXDisplay *d, uint8_t **owned_io,
                                       size_t stride, uint32_t height,
                                       bool valid)
{
    assert(bql_locked());
    size_t bytes = 0;
    if (valid && *owned_io && apple_gfx_buffer_bytes(stride, height, &bytes)) {
        g_free(d->readback);
        d->readback = g_steal_pointer(owned_io);
        d->readback_bytes = bytes;
    } else {
        g_clear_pointer(owned_io, g_free);
    }
}

/* Shared Stage 2 worker: read back pixels and run CPU convert / D3D11 upload. */
static bool apple_gfx_readback_and_convert(AppleGFXDisplay *d,
                                           RvgFrameTarget *target,
                                           uint64_t mode_gen,
                                           uint32_t width, uint32_t height,
                                           SinapisFrameWrite *write,
                                           uint8_t **pixels_io,
                                           uint8_t **owned_io,
                                           size_t stride, bool timed,
                                           int64_t *read_ns_out,
                                           bool *stale_out)
{
    if (apple_gfx_mode_gen_load(d) != mode_gen) {
        if (stale_out) {
            *stale_out = true;
        }
        return false;
    }
    size_t total_bytes = 0;
    if (!apple_gfx_dims_valid(width, height) ||
        !apple_gfx_buffer_bytes(stride, height, &total_bytes)) {
        return false;
    }
    if (!*pixels_io) {
        *owned_io = g_try_malloc(total_bytes);
        if (!*owned_io) {
            qemu_log_mask(LOG_GUEST_ERROR,
                          "%s: failed to allocate %zu-byte readback buffer\n",
                          __func__, total_bytes);
            return false;
        }
        *pixels_io = *owned_io;
    }
    int64_t tr0 = G_UNLIKELY(timed) ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;
    RvgStatus status = rvg_frame_target_read_pixels(target, *pixels_io,
                                                    stride, total_bytes);
    if (G_UNLIKELY(timed)) {
        *read_ns_out = qemu_clock_get_ns(QEMU_CLOCK_REALTIME) - tr0;
    }
    if (status != RVG_OK) {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "%s: rvg_frame_target_read_pixels: %s\n", __func__,
                      rvg_status_message(status));
        return false;
    }
    if (apple_gfx_mode_gen_load(d) != mode_gen) {
        if (stale_out) {
            *stale_out = true;
        }
        return false;
    }
    sinapis_display_convert(write, *pixels_io, stride);
    return true;
}

static void apple_gfx_copy_to_console(DisplaySurface *surface,
                                      const uint8_t *pixels,
                                      uint32_t width, uint32_t height,
                                      size_t src_stride)
{
    if (!surface || !pixels ||
        width != surface_width(surface) || height != surface_height(surface)) {
        return;
    }
    size_t row_bytes = (size_t)width * 4;
    size_t dst_stride = surface_stride(surface);
    uint8_t *dst = surface_data(surface);

    /* The pixels have the surface's size and pixman's x8r8g8b8 layout. */
    if (src_stride == row_bytes && dst_stride == row_bytes) {
        memcpy(dst, pixels, row_bytes * height);
        return;
    }
    for (uint32_t y = 0; y < height; y++) {
        memcpy(dst + (size_t)y * dst_stride,
               pixels + (size_t)y * src_stride, row_bytes);
    }
}

static void apple_gfx_emit_timing(AppleGFXDisplay *d, uint64_t mode_gen,
                                  uint64_t seq, int target_idx,
                                  const AppleGFXReadyTiming *enc,
                                  const SinapisDisplayTiming *sub,
                                  SinapisPublishReason pub_reason,
                                  int64_t read_ns, int64_t t_worker_done_ns,
                                  int64_t t_bh_ns, int64_t t_end_ns,
                                  int64_t pub_gap_ns, int64_t overlap_ns,
                                  int64_t queued_ns, uint64_t replaced_count,
                                  bool packed)
{
    sinapis_display_timing_init_header(apple_gfx_timing_header,
                                       sizeof(apple_gfx_timing_header) - 1);

    uint64_t idx = ++d->timing_seq;
    unsigned display_id = (unsigned)(d - d->state->displays);
    int64_t total_ns = (enc->t_submit_ns > 0 && t_end_ns > enc->t_submit_ns)
                       ? (t_end_ns - enc->t_submit_ns) : 0;
    int64_t cb_to_begin_ns = (enc->t_dirty_ns > 0 && enc->t_submit_ns > enc->t_dirty_ns)
                             ? (enc->t_submit_ns - enc->t_dirty_ns) : 0;
    int64_t queue_to_worker_ns = (enc->t_worker_ns > enc->t_submit_ns)
                                 ? (enc->t_worker_ns - enc->t_submit_ns) : 0;
    int64_t bh_delay_ns = (t_worker_done_ns > 0 && t_bh_ns > t_worker_done_ns)
                          ? (t_bh_ns - t_worker_done_ns) : 0;
    int64_t submit_ns = enc->encode_ns + enc->commit_ns;

    char line[1024];
    int n = snprintf(
        line, sizeof(line),
        "fqdisp,%" PRIu64 ",%.3f,%" PRId64 ",%" PRId64 ",%" PRId64 ","
        "%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ","
        "%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 ","
        "%" PRId64 ",%" PRId64 ",%" PRIu32 ",%" PRIu32 ",%d,%u,%d,"
        "display_id=%u,mode_gen=%" PRIu64 ",seq=%" PRIu64 ",target_idx=%d,"
        "overlap_ns=%" PRId64 ",queued_ns=%" PRId64 ",replaced_count=%" PRIu64 ","
        "pub_reason=%s,d3d11_state=%s,d3d11_device_ns=%" PRId64 ","
        "d3d11_tex_ns=%" PRId64 ",d3d11_upload_ns=%" PRId64 ","
        "submit_ns=%" PRId64 ",wait_ns=%" PRId64 ",readback_ns=%" PRId64 ","
        "convert_ns=%" PRId64 ",bound_ns=%" PRId64 ",publish_wait_ns=%" PRId64 ","
        "write_err=%" PRIu64 "\n",
        idx, t_end_ns / 1e6, pub_gap_ns / 1000, enc->cb_interval_ns / 1000,
        cb_to_begin_ns / 1000, queue_to_worker_ns / 1000,
        enc->encode_ns / 1000, enc->commit_ns / 1000, enc->wait_ns / 1000,
        read_ns / 1000, sub->convert_ns / 1000, sub->bound_ns / 1000,
        sub->d3d11_ns / 1000, bh_delay_ns / 1000, total_ns / 1000,
        sub->dirty_w, sub->dirty_h, sub->d3d11_ok ? 1 : 0,
        (unsigned)enc->attempts, packed ? 1 : 0,
        display_id, mode_gen, seq, target_idx,
        overlap_ns, queued_ns, replaced_count,
        sinapis_pub_reason_name(pub_reason),
        sinapis_d3d11_state_name(sub->d3d11_state),
        sub->d3d11_device_ns, sub->d3d11_tex_ns, sub->d3d11_upload_ns,
        submit_ns, enc->wait_ns, read_ns,
        sub->convert_ns, sub->bound_ns, sub->publish_wait_ns,
        sinapis_display_timing_write_errors());
    if (n > 0) {
        size_t len = (size_t)n >= sizeof(line) ? sizeof(line) - 1 : (size_t)n;
        bool force_flush = (idx & 63) == 0 || total_ns >= 15000000 ||
                           pub_gap_ns >= 28000000;
        sinapis_display_timing_write(line, len, force_flush);
    }
}

static bool apple_gfx_console_watched(AppleGFXDisplay *d);

/* Shared BQL completion path for both serial and ping-pong Stage 2 jobs. */
static bool apple_gfx_complete_publish(AppleGFXDisplay *d, int target_idx,
                                       uint64_t mode_gen, uint32_t width,
                                       uint32_t height, const uint8_t *pixels,
                                       uint8_t **owned_io, size_t stride,
                                       SinapisFrameWrite *write, bool work_ok,
                                       bool stale_worker,
                                       const AppleGFXReadyTiming *enc,
                                       int64_t read_ns,
                                       int64_t t_worker_done_ns,
                                       int64_t t_bh_ns, int64_t overlap_ns,
                                       int64_t queued_ns,
                                       uint64_t replaced_count,
                                       bool *console_out)
{
    assert(bql_locked());
    DisplaySurface *surface = d->surface;
    uint64_t cur_gen = apple_gfx_mode_gen_load(d);
    bool mode_match = !stale_worker && surface && mode_gen == cur_gen &&
                      width == surface_width(surface) &&
                      height == surface_height(surface);
    bool present = work_ok && mode_match;
    bool console = present && apple_gfx_console_watched(d);

    if (console) {
        apple_gfx_copy_to_console(surface, pixels, width, height, stride);
    }

    SinapisDisplayTiming sub = { 0 };
    uint64_t seq = sinapis_display_finish_ex(d->sinapis_display, write, present,
                                             G_UNLIKELY(enc->timed) ? &sub : NULL);

    if (G_UNLIKELY(enc->timed)) {
        SinapisPublishReason pub_reason = sub.pub_reason;
        if (!write) {
            if (!mode_match) {
                pub_reason = SINAPIS_PUB_STALE_GEN;
            } else if (!work_ok) {
                pub_reason = SINAPIS_PUB_READBACK_FAIL;
            } else {
                pub_reason = sinapis_display_last_begin_reason(d->sinapis_display);
            }
        } else if (!present && pub_reason == SINAPIS_PUB_CANCELLED) {
            pub_reason = !mode_match ? SINAPIS_PUB_STALE_GEN : SINAPIS_PUB_READBACK_FAIL;
        }
        int64_t t_end_ns = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
        /* C08: pub_gap and last_pub_ns advance ONLY on a real published_seq > 0. */
        int64_t pub_gap_ns = (seq > 0 && d->last_pub_ns) ? (t_end_ns - d->last_pub_ns) : 0;
        if (seq > 0) {
            d->last_pub_ns = t_end_ns;
        }
        apple_gfx_emit_timing(d, mode_gen, seq, target_idx, enc, &sub, pub_reason,
                              read_ns, t_worker_done_ns, t_bh_ns, t_end_ns,
                              pub_gap_ns, overlap_ns, queued_ns, replaced_count,
                              stride == (size_t)width * 4);
    }

    apple_gfx_recycle_readback(d, owned_io, stride, height, present && work_ok);
    *console_out = console;
    return present;
}

static bool apple_gfx_maybe_start_encode(AppleGFXDisplay *d);
static bool apple_gfx_maybe_start_publish(AppleGFXDisplay *d, bool force);

static void apple_gfx_render_frame_completed_bh(void *opaque);

static int apple_gfx_do_render(void *opaque)
{
    AppleGFXRenderJob *job = opaque;
    bool timed = job->timing.timed;

    if (G_UNLIKELY(timed)) {
        job->timing.t_worker_ns = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    }

    /*
     * This runs on a pool thread, not under the BQL: the encode takes the
     * display's lock, which a guest present holds while it waits, up to 2 s,
     * for the command buffers of the frames in flight to complete. The read
     * of the target's pixels runs here too, so that a slow one never holds
     * the main loop, and with it the guest's other devices.
     */
    bool ok = apple_gfx_encode_target(job->d, job->target, job->mode_gen, timed,
                                      &job->timing, &job->stale_gen);
    if (ok) {
        ok = apple_gfx_readback_and_convert(job->d, job->target, job->mode_gen,
                                            job->width, job->height, job->write,
                                            &job->pixels, &job->owned,
                                            job->stride, timed, &job->read_ns,
                                            &job->stale_gen);
    }
    job->encoded = ok;
    if (G_UNLIKELY(timed)) {
        job->t_worker_done_ns = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    }

    aio_bh_schedule_oneshot(qemu_get_aio_context(),
                            apple_gfx_render_frame_completed_bh, job);
    return 0;
}

/*
 * How long gfx_update counts as a display change listener showing the
 * surface: twice the slowest refresh, VNC's while nothing changes.
 */
#define APPLE_GFX_WATCH_MS (2 * GUI_REFRESH_INTERVAL_IDLE)

/*
 * Whether the surface follows the guest's frames as they come: a display
 * change listener asked for it lately, and the display has no window of its
 * own. Otherwise it is drawn only when gfx_update asks for it.
 */
static bool apple_gfx_console_watched(AppleGFXDisplay *d)
{
    return !d->state->window &&
           qemu_clock_get_ms(QEMU_CLOCK_REALTIME) < d->watched_until_ms;
}

/*
 * Starts a render of the display's newest frame into the surface, unless one
 * is under way, the guest has presented no frame since the last one began,
 * or the display has no mode or no target. Whether a render is under way.
 */
static bool apple_gfx_render_new_frame(AppleGFXDisplay *d, bool force)
{
    AppleGFXRenderJob *job;

    assert(bql_locked());
    bool use_pingpong = apple_gfx_pingpong_enabled() && !d->pingpong_degraded &&
                        (d->target_count >= 2 || d->encoding || d->publishing ||
                         d->ready_target);
    if (use_pingpong) {
        if (force) {
            d->force_update = true;
        }
        bool active = d->encoding || d->publishing;
        /* C05: consume an existing ready frame before starting redundant encodes. */
        if (d->ready_target && !d->publishing) {
            active |= apple_gfx_maybe_start_publish(d, force);
        }
        if (d->frame_dirty) {
            active |= apple_gfx_maybe_start_encode(d);
        }
        if (!active && d->ready_target) {
            active |= apple_gfx_maybe_start_publish(d, force);
        }
        if (!active && force) {
            d->force_update = false;
        }
        return active;
    }
    if (d->encoding || d->publishing) {
        /* Mode switch happened while ping-pong jobs were active; let them
         * drain on stale mode_gen before switching to single-target serial. */
        if (force) {
            d->force_update = true;
        }
        return true;
    }
    if (d->rendering) {
        if (force) {
            d->force_update = true;
        }
        return true;
    }
    if (d->state->quiescing || !d->frame_dirty || !d->surface || !d->target) {
        return false;
    }
    uint32_t width = surface_width(d->surface), height = surface_height(d->surface);
    if (!apple_gfx_dims_valid(width, height)) {
        return false;
    }
    SinapisFrameWrite *write = sinapis_display_begin(d->sinapis_display, width, height);
    if (!write && !force) {
        /* 原生订阅已安排重试。旁听的控制台不能提前消耗最后一次更新，
         * 也不必为同一帧多做一次 GPU 编码和读回。显式刷新仍立即响应。 */
        if (sinapis_display_watched(d->sinapis_display) ||
            !apple_gfx_console_watched(d)) {
            return false;
        }
    }
    uint8_t *pixels = NULL;
    uint8_t *owned = NULL;
    size_t stride = 0;
    if (!apple_gfx_acquire_readback(d, write, width, height,
                                    &pixels, &owned, &stride)) {
        sinapis_display_finish(d->sinapis_display, write, false);
        return false;
    }
    d->frame_dirty = false;
    d->rendering = true;
    if (force) {
        d->force_update = true;
    }
    apple_gfx_target_set_state(d, 0, d->target,
                               RVG_TARGET_IDLE, RVG_TARGET_ENCODING);
    job = g_new0(AppleGFXRenderJob, 1);
    job->d = d;
    job->target = rvg_frame_target_retain(d->target);
    job->target_idx = 0;
    job->width = width;
    job->height = height;
    job->mode_gen = apple_gfx_mode_gen_load(d);
    job->write = write;
    job->pixels = pixels;
    job->owned = owned;
    job->stride = stride;
    job->timing.target_idx = 0;
    if (G_UNLIKELY(sinapis_display_timing_enabled())) {
        job->timing.timed = true;
        job->timing.cb_interval_ns = qatomic_read(&d->last_cb_interval_ns);
        job->timing.t_dirty_ns = d->dirty_since_ns;
        d->dirty_since_ns = 0;
        job->timing.t_submit_ns = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    }

    thread_pool_submit_immediate(d->state->pool, apple_gfx_do_render, job,
                                 NULL);
    return true;
}

static void apple_gfx_render_frame_completed_bh(void *opaque)
{
    AppleGFXRenderJob *job = opaque;
    AppleGFXDisplay *d = job->d;
    int64_t t_bh_ns = G_UNLIKELY(job->timing.timed)
                      ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;

    assert(bql_locked());
    assert(d->rendering);

    bool console = false;
    apple_gfx_complete_publish(d, job->target_idx, job->mode_gen,
                               job->width, job->height,
                               job->pixels, &job->owned, job->stride,
                               job->write, job->encoded, job->stale_gen,
                               &job->timing, job->read_ns,
                               job->t_worker_done_ns, t_bh_ns, 0, 0, 0,
                               &console);

    apple_gfx_target_set_state(d, job->target_idx, job->target,
                               RVG_TARGET_ENCODING, RVG_TARGET_IDLE);
    d->rendering = false;
    rvg_frame_target_release(job->target);
    g_free(job->owned);
    g_free(job);
    if (console) {
        dpy_gfx_update_full(d->con);
    }

    /*
     * The render gfx_update asked for, if one did, drawn or not: an update
     * that waits for it, a screendump's, never waits for another.
     */
    if (d->force_update) {
        d->force_update = false;
        graphic_hw_update_done(d->con);
    }
    if (!d->state->quiescing &&
        (apple_gfx_console_watched(d) ||
         sinapis_display_watched(d->sinapis_display))) {
        /* A frame the guest presented while this one rendered. */
        apple_gfx_render_new_frame(d, false);
    }
}

/* ------ Ping-Pong 2-Stage Pipeline (SINAPIS_DISPLAY_PINGPONG=1) ------ */

typedef struct AppleGFXEncodeJob {
    AppleGFXDisplay *d;
    RvgFrameTarget *target;
    int target_idx;
    uint32_t width;
    uint32_t height;
    uint64_t mode_gen;
    bool ok;
    bool stale_gen;
    AppleGFXReadyTiming timing;
} AppleGFXEncodeJob;

typedef struct AppleGFXPublishJob {
    AppleGFXDisplay *d;
    RvgFrameTarget *target;
    int target_idx;
    uint32_t width;
    uint32_t height;
    uint64_t mode_gen;
    uint8_t *pixels;
    uint8_t *owned;
    size_t stride;
    bool read_ok;
    bool stale_gen;
    SinapisFrameWrite *write;
    AppleGFXReadyTiming enc_timing;
    int64_t read_ns;
    int64_t t_worker_done_ns;
    int64_t queued_ns;
} AppleGFXPublishJob;

static void apple_gfx_encode_done_bh(void *opaque);
static void apple_gfx_publish_done_bh(void *opaque);

static int apple_gfx_do_encode(void *opaque)
{
    AppleGFXEncodeJob *job = opaque;
    bool timed = job->timing.timed;

    if (G_UNLIKELY(timed)) {
        job->timing.t_worker_ns = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    }

    job->ok = apple_gfx_encode_target(job->d, job->target, job->mode_gen, timed,
                                      &job->timing, &job->stale_gen);
    if (G_UNLIKELY(timed)) {
        job->timing.t_encode_done_ns = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    }
    aio_bh_schedule_oneshot(qemu_get_aio_context(), apple_gfx_encode_done_bh, job);
    return 0;
}

static int apple_gfx_do_publish(void *opaque)
{
    AppleGFXPublishJob *job = opaque;
    bool timed = job->enc_timing.timed;

    job->read_ok = apple_gfx_readback_and_convert(job->d, job->target,
                                                  job->mode_gen,
                                                  job->width, job->height,
                                                  job->write,
                                                  &job->pixels, &job->owned,
                                                  job->stride, timed,
                                                  &job->read_ns,
                                                  &job->stale_gen);
    if (G_UNLIKELY(timed)) {
        job->t_worker_done_ns = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    }

    aio_bh_schedule_oneshot(qemu_get_aio_context(), apple_gfx_publish_done_bh, job);
    return 0;
}

static bool apple_gfx_maybe_start_encode(AppleGFXDisplay *d)
{
    assert(bql_locked());
    if (d->encoding) {
        return true;
    }
    if (d->state->quiescing || !d->frame_dirty || !d->surface ||
        d->pingpong_degraded || d->target_count < 2) {
        return false;
    }
    if (!d->force_update &&
        !sinapis_display_watched(d->sinapis_display) &&
        !apple_gfx_console_watched(d)) {
        return false;
    }
    if (d->publish_blocked && d->ready_target && !d->force_update) {
        /* C05: F7 pacing or full lease queue deferred Stage 2; keep
         * d->frame_dirty=true and wait for apple_gfx_sink_request() so
         * Stage 1 does not burn GPU work encoding discarded frames. */
        return false;
    }
    uint32_t width = surface_width(d->surface);
    uint32_t height = surface_height(d->surface);
    if (!apple_gfx_dims_valid(width, height)) {
        return false;
    }
    int idx = apple_gfx_pick_free_target_idx(d);
    if (idx < 0) {
        /* All targets busy (only possible when target_count == 2); publish_done_bh retries. */
        return false;
    }
    RvgFrameTarget *t = d->targets[idx];

    d->frame_dirty = false;
    d->encoding = true;
    d->encoding_target = t;
    d->encoding_target_idx = idx;
    apple_gfx_target_set_state(d, idx, t, RVG_TARGET_IDLE, RVG_TARGET_ENCODING);

    AppleGFXEncodeJob *job = g_new0(AppleGFXEncodeJob, 1);
    job->d = d;
    job->target = rvg_frame_target_retain(t);
    job->target_idx = idx;
    job->width = width;
    job->height = height;
    job->mode_gen = apple_gfx_mode_gen_load(d);
    job->timing.target_idx = idx;
    if (G_UNLIKELY(sinapis_display_timing_enabled())) {
        int64_t now = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
        job->timing.timed = true;
        job->timing.cb_interval_ns = qatomic_read(&d->last_cb_interval_ns);
        job->timing.t_dirty_ns = d->dirty_since_ns;
        d->dirty_since_ns = 0;
        job->timing.t_submit_ns = now;
        d->stage1_start_ns = now;
    }

    thread_pool_submit(d->state->pool, apple_gfx_do_encode, job, NULL);
    return true;
}

static bool apple_gfx_maybe_start_publish(AppleGFXDisplay *d, bool force)
{
    assert(bql_locked());
    if (d->publishing) {
        return true;
    }
    if (d->state->quiescing || !d->ready_target || !d->surface) {
        return false;
    }
    uint32_t width = surface_width(d->surface);
    uint32_t height = surface_height(d->surface);
    uint64_t cur_gen = apple_gfx_mode_gen_load(d);
    if (d->ready_mode_gen != cur_gen ||
        d->ready_width != width || d->ready_height != height) {
        apple_gfx_clear_ready(d);
        return false;
    }

    SinapisFrameWrite *write = sinapis_display_begin(d->sinapis_display, width, height);
    if (!write && !force) {
        /* Pacing or full F7 lease queue: keep d->ready_target intact!
         * sinapis_display_begin() scheduled d->request -> apple_gfx_sink_request(). */
        if (sinapis_display_watched(d->sinapis_display) ||
            !apple_gfx_console_watched(d)) {
            d->publish_blocked = true;
            return false;
        }
    }
    uint8_t *pixels = NULL;
    uint8_t *owned = NULL;
    size_t stride = 0;
    if (!apple_gfx_acquire_readback(d, write, width, height,
                                    &pixels, &owned, &stride)) {
        sinapis_display_finish(d->sinapis_display, write, false);
        apple_gfx_clear_ready(d);
        return false;
    }
    d->publish_blocked = false;

    int idx = d->ready_target_idx;
    RvgFrameTarget *t = g_steal_pointer(&d->ready_target); /* transfers ref from ready_target */
    apple_gfx_target_set_state(d, idx, t, RVG_TARGET_READY, RVG_TARGET_READING);

    AppleGFXPublishJob *job = g_new0(AppleGFXPublishJob, 1);
    job->d = d;
    job->target = t;
    job->target_idx = idx;
    job->width = width;
    job->height = height;
    job->mode_gen = d->ready_mode_gen;
    job->write = write;
    job->pixels = pixels;
    job->owned = owned;
    job->stride = stride;
    job->enc_timing = d->ready_timing;
    if (G_UNLIKELY(job->enc_timing.timed)) {
        int64_t now = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
        if (job->enc_timing.t_encode_done_ns > 0 &&
            now > job->enc_timing.t_encode_done_ns) {
            job->queued_ns = now - job->enc_timing.t_encode_done_ns;
        }
        d->stage2_start_ns = now;
        d->stage2_overlap_ns = 0;
    }

    memset(&d->ready_timing, 0, sizeof(d->ready_timing));
    d->ready_target_idx = -1;
    d->ready_width = 0;
    d->ready_height = 0;
    d->ready_mode_gen = 0;

    d->publishing = true;
    d->publishing_target = t;
    d->publishing_target_idx = idx;
    thread_pool_submit(d->state->pool, apple_gfx_do_publish, job, NULL);
    return true;
}

static void apple_gfx_encode_done_bh(void *opaque)
{
    AppleGFXEncodeJob *job = opaque;
    AppleGFXDisplay *d = job->d;

    assert(bql_locked());
    assert(d->encoding);

    if (G_UNLIKELY(job->timing.timed)) {
        int64_t now = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
        if (d->publishing && d->stage1_start_ns > 0 && d->stage2_start_ns > 0) {
            int64_t start = MAX(d->stage1_start_ns, d->stage2_start_ns);
            if (now > start) {
                d->stage2_overlap_ns += now - start;
            }
        }
        d->stage1_start_ns = 0;
    }

    d->encoding = false;
    d->encoding_target = NULL;
    d->encoding_target_idx = -1;

    uint64_t cur_gen = apple_gfx_mode_gen_load(d);
    bool valid = job->ok && !job->stale_gen && !d->state->quiescing &&
                 d->surface && job->mode_gen == cur_gen &&
                 job->width == surface_width(d->surface) &&
                 job->height == surface_height(d->surface);
    if (valid) {
        /* Latest-frame-wins: replace any unconsumed ready_target safely. */
        if (d->ready_target) {
            d->ready_replaced_count++;
            apple_gfx_clear_ready(d);
        }
        apple_gfx_target_set_state(d, job->target_idx, job->target,
                                   RVG_TARGET_ENCODING, RVG_TARGET_READY);
        d->ready_target = g_steal_pointer(&job->target);
        d->ready_target_idx = job->target_idx;
        d->ready_width = job->width;
        d->ready_height = job->height;
        d->ready_mode_gen = job->mode_gen;
        d->ready_timing = job->timing;
    } else {
        apple_gfx_target_set_state(d, job->target_idx, job->target,
                                   RVG_TARGET_ENCODING, RVG_TARGET_IDLE);
        rvg_frame_target_release(job->target);
    }
    g_free(job);

    bool pub_started = apple_gfx_maybe_start_publish(d, d->force_update);
    /* Start encoding the next guest frame in parallel with Stage 2! */
    if (!d->state->quiescing && d->frame_dirty) {
        if (d->pingpong_degraded || d->target_count < 2) {
            apple_gfx_render_new_frame(d, d->force_update);
        } else {
            apple_gfx_maybe_start_encode(d);
        }
    }
    /* Guarantee screendump / gfx_update never hangs on Stage 1 error or mode drop. */
    if (d->force_update && !pub_started && !d->publishing && !d->encoding &&
        !d->rendering) {
        d->force_update = false;
        graphic_hw_update_done(d->con);
    }
}

static void apple_gfx_publish_done_bh(void *opaque)
{
    AppleGFXPublishJob *job = opaque;
    AppleGFXDisplay *d = job->d;
    int64_t t_bh_ns = G_UNLIKELY(job->enc_timing.timed)
                      ? qemu_clock_get_ns(QEMU_CLOCK_REALTIME) : 0;

    assert(bql_locked());
    assert(d->publishing);

    int64_t overlap_ns = 0;
    if (G_UNLIKELY(job->enc_timing.timed)) {
        overlap_ns = d->stage2_overlap_ns;
        if (d->encoding && d->stage1_start_ns > 0 && d->stage2_start_ns > 0) {
            int64_t start = MAX(d->stage1_start_ns, d->stage2_start_ns);
            if (t_bh_ns > start) {
                overlap_ns += t_bh_ns - start;
            }
        }
        d->stage2_start_ns = 0;
        d->stage2_overlap_ns = 0;
    }

    bool console = false;
    bool present = apple_gfx_complete_publish(d, job->target_idx, job->mode_gen,
                                              job->width, job->height,
                                              job->pixels, &job->owned,
                                              job->stride, job->write,
                                              job->read_ok, job->stale_gen,
                                              &job->enc_timing, job->read_ns,
                                              job->t_worker_done_ns, t_bh_ns,
                                              overlap_ns, job->queued_ns,
                                              d->ready_replaced_count,
                                              &console);

    apple_gfx_target_set_state(d, job->target_idx, job->target,
                               RVG_TARGET_READING, RVG_TARGET_IDLE);
    d->publishing = false;
    d->publishing_target = NULL;
    d->publishing_target_idx = -1;
    rvg_frame_target_release(job->target);
    g_free(job->owned);
    g_free(job);

    if (console) {
        dpy_gfx_update_full(d->con);
    }
    if (d->force_update) {
        if (present || (!d->encoding && !d->ready_target)) {
            d->force_update = false;
            graphic_hw_update_done(d->con);
        }
    }

    /* Kick next Stage 2 if Stage 1 already prepared a newer target, and Stage 1 if dirty. */
    if (!d->state->quiescing) {
        if (d->ready_target) {
            apple_gfx_maybe_start_publish(d, d->force_update);
        }
        if (d->frame_dirty) {
            if (d->pingpong_degraded || d->target_count < 2) {
                apple_gfx_render_new_frame(d, d->force_update);
            } else {
                apple_gfx_maybe_start_encode(d);
            }
        }
        if (d->force_update && !d->encoding && !d->publishing && !d->rendering) {
            d->force_update = false;
            graphic_hw_update_done(d->con);
        }
    }
}

/*
 * A guest present. While a listener shows the surface, the frame is rendered
 * now, or after the render under way, which then draws the newest frame: one
 * render at a time, so frames the guest presents meanwhile are skipped.
 * Otherwise nothing is rendered until gfx_update asks: each render reads the
 * whole target back, and the guest's next present waits for the frame it
 * encodes to complete.
 */
static void new_frame_handler_bh(void *opaque)
{
    AppleGFXDisplay *d = opaque;
    bool watched = apple_gfx_console_watched(d) ||
                   sinapis_display_watched(d->sinapis_display);

    if (G_UNLIKELY(sinapis_display_timing_enabled()) && watched &&
        !d->dirty_since_ns) {
        d->dirty_since_ns = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    }
    d->frame_dirty = true;
    if (watched) {
        apple_gfx_render_new_frame(d, false);
    }
}

static void update_cursor(AppleGFXDisplay *d)
{
    RvgDisplayCoord position;

    assert(bql_locked());
    /*
     * The position query takes the guest display lock, which a present
     * can hold while waiting for the GPU. F7 has no console cursor.
     * The library also forbids querying a linked page during pause.
     */
    if (d->state->quiescing || !qemu_console_is_visible(d->con)) {
        d->cursor_pending = true;
        return;
    }
    d->cursor_pending = false;
    position = rvg_display_cursor_position(d->pgdisp);
    dpy_mouse_set(d->con, position.x, position.y, d->cursor_show);
}

/*
 * QEMU's display system asks for the surface: a display change listener's
 * refresh, or a screendump. The surface has the newest frame unless the guest
 * has presented one since the last render began; then that render, or a new
 * one, signals the update done.
 */
static void apple_gfx_fb_update_display(void *opaque)
{
    AppleGFXDisplay *d = opaque;

    assert(bql_locked());
    if (d->cursor_pending) {
        update_cursor(d);
    }
    if (!apple_gfx_console_watched(d)) {
        /* Native-only readback does not copy into QEMU's console surface. */
        d->frame_dirty = true;
    }
    d->watched_until_ms = qemu_clock_get_ms(QEMU_CLOCK_REALTIME) +
                          APPLE_GFX_WATCH_MS;
    /*
     * QEMU 10.2's gfx_update has no return value: an asynchronous update
     * signals completion with graphic_hw_update_done(). Without a render
     * under way the surface already has the newest frame.
     */
    if (!apple_gfx_render_new_frame(d, true)) {
        graphic_hw_update_done(d->con);
    }
}

static void apple_gfx_sink_request(void *opaque)
{
    AppleGFXDisplay *d = opaque;

    assert(bql_locked());
    if (d->state->quiescing) {
        return;
    }
    d->publish_blocked = false;
    if (apple_gfx_pingpong_enabled() && !d->pingpong_degraded &&
        (d->target_count >= 2 || d->ready_target)) {
        /* C05: If Stage 1 already encoded a target while pacing/leases blocked
         * Stage 2, publish it immediately and overlap the next Stage 1 if dirty. */
        if (d->ready_target) {
            apple_gfx_maybe_start_publish(d, false);
            if (d->publishing || d->ready_target) {
                if (d->frame_dirty) {
                    apple_gfx_maybe_start_encode(d);
                }
                return;
            }
        }
    }
    /* A new subscription or cleared unblock also needs the last frame of an idle guest. */
    d->frame_dirty = true;
    apple_gfx_render_new_frame(d, false);
}

static const GraphicHwOps apple_gfx_fb_ops = {
    .gfx_update = apple_gfx_fb_update_display,
    .gfx_update_async = true,
};

/* ------ Mouse cursor and display mode setting ------ */

static void set_mode(AppleGFXDisplay *d, uint32_t width, uint32_t height)
{
    RvgFrameTargetConfig target_config = {
        .struct_size = sizeof(target_config),
        .width = width,
        .height = height,
        /* The byte order of the surface's pixman x8r8g8b8. */
        .format = RVG_PIXEL_FORMAT_BGRA8_UNORM,
    };
    RvgStatus status;

    assert(bql_locked());
    if (!apple_gfx_dims_valid(width, height)) {
        qemu_log_mask(LOG_GUEST_ERROR,
                      "%s: ignoring invalid mode %" PRIu32 "x%" PRIu32 "\n",
                      __func__, width, height);
        return;
    }
    if (d->surface &&
        width == surface_width(d->surface) &&
        height == surface_height(d->surface)) {
        return;
    }

    /* Any in-flight render/encode/publish job keeps its own retained reference.
     * Bumping mode_gen atomically invalidates every in-flight job on both
     * serial and ping-pong paths (including A->B->A mode switches). */
    apple_gfx_release_targets(d);
    g_clear_pointer(&d->readback, g_free);
    d->readback_bytes = 0;
    d->publish_blocked = false;
    d->dirty_since_ns = 0;
    d->stage1_start_ns = 0;
    d->stage2_start_ns = 0;
    d->stage2_overlap_ns = 0;
    apple_gfx_mode_gen_bump(d);

    d->surface = qemu_create_displaysurface(width, height);
    /* The new surface is blank until a render draws the current frame. */
    d->frame_dirty = true;

    bool want_pingpong = apple_gfx_pingpong_enabled();
    uint32_t want = want_pingpong ? APPLE_GFX_MAX_TARGETS : 1;
    for (uint32_t i = 0; i < want; i++) {
        status = rvg_frame_target_create(d->state->pgdev, &target_config,
                                         &d->targets[i]);
        if (status != RVG_OK) {
            qemu_log_mask(LOG_GUEST_ERROR,
                          "%s: rvg_frame_target_create[%" PRIu32 "](%" PRIu32
                          "x%" PRIu32 "): %s\n", __func__, i, width, height,
                          rvg_status_message(status));
            break;
        }
        d->target_states[i] = RVG_TARGET_IDLE;
        d->target_count++;
    }
    /* C02: deterministic degradation when secondary target allocation fails. */
    if (want_pingpong && d->target_count < 2) {
        d->pingpong_degraded = true;
    }
    d->target = d->targets[0];

    dpy_gfx_replace_surface(d->con, d->surface);
    sinapis_display_mode(d->sinapis_display, width, height);
}

static void apple_gfx_unpause(AppleGFXState *s)
{
    if (s->paused) {
        rvg_device_unpause(s->pgdev);
        s->paused = false;
    }
}

void apple_gfx_drain(AppleGFXState *s)
{
    assert(bql_locked());
    s->quiescing = true;
    /* Pair each pause once before suspend, reset or destruction. */
    apple_gfx_unpause(s);
    for (unsigned port = 0; port < s->num_displays; port++) {
        AppleGFXDisplay *d = &s->displays[port];
        /* Invalidate any in-flight worker so it aborts early without touching
         * stale surface/binding state across pause, reset, or snapshot load. */
        apple_gfx_mode_gen_bump(d);
        AIO_WAIT_WHILE(qemu_get_aio_context(),
                       d->rendering || d->encoding || d->publishing);
        apple_gfx_clear_ready(d);
        for (uint32_t i = 0; i < APPLE_GFX_MAX_TARGETS; i++) {
            d->target_states[i] = RVG_TARGET_IDLE;
        }
        d->encoding_target = NULL;
        d->publishing_target = NULL;
        d->encoding_target_idx = -1;
        d->publishing_target_idx = -1;
        g_clear_pointer(&d->readback, g_free);
        d->readback_bytes = 0;
        d->publish_blocked = false;
        d->dirty_since_ns = 0;
        d->stage1_start_ns = 0;
        d->stage2_start_ns = 0;
        d->stage2_overlap_ns = 0;
        if (d->force_update) {
            d->force_update = false;
            graphic_hw_update_done(d->con);
        }
    }
}

#define APPLE_GFX_MAPPER_MAX (64 * MiB)

static int apple_gfx_save_mapper(AppleGFXState *s)
{
#ifdef RVG_IOSURFACE_SNAPSHOT_VERSION
    RvgBytes state = { 0 };

    if (!s->mapper_blob) {
        if (rvg_iosurface_device_save(s->mapper, &state) != RVG_OK ||
            !state.length || state.length > APPLE_GFX_MAPPER_MAX) {
            rvg_bytes_free(state);
            error_report("apple-gfx: cannot snapshot the IOSurface mapper");
            return -EIO;
        }
        s->mapper_size = state.length;
        s->mapper_blob = g_memdup2(state.data, state.length);
        rvg_bytes_free(state);
    }
#else
    if (s->mapper_used) {
        error_report("apple-gfx: active IOSurfaces need a snapshot-capable renderer");
        return -ENOTSUP;
    }
#endif
    /*
     * The GPU has stopped and the mapper has joined its hardware queue.
     * Deliver their last IRQs before the interrupt controller is saved.
     * Only main-loop BHs decrement the count, under the BQL.
     */
    AIO_WAIT_WHILE(qemu_get_aio_context(), qatomic_read(&s->irq_pending));
    return 0;
}

static int apple_gfx_suspend(AppleGFXState *s)
{
    if (s->resume_pending) {
        return 0; /* Still paused with accepted GPU and mapper blobs. */
    }
    if (!s->suspended.data) {
        apple_gfx_drain(s);
        rvg_device_will_suspend(s->pgdev);
        if (rvg_device_finish_suspend(s->pgdev, &s->suspended) != RVG_OK) {
            return -EIO;
        }
        /*
         * finish_suspend drops the FIFOs but retains the root node.
         * If did_resume replaces a live root, its teardown clears the
         * newly restored FIFO enable and interrupt state. Drop the old
         * root before restoring any registers, including on save + cont.
         */
        rvg_device_stop(s->pgdev);
    }
    return apple_gfx_save_mapper(s);
}

static void apple_gfx_restart_frames(AppleGFXState *s)
{
    assert(bql_locked());
    g_clear_pointer(&s->mapper_blob, g_free);
    s->quiescing = false;
    for (unsigned port = 0; port < s->num_displays; port++) {
        AppleGFXDisplay *d = &s->displays[port];

        d->publish_blocked = false;
        d->dirty_since_ns = 0;
        if (d->cursor_pending) {
            update_cursor(d);
        }
        /* C04: force one valid refresh after resume/restore even if guest is idle. */
        sinapis_display_invalidate(d->sinapis_display);
        new_frame_handler_bh(d);
    }
}

static int apple_gfx_prepare_resume(AppleGFXState *s, const uint8_t *data,
                                    size_t len)
{
    /* Drop any live root before will_resume restores FIFO enable and IRQs,
     * covering both save+cont and cross-process -loadvm. */
    rvg_device_stop(s->pgdev);
    if (rvg_device_will_resume(s->pgdev, data, len, NULL) != RVG_OK) {
        return -EINVAL;
    }
    s->resume_pending = true;
    return 0;
}

static int apple_gfx_vm_changed(void *opaque, bool running, RunState state)
{
    AppleGFXState *s = opaque;

    /* A normal pause keeps the FIFOs and guest task mappings alive. */
    if (!running && state == RUN_STATE_PAUSED && !migration_is_running()) {
        if (!s->paused && !s->suspended.data && !s->resume_pending) {
            apple_gfx_drain(s);
            rvg_device_pause(s->pgdev);
            s->paused = true;
        }
        return 0;
    }
    if (running && s->paused) {
        apple_gfx_unpause(s);
        apple_gfx_restart_frames(s);
        return 0;
    }
    if (!running && (state == RUN_STATE_SAVE_VM || state == RUN_STATE_PAUSED ||
                     state == RUN_STATE_FINISH_MIGRATE)) {
        return apple_gfx_suspend(s);
    }
    if (running && s->suspended.data) {
        int ret = apple_gfx_prepare_resume(s, s->suspended.data,
                                           s->suspended.length);
        rvg_bytes_free(s->suspended);
        s->suspended = (RvgBytes) { 0 };
        if (ret < 0) {
            return ret;
        }
    }
    /* did_resume starts FIFOs and raises an IRQ. Wait for all VMState
     * sections to load and for cont when the VM was paused. */
    if (running && s->resume_pending) {
        s->resume_pending = false;
        rvg_device_did_resume(s->pgdev);
        apple_gfx_restart_frames(s);
    }
    return 0;
}

/*
 * A savevm of a stopped VM gets no further VM stop notification. Quiesce
 * before RAM iteration so task flushes and completion stamps are included.
 * Live migration of a running VM still suspends at FINISH_MIGRATE.
 */
static int apple_gfx_precopy(NotifierWithReturn *n, void *data, Error **errp)
{
    AppleGFXState *s = container_of(n, AppleGFXState, precopy);
    PrecopyNotifyData *event = data;

    if (event->reason == PRECOPY_NOTIFY_SETUP && !runstate_is_running() &&
        apple_gfx_suspend(s) < 0) {
        error_setg(errp, "apple-gfx: failed to suspend before RAM save");
        return -EIO;
    }
    return 0;
}

static int apple_gfx_pre_save(void *opaque)
{
    AppleGFXState *s = opaque;

    if (s->resume_pending) {
        return 0; /* Still paused with the original blobs and display modes. */
    }
    if (apple_gfx_suspend(s) < 0 || !s->suspended.length ||
        s->suspended.length > sizeof(s->blob)) {
        return -EIO;
    }
    s->blob_size = s->suspended.length;
    memcpy(s->blob, s->suspended.data, s->blob_size);
    memset(s->blob + s->blob_size, 0, sizeof(s->blob) - s->blob_size);
    for (unsigned port = 0; port < s->num_displays; port++) {
        AppleGFXDisplay *display = &s->displays[port];
        DisplaySurface *surface = display->surface;
        display->saved_width = surface ? surface_width(surface) : 0;
        display->saved_height = surface ? surface_height(surface) : 0;
    }
    return 0;
}

static int apple_gfx_pre_load(void *opaque)
{
    AppleGFXState *s = opaque;

    g_clear_pointer(&s->mapper_blob, g_free);

    apple_gfx_drain(s);
    /* The incoming blob supersedes any local pause, even without a reset. */
    s->resume_pending = false;
    rvg_bytes_free(s->suspended);
    s->suspended = (RvgBytes) { 0 };
    return 0;
}

static int apple_gfx_post_load(void *opaque, int version_id)
{
    AppleGFXState *s = opaque;

    if (!s->blob_size || s->blob_size > sizeof(s->blob)) {
        return -EINVAL;
    }
#ifdef RVG_IOSURFACE_SNAPSHOT_VERSION
    /* Rebind guest physical pages before the root FIFO and displays resume. */
    if (rvg_iosurface_device_load(s->mapper, s->mapper_blob,
                                  s->mapper_size) != RVG_OK) {
        error_report("apple-gfx: invalid IOSurface mapper state");
        return -EINVAL;
    }
#endif
    for (unsigned port = 0; port < s->num_displays; port++) {
        AppleGFXDisplay *display = &s->displays[port];
        uint32_t width = display->saved_width, height = display->saved_height;

        if (!!width != !!height || width > 8192 || height > 8192) {
            return -EINVAL;
        }
        if (width) {
            set_mode(display, width, height);
        } else if (display->surface) {
            apple_gfx_release_targets(display);
            g_clear_pointer(&display->readback, g_free);
            display->readback_bytes = 0;
            apple_gfx_mode_gen_bump(display);
            display->surface = NULL;
            dpy_gfx_replace_surface(display->con, NULL);
        }
        sinapis_display_mode(display->sinapis_display, width, height);
        sinapis_display_invalidate(display->sinapis_display);
    }
    return apple_gfx_prepare_resume(s, s->blob, s->blob_size);
}

static const VMStateDescription vmstate_apple_display = {
    .name = "apple-gfx/display",
    .version_id = 1,
    .minimum_version_id = 1,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32(saved_width, AppleGFXDisplay),
        VMSTATE_UINT32(saved_height, AppleGFXDisplay),
        VMSTATE_END_OF_LIST()
    },
};

#ifdef RVG_IOSURFACE_SNAPSHOT_VERSION
static bool mapper_size_valid(void *opaque, int version_id)
{
    AppleGFXState *s = opaque;

    return s->mapper_size && s->mapper_size <= APPLE_GFX_MAPPER_MAX;
}
#endif

const VMStateDescription vmstate_apple_gfx = {
    .name = "apple-gfx",
    .version_id = 1,
    .minimum_version_id = 1,
    .pre_save = apple_gfx_pre_save,
    .pre_load = apple_gfx_pre_load,
    .post_load = apple_gfx_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_UINT32_EQUAL(num_displays, AppleGFXState, NULL),
        VMSTATE_STRUCT_ARRAY(displays, AppleGFXState, RVG_MAX_DISPLAY_PORTS,
                             1, vmstate_apple_display, AppleGFXDisplay),
        VMSTATE_UINT32(blob_size, AppleGFXState),
        VMSTATE_BUFFER(blob, AppleGFXState),
#ifdef RVG_IOSURFACE_SNAPSHOT_VERSION
        VMSTATE_UINT32(mapper_size, AppleGFXState),
        VMSTATE_VALIDATE("mapper-size", mapper_size_valid),
        VMSTATE_VBUFFER_ALLOC_UINT32(mapper_blob, AppleGFXState, 1, NULL,
                                     mapper_size),
#endif
        VMSTATE_END_OF_LIST()
    },
};

/* A copy of the RvgCursorGlyph, which is borrowed for its callback. */
typedef struct AppleGFXCursorGlyph {
    uint8_t *rgba;
    uint32_t width;
    uint32_t height;
    RvgDisplayCoord hot_spot;
} AppleGFXCursorGlyph;

static void set_cursor_glyph(AppleGFXDisplay *d,
                             const AppleGFXCursorGlyph *glyph)
{
    const uint8_t *px_data = glyph->rgba;
    uint32_t *dest_px;

    /* An RvgCursorGlyph has 32 bits a pixel, and width * 4 bytes a row. */
    trace_apple_gfx_cursor_set(32, glyph->width, glyph->height);

    if (d->cursor) {
        cursor_unref(d->cursor);
        d->cursor = NULL;
    }

    d->cursor = cursor_alloc(glyph->width, glyph->height);
    d->cursor->hot_x = glyph->hot_spot.x;
    d->cursor->hot_y = glyph->hot_spot.y;

    dest_px = d->cursor->data;
    for (uint32_t y = 0; y < glyph->height; ++y) {
        for (uint32_t x = 0; x < glyph->width; ++x) {
            /*
             * RvgCursorGlyph's red & blue channels are swapped compared to
             * QEMUCursor's.
             */
            *dest_px =
                (px_data[0] << 16u) |
                (px_data[1] <<  8u) |
                (px_data[2] <<  0u) |
                (px_data[3] << 24u);
            ++dest_px;
            px_data += 4;
        }
    }
    dpy_cursor_define(d->con, d->cursor);
    update_cursor(d);
}

/* ------ Input from the displays' windows ------ */

/* The most wheel notches one scroll event sends the guest, on each axis. */
#define APPLE_GFX_WHEEL_MAX_NOTCHES 256

static void apple_gfx_input_pointer(AppleGFXDisplay *d, uint16_t x,
                                    uint16_t y, uint16_t width,
                                    uint16_t height, uint32_t buttons)
{
    static uint32_t button_map[INPUT_BUTTON__MAX] = {
        [INPUT_BUTTON_LEFT] = RVG_WINDOW_BUTTON_LEFT,
        [INPUT_BUTTON_RIGHT] = RVG_WINDOW_BUTTON_RIGHT,
        [INPUT_BUTTON_MIDDLE] = RVG_WINDOW_BUTTON_MIDDLE,
        [INPUT_BUTTON_SIDE] = RVG_WINDOW_BUTTON_SIDE,
        [INPUT_BUTTON_EXTRA] = RVG_WINDOW_BUTTON_EXTRA,
    };
    AppleGFXState *s = d->state;

    /* QEMU's input layer does not clamp absolute axes. */
    width = MAX(width, 1);
    height = MAX(height, 1);
    qemu_input_queue_abs(d->con, INPUT_AXIS_X, MIN(x, width - 1), 0, width);
    qemu_input_queue_abs(d->con, INPUT_AXIS_Y, MIN(y, height - 1), 0, height);
    qemu_input_update_buttons(d->con, button_map, s->input_buttons, buttons);
    s->input_buttons = buttons;
    qemu_input_event_sync();
}

/*
 * @notches wheel notches on one axis: a press and release of @up for each
 * notch above 0, of @down for each below.
 */
static void apple_gfx_input_wheel_axis(AppleGFXDisplay *d, int32_t notches,
                                       InputButton up, InputButton down)
{
    InputButton button = notches > 0 ? up : down;
    int64_t count = MIN(ABS((int64_t)notches), APPLE_GFX_WHEEL_MAX_NOTCHES);

    for (int64_t i = 0; i < count; i++) {
        qemu_input_queue_btn(d->con, button, true);
        qemu_input_queue_btn(d->con, button, false);
        qemu_input_event_sync();
    }
}

/* A scroll event as wheel notches, up and left above 0. */
static void apple_gfx_input_scroll(AppleGFXDisplay *d,
                                   const RvgWindowScroll *scroll)
{
    apple_gfx_input_wheel_axis(d, scroll->notches_dy,
                               INPUT_BUTTON_WHEEL_UP,
                               INPUT_BUTTON_WHEEL_DOWN);
    apple_gfx_input_wheel_axis(d, scroll->notches_dx,
                               INPUT_BUTTON_WHEEL_LEFT,
                               INPUT_BUTTON_WHEEL_RIGHT);
}

static void apple_gfx_input_key(AppleGFXDisplay *d, uint16_t usage,
                                bool down)
{
    QKeyCode qcode = 0;

    if (usage < qemu_input_map_usb_to_qcode_len) {
        qcode = qemu_input_map_usb_to_qcode[usage];
    }
    if (qcode == 0) {
        return;
    }
    /*
     * At once, as QEMU's cocoa, GTK and SDL displays send keys: no delay
     * between them, which a person's keys, far apart, do not need to fit the
     * USB keyboard's queue of 16 scancodes.
     */
    qemu_input_event_send_key_qcode(d->con, qcode, down);
}

static void apple_gfx_input_close(void)
{
    /* As QEMU's own windows do: closing one powers the VM off. */
    shutdown_action = SHUTDOWN_ACTION_POWEROFF;
    qemu_system_shutdown_request(SHUTDOWN_CAUSE_HOST_UI);
}

/* ------ Callbacks' work under the BQL ------ */

typedef enum AppleGFXEventKind {
    APPLE_GFX_EVENT_CURSOR_GLYPH,
    APPLE_GFX_EVENT_CURSOR_SHOW,
    APPLE_GFX_EVENT_CURSOR_MOVE,
    APPLE_GFX_EVENT_POINTER,
    APPLE_GFX_EVENT_SCROLL,
    APPLE_GFX_EVENT_KEY,
    APPLE_GFX_EVENT_CLOSE,
} AppleGFXEventKind;

struct AppleGFXEvent {
    QSIMPLEQ_ENTRY(AppleGFXEvent) next;
    AppleGFXDisplay *d;
    AppleGFXEventKind kind;
    union {
        AppleGFXCursorGlyph glyph;
        bool show;
        struct {
            uint16_t x;
            uint16_t y;
            uint16_t width;
            uint16_t height;
            uint32_t buttons;
        } pointer;
        RvgWindowScroll scroll;
        struct {
            uint16_t usage;
            bool down;
        } key;
    };
};

static AppleGFXEvent *apple_gfx_event_new(AppleGFXDisplay *d,
                                          AppleGFXEventKind kind)
{
    AppleGFXEvent *event = g_new0(AppleGFXEvent, 1);

    event->d = d;
    event->kind = kind;
    return event;
}

/*
 * Queues @event behind every earlier one, on any thread. One-shot BHs
 * scheduled together run in the reverse order, so each device has one BH,
 * which runs its events in the order they were queued.
 */
static void apple_gfx_event_push(AppleGFXEvent *event)
{
    AppleGFXState *s = event->d->state;

    WITH_QEMU_LOCK_GUARD(&s->event_lock) {
        QSIMPLEQ_INSERT_TAIL(&s->events, event, next);
    }
    qemu_bh_schedule(s->event_bh);
}

static void apple_gfx_event_run(AppleGFXEvent *event)
{
    AppleGFXDisplay *d = event->d;

    switch (event->kind) {
    case APPLE_GFX_EVENT_CURSOR_GLYPH:
        set_cursor_glyph(d, &event->glyph);
        g_free(event->glyph.rgba);
        break;
    case APPLE_GFX_EVENT_CURSOR_SHOW:
        d->cursor_show = event->show;
        update_cursor(d);
        break;
    case APPLE_GFX_EVENT_CURSOR_MOVE:
        update_cursor(d);
        break;
    case APPLE_GFX_EVENT_POINTER:
        apple_gfx_input_pointer(d, event->pointer.x, event->pointer.y,
                                event->pointer.width, event->pointer.height,
                                event->pointer.buttons);
        break;
    case APPLE_GFX_EVENT_SCROLL:
        apple_gfx_input_scroll(d, &event->scroll);
        break;
    case APPLE_GFX_EVENT_KEY:
        apple_gfx_input_key(d, event->key.usage, event->key.down);
        break;
    case APPLE_GFX_EVENT_CLOSE:
        apple_gfx_input_close();
        break;
    default:
        g_assert_not_reached();
    }
}

static void apple_gfx_event_bh(void *opaque)
{
    AppleGFXState *s = opaque;
    AppleGFXEvent *event;

    assert(bql_locked());
    /* One at a time, so a nested run still takes them in order. */
    for (;;) {
        WITH_QEMU_LOCK_GUARD(&s->event_lock) {
            event = QSIMPLEQ_FIRST(&s->events);
            if (event) {
                QSIMPLEQ_REMOVE_HEAD(&s->events, next);
            }
        }
        if (event == NULL) {
            break;
        }
        apple_gfx_event_run(event);
        g_free(event);
    }
}

/* ------ Memory-mapped device I/O operations ------ */

/*
 * The vCPU calls the library itself. An access waits only on the library's
 * own threads, and they never wait on QEMU: the device's one callback,
 * raise_interrupt, schedules a BH and returns, and the display callback that
 * takes the BQL, mode_change, runs on the library's display thread, which no
 * access waits for. So an access may run under the BQL, and it needs none.
 */
static uint64_t apple_gfx_read(void *opaque, hwaddr offset, unsigned size)
{
    AppleGFXState *s = opaque;
    uint64_t value = rvg_device_mmio_read(s->pgdev, offset);

    trace_apple_gfx_read(offset, value);
    return value;
}

static void apple_gfx_write(void *opaque, hwaddr offset, uint64_t val,
                            unsigned size)
{
    AppleGFXState *s = opaque;

    rvg_device_mmio_write(s->pgdev, offset, val);
    trace_apple_gfx_write(offset, val);
    /* Outside the library's call, as the hook may take the BQL */
    if (s->mmio_written) {
        s->mmio_written(s, offset, val);
    }
}

static const MemoryRegionOps apple_gfx_ops = {
    .read = apple_gfx_read,
    .write = apple_gfx_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = {
        .min_access_size = 4,
        .max_access_size = 8,
    },
    .impl = {
        .min_access_size = 4,
        .max_access_size = 4,
    },
};

/* ------ Initialisation and startup ------ */

void apple_gfx_common_init(Object *obj, AppleGFXState *s, const char *obj_name)
{
    for (uint32_t i = 0; i < RVG_MAX_DISPLAY_PORTS; i++) {
        AppleGFXDisplay *d = &s->displays[i];
        d->sinapis_display = -1;
        d->encoding_target_idx = -1;
        d->publishing_target_idx = -1;
        d->ready_target_idx = -1;
        atomic_init(&d->mode_gen, 0);
    }
    trace_apple_gfx_common_init(obj_name, RVG_DEVICE_MMIO_SIZE);
    memory_region_init_io(&s->iomem_gfx, obj, &apple_gfx_ops, s, obj_name,
                          RVG_DEVICE_MMIO_SIZE);
    /*
     * The library accepts concurrent accesses. KVM and vresearch101 TCG
     * can dispatch individual registers without the BQL. IRQs always go
     * through the main loop, including callbacks made on a vCPU thread.
     */
    memory_region_enable_lockless_io(&s->iomem_gfx);

}

typedef struct AppleGFXMemoryWalk {
    GArray *ranges;
    GArray *files; /* NULL when the caller wants none */
} AppleGFXMemoryWalk;

/*
 * The file behind the guest RAM at @host in @mr's RAM block, for the
 * library's views of guest pages: a shared mapping of a file, in pages of
 * the host's size, which a view can map again. Any other RAM has none
 * (fd -1): anonymous memory; a private mapping, whose pages the guest's
 * writes copy away from the file; and huge pages, which a view of one guest
 * page cannot map.
 */
static RvgMemoryRangeFile apple_gfx_memory_range_file(const MemoryRegion *mr,
                                                      void *host)
{
    RAMBlock *rb = mr->ram_block;
    RvgMemoryRangeFile file = { .fd = -1 };
    int fd = memory_region_get_fd(mr);

    if (fd >= 0 && qemu_ram_is_shared(rb) &&
        qemu_ram_pagesize(rb) == qemu_real_host_page_size()) {
        file.fd = fd;
        file.offset = qemu_ram_block_host_offset(rb, host) +
                      qemu_ram_get_fd_offset(rb);
    }
    return file;
}

static bool apple_gfx_add_memory_range(Int128 start, Int128 len,
                                       const MemoryRegion *mr,
                                       hwaddr offset_in_region, void *opaque)
{
    AppleGFXMemoryWalk *walk = opaque;

    if (memory_access_is_direct(mr, true, MEMTXATTRS_UNSPECIFIED)) {
        /*
         * A range can begin partway into its region: q35's RAM above 4 GiB
         * is an alias of the RAM block past the part below 4 GiB.
         */
        void *host = (uint8_t *)memory_region_get_ram_ptr(mr) +
                     offset_in_region;
        RvgMemoryRange range = {
            .physical_address = int128_get64(start),
            .physical_length = int128_get64(len),
            .host_address = host,
        };
        RvgMemoryRangeFile file = { .fd = -1 };

        if (walk->files) {
            file = apple_gfx_memory_range_file(mr, host);
            g_array_append_val(walk->files, file);
        }
        g_array_append_val(walk->ranges, range);
        trace_apple_gfx_memory_range(range.physical_address,
                                     range.physical_length, host, file.fd,
                                     file.offset);
    }
    return false;
}

GArray *apple_gfx_new_memory_ranges(GArray **files)
{
    AppleGFXMemoryWalk walk = {
        .ranges = g_array_new(false, false, sizeof(RvgMemoryRange)),
    };
    FlatView *fv = address_space_to_flatview(&address_space_memory);

    if (files) {
        walk.files = g_array_new(false, false, sizeof(RvgMemoryRangeFile));
        *files = walk.files;
    }
    flatview_for_each_range(fv, apple_gfx_add_memory_range, &walk);
    return walk.ranges;
}

/*
 * The files the device's config names for the guest's RAM: all of them, or
 * NULL when a range has none, as vmapple's anonymous RAM on macOS has none.
 * On Linux the library builds its views of guest pages from these files, so
 * there a range without one fails the realize.
 */
static bool apple_gfx_memory_files(GArray *ranges, GArray *files,
                                   const RvgMemoryRangeFile **memory_files,
                                   Error **errp)
{
    guint i;

    for (i = 0; i < files->len; i++) {
        if (g_array_index(files, RvgMemoryRangeFile, i).fd < 0) {
#ifdef CONFIG_LINUX
            error_setg(errp, "apple-gfx: guest RAM at 0x%" PRIx64 " is not a "
                       "shared file mapping in pages of the host's size",
                       g_array_index(ranges, RvgMemoryRange,
                                     i).physical_address);
            error_append_hint(errp, "Back the machine's RAM with -object "
                              "memory-backend-memfd,share=on,id=<id> and "
                              "-machine memory-backend=<id>, without "
                              "hugetlb.\n");
            return false;
#else
            *memory_files = NULL;
            return true;
#endif
        }
    }
    *memory_files = (const RvgMemoryRangeFile *)files->data;
    return true;
}

/*
 * The display's callbacks. The library calls them on its display thread,
 * one at a time, in the order the guest's display events came.
 */
static void apple_gfx_new_frame_cb(void *ctx)
{
    AppleGFXDisplay *d = ctx;

    if (G_UNLIKELY(sinapis_display_timing_enabled())) {
        int64_t now = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
        int64_t prev = qatomic_xchg(&d->last_cb_ns, now);
        qatomic_set(&d->last_cb_interval_ns, prev ? (now - prev) : 0);
    }
    trace_apple_gfx_new_frame();
    aio_bh_schedule_oneshot(qemu_get_aio_context(), new_frame_handler_bh, d);
}

static void apple_gfx_mode_change_cb(void *ctx, uint16_t width,
                                     uint16_t height, uint32_t pixel_format)
{
    AppleGFXDisplay *d = ctx;

    trace_apple_gfx_mode_change(width, height);

    /*
     * Synchronous, so that the surface is in place before any BH scheduled
     * after it runs.
     */
    BQL_LOCK_GUARD();
    set_mode(d, width, height);
}

static void apple_gfx_cursor_glyph_cb(void *ctx, const RvgCursorGlyph *glyph)
{
    AppleGFXDisplay *d = ctx;
    AppleGFXEvent *event = apple_gfx_event_new(d,
                                               APPLE_GFX_EVENT_CURSOR_GLYPH);
    /* height rows of width * 4 bytes */
    size_t length = (size_t)glyph->width * 4 * glyph->height;

    event->glyph.width = glyph->width;
    event->glyph.height = glyph->height;
    event->glyph.hot_spot = glyph->hot_spot;
    event->glyph.rgba = g_malloc0(length);
    memcpy(event->glyph.rgba, glyph->rgba, MIN(glyph->rgba_length, length));
    apple_gfx_event_push(event);
}

/* show is the guest's byte: any value but 0 shows the cursor. */
static void apple_gfx_cursor_show_cb(void *ctx, uint8_t show)
{
    AppleGFXDisplay *d = ctx;
    AppleGFXEvent *event = apple_gfx_event_new(d, APPLE_GFX_EVENT_CURSOR_SHOW);

    trace_apple_gfx_cursor_show(show);
    event->show = show != 0;
    apple_gfx_event_push(event);
}

static void apple_gfx_cursor_move_cb(void *ctx)
{
    AppleGFXDisplay *d = ctx;

    trace_apple_gfx_cursor_move();
    apple_gfx_event_push(apple_gfx_event_new(d, APPLE_GFX_EVENT_CURSOR_MOVE));
}

/*
 * The window's callbacks. The library calls them on its window thread, never
 * one of QEMU's: on macOS the process's main thread, which QEMU leaves in its
 * run loop under -display none, and on Linux the library's own
 * reims-vgpu.ui thread. Neither holds the BQL, so they only queue the input
 * under the event lock for the BH, which runs it under the BQL, and never
 * block.
 */
static void apple_gfx_window_pointer_cb(void *ctx, uint16_t x, uint16_t y,
                                        uint16_t width, uint16_t height,
                                        uint32_t buttons)
{
    AppleGFXEvent *event = apple_gfx_event_new(ctx, APPLE_GFX_EVENT_POINTER);

    event->pointer.x = x;
    event->pointer.y = y;
    event->pointer.width = width;
    event->pointer.height = height;
    event->pointer.buttons = buttons;
    apple_gfx_event_push(event);
}

static void apple_gfx_window_scroll_cb(void *ctx,
                                       const RvgWindowScroll *scroll)
{
    AppleGFXEvent *event = apple_gfx_event_new(ctx, APPLE_GFX_EVENT_SCROLL);

    /* The fields the library's version has; the rest stay 0. */
    memcpy(&event->scroll, scroll,
           MIN(scroll->struct_size, sizeof(event->scroll)));
    apple_gfx_event_push(event);
}

/* usage is a USB HID keyboard usage (page 0x07). */
static void apple_gfx_window_key_cb(void *ctx, uint16_t usage, bool down)
{
    AppleGFXEvent *event = apple_gfx_event_new(ctx, APPLE_GFX_EVENT_KEY);

    event->key.usage = usage;
    event->key.down = down;
    apple_gfx_event_push(event);
}

static void apple_gfx_window_close_cb(void *ctx)
{
    apple_gfx_event_push(apple_gfx_event_new(ctx, APPLE_GFX_EVENT_CLOSE));
}

static RvgDisplayMode *apple_gfx_new_display_modes(
    const AppleGFXDisplayMode display_modes[], uint32_t display_mode_count)
{
    RvgDisplayMode *modes = g_new0(RvgDisplayMode, display_mode_count);

    for (unsigned i = 0; i < display_mode_count; i++) {
        const AppleGFXDisplayMode *mode = &display_modes[i];

        trace_apple_gfx_display_mode(i, mode->width_px, mode->height_px);

        modes[i] = (RvgDisplayMode) {
            .width = mode->width_px,
            .height = mode->height_px,
            .refresh_rate_hz = mode->refresh_rate_hz,
        };
    }

    return modes;
}

/*
 * Window mode: under -display none, QEMU shows no display of its own, and the
 * library opens a window for each, unless REIMS_VGPU_WINDOW is "0".
 */
static bool apple_gfx_window_wanted(void)
{
    static bool reported;
    DisplayOptions *options = qmp_query_display_options(&error_abort);
    bool window = options->type == DISPLAY_TYPE_NONE &&
                  g_strcmp0(g_getenv("REIMS_VGPU_WINDOW"), "0") != 0;

    qapi_free_DisplayOptions(options);
    if (window && !reported) {
        reported = true;
        info_report("apple-gfx: -display none: each display opens a window "
                    "of its own; REIMS_VGPU_WINDOW=0 keeps QEMU headless");
    }
    return window;
}

static void apple_gfx_events_free(AppleGFXState *s)
{
    AppleGFXEvent *event;

    while ((event = QSIMPLEQ_FIRST(&s->events)) != NULL) {
        QSIMPLEQ_REMOVE_HEAD(&s->events, next);
        if (event->kind == APPLE_GFX_EVENT_CURSOR_GLYPH) {
            g_free(event->glyph.rgba);
        }
        g_free(event);
    }
}

/*
 * The whole millimetres a macOS guest is told a mode @width pixels wide is
 * across at @ppi pixels per inch: the library tells it width / (ppi /
 * 25.46) millimetres, which the display's settings page holds as a float
 * and in whole millimetres, rounded to nearest, in 16 bits.
 */
static uint64_t apple_gfx_guest_millimeters(int width, int ppi)
{
    float millimeters = width / (ppi / 25.46);

    return (uint64_t)((double)millimeters + 0.5);
}

/*
 * The whole centimetres a macOS guest reads a mode @width pixels wide as,
 * told @ppi pixels per inch: its whole millimetres, rounded up to whole
 * centimetres.
 */
static uint64_t apple_gfx_guest_centimeters(int width, int ppi)
{
    return (apple_gfx_guest_millimeters(width, ppi) + 9) / 10;
}

/*
 * Whether the scale a macOS guest runs a mode @width pixels wide at, told
 * @ppi pixels per inch, is not known from the density. Measured on macOS
 * 13.6, the guest runs HiDPI from 2021 pixels across 35 whole centimetres
 * (146.667 ppi), for modes from 1920 pixels wide and 29 cm, and 1x at up to
 * 3811 pixels across 66 (146.666 ppi), for modes up to 3811 pixels wide.
 * Modes of other widths need not follow it: a mode 5832 pixels wide ran
 * HiDPI at 128.8 ppi, and 1280x800 ran 1x at 216.7 ppi across 15 cm. A
 * width of more than 65535 millimetres, which the settings page's 16 bits
 * do not hold, was not measured either.
 */
static bool apple_gfx_guest_scale_unknown(int width, int ppi)
{
    uint64_t cm = apple_gfx_guest_centimeters(width, ppi);
    uint64_t w = width;

    if (cm == 0 || apple_gfx_guest_millimeters(width, ppi) > UINT16_MAX) {
        return true;
    }
    if (w * 35 >= 2021 * cm) {
        return width < 1920 || cm < 29;
    }
    return width > 3811 || w * 66 > 3811 * cm;
}

/*
 * The mode a window display offers the guest first, from the resolution
 * property: NULL is 1920x1080, "host" is none (0x0: the host screen's own
 * modes, at its density), else "<width>x<height>", each 1 to 65535 pixels,
 * optionally followed by "@<ppi>", the density the guest is told for the
 * mode, 1 to 65535 pixels per inch, refused where the scale the guest runs
 * the mode at is not known from it. Without it *ppi is 0, which the library
 * takes as its 1x density. Only this mode is checked: the smaller modes
 * offered with it are told the same size.
 */
static bool apple_gfx_parse_resolution(const char *str, uint16_t *width,
                                       uint16_t *height, double *ppi,
                                       Error **errp)
{
    const char *endptr;
    int w, h, p = 0;

    *ppi = 0;
    if (str == NULL) {
        *width = 1920;
        *height = 1080;
        return true;
    }
    if (strcmp(str, "host") == 0) {
        *width = 0;
        *height = 0;
        return true;
    }
    if (qemu_strtoi(str, &endptr, 10, &w) || w <= 0 || w > UINT16_MAX ||
        *endptr != 'x' ||
        qemu_strtoi(endptr + 1, &endptr, 10, &h) || h <= 0 ||
        h > UINT16_MAX ||
        (*endptr == '@' &&
         (qemu_strtoi(endptr + 1, NULL, 10, &p) || p <= 0 ||
          p > UINT16_MAX)) ||
        (*endptr != '@' && *endptr != '\0')) {
        error_setg(errp, "apple-gfx: resolution must be <width>x<height>, "
                   "each 1 to 65535 pixels, optionally followed by @<ppi>, "
                   "1 to 65535, or host, not '%s'", str);
        return false;
    }
    if (p != 0 && apple_gfx_guest_scale_unknown(w, p)) {
        error_setg(errp, "apple-gfx: resolution '%s' tells a macOS guest "
                   "%d pixels across %" PRIu64 " cm, where the scale it runs "
                   "is not known from the density; choose another density",
                   str, w, apple_gfx_guest_centimeters(w, p));
        return false;
    }
    *width = w;
    *height = h;
    *ppi = p;
    return true;
}

bool apple_gfx_common_realize(AppleGFXState *s, DeviceState *dev,
                              RvgDeviceConfig *config, Error **errp)
{
    static const char display_name[] = "Sinapis Display";
#ifdef _WIN32
    g_autofree SinapisMemorySection *sections = NULL;
#endif
    g_autoptr(GArray) memory_ranges = NULL;
    g_autoptr(GArray) memory_files = NULL;
    g_autofree RvgDisplayMode *modes = NULL;
    const AppleGFXDisplayMode *display_modes = apple_gfx_default_modes;
    uint32_t num_display_modes = ARRAY_SIZE(apple_gfx_default_modes);
    bool modes_property = s->display_modes != NULL &&
                          s->num_display_modes > 0;
    RvgMemoryMap memory_map;
    RvgDisplayCallbacks display_callbacks = {
        .struct_size = sizeof(display_callbacks),
        .mode_change = apple_gfx_mode_change_cb,
        .new_frame = apple_gfx_new_frame_cb,
        .cursor_glyph = apple_gfx_cursor_glyph_cb,
        .cursor_show = apple_gfx_cursor_show_cb,
        .cursor_move = apple_gfx_cursor_move_cb,
    };
    RvgWindowCallbacks window_callbacks = {
        .struct_size = sizeof(window_callbacks),
        .pointer = apple_gfx_window_pointer_cb,
        .key = apple_gfx_window_key_cb,
        .close = apple_gfx_window_close_cb,
        .scroll = apple_gfx_window_scroll_cb,
    };
    /*
     * Unless display-modes names some, the library offers the resolution
     * property's mode at 1x or at the density it names, or the host screen's
     * own modes, at the host screen's refresh rate.
     */
    RvgWindowConfig window_config = {
        .struct_size = sizeof(window_config),
        .flags = modes_property ? 0 : RVG_WINDOW_MATCH_HOST_SCREEN,
        .callbacks = &window_callbacks,
    };
    RvgDisplayConfig display_config = {
        .struct_size = sizeof(display_config),
        .name = display_name,
        .name_length = sizeof(display_name) - 1,
        .width_millimeters = 400., /* A 20" display */
        .height_millimeters = 300.,
        .callbacks = &display_callbacks,
    };
    RvgStatus status;
    uint32_t i;

    if (s->num_displays < 1 || s->num_displays > RVG_MAX_DISPLAY_PORTS) {
        error_setg(errp, "apple-gfx: displays must be 1 to %u, not %" PRIu32,
                   RVG_MAX_DISPLAY_PORTS, s->num_displays);
        return false;
    }
    if (!apple_gfx_parse_resolution(s->resolution, &window_config.mode_width,
                                    &window_config.mode_height,
                                    &window_config.mode_pixels_per_inch,
                                    errp)) {
        return false;
    }
    if (!apple_gfx_set_density(s->pixels_per_inch,
                              modes_property ? s->display_modes[0].width_px : 0,
                              modes_property ? s->display_modes[0].height_px : 0,
                              &display_config.width_millimeters,
                              &display_config.height_millimeters)) {
        error_setg(errp, "apple-gfx: pixels-per-inch requires display-modes "
                   "and a density between 1 and 65535");
        return false;
    }

    /* The library copies the ranges, and duplicates the files' descriptors. */
    memory_ranges = apple_gfx_new_memory_ranges(&memory_files);
    if (!apple_gfx_memory_files(memory_ranges, memory_files,
                                &config->memory_files, errp)) {
        return false;
    }
    memory_map = (RvgMemoryMap) {
        .ranges = (const RvgMemoryRange *)memory_ranges->data,
        .range_count = memory_ranges->len,
    };
    config->display_port_count = s->num_displays;
    config->metal_registry_id = 0; /* the system's default Metal device */
    config->memory_map = &memory_map;

    s->pool = thread_pool_new();
    qemu_mutex_init(&s->event_lock);
    QSIMPLEQ_INIT(&s->events);
    s->event_bh = qemu_bh_new(apple_gfx_event_bh, s);
    if (apple_gfx_pingpong_enabled()) {
        /* 2 concurrent workers per display (Stage 1 encode + Stage 2 publish);
         * avoids thread_pool_submit_immediate() shrinking max_threads to 1. */
        if (!thread_pool_set_max_threads(s->pool,
                                         MAX(2, 2 * (int)s->num_displays))) {
            error_setg(errp, "apple-gfx: failed to size render thread pool");
            goto fail;
        }
    }
    s->window = apple_gfx_window_wanted();
    for (i = 0; i < s->num_displays; i++) {
        s->displays[i].state = s;
        s->displays[i].cursor_show = true;
    }

#ifdef _WIN32
    sections = g_new0(SinapisMemorySection, memory_ranges->len);
    for (guint index = 0; index < memory_ranges->len; index++) {
        RvgMemoryRange *range = &g_array_index(memory_ranges, RvgMemoryRange, index);
        ram_addr_t offset;
        RAMBlock *block = qemu_ram_block_from_host(range->host_address, false, &offset);
        if (!block || !(sections[index].handle = sinapis_memory_section(block->mr))) {
            error_setg(errp, "Sinapis GPU requires section-backed guest RAM");
            goto fail;
        }
        sections[index].offset = offset;
    }
    config->memory_files = NULL;
    status = sinapis_rvg_device_create_with_sections(config, sections,
                                                     memory_ranges->len, &s->pgdev);
#else
    status = rvg_device_create(config, &s->pgdev);
#endif
    if (status != RVG_OK) {
        error_setg(errp, "apple-gfx: rvg_device_create: %s",
                   rvg_status_message(status));
        goto fail;
    }

    if (modes_property) {
        trace_apple_gfx_common_realize_modes_property(s->num_display_modes);
        display_modes = s->display_modes;
        num_display_modes = s->num_display_modes;
    }
    if (!s->window || modes_property) {
        modes = apple_gfx_new_display_modes(display_modes, num_display_modes);
    }

    for (i = 0; i < s->num_displays; i++) {
        AppleGFXDisplay *d = &s->displays[i];

        display_callbacks.ctx = d;
        window_callbacks.ctx = d;
        display_config.port = i;
        display_config.window = s->window ? &window_config : NULL;
        /*
         * The macOS guest ignores displays that share a serial number, those
         * of other instances of the device among them, so each display gets
         * a unique one.
         */
        display_config.serial_number = next_pgdisplay_serial_num++;
        status = rvg_display_create(s->pgdev, &display_config, &d->pgdisp);
        if (status != RVG_OK) {
            error_setg(errp, "apple-gfx: rvg_display_create: %s",
                       rvg_status_message(status));
            goto fail;
        }

        /* A window offers its own modes, unless display-modes names some. */
        if (modes) {
            rvg_display_set_modes(d->pgdisp, modes, num_display_modes);
        }
    }

    for (i = 0; i < s->num_displays; i++) {
        s->displays[i].con = graphic_console_init(dev, i,
                                                         &apple_gfx_fb_ops,
                                                         &s->displays[i]);
        s->displays[i].sinapis_display =
            sinapis_display_register(&s->displays[i], apple_gfx_sink_request);
    }

    /* App Nap would slow the VM while no window of QEMU's is seen. */
    apple_gfx_activity_begin();
    s->state_change = qdev_add_vm_change_state_handler(dev, NULL,
                                                       apple_gfx_vm_changed, s);
    s->precopy.notify = apple_gfx_precopy;
    precopy_add_notifier(&s->precopy);
    s->holds_activity = true;
    return true;

fail:
    for (i = s->num_displays; i-- > 0;) {
        rvg_display_release(s->displays[i].pgdisp);
        s->displays[i].pgdisp = NULL;
    }
    rvg_device_release(s->pgdev);
    s->pgdev = NULL;
    thread_pool_free(s->pool);
    s->pool = NULL;
    qemu_bh_delete(s->event_bh);
    s->event_bh = NULL;
    apple_gfx_events_free(s);
    qemu_mutex_destroy(&s->event_lock);
    return false;
}

void apple_gfx_common_finalize(AppleGFXState *s)
{
    if (s->state_change) {
        precopy_remove_notifier(&s->precopy);
        qemu_del_vm_change_state_handler(s->state_change);
        apple_gfx_drain(s);
        rvg_bytes_free(s->suspended);
    }
    for (uint32_t i = 0; i < RVG_MAX_DISPLAY_PORTS; i++) {
        apple_gfx_release_targets(&s->displays[i]);
        sinapis_display_unregister(s->displays[i].sinapis_display);
        s->displays[i].sinapis_display = -1;
        g_clear_pointer(&s->displays[i].readback, g_free);
        s->displays[i].readback_bytes = 0;
    }
    if (sinapis_display_timing_enabled()) {
        sinapis_display_timing_flush();
    }
    g_clear_pointer(&s->mapper_blob, g_free);
    if (s->holds_activity) {
        s->holds_activity = false;
        apple_gfx_activity_end();
    }
}

/* ------ Display mode list device property ------ */

static void apple_gfx_get_display_mode(Object *obj, Visitor *v,
                                       const char *name, void *opaque,
                                       Error **errp)
{
    Property *prop = opaque;
    AppleGFXDisplayMode *mode = object_field_prop_ptr(obj, prop);
    /* 3 uint16s (max 5 digits) + 2 separator characters + nul. */
    char buffer[5 * 3 + 2 + 1];
    char *pos = buffer;

    int rc = snprintf(buffer, sizeof(buffer),
                      "%"PRIu16"x%"PRIu16"@%"PRIu16,
                      mode->width_px, mode->height_px,
                      mode->refresh_rate_hz);
    assert(rc < sizeof(buffer));

    visit_type_str(v, name, &pos, errp);
}

static void apple_gfx_set_display_mode(Object *obj, Visitor *v,
                                       const char *name, void *opaque,
                                       Error **errp)
{
    Property *prop = opaque;
    AppleGFXDisplayMode *mode = object_field_prop_ptr(obj, prop);
    const char *endptr;
    g_autofree char *str = NULL;
    int ret;
    int val;

    if (!visit_type_str(v, name, &str, errp)) {
        return;
    }

    endptr = str;

    ret = qemu_strtoi(endptr, &endptr, 10, &val);
    if (ret || val > UINT16_MAX || val <= 0) {
        error_setg(errp, "width in '%s' must be a decimal integer number"
                         " of pixels in the range 1..65535", name);
        return;
    }
    mode->width_px = val;
    if (*endptr != 'x') {
        goto separator_error;
    }

    ret = qemu_strtoi(endptr + 1, &endptr, 10, &val);
    if (ret || val > UINT16_MAX || val <= 0) {
        error_setg(errp, "height in '%s' must be a decimal integer number"
                         " of pixels in the range 1..65535", name);
        return;
    }
    mode->height_px = val;
    if (*endptr != '@') {
        goto separator_error;
    }

    ret = qemu_strtoi(endptr + 1, &endptr, 10, &val);
    if (ret || val > UINT16_MAX || val <= 0) {
        error_setg(errp, "refresh rate in '%s'"
                         " must be a positive decimal integer (Hertz)", name);
        return;
    }
    mode->refresh_rate_hz = val;
    return;

separator_error:
    error_setg(errp,
               "Each display mode takes the format '<width>x<height>@<rate>'");
}

const PropertyInfo qdev_prop_apple_gfx_display_mode = {
    .type  = "display_mode",
    .description =
        "Display mode in pixels and Hertz, as <width>x<height>@<refresh-rate> "
        "Example: 3840x2160@60",
    .get   = apple_gfx_get_display_mode,
    .set   = apple_gfx_set_display_mode,
};
