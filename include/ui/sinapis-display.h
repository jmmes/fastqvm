/* SPDX-License-Identifier: Apache-2.0 */
#ifndef SINAPIS_DISPLAY_H
#define SINAPIS_DISPLAY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef void (*SinapisDisplayRequest)(void *opaque);
int sinapis_display_register(void *opaque, SinapisDisplayRequest request);
void sinapis_display_unregister(int display);
void sinapis_display_mode(int display, uint32_t width, uint32_t height);
void sinapis_display_invalidate(int display);
bool sinapis_display_watched(int display);
/* Begin schedules its own retry when pacing or outstanding leases block it.
 * Begin/finish run under BQL; the existing render worker converts in between.
 * Finish is required even when rendering failed or the mode changed. */
typedef struct SinapisFrameWrite SinapisFrameWrite;
SinapisFrameWrite *sinapis_display_begin(int display, uint32_t width, uint32_t height);
/* Borrow the exclusive slot until finish, or NULL when scaling is required.
 * On success the renderer must write all rows using the returned pitch. */
uint8_t *sinapis_display_readback(SinapisFrameWrite *write, size_t *stride);
void sinapis_display_convert(SinapisFrameWrite *write, const uint8_t *pixels, size_t stride);
/* Returns the published F7 sequence number (> 0) if committed, or 0 when
 * publication was skipped/rejected (unchanged, unwatched, stale binding, etc.). */
uint64_t sinapis_display_finish(int display, SinapisFrameWrite *write, bool present);

typedef enum SinapisD3D11State {
    SINAPIS_D3D11_IDLE = 0,
    SINAPIS_D3D11_PREPARING = 1,
    SINAPIS_D3D11_READY = 2,
    SINAPIS_D3D11_FAILED = 3,
    SINAPIS_D3D11_RETIRED = 4,
} SinapisD3D11State;

static inline const char *sinapis_d3d11_state_name(int state)
{
    switch (state) {
    case SINAPIS_D3D11_IDLE:
        return "idle";
    case SINAPIS_D3D11_PREPARING:
        return "preparing";
    case SINAPIS_D3D11_READY:
        return "ready";
    case SINAPIS_D3D11_FAILED:
        return "failed";
    case SINAPIS_D3D11_RETIRED:
        return "retired";
    default:
        return "unknown";
    }
}

typedef enum SinapisPublishReason {
    SINAPIS_PUB_NONE = 0,
    SINAPIS_PUB_PUBLISHED = 1,
    SINAPIS_PUB_UNCHANGED = 2,
    SINAPIS_PUB_UNWATCHED = 3,
    SINAPIS_PUB_LEASE_FULL = 4,
    SINAPIS_PUB_STALE_GEN = 5,
    SINAPIS_PUB_READBACK_FAIL = 6,
    SINAPIS_PUB_CANCELLED = 7,
} SinapisPublishReason;

static inline const char *sinapis_pub_reason_name(SinapisPublishReason reason)
{
    switch (reason) {
    case SINAPIS_PUB_PUBLISHED:
        return "PUBLISHED";
    case SINAPIS_PUB_UNCHANGED:
        return "UNCHANGED";
    case SINAPIS_PUB_UNWATCHED:
        return "UNWATCHED";
    case SINAPIS_PUB_LEASE_FULL:
        return "LEASE_FULL";
    case SINAPIS_PUB_STALE_GEN:
        return "STALE_GEN";
    case SINAPIS_PUB_READBACK_FAIL:
        return "READBACK_FAIL";
    case SINAPIS_PUB_CANCELLED:
        return "CANCELLED";
    default:
        return "NONE";
    }
}

typedef struct SinapisDisplayTiming {
    int64_t convert_ns;
    int64_t bound_ns;
    int64_t d3d11_ns;         /* Stage 3 upload (or sync init + upload) */
    int64_t d3d11_device_ns;  /* Stage 1 device init duration (ns) */
    int64_t d3d11_tex_ns;     /* Stage 2 shared texture creation duration (ns) */
    int64_t d3d11_upload_ns;  /* Stage 3 pure UpdateSubresource+KeyedMutex duration (ns) */
    int64_t publish_wait_ns;  /* Time from finish entry to commit/QAPI notify */
    uint64_t published_seq;   /* Published F7 seq (> 0 iff pub_reason == PUBLISHED) */
    uint32_t dirty_w;
    uint32_t dirty_h;
    int d3d11_state;          /* SinapisD3D11State (0=idle..4=retired) */
    SinapisPublishReason pub_reason;
    bool d3d11_ok;
} SinapisDisplayTiming;

uint64_t sinapis_display_finish_ex(int display, SinapisFrameWrite *write,
                                   bool present, SinapisDisplayTiming *timing_out);
SinapisPublishReason sinapis_display_last_begin_reason(int display);
bool sinapis_display_timing_enabled(void);
bool sinapis_display_last_timing(const SinapisFrameWrite *write, SinapisDisplayTiming *out);
void sinapis_display_timing_init_header(const char *header, size_t len);
void sinapis_display_timing_write(const char *line, size_t len, bool force_flush);
void sinapis_display_timing_flush(void);
uint64_t sinapis_display_timing_write_errors(void);
#endif
