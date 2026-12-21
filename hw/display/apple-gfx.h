/*
 * Data structures and functions shared between variants of the apple-gfx
 * display adapter, which drives reims-vgpu's C API (reims_vgpu.h).
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef QEMU_APPLE_GFX_H
#define QEMU_APPLE_GFX_H

#include <stdatomic.h>
#include "system/memory.h"
#include "hw/qdev-properties.h"
#include "ui/surface.h"
#include "block/thread-pool.h"
#include "qemu/queue.h"
#include "qemu/notify.h"
#include "qemu/thread.h"
#include <reims_vgpu.h>

#define TYPE_APPLE_GFX_MMIO         "apple-gfx-mmio"
#define TYPE_APPLE_GFX_PCI          "apple-gfx-pci"

typedef struct AppleGFXDisplayMode {
    uint16_t width_px;
    uint16_t height_px;
    uint16_t refresh_rate_hz;
} AppleGFXDisplayMode;

typedef struct AppleGFXState AppleGFXState;

#define APPLE_GFX_MAX_TARGETS 3

/* BQL-owned lifecycle state of each RvgFrameTarget slot in d->targets[].
 * Invariant: a target in ENCODING or READING is exclusively owned by one
 * worker job (retained ref), and may never be read and written concurrently. */
typedef enum AppleGFXTargetState {
    RVG_TARGET_IDLE = 0,
    RVG_TARGET_ENCODING = 1,
    RVG_TARGET_READY = 2,
    RVG_TARGET_READING = 3,
} AppleGFXTargetState;

typedef struct AppleGFXReadyTiming {
    bool timed;
    uint8_t attempts;
    int target_idx;
    int64_t cb_interval_ns;
    int64_t t_dirty_ns;
    int64_t t_submit_ns;
    int64_t t_worker_ns;
    int64_t t_encode_done_ns;
    int64_t encode_ns;
    int64_t commit_ns;
    int64_t wait_ns;
} AppleGFXReadyTiming;

/* One of the device's displays: the i-th is on port i, and console head i. */
typedef struct AppleGFXDisplay {
    /* Initialised on realize() */
    AppleGFXState *state;
    RvgDisplay *pgdisp;
    QemuConsole *con;
    int sinapis_display; /* native frame sink, -1 when unregistered */

    /* Mutable state (BQL protected) */
    QEMUCursor *cursor;
    DisplaySurface *surface;
    RvgFrameTarget *target; /* Alias of targets[0] for single-stage path */
    RvgFrameTarget *targets[APPLE_GFX_MAX_TARGETS];
    AppleGFXTargetState target_states[APPLE_GFX_MAX_TARGETS];
    uint32_t target_count;
    bool pingpong_degraded; /* BQL: true when secondary target allocation failed */
    _Atomic uint64_t mode_gen; /* BQL writer, atomic worker reader (C03) */
    /* Ping-pong Stage 1 (GPU encode/wait) & Stage 2 (readback/convert/publish) */
    bool encoding;
    bool publishing;
    bool publish_blocked; /* BQL: F7 pacing/lease full deferred publish */
    bool force_update; /* BQL: gfx_update(force=true) awaits graphic_hw_update_done */
    int encoding_target_idx;   /* -1 when none; index into targets[] */
    int publishing_target_idx; /* -1 when none; index into targets[] */
    int ready_target_idx;      /* -1 when none; index into targets[] */
    RvgFrameTarget *encoding_target;   /* non-owning BQL occupancy marker */
    RvgFrameTarget *publishing_target; /* non-owning BQL occupancy marker */
    RvgFrameTarget *ready_target;      /* owned ref: latest encoded target */
    uint32_t ready_width;
    uint32_t ready_height;
    uint64_t ready_mode_gen;
    AppleGFXReadyTiming ready_timing;
    uint64_t ready_replaced_count; /* BQL: unconsumed ready frames overwritten */
    uint8_t *readback; /* reusable worker buffer, idle under BQL */
    size_t readback_bytes;
    bool rendering; /* Single-stage render under way (PINGPONG=0 or degraded) */
    uint32_t saved_width, saved_height;
    /*
     * The guest presented a frame, or the surface changed, since the last
     * render began
     */
    bool frame_dirty;
    /* Until then, on QEMU_CLOCK_REALTIME, a listener shows the surface */
    int64_t watched_until_ms;
    bool cursor_show;
    bool cursor_pending;
    /* SINAPIS_DISPLAY_TIMING=1 diagnostics (zero-overhead when disabled) */
    int64_t last_cb_ns;          /* atomic: last apple_gfx_new_frame_cb timestamp */
    int64_t last_cb_interval_ns; /* atomic: delta between consecutive guest presents */
    int64_t dirty_since_ns;      /* BQL: first new_frame_handler_bh while dirty */
    int64_t last_pub_ns;         /* BQL: previous real published_seq>0 finish timestamp */
    int64_t stage1_start_ns;     /* BQL: active Stage 1 start (0 when idle) */
    int64_t stage2_start_ns;     /* BQL: active Stage 2 start (0 when idle) */
    int64_t stage2_overlap_ns;   /* BQL: accumulated Stage 1/2 overlap for current Stage 2 */
    uint64_t timing_seq;         /* BQL: printed frame counter */
} AppleGFXDisplay;

/* Callbacks' work for the BQL, in the order the callbacks came. */
typedef struct AppleGFXEvent AppleGFXEvent;
typedef QSIMPLEQ_HEAD(, AppleGFXEvent) AppleGFXEventQueue;

struct AppleGFXState {
    /* Initialised on init/realize() */
    MemoryRegion iomem_gfx;
    RvgDevice *pgdev;
    /* Called after the library takes a guest write; may take the BQL */
    void (*mmio_written)(AppleGFXState *s, hwaddr offset, uint32_t value);
    /*
     * Runs the renders into the surfaces: each frame's encode, wait and read,
     * off the main loop.
     */
    ThreadPool *pool;
    VMChangeStateEntry *state_change;
    bool quiescing;
    bool paused;
    bool resume_pending;
    NotifierWithReturn precopy;
    RvgBytes suspended;
    uint32_t blob_size;
    uint8_t blob[65536];
    RvgIOSurfaceDevice *mapper;
    unsigned irq_pending; /* atomic, includes both MMIO interrupt sources */
    uint32_t mapper_size;
    uint8_t *mapper_blob;
#ifndef RVG_IOSURFACE_SNAPSHOT_VERSION
    bool mapper_used;
#endif
    AppleGFXDisplayMode *display_modes;
    uint32_t num_display_modes;
    uint32_t num_displays; /* 1 to RVG_MAX_DISPLAY_PORTS, on ports 0 up */
    /*
     * The mode a window display offers the guest first: "<width>x<height>",
     * optionally followed by "@<ppi>", the density the guest is told for it,
     * or "host" for the host screen's own modes; NULL is 1920x1080.
     */
    char *resolution;
    /* Physical density of the first explicit display mode; 0 keeps defaults. */
    uint32_t pixels_per_inch;
    /*
     * Each display has a window of the library's, which draws its frames
     * and sends its input (-display none, unless REIMS_VGPU_WINDOW=0).
     */
    bool window;
    /* Realize began a hold on the activity against App Nap. */
    bool holds_activity;
    AppleGFXDisplay displays[RVG_MAX_DISPLAY_PORTS];

    /*
     * The display callbacks' cursor work and the windows' input, queued on
     * the threads they come on and run under the BQL by event_bh.
     */
    QemuMutex event_lock;
    AppleGFXEventQueue events; /* event_lock protected */
    QEMUBH *event_bh;

    /* Mutable state (BQL protected) */
    uint32_t input_buttons; /* RVG_WINDOW_BUTTON_* bits the guest was sent */
};

void apple_gfx_common_init(Object *obj, AppleGFXState *s, const char *obj_name);
extern const VMStateDescription vmstate_apple_gfx;
void apple_gfx_drain(AppleGFXState *s);
/*
 * Makes the device from @config, which the bus variant fills in with its
 * callbacks and flags, then its displays and their consoles.
 */
bool apple_gfx_common_realize(AppleGFXState *s, DeviceState *dev,
                              RvgDeviceConfig *config, Error **errp);
/* Ends the hold on the activity against App Nap that realize began. */
void apple_gfx_common_finalize(AppleGFXState *s);
/*
 * The process's user-initiated activity, which keeps App Nap from slowing
 * the VM (apple-gfx-activity.m): begun at the first hold, ended at the last
 * hold's end. Under the BQL. On hosts without App Nap they do nothing
 * (apple-gfx-activity-stub.c).
 */
void apple_gfx_activity_begin(void);
void apple_gfx_activity_end(void);
/*
 * The guest's RAM, as RvgMemoryRange elements: an RvgMemoryMap's ranges.
 * Unless @files is NULL, it gets the file behind each range, as
 * RvgMemoryRangeFile elements in the same order, fd -1 where there is none.
 */
GArray *apple_gfx_new_memory_ranges(GArray **files);

extern const PropertyInfo qdev_prop_apple_gfx_display_mode;

#endif
