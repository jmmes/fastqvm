/* SPDX-License-Identifier: Apache-2.0
 * Optional F7 companions. Include ui/sinapis-display.h and ui/sinapis_frames.h
 * before this private header.
 */
#ifndef SINAPIS_D3D11_H
#define SINAPIS_D3D11_H

#include <glib.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#ifdef _WIN32
#include <d3d11.h>
#include <dxgi1_2.h>
#include "qemu/timer.h"

typedef struct SinapisD3D11Slot {
    ID3D11Texture2D *texture;
    IDXGIKeyedMutex *mutex;
    HANDLE handle;
    bool disabled;
} SinapisD3D11Slot;

static inline void sinapis_d3d11_close_slot(SinapisD3D11Slot *s)
{
    if (s->handle) {
        CloseHandle(s->handle);
    }
    if (s->mutex) {
        s->mutex->lpVtbl->Release(s->mutex);
    }
    if (s->texture) {
        s->texture->lpVtbl->Release(s->texture);
    }
    *s = (SinapisD3D11Slot){0};
}
#endif

typedef struct SinapisUploadRect {
    uint32_t left, top, right, bottom;
} SinapisUploadRect;

typedef struct SinapisD3D11 {
    _Atomic gint refcount;
    _Atomic int state;      /* SinapisD3D11State */
    _Atomic int cancelled;  /* Set by retire(); checked by async init worker */
    uint64_t bind_gen;      /* Monotonic per-binding identity; never cross-reused */
    char *digest;
    uint32_t conflicts, texture_count;
    uint32_t width, height;
    SinapisUploadRect pending[SINAPIS_FRAME_SLOTS];
    uint64_t keys[SINAPIS_FRAME_SLOTS];
    _Atomic int64_t init_device_ns;
    _Atomic int64_t create_tex_ns;
    bool damage_primed;
#ifdef _WIN32
    bool sync_init;
    bool no_flush;
    bool device_lost;
    HMODULE module;
    ID3D11Device *device;
    ID3D11DeviceContext *context;
    SinapisD3D11Slot slots[SINAPIS_FRAME_SLOTS];
#endif
} SinapisD3D11;

/* Each texture lags by a different set of frames. A CPU-only publication
 * (e.g. a keyed mutex timeout or async init still in flight) must still
 * contribute damage to every slot. */
static inline void sinapis_d3d11_damage(SinapisD3D11 *d, uint32_t left, uint32_t top,
                                        uint32_t right, uint32_t bottom)
{
    if (!d || left >= right || top >= bottom) {
        return;
    }
    for (unsigned i = 0; i < SINAPIS_FRAME_SLOTS; i++) {
        SinapisUploadRect *p = &d->pending[i];
        p->left = p->bottom ? MIN(p->left, left) : left;
        p->top = p->bottom ? MIN(p->top, top) : top;
        p->right = MAX(p->right, right);
        p->bottom = MAX(p->bottom, bottom);
    }
}

static inline void sinapis_d3d11_invalidate(SinapisD3D11 *d, unsigned i)
{
    if (!d || i >= SINAPIS_FRAME_SLOTS) {
        return;
    }
    d->pending[i] = (SinapisUploadRect){ 0, 0, d->width, d->height };
}

static inline void sinapis_d3d11_invalidate_all(SinapisD3D11 *d)
{
    if (!d) {
        return;
    }
    for (unsigned i = 0; i < SINAPIS_FRAME_SLOTS; i++) {
        d->pending[i] = (SinapisUploadRect){ 0, 0, d->width, d->height };
    }
}

static inline const uint8_t *sinapis_d3d11_source(SinapisUploadRect r,
                                                  const uint8_t *pixels, uint32_t stride)
{
    return pixels + (size_t)r.top * stride + (size_t)4 * r.left;
}

static inline char *sinapis_d3d11_name(const char *digest, unsigned slot)
{
    return g_strdup_printf("Local\\Sinapis.F7.%s.%u", digest, slot);
}

static inline SinapisD3D11 *sinapis_d3d11_ref(SinapisD3D11 *d)
{
    if (d) {
        gint prev = atomic_fetch_add_explicit(&d->refcount, 1, memory_order_relaxed);
        g_assert(prev > 0);
    }
    return d;
}

static inline void sinapis_d3d11_destroy_now(SinapisD3D11 *d)
{
    if (!d) {
        return;
    }
#ifdef _WIN32
    for (unsigned i = 0; i < SINAPIS_FRAME_SLOTS; i++) {
        sinapis_d3d11_close_slot(&d->slots[i]);
    }
    if (d->context) {
        d->context->lpVtbl->Release(d->context);
        d->context = NULL;
    }
    if (d->device) {
        d->device->lpVtbl->Release(d->device);
        d->device = NULL;
    }
    if (d->module) {
        FreeLibrary(d->module);
        d->module = NULL;
    }
#endif
    g_free(d->digest);
    g_free(d);
}

static inline gpointer sinapis_d3d11_destroy_thread(gpointer opaque)
{
    sinapis_d3d11_destroy_now((SinapisD3D11 *)opaque);
    return NULL;
}

/* Drop a reference. When offload_teardown is true (e.g. called from BQL),
 * the final release offloads driver teardown and FreeLibrary to a helper
 * thread so D3D11 teardown never stalls the main loop. */
static inline void sinapis_d3d11_unref(SinapisD3D11 *d, bool offload_teardown)
{
    if (!d) {
        return;
    }
    if (atomic_fetch_sub_explicit(&d->refcount, 1, memory_order_acq_rel) != 1) {
        return;
    }
#ifdef _WIN32
    if (offload_teardown && (d->module || d->device || d->context)) {
        GThread *thread = g_thread_try_new("f7-d3d-release",
                                           sinapis_d3d11_destroy_thread,
                                           d, NULL);
        if (thread) {
            g_thread_unref(thread);
            return;
        }
    }
#else
    (void)offload_teardown;
#endif
    sinapis_d3d11_destroy_now(d);
}

static inline SinapisD3D11 *sinapis_d3d11_new(const char *path, uint64_t bind_gen,
                                              uint32_t width, uint32_t height,
                                              uint32_t texture_count)
{
    if (g_strcmp0(g_getenv("SINAPIS_D3D11_SHARED"), "1") != 0) {
        return NULL;
    }
    SinapisD3D11 *d = g_new0(SinapisD3D11, 1);
    atomic_init(&d->refcount, 1);
    atomic_init(&d->state, SINAPIS_D3D11_IDLE);
    atomic_init(&d->cancelled, 0);
    atomic_init(&d->init_device_ns, 0);
    atomic_init(&d->create_tex_ns, 0);
    d->bind_gen = bind_gen;
    d->width = width;
    d->height = height;
    d->texture_count = (texture_count > 0 && texture_count <= SINAPIS_FRAME_SLOTS)
                       ? texture_count : SINAPIS_FRAME_SLOTS;
    d->digest = g_compute_checksum_for_string(G_CHECKSUM_SHA256, path, -1);
    sinapis_d3d11_invalidate_all(d);
#ifdef _WIN32
    d->no_flush = g_strcmp0(g_getenv("SINAPIS_D3D11_NO_FLUSH"), "1") == 0;
    d->sync_init = g_strcmp0(g_getenv("SINAPIS_D3D11_SYNC_INIT"), "1") == 0;
#endif
    return d;
}

/* Signal an in-flight async prepare or worker upload to stop early (e.g.
 * immediately on unbind while a render job still holds a binding ref). */
static inline void sinapis_d3d11_cancel(SinapisD3D11 *d)
{
    if (d) {
        atomic_store_explicit(&d->cancelled, 1, memory_order_release);
    }
}

/* Called on unbind / binding_unref under BQL. Marks the instance retired and
 * cancelled so any in-flight async prepare aborts at the next boundary, and
 * releases the binding's reference without stalling BQL. */
static inline void sinapis_d3d11_retire(SinapisD3D11 *d)
{
    if (!d) {
        return;
    }
    atomic_store_explicit(&d->cancelled, 1, memory_order_release);
    atomic_store_explicit(&d->state, SINAPIS_D3D11_RETIRED, memory_order_release);
    sinapis_d3d11_unref(d, true);
}

#ifdef _WIN32
static inline bool sinapis_d3d11_is_cancelled(const SinapisD3D11 *d)
{
    return atomic_load_explicit(&d->cancelled, memory_order_acquire) != 0;
}

static inline void sinapis_d3d11_create_slot(SinapisD3D11 *d, unsigned i,
                                             const D3D11_TEXTURE2D_DESC *desc)
{
    /* Local GUIDs avoid a dependency on dxguid.lib. */
    static const GUID resource1_iid = {
        0x30961379, 0x4609, 0x4a41, {0x99, 0x8e, 0x54, 0xfe, 0x56, 0x7e, 0xe0, 0xc1}
    };
    static const GUID mutex_iid = {
        0x9d8e1289, 0xd7b3, 0x465f, {0x81, 0x26, 0x25, 0x0e, 0x34, 0x9a, 0xf8, 0x5d}
    };
    ID3D11Device *device = d->device;
    IDXGIResource1 *resource = NULL;
    ID3D11Texture2D *tex = NULL;
    HRESULT hr = device->lpVtbl->CreateTexture2D(device, desc, NULL, &tex);
    if (hr != S_OK) {
        return;
    }
    d->slots[i].texture = tex;
    if (tex->lpVtbl->QueryInterface(tex, &mutex_iid, (void **)&d->slots[i].mutex) != S_OK ||
        tex->lpVtbl->QueryInterface(tex, &resource1_iid, (void **)&resource) != S_OK) {
        return;
    }
    g_autofree char *name = sinapis_d3d11_name(d->digest, i);
    g_autofree gunichar2 *wide = g_utf8_to_utf16(name, -1, NULL, NULL, NULL);
    if (!wide) {
        resource->lpVtbl->Release(resource);
        return;
    }
    HANDLE handle = NULL;
    hr = resource->lpVtbl->CreateSharedHandle(resource, NULL, DXGI_SHARED_RESOURCE_READ,
                                               (LPCWSTR)wide, &handle);
    resource->lpVtbl->Release(resource);
    if (hr == S_OK) {
        d->slots[i].handle = handle;
    } else if (hr == DXGI_ERROR_NAME_ALREADY_EXISTS ||
               hr == HRESULT_FROM_WIN32(ERROR_ALREADY_EXISTS)) {
        d->conflicts |= 1u << i;
    }
}

/* Stage 1: load d3d11.dll and create D3D11 hardware device + immediate context. */
static inline bool sinapis_d3d11_init_device(SinapisD3D11 *d)
{
    int64_t t0 = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    if (sinapis_d3d11_is_cancelled(d)) {
        return false;
    }
    d->module = LoadLibraryExW(L"d3d11.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!d->module) {
        atomic_store_explicit(&d->init_device_ns,
                              qemu_clock_get_ns(QEMU_CLOCK_REALTIME) - t0,
                              memory_order_relaxed);
        return false;
    }
    if (sinapis_d3d11_is_cancelled(d)) {
        atomic_store_explicit(&d->init_device_ns,
                              qemu_clock_get_ns(QEMU_CLOCK_REALTIME) - t0,
                              memory_order_relaxed);
        return false;
    }
    PFN_D3D11_CREATE_DEVICE create = (PFN_D3D11_CREATE_DEVICE)(void *)
        GetProcAddress(d->module, "D3D11CreateDevice");
    if (!create || create(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL,
                          D3D11_CREATE_DEVICE_BGRA_SUPPORT, NULL, 0, D3D11_SDK_VERSION,
                          &d->device, NULL, &d->context) != S_OK) {
        atomic_store_explicit(&d->init_device_ns,
                              qemu_clock_get_ns(QEMU_CLOCK_REALTIME) - t0,
                              memory_order_relaxed);
        return false;
    }
    atomic_store_explicit(&d->init_device_ns,
                          qemu_clock_get_ns(QEMU_CLOCK_REALTIME) - t0,
                          memory_order_relaxed);
    return true;
}

/* Stage 2: create per-slot shared textures, keyed mutexes, and named NT handles. */
static inline bool sinapis_d3d11_create_textures(SinapisD3D11 *d)
{
    int64_t t0 = qemu_clock_get_ns(QEMU_CLOCK_REALTIME);
    if (!d->device || !d->width || !d->height || sinapis_d3d11_is_cancelled(d)) {
        return false;
    }
    const D3D11_TEXTURE2D_DESC desc = {
        .Width = d->width, .Height = d->height, .MipLevels = 1, .ArraySize = 1,
        .Format = DXGI_FORMAT_B8G8R8A8_UNORM, .SampleDesc.Count = 1,
        .Usage = D3D11_USAGE_DEFAULT, .BindFlags = D3D11_BIND_SHADER_RESOURCE,
        .MiscFlags = D3D11_RESOURCE_MISC_SHARED_NTHANDLE |
                     D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX,
    };
    unsigned ready_slots = 0;
    for (unsigned i = 0; i < d->texture_count; i++) {
        if (sinapis_d3d11_is_cancelled(d)) {
            atomic_store_explicit(&d->create_tex_ns,
                                  qemu_clock_get_ns(QEMU_CLOCK_REALTIME) - t0,
                                  memory_order_relaxed);
            return false;
        }
        sinapis_d3d11_create_slot(d, i, &desc);
        if (d->slots[i].handle) {
            ready_slots++;
        } else {
            sinapis_d3d11_close_slot(&d->slots[i]);
        }
    }
    atomic_store_explicit(&d->create_tex_ns,
                          qemu_clock_get_ns(QEMU_CLOCK_REALTIME) - t0,
                          memory_order_relaxed);
    return ready_slots > 0;
}

static inline void sinapis_d3d11_run_prepare(SinapisD3D11 *d)
{
    bool ok = sinapis_d3d11_init_device(d) && sinapis_d3d11_create_textures(d);
    if (sinapis_d3d11_is_cancelled(d)) {
        /* Retire already moved state to RETIRED; release handles promptly. */
        return;
    }
    int expected = SINAPIS_D3D11_PREPARING;
    int target = ok ? SINAPIS_D3D11_READY : SINAPIS_D3D11_FAILED;
    atomic_compare_exchange_strong_explicit(&d->state, &expected, target,
                                            memory_order_release,
                                            memory_order_relaxed);
}

static inline gpointer sinapis_d3d11_prepare_thread(gpointer opaque)
{
    SinapisD3D11 *d = opaque;
    sinapis_d3d11_run_prepare(d);
    /* Already running off BQL; if we hold the final ref, destroy inline. */
    sinapis_d3d11_unref(d, false);
    return NULL;
}

/* Kick off Stage 1 + Stage 2 asynchronously right after display bind so the
 * first frame is delivered immediately via CPU shared memory instead of
 * stalling ~150 ms in D3D11CreateDevice + CreateSharedHandle. When
 * SINAPIS_D3D11_SYNC_INIT=1 is set, prepare stays IDLE until first convert. */
static inline void sinapis_d3d11_start_async(SinapisD3D11 *d)
{
    if (!d || d->sync_init) {
        return;
    }
    int expected = SINAPIS_D3D11_IDLE;
    if (!atomic_compare_exchange_strong_explicit(&d->state, &expected,
                                                 SINAPIS_D3D11_PREPARING,
                                                 memory_order_acq_rel,
                                                 memory_order_relaxed)) {
        return;
    }
    sinapis_d3d11_ref(d);
    GThread *thread = g_thread_try_new("f7-d3d-prepare",
                                       sinapis_d3d11_prepare_thread,
                                       d, NULL);
    if (thread) {
        g_thread_unref(thread);
        return;
    }
    /* Thread creation failed; roll back to IDLE so sync fallback can run or fail cleanly. */
    expected = SINAPIS_D3D11_PREPARING;
    atomic_compare_exchange_strong_explicit(&d->state, &expected,
                                            SINAPIS_D3D11_FAILED,
                                            memory_order_release,
                                            memory_order_relaxed);
    sinapis_d3d11_unref(d, false);
}

/* Synchronous compatibility path when SINAPIS_D3D11_SYNC_INIT=1. */
static inline void sinapis_d3d11_prepare_sync(SinapisD3D11 *d)
{
    if (!d) {
        return;
    }
    int expected = SINAPIS_D3D11_IDLE;
    if (!atomic_compare_exchange_strong_explicit(&d->state, &expected,
                                                 SINAPIS_D3D11_PREPARING,
                                                 memory_order_acq_rel,
                                                 memory_order_relaxed)) {
        return;
    }
    sinapis_d3d11_run_prepare(d);
}

static inline int sinapis_d3d11_state(const SinapisD3D11 *d)
{
    return d ? atomic_load_explicit(&d->state, memory_order_acquire)
             : SINAPIS_D3D11_IDLE;
}

static inline void sinapis_d3d11_mark_device_lost(SinapisD3D11 *d)
{
    d->device_lost = true;
    for (unsigned j = 0; j < SINAPIS_FRAME_SLOTS; j++) {
        d->slots[j].disabled = true;
    }
    int expected = SINAPIS_D3D11_READY;
    atomic_compare_exchange_strong_explicit(&d->state, &expected,
                                            SINAPIS_D3D11_FAILED,
                                            memory_order_release,
                                            memory_order_relaxed);
}

/* Stage 3: frame upload.
 * One render job per binding serializes all immediate-context calls, even
 * when the QEMU thread pool dispatches consecutive jobs on different threads.
 *
 * Keyed mutex ownership contract:
 *  - AcquireSync(d->keys[i], 0) acquires the key released by our previous
 *    successful upload on slot i (0 initially).
 *  - ReleaseSync(seq) hands the texture off under the predicted next F7 seq.
 *    If sinapis_display_finish() subsequently commits that seq, the reader
 *    acquires key=seq and leaves the mutex at key=seq (or releases back to
 *    key=seq), matching d->keys[i].
 *  - If sinapis_display_finish() cancels/rejects the frame after upload,
 *    the reader never sees this slot/seq, so the mutex STILL holds key=seq;
 *    therefore d->keys[i] MUST stay `seq` so our next AcquireSync(d->keys[i])
 *    succeeds instead of timing out forever, while sinapis_d3d11_invalidate()
 *    forces a full-frame re-upload on that slot before it can be published.
 *  - On device removal or ReleaseSync failure, permanently disable D3D11 and
 *    fall back to CPU shared memory (reserved2 == 0). */
static inline bool sinapis_d3d11_upload(SinapisD3D11 *d, unsigned i, uint64_t seq,
                                        const uint8_t *pixels, uint32_t stride)
{
    if (!d || d->device_lost || sinapis_d3d11_is_cancelled(d) ||
        i >= d->texture_count || !seq) {
        return false;
    }
    if (atomic_load_explicit(&d->state, memory_order_acquire) != SINAPIS_D3D11_READY) {
        return false;
    }
    /* First frame after async prepare completes must upload the entire surface
     * because earlier CPU-only frames may have left partial or stale rects. */
    if (!d->damage_primed) {
        sinapis_d3d11_invalidate_all(d);
        d->damage_primed = true;
    }
    SinapisUploadRect r = d->pending[i];
    if (!d->slots[i].handle || !d->slots[i].mutex || !d->slots[i].texture ||
        d->slots[i].disabled ||
        r.left >= r.right || r.right > d->width ||
        r.top >= r.bottom || r.bottom > d->height) {
        return false;
    }
    IDXGIKeyedMutex *mutex = d->slots[i].mutex;
    HRESULT hr = mutex->lpVtbl->AcquireSync(mutex, d->keys[i], 0);
    if (hr != S_OK) {
        /* WAIT_TIMEOUT and WAIT_ABANDONED are both positive HRESULTs.
         * WAIT_TIMEOUT means a reader still pins the texture; keep CPU fallback
         * for this frame and retry later. Any other failure disables the slot. */
        if (hr != WAIT_TIMEOUT) {
            d->slots[i].disabled = true;
            if (d->device->lpVtbl->GetDeviceRemovedReason(d->device) != S_OK) {
                sinapis_d3d11_mark_device_lost(d);
            }
        }
        return false;
    }
    ID3D11DeviceContext *ctx = d->context;
    ID3D11Resource *dst = (ID3D11Resource *)d->slots[i].texture;
    const D3D11_BOX box = { r.left, r.top, 0, r.right, r.bottom, 1 };
    bool full = !r.left && !r.top && r.right == d->width && r.bottom == d->height;
    ctx->lpVtbl->UpdateSubresource(ctx, dst, 0, full ? NULL : &box,
                                  sinapis_d3d11_source(r, pixels, stride), stride, 0);
    if (!d->no_flush) {
        ctx->lpVtbl->Flush(ctx);
    }
    bool valid = d->device->lpVtbl->GetDeviceRemovedReason(d->device) == S_OK;
    uint64_t release_key = valid ? seq : 0;
    hr = mutex->lpVtbl->ReleaseSync(mutex, release_key);
    if (!valid || hr != S_OK ||
        (d->no_flush && d->device->lpVtbl->GetDeviceRemovedReason(d->device) != S_OK)) {
        sinapis_d3d11_mark_device_lost(d);
        return false;
    }
    d->keys[i] = release_key;
    d->pending[i] = (SinapisUploadRect){0};
    return true;
}
#endif
#endif
