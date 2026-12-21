/* SPDX-License-Identifier: Apache-2.0 */
#ifndef SINAPIS_FRAMES_H
#define SINAPIS_FRAMES_H
#include <stdint.h>
#include <stddef.h>
#include <stdatomic.h>
#define SINAPIS_FRAME_VERSION 1u
#define SINAPIS_FRAME_HEADER_BYTES 4096u
#define SINAPIS_FRAME_BGRA8 1u
/* Optional slot.reserved2 tag ("D3D1"). BGRA remains complete for v1 readers. */
#define SINAPIS_FRAME_D3D11 UINT32_C(0x31443344)
#define SINAPIS_FRAME_SLOTS 3u
#define SINAPIS_FRAME_WRITING (1u << 31)
#define SINAPIS_FRAME_MAGIC UINT64_C(0x31304d5246504e53)
struct sinapis_dirty_rect { uint32_t x, y, width, height; };
struct sinapis_frame_slot {
    _Atomic uint32_t state;
    uint32_t reserved;
    uint64_t seq, timestamp_ns;
    uint32_t dirty_count, reserved2;
    struct sinapis_dirty_rect dirty[16];
    uint8_t padding[32];
};
struct sinapis_frames {
    uint64_t magic;
    uint32_t version, header_bytes;
    _Atomic uint64_t seq;
    _Atomic uint32_t published, subscribers;
    uint32_t width, height, stride, format;
    uint64_t slot_bytes;
    uint8_t reserved[72];
    struct sinapis_frame_slot slots[3];
    uint8_t padding[SINAPIS_FRAME_HEADER_BYTES - 128 - 3 * 320];
};
_Static_assert(sizeof(struct sinapis_frame_slot) == 320, "frame slot ABI");
_Static_assert(offsetof(struct sinapis_frames, slots) == 128, "frame slots ABI");
_Static_assert(sizeof(struct sinapis_frames) == SINAPIS_FRAME_HEADER_BYTES, "frame header ABI");

/* Single producer; readers pin a slot with its state counter. A full set of
 * pinned slots drops the next frame without overwriting any active reader. */
/* In two-texture mode keep the v1 layout. Use slot 2 as a CPU-only
 * spill slot when a slow reader pins the other unpublished frame. */
static inline int sinapis_frame_begin_preferred(struct sinapis_frames *frames, uint32_t preferred) {
    if (!atomic_load_explicit(&frames->subscribers, memory_order_acquire)) return -1;
    uint32_t published = atomic_load_explicit(&frames->published, memory_order_acquire);
    for (uint32_t n = 1; n <= SINAPIS_FRAME_SLOTS; ++n) {
        uint32_t slot = (published + n) % SINAPIS_FRAME_SLOTS;
        if (preferred == 2) {
            slot = n == 3 ? 2 : (published + n) % 2;
        }
        if (slot == published && atomic_load_explicit(&frames->seq, memory_order_acquire)) continue;
        uint32_t expected = 0;
        if (atomic_compare_exchange_strong_explicit(&frames->slots[slot].state, &expected,
                SINAPIS_FRAME_WRITING, memory_order_acquire, memory_order_relaxed)) {
            frames->slots[slot].reserved2 = 0;
            return (int)slot;
        }
    }
    return -1;
}
static inline int sinapis_frame_begin(struct sinapis_frames *frames) {
    return sinapis_frame_begin_preferred(frames, SINAPIS_FRAME_SLOTS);
}
static inline uint8_t *sinapis_frame_pixels(struct sinapis_frames *frames, unsigned slot) {
    return (uint8_t *)frames + SINAPIS_FRAME_HEADER_BYTES + frames->slot_bytes * slot;
}
static inline void sinapis_frame_commit(struct sinapis_frames *frames, unsigned slot,
                                       uint64_t timestamp_ns) {
    uint64_t seq = atomic_load_explicit(&frames->seq, memory_order_relaxed) + 1;
    frames->slots[slot].seq = seq;
    frames->slots[slot].timestamp_ns = timestamp_ns;
    atomic_store_explicit(&frames->slots[slot].state, 0, memory_order_release);
    atomic_store_explicit(&frames->published, slot, memory_order_release);
    atomic_store_explicit(&frames->seq, seq, memory_order_release);
}
#endif
