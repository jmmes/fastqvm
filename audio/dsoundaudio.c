/*
 * QEMU DirectSound audio driver
 *
 * Copyright (c) 2005 Vassili Karpov (malc)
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

/*
 * SEAL 1.07 by Carlos 'pel' Hasan was used as documentation
 */

#include "qemu/osdep.h"
#include "audio.h"

#define AUDIO_CAP "dsound"
#include "audio_int.h"
#include "qemu/host-utils.h"
#include "qemu/module.h"

#include <windows.h>
#include <mmsystem.h>
#include <objbase.h>
#include <dsound.h>

#include "audio_win_int.h"
#include "dsoundaudio-ring.h"

/* #define DEBUG_DSOUND */

typedef enum {
    DSOUND_AUDIO_STATE_DRIVER_MISSING = 0,
    DSOUND_AUDIO_STATE_IDLE_NO_PLAYBACK = 1,
    DSOUND_AUDIO_STATE_PLAYING_SILENCE = 2,
    DSOUND_AUDIO_STATE_PLAYING_ACTIVE = 3,
} DSoundAudioState;

typedef struct {
    LPDIRECTSOUND dsound;
    LPDIRECTSOUNDCAPTURE dsound_capture;
    struct audsettings settings;
    Audiodev *dev;
} dsound;

typedef struct {
    HWVoiceOut hw;
    LPDIRECTSOUNDBUFFER dsound_buffer;
    bool first_time;
    bool check_output;
    bool clear_stale;
    bool stats_enabled;
    bool playing;
    bool has_audio;
    bool recent_audio_active;
    DSoundRingState ring;
    DWORD last_play;
    size_t dirty_tail;
    int64_t last_poll_us;
    int64_t last_poll_ns;
    int64_t last_stats_ns;
    uint64_t underrun_count;
    uint64_t resync_count;
    uint64_t cleared_bytes_total;
    uint64_t lock_fail_count;
    uint64_t buffer_lost_count;
    uint64_t restore_fail_count;
    uint64_t unlock_fail_count;
    uint64_t max_poll_gap_us;
    uint64_t active_play_ns;
    uint64_t silence_play_ns;
    DSoundAudioState audio_state;
    uint64_t frames, gaps, jumps, missed, silence, max_silence;
    int previous;
    dsound *s;
} DSoundVoiceOut;

typedef struct {
    HWVoiceIn hw;
    LPDIRECTSOUNDCAPTUREBUFFER dsound_capture_buffer;
    bool first_time;
    dsound *s;
} DSoundVoiceIn;

static void dsound_log_hresult (HRESULT hr)
{
    const char *str = "BUG";

    switch (hr) {
    case DS_OK:
        str = "The method succeeded";
        break;
#ifdef DS_NO_VIRTUALIZATION
    case DS_NO_VIRTUALIZATION:
        str = "The buffer was created, but another 3D algorithm was substituted";
        break;
#endif
#ifdef DS_INCOMPLETE
    case DS_INCOMPLETE:
        str = "The method succeeded, but not all the optional effects were obtained";
        break;
#endif
#ifdef DSERR_ACCESSDENIED
    case DSERR_ACCESSDENIED:
        str = "The request failed because access was denied";
        break;
#endif
#ifdef DSERR_ALLOCATED
    case DSERR_ALLOCATED:
        str = "The request failed because resources, "
              "such as a priority level, were already in use "
              "by another caller";
        break;
#endif
#ifdef DSERR_ALREADYINITIALIZED
    case DSERR_ALREADYINITIALIZED:
        str = "The object is already initialized";
        break;
#endif
#ifdef DSERR_BADFORMAT
    case DSERR_BADFORMAT:
        str = "The specified wave format is not supported";
        break;
#endif
#ifdef DSERR_BADSENDBUFFERGUID
    case DSERR_BADSENDBUFFERGUID:
        str = "The GUID specified in an audiopath file "
              "does not match a valid mix-in buffer";
        break;
#endif
#ifdef DSERR_BUFFERLOST
    case DSERR_BUFFERLOST:
        str = "The buffer memory has been lost and must be restored";
        break;
#endif
#ifdef DSERR_BUFFERTOOSMALL
    case DSERR_BUFFERTOOSMALL:
        str = "The buffer size is not great enough to "
              "enable effects processing";
        break;
#endif
#ifdef DSERR_CONTROLUNAVAIL
    case DSERR_CONTROLUNAVAIL:
        str = "The buffer control (volume, pan, and so on) "
              "requested by the caller is not available. "
              "Controls must be specified when the buffer is created, "
              "using the dwFlags member of DSBUFFERDESC";
        break;
#endif
#ifdef DSERR_DS8_REQUIRED
    case DSERR_DS8_REQUIRED:
        str = "A DirectSound object of class CLSID_DirectSound8 or later "
              "is required for the requested functionality. "
              "For more information, see IDirectSound8 Interface";
        break;
#endif
#ifdef DSERR_FXUNAVAILABLE
    case DSERR_FXUNAVAILABLE:
        str = "The effects requested could not be found on the system, "
              "or they are in the wrong order or in the wrong location; "
              "for example, an effect expected in hardware "
              "was found in software";
        break;
#endif
#ifdef DSERR_GENERIC
    case DSERR_GENERIC:
        str = "An undetermined error occurred inside the DirectSound subsystem";
        break;
#endif
#ifdef DSERR_INVALIDCALL
    case DSERR_INVALIDCALL:
        str = "This function is not valid for the current state of this object";
        break;
#endif
#ifdef DSERR_INVALIDPARAM
    case DSERR_INVALIDPARAM:
        str = "An invalid parameter was passed to the returning function";
        break;
#endif
#ifdef DSERR_NOAGGREGATION
    case DSERR_NOAGGREGATION:
        str = "The object does not support aggregation";
        break;
#endif
#ifdef DSERR_NODRIVER
    case DSERR_NODRIVER:
        str = "No sound driver is available for use, "
              "or the given GUID is not a valid DirectSound device ID";
        break;
#endif
#ifdef DSERR_NOINTERFACE
    case DSERR_NOINTERFACE:
        str = "The requested COM interface is not available";
        break;
#endif
#ifdef DSERR_OBJECTNOTFOUND
    case DSERR_OBJECTNOTFOUND:
        str = "The requested object was not found";
        break;
#endif
#ifdef DSERR_OTHERAPPHASPRIO
    case DSERR_OTHERAPPHASPRIO:
        str = "Another application has a higher priority level, "
              "preventing this call from succeeding";
        break;
#endif
#ifdef DSERR_OUTOFMEMORY
    case DSERR_OUTOFMEMORY:
        str = "The DirectSound subsystem could not allocate "
               "sufficient memory to complete the caller's request";
        break;
#endif
#ifdef DSERR_PRIOLEVELNEEDED
    case DSERR_PRIOLEVELNEEDED:
        str = "A cooperative level of DSSCL_PRIORITY or higher is required";
        break;
#endif
#ifdef DSERR_SENDLOOP
    case DSERR_SENDLOOP:
        str = "A circular loop of send effects was detected";
        break;
#endif
#ifdef DSERR_UNINITIALIZED
    case DSERR_UNINITIALIZED:
        str = "The Initialize method has not been called "
              "or has not been called successfully "
              "before other methods were called";
        break;
#endif
#ifdef DSERR_UNSUPPORTED
    case DSERR_UNSUPPORTED:
        str = "The function called is not supported at this time";
        break;
#endif
    default:
        AUD_log (AUDIO_CAP, "Reason: Unknown (HRESULT 0x%lx)\n", hr);
        return;
    }

    AUD_log (AUDIO_CAP, "Reason: %s\n", str);
}

static void G_GNUC_PRINTF (2, 3) dsound_logerr (
    HRESULT hr,
    const char *fmt,
    ...
    )
{
    va_list ap;

    va_start (ap, fmt);
    AUD_vlog (AUDIO_CAP, fmt, ap);
    va_end (ap);

    dsound_log_hresult (hr);
}

static void G_GNUC_PRINTF (3, 4) dsound_logerr2 (
    HRESULT hr,
    const char *typ,
    const char *fmt,
    ...
    )
{
    va_list ap;

    AUD_log (AUDIO_CAP, "Could not initialize %s\n", typ);
    va_start (ap, fmt);
    AUD_vlog (AUDIO_CAP, fmt, ap);
    va_end (ap);

    dsound_log_hresult (hr);
}

#ifdef DEBUG_DSOUND
static void print_wave_format (WAVEFORMATEX *wfx)
{
    dolog ("tag             = %d\n", wfx->wFormatTag);
    dolog ("nChannels       = %d\n", wfx->nChannels);
    dolog ("nSamplesPerSec  = %ld\n", wfx->nSamplesPerSec);
    dolog ("nAvgBytesPerSec = %ld\n", wfx->nAvgBytesPerSec);
    dolog ("nBlockAlign     = %d\n", wfx->nBlockAlign);
    dolog ("wBitsPerSample  = %d\n", wfx->wBitsPerSample);
    dolog ("cbSize          = %d\n", wfx->cbSize);
}
#endif

static int dsound_restore_out (LPDIRECTSOUNDBUFFER dsb, dsound *s)
{
    HRESULT hr;

    hr = IDirectSoundBuffer_Restore (dsb);

    if (hr != DS_OK) {
        dsound_logerr (hr, "Could not restore playback buffer\n");
        return -1;
    }
    return 0;
}

#include "dsound_template.h"
#define DSBTYPE_IN
#include "dsound_template.h"
#undef DSBTYPE_IN

static G_GNUC_UNUSED int (*dsound_template_lock_out_ref(void))(
    LPDIRECTSOUNDBUFFER, struct audio_pcm_info *, DWORD, DWORD,
    LPVOID *, LPVOID *, DWORD *, DWORD *, int, dsound *)
{
    return dsound_lock_out;
}

static const char *dsound_audio_state_str(DSoundAudioState state)
{
    switch (state) {
    case DSOUND_AUDIO_STATE_DRIVER_MISSING:
        return "DRIVER_MISSING";
    case DSOUND_AUDIO_STATE_IDLE_NO_PLAYBACK:
        return "IDLE_NO_PLAYBACK";
    case DSOUND_AUDIO_STATE_PLAYING_SILENCE:
        return "PLAYING_SILENCE";
    case DSOUND_AUDIO_STATE_PLAYING_ACTIVE:
        return "PLAYING_ACTIVE";
    default:
        return "UNKNOWN";
    }
}

static bool dsound_stats_env_enabled(void)
{
    return !g_strcmp0(g_getenv("SINAPIS_AUDIO_STATS"), "1");
}

static void dsound_emit_driver_missing_stats(void)
{
    if (!dsound_stats_env_enabled()) {
        return;
    }
    fprintf(stderr,
            "fqaudio state=%s underrun=0 resync=0 cleared_bytes=0 lock_fail=0 "
            "buffer_lost=0 restore_fail=0 unlock_fail=0 max_poll_gap_us=0 "
            "active_play_ns=0 silence_play_ns=0 final=1\n",
            dsound_audio_state_str(DSOUND_AUDIO_STATE_DRIVER_MISSING));
}

static void dsound_account_elapsed(DSoundVoiceOut *ds, int64_t now_ns,
                                   bool is_poll)
{
    if (ds->last_poll_ns > 0 && now_ns >= ds->last_poll_ns) {
        uint64_t delta_ns = (uint64_t)(now_ns - ds->last_poll_ns);
        if (is_poll && !ds->first_time) {
            uint64_t gap_us = delta_ns / 1000;
            if (gap_us > ds->max_poll_gap_us) {
                ds->max_poll_gap_us = gap_us;
            }
        }
        if (ds->audio_state == DSOUND_AUDIO_STATE_PLAYING_ACTIVE) {
            ds->active_play_ns += delta_ns;
        } else if (ds->audio_state == DSOUND_AUDIO_STATE_PLAYING_SILENCE) {
            ds->silence_play_ns += delta_ns;
        }
    }
    ds->last_poll_ns = now_ns;
}

static void dsound_emit_stats(DSoundVoiceOut *ds, int64_t now_ns, bool force)
{
    if (!ds->stats_enabled) {
        return;
    }
    if (!force && ds->last_stats_ns > 0 &&
        now_ns - ds->last_stats_ns < 1000000000LL) {
        return;
    }
    ds->last_stats_ns = now_ns;
    fprintf(stderr,
            "fqaudio state=%s underrun=%" PRIu64 " resync=%" PRIu64
            " cleared_bytes=%" PRIu64 " lock_fail=%" PRIu64
            " buffer_lost=%" PRIu64 " restore_fail=%" PRIu64
            " unlock_fail=%" PRIu64 " max_poll_gap_us=%" PRIu64
            " active_play_ns=%" PRIu64 " silence_play_ns=%" PRIu64
            " final=%d\n",
            dsound_audio_state_str(ds->audio_state),
            ds->underrun_count,
            ds->resync_count,
            ds->cleared_bytes_total,
            ds->lock_fail_count,
            ds->buffer_lost_count,
            ds->restore_fail_count,
            ds->unlock_fail_count,
            ds->max_poll_gap_us,
            ds->active_play_ns,
            ds->silence_play_ns,
            force ? 1 : 0);
}

static bool dsound_buf_has_signal(const struct audio_pcm_info *info,
                                  const void *buf, size_t len)
{
    const uint8_t *bytes = buf;

    if (!buf || len == 0) {
        return false;
    }
    if (info->is_float && info->bits == 32) {
        size_t n = len / sizeof(float);
        for (size_t i = 0; i < n; i++) {
            float sample;
            memcpy(&sample, bytes + i * sizeof(float), sizeof(float));
            if (sample != 0.0f) {
                return true;
            }
        }
        return false;
    }
    if (info->is_signed || info->is_float) {
        for (size_t i = 0; i < len; i++) {
            if (bytes[i] != 0) {
                return true;
            }
        }
        return false;
    }
    if (info->bits == 8) {
        for (size_t i = 0; i < len; i++) {
            if (bytes[i] != 0x80) {
                return true;
            }
        }
        return false;
    }
    if (info->bits == 16) {
        uint16_t neutral = info->swap_endianness ? 0x0080U : 0x8000U;
        size_t n = len / sizeof(uint16_t);
        for (size_t i = 0; i < n; i++) {
            uint16_t sample;
            memcpy(&sample, bytes + i * sizeof(uint16_t), sizeof(uint16_t));
            if (sample != neutral) {
                return true;
            }
        }
        return false;
    }
    return true;
}

typedef enum {
    DSOUND_LOCK_OK = 0,
    DSOUND_LOCK_ERR_OTHER = -1,
    DSOUND_LOCK_ERR_BUFFERLOST_RESTORED = -2,
    DSOUND_LOCK_ERR_BUFFERLOST_FAILED = -3,
} DSoundLockResult;

static int dsound_unlock_out_voice(DSoundVoiceOut *ds, LPVOID p1, LPVOID p2,
                                   DWORD blen1, DWORD blen2)
{
    if (dsound_unlock_out(ds->dsound_buffer, p1, p2, blen1, blen2)) {
        ds->unlock_fail_count++;
        return -1;
    }
    return 0;
}

static DSoundLockResult dsound_lock_out_voice(
    DSoundVoiceOut *ds,
    DWORD pos,
    DWORD len,
    LPVOID *p1p,
    LPVOID *p2p,
    DWORD *blen1p,
    DWORD *blen2p,
    int entire)
{
    LPDIRECTSOUNDBUFFER buf = ds->dsound_buffer;
    struct audio_pcm_info *info = &ds->hw.info;
    HRESULT hr;
    DWORD flag = entire ? DSBLOCK_ENTIREBUFFER : 0;

    hr = IDirectSoundBuffer_Lock(buf, pos, len, p1p, blen1p, p2p, blen2p, flag);
    if (FAILED(hr)) {
        if (hr == DSERR_BUFFERLOST) {
            ds->buffer_lost_count++;
            ds->ring.need_full_clear = true;
            if (dsound_restore_out(buf, ds->s)) {
                ds->restore_fail_count++;
                dsound_logerr(hr, "Could not lock playback buffer\n");
                goto fail_lost_failed;
            }
            if (ds->playing) {
                HRESULT play_hr = IDirectSoundBuffer_Play(buf, 0, 0,
                                                          DSBPLAY_LOOPING);
                if (FAILED(play_hr)) {
                    dsound_logerr(play_hr,
                                  "Could not resume restored playback buffer\n");
                }
            }
            goto fail_lost_restored;
        }
        ds->lock_fail_count++;
        dsound_logerr(hr, "Could not lock playback buffer\n");
        goto fail_other;
    }

    if (info->bytes_per_frame &&
        ((p1p && *p1p && (*blen1p % info->bytes_per_frame)) ||
         (p2p && *p2p && (*blen2p % info->bytes_per_frame)))) {
        dolog("DirectSound returned misaligned buffer %ld %ld\n",
              *blen1p, blen2p ? *blen2p : 0L);
        ds->lock_fail_count++;
        dsound_unlock_out_voice(ds, *p1p, p2p ? *p2p : NULL, *blen1p,
                                blen2p ? *blen2p : 0);
        goto fail_other;
    }

    if (p1p && !*p1p && *blen1p) {
        dolog("warning: !p1 && blen1=%ld\n", *blen1p);
        *blen1p = 0;
    }

    if (p2p && !*p2p && *blen2p) {
        dolog("warning: !p2 && blen2=%ld\n", *blen2p);
        *blen2p = 0;
    }

    return DSOUND_LOCK_OK;

 fail_lost_failed:
    if (p1p) {
        *p1p = NULL;
    }
    if (blen1p) {
        *blen1p = 0;
    }
    if (p2p) {
        *p2p = NULL;
    }
    if (blen2p) {
        *blen2p = 0;
    }
    return DSOUND_LOCK_ERR_BUFFERLOST_FAILED;

 fail_lost_restored:
    if (p1p) {
        *p1p = NULL;
    }
    if (blen1p) {
        *blen1p = 0;
    }
    if (p2p) {
        *p2p = NULL;
    }
    if (blen2p) {
        *blen2p = 0;
    }
    return DSOUND_LOCK_ERR_BUFFERLOST_RESTORED;

 fail_other:
    if (p1p) {
        *p1p = NULL;
    }
    if (blen1p) {
        *blen1p = 0;
    }
    if (p2p) {
        *p2p = NULL;
    }
    if (blen2p) {
        *blen2p = 0;
    }
    return DSOUND_LOCK_ERR_OTHER;
}

static int dsound_get_status_out (DSoundVoiceOut *ds, DWORD *statusp)
{
    LPDIRECTSOUNDBUFFER dsb = ds->dsound_buffer;
    HRESULT hr;

    hr = IDirectSoundBuffer_GetStatus (dsb, statusp);
    if (FAILED (hr)) {
        dsound_logerr (hr, "Could not get playback buffer status\n");
        return -1;
    }

    if (*statusp & DSBSTATUS_BUFFERLOST) {
        ds->buffer_lost_count++;
        ds->ring.need_full_clear = true;
        if (dsound_restore_out(dsb, ds->s)) {
            ds->restore_fail_count++;
        }
        return -1;
    }

    return 0;
}

static int dsound_get_status_in (LPDIRECTSOUNDCAPTUREBUFFER dscb,
                                 DWORD *statusp)
{
    HRESULT hr;

    hr = IDirectSoundCaptureBuffer_GetStatus (dscb, statusp);
    if (FAILED (hr)) {
        dsound_logerr (hr, "Could not get capture buffer status\n");
        return -1;
    }

    return 0;
}

static int dsound_clear_sample (HWVoiceOut *hw, LPDIRECTSOUNDBUFFER dsb,
                                dsound *s)
{
    DSoundVoiceOut *ds = (DSoundVoiceOut *) hw;
    DSoundLockResult lock_res;
    LPVOID p1 = NULL, p2 = NULL;
    DWORD blen1 = 0, blen2 = 0, len1, len2;
    size_t bpf = hw->info.bytes_per_frame;

    (void)dsb;
    (void)s;
    lock_res = dsound_lock_out_voice(
        ds,
        0,
        (DWORD)hw->size_emul,
        &p1, &p2,
        &blen1, &blen2,
        1
        );
    if (lock_res != DSOUND_LOCK_OK) {
        return -1;
    }

    len1 = bpf ? (blen1 / bpf) : 0;
    len2 = bpf ? (blen2 / bpf) : 0;

#ifdef DEBUG_DSOUND
    dolog ("clear %p,%ld,%ld %p,%ld,%ld\n",
           p1, blen1, len1,
           p2, blen2, len2);
#endif

    if (p1 && len1) {
        audio_pcm_info_clear_buf (&hw->info, p1, len1);
    }

    if (p2 && len2) {
        audio_pcm_info_clear_buf (&hw->info, p2, len2);
    }

    if (dsound_unlock_out_voice(ds, p1, p2, blen1, blen2)) {
        return -1;
    }
    ds->cleared_bytes_total += ((uint64_t)len1 + (uint64_t)len2) * bpf;
    return 0;
}

static ssize_t dsound_clear_region(HWVoiceOut *hw, size_t start, size_t len,
                                   bool *had_buffer_lost)
{
    DSoundVoiceOut *ds = (DSoundVoiceOut *) hw;
    size_t size = hw->size_emul;
    size_t bpf = hw->info.bytes_per_frame;
    LPVOID p1 = NULL, p2 = NULL;
    DWORD blen1 = 0, blen2 = 0;
    DSoundLockResult lock_res;
    size_t cleared;

    if (had_buffer_lost) {
        *had_buffer_lost = false;
    }
    if (!len || !size || !bpf) {
        return 0;
    }
    if (len > size) {
        len = size;
    }
    start %= size;
    if (start % bpf) {
        size_t pad = bpf - (start % bpf);
        if (len <= pad) {
            return 0;
        }
        start = (start + pad) % size;
        len -= pad;
    }
    len -= len % bpf;
    if (!len) {
        return 0;
    }

    lock_res = dsound_lock_out_voice(ds, (DWORD)start, (DWORD)len, &p1, &p2,
                                     &blen1, &blen2, 0);
    if (lock_res != DSOUND_LOCK_OK) {
        if (had_buffer_lost &&
            (lock_res == DSOUND_LOCK_ERR_BUFFERLOST_RESTORED ||
             lock_res == DSOUND_LOCK_ERR_BUFFERLOST_FAILED)) {
            *had_buffer_lost = true;
        }
        return -1;
    }

    if (p1 && blen1 / bpf) {
        audio_pcm_info_clear_buf(&hw->info, p1, blen1 / bpf);
    }
    if (p2 && blen2 / bpf) {
        audio_pcm_info_clear_buf(&hw->info, p2, blen2 / bpf);
    }

    if (dsound_unlock_out_voice(ds, p1, p2, blen1, blen2)) {
        return -1;
    }
    cleared = ((size_t)(blen1 / bpf) + (size_t)(blen2 / bpf)) * bpf;
    ds->cleared_bytes_total += cleared;
    return (ssize_t)cleared;
}

static bool dsound_execute_clear_plan(HWVoiceOut *hw,
                                      const DSoundClearPlan *plan,
                                      uint32_t *cleared_out,
                                      bool *had_buffer_lost)
{
    uint32_t total = 0;
    bool lost = false;

    for (uint32_t i = 0; i < plan->seg_count; i++) {
        bool seg_lost = false;
        ssize_t seg_cleared = dsound_clear_region(hw, plan->seg[i].offset,
                                                  plan->seg[i].len, &seg_lost);
        if (seg_lost) {
            lost = true;
        }
        if (seg_cleared < 0) {
            if (cleared_out) {
                *cleared_out = total;
            }
            if (had_buffer_lost) {
                *had_buffer_lost = lost;
            }
            return false;
        }
        total += (uint32_t)seg_cleared;
        if ((uint32_t)seg_cleared < plan->seg[i].len) {
            if (cleared_out) {
                *cleared_out = total;
            }
            if (had_buffer_lost) {
                *had_buffer_lost = lost;
            }
            return false;
        }
    }

    if (cleared_out) {
        *cleared_out = total;
    }
    if (had_buffer_lost) {
        *had_buffer_lost = lost;
    }
    return true;
}

static int dsound_set_cooperative_level(dsound *s)
{
    HRESULT hr;
    HWND hwnd;

    hwnd = GetDesktopWindow();
    hr = IDirectSound_SetCooperativeLevel (
        s->dsound,
        hwnd,
        DSSCL_PRIORITY
        );

    if (FAILED (hr)) {
        dsound_logerr (hr, "Could not set cooperative level for window %p\n",
                       hwnd);
        return -1;
    }

    return 0;
}

static void dsound_enable_out(HWVoiceOut *hw, bool enable)
{
    HRESULT hr;
    DWORD status;
    DSoundVoiceOut *ds = (DSoundVoiceOut *) hw;
    LPDIRECTSOUNDBUFFER dsb = ds->dsound_buffer;
    dsound *s = ds->s;

    if (!dsb) {
        ds->audio_state = DSOUND_AUDIO_STATE_DRIVER_MISSING;
        dolog ("Attempt to control voice without a buffer\n");
        return;
    }

    if (enable) {
        bool clear_failed;

        if (dsound_get_status_out (ds, &status)) {
            return;
        }

        if (status & DSBSTATUS_PLAYING) {
            dolog ("warning: Voice is already playing\n");
            return;
        }

        clear_failed = (dsound_clear_sample (hw, dsb, s) != 0);
        ds->first_time = true;
        ds->check_output = !g_strcmp0(g_getenv("FASTQVM_AUDIO_CHECK"), "1");
        ds->clear_stale = g_strcmp0(g_getenv("SINAPIS_DSOUND_CLEAR_STALE"), "0") != 0;
        ds->stats_enabled = dsound_stats_env_enabled();
        ds->has_audio = false;
        ds->recent_audio_active = false;
        dsound_ring_init(&ds->ring, (uint32_t)hw->size_emul,
                         (uint32_t)hw->info.bytes_per_frame, 0, clear_failed);
        ds->dirty_tail = clear_failed ? hw->size_emul : 0;
        ds->frames = ds->gaps = ds->jumps = ds->missed = 0;
        ds->silence = ds->max_silence = 0;
        ds->previous = 0;

        hr = IDirectSoundBuffer_Play (dsb, 0, 0, DSBPLAY_LOOPING);
        if (FAILED (hr)) {
            dsound_logerr (hr, "Could not start playing buffer\n");
            return;
        }
        ds->playing = true;
        ds->audio_state = DSOUND_AUDIO_STATE_PLAYING_SILENCE;
        ds->last_poll_ns = g_get_monotonic_time() * 1000;
    } else {
        int64_t now_ns = g_get_monotonic_time() * 1000;

        dsound_account_elapsed(ds, now_ns, false);
        if (dsound_get_status_out (ds, &status)) {
            return;
        }

        if (status & DSBSTATUS_PLAYING) {
            hr = IDirectSoundBuffer_Stop (dsb);
            if (FAILED (hr)) {
                dsound_logerr (hr, "Could not stop playing buffer\n");
                return;
            }
        } else {
            dolog ("warning: Voice is not playing\n");
        }
        ds->playing = false;
        ds->has_audio = false;
        ds->recent_audio_active = false;
        ds->audio_state = DSOUND_AUDIO_STATE_IDLE_NO_PLAYBACK;
        dsound_emit_stats(ds, now_ns, false);
    }
}

static size_t dsound_buffer_get_free(HWVoiceOut *hw)
{
    DSoundVoiceOut *ds = (DSoundVoiceOut *) hw;
    LPDIRECTSOUNDBUFFER dsb = ds->dsound_buffer;
    HRESULT hr;
    DWORD ppos, wpos;
    int64_t now_us = g_get_monotonic_time();
    int64_t now_ns = now_us * 1000;

    if (!dsb) {
        ds->audio_state = DSOUND_AUDIO_STATE_DRIVER_MISSING;
        dsound_emit_stats(ds, now_ns, false);
        return 0;
    }

    hr = IDirectSoundBuffer_GetCurrentPosition(dsb, &ppos, &wpos);
    if (FAILED(hr)) {
        if (hr == DSERR_BUFFERLOST) {
            ds->buffer_lost_count++;
            ds->ring.need_full_clear = true;
            ds->dirty_tail = hw->size_emul;
            if (dsound_restore_out(dsb, ds->s)) {
                ds->restore_fail_count++;
            } else if (ds->playing) {
                HRESULT play_hr = IDirectSoundBuffer_Play(dsb, 0, 0,
                                                          DSBPLAY_LOOPING);
                if (FAILED(play_hr)) {
                    dsound_logerr(play_hr,
                                  "Could not resume restored playback buffer\n");
                }
            }
        }
        dsound_logerr(hr, "Could not get playback buffer position\n");
        dsound_emit_stats(ds, now_ns, false);
        return 0;
    }

    /* 驱动已接管播放游标到写游标之间的区域。阻塞跨过一圈时，
     * 仅比较取模后的指针会把上一圈的数据误作新样本。 */
    size_t size = hw->size_emul;
    size_t bpf = hw->info.bytes_per_frame;
    size_t safe = audio_ring_dist(ppos, wpos, size);
    size_t free_bytes = audio_ring_dist(ppos, hw->pos_emul, size);
    /* 写满一圈时写入位置正好等于上次播放位置，不能误判为断流。 */
    bool overtaken = hw->pos_emul != ds->last_play &&
                     audio_ring_dist(ppos, ds->last_play, size) >=
                     audio_ring_dist(hw->pos_emul, ds->last_play, size);
    bool stalled = !ds->first_time &&
                   hw->info.bytes_per_second > 0 &&
                   now_us - ds->last_poll_us >=
                   (int64_t)size * G_USEC_PER_SEC / hw->info.bytes_per_second;
    bool resync = ds->first_time || free_bytes > safe || overtaken || stalled;

    dsound_account_elapsed(ds, now_ns, true);
    ds->ring.buffer_size = (uint32_t)size;
    ds->ring.bytes_per_frame = (uint32_t)bpf;

    if (resync) {
        if (!ds->first_time) {
            ds->resync_count++;
            if (ds->has_audio) {
                ds->underrun_count++;
            }
            if (ds->check_output && ds->frames) {
                ds->missed++;
            }
            if (ds->has_audio || ds->ring.need_full_clear ||
                ds->dirty_tail > 0) {
                ds->ring.need_full_clear = true;
                ds->dirty_tail = size;
            }
            ds->has_audio = false;
            ds->recent_audio_active = false;
        }
        hw->pos_emul = wpos;
        free_bytes = safe;
    }

    /* 静音已播区域，避免 DSBPLAY_LOOPING 在客体/宿主卡顿时重播上一圈残余样本。 */
    if (ds->first_time) {
        ds->ring.clear_pos =
            (bpf && size) ? (uint32_t)((ppos % size) - ((ppos % size) % bpf)) : 0;
    } else if (ds->clear_stale && bpf && size) {
        if (!ds->has_audio && ds->dirty_tail > 0 && stalled) {
            ds->ring.need_full_clear = true;
            ds->dirty_tail = size;
        }
        if (ds->ring.need_full_clear || ds->has_audio || ds->dirty_tail > 0) {
            uint32_t live_bytes =
                (ds->has_audio && free_bytes <= safe)
                ? (uint32_t)(safe - free_bytes) : 0;
            DSoundClearPlan plan = dsound_ring_compute_clear(
                &ds->ring, (uint32_t)ppos, (uint32_t)wpos, live_bytes);

            if (plan.total_bytes == 0) {
                ds->ring.clear_pos = plan.next_clear_pos;
                ds->ring.need_full_clear = plan.next_need_full_clear;
            } else {
                bool was_full = ds->ring.need_full_clear;
                uint32_t cleared = 0;
                bool had_buffer_lost = false;
                bool complete = dsound_execute_clear_plan(
                    hw, &plan, &cleared, &had_buffer_lost);

                if (complete && cleared == plan.total_bytes) {
                    ds->ring.clear_pos = plan.next_clear_pos;
                    ds->ring.need_full_clear = plan.next_need_full_clear;
                    if (was_full) {
                        ds->dirty_tail = (size > cleared) ? (size - cleared) : 0;
                    } else if (!ds->has_audio && ds->dirty_tail > 0) {
                        ds->dirty_tail -= MIN((size_t)cleared, ds->dirty_tail);
                    }
                } else {
                    if (cleared > 0) {
                        if (was_full && plan.seg_count > 0) {
                            ds->ring.clear_pos = plan.seg[0].offset;
                        }
                        dsound_ring_on_partial_clear(&ds->ring, cleared);
                        if (was_full && !had_buffer_lost) {
                            ds->ring.need_full_clear = false;
                            ds->dirty_tail =
                                (size > cleared) ? (size - cleared) : 0;
                        } else if (!ds->has_audio && ds->dirty_tail > 0) {
                            ds->dirty_tail -=
                                MIN((size_t)cleared, ds->dirty_tail);
                        }
                    } else {
                        dsound_ring_on_partial_clear(&ds->ring, 0);
                    }
                    if (had_buffer_lost) {
                        ds->ring.need_full_clear = true;
                        ds->dirty_tail = size;
                    }
                }
            }
        }
    }

    if (!ds->playing) {
        ds->audio_state = DSOUND_AUDIO_STATE_IDLE_NO_PLAYBACK;
    } else if (ds->has_audio && ds->recent_audio_active) {
        ds->audio_state = DSOUND_AUDIO_STATE_PLAYING_ACTIVE;
    } else {
        ds->audio_state = DSOUND_AUDIO_STATE_PLAYING_SILENCE;
    }

    ds->first_time = false;
    ds->last_play = ppos;
    ds->last_poll_us = now_us;
    dsound_emit_stats(ds, now_ns, false);
    return free_bytes;
}

static void *dsound_get_buffer_out(HWVoiceOut *hw, size_t *size)
{
    DSoundVoiceOut *ds = (DSoundVoiceOut *)hw;
    DWORD act_size = 0;
    size_t req_size;
    DSoundLockResult lock_res;
    void *ret = NULL;

    req_size = MIN(*size, hw->size_emul - hw->pos_emul);
    assert(req_size > 0);

    lock_res = dsound_lock_out_voice(ds, (DWORD)hw->pos_emul, (DWORD)req_size,
                                     &ret, NULL, &act_size, NULL, 0);
    if (lock_res != DSOUND_LOCK_OK) {
        dolog("Failed to lock buffer\n");
        *size = 0;
        return NULL;
    }

    *size = act_size;
    return ret;
}

static size_t dsound_put_buffer_out(HWVoiceOut *hw, void *buf, size_t len)
{
    DSoundVoiceOut *ds = (DSoundVoiceOut *) hw;
    bool has_signal = (len > 0) ? dsound_buf_has_signal(&hw->info, buf, len) : false;

    /* 仅在隔离测试显式开启时统计 48 kHz 参考音，不保存音频。 */
    if (unlikely(ds->check_output) && hw->info.freq == 48000 &&
        hw->info.bits == 16 && hw->info.nchannels == 2) {
        const int16_t *samples = buf;
        uint64_t before = ds->frames;
        for (size_t i = 0; i < len / 4; i++) {
            int left = samples[2 * i];
            if (abs(left) <= 1 && abs(samples[2 * i + 1]) <= 1) {
                ds->silence++;
                ds->max_silence = MAX(ds->max_silence, ds->silence);
            } else {
                if (ds->silence >= 240 && ds->frames > ds->silence) {
                    ds->gaps++;
                }
                ds->silence = 0;
            }
            /* 997 Hz、峰值 1024 的正常相邻差值约 134。 */
            if (abs(left - ds->previous) > 300) {
                ds->jumps++;
            }
            ds->previous = left;
            ds->frames++;
        }
        if (before / 48000 != ds->frames / 48000) {
            fprintf(stderr, "fastqvm-audio frames=%" PRIu64 " gaps5ms=%" PRIu64
                    " longest_silence=%" PRIu64 " jumps=%" PRIu64
                    " resync=%" PRIu64 "\n", ds->frames, ds->gaps,
                    ds->max_silence, ds->jumps, ds->missed);
        }
    }
    int err = dsound_unlock_out_voice(ds, buf, NULL, (DWORD)len, 0);

    if (err) {
        dolog("Failed to unlock buffer!!\n");
        return 0;
    }
    size_t write_off = hw->pos_emul;
    hw->pos_emul = (hw->pos_emul + len) % hw->size_emul;
    if (len > 0) {
        dsound_ring_on_write(&ds->ring, (uint32_t)write_off, (uint32_t)len);
        ds->has_audio = true;
        ds->recent_audio_active = has_signal;
        if (ds->dirty_tail > 0) {
            ds->dirty_tail -= MIN(len, ds->dirty_tail);
        }
        if (ds->playing) {
            ds->audio_state = has_signal ? DSOUND_AUDIO_STATE_PLAYING_ACTIVE
                                         : DSOUND_AUDIO_STATE_PLAYING_SILENCE;
        }
    }

    return len;
}

static void dsound_enable_in(HWVoiceIn *hw, bool enable)
{
    HRESULT hr;
    DWORD status;
    DSoundVoiceIn *ds = (DSoundVoiceIn *) hw;
    LPDIRECTSOUNDCAPTUREBUFFER dscb = ds->dsound_capture_buffer;

    if (!dscb) {
        dolog ("Attempt to control capture voice without a buffer\n");
        return;
    }

    if (enable) {
        if (dsound_get_status_in (dscb, &status)) {
            return;
        }

        if (status & DSCBSTATUS_CAPTURING) {
            dolog ("warning: Voice is already capturing\n");
            return;
        }

        /* clear ?? */

        hr = IDirectSoundCaptureBuffer_Start (dscb, DSCBSTART_LOOPING);
        if (FAILED (hr)) {
            dsound_logerr (hr, "Could not start capturing\n");
            return;
        }
    } else {
        if (dsound_get_status_in (dscb, &status)) {
            return;
        }

        if (status & DSCBSTATUS_CAPTURING) {
            hr = IDirectSoundCaptureBuffer_Stop (dscb);
            if (FAILED (hr)) {
                dsound_logerr (hr, "Could not stop capturing\n");
                return;
            }
        } else {
            dolog ("warning: Voice is not capturing\n");
        }
    }
}

static void *dsound_get_buffer_in(HWVoiceIn *hw, size_t *size)
{
    DSoundVoiceIn *ds = (DSoundVoiceIn *) hw;
    LPDIRECTSOUNDCAPTUREBUFFER dscb = ds->dsound_capture_buffer;
    HRESULT hr;
    DWORD rpos, act_size;
    size_t req_size;
    int err;
    void *ret;

    hr = IDirectSoundCaptureBuffer_GetCurrentPosition(dscb, NULL, &rpos);
    if (FAILED(hr)) {
        dsound_logerr(hr, "Could not get capture buffer position\n");
        *size = 0;
        return NULL;
    }

    if (ds->first_time) {
        hw->pos_emul = rpos;
        ds->first_time = false;
    }

    req_size = audio_ring_dist(rpos, hw->pos_emul, hw->size_emul);
    req_size = MIN(*size, MIN(req_size, hw->size_emul - hw->pos_emul));

    if (req_size == 0) {
        *size = 0;
        return NULL;
    }

    err = dsound_lock_in(dscb, &hw->info, hw->pos_emul, req_size, &ret, NULL,
                         &act_size, NULL, false, ds->s);
    if (err) {
        dolog("Failed to lock buffer\n");
        *size = 0;
        return NULL;
    }

    *size = act_size;
    return ret;
}

static void dsound_put_buffer_in(HWVoiceIn *hw, void *buf, size_t len)
{
    DSoundVoiceIn *ds = (DSoundVoiceIn *) hw;
    LPDIRECTSOUNDCAPTUREBUFFER dscb = ds->dsound_capture_buffer;
    int err = dsound_unlock_in(dscb, buf, NULL, len, 0);

    if (err) {
        dolog("Failed to unlock buffer!!\n");
        return;
    }
    hw->pos_emul = (hw->pos_emul + len) % hw->size_emul;
}

static void dsound_audio_fini (void *opaque)
{
    HRESULT hr;
    dsound *s = opaque;

    if (!s->dsound) {
        g_free(s);
        return;
    }

    hr = IDirectSound_Release (s->dsound);
    if (FAILED (hr)) {
        dsound_logerr (hr, "Could not release DirectSound\n");
    }
    s->dsound = NULL;

    if (!s->dsound_capture) {
        g_free(s);
        return;
    }

    hr = IDirectSoundCapture_Release (s->dsound_capture);
    if (FAILED (hr)) {
        dsound_logerr (hr, "Could not release DirectSoundCapture\n");
    }
    s->dsound_capture = NULL;

    g_free(s);
}

static void *dsound_audio_init(Audiodev *dev, Error **errp)
{
    int err;
    HRESULT hr;
    dsound *s = g_new0(dsound, 1);
    AudiodevDsoundOptions *dso;

    assert(dev->driver == AUDIODEV_DRIVER_DSOUND);
    s->dev = dev;
    dso = &dev->u.dsound;

    if (!dso->has_latency) {
        dso->has_latency = true;
        dso->latency = 10000; /* 10 ms */
    }

    hr = CoInitialize (NULL);
    if (FAILED (hr)) {
        dsound_logerr (hr, "Could not initialize COM\n");
        dsound_emit_driver_missing_stats();
        g_free(s);
        return NULL;
    }

    hr = CoCreateInstance (
        &CLSID_DirectSound,
        NULL,
        CLSCTX_ALL,
        &IID_IDirectSound,
        (void **) &s->dsound
        );
    if (FAILED (hr)) {
        dsound_logerr (hr, "Could not create DirectSound instance\n");
        dsound_emit_driver_missing_stats();
        g_free(s);
        return NULL;
    }

    hr = IDirectSound_Initialize (s->dsound, NULL);
    if (FAILED (hr)) {
        dsound_logerr (hr, "Could not initialize DirectSound\n");
        dsound_emit_driver_missing_stats();

        hr = IDirectSound_Release (s->dsound);
        if (FAILED (hr)) {
            dsound_logerr (hr, "Could not release DirectSound\n");
        }
        g_free(s);
        return NULL;
    }

    if (dso->in && dso->in->has_voices && !dso->in->voices) {
        /* 纯播放设备不初始化宿主录音接口。 */
        if (dsound_set_cooperative_level(s)) {
            dsound_audio_fini(s);
            return NULL;
        }
        return s;
    }

    hr = CoCreateInstance (
        &CLSID_DirectSoundCapture,
        NULL,
        CLSCTX_ALL,
        &IID_IDirectSoundCapture,
        (void **) &s->dsound_capture
        );
    if (FAILED (hr)) {
        dsound_logerr (hr, "Could not create DirectSoundCapture instance\n");
    } else {
        hr = IDirectSoundCapture_Initialize (s->dsound_capture, NULL);
        if (FAILED (hr)) {
            dsound_logerr (hr, "Could not initialize DirectSoundCapture\n");

            hr = IDirectSoundCapture_Release (s->dsound_capture);
            if (FAILED (hr)) {
                dsound_logerr (hr, "Could not release DirectSoundCapture\n");
            }
            s->dsound_capture = NULL;
        }
    }

    err = dsound_set_cooperative_level(s);
    if (err) {
        dsound_audio_fini (s);
        return NULL;
    }

    return s;
}

static int dsound_voice_init_out(HWVoiceOut *hw, struct audsettings *as,
                                 void *drv_opaque)
{
    DSoundVoiceOut *ds = (DSoundVoiceOut *) hw;

    ds->stats_enabled = dsound_stats_env_enabled();
    if (dsound_init_out(hw, as, drv_opaque)) {
        ds->audio_state = DSOUND_AUDIO_STATE_DRIVER_MISSING;
        dsound_emit_stats(ds, g_get_monotonic_time() * 1000, true);
        return -1;
    }

    ds->clear_stale = g_strcmp0(g_getenv("SINAPIS_DSOUND_CLEAR_STALE"), "0") != 0;
    ds->playing = false;
    ds->has_audio = false;
    ds->recent_audio_active = false;
    ds->dirty_tail = 0;
    ds->last_poll_ns = 0;
    ds->last_stats_ns = 0;
    ds->audio_state = DSOUND_AUDIO_STATE_IDLE_NO_PLAYBACK;
    dsound_ring_init(&ds->ring, (uint32_t)hw->size_emul,
                     (uint32_t)hw->info.bytes_per_frame, 0, false);
    return 0;
}

static void dsound_voice_fini_out(HWVoiceOut *hw)
{
    DSoundVoiceOut *ds = (DSoundVoiceOut *) hw;
    int64_t now_ns = g_get_monotonic_time() * 1000;

    dsound_account_elapsed(ds, now_ns, false);
    dsound_emit_stats(ds, now_ns, true);
    dsound_fini_out(hw);
}

static struct audio_pcm_ops dsound_pcm_ops = {
    .init_out = dsound_voice_init_out,
    .fini_out = dsound_voice_fini_out,
    .write    = audio_generic_write,
    .buffer_get_free = dsound_buffer_get_free,
    .get_buffer_out = dsound_get_buffer_out,
    .put_buffer_out = dsound_put_buffer_out,
    .enable_out = dsound_enable_out,

    .init_in  = dsound_init_in,
    .fini_in  = dsound_fini_in,
    .read     = audio_generic_read,
    .get_buffer_in = dsound_get_buffer_in,
    .put_buffer_in = dsound_put_buffer_in,
    .enable_in = dsound_enable_in,
};

static struct audio_driver dsound_audio_driver = {
    .name           = "dsound",
    .descr          = "DirectSound http://wikipedia.org/wiki/DirectSound",
    .init           = dsound_audio_init,
    .fini           = dsound_audio_fini,
    .pcm_ops        = &dsound_pcm_ops,
    .max_voices_out = INT_MAX,
    .max_voices_in  = 1,
    .voice_size_out = sizeof (DSoundVoiceOut),
    .voice_size_in  = sizeof (DSoundVoiceIn)
};

static void register_audio_dsound(void)
{
    audio_driver_register(&dsound_audio_driver);
}
type_init(register_audio_dsound);
