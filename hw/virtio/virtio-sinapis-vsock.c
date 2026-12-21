/*
 * Sinapis userspace virtio-vsock transport.
 * Copyright (c) 2026 Sinapis contributors
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 * The private chardev carries standard little-endian virtio_vsock_hdr frames.
 * The daemon owns stream/credit semantics; this device only moves bounded
 * packets across guest virtqueues. No host AF_VSOCK or kernel vhost is used.
 */
#include "qemu/osdep.h"
#include "chardev/char-fe.h"
#include "hw/qdev-properties.h"
#include "hw/qdev-properties-system.h"
#include "hw/virtio/virtio.h"
#include "hw/virtio/virtio-pci.h"
#include "migration/vmstate.h"
#include "qapi/error.h"
#include "qemu/iov.h"
#include "qemu/main-loop.h"
#include "qemu/module.h"
#include "standard-headers/linux/virtio_vsock.h"
#include "system/runstate.h"

#define TYPE_SINAPIS_VSOCK "sinapis-vsock-device"
#define TYPE_SINAPIS_VSOCK_PCI "sinapis-vsock-pci-base"
#define PACKET_BYTES (65536 + sizeof(struct virtio_vsock_hdr))
/* iOS requires a page-sized descriptor table: 256 descriptors, not 128. */
#define QUEUE_SIZE 256
OBJECT_DECLARE_SIMPLE_TYPE(SinapisVSock, SINAPIS_VSOCK)
OBJECT_DECLARE_SIMPLE_TYPE(SinapisVSockPCI, SINAPIS_VSOCK_PCI)

struct SinapisVSock {
    VirtIODevice parent_obj;
    CharBackend chr;
    uint64_t guest_cid;
    VirtQueue *rx, *tx, *event;
    uint8_t incoming[PACKET_BYTES], outgoing[PACKET_BYTES];
    size_t received, expected, rx_offset, sent, sending;
    VirtQueueElement *pending;
    guint watch;
    QEMUBH *continue_tx;
    VMChangeStateEntry *vmstate;
    bool connected, transport_reset, discard_tx;
};

struct SinapisVSockPCI {
    VirtIOPCIProxy parent_obj;
    SinapisVSock vdev;
};

static bool driver_running(SinapisVSock *s)
{
    VirtIODevice *vdev = VIRTIO_DEVICE(s);
    return !virtio_device_disabled(vdev) &&
           (vdev->status & VIRTIO_CONFIG_S_DRIVER_OK) &&
           runstate_is_running();
}

static bool ready(SinapisVSock *s)
{
    return s->connected && driver_running(s);
}

static void discard_stale_tx(SinapisVSock *s)
{
    unsigned dropped = 0;
    VirtQueueElement *elem;

    if (!virtio_queue_ready(s->tx)) {
        return;
    }
    while (dropped < VIRTQUEUE_MAX_SIZE &&
           (elem = virtqueue_pop(s->tx, sizeof(*elem)))) {
        virtqueue_push(s->tx, elem, 0);
        g_free(elem);
        dropped++;
    }
    if (dropped) {
        virtio_notify(VIRTIO_DEVICE(s), s->tx);
    }
}

static void reset_event(SinapisVSock *s)
{
    VirtQueueElement *elem;
    struct virtio_vsock_event event = {
        .id = cpu_to_le32(VIRTIO_VSOCK_EVENT_TRANSPORT_RESET),
    };
    if (!s->transport_reset) {
        return;
    }
    /* The next connection can reuse old port numbers. Return stale TX once,
     * before vCPUs resume, even if no reset event buffer is available yet. */
    if (s->discard_tx) {
        s->discard_tx = false;
        discard_stale_tx(s);
    }
    if (!virtio_queue_ready(s->event)) {
        return;
    }
    elem = virtqueue_pop(s->event, sizeof(*elem));
    if (!elem) {
        return;
    }
    if (elem->out_num ||
        iov_from_buf(elem->in_sg, elem->in_num, 0,
                     &event, sizeof(event)) != sizeof(event)) {
        virtqueue_detach_element(s->event, elem, 0);
        virtio_error(VIRTIO_DEVICE(s), "short vsock reset event buffer");
    } else {
        virtqueue_push(s->event, elem, sizeof(event));
        virtio_notify(VIRTIO_DEVICE(s), s->event);
        s->transport_reset = false;
    }
    g_free(elem);
}

static void receive_packet(SinapisVSock *s)
{
    struct virtio_vsock_hdr *hdr = (void *)s->incoming;
    VirtQueueElement *elem;
    size_t capacity, payload, length;
    bool pushed = false;

    while (ready(s) && s->received == s->expected &&
           s->expected >= sizeof(*hdr) && virtio_queue_ready(s->rx)) {
        elem = virtqueue_pop(s->rx, sizeof(*elem));
        if (!elem) {
            break;
        }
        capacity = iov_size(elem->in_sg, elem->in_num);
        payload = s->expected - sizeof(*hdr) - s->rx_offset;
        if (elem->out_num || capacity < sizeof(*hdr) ||
            (payload && capacity == sizeof(*hdr))) {
            virtqueue_detach_element(s->rx, elem, 0);
            g_free(elem);
            virtio_error(VIRTIO_DEVICE(s), "short vsock receive buffer");
            break;
        }
        length = MIN(payload, capacity - sizeof(*hdr));
        hdr->len = cpu_to_le32(length);
        if (!s->rx_offset) {
            iov_from_buf(elem->in_sg, elem->in_num, 0,
                         s->incoming, sizeof(*hdr) + length);
        } else {
            iov_from_buf(elem->in_sg, elem->in_num, 0, hdr, sizeof(*hdr));
            iov_from_buf(elem->in_sg, elem->in_num, sizeof(*hdr),
                         s->incoming + sizeof(*hdr) + s->rx_offset, length);
        }
        virtqueue_push(s->rx, elem, sizeof(*hdr) + length);
        g_free(elem);
        pushed = true;
        if (length == payload) {
            s->received = s->rx_offset = 0;
            s->expected = sizeof(*hdr);
            break;
        }
        s->rx_offset += length;
    }
    if (pushed) {
        virtio_notify(VIRTIO_DEVICE(s), s->rx);
    }
}

static int can_read(void *opaque)
{
    SinapisVSock *s = opaque;
    if (!ready(s) || s->received >= s->expected) {
        return 0;
    }
    return s->expected - s->received;
}

static void read_packet(void *opaque, const uint8_t *buf, int len)
{
    SinapisVSock *s = opaque;
    struct virtio_vsock_hdr *hdr = (void *)s->incoming;
    if (len < 0 || len > s->expected - s->received) {
        qemu_chr_fe_disconnect(&s->chr);
        return;
    }
    memcpy(s->incoming + s->received, buf, len);
    s->received += len;
    if (s->received == sizeof(*hdr)) {
        uint32_t payload = le32_to_cpu(hdr->len);
        if (payload > PACKET_BYTES - sizeof(*hdr) ||
            le16_to_cpu(hdr->type) != VIRTIO_VSOCK_TYPE_STREAM ||
            le64_to_cpu(hdr->src_cid) != 2 ||
            le64_to_cpu(hdr->dst_cid) != s->guest_cid ||
            (payload && le16_to_cpu(hdr->op) != VIRTIO_VSOCK_OP_RW)) {
            qemu_chr_fe_disconnect(&s->chr);
            return;
        }
        s->expected = sizeof(*hdr) + payload;
    }
    receive_packet(s);
}

static void transmit(void *opaque);

static gboolean writable(void *unused, GIOCondition condition, void *opaque)
{
    SinapisVSock *s = opaque;
    s->watch = 0;
    if (condition & (G_IO_HUP | G_IO_ERR)) {
        qemu_chr_fe_disconnect(&s->chr);
    } else {
        transmit(s);
    }
    return G_SOURCE_REMOVE;
}

static void transmit(void *opaque)
{
    SinapisVSock *s = opaque;
    struct virtio_vsock_hdr *hdr = (void *)s->outgoing;
    unsigned budget = QUEUE_SIZE;
    bool pushed = false;

    if (!ready(s) || !virtio_queue_ready(s->tx) || s->watch) {
        return;
    }
    while (budget--) {
        if (!s->pending) {
            s->pending = virtqueue_pop(s->tx, sizeof(*s->pending));
            if (!s->pending) {
                goto notify;
            }
            s->sending = iov_size(s->pending->out_sg, s->pending->out_num);
            if (s->pending->in_num || s->sending < sizeof(*hdr) ||
                s->sending > sizeof(s->outgoing)) {
                goto bad_packet;
            }
            iov_to_buf(s->pending->out_sg, s->pending->out_num, 0,
                       s->outgoing, s->sending);
            if (le32_to_cpu(hdr->len) != s->sending - sizeof(*hdr) ||
                le64_to_cpu(hdr->src_cid) != s->guest_cid ||
                le64_to_cpu(hdr->dst_cid) != 2) {
                goto bad_packet;
            }
            s->sent = 0;
        }
        while (s->sent < s->sending) {
            int n = qemu_chr_fe_write(&s->chr, s->outgoing + s->sent,
                                      s->sending - s->sent);
            if (n > 0) {
                s->sent += n;
                continue;
            }
            s->watch = qemu_chr_fe_add_watch(&s->chr,
                         G_IO_OUT | G_IO_HUP | G_IO_ERR, writable, s);
            if (!s->watch) {
                qemu_chr_fe_disconnect(&s->chr);
            }
            goto notify;
        }
        virtqueue_push(s->tx, s->pending, 0);
        g_clear_pointer(&s->pending, g_free);
        pushed = true;
    }
    qemu_bh_schedule(s->continue_tx);
    goto notify;

bad_packet:
    virtqueue_detach_element(s->tx, s->pending, 0);
    g_clear_pointer(&s->pending, g_free);
    virtio_error(VIRTIO_DEVICE(s), "invalid vsock transmit packet");

notify:
    if (pushed) {
        virtio_notify(VIRTIO_DEVICE(s), s->tx);
    }
}

typedef enum PendingDisposition {
    CLEAR_DETACH = 0,
    CLEAR_PUSH,
    CLEAR_UNPOP,
} PendingDisposition;

static void clear_pending(SinapisVSock *s, PendingDisposition mode)
{
    if (s->watch) {
        g_source_remove(s->watch);
        s->watch = 0;
    }
    qemu_bh_cancel(s->continue_tx);
    if (s->pending) {
        if (mode == CLEAR_PUSH) {
            virtqueue_push(s->tx, s->pending, 0);
            virtio_notify(VIRTIO_DEVICE(s), s->tx);
        } else if (mode == CLEAR_UNPOP) {
            virtqueue_unpop(s->tx, s->pending, 0);
        } else {
            virtqueue_detach_element(s->tx, s->pending, 0);
        }
        g_clear_pointer(&s->pending, g_free);
    }
    s->received = s->rx_offset = s->sent = s->sending = 0;
    s->expected = sizeof(struct virtio_vsock_hdr);
}

static void handle_queue(VirtIODevice *vdev, VirtQueue *vq);

static void chr_event(void *opaque, QEMUChrEvent event)
{
    SinapisVSock *s = opaque;
    VirtIODevice *vdev = VIRTIO_DEVICE(s);
    if (event == CHR_EVENT_CLOSED) {
        s->connected = false;
        if (driver_running(s)) {
            clear_pending(s, CLEAR_PUSH);
        } else if (!virtio_device_disabled(vdev) &&
                   (vdev->status & VIRTIO_CONFIG_S_DRIVER_OK)) {
            clear_pending(s, CLEAR_UNPOP);
            s->discard_tx = true;
        } else {
            clear_pending(s, CLEAR_DETACH);
        }
        s->transport_reset = true;
        if (driver_running(s)) {
            reset_event(s);
        }
    } else if (event == CHR_EVENT_OPENED) {
        s->connected = true;
        handle_queue(vdev, NULL);
    }
}

static void handle_queue(VirtIODevice *vdev, VirtQueue *vq)
{
    SinapisVSock *s = SINAPIS_VSOCK(vdev);
    if (!driver_running(s)) {
        return;
    }
    /* Deliver pending transport reset even before the host daemon reconnects. */
    reset_event(s);
    if (!s->connected) {
        return;
    }
    receive_packet(s);
    qemu_chr_fe_accept_input(&s->chr);
    transmit(s);
}

static void vm_changed(void *opaque, bool running, RunState state)
{
    if (running) {
        handle_queue(VIRTIO_DEVICE(opaque), NULL);
    }
}

static int set_status(VirtIODevice *vdev, uint8_t status)
{
    vdev->status = status;
    handle_queue(vdev, NULL);
    return 0;
}

static void reset_device(VirtIODevice *vdev)
{
    SinapisVSock *s = SINAPIS_VSOCK(vdev);
    clear_pending(s, CLEAR_DETACH);
    s->transport_reset = false;
    s->discard_tx = false;
    /* A socket client can still be connecting during initial virtio reset. */
    if (s->connected) {
        qemu_chr_fe_disconnect(&s->chr);
    }
}

static void get_config(VirtIODevice *vdev, uint8_t *config)
{
    struct virtio_vsock_config value = {
        .guest_cid = cpu_to_le64(SINAPIS_VSOCK(vdev)->guest_cid),
    };
    memcpy(config, &value, sizeof(value));
}

static uint64_t get_features(VirtIODevice *vdev, uint64_t features, Error **errp)
{
    return features;
}

static void realize(DeviceState *dev, Error **errp)
{
    SinapisVSock *s = SINAPIS_VSOCK(dev);
    VirtIODevice *vdev = VIRTIO_DEVICE(dev);
    if (s->guest_cid < 3 || s->guest_cid >= UINT32_MAX ||
        !qemu_chr_fe_backend_connected(&s->chr)) {
        error_setg(errp, "sinapis-vsock requires guest-cid 3..4294967294 and chardev");
        return;
    }
    virtio_init(vdev, VIRTIO_ID_VSOCK, sizeof(struct virtio_vsock_config));
    s->rx = virtio_add_queue(vdev, QUEUE_SIZE, handle_queue);
    s->tx = virtio_add_queue(vdev, QUEUE_SIZE, handle_queue);
    s->event = virtio_add_queue(vdev, QUEUE_SIZE, handle_queue);
    s->expected = sizeof(struct virtio_vsock_hdr);
    s->continue_tx = qemu_bh_new(transmit, s);
    s->vmstate = qemu_add_vm_change_state_handler(vm_changed, s);
    qemu_chr_fe_set_handlers(&s->chr, can_read, read_packet, chr_event,
                             NULL, s, NULL, true);
}

static void unrealize(DeviceState *dev)
{
    SinapisVSock *s = SINAPIS_VSOCK(dev);
    qemu_chr_fe_set_handlers(&s->chr, NULL, NULL, NULL, NULL, NULL, NULL, false);
    qemu_del_vm_change_state_handler(s->vmstate);
    clear_pending(s, CLEAR_DETACH);
    qemu_bh_delete(s->continue_tx);
    qemu_chr_fe_deinit(&s->chr, false);
    virtio_delete_queue(s->rx);
    virtio_delete_queue(s->tx);
    virtio_delete_queue(s->event);
    virtio_cleanup(VIRTIO_DEVICE(s));
}

static int vsock_pre_save(void *opaque)
{
    SinapisVSock *s = opaque;
    /*
     * Unpop any pending TX descriptor before disconnecting the chardev:
     * pre_save runs after ram_save_complete so we must not write guest RAM
     * (virtqueue_push) or raise IRQs here, and disconnecting first would
     * synchronously invoke chr_event while runstate is paused.
     */
    bool disconnect = s->connected && ((s->pending && s->sent > 0) || s->received > 0);
    clear_pending(s, CLEAR_UNPOP);
    if (disconnect) {
        qemu_chr_fe_disconnect(&s->chr);
    }
    return 0;
}

static int vsock_pre_load(void *opaque)
{
    SinapisVSock *s = opaque;
    clear_pending(s, CLEAR_DETACH);
    if (s->connected) {
        qemu_chr_fe_disconnect(&s->chr);
    }
    return 0;
}

static int vsock_post_load(void *opaque, int version_id)
{
    SinapisVSock *s = opaque;
    s->transport_reset = true;
    s->discard_tx = VIRTIO_DEVICE(s)->status & VIRTIO_CONFIG_S_DRIVER_OK;
    if (driver_running(s)) {
        reset_event(s);
    }
    return 0;
}

static const VMStateDescription vmstate = {
    .name = "sinapis-vsock",
    .version_id = 1,
    .minimum_version_id = 1,
    .pre_save = vsock_pre_save,
    .pre_load = vsock_pre_load,
    .post_load = vsock_post_load,
    .fields = (const VMStateField[]) {
        VMSTATE_VIRTIO_DEVICE,
        VMSTATE_UINT64(guest_cid, SinapisVSock),
        VMSTATE_END_OF_LIST()
    },
};

/* 冷启动时无回包也可能只是驱动尚未就绪。确认客体能接收重置事件，
 * 且没有等待发往宿主的回复，才允许 daemon 回收静默连接。 */
static bool can_reset_transport(Object *obj, Error **errp)
{
    SinapisVSock *s = SINAPIS_VSOCK(obj);

    return DEVICE(s)->realized && ready(s) && !s->transport_reset &&
           virtio_queue_ready(s->rx) && virtio_queue_ready(s->tx) &&
           virtio_queue_ready(s->event) && !virtio_queue_empty(s->event) &&
           !s->pending && virtio_queue_empty(s->tx);
}

/* DRIVER_OK 并不保证客体已投放接收缓冲。只检查队列，不取走描述符。 */
static bool can_receive_packet(Object *obj, Error **errp)
{
    SinapisVSock *s = SINAPIS_VSOCK(obj);

    return DEVICE(s)->realized && ready(s) && !s->transport_reset &&
           !s->received && virtio_queue_ready(s->tx) &&
           virtio_queue_ready(s->rx) && !virtio_queue_empty(s->rx);
}

static const Property properties[] = {
    DEFINE_PROP_UINT64("guest-cid", SinapisVSock, guest_cid, 3),
    DEFINE_PROP_CHR("chardev", SinapisVSock, chr),
};

static void class_init(ObjectClass *klass, const void *data)
{
    DeviceClass *dc = DEVICE_CLASS(klass);
    VirtioDeviceClass *vc = VIRTIO_DEVICE_CLASS(klass);
    device_class_set_props(dc, properties);
    object_class_property_add_bool(klass, "can-receive-packet",
                                   can_receive_packet, NULL);
    object_class_property_add_bool(klass, "can-reset-transport",
                                   can_reset_transport, NULL);
    dc->vmsd = &vmstate;
    vc->realize = realize;
    vc->unrealize = unrealize;
    vc->get_config = get_config;
    vc->get_features = get_features;
    vc->set_status = set_status;
    vc->reset = reset_device;
}

static void pci_realize(VirtIOPCIProxy *proxy, Error **errp)
{
    SinapisVSockPCI *s = SINAPIS_VSOCK_PCI(proxy);
    if (proxy->nvectors == DEV_NVECTORS_UNSPECIFIED) {
        proxy->nvectors = 3;
    }
    qdev_realize(DEVICE(&s->vdev), BUS(&proxy->bus), errp);
}

static void pci_init(Object *obj)
{
    SinapisVSockPCI *s = SINAPIS_VSOCK_PCI(obj);
    virtio_instance_init_common(obj, &s->vdev, sizeof(s->vdev), TYPE_SINAPIS_VSOCK);
}

static void pci_class_init(ObjectClass *klass, const void *data)
{
    PCIDeviceClass *pc = PCI_DEVICE_CLASS(klass);
    VIRTIO_PCI_CLASS(klass)->realize = pci_realize;
    pc->vendor_id = PCI_VENDOR_ID_REDHAT_QUMRANET;
    pc->device_id = PCI_DEVICE_ID_VIRTIO_VSOCK;
    pc->revision = VIRTIO_PCI_ABI_VERSION;
    pc->class_id = PCI_CLASS_COMMUNICATION_OTHER;
}

static const TypeInfo type_info = {
    .name = TYPE_SINAPIS_VSOCK,
    .parent = TYPE_VIRTIO_DEVICE,
    .instance_size = sizeof(SinapisVSock),
    .class_init = class_init,
};

static const VirtioPCIDeviceTypeInfo pci_info = {
    .base_name = TYPE_SINAPIS_VSOCK_PCI,
    .generic_name = "sinapis-vsock-pci",
    .non_transitional_name = "sinapis-vsock-pci-non-transitional",
    .instance_size = sizeof(SinapisVSockPCI),
    .instance_init = pci_init,
    .class_init = pci_class_init,
};

static void register_types(void)
{
    type_register_static(&type_info);
    virtio_pci_types_register(&pci_info);
}
type_init(register_types)
