// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include "agx_internal.h"
#include "agx-runtime/runtime.h"
#include <asahi_drm.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/sync_file.h>
#include <stdio.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

struct ba_device *open_mock_device(uint64_t features);

static struct interop_mock {
    int calls, fail, bound, gem, exports, submits, waits;
    int input_fd, input_status, output_status, vm_error;
    uint32_t next, input, output;
    int inputs[128], timeout;
    time_t seconds;
} m;

int __wrap_clock_gettime(clockid_t clock, struct timespec *t)
{
    assert(clock == CLOCK_MONOTONIC);
    *t = (struct timespec){ .tv_sec = m.seconds };
    return 0;
}

int interop_ioctl(int fd, unsigned long req, void *arg)
{
    if (++m.calls == m.fail) {
        errno = EIO;
        return -1;
    }
    switch (req) {
    case DRM_IOCTL_PRIME_FD_TO_HANDLE: {
        struct drm_prime_handle *p = arg;
        assert(!p->flags && !p->handle && p->fd >= 0);
        p->handle = 98;
        m.gem = 1;
        return 0;
    }
    case DRM_IOCTL_ASAHI_VM_BIND: {
        struct drm_asahi_vm_bind *b = arg;
        struct drm_asahi_gem_bind_op *op = (void *)(uintptr_t)b->userptr;
        assert(b->vm_id == 7 && b->num_binds == 1 && b->stride == sizeof(*op) && !b->pad);
        assert(m.gem && op->addr >= PAGE_BYTES && !(op->addr % PAGE_BYTES));
        assert(op->range == PAGE_BYTES && op->addr + op->range <= BA_BASE);
        if (op->flags == DRM_ASAHI_BIND_UNBIND) {
            assert(!op->handle && !op->offset && m.bound > 0);
            --m.bound;
        } else {
            assert(op->flags == (DRM_ASAHI_BIND_READ | DRM_ASAHI_BIND_WRITE));
            assert(op->handle == 98 && op->offset == PAGE_BYTES);
            ++m.bound;
        }
        return 0;
    }
    case DRM_IOCTL_GEM_CLOSE:
        assert(m.gem && !m.bound && ((struct drm_gem_close *)arg)->handle == 98);
        m.gem = 0;
        return 0;
    case DRM_IOCTL_SYNCOBJ_CREATE: {
        struct drm_syncobj_create *c = arg;
        assert(!c->flags && ++m.next <= 42 + 2 * AGX_FENCE_SLOTS - 1);
        c->handle = m.next;
        return 0;
    }
    case DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE: {
        struct drm_syncobj_handle *s = arg;
        assert(s->flags == DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE);
        assert(s->fd == m.input_fd && !s->pad && s->handle > 42);
        m.input = s->handle;
        m.inputs[m.input] = 1;
        return 0;
    }
    case DRM_IOCTL_ASAHI_SUBMIT: {
        struct drm_asahi_submit *s = arg;
        struct drm_asahi_sync *sync = (void *)(uintptr_t)s->syncs;
        assert(s->out_sync_count == 1 && s->in_sync_count <= 1 && !s->flags);
        if (s->in_sync_count) {
            assert(sync->handle == m.input && !sync->timeline_value);
            assert(sync->sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
            ++sync;
        }
        assert(!sync->timeline_value && sync->sync_type == DRM_ASAHI_SYNC_SYNCOBJ);
        m.output = sync->handle;
        assert(m.output && m.output != m.input);
        ++m.submits;
        return 0;
    }
    case DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD: {
        struct drm_syncobj_handle *s = arg;
        assert(s->flags == DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE);
        assert(s->handle == m.output && !s->pad && s->fd == -1);
        ++m.exports;
        s->fd = dup(fd);
        assert(s->fd >= 0);
        return 0;
    }
    case DRM_IOCTL_SYNCOBJ_WAIT: {
        struct drm_syncobj_wait *w = arg;
        assert(w->count_handles == 1 && !w->flags);
        if (m.inputs[*(uint32_t *)(uintptr_t)w->handles]) {
            // Simulate a producer that signals three seconds into retirement.
            assert(w->timeout_nsec == (m.seconds + 30) * 1000000000LL);
            if (m.timeout) {
                errno = ETIME;
                return -1;
            }
            m.seconds += 3;
            if (!m.input_status)
                m.input_status = 1;
        } else {
            assert(w->timeout_nsec == (m.seconds + 2) * 1000000000LL);
        }
        ++m.waits;
        return 0;
    }
    case SYNC_IOC_FILE_INFO:
        ((struct sync_file_info *)arg)->status = fd == m.input_fd ? m.input_status : m.output_status;
        return 0;
    case DRM_IOCTL_ASAHI_GET_PARAMS: {
        struct drm_asahi_get_params *g = arg;
        assert(g->param_group == DRM_ASAHI_PARAM_GROUP_VM_STATUS);
        ((struct drm_asahi_vm_status *)(uintptr_t)g->pointer)->error = m.vm_error;
        return 0;
    }
    default:
        assert(0);
    }
}

static int fd_count(void)
{
    DIR *dir = opendir("/proc/self/fd");
    assert(dir);
    int n = 0;
    while (readdir(dir))
        ++n;
    closedir(dir);
    return n;
}

static struct ba_device *start(uint64_t features)
{
    m = (struct interop_mock){ .next = 42, .input_fd = -1, .output_status = 1 };
    return open_mock_device(features);
}

static const struct ba_span spans[] = {{0, 1, 0}, {1, 1, 0}};

static void mappings(int fd)
{
    struct ba_device *dev = start(0);
    uint64_t a, b;
    uint32_t h, k;
    assert(ba_import_dmabuf(dev, fd, 0, 0, &a, &h));
    assert(ba_import_dmabuf(dev, fd, 1, PAGE_BYTES, &a, &h));
    assert(ba_import_dmabuf(dev, fd, 0, PAGE_BYTES - 1, &a, &h));
    assert(ba_import_dmabuf(dev, fd, PAGE_BYTES, PAGE_BYTES * 2, &a, &h));
    assert(ba_import_dmabuf(dev, fd, UINT64_MAX - PAGE_BYTES + 1, PAGE_BYTES, &a, &h));
    assert(!m.calls);
    for (int i = 1; i <= 2; ++i) {
        m.fail = m.calls + i;
        assert(ba_import_dmabuf(dev, fd, PAGE_BYTES, PAGE_BYTES, &a, &h));
        assert(!m.gem && !m.bound);
    }
    assert(!ba_import_dmabuf(dev, fd, PAGE_BYTES, PAGE_BYTES, &a, &h));
    m.fail = m.calls + 2;
    assert(ba_import_dmabuf(dev, fd, PAGE_BYTES, PAGE_BYTES, &b, &k));
    assert(m.gem && m.bound == 1);
    assert(!ba_import_dmabuf(dev, fd, PAGE_BYTES, PAGE_BYTES, &b, &k));
    assert(a != b && h == k && ba_release_dmabuf(dev, a, h + 1));
    assert(!ba_release_dmabuf(dev, a, h) && m.gem && m.bound == 1);
    assert(!ba_import_dmabuf(dev, fd, PAGE_BYTES, PAGE_BYTES, &a, &h) && a < b);
    assert(!ba_release_dmabuf(dev, b, k));
    int out;
    assert(!ba_queue_many_sync(dev, spans, 1, -1, &out));
    ba_reset(dev);
    assert(ba_busy(dev) && ba_release_dmabuf(dev, a, h) && m.bound);
    assert(!ba_drain(dev) && !close(out) && m.exports == 1);
    for (int i = 1; i <= 2; ++i) {
        m.fail = m.calls + i;
        assert(ba_release_dmabuf(dev, a, h) && m.gem);
    }
    assert(!ba_release_dmabuf(dev, a, h) && !m.gem && !m.bound);
    assert(ba_release_dmabuf(dev, a, h));
    ba_close(dev);
    assert(fcntl(fd, F_GETFD) >= 0);
}

// Sweep the exact successful ioctl sequence, including both wait and status
// queries. Slot zero already has an output syncobj, so start at slot one.
static int submission(int fd, int fail, int vm)
{
    struct ba_device *dev = start(DRM_ASAHI_FEATURE_PER_COMMAND_INPUT_SYNCS |
                                   (vm ? DRM_ASAHI_FEATURE_VM_STATUS : 0));
    assert(!ba_queue(dev, 0, 1) && !ba_drain(dev));
    m.calls = m.waits = m.exports = m.submits = 0;
    m.fail = fail;
    int out = 123;
    m.input_fd = dup(fd);
    int rc = ba_queue_many_sync(dev, spans, 2, m.input_fd, &out);
    assert(!m.waits && ba_busy(dev) == m.submits);
    assert(rc ? out == -1 : out >= 0);
    if (!rc)
        assert(!close(out));
    int drain = ba_drain(dev);
    assert(!!fail == !!(rc || drain));
    if (ba_busy(dev))
        assert(drain && !ba_drain(dev));
    assert(!ba_busy(dev));
    if (!fail)
        assert(m.exports == 1 && m.waits == 2 && m.input_status == 1);
    ba_close(dev);
    return m.calls;
}

void test_interop(void)
{
    int fd = memfd_create("source", 0);
    assert(fd >= 0 && !ftruncate(fd, 2 * PAGE_BYTES));
    int n = fd_count();
    mappings(fd);
    for (int vm = 0; vm <= 1; ++vm) {
        int calls = submission(fd, 0, vm);
        for (int i = 1; i <= calls; ++i) {
            submission(fd, i, vm);
            assert(fd_count() == n);
        }
    }
    struct ba_device *dev = start(0);
    int out;
    assert(ba_queue_many_sync(dev, NULL, 1, dup(fd), &out) && out == -1);
    assert(ba_queue_many_sync(dev, spans, 2, dup(fd), &out) && !m.submits);
    m.input_status = -EIO;
    m.input_fd = dup(fd);
    assert(ba_queue_many_sync(dev, spans, 1, m.input_fd, &out) && !m.submits);
    ba_close(dev);
    for (int i = 0; i < 3; ++i) {
        dev = start(i == 2 ? DRM_ASAHI_FEATURE_VM_STATUS : 0);
        m.input_fd = dup(fd);
        assert(!ba_queue_many_sync(dev, spans, 1, m.input_fd, NULL));
        if (!i)
            m.input_status = -EIO;
        else if (i == 1)
            m.output_status = -EIO;
        else
            m.vm_error = -EIO;
        assert(ba_drain(dev) && !ba_busy(dev) && ba_queue(dev, 0, 1));
        ba_close(dev);
    }
    dev = start(0);
    m.input_fd = dup(fd);
    assert(!ba_queue_many_sync(dev, spans, 1, m.input_fd, &out));
    m.timeout = 1;
    assert(ba_drain(dev) && ba_busy(dev) && !close(out));
    ba_close(dev); // Persistent timeout must still release retained descriptors.
    assert(fd_count() == n);

    dev = start(DRM_ASAHI_FEATURE_VM_STATUS);
    for (unsigned i = 0; i <= AGX_FENCE_SLOTS; ++i) {
        m.input_fd = dup(fd);
        assert(!ba_queue_many_sync(dev, spans, 1, m.input_fd, &out));
        assert(!close(out));
    }
    assert(m.waits == 2 && !ba_drain(dev) && m.exports == AGX_FENCE_SLOTS + 1);
    ba_close(dev);
    assert(fd_count() == n && !close(fd));
    puts("PASS DMA-BUF aliases, sync_file handoff, ring wrap and ioctl failures");
}
