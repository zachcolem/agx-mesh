// SPDX-License-Identifier: MIT
// Two DRM drivers. Never send private requests to the other driver.
#define _GNU_SOURCE
#include "agx_internal.h"
#define __wrap_open mock_open
#define __wrap_ioctl mock_request
#include "mock-drm.h"
#undef __wrap_open
#undef __wrap_ioctl
#include <assert.h>
#include <dirent.h>

static const char *apple = "/dev/dri/renderD130";
static int other;

int __wrap_scandir(const char *dir, struct dirent ***out, int (*filter)(const struct dirent *),
                   int (*cmp)(const struct dirent **, const struct dirent **))
{
    assert(!strcmp(dir, "/dev/dri"));
    *out = calloc(2, sizeof(**out));
    for (int i = 0; i < 2; ++i) {
        struct dirent *d = (*out)[i] = calloc(1, sizeof(*d));
        strcpy(d->d_name, i ? "renderD130" : "renderD129");
        assert(!filter || filter(d));
    }
    assert(!cmp || cmp((const struct dirent **)*out, (const struct dirent **)*out + 1) < 0);
    return 2;
}

int __wrap_open(const char *path, int flags, ...)
{
    if (!strcmp(path, apple))
        return mock_open(MOCK_NODE, flags);
    if (!strcmp(path, MOCK_NODE)) {
        mock_reset();
        return other = memfd_create("other", MFD_CLOEXEC);
    }
    errno = EACCES;
    return -1;
}

int __wrap_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (mock.opens && fd == mock.fd) {
        if (req == DRM_IOCTL_VERSION) {
            memcpy(((struct drm_version *)arg)->name, "asahi", 5);
            return 0;
        }
        return mock_request(fd, req, arg);
    }
    assert(fd == other && req == DRM_IOCTL_VERSION);
    struct drm_version *v = arg;
    strcpy(v->name, "longer");
    v->name_len = 6;
    return 0;
}

int main(void)
{
    assert(!unsetenv("AGX_RENDER_NODE"));
    assert(!setenv("AGX_ALLOW_UNVALIDATED", "1", 1));
    char path[256];
    assert(!ba_probe(path, sizeof(path)) && !strcmp(path, apple));
    struct ba_device *dev = ba_open(4096, 2);
    assert(dev && mock.opens == 1);
    ba_close(dev);
    assert(!setenv("AGX_RENDER_NODE", MOCK_NODE, 1));
    assert(!ba_open(4096, 2));
    assert(!setenv("AGX_RENDER_NODE", apple, 1));
    dev = ba_open(4096, 2);
    assert(dev);
    ba_close(dev);
    assert(!unsetenv("AGX_RENDER_NODE"));
    apple = "";
    mock_reset();
    assert(!ba_open(4096, 2));
    puts("PASS render node discovery and strict override");
}
