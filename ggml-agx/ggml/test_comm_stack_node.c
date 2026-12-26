// SPDX-License-Identifier: MIT
// The fake render node of agx-runtime/tests/mock-drm.h in real time, with a
// GPU: a thread that runs the launches of each command, one command at a time
// in the order they were submitted. A fence signals when its command is done.
// The checks of mock-drm.h stay in force: whatever the host has not waited for
// must stay as it was submitted. With NODE_PACK_MAIN: the program that writes
// the test's kernel pack.
#define _GNU_SOURCE
#include "agx_internal.h"
#include <sys/types.h>
// The node's own calls, behind the ones below.
#define __wrap_ioctl node_ioctl
#define __wrap_open node_open
#define __wrap_clock_gettime node_clock_gettime
int node_ioctl(int fd, unsigned long req, ...);
int node_open(const char *path, int flags, ...);
void *__real_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off);
#define MOCK_MMAP __real_mmap // the node's own view is not the host's
#include "mock-drm.h"
#undef __wrap_ioctl
#undef __wrap_open
#undef __wrap_clock_gettime
#include "test_comm_stack_node.h"
#include <pthread.h>

const char *const stack_kernels[] = {"linear_element", "comm_copy", "comm_copy_c", "comm_mark", "comm_wait",
                                     "comm_wait_hb", "comm_add", "comm_add_c", "comm_copy_mark", "comm_copy_mark_c",
                                     "comm_wait_f"};
const unsigned stack_kernel_count = sizeof(stack_kernels) / sizeof(*stack_kernels);

#ifdef NODE_PACK_MAIN
int main(int argc, char **argv)
{
    FILE *f = argc == 2 ? fopen(argv[1], "wb") : NULL;
    if (!f)
        return 1;
    unsigned cursor = 0;
    for (unsigned i = 0; i < stack_kernel_count; ++i) {
        char name[32] = {0};
        struct ba_kernel k;
        const uint8_t code[8] = {0};
        strncpy(name, stack_kernels[i], sizeof(name) - 1);
        cursor = mock_kernel(&k, i + 1, cursor);
        if (fwrite(name, sizeof(name), 1, f) != 1 || fwrite(&k, sizeof(k), 1, f) != 1 ||
            fwrite(code, k.code_size, 1, f) != 1)
            return 1;
    }
    return fclose(f) ? 1 : 0;
}
#else
struct launch {
    unsigned id;
    struct ba_args args;
};
struct job {
    struct job *next;
    uint32_t sync;
    unsigned submission, commands, launches;
    unsigned ends[64]; // launches up to the end of each command
    struct launch *launch;
};
// Recursive: a check that fails under it aborts, and the runtime's stop guard then asks this node about the GPU.
static pthread_mutex_t lock = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;
static pthread_cond_t work = PTHREAD_COND_INITIALIZER, finished;
static struct job *head, *tail, *building;
static struct stack_gpu gpu;
static int running;
static unsigned fence_timeouts;
static void *host_map[MOCK_GEMS];

static int64_t now_ns(void)
{
    struct timespec ts;
    __real_clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * INT64_C(1000000000) + ts.tv_nsec;
}

static void *gpu_thread(void *arg)
{
    (void)arg;
    pthread_mutex_lock(&lock);
    for (;;) {
        while (!head)
            pthread_cond_wait(&work, &lock);
        struct job *j = head;
        pthread_mutex_unlock(&lock);
        for (unsigned c = 0, i = 0; c < j->commands; ++c) {
            for (; i < j->ends[c]; ++i)
                gpu.launch(j->launch[i].id, &j->launch[i].args);
            gpu.command_end();
        }
        pthread_mutex_lock(&lock);
        const int64_t now = now_ns();
        mock.fence[j->sync] = now;
        for (unsigned i = 0; i < mock.nflight; ++i)
            if (mock.flight[i].submission == j->submission)
                mock.flight[i].done = now;
        if (!(head = j->next))
            tail = NULL;
        free(j->launch);
        free(j);
        pthread_cond_broadcast(&finished);
    }
    return NULL;
}

// Called by the node for every command of a submission it accepts.
static void on_command(const struct mock_command *cmd, const struct mock_step *steps, unsigned count)
{
    struct job *j = building;
    if (!j || j->commands == sizeof(j->ends) / sizeof(*j->ends))
        mock_die("unexpected command");
    j->sync = cmd->sync;
    j->submission = cmd->submission;
    j->launch = realloc(j->launch, (j->launches + count) * sizeof(*j->launch));
    if (!j->launch)
        mock_die("out of memory");
    for (unsigned i = 0; i < count; ++i)
        j->launch[j->launches++] = (struct launch){mock_ids[i], steps[i].args};
    j->ends[j->commands++] = j->launches;
}

void stack_node_start(const struct stack_gpu *g)
{
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) || pthread_condattr_setclock(&attr, CLOCK_MONOTONIC) ||
        pthread_cond_init(&finished, &attr))
        mock_die("no condition variable");
    gpu = *g;
    mock.vm_status = 1;
    mock.own_kernels = 1;
    mock.on_command = on_command;
}

int __wrap_open(const char *path, int flags, ...)
{
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t)va_arg(ap, int);
        va_end(ap);
    }
    if (strcmp(path, MOCK_NODE))
        return __real_open(path, flags, mode);
    pthread_mutex_lock(&lock);
    mock.now = now_ns();
    const int fd = node_open(path, flags);
    pthread_mutex_unlock(&lock);
    return fd;
}

int __wrap_clock_gettime(clockid_t clock, struct timespec *ts)
{
    return __real_clock_gettime(clock, ts);
}

void *__wrap_mmap(void *addr, size_t len, int prot, int flags, int fd, off_t off)
{
    void *p = __real_mmap(addr, len, prot, flags, fd, off);
    pthread_mutex_lock(&lock);
    if (p != MAP_FAILED && mock.opens && fd == mock.fd)
        for (unsigned g = 1; g <= mock.gems; ++g)
            if (mock.gem[g].offset == (uint64_t)off && mock.gem[g].size)
                host_map[g] = p;
    pthread_mutex_unlock(&lock);
    return p;
}

void *stack_node_memory(uint64_t va, size_t bytes)
{
    pthread_mutex_lock(&lock);
    const int g = mock_gem_of(va, bytes);
    if (!g || !host_map[g])
        mock_die("the GPU uses memory that is not bound, or that the host never mapped");
    void *p = (uint8_t *)host_map[g] + (va - mock.gem[g].va);
    pthread_mutex_unlock(&lock);
    return p;
}

int __wrap_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    pthread_mutex_lock(&lock);
    if (!mock.opens || (fd != mock.fd && req != SYNC_IOC_FILE_INFO)) {
        pthread_mutex_unlock(&lock);
        return __real_ioctl(fd, req, arg);
    }
    if (req == DRM_IOCTL_SYNCOBJ_WAIT) {
        const struct drm_syncobj_wait *wait = arg;
        const uint32_t handle = wait->count_handles == 1 ? *(const uint32_t *)(uintptr_t)wait->handles : 0;
        const struct timespec until = {wait->timeout_nsec / 1000000000, wait->timeout_nsec % 1000000000};
        while (handle && handle <= mock.syncs && mock.fence[handle] == MOCK_NEVER && now_ns() < wait->timeout_nsec)
            pthread_cond_timedwait(&finished, &lock, &until);
    } else if (req == DRM_IOCTL_ASAHI_SUBMIT && !(building = calloc(1, sizeof(*building)))) {
        mock_die("out of memory");
    }
    mock.now = now_ns();
    const int rc = node_ioctl(fd, req, arg);
    const int err = errno;
    if (req == DRM_IOCTL_SYNCOBJ_WAIT && rc < 0 && err == ETIME)
        ++fence_timeouts;
    if (req == DRM_IOCTL_ASAHI_SUBMIT) {
        struct job *j = building;
        building = NULL;
        if (rc || !j->commands) { // refused, or one of agx.c's own programs
            free(j->launch);
            free(j);
        } else {
            mock.fence[j->sync] = MOCK_NEVER;
            for (unsigned i = 0; i < mock.nflight; ++i)
                if (mock.flight[i].submission == j->submission)
                    mock.flight[i].done = MOCK_NEVER;
            const unsigned depth = mock_depth();
            mock.depth_max = depth > mock.depth_max ? depth : mock.depth_max;
            if (tail)
                tail->next = j;
            else
                head = j;
            tail = j;
            pthread_t t;
            if (!running && (pthread_create(&t, NULL, gpu_thread, NULL) || pthread_detach(t)))
                mock_die("no GPU thread");
            running = 1;
            pthread_cond_signal(&work);
        }
    }
    pthread_mutex_unlock(&lock);
    errno = err;
    return rc;
}

void stack_node_wait_idle(void)
{
    pthread_mutex_lock(&lock);
    while (head)
        pthread_cond_wait(&finished, &lock);
    pthread_mutex_unlock(&lock);
}

struct stack_stats stack_node_stats(void)
{
    pthread_mutex_lock(&lock);
    const struct stack_stats s = {mock.submits, mock.commands, mock.depth_max, fence_timeouts};
    pthread_mutex_unlock(&lock);
    return s;
}
#endif
