// SPDX-License-Identifier: MIT
// Fence waits against a GPU queue that runs its commands in submission order
// (mock-drm.h): the real agx.c and runtime.c, no render node.
#define _GNU_SOURCE
#undef NDEBUG
#include "agx_internal.h"
#include "mock-drm.h"
#include <assert.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>

static struct ba_device *dev;
static unsigned ring; // the fence slot the next ba_queue takes

static uint32_t random32(void)
{
    static uint64_t state = 0x9e3779b97f4a7c15u;
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return (uint32_t)(state >> 16);
}

// agx.c prints the chip it found on stdout.
static int quiet(int restore)
{
    fflush(stdout);
    if (restore >= 0) {
        assert(dup2(restore, STDOUT_FILENO) >= 0 && !close(restore));
        return -1;
    }
    const int saved = dup(STDOUT_FILENO), null = open("/dev/null", O_WRONLY);
    assert(saved >= 0 && null >= 0 && dup2(null, STDOUT_FILENO) >= 0 && !close(null));
    return saved;
}

static void open_device(void)
{
    mock_reset();
    const int saved = quiet(-1);
    dev = ba_open(4096, 512);
    quiet(saved);
    assert(dev);
    ring = 0;
    struct ba_kernel kernel;
    mock_kernel(&kernel, 1, 0);
    assert(!ba_upload(dev, &kernel, "kernel1"));
    uint32_t handle;
    assert(ba_alloc(dev, BA_BUFFERS_VA, PAGE_BYTES, &handle));
    // One saved stream of one dispatch per slot, as distinct graphs.
    for (unsigned slot = 0; slot < 512; ++slot) {
        const struct ba_args args = {.buffers = {BA_BUFFERS_VA}, .push = {slot}, .groups = {1, 1, 1}};
        assert(!ba_begin(dev, slot) && !ba_record(dev, &kernel, &args));
    }
}

static void close_device(void)
{
    ba_close(dev);
    close(mock.fd);
}

static int queue(unsigned slot)
{
    const int rc = ba_queue(dev, slot, 1);
    ring = (ring + !rc) % AGX_FENCE_SLOTS;
    return rc;
}

// Short graphs, each synchronized, until the next submission takes `slot`.
static void rotate(unsigned slot)
{
    mock.command_ns = MOCK_MS;
    mock.submit_ns = 0;
    while (ring != slot)
        assert(!queue(0) && !ba_drain(dev));
}

// The commands of one graph, queued without a wait in between, then the
// synchronization: what GGML_AGX_ASYNC=1 does with a prefill batch.
static void graph(unsigned commands, int64_t ms, unsigned window)
{
    mock.command_ns = ms * MOCK_MS;
    mock.submit_ns = 200000;
    mock_measure();
    const int64_t t0 = mock.now;
    for (unsigned i = 0; i < commands; ++i) {
        if (window)
            assert(!ba_throttle(dev, window));
        assert(!queue(1 + i % 500));
    }
    assert(!ba_drain(dev) && !ba_busy(dev) && !mock.timeouts);
    // Fence waits end when the work does: no wait ran into its limit.
    const int64_t work = (int64_t)commands * ms * MOCK_MS, took = mock.now - t0;
    assert(took >= work && took <= work + (int64_t)commands * mock.submit_ns);
}

// The reported failure. The first batch of a 184-token prompt was 146 tokens:
// about 46 commands of at most 8 GiB of estimated work, 6.21 s in all. With
// GGML_AGX_ASYNC=1 the old drain waited for fence slot 0 first, which after the
// ring had wrapped held one of the newest commands, and gave it two seconds.
static void test_prefill(void)
{
    open_device();
    for (unsigned slot = 0; slot < AGX_FENCE_SLOTS; ++slot) {
        rotate(slot);
        graph(46, 135, 0);
    }
    static const unsigned counts[] = {1, 2, 3, 16, 31, 32, 33, 64, 200};
    static const int durations[] = {1, 38, 400, 1900};
    for (unsigned c = 0; c < sizeof(counts) / sizeof(*counts); ++c)
        for (unsigned d = 0; d < sizeof(durations) / sizeof(*durations); ++d)
            for (unsigned slot = 0; slot < AGX_FENCE_SLOTS; slot += 5) {
                rotate(slot);
                graph(counts[c], durations[d], 0);
            }
    // Commands of very different lengths, as the passes of a real batch are.
    for (unsigned round = 0; round < 200; ++round) {
        rotate(random32() % AGX_FENCE_SLOTS);
        mock.submit_ns = 200000;
        const unsigned commands = 1 + random32() % 120;
        for (unsigned i = 0; i < commands; ++i) {
            mock.command_ns = (1 + random32() % 1900) * MOCK_MS;
            assert(!queue(1 + i));
        }
        assert(!ba_drain(dev) && !ba_busy(dev) && !mock.timeouts);
    }
    close_device();
    puts("PASS a queue of healthy commands never runs a fence wait into its limit (any ring position)");
}

// A long run of commands keeps a bounded number in flight and never starves the GPU.
static void test_throttle(void)
{
    open_device();
    for (unsigned window = 1; window <= 8; ++window) {
        rotate(random32() % AGX_FENCE_SLOTS);
        graph(200, 135, window);
        assert(mock.depth_max <= window);
        if (window == 1)
            // One at a time: the GPU idles while the host prepares the next command.
            assert(mock.idle_ns == 199 * mock.submit_ns);
        else
            assert(mock.depth_max == window && !mock.idle_ns);
    }
    // Without a window the ring itself is the bound.
    graph(200, 135, 0);
    assert(mock.depth_max == AGX_FENCE_SLOTS && !mock.idle_ns);
    // Nothing in flight: nothing to wait for, whatever the window.
    const unsigned waits = mock.waits;
    assert(!ba_throttle(dev, 0) && !ba_throttle(dev, 1) && !ba_throttle(dev, 99) && mock.waits == waits);
    assert(!queue(1) && !queue(2) && !queue(3));
    assert(!ba_throttle(dev, 3) && mock.waits == waits + 1 && ba_busy(dev));
    assert(!ba_throttle(dev, 0) && !ba_busy(dev));
    close_device();
    puts("PASS a window keeps at most that many submissions in flight, GPU never idle from 2 up");
}

// Wide packets (ba_wide): each is one command in the same fence ring. ba_queue_ready tells whether the next one
// would have to wait, and the region of a slot is not written before its fence was waited for (mock_verify).
static void test_wide(void)
{
    open_device();
#ifdef BA_G13
    assert(ba_wide(dev, 1));
    mock.command_ns = 30 * MOCK_MS;
    mock.submit_ns = 0;
    struct ba_span spans[100];
    unsigned refused = 0;
    for (unsigned round = 0; round < 400; ++round) {
        const unsigned n = 2 + random32() % 99;
        for (unsigned i = 0; i < n; ++i)
            spans[i] = (struct ba_span){(round * 7 + i) % 512, 1, 0};
        const unsigned commands = mock.commands;
        const int ready = ba_queue_ready(dev);
        const int64_t t0 = mock.now;
        refused += !ready;
        assert(!ba_queue_many(dev, spans, n) && mock.commands == commands + 1);
        assert(ready == (mock.now == t0) && !mock.timeouts);
        mock_host(random32() % (50 * MOCK_MS));
    }
    assert(!ba_drain(dev) && !ba_busy(dev) && mock.depth_max == AGX_FENCE_SLOTS);
    assert(refused && refused < 400 && !ba_wide(dev, 0));
#else
    assert(!ba_wide(dev, 1));
#endif
    close_device();
    puts("PASS wide packets take their turn in the fence ring, and a look at the next slot never waits");
}

// Every way to use the slots: the waits still go oldest first.
static void test_order(void)
{
    mock_reset();
    const int saved = quiet(-1);
    struct agx *ctx = agx_open(MOCK_NODE);
    quiet(saved);
    assert(ctx && ctx->fence_wait_ms == 2000);
    const size_t offset = offsetof(struct image, single), length = ctx->lengths[ADD];
    unsigned looks_ready = 0, looks_busy = 0;
    for (unsigned round = 0; round < 20000; ++round) {
        unsigned live = 0, free_slot = AGX_FENCE_SLOTS;
        const unsigned start = random32() % AGX_FENCE_SLOTS;
        for (unsigned i = 0; i < AGX_FENCE_SLOTS; ++i) {
            const unsigned slot = (start + i) % AGX_FENCE_SLOTS;
            live += ctx->live[slot] != 0;
            if (!ctx->live[slot] && free_slot == AGX_FENCE_SLOTS)
                free_slot = slot;
        }
        const unsigned action = random32() % 16;
        if (action < 10 && free_slot < AGX_FENCE_SLOTS) {
            mock.command_ns = (1 + random32() % 1900) * MOCK_MS;
            assert(!agx_enqueue(ctx, free_slot, offset, length));
            // A live slot is refused: its stream and fence are in use.
            assert(agx_enqueue(ctx, free_slot, offset, length) < 0);
        } else if (action < 13) {
            const unsigned slot = random32() % AGX_FENCE_SLOTS;
            const uint64_t mine = ctx->order[slot];
            const int was_live = ctx->live[slot] != 0;
            // agx_ready takes no time and tells whether agx_retire will, older submissions included.
            const int64_t t0 = mock.now;
            const int ready = agx_ready(ctx, slot);
            assert(mock.now == t0 && (ready || was_live));
            assert(!agx_retire(ctx, slot) && !ctx->live[slot]);
            assert(ready == (mock.now == t0) && agx_ready(ctx, slot));
            ready ? ++looks_ready : ++looks_busy;
            // It took every older submission with it and nothing newer.
            for (unsigned i = 0; was_live && i < AGX_FENCE_SLOTS; ++i)
                assert(!ctx->live[i] || ctx->order[i] > mine);
        } else if (action < 15) {
            const unsigned max_live = random32() % (AGX_FENCE_SLOTS + 2);
            assert(!agx_retire_oldest(ctx, max_live));
            unsigned left = 0;
            for (unsigned i = 0; i < AGX_FENCE_SLOTS; ++i)
                left += ctx->live[i] != 0;
            assert(left == (live < max_live ? live : max_live ? max_live - 1 : 0));
        } else {
            assert(!agx_drain(ctx));
            for (unsigned i = 0; i < AGX_FENCE_SLOTS; ++i)
                assert(!ctx->live[i]);
        }
        mock_host(random32() % (50 * MOCK_MS));
        assert(!mock.timeouts);
    }
    assert(!agx_drain(ctx) && mock.submits > 5000);
    assert(looks_ready > 500 && looks_busy > 500 && !agx_ready(ctx, AGX_FENCE_SLOTS));
    agx_close(ctx);
    close(mock.fd);
    puts("PASS waits go oldest submission first for any use of the fence slots");
}

// A command that really is too slow still fails, and no sooner than its limit.
static void test_limit(void)
{
    open_device();
    rotate(30);
    mock.command_ns = 2100 * MOCK_MS;
    mock.submit_ns = 0;
    int64_t t0 = mock.now;
    assert(!queue(1) && !queue(2) && !queue(3));
    FILE *saved = stderr;
    stderr = fopen("/dev/null", "w");
    assert(ba_drain(dev) < 0 && mock.timeouts == 3 && ba_busy(dev));
    // One wait of two seconds for each: the first two commands finished while a later
    // one was waited for, and stay live for the next drain.
    assert(mock.now - t0 == 3 * 2000 * MOCK_MS);
    fclose(stderr);
    stderr = saved;
    mock_host(300 * MOCK_MS);
    mock.timeouts = 0;
    assert(!ba_drain(dev) && !ba_busy(dev) && !mock.timeouts);
    close_device();

    // GGML_AGX_FENCE_WAIT_MS moves the limit.
    assert(!setenv("GGML_AGX_FENCE_WAIT_MS", "3000", 1));
    open_device();
    rotate(30);
    mock.command_ns = 2100 * MOCK_MS;
    t0 = mock.now;
    assert(!queue(1) && !queue(2) && !queue(3) && !ba_drain(dev) && !mock.timeouts);
    assert(mock.now - t0 == 3 * 2100 * MOCK_MS);
    close_device();
    for (const char *bad = "0\0-5\0junk\0"; *bad; bad += strlen(bad) + 1) {
        assert(!setenv("GGML_AGX_FENCE_WAIT_MS", bad, 1));
        open_device();
        mock.command_ns = 1900 * MOCK_MS;
        assert(!queue(1) && !queue(2) && !ba_drain(dev) && !mock.timeouts);
        close_device();
    }
    assert(!unsetenv("GGML_AGX_FENCE_WAIT_MS"));

    // A command that never ends: every wait gives up at its limit, nothing is reused.
    open_device();
    rotate(7);
    mock.command_ns = 100 * MOCK_MS;
    mock.hang_at = mock.commands + 3;
    for (unsigned i = 0; i < 5; ++i)
        assert(!queue(1 + i));
    saved = stderr;
    stderr = fopen("/dev/null", "w");
    t0 = mock.now;
    assert(ba_drain(dev) < 0 && ba_busy(dev) && mock.timeouts == 3);
    assert(mock.now - t0 == 200 * MOCK_MS + 3 * 2000 * MOCK_MS);
    // The window cannot be made room in either.
    assert(ba_throttle(dev, 1) < 0 && ba_busy(dev));
    for (unsigned i = 0; i < AGX_FENCE_SLOTS - 3; ++i)
        assert(!queue(100 + i));
    // The next slot holds the command that hangs.
    assert(queue(200) < 0);
    close_device();
    fclose(stderr);
    stderr = saved;
    puts("PASS slow and hung commands fail at the limit, GGML_AGX_FENCE_WAIT_MS moves it");
}

// A GPU error reaches the host with the submission it belongs to.
static void test_error(int vm_status)
{
    mock_reset();
    FILE *saved = stderr;
    stderr = fopen("/dev/null", "w");
    mock.vm_status = vm_status;
    const int out = quiet(-1);
    dev = ba_open(4096, 512);
    quiet(out);
    assert(dev);
    ring = 0;
    struct ba_kernel kernel;
    mock_kernel(&kernel, 1, 0);
    assert(!ba_upload(dev, &kernel, "kernel1"));
    uint32_t handle;
    assert(ba_alloc(dev, BA_BUFFERS_VA, PAGE_BYTES, &handle));
    const struct ba_args args = {.buffers = {BA_BUFFERS_VA}, .groups = {1, 1, 1}};
    for (unsigned slot = 0; slot < 8; ++slot)
        assert(!ba_begin(dev, slot) && !ba_record(dev, &kernel, &args));
    mock.command_ns = 10 * MOCK_MS;
    assert(!queue(0) && !queue(1) && !ba_drain(dev));
    mock.fail_at = mock.commands + 2;
    assert(!queue(2) && !queue(3) && !queue(4));
    assert(ba_drain(dev) < 0 && !mock.timeouts);
    // The VM is lost: nothing more is submitted.
    assert(queue(5) < 0);
    close_device();
    fclose(stderr);
    stderr = saved;
}

// The fake notices a stream that changes under a command the host has not waited for.
static void test_fake(void)
{
    fflush(stdout);
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        // This abort is expected: leave no crash report.
        assert(!prctl(PR_SET_DUMPABLE, 0) && freopen("/dev/null", "w", stderr));
        open_device();
        struct ba_kernel kernel;
        mock_kernel(&kernel, 1, 0);
        const struct ba_args args = {.buffers = {BA_BUFFERS_VA}, .push = {77}, .groups = {2, 1, 1}};
        mock.command_ns = 100 * MOCK_MS;
        assert(!queue(1));
        assert(!ba_begin(dev, 1) && !ba_record(dev, &kernel, &args));
        queue(2);
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
    puts("PASS the fake GPU catches a stream overwritten before its fence was waited for");
}

int main(void)
{
    assert(!unsetenv("AGX_RENDER_NODE"));
    assert(!setenv("GGML_AGX_NO_STOP_GUARD", "1", 1) && !setenv("AGX_ALLOW_UNVALIDATED", "1", 1));
    assert(!unsetenv("GGML_AGX_FENCE_WAIT_MS") && !unsetenv("GGML_AGX_BARRIER") && !unsetenv("GGML_AGX_JOIN_CDM"));
    // The untested-chip warning of the G14X and G15S builds is not what this test is about.
    FILE *saved = stderr;
#if defined(BA_G14X) || defined(BA_G15S)
    stderr = fopen("/dev/null", "w");
#endif
#ifdef BA_G15S
    // An M3 Pro has one of two compute launches. Legacy first, then HAL200.
    for (mock_g15_hal200 = 0; mock_g15_hal200 < 2; ++mock_g15_hal200) {
        printf("G15S %s launch\n", mock_g15_hal200 ? "HAL200" : "legacy");
#else
    {
#endif
        test_fake();
        test_prefill();
        test_throttle();
        test_order();
        test_wide();
        test_limit();
        test_error(0);
        test_error(1);
        puts("PASS a GPU error fails the drain and stops further submissions (sync file and VM status)");
    }
    if (stderr != saved) {
        fclose(stderr);
        stderr = saved;
    }
    return 0;
}
