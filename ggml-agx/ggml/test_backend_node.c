// SPDX-License-Identifier: MIT
// The fake render node under test_backend.cpp. Compiled with NODE_PACK_MAIN
// it is instead the program that writes the test's kernel pack: kernels the
// runtime accepts, under the names the planner asks for. No GPU ever runs
// them.
#define _GNU_SOURCE
#include "agx_internal.h"
#include "mock-drm.h"
#include "test_backend_node.h"

#ifdef NODE_PACK_MAIN
int main(int argc, char **argv)
{
    static const char *const names[] = {"mv_f32", "tile_f32", "linear_element", "element",
                                        "linear_copy", "copy_ff", "reduce"};
    FILE *f = argc == 2 ? fopen(argv[1], "wb") : NULL;
    if (!f)
        return 1;
    unsigned cursor = 0;
    for (unsigned i = 0; i < sizeof(names) / sizeof(*names); ++i) {
        char name[32] = {0};
        struct ba_kernel k;
        const uint8_t code[8] = {0};
        strncpy(name, names[i], sizeof(name) - 1);
        cursor = mock_kernel(&k, i + 1, cursor);
        if (fwrite(name, sizeof(name), 1, f) != 1 || fwrite(&k, sizeof(k), 1, f) != 1 ||
            fwrite(code, k.code_size, 1, f) != 1)
            return 1;
    }
    return fclose(f) ? 1 : 0;
}
#else
#include <sys/stat.h>
#include <sys/sysmacros.h>

// Deliberately differ from the number in the filename. sysfs follows st_rdev.
int __real_stat(const char *, struct stat *);
int __wrap_stat(const char *path, struct stat *st)
{
    if (strcmp(path, MOCK_NODE))
        return __real_stat(path, st);
    *st = (struct stat){ .st_mode = S_IFCHR, .st_rdev = makedev(226, 137) };
    return 0;
}

FILE *__real_fopen(const char *, const char *);
FILE *__wrap_fopen(const char *path, const char *mode)
{
    static char percent[] = "73\n";
    if (!strcmp(path, "/sys/dev/char/226:137/device/gpu_mem_limit_pct"))
        return fmemopen(percent, sizeof(percent), "r");
    return __real_fopen(path, mode);
}

_Static_assert(sizeof(struct node_step) == sizeof(struct mock_step) &&
                   offsetof(struct node_step, args) == offsetof(struct mock_step, args),
               "node_step is mock_step");
static node_hook hook;

static void on_command(const struct mock_command *cmd, const struct mock_step *steps, unsigned count)
{
    if (hook)
        hook(cmd->first_slot, (const struct node_step *)steps, count);
}

void node_on_command(node_hook h)
{
    hook = h;
    mock.on_command = on_command;
    mock.own_kernels = 1;
}

void node_times(int64_t command_ns, int64_t submit_ns)
{
    mock.command_ns = command_ns;
    mock.submit_ns = submit_ns;
}

void node_hang(unsigned after)
{
    mock.hang_at = after ? mock.commands + after : 0;
}

void node_fail(unsigned after)
{
    mock.fail_at = after ? mock.commands + after : 0;
}

void node_slow(unsigned after, int64_t ns)
{
    mock.slow_at = after ? mock.commands + after : 0;
    mock.slow_ns = ns;
}

void node_host(int64_t ns)
{
    mock_host(ns);
}

void node_measure(void)
{
    mock_measure();
}

#ifdef BA_G15S
void node_hal200(int on)
{
    mock_g15_hal200 = on;
}
#endif

struct node_stats node_stats(void)
{
    struct node_stats s = {
        .submits = mock.submits, .commands = mock.commands, .waits = mock.waits, .timeouts = mock.timeouts,
        .depth_max = mock.depth_max, .now_ns = mock.now, .idle_ns = mock.idle_ns,
    };
    for (unsigned i = 0; i < mock.nflight; ++i)
        s.in_flight += !mock.flight[i].retired;
    return s;
}
#endif
