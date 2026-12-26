// SPDX-License-Identifier: MIT
// The fake render node of agx-runtime/tests/mock-drm.h, as test_backend.cpp
// sees it. test_backend_node.c holds the node itself.
#pragma once
#include <agx-runtime/abi.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// One dispatch as the fake GPU read it when its command was submitted. The
// slot it was recorded in is taken out: the same launch reads the same
// wherever it was saved.
struct node_step {
    uint32_t words[BA_DISPATCH_WORDS]; // the barrier word is 0 when left out
    uint32_t kernel;
    struct ba_args args;
};
struct node_stats {
    unsigned submits, commands, waits, timeouts, depth_max, in_flight;
    int64_t now_ns, idle_ns;
};
typedef void (*node_hook)(unsigned first_slot, const struct node_step *steps, unsigned count);

void node_on_command(node_hook hook);
// GPU time of every command submitted from now on, and host time of a submit.
void node_times(int64_t command_ns, int64_t submit_ns);
// Counted from the next command (1): it never ends, ends in an error, or takes ns.
void node_hang(unsigned after);
void node_fail(unsigned after);
void node_slow(unsigned after, int64_t ns);
// Host time passes.
void node_host(int64_t ns);
// Starts a measurement of idle_ns and depth_max.
void node_measure(void);
#ifdef BA_G15S
// The node's kernel offers the HAL200 compute launch: an M3 Pro has that one
// or the legacy one. Call before the device is opened.
void node_hal200(int on);
#endif
struct node_stats node_stats(void);
#ifdef __cplusplus
}
#endif
