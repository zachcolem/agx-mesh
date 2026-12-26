// SPDX-License-Identifier: MIT
// A render node whose GPU runs, for test_comm_stack.cpp: test_comm_stack_node.c.
#pragma once
#include <agx-runtime/abi.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Every kernel of the test's pack; a kernel's id is its index plus one.
extern const char *const stack_kernels[];
extern const unsigned stack_kernel_count;
struct stack_gpu {
    void (*launch)(unsigned id, const struct ba_args *args); // one dispatch, on the GPU's thread
    void (*command_end)(void);                               // after the last dispatch of a command
};
// Before the node is opened. The GPU's thread starts with the first submission.
void stack_node_start(const struct stack_gpu *gpu);
// The host's own mapping of memory the GPU uses, so that a race between the two is one address for the sanitizer.
void *stack_node_memory(uint64_t va, size_t bytes);
// Block until the fake GPU thread has finished every queued job (used before teardown on negative timeout cases).
void stack_node_wait_idle(void);
struct stack_stats {
    unsigned submits, commands, depth_max, fence_timeouts;
};
struct stack_stats stack_node_stats(void);
#ifdef __cplusplus
}
#endif
