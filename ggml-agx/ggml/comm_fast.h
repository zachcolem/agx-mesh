// SPDX-License-Identifier: MIT
// How the host looks at a transmit slot of the GPU-direct reduction (comm_direct.cpp, wait_slot): the one look
// after the mark, and the resuming scan of the fast chained mode (GGML_AGX_COMM_FAST_CHAIN=1), which also needs
// the choice of CPUs at the end. On their own so that test_comm_fast.cpp can hold them against their
// definitions, natively and on the NEON path.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <sched.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// The offline tests also run under the thread sanitizer, and there the GPU is a thread of the program. Every
// look then takes an acquiring load of each word, in address order: that is what orders the host's later
// reads of the slot after the store of a word that reached memory after the mark.
#if !defined(BA_FAST_ORDERED)
#if defined(__SANITIZE_THREAD__)
#define BA_FAST_ORDERED 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define BA_FAST_ORDERED 1
#endif
#endif
#endif

// Whether one of the sixteen words at p holds `empty`, with plain loads and one compare for all of them. The
// words of a transmit slot are written by the GPU, not by a thread of this program, so a plain load sees
// what an atomic load sees.
inline bool ba_empty_in_16(const uint32_t *p, uint32_t empty)
{
#if defined(__aarch64__)
    const uint32x4_t e = vdupq_n_u32(empty);
    const uint32x4_t lo = vorrq_u32(vceqq_u32(vld1q_u32(p), e), vceqq_u32(vld1q_u32(p + 4), e));
    const uint32x4_t hi = vorrq_u32(vceqq_u32(vld1q_u32(p + 8), e), vceqq_u32(vld1q_u32(p + 12), e));
    return vmaxvq_u32(vorrq_u32(lo, hi)) != 0;
#else
    uint32_t hit = 0;
    for (size_t k = 0; k < 16; ++k)
        hit |= p[k] == empty;
    return hit != 0;
#endif
}

// Whether none of the n words at p holds `empty`, each word loaded once, in address order of the blocks.
//
// The first look at a transmit slot after its mark, and all of it in the usual case that every word is there
// by then. A caller that gets false must look again word by word (ba_first_empty without `fast`): this only
// says that some word was still empty when it was loaded.
inline bool ba_none_equal(const uint32_t *p, size_t n, uint32_t empty)
{
#ifdef BA_FAST_ORDERED
    for (size_t i = 0; i < n; ++i)
        if (__atomic_load_n(p + i, __ATOMIC_ACQUIRE) == empty)
            return false;
    return true;
#else
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 16 <= n; i += 16)
        if (ba_empty_in_16(p + i, empty))
            return false;
#endif
    uint32_t hit = 0;
    for (; i < n; ++i)
        hit |= p[i] == empty;
    return !hit;
#endif
}

// The first of the n words at p, from index i on, that holds `empty`; n when none of them does.
//
// The GPU stores every word of a transmit slot once and the host refills the slot only after its exchange, so
// a word that was loaded with another value stays written. The caller waits for the word this returns and
// calls again from there: every word is looked at once, however far the copy has got, and the slot is
// complete when n comes back.
//
// fast (GGML_AGX_COMM_FAST_SCAN=1): sixteen words a step with plain loads; the barrier makes every call load
// them again. Without `fast`, and always in a thread sanitizer build, each word is loaded once with an
// acquiring load, in address order.
inline size_t ba_first_empty(const uint32_t *p, size_t i, size_t n, uint32_t empty, bool fast)
{
#ifndef BA_FAST_ORDERED
    while (fast) {
        __asm__ __volatile__("" ::: "memory");
        for (; i + 16 <= n; i += 16)
            if (ba_empty_in_16(p + i, empty))
                break;
        // The block that stopped the scan, or the tail, word by word. A word of that block can have been
        // written since the block was loaded: then the scan goes on behind it.
        const size_t end = n - i < 16 ? n : i + 16;
        for (; i < end; ++i)
            if (__atomic_load_n(p + i, __ATOMIC_ACQUIRE) == empty)
                return i;
        if (i == n)
            return n;
    }
#else
    (void)fast;
#endif
    while (i < n && __atomic_load_n(p + i, __ATOMIC_ACQUIRE) != empty)
        ++i;
    return i;
}

// GGML_AGX_COMM_FAST_PIN=1: of the CPUs in `allowed`, those with the largest capacity the scheduler knows
// (cpu<n>/cpu_capacity under `root`, /sys/devices/system/cpu on a real machine), in `big`. False when there
// is nothing to choose: no capacities (every core is the same), an unreadable one, or all allowed CPUs equal.
inline bool ba_big_cpus(const cpu_set_t *allowed, cpu_set_t *big, const char *root)
{
    long most = 0, least = 0;
    CPU_ZERO(big);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, allowed))
            continue;
        char path[512];
        if (snprintf(path, sizeof(path), "%s/cpu%d/cpu_capacity", root, cpu) >= (int)sizeof(path))
            return false;
        long capacity = 0;
        FILE *f = fopen(path, "r");
        const bool ok = f && fscanf(f, "%ld", &capacity) == 1 && capacity > 0;
        if (f)
            fclose(f);
        if (!ok)
            return false;
        if (capacity > most) {
            most = capacity;
            CPU_ZERO(big);
        }
        if (capacity == most)
            CPU_SET(cpu, big);
        least = !least || capacity < least ? capacity : least;
    }
    return least < most;
}
