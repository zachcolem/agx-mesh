// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
#include <stddef.h>

#define BA_MAX_BINDINGS 8
// Bit 31 opts into two extra uniform pointers in the existing 256-byte
// slot. Old loaders reject it. Bits 0..30 still name the actual bindings.
#define BA_EXTENDED (UINT32_C(1) << 31)
#define BA_EXTRA_BINDINGS (31 - BA_MAX_BINDINGS)
#define BA_EXTRA_MASK ((BA_EXTENDED - 1) & ~((1u << BA_MAX_BINDINGS) - 1))
#define BA_EXTRA_VA (BA_DATA_VA + 0x6000000)
#define BA_CODE_LIMIT (1u << 20)
#define BA_PUSH_BYTES 128
#define BA_PROGRAM_VA (BA_TEXT_VA + 0x1000000)
#define BA_SCRATCH_VA (BA_DATA_VA + 0x8000000)
#define BA_SCRATCH_BYTES (4u << 20)
#define BA_STAGING_VA (BA_DATA_VA + 0x9000000)
#define BA_BUFFERS_VA (BA_DATA_VA + 0x10000000)
/* The compiler addresses the argument block in units of 16 bits. */
struct ba_args {
    uint64_t buffers[BA_MAX_BINDINGS];
    uint32_t push[BA_PUSH_BYTES / 4];
    uint32_t groups[3];
    uint32_t pad;
};

struct ba_extra {
    uint64_t buffers[BA_EXTRA_BINDINGS]; // binding 8 through 30, indexed from 0
};

struct ba_extended_slot {
    struct ba_args args;
    uint64_t push_va, extra_va;
};

#if defined(BA_G15S) || defined(BA_G16)
#define BA_AGX3
#ifdef BA_G15S
#define BA_MAGIC 0x1500ab01u
#else
#define BA_MAGIC 0x1600ab01u
#endif
#define BA_DATA_VA AGX3_DATA_VA
#define BA_TEXT_VA AGX3_TEXT_VA
#define BA_BASE AGX3_USC_BASE
#define BA_USC_BYTES 1024
#define BA_GRID_VA (BA_BASE + 0x11000000)
#define BA_DISPATCH_WORDS 11
#define BA_END_WORDS 1
#define BA_GLOBAL_WORD 4
#define BA_LOCAL_WORD 7
#define BA_SLOT_BITS 13
#elif defined(BA_G14X)
#define BA_MAGIC 0x1400ab01u
#define BA_DATA_VA DATA_VA
#define BA_TEXT_VA TEXT_VA
#define BA_BASE USC_BASE
#define BA_DISPATCH_WORDS 11
#define BA_END_WORDS 2
#define BA_GLOBAL_WORD 4
#define BA_LOCAL_WORD 7
#define BA_GRID_VA (BA_PROGRAM_VA + 0x10000000)
#define BA_USC_BYTES 64
#else
#define BA_MAGIC 0x1300ab01u
#define BA_DATA_VA DATA_VA
#define BA_TEXT_VA TEXT_VA
#define BA_BASE USC_BASE
#define BA_DISPATCH_WORDS 9
#define BA_END_WORDS 2
#define BA_GLOBAL_WORD 2
#define BA_LOCAL_WORD 5
#define BA_GRID_VA (BA_PROGRAM_VA + 0x10000000)
#define BA_USC_BYTES 64
#endif
#define BA_ARGS_VA (BA_GRID_VA + 0x1000000)
#define BA_STREAM_VA (BA_ARGS_VA + 0x1000000)
#define BA_LAUNCH_WORDS 16

// Target-specific packs. Only trusted offline-generated kernels are loaded.
struct ba_kernel {
    uint32_t magic, code_size, mask, code_patch;
    uint32_t launch_words, end_words[2];
    uint8_t usc[BA_USC_BYTES];
    uint32_t launch[BA_LAUNCH_WORDS];
#ifdef BA_AGX3
    uint32_t arg_offset, launch_1d;
    uint64_t arg_bits[BA_SLOT_BITS];
#ifdef BA_G15S
    /* launch holds the legacy template. Only the prefix can change with
     * the firmware. launch_1d is specific to the HAL200 form. */
    uint32_t hal200_prefix[BA_GLOBAL_WORD];
#endif
#endif
};
