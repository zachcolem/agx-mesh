/* SPDX-License-Identifier: MIT */
#pragma once

#include <assert.h>
#include <stdalign.h>
#include <stddef.h>
#include <stdint.h>

/* Fixed addresses in a private GPU VM. G13S leaves its USC base unmapped.
 * T6030 and T6040 use a helper page at the base of the 4 GiB executable
 * window. Both Aurora G15S backends admit this range in a 42-bit VM. */
#define USC_BASE UINT64_C(0x1100000000)
#define TEXT_VA (USC_BASE + 0x4000)
#define DATA_VA UINT64_C(0x1200010000)
#define AGX3_USC_BASE UINT64_C(0x10000000000)
#define AGX3_TEXT_VA (AGX3_USC_BASE + 0x8000)
#define AGX3_DATA_VA (AGX3_USC_BASE + UINT64_C(0x100010000))
#define AGX3_CORES_PER_CLUSTER 10u
#define AGX3_PRO_CLUSTERS 2u
/* Existing consumers and checked-in programs use these names. */
#define M4_USC_BASE AGX3_USC_BASE
#define M4_TEXT_VA AGX3_TEXT_VA
#define M4_DATA_VA AGX3_DATA_VA
#define M4_CORES_PER_CLUSTER AGX3_CORES_PER_CLUSTER
#define M4_CLUSTERS AGX3_PRO_CLUSTERS
#define PAGE_BYTES 16384u
#define ROWS 1024u
#define COLS 32u
#define BATCH 32u

/* A row-parallel linear layer split along its input dimension. Store weights
 * transposed so adjacent GPU threads read consecutive coefficients. */
struct tensors {
    float weights[COLS][ROWS];
    float x[COLS];
    float peer[ROWS];
    float y[ROWS];
    uint32_t guard[32];
};

struct arguments {
    uint64_t in0, in1, out;
};

/* One subgroup per output row. Each lane consumes a uint32 (8 weights)
 * per iteration. BF16 scale and offset share a word per group of 64. */
#define Q4_LANES 32u
#define Q4_GROUP 64u
struct q4_arguments {
    uint64_t weights, x, y, params;
    uint32_t words_per_row;
};

struct q4_grid {
    uint32_t rows, length;
    uint8_t bytes[64];
};

struct program {
    union {
        struct arguments args;
        struct q4_arguments q4;
    };
    alignas(64) uint8_t usc[64];
    alignas(128) uint8_t code[4096];
};

struct image {
    struct program add, matvec;
    alignas(256) uint8_t single[256];
    alignas(256) uint8_t chain[2048];
    alignas(256) uint8_t linear[256];
    /* AGX3 loader programs for add and matvec. Keep legacy offsets stable. */
    alignas(128) uint8_t ioto[2][512];
    alignas(256) uint8_t linear_bias[256];
};

static_assert(sizeof(struct image) <= PAGE_BYTES, "text page overflow");
static_assert(sizeof(struct arguments) == 24, "uniform layout");
static_assert(offsetof(struct q4_arguments, params) == 24 &&
              offsetof(struct q4_arguments, words_per_row) == 32, "Q4 uniform layout");
static_assert(sizeof(float) == 4 && ROWS * sizeof(float) == 4096, "frame size");
