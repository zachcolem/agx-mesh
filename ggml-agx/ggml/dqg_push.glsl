// SPDX-License-Identifier: MIT
// Push constants of the dqg kernels: the members of dqg.comp's push block and of the emulator's
// struct (dqg_emu.h), in the order the backend writes them. A kernel reads the ones it needs.
    uint k;            // weight row length of the matrix (the stock GGUF blocks of one row)
    uint blocks;       // 256-wide K blocks this dispatch decodes or multiplies (KIND 3: K / 128)
    uint cols;         // input columns of this dispatch, a multiple of 8 MC
    uint xs, ys;       // column strides: activations in 16-byte units, results in floats
    uint yt;           // ys again, for the stores (see dqg_body.glsl)
    uint swap;         // slab multiply: 0 row tiles along X, column groups along Y.  1: the other way
    uint first;        // nonzero when the sums start in this dispatch, zero when they continue in y
    uint srow;         // 16-byte groups in a slab row: the slab's K / 8, and 32 for KIND 2
    uint wrow, wblk;   // first weight row and first 256-wide block of the dispatch
    uint lo;           // 0x000f000f: a nibble in each half of a word
    uint low4, top2;   // 0x0f0f0f0f and 0x30303030: the pieces of the 6-bit scales and mins
    float s24, s48;    // 2^24 and 2^48: Q4_K scales and nibbles are read as binary16 subnormals
