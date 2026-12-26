// SPDX-License-Identifier: MIT
// Push constants of the mmr kernels: the members of mmr.comp's push block and of the emulator's
// struct (mmr_emu.h), in the order the backend writes them.
    uint k, n, cols;   // weight row length, weight rows, input columns of this dispatch
    uint xs, ys;       // column strides: activations in vec4, results in floats
    uint swap;         // 0: row tiles along X, column groups along Y.  1: the other way round
    uint lo;           // 0x000f000f: a nibble in each half of a word
    uint low4, top2;   // 0x0f0f0f0f and 0x30303030: the pieces of the 6-bit scales and mins
    float xscale;      // Q4_K and Q4_0 with FP32 operands: 2^24, applied to d and to low-nibble activations
    float scale;       // Q4_K with FP16 operands: 2^24, applied to the results
    float split;       // split FP16 operands: 2^-11, the weight of the low halves
    float zero;        // split FP16 operands: 0.0, kept from the compiler (see MMR_HI)
    float eight;       // Q4_0 low nibbles: 2^-21, the 8 of q - 8 at the scale of a nibble read as binary16
    uint glu;          // GU: 0 SwiGLU of gate and up   1 the gate products   2 the up products
    uint lo4;          // 0x00f000f0: high nibbles of even bytes as q * 2^-20 binary16 subnormals
    uint hi4;          // 0xf000f000: high nibbles of odd bytes before >> 8, giving q * 2^-20 subnormals
    float xscale4;     // Q4_K and Q4_0 high-nibble steps: 2^20, matching the 2^-20 subnormals
    uint mask3f0;      // 0x000003f0: Q4_K 6-bit min shifted left 4 as min * 2^-20 binary16 subnormal
    float eight4;      // Q4_0 high nibbles: 2^-17 = 8 * 2^-20
