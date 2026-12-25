// SPDX-License-Identifier: MIT
// AGX3 IOTO loaders. G15S firmware can use either of two CDM launch layouts.
#include "asahi/compiler/agx3_compute_program.h"
#include "asahi/genxml/agx3_cmdstream.h"
#include "asahi/lib/agx3_code_container_core.h"

static void dispatch(const struct agx3_compute_program *program,
                     const struct agx3_compute_direct_grid *grid, uint32_t *words)
{
    struct agx3_compute_dispatch_sink sink = {
        .data = (uint8_t *)words, .capacity = BA_DISPATCH_WORDS * sizeof(*words),
    };
    REQUIRE(agx3_g17p_native_compute_dispatch_append_with_barrier(program, grid, 5, &sink));
    REQUIRE(sink.length == sink.capacity);
}

static void emit_agx3(const struct agx_shader_part *part, unsigned mask, const uint16_t *wg)
{
    const struct agx_shader_info *info = &part->info;
    const enum agx_chip chip = BA_CHIP;
    const uint8_t *binary = part->binary;
    size_t block = agx3_code_block_size(info->main_size);
    size_t size = AGX3_CONTAINER_LEAD_SIZE + block;
    REQUIRE(info->agx3_staging_known && !info->agx3_spectpr_scratch_size && block &&
            size <= BA_CODE_LIMIT);
    REQUIRE(!info->main_offset || info->main_offset == AGX3_CONTAINER_CONSTANT_PROGRAM_SIZE);
    uint8_t *image = calloc(1, size);
    REQUIRE(image);
    agx3_build_container_lead(image, chip, AGX3_CORES_PER_CLUSTER);
    REQUIRE(agx3_build_code_block(image + AGX3_CONTAINER_LEAD_SIZE, block, binary + info->main_offset,
                                  info->main_size, info->main_size, info->main_offset ? binary : NULL,
                                  false));
    const char *offset = getenv("BA_CODE_OFFSET");
    unsigned long cursor = offset ? strtoul(offset, NULL, 10) : 0;
    REQUIRE(cursor < 0x10000000 && !(cursor & 127));
    struct ba_kernel k = {.magic = BA_MAGIC,
                          .code_size = size,
                          .mask = mask,
                          .code_patch = cursor,
                          .launch_words = BA_DISPATCH_WORDS};
    struct agx3_ioto_uniform_range range = {
        .start_halfs = AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
        .size_halfs = info->push_count - AGX_ABI_AGX3_PRECOMP_ARG_HALFS,
        .address = BA_ARGS_VA,
    };
    struct agx_ioto_load_relocation reloc = {0};
    size_t count = 0;
    struct agx3_g17p_compute_program_desc desc = {
        .program_va = BA_GRID_VA,
        .shader_va = BA_PROGRAM_VA + cursor + AGX3_CONTAINER_LEAD_SIZE + AGX3_CODE_BLOCK_ENTRY_OFFSET,
        .uniform_ranges = &range,
        .uniform_range_count = 1,
        .shader_binary_size = info->main_size,
        .nr_gprs = info->nr_gprs,
        .compiler_d_valid = true,
        .compiler_d = 2 * info->agx3_staging_halfs,
        .threadgroup_memory_size_B = info->local_size ? MAX2(256u, ALIGN_POT(info->local_size, 64u)) : 0,
        .ldshdr_f1 = AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
        .patchable = true,
        .relocations = &reloc,
        .relocation_capacity = 1,
        .relocation_count = &count,
    };
    struct agx3_g17p_compute_program program;
    REQUIRE(agx3_cdm_direct_template_sources_compute(false, false, false, &desc.launch_sources));
    REQUIRE(agx3_g17p_compute_program_generate(chip, &desc, &program));
    REQUIRE(program.length && program.length <= sizeof(k.usc) && count == 1);
    REQUIRE(reloc.address == BA_ARGS_VA && reloc.low_length == 8 && reloc.offset + 8 <= program.length);
    k.arg_offset = reloc.offset;
    memcpy(k.usc, program.bytes, program.length);
    // One 256-byte argument block per launch. Ask Mesa how each address
    // bit maps into its LDIMM. The high word never changes within this BO.
    const unsigned last = (1u << BA_SLOT_BITS) - 1;
    REQUIRE((BA_ARGS_VA & (last * 256u)) == 0);
    for (unsigned i = 0; i < BA_SLOT_BITS; ++i)
        k.arg_bits[i] = agx_ioto_load_ldimm_long_immediate(256u << i);
    struct agx3_compute_direct_grid grid = {
        .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
        .size = {wg[0], 2u * wg[1], 2u * wg[2]},
        .local_size = {wg[0], wg[1], wg[2]},
        .dimensions = 3,
    };
    dispatch(&program.launch, &grid, k.launch);
#ifdef BA_G15S
    // Ask Mesa for both encodings. Share the grid and the strong G15
    // barrier only while Mesa produces the same tail for both.
    REQUIRE(!program.launch.g15_hal200_launch);
    struct agx3_compute_program legacy = program.launch;
    program.launch.g15_hal200_launch = true;
    uint32_t hal200[BA_DISPATCH_WORDS];
    dispatch(&program.launch, &grid, hal200);
    REQUIRE(!memcmp(hal200 + BA_GLOBAL_WORD, k.launch + BA_GLOBAL_WORD,
                    sizeof(hal200) - sizeof(k.hal200_prefix)));
    memcpy(k.hal200_prefix, hal200, sizeof(k.hal200_prefix));
#endif
    if (wg[1] == 1 && wg[2] == 1) {
        uint32_t other[BA_DISPATCH_WORDS];
        grid.size[1] = grid.size[2] = 1;
        dispatch(&program.launch, &grid, other);
        k.launch_1d = other[0];
#ifdef BA_G15S
        REQUIRE(!memcmp(other + 1, hal200 + 1, sizeof(k.hal200_prefix) - 4));
        // The legacy subkernel bits must survive a one-dimensional launch.
        dispatch(&legacy, &grid, other);
        REQUIRE(!memcmp(other, k.launch, sizeof(k.hal200_prefix)));
#endif
    }
    // The last slot must reproduce a fresh Mesa loader byte for byte.
    struct agx3_g17p_compute_program check;
    desc.program_va += last * BA_USC_BYTES;
    range.address += last * 256;
    REQUIRE(agx3_g17p_compute_program_generate(chip, &desc, &check));
    uint64_t word;
    memcpy(&word, program.bytes + k.arg_offset, 8);
    for (unsigned i = 0; i < BA_SLOT_BITS; ++i)
        word |= k.arg_bits[i];
    memcpy(program.bytes + k.arg_offset, &word, 8);
    REQUIRE(program.length == check.length && !memcmp(program.bytes, check.bytes, check.length));
    REQUIRE(agx3_cdm_stream_terminate_pack(chip, (uint8_t *)k.end_words));
    REQUIRE(fwrite(&k, 1, sizeof(k), stdout) == sizeof(k));
    REQUIRE(fwrite(image, 1, size, stdout) == size);
    free(image);
}
