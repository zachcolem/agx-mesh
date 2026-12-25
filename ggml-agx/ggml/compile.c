// SPDX-License-Identifier: MIT
// Offline compute compiler for ggml storage-buffer shaders on AGX2 and AGX3.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "compiler/glsl_types.h"
#include "compiler/spirv/nir_spirv.h"
#include "compiler/nir/nir_builder.h"
#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_nir.h"
#include "asahi/lib/agx_usc.h"
#include "asahi/lib/agx_abi.h"
#include "asahi/lib/agx_linker.h"
#include <agx-runtime/layout.h>
#include <agx-runtime/abi.h>

#define REQUIRE(cond)                                                                                    \
    do {                                                                                                 \
        if (!(cond)) {                                                                                   \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);                                   \
            exit(1);                                                                                     \
        }                                                                                                \
    } while (0)

#ifdef BA_AGX3
#define BA_FIRST AGX_ABI_AGX3_PRECOMP_ARG_HALFS
#ifdef BA_COMPILE_ONLY
#define BA_CHIP BA_COMPILE_ONLY
#elif defined(BA_G15S)
#define BA_CHIP AGX_CHIP_G15S
#else
#define BA_CHIP AGX_CHIP_G17P
#endif
#include "compile-agx3.h"
#elif defined(BA_G14X)
#define BA_FIRST 0
#define BA_CHIP AGX_CHIP_G14X
#else
#define BA_FIRST 0
#define BA_CHIP AGX_CHIP_G13X
#endif
#define BA_PUSH (BA_FIRST + ((mask & BA_EXTENDED) ? sizeof(struct ba_extended_slot) : sizeof(struct ba_args)) / 2)

static void shared_size(const struct glsl_type *t, unsigned *size, unsigned *alignment)
{
    REQUIRE(glsl_type_is_vector_or_scalar(t));
    *alignment = glsl_type_is_boolean(t) ? 4 : glsl_get_bit_size(t) / 8;
    *size = *alignment * glsl_get_vector_elements(t);
}

static bool lower(nir_builder *b, nir_intrinsic_instr *in, void *data)
{
    nir_def *out;
    b->cursor = nir_before_instr(&in->instr);
    switch (in->intrinsic) {
    case nir_intrinsic_load_vulkan_descriptor: {
        nir_intrinsic_instr *idx = nir_src_as_intrinsic(in->src[0]);
        REQUIRE(idx && idx->intrinsic == nir_intrinsic_vulkan_resource_index);
        REQUIRE(nir_intrinsic_desc_set(idx) == 0 && nir_src_is_const(idx->src[0]) &&
                !nir_src_as_uint(idx->src[0]));
        unsigned binding = nir_intrinsic_binding(idx);
        REQUIRE(binding < 31 && in->def.bit_size == 64 && in->def.num_components == 1);
        *(unsigned *)data |= 1u << binding;
        if (binding < BA_MAX_BINDINGS) {
            out = nir_load_preamble(b, 1, 64, .base = BA_FIRST + binding * 4);
        } else {
            *(unsigned *)data |= BA_EXTENDED;
            nir_def *table = nir_load_preamble(
                b, 1, 64, .base = BA_FIRST + offsetof(struct ba_extended_slot, extra_va) / 2);
            out = nir_load_global_constant(b, 1, 64,
                nir_iadd_imm(b, table, (binding - BA_MAX_BINDINGS) * 8), .align_mul = 8);
        }
        break;
    }
    case nir_intrinsic_load_push_constant: {
        if (!nir_src_is_const(in->src[0])) {
            // Preamble indices must be immediate. Read the same push bytes
            // through this dispatch's GPU address, including on replay.
            unsigned base = nir_intrinsic_base(in), bytes = in->def.num_components * 4;
            REQUIRE(in->def.bit_size == 32 && in->src[0].ssa->bit_size == 32 &&
                    !(base % 4) && nir_intrinsic_align(in) >= 4 &&
                    base <= BA_PUSH_BYTES && bytes <= BA_PUSH_BYTES - base &&
                    nir_intrinsic_range(in) <= BA_PUSH_BYTES - base);
            *(unsigned *)data |= BA_EXTENDED;
            nir_def *ptr = nir_load_preamble(
                b, 1, 64, .base = BA_FIRST + offsetof(struct ba_extended_slot, push_va) / 2);
            nir_def *off = nir_umin_imm(b, in->src[0].ssa, BA_PUSH_BYTES - base - bytes);
            nir_def *addr = nir_iadd(b, nir_iadd_imm(b, ptr, base), nir_u2u64(b, off));
            out = nir_load_global_constant(b, in->def.num_components, 32, addr, .align_mul = 4);
            break;
        }
        uint64_t off = nir_intrinsic_base(in) + (uint64_t)nir_src_as_uint(in->src[0]);
        REQUIRE(off % 4 == 0 && off + in->def.num_components * 4 <= BA_PUSH_BYTES &&
                in->def.bit_size == 32);
        nir_def *v[NIR_MAX_VEC_COMPONENTS];
        for (unsigned i = 0; i < in->def.num_components; ++i)
            v[i] = nir_load_preamble(
                b, 1, 32, .base = BA_FIRST + (offsetof(struct ba_args, push) + off) / 2 + i * 2);
        out = nir_vec(b, v, in->def.num_components);
        break;
    }
    case nir_intrinsic_load_num_workgroups: {
        nir_def *v[3];
        for (unsigned i = 0; i < 3; ++i)
            v[i] = nir_load_preamble(b, 1, 32,
                                     .base = BA_FIRST + offsetof(struct ba_args, groups) / 2 + i * 2);
        out = nir_vec(b, v, 3);
        break;
    }
    default:
        return false;
    }
    nir_def_rewrite_uses(&in->def, out);
    nir_instr_remove(&in->instr);
    return true;
}

// Mesa's matrix_layout() and int8 muladd paths assert these preconditions.
// Check before remapping any matrix types, including in release builds.
static void check_matrices(nir_shader *s, bool gemm16)
{
    REQUIRE(s->info.workgroup_size[0] && s->info.workgroup_size[0] % 32 == 0);
    nir_foreach_function_impl(impl, s) {
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_deref)
                    continue;
                const struct glsl_type *type = nir_instr_as_deref(instr)->type;
                if (!glsl_type_is_cmat(type))
                    continue;
                const struct glsl_cmat_description *d = glsl_get_cmat_description(type);
                REQUIRE(d->scope == SCOPE_SUBGROUP && d->rows == d->cols &&
                        (d->rows == 8 || d->rows == 16));
                if (d->element_type == GLSL_TYPE_INT8 || d->element_type == GLSL_TYPE_UINT8)
                    REQUIRE(gemm16 && d->rows == 16);
            }
        }
    }
}

static nir_shader *translate(const uint32_t *words, size_t count, unsigned *spec, unsigned nspec,
                             unsigned *mask, unsigned alignment)
{
    const struct spirv_to_nir_options opts = {
        .environment = NIR_SPIRV_VULKAN,
        .ssbo_addr_format = nir_address_format_64bit_global,
        .ubo_addr_format = nir_address_format_64bit_global,
        .phys_ssbo_addr_format = nir_address_format_64bit_global,
        .push_const_addr_format = nir_address_format_32bit_offset,
        .shared_addr_format = nir_address_format_32bit_offset,
        // Packed matvec has aligned inputs. Generic ggml views can
        // start at any half element within an aligned buffer.
        .min_ssbo_alignment = alignment,
    };
    struct nir_spirv_specialization *values = vtn_alloc_specialization(nspec);
    for (unsigned i = 0; i < nspec; ++i)
        REQUIRE(vtn_add_specialization_entry(values, i, i, 4, &spec[i], false));
    nir_shader *s =
        spirv_to_nir(words, count, values, MESA_SHADER_COMPUTE, "main", &opts, &agx_nir_options);
    vtn_free_specialization(values);
    REQUIRE(s);
    nir_lower_variable_initializers(s, nir_var_function_temp);
    nir_lower_returns(s);
    nir_inline_functions(s);
    nir_opt_copy_prop(s);
    nir_opt_constant_folding(s);
    nir_opt_deref(s);
    nir_remove_non_cmat_call_entrypoints(s);
    nir_lower_variable_initializers(s, ~0);
    nir_split_per_member_structs(s);
    nir_lower_global_vars_to_local(s);
    nir_lower_system_values(s);
    nir_split_struct_vars(s, nir_var_function_temp);
    agx_preprocess_nir(s);
    nir_lower_load_const_to_scalar(s);
    nir_lower_var_copies(s);
    nir_lower_memcpy(s);
    nir_lower_compute_system_values(s, &(nir_lower_compute_system_values_options){0});
    nir_lower_explicit_io(s, nir_var_mem_push_const, nir_address_format_32bit_offset);
    const enum agx_isa_encoding enc = agx_chip_isa_encoding(BA_CHIP);
    const bool gemm16 = enc == AGX_ISA_ENCODING_AGX3C;
    if (s->info.cs.has_cooperative_matrix)
        check_matrices(s, gemm16);
    if (agx_nir_lower_cmat(s, enc != AGX_ISA_ENCODING_AGX3D,
                           enc == AGX_ISA_ENCODING_AGX2, gemm16, false)) {
        nir_lower_compute_system_values(s, NULL);
        nir_opt_cse(s);
        nir_opt_copy_prop_vars(s);
        nir_opt_dce(s);
        // Matrix lowering turns indexed accumulator arrays into function
        // temporaries *after* preprocess. The backend cannot emit derefs.
        if (nir_lower_indirect_derefs_to_if_else_trees(s, nir_var_function_temp, ~0u))
            nir_lower_vars_to_ssa(s);
        nir_remove_dead_variables(s, nir_var_mem_shared, NULL);
    }
    nir_lower_vars_to_explicit_types(s, nir_var_mem_shared, shared_size);
    nir_lower_explicit_io(s, nir_var_mem_shared, nir_address_format_32bit_offset);
    // The pending recurrent inputs are physical storage buffer references.
    nir_lower_explicit_io(s, nir_var_mem_global, nir_address_format_64bit_global);
    nir_lower_explicit_io(s, nir_var_mem_ssbo, nir_address_format_64bit_global);
    nir_opt_constant_folding(s);
    nir_opt_dce(s);
    if (getenv("BA_BEFORE"))
        nir_print_shader(s, stderr);
    nir_shader_intrinsics_pass(s, lower, nir_metadata_control_flow, mask);
    nir_opt_dce(s);
    nir_validate_shader(s, "after native descriptor lowering");
    if (getenv("BA_NIR"))
        nir_print_shader(s, stderr);
    return s;
}

int main(int argc, char **argv)
{
    unsigned alignment = 16;
    if (argc > 1 && (!strcmp(argv[1], "--views") || !strcmp(argv[1], "--words"))) {
        alignment = !strcmp(argv[1], "--words") ? 4 : 2;
        ++argv;
        --argc;
    }
    REQUIRE(argc >= 2 && argc <= 34);
    FILE *f = fopen(argv[1], "rb");
    REQUIRE(f && !fseek(f, 0, SEEK_END));
    long bytes = ftell(f);
    REQUIRE(bytes >= 20 && bytes < 16 * 1024 * 1024 && !(bytes & 3));
    rewind(f);
    uint32_t *words = malloc(bytes);
    REQUIRE(words && fread(words, 1, bytes, f) == (size_t)bytes);
    fclose(f);
    unsigned spec[32] = {0}, mask = 0;
    for (int i = 2; i < argc; i++)
        spec[i - 2] = strtoul(argv[i], NULL, 0);
    glsl_type_singleton_init_or_ref();
    nir_shader *s = translate(words, bytes / 4, spec, argc - 2, &mask, alignment);
    free(words);
    struct agx_shader_key key = {.reserved_preamble = BA_PUSH, .no_preamble = true};
    agx_device_key_set_target(&key.dev, BA_CHIP);
#ifdef BA_G14X
    key.dev.needs_g13x_coherency = U_TRISTATE_UNSET;
#else
    key.dev.needs_g13x_coherency = u_tristate_make(BA_CHIP == AGX_CHIP_G13X);
#endif
    struct agx_shader_part part = {0};
    fprintf(stderr, "workgroup %u %u %u, mask 0x%x\n", s->info.workgroup_size[0],
            s->info.workgroup_size[1], s->info.workgroup_size[2], mask);
    REQUIRE(agx_compile_shader_nir(s, &key, &part));
    const struct agx_shader_info *info = &part.info;
    fprintf(stderr, "code %u registers %u scratch %u shared %u preamble %u push %u\n", info->binary_size,
            info->nr_gprs, info->scratch_size, info->local_size, info->has_preamble, info->push_count);
    REQUIRE(info->local_size <= 32768 && info->main_size && info->binary_size <= BA_CODE_LIMIT &&
            info->main_offset + info->main_size <= info->binary_size && !info->scratch_size &&
            !info->preamble_scratch_size && !info->has_preamble && !info->rodata.size_16 &&
            !info->imageblock_stride && info->push_count == BA_PUSH);
#ifdef BA_COMPILE_ONLY
    // Probe Mesa code generation only. Never emit a loadable pack record.
    REQUIRE(fwrite(part.binary, 1, info->binary_size, stdout) == info->binary_size);
#elif defined(BA_AGX3)
    emit_agx3(&part, mask, s->info.workgroup_size);
#else
    struct ba_kernel blob = {.magic = BA_MAGIC, .mask = mask, .code_size = info->binary_size};
    struct agx_usc_builder u = agx_usc_builder(blob.usc, sizeof(blob.usc));
    agx_usc_uniform(&u, 0, 64, BA_ARGS_VA);
    agx_usc_uniform(&u, 64, info->push_count - 64, BA_ARGS_VA + 128);
    agx_usc_shared(&u, info->local_size, 0, 0);
    blob.code_patch = (u.head - blob.usc) + 2;
    agx_usc_pack(&u, SHADER, cfg)
    {
        cfg.code = BA_PROGRAM_VA - USC_BASE + info->main_offset;
        cfg.unk_2 = 3;
    }
    agx_usc_pack(&u, REGISTERS, cfg)
    {
        cfg.register_count = info->nr_gprs;
    }
    agx_usc_pack(&u, NO_PRESHADER, cfg)
    {
    }
    struct agx_cdm_launch_word_0_packed launch;
    agx_pack(&launch, CDM_LAUNCH_WORD_0, cfg)
    {
        cfg.uniform_register_count = info->push_count;
    }
    const uint16_t *wg = s->info.workgroup_size;
    uint32_t *end = agx_cdm_launch(blob.launch, BA_CHIP, agx_3d(wg[0], wg[1], wg[2]),
                                   agx_workgroup(wg[0], wg[1], wg[2]), launch, BA_GRID_VA - USC_BASE);
    end = agx_cdm_barrier(end, BA_CHIP);
    blob.launch_words = end - blob.launch;
    REQUIRE(blob.launch_words < BA_LAUNCH_WORDS);
    REQUIRE(agx_cdm_terminate(blob.end_words) == blob.end_words + 2);
    REQUIRE(fwrite(&blob, 1, sizeof(blob), stdout) == sizeof(blob));
    REQUIRE(fwrite(part.binary, 1, info->binary_size, stdout) == info->binary_size);
#endif
    free(part.binary);
    ralloc_free(s);
    glsl_type_singleton_decref();
}
