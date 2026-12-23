/* SPDX-License-Identifier: MIT
 * Offline host tool, built inside the pinned Omacom Mesa tree. No Vulkan,
 * SPIR-V, GPU device or runtime shader compilation is needed. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "asahi/compiler/agx_compile.h"
#include "asahi/compiler/agx_debug.h"
#include "asahi/compiler/agx_nir.h"
#include "asahi/isa/disasm.h"
#include "asahi/lib/agx_usc.h"
#include "asahi/compiler/agx3_compute_program.h"
#include "asahi/genxml/agx3_cmdstream.h"
#include "asahi/lib/agx3_code_container_core.h"
#include "asahi/lib/agx_abi.h"
#include "asahi/lib/agx_linker.h"
#include "decode_layout.h"

/* Mesa maps T6040 (G16S, HAL 200) to the G17P compiler target. */
static enum agx_chip chip;
static unsigned first_uniform;
static bool tp_grids;
static bool dispatch_only;
#define WG 64

static nir_def *element(nir_builder *b, nir_def *base, nir_def *index)
{
    return nir_iadd(b, base, nir_u2u64(b, nir_imul_imm(b, index, sizeof(float))));
}

static nir_def *read_word(nir_builder *b, nir_def *base, nir_def *index)
{
    return nir_load_global(b, 1, 32, element(b, base, index), .align_mul = 4);
}

enum operation { F32_ADD, F32_MATVEC, Q4_MATVEC, DECODE };
#define D_SIZE(name, count) count,
static const unsigned decode_threads[] = { D_SLOTS(D_SIZE) };
#undef D_SIZE

/* Same input and output row counts as the dense Qwen3-32B projections,
 * including half-width tensor-parallel results. Bake grids with Mesa's own
 * packers, never patch command words at runtime. */
static const unsigned q4_rows[] = {512, 1024, 4096, 5120, 8192, 12800, 25600, 151936};

static unsigned attention_log_heads(void)
{
    static_assert(D_GQA_LOG <= 2, "up to four queries per subgroup");
    return chip == AGX_CHIP_G17P ? D_GQA_LOG : 0;
}

static unsigned threads_for(enum operation op, unsigned idx)
{
    if (op >= DECODE) {
        unsigned threads = decode_threads[op - DECODE] / (tp_grids ? 2 : 1);
        return op == DECODE + D_ATTEND ? threads >> attention_log_heads() : threads;
    }
    return op == Q4_MATVEC ? (q4_rows[idx] / 4) * Q4_LANES : ROWS;
}

static unsigned local_size(enum operation op)
{
    return op >= DECODE ? Q4_LANES : WG;
}

static unsigned uniform_halfs(enum operation op)
{
    return op >= Q4_MATVEC ? (offsetof(struct q4_arguments, words_per_row) + 4) / 2
                           : sizeof(struct arguments) / 2;
}

static nir_phi_instr *loop_phi(nir_builder *b, nir_loop *loop, nir_def *initial)
{
    nir_phi_instr *phi = nir_phi_instr_create(b->shader);
    nir_def_init(&phi->instr, &phi->def, 1, 32);
    nir_phi_instr_add_src(phi, nir_loop_predecessor_block(loop), initial);
    return phi;
}

#include "generate_decode.h"
#include "generate_prefill.h"

/* Standalone 4-row factored Q4 matvec (FP32 output). */
static void q4_matvec(nir_builder *b, nir_def *weights, nir_def *x, nir_def *y, nir_def *id)
{
    nir_def *params = nir_load_preamble(b, 1, 64, .base = first_uniform + 12);
    nir_def *words = nir_load_preamble(b, 1, 32, .base = first_uniform + 16);
    nir_def *lane = nir_iand_imm(b, id, Q4_LANES - 1);
    nir_def *row0 = nir_ishl_imm(b, nir_ushr_imm(b, id, 5), 2);
    q4_matvec_4row(b, weights, params, words, x, y, row0, lane);
}

static struct agx_shader_part compile_kernel(const char *name, enum operation op)
{
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options, "%s", name);
    b.shader->info.workgroup_size[0] = local_size(op);
    b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
    /* The first three GPU pointers are common to all kernels. */
    nir_def *a = nir_load_preamble(&b, 1, 64, .base = first_uniform);
    nir_def *x = nir_load_preamble(&b, 1, 64, .base = first_uniform + 4);
    nir_def *y = nir_load_preamble(&b, 1, 64, .base = first_uniform + 8);
    nir_def *i = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
    nir_def *value = NULL;
    if (op >= DECODE + D_P_EMBED) {
        prefill_shader(&b, op - DECODE, a, x, y, i);
    } else if (op >= DECODE) {
        decode_shader(&b, op - DECODE, a, x, y, i);
    } else if (op == Q4_MATVEC) {
        q4_matvec(&b, a, x, y, i);
    } else if (op == F32_MATVEC) {
        value = nir_imm_float(&b, 0);
        for (unsigned k = 0; k < COLS; ++k) {
            nir_def *w = read_word(&b, a, nir_iadd_imm(&b, i, k * ROWS));
            nir_def *v = read_word(&b, x, nir_imm_int(&b, k));
            value = nir_ffma(&b, w, v, value);
        }
    } else {
        nir_def *lhs = read_word(&b, a, i);
        nir_def *rhs = read_word(&b, x, i);
        value = nir_fadd(&b, lhs, rhs);
    }
    if (value)
        nir_store_global(&b, value, element(&b, y, i), .align_mul = 4);

    nir_validate_shader(b.shader, name);
    agx_preprocess_nir(b.shader);
    struct agx_shader_key key = {
        .reserved_preamble = first_uniform + uniform_halfs(op),
        .no_preamble = true,
    };
    agx_device_key_set_target(&key.dev, chip);
    key.dev.needs_g13x_coherency = chip == AGX_CHIP_G14X ? U_TRISTATE_UNSET
                                                         : u_tristate_make(chip == AGX_CHIP_G13X);
    struct agx_shader_part part = {0};
    if (!agx_compile_shader_nir(b.shader, &key, &part)) {
        fprintf(stderr, "%s: %s\n", name, agx_last_compile_refusal());
        exit(1);
    }
    ralloc_free(b.shader);
    return part;
}

static void emit(const char *name, const char *suffix, const void *ptr, size_t size)
{
    if ((tp_grids || dispatch_only) && strcmp(suffix, "dispatch"))
        return;
    const uint8_t *p = ptr;
    printf("static const uint8_t %s_%s[] = {", name, suffix);
    for (size_t i = 0; i < size; ++i) {
        if (i % 12 == 0)
            printf("\n   ");
        printf(" 0x%02x,", p[i]);
    }
    puts("\n};");
}

/* Like Mesa's G17P stream validator, use the absolute instruction length
 * for fields the decoder has not yet named. Require a final stop. */
static void check_agx3b_code(const uint8_t *bytes, size_t size)
{
    for (size_t pos = 0; pos < size;) {
        uint32_t buf[16] = {0};
        size_t n = MIN2(sizeof(buf), size - pos);
        memcpy(buf, bytes + pos, n);
        size_t length = abs(agx3b_disassemble_instr(buf, stderr, pos, n, true));
        if (!length || length > n)
            break;
        pos += length;
        if (length == 4 && buf[0] == 0xe) {
            if (pos == size)
                return;
            break;
        }
    }
    fprintf(stderr, "invalid AGX3 instruction span or stop\n");
    exit(1);
}

static unsigned grids(const char *name, enum operation op)
{
    if (op != Q4_MATVEC)
        return 1;
    printf("static const struct q4_grid %s_grids[] = {\n", name);
    return ARRAY_SIZE(q4_rows);
}

static void emit_grid(const char *name, enum operation op, unsigned idx,
                      const void *ptr, size_t size)
{
    if (op != Q4_MATVEC) {
        emit(name, "dispatch", ptr, size);
        return;
    }
    if (!size || size > sizeof(((struct q4_grid *)0)->bytes))
        exit(1);
    printf("    { %u, %zu, {", q4_rows[idx], size);
    for (size_t i = 0; i < size; ++i)
        printf("%s0x%02x,", i % 12 ? " " : "\n        ", ((const uint8_t *)ptr)[i]);
    puts("\n    } },");
    if (idx + 1 == ARRAY_SIZE(q4_rows))
        puts("    {0},\n};");
}

static void generate_agx3_dispatches(const char *name, enum operation op,
                                     struct agx3_compute_program launch)
{
    const unsigned count = grids(name, op);
    for (unsigned idx = 0; idx < count; ++idx) {
        const unsigned threads = threads_for(op, idx);
        struct agx3_compute_direct_grid grid = {
            .source = AGX3_CDM_DIRECT_GRID_GLOBAL_THREADS,
            .size = {threads, 1, 1}, .local_size = {local_size(op), 1, 1}, .dimensions = 1,
        };
        uint8_t data[AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE];
        struct agx3_compute_dispatch_sink sink = { .data = data, .capacity = sizeof(data) };
        /* Strong memory barrier between dependent in-place updates. */
        if (!agx3_g17p_native_compute_dispatch_append_with_barrier(&launch, &grid, 5, &sink))
            exit(1);
        emit_grid(name, op, idx, data, sink.length);
    }
}

static void generate_agx3(const char *name, enum operation op, size_t offset,
                        const struct agx_shader_part *part)
{
    const struct agx_shader_info *info = &part->info;
    const uint64_t va = AGX3_TEXT_VA + offset;
    const uint8_t *binary = part->binary;
    uint8_t image[sizeof(((struct decode_slot *)0)->code)] = {0};
    size_t block = agx3_code_block_size(info->main_size);
    if (!info->agx3_staging_known || info->agx3_spectpr_scratch_size ||
        (info->main_offset && info->main_offset != AGX3_CONTAINER_CONSTANT_PROGRAM_SIZE) ||
        !block || block > sizeof(image) - AGX3_CONTAINER_LEAD_SIZE) {
        fprintf(stderr, "unsupported AGX3 code layout for %s\n", name);
        exit(1);
    }
    agx3_build_container_lead(image, chip, AGX3_CORES_PER_CLUSTER);
    if (!agx3_build_code_block(image + AGX3_CONTAINER_LEAD_SIZE, block,
                               binary + info->main_offset, info->main_size, info->main_size,
                               info->main_offset ? binary : NULL, false))
        exit(1);
    emit(name, "code", image, AGX3_CONTAINER_LEAD_SIZE + block);

    const struct agx3_ioto_uniform_range range = {
        .start_halfs = first_uniform, .size_halfs = uniform_halfs(op),
        .address = va + offsetof(struct program, args),
    };
    struct agx3_g17p_compute_program_desc desc = {
        .program_va = op >= DECODE ? va + offsetof(struct decode_slot, ioto) :
                      AGX3_TEXT_VA + offsetof(struct image, ioto) +
                      (op == F32_MATVEC) * sizeof(((struct image *)0)->ioto[0]),
        .shader_va = va + offsetof(struct program, code) +
                     AGX3_CONTAINER_LEAD_SIZE + AGX3_CODE_BLOCK_ENTRY_OFFSET,
        .uniform_ranges = &range, .uniform_range_count = 1,
        .shader_binary_size = info->main_size, .nr_gprs = info->nr_gprs,
        .compiler_d_valid = true, .compiler_d = 2 * info->agx3_staging_halfs,
        .ldshdr_f1 = AGX_IOTO_G17P_COMPUTE_LDSHDR_F1_DIRECT_ADD3,
    };
    struct agx3_g17p_compute_program program;
    if (!agx3_cdm_direct_template_sources_compute(false, false, false, &desc.launch_sources) ||
        !agx3_g17p_compute_program_generate(chip, &desc, &program) ||
        !program.length || program.length > sizeof(((struct image *)0)->ioto[0])) {
        fprintf(stderr, "cannot build AGX3 loader for %s\n", name);
        exit(1);
    }
    emit(name, "ioto", program.bytes, program.length);

    generate_agx3_dispatches(name, op, program.launch);
    if (chip == AGX_CHIP_G15S) {
        // Both firmware layouts use exactly the same code and IOTO loader.
        program.launch.g15_hal200_launch = true;
        const char *alternate = op == F32_ADD ? "g15s_hal200_add" :
                                op == F32_MATVEC ? "g15s_hal200_matvec" : "g15s_hal200_q4";
        generate_agx3_dispatches(alternate, op, program.launch);
    }
}

static void generate(const char *name, enum operation op, size_t offset)
{
    struct agx_shader_part part = compile_kernel(name, op);
    struct agx_shader_info *info = &part.info;
    size_t max_code = op >= DECODE ? sizeof(((struct decode_slot *)0)->code)
                                   : sizeof(((struct program *)0)->code);
    if (!info->main_size || info->binary_size > max_code ||
        info->main_offset + info->main_size > info->binary_size ||
        info->scratch_size || info->preamble_scratch_size || info->has_preamble ||
        info->rodata.size_16 || info->push_count != first_uniform + uniform_halfs(op) ||
        info->local_size || info->imageblock_stride) {
        fprintf(stderr, "unsupported shader layout for %s\n", name);
        exit(1);
    }
    fprintf(stderr, "%s: %u bytes, %u half-registers\n", name, info->binary_size, info->nr_gprs);
    if (chip == AGX_CHIP_G17P || chip == AGX_CHIP_G15S) {
        check_agx3b_code((uint8_t *)part.binary + info->main_offset, info->main_size);
        generate_agx3(name, op, offset, &part);
        free(part.binary);
        return;
    }
    if (agx2_disassemble((uint8_t *)part.binary + info->main_offset, info->main_size, stderr))
        exit(1);
    emit(name, "code", part.binary, info->binary_size);
    free(part.binary);

    /* Same legacy USC setup as Mesa's agx_bg_eot.c precompiled kernels. */
    uint64_t va = TEXT_VA + offset;
    uint8_t usc[sizeof(((struct program *)0)->usc)] = {0};
    struct agx_usc_builder u = agx_usc_builder(usc, sizeof(usc));
    agx_usc_uniform(&u, 0, info->push_count, va + offsetof(struct program, args));
    agx_usc_shared_none(&u);
    agx_usc_pack(&u, SHADER, cfg) {
        cfg.code = va + offsetof(struct program, code) + info->main_offset - USC_BASE;
        cfg.unk_2 = 3;
    }
    agx_usc_pack(&u, REGISTERS, cfg) {
        cfg.register_count = info->nr_gprs;
    }
    agx_usc_pack(&u, NO_PRESHADER, cfg) { }
    emit(name, "usc", usc, u.head - usc);

    struct agx_cdm_launch_word_0_packed launch;
    agx_pack(&launch, CDM_LAUNCH_WORD_0, cfg) {
        cfg.uniform_register_count = info->push_count;
    }
    const unsigned count = grids(name, op);
    for (unsigned idx = 0; idx < count; ++idx) {
        const unsigned threads = threads_for(op, idx);
        uint32_t words[32] = {0};
        uint32_t *p = agx_cdm_launch(words, chip, agx_1d(threads), agx_workgroup(local_size(op), 1, 1),
                                     launch, va + offsetof(struct program, usc) - USC_BASE);
        p = agx_cdm_barrier(p, chip);
        emit_grid(name, op, idx, words, (p - words) * sizeof(*p));
    }
}

static void generate_m1_image(void)
{
    puts("/* Generated by generate.c for G13X. Regenerate after layout changes. */");
    printf("_Static_assert(ROWS == %u && COLS == %u && TEXT_VA == %#llxULL, \"grid/VA\");\n",
           ROWS, COLS, (unsigned long long)TEXT_VA);
    printf("_Static_assert(offsetof(struct image, matvec) == %zu && "
           "offsetof(struct program, usc) == %zu && offsetof(struct program, code) == %zu, \"USC layout\");\n",
           offsetof(struct image, matvec), offsetof(struct program, usc), offsetof(struct program, code));
    generate("add", F32_ADD, offsetof(struct image, add));
    generate("matvec", F32_MATVEC, offsetof(struct image, matvec));
    generate("q4", Q4_MATVEC, offsetof(struct image, add));
    uint32_t words[8] = {0};
    uint32_t *end = agx_cdm_terminate(words);
    emit("cdm", "end", words, (end - words) * sizeof(*end));
}

static void generate_g14x_image(void)
{
    puts("/* Generated by generate.c for G14X. Regenerate after layout changes. */");
    printf("_Static_assert(ROWS == %u && COLS == %u && TEXT_VA == %#llxULL, \"G14X grid/VA\");\n",
           ROWS, COLS, (unsigned long long)TEXT_VA);
    printf("_Static_assert(offsetof(struct image, matvec) == %zu && "
           "offsetof(struct program, usc) == %zu && offsetof(struct program, code) == %zu, \"G14X USC layout\");\n",
           offsetof(struct image, matvec), offsetof(struct program, usc), offsetof(struct program, code));
    dispatch_only = true;
    generate("g14x_add", F32_ADD, offsetof(struct image, add));
    generate("g14x_matvec", F32_MATVEC, offsetof(struct image, matvec));
    generate("g14x_q4", Q4_MATVEC, offsetof(struct image, add));
    dispatch_only = false;
}

static void generate_agx3_image(void)
{
    const bool g15 = chip == AGX_CHIP_G15S;
    const char *soc = g15 ? "T6030" : "T6040";
    const char *layout = g15 ? "AGX3" : "M4";
    printf("/* Generated by generate.c for %s. Regenerate after layout changes. */\n", soc);
    printf("_Static_assert(ROWS == %u && COLS == %u && %s_TEXT_VA == %#llxULL && "
           "%s_USC_BASE == %#llxULL, \"%s grid/VA\");\n",
           ROWS, COLS, layout, (unsigned long long)AGX3_TEXT_VA,
           layout, (unsigned long long)AGX3_USC_BASE, soc);
    printf("_Static_assert(%s_CORES_PER_CLUSTER == %u && %s == %u && PAGE_BYTES == %u,"
           " \"%s topology\");\n", layout, AGX3_CORES_PER_CLUSTER,
           g15 ? "AGX3_PRO_CLUSTERS" : "M4_CLUSTERS", AGX3_PRO_CLUSTERS, PAGE_BYTES, soc);
    printf("_Static_assert(offsetof(struct image, matvec) == %zu && "
           "offsetof(struct program, code) == %zu && offsetof(struct image, ioto) == %zu && "
           "sizeof(((struct image *)0)->ioto[0]) == %zu, \"%s layout\");\n",
           offsetof(struct image, matvec), offsetof(struct program, code),
           offsetof(struct image, ioto), sizeof(((struct image *)0)->ioto[0]), soc);
    uint8_t page[PAGE_BYTES] = {0};
    agx3_build_usc_base_page(page, sizeof(page), chip, AGX3_CORES_PER_CLUSTER, AGX3_PRO_CLUSTERS);
    size_t len = sizeof(page);
    while (len && !page[len - 1])
        --len;
    if (!len)
        exit(1);
    emit(g15 ? "g15s_usc" : "m4_usc", "base", page, len);
    generate(g15 ? "g15s_add" : "m4_add", F32_ADD, offsetof(struct image, add));
    generate(g15 ? "g15s_matvec" : "m4_matvec", F32_MATVEC, offsetof(struct image, matvec));
    generate(g15 ? "g15s_q4" : "m4_q4", Q4_MATVEC, offsetof(struct image, add));
    uint8_t end[AGX3_CDM_STREAM_TERMINATE_SIZE];
    if (!agx3_cdm_stream_terminate_pack(chip, end))
        exit(1);
    emit(g15 ? "g15s_cdm" : "m4_cdm", "end", end, sizeof(end));
}

static void generate_decoder(const char *prefix)
{
#define D_NAME(name, count) #name,
    const char *names[] = { D_SLOTS(D_NAME) };
#undef D_NAME
    puts("/* Generated by generate.c. Direct Qwen3 decode grids. */");
    if (chip == AGX_CHIP_G17P)
        printf("_Static_assert(D_GQA_LOG == %u, \"attention group size\");\n", D_GQA_LOG);
    printf("_Static_assert(D_BATCH == %u && D_CONTEXT == %u && D_SPLITS == %u && "
           "sizeof(struct prompt_buffers) == %zu, \"prefill and split attention layout\");\n",
           D_BATCH, D_CONTEXT, D_SPLITS, sizeof(struct prompt_buffers));
    printf("_Static_assert(D_MODEL == %u && D_HIDDEN == %u && D_HEAD_DIM == %u && "
           "D_QUERY == %u && D_KV == %u && D_VOCAB == %u, \"decode shapes\");\n",
           D_MODEL, D_HIDDEN, D_HEAD_DIM, D_QUERY, D_KV, D_VOCAB);
    printf("_Static_assert(%s == %#llxULL && PAGE_BYTES == %u && "
           "offsetof(struct decode_slot, code) == %zu, \"decode VA\");\n",
           chip == AGX_CHIP_G17P ? "M4_TEXT_VA" : "TEXT_VA",
           (unsigned long long)(chip == AGX_CHIP_G17P ? M4_TEXT_VA : TEXT_VA),
           PAGE_BYTES, offsetof(struct decode_slot, code));
    printf("_Static_assert(sizeof(struct decode_slot) == %zu && "
           "offsetof(struct decode_slot, ioto) == %zu && D_COUNT == %u && "
           "sizeof(struct layer_desc) == %zu && offsetof(struct decode_state, freq) == %zu && "
           "offsetof(struct decode_state, rms_part) == %zu, \"decode layout\");\n",
           sizeof(struct decode_slot), offsetof(struct decode_slot, ioto), D_COUNT,
           sizeof(struct layer_desc), offsetof(struct decode_state, freq),
           offsetof(struct decode_state, rms_part));
    for (unsigned i = 0; i < D_COUNT; ++i) {
        printf("_Static_assert(D_%s == %u, \"decode slot order\");\n", names[i], i);
        char name[64];
        snprintf(name, sizeof(name), "%s_%s", prefix, names[i]);
        generate(name, DECODE + i, PAGE_BYTES + i * sizeof(struct decode_slot));
    }
    printf("static const struct shader %s[D_COUNT] = {\n", prefix);
    for (unsigned i = 0; i < D_COUNT; ++i)
        printf("    [D_%s] = { BLOB(%s_%s_code), BLOB(%s_%s_%s), BLOB(%s_%s_dispatch) },\n",
               names[i], prefix, names[i], prefix, names[i],
               chip == AGX_CHIP_G17P ? "ioto" : "usc", prefix, names[i]);
    puts("};");
}

/* Same programs and uniform addresses, half the independent workgroups. */
static void generate_tp(const char *prefix)
{
#define D_NAME(name, count) #name,
    const char *names[] = { D_SLOTS(D_NAME) };
#undef D_NAME
    const unsigned half[] = {D_QKV, D_QK_ROPE, D_ATTEND, D_MERGE, D_MLP_UP};
    tp_grids = true;
    for (unsigned j = 0; j < ARRAY_SIZE(half); ++j) {
        unsigned i = half[j];
        char name[64];
        snprintf(name, sizeof(name), "%s_%s", prefix, names[i]);
        generate(name, DECODE + i, PAGE_BYTES + i * sizeof(struct decode_slot));
    }
    printf("static const struct blob %s[D_COUNT] = {\n", prefix);
    for (unsigned j = 0; j < ARRAY_SIZE(half); ++j)
        printf("    [D_%s] = BLOB(%s_%s_dispatch),\n", names[half[j]], prefix, names[half[j]]);
    puts("};");
}

int main(int argc, char **argv)
{
    glsl_type_singleton_init_or_ref();
    if (argc == 2 && !strcmp(argv[1], "decode_tp")) {
        puts("/* Half-width global X. Verify with make check-native. */");
        chip = AGX_CHIP_G13X;
        generate_tp("tp13");
        chip = AGX_CHIP_G17P;
        first_uniform = AGX_ABI_AGX3_PRECOMP_ARG_HALFS;
        generate_tp("tp16");
    } else if (argc == 2 && !strcmp(argv[1], "decode13")) {
        chip = AGX_CHIP_G13X;
        generate_decoder("decode13");
    } else if (argc == 2 && !strcmp(argv[1], "decode16")) {
        chip = AGX_CHIP_G17P;
        first_uniform = AGX_ABI_AGX3_PRECOMP_ARG_HALFS;
        generate_decoder("decode16");
    } else if (argc == 2 && !strcmp(argv[1], "g13x")) {
        chip = AGX_CHIP_G13X;
        generate_m1_image();
    } else if (argc == 2 && !strcmp(argv[1], "g14x")) {
        chip = AGX_CHIP_G14X;
        generate_g14x_image();
    } else if (argc == 2 && (!strcmp(argv[1], "t6030") || !strcmp(argv[1], "t6040"))) {
        chip = !strcmp(argv[1], "t6030") ? AGX_CHIP_G15S : AGX_CHIP_G17P;
        /* AGX3 reserves the low uniforms for hardware, including shared memory. */
        first_uniform = AGX_ABI_AGX3_PRECOMP_ARG_HALFS;
        generate_agx3_image();
    } else {
        return 2;
    }
    glsl_type_singleton_decref();
    return ferror(stdout) ? 1 : 0;
}
