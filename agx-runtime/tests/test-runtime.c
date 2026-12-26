// SPDX-License-Identifier: MIT
// No render node required. Use real stream encoding with a fake VM and submit.
#define _GNU_SOURCE
#include "agx_internal.h"
#include "agx-runtime/runtime.h"
#include <asahi_drm.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static struct backend target = {.magic = BA_MAGIC, .usc_base = BA_BASE};
#ifdef BA_G13
#define MOCK_CHIP 0x6000
#elif defined(BA_G15S)
#define MOCK_CHIP 0x6030
#elif defined(BA_G16)
#define MOCK_CHIP 0x6040
#else
#define MOCK_CHIP 0x6020
#endif
static struct agx ctx = {.backend = &target, .chip_id = MOCK_CHIP, .max_commands = AGX_MAX_COMMANDS};
static uint8_t *code, *grid, *args;
static struct ba_extra *extra_table;
static uint32_t *stream, *wide;
static unsigned wide_maps;
static unsigned submits, scratches, releases;
static size_t submitted_bytes;

int ba_probe(char *path, size_t size)
{
    assert(size >= sizeof("/dev/dri/renderD128"));
    strcpy(path, "/dev/dri/renderD128");
    return 0;
}

struct agx *agx_open(const char *node)
{
    assert(!node);
    return &ctx;
}
void agx_close(struct agx *device)
{
    assert(device == &ctx);
}

void *agx_map_owned(struct agx *device, uint64_t va, size_t bytes, uint32_t access, uint32_t *handle)
{
    assert(device == &ctx && bytes % PAGE_BYTES == 0 && (access & DRM_ASAHI_BIND_READ));
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(p != MAP_FAILED);
    switch (va) {
    case BA_PROGRAM_VA:
        code = p;
        break;
    case BA_GRID_VA:
        grid = p;
        break;
    case BA_ARGS_VA:
        args = p;
        break;
    case BA_EXTRA_VA:
        extra_table = p;
        break;
    case BA_STREAM_VA:
        stream = p;
        break;
    case BA_SCRATCH_VA:
        ++scratches;
        break;
    case BA_STREAM_VA + 0x1000000:
        assert(!handle && access == DRM_ASAHI_BIND_READ);
        wide = p;
        ++wide_maps;
        break;
    default:
        assert(va == BA_BUFFERS_VA && handle && (access & DRM_ASAHI_BIND_WRITE));
        *handle = 17;
    }
    return p;
}
void *agx_map_exportable(struct agx *device, uint64_t va, size_t bytes, uint32_t *handle)
{
    assert(device == &ctx && va == BA_STAGING_VA && bytes == PAGE_BYTES);
    *handle = 19;
    return mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
}
void *agx_map_bo(struct agx *device, uint64_t va, size_t bytes, uint32_t access)
{
    return agx_map_owned(device, va, bytes, access, NULL);
}
int agx_release_bo(struct agx *device, uint64_t va, size_t bytes, uint32_t handle)
{
    assert(device == &ctx && bytes == PAGE_BYTES);
    assert((va == BA_BUFFERS_VA && handle == 17) || (va == BA_STAGING_VA && handle == 19));
    for (unsigned i = 0; i < AGX_FENCE_SLOTS; ++i)
        assert(!device->live[i]);
    ++releases;
    return 0;
}
int agx_submit(struct agx *device, size_t offset, size_t length)
{
    assert(device == &ctx && offset == BA_STREAM_VA - BA_TEXT_VA);
    ++submits;
    submitted_bytes = length;
    return 0;
}

static size_t queued_offset, queued_bytes;
static int fail_wait, fail_submit;
static unsigned calls, last_batch;
int agx_enqueue(struct agx *device, unsigned slot, size_t offset, size_t length)
{
    assert(device == &ctx && slot < AGX_FENCE_SLOTS && !ctx.live[slot]);
    ++calls;
    last_batch = 1;
    if (fail_submit)
        return -1;
    ctx.live[slot] = 1;
    queued_offset = offset;
    queued_bytes = length;
    return 0;
}
int agx_enqueue_many(struct agx *device, unsigned slot, const size_t *offsets, const size_t *lengths,
                     unsigned count)
{
    assert(count > 1 && count <= device->max_commands);
    int rc = agx_enqueue(device, slot, offsets[0], lengths[0]);
    last_batch = count;
    queued_offset = offsets[count - 1];
    queued_bytes = lengths[count - 1];
    return rc;
}
int agx_retire(struct agx *device, unsigned slot)
{
    assert(device == &ctx && slot < AGX_FENCE_SLOTS);
    if (ctx.live[slot] && fail_wait) {
        if (fail_wait > 0)
            --fail_wait;
        return -1;
    }
    ctx.live[slot] = 0;
    return 0;
}
int agx_ready(struct agx *device, unsigned slot)
{
    assert(device == &ctx && slot < AGX_FENCE_SLOTS);
    return !ctx.live[slot] || !fail_wait;
}
int agx_drain(struct agx *device)
{
    int rc = 0;
    for (unsigned i = 0; i < AGX_FENCE_SLOTS; ++i)
        rc |= agx_retire(device, i);
    return rc;
}
int agx_retire_oldest(struct agx *device, unsigned max_live)
{
    for (unsigned i = 0; i < AGX_FENCE_SLOTS; ++i) {
        unsigned live = 0;
        for (unsigned j = 0; j < AGX_FENCE_SLOTS; ++j)
            live += ctx.live[j] != 0;
        if (live < max_live || !live)
            return 0;
        if (ctx.live[i] && agx_retire(device, i))
            return -1;
    }
    return 0;
}

#ifndef BA_RETIRE_TEST
void ba_mock_chip(uint32_t id)
{
    ctx.chip_id = id;
}

static void check_extra(struct ba_kernel k)
{
    struct ba_device *dev = ba_open(256, 2);
    assert(dev);
#ifdef BA_AGX3
    k.code_patch = 0;
#else
    uint32_t entry = BA_PROGRAM_VA - USC_BASE;
    memcpy(k.usc + k.code_patch, &entry, 4);
#endif
    k.mask = (1u << 8) | (1u << 30);
    assert(ba_upload(dev, &k, "kernel1") < 0);
    k.mask |= BA_EXTENDED;
    assert(!ba_upload(dev, &k, "kernel1"));
    struct ba_args a = {.push = {3, 17}, .groups = {1, 1, 1}};
    struct ba_extra extra = {.buffers = {BA_BUFFERS_VA}};
    assert(!ba_begin(dev, 1));
    assert(ba_record(dev, &k, &a) < 0);
    assert(ba_record_extra(dev, &k, &a, &extra, 1) < 0);
    assert(!ba_stream_words(dev));
    extra.buffers[22] = BA_BUFFERS_VA + 64;
    assert(!ba_record_extra(dev, &k, &a, &extra, 1));
    struct ba_extended_slot slot;
    memcpy(&slot, args + 256, sizeof(slot));
    assert(slot.push_va == BA_ARGS_VA + 256 + offsetof(struct ba_args, push));
    assert(slot.extra_va == BA_EXTRA_VA + sizeof(extra));
    assert(!memcmp(&slot.args, &a, sizeof(a)) && !memcmp(&extra_table[1], &extra, sizeof(extra)));
    k.mask = BA_EXTENDED;
    assert(!ba_begin(dev, 0) && !ba_record(dev, &k, &a));
    memcpy(&slot, args, sizeof(slot));
    assert(!slot.extra_va && slot.push_va == BA_ARGS_VA + offsetof(struct ba_args, push));
    ba_close(dev);
}

static void check_policies(void)
{
    struct ba_device *dev = ba_open(256, 2);
    assert(dev && ba_feature_policy(dev, BA_FEATURE_COUNT) == BA_OFF);
    assert(ba_get_chip(dev).id == MOCK_CHIP);
    assert(!ba_get_tuning(dev, BA_WORK, 0));
    const struct ba_tuning *seed = ba_get_tuning(dev, BA_WORK, 1);
#ifdef BA_G14X
    assert(!seed); // M2 Pro must not inherit M2 Max
#else
    assert(seed && !seed->tested && strstr(seed->source, "omarchy-mlx"));
    assert(seed->value == (MOCK_CHIP == 0x6000 ? 10000 : 15000));
#endif
    for (unsigned f = 0; f < BA_FEATURE_COUNT; ++f) {
        enum ba_policy expected = BA_OFF;
#ifdef BA_G13
        expected = f == BA_FAST_DENSE ? BA_EXPERIMENTAL : BA_AUTO;
#elif defined(BA_G16)
        if (f == BA_GPU_DIRECT || f == BA_DEFER || f == BA_ELIDE_BARRIERS || f == BA_SHARED_GATE)
            expected = BA_EXPERIMENTAL;
        if (f == BA_FUSIONS || f == BA_VERIFY_FUSE || f == BA_VERIFY_FUSE2 || f == BA_VERIFY_FUSE3 ||
            f == BA_WEIGHTED8 || f == BA_PREFILL_HC || f == BA_PREFILL_SHARED || f == BA_FAST_SEL)
            expected = BA_AUTO;
#endif
        assert(ba_feature_policy(dev, f) == expected);
    }
    ba_close(dev);
#ifdef BA_G13
    // All three share the pack and may try ordinary tuning overrides.
    const uint32_t shared[] = {0x8103, 0x6001, 0x8112};
    for (unsigned i = 0; i < sizeof(shared) / sizeof(shared[0]); ++i) {
        ctx.chip_unvalidated = 1;
        ba_mock_chip(shared[i]);
        dev = ba_open(256, 2);
        assert(dev && ba_feature_policy(dev, BA_KERNEL_TUNING) == BA_EXPERIMENTAL);
        assert(ba_feature_policy(dev, BA_FAST_DENSE) == BA_OFF);
        const unsigned budgets[] = {35000, 80000, 8000};
        assert(ba_get_tuning(dev, BA_WORK, 1)->value == budgets[i]);
        assert(!ba_get_tuning(dev, BA_WORK, 0));
        ba_close(dev);
    }
#endif
    // Even if a fake driver accepts an unknown ID, never borrow another
    // chip's capabilities. The opt-in guard also wins over a known ID.
    for (int unvalidated = 0; unvalidated <= 1; ++unvalidated) {
        ctx.chip_unvalidated = unvalidated;
        ba_mock_chip(unvalidated ? MOCK_CHIP : 0xffff);
        dev = ba_open(256, 2);
        assert(dev);
        for (unsigned f = 0; f < BA_FEATURE_COUNT; ++f)
            assert(ba_feature_policy(dev, f) == BA_OFF);
        ba_close(dev);
    }
    ctx.chip_unvalidated = 0;
}
#endif

#ifdef BA_RETIRE_TEST
unsigned ba_calls(void)
{
    return calls;
}
unsigned ba_last_batch(void)
{
    return last_batch;
}
void ba_fail_submit(int fail)
{
    fail_submit = fail;
}
void ba_fail_waits(int count)
{
    fail_wait = count;
}
unsigned ba_released(void)
{
    return releases;
}
#elif defined(BA_G15S)

/* For the offline planner test. Device selection itself is exercised by
 * test-chips with the real feature word and mocked DRM ioctls. */
const uint32_t *ba_mock_g15_layout(int hal200)
{
    target.g15_hal200_launch = hal200;
    return stream;
}

static void test_launch(int hal200)
{
    const unsigned last = (1u << BA_SLOT_BITS) - 1;
    target.g15_hal200_launch = hal200;
    ctx.chip_unvalidated = 1;
    struct ba_device *dev = ba_open(256, last + 1);
    assert(dev && ba_unvalidated(dev));
    for (unsigned f = 0; f < BA_FEATURE_COUNT; ++f)
        assert(ba_feature_policy(dev, f) == BA_OFF);
    struct ba_kernel k = {
        .magic = BA_MAGIC, .code_size = 8, .mask = 1, .launch_words = BA_DISPATCH_WORDS,
        .launch = {0x2007b, (uint32_t)(BA_GRID_VA >> 32) << 16, (uint32_t)(BA_GRID_VA >> 6),
                   0x40, 0, 0, 0, 32, 1, 1, 0x600215fe},
        .hal200_prefix = {0x2007b, (uint32_t)(BA_GRID_VA >> 38) << 22, (uint32_t)(BA_GRID_VA >> 6),
                          0x40000000u | (uint32_t)(BA_GRID_VA >> 40)},
        .launch_1d = 0x7b, .arg_offset = 16, .end_words = {0x40000000},
    };
    for (unsigned i = 0; i < BA_SLOT_BITS; ++i)
        k.arg_bits[i] = UINT64_C(1) << (20 + i);
    struct ba_kernel bad = k;
    bad.magic = 0x1600ab01u;
    assert(ba_upload(dev, &bad, "kernel1") < 0);
    bad = k;
    bad.launch[10] = 0x60001560;
    assert(ba_upload(dev, &bad, "kernel1") < 0);
    bad = k;
    bad.end_words[0] = 0;
    assert(ba_upload(dev, &bad, "kernel1") < 0);
    bad = k;
    bad.launch_1d = k.launch[0];
    assert(ba_upload(dev, &bad, "kernel1") < 0);
    for (unsigned i = 0; i < BA_GLOBAL_WORD; ++i) {
        bad = k;
        bad.launch[i] ^= 1;
        assert(ba_upload(dev, &bad, "kernel1") < 0);
        bad = k;
        bad.hal200_prefix[i] ^= 1;
        assert(ba_upload(dev, &bad, "kernel1") < 0);
    }
    assert(!ba_upload(dev, &k, "kernel1"));
    struct ba_args a = {.buffers = {BA_BUFFERS_VA}, .groups = {7, 3, 2}};
    assert(ba_record_ex(dev, &k, &a, 0) < 0);
    assert(!ba_record(dev, &k, &a));
    assert(!memcmp(stream, hal200 ? k.hal200_prefix : k.launch, sizeof(k.hal200_prefix)));
    assert(stream[4] == 224 && stream[5] == 3 && stream[6] == 2);
    assert(stream[10] == 0x600215fe && stream[11] == 0x40000000);
    a.groups[1] = a.groups[2] = 1;
    assert(!ba_record(dev, &k, &a));
    assert(stream[10] == 0x600215fe && stream[11] == (hal200 ? k.launch_1d : k.launch[0]));
    assert(stream[21] == 0x600215fe && stream[22] == 0x40000000);
    assert(!ba_run(dev) && submitted_bytes == 92);
    // No wide packets on G15S either.
    assert(!ba_wide(dev, 1) && !wide_maps);
    assert(!ba_begin(dev, last) && !ba_record(dev, &k, &a));
    const uint32_t *d = stream + last * BA_LAUNCH_WORDS;
    assert(d[0] == (hal200 ? k.launch_1d : k.launch[0]));
    assert(d[2] == (uint32_t)((BA_GRID_VA + last * BA_USC_BYTES) >> 6));
    assert(d[3] == (hal200 ? k.hal200_prefix[3] : 0x40));
    assert(d[10] == 0x600215fe && d[11] == 0x40000000);
    uint64_t word;
    memcpy(&word, grid + last * BA_USC_BYTES + k.arg_offset, sizeof(word));
    assert(word == (uint64_t)last << 20 && !memcmp(args + last * 256, &a, sizeof(a)));
    assert(ba_record(dev, &k, &a) < 0);
    ba_close(dev);
    check_extra(k);
}

int main(void)
{
    check_policies();
    assert(!setenv("GGML_AGX_BARRIER", "0x174", 1));
    assert(!setenv("GGML_AGX_JOIN_CDM", "1", 1));
    assert(!setenv("GGML_AGX_ELIDE_BARRIERS", "1", 1));
    test_launch(0);
    test_launch(1);
    target.magic = 0x1600ab01u;
    assert(!ba_open(256, 2));
    puts("PASS G15S legacy and HAL200 launch templates, full barriers and IOTO slots (mock GPU)");
    return 0;
}
#elif defined(BA_G16)

int main(void)
{
    check_policies();
    struct ba_device *dev = ba_open(256, 2);
    assert(dev && ba_run(dev) < 0);
    assert(!ba_prepare_scratch(dev) && !ba_prepare_scratch(dev) && scratches == 1);

    struct ba_kernel kernel = {
        .magic = BA_MAGIC,
        .code_size = 8,
        .mask = 1,
        .launch_words = BA_DISPATCH_WORDS,
        .end_words = {789},
        .launch = {123, 0, (uint32_t)(BA_GRID_VA >> 6), 0, 0, 0, 0, 32, 1, 1, 456},
        .arg_offset = 16,
        .launch_1d = 124,
        .arg_bits = {UINT64_C(1) << 20},
    };
    kernel.code_patch = 128;
    assert(ba_upload(dev, &kernel, "kernel2") < 0);
    kernel.code_patch = 0;
    assert(!ba_upload(dev, &kernel, "kernel1"));
    kernel.code_patch = 128;
    assert(!ba_upload(dev, &kernel, "kernel2"));
    assert(!memcmp(code, "kernel1", 8) && !memcmp(code + 128, "kernel2", 8));

    uint32_t handle;
    void *ptr = ba_alloc(dev, BA_BUFFERS_VA, 100, &handle);
    assert(ptr && handle == 17);
    struct ba_args a = {.buffers = {BA_BUFFERS_VA}, .groups = {7, 1, 2}};
    assert(!ba_record(dev, &kernel, &a));
    assert(stream[0] == 123 && stream[4] == 224 && stream[6] == 2 && stream[11] == 789);
    assert(!memcmp(args, &a, sizeof(a)));
    assert(!ba_run(dev) && submits == 1 && submitted_bytes == 48);

    assert(!ba_begin(dev, 1));
    a.groups[2] = 1;
    assert(!ba_record(dev, &kernel, &a));
    const uint32_t *second = stream + BA_LAUNCH_WORDS;
    assert(second[0] == 124 && second[2] == stream[2] + BA_USC_BYTES / 64);
    assert(second[6] == 1 && second[11] == 789 && !memcmp(args + 256, &a, sizeof(a)));
    uint64_t word;
    memcpy(&word, grid + BA_USC_BYTES + kernel.arg_offset, sizeof(word));
    assert(word == kernel.arg_bits[0]);

    const struct ba_span spans[] = {{0, 1, 0}, {1, 1, 0}};
    assert(!ba_wide(dev, 1) && !wide_maps);
    assert(!ba_queue_many(dev, spans, 2) && last_batch == 2 && queued_bytes == 48);
    assert(queued_offset == BA_STREAM_VA - BA_TEXT_VA + BA_LAUNCH_WORDS * 4);
    fail_wait = -1;
    assert(ba_busy(dev) && ba_drain(dev) < 0);
    fail_wait = 0;
    assert(!ba_drain(dev) && !ba_busy(dev));
    assert(!ba_free(dev, ptr, BA_BUFFERS_VA, 100, handle) && releases == 1);
    assert(!ba_unvalidated(dev));
    ba_close(dev);
    ctx.chip_unvalidated = 1;
    dev = ba_open(256, 2);
    assert(dev && ba_unvalidated(dev));
    assert(ba_record_ex(dev, &kernel, &a, 0) < 0);
    assert(!ba_record(dev, &kernel, &a));
    ba_close(dev);
    ctx.chip_unvalidated = 0;
    target.magic = 0x1300ab01u;
    assert(ba_open(256, 2) == NULL);
    target.magic = BA_MAGIC;
    check_extra(kernel);
    puts("PASS native G16S command encoding, replay and buffer lifecycle (mock GPU)");
    return 0;
}
#elif defined(BA_G14X)

int main(void)
{
    check_policies();
    assert(!unsetenv("GGML_AGX_BARRIER") && !unsetenv("GGML_AGX_FULL_BARRIER"));
    assert(!unsetenv("GGML_AGX_JOIN_CDM"));
    assert(!ba_open(0, 1) && !ba_open(1, 65537));

    // Reject a G13S or G16S runtime backend even though G13S shares USC_BASE.
    target.magic = 0x1300ab01u;
    assert(ba_open(256, 2) == NULL);
    target.magic = 0x1600ab01u;
    assert(ba_open(256, 2) == NULL);
    target.magic = BA_MAGIC;

    assert(setenv("GGML_AGX_BARRIER", "0x174", 1) == 0);
    assert(setenv("GGML_AGX_JOIN_CDM", "1", 1) == 0);
    struct ba_device *dev = ba_open(256, 4);
    assert(dev && ba_run(dev) < 0);
    assert(!ba_prepare_scratch(dev) && !ba_prepare_scratch(dev) && scratches == 1);

    uint32_t handle;
    void *ptr = ba_alloc(dev, BA_BUFFERS_VA, 100, &handle);
    assert(ptr && handle == 17);

    struct ba_kernel kernel = {
        .magic = BA_MAGIC,
        .code_size = 8,
        .mask = 1,
        .code_patch = 18,
        .launch_words = BA_DISPATCH_WORDS,
        .launch = {123, BA_GRID_VA - USC_BASE, 0u, 0x40000000u, 0, 0, 0, 32, 1, 1, 0x600fffffu},
        .end_words = {789, 0},
    };
    uint32_t entry = BA_PROGRAM_VA - USC_BASE;
    memcpy(kernel.usc + kernel.code_patch, &entry, 4);

    // Reject corrupted CDM_UNK_G14X words or wrong launch_words.
    struct ba_kernel bad = kernel;
    bad.launch[3] = 0u;
    assert(ba_upload(dev, &bad, "kernel1") < 0);
    bad = kernel;
    bad.launch[2] = 1u;
    assert(ba_upload(dev, &bad, "kernel1") < 0);
    bad = kernel;
    bad.launch_words = 9;
    assert(ba_upload(dev, &bad, "kernel1") < 0);

    assert(!ba_upload(dev, &kernel, "kernel1"));
    assert(!ba_upload(dev, &kernel, "kernel2"));
    assert(!memcmp(code, "kernel1", 8) && !memcmp(code + 128, "kernel2", 8));

    struct ba_args a = {.buffers = {BA_BUFFERS_VA}, .groups = {7, 1, 2}};
    assert(!ba_record(dev, &kernel, &a));
    assert(stream[0] == 123 && stream[1] == BA_GRID_VA - USC_BASE);
    assert(stream[2] == 0u && stream[3] == 0x40000000u);
    assert(stream[4] == 224 && stream[5] == 1 && stream[6] == 2);
    assert(stream[7] == 32 && stream[8] == 1 && stream[9] == 1);
    assert(stream[10] == 0x600fffffu && stream[11] == 789 && stream[12] == 0);
    assert(!ba_run(dev) && submits == 1 && submitted_bytes == (11 + 2) * 4);

    a.groups[0] = 13;
    assert(!ba_record(dev, &kernel, &a));
    // Full barrier stays intact even with GGML_AGX_BARRIER=0x174 on G14X.
    assert(stream[10] == 0x600fffffu && stream[21] == 0x600fffffu);
    assert(stream[12] == stream[1] + BA_USC_BYTES);
    assert(stream[13] == 0u && stream[14] == 0x40000000u);
    assert(stream[15] == 416 && stream[18] == 32 && stream[22] == 789);
    assert(!memcmp(args + 256, &a, sizeof(a)));
    for (unsigned j = 0; j < 2; ++j) {
        uint64_t addr;
        memcpy(&addr, grid + BA_USC_BYTES + 8 * j, 8);
        assert(addr == UINT64_C(256) << 24);
    }
    uint32_t patched;
    memcpy(&patched, grid + BA_USC_BYTES + kernel.code_patch, 4);
    assert(patched == entry + 128);
    assert(!ba_run(dev) && submits == 2 && submitted_bytes == (22 + 2) * 4);

    assert(!ba_wide(dev, 1) && !wide_maps);
    // Stream joining stays disabled on G14X even with GGML_AGX_JOIN_CDM=1.
    assert(!ba_begin(dev, 2) && !ba_record(dev, &kernel, &a));
    const struct ba_span spans[] = {{0, 2, 0}, {2, 1, 0}};
    assert(!ba_queue_many(dev, spans, 2) && last_batch == 2 && queued_bytes == (11 + 2) * 4);
    assert(!ba_drain(dev));
    assert(!ba_free(dev, ptr, BA_BUFFERS_VA, 100, handle) && releases == 1);
    ba_close(dev);

    ctx.chip_unvalidated = 1;
    dev = ba_open(256, 2);
    assert(dev && ba_unvalidated(dev));
    assert(ba_record_ex(dev, &kernel, &a, 0) < 0);
    assert(!ba_record(dev, &kernel, &a));
    ba_close(dev);
    ctx.chip_unvalidated = 0;
    assert(!unsetenv("GGML_AGX_BARRIER") && !unsetenv("GGML_AGX_JOIN_CDM"));
    check_extra(kernel);
    puts("PASS native G14X command encoding, replay and buffer lifecycle (mock GPU)");
    return 0;
}
#else
static void check_masks(struct ba_kernel kernel, struct ba_args args)
{
    const char *masks[] = {"0x174", "0x170", "0x174"};
    for (unsigned i = 0; i < 3; i++) {
        assert(!setenv("GGML_AGX_BARRIER", masks[i], 1));
        if (i == 2)
            assert(!setenv("GGML_AGX_FULL_BARRIER", "1", 1));
        struct ba_device *dev = ba_open(256, 8);
        assert(dev);
        for (unsigned j = 0; j < 3; j++) {
            unsigned first = 2 * j;
            assert(!(j == 1 ? ba_begin_control(dev, first) : ba_begin(dev, first)));
            uint32_t *start = stream + first * BA_LAUNCH_WORDS;
            assert(!ba_record(dev, &kernel, &args));
            assert(start[8] == 0x600fffffu);
            assert(!ba_record(dev, &kernel, &args));
            assert(start[8] == (!i && j != 1 ? 0x60000174u : 0x600fffffu));
            assert(start[17] == 0x600fffffu);
        }
        ba_close(dev);
    }
    assert(!unsetenv("GGML_AGX_BARRIER") && !unsetenv("GGML_AGX_FULL_BARRIER"));
}

static void check_join(struct ba_kernel kernel, struct ba_args args)
{
    assert(setenv("GGML_AGX_JOIN_CDM", "1", 1) == 0);
    struct ba_device *dev = ba_open(256, 256);
    // The preceding upload test relocated this kernel on another device.
    const uint32_t entry = BA_PROGRAM_VA - USC_BASE;
    memcpy(kernel.usc + kernel.code_patch, &entry, sizeof(entry));
    assert(dev && !ba_upload(dev, &kernel, "kernel1"));
    const struct ba_span packet[] = {{3, 2, 0}, {0, 3, 0}, {5, 2, 0}};
    // Ordered control, a three-launch cached graph, then more control.
    for (unsigned i = 0; i < 3; ++i) {
        assert(!(i == 1 ? ba_begin(dev, 0) : ba_begin_control(dev, packet[i].first)));
        for (unsigned j = 0; j < packet[i].count; ++j) {
            args.groups[0] = 1 + i * 3 + j;
            assert(!ba_record(dev, &kernel, &args));
        }
    }
    uint32_t original[7 * BA_LAUNCH_WORDS];
    memcpy(original, stream, sizeof(original));
    assert(!ba_queue_many(dev, packet, 3) && last_batch == 1 && queued_bytes == (7 * 9 + 2) * 4);
    const size_t first = queued_offset;
    assert(first >= BA_STREAM_VA - TEXT_VA + 256 * BA_LAUNCH_WORDS * 4);
    const uint32_t *joined = stream + (first - (BA_STREAM_VA - TEXT_VA)) / 4;
    assert(!memcmp(joined, stream + 3 * BA_LAUNCH_WORDS, 18 * 4));
    assert(!memcmp(joined + 18, stream, 27 * 4));
    assert(!memcmp(joined + 45, stream + 5 * BA_LAUNCH_WORDS, 20 * 4));
    assert(!memcmp(original, stream, sizeof(original)));
    uint32_t snapshot[7 * 9 + 2];
    memcpy(snapshot, joined, sizeof(snapshot));
    for (unsigned i = 1; i < AGX_FENCE_SLOTS; ++i) {
        assert(!ba_queue_many(dev, packet + 1, 2));
        assert(last_batch == 1 && queued_offset != first && queued_bytes == (5 * 9 + 2) * 4);
    }
    fail_wait = -1;
    assert(ba_queue_many(dev, packet + 1, 2) < 0 && !memcmp(snapshot, joined, sizeof(snapshot)));
    fail_wait = 0;
    assert(!ba_queue_many(dev, packet + 1, 2) && queued_offset == first && !ba_drain(dev));
    assert(!ba_begin(dev, 7));
    for (unsigned j = 0; j < 240; ++j)
        assert(!ba_record(dev, &kernel, &args));
    const struct ba_span large[] = {{3, 2, 0}, {7, 240, 0}};
    assert(!ba_queue_many(dev, large, 2) && last_batch == 2 && !ba_drain(dev));
    ba_close(dev);
    assert(!unsetenv("GGML_AGX_JOIN_CDM"));
}

static void check_wide(struct ba_kernel kernel, struct ba_args args)
{
    struct ba_device *dev = ba_open(256, 8192);
    const uint32_t entry = BA_PROGRAM_VA - USC_BASE;
    memcpy(kernel.usc + kernel.code_patch, &entry, sizeof(entry));
    assert(dev && !ba_upload(dev, &kernel, "kernel1"));
    // 256 spans of two launches: a wait and an add, a layer, a copy and a mark, over and over.
    struct ba_span packet[BA_SPANS_MAX + 1];
    for (unsigned i = 0; i <= BA_SPANS_MAX; ++i) {
        packet[i] = (struct ba_span){2 * i, 2, 0};
        assert(!(i % 3 == 1 ? ba_begin(dev, 2 * i) : ba_begin_control(dev, 2 * i)));
        for (unsigned j = 0; j < 2; ++j) {
            args.groups[0] = 1 + 2 * i + j;
            assert(!ba_record(dev, &kernel, &args));
        }
    }
    // Off: only as many spans as separate commands, and nothing is mapped.
    assert(!wide_maps && ba_queue_many(dev, packet, 4) < 0);
    assert(!ba_queue_many(dev, packet, 3) && last_batch == 3 && !ba_drain(dev));
    const size_t room = ba_wide(dev, 1);
    assert(room == 256 << 10 && wide_maps == 1 && ba_wide(dev, 1) == room && wide_maps == 1);
    for (unsigned round = 0; round < AGX_FENCE_SLOTS + 2; ++round) {
        const unsigned n = BA_SPANS_MAX - round;
        assert(ba_queue_ready(dev) && !ba_queue_many(dev, packet, n) && last_batch == 1);
        assert(queued_bytes == (n * 18 + 2) * 4);
        const size_t at = queued_offset - (BA_STREAM_VA + 0x1000000 - TEXT_VA);
        assert(at % room == 0 && at / room < AGX_FENCE_SLOTS);
        const uint32_t *joined = wide + at / 4;
        // Every launch in order, each span closed by a full barrier, one termination at the end.
        for (unsigned i = 0; i < n; ++i) {
            assert(!memcmp(joined + 18 * i, stream + 2 * i * BA_LAUNCH_WORDS, 18 * 4));
            assert(joined[18 * i + 2] == (1 + 2 * i) * 32 && joined[18 * i + 17] == 0x600fffffu);
        }
        assert(joined[18 * n] == 789);
    }
    // A slot the GPU still uses is neither overwritten nor waited for.
    fail_wait = -1;
    assert(!ba_queue_ready(dev) && ba_queue_many(dev, packet, 5) < 0);
    fail_wait = 0;
    assert(ba_queue_ready(dev) && !ba_drain(dev));
    // Too many spans, or too many bytes for the region, never reach the driver.
    const unsigned before = calls;
    assert(ba_queue_many(dev, packet, BA_SPANS_MAX + 1) < 0);
    assert(!ba_begin(dev, 600));
    for (unsigned j = 0; j < 7300; ++j)
        assert(!ba_record(dev, &kernel, &args));
    const struct ba_span big[] = {{600, 7300, 0}, {0, 2, 0}, {2, 2, 0}, {4, 2, 0}};
    assert(ba_queue_many(dev, big, 4) < 0 && calls == before);
    // One long graph alone needs no copy, as before.
    assert(!ba_queue_many(dev, big, 1) && last_batch == 1 && queued_bytes == (7300 * 9 + 2) * 4);
    assert(queued_offset == BA_STREAM_VA - TEXT_VA + 600 * BA_LAUNCH_WORDS * 4 && !ba_drain(dev));
    assert(!ba_wide(dev, 0) && ba_queue_many(dev, packet, 4) < 0 && wide_maps == 1);
    ba_close(dev);
    ctx.chip_unvalidated = 1;
    dev = ba_open(256, 16);
    assert(dev && !ba_wide(dev, 1) && wide_maps == 1);
    ba_close(dev);
    ctx.chip_unvalidated = 0;
}

static void check_elide(struct ba_kernel kernel, struct ba_args args)
{
    assert(setenv("GGML_AGX_BARRIER", "0x174", 1) == 0);
    assert(setenv("GGML_AGX_JOIN_CDM", "1", 1) == 0);
    struct ba_device *dev = ba_open(256, 32);
    const uint32_t entry = BA_PROGRAM_VA - USC_BASE;
    memcpy(kernel.usc + kernel.code_patch, &entry, sizeof(entry));
    assert(dev && !ba_upload(dev, &kernel, "kernel1"));
    // Graph span at slot 0: launch 0 elides barrier (8 words), launch 1 keeps (9), launch 2 keeps (9).
    // Launch 0's trailing word (local_size.z == 1) must not be patched to 0x174; launch 1's 0x600fffff is.
    assert(!ba_begin(dev, 0));
    assert(!ba_record_ex(dev, &kernel, &args, 0) && ba_stream_words(dev) == 8);
    assert(!ba_record_ex(dev, &kernel, &args, 1) && ba_stream_words(dev) == 17);
    assert(!ba_record_ex(dev, &kernel, &args, 1) && ba_stream_words(dev) == 26);
    assert(stream[7] == 1 && stream[16] == 0x60000174u && stream[25] == 0x600fffffu && stream[26] == 789);
    // Control span at slot 4 must ignore keep_barrier=0 and keep full 0x600fffff.
    assert(!ba_begin_control(dev, 4));
    assert(!ba_record_ex(dev, &kernel, &args, 0) && ba_stream_words(dev) == 9);
    assert(stream[4 * BA_LAUNCH_WORDS + 8] == 0x600fffffu);
    // Invalid words > count * BA_DISPATCH_WORDS is rejected.
    const struct ba_span bad_span = {0, 3, 28};
    assert(ba_queue_many(dev, &bad_span, 1) < 0);
    // Joined packet: control (9w) + elided graph (26w) + control (9w) + end (2w) = 46w.
    const struct ba_span packet[] = {{4, 1, 9}, {0, 3, 26}, {4, 1, 9}};
    assert(!ba_queue_many(dev, packet, 3) && last_batch == 1 && queued_bytes == (9 + 26 + 9 + 2) * 4);
    assert(!ba_drain(dev));
    ba_close(dev);
    assert(!unsetenv("GGML_AGX_BARRIER") && !unsetenv("GGML_AGX_JOIN_CDM"));
}

static void check_unvalidated(struct ba_kernel kernel, struct ba_args args)
{
    assert(setenv("GGML_AGX_BARRIER", "0x174", 1) == 0);
    assert(setenv("GGML_AGX_JOIN_CDM", "1", 1) == 0);
    ctx.chip_unvalidated = 1;
    struct ba_device *dev = ba_open(256, 16);
    assert(dev && ba_unvalidated(dev));
    const uint32_t entry = BA_PROGRAM_VA - USC_BASE;
    memcpy(kernel.usc + kernel.code_patch, &entry, sizeof(entry));
    assert(!ba_upload(dev, &kernel, "kernel1"));
    assert(!ba_begin(dev, 0));
    assert(ba_record_ex(dev, &kernel, &args, 0) < 0);
    assert(!ba_record(dev, &kernel, &args));
    assert(!ba_record(dev, &kernel, &args));
    // Full barrier must stay intact even though GGML_AGX_BARRIER=0x174 is set.
    assert(stream[8] == 0x600fffffu && stream[17] == 0x600fffffu);
    assert(!ba_begin(dev, 2) && !ba_record(dev, &kernel, &args));
    const struct ba_span packet[] = {{0, 2, 0}, {2, 1, 0}};
    // Stream joining must stay disabled even though GGML_AGX_JOIN_CDM=1 is set.
    assert(!ba_queue_many(dev, packet, 2) && last_batch == 2);
    assert(!ba_drain(dev));
    ba_close(dev);
    ctx.chip_unvalidated = 0;
    assert(!unsetenv("GGML_AGX_BARRIER") && !unsetenv("GGML_AGX_JOIN_CDM"));
}

int main(void)
{
    check_policies();
    assert(!unsetenv("GGML_AGX_BARRIER") && !unsetenv("GGML_AGX_FULL_BARRIER"));
    assert(!unsetenv("GGML_AGX_JOIN_CDM"));
    assert(!ba_open(0, 1) && !ba_open(1, 65537));
    target.magic = 0x1400ab01u;
    assert(ba_open(256, 2) == NULL);
    target.magic = BA_MAGIC;
    struct ba_device *dev = ba_open(256, 2);
    assert(dev && ba_run(dev) < 0);
    assert(!ba_prepare_scratch(dev) && !ba_prepare_scratch(dev) && scratches == 1);
    uint32_t handle;
    assert(!ba_alloc(dev, BA_BUFFERS_VA + 1, 100, &handle));
    void *ptr = ba_alloc(dev, BA_BUFFERS_VA, 100, &handle);
    assert(ptr && handle == 17);

    struct ba_kernel kernel = {.magic = BA_MAGIC,
                               .code_size = 8,
                               .mask = 1,
                               .code_patch = 18,
                               .launch_words = 9,
                               .launch = {123, BA_GRID_VA - USC_BASE, 0, 0, 0, 32, 1, 1, 0x600fffffu},
                               .end_words = {789, 0}};
    uint32_t entry = BA_PROGRAM_VA - USC_BASE;
    memcpy(kernel.usc + kernel.code_patch, &entry, 4);
    assert(ba_upload(dev, &kernel, NULL) < 0);
    assert(!ba_upload(dev, &kernel, "kernel1"));
    assert(!ba_upload(dev, &kernel, "kernel2"));
    assert(!memcmp(code, "kernel1", 8) && !memcmp(code + 128, "kernel2", 8));
    struct ba_args a = {.buffers = {BA_BUFFERS_VA}, .groups = {7, 1, 2}};
    assert(!ba_record(dev, &kernel, &a));
    assert(stream[2] == 224 && stream[4] == 2 && stream[9] == 789);
    a.buffers[0] = 0;
    assert(ba_record(dev, &kernel, &a) < 0 && stream[9] == 789);
    a.buffers[0] = BA_BUFFERS_VA;
    a.groups[0] = UINT32_MAX;
    assert(ba_record(dev, &kernel, &a) < 0 && stream[9] == 789);
    a.groups[0] = 13;
    assert(!ba_record(dev, &kernel, &a));
    assert(ba_record(dev, &kernel, &a) < 0);
    // Recording the consumer must not weaken the producer's barrier.
    assert(stream[8] == 0x600fffffu && stream[17] == 0x600fffffu);
    assert(stream[10] == stream[1] + BA_USC_BYTES && stream[11] == 416 && stream[18] == 789);
    assert(!memcmp(args + 256, &a, sizeof(a)));
    for (unsigned j = 0; j < 2; j++) {
        uint64_t addr;
        memcpy(&addr, grid + BA_USC_BYTES + 8 * j, 8);
        assert(addr == UINT64_C(256) << 24);
    }
    uint32_t patched;
    memcpy(&patched, grid + BA_USC_BYTES + kernel.code_patch, 4);
    assert(patched == entry + 128);
    assert(!ba_run(dev) && !ba_run(dev) && submits == 2 && submitted_bytes == 80);
    ba_reset(dev);
    assert(ba_run(dev) < 0 && submits == 2);
    assert(ba_begin(dev, 2) && ba_queue(dev, 0, 0) && ba_queue(dev, 1, 2));
    assert(!ba_begin(dev, 0) && !ba_record(dev, &kernel, &a));
    assert(!ba_queue(dev, 0, 1));
    assert(!ba_begin(dev, 1) && !ba_record(dev, &kernel, &a));
    assert(stream[9] == 789 && stream[BA_LAUNCH_WORDS + 9] == 789);
    assert(!ba_queue(dev, 1, 1));
    assert(queued_offset == BA_STREAM_VA - TEXT_VA + BA_LAUNCH_WORDS * 4 && queued_bytes == 44);
    for (unsigned i = 2; i < AGX_FENCE_SLOTS; i++)
        assert(!ba_queue(dev, i % 2, 1));
    fail_wait = -1;
    assert(ba_queue(dev, 0, 1) < 0 && ba_drain(dev) < 0 && ba_busy(dev));
    uint32_t quarantined;
    void *q = ba_alloc_shared(dev, PAGE_BYTES, &quarantined);
    assert(q && ba_free(dev, q, BA_STAGING_VA, PAGE_BYTES, quarantined) < 0);
    assert(ba_busy(dev) && !releases);
    fail_wait = 0;
    assert(!ba_queue(dev, 0, 1) && !ba_drain(dev) && !ba_busy(dev));
    const struct ba_span spans[] = {{0, 1, 0}, {1, 1, 0}, {1, 2, 0}};
    const unsigned before = calls;
    assert(ba_queue_many(dev, NULL, 1) && ba_queue_many(dev, spans, 0));
    assert(ba_queue_many(dev, spans, 3) && ba_queue_many(dev, spans, BA_BATCH_MAX + 1));
    ctx.max_commands = 1;
    assert(ba_batch_limit(dev) == 1 && ba_queue_many(dev, spans, 2) && calls == before);
    ctx.max_commands = AGX_MAX_COMMANDS;
    assert(ba_batch_limit(dev) == BA_BATCH_MAX && !ba_queue_many(dev, spans, 2));
    assert(calls == before + 1 && last_batch == 2 && queued_bytes == 44);
    assert(queued_offset == BA_STREAM_VA - TEXT_VA + BA_LAUNCH_WORDS * 4 && !ba_drain(dev));
    assert(!ba_free(dev, ptr, BA_BUFFERS_VA, 100, handle) && releases == 1);
    assert(!ba_alloc_shared(dev, 1, &handle));
    assert(!ba_alloc_shared(dev, BA_BUFFERS_VA - BA_STAGING_VA + PAGE_BYTES, &handle));
    ptr = ba_alloc_shared(dev, PAGE_BYTES, &handle);
    assert(ptr && ptr != MAP_FAILED && handle == 19);
    assert(!ba_free(dev, ptr, BA_STAGING_VA, PAGE_BYTES, handle) && releases == 2);
    ba_close(dev);
    check_masks(kernel, a);
    check_join(kernel, a);
    check_wide(kernel, a);
    check_elide(kernel, a);
    check_unvalidated(kernel, a);
    check_extra(kernel);
    puts("PASS native ggml command encoding, replay, reset and buffer lifecycle (mock GPU)");
    return 0;
}
#endif
