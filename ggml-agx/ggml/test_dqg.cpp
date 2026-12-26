// SPDX-License-Identifier: MIT
// Offline check of the decode-once dense kernels (dqg.comp). The kernel text of dqg_body.glsl runs in
// the CPU lane emulator (dqg_emu.h), with the dispatches dqg-plan.h plans, against arithmetic written
// here without the kernels (dqg_check.h).
//
//   test_dqg
//       Synthetic Q4_K and Q8_0 weights, small shapes, every element:
//       - a decoded slab is the stock dequantizer's FP32 number rounded to FP16, word for word, in
//         the slab layout (and, with the one-step rounding of dqg_emu.h, the exact number rounded);
//       - the converted activations are the FP32 ones rounded to FP16, in the layout of the pairs;
//       - every result of every plan is the model sum of dqg_check.h bit for bit: slab and fused,
//         both tiles, one dispatch or many, any chunk of columns, either grid order, FP16 pairs or
//         FP32 activations, workgroups in any order, the scratch poisoned before every store;
//       - a one-hot column returns the FP16 weight exactly, for every K;
//       - every result is stored once to start it and once per 256-wide block, and nothing else is;
//       - the results match the double-precision product of the stock weights within the bound of
//         FP16 operands.
//   test_dqg --weights FILE --offset BYTES --type q4_k|q8_0 --src-k K --src-n N [--k K] [--strips S]
//            [--batches 64,128,184,512] [--seed 1] [--label TEXT]
//       Stock tensor data read from FILE (a GGUF): the first K weights of every row. All weights:
//       what rounding to FP16 does to them. S random strips of 32 rows (default 6): the fused and
//       the slab plan of each batch with either tile in the emulator, against the model sum bit for
//       bit and against the FP32 reference (the stock dequantizer's FP32 weights, FP32 activations,
//       sums in double).
//
// Build with -ffp-contract=off: the emulator must not fuse what the kernel does not.
#include "dqg_check.h"
#include <chrono>

using namespace dqg_check;
using dqg_plan::Options;
using dqg_plan::Plan;
using dqg_plan::Request;

namespace {
bool same_bits(const std::vector<float> &a, const std::vector<float> &b, size_t count)
{
    return !memcmp(a.data(), b.data(), count * sizeof(float));
}
// The model sums of every row with the first `cols` columns.
std::vector<float> model(const std::vector<uint16_t> &w16, const std::vector<uint16_t> &x16, u32 k, u32 n, u32 cols)
{
    std::vector<float> out(size_t(cols) * n);
    for (u32 c = 0; c < cols; ++c)
        for (u32 r = 0; r < n; ++r)
            out[size_t(c) * n + r] = model_dot(&w16[size_t(r) * k], &x16[size_t(c) * k], k);
    return out;
}
// Each result of the first `taken` columns stored `stores` times, no other result at all, and the
// columns past them still as they were armed.
bool check_stores(const Run &run, u32 taken, u32 stores, const char *what)
{
    const u32 n = run.w->n;
    for (size_t i = 0; i < run.written.size(); ++i) {
        const u32 want = i < size_t(taken) * n ? stores : 0;
        if (run.written[i] != want || (!want && !std::isnan(run.y[i]))) {
            printf("  %s: element (row %zu, column %zu) stored %u times, expected %u\n", what, i % n, i / n,
                   run.written[i], want);
            return false;
        }
    }
    return true;
}
struct Variant {
    const char *name;
    Options o;
};
// Plans that cut the same product in other ways, with passes of `tile` columns. `k` sizes the scratch
// of the tight ones.
std::vector<Variant> variants(u32 k, u32 tile)
{
    std::vector<Variant> out;
    const auto add = [&](const char *name, bool slab) -> Options & {
        out.push_back({name, Options()});
        out.back().o.slab = slab;
        out.back().o.tile = tile;
        return out.back().o;
    };
    add("fused", false);
    add("fused, one strip a dispatch", false).strips = 1;
    add("fused, two strips a dispatch", false).strips = 2;
    add("fused, one pass a chunk", false).chunk = tile;
    {
        Options &o = add("fused, 64 columns a chunk, three strips", false);
        o.chunk = 64;
        o.strips = 3;
    }
    // Room for the pairs of one pass and for one strip, and nothing more.
    add("fused, the smallest scratch", false).scratch = size_t(k) * 2 * tile + dqg_plan::strip_bytes;
    add("slab", true);
    add("slab, row tiles along X", true).order = 0;
    add("slab, two blocks a slab", true).slab_blocks = 2;
    add("slab, 32 rows a slab", true).slab_rows = 32;
    {
        Options &o = add("slab, three blocks and 64 rows a slab, one pass a chunk", true);
        o.slab_blocks = 3;
        o.slab_rows = 64;
        o.chunk = tile;
    }
    add("slab, the smallest scratch", true).scratch = size_t(k) * 4 * tile + dqg_plan::strip_bytes;
    // The kernel that reads FP32 activations has the 32-column tile only.
    if (tile == 32) {
        add("slab, FP32 activations", true).x32 = true;
        Options &o = add("slab, FP32 activations, row tiles along X, 64 rows a slab", true);
        o.x32 = true;
        o.order = 0;
        o.slab_rows = 64;
    }
    return out;
}

// One shape, every element.
bool synthetic_shape(int fmt, u32 k, u32 n)
{
    char what[64];
    snprintf(what, sizeof what, "%s k=%u n=%u", mmr_check::format_name(fmt), k, n);
    mmr_check::checking() = what;
    // Of 116 columns the 16-column tile takes 112 and the 32-column tile 96; the rest are left.
    const u32 blocks = k / 256, cols = 116, most = 112;
    bool ok = true;

    // Decode. Blocks whose weights overflow FP16 are among these: they must come out as infinities.
    {
        const Matrix wild = mmr_check::synthetic(fmt, k, n);
        Options o;
        o.slab = true;
        o.slab_blocks = blocks;
        const Plan plan = dqg_plan::plan({fmt, k, n, 32, wild.data.size()}, o);
        MMR_CHECK(plan.launches.size() == 3 && plan.launches[1].kernel == dqg_plan::DECODE);
        const dqg_plan::Launch &decode = plan.launches[1];
        MMR_CHECK(decode.buffers[1].size == uint64_t(n) * k * 2);
        size_t differ = 0, infinite = 0;
        for (int single = 0; single < 2; ++single) {
            std::vector<u32> scratch(plan.scratch / 4, 0);
            Memory m;
            m.weights = wild.data.data(), m.weight_bytes = wild.data.size();
            m.scratch = reinterpret_cast<uint8_t *>(scratch.data()), m.scratch_bytes = plan.scratch;
            m.poison = true;
            dqg_emu::single_rounding = single;
            emulate(decode, fmt, m);
            dqg_emu::single_rounding = false;
            const std::vector<uint16_t> w16 = weights16(wild, single);
            const std::vector<u32> want = slab_of(w16.data(), n, k);
            const u32 *got = scratch.data() + decode.buffers[1].offset / 4;
            for (size_t i = 0; i < want.size(); ++i)
                if (got[i] != want[i]) {
                    printf("  %s decode (%s rounding): slab word %zu is %08x, expected %08x\n", what,
                           single ? "one-step" : "FP32 then FP16", i, got[i], want[i]);
                    return false;
                }
            if (single) {
                const std::vector<uint16_t> twice = weights16(wild, false);
                for (size_t i = 0; i < w16.size(); ++i) {
                    differ += w16[i] != twice[i];
                    infinite += (w16[i] & 0x7fff) == 0x7c00;
                }
            }
        }
        printf("%-18s decode: %zu weights word for word in both roundings (%zu differ between the two, %zu "
               "overflow to infinity)\n", what, size_t(n) * k, differ, infinite);
        MMR_CHECK(fmt != 8 || !differ);
    }

    const Matrix w = synthetic(fmt, k, n);
    const std::vector<uint16_t> w16 = weights16(w);
    const std::vector<float> x = mmr_check::activations(cols, k);
    const std::vector<uint16_t> x16 = halves(x);
    for (uint16_t h : w16)
        MMR_CHECK((h & 0x7c00) != 0x7c00);

    // Conversion: the pairs of the columns a plan of the 16-column tile takes.
    {
        Options o;
        o.tile = 16;
        const Plan plan = dqg_plan::plan({fmt, k, n, cols, w.data.size()}, o);
        MMR_CHECK(plan.cols == most && plan.tile == 16 && plan.launches[0].kernel == dqg_plan::XH);
        std::vector<u32> scratch(plan.scratch / 4, 0);
        Memory m;
        m.x = x.data(), m.x_bytes = x.size() * 4;
        m.scratch = reinterpret_cast<uint8_t *>(scratch.data()), m.scratch_bytes = plan.scratch;
        m.poison = true;
        emulate(plan.launches[0], fmt, m);
        const std::vector<u32> want = pairs_of(x16.data(), most, k);
        for (size_t i = 0; i < want.size(); ++i)
            if (scratch[i] != want[i]) {
                printf("  %s conversion: pair word %zu is %08x, expected %08x\n", what, i, scratch[i], want[i]);
                return false;
            }
    }

    // Every plan against the model sum, bit for bit.
    const std::vector<float> want = model(w16, x16, k, n, most);
    Error error;
    {
        std::vector<double> row(k);
        for (u32 r = 0; r < n; ++r) {
            mmr_check::dequantize(w, r, row.data(), nullptr);
            for (u32 c = 0; c < most; ++c) {
                double sum = 0;
                for (u32 i = 0; i < k; ++i)
                    sum += row[i] * x[size_t(c) * k + i];
                error.add(want[size_t(c) * n + r], sum);
            }
        }
    }
    size_t plans = 0, dispatches = 0;
    for (u32 tile : {16u, 32u}) {
        const u32 taken = cols - cols % tile;
        const size_t count = size_t(taken) * n;
        for (const Variant &v : variants(k, tile)) {
            const Plan plan = dqg_plan::plan({fmt, k, n, cols, w.data.size()}, v.o);
            MMR_CHECK(!plan.launches.empty() && plan.cols == taken && plan.tile == tile &&
                      plan.scratch <= v.o.scratch);
            for (uint64_t shuffle : {uint64_t(0), uint64_t(plans + 1)}) {
                Run run(w, cols);
                run.go(plan, x, true, shuffle);
                const bool bits = same_bits(run.y, want, count);
                if (!bits || !check_stores(run, taken, 1 + blocks, v.name)) {
                    printf("  %s %s (%s): %s\n", what, v.name, plan.text.c_str(),
                           bits ? "stores are wrong" : "results differ from the model sum");
                    ok = false;
                }
            }
            ++plans;
            dispatches += plan.launches.size();
        }
        // The matrix as FP16 beforehand: the multiply of the fused kernel alone.
        {
            const std::vector<u32> matrix = slab_of(w16.data(), n, k);
            for (u32 strips : {0u, 1u}) {
                Options o;
                o.tile = tile;
                o.strips = strips;
                const Plan plan = dqg_plan::plan({dqg_plan::F16, k, n, cols, matrix.size() * 4}, o);
                MMR_CHECK(!plan.launches.empty() && plan.cols == taken && plan.tile == tile);
                Run run(w, cols);
                run.go(plan, x, reinterpret_cast<const uint8_t *>(matrix.data()), matrix.size() * 4);
                if (!same_bits(run.y, want, count) ||
                    !check_stores(run, taken, 1 + blocks, dqg_plan::name(dqg_plan::FUSED, dqg_plan::F16, tile))) {
                    printf("  %s FP16 matrix (%s): results differ from the model sum\n", what, plan.text.c_str());
                    ok = false;
                }
                ++plans;
            }
        }
        // A fused dispatch cut along K by hand: the second part continues the sums of the first, with
        // the pairs from its first block on.
        if (blocks > 1) {
            Options o;
            o.tile = tile;
            Plan plan = dqg_plan::plan({fmt, k, n, cols, w.data.size()}, o);
            MMR_CHECK(plan.launches.size() == 2 && plan.launches[1].kernel == dqg_plan::FUSED);
            dqg_plan::Launch head = plan.launches[1], tail = head;
            head.push.blocks = 1;
            tail.push.blocks = blocks - 1;
            tail.push.wblk = 1;
            tail.push.first = 0;
            tail.buffers[1].offset += 1024;
            tail.buffers[1].size -= 1024;
            plan.launches = {plan.launches[0], head, tail};
            Run run(w, cols);
            run.go(plan, x);
            if (!same_bits(run.y, want, count) || !check_stores(run, taken, 1 + blocks, "fused, cut along K")) {
                printf("  %s fused, cut along K (%u columns a pass): results differ from the model sum\n", what, tile);
                ok = false;
            }
            ++plans;
        }
    }
    // One-hot columns: column c holds a one at K c, so result (r, c) is weight (r, c) as the slab
    // holds it. Every K of the matrix, through every lane and slot, in the fused and the slab plan
    // of either tile.
    {
        std::vector<float> hot(size_t(k) * k, 0.0f);
        for (u32 c = 0; c < k; ++c)
            hot[size_t(c) * k + c] = 1.0f;
        for (u32 tile : {16u, 32u})
            for (bool slab : {false, true}) {
                Options o;
                o.slab = slab;
                o.tile = tile;
                const Plan plan = dqg_plan::plan({fmt, k, n, k, w.data.size()}, o);
                MMR_CHECK(plan.cols == k && plan.tile == tile);
                Run run(w, k);
                run.go(plan, hot);
                for (u32 c = 0; c < k && ok; ++c)
                    for (u32 r = 0; r < n; ++r)
                        if (!(run.y[size_t(c) * n + r] == value(w16[size_t(r) * k + c]))) {
                            printf("  %s %s, %u columns a pass: weight (row %u, position %u) came back as %a, the "
                                   "slab holds %a\n", what, slab ? "slab" : "fused", tile, r, c,
                                   run.y[size_t(c) * n + r], value(w16[size_t(r) * k + c]));
                            ok = false;
                            break;
                        }
                ++plans;
            }
    }
    const double limit = 2e-3;
    ok = ok && !error.bad && error.rel() <= limit;
    printf("%-18s %zu plans (%zu dispatches) bit-equal to the model sum, every K exact, stores counted; "
           "rel L2 to the double product %.2e (limit %.0e): %s\n", what, plans, dispatches, error.rel(), limit,
           ok ? "PASS" : "FAIL");
    return ok;
}

// What dqg-plan.h plans for the shapes of Muse: the scratch stays inside its bound, and a plan
// covers whole passes of its tile with every row once.
bool plan_shapes()
{
    struct Shape {
        int fmt;
        u32 k, n;
    };
    bool ok = true;
    for (const Shape &s : {Shape{4, 6656, 19968}, Shape{4, 19968, 6656}, Shape{8, 6656, 4096}, Shape{8, 6656, 6144},
                           Shape{8, 4096, 6656}, Shape{8, 6656, 19968}, Shape{8, 19968, 6656}})
        for (u32 cols : {32u, 64u, 128u, 184u, 512u, 2048u})
            for (u32 tile : {16u, 32u})
                for (bool slab : {false, true})
                    for (u32 mb : {8u, 4u, 2u}) {
                        Options o;
                        o.slab = slab;
                        o.tile = tile;
                        o.scratch = size_t(mb) << 20;
                        const size_t bytes = size_t(s.k) / (s.fmt == 4 ? 256 : 32) * (s.fmt == 4 ? 144 : 34) * s.n;
                        const Plan plan = dqg_plan::plan({s.fmt, s.k, s.n, cols, bytes}, o);
                        char what[112];
                        snprintf(what, sizeof what, "plan %s k=%u n=%u cols=%u 32x%u %s %u MiB",
                                 mmr_check::format_name(s.fmt), s.k, s.n, cols, tile, slab ? "slab" : "fused", mb);
                        mmr_check::checking() = what;
                        if (plan.launches.empty()) {
                            // The pairs of one pass and one strip must fit, or there is no plan.
                            MMR_CHECK(size_t(s.k) * 2 * tile * (slab ? 2 : 1) + dqg_plan::strip_bytes > o.scratch);
                            continue;
                        }
                        MMR_CHECK(plan.cols == cols - cols % tile && plan.tile == tile && plan.scratch <= o.scratch);
                        // Rows of each pass of columns that the dispatches cover, per 256-wide block in the
                        // slab mode.
                        std::vector<u32> covered(size_t(plan.cols / tile) * (s.n / 32), 0);
                        const dqg_plan::Launch *decode = nullptr;
                        for (const dqg_plan::Launch &l : plan.launches) {
                            MMR_CHECK(l.work <= (size_t(8) << 30));
                            for (const dqg_plan::Binding &b : l.buffers)
                                MMR_CHECK(b.base != dqg_plan::SCRATCH || b.offset + b.size <= plan.scratch);
                            if (l.kernel == dqg_plan::DECODE)
                                decode = &l;
                            if (l.kernel != dqg_plan::FUSED && l.kernel != dqg_plan::MULTIPLY)
                                continue;
                            MMR_CHECK(l.tile == tile && l.push.cols % tile == 0);
                            const uint64_t at = l.buffers[2].offset / 4;
                            const u32 first = u32(at / s.n) / tile, strip = u32(at % s.n) / 32;
                            MMR_CHECK(u32(at / s.n) % tile == 0);
                            const u32 strips = l.kernel == dqg_plan::FUSED ? l.groups[0] : l.groups[l.push.swap ? 1 : 0];
                            // The first 256-wide block of the dispatch: a fused one starts every sum, a
                            // slab multiply goes on where the pairs it is bound to start, with the slab
                            // the dispatch before it decoded from the same rows and blocks.
                            u32 block = 0;
                            if (l.kernel == dqg_plan::FUSED)
                                MMR_CHECK(l.push.first == 1 && l.push.blocks == s.k / 256 && l.push.wrow == strip * 32);
                            else {
                                block = u32(l.buffers[1].offset / 1024);
                                MMR_CHECK(l.groups[l.push.swap ? 0 : 1] == l.push.cols / tile);
                                MMR_CHECK(l.push.first == (block == 0) && decode == &l - 1 &&
                                          decode->push.wrow == strip * 32 && decode->push.wblk == block &&
                                          decode->push.blocks == l.push.blocks && decode->groups[0] == strips &&
                                          decode->buffers[1].offset == l.buffers[0].offset &&
                                          decode->buffers[1].size == l.buffers[0].size);
                            }
                            for (u32 g = 0; g < l.push.cols / tile; ++g)
                                for (u32 t = 0; t < strips; ++t) {
                                    u32 &blocks = covered[size_t(first + g) * (s.n / 32) + strip + t];
                                    MMR_CHECK(blocks == block);
                                    blocks += l.push.blocks;
                                }
                        }
                        for (u32 count : covered)
                            MMR_CHECK(count == s.k / 256);
                    }
    mmr_check::checking().clear();
    puts("plans of the Muse shapes, 32 to 2048 columns, both tiles, 2 to 8 MiB of scratch: inside the scratch, "
         "every row and K block of every column once and in order: PASS");
    return ok;
}

// GGML_AGX_DEQUANT_GEMM, as its description in dqg-plan.h reads.
bool settings()
{
    struct Case {
        const char *text;
        bool understood, on, slab, q4k, q8;
        u32 min_cols, min_rows, mib, strips, chunk, slab_blocks, slab_rows;
        int order;
        bool x32 = false;
        u32 tile = 32;
        bool all = false;
    };
    const Case cases[] = {
        // text, understood, on, slab, Q4_K, Q8_0, columns, rows, MiB, strips, chunk, kslab, srows, order
        {nullptr, true, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"", true, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"0", true, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1", true, true, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"64", true, true, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"2", true, true, false, true, true, 2, 4096, 8, 0, 128, 0, 0, 1},
        {"96,slab", true, true, true, true, true, 96, 4096, 8, 0, 128, 0, 0, 1},
        {"1,min=40", true, true, false, true, true, 40, 4096, 8, 0, 128, 0, 0, 1},
        {"slab", true, true, true, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,slab,fused", true, true, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"slab,kslab=2,srows=64,noswap", true, true, true, true, true, 64, 4096, 8, 0, 128, 2, 64, 0},
        {"slab,noswap,swap", true, true, true, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,mb=2,strips=64,chunk=256,rows=32", true, true, false, true, true, 64, 32, 2, 64, 256, 0, 0, 1},
        {"1,mb=1", true, true, false, true, true, 64, 4096, 1, 0, 128, 0, 0, 1},
        {"q8", true, true, false, false, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"128,q4k", true, true, false, true, false, 128, 4096, 8, 0, 128, 0, 0, 1},
        {"q4k,q8", true, true, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,,slab", true, true, true, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"slab,x32,noswap", true, true, true, true, true, 64, 4096, 8, 0, 128, 0, 0, 0, true},
        {"1,chunk=16", true, true, false, true, true, 64, 4096, 8, 0, 16, 0, 0, 1},
        {"1,tile=32x32", true, true, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1, false, 32},
        {"1,tile=32x16", true, true, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1, false, 16},
        {"slab,tile=32x32,tile=32x16", true, true, true, true, true, 64, 4096, 8, 0, 128, 0, 0, 1, false, 16},
        {"tile=32x32", true, true, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1, false, 32},
        // The shape gate is asked unless the setting says otherwise.
        {"auto", true, true, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"auto,slab,128", true, true, true, true, true, 128, 4096, 8, 0, 128, 0, 0, 1},
        {"all", true, true, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1, false, 32, true},
        {"force", true, true, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1, false, 32, true},
        {"1,all", true, true, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1, false, 32, true},
        {"all,tile=32x16,96,q4k", true, true, false, true, false, 96, 4096, 8, 0, 128, 0, 0, 1, false, 16, true},
        {"slab,x32,force", true, true, true, true, true, 64, 4096, 8, 0, 128, 0, 0, 1, true, 32, true},
        // Not understood: off, and the option is named.
        {"1,mb=9", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,mb=0", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,chunk=15", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,tile=16x32", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,tile=32", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,tile", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,srows=31", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"slab,bogus", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,min=", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,min=x", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,min=0", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,rows=12k", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"on", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"-1", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,slab=1", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"1,all=1", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"auto=1", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"ALL", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
        {"all,gate", false, false, false, true, true, 64, 4096, 8, 0, 128, 0, 0, 1},
    };
    for (const Case &c : cases) {
        mmr_check::checking() = std::string("GGML_AGX_DEQUANT_GEMM=") + (c.text ? c.text : "(unset)");
        Options o;
        o.on = !c.on; // parse() must set everything
        std::string bad = "-";
        MMR_CHECK(dqg_plan::parse(c.text, o, &bad) == c.understood);
        MMR_CHECK(o.on == c.on && o.slab == c.slab && o.q4k == c.q4k && o.q8 == c.q8 && o.min_cols == c.min_cols &&
                  o.min_rows == c.min_rows && o.scratch == size_t(c.mib) << 20 && o.strips == c.strips &&
                  o.chunk == c.chunk && o.slab_blocks == c.slab_blocks && o.slab_rows == c.slab_rows &&
                  o.order == c.order && o.x32 == c.x32 && o.tile == c.tile && o.all == c.all);
        // The option that was not understood is the last one of each of these settings.
        if (!c.understood) {
            const std::string text = c.text;
            MMR_CHECK(bad == text.substr(text.rfind(',') + 1));
        } else
            MMR_CHECK(bad == "-");
    }
    // What a setting takes when the gate is not asked: wide batches of tall matrices in whole blocks and
    // strips, of its formats.
    Options o;
    mmr_check::checking() = "what GGML_AGX_DEQUANT_GEMM=all takes";
    MMR_CHECK(dqg_plan::parse("all", o));
    const auto wanted = [&](int fmt, u32 k, u32 n, u32 cols) { return dqg_plan::wanted({fmt, k, n, cols, 0}, o); };
    MMR_CHECK(wanted(4, 6656, 19968, 64) && wanted(8, 6656, 4096, 2048) && !wanted(4, 6656, 19968, 63) &&
              !wanted(8, 6656, 4064, 128) && !wanted(8, 6656, 256, 128) && !wanted(4, 6688, 19968, 128) &&
              !wanted(4, 6656, 19984, 128) && !wanted(16, 6656, 19968, 128) && !wanted(40, 6656, 19968, 128));
    // Matrices the gate leaves, at widths it leaves them at.
    MMR_CHECK(wanted(4, 19968, 6656, 128) && wanted(8, 19968, 6656, 128) && wanted(8, 19968, 6656, 184) &&
              wanted(8, 6912, 6656, 64) && wanted(8, 4096, 6656, 100));
    // No fewer columns than one pass of the tile, whatever the setting's floor.
    MMR_CHECK(dqg_plan::parse("all,8,rows=32,q8,tile=32x16", o) && dqg_plan::tile(o) == 16);
    MMR_CHECK(wanted(8, 256, 32, 16) && !wanted(8, 256, 32, 15) && wanted(8, 256, 32, 33) && !wanted(4, 256, 32, 64));
    MMR_CHECK(dqg_plan::parse("all,8,rows=32,q8", o) && dqg_plan::tile(o) == 32);
    MMR_CHECK(wanted(8, 256, 32, 32) && !wanted(8, 256, 32, 31) && wanted(8, 256, 32, 33) && !wanted(4, 256, 32, 64));
    // The kernel that reads FP32 activations has the 32-column tile only.
    MMR_CHECK(dqg_plan::parse("all,8,rows=32,slab,x32,tile=32x16", o) && dqg_plan::tile(o) == 32 &&
              !wanted(8, 256, 32, 31));

    // The shape gate, which every setting without `all` asks. The table is the one above dqg_plan::gate():
    // where the 32x32 fused kernels were faster than the plan of GGML_AGX_FAST_PREFILL=1 on an M1 Pro, at
    // 64, 128, 184 and 512 columns, and what the gate makes of it (a Q8_0 batch only in full chunks).
    struct Cell {
        int fmt;
        u32 k, n;
        double speedup[4];
        bool taken[4];
    };
    static const u32 widths[4] = {64, 128, 184, 512};
    static const Cell cells[] = {
        {4, 6656, 19968, {1.11, 1.20, 1.11, 1.20}, {true, true, true, true}},
        {4, 19968, 6656, {1.06, 0.76, 1.06, 0.97}, {false, false, false, false}},
        {8, 4096, 6656, {1.06, 1.11, 0.99, 1.08}, {false, true, false, true}},
        {8, 6656, 6144, {0.95, 1.07, 0.96, 1.06}, {false, true, false, true}},
        {8, 6656, 4096, {0.78, 0.81, 0.75, 0.79}, {false, false, false, false}},
    };
    size_t gated = 0, gate_settings = 0;
    for (const char *text : {"1", "auto", "64", "slab", "1,tile=32x16", "1,chunk=64,mb=4"}) {
        ++gate_settings;
        mmr_check::checking() = std::string("the shape gate of GGML_AGX_DEQUANT_GEMM=") + text;
        MMR_CHECK(dqg_plan::parse(text, o) && o.on && !o.all);
        for (const Cell &c : cells)
            for (int i = 0; i < 4; ++i) {
                MMR_CHECK(wanted(c.fmt, c.k, c.n, widths[i]) == c.taken[i]);
                // Nothing that was measured slower is taken.
                MMR_CHECK(!c.taken[i] || c.speedup[i] > 1.0);
                ++gated;
            }
        // Q4_K: at least as tall as wide, from 64 columns.
        MMR_CHECK(wanted(4, 6656, 6656, 64) && !wanted(4, 6656, 6624, 64) && wanted(4, 6656, 9984, 2048) &&
                  !wanted(4, 9984, 6656, 512) && !wanted(4, 6656, 19968, 63) && wanted(4, 6656, 19968, 65) &&
                  wanted(4, 6656, 19968, 100) && wanted(4, 256, 4096, 64) && !wanted(4, 4352, 4096, 64));
        // Q8_0: 6144 rows or more, and a batch that is whole chunks of 128 columns and less than a
        // 32-column pass more.
        MMR_CHECK(wanted(8, 4096, 6144, 128) && !wanted(8, 4096, 6112, 128) && !wanted(8, 4096, 6656, 127) &&
                  wanted(8, 4096, 6656, 159) && !wanted(8, 4096, 6656, 160) && !wanted(8, 4096, 6656, 255) &&
                  wanted(8, 4096, 6656, 256) && wanted(8, 4096, 6656, 287) && !wanted(8, 4096, 6656, 288) &&
                  wanted(8, 4096, 6656, 2048) && wanted(8, 6656, 202048, 512) && !wanted(8, 6656, 202048, 200));
        // Q8_0: a row no longer than 6656, the longest that was timed. The ffn_down of a Q8_0 Muse is
        // left in the whole chunks its ffn_gate is taken in, however many rows the matrix has.
        MMR_CHECK(wanted(8, 6656, 19968, 128) && wanted(8, 6656, 19968, 512) && !wanted(8, 6656, 19968, 184) &&
                  !wanted(8, 19968, 6656, 64) && !wanted(8, 19968, 6656, 128) && !wanted(8, 19968, 6656, 184) &&
                  !wanted(8, 19968, 6656, 512) && !wanted(8, 6912, 6656, 128) && !wanted(8, 6912, 202048, 512) &&
                  !wanted(8, 19968, 19968, 128) && wanted(8, 6656, 6656, 128) && wanted(8, 256, 6144, 128));
        // Other formats have no kernel here, gate or not.
        MMR_CHECK(!wanted(16, 6656, 19968, 128) && !wanted(40, 6656, 19968, 128));
    }
    // The setting's own floors and formats still hold beside the gate.
    mmr_check::checking() = "the shape gate beside the other options";
    MMR_CHECK(dqg_plan::parse("1,min=128", o) && !wanted(4, 6656, 19968, 64) && wanted(4, 6656, 19968, 128));
    MMR_CHECK(dqg_plan::parse("256", o) && !wanted(8, 4096, 6656, 128) && wanted(8, 4096, 6656, 256));
    MMR_CHECK(dqg_plan::parse("1,q8", o) && !wanted(4, 6656, 19968, 128) && wanted(8, 4096, 6656, 128));
    MMR_CHECK(dqg_plan::parse("1,rows=8192", o) && !wanted(8, 4096, 6656, 128) && wanted(4, 6656, 19968, 128));
    MMR_CHECK(dqg_plan::parse("all,min=128", o) && !wanted(4, 19968, 6656, 64) && wanted(4, 19968, 6656, 128) &&
              wanted(8, 6656, 4096, 184));
    mmr_check::checking().clear();
    printf("%zu settings of GGML_AGX_DEQUANT_GEMM: parsed as described, an unknown option turns it off: PASS\n",
           sizeof cases / sizeof *cases);
    printf("the shape gate: the %zu measured cells routed as the timings of an M1 Pro say under each of %zu "
           "settings, nothing measured slower is taken, `all` goes around it: PASS\n", gated / gate_settings,
           gate_settings);
    return true;
}

// The first k weights of every row of a tensor with rows of src_k weights.
bool read_matrix(const char *path, size_t offset, int fmt, u32 src_k, u32 k, u32 n, Matrix &w)
{
    w.fmt = fmt, w.k = k, w.n = n;
    w.data.resize(w.row_bytes() * n);
    Matrix src;
    src.fmt = fmt, src.k = src_k;
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return false;
    }
    for (u32 r = 0; r < n; ++r)
        if (fseeko(f, off_t(offset + r * src.row_bytes()), SEEK_SET) ||
            fread(&w.data[r * w.row_bytes()], 1, w.row_bytes(), f) != w.row_bytes()) {
            fprintf(stderr, "%s: short read at row %u\n", path, r);
            fclose(f);
            return false;
        }
    fclose(f);
    return true;
}

int file_suite(const char *path, size_t offset, int fmt, u32 src_k, u32 k, u32 n, const std::vector<u32> &batches,
               u32 samples, uint64_t seed, const char *label)
{
    Matrix w;
    if (!read_matrix(path, offset, fmt, src_k, k, n, w))
        return 1;
    int failed = 0;
    // Every weight: the FP32 number of the stock dequantizer against its FP16.
    double err2 = 0, ref2 = 0, worst = 0, worst_rel = 0, largest = 0;
    size_t zero = 0, subnormal = 0, overflow = 0, inexact = 0, differ = 0, flushed = 0;
    {
        std::vector<double> exact(k);
        std::vector<float> rounded(k);
        for (u32 r = 0; r < n; ++r) {
            mmr_check::dequantize(w, r, exact.data(), rounded.data());
            for (u32 i = 0; i < k; ++i) {
                const uint16_t h = half(rounded[i]);
                const double v = value(h), e = std::fabs(v - double(rounded[i]));
                overflow += (h & 0x7c00) == 0x7c00;
                zero += rounded[i] == 0;
                subnormal += rounded[i] != 0 && (h & 0x7c00) == 0;
                flushed += rounded[i] != 0 && (h & 0x7fff) == 0;
                inexact += e != 0;
                differ += h != half(exact[i]);
                err2 += e * e;
                ref2 += double(rounded[i]) * rounded[i];
                worst = std::max(worst, e);
                largest = std::max(largest, std::fabs(double(rounded[i])));
                if (rounded[i] != 0 && (h & 0x7c00) != 0)
                    worst_rel = std::max(worst_rel, e / std::fabs(double(rounded[i])));
            }
        }
    }
    const size_t total = size_t(n) * k;
    printf("%s\n", label);
    printf("  weights %zu (K=%u N=%u %s): largest |w| %.4g; FP16 against the FP32 dequantizer: max abs error %.3e, "
           "relative L2 %.3e, max relative error of a normal weight %.3e\n", total, k, n, mmr_check::format_name(fmt),
           largest, worst, std::sqrt(err2 / ref2), worst_rel);
    printf("  weights not exact in FP16 %zu (%.1f%%), zero %zu, FP16 subnormal %zu (%.3f%%), rounded to zero %zu, "
           "overflow %zu; one-step rounding differs in %zu (1 in %.0f)\n", inexact, 100.0 * inexact / total, zero,
           subnormal, 100.0 * subnormal / total, flushed, overflow, differ, differ ? double(total) / differ : 0.0);
    failed += overflow != 0;
    // A sample of strips as a matrix of its own: the first, the last, random ones between.
    mmr_check::rng.seed(seed);
    std::vector<u32> strips = {0, n / 32 - 1};
    while (strips.size() < std::min(samples, n / 32)) {
        const u32 t = u32(mmr_check::rng() % (n / 32));
        if (std::find(strips.begin(), strips.end(), t) == strips.end())
            strips.push_back(t);
    }
    std::sort(strips.begin(), strips.end());
    strips.erase(std::unique(strips.begin(), strips.end()), strips.end());
    Matrix part;
    part.fmt = fmt, part.k = k, part.n = u32(strips.size()) * 32;
    part.data.resize(part.row_bytes() * part.n);
    for (size_t i = 0; i < strips.size(); ++i)
        memcpy(&part.data[i * 32 * part.row_bytes()], w.row(strips[i] * 32), 32 * part.row_bytes());
    const std::vector<uint16_t> w16 = weights16(part);
    std::vector<float> w32(size_t(part.n) * k);
    for (u32 r = 0; r < part.n; ++r)
        mmr_check::dequantize(part, r, nullptr, &w32[size_t(r) * k]);
    for (u32 cols : batches) {
        const auto start = std::chrono::steady_clock::now();
        const std::vector<float> x = mmr_check::activations(cols, k);
        const std::vector<uint16_t> x16 = halves(x);
        const u32 taken = cols - cols % 16; // by the 16-column tile; the 32-column one takes fewer or as many
        const std::vector<float> want = model(w16, x16, k, part.n, taken);
        // The FP32 reference: the dequantizer's FP32 weights and the FP32 activations, summed in double.
        Error error;
        double rel_worst = 0;
        for (u32 c = 0; c < taken; ++c)
            for (u32 r = 0; r < part.n; ++r) {
                double sum = 0, size = 0;
                for (u32 i = 0; i < k; ++i) {
                    const double term = double(w32[size_t(r) * k + i]) * x[size_t(c) * k + i];
                    sum += term;
                    size += term * term;
                }
                const float got = want[size_t(c) * part.n + r];
                error.add(got, sum);
                // Against the size of the sum's terms: a result that cancels is not held to its own size.
                if (size > 0)
                    rel_worst = std::max(rel_worst, std::fabs(got - sum) / std::sqrt(size));
            }
        bool ok = !error.bad && error.rel() <= 2e-3;
        std::string plans;
        for (u32 tile : {16u, 32u})
            for (bool slab : {false, true}) {
                Options o;
                o.slab = slab;
                o.tile = tile;
                const u32 takes = cols - cols % tile;
                const std::string which = "32x" + std::to_string(tile) + (slab ? " slab" : " fused");
                const Plan plan = dqg_plan::plan({fmt, k, part.n, cols, part.data.size()}, o);
                if (plan.launches.empty() || plan.cols != takes) {
                    printf("  no %s plan for %u columns\n", which.c_str(), cols);
                    ok = false;
                    continue;
                }
                Run run(part, cols);
                run.go(plan, x, true, seed + cols);
                const bool bits = same_bits(run.y, want, size_t(takes) * part.n);
                ok = ok && bits && check_stores(run, takes, 1 + k / 256, which.c_str());
                plans += (plans.empty() ? "" : ", ") + which + (bits ? " bit-equal" : " DIFFERS");
            }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        printf("  cols=%-3u (%u taken, %u by 32x32) rows=%u outputs=%zu: %s to the model sum; against the FP32 "
               "reference: relative L2 %.3e, max abs error %.3e (%.3e of the output rms, %.3e of its terms' norm) "
               "(limit 2e-3) %s  [%.1f s]\n", cols, taken, cols - cols % 32, part.n, error.outputs, plans.c_str(),
               error.rel(), error.worst, error.worst_rel(), rel_worst, ok ? "PASS" : "FAIL", seconds);
        fflush(stdout);
        failed += !ok;
    }
    return failed;
}
} // namespace

int main(int argc, char **argv)
{
    // a * b + c must stay two operations: the product 1 - 2^-26 rounds to 1 unless it is fused.
    volatile float a = 1.0f + 0x1p-13f, b = 1.0f - 0x1p-13f, c = -1.0f;
    const float unfused = a * b + c;
    if (unfused != 0.0f) {
        fprintf(stderr, "test_dqg: built with floating-point contraction; use -ffp-contract=off\n");
        return 2;
    }
    const char *path = nullptr, *type = nullptr, *label = "stock weights";
    size_t offset = 0;
    u32 src_k = 0, src_n = 0, k = 0, samples = 6;
    uint64_t seed = 1;
    std::vector<u32> batches = {64, 128, 184, 512};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!v) {
            fprintf(stderr, "test_dqg: %s needs a value\n", argv[i]);
            return 2;
        }
        ++i;
        if (arg == "--weights")
            path = v;
        else if (arg == "--offset")
            offset = strtoull(v, nullptr, 0);
        else if (arg == "--type")
            type = v;
        else if (arg == "--src-k")
            src_k = u32(strtoul(v, nullptr, 0));
        else if (arg == "--src-n")
            src_n = u32(strtoul(v, nullptr, 0));
        else if (arg == "--k")
            k = u32(strtoul(v, nullptr, 0));
        else if (arg == "--strips")
            samples = u32(strtoul(v, nullptr, 0));
        else if (arg == "--seed")
            seed = strtoull(v, nullptr, 0);
        else if (arg == "--label")
            label = v;
        else if (arg == "--batches") {
            batches.clear();
            for (const char *p = v; *p;) {
                char *end;
                batches.push_back(u32(strtoul(p, &end, 10)));
                p = *end ? end + 1 : end;
            }
        } else {
            fprintf(stderr, "test_dqg: unknown option %s\n", argv[i - 1]);
            return 2;
        }
    }
    int failed = 0;
    if (path) {
        const int fmt = type && !strcmp(type, "q4_k") ? 4 : (type && !strcmp(type, "q8_0") ? 8 : 0);
        k = k ? k : src_k;
        if (!fmt || !src_k || !src_n || k > src_k || k % 256 || src_n % 32 || samples < 2) {
            fprintf(stderr, "test_dqg: need --type q4_k|q8_0, --src-k, --src-n (a multiple of 32) and a K that is a "
                            "multiple of 256\n");
            return 2;
        }
        failed = file_suite(path, offset, fmt, src_k, k, src_n, batches, samples, seed, label);
    } else {
        mmr_check::rng.seed(20261225);
        struct Shape {
            int fmt;
            u32 k, n;
        };
        for (const Shape &s : {Shape{4, 256, 32}, Shape{4, 768, 96}, Shape{4, 512, 160}, Shape{8, 256, 32},
                               Shape{8, 768, 96}, Shape{8, 512, 160}})
            failed += !synthetic_shape(s.fmt, s.k, s.n);
        failed += !plan_shapes();
        failed += !settings();
    }
    printf("%s\n", failed ? "FAILED" : "ALL PASS");
    return failed != 0;
}
