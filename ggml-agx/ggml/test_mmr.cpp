// SPDX-License-Identifier: MIT
// Offline check of the register-fed matmul kernels (mmr.comp). The kernel text of mmr_body.glsl runs
// in the CPU lane emulator (mmr_emu.h) and is compared with products of the dequantized weights.
//
//   test_mmr
//       Synthetic Q4_K, Q8_0 and Q4_0 weights, small shapes, every result element. Identity
//       activations must return the dequantized matrix exactly; random activations must match a
//       double-precision product for 1..20 and 33 columns in both grid orders.
//   test_mmr --weights FILE --offset BYTES --type q4_k|q8_0|q4_0 --src-k K --src-n N [--k K] [--n N]
//            [--up-offset BYTES] [--batches 2,4,8] [--tiles 6] [--seed 1] [--kernel NAME]
//       Stock tensor data read from FILE (a GGUF): the first K weights of the first N rows. A sample
//       of row tiles (the first, the last, random ones) runs against every column group of each batch.
//       --up-offset names a second tensor of the same type and shape (ffn_up beside ffn_gate) and
//       adds the fused gate, up and SwiGLU kernels.
//
// A fused kernel is checked in its three modes: its gate and its up products must be those of the
// plain kernel bit for bit and match the double-precision products like that one, and its output
// must be the element kernel's SwiGLU expression of those two results, bit for bit. On stock weights
// the output must also match SwiGLU of the double-precision products. The synthetic weights are not
// held to that: their scales span thirty binary orders on purpose, one result whose gate sum cancels
// four decimal digits can then carry most of the output's norm, and the L2 error of the output is no
// longer bounded by that of the products. There the output is compared with double-precision SwiGLU
// of the kernel's own two products.
//
// Build with -ffp-contract=off: the emulator must not fuse what the kernel does not.
#include "mmr_check.h"
#include <chrono>

using namespace mmr_check;

static std::vector<u32> all_tiles(const Kernel &kn, const Matrix &w)
{
    std::vector<u32> tiles(w.n / kn.rows);
    for (u32 t = 0; t < tiles.size(); ++t)
        tiles[t] = t;
    return tiles;
}

// The plain kernel a fused one must agree with bit for bit: FP32 operands, the same format, the
// same rows per tile.
static const Kernel &plain_of(const Kernel &kn)
{
    for (const Kernel &other : kernels)
        if (!other.gu && other.fmt == kn.fmt && other.prec == 0 && other.rows == kn.rows)
            return other;
    MMR_CHECK(!"a fused kernel has a plain kernel of its format and rows");
    exit(1);
}

static Run run_tiles(const Kernel &kn, const Matrix &w, u32 cols, bool swap, const std::vector<float> &x,
                     const std::vector<u32> &tiles, const Matrix *up = nullptr, u32 mode = GLU_SWIGLU)
{
    Run run(kn, w, cols, swap, x, up, mode);
    for (u32 t : tiles)
        run.tile(t);
    return run;
}

// One fused dispatch over the given row tiles, in its three modes. e is the error of the SwiGLU
// output: end to end against SwiGLU of the double-precision products, or else against
// double-precision SwiGLU of the kernel's own products (see the top of the file).
static bool check_fused(const Kernel &kn, const Matrix &gate, const Matrix &up, u32 cols, bool swap,
                        const std::vector<float> &x, const std::vector<u32> &tiles, bool end_to_end, Error &e)
{
    const Kernel &plain = plain_of(kn);
    bool ok = true;
    std::vector<float> part[2];
    for (u32 mode : {u32(GLU_GATE), u32(GLU_UP)}) {
        const char *which = mode == GLU_GATE ? "gate" : "up";
        Run fused = run_tiles(kn, gate, cols, swap, x, tiles, &up, mode);
        const Error pe = compare(fused, x, tiles);
        const bool stored = check_written(fused, tiles);
        const Run ref = run_tiles(plain, mode == GLU_GATE ? gate : up, cols, false, x, tiles);
        const bool same = !memcmp(fused.y.data(), ref.y.data(), ref.y.size() * sizeof(float));
        if (!stored || !same || pe.bad || pe.rel() > kn.limit) {
            printf("  %s cols %u swap %d: %s products rel L2 %.3g, %zu not finite, %s %s\n", kn.name, cols, swap,
                   which, pe.rel(), pe.bad, same ? "bit-equal to" : "DIFFER from", plain.name);
            ok = false;
        }
        part[mode - 1] = std::move(fused.y);
    }
    Run run = run_tiles(kn, gate, cols, swap, x, tiles, &up, GLU_SWIGLU);
    // A workgroup past the last column group stores nothing.
    const auto before = mmr_emu::ctx.stores;
    run.group(tiles[0], run.col_groups());
    ok = mmr_emu::ctx.stores == before && check_written(run, tiles) && ok;
    if (end_to_end)
        e = compare(run, x, tiles);
    else {
        e = Error();
        for (size_t i = 0; i < run.y.size(); ++i)
            if (run.written[i])
                e.add(run.y[i], swiglu(part[0][i], part[1][i]));
    }
    if (e.bad || e.rel() > kn.limit) {
        printf("  %s cols %u swap %d: SwiGLU rel L2 %.3g, %zu not finite\n", kn.name, cols, swap, e.rel(), e.bad);
        ok = false;
    }
    for (size_t i = 0; i < run.y.size(); ++i) {
        if (!run.written[i])
            continue;
        const float g = part[0][i], u = part[1][i];
        const float want = (g / (1.0f + std::exp(-g))) * u;
        if (memcmp(&want, &run.y[i], sizeof want)) {
            printf("  %s cols %u swap %d: element %zu is %a, SwiGLU of its gate %a and up %a is %a\n", kn.name, cols,
                   swap, i, run.y[i], g, u, want);
            return false;
        }
    }
    return ok;
}

// One kernel on one synthetic shape, every result element.
static bool synthetic_kernel(const Kernel &kn, const Matrix &w, const Matrix &up)
{
    const auto tiles = all_tiles(kn, w);
    bool ok = true;
    // Every weight of the matrix, through every lane and K slot.
    std::vector<u32> identity(w.k);
    for (u32 i = 0; i < w.k; ++i)
        identity[i] = i;
    for (int swap = 0; swap < 2; ++swap)
        if (kn.gu)
            ok = check_one_hot(kn, w, identity, swap, tiles, &up, GLU_GATE) &&
                 check_one_hot(kn, w, identity, swap, tiles, &up, GLU_UP) && ok;
        else
            ok = check_one_hot(kn, w, identity, swap, tiles) && ok;
    double worst = 0;
    for (u32 cols = 1; cols <= 33 && ok; cols += cols < 20 ? 1 : 13)
        for (int swap = 0; swap < 2 && ok; ++swap) {
            const auto x = activations(cols, w.k);
            if (kn.gu) {
                Error e;
                ok = check_fused(kn, w, up, cols, swap, x, tiles, false, e);
                worst = std::max(worst, e.rel());
                continue;
            }
            Run run(kn, w, cols, swap, x);
            run.all();
            const u32 before = u32(mmr_emu::ctx.stores);
            // A workgroup past the last column group stores nothing.
            run.group(0, run.col_groups());
            ok = mmr_emu::ctx.stores == before && check_written(run, tiles);
            const Error e = compare(run, x, tiles);
            worst = std::max(worst, e.rel());
            if (e.bad || e.rel() > kn.limit) {
                printf("  %s cols %u swap %d: rel L2 %.3g, %zu not finite\n", kn.name, cols, swap, e.rel(), e.bad);
                ok = false;
            }
        }
    printf("%-28s k=%-4u n=%-3u weights exact, 1..20 and 33 columns, worst rel L2 %.2e (limit %.0e)%s: %s\n", kn.name,
           w.k, w.n, worst, kn.limit, kn.gu ? ", gate and up bit-equal to the plain kernel" : "",
           ok ? "PASS" : "FAIL");
    return ok;
}

static int synthetic_suite()
{
    int failed = 0;
    rng.seed(20261224);
    // The kernels timed on silicon keep the weights and activations they had when they were
    // measured: what was added since (kernels, Q4_0, the second matrix of the fused kernels) draws
    // from a generator of its own.
    std::mt19937_64 added(20261225);
    struct Shape {
        int fmt;
        u32 k, n;
    };
    static const Shape shapes[] = {{4, 256, 32},  {4, 768, 96},  {8, 32, 32},   {8, 96, 64},
                                   {8, 352, 96},  {40, 64, 32},  {40, 192, 64}, {40, 448, 96}};
    for (const Shape &s : shapes) {
        if (s.fmt == 40)
            std::swap(rng, added);
        const Matrix w = synthetic(s.fmt, s.k, s.n);
        if (s.fmt == 40)
            std::swap(rng, added);
        std::swap(rng, added);
        const Matrix up = s.fmt == 8 ? Matrix() : synthetic(s.fmt, s.k, s.n);
        std::swap(rng, added);
        for (const Kernel &kn : kernels) {
            if (kn.fmt != s.fmt || s.n % kn.rows)
                continue;
            const bool newer = size_t(&kn - kernels) >= measured_kernels;
            if (newer)
                std::swap(rng, added);
            failed += !synthetic_kernel(kn, w, up);
            if (newer)
                std::swap(rng, added);
        }
    }
    return failed;
}

// The first k weights of the first n rows of a tensor with rows of src_k weights.
static bool read_matrix(const char *path, size_t offset, int fmt, u32 src_k, u32 k, u32 n, Matrix &w)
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

static int file_suite(const char *path, size_t offset, const size_t *up_offset, int fmt, u32 src_k, u32 k, u32 n,
                      const std::vector<u32> &batches, u32 samples, uint64_t seed, const char *only)
{
    Matrix w, up;
    if (!read_matrix(path, offset, fmt, src_k, k, n, w) ||
        (up_offset && !read_matrix(path, *up_offset, fmt, src_k, k, n, up)))
        return 1;
    int failed = 0;
    for (const Kernel &kn : kernels) {
        if (kn.fmt != fmt || n % kn.rows || (only && strcmp(only, kn.name)) || (kn.gu && !up_offset))
            continue;
        rng.seed(seed);
        // The first and the last row tile, and random ones between.
        std::vector<u32> tiles = {0, n / kn.rows - 1};
        while (tiles.size() < std::min(samples, n / kn.rows)) {
            const u32 t = u32(rng() % (n / kn.rows));
            if (std::find(tiles.begin(), tiles.end(), t) == tiles.end())
                tiles.push_back(t);
        }
        std::sort(tiles.begin(), tiles.end());
        tiles.erase(std::unique(tiles.begin(), tiles.end()), tiles.end());
        std::vector<u32> at(13);
        at[0] = 0, at[1] = k - 1;
        for (size_t i = 2; i < at.size(); ++i)
            at[i] = u32(rng() % k);
        const bool exact = kn.gu ? check_one_hot(kn, w, at, false, tiles, &up, GLU_GATE) &&
                                       check_one_hot(kn, w, at, false, tiles, &up, GLU_UP)
                                 : check_one_hot(kn, w, at, false, tiles);
        printf("%-28s k=%-5u n=%-5u %s exact at %zu positions in %zu row tiles: %s\n", kn.name, k, n,
               kn.gu ? "gate and up weights" : "weights", at.size(), tiles.size(), exact ? "PASS" : "FAIL");
        failed += !exact;
        for (u32 cols : batches) {
            const auto start = std::chrono::steady_clock::now();
            const auto x = activations(cols, k);
            Error e;
            bool ok;
            if (kn.gu)
                ok = check_fused(kn, w, up, cols, false, x, tiles, true, e);
            else {
                const Run run = run_tiles(kn, w, cols, false, x, tiles);
                e = compare(run, x, tiles);
                ok = check_written(run, tiles) && !e.bad && e.rel() <= kn.limit;
            }
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            printf("%-28s k=%-5u n=%-5u cols=%-3u row tiles=%zu outputs=%-6zu rel L2 %.3e  worst/rms %.3e  "
                   "(limit %.0e)%s %s  [%.1f s]\n",
                   kn.name, k, n, cols, tiles.size(), e.outputs, e.rel(), e.worst_rel(), kn.limit,
                   kn.gu ? (ok ? "  gate, up bit-equal to plain" : "") : "", ok ? "PASS" : "FAIL", seconds);
            fflush(stdout);
            failed += !ok;
        }
    }
    return failed;
}

int main(int argc, char **argv)
{
    // a * b + c must stay two operations: the product 1 - 2^-26 rounds to 1 unless it is fused.
    volatile float a = 1.0f + 0x1p-13f, b = 1.0f - 0x1p-13f, c = -1.0f;
    const float unfused = a * b + c;
    if (unfused != 0.0f) {
        fprintf(stderr, "test_mmr: built with floating-point contraction; use -ffp-contract=off\n");
        return 2;
    }
    const char *path = nullptr, *type = nullptr, *only = nullptr;
    size_t offset = 0, up_offset = 0;
    bool has_up = false;
    u32 src_k = 0, src_n = 0, k = 0, n = 0, samples = 6;
    uint64_t seed = 1;
    std::vector<u32> batches = {2, 4, 8, 16, 64, 184, 512};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const char *value = i + 1 < argc ? argv[i + 1] : nullptr;
        if (!value) {
            fprintf(stderr, "test_mmr: %s needs a value\n", argv[i]);
            return 2;
        }
        ++i;
        if (arg == "--weights")
            path = value;
        else if (arg == "--offset")
            offset = strtoull(value, nullptr, 0);
        else if (arg == "--up-offset")
            up_offset = strtoull(value, nullptr, 0), has_up = true;
        else if (arg == "--type")
            type = value;
        else if (arg == "--src-k")
            src_k = u32(strtoul(value, nullptr, 0));
        else if (arg == "--src-n")
            src_n = u32(strtoul(value, nullptr, 0));
        else if (arg == "--k")
            k = u32(strtoul(value, nullptr, 0));
        else if (arg == "--n")
            n = u32(strtoul(value, nullptr, 0));
        else if (arg == "--tiles")
            samples = u32(strtoul(value, nullptr, 0));
        else if (arg == "--seed")
            seed = strtoull(value, nullptr, 0);
        else if (arg == "--kernel")
            only = value;
        else if (arg == "--batches") {
            batches.clear();
            for (const char *p = value; *p;) {
                char *end;
                batches.push_back(u32(strtoul(p, &end, 10)));
                p = *end ? end + 1 : end;
            }
        } else {
            fprintf(stderr, "test_mmr: unknown option %s\n", argv[i - 1]);
            return 2;
        }
    }
    int failed;
    if (path) {
        int fmt = 0;
        for (int f : {4, 8, 40})
            if (type && !strcmp(type, format_name(f)))
                fmt = f;
        k = k ? k : src_k;
        n = n ? n : src_n;
        if (!fmt || !src_k || !src_n || k > src_k || n > src_n || k % k_step(fmt) || n % 32 || samples < 2 ||
            (has_up && fmt == 8)) {
            fprintf(stderr, "test_mmr: need --type q4_k|q8_0|q4_0, --src-k, --src-n, and a slice of whole K steps "
                            "(256, 32 and 64 weights); --up-offset is for q4_k and q4_0\n");
            return 2;
        }
        failed = file_suite(path, offset, has_up ? &up_offset : nullptr, fmt, src_k, k, n, batches, samples, seed,
                            only);
    } else
        failed = synthetic_suite();
    printf("%s\n", failed ? "FAILED" : "ALL PASS");
    return failed != 0;
}
