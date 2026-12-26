// SPDX-License-Identifier: MIT
// Which register-fed matmul kernels (mmr.comp) take the columns of a dense product, and in which
// grid order. One header for the backend (the plan it sends), bench_mmr (the same plan, and this
// model's time beside the measured one) and the tests.
//
// The choice is the plan with the lowest modelled time. The model is fitted to the kernels as
// bench_mmr timed them on an M1 Pro (G13S, 16 cores; Q4_K 6656 x 19968 and 19968 x 6656, Q8_0
// 6656 x 4096 and 4096 x 6656, 4 to 184 columns):
//
//   One K step (32 weights of every row of the tile) takes `lat` while the dispatch has so few
//   workgroups that each runs as if alone, and `s` per workgroup once the GPU is full:
//       ns per K step = max(lat, s * row tiles * column groups)
//   For a single column group (groups == 1), columns past p.cols clamp to p.cols - 1 so partial
//   groups touch fewer distinct activation columns in L1/L2 than full groups: `s` interpolates
//   linearly in `cols` between `one_half` (cols <= tile_cols / 2) and `one` (cols == tile_cols).
//   With many groups, `s` approaches `many[wide][columns along X]` as `many + (one - many) / groups`.
//   `wide` is `k > n && k > 8192`: activation columns up to K = 6656 (426 KB per 16-col group) fit
//   in M1 Pro L2 across row tiles (confirmed on Q4_0 6656 x 4096 and Q8_0 6656 x 4096), whereas
//   longer wide rows (K >= 9984, e.g. 19968 x 6656) spill L2 unless swapped.
//   What the measurement shows, and the choice follows:
//   - 16-column tiles halve the passes over the weights, and win once the GPU is full.
//   - Rows along X (the default) re-reads one column group's activations for every row tile. That
//     is cheap for a tall product and costs up to 1.5 times for a wide one.
//   - Columns along X ("swap") re-reads one row tile's weights for every column group. A tile pays
//     for it by the activations it reads per unit of work: nothing for 32 x 8, 10% to 30% for
//     16 x 8 and 16 x 16, 50% for 8 x 16. So a wide Q4_K product of many columns takes 32 x 8 with
//     swap, and a tall one 16 x 16 without.
//   - Q8_0 with many columns is bound by its 32 x 16 tile in either order (swap is 1% to 3% ahead).
//
// A workgroup that runs alone takes about 8 ns per instruction of its loop and 4.3 more per matrix
// instruction (1532 ns for the 122 + 16 of Q8_0 32 x 8, 2400 ns for the 161 + 32 of 32 x 16; Q4_K
// 32 x 8 took 4.5% more than that, which its relatives get too). That is `lat` for the tiles the
// measurement did not catch alone. Muse's K and V projections (256 rows, 8 workgroups) took the 1532 ns
// per step that 128 workgroups do, so `lat` holds down to a few workgroups.
//
// All 13 plain FP32 tiles (4 Q4_K, 5 Q8_0, 4 Q4_0) are now fitted to M1 Pro silicon measurements
// (M1 Pro bench_mmr runs across 4..184 columns). The 6 fused gate+up+SwiGLU tiles are
// still marked unmeasured and inherit the loop parameters of their 2x-row plain counterparts. A
// plan counts as measured if its tiles are and have the 128 row tiles in a column group that the
// measurement had at least. An unmeasured plan replaces a measured one, and the kernels this switch
// replaces, only where the model has it 25% ahead: in the measured shapes the plans are the
// measured winners.
#ifndef MMR_PLAN_H
#define MMR_PLAN_H
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace mmr_plan {
typedef uint32_t u32;
// Weight formats, numbered as mmr.comp's FMT.
enum : int { Q4_K = 4, Q8_0 = 8, Q4_0 = 40 };

struct Tile {
    int fmt;
    u32 rows, cols;    // what one subgroup computes; for a fused kernel the rows of the FFN
    bool gu;           // gate, up and SwiGLU in one kernel: two matrices, twice the rows of work
    bool measured;     // timed on silicon
    float lat;         // ns per K step of a workgroup that runs alone
    float one_half[2]; // ns per K step and workgroup for a half-full single column group (<= cols/2): !wide, wide
    float one[2];      // ns per K step and workgroup for a full single column group (== cols): !wide, wide
    float many[2][2];  // with many column groups: [wide][columns along X]
};
// In the comments: the instructions of the loop per K step, and how many of them are matrix
// instructions.
inline const Tile tiles[] = {
    // Q4_K, measured on M1 Pro.
    {Q4_K, 16, 8, false, true, 849, {2.99f, 3.40f}, {3.14f, 3.71f}, {{2.93f, 3.25f}, {4.52f, 3.75f}}},   // 65.8, 8
    {Q4_K, 32, 8, false, true, 1616, {6.10f, 6.10f}, {6.18f, 6.18f}, {{5.62f, 5.57f}, {8.70f, 5.60f}}},  // 121.8, 16
    {Q4_K, 8, 16, false, true, 775, {2.65f, 2.79f}, {3.84f, 4.49f}, {{3.75f, 5.59f}, {3.88f, 6.07f}}},   // 57.4, 8
    {Q4_K, 16, 16, false, true, 1326, {5.34f, 5.31f}, {5.45f, 5.49f}, {{5.12f, 6.25f}, {6.14f, 6.74f}}}, // 88.2, 16
    // Q8_0, all 5 tiles measured on M1 Pro.
    {Q8_0, 32, 8, false, true, 1538, {8.73f, 8.73f}, {9.20f, 9.20f}, {{10.95f, 9.61f}, {10.95f, 9.61f}}},      // 122, 16
    {Q8_0, 16, 16, false, true, 1595, {5.60f, 5.60f}, {7.25f, 7.25f}, {{7.40f, 7.50f}, {7.40f, 7.50f}}},       // 95, 16
    {Q8_0, 32, 16, false, true, 2400, {13.15f, 13.15f}, {13.75f, 13.75f}, {{11.05f, 10.85f}, {11.05f, 10.85f}}}, // 161, 32
    {Q8_0, 16, 8, false, true, 822, {4.56f, 4.56f}, {4.95f, 4.95f}, {{5.86f, 5.55f}, {5.86f, 5.55f}}},         // 68, 8
    {Q8_0, 8, 8, false, true, 475, {2.95f, 2.95f}, {3.62f, 3.62f}, {{3.66f, 3.75f}, {3.66f, 3.75f}}},          // 42, 4
    // Q4_0, all 4 tiles measured on M1 Pro (bench_mmr: 6656x19968, 19968x6656, 6656x4096).
    {Q4_0, 8, 8, false, true, 467, {1.80f, 1.89f}, {2.69f, 2.84f}, {{2.72f, 3.00f}, {2.82f, 3.31f}}},    // 37.5, 4
    {Q4_0, 16, 8, false, true, 920, {3.25f, 3.64f}, {3.94f, 4.14f}, {{3.92f, 4.05f}, {5.60f, 4.10f}}},   // 63.0, 8
    {Q4_0, 32, 8, false, true, 1160, {6.44f, 7.67f}, {6.97f, 8.06f}, {{6.80f, 6.28f}, {12.66f, 6.37f}}}, // 115.0, 16
    {Q4_0, 16, 16, false, true, 1500, {5.40f, 5.52f}, {5.58f, 5.78f}, {{5.49f, 6.25f}, {6.81f, 6.98f}}}, // 89.0, 16
    // Fused gate, up and SwiGLU: the loop of the plain tile with twice the row groups, which reads
    // half of them from the second matrix. `rows` are rows of the FFN.
    {Q4_K, 8, 8, true, false, 843, {2.99f, 3.40f}, {3.14f, 3.71f}, {{2.93f, 3.25f}, {4.52f, 3.75f}}},    // 65.1, 8
    {Q4_K, 16, 8, true, false, 1610, {6.10f, 6.10f}, {6.18f, 6.18f}, {{5.62f, 5.57f}, {8.70f, 5.60f}}},  // 121.0, 16
    {Q4_K, 8, 16, true, false, 1321, {5.34f, 5.31f}, {5.45f, 5.49f}, {{5.12f, 6.25f}, {6.14f, 6.74f}}},  // 87.6, 16
    {Q4_0, 8, 8, true, false, 920, {3.25f, 3.64f}, {3.94f, 4.14f}, {{3.92f, 4.05f}, {5.60f, 4.10f}}},    // 64.5, 8
    {Q4_0, 16, 8, true, false, 1160, {6.44f, 7.67f}, {6.97f, 8.06f}, {{6.80f, 6.28f}, {12.66f, 6.37f}}}, // 123.0, 16
    {Q4_0, 8, 16, true, false, 1500, {5.40f, 5.52f}, {5.58f, 5.78f}, {{5.49f, 6.25f}, {6.81f, 6.98f}}},  // 91.5, 16
};
constexpr u32 tile_count = sizeof tiles / sizeof *tiles;
static_assert(tile_count <= 32, "Request::available is a mask over the tiles");

// The kernel's name in the pack. prec: 0 FP32 matrix operands, 1 split FP16, 2 FP16.
inline std::string name(const Tile &t, u32 prec = 0)
{
    static const char *const operands[] = {"f32", "split", "half"};
    return std::string("mmr_") + (t.fmt == Q4_K ? "q4k_" : t.fmt == Q8_0 ? "q8_" : "q40_") + operands[prec] +
           (t.gu ? "_gate_up_glu_" : "_") + std::to_string(t.rows) + "x" + std::to_string(t.cols);
}
// The weights of K one K step covers, and the K a format's kernels need a multiple of: a Q4_K
// block, a Q8_0 block, two Q4_0 blocks.
inline u32 k_multiple(int fmt)
{
    return fmt == Q4_K ? 256 : (fmt == Q4_0 ? 64 : 32);
}
// The FP16 operand forms against FP32. They cost instructions, not memory traffic: split Q4_K was
// 1.9 times the FP32 kernel where that is bound by its instructions and 1.2 times where it is not.
inline double operand_factor(int fmt, u32 prec)
{
    return prec == 0 ? 1.0 : (prec == 1 ? (fmt == Q8_0 ? 1.2 : 1.7) : (fmt == Q8_0 ? 1.0 : 1.05));
}

// Modelled time of one dispatch of a tile over `cols` columns, in microseconds.
inline double tile_us(const Tile &t, u32 k, u32 n, u32 cols, bool swap, u32 prec = 0)
{
    const u32 groups = (cols + t.cols - 1) / t.cols;
    const bool wide = k > n && k > 8192;
    double s;
    if (groups == 1) {
        const double half = t.cols * 0.5;
        const double frac = std::max(0.0, std::min(1.0, (double(cols) - half) / half));
        s = t.one_half[wide] + (t.one[wide] - t.one_half[wide]) * frac;
    } else {
        const double many = t.many[wide][swap];
        s = many + (t.one[wide] - many) / groups;
    }
    const double step = std::max(double(t.lat), s * (n / t.rows) * groups);
    return step * (k / 32) * operand_factor(t.fmt, prec) * 1e-3;
}

// Estimated time of the kernels a product takes without these, in microseconds. `blocks` says what
// takes tiles of 32 columns: 0 nothing, 1 mm_ the whole ones, 2 dense_ all columns (the last tile may
// be partial). The other columns go to tile_ four a pass and to mv_ one by one. ns per weight row and
// K step, from the same measurement (mm_q4_k 0.035 and 0.036 a column, mm_q8_0_kqw 0.024 and 0.025;
// tile_q4_k 0.69 to 0.73, tile_q8_0 0.95 to 1.09), except the single-column kernels, which it did not
// time: half a tile_ pass, and for mv_q4_0 what the trace of the DFlash drafter gives (about 100 ms
// for four columns of 1.5 GB). Q4_0 has neither tile_ nor mm_.
inline double stock_us(int fmt, u32 k, u32 n, u32 cols, int blocks)
{
    const double mm = fmt == Q4_K ? 0.0356 : 0.0242, tile = fmt == Q4_K ? 0.70 : 1.0;
    const double mv = fmt == Q4_0 ? 0.35 : tile / 2;
    double ns = 0;
    if (blocks == 2 && fmt != Q4_0 && cols >= 32)
        return mm * 32 * ((cols + 31) / 32) * n * (k / 32) * 1e-3;
    if (blocks == 1 && fmt != Q4_0 && cols >= 32) {
        ns += mm * (cols - cols % 32);
        cols %= 32;
    }
    if (fmt != Q4_0) {
        ns += tile * (cols / 4);
        cols %= 4;
    }
    return (ns + mv * cols) * n * (k / 32) * 1e-3;
}
// mv_q8_0_tile4_4, the kernel of four Q8_0 columns of K 2048 and 4096: 378.5 us for 4096 x 6656.
inline double tile4_us(u32 k, u32 n)
{
    return 0.444 * n * (k / 32) * 1e-3;
}

struct Part {
    const Tile *tile;
    u32 cols;
    bool swap;
};
struct Choice {
    std::vector<Part> parts; // in column order; empty: no kernel takes the product
    double us = 0;
    bool measured = true;    // every tile of it was timed on silicon
};
struct Request {
    int fmt = 0;
    u32 k = 0, n = 0, cols = 0;
    u32 available = 0;       // bit i: the pack has tiles[i] with the operands of prec
    u32 prec = 0;
    bool gu = false;         // the fused kernels (and no others)
    bool wide = true;        // 16-column tiles allowed
    int order = -1;          // 0 rows along X, 1 columns along X, -1 whichever the model has faster
    u32 rows = 0, tile_cols = 0; // nonzero: this tile for all columns
    bool fixed = false;      // no model: 16 x 16 with 16 x 8 (Q4_K, Q4_0), 32 x 16 with 32 x 8 (Q8_0)
    bool measured_only = false;
};

// An unmeasured plan must be this far ahead of a measured one, and of the kernels it would replace.
constexpr double unmeasured_margin = 0.75;
// Row tiles in a column group of the measurement, at least.
constexpr u32 measured_row_tiles = 128;
// A plan of two kernels must be this far ahead of a plan of one.
constexpr double parts_margin = 0.98;

inline bool usable(const Request &r, u32 i)
{
    const Tile &t = tiles[i];
    return t.fmt == r.fmt && t.gu == r.gu && (r.available >> i & 1) && r.n % t.rows == 0 &&
           (r.wide || t.cols == 8) && !(r.measured_only && !t.measured);
}
inline const Tile *find(const Request &r, u32 rows, u32 cols)
{
    for (u32 i = 0; i < tile_count; ++i)
        if (tiles[i].rows == rows && tiles[i].cols == cols && usable(r, i))
            return &tiles[i];
    return nullptr;
}

inline Choice choose(const Request &r)
{
    Choice none;
    if (!r.cols || !r.n || r.k % k_multiple(r.fmt))
        return none;
    const auto order_of = [&](const Tile &t, u32 cols) {
        if (r.order >= 0)
            return r.order == 1;
        // One column group: the two orders are the same work. Keep rows along X.
        return cols > t.cols && tile_us(t, r.k, r.n, cols, true, r.prec) < tile_us(t, r.k, r.n, cols, false, r.prec);
    };
    const auto add = [&](Choice &c, const Tile &t, u32 cols) {
        const bool swap = order_of(t, cols);
        c.parts.push_back({&t, cols, swap});
        c.us += tile_us(t, r.k, r.n, cols, swap, r.prec);
        c.measured = c.measured && t.measured && r.n / t.rows >= measured_row_tiles;
    };
    if (r.rows) {
        // One tile, named in the setting, for all columns.
        const Tile *t = find(r, r.rows, r.tile_cols);
        if (t)
            add(none, *t, r.cols);
        return none;
    }
    if (r.fixed) {
        // The plan these kernels began with: 16 columns a pass while more than 8 are left, 8 at the end.
        const bool q8 = r.fmt == Q8_0;
        const Tile *narrow = find(r, q8 ? 32 : 16, 8), *wide = narrow ? find(r, q8 ? 32 : 16, 16) : nullptr;
        if (!narrow)
            return none;
        u32 wide_cols = wide ? r.cols - r.cols % 16 : 0;
        if (wide && r.cols - wide_cols > 8)
            wide_cols = r.cols;
        if (wide_cols)
            add(none, *wide, wide_cols);
        if (wide_cols != r.cols)
            add(none, *narrow, r.cols - wide_cols);
        return none;
    }
    // Q8_0 matrices far beyond the system cache: 32 x 8 falls to 40 GB/s there, 16 x 16 holds 100
    // (6656 x 19968 to 6656 x 202048, 4 and 8 columns, M1 Pro). The model was fitted on 29 MB ones.
    if (r.fmt == Q8_0 && r.cols <= 16 && r.wide && uint64_t(r.k) * r.n >= 100000000) {
        if (const Tile *t = find(r, 16, 16)) {
            add(none, *t, r.cols);
            return none;
        }
    }
    // Every usable tile for all columns, and a 16-column tile for the whole groups with an
    // 8-column tile for what is left of at most 8.
    Choice best[2]; // of the measured plans, of all
    const auto offer = [&](const Choice &c) {
        for (int any = c.measured ? 0 : 1; any < 2; ++any) {
            Choice &b = best[any];
            const double ahead = c.parts.size() > b.parts.size() ? parts_margin
                                 : (c.parts.size() < b.parts.size() ? 1 / parts_margin : 1.0);
            if (b.parts.empty() || c.us < b.us * ahead)
                b = c;
        }
    };
    const u32 rest = r.cols % 16;
    for (u32 i = 0; i < tile_count; ++i) {
        if (!usable(r, i))
            continue;
        Choice pure;
        add(pure, tiles[i], r.cols);
        offer(pure);
        if (tiles[i].cols != 16 || r.cols < 16 || !rest || rest > 8)
            continue;
        for (u32 j = 0; j < tile_count; ++j) {
            if (!usable(r, j) || tiles[j].cols != 8)
                continue;
            Choice mixed;
            add(mixed, tiles[i], r.cols - rest);
            add(mixed, tiles[j], rest);
            offer(mixed);
        }
    }
    if (best[0].parts.empty() || best[1].us < best[0].us * unmeasured_margin)
        return best[1];
    return best[0];
}

// The tiles of this precision a pack offers: has(name) says whether it holds a kernel.
template <class Has> inline u32 available(u32 prec, Has has)
{
    u32 mask = 0;
    for (u32 i = 0; i < tile_count; ++i)
        if ((prec == 0 || !tiles[i].gu) && has(name(tiles[i], prec)))
            mask |= 1u << i;
    return mask;
}

// "mmr_q4k_f32_16x16[176]+mmr_q4k_f32_16x8[8]", with /swap on a part whose columns run along X.
inline std::string text(const Choice &c, u32 prec = 0)
{
    std::string out;
    for (const Part &p : c.parts)
        out += (out.empty() ? "" : "+") + name(*p.tile, prec) + (p.swap ? "/swap" : "") + "[" +
               std::to_string(p.cols) + "]";
    return out;
}
} // namespace mmr_plan
#endif // MMR_PLAN_H
