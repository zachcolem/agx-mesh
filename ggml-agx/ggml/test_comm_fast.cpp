// SPDX-License-Identifier: MIT
// comm_fast.h against its definitions, on any host: the one look at a transmit slot against the word-by-word
// look it stands for, on every length up to a few blocks with the empty word at every position, at two and
// nowhere, then on decode-sized and full slots; the resuming scan of the fast chained mode on every length,
// start and position over a few steps, and following a writer that fills the slot underneath it (which is how
// comm_direct.cpp uses it); and the choice of the largest CPUs on made-up capacity trees.
// On aarch64 the looks are the NEON path, elsewhere the generic one, and under the thread sanitizer the
// ordered one. Prints what a look at a decode-sized slot costs each way on this machine. Built and run by
// test_comm_direct.sh.
#undef NDEBUG
#include "comm_fast.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

constexpr uint32_t kEmpty = 0x7fc0deadu;

static uint64_t mix(uint64_t z)
{
    z += 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
// A written word: anything but the empty value, and often close to it.
static uint32_t written(uint64_t i)
{
    static const uint32_t near[] = {kEmpty ^ 1u, kEmpty ^ 0x80000000u, kEmpty + 1u, kEmpty - 1u, 0u,
                                    0xffffffffu, 0x7fc00000u, 0xdead7fc0u};
    const uint64_t r = mix(i);
    const uint32_t v = r % 3 == 0 ? near[(r >> 8) % 8] : (uint32_t)(r >> 16);
    return v == kEmpty ? 1u : v;
}

// The word-by-word look: the definition of the other two on a slot that nobody writes meanwhile.
static bool word_by_word(const uint32_t *p, size_t n)
{
    size_t i = 0;
    while (i < n && __atomic_load_n(p + i, __ATOMIC_ACQUIRE) != kEmpty)
        ++i;
    return i == n;
}
// All three looks say the same of n words at rest.
static void expect_look(const uint32_t *p, size_t n, bool complete)
{
    assert(word_by_word(p, n) == complete);
    assert(ba_none_equal(p, n, kEmpty) == complete);
    assert((ba_first_empty(p, 0, n, kEmpty, true) == n) == complete);
    assert((ba_first_empty(p, 0, n, kEmpty, false) == n) == complete);
}
#if defined(__GNUC__) || defined(__clang__)
#define KEEP(x) __asm__ __volatile__("" : : "r"(x) : "memory")
#else
#define KEEP(x) (void)(x)
#endif

// The one look (ba_none_equal): every length up to six blocks and a tail with the empty word at every position,
// at two positions and nowhere, at four alignments; then decode-sized slots (Muse: 6656 elements) and a full
// 256 KiB one. One guard word on each side holds the empty value: the look must not include it.
static long test_one_look(double ns[3])
{
    long positions = 0;
    std::vector<uint32_t> buf(4 + 1 + 65536 + 1);
    for (size_t off = 0; off < 4; ++off) {
        uint32_t *p = buf.data() + off + 1;
        for (size_t n = 0; n <= 100; ++n) {
            p[-1] = kEmpty;
            for (size_t i = 0; i < n; ++i)
                p[i] = written(i + off);
            p[n] = kEmpty;
            expect_look(p, n, true);
            for (size_t at = 0; at < n; ++at, ++positions) {
                const uint32_t keep = p[at];
                p[at] = kEmpty;
                expect_look(p, n, false);
                if (at + 17 < n) {
                    const uint32_t keep2 = p[at + 17];
                    p[at + 17] = kEmpty;
                    expect_look(p, n, false);
                    p[at + 17] = keep2;
                }
                p[at] = keep;
            }
            expect_look(p, n, true);
        }
    }
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    for (size_t n : {(size_t)5120, (size_t)6656, (size_t)65536}) {
        uint32_t *p = buf.data() + 1;
        p[-1] = kEmpty;
        for (size_t i = 0; i < n; ++i)
            p[i] = written(i);
        p[n] = kEmpty;
        expect_look(p, n, true);
        for (int k = 0; k < 4000; ++k, ++positions) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            const size_t at = k == 0 ? 0 : k == 1 ? n - 1 : k < 34 ? n - 34 + (size_t)k : (size_t)(rng >> 33) % n;
            const uint32_t keep = p[at];
            p[at] = kEmpty;
            expect_look(p, n, false);
            p[at] = keep;
        }
        expect_look(p, n, true);
    }

    // Timing of the usual case (nothing empty), for the record: host dependent, and not a pass criterion.
    const size_t n = 6656;
    uint32_t *p = buf.data() + 1;
    for (size_t i = 0; i < n; ++i)
        p[i] = written(i);
    const int rounds = 20000;
    unsigned ok = 0;
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    for (int r = 0; r < rounds; ++r) {
        KEEP(p);
        ok += word_by_word(p, n);
    }
    const auto t1 = clock::now();
    for (int r = 0; r < rounds; ++r) {
        KEEP(p);
        ok += ba_none_equal(p, n, kEmpty);
    }
    const auto t2 = clock::now();
    for (int r = 0; r < rounds; ++r) {
        KEEP(p);
        ok += ba_first_empty(p, 0, n, kEmpty, true) == n;
    }
    const auto t3 = clock::now();
    assert(ok == 3u * rounds);
    ns[0] = std::chrono::duration<double, std::nano>(t1 - t0).count() / rounds;
    ns[1] = std::chrono::duration<double, std::nano>(t2 - t1).count() / rounds;
    ns[2] = std::chrono::duration<double, std::nano>(t3 - t2).count() / rounds;
    return positions;
}

// The resuming scan (ba_first_empty): every length up to four steps and a tail, at every alignment, from every
// start, with one empty word and with two. The words behind the length are empty: they are not the scan's to
// look at.
static long test_positions()
{
    long calls = 0;
    std::vector<uint32_t> buf(4 + 70 + 16);
    for (size_t shift = 0; shift < 4; ++shift)
        for (size_t n = 0; n <= 70; ++n)
            for (int fast = 0; fast < 2; ++fast) {
                uint32_t *p = buf.data() + shift;
                std::fill(buf.begin(), buf.end(), kEmpty);
                for (size_t i = 0; i < n; ++i)
                    p[i] = written(n * 131 + i);
                for (size_t start = 0; start <= n; ++start, ++calls)
                    assert(ba_first_empty(p, start, n, kEmpty, fast) == n);
                for (size_t e = 0; e < n; ++e) {
                    const uint32_t keep = p[e];
                    p[e] = kEmpty;
                    for (size_t start = 0; start <= n; ++start, ++calls)
                        assert(ba_first_empty(p, start, n, kEmpty, fast) == (start <= e ? e : n));
                    for (size_t f = e + 1; f < n; ++f, calls += 2) {
                        const uint32_t keep2 = p[f];
                        p[f] = kEmpty;
                        assert(ba_first_empty(p, 0, n, kEmpty, fast) == e);
                        assert(ba_first_empty(p, e + 1, n, kEmpty, fast) == f);
                        p[f] = keep2;
                    }
                    p[e] = keep;
                }
            }
    return calls;
}

// The scan as wait_slot() runs it: on from the word that was still empty, until the length comes back. A
// writer stores every word once meanwhile, in an order of its own and in bursts. When the length has come
// back no word may be empty any more: a word the scan stepped over would still be.
static long test_landing(int rounds)
{
    long waits = 0;
    std::vector<uint32_t> slot(8192 + 4);
    for (int round = 0; round < rounds; ++round) {
        const uint64_t seed = mix(1000 + (uint64_t)round);
        const size_t n = round < 40 ? (size_t)round + 1 : 1 + (size_t)(seed % 8192);
        const bool fast = round % 4 != 3;
        uint32_t *p = slot.data() + round % 4;
        std::fill(slot.begin(), slot.end(), kEmpty);
        std::vector<uint32_t> order(n);
        for (size_t i = 0; i < n; ++i)
            order[i] = (uint32_t)i;
        switch (round % 6) {
        case 0: // as the kernel's lanes usually run
            break;
        case 1:
            std::reverse(order.begin(), order.end());
            break;
        case 2: // the first word last
            std::rotate(order.begin(), order.begin() + 1, order.end());
            break;
        case 3: // the last word of every step at the end
            std::stable_partition(order.begin(), order.end(), [](uint32_t i) { return i % 16 != 15; });
            break;
        default:
            for (size_t i = n; i > 1; --i)
                std::swap(order[i - 1], order[mix(seed + i) % i]);
        }
        std::atomic<bool> go{false};
        std::thread writer([&] {
            while (!go.load(std::memory_order_acquire))
                sched_yield();
            for (size_t k = 0; k < n; ++k) {
                __atomic_store_n(p + order[k], written(seed + order[k]), __ATOMIC_RELEASE);
                if (mix(seed ^ k) % 97 == 0)
                    sched_yield();
            }
        });
        go.store(true, std::memory_order_release);
        size_t i = 0;
        for (;;) {
            i = ba_first_empty(p, i, n, kEmpty, fast);
            if (i == n)
                break;
            ++waits;
            sched_yield();
        }
        for (size_t k = 0; k < n; ++k)
            assert(__atomic_load_n(p + k, __ATOMIC_ACQUIRE) != kEmpty);
        writer.join();
        for (size_t k = 0; k < n; ++k)
            assert(p[k] == written(seed + k));
        assert(p[n] == kEmpty); // and nothing behind the length was taken for part of it
    }
    return waits;
}

static void test_big_cpus()
{
    const char *tmp = getenv("TMPDIR");
    std::string root = std::string(tmp && *tmp ? tmp : "/tmp") + "/comm-fast-XXXXXX";
    assert(mkdtemp(&root[0]));
    auto file = [&](int cpu) { return root + "/cpu" + std::to_string(cpu) + "/cpu_capacity"; };
    auto put = [&](int cpu, const char *text) {
        mkdir((root + "/cpu" + std::to_string(cpu)).c_str(), 0700);
        if (!text) {
            unlink(file(cpu).c_str());
            return;
        }
        FILE *f = fopen(file(cpu).c_str(), "w");
        assert(f);
        fputs(text, f);
        fclose(f);
    };
    auto set_of = [](std::initializer_list<int> cpus) {
        cpu_set_t s;
        CPU_ZERO(&s);
        for (int cpu : cpus)
            CPU_SET(cpu, &s);
        return s;
    };
    cpu_set_t big;
    // An M1 Pro: two efficiency cores, then eight performance cores.
    for (int cpu = 0; cpu < 10; ++cpu)
        put(cpu, cpu < 2 ? "367\n" : "1024\n");
    const cpu_set_t all = set_of({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}), perf = set_of({2, 3, 4, 5, 6, 7, 8, 9});
    assert(ba_big_cpus(&all, &big, root.c_str()) && CPU_EQUAL(&big, &perf));
    // Nothing to choose: the launcher already keeps the process on the performance cores, or on the others.
    assert(!ba_big_cpus(&perf, &big, root.c_str()));
    cpu_set_t some = set_of({0, 1});
    assert(!ba_big_cpus(&some, &big, root.c_str()));
    some = set_of({6});
    assert(!ba_big_cpus(&some, &big, root.c_str()));
    some = set_of({});
    assert(!ba_big_cpus(&some, &big, root.c_str()));
    // Only ever CPUs the process may use.
    some = set_of({1, 5});
    cpu_set_t want = set_of({5});
    assert(ba_big_cpus(&some, &big, root.c_str()) && CPU_EQUAL(&big, &want));
    // Three sizes: the largest alone.
    put(8, "1100\n");
    put(9, "1100\n");
    want = set_of({8, 9});
    assert(ba_big_cpus(&all, &big, root.c_str()) && CPU_EQUAL(&big, &want));
    // A CPU the scheduler has no capacity for, one that says nothing sensible, and a tree that is not there:
    // the thread is left alone.
    put(4, nullptr);
    assert(!ba_big_cpus(&all, &big, root.c_str()));
    for (const char *text : {"", "fast\n", "0\n", "-5\n"}) {
        put(4, text);
        assert(!ba_big_cpus(&all, &big, root.c_str()));
    }
    put(4, "1024\n");
    assert(ba_big_cpus(&all, &big, root.c_str()));
    assert(!ba_big_cpus(&all, &big, (root + "/none").c_str()));
    assert(!ba_big_cpus(&all, &big, std::string(600, 'x').c_str()));
    for (int cpu = 0; cpu < 10; ++cpu) {
        unlink(file(cpu).c_str());
        rmdir((root + "/cpu" + std::to_string(cpu)).c_str());
    }
    rmdir(root.c_str());
}

int main()
{
    const char *path =
#if defined(BA_FAST_ORDERED)
        "ordered loads (thread sanitizer)";
#elif defined(__aarch64__)
        "NEON";
#else
        "generic";
#endif
    double ns[3];
    const long positions = test_one_look(ns);
    printf("ok one look at a slot, %s: %ld positions; 6656 cached words: word by word %.0f ns, one look %.0f ns, "
           "resuming scan %.0f ns\n",
           path, positions, ns[0], ns[1], ns[2]);
    const long calls = test_positions();
    printf("ok slot scan, %s: %ld calls over every length, start and position to 70 words\n", path, calls);
    const char *scale = getenv("BD_TEST_SCALE");
    const int rounds = 600 * (scale ? std::max(1, atoi(scale)) : 100) / 100;
    const long waits = test_landing(rounds);
    printf("ok slot scan following a writer: %d slots, the scan waited %ld times and missed no word\n", rounds, waits);
    test_big_cpus();
    printf("ok largest CPUs of a capacity tree\n");
    printf("PASS comm_fast\n");
    return 0;
}
