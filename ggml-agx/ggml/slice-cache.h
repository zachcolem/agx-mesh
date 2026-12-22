// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <list>
#include <map>
#include <unordered_map>
#include <vector>

// Each entry occupies a contiguous span of the GPU stream, USC and argument
// mappings. Slots cannot move while a queue may still reference them.
// The owner serializes all accesses, including completion notifications.
template <class Step> class SliceCache {
    struct Entry {
        size_t first;
        uint64_t touched;
        std::vector<Step> steps;
        bool standalone = false;
    };
    using List = std::list<Entry>;
    List lru;
    std::unordered_multimap<size_t, typename List::iterator> index;
    std::map<size_t, size_t> free_spans;
    uint64_t serial = 0, retired = 0;
    const size_t capacity;

    // Cheap index for similar layers at different addresses. Only an
    // exact comparison of every launch, including push data, proves a hit.
    static size_t key(const Step *steps, size_t n)
    {
        auto &a = steps[0].args;
        auto &b = steps[n - 1].args;
        return n ^ (a.buffers[0] >> 4) ^ (a.buffers[1] >> 8) ^ (b.buffers[2] >> 12) ^
               (reinterpret_cast<uintptr_t>(steps[0].kernel) >> 3);
    }

    void evict()
    {
        auto &s = lru.front();
        auto range = index.equal_range(key(s.steps.data(), s.steps.size()));
        auto it = range.first;
        while (it != range.second && it->second != lru.begin())
            ++it;
        assert(it != range.second);
        index.erase(it);
        release(s.first, s.steps.size());
        lru.pop_front();
    }

  public:
    explicit SliceCache(size_t slots) : capacity(slots) { clear(); }

    void clear()
    {
        index.clear();
        lru.clear();
        free_spans.clear();
        free_spans.emplace(0, capacity);
        retired = serial = 0;
    }

    bool empty() const { return lru.empty(); }
    void retire(bool standalone = false)
    {
        // The sole graph since the last sync is the most recently used
        // entry. A storage-pressure drain alone never teaches this hint.
        if (standalone && serial == retired + 1 && !lru.empty())
            lru.back().standalone = true;
        retired = serial;
    }

    // Called immediately after a hit. A graph that gains a successor
    // pays at most one extra cut before it must earn the hint again.
    bool take_standalone()
    {
        bool was = lru.back().standalone;
        lru.back().standalone = false;
        return was;
    }

    bool find(const Step *steps, size_t n, size_t &first)
    {
        auto range = index.equal_range(key(steps, n));
        for (auto it = range.first; it != range.second; ++it) {
            auto s = it->second;
            if (s->steps.size() == n && std::equal(s->steps.begin(), s->steps.end(), steps)) {
                first = s->first;
                s->touched = ++serial;
                lru.splice(lru.end(), lru, s);
                return true;
            }
        }
        return false;
    }

    // Discard the least recently used *retired* graphs only until a span
    // fits. Once the oldest is live, every newer graph is live as well.
    bool reserve(size_t n, size_t &first)
    {
        for (;;) {
            for (auto it = free_spans.begin(); it != free_spans.end(); ++it) {
                if (it->second < n)
                    continue;
                first = it->first;
                size_t leftover = it->second - n;
                free_spans.erase(it);
                if (leftover)
                    free_spans.emplace(first + n, leftover);
                return true;
            }
            if (lru.empty() || lru.front().touched > retired)
                return false;
            evict();
        }
    }

    void remember(size_t first, const Step *steps, size_t n)
    {
        lru.push_back({first, ++serial, {steps, steps + n}});
        index.emplace(key(steps, n), std::prev(lru.end()));
    }

    void release(size_t first, size_t n)
    {
        auto next = free_spans.lower_bound(first);
        if (next != free_spans.end() && first + n == next->first) {
            n += next->second;
            next = free_spans.erase(next);
        }
        if (next != free_spans.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == first) {
                prev->second += n;
                return;
            }
        }
        free_spans.emplace_hint(next, first, n);
    }
};
