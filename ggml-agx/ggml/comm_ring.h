// SPDX-License-Identifier: MIT
#pragma once
#include <cstdint>
#include <cstddef>
#include "comm_parallel.h"

// One EXCHANGE per active cable per chunk. A receiver that already contributed sends zeros
// and adds the incoming sum to zero. Its peer therefore keeps the sum.
// Each rank stores only the steps incident on it, in global execution order.
struct ba_ring_step {
    unsigned route; // local link on a ring, butterfly round on a full mesh
    bool replace;
};

struct ba_ring_plan {
    ba_ring_step steps[4]{};
    unsigned count = 0;
    uint32_t world = 0;
    uint32_t edge[2]{}; // edge i joins i to (i + 1) % world

    ba_parallel_links *mesh = nullptr; // owned by AgxComm, lives through quiesce
    unsigned by_mask[4]{}; // rank XOR peer -> index in the local device list

    bool configure_mesh(unsigned rank, const uint32_t peers[3], ba_parallel_links &workers) {
        unsigned seen = 1u << rank;
        for (unsigned i = 0; i < 3; ++i) {
            if (peers[i] >= 4 || (seen & (1u << peers[i]))) return false;
            seen |= 1u << peers[i];
            by_mask[rank ^ peers[i]] = i;
        }
        world = 4;
        mesh = &workers;
        count = 2;
        steps[0] = {0, false};
        steps[1] = {1, false};
        return true;
    }

    // Each stripe visits two different XOR partners. In two bits any two
    // distinct nonzero masks span all four ranks. Rotating masks keeps all
    // three ports busy in both rounds without duplicating tensor elements.
    unsigned cable(unsigned route, unsigned stripe) const {
        return mesh ? by_mask[1 + (stripe + route) % 3] : route;
    }

    unsigned lanes() const { return mesh ? 3 : 1; }

    size_t boundary(size_t n, unsigned i) const {
        return mesh ? (n / 3) * i + ((n % 3) * i) / 3 : n * i;
    }

    void configure(int rank, int size, unsigned next) {
        world = (uint32_t)size;
        edge[next] = (uint32_t)rank;
        edge[1 - next] = rank ? (uint32_t)rank - 1 : world - 1;
        count = 0;
        auto use = [&](unsigned link, bool replace = false) {
            steps[count++] = {link, replace};
        };
        if (size == 4) {
            // Butterfly on the perimeter: (01,23) then (12,30).
            use(next ^ (rank & 1));
            use(next ^ (1 - (rank & 1)));
            return;
        }
        // Sum along 0 -> 1 -> ... -> N-1. The last exchange leaves
        // both N-2 and N-1 with the total, so only 0..N-3 need it back.
        if (rank > 0) use(1 - next);
        use(next);
        if (rank < size - 2) use(1 - next, true);
        if (rank < size - 3) use(next);
    }
};
