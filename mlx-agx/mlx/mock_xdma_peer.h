// SPDX-License-Identifier: MIT
#pragma once

#include "agx_comm.h"

#include <utility>

namespace mlx_agx {

// Two-endpoint Unix SOCK_SEQPACKET mock modeling BoltLink's symmetric
// TB_XDMA_IOCTL_EXCHANGE_REG semantics (no listening TCP sockets).
class MockXdmaPair {
public:
    MockXdmaPair();
    ~MockXdmaPair();

    MockXdmaPair(const MockXdmaPair &) = delete;
    MockXdmaPair &operator=(const MockXdmaPair &) = delete;

    ExchangeFn endpoint(int rank) const;
    void close_peer(int rank);

private:
    int fds_[2]{-1, -1};
};

} // namespace mlx_agx
