// SPDX-License-Identifier: MIT
#include "mock_xdma_peer.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace mlx_agx {

namespace {

int wait_fd(int fd, short events, uint32_t timeout_ms)
{
    struct pollfd p{fd, events, 0};
    int rc = 0;
    do {
        rc = ::poll(&p, 1, static_cast<int>(timeout_ms));
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) return -errno;
    if (rc == 0) return -ETIMEDOUT;
    if (p.revents & (POLLERR | POLLHUP | POLLNVAL)) {
        if (!(p.revents & events)) {
            return -EPIPE;
        }
    }
    return 0;
}

int seqpacket_exchange(int fd, const void *tx, void *rx, size_t nbytes, uint32_t timeout_ms)
{
    // Chunk at 32 KiB to stay safely below default Unix SEQPACKET datagram limits.
    constexpr size_t kChunk = 32768u;
    const auto *src = static_cast<const uint8_t *>(tx);
    auto *dst = static_cast<uint8_t *>(rx);

    for (size_t off = 0; off < nbytes; off += kChunk) {
        const size_t n = std::min(kChunk, nbytes - off);
        int rc = wait_fd(fd, POLLOUT, timeout_ms);
        if (rc != 0) return rc;
        ssize_t sent = ::send(fd, src + off, n, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (sent < 0) return -errno;
        if (static_cast<size_t>(sent) != n) return -EMSGSIZE;

        rc = wait_fd(fd, POLLIN, timeout_ms);
        if (rc != 0) return rc;
        ssize_t got = ::recv(fd, dst + off, n, MSG_TRUNC | MSG_DONTWAIT);
        if (got < 0) return -errno;
        if (static_cast<size_t>(got) != n) return -EMSGSIZE;
    }
    return 0;
}

} // namespace

MockXdmaPair::MockXdmaPair()
{
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, fds_) != 0) {
        throw std::runtime_error("mlx-agx: socketpair(AF_UNIX, SOCK_SEQPACKET) failed");
    }
}

MockXdmaPair::~MockXdmaPair()
{
    close_peer(0);
    close_peer(1);
}

void MockXdmaPair::close_peer(int rank)
{
    if (rank >= 0 && rank <= 1 && fds_[rank] >= 0) {
        ::close(fds_[rank]);
        fds_[rank] = -1;
    }
}

ExchangeFn MockXdmaPair::endpoint(int rank) const
{
    if (rank != 0 && rank != 1) {
        throw std::invalid_argument("mlx-agx: rank must be 0 or 1");
    }
    const int fd = fds_[rank];
    return [fd](const void *tx, void *rx, size_t nbytes, uint32_t timeout_ms) -> int {
        return seqpacket_exchange(fd, tx, rx, nbytes, timeout_ms);
    };
}

} // namespace mlx_agx
