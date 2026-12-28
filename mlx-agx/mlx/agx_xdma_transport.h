// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace mlx_agx {

// Pointer-based exchange callback used by offline mock tests.
using BridgeExchangeFn =
    std::function<int(const void *tx, void *rx, size_t nbytes, uint32_t timeout_ms)>;

struct CommExchangeReq {
    size_t tx_off{0};
    size_t rx_off{0};
    uint32_t len{0};
    bool has_next{false};
    size_t next_rx_off{0};
    uint32_t next_len{0};
    uint32_t timeout_ms{5000u};
};

struct CommExchangeStats {
    uint32_t rx_direct{0};
    uint32_t rx_copied{0};
};

// Abstract bidirectional transport over the engine's TX/RX staging ring.
class AgxCommTransport {
public:
    virtual ~AgxCommTransport() = default;

    // Exchange `req.len` bytes from `tx_off` and receive peer bytes into `rx_off`.
    // Returns 0 on success or -errno on error/timeout.
    virtual int exchange(
        const CommExchangeReq &req,
        void *staging_base,
        CommExchangeStats *stats_out) = 0;

    // Release transport resources (e.g. TB_XDMA_IOCTL_UNREG + close fd).
    virtual void close() = 0;
};

// Adapter wrapping a pointer-based BridgeExchangeFn (for offline MockXdmaPair).
class AgxCallbackCommTransport final : public AgxCommTransport {
public:
    explicit AgxCallbackCommTransport(BridgeExchangeFn fn);

    int exchange(
        const CommExchangeReq &req,
        void *staging_base,
        CommExchangeStats *stats_out) override;

    void close() override {}

private:
    BridgeExchangeFn fn_;
};

// Real Thunderbolt BoltLink zero-copy DMA-BUF transport (/dev/tb_xdma*).
// Exports the AGX shared staging GEM handle via DRM_IOCTL_PRIME_HANDLE_TO_FD,
// validates link health (INFO) and aligns peer framing (SYNC), registers the
// TX+RX ring with TB_XDMA_IOCTL_REG (TB_XDMA_REG_DMABUF), and executes
// zero-copy TB_XDMA_IOCTL_EXCHANGE_REG calls with next_rx pre-posting.
class AgxXdmaTransport final : public AgxCommTransport {
public:
    // Injectable syscall hooks for offline protocol unit tests.
    struct SysOps {
        std::function<int(const char *path, int flags)> open_fn;
        std::function<int(int fd, unsigned long req, void *arg)> ioctl_fn;
        std::function<int(int fd)> close_fn;
    };

    AgxXdmaTransport() = default;
    ~AgxXdmaTransport() override;

    AgxXdmaTransport(const AgxXdmaTransport &) = delete;
    AgxXdmaTransport &operator=(const AgxXdmaTransport &) = delete;

    // Open `dev_path`, verify peer_ready + clean counters, run SYNC, export
    // `gem_handle` from `drm_fd` and register `ring_bytes` with tb_xdma.
    // Throws std::runtime_error on failure.
    static std::shared_ptr<AgxXdmaTransport> open_and_register(
        const std::string &dev_path,
        int drm_fd,
        uint32_t gem_handle,
        uint64_t ring_bytes,
        uint32_t sync_timeout_ms = 15000u,
        SysOps ops = {});

    int exchange(
        const CommExchangeReq &req,
        void *staging_base,
        CommExchangeStats *stats_out) override;

    void close() override;

    uint32_t reg_id() const { return reg_id_; }
    uint32_t domain_index() const { return domain_index_; }
    uint32_t link_speed_gbps() const { return link_speed_gbps_; }

private:
    SysOps ops_{};
    int xdma_fd_{-1};
    uint32_t reg_id_{0};
    uint32_t domain_index_{0};
    uint32_t link_speed_gbps_{0};
    bool failed_{false};
};

} // namespace mlx_agx
