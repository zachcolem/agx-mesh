// SPDX-License-Identifier: MIT
#include "agx_xdma_transport.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <linux/ioctl.h>
#include <linux/types.h>
#include <stdexcept>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>

namespace mlx_agx {

namespace {

// Local Linux UAPI definitions matching tb_xdma_uapi.h (MIT OR GPL-2.0 WITH
// Linux-syscall-note) and drm.h PRIME export so mlx-agx compiles standalone
// without requiring an external boltlink checkout.
constexpr unsigned kTbXdmaMagic = 'X';
constexpr uint32_t kTbXdmaFrameSize = 4096u;
constexpr uint64_t kTbXdmaRegMaxBytes = 64ull << 20;
constexpr uint32_t kTbXdmaXregMaxBytes = 64u * kTbXdmaFrameSize;
constexpr uint32_t kTbXdmaRegDmaBuf = 1u << 0;

struct TbXdmaInfo {
    __u32 domain_index;
    __u32 link_speed_gbps;
    __u32 link_width;
    __u32 tx_hopid;
    __u32 rx_hopid;
    __u32 frame_size;
    __u32 buf_size;
    __u32 crc_errors;
    __u32 overrun_errors;
    __u32 peer_ready;
};

struct TbXdmaSync {
    __u32 timeout_ms;
    __u32 drained_frames;
};

struct TbXdmaReg {
    __u64 addr;
    __u64 len;
    __u32 flags;
    __u32 id;
};

struct TbXdmaXreg {
    __u32 tx_id;
    __u32 rx_id;
    __u64 tx_off;
    __u64 rx_off;
    __u32 len;
    __u32 next_len;
    __u32 next_rx_id;
    __u32 timeout_ms;
    __u64 next_rx_off;
    __u64 elapsed_ns;
    __u32 rx_direct;
    __u32 rx_copied;
};

constexpr unsigned long kIoctlInfo = _IOR(kTbXdmaMagic, 1, TbXdmaInfo);
constexpr unsigned long kIoctlSync = _IOWR(kTbXdmaMagic, 2, TbXdmaSync);
constexpr unsigned long kIoctlReg = _IOWR(kTbXdmaMagic, 6, TbXdmaReg);
constexpr unsigned long kIoctlUnreg = _IOW(kTbXdmaMagic, 7, __u32);
constexpr unsigned long kIoctlExchangeReg = _IOWR(kTbXdmaMagic, 8, TbXdmaXreg);

struct DrmPrimeHandle {
    __u32 handle;
    __u32 flags;
    __s32 fd;
};
constexpr unsigned long kDrmIoctlPrimeHandleToFd = _IOWR('d', 0x2d, DrmPrimeHandle);

int default_open(const char *path, int flags)
{
    return ::open(path, flags);
}

int default_ioctl(int fd, unsigned long req, void *arg)
{
    return ::ioctl(fd, req, arg);
}

int default_close(int fd)
{
    return ::close(fd);
}

int ioctl_retry_eintr(const AgxXdmaTransport::SysOps &ops, int fd, unsigned long req, void *arg)
{
    for (;;) {
        const int rc = ops.ioctl_fn(fd, req, arg);
        if (rc == 0) {
            return 0;
        }
        const int err = errno ? errno : EIO;
        if (err == EINTR) {
            continue;
        }
        return -err;
    }
}

} // namespace

AgxCallbackCommTransport::AgxCallbackCommTransport(BridgeExchangeFn fn)
    : fn_(std::move(fn))
{
    if (!fn_) {
        throw std::invalid_argument("mlx-agx comm callback transport: null function");
    }
}

int AgxCallbackCommTransport::exchange(
    const CommExchangeReq &req,
    void *staging_base,
    CommExchangeStats *stats_out)
{
    if (!staging_base || req.len == 0u) {
        return -EINVAL;
    }
    auto *base = static_cast<uint8_t *>(staging_base);
    const int rc = fn_(base + req.tx_off, base + req.rx_off, req.len, req.timeout_ms);
    if (rc == 0 && stats_out) {
        stats_out->rx_direct = (req.len + kTbXdmaFrameSize - 1u) / kTbXdmaFrameSize;
        stats_out->rx_copied = 0u;
    }
    return rc;
}

AgxXdmaTransport::~AgxXdmaTransport()
{
    close();
}

std::shared_ptr<AgxXdmaTransport> AgxXdmaTransport::open_and_register(
    const std::string &dev_path,
    int drm_fd,
    uint32_t gem_handle,
    uint64_t ring_bytes,
    uint32_t sync_timeout_ms,
    SysOps ops)
{
    if (dev_path.empty() || drm_fd < 0 || gem_handle == 0u ||
        ring_bytes == 0u || (ring_bytes % 16384u) != 0u || ring_bytes > kTbXdmaRegMaxBytes) {
        throw std::invalid_argument("mlx-agx xdma transport: invalid device/ring parameters");
    }
    if (!ops.open_fn) ops.open_fn = default_open;
    if (!ops.ioctl_fn) ops.ioctl_fn = default_ioctl;
    if (!ops.close_fn) ops.close_fn = default_close;

    auto t = std::make_shared<AgxXdmaTransport>();
    t->ops_ = std::move(ops);

    t->xdma_fd_ = t->ops_.open_fn(dev_path.c_str(), O_RDWR | O_CLOEXEC);
    if (t->xdma_fd_ < 0) {
        const int err = errno ? errno : EIO;
        throw std::runtime_error(
            "mlx-agx xdma: open(" + dev_path + ") failed: " + std::strerror(err));
    }

    TbXdmaInfo info{};
    int rc = ioctl_retry_eintr(t->ops_, t->xdma_fd_, kIoctlInfo, &info);
    if (rc != 0) {
        t->close();
        throw std::runtime_error(
            "mlx-agx xdma: TB_XDMA_IOCTL_INFO failed: " + std::string(std::strerror(-rc)));
    }
    if (!info.peer_ready || info.frame_size != kTbXdmaFrameSize ||
        info.crc_errors != 0u || info.overrun_errors != 0u) {
        t->close();
        throw std::runtime_error(
            "mlx-agx xdma: link not healthy (peer_ready=" + std::to_string(info.peer_ready) +
            " frame=" + std::to_string(info.frame_size) +
            " crc=" + std::to_string(info.crc_errors) +
            " overruns=" + std::to_string(info.overrun_errors) + ")");
    }
    t->domain_index_ = info.domain_index;
    t->link_speed_gbps_ = info.link_speed_gbps;

    // Run SYNC before the first EXCHANGE_REG (registered mode locks out SYNC).
    TbXdmaSync sync_req{};
    sync_req.timeout_ms = sync_timeout_ms;
    rc = ioctl_retry_eintr(t->ops_, t->xdma_fd_, kIoctlSync, &sync_req);
    if (rc != 0) {
        t->close();
        throw std::runtime_error(
            "mlx-agx xdma: TB_XDMA_IOCTL_SYNC failed: " + std::string(std::strerror(-rc)));
    }

    // Export AGX shared staging ring GEM handle to a transient DMA-BUF fd.
    DrmPrimeHandle prime{};
    prime.handle = gem_handle;
    prime.flags = static_cast<__u32>(O_CLOEXEC | O_RDWR);
    prime.fd = -1;
    rc = ioctl_retry_eintr(t->ops_, drm_fd, kDrmIoctlPrimeHandleToFd, &prime);
    if (rc != 0 || prime.fd < 0) {
        t->close();
        throw std::runtime_error(
            "mlx-agx xdma: DRM_IOCTL_PRIME_HANDLE_TO_FD failed: " +
            std::string(std::strerror(rc ? -rc : EIO)));
    }

    TbXdmaReg reg{};
    reg.addr = static_cast<__u64>(prime.fd);
    reg.len = ring_bytes;
    reg.flags = kTbXdmaRegDmaBuf;
    reg.id = 0;
    rc = ioctl_retry_eintr(t->ops_, t->xdma_fd_, kIoctlReg, &reg);
    t->ops_.close_fn(prime.fd); // Registration holds its own dma_buf reference.
    if (rc != 0 || reg.id == 0u) {
        t->close();
        throw std::runtime_error(
            "mlx-agx xdma: TB_XDMA_IOCTL_REG(" + std::to_string(ring_bytes) +
            " bytes) failed: " + std::string(std::strerror(rc ? -rc : EIO)));
    }
    t->reg_id_ = reg.id;

    std::fprintf(
        stderr,
        "[mlx-agx] xdma ready: dev=%s domain=%u speed=%uGbps reg_id=%u ring=%lluB drained=%u\n",
        dev_path.c_str(),
        info.domain_index,
        info.link_speed_gbps,
        t->reg_id_,
        (unsigned long long)ring_bytes,
        sync_req.drained_frames);
    return t;
}

int AgxXdmaTransport::exchange(
    const CommExchangeReq &req,
    void * /*staging_base*/,
    CommExchangeStats *stats_out)
{
    if (xdma_fd_ < 0 || reg_id_ == 0u || failed_) {
        return -EPIPE;
    }
    if (req.len == 0u || req.len > kTbXdmaXregMaxBytes ||
        (req.tx_off % kTbXdmaFrameSize) != 0u || (req.rx_off % kTbXdmaFrameSize) != 0u) {
        return -EINVAL;
    }

    TbXdmaXreg x{};
    x.tx_id = reg_id_;
    x.rx_id = reg_id_;
    x.tx_off = req.tx_off;
    x.rx_off = req.rx_off;
    x.len = req.len;
    x.timeout_ms = req.timeout_ms;
    if (req.has_next && req.next_len > 0u && req.next_len <= kTbXdmaXregMaxBytes &&
        (req.next_rx_off % kTbXdmaFrameSize) == 0u && req.next_rx_off != req.rx_off) {
        x.next_rx_id = reg_id_;
        x.next_rx_off = req.next_rx_off;
        x.next_len = req.next_len;
    }

    // Per tb_xdma_uapi.h: never retry EXCHANGE_REG after any non-EINVAL error,
    // because receive placement becomes undefined (subsequent calls fail EPIPE).
    const int rc = ops_.ioctl_fn(xdma_fd_, kIoctlExchangeReg, &x);
    if (rc != 0) {
        const int err = errno ? errno : EIO;
        if (err != EINVAL) {
            failed_ = true;
        }
        return -err;
    }
    if (stats_out) {
        stats_out->rx_direct = x.rx_direct;
        stats_out->rx_copied = x.rx_copied;
    }
    return 0;
}

void AgxXdmaTransport::close()
{
    if (xdma_fd_ >= 0) {
        if (reg_id_ != 0u && ops_.ioctl_fn) {
            __u32 id = reg_id_;
            const int rc = ioctl_retry_eintr(ops_, xdma_fd_, kIoctlUnreg, &id);
            if (rc == 0) {
                reg_id_ = 0u;
            } else if (rc != -EBUSY) {
                std::fprintf(
                    stderr,
                    "[mlx-agx] xdma TB_XDMA_IOCTL_UNREG failed: %s\n",
                    std::strerror(-rc));
            }
        }
        if (ops_.close_fn) {
            ops_.close_fn(xdma_fd_);
        }
        xdma_fd_ = -1;
        reg_id_ = 0u;
    }
}

} // namespace mlx_agx
