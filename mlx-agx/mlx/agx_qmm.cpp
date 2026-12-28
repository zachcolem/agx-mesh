// SPDX-License-Identifier: MIT
#include "agx_qmm.h"

#include <mlx/allocator.h>
#include <mlx/backend/cpu/encoder.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mlx::core;

namespace mlx_agx {

namespace {

const char *q4_kernel_name(mx::Dtype dt)
{
    if (dt == mx::float32) return "affine4_qmv_f32";
    if (dt == mx::bfloat16) return "affine4_qmv_bf16";
    if (dt == mx::float16) return "affine4_qmv_f16";
    throw std::invalid_argument("mlx-agx: affine4 QMM supports float32, bfloat16, and float16");
}

class AgxAffineQ4Primitive final : public mx::Primitive {
public:
    AgxAffineQ4Primitive(mx::Stream stream, std::shared_ptr<AgxDevice> dev, uint32_t m, uint32_t n, uint32_t k)
        : mx::Primitive(stream), dev_(std::move(dev)), m_(m), n_(n), k_(k) {}

    const char *name() const override { return "AgxAffineQ4Matmul"; }

    void eval_cpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override
    {
        dispatch_agx(inputs, outputs, /*on_cpu_encoder=*/true);
    }

    void eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) override
    {
        // On a GPU-enabled omarchy-mlx build with DMA-BUF sharing, this entry
        // point dispatches directly on GPU VAs without host staging copies.
        dispatch_agx(inputs, outputs, /*on_cpu_encoder=*/false);
    }

private:
    void run_now(const void *x_ptr, size_t x_bytes,
                 const void *w_ptr, size_t w_bytes,
                 const void *s_ptr, size_t s_bytes,
                 const void *b_ptr, size_t b_bytes,
                 void *y_ptr, size_t y_bytes,
                 mx::Dtype dt) const
    {
        AgxBuffer bw = dev_->alloc(w_bytes);
        AgxBuffer bx = dev_->alloc(x_bytes);
        AgxBuffer by = dev_->alloc(y_bytes);
        AgxBuffer bs = dev_->alloc(s_bytes);
        AgxBuffer bb = dev_->alloc(b_bytes);

        auto release = [&]() {
            dev_->free(bb);
            dev_->free(bs);
            dev_->free(by);
            dev_->free(bx);
            dev_->free(bw);
        };

        try {
            std::memcpy(bw.cpu, w_ptr, w_bytes);
            std::memcpy(bx.cpu, x_ptr, x_bytes);
            std::memcpy(bs.cpu, s_ptr, s_bytes);
            std::memcpy(bb.cpu, b_ptr, b_bytes);

            struct ba_args args{};
            args.buffers[0] = bw.gpu_va;
            args.buffers[1] = bx.gpu_va;
            args.buffers[2] = by.gpu_va;
            args.buffers[3] = bs.gpu_va;
            args.buffers[4] = bb.gpu_va;
            args.push[0] = k_;
            args.push[1] = n_;
            args.push[2] = m_;
            args.push[3] = 0u;
            // 2 subgroups x 4 rows/subgroup = 8 output rows per workgroup along X.
            args.groups[0] = (n_ + 7u) / 8u;
            args.groups[1] = m_;
            args.groups[2] = 1u;

            dev_->dispatch_sync(q4_kernel_name(dt), args);
            std::memcpy(y_ptr, by.cpu, y_bytes);
        } catch (...) {
            release();
            throw;
        }
        release();
    }

    void dispatch_agx(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs, bool on_cpu_encoder)
    {
        auto &out = outputs.at(0);
        out.set_data(mx::allocator::malloc(out.nbytes()));

        const auto &x = inputs[0];
        const auto &w = inputs[1];
        const auto &s = inputs[2];
        const auto &b = inputs[3];

        auto task = [dev = dev_,
                     m = m_,
                     n = n_,
                     k = k_,
                     dt = out.dtype(),
                     x_ptr = x.data<uint8_t>(),
                     x_bytes = x.nbytes(),
                     w_ptr = w.data<uint8_t>(),
                     w_bytes = w.nbytes(),
                     s_ptr = s.data<uint8_t>(),
                     s_bytes = s.nbytes(),
                     b_ptr = b.data<uint8_t>(),
                     b_bytes = b.nbytes(),
                     y_ptr = out.data<uint8_t>(),
                     y_bytes = out.nbytes(),
                     self = this]() {
            (void)dev;
            (void)m;
            (void)n;
            (void)k;
            self->run_now(x_ptr, x_bytes, w_ptr, w_bytes, s_ptr, s_bytes, b_ptr, b_bytes, y_ptr, y_bytes, dt);
        };

        if (on_cpu_encoder) {
            auto &encoder = mx::cpu::get_command_encoder(stream());
            for (const auto &in : inputs) {
                encoder.set_input_array(in);
            }
            encoder.set_output_array(out);
            // Capture shared_ptr<AgxDevice> and scalar metadata by value; do not
            // capture `this` after eval_cpu returns.
            encoder.dispatch([dev = dev_,
                              m = m_,
                              n = n_,
                              k = k_,
                              dt = out.dtype(),
                              x_ptr = x.data<uint8_t>(),
                              x_bytes = x.nbytes(),
                              w_ptr = w.data<uint8_t>(),
                              w_bytes = w.nbytes(),
                              s_ptr = s.data<uint8_t>(),
                              s_bytes = s.nbytes(),
                              b_ptr = b.data<uint8_t>(),
                              b_bytes = b.nbytes(),
                              y_ptr = out.data<uint8_t>(),
                              y_bytes = out.nbytes()]() {
                AgxBuffer bw = dev->alloc(w_bytes);
                AgxBuffer bx = dev->alloc(x_bytes);
                AgxBuffer by = dev->alloc(y_bytes);
                AgxBuffer bs = dev->alloc(s_bytes);
                AgxBuffer bb = dev->alloc(b_bytes);
                auto cleanup = [&]() {
                    dev->free(bb);
                    dev->free(bs);
                    dev->free(by);
                    dev->free(bx);
                    dev->free(bw);
                };
                try {
                    std::memcpy(bw.cpu, w_ptr, w_bytes);
                    std::memcpy(bx.cpu, x_ptr, x_bytes);
                    std::memcpy(bs.cpu, s_ptr, s_bytes);
                    std::memcpy(bb.cpu, b_ptr, b_bytes);

                    struct ba_args args{};
                    args.buffers[0] = bw.gpu_va;
                    args.buffers[1] = bx.gpu_va;
                    args.buffers[2] = by.gpu_va;
                    args.buffers[3] = bs.gpu_va;
                    args.buffers[4] = bb.gpu_va;
                    args.push[0] = k;
                    args.push[1] = n;
                    args.push[2] = m;
                    args.push[3] = 0u;
                    args.groups[0] = (n + 7u) / 8u;
                    args.groups[1] = m;
                    args.groups[2] = 1u;

                    dev->dispatch_sync(q4_kernel_name(dt), args);
                    std::memcpy(y_ptr, by.cpu, y_bytes);
                } catch (...) {
                    cleanup();
                    throw;
                }
                cleanup();
            });
        } else {
            task();
        }
    }

    std::shared_ptr<AgxDevice> dev_;
    uint32_t m_, n_, k_;
};

} // namespace

mx::array quantized_matmul_q4(
    std::shared_ptr<AgxDevice> dev,
    const mx::array &x,
    const mx::array &w,
    const mx::array &scales,
    const mx::array &biases,
    mx::StreamOrDevice s)
{
    if (!dev) {
        throw std::invalid_argument("mlx-agx: null AgxDevice");
    }
    if (x.ndim() < 1 || w.ndim() != 2 || scales.ndim() != 2 || biases.ndim() != 2) {
        throw std::invalid_argument("mlx-agx: expected x[..., K] and 2D w/scales/biases");
    }
    if (w.dtype() != mx::uint32) {
        throw std::invalid_argument("mlx-agx: packed 4-bit weights must be uint32");
    }
    const mx::Dtype dt = x.dtype();
    (void)q4_kernel_name(dt);
    if (scales.dtype() != dt || biases.dtype() != dt) {
        throw std::invalid_argument("mlx-agx: scales and biases must match x dtype");
    }

    const int64_t k = x.shape(-1);
    const int64_t n = w.shape(0);
    if (k <= 0 || (k % 64) != 0 || n <= 0) {
        throw std::invalid_argument("mlx-agx: K must be a positive multiple of 64 and N > 0");
    }
    if (w.shape(1) != k / 8 || scales.shape(0) != n || scales.shape(1) != k / 64 ||
        biases.shape(0) != n || biases.shape(1) != k / 64) {
        throw std::invalid_argument("mlx-agx: quantized weight/scale/bias shape mismatch");
    }

    const size_t m = x.size() / static_cast<size_t>(k);
    mx::Stream stream = mx::to_stream(s);

    mx::Shape out_shape = x.shape();
    out_shape.back() = static_cast<int>(n);

    std::vector<mx::array> inputs = {
        mx::contiguous(x, false, stream),
        mx::contiguous(w, false, stream),
        mx::contiguous(scales, false, stream),
        mx::contiguous(biases, false, stream),
    };
    return mx::array(
        out_shape,
        dt,
        std::make_shared<AgxAffineQ4Primitive>(
            stream,
            std::move(dev),
            static_cast<uint32_t>(m),
            static_cast<uint32_t>(n),
            static_cast<uint32_t>(k)),
        std::move(inputs));
}

} // namespace mlx_agx
