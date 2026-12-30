// Copyright (c) 2026 Xiang Li Lab (modifications)

#include "sobel_kernel.h"
#include "sobel_device.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace {
constexpr unsigned columns = 32, rows = 8, warps = 4;

__host__ __device__ size_t device_stride(unsigned width) {
    return width < columns ? width : (width + columns - 1) / columns * columns;
}

struct Row {
    int dx, smooth, delta, outer, inner;
};

__device__ Row horizontal(const unsigned char* p, unsigned right) {
    const int a = p[0], e = p[right];
    const unsigned lane = threadIdx.x & 3;
    const int b = __shfl_sync(0xffffffffu, lane < 1 ? e : a, (lane+1) & 3, 4);
    const int c = __shfl_sync(0xffffffffu, lane < 2 ? e : a, (lane+2) & 3, 4);
    const int d = __shfl_sync(0xffffffffu, lane < 3 ? e : a, (lane+3) & 3, 4);
    return {e-a + 2*(d-b), a+e + 4*(b+d) + 6*c, d-b,
            3*(a+b+d+e) + c, a+e + 6*(b+d) + 8*c};
}

__device__ int display_magnitude(int energy) {
    const float q = float(energy >> 12) + 0.5f;
    return min(255, int(q * rsqrtf(q)));
}

__global__ void sobel(const unsigned char* __restrict__ input, unsigned char* __restrict__ output,
                      unsigned width, unsigned height) {
    const unsigned start = (blockIdx.x * warps + threadIdx.y) * columns;
    if (start >= width) return;
    const unsigned x = start + threadIdx.x;
    const size_t pitch = width + 4;
    const size_t stride = device_stride(width), plane = stride * height;
    const unsigned left = min(x, width + 3), right = min(4u, width + 3 - left);
    const auto* column = input + left;
    for (unsigned top = blockIdx.y * rows; top < height; top += gridDim.y * rows) {
        const auto* base = column + size_t(top) * pitch;
        const unsigned char* line[rows+4];
        #pragma unroll
        for (unsigned j = 0; j < rows+4; ++j)
            line[j] = top+j < height+4 ? base + j*pitch : base;
        Row a = horizontal(line[0], right), b = horizontal(line[1], right);
        Row c = horizontal(line[2], right), d = horizontal(line[3], right);
        #pragma unroll
        for (unsigned i = 0; i < rows; ++i) {
            const Row e = horizontal(line[i+4], right);
            if (x < width && top+i < height) {
                const int gx = a.dx + 4*b.dx + 6*c.dx + 4*d.dx + e.dx;
                const int gy = e.smooth - a.smooth + 2*(d.smooth - b.smooth);
                const int even = e.outer - a.outer + d.inner - b.inner;
                const int odd = 3*(a.dx+b.dx+d.dx+e.dx) + c.dx
                              - 5*(a.delta+e.delta) + 6*c.delta;
                const int gd = even + odd, gt = even - odd;
                const int energy = gx*gx + gy*gy + gd*gd + gt*gt;
                const size_t p = size_t(top+i) * stride + x;
                output[p]           = display_magnitude(energy);
                output[plane+p]     = min(255, abs(gx) >> 3);
                output[2*plane+p]   = min(255, abs(gy) >> 3);
                output[3*plane+p]   = min(255, abs(gd) >> 3);
                output[4*plane+p]   = min(255, abs(gt) >> 3);
            }
            a = b;
            b = c;
            c = d;
            d = e;
        }
    }
}

// The four entries are the unfinished responses of the next four output rows.
// The diagonal responses share the sum and difference terms until the last row.
__global__ void partial_sobel(const unsigned char* __restrict__ input, unsigned char* __restrict__ out,
                              unsigned width, unsigned height) {
    const unsigned start = (blockIdx.x * warps + threadIdx.y) * columns;

    const unsigned x = start + threadIdx.x;
    const unsigned left = min(x, width + 3), right = min(4u, width + 3 - left);
    const unsigned pitch = width + 4;
    const int stride = device_stride(width), plane = stride * height;
    const unsigned top = blockIdx.y * rows;
    int4 pending[4] = {};
#pragma unroll
    for (unsigned i = 0; i < rows + 4; i++) {
        const Row a = horizontal(input + min(top + i, height + 3) * pitch + left, right);
        const int three = 3 * a.dx, outer = three - 5 * a.delta;
        const int4 end = pending[0];
        pending[0] = {pending[1].x + 4 * a.dx, pending[1].y + 2 * a.smooth, pending[1].z + a.inner,
                      pending[1].w + three};
        pending[1] = {pending[2].x + 6 * a.dx, pending[2].y, pending[2].z, pending[2].w + a.dx + 6 * a.delta};
        pending[2] = {pending[3].x + 4 * a.dx, pending[3].y - 2 * a.smooth, pending[3].z - a.inner,
                      pending[3].w + three};
        pending[3] = {a.dx, -a.smooth, -a.outer, outer};
        if (i >= 4 && x < width && top + i - 4 < height) {
            const int gx = end.x + a.dx, gy = end.y + a.smooth;
            const int even = end.z + a.outer, odd = end.w + outer;
            const int gd = even + odd, gt = even - odd;
            const int p = (top + i - 4) * stride + x;
            out[p] = display_magnitude(gx * gx + gy * gy + gd * gd + gt * gt);
            out[plane + p] = min(255, abs(gx) >> 3);
            out[2 * plane + p] = min(255, abs(gy) >> 3);
            out[3 * plane + p] = min(255, abs(gd) >> 3);
            out[4 * plane + p] = min(255, abs(gt) >> 3);
        }
    }
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
} // namespace

std::size_t sobel_device_stride(int width) {
    if (width <= 0)
        throw std::invalid_argument("Invalid width");
    return device_stride(width);
}

void sobel_launch(const unsigned char* input, unsigned char* data, int width, int height, SobelPath path,
                  cudaStream_t stream) {
    if (!input || !data || data == input || width <= 0 || height <= 0)
        throw std::invalid_argument("Expected separate input and output buffers");
    if (device_stride(width) > SIZE_MAX / 5 / height)
        throw std::overflow_error("Output too large");
    const unsigned grid_y = std::min(65535u, (unsigned(height) - 1) / rows + 1);
    const dim3 grid((width - 1) / (columns * warps) + 1, grid_y);
    if (path == SobelPath::Auto && size_t(width) * height <= 1280 * 720) {
        // Small images do not amortize the partial-sum setup on discrete GPUs.
        int device, integrated;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device));
        if (!integrated || size_t(width) * height < 16384)
            path = SobelPath::Rows;
    }
    // The faster 32-bit address arithmetic is only valid for bounded planes.
    if ((path == SobelPath::Auto || path == SobelPath::Partial) &&
        (height > 65535 * int(rows) || device_stride(width) * height > 2147483647u / 5 ||
         (size_t(width) + 4) * (size_t(height) + 4) > 0xffffffffu))
        path = SobelPath::Rows;
    if (path == SobelPath::Rows)
        sobel<<<grid, dim3(columns, warps), 0, stream>>>(input, data, width, height);
    else if (path == SobelPath::Partial || path == SobelPath::Auto)
        partial_sobel<<<grid, dim3(columns, warps), 0, stream>>>(input, data, width, height);
    else
        throw std::invalid_argument("Unknown Sobel path");
    check(cudaGetLastError());
}

void sobel_kernel(const unsigned char* padded, unsigned char* magnitude, unsigned char* x, unsigned char* y,
                  unsigned char* d, unsigned char* dt, int width, int height, size_t input_stride,
                  size_t output_stride) {
    if (!padded || !magnitude || !x || !y || !d || !dt || width <= 0 || height <= 0)
        throw std::invalid_argument("Expected nonempty input and five output buffers");
    const size_t w = width, h = height, pitch = w+4;
    if (!input_stride) input_stride = pitch;
    if (!output_stride) output_stride = w;
    if (input_stride < pitch || output_stride < w)
        throw std::invalid_argument("Row stride is smaller than the row width");
    const size_t input_bytes = pitch * (h+4), stride = device_stride(width), plane = stride * h;
    if (plane > (SIZE_MAX - input_bytes) / 5)
        throw std::overflow_error("Image is too large");

    unsigned char* data = nullptr;
    check(cudaMalloc(&data, input_bytes + 5*plane));
    std::unique_ptr<unsigned char, decltype(&cudaFree)> buffer(data, cudaFree);
    auto* input = data + 5*plane;
    check(cudaMemcpy2D(input, pitch, padded, input_stride, pitch, h+4, cudaMemcpyHostToDevice));
    sobel_launch(input, data, width, height);
    for (auto* dst : {magnitude, x, y, d, dt}) {
        check(cudaMemcpy2D(dst, output_stride, data, stride, w, h, cudaMemcpyDeviceToHost));
        data += plane;
    }
}
