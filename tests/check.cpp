// Copyright (c) 2026 Xiang Li Lab

#include "sobel_kernel.h"
#include "sobel_device.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

constexpr int masks[4][25] = {
    {-1,-2,0,2,1, -4,-8,0,8,4, -6,-12,0,12,6, -4,-8,0,8,4, -1,-2,0,2,1},
    {-1,-4,-6,-4,-1, -2,-8,-12,-8,-2, 0,0,0,0,0, 2,8,12,8,2, 1,4,6,4,1},
    {-6,-4,-1,-2,0, -4,-12,-8,0,2, -1,-8,0,8,1, -2,0,8,12,4, 0,2,1,4,6},
    {0,-2,-1,-4,-6, 2,0,-8,-12,-4, 1,8,0,-8,-1, 4,12,8,0,-2, 6,4,1,2,0}
};

enum Pattern { randomGray, constant, step };

bool check(int w, int h, int gap = 0, Pattern pattern = randomGray) {
    const int pitch = w + 4 + gap, stride = w + gap;
    std::vector<unsigned char> input(pitch * (h+4)), out[5];
    std::mt19937 rng(42);
    for (int y = 0; y < h+4; ++y)
        for (int x = 0; x < w+4; ++x) {
            auto& v = input[y*pitch+x];
            if (pattern == constant) v = 97;
            else if (pattern == step) v = x < w/2+2 ? 0 : 255;
            else v = rng() % (y < h/2 ? 48 : 256);
        }

    for (auto& channel : out) channel.resize(stride * h, 0xa5);
    sobel_kernel(input.data(), out[0].data(), out[1].data(), out[2].data(), out[3].data(),
                 out[4].data(), w, h, gap ? pitch : 0, gap ? stride : 0);

    if (!gap && w <= 129 && h <= 128) {
        const size_t step = sobel_device_stride(w), bytes = 5 * step * h;
        unsigned char *src = nullptr, *dst = nullptr;
        if (cudaMalloc(&src, input.size()) != cudaSuccess || cudaMalloc(&dst, bytes) != cudaSuccess)
            return false;
        std::vector<unsigned char> result(bytes);
        if (cudaMemcpy(src, input.data(), input.size(), cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
        cudaStream_t stream;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            return false;
        for (auto method : {SobelPath::Rows, SobelPath::Partial, SobelPath::Auto}) {
            if (cudaMemsetAsync(dst, 0xa5, bytes, stream) != cudaSuccess)
                return false;
            sobel_launch(src, dst, w, h, method, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess ||
                cudaMemcpy(result.data(), dst, bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                return false;
            for (int k = 0; k < 5; ++k)
                for (int y = 0; y < h; ++y)
                    for (size_t x = 0; x < step; ++x)
                        if (result[(k * h + y) * step + x] != (x < size_t(w) ? out[k][y * w + x] : 0xa5))
                            return false;
        }
        cudaStreamDestroy(stream);
        cudaFree(src);
        cudaFree(dst);
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < stride; ++x) {
            int expected[5] = {}, energy = 0;
            for (int k = 0; k < 4 && x < w; ++k) {
                int g = 0;
                for (int i = 0; i < 25; ++i)
                    g += masks[k][i] * input[(y+i/5)*pitch + x+i%5];
                energy += g*g;
                expected[k+1] = std::min(255, std::abs(g)/8);
            }
            expected[0] = std::min(255, int(std::sqrt(energy)/64));
            for (int k = 0; k < 5; ++k) {
                const int want = x < w ? expected[k] : 0xa5;
                const int got = out[k][y*stride+x];
                if (got != want) {
                    std::cerr << w << 'x' << h << " plane " << k << " at (" << x << ',' << y
                              << ") expected " << want << ", got " << got << '\n';
                    return false;
                }
            }
        }
    }
    return true;
}

int main() {
    const int sizes[][2] = {{1,1}, {1,19}, {19,1}, {2,2}, {3,7}, {4,8}, {5,9},
                            {31,7}, {32,8}, {33,9}, {127,15}, {128,16}, {129,17},
                            {512,512}, {1024,1024}, {1919,1079}, {1920,1080}, {1,65535*8+1}};
    for (auto& size : sizes)
        if (!check(size[0], size[1])) return 1;
    return !(check(73, 39, 11) && check(31, 17, 5, constant) && check(37, 11, 0, step));
}
