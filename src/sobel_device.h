#pragma once
#include <cuda_runtime.h>
#include <cstddef>

enum class SobelPath { Auto, Rows, Partial };

// Device input is an (h+4) x (w+4) padded byte image with no row gaps.
// Output holds five consecutive byte planes (magnitude, x, y, d1, d2).
// Each plane has h rows with the pitch returned by sobel_device_stride.
std::size_t sobel_device_stride(int width);
void sobel_launch(const unsigned char* padded, unsigned char* planes, int width, int height,
                  SobelPath path = SobelPath::Auto, cudaStream_t stream = nullptr);
