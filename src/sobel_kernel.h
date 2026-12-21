// Copyright (c) 2026 Xiang Li Lab (modifications)

#pragma once
#include <cstddef>

void sobel_kernel(const unsigned char* padded, unsigned char* magnitude,
                  unsigned char* x, unsigned char* y, unsigned char* d, unsigned char* dt,
                  int width, int height, std::size_t input_stride = 0,
                  std::size_t output_stride = 0);
