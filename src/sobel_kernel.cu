/**
   This file is part of SobelGPU_5x5. (https://github.com/changqiong/SobelGPU_5x5.git).

   Copyright (c) 2025 Qiong Chang.

   SobelGPU_5x5 is free software: you can redistribute it and/or modify
   it under the terms of the GNU General Public License as published by
   the Free Software Foundation, either version 3 of the License, or
   any later version.

   SobelGPU_5x5 is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU General Public License for more details.

   You should have received a copy of the GNU General Public License
   along with SobelGPU_5x5.  If not, see <http://www.gnu.org/licenses/>.
**/


#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <sys/time.h>

#define BLOCK_X 128
#define BLOCK_Y 1

#define GRID_X ((W+BLOCK_X-1)/BLOCK_X+1)	
#define GRID_Y 128

#define WARP_SIZE 32

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error at %s:%d: %s\n",                       \
                    __FILE__, __LINE__, cudaGetErrorString(err__));            \
            return;                                                            \
        }                                                                      \
    } while (0)


double cpuSecond(){
	struct timeval tp;
	gettimeofday(&tp,NULL);
	return ((double)tp.tv_sec*1000 + (double)tp.tv_usec*1.e-3);
}


__device__ __forceinline__ unsigned full_mask() {
    return 0xFFFFFFFFu;
}

__device__ __forceinline__
int conv_1x5(int v0, const int k[5]) {
    unsigned mask = full_mask();

    int v1 = __shfl_down_sync(mask, v0, 1, WARP_SIZE);
    int v2 = __shfl_down_sync(mask, v0, 2, WARP_SIZE);
    int v3 = __shfl_down_sync(mask, v0, 3, WARP_SIZE);
    int v4 = __shfl_down_sync(mask, v0, 4, WARP_SIZE);

    return k[0] * v0 + k[1] * v1 + k[2] * v2 + k[3] * v3 + k[4] * v4;
}

__device__ __constant__ int K_X[5]   = { -1, -2,  0,  2,  1 };

__device__ __constant__ int K_Y[5]   = { -1, -4, -6, -4, -1 };

__device__ __constant__ int K_D1[5][5] = {
    // row0
    { -6,  -4, -1, -2,  0 },
    // row1
    { -4, -12, -8,  0,  2 },
    // row2
    { -1,  -8,  0,  8,  1 },
    // row3
    { -2,   0,  8, 12,  4 },
    // row4
    {  0,   2,  1,  4,  6 }
};

__device__ __constant__ int K_D2[5][5] = {
    // row0
    {  0,  -2, -1, -4, -6 },
    // row1
    {  2,   0, -8,-12, -4 },
    // row2
    {  1,   8,  0, -8, -1 },
    // row3
    {  4,  12,  8,  0, -2 },
    // row4
    {  6,   4,  1,  2,  0 }
};

__device__ __forceinline__ int conv_x_1x5(int v) {
    return conv_1x5(v, K_X);
}

__device__ __forceinline__ int conv_y_1x5(int v) {
    return conv_1x5(v, K_Y);
}

__device__ __forceinline__ int conv_diag1(int row_id, int v) {
    return conv_1x5(v, K_D1[row_id]);
}

__device__ __forceinline__ int conv_diag2(int row_id, int v) {
    return conv_1x5(v, K_D2[row_id]);
}

__device__ __forceinline__
void store_outputs_row(
    int row_offset, int W, int col, int laneID,
    int gx, int gy, int g_d1, int g_d2,
    unsigned char* out,
    unsigned char* out_x,
    unsigned char* out_y,
    unsigned char* out_d1,
    unsigned char* out_d2,
    unsigned int row_g,
    unsigned int warpID){
    if (laneID >= 28) return;

    const int x   = warpID + laneID;
    const int idx = (row_g + row_offset) * W + x;

    if (blockIdx.x < GRID_X - 1) {
        out_x[idx] = static_cast<unsigned char>(abs(gx) >> 3);
        out_y[idx] = static_cast<unsigned char>(abs(gy) >> 3);
        out_d1[idx] = static_cast<unsigned char>(abs(g_d1) >> 3);
        out_d2[idx] = static_cast<unsigned char>(abs(g_d2) >> 3);
        out[idx]   = static_cast<unsigned char>((abs(gx) + abs(gy) + abs(g_d1) + abs(g_d2)) >> 4);
    } else {
        if (col < 584 * (W / 512)) {
            out_x[idx] = static_cast<unsigned char>(abs(gx) >> 3);
            out_y[idx] = static_cast<unsigned char>(abs(gy) >> 3);
            out_d1[idx] = static_cast<unsigned char>(abs(g_d1) >> 3);
            out_d2[idx] = static_cast<unsigned char>(abs(g_d2) >> 3);
            out[idx]   = static_cast<unsigned char>((abs(gx) + abs(gy) + abs(g_d1) + abs(g_d2)) >> 4);
        }
    }
}

__global__ void sobelOnGPU(unsigned char *data,
                           unsigned char *out,
                           unsigned char *out_x,
                           unsigned char *out_y,
                           unsigned char *out_d1,
                           unsigned char *out_d2,
                           int W, int H){
    const unsigned int numberblock = (W / GRID_Y);

    const unsigned int col    = threadIdx.x + blockIdx.x * blockDim.x;
    const unsigned int row    = threadIdx.y + blockIdx.y * blockDim.y;
    const unsigned int row_g  = row * numberblock;
    const unsigned int laneID = threadIdx.x & 0x1f;
    const unsigned int warpID = (col >> 5) * 28;

    const unsigned int C = W + 4;   // padded pitch

    int mySum_Y[5];
    int mySum_X[5];
    int mySum_2[5];
    int mySum_1[5];
    int mySum[5];

    int gx = 0, gy = 0, g_d1 = 0, g_d2 = 0;

    mySum_Y[0] = data[(row_g + 0) * C + warpID + laneID];
    mySum_Y[1] = data[(row_g + 1) * C + warpID + laneID];
    mySum_Y[2] = data[(row_g + 2) * C + warpID + laneID];
    mySum_Y[3] = data[(row_g + 3) * C + warpID + laneID];
    mySum_Y[4] = data[(row_g + 4) * C + warpID + laneID];

#pragma unroll
    for (int r = 0; r < 5; ++r) {
        mySum_X[r] = conv_x_1x5(mySum_Y[r]);
        mySum_2[r] = conv_y_1x5(mySum_Y[r]);
        mySum_1[r] = conv_diag1(r, mySum_Y[r]);
        mySum[r]   = conv_diag2(r, mySum_Y[r]);
    }

    unsigned char temp = data[(row_g + 5) * C + warpID + laneID];

    gx = mySum_X[0] + 4 * mySum_X[1] + 6 * mySum_X[2] + 4 * mySum_X[3] + mySum_X[4];
    gy = mySum_2[0] + 2 * mySum_2[1] - 2 * mySum_2[3] -       mySum_2[4];

    g_d1 = mySum_1[0] + mySum_1[1] + mySum_1[2] + mySum_1[3] + mySum_1[4];
    g_d2 = mySum[0]   + mySum[1]   + mySum[2]   + mySum[3]   + mySum[4];

    store_outputs_row(0, W, col, laneID,
                      gx, gy, g_d1, g_d2,
                      out, out_x, out_y, out_d1, out_d2,
                      row_g, warpID);

    int index_Y  = 0;
    int index_Y1 = 0;
    int index_Y2 = 0;
    int index_Y3 = 0;
    int index_Y4 = 0;

#pragma unroll
    for (int i = 1; i < numberblock; ++i)
    {
        index_Y  = (i - 1) % 5;
        index_Y1 = i       % 5;
        index_Y2 = (i + 1) % 5;
        index_Y3 = (i + 2) % 5;
        index_Y4 = (i + 3) % 5;

        mySum_Y[index_Y] = temp;
        temp = data[(row_g + i + 5) * C + warpID + laneID];

        mySum_X[index_Y] = conv_x_1x5(mySum_Y[index_Y]);
        mySum_2[index_Y] = conv_y_1x5(mySum_Y[index_Y]);

        mySum_1[index_Y1] = conv_diag1(0, mySum_Y[index_Y1]);
        mySum_1[index_Y2] = conv_diag1(1, mySum_Y[index_Y2]);
        mySum_1[index_Y3] = conv_diag1(2, mySum_Y[index_Y3]);
        mySum_1[index_Y4] = conv_diag1(3, mySum_Y[index_Y4]);
        mySum_1[index_Y ] = conv_diag1(4, mySum_Y[index_Y ]);

        mySum[index_Y1] = conv_diag2(0, mySum_Y[index_Y1]);
        mySum[index_Y2] = conv_diag2(1, mySum_Y[index_Y2]);
        mySum[index_Y3] = conv_diag2(2, mySum_Y[index_Y3]);
        mySum[index_Y4] = conv_diag2(3, mySum_Y[index_Y4]);
        mySum[index_Y ] = conv_diag2(4, mySum_Y[index_Y ]);

        gx = mySum_X[index_Y1]
           + 4 * mySum_X[index_Y2]
           + 6 * mySum_X[index_Y3]
           + 4 * mySum_X[index_Y4]
           +     mySum_X[index_Y];

        gy = mySum_2[index_Y1]
           + 2 * mySum_2[index_Y2]
           - 2 * mySum_2[index_Y4]
           -     mySum_2[index_Y];

        g_d1 = mySum_1[index_Y1]
           + mySum_1[index_Y2]
           + mySum_1[index_Y3]
           + mySum_1[index_Y4]
           + mySum_1[index_Y];

        g_d2 = mySum[index_Y1]
           + mySum[index_Y2]
           + mySum[index_Y3]
           + mySum[index_Y4]
           + mySum[index_Y];


        store_outputs_row(i, W, col, laneID,
                          gx, gy, g_d1, g_d2,
                          out, out_x, out_y, out_d1, out_d2,
                          row_g, warpID);
    }
}


void sobel_kernel(unsigned char *data,
                  unsigned char *G_result,
                  unsigned char *G_x,
                  unsigned char *G_y,
                  unsigned char *G_d1,
                  unsigned char *G_d2,
                  int W,
                  int H){
    const int    border      = 2;
    const size_t padded_size = static_cast<size_t>(W + 2 * border) *
                               static_cast<size_t>(H + 2 * border);
    const size_t img_size    = static_cast<size_t>(W) *
                               static_cast<size_t>(H);

    unsigned char *d_in   = nullptr;
    unsigned char *d_out  = nullptr;
    unsigned char *d_outx = nullptr;
    unsigned char *d_outy = nullptr;
    unsigned char *d_outd1= nullptr;
    unsigned char *d_outd2= nullptr;

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_in),
                          padded_size * sizeof(unsigned char)));

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_out),
                          img_size * sizeof(unsigned char)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_outx),
                          img_size * sizeof(unsigned char)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_outy),
                          img_size * sizeof(unsigned char)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_outd1),
                          img_size * sizeof(unsigned char)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&d_outd2),
                          img_size * sizeof(unsigned char)));

    CUDA_CHECK(cudaMemcpy(d_in,
                          data,
                          padded_size * sizeof(unsigned char),
                          cudaMemcpyHostToDevice));

    dim3 block(BLOCK_X, BLOCK_Y);
    dim3 grid (GRID_X, GRID_Y);

    constexpr int kIterations = 100;

    double t_start = cpuSecond();

    for (int i = 0; i < kIterations; ++i) {
        sobelOnGPU<<<grid, block>>>(
            d_in,
            d_out,
            d_outx,
            d_outy,
            d_outd1,
            d_outd2,
            W,
            H
        );
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    double time_used = cpuSecond() - t_start;

    CUDA_CHECK(cudaGetLastError());

    FILE *fp = fopen("../result/time.txt", "a+");
    if (fp != nullptr) {
        fprintf(fp, "%lf\n", time_used/kIterations);
        fclose(fp);
    }

    CUDA_CHECK(cudaMemcpy(G_result,
                          d_out,
                          img_size * sizeof(unsigned char),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(G_x,
                          d_outx,
                          img_size * sizeof(unsigned char),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(G_y,
                          d_outy,
                          img_size * sizeof(unsigned char),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(G_d1,
                          d_outd1,
                          img_size * sizeof(unsigned char),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(G_d2,
                          d_outd2,
                          img_size * sizeof(unsigned char),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_outx));
    CUDA_CHECK(cudaFree(d_outy));
    CUDA_CHECK(cudaFree(d_outd1));
    CUDA_CHECK(cudaFree(d_outd2));

    CUDA_CHECK(cudaDeviceSynchronize());
}
