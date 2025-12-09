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

#define IMAGE_SIZE 1024        
#define GRID_X 4*2+2    
#define GRID_Y 128

#define WRAP 32


double cpuSecond() {
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return ((double)tp.tv_sec * 1000 + (double)tp.tv_usec * 1.e-3);
}


__global__ void sobelOnGPU(
    unsigned char *data,
    unsigned char *out,
    unsigned char *out_x,
    unsigned char *out_y,
    unsigned char *out_1,
    unsigned char *out_3,
    int W, 
    int H)
{
    unsigned int numberblock = (IMAGE_SIZE / GRID_Y);
    unsigned int col         = threadIdx.x + blockIdx.x * blockDim.x;
    unsigned int row         = threadIdx.y + blockIdx.y * blockDim.y;
    unsigned int row_g       = row * numberblock;
    unsigned int laneID      = threadIdx.x & 0x1f;
    unsigned int warpID      = (col >> 5) * 28;
    unsigned int C           = W + 4;   // padded pitch

    int mySum_X[5], mySum_Y[5], mySum_1[5], mySum_2[5], mySum[5];
    int gx = 0;
    int gy = 0;
    int g1 = 0;
    int g3 = 0;
    unsigned char temp = 0;

      mySum_Y[0] = data[(row_g + 0) * C + warpID + laneID];
    mySum_Y[1] = data[(row_g + 1) * C + warpID + laneID];
    mySum_Y[2] = data[(row_g + 2) * C + warpID + laneID];
    mySum_Y[3] = data[(row_g + 3) * C + warpID + laneID];
    mySum_Y[4] = data[(row_g + 4) * C + warpID + laneID];

    mySum_X[0] = -mySum_Y[0] - 2*__shfl_down_sync(1, mySum_Y[0], 1, WRAP) 
                 + 2*__shfl_down_sync(1, mySum_Y[0], 3, WRAP) 
                 + __shfl_down_sync(1, mySum_Y[0], 4, WRAP);
    
    mySum_X[1] = -mySum_Y[1] - 2*__shfl_down_sync(1, mySum_Y[1], 1, WRAP) 
                 + 2*__shfl_down_sync(1, mySum_Y[1], 3, WRAP) 
                 + __shfl_down_sync(1, mySum_Y[1], 4, WRAP);
    
    mySum_X[2] = -mySum_Y[2] - 2*__shfl_down_sync(1, mySum_Y[2], 1, WRAP) 
                 + 2*__shfl_down_sync(1, mySum_Y[2], 3, WRAP) 
                 + __shfl_down_sync(1, mySum_Y[2], 4, WRAP);
    
    mySum_X[3] = -mySum_Y[3] - 2*__shfl_down_sync(1, mySum_Y[3], 1, WRAP) 
                 + 2*__shfl_down_sync(1, mySum_Y[3], 3, WRAP) 
                 + __shfl_down_sync(1, mySum_Y[3], 4, WRAP);
    
    mySum_X[4] = -mySum_Y[4] - 2*__shfl_down_sync(1, mySum_Y[4], 1, WRAP) 
                 + 2*__shfl_down_sync(1, mySum_Y[4], 3, WRAP) 
                 + __shfl_down_sync(1, mySum_Y[4], 4, WRAP);

      mySum_2[0] = -mySum_Y[0] - 4*__shfl_down_sync(1, mySum_Y[0], 1, WRAP) 
                 - 6*__shfl_down_sync(1, mySum_Y[0], 2, WRAP) 
                 - 4*__shfl_down_sync(1, mySum_Y[0], 3, WRAP) 
                 - __shfl_down_sync(1, mySum_Y[0], 4, WRAP);
    
    mySum_2[1] = -mySum_Y[1] - 4*__shfl_down_sync(1, mySum_Y[1], 1, WRAP) 
                 - 6*__shfl_down_sync(1, mySum_Y[1], 2, WRAP) 
                 - 4*__shfl_down_sync(1, mySum_Y[1], 3, WRAP) 
                 - __shfl_down_sync(1, mySum_Y[1], 4, WRAP);
    
    mySum_2[2] = -mySum_Y[2] - 4*__shfl_down_sync(1, mySum_Y[2], 1, WRAP) 
                 - 6*__shfl_down_sync(1, mySum_Y[2], 2, WRAP) 
                 - 4*__shfl_down_sync(1, mySum_Y[2], 3, WRAP) 
                 - __shfl_down_sync(1, mySum_Y[2], 4, WRAP);
    
    mySum_2[3] = -mySum_Y[3] - 4*__shfl_down_sync(1, mySum_Y[3], 1, WRAP) 
                 - 6*__shfl_down_sync(1, mySum_Y[3], 2, WRAP) 
                 - 4*__shfl_down_sync(1, mySum_Y[3], 3, WRAP) 
                 - __shfl_down_sync(1, mySum_Y[3], 4, WRAP);
    
    mySum_2[4] = -mySum_Y[4] - 4*__shfl_down_sync(1, mySum_Y[4], 1, WRAP) 
                 - 6*__shfl_down_sync(1, mySum_Y[4], 2, WRAP) 
                 - 4*__shfl_down_sync(1, mySum_Y[4], 3, WRAP) 
                 - __shfl_down_sync(1, mySum_Y[4], 4, WRAP);

    mySum_1[0] = __shfl_down_sync(1, mySum_Y[0], 3, WRAP) 
                 - __shfl_down_sync(1, mySum_Y[0], 1, WRAP);
    
    mySum_1[1] = __shfl_down_sync(1, mySum_Y[1], 3, WRAP) 
                 - __shfl_down_sync(1, mySum_Y[1], 1, WRAP);
    
    mySum_1[2] = __shfl_down_sync(1, mySum_Y[2], 3, WRAP) 
                 - __shfl_down_sync(1, mySum_Y[2], 1, WRAP);
    
    mySum_1[3] = __shfl_down_sync(1, mySum_Y[3], 3, WRAP) 
                 - __shfl_down_sync(1, mySum_Y[3], 1, WRAP);
    
    mySum_1[4] = __shfl_down_sync(1, mySum_Y[4], 3, WRAP) 
                 - __shfl_down_sync(1, mySum_Y[4], 1, WRAP);

    mySum[0] = -3*mySum_Y[0] - 3*__shfl_down_sync(1, mySum_Y[0], 1, WRAP) 
               - __shfl_down_sync(1, mySum_Y[0], 2, WRAP) 
               - 3*__shfl_down_sync(1, mySum_Y[0], 3, WRAP) 
               - 3*__shfl_down_sync(1, mySum_Y[0], 4, WRAP);
    
    mySum[1] = -mySum_Y[1] - 6*__shfl_down_sync(1, mySum_Y[1], 1, WRAP) 
               - 8*__shfl_down_sync(1, mySum_Y[1], 2, WRAP) 
               - 6*__shfl_down_sync(1, mySum_Y[1], 3, WRAP) 
               - __shfl_down_sync(1, mySum_Y[1], 4, WRAP);
    
    mySum[2] = -mySum_Y[2] - 6*__shfl_down_sync(1, mySum_Y[2], 1, WRAP) 
               - 8*__shfl_down_sync(1, mySum_Y[2], 2, WRAP) 
               - 6*__shfl_down_sync(1, mySum_Y[2], 3, WRAP) 
               - __shfl_down_sync(1, mySum_Y[2], 4, WRAP);
    
    mySum[3] = -mySum_Y[3] - 6*__shfl_down_sync(1, mySum_Y[3], 1, WRAP) 
               - 8*__shfl_down_sync(1, mySum_Y[3], 2, WRAP) 
               - 6*__shfl_down_sync(1, mySum_Y[3], 3, WRAP) 
               - __shfl_down_sync(1, mySum_Y[3], 4, WRAP);
    
    mySum[4] = -3*mySum_Y[4] - 3*__shfl_down_sync(1, mySum_Y[4], 1, WRAP) 
               - __shfl_down_sync(1, mySum_Y[4], 2, WRAP) 
               - 3*__shfl_down_sync(1, mySum_Y[4], 3, WRAP) 
               - 3*__shfl_down_sync(1, mySum_Y[4], 4, WRAP);

    temp = data[(row_g + 5) * C + warpID + laneID];

    gx = mySum_X[0] + 4*mySum_X[1] + 6*mySum_X[2] + 4*mySum_X[3] + mySum_X[4];
    gy = mySum_2[0] + 2*mySum_2[1] - 2*mySum_2[3] - mySum_2[4];
    
    g1 = mySum[0] + (3*mySum_X[0] - 5*mySum_1[0]) 
         + mySum[1] + (3*mySum_X[1]) 
         + (mySum_X[2] + 6*mySum_1[2]) 
         - mySum[3] + 3*mySum_X[3] 
         - mySum[4] + (3*mySum_X[4] - 5*mySum_1[4]);
    
    g3 = mySum[0] - (3*mySum_X[0] - 5*mySum_1[0]) 
         + mySum[1] - (3*mySum_X[1]) 
         - (mySum_X[2] + 6*mySum_1[2]) 
         - mySum[3] - 3*mySum_X[3] 
         - mySum[4] - (3*mySum_X[4] - 5*mySum_1[4]);

    if (blockIdx.x < GRID_X - 1) {
        if (laneID < 28) {
            out_x[(row_g) * W + warpID + laneID] = abs(gx) >> 3;
            out_y[(row_g) * W + warpID + laneID] = abs(gy) >> 3;
            out_1[(row_g) * W + warpID + laneID] = abs(g1) >> 3;
            out_3[(row_g) * W + warpID + laneID] = abs(g3) >> 3;
            out[(row_g) * W + warpID + laneID] = (abs(gx) + abs(gy) + abs(g1) + abs(g3)) >> 6;
        }
    } else {
        if (col < 584 * (IMAGE_SIZE / 512) && laneID < 28) {
            out_x[(row_g) * W + warpID + laneID] = abs(gx) >> 3;
            out_y[(row_g) * W + warpID + laneID] = abs(gy) >> 3;
            out_1[(row_g) * W + warpID + laneID] = abs(g1) >> 3;
            out_3[(row_g) * W + warpID + laneID] = abs(g3) >> 3;
            out[(row_g) * W + warpID + laneID] = (abs(gx) + abs(gy) + abs(g1) + abs(g3)) >> 6;
        }
    }

    int index_Y  = 0;
    int index_Y1 = 0;
    int index_Y2 = 0;
    int index_Y3 = 0;
    int index_Y4 = 0;

    #pragma unroll
    for (int i = 1; i < numberblock; i++) {
        index_Y  = (i - 1) % 5;
        index_Y1 = i % 5;
        index_Y2 = (i + 1) % 5;
        index_Y3 = (i + 2) % 5;
        index_Y4 = (i + 3) % 5;

        mySum_Y[index_Y] = temp;
        temp = data[(row_g + i + 5) * C + warpID + laneID];

        mySum_X[index_Y] = -mySum_Y[index_Y] 
                           - 2*__shfl_down_sync(1, mySum_Y[index_Y], 1, WRAP) 
                           + 2*__shfl_down_sync(1, mySum_Y[index_Y], 3, WRAP) 
                           + __shfl_down_sync(1, mySum_Y[index_Y], 4, WRAP);

         mySum_2[index_Y] = -mySum_Y[index_Y] 
                           - 4*__shfl_down_sync(1, mySum_Y[index_Y], 1, WRAP) 
                           - 6*__shfl_down_sync(1, mySum_Y[index_Y], 2, WRAP) 
                           - 4*__shfl_down_sync(1, mySum_Y[index_Y], 3, WRAP) 
                           - __shfl_down_sync(1, mySum_Y[index_Y], 4, WRAP);

        mySum_1[index_Y] = __shfl_down_sync(1, mySum_Y[index_Y], 3, WRAP) 
                           - __shfl_down_sync(1, mySum_Y[index_Y], 1, WRAP);

        mySum[index_Y] = -3*mySum_Y[index_Y] 
                         - 3*__shfl_down_sync(1, mySum_Y[index_Y], 1, WRAP) 
                         - __shfl_down_sync(1, mySum_Y[index_Y], 2, WRAP) 
                         - 3*__shfl_down_sync(1, mySum_Y[index_Y], 3, WRAP) 
                         - 3*__shfl_down_sync(1, mySum_Y[index_Y], 4, WRAP);

        mySum[index_Y1] = -3*mySum_Y[index_Y1] 
                          - 3*__shfl_down_sync(1, mySum_Y[index_Y1], 1, WRAP) 
                          - __shfl_down_sync(1, mySum_Y[index_Y1], 2, WRAP) 
                          - 3*__shfl_down_sync(1, mySum_Y[index_Y1], 3, WRAP) 
                          - 3*__shfl_down_sync(1, mySum_Y[index_Y1], 4, WRAP);

        mySum[index_Y4] = -mySum_Y[index_Y4] 
                          - 6*__shfl_down_sync(1, mySum_Y[index_Y4], 1, WRAP) 
                          - 8*__shfl_down_sync(1, mySum_Y[index_Y4], 2, WRAP) 
                          - 6*__shfl_down_sync(1, mySum_Y[index_Y4], 3, WRAP) 
                          - __shfl_down_sync(1, mySum_Y[index_Y4], 4, WRAP);
        gx = mySum_X[index_Y1] + 4*mySum_X[index_Y2] + 6*mySum_X[index_Y3] 
             + 4*mySum_X[index_Y4] + mySum_X[index_Y];
        
        gy = mySum_2[index_Y1] + 2*mySum_2[index_Y2] - 2*mySum_2[index_Y4] 
             - mySum_2[index_Y];

        g1 = mySum[index_Y1] + (3*mySum_X[index_Y1] - 5*mySum_1[index_Y1]) 
             + mySum[index_Y2] + (3*mySum_X[index_Y2]) 
             + (mySum_X[index_Y3] + 6*mySum_1[index_Y3]) 
             - mySum[index_Y4] + 3*mySum_X[index_Y4] 
             - mySum[index_Y] + (3*mySum_X[index_Y] - 5*mySum_1[index_Y]);

        g3 = mySum[index_Y1] - (3*mySum_X[index_Y1] - 5*mySum_1[index_Y1]) 
             + mySum[index_Y2] - (3*mySum_X[index_Y2]) 
             - (mySum_X[index_Y3] + 6*mySum_1[index_Y3]) 
             - mySum[index_Y4] - 3*mySum_X[index_Y4] 
             - mySum[index_Y] - (3*mySum_X[index_Y] - 5*mySum_1[index_Y]);
        if (blockIdx.x < GRID_X - 1) {
            if (laneID < 28) {
                out_x[(row_g + i) * W + warpID + laneID] = abs(gx) >> 3;
                out_y[(row_g + i) * W + warpID + laneID] = abs(gy) >> 3;
                out_1[(row_g + i) * W + warpID + laneID] = abs(g1) >> 3;
                out_3[(row_g + i) * W + warpID + laneID] = abs(g3) >> 3;
                out[(row_g + i) * W + warpID + laneID] = (abs(gx) + abs(gy) + abs(g1) + abs(g3)) >> 6;
            }
        } else {
            if (col < 584 * (IMAGE_SIZE / 512) && laneID < 28) {
                out_x[(row_g + i) * W + warpID + laneID] = abs(gx) >> 3;
                out_y[(row_g + i) * W + warpID + laneID] = abs(gy) >> 3;
                out_1[(row_g + i) * W + warpID + laneID] = abs(g1) >> 3;
                out_3[(row_g + i) * W + warpID + laneID] = abs(g3) >> 3;
                out[(row_g + i) * W + warpID + laneID] = (abs(gx) + abs(gy) + abs(g1) + abs(g3)) >> 6;
            }
        }
    }
}
void sobel_kernel(
    unsigned char *data1,
    unsigned char *G_result,
    unsigned char *G_x,
    unsigned char *G_y,
    unsigned char *G_1,
    unsigned char *G_3,
    int W,
    int H)
{

    unsigned char *out   = NULL;
    unsigned char *out_x = NULL;
    unsigned char *out_y = NULL;
    unsigned char *out_1 = NULL;
    unsigned char *out_3 = NULL;
    unsigned char *data  = NULL;

    const int border = 2;
    const size_t padded_size = static_cast<size_t>(W + 2 * border) * 
                               static_cast<size_t>(H + 2 * border);

    cudaMalloc((void**)&data,   (W + 4) * (H + 4) * sizeof(unsigned char));
    cudaMalloc((void**)&out,    W * H * sizeof(unsigned char));
    cudaMalloc((void**)&out_x,  W * H * sizeof(unsigned char));
    cudaMalloc((void**)&out_y,  W * H * sizeof(unsigned char));
    cudaMalloc((void**)&out_1,  W * H * sizeof(unsigned char));
    cudaMalloc((void**)&out_3,  W * H * sizeof(unsigned char));

    cudaMemcpy(data, data1, (W + 4) * (H + 4) * sizeof(unsigned char), 
               cudaMemcpyHostToDevice);

    dim3 block(BLOCK_X, BLOCK_Y);
    dim3 grid(GRID_X, GRID_Y);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < 100; i++) {
        sobelOnGPU<<<grid, block>>>(data, out, out_x, out_y, out_1, out_3, W, H);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    float avg_time = milliseconds / 100;

    printf("\n=== Performance ===\n");
    printf("Kernel runtime: %.4f ms\n", avg_time);
    printf("Throughput: %.2f MPix/s\n", (W * H) / (avg_time * 1000.0));
    printf("Bandwidth Utilization: %.2f GB/s\n", 
           (padded_size + 5 * W * H) / (avg_time * 1e6));

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaMemcpy(G_result, out,   W * H * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaMemcpy(G_x,      out_x, W * H * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaMemcpy(G_y,      out_y, W * H * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaMemcpy(G_1,      out_1, W * H * sizeof(unsigned char), cudaMemcpyDeviceToHost);
    cudaMemcpy(G_3,      out_3, W * H * sizeof(unsigned char), cudaMemcpyDeviceToHost);

    cudaFree(out);
    cudaFree(out_x);
    cudaFree(out_y);
    cudaFree(out_1);
    cudaFree(out_3);
    cudaFree(data);

    cudaDeviceSynchronize();
    cudaProfilerStop();
}
