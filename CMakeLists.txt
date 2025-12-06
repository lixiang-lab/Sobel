
cmake_minimum_required(VERSION 3.16.3)
project(sobel)
find_package( OpenCV REQUIRED )
find_package( CUDA REQUIRED )

set(
     CUDA_NVCC_FLAGS
     ${CUDA_NVCC_FLAGS};
     -O3 -lineinfo
     -gencode=arch=compute_75,code=sm_75
     )

include_directories(${OpenCV_INCLUDE_DIRS})
message(${OpenCV_INCLUDE_DIRS})

cuda_add_executable(
     sobel
     ./src/sobel_kernel.cu ./src/main.cpp)

target_link_libraries( sobel ${OpenCV_LIBS} )


