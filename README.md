# Multi-Directional Sobel

A CUDA implementation of the 5×5 Sobel operator for horizontal, vertical and diagonal edge detection.

## Publication

[Multi-directional Sobel operator kernel on GPUs](https://doi.org/10.1016/j.jpdc.2023.03.004)<br>
Qiong Chang, Xiang Li, Yun Li, Jun Miyazaki<br>
*Journal of Parallel and Distributed Computing*, 177, 160–170, 2023.

## Requirements

- NVIDIA GPU and CUDA Toolkit
- C++17 compiler and CMake 3.22 or later
- OpenCV 4 with `core` and `imgcodecs` for the CLI. Use `-DSOBEL_CLI=OFF` to build without OpenCV.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Usage

Single image

```sh
./build/sobel image.png result
```

Batch of images

```sh
for file in images/*.png; do
    ./build/sobel "$file" "results/$(basename "$file" .png)"
done
```

Each output directory contains five 8-bit grayscale BMPs, one for the gradient magnitude and one for each of the four directions.

## CUDA API

Link against `sobel_kernel`. The host API selects the kernel by image size and GPU. Pad the input by two pixels on each side using `BORDER_REFLECT_101`. Each output holds `width × height` bytes.

```cpp
#include "sobel_kernel.h"

void detect(const unsigned char* padded, unsigned char* magnitude,
            unsigned char* x, unsigned char* y, unsigned char* d1,
            unsigned char* d2, int width, int height) {
    sobel_kernel(padded, magnitude, x, y, d1, d2, width, height);
}
```

For GPU buffers, use `sobel_launch` in [sobel_device.h](src/sobel_device.h). Allocate five output planes with `sobel_device_stride(width)` bytes per row.

## Benchmark

Profile the Sobel kernel with NVIDIA Nsight Systems.

```sh
nsys profile --trace=cuda --sample=none --stats=true ./build/sobel image.png result
```

## Citation

```bibtex
@article{chang2023sobel,
  author  = {Chang, Qiong and Li, Xiang and Li, Yun and Miyazaki, Jun},
  title   = {Multi-directional {Sobel} operator kernel on {GPUs}},
  journal = {Journal of Parallel and Distributed Computing},
  year    = {2023},
  volume  = {177},
  pages   = {160--170},
  doi     = {10.1016/j.jpdc.2023.03.004}
}
```
