### Multi-directional Sobel

Apply a 5×5 Sobel operator in CUDA. The program writes five BMP images containing the gradient magnitude and the horizontal, vertical and two diagonal responses.

[Multi-directional Sobel Operator Kernel on GPUs](https://doi.org/10.1016/j.jpdc.2023.03.004)<br>
Qiong Chang, Xiang Li, Yun Li, Jun Miyazaki<br>
*Journal of Parallel and Distributed Computing, 177, 160–170, 2023*

This version extends [SobelGPU_5x5](https://github.com/changqiong/SobelGPU_5x5) with changes to the CUDA kernel and image handling, plus CPU reference tests. See [NOTICE](NOTICE) for attribution.

#### Build and test

Use CMake 3.24 or later, the CUDA Toolkit and a CUDA-capable NVIDIA GPU. Install OpenCV 4 with the core and imgcodecs modules.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

#### Generate edge maps

```sh
./build/sobel image.png result
```
