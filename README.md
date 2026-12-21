# 四方向 5×5 Sobel（CUDA）

根据 Chang 等人的 [Multi-directional Sobel operator kernel on GPUs](https://doi.org/10.1016/j.jpdc.2023.03.004) 实现。基于 [SobelGPU_5x5 的 44511a4](https://github.com/changqiong/SobelGPU_5x5/tree/44511a4) 修复了固定尺寸、边界越界、warp 掩码、幅值公式和 8 位回绕问题。保留 warp 内数据交换和滑动窗口行复用。

## 编译和运行

需要 CMake 3.24+、C++17、CUDA、NVIDIA GPU 和 OpenCV 4 开发包。在本目录运行，输入路径换成自己的图片。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/sobel /path/to/image.png result
```

默认按本机 GPU 编译。交叉编译或工具链不支持 `native` 时，在配置命令中指定目标架构，例如 `-DCMAKE_CUDA_ARCHITECTURES=89`。

程序以 8 位灰度读取图片，四边用 `BORDER_REFLECT_101` 扩展两像素。第二个参数默认为当前目录下的 `result`。输出五张与原图等大的 BMP，同名文件会被覆盖。

| 文件 | 8 位显示值 |
| --- | --- |
| `output_x.bmp`、`output_y.bmp`、`output_diagonal1.bmp`、`output_diagonal2.bmp` | 按式（3）分别计算 Gx、Gy、Gd、Gdt，各取绝对值除以 8 |
| `output_mag.bmp` | 按式（4）用原始梯度计算 `sqrt(Gx² + Gy² + Gd² + Gdt²)`，再除以 64 |

除数沿用原程序的显示尺度。结果统一向下取整，超过 255 的值截为 255。

## 内核实现

每个 warp 处理 32 列、8 行。每组 4 个线程各读两端的像素，用 3 次 shuffle 取得中间的像素。这样 32 个线程都能写出结果，行方向的中间值也可以复用。宽度至少为 32 时，显存中的输出行按 32 字节对齐，主机端只接收有效像素。

设四方向梯度的平方和为 E。对 8 位幅值，先算 `k = E >> 12`，再取 `sqrt(k)` 的整数部分，等价于对 `sqrt(E) / 64` 向下取整。内核用区间中点 `k + 0.5` 计算平方根，避免倒平方根近似在完全平方数处向下误取一档。

## 本机内核计时

2026-12-21 在 RTX 4090、CUDA 13.1 上用 `nvcc -O3 -arch=sm_89` 编译。两版都按式（4）计算并写出五张图。优化前为本地修复版，每个 warp 输出 28 列。测试使用固定随机灰度输入，预热后复用显存，按随机顺序交替测量 51 轮。CUDA Events 只包围内核启动序列，每轮 256 次，4K 每轮 64 次。表中为每轮平均耗时的中位数，不含分配、图像传输和文件读写。

| 尺寸 | 优化前（μs） | 优化后（μs） | 加速比 |
| --- | ---: | ---: | ---: |
| 512×512 | 4.503 | 2.727 | 1.65× |
| 1024×1024 | 10.499 | 5.231 | 2.01× |
| 1919×1079 | 18.948 | 8.672 | 2.18× |
| 1920×1080 | 18.724 | 8.660 | 2.16× |
| 3840×2160 | 70.255 | 31.632 | 2.22× |

## 接口和验证

[`sobel_kernel`](src/sobel_kernel.h) 接受主机内存中的单通道 8 位图。宽高 W、H 为正，输入含边界，大小为 (W+4) × (H+4)。输出按幅值、X、Y、D、Dt 的顺序提供五个独立的 W × H 缓冲区。最后两个可选参数分别是输入和五张输出共用的每行字节数，默认紧密排列。内存需求随像素数增长。

[回归测试](tests/check.cpp) 在 CPU 上直接套用四个 5×5 矩阵，逐像素比对五张图，覆盖小图、分块边界、非连续行、常量图、黑白阶跃和随机图。

```bash
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 ./build/check_sobel
```

## 版权与来源

Copyright (c) 2026 Xiang Li Lab

以上版权声明适用于本版本的修改和新增内容。原作者署名与源码许可声明见 [NOTICE](NOTICE)。上游仓库的 [LICENSE](LICENSE) 标为 MIT，原源码文件头标为 [GPL-3.0-or-later](COPYING)。本仓库保留两处声明。
