# Multi-directional 5×5 Sobel Operator on GPU

This repository provides an optimized CUDA implementation of a multi-directional 5×5 Sobel operator ([paper](https://www.sciencedirect.com/science/article/abs/pii/S0743731523000400)), including horizontal, vertical, and diagonal edge detection.

---

## Input Example
<img src="./input/lena.jpg" alt="Orignal Image" width="20%">
Lena

## Output Example
<img src="./result/output_x.bmp" alt="Filtered Image" width="20%"><img src="./result/output_y.bmp" alt="Filtered Image" width="20%"><img src="./result/output_diagonal1.bmp" alt="Filtered Image" width="20%"><img src="./result/output_diagonal2.bmp" alt="Filtered Image" width="20%"><img src="./result/output_mag.bmp" alt="Filtered Image" width="20%">
&emsp;&emsp;&emsp;Vertical&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;Horizontal&emsp;&emsp;&emsp;&emsp;&emsp;&emsp;Diagonal (UR-LL)&emsp;&emsp;&emsp;Diagonal (UL-LR)&emsp;&emsp;&emsp;Combined

## ✨ Features

- Optimized 5×5 multi-directional Sobel kernels 

- CUDA implementation using:

  → warp-level primitives

  → separable convolution structure

  → fully parallel memory access pattern


- Outputs:

  → output_mag.bmp – combined magnitude

  → output_x.bmp – horizontal gradient

  → output_y.bmp – vertical gradient

  → output_d1.bmp – diagonal-1 gradient

  → output_d2.bmp – diagonal-2 gradient

  → time.txt – runtime records

- Running time stored in time.txt
---

## 📂 Repository Structure
```
SobelGPU_5x5/
│── src/
│   │── main.cpp
│   │── sobel_kernel.cu # Main GPU kernels
│   │── sobel_kernel.h
├── input/  # input images
├── result/  # bmp images and runtime record
│── CMakeLists.txt
│── LICENSE
│── README.md
```


---

## 📦 Requirements

- **CUDA**

-- Tested on CUDA 12.x

-- Works on any NVIDIA GPU supporting CUDA and warp shuffle operations.

- **OpenCV**

-- Required for image loading and saving.

-- Tested on OpenCV 4.10.0
   (Other 4.x versions should also work.)

- **CMake**

-- CMake ≥ 3.10

---

## 🔧 Build Project

```bash
mkdir build
cd build
cmake ..
make -j
```
## 🚀 Running SobelGPU_5x5
Run: 
```bash
./sobel
```
> ⚠️ Change the architecture number to match your GPU in `CMakeLists.txt`. 
> ⚠️ This code serves as a demonstration and includes some hard-coded parameters. To make it suitable for images of any size, the related parameters should be modified accordingly.

## Reference 
```bibtex
@article{chang2023multi,
  title={Multi-directional Sobel operator kernel on GPUs},
  author={Chang, Qiong and Li, Xiang and Li, Yun and Miyazaki, Jun},
  journal={Journal of parallel and distributed computing},
  volume={177},
  pages={160--170},
  year={2023},
  publisher={Elsevier}
}
}
```


## 📜 License — MIT
This project is released under the [MIT License](LICENSE).