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

#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>

#include <opencv2/opencv.hpp>
#include "sobel_kernel.h" 

namespace sobel_like {
enum class GradientDirection {
    Magnitude,      
    Horizontal,    
    Vertical,     
    DiagonalMajor, 
    DiagonalMinor
};

struct GradientSet {
    cv::Mat magnitude;
    cv::Mat horizontal;
    cv::Mat vertical;
    cv::Mat diagonal_major;
    cv::Mat diagonal_minor;
};


inline GradientSet compute_gradients_all(const cv::Mat& padded_input){
    if (padded_input.empty() || padded_input.channels() != 1) {
        throw std::invalid_argument("padded_input must be a non-empty single-channel image.");
    }

    const int border = 2;
    const int height = padded_input.rows - 2 * border;
    const int width  = padded_input.cols - 2 * border;

    if (height <= 0 || width <= 0) {
        throw std::invalid_argument("padded_input is too small for the specified border.");
    }

    const std::size_t num_pixels = static_cast<std::size_t>(width) * height;


    std::vector<std::uint8_t> buffer_mag(num_pixels);
    std::vector<std::uint8_t> buffer_x(num_pixels);
    std::vector<std::uint8_t> buffer_y(num_pixels);
    std::vector<std::uint8_t> buffer_d1(num_pixels);
    std::vector<std::uint8_t> buffer_d2(num_pixels);

    unsigned char* input_data = padded_input.data;
    unsigned char* g_mag      = buffer_mag.data();
    unsigned char* g_x        = buffer_x.data();
    unsigned char* g_y        = buffer_y.data();
    unsigned char* g_d1       = buffer_d1.data();
    unsigned char* g_d2       = buffer_d2.data();


    sobel_kernel(input_data, g_mag, g_x, g_y, g_d1, g_d2, width, height);

    GradientSet result;
 
    result.magnitude      = cv::Mat(height, width, CV_8UC1, g_mag).clone();
    result.horizontal     = cv::Mat(height, width, CV_8UC1, g_x  ).clone();
    result.vertical       = cv::Mat(height, width, CV_8UC1, g_y  ).clone();
    result.diagonal_major = cv::Mat(height, width, CV_8UC1, g_d1 ).clone();
    result.diagonal_minor = cv::Mat(height, width, CV_8UC1, g_d2 ).clone();

    return result;
}

/// 高层接口：用“方向变量”选择其中一个方向
inline cv::Mat compute_gradient(const cv::Mat& padded_input,
                                GradientDirection direction){
    GradientSet all = compute_gradients_all(padded_input);

    switch (direction) {
    case GradientDirection::Magnitude:
        return all.magnitude;
    case GradientDirection::Horizontal:
        return all.horizontal;
    case GradientDirection::Vertical:
        return all.vertical;
    case GradientDirection::DiagonalMajor:
        return all.diagonal_major;
    case GradientDirection::DiagonalMinor:
        return all.diagonal_minor;
    default:
        throw std::runtime_error("Unknown gradient direction.");
    }
}

} // namespace sobel_like

int main(){
    const std::string input_path = "../input/lena.jpg";

    cv::Mat img = cv::imread(input_path, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        std::cerr << "Failed to load image: " << input_path << std::endl;
        return EXIT_FAILURE;
    }

    const int border = 2;
    cv::Mat img_padded;
    cv::copyMakeBorder(
        img,
        img_padded,
        border, border,
        border, border,
        cv::BORDER_REFLECT_101
    );


    sobel_like::GradientSet g =
        sobel_like::compute_gradients_all(img_padded);

    cv::imshow("Magnitude",          g.magnitude);
    cv::imshow("Horizontal",         g.horizontal);
    cv::imshow("Vertical",           g.vertical);
    cv::imshow("Diagonal (UL-LR)",   g.diagonal_major);
    cv::imshow("Diagonal (UR-LL)",   g.diagonal_minor);

    cv::imwrite("../result/output_mag.bmp",        g.magnitude);
    cv::imwrite("../result/output_x.bmp",          g.horizontal);
    cv::imwrite("../result/output_y.bmp",          g.vertical);
    cv::imwrite("../result/output_diagonal1.bmp",  g.diagonal_major);
    cv::imwrite("../result/output_diagonal2.bmp",  g.diagonal_minor);

    cv::waitKey(0);
    return EXIT_SUCCESS;
}
