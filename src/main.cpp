// Copyright (c) 2026 Xiang Li Lab (modifications)

#include "sobel_kernel.h"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: sobel INPUT [OUTPUT_DIR]\n";
        return 2;
    }
    try {
        const cv::Mat image = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
        if (image.empty()) throw std::runtime_error("Cannot read input image");
        cv::Mat padded, out[5];
        cv::copyMakeBorder(image, padded, 2, 2, 2, 2, cv::BORDER_REFLECT_101);
        for (auto& m : out) m.create(image.size(), CV_8UC1);
        sobel_kernel(padded.data, out[0].data, out[1].data, out[2].data, out[3].data,
                     out[4].data, image.cols, image.rows, padded.step);

        const std::filesystem::path dir = argc == 3 ? argv[2] : "result";
        std::filesystem::create_directories(dir);
        const char* names[] = {"mag", "x", "y", "diagonal1", "diagonal2"};
        for (int i = 0; i < 5; ++i) {
            const auto path = (dir / (std::string("output_") + names[i] + ".bmp")).string();
            if (!cv::imwrite(path, out[i])) throw std::runtime_error("Cannot write " + path);
        }
    } catch (const std::exception& e) {
        std::cerr << "sobel: " << e.what() << '\n';
        return 1;
    }
}
