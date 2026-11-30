#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

// 保存 Letterbox 的几何变换信息
struct LetterBoxInfo {
    float scale = 1.0f;

    int padLeft = 0;
    int padTop = 0;

    int originalWidth = 0;
    int originalHeight = 0;
};

int main() {
    // ========== 1. 基本配置 ==========
    const std::string imagePath = "/home/yq/my_project/hik/samples/test/imgs/test01.jpg";

    constexpr int inputWidth = 640;
    constexpr int inputHeight = 640;

    // ========== 2. 读取原始图片 ==========
    cv::Mat image = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (image.empty()) {
        std::cerr << "Failed to load image.\n";
        return 1;
    }

    std::cout << "Original image: " << image.cols << " x " << image.rows << '\n';

    // ========== 3. Letterbox ==========
    LetterBoxInfo info;

    info.originalWidth = image.cols;
    info.originalHeight = image.rows;

    // 计算缩放比例，保持宽高比
    info.scale = std::min(
        static_cast<float>(inputWidth) / image.cols,
        static_cast<float>(inputHeight) / image.rows
    );

    // 计算缩放后的尺寸
    int resizedWidth = std::round(image.cols * info.scale);
    int resizedHeight = std::round(image.rows * info.scale);

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(resizedWidth, resizedHeight), 0, 0, cv::INTER_LINEAR);

    // 计算填充尺寸
    int padWidth = inputWidth - resizedWidth;
    int padHeight = inputHeight - resizedHeight;

    // 左右、上下尽可能均匀分配
    info.padLeft = padWidth / 2;
    info.padTop = padHeight / 2;

    int padRight = padWidth - info.padLeft;
    int padBottom = padHeight - info.padTop;

    // 使用灰色填充
    cv::Mat letterboxed;

    cv::copyMakeBorder(
        resized,
        letterboxed,
        info.padTop,
        padBottom,
        info.padLeft,
        padRight,
        cv::BORDER_CONSTANT,
        cv::Scalar(114, 114, 114)
    );

    std::cout << "\n========== Letterbox ==========\n";
    std::cout << "Scale: " << info.scale << '\n';
    std::cout << "Resized: " << resizedWidth << " x " << resizedHeight << '\n';
    std::cout << "Padding: "
              << "Left=" << info.padLeft << " Top=" << info.padTop << " Right=" << padRight
              << " Bottom=" << padBottom << '\n';
    std::cout << "Final image: " << letterboxed.cols << " x " << letterboxed.rows << '\n';

    // ========== 4. BGR -> RGB ==========
    cv::Mat rgb;
    cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);

    // ========== 5. HWC -> CHW + 归一化 ==========
    const std::size_t planeSize = static_cast<std::size_t>(inputWidth) * inputHeight;

    // N=1，因此只需要存储 C*H*W
    std::vector<float> inputTensor(3 * planeSize);

    for (int y = 0; y < inputHeight; ++y) {
        const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);

        for (int x = 0; x < inputWidth; ++x) {
            const cv::Vec3b& pixel = row[x];

            // RGB 三个通道分别存储
            inputTensor[0 * planeSize + y * inputWidth + x] = pixel[0] / 255.0f;
            inputTensor[1 * planeSize + y * inputWidth + x] = pixel[1] / 255.0f;
            inputTensor[2 * planeSize + y * inputWidth + x] = pixel[2] / 255.0f;
        }
    }

    // ========== 6. 检查结果 ==========
    auto [minIt, maxIt] = std::minmax_element(inputTensor.begin(), inputTensor.end());

    std::cout << "\n========== Tensor ==========\n";
    std::cout << "Shape: [1, 3, " << inputHeight << ", " << inputWidth << "]\n";
    std::cout << "Elements: " << inputTensor.size() << '\n';
    std::cout << "Min: " << *minIt << '\n';
    std::cout << "Max: " << *maxIt << '\n';

    // ========== 7. 可视化 Letterbox 结果 ==========
    cv::imshow("Original", image);
    cv::imshow("Letterbox", letterboxed);

    cv::waitKey(0);
    cv::destroyAllWindows();

    return 0;
}
