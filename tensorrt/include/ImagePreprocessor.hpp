#pragma once

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace hik {

// 保存 Letterbox 的坐标变换信息
struct LetterboxInfo {
    int originalWidth = 0;
    int originalHeight = 0;

    int inputWidth = 0;
    int inputHeight = 0;

    int resizedWidth = 0;
    int resizedHeight = 0;

    int padLeft = 0;
    int padTop = 0;
    int padRight = 0;
    int padBottom = 0;

    float scale = 1.0f;
};

// 保存预处理结果
struct PreprocessedImage {
    std::vector<float> tensor;
    LetterboxInfo letterbox;
};

// 图像预处理器
class ImagePreprocessor {
public:
    // 构造函数
    explicit ImagePreprocessor(
        int inputWidth = 640,
        int inputHeight = 640,
        const cv::Scalar& padColor = cv::Scalar(114, 114, 114)
    ):
        inputWidth_(inputWidth),
        inputHeight_(inputHeight),
        padColor_(padColor) {
        if (inputWidth_ <= 0 || inputHeight_ <= 0)
            throw std::invalid_argument("Invalid input dimensions");
    }

    // 执行完整预处理
    PreprocessedImage process(const cv::Mat& image) const {
        if (image.empty())
            throw std::invalid_argument("Input image is empty");

        if (image.type() != CV_8UC3)
            throw std::invalid_argument("Expected CV_8UC3 BGR image");

        // 1. 获取原始图像尺寸
        const int originalWidth = image.cols;
        const int originalHeight = image.rows;

        // 2. 计算缩放比例
        const float scale = std::min(
            static_cast<float>(inputWidth_) / originalWidth,
            static_cast<float>(inputHeight_) / originalHeight
        );

        // 3. 计算缩放后的图像尺寸
        const int resizedWidth =
            std::clamp(static_cast<int>(std::round(originalWidth * scale)), 1, inputWidth_);

        const int resizedHeight =
            std::clamp(static_cast<int>(std::round(originalHeight * scale)), 1, inputHeight_);

        // 4. 计算需要填充的区域
        const int totalPadWidth = inputWidth_ - resizedWidth;
        const int totalPadHeight = inputHeight_ - resizedHeight;

        // 与 Ultralytics Letterbox 的边界取整方式保持一致
        const int padLeft = static_cast<int>(std::round(totalPadWidth / 2.0f - 0.1f));

        const int padTop = static_cast<int>(std::round(totalPadHeight / 2.0f - 0.1f));

        const int padRight = totalPadWidth - padLeft;
        const int padBottom = totalPadHeight - padTop;

        // 5. Resize
        cv::Mat resized;

        cv::resize(image, resized, cv::Size(resizedWidth, resizedHeight), 0, 0, cv::INTER_LINEAR);

        // 6. Letterbox Padding
        cv::Mat letterboxed;
        cv::copyMakeBorder(
            resized,
            letterboxed,
            padTop,
            padBottom,
            padLeft,
            padRight,
            cv::BORDER_CONSTANT,
            padColor_
        );

        // 7. 创建 NCHW FP32 Tensor
        const std::size_t planeSize = static_cast<std::size_t>(inputWidth_) * inputHeight_;

        PreprocessedImage result;

        result.tensor.resize(3 * planeSize);

        // 8. BGR -> RGB，同时 HWC -> CHW，归一化
        constexpr float normalization = 1.0f / 255.0f;

        for (int y = 0; y < inputHeight_; ++y) {
            const cv::Vec3b* row = letterboxed.ptr<cv::Vec3b>(y);

            for (int x = 0; x < inputWidth_; ++x) {
                const cv::Vec3b& pixel = row[x];
                const std::size_t index = static_cast<std::size_t>(y) * inputWidth_ + x;

                // RGB 顺序
                result.tensor[index] = pixel[2] * normalization;
                result.tensor[planeSize + index] = pixel[1] * normalization;
                result.tensor[2 * planeSize + index] = pixel[0] * normalization;
            }
        }

        // 9. 保存坐标变换信息
        result.letterbox.originalWidth = originalWidth;
        result.letterbox.originalHeight = originalHeight;

        result.letterbox.inputWidth = inputWidth_;
        result.letterbox.inputHeight = inputHeight_;

        result.letterbox.resizedWidth = resizedWidth;
        result.letterbox.resizedHeight = resizedHeight;

        result.letterbox.padLeft = padLeft;
        result.letterbox.padTop = padTop;
        result.letterbox.padRight = padRight;
        result.letterbox.padBottom = padBottom;

        result.letterbox.scale = scale;

        return result;
    }

    // 获取模型输入尺寸
    int getInputWidth() const {
        return inputWidth_;
    }

    int getInputHeight() const {
        return inputHeight_;
    }

private:
    int inputWidth_;
    int inputHeight_;

    cv::Scalar padColor_;
};

} // namespace hik
