#include "CudaStream.hpp"
#include "TensorRTModel.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <filesystem>

// 保存 Letterbox 的几何变换信息
struct LetterBoxInfo {
    float scale = 1.0f;

    int padLeft = 0;
    int padTop = 0;

    int originalWidth = 0;
    int originalHeight = 0;
};

// 保存一个解码后的检测结果
struct Detection {
    float x1;
    float y1;
    float x2;
    float y2;

    float confidence;
    int classId;
};

// 计算两个检测框的 IoU
float calculateIoU(const Detection& a, const Detection& b) {
    // 计算交集区域
    const float x1 = std::max(a.x1, b.x1);
    const float y1 = std::max(a.y1, b.y1);
    const float x2 = std::min(a.x2, b.x2);
    const float y2 = std::min(a.y2, b.y2);

    const float intersectionWidth = std::max(0.0f, x2 - x1);
    const float intersectionHeight = std::max(0.0f, y2 - y1);
    const float intersectionArea = intersectionWidth * intersectionHeight;

    // 计算两个检测框各自的面积
    const float areaA = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float areaB = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);

    // 计算并集面积
    const float unionArea = areaA + areaB - intersectionArea;
    if (unionArea <= 0.0f)
        return 0.0f;

    return intersectionArea / unionArea;
}

// 检查 CUDA API 是否执行成功
void checkCuda(cudaError_t ret, const char* message) {
    if (ret != cudaSuccess) {
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(ret));
    }
}

// 图像预处理：Letterbox + RGB + NCHW + 归一化
void preprocessImage(
    const cv::Mat& image,
    std::vector<float>& tensor,
    LetterBoxInfo& info,
    int inputWidth,
    int inputHeight
) {
    if (image.empty())
        throw std::runtime_error("Input image is empty");

    info.originalWidth = image.cols;
    info.originalHeight = image.rows;

    // 1. 计算缩放比例
    info.scale = std::min(
        static_cast<float>(inputWidth) / image.cols,
        static_cast<float>(inputHeight) / image.rows
    );

    int resizedWidth = std::round(image.cols * info.scale);
    int resizedHeight = std::round(image.rows * info.scale);

    // 2. Resize
    cv::Mat resized;

    cv::resize(image, resized, cv::Size(resizedWidth, resizedHeight), 0, 0, cv::INTER_LINEAR);

    // 3. Letterbox 填充
    int padWidth = inputWidth - resizedWidth;
    int padHeight = inputHeight - resizedHeight;

    info.padLeft = padWidth / 2;
    info.padTop = padHeight / 2;

    int padRight = padWidth - info.padLeft;
    int padBottom = padHeight - info.padTop;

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

    // 4. BGR -> RGB
    cv::Mat rgb;

    cv::cvtColor(letterboxed, rgb, cv::COLOR_BGR2RGB);

    // 5. HWC -> CHW，并进行归一化
    const std::size_t planeSize = static_cast<std::size_t>(inputWidth) * inputHeight;

    tensor.resize(3 * planeSize);

    for (int y = 0; y < inputHeight; ++y) {
        const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);

        for (int x = 0; x < inputWidth; ++x) {
            const cv::Vec3b& pixel = row[x];

            const std::size_t index = static_cast<std::size_t>(y) * inputWidth + x;

            tensor[index] = pixel[0] / 255.0f;

            tensor[planeSize + index] = pixel[1] / 255.0f;

            tensor[2 * planeSize + index] = pixel[2] / 255.0f;
        }
    }
}

int main() {
    try {
        // ========== 1. 读取图片 ==========
        const std::string imagePath = "/home/yq/my_project/hik/samples/test/imgs/test01.jpg";
        const std::string enginePath = "models/engine/yolo11m.engine";

        cv::Mat image = cv::imread(imagePath);
        if (image.empty())
            throw std::runtime_error("Failed to load image");
        std::cout << "Original image: " << image.cols << " x " << image.rows << '\n';

        // ========== 2. 加载 TensorRT 模型 ==========
        TensorRTModel model(enginePath);
        model.allocateAndBindIOTensors();

        // 查找输入和输出 Tensor
        const TensorRTModel::TensorInfo* inputTensor = nullptr;
        const TensorRTModel::TensorInfo* outputTensor = nullptr;

        for (const auto& tensor: model.getIOTensors()) {
            if (tensor.mode == nvinfer1::TensorIOMode::kINPUT)
                inputTensor = &tensor;

            if (tensor.mode == nvinfer1::TensorIOMode::kOUTPUT)
                outputTensor = &tensor;
        }

        if (!inputTensor || !outputTensor)
            throw std::runtime_error("Cannot find I/O tensors");

        // 检查当前模型输入格式
        if (inputTensor->dataType != nvinfer1::DataType::kFLOAT
            || outputTensor->dataType != nvinfer1::DataType::kFLOAT)
        {
            throw std::runtime_error("Expected FP32 model");
        }

        const auto& dims = inputTensor->dims;
        if (dims.nbDims != 4 || dims.d[0] != 1 || dims.d[1] != 3 || dims.d[2] <= 0
            || dims.d[3] <= 0) {
            throw std::runtime_error("Unexpected input shape");
        }

        const int inputHeight = dims.d[2];
        const int inputWidth = dims.d[3];

        // ========== 3. 图像预处理 ==========
        std::vector<float> hostInput;
        LetterBoxInfo letterboxInfo;

        preprocessImage(image, hostInput, letterboxInfo, inputWidth, inputHeight);
        if (hostInput.size() * sizeof(float) != inputTensor->bytes)
            throw std::runtime_error("Input tensor size mismatch");

        std::cout << "\n========== 预处理完成 ==========\n";
        std::cout << "Input shape: [1, 3, " << inputHeight << ", " << inputWidth << "]\n";
        std::cout << "Scale: " << letterboxInfo.scale << '\n';
        std::cout << "Padding: Left=" << letterboxInfo.padLeft << " Top=" << letterboxInfo.padTop
                  << '\n';

        // 保存预处理后的图片，方便检查
        cv::Mat resized;
        cv::resize(
            image,
            resized,
            cv::Size(
                std::round(image.cols * letterboxInfo.scale),
                std::round(image.rows * letterboxInfo.scale)
            )
        );

        cv::Mat preview;

        cv::copyMakeBorder(
            resized,
            preview,
            letterboxInfo.padTop,
            inputHeight - resized.rows - letterboxInfo.padTop,
            letterboxInfo.padLeft,
            inputWidth - resized.cols - letterboxInfo.padLeft,
            cv::BORDER_CONSTANT,
            cv::Scalar(114, 114, 114)
        );

        if (!cv::imwrite("results/imgs/letterbox_preview.jpg", preview))
            throw std::runtime_error("Failed to save letterbox preview");

        // ========== 4. 准备 CPU 输出缓冲区 ==========
        if (outputTensor->bytes % sizeof(float) != 0)
            throw std::runtime_error("Invalid output tensor size");

        std::vector<float> hostOutput(outputTensor->bytes / sizeof(float));

        // Stream 在 Host 缓冲区之后创建，
        // 保证异常时先同步 Stream，再释放 Host 内存。
        CudaStream stream;

        // ========== 5. H2D ==========
        checkCuda(
            cudaMemcpyAsync(
                model.getTensorAddress(inputTensor->name),
                hostInput.data(),
                inputTensor->bytes,
                cudaMemcpyHostToDevice,
                stream.get()
            ),
            "H2D transfer failed"
        );
        std::cout << "[OK] H2D transfer submitted.\n";

        // ========== 6. TensorRT 推理 ==========
        if (!model.context().enqueueV3(stream.get()))
            throw std::runtime_error("Inference failed");

        std::cout << "[OK] Inference submitted.\n";

        // ========== 7. D2H ==========
        checkCuda(
            cudaMemcpyAsync(
                hostOutput.data(),
                model.getTensorAddress(outputTensor->name),
                outputTensor->bytes,
                cudaMemcpyDeviceToHost,
                stream.get()
            ),
            "D2H transfer failed"
        );
        std::cout << "[OK] D2H transfer submitted.\n";

        // 等待 GPU 完成所有任务
        stream.synchronize();

        std::cout << "[OK] Stream synchronized.\n";

        // ========== 8. 检查输出 ==========
        std::size_t finiteCount = 0;

        for (float value: hostOutput) {
            if (std::isfinite(value))
                ++finiteCount;
        }

        if (finiteCount != hostOutput.size())
            throw std::runtime_error("Output contains non-finite values");

        const auto [minIt, maxIt] = std::minmax_element(hostOutput.begin(), hostOutput.end());

        std::cout << "\n========== 推理结果 ==========\n";
        std::cout << "Output shape: ";
        for (int i = 0; i < outputTensor->dims.nbDims; ++i)
            std::cout << outputTensor->dims.d[i] << ' ';

        std::cout << "\n";
        std::cout << "Elements: " << hostOutput.size() << '\n';
        std::cout << "Min: " << *minIt << '\n';
        std::cout << "Max: " << *maxIt << '\n';

        std::cout << "\n[OK] Real image inference completed.\n";

        // ========== 9. YOLO 输出解码 ==========
        // 当前模型的输出格式为 [1, 84, 8400]
        const int outputChannels = outputTensor->dims.d[1];
        const int numCandidates = outputTensor->dims.d[2];

        if (outputChannels != 84 || numCandidates <= 0) {
            throw std::runtime_error("Unexpected YOLO output shape");
        }

        const int numClasses = outputChannels - 4;

        // 置信度阈值
        constexpr float confThreshold = 0.25f;

        // 保存通过置信度筛选的候选框
        std::vector<Detection> detections;

        detections.reserve(numCandidates);

        float maxConfidence = 0.0f;
        // 遍历全部候选框
        for (int i = 0; i < numCandidates; ++i) {
            // 1. 提取当前候选框的坐标
            const float cx = hostOutput[0 * numCandidates + i];
            const float cy = hostOutput[1 * numCandidates + i];
            const float w = hostOutput[2 * numCandidates + i];
            const float h = hostOutput[3 * numCandidates + i];

            // 排除无效边界框
            if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h)
                || w <= 0.0f || h <= 0.0f)
            {
                continue;
            }

            // 2. 寻找置信度最高的类别
            float bestScore = -1.0f;
            int bestClass = -1;
            for (int c = 0; c < numClasses; ++c) {
                const float score = hostOutput[(4 + c) * numCandidates + i];

                if (score > bestScore) {
                    bestScore = score;
                    bestClass = c;
                }
            }
            maxConfidence = std::max(maxConfidence, bestScore);

            // 3. 置信度筛选
            if (bestScore < confThreshold)
                continue;

            // 4. xywh -> xyxy
            Detection detection;

            detection.x1 = cx - w / 2.0f;
            detection.y1 = cy - h / 2.0f;

            detection.x2 = cx + w / 2.0f;
            detection.y2 = cy + h / 2.0f;

            detection.confidence = bestScore;
            detection.classId = bestClass;

            detections.push_back(detection);
        }

        // ========== 10. 按置信度排序 ==========
        std::sort(detections.begin(), detections.end(), [](const Detection& a, const Detection& b) {
            return a.confidence > b.confidence;
        });

        // ========== 11. NMS：非极大值抑制 ==========
        constexpr float nmsThreshold = 0.45f;

        // 记录哪些检测框已经被抑制
        std::vector<bool> suppressed(detections.size(), false);

        // 保存最终保留的检测框
        std::vector<Detection> finalDetections;

        finalDetections.reserve(detections.size());

        // detections 已经按照置信度从高到低排序
        for (std::size_t i = 0; i < detections.size(); ++i) {
            // 跳过已经被抑制的检测框
            if (suppressed[i])
                continue;

            // 当前框是一个有效检测结果，予以保留
            finalDetections.push_back(detections[i]);

            // 使用当前框与后续框进行比较
            for (std::size_t j = i + 1; j < detections.size(); ++j) {
                if (suppressed[j])
                    continue;

                // 不同类别之间不进行抑制
                if (detections[i].classId != detections[j].classId)
                    continue;

                // 计算两个框的 IoU
                const float iou = calculateIoU(detections[i], detections[j]);

                // 重叠程度超过阈值，抑制置信度较低的框
                if (iou > nmsThreshold)
                    suppressed[j] = true;
            }
        }

        std::cout << "\n========== NMS ==========\n";
        std::cout << "Before NMS: " << detections.size() << '\n';
        std::cout << "After NMS: " << finalDetections.size() << '\n';

        // ========== 12. 打印检测结果 ==========
        std::cout << "\n========== YOLO Decode ==========\n";
        std::cout << "Total candidates: " << numCandidates << '\n';
        std::cout << "Max confidence: " << maxConfidence << '\n';
        std::cout << "Candidates after filtering: " << detections.size() << '\n';
        std::cout << "\nTop 10 detections:\n";

        const std::size_t topK = std::min(static_cast<std::size_t>(10), detections.size());
        for (std::size_t i = 0; i < topK; ++i) {
            const auto& det = detections[i];

            // 模型输入坐标系 -> 原始图片坐标系
            float x1 = (det.x1 - letterboxInfo.padLeft) / letterboxInfo.scale;
            float y1 = (det.y1 - letterboxInfo.padTop) / letterboxInfo.scale;
            float x2 = (det.x2 - letterboxInfo.padLeft) / letterboxInfo.scale;
            float y2 = (det.y2 - letterboxInfo.padTop) / letterboxInfo.scale;

            // 限制在原始图片范围内
            x1 = std::clamp(x1, 0.0f, static_cast<float>(letterboxInfo.originalWidth));
            y1 = std::clamp(y1, 0.0f, static_cast<float>(letterboxInfo.originalHeight));
            x2 = std::clamp(x2, 0.0f, static_cast<float>(letterboxInfo.originalWidth));
            y2 = std::clamp(y2, 0.0f, static_cast<float>(letterboxInfo.originalHeight));

            std::cout << "\nDetection #" << i << '\n';
            std::cout << "Class ID: " << det.classId << '\n';
            std::cout << "Confidence: " << det.confidence << '\n';
            std::cout << "Box: [" << x1 << ", " << y1 << ", " << x2 << ", " << y2 << "]\n";
        }

        // ========== 13. 绘制检测结果 ==========
        cv::Mat resultImage = image.clone();

        for (const auto& det: finalDetections) {
            // 1. 将模型坐标映射回原始图片坐标
            float x1 = (det.x1 - letterboxInfo.padLeft) / letterboxInfo.scale;
            float y1 = (det.y1 - letterboxInfo.padTop) / letterboxInfo.scale;
            float x2 = (det.x2 - letterboxInfo.padLeft) / letterboxInfo.scale;
            float y2 = (det.y2 - letterboxInfo.padTop) / letterboxInfo.scale;

            // 2. 限制在图片范围内
            x1 = std::clamp(x1, 0.0f, static_cast<float>(image.cols - 1));
            y1 = std::clamp(y1, 0.0f, static_cast<float>(image.rows - 1));
            x2 = std::clamp(x2, 0.0f, static_cast<float>(image.cols - 1));
            y2 = std::clamp(y2, 0.0f, static_cast<float>(image.rows - 1));

            if (x2 <= x1 || y2 <= y1)
                continue;

            // 3. 绘制检测框
            cv::Point topLeft(static_cast<int>(std::round(x1)), static_cast<int>(std::round(y1)));

            cv::Point bottomRight(
                static_cast<int>(std::round(x2)),
                static_cast<int>(std::round(y2))
            );

            cv::rectangle(resultImage, topLeft, bottomRight, cv::Scalar(0, 255, 0), 2);

            // 4. 绘制类别和置信度
            std::ostringstream label;
            label << "ID " << det.classId << " " << std::fixed << std::setprecision(2)
                  << det.confidence;

            cv::putText(
                resultImage,
                label.str(),
                cv::Point(topLeft.x, std::max(15, topLeft.y - 8)),
                cv::FONT_HERSHEY_SIMPLEX,
                0.6,
                cv::Scalar(0, 255, 0),
                2
            );
        }

        // 5. 保存结果
        std::filesystem::create_directories("results/imgs");

        const std::string outputPath = "results/imgs/detection_result.jpg";
        if (!cv::imwrite(outputPath, resultImage))
            throw std::runtime_error("Failed to save detection result");

        std::cout << "\n[OK] Detection image saved: " << outputPath << '\n';

        // 6. 显示结果
        cv::imshow("YOLO11 Detection", resultImage);
        cv::waitKey(0);
        cv::destroyAllWindows();

    } catch (const std::exception& e) {
        std::cerr << "\n[ERROR] " << e.what() << '\n';
        return 1;
    }

    return 0;
}
