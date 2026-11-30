#include "CudaStream.hpp"
#include "ImagePreprocessor.hpp"
#include "TensorRTModel.hpp"
#include "YoloPostprocessor.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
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

// 检查 CUDA API 是否执行成功
void checkCuda(cudaError_t ret, const char* message) {
    if (ret != cudaSuccess) {
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(ret));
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
        hik::ImagePreprocessor preprocessor(640, 640);
        hik::PreprocessedImage preprocessed = preprocessor.process(image);

        // 获取 Tensor
        const std::vector<float>& hostInput = preprocessed.tensor;

        // 获取坐标变换信息
        const hik::LetterboxInfo& letterboxInfo = preprocessed.letterbox;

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

        // ========== 9. YOLO 后处理 ==========
        hik::YoloPostprocessor postprocessor(
            0.25f, // 置信度阈值
            0.45f, // NMS 阈值
            300 // 最大检测数量
        );

        const int outputChannels = outputTensor->dims.d[1];
        const int numCandidates = outputTensor->dims.d[2];

        std::vector<hik::Detection> detections =
            postprocessor.process(hostOutput, outputChannels, numCandidates, letterboxInfo);

        std::cout << "\n========== YOLO Postprocess ==========\n";
        std::cout << "Final detections: " << detections.size() << '\n';

        for (std::size_t i = 0; i < detections.size(); ++i) {
            const auto& det = detections[i];

            std::cout << "\nDetection #" << i << '\n';
            std::cout << "Class ID: " << det.classId << '\n';
            std::cout << "Confidence: " << det.confidence << '\n';
            std::cout << "Box: [" << det.x1 << ", " << det.y1 << ", " << det.x2 << ", " << det.y2
                      << "]\n";
        }

        // ========== 10. 绘制检测结果 ==========
        cv::Mat resultImage = image.clone();

        for (const auto& det: detections) {
            cv::Point topLeft(
                static_cast<int>(std::round(det.x1)),
                static_cast<int>(std::round(det.y1))
            );

            cv::Point bottomRight(
                static_cast<int>(std::round(det.x2)),
                static_cast<int>(std::round(det.y2))
            );

            // 3. 绘制检测框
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
