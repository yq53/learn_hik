#pragma once

#include "CudaStream.hpp"
#include "ImagePreprocessor.hpp"
#include "TensorRTModel.hpp"
#include "YoloPostprocessor.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hik {

// YOLO 推理统一接口
class YOLO {
public:
    // ========== 生命周期管理 ==========
    explicit YOLO(
        const std::string& enginePath,
        float confThreshold = 0.25f,
        float nmsThreshold = 0.45f,
        std::size_t maxDetections = 300
    ):
        model_(enginePath),
        postprocessor_(confThreshold, nmsThreshold, maxDetections) {
        // 1. 分配并绑定模型 I/O Tensor
        model_.allocateAndBindIOTensors();

        // 2. 获取并检查模型信息
        initializeModelInfo();

        // 3. 根据 Engine 的实际输入尺寸创建预处理器
        preprocessor_.emplace(inputWidth_, inputHeight_);
    }

    // 禁止复制和移动
    YOLO(const YOLO&) = delete;
    YOLO& operator=(const YOLO&) = delete;

    YOLO(YOLO&&) = delete;
    YOLO& operator=(YOLO&&) = delete;

    // ========== 推理接口 ==========
    // 输入一张 OpenCV 图像，返回检测结果
    std::vector<Detection> detect(const cv::Mat& image) {
        if (image.empty())
            throw std::invalid_argument("Input image is empty");

        // 1. 图像预处理
        PreprocessedImage preprocessed = preprocessor_->process(image);

        const std::vector<float>& hostInput = preprocessed.tensor;

        // 检查输入 Tensor 大小
        if (hostInput.size() != inputBytes_ / sizeof(float))
            throw std::runtime_error("Input tensor size mismatch");

        // 2. 创建 CPU 输出缓冲区
        std::vector<float> hostOutput(outputBytes_ / sizeof(float));

        // Stream 在 Host 缓冲区之后创建，
        // 保证异常时先同步 Stream，再释放 Host 内存。
        CudaStream stream;

        // 获取 GPU Tensor 地址
        void* deviceInput = model_.getTensorAddress(inputTensorName_);
        void* deviceOutput = model_.getTensorAddress(outputTensorName_);

        if (deviceInput == nullptr || deviceOutput == nullptr)
            throw std::runtime_error("Invalid GPU tensor address");

        // 3. Host -> Device
        checkCuda(
            cudaMemcpyAsync(
                deviceInput,
                hostInput.data(),
                inputBytes_,
                cudaMemcpyHostToDevice,
                stream.get()
            ),
            "H2D transfer failed"
        );

        // 4. TensorRT 推理
        if (!model_.context().enqueueV3(stream.get()))
            throw std::runtime_error("TensorRT inference failed");

        // 5. Device -> Host
        checkCuda(
            cudaMemcpyAsync(
                hostOutput.data(),
                deviceOutput,
                outputBytes_,
                cudaMemcpyDeviceToHost,
                stream.get()
            ),
            "D2H transfer failed"
        );

        // 6. 等待 GPU 完成全部任务
        stream.synchronize();

        // 7. YOLO 后处理
        return postprocessor_
            .process(hostOutput, outputChannels_, numCandidates_, preprocessed.letterbox);
    }

    // ========== 模型信息查询 ==========

    int getInputWidth() const noexcept {
        return inputWidth_;
    }

    int getInputHeight() const noexcept {
        return inputHeight_;
    }

    int getOutputChannels() const noexcept {
        return outputChannels_;
    }

    int getNumCandidates() const noexcept {
        return numCandidates_;
    }

private:
    // ========== 模型初始化 ==========

    void initializeModelInfo() {
        const TensorRTModel::TensorInfo* inputTensor = nullptr;
        const TensorRTModel::TensorInfo* outputTensor = nullptr;

        // 查找输入和输出 Tensor
        for (const auto& tensor: model_.getIOTensors()) {
            if (tensor.mode == nvinfer1::TensorIOMode::kINPUT) {
                if (inputTensor != nullptr)
                    throw std::runtime_error("Multiple input tensors are unsupported");

                inputTensor = &tensor;
            }

            if (tensor.mode == nvinfer1::TensorIOMode::kOUTPUT) {
                if (outputTensor != nullptr)
                    throw std::runtime_error("Multiple output tensors are unsupported");

                outputTensor = &tensor;
            }
        }

        if (inputTensor == nullptr || outputTensor == nullptr)
            throw std::runtime_error("Cannot find model I/O tensors");

        // 当前版本只支持 FP32
        if (inputTensor->dataType != nvinfer1::DataType::kFLOAT
            || outputTensor->dataType != nvinfer1::DataType::kFLOAT)
        {
            throw std::runtime_error("Only FP32 models are supported");
        }

        // 检查输入维度：NCHW
        const auto& inputDims = inputTensor->dims;

        if (inputDims.nbDims != 4 || inputDims.d[0] != 1 || inputDims.d[1] != 3
            || inputDims.d[2] <= 0 || inputDims.d[3] <= 0)
        {
            throw std::runtime_error("Unsupported model input shape");
        }

        inputHeight_ = inputDims.d[2];
        inputWidth_ = inputDims.d[3];

        // 检查输出维度：[1, 4 + numClasses, numCandidates]
        const auto& outputDims = outputTensor->dims;

        if (outputDims.nbDims != 3 || outputDims.d[0] != 1 || outputDims.d[1] <= 4
            || outputDims.d[2] <= 0) {
            throw std::runtime_error("Unsupported YOLO output shape");
        }

        outputChannels_ = outputDims.d[1];
        numCandidates_ = outputDims.d[2];

        // 保存 Tensor 信息
        inputTensorName_ = inputTensor->name;
        outputTensorName_ = outputTensor->name;

        inputBytes_ = inputTensor->bytes;
        outputBytes_ = outputTensor->bytes;

        // 检查 Tensor 大小是否与 FP32 数据布局一致
        const std::size_t inputElements = checkedMultiply(
            checkedMultiply(
                static_cast<std::size_t>(inputHeight_),
                static_cast<std::size_t>(inputWidth_)
            ),
            3
        );

        const std::size_t outputElements = checkedMultiply(
            static_cast<std::size_t>(outputChannels_),
            static_cast<std::size_t>(numCandidates_)
        );

        if (inputBytes_ != checkedMultiply(inputElements, sizeof(float)))
            throw std::runtime_error("Input tensor byte size mismatch");

        if (outputBytes_ != checkedMultiply(outputElements, sizeof(float)))
            throw std::runtime_error("Output tensor byte size mismatch");
    }

    // 检查乘法是否发生整数溢出
    static std::size_t checkedMultiply(std::size_t a, std::size_t b) {
        if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
            throw std::overflow_error("Tensor size overflow");
        }

        return a * b;
    }

    // 检查 CUDA API
    static void checkCuda(cudaError_t ret, const char* message) {
        if (ret != cudaSuccess) {
            throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(ret));
        }
    }

    // ========== 资源与状态管理 ==========
    // 模型必须先于其他依赖它的成员构造，
    // 因此也会最后析构。
    TensorRTModel model_;

    std::optional<ImagePreprocessor> preprocessor_;

    YoloPostprocessor postprocessor_;

    // 模型 Tensor 信息
    std::string inputTensorName_;
    std::string outputTensorName_;

    std::size_t inputBytes_ = 0;
    std::size_t outputBytes_ = 0;

    int inputWidth_ = 0;
    int inputHeight_ = 0;

    int outputChannels_ = 0;
    int numCandidates_ = 0;
};

} // namespace hik
