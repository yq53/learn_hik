#include "CudaStream.hpp"
#include "TensorRTModel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

// 检查 CUDA API 是否执行成功
void checkCuda(cudaError_t ret, const char* message) {
    if (ret != cudaSuccess) {
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(ret));
    }
}

int main() {
    try {
        // 1. 创建 TensorRT 模型
        TensorRTModel model("models/engine/yolo11m.engine");

        // 2. 自动分配并绑定 I/O Tensor 显存
        model.allocateAndBindIOTensors();

        // 3. 获取输入和输出 Tensor 信息
        const TensorRTModel::TensorInfo* inputTensor = nullptr;
        const TensorRTModel::TensorInfo* outputTensor = nullptr;

        // 自动分流输入输出tensor
        for (const auto& tensor: model.getIOTensors()) {
            if (tensor.mode == nvinfer1::TensorIOMode::kINPUT)
                inputTensor = &tensor;

            if (tensor.mode == nvinfer1::TensorIOMode::kOUTPUT)
                outputTensor = &tensor;
        }

        if (inputTensor == nullptr || outputTensor == nullptr)
            throw std::runtime_error("Cannot find input or output tensor");

        // 当前测试只处理 FP32 模型
        if (inputTensor->dataType != nvinfer1::DataType::kFLOAT
            || outputTensor->dataType != nvinfer1::DataType::kFLOAT)
        {
            throw std::runtime_error("This test requires FP32 tensors");
        }

        // 检查数据大小
        if (inputTensor->bytes % sizeof(float) != 0 || outputTensor->bytes % sizeof(float) != 0) {
            throw std::runtime_error("Invalid tensor memory size");
        }

        std::cout << "\n========== 准备输入数据 ==========\n";
        
        // 4. 在 CPU 上创建输入和输出缓冲区
        std::vector<float> hostInput(inputTensor->bytes / sizeof(float));
        std::vector<float> hostOutput(outputTensor->bytes / sizeof(float));

        // 构造测试数据，模拟归一化后的图像
        std::fill(hostInput.begin(), hostInput.end(), 0.5f);

        std::cout << "Input elements: " << hostInput.size() << '\n';
        std::cout << "Output elements: " << hostOutput.size() << '\n';

        // 注意：Stream 在 Host 缓冲区之后创建。
        // 这样发生异常时，Stream 会先同步，再释放 Host 缓冲区。
        CudaStream stream;

        std::cout << "\n========== 开始推理 ==========\n";

        // 5. H2D：将输入数据从 CPU 复制到 GPU
        checkCuda(
            cudaMemcpyAsync(
                model.getTensorAddress(inputTensor->name),
                hostInput.data(),
                inputTensor->bytes,
                cudaMemcpyHostToDevice,
                stream.get()
            ),
            "H2D copy failed"
        );

        std::cout << "[OK] H2D transfer submitted.\n";

        // 6. 执行 TensorRT 推理
        bool success = model.context().enqueueV3(stream.get());
        if (!success)
            throw std::runtime_error("TensorRT inference enqueue failed");

        std::cout << "[OK] TensorRT inference submitted.\n";

        // 7. D2H：将推理结果从 GPU 复制回 CPU
        checkCuda(
            cudaMemcpyAsync(
                hostOutput.data(),
                model.getTensorAddress(outputTensor->name),
                outputTensor->bytes,
                cudaMemcpyDeviceToHost,
                stream.get()
            ),
            "D2H copy failed"
        );

        std::cout << "[OK] D2H transfer submitted.\n";

        // 8. 等待 GPU 完成所有任务
        stream.synchronize();

        std::cout << "[OK] Stream synchronized.\n";

        // 9. 检查推理结果
        std::size_t finiteCount = 0;

        float minValue = std::numeric_limits<float>::max();
        float maxValue = std::numeric_limits<float>::lowest();

        for (float value: hostOutput) {
            if (!std::isfinite(value))
                continue;

            ++finiteCount;
            minValue = std::min(minValue, value);
            maxValue = std::max(maxValue, value);
        }

        std::cout << "\n========== 推理结果 ==========\n";

        std::cout << "Output elements: " << hostOutput.size() << '\n';
        std::cout << "Finite elements: " << finiteCount << '\n';
        std::cout << "Min value: " << minValue << '\n';
        std::cout << "Max value: " << maxValue << '\n';

        std::cout << "\n前 10 个输出值：\n";

        for (std::size_t i = 0; i < std::min<std::size_t>(10, hostOutput.size()); ++i) {
            std::cout << hostOutput[i] << ' ';
        }

        std::cout << '\n';

        if (finiteCount != hostOutput.size())
            throw std::runtime_error("Output contains non-finite values");

        std::cout << "\n[OK] Inference test completed.\n";

    } catch (const std::exception& e) {
        std::cerr << "\n[ERROR] " << e.what() << '\n';
        return 1;
    }

    return 0;
}
