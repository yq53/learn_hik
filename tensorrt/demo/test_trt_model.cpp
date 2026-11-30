#include "TensorRTModel.hpp"

#include <iostream>

// 输出 Tensor 维度
void printDims(const nvinfer1::Dims& dims) {
    std::cout << '[';

    for (int i = 0; i < dims.nbDims; ++i) {
        std::cout << dims.d[i];

        if (i != dims.nbDims - 1)
            std::cout << ", ";
    }

    std::cout << ']';
}

// 获取 Tensor 数据类型名称
const char* getDataTypeName(nvinfer1::DataType type) {
    switch (type) {
        case nvinfer1::DataType::kFLOAT:
            return "FP32";

        case nvinfer1::DataType::kHALF:
            return "FP16";

        case nvinfer1::DataType::kINT8:
            return "INT8";

        case nvinfer1::DataType::kINT32:
            return "INT32";

        case nvinfer1::DataType::kBOOL:
            return "BOOL";

        default:
            return "Other";
    }
}

int main() {
    try {
        // 加载模型并创建推理上下文
        TensorRTModel model("models/engine/yolo11m.engine");

        // 自动分配并绑定 I/O Tensor 显存
        model.allocateAndBindIOTensors();

        auto& engine = model.engine();

        std::cout << "\n========== 模型信息 ==========\n";
        const int32_t tensorCount = engine.getNbIOTensors();

        std::cout << "I/O Tensor 数量: " << tensorCount << '\n';
        for (int32_t i = 0; i < tensorCount; ++i) {
            const char* name = engine.getIOTensorName(i);

            const auto mode = engine.getTensorIOMode(name);
            const auto dims = engine.getTensorShape(name);
            const auto type = engine.getTensorDataType(name);

            std::cout << "\nTensor #" << i << '\n';

            std::cout << "名称: " << name << '\n';

            std::cout << "类型: " << (mode == nvinfer1::TensorIOMode::kINPUT ? "INPUT" : "OUTPUT")
                      << '\n';

            std::cout << "维度: ";
            printDims(dims);
            std::cout << '\n';

            std::cout << "数据类型: " << getDataTypeName(type) << '\n';

            std::cout << "GPU 地址: " << model.getTensorAddress(name) << '\n';

            std::cout << "显存大小: " << model.getTensorSize(name) << " bytes\n";
        }

        std::cout << "\nExecution Context 已创建。\n";
        std::cout << "Test completed.\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }

    return 0;
}
