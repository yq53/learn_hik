#include <NvInfer.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// TensorRT 日志记录器
class TRTLogger: public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        // 只输出警告及更严重的信息
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TensorRT] " << msg << '\n';
        }
    }
};

// 读取 Engine 二进制文件
std::vector<char> readEngineFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("无法打开 Engine 文件");
    }

    // 获取文件大小
    std::streamsize size = static_cast<std::streamsize>(file.tellg());
    if (size <= 0) {
        throw std::runtime_error("Engine 文件为空或无法读取");
    }

    std::vector<char> data(static_cast<std::size_t>(size));

    // 回到文件开头并读取全部数据
    file.seekg(0, std::ios::beg);
    if (!file.read(data.data(), size)) {
        throw std::runtime_error("读取 Engine 文件失败");
    }

    return data;
}

// 将 TensorRT 数据类型转换为可读字符串
const char* getDataTypeName(nvinfer1::DataType type) {
    using nvinfer1::DataType;

    switch (type) {
        case DataType::kFLOAT:
            return "FP32";
        case DataType::kHALF:
            return "FP16";
        case DataType::kINT8:
            return "INT8";
        case DataType::kINT32:
            return "INT32";
        case DataType::kBOOL:
            return "BOOL";
        case DataType::kUINT8:
            return "UINT8";
        case DataType::kFP8:
            return "FP8";
        case DataType::kBF16:
            return "BF16";
        case DataType::kINT64:
            return "INT64";
        case DataType::kINT4:
            return "INT4";
        case DataType::kFP4:
            return "FP4";
        case DataType::kE8M0:
            return "E8M0";
        default:
            return "未知类型";
    }
}

// 打印 Tensor 维度
void printDims(const nvinfer1::Dims& dims) {
    if (dims.nbDims < 0) {
        std::cout << "未知维度";
        return;
    }

    std::cout << "[";

    for (int i = 0; i < dims.nbDims; ++i) {
        if (i > 0) {
            std::cout << ", ";
        }

        // -1 表示动态维度
        if (dims.d[i] < 0) {
            std::cout << "?";
        } else {
            std::cout << dims.d[i];
        }
    }

    std::cout << "]";
}

int main() {
    try {
        // 修改为自己的 Engine 路径
        const std::filesystem::path enginePath = "models/engine/yolo11m.engine";

        // 1. 读取 Engine 文件
        std::cout << "========== 加载 Engine ==========\n";
        auto engineData = readEngineFile(enginePath);
        std::cout << "文件大小: " << engineData.size() / 1024.0 / 1024.0 << " MB\n";

        // 2. 创建 TensorRT Runtime
        TRTLogger logger;
        std::unique_ptr<nvinfer1::IRuntime> runtime { nvinfer1::createInferRuntime(logger) };
        if (!runtime) {
            throw std::runtime_error("创建 Runtime 失败");
        }
        std::cout << "[OK] Runtime 创建成功\n";

        // 3. 反序列化 Engine
        std::unique_ptr<nvinfer1::ICudaEngine> engine {
            runtime->deserializeCudaEngine(engineData.data(), engineData.size())
        };
        if (!engine) {
            throw std::runtime_error("Engine 反序列化失败");
        }
        std::cout << "[OK] Engine 加载成功\n";

        // 4. 创建执行上下文
        std::unique_ptr<nvinfer1::IExecutionContext> context { engine->createExecutionContext() };
        if (!context) {
            throw std::runtime_error("创建 Execution Context 失败");
        }
        std::cout << "[OK] Execution Context 创建成功\n";

        // 5. 获取模型 I/O Tensor 信息
        std::cout << "\n========== 模型信息 ==========\n";
        int32_t tensorCount = engine->getNbIOTensors();
        std::cout << "I/O Tensor 数量: " << tensorCount << "\n";

        for (int32_t i = 0; i < tensorCount; ++i) {
            // 获取 Tensor 名称
            const char* name = engine->getIOTensorName(i);
            if (name == nullptr) {
                throw std::runtime_error("获取 Tensor 名称失败");
            }

            // 获取输入输出类型
            auto mode = engine->getTensorIOMode(name);
            std::string modeName;
            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                modeName = "INPUT";
            } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
                modeName = "OUTPUT";
            } else {
                modeName = "UNKNOWN";
            }

            // 获取 Tensor 维度和数据类型
            auto dims = engine->getTensorShape(name);
            auto dtype = engine->getTensorDataType(name);

            std::cout << "\nTensor #" << i << '\n';
            std::cout << "  名称: " << name << '\n';
            std::cout << "  类型: " << modeName << '\n';

            std::cout << "  维度: ";
            printDims(dims);
            std::cout << '\n';

            std::cout << "  数据类型: " << getDataTypeName(dtype) << '\n';

            // 获取 Tensor 的数据格式
            const char* format = engine->getTensorFormatDesc(name);
            std::cout << "  数据格式: " << (format ? format : "未知") << '\n';

            // 获取 Tensor 所在的内存位置
            auto location = engine->getTensorLocation(name);
            std::cout << "  内存位置: "
                      << (location == nvinfer1::TensorLocation::kDEVICE ? "GPU" : "CPU") << '\n';
        }

        std::cout << "\n========== 测试完成 ==========\n";

    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << '\n';
        return 1;
    }

    // Runtime、Engine、Context 自动销毁
    return 0;
}
