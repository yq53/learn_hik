#pragma once

#include <NvInfer.h>

#include "DeviceBuffer.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// TensorRT 日志管理类
class TrtLogger: public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        // 只输出警告及更严重的信息
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TensorRT] " << msg << '\n';
        }
    }
};

// TensorRT 模型 RAII 管理类
class TensorRTModel {
public:
    // ========== 生命周期管理 ==========
    explicit TensorRTModel(const std::string& enginePath) {
        // 1. 读取 Engine 文件
        std::vector<char> engineData = loadEngine(enginePath);

        // 2. 创建 Runtime
        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        if (!runtime_) {
            throw std::runtime_error("Create TensorRT Runtime failed");
        }

        // 3. 反序列化 Engine
        engine_.reset(runtime_->deserializeCudaEngine(engineData.data(), engineData.size()));
        if (!engine_) {
            throw std::runtime_error("Deserialize Engine failed");
        }

        // 4. 创建 Execution Context
        context_.reset(engine_->createExecutionContext());
        if (!context_) {
            throw std::runtime_error("Create Execution Context failed");
        }

        std::cout << "[OK] TensorRT Model initialized.\n";
    }

    ~TensorRTModel() noexcept = default;

    // 禁止复制和移动
    TensorRTModel(const TensorRTModel&) = delete;
    TensorRTModel& operator=(const TensorRTModel&) = delete;

    TensorRTModel(TensorRTModel&&) = delete;
    TensorRTModel& operator=(TensorRTModel&&) = delete;



    // ========== GPU 显存分配与 Tensor 地址绑定 ==========
    // Tensor 信息及其对应的 GPU 显存
    struct TensorInfo {
        std::string name;
        nvinfer1::TensorIOMode mode;
        nvinfer1::Dims dims;
        nvinfer1::DataType dataType;

        std::size_t bytes = 0;
        DeviceBuffer buffer;
    };

    // 自动分配所有 I/O Tensor 的 GPU 显存并绑定地址
    void allocateAndBindIOTensors() {
        if (!ioTensors_.empty())
            throw std::logic_error("I/O tensors have already been allocated");

        std::vector<TensorInfo> pending;

        const int32_t count = engine_->getNbIOTensors();
        pending.reserve(count);

        // 1. 遍历所有 I/O Tensor
        for (int32_t i = 0; i < count; ++i) {
            const char* rawName = engine_->getIOTensorName(i);
            if (rawName == nullptr)
                throw std::runtime_error("Get tensor name failed");

            std::string name(rawName);

            // 当前版本只处理 GPU 上的 Tensor
            if (engine_->getTensorLocation(name.c_str()) != nvinfer1::TensorLocation::kDEVICE) {
                throw std::runtime_error("Unsupported host tensor: " + name);
            }

            // 当前版本只处理线性存储格式
            if (engine_->getTensorFormat(name.c_str()) != nvinfer1::TensorFormat::kLINEAR) {
                throw std::runtime_error("Unsupported tensor format: " + name);
            }

            // 获取 Tensor 信息
            const auto mode = engine_->getTensorIOMode(name.c_str());
            const auto dims = context_->getTensorShape(name.c_str());
            const auto dataType = engine_->getTensorDataType(name.c_str());

            // 2. 计算 Tensor 所需显存
            const std::size_t elements = getElementCount(dims, name);
            const std::size_t elementSize = getElementSize(dataType);

            if (elements > std::numeric_limits<std::size_t>::max() / elementSize)
                throw std::overflow_error("Tensor memory size overflow");

            const std::size_t bytes = elements * elementSize;

            // 3. 分配 GPU 显存
            DeviceBuffer buffer(bytes);

            pending.push_back({ name, mode, dims, dataType, bytes, std::move(buffer) });

            std::cout << "[OK] Allocated GPU memory for " << name << ": " << bytes << " bytes\n";
        }

        // 4. 保存显存管理对象
        ioTensors_ = std::move(pending);

        // 5. 将显存地址绑定到对应 Tensor
        for (auto& tensor: ioTensors_) {
            if (!context_->setTensorAddress(tensor.name.c_str(), tensor.buffer.data())) {
                // 绑定失败时清除之前设置的地址
                for (auto& item: ioTensors_)
                    context_->setTensorAddress(item.name.c_str(), nullptr);

                ioTensors_.clear();

                throw std::runtime_error("Set tensor address failed: " + tensor.name);
            }

            std::cout << "[OK] Bound tensor: " << tensor.name << '\n';
        }
    }

    // ========== 资源访问 ==========
    // 获取 Engine
    nvinfer1::ICudaEngine& engine() noexcept {
        return *engine_;
    }

    // 获取 Execution Context
    nvinfer1::IExecutionContext& context() noexcept {
        return *context_;
    }

    // 根据 Tensor 名称获取 GPU 显存地址
    void* getTensorAddress(const std::string& name) noexcept {
        for (auto& tensor: ioTensors_) {
            if (tensor.name == name)
                return tensor.buffer.data();
        }

        return nullptr;
    }

    // 获取 Tensor 所占显存大小
    std::size_t getTensorSize(const std::string& name) const noexcept {
        for (const auto& tensor: ioTensors_) {
            if (tensor.name == name)
                return tensor.bytes;
        }

        return 0;
    }

    // 获取所有 I/O Tensor 信息
    const std::vector<TensorInfo>& getIOTensors() const noexcept {
        return ioTensors_;
    }

private:
    // ========== 文件读取 ==========
    static std::vector<char> loadEngine(const std::string& path) {
        // 二进制读取权重文件
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open Engine file: " + path);
        }

        // 获取文件大小
        const std::streamsize fileSize = file.tellg();
        if (fileSize <= 0) {
            throw std::runtime_error("Invalid Engine file");
        }

        // 分配 CPU 内存并读取文件
        std::vector<char> data(static_cast<std::size_t>(fileSize));

        file.seekg(0, std::ios::beg);
        if (!file.read(data.data(), fileSize)) {
            throw std::runtime_error("Read Engine file failed");
        }

        return data;
    }

    // 计算 Tensor 元素总数
    static std::size_t getElementCount(const nvinfer1::Dims& dims, const std::string& name) {
        if (dims.nbDims <= 0)
            throw std::runtime_error("Invalid tensor dimensions: " + name);

        std::size_t count = 1;

        for (int32_t i = 0; i < dims.nbDims; ++i) {
            // 暂时不支持动态维度
            if (dims.d[i] <= 0)
                throw std::runtime_error("Dynamic or invalid tensor dimension: " + name);

            const auto dim = static_cast<std::size_t>(dims.d[i]);

            if (count > std::numeric_limits<std::size_t>::max() / dim)
                throw std::overflow_error("Tensor element count overflow");

            count *= dim;
        }

        return count;
    }

    // 获取单个元素占用的字节数
    static std::size_t getElementSize(nvinfer1::DataType type) {
        switch (type) {
            case nvinfer1::DataType::kFLOAT:
                return sizeof(float);

            case nvinfer1::DataType::kHALF:
                return sizeof(std::uint16_t);

            case nvinfer1::DataType::kINT8:
                return sizeof(std::int8_t);

            case nvinfer1::DataType::kINT32:
                return sizeof(std::int32_t);

            case nvinfer1::DataType::kBOOL:
                return sizeof(bool);

            default:
                throw std::runtime_error("Unsupported tensor data type");
        }
    }

    // ========== 资源管理 ==========
    // 注意成员声明顺序，析构顺序与之相反
    TrtLogger logger_;

    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;

    // 显存对象在 Context 之前声明
    // 因此析构时 Context 会先于显存对象销毁
    std::vector<TensorInfo> ioTensors_;

    std::unique_ptr<nvinfer1::IExecutionContext> context_;
};
