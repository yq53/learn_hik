#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

// GPU 显存 RAII 管理类
class DeviceBuffer {
public:
    // ========== 生命周期管理 ==========
    DeviceBuffer() noexcept = default;

    // 创建对象时分配指定大小的 GPU 显存
    explicit DeviceBuffer(std::size_t bytes) {
        allocate(bytes);
    }

    // 自动释放 GPU 显存
    ~DeviceBuffer() noexcept {
        reset();
    }

    // 禁止复制，避免多个对象管理同一块显存
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // 允许移动，转移显存所有权
    DeviceBuffer(DeviceBuffer&& other) noexcept:
        data_(std::exchange(other.data_, nullptr)),
        size_(std::exchange(other.size_, 0)) {}

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset();

            data_ = std::exchange(other.data_, nullptr);
            size_ = std::exchange(other.size_, 0);
        }

        return *this;
    }

    // ========== 显存管理 ==========
    // 分配 GPU 显存
    void allocate(std::size_t bytes) {
        if (bytes == 0)
            throw std::invalid_argument("GPU memory size cannot be zero");

        if (data_ != nullptr)
            throw std::logic_error("GPU memory has already been allocated");

        auto ret = cudaMalloc(&data_, bytes);
        if (ret != cudaSuccess) {
            throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(ret));
        }

        size_ = bytes;
    }

    // 释放 GPU 显存
    void reset() noexcept {
        if (data_ == nullptr)
            return;

        auto ret = cudaFree(data_);
        if (ret != cudaSuccess) {
            std::fprintf(stderr, "cudaFree failed: %s\n", cudaGetErrorString(ret));
        }

        data_ = nullptr;
        size_ = 0;
    }

    // ========== 数据访问 ==========
    // 获取 GPU 显存地址
    void* data() noexcept {
        return data_;
    }

    const void* data() const noexcept {
        return data_;
    }

    // 获取显存大小（字节）
    std::size_t size() const noexcept {
        return size_;
    }

    // 判断是否已经分配显存
    bool empty() const noexcept {
        return data_ == nullptr;
    }

    explicit operator bool() const noexcept {
        return data_ != nullptr;
    }

private:
    void* data_ = nullptr;  // 显存数据地址
    std::size_t size_ = 0;  // 数据大小(bytes)
};
