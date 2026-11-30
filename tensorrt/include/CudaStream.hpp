#pragma once

#include <cuda_runtime_api.h>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

// CUDA Stream RAII 管理类
class CudaStream {
public:
    // ========== 生命周期管理 ==========
    // 创建 CUDA Stream
    explicit CudaStream(unsigned int flags = cudaStreamDefault) {
        cudaError_t ret = cudaStreamCreateWithFlags(&stream_, flags);
        if (ret != cudaSuccess) {
            throw std::runtime_error(
                std::string("Create CUDA stream failed: ") + cudaGetErrorString(ret)
            );
        }
    }

    // 自动等待任务完成并销毁 Stream
    ~CudaStream() noexcept {
        reset();
    }

    // 禁止复制
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    // 允许移动
    CudaStream(CudaStream&& other) noexcept: stream_(std::exchange(other.stream_, nullptr)) {}

    CudaStream& operator=(CudaStream&& other) noexcept {
        if (this != &other) {
            reset();
            stream_ = std::exchange(other.stream_, nullptr);
        }

        return *this;
    }

    // ========== Stream 操作 ==========
    // 等待 Stream 中所有已提交的任务完成
    void synchronize() const {
        if (stream_ == nullptr)
            throw std::logic_error("CUDA stream is not initialized");

        checkCuda(cudaStreamSynchronize(stream_), "Synchronize CUDA stream failed");
    }

    // 获取 CUDA Stream 句柄
    cudaStream_t get() const noexcept {
        return stream_;
    }

    // 判断 Stream 是否有效
    bool valid() const noexcept {
        return stream_ != nullptr;
    }

    // ========== 资源释放 ==========
    void reset() noexcept {
        if (stream_ == nullptr)
            return;

        // 确保 GPU 不再执行该 Stream 中的任务
        cudaError_t ret = cudaStreamSynchronize(stream_);

        if (ret != cudaSuccess) {
            printError("Synchronize CUDA stream failed", ret);
        }

        // 销毁 Stream
        ret = cudaStreamDestroy(stream_);

        if (ret != cudaSuccess) {
            printError("Destroy CUDA stream failed", ret);
        }

        stream_ = nullptr;
    }

private:
    cudaStream_t stream_ = nullptr;

    // 检查 CUDA API 错误
    static void checkCuda(cudaError_t ret, const char* msg) {
        if (ret != cudaSuccess) {
            throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(ret));
        }
    }

    // 打印错误信息
    static void printError(const char* msg, cudaError_t ret) noexcept {
        std::fprintf(stderr, "%s: %s\n", msg, cudaGetErrorString(ret));
    }
};
